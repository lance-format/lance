// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::scalar::inverted::load_segments;
use crate::io::exec::PreFilterSource;
use crate::io::exec::fts::CrossColumnCompoundQueryExec;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::physical_plan::ExecutionPlan;
use lance_datafusion::exec::execute_plan;
use lance_index::scalar::inverted::query::{
    FtsSearchParams, Operator, Tokens, try_collect_query_tokens,
};
use lance_index::scalar::inverted::tokenizer::document_tokenizer::DocType;
use lance_index::scalar::inverted::{
    InvertedIndex, MemBM25Scorer, PreparedBm25Query, build_global_bm25_scorer,
    prepare_bm25_query_with_operator,
};
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;

fn reconstruct(exec: &CrossColumnCompoundQueryExec) -> CrossColumnCompoundQueryExec {
    let columns = exec
        .column_segments()
        .map(|(column, segments)| (column.to_owned(), segments.to_vec()))
        .collect();
    let mut rebuilt = CrossColumnCompoundQueryExec::new_with_segments(
        exec.dataset().clone(),
        exec.query().clone(),
        exec.params().clone(),
        exec.prefilter_source().clone(),
        columns,
    )
    .unwrap()
    .with_external_mask(
        exec.external_mask()
            .map(|mask| Arc::new(mask.as_ref().clone())),
    );
    if let Some(scorers) = exec.base_scorers() {
        rebuilt = rebuilt.with_base_scorers(
            scorers
                .iter()
                .map(|(column, scorer)| {
                    (
                        column.clone(),
                        Arc::new(MemBM25Scorer::new(
                            scorer.total_tokens,
                            scorer.num_docs,
                            scorer.token_docs.clone(),
                        )),
                    )
                })
                .collect(),
        );
    }
    if let Some(prepared) = exec.prepared_leaves() {
        rebuilt = rebuilt.with_prepared_leaves(
            prepared
                .iter()
                .map(|leaf| {
                    let scorer = leaf.scorer();
                    Arc::new(PreparedBm25Query::from_parts(
                        leaf.tokens().clone(),
                        Arc::new(MemBM25Scorer::new(
                            scorer.total_tokens,
                            scorer.num_docs,
                            scorer.token_docs.clone(),
                        )),
                        leaf.has_all_query_positions(),
                    ))
                })
                .collect(),
        );
    }
    rebuilt
}

async fn open_column_indices(
    dataset: &Dataset,
    column: &str,
    segments: &[IndexMetadata],
) -> Vec<Arc<InvertedIndex>> {
    let mut indices = Vec::with_capacity(segments.len());
    for segment in segments {
        let index = dataset
            .open_scalar_index(column, &segment.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        indices.push(Arc::new(
            index
                .as_any()
                .downcast_ref::<InvertedIndex>()
                .unwrap()
                .clone(),
        ));
    }
    indices
}

async fn execute(exec: Arc<dyn ExecutionPlan>) -> datafusion::error::Result<Vec<(u64, f32)>> {
    let batches: Vec<RecordBatch> = execute_plan(exec, Default::default())?
        .try_collect()
        .await?;
    Ok(batches
        .iter()
        .flat_map(|batch| {
            let ids = batch[lance_core::ROW_ADDR].as_primitive::<UInt64Type>();
            let scores = batch[SCORE_COL].as_primitive::<Float32Type>();
            (0..batch.num_rows())
                .map(|row| (ids.value(row), scores.value(row)))
                .collect::<Vec<_>>()
        })
        .collect())
}

#[rstest]
#[tokio::test]
async fn composition_cross_column_state(
    #[values(false, true)] different_segment_counts: bool,
    #[values(false, true)] is_boost: bool,
) {
    let mut dataset = write_cross_column_compound_dataset().await;
    let fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "title",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;
    let body_groups = if different_segment_counts {
        vec![fragments.clone()]
    } else {
        vec![vec![fragments[1]], vec![fragments[0]]]
    };
    create_fragmented_fts_index_with_groups(&mut dataset, "body", true, body_groups).await;
    let title = load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body = load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(title.len(), 2);
    assert_eq!(body.len(), if different_segment_counts { 1 } else { 2 });
    let positive: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_match_query("alpha", "title", 2.0)),
        (Occur::Should, compound_match_query("gamma", "body", 3.0)),
    ])
    .into();
    let query = if is_boost {
        BoostQuery::new(
            positive,
            compound_match_query("optional", "body", 1.0),
            Some(0.5),
        )
        .into()
    } else {
        positive
    };
    let ids = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let row_ids: HashMap<_, _> = (0..ids.num_rows())
        .map(|row| {
            (
                ids["id"].as_primitive::<Int32Type>().value(row),
                ids[ROW_ID].as_primitive::<UInt64Type>().value(row),
            )
        })
        .collect();
    let row_id = |id: i32| row_ids[&id];
    let candidates = arrow_array::record_batch!((
        ROW_ID,
        UInt64,
        (0..10)
            .filter(|id| *id != 1)
            .map(row_id)
            .collect::<Vec<_>>()
    ))
    .unwrap();
    let source =
        MemorySourceConfig::try_new_exec(&[vec![candidates.clone()]], candidates.schema(), None)
            .unwrap();
    let columns = vec![("body".to_owned(), body), ("title".to_owned(), title)];
    let expected_selection = columns
        .iter()
        .map(|(column, segments)| {
            (
                column.clone(),
                segments
                    .iter()
                    .map(|segment| segment.uuid)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let mut oracle = independent_compound_fts_oracle(&dataset, &query).await;
    assert!(
        oracle.remove(&row_id(1)).is_some(),
        "prefilter must exclude a real candidate"
    );
    assert!(
        oracle.remove(&row_id(4)).is_some(),
        "external mask must exclude another candidate"
    );
    let mut expected = sorted_compound_fts_oracle(oracle);
    assert!(expected.len() > 3);
    expected.truncate(3);

    let original = CrossColumnCompoundQueryExec::new_with_segments(
        Arc::new(dataset),
        query,
        FtsSearchParams::default().with_limit(Some(3)),
        PreFilterSource::filtered_rows(source).unwrap(),
        columns,
    )
    .unwrap()
    .with_external_mask(Some(Arc::new(RowAddrMask::from_block(
        RowAddrTreeMap::from_iter([row_id(4)]),
    ))));
    let restored = reconstruct(&original);
    let actual_selection = restored
        .column_segments()
        .map(|(column, segments)| {
            (
                column.to_owned(),
                segments
                    .iter()
                    .map(|segment| segment.uuid)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(actual_selection, expected_selection);
    let actual = execute(Arc::new(restored)).await.unwrap();
    assert_eq!(actual, execute(Arc::new(original)).await.unwrap());
    assert_scored_rows_close("reconstructed cross-column state", &actual, &expected);
}

#[tokio::test]
async fn composition_cross_column_keeps_granularity_validation() {
    let mut title = GenericListBuilder::<i32, _>::new(GenericStringBuilder::<i32>::new());
    title.values().append_value("alpha");
    title.append(true);
    title.append(false);
    let batch = RecordBatch::try_from_iter([
        ("title", Arc::new(title.finish()) as ArrayRef),
        (
            "body",
            Arc::new(StringArray::from(vec!["gamma", "gamma"])) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    for (column, granularity) in [
        ("title", DocumentGranularity::ListElement),
        ("body", DocumentGranularity::Row),
    ] {
        dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default().document_granularity(granularity),
                true,
            )
            .await
            .unwrap();
    }
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("alpha", "title", 1.0)),
        (Occur::Must, compound_match_query("gamma", "body", 1.0)),
    ])
    .into();
    let columns = vec![
        (
            "title".into(),
            load_segments(&dataset, "title", DocumentGranularity::ListElement)
                .await
                .unwrap()
                .unwrap(),
        ),
        (
            "body".into(),
            load_segments(&dataset, "body", DocumentGranularity::Row)
                .await
                .unwrap()
                .unwrap(),
        ),
    ];
    let original = CrossColumnCompoundQueryExec::new_with_segments(
        Arc::new(dataset),
        query,
        FtsSearchParams::default().with_limit(Some(2)),
        PreFilterSource::None,
        columns,
    )
    .unwrap();
    let error = execute(Arc::new(reconstruct(&original))).await.unwrap_err();
    assert!(
        matches!(error, datafusion::error::DataFusionError::Execution(_)),
        "{error}"
    );
    assert!(
        error.to_string().contains("ListElement") && error.to_string().contains("Row"),
        "{error}"
    );
}

#[rstest]
#[case::boolean_physical(false, false)]
#[case::boost_physical(true, false)]
#[case::boolean_stable(false, true)]
#[case::boost_stable(true, true)]
#[tokio::test]
async fn composition_cross_column_base_scorers_distributed_parity(
    #[case] is_boost: bool,
    #[case] enable_stable_row_ids: bool,
) {
    let batch = arrow_array::record_batch!(
        (
            "title",
            Utf8,
            [
                "alpha quick brown fox",
                "alpha quick fox brown",
                "quick brown fox",
                "tie",
                "alpha blocked",
                "noise",
                "alpha quick brown",
                "tie",
                "alpha",
                "noise"
            ]
        ),
        (
            "body",
            Utf8,
            [
                "gamma",
                "gamma gamma optional",
                "gamma",
                "tiebody",
                "gamma blocked",
                "gamma optional",
                "noise",
                "tiebody",
                "optional",
                "blocked"
            ]
        ),
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 5,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    assert_eq!(fragments.len(), 2);

    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "title",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "body",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;

    let title_segments = load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body_segments = load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(title_segments.len(), 2);
    assert_eq!(body_segments.len(), 2);

    let title_indices = open_column_indices(&dataset, "title", &title_segments).await;
    let body_indices = open_column_indices(&dataset, "body", &body_segments).await;
    let exact_params = FtsSearchParams::default().with_fuzziness(Some(0));
    let mut title_tokenizer = title_indices[0].tokenizer();
    let mut body_tokenizer = body_indices[0].tokenizer();
    let title_tokens = try_collect_query_tokens("alpha", &mut title_tokenizer).unwrap();
    let body_tokens = try_collect_query_tokens("gamma optional", &mut body_tokenizer).unwrap();
    let title_scorer = Arc::new(
        build_global_bm25_scorer(&title_indices, &title_tokens, &exact_params, None)
            .await
            .unwrap(),
    );
    let body_scorer = Arc::new(
        build_global_bm25_scorer(&body_indices, &body_tokens, &exact_params, None)
            .await
            .unwrap(),
    );
    let base_scorers = HashMap::from([
        ("title".to_owned(), title_scorer),
        ("body".to_owned(), body_scorer),
    ]);

    let positive: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_match_query("alpha", "title", 2.0)),
        (Occur::Should, compound_match_query("gamma", "body", 3.0)),
    ])
    .into();
    let query = if is_boost {
        BoostQuery::new(
            positive,
            compound_match_query("optional", "body", 1.0),
            Some(0.5),
        )
        .into()
    } else {
        positive
    };

    let dataset = Arc::new(dataset);
    let limit = 10;
    let mut full_exec = CrossColumnCompoundQueryExec::new_with_segments(
        dataset.clone(),
        query.clone(),
        FtsSearchParams::default().with_limit(Some(limit)),
        PreFilterSource::None,
        vec![
            ("title".to_owned(), title_segments.clone()),
            ("body".to_owned(), body_segments.clone()),
        ],
    )
    .unwrap();
    if enable_stable_row_ids {
        full_exec = full_exec.with_stable_row_id_tiebreak();
    }
    let expected = execute(Arc::new(full_exec)).await.unwrap();
    assert!(!expected.is_empty());

    // Run each worker on one fragment's segment per column with injected global
    // scorers, preserving the override through reconstruction and `with_limit`.
    let mut merged = Vec::new();
    for shard in 0..2 {
        let mut worker = CrossColumnCompoundQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            FtsSearchParams::default().with_limit(Some(2)),
            PreFilterSource::None,
            vec![
                ("title".to_owned(), vec![title_segments[shard].clone()]),
                ("body".to_owned(), vec![body_segments[shard].clone()]),
            ],
        )
        .unwrap()
        .with_base_scorers(base_scorers.clone());
        let mut rebuilt = reconstruct(&worker).with_limit(limit);
        if enable_stable_row_ids {
            worker = worker.with_stable_row_id_tiebreak();
            rebuilt = rebuilt.with_stable_row_id_tiebreak();
        }
        assert!(rebuilt.base_scorers().is_some());
        assert!(rebuilt.prepared_leaves().is_none());

        let shard_rows = execute(Arc::new(rebuilt)).await.unwrap();
        let worker_rows = execute(Arc::new(worker.with_limit(limit))).await.unwrap();
        assert_eq!(shard_rows, worker_rows);

        if shard == 0 {
            let local_only = CrossColumnCompoundQueryExec::new_with_segments(
                dataset.clone(),
                query.clone(),
                FtsSearchParams::default().with_limit(Some(limit)),
                PreFilterSource::None,
                vec![
                    ("title".to_owned(), vec![title_segments[0].clone()]),
                    ("body".to_owned(), vec![body_segments[0].clone()]),
                ],
            )
            .unwrap();
            let local_rows = execute(Arc::new(local_only)).await.unwrap();
            assert_ne!(
                local_rows, shard_rows,
                "injected global scorers must change shard-local BM25 scores"
            );
        }
        merged.extend(shard_rows);
    }

    merged.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    merged.truncate(limit);
    assert_eq!(merged, expected);
}

#[tokio::test]
async fn composition_cross_column_prepared_leaves_fuzzy_segment_subset() {
    // Fragment 0 has "hat" (edit distance 1 from "cat"); fragment 1 has "bat"
    // (edit distance 1 from "cat", lexicographically before "hat"). With
    // max_expansions=1, global expansion selects ["bat"], while shard 0 alone
    // would select ["hat"].
    let batch = arrow_array::record_batch!(
        ("title", Utf8, ["hat", "hat", "bat", "noise"]),
        ("body", Utf8, ["gamma", "noise", "gamma", "gamma"]),
        ("id", Int32, [0, 1, 2, 3])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    assert_eq!(fragments.len(), 2);

    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "title",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "body",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;

    let title_segments = load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body_segments = load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let title_indices = open_column_indices(&dataset, "title", &title_segments).await;
    let body_indices = open_column_indices(&dataset, "body", &body_segments).await;

    let title_leaf = MatchQuery::new("cat".to_owned())
        .with_column(Some("title".to_owned()))
        .with_fuzziness(Some(1))
        .with_max_expansions(1);
    let body_leaf = MatchQuery::new("gamma".to_owned())
        .with_column(Some("body".to_owned()))
        .with_fuzziness(Some(0));
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Should, title_leaf.into()),
        (Occur::Should, body_leaf.into()),
    ])
    .into();

    let prepared_title = Arc::new(
        prepare_bm25_query_with_operator(
            &title_indices,
            Tokens::new(vec!["cat".to_owned()], DocType::Text),
            &FtsSearchParams::default()
                .with_fuzziness(Some(1))
                .with_max_expansions(1),
            Operator::Or,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared_body = Arc::new(
        prepare_bm25_query_with_operator(
            &body_indices,
            Tokens::new(vec!["gamma".to_owned()], DocType::Text),
            &FtsSearchParams::default().with_fuzziness(Some(0)),
            Operator::Or,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared_leaves = vec![prepared_title.clone(), prepared_body.clone()];

    let dataset = Arc::new(dataset);
    let params = FtsSearchParams::default().with_limit(Some(4));
    let full_exec = CrossColumnCompoundQueryExec::new_with_segments(
        dataset.clone(),
        query.clone(),
        params.clone(),
        PreFilterSource::None,
        vec![
            ("title".to_owned(), title_segments.clone()),
            ("body".to_owned(), body_segments.clone()),
        ],
    )
    .unwrap();
    let expected = execute(Arc::new(full_exec)).await.unwrap();

    // Scorer-only override on a fuzzy segment subset must be rejected.
    let scorer_only_subset = CrossColumnCompoundQueryExec::new_with_segments(
        dataset.clone(),
        query.clone(),
        params.clone(),
        PreFilterSource::None,
        vec![
            ("title".to_owned(), vec![title_segments[0].clone()]),
            ("body".to_owned(), vec![body_segments[0].clone()]),
        ],
    )
    .unwrap()
    .with_base_scorers(HashMap::from([
        ("title".to_owned(), prepared_title.scorer().clone()),
        ("body".to_owned(), prepared_body.scorer().clone()),
    ]));
    let error = execute(Arc::new(scorer_only_subset)).await.unwrap_err();
    assert!(
        matches!(error, datafusion::error::DataFusionError::Execution(_)),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("fuzzy CrossColumnCompoundQueryExec cannot use a scorer-only override over a segment subset for column 'title'"),
        "{error}"
    );

    // Prepared leaves preserve the canonical vocabulary ("bat") on both shards.
    let mut merged = Vec::new();
    for shard in 0..2 {
        let worker = CrossColumnCompoundQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![
                ("title".to_owned(), vec![title_segments[shard].clone()]),
                ("body".to_owned(), vec![body_segments[shard].clone()]),
            ],
        )
        .unwrap()
        .with_prepared_leaves(prepared_leaves.clone());
        let rebuilt = reconstruct(&worker);
        assert!(rebuilt.prepared_leaves().is_some());
        assert!(rebuilt.base_scorers().is_none());
        merged.extend(execute(Arc::new(rebuilt)).await.unwrap());
    }
    merged.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    assert_eq!(merged, expected);
}

#[tokio::test]
async fn composition_cross_column_scorer_override_validation() {
    let mut dataset = write_cross_column_compound_dataset().await;
    let fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "title",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "body",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;

    let title_segments = load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body_segments = load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_match_query("tie", "title", 1.0)),
        (Occur::Should, compound_match_query("tiebody", "body", 1.0)),
    ])
    .into();
    let dataset = Arc::new(dataset);
    let make_exec = |limit: usize| {
        CrossColumnCompoundQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            FtsSearchParams::default().with_limit(Some(limit)),
            PreFilterSource::None,
            vec![
                ("title".to_owned(), title_segments.clone()),
                ("body".to_owned(), body_segments.clone()),
            ],
        )
        .unwrap()
    };

    let body_indices = open_column_indices(&dataset, "body", &body_segments).await;
    let mut body_tokenizer = body_indices[0].tokenizer();
    let body_tie_token = try_collect_query_tokens("tiebody", &mut body_tokenizer)
        .unwrap()
        .get_token(0)
        .to_owned();
    let custom_title = Arc::new(MemBM25Scorer::new(
        500,
        100,
        HashMap::from([("tie".to_owned(), 2)]),
    ));
    let custom_body = Arc::new(MemBM25Scorer::new(
        800,
        100,
        HashMap::from([(body_tie_token.clone(), 2)]),
    ));
    let dummy_prepared = Arc::new(PreparedBm25Query::from_parts(
        Arc::new(Tokens::new(vec!["tie".to_owned()], DocType::Text)),
        custom_title.clone(),
        true,
    ));

    // Setting one override clears the other.
    let exec = make_exec(2)
        .with_base_scorers(HashMap::from([
            ("title".to_owned(), custom_title.clone()),
            ("body".to_owned(), custom_body.clone()),
        ]))
        .with_prepared_leaves(vec![dummy_prepared.clone()]);
    assert!(exec.base_scorers().is_none());
    assert_eq!(exec.prepared_leaves().map(<[_]>::len), Some(1));
    let exec = exec.with_base_scorers(HashMap::from([
        ("title".to_owned(), custom_title.clone()),
        ("body".to_owned(), custom_body.clone()),
    ]));
    assert!(exec.prepared_leaves().is_none());
    assert!(exec.base_scorers().is_some());

    // Missing column is rejected.
    let err = execute(Arc::new(make_exec(2).with_base_scorers(HashMap::from([(
        "title".to_owned(),
        custom_title.clone(),
    )]))))
    .await
    .unwrap_err();
    assert!(
        matches!(err, datafusion::error::DataFusionError::Execution(_)),
        "{err}"
    );
    assert!(err.to_string().contains("missing column 'body'"), "{err}");

    // Missing token is rejected.
    let err = execute(Arc::new(make_exec(2).with_base_scorers(HashMap::from([
        ("title".to_owned(), custom_title.clone()),
        (
            "body".to_owned(),
            Arc::new(MemBM25Scorer::new(800, 100, HashMap::new())),
        ),
    ]))))
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains(&format!(
            "column 'body' is missing compound FTS token '{body_tie_token}'"
        )),
        "{err}"
    );

    // Mismatched prepared leaves count is rejected.
    let err = execute(Arc::new(
        make_exec(2).with_prepared_leaves(vec![dummy_prepared]),
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(err, datafusion::error::DataFusionError::Execution(_)),
        "{err}"
    );
    assert!(
        err.to_string()
            .contains("prepared leaves count (1) does not match query leaf count (2)"),
        "{err}"
    );
}

#[rstest]
#[case::explicit_fuzziness("quick cat", "hat", "bat", Some(1), false)]
#[case::auto_fuzziness("quick cats", "hats", "bats", None, false)]
#[case::last_as_prefix("quick bat", "hat", "bat", Some(0), true)]
#[tokio::test]
async fn composition_cross_column_phrase_expansion_subset_requires_prepared_leaves(
    #[case] phrase_terms: &str,
    #[case] local_word: &str,
    #[case] global_word: &str,
    #[case] fuzziness: Option<u32>,
    #[case] last_as_prefix: bool,
) {
    let frag0_title = format!("quick {local_word}");
    let frag1_title = format!("quick {global_word}");
    let batch = arrow_array::record_batch!(
        (
            "title",
            Utf8,
            [frag0_title.as_str(), "noise", frag1_title.as_str(), "noise"]
        ),
        ("body", Utf8, ["gamma", "noise", "gamma", "noise"]),
        ("id", Int32, [0, 1, 2, 3])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    assert_eq!(fragments.len(), 2);

    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "title",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "body",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;

    let title_segments = load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body_segments = load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let title_indices = open_column_indices(&dataset, "title", &title_segments).await;
    let body_indices = open_column_indices(&dataset, "body", &body_segments).await;

    // An optional exact Match puts `local_word` into the column's global scorer,
    // while the required Phrase inherits top-level `fuzziness`/`last_as_prefix`.
    // The 2-term phrase shares `max_expansions=2` across positions: "quick" takes
    // 1 slot and the second term gets 1 slot, so globally it selects `global_word`
    // and excludes `local_word`.
    let phrase_leaf = PhraseQuery::new(phrase_terms.to_owned())
        .with_column(Some("title".to_owned()))
        .with_slop(0);
    let optional_title_leaf = MatchQuery::new(local_word.to_owned())
        .with_column(Some("title".to_owned()))
        .with_fuzziness(Some(0));
    let body_leaf = MatchQuery::new("gamma".to_owned())
        .with_column(Some("body".to_owned()))
        .with_fuzziness(Some(0));
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, phrase_leaf.into()),
        (Occur::Should, optional_title_leaf.into()),
        (Occur::Should, body_leaf.into()),
    ])
    .into();
    let params = FtsSearchParams::default()
        .with_limit(Some(4))
        .with_fuzziness(fuzziness)
        .with_max_expansions(2)
        .with_last_as_prefix(last_as_prefix);

    let mut title_tokenizer = title_indices[0].tokenizer();
    let mut body_tokenizer = body_indices[0].tokenizer();
    let phrase_tokens = try_collect_query_tokens(phrase_terms, &mut title_tokenizer).unwrap();
    let optional_title_tokens = try_collect_query_tokens(local_word, &mut title_tokenizer).unwrap();
    let body_tokens = try_collect_query_tokens("gamma", &mut body_tokenizer).unwrap();

    let prepared_phrase = Arc::new(
        prepare_bm25_query_with_operator(
            &title_indices,
            phrase_tokens,
            &params.clone().with_limit(None).with_phrase_slop(Some(0)),
            Operator::And,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared_optional_title = Arc::new(
        prepare_bm25_query_with_operator(
            &title_indices,
            optional_title_tokens,
            &FtsSearchParams::default().with_fuzziness(Some(0)),
            Operator::Or,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let prepared_body = Arc::new(
        prepare_bm25_query_with_operator(
            &body_indices,
            body_tokens,
            &FtsSearchParams::default().with_fuzziness(Some(0)),
            Operator::Or,
            None,
            None,
        )
        .await
        .unwrap(),
    );

    // Combine every token in `"title"` (including `local_word`) into a global
    // scorer so the subset check—not missing-token rejection—must catch it.
    let mut all_title_tokens = prepared_phrase.scorer().token_docs.clone();
    all_title_tokens.extend(prepared_optional_title.scorer().token_docs.clone());
    let title_scorer = Arc::new(MemBM25Scorer::new(
        prepared_phrase.scorer().total_tokens,
        prepared_phrase.scorer().num_docs,
        all_title_tokens,
    ));

    let dataset = Arc::new(dataset);
    let full_exec = CrossColumnCompoundQueryExec::new_with_segments(
        dataset.clone(),
        query.clone(),
        params.clone(),
        PreFilterSource::None,
        vec![
            ("title".to_owned(), title_segments.clone()),
            ("body".to_owned(), body_segments.clone()),
        ],
    )
    .unwrap();
    let expected = execute(Arc::new(full_exec)).await.unwrap();
    assert_eq!(
        expected.len(),
        1,
        "only fragment 1 matches the global phrase"
    );

    // Scorer-only override on shard 0 must be rejected even though the global
    // scorer contains `local_word`.
    let scorer_only_subset = CrossColumnCompoundQueryExec::new_with_segments(
        dataset.clone(),
        query.clone(),
        params.clone(),
        PreFilterSource::None,
        vec![
            ("title".to_owned(), vec![title_segments[0].clone()]),
            ("body".to_owned(), vec![body_segments[0].clone()]),
        ],
    )
    .unwrap()
    .with_base_scorers(HashMap::from([
        ("title".to_owned(), title_scorer),
        ("body".to_owned(), prepared_body.scorer().clone()),
    ]));
    let error = execute(Arc::new(scorer_only_subset)).await.unwrap_err();
    assert!(
        matches!(error, datafusion::error::DataFusionError::Execution(_)),
        "{error}"
    );
    assert!(
        error.to_string().contains(
            "fuzzy CrossColumnCompoundQueryExec cannot use a scorer-only override over a segment subset for column 'title'"
        ),
        "{error}"
    );

    // Prepared leaves follow `collect_leaf_queries` DFS order for `BooleanQuery`:
    // `should` leaves first, then `must`, then `must_not`.
    let prepared_leaves = vec![prepared_optional_title, prepared_body, prepared_phrase];
    let mut merged = Vec::new();
    for shard in 0..2 {
        let worker = CrossColumnCompoundQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![
                ("title".to_owned(), vec![title_segments[shard].clone()]),
                ("body".to_owned(), vec![body_segments[shard].clone()]),
            ],
        )
        .unwrap()
        .with_prepared_leaves(prepared_leaves.clone());
        let rows = execute(Arc::new(reconstruct(&worker))).await.unwrap();
        if shard == 0 {
            assert!(
                rows.is_empty(),
                "shard 0 must not match local phrase expansion"
            );
        }
        merged.extend(rows);
    }
    assert_eq!(merged, expected);
}

#[rstest]
#[case::base_scorers(false)]
#[case::prepared_leaves(true)]
#[tokio::test]
async fn composition_cross_column_tie_replay_preserves_scorer_override(
    #[case] use_prepared_leaves: bool,
) {
    // Stable row IDs enable tie completion (`widen_limit_for_tie_rerank` adds
    // 128 to `limit = 1`, giving `searched = 129`). With 140 identical-score
    // rows under default address ordering (without `with_stable_row_id_tiebreak`),
    // `cutoff_tie_unresolved` fires and replays with `exhaustive_limit`.
    let num_rows = 140usize;
    let titles = vec!["tie"; num_rows];
    let bodies = vec!["tiebody"; num_rows];
    let ids: Vec<i32> = (0..num_rows as i32).collect();
    let batch = arrow_array::record_batch!(
        ("title", Utf8, titles),
        ("body", Utf8, bodies),
        ("id", Int32, ids)
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 70,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    assert_eq!(fragments.len(), 2);

    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "title",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "body",
        true,
        vec![vec![fragments[0]], vec![fragments[1]]],
    )
    .await;

    let title_segments = load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body_segments = load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let body_indices = open_column_indices(&dataset, "body", &body_segments).await;
    let mut body_tokenizer = body_indices[0].tokenizer();
    let body_tie_token = try_collect_query_tokens("tiebody", &mut body_tokenizer)
        .unwrap()
        .get_token(0)
        .to_owned();

    let query: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_match_query("tie", "title", 1.0)),
        (Occur::Should, compound_match_query("tiebody", "body", 1.0)),
    ])
    .into();
    let custom_title = Arc::new(MemBM25Scorer::new(
        5_000,
        1_000,
        HashMap::from([("tie".to_owned(), 2)]),
    ));
    let custom_body = Arc::new(MemBM25Scorer::new(
        8_000,
        1_000,
        HashMap::from([(body_tie_token.clone(), 2)]),
    ));

    let dataset = Arc::new(dataset);
    let make_exec = |limit: usize| {
        CrossColumnCompoundQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            FtsSearchParams::default().with_limit(Some(limit)),
            PreFilterSource::None,
            vec![
                ("title".to_owned(), title_segments.clone()),
                ("body".to_owned(), body_segments.clone()),
            ],
        )
        .unwrap()
    };
    let apply_override = |exec: CrossColumnCompoundQueryExec| {
        if use_prepared_leaves {
            exec.with_prepared_leaves(vec![
                Arc::new(PreparedBm25Query::from_parts(
                    Arc::new(Tokens::new(vec!["tie".to_owned()], DocType::Text)),
                    custom_title.clone(),
                    true,
                )),
                Arc::new(PreparedBm25Query::from_parts(
                    Arc::new(Tokens::new(vec![body_tie_token.clone()], DocType::Text)),
                    custom_body.clone(),
                    true,
                )),
            ])
        } else {
            exec.with_base_scorers(HashMap::from([
                ("title".to_owned(), custom_title.clone()),
                ("body".to_owned(), custom_body.clone()),
            ]))
        }
    };

    let replayed_top1 = execute(Arc::new(apply_override(make_exec(1))))
        .await
        .unwrap();
    let exhaustive_injected = execute(Arc::new(apply_override(make_exec(num_rows))))
        .await
        .unwrap();
    let local_top1 = execute(Arc::new(make_exec(1))).await.unwrap();

    assert_eq!(exhaustive_injected.len(), num_rows);
    assert_eq!(replayed_top1.len(), 1);
    assert_eq!(replayed_top1[0], exhaustive_injected[0]);
    assert_ne!(
        replayed_top1[0].1, local_top1[0].1,
        "cutoff-tie replay must preserve injected scorer instead of falling back to local stats"
    );
}
