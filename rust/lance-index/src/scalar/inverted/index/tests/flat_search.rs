// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_core::{ROW_ADDR, ROW_ADDR_FIELD};

#[rstest::rstest]
#[case::or(Operator::Or, None, vec![0, 1, 2])]
#[case::and(Operator::And, None, vec![0, 2])]
#[case::phrase(Operator::And, Some(0), vec![0])]
#[tokio::test]
async fn flat_bm25_batches_preserve_full_corpus_scores(
    #[case] operator: Operator,
    #[case] phrase_slop: Option<u32>,
    #[case] expected_rows: Vec<u64>,
    #[values(false, true)] split_input: bool,
    #[values(DocumentGranularity::Row, DocumentGranularity::ListElement)]
    document_granularity: DocumentGranularity,
) {
    // Whitespace forces more than one tokenization chunk without changing the
    // hand-counted corpus. Nonmatching rows must still affect normalization.
    let padding = " ".repeat(140_000);
    let docs = [
        "alpha alpha beta",
        "alpha gamma",
        "beta alpha",
        "filler filler filler",
    ]
    .map(|text| Some(format!("{text}{padding}")))
    .into_iter()
    .chain([None, Some(String::new())])
    .collect::<Vec<_>>();
    let mut batch = arrow_array::record_batch!(
        ("text", Utf8, docs),
        ("_rowaddr", UInt64, vec![0_u64, 1, 2, 3, 4, 5])
    )
    .unwrap();
    if document_granularity.is_list_element() {
        batch = batch
            .try_with_column(
                Field::new(doc_index_storage_column(0), DataType::UInt32, false),
                Arc::new(UInt32Array::from(vec![0, 1, 2, 3, 4, 5])),
            )
            .unwrap();
    }
    let input_batches = if split_input {
        (0..batch.num_rows()).map(|i| batch.slice(i, 1)).collect()
    } else {
        vec![batch.clone()]
    };
    let input = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter(input_batches.into_iter().map(Ok)),
    ));
    let base = MemBM25Scorer::new(
        12,
        4,
        HashMap::from([("alpha".into(), 2), ("beta".into(), 1)]),
    );
    let (output, scorer) = flat_bm25_search_stream_with_options_and_scorer(
        input,
        "text".into(),
        "alpha beta".into(),
        InvertedIndexParams::default().stem(false).build().unwrap(),
        Some(base),
        FlatBm25SearchOptions {
            target_batch_size: 1,
            elapsed_compute: None,
            document_granularity,
            operator,
            boost: 2.0,
            phrase_slop,
        },
    )
    .await
    .unwrap();
    let num_docs = if document_granularity.is_list_element() {
        10
    } else {
        8
    };
    assert_eq!(scorer.num_docs(), num_docs);
    assert_eq!(scorer.total_tokens, 22);
    assert_eq!(scorer.num_docs_containing_token("alpha"), 5);
    assert_eq!(scorer.num_docs_containing_token("beta"), 3);
    let batches = output.try_collect::<Vec<_>>().await.unwrap();
    let mut actual_rows = Vec::new();
    for batch in batches {
        assert_eq!(batch.num_rows(), 1);
        let row = batch[ROW_ADDR].as_primitive::<UInt64Type>().value(0);
        actual_rows.push(row);
        if document_granularity.is_list_element() {
            let coordinates = batch.column(1).as_list::<i32>().value(0);
            assert_eq!(
                coordinates.as_primitive::<UInt32Type>().values(),
                &[row as u32]
            );
        }
        let (length, frequencies) = match row {
            0 => (3.0_f32, [2.0_f32, 1.0]),
            1 => (2.0, [1.0, 0.0]),
            2 => (2.0, [1.0, 1.0]),
            _ => panic!("unexpected result row {row}"),
        };
        let norm = 1.2 * (0.25 + 0.75 * length / (22.0 / num_docs as f32));
        let expected = frequencies
            .into_iter()
            .zip([5.0_f32, 3.0])
            .map(|(frequency, df)| {
                ((num_docs as f32 - df + 0.5) / (df + 0.5) + 1.0).ln()
                    * (frequency * 2.2 / (frequency + norm))
            })
            .sum::<f32>()
            * 2.0;
        assert!((batch["_score"].as_primitive::<Float32Type>().value(0) - expected).abs() < 1e-6);
    }
    assert_eq!(actual_rows, expected_rows);
}

#[rstest::rstest]
#[tokio::test]
async fn flat_bm25_empty_input_preserves_base_statistics(#[values(false, true)] empty_batch: bool) {
    let batch = arrow_array::record_batch!(
        ("text", Utf8, Vec::<String>::new()),
        ("_rowaddr", UInt64, Vec::<u64>::new())
    )
    .unwrap();
    let input = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter(empty_batch.then_some(Ok(batch))),
    ));
    let (output, scorer) = flat_bm25_search_stream_with_options_and_scorer(
        input,
        "text".into(),
        "alpha beta".into(),
        InvertedIndexParams::default().stem(false).build().unwrap(),
        Some(MemBM25Scorer::new(
            12,
            4,
            HashMap::from([("alpha".into(), 2)]),
        )),
        FlatBm25SearchOptions {
            target_batch_size: 1,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::Or,
            boost: 1.0,
            phrase_slop: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(scorer.num_docs(), 4);
    assert_eq!(scorer.total_tokens, 12);
    assert_eq!(scorer.num_docs_containing_token("alpha"), 2);
    assert_eq!(scorer.num_docs_containing_token("beta"), 0);
    assert!(output.try_collect::<Vec<_>>().await.unwrap().is_empty());
}

#[rstest::rstest]
#[case::bigrams(2, 2, 0)]
#[case::mixed_lengths(1, 3, 0)]
#[case::fuzzy_bigrams(2, 2, 1)]
#[tokio::test]
async fn test_ngram_phrase_preserves_positions_indexed_and_flat(
    #[case] min_length: u32,
    #[case] max_length: u32,
    #[case] fuzziness: u32,
    #[values(false, true)] is_prepared: bool,
) {
    let params = InvertedIndexParams::default()
        .base_tokenizer("ngram".into())
        .ngram_min_length(min_length)
        .ngram_max_length(max_length)
        .with_position(true)
        .num_workers(1);
    let batch = arrow_array::record_batch!(
        ("doc", Utf8, vec![Some("abcd"), Some("zz"), None, Some("")]),
        ("_rowaddr", UInt64, vec![1_u64, 2, 3, 4])
    )
    .unwrap();
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    InvertedIndexBuilder::new(params.clone())
        .update(
            Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch.clone())]),
            )),
            store.as_ref(),
            None,
        )
        .await
        .unwrap();
    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    let tokens = try_collect_query_tokens("abcd", &mut params.build().unwrap()).unwrap();
    let search_params = Arc::new(
        FtsSearchParams::new()
            .with_phrase_slop(Some(0))
            .with_fuzziness(Some(fuzziness)),
    );
    let (indexed_rows, _) = if is_prepared {
        let prepared = crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens,
            &search_params,
            None,
            None,
        )
        .await
        .unwrap();
        index
            .bm25_search_prepared(
                Arc::new(prepared),
                search_params,
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
    } else {
        index
            .bm25_search(
                Arc::new(tokens),
                search_params,
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap()
    };
    let flat_rows =
        flat_full_text_search(&[&batch], "doc", "\"abcd\"", Some(params.build().unwrap())).unwrap();
    let (result, _) = flat_bm25_search_stream_with_options_and_scorer(
        Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter(vec![Ok(batch.clone())]),
        )),
        "doc".into(),
        "abcd".into(),
        params.build().unwrap(),
        None,
        FlatBm25SearchOptions {
            target_batch_size: 10,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::And,
            boost: 1.0,
            phrase_slop: Some(0),
        },
    )
    .await
    .unwrap();
    let batches: Vec<_> = result.try_collect().await.unwrap();
    let scored_flat_rows = batches
        .iter()
        .flat_map(|batch| batch[ROW_ADDR].as_primitive::<UInt64Type>().values())
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(
        (indexed_rows, flat_rows, scored_flat_rows),
        (vec![1], vec![1], vec![1])
    );
}

#[cfg(feature = "tokenizer-jieba")]
#[rstest::rstest]
#[case::exact(0)]
#[case::sloppy(1)]
#[tokio::test]
async fn flat_phrase_handles_unordered_jieba_positions(#[case] slop: u32) {
    let mut jieba = jieba_rs::Jieba::empty();
    jieba.add_word("NGP渗透率", Some(1_000_000), None);
    jieba.add_word("渗透", Some(10_000), None);
    jieba.add_word("透率", Some(10_000), None);
    let analyzer = lance_tokenizer::JiebaTokenizer::new(jieba).analyzer();
    let tokenizer: Box<dyn LanceTokenizer> = Box::new(
        crate::scalar::inverted::tokenizer::document_tokenizer::TextTokenizer::new(analyzer),
    );
    let batch = arrow_array::record_batch!(
        (
            "doc",
            Utf8,
            vec![Some("NGP渗透率"), Some("渗透"), None, Some("")]
        ),
        ("_rowaddr", UInt64, vec![1_u64, 2, 3, 4])
    )
    .unwrap();
    let direct =
        flat_full_text_search(&[&batch], "doc", "\"NGP渗透率\"", Some(tokenizer.clone())).unwrap();
    let (result, _) = flat_bm25_search_stream_with_options_and_scorer(
        Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter(vec![Ok(batch)]),
        )),
        "doc".into(),
        "NGP渗透率".into(),
        tokenizer,
        None,
        FlatBm25SearchOptions {
            target_batch_size: 10,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::And,
            boost: 1.0,
            phrase_slop: Some(slop),
        },
    )
    .await
    .unwrap();
    let batches = result.try_collect::<Vec<_>>().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    let scored_rows = scored[ROW_ADDR].as_primitive::<UInt64Type>().values();
    assert_eq!(
        (direct.as_slice(), scored_rows.as_ref()),
        (&[1_u64][..], &[1_u64][..])
    );
}

#[rstest::rstest]
#[case::exact(12, 0, true)]
#[case::too_close(11, 1, false)]
#[case::too_far(13, 0, false)]
#[case::within_slop(13, 1, true)]
fn flat_phrase_handles_unordered_alternatives_and_gaps(
    #[case] end_position: u32,
    #[case] slop: u32,
    #[case] expected: bool,
) {
    let tokens = Tokens::with_positions(
        vec!["end".into(), "start".into(), "alternative".into()],
        vec![2, 0, 2],
        DocType::Text,
    );
    let groups = query_position_groups(&tokens, true);
    let document_positions = [vec![], vec![10], vec![end_position]];
    assert_eq!(
        phrase_matches_positions(&tokens, &groups, &document_positions, slop),
        expected
    );
}

#[rstest::rstest]
#[case::bigrams((2, 2), "abcd", 0, &[1, 6], &[1, 2, 3, 4, 6, 7])]
#[case::mixed_lengths((1, 3), "abcd", 0, &[1], &[1, 2, 3, 4, 6, 7])]
#[case::missing_ngram((2, 2), "abcde", 0, &[], &[1, 2, 3, 4, 6, 7])]
#[case::repeated_ngram((2, 2), "abab", 0, &[7], &[1, 2, 6, 7])]
#[case::fuzzy_bigrams((2, 2), "abxd", 1, &[1, 6], &[1, 2, 3, 4, 6, 7])]
#[tokio::test]
async fn test_ngram_match_requires_all_terms_indexed_and_flat(
    #[case] ngram_lengths: (u32, u32),
    #[case] query: &str,
    #[case] fuzziness: u32,
    #[case] expected_and: &[u64],
    #[case] expected_or: &[u64],
    #[values(false, true)] with_position: bool,
    #[values(false, true)] is_prepared: bool,
) {
    let params = InvertedIndexParams::default()
        .base_tokenizer("ngram".into())
        .ngram_min_length(ngram_lengths.0)
        .ngram_max_length(ngram_lengths.1)
        .with_position(with_position)
        .num_workers(1);
    let batch = arrow_array::record_batch!(
        (
            "doc",
            Utf8,
            vec![
                Some("abcd"),
                Some("ab"),
                Some("bc"),
                Some("cd"),
                Some("zz"),
                Some("ab bc cd"),
                Some("abab"),
                None,
                Some("")
            ]
        ),
        ("_rowaddr", UInt64, (1..=9).collect::<Vec<u64>>())
    )
    .unwrap();
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    InvertedIndexBuilder::new(params.clone())
        .update(
            Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch.clone())]),
            )),
            store.as_ref(),
            None,
        )
        .await
        .unwrap();
    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    for (operator, expected) in [(Operator::And, expected_and), (Operator::Or, expected_or)] {
        let tokens =
            Arc::new(try_collect_query_tokens(query, &mut params.build().unwrap()).unwrap());
        let search_params = Arc::new(
            FtsSearchParams::new()
                .with_limit(Some(10))
                .with_fuzziness(Some(fuzziness)),
        );
        let (mut indexed_row_ids, _) = if is_prepared {
            let prepared = crate::scalar::inverted::prepare_bm25_query(
                std::slice::from_ref(&index),
                tokens.as_ref().clone(),
                &search_params,
                None,
                None,
            )
            .await
            .unwrap();
            index
                .bm25_search_prepared(
                    Arc::new(prepared),
                    search_params.clone(),
                    operator,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap()
        } else {
            index
                .bm25_search(
                    tokens.clone(),
                    search_params.clone(),
                    operator,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap()
        };
        indexed_row_ids.sort_unstable();

        let tokens = if fuzziness > 0 {
            Arc::new(index.expand_fuzzy_tokens(&tokens, &search_params).unwrap())
        } else {
            tokens
        };
        let counted = tokenize_and_count(
            stream::iter(vec![Ok(batch.clone())]),
            params.build().unwrap(),
            tokens.clone(),
            0,
            None,
            0,
            None,
        )
        .try_next()
        .await
        .unwrap()
        .unwrap();
        let scorer = initialize_scorer(None, &tokens, &counted);
        let result = flat_bm25_score(
            &tokens,
            &counted,
            &scorer,
            DocumentGranularity::Row,
            operator,
            1.0,
            None,
        )
        .unwrap();
        let mut flat_row_ids = result[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        flat_row_ids.sort_unstable();
        assert_eq!(
            (indexed_row_ids.as_slice(), flat_row_ids.as_slice()),
            (expected, expected),
            "indexed and flat {operator:?}"
        );
    }
}

#[rstest::rstest]
#[case::identifiers(
    InvertedIndexParams::code().split_identifiers(true),
    &["getUserName", "get_user_name", "get user name", "user name get", "getUserName getUserName"],
    &[3, 3, 3, 3, 6]
)]
#[case::without_originals(
    InvertedIndexParams::code().split_identifiers(true).preserve_original(false),
    &["getUserName", "get_user_name", "get user name"],
    &[3, 3, 3]
)]
#[case::filtered_subwords(
    InvertedIndexParams::code().split_identifiers(true).remove_stop_words(true)
        .custom_stop_words(Some(vec!["get".into(), "user".into(), "name".into()])),
    &["get_user_name", "get_user_name keep"],
    &[1, 2]
)]
#[case::filtered_original(
    InvertedIndexParams::code().split_identifiers(true).max_token_length(Some(5)),
    &["getUserName", "get_user_name"],
    &[3, 3]
)]
#[case::filtered_leading_position(
    InvertedIndexParams::code().split_identifiers(true).remove_stop_words(true)
        .custom_stop_words(Some(vec!["get".into(), "get_user_name".into()])),
    &["get_user_name", "get user name"],
    &[2, 2]
)]
#[case::ngram(
    InvertedIndexParams::default().base_tokenizer("ngram".into())
        .ngram_min_length(2).ngram_max_length(2),
    &["abcd", "abcdef"],
    &[3, 5]
)]
#[tokio::test]
async fn test_document_lengths_indexed_and_flat(
    #[case] params: InvertedIndexParams,
    #[case] docs: &[&str],
    #[case] expected: &[u64],
) {
    let mut docs = docs.iter().copied().map(Some).collect::<Vec<_>>();
    docs.extend([None, Some("")]);
    let batch = arrow_array::record_batch!(
        ("doc", Utf8, docs.clone()),
        (
            "_rowaddr",
            UInt64,
            (0..docs.len() as u64).collect::<Vec<_>>()
        )
    )
    .unwrap();
    let query_tokens = Arc::new(Tokens::new(vec!["get".to_string()], DocType::Text));
    let counted = tokenize_and_count(
        stream::iter(vec![Ok(batch.clone())]),
        params.build().unwrap(),
        query_tokens.clone(),
        0,
        None,
        0,
        None,
    )
    .try_next()
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        counted[FLAT_ALL_TOKENS_COL]
            .as_primitive::<UInt64Type>()
            .values(),
        expected
    );
    let total: u64 = expected.iter().sum();
    let scorer = initialize_scorer(None, &query_tokens, &counted);
    assert_eq!(scorer.total_tokens, total);
    assert_eq!(scorer.num_docs(), expected.len());
    assert_eq!(
        scorer.avg_doc_length(),
        total as f32 / expected.len() as f32
    );

    let (_, stats) = tokenize_and_blend_multi(
        stream::iter(vec![Ok(batch.clone())]),
        params.build().unwrap(),
        query_tokens,
        Arc::new(vec![0]),
        Arc::new(vec![1.0]),
        Arc::new(vec![Arc::new(lance_select::RowAddrMask::all_rows())]),
        None,
        false,
        None,
    )
    .await
    .unwrap();
    assert_eq!(stats.total_tokens, vec![total]);

    for with_position in [false, true] {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut builder =
            InvertedIndexBuilder::new(params.clone().with_position(with_position).num_workers(1));
        builder
            .update(
                Box::pin(RecordBatchStreamAdapter::new(
                    batch.schema(),
                    stream::iter(vec![Ok(batch.clone())]),
                )),
                store.as_ref(),
                None,
            )
            .await
            .unwrap();
        let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let (tokens, num_docs, _) = index.bm25_stats_for_terms(&[], None).await.unwrap();
        assert_eq!((tokens, num_docs), (total, expected.len()));
    }
}

#[tokio::test]
async fn flat_bm25_search_stream_with_metrics_records_elapsed_compute() {
    use crate::scalar::inverted::tokenizer::document_tokenizer::TextTokenizer;
    use arrow_array::{StringArray, UInt64Array};
    use lance_tokenizer::{SimpleTokenizer, TextAnalyzer};

    // Tiny stream of one batch containing the query term in two rows.
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3])),
            Arc::new(StringArray::from(vec![
                "the quick brown fox",
                "lazy dog sleeps",
                "the brown fox jumps over",
                "completely unrelated text",
            ])),
        ],
    )
    .unwrap();

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(batch)]),
    ));

    let tokenizer: Box<dyn LanceTokenizer> = Box::new(TextTokenizer::new(
        TextAnalyzer::builder(SimpleTokenizer::default()).build(),
    ));

    let elapsed_compute = Time::default();
    let result_stream = flat_bm25_search_stream_with_metrics(
        input,
        "text".to_string(),
        "fox".to_string(),
        tokenizer,
        None,
        100,
        Some(elapsed_compute.clone()),
    )
    .await
    .unwrap();

    let batches: Vec<_> = result_stream.try_collect().await.unwrap();
    assert!(!batches.is_empty(), "expected at least one scored batch");

    // Both phase 1 (tokenize_and_count's spawn_cpu) and phase 2 (sync
    // scoring) call `add_duration` on the metric; verify the handle
    // was actually populated.
    assert!(
        elapsed_compute.value() > 0,
        "elapsed_compute should have been populated; got 0"
    );
}

#[tokio::test]
async fn flat_bm25_phrase_honors_positions_slop_and_repeated_terms() {
    async fn search(query: &str, slop: u32) -> Vec<u64> {
        let schema = Arc::new(Schema::new(vec![
            ROW_ADDR_FIELD.clone(),
            Field::new("text", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..5)),
                Arc::new(StringArray::from(vec![
                    "alpha beta",
                    "alpha gap beta",
                    "alpha gap gap beta",
                    "alpha alpha beta",
                    "beta alpha",
                ])),
            ],
        )
        .unwrap();
        let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        let tokenizer: Box<dyn LanceTokenizer> = Box::new(TextTokenizer::new(
            TextAnalyzer::builder(SimpleTokenizer::default()).build(),
        ));
        let (stream, _) = flat_bm25_search_stream_with_options_and_scorer(
            input,
            "text".to_string(),
            query.to_string(),
            tokenizer,
            None,
            FlatBm25SearchOptions {
                target_batch_size: 100,
                elapsed_compute: None,
                document_granularity: DocumentGranularity::Row,
                operator: Operator::And,
                boost: 1.0,
                phrase_slop: Some(slop),
            },
        )
        .await
        .unwrap();
        stream
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .flat_map(|batch| batch[ROW_ADDR].as_primitive::<UInt64Type>().values())
            .copied()
            .collect()
    }

    assert_eq!(search("alpha beta", 0).await, vec![0, 3]);
    assert_eq!(search("alpha beta", 1).await, vec![0, 1, 3]);
    assert_eq!(search("alpha alpha", 0).await, vec![3]);
}

#[test]
fn flat_full_text_search_supports_phrase_queries() {
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from_iter_values(0..4)),
            Arc::new(StringArray::from(vec![
                "alpha beta",
                "alpha gap beta",
                "alpha alpha beta",
                "beta alpha",
            ])),
        ],
    )
    .unwrap();

    assert_eq!(
        flat_full_text_search(&[&batch], "text", "\"alpha beta\"", None).unwrap(),
        vec![0, 2]
    );
    assert_eq!(
        flat_full_text_search(&[&batch], "text", "\"alpha alpha\"", None).unwrap(),
        vec![2]
    );
    assert!(!is_phrase_query("\""));
}

#[rstest::rstest]
#[case::list(DataType::new_list(DataType::Utf8, true))]
#[case::large_list(DataType::new_large_list(DataType::Utf8, true))]
fn flat_full_text_search_supports_phrases_across_list_elements(#[case] data_type: DataType) {
    let docs = [
        Some(vec![Some("alpha"), None, Some("beta")]),
        Some(vec![Some("alpha"), Some("gap beta")]),
        None,
        Some(vec![Some("alpha alpha"), Some("beta")]),
        Some(vec![None]),
        Some(vec![]),
    ];
    let mut builder = GenericListBuilder::<i32, _>::new(GenericStringBuilder::<i32>::new());
    builder.extend(docs);
    let docs = arrow::compute::cast(&builder.finish(), &data_type).unwrap();
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", data_type, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(UInt64Array::from_iter_values(0..6)), docs],
    )
    .unwrap();
    let first = batch.slice(0, 3);
    let second = batch.slice(3, 3);
    let batches = [&first, &second];

    assert_eq!(
        flat_full_text_search(&batches, "text", "\"alpha beta\"", None).unwrap(),
        vec![0, 3]
    );
    assert_eq!(
        flat_full_text_search(&batches, "text", "alpha beta", None).unwrap(),
        vec![0, 1, 3]
    );
}

#[tokio::test]
async fn flat_bm25_skips_zero_token_documents_from_corpus_stats() {
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(vec![0_u64, 1, 2, 3, 4, 5])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                Some(""),
                Some("   "),
                Some("the"),
                Some("overlength"),
                None,
                Some("hello"),
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    let params = InvertedIndexParams::new("whitespace".to_string(), Language::English)
        .remove_stop_words(true)
        .stem(false)
        .max_token_length(Some(6));
    let query_tokens = Arc::new(Tokens::new(vec!["hello".to_string()], DocType::Text));

    let counted_input = tokenize_and_count(
        stream::iter(vec![Ok(batch)]),
        params.build().unwrap(),
        query_tokens.clone(),
        1,
        None,
        0,
        None,
    )
    .try_next()
    .await
    .unwrap()
    .unwrap();

    assert_eq!(counted_input.num_rows(), 1);
    assert_eq!(
        counted_input[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values(),
        &[5]
    );
    let scorer = initialize_scorer(None, query_tokens.as_ref(), &counted_input);
    let expected_scorer = MemBM25Scorer::new(1, 1, HashMap::from([("hello".to_string(), 1)]));
    assert_eq!(scorer.total_tokens, 1);
    assert_eq!(scorer.num_docs(), 1);
    assert_eq!(scorer.num_docs_containing_token("hello"), 1);
    assert_eq!(scorer.avg_doc_length(), expected_scorer.avg_doc_length());
    assert_eq!(
        scorer.query_weight("hello"),
        expected_scorer.query_weight("hello")
    );
}

#[tokio::test]
async fn flat_bm25_preserves_zero_token_list_element_documents() {
    let coordinate_column = doc_index_storage_column(0);
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new(&coordinate_column, DataType::UInt32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(vec![7_u64; 6])) as ArrayRef,
            Arc::new(UInt32Array::from(vec![0, 1, 2, 3, 4, 5])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                None,
                Some(""),
                Some("   "),
                Some("the"),
                Some("overlength"),
                Some("hello"),
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    let params = InvertedIndexParams::new("whitespace".to_string(), Language::English)
        .remove_stop_words(true)
        .stem(false)
        .max_token_length(Some(6));
    let query_tokens = Arc::new(Tokens::new(vec!["hello".to_string()], DocType::Text));

    let counted_input = tokenize_and_count(
        stream::iter(vec![Ok(batch)]),
        params.build().unwrap(),
        query_tokens.clone(),
        2,
        None,
        1,
        None,
    )
    .try_next()
    .await
    .unwrap()
    .unwrap();

    assert_eq!(counted_input.num_rows(), 6);
    assert_eq!(
        counted_input[&coordinate_column]
            .as_primitive::<UInt32Type>()
            .values(),
        &[0, 1, 2, 3, 4, 5]
    );
    let scorer = initialize_scorer(None, query_tokens.as_ref(), &counted_input);
    assert_eq!(scorer.total_tokens, 1);
    assert_eq!(scorer.num_docs(), 6);
    assert_eq!(scorer.num_docs_containing_token("hello"), 1);
}

#[rstest::rstest]
#[case::plain("alpha", "alpha", "alpha filler filler filler")]
#[case::stemming("RUNNING", "run", "runs filler filler filler")]
#[tokio::test]
async fn flat_bm25_search_uses_full_document_length_for_normalization(
    #[case] query: &str,
    #[case] short: &str,
    #[case] long: &str,
) {
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1, 2])),
            Arc::new(StringArray::from(vec![short, long, "filler filler"])),
        ],
    )
    .unwrap();

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(batch)]),
    ));
    let tokenizer = InvertedIndexParams::default().build().unwrap();

    let result_stream = flat_bm25_search_stream_with_metrics(
        input,
        "text".to_string(),
        query.to_string(),
        tokenizer,
        None,
        100,
        None,
    )
    .await
    .unwrap();
    let batches: Vec<_> = result_stream.try_collect().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    let row_ids = scored[ROW_ADDR].as_primitive::<UInt64Type>();
    let scores = scored[SCORE_COL].as_primitive::<Float32Type>();

    assert_eq!(row_ids.values(), &[0, 1]);
    // Three nonempty documents, seven tokens, and two documents containing
    // the query term. The nonmatching row contributes to both N and avgdl.
    let idf = (1.0_f32 + 1.5 / 2.5).ln();
    for (row, length) in [1.0_f32, 4.0].into_iter().enumerate() {
        let norm = 1.2 * (0.25 + 0.75 * length / (7.0 / 3.0));
        let expected = idf * 2.2 / (1.0 + norm);
        assert!((scores.value(row) - expected).abs() < 1e-6);
    }
    assert!(
        scores.value(0) > scores.value(1),
        "same term frequency should score shorter document higher; short={}, long={}",
        scores.value(0),
        scores.value(1)
    );
}

#[rstest::rstest]
#[case::utf8(DataType::new_list(DataType::Utf8, true))]
#[case::utf8_view(DataType::new_list(DataType::Utf8View, true))]
#[case::large_list_utf8_view(DataType::new_large_list(DataType::Utf8View, true))]
#[tokio::test]
async fn flat_bm25_search_treats_string_lists_as_row_documents(#[case] data_type: DataType) {
    let mut docs_builder = GenericListBuilder::<i32, _>::new(GenericStringBuilder::<i32>::new());
    docs_builder.values().append_value("alpha");
    docs_builder.values().append_value("alpha beta");
    docs_builder.append(true);
    docs_builder.values().append_value("beta");
    docs_builder.append(true);
    docs_builder.append(true);
    docs_builder.values().append_null();
    docs_builder.append(true);
    docs_builder.append(false);

    let docs = arrow::compute::cast(&docs_builder.finish(), &data_type).unwrap();
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", data_type, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3, 4])) as ArrayRef,
            docs,
        ],
    )
    .unwrap();

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(batch)]),
    ));
    let tokenizer: Box<dyn LanceTokenizer> = Box::new(TextTokenizer::new(
        TextAnalyzer::builder(SimpleTokenizer::default()).build(),
    ));

    let result_stream = flat_bm25_search_stream_with_metrics(
        input,
        "text".to_string(),
        "alpha".to_string(),
        tokenizer,
        None,
        100,
        None,
    )
    .await
    .unwrap();
    let batches: Vec<_> = result_stream.try_collect().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    let row_ids = scored[ROW_ADDR].as_primitive::<UInt64Type>();

    assert_eq!(row_ids.values(), &[0]);
}

#[tokio::test]
async fn flat_bm25_search_code_and_uses_position_groups() {
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("code", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3])),
            Arc::new(StringArray::from(vec![
                "get user name",
                "getUserName",
                "get user",
                "username",
            ])),
        ],
    )
    .unwrap();

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(batch)]),
    ));
    let tokenizer = InvertedIndexParams::code()
        .split_identifiers(true)
        .build()
        .unwrap();

    let result_stream = flat_bm25_search_stream_with_metrics_and_operator(
        input,
        "code".to_string(),
        "getUserName".to_string(),
        tokenizer,
        None,
        100,
        Operator::And,
        None,
    )
    .await
    .unwrap();

    let batches: Vec<_> = result_stream.try_collect().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    let mut row_ids = scored[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    row_ids.sort_unstable();

    assert_eq!(row_ids, vec![0, 1]);
}

#[rstest::rstest]
#[case::camel_case("userName", 0, &[0, 1, 6])]
#[case::whole_identifier("getUserName", 0, &[0, 1, 6])]
#[case::snake_case("get_user_name", 0, &[0, 1, 6])]
#[case::acronym("HttpRequest", 0, &[2])]
#[case::digits("html2json", 0, &[3])]
#[case::plain_words("user name", 0, &[0, 1, 6])]
#[case::multiple_groups("getUser Name", 0, &[0, 1, 6])]
#[case::slop("userName", 1, &[0, 1, 4, 6])]
#[case::repeated_groups("getUserName getUserName", 0, &[6])]
#[tokio::test]
async fn flat_phrase_code_uses_position_groups(
    #[case] query: &str,
    #[case] slop: u32,
    #[case] expected: &[u64],
) {
    let docs = [
        Some("def getUserName(user_id): pass"),
        Some("let x = get_user_name();"),
        Some("class XMLHttpRequest {}"),
        Some("parse_html2json(input)"),
        Some("getUser gap name"),
        Some("name user"),
        Some("getUserName get_user_name"),
        None,
        Some(""),
    ];
    let batch = arrow_array::record_batch!(
        (
            "_rowaddr",
            UInt64,
            (0..docs.len() as u64).collect::<Vec<_>>()
        ),
        ("code", Utf8, docs.to_vec())
    )
    .unwrap();
    let params = InvertedIndexParams::code().split_identifiers(true);
    let first = batch.slice(0, 4);
    let second = batch.slice(4, batch.num_rows() - 4);
    let direct_matches = do_flat_full_text_search(
        &[&first, &second],
        "code",
        query,
        Some(params.build().unwrap()),
        Some(slop),
    )
    .unwrap();
    assert_eq!(direct_matches, expected);

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter(vec![Ok(batch)]),
    ));
    let (result_stream, _) = flat_bm25_search_stream_with_options_and_scorer(
        input,
        "code".to_string(),
        query.to_string(),
        params.build().unwrap(),
        None,
        FlatBm25SearchOptions {
            target_batch_size: 100,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::And,
            boost: 1.0,
            phrase_slop: Some(slop),
        },
    )
    .await
    .unwrap();
    let batches = result_stream.try_collect::<Vec<_>>().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    assert_eq!(
        scored[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        expected
    );
}

#[rstest::rstest]
#[case::stemmed_code_match("getAPIsList", "get api list", true, false, None, &[1, 1, 1])]
#[case::stemmed_code_phrase("getAPIsList", "get api list", true, false, Some(0), &[1, 1, 1])]
#[case::unstemmed_code("getAPIsList", "get api list apis", false, false, None, &[1, 1, 1, 1])]
#[case::repeated_code_phrase("getAPIsList api", "get api list api", true, false, Some(0), &[1, 2, 1, 2])]
#[case::ngram_match("banana", "banana", false, true, None, &[1, 2, 2, 2, 2])]
#[case::legacy_ngram_phrase("banana", "banana", false, true, Some(0), &[1, 2, 2])]
#[tokio::test]
async fn flat_bm25_scores_each_term_once_per_logical_position(
    #[case] query: &str,
    #[case] doc: &str,
    #[case] stem: bool,
    #[case] is_ngram: bool,
    #[case] phrase_slop: Option<u32>,
    #[case] scoring_frequencies: &[u32],
) {
    let params = if is_ngram {
        InvertedIndexParams::default()
            .base_tokenizer("ngram".into())
            .ngram_min_length(2)
            .ngram_max_length(2)
            .with_position(phrase_slop.is_some())
    } else {
        InvertedIndexParams::code()
            .split_identifiers(true)
            .lower_case(true)
            .stem(stem)
            .preserve_original(false)
            .remove_stop_words(false)
    };
    let batch =
        arrow_array::record_batch!(("doc", Utf8, vec![doc]), ("_rowaddr", UInt64, vec![0_u64]))
            .unwrap();
    let (result, _) = flat_bm25_search_stream_with_options_and_scorer(
        Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter(vec![Ok(batch)]),
        )),
        "doc".into(),
        query.into(),
        params.build().unwrap(),
        None,
        FlatBm25SearchOptions {
            target_batch_size: 10,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::And,
            boost: 1.0,
            phrase_slop,
        },
    )
    .await
    .unwrap();
    let batches: Vec<_> = result.try_collect().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    assert_eq!(scored[ROW_ADDR].as_primitive::<UInt64Type>().values(), &[0]);

    // There is one document and its length equals the corpus average.
    let expected: f32 = scoring_frequencies
        .iter()
        .map(|freq| {
            let freq = *freq as f32;
            idf(1, 1) * freq * (K1 + 1.0) / (freq + K1)
        })
        .sum();
    let actual = scored[SCORE_COL].as_primitive::<Float32Type>().value(0);
    assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
}

#[tokio::test]
async fn flat_bm25_search_code_and_counts_repeated_subwords() {
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("code", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![0u64, 1])),
                Arc::new(StringArray::from(vec![
                    "pub fn edge_flat_generic_return<T>() -> Result<T, EdgeFlatError> where T: TryFrom<String> { todo!() }",
                    "pub fn edge_flat_generic_return<T>() -> Result<T> { todo!() }",
                ])),
            ],
        )
        .unwrap();

    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(batch)]),
    ));
    let tokenizer = InvertedIndexParams::code().build().unwrap();

    let result_stream = flat_bm25_search_stream_with_metrics_and_operator(
        input,
        "code".to_string(),
        "edge_flat_generic_return TryFrom EdgeFlatError Result".to_string(),
        tokenizer,
        None,
        100,
        Operator::And,
        None,
    )
    .await
    .unwrap();

    let batches: Vec<_> = result_stream.try_collect().await.unwrap();
    let scored = arrow::compute::concat_batches(&FTS_SCHEMA, &batches).unwrap();
    let row_ids = scored[ROW_ADDR].as_primitive::<UInt64Type>().values();

    assert_eq!(row_ids, &[0]);
}

#[tokio::test]
async fn flat_bm25_search_fuzzy_bounded_and_exact_parity() {
    let docs = vec![
        "aapa foo",
        "abpa bar",
        "acpa baz",
        "alpha beta",
        "alpa beta",
        "unrelated doc",
    ];
    let schema = Arc::new(Schema::new(vec![
        ROW_ADDR_FIELD.clone(),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(0..docs.len() as u64)),
            Arc::new(StringArray::from(docs)),
        ],
    )
    .unwrap();

    // 1. max_expansions = 2 picks lex-smallest ["aapa", "abpa"] for "alpa~1".
    let run_fuzzy = |query: &str,
                     fuzziness: Option<u32>,
                     max_expansions: usize,
                     prefix_length: u32,
                     operator: Operator,
                     prepared: Option<Arc<PreparedBm25Query>>| {
        let batch = batch.clone();
        let schema = schema.clone();
        let query = query.to_string();
        async move {
            let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            ));
            let doc_tok = InvertedIndexParams::default().stem(false).build().unwrap();
            let query_tok = InvertedIndexParams::default().stem(false).build().unwrap();
            let (result_stream, scorer, _prepared) = flat_bm25_search_stream_with_fuzzy_and_scorer(
                input,
                "text".to_string(),
                query,
                doc_tok,
                query_tok,
                &[],
                None,
                FlatBm25SearchOptions {
                    target_batch_size: 100,
                    elapsed_compute: None,
                    document_granularity: DocumentGranularity::Row,
                    operator,
                    boost: 1.0,
                    phrase_slop: None,
                },
                FlatBm25FuzzyOptions {
                    fuzziness,
                    max_expansions,
                    prefix_length,
                    last_as_prefix: false,
                    prepared_query: prepared,
                },
            )
            .await?;
            let batches = result_stream.try_collect::<Vec<_>>().await?;
            let scored = if batches.is_empty() {
                RecordBatch::new_empty(FTS_SCHEMA.clone())
            } else {
                arrow::compute::concat_batches(&FTS_SCHEMA, &batches)?
            };
            Ok::<_, datafusion_common::DataFusionError>((scored, scorer))
        }
    };

    let (capped, scorer) = run_fuzzy("alpa", Some(1), 2, 0, Operator::Or, None)
        .await
        .unwrap();
    assert_eq!(
        capped[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        &[0, 1],
        "max_expansions=2 must keep only lex-smallest ['aapa', 'abpa']"
    );
    assert_eq!(scorer.num_docs, 6);
    assert_eq!(scorer.token_docs.get("aapa"), Some(&1));
    assert_eq!(scorer.token_docs.get("abpa"), Some(&1));
    assert_eq!(scorer.token_docs.get("acpa"), None);

    for terms in ["alpa beta", "beta alpa"] {
        let (hits, corpus) = run_fuzzy(terms, Some(1), 2, 0, Operator::And, None)
            .await
            .unwrap();
        assert_eq!(hits[ROW_ADDR].as_primitive::<UInt64Type>().values(), &[4]);
        assert_eq!(
            corpus.token_docs,
            HashMap::from([("alpa".into(), 1), ("beta".into(), 2)])
        );
    }

    // 2. prefix_length = 2 requires "al" prefix -> ["alpa", "alpha"] (rows 3, 4).
    let (prefixed, _) = run_fuzzy("alpa", Some(1), 50, 2, Operator::Or, None)
        .await
        .unwrap();
    assert_eq!(
        prefixed[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        &[3, 4]
    );

    // 3. Operator::And satisfied ("alpa betz~1" matches rows 3 and 4) vs unsatisfied.
    let (and_ok, _) = run_fuzzy("alpa betz", Some(1), 50, 0, Operator::And, None)
        .await
        .unwrap();
    assert_eq!(
        and_ok[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        &[3, 4]
    );

    let (and_empty, _) = run_fuzzy("alpa zzzzz", Some(1), 50, 0, Operator::And, None)
        .await
        .unwrap();
    assert_eq!(and_empty.num_rows(), 0);

    // 4. AUTO fuzziness (`None`) on 4-char token "alpa" uses edit distance 1.
    let (auto_res, _) = run_fuzzy("alpa", None, 50, 0, Operator::Or, None)
        .await
        .unwrap();
    assert_eq!(
        auto_res[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        &[0, 1, 2, 3, 4]
    );

    // 5. PreparedBm25Query replay matches capped scores identically.
    let prepared = Arc::new(PreparedBm25Query::from_parts(
        Arc::new(
            Tokens::try_from_parts(
                vec!["aapa".into(), "abpa".into()],
                vec![0, 0],
                vec![0, 0],
                crate::scalar::inverted::document_tokenizer::DocType::Text,
            )
            .unwrap(),
        ),
        Arc::new(scorer),
        true,
    ));
    let (replayed, _) = run_fuzzy("alpa", Some(1), 2, 0, Operator::Or, Some(prepared))
        .await
        .unwrap();
    assert_eq!(replayed, capped);

    // 6. Excessive fuzziness fails cleanly (5+ char ASCII token with fuzziness=10
    // exceeds the Levenshtein DFA state budget).
    assert!(
        run_fuzzy("quick", Some(10), 50, 0, Operator::Or, None)
            .await
            .is_err()
    );
}

#[rstest::rstest]
#[case::fuzzy(Some(1), false)]
#[case::prefix(Some(0), true)]
#[tokio::test]
async fn flat_bm25_expanded_scores_are_deterministic(
    #[case] fuzziness: Option<u32>,
    #[case] last_as_prefix: bool,
) {
    let text = "cat cats cats catt catt catt cata cata cata cata cate cate cate cate cate";
    let batch = arrow_array::record_batch!(
        ("text", Utf8, vec![text; 40]),
        ("_rowaddr", UInt64, (0_u64..40).collect::<Vec<_>>())
    )
    .unwrap();
    // Lexical term order is cat, cata, cate, cats, catt. Require bitwise
    // equality: a tolerance would hide the rounding that breaks pagination.
    let weight = idf(40, 40);
    let expected: f32 = [1.0, 4.0, 5.0, 2.0, 3.0]
        .into_iter()
        .map(|freq| weight * bm25_tf_factor(freq, bm25_length_norm(15.0, 15.0)))
        .sum();
    for _ in 0..32 {
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([Ok(batch.clone())]),
        ));
        let params = InvertedIndexParams::default().stem(false);
        let (mut output, _, _) = flat_bm25_search_stream_with_fuzzy_and_scorer(
            input,
            "text".into(),
            "cat".into(),
            params.build().unwrap(),
            params.build().unwrap(),
            &[],
            None,
            FlatBm25SearchOptions {
                target_batch_size: 10,
                elapsed_compute: None,
                document_granularity: DocumentGranularity::Row,
                operator: Operator::Or,
                boost: 1.0,
                phrase_slop: None,
            },
            FlatBm25FuzzyOptions {
                fuzziness,
                last_as_prefix,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let mut rows = 0;
        while let Some(batch) = output.try_next().await.unwrap() {
            rows += batch.num_rows();
            for score in batch["_score"].as_primitive::<Float32Type>().values() {
                assert_eq!(score.to_bits(), expected.to_bits());
            }
        }
        assert_eq!(rows, 40);
    }
}

#[test]
fn test_flat_bm25_query_weights() {
    let scorer = MemBM25Scorer::new(
        100,
        10,
        HashMap::from([("api".to_string(), 2), ("list".to_string(), 5)]),
    );
    let api_weight = scorer.query_weight("api");
    let list_weight = scorer.query_weight("list");
    assert!(api_weight > 0.0);
    assert!(list_weight > 0.0);

    // Empty tokens produce empty weights.
    let empty = Tokens::new(Vec::new(), DocType::Text);
    assert!(flat_bm25_query_weights(&empty, &scorer, false).is_empty());
    assert!(flat_bm25_query_weights(&empty, &scorer, true).is_empty());

    // Unique tokens (including an absent term whose query_weight is 0.0).
    let unique = Tokens::new(
        vec!["api".into(), "missing".into(), "list".into()],
        DocType::Text,
    );
    let dyn_scorer: &dyn Scorer = &scorer;
    assert_eq!(
        flat_bm25_query_weights(&unique, dyn_scorer, false),
        vec![api_weight, 0.0, list_weight]
    );

    // Duplicate at the same logical position is zeroed after its first slot,
    // while a repeat at a distinct logical position keeps its weight.
    let repeated_same_and_distinct = Tokens::with_positions(
        vec!["api".into(), "api".into(), "list".into(), "api".into()],
        vec![0, 0, 1, 2],
        DocType::Text,
    );
    assert_eq!(
        flat_bm25_query_weights(&repeated_same_and_distinct, &scorer, false),
        vec![api_weight, 0.0, list_weight, api_weight]
    );
    assert_eq!(
        flat_bm25_query_weights(&repeated_same_and_distinct, &scorer, true),
        vec![api_weight, 0.0, list_weight, api_weight]
    );

    // When phrase positions and Match term_groups differ, `is_phrase_query`
    // selects which logical position key governs deduplication.
    let split_positions_and_groups = Tokens::try_from_parts(
        vec!["api".into(), "api".into(), "list".into()],
        vec![0, 0, 1],
        vec![0, 1, 2],
        DocType::Text,
    )
    .unwrap();
    assert_eq!(
        flat_bm25_query_weights(&split_positions_and_groups, &scorer, false),
        vec![api_weight, api_weight, list_weight]
    );
    assert_eq!(
        flat_bm25_query_weights(&split_positions_and_groups, &scorer, true),
        vec![api_weight, 0.0, list_weight]
    );
}
