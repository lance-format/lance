// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::AtomicUsize;
use std::thread::{self, ThreadId};

use super::super::partition::validate_no_impact_scorer_upper_bound;
use super::*;

#[tokio::test]
async fn test_bm25_search_uses_global_idf() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Partition 0: 3 docs, only one contains "alpha".
    let mut builder0 = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder0.tokens.get_or_add("alpha");
    builder0.tokens.get_or_add("beta");
    builder0.posting_lists.push(PostingListBuilder::new(false));
    builder0.posting_lists.push(PostingListBuilder::new(false));
    builder0.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder0.posting_lists[1].add(1, PositionRecorder::Count(1));
    builder0.posting_lists[1].add(2, PositionRecorder::Count(1));
    builder0.docs.append(100, 1);
    builder0.docs.append(101, 1);
    builder0.docs.append(102, 1);
    builder0.write(store.as_ref()).await.unwrap();

    // Partition 1: 1 doc, contains "alpha".
    let mut builder1 = InnerBuilder::new(1, false, TokenSetFormat::default());
    builder1.tokens.get_or_add("alpha");
    builder1.posting_lists.push(PostingListBuilder::new(false));
    builder1.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder1.docs.append(200, 1);
    builder1.write(store.as_ref()).await.unwrap();

    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64, 1u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        ),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let prefilter = Arc::new(NoFilter);
    let metrics = Arc::new(NoOpMetricsCollector);

    let (row_ids, scores) = index
        .bm25_search(tokens, params, Operator::Or, prefilter, metrics, None)
        .await
        .unwrap();

    assert_eq!(row_ids.len(), 2);
    assert!(row_ids.contains(&100));
    assert!(row_ids.contains(&200));
    assert_eq!(row_ids.len(), scores.len());

    let expected_idf = idf(2, 4);
    for score in scores {
        assert!(
            (score - expected_idf).abs() < 1e-6,
            "score: {}, expected: {}",
            score,
            expected_idf
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn test_resident_phrase_miss_uses_cpu_pool() {
    struct ScoringMetrics {
        runtime_thread: ThreadId,
        comparisons: AtomicUsize,
        runtime_comparisons: AtomicUsize,
    }

    impl MetricsCollector for ScoringMetrics {
        fn record_parts_loaded(&self, _: usize) {}

        fn record_index_loads(&self, _: usize) {}

        fn record_comparisons(&self, count: usize) {
            self.comparisons.fetch_add(count, Ordering::Relaxed);
            if thread::current().id() == self.runtime_thread {
                self.runtime_comparisons.fetch_add(count, Ordering::Relaxed);
            }
        }
    }

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let index_params = InvertedIndexParams::default().with_position(true);
    let format = index_params.resolved_format_version();
    let block_size = index_params.posting_block_size();
    let mut builder = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::default(),
        format,
        block_size,
    );
    let num_docs = (4 * block_size) as u32;
    for doc_id in 0..num_docs {
        builder.docs.append(u64::from(doc_id), 3);
    }
    // Every document contains both terms, but they are never adjacent.
    for (term, position) in [("alpha", 0), ("beta", 2)] {
        builder.tokens.get_or_add(term);
        let mut postings = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            format.posting_tail_codec(),
            block_size,
        );
        for doc_id in 0..num_docs {
            postings.add(doc_id, PositionRecorder::Position(vec![position].into()));
        }
        builder.posting_lists.push(postings);
    }
    builder.write(store.as_ref()).await.unwrap();
    write_test_metadata(&store, vec![0], index_params).await;
    let cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let prewarm = index
        .prewarm_with_options_result(&FtsPrewarmOptions::new().with_position(true))
        .await
        .unwrap();
    assert!(prewarm.fully_resident);

    let metrics = Arc::new(ScoringMetrics {
        runtime_thread: thread::current().id(),
        comparisons: AtomicUsize::new(0),
        runtime_comparisons: AtomicUsize::new(0),
    });
    let tokens = Arc::new(Tokens::new(
        vec!["alpha".to_owned(), "beta".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_phrase_slop(Some(0)),
    );
    let (row_ids, _) = index
        .bm25_search(
            tokens,
            params,
            Operator::And,
            Arc::new(NoFilter),
            metrics.clone(),
            None,
        )
        .await
        .unwrap();
    assert!(row_ids.is_empty());
    assert!(metrics.comparisons.load(Ordering::Relaxed) > 0);
    assert_eq!(
        metrics.runtime_comparisons.load(Ordering::Relaxed),
        0,
        "phrase scoring occupied the current-thread Tokio runtime"
    );
}

async fn write_test_partition_with_optional_impacts(
    store: &Arc<LanceIndexStore>,
    partition_id: u64,
    builder: InnerBuilder,
    token_set_format: TokenSetFormat,
    with_impacts: bool,
) {
    write_test_partition_with_optional_impacts_and_positions(
        store,
        partition_id,
        builder,
        token_set_format,
        with_impacts,
        false,
    )
    .await;
}

async fn write_test_partition_with_optional_impacts_and_positions(
    store: &Arc<LanceIndexStore>,
    partition_id: u64,
    mut builder: InnerBuilder,
    token_set_format: TokenSetFormat,
    with_impacts: bool,
    with_positions: bool,
) {
    let format_version = InvertedListFormatVersion::V1;
    let block_size = LEGACY_BLOCK_SIZE;
    let docs = std::mem::take(&mut builder.docs);
    let schema = inverted_list_schema_for_version_with_block_size_and_impacts(
        with_positions,
        format_version,
        block_size,
        with_impacts,
    );

    let mut posting_writer = store
        .new_index_file(&posting_file_path(partition_id), schema.clone())
        .await
        .unwrap();
    for posting_list in std::mem::take(&mut builder.posting_lists) {
        let batch = posting_list
            .to_batch_with_docs(&docs, schema.clone())
            .unwrap();
        posting_writer.write_record_batch(batch).await.unwrap();
    }
    posting_writer.finish().await.unwrap();

    let token_batch = std::mem::take(&mut builder.tokens)
        .to_batch(token_set_format)
        .unwrap();
    let mut token_writer = store
        .new_index_file(&token_file_path(partition_id), token_batch.schema())
        .await
        .unwrap();
    token_writer.write_record_batch(token_batch).await.unwrap();
    token_writer.finish().await.unwrap();

    // These fixtures are loaded in the default row-address domain, so their
    // docs file has to name the column that domain uses.
    let doc_batch = docs.to_batch(ROW_ADDR).unwrap();
    let mut doc_writer = store
        .new_index_file(&doc_file_path(partition_id), doc_batch.schema())
        .await
        .unwrap();
    doc_writer.write_record_batch(doc_batch).await.unwrap();
    doc_writer.finish().await.unwrap();
}

async fn load_single_partition_test_index(
    builder: InnerBuilder,
    with_impacts: bool,
) -> (TempObjDir, Arc<LanceCache>, Arc<InvertedIndex>) {
    load_test_index(vec![(0, builder, with_impacts)]).await
}

async fn load_test_index(
    partitions: Vec<(u64, InnerBuilder, bool)>,
) -> (TempObjDir, Arc<LanceCache>, Arc<InvertedIndex>) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut partition_ids = Vec::with_capacity(partitions.len());
    for (partition_id, builder, with_impacts) in partitions {
        write_test_partition_with_optional_impacts(
            &store,
            partition_id,
            builder,
            TokenSetFormat::default(),
            with_impacts,
        )
        .await;
        partition_ids.push(partition_id);
    }
    write_test_metadata(&store, partition_ids, InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    (tmpdir, cache, index)
}

async fn load_global_scoring_test_index(
    first_partition_has_impacts: bool,
    second_partition_has_impacts: bool,
) -> (TempObjDir, Arc<LanceCache>, Arc<InvertedIndex>) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let partition_specs = [
        (0, 100, 5_000, 101..111, 5_000, first_partition_has_impacts),
        (1, 200, 1_000, 201..301, 1, second_partition_has_impacts),
    ];
    for (
        partition_id,
        matching_row_id,
        matching_doc_length,
        other_row_ids,
        other_doc_length,
        with_impacts,
    ) in partition_specs
    {
        let mut builder = InnerBuilder::new_with_format_version(
            partition_id,
            false,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V1,
        );
        builder.tokens.get_or_add("alpha");
        builder
            .posting_lists
            .push(PostingListBuilder::new_with_posting_tail_codec(
                false,
                InvertedListFormatVersion::V1.posting_tail_codec(),
            ));
        builder.posting_lists[0].add(0, PositionRecorder::Count(1));
        builder.docs.append(matching_row_id, matching_doc_length);
        for row_id in other_row_ids {
            builder.docs.append(row_id, other_doc_length);
        }
        write_test_partition_with_optional_impacts(
            &store,
            partition_id,
            builder,
            TokenSetFormat::default(),
            with_impacts,
        )
        .await;
    }

    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;
    // Prewarming needs headroom beyond the final resident data for both partitions.
    // Eviction is exercised explicitly with cache.clear().
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 * 1024),
    )));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    (tmpdir, cache, index)
}

fn scored_document_bits(documents: Vec<ScoredDoc>) -> Vec<(u64, u32)> {
    let mut results = documents
        .into_iter()
        .map(|document| (document.row_id, document.score.0.to_bits()))
        .collect::<Vec<_>>();
    results.sort_unstable();
    results
}

#[tokio::test]
async fn test_prepared_scorer_reuse_preserves_deferred_and_resident_results() {
    let (_tmpdir, _cache, index) = load_global_scoring_test_index(true, true).await;
    let tokens = Arc::new(Tokens::new(vec!["alpha".to_owned()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens.as_ref().clone(),
            params.as_ref(),
            None,
            None,
        )
        .await
        .unwrap(),
    );
    assert!(Arc::ptr_eq(
        prepared.reusable_scorer().unwrap(),
        prepared.scorer()
    ));
    let injected_scorer = Arc::new(prepared.scorer().as_ref().clone());
    let injected_prepared = Arc::new(
        crate::scalar::inverted::prepare_bm25_query(
            std::slice::from_ref(&index),
            tokens.as_ref().clone(),
            params.as_ref(),
            None,
            Some(injected_scorer.clone()),
        )
        .await
        .unwrap(),
    );
    assert!(Arc::ptr_eq(injected_prepared.scorer(), &injected_scorer));
    assert!(injected_prepared.reusable_scorer().is_none());
    assert_eq!(Arc::strong_count(&injected_scorer), 2);

    let mut expected = None;
    for is_resident in [false, true] {
        if is_resident {
            index
                .prewarm_with_options(&FtsPrewarmOptions::default())
                .await
                .unwrap();
        }
        assert_eq!(index.has_resident_document_projections(), is_resident);
        for query in [&prepared, &injected_prepared] {
            let actual = scored_document_bits(
                index
                    .bm25_search_prepared_documents(
                        query.clone(),
                        params.clone(),
                        Operator::Or,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                    )
                    .await
                    .unwrap(),
            );
            if let Some(expected) = &expected {
                assert_eq!(&actual, expected, "resident={is_resident}");
            } else {
                expected = Some(actual);
            }
            assert_eq!(Arc::strong_count(&injected_scorer), 2);
            assert_eq!(index.has_resident_document_projections(), is_resident);
        }
    }
}

#[tokio::test]
async fn test_wand_exactness_certificate_support_requires_all_impact_postings() {
    let (_tmpdir, _cache, mixed_impact_index) = load_global_scoring_test_index(true, false).await;
    assert!(!mixed_impact_index.is_legacy());
    assert!(!mixed_impact_index.supports_wand_exactness_certificate());

    let (_tmpdir, _cache, all_impact_index) = load_global_scoring_test_index(true, true).await;
    assert!(!all_impact_index.is_legacy());
    assert!(all_impact_index.supports_wand_exactness_certificate());
}

#[tokio::test]
async fn test_no_impact_segments_preserve_global_bm25_top_k() {
    // Segment-local BM25 strongly favors beta in the first segment, while
    // corpus-wide IDF makes every alpha row the true global winner.
    let mut alpha_partition = InnerBuilder::new_with_format_version(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    alpha_partition.tokens.get_or_add("alpha");
    alpha_partition
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            false,
            InvertedListFormatVersion::V1.posting_tail_codec(),
        ));
    for doc_id in 0_u32..98 {
        alpha_partition.posting_lists[0].add(doc_id, PositionRecorder::Count(1));
        alpha_partition.docs.append(u64::from(doc_id), 1);
    }

    let mut beta_partition = InnerBuilder::new_with_format_version(
        1,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    beta_partition.tokens.get_or_add("beta");
    beta_partition
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            false,
            InvertedListFormatVersion::V1.posting_tail_codec(),
        ));
    beta_partition.posting_lists[0].add(0, PositionRecorder::Count(10));
    beta_partition.docs.append(98, 10);
    beta_partition.posting_lists[0].add(1, PositionRecorder::Count(5));
    beta_partition.docs.append(99, 10);

    let mut second_segment = InnerBuilder::new_with_format_version(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    second_segment.tokens.get_or_add("beta");
    second_segment
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            false,
            InvertedListFormatVersion::V1.posting_tail_codec(),
        ));
    for doc_id in 0_u32..10_000 {
        second_segment.posting_lists[0].add(doc_id, PositionRecorder::Count(1));
        second_segment.docs.append(1_001 + u64::from(doc_id), 1);
    }

    // One segment itself mixes a no-impact partition with an impact-backed
    // partition. The second segment is no-impact, matching a rolling upgrade.
    let (_first_tmpdir, _first_cache, first_index) =
        load_test_index(vec![(0, alpha_partition, false), (1, beta_partition, true)]).await;
    let (_second_tmpdir, _second_cache, second_index) =
        load_single_partition_test_index(second_segment, false).await;
    for index in [&first_index, &second_index] {
        assert!(!index.is_legacy());
        assert!(!index.supports_wand_exactness_certificate());
    }

    let scorer = MemBM25Scorer::new(
        10_118,
        10_100,
        HashMap::from([("alpha".to_owned(), 98), ("beta".to_owned(), 10_002)]),
    );
    let tokens = Arc::new(Tokens::new(
        vec!["alpha".to_owned(), "beta".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));
    let mut candidates = Vec::new();
    let metrics = Arc::new(NoOpMetricsCollector);
    // Reverse segment visitation so neither the result nor its row-id tie break
    // can accidentally depend on the physical search order.
    for index in [second_index, first_index] {
        let (row_ids, scores) = index
            .bm25_search(
                tokens.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                metrics.clone(),
                Some(&scorer),
            )
            .await
            .unwrap();
        candidates.extend(row_ids.into_iter().zip(scores));
    }
    candidates.sort_unstable_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    candidates.truncate(2);

    // Before the no-impact fallback used the corpus scorer, the bounded
    // partition-local candidate set was [98, 1001]. It omitted the alpha tie
    // group even though row 0 is the true global winner.
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate.0)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(candidates[0].1, candidates[1].1);

    let exact_winner_score = scorer.query_weight("alpha") * scorer.doc_weight(1, 1);
    assert!((exact_winner_score - 4.633_705).abs() < 1e-5);
    assert!((exact_winner_score - candidates[0].1).abs() < 1e-5);
}

#[test]
fn test_global_query_weight_validation_rejects_invalid_values() {
    let scorer = MemBM25Scorer::new(1, 1, HashMap::from([("alpha".to_owned(), 10)]));
    let error = validate_no_impact_scorer_upper_bound("alpha", &scorer).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    let message = error.to_string();
    assert!(message.contains("token \"alpha\""), "{message}");
    assert!(message.contains("got -"), "{message}");
}

#[tokio::test]
async fn test_no_impact_search_rejects_injected_negative_query_weight() {
    let mut builder = InnerBuilder::new_with_format_version(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    builder.tokens.get_or_add("alpha");
    builder
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            false,
            InvertedListFormatVersion::V1.posting_tail_codec(),
        ));
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.docs.append(0, 1);
    let (_tmpdir, _cache, index) = load_single_partition_test_index(builder, false).await;
    let scorer = MemBM25Scorer::new(1, 1, HashMap::from([("alpha".to_owned(), 10)]));
    let error = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["alpha".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(1))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(&scorer),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error.to_string().contains(
            "global BM25 query weight for token \"alpha\" must be finite and non-negative"
        )
    );
}

#[tokio::test]
async fn test_chunked_modern_search_preserves_cold_and_prewarmed_results() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let matching_partitions = 17_u64;
    for partition_id in 0..matching_partitions {
        let mut builder = InnerBuilder::new(partition_id, false, TokenSetFormat::default());
        builder.tokens.get_or_add("pipeline");
        builder.posting_lists.push(PostingListBuilder::new(false));
        builder.posting_lists[0].add(0, PositionRecorder::Count(1));
        builder.docs.append(partition_id * 1_000 + 7, 1);
        builder.write(store.as_ref()).await.unwrap();
    }
    let unmatched_partition = matching_partitions;
    let mut builder = InnerBuilder::new(unmatched_partition, false, TokenSetFormat::default());
    builder.tokens.get_or_add("unrelated");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.docs.append(999_999, 1);
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(
        &store,
        (0..=unmatched_partition).collect(),
        InvertedIndexParams::default(),
    )
    .await;
    let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    let tokens = Arc::new(Tokens::new(vec!["pipeline".to_owned()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(matching_partitions as usize)));

    let search = || {
        index.bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
    };
    let (mut cold_row_ids, cold_scores) = search().await.unwrap();
    cold_row_ids.sort_unstable();
    let expected = (0..matching_partitions)
        .map(|partition_id| partition_id * 1_000 + 7)
        .collect::<Vec<_>>();
    assert_eq!(cold_row_ids, expected);
    assert_eq!(cold_scores.len(), expected.len());

    index
        .prewarm_with_options(&FtsPrewarmOptions::default())
        .await
        .unwrap();
    let (mut prewarmed_row_ids, prewarmed_scores) = search().await.unwrap();
    prewarmed_row_ids.sort_unstable();
    assert_eq!(prewarmed_row_ids, expected);
    assert_eq!(prewarmed_scores, cold_scores);
}

#[tokio::test]
async fn test_prewarmed_modern_search_uses_resident_address_projection() {
    let (_tmpdir, cache, index) = load_global_scoring_test_index(true, true).await;
    let tokens = Arc::new(Tokens::new(vec!["alpha".to_owned()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(2)));

    assert!(!index.has_resident_document_projections());
    let deferred = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert!(!index.has_resident_document_projections());

    index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .prewarm()
        .await
        .unwrap();
    assert!(index.partitions[0].docs.query_ready());
    assert!(!index.has_resident_document_projections());
    let partially_resident = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(partially_resident, deferred);

    let prewarm_options = FtsPrewarmOptions::default();
    futures::future::join_all((0..8).map(|_| index.prewarm_with_options(&prewarm_options)))
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert!(index.document_projections_resident.load(Ordering::Acquire));
    assert!(index.has_resident_document_projections());
    assert!(index.corpus_stats.initialized());
    assert!(index.partitions.iter().all(|partition| {
        partition.docs.query_ready() && partition.inverted_list.modern_posting_validation_ready()
    }));
    assert!(index.prewarm_state.lock().await.satisfies(false));

    let resident = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(resident, deferred);
    assert_eq!(resident.0.len(), 2);
    assert!(resident.0.contains(&100));
    assert!(resident.0.contains(&200));

    cache.clear().await;
    assert!(index.document_projections_resident.load(Ordering::Acquire));
    assert_eq!(cache.size().await, 0);
    let resident_address_owners = index
        .partitions
        .iter()
        .map(|partition| {
            partition
                .docs
                .modern()
                .unwrap()
                .address_buffer_handle()
                .strong_count()
        })
        .collect::<Vec<_>>();
    assert_eq!(resident_address_owners, vec![0, 0]);
    assert!(
        index
            .partitions
            .iter()
            .all(|partition| { !partition.docs.modern().unwrap().projection_resident() })
    );

    let after_eviction = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(after_eviction, deferred);
    assert!(!index.document_projections_resident.load(Ordering::Acquire));

    cache.clear().await;
    index.prewarm_with_options(&prewarm_options).await.unwrap();
    assert!(index.document_projections_resident_now());
    assert!(index.document_projections_resident.load(Ordering::Acquire));

    let re_prewarms_after_eviction = index
        .bm25_search(
            tokens,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(re_prewarms_after_eviction, deferred);
}

#[tokio::test]
async fn test_resident_modern_search_loads_partition_stats_without_global_stats() {
    let (_tmpdir, _cache, index) = load_global_scoring_test_index(true, false).await;
    assert!(index.corpus_stats.get().is_none());
    assert!(
        index
            .partitions
            .iter()
            .all(|partition| partition.docs.cached_stats().is_none())
    );

    for partition in index.partitions.iter() {
        partition
            .docs
            .modern()
            .unwrap()
            .address_projection()
            .await
            .unwrap();
    }
    assert!(index.has_resident_document_projections());

    let scorer = MemBM25Scorer::new(56_100, 112, HashMap::from([("alpha".to_owned(), 2)]));
    let result = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["alpha".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(2))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(&scorer),
        )
        .await
        .unwrap();

    assert_eq!(result.0.len(), 2);
    assert!(result.0.contains(&100));
    assert!(result.0.contains(&200));
    assert!(index.corpus_stats.get().is_none());
    assert!(
        index
            .partitions
            .iter()
            .all(|partition| partition.docs.cached_stats().is_some())
    );
}

#[test]
fn rescore_folds_positions_in_term_index_order() {
    let scorer = MemBM25Scorer::new(1_000, 100, HashMap::from([("alpha".to_owned(), 1)]));
    let doc_length = 10;
    let doc_weight = scorer.doc_weight(1, doc_length);
    assert!(doc_weight.is_finite() && doc_weight > 0.0);

    // One dominant position and three small ones. A left-to-right fold drops
    // the small terms, so this fixture distinguishes it from summing the
    // first position alone and the rest separately.
    let idf_by_position = vec![
        1.0e8 / doc_weight,
        3.0 / doc_weight,
        3.0 / doc_weight,
        3.0 / doc_weight,
    ];
    let position_scores = idf_by_position
        .iter()
        .map(|idf| idf * doc_weight)
        .collect::<Vec<_>>();
    let folded = position_scores
        .iter()
        .fold(0.0_f32, |sum, score| sum + score);
    let first_position_alone = position_scores[0]
        + position_scores[1..]
            .iter()
            .fold(0.0_f32, |sum, score| sum + score);
    assert_ne!(
        folded.to_bits(),
        first_position_alone.to_bits(),
        "fixture must distinguish folding positions from summing expansions first"
    );

    let freqs = (0..4)
        .map(|term_index| (term_index, 1))
        .collect::<crate::scalar::inverted::wand::CandidateFreqs>();
    let scored = rescore_partition_candidates(
        PartitionCandidates {
            idf_by_position,
            grouped_expansions: Vec::new(),
            candidates: vec![DocCandidate {
                document: 42u64,
                freqs,
                doc_length,
                score: 0.0,
            }],
        },
        &scorer,
    );

    // Term indices are the order WAND folded when it admitted the document,
    // so rescoring must fold the same way or a threshold could reject a document
    // that this score would have kept.
    assert_eq!(scored, vec![(42u64, folded)]);
}

async fn search_test_impact_partition(
    partition: &InvertedPartition,
    tokens: &Tokens,
    params: &FtsSearchParams,
    scorer: Arc<MemBM25Scorer>,
    shared_threshold: Arc<AtomicU32>,
) -> Vec<DocCandidate<DocId>> {
    let LoadedPostings {
        postings,
        grouped_expansions,
        impact_safe,
        exact_scoring_required,
        no_impact_fallback,
        ..
    } = partition
        .load_posting_lists(
            tokens,
            params,
            Operator::Or,
            scorer.as_ref(),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    assert!(impact_safe);
    assert!(!exact_scoring_required);
    assert!(!no_impact_fallback);
    assert!(grouped_expansions.is_empty());

    let documents = partition.docs.modern().unwrap();
    let lengths = documents.lengths().await.unwrap();
    let visibility = documents.visibility(NoFilter.mask(), false).await.unwrap();
    partition
        .bm25_search_modern(
            lengths.as_ref(),
            &visibility,
            params,
            Operator::Or,
            postings,
            Some(scorer),
            SharedNormAddends::default(),
            &NoOpMetricsCollector,
            shared_threshold,
        )
        .unwrap()
}

async fn load_no_impact_bulk_conjunction_test_index(
    with_positions: bool,
) -> (TempObjDir, Arc<LanceCache>, Arc<InvertedIndex>) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut floor_partition = InnerBuilder::new_with_format_version(
        0,
        with_positions,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    let mut winner_partition = InnerBuilder::new_with_format_version(
        1,
        with_positions,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    for builder in [&mut floor_partition, &mut winner_partition] {
        for token in ["lead", "follow"] {
            builder.tokens.get_or_add(token);
            builder
                .posting_lists
                .push(PostingListBuilder::new_with_posting_tail_codec(
                    with_positions,
                    InvertedListFormatVersion::V1.posting_tail_codec(),
                ));
        }
    }

    if with_positions {
        floor_partition.posting_lists[0].add(0, PositionRecorder::Position(vec![0].into()));
        floor_partition.posting_lists[1].add(0, PositionRecorder::Position(vec![1].into()));
    } else {
        floor_partition.posting_lists[0].add(0, PositionRecorder::Count(1));
        floor_partition.posting_lists[1].add(0, PositionRecorder::Count(1));
    }
    floor_partition.docs.append(100, 2);
    for row_id in 101..10_100 {
        floor_partition.docs.append(row_id, 100);
    }

    let lead_positions = (0..63).map(|position| position * 2).collect::<Vec<_>>();
    let follow_positions = (0..63).map(|position| position * 2 + 1).collect::<Vec<_>>();
    for doc_id in 0_u32..100 {
        if with_positions {
            winner_partition.posting_lists[0].add(
                doc_id,
                PositionRecorder::Position(lead_positions.clone().into()),
            );
            winner_partition.posting_lists[1].add(
                doc_id,
                PositionRecorder::Position(follow_positions.clone().into()),
            );
        } else {
            winner_partition.posting_lists[0].add(doc_id, PositionRecorder::Count(63));
            winner_partition.posting_lists[1].add(doc_id, PositionRecorder::Count(63));
        }
        winner_partition
            .docs
            .append(20_000 + u64::from(doc_id), 126);
    }

    for (partition_id, builder) in [(0, floor_partition), (1, winner_partition)] {
        write_test_partition_with_optional_impacts_and_positions(
            &store,
            partition_id,
            builder,
            TokenSetFormat::default(),
            false,
            with_positions,
        )
        .await;
    }
    let params = InvertedIndexParams::default().with_position(with_positions);
    write_test_metadata(&store, vec![0, 1], params).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    (tmpdir, cache, index)
}

async fn assert_no_impact_bulk_conjunction_preserves_winner(with_phrase: bool) {
    let (_tmpdir, _cache, index) = load_no_impact_bulk_conjunction_test_index(with_phrase).await;
    let tokens = Arc::new(Tokens::new(
        vec!["lead".to_owned(), "follow".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(1))
            .with_phrase_slop(with_phrase.then_some(0)),
    );
    let scorer = Arc::new(
        index
            .bm25_base_scorer(tokens.as_ref(), params.as_ref(), None)
            .await
            .unwrap(),
    );
    let shared_threshold = Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()));
    let shared_norm_addends = SharedNormAddends::default();
    let mut results = Vec::new();
    let mut published_floors = Vec::new();
    for partition_id in [0, 1] {
        let partition = index
            .partitions
            .iter()
            .find(|partition| partition.id() == partition_id)
            .unwrap();
        let LoadedPostings {
            postings,
            grouped_expansions,
            impact_safe,
            exact_scoring_required,
            no_impact_fallback,
            ..
        } = partition
            .load_posting_lists(
                tokens.as_ref(),
                params.as_ref(),
                Operator::And,
                scorer.as_ref(),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(!impact_safe);
        assert!(exact_scoring_required);
        assert!(no_impact_fallback);
        assert!(grouped_expansions.is_empty());

        let documents = partition.docs.modern().unwrap();
        let lengths = documents.lengths().await.unwrap();
        let visibility = documents.visibility(NoFilter.mask(), false).await.unwrap();
        results.push(
            partition
                .bm25_search_modern(
                    lengths.as_ref(),
                    &visibility,
                    params.as_ref(),
                    Operator::And,
                    postings,
                    Some(scorer.clone()),
                    shared_norm_addends.clone(),
                    &NoOpMetricsCollector,
                    shared_threshold.clone(),
                )
                .unwrap(),
        );
        published_floors.push(f32::from_bits(shared_threshold.load(Ordering::Relaxed)));
    }

    assert_eq!(results[0].len(), 1);
    assert!(published_floors[0] > 0.0);
    let winner_score = 2.0 * scorer.query_weight("lead") * scorer.doc_weight(63, 126);
    assert!(winner_score > published_floors[0]);
    assert_eq!(results[1].len(), 1);
    assert_eq!(results[1][0].document, DocId::new(0));
}

#[tokio::test]
async fn test_no_impact_bulk_and_uses_global_frequency_clamp_bound() {
    assert_no_impact_bulk_conjunction_preserves_winner(false).await;
}

#[tokio::test]
async fn test_no_impact_bulk_phrase_uses_global_frequency_clamp_bound() {
    assert_no_impact_bulk_conjunction_preserves_winner(true).await;
}

#[tokio::test]
async fn test_impact_partitions_share_global_threshold_without_pruning_winner() {
    // Partition 0 wins under its local corpus statistics but loses under
    // the global statistics. If its local score escapes into the shared
    // floor, partition 1 will incorrectly prune the real global winner.
    let (_tmpdir, _cache, index) = load_global_scoring_test_index(true, true).await;
    let first_partition = index
        .partitions
        .iter()
        .find(|partition| partition.id() == 0)
        .unwrap();
    let second_partition = index
        .partitions
        .iter()
        .find(|partition| partition.id() == 1)
        .unwrap();

    let tokens = Arc::new(Tokens::new(vec!["alpha".to_owned()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let scorer = Arc::new(
        index
            .bm25_base_scorer(tokens.as_ref(), params.as_ref(), None)
            .await
            .unwrap(),
    );
    first_partition
        .inverted_list
        .ensure_metadata_loaded()
        .await
        .unwrap();
    second_partition
        .inverted_list
        .ensure_metadata_loaded()
        .await
        .unwrap();
    let first_local_scorer = IndexBM25Scorer::new(std::iter::once(first_partition.as_ref()));
    let second_local_scorer = IndexBM25Scorer::new(std::iter::once(second_partition.as_ref()));
    let first_local_score =
        first_local_scorer.query_weight("alpha") * first_local_scorer.doc_weight(1, 5_000);
    let second_local_score =
        second_local_scorer.query_weight("alpha") * second_local_scorer.doc_weight(1, 1_000);
    assert!(first_local_score > second_local_score);
    let shared_threshold = Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()));

    // Search sequentially so partition 0 deterministically publishes its
    // score before partition 1 evaluates its impact upper bound.
    let first_candidates = search_test_impact_partition(
        first_partition,
        tokens.as_ref(),
        params.as_ref(),
        scorer.clone(),
        shared_threshold.clone(),
    )
    .await;
    assert_eq!(first_candidates.len(), 1);
    assert_eq!(first_candidates[0].document, DocId::new(0));
    let first_score =
        scorer.query_weight("alpha") * scorer.doc_weight(1, first_candidates[0].doc_length);
    let published_threshold = f32::from_bits(shared_threshold.load(Ordering::Relaxed));
    assert!(
        (published_threshold - first_score).abs() < 1e-6,
        "published threshold: {published_threshold}, expected global score: {first_score}"
    );

    let second_candidates = search_test_impact_partition(
        second_partition,
        tokens.as_ref(),
        params.as_ref(),
        scorer.clone(),
        shared_threshold.clone(),
    )
    .await;
    assert_eq!(second_candidates.len(), 1);
    assert_eq!(second_candidates[0].document, DocId::new(0));
    let second_score =
        scorer.query_weight("alpha") * scorer.doc_weight(1, second_candidates[0].doc_length);
    assert!(
        second_score > first_score,
        "second score: {second_score}, first score: {first_score}"
    );
    assert!((f32::from_bits(shared_threshold.load(Ordering::Relaxed)) - second_score).abs() < 1e-6);

    let (row_ids, scores) = index
        .bm25_search(
            tokens,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(row_ids, vec![200]);
    assert_eq!(scores.len(), 1);
    assert!((scores[0] - second_score).abs() < 1e-6);
}

#[tokio::test]
async fn test_mixed_impact_and_legacy_partitions_use_global_final_scores() {
    let (_tmpdir, _cache, index) = load_global_scoring_test_index(true, false).await;

    let impact_partition = index
        .partitions
        .iter()
        .find(|partition| partition.id() == 0)
        .unwrap();
    let legacy_partition = index
        .partitions
        .iter()
        .find(|partition| partition.id() == 1)
        .unwrap();

    let impact_posting = impact_partition
        .inverted_list
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(impact_posting.has_impacts());

    let legacy_posting = legacy_partition
        .inverted_list
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!legacy_posting.has_impacts());

    let tokens = Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let metrics = Arc::new(NoOpMetricsCollector);
    let (row_ids, scores) = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            metrics.clone(),
            None,
        )
        .await
        .unwrap();

    assert_eq!(row_ids, vec![200]);
    assert_eq!(row_ids.len(), scores.len());

    let scorer = index
        .bm25_base_scorer(tokens.as_ref(), params.as_ref(), None)
        .await
        .unwrap();
    let expected_score = scorer.query_weight("alpha") * scorer.doc_weight(1, 1_000);
    assert!(
        (scores[0] - expected_score).abs() < 1e-6,
        "score: {}, expected: {}",
        scores[0],
        expected_score
    );
}

#[tokio::test]
async fn test_two_no_impact_partitions_share_global_scorer_and_threshold() {
    // Both no-impact partitions must score and prune in the same corpus-global
    // space before publishing a shared threshold.
    let (_tmpdir, _cache, index) = load_global_scoring_test_index(false, false).await;
    for partition in index.partitions.iter() {
        let posting = partition
            .inverted_list
            .posting_list(0, false, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(!posting.has_impacts());
    }

    let tokens = Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
    let metrics = Arc::new(NoOpMetricsCollector);
    let (row_ids, scores) = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::Or,
            Arc::new(NoFilter),
            metrics.clone(),
            None,
        )
        .await
        .unwrap();

    assert_eq!(row_ids, vec![200]);
    assert_eq!(scores.len(), 1);
    let scorer = index
        .bm25_base_scorer(tokens.as_ref(), params.as_ref(), None)
        .await
        .unwrap();
    let expected_score = scorer.query_weight("alpha") * scorer.doc_weight(1, 1_000);
    assert!(
        (scores[0] - expected_score).abs() < 1e-6,
        "score: {}, expected global score: {}",
        scores[0],
        expected_score
    );
}

#[tokio::test]
async fn test_and_query_returns_empty_when_exact_term_missing() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("alpha");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.docs.append(100, 1);
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::new(
        vec!["alpha".to_owned(), "missing".to_owned()],
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let prefilter = Arc::new(NoFilter);
    let metrics = Arc::new(NoOpMetricsCollector);

    let (and_row_ids, _) = index
        .bm25_search(
            tokens.clone(),
            params.clone(),
            Operator::And,
            prefilter.clone(),
            metrics.clone(),
            None,
        )
        .await
        .unwrap();
    assert!(
        and_row_ids.is_empty(),
        "AND must not match when any required term is missing"
    );

    let (or_row_ids, _) = index
        .bm25_search(tokens, params, Operator::Or, prefilter, metrics, None)
        .await
        .unwrap();
    assert_eq!(
        or_row_ids,
        vec![100],
        "OR should still match the present term"
    );
}

#[tokio::test]
async fn test_and_query_accepts_same_position_alternatives() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for token in ["getusername", "get", "user", "name"] {
        builder.tokens.get_or_add(token);
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    // Doc 0 only has the split words. Doc 1 has both the complete
    // identifier and split words. A grouped AND query should accept either
    // `getusername` or `get` at position 0.
    builder.posting_lists[1].add(0, PositionRecorder::Count(1));
    builder.posting_lists[2].add(0, PositionRecorder::Count(1));
    builder.posting_lists[3].add(0, PositionRecorder::Count(1));
    builder.docs.append(100, 3);

    builder.posting_lists[0].add(1, PositionRecorder::Count(1));
    builder.posting_lists[1].add(1, PositionRecorder::Count(1));
    builder.posting_lists[2].add(1, PositionRecorder::Count(1));
    builder.posting_lists[3].add(1, PositionRecorder::Count(1));
    builder.docs.append(101, 4);
    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(&store, vec![0], InvertedIndexParams::code()).await;
    let index = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::with_positions(
        vec![
            "getusername".to_string(),
            "get".to_string(),
            "user".to_string(),
            "name".to_string(),
        ],
        vec![0, 0, 1, 2],
        DocType::Text,
    ));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let (mut row_ids, _) = index
        .bm25_search(
            tokens,
            params,
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    row_ids.sort_unstable();
    assert_eq!(row_ids, vec![100, 101]);
}

#[tokio::test]
async fn test_phrase_query_accepts_same_position_alternatives() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, true, TokenSetFormat::default());
    for token in ["getusername", "get", "user", "name"] {
        builder.tokens.get_or_add(token);
        builder.posting_lists.push(PostingListBuilder::new(true));
    }
    // Doc 0 only has split words. Doc 1 has both the complete identifier
    // and split words at the same position. Doc 2 has the terms but not as
    // an exact phrase.
    builder.posting_lists[1].add(0, PositionRecorder::Position(vec![0].into()));
    builder.posting_lists[2].add(0, PositionRecorder::Position(vec![1].into()));
    builder.posting_lists[3].add(0, PositionRecorder::Position(vec![2].into()));
    builder.docs.append(100, 3);

    builder.posting_lists[0].add(1, PositionRecorder::Position(vec![0].into()));
    builder.posting_lists[1].add(1, PositionRecorder::Position(vec![0].into()));
    builder.posting_lists[2].add(1, PositionRecorder::Position(vec![1].into()));
    builder.posting_lists[3].add(1, PositionRecorder::Position(vec![2].into()));
    builder.docs.append(101, 3);

    builder.posting_lists[0].add(2, PositionRecorder::Position(vec![0].into()));
    builder.posting_lists[2].add(2, PositionRecorder::Position(vec![2].into()));
    builder.posting_lists[3].add(2, PositionRecorder::Position(vec![3].into()));
    builder.docs.append(102, 3);

    builder.write(store.as_ref()).await.unwrap();

    write_test_metadata(
        &store,
        vec![0],
        InvertedIndexParams::code().with_position(true),
    )
    .await;
    let index = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache())
        .await
        .unwrap();

    let tokens = Arc::new(Tokens::with_positions(
        vec![
            "getusername".to_string(),
            "get".to_string(),
            "user".to_string(),
            "name".to_string(),
        ],
        vec![0, 0, 1, 2],
        DocType::Text,
    ));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(10))
            .with_phrase_slop(Some(0)),
    );
    let (mut row_ids, _) = index
        .bm25_search(
            tokens,
            params,
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    row_ids.sort_unstable();
    assert_eq!(row_ids, vec![100, 101]);
}

/// One modern partition whose documents all score identically, written so that
/// doc-id order is the exact reverse of row-address order -- the arrangement
/// consolidation, the parallel build pipeline and remap all produce. Without
/// that reversal a partition's doc-id tiebreak would coincide with address
/// order and the tests below would prove nothing.
async fn load_reversed_address_tie_index(
    num_docs: u64,
) -> (TempObjDir, Arc<LanceCache>, Arc<InvertedIndex>) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new_with_format_version(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V1,
    );
    builder.tokens.get_or_add("alpha");
    builder
        .posting_lists
        .push(PostingListBuilder::new_with_posting_tail_codec(
            false,
            InvertedListFormatVersion::V1.posting_tail_codec(),
        ));
    for doc_id in 0..num_docs {
        // Same frequency over the same document length for every document, so
        // every one of them earns exactly the same BM25 score.
        builder.posting_lists[0].add(doc_id as u32, PositionRecorder::Count(1));
        builder.docs.append(FIRST_TIE_ADDRESS - doc_id, 4);
    }
    write_test_partition_with_optional_impacts_and_positions(
        &store,
        0,
        builder,
        TokenSetFormat::default(),
        true,
        false,
    )
    .await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let cache = Arc::new(LanceCache::with_capacity(4096));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    (tmpdir, cache, index)
}

const FIRST_TIE_ADDRESS: u64 = 1_000;

async fn search_reversed_address_tie(num_docs: u64, limit: usize) -> Vec<u64> {
    let (_tmpdir, _cache, index) = load_reversed_address_tie_index(num_docs).await;
    let (addresses, scores) = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["alpha".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(limit))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    // Guard the premise: if these did not all tie the test would prove nothing.
    for score in &scores {
        assert_eq!(*score, scores[0]);
    }
    addresses
}

#[tokio::test]
async fn test_score_tie_within_partition_is_cut_on_doc_id() {
    // The cut keys on `(score DESC, doc id ASC)`, so a tie is settled by the
    // partition's own doc order. Doc ids 0..4 hold the highest addresses here,
    // which is the point: the answer follows doc order, not address order.
    let addresses = search_reversed_address_tie(20, 4).await;
    assert_eq!(addresses, vec![1000, 999, 998, 997]);
}

#[tokio::test]
async fn test_score_tie_cut_on_doc_id_is_stable_across_limits() {
    // Pagination consistency, the property this ordering exists for: a wider
    // limit extends the narrower answer rather than reshuffling it, so paging
    // through a tie neither skips nor repeats a row.
    let wide = search_reversed_address_tie(20, 8).await;
    assert_eq!(wide, vec![1000, 999, 998, 997, 996, 995, 994, 993]);
    assert_eq!(wide[..4], search_reversed_address_tie(20, 4).await[..]);
}

#[tokio::test]
async fn test_score_tie_far_larger_than_the_limit_still_pages() {
    // The guarantee does not depend on the tie fitting in any budget: 200
    // documents tie at `limit = 4`, and every page is still a prefix of the
    // next. A retention buffer would have had to hold the whole tie to manage
    // this; keying the cut on the doc id the partition already has does not.
    let narrow = search_reversed_address_tie(200, 4).await;
    let wide = search_reversed_address_tie(200, 8).await;
    assert_eq!(narrow, vec![1000, 999, 998, 997]);
    assert_eq!(wide[..4], narrow[..]);
}

#[test]
fn test_rescore_inline_zero_shrink_and_reused_spilled_exact_shrink() {
    use crate::scalar::inverted::index::search_candidates::{
        GroupedExpansionTerms, rescore_candidates_slice_with_memory,
    };
    use crate::scalar::inverted::index::tests::PeakTrackingPool;
    use crate::scalar::inverted::search_memory::FtsSearchMemory;
    use crate::scalar::inverted::wand::{CandidateFreqs, DocCandidate};
    use datafusion_execution::memory_pool::MemoryPool;

    const NUM_DOCS: usize = 4096;
    let scorer = MemBM25Scorer::new(NUM_DOCS as u64, 4, Default::default());
    let idf_by_position = vec![1.0_f32; 16];
    let grouped_cases: [(&str, Vec<GroupedExpansionTerms>); 2] = [
        ("ungrouped", Vec::new()),
        (
            "grouped",
            vec![GroupedExpansionTerms {
                position: 0,
                first_term_index: 16,
                query_weights: vec![1.5_f32].into(),
                _terms_memory: None,
            }],
        ),
    ];

    for (label, grouped) in &grouped_cases {
        // (a) Inline 1-term and 2-term candidates incur 0 candidate_memory shrink() calls during rescore.
        for num_terms in [1usize, 2usize] {
            let output_pool: Arc<dyn MemoryPool> = Arc::new(
                datafusion_execution::memory_pool::GreedyMemoryPool::new(16 * 1024 * 1024),
            );
            let cand_pool = Arc::new(PeakTrackingPool::new(16 * 1024 * 1024));
            let cand_pool_dyn: Arc<dyn MemoryPool> = cand_pool.clone();
            let output_mem = FtsSearchMemory::for_pool(&output_pool).unwrap();
            let cand_mem = FtsSearchMemory::for_pool(&cand_pool_dyn).unwrap();
            let cand_res = cand_mem.reservation();
            let mut candidates: Vec<DocCandidate<DocId>> = Vec::with_capacity(NUM_DOCS);
            let outer_bytes = candidates.capacity() * std::mem::size_of::<DocCandidate<DocId>>();
            cand_res.try_grow(outer_bytes).unwrap();
            for doc in 0..NUM_DOCS {
                let mut freqs = CandidateFreqs::new();
                for t in 0..num_terms {
                    freqs.push((t as u32, 1));
                }
                assert!(!freqs.spilled());
                candidates.push(DocCandidate {
                    document: DocId::new(doc as u32),
                    freqs,
                    doc_length: num_terms as u32,
                    score: 0.0,
                });
            }
            cand_pool.reset_op_counts();
            let scored = rescore_candidates_slice_with_memory(
                &idf_by_position,
                grouped,
                candidates,
                &scorer,
                Some(&output_mem),
                Some(&cand_res),
            )
            .unwrap();
            assert_eq!(scored.len(), NUM_DOCS);
            assert_eq!(
                cand_pool.shrink_calls(),
                0,
                "{label} inline {num_terms}-term rescore must make 0 candidate pool.shrink() calls"
            );
            assert_eq!(
                cand_res.size(),
                outer_bytes,
                "{label} outer candidate vector reservation remains until dropped"
            );
            drop(scored);
            drop(cand_res);
            assert_eq!(output_pool.reserved(), 0);
            assert_eq!(cand_pool_dyn.reserved(), 0);
        }

        // (b) Reused spilled slots holding only 1 pair (`spilled() == true`) must
        // shrink their full retained heap capacity back to 0 frequency bytes.
        let output_pool: Arc<dyn MemoryPool> = Arc::new(
            datafusion_execution::memory_pool::GreedyMemoryPool::new(16 * 1024 * 1024),
        );
        let cand_pool = Arc::new(PeakTrackingPool::new(16 * 1024 * 1024));
        let cand_pool_dyn: Arc<dyn MemoryPool> = cand_pool.clone();
        let output_mem = FtsSearchMemory::for_pool(&output_pool).unwrap();
        let cand_mem = FtsSearchMemory::for_pool(&cand_pool_dyn).unwrap();
        let cand_res = cand_mem.reservation();
        let mut candidates: Vec<DocCandidate<DocId>> = Vec::with_capacity(8);
        let outer_bytes = candidates.capacity() * std::mem::size_of::<DocCandidate<DocId>>();
        cand_res.try_grow(outer_bytes).unwrap();
        let mut total_spilled_bytes = 0usize;
        for doc in 0..8u32 {
            // Simulate a slot that spilled to 16 pairs then was cleared and refilled with 1 pair.
            let mut freqs = CandidateFreqs::new();
            freqs.reserve_exact(16);
            freqs.extend((0..16u32).map(|t| (t, 1)));
            freqs.clear();
            freqs.push((0, 1));
            assert!(freqs.spilled());
            assert_eq!(freqs.len(), 1);
            assert!(freqs.capacity() >= 16);
            let heap_bytes = freqs.capacity() * std::mem::size_of::<(u32, u32)>();
            cand_res.try_grow(heap_bytes).unwrap();
            total_spilled_bytes += heap_bytes;
            candidates.push(DocCandidate {
                document: DocId::new(doc),
                freqs,
                doc_length: 1,
                score: 0.0,
            });
        }
        assert_eq!(cand_res.size(), outer_bytes + total_spilled_bytes);
        cand_pool.reset_op_counts();
        let scored = rescore_candidates_slice_with_memory(
            &idf_by_position,
            grouped,
            candidates,
            &scorer,
            Some(&output_mem),
            Some(&cand_res),
        )
        .unwrap();
        assert_eq!(scored.len(), 8);
        assert_eq!(
            cand_pool.shrink_calls(),
            8,
            "{label} reused spilled slots must each shrink their retained heap bytes"
        );
        assert_eq!(
            cand_res.size(),
            outer_bytes,
            "{label} frequency charges must reach 0 while outer candidate reservation remains"
        );
        drop(scored);
        drop(cand_res);
        assert_eq!(output_pool.reserved(), 0);
        assert_eq!(cand_pool_dyn.reserved(), 0);
    }

    // (c) Deterministic mid-rescore immediate-shrink check under a tight shared pool:
    // Pause synchronously inside `MemoryPool::shrink` on the 1,024th rescored
    // 4-term candidate (32,768 B freed so far) and verify a concurrent peer can
    // immediately reserve all 32,768 B mid-rescore (would fail if shrinks were
    // batched or delayed until end-of-rescore).
    #[derive(Debug)]
    struct MidRescorePeerCheckPool {
        inner: datafusion_execution::memory_pool::GreedyMemoryPool,
        shrink_count: std::sync::atomic::AtomicUsize,
        trigger_at: usize,
        peer_request_bytes: usize,
        peer_checked: std::sync::atomic::AtomicBool,
    }

    impl std::fmt::Display for MidRescorePeerCheckPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Display::fmt(&self.inner, f)
        }
    }

    impl MemoryPool for MidRescorePeerCheckPool {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) {
            self.inner.grow(reservation, additional);
        }

        fn shrink(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            shrink: usize,
        ) {
            self.inner.shrink(reservation, shrink);
            let n = self.shrink_count.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.trigger_at {
                // Attempt an exact peer allocation mid-rescore using the bytes
                // freed by the first `trigger_at` rescored candidates.
                self.inner
                    .try_grow(reservation, self.peer_request_bytes)
                    .expect("peer must be able to claim freed bytes mid-rescore");
                self.inner.shrink(reservation, self.peer_request_bytes);
                self.peer_checked.store(true, Ordering::SeqCst);
            }
        }

        fn try_grow(
            &self,
            reservation: &datafusion_execution::memory_pool::MemoryReservation,
            additional: usize,
        ) -> datafusion_common::Result<()> {
            self.inner.try_grow(reservation, additional)
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }

        fn memory_limit(&self) -> datafusion_execution::memory_pool::MemoryLimit {
            self.inner.memory_limit()
        }

        fn register(&self, consumer: &datafusion_execution::memory_pool::MemoryConsumer) {
            self.inner.register(consumer);
        }

        fn unregister(&self, consumer: &datafusion_execution::memory_pool::MemoryConsumer) {
            self.inner.unregister(consumer);
        }
    }

    const MID_RESCORE_HITS: usize = 1024;
    let cand_outer_bytes = NUM_DOCS * std::mem::size_of::<DocCandidate<DocId>>();
    let freq_bytes = NUM_DOCS * 4 * std::mem::size_of::<(u32, u32)>();
    let output_bytes = NUM_DOCS * std::mem::size_of::<(DocId, f32)>();
    let mid_freed_bytes = MID_RESCORE_HITS * 4 * std::mem::size_of::<(u32, u32)>();
    let tight_limit = cand_outer_bytes + freq_bytes + output_bytes;
    let mid_pool = Arc::new(MidRescorePeerCheckPool {
        inner: datafusion_execution::memory_pool::GreedyMemoryPool::new(tight_limit),
        shrink_count: std::sync::atomic::AtomicUsize::new(0),
        trigger_at: MID_RESCORE_HITS,
        peer_request_bytes: mid_freed_bytes,
        peer_checked: std::sync::atomic::AtomicBool::new(false),
    });
    let pool: Arc<dyn MemoryPool> = mid_pool.clone();
    let mem = FtsSearchMemory::for_pool(&pool).unwrap();
    let cand_res = mem.reservation();
    let mut candidates: Vec<DocCandidate<DocId>> = Vec::with_capacity(NUM_DOCS);
    assert_eq!(candidates.capacity(), NUM_DOCS);
    cand_res.try_grow(cand_outer_bytes + freq_bytes).unwrap();
    for doc in 0..NUM_DOCS {
        let mut freqs = CandidateFreqs::new();
        freqs.reserve_exact(4);
        freqs.extend((0..4u32).map(|t| (t, 1)));
        assert!(freqs.spilled());
        assert_eq!(freqs.capacity(), 4);
        candidates.push(DocCandidate {
            document: DocId::new(doc as u32),
            freqs,
            doc_length: 4,
            score: 0.0,
        });
    }
    let scored = rescore_candidates_slice_with_memory(
        &idf_by_position,
        &[],
        candidates,
        &scorer,
        Some(&mem),
        Some(&cand_res),
    )
    .unwrap();
    assert!(
        mid_pool.peer_checked.load(Ordering::SeqCst),
        "mid-rescore peer allocation check must have executed at candidate #{MID_RESCORE_HITS}"
    );
    assert_eq!(
        mid_pool.shrink_count.load(Ordering::SeqCst),
        NUM_DOCS,
        "every spilled candidate must shrink immediately during rescore"
    );
    assert_eq!(cand_res.size(), cand_outer_bytes);
    drop(scored);
    drop(cand_res);
    assert_eq!(pool.reserved(), 0);
}
