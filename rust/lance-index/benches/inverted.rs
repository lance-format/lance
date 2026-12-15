// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmark of HNSW graph.
//!
//!

use std::{sync::Arc, time::Duration};

use arrow_array::{LargeStringArray, RecordBatch, UInt64Array};
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::stream;
use itertools::Itertools;
use lance_core::ROW_ADDR;
use lance_core::cache::LanceCache;
use lance_index::prefilter::NoFilter;
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{
    FtsSearchParams, Operator, Tokens, collect_query_tokens,
};
use lance_index::scalar::inverted::{InvertedIndex, InvertedIndexBuilder};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::{
    metrics::NoOpMetricsCollector, scalar::inverted::tokenizer::InvertedIndexParams,
};
use lance_io::object_store::ObjectStore;
#[cfg(target_os = "linux")]
use lance_testing::pprof::{Output, PProfProfiler};
use object_store::path::Path;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::Zipf;

fn bench_inverted(c: &mut Criterion) {
    const TOTAL: usize = 1_000_000;

    let rt = tokio::runtime::Builder::new_multi_thread().build().unwrap();

    let make_store = |path: &std::path::Path| {
        let index_dir = Path::from_filesystem_path(path).unwrap();
        rt.block_on(async {
            Arc::new(LanceIndexStore::new(
                Arc::new(ObjectStore::local()),
                index_dir,
                Arc::new(LanceCache::no_cache()),
            ))
        })
    };
    let indexing_tempdir = tempfile::tempdir().unwrap();
    let indexing_store = make_store(indexing_tempdir.path());
    let indexing_with_positions_tempdir = tempfile::tempdir().unwrap();
    let indexing_with_positions_store = make_store(indexing_with_positions_tempdir.path());
    let phrase_search_tempdir = tempfile::tempdir().unwrap();
    let phrase_search_store = make_store(phrase_search_tempdir.path());

    let row_id_col = Arc::new(UInt64Array::from(
        (0..TOTAL).map(|i| i as u64).collect_vec(),
    ));

    // Generate Zipf-distributed words to better reflect real-world term frequency.
    const VOCAB_SIZE: usize = 100_000;
    const MIN_WORDS: usize = 1;
    const MAX_WORDS: usize = 100;
    const ZIPF_EXPONENT: f64 = 1.1;
    let vocab: Vec<String> = (0..VOCAB_SIZE).map(|i| format!("term{i:05}")).collect();
    let word_zipf = Zipf::new(VOCAB_SIZE as f64, ZIPF_EXPONENT).unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    let mut docs = Vec::with_capacity(TOTAL);
    for _ in 0..TOTAL {
        let num_words = rng.random_range(MIN_WORDS..=MAX_WORDS);
        let mut doc = String::with_capacity(num_words * 8);
        for i in 0..num_words {
            let idx = (rng.sample(word_zipf) as usize).clamp(1, VOCAB_SIZE) - 1;
            if i > 0 {
                doc.push(' ');
            }
            doc.push_str(&vocab[idx]);
        }
        docs.push(doc);
    }
    let doc_col = Arc::new(LargeStringArray::from(docs));
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", arrow_schema::DataType::LargeUtf8, false),
            arrow_schema::Field::new(ROW_ADDR, arrow_schema::DataType::UInt64, false),
        ])
        .into(),
        vec![doc_col.clone(), row_id_col],
    )
    .unwrap();

    c.bench_function(format!("invert_indexing({TOTAL})").as_str(), |b| {
        b.to_async(&rt).iter(|| async {
            let stream = RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch.clone())]),
            );
            let stream = Box::pin(stream);
            let mut builder =
                InvertedIndexBuilder::new(InvertedIndexParams::default().with_position(false));
            black_box({
                builder
                    .update(stream, indexing_store.as_ref(), None)
                    .await
                    .unwrap();
                builder
            });
        })
    });

    c.bench_function(
        format!("invert_indexing_with_positions({TOTAL})").as_str(),
        |b| {
            b.to_async(&rt).iter(|| async {
                let stream = RecordBatchStreamAdapter::new(
                    batch.schema(),
                    stream::iter(vec![Ok(batch.clone())]),
                );
                let stream = Box::pin(stream);
                let mut builder =
                    InvertedIndexBuilder::new(InvertedIndexParams::default().with_position(true));
                black_box({
                    builder
                        .update(stream, indexing_with_positions_store.as_ref(), None)
                        .await
                        .unwrap();
                    builder
                });
            })
        },
    );

    rt.block_on(async {
        let stream =
            RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch.clone())]));
        let stream = Box::pin(stream);
        let mut builder =
            InvertedIndexBuilder::new(InvertedIndexParams::default().with_position(true));
        builder
            .update(stream, phrase_search_store.as_ref(), None)
            .await
            .unwrap();
    });
    let invert_index = rt
        .block_on(async {
            InvertedIndex::load(phrase_search_store, None, &LanceCache::no_cache()).await
        })
        .unwrap();

    let params = FtsSearchParams::new().with_limit(Some(10));
    let no_filter = Arc::new(NoFilter);

    // Get some sample words from the generated documents for search
    let sample_doc = doc_col.value(0);
    let sample_words: Vec<String> = sample_doc
        .split_whitespace()
        .map(|s| s.to_owned())
        .collect();
    let sample_words_len = sample_words.len();
    const TOKENS_PER_QUERY: usize = 15;
    const QUERY_SET_SIZE: usize = 1024;
    let mut query_rng = StdRng::seed_from_u64(7);
    let mut queries = Vec::with_capacity(QUERY_SET_SIZE);
    for _ in 0..QUERY_SET_SIZE {
        let mut query_tokens = Vec::with_capacity(TOKENS_PER_QUERY);
        for _ in 0..TOKENS_PER_QUERY {
            let word_idx = query_rng.random_range(0..sample_words_len);
            query_tokens.push(sample_words[word_idx].clone());
        }
        queries.push(Arc::new(Tokens::new(query_tokens, DocType::Text)));
    }
    let mut query_idx = 0usize;

    c.bench_function(format!("invert_search({TOTAL})").as_str(), |b| {
        b.to_async(&rt).iter(|| {
            // Cycle through pre-generated queries to avoid skewing benchmark results.
            let query = queries[query_idx % queries.len()].clone();
            query_idx = query_idx.wrapping_add(1);
            let invert_index = invert_index.clone();
            let params = params.clone();
            let no_filter = no_filter.clone();
            async move {
                black_box(
                    invert_index
                        .bm25_search(
                            query,
                            params.clone().into(),
                            Operator::Or,
                            no_filter.clone(),
                            Arc::new(NoOpMetricsCollector),
                            None,
                        )
                        .await
                        .unwrap(),
                );
            }
        })
    });

    let phrase_params = FtsSearchParams::new()
        .with_limit(Some(10))
        .with_phrase_slop(Some(0));
    let phrase_pairs = sample_words
        .windows(2)
        .map(|pair| {
            Arc::new(Tokens::new(
                pair.iter().map(|s| s.to_string()).collect(),
                DocType::Text,
            ))
        })
        .collect_vec();
    let mut phrase_query_idx = 0usize;

    c.bench_function(format!("invert_phrase_search({TOTAL})").as_str(), |b| {
        b.to_async(&rt).iter(|| {
            let query = phrase_pairs[phrase_query_idx % phrase_pairs.len()].clone();
            phrase_query_idx = phrase_query_idx.wrapping_add(1);
            let invert_index = invert_index.clone();
            let params = phrase_params.clone();
            let no_filter = no_filter.clone();
            async move {
                black_box(
                    invert_index
                        .bm25_search(
                            query,
                            params.clone().into(),
                            Operator::And,
                            no_filter.clone(),
                            Arc::new(NoOpMetricsCollector),
                            None,
                        )
                        .await
                        .unwrap(),
                );
            }
        })
    });

    // Fuzziness 1 expands each word to the vocabulary terms one edit away, so
    // every query position holds dozens of alternatives. Document 0 holds both
    // words of every pair, so each query has a match. One such query can take
    // seconds, so every iteration runs the same pairs instead of cycling: a
    // faster build would otherwise time a different mix of queries.
    let fuzzy_params = Arc::new(params.clone().with_fuzziness(Some(1)));
    c.bench_function(format!("invert_fuzzy_and_search({TOTAL})").as_str(), |b| {
        b.to_async(&rt).iter(|| async {
            for query in phrase_pairs.iter().take(3) {
                let (row_ids, _) = invert_index
                    .bm25_search(
                        query.clone(),
                        fuzzy_params.clone(),
                        Operator::And,
                        no_filter.clone(),
                        Arc::new(NoOpMetricsCollector),
                        None,
                    )
                    .await
                    .unwrap();
                assert!(!row_ids.is_empty());
            }
        })
    });

    // Code lines where the identifier `new_dataset` is on one row in 16 and its
    // first subword `new` on every row. With `split_identifiers` and
    // `preserve_original`, the query `new_dataset` puts both at its first
    // position, which AND and phrase queries score as one clause.
    const CODE_ROWS: usize = 65_536;
    let code_docs = LargeStringArray::from_iter_values((0..CODE_ROWS).map(|row| {
        if row % 16 == 0 {
            format!("let dataset = new_dataset(uri_{row}).await?;")
        } else {
            format!("let dataset = Dataset::new(uri_{row}).await?;")
        }
    }));
    let code_batch = RecordBatch::try_new(
        batch.schema(),
        vec![
            Arc::new(code_docs),
            Arc::new(UInt64Array::from_iter_values(0..CODE_ROWS as u64)),
        ],
    )
    .unwrap();
    let code_tempdir = tempfile::tempdir().unwrap();
    let code_store = make_store(code_tempdir.path());
    let code_index = rt.block_on(async {
        let stream =
            RecordBatchStreamAdapter::new(code_batch.schema(), stream::iter(vec![Ok(code_batch)]));
        let mut builder = InvertedIndexBuilder::new(
            InvertedIndexParams::code()
                .split_identifiers(true)
                .preserve_original(true)
                .with_position(true),
        );
        builder
            .update(Box::pin(stream), code_store.as_ref(), None)
            .await
            .unwrap();
        InvertedIndex::load(code_store, None, &LanceCache::no_cache())
            .await
            .unwrap()
    });
    let identifier = Arc::new(collect_query_tokens(
        "new_dataset",
        &mut code_index.tokenizer(),
    ));
    for (kind, params) in [("and", &params), ("phrase", &phrase_params)] {
        c.bench_function(
            format!("invert_identifier_{kind}_search({CODE_ROWS})").as_str(),
            |b| {
                b.to_async(&rt).iter(|| async {
                    let (row_ids, _) = code_index
                        .bm25_search(
                            identifier.clone(),
                            params.clone().into(),
                            Operator::And,
                            no_filter.clone(),
                            Arc::new(NoOpMetricsCollector),
                            None,
                        )
                        .await
                        .unwrap();
                    assert_eq!(row_ids.len(), 10);
                })
            },
        );
    }
}

#[cfg(target_os = "linux")]
criterion_group!(
    name=benches;
    config = Criterion::default()
        .measurement_time(Duration::from_secs(10))
        .sample_size(10)
        .with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)));
    targets = bench_inverted);

// Non-linux version does not support pprof.
#[cfg(not(target_os = "linux"))]
criterion_group!(
    name=benches;
    config = Criterion::default()
        .measurement_time(Duration::from_secs(10))
        .sample_size(10);
    targets = bench_inverted);

criterion_main!(benches);
