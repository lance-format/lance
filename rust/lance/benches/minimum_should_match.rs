// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmark for root Boolean `minimum_should_match` FTS queries.
//!
//! `MinimumShouldMatchExec` (`rust/lance/src/io/exec/fts/minimum_should_match.rs`)
//! prunes a document as soon as its current vote count plus every SHOULD clause
//! it hasn't been checked against yet still falls short of `minimum`: that
//! document can never reach the threshold, so there's no point carrying it
//! through the remaining clauses. This scenario is exactly the one that
//! benefits: many SHOULD clauses with a `minimum` that most documents cannot
//! reach, so most of the map is prunable well before the last clause.
//!
//! Compare commit-to-commit for a before/after of the pruning change itself;
//! this benchmark does not carry two implementations side by side.
//!
//! ## Configuration
//!
//! - `MSM_BENCH_DOCS`: number of synthetic documents (default: 20000, minimum: 1).
//! - `MSM_BENCH_SAMPLE_SIZE`: criterion sample size (default: 10, minimum: 10).
//!
//! Run with:
//!
//! ```bash
//! cargo bench --bench minimum_should_match
//! ```

use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::index::DatasetIndexExt;
use lance_index::IndexType;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{BooleanQuery, FtsQuery, MatchQuery, Occur};
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use rand::{Rng, SeedableRng, rngs::StdRng};
use tempfile::TempDir;
use tokio::runtime::Runtime;

const SHARED_TERM: &str = "headphones";
/// Matches the PR #13716 benchmark methodology: independent terms are drawn
/// with this inclusion probability, so most documents match only a few of
/// many clauses.
const INCLUSION_PROBABILITY: f64 = 0.35;
/// Rare-term inclusion probability for the skewed, low-threshold scenario:
/// low enough that almost no document matches more than one rare clause.
const SKEWED_RARE_PROBABILITY: f64 = 0.0001;

fn env_usize(name: &str, default: usize, minimum: usize) -> usize {
    let value = match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be an integer, got {value:?}")),
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => panic!("failed to read {name}: {error}"),
    };
    assert!(
        value >= minimum,
        "{name} must be at least {minimum}, got {value}"
    );
    value
}

fn term_names(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("term{i}")).collect()
}

fn generate_body(rng: &mut StdRng, terms: &[String]) -> String {
    let mut words = vec![SHARED_TERM.to_string()];
    for term in terms {
        if rng.random_bool(INCLUSION_PROBABILITY) {
            words.push(term.clone());
        }
    }
    words.join(" ")
}

/// A common first term every document matches, followed by many rare terms
/// almost no document matches -- the shape where an unconditional per-clause
/// sweep regresses: with a low `minimum` every stored entry already clears
/// it (its count is already at least 1 from the common term), so a sweep
/// that doesn't check that first scans the whole map on every remaining
/// clause without ever removing anything.
fn generate_skewed_body(rng: &mut StdRng, common_term: &str, rare_terms: &[String]) -> String {
    let mut words = vec![SHARED_TERM.to_string(), common_term.to_string()];
    for term in rare_terms {
        if rng.random_bool(SKEWED_RARE_PROBABILITY) {
            words.push(term.clone());
        }
    }
    words.join(" ")
}

async fn setup_dataset(num_docs: usize, terms: &[String], seed: u64) -> (TempDir, Dataset) {
    let dir = TempDir::new().unwrap();
    let uri = format!("file://{}", dir.path().display());
    let mut rng = StdRng::seed_from_u64(seed);
    let ids = Arc::new(Int32Array::from_iter_values(0..num_docs as i32));
    let bodies = Arc::new(StringArray::from_iter_values(
        (0..num_docs).map(|_| generate_body(&mut rng, terms)),
    ));
    let batch =
        RecordBatch::try_from_iter(vec![("id", ids as ArrayRef), ("body", bodies as ArrayRef)])
            .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(false)
                .stem(false)
                .remove_stop_words(false),
            false,
        )
        .await
        .unwrap();
    (dir, dataset)
}

async fn setup_skewed_dataset(
    num_docs: usize,
    common_term: &str,
    rare_terms: &[String],
    seed: u64,
) -> (TempDir, Dataset) {
    let dir = TempDir::new().unwrap();
    let uri = format!("file://{}", dir.path().display());
    let mut rng = StdRng::seed_from_u64(seed);
    let ids = Arc::new(Int32Array::from_iter_values(0..num_docs as i32));
    let bodies =
        Arc::new(StringArray::from_iter_values((0..num_docs).map(|_| {
            generate_skewed_body(&mut rng, common_term, rare_terms)
        })));
    let batch =
        RecordBatch::try_from_iter(vec![("id", ids as ArrayRef), ("body", bodies as ArrayRef)])
            .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(false)
                .stem(false)
                .remove_stop_words(false),
            false,
        )
        .await
        .unwrap();
    (dir, dataset)
}

fn minimum_should_match_query(terms: &[String]) -> FullTextSearchQuery {
    let root = BooleanQuery::new(
        terms
            .iter()
            .map(|term| {
                (
                    Occur::Should,
                    FtsQuery::Match(MatchQuery::new(term.clone()).with_column(Some("body".into()))),
                )
            })
            .collect::<Vec<_>>(),
    );
    FullTextSearchQuery::new_query(root.into())
}

/// Mirrors the (required, clauses) points from the PR #13716 benchmark table:
/// enough SHOULD clauses that most documents (independent 0.35 inclusion
/// probability each) fall well short of `minimum`, so most of the map is
/// prunable before the final clause.
fn bench_minimum_should_match(c: &mut Criterion) {
    let runtime = Runtime::new().unwrap();
    let num_docs = env_usize("MSM_BENCH_DOCS", 20_000, 1);
    let sample_size = env_usize("MSM_BENCH_SAMPLE_SIZE", 10, 10);

    let mut group = c.benchmark_group("minimum_should_match");
    group.sample_size(sample_size);
    for &(minimum, clause_count) in &[(3usize, 6usize), (4, 8), (5, 10), (15, 20)] {
        let terms = term_names(clause_count);
        let (_dir, dataset) = runtime.block_on(setup_dataset(num_docs, &terms, 2026));
        let query = minimum_should_match_query(&terms);
        group.bench_function(
            BenchmarkId::new("required", format!("{minimum}_of_{clause_count}")),
            |b| {
                b.iter(|| {
                    runtime.block_on(async {
                        let mut scan = dataset.scan();
                        scan.full_text_search(query.clone())
                            .unwrap()
                            .with_minimum_should_match(Some(minimum));
                        scan.try_into_batch().await.unwrap()
                    })
                });
            },
        );
    }
    group.finish();
}

/// A common first clause every document matches, followed by many rare
/// clauses, with `minimum = 2`: every stored entry already has at least one
/// vote from the common clause, so every remaining clause can never remove
/// anything. This is the shape an unconditional per-clause sweep regresses:
/// `floor_count` (guaranteed at least 1, since there's no MUST clause here)
/// plus any remaining clause count already clears `minimum = 2`, so the
/// sweep must be skipped outright rather than scanning the whole map.
fn bench_minimum_should_match_skewed(c: &mut Criterion) {
    let runtime = Runtime::new().unwrap();
    let num_docs = env_usize("MSM_BENCH_SKEWED_DOCS", 20_000, 1);
    let sample_size = env_usize("MSM_BENCH_SAMPLE_SIZE", 10, 10);
    let minimum = 2;

    let mut group = c.benchmark_group("minimum_should_match_skewed");
    group.sample_size(sample_size);
    for &clause_count in &[100usize, 500] {
        let common_term = "common".to_string();
        let rare_terms = term_names(clause_count - 1);
        let (_dir, dataset) = runtime.block_on(setup_skewed_dataset(
            num_docs,
            &common_term,
            &rare_terms,
            2026,
        ));
        let mut all_terms = vec![common_term];
        all_terms.extend(rare_terms);
        let query = minimum_should_match_query(&all_terms);
        group.bench_function(
            BenchmarkId::new("required", format!("2_of_{clause_count}")),
            |b| {
                b.iter(|| {
                    runtime.block_on(async {
                        let mut scan = dataset.scan();
                        scan.full_text_search(query.clone())
                            .unwrap()
                            .with_minimum_should_match(Some(minimum));
                        scan.try_into_batch().await.unwrap()
                    })
                });
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_minimum_should_match,
    bench_minimum_should_match_skewed
);
criterion_main!(benches);
