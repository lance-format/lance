// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

use arrow_array::StringArray;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use lance_core::cache::LanceCache;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tempfile::TempObjDir;
use lance_io::storage::Storage;
use lance_select::RowAddrTreeMap;
use rstest::rstest;
use tokio::sync::Notify;

use super::*;
use crate::metrics::MetricsCollector;
use crate::metrics::{LocalMetricsCollector, NoOpMetricsCollector};
use crate::progress::noop_progress;
use crate::scalar::budget_test_util::Budgeted;
use crate::scalar::lance_format::LanceIndexStore;
use lance_io::read_budget::{QueryId, ReadMemoryBudget};

fn test_store() -> (TempObjDir, Arc<LanceIndexStore>) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    (tmpdir, store)
}

/// Stream of `(text, row id)` rows split into batches of `batch_rows`.
fn text_stream(rows: &[(Option<&str>, u64)], batch_rows: usize) -> SendableRecordBatchStream {
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batches: Vec<datafusion_common::Result<RecordBatch>> = rows
        .chunks(batch_rows.max(1))
        .map(|chunk| {
            let texts = StringArray::from(chunk.iter().map(|(text, _)| *text).collect::<Vec<_>>());
            let row_ids = UInt64Array::from(chunk.iter().map(|(_, id)| *id).collect::<Vec<_>>());
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(texts) as ArrayRef, Arc::new(row_ids) as ArrayRef],
            )?)
        })
        .collect();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter(batches),
    ))
}

fn rows_from<'a>(texts: &[&'a str]) -> Vec<(Option<&'a str>, u64)> {
    texts
        .iter()
        .enumerate()
        .map(|(i, text)| (Some(*text), i as u64))
        .collect()
}

async fn load(
    store: &Arc<LanceIndexStore>,
    details: &prost_types::Any,
    cache: &LanceCache,
) -> Arc<MinHashLshIndex> {
    MinHashLshIndex::load(store.clone(), details, None, cache)
        .await
        .unwrap()
}

/// Build an index and load it against `cache`; the caller keeps the cache
/// alive because the index only holds a weak reference to it.
async fn build_and_load(
    store: &Arc<LanceIndexStore>,
    builder: MinHashLshIndexBuilder,
    rows: &[(Option<&str>, u64)],
    batch_rows: usize,
    cache: &LanceCache,
) -> Arc<MinHashLshIndex> {
    let params = builder.params().clone();
    builder
        .train(text_stream(rows, batch_rows), store.as_ref())
        .await
        .unwrap();
    load(store, &params.details_any().unwrap(), cache).await
}

fn default_builder() -> MinHashLshIndexBuilder {
    MinHashLshIndexBuilder::try_new(MinHashLshIndexParams::default()).unwrap()
}

async fn search(index: &MinHashLshIndex, text: &str, limit: usize) -> Vec<MinHashHit> {
    index
        .search_text(text, limit, &RowAddrMask::all_rows(), &NoOpMetricsCollector)
        .await
        .unwrap()
}

async fn row_ids(index: &MinHashLshIndex, text: &str, limit: usize) -> Vec<u64> {
    ids(&search(index, text, limit).await)
}

fn ids(hits: &[MinHashHit]) -> Vec<u64> {
    hits.iter().map(|hit| hit.row_id).collect()
}

/// Tiny deterministic generator for synthetic corpora.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Exact Jaccard similarity of the 3-shingle sets of two whitespace
/// tokenized documents, independent of the index code under test.
fn shingle_jaccard(a: &str, b: &str) -> f64 {
    let shingles = |text: &str| -> HashSet<String> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        tokens.windows(3).map(|w| w.join(" ")).collect()
    };
    let (a, b) = (shingles(a), shingles(b));
    a.intersection(&b).count() as f64 / a.union(&b).count() as f64
}

/// Base documents plus one near duplicate of each, with two replaced words.
fn near_duplicate_corpus(num_docs: usize, words_per_doc: usize) -> (Vec<String>, Vec<String>) {
    let mut rng = Lcg(7);
    let mut bases = Vec::with_capacity(num_docs);
    let mut duplicates = Vec::with_capacity(num_docs);
    for _ in 0..num_docs {
        let words: Vec<String> = (0..words_per_doc)
            .map(|_| format!("w{}", rng.below(500)))
            .collect();
        let mut edited = words.clone();
        for _ in 0..2 {
            let position = rng.below(words_per_doc);
            edited[position] = format!("x{}", rng.below(1000));
        }
        bases.push(words.join(" "));
        duplicates.push(edited.join(" "));
    }
    (bases, duplicates)
}

/// Base texts followed by their near duplicates, row id = position.
fn corpus_rows<'a>(bases: &'a [String], duplicates: &'a [String]) -> Vec<(Option<&'a str>, u64)> {
    bases
        .iter()
        .chain(duplicates)
        .enumerate()
        .map(|(i, text)| (Some(text.as_str()), i as u64))
        .collect()
}

#[test]
fn test_signature_estimates_jaccard() {
    let params = MinHashLshIndexParams::default();
    let mut generator = SignatureGenerator::try_new(&params).unwrap();
    let (bases, duplicates) = near_duplicate_corpus(2, 80);
    let mut a = vec![0 as SignatureValue; params.num_hashes as usize];
    let mut b = a.clone();
    assert!(generator.signature(&bases[0], &mut a));
    assert!(generator.signature(&bases[0], &mut b));
    assert_eq!(a, b, "same text must yield the same signature");
    assert!(generator.signature(&duplicates[0], &mut b));
    let exact = shingle_jaccard(&bases[0], &duplicates[0]);
    let estimate = estimate_jaccard(&a, &b) as f64;
    assert!((estimate - exact).abs() < 0.15, "{estimate} vs {exact}");
    assert!(generator.signature(&bases[1], &mut b));
    assert!(estimate_jaccard(&a, &b) < 0.2);

    // The minimum over many shingles is a small number: a signature that
    // stored its raw high bits made unrelated long texts look identical.
    let mut rng = Lcg(5);
    let mut text = |prefix: char| {
        (0..10_000)
            .map(|_| format!("{prefix}{}", rng.next() % 1_000_000))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (long_a, long_b) = (text('a'), text('b'));
    assert!(generator.signature(&long_a, &mut a));
    assert!(generator.signature(&long_b, &mut b));
    let estimate = estimate_jaccard(&a, &b);
    assert!(estimate < 0.05, "disjoint texts estimated at {estimate}");
}

/// The vectors of the format specification
/// (`docs/src/format/index/scalar/minhash_lsh.md`); any change here is a
/// `SIGNATURE_VERSION` bump.
#[test]
fn test_signature_known_answer_vectors() {
    let params =
        MinHashLshIndexParams::from_json(r#"{"num_hashes": 4, "num_bands": 2, "shingle_size": 2}"#)
            .unwrap();
    let mut generator = SignatureGenerator::try_new(&params).unwrap();
    assert_eq!(generator.multipliers[0], 0xbdd7_3226_2feb_6e95);
    assert_eq!(generator.increments[0], 0x28ef_e333_b266_f103);
    assert_eq!(generator.compressors[0], 0x5705_b877_0b3d_7dd5);

    let mut signature = [0u16; 4];
    let mut keys = Vec::new();
    assert!(generator.signature("The quick brown fox", &mut signature));
    assert_eq!(signature, [0xb00f, 0x59d6, 0x511a, 0xcd2c]);
    generator.band_keys(&signature, &mut keys);
    assert_eq!(keys, [0x00f3_0f35_01d4_58ea, 0x01ae_c5df_28d0_4915]);

    // Fewer tokens than the shingle size: one shingle of all tokens.
    assert!(generator.signature("Fox", &mut signature));
    assert_eq!(signature, [0x2970, 0xd6db, 0x65f8, 0xadfc]);
    keys.clear();
    generator.band_keys(&signature, &mut keys);
    assert_eq!(keys, [0x003c_f6e8_0331_2eca, 0x017c_5504_fbc8_3f36]);

    assert!(!generator.signature("", &mut signature));
    assert!(!generator.signature("  \n", &mut signature));
}

#[test]
fn test_params_defaults_and_details_round_trip() {
    let params = MinHashLshIndexParams::default();
    assert!(params.tokenizer.lower_case);
    assert!(!params.tokenizer.stem && !params.tokenizer.remove_stop_words);

    // Partial tokenizer objects layer over the MinHash defaults, not the
    // full text search defaults.
    let params = MinHashLshIndexParams::from_json(
        r#"{"num_hashes": 64, "num_bands": 8, "tokenizer": {"base_tokenizer": "whitespace"}}"#,
    )
    .unwrap();
    assert_eq!(params.num_hashes, 64);
    assert_eq!(params.tokenizer.base_tokenizer, "whitespace");
    assert!(!params.tokenizer.stem);

    let details = params.to_details().unwrap();
    assert_eq!(details.signature_version, SIGNATURE_VERSION);
    assert_eq!(
        MinHashLshIndexParams::from_details(&details).unwrap(),
        params
    );
    assert_eq!(
        MinHashLshIndexParams::from_details_hex(&params.details_hex().unwrap()).unwrap(),
        params
    );
    let stale = pb::MinHashLshIndexDetails {
        signature_version: SIGNATURE_VERSION + 1,
        ..details
    };
    let err = MinHashLshIndexParams::from_details(&stale).unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    let json = MinHashLshIndexPlugin
        .details_as_json(&params.details_any().unwrap())
        .unwrap();
    assert_eq!(json["tokenizer"]["base_tokenizer"], "whitespace");
}

#[rstest]
#[case::not_divisible(r#"{"num_hashes": 100, "num_bands": 16}"#, "multiple of num_bands")]
#[case::too_many_hashes(r#"{"num_hashes": 8192, "num_bands": 16}"#, "num_hashes <= 4096")]
#[case::too_many_bands(r#"{"num_hashes": 512, "num_bands": 512}"#, "num_bands <= 256")]
#[case::zero_shingle(r#"{"shingle_size": 0}"#, "shingle_size > 0")]
#[case::custom_stop_words(
    r#"{"tokenizer": {"custom_stop_words": ["the"]}}"#,
    "custom_stop_words"
)]
#[case::jieba(r#"{"tokenizer": {"base_tokenizer": "jieba"}}"#, "outside Lance")]
#[case::unknown_key(r#"{"num_hash": 128}"#, "unknown field")]
fn test_params_validation(#[case] json: &str, #[case] message: &str) {
    let err = MinHashLshIndexParams::from_json(json).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains(message), "{err}");
}

#[test]
fn test_plugin_rejects_non_string_fields() {
    let plugin = MinHashLshIndexPlugin;
    let Err(err) = plugin.new_training_request("{}", &Field::new("id", DataType::Int64, false))
    else {
        panic!("non-string field must be rejected");
    };
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("string column"), "{err}");
    assert!(
        plugin
            .new_training_request("", &Field::new("text", DataType::LargeUtf8, true))
            .is_ok()
    );
}

#[tokio::test]
async fn test_build_load_search_roundtrip() {
    let (_tmpdir, store) = test_store();
    let texts = [
        "the quick brown fox jumps over the lazy dog near the river bank",
        "an entirely different sentence about databases and columnar storage formats",
        "the quick brown fox jumps over the lazy dog near the river bank today",
        "short",
        "the quick brown fox jumps over the lazy dog near the river bank",
    ];
    let rows: Vec<(Option<&str>, u64)> = texts
        .iter()
        .enumerate()
        .map(|(i, text)| (Some(*text), (i as u64 % 2) << 32 | i as u64))
        .collect();
    let index = build_and_load(&store, default_builder(), &rows, 2, &LanceCache::no_cache()).await;
    assert_eq!(index.num_docs(), 5);

    let hits = search(&index, texts[0], 10).await;
    assert_eq!(
        hits[0],
        MinHashHit {
            row_id: rows[0].1,
            distance: OrderedFloat(0.0)
        }
    );
    assert_eq!(
        hits[1],
        MinHashHit {
            row_id: rows[4].1,
            distance: OrderedFloat(0.0)
        }
    );
    assert_eq!(hits[2].row_id, rows[2].1);
    assert!(
        hits[2].distance.0 > 0.0 && hits[2].distance.0 < 0.4,
        "{hits:?}"
    );
    assert!(
        hits.iter()
            .all(|hit| hit.row_id != rows[1].1 && hit.row_id != rows[3].1),
        "unrelated rows must not be candidates: {hits:?}"
    );
    assert_eq!(search(&index, texts[0], 1).await.len(), 1);
    assert!(search(&index, texts[0], 0).await.is_empty());
    assert!(
        search(&index, "nothing in common with the corpus at all", 10)
            .await
            .is_empty()
    );
    // Documents shorter than the shingle size are indexed as one shingle.
    assert_eq!(row_ids(&index, "short", 10).await, vec![rows[3].1]);

    let err = index
        .search(
            &crate::scalar::SargableQuery::IsNull(),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
}

#[tokio::test]
async fn test_recall_on_near_duplicates() {
    let (_tmpdir, store) = test_store();
    let (bases, duplicates) = near_duplicate_corpus(60, 80);
    let rows = corpus_rows(&bases, &duplicates);
    let index = build_and_load(
        &store,
        default_builder(),
        &rows,
        17,
        &LanceCache::no_cache(),
    )
    .await;
    assert_eq!(index.num_docs(), 120);

    let (mut pairs, mut found) = (0, 0);
    for (i, duplicate) in duplicates.iter().enumerate() {
        if shingle_jaccard(&bases[i], duplicate) < 0.8 {
            continue;
        }
        pairs += 1;
        let hits = row_ids(&index, duplicate, 2).await;
        assert_eq!(hits[0], (bases.len() + i) as u64, "{hits:?}");
        found += hits.contains(&(i as u64)) as usize;
        assert!(
            hits.iter()
                .all(|&hit| hit == i as u64 || hit == (bases.len() + i) as u64),
            "unrelated row surfaced: {hits:?}"
        );
    }
    assert!(pairs >= 50, "{pairs} pairs above 0.8");
    let recall = found as f64 / pairs as f64;
    assert!(recall >= 0.9, "recall {recall} ({found}/{pairs})");
}

#[tokio::test]
async fn test_rows_without_tokens_are_not_indexed() {
    let (_tmpdir, store) = test_store();
    let rows = vec![
        (Some("alpha beta gamma delta"), 10u64),
        (None, 11),
        (Some(""), 12),
        (Some("   \n\t "), 13),
        (Some("alpha beta gamma delta"), 14),
    ];
    let index = build_and_load(&store, default_builder(), &rows, 2, &LanceCache::no_cache()).await;
    assert_eq!(index.num_docs(), 2);
    assert_eq!(
        row_ids(&index, "alpha beta gamma delta", 10).await,
        vec![10, 14]
    );
    assert!(search(&index, "   ", 10).await.is_empty());
    let mut signatures = index.scan_signatures(Arc::new(RowAddrMask::all_rows()));
    let batch = signatures.try_next().await.unwrap().unwrap();
    assert_eq!(
        batch[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        &[10, 14]
    );
    let values = batch[SIGNATURE_COL].as_fixed_size_list();
    assert_eq!(values.value(0).to_data(), values.value(1).to_data());
    assert!(signatures.try_next().await.unwrap().is_none());

    for rows in [vec![], vec![(None, 0), (Some(""), 1)]] {
        let (_tmpdir, store) = test_store();
        let empty =
            build_and_load(&store, default_builder(), &rows, 4, &LanceCache::no_cache()).await;
        assert_eq!(empty.num_docs(), 0);
        assert!(search(&empty, "anything at all here", 5).await.is_empty());
        assert!(
            empty
                .scan_signatures(Arc::new(RowAddrMask::all_rows()))
                .try_next()
                .await
                .unwrap()
                .is_none()
        );
    }
}

#[rstest]
#[case::with_other_texts(5)]
#[case::whole_file(0)]
#[tokio::test]
async fn test_buckets_spanning_pages_and_dense_candidates(#[case] num_others: usize) {
    // Forty identical texts share every bucket: with four rows per page each
    // bucket spans ten pages, and the candidates cover most of the segment,
    // which is refined with a sequential scan. Without other texts every
    // bucket also runs up to the next band or the end of the file.
    let (bases, _) = near_duplicate_corpus(1 + num_others, 40);
    let mut texts = vec![bases[0].as_str(); 40];
    texts.extend(bases[1..].iter().map(String::as_str));
    let (_tmpdir, store) = test_store();
    let index = build_and_load(
        &store,
        default_builder().with_page_rows(4).unwrap(),
        &rows_from(&texts),
        64,
        &LanceCache::no_cache(),
    )
    .await;
    assert!(index.statistics().unwrap()["num_pages"].as_u64().unwrap() > 100);

    let hits = search(&index, &bases[0], 5).await;
    assert!(hits.iter().all(|hit| hit.distance.0 == 0.0), "{hits:?}");
    assert_eq!(ids(&hits), vec![0, 1, 2, 3, 4], "ties are broken by row id");
    assert_eq!(
        row_ids(&index, &bases[0], 100).await,
        (0..40).collect::<Vec<u64>>()
    );
    let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter(0..20u64));
    let hits = index
        .search_text(&bases[0], 100, &mask, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(ids(&hits), (20..40).collect::<Vec<u64>>());
}

#[tokio::test]
async fn test_spilled_multi_page_build_matches_single_run() {
    let (bases, duplicates) = near_duplicate_corpus(20, 40);
    let rows = corpus_rows(&bases, &duplicates);
    let (_single_dir, single_store) = test_store();
    let single = build_and_load(
        &single_store,
        default_builder(),
        &rows,
        64,
        &LanceCache::no_cache(),
    )
    .await;
    assert_eq!(single.statistics().unwrap()["num_pages"], 1);

    let (_split_dir, split_store) = test_store();
    let split = build_and_load(
        &split_store,
        default_builder()
            .with_page_rows(7)
            .unwrap()
            .with_sort_run_records(50)
            .unwrap(),
        &rows,
        3,
        &LanceCache::no_cache(),
    )
    .await;
    assert!(split.statistics().unwrap()["num_pages"].as_u64().unwrap() > 10);
    let files = split_store.list_files_with_sizes().await.unwrap();
    assert_eq!(files.len(), 2, "spill files must be deleted: {files:?}");
    for (text, _) in rows.iter().step_by(5) {
        let text = text.unwrap();
        assert_eq!(
            search(&single, text, 5).await,
            search(&split, text, 5).await
        );
    }
}

#[tokio::test]
async fn test_spill_limit_fails_before_writing() {
    let (_tmpdir, store) = test_store();
    let texts: Vec<String> = (0..2_000)
        .map(|i| format!("doc {i} words {}", i % 7))
        .collect();
    let rows = rows_from(&texts.iter().map(String::as_str).collect::<Vec<_>>());
    let err = default_builder()
        .with_sort_run_records(50)
        .unwrap()
        .with_spill_limit_bytes(100)
        .train(text_stream(&rows, 64), store.as_ref())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::IO { .. }), "{err}");
    assert!(
        err.to_string().contains("LANCE_MAX_TEMP_DIRECTORY_SIZE"),
        "{err}"
    );
}

#[derive(Clone, Debug)]
struct PausedSignatureStore {
    inner: Arc<LanceIndexStore>,
    finishing: Arc<Notify>,
    release: Arc<Notify>,
}

impl DeepSizeOf for PausedSignatureStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for PausedSignatureStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        self.inner.with_io_priority(io_priority)
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        self.inner.with_io_buffer_size(bytes)
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        let inner = self.inner.new_index_file(name, schema).await?;
        assert_eq!(name, SIGNATURES_FILENAME);
        Ok(Box::new(PausedSignatureWriter {
            inner,
            finishing: self.finishing.clone(),
            release: self.release.clone(),
        }))
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        self.inner.open_index_file(name).await
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

struct PausedSignatureWriter {
    inner: Box<dyn IndexWriter>,
    finishing: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl IndexWriter for PausedSignatureWriter {
    async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64> {
        self.inner.write_record_batch(batch).await
    }

    async fn finish(&mut self) -> Result<IndexFile> {
        self.inner.finish().await
    }

    async fn finish_with_metadata(
        &mut self,
        metadata: HashMap<String, String>,
    ) -> Result<IndexFile> {
        self.finishing.notify_one();
        self.release.notified().await;
        self.inner.finish_with_metadata(metadata).await
    }
}

#[tokio::test]
async fn test_failed_build_waits_for_signatures_after_spill_error() {
    let (_tmpdir, inner) = test_store();
    let store = PausedSignatureStore {
        inner,
        finishing: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
    };
    // One spill fails when finish collects it, after the writer has started closing.
    let builder = default_builder()
        .with_sort_run_records(1)
        .unwrap()
        .with_spill_limit_bytes(0);
    let input = text_stream(&[(Some("alpha beta gamma delta"), 0)], 1);
    let mut build = Box::pin(builder.train(input, &store));
    tokio::time::timeout(Duration::from_millis(500), async {
        tokio::select! {
            result = &mut build => panic!("build returned before signature publication: {result:?}"),
            _ = store.finishing.notified() => {}
        }
    })
    .await
    .expect("signature publication should start");
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut build)
            .await
            .is_err(),
        "a spill error must wait for signature publication"
    );
    store.release.notify_one();
    let error = tokio::time::timeout(Duration::from_millis(500), build)
        .await
        .expect("build should finish after signature publication")
        .unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(
        error.to_string().contains("LANCE_MAX_TEMP_DIRECTORY_SIZE"),
        "{error}"
    );
    let files = store.list_files_with_sizes().await.unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path, SIGNATURES_FILENAME);
}

#[tokio::test]
async fn test_cache_prewarm_and_mask() {
    let (_tmpdir, store) = test_store();
    let (bases, duplicates) = near_duplicate_corpus(10, 120);
    let rows = corpus_rows(&bases, &duplicates);
    let cache = LanceCache::with_capacity(64 * 1024 * 1024);
    let index = build_and_load(
        &store,
        default_builder().with_page_rows(16).unwrap(),
        &rows,
        8,
        &cache,
    )
    .await;
    let all_rows = RowAddrMask::all_rows();

    // A cold search reads band pages; a repeated one finds them cached.
    let cold = LocalMetricsCollector::default();
    let hits = index
        .search_text(&duplicates[5], 2, &all_rows, &cold)
        .await
        .unwrap();
    assert_eq!(ids(&hits), vec![15, 5]);
    assert!(cold.index_cache_misses() > 0);
    let warm = LocalMetricsCollector::default();
    assert_eq!(
        index
            .search_text(&duplicates[5], 2, &all_rows, &warm)
            .await
            .unwrap(),
        hits
    );
    assert_eq!(warm.index_cache_misses(), 0);
    assert!(warm.index_cache_hits() > 0);

    // After a prewarm the signatures are resident too and a search reads
    // nothing.
    index.prewarm().await.unwrap();
    let resident = LocalMetricsCollector::default();
    assert_eq!(
        index
            .search_text(&duplicates[5], 2, &all_rows, &resident)
            .await
            .unwrap(),
        hits
    );
    assert_eq!(resident.parts_loaded.load(Relaxed), 0);
    assert_eq!(resident.index_cache_misses(), 0);

    let masked = |mask: RowAddrMask| {
        let (index, text) = (&index, &duplicates[5]);
        async move {
            let hits = index
                .search_text(text, 2, &mask, &NoOpMetricsCollector)
                .await
                .unwrap();
            ids(&hits)
        }
    };
    let blocked = masked(RowAddrMask::from_block(RowAddrTreeMap::from_iter([15u64]))).await;
    assert!(!blocked.contains(&15) && blocked[0] == 5, "{blocked:?}");
    let allowed = masked(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([5u64]))).await;
    assert_eq!(allowed, vec![5]);
    assert!(masked(RowAddrMask::allow_nothing()).await.is_empty());
}

#[tokio::test]
async fn test_load_rejects_mismatched_details_or_schema() {
    let (_tmpdir, store) = test_store();
    let rows = rows_from(&["some text to index for this test"]);
    let builder = default_builder();
    let params = builder.params().clone();
    builder
        .train(text_stream(&rows, 1), store.as_ref())
        .await
        .unwrap();
    let other = MinHashLshIndexParams::from_json(r#"{"shingle_size": 4}"#).unwrap();
    let err = MinHashLshIndex::load(
        store.clone(),
        &other.details_any().unwrap(),
        None,
        &LanceCache::no_cache(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
    assert!(
        err.to_string().contains("do not match index details"),
        "{err}"
    );

    // Replace the signature file with one whose signature is wider.
    let other_schema = signatures_schema(params.num_hashes as i32 + 1, true);
    let mut writer = store
        .new_index_file(SIGNATURES_FILENAME, other_schema.clone())
        .await
        .unwrap();
    writer
        .write_record_batch(RecordBatch::new_empty(other_schema))
        .await
        .unwrap();
    writer.finish().await.unwrap();
    let err = MinHashLshIndex::load(
        store.clone(),
        &params.details_any().unwrap(),
        None,
        &LanceCache::no_cache(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
    assert!(err.to_string().contains("expected schema"), "{err}");
}

#[tokio::test]
async fn test_update_keeps_filtered_rows_and_adds_new_rows() {
    let (_tmpdir, store) = test_store();
    let (bases, duplicates) = near_duplicate_corpus(6, 120);
    let rows = corpus_rows(&bases, &[]);
    let index = build_and_load(&store, default_builder(), &rows, 4, &LanceCache::no_cache()).await;

    // Drop base rows 0 and 1, append the near duplicates as rows 100..106
    let filter = OldIndexDataFilter::RowIds(RowAddrTreeMap::from_iter(2..6u64));
    let new_rows: Vec<(Option<&str>, u64)> = duplicates
        .iter()
        .enumerate()
        .map(|(i, text)| (Some(text.as_str()), 100 + i as u64))
        .collect();
    let (_dest_dir, dest_store) = test_store();
    let created = index
        .update(text_stream(&new_rows, 3), dest_store.as_ref(), Some(filter))
        .await
        .unwrap();
    let updated = load(&dest_store, &created.index_details, &LanceCache::no_cache()).await;
    assert_eq!(updated.num_docs(), 4 + 6);
    let hits = row_ids(&updated, &bases[0], 3).await;
    assert_eq!(hits[0], 100);
    assert!(!hits.contains(&0) && !hits.contains(&1), "{hits:?}");
    assert_eq!(row_ids(&updated, &duplicates[3], 2).await, vec![103, 3]);
}

#[tokio::test]
async fn test_remap_rewrites_and_drops_row_ids() {
    let (_tmpdir, store) = test_store();
    let (bases, _) = near_duplicate_corpus(4, 40);
    let rows = corpus_rows(&bases, &[]);
    let index = build_and_load(&store, default_builder(), &rows, 4, &LanceCache::no_cache()).await;

    // Row 1 is deleted, row 2 is absent from the mapping and keeps its id
    let mapping = RowAddrRemap::direct(HashMap::from([
        (0u64, Some(7u64)),
        (1u64, None),
        (3u64, Some(9u64)),
    ]));
    let (_dest_dir, dest_store) = test_store();
    let created = index.remap(&mapping, dest_store.as_ref()).await.unwrap();
    assert!(
        MinHashLshIndexPlugin
            .can_remap(&created.index_details)
            .unwrap()
    );
    let remapped = load(&dest_store, &created.index_details, &LanceCache::no_cache()).await;
    assert_eq!(remapped.num_docs(), 3);
    assert_eq!(row_ids(&remapped, &bases[0], 1).await, vec![7]);
    assert!(search(&remapped, &bases[1], 5).await.is_empty());
    assert_eq!(row_ids(&remapped, &bases[2], 1).await, vec![2]);
    assert_eq!(row_ids(&remapped, &bases[3], 1).await, vec![9]);
}

/// Row id remapper of a segment opened after a deferred compaction.
#[derive(Debug)]
struct TestRemapper(HashMap<u64, Option<u64>>);

impl RowIdRemapper for TestRemapper {
    fn remap_row_id(&self, row_id: u64) -> Option<u64> {
        self.0.get(&row_id).copied().unwrap_or(Some(row_id))
    }

    fn remap_row_addrs_tree_map(&self, _row_addrs: &RowAddrTreeMap) -> RowAddrTreeMap {
        unreachable!()
    }

    fn remap_row_ids_roaring_tree_map(
        &self,
        _row_ids: &roaring::RoaringTreemap,
    ) -> roaring::RoaringTreemap {
        unreachable!()
    }

    fn remap_row_ids_record_batch(
        &self,
        _batch: RecordBatch,
        _row_id_idx: usize,
    ) -> Result<RecordBatch> {
        unreachable!()
    }
}

#[tokio::test]
async fn test_rebuilds_remap_rows_of_a_deferred_compaction() {
    // The segment stores fragment 0 addresses; a deferred compaction moved
    // its rows to fragment 1 and deleted row 2. Filters are expressed in
    // the compacted address space, so a rebuild applying them to the
    // stored addresses dropped every old row.
    let (_tmpdir, store) = test_store();
    let (bases, duplicates) = near_duplicate_corpus(4, 40);
    let rows = corpus_rows(&bases, &[]);
    build_and_load(&store, default_builder(), &rows, 4, &LanceCache::no_cache()).await;
    let compacted = |row: u64| (1u64 << 32) | row;
    let remapper = TestRemapper(HashMap::from([
        (0u64, Some(compacted(0))),
        (1u64, Some(compacted(1))),
        (2u64, None),
        (3u64, Some(compacted(3))),
    ]));
    let index = MinHashLshIndex::load(
        store.clone(),
        &MinHashLshIndexParams::default().details_any().unwrap(),
        Some(Arc::new(remapper)),
        &LanceCache::no_cache(),
    )
    .await
    .unwrap();
    assert_eq!(row_ids(&index, &bases[0], 1).await, vec![compacted(0)]);

    // Filtering is in the current ID domain, after deferred remapping.
    let live = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
        compacted(0),
        compacted(2),
        compacted(3),
    ]));
    let mut signatures = index.scan_signatures(Arc::new(live));
    let batch = signatures.try_next().await.unwrap().unwrap();
    assert_eq!(
        batch[ROW_ADDR].as_primitive::<UInt64Type>().values(),
        &[compacted(0), compacted(3)]
    );
    assert!(signatures.try_next().await.unwrap().is_none());

    // Keep the compacted fragment, add a duplicate of row 3
    let filter = OldIndexDataFilter::Fragments {
        to_keep: RoaringBitmap::from_iter([1u32]),
        to_remove: RoaringBitmap::from_iter([0u32]),
    };
    let new_rows = [(Some(duplicates[3].as_str()), 2u64 << 32)];
    let (_dir, dest_store) = test_store();
    let created = index
        .update(text_stream(&new_rows, 1), dest_store.as_ref(), Some(filter))
        .await
        .unwrap();
    let updated = load(&dest_store, &created.index_details, &LanceCache::no_cache()).await;
    assert_eq!(updated.num_docs(), 3 + 1);
    assert_eq!(row_ids(&updated, &bases[0], 1).await, vec![compacted(0)]);
    assert!(search(&updated, &bases[2], 5).await.is_empty());
    assert_eq!(
        row_ids(&updated, &duplicates[3], 2).await,
        vec![2u64 << 32, compacted(3)]
    );
}

#[tokio::test]
async fn test_merge_segments() {
    let (bases, duplicates) = near_duplicate_corpus(8, 120);
    let (_dir_a, store_a) = test_store();
    let rows_a = corpus_rows(&bases, &[]);
    let segment_a = build_and_load(
        &store_a,
        default_builder(),
        &rows_a,
        3,
        &LanceCache::no_cache(),
    )
    .await;
    let (_dir_b, store_b) = test_store();
    let rows_b: Vec<(Option<&str>, u64)> = duplicates
        .iter()
        .enumerate()
        .map(|(i, text)| (Some(text.as_str()), (1u64 << 32) | i as u64))
        .collect();
    let segment_b = build_and_load(
        &store_b,
        default_builder(),
        &rows_b,
        3,
        &LanceCache::no_cache(),
    )
    .await;

    // Segment b keeps only its first four rows
    let filter_b = OldIndexDataFilter::RowIds(RowAddrTreeMap::from_iter(
        (0..4u64).map(|i| (1u64 << 32) | i),
    ));
    let (_dir_merged, merged_store) = test_store();
    let created = MinHashLshIndex::merge_segments(
        &[(&segment_a, None), (&segment_b, Some(&filter_b))],
        None,
        merged_store.as_ref(),
        noop_progress(),
    )
    .await
    .unwrap();
    let merged = load(
        &merged_store,
        &created.index_details,
        &LanceCache::no_cache(),
    )
    .await;
    assert_eq!(merged.num_docs(), 8 + 4);
    for (i, duplicate) in duplicates.iter().enumerate() {
        let hits = row_ids(&merged, duplicate, 2).await;
        if i < 4 {
            assert_eq!(hits, vec![(1u64 << 32) | i as u64, i as u64]);
        } else {
            assert_eq!(hits[0], i as u64, "{hits:?}");
            assert!(hits.iter().all(|hit| hit >> 32 == 0), "{hits:?}");
        }
    }

    // Segments built with different parameters cannot be merged
    let (_dir_c, store_c) = test_store();
    let other = MinHashLshIndexBuilder::try_new(
        MinHashLshIndexParams::from_json(r#"{"shingle_size": 4}"#).unwrap(),
    )
    .unwrap();
    let segment_c = build_and_load(&store_c, other, &rows_a, 3, &LanceCache::no_cache()).await;
    let Err(err) = MinHashLshIndex::merge_segments(
        &[(&segment_a, None), (&segment_c, None)],
        None,
        merged_store.as_ref(),
        noop_progress(),
    )
    .await
    else {
        panic!("segments with different parameters must not merge");
    };
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("different parameters"), "{err}");
}

/// Load the index in `store` holding `candidate_batch` candidates per level
/// and `window_pages` pages of the walked buckets, so that a small corpus
/// exercises the paused, continued and dense walks of the buckets.
async fn load_bounded(
    store: &Arc<LanceIndexStore>,
    details: &prost_types::Any,
    cache: &LanceCache,
    candidate_batch: usize,
    window_pages: usize,
) -> Arc<MinHashLshIndex> {
    let mut index = load(store, details, cache).await;
    let bounds = Arc::get_mut(&mut index).unwrap();
    bounds.candidate_batch = candidate_batch;
    bounds.window_pages = window_pages;
    index
}

#[tokio::test]
async fn test_large_cluster_is_walked_in_bounded_windows() {
    // 300 identical texts, four rows per page: every bucket spans 75 pages.
    // Holding 32 candidates per level and 128 pages over the 16 buckets
    // (eight per window), a search stops after the first windows instead
    // of walking every page,
    // a second search finds those pages cached, and any limit or mask gives
    // the same result as holding every candidate at once.
    let (bases, _) = near_duplicate_corpus(6, 40);
    let mut texts = vec![bases[0].as_str(); 300];
    texts.extend(bases[1..].iter().map(String::as_str));
    let (_tmpdir, store) = test_store();
    let builder = default_builder().with_page_rows(4).unwrap();
    let details = builder.params().details_any().unwrap();
    builder
        .train(text_stream(&rows_from(&texts), 64), store.as_ref())
        .await
        .unwrap();
    let cache = LanceCache::with_capacity(64 << 20);
    let bounded = load_bounded(&store, &details, &cache, 32, 128).await;
    let unbounded = load(&store, &details, &LanceCache::no_cache()).await;

    let parts = |metrics: &LocalMetricsCollector| metrics.parts_loaded.load(Relaxed);
    let cold = LocalMetricsCollector::default();
    let hits = bounded
        .search_text(&bases[0], 10, &RowAddrMask::all_rows(), &cold)
        .await
        .unwrap();
    assert_eq!(ids(&hits), (0..10).collect::<Vec<u64>>());
    // 32 boundary pages, two windows of eight pages per bucket and one
    // signature read at most; the whole walk would be 75 pages per bucket
    assert!(parts(&cold) <= 32 + 16 * 16 + 1, "{} parts", parts(&cold));
    let warm = LocalMetricsCollector::default();
    search_with(&bounded, &bases[0], 10, &RowAddrMask::all_rows(), &warm).await;
    assert_eq!(parts(&warm), 1, "only the signatures are read again");

    for limit in [10, 32, 33, 300, 400] {
        assert_eq!(
            search(&bounded, &bases[0], limit).await,
            search(&unbounded, &bases[0], limit).await,
            "limit {limit}"
        );
    }
    // Only the tail of the cluster is allowed: the walk continues batch by
    // batch until the results fill
    let tail = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(290..300u64));
    let hits = search_with(&bounded, &bases[0], 10, &tail, &NoOpMetricsCollector).await;
    assert_eq!(ids(&hits), (290..300).collect::<Vec<u64>>());
}

async fn search_with(
    index: &MinHashLshIndex,
    text: &str,
    limit: usize,
    mask: &RowAddrMask,
    metrics: &dyn MetricsCollector,
) -> Vec<MinHashHit> {
    index.search_text(text, limit, mask, metrics).await.unwrap()
}

#[rstest]
#[case::dense(0)]
#[case::sparse(3000)]
#[tokio::test]
async fn test_overflowing_lower_level_is_continued(#[case] num_fillers: usize) {
    // 200 copies of a text (rows 0..200) and 200 copies of a near duplicate
    // (rows 200..400) sharing some but not all bands with it. Searching the
    // near duplicate for 250 rows takes its copies, then the 50 lowest rows
    // of the text, whose level holds only 32 candidates and is walked again
    // from where it overflowed: against a sequential scan of the signatures
    // when the level is most of the segment, by scattered reads when filler
    // texts dilute it below a tenth.
    let (bases, _) = near_duplicate_corpus(1 + num_fillers, 60);
    let mut words: Vec<&str> = bases[0].split(' ').collect();
    words[59] = "zzz";
    let near = words.join(" ");
    let mut texts = vec![bases[0].as_str(); 200];
    texts.extend(std::iter::repeat_n(near.as_str(), 200));
    texts.extend(bases[1..].iter().map(String::as_str));
    let (_tmpdir, store) = test_store();
    let builder = default_builder().with_page_rows(8).unwrap();
    let details = builder.params().details_any().unwrap();
    builder
        .train(text_stream(&rows_from(&texts), 64), store.as_ref())
        .await
        .unwrap();
    let bounded = load_bounded(&store, &details, &LanceCache::no_cache(), 32, 128).await;
    let unbounded = load(&store, &details, &LanceCache::no_cache()).await;

    let hits = ids(&search(&bounded, &near, 250).await);
    assert_eq!(hits[..200], (200..400).collect::<Vec<u64>>()[..]);
    assert_eq!(hits[200..], (0..50).collect::<Vec<u64>>()[..]);
    for limit in [10, 201, 250, 500] {
        assert_eq!(
            search(&bounded, &near, limit).await,
            search(&unbounded, &near, limit).await,
            "limit {limit}"
        );
    }

    // The dense scan runs under a read budget too, and releases what it held.
    let budget = Arc::new(ReadMemoryBudget::new(64 << 20));
    let budgeted = Budgeted(budget.reader(QueryId::unique()));
    let found = bounded
        .search_text(&near, 250, &RowAddrMask::all_rows(), &budgeted)
        .await
        .unwrap();
    assert_eq!(ids(&found), hits);
    assert!(budget.stats().peak_reserved_bytes > 0);
    assert_eq!(budget.reserved_bytes(), 0);
}

/// Each read of a dense signature scan reserves before it starts, and its
/// batch carries the reservation until the consumer drops it, so read-ahead
/// stays charged.
#[tokio::test]
async fn test_dense_scan_reserves_each_read() {
    let (bases, _) = near_duplicate_corpus(200, 40);
    let texts: Vec<&str> = bases.iter().map(String::as_str).collect();
    let (_tmpdir, store) = test_store();
    default_builder()
        .train(text_stream(&rows_from(&texts), 64), store.as_ref())
        .await
        .unwrap();
    let reader = store.open_index_file(SIGNATURES_FILENAME).await.unwrap();
    let budget = Arc::new(ReadMemoryBudget::new(64 << 20));
    let stream = super::index::scan_rows(
        reader,
        0,
        texts.len(),
        16,
        Some(budget.reader(QueryId::unique())),
    );
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    assert_eq!(batches.len(), texts.len().div_ceil(16));
    for (_, reservation) in &batches {
        assert!(reservation.as_ref().is_some_and(|held| held.bytes() > 0));
    }
    assert!(budget.reserved_bytes() > 0);
    drop(batches);
    assert_eq!(budget.reserved_bytes(), 0);
}

/// Band pages fetched for a search keep their read charges while the
/// search uses them, unless the cache keeps them in RAM.
#[tokio::test]
async fn test_loaded_band_pages_keep_their_charges_while_held() {
    use crate::scalar::budget_test_util::{
        assert_charge_while_held, budgeted, ram_and_below_ram_caches,
    };
    let (_tmpdir, store) = test_store();
    let builder = default_builder();
    let details = builder.params().details_any().unwrap();
    let (bases, _) = near_duplicate_corpus(30, 40);
    let texts: Vec<&str> = bases.iter().map(String::as_str).collect();
    builder
        .train(text_stream(&rows_from(&texts), 64), store.as_ref())
        .await
        .unwrap();
    for (cache, kept_in_ram) in ram_and_below_ram_caches() {
        let index = load(&store, &details, &cache).await;
        let (budget, metrics) = budgeted();
        let (pages, charges) = index.load_pages(&[0], &metrics).await.unwrap();
        assert_eq!(pages.len(), 1);
        assert_charge_while_held(&budget, kept_in_ram);
        drop((pages, charges));
        assert_eq!(budget.reserved_bytes(), 0);
    }
}

#[tokio::test]
async fn test_oversized_merge_groups_stream_and_match_gather() {
    // 3000 identical texts put 3000 records into one partition of every
    // band; with 2000 records per merge group those partitions exceed the
    // budget and are merged by streaming in chunks of a few records, and the
    // maps of the 49 runs share 256 KB, so they are coarsened to 512
    // partitions. Either way the bands file must be the in-memory sort's.
    let (bases, _) = near_duplicate_corpus(30, 40);
    let mut texts = vec![bases[0].as_str(); 3000];
    texts.extend(bases[1..].iter().map(String::as_str));
    let rows = rows_from(&texts);
    async fn bands(
        builder: MinHashLshIndexBuilder,
        rows: &[(Option<&str>, u64)],
    ) -> Vec<(u64, u32)> {
        let (_tmpdir, store) = test_store();
        builder
            .train(text_stream(rows, 64), store.as_ref())
            .await
            .unwrap();
        let files = store.list_files_with_sizes().await.unwrap();
        assert_eq!(files.len(), 2, "spill files must be deleted: {files:?}");
        let reader = store.open_index_file(BANDS_FILENAME).await.unwrap();
        let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
        let keys = batch[BAND_KEY_COL].as_primitive::<UInt64Type>().values();
        let doc_ids = batch[DOC_ID_COL].as_primitive::<UInt32Type>().values();
        keys.iter().copied().zip(doc_ids.iter().copied()).collect()
    }
    let sorted_in_memory = bands(default_builder(), &rows).await;
    let streamed = default_builder()
        .with_sort_run_records(1000)
        .unwrap()
        .with_merge_group_records(2000)
        .unwrap();
    assert_eq!(bands(streamed, &rows).await, sorted_in_memory);
}

#[tokio::test]
async fn test_scan_summary_empty_signatures_and_document_mismatch() {
    let (_tmpdir, store) = test_store();
    let builder = default_builder();
    let params = builder.params().clone();
    builder
        .train(text_stream(&[], 1), store.as_ref())
        .await
        .unwrap();
    let details = params.details_any().unwrap();
    let scan = read_minhash_scan_summary(store.as_ref(), &details)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(scan.num_signatures, 0);
    assert_eq!(scan.num_hashes, u64::from(params.num_hashes));

    let mut metadata = store
        .open_index_file(BANDS_FILENAME)
        .await
        .unwrap()
        .schema()
        .metadata
        .clone();
    metadata.insert(NUM_DOCS_META_KEY.into(), "1".into());
    let mut writer = store
        .new_index_file(BANDS_FILENAME, BANDS_SCHEMA.clone())
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();
    let error = read_minhash_scan_summary(store.as_ref(), &details)
        .await
        .err()
        .unwrap();
    assert!(matches!(error, Error::CorruptFile { .. }));
    assert!(error.to_string().contains("records 1 documents"));
}

#[derive(Debug)]
struct TestBatchRemapper {
    map: HashMap<u64, Option<u64>>,
    fail_with: Option<String>,
    wrong_len: bool,
    calls: std::sync::atomic::AtomicUsize,
    max_chunk: std::sync::atomic::AtomicUsize,
}

impl TestBatchRemapper {
    fn new(map: HashMap<u64, Option<u64>>) -> Self {
        Self {
            map,
            fail_with: None,
            wrong_len: false,
            calls: std::sync::atomic::AtomicUsize::new(0),
            max_chunk: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl crate::scalar::BatchRowIdRemapper for TestBatchRemapper {
    async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        self.calls.fetch_add(1, Relaxed);
        self.max_chunk.fetch_max(row_ids.len(), Relaxed);
        if let Some(msg) = &self.fail_with {
            return Err(Error::execution(msg.clone()));
        }
        if self.wrong_len {
            return Ok(Vec::new());
        }
        Ok(row_ids
            .iter()
            .map(|id| self.map.get(id).copied().unwrap_or(Some(*id)))
            .collect())
    }
}

#[rstest]
#[case::dense(0)]
#[case::sparse(3000)]
#[tokio::test]
async fn test_minhash_batch_remapper_sparse_dense_resident_and_maintenance(
    #[case] num_fillers: usize,
) {
    use crate::scalar::LEGACY_TRAFFIC_ONLY;
    use crate::scalar::registry::ScalarIndexPlugin;

    assert!(MinHashLshIndexPlugin.supports_batch_row_id_remapping());

    let (bases, _) = near_duplicate_corpus(1 + num_fillers, 60);
    let mut words: Vec<&str> = bases[0].split(' ').collect();
    words[59] = "zzz";
    let near = words.join(" ");
    let mut texts = vec![bases[0].as_str(); 200];
    texts.extend(std::iter::repeat_n(near.as_str(), 200));
    texts.extend(bases[1..].iter().map(String::as_str));

    let (_tmpdir, store) = test_store();
    let builder = default_builder().with_page_rows(8).unwrap();
    let details = builder.params().details_any().unwrap();
    builder
        .train(text_stream(&rows_from(&texts), 64), store.as_ref())
        .await
        .unwrap();

    // Map every row i -> fragment 10 + i (deleting every 5th row).
    let compacted = |i: u64| (10u64 << 32) | i;
    let map: HashMap<u64, Option<u64>> = (0..texts.len() as u64)
        .map(|i| (i, (i % 5 != 0).then(|| compacted(i))))
        .collect();
    let remapper = Arc::new(TestBatchRemapper::new(map.clone()));

    let loaded = MinHashLshIndexPlugin
        .load_index_with_remapping(
            store.clone(),
            &details,
            MINHASH_LSH_INDEX_VERSION,
            Some(remapper.clone()),
            &LanceCache::no_cache(),
        )
        .await
        .unwrap();
    let loaded_mh = loaded.as_any().downcast_ref::<MinHashLshIndex>().unwrap();
    let mut mh = Arc::try_unwrap(
        MinHashLshIndex::load_with_declared_version(
            store.clone(),
            &details,
            MINHASH_LSH_INDEX_VERSION,
            Some(MinHashRemapper::Batch(remapper.clone())),
            &LanceCache::no_cache(),
        )
        .await
        .unwrap(),
    )
    .ok()
    .unwrap();
    mh.candidate_batch = 32;
    mh.window_pages = 128;

    let legacy_index = MinHashLshIndex::load(
        store.clone(),
        &details,
        Some(Arc::new(TestRemapper(map.clone()))),
        &LanceCache::no_cache(),
    )
    .await
    .unwrap();

    assert_eq!(
        search(loaded_mh, &near, 10).await,
        search(&legacy_index, &near, 10).await
    );

    // Exercises both `scorer.done(floor)` (limit=10, 201, 250) and `next_in_level -> None`
    // (limit=500) across dense and sparse walks.
    for limit in [10, 201, 250, 500] {
        let got = search(&mh, &near, limit).await;
        let expected = search(&legacy_index, &near, limit).await;
        assert_eq!(got, expected, "num_fillers={num_fillers}, limit={limit}");
        assert!(
            got.iter()
                .all(|h| h.row_id >> 32 == 10 && (h.row_id & 0xffff_ffff) % 5 != 0)
        );
    }
    assert!(remapper.calls.load(Relaxed) > 0);
    assert!(remapper.max_chunk.load(Relaxed) <= MINHASH_BATCH_REMAP_CHUNK_SIZE);

    // Resident signatures path (`prewarm` -> `score_batch` resident).
    let cache = LanceCache::with_capacity(64 << 20);
    let res_loaded = MinHashLshIndexPlugin
        .load_index_with_remapping(
            store.clone(),
            &details,
            MINHASH_LSH_INDEX_VERSION,
            Some(remapper.clone()),
            &cache,
        )
        .await
        .unwrap();
    res_loaded.prewarm().await.unwrap();
    let res_mh = res_loaded
        .as_any()
        .downcast_ref::<MinHashLshIndex>()
        .unwrap();
    assert_eq!(
        search(res_mh, &near, 250).await,
        search(&legacy_index, &near, 250).await
    );

    if num_fillers == 0 {
        // `scan_signatures` with batch remapper filters in the remapped domain.
        let allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            compacted(1),
            compacted(5), // deleted by remapper
            compacted(6),
        ]));
        let mut sig_stream = res_mh.scan_signatures(Arc::new(allowed));
        let mut got_addrs = Vec::new();
        while let Some(batch) = sig_stream.try_next().await.unwrap() {
            got_addrs.extend(
                batch[ROW_ADDR]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(got_addrs, vec![compacted(1), compacted(6)]);

        // `merge_segments` and `remap_with` on a batch-remapped index.
        let (_dir_m, merged_store) = test_store();
        let created = MinHashLshIndex::merge_segments(
            &[(res_mh, None)],
            None,
            merged_store.as_ref(),
            noop_progress(),
        )
        .await
        .unwrap();
        let merged = load(
            &merged_store,
            &created.index_details,
            &LanceCache::no_cache(),
        )
        .await;
        assert_eq!(merged.num_docs(), texts.len() - texts.len() / 5);
        assert_eq!(
            search(&merged, &near, 250).await,
            search(&legacy_index, &near, 250).await
        );

        let (_dir_r, remapped_store) = test_store();
        let second_map: HashMap<u64, Option<u64>> = (0..texts.len() as u64)
            .filter(|i| i % 5 != 0)
            .map(|i| (compacted(i), Some((20u64 << 32) | i)))
            .collect();
        let second_remap = lance_core::utils::row_addr_remap::RowAddrRemap::Direct(second_map);
        let created_r = res_mh
            .remap(&second_remap, remapped_store.as_ref())
            .await
            .unwrap();
        let remapped = load(
            &remapped_store,
            &created_r.index_details,
            &LanceCache::no_cache(),
        )
        .await;
        let hits = search(&remapped, &near, 10).await;
        assert!(hits.iter().all(|h| h.row_id >> 32 == 20));

        // `rebind_with_remapping` returns None (MinHash opens file readers asynchronously on
        // cache miss / remapping change); `load_index_with_remapping(..., None, ...)` binds
        // identity while reusing the cache.
        assert!(
            MinHashLshIndexPlugin
                .rebind_with_remapping(res_loaded.as_ref(), store.clone(), None)
                .unwrap()
                .is_none()
        );
        let rebound = MinHashLshIndexPlugin
            .load_index_with_remapping(
                store.clone(),
                &details,
                MINHASH_LSH_INDEX_VERSION,
                None,
                &cache,
            )
            .await
            .unwrap();
        let rebound_mh = rebound.as_any().downcast_ref::<MinHashLshIndex>().unwrap();
        assert_eq!(
            ids(&search(rebound_mh, &near, 5).await),
            vec![200, 201, 202, 203, 204]
        );

        LEGACY_TRAFFIC_ONLY
            .scope((), async {
                assert!(
                    MinHashLshIndexPlugin
                        .load_index_with_remapping(
                            store.clone(),
                            &details,
                            MINHASH_LSH_INDEX_VERSION,
                            Some(remapper.clone()),
                            &LanceCache::no_cache(),
                        )
                        .await
                        .is_err()
                );
            })
            .await;

        // Error propagation: remapper error and mismatched output length fail closed.
        let mut failing = TestBatchRemapper::new(HashMap::new());
        failing.fail_with = Some("injected minhash remap error".into());
        let fail_loaded = MinHashLshIndexPlugin
            .load_index_with_remapping(
                store.clone(),
                &details,
                MINHASH_LSH_INDEX_VERSION,
                Some(Arc::new(failing)),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let fail_mh = fail_loaded
            .as_any()
            .downcast_ref::<MinHashLshIndex>()
            .unwrap();
        let err = fail_mh
            .search_text(&near, 10, &RowAddrMask::all_rows(), &NoOpMetricsCollector)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("injected minhash remap error"),
            "{err}"
        );

        let mut bad_len = TestBatchRemapper::new(HashMap::new());
        bad_len.wrong_len = true;
        let bad_len_loaded = MinHashLshIndexPlugin
            .load_index_with_remapping(
                store,
                &details,
                MINHASH_LSH_INDEX_VERSION,
                Some(Arc::new(bad_len)),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let bad_len_mh = bad_len_loaded
            .as_any()
            .downcast_ref::<MinHashLshIndex>()
            .unwrap();
        let err = bad_len_mh
            .search_text(&near, 10, &RowAddrMask::all_rows(), &NoOpMetricsCollector)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("returned 0 results for 10 inputs"),
            "{err}"
        );
    }
}

#[tokio::test]
async fn test_minhash_declared_vs_physical_version_mismatch_fails_closed() {
    use crate::scalar::registry::ScalarIndexPlugin;
    use lance_core::ROW_ID;

    let (_tmpdir, store) = test_store();
    let (bases, _) = near_duplicate_corpus(4, 40);
    let rows = corpus_rows(&bases, &[]);
    let builder = default_builder();
    let details = builder.params().details_any().unwrap();
    builder
        .train(text_stream(&rows, 4), store.as_ref())
        .await
        .unwrap();

    // Physical file is v1 (`_rowaddr`): declared_version=0 must fail with CorruptFile,
    // declared_version > MINHASH_LSH_INDEX_VERSION must fail with NotSupported.
    let err_v0 = MinHashLshIndexPlugin
        .load_index(store.clone(), &details, 0, None, &LanceCache::no_cache())
        .await
        .err()
        .unwrap();
    assert!(matches!(err_v0, Error::CorruptFile { .. }), "{err_v0}");

    let err_future = MinHashLshIndexPlugin
        .load_index(
            store.clone(),
            &details,
            MINHASH_LSH_INDEX_VERSION + 1,
            None,
            &LanceCache::no_cache(),
        )
        .await
        .err()
        .unwrap();
    assert!(
        matches!(err_future, Error::NotSupported { .. }),
        "{err_future}"
    );

    // Rewrite `signatures.lance` to physical v0 (`_rowid`): declared_version=1 must fail
    // closed on both `load_index` and `load_index_with_remapping`, while declared_version=0 succeeds.
    // Rewrite both `bands.lance` and `signatures.lance` to genuine physical v0 (`_rowid`).
    let bands_reader = store.open_index_file(BANDS_FILENAME).await.unwrap();
    let mut bands_meta = bands_reader.schema().metadata.clone();
    bands_meta.insert("minhash_lsh_index_version".into(), "0".into());
    let bands_batch = bands_reader
        .read_range(0..bands_reader.num_rows(), None)
        .await
        .unwrap();
    let mut bands_writer = store
        .new_index_file(BANDS_FILENAME, bands_batch.schema())
        .await
        .unwrap();
    let page_table_buf = bands_meta["minhash_lsh_page_table_buffer"]
        .parse::<u32>()
        .unwrap();
    let page_table = bands_reader
        .read_global_buffer(page_table_buf)
        .await
        .unwrap();
    let new_buf = bands_writer.add_global_buffer(page_table).await.unwrap();
    bands_meta.insert("minhash_lsh_page_table_buffer".into(), new_buf.to_string());
    bands_writer.write_record_batch(bands_batch).await.unwrap();
    bands_writer.finish_with_metadata(bands_meta).await.unwrap();

    let reader = store.open_index_file(SIGNATURES_FILENAME).await.unwrap();
    let mut meta = reader.schema().metadata.clone();
    meta.insert("minhash_lsh_index_version".into(), "0".into());
    let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
    let v0_fields: Vec<Arc<arrow_schema::Field>> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| {
            if f.name() == ROW_ADDR {
                Arc::new(arrow_schema::Field::new(
                    ROW_ID,
                    f.data_type().clone(),
                    f.is_nullable(),
                ))
            } else {
                Arc::clone(f)
            }
        })
        .collect();
    let v0_schema = Arc::new(arrow_schema::Schema::new(v0_fields));
    let v0_batch = RecordBatch::try_new(v0_schema.clone(), batch.columns().to_vec()).unwrap();
    let mut writer = store
        .new_index_file(SIGNATURES_FILENAME, v0_schema)
        .await
        .unwrap();
    writer.write_record_batch(v0_batch).await.unwrap();
    writer.finish_with_metadata(meta).await.unwrap();

    let err_v1 = MinHashLshIndexPlugin
        .load_index(
            store.clone(),
            &details,
            MINHASH_LSH_INDEX_VERSION,
            None,
            &LanceCache::no_cache(),
        )
        .await
        .err()
        .unwrap();
    assert!(matches!(err_v1, Error::CorruptFile { .. }), "{err_v1}");

    let err_v1_batch = MinHashLshIndexPlugin
        .load_index_with_remapping(
            store.clone(),
            &details,
            MINHASH_LSH_INDEX_VERSION,
            Some(Arc::new(TestBatchRemapper::new(HashMap::new()))),
            &LanceCache::no_cache(),
        )
        .await
        .err()
        .unwrap();
    assert!(
        matches!(err_v1_batch, Error::CorruptFile { .. }),
        "{err_v1_batch}"
    );

    let ok_v0 = MinHashLshIndexPlugin
        .load_index(store, &details, 0, None, &LanceCache::no_cache())
        .await
        .unwrap();
    assert!(!ok_v0.results_are_row_addresses());
}
