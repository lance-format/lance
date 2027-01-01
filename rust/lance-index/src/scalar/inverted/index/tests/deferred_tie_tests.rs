// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use arrow_schema::Schema;
use async_trait::async_trait;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool, UnboundedMemoryPool};
use lance_core::Result;
use lance_core::cache::{LanceCache, QuickCacheBackend};
use lance_core::deepsize::DeepSizeOf;
use lance_index_core::scalar::{IndexFile, IndexReader, IndexStore, IndexWriter};
use lance_io::storage::Storage;

use crate::metrics::NoOpMetricsCollector;
use crate::prefilter::NoFilter;
use crate::scalar::inverted::builder::{InnerBuilder, PositionRecorder};
use crate::scalar::inverted::documents::PartitionDocuments;
use crate::scalar::inverted::index::search::{
    DeferredSearchTestStats, scope_deferred_search_test_stats,
    scope_deferred_search_test_stats_with_caps,
};
use crate::scalar::inverted::query::{
    FtsSearchParams, FtsStableRowIdResolver, Operator, Tokens, normalize_fts_score,
};
use crate::scalar::inverted::scorer::Scorer;
use crate::scalar::inverted::wand::SidecarOverflowReason;
use crate::scalar::inverted::{
    FtsSearchMemory, InvertedIndex, InvertedIndexParams, PostingListBuilder, TokenSetFormat,
    prepare_bm25_query,
};
use crate::scalar::lance_format::LanceIndexStore;

use super::write_test_metadata;

/// Thin `IndexStore` wrapper injecting per-file async delays on `open_index_file`
/// so tests can prove true concurrent overlap in Phase 2B `buffer_unordered` and
/// force all 6 Phase-1 completion orders with fixed partition ordinals, and
/// optionally inject per-`read_range` delay + call counting for overlapping
/// Moka single-flight tests.
#[derive(Debug)]
struct DelayedIndexStore {
    inner: Arc<dyn IndexStore>,
    delays: Arc<BTreeMap<String, Duration>>,
    read_range_hook: Option<(Duration, Arc<std::sync::atomic::AtomicUsize>)>,
}

impl DelayedIndexStore {
    fn new(inner: Arc<dyn IndexStore>, delays: BTreeMap<String, Duration>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            delays: Arc::new(delays),
            read_range_hook: None,
        })
    }

    fn with_read_range_delay(
        inner: Arc<dyn IndexStore>,
        delay: Duration,
        read_range_calls: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner,
            delays: Arc::new(BTreeMap::new()),
            read_range_hook: Some((delay, read_range_calls)),
        })
    }
}

struct DelayedRangeReader {
    inner: Arc<dyn IndexReader>,
    delay: Duration,
    read_range_calls: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl IndexReader for DelayedRangeReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<arrow_array::RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
        self.inner.read_global_buffer(index).await
    }

    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<arrow_array::RecordBatch> {
        self.read_range_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        self.inner.read_range(range, projection).await
    }

    async fn read_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<arrow_array::RecordBatch> {
        self.inner.read_ranges(ranges, projection).await
    }

    async fn num_batches(&self, batch_size: u64) -> u32 {
        self.inner.num_batches(batch_size).await
    }

    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    fn schema(&self) -> &lance_core::datatypes::Schema {
        self.inner.schema()
    }

    fn file_size_bytes(&self) -> Option<u64> {
        self.inner.file_size_bytes()
    }
}

impl DeepSizeOf for DelayedIndexStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for DelayedIndexStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone(),
            delays: self.delays.clone(),
            read_range_hook: self.read_range_hook.clone(),
        })
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        if let Some(&delay) = self
            .delays
            .iter()
            .find_map(|(pattern, delay)| name.contains(pattern.as_str()).then_some(delay))
        {
            tokio::time::sleep(delay).await;
        }
        let reader = self.inner.open_index_file(name).await?;
        if let Some((delay, ref calls)) = self.read_range_hook {
            return Ok(Arc::new(DelayedRangeReader {
                inner: reader,
                delay,
                read_range_calls: Arc::clone(calls),
            }));
        }
        Ok(reader)
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            delays: self.delays.clone(),
            read_range_hook: self.read_range_hook.clone(),
        })
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            delays: self.delays.clone(),
            read_range_hook: self.read_range_hook.clone(),
        })
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.inner
            .copy_index_file_to(name, new_name, dest_store)
            .await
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

/// Synthetic document spec for building exact-score tie/cutoff test partitions.
#[derive(Clone, Debug)]
struct SyntheticDoc {
    row_addr: u64,
    doc_len: u32,
    terms: Vec<(&'static str, u32)>,
}

async fn write_synthetic_partition(
    store: &Arc<LanceIndexStore>,
    partition_id: u64,
    docs: &[SyntheticDoc],
) {
    let params = InvertedIndexParams::default();
    let format_version = params.resolved_format_version();
    let block_size = params.posting_block_size();
    let mut builder = InnerBuilder::new_with_format_version_and_block_size(
        partition_id,
        false,
        TokenSetFormat::default(),
        format_version,
        block_size,
    );
    let mut term_postings: BTreeMap<&'static str, Vec<(u32, u32)>> = BTreeMap::new();
    for (doc_id, doc) in docs.iter().enumerate() {
        builder.docs.append(doc.row_addr, doc.doc_len);
        for &(term, freq) in &doc.terms {
            term_postings
                .entry(term)
                .or_default()
                .push((doc_id as u32, freq));
        }
    }
    for (term, entries) in term_postings {
        builder.tokens.get_or_add(term);
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            format_version.posting_tail_codec(),
            block_size,
        );
        for (doc_id, freq) in entries {
            posting.add(doc_id, PositionRecorder::Count(freq));
        }
        builder.posting_lists.push(posting);
    }
    builder.write(store.as_ref()).await.unwrap();
}

/// Exact brute-force oracle for single- or multi-term OR/AND queries under
/// `(canonical_boosted_score DESC, _rowaddr ASC)` using the exact BM25 scorer
/// prepared by `prepare_bm25_query`.
fn oracle_top_k(
    partitions: &[&[SyntheticDoc]],
    query_terms: &[&str],
    operator: Operator,
    limit: usize,
    boost: f32,
    scorer: &crate::scalar::inverted::MemBM25Scorer,
) -> Vec<(u64, u32)> {
    let mut scored: Vec<(u64, f32)> = Vec::new();
    for part in partitions {
        for doc in *part {
            let mut sum = 0.0_f32;
            let mut matched = 0usize;
            for &qt in query_terms {
                if let Some(&(_, freq)) = doc.terms.iter().find(|&&(t, _)| t == qt) {
                    let qw = scorer.query_weight(qt);
                    let dw = scorer.doc_weight(freq, doc.doc_len);
                    sum += qw * dw;
                    matched += 1;
                }
            }
            let ok = match operator {
                Operator::Or => matched > 0,
                Operator::And => matched == query_terms.len(),
            };
            if !ok {
                continue;
            }
            let boosted = if boost == 1.0 { sum } else { sum * boost };
            let canonical = normalize_fts_score(boosted);
            if !canonical.is_nan() {
                scored.push((doc.row_addr, canonical));
            }
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(limit);
    scored
        .into_iter()
        .map(|(addr, s)| (addr, s.to_bits()))
        .collect()
}

async fn run_stored_ids_search(
    index: &Arc<InvertedIndex>,
    query_terms: &[&str],
    operator: Operator,
    limit: usize,
    boost: f32,
    pool: Option<Arc<dyn MemoryPool>>,
    memory: Option<Arc<FtsSearchMemory>>,
) -> lance_core::Result<(
    Vec<(u64, u32)>,
    Arc<crate::scalar::inverted::PreparedBm25Query>,
    DeferredSearchTestStats,
)> {
    run_stored_ids_search_with_caps(
        index,
        query_terms,
        operator,
        limit,
        boost,
        pool,
        memory,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_stored_ids_search_with_caps(
    index: &Arc<InvertedIndex>,
    query_terms: &[&str],
    operator: Operator,
    limit: usize,
    boost: f32,
    pool: Option<Arc<dyn MemoryPool>>,
    memory: Option<Arc<FtsSearchMemory>>,
    caps: Option<(usize, usize)>,
) -> lance_core::Result<(
    Vec<(u64, u32)>,
    Arc<crate::scalar::inverted::PreparedBm25Query>,
    DeferredSearchTestStats,
)> {
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(limit)));
    let tokens = Tokens::new(
        query_terms.iter().map(|s| (*s).to_owned()).collect(),
        crate::scalar::inverted::document_tokenizer::DocType::Text,
    );
    let prepared = Arc::new(
        prepare_bm25_query(std::slice::from_ref(index), tokens, &params, None, None).await?,
    );
    let fut = index.bm25_search_prepared_with_stable_row_ids(
        prepared.clone(),
        params,
        operator,
        Arc::new(NoFilter),
        Arc::new(NoOpMetricsCollector),
        boost,
        FtsStableRowIdResolver::StoredIds,
        pool,
        memory,
        |doc, stored| {
            assert_eq!(doc.row_id, stored);
            (doc.row_id, doc.score.0.to_bits())
        },
    );
    let (results, stats) = match caps {
        Some((max_entries, max_bytes)) => {
            scope_deferred_search_test_stats_with_caps(max_entries, max_bytes, fut).await
        }
        None => scope_deferred_search_test_stats(fut).await,
    };
    let (rows, _mem) = results?.into_parts();
    Ok((rows, prepared, stats))
}

#[tokio::test]
async fn large_cold_partition_sparse_tie_avoids_full_projection_load() {
    const NUM_DOCS: usize = 270_000; // > SPARSE_ADDRESS_MIN_PARTITION_DOCS (262_144), 264 V2.2 miniblocks (~2.16 MB _rowaddr)
    const M_SPARSE: usize = 50; // 50 / 264 V2.2 miniblocks (~19% < 50% crossover)
    const M_DENSE_SCATTERED: usize = 4_000;
    const K: usize = 20;

    let mut docs = Vec::with_capacity(NUM_DOCS);
    for i in 0..NUM_DOCS {
        // Reversed row_addr keys so the lowest winning addresses appear last in
        // posting order, proving exact tie-breaking over all ties.
        let row_addr = (NUM_DOCS - 1 - i) as u64;
        let mut terms = vec![("filler", 1)];
        if i % (NUM_DOCS / M_SPARSE) == 0 && i / (NUM_DOCS / M_SPARSE) < M_SPARSE {
            terms.push(("quick", 1));
        }
        if i % (NUM_DOCS / M_DENSE_SCATTERED) == 0
            && i / (NUM_DOCS / M_DENSE_SCATTERED) < M_DENSE_SCATTERED
        {
            terms.push(("scattered", 1));
        }
        docs.push(SyntheticDoc {
            row_addr,
            doc_len: 10,
            terms,
        });
    }

    // Use an ENABLED cache so any full-read crossover initializes and caches
    // `VersionAddressProjection` (`projection_resident() == true`), cleanly
    // distinguishing sparse `read_ranges` from full projection loading alongside
    // exact `Storage` byte counters!
    let (storage, base_path) = Storage::from_uri("memory://ld3078_large_cold_sparse_tie")
        .await
        .unwrap();
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 << 20),
    )));
    let store = Arc::new(LanceIndexStore::with_format_version(
        storage.clone(),
        base_path,
        cache.clone(),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    write_synthetic_partition(&store, 0, &docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    let part_docs = index.partitions[0].docs.modern().unwrap();
    assert!(!part_docs.projection_resident());
    // Prewarm ONLY `_num_tokens` so `storage.io_stats_incremental()` isolates
    // postings + `_rowaddr` read bytes during the sparse search.
    let _ = part_docs.lengths().await.unwrap();
    assert!(!part_docs.projection_resident());
    let _ = storage.io_stats_incremental();

    // 1. Sparse query (`M = 50`): internal `OpenedIndexFile::estimate_read_encoded_bytes`
    //    selects sparse `read_ranges` (`sparse * 2 < full`), reading far less than the
    //    2.16 MB `_rowaddr` column and leaving `VersionAddressProjection` cold.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);
    let (actual, prepared, stats) = run_stored_ids_search(
        &index,
        &["quick"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        memory,
    )
    .await
    .unwrap();
    let sparse_io = storage.io_stats_incremental();
    let expected = oracle_top_k(
        &[&docs],
        &["quick"],
        Operator::Or,
        K,
        1.0,
        prepared.scorer(),
    );
    assert_eq!(actual, expected);
    assert!(
        !part_docs.projection_resident(),
        "large cold sparse tie must NOT load & cache VersionAddressProjection"
    );
    let full_rowaddr_bytes = (NUM_DOCS * std::mem::size_of::<u64>()) as u64;
    assert!(
        sparse_io.read_bytes > 0 && sparse_io.read_bytes < full_rowaddr_bytes / 4,
        "sparse _rowaddr read ({} B) must be > 0 and << full column ({full_rowaddr_bytes} B)",
        sparse_io.read_bytes
    );
    assert_eq!(stats.overflow_count, 0);
    assert_eq!(stats.replay_count, 0);
    assert_eq!(stats.posting_refetch_count, 0);
    assert_eq!(pool.reserved(), 0);

    // 2. Dense scattered query (`M = 4,000`, `<= K + 4,096` so no overflow, yet scattered
    //    across all 270k rows so `sparse_encoded_bytes * 2 >= full_encoded_bytes`):
    //    crossover flips to full `VersionAddressProjection` (`projection_resident() == true`)!
    let memory2 = FtsSearchMemory::for_pool(&pool);
    let (actual_dense, prepared_dense, stats_dense) = run_stored_ids_search(
        &index,
        &["scattered"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        memory2,
    )
    .await
    .unwrap();
    let expected_dense = oracle_top_k(
        &[&docs],
        &["scattered"],
        Operator::Or,
        K,
        1.0,
        prepared_dense.scorer(),
    );
    assert_eq!(actual_dense, expected_dense);
    assert_eq!(stats_dense.replay_count, 0);
    assert!(
        part_docs.projection_resident(),
        "dense scattered 4,000-tie crossover must initialize & cache VersionAddressProjection"
    );
    assert_eq!(pool.reserved(), 0);

    // 3. Follow-up query on the crossover-warmed partition hits the resident
    //    `VersionAddressProjection` fast path with 0 I/O and 0 deferred replays.
    let _ = storage.io_stats_incremental();
    let memory3 = FtsSearchMemory::for_pool(&pool);
    let (actual_warm, _prepared_warm, stats_warm) = run_stored_ids_search(
        &index,
        &["scattered"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        memory3,
    )
    .await
    .unwrap();
    let warm_io = storage.io_stats_incremental();
    assert_eq!(actual_warm, expected_dense);
    assert_eq!(
        warm_io.read_bytes, 0,
        "post-crossover warm query must reuse resident VersionAddressProjection with 0 I/O"
    );
    assert_eq!(stats_warm.replay_count, 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn single_partition_session0_tie_boundaries_4096_4097_4116_4117() {
    const K: usize = 20;
    for (tie_count, expected_replays) in [(4096usize, 0usize), (4097, 0), (4116, 0), (4117, 1)] {
        let total = tie_count + 50;
        let docs: Vec<SyntheticDoc> = (0..total)
            .map(|i| SyntheticDoc {
                // Reversed addresses so later docs win ties!
                row_addr: (total - 1 - i) as u64,
                doc_len: 10,
                terms: if i < tie_count {
                    vec![("tie", 1), ("bg", 1)]
                } else {
                    vec![("bg", 1)]
                },
            })
            .collect();

        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::no_cache());
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_boundary_{tie_count}")),
            cache.clone(),
        ));
        write_synthetic_partition(&store, 0, &docs).await;
        write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["tie"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(&[&docs], &["tie"], Operator::Or, K, 1.0, prepared.scorer());
        assert_eq!(actual, expected, "parity failed at tie_count={tie_count}");

        assert_eq!(
            stats.replay_count, expected_replays,
            "unexpected replay_count at tie_count={tie_count}"
        );
        assert_eq!(
            stats.posting_refetch_count, 0,
            "single-partition replay must reuse PostingSeeds with 0 posting refetches at tie_count={tie_count}"
        );
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn raised_cutoff_obsolete_overflow_promotion_both_orders_and_unbounded() {
    const K: usize = 20;
    // Partition A: 10 high-score docs (freq=10, len=10) + 5,000 low-score ties (freq=1, len=100)
    let mut part_a = Vec::with_capacity(5010);
    for i in 0..10u64 {
        part_a.push(SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 10,
            terms: vec![("term", 10)],
        });
    }
    for i in 0..5000u64 {
        part_a.push(SyntheticDoc {
            row_addr: 200_000 - i,
            doc_len: 100,
            terms: vec![("term", 1)],
        });
    }
    // Partition B: 4,110 high-score docs (exact same high score: freq=10, len=10)
    // Total high-score ties across A+B = 4,110 + 10 = 4,120 > K + 4,096 (4,116).
    // Step 2 promotes A's obsolete overflow (low < high) to Candidates(10) BEFORE Step 3;
    // Step 3 evicts ONLY B (4,110 > 10), so A stays sparse and ONLY B replays in ALL orders!
    let part_b: Vec<SyntheticDoc> = (0..4110u64)
        .map(|i| SyntheticDoc {
            row_addr: 50_000 - i,
            doc_len: 10,
            terms: vec![("term", 10)],
        })
        .collect();

    for (label, order, use_unbounded) in [
        ("A_then_B_finite", [&part_a[..], &part_b[..]], false),
        ("B_then_A_finite", [&part_b[..], &part_a[..]], false),
        ("A_then_B_unbounded", [&part_a[..], &part_b[..]], true),
    ] {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::no_cache());
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_obsolete_{label}")),
            cache.clone(),
        ));
        write_synthetic_partition(&store, 0, order[0]).await;
        write_synthetic_partition(&store, 1, order[1]).await;
        write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = if use_unbounded {
            Arc::new(UnboundedMemoryPool::default())
        } else {
            Arc::new(GreedyMemoryPool::new(64 << 20))
        };
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["term"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(&order, &["term"], Operator::Or, K, 1.0, prepared.scorer());
        assert_eq!(actual, expected, "parity failed for {label}");

        assert_eq!(
            stats.replay_count, 1,
            "ONLY partition B (4,110 ties) must replay for {label}; A must promote to sparse Candidates(10)"
        );
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn single_segment_40_small_partitions_and_distributed_parallel_phase2() {
    const K: usize = 20;
    const NUM_PARTS: usize = 40;
    const DOCS_PER_PART: usize = 500; // <= SPARSE_ADDRESS_MIN_PARTITION_DOCS

    // Part A: 1 winning small partition + 39 dominated small partitions.
    // All 40 cold partitions defer in Phase 1; Phase 2 loads _rowaddr ONLY on the 1 winner!
    for use_unbounded in [false, true] {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 << 20),
        )));
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_40small_{use_unbounded}")),
            cache.clone(),
        ));
        let mut all_docs = Vec::with_capacity(NUM_PARTS);
        for p in 0..NUM_PARTS {
            let docs: Vec<SyntheticDoc> = (0..DOCS_PER_PART)
                .map(|i| {
                    let row_addr = ((p as u64) << 20) + (DOCS_PER_PART - 1 - i) as u64;
                    if p == 23 && i < 30 {
                        SyntheticDoc {
                            row_addr,
                            doc_len: 5,
                            terms: vec![("needle", 10)],
                        }
                    } else {
                        SyntheticDoc {
                            row_addr,
                            doc_len: 200,
                            terms: vec![("needle", 1)],
                        }
                    }
                })
                .collect();
            write_synthetic_partition(&store, p as u64, &docs).await;
            all_docs.push(docs);
        }
        write_test_metadata(
            &store,
            (0..NUM_PARTS as u64).collect(),
            InvertedIndexParams::default(),
        )
        .await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = if use_unbounded {
            Arc::new(UnboundedMemoryPool::default())
        } else {
            Arc::new(GreedyMemoryPool::new(64 << 20))
        };
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["needle"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let refs: Vec<&[SyntheticDoc]> = all_docs.iter().map(Vec::as_slice).collect();
        let expected = oracle_top_k(&refs, &["needle"], Operator::Or, K, 1.0, prepared.scorer());
        assert_eq!(actual, expected);

        assert_eq!(stats.replay_count, 0);
        if use_unbounded {
            assert!(
                stats.max_in_flight_partitions > 1,
                "UnboundedMemoryPool must overlap partition loading across 40 partitions"
            );
        }
        for (p, part) in index.partitions.iter().enumerate() {
            let resident = part.docs.modern().unwrap().projection_resident();
            if p == 23 {
                assert!(
                    resident,
                    "winning small partition 23 should initialize & cache VersionAddressProjection"
                );
            } else {
                assert!(
                    !resident,
                    "dominated small partition {p} must NOT load _rowaddr in Phase 1 or Phase 2"
                );
            }
        }
        assert_eq!(pool.reserved(), 0);
    }

    // Part B (Gate-2 Item #1): Cold non-tied top-20 distributed across 12 small partitions,
    // using a delayed `IndexStore` on `docs.lance` so genuinely concurrent Phase-2B
    // `buffer_unordered(concurrency)` address reads overlap (`max_in_flight_phase2_address_reads >= 2`;
    // would deterministically fail if Phase 2B were serialized).
    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 << 20),
    )));
    let raw_store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_distributed_12small"),
        cache.clone(),
    ));
    let mut all_docs = Vec::with_capacity(12);
    for p in 0..12usize {
        let mut docs = Vec::with_capacity(200);
        // Each partition gets 2 unique high-scoring winners (distinct doc_len so non-tied).
        for w in 0..2usize {
            docs.push(SyntheticDoc {
                row_addr: ((p as u64) << 20) + w as u64,
                doc_len: (5 + p * 2 + w) as u32,
                terms: vec![("top", 8)],
            });
        }
        for i in 2..200usize {
            docs.push(SyntheticDoc {
                row_addr: ((p as u64) << 20) + i as u64,
                doc_len: 500,
                terms: vec![("top", 1)],
            });
        }
        write_synthetic_partition(&raw_store, p as u64, &docs).await;
        all_docs.push(docs);
    }
    write_test_metadata(
        &raw_store,
        (0..12u64).collect(),
        InvertedIndexParams::default(),
    )
    .await;

    let mut delays = BTreeMap::new();
    delays.insert("docs.lance".to_string(), Duration::from_millis(15));
    let delayed_store = DelayedIndexStore::new(raw_store, delays);
    let index = InvertedIndex::load(delayed_store, None, &cache)
        .await
        .unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let (actual, prepared, stats) = run_stored_ids_search(
        &index,
        &["top"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        None,
    )
    .await
    .unwrap();
    let refs: Vec<&[SyntheticDoc]> = all_docs.iter().map(Vec::as_slice).collect();
    let expected = oracle_top_k(&refs, &["top"], Operator::Or, K, 1.0, prepared.scorer());
    assert_eq!(actual, expected);

    assert_eq!(stats.replay_count, 0);
    assert!(
        stats.max_in_flight_phase2_address_reads >= 2,
        "expected concurrent overlapping Phase-2B address reads (>=2), got {}",
        stats.max_in_flight_phase2_address_reads
    );
}

#[tokio::test]
async fn three_partition_global_tie_all_6_permutations_and_cutoff_raise() {
    const K: usize = 20;
    let make_part = |base: u64, ties: usize| -> Vec<SyntheticDoc> {
        (0..ties)
            .map(|i| SyntheticDoc {
                row_addr: base + (ties - 1 - i) as u64,
                doc_len: 10,
                terms: vec![("tie", 1)],
            })
            .collect()
    };
    let part_a = make_part(10_000, 2100);
    let part_b = make_part(20_000, 2100);
    let part_c = make_part(30_000, 100);

    // All 6 permutations of placing [A=2100, B=2100, C=100] in partitions 0, 1, 2:
    // Sum = 4,300 > K + 4,096 (4,116). Deterministic argmax (tie_count, ordinal) ALWAYS
    // evicts ONLY the higher-ordinal 2,100-tie partition (`replay_count == 1`), NEVER C!
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let parts_src = [&part_a[..], &part_b[..], &part_c[..]];
    for (perm_idx, perm) in perms.iter().enumerate() {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 << 20),
        )));
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_perm_{perm_idx}")),
            cache.clone(),
        ));
        for (ord, &src_idx) in perm.iter().enumerate() {
            write_synthetic_partition(&store, ord as u64, parts_src[src_idx]).await;
        }
        write_test_metadata(&store, vec![0, 1, 2], InvertedIndexParams::default()).await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["tie"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let ordered_refs = [parts_src[perm[0]], parts_src[perm[1]], parts_src[perm[2]]];
        let expected = oracle_top_k(
            &ordered_refs,
            &["tie"],
            Operator::Or,
            K,
            1.0,
            prepared.scorer(),
        );
        assert_eq!(actual, expected, "parity failed for perm {perm:?}");

        let expected_evicted_ord = perm
            .iter()
            .enumerate()
            .filter_map(|(ord, &src_idx)| (src_idx == 0 || src_idx == 1).then_some(ord))
            .max()
            .unwrap();
        let c_ord = perm.iter().position(|&src_idx| src_idx == 2).unwrap();
        assert_eq!(
            stats.replayed_partition_ordinals,
            vec![expected_evicted_ord],
            "ONLY higher-ordinal 2,100-tie partition {expected_evicted_ord} must replay for perm {perm:?} (C at ord {c_ord} must NEVER replay)"
        );
        assert_eq!(stats.replay_count, 1);
        assert_eq!(stats.posting_refetch_count, 1);
        assert_eq!(pool.reserved(), 0);
    }

    // Fixed-ordinal concurrent chunked integration test under `UnboundedMemoryPool`:
    // Ordinals are fixed at [0 = A(2100), 1 = B(2100), 2 = C(100)] with staggered
    // per-partition posting delays across concurrent chunked scheduling.
    // (All 6 exact single-partition ingestion orders are deterministically verified
    // against `GlobalDeferredState` in `index::search::tests::global_deferred_state_all_six_exact_ingestion_orders_invariant`.)
    // In every concurrent delay schedule, deterministic `(tie_count, partition_ordinal)`
    // argmax MUST replay ONLY partition ordinal 1 (B), NEVER 0 (A) or 2 (C)!
    for (order_idx, completion_order) in perms.iter().enumerate() {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 << 20),
        )));
        let raw_store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_fixed_ord_conc_{order_idx}")),
            cache.clone(),
        ));
        write_synthetic_partition(&raw_store, 0, &part_a).await;
        write_synthetic_partition(&raw_store, 1, &part_b).await;
        write_synthetic_partition(&raw_store, 2, &part_c).await;
        write_test_metadata(&raw_store, vec![0, 1, 2], InvertedIndexParams::default()).await;

        let mut delays = BTreeMap::new();
        for (rank, &part_ord) in completion_order.iter().enumerate() {
            delays.insert(
                format!("part_{part_ord}_invert.lance"),
                Duration::from_millis((rank as u64) * 20),
            );
        }
        let delayed_store = DelayedIndexStore::new(raw_store, delays);
        let index = InvertedIndex::load(delayed_store, None, &cache)
            .await
            .unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["tie"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            None,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(
            &[&part_a, &part_b, &part_c],
            &["tie"],
            Operator::Or,
            K,
            1.0,
            prepared.scorer(),
        );
        assert_eq!(
            actual, expected,
            "fixed-ordinal concurrent parity failed for completion_order {completion_order:?}"
        );
        assert_eq!(
            stats.replayed_partition_ordinals,
            vec![1],
            "fixed-ordinal concurrent search MUST always replay ONLY ordinal 1 for completion_order {completion_order:?}"
        );
        assert_eq!(stats.posting_refetch_count, 1);
    }

    // 4th-partition higher-score cutoff variant: D has 20 strictly higher winners ->
    // ALL 3 tie partitions (A, B, C) are pruned with 0 replays and 0 _rowaddr loads!
    let part_d: Vec<SyntheticDoc> = (0..20u64)
        .map(|i| SyntheticDoc {
            row_addr: 50_000 + i,
            doc_len: 5,
            terms: vec![("tie", 10)],
        })
        .collect();
    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 << 20),
    )));
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_perm_4th_raise"),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &part_a).await;
    write_synthetic_partition(&store, 1, &part_b).await;
    write_synthetic_partition(&store, 2, &part_c).await;
    write_synthetic_partition(&store, 3, &part_d).await;
    write_test_metadata(&store, vec![0, 1, 2, 3], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);
    let (actual, prepared, stats) = run_stored_ids_search(
        &index,
        &["tie"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        memory,
    )
    .await
    .unwrap();
    let expected = oracle_top_k(
        &[&part_a, &part_b, &part_c, &part_d],
        &["tie"],
        Operator::Or,
        K,
        1.0,
        prepared.scorer(),
    );
    assert_eq!(actual, expected);
    assert_eq!(stats.replay_count, 0);
    for p in 0..3 {
        assert!(
            !index.partitions[p]
                .docs
                .modern()
                .unwrap()
                .projection_resident()
        );
    }
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn multi_part_surviving_overflow_dominated_dense_and_partial_split() {
    const K: usize = 20;

    // (a) Multi-partition surviving overflow with reversed _rowaddr under Session(0, 0),
    //     both finite 256 MiB GreedyMemoryPool and UnboundedMemoryPool.
    let p0: Vec<SyntheticDoc> = (0..5000u64)
        .map(|i| SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 10,
            terms: vec![("dense", 1)],
        })
        .collect();
    let p1: Vec<SyntheticDoc> = (0..5000u64)
        .map(|i| SyntheticDoc {
            row_addr: 50_000 - i,
            doc_len: 10,
            terms: vec![("dense", 1)],
        })
        .collect();
    for use_unbounded in [false, true] {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::no_cache());
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_mp_overflow_{use_unbounded}")),
            cache.clone(),
        ));
        write_synthetic_partition(&store, 0, &p0).await;
        write_synthetic_partition(&store, 1, &p1).await;
        write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = if use_unbounded {
            Arc::new(UnboundedMemoryPool::default())
        } else {
            Arc::new(GreedyMemoryPool::new(256 << 20))
        };
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["dense"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(
            &[&p0, &p1],
            &["dense"],
            Operator::Or,
            K,
            1.0,
            prepared.scorer(),
        );
        assert_eq!(actual, expected);
        assert_eq!(stats.replay_count, 2);
        assert_eq!(stats.posting_refetch_count, 2);
        assert_eq!(pool.reserved(), 0);
    }

    // (b) 2-partition dominated dense in BOTH orders [P0, P1] & [P1, P0].
    let dense_low: Vec<SyntheticDoc> = (0..5000u64)
        .map(|i| SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 100,
            terms: vec![("dom", 1)],
        })
        .collect();
    let sparse_high: Vec<SyntheticDoc> = (0..20u64)
        .map(|i| SyntheticDoc {
            row_addr: 200_000 - i,
            doc_len: 5,
            terms: vec![("dom", 10)],
        })
        .collect();
    for (label, order) in [
        ("low_then_high", [&dense_low[..], &sparse_high[..]]),
        ("high_then_low", [&sparse_high[..], &dense_low[..]]),
    ] {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 << 20),
        )));
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_dom_{label}")),
            cache.clone(),
        ));
        write_synthetic_partition(&store, 0, order[0]).await;
        write_synthetic_partition(&store, 1, order[1]).await;
        write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &["dom"],
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(&order, &["dom"], Operator::Or, K, 1.0, prepared.scorer());
        assert_eq!(actual, expected);
        assert_eq!(
            stats.replay_count, 0,
            "dominated dense must have 0 replays for {label}"
        );
        let dense_idx = if label == "low_then_high" { 0 } else { 1 };
        assert!(
            !index.partitions[dense_idx]
                .docs
                .modern()
                .unwrap()
                .projection_resident(),
            "dominated dense partition must NOT load _rowaddr for {label}"
        );
        assert_eq!(pool.reserved(), 0);
    }

    // (c) Partial above-tier split: P0=(10 high + 5,000 low), P1=(10 high + 5,000 low).
    //     Together their 10 + 10 = 20 high docs beat both 5,000-low tiers -> 0 replays!
    let make_split = |base: u64| -> Vec<SyntheticDoc> {
        let mut docs = Vec::with_capacity(5010);
        for i in 0..10u64 {
            docs.push(SyntheticDoc {
                row_addr: base + 100 - i,
                doc_len: 5,
                terms: vec![("split", 10)],
            });
        }
        for i in 0..5000u64 {
            docs.push(SyntheticDoc {
                row_addr: base + 10_000 - i,
                doc_len: 100,
                terms: vec![("split", 1)],
            });
        }
        docs
    };
    let s0 = make_split(100_000);
    let s1 = make_split(200_000);
    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_partial_split"),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &s0).await;
    write_synthetic_partition(&store, 1, &s1).await;
    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);
    let (actual, prepared, stats) = run_stored_ids_search(
        &index,
        &["split"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        memory,
    )
    .await
    .unwrap();
    let expected = oracle_top_k(
        &[&s0, &s1],
        &["split"],
        Operator::Or,
        K,
        1.0,
        prepared.scorer(),
    );
    assert_eq!(actual, expected);
    assert_eq!(stats.replay_count, 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn transient_overflow_byte_cap_guard_multi_boost_and_concurrent_callers() {
    const K: usize = 20;

    // (a) Transient overflow: 4,117 low ties followed by 20 high winners in one partition.
    let mut docs = Vec::with_capacity(4137);
    for i in 0..4117u64 {
        docs.push(SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 100,
            terms: vec![("trans", 1)],
        });
    }
    for i in 0..20u64 {
        docs.push(SyntheticDoc {
            row_addr: 200_000 - i,
            doc_len: 5,
            terms: vec![("trans", 10)],
        });
    }
    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_transient"),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);
    let (actual, prepared, stats) = run_stored_ids_search(
        &index,
        &["trans"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        memory,
    )
    .await
    .unwrap();
    let expected = oracle_top_k(
        &[&docs],
        &["trans"],
        Operator::Or,
        K,
        1.0,
        prepared.scorer(),
    );
    assert_eq!(actual, expected);
    assert!(stats.overflow_count >= 1);
    assert_eq!(stats.replay_count, 0);
    assert_eq!(pool.reserved(), 0);

    // (b) ByteCap via task-local scoped caps + multi-boost (0.5, 0.8, 1.0, 2.0)
    //     + 4-way concurrent overlapping callers.
    let dense_docs: Vec<SyntheticDoc> = (0..500u64)
        .map(|i| SyntheticDoc {
            row_addr: 10_000 - i,
            doc_len: 10,
            terms: vec![("a", 1), ("b", 1)],
        })
        .collect();
    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_bytecap_boost"),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &dense_docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();

    {
        let mut saw_byte_cap = false;
        let mut total_replays = 0usize;
        for boost in [0.5_f32, 0.8, 1.0, 2.0] {
            for op in [Operator::Or, Operator::And] {
                let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
                let memory = FtsSearchMemory::for_pool(&pool);
                let (actual, prepared, stats) = run_stored_ids_search_with_caps(
                    &index,
                    &["a", "b"],
                    op,
                    K,
                    boost,
                    Some(pool.clone()),
                    memory,
                    Some((4096, 1024)),
                )
                .await
                .unwrap();
                let expected =
                    oracle_top_k(&[&dense_docs], &["a", "b"], op, K, boost, prepared.scorer());
                assert_eq!(
                    actual, expected,
                    "parity failed for boost={boost} op={op:?}"
                );
                assert_eq!(pool.reserved(), 0);
                if stats.last_overflow_reason == Some(SidecarOverflowReason::ByteCap) {
                    saw_byte_cap = true;
                }
                total_replays += stats.replay_count;
            }
        }
        assert!(saw_byte_cap, "expected ByteCap overflow");
        assert!(total_replays >= 1);
    }

    // 4-way concurrent overlapping callers on the same Arc<InvertedIndex>.
    let shared_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let mut handles = Vec::new();
    for caller in 0..4usize {
        let idx = index.clone();
        let pool = shared_pool.clone();
        let boost = if caller % 2 == 0 { 1.0 } else { 0.8 };
        handles.push(tokio::spawn(async move {
            let mem = FtsSearchMemory::for_pool(&pool);
            run_stored_ids_search(&idx, &["a", "b"], Operator::Or, K, boost, Some(pool), mem)
                .await
                .unwrap()
        }));
    }
    for (caller, handle) in handles.into_iter().enumerate() {
        let (actual, prepared, _stats) = handle.await.unwrap();
        let boost = if caller % 2 == 0 { 1.0 } else { 0.8 };
        let expected = oracle_top_k(
            &[&dense_docs],
            &["a", "b"],
            Operator::Or,
            K,
            boost,
            prepared.scorer(),
        );
        assert_eq!(actual, expected);
    }
    assert_eq!(shared_pool.reserved(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn barrier_cancellation_during_overflow_replay_holds_permit_and_releases_all_memory() {
    const K: usize = 20;
    let docs: Vec<SyntheticDoc> = (0..4200u64)
        .map(|i| SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 10,
            terms: vec![("cancel", 1)],
        })
        .collect();

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_cancel_replay"),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let entered = Arc::new(tokio::sync::Notify::new());
    let entered_flag = Arc::new(AtomicBool::new(false));
    let release = Arc::new(std::sync::Barrier::new(2));

    let entered_hook = entered.clone();
    let entered_flag_hook = entered_flag.clone();
    let release_hook = release.clone();
    let memory = FtsSearchMemory::for_pool_with_cpu_hook(
        &pool,
        Arc::new(move || {
            // Only trigger on the first replay CPU hook call.
            if !entered_flag_hook.swap(true, Ordering::AcqRel) {
                entered_hook.notify_one();
                release_hook.wait();
            }
        }),
    )
    .unwrap();

    let params = Arc::new(FtsSearchParams::new().with_limit(Some(K)));
    let tokens = Tokens::new(
        vec!["cancel".to_owned()],
        crate::scalar::inverted::document_tokenizer::DocType::Text,
    );
    let prepared = Arc::new(
        prepare_bm25_query(std::slice::from_ref(&index), tokens, &params, None, None)
            .await
            .unwrap(),
    );

    let search_memory = memory.clone();
    let search_pool = pool.clone();
    let search_idx = index.clone();
    let handle = tokio::spawn(async move {
        let _ = search_idx
            .bm25_search_prepared_with_stable_row_ids(
                prepared,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                1.0,
                FtsStableRowIdResolver::StoredIds,
                Some(search_pool),
                Some(search_memory),
                |doc, stored| (doc.row_id, stored),
            )
            .await;
    });

    // Wait until Phase-2 replay CPU job has started while holding the admission permit.
    entered.notified().await;
    // Cancel the async search future while the CPU job is blocked inside spawn_cpu!
    handle.abort();
    let _ = handle.await;

    // While the CPU job is blocked, the admission permit MUST still be held!
    let try_admit = tokio::time::timeout(
        std::time::Duration::from_millis(50),
        memory.admit_partition(),
    )
    .await;
    assert!(
        try_admit.is_err(),
        "permit MUST stay held by spawn_cpu even after async caller is cancelled"
    );

    // Release the CPU job barrier: permit must now become acquirable and pool.reserved() == 0!
    release.wait();
    let permit = tokio::time::timeout(std::time::Duration::from_secs(5), memory.admit_partition())
        .await
        .expect("permit must be released once replay CPU job completes");
    drop(permit);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn tight_pool_sparse_fallback_and_dense_overflow_resources_exhausted() {
    const K: usize = 20;
    // Build a partition with 50,000 docs (~400 KB _rowaddr column).
    let mut docs = Vec::with_capacity(50_000);
    for i in 0..50_000u64 {
        let mut terms = vec![("bg", 1)];
        if i < 100 {
            terms.push(("sparse", 1));
        }
        if i < 5000 {
            terms.push(("dense", 1));
        }
        docs.push(SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 10,
            terms,
        });
    }

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::with_format_version(
        storage,
        lance_io::storage::Path::from("ld3078_tight_pool"),
        cache.clone(),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    write_synthetic_partition(&store, 0, &docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();

    // 1. Tight pool (300 KB: > 200 KB num_tokens, < 400 KB full _rowaddr column) refuses
    //    full column decode on `sparse` (100 ties) -> falls back cleanly to sparse
    //    `read_ranges` with exact parity!
    let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(300 * 1024));
    let tight_mem = FtsSearchMemory::for_pool(&tight_pool);
    let (actual, prepared, _stats) = run_stored_ids_search(
        &index,
        &["sparse"],
        Operator::Or,
        K,
        1.0,
        Some(tight_pool.clone()),
        tight_mem,
    )
    .await
    .unwrap();
    let expected = oracle_top_k(
        &[&docs],
        &["sparse"],
        Operator::Or,
        K,
        1.0,
        prepared.scorer(),
    );
    assert_eq!(actual, expected);
    assert_eq!(tight_pool.reserved(), 0);

    // 2. Same tight pool on `dense` (5,000 ties -> sidecar transitions cleanly
    //    to Overflow-to-Exclusive -> Phase 2A replay requests the 400 KB
    //    `FtsSearchAfterAddressProjection` and fails with ResourcesExhausted)
    //    must reach projection refusal and release ALL reservations!
    let tight_mem2 = FtsSearchMemory::for_pool(&tight_pool);
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(K)));
    let tokens = Tokens::new(
        vec!["dense".to_owned()],
        crate::scalar::inverted::document_tokenizer::DocType::Text,
    );
    let prepared = Arc::new(
        prepare_bm25_query(std::slice::from_ref(&index), tokens, &params, None, None)
            .await
            .unwrap(),
    );
    let (res, stats) =
        scope_deferred_search_test_stats(index.bm25_search_prepared_with_stable_row_ids(
            prepared,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            1.0,
            FtsStableRowIdResolver::StoredIds,
            Some(tight_pool.clone()),
            tight_mem2,
            |doc, stored| (stored, doc.score.0.to_bits()),
        ))
        .await;
    let err = res.unwrap_err();
    assert!(
        stats.overflow_count >= 1,
        "expected sidecar to transition to Overflow-to-Exclusive before projection refusal, got stats: {stats:?}"
    );
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "expected clean ResourcesExhausted budget error, got: {err}"
    );
    assert!(
        err.to_string().contains("FtsSearchAfterAddressProjection"),
        "expected Phase 2A FtsSearchAfterAddressProjection refusal (not sidecar abort), got: {err}"
    );
    assert_eq!(tight_pool.reserved(), 0);
}

async fn build_uniform_tie_partition_index(
    num_docs: usize,
    store_path: &str,
) -> (Vec<SyntheticDoc>, Arc<InvertedIndex>) {
    let mut docs = Vec::with_capacity(num_docs);
    for i in 0..num_docs as u64 {
        docs.push(SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 10,
            terms: vec![("tie", 1)],
        });
    }
    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from(store_path),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    (docs, index)
}

#[tokio::test]
async fn small_partition_5000_ties_512kib_pool_overflows_to_replay_and_succeeds() {
    const NUM_DOCS: usize = 5_000;
    const K: usize = 20;
    // 5,000 identical single-term hits on a 5,000-doc partition (~40 KB full
    // `_rowaddr` column). Under a 512 KiB finite pool, optional sidecar growth
    // would exceed 512 KiB before reaching the 4,096-entry cap; catching the
    // budget error transitions cleanly to Overflow-to-Exclusive -> bounded
    // Phase 2A replay inside the 512 KiB pool with exact oracle parity!
    let (docs, index) =
        build_uniform_tie_partition_index(NUM_DOCS, "ld3078_small_part_512kib_ties").await;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
    let mem = FtsSearchMemory::for_pool(&pool);
    let (actual, prepared, stats) = run_stored_ids_search(
        &index,
        &["tie"],
        Operator::Or,
        K,
        1.0,
        Some(pool.clone()),
        mem,
    )
    .await
    .unwrap();
    let expected = oracle_top_k(&[&docs], &["tie"], Operator::Or, K, 1.0, prepared.scorer());
    assert_eq!(actual, expected);
    assert!(
        stats.overflow_count >= 1,
        "expected tight-pool sidecar overflow transition, got stats: {stats:?}"
    );
    assert_eq!(stats.replay_count, 1);
    assert_eq!(stats.posting_refetch_count, 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn small_partition_4096_ties_finalization_refusal_overflows_to_replay() {
    const NUM_DOCS: usize = 4_096;
    const K: usize = 20;
    // 4,096 identical single-term hits fit completely in the sidecar during
    // insertion (below the 4,096-entry cap), then finalization requests the
    // production `Vec<DocCandidate<DocId>>` backing (~128 KiB on 64-bit) while
    // the sidecar is still live. Calibrate the finite pool strictly above
    // insertion peak and strictly below finalization peak so finalization
    // itself triggers the budget refusal, drains the sidecar, marks overflow,
    // and succeeds via bounded Phase 2A replay with zero leaks!
    let (docs, index) =
        build_uniform_tie_partition_index(NUM_DOCS, "ld3078_4096_finalization_refusal").await;

    // Measure exact ample-pool full-search peak (includes finalization's
    // `4096 * size_of::<DocCandidate<DocId>>()` allocation) and verify zero
    // overflow occurs when unconstrained.
    use super::PeakTrackingPool;
    let ample_tracker = Arc::new(PeakTrackingPool::new(16 << 20));
    let ample_pool: Arc<dyn MemoryPool> = ample_tracker.clone();
    let ample_mem = FtsSearchMemory::for_pool(&ample_pool);
    let (ample_actual, prepared, ample_stats) = run_stored_ids_search(
        &index,
        &["tie"],
        Operator::Or,
        K,
        1.0,
        Some(ample_pool.clone()),
        ample_mem,
    )
    .await
    .unwrap();
    let expected = oracle_top_k(&[&docs], &["tie"], Operator::Or, K, 1.0, prepared.scorer());
    assert_eq!(ample_actual, expected);
    assert_eq!(ample_stats.overflow_count, 0);
    assert_eq!(ample_stats.replay_count, 0);
    assert_eq!(ample_pool.reserved(), 0);

    // Subtract half of finalization's candidate vector allocation so every
    // insertion fits comfortably while `into_candidates_with_summary` hits
    // `ResourcesExhausted` and transitions cleanly to Phase 2A replay!
    let candidate_vec_bytes = NUM_DOCS
        * std::mem::size_of::<
            crate::scalar::inverted::wand::DocCandidate<crate::scalar::inverted::documents::DocId>,
        >();
    let full_peak = ample_tracker.peak();
    assert!(
        full_peak > candidate_vec_bytes,
        "expected full peak ({full_peak}) > candidate vec bytes ({candidate_vec_bytes})"
    );
    let tight_budget = full_peak - (candidate_vec_bytes / 2);

    let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(tight_budget));
    let tight_mem = FtsSearchMemory::for_pool(&tight_pool);
    let (actual, _, stats) = run_stored_ids_search(
        &index,
        &["tie"],
        Operator::Or,
        K,
        1.0,
        Some(tight_pool.clone()),
        tight_mem,
    )
    .await
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        stats.overflow_count, 1,
        "expected exactly one overflow triggered at finalization, got stats: {stats:?}"
    );
    assert_eq!(stats.replay_count, 1);
    assert_eq!(stats.posting_refetch_count, 0);
    assert_eq!(tight_pool.reserved(), 0);
}

#[tokio::test]
async fn boost_0_8_real_score_collision_across_multi_partition_overflow_replay() {
    const K: usize = 20;
    const BOOST: f32 = 0.8;

    // Construct N=10,000 docs (avgdl=10.0), df=500 for term "collide":
    // - Part 0 (higher raw score, LARGER _rowaddr): 250 docs of (tf=8, dl=10)
    //   + 4,750 filler docs of (dl=10).
    // - Part 1 (LOWER raw score, SMALLER _rowaddr): 250 docs of (tf=5, dl=5)
    //   + 250 filler docs of (dl=15) + 4,500 filler docs of (dl=10).
    // At N=10,000, df=500, avgdl=10.0:
    //   raw(tf=5, dl=5) = 0x40b755fa < raw(tf=8, dl=10) = 0x40b755fb,
    //   YET normalize_fts_score(raw * 0.8) collides to exact 0x4092ab2f!
    // Force overflow via reduced sidecar entry cap (64 < 250) so BOTH partitions
    // overflow and replay with reversed tie keys; if `Exclusive` or raw floor
    // dropped Part 1's colliding lower raw score, oracle parity would fail!
    let mut part0 = Vec::with_capacity(5000);
    for i in 0..250u64 {
        part0.push(SyntheticDoc {
            row_addr: 100_000 + i,
            doc_len: 10,
            terms: vec![("collide", 8)],
        });
    }
    for i in 250..5000u64 {
        part0.push(SyntheticDoc {
            row_addr: 100_000 + i,
            doc_len: 10,
            terms: vec![("pad", 1)],
        });
    }
    let mut part1 = Vec::with_capacity(5000);
    for i in 0..250u64 {
        part1.push(SyntheticDoc {
            row_addr: 249 - i, // smallest _rowaddr values (0..250), reversed in posting order
            doc_len: 5,
            terms: vec![("collide", 5)],
        });
    }
    for i in 250..500u64 {
        part1.push(SyntheticDoc {
            row_addr: 50_000 + i,
            doc_len: 15,
            terms: vec![("pad", 1)],
        });
    }
    for i in 500..5000u64 {
        part1.push(SyntheticDoc {
            row_addr: 50_000 + i,
            doc_len: 10,
            terms: vec![("pad", 1)],
        });
    }

    let storage = Arc::new(Storage::memory());
    let cache = Arc::new(LanceCache::no_cache());
    let store = Arc::new(LanceIndexStore::new(
        storage,
        lance_io::storage::Path::from("ld3078_boost_0_8_collision_replay"),
        cache.clone(),
    ));
    write_synthetic_partition(&store, 0, &part0).await;
    write_synthetic_partition(&store, 1, &part1).await;
    write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let memory = FtsSearchMemory::for_pool(&pool);
    let (actual, prepared, stats) = run_stored_ids_search_with_caps(
        &index,
        &["collide"],
        Operator::Or,
        K,
        BOOST,
        Some(pool.clone()),
        memory,
        Some((64, 2 << 20)),
    )
    .await
    .unwrap();
    let scorer = prepared.scorer();
    let qw = scorer.query_weight("collide");
    let raw_hi = qw * scorer.doc_weight(8, 10);
    let raw_lo = qw * scorer.doc_weight(5, 5);
    assert!(raw_lo < raw_hi, "expected distinct raw BM25 scores");
    assert_eq!(
        normalize_fts_score(raw_lo * BOOST).to_bits(),
        normalize_fts_score(raw_hi * BOOST).to_bits(),
        "expected exact boosted score collision at boost=0.8"
    );

    let expected = oracle_top_k(
        &[&part0, &part1],
        &["collide"],
        Operator::Or,
        K,
        BOOST,
        scorer,
    );
    assert_eq!(actual, expected);
    // All 20 winners MUST be Part 1's smaller _rowaddr (0..20) despite lower raw BM25 score!
    for (i, &(addr, _)) in actual.iter().enumerate() {
        assert_eq!(addr, i as u64);
    }
    assert_eq!(stats.replay_count, 2);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn obsolete_tier_64_term_order_invariance_avoids_spurious_byte_cap_replay() {
    const K: usize = 20;
    const NUM_TERMS: usize = 64;
    const LOW_WIDTH: usize = 63;
    const LOW_TIES: usize = 256;
    const HIGH_TIES: usize = 3_411;

    // 64 static term names. Low-tier docs match 63 terms while high-tier docs
    // match all 64 terms (mixed-width Case 3a slot reuse -> Case 3b sidecar
    // transfer triggered by 1 strictly better doc).
    let term_names: Vec<&'static str> = (0..NUM_TERMS)
        .map(|i| Box::leak(format!("t{i:02}").into_boxed_str()) as &'static str)
        .collect();
    let low_terms: Vec<(&'static str, u32)> =
        term_names[..LOW_WIDTH].iter().map(|&t| (t, 1)).collect();
    let high_terms: Vec<(&'static str, u32)> = term_names.iter().map(|&t| (t, 4)).collect();
    let winner_terms: Vec<(&'static str, u32)> = term_names.iter().map(|&t| (t, 8)).collect();

    // Partition A: 256 mixed-width 63-term low-score docs, then 3,411 equal 64-term
    // high-score ties, then 1 strictly higher 64-term winner (Case 3b).
    // Partition B: 20 equal 64-term high-score ties (total high ties = 3,431 <= 4,116).
    // With normalized slot capacities and compacted `drain_sidecar_entries`, BOTH
    // execution orders [A, B] and [B, A] MUST stay below the 2 MiB ByteCap with
    // `overflow_count == 0` and `replay_count == 0`!
    let mut part_a = Vec::with_capacity(LOW_TIES + HIGH_TIES + 1);
    for i in 0..LOW_TIES as u64 {
        part_a.push(SyntheticDoc {
            row_addr: 200_000 - i,
            doc_len: 500,
            terms: low_terms.clone(),
        });
    }
    for i in 0..HIGH_TIES as u64 {
        part_a.push(SyntheticDoc {
            row_addr: 100_000 - i,
            doc_len: 64,
            terms: high_terms.clone(),
        });
    }
    part_a.push(SyntheticDoc {
        row_addr: 10,
        doc_len: 64,
        terms: winner_terms,
    });
    let part_b: Vec<SyntheticDoc> = (0..K as u64)
        .map(|i| SyntheticDoc {
            row_addr: 50_000 - i,
            doc_len: 64,
            terms: high_terms.clone(),
        })
        .collect();

    for (label, order) in [
        ("A_then_B", [&part_a[..], &part_b[..]]),
        ("B_then_A", [&part_b[..], &part_a[..]]),
    ] {
        let storage = Arc::new(Storage::memory());
        let cache = Arc::new(LanceCache::no_cache());
        let store = Arc::new(LanceIndexStore::new(
            storage,
            lance_io::storage::Path::from(format!("ld3078_64term_order_{label}")),
            cache.clone(),
        ));
        write_synthetic_partition(&store, 0, order[0]).await;
        write_synthetic_partition(&store, 1, order[1]).await;
        write_test_metadata(&store, vec![0, 1], InvertedIndexParams::default()).await;

        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 << 20));
        let memory = FtsSearchMemory::for_pool(&pool);
        let (actual, prepared, stats) = run_stored_ids_search(
            &index,
            &term_names,
            Operator::Or,
            K,
            1.0,
            Some(pool.clone()),
            memory,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(&order, &term_names, Operator::Or, K, 1.0, prepared.scorer());
        assert_eq!(actual, expected, "parity failed for {label}");
        assert_eq!(
            stats.overflow_count, 0,
            "obsolete low tier MUST NOT force spurious ByteCap overflow for {label}"
        );
        assert_eq!(
            stats.replay_count, 0,
            "BOTH orders must succeed sparsely with 0 replays for {label}"
        );
        assert_eq!(pool.reserved(), 0);
    }
}

async fn build_cold_partition_index_on_storage(
    storage: Arc<Storage>,
    base_path: lance_io::storage::Path,
    cache: Arc<LanceCache>,
    format_version: Option<lance_file::version::ConcreteFileVersion>,
    docs: &[SyntheticDoc],
) -> (Arc<LanceIndexStore>, Arc<InvertedIndex>) {
    let store = Arc::new(match format_version {
        Some(version) => {
            LanceIndexStore::with_format_version(storage, base_path, cache.clone(), version)
        }
        None => LanceIndexStore::new(storage, base_path, cache.clone()),
    });
    write_synthetic_partition(&store, 0, docs).await;
    write_test_metadata(&store, vec![0], InvertedIndexParams::default()).await;
    let index = InvertedIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    (store, index)
}

async fn build_large_cold_partition_index_with_options(
    uri: &str,
    num_docs: usize,
    cache: Arc<LanceCache>,
    format_version: Option<lance_file::version::ConcreteFileVersion>,
    block_size: Option<usize>,
) -> (
    Arc<Storage>,
    Arc<LanceIndexStore>,
    Arc<InvertedIndex>,
    Vec<SyntheticDoc>,
) {
    let (storage, base_path) = match block_size {
        Some(block_size) => Storage::from_uri_and_params(
            Arc::new(lance_io::storage::StorageRegistry::default()),
            uri,
            &lance_io::storage::StorageParams {
                block_size: Some(block_size),
                ..Default::default()
            },
        )
        .await
        .unwrap(),
        None => Storage::from_uri(uri).await.unwrap(),
    };
    let docs: Vec<SyntheticDoc> = (0..num_docs as u64)
        .map(|i| SyntheticDoc {
            row_addr: (num_docs as u64 - 1 - i) * 3 + 7,
            doc_len: 10,
            terms: if i < 64 { vec![("q", 1)] } else { vec![] },
        })
        .collect();
    let (store, index) = build_cold_partition_index_on_storage(
        storage.clone(),
        base_path,
        cache,
        format_version,
        &docs,
    )
    .await;
    (storage, store, index, docs)
}

async fn build_large_cold_partition_index_with_version(
    uri: &str,
    num_docs: usize,
    cache: Arc<LanceCache>,
    format_version: Option<lance_file::version::ConcreteFileVersion>,
) -> (
    Arc<Storage>,
    Arc<LanceIndexStore>,
    Arc<InvertedIndex>,
    Vec<SyntheticDoc>,
) {
    build_large_cold_partition_index_with_options(uri, num_docs, cache, format_version, None).await
}

async fn build_large_cold_partition_index(
    uri: &str,
    num_docs: usize,
    cache: Arc<LanceCache>,
) -> (Arc<Storage>, Arc<InvertedIndex>, Vec<SyntheticDoc>) {
    let (storage, _store, index, docs) = build_large_cold_partition_index_with_version(
        uri,
        num_docs,
        cache,
        Some(lance_file::version::ConcreteFileVersion::V2_2),
    )
    .await;
    (storage, index, docs)
}

#[tokio::test]
async fn phase2b_cross_pool_cold_to_warm_race_charges_caller_pool_and_falls_back_to_sparse() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;

    // Large partition (> 262,144 docs -> ~2.4 MiB `_rowaddr` column).
    const N: usize = 300_000;
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 << 20),
    )));
    let (storage, index, docs) =
        build_large_cold_partition_index("memory://ld3078_cross_pool_warm_race", N, cache).await;
    let part_docs = index.partitions[0].docs.modern().unwrap();

    // Query A warms the resident VersionAddressProjection (~2.4 MiB) under Pool A
    // and keeps it pinned across Query B and Query C (simulating a cold-to-warm
    // race between Phase 1 and Phase 2B).
    let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let (warm_proj, warm_res) = part_docs
        .address_projection_for_search(Some(&pool_a), None)
        .await
        .unwrap();
    assert!(pool_a.reserved() >= N * 8);

    let sample_doc_ids: Vec<DocId> = (0..32u32).map(|i| DocId::new(i * 9000)).collect();
    let expected_addrs: Vec<u64> = sample_doc_ids
        .iter()
        .map(|d| docs[d.get() as usize].row_addr)
        .collect();

    // Query B arrives with a tight 512 KiB finite pool (cannot fit the 2.4 MiB
    // resident projection). Phase 2B MUST NOT bypass Pool B; it MUST catch the
    // budget refusal and fall back cleanly to sparse reads!
    let _ = storage.io_stats_incremental();
    let pool_b = Arc::new(PeakTrackingPool::new(512 << 10));
    let pool_b_dyn: Arc<dyn MemoryPool> = pool_b.clone();
    let addrs_b = part_docs
        .resolve_stored_ids_addresses_with_pool(&sample_doc_ids, Some(&pool_b_dyn), None)
        .await
        .unwrap();
    let io_b = storage.io_stats_incremental();
    assert_eq!(addrs_b, expected_addrs);
    assert!(
        pool_b.peak() <= 512 << 10,
        "tight caller pool B must never be bypassed (peak={})",
        pool_b.peak()
    );
    assert!(
        io_b.read_bytes > 0,
        "tight caller pool B must fall back to sparse reads rather than bypassing budget"
    );
    assert_eq!(pool_b.reserved(), 0);

    // Query C arrives with an ample 16 MiB finite pool. Phase 2B MUST charge
    // Pool C for the resident 8N projection (>= 2.4 MiB) and resolve with 0 I/O!
    let _ = storage.io_stats_incremental();
    let pool_c = Arc::new(PeakTrackingPool::new(16 << 20));
    let pool_c_dyn: Arc<dyn MemoryPool> = pool_c.clone();
    let addrs_c = part_docs
        .resolve_stored_ids_addresses_with_pool(&sample_doc_ids, Some(&pool_c_dyn), None)
        .await
        .unwrap();
    let io_c = storage.io_stats_incremental();
    assert_eq!(addrs_c, expected_addrs);
    assert!(
        pool_c.peak() >= N * 8,
        "ample caller pool C must be charged for the resident 8N projection (peak={}, expected >= {})",
        pool_c.peak(),
        N * 8
    );
    assert_eq!(
        io_c.read_bytes, 0,
        "ample caller pool C should reuse the resident projection with 0 I/O"
    );
    assert_eq!(pool_c.reserved(), 0);

    drop((warm_proj, warm_res));
    assert_eq!(pool_a.reserved(), 0);
}

#[tokio::test]
async fn phase1_warm_resident_cross_pool_tight_budget_falls_back_to_deferred_sparse() {
    use super::PeakTrackingPool;

    // Large partition (> 262,144 docs -> ~2.4 MiB `VersionAddressProjection`).
    // Query A warms and pins the resident projection under Pool A. Query B then
    // executes full `bm25_search_prepared_with_stable_row_ids(..., StoredIds, ...)`
    // under tighter finite pools (< 8N, and `< postings + lengths + 8N`). Phase 1
    // MUST NOT propagate `ResourcesExhausted` from `acquire_resident_address_projection`
    // — it must fall through cleanly into deferred Phase 1 -> Phase 2B sparse reads.
    const N: usize = 300_000;
    const K: usize = 10;
    let cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 << 20),
    )));
    let (storage, index, docs) =
        build_large_cold_partition_index("memory://ld3078_phase1_warm_cross_pool", N, cache).await;
    let part_docs = index.partitions[0].docs.modern().unwrap();

    // Pin the resident ~2.4 MiB VersionAddressProjection under Pool A BEFORE
    // running any search (so `DocRowIdChunkKey` is still cold for Pool B1).
    let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
    let (warm_proj, warm_res) = part_docs
        .address_projection_for_search(Some(&pool_a), None)
        .await
        .unwrap();
    assert!(pool_a.reserved() >= N * 8);

    // (a) Tight pool B1 = 1.8 MiB (< 8N = 2.4 MiB, plenty for 1.2 MiB lengths + postings + sparse):
    //     Phase 1 MUST treat `acquire_resident_address_projection`'s budget refusal
    //     as `None` and complete via deferred Phase 1 + Phase 2B sparse reads.
    let limit_b1 = 1_800 * 1024;
    let pool_b1 = Arc::new(PeakTrackingPool::new(limit_b1));
    let pool_b1_dyn: Arc<dyn MemoryPool> = pool_b1.clone();
    let mem_b1 = FtsSearchMemory::for_pool(&pool_b1_dyn);
    let _ = storage.io_stats_incremental();
    let (rows_b1, _, stats_b1) = run_stored_ids_search(
        &index,
        &["q"],
        Operator::Or,
        K,
        1.0,
        Some(pool_b1_dyn),
        mem_b1,
    )
    .await
    .unwrap();
    let io_b1 = storage.io_stats_incremental();
    assert_eq!(rows_b1.len(), K);
    assert!(
        pool_b1.peak() <= limit_b1,
        "Pool B1 peak {} exceeded limit {}",
        pool_b1.peak(),
        limit_b1
    );
    assert_eq!(pool_b1.reserved(), 0);
    assert!(
        stats_b1.max_in_flight_phase2_address_reads >= 1,
        "Pool B1 (< 8N) must defer Phase 1 and resolve via Phase 2B instead of failing on resident projection"
    );
    assert!(
        io_b1.read_bytes > 0,
        "Pool B1 must resolve surviving winners via sparse reads rather than bypassing budget"
    );

    // (b) Boundary pool B2: fits 8N alone (2.4 MiB) and fits postings + lengths + sparse,
    //     but does NOT fit `postings + lengths + 8N` simultaneously (~2.8 MiB).
    //     Loading `load_partition_scoring_inputs` before acquiring the resident projection
    //     ensures we fall through cleanly to deferred sparse resolution instead of failing.
    let limit_b2 = (N * 8) + (512 << 10);
    let pool_b2 = Arc::new(PeakTrackingPool::new(limit_b2));
    let pool_b2_dyn: Arc<dyn MemoryPool> = pool_b2.clone();
    let mem_b2 = FtsSearchMemory::for_pool(&pool_b2_dyn);
    let (rows_b2, _, _) = run_stored_ids_search(
        &index,
        &["q"],
        Operator::Or,
        K,
        1.0,
        Some(pool_b2_dyn),
        mem_b2,
    )
    .await
    .unwrap();
    assert_eq!(rows_b2, rows_b1);
    assert!(pool_b2.peak() <= limit_b2);
    assert_eq!(pool_b2.reserved(), 0);

    // (c) Ample pool C (32 MiB): acquires resident projection cleanly with 0 storage I/O.
    let pool_c = Arc::new(PeakTrackingPool::new(32 << 20));
    let pool_c_dyn: Arc<dyn MemoryPool> = pool_c.clone();
    let mem_c = FtsSearchMemory::for_pool(&pool_c_dyn);
    let _ = storage.io_stats_incremental();
    let (rows_c, _, _) = run_stored_ids_search(
        &index,
        &["q"],
        Operator::Or,
        K,
        1.0,
        Some(pool_c_dyn),
        mem_c,
    )
    .await
    .unwrap();
    let io_c = storage.io_stats_incremental();
    assert_eq!(rows_c, rows_b1);
    assert!(pool_c.peak() >= N * 8);
    assert_eq!(io_c.read_bytes, 0);
    assert_eq!(pool_c.reserved(), 0);

    // Exact parity vs unbounded oracle.
    let (oracle, _, _) = run_stored_ids_search(&index, &["q"], Operator::Or, K, 1.0, None, None)
        .await
        .unwrap();
    assert_eq!(rows_b1, oracle);

    drop((warm_proj, warm_res));
    assert_eq!(pool_a.reserved(), 0);
    let _ = docs;
}

#[tokio::test]
async fn sparse_chunk_cache_serves_warm_repeats_zero_io_and_coalesces_concurrent_queries() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;

    const N: usize = 300_000;
    let sample_doc_ids: Vec<DocId> = (0..24u32).map(|i| DocId::new(i * 12_000 + 7)).collect();

    // 1. Cold sparse read populates DocRowIdChunkKey on real Moka without
    //    loading full VersionAddressProjection, and warm repeat serves 0 B I/O!
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let (storage, index, docs) =
        build_large_cold_partition_index("memory://ld3078_sparse_chunk_warm_repeat", N, cache)
            .await;
    let expected_addrs: Vec<u64> = sample_doc_ids
        .iter()
        .map(|d| docs[d.get() as usize].row_addr)
        .collect();
    let part_docs = index.partitions[0].docs.modern().unwrap();

    let pool = Arc::new(PeakTrackingPool::new(16 << 20));
    let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
    let _ = storage.io_stats_incremental();
    let cold = part_docs
        .resolve_stored_ids_addresses_with_pool(&sample_doc_ids, Some(&pool_dyn), None)
        .await
        .unwrap();
    let io_cold = storage.io_stats_incremental();
    assert_eq!(cold, expected_addrs);
    assert!(
        io_cold.read_bytes > 0,
        "cold query should read sparse chunks"
    );
    assert!(
        !part_docs.projection_loaded(),
        "sparse chunk read must not load the full 8N VersionAddressProjection"
    );
    assert_eq!(pool.reserved(), 0);

    // Repeat #2 on the same Moka cache MUST hit DocRowIdChunkKey with 0 B I/O!
    let warm = part_docs
        .resolve_stored_ids_addresses_with_pool(&sample_doc_ids, Some(&pool_dyn), None)
        .await
        .unwrap();
    let io_warm = storage.io_stats_incremental();
    assert_eq!(warm, expected_addrs);
    assert_eq!(
        io_warm.read_bytes, 0,
        "warm repeat must serve cached DocRowIdChunkKey entries with 0 B I/O"
    );
    assert_eq!(
        io_warm.read_iops, 0,
        "warm repeat must issue 0 storage reads"
    );
    assert_eq!(pool.reserved(), 0);

    // 2. 4 genuinely overlapping concurrent cold callers on real Moka
    //    (`LanceCache::with_capacity`) MUST single-flight each chunk load so
    //    underlying `read_range` executes strictly once per unique chunk!
    //    (Pass `None` here because `DelayedIndexStore` is an opaque wrapped
    //    store whose finite-pool misses intentionally bypass chunk caching via
    //    the bounded singleton fallback; native finite-pool chunk caching is
    //    tested in (1) and `sparse_cached_v2_2_opaque_page_straddling_*`.)
    let conc_cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let (conc_storage, conc_base) = Storage::from_uri("memory://ld3078_sparse_chunk_moka_sf")
        .await
        .unwrap();
    let raw_store = Arc::new(LanceIndexStore::new(
        conc_storage.clone(),
        conc_base,
        conc_cache.clone(),
    ));
    write_synthetic_partition(&raw_store, 0, &docs).await;
    write_test_metadata(&raw_store, vec![0], InvertedIndexParams::default()).await;
    let read_range_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let delayed_store = DelayedIndexStore::with_read_range_delay(
        raw_store,
        Duration::from_millis(25),
        Arc::clone(&read_range_calls),
    );
    let conc_index = InvertedIndex::load(delayed_store, None, &conc_cache)
        .await
        .unwrap();
    read_range_calls.store(0, std::sync::atomic::Ordering::SeqCst);
    let conc_docs = conc_index.partitions[0].docs.modern().unwrap();
    let futs = (0..4)
        .map(|_| conc_docs.resolve_stored_ids_addresses_with_pool(&sample_doc_ids, None, None));
    let results = futures::future::try_join_all(futs).await.unwrap();
    for res in results {
        assert_eq!(res, expected_addrs);
    }
    assert_eq!(
        read_range_calls.load(std::sync::atomic::Ordering::SeqCst),
        sample_doc_ids.len(),
        "4 overlapping cold callers on Moka must single-flight strictly 1 read_range per unique chunk"
    );
    // Warm cache hits on an opaque wrapped store still succeed with 0 I/O under a finite pool.
    let conc_pool = Arc::new(PeakTrackingPool::new(32 << 20));
    let conc_pool_dyn: Arc<dyn MemoryPool> = conc_pool.clone();
    let _ = conc_storage.io_stats_incremental();
    let warm_opaque = conc_docs
        .resolve_stored_ids_addresses_with_pool(&sample_doc_ids, Some(&conc_pool_dyn), None)
        .await
        .unwrap();
    let warm_opaque_io = conc_storage.io_stats_incremental();
    assert_eq!(warm_opaque, expected_addrs);
    assert_eq!(warm_opaque_io.read_bytes, 0);
    assert_eq!(conc_pool.reserved(), 0);

    // 3. Disabled cache bypasses chunk caching cleanly with exact parity.
    let no_cache = Arc::new(LanceCache::no_cache());
    let (_no_cache_storage, no_cache_index, _) = build_large_cold_partition_index(
        "memory://ld3078_sparse_chunk_disabled_cache",
        N,
        no_cache,
    )
    .await;
    let no_cache_docs = no_cache_index.partitions[0].docs.modern().unwrap();
    let disabled = no_cache_docs
        .resolve_stored_ids_addresses_with_pool(&sample_doc_ids, Some(&pool_dyn), None)
        .await
        .unwrap();
    assert_eq!(disabled, expected_addrs);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn sparse_chunk_resolution_accounts_scattered_misses_and_enforces_tight_pool_limits() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;

    // 4,096 scattered misses across 4,096 distinct 256-row chunks (1,050,000 docs).
    const NUM_CHUNKS: usize = 4_096;
    const N: usize = NUM_CHUNKS * 256 + 1_024;
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let (_storage, index, docs) =
        build_large_cold_partition_index("memory://ld3078_scattered_4096_tight_pool", N, cache)
            .await;
    let part_docs = index.partitions[0].docs.modern().unwrap();
    let scattered_ids: Vec<DocId> = (0..NUM_CHUNKS as u32)
        .map(|chunk| DocId::new(chunk * 256 + 3))
        .collect();
    let expected: Vec<u64> = scattered_ids
        .iter()
        .map(|d| docs[d.get() as usize].row_addr)
        .collect();

    // Independently derived minimum simultaneously live workspace during
    // crossover estimation for 4,096 scattered distinct-chunk misses:
    // base buffers (unique_sorted + caller_to_unique + unique_resolved
    // + missed_groups + missed_exact_ranges) plus native reader estimator
    // vectors (`Vec<Range<u64>>` + `overlapping: Vec<(f64, f64)>` + `loaded: Vec<(f64, f64)>`).
    let independent_min_workspace = NUM_CHUNKS
        * (std::mem::size_of::<usize>() * 2
            + std::mem::size_of::<u64>()
            + std::mem::size_of::<(u32, std::ops::Range<usize>)>()
            + std::mem::size_of::<std::ops::Range<usize>>()
            + std::mem::size_of::<std::ops::Range<u64>>()
            + std::mem::size_of::<(f64, f64)>() * 2);
    let expected_scratch = PartitionDocuments::sparse_address_scratch_bytes(NUM_CHUNKS, true);
    assert!(
        expected_scratch >= independent_min_workspace,
        "reserved scratch ({expected_scratch}) must cover independently derived live workspace ({independent_min_workspace})"
    );
    // Single-candidate crossover must cover Rust's 4-element minimum Vec initial
    // capacity for filtered `overlapping: Vec<(f64, f64)>` (65+16+64+16 = 161 B).
    assert!(
        PartitionDocuments::sparse_address_scratch_bytes(1, true) >= 160,
        "1-candidate crossover reservation must cover 4-element Vec initial capacity"
    );

    // (a) Regression boundary: a 320 KiB budget (which covers base buffers +
    //     only the first estimator Vec<Range<u64>>, omitting `overlapping` +
    //     `loaded`) MUST refuse cleanly before crossover estimation runs!
    let r10_boundary_pool = Arc::new(PeakTrackingPool::new(320 << 10));
    let r10_boundary_dyn: Arc<dyn MemoryPool> = r10_boundary_pool.clone();
    let err = part_docs
        .resolve_stored_ids_addresses_with_pool(&scattered_ids, Some(&r10_boundary_dyn), None)
        .await
        .unwrap_err();
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "320 KiB budget below estimator workspace must refuse, got: {err:?}"
    );
    assert_eq!(r10_boundary_pool.reserved(), 0);

    // (b) Sub-scratch budget MUST refuse before allocating scratch and release cleanly.
    let sub_scratch = Arc::new(PeakTrackingPool::new(expected_scratch - 1));
    let sub_scratch_dyn: Arc<dyn MemoryPool> = sub_scratch.clone();
    let err = part_docs
        .resolve_stored_ids_addresses_with_pool(&scattered_ids, Some(&sub_scratch_dyn), None)
        .await
        .unwrap_err();
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "expected budget refusal below scratch requirement, got: {err:?}"
    );
    assert_eq!(sub_scratch.reserved(), 0);

    // (c) Budget covering scratch + 4 KiB (below file metadata + single-chunk
    //     admitted decode) MUST refuse cleanly rather than bypass pool!
    let sub_decode = Arc::new(PeakTrackingPool::new(expected_scratch + 4_096));
    let sub_decode_dyn: Arc<dyn MemoryPool> = sub_decode.clone();
    let err = part_docs
        .resolve_stored_ids_addresses_with_pool(&scattered_ids, Some(&sub_decode_dyn), None)
        .await
        .unwrap_err();
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "expected budget refusal when admitted decode does not fit, got: {err:?}"
    );
    assert_eq!(sub_decode.reserved(), 0);

    // (d) Tight budget covering scratch + 128 KiB (well below full 8N
    //     projection ~8.4 MiB) MUST adaptively degrade chunk concurrency to 1,
    //     stay strictly within limit, avoid full 8N projection, and release all
    //     reservations (proving Moka chunk entries do not leak leases)!
    let tight_limit = expected_scratch + (128 << 10);
    let tight_pool = Arc::new(PeakTrackingPool::new(tight_limit));
    let tight_pool_dyn: Arc<dyn MemoryPool> = tight_pool.clone();
    let actual = part_docs
        .resolve_stored_ids_addresses_with_pool(&scattered_ids, Some(&tight_pool_dyn), None)
        .await
        .unwrap();
    assert_eq!(actual, expected);
    assert!(!part_docs.projection_loaded());
    assert!(tight_pool.peak() > expected_scratch);
    assert!(
        tight_pool.peak() <= tight_limit,
        "peak admission ({}) must stay within tight limit ({tight_limit})",
        tight_pool.peak()
    );
    assert_eq!(tight_pool.reserved(), 0);
}

#[tokio::test]
async fn resolve_document_keys_enforces_caller_pool_during_cold_chunk_loading() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;

    const N: usize = 300_000;
    const NUM_DOCS: usize = 64;
    let cache = Arc::new(LanceCache::with_capacity(64 << 20));
    let (_storage, index, docs) =
        build_large_cold_partition_index("memory://ld3078_attempt1_resolve_keys_pool", N, cache)
            .await;
    let part_docs = index.partitions[0].docs.modern().unwrap();
    let doc_ids: Vec<DocId> = (0..NUM_DOCS as u32)
        .map(|i| DocId::new(i * 4_096 + 5))
        .collect();
    let expected: Vec<(u64, Vec<u32>)> = doc_ids
        .iter()
        .map(|d| (docs[d.get() as usize].row_addr, Vec::new()))
        .collect();

    let expected_scratch = PartitionDocuments::sparse_address_scratch_bytes(NUM_DOCS, false);

    // (a) Tight pool smaller than scratch + admitted decode refuses cold chunk
    //     loading during Attempt 1 / ordinary deferred `resolve_document_keys`.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(expected_scratch + 4_096));
    let tiny_mem = FtsSearchMemory::for_pool(&tiny_pool).unwrap();
    let err = part_docs
        .resolve_document_keys(&doc_ids, Some(tiny_mem.pool()), None)
        .await
        .unwrap_err();
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "Attempt 1 resolve_document_keys must enforce caller pool during cold chunk loading, got: {err:?}"
    );
    assert_eq!(tiny_pool.reserved(), 0);

    // (b) Tight pool fitting scratch + admitted chunk decode succeeds within
    //     limit, avoids full 8N projection, and releases all reservations.
    let tight_limit = expected_scratch + (128 << 10);
    let tight_tracker = Arc::new(PeakTrackingPool::new(tight_limit));
    let tight_pool: Arc<dyn MemoryPool> = tight_tracker.clone();
    let tight_mem = FtsSearchMemory::for_pool(&tight_pool).unwrap();
    let actual = part_docs
        .resolve_document_keys(&doc_ids, Some(tight_mem.pool()), None)
        .await
        .unwrap();
    assert_eq!(actual, expected);
    assert!(!part_docs.projection_loaded());
    assert!(tight_tracker.peak() > expected_scratch);
    assert!(tight_tracker.peak() <= tight_limit);
    assert_eq!(tight_pool.reserved(), 0);
}

#[tokio::test]
async fn sparse_uncached_v2_2_miniblock_batches_respect_tight_72kib_pool_and_verify_v2_2() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;
    use crate::scalar::lance_format::opened_index_file_version;
    use lance_file::version::ConcreteFileVersion;

    // Physical V2_2 partition with caching disabled (`LanceCache::no_cache()`)
    // and 512 singleton ranges selecting distinct 1,024-row miniblocks via
    // `resolve_document_keys` (`allow_full_crossover=false`).
    const NUM_MINIBLOCKS: usize = 512;
    const MINIBLOCK_STRIDE: usize =
        lance_encoding::encodings::physical::bitpacking::ELEMS_PER_CHUNK as usize;
    const N: usize = NUM_MINIBLOCKS * MINIBLOCK_STRIDE + MINIBLOCK_STRIDE;
    let no_cache = Arc::new(LanceCache::no_cache());
    let (_storage, store, index, docs) = build_large_cold_partition_index_with_version(
        "memory://ld3078_uncached_v22_512_miniblocks",
        N,
        no_cache,
        Some(ConcreteFileVersion::V2_2),
    )
    .await;
    let part_docs = index.partitions[0].docs.modern().unwrap();
    let singleton_ids: Vec<DocId> = (0..NUM_MINIBLOCKS as u32)
        .map(|mb| DocId::new(mb * (MINIBLOCK_STRIDE as u32) + 7))
        .collect();
    let expected: Vec<(u64, Vec<u32>)> = singleton_ids
        .iter()
        .map(|d| (docs[d.get() as usize].row_addr, Vec::new()))
        .collect();

    // Independently derived minimum workspace for:
    // - Base scratch across 512 candidates (64 B/cand = 32 KiB)
    // - 1 single-range miniblock decode (8 B row + 8 KiB bitpacking scratch
    //   + 56 B reader vectors + 568 B MiniBlockDecoder deques + MAX_MINIBLOCK_BYTES)
    let independent_scratch = NUM_MINIBLOCKS
        * (std::mem::size_of::<usize>() * 2
            + std::mem::size_of::<u64>()
            + std::mem::size_of::<(u32, std::ops::Range<usize>)>()
            + std::mem::size_of::<std::ops::Range<usize>>());
    let independent_one_range_min = std::mem::size_of::<u64>()
        + MINIBLOCK_STRIDE * std::mem::size_of::<u64>()
        + std::mem::size_of::<usize>()
        + std::mem::size_of::<std::ops::Range<u64>>() * 3
        + lance_encoding::encodings::logical::primitive::miniblock::MAX_MINIBLOCK_BYTES as usize;

    // (a) Tight budget below `scratch + 1 single-range miniblock decode` MUST
    //     refuse cleanly rather than issuing an unbudgeted v2.2 read!
    let below_one_range: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(independent_scratch + 8_192));
    let below_mem = FtsSearchMemory::for_pool(&below_one_range).unwrap();
    let err = part_docs
        .resolve_document_keys(&singleton_ids, Some(below_mem.pool()), None)
        .await
        .unwrap_err();
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "budget below scratch + 1 v2.2 miniblock decode must refuse, got: {err:?}"
    );
    assert_eq!(below_one_range.reserved(), 0);

    // (b) Tight 112 KiB finite pool (strictly below an unbounded 512-miniblock
    //     `MiniBlockDecoder::drain` workspace of >= 92 KiB + 4 MiB compressed
    //     chunks, while covering 32 KiB scratch + admitted file metadata +
    //     Pass-2 single-miniblock decode) MUST adaptively batch reads, stay
    //     <= 112 KiB peak, verify physical V2_2, and release all memory!
    let tight_112k_tracker = Arc::new(PeakTrackingPool::new(112 << 10));
    let tight_112k_pool: Arc<dyn MemoryPool> = tight_112k_tracker.clone();
    let tight_112k_mem = FtsSearchMemory::for_pool(&tight_112k_pool).unwrap();
    let actual = part_docs
        .resolve_document_keys(&singleton_ids, Some(tight_112k_mem.pool()), None)
        .await
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        opened_index_file_version(store.as_ref(), "part_0_docs.lance"),
        Some(ConcreteFileVersion::V2_2),
        "test fixture MUST physically write and open a V2_2 docs.lance file"
    );
    assert!(!part_docs.projection_loaded());
    assert!(
        tight_112k_tracker.peak() <= 112 << 10,
        "peak ({}) must stay within 112 KiB pool limit",
        tight_112k_tracker.peak()
    );
    assert!(
        tight_112k_tracker.peak() >= independent_scratch + independent_one_range_min,
        "peak ({}) must account for scratch + at least one v2.2 miniblock batch ({})",
        tight_112k_tracker.peak(),
        independent_scratch + independent_one_range_min
    );
    assert_eq!(tight_112k_pool.reserved(), 0);
}

#[tokio::test]
async fn sparse_uncached_v2_2_separated_miniblocks_bound_coalesced_physical_reads_under_finite_pool()
 {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;
    use crate::scalar::lance_format::opened_index_file_version;
    use lance_file::version::ConcreteFileVersion;

    // Cloud-sized 64 KiB block_size store + physical V2_2 21-bit inline-bitpacked
    // `_rowaddr` page (`N = 360_000` -> max row_addr = 1,080,004 in [2^20, 2^21),
    // ~2,688 B/miniblock, page ~945 KiB >> 64 KiB so SmallReader is NOT used)
    // with caching disabled and `allow_full_crossover = false`.
    const CLOUD_BLOCK_SIZE: usize = 64 * 1024;
    const MINIBLOCK_STRIDE: usize =
        lance_encoding::encodings::physical::bitpacking::ELEMS_PER_CHUNK as usize;
    const N: usize = 360_000;
    let no_cache = Arc::new(LanceCache::no_cache());
    let (storage, store, index, docs) = build_large_cold_partition_index_with_options(
        "memory://ld3078_v22_separated_miniblocks_coalesce_64k",
        N,
        no_cache,
        Some(ConcreteFileVersion::V2_2),
        Some(CLOUD_BLOCK_SIZE),
    )
    .await;
    assert_eq!(storage.block_size(), CLOUD_BLOCK_SIZE);
    let part_docs = index.partitions[0].docs.modern().unwrap();

    // Two singleton selections 16 miniblocks apart (~40 KiB gap < 64 KiB cloud
    // block size -> coalesced physical read is ~46 KiB, exceeding a 26 KiB pool).
    let separated_ids = vec![
        DocId::new(7),
        DocId::new((16 * MINIBLOCK_STRIDE + 7) as u32),
    ];
    let expected: Vec<(u64, Vec<u32>)> = separated_ids
        .iter()
        .map(|d| (docs[d.get() as usize].row_addr, Vec::new()))
        .collect();

    // Measure baseline open-only physical I/O on `part_0_docs.lance` so we can
    // inspect exact data-phase physical read bytes & IOPs separately from footer open.
    let _ = storage.io_stats_incremental();
    let _open_probe = store.open_index_file("part_0_docs.lance").await.unwrap();
    let open_stats = storage.io_stats_incremental();
    assert_eq!(
        opened_index_file_version(store.as_ref(), "part_0_docs.lance"),
        Some(ConcreteFileVersion::V2_2),
        "test fixture MUST physically write and open a V2_2 docs.lance file"
    );

    // (a) Control: unbounded read with default 64 KiB coalescing MUST merge both
    //     miniblocks into ONE coalesced physical data read exceeding 26 KiB (~46 KiB),
    //     proving the fixture reproduces the exact coalesced-read hazard.
    let _ = storage.io_stats_incremental();
    let unbounded = part_docs
        .resolve_document_keys(&separated_ids, None, None)
        .await
        .unwrap();
    let unbounded_stats = storage.io_stats_incremental();
    assert_eq!(unbounded, expected);
    let coalesced_data_bytes = unbounded_stats
        .read_bytes
        .saturating_sub(open_stats.read_bytes);
    let coalesced_data_iops = unbounded_stats
        .read_iops
        .saturating_sub(open_stats.read_iops);
    assert_eq!(
        coalesced_data_iops, 2,
        "default 64 KiB coalescing control must issue 1 chunk-metadata read + 1 coalesced miniblock data read"
    );
    assert!(
        coalesced_data_bytes > 26 * 1024,
        "default coalesced physical data read ({coalesced_data_bytes} B) must exceed 26 KiB"
    );

    // (b) Ample finite pool (256 KiB >= metadata + Pass-2 decode + 2*46 KiB
    //     coalesced I/O) charges the coalesced physical read via
    //     `FileScheduler::submit_admitted_request` and preserves 1-IOP data coalescing.
    let ample_tracker = Arc::new(PeakTrackingPool::new(256 << 10));
    let ample_pool: Arc<dyn MemoryPool> = ample_tracker.clone();
    let ample_mem = FtsSearchMemory::for_pool(&ample_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let ample_actual = part_docs
        .resolve_document_keys(&separated_ids, Some(ample_mem.pool()), None)
        .await
        .unwrap();
    let ample_stats = storage.io_stats_incremental();
    assert_eq!(ample_actual, expected);
    assert!(
        ample_stats.read_bytes > 26 * 1024,
        "ample finite pool should allow the coalesced physical read (> 26 KiB, got {} B)",
        ample_stats.read_bytes
    );
    assert!(
        ample_tracker.peak() >= ample_stats.read_bytes as usize,
        "ample finite pool peak ({}) must cover actual coalesced physical read ({})",
        ample_tracker.peak(),
        ample_stats.read_bytes
    );
    assert!(ample_tracker.peak() <= 256 << 10);
    assert_eq!(ample_pool.reserved(), 0);

    // (c) Tight 96 KiB finite pool (strictly below `submit_admitted_request`'s
    //     ~145 KiB coalesced admission for the 46 KiB merged read, above
    //     uncoalesced 2-miniblock admission): MUST refuse the coalesced read
    //     BEFORE I/O, disable inter-range coalescing (`with_coalesce_gap(0)`),
    //     keep every individual data-phase GET strictly <= MAX_MINIBLOCK_BYTES,
    //     stay <= 96 KiB peak, and release all reservations!
    let tight_96k_tracker = Arc::new(PeakTrackingPool::new(96 << 10));
    let tight_96k_pool: Arc<dyn MemoryPool> = tight_96k_tracker.clone();
    let tight_96k_mem = FtsSearchMemory::for_pool(&tight_96k_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let tight_actual = part_docs
        .resolve_document_keys(&separated_ids, Some(tight_96k_mem.pool()), None)
        .await
        .unwrap();
    let tight_stats = storage.io_stats_incremental();
    assert_eq!(tight_actual, expected);
    let tight_max_get = tight_stats
        .requests
        .iter()
        .filter_map(|req| req.range.as_ref().map(|r| r.end - r.start))
        .max()
        .unwrap_or(0);
    assert!(
        tight_max_get
            <= lance_encoding::encodings::logical::primitive::miniblock::MAX_MINIBLOCK_BYTES,
        "tight 96 KiB pool must disable coalescing so every physical GET ({tight_max_get} B) stays <= MAX_MINIBLOCK_BYTES"
    );
    assert!(
        tight_96k_tracker.peak() <= 96 << 10,
        "tight pool peak ({}) must stay within 96 KiB limit",
        tight_96k_tracker.peak()
    );
    assert_eq!(tight_96k_pool.reserved(), 0);

    // (d) Sub-single-miniblock pool (12 KiB) MUST refuse before issuing data reads.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(12 << 10));
    let tiny_mem = FtsSearchMemory::for_pool(&tiny_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let err = part_docs
        .resolve_document_keys(&separated_ids, Some(tiny_mem.pool()), None)
        .await
        .unwrap_err();
    let tiny_stats = storage.io_stats_incremental();
    assert!(
        FtsSearchMemory::is_budget_error(&err),
        "12 KiB pool below single miniblock decode must refuse, got: {err:?}"
    );
    assert!(
        tiny_stats.read_bytes <= open_stats.read_bytes,
        "refused read must not issue any data-phase physical reads (got {} B vs open {} B)",
        tiny_stats.read_bytes,
        open_stats.read_bytes
    );
    assert_eq!(tiny_pool.reserved(), 0);
}

#[tokio::test]
async fn sparse_uncached_v2_2_cloud_burst_coalescing_bounded_under_finite_pool() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;
    use crate::scalar::lance_format::opened_index_file_version;
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{BackendConfig, StorageParams, StorageProvider, StorageRegistry};

    // Cloud-scheme `s3://` store backed by InMemory with implicit 64 KiB block
    // size (`has_explicit_block_size = false`), standard buffered scheduler
    // (`prefers_lite_scheduler = false`), and `io_parallelism = 1` so secondary
    // 256 KiB cloud burst coalescing is eligible whenever an unbudgeted read
    // issues > 4 waves (`4 * 1 = 4` reads).
    const CLOUD_BLOCK_SIZE: usize = 64 * 1024;
    const MINIBLOCK_STRIDE: usize =
        lance_encoding::encodings::physical::bitpacking::ELEMS_PER_CHUNK as usize;
    const NUM_MINIBLOCKS: usize = 770;
    const N: usize = NUM_MINIBLOCKS * MINIBLOCK_STRIDE;

    #[derive(Debug)]
    struct ImplicitCloudBurstProvider;

    #[async_trait::async_trait]
    impl StorageProvider for ImplicitCloudBurstProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = MemoryStoreProvider
                .new_backend(base_path, params)
                .await?
                .with_prefers_lite_scheduler(false);
            config.scheme = "s3".to_string();
            config.is_local = false;
            config.is_remote = true;
            config.block_size = CLOUD_BLOCK_SIZE;
            config.io_parallelism = 1;
            Ok(config)
        }
    }

    let registry = Arc::new(StorageRegistry::default());
    registry.insert("s3", Arc::new(ImplicitCloudBurstProvider));
    let (storage, base_path) = Storage::from_uri_and_params(
        registry,
        "s3://ld3078-v22-cloud-burst-coalesce/",
        &StorageParams::default(),
    )
    .await
    .unwrap();
    assert!(storage.is_cloud());
    assert_eq!(storage.block_size(), CLOUD_BLOCK_SIZE);
    assert_eq!(storage.io_parallelism(), 1);

    // 33-bit inline-bitpacked `_rowaddr` values (~4,224 B/miniblock).
    let docs: Vec<SyntheticDoc> = (0..N as u64)
        .map(|i| SyntheticDoc {
            row_addr: ((i & 1) << 32) + i * 3 + 7,
            doc_len: 10,
            terms: if i < 64 { vec![("q", 1)] } else { vec![] },
        })
        .collect();
    let (store, index) = build_cold_partition_index_on_storage(
        storage.clone(),
        base_path,
        Arc::new(LanceCache::no_cache()),
        Some(ConcreteFileVersion::V2_2),
        &docs,
    )
    .await;
    let part_docs = index.partitions[0].docs.modern().unwrap();

    // 24 singleton DocIds at miniblock indices `207*g + 62*p + d` (`g=0..4`,
    // `p=0..3`, `d in {0, 15}`):
    // - Within each `(g, p)` pair (`d=0` vs `d=15`): ~59 KiB gap <= 64 KiB ->
    //   ordinary 64 KiB coalescing yields 12 reads (~814 KiB total).
    // - Across `p=0,1,2` inside each group `g`: ~194 KiB gap in (64 KiB, 256 KiB]
    //   -> secondary cloud burst coalescing merges 12 reads into 4 (~2.37 MiB > 2 MiB).
    let mut burst_ids = Vec::with_capacity(24);
    for g in 0..4usize {
        for p in 0..3usize {
            for d in [0usize, 15usize] {
                let mb = 207 * g + 62 * p + d;
                burst_ids.push(DocId::new((mb * MINIBLOCK_STRIDE + 7) as u32));
            }
        }
    }
    let expected: Vec<(u64, Vec<u32>)> = burst_ids
        .iter()
        .map(|d| (docs[d.get() as usize].row_addr, Vec::new()))
        .collect();

    let _ = storage.io_stats_incremental();
    let _open_probe = store.open_index_file("part_0_docs.lance").await.unwrap();
    let open_stats = storage.io_stats_incremental();
    assert_eq!(
        opened_index_file_version(store.as_ref(), "part_0_docs.lance"),
        Some(ConcreteFileVersion::V2_2),
        "cloud burst fixture MUST physically write and open a V2_2 docs.lance file"
    );

    // (a) Unbounded control: implicit cloud burst coalescing merges the 12
    //     ordinary 64 KiB reads into 4 burst reads totaling > 2 MiB.
    let _ = storage.io_stats_incremental();
    let unbounded = part_docs
        .resolve_document_keys(&burst_ids, None, None)
        .await
        .unwrap();
    let unbounded_stats = storage.io_stats_incremental();
    assert_eq!(unbounded, expected);
    let burst_data_bytes = unbounded_stats
        .read_bytes
        .saturating_sub(open_stats.read_bytes);
    let burst_data_iops = unbounded_stats
        .read_iops
        .saturating_sub(open_stats.read_iops);
    assert!(
        burst_data_bytes > 2 << 20,
        "unbounded cloud burst control ({burst_data_bytes} B, {burst_data_iops} data IOPs) must exceed 2 MiB"
    );
    assert!(
        burst_data_iops <= 6,
        "unbounded cloud burst control must merge 12 ordinary reads into ~4 burst reads (+ chunk-meta), got {burst_data_iops} data IOPs"
    );

    // (b) Finite 2 MiB pool: `FileScheduler::submit_admitted_request` computes
    //     exact coalesced physical I/O (including 256 KiB cloud burst) and
    //     refuses the > 4.7 MiB burst admission BEFORE sending I/O; adaptive
    //     batch splitting preserves ordinary 64 KiB S3 coalescing (~817 KiB
    //     total, 3x below the 2.37 MiB cloud burst), keeping peak <= 2 MiB
    //     and releasing all memory!
    let finite_2m_tracker = Arc::new(PeakTrackingPool::new(2 << 20));
    let finite_2m_pool: Arc<dyn MemoryPool> = finite_2m_tracker.clone();
    let finite_2m_mem = FtsSearchMemory::for_pool(&finite_2m_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let finite_actual = part_docs
        .resolve_document_keys(&burst_ids, Some(finite_2m_mem.pool()), None)
        .await
        .unwrap();
    let finite_stats = storage.io_stats_incremental();
    assert_eq!(finite_actual, expected);
    assert!(
        finite_stats.read_bytes < (1 << 20),
        "finite 2 MiB pool must refuse unbudgeted cloud burst before I/O (< 1 MiB, got {} B vs control {burst_data_bytes} B)",
        finite_stats.read_bytes
    );
    assert!(
        finite_2m_tracker.peak() <= 2 << 20,
        "finite pool peak ({}) must stay within 2 MiB limit",
        finite_2m_tracker.peak()
    );
    assert_eq!(finite_2m_pool.reserved(), 0);

    // (c) Wrapped / opaque `IndexStore` (`DelayedIndexStore`) cannot bind the
    //     caller's `PayloadReadBudget`: under a finite pool it MUST fail closed
    //     (`Error::Backpressure`) with 0 physical bytes read and 0 leaked memory!
    let wrapped_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let wrapped_store = DelayedIndexStore::with_read_range_delay(
        store.clone(),
        Duration::ZERO,
        Arc::clone(&wrapped_calls),
    );
    let wrapped_index = InvertedIndex::load(wrapped_store, None, &Arc::new(LanceCache::no_cache()))
        .await
        .unwrap();
    let wrapped_docs = wrapped_index.partitions[0].docs.modern().unwrap();
    let wrapped_tracker = Arc::new(PeakTrackingPool::new(2 << 20));
    let wrapped_pool: Arc<dyn MemoryPool> = wrapped_tracker.clone();
    let wrapped_mem = FtsSearchMemory::for_pool(&wrapped_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let wrapped_err = wrapped_docs
        .resolve_document_keys(&burst_ids, Some(wrapped_mem.pool()), None)
        .await
        .unwrap_err();
    let wrapped_stats = storage.io_stats_incremental();
    assert!(
        FtsSearchMemory::is_budget_error(&wrapped_err),
        "opaque wrapped IndexStore under finite pool must fail closed with budget error, got: {wrapped_err:?}"
    );
    assert_eq!(
        wrapped_stats.read_bytes, 0,
        "fail-closed opaque store must issue 0 physical bytes"
    );
    assert_eq!(wrapped_pool.reserved(), 0);
}

#[tokio::test]
async fn sparse_cached_v2_2_opaque_page_straddling_large_block_size_bounded_under_finite_pool() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;
    use crate::scalar::lance_format::opened_index_file_version;
    use lance_file::version::ConcreteFileVersion;
    use lance_file::writer::FileWriterOptions;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{BackendConfig, StorageParams, StorageProvider, StorageRegistry};

    // Configure a 1 MiB block size with the standard buffered scheduler so
    // ordinary coalescing merges cold page initialization/data ranges up to
    // 1 MiB apart across a page boundary. Use 4 pages of 65,664 rows
    // (262,656 > SPARSE_ADDRESS_MIN_PARTITION_DOCS = 262,144) so sparse
    // chunk-cached resolution is active while chunk 256 (`65,536..65,792`)
    // straddles Page 0 and Page 1 (~525 KiB apart).
    const LARGE_BLOCK_SIZE: usize = 1 << 20;
    const PAGE_ROWS: usize = 256 * 256 + 128; // 65,664 rows (~525 KiB per 64-bit `_rowaddr` page)
    const NUM_PAGES: usize = 4;
    const N: usize = PAGE_ROWS * NUM_PAGES;

    #[derive(Debug)]
    struct LargeBlockBufferedProvider;

    #[async_trait::async_trait]
    impl StorageProvider for LargeBlockBufferedProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = MemoryStoreProvider
                .new_backend(base_path, params)
                .await?
                .with_prefers_lite_scheduler(false);
            config.block_size = LARGE_BLOCK_SIZE;
            config.io_parallelism = 4;
            Ok(config)
        }
    }

    let registry = Arc::new(StorageRegistry::default());
    registry.insert("memory", Arc::new(LargeBlockBufferedProvider));
    let (storage, base_path) = Storage::from_uri_and_params(
        registry,
        "memory://ld3078-v22-cached-page-straddle/",
        &StorageParams::default(),
    )
    .await
    .unwrap();
    assert_eq!(storage.block_size(), LARGE_BLOCK_SIZE);

    // 64-bit `_rowaddr` values (~8 B/row -> Page 0 is ~525 KiB > 512 KiB,
    // separating Page 0 and Page 1 metadata/data buffers by > 400 KiB).
    let docs: Vec<SyntheticDoc> = (0..N as u64)
        .map(|i| SyntheticDoc {
            row_addr: (1u64 << 63) + ((N as u64 - 1 - i) * 3 + 7),
            doc_len: 10,
            terms: if i < 64 { vec![("q", 1)] } else { vec![] },
        })
        .collect();
    let (store, _initial_index) = build_cold_partition_index_on_storage(
        storage.clone(),
        base_path.clone(),
        Arc::new(LanceCache::no_cache()),
        Some(ConcreteFileVersion::V2_2),
        &docs,
    )
    .await;

    // Rewrite `part_0_docs.lance` with the exact same schema/metadata and a
    // 1 MiB aggregate `data_cache_bytes` (512 KiB per field across `_rowaddr`
    // and `num_tokens`) so each `PAGE_ROWS` (65,664) batch flushes as its own
    // page (~525 KiB apart) and chunk 256 (`65,536..65,792`) physically
    // straddles Page 0 and Page 1.
    let orig_reader = store.open_index_file("part_0_docs.lance").await.unwrap();
    let lance_schema = orig_reader.schema().clone();
    let full_batch = orig_reader.read_range(0..N, None).await.unwrap();
    drop(orig_reader);

    let docs_path = base_path.child("part_0_docs.lance");
    let writer_obj = storage.create(&docs_path).await.unwrap();
    let mut file_writer = lance_file::versions::create_writer(
        ConcreteFileVersion::V2_2,
        writer_obj,
        lance_schema,
        FileWriterOptions {
            data_cache_bytes: Some(1024 * 1024),
            ..Default::default()
        },
    )
    .unwrap();
    for page_idx in 0..NUM_PAGES {
        file_writer.prepare_for_flush();
        file_writer
            .write_batch(&full_batch.slice(page_idx * PAGE_ROWS, PAGE_ROWS))
            .await
            .unwrap();
    }
    file_writer.finish().await.unwrap();

    // Two DocIds inside chunk 256 (`65,536..65,792`), straddling `PAGE_ROWS` (65,664).
    let straddle_ids = vec![DocId::new(65_600), DocId::new(65_700)];
    let expected: Vec<(u64, Vec<u32>)> = straddle_ids
        .iter()
        .map(|d| (docs[d.get() as usize].row_addr, Vec::new()))
        .collect();
    let docs_file_size = storage.size(&docs_path).await.unwrap();
    let non_footer_io = |stats: &lance_io::utils::tracking_store::IoStats| -> (u64, u64) {
        let mut total = 0u64;
        let mut max_get = 0u64;
        for req in &stats.requests {
            if let Some(r) = &req.range
                && r.end < docs_file_size
            {
                let len = r.end - r.start;
                total = total.saturating_add(len);
                max_get = max_get.max(len);
            }
        }
        (total, max_get)
    };

    assert_eq!(
        opened_index_file_version(store.as_ref(), "part_0_docs.lance"),
        Some(ConcreteFileVersion::V2_2),
        "page-straddling fixture MUST physically open as V2_2"
    );

    let load_cached_index = |opaque: bool| {
        let storage = storage.clone();
        let base_path = base_path.clone();
        async move {
            let cache = Arc::new(LanceCache::with_capacity(64 << 20));
            let inner = Arc::new(LanceIndexStore::with_format_version(
                storage,
                base_path,
                cache.clone(),
                ConcreteFileVersion::V2_2,
            ));
            let store: Arc<dyn crate::scalar::IndexStore> = if opaque {
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                DelayedIndexStore::with_read_range_delay(inner, Duration::ZERO, calls)
            } else {
                inner
            };
            InvertedIndex::load(store, None, &cache).await.unwrap()
        }
    };

    // (a) Unbounded cache-enabled control: reading chunk 256 (`65,536..65,792`)
    //     submits Page 0 and Page 1 cold initialization/data ranges together;
    //     with 1 MiB block_size, ordinary coalescing merges them across the
    //     > 400 KiB gap into a physical GET exceeding a 320 KiB pool!
    let unbounded_index = load_cached_index(false).await;
    let unbounded_docs = unbounded_index.partitions[0].docs.modern().unwrap();
    let _ = storage.io_stats_incremental();
    let unbounded_actual = unbounded_docs
        .resolve_document_keys(&straddle_ids, None, None)
        .await
        .unwrap();
    let unbounded_stats = storage.io_stats_incremental();
    assert_eq!(unbounded_actual, expected);
    let (unbounded_data_bytes, unbounded_max_data_get) = non_footer_io(&unbounded_stats);
    assert!(
        unbounded_max_data_get > 400 * 1024 && unbounded_max_data_get < LARGE_BLOCK_SIZE as u64,
        "unbounded control must coalesce Page 0 and Page 1 across > 400 KiB gap (got max data GET = {unbounded_max_data_get} B, data total = {unbounded_data_bytes} B)"
    );

    // (b) Native `LanceIndexStore` with caching ENABLED under a 320 KiB finite
    //     pool: disables coalescing (`with_coalesce_gap(0)`) on the chunk read,
    //     keeps every physical GET and total data read well below 320 KiB, and
    //     populates the chunk cache (repeat lookup issues 0 data bytes).
    let native_index = load_cached_index(false).await;
    let native_docs = native_index.partitions[0].docs.modern().unwrap();
    let native_tracker = Arc::new(PeakTrackingPool::new(320 << 10));
    let native_pool: Arc<dyn MemoryPool> = native_tracker.clone();
    let native_mem = FtsSearchMemory::for_pool(&native_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let native_actual = native_docs
        .resolve_document_keys(&straddle_ids, Some(native_mem.pool()), None)
        .await
        .unwrap();
    let native_stats = storage.io_stats_incremental();
    assert_eq!(native_actual, expected);
    let (native_data_bytes, native_max_data_get) = non_footer_io(&native_stats);
    assert!(
        native_max_data_get < 64 * 1024 && native_data_bytes < 64 * 1024,
        "native cached finite-pool chunk read must not coalesce across pages (max GET = {native_max_data_get} B, total = {native_data_bytes} B)"
    );
    assert!(native_tracker.peak() <= 320 << 10);
    assert_eq!(native_pool.reserved(), 0);
    // Repeat query hits the populated chunk cache with 0 bytes read.
    let _ = storage.io_stats_incremental();
    let native_cached_hit = native_docs
        .resolve_document_keys(&straddle_ids, Some(native_mem.pool()), None)
        .await
        .unwrap();
    let native_hit_stats = storage.io_stats_incremental();
    assert_eq!(native_cached_hit, expected);
    assert_eq!(native_hit_stats.read_bytes, 0);

    // (c) Opaque wrapped `IndexStore` (`DelayedIndexStore`) with caching ENABLED
    //     under a 320 KiB finite pool: cannot bind a page-aware
    //     `PayloadReadBudget`, so it MUST fail closed (`Error::Backpressure`)
    //     with 0 physical bytes read and 0 leaked memory!
    let opaque_index = load_cached_index(true).await;
    let opaque_docs = opaque_index.partitions[0].docs.modern().unwrap();
    let opaque_tracker = Arc::new(PeakTrackingPool::new(320 << 10));
    let opaque_pool: Arc<dyn MemoryPool> = opaque_tracker.clone();
    let opaque_mem = FtsSearchMemory::for_pool(&opaque_pool).unwrap();
    let _ = storage.io_stats_incremental();
    let opaque_err = opaque_docs
        .resolve_document_keys(&straddle_ids, Some(opaque_mem.pool()), None)
        .await
        .unwrap_err();
    let opaque_stats = storage.io_stats_incremental();
    assert!(
        FtsSearchMemory::is_budget_error(&opaque_err),
        "opaque wrapped IndexStore under finite pool must fail closed with budget error, got: {opaque_err:?}"
    );
    assert_eq!(
        opaque_stats.read_bytes, 0,
        "fail-closed opaque store must issue 0 physical bytes"
    );
    assert_eq!(opaque_pool.reserved(), 0);
}

#[tokio::test]
async fn sparse_v2_2_dictionary_encoded_rowaddr_refuses_tight_pool_and_succeeds_ample_pool() {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;
    use lance_encoding::decoder::PageEncoding;
    use lance_encoding::format::metadata::page_layout::Layout;
    use lance_file::version::ConcreteFileVersion;
    use lance_file::writer::FileWriterOptions;

    // Reproduce a supported V2.2 `ListElement`-style partition where 65,536
    // distinct 64-bit `_rowaddr` values repeat 8 times each (524,288 rows >
    // SPARSE_ADDRESS_MIN_PARTITION_DOCS), so the V2.2 writer physically
    // dictionary-encodes `_rowaddr` with a 512 KiB dictionary buffer.
    const DISTINCT: usize = 65_536;
    const REPEATS: usize = 8;
    const N: usize = DISTINCT * REPEATS;

    let (storage, base_path) = Storage::from_uri("memory://ld3078_v22_dict_rowaddr")
        .await
        .unwrap();
    let docs: Vec<SyntheticDoc> = (0..N)
        .map(|i| {
            let k = (i % DISTINCT) as u64;
            SyntheticDoc {
                row_addr: k.wrapping_mul(0x9E37_79B9_7F4A_7C15) | (1u64 << 63),
                doc_len: 10,
                terms: if i < 64 { vec![("q", 1)] } else { vec![] },
            }
        })
        .collect();
    let (store, _initial_index) = build_cold_partition_index_on_storage(
        storage.clone(),
        base_path.clone(),
        Arc::new(LanceCache::no_cache()),
        Some(ConcreteFileVersion::V2_2),
        &docs,
    )
    .await;

    // Verify physical V2.2 dictionary encoding on `_rowaddr` page 0.
    let docs_path = base_path.child("part_0_docs.lance");
    let orig_reader = store.open_index_file("part_0_docs.lance").await.unwrap();
    let lance_schema = orig_reader.schema().clone();
    let full_batch = orig_reader.read_range(0..N, None).await.unwrap();
    drop(orig_reader);
    // Rewrite with explicit V2_2 writer so we can inspect the FileReader metadata directly.
    let writer_obj = storage.create(&docs_path).await.unwrap();
    let mut file_writer = lance_file::versions::create_writer(
        ConcreteFileVersion::V2_2,
        writer_obj,
        lance_schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    file_writer.write_batch(&full_batch).await.unwrap();
    file_writer.finish().await.unwrap();

    let scan = lance_io::scheduler::ScanScheduler::new(
        storage.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(&storage),
    );
    let file_sched = scan
        .open_file(&docs_path, &lance_io::utils::CachedFileSize::unknown())
        .await
        .unwrap();
    let raw_reader = lance_file::reader::FileReader::try_open(
        file_sched,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        lance_file::reader::FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let rowaddr_col = raw_reader
        .metadata()
        .column_infos
        .iter()
        .find(|col| {
            col.page_infos.iter().any(|p| {
                matches!(
                    &p.encoding,
                    PageEncoding::Structural(enc)
                        if matches!(&enc.layout, Some(Layout::MiniBlockLayout(mb)) if mb.dictionary.is_some())
                )
            })
        })
        .expect("fixture must physically dictionary-encode the 65,536-distinct `_rowaddr` column");
    assert!(!rowaddr_col.page_infos.is_empty());
    drop(raw_reader);

    let singleton = vec![DocId::new(7)];
    let expected_keys = vec![(docs[7].row_addr, Vec::new())];
    let expected_addrs = vec![docs[7].row_addr];

    for (label, cache_enabled) in [("cache_disabled", false), ("cache_enabled", true)] {
        let make_docs = || {
            let storage = storage.clone();
            let base_path = base_path.clone();
            async move {
                let cache = if cache_enabled {
                    Arc::new(LanceCache::with_capacity(64 << 20))
                } else {
                    Arc::new(LanceCache::no_cache())
                };
                let store = Arc::new(LanceIndexStore::with_format_version(
                    storage,
                    base_path,
                    cache.clone(),
                    ConcreteFileVersion::V2_2,
                ));
                InvertedIndex::load(store, None, &cache).await.unwrap()
            }
        };

        // 1. Tight 320 KiB pool (< 512 KiB dictionary) MUST refuse cleanly on BOTH
        //    `resolve_document_keys` and `resolve_stored_ids_addresses_with_pool`,
        //    releasing 100% of reservations.
        let tight_index = make_docs().await;
        let tight_docs = tight_index.partitions[0].docs.modern().unwrap();
        let tight_pool = Arc::new(PeakTrackingPool::new(320 << 10));
        let tight_dyn: Arc<dyn MemoryPool> = tight_pool.clone();
        let err_keys = tight_docs
            .resolve_document_keys(&singleton, Some(&tight_dyn), None)
            .await
            .unwrap_err();
        assert!(
            FtsSearchMemory::is_budget_error(&err_keys),
            "{label}: 320 KiB pool must refuse 512 KiB dictionary page on resolve_document_keys, got: {err_keys:?}"
        );
        assert_eq!(tight_pool.reserved(), 0, "{label}: reservation leaked");

        let err_addrs = tight_docs
            .resolve_stored_ids_addresses_with_pool(&singleton, Some(&tight_dyn), None)
            .await
            .unwrap_err();
        assert!(
            FtsSearchMemory::is_budget_error(&err_addrs),
            "{label}: 320 KiB pool must refuse 512 KiB dictionary page on resolve_stored_ids_addresses_with_pool, got: {err_addrs:?}"
        );
        assert_eq!(tight_pool.reserved(), 0, "{label}: reservation leaked");

        // 2. Ample 64 MiB pool MUST admit and decode exact `_rowaddr` values
        //    and release all reservations (including detached Moka chunk cache).
        let ample_index = make_docs().await;
        let ample_docs = ample_index.partitions[0].docs.modern().unwrap();
        let ample_pool = Arc::new(PeakTrackingPool::new(64 << 20));
        let ample_dyn: Arc<dyn MemoryPool> = ample_pool.clone();
        let got_keys = ample_docs
            .resolve_document_keys(&singleton, Some(&ample_dyn), None)
            .await
            .unwrap();
        assert_eq!(got_keys, expected_keys, "{label}: keys parity mismatch");
        assert!(
            ample_pool.peak() >= 512 << 10,
            "{label}: ample pool peak ({}) must account for the 512 KiB dictionary",
            ample_pool.peak()
        );
        assert_eq!(
            ample_pool.reserved(),
            0,
            "{label}: ample pool leaked reservation after resolve_document_keys"
        );

        let got_addrs = ample_docs
            .resolve_stored_ids_addresses_with_pool(&singleton, Some(&ample_dyn), None)
            .await
            .unwrap();
        assert_eq!(got_addrs, expected_addrs, "{label}: addrs parity mismatch");
        assert_eq!(
            ample_pool.reserved(),
            0,
            "{label}: ample pool leaked reservation after resolve_stored_ids_addresses_with_pool"
        );
    }
}

#[tokio::test]
async fn legacy_v2_0_and_v2_1_large_cold_partitions_succeed_under_finite_pool_and_refuse_tight_pool()
 {
    use super::PeakTrackingPool;
    use crate::scalar::inverted::index::DocId;
    use crate::scalar::lance_format::opened_index_file_version;
    use lance_file::version::ConcreteFileVersion;

    // Supported physical V2.0 and V2.1 large cold partitions (> 262,144 docs)
    // cannot bind a V2.2 `PayloadReadBudget`, so sparse `resolve_document_keys`
    // (Attempt 1 / Phase 2) and full deferred `StoredIds` search MUST fall back
    // to admitted `address_projection_for_search` when it fits, and fail closed
    // with `ResourcesExhausted` (zero leaks) when it does not fit.
    const NUM_DOCS: usize = 270_000; // > SPARSE_ADDRESS_MIN_PARTITION_DOCS
    const M_SPARSE: usize = 40;
    const K: usize = 20;

    let mut docs = Vec::with_capacity(NUM_DOCS);
    for i in 0..NUM_DOCS {
        let row_addr = (NUM_DOCS - 1 - i) as u64;
        let mut terms = vec![("bg", 1)];
        if i % (NUM_DOCS / M_SPARSE) == 0 && i / (NUM_DOCS / M_SPARSE) < M_SPARSE {
            terms.push(("legacy_sparse", 1));
        }
        docs.push(SyntheticDoc {
            row_addr,
            doc_len: 10,
            terms,
        });
    }
    let sample_ids = vec![DocId::new(7), DocId::new(269_993)];
    let expected_keys: Vec<(u64, Vec<u32>)> = sample_ids
        .iter()
        .map(|d| (docs[d.get() as usize].row_addr, Vec::new()))
        .collect();

    for (version, label) in [
        (ConcreteFileVersion::V2_0, "v2_0"),
        (ConcreteFileVersion::V2_1, "v2_1"),
    ] {
        let uri = format!("memory://ld3078_legacy_{label}_cold_partition");
        let (storage, base_path) = Storage::from_uri(&uri).await.unwrap();
        let write_cache = Arc::new(LanceCache::no_cache());
        let write_store = Arc::new(LanceIndexStore::with_format_version(
            storage.clone(),
            base_path.clone(),
            write_cache,
            version,
        ));
        write_synthetic_partition(&write_store, 0, &docs).await;
        write_test_metadata(&write_store, vec![0], InvertedIndexParams::default()).await;
        let _probe = write_store
            .open_index_file("part_0_docs.lance")
            .await
            .unwrap();
        assert_eq!(
            opened_index_file_version(write_store.as_ref(), "part_0_docs.lance"),
            Some(version),
            "{label}: fixture MUST physically write and open {version:?}"
        );

        // 1. Tight 512 KiB pool (< 8 * 270k = 2.16 MiB) refuses cleanly!
        let tight_cache = Arc::new(LanceCache::no_cache());
        let tight_store = Arc::new(LanceIndexStore::with_format_version(
            storage.clone(),
            base_path.clone(),
            tight_cache.clone(),
            version,
        ));
        let tight_index = InvertedIndex::load(tight_store, None, &tight_cache)
            .await
            .unwrap();
        let tight_docs = tight_index.partitions[0].docs.modern().unwrap();
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 << 10));
        let err = tight_docs
            .resolve_document_keys(&sample_ids, Some(&tight_pool), None)
            .await
            .unwrap_err();
        assert!(
            FtsSearchMemory::is_budget_error(&err),
            "{label}: 512 KiB pool below 2.16 MiB projection must refuse, got: {err:?}"
        );
        assert_eq!(tight_pool.reserved(), 0, "{label}: tight pool leaked");

        // 2. Ample 64 MiB finite pool succeeds on BOTH direct `resolve_document_keys`
        //    (`allow_full_crossover = false`) AND full deferred `run_stored_ids_search`!
        let ample_cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 << 20),
        )));
        let ample_store = Arc::new(LanceIndexStore::with_format_version(
            storage.clone(),
            base_path.clone(),
            ample_cache.clone(),
            version,
        ));
        let ample_index = InvertedIndex::load(ample_store, None, &ample_cache)
            .await
            .unwrap();
        let ample_docs = ample_index.partitions[0].docs.modern().unwrap();
        let ample_tracker = Arc::new(PeakTrackingPool::new(64 << 20));
        let ample_pool: Arc<dyn MemoryPool> = ample_tracker.clone();

        let got_keys = ample_docs
            .resolve_document_keys(&sample_ids, Some(&ample_pool), None)
            .await
            .unwrap();
        assert_eq!(got_keys, expected_keys, "{label}: direct keys mismatch");
        assert!(
            ample_tracker.peak() >= NUM_DOCS * std::mem::size_of::<u64>(),
            "{label}: ample pool peak ({}) must account for admitted full projection ({})",
            ample_tracker.peak(),
            NUM_DOCS * std::mem::size_of::<u64>()
        );
        assert_eq!(ample_pool.reserved(), 0, "{label}: direct keys leaked");

        // Fresh cold reload for full end-to-end deferred StoredIds search under
        // a finite 64 MiB pool.
        let search_cache = Arc::new(LanceCache::no_cache());
        let search_store = Arc::new(LanceIndexStore::with_format_version(
            storage.clone(),
            base_path.clone(),
            search_cache.clone(),
            version,
        ));
        let search_index = InvertedIndex::load(search_store, None, &search_cache)
            .await
            .unwrap();
        let search_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let search_mem = FtsSearchMemory::for_pool(&search_pool);
        let (actual, prepared, _stats) = run_stored_ids_search(
            &search_index,
            &["legacy_sparse"],
            Operator::Or,
            K,
            1.0,
            Some(search_pool.clone()),
            search_mem,
        )
        .await
        .unwrap();
        let expected = oracle_top_k(
            &[&docs],
            &["legacy_sparse"],
            Operator::Or,
            K,
            1.0,
            prepared.scorer(),
        );
        assert_eq!(actual, expected, "{label}: deferred search parity mismatch");
        assert_eq!(search_pool.reserved(), 0, "{label}: search pool leaked");
    }
}

#[tokio::test]
async fn boost_overflow_to_infinity_matches_resident_path() {
    let mut docs = Vec::with_capacity(256);
    for i in 0..256u64 {
        let terms = if i < 25 {
            vec![("rare_inf", 1u32)]
        } else {
            vec![("filler", 1u32)]
        };
        docs.push(SyntheticDoc {
            row_addr: 10_000 - i,
            doc_len: 1,
            terms,
        });
    }
    let (storage, base_path) = Storage::from_uri("memory://ld3078_boost_overflow_inf")
        .await
        .unwrap();
    let write_cache = Arc::new(LanceCache::no_cache());
    let write_store = Arc::new(LanceIndexStore::new(
        storage.clone(),
        base_path.clone(),
        write_cache,
    ));
    write_synthetic_partition(&write_store, 0, &docs).await;
    write_test_metadata(&write_store, vec![0], InvertedIndexParams::default()).await;

    // Cold deferred path with `boost = f32::MAX` (raw score > 1.0 -> `+inf`).
    let cold_cache = Arc::new(LanceCache::no_cache());
    let cold_store = Arc::new(LanceIndexStore::new(
        storage.clone(),
        base_path.clone(),
        cold_cache.clone(),
    ));
    let cold_index = InvertedIndex::load(cold_store, None, &cold_cache)
        .await
        .unwrap();
    let (cold_actual, prepared, _stats) = run_stored_ids_search(
        &cold_index,
        &["rare_inf"],
        Operator::Or,
        10,
        f32::MAX,
        None,
        None,
    )
    .await
    .unwrap();

    // Warm resident path on a prewarmed cache for exact parity.
    let warm_cache = Arc::new(LanceCache::with_backend(Arc::new(
        QuickCacheBackend::with_capacity(64 << 20),
    )));
    let warm_store = Arc::new(LanceIndexStore::new(storage, base_path, warm_cache.clone()));
    let warm_index = InvertedIndex::load(warm_store, None, &warm_cache)
        .await
        .unwrap();
    warm_index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .address_projection_for_search(None, None)
        .await
        .unwrap();
    let (warm_actual, _, _) = run_stored_ids_search(
        &warm_index,
        &["rare_inf"],
        Operator::Or,
        10,
        f32::MAX,
        None,
        None,
    )
    .await
    .unwrap();

    let expected = oracle_top_k(
        &[&docs],
        &["rare_inf"],
        Operator::Or,
        10,
        f32::MAX,
        prepared.scorer(),
    );
    assert_eq!(cold_actual.len(), 10);
    assert!(
        cold_actual
            .iter()
            .all(|&(_, bits)| f32::from_bits(bits).is_infinite()
                && f32::from_bits(bits).is_sign_positive()),
        "all top-10 boosted hits should preserve +inf parity"
    );
    assert_eq!(cold_actual, warm_actual);
    assert_eq!(cold_actual, expected);
}
