// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Deterministic unit and multi-worker contention tests for FTS `MemoryPool`
//! reservation, reactive flushing, `DrainGuard`, reclaimable finished tails,
//! merge scratch / shifted `SmallVec` admission, external pool strictness,
//! cancellation-held write leases, and pipelined merge cumulative caps.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::{
    FairSpillPool, GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use futures::stream;
use lance_core::cache::LanceCache;
use lance_core::utils::tempfile::TempDir;
use lance_core::{Error, ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_io::storage::Storage;
use tokio::sync::Notify;

use super::memory::PartitionWriteOptions;
use super::memory_pool::{FtsMemoryBroker, FtsMemoryStats};
use super::{
    DocType, IndexStore, IndexWorker, IndexWorkerConfig, InnerBuilder, InvertedIndex,
    InvertedIndexBuilder, InvertedIndexParams, InvertedListFormatVersion, PositionRecorder,
    PostingListBuilder, TailPartition, TokenSetFormat, TokenizerExpansionBounds, WorkerOutput,
    merge_tail_partitions_with_parallelism, pipeline,
};
use crate::metrics::NoOpMetricsCollector;
use crate::prefilter::NoFilter;
use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::{IndexFile, IndexReader, IndexWriter};

/// `MemoryPool` wrapper that tracks exact peak reserved bytes, total `grow()`
/// (infallible oversize) calls, and total `try_grow()` denials while delegating
/// to a `FairSpillPool` or `GreedyMemoryPool`.
#[derive(Debug)]
struct PeakTrackingPool {
    inner: Arc<dyn MemoryPool>,
    peak: AtomicUsize,
    infallible_grow_calls: AtomicUsize,
    try_grow_denials: AtomicUsize,
}

impl PeakTrackingPool {
    fn fair(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FairSpillPool::new(limit)),
            peak: AtomicUsize::new(0),
            infallible_grow_calls: AtomicUsize::new(0),
            try_grow_denials: AtomicUsize::new(0),
        })
    }

    fn greedy(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(GreedyMemoryPool::new(limit)),
            peak: AtomicUsize::new(0),
            infallible_grow_calls: AtomicUsize::new(0),
            try_grow_denials: AtomicUsize::new(0),
        })
    }

    fn record_peak(&self) {
        let cur = self.inner.reserved();
        self.peak.fetch_max(cur, Ordering::SeqCst);
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    fn infallible_grow_calls(&self) -> usize {
        self.infallible_grow_calls.load(Ordering::SeqCst)
    }

    fn try_grow_denials(&self) -> usize {
        self.try_grow_denials.load(Ordering::SeqCst)
    }
}

impl std::fmt::Display for PeakTrackingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PeakTrackingPool(peak={}, reserved={})",
            self.peak(),
            self.inner.reserved()
        )
    }
}

impl MemoryPool for PeakTrackingPool {
    fn name(&self) -> &str {
        "PeakTrackingPool"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.infallible_grow_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.grow(reservation, additional);
        self.record_peak();
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> std::result::Result<(), DataFusionError> {
        let res = self.inner.try_grow(reservation, additional);
        if res.is_ok() {
            self.record_peak();
        } else {
            self.try_grow_denials.fetch_add(1, Ordering::SeqCst);
        }
        res
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.inner.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.inner.unregister(consumer);
    }
}

/// Wrapper `IndexStore` that optionally injects artificial write latency or a
/// barrier to verify reservations stay charged across slow/cancelled writes.
#[derive(Debug)]
struct ControlledStore {
    inner: Arc<dyn IndexStore>,
    write_delay: Duration,
    block_first_write: Arc<AtomicBool>,
    write_started: Arc<Notify>,
    write_release: Arc<Notify>,
}

impl ControlledStore {
    fn slow(inner: Arc<dyn IndexStore>, write_delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner,
            write_delay,
            block_first_write: Arc::new(AtomicBool::new(false)),
            write_started: Arc::new(Notify::new()),
            write_release: Arc::new(Notify::new()),
        })
    }

    fn blocking(inner: Arc<dyn IndexStore>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            write_delay: Duration::ZERO,
            block_first_write: Arc::new(AtomicBool::new(true)),
            write_started: Arc::new(Notify::new()),
            write_release: Arc::new(Notify::new()),
        })
    }
}

struct ControlledWriter {
    inner: Box<dyn IndexWriter>,
    write_delay: Duration,
    should_block: bool,
    write_started: Arc<Notify>,
    write_release: Arc<Notify>,
}

#[async_trait]
impl IndexWriter for ControlledWriter {
    async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64> {
        if self.should_block {
            self.should_block = false;
            self.write_started.notify_waiters();
            self.write_release.notified().await;
        } else if !self.write_delay.is_zero() {
            tokio::time::sleep(self.write_delay).await;
        }
        self.inner.write_record_batch(batch).await
    }

    async fn finish(&mut self) -> Result<IndexFile> {
        self.inner.finish().await
    }

    async fn finish_with_metadata(
        &mut self,
        metadata: HashMap<String, String>,
    ) -> Result<IndexFile> {
        self.inner.finish_with_metadata(metadata).await
    }
}

impl lance_core::cache::DeepSizeOf for ControlledStore {
    fn deep_size_of_children(&self, context: &mut lance_core::cache::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for ControlledStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    fn with_io_priority(&self, priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(priority),
            write_delay: self.write_delay,
            block_first_write: self.block_first_write.clone(),
            write_started: self.write_started.clone(),
            write_release: self.write_release.clone(),
        })
    }

    fn with_io_buffer_size(&self, size: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(size),
            write_delay: self.write_delay,
            block_first_write: self.block_first_write.clone(),
            write_started: self.write_started.clone(),
            write_release: self.write_release.clone(),
        })
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        let writer = self.inner.new_index_file(name, schema).await?;
        let should_block = self
            .block_first_write
            .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();
        Ok(Box::new(ControlledWriter {
            inner: writer,
            write_delay: self.write_delay,
            should_block,
            write_started: self.write_started.clone(),
            write_release: self.write_release.clone(),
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

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone_arc(),
            write_delay: self.write_delay,
            block_first_write: self.block_first_write.clone(),
            write_started: self.write_started.clone(),
            write_release: self.write_release.clone(),
        })
    }
}

fn make_local_store(dir: &TempDir) -> Arc<LanceIndexStore> {
    Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ))
}

fn make_batch(rows: &[(u64, String)]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let docs = StringArray::from_iter_values(rows.iter().map(|(_, s)| s.as_str()));
    let ids = UInt64Array::from_iter_values(rows.iter().map(|(id, _)| *id));
    RecordBatch::try_new(schema, vec![Arc::new(docs), Arc::new(ids)]).unwrap()
}

fn make_stream(batches: Vec<RecordBatch>) -> datafusion_execution::SendableRecordBatchStream {
    let schema = batches[0].schema();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(batches.into_iter().map(Ok)),
    ))
}

fn assert_score_pairs_close(
    mut ref_pairs: Vec<(u64, f32)>,
    mut cand_pairs: Vec<(u64, f32)>,
    label: &str,
) {
    assert!(
        !ref_pairs.is_empty(),
        "parity query {label} returned 0 reference hits (would hide mismatches)"
    );
    ref_pairs.sort_unstable_by_key(|&(id, _)| id);
    cand_pairs.sort_unstable_by_key(|&(id, _)| id);
    assert_eq!(
        ref_pairs.len(),
        cand_pairs.len(),
        "hit count mismatch for {label}: ref={ref_pairs:?} cand={cand_pairs:?}"
    );
    for ((ref_id, ref_score), (cand_id, cand_score)) in ref_pairs.iter().zip(cand_pairs.iter()) {
        assert_eq!(ref_id, cand_id, "doc id mismatch for {label}");
        assert!(
            (ref_score - cand_score).abs() <= 1e-5,
            "score mismatch for {label} doc={ref_id}: ref={ref_score} cand={cand_score}"
        );
    }
}

async fn assert_bm25_parity(
    reference_store: Arc<dyn IndexStore>,
    candidate_store: Arc<dyn IndexStore>,
    queries: &[&str],
) -> Result<()> {
    let reference = InvertedIndex::load(reference_store, None, &LanceCache::no_cache()).await?;
    let candidate = InvertedIndex::load(candidate_store, None, &LanceCache::no_cache()).await?;
    for &query in queries {
        let tokens = Arc::new(Tokens::new(
            query.split_whitespace().map(ToOwned::to_owned).collect(),
            DocType::Text,
        ));
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(50)));
        for op in [Operator::Or, Operator::And] {
            let (ref_ids, ref_scores) = reference
                .bm25_search(
                    tokens.clone(),
                    params.clone(),
                    op,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await?;
            let (cand_ids, cand_scores) = candidate
                .bm25_search(
                    tokens.clone(),
                    params.clone(),
                    op,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await?;
            assert_score_pairs_close(
                ref_ids.into_iter().zip(ref_scores).collect(),
                cand_ids.into_iter().zip(cand_scores).collect(),
                &format!("bm25({op:?}, {query:?})"),
            );
        }
    }
    Ok(())
}

async fn assert_phrase_parity(
    reference_store: Arc<dyn IndexStore>,
    candidate_store: Arc<dyn IndexStore>,
    phrase_queries: &[&str],
) -> Result<()> {
    let reference = InvertedIndex::load(reference_store, None, &LanceCache::no_cache()).await?;
    let candidate = InvertedIndex::load(candidate_store, None, &LanceCache::no_cache()).await?;
    for &query in phrase_queries {
        let tokens = Arc::new(Tokens::new(
            query.split_whitespace().map(ToOwned::to_owned).collect(),
            DocType::Text,
        ));
        let params = Arc::new(
            FtsSearchParams::new()
                .with_limit(Some(50))
                .with_phrase_slop(Some(0)),
        );
        let (ref_ids, ref_scores) = reference
            .bm25_search(
                tokens.clone(),
                params.clone(),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await?;
        let (cand_ids, cand_scores) = candidate
            .bm25_search(
                tokens,
                params,
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await?;
        assert_score_pairs_close(
            ref_ids.into_iter().zip(ref_scores).collect(),
            cand_ids.into_iter().zip(cand_scores).collect(),
            &format!("phrase({query:?})"),
        );
    }
    Ok(())
}

/// Gate 1 R2 P1-1: Nested `PositionBlockBuilder::encoded_bytes` doubling when
/// `pending_deltas.len() == 127` and a 6-byte `"common"` doc triggers the
/// 128th delta flush. Must NOT overshoot the `MemoryPool`.
#[tokio::test]
async fn test_memory_pool_nested_encoded_bytes_doubling_six_byte_doc() -> Result<()> {
    // Give `"common"` itself 64 * 128 + 127 = 8,319 occurrences in doc #0 so
    // `pending_deltas.len() == 127` right before doc #1 arrives. Verify directly
    // on a `PostingListBuilder` that doc #1's single `"common"` triggers a large
    // `encoded_bytes` capacity jump when flushing the 128th pending delta.
    let repeated_common = 64 * 128 + 127;
    let mut check_pl = PostingListBuilder::new_with_block_size(true, 128);
    for pos in 0..repeated_common as u32 {
        check_pl.add_occurrence(0, pos)?;
    }
    check_pl.finish_open_doc(0)?;
    let size_before_doc1 = check_pl.size();
    let (_, _) = check_pl.add_occurrence_with_size_delta(1, 0)?;
    check_pl.finish_open_doc(1)?;
    let total_delta_doc1 = check_pl.size().saturating_sub(size_before_doc1);
    assert!(
        total_delta_doc1 >= 1024,
        "doc #1 must actually trigger encoded_bytes capacity jump (before={size_before_doc1}, delta={total_delta_doc1})"
    );

    let mut doc0_words = vec!["common"; repeated_common];
    doc0_words.push("anchor");
    let big_doc = doc0_words.join(" ");
    let rows = vec![(0u64, big_doc), (1u64, "common anchor".to_owned())];
    let batch = make_batch(&rows);

    let ref_dir = TempDir::default();
    let ref_store = make_local_store(&ref_dir);
    let mut ref_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1),
    );
    ref_builder
        .update(make_stream(vec![batch.clone()]), ref_store.as_ref(), None)
        .await?;

    // Tight external pool: large enough for doc #0 + staging doc #1, tight
    // enough that an unreserved `encoded_bytes` doubling would exceed it.
    let limit = 192 * 1024;
    let pool = PeakTrackingPool::fair(limit);
    let cand_dir = TempDir::default();
    let cand_store = make_local_store(&cand_dir);
    let mut cand_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1),
    )
    .with_memory_pool(pool.clone());
    cand_builder
        .update(make_stream(vec![batch]), cand_store.as_ref(), None)
        .await?;

    assert_eq!(pool.reserved(), 0, "pool must drain to 0 after build");
    assert_eq!(
        pool.infallible_grow_calls(),
        0,
        "external pool must never use infallible grow()"
    );
    assert!(
        pool.peak() <= limit,
        "peak {} exceeded tight pool limit {}",
        pool.peak(),
        limit
    );
    assert_bm25_parity(
        ref_store.clone(),
        cand_store.clone(),
        &["common", "anchor", "common anchor"],
    )
    .await?;
    assert_phrase_parity(ref_store, cand_store, &["common anchor"]).await?;
    Ok(())
}

/// Gate 1 R3 P1-1: Block-crossing destination (127 postings) + incoming doc
/// with 524,288 occurrences in a tight 1 MiB pool. `estimate_merge_admission_bytes`
/// must include decoded position scratch (`~8 MiB`), deny unsafe `merge_from`,
/// flush cleanly, and preserve exact BM25/position parity.
#[tokio::test]
async fn test_memory_pool_block_crossing_524k_occurrence_scratch_denial() -> Result<()> {
    let mut dest = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    let tid = dest.tokens.get_or_add("hot");
    dest.posting_lists
        .push(PostingListBuilder::new_with_block_size(true, 128));
    for doc_id in 0..127u32 {
        dest.docs.append(doc_id as u64, 1);
        dest.posting_lists[tid as usize].add_occurrence(doc_id, 0)?;
        dest.posting_lists[tid as usize].finish_open_doc(doc_id)?;
    }

    let mut incoming = InnerBuilder::new_with_format_version_and_block_size(
        1,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    let in_tid = incoming.tokens.get_or_add("hot");
    incoming
        .posting_lists
        .push(PostingListBuilder::new_with_block_size(true, 128));
    incoming.docs.append(127, 524_288);
    for pos in 0..524_288u32 {
        incoming.posting_lists[in_tid as usize].add_occurrence(0, pos)?;
    }
    incoming.posting_lists[in_tid as usize].finish_open_doc(0)?;

    let (_retained, scratch) = dest.estimate_merge_admission_bytes(&incoming)?;
    // 524,288 occurrences -> merge_scratch_bytes = (524288 * 3 + 524288) * 4 = 8,388,608 + block overhead
    assert!(
        scratch > (1 << 20),
        "block-crossing 524,288-occurrence scratch ({scratch}) must exceed 1 MiB pool"
    );

    // Run through `merge_tail_partitions_with_parallelism` under a 1 MiB pool:
    // admission MUST deny the merge and leave both tails separate without OOM.
    let pool = PeakTrackingPool::fair(1 << 20);
    let stats = Arc::new(FtsMemoryStats::default());
    let broker = FtsMemoryBroker::new(pool.clone(), 1, false, None, stats.clone());

    let mut dest_lease = broker.new_tail_lease();
    dest_lease
        .try_grow(dest.memory_size() as usize)
        .expect("dest fits in 1 MiB");
    let mut incoming_lease = broker.new_tail_lease();
    incoming_lease
        .try_grow(incoming.memory_size() as usize)
        .expect("incoming fits in 1 MiB");

    let merged = tokio::time::timeout(
        Duration::from_secs(10),
        merge_tail_partitions_with_parallelism(
            vec![
                TailPartition::new(dest, Some(dest_lease)),
                TailPartition::new(incoming, Some(incoming_lease)),
            ],
            u64::MAX,
            1,
        ),
    )
    .await
    .expect("tail merge must terminate promptly")?;

    assert_eq!(merged.len(), 2, "unsafe 8 MiB scratch merge must be denied");
    assert!(
        stats.snapshot().merge_admission_denials >= 1,
        "expected merge admission denial to be recorded"
    );
    assert!(pool.peak() <= (1 << 20));
    drop(merged);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// Gate 1 R4 P1 / Gate 2 verification item #1:
/// (a) Isolated shifted-tail `SmallVec<[u8; 16]>` heap spill for newly
///     introduced tokens (zero full blocks).
/// (b) Isolated copied full-block storage for newly introduced tokens (empty
///     tail, `tail_len == 0`).
#[tokio::test]
async fn test_memory_pool_shifted_new_token_smallvec_spill_and_copied_full_blocks() -> Result<()> {
    // --- Subcase (a): Shifted-tail SmallVec heap spill isolated ---
    let mut dest = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    let anchor = dest.tokens.get_or_add("anchor");
    dest.posting_lists
        .push(PostingListBuilder::new_with_block_size(false, 128));
    for doc_id in 0..128u32 {
        dest.docs.append(doc_id as u64, 1);
        dest.posting_lists[anchor as usize].add(doc_id, PositionRecorder::Count(1));
    }

    // Build incoming with 1,000 newly introduced tokens, each having 8 postings
    // with small 1-byte deltas & 1-byte frequencies = exactly 16 inline bytes
    // (0 heap bytes in `incoming`, `spilled() == false`). Shifting doc_id 0 by
    // `doc_id_offset = 128` widens the first delta from 1 byte to 2 bytes ->
    // 17 bytes -> spills each `SmallVec<[u8; 16]>` to a 32-byte heap alloc!
    let mut incoming_tail_only = InnerBuilder::new_with_format_version_and_block_size(
        1,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    for doc_id in 0..8u32 {
        incoming_tail_only.docs.append(1000 + doc_id as u64, 1000);
    }
    for i in 0..1000usize {
        let tid = incoming_tail_only.tokens.get_or_add(&format!("newtok{i}"));
        let mut pl = PostingListBuilder::new_with_block_size(false, 128);
        for doc_id in 0..8u32 {
            pl.add(doc_id, PositionRecorder::Count(1));
        }
        assert_eq!(
            pl.size(),
            0,
            "incoming tail must start inline (0 heap bytes)"
        );
        assert_eq!(tid as usize, incoming_tail_only.posting_lists.len());
        incoming_tail_only.posting_lists.push(pl);
    }

    let (retained_a, _scratch_a) = dest.estimate_merge_admission_bytes(&incoming_tail_only)?;
    let dest_before = dest.memory_size() as usize;
    let mut dest_clone_check = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    let a_tid = dest_clone_check.tokens.get_or_add("anchor");
    dest_clone_check
        .posting_lists
        .push(PostingListBuilder::new_with_block_size(false, 128));
    for doc_id in 0..128u32 {
        dest_clone_check.docs.append(doc_id as u64, 1);
        dest_clone_check.posting_lists[a_tid as usize].add(doc_id, PositionRecorder::Count(1));
    }
    dest_clone_check.merge_from(incoming_tail_only)?;
    let actual_delta_a = (dest_clone_check.memory_size() as usize) - dest_before;
    assert!(
        retained_a >= actual_delta_a,
        "retained bound ({retained_a}) must cover shifted SmallVec heap spill ({actual_delta_a})"
    );
    assert!(
        actual_delta_a >= 32_000,
        "expected >= 32,000 bytes of SmallVec heap spill, got {actual_delta_a}"
    );

    // --- Subcase (b): Copied full-block storage isolated (empty tail) ---
    let mut incoming_full_blocks = InnerBuilder::new_with_format_version_and_block_size(
        2,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    for doc_id in 0..256u32 {
        incoming_full_blocks.docs.append(2000 + doc_id as u64, 16);
    }
    let mut expected_copied_block_bytes = 0usize;
    for i in 0..16usize {
        let _tid = incoming_full_blocks
            .tokens
            .get_or_add(&format!("fulltok{i}"));
        let mut pl = PostingListBuilder::new_with_block_size(false, 128);
        // Exactly 256 docs = 2 full blocks, 0 tail entries (`tail_len == 0`).
        for doc_id in 0..256u32 {
            pl.add(doc_id, PositionRecorder::Count(3));
        }
        expected_copied_block_bytes += pl.size() as usize;
        incoming_full_blocks.posting_lists.push(pl);
    }
    assert!(expected_copied_block_bytes > 0);
    let (retained_b, _scratch_b) = dest.estimate_merge_admission_bytes(&incoming_full_blocks)?;
    dest.merge_from(incoming_full_blocks)?;
    let actual_delta_b = (dest.memory_size() as usize) - dest_before;
    assert!(
        retained_b >= actual_delta_b && actual_delta_b > 0,
        "retained bound ({retained_b}) must cover copied full-block storage (actual={actual_delta_b}, incoming_cap={expected_copied_block_bytes})"
    );
    Ok(())
}

/// Gate 1 R5 / Gate 2 verification item #2:
/// Verify `estimate_merge_admission_bytes` scratch bound at BOTH supported
/// block sizes (`128` and `256`), including a tight boundary where omitting
/// the 4 `PostingMergeScratch` vectors (`4 * block_size * 4` bytes) would
/// incorrectly permit the merge.
#[rstest::rstest]
#[case::block_128(128, InvertedListFormatVersion::V3)]
#[case::block_256(256, InvertedListFormatVersion::V3)]
#[tokio::test]
async fn test_memory_pool_scratch_admission_both_block_sizes(
    #[case] block_size: usize,
    #[case] format_version: InvertedListFormatVersion,
) -> Result<()> {
    let build_pair = || -> (InnerBuilder, InnerBuilder) {
        let mut left = InnerBuilder::new_with_format_version_and_block_size(
            0,
            false,
            TokenSetFormat::default(),
            format_version,
            block_size,
        );
        let l_tid = left.tokens.get_or_add("shared");
        left.posting_lists
            .push(PostingListBuilder::new_with_block_size(false, block_size));
        for doc_id in 0..(block_size as u32 - 1) {
            left.docs.append(doc_id as u64, 1);
            left.posting_lists[l_tid as usize].add(doc_id, PositionRecorder::Count(1));
        }

        let mut right = InnerBuilder::new_with_format_version_and_block_size(
            1,
            false,
            TokenSetFormat::default(),
            format_version,
            block_size,
        );
        let r_tid = right.tokens.get_or_add("shared");
        right
            .posting_lists
            .push(PostingListBuilder::new_with_block_size(false, block_size));
        right.docs.append(block_size as u64, 1);
        right.posting_lists[r_tid as usize].add(0, PositionRecorder::Count(1));
        (left, right)
    };

    let (left, right) = build_pair();
    let (retained, scratch) = left.estimate_merge_admission_bytes(&right)?;
    let four_vecs = 4 * block_size * std::mem::size_of::<u32>();
    assert!(
        scratch >= four_vecs + right.posting_lists.len() * std::mem::size_of::<u32>(),
        "scratch ({scratch}) must include all 4 PostingMergeScratch vectors ({four_vecs}) + token_id_map"
    );

    let base_bytes = left.memory_size() as usize + right.memory_size() as usize;
    // Boundary 1: omit the 4 PostingMergeScratch vectors -> MUST deny!
    let without_four_vecs_limit = base_bytes + retained + scratch - four_vecs;
    let tight_pool = PeakTrackingPool::fair(without_four_vecs_limit);
    let tight_stats = Arc::new(FtsMemoryStats::default());
    let tight_broker =
        FtsMemoryBroker::new(tight_pool.clone(), 1, false, None, tight_stats.clone());
    let mut l_lease = tight_broker.new_tail_lease();
    l_lease.try_grow(left.memory_size() as usize).unwrap();
    let mut r_lease = tight_broker.new_tail_lease();
    r_lease.try_grow(right.memory_size() as usize).unwrap();

    let denied = merge_tail_partitions_with_parallelism(
        vec![
            TailPartition::new(left, Some(l_lease)),
            TailPartition::new(right, Some(r_lease)),
        ],
        u64::MAX,
        1,
    )
    .await?;
    assert_eq!(
        denied.len(),
        2,
        "omitting 4*block_size*4 scratch bytes must deny merge for block_size={block_size}"
    );
    assert!(tight_stats.snapshot().merge_admission_denials >= 1);
    drop(denied);
    assert_eq!(tight_pool.reserved(), 0);

    // Boundary 2: exact full headroom -> MUST permit!
    let (left2, right2) = build_pair();
    let exact_limit = base_bytes + retained + scratch;
    let ok_pool = PeakTrackingPool::fair(exact_limit);
    let ok_broker = FtsMemoryBroker::new(
        ok_pool.clone(),
        1,
        false,
        None,
        Arc::new(FtsMemoryStats::default()),
    );
    let mut l_lease2 = ok_broker.new_tail_lease();
    l_lease2.try_grow(left2.memory_size() as usize).unwrap();
    let mut r_lease2 = ok_broker.new_tail_lease();
    r_lease2.try_grow(right2.memory_size() as usize).unwrap();

    let permitted = merge_tail_partitions_with_parallelism(
        vec![
            TailPartition::new(left2, Some(l_lease2)),
            TailPartition::new(right2, Some(r_lease2)),
        ],
        u64::MAX,
        1,
    )
    .await?;
    assert_eq!(
        permitted.len(),
        1,
        "exact full scratch headroom must permit merge for block_size={block_size}"
    );
    assert_eq!(permitted[0].builder.docs.len(), block_size);
    assert!(ok_pool.peak() <= exact_limit);
    drop(permitted);
    assert_eq!(ok_pool.reserved(), 0);
    Ok(())
}

/// Gate 1 R2 P1-2: 4 workers in a tight 16 MiB pool where 3 workers finish
/// early holding ~12 MiB of tail partitions while worker 4 ingests a valid
/// ~3.5 MiB positional doc. Finished parked workers MUST flush on drain so
/// worker 4 succeeds with zero error (hard policy) and zero `oversize_grants`
/// (true standalone soft policy).
#[tokio::test]
async fn test_memory_pool_reclaimable_finished_tails_four_workers_16mib() -> Result<()> {
    // Alphanumeric tokens (no `_`, since `simple` tokenizer splits on `_`).
    let make_unique_doc = |prefix: &str, count: usize| -> String {
        (0..count)
            .map(|i| format!("{prefix}x{i:06}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut batches = Vec::new();
    for b in 0..3u64 {
        let mut rows = Vec::new();
        for r in 0..16u64 {
            rows.push((b * 100 + r, make_unique_doc(&format!("b{b}r{r}"), 1_800)));
        }
        batches.push(make_batch(&rows));
    }
    // Single valid ~3.5 MiB positional doc (`18_000` distinct tokens).
    let huge_batch = make_batch(&[(9999u64, make_unique_doc("huge", 18_000))]);
    batches.push(huge_batch.clone());

    // Hard policy: `memory_limit_mb(16)` with 4 workers -> hard single-doc limit = 4 MiB.
    let hard_dir = TempDir::default();
    let hard_store = make_local_store(&hard_dir);
    let mut hard_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(4)
            .memory_limit_mb(16),
    );
    hard_builder
        .update(make_stream(batches.clone()), hard_store.as_ref(), None)
        .await?;

    // True standalone soft policy (`allow_soft_oversize = true`) with 4 workers:
    // workers 1..=3 finish early holding ~12 MiB of parked tails while worker 4
    // ingests the ~3.5 MiB doc. Parked tails MUST be reclaimed on drain with
    // ZERO `oversize_grants` and ZERO infallible `grow()` calls!
    let soft_pool = PeakTrackingPool::fair(16 << 20);
    let soft_stats = Arc::new(FtsMemoryStats::default());
    let soft_broker = FtsMemoryBroker::new(soft_pool.clone(), 4, true, None, soft_stats.clone());
    let stop = pipeline::Stop::default();
    let id_alloc = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let params = InvertedIndexParams::default()
        .with_position(true)
        .num_workers(4);
    let tokenizer = params.build()?;
    let cfg = IndexWorkerConfig {
        with_position: true,
        format_version: InvertedListFormatVersion::V3,
        token_set_format: TokenSetFormat::default(),
        single_doc_memory_limit_bytes: None,
        write_options: PartitionWriteOptions::default(),
        block_size: params.block_size,
        coordinate_rank: 0,
        identity_column: ROW_ADDR,
        tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
    };
    let soft_dir = TempDir::default();
    let soft_store = make_local_store(&soft_dir);

    let mut parked_handles = Vec::new();
    let mut parked_guards_ready = Vec::new();
    for (idx, batch) in batches.iter().enumerate().take(3) {
        let mut w = IndexWorker::new_with_broker(
            (idx + 1) as u64,
            tokenizer.clone(),
            soft_store.clone(),
            id_alloc.clone(),
            cfg,
            soft_broker.clone(),
            stop.clone(),
        )
        .await?;
        let guard = soft_broker.new_ingest_guard();
        let mut drain_rx = soft_broker.subscribe_drain();
        let mut ingesting_rx = soft_broker.subscribe_ingesting();
        w.process_batch(batch.clone()).await?;
        let ready = Arc::new(Notify::new());
        let ready_clone = ready.clone();
        parked_guards_ready.push(ready);
        parked_handles.push(tokio::spawn(async move {
            ready_clone.notify_one();
            w.finish_with_coordination(guard, &mut drain_rx, &mut ingesting_rx)
                .await
        }));
    }
    let mut w4 = IndexWorker::new_with_broker(
        4,
        tokenizer,
        soft_store.clone(),
        id_alloc,
        cfg,
        soft_broker.clone(),
        stop,
    )
    .await?;
    let g4 = soft_broker.new_ingest_guard();
    let mut d4 = soft_broker.subscribe_drain();
    let mut i4 = soft_broker.subscribe_ingesting();
    // Let workers 1..=3 enter `finish_with_coordination` (parked holding tails).
    for ready in parked_guards_ready {
        ready.notified().await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        soft_pool.reserved() > (8 << 20),
        "workers 1..=3 should be holding parked tails before worker 4 ingests (reserved={})",
        soft_pool.reserved()
    );

    w4.process_batch(huge_batch).await?;
    let o4 = w4.finish_with_coordination(g4, &mut d4, &mut i4).await?;
    let mut all_outputs = vec![o4];
    for h in parked_handles {
        all_outputs.push(h.await.expect("worker task should not panic")?);
    }

    // Write any remaining tails and metadata to verify full search parity.
    let mut partition_ids = Vec::new();
    for out in all_outputs {
        partition_ids.extend(out.partitions);
        if let Some(mut tail) = out.tail_partition {
            let pid = tail.builder.id();
            let lease = tail.lease.take().map(Arc::new);
            let _ = tail
                .builder
                .write_with_options_and_lease(
                    soft_store.as_ref(),
                    PartitionWriteOptions::default(),
                    lease,
                )
                .await?;
            partition_ids.push(pid);
        }
    }
    let meta_builder = InvertedIndexBuilder::new(params);
    meta_builder
        .write_metadata(soft_store.as_ref(), &partition_ids)
        .await?;

    let snap = soft_stats.snapshot();
    assert!(
        snap.reclaimed_finished_tails >= 1,
        "expected finished parked tails to be reclaimed on drain, got {snap:?}"
    );
    assert_eq!(
        snap.oversize_grants, 0,
        "reclaiming parked tails must satisfy worker 4 without oversize_grants: {snap:?}"
    );
    assert_eq!(soft_pool.infallible_grow_calls(), 0);
    assert_eq!(soft_pool.reserved(), 0);
    assert!(
        soft_pool.peak() <= (16 << 20),
        "soft pool peak {} exceeded 16 MiB",
        soft_pool.peak()
    );
    assert_bm25_parity(
        hard_store.clone(),
        soft_store.clone(),
        &["hugex000001", "b0r0x000001", "hugex000001 hugex000002"],
    )
    .await?;
    assert_phrase_parity(hard_store, soft_store, &["hugex000001 hugex000002"]).await?;
    Ok(())
}

/// Gate 1 R1 P1-5: Order- and dictionary-reuse-independent hard single-doc
/// limit + `memory_limit_mb(0)` empty-stream & nonempty `row_id=42` tests.
#[tokio::test]
async fn test_memory_pool_order_independent_hard_limit_and_zero_mb_policy() -> Result<()> {
    let vocab: Vec<String> = (0..6_000).map(|i| format!("word{i:05}")).collect();
    let oversized_doc = vocab.join(" ");

    // Case 1: Oversized doc arrives FIRST (cold dictionary).
    let dir1 = TempDir::default();
    let store1 = make_local_store(&dir1);
    let mut b1 = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(1),
    );
    let err1 = b1
        .update(
            make_stream(vec![make_batch(&[(10u64, oversized_doc.clone())])]),
            store1.as_ref(),
            None,
        )
        .await
        .expect_err("oversized doc #1 must be rejected");
    assert!(
        matches!(err1, Error::InvalidInput { .. })
            && err1
                .to_string()
                .contains("single document row_id=10 exceeds worker memory limit"),
        "unexpected error for doc #1: {err1:?}"
    );

    // Case 2: Warm dictionary first with smaller docs containing ALL words,
    // then send the exact same oversized doc as doc #2.
    let mut warmup_rows: Vec<(u64, String)> = vocab
        .chunks(300)
        .enumerate()
        .map(|(idx, chunk)| (idx as u64, chunk.join(" ")))
        .collect();
    warmup_rows.push((99u64, oversized_doc));
    let dir2 = TempDir::default();
    let store2 = make_local_store(&dir2);
    let mut b2 = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(1),
    );
    let err2 = b2
        .update(
            make_stream(vec![make_batch(&warmup_rows)]),
            store2.as_ref(),
            None,
        )
        .await
        .expect_err("oversized doc #2 with warm dictionary must ALSO be rejected");
    assert!(
        matches!(err2, Error::InvalidInput { .. })
            && err2
                .to_string()
                .contains("single document row_id=99 exceeds worker memory limit"),
        "unexpected error for doc #2: {err2:?}"
    );

    // Case 3: `memory_limit_mb(0)` empty stream succeeds (0 bytes allocated).
    let dir3 = TempDir::default();
    let store3 = make_local_store(&dir3);
    let empty_batch = make_batch(&[]);
    let mut b3 = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(0),
    );
    b3.update(make_stream(vec![empty_batch]), store3.as_ref(), None)
        .await?;

    // Case 4: `memory_limit_mb(0)` nonempty doc rejects with row_id=42.
    let dir4 = TempDir::default();
    let store4 = make_local_store(&dir4);
    let mut b4 = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(0),
    );
    let err4 = b4
        .update(
            make_stream(vec![make_batch(&[(42u64, "hello world".to_owned())])]),
            store4.as_ref(),
            None,
        )
        .await
        .expect_err("nonempty doc under memory_limit_mb(0) must reject");
    assert!(
        matches!(err4, Error::InvalidInput { .. })
            && err4
                .to_string()
                .contains("single document row_id=42 exceeds worker memory limit"),
        "unexpected error under memory_limit_mb(0): {err4:?}"
    );
    Ok(())
}

/// Gate 1 R1 P1-5 & Steward Note 1: Injected external `MemoryPool` flushes
/// reactively on `try_grow -> Err`, NEVER calls infallible `grow()`, returns
/// `ResourcesExhausted` on a single doc larger than the pool, and leaves
/// `pool.reserved() == 0`.
#[tokio::test]
async fn test_memory_pool_external_injection_strict_no_grow_bypass() -> Result<()> {
    let small_rows: Vec<(u64, String)> = (0..200u64)
        .map(|i| {
            let text = (0..40)
                .map(|j| format!("tok{i}x{j}"))
                .collect::<Vec<_>>()
                .join(" ");
            (i, text)
        })
        .collect();
    let batches: Vec<RecordBatch> = small_rows.chunks(25).map(make_batch).collect();

    let ref_dir = TempDir::default();
    let ref_store = make_local_store(&ref_dir);
    let mut ref_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(2),
    );
    ref_builder
        .update(make_stream(batches.clone()), ref_store.as_ref(), None)
        .await?;

    // Tight 256 KiB external pool with SlowStore to exercise concurrent flushes.
    let limit = 256 * 1024;
    let pool = PeakTrackingPool::fair(limit);
    let cand_dir = TempDir::default();
    let cand_store = make_local_store(&cand_dir);
    let slow_store = ControlledStore::slow(cand_store.clone(), Duration::from_millis(5));
    let mut cand_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(4),
    )
    .with_memory_pool(pool.clone());
    cand_builder
        .update(make_stream(batches), slow_store.as_ref(), None)
        .await?;

    assert_eq!(pool.reserved(), 0);
    assert_eq!(pool.infallible_grow_calls(), 0);
    assert!(
        pool.try_grow_denials() > 0,
        "expected reactive try_grow flushes"
    );
    assert!(
        cand_builder.memory_stats().reactive_flushes > 0,
        "expected reactive flushes under tight external pool"
    );
    assert!(pool.peak() <= limit);
    assert_bm25_parity(
        ref_store.clone(),
        cand_store.clone(),
        &["tok0x0", "tok199x39", "tok0x0 tok0x1"],
    )
    .await?;
    assert_phrase_parity(
        ref_store,
        cand_store,
        &["tok0x0 tok0x1", "tok199x38 tok199x39"],
    )
    .await?;

    // Single doc larger than external pool: MUST fail with ResourcesExhausted
    // and ZERO infallible `grow()` calls.
    let tiny_pool = PeakTrackingPool::greedy(16 * 1024);
    let big_doc = (0..2_000)
        .map(|i| format!("oversizetoken{i:04}"))
        .collect::<Vec<_>>()
        .join(" ");
    let err_dir = TempDir::default();
    let err_store = make_local_store(&err_dir);
    let mut err_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(2),
    )
    .with_memory_pool(tiny_pool.clone());
    let err = err_builder
        .update(
            make_stream(vec![make_batch(&[(7u64, big_doc)])]),
            err_store.as_ref(),
            None,
        )
        .await
        .expect_err("single doc > external pool must fail");
    assert!(
        err.to_string().contains("Resources exhausted")
            || err.to_string().contains("Failed to allocate")
            || matches!(err, Error::InvalidInput { .. }),
        "unexpected error on external pool exhaustion: {err:?}"
    );
    assert_eq!(
        tiny_pool.infallible_grow_calls(),
        0,
        "external pool must never call infallible grow()"
    );
    assert_eq!(tiny_pool.reserved(), 0, "pool must drain to 0 on error");
    Ok(())
}

/// Gate 1 R1 P1-4: Cancellation during a blocked write holds `Arc<SegmentLease>`
/// / pipeline supervisor reservation AFTER outer future abort until the blocked
/// writer releases its payload, then deterministically returns `pool.reserved()`
/// to `0`.
#[tokio::test]
async fn test_memory_pool_cancellation_during_blocked_write_holds_lease() -> Result<()> {
    // Part 1: Direct `InvertedIndexBuilder::update` cancellation during blocked write.
    let dir = TempDir::default();
    let local = make_local_store(&dir);
    let blocking_store = ControlledStore::blocking(local);

    let rows: Vec<(u64, String)> = (0..120u64)
        .map(|i| {
            let text = (0..30)
                .map(|j| format!("canceltok{i}x{j}"))
                .collect::<Vec<_>>()
                .join(" ");
            (i, text)
        })
        .collect();
    let batches: Vec<RecordBatch> = rows.chunks(20).map(make_batch).collect();

    let pool = PeakTrackingPool::fair(128 * 1024);
    let store_for_task = blocking_store.clone();
    let pool_for_task = pool.clone();
    let batches_clone = batches.clone();

    let handle = tokio::spawn(async move {
        let mut builder = InvertedIndexBuilder::new(
            InvertedIndexParams::default()
                .with_position(true)
                .num_workers(1),
        )
        .with_memory_pool(pool_for_task);
        builder
            .update(make_stream(batches_clone), store_for_task.as_ref(), None)
            .await
    });

    tokio::time::timeout(
        Duration::from_secs(10),
        blocking_store.write_started.notified(),
    )
    .await
    .expect("blocked write must start");
    assert!(
        pool.reserved() > 0,
        "pool.reserved() must stay > 0 while blocked write holds payload"
    );

    handle.abort();
    let _ = handle.await;
    blocking_store.write_release.notify_waiters();
    for _ in 0..50 {
        if pool.reserved() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        pool.reserved(),
        0,
        "pool.reserved() must return to 0 after standard build cancellation"
    );

    // Part 2: Post-abort retention via `pipeline::build` supervisor holding
    // an in-flight blocked write AFTER the outer future is aborted.
    let pipe_dir = TempDir::default();
    let pipe_local = make_local_store(&pipe_dir);
    let pipe_blocking = ControlledStore::blocking(pipe_local);
    let config = pipeline::Config::new(2 << 20, 1, 1, Some(64 << 10), None, None)?;
    let pipe_pool = PeakTrackingPool::fair(config.total_memory_bytes as usize);
    let pipe_store_for_task = pipe_blocking.clone();
    let pipe_pool_for_task = pipe_pool.clone();

    let pipe_handle = tokio::spawn(async move {
        let mut builder = InvertedIndexBuilder::new(
            InvertedIndexParams::default()
                .with_position(true)
                .num_workers(1),
        )
        .with_format_version(InvertedListFormatVersion::V3)
        .with_memory_pool(pipe_pool_for_task);
        builder
            .update_index_with_pipeline(
                make_stream(batches),
                pipe_store_for_task.as_ref(),
                Some(config),
            )
            .await
    });

    tokio::time::timeout(
        Duration::from_secs(10),
        pipe_blocking.write_started.notified(),
    )
    .await
    .expect("pipeline blocked write must start");

    // Abort the outer build future while the detached supervisor's write is blocked.
    pipe_handle.abort();
    let _ = pipe_handle.await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        pipe_pool.reserved() > 0,
        "pool.reserved() must remain > 0 AFTER outer future abort while detached write is still blocked"
    );

    // Now release the blocked writer: reservation must deterministically drop to 0.
    pipe_blocking.write_release.notify_waiters();
    for _ in 0..100 {
        if pipe_pool.reserved() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        pipe_pool.reserved(),
        0,
        "pipeline pool.reserved() must deterministically drop to 0 once blocked write finishes"
    );
    Ok(())
}

/// Gate 1 R1/R2 P1-3: Multi-run `pipeline::build` (`LANCE_FTS_PIPELINED_MERGE=1`)
/// with 2 producers + 1 merger ingesting many small docs totaling `> 4 * max_run_bytes`.
/// Cumulative `SegmentLease::max_bytes` flushes runs cleanly without `RunSender::send`
/// rejection, respects the `MemoryPool` ceiling, matches BM25 & phrase parity,
/// and drains `pool.reserved() == 0`.
#[tokio::test]
async fn test_memory_pool_pipelined_merge_cumulative_cap_and_zero_leak() -> Result<()> {
    let config = pipeline::Config::new(2 << 20, 2, 1, Some(128 << 10), None, None)?;
    assert!(config.run_memory_limit_bytes <= config.max_run_bytes);

    let rows: Vec<(u64, String)> = (0..600u64)
        .map(|i| {
            let text = (0..25)
                .map(|j| format!("pipe{i}x{j}"))
                .collect::<Vec<_>>()
                .join(" ");
            (i, text)
        })
        .collect();
    let batches: Vec<RecordBatch> = rows.chunks(30).map(make_batch).collect();

    let ref_dir = TempDir::default();
    let ref_store = make_local_store(&ref_dir);
    let mut ref_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(2),
    );
    ref_builder
        .update(make_stream(batches.clone()), ref_store.as_ref(), None)
        .await?;

    let pool = PeakTrackingPool::fair(config.total_memory_bytes as usize);
    let pipe_dir = TempDir::default();
    let pipe_store = make_local_store(&pipe_dir);
    let mut pipe_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(2),
    )
    .with_format_version(InvertedListFormatVersion::V3)
    .with_memory_pool(pool.clone());
    pipe_builder
        .update_index_with_pipeline(make_stream(batches), pipe_store.as_ref(), Some(config))
        .await?;
    pipe_builder
        .write_metadata(pipe_store.as_ref(), &pipe_builder.new_partitions)
        .await?;

    assert_eq!(pool.reserved(), 0, "pipeline pool must drain to 0");
    assert_eq!(pool.infallible_grow_calls(), 0);
    assert!(
        pool.peak() <= config.total_memory_bytes as usize,
        "pipeline peak {} exceeded total budget {}",
        pool.peak(),
        config.total_memory_bytes
    );
    assert_bm25_parity(
        ref_store.clone(),
        pipe_store.clone(),
        &["pipe0x0", "pipe599x24", "pipe0x0 pipe0x1"],
    )
    .await?;
    assert_phrase_parity(
        ref_store,
        pipe_store,
        &["pipe0x0 pipe0x1", "pipe599x23 pipe599x24"],
    )
    .await?;
    Ok(())
}

/// Gate 1 R3 P1-2: Standalone soft-oversize single document exceeding the entire
/// standalone pool succeeds under `FtsMemoryBroker` with `allow_soft_oversize=true`,
/// serializes via `DrainGuard`, flushes immediately, and drains `pool.reserved() == 0`.
#[tokio::test]
async fn test_memory_pool_standalone_soft_oversize_single_doc_and_drain() -> Result<()> {
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    let pool = PeakTrackingPool::fair(64 * 1024);
    let stats = Arc::new(FtsMemoryStats::default());
    let broker = FtsMemoryBroker::new(pool.clone(), 2, true, None, stats.clone());
    let stop = pipeline::Stop::default();
    let id_alloc = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let params = InvertedIndexParams::default().with_position(true);
    let tokenizer = params.build()?;
    let cfg = IndexWorkerConfig {
        with_position: true,
        format_version: InvertedListFormatVersion::V3,
        token_set_format: TokenSetFormat::default(),
        single_doc_memory_limit_bytes: None,
        write_options: PartitionWriteOptions::default(),
        block_size: params.block_size,
        coordinate_rank: 0,
        identity_column: ROW_ADDR,
        tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
    };

    let huge_doc = (0..1_200)
        .map(|i| format!("oversizesoft{i:04}"))
        .collect::<Vec<_>>()
        .join(" ");
    let small_doc = "alpha beta gamma delta".to_owned();

    let mut w1 = IndexWorker::new_with_broker(
        1,
        tokenizer.clone(),
        store.clone(),
        id_alloc.clone(),
        cfg,
        broker.clone(),
        stop.clone(),
    )
    .await?;
    let mut w2 = IndexWorker::new_with_broker(
        2,
        tokenizer,
        store.clone(),
        id_alloc,
        cfg,
        broker.clone(),
        stop.clone(),
    )
    .await?;

    let g1 = broker.new_ingest_guard();
    let g2 = broker.new_ingest_guard();
    let mut d1 = broker.subscribe_drain();
    let mut i1 = broker.subscribe_ingesting();
    let mut d2 = broker.subscribe_drain();
    let mut i2 = broker.subscribe_ingesting();

    w1.process_batch(make_batch(&[(1u64, small_doc)])).await?;

    let t1 = tokio::spawn(async move { w1.finish_with_coordination(g1, &mut d1, &mut i1).await });
    let t2 = tokio::spawn(async move {
        w2.process_batch(make_batch(&[(2u64, huge_doc)])).await?;
        w2.finish_with_coordination(g2, &mut d2, &mut i2).await
    });

    let (o1, o2) = tokio::try_join!(t1, t2).expect("tasks should not panic");
    let o1 = o1?;
    let o2 = o2?;

    assert!(
        stats.snapshot().drain_activations >= 1,
        "expected DrainGuard activation"
    );
    assert!(
        stats.snapshot().oversize_grants >= 1,
        "expected standalone soft-oversize grant"
    );
    assert!(
        stats.snapshot().reclaimed_finished_tails >= 1,
        "expected finished worker 1's tail to be reclaimed during worker 2's drain"
    );
    assert!(
        !o2.partitions.is_empty(),
        "oversized doc must be flushed immediately before releasing DrainGuard"
    );
    drop(o1);
    drop(o2);
    assert_eq!(
        pool.reserved(),
        0,
        "pool must drain to 0 after oversize flush"
    );
    Ok(())
}

/// Step 2A R1 P1-1: Positional `base_tokenizer("raw")` indexing `"abc"` then
/// `""` must NOT underflow fast-path prepayment (`RawTokenizer` emits 1 token
/// for `""`), and positional JSON (`lance_tokenizer("json")`, `base_tokenizer("raw")`)
/// must disable fast-path bounds and route through exact staging under a tight pool.
#[tokio::test]
async fn test_memory_pool_raw_empty_doc_and_positional_json_no_underflow() -> Result<()> {
    // Subcase (a): positional `raw` with `"abc"` followed by `""`.
    let raw_params = InvertedIndexParams::default()
        .base_tokenizer("raw".to_owned())
        .with_position(true)
        .num_workers(1);
    assert!(
        TokenizerExpansionBounds::from_params(&raw_params).is_some(),
        "plain text raw tokenizer should keep fast-path bounds"
    );
    let raw_rows = vec![
        (0u64, "abc".to_owned()),
        (1u64, "".to_owned()),
        (2u64, "def".to_owned()),
        (3u64, "".to_owned()),
    ];
    let raw_batch = make_batch(&raw_rows);

    let ref_dir = TempDir::default();
    let ref_store = make_local_store(&ref_dir);
    let mut ref_builder = InvertedIndexBuilder::new(raw_params.clone());
    ref_builder
        .update(
            make_stream(vec![raw_batch.clone()]),
            ref_store.as_ref(),
            None,
        )
        .await?;

    let raw_limit = 64 * 1024;
    let raw_pool = PeakTrackingPool::fair(raw_limit);
    let cand_dir = TempDir::default();
    let cand_store = make_local_store(&cand_dir);
    let mut cand_builder = InvertedIndexBuilder::new(raw_params).with_memory_pool(raw_pool.clone());
    cand_builder
        .update(make_stream(vec![raw_batch]), cand_store.as_ref(), None)
        .await?;

    assert_eq!(raw_pool.reserved(), 0);
    assert_eq!(raw_pool.infallible_grow_calls(), 0);
    assert!(raw_pool.peak() <= raw_limit);
    assert_bm25_parity(ref_store, cand_store, &["abc", "def"]).await?;

    // Subcase (b): positional JSON with `base_tokenizer("raw")` must disable
    // fast-path bounds (`None`) and succeed cleanly via exact staging.
    let json_params = InvertedIndexParams::default()
        .lance_tokenizer("json".to_owned())
        .base_tokenizer("raw".to_owned())
        .with_position(true)
        .num_workers(1);
    assert!(
        TokenizerExpansionBounds::from_params(&json_params).is_none(),
        "JSON tokenizer must disable fast-path expansion bounds"
    );
    let json_rows: Vec<(u64, String)> = (0..64u64)
        .map(|i| {
            let nested = format!(
                r#"{{"outer{i}":{{"inner{i}":{{"leafA":"valA{i}","leafB":"valB{i}","leafC":"valC{i}"}}}}}}"#
            );
            (i, nested)
        })
        .collect();
    let json_batch = make_batch(&json_rows);

    let json_limit = 128 * 1024;
    let json_pool = PeakTrackingPool::fair(json_limit);
    let json_dir = TempDir::default();
    let json_store = make_local_store(&json_dir);
    let mut json_builder =
        InvertedIndexBuilder::new(json_params).with_memory_pool(json_pool.clone());
    json_builder
        .update(make_stream(vec![json_batch]), json_store.as_ref(), None)
        .await?;

    assert_eq!(json_pool.reserved(), 0);
    assert_eq!(json_pool.infallible_grow_calls(), 0);
    assert!(json_pool.peak() <= json_limit);
    Ok(())
}

/// Step 2A R1 P1-2: `TokenDictionary::get_or_add` must use read-only `find`
/// before `insert_unique` so merging purely overlapping tokens into a
/// dictionary at exact `hashbrown 0.16.1` load-factor capacity (`len == cap`)
/// triggers ZERO table reallocation.
#[tokio::test]
async fn test_memory_pool_token_dictionary_overlapping_lookup_zero_growth_at_capacity() -> Result<()>
{
    let mut dest = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    dest.docs.append(0, 1);
    let mut idx = 0usize;
    // Grow until `dest.tokens` is at exact hashbrown load-factor boundary (`len == cap`)
    // with at least 1,000 tokens (e.g., 1,792 slots -> 320 KiB if erroneously doubled).
    loop {
        let tok = format!("ovtok{idx:05}");
        let tid = dest.tokens.get_or_add(&tok);
        let mut pl = PostingListBuilder::new_with_block_size(false, 128);
        pl.add(0, PositionRecorder::Count(1));
        assert_eq!(tid as usize, dest.posting_lists.len());
        dest.posting_lists.push(pl);
        idx += 1;
        if dest.tokens.len() >= 1_000 && dest.tokens.len() == dest.tokens.table_capacity() {
            break;
        }
    }
    let tokens_before = dest.tokens.memory_size();
    let cap_before = dest.tokens.table_capacity();
    assert_eq!(dest.tokens.len(), cap_before);

    // Build `incoming` containing ONLY overlapping tokens from `dest`.
    let mut incoming = InnerBuilder::new_with_format_version_and_block_size(
        1,
        false,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    incoming.docs.append(1, 200);
    for i in 0..200usize {
        let tok = format!("ovtok{i:05}");
        let _tid = incoming.tokens.get_or_add(&tok);
        let mut pl = PostingListBuilder::new_with_block_size(false, 128);
        pl.add(0, PositionRecorder::Count(1));
        incoming.posting_lists.push(pl);
    }

    let (retained, scratch) = dest.estimate_merge_admission_bytes(&incoming)?;
    let base_bytes = dest.memory_size() as usize + incoming.memory_size() as usize;
    let exact_limit = base_bytes + retained + scratch;

    let pool = PeakTrackingPool::fair(exact_limit);
    let broker = FtsMemoryBroker::new(
        pool.clone(),
        1,
        false,
        None,
        Arc::new(FtsMemoryStats::default()),
    );
    let mut d_lease = broker.new_tail_lease();
    d_lease.try_grow(dest.memory_size() as usize).unwrap();
    let mut i_lease = broker.new_tail_lease();
    i_lease.try_grow(incoming.memory_size() as usize).unwrap();

    let merged = merge_tail_partitions_with_parallelism(
        vec![
            TailPartition::new(dest, Some(d_lease)),
            TailPartition::new(incoming, Some(i_lease)),
        ],
        u64::MAX,
        1,
    )
    .await?;

    assert_eq!(merged.len(), 1);
    assert_eq!(
        merged[0].builder.tokens.memory_size(),
        tokens_before,
        "overlapping token merge at hashbrown load-factor boundary must allocate 0 dictionary bytes"
    );
    assert_eq!(merged[0].builder.tokens.table_capacity(), cap_before);
    assert!(pool.peak() <= exact_limit);
    drop(merged);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// Step 2A R1 P1-3: Single worker, `memory_limit_mb(1)`, non-positional single
/// doc with 9,000 distinct 8-byte terms (~770 KiB actual footprint) MUST succeed
/// (not false-reject due to power-of-two bulk `resize_with` overestimation).
#[tokio::test]
async fn test_memory_pool_9000_distinct_terms_fits_1mib_hard_limit() -> Result<()> {
    let doc = (1..=9_000usize)
        .map(|i| format!("t{i:07}"))
        .collect::<Vec<_>>()
        .join(" ");
    let batch = make_batch(&[(1u64, doc)]);

    let ref_dir = TempDir::default();
    let ref_store = make_local_store(&ref_dir);
    let mut ref_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .num_workers(1),
    );
    ref_builder
        .update(make_stream(vec![batch.clone()]), ref_store.as_ref(), None)
        .await?;

    let cand_dir = TempDir::default();
    let cand_store = make_local_store(&cand_dir);
    let mut cand_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .num_workers(1)
            .memory_limit_mb(1),
    );
    cand_builder
        .update(make_stream(vec![batch]), cand_store.as_ref(), None)
        .await?;

    assert_bm25_parity(ref_store, cand_store, &["t0000001", "t0009000"]).await?;
    Ok(())
}

/// Step 2A R1 P1-4: Deterministic `DrainGuard` retry quiescence race test.
/// Pass 0 starts while a sibling holds pool bytes (`started_quiesced == false`);
/// the sibling releases concurrently during pass 0 so `is_quiesced()` flips to
/// `true` before pass 0 fails. Pass 1 MUST retry and succeed (not fail with
/// `ResourcesExhausted`).
#[tokio::test]
async fn test_memory_pool_drain_retry_quiescence_race_succeeds() -> Result<()> {
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    // 128 KiB standalone soft pool with 2 workers.
    let pool = PeakTrackingPool::fair(128 * 1024);
    let stats = Arc::new(FtsMemoryStats::default());
    let broker = FtsMemoryBroker::new(pool.clone(), 2, true, None, stats.clone());
    let stop = pipeline::Stop::default();
    let id_alloc = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let params = InvertedIndexParams::default()
        .with_position(true)
        .num_workers(2);
    let tokenizer = params.build()?;
    let cfg = IndexWorkerConfig {
        with_position: true,
        format_version: InvertedListFormatVersion::V3,
        token_set_format: TokenSetFormat::default(),
        single_doc_memory_limit_bytes: None,
        write_options: PartitionWriteOptions::default(),
        block_size: params.block_size,
        coordinate_rank: 0,
        identity_column: ROW_ADDR,
        tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
    };

    // Hold ~100 KiB in a sibling worker lease so worker 2's initial attempt
    // triggers `DrainGuard` while `is_quiesced() == false`, then release the
    // sibling lease as soon as drain activates!
    let mut sibling_lease = broker.new_worker_lease(1, None);
    sibling_lease
        .try_grow(100 * 1024)
        .expect("100 KiB fits in 128 KiB pool");
    let mut drain_rx = broker.subscribe_drain();
    let sibling_task = tokio::spawn(async move {
        let _ = drain_rx.changed().await;
        sibling_lease.release_all();
    });

    // Worker 2 ingests a ~150 KiB doc (> 128 KiB pool): pass 0 starts with
    // sibling still holding 100 KiB -> sibling releases during drain -> pass 1
    // MUST run and grant standalone soft oversize cleanly!
    let big_doc = (0..1_800)
        .map(|i| format!("racetok{i:04}"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut w2 =
        IndexWorker::new_with_broker(2, tokenizer, store, id_alloc, cfg, broker.clone(), stop)
            .await?;
    let g2 = broker.new_ingest_guard();
    let mut d2 = broker.subscribe_drain();
    let mut i2 = broker.subscribe_ingesting();

    w2.process_batch(make_batch(&[(1u64, big_doc)])).await?;
    let out = w2.finish_with_coordination(g2, &mut d2, &mut i2).await?;
    sibling_task.await.expect("sibling task should not panic");

    let snap = stats.snapshot();
    assert!(snap.drain_activations >= 1);
    assert!(snap.oversize_grants >= 1);
    assert!(!out.partitions.is_empty());
    drop(out);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// Step 2A R1 P1-5: `pipeline::finish_tails` MUST enforce the active
/// `MemoryReservation` (not just `config.total_memory_bytes`). With
/// `config.total_memory_bytes = 128 MiB` and a 6 MiB `PeakTrackingPool`
/// reservation, merging a block-crossing positional tail requiring ~8 MiB
/// scratch MUST be denied, emitting 2 separate partitions with `peak <= 6 MiB`.
#[tokio::test]
async fn test_memory_pool_pipeline_finish_tails_enforces_pool_reservation() -> Result<()> {
    let mut dest = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    let tid = dest.tokens.get_or_add("hot");
    dest.posting_lists
        .push(PostingListBuilder::new_with_block_size(true, 128));
    for doc_id in 0..127u32 {
        dest.docs.append(doc_id as u64, 1);
        dest.posting_lists[tid as usize].add_occurrence(doc_id, 0)?;
        dest.posting_lists[tid as usize].finish_open_doc(doc_id)?;
    }

    let mut incoming = InnerBuilder::new_with_format_version_and_block_size(
        1,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V3,
        128,
    );
    let in_tid = incoming.tokens.get_or_add("hot");
    incoming
        .posting_lists
        .push(PostingListBuilder::new_with_block_size(true, 128));
    incoming.docs.append(127, 524_288);
    for pos in 0..524_288u32 {
        incoming.posting_lists[in_tid as usize].add_occurrence(0, pos)?;
    }
    incoming.posting_lists[in_tid as usize].finish_open_doc(0)?;

    let pool_limit = 6 << 20;
    let pool = PeakTrackingPool::fair(pool_limit);
    let dyn_pool: Arc<dyn MemoryPool> = pool.clone();
    let mut merge_reservation = MemoryConsumer::new("FTSPipelineMerge").register(&dyn_pool);
    merge_reservation.try_grow(pool_limit)?;

    // `config.total_memory_bytes` is 128 MiB (far larger than the 6 MiB pool).
    let config = pipeline::Config::new(128 << 20, 1, 1, Some(32 << 20), None, None)?;
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    let stop = pipeline::Stop::default();

    let output = pipeline::finish_tails(
        WorkerOutput::default(),
        vec![dest, incoming],
        store,
        config,
        Some(&mut merge_reservation),
        &stop,
    )
    .await?;

    assert_eq!(
        output.partitions.len(),
        2,
        "finish_tails must deny 8 MiB scratch merge when MemoryPool caps at 6 MiB"
    );
    assert!(
        pool.peak() <= pool_limit,
        "pool peak {} exceeded 6 MiB limit {}",
        pool.peak(),
        pool_limit
    );
    assert_eq!(pool.infallible_grow_calls(), 0);
    drop(merge_reservation);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// Step 2A R1 P1-6: Staged analyzer (`InvertedIndexParams::code()`) MUST keep
/// `worker.builder.outer_memory_size() + worker.builder_posting_bytes` equal to
/// `worker.builder.memory_size()` in `O(tokens_in_doc)` time (no `O(V)` scan).
#[tokio::test]
async fn test_memory_pool_staged_code_analyzer_incremental_size_tracking() -> Result<()> {
    let params = InvertedIndexParams::code()
        .with_position(true)
        .num_workers(1);
    assert!(
        TokenizerExpansionBounds::from_params(&params).is_none(),
        "code analyzer must exercise staged merge path"
    );
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    let pool = PeakTrackingPool::fair(16 << 20);
    let broker = FtsMemoryBroker::new(
        pool.clone(),
        1,
        false,
        None,
        Arc::new(FtsMemoryStats::default()),
    );
    let stop = pipeline::Stop::default();
    let id_alloc = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tokenizer = params.build()?;
    let cfg = IndexWorkerConfig {
        with_position: true,
        format_version: InvertedListFormatVersion::V3,
        token_set_format: TokenSetFormat::default(),
        single_doc_memory_limit_bytes: None,
        write_options: PartitionWriteOptions::default(),
        block_size: params.block_size,
        coordinate_rank: 0,
        identity_column: ROW_ADDR,
        tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
    };

    let mut worker =
        IndexWorker::new_with_broker(1, tokenizer, store, id_alloc, cfg, broker.clone(), stop)
            .await?;

    let rows: Vec<(u64, String)> = (0..200u64)
        .map(|i| {
            let code = format!(
                "pub fn computeAlphaBeta{i}(argFooBar{i}: usize, sharedCtx: &Context) -> Result<Vec<u8>> {{ let val{i} = sharedCtx.lookupItem(argFooBar{i}); Ok(vec![val{i} as u8]) }}"
            );
            (i, code)
        })
        .collect();
    for chunk in rows.chunks(25) {
        worker.process_batch(make_batch(chunk)).await?;
        assert_eq!(
            worker.builder.outer_memory_size() + worker.builder_posting_bytes,
            worker.builder.memory_size() as usize,
            "incremental builder_posting_bytes drifted from exact InnerBuilder::memory_size()"
        );
    }

    let guard = broker.new_ingest_guard();
    let mut drain_rx = broker.subscribe_drain();
    let mut ingesting_rx = broker.subscribe_ingesting();
    let out = worker
        .finish_with_coordination(guard, &mut drain_rx, &mut ingesting_rx)
        .await?;
    drop(out);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// Verifies the two-tier tail merge admission for BOTH non-positional and
/// positional builds:
/// 1. `conservative_merge_admission_bytes` is a sound upper bound over
///    `estimate_merge_admission_bytes` across inline tails, spilled tails,
///    full-block copies, and cross-boundary block flushes.
/// 2. On ample memory, the O(1) fast tier merges cleanly with exact incremental
///    `posting_bytes`/`total_posting_entries` and zero `try_grow_failures`.
/// 3. On a pool between the exact bound and the O(1) conservative bound, the
///    optimistic probe silently falls back to the exact admission pass with zero
///    spurious `try_grow_failures` or `merge_admission_denials`.
#[rstest::rstest]
#[case::without_positions(false)]
#[case::with_positions(true)]
#[tokio::test]
async fn test_two_tier_tail_merge_admission_sound_and_fallback(
    #[case] with_position: bool,
) -> Result<()> {
    let build_tail =
        |worker_id: u64, broker: Arc<FtsMemoryBroker>, row_start: u64, row_count: u64| async move {
            let dir = TempDir::default();
            let store = make_local_store(&dir);
            let id_alloc = Arc::new(std::sync::atomic::AtomicU64::new(worker_id * 100));
            let params = InvertedIndexParams::default().with_position(with_position);
            let tokenizer = params.build()?;
            let cfg = IndexWorkerConfig {
                with_position,
                format_version: InvertedListFormatVersion::V3,
                token_set_format: TokenSetFormat::default(),
                single_doc_memory_limit_bytes: None,
                write_options: PartitionWriteOptions::default(),
                block_size: params.block_size,
                coordinate_rank: 0,
                identity_column: ROW_ADDR,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
            };
            let stop = pipeline::Stop::default();
            let mut worker = IndexWorker::new_with_broker(
                worker_id,
                tokenizer,
                store,
                id_alloc,
                cfg,
                broker.clone(),
                stop,
            )
            .await?;
            let rows: Vec<(u64, String)> = (row_start..row_start + row_count)
                .map(|i| {
                    // Mix of hot shared tokens (flushes full blocks + crosses
                    // boundaries), warm tokens (spilled tails), repeated occurrences,
                    // and rare tokens (inline tails).
                    let text = format!(
                        "commonalpha commonbeta commonalpha warm{} rare{i}a rare{i}b",
                        i % 17
                    );
                    (i, text)
                })
                .collect();
            for chunk in rows.chunks(64) {
                worker.process_batch(make_batch(chunk)).await?;
            }
            let guard = broker.new_ingest_guard();
            let mut drain_rx = broker.subscribe_drain();
            let mut ingesting_rx = broker.subscribe_ingesting();
            let out = worker
                .finish_with_coordination(guard, &mut drain_rx, &mut ingesting_rx)
                .await?;
            Result::Ok(out.tail_partition.expect("non-empty tail partition"))
        };

    // Pass 1: ample memory -> O(1) fast tier admits directly.
    let ample_pool = PeakTrackingPool::fair(128 << 20);
    let ample_stats = Arc::new(FtsMemoryStats::default());
    let ample_broker = FtsMemoryBroker::new(ample_pool.clone(), 2, true, None, ample_stats.clone());
    let (tail_a, tail_b) = tokio::join!(
        build_tail(1, ample_broker.clone(), 0, 320),
        build_tail(2, ample_broker.clone(), 320, 320),
    );
    let tail_a = tail_a?;
    let tail_b = tail_b?;

    // Verify incrementally tracked stats match exact builder ground truth.
    let exact_a_pb: usize = tail_a
        .builder
        .posting_lists
        .iter()
        .map(|pl| pl.size() as usize)
        .sum();
    let exact_b_pb: usize = tail_b
        .builder
        .posting_lists
        .iter()
        .map(|pl| pl.size() as usize)
        .sum();
    let exact_a_entries: usize = tail_a.builder.posting_lists.iter().map(|pl| pl.len()).sum();
    let exact_b_entries: usize = tail_b.builder.posting_lists.iter().map(|pl| pl.len()).sum();
    assert_eq!(tail_a.posting_bytes, Some(exact_a_pb));
    assert_eq!(tail_b.posting_bytes, Some(exact_b_pb));
    assert_eq!(tail_a.total_posting_entries, Some(exact_a_entries));
    assert_eq!(tail_b.total_posting_entries, Some(exact_b_entries));
    let a_occ = tail_a
        .total_token_occurrences
        .expect("tracked token occurrences");
    let b_occ = tail_b
        .total_token_occurrences
        .expect("tracked token occurrences");
    assert!(a_occ >= exact_a_entries);
    assert!(b_occ >= exact_b_entries);
    let a_mem_before = tail_a.builder.memory_size() as usize;

    let (exact_retained, exact_scratch) = tail_a
        .builder
        .estimate_merge_admission_bytes(&tail_b.builder)?;
    let (fast_retained, fast_scratch) = tail_a.builder.conservative_merge_admission_bytes(
        &tail_b.builder,
        exact_a_pb,
        exact_b_pb,
        exact_a_entries + exact_b_entries,
        a_occ + b_occ,
        b_occ,
    );
    if !with_position {
        assert!(
            fast_retained >= exact_retained,
            "O(1) conservative retained bound ({fast_retained}) must upper-bound exact ({exact_retained}) for non-positional"
        );
    }
    assert!(
        fast_scratch >= exact_scratch,
        "O(1) conservative scratch bound ({fast_scratch}) must upper-bound exact ({exact_scratch}) for with_position={with_position}"
    );

    let merged_ample =
        merge_tail_partitions_with_parallelism(vec![tail_a, tail_b], u64::MAX, 1).await?;
    assert_eq!(merged_ample.len(), 1);
    let actual_retained_growth =
        (merged_ample[0].builder.memory_size() as usize).saturating_sub(a_mem_before);
    assert!(
        fast_retained >= actual_retained_growth,
        "O(1) conservative retained bound ({fast_retained}) must upper-bound actual retained growth ({actual_retained_growth}) for with_position={with_position}"
    );
    assert_eq!(
        merged_ample[0].memory_size(),
        merged_ample[0].builder.memory_size(),
        "incremental posting_bytes after O(1) merge must match exact memory_size()"
    );
    let exact_merged_entries: usize = merged_ample[0]
        .builder
        .posting_lists
        .iter()
        .map(|pl| pl.len())
        .sum();
    assert_eq!(
        merged_ample[0].total_posting_entries,
        Some(exact_merged_entries)
    );
    assert_eq!(ample_stats.snapshot().try_grow_failures, 0);
    assert_eq!(ample_stats.snapshot().merge_admission_denials, 0);
    drop(merged_ample);
    assert_eq!(ample_pool.reserved(), 0);

    // Pass 2: pool sized strictly between exact bound and O(1) conservative bound
    // -> optimistic O(1) probe declines silently and exact pass succeeds with 0 failures!
    let build_pool = PeakTrackingPool::fair(128 << 20);
    let build_broker = FtsMemoryBroker::new(
        build_pool,
        2,
        true,
        None,
        Arc::new(FtsMemoryStats::default()),
    );
    let (tail_c, tail_d) = tokio::join!(
        build_tail(1, build_broker.clone(), 0, 320),
        build_tail(2, build_broker.clone(), 320, 320),
    );
    let (mut tail_c, mut tail_d) = (tail_c?, tail_d?);
    let base_bytes = tail_c.builder.memory_size() as usize + tail_d.builder.memory_size() as usize;
    let exact_total = exact_retained + exact_scratch;
    let fast_total = fast_retained + fast_scratch;
    assert!(
        fast_total > exact_total,
        "test expects conservative bound ({fast_total}) > exact bound ({exact_total}) to exercise fallback"
    );

    let fallback_pool = PeakTrackingPool::fair(base_bytes + exact_total);
    let fallback_stats = Arc::new(FtsMemoryStats::default());
    let fallback_broker = FtsMemoryBroker::new(
        fallback_pool.clone(),
        1,
        false,
        None,
        fallback_stats.clone(),
    );
    let mut lease_c = fallback_broker.new_tail_lease();
    lease_c
        .try_grow(tail_c.builder.memory_size() as usize)
        .unwrap();
    let mut lease_d = fallback_broker.new_tail_lease();
    lease_d
        .try_grow(tail_d.builder.memory_size() as usize)
        .unwrap();
    tail_c.lease = Some(lease_c);
    tail_d.lease = Some(lease_d);

    let merged_fallback =
        merge_tail_partitions_with_parallelism(vec![tail_c, tail_d], u64::MAX, 1).await?;
    assert_eq!(merged_fallback.len(), 1);
    assert_eq!(
        fallback_stats.snapshot().try_grow_failures,
        0,
        "optimistic O(1) fallback must not pollute try_grow_failures when exact pass admits"
    );
    assert_eq!(fallback_stats.snapshot().merge_admission_denials, 0);
    drop(merged_fallback);
    assert_eq!(fallback_pool.reserved(), 0);
    Ok(())
}

/// Step 2A R5 P1 regression: Doc 0 doubles `tail_positions.encoded_bytes` to
/// >= 8 KiB via `index_doc_into_empty_builder_reserved`, subsequent fast-path
/// docs fill the existing `8 KiB` capacity with `delta == 0`, and a 1-token
/// fast-path doc triggers the `8 KiB -> 16 KiB` capacity doubling. Because
/// `max_single_doc_nested_growth_bound()` is capacity-based across all writers,
/// `credit_lease` never underflows and `builder_lease.bytes()` stays exact.
#[tokio::test]
async fn test_positional_capacity_based_nested_bound_after_doc0_and_zero_delta_fills() -> Result<()>
{
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    let pool_limit = 4 * 1024 * 1024;
    let pool = PeakTrackingPool::fair(pool_limit);
    let stats = Arc::new(FtsMemoryStats::default());
    let broker = FtsMemoryBroker::new(pool.clone(), 1, false, None, stats);
    let stop = pipeline::Stop::default();
    let id_alloc = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let params = InvertedIndexParams::default().with_position(true);
    let tokenizer = params.build()?;
    let cfg = IndexWorkerConfig {
        with_position: true,
        format_version: InvertedListFormatVersion::V3,
        token_set_format: TokenSetFormat::default(),
        single_doc_memory_limit_bytes: Some(pool_limit as u64),
        write_options: PartitionWriteOptions::default(),
        block_size: params.block_size,
        coordinate_rank: 0,
        identity_column: ROW_ADDR,
        tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
    };

    // Probe on a standalone PostingListBuilder to find the exact occurrence
    // counts (allocator/Vec-growth independent) where doc 0 doubles
    // `encoded_bytes` to >= 8 KiB, doc 1 fills the remaining capacity with
    // `delta == 0`, and doc 2 (a single `"alpha"`) triggers the >= 8 KiB
    // capacity doubling.
    let mut probe = PostingListBuilder::new_with_block_size(true, 128);
    let mut doc0_occ = 0usize;
    let mut pos = 0u32;
    while (probe.size() as usize) < 8_192 {
        probe.add_occurrence(0, pos)?;
        pos += 8;
        doc0_occ += 1;
    }
    probe.finish_open_doc(0)?;
    let mut fill_occ = 0usize;
    pos = 0;
    loop {
        let before = probe.size() as usize;
        probe.add_occurrence(1, pos)?;
        if probe.size() as usize > before {
            break;
        }
        pos += 8;
        fill_occ += 1;
    }
    assert!(
        fill_occ >= 128,
        "doc 1 must perform substantial delta==0 fills (got {fill_occ})"
    );

    let mut worker =
        IndexWorker::new_with_broker(1, tokenizer, store, id_alloc, cfg, broker, stop).await?;

    // Doc 0: `"alpha"` every 8 tokens (delta = 8 -> 4 bits/pos -> 65 B per
    // 128-pos packed block) doubles `encoded_bytes` capacity to >= 8 KiB while
    // leaving ~4 KiB of slack (`len + 513 < cap`).
    let block_repeat = "alpha b c d e f g h ";
    let doc0 = block_repeat.repeat(doc0_occ);
    worker.process_batch(make_batch(&[(0u64, doc0)])).await?;

    let alpha_tid = worker
        .builder
        .tokens
        .get_bytes(b"alpha")
        .expect("alpha token present") as usize;
    let size_after_doc0 = worker.builder.posting_lists[alpha_tid].size() as usize;
    assert!(
        size_after_doc0 >= 8_192,
        "doc 0 must grow alpha posting list to >= 8 KiB (got {size_after_doc0})"
    );
    assert!(
        worker.builder.max_posting_nested_growth_bytes >= 8_192,
        "capacity-based nested bound after doc 0 must cover full 8 KiB capacity (got {})",
        worker.builder.max_posting_nested_growth_bytes
    );
    assert_eq!(
        worker.builder_lease.bytes(),
        worker.builder.memory_size() as usize
    );

    // Doc 1 (fast path): fills remaining `encoded_bytes` capacity and
    // `pending_deltas` to 127/128 with `delta == 0` on every occurrence.
    let fill_doc = block_repeat.repeat(fill_occ);
    worker
        .process_batch(make_batch(&[(1u64, fill_doc)]))
        .await?;
    let size_before_single = worker.builder.posting_lists[alpha_tid].size() as usize;
    assert_eq!(
        size_before_single, size_after_doc0,
        "fill doc must stay inside the existing >= 8 KiB encoded_bytes capacity (delta == 0)"
    );
    assert_eq!(
        worker.builder_lease.bytes(),
        worker.builder.memory_size() as usize
    );

    // Doc 2 (1-token fast-path doc): pushes the 128th pending delta, flushing
    // a 65 B packed block into `encoded_bytes` and doubling capacity by >= 8 KiB.
    // Must not underflow `credit_lease` and must keep `builder_lease` exact.
    worker
        .process_batch(make_batch(&[(2u64, "alpha".to_owned())]))
        .await?;
    let size_after_single = worker.builder.posting_lists[alpha_tid].size() as usize;
    assert!(
        size_after_single >= size_before_single + 8_192,
        "1-token fast-path doc must trigger the >= 8 KiB doubling (before={size_before_single}, after={size_after_single})"
    );
    assert_eq!(
        worker.builder_lease.bytes(),
        worker.builder.memory_size() as usize,
        "builder_lease must stay exact after 1-token doubling"
    );
    assert!(pool.peak() <= pool_limit);
    drop(worker);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

/// Step 2A r7 Finding 1 regression: single-token `TokenDictionary` insertion
/// uses `Vec::extend_from_slice` (bulk reserve), so a 160 KiB raw ASCII token
/// fits the 256 KiB per-worker single-doc limit under `memory_limit_mb(1)` /
/// `num_workers(4)` without an over-conservative power-of-two 256 KiB estimate.
#[tokio::test]
async fn test_memory_pool_single_160kib_raw_token_fits_256kib_worker_limit() -> Result<()> {
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    let params = InvertedIndexParams::default()
        .base_tokenizer("raw".to_owned())
        .with_position(false)
        .max_token_length(None)
        .stem(false)
        .memory_limit_mb(1)
        .num_workers(4);
    let mut builder = InvertedIndexBuilder::new(params);
    let big_token = "a".repeat(160 * 1024);
    let batch = make_batch(&[(0u64, big_token)]);
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        futures::stream::iter(vec![Ok(batch)]),
    ));
    builder.update(stream, store.as_ref(), None).await?;
    assert_eq!(builder.new_partitions.len(), 1);
    Ok(())
}

/// Step 2A r7 Finding 2 regression: without an unconditional private worker
/// flush watermark, repeated identical 128 KiB raw documents under
/// `memory_limit_mb(1)` / `num_workers(4)` coalesce into one token dictionary
/// entry and one partition with zero spurious flushes.
#[tokio::test]
async fn test_memory_pool_repeated_128kib_raw_docs_coalesce_without_private_cap() -> Result<()> {
    let dir = TempDir::default();
    let store = make_local_store(&dir);
    let params = InvertedIndexParams::default()
        .base_tokenizer("raw".to_owned())
        .with_position(false)
        .max_token_length(None)
        .stem(false)
        .memory_limit_mb(1)
        .num_workers(4);
    let mut builder = InvertedIndexBuilder::new(params);
    let doc = "b".repeat(128 * 1024);
    let docs: Vec<(u64, String)> = (0..8u64).map(|i| (i, doc.clone())).collect();
    let batch = make_batch(&docs);
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        futures::stream::iter(vec![Ok(batch)]),
    ));
    builder.update(stream, store.as_ref(), None).await?;
    assert_eq!(
        builder.new_partitions.len(),
        1,
        "identical 128 KiB raw documents must coalesce into one partition instead of flushing per row"
    );
    assert_eq!(builder.memory_stats().reactive_flushes, 0);
    Ok(())
}

/// Pool-backed constrained-cgroup flush headroom: verifies that
/// `FlushHeadroomPolicy` reserves both fixed write buffers and
/// partition-proportional serialization headroom directly inside DataFusion's
/// `MemoryPool` (no private worker watermark), prevents a single worker from
/// monopolizing the pool when siblings are idle, preserves single-document
/// feasibility up to `pool / num_workers`, and releases back to 0 on drop.
#[tokio::test]
async fn test_flush_headroom_pool_backed_admission_and_zero_leak() -> Result<()> {
    let pool_limit = 4 * 1024 * 1024; // 4 MiB across 4 workers
    let fixed_bytes = 1024 * 1024; // 1 MiB (pool_limit / 4)
    let pool = PeakTrackingPool::fair(pool_limit);
    let stats = Arc::new(FtsMemoryStats::default());
    let broker = FtsMemoryBroker::new_with_flush_headroom(
        pool.clone(),
        4,
        false,
        None,
        super::memory_pool::FlushHeadroomPolicy {
            fixed_bytes,
            max_worker_multiplier: 2,
        },
        stats.clone(),
    );

    // A single worker can reserve up to `(pool_limit - fixed_bytes) / 3 = 1 MiB`
    // (preserving full `pool_limit / 4` single-document feasibility), while
    // reserving `1 MiB + 2*1 MiB + 1 MiB = 4 MiB` directly in `MemoryPool`.
    let mut w1 = broker.new_worker_lease(1, None);
    w1.try_grow(1024 * 1024).unwrap();
    assert_eq!(pool.reserved(), 4 * 1024 * 1024);

    // Attempting to monopolize more while siblings are idle is denied by
    // `MemoryPool::try_grow` (`AcquireError::Exhausted`), NOT a private cap.
    let err = w1.try_grow(64 * 1024).unwrap_err();
    assert!(
        matches!(err, super::memory_pool::AcquireError::Exhausted(_)),
        "expected real pool denial, got {err:?}"
    );
    assert_eq!(stats.snapshot().try_grow_failures, 1);

    // Shrinking worker 1 releases both active bytes and proportional headroom.
    w1.shrink_to(512 * 1024);
    assert_eq!(pool.reserved(), 512 * 1024 + 2 * 512 * 1024 + fixed_bytes);

    // A second worker up to 512 KiB adds ONLY its own bytes (max_worker stays
    // 512 KiB), proving shared headroom rather than per-worker static carving.
    let mut w2 = broker.new_worker_lease(2, None);
    w2.try_grow(512 * 1024).unwrap();
    assert_eq!(pool.reserved(), 1024 * 1024 + 2 * 512 * 1024 + fixed_bytes);

    // Converting worker 1 to a tail shrinks flush headroom automatically, and
    // dropping all leases returns `pool.reserved()` to 0 with peak <= pool_limit.
    w1.convert_to_tail();
    assert_eq!(
        pool.reserved(),
        512 * 1024 + 512 * 1024 + 2 * 512 * 1024 + fixed_bytes
    );
    drop(w2);
    assert_eq!(pool.reserved(), 512 * 1024);
    drop(w1);
    assert_eq!(pool.reserved(), 0);
    assert!(pool.peak() <= pool_limit);
    Ok(())
}

/// Step 2B r3 regression: default constrained-cgroup builds (`memory_limit_mb`
/// unset) already halve `limit / 4` to `limit / 8` in `memory.rs`, so
/// `resolve_flush_headroom_policy` must NOT double-reserve flush headroom on
/// top of that already-halved pool, while explicit `memory_limit_mb` inside a
/// constrained cgroup still reserves pool-backed flush headroom capped at
/// `pool_limit / 8` fixed bytes.
#[test]
fn test_resolve_flush_headroom_policy_skips_already_halved_default_cgroup() {
    let default_params = InvertedIndexParams::default();
    let default_2w = super::memory::resolve_build_memory_policy_for_limit(
        &default_params,
        2,
        None,
        2048,
        None,
        4,
        Some(256 << 20),
    );
    assert_eq!(
        super::resolve_flush_headroom_policy(&default_2w, MemoryLimit::Finite(32 << 20), 2),
        super::memory_pool::FlushHeadroomPolicy::default(),
    );
    let default_4w = super::memory::resolve_build_memory_policy_for_limit(
        &default_params,
        4,
        None,
        2048,
        None,
        4,
        Some(256 << 20),
    );
    assert_eq!(
        super::resolve_flush_headroom_policy(&default_4w, MemoryLimit::Finite(32 << 20), 4),
        super::memory_pool::FlushHeadroomPolicy::default(),
    );

    let explicit_64m = InvertedIndexParams::default().memory_limit_mb(64);
    let explicit_cg256 = super::memory::resolve_build_memory_policy_for_limit(
        &explicit_64m,
        4,
        None,
        2048,
        None,
        4,
        Some(256 << 20),
    );
    assert_eq!(
        super::resolve_flush_headroom_policy(&explicit_cg256, MemoryLimit::Finite(64 << 20), 4),
        super::memory_pool::FlushHeadroomPolicy {
            fixed_bytes: 8 << 20,
            max_worker_multiplier: 2,
        },
    );

    // Even inside a 512 MiB cgroup where write_buffer + posting_batch = 16 MiB,
    // fixed_bytes is capped at pool_limit / 8 = 8 MiB.
    let explicit_cg512 = super::memory::resolve_build_memory_policy_for_limit(
        &explicit_64m,
        4,
        None,
        2048,
        None,
        4,
        Some(512 << 20),
    );
    assert_eq!(
        super::resolve_flush_headroom_policy(&explicit_cg512, MemoryLimit::Finite(64 << 20), 4),
        super::memory_pool::FlushHeadroomPolicy {
            fixed_bytes: 8 << 20,
            max_worker_multiplier: 2,
        },
    );

    // Uncapped host: always zero flush headroom.
    let uncapped = super::memory::resolve_build_memory_policy_for_limit(
        &InvertedIndexParams::default().memory_limit_mb(2048),
        4,
        None,
        2048,
        None,
        4,
        None,
    );
    assert_eq!(
        super::resolve_flush_headroom_policy(&uncapped, MemoryLimit::Finite(2048 << 20), 4),
        super::memory_pool::FlushHeadroomPolicy::default(),
    );
}
