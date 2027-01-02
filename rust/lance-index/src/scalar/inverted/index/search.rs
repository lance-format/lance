// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::partition::{CursorPruningOptions, FuzzyAutomaton};
use super::*;
use crate::scalar::inverted::documents::{CachedRowAddressOrder, ResidentAddressProjection};
use crate::scalar::inverted::search_memory::{
    FtsSearchMemory, FtsSearchResults, reserve_bytes, reserve_heap, reserve_vec,
};
use crate::scalar::inverted::wand::{
    CompetitiveFloorMode, DeferredTieConfig, PostingSeed, SPARSE_TIE_SIDECAR_MAX_ENTRIES,
    atomic_store_max_f32, unboosted_floor,
};
use crate::scalar::lance_format::index_payload_budget;
use datafusion_execution::memory_pool::{MemoryLimit, MemoryPool, MemoryReservation};
use lance_core::utils::address::RowAddress;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use tokio::sync::{OwnedMutexGuard, OwnedSemaphorePermit, Semaphore};

/// Zero-I/O priority bucket for cursor-guided partition ordering under
/// `(score DESC, _rowaddr ASC)` search-after pagination:
/// - Bucket 0: straddles `cursor_row_addr` with live rows `> cursor_row_addr`
/// - Bucket 1: strictly after `cursor_row_addr` (`min_addr ASC`)
/// - Bucket 2: hull unknown / unloaded (never triggers I/O)
/// - Bucket 3: strictly `<= cursor_row_addr` (`max_addr DESC`; skipped if
///   Buckets 0/1 saturate the cursor score tier)
#[inline]
fn cursor_hull_bucket(hull: Option<(u64, u64)>, cursor_row_addr: u64) -> (u8, u64) {
    match hull {
        Some((min_addr, max_addr)) if min_addr <= cursor_row_addr && max_addr > cursor_row_addr => {
            (0, min_addr)
        }
        Some((min_addr, _)) if min_addr > cursor_row_addr => (1, min_addr),
        None => (2, 0),
        Some((_, max_addr)) => (3, u64::MAX - max_addr),
    }
}

/// True when a sibling partition has already filled `limit` candidates at the
/// exact cursor score tier with `_rowaddr <= kth`, proving no document in a
/// partition with `hull` can beat them.
#[inline]
fn cursor_hull_pruned(
    hull: Option<(u64, u64)>,
    cursor: crate::scalar::inverted::query::FtsSearchAfter,
    shared_kth: &AtomicU64,
) -> bool {
    let Some((min_addr, max_addr)) = hull else {
        return false;
    };
    let kth = shared_kth.load(std::sync::atomic::Ordering::Acquire);
    kth < u64::MAX && (max_addr <= cursor.row_addr || min_addr > kth)
}

/// Merge a bounded sub-window's rescored `(DocId, raw_score)` hits into a
/// partition-wide running top-`limit` vector ordered by
/// `(canonical_score DESC, row_addr ASC, doc_id ASC)`.
///
/// Non-finite canonical scores and deleted `DocId` slots are filtered out so
/// they can never occupy a bounded top-`limit` slot. Both `merged` and
/// `incoming` hold explicit `FtsSearchMemory` reservations while live.
fn merge_monotonic_run_results(
    merged: &mut FtsSearchResults<(DocId, f32, u64)>,
    incoming: FtsSearchResults<(DocId, f32)>,
    address_projection: &ResidentAddressProjection,
    limit: usize,
    boost: f32,
    memory: Option<&FtsSearchMemory>,
) -> Result<()> {
    let canonical_score =
        |raw: f32| normalize_fts_score(if boost == 1.0 { raw } else { raw * boost });
    let cmp_row = |a: &(DocId, f32, u64), b: &(DocId, f32, u64)| {
        canonical_score(b.1)
            .total_cmp(&canonical_score(a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.get().cmp(&b.0.get()))
    };
    let (incoming_raw, incoming_mem) = incoming.into_parts();
    let mut incoming_rows = FtsSearchResults::with_capacity(incoming_raw.len(), memory)?;
    for (doc_id, raw_score) in incoming_raw {
        if !canonical_score(raw_score).is_finite() {
            continue;
        }
        if let Some(row_addr) = address_projection.address(doc_id) {
            incoming_rows.rows.push((doc_id, raw_score, row_addr));
        }
    }
    drop(incoming_mem);
    if incoming_rows.rows.is_empty() {
        return Ok(());
    }
    incoming_rows.rows.sort_unstable_by(cmp_row);
    let out_len = merged
        .rows
        .len()
        .saturating_add(incoming_rows.rows.len())
        .min(limit);
    let mut next = FtsSearchResults::with_capacity(out_len, memory)?;
    let (mut i, mut j) = (0usize, 0usize);
    while next.rows.len() < out_len {
        match (merged.rows.get(i), incoming_rows.rows.get(j)) {
            (Some(a), Some(b)) => {
                if cmp_row(a, b) != std::cmp::Ordering::Greater {
                    next.rows.push(*a);
                    i += 1;
                } else {
                    next.rows.push(*b);
                    j += 1;
                }
            }
            (Some(a), None) => {
                next.rows.push(*a);
                i += 1;
            }
            (None, Some(b)) => {
                next.rows.push(*b);
                j += 1;
            }
            (None, None) => break,
        }
    }
    drop(incoming_rows);
    *merged = next;
    Ok(())
}

async fn acquire_opt_permit(permits: &Option<Arc<Semaphore>>) -> Option<OwnedSemaphorePermit> {
    match permits {
        Some(semaphore) => Some(
            Arc::clone(semaphore)
                .acquire_owned()
                .await
                .expect("semaphore is never closed"),
        ),
        None => None,
    }
}

const LANCE_FTS_REUSE_PREPARED_SCORER_ENV: &str = "LANCE_FTS_REUSE_PREPARED_SCORER";

struct WindowPreFilter(Arc<RowAddrMask>);

#[async_trait::async_trait]
impl PreFilter for WindowPreFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        self.0.clone()
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.0.selected_indices(row_ids)
    }
}

/// Segment BM25 statistics read without I/O, with the dictionary lookups they
/// were derived from.
#[derive(Debug, PartialEq)]
pub(in crate::scalar::inverted) struct LoadedTermStats {
    /// `(total_tokens, num_docs, per_term_doc_freq)`
    pub(in crate::scalar::inverted) stats: (u64, usize, Vec<usize>),
    /// Partition-major token ids: `token_ids[partition * terms.len() + term]`.
    pub(in crate::scalar::inverted) token_ids: Box<[Option<u32>]>,
}

/// The ranking key can differ from the stored identifier returned to the plan.
struct ExactCandidate {
    rank: RankedScoredDoc,
    output_id: u64,
    coordinate_charge: Option<MemoryReservation>,
}

impl Ord for ExactCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank.cmp(&other.rank)
    }
}

impl PartialOrd for ExactCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ExactCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for ExactCandidate {}

#[cfg(test)]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct DeferredSearchTestStats {
    pub overflow_count: usize,
    pub replay_count: usize,
    pub posting_refetch_count: usize,
    pub max_in_flight_partitions: usize,
    pub max_in_flight_phase2_address_reads: usize,
    pub replayed_partition_ordinals: Vec<usize>,
    pub last_overflow_reason: Option<crate::scalar::inverted::wand::SidecarOverflowReason>,
}

#[cfg(test)]
mod deferred_test_stats {
    use super::DeferredSearchTestStats;
    use crate::scalar::inverted::wand::SidecarOverflowReason;
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    pub(super) struct AtomicDeferredSearchStats {
        overflow_count: AtomicUsize,
        replay_count: AtomicUsize,
        posting_refetch_count: AtomicUsize,
        in_flight_partitions: AtomicUsize,
        max_in_flight_partitions: AtomicUsize,
        in_flight_phase2_address_reads: AtomicUsize,
        max_in_flight_phase2_address_reads: AtomicUsize,
        replayed_ordinals: Mutex<Vec<usize>>,
        // 0 = None, 1 = EntryCap, 2 = ByteCap
        last_overflow_reason: AtomicU8,
        pub(super) caps: Option<(usize, usize)>,
    }

    impl AtomicDeferredSearchStats {
        fn with_caps(caps: Option<(usize, usize)>) -> Self {
            Self {
                caps,
                ..Self::default()
            }
        }

        pub(super) fn record_overflow(&self, count: usize, reason: Option<SidecarOverflowReason>) {
            if count > 0 {
                self.overflow_count.fetch_add(count, Ordering::Relaxed);
            }
            if let Some(reason) = reason {
                let encoded = match reason {
                    SidecarOverflowReason::EntryCap => 1,
                    SidecarOverflowReason::ByteCap => 2,
                };
                self.last_overflow_reason.store(encoded, Ordering::Relaxed);
            }
        }

        fn snapshot(&self) -> DeferredSearchTestStats {
            let last_overflow_reason = match self.last_overflow_reason.load(Ordering::SeqCst) {
                1 => Some(SidecarOverflowReason::EntryCap),
                2 => Some(SidecarOverflowReason::ByteCap),
                _ => None,
            };
            let replayed_partition_ordinals = self
                .replayed_ordinals
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default();
            DeferredSearchTestStats {
                overflow_count: self.overflow_count.load(Ordering::SeqCst),
                replay_count: self.replay_count.load(Ordering::SeqCst),
                posting_refetch_count: self.posting_refetch_count.load(Ordering::SeqCst),
                max_in_flight_partitions: self.max_in_flight_partitions.load(Ordering::SeqCst),
                max_in_flight_phase2_address_reads: self
                    .max_in_flight_phase2_address_reads
                    .load(Ordering::SeqCst),
                replayed_partition_ordinals,
                last_overflow_reason,
            }
        }
    }

    tokio::task_local! {
        static SCOPED: Arc<AtomicDeferredSearchStats>;
    }

    pub(super) async fn scope<F, T>(
        caps: Option<(usize, usize)>,
        fut: F,
    ) -> (T, DeferredSearchTestStats)
    where
        F: std::future::Future<Output = T>,
    {
        let stats = Arc::new(AtomicDeferredSearchStats::with_caps(caps));
        let out = SCOPED.scope(stats.clone(), fut).await;
        let snap = stats.snapshot();
        (out, snap)
    }

    pub(super) fn current() -> Option<Arc<AtomicDeferredSearchStats>> {
        SCOPED.try_with(Arc::clone).ok()
    }

    pub(super) fn record_replay(partition_ordinal: usize) {
        let _ = SCOPED.try_with(|s| {
            s.replay_count.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = s.replayed_ordinals.lock() {
                guard.push(partition_ordinal);
            }
        });
    }

    pub(super) fn record_posting_refetch() {
        let _ = SCOPED.try_with(|s| {
            s.posting_refetch_count.fetch_add(1, Ordering::Relaxed);
        });
    }

    pub(super) struct InFlightPartitionGuard(Option<Arc<AtomicDeferredSearchStats>>);

    impl InFlightPartitionGuard {
        pub(super) fn enter() -> Self {
            let scoped = SCOPED.try_with(Arc::clone).ok();
            if let Some(stats) = scoped.as_ref() {
                let cur = stats.in_flight_partitions.fetch_add(1, Ordering::AcqRel) + 1;
                stats
                    .max_in_flight_partitions
                    .fetch_max(cur, Ordering::AcqRel);
            }
            Self(scoped)
        }
    }

    impl Drop for InFlightPartitionGuard {
        fn drop(&mut self) {
            if let Some(stats) = self.0.as_ref() {
                stats.in_flight_partitions.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    pub(super) struct InFlightPhase2AddressReadGuard(Option<Arc<AtomicDeferredSearchStats>>);

    impl InFlightPhase2AddressReadGuard {
        pub(super) fn enter() -> Self {
            let scoped = SCOPED.try_with(Arc::clone).ok();
            if let Some(stats) = scoped.as_ref() {
                let cur = stats
                    .in_flight_phase2_address_reads
                    .fetch_add(1, Ordering::AcqRel)
                    + 1;
                stats
                    .max_in_flight_phase2_address_reads
                    .fetch_max(cur, Ordering::AcqRel);
            }
            Self(scoped)
        }
    }

    impl Drop for InFlightPhase2AddressReadGuard {
        fn drop(&mut self) {
            if let Some(stats) = self.0.as_ref() {
                stats
                    .in_flight_phase2_address_reads
                    .fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

/// Pre-charge incremental `PostingSeed` metadata and owned token buffers
/// before extracting immutable seeds from `postings`. `PostingIterator::to_seed()`
/// clones `QueryPosting`, whose `CompressedPostingList` already retains its
/// `Arc`-backed query pins, so immutable posting payloads are never double-charged.
fn extract_posting_seeds(
    postings: &[PostingIterator],
    memory: Option<&FtsSearchMemory>,
) -> Result<(Vec<PostingSeed>, Option<MemoryReservation>)> {
    let seed_memory = memory.map(FtsSearchMemory::reservation);
    let pre_seed_bytes: usize = postings
        .iter()
        .map(PostingIterator::seed_memory_bytes)
        .sum();
    reserve_bytes(seed_memory.as_ref(), pre_seed_bytes)?;
    let mut seeds = Vec::with_capacity(postings.len());
    for posting in postings {
        if let Some(seed) = posting.to_seed() {
            seeds.push(seed);
        }
    }
    let actual_seed_bytes = seeds
        .capacity()
        .saturating_mul(std::mem::size_of::<PostingSeed>())
        .saturating_add(seeds.iter().map(PostingSeed::token_capacity).sum::<usize>());
    if let Some(extra) = actual_seed_bytes.checked_sub(pre_seed_bytes)
        && extra > 0
    {
        reserve_bytes(seed_memory.as_ref(), extra)?;
    }
    Ok((seeds, seed_memory))
}

/// Shared partition scoring input loader (postings, optional tiebreak
/// coordinates, and pinned document lengths) reused across deferred Phase 1,
/// standard Phase 1, and Phase 2A fetched overflow replay.
#[allow(clippy::too_many_arguments)]
async fn load_partition_scoring_inputs(
    part: &InvertedPartition,
    documents: &crate::scalar::inverted::documents::PartitionDocuments,
    tokens: &Tokens,
    params: &FtsSearchParams,
    operator: Operator,
    metrics: &dyn MetricsCollector,
    partition_term_ids: Option<super::search_candidates::PartitionTermIds<'_>>,
    memory: Option<&FtsSearchMemory>,
    load_coordinates: bool,
) -> Result<
    Option<(
        FetchedPostings,
        (Vec<arrow_array::UInt32Array>, Option<MemoryReservation>),
        Arc<DocLengths>,
        Vec<Arc<MemoryReservation>>,
    )>,
> {
    let io_stats = metrics.io_stats().map(|stats| stats.recorder());
    let coord_io_stats = io_stats.clone();
    let coordinate_projection = async move {
        if load_coordinates {
            documents.tiebreak_coordinates(memory, coord_io_stats).await
        } else {
            Ok((Vec::new(), None))
        }
    };
    let (postings, coordinates, lengths) = tokio::try_join!(
        part.fetch_posting_lists(
            tokens,
            params,
            operator,
            metrics,
            PostingLoadOptions::cache_aware_exact(),
            partition_term_ids,
            memory,
        ),
        coordinate_projection,
        async {
            match documents.cached_lengths() {
                Some(lengths) => Ok(lengths),
                None => documents.lengths_with_io_stats(io_stats).await,
            }
        },
    )?;
    let Some(postings) = postings else {
        return Ok(None);
    };
    let lengths_memory = lengths.pin_for_search(memory)?;
    Ok(Some((postings, coordinates, lengths, lengths_memory)))
}

#[cfg(test)]
pub(super) async fn scope_deferred_search_test_stats<F, T>(fut: F) -> (T, DeferredSearchTestStats)
where
    F: std::future::Future<Output = T>,
{
    deferred_test_stats::scope(None, fut).await
}

#[cfg(test)]
pub(super) async fn scope_deferred_search_test_stats_with_caps<F, T>(
    max_entries: usize,
    max_bytes: usize,
    fut: F,
) -> (T, DeferredSearchTestStats)
where
    F: std::future::Future<Output = T>,
{
    deferred_test_stats::scope(Some((max_entries, max_bytes)), fut).await
}

struct DeferredDoc {
    doc_id: DocId,
    /// Canonical normalized boosted score (`normalize_fts_score(raw * boost)`).
    score: f32,
    doc_index: Vec<u32>,
}

struct SinglePartReplayState {
    seeds: Vec<PostingSeed>,
    seed_memory: Option<MemoryReservation>,
    lengths: Arc<DocLengths>,
    lengths_memory: Vec<Arc<MemoryReservation>>,
    coordinates: Vec<arrow_array::UInt32Array>,
    coordinates_memory: Option<MemoryReservation>,
}

struct DeferredCandidatesOutcome {
    partition_ordinal: usize,
    part: Arc<InvertedPartition>,
    docs: FtsSearchResults<DeferredDoc>,
}

struct DeferredOverflowOutcome {
    partition_ordinal: usize,
    part: Arc<InvertedPartition>,
    overflow_tier_boosted: f32,
    overflow_tier_heap_count: usize,
    above_tier_docs: FtsSearchResults<DeferredDoc>,
    single_part_replay: Option<SinglePartReplayState>,
}

struct GlobalDeferredState<'a> {
    limit: usize,
    boost: f32,
    total_searched_partitions: usize,
    impact_shared_threshold: &'a AtomicU32,
    memory: Option<&'a FtsSearchMemory>,
    state_memory: Option<MemoryReservation>,
    top_k_scores: BinaryHeap<Reverse<crate::vector::graph::OrderedFloat>>,
    candidates: Vec<DeferredCandidatesOutcome>,
    overflows: Vec<DeferredOverflowOutcome>,
}

impl<'a> GlobalDeferredState<'a> {
    fn new(
        limit: usize,
        boost: f32,
        total_searched_partitions: usize,
        impact_shared_threshold: &'a AtomicU32,
        memory: Option<&'a FtsSearchMemory>,
    ) -> Self {
        Self {
            limit,
            boost,
            total_searched_partitions,
            impact_shared_threshold,
            memory,
            state_memory: memory.map(FtsSearchMemory::reservation),
            top_k_scores: BinaryHeap::new(),
            candidates: Vec::new(),
            overflows: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.candidates.is_empty() && self.overflows.is_empty()
    }

    fn push_score(&mut self, score: f32) -> Result<()> {
        if score.is_nan() || self.limit == 0 {
            return Ok(());
        }
        let wrapped = crate::vector::graph::OrderedFloat(score);
        if self.top_k_scores.len() < self.limit {
            reserve_heap(&mut self.top_k_scores, self.state_memory.as_ref())?;
            self.top_k_scores.push(Reverse(wrapped));
        } else if self
            .top_k_scores
            .peek()
            .is_some_and(|worst| worst.0 < wrapped)
        {
            self.top_k_scores.pop();
            self.top_k_scores.push(Reverse(wrapped));
        }
        Ok(())
    }

    fn global_kth_boosted(&self) -> Option<f32> {
        (self.top_k_scores.len() == self.limit)
            .then(|| {
                self.top_k_scores
                    .peek()
                    .map(|Reverse(crate::vector::graph::OrderedFloat(s))| *s)
            })
            .flatten()
    }

    fn publish_shared_threshold(&self) {
        if let Some(kth) = self.global_kth_boosted() {
            let floor = unboosted_floor(kth, self.boost);
            atomic_store_max_f32(self.impact_shared_threshold, floor);
        }
    }

    fn filter_deferred_docs(
        docs: FtsSearchResults<DeferredDoc>,
        min_score: f32,
        strictly_greater: bool,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<FtsSearchResults<DeferredDoc>> {
        let keep = |score: f32| {
            if strictly_greater {
                score.total_cmp(&min_score) == std::cmp::Ordering::Greater
            } else {
                score.total_cmp(&min_score) != std::cmp::Ordering::Less
            }
        };
        let keep_count = docs.iter().filter(|d| keep(d.score)).count();
        if keep_count == 0 {
            drop(docs);
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        if keep_count == docs.len() {
            return Ok(docs);
        }
        let (rows, old_memory) = docs.into_parts();
        let kept = FtsSearchResults::with_capacity(keep_count, memory)?;
        let (mut kept_rows, kept_memory) = kept.into_parts();
        let mut coord_bytes = 0usize;
        for doc in rows {
            if keep(doc.score) {
                coord_bytes = coord_bytes
                    .saturating_add(doc.doc_index.capacity().saturating_mul(size_of::<u32>()));
                kept_rows.push(doc);
            }
        }
        reserve_bytes(kept_memory.reservation(), coord_bytes)?;
        drop(old_memory);
        Ok(FtsSearchResults::from_parts(kept_rows, kept_memory))
    }

    fn ingest_candidates(&mut self, outcome: DeferredCandidatesOutcome) -> Result<()> {
        for doc in outcome.docs.iter() {
            self.push_score(doc.score)?;
        }
        if !outcome.docs.is_empty() {
            reserve_vec(&mut self.candidates, 1, self.state_memory.as_ref())?;
            self.candidates.push(outcome);
        }
        self.reconcile()
    }

    fn ingest_overflow(&mut self, outcome: DeferredOverflowOutcome) -> Result<()> {
        for doc in outcome.above_tier_docs.iter() {
            self.push_score(doc.score)?;
        }
        for _ in 0..outcome.overflow_tier_heap_count {
            self.push_score(outcome.overflow_tier_boosted)?;
        }
        reserve_vec(&mut self.overflows, 1, self.state_memory.as_ref())?;
        self.overflows.push(outcome);
        self.reconcile()
    }

    fn reconcile(&mut self) -> Result<()> {
        // Step 1: Publish conservative unboosted floor to sibling partitions.
        self.publish_shared_threshold();
        let Some(kth) = self.global_kth_boosted() else {
            return Ok(());
        };

        // Step 2: Immediately promote ALL obsolete Overflows
        // (`overflow_tier_boosted < kth`) into Candidates and prune `< kth`
        // across all Candidates BEFORE cross-partition eviction.
        let mut idx = 0;
        while idx < self.overflows.len() {
            if self.overflows[idx].overflow_tier_boosted.total_cmp(&kth) == std::cmp::Ordering::Less
            {
                let DeferredOverflowOutcome {
                    partition_ordinal,
                    part,
                    above_tier_docs,
                    single_part_replay,
                    ..
                } = self.overflows.swap_remove(idx);
                drop(single_part_replay);
                let surviving =
                    Self::filter_deferred_docs(above_tier_docs, kth, false, self.memory)?;
                if !surviving.is_empty() {
                    reserve_vec(&mut self.candidates, 1, self.state_memory.as_ref())?;
                    self.candidates.push(DeferredCandidatesOutcome {
                        partition_ordinal,
                        part,
                        docs: surviving,
                    });
                }
            } else {
                idx += 1;
            }
        }

        let mut idx = 0;
        while idx < self.candidates.len() {
            let existing = std::mem::replace(
                &mut self.candidates[idx].docs,
                FtsSearchResults::unaccounted(Vec::new()),
            );
            let surviving = Self::filter_deferred_docs(existing, kth, false, self.memory)?;
            if surviving.is_empty() {
                self.candidates.swap_remove(idx);
            } else {
                self.candidates[idx].docs = surviving;
                idx += 1;
            }
        }

        // Step 3: Permutation-invariant cross-partition tie-tier eviction
        // (ONLY when `total_searched_partitions > 1`, unified cap `K + 4,096`).
        if self.total_searched_partitions > 1 {
            let global_tie_cap = self.limit.saturating_add(SPARSE_TIE_SIDECAR_MAX_ENTRIES);
            loop {
                let mut total_ties = 0usize;
                let mut worst: Option<(usize, usize, usize)> = None;
                for (vec_idx, outcome) in self.candidates.iter().enumerate() {
                    let tie_count = outcome
                        .docs
                        .iter()
                        .filter(|d| d.score.total_cmp(&kth) == std::cmp::Ordering::Equal)
                        .count();
                    if tie_count > 0 {
                        total_ties = total_ties.saturating_add(tie_count);
                        let key = (tie_count, outcome.partition_ordinal);
                        if worst.is_none_or(|(best_ties, best_ord, _)| key > (best_ties, best_ord))
                        {
                            worst = Some((tie_count, outcome.partition_ordinal, vec_idx));
                        }
                    }
                }
                if total_ties <= global_tie_cap {
                    break;
                }
                let Some((_, _, evict_idx)) = worst else {
                    break;
                };
                let evicted = self.candidates.swap_remove(evict_idx);
                let above_tier_docs =
                    Self::filter_deferred_docs(evicted.docs, kth, true, self.memory)?;
                reserve_vec(&mut self.overflows, 1, self.state_memory.as_ref())?;
                self.overflows.push(DeferredOverflowOutcome {
                    partition_ordinal: evicted.partition_ordinal,
                    part: evicted.part,
                    overflow_tier_boosted: kth,
                    overflow_tier_heap_count: 0,
                    above_tier_docs,
                    single_part_replay: None,
                });
            }
        }
        Ok(())
    }

    fn into_phase2(
        self,
    ) -> (
        Option<f32>,
        Vec<DeferredCandidatesOutcome>,
        Vec<DeferredOverflowOutcome>,
        Option<MemoryReservation>,
    ) {
        let final_kth = self.global_kth_boosted();
        let heap_bytes = self
            .top_k_scores
            .capacity()
            .saturating_mul(size_of::<Reverse<crate::vector::graph::OrderedFloat>>());
        drop(self.top_k_scores);
        if let Some(mem) = self.state_memory.as_ref() {
            mem.shrink(heap_bytes.min(mem.size()));
        }
        (
            final_kth,
            self.candidates,
            self.overflows,
            self.state_memory,
        )
    }
}

enum ExactPartitionCandidates {
    // Address cursors keep compact candidates. Stable ordering must retain the
    // stored identifier and any coordinate separately from its ranking key.
    Addresses(FtsSearchResults<(u64, f32)>),
    StableRows(FtsSearchResults<ExactCandidate>),
    DeferredCandidates(DeferredCandidatesOutcome),
    DeferredOverflow(DeferredOverflowOutcome),
}

fn push_exact_candidate(
    ranked: &mut BinaryHeap<Reverse<ExactCandidate>>,
    mut candidate: ExactCandidate,
    limit: usize,
    heap_memory: Option<&MemoryReservation>,
    source_memory: Option<&MemoryReservation>,
) -> Result<()> {
    if ranked.len() < limit {
        reserve_heap(ranked, heap_memory)?;
    } else if ranked.peek().is_some_and(|worst| worst.0 < candidate) {
        ranked.pop();
    } else {
        return Ok(());
    }
    let coordinate_bytes = candidate.rank.0.doc_index.capacity() * size_of::<u32>();
    if coordinate_bytes > 0
        && let Some(source_memory) = source_memory
    {
        candidate.coordinate_charge = Some(source_memory.split(coordinate_bytes));
    }
    ranked.push(Reverse(candidate));
    Ok(())
}

/// Merge bounded per-segment FTS hits on an alternate row key.
#[doc(hidden)]
pub struct FtsRankedDocumentHeap<'a> {
    candidates: BinaryHeap<Reverse<ExactCandidate>>,
    limit: usize,
    memory: Option<&'a FtsSearchMemory>,
    heap_memory: Option<MemoryReservation>,
}

impl<'a> FtsRankedDocumentHeap<'a> {
    /// Create a heap retaining at most `limit` documents.
    pub fn new(limit: usize, memory: Option<&'a FtsSearchMemory>) -> Self {
        Self {
            candidates: BinaryHeap::new(),
            limit,
            memory,
            heap_memory: memory.map(FtsSearchMemory::reservation),
        }
    }

    /// Merge documents carrying their stable sort key and stored identifier.
    /// Transfer the surviving coordinate charges into this heap.
    pub fn merge_segment(&mut self, documents: FtsSearchResults<(ScoredDoc, u64)>) -> Result<()> {
        let (documents, mut memory) = documents.into_parts();
        // into_results attaches one reservation per nonempty coordinate in row order.
        for (document, output_id) in documents.into_iter().rev() {
            let coordinate_charge =
                if !document.doc_index.is_empty() && memory.reservation().is_some() {
                    Some(memory.pop_transferred().ok_or_else(|| {
                        Error::internal("ranked FTS document is missing its coordinate reservation")
                    })?)
                } else {
                    None
                };
            self.push_candidate(
                ExactCandidate {
                    rank: RankedScoredDoc(document),
                    output_id,
                    coordinate_charge,
                },
                None,
            )?;
        }
        Ok(())
    }

    fn push_candidate(
        &mut self,
        candidate: ExactCandidate,
        source_memory: Option<&MemoryReservation>,
    ) -> Result<()> {
        push_exact_candidate(
            &mut self.candidates,
            candidate,
            self.limit,
            self.heap_memory.as_ref(),
            source_memory,
        )
    }

    /// Return the selected documents with their stored identifiers.
    pub fn into_documents(self) -> Result<FtsSearchResults<ScoredDoc>> {
        self.into_results(|mut document, output_id| {
            document.row_id = output_id;
            document
        })
    }

    fn into_results<T>(
        self,
        mut output: impl FnMut(ScoredDoc, u64) -> T,
    ) -> Result<FtsSearchResults<T>> {
        let mut results = FtsSearchResults::with_capacity(self.candidates.len(), self.memory)?;
        for Reverse(candidate) in self.candidates.into_sorted_vec() {
            results
                .rows
                .push(output(candidate.rank.0, candidate.output_id));
            if let Some(charge) = candidate.coordinate_charge {
                results.retain_allocation(charge)?;
            }
        }
        Ok(results)
    }
}

fn reuse_prepared_scorer_enabled_from_value(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        let value = value.trim();
        value == "0" || value.eq_ignore_ascii_case("off")
    })
}

static LANCE_FTS_REUSE_PREPARED_SCORER_ENABLED: LazyLock<bool> = LazyLock::new(|| {
    reuse_prepared_scorer_enabled_from_value(
        std::env::var(LANCE_FTS_REUSE_PREPARED_SCORER_ENV)
            .ok()
            .as_deref(),
    )
});

fn select_impact_scorer(
    scorer: &MemBM25Scorer,
    prepared_scorer: Option<&Arc<MemBM25Scorer>>,
    is_legacy: impl FnOnce() -> bool,
    reuse_prepared_scorer_enabled: impl FnOnce() -> bool,
) -> Arc<MemBM25Scorer> {
    let Some(prepared_scorer) = prepared_scorer else {
        return Arc::new(scorer.clone());
    };
    if is_legacy() || !reuse_prepared_scorer_enabled() {
        return Arc::new(scorer.clone());
    }
    debug_assert!(
        std::ptr::eq(scorer, prepared_scorer.as_ref()),
        "prepared BM25 scorer must be the canonical final scorer"
    );
    Arc::clone(prepared_scorer)
}

pub(in crate::scalar::inverted) fn expand_fuzzy_vocabulary<'a>(
    indices: impl ExactSizeIterator<Item = &'a InvertedIndex> + Clone,
    tokens: &Tokens,
    params: &FtsSearchParams,
    operator: Operator,
    flat: Option<&BTreeMap<u32, BTreeSet<String>>>,
) -> Result<Tokens> {
    for index in indices.clone() {
        index.ensure_live()?;
    }
    let prefix_group = prefix_query_group(tokens, params);
    super::super::select_fuzzy_terms(
        tokens,
        operator,
        params.phrase_slop.is_some(),
        params.max_expansions,
        |group, term| {
            flat.and_then(|groups| groups.get(&group))
                .is_some_and(|terms| terms.contains(term))
                || indices
                    .clone()
                    .any(|index| index.partitions.iter().any(|p| p.map(term).is_some()))
        },
        |group, sources, limit| {
            let mut candidates = BTreeSet::new();
            if let Some(flat_terms) = flat.and_then(|groups| groups.get(&group)) {
                candidates.extend(flat_terms.iter().take(limit).cloned());
            }
            if indices.len() != 0 {
                for source in sources {
                    let automaton = FuzzyAutomaton::new(
                        source,
                        tokens.token_type(),
                        params,
                        prefix_group == Some(group),
                    )?;
                    for index in indices.clone() {
                        index.collect_fuzzy_candidates_with_automaton(
                            &automaton,
                            limit,
                            &mut candidates,
                        )?;
                    }
                }
            }
            Ok(candidates)
        },
    )
}

impl InvertedIndex {
    pub(in crate::scalar::inverted) fn contains_token(&self, token: &str) -> bool {
        self.partitions
            .iter()
            .any(|partition| partition.map(token).is_some())
    }

    /// Add this segment's lexicographically smallest fuzzy candidates for one
    /// compiled query-token automaton to a caller-owned cross-segment merge
    /// set.
    ///
    /// The set is trimmed after every partition merge, so it always contains
    /// at most `limit` terms. Dropping the current largest term is lossless:
    /// no later merge can make it one of the globally smallest `limit` terms.
    pub(in crate::scalar::inverted) fn collect_fuzzy_candidates_with_automaton(
        &self,
        automaton: &FuzzyAutomaton,
        limit: usize,
        candidates: &mut BTreeSet<String>,
    ) -> Result<()> {
        self.ensure_live()?;
        // The caller owns one compiled automaton for this source token. Reuse
        // it across every physical partition instead of rebuilding a DFA per
        // dictionary.
        while candidates.len() > limit {
            candidates.pop_last();
        }
        for partition in self.partitions.iter() {
            partition.collect_fuzzy_candidates_with_automaton(automaton, limit, candidates)?;
            while candidates.len() > limit {
                candidates.pop_last();
            }
            debug_assert!(candidates.len() <= limit);
        }
        Ok(())
    }

    /// Build a single-segment [`MemBM25Scorer`] whose per-term IDF table
    /// covers every token that the per-partition scoring loop will look
    /// up. For fuzzy queries that means the union of Levenshtein
    /// expansions, not just the raw query tokens — otherwise
    /// `query_weight(expanded_token)` returns 0 and the BM25 contribution
    /// of every expanded match is discarded.
    pub async fn bm25_base_scorer(
        &self,
        query_tokens: &Tokens,
        params: &FtsSearchParams,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<MemBM25Scorer> {
        if params.expands_vocabulary() {
            let expanded = self.expand_fuzzy_tokens(query_tokens, params)?;
            self.bm25_scorer_for_final_tokens(&expanded, metrics).await
        } else {
            self.bm25_scorer_for_final_tokens(query_tokens, metrics)
                .await
        }
    }

    /// Scorer for a token list that needs no further fuzzy expansion: dedup
    /// the terms and pull their document frequencies. `bm25_search` calls
    /// this with the tokens it already expanded, so the expansion runs once
    /// per query rather than once for the scorer and once per partition.
    async fn bm25_scorer_for_final_tokens(
        &self,
        tokens: &Tokens,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<MemBM25Scorer> {
        let mut terms: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        for token in tokens {
            if seen.insert(token.to_string()) {
                terms.push(token.to_string());
            }
        }
        let (total_tokens, num_docs, dfs) =
            if let Some(loaded) = self.bm25_stats_for_terms_if_loaded(&terms)? {
                loaded.stats
            } else {
                self.bm25_stats_for_terms(&terms, metrics).await?
            };
        let token_docs = terms.into_iter().zip(dfs).collect();
        Ok(MemBM25Scorer::new(total_tokens, num_docs, token_docs))
    }

    /// Corpus statistics at document granularity: `(total_tokens, docCount,
    /// per_term_docFreq)`, where a document is one entry of a partition's
    /// [`DocSet`]. This is what the single-column scoring path pairs with, since
    /// wand scores one posting per document.
    pub async fn bm25_stats_for_terms(
        &self,
        terms: &[String],
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        self.bm25_stats_for_terms_with_permits(terms, metrics, None)
            .await
    }

    pub(in crate::scalar::inverted) async fn bm25_stats_for_terms_with_permits(
        &self,
        terms: &[String],
        metrics: Option<&dyn MetricsCollector>,
        permits: Option<Arc<Semaphore>>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        let io_stats = metrics.and_then(|m| m.io_stats().map(|s| s.recorder()));
        let (total_tokens, num_docs) = self
            .aggregate_corpus_stats_with_io_stats_and_permits(io_stats, permits.clone())
            .await?;
        if terms.is_empty() {
            return Ok((total_tokens, num_docs, Vec::new()));
        }
        let io_parallelism = self.live_store()?.io_parallelism().max(1);
        let futures = self
            .partitions
            .iter()
            .map(|part| {
                let part = part.clone();
                let permits = permits.clone();
                async move {
                    let mut present_positions = Vec::new();
                    let mut token_ids = Vec::new();
                    for (term_idx, term) in terms.iter().enumerate() {
                        if let Some(token_id) = part.tokens.get(term) {
                            present_positions.push(term_idx);
                            token_ids.push(token_id);
                        }
                    }
                    if token_ids.is_empty() {
                        return Result::Ok(Vec::new());
                    }
                    let _permit = acquire_opt_permit(&permits).await;
                    let lens = part
                        .inverted_list
                        .posting_lens_for_tokens(&token_ids, metrics)
                        .await?;
                    Result::Ok(present_positions.into_iter().zip(lens).collect::<Vec<_>>())
                }
            })
            .collect::<Vec<_>>();
        let per_partition: Vec<Vec<(usize, usize)>> = stream::iter(futures)
            .buffer_unordered(io_parallelism)
            .try_collect()
            .await?;
        let mut token_docs = vec![0usize; terms.len()];
        for entries in per_partition {
            for (term_idx, df) in entries {
                token_docs[term_idx] += df;
            }
        }
        Ok((total_tokens, num_docs, token_docs))
    }

    /// Fold exact modern row-document statistics into a caller-owned term vector.
    ///
    /// The caller must keep the vocabulary and accumulator charged to `memory`.
    /// On error, discard the accumulator. This path visits one partition and
    /// bounded chunks of posting metadata records at a time and never applies
    /// the candidate mask.
    #[doc(hidden)]
    pub async fn accumulate_bm25_stats_admitted(
        &self,
        terms: &[String],
        doc_freq: &mut [usize],
        memory: &FtsSearchMemory,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize)> {
        self.accumulate_bm25_stats_with_budget(terms, doc_freq, memory, metrics)
            .await
    }

    pub(in crate::scalar::inverted) async fn accumulate_bm25_stats_with_budget(
        &self,
        terms: &[String],
        doc_freq: &mut [usize],
        memory: &dyn lance_io::scheduler::PayloadReadBudget,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize)> {
        const STATS_TERM_BATCH: usize = 8;

        self.validate_admitted_row_documents(memory)?;
        if terms.len() != doc_freq.len() {
            return Err(Error::invalid_input(
                "FTS statistics must have one slot per term",
            ));
        }

        let io_stats = metrics.and_then(|metrics| metrics.io_stats().map(|stats| stats.recorder()));
        let mut total_tokens = 0_u64;
        let mut num_docs = 0_usize;
        for partition in self.partitions.iter() {
            let stats = partition.docs.stats_with_io_stats(io_stats.clone()).await?;
            total_tokens = total_tokens
                .checked_add(stats.total_tokens)
                .ok_or_else(|| Error::index("FTS corpus token count overflows u64"))?;
            num_docs = num_docs
                .checked_add(stats.num_docs)
                .ok_or_else(|| Error::index("FTS corpus document count overflows usize"))?;
            let mut cursor = 0_usize;
            while cursor < terms.len() {
                let mut batch = [(0_usize, 0_u32); STATS_TERM_BATCH];
                let mut batch_len = 0_usize;
                while cursor < terms.len() && batch_len < STATS_TERM_BATCH {
                    let ordinal = cursor;
                    cursor += 1;
                    if let Some(token_id) = partition.tokens.get(&terms[ordinal]) {
                        batch[batch_len] = (ordinal, token_id);
                        batch_len += 1;
                    }
                }
                if batch_len == 0 {
                    continue;
                }
                let make_fut = |(ordinal, token_id): (usize, u32)| async move {
                    let count = partition
                        .inverted_list
                        .posting_len_for_token(token_id, metrics)
                        .await?;
                    Result::Ok((ordinal, count))
                };
                let fut_bytes = {
                    let sample = make_fut(batch[0]);
                    std::mem::size_of_val(&sample)
                };
                let per_term_bytes = fut_bytes
                    .checked_mul(3)
                    .and_then(|bytes| bytes.checked_add(std::mem::size_of::<(usize, usize)>()))
                    .and_then(|bytes| bytes.checked_add(128))
                    .ok_or_else(|| Error::backpressure("FTS statistics batch size overflows"))?;
                let batch_bytes = batch_len
                    .checked_mul(per_term_bytes)
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .ok_or_else(|| Error::backpressure("FTS statistics batch exceeds u64"))?;
                let _chunk_lease = memory.reserve(batch_bytes)?;
                let mut futs = Vec::with_capacity(batch_len);
                for &entry in &batch[..batch_len] {
                    futs.push(make_fut(entry));
                }
                let counts = futures::future::try_join_all(futs).await?;
                for (ordinal, count) in counts {
                    doc_freq[ordinal] = doc_freq[ordinal]
                        .checked_add(count)
                        .ok_or_else(|| Error::index("FTS corpus term frequency overflows usize"))?;
                }
            }
        }
        let _ = self.corpus_stats.set((total_tokens, num_docs));
        Ok((total_tokens, num_docs))
    }

    #[doc(hidden)]
    pub fn validate_admitted_row_documents(
        &self,
        memory: &dyn lance_io::scheduler::PayloadReadBudget,
    ) -> Result<()> {
        let same_budget = |store: &dyn IndexStore| {
            index_payload_budget(store).is_some_and(|budget| std::ptr::addr_eq(budget, memory))
        };
        if !same_budget(self.live_store()?.as_ref())
            || !self.identities_are_row_addresses
            || self.params().get_document_granularity() != DocumentGranularity::Row
            || !self.deleted_fragments().is_empty()
            || self.partitions.iter().any(|partition| {
                !same_budget(partition.store())
                    || partition.is_legacy()
                    || partition.docs.modern().is_none()
            })
        {
            return Err(Error::backpressure(
                "admitted FTS requires modern row-address documents opened with the same query budget",
            ));
        }
        Ok(())
    }

    /// Return BM25 statistics synchronously when every required value is loaded.
    ///
    /// This is an all-or-nothing probe for the full-prewarm query path. It never
    /// starts I/O: an absent segment corpus statistic or one absent modern
    /// posting-length table returns `None` for the entire segment.
    pub(in crate::scalar::inverted) fn bm25_stats_for_terms_if_loaded(
        &self,
        terms: &[String],
    ) -> Result<Option<LoadedTermStats>> {
        // Keep the legacy reader on its frozen asynchronous compatibility
        // path; this optimization targets current partitioned formats.
        if self.is_legacy() || self.is_snapshot() {
            return Ok(None);
        }
        let Some(&(total_tokens, num_docs)) = self.corpus_stats.get() else {
            return Ok(None);
        };
        let mut pinned_v2 = Vec::with_capacity(self.partitions.len());
        for partition in self.partitions.iter() {
            if partition.inverted_list.is_legacy_layout() || partition.inverted_list.is_empty() {
                pinned_v2.push(None);
            } else {
                let Some(meta) = partition.inverted_list.loaded_v2_metadata() else {
                    return Ok(None);
                };
                pinned_v2.push(Some(meta));
            }
        }
        let lookups = self
            .partitions
            .iter()
            .flat_map(|partition| {
                terms
                    .iter()
                    .map(|term| (partition.tokens.as_ref(), term.as_str()))
            })
            .collect::<Vec<_>>();
        let token_ids = TokenSet::get_many(&lookups);
        let mut token_docs = vec![0_usize; terms.len()];
        for ((partition, pinned_meta), partition_token_ids) in self
            .partitions
            .iter()
            .zip(pinned_v2.iter())
            .zip(token_ids.chunks(terms.len().max(1)))
        {
            for ((term, term_docs), &token_id) in terms
                .iter()
                .zip(token_docs.iter_mut())
                .zip(partition_token_ids)
            {
                let Some(token_id) = token_id else {
                    continue;
                };
                let posting_len = partition
                    .inverted_list
                    .posting_len_with_v2_metadata(token_id, pinned_meta.as_deref())
                    .ok_or_else(|| {
                        Error::index(format!(
                            "FTS token '{term}' maps to invalid posting token id {token_id} in partition {}",
                            partition.id()
                        ))
                    })?;
                *term_docs = term_docs.checked_add(posting_len).ok_or_else(|| {
                    Error::index(format!(
                        "FTS document frequency for term '{term}' overflows usize"
                    ))
                })?;
            }
        }
        Ok(Some(LoadedTermStats {
            stats: (total_tokens, num_docs, token_docs),
            token_ids: token_ids.into_boxed_slice(),
        }))
    }

    /// Corpus statistics at row granularity: `(total_tokens, docCount,
    /// per_term_docFreq)` counted over distinct row ids.
    ///
    /// Cross-field BM25F scores rows, not documents: `combined_fields_search`
    /// sums all of a row's postings into one `tf'` and all of its document
    /// lengths into one `dl'`. Released V1/V2 indexes indexed each
    /// `List<String>` element as its own document, so pairing that row-granular
    /// `tf'`/`dl'` with [`Self::bm25_stats_for_terms`] would measure it against a
    /// corpus of a different size: `idf'` and `avgdl'` would describe elements
    /// while the frequencies describe rows, shifting an old index's top-k relative
    /// to the same data reindexed on a current build.
    ///
    /// V3 indexes always map one row to one document, so they delegate to
    /// [`Self::bm25_stats_for_terms`] and keep its IO profile: no `DocSet` load,
    /// one posting-metadata row per term and partition. `total_tokens` is
    /// granularity-independent, so it comes from the shared
    /// `aggregate_corpus_stats` cache either way.
    ///
    /// `metrics`, when provided, receives the posting-metadata cache lookups these
    /// statistics trigger, so both granularities report comparable
    /// `index_cache_hits`/`index_cache_misses`.
    pub async fn bm25_row_stats_for_terms(
        &self,
        terms: &[String],
        stale_rows: Option<&RowAddrTreeMap>,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        self.bm25_row_stats_for_terms_with_permits(terms, stale_rows, metrics, None)
            .await
    }

    pub(in crate::scalar::inverted) async fn bm25_row_stats_for_terms_with_permits(
        &self,
        terms: &[String],
        stale_rows: Option<&RowAddrTreeMap>,
        metrics: Option<&dyn MetricsCollector>,
        permits: Option<Arc<Semaphore>>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        let Some(stale_rows) = stale_rows.filter(|rows| !rows.is_empty()) else {
            return self
                .bm25_row_stats_for_terms_unrestricted_with_permits(terms, metrics, permits)
                .await;
        };
        let permits = permits.unwrap_or_else(|| {
            Arc::new(Semaphore::new(
                self.store_ref()
                    .map_or(1, |store| store.io_parallelism())
                    .max(1),
            ))
        });
        let base = self.bm25_row_stats_for_terms_unrestricted_with_permits(
            terms,
            metrics,
            Some(Arc::clone(&permits)),
        );
        let stale =
            self.stale_row_stats_for_terms_with_permits(terms, stale_rows, metrics, Some(permits));
        let (base_res, stale_res) = futures::future::join(base, stale).await;
        // Preserve serial error precedence: surface base errors before stale errors.
        let (total_tokens, num_rows, mut row_freqs) = base_res?;
        let (stale_tokens, stale_num_rows, stale_freqs) = stale_res?;
        for (total, stale) in row_freqs.iter_mut().zip(stale_freqs) {
            *total = total.saturating_sub(stale);
        }
        Ok((
            total_tokens.saturating_sub(stale_tokens),
            num_rows.saturating_sub(stale_num_rows),
            row_freqs,
        ))
    }

    /// What the rows an overlay made stale still contribute to this index's
    /// statistics, for the caller to subtract.
    ///
    /// The index holds their pre-overlay values until it is optimized, and the flat
    /// scan folds in their current ones. Counting both inflates `docCount` and
    /// `docFreq`, which is enough to reorder results after an overlay that changed
    /// no searchable value.
    async fn stale_row_stats_for_terms_with_permits(
        &self,
        terms: &[String],
        stale_rows: &RowAddrTreeMap,
        metrics: Option<&dyn MetricsCollector>,
        permits: Option<Arc<Semaphore>>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        let io_parallelism = self.live_store()?.io_parallelism().max(1);
        let futures = self
            .partitions
            .iter()
            .map(|partition| {
                let partition = partition.clone();
                let permits = permits.clone();
                async move {
                    let _permit = acquire_opt_permit(&permits).await;
                    partition
                        .stale_row_stats_for_terms(terms, stale_rows, metrics)
                        .await
                }
            })
            .collect::<Vec<_>>();
        let per_partition: Vec<(u64, usize, Vec<usize>)> = stream::iter(futures)
            .buffer_unordered(io_parallelism)
            .try_collect()
            .await?;

        let mut total_tokens = 0u64;
        let mut num_rows = 0usize;
        let mut row_freqs = vec![0usize; terms.len()];
        // Partitions hold disjoint row sets, so a row lands in at most one of these.
        for (partition_tokens, partition_rows, partition_freqs) in per_partition {
            total_tokens += partition_tokens;
            num_rows += partition_rows;
            for (total, partition_freq) in row_freqs.iter_mut().zip(partition_freqs) {
                *total += partition_freq;
            }
        }
        Ok((total_tokens, num_rows, row_freqs))
    }

    /// [`Self::bm25_row_stats_for_terms`] with nothing subtracted.
    async fn bm25_row_stats_for_terms_unrestricted_with_permits(
        &self,
        terms: &[String],
        metrics: Option<&dyn MetricsCollector>,
        permits: Option<Arc<Semaphore>>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        if !matches!(
            self.format_version,
            InvertedListFormatVersion::V1 | InvertedListFormatVersion::V2
        ) {
            return self
                .bm25_stats_for_terms_with_permits(terms, metrics, permits)
                .await;
        }

        let io_stats = metrics.and_then(|m| m.io_stats().map(|s| s.recorder()));
        let (total_tokens, _) = self
            .aggregate_corpus_stats_with_io_stats_and_permits(io_stats, permits.clone())
            .await?;
        let io_parallelism = self.live_store()?.io_parallelism().max(1);
        let futures = self
            .partitions
            .iter()
            .map(|partition| {
                let partition = partition.clone();
                let permits = permits.clone();
                async move {
                    let _permit = acquire_opt_permit(&permits).await;
                    partition.row_stats_for_terms(terms, metrics).await
                }
            })
            .collect::<Vec<_>>();
        let per_partition: Vec<(usize, Vec<usize>)> = stream::iter(futures)
            .buffer_unordered(io_parallelism)
            .try_collect()
            .await?;

        let mut num_rows = 0usize;
        let mut row_freqs = vec![0usize; terms.len()];
        for (partition_rows, partition_freqs) in per_partition {
            // Partitions hold disjoint row sets, so per-partition distinct counts
            // add up to the index's distinct count.
            num_rows += partition_rows;
            for (total, partition_freq) in row_freqs.iter_mut().zip(partition_freqs) {
                *total += partition_freq;
            }
        }
        Ok((total_tokens, num_rows, row_freqs))
    }

    /// Aggregate immutable per-partition corpus statistics.  New modern files
    /// read both values from the already-opened docs footer; older partitioned
    /// files scan `_num_tokens` once as a compatibility fallback.
    pub(super) async fn aggregate_corpus_stats(&self) -> Result<(u64, usize)> {
        self.aggregate_corpus_stats_with_io_stats(None).await
    }

    pub(super) async fn aggregate_corpus_stats_with_io_stats(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<(u64, usize)> {
        self.aggregate_corpus_stats_with_io_stats_and_permits(io_stats, None)
            .await
    }

    async fn aggregate_corpus_stats_with_io_stats_and_permits(
        &self,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
        permits: Option<Arc<Semaphore>>,
    ) -> Result<(u64, usize)> {
        self.corpus_stats
            .get_or_try_init(|| async {
                let store = self.live_store()?;
                if let Some(budget) = index_payload_budget(store.as_ref()) {
                    self.validate_admitted_row_documents(budget)?;
                    let mut total_tokens = 0_u64;
                    let mut num_docs = 0_usize;
                    for partition in self.partitions.iter() {
                        let stats = partition.docs.stats_with_io_stats(io_stats.clone()).await?;
                        total_tokens = total_tokens
                            .checked_add(stats.total_tokens)
                            .ok_or_else(|| Error::index("FTS corpus token count overflows u64"))?;
                        num_docs = num_docs.checked_add(stats.num_docs).ok_or_else(|| {
                            Error::index("FTS corpus document count overflows usize")
                        })?;
                    }
                    return Ok((total_tokens, num_docs));
                }
                let io_parallelism = store.io_parallelism().max(1);
                let futures = self
                    .partitions
                    .iter()
                    .map(|p| {
                        let part = p.clone();
                        let io_stats = io_stats.clone();
                        let permits = permits.clone();
                        async move {
                            let _permit = acquire_opt_permit(&permits).await;
                            part.docs.stats_with_io_stats(io_stats).await
                        }
                    })
                    .collect::<Vec<_>>();
                let stats = stream::iter(futures)
                    .buffer_unordered(io_parallelism)
                    .try_collect::<Vec<_>>()
                    .await?;
                let mut total_tokens = 0_u64;
                let mut num_docs = 0_usize;
                for stat in stats {
                    total_tokens = total_tokens
                        .checked_add(stat.total_tokens)
                        .ok_or_else(|| Error::index("FTS corpus token count overflows u64"))?;
                    num_docs = num_docs
                        .checked_add(stat.num_docs)
                        .ok_or_else(|| Error::index("FTS corpus document count overflows usize"))?;
                }
                Ok((total_tokens, num_docs))
            })
            .await
            .copied()
    }

    /// Expand fuzzy query tokens against all partitions in this segment.
    ///
    /// `params.max_expansions` caps the whole query's expansion, not any
    /// single partition's: source terms in the same query group and their
    /// per-partition candidates merge into one lexicographically ordered set,
    /// and the remaining budget takes a prefix of it. The selected terms are
    /// a pure function of the segment's vocabulary, so changing source-token
    /// order or splitting the same corpus into more partitions cannot change
    /// which terms a fuzzy query matches.
    pub fn expand_fuzzy_tokens(&self, tokens: &Tokens, params: &FtsSearchParams) -> Result<Tokens> {
        expand_fuzzy_vocabulary(std::iter::once(self), tokens, params, Operator::Or, None)
    }

    /// Search documents that match the query and return row ids sorted by BM25 score.
    ///
    /// When `base_scorer` is provided for an exact query, search uses those
    /// corpus-level BM25 statistics instead of deriving them from this segment
    /// alone. Fuzzy queries must use [`Self::bm25_search_prepared`], because a
    /// scorer alone does not identify the canonical capped vocabulary.
    #[instrument(level = "debug", skip_all)]
    pub async fn bm25_search(
        &self,
        tokens: Arc<Tokens>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        base_scorer: Option<&MemBM25Scorer>,
    ) -> Result<(Vec<u64>, Vec<f32>)> {
        let documents = self
            .bm25_search_documents(tokens, params, operator, prefilter, metrics, base_scorer)
            .await?;
        Ok(documents
            .into_iter()
            .map(|document| (document.row_id, document.score.0))
            .unzip())
    }

    /// Search logical FTS documents, retaining element coordinates when present.
    ///
    /// A scorer-only override is valid for exact queries. Fuzzy callers must
    /// use [`Self::bm25_search_prepared_documents`] so the canonical vocabulary
    /// and its statistics cannot diverge.
    #[instrument(level = "debug", skip_all)]
    pub async fn bm25_search_documents(
        &self,
        tokens: Arc<Tokens>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        base_scorer: Option<&MemBM25Scorer>,
    ) -> Result<Vec<ScoredDoc>> {
        self.bm25_search_documents_with_memory(
            tokens,
            params,
            operator,
            prefilter,
            metrics,
            base_scorer,
            None,
            None,
        )
        .await
        .map(|results| results.rows)
    }

    /// Search logical FTS documents with an exclusive initial raw-score floor.
    ///
    /// This is an internal optimization hook for a repeated bounded WAND pass.
    /// Callers must round the floor down far enough to retain every candidate
    /// equal to their inclusive logical threshold.
    #[doc(hidden)]
    #[instrument(level = "debug", skip_all)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_documents_with_score_floor(
        &self,
        tokens: Arc<Tokens>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        base_scorer: Option<&MemBM25Scorer>,
        initial_score_floor: f32,
    ) -> Result<Vec<ScoredDoc>> {
        self.bm25_search_documents_with_memory(
            tokens,
            params,
            operator,
            prefilter,
            metrics,
            base_scorer,
            Some(initial_score_floor),
            None,
        )
        .await
        .map(|results| results.rows)
    }

    /// Run a native document search with the query's shared memory accounting.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_documents_with_memory(
        &self,
        tokens: Arc<Tokens>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        base_scorer: Option<&MemBM25Scorer>,
        initial_score_floor: Option<f32>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        self.ensure_live()?;
        self.validate_initial_score_floor(initial_score_floor)?;
        if index_payload_budget(self.live_store()?.as_ref()).is_some() {
            return Err(Error::backpressure(
                "admitted FTS readers require a prepared query",
            ));
        }
        if base_scorer.is_some() && params.expands_vocabulary() {
            return Err(Error::invalid_input(
                "fuzzy BM25 search cannot use an injected scorer without its prepared vocabulary; use bm25_search_prepared or bm25_search_prepared_documents",
            ));
        }
        // Fuzzy expansion runs once here, with the global `max_expansions`
        // budget, instead of once per partition: partitions receive the
        // final token list, so the matched terms cannot depend on how the
        // corpus happens to be partitioned.
        let tokens = if params.expands_vocabulary() {
            let expanded = Arc::new(expand_fuzzy_vocabulary(
                std::iter::once(self),
                tokens.as_ref(),
                params.as_ref(),
                operator,
                None,
            )?);
            if operator == Operator::And || params.phrase_slop.is_some() {
                // AND/phrase semantics require every original token position
                // to keep at least one expansion; a position that expands to
                // nothing anywhere in the segment can never be matched.
                let surviving = (0..expanded.len())
                    .map(|idx| expanded.position_for_query(idx, params.phrase_slop.is_some()))
                    .collect::<HashSet<_>>();
                if (0..tokens.len()).any(|idx| {
                    !surviving
                        .contains(&tokens.position_for_query(idx, params.phrase_slop.is_some()))
                }) {
                    return Ok(FtsSearchResults::unaccounted(Vec::new()));
                }
            }
            expanded
        } else {
            tokens
        };

        let local_scorer;
        let scorer: &MemBM25Scorer = if let Some(base_scorer) = base_scorer {
            base_scorer
        } else {
            local_scorer = self
                .bm25_scorer_for_final_tokens(tokens.as_ref(), Some(metrics.as_ref()))
                .await?;
            &local_scorer
        };
        self.bm25_search_final_documents(
            tokens,
            params,
            operator,
            prefilter,
            metrics,
            scorer,
            None,
            initial_score_floor,
            None,
            None,
            None,
            memory,
            None,
        )
        .await
    }

    /// Zero-I/O conservative global BM25 upper bound for this segment using
    /// per-partition cached corpus stats and posting metadata populated during
    /// `prepare_bm25_query`.
    ///
    /// Returns `Some(score_upper_bound)` where `score_upper_bound` is a sound
    /// upper bound on any matching document score in this segment (or
    /// `f32::NEG_INFINITY` when no partition can match).
    ///
    /// Returns `None` if any required metadata is absent, admission fails,
    /// a phrase query targets a positionless partition, a bounded-memory
    /// query would spill `resolved_tokens` past its inline capacity, or the
    /// segment uses a legacy / unsupported query path.
    #[doc(hidden)]
    pub async fn cached_bm25_upper_bound(
        &self,
        prepared: &crate::scalar::inverted::PreparedBm25Query,
        params: &FtsSearchParams,
        operator: Operator,
        memory: Option<&FtsSearchMemory>,
    ) -> Option<f32> {
        use crate::scalar::inverted::scorer::{BM25_DOC_WEIGHT_UPPER_BOUND, K1, Scorer, idf};
        use crate::scalar::inverted::wand::{
            outward_f32_upper_bound, score_sum_upper_bound_factor,
        };

        if self.is_legacy()
            || params.wand_factor != 1.0
            || params.expands_vocabulary()
            || self
                .validate_prepared_admission(prepared, memory, None, false)
                .is_err()
        {
            return None;
        }
        let is_phrase_query = params.phrase_slop.is_some();
        if is_phrase_query
            && self
                .partitions
                .iter()
                .any(|part| !part.inverted_list.has_positions())
        {
            return None;
        }
        let tokens = prepared.tokens();
        let scorer = prepared.scorer();
        let avgdl_glob = f64::from(scorer.avg_doc_length());
        if !avgdl_glob.is_finite() || avgdl_glob <= 0.0 {
            return None;
        }
        let requires_all_positions = operator == Operator::And || is_phrase_query;
        if requires_all_positions && !prepared.has_all_query_positions() {
            return Some(f32::NEG_INFINITY);
        }
        let segment_term_ids = prepared
            .term_ids()
            .and_then(|term_ids| term_ids.for_segment(self, tokens.len()));
        let eps = f64::from(f32::EPSILON);
        let k1_plus_1 = f64::from(K1 + 1.0);
        let doc_weight_cap = f64::from(BM25_DOC_WEIGHT_UPPER_BOUND);
        let mut segment_ub = f32::NEG_INFINITY;
        let mut resolved_tokens = SmallVec::<[(u32, usize, u32); 8]>::new();

        'partition: for (partition_ordinal, part) in self.partitions.iter().enumerate() {
            let part_term_ids = segment_term_ids.map(|ids| ids.partition(partition_ordinal));
            let may_match = match part_term_ids {
                Some(term_ids) => {
                    token_ids_may_match(tokens.as_ref(), term_ids, operator, is_phrase_query)
                }
                None => part.may_match_tokens(tokens.as_ref(), operator, is_phrase_query),
            };
            if !may_match {
                continue;
            }
            let stats = part.docs.cached_stats()?;
            if stats.num_docs == 0 {
                continue;
            }
            let avgdl_loc = stats.total_tokens as f64 / stats.num_docs as f64;
            if !avgdl_loc.is_finite() || avgdl_loc <= 0.0 {
                return None;
            }
            // 256-doc-block quantized scoring floors doc lengths to 4 mantissa
            // bits (worst-case L / L_q < 9/8 for every u32), whereas stored
            // posting `max_score` values are computed from exact lengths.
            let quant_factor = if part.inverted_list.block_size() == MAX_POSTING_BLOCK_SIZE {
                9.0 / 8.0
            } else {
                1.0
            };
            let ratio = (quant_factor * (avgdl_glob / avgdl_loc)).max(1.0);

            resolved_tokens.clear();
            for index in 0..tokens.len() {
                let token_id = match part_term_ids {
                    Some(term_ids) => term_ids.token_id(index),
                    None => part.tokens.get(tokens.get_token(index)),
                };
                if let Some(token_id) = token_id {
                    if memory.is_some() && resolved_tokens.len() == resolved_tokens.inline_size() {
                        return None;
                    }
                    let position = tokens.position_for_query(index, is_phrase_query);
                    resolved_tokens.push((token_id, index, position));
                }
            }
            resolved_tokens.sort_unstable_by_key(|(token_id, _, position)| (*position, *token_id));
            resolved_tokens.dedup_by(|lhs, rhs| lhs.0 == rhs.0 && lhs.2 == rhs.2);

            let mut part_sum = 0.0_f64;
            let mut matched_terms = 0usize;
            let mut live_postings = 0usize;
            let mut cur_position: Option<u32> = None;
            let mut cur_position_live = false;

            for &(token_id, token_index, position) in &resolved_tokens {
                if cur_position != Some(position) {
                    if cur_position.is_some() && requires_all_positions && !cur_position_live {
                        continue 'partition;
                    }
                    cur_position = Some(position);
                    cur_position_live = false;
                }
                let (max_score_stored, df_loc) =
                    part.inverted_list.cached_posting_metadata(token_id).await?;
                if df_loc == 0 {
                    continue;
                }
                cur_position_live = true;
                live_postings += 1;

                let term = tokens.get_token(token_index);
                let qw = f64::from(scorer.query_weight(term));
                if !qw.is_finite() {
                    return None;
                }
                if qw <= 0.0 {
                    continue;
                }
                // Segments written before Lance v2.0.0 (e.g. v0.38.0) stored
                // `_max_score` without the `K1 + 1` factor and carry none of
                // the v4.0.0+ format/codec metadata markers. Only divide out
                // `K1 + 1` when the posting file schema proves it is included.
                let idf_loc_scale = if part.inverted_list.max_score_includes_k1_plus_1() {
                    f64::from(idf(df_loc as usize, stats.num_docs)) * k1_plus_1
                } else {
                    f64::from(idf(df_loc as usize, stats.num_docs))
                };
                let doc_weight_ub = if idf_loc_scale.is_finite()
                    && idf_loc_scale > 0.0
                    && max_score_stored.is_finite()
                    && max_score_stored >= 0.0
                {
                    let s_loc = ((f64::from(max_score_stored) / idf_loc_scale)
                        * (1.0 + 16.0 * eps))
                        .clamp(0.0, 1.0);
                    let s_glob = (ratio * s_loc) / (1.0 + (ratio - 1.0) * s_loc);
                    (k1_plus_1 * s_glob * (1.0 + 8.0 * eps)).min(doc_weight_cap)
                } else {
                    doc_weight_cap
                };
                part_sum += qw * doc_weight_ub * (1.0 + 4.0 * eps);
                matched_terms += 1;
            }
            if (cur_position.is_some() && requires_all_positions && !cur_position_live)
                || live_postings == 0
            {
                continue;
            }
            let part_ub = if matched_terms > 0 {
                outward_f32_upper_bound(part_sum * score_sum_upper_bound_factor(matched_terms))
            } else {
                0.0_f32
            };
            if !part_ub.is_finite() {
                return None;
            }
            segment_ub = segment_ub.max(part_ub);
        }

        Some(segment_ub)
    }

    /// Run a native prepared document search sharing a live cross-segment
    /// `AtomicU32` floor directly with WAND.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_prepared_documents_with_shared_floor(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        initial_score_floor: Option<f32>,
        shared_threshold: Option<Arc<AtomicU32>>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        self.bm25_search_prepared_documents_impl(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            initial_score_floor,
            shared_threshold,
            None,
            memory,
        )
        .await
    }

    /// Search with a vocabulary/scorer pair prepared once across every
    /// physical segment. No fuzzy expansion or local scorer construction is
    /// permitted below this boundary.
    #[doc(hidden)]
    pub async fn bm25_search_prepared(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<(Vec<u64>, Vec<f32>)> {
        let documents = self
            .bm25_search_prepared_documents(prepared, params, operator, prefilter, metrics)
            .await?;
        Ok(documents
            .into_iter()
            .map(|document| (document.row_id, document.score.0))
            .unzip())
    }

    /// Search logical FTS documents with a vocabulary/scorer pair prepared
    /// once across every physical segment.
    #[doc(hidden)]
    pub async fn bm25_search_prepared_documents(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<Vec<ScoredDoc>> {
        self.bm25_search_prepared_documents_with_memory(
            prepared, params, operator, prefilter, metrics, None, None,
        )
        .await
        .map(|results| results.rows)
    }

    /// Return ranked documents and their immutable (partition ID, doc ordinal)
    /// locations under the same search budget. Legacy segments have no locations.
    #[doc(hidden)]
    pub async fn bm25_search_prepared_with_locations(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> Result<(FtsSearchResults<ScoredDoc>, FtsSearchResults<(u64, u32)>)> {
        let mut locations = FtsSearchResults::unaccounted(Vec::new());
        let documents = self
            .bm25_search_prepared_documents_impl(
                prepared,
                params,
                operator,
                prefilter,
                metrics,
                None,
                None,
                Some(&mut locations),
                memory,
            )
            .await?;
        Ok((documents, locations))
    }

    /// Search logical FTS documents with a prepared vocabulary/scorer pair and
    /// an exclusive initial raw-score floor.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_prepared_documents_with_score_floor(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        initial_score_floor: f32,
    ) -> Result<Vec<ScoredDoc>> {
        self.bm25_search_prepared_documents_with_memory(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            Some(initial_score_floor),
            None,
        )
        .await
        .map(|results| results.rows)
    }

    fn validate_initial_score_floor(&self, initial_score_floor: Option<f32>) -> Result<()> {
        if let Some(floor) = initial_score_floor {
            if self.is_legacy() {
                return Err(Error::invalid_input(
                    "an initial Match WAND score floor requires a modern FTS index",
                ));
            }
            if !floor.is_finite() {
                return Err(Error::invalid_input(format!(
                    "initial Match WAND score floor must be finite, got {floor}"
                )));
            }
        }
        Ok(())
    }

    /// Run a native prepared document search with the query's shared memory accounting.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_prepared_documents_with_memory(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        initial_score_floor: Option<f32>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        self.ensure_live()?;
        self.bm25_search_prepared_documents_impl(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            initial_score_floor,
            None,
            None,
            memory,
        )
        .await
    }

    fn validate_prepared_admission(
        &self,
        prepared: &PreparedBm25Query,
        memory: Option<&FtsSearchMemory>,
        memory_pool: Option<&Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        require_pool: bool,
    ) -> Result<()> {
        let index_budget = index_payload_budget(self.live_store()?.as_ref());
        if index_budget.is_none() && !prepared.is_admitted() {
            return Ok(());
        }
        let Some(budget) = index_budget else {
            return Err(Error::invalid_input(
                "an admitted prepared FTS scorer requires the same admitted index reader",
            ));
        };
        if !prepared.matches_budget(budget) {
            return Err(Error::invalid_input(
                "the prepared FTS scorer requires the same budget used to open its index",
            ));
        }
        let memory_ok = match (memory, memory_pool, require_pool) {
            (Some(memory), Some(pool), _) => memory.matches_budget(budget, pool),
            (Some(memory), None, false) => memory.matches_budget_only(budget),
            _ => false,
        };
        if !memory_ok {
            return Err(Error::invalid_input(
                "the prepared FTS scorer requires the same budget used to open its index",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn bm25_search_prepared_documents_impl(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        initial_score_floor: Option<f32>,
        shared_threshold: Option<Arc<AtomicU32>>,
        locations: Option<&mut FtsSearchResults<(u64, u32)>>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        self.validate_prepared_admission(&prepared, memory.as_deref(), None, false)?;
        self.validate_initial_score_floor(initial_score_floor)?;
        if (operator == Operator::And || params.phrase_slop.is_some())
            && !prepared.has_all_query_positions()
        {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        let prepared_owner = prepared.clone();
        let scorer = prepared.scorer();
        let reusable_scorer = prepared.reusable_scorer();
        let term_ids = prepared
            .term_ids()
            .and_then(|term_ids| term_ids.for_segment(self, prepared.tokens().len()));
        self.bm25_search_final_documents(
            prepared.tokens().clone(),
            params,
            operator,
            prefilter,
            metrics,
            scorer.as_ref(),
            reusable_scorer,
            initial_score_floor,
            shared_threshold,
            term_ids,
            locations,
            memory,
            Some(prepared_owner),
        )
        .await
    }

    /// Execute an exact `(score DESC, _rowaddr ASC)` search-after query against this
    /// segment using a canonical prepared vocabulary and global BM25 scorer.
    ///
    /// Passed orthogonally to [`FtsSearchParams`] so existing struct-literal callers remain
    /// unchanged. Uses local `CompetitiveFloorMode::Exclusive` block-max pruning,
    /// suffix-first cursor seek, and cross-partition cursor-tie saturation skipping
    /// whenever local `doc_id` implies strictly increasing `_rowaddr` (positive finite
    /// boost, `wand_factor == 1.0`, unremapped/ordered `_rowaddr` projection); automatically
    /// falls back to `CompetitiveFloorMode::Inclusive` whenever local rank keys are
    /// non-monotonic or a sibling partition's shared floor holds up the threshold. When
    /// `row_id_to_addr` is `Some`, stored identifiers (for legacy `_rowid`-domain segments
    /// under `stable_row_ids`) are resolved to snapshot `_rowaddr` before local heap
    /// admission/eviction.
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_prepared_after(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        after: Option<crate::scalar::inverted::query::FtsSearchAfter>,
        boost: f32,
        row_id_to_addr: Option<crate::scalar::inverted::query::RowIdToAddrFn>,
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
    ) -> Result<Vec<(u64, f32)>> {
        self.bm25_search_prepared_after_with_memory(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            after,
            boost,
            row_id_to_addr,
            memory_pool,
            None,
        )
        .await
        .map(|results| results.rows)
    }

    /// Produce all exact Match/Phrase scores in one pinned physical window.
    /// Use the same prepared corpus statistics when the window moves between
    /// workers. The bound is the window's cardinality, including ties, so no
    /// result is lost before the parent combines its clauses.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_score_window_admitted(
        &self,
        prepared: &PreparedBm25Query,
        params: &FtsSearchParams,
        operator: Operator,
        boost: f32,
        window: Range<u64>,
        mask: &RowAddrMask,
        metrics: Arc<dyn MetricsCollector>,
        pool: Arc<dyn MemoryPool>,
        memory: Arc<FtsSearchMemory>,
    ) -> Result<FtsSearchResults<(u64, f32)>> {
        if window.start > window.end
            || (!window.is_empty()
                && RowAddress::from(window.start).fragment_id()
                    != RowAddress::from(window.end - 1).fragment_id())
        {
            return Err(Error::invalid_input(
                "FTS requires one physical fragment window",
            ));
        }
        if params.limit.is_some() || params.wand_factor != 1.0 || params.expands_vocabulary() {
            return Err(Error::invalid_input(
                "FTS window requires exact prepared terms and no leaf limit",
            ));
        }
        if !boost.is_finite() || boost < 0.0 {
            return Err(Error::invalid_input(format!(
                "bm25_score_window_admitted requires finite non-negative boost, got {boost}"
            )));
        }
        self.validate_prepared_admission(prepared, Some(memory.as_ref()), Some(&pool), true)?;
        self.validate_admitted_row_documents(memory.as_ref())?;
        if self.allowed_rows().is_some() {
            return Err(Error::backpressure(
                "admitted FTS windows require native segment ownership",
            ));
        }
        let rows = usize::try_from(window.end - window.start)
            .map_err(|_| Error::backpressure("FTS row window does not fit in usize"))?;
        if rows == 0 || prepared.tokens().is_empty() {
            return Ok(FtsSearchResults::new(Some(memory.as_ref())));
        }
        let workspace = rows
            .checked_mul(8)
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(|| Error::backpressure("FTS row mask exceeds its size bound"))?;
        let lease = memory.reservation();
        reserve_bytes(Some(&lease), workspace)?;
        let allowed = window.filter(|&address| mask.selected(address)).collect();
        let filter = Arc::new(WindowPreFilter(Arc::new(RowAddrMask::from_allowed(
            allowed,
        ))));
        let prepared = Arc::new(prepared.clone().with_input_reservation(lease));
        // A zero multiplier leaves membership intact. Score the complete
        // window with unit boost so the native collector can find every
        // match, then scale before handing rows to the compound scorer.
        let native_boost = if boost == 0.0 { 1.0 } else { boost };
        let mut results = self
            .bm25_search_prepared_after_with_memory(
                prepared,
                Arc::new(params.clone().with_limit(Some(rows))),
                operator,
                filter,
                metrics,
                None,
                native_boost,
                None,
                Some(pool),
                Some(memory),
            )
            .await?;
        if boost == 0.0 {
            for (_, score) in &mut results.rows {
                *score = 0.0;
            }
            results.rows.sort_unstable_by_key(|(address, _)| *address);
        }
        Ok(results)
    }

    /// Execute a cursor search with shared posting and scoring accounting.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_prepared_after_with_memory(
        &self,
        prepared: Arc<crate::scalar::inverted::PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        after: Option<crate::scalar::inverted::query::FtsSearchAfter>,
        boost: f32,
        row_id_to_addr: Option<crate::scalar::inverted::query::RowIdToAddrFn>,
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> Result<FtsSearchResults<(u64, f32)>> {
        self.ensure_live()?;
        if self.is_legacy() {
            return Err(Error::not_supported_source(
                "bm25_search_prepared_after does not support legacy inverted index format; use the general FTS pagination fallback"
                    .into(),
            ));
        }
        if self.params.get_document_granularity().is_list_element() {
            return Err(Error::invalid_input(
                "bm25_search_prepared_after does not support ListElement document granularity",
            ));
        }
        if !boost.is_finite() || boost <= 0.0 {
            return Err(Error::invalid_input(format!(
                "bm25_search_prepared_after requires finite positive boost, got {boost}"
            )));
        }
        if params.wand_factor != 1.0 {
            return Err(Error::invalid_input(format!(
                "bm25_search_prepared_after requires exact wand_factor == 1.0, got {}",
                params.wand_factor
            )));
        }
        if let Some(cursor) = after
            && (!cursor.score().is_finite() || cursor.score_bits == (-0.0_f32).to_bits())
        {
            return Err(Error::invalid_input(format!(
                "bm25_search_prepared_after received invalid FtsSearchAfter score_bits (0x{:08x})",
                cursor.score_bits
            )));
        }
        self.bm25_search_ranked_prepared(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            after,
            boost,
            row_id_to_addr,
            None,
            None,
            memory_pool,
            memory,
            |doc, output_id| (output_id, doc.score.0),
        )
        .await
    }

    /// Select exact bounded candidates by score, stable row ID and list coordinate.
    /// The output callback receives the ranked document and its stored identifier.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn bm25_search_prepared_with_stable_row_ids<T: Send>(
        &self,
        prepared: Arc<PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        boost: f32,
        stable_row_id: FtsStableRowIdResolver,
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        memory: Option<Arc<FtsSearchMemory>>,
        output: impl FnMut(ScoredDoc, u64) -> T + Send,
    ) -> Result<FtsSearchResults<T>> {
        self.ensure_live()?;
        if !boost.is_finite() {
            return Err(Error::invalid_input(format!(
                "stable row ID FTS requires finite boost, got {boost}"
            )));
        }
        // An approximate competitive floor can discard equal-score candidates.
        let params = if params.wand_factor == 1.0 {
            params
        } else {
            Arc::new(params.as_ref().clone().with_wand_factor(1.0))
        };
        self.bm25_search_ranked_prepared(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            None,
            boost,
            None,
            Some(stable_row_id),
            None,
            memory_pool,
            memory,
            output,
        )
        .await
    }

    /// Resolve an unboosted Match tie in one segment by stored row address.
    /// The caller must supply the same prepared query, ready prefilter and kth
    /// score as the probe. Use the ordinary completion path on `None`.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion_execution::memory_pool::MemoryPool;
    /// # use lance_index::{metrics::MetricsCollector, prefilter::PreFilter};
    /// # use lance_index::scalar::inverted::{InvertedIndex, PreparedBm25Query, query::{FtsSearchParams, Operator}};
    /// # async fn example(index: &InvertedIndex, query: Arc<PreparedBm25Query>,
    /// #     params: &FtsSearchParams, filter: Arc<dyn PreFilter>, metrics: Arc<dyn MetricsCollector>,
    /// #     pool: Arc<dyn MemoryPool>, kth_score: f32) -> lance_core::Result<()> {
    /// let rows = index.try_complete_wand_ties(
    ///     query, params, Operator::Or, filter, metrics, 10, kth_score, pool,
    /// ).await?;
    /// if let Some(rows) = rows {
    ///     assert!(rows.len() <= 10);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn try_complete_wand_ties(
        &self,
        prepared: Arc<PreparedBm25Query>,
        params: &FtsSearchParams,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        limit: usize,
        score_floor: f32,
        pool: Arc<dyn MemoryPool>,
    ) -> Result<Option<Vec<ScoredDoc>>> {
        self.ensure_live()?;
        self.validate_initial_score_floor(Some(score_floor))?;
        // Ranked collection pins the address column. Keep sparse reads for cold
        // partitions and avoid introducing a new reservation in a bounded pool.
        if !matches!(pool.memory_limit(), MemoryLimit::Infinite)
            || params.wand_factor != 1.0
            || params.phrase_slop.is_some()
            || params.expands_vocabulary()
            || self.params.get_document_granularity().is_list_element()
            || !self.document_projections_resident_now()
        {
            return Ok(None);
        }
        let ranked = self
            .bm25_search_ranked_prepared(
                prepared,
                Arc::new(params.clone().with_limit(Some(limit))),
                operator,
                prefilter,
                metrics,
                None,
                1.0,
                None,
                Some(FtsStableRowIdResolver::StoredIds),
                Some(score_floor),
                Some(pool),
                None,
                |doc, _| doc,
            )
            .await?;
        Ok(Some(ranked.rows))
    }

    #[allow(clippy::too_many_arguments)]
    async fn bm25_search_ranked_prepared<T: Send>(
        &self,
        prepared: Arc<PreparedBm25Query>,
        mut params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        after: Option<FtsSearchAfter>,
        boost: f32,
        resolve_rank_key: Option<RowIdToAddrFn>,
        stable_resolver: Option<FtsStableRowIdResolver>,
        initial_score_floor: Option<f32>,
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        memory: Option<Arc<FtsSearchMemory>>,
        output: impl FnMut(ScoredDoc, u64) -> T + Send,
    ) -> Result<FtsSearchResults<T>> {
        self.validate_prepared_admission(&prepared, memory.as_deref(), memory_pool.as_ref(), true)?;
        if (operator == Operator::And || params.phrase_slop.is_some())
            && !prepared.has_all_query_positions()
        {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        let limit = params.limit.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        let tokens = prepared.tokens().clone();
        let scorer = prepared.scorer();
        let impact_scorer = select_impact_scorer(
            scorer.as_ref(),
            prepared.reusable_scorer(),
            || self.is_legacy(),
            || *LANCE_FTS_REUSE_PREPARED_SCORER_ENABLED,
        );
        let mask = self.restrict_mask(prefilter.mask());
        if self.is_legacy() {
            let ranked = stable_resolver.map(|resolver| (resolver, boost));
            return self
                .bm25_search_legacy(
                    tokens,
                    params,
                    operator,
                    mask,
                    metrics,
                    scorer,
                    impact_scorer,
                    limit,
                    ranked,
                    memory.as_deref(),
                    output,
                )
                .await;
        }

        if params.phrase_slop == Some(0)
            && tokens.len() == 1
            && self
                .partitions
                .iter()
                .all(|partition| partition.inverted_list.has_positions())
        {
            params = Arc::new(params.as_ref().clone().with_phrase_slop(None));
        }
        if !self.has_resident_document_projections() && self.corpus_stats.get().is_none() {
            let io_stats = metrics.io_stats().map(|s| s.recorder());
            self.aggregate_corpus_stats_with_io_stats(io_stats).await?;
        }
        let term_ids = prepared
            .term_ids()
            .and_then(|term_ids| term_ids.for_segment(self, tokens.len()));
        self.bm25_search_modern_after(
            prepared.clone(),
            params,
            operator,
            mask,
            metrics,
            impact_scorer,
            limit,
            term_ids,
            after,
            boost,
            resolve_rank_key,
            stable_resolver,
            initial_score_floor,
            memory_pool,
            memory,
            output,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn bm25_search_modern_after<T: Send>(
        &self,
        prepared: Arc<PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        mask: Arc<RowAddrMask>,
        metrics: Arc<dyn MetricsCollector>,
        impact_scorer: Arc<MemBM25Scorer>,
        limit: usize,
        term_ids: Option<SegmentTermIds<'_>>,
        after: Option<crate::scalar::inverted::query::FtsSearchAfter>,
        boost: f32,
        resolve_rank_key: Option<RowIdToAddrFn>,
        stable_resolver: Option<FtsStableRowIdResolver>,
        initial_score_floor: Option<f32>,
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        memory: Option<Arc<FtsSearchMemory>>,
        output: impl FnMut(ScoredDoc, u64) -> T + Send,
    ) -> Result<FtsSearchResults<T>> {
        Box::pin(self.bm25_search_modern_after_inner(
            prepared,
            params,
            operator,
            mask,
            metrics,
            impact_scorer,
            limit,
            term_ids,
            after,
            boost,
            resolve_rank_key,
            stable_resolver,
            memory_pool,
            memory,
            output,
        ))
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn bm25_search_modern_after_inner<T: Send>(
        &self,
        prepared: Arc<PreparedBm25Query>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        mask: Arc<RowAddrMask>,
        metrics: Arc<dyn MetricsCollector>,
        impact_scorer: Arc<MemBM25Scorer>,
        limit: usize,
        term_ids: Option<SegmentTermIds<'_>>,
        after: Option<crate::scalar::inverted::query::FtsSearchAfter>,
        boost: f32,
        resolve_rank_key: Option<RowIdToAddrFn>,
        stable_resolver: Option<FtsStableRowIdResolver>,
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        memory: Option<Arc<FtsSearchMemory>>,
        mut output: impl FnMut(ScoredDoc, u64) -> T + Send,
    ) -> Result<FtsSearchResults<T>> {
        let tokens = prepared.tokens();
        let stable_order = stable_resolver.is_some();
        let store = self.live_store()?;
        let strict = index_payload_budget(store.as_ref()).is_some();
        // A shared floor is inclusive. A later partition can still supply a
        // smaller row address at exactly the probed score.
        let impact_shared_threshold = Arc::new(AtomicU32::new(
            initial_score_floor.unwrap_or(f32::NEG_INFINITY).to_bits(),
        ));
        let cursor_tie_domain_is_row_addr = after.is_some()
            && resolve_rank_key.is_none()
            && stable_resolver.is_none()
            && boost > 0.0
            && boost.is_finite()
            && params.wand_factor == 1.0;
        let cursor_tie_kth_row_addr =
            cursor_tie_domain_is_row_addr.then(|| Arc::new(AtomicU64::new(u64::MAX)));
        let shared_norm_addends = SharedNormAddends::default();
        let is_phrase_query = params.phrase_slop.is_some();
        let searched_partitions = self
            .partitions
            .iter()
            .enumerate()
            .filter(|(partition_ordinal, part)| {
                term_ids.map_or_else(
                    || part.may_match_tokens(tokens.as_ref(), operator, is_phrase_query),
                    |term_ids| {
                        token_ids_may_match(
                            tokens.as_ref(),
                            term_ids.partition(*partition_ordinal),
                            operator,
                            is_phrase_query,
                        )
                    },
                )
            })
            .map(|(ordinal, part)| (ordinal, Arc::clone(part)))
            .collect::<Vec<_>>();
        if searched_partitions.is_empty() {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        let total_searched_partitions = searched_partitions.len();
        let query_defer_eligible = after.is_none()
            && matches!(stable_resolver, Some(FtsStableRowIdResolver::StoredIds))
            && mask.is_select_all()
            && params.limit.is_some_and(|k| k > 0 && k < usize::MAX)
            && boost > 0.0
            && boost.is_finite();
        let partition_waves = if let Some(cursor) = after
            && cursor_tie_domain_is_row_addr
            && searched_partitions.len() > 1
        {
            // Snapshot each partition's cached hull bucket once before sorting so
            // concurrent cache validation or eviction cannot mutate a sort key
            // mid-sort and violate slice::sort's strict weak ordering.
            let mut keyed: Vec<_> = searched_partitions
                .into_iter()
                .map(|(ordinal, part)| {
                    let hull = part
                        .docs
                        .modern()
                        .and_then(|docs| docs.peek_cached_live_address_hull());
                    let (bucket, min_addr) = cursor_hull_bucket(hull, cursor.row_addr);
                    ((bucket, min_addr, ordinal), (ordinal, part))
                })
                .collect();
            keyed.sort_unstable_by_key(|(key, _)| *key);
            let first_bucket = keyed[0].0.0;
            let mut ordered: Vec<(usize, Arc<InvertedPartition>)> =
                keyed.into_iter().map(|(_, item)| item).collect();
            // When the leading partition straddles or immediately follows the
            // cursor (bucket 0 or 1) and a limit is set, run it first as a
            // single-partition wave so cursor-tier saturation publishes
            // `cursor_tie_kth_row_addr` before any strict-prefix or higher
            // suffix partitions perform I/O or scoring.
            if params.limit.is_some() && first_bucket <= 1 {
                let rest = ordered.split_off(1);
                vec![ordered, rest]
            } else {
                vec![ordered]
            }
        } else {
            vec![searched_partitions]
        };
        let search_guard = super::scheduling::MODERN_SEARCHES.enter();
        let workers = get_num_compute_intensive_cpus().min(32);
        let io_parallelism = self.live_store()?.io_parallelism();
        let mut ranked_addresses = BinaryHeap::new();
        let address_memory = memory
            .as_deref()
            .filter(|_| !stable_order)
            .map(FtsSearchMemory::reservation);
        let mut ranked_rows =
            FtsRankedDocumentHeap::new(limit, memory.as_deref().filter(|_| stable_order));
        let mut deferred_state = GlobalDeferredState::new(
            limit,
            boost,
            total_searched_partitions,
            &impact_shared_threshold,
            memory.as_deref(),
        );
        let mut carried_single_part_permit: Option<OwnedMutexGuard<()>> = None;
        for wave in partition_waves {
            let (chunk_size, buffered_chunks) =
                search_guard.scheduling(wave.len(), workers, io_parallelism, memory.as_deref());
            let mut parts = stream::iter(wave)
                .chunks(chunk_size)
                .map(|chunk| {
                    let prepared = prepared.clone();
                    let tokens = tokens.clone();
                    let params = params.clone();
                    let mask = mask.clone();
                    let metrics = metrics.clone();
                    let impact_scorer = impact_scorer.clone();
                    let impact_shared_threshold = impact_shared_threshold.clone();
                    let cursor_tie_kth_row_addr = cursor_tie_kth_row_addr.clone();
                    let shared_norm_addends = shared_norm_addends.clone();
                    let resolve_rank_key = resolve_rank_key.clone();
                    let stable_resolver = stable_resolver.clone();
                    let memory_pool = memory_pool.clone();
                    let memory = memory.clone();
                    async move {
                        let load_tokens = tokens.clone();
                        let load_params = params.clone();
                        let load_mask = mask.clone();
                        let load_metrics = metrics.clone();
                        let load_memory_pool = memory_pool.clone();
                        let load_memory = memory.clone();
                        let load_cursor_tie_kth = cursor_tie_kth_row_addr.clone();
                        let load_stable_resolver = stable_resolver;
                        let loads = chunk.into_iter().map(move |(partition_ordinal, part)| {
                            let tokens = load_tokens.clone();
                            let params = load_params.clone();
                            let mask = load_mask.clone();
                            let metrics = load_metrics.clone();
                            let memory_pool = load_memory_pool.clone();
                            let memory = load_memory.clone();
                            let cursor_tie_kth = load_cursor_tie_kth.clone();
                            let stable_resolver = load_stable_resolver.clone();
                            let partition_term_ids =
                                term_ids.map(|term_ids| term_ids.partition(partition_ordinal));
                            async move {
                                #[cfg(test)]
                                let _in_flight_guard =
                                    deferred_test_stats::InFlightPartitionGuard::enter();
                                let documents = part.docs.modern().ok_or_else(|| {
                                    Error::internal(
                                        "modern index contains legacy partition documents",
                                    )
                                })?;
                                if mask.max_len() == Some(0) {
                                    return Result::Ok(None);
                                }
                                if query_defer_eligible && !documents.is_remapped() {
                                    let Some((postings, coordinates, lengths, lengths_memory)) =
                                        load_partition_scoring_inputs(
                                            part.as_ref(),
                                            documents,
                                            tokens.as_ref(),
                                            params.as_ref(),
                                            operator,
                                            metrics.as_ref(),
                                            partition_term_ids,
                                            memory.as_deref(),
                                            true,
                                        )
                                        .await?
                                    else {
                                        return Result::Ok(None);
                                    };
                                    let resident_opt = match documents
                                        .acquire_resident_address_projection(memory_pool.as_ref())
                                    {
                                        Ok(resident) => resident,
                                        Err(err) if FtsSearchMemory::is_budget_error(&err) => None,
                                        Err(err) => return Err(err),
                                    };
                                    if let Some((address_projection, addr_reservation)) =
                                        resident_opt
                                    {
                                        return Result::Ok(Some((
                                            partition_ordinal,
                                            part,
                                            lengths,
                                            DocVisibility::All,
                                            postings,
                                            Some(address_projection),
                                            coordinates,
                                            None,
                                            0usize,
                                            (addr_reservation, None, lengths_memory),
                                        )));
                                    }
                                    if postings.has_grouped_terms() {
                                        let addr_bytes =
                                            documents.address_projection_decode_bytes();
                                        let (address_projection, addr_reservation) = documents
                                            .address_projection_for_search(
                                                memory_pool.as_ref(),
                                                metrics.io_stats().map(|stats| stats.recorder()),
                                            )
                                            .await?;
                                        return Result::Ok(Some((
                                            partition_ordinal,
                                            part,
                                            lengths,
                                            DocVisibility::All,
                                            postings,
                                            Some(address_projection),
                                            coordinates,
                                            None,
                                            addr_bytes,
                                            (addr_reservation, None, lengths_memory),
                                        )));
                                    }
                                    return Result::Ok(Some((
                                        partition_ordinal,
                                        part,
                                        lengths,
                                        DocVisibility::All,
                                        postings,
                                        None,
                                        coordinates,
                                        None,
                                        0usize,
                                        (None, None, lengths_memory),
                                    )));
                                }
                                if let (Some(cursor), Some(shared_kth)) =
                                    (after, cursor_tie_kth.as_ref())
                                    && cursor_hull_pruned(
                                        documents.peek_cached_live_address_hull(),
                                        cursor,
                                        shared_kth,
                                    )
                                {
                                    return Result::Ok(None);
                                }
                                // The admitted path uses the exact address mask
                                // without a retained reverse-lookup permutation.
                                let materialize_selected = !strict
                                    && operator == Operator::Or
                                    && mask.max_len().is_some_and(|selected| {
                                        u128::from(selected).saturating_mul(100)
                                            <= u128::from(*FLAT_SEARCH_PERCENT_THRESHOLD)
                                                .saturating_mul(documents.len() as u128)
                                    });
                                // Admit or pin the reverse lookup before decoding the address column.
                                let (pinned_reverse_lookup, lookup_bytes) =
                                    if materialize_selected && !mask.is_select_all() {
                                        documents.pin_or_size_reverse_lookup()
                                    } else {
                                        (None, 0)
                                    };
                                let addr_bytes = documents
                                    .address_projection_decode_bytes()
                                    .saturating_add(lookup_bytes);
                                let lookup_reservation = if lookup_bytes > 0
                                    && let Some(pool) = &memory_pool
                                {
                                    let reservation =
                                        datafusion_execution::memory_pool::MemoryConsumer::new(
                                            "FtsSearchAfterReverseLookup",
                                        )
                                        .register(pool);
                                    reserve_bytes(Some(&reservation), lookup_bytes)?;
                                    Some(Arc::new(reservation))
                                } else {
                                    None
                                };
                                let (address_projection, addr_reservation) = documents
                                    .address_projection_for_search(
                                        memory_pool.as_ref(),
                                        metrics.io_stats().map(|stats| stats.recorder()),
                                    )
                                    .await?;
                                if let (Some(cursor), Some(shared_kth)) =
                                    (after, cursor_tie_kth.as_ref())
                                    && cursor_hull_pruned(
                                        address_projection.peek_cached_monotonic_hull(),
                                        cursor,
                                        shared_kth,
                                    )
                                {
                                    return Result::Ok(None);
                                }
                                let visibility = documents
                                    .visibility_with_projection(
                                        address_projection.clone(),
                                        mask.clone(),
                                        materialize_selected,
                                        lookup_reservation.clone(),
                                        pinned_reverse_lookup,
                                    )
                                    .await?;
                                if !visibility
                                    .may_match_with_guard(
                                        addr_reservation.clone(),
                                        #[cfg(test)]
                                        documents.live_hull_pause_hook(),
                                    )
                                    .await?
                                {
                                    return Result::Ok(None);
                                }
                                let Some((postings, coordinates, lengths, lengths_memory)) =
                                    load_partition_scoring_inputs(
                                        part.as_ref(),
                                        documents,
                                        tokens.as_ref(),
                                        params.as_ref(),
                                        operator,
                                        metrics.as_ref(),
                                        partition_term_ids,
                                        memory.as_deref(),
                                        stable_order,
                                    )
                                    .await?
                                else {
                                    return Result::Ok(None);
                                };
                                let scoped_rank_key = match stable_resolver {
                                    Some(resolver @ FtsStableRowIdResolver::RowAddresses(_)) => {
                                        let fragments = address_projection
                                            .candidate_fragment_scope(&visibility)
                                            .await?;
                                        Some(resolver.prepare(fragments).await?)
                                    }
                                    Some(FtsStableRowIdResolver::StoredIds) | None => None,
                                };
                                Result::Ok(Some((
                                    partition_ordinal,
                                    part,
                                    lengths,
                                    visibility,
                                    postings,
                                    Some(address_projection),
                                    coordinates,
                                    scoped_rank_key,
                                    addr_bytes,
                                    (addr_reservation, lookup_reservation, lengths_memory),
                                )))
                            }
                        });
                        let loads = stream::iter(loads)
                            .buffer_unordered(io_parallelism)
                            .try_filter_map(|loaded| async move { Ok(loaded) });

                        #[cfg(test)]
                        let scoped_test_stats = deferred_test_stats::current();
                        let results = super::scheduling::score_ready_partitions(
                        memory.clone(),
                        loads,
                        chunk_size,
                        |(_, _, _, _, postings, _, (_, coordinates_memory), _, addr_bytes, _)| {
                            postings
                                .approx_retained_bytes()
                                .saturating_add(*addr_bytes)
                                .saturating_add(
                                    coordinates_memory
                                        .as_ref()
                                        .map_or(0, MemoryReservation::size),
                                )
                        },
                        move |mut loaded| {
                            let _prepared = &prepared;
                            if let Some(cursor) = after
                                && cursor_tie_kth_row_addr.is_some()
                                && loaded.len() > 1
                            {
                                loaded.sort_by_cached_key(
                                    |(_, _, _, _, _, address_projection, _, _, _, _)| {
                                        let hull = address_projection
                                            .as_ref()
                                            .and_then(|proj| proj.peek_cached_monotonic_hull());
                                        cursor_hull_bucket(hull, cursor.row_addr)
                                    },
                                );
                            }
                            let mut results =
                                FtsSearchResults::with_capacity(loaded.len(), memory.as_deref())?;
                            for (
                                partition_ordinal,
                                part,
                                lengths,
                                visibility,
                                postings,
                                address_projection,
                                (coordinates, coordinates_memory),
                                scoped_rank_key,
                                _addr_bytes,
                                (_addr_reservation, _lookup_reservation, lengths_memory),
                            ) in loaded
                            {
                                let Some(address_projection) = address_projection else {
                                    // Global-first Phase 1 deferred `StoredIds` scoring:
                                    // score against `DocVisibility::All` with zero cold
                                    // `_rowaddr` I/O and emit compact `DeferredCandidates`
                                    // or `DeferredOverflow` for Phase 2 reconciliation.
                                    let LoadedPostings {
                                        postings,
                                        postings_memory,
                                        grouped_expansions,
                                        ..
                                    } = postings.into_loaded(
                                        tokens.as_ref(),
                                        impact_scorer.as_ref(),
                                        memory.as_deref(),
                                    )?;
                                    if postings.is_empty() {
                                        drop(postings_memory);
                                        continue;
                                    }
                                    let mut single_part_seeds = if total_searched_partitions == 1 {
                                        Some(extract_posting_seeds(&postings, memory.as_deref())?)
                                    } else {
                                        None
                                    };
                                    let idf_memory =
                                        memory.as_deref().map(FtsSearchMemory::reservation);
                                    let idf_by_position = idf_by_position(
                                        &postings,
                                        impact_scorer.as_ref(),
                                        idf_memory.as_ref(),
                                    )?;
                                    let candidate_memory =
                                        memory.as_deref().map(FtsSearchMemory::reservation);
                                    let deferred_tie_cfg = {
                                        #[cfg(test)]
                                        {
                                            match scoped_test_stats
                                                .as_deref()
                                                .and_then(|stats| stats.caps)
                                            {
                                                Some((max_entries, max_bytes)) => {
                                                    DeferredTieConfig::new(boost)
                                                        .with_caps(max_entries, max_bytes)
                                                }
                                                None => DeferredTieConfig::new(boost),
                                            }
                                        }
                                        #[cfg(not(test))]
                                        {
                                            DeferredTieConfig::new(boost)
                                        }
                                    };
                                    let (candidates, summary) =
                                        part.bm25_search_modern_deferred_tie(
                                            lengths.as_ref(),
                                            params.as_ref(),
                                            operator,
                                            postings,
                                            postings_memory,
                                            Some(impact_scorer.clone()),
                                            shared_norm_addends.clone(),
                                            metrics.as_ref(),
                                            impact_shared_threshold.clone(),
                                            deferred_tie_cfg,
                                            &coordinates,
                                            memory.as_deref(),
                                            candidate_memory.as_ref(),
                                        )?;
                                    #[cfg(test)]
                                    if let Some(stats) = scoped_test_stats.as_deref() {
                                        stats.record_overflow(
                                            summary.overflow_count,
                                            summary.overflow.map(|(_, _, reason)| reason),
                                        );
                                    }
                                    let scored = rescore_partition_candidates_with_memory(
                                        PartitionCandidates {
                                            idf_by_position,
                                            grouped_expansions,
                                            candidates,
                                        },
                                        impact_scorer.as_ref(),
                                        memory.as_deref(),
                                        candidate_memory,
                                        idf_memory,
                                    )?;
                                    let (scored_rows, _scored_memory) = scored.into_parts();
                                    let canonical_score = |raw: f32| {
                                        normalize_fts_score(if boost == 1.0 {
                                            raw
                                        } else {
                                            raw * boost
                                        })
                                    };
                                    if let Some((
                                        overflow_tier_boosted,
                                        overflow_tier_heap_count,
                                        _reason,
                                    )) = summary.overflow
                                    {
                                        let above_count = scored_rows
                                            .iter()
                                            .filter(|&&(_, raw)| {
                                                let s = canonical_score(raw);
                                                !s.is_nan()
                                                    && s.total_cmp(&overflow_tier_boosted)
                                                        == std::cmp::Ordering::Greater
                                            })
                                            .count();
                                        let above_res = FtsSearchResults::with_capacity(
                                            above_count,
                                            memory.as_deref(),
                                        )?;
                                        let (mut above_vec, above_mem) = above_res.into_parts();
                                        let mut coord_bytes = 0usize;
                                        for (doc_id, raw_score) in scored_rows {
                                            let score = canonical_score(raw_score);
                                            if score.is_nan()
                                                || score.total_cmp(&overflow_tier_boosted)
                                                    != std::cmp::Ordering::Greater
                                            {
                                                continue;
                                            }
                                            let mut doc_index =
                                                Vec::with_capacity(coordinates.len());
                                            doc_index.extend(coordinates.iter().map(|col| {
                                                col.value(doc_id.get() as usize)
                                            }));
                                            coord_bytes = coord_bytes.saturating_add(
                                                doc_index
                                                    .capacity()
                                                    .saturating_mul(size_of::<u32>()),
                                            );
                                            above_vec.push(DeferredDoc {
                                                doc_id,
                                                score,
                                                doc_index,
                                            });
                                        }
                                        reserve_bytes(above_mem.reservation(), coord_bytes)?;
                                        let above_tier_docs =
                                            FtsSearchResults::from_parts(above_vec, above_mem);
                                        let single_part_replay = single_part_seeds.take().map(
                                            |(seeds, seed_memory)| SinglePartReplayState {
                                                seeds,
                                                seed_memory,
                                                lengths,
                                                lengths_memory,
                                                coordinates,
                                                coordinates_memory,
                                            },
                                        );
                                        results.rows.push(
                                            ExactPartitionCandidates::DeferredOverflow(
                                                DeferredOverflowOutcome {
                                                    partition_ordinal,
                                                    part,
                                                    overflow_tier_boosted,
                                                    overflow_tier_heap_count,
                                                    above_tier_docs,
                                                    single_part_replay,
                                                },
                                            ),
                                        );
                                    } else {
                                        drop(single_part_seeds);
                                        let valid_count = scored_rows
                                            .iter()
                                            .filter(|&&(_, raw)| !canonical_score(raw).is_nan())
                                            .count();
                                        if valid_count > 0 {
                                            let docs_res = FtsSearchResults::with_capacity(
                                                valid_count,
                                                memory.as_deref(),
                                            )?;
                                            let (mut docs_vec, docs_mem) = docs_res.into_parts();
                                            let mut coord_bytes = 0usize;
                                            for (doc_id, raw_score) in scored_rows {
                                                let score = canonical_score(raw_score);
                                                if score.is_nan() {
                                                    continue;
                                                }
                                                let mut doc_index =
                                                    Vec::with_capacity(coordinates.len());
                                                doc_index.extend(coordinates.iter().map(|col| {
                                                    col.value(doc_id.get() as usize)
                                                }));
                                                coord_bytes = coord_bytes.saturating_add(
                                                    doc_index
                                                        .capacity()
                                                        .saturating_mul(size_of::<u32>()),
                                                );
                                                docs_vec.push(DeferredDoc {
                                                    doc_id,
                                                    score,
                                                    doc_index,
                                                });
                                            }
                                            reserve_bytes(docs_mem.reservation(), coord_bytes)?;
                                            results.rows.push(
                                                ExactPartitionCandidates::DeferredCandidates(
                                                    DeferredCandidatesOutcome {
                                                        partition_ordinal,
                                                        part,
                                                        docs: FtsSearchResults::from_parts(
                                                            docs_vec, docs_mem,
                                                        ),
                                                    },
                                                ),
                                            );
                                        }
                                    }
                                    continue;
                                };
                                let _coordinate_memory = coordinates_memory;
                                let _lengths_memory = lengths_memory;
                                let pruning_eligible = scoped_rank_key.is_none()
                                    && resolve_rank_key.is_none()
                                    && boost > 0.0
                                    && boost.is_finite()
                                    && params.wand_factor == 1.0
                                    && coordinates.is_empty();
                                // Keep run discovery strictly behind `after.is_some()` and
                                // resolver eligibility so cold non-cursor and SRID queries
                                // never trigger an O(N) validation scan.
                                let monotonic_runs = (after.is_some() && pruning_eligible)
                                    .then(|| address_projection.monotonic_row_address_runs())
                                    .flatten();
                                let ordered_projection = (after.is_none()
                                    && pruning_eligible
                                    && address_projection.cached_row_address_order()
                                        == CachedRowAddressOrder::Ordered)
                                .then(|| address_projection.try_ordered_row_addresses().ok())
                                .flatten();
                                let hull = match monotonic_runs.as_ref() {
                                    Some(runs) => runs.live_address_hull(),
                                    None => ordered_projection
                                        .as_ref()
                                        .and_then(|ordered| ordered.live_address_hull()),
                                };
                                if let (Some(cursor), Some(shared_kth)) =
                                    (after, cursor_tie_kth_row_addr.as_ref())
                                    && cursor_hull_pruned(hull, cursor, shared_kth)
                                {
                                    continue;
                                }
                                let LoadedPostings {
                                    postings,
                                    postings_memory,
                                    grouped_expansions,
                                    impact_safe,
                                    exact_scoring_required,
                                    ..
                                } = postings.into_loaded(
                                    tokens.as_ref(),
                                    impact_scorer.as_ref(),
                                    memory.as_deref(),
                                )?;
                                if postings.is_empty() {
                                    drop(postings_memory);
                                    continue;
                                }
                                let use_global_scorer = impact_safe || exact_scoring_required;
                                // `PostingIterator::score` evaluates `grouped_terms` directly via
                                // `impact_scorer` in query order, so `use_global_scorer` keeps
                                // grouped fuzzy AND strictly O(limit) inside `TopKCollector`.
                                let exact_wand_score = use_global_scorer || stable_order;
                                let threshold = if exact_wand_score {
                                    impact_shared_threshold.clone()
                                } else {
                                    Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()))
                                };
                                let wand_scorer = exact_wand_score.then(|| impact_scorer.clone());
                                let idf_memory =
                                    memory.as_deref().map(FtsSearchMemory::reservation);
                                let idf_by_position = idf_by_position(
                                    &postings,
                                    impact_scorer.as_ref(),
                                    idf_memory.as_ref(),
                                )?;
                                let candidate_memory =
                                    memory.as_deref().map(FtsSearchMemory::reservation);
                                let resolver_run_hint = AtomicUsize::new(0);
                                let resolver = |doc_id: u64| -> Result<Option<u64>> {
                                    let Ok(doc_id) = u32::try_from(doc_id) else {
                                        return Ok(None);
                                    };
                                    let mut hint = resolver_run_hint.load(Ordering::Relaxed);
                                    let Some(stored) = address_projection
                                        .address_with_hint(DocId::new(doc_id), &mut hint)
                                    else {
                                        return Ok(None);
                                    };
                                    resolver_run_hint.store(hint, Ordering::Relaxed);
                                    match scoped_rank_key.as_ref().or(resolve_rank_key.as_ref()) {
                                        Some(map) => map(stored),
                                        None => Ok(Some(stored)),
                                    }
                                };
                                let monotonic_local_rank_key = exact_wand_score
                                    && (ordered_projection.is_some()
                                        || monotonic_runs
                                            .as_ref()
                                            .is_some_and(|runs| runs.runs().len() == 1));
                                let scored = if exact_wand_score {
                                    if let (Some(cursor), Some(runs), Some(phase_limit)) =
                                        (after, monotonic_runs.as_ref(), params.limit)
                                        && !postings.iter().any(|p| p.has_grouped_terms())
                                    {
                                        drop(candidate_memory);
                                        if phase_limit == 0 || runs.runs().is_empty() {
                                            drop(postings);
                                            drop(postings_memory);
                                            drop(idf_by_position);
                                            drop(idf_memory);
                                            FtsSearchResults::with_capacity(0, memory.as_deref())?
                                        } else {
                                            // Pre-charge the immutable `PostingSeed` vector and
                                            // owned token buffers before extracting seeds, then
                                            // drop the initial iterators so peak memory covers
                                            // only one active sub-window at a time.
                                            let (seeds, seed_memory) = extract_posting_seeds(
                                                &postings,
                                                memory.as_deref(),
                                            )?;
                                            drop(postings);
                                            drop(postings_memory);

                                            // Start empty: `merge_monotonic_run_results`
                                            // allocates exact merged output capacity only
                                            // when a sub-window produces hits, avoiding
                                            // upfront reservations for large sparse limits.
                                            let mut merged_topk: FtsSearchResults<(
                                                DocId,
                                                f32,
                                                u64,
                                            )> = FtsSearchResults::with_capacity(
                                                0,
                                                memory.as_deref(),
                                            )?;
                                            let canonical_score = |raw: f32| {
                                                normalize_fts_score(if boost == 1.0 {
                                                    raw
                                                } else {
                                                    raw * boost
                                                })
                                            };
                                            let cursor_score = cursor.score();
                                            let shared_kth_val = || {
                                                cursor_tie_kth_row_addr
                                                    .as_ref()
                                                    .map(|shared| {
                                                        shared.load(
                                                            std::sync::atomic::Ordering::Acquire,
                                                        )
                                                    })
                                                    .unwrap_or(u64::MAX)
                                            };
                                            let publish_saturation =
                                                |merged: &FtsSearchResults<(DocId, f32, u64)>| {
                                                    if merged.rows.len() == phase_limit
                                                        && let Some(&(_, raw, row_addr)) =
                                                            merged.rows.last()
                                                        && canonical_score(raw) == cursor_score
                                                        && let Some(shared) =
                                                            cursor_tie_kth_row_addr.as_ref()
                                                    {
                                                        shared.fetch_min(
                                                            row_addr,
                                                            std::sync::atomic::Ordering::AcqRel,
                                                        );
                                                    }
                                                };
                                            let run_subwindow =
                                                |win_start: u64,
                                                 win_end: u64,
                                                 strict_prefix: bool,
                                                 initial_floor: Option<(
                                                    f32,
                                                    CompetitiveFloorMode,
                                                )>,
                                                 merged: &mut FtsSearchResults<(
                                                    DocId,
                                                    f32,
                                                    u64,
                                                )>|
                                                 -> Result<()> {
                                                    if win_start >= win_end
                                                        || !visibility
                                                            .has_selected_in_range(win_start, win_end)
                                                    {
                                                        return Ok(());
                                                    }
                                                    let (
                                                        mut window_postings,
                                                        window_postings_memory,
                                                    ) = reserve_posting_iterators(
                                                        seeds.len(),
                                                        memory.as_deref(),
                                                    )?;
                                                    for seed in &seeds {
                                                        let mut iter =
                                                            seed.to_iterator(memory.as_deref())?;
                                                        iter.seek_lower_bound(win_start);
                                                        if iter
                                                            .current_doc_id()
                                                            .is_some_and(|doc| doc < win_end)
                                                        {
                                                            window_postings.push(iter);
                                                        } else if matches!(operator, Operator::And)
                                                        {
                                                            // AND requires every term to have a
                                                            // posting inside `[win_start, win_end)`.
                                                            drop(iter);
                                                            drop(window_postings);
                                                            drop(window_postings_memory);
                                                            return Ok(());
                                                        }
                                                    }
                                                    if window_postings.is_empty() {
                                                        drop(window_postings);
                                                        drop(window_postings_memory);
                                                        return Ok(());
                                                    }
                                                    let window_min_addr =
                                                        u32::try_from(win_start).ok().and_then(
                                                            |d| {
                                                                address_projection
                                                                    .address(DocId::new(d))
                                                            },
                                                        );
                                                    let window_candidate_memory = memory
                                                        .as_deref()
                                                        .map(FtsSearchMemory::reservation);
                                                    let (window_candidates, _) = part
                                                        .bm25_search_modern_with_search_after_pruned(
                                                            lengths.as_ref(),
                                                            &visibility,
                                                            params.as_ref(),
                                                            operator,
                                                            window_postings,
                                                            wand_scorer.clone(),
                                                            shared_norm_addends.clone(),
                                                            metrics.as_ref(),
                                                            threshold.clone(),
                                                            Some(SearchAfterConfig {
                                                                after,
                                                                resolve_row_addr: &resolver,
                                                                boost,
                                                            }),
                                                            true,
                                                            CursorPruningOptions {
                                                                min_doc_id: win_start,
                                                                max_doc_id_exclusive: Some(win_end),
                                                                cursor_tie_kth_row_addr:
                                                                    cursor_tie_kth_row_addr.clone(),
                                                                strict_prefix_of_cursor:
                                                                    strict_prefix,
                                                                partition_min_row_addr:
                                                                    window_min_addr,
                                                                initial_floor,
                                                                postings_memory:
                                                                    window_postings_memory,
                                                            },
                                                            &coordinates,
                                                            memory.as_deref(),
                                                            window_candidate_memory.as_ref(),
                                                        )?;
                                                    let window_scored =
                                                        rescore_candidates_slice_with_memory(
                                                            &idf_by_position,
                                                            &grouped_expansions,
                                                            window_candidates,
                                                            impact_scorer.as_ref(),
                                                            memory.as_deref(),
                                                            window_candidate_memory.as_ref(),
                                                        )?;
                                                    drop(window_candidate_memory);
                                                    if !window_scored.is_empty() {
                                                        merge_monotonic_run_results(
                                                            merged,
                                                            window_scored,
                                                            &address_projection,
                                                            phase_limit,
                                                            boost,
                                                            memory.as_deref(),
                                                        )?;
                                                    }
                                                    Ok(())
                                                };

                                            let scan_run_window =
                                                |run: &crate::scalar::inverted::documents::MonotonicAddressRun,
                                                 win_start: u64,
                                                 win_end: u64,
                                                 strict_prefix: bool,
                                                 merged: &mut FtsSearchResults<(
                                                    DocId,
                                                    f32,
                                                    u64,
                                                )>|
                                                 -> Result<()> {
                                                    if win_start >= win_end
                                                        || !visibility
                                                            .has_selected_in_range(win_start, win_end)
                                                    {
                                                        return Ok(());
                                                    }
                                                    let old_worst = (merged.rows.len()
                                                        == phase_limit)
                                                        .then(|| merged.rows.last().copied())
                                                        .flatten()
                                                        .map(|(_, raw, addr)| {
                                                            (canonical_score(raw), addr)
                                                        });
                                                    match old_worst {
                                                        // Case 1: Already saturated at cursor
                                                        // score before this run (Phase A only).
                                                        Some((s_old, r_old))
                                                            if !strict_prefix
                                                                && s_old == cursor_score =>
                                                        {
                                                            let r_tie = r_old.min(shared_kth_val());
                                                            let stop_r = r_tie
                                                                .checked_add(1)
                                                                .and_then(|next| {
                                                                    run.lower_bound(
                                                                        &address_projection,
                                                                        next,
                                                                    )
                                                                })
                                                                .unwrap_or(win_end)
                                                                .min(win_end);
                                                            let floor = unboosted_floor(
                                                                cursor_score,
                                                                boost,
                                                            );
                                                            run_subwindow(
                                                                win_start,
                                                                stop_r,
                                                                false,
                                                                Some((
                                                                    floor,
                                                                    CompetitiveFloorMode::Inclusive,
                                                                )),
                                                                merged,
                                                            )?;
                                                        }
                                                        // Case 2: Heap full below cursor score.
                                                        Some((s_old, r_old)) => {
                                                            let tie_cutoff = r_old
                                                                .checked_add(1)
                                                                .and_then(|next| {
                                                                    run.lower_bound(
                                                                        &address_projection,
                                                                        next,
                                                                    )
                                                                })
                                                                .unwrap_or(win_end)
                                                                .min(win_end);
                                                            let old_floor =
                                                                unboosted_floor(s_old, boost);
                                                            if win_start < tie_cutoff {
                                                                run_subwindow(
                                                                    win_start,
                                                                    tie_cutoff,
                                                                    strict_prefix,
                                                                    Some((
                                                                        old_floor,
                                                                        CompetitiveFloorMode::Inclusive,
                                                                    )),
                                                                    merged,
                                                                )?;
                                                            }
                                                            if tie_cutoff < win_end {
                                                                let Some(&(_, new_raw, r_new)) =
                                                                    merged.rows.last()
                                                                else {
                                                                    return Ok(());
                                                                };
                                                                let s_new =
                                                                    canonical_score(new_raw);
                                                                if s_new == s_old {
                                                                    // Subcase 2a: score unchanged,
                                                                    // so R_new <= R_old; every doc
                                                                    // in [tie_cutoff, win_end) has
                                                                    // addr > R_old >= R_new.
                                                                    run_subwindow(
                                                                        tie_cutoff,
                                                                        win_end,
                                                                        strict_prefix,
                                                                        Some((
                                                                            old_floor,
                                                                            CompetitiveFloorMode::Exclusive,
                                                                        )),
                                                                        merged,
                                                                    )?;
                                                                } else if !strict_prefix
                                                                    && s_new == cursor_score
                                                                {
                                                                    // Subcase 2b: saturated during
                                                                    // Sub-window 1; keep scanning
                                                                    // through updated R_tie.
                                                                    let r_tie =
                                                                        r_new.min(shared_kth_val());
                                                                    let stop_sat = r_tie
                                                                        .checked_add(1)
                                                                        .and_then(|next| {
                                                                            run.lower_bound(
                                                                                &address_projection,
                                                                                next,
                                                                            )
                                                                        })
                                                                        .unwrap_or(win_end)
                                                                        .min(win_end);
                                                                    let floor = unboosted_floor(
                                                                        cursor_score,
                                                                        boost,
                                                                    );
                                                                    run_subwindow(
                                                                        tie_cutoff,
                                                                        stop_sat,
                                                                        false,
                                                                        Some((
                                                                            floor,
                                                                            CompetitiveFloorMode::Inclusive,
                                                                        )),
                                                                        merged,
                                                                    )?;
                                                                } else {
                                                                    // Subcase 2c: S_old < S_new <
                                                                    // cursor_score; scan tail with
                                                                    // Inclusive floor at S_new so
                                                                    // ties in (R_old, R_new] are
                                                                    // preserved while local WAND
                                                                    // stays monotonic Exclusive.
                                                                    let new_floor = unboosted_floor(
                                                                        s_new, boost,
                                                                    );
                                                                    run_subwindow(
                                                                        tie_cutoff,
                                                                        win_end,
                                                                        strict_prefix,
                                                                        Some((
                                                                            new_floor,
                                                                            CompetitiveFloorMode::Inclusive,
                                                                        )),
                                                                        merged,
                                                                    )?;
                                                                }
                                                            }
                                                        }
                                                        // Case 3: Heap not yet full.
                                                        None => {
                                                            run_subwindow(
                                                                win_start,
                                                                win_end,
                                                                strict_prefix,
                                                                None,
                                                                merged,
                                                            )?;
                                                        }
                                                    }
                                                    Ok(())
                                                };

                                            // Phase A: docs with `_rowaddr > cursor.row_addr`
                                            // across all monotonic runs. Inline capacity equals
                                            // `MAX_MONOTONIC_ADDRESS_RUNS` so it never spills to
                                            // an unaccounted heap buffer.
                                            let next_after_cursor = cursor.row_addr.checked_add(1);
                                            debug_assert!(
                                                runs.runs().len()
                                                    <= crate::scalar::inverted::documents::MAX_MONOTONIC_ADDRESS_RUNS
                                            );
                                            let mut split_by_run: SmallVec<
                                                [Option<u64>;
                                                    crate::scalar::inverted::documents::MAX_MONOTONIC_ADDRESS_RUNS],
                                            > = SmallVec::new();
                                            for run in runs.runs() {
                                                let split = next_after_cursor.and_then(|next| {
                                                    run.lower_bound(&address_projection, next)
                                                });
                                                split_by_run.push(split);
                                                if let Some(split_doc_id) = split {
                                                    scan_run_window(
                                                        run,
                                                        split_doc_id,
                                                        u64::from(run.end_doc_id),
                                                        false,
                                                        &mut merged_topk,
                                                    )?;
                                                    publish_saturation(&merged_topk);
                                                }
                                            }

                                            // Phase B: docs with `_rowaddr <= cursor.row_addr`,
                                            // skipped wholesale once cursor score tier is saturated.
                                            let phase_a_saturated = merged_topk.rows.len()
                                                == phase_limit
                                                && merged_topk.rows.last().is_some_and(
                                                    |&(_, raw, _)| {
                                                        canonical_score(raw) == cursor_score
                                                    },
                                                );
                                            if !phase_a_saturated && shared_kth_val() == u64::MAX {
                                                for (run, &split) in
                                                    runs.runs().iter().zip(split_by_run.iter())
                                                {
                                                    if shared_kth_val() < u64::MAX {
                                                        break;
                                                    }
                                                    let phase_b_end = split
                                                        .unwrap_or(u64::from(run.end_doc_id));
                                                    scan_run_window(
                                                        run,
                                                        u64::from(run.start_doc_id),
                                                        phase_b_end,
                                                        true,
                                                        &mut merged_topk,
                                                    )?;
                                                }
                                            }

                                            drop(seeds);
                                            drop(seed_memory);
                                            drop(idf_by_position);
                                            drop(idf_memory);
                                            let (merged_rows, merged_mem) =
                                                merged_topk.into_parts();
                                            let mut scored = FtsSearchResults::with_capacity(
                                                merged_rows.len(),
                                                memory.as_deref(),
                                            )?;
                                            for (doc_id, raw_score, _) in merged_rows {
                                                scored.rows.push((doc_id, raw_score));
                                            }
                                            drop(merged_mem);
                                            scored
                                        }
                                    } else {
                                        let strict_prefix = after.is_some_and(|cursor| {
                                            hull.is_some_and(|(_, max_addr)| {
                                                max_addr <= cursor.row_addr
                                            })
                                        });
                                        let (candidates, _) = part
                                            .bm25_search_modern_with_search_after_pruned(
                                                lengths.as_ref(),
                                                &visibility,
                                                params.as_ref(),
                                                operator,
                                                postings,
                                                wand_scorer,
                                                shared_norm_addends.clone(),
                                                metrics.as_ref(),
                                                threshold,
                                                Some(SearchAfterConfig {
                                                    after,
                                                    resolve_row_addr: &resolver,
                                                    boost,
                                                }),
                                                monotonic_local_rank_key,
                                                CursorPruningOptions {
                                                    min_doc_id: 0,
                                                    max_doc_id_exclusive: None,
                                                    cursor_tie_kth_row_addr:
                                                        cursor_tie_kth_row_addr.clone(),
                                                    strict_prefix_of_cursor: strict_prefix,
                                                    partition_min_row_addr: hull
                                                        .map(|(min, _)| min),
                                                    initial_floor: None,
                                                    postings_memory,
                                                },
                                                &coordinates,
                                                memory.as_deref(),
                                                candidate_memory.as_ref(),
                                            )?;
                                        rescore_partition_candidates_with_memory(
                                            PartitionCandidates {
                                                idf_by_position,
                                                grouped_expansions,
                                                candidates,
                                            },
                                            impact_scorer.as_ref(),
                                            memory.as_deref(),
                                            candidate_memory,
                                            idf_memory,
                                        )?
                                    }
                                } else {
                                    let unbounded = params.as_ref().clone().with_limit(None);
                                    let (candidates, _) = part
                                        .bm25_search_modern_with_search_after_pruned(
                                            lengths.as_ref(),
                                            &visibility,
                                            &unbounded,
                                            operator,
                                            postings,
                                            wand_scorer,
                                            shared_norm_addends.clone(),
                                            metrics.as_ref(),
                                            threshold,
                                            None,
                                            false,
                                            CursorPruningOptions {
                                                postings_memory,
                                                ..Default::default()
                                            },
                                            &[],
                                            memory.as_deref(),
                                            candidate_memory.as_ref(),
                                        )?;
                                    rescore_partition_candidates_with_memory(
                                        PartitionCandidates {
                                            idf_by_position,
                                            grouped_expansions,
                                            candidates,
                                        },
                                        impact_scorer.as_ref(),
                                        memory.as_deref(),
                                        candidate_memory,
                                        idf_memory,
                                    )?
                                };
                                let mut addresses = FtsSearchResults::unaccounted(Vec::new());
                                let mut stable_rows = FtsSearchResults::unaccounted(Vec::new());
                                if stable_order {
                                    stable_rows = FtsSearchResults::with_capacity(
                                        scored.len(),
                                        memory.as_deref(),
                                    )?;
                                } else {
                                    addresses = FtsSearchResults::with_capacity(
                                        scored.len(),
                                        memory.as_deref(),
                                    )?;
                                }
                                let (mut stable_rows, stable_memory) = stable_rows.into_parts();
                                reserve_bytes(
                                    stable_memory.reservation(),
                                    scored
                                        .len()
                                        .saturating_mul(coordinates.len())
                                        .saturating_mul(size_of::<u32>()),
                                )?;
                                let (scored, _scored_memory) = scored.into_parts();
                                for (doc_id, raw_score) in scored {
                                    let Some(tie_key) = resolver(u64::from(doc_id.get()))? else {
                                        continue;
                                    };
                                    let boosted = if boost == 1.0 {
                                        raw_score
                                    } else {
                                        raw_score * boost
                                    };
                                    let score = normalize_fts_score(boosted);
                                    if score.is_nan() {
                                        continue;
                                    }
                                    if let Some(cursor) = after
                                        && !cursor.accepts(score, tie_key)
                                    {
                                        continue;
                                    }
                                    if !stable_order {
                                        addresses.rows.push((tie_key, score));
                                        continue;
                                    }
                                    let output_id =
                                        address_projection.address(doc_id).ok_or_else(|| {
                                            Error::internal(
                                                "FTS ranked document lacks a stored identifier",
                                            )
                                        })?;
                                    let doc_index = coordinates
                                        .iter()
                                        .map(|column| column.value(doc_id.get() as usize))
                                        .collect();
                                    stable_rows.push(ExactCandidate {
                                        rank: RankedScoredDoc(ScoredDoc::with_doc_index(
                                            tie_key, doc_index, score,
                                        )),
                                        output_id,
                                        coordinate_charge: None,
                                    });
                                }
                                if !stable_rows.is_empty() {
                                    results.rows.push(ExactPartitionCandidates::StableRows(
                                        FtsSearchResults::from_parts(stable_rows, stable_memory),
                                    ));
                                } else if !addresses.is_empty() {
                                    results
                                        .rows
                                        .push(ExactPartitionCandidates::Addresses(addresses));
                                }
                            }
                            Result::Ok(results)
                        },
                    )
                    .await?;
                        Result::Ok(results)
                    }
                })
                .buffer_unordered(buffered_chunks);

            while let Some((results, permit)) = parts.try_next().await? {
                let (results, _batch_memory) = results.into_parts();
                for scored in results {
                    match scored {
                        ExactPartitionCandidates::Addresses(scored) => {
                            let (scored, _scored_memory) = scored.into_parts();
                            for (row_addr, score) in scored {
                                push_scored_key(
                                    &mut ranked_addresses,
                                    limit,
                                    row_addr,
                                    score,
                                    address_memory.as_ref(),
                                )?;
                            }
                        }
                        ExactPartitionCandidates::StableRows(scored) => {
                            let (scored, scored_memory) = scored.into_parts();
                            for candidate in scored {
                                if query_defer_eligible {
                                    deferred_state.push_score(candidate.rank.0.score.0)?;
                                }
                                ranked_rows
                                    .push_candidate(candidate, scored_memory.reservation())?;
                            }
                            if query_defer_eligible {
                                deferred_state.reconcile()?;
                            }
                        }
                        ExactPartitionCandidates::DeferredCandidates(outcome) => {
                            deferred_state.ingest_candidates(outcome)?;
                        }
                        ExactPartitionCandidates::DeferredOverflow(outcome) => {
                            deferred_state.ingest_overflow(outcome)?;
                        }
                    }
                }
                if total_searched_partitions == 1 && !deferred_state.is_empty() {
                    carried_single_part_permit = permit;
                }
            }
        }
        // Phase 2: Global-floor-pruned confirmed overflow replay + bounded
        // parallel address resolution for surviving deferred candidates.
        if !deferred_state.is_empty() {
            let (final_kth_boosted, candidates, overflows, deferred_state_memory) =
                deferred_state.into_phase2();
            let io_stats = metrics.io_stats().map(|stats| stats.recorder());

            // Phase 2A: Confirmed Overflow replays (overflow_tier_boosted >= final_kth_boosted).
            let overflows_vec_bytes = overflows
                .capacity()
                .saturating_mul(size_of::<DeferredOverflowOutcome>());
            for overflow in overflows {
                let DeferredOverflowOutcome {
                    partition_ordinal,
                    part,
                    overflow_tier_boosted,
                    above_tier_docs,
                    single_part_replay,
                    ..
                } = overflow;
                drop(above_tier_docs);
                let permit = match carried_single_part_permit.take() {
                    Some(permit) => Some(permit),
                    None => match memory.as_deref() {
                        Some(mem) => Some(mem.admit_partition().await),
                        None => None,
                    },
                };
                let documents = part.docs.modern().ok_or_else(|| {
                    Error::internal("modern index contains legacy partition documents")
                })?;
                let (address_projection, addr_reservation) = documents
                    .address_projection_for_search(memory_pool.as_ref(), io_stats.clone())
                    .await?;
                let shared_raw = f32::from_bits(impact_shared_threshold.load(Ordering::Acquire));
                let kth_for_replay = final_kth_boosted.unwrap_or(overflow_tier_boosted);
                let mut replay_floor_raw = unboosted_floor(kth_for_replay, boost);
                if shared_raw.is_finite() {
                    replay_floor_raw = replay_floor_raw.max(shared_raw);
                }
                enum ReplayPostings {
                    Seeds(SinglePartReplayState),
                    Fetched {
                        fetched: FetchedPostings,
                        lengths: Arc<DocLengths>,
                        lengths_memory: Vec<Arc<MemoryReservation>>,
                        coordinates: Vec<arrow_array::UInt32Array>,
                        coordinates_memory: Option<MemoryReservation>,
                    },
                }
                let replay_inputs = if let Some(replay_state) = single_part_replay {
                    ReplayPostings::Seeds(replay_state)
                } else {
                    #[cfg(test)]
                    deferred_test_stats::record_posting_refetch();
                    let partition_term_ids =
                        term_ids.map(|term_ids| term_ids.partition(partition_ordinal));
                    let Some((fetched, (coordinates, coordinates_memory), lengths, lengths_memory)) =
                        load_partition_scoring_inputs(
                            part.as_ref(),
                            documents,
                            tokens.as_ref(),
                            params.as_ref(),
                            operator,
                            metrics.as_ref(),
                            partition_term_ids,
                            memory.as_deref(),
                            true,
                        )
                        .await?
                    else {
                        drop(addr_reservation);
                        drop(address_projection);
                        drop(permit);
                        continue;
                    };
                    ReplayPostings::Fetched {
                        fetched,
                        lengths,
                        lengths_memory,
                        coordinates,
                        coordinates_memory,
                    }
                };
                #[cfg(test)]
                deferred_test_stats::record_replay(partition_ordinal);
                let replay_tokens = tokens.clone();
                let replay_params = params.clone();
                let replay_metrics = metrics.clone();
                let replay_impact_scorer = impact_scorer.clone();
                let replay_shared_threshold = impact_shared_threshold.clone();
                let replay_shared_norm_addends = shared_norm_addends.clone();
                let replay_memory = memory.clone();
                let replay_prepared = prepared.clone();
                let (replayed_rows, permit) = spawn_cpu(move || {
                    let _prepared = &replay_prepared;
                    if let Some(mem) = replay_memory.as_deref() {
                        mem.run_cpu_step_hook();
                    }
                    let (
                        postings,
                        postings_memory,
                        grouped_expansions,
                        lengths,
                        _lengths_memory,
                        coordinates,
                        _coordinates_memory,
                    ) = match replay_inputs {
                        ReplayPostings::Seeds(SinglePartReplayState {
                            seeds,
                            seed_memory,
                            lengths,
                            lengths_memory,
                            coordinates,
                            coordinates_memory,
                        }) => {
                            let (mut postings, postings_memory) =
                                reserve_posting_iterators(seeds.len(), replay_memory.as_deref())?;
                            for seed in seeds {
                                postings.push(seed.into_iterator(replay_memory.as_deref())?);
                            }
                            drop(seed_memory);
                            (
                                postings,
                                postings_memory,
                                Vec::new(),
                                lengths,
                                lengths_memory,
                                coordinates,
                                coordinates_memory,
                            )
                        }
                        ReplayPostings::Fetched {
                            fetched,
                            lengths,
                            lengths_memory,
                            coordinates,
                            coordinates_memory,
                        } => {
                            let LoadedPostings {
                                postings,
                                postings_memory,
                                grouped_expansions,
                                ..
                            } = fetched.into_loaded(
                                replay_tokens.as_ref(),
                                replay_impact_scorer.as_ref(),
                                replay_memory.as_deref(),
                            )?;
                            (
                                postings,
                                postings_memory,
                                grouped_expansions,
                                lengths,
                                lengths_memory,
                                coordinates,
                                coordinates_memory,
                            )
                        }
                    };
                    if postings.is_empty() {
                        drop(postings_memory);
                        drop(addr_reservation);
                        drop(address_projection);
                        return Result::Ok((FtsSearchResults::unaccounted(Vec::new()), permit));
                    }
                    let idf_memory = replay_memory.as_deref().map(FtsSearchMemory::reservation);
                    let idf_by_position = idf_by_position(
                        &postings,
                        replay_impact_scorer.as_ref(),
                        idf_memory.as_ref(),
                    )?;
                    let candidate_memory =
                        replay_memory.as_deref().map(FtsSearchMemory::reservation);
                    let resolver = |doc_id: u64| -> Result<Option<u64>> {
                        let Ok(doc_id) = u32::try_from(doc_id) else {
                            return Ok(None);
                        };
                        Ok(address_projection.address(DocId::new(doc_id)))
                    };
                    let ordered_projection = (replay_params.wand_factor == 1.0
                        && coordinates.is_empty()
                        && address_projection.cached_row_address_order()
                            == CachedRowAddressOrder::Ordered)
                        .then(|| address_projection.try_ordered_row_addresses().ok())
                        .flatten();
                    let (candidates, _) = part.bm25_search_modern_with_search_after_pruned(
                        lengths.as_ref(),
                        &DocVisibility::All,
                        replay_params.as_ref(),
                        operator,
                        postings,
                        Some(replay_impact_scorer.clone()),
                        replay_shared_norm_addends,
                        replay_metrics.as_ref(),
                        replay_shared_threshold,
                        Some(SearchAfterConfig {
                            after: None,
                            resolve_row_addr: &resolver,
                            boost,
                        }),
                        ordered_projection.is_some(),
                        CursorPruningOptions {
                            min_doc_id: 0,
                            max_doc_id_exclusive: None,
                            cursor_tie_kth_row_addr: None,
                            strict_prefix_of_cursor: false,
                            partition_min_row_addr: None,
                            initial_floor: Some((
                                replay_floor_raw,
                                CompetitiveFloorMode::Inclusive,
                            )),
                            postings_memory,
                        },
                        &coordinates,
                        replay_memory.as_deref(),
                        candidate_memory.as_ref(),
                    )?;
                    let scored = rescore_partition_candidates_with_memory(
                        PartitionCandidates {
                            idf_by_position,
                            grouped_expansions,
                            candidates,
                        },
                        replay_impact_scorer.as_ref(),
                        replay_memory.as_deref(),
                        candidate_memory,
                        idf_memory,
                    )?;
                    let stable_rows =
                        FtsSearchResults::with_capacity(scored.len(), replay_memory.as_deref())?;
                    let (mut stable_rows, stable_memory) = stable_rows.into_parts();
                    let (scored, _scored_memory) = scored.into_parts();
                    let mut coord_bytes = 0usize;
                    for (doc_id, raw_score) in scored {
                        let Some(output_id) = address_projection.address(doc_id) else {
                            continue;
                        };
                        let boosted = if boost == 1.0 {
                            raw_score
                        } else {
                            raw_score * boost
                        };
                        let score = normalize_fts_score(boosted);
                        if score.is_nan() {
                            continue;
                        }
                        let mut doc_index = Vec::with_capacity(coordinates.len());
                        doc_index.extend(
                            coordinates
                                .iter()
                                .map(|column| column.value(doc_id.get() as usize)),
                        );
                        coord_bytes = coord_bytes
                            .saturating_add(doc_index.capacity().saturating_mul(size_of::<u32>()));
                        stable_rows.push(ExactCandidate {
                            rank: RankedScoredDoc(ScoredDoc::with_doc_index(
                                output_id, doc_index, score,
                            )),
                            output_id,
                            coordinate_charge: None,
                        });
                    }
                    reserve_bytes(stable_memory.reservation(), coord_bytes)?;
                    drop(addr_reservation);
                    drop(address_projection);
                    Result::Ok((
                        FtsSearchResults::from_parts(stable_rows, stable_memory),
                        permit,
                    ))
                })
                .await?;
                let (replayed_rows, replayed_memory) = replayed_rows.into_parts();
                for candidate in replayed_rows {
                    ranked_rows.push_candidate(candidate, replayed_memory.reservation())?;
                }
                drop(replayed_memory);
                drop(permit);
            }

            if let Some(mem) = deferred_state_memory.as_ref() {
                mem.shrink(overflows_vec_bytes.min(mem.size()));
            }

            // Phase 2B: Bounded parallel address resolution for surviving Candidates
            // (mirroring `resolve_deferred_modern_candidates`).
            if !candidates.is_empty() {
                let _phase2_permit = match carried_single_part_permit.take() {
                    Some(permit) => Some(permit),
                    None => match memory.as_deref() {
                        Some(mem) => Some(mem.admit_partition().await),
                        None => None,
                    },
                };
                let phase2_reads_memory = memory.as_deref().map(FtsSearchMemory::reservation);
                let mut address_reads = Vec::new();
                let mut largest_read_bytes = 0usize;
                for outcome in candidates {
                    let documents = outcome.part.docs.modern().cloned().ok_or_else(|| {
                        Error::internal("modern index contains legacy partition documents")
                    })?;
                    let doc_ids = FtsSearchResults::collect(
                        outcome.docs.iter().map(|doc| doc.doc_id),
                        memory.as_deref(),
                    )?;
                    largest_read_bytes =
                        largest_read_bytes.max(documents.estimated_address_read_bytes(&doc_ids));
                    let io_stats = io_stats.clone();
                    let memory_pool = memory_pool.clone();
                    let memory = memory.clone();
                    let docs = outcome.docs;
                    reserve_vec(&mut address_reads, 1, phase2_reads_memory.as_ref())?;
                    address_reads.push(async move {
                        #[cfg(test)]
                        let _in_flight_guard =
                            deferred_test_stats::InFlightPhase2AddressReadGuard::enter();
                        let resolved = documents
                            .resolve_stored_ids_addresses_with_pool(
                                &doc_ids,
                                memory_pool.as_ref(),
                                io_stats,
                            )
                            .await?;
                        drop(doc_ids);
                        let read_memory = memory.as_deref().map(FtsSearchMemory::reservation);
                        reserve_bytes(
                            read_memory.as_ref(),
                            resolved.capacity().saturating_mul(size_of::<u64>()),
                        )?;
                        Result::Ok((docs, resolved, read_memory))
                    });
                }
                drop(deferred_state_memory);
                let concurrency = address_read_concurrency(io_parallelism, largest_read_bytes);
                let mut address_reads = stream::iter(address_reads).buffer_unordered(concurrency);
                while let Some((docs, resolved, read_memory)) = address_reads.try_next().await? {
                    let (docs, docs_memory) = docs.into_parts();
                    for (doc, row_addr) in docs.into_iter().zip(resolved) {
                        let candidate = ExactCandidate {
                            rank: RankedScoredDoc(ScoredDoc::with_doc_index(
                                row_addr,
                                doc.doc_index,
                                doc.score,
                            )),
                            output_id: row_addr,
                            coordinate_charge: None,
                        };
                        ranked_rows.push_candidate(candidate, docs_memory.reservation())?;
                    }
                    drop(docs_memory);
                    drop(read_memory);
                }
                drop(address_reads);
                drop(phase2_reads_memory);
            } else {
                drop(deferred_state_memory);
            }
        }
        drop(carried_single_part_permit);
        if stable_order {
            ranked_rows.into_results(output)
        } else {
            FtsSearchResults::collect(
                ranked_addresses.into_sorted_vec().into_iter().map(
                    |Reverse(RankedScoredDoc(doc))| {
                        let row_addr = doc.row_id;
                        output(doc, row_addr)
                    },
                ),
                memory.as_deref(),
            )
        }
    }

    // This is the boundary between query preparation and final document search;
    // each argument is an independent prepared input consumed by both legacy and
    // modern implementations.
    #[allow(clippy::too_many_arguments)]
    async fn bm25_search_final_documents(
        &self,
        tokens: Arc<Tokens>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        scorer: &MemBM25Scorer,
        prepared_scorer: Option<&Arc<MemBM25Scorer>>,
        initial_score_floor: Option<f32>,
        shared_threshold: Option<Arc<AtomicU32>>,
        term_ids: Option<SegmentTermIds<'_>>,
        locations: Option<&mut FtsSearchResults<(u64, u32)>>,
        memory: Option<Arc<FtsSearchMemory>>,
        prepared_owner: Option<Arc<crate::scalar::inverted::PreparedBm25Query>>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        // The wand only consults `scorer.doc_weight`, which is metadata-free.
        // Candidate rescoring also consults `query_weight`. The impact scorer
        // is the final scorer or a clone of it, so either may rescore; pairing
        // final tokens with its precomputed per-term IDFs avoids the v2 bulk
        // metadata pull and keeps scoring aligned with the rewrite.
        let impact_scorer = select_impact_scorer(
            scorer,
            prepared_scorer,
            || self.is_legacy(),
            || *LANCE_FTS_REUSE_PREPARED_SCORER_ENABLED,
        );

        let limit = params.limit.unwrap_or(usize::MAX);
        if limit == 0 {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        let mask = self.restrict_mask(prefilter.mask());
        if self.is_legacy() {
            self.bm25_search_legacy(
                tokens,
                params,
                operator,
                mask,
                metrics,
                scorer,
                impact_scorer,
                limit,
                None,
                None,
                |doc, _| doc,
            )
            .await
        } else {
            self.bm25_search_modern(ModernSearchRequest {
                tokens,
                params,
                operator,
                mask,
                metrics,
                impact_scorer,
                limit,
                initial_score_floor,
                shared_threshold,
                term_ids,
                locations,
                memory,
                prepared_owner,
            })
            .await
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn bm25_search_legacy<T: Send>(
        &self,
        tokens: Arc<Tokens>,
        params: Arc<FtsSearchParams>,
        operator: Operator,
        mask: Arc<RowAddrMask>,
        metrics: Arc<dyn MetricsCollector>,
        scorer: &MemBM25Scorer,
        impact_scorer: Arc<MemBM25Scorer>,
        limit: usize,
        stable_rank: Option<(FtsStableRowIdResolver, f32)>,
        memory: Option<&FtsSearchMemory>,
        mut output: impl FnMut(ScoredDoc, u64) -> T + Send,
    ) -> Result<FtsSearchResults<T>> {
        let impact_shared_threshold = Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()));
        let io_parallelism = self.live_store()?.io_parallelism();
        let parts = self
            .partitions
            .chunks(fts_search_chunk())
            .map(|chunk| {
                let chunk = chunk.to_vec();
                let tokens = tokens.clone();
                let params = params.clone();
                let mask = mask.clone();
                let metrics = metrics.clone();
                let impact_scorer = impact_scorer.clone();
                let impact_shared_threshold = impact_shared_threshold.clone();
                let stable_rank = stable_rank.clone();
                async move {
                    let require_exact = stable_rank.is_some();
                    let loads = chunk.into_iter().map(|part| {
                        let tokens = tokens.clone();
                        let params = params.clone();
                        let metrics = metrics.clone();
                        let impact_scorer = impact_scorer.clone();
                        let impact_shared_threshold = impact_shared_threshold.clone();
                        let stable_rank = stable_rank.clone();
                        let mask = mask.clone();
                        async move {
                            let LoadedPostings {
                                postings,
                                grouped_expansions,
                                impact_safe,
                                exact_scoring_required,
                                ..
                            } = part
                                .load_posting_lists(
                                    tokens.as_ref(),
                                    params.as_ref(),
                                    operator,
                                    impact_scorer.as_ref(),
                                    metrics.as_ref(),
                                )
                                .await?;
                            if postings.is_empty() {
                                return Result::Ok(None);
                            }
                            let docs = part.docs.legacy().cloned().ok_or_else(|| {
                                Error::internal("legacy index contains modern partition documents")
                            })?;
                            let use_global_scorer =
                                impact_safe || exact_scoring_required || require_exact;
                            let threshold = if use_global_scorer {
                                impact_shared_threshold
                            } else {
                                Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()))
                            };
                            let wand_scorer = use_global_scorer.then(|| impact_scorer.clone());
                            let rank = if let Some((resolver, boost)) = stable_rank {
                                let mut fragments = RoaringBitmap::new();
                                if resolver.needs_fragment_scope() {
                                    AddressKeyedDocuments::from_docset(docs.clone())
                                        .extend_candidate_fragments(mask.as_ref(), &mut fragments);
                                }
                                Some((resolver.prepare(fragments).await?, boost))
                            } else {
                                None
                            };
                            Result::Ok(Some((
                                part,
                                docs,
                                postings,
                                wand_scorer,
                                threshold,
                                grouped_expansions,
                                rank,
                            )))
                        }
                    });
                    let loaded = stream::iter(loads)
                        .buffer_unordered(io_parallelism)
                        .try_collect::<Vec<_>>()
                        .await?
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>();
                    if loaded.is_empty() {
                        return Result::Ok(Vec::new());
                    }

                    let results = spawn_cpu(move || {
                        let mut results = Vec::with_capacity(loaded.len());
                        for (
                            part,
                            docs,
                            postings,
                            wand_scorer,
                            threshold,
                            grouped_expansions,
                            rank,
                        ) in loaded
                        {
                            let config = rank.as_ref().map(|(lookup, boost)| SearchAfterConfig {
                                after: None,
                                resolve_row_addr: lookup.as_ref(),
                                boost: *boost,
                            });
                            let idf_by_position =
                                idf_by_position(&postings, impact_scorer.as_ref(), None)?;
                            let candidates = part.bm25_search_legacy(
                                docs.as_ref(),
                                params.as_ref(),
                                operator,
                                mask.as_ref(),
                                postings,
                                wand_scorer,
                                metrics.as_ref(),
                                threshold,
                                config,
                            )?;
                            results.push((
                                PartitionCandidates {
                                    idf_by_position,
                                    grouped_expansions,
                                    candidates,
                                },
                                rank,
                            ));
                        }
                        Result::Ok(results)
                    })
                    .await?;
                    Result::Ok(results)
                }
            })
            .collect::<Vec<_>>();

        let mut ranked = BinaryHeap::new();
        let mut stable_candidates = FtsRankedDocumentHeap::new(limit, memory);
        let mut parts =
            stream::iter(parts).buffer_unordered(get_num_compute_intensive_cpus().min(32));
        while let Some(results) = parts.try_next().await? {
            for (partition, rank) in results {
                for (row_id, score) in rescore_partition_candidates(partition, scorer) {
                    if let Some((lookup, boost)) = &rank {
                        let normalized = normalize_fts_score(score * boost);
                        if !normalized.is_nan()
                            && let Some(rank_id) = lookup(row_id)?
                        {
                            let candidate = ExactCandidate {
                                rank: RankedScoredDoc(ScoredDoc::new(rank_id, normalized)),
                                output_id: row_id,
                                coordinate_charge: None,
                            };
                            stable_candidates.push_candidate(candidate, None)?;
                        }
                    } else {
                        push_scored_key(&mut ranked, limit, row_id, score, None)?;
                    }
                }
            }
        }
        if stable_rank.is_some() {
            return stable_candidates.into_results(output);
        }
        FtsSearchResults::collect(
            ranked
                .into_sorted_vec()
                .into_iter()
                .map(|Reverse(RankedScoredDoc(doc))| {
                    let stored = doc.row_id;
                    output(doc, stored)
                }),
            memory,
        )
    }

    pub(super) async fn bm25_search_modern(
        &self,
        mut request: ModernSearchRequest<'_>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        // One exact term has no relative-position constraint. Keep the layout
        // check so an index without positions retains its phrase validation.
        if request.params.phrase_slop == Some(0)
            && request.tokens.len() == 1
            && self
                .partitions
                .iter()
                .all(|partition| partition.inverted_list.has_positions())
        {
            request.params = Arc::new(request.params.as_ref().clone().with_phrase_slop(None));
        }
        // Select a concrete completion path before candidate search.  The
        // fully resident future never builds deferred address-read state, while
        // a cold query keeps DocIds until its final bounded I/O phase.
        if self.has_resident_document_projections() {
            self.bm25_search_modern_resident(request).await
        } else {
            self.bm25_search_modern_deferred(request).await
        }
    }

    pub(in crate::scalar::inverted) fn has_resident_document_projections(&self) -> bool {
        if self.document_projections_resident.load(Ordering::Acquire) {
            return true;
        }
        let resident = self.document_projections_resident_now();
        if resident {
            self.document_projections_resident
                .store(true, Ordering::Release);
        }
        resident
    }

    pub(super) fn document_projections_resident_now(&self) -> bool {
        self.partitions.iter().all(|partition| {
            partition
                .docs
                .modern()
                .is_some_and(|documents| documents.projection_resident())
        })
    }

    async fn bm25_search_modern_resident(
        &self,
        request: ModernSearchRequest<'_>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        let memory = request.memory.clone();
        let io_stats = request.metrics.io_stats().map(|s| s.recorder());
        let ranked = self.bm25_search_modern_candidates(request).await?;
        if let Some(result) = self.resolve_resident_modern_candidates(&ranked, memory.as_deref())? {
            return Ok(result);
        }
        self.document_projections_resident
            .store(false, Ordering::Release);
        self.resolve_deferred_modern_candidates(ranked, memory.as_deref(), io_stats)
            .await
    }

    async fn bm25_search_modern_deferred(
        &self,
        request: ModernSearchRequest<'_>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        let io_stats = request.metrics.io_stats().map(|s| s.recorder());
        // Old partitioned files without persisted stats populate their
        // fallback stats before deferred candidate orchestration.  A resident
        // search can skip this full-index synchronization: standard prewarm
        // has already initialized it, while any independently resident
        // partition loads its lengths before constructing a local scorer.
        if self.corpus_stats.get().is_none() {
            self.aggregate_corpus_stats_with_io_stats(io_stats.clone())
                .await?;
        }
        // Document lengths are fetched concurrently with postings inside
        // `bm25_search_modern_candidates` after visibility checks, avoiding an
        // extra sequential RTT and skipping length reads on filtered-out
        // partitions.
        let memory = request.memory.clone();
        let ranked = self.bm25_search_modern_candidates(request).await?;
        self.resolve_deferred_modern_candidates(ranked, memory.as_deref(), io_stats)
            .await
    }

    async fn bm25_search_modern_candidates(
        &self,
        request: ModernSearchRequest<'_>,
    ) -> Result<FtsSearchResults<Reverse<ScoredPartitionDoc>>> {
        let ModernSearchRequest {
            tokens,
            params,
            operator,
            mask,
            metrics,
            impact_scorer,
            limit,
            initial_score_floor,
            shared_threshold,
            term_ids,
            locations,
            memory,
            prepared_owner,
        } = request;
        if self.partitions.len() > u32::MAX as usize {
            return Err(Error::index(format!(
                "FTS partition count {} exceeds candidate identity capacity",
                self.partitions.len()
            )));
        }
        let store = self.live_store()?;
        let strict = index_payload_budget(store.as_ref()).is_some();
        let impact_shared_threshold = match shared_threshold {
            Some(shared) => {
                if let Some(floor) = initial_score_floor {
                    crate::scalar::inverted::wand::atomic_store_max_f32(&shared, floor);
                }
                shared
            }
            None => Arc::new(AtomicU32::new(
                initial_score_floor.unwrap_or(f32::NEG_INFINITY).to_bits(),
            )),
        };
        let shared_norm_addends = SharedNormAddends::default();
        let is_phrase_query = params.phrase_slop.is_some();
        // With dictionary lookups already resolved, drop partitions that
        // cannot satisfy the leaf before building any per-partition state.
        let searched_partitions = self
            .partitions
            .iter()
            .enumerate()
            .filter(|(partition_ordinal, part)| {
                term_ids.map_or_else(
                    || part.may_match_tokens(tokens.as_ref(), operator, is_phrase_query),
                    |term_ids| {
                        token_ids_may_match(
                            tokens.as_ref(),
                            term_ids.partition(*partition_ordinal),
                            operator,
                            is_phrase_query,
                        )
                    },
                )
            })
            .map(|(ordinal, part)| (ordinal, Arc::clone(part)))
            .collect::<Vec<_>>();
        if searched_partitions.is_empty() {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }
        let search_guard = super::scheduling::MODERN_SEARCHES.enter();
        let workers = get_num_compute_intensive_cpus().min(32);
        let io_parallelism = self.live_store()?.io_parallelism();
        let (chunk_size, buffered_chunks) = search_guard.scheduling(
            searched_partitions.len(),
            workers,
            io_parallelism,
            memory.as_deref(),
        );
        let mut parts = stream::iter(searched_partitions)
            .chunks(chunk_size)
            .map(|chunk| {
                let tokens = tokens.clone();
                let params = params.clone();
                let mask = mask.clone();
                let metrics = metrics.clone();
                let impact_scorer = impact_scorer.clone();
                let impact_shared_threshold = impact_shared_threshold.clone();
                let shared_norm_addends = shared_norm_addends.clone();
                let memory = memory.clone();
                let prepared_owner = prepared_owner.clone();
                async move {
                    let load_tokens = tokens.clone();
                    let load_params = params.clone();
                    let load_mask = mask.clone();
                    let load_metrics = metrics.clone();
                    let load_memory = memory.clone();
                    let loads = chunk.into_iter().map(move |(partition_ordinal, part)| {
                        let tokens = load_tokens.clone();
                        let params = load_params.clone();
                        let mask = load_mask.clone();
                        let metrics = load_metrics.clone();
                        let memory = load_memory.clone();
                        let partition_term_ids =
                            term_ids.map(|term_ids| term_ids.partition(partition_ordinal));
                        async move {
                            let documents = part.docs.modern().ok_or_else(|| {
                                Error::internal("modern index contains legacy partition documents")
                            })?;
                            if mask.max_len() == Some(0) {
                                return Result::Ok(None);
                            }
                            let materialize_selected = !strict
                                && operator == Operator::Or
                                && mask.max_len().is_some_and(|selected| {
                                    u128::from(selected).saturating_mul(100)
                                        <= u128::from(*FLAT_SEARCH_PERCENT_THRESHOLD)
                                            .saturating_mul(documents.len() as u128)
                                });
                            let visibility = match documents
                                .immediate_visibility(mask.clone(), materialize_selected)
                            {
                                Some(visibility) => visibility,
                                None => {
                                    documents
                                        .visibility_with_io_stats(
                                            mask.clone(),
                                            materialize_selected,
                                            metrics.io_stats().map(|stats| stats.recorder()),
                                        )
                                        .await?
                                }
                            };
                            if !visibility.may_match().await? {
                                return Result::Ok(None);
                            }
                            let (postings, lengths) = tokio::try_join!(
                                part.fetch_posting_lists(
                                    tokens.as_ref(),
                                    params.as_ref(),
                                    operator,
                                    metrics.as_ref(),
                                    PostingLoadOptions::cache_aware_exact(),
                                    partition_term_ids,
                                    memory.as_deref(),
                                ),
                                async {
                                    match documents.cached_lengths() {
                                        Some(lengths) => Ok(lengths),
                                        None => {
                                            documents
                                                .lengths_with_io_stats(
                                                    metrics
                                                        .io_stats()
                                                        .map(|stats| stats.recorder()),
                                                )
                                                .await
                                        }
                                    }
                                }
                            )?;
                            let Some(postings) = postings else {
                                return Result::Ok(None);
                            };
                            let lengths_memory = lengths.pin_for_search(memory.as_deref())?;
                            Result::Ok(Some((
                                partition_ordinal,
                                part,
                                lengths,
                                visibility,
                                postings,
                                lengths_memory,
                            )))
                        }
                    });
                    let loads = stream::iter(loads)
                        .buffer_unordered(io_parallelism)
                        .try_filter_map(|loaded| async move { Ok(loaded) });

                    // A single partition can still require a full phrase scan.
                    // Build iterators and score on the CPU pool, where their
                    // decode buffers are allocated and freed on the same thread.
                    let results = super::scheduling::score_ready_partitions(
                        memory.clone(),
                        loads,
                        chunk_size,
                        |(_, _, _, _, postings, _)| postings.approx_retained_bytes(),
                        move |loaded| {
                            let _prepared = &prepared_owner;
                            let mut results =
                                FtsSearchResults::with_capacity(loaded.len(), memory.as_deref())?;
                            for (
                                partition_ordinal,
                                part,
                                lengths,
                                visibility,
                                postings,
                                _lengths_memory,
                            ) in loaded
                            {
                                let LoadedPostings {
                                    postings,
                                    postings_memory,
                                    grouped_expansions,
                                    impact_safe,
                                    exact_scoring_required,
                                    ..
                                } = postings.into_loaded(
                                    tokens.as_ref(),
                                    impact_scorer.as_ref(),
                                    memory.as_deref(),
                                )?;
                                if postings.is_empty() {
                                    drop(postings_memory);
                                    continue;
                                }
                                let use_global_scorer = impact_safe || exact_scoring_required;
                                let threshold = if use_global_scorer {
                                    impact_shared_threshold.clone()
                                } else {
                                    Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()))
                                };
                                let wand_scorer = use_global_scorer.then(|| impact_scorer.clone());
                                let idf_memory =
                                    memory.as_deref().map(FtsSearchMemory::reservation);
                                let idf_by_position = idf_by_position(
                                    &postings,
                                    impact_scorer.as_ref(),
                                    idf_memory.as_ref(),
                                )?;
                                let candidate_memory =
                                    memory.as_deref().map(FtsSearchMemory::reservation);
                                let (candidates, _) = part
                                    .bm25_search_modern_with_search_after_pruned(
                                        lengths.as_ref(),
                                        &visibility,
                                        params.as_ref(),
                                        operator,
                                        postings,
                                        wand_scorer,
                                        shared_norm_addends.clone(),
                                        metrics.as_ref(),
                                        threshold,
                                        None,
                                        false,
                                        CursorPruningOptions {
                                            postings_memory,
                                            ..Default::default()
                                        },
                                        &[],
                                        memory.as_deref(),
                                        candidate_memory.as_ref(),
                                    )?;
                                // Rescore here too, so each candidate's frequency
                                // list is freed by the thread that allocated it.
                                let scored = rescore_partition_candidates_with_memory(
                                    PartitionCandidates {
                                        idf_by_position,
                                        grouped_expansions,
                                        candidates,
                                    },
                                    impact_scorer.as_ref(),
                                    memory.as_deref(),
                                    candidate_memory,
                                    idf_memory,
                                )?;
                                if !scored.is_empty() {
                                    results.rows.push((partition_ordinal, scored));
                                }
                            }
                            Result::Ok(results)
                        },
                    )
                    .await?;
                    Result::Ok(results)
                }
            })
            .buffer_unordered(buffered_chunks);

        let mut ranked = BinaryHeap::new();
        let ranked_memory = memory.as_deref().map(FtsSearchMemory::reservation);
        while let Some((results, _permit)) = parts.try_next().await? {
            let (results, _batch_memory) = results.into_parts();
            for (partition_ordinal, scored) in results {
                let (scored, _scored_memory) = scored.into_parts();
                for (doc_id, score) in scored {
                    push_scored_partition_doc(
                        &mut ranked,
                        limit,
                        PartitionDocId::try_new(partition_ordinal, doc_id)?,
                        score,
                        ranked_memory.as_ref(),
                    )?;
                }
            }
        }
        let ranked = ranked.into_sorted_vec();
        if let Some(locations) = locations {
            *locations = FtsSearchResults::collect(
                ranked.iter().map(|Reverse(hit)| {
                    let id = hit.document;
                    (
                        self.partitions[id.partition_ordinal()].id(),
                        id.doc_id.get(),
                    )
                }),
                memory.as_deref(),
            )?;
        }
        Ok(FtsSearchResults::from_reserved(ranked, ranked_memory))
    }

    fn resolve_resident_modern_candidates(
        &self,
        ranked: &[Reverse<ScoredPartitionDoc>],
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Option<FtsSearchResults<ScoredDoc>>> {
        if self.partitions.iter().any(|partition| {
            partition
                .docs
                .modern()
                .is_some_and(|documents| documents.coordinate_rank() > 0)
        }) {
            return Ok(None);
        }
        let mut resolved_documents = FtsSearchResults::collect(
            ranked
                .iter()
                .map(|Reverse(candidate)| ScoredDoc::new(0, candidate.score.0)),
            memory,
        )?;
        let by_partition = group_candidate_reads(ranked, memory)?;
        for (partition_ordinal, entries) in by_partition {
            let documents = self
                .partitions
                .get(partition_ordinal)
                .and_then(|partition| partition.docs.modern())
                .ok_or_else(|| {
                    Error::internal(format!(
                        "resident FTS candidates reference missing modern partition ordinal {partition_ordinal}"
                    ))
                })?;
            let doc_ids =
                FtsSearchResults::collect(entries.iter().map(|(_, doc_id)| *doc_id), memory)?;
            let Some(resolved) = documents.cached_row_addresses(&doc_ids)? else {
                return Ok(None);
            };
            let read_memory = memory.map(FtsSearchMemory::reservation);
            reserve_bytes(read_memory.as_ref(), resolved.capacity() * size_of::<u64>())?;
            let (entries, _entry_memory) = entries.into_parts();
            for ((rank, _), address) in entries.into_iter().zip(resolved) {
                resolved_documents.rows[rank].row_id = address;
            }
        }
        Ok(Some(resolved_documents))
    }

    async fn resolve_deferred_modern_candidates(
        &self,
        ranked: FtsSearchResults<Reverse<ScoredPartitionDoc>>,
        memory: Option<&FtsSearchMemory>,
        io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<FtsSearchResults<ScoredDoc>> {
        let resolved_documents = FtsSearchResults::collect(
            ranked
                .iter()
                .map(|Reverse(candidate)| ScoredDoc::new(0, candidate.score.0)),
            memory,
        )?;
        let by_partition = group_candidate_reads(&ranked, memory)?;
        drop(ranked);
        let (mut resolved_documents, result_memory) = resolved_documents.into_parts();
        let coordinate_memory = result_memory.reservation();
        let mut address_reads = Vec::with_capacity(by_partition.len());
        let mut largest_read_bytes = 0;
        for (partition_ordinal, entries) in by_partition {
            let documents = self
                .partitions
                .get(partition_ordinal)
                .and_then(|partition| partition.docs.modern())
                .cloned()
                .ok_or_else(|| {
                    Error::internal(format!(
                        "deferred FTS candidates reference missing modern partition ordinal {partition_ordinal}"
                    ))
                })?;
            let doc_ids =
                FtsSearchResults::collect(entries.iter().map(|(_, doc_id)| *doc_id), memory)?;
            largest_read_bytes =
                largest_read_bytes.max(documents.estimated_address_read_bytes(&doc_ids));
            let io_stats = io_stats.clone();
            address_reads.push(async move {
                let resolved = documents
                    .resolve_document_keys(&doc_ids, memory.map(FtsSearchMemory::pool), io_stats)
                    .await?;
                let read_memory = memory.map(FtsSearchMemory::reservation);
                reserve_bytes(
                    read_memory.as_ref(),
                    resolved.capacity() * size_of::<(u64, Vec<u32>)>(),
                )?;
                let coordinate_bytes = resolved
                    .iter()
                    .map(|(_, doc_index)| doc_index.capacity() * size_of::<u32>())
                    .sum();
                reserve_bytes(coordinate_memory, coordinate_bytes)?;
                Result::Ok((entries, resolved, read_memory))
            });
        }
        let concurrency =
            address_read_concurrency(self.live_store()?.io_parallelism(), largest_read_bytes);
        {
            let mut address_reads = stream::iter(address_reads).buffer_unordered(concurrency);
            while let Some((entries, resolved, _read_memory)) = address_reads.try_next().await? {
                let (entries, _entry_memory) = entries.into_parts();
                for ((rank, _), (row_id, doc_index)) in entries.into_iter().zip(resolved) {
                    resolved_documents[rank].row_id = row_id;
                    resolved_documents[rank].doc_index = doc_index;
                }
            }
        }
        Ok(FtsSearchResults::from_parts(
            resolved_documents,
            result_memory,
        ))
    }
}

fn group_candidate_reads(
    ranked: &[Reverse<ScoredPartitionDoc>],
    memory: Option<&FtsSearchMemory>,
) -> Result<BTreeMap<usize, FtsSearchResults<(usize, DocId)>>> {
    let mut groups = BTreeMap::new();
    for (rank, Reverse(candidate)) in ranked.iter().enumerate() {
        let entries = groups
            .entry(candidate.document.partition_ordinal())
            .or_insert_with(|| FtsSearchResults::new(memory));
        entries.push((rank, candidate.document.doc_id))?;
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_segment_merge_moves_coordinate_reservations() -> Result<()> {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let mut merged = FtsRankedDocumentHeap::new(1, Some(&memory));
        for (address, coordinate) in [(1, 4), (2, 3)] {
            let reservation = memory.reservation();
            let mut coordinates = Vec::with_capacity(256);
            coordinates.push(coordinate);
            reserve_bytes(
                Some(&reservation),
                coordinates.capacity() * size_of::<u32>(),
            )?;
            let mut segment = FtsRankedDocumentHeap::new(1, Some(&memory));
            segment.push_candidate(
                ExactCandidate {
                    rank: RankedScoredDoc(ScoredDoc::with_doc_index(0, coordinates, 1.0)),
                    output_id: address,
                    coordinate_charge: None,
                },
                Some(&reservation),
            )?;
            merged.merge_segment(segment.into_results(|doc, stored| (doc, stored))?)?;
        }
        let selected = merged.into_documents()?;
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].row_id, 2);
        assert_eq!(selected[0].doc_index, [3]);
        drop(selected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    fn scorer() -> Arc<MemBM25Scorer> {
        Arc::new(MemBM25Scorer::new(10, 2, HashMap::new()))
    }

    #[test]
    fn test_reuse_prepared_scorer_kill_switch_parser() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("false")] {
            assert!(
                reuse_prepared_scorer_enabled_from_value(value),
                "unexpected disable: {value:?}"
            );
        }
        for value in [Some("0"), Some("off"), Some("OFF"), Some(" off ")] {
            assert!(
                !reuse_prepared_scorer_enabled_from_value(value),
                "unexpected enable: {value:?}"
            );
        }
    }

    #[test]
    fn test_select_impact_scorer_reuses_enabled_prepared_arc() {
        let prepared = scorer();
        let impact = select_impact_scorer(prepared.as_ref(), Some(&prepared), || false, || true);

        assert!(Arc::ptr_eq(&impact, &prepared));
        assert_eq!(Arc::strong_count(&prepared), 2);
    }

    #[test]
    fn test_select_impact_scorer_clones_when_disabled() {
        let prepared = scorer();
        let unrelated = scorer();
        let impact = select_impact_scorer(unrelated.as_ref(), Some(&prepared), || false, || false);

        assert!(!Arc::ptr_eq(&impact, &unrelated));
        assert_eq!(Arc::strong_count(&prepared), 1);
        assert_eq!(Arc::strong_count(&unrelated), 1);
        assert_eq!(Arc::strong_count(&impact), 1);
    }

    #[test]
    fn test_select_impact_scorer_clones_legacy_without_reading_switch() {
        let prepared = scorer();
        let unrelated = scorer();
        let impact = select_impact_scorer(
            unrelated.as_ref(),
            Some(&prepared),
            || true,
            || panic!("legacy search must not read the reuse switch"),
        );

        assert!(!Arc::ptr_eq(&impact, &unrelated));
        assert_eq!(Arc::strong_count(&prepared), 1);
        assert_eq!(Arc::strong_count(&unrelated), 1);
        assert_eq!(Arc::strong_count(&impact), 1);
    }

    #[test]
    fn test_select_impact_scorer_clones_nonprepared_without_reading_switch() {
        let scorer = scorer();
        let impact = select_impact_scorer(
            scorer.as_ref(),
            None,
            || panic!("nonprepared search must not inspect the index format"),
            || panic!("nonprepared search must not read the reuse switch"),
        );

        assert!(!Arc::ptr_eq(&impact, &scorer));
        assert_eq!(Arc::strong_count(&scorer), 1);
        assert_eq!(Arc::strong_count(&impact), 1);
    }

    type TestDoc<'a> = (u64, u32, &'a [(&'a str, u32)]);

    async fn build_single_partition_index(
        block_size: usize,
        docs: &[TestDoc<'_>],
        cache: &Arc<LanceCache>,
    ) -> (
        lance_core::utils::tempfile::TempObjDir,
        Arc<crate::scalar::lance_format::LanceIndexStore>,
        Arc<InvertedIndex>,
    ) {
        use crate::scalar::inverted::builder::{InnerBuilder, PositionRecorder};
        use crate::scalar::inverted::index::{InvertedIndexParams, TokenSetFormat};
        use crate::scalar::lance_format::LanceIndexStore;
        use lance_core::utils::tempfile::TempObjDir;
        use lance_io::storage::Storage;

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::with_format_version(
            Storage::local().into(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        let params = InvertedIndexParams::default()
            .block_size(block_size)
            .unwrap();
        let format = params.resolved_format_version();
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            0,
            false,
            TokenSetFormat::Fst,
            format,
            block_size,
        );
        for &(row_id, doc_len, terms) in docs {
            let doc_id = builder.docs.append(row_id, doc_len);
            for &(term, freq) in terms {
                let token_id = builder.tokens.get_or_add(term) as usize;
                while builder.posting_lists.len() <= token_id {
                    builder
                        .posting_lists
                        .push(PostingListBuilder::new_with_block_size(false, block_size));
                }
                builder.posting_lists[token_id].add(doc_id, PositionRecorder::Count(freq));
            }
        }
        builder.write(store.as_ref()).await.unwrap();
        let metadata = HashMap::from([
            ("partitions".to_owned(), "[0]".to_owned()),
            ("params".to_owned(), serde_json::to_string(&params).unwrap()),
            (
                TOKEN_SET_FORMAT_KEY.to_owned(),
                TokenSetFormat::Fst.to_string(),
            ),
            (
                POSTING_TAIL_CODEC_KEY.to_owned(),
                format.posting_tail_codec().as_str().to_owned(),
            ),
            (
                FTS_FORMAT_VERSION_KEY.to_owned(),
                format.index_version().to_string(),
            ),
            (
                POSTING_BLOCK_SIZE_KEY.to_owned(),
                params.posting_block_size().to_string(),
            ),
        ]);
        let mut writer = store
            .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
            .await
            .unwrap();
        writer.finish_with_metadata(metadata).await.unwrap();
        let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
            .await
            .unwrap();
        (tmpdir, store, index)
    }

    #[tokio::test]
    async fn test_cached_bm25_upper_bound_quantized_256_block_is_sound() {
        use crate::scalar::inverted::document_tokenizer::DocType;
        use crate::scalar::inverted::index::doc_set::{dequantize_doc_length, quantize_doc_length};
        use crate::scalar::inverted::prepare_bm25_query_with_operator;
        use crate::scalar::inverted::scorer::{BM25_DOC_WEIGHT_UPPER_BOUND, K1, Scorer, idf};
        use crate::scalar::inverted::wand::{
            outward_f32_upper_bound, score_sum_upper_bound_factor,
        };
        use lance_core::cache::QuickCacheBackend;

        // Every reachable 4-mantissa-bit norm bucket (1..=239 for u32) satisfies
        // L / dequantize(quantize(L)) < 9/8.
        for code in 1..=239u8 {
            let dq = dequantize_doc_length(code);
            let shift = (code >> 3) as i64 - 1;
            let hi = if shift < 0 {
                dq as u64
            } else {
                (dq as u64) + ((1u64 << shift) - 1)
            }
            .min(u32::MAX as u64) as u32;
            assert_eq!(quantize_doc_length(hi), code);
            assert!(
                (hi as f64) / (dq as f64) < 9.0 / 8.0,
                "code={code} dq={dq} hi={hi}"
            );
        }

        // L = 35 (0b100011) quantizes down to 32 while avgdl_loc == avgdl_glob == 35.0.
        let docs: Vec<TestDoc<'_>> = (0..12u64)
            .map(|row| (row, 35, if row == 0 { &[("alpha", 1)][..] } else { &[] }))
            .collect();
        assert_eq!(dequantize_doc_length(quantize_doc_length(35)), 32);

        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 * 1024),
        )));
        let (_tmpdir, _store, index) = build_single_partition_index(256, &docs, &cache).await;
        assert_eq!(
            index.partitions[0].inverted_list.block_size(),
            MAX_POSTING_BLOCK_SIZE
        );

        let params = Arc::new(FtsSearchParams::new().with_limit(Some(5)));
        let tokens = Tokens::new(vec!["alpha".to_owned()], DocType::Text);
        let prepared = Arc::new(
            prepare_bm25_query_with_operator(
                std::slice::from_ref(&index),
                tokens,
                &params,
                Operator::Or,
                None,
                None,
            )
            .await
            .unwrap(),
        );
        let ub = index
            .cached_bm25_upper_bound(&prepared, &params, Operator::Or, None)
            .await
            .expect("cached UB should be available after prepare_bm25_query");
        let hits = index
            .bm25_search_prepared_documents(
                prepared.clone(),
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        let actual = hits[0].score.0;
        assert!(ub >= actual, "quantized UB {ub} must be >= actual {actual}");

        // Confirm the naive ratio = 1.0 bound would have underestimated the quantized score.
        let part = &index.partitions[0];
        let token_id = part.tokens.get("alpha").unwrap();
        let (max_score_stored, df_loc) = part
            .inverted_list
            .cached_posting_metadata(token_id)
            .await
            .unwrap();
        let eps = f64::from(f32::EPSILON);
        let k1_plus_1 = f64::from(K1 + 1.0);
        let idf_loc_scale = f64::from(idf(df_loc as usize, docs.len())) * k1_plus_1;
        let s_loc =
            ((f64::from(max_score_stored) / idf_loc_scale) * (1.0 + 16.0 * eps)).clamp(0.0, 1.0);
        let naive_doc_weight =
            (k1_plus_1 * s_loc * (1.0 + 8.0 * eps)).min(f64::from(BM25_DOC_WEIGHT_UPPER_BOUND));
        let naive_ub = outward_f32_upper_bound(
            f64::from(prepared.scorer().query_weight("alpha"))
                * naive_doc_weight
                * (1.0 + 4.0 * eps)
                * score_sum_upper_bound_factor(1),
        );
        assert!(
            naive_ub < actual,
            "naive {naive_ub} should be < actual {actual}"
        );
    }

    #[tokio::test]
    async fn test_cached_bm25_upper_bound_edge_cases() {
        use crate::scalar::inverted::document_tokenizer::DocType;
        use crate::scalar::inverted::prepare_bm25_query_with_operator;
        use crate::scalar::inverted::scorer::Scorer;
        use crate::scalar::lance_format::LanceIndexStore;
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use lance_core::cache::QuickCacheBackend;
        use lance_io::storage::Storage;

        let docs: Vec<TestDoc<'_>> = (0..10u64)
            .map(|row| {
                let terms: &[(&str, u32)] = match row {
                    0 => &[("alpha", 2), ("common", 1)],
                    1 => &[("alpha", 1), ("common", 1)],
                    _ => &[("common", 1)],
                };
                (row, 10, terms)
            })
            .collect();
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(64 * 1024),
        )));
        let (_tmpdir, base_store, index) = build_single_partition_index(128, &docs, &cache).await;
        let default_params = Arc::new(FtsSearchParams::new().with_limit(Some(5)));
        let prep = |idx: Arc<InvertedIndex>, terms: &[&str], op: Operator| {
            let p = default_params.clone();
            let toks = Tokens::new(
                terms.iter().map(|s| (*s).to_owned()).collect(),
                DocType::Text,
            );
            async move {
                Arc::new(
                    prepare_bm25_query_with_operator(&[idx], toks, &p, op, None, None)
                        .await
                        .unwrap(),
                )
            }
        };

        let p_alpha = prep(index.clone(), &["alpha"], Operator::Or).await;
        let single_ub = index
            .cached_bm25_upper_bound(&p_alpha, &default_params, Operator::Or, None)
            .await
            .unwrap();
        assert!(single_ub > 0.0);

        // wand_factor != 1.0, expands_vocabulary(), and phrase queries on
        // positionless partitions return None.
        let wand_params = default_params.as_ref().clone().with_wand_factor(1.5);
        let fuzzy_params = default_params.as_ref().clone().with_fuzziness(Some(1));
        let mut phrase_params = default_params.as_ref().clone();
        phrase_params.phrase_slop = Some(0);
        assert!(
            index
                .cached_bm25_upper_bound(&p_alpha, &wand_params, Operator::Or, None)
                .await
                .is_none()
        );
        assert!(
            index
                .cached_bm25_upper_bound(&p_alpha, &fuzzy_params, Operator::Or, None)
                .await
                .is_none()
        );
        assert!(
            !index.partitions[0].inverted_list.has_positions(),
            "fixture must be positionless"
        );
        assert!(
            index
                .cached_bm25_upper_bound(&p_alpha, &phrase_params, Operator::And, None)
                .await
                .is_none()
        );

        // Repeated query tokens ("alpha alpha") contribute separately.
        let p_rep = prep(index.clone(), &["alpha", "alpha"], Operator::Or).await;
        let rep_ub = index
            .cached_bm25_upper_bound(&p_rep, &default_params, Operator::Or, None)
            .await
            .unwrap();
        let rep_hits = index
            .bm25_search_prepared_documents(
                p_rep,
                default_params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert!(rep_ub > single_ub && rep_ub >= rep_hits[0].score.0);

        // Negative-IDF term: UB clamps safely at 0.0 >= actual negative score.
        // Non-finite (-inf) query weight returns None rather than skipping.
        let _ = prep(index.clone(), &["common"], Operator::Or).await;
        let common_tokens = Arc::new(Tokens::new(vec!["common".to_owned()], DocType::Text));
        let neg_scorer = Arc::new(MemBM25Scorer::new(
            100,
            10,
            HashMap::from([("common".to_owned(), 20)]),
        ));
        let p_neg = Arc::new(crate::scalar::inverted::PreparedBm25Query::from_parts(
            common_tokens.clone(),
            neg_scorer,
            true,
        ));
        assert!(p_neg.scorer().query_weight("common") < 0.0);
        let common_ub = index
            .cached_bm25_upper_bound(&p_neg, &default_params, Operator::Or, None)
            .await
            .unwrap();
        let common_hits = index
            .bm25_search_prepared_documents(
                p_neg,
                default_params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert_eq!(common_ub, 0.0);
        assert!(common_ub >= common_hits[0].score.0);

        let inf_scorer = Arc::new(MemBM25Scorer::new(
            100,
            1,
            HashMap::from([("common".to_owned(), usize::MAX)]),
        ));
        let p_inf = Arc::new(crate::scalar::inverted::PreparedBm25Query::from_parts(
            common_tokens,
            inf_scorer,
            true,
        ));
        assert!(!p_inf.scorer().query_weight("common").is_finite());
        assert!(
            index
                .cached_bm25_upper_bound(&p_inf, &default_params, Operator::Or, None)
                .await
                .is_none()
        );

        // Zero-match OR and missing-position AND return Some(NEG_INFINITY).
        let p_miss = prep(index.clone(), &["missing"], Operator::Or).await;
        let p_and_miss = prep(index.clone(), &["alpha", "missing"], Operator::And).await;
        assert_eq!(
            index
                .cached_bm25_upper_bound(&p_miss, &default_params, Operator::Or, None)
                .await,
            Some(f32::NEG_INFINITY)
        );
        assert_eq!(
            index
                .cached_bm25_upper_bound(&p_and_miss, &default_params, Operator::And, None)
                .await,
            Some(f32::NEG_INFINITY)
        );

        // Admission mismatch returns None (never pre-I/O skips past admission validation).
        let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
        let mem_a = FtsSearchMemory::for_pool(&pool_a).unwrap();
        let pool_b: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
        let mem_b = FtsSearchMemory::for_pool(&pool_b).unwrap();
        let admitted = InvertedIndex::load(
            Arc::new(
                base_store
                    .as_ref()
                    .clone()
                    .with_payload_read_budget(mem_a.clone()),
            ),
            None,
            cache.as_ref(),
        )
        .await
        .unwrap();
        let p_adm = prep(admitted.clone(), &["alpha"], Operator::Or).await;
        // Ensure metadata is resident so only admission validation distinguishes None vs Some.
        admitted.partitions[0]
            .inverted_list
            .ensure_metadata_loaded()
            .await
            .unwrap();
        assert!(
            admitted
                .cached_bm25_upper_bound(&p_adm, &default_params, Operator::Or, None)
                .await
                .is_none()
        );
        assert!(
            admitted
                .cached_bm25_upper_bound(&p_adm, &default_params, Operator::Or, Some(&mem_b))
                .await
                .is_none()
        );
        assert!(
            admitted
                .cached_bm25_upper_bound(&p_adm, &default_params, Operator::Or, Some(&mem_a))
                .await
                .is_some()
        );

        // 9 matched terms in one partition exceed SmallVec inline capacity (8):
        // bounded-memory calls return None (zero unreserved heap spill), while
        // unbounded calls still return Some.
        let p_nine = prep(
            index.clone(),
            &[
                "alpha", "alpha", "alpha", "alpha", "alpha", "alpha", "alpha", "alpha", "common",
            ],
            Operator::Or,
        )
        .await;
        assert!(
            index
                .cached_bm25_upper_bound(&p_nine, &default_params, Operator::Or, None)
                .await
                .is_some()
        );
        let nine_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
        let nine_mem = FtsSearchMemory::for_pool(&nine_pool).unwrap();
        let nine_admitted = InvertedIndex::load(
            Arc::new(
                base_store
                    .as_ref()
                    .clone()
                    .with_payload_read_budget(nine_mem.clone()),
            ),
            None,
            cache.as_ref(),
        )
        .await
        .unwrap();
        let p_nine_adm = prep(
            nine_admitted.clone(),
            &[
                "alpha", "alpha", "alpha", "alpha", "alpha", "alpha", "alpha", "alpha", "common",
            ],
            Operator::Or,
        )
        .await;
        nine_admitted.partitions[0]
            .inverted_list
            .ensure_metadata_loaded()
            .await
            .unwrap();
        assert!(
            nine_admitted
                .cached_bm25_upper_bound(
                    &p_nine_adm,
                    &default_params,
                    Operator::Or,
                    Some(&nine_mem)
                )
                .await
                .is_none()
        );

        // Evicted PostingMetadataKey cache returns None without issuing I/O.
        cache.clear().await;
        assert!(
            index
                .cached_bm25_upper_bound(&p_alpha, &default_params, Operator::Or, None)
                .await
                .is_none()
        );

        // Legacy index always returns None.
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/0.27.0/legacy_fts_index/_indices/14e07e1c-324a-4bae-bc3a-753ed66d41fc",
        );
        let legacy_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            lance_io::storage::Path::from_filesystem_path(&fixture).unwrap(),
            Arc::new(LanceCache::no_cache()),
        ));
        let legacy_cache = LanceCache::with_capacity(4096);
        let legacy = InvertedIndex::load(legacy_store, None, &legacy_cache)
            .await
            .unwrap();
        assert!(legacy.is_legacy());
        let p_legacy = prep(legacy.clone(), &["frodo"], Operator::Or).await;
        assert!(
            legacy
                .cached_bm25_upper_bound(&p_legacy, &default_params, Operator::Or, None)
                .await
                .is_none()
        );
    }

    async fn build_v038_style_segment(
        docs: &[TestDoc<'_>],
        scale_max_score_by_k1_plus_1: bool,
        posting_schema_metadata: HashMap<String, String>,
        cache: &Arc<LanceCache>,
    ) -> (lance_core::utils::tempfile::TempObjDir, Arc<InvertedIndex>) {
        use crate::scalar::inverted::builder::{InnerBuilder, PositionRecorder};
        use crate::scalar::inverted::index::{InvertedIndexParams, TokenSetFormat};
        use crate::scalar::inverted::scorer::{bm25_length_norm, idf};
        use crate::scalar::lance_format::LanceIndexStore;
        use lance_core::utils::tempfile::TempObjDir;
        use lance_io::storage::Storage;

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::with_format_version(
            Storage::local().into(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        let params = InvertedIndexParams::default()
            .block_size(LEGACY_BLOCK_SIZE)
            .unwrap();
        let format = InvertedListFormatVersion::V1;
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            0,
            false,
            TokenSetFormat::Fst,
            format,
            LEGACY_BLOCK_SIZE,
        );
        for &(row_id, doc_len, terms) in docs {
            let doc_id = builder.docs.append(row_id, doc_len);
            for &(term, freq) in terms {
                let token_id = builder.tokens.get_or_add(term) as usize;
                while builder.posting_lists.len() <= token_id {
                    builder.posting_lists.push(
                        PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                            false,
                            PostingTailCodec::Fixed32,
                            LEGACY_BLOCK_SIZE,
                        ),
                    );
                }
                builder.posting_lists[token_id].add(doc_id, PositionRecorder::Count(freq));
            }
        }
        builder.write(store.as_ref()).await.unwrap();

        // Rewrite part_0_invert.lance with the target historical schema metadata
        // and `_max_score` formula (v0.38.0 stored `idf * freq / (freq + norm)`
        // without the `K1 + 1` factor and wrote no format/codec metadata keys).
        let posting_path = posting_file_path(0);
        let orig_reader = store.open_index_file(&posting_path).await.unwrap();
        let orig_batch = orig_reader
            .read_range(0..orig_reader.num_rows(), None)
            .await
            .unwrap();
        let num_docs = docs.len();
        let avgdl = docs.iter().map(|d| d.1 as u64).sum::<u64>() as f32 / num_docs as f32;
        let orig_max_scores = orig_batch[MAX_SCORE_COL]
            .as_primitive::<Float32Type>()
            .values();
        let lengths = orig_batch[LENGTH_COL].as_primitive::<UInt32Type>().values();
        let new_max_scores: Vec<f32> = if scale_max_score_by_k1_plus_1 {
            orig_max_scores.to_vec()
        } else {
            // Recompute exact v0.38.0 `_max_score` from doc frequencies without `K1 + 1`.
            let mut max_scores = Vec::with_capacity(orig_batch.num_rows());
            let mut token_rows: Vec<(String, usize)> = Vec::new();
            for &(_, _, terms) in docs {
                for &(term, _) in terms {
                    if !token_rows.iter().any(|(t, _)| t == term) {
                        token_rows.push((term.to_owned(), token_rows.len()));
                    }
                }
            }
            for (token_idx, (term, _)) in token_rows.iter().enumerate() {
                let df = lengths[token_idx] as usize;
                let mut best = f32::MIN;
                for &(_, doc_len, terms) in docs {
                    if let Some(&(_, freq)) = terms.iter().find(|&&(t, _)| t == term) {
                        let doc_norm = bm25_length_norm(doc_len as f32, avgdl);
                        let freq = freq as f32;
                        let s = freq / (freq + doc_norm);
                        if s > best {
                            best = s;
                        }
                    }
                }
                max_scores.push(best * idf(df, num_docs));
            }
            max_scores
        };
        // v0.38.0 `part_0_invert.lance` (without positions) had only
        // `_posting`, `_max_score`, and `_length` (no `_impacts` column).
        let keep_cols = [POSTING_COL, MAX_SCORE_COL, LENGTH_COL];
        let orig_schema = orig_batch.schema();
        let mut fields = Vec::with_capacity(keep_cols.len());
        let mut columns = Vec::with_capacity(keep_cols.len());
        for col_name in keep_cols {
            let idx = orig_schema.index_of(col_name).unwrap();
            fields.push(orig_schema.field(idx).clone());
            if col_name == MAX_SCORE_COL {
                columns.push(Arc::new(Float32Array::from(new_max_scores.clone())) as ArrayRef);
            } else {
                columns.push(orig_batch.column(idx).clone());
            }
        }
        let new_schema = Arc::new(arrow_schema::Schema::new_with_metadata(
            fields,
            posting_schema_metadata,
        ));
        let rewritten = RecordBatch::try_new(new_schema.clone(), columns).unwrap();
        let mut posting_writer = store
            .new_index_file(&posting_path, new_schema)
            .await
            .unwrap();
        posting_writer.write_record_batch(rewritten).await.unwrap();
        posting_writer.finish().await.unwrap();

        // v0.38.0 metadata.lance carried only `partitions`, `params`, and `token_set_format`.
        let metadata = HashMap::from([
            ("partitions".to_owned(), "[0]".to_owned()),
            ("params".to_owned(), serde_json::to_string(&params).unwrap()),
            (
                TOKEN_SET_FORMAT_KEY.to_owned(),
                TokenSetFormat::Fst.to_string(),
            ),
        ]);
        let mut writer = store
            .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
            .await
            .unwrap();
        writer.finish_with_metadata(metadata).await.unwrap();
        let index = InvertedIndex::load(store, None, cache.as_ref())
            .await
            .unwrap();
        (tmpdir, index)
    }

    #[tokio::test]
    async fn test_cached_bm25_upper_bound_v038_unscaled_max_score_is_sound() {
        use crate::scalar::inverted::document_tokenizer::DocType;
        use crate::scalar::inverted::prepare_bm25_query_with_operator;
        use lance_core::cache::QuickCacheBackend;

        // Exact @Xuanwo counterexample from lance#13905:
        // Segment A: ['alpha alpha', 'beta beta']
        // Segment B: ['alpha beta', 'gamma gamma']
        // Query: `alpha OR beta`, k = 1, wand_factor = 1.0, cached metadata, serial execution.
        let seg_a_docs: &[TestDoc<'_>] = &[(0, 2, &[("alpha", 2)]), (1, 2, &[("beta", 2)])];
        let seg_b_docs: &[TestDoc<'_>] = &[
            (2, 2, &[("alpha", 1), ("beta", 1)]),
            (3, 2, &[("gamma", 2)]),
        ];

        let new_cache = || {
            Arc::new(LanceCache::with_backend(Arc::new(
                QuickCacheBackend::with_capacity(64 * 1024),
            )))
        };
        let cache_a = new_cache();
        let cache_b = new_cache();
        let (_dir_a, seg_a) =
            build_v038_style_segment(seg_a_docs, false, HashMap::new(), &cache_a).await;
        let (_dir_b, seg_b) =
            build_v038_style_segment(seg_b_docs, false, HashMap::new(), &cache_b).await;
        assert!(!seg_a.is_legacy() && !seg_b.is_legacy());

        let params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
        let tokens = Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text);
        let prepared = Arc::new(
            prepare_bm25_query_with_operator(
                &[seg_a.clone(), seg_b.clone()],
                tokens.clone(),
                &params,
                Operator::Or,
                None,
                None,
            )
            .await
            .unwrap(),
        );

        let ub_a = seg_a
            .cached_bm25_upper_bound(&prepared, &params, Operator::Or, None)
            .await
            .expect("v0.38.0-style segment A should return a sound cached UB");
        let ub_b = seg_b
            .cached_bm25_upper_bound(&prepared, &params, Operator::Or, None)
            .await
            .expect("v0.38.0-style segment B should return a sound cached UB");

        let hits_a = seg_a
            .bm25_search_prepared_documents(
                prepared.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let hits_b = seg_b
            .bm25_search_prepared_documents(
                prepared.clone(),
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert_eq!(hits_a.len(), 1);
        assert_eq!(hits_b.len(), 1);
        let score_a = hits_a[0].score.0;
        let score_b = hits_b[0].score.0;
        assert_eq!(
            hits_b[0].row_id, 2,
            "row 2 ('alpha beta') must win in segment B"
        );
        assert!(
            score_b > score_a,
            "expected score_b ({score_b}) > score_a ({score_a})"
        );

        assert!(
            ub_a >= score_a,
            "segment A UB ({ub_a}) must be >= actual score ({score_a})"
        );
        assert!(
            ub_b >= score_b,
            "segment B UB ({ub_b}) must be >= actual score ({score_b})"
        );

        // Simulate serial execution starting with segment A raising the floor.
        let floor = score_a;
        assert!(
            ub_b >= floor,
            "segment B (UB={ub_b}) must not be pruned by segment A floor ({floor})"
        );

        // Also check v2.0/v3.0-style segment (no schema metadata keys, K1+1-scaled `_max_score`).
        let cache_v2 = new_cache();
        let (_dir_v2, seg_v2) =
            build_v038_style_segment(seg_b_docs, true, HashMap::new(), &cache_v2).await;
        let prepared_v2 = Arc::new(
            prepare_bm25_query_with_operator(
                std::slice::from_ref(&seg_v2),
                tokens.clone(),
                &params,
                Operator::Or,
                None,
                None,
            )
            .await
            .unwrap(),
        );
        let ub_v2 = seg_v2
            .cached_bm25_upper_bound(&prepared_v2, &params, Operator::Or, None)
            .await
            .unwrap();
        let hits_v2 = seg_v2
            .bm25_search_prepared_documents(
                prepared_v2,
                params.clone(),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert!(
            ub_v2 >= hits_v2[0].score.0,
            "v2/v3-style UB ({ub_v2}) must be >= actual score ({})",
            hits_v2[0].score.0
        );

        // And check v4.0-style segment (`posting_tail_codec` present, K1+1-scaled `_max_score`)
        // keeps the tighter K1+1-divided bound.
        let v4_meta = HashMap::from([(
            POSTING_TAIL_CODEC_KEY.to_owned(),
            POSTING_TAIL_CODEC_FIXED32_V1.to_owned(),
        )]);
        let cache_v4 = new_cache();
        let (_dir_v4, seg_v4) =
            build_v038_style_segment(seg_b_docs, true, v4_meta, &cache_v4).await;
        let prepared_v4 = Arc::new(
            prepare_bm25_query_with_operator(
                std::slice::from_ref(&seg_v4),
                tokens,
                &params,
                Operator::Or,
                None,
                None,
            )
            .await
            .unwrap(),
        );
        let ub_v4 = seg_v4
            .cached_bm25_upper_bound(&prepared_v4, &params, Operator::Or, None)
            .await
            .unwrap();
        let hits_v4 = seg_v4
            .bm25_search_prepared_documents(
                prepared_v4,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert!(
            ub_v4 >= hits_v4[0].score.0,
            "v4-style UB ({ub_v4}) must be >= actual score ({})",
            hits_v4[0].score.0
        );
        assert!(
            ub_v4 < ub_v2,
            "v4-style UB ({ub_v4}) should remain tighter than unproven v2/v3 UB ({ub_v2})"
        );
    }

    #[tokio::test]
    async fn test_cached_bm25_upper_bound_released_fixture_markers() {
        use crate::scalar::lance_format::LanceIndexStore;
        use lance_io::storage::Storage;

        let load_fixture = |rel_path: &str| {
            let rel_path = rel_path.to_owned();
            async move {
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
                let store = Arc::new(LanceIndexStore::new(
                    Storage::local().into(),
                    lance_io::storage::Path::from_filesystem_path(&path).unwrap(),
                    Arc::new(LanceCache::no_cache()),
                ));
                let cache = LanceCache::with_capacity(64 * 1024);
                let index = InvertedIndex::load(store, None, &cache)
                    .in_legacy_row_id_domain()
                    .await
                    .unwrap();
                (cache, index)
            }
        };

        // Released pre-v4.0.0 segment has no format/codec metadata markers or modern columns.
        let (_cache_v3, v3_index) = load_fixture(
            "../../test_data/v3.0.1/fts_v1/_indices/450d1cd4-9eb2-4a11-8eac-ab1b64b1ea31",
        )
        .await;
        assert!(!v3_index.is_legacy());
        assert!(
            !v3_index.partitions[0]
                .inverted_list
                .max_score_includes_k1_plus_1()
        );

        // Released v4.0.1 segment carries v4.0.0+ format/codec metadata markers.
        let (_cache_v4, v4_index) = load_fixture(
            "../../test_data/v4.0.1/fts_v2/_indices/1fb8e405-43d0-4707-be37-64eadc3d5e97",
        )
        .await;
        assert!(!v4_index.is_legacy());
        assert!(
            v4_index.partitions[0]
                .inverted_list
                .max_score_includes_k1_plus_1()
        );
    }

    #[tokio::test]
    async fn global_deferred_state_all_six_exact_ingestion_orders_invariant() {
        use crate::scalar::lance_format::LanceIndexStore;
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use lance_io::storage::Storage;

        // Reuse a tiny released fixture partition handle as the Arc<InvertedPartition>
        // payload; `GlobalDeferredState` keys solely on `(tie_count, partition_ordinal)`.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/v4.0.1/fts_v2/_indices/1fb8e405-43d0-4707-be37-64eadc3d5e97");
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            lance_io::storage::Path::from_filesystem_path(&path).unwrap(),
            Arc::new(LanceCache::no_cache()),
        ));
        let cache = LanceCache::with_capacity(64 * 1024);
        let index = InvertedIndex::load(store, None, &cache)
            .in_legacy_row_id_domain()
            .await
            .unwrap();
        let dummy_part = index.partitions[0].clone();

        const K: usize = 20;
        const COUNTS: [usize; 3] = [2100, 2100, 100];
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];

        let mut expected_threshold_bits = None;
        for ingestion_order in perms {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
            let memory = FtsSearchMemory::for_pool(&pool);
            let shared_threshold = AtomicU32::new(0.0f32.to_bits());
            let mut state =
                GlobalDeferredState::new(K, 1.0, 3, &shared_threshold, memory.as_deref());

            let mut observed_order = Vec::with_capacity(3);
            for &ord in &ingestion_order {
                observed_order.push(ord);
                let mut docs =
                    FtsSearchResults::with_capacity(COUNTS[ord], memory.as_deref()).unwrap();
                for i in 0..COUNTS[ord] {
                    docs.rows.push(DeferredDoc {
                        doc_id: DocId::new(i as u32),
                        score: 5.0,
                        doc_index: Vec::new(),
                    });
                }
                state
                    .ingest_candidates(DeferredCandidatesOutcome {
                        partition_ordinal: ord,
                        part: dummy_part.clone(),
                        docs,
                    })
                    .unwrap();
            }
            assert_eq!(observed_order, ingestion_order);

            let (final_kth, candidates, overflows, state_memory) = state.into_phase2();
            assert_eq!(final_kth, Some(5.0));
            let overflow_ords: Vec<usize> = overflows.iter().map(|o| o.partition_ordinal).collect();
            let mut cand_ords: Vec<usize> =
                candidates.iter().map(|c| c.partition_ordinal).collect();
            cand_ords.sort_unstable();
            assert_eq!(
                overflow_ords,
                vec![1],
                "exact ingestion order {ingestion_order:?} must evict ONLY ordinal 1"
            );
            assert_eq!(
                cand_ords,
                vec![0, 2],
                "exact ingestion order {ingestion_order:?} must keep ordinals [0, 2]"
            );
            let threshold = shared_threshold.load(Ordering::Acquire);
            if let Some(prev) = expected_threshold_bits {
                assert_eq!(threshold, prev);
            } else {
                expected_threshold_bits = Some(threshold);
            }
            drop((candidates, overflows, state_memory));
            assert_eq!(pool.reserved(), 0);
        }

        // Also verify mixed overflow + candidates + higher-tier promotion across all 6 orders:
        // ord 0 = overflow at score 3.0 (with 2 above-tier docs at 9.0),
        // ord 1 = 20 candidates at score 9.0 (raises global k-th to 9.0, promoting ord 0's overflow!),
        // ord 2 = 20 candidates at score 3.0 (pruned entirely once global k-th reaches 9.0).
        for ingestion_order in perms {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
            let memory = FtsSearchMemory::for_pool(&pool);
            let shared_threshold = AtomicU32::new(0.0f32.to_bits());
            let mut state =
                GlobalDeferredState::new(K, 1.0, 3, &shared_threshold, memory.as_deref());

            for &ord in &ingestion_order {
                match ord {
                    0 => {
                        let mut above =
                            FtsSearchResults::with_capacity(2, memory.as_deref()).unwrap();
                        for i in 0..2u32 {
                            above.rows.push(DeferredDoc {
                                doc_id: DocId::new(i),
                                score: 9.0,
                                doc_index: Vec::new(),
                            });
                        }
                        state
                            .ingest_overflow(DeferredOverflowOutcome {
                                partition_ordinal: 0,
                                part: dummy_part.clone(),
                                overflow_tier_boosted: 3.0,
                                overflow_tier_heap_count: K - 2,
                                above_tier_docs: above,
                                single_part_replay: None,
                            })
                            .unwrap();
                    }
                    1 => {
                        let mut docs =
                            FtsSearchResults::with_capacity(K, memory.as_deref()).unwrap();
                        for i in 0..K as u32 {
                            docs.rows.push(DeferredDoc {
                                doc_id: DocId::new(i),
                                score: 9.0,
                                doc_index: Vec::new(),
                            });
                        }
                        state
                            .ingest_candidates(DeferredCandidatesOutcome {
                                partition_ordinal: 1,
                                part: dummy_part.clone(),
                                docs,
                            })
                            .unwrap();
                    }
                    2 => {
                        let mut docs =
                            FtsSearchResults::with_capacity(K, memory.as_deref()).unwrap();
                        for i in 0..K as u32 {
                            docs.rows.push(DeferredDoc {
                                doc_id: DocId::new(i),
                                score: 3.0,
                                doc_index: Vec::new(),
                            });
                        }
                        state
                            .ingest_candidates(DeferredCandidatesOutcome {
                                partition_ordinal: 2,
                                part: dummy_part.clone(),
                                docs,
                            })
                            .unwrap();
                    }
                    _ => unreachable!(),
                }
            }

            let (final_kth, candidates, overflows, state_memory) = state.into_phase2();
            assert_eq!(final_kth, Some(9.0));
            assert!(
                overflows.is_empty(),
                "obsolete overflow at 3.0 must be promoted in order {ingestion_order:?}"
            );
            let mut cand_summary: Vec<(usize, usize)> = candidates
                .iter()
                .map(|c| (c.partition_ordinal, c.docs.len()))
                .collect();
            cand_summary.sort_unstable();
            assert_eq!(
                cand_summary,
                vec![(0, 2), (1, K)],
                "promoted candidates must be identical across order {ingestion_order:?}"
            );
            drop((candidates, overflows, state_memory));
            assert_eq!(pool.reserved(), 0);
        }
    }
}
