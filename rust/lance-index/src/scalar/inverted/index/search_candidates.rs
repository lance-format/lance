// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::search_memory::{
    FtsSearchMemory, FtsSearchResults, reserve_bytes, reserve_heap,
};
use datafusion_execution::memory_pool::MemoryReservation;
use std::sync::Weak;

#[derive(Debug)]
pub(in super::super) struct PartitionCandidates<C> {
    /// Final-scorer IDF of each query position; see [`idf_by_position`].
    pub(super) idf_by_position: Vec<f32>,
    pub(super) grouped_expansions: Vec<GroupedExpansionTerms>,
    pub(super) candidates: Vec<DocCandidate<C>>,
}

/// IDF of the term each posting matches, indexed by query position.
///
/// `scorer` must carry the query's final corpus statistics. Positions without
/// a posting keep 0.0; no candidate reports a frequency for them.
pub(super) fn idf_by_position(
    postings: &[PostingIterator],
    scorer: &MemBM25Scorer,
    memory: Option<&MemoryReservation>,
) -> Result<Vec<f32>> {
    let num_positions = postings
        .iter()
        .map(|posting| posting.term_index() as usize + 1)
        .max()
        .unwrap_or_default();
    let bytes = num_positions
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| Error::backpressure("FTS scoring positions exceed their size bound"))?;
    reserve_bytes(memory, bytes)?;
    let mut idf_by_position = vec![0.0_f32; num_positions];
    for posting in postings {
        idf_by_position[posting.term_index() as usize] = scorer.query_weight(posting.token());
    }
    Ok(idf_by_position)
}

pub(super) struct ModernSearchRequest<'a> {
    pub(super) tokens: Arc<Tokens>,
    pub(super) params: Arc<FtsSearchParams>,
    pub(super) operator: Operator,
    pub(super) mask: Arc<RowAddrMask>,
    pub(super) metrics: Arc<dyn MetricsCollector>,
    /// The query's final scorer, or a clone of it; it both drives WAND and
    /// rescores candidates.
    pub(super) impact_scorer: Arc<MemBM25Scorer>,
    pub(super) limit: usize,
    /// Exclusive raw-score floor used to seed standalone Match WAND.
    pub(super) initial_score_floor: Option<f32>,
    /// Optional live cross-segment threshold (`AtomicU32` of `f32` bits).
    pub(super) shared_threshold: Option<Arc<std::sync::atomic::AtomicU32>>,
    /// Dictionary lookups already done for `tokens` while preparing the
    /// query's statistics, when they were resolved against this segment.
    pub(super) term_ids: Option<SegmentTermIds<'a>>,
    pub(super) locations: Option<&'a mut FtsSearchResults<(u64, u32)>>,
    pub(super) memory: Option<Arc<FtsSearchMemory>>,
    pub(super) prepared_owner: Option<Arc<crate::scalar::inverted::PreparedBm25Query>>,
}

/// Per-partition token ids of a prepared query's unique terms, recorded while
/// summing document frequencies so search does not look every term up in
/// every partition dictionary a second time.
pub(in super::super) struct PreparedTermIds {
    /// Unique-term ordinal of each final query token.
    term_by_token: Box<[usize]>,
    term_count: usize,
    segments: Arc<[PreparedSegmentTermIds]>,
}

struct PreparedSegmentTermIds {
    // The weak reference pins the segment's allocation without keeping its
    // dictionaries alive, so no other segment can later occupy that address:
    // a pointer-equal segment at search time is the one these ids came from.
    segment: Weak<InvertedIndex>,
    // Partition-major: `ids[partition_ordinal * term_count + term]`.
    ids: Box<[Option<u32>]>,
}

impl PreparedTermIds {
    pub(in super::super) fn from_segments(
        indices: &[Arc<InvertedIndex>],
        term_by_token: Box<[usize]>,
        term_count: usize,
        segment_token_ids: Vec<Box<[Option<u32>]>>,
    ) -> Result<Self> {
        debug_assert!(term_by_token.iter().all(|&term| term < term_count));
        debug_assert_eq!(indices.len(), segment_token_ids.len());
        let mut segments = Vec::with_capacity(indices.len());
        for (segment, ids) in indices.iter().zip(segment_token_ids) {
            let expected = segment.partitions.len().saturating_mul(term_count);
            if ids.len() != expected {
                return Err(Error::internal(format!(
                    "resolved FTS token id count is {}, expected {expected} for {} partitions and {} terms",
                    ids.len(),
                    segment.partitions.len(),
                    term_count
                )));
            }
            segments.push(PreparedSegmentTermIds {
                segment: Arc::downgrade(segment),
                ids,
            });
        }
        Ok(Self {
            term_by_token,
            term_count,
            segments: segments.into(),
        })
    }

    pub(in super::super) fn with_term_by_token(&self, term_by_token: Box<[usize]>) -> Self {
        debug_assert!(term_by_token.iter().all(|&term| term < self.term_count));
        Self {
            term_by_token,
            term_count: self.term_count,
            segments: Arc::clone(&self.segments),
        }
    }

    /// Token ids resolved against exactly this segment object for a query
    /// with `token_count` final tokens, if any.
    pub(super) fn for_segment(
        &self,
        segment: &InvertedIndex,
        token_count: usize,
    ) -> Option<SegmentTermIds<'_>> {
        if token_count != self.term_by_token.len() {
            return None;
        }
        self.segments
            .iter()
            .find(|prepared| std::ptr::eq(prepared.segment.as_ptr(), segment))
            .map(|prepared| SegmentTermIds {
                term_by_token: &self.term_by_token,
                term_count: self.term_count,
                ids: &prepared.ids,
            })
    }
}

#[derive(Clone, Copy)]
pub(super) struct SegmentTermIds<'a> {
    term_by_token: &'a [usize],
    term_count: usize,
    ids: &'a [Option<u32>],
}

impl<'a> SegmentTermIds<'a> {
    pub(super) fn partition(&self, partition_ordinal: usize) -> PartitionTermIds<'a> {
        let start = partition_ordinal * self.term_count;
        PartitionTermIds {
            term_by_token: self.term_by_token,
            ids: &self.ids[start..start + self.term_count],
        }
    }
}

/// One partition's view of [`PreparedTermIds`], indexed by final token.
#[derive(Clone, Copy)]
pub(super) struct PartitionTermIds<'a> {
    term_by_token: &'a [usize],
    ids: &'a [Option<u32>],
}

impl PartitionTermIds<'_> {
    pub(super) fn token_id(&self, token_index: usize) -> Option<u32> {
        self.ids[self.term_by_token[token_index]]
    }
}

/// Typed identity for one modern candidate after partition-local scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionDocId {
    pub(super) partition_ordinal: u32,
    pub(super) doc_id: DocId,
}

impl PartitionDocId {
    pub(super) fn try_new(partition_ordinal: usize, doc_id: DocId) -> Result<Self> {
        Ok(Self {
            partition_ordinal: u32::try_from(partition_ordinal).map_err(|_| {
                Error::index(format!(
                    "FTS partition ordinal {partition_ordinal} exceeds candidate identity capacity"
                ))
            })?,
            doc_id,
        })
    }

    pub(super) fn partition_ordinal(self) -> usize {
        self.partition_ordinal as usize
    }
}

#[derive(Debug, Clone)]
pub(super) struct ScoredPartitionDoc {
    pub(super) document: PartitionDocId,
    pub(super) score: OrderedFloat,
}

impl ScoredPartitionDoc {
    fn new(document: PartitionDocId, score: f32) -> Self {
        Self {
            document,
            score: OrderedFloat(score),
        }
    }
}

/// Equality and order both run on the cut's whole key, so that a heap of these
/// evicts the candidate the consumer ranks last rather than an arbitrary member
/// of the worst score class.
impl PartialEq for ScoredPartitionDoc {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for ScoredPartitionDoc {}

impl PartialOrd for ScoredPartitionDoc {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Greater compares better: higher score first, then the lower partition
/// ordinal, then the lower doc id.
///
/// Comparing the score alone would leave a tie to heap and arrival order, and
/// partitions are searched concurrently, so arrival order is not stable run to
/// run. Keying on the whole identity makes a bounded merge a prefix of the
/// order the caller emits in, which is what `limit`/`offset` paging through a
/// tie needs.
///
/// The prefix only reaches the caller where nothing above re-cuts the result on
/// a different key. A single-column match over a fully indexed dataset is sorted
/// by nothing above the leaf and so keeps it; a cross-column `MultiMatch`, and a
/// match over a dataset with unindexed fragments, both re-cut and do not. The
/// FTS planner's `fts_score_sort_exprs` in the `lance` crate carries the full
/// account.
impl Ord for ScoredPartitionDoc {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .cmp(&other.score)
            .then_with(|| {
                other
                    .document
                    .partition_ordinal
                    .cmp(&self.document.partition_ordinal)
            })
            .then_with(|| other.document.doc_id.cmp(&self.document.doc_id))
    }
}

pub(super) const MAX_CONCURRENT_ADDRESS_READ_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn address_read_concurrency(io_parallelism: usize, largest_read_bytes: usize) -> usize {
    let io_parallelism = io_parallelism.max(1);
    if largest_read_bytes == 0 {
        return io_parallelism;
    }
    io_parallelism.min(
        MAX_CONCURRENT_ADDRESS_READ_BYTES
            .checked_div(largest_read_bytes)
            .unwrap_or(0)
            .max(1),
    )
}

/// A [`ScoredDoc`] under the order its consumer emits in: higher score first,
/// then the lower stored identifier. Greater compares better.
///
/// `ScoredDoc`'s own `Ord` compares the score alone, so a heap of them puts an
/// arbitrary member of the worst score class at the root -- and a cut that
/// peeks there compares the newcomer against a candidate that is not actually
/// the one to beat. With `limit = 2` and equal-scoring keys arriving `1`, `100`,
/// `2`, the root may be `1`, so `2` is rejected and `100` survives in its place.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct RankedScoredDoc(pub(super) ScoredDoc);

impl Ord for RankedScoredDoc {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .score
            .cmp(&other.0.score)
            .then_with(|| other.0.row_id.cmp(&self.0.row_id))
            .then_with(|| other.0.doc_index.cmp(&self.0.doc_index))
    }
}

impl PartialOrd for RankedScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Admit `(key, score)` into a bounded best-`limit` heap keyed on
/// [`RankedScoredDoc`]'s order.
pub(super) fn push_scored_key(
    candidates: &mut BinaryHeap<Reverse<RankedScoredDoc>>,
    limit: usize,
    key: u64,
    score: f32,
    memory: Option<&MemoryReservation>,
) -> Result<()> {
    let document = RankedScoredDoc(ScoredDoc::new(key, score));
    if candidates.len() < limit {
        reserve_heap(candidates, memory)?;
        candidates.push(Reverse(document));
    } else if candidates.peek().is_some_and(|worst| worst.0 < document) {
        candidates.pop();
        candidates.push(Reverse(document));
    }
    Ok(())
}

pub(super) fn push_scored_partition_doc(
    candidates: &mut BinaryHeap<Reverse<ScoredPartitionDoc>>,
    limit: usize,
    document: PartitionDocId,
    score: f32,
    memory: Option<&MemoryReservation>,
) -> Result<()> {
    let document = ScoredPartitionDoc::new(document, score);
    if candidates.len() < limit {
        reserve_heap(candidates, memory)?;
        candidates.push(Reverse(document));
    } else if candidates.peek().is_some_and(|worst| worst.0 < document) {
        candidates.pop();
        candidates.push(Reverse(document));
    }
    Ok(())
}

pub(super) fn rescore_partition_candidates<C>(
    partition: PartitionCandidates<C>,
    scorer: &MemBM25Scorer,
) -> Vec<(C, f32)> {
    rescore_partition_candidates_with_memory(partition, scorer, None, None, None)
        .expect("rescore without reservations cannot exhaust a memory pool")
        .rows
}

pub(super) fn rescore_partition_candidates_with_memory<C>(
    partition: PartitionCandidates<C>,
    scorer: &MemBM25Scorer,
    memory: Option<&FtsSearchMemory>,
    candidate_memory: Option<MemoryReservation>,
    _idf_memory: Option<MemoryReservation>,
) -> Result<FtsSearchResults<(C, f32)>> {
    let PartitionCandidates {
        idf_by_position,
        grouped_expansions,
        candidates,
    } = partition;
    rescore_candidates_slice_with_memory(
        &idf_by_position,
        &grouped_expansions,
        candidates,
        scorer,
        memory,
        candidate_memory.as_ref(),
    )
}

pub(super) fn rescore_candidates_slice_with_memory<C>(
    idf_by_position: &[f32],
    grouped_expansions: &[GroupedExpansionTerms],
    candidates: Vec<DocCandidate<C>>,
    scorer: &MemBM25Scorer,
    memory: Option<&FtsSearchMemory>,
    candidate_memory: Option<&MemoryReservation>,
) -> Result<FtsSearchResults<(C, f32)>> {
    let mut position_scores = smallvec::SmallVec::<[f32; 16]>::new();
    let scratch = memory.map(FtsSearchMemory::reservation);
    if idf_by_position.len() > position_scores.inline_size() {
        reserve_bytes(scratch.as_ref(), std::mem::size_of_val(idf_by_position))?;
    }
    position_scores.resize(idf_by_position.len(), 0.0);
    if grouped_expansions.is_empty() {
        let scored = candidates.into_iter().map(
            |DocCandidate {
                 document,
                 freqs,
                 doc_length,
                 ..
             }| {
                position_scores.fill(0.0);
                let frequency_bytes = freqs.capacity() * size_of::<(u32, u32)>();
                for (term_index, freq) in freqs {
                    debug_assert!((term_index as usize) < idf_by_position.len());
                    position_scores[term_index as usize] +=
                        idf_by_position[term_index as usize] * scorer.doc_weight(freq, doc_length);
                }
                if let Some(reservation) = candidate_memory {
                    reservation.shrink(frequency_bytes);
                }
                let score = position_scores
                    .iter()
                    .fold(0.0_f32, |sum, score| sum + *score);
                (document, score)
            },
        );
        return FtsSearchResults::collect(scored, memory);
    }

    // into_loaded numbers the alternatives of every group consecutively after
    // the query positions, so one table maps an alternative's term index to
    // its group's position and its own query weight.
    let first_member = grouped_expansions[0].first_term_index;
    let num_members = grouped_expansions
        .iter()
        .map(|group| group.query_weights.len())
        .sum();
    let mut members = FtsSearchResults::with_capacity(num_members, memory)?;
    for group in grouped_expansions {
        debug_assert_eq!(
            group.first_term_index as usize,
            first_member as usize + members.len(),
            "same-position alternatives must be numbered consecutively"
        );
        members.rows.extend(
            group
                .query_weights
                .iter()
                .map(|&query_weight| (group.position, query_weight)),
        );
    }
    debug_assert!(idf_by_position.len() <= first_member as usize);

    let scored = candidates.into_iter().map(
        |DocCandidate {
             document,
             freqs,
             doc_length,
             ..
         }| {
            position_scores.fill(0.0);
            let frequency_bytes = freqs.capacity() * size_of::<(u32, u32)>();
            for (term_index, freq) in freqs {
                // A group records only its alternatives on the document, in
                // member order, so each position sums the same terms in the
                // same order as the grouped clause's own score.
                let (position, query_weight) = match term_index.checked_sub(first_member) {
                    Some(member) => members[member as usize],
                    None => (term_index, idf_by_position[term_index as usize]),
                };
                debug_assert!((position as usize) < idf_by_position.len());
                position_scores[position as usize] +=
                    query_weight * scorer.doc_weight(freq, doc_length);
            }
            if let Some(reservation) = candidate_memory {
                reservation.shrink(frequency_bytes);
            }
            // Fold in term-index order, the same left-to-right order WAND
            // used to admit this document. Scoring a different order here
            // could publish a score the admission threshold never saw.
            let score = position_scores
                .iter()
                .fold(0.0_f32, |sum, score| sum + *score);
            (document, score)
        },
    );
    FtsSearchResults::collect(scored, memory)
}

/// Pre-charge a `Vec<PostingIterator>` backing allocation before populating
/// iterators from fetched postings or `PostingSeed`s.
pub(super) fn reserve_posting_iterators(
    capacity: usize,
    memory: Option<&FtsSearchMemory>,
) -> Result<(Vec<PostingIterator>, Option<MemoryReservation>)> {
    let postings_memory = memory.map(FtsSearchMemory::reservation);
    let initial_bytes = capacity.saturating_mul(std::mem::size_of::<PostingIterator>());
    reserve_bytes(postings_memory.as_ref(), initial_bytes)?;
    let postings = Vec::with_capacity(capacity);
    let actual_bytes = postings
        .capacity()
        .saturating_mul(std::mem::size_of::<PostingIterator>());
    if let Some(extra) = actual_bytes.checked_sub(initial_bytes)
        && extra > 0
    {
        reserve_bytes(postings_memory.as_ref(), extra)?;
    }
    Ok((postings, postings_memory))
}

#[derive(Debug)]
pub(in super::super) struct LoadedPostings {
    pub(in super::super) postings: Vec<PostingIterator>,
    pub(super) postings_memory: Option<MemoryReservation>,
    pub(super) grouped_expansions: Vec<GroupedExpansionTerms>,
    pub(super) impact_safe: bool,
    pub(super) exact_scoring_required: bool,
    #[cfg(test)]
    pub(super) no_impact_fallback: bool,
}

pub(super) enum LoadedDocLengths {
    Legacy(Arc<DocSet>),
    Modern(Arc<DocLengths>),
}

impl LoadedDocLengths {
    pub(super) fn scoring_num_tokens(&self, doc_id: u32) -> u32 {
        match self {
            Self::Legacy(docs) => docs.scoring_num_tokens(doc_id),
            Self::Modern(lengths) => lengths.scoring(DocId::new(doc_id)),
        }
    }

    pub(super) fn num_tokens_by_row_id(&self, row_id: u64) -> u32 {
        match self {
            Self::Legacy(docs) => docs.num_tokens_by_row_id(row_id),
            Self::Modern(_) => unreachable!("modern posting lists use dense DocIds"),
        }
    }
}

impl LoadedPostings {
    pub(super) fn empty() -> Self {
        Self {
            postings: Vec::new(),
            postings_memory: None,
            grouped_expansions: Vec::new(),
            impact_safe: false,
            exact_scoring_required: false,
            #[cfg(test)]
            no_impact_fallback: false,
        }
    }
}

/// Query weights of the alternatives that share one AND or phrase position.
/// On a candidate it is on, the alternative at index `i` records its frequency
/// under term index `first_term_index + i`, which follows every query
/// position; an alternative not on the candidate records nothing.
#[derive(Debug)]
pub(super) struct GroupedExpansionTerms {
    pub(super) position: u32,
    pub(super) first_term_index: u32,
    pub(super) query_weights: Arc<[f32]>,
    pub(super) _terms_memory: Option<MemoryReservation>,
}
