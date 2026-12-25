// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::partition::FuzzyAutomaton;
use super::*;
use crate::scalar::inverted::search_memory::{
    FtsSearchMemory, FtsSearchResults, reserve_bytes, reserve_heap,
};
use crate::scalar::lance_format::index_payload_budget;
use datafusion_execution::memory_pool::{MemoryPool, MemoryReservation};
use lance_core::utils::address::RowAddress;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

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

enum ExactPartitionCandidates {
    // Address cursors keep compact candidates. Stable ordering must retain the
    // stored identifier and any coordinate separately from its ranking key.
    Addresses(FtsSearchResults<(u64, f32)>),
    StableRows(FtsSearchResults<ExactCandidate>),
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
        let io_parallelism = self.store.io_parallelism().max(1);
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
        if !same_budget(self.store.as_ref())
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
        if self.is_legacy() {
            return Ok(None);
        }
        let Some(&(total_tokens, num_docs)) = self.corpus_stats.get() else {
            return Ok(None);
        };
        if self
            .partitions
            .iter()
            .any(|partition| !partition.inverted_list.posting_lengths_loaded())
        {
            return Ok(None);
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
        for (partition, partition_token_ids) in self
            .partitions
            .iter()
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
                    .loaded_posting_len(token_id)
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
        let permits =
            permits.unwrap_or_else(|| Arc::new(Semaphore::new(self.store.io_parallelism().max(1))));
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
        let io_parallelism = self.store.io_parallelism().max(1);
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
        let io_parallelism = self.store.io_parallelism().max(1);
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
                if let Some(budget) = index_payload_budget(self.store.as_ref()) {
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
                let io_parallelism = self.store.io_parallelism().max(1);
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
        self.validate_initial_score_floor(initial_score_floor)?;
        if index_payload_budget(self.store.as_ref()).is_some() {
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
            memory,
            None,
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
        self.bm25_search_prepared_documents_impl(
            prepared,
            params,
            operator,
            prefilter,
            metrics,
            initial_score_floor,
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
        let index_budget = index_payload_budget(self.store.as_ref());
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
    /// unchanged. Uses `CompetitiveFloorMode::Inclusive` across WAND, MaxScore, and
    /// BulkConjunction kernels so equal-score ties are never dropped across block or
    /// partition boundaries. When `row_id_to_addr` is `Some`, stored identifiers (for legacy
    /// `_rowid`-domain segments under `stable_row_ids`) are resolved to snapshot `_rowaddr`
    /// before local heap admission/eviction.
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
            memory_pool,
            memory,
            output,
        )
        .await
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
        memory_pool: Option<Arc<dyn datafusion_execution::memory_pool::MemoryPool>>,
        memory: Option<Arc<FtsSearchMemory>>,
        mut output: impl FnMut(ScoredDoc, u64) -> T + Send,
    ) -> Result<FtsSearchResults<T>> {
        let tokens = prepared.tokens();
        let stable_order = stable_resolver.is_some();
        let strict = index_payload_budget(self.store.as_ref()).is_some();
        let impact_shared_threshold = Arc::new(AtomicU32::new(f32::NEG_INFINITY.to_bits()));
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
        let search_guard = super::scheduling::MODERN_SEARCHES.enter();
        let workers = get_num_compute_intensive_cpus().min(32);
        let io_parallelism = self.store.io_parallelism();
        let (chunk_size, buffered_chunks) = search_guard.scheduling(
            searched_partitions.len(),
            workers,
            io_parallelism,
            memory.as_deref(),
        );
        let mut parts = stream::iter(searched_partitions)
            .chunks(chunk_size)
            .map(|chunk| {
                let prepared = prepared.clone();
                let tokens = tokens.clone();
                let params = params.clone();
                let mask = mask.clone();
                let metrics = metrics.clone();
                let impact_scorer = impact_scorer.clone();
                let impact_shared_threshold = impact_shared_threshold.clone();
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
                    let load_stable_resolver = stable_resolver;
                    let loads = chunk.into_iter().map(move |(partition_ordinal, part)| {
                        let tokens = load_tokens.clone();
                        let params = load_params.clone();
                        let mask = load_mask.clone();
                        let metrics = load_metrics.clone();
                        let memory_pool = load_memory_pool.clone();
                        let memory = load_memory.clone();
                        let stable_resolver = load_stable_resolver.clone();
                        let partition_term_ids =
                            term_ids.map(|term_ids| term_ids.partition(partition_ordinal));
                        async move {
                            let documents = part.docs.modern().ok_or_else(|| {
                                Error::internal("modern index contains legacy partition documents")
                            })?;
                            if mask.max_len() == Some(0) {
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
                            // Admit the reverse lookup before decoding the address column.
                            let lookup_bytes = if materialize_selected && !mask.is_select_all() {
                                documents.reverse_lookup_build_bytes()
                            } else {
                                0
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
                            let visibility = documents
                                .visibility_with_projection(
                                    address_projection.clone(),
                                    mask.clone(),
                                    materialize_selected,
                                    lookup_reservation.clone(),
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
                            let coordinate_projection = async {
                                if stable_order {
                                    let io_stats = metrics.io_stats().map(|stats| stats.recorder());
                                    documents
                                        .tiebreak_coordinates(memory.as_deref(), io_stats)
                                        .await
                                } else {
                                    Ok((Vec::new(), None))
                                }
                            };
                            let (postings, coordinates, lengths) = tokio::try_join!(
                                part.fetch_posting_lists(
                                    tokens.as_ref(),
                                    params.as_ref(),
                                    operator,
                                    metrics.as_ref(),
                                    PostingLoadOptions::cache_aware_exact(),
                                    partition_term_ids,
                                    memory.as_deref(),
                                ),
                                coordinate_projection,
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
                                },
                            )?;
                            let Some(postings) = postings else {
                                return Result::Ok(None);
                            };
                            let lengths_memory = lengths.pin_for_search(memory.as_deref())?;
                            let scoped_rank_key = if let Some(resolver) = stable_resolver {
                                let fragments = if resolver.needs_fragment_scope() {
                                    address_projection
                                        .candidate_fragment_scope(&visibility)
                                        .await?
                                } else {
                                    RoaringBitmap::new()
                                };
                                Some(resolver.prepare(fragments).await?)
                            } else {
                                None
                            };
                            Result::Ok(Some((
                                part,
                                lengths,
                                visibility,
                                postings,
                                address_projection,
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

                    let results = super::scheduling::score_ready_partitions(
                        memory.clone(),
                        loads,
                        chunk_size,
                        |(_, _, _, postings, _, (_, coordinates_memory), _, addr_bytes, _)| {
                            postings
                                .approx_retained_bytes()
                                .saturating_add(*addr_bytes)
                                .saturating_add(
                                    coordinates_memory
                                        .as_ref()
                                        .map_or(0, MemoryReservation::size),
                                )
                        },
                        move |loaded| {
                            let _prepared = &prepared;
                            let mut results =
                                FtsSearchResults::with_capacity(loaded.len(), memory.as_deref())?;
                            for (
                                part,
                                lengths,
                                visibility,
                                postings,
                                address_projection,
                                (coordinates, _coordinate_memory),
                                scoped_rank_key,
                                _addr_bytes,
                                _addr_reservation,
                            ) in loaded
                            {
                                let LoadedPostings {
                                    postings,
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
                                let resolver = |doc_id: u64| -> Result<Option<u64>> {
                                    let Ok(doc_id) = u32::try_from(doc_id) else {
                                        return Ok(None);
                                    };
                                    let Some(stored) =
                                        address_projection.address(DocId::new(doc_id))
                                    else {
                                        return Ok(None);
                                    };
                                    match scoped_rank_key.as_ref().or(resolve_rank_key.as_ref()) {
                                        Some(map) => map(stored),
                                        None => Ok(Some(stored)),
                                    }
                                };
                                let candidates = if exact_wand_score {
                                    part.bm25_search_modern_with_search_after(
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
                                        &coordinates,
                                        memory.as_deref(),
                                        candidate_memory.as_ref(),
                                    )?
                                } else {
                                    let unbounded = params.as_ref().clone().with_limit(None);
                                    part.bm25_search_modern_with_search_after(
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
                                        &[],
                                        memory.as_deref(),
                                        candidate_memory.as_ref(),
                                    )?
                                };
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

        let mut ranked_addresses = BinaryHeap::new();
        let address_memory = memory
            .as_deref()
            .filter(|_| !stable_order)
            .map(FtsSearchMemory::reservation);
        let mut ranked_rows =
            FtsRankedDocumentHeap::new(limit, memory.as_deref().filter(|_| stable_order));
        while let Some((results, _permit)) = parts.try_next().await? {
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
                            ranked_rows.push_candidate(candidate, scored_memory.reservation())?;
                        }
                    }
                }
            }
        }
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
        let io_parallelism = self.store.io_parallelism();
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
        let strict = index_payload_budget(self.store.as_ref()).is_some();
        let impact_shared_threshold = Arc::new(AtomicU32::new(
            initial_score_floor.unwrap_or(f32::NEG_INFINITY).to_bits(),
        ));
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
        let io_parallelism = self.store.io_parallelism();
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
                                let candidates = part.bm25_search_modern_with_search_after(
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
                let resolved = documents.resolve_document_keys(&doc_ids, io_stats).await?;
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
        let concurrency = address_read_concurrency(self.store.io_parallelism(), largest_read_bytes);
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
}
