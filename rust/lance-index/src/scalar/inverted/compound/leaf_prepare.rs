// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Batched BM25 statistics preparation for multi-leaf compound FTS queries.
//!
//! Unfolded compound queries (`prepare_compound_query` and
//! `prepare_fts_global_statistics`) expand each leaf independently in memory
//! using `expand_query_tokens`, then fetch BM25 statistics once for the
//! deduplicated union of terms via `load_bm25_stats_for_terms`. Single-leaf
//! queries, pre-prepared leaves, and injected `base_scorer` calls stay on the
//! existing `prepare_bm25_query_with_operator` path.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, RwLock};

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};

use super::super::{
    FuzzyAutomaton, InvertedIndex, LANCE_FTS_SYNC_DF_ENABLED, PreparedBm25Query,
    expand_query_tokens, has_all_query_positions, load_bm25_stats_for_terms,
    prepare_bm25_query_with_operator,
    query::{FtsQuery, FtsSearchParams, Operator, Tokens, prefix_query_group},
    scorer::MemBM25Scorer,
    select_fuzzy_terms,
};
use super::{
    LeafQuery, PreparedFtsGlobalStatistics, PreparedFtsQueryLeaf, PreparedLeaf,
    collect_leaf_queries, tokenize_leaf,
};
use crate::metrics::MetricsCollector;

struct ExpandedLeaf {
    leaf: LeafQuery,
    effective_params: FtsSearchParams,
    tokens: Arc<Tokens>,
    has_all_query_positions: bool,
    /// Union-term ordinal for each token in `tokens`.
    union_term_by_token: Box<[usize]>,
}

type PreparedBatchedLeaves = (
    Arc<MemBM25Scorer>,
    Vec<(LeafQuery, FtsSearchParams, PreparedBm25Query)>,
);

fn wrap_prepared_leaf(leaf: &LeafQuery, prepared: PreparedBm25Query) -> PreparedFtsQueryLeaf {
    match leaf {
        LeafQuery::Match(_) => PreparedFtsQueryLeaf::Match(prepared),
        LeafQuery::Phrase(_) => PreparedFtsQueryLeaf::Phrase(prepared),
    }
}

fn slice_leaf_scorer(
    union_scorer: &MemBM25Scorer,
    union_terms: &[String],
    union_term_by_token: &[usize],
) -> Result<Arc<MemBM25Scorer>> {
    let mut token_docs = HashMap::with_capacity(union_term_by_token.len());
    for &union_idx in union_term_by_token {
        let term = &union_terms[union_idx];
        if token_docs.contains_key(term.as_str()) {
            continue;
        }
        let df = *union_scorer.token_docs.get(term.as_str()).ok_or_else(|| {
            Error::internal(format!(
                "global BM25 scorer is missing compound FTS term '{term}'"
            ))
        })?;
        token_docs.insert(term.clone(), df);
    }
    Ok(Arc::new(MemBM25Scorer::new(
        union_scorer.total_tokens,
        union_scorer.num_docs,
        token_docs,
    )))
}

async fn prepare_batched_leaves(
    indices: &[Arc<InvertedIndex>],
    first_index: &InvertedIndex,
    leaf_queries: Vec<LeafQuery>,
    params: &FtsSearchParams,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<PreparedBatchedLeaves> {
    if indices.iter().any(|index| {
        index
            .store_ref()
            .is_some_and(|store| crate::scalar::lance_format::index_payload_budget(store).is_some())
    }) {
        return Err(Error::backpressure(
            "admitted FTS statistics must prepare each leaf under its query budget",
        ));
    }
    let mut union_terms = Vec::new();
    let mut union_ordinals: HashMap<String, usize> = HashMap::new();
    let mut expanded_leaves = Vec::with_capacity(leaf_queries.len());

    for leaf in leaf_queries {
        let effective_params = leaf.effective_params(params);
        let query_tokens = tokenize_leaf(first_index, &leaf, &effective_params)?;
        let (tokens, has_all_query_positions) =
            expand_query_tokens(indices, query_tokens, &effective_params, leaf.operator())?;
        let union_term_by_token = tokens
            .as_ref()
            .into_iter()
            .map(|token| match union_ordinals.get(token.as_str()) {
                Some(&idx) => idx,
                None => {
                    let idx = union_terms.len();
                    union_terms.push(token.clone());
                    union_ordinals.insert(token.clone(), idx);
                    idx
                }
            })
            .collect();
        expanded_leaves.push(ExpandedLeaf {
            leaf,
            effective_params,
            tokens,
            has_all_query_positions,
            union_term_by_token,
        });
    }

    // Read corpus totals and deduplicated document frequencies once so leaves
    // share a single consistent scorer snapshot and cannot disagree on counts.
    let (union_scorer, union_term_ids) =
        load_bm25_stats_for_terms(indices, &union_terms, Box::new([]), metrics).await?;

    let mut prepared = Vec::with_capacity(expanded_leaves.len());
    for expanded in expanded_leaves {
        let scorer = slice_leaf_scorer(
            union_scorer.as_ref(),
            &union_terms,
            &expanded.union_term_by_token,
        )?;
        let term_ids = union_term_ids
            .as_ref()
            .map(|ids| Arc::new(ids.with_term_by_token(expanded.union_term_by_token)));
        prepared.push((
            expanded.leaf,
            expanded.effective_params,
            PreparedBm25Query {
                tokens: expanded.tokens,
                scorer,
                has_all_query_positions: expanded.has_all_query_positions,
                can_reuse_scorer: true,
                term_ids,
                admitted_budget: None,
                _admitted_stats: None,
            },
        ));
    }

    Ok((union_scorer, prepared))
}

fn reject_admitted_segment(index: &InvertedIndex) -> Result<()> {
    if index
        .store_ref()
        .is_some_and(|store| crate::scalar::lance_format::index_payload_budget(store).is_some())
    {
        return Err(Error::backpressure(
            "compound FTS search does not support strict admitted index readers",
        ));
    }
    Ok(())
}

fn update_cutoff(cutoff: &RwLock<Option<String>>, candidate: &str) {
    let needs_update = {
        let guard = cutoff.read().unwrap_or_else(|e| e.into_inner());
        guard.as_deref().is_none_or(|current| candidate < current)
    };
    if !needs_update {
        return;
    }
    let mut guard = cutoff.write().unwrap_or_else(|e| e.into_inner());
    if guard.as_deref().is_none_or(|current| candidate < current) {
        *guard = Some(candidate.to_owned());
    }
}

struct FuzzyGroupPlan {
    budget: usize,
    automatons: Option<Vec<FuzzyAutomaton>>,
    cutoff: RwLock<Option<String>>,
}

struct FuzzyGroupState {
    group_id: u32,
    budget: usize,
    candidates: BTreeSet<String>,
    error: Option<Error>,
}

enum LeafStatsPlan {
    Exact {
        leaf: LeafQuery,
        effective_params: FtsSearchParams,
        tokens: Arc<Tokens>,
    },
    Fuzzy {
        leaf: LeafQuery,
        effective_params: FtsSearchParams,
        query_tokens: Tokens,
        group_range: Range<usize>,
    },
}

#[derive(Debug)]
enum GroupDelta {
    Skipped,
    Candidates(BTreeSet<String>),
    Error(Error),
}

struct SegmentCandidateProbe {
    exact_present_indices: Vec<usize>,
    group_deltas: Vec<GroupDelta>,
}

/// Immutable per-query segment extraction plan shared across concurrent
/// bounded-wave workers computing global FTS statistics.
#[doc(hidden)]
pub struct FtsGlobalStatisticsSegmentPlan {
    exact_terms: Vec<String>,
    exact_preference_terms: Vec<String>,
    fuzzy_groups: Vec<FuzzyGroupPlan>,
    sync_df_enabled: bool,
}

/// Compact per-segment statistics delta extracted before dropping an
/// [`InvertedIndex`] handle.
#[doc(hidden)]
#[derive(Debug)]
pub struct SegmentStatsDelta {
    total_tokens: u64,
    num_docs: usize,
    exact_present_indices: Vec<usize>,
    group_deltas: Vec<GroupDelta>,
    term_dfs: Vec<(String, usize)>,
}

impl FtsGlobalStatisticsSegmentPlan {
    fn probe_segment(&self, index: &InvertedIndex) -> SegmentCandidateProbe {
        let mut exact_present_indices = Vec::new();
        for (idx, term) in self.exact_preference_terms.iter().enumerate() {
            if index.contains_token(term) {
                exact_present_indices.push(idx);
            }
        }

        let mut group_deltas = Vec::with_capacity(self.fuzzy_groups.len());
        for group in &self.fuzzy_groups {
            let Some(automatons) = group.automatons.as_ref() else {
                group_deltas.push(GroupDelta::Skipped);
                continue;
            };
            let mut candidates = BTreeSet::new();
            let mut group_err = None;
            for automaton in automatons {
                if let Err(err) = index.collect_fuzzy_candidates_with_automaton(
                    automaton,
                    group.budget,
                    &mut candidates,
                ) {
                    group_err = Some(err);
                    break;
                }
            }
            if let Some(err) = group_err {
                group_deltas.push(GroupDelta::Error(err));
            } else {
                let cutoff = group.cutoff.read().unwrap_or_else(|e| e.into_inner());
                if let Some(bound) = cutoff.as_deref() {
                    candidates.retain(|term| term.as_str() <= bound);
                }
                drop(cutoff);
                group_deltas.push(GroupDelta::Candidates(candidates));
            }
        }

        SegmentCandidateProbe {
            exact_present_indices,
            group_deltas,
        }
    }

    fn build_query_terms(
        &self,
        exact_present_indices: &[usize],
        candidate_sets: &[Option<&BTreeSet<String>>],
    ) -> Vec<String> {
        let mut query_terms =
            Vec::with_capacity(self.exact_terms.len() + exact_present_indices.len());
        let mut seen = HashSet::with_capacity(query_terms.capacity());
        for term in &self.exact_terms {
            if seen.insert(term.as_str()) {
                query_terms.push(term.clone());
            }
        }
        for &idx in exact_present_indices {
            let term = &self.exact_preference_terms[idx];
            if seen.insert(term.as_str()) {
                query_terms.push(term.clone());
            }
        }
        for (group_idx, candidates) in candidate_sets.iter().enumerate() {
            let Some(candidates) = candidates else {
                continue;
            };
            let cutoff = self.fuzzy_groups[group_idx]
                .cutoff
                .read()
                .unwrap_or_else(|e| e.into_inner());
            for term in *candidates {
                if cutoff.as_deref().is_some_and(|bound| term.as_str() > bound) {
                    // Candidates are sorted lexicographically; all remaining terms exceed bound.
                    break;
                }
                if seen.insert(term.as_str()) {
                    query_terms.push(term.clone());
                }
            }
        }
        query_terms
    }

    async fn fetch_segment_dfs_for_terms(
        &self,
        index: &InvertedIndex,
        query_terms: &[String],
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        let (total_tokens, num_docs, dfs) = if self.sync_df_enabled
            && let Some(loaded) = index.bm25_stats_for_terms_if_loaded(query_terms)?
        {
            loaded.stats
        } else {
            index.bm25_stats_for_terms(query_terms, metrics).await?
        };
        if dfs.len() != query_terms.len() {
            return Err(Error::internal(format!(
                "loaded FTS document-frequency count is {}, expected {}",
                dfs.len(),
                query_terms.len()
            )));
        }
        Ok((total_tokens, num_docs, dfs))
    }

    async fn fetch_segment_stats(
        &self,
        index: &InvertedIndex,
        query_terms: Vec<String>,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize, Vec<(String, usize)>)> {
        let (total_tokens, num_docs, dfs) = self
            .fetch_segment_dfs_for_terms(index, &query_terms, metrics)
            .await?;
        Ok((
            total_tokens,
            num_docs,
            query_terms.into_iter().zip(dfs).collect(),
        ))
    }

    /// Extract a compact statistics delta from one segment so the caller can
    /// drop the [`InvertedIndex`] handle immediately after this future resolves.
    #[doc(hidden)]
    pub async fn collect_segment_delta(
        &self,
        index: &InvertedIndex,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<SegmentStatsDelta> {
        reject_admitted_segment(index)?;
        let probe = self.probe_segment(index);
        let candidate_refs = probe
            .group_deltas
            .iter()
            .map(|delta| match delta {
                GroupDelta::Candidates(candidates) => Some(candidates),
                GroupDelta::Skipped | GroupDelta::Error(_) => None,
            })
            .collect::<Vec<_>>();
        let query_terms = self.build_query_terms(&probe.exact_present_indices, &candidate_refs);
        let (total_tokens, num_docs, term_dfs) = self
            .fetch_segment_stats(index, query_terms, metrics)
            .await?;
        Ok(SegmentStatsDelta {
            total_tokens,
            num_docs,
            exact_present_indices: probe.exact_present_indices,
            group_deltas: probe.group_deltas,
            term_dfs,
        })
    }
}

/// Streaming single-pass accumulator for global FTS BM25 statistics.
///
/// Retains only `O(|exact_terms| + sum(max_expansions))` vocabulary state while
/// processing segments in bounded waves so callers never need to retain all
/// physical `InvertedIndex` handles concurrently.
#[doc(hidden)]
pub struct FtsGlobalStatisticsAccumulator {
    plan: Arc<FtsGlobalStatisticsSegmentPlan>,
    leaf_plans: Vec<LeafStatsPlan>,
    exact_term_set: HashSet<String>,
    exact_preference_set: HashSet<String>,
    exact_present: HashSet<String>,
    fuzzy_groups: Vec<FuzzyGroupState>,
    total_tokens: u64,
    num_docs: usize,
    global_df: HashMap<String, usize>,
    segments_merged: usize,
}

impl FtsGlobalStatisticsAccumulator {
    /// Initialize an accumulator using `first_index`'s tokenizer configuration.
    #[doc(hidden)]
    pub fn new(
        first_index: &InvertedIndex,
        query: &FtsQuery,
        params: &FtsSearchParams,
    ) -> Result<Self> {
        let mut leaf_queries = Vec::new();
        collect_leaf_queries(query, &mut leaf_queries)?;
        if leaf_queries.is_empty() {
            return Err(Error::invalid_input(
                "FTS query must contain at least one scoring leaf",
            ));
        }
        Self::from_leaves_with_sync_df_enabled(
            first_index,
            leaf_queries,
            params,
            *LANCE_FTS_SYNC_DF_ENABLED,
        )
    }

    pub(super) fn from_leaves_with_sync_df_enabled(
        first_index: &InvertedIndex,
        leaf_queries: Vec<LeafQuery>,
        params: &FtsSearchParams,
        sync_df_enabled: bool,
    ) -> Result<Self> {
        let mut exact_terms = Vec::new();
        let mut exact_term_set = HashSet::new();
        let mut exact_preference_terms = Vec::new();
        let mut exact_preference_set = HashSet::new();
        let mut fuzzy_group_plans = Vec::new();
        let mut fuzzy_group_states = Vec::new();
        let mut leaf_plans = Vec::with_capacity(leaf_queries.len());

        for leaf in leaf_queries {
            let effective_params = leaf.effective_params(params);
            let query_tokens = tokenize_leaf(first_index, &leaf, &effective_params)?;
            if !effective_params.expands_vocabulary() {
                for token in &query_tokens {
                    if exact_term_set.insert(token.clone()) {
                        exact_terms.push(token.clone());
                    }
                }
                leaf_plans.push(LeafStatsPlan::Exact {
                    leaf,
                    effective_params,
                    tokens: Arc::new(query_tokens),
                });
                continue;
            }

            let phrase = effective_params.phrase_slop.is_some();
            let budget = effective_params.max_expansions;
            let group_start = fuzzy_group_plans.len();

            if budget > 0 {
                let mut groups_map = BTreeMap::<u32, Vec<String>>::new();
                for idx in 0..query_tokens.len() {
                    let group_id = query_tokens.position_for_query(idx, phrase);
                    groups_map
                        .entry(group_id)
                        .or_default()
                        .push(query_tokens.get_token(idx).to_owned());
                }
                let mut groups: Vec<(u32, Vec<String>)> = groups_map.into_iter().collect();
                for (_, terms) in &mut groups {
                    terms.sort_unstable();
                    terms.dedup();
                }
                let fair = leaf.operator() == Operator::And && !phrase && groups.len() > 1;
                if fair {
                    groups.sort_by(|a, b| a.1.cmp(&b.1));
                    for (_, terms) in &groups {
                        for term in terms {
                            if exact_preference_set.insert(term.clone()) {
                                exact_preference_terms.push(term.clone());
                            }
                        }
                    }
                }

                let prefix_group = prefix_query_group(&query_tokens, &effective_params);
                for (group_id, source_terms) in groups {
                    let compiled = source_terms
                        .iter()
                        .map(|source| {
                            FuzzyAutomaton::new(
                                source,
                                query_tokens.token_type(),
                                &effective_params,
                                prefix_group == Some(group_id),
                            )
                        })
                        .collect::<Result<Vec<_>>>();
                    let (automatons, error) = match compiled {
                        Ok(automatons) => (Some(automatons), None),
                        Err(err) => (None, Some(err)),
                    };
                    fuzzy_group_plans.push(FuzzyGroupPlan {
                        budget,
                        automatons,
                        cutoff: RwLock::new(None),
                    });
                    fuzzy_group_states.push(FuzzyGroupState {
                        group_id,
                        budget,
                        candidates: BTreeSet::new(),
                        error,
                    });
                }
            }

            let group_end = fuzzy_group_plans.len();
            leaf_plans.push(LeafStatsPlan::Fuzzy {
                leaf,
                effective_params,
                query_tokens,
                group_range: group_start..group_end,
            });
        }

        let plan = Arc::new(FtsGlobalStatisticsSegmentPlan {
            exact_terms,
            exact_preference_terms,
            fuzzy_groups: fuzzy_group_plans,
            sync_df_enabled,
        });

        Ok(Self {
            plan,
            leaf_plans,
            exact_term_set,
            exact_preference_set,
            exact_present: HashSet::new(),
            fuzzy_groups: fuzzy_group_states,
            total_tokens: 0,
            num_docs: 0,
            global_df: HashMap::new(),
            segments_merged: 0,
        })
    }

    /// Shared per-segment extraction plan for concurrent workers.
    #[doc(hidden)]
    pub fn segment_plan(&self) -> Arc<FtsGlobalStatisticsSegmentPlan> {
        Arc::clone(&self.plan)
    }

    fn is_term_retained(&self, term: &str) -> bool {
        self.exact_term_set.contains(term)
            || self.exact_preference_set.contains(term)
            || self
                .fuzzy_groups
                .iter()
                .any(|group| group.candidates.contains(term))
    }

    fn merge_probe(&mut self, exact_present_indices: Vec<usize>, group_deltas: Vec<GroupDelta>) {
        for idx in exact_present_indices {
            self.exact_present
                .insert(self.plan.exact_preference_terms[idx].clone());
        }

        let mut evicted_terms = Vec::new();
        for (group_idx, delta) in group_deltas.into_iter().enumerate() {
            let state = &mut self.fuzzy_groups[group_idx];
            match delta {
                GroupDelta::Skipped => {}
                GroupDelta::Error(err) => {
                    if state.error.is_none() {
                        state.error = Some(err);
                    }
                }
                GroupDelta::Candidates(local) => {
                    state.candidates.extend(local);
                    while state.candidates.len() > state.budget {
                        if let Some(evicted) = state.candidates.pop_last() {
                            evicted_terms.push(evicted);
                        }
                    }
                    if state.candidates.len() == state.budget
                        && let Some(last) = state.candidates.last()
                    {
                        update_cutoff(&self.plan.fuzzy_groups[group_idx].cutoff, last);
                    }
                }
            }
        }

        for evicted in evicted_terms {
            if !self.is_term_retained(&evicted) {
                self.global_df.remove(&evicted);
            }
        }
    }

    fn merge_counts(
        &mut self,
        total_tokens: u64,
        num_docs: usize,
        term_dfs: Vec<(String, usize)>,
    ) -> Result<()> {
        self.total_tokens = self
            .total_tokens
            .checked_add(total_tokens)
            .ok_or_else(|| Error::index("FTS corpus token count overflows u64"))?;
        self.num_docs = self
            .num_docs
            .checked_add(num_docs)
            .ok_or_else(|| Error::index("FTS corpus document count overflows usize"))?;
        for (term, df) in term_dfs {
            if df == 0 || !self.is_term_retained(&term) {
                continue;
            }
            if let Some(total) = self.global_df.get_mut(&term) {
                *total = total.checked_add(df).ok_or_else(|| {
                    Error::index(format!(
                        "FTS document frequency for term '{term}' overflows usize"
                    ))
                })?;
            } else {
                self.global_df.insert(term, df);
            }
        }
        self.segments_merged += 1;
        Ok(())
    }

    /// Merge one segment's extracted delta into the accumulator, pruning any
    /// fuzzy candidates displaced from every running top-`B` set.
    #[doc(hidden)]
    pub fn merge_delta(&mut self, delta: SegmentStatsDelta) -> Result<()> {
        self.merge_probe(delta.exact_present_indices, delta.group_deltas);
        self.merge_counts(delta.total_tokens, delta.num_docs, delta.term_dfs)
    }

    fn current_retained_terms(&self) -> Vec<String> {
        let cap = self.plan.exact_terms.len()
            + self.exact_present.len()
            + self
                .fuzzy_groups
                .iter()
                .map(|group| group.candidates.len())
                .sum::<usize>();
        let mut terms = Vec::with_capacity(cap);
        let mut seen = HashSet::with_capacity(cap);
        for term in &self.plan.exact_terms {
            if seen.insert(term.as_str()) {
                terms.push(term.clone());
            }
        }
        for term in &self.exact_present {
            if seen.insert(term.as_str()) {
                terms.push(term.clone());
            }
        }
        for group in &self.fuzzy_groups {
            for term in &group.candidates {
                if seen.insert(term.as_str()) {
                    terms.push(term.clone());
                }
            }
        }
        terms
    }

    fn merge_indexed_counts(
        &mut self,
        query_terms: &[String],
        total_tokens: u64,
        num_docs: usize,
        dfs: &[usize],
    ) -> Result<()> {
        self.total_tokens = self
            .total_tokens
            .checked_add(total_tokens)
            .ok_or_else(|| Error::index("FTS corpus token count overflows u64"))?;
        self.num_docs = self
            .num_docs
            .checked_add(num_docs)
            .ok_or_else(|| Error::index("FTS corpus document count overflows usize"))?;
        for (term, &df) in query_terms.iter().zip(dfs.iter()) {
            if df == 0 {
                continue;
            }
            if let Some(total) = self.global_df.get_mut(term.as_str()) {
                *total = total.checked_add(df).ok_or_else(|| {
                    Error::index(format!(
                        "FTS document frequency for term '{term}' overflows usize"
                    ))
                })?;
            } else {
                self.global_df.insert(term.clone(), df);
            }
        }
        self.segments_merged += 1;
        Ok(())
    }

    /// Accumulate a wave of already-open segments concurrently.
    ///
    /// When the wave holds multiple segments for a fuzzy/prefix query, runs the
    /// in-memory FST probes across the whole wave first so per-group cutoffs
    /// tighten before any posting-length DF reads start, then fetches DFs using
    /// a single shared retained-term slice with zero per-segment string cloning.
    #[doc(hidden)]
    pub async fn accumulate_wave(
        &mut self,
        indices: &[Arc<InvertedIndex>],
        metrics: Option<&dyn MetricsCollector>,
        parallelism: usize,
    ) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        for index in indices {
            reject_admitted_segment(index)?;
        }
        let parallelism = parallelism.max(1).min(indices.len());
        if !self.plan.fuzzy_groups.is_empty() {
            for index in indices {
                let probe = self.plan.probe_segment(index.as_ref());
                self.merge_probe(probe.exact_present_indices, probe.group_deltas);
            }
            let wave_query_terms: Arc<[String]> = self.current_retained_terms().into();
            let plan = Arc::clone(&self.plan);
            let fetches = indices
                .iter()
                .map(|index| {
                    let plan = Arc::clone(&plan);
                    let query_terms = Arc::clone(&wave_query_terms);
                    async move {
                        plan.fetch_segment_dfs_for_terms(index.as_ref(), &query_terms, metrics)
                            .await
                    }
                })
                .collect::<Vec<_>>();
            let results = stream::iter(fetches)
                .buffered(parallelism)
                .try_collect::<Vec<_>>()
                .await?;
            for (total_tokens, num_docs, dfs) in results {
                self.merge_indexed_counts(&wave_query_terms, total_tokens, num_docs, &dfs)?;
            }
            return Ok(());
        }

        let plan = Arc::clone(&self.plan);
        let fetches = indices
            .iter()
            .map(|index| {
                let plan = Arc::clone(&plan);
                async move {
                    plan.fetch_segment_dfs_for_terms(index.as_ref(), &plan.exact_terms, metrics)
                        .await
                }
            })
            .collect::<Vec<_>>();
        let results = stream::iter(fetches)
            .buffered(parallelism)
            .try_collect::<Vec<_>>()
            .await?;
        let exact_terms = self.plan.exact_terms.clone();
        for (total_tokens, num_docs, dfs) in results {
            self.merge_indexed_counts(&exact_terms, total_tokens, num_docs, &dfs)?;
        }
        Ok(())
    }

    /// Finalize leaf vocabularies and produce the shared corpus-wide BM25
    /// scorer restricted strictly to final selected terms.
    #[doc(hidden)]
    pub fn finish(mut self) -> Result<PreparedFtsGlobalStatistics> {
        if self.segments_merged == 0 {
            return Err(Error::internal(
                "BM25 scorer aggregation requires at least one segment",
            ));
        }

        let mut union_terms = Vec::new();
        let mut union_ordinals: HashMap<String, usize> = HashMap::new();
        let mut expanded_leaves = Vec::with_capacity(self.leaf_plans.len());

        for leaf_plan in self.leaf_plans {
            let (leaf, effective_params, tokens, has_all_positions) = match leaf_plan {
                LeafStatsPlan::Exact {
                    leaf,
                    effective_params,
                    tokens,
                } => (leaf, effective_params, tokens, true),
                LeafStatsPlan::Fuzzy {
                    leaf,
                    effective_params,
                    query_tokens,
                    group_range,
                } => {
                    let group_slice = &mut self.fuzzy_groups[group_range];
                    let exact_present = &self.exact_present;
                    let final_tokens = select_fuzzy_terms(
                        &query_tokens,
                        leaf.operator(),
                        effective_params.phrase_slop.is_some(),
                        effective_params.max_expansions,
                        |_group, term| exact_present.contains(term),
                        |group_id, _sources, limit| {
                            let state = group_slice
                                .iter_mut()
                                .find(|state| state.group_id == group_id)
                                .ok_or_else(|| {
                                    Error::internal(format!(
                                        "missing fuzzy group state for group {group_id}"
                                    ))
                                })?;
                            if let Some(err) = state.error.take() {
                                return Err(err);
                            }
                            Ok(state.candidates.iter().take(limit).cloned().collect())
                        },
                    )?;
                    let has_all = has_all_query_positions(
                        &query_tokens,
                        &final_tokens,
                        effective_params.phrase_slop.is_some(),
                    );
                    (leaf, effective_params, Arc::new(final_tokens), has_all)
                }
            };

            let union_term_by_token = tokens
                .as_ref()
                .into_iter()
                .map(|token| match union_ordinals.get(token.as_str()) {
                    Some(&idx) => idx,
                    None => {
                        let idx = union_terms.len();
                        union_terms.push(token.clone());
                        union_ordinals.insert(token.clone(), idx);
                        idx
                    }
                })
                .collect();

            expanded_leaves.push(ExpandedLeaf {
                leaf,
                effective_params,
                tokens,
                has_all_query_positions: has_all_positions,
                union_term_by_token,
            });
        }

        let mut token_docs = HashMap::with_capacity(union_terms.len());
        for term in &union_terms {
            let df = self.global_df.get(term).copied().unwrap_or(0);
            token_docs.insert(term.clone(), df);
        }
        let union_scorer = Arc::new(MemBM25Scorer::new(
            self.total_tokens,
            self.num_docs,
            token_docs,
        ));

        let single_leaf = expanded_leaves.len() == 1;
        let mut query_leaves = Vec::with_capacity(expanded_leaves.len());
        for expanded in expanded_leaves {
            let scorer = if single_leaf {
                Arc::clone(&union_scorer)
            } else {
                slice_leaf_scorer(
                    union_scorer.as_ref(),
                    &union_terms,
                    &expanded.union_term_by_token,
                )?
            };
            let prepared = PreparedBm25Query {
                tokens: expanded.tokens,
                scorer,
                has_all_query_positions: expanded.has_all_query_positions,
                can_reuse_scorer: true,
                term_ids: None,
                admitted_budget: None,
                _admitted_stats: None,
            };
            query_leaves.push(wrap_prepared_leaf(&expanded.leaf, prepared));
        }

        Ok(PreparedFtsGlobalStatistics {
            scorer: union_scorer,
            query_leaves,
        })
    }
}

pub(super) async fn prepare_fts_global_statistics_leaves(
    indices: &[Arc<InvertedIndex>],
    first_index: &InvertedIndex,
    leaf_queries: Vec<LeafQuery>,
    params: &FtsSearchParams,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<PreparedFtsGlobalStatistics> {
    let mut accumulator = FtsGlobalStatisticsAccumulator::from_leaves_with_sync_df_enabled(
        first_index,
        leaf_queries,
        params,
        *LANCE_FTS_SYNC_DF_ENABLED,
    )?;
    let parallelism = indices
        .iter()
        .map(|index| index.store_ref().map_or(1, |store| store.io_parallelism()))
        .max()
        .unwrap_or(1)
        .min(indices.len())
        .max(1);
    accumulator
        .accumulate_wave(indices, metrics, parallelism)
        .await?;
    accumulator.finish()
}

pub(super) async fn prepare_compound_leaves(
    indices: &[Arc<InvertedIndex>],
    first_index: &InvertedIndex,
    leaf_queries: Vec<LeafQuery>,
    params: &FtsSearchParams,
    metrics: &dyn MetricsCollector,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
) -> Result<Vec<PreparedLeaf>> {
    super::super::reject_admitted_compound_inputs(indices, prepared_leaves)?;
    if let Some(prepared_leaves) = prepared_leaves {
        return Ok(leaf_queries
            .into_iter()
            .zip(prepared_leaves.iter().cloned())
            .map(|(leaf, query)| PreparedLeaf {
                query,
                params: Arc::new(leaf.effective_params(params)),
                operator: leaf.operator(),
            })
            .collect());
    }

    if base_scorer.is_some() || leaf_queries.len() <= 1 {
        let mut leaves = Vec::with_capacity(leaf_queries.len());
        for leaf in leaf_queries {
            let effective_params = leaf.effective_params(params);
            let tokens = tokenize_leaf(first_index, &leaf, &effective_params)?;
            let operator = leaf.operator();
            let query = prepare_bm25_query_with_operator(
                indices,
                tokens,
                &effective_params,
                operator,
                Some(metrics),
                base_scorer.clone(),
            )
            .await?;
            leaves.push(PreparedLeaf {
                query: Arc::new(query),
                params: Arc::new(effective_params),
                operator,
            });
        }
        return Ok(leaves);
    }

    let (_, prepared_leaves) =
        prepare_batched_leaves(indices, first_index, leaf_queries, params, Some(metrics)).await?;
    Ok(prepared_leaves
        .into_iter()
        .map(|(leaf, effective_params, prepared)| PreparedLeaf {
            query: Arc::new(prepared),
            params: Arc::new(effective_params),
            operator: leaf.operator(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{RecordBatch, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use lance_core::ROW_ADDR;
    use lance_core::cache::LanceCache;
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use tempfile::TempDir;

    use crate::scalar::inverted::FtsSearchMemory;
    use crate::scalar::inverted::builder::InvertedIndexBuilder;
    use crate::scalar::inverted::query::{
        BooleanQuery, BoostQuery, MatchQuery, MultiMatchQuery, Occur, PhraseQuery,
    };
    use crate::scalar::inverted::tokenizer::InvertedIndexParams;
    use crate::scalar::lance_format::LanceIndexStore;

    async fn build_segment(
        docs: &[String],
        row_ids: &[u64],
        params: InvertedIndexParams,
    ) -> (TempDir, Arc<InvertedIndex>) {
        let tempdir = tempfile::tempdir().unwrap();
        let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path()).unwrap(),
            cache.clone(),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(docs.to_vec())),
                Arc::new(UInt64Array::from(row_ids.to_vec())),
            ],
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        InvertedIndexBuilder::new(params)
            .update(stream, store.as_ref(), None)
            .await
            .unwrap();
        let index = InvertedIndex::load(store, None, &cache).await.unwrap();
        (tempdir, index)
    }

    async fn reference_all_open_prepare(
        indices: &[Arc<InvertedIndex>],
        query: &FtsQuery,
        params: &FtsSearchParams,
    ) -> Result<PreparedFtsGlobalStatistics> {
        let first_index = indices
            .first()
            .ok_or_else(|| Error::invalid_input("FTS index requires at least one segment"))?;
        let mut leaf_queries = Vec::new();
        collect_leaf_queries(query, &mut leaf_queries)?;
        if leaf_queries.is_empty() {
            return Err(Error::invalid_input(
                "FTS query must contain at least one scoring leaf",
            ));
        }
        super::super::super::reject_admitted_compound_inputs(indices, None)?;
        if let [leaf] = leaf_queries.as_slice() {
            let effective_params = leaf.effective_params(params);
            let tokens = tokenize_leaf(first_index, leaf, &effective_params)?;
            let prepared = prepare_bm25_query_with_operator(
                indices,
                tokens,
                &effective_params,
                leaf.operator(),
                None,
                None,
            )
            .await?;
            let scorer = prepared.scorer().clone();
            return Ok(PreparedFtsGlobalStatistics {
                scorer,
                query_leaves: vec![wrap_prepared_leaf(leaf, prepared)],
            });
        }
        let (scorer, prepared_leaves) =
            prepare_batched_leaves(indices, first_index, leaf_queries, params, None).await?;
        let query_leaves = prepared_leaves
            .into_iter()
            .map(|(leaf, _, prepared)| wrap_prepared_leaf(&leaf, prepared))
            .collect();
        Ok(PreparedFtsGlobalStatistics {
            scorer,
            query_leaves,
        })
    }

    fn assert_prepared_stats_eq(
        actual: &PreparedFtsGlobalStatistics,
        expected: &PreparedFtsGlobalStatistics,
    ) {
        assert_eq!(actual.scorer().num_docs, expected.scorer().num_docs);
        assert_eq!(actual.scorer().total_tokens, expected.scorer().total_tokens);
        assert_eq!(actual.scorer().token_docs, expected.scorer().token_docs);
        assert_eq!(actual.query_leaves().len(), expected.query_leaves().len());
        for (a_leaf, e_leaf) in actual
            .query_leaves()
            .iter()
            .zip(expected.query_leaves().iter())
        {
            let (a_kind, a_q) = match a_leaf {
                PreparedFtsQueryLeaf::Match(q) => (0u8, q),
                PreparedFtsQueryLeaf::Phrase(q) => (1u8, q),
            };
            let (e_kind, e_q) = match e_leaf {
                PreparedFtsQueryLeaf::Match(q) => (0u8, q),
                PreparedFtsQueryLeaf::Phrase(q) => (1u8, q),
            };
            assert_eq!(a_kind, e_kind);
            assert_eq!(a_q.has_all_query_positions(), e_q.has_all_query_positions());
            assert_eq!(a_q.tokens().len(), e_q.tokens().len());
            for i in 0..a_q.tokens().len() {
                assert_eq!(a_q.tokens().get_token(i), e_q.tokens().get_token(i));
                assert_eq!(a_q.tokens().position(i), e_q.tokens().position(i));
                assert_eq!(a_q.tokens().term_group(i), e_q.tokens().term_group(i));
            }
            assert_eq!(a_q.scorer().num_docs, e_q.scorer().num_docs);
            assert_eq!(a_q.scorer().total_tokens, e_q.scorer().total_tokens);
            assert_eq!(a_q.scorer().token_docs, e_q.scorer().token_docs);
        }
    }

    #[tokio::test]
    async fn streaming_accumulator_matches_all_open_across_shapes_and_prunes_evictions() {
        let params = InvertedIndexParams::default()
            .lower_case(true)
            .stem(false)
            .with_position(true);

        // Build 16 segments in reverse lexical order ('p' down to 'a') so every
        // subsequent segment displaces prior prefix/fuzzy candidates, plus shared
        // exact terms and a fair-AND exact term ("zzz_exact") outside top-B.
        let mut _dirs = Vec::new();
        let mut indices = Vec::new();
        for seg in 0..16usize {
            let letter = (b'p' - seg as u8) as char;
            let mut docs = Vec::new();
            let mut row_ids = Vec::new();
            for row in 0..10u64 {
                let mut doc = format!(
                    "pref{letter}{row:02} alpha commonphrase one two {}",
                    if seg == 15 && row == 0 {
                        "zzzexact"
                    } else {
                        "filler"
                    }
                );
                if seg.is_multiple_of(3) {
                    doc.push_str(" beta");
                }
                if seg.is_multiple_of(5) {
                    doc.push_str(" gamma");
                }
                docs.push(doc);
                row_ids.push(((seg as u64) << 32) | row);
            }
            let (dir, index) = build_segment(&docs, &row_ids, params.clone()).await;
            _dirs.push(dir);
            indices.push(index);
        }

        let search_params = FtsSearchParams::new();
        let queries: Vec<(&str, FtsQuery)> = vec![
            (
                "exact_or_with_zero_df",
                MatchQuery::new("alpha missingterm beta".into())
                    .with_operator(Operator::Or)
                    .into(),
            ),
            (
                "exact_and",
                MatchQuery::new("alpha beta".into())
                    .with_operator(Operator::And)
                    .into(),
            ),
            (
                "phrase_with_slop",
                PhraseQuery::new("commonphrase one two".into())
                    .with_slop(1)
                    .into(),
            ),
            (
                "fuzzy_prefix_disjoint_reverse_cap",
                MatchQuery::new("pref".into())
                    .with_last_as_prefix(true)
                    .with_max_expansions(12)
                    .into(),
            ),
            (
                "fuzzy_fair_and_exact_outside_prefix_and_unused_exact_not_leaked",
                MatchQuery::new("pref zzzexact neverpresentexact".into())
                    .with_operator(Operator::And)
                    .with_fuzziness(Some(1))
                    .with_last_as_prefix(true)
                    .with_max_expansions(6)
                    .into(),
            ),
            (
                "fuzzy_max_expansions_zero",
                MatchQuery::new("pref".into())
                    .with_last_as_prefix(true)
                    .with_max_expansions(0)
                    .into(),
            ),
            (
                "fuzzy_max_expansions_one",
                MatchQuery::new("pref".into())
                    .with_last_as_prefix(true)
                    .with_max_expansions(1)
                    .into(),
            ),
            (
                "compound_boolean_boost_multimatch",
                BooleanQuery::new([
                    (
                        Occur::Must,
                        BoostQuery::new(
                            MatchQuery::new("alpha missingexact".into()).into(),
                            MatchQuery::new("gamma".into()).into(),
                            Some(0.5),
                        )
                        .into(),
                    ),
                    (
                        Occur::Should,
                        MatchQuery::new("pref".into())
                            .with_last_as_prefix(true)
                            .with_max_expansions(8)
                            .into(),
                    ),
                    (Occur::Should, PhraseQuery::new("one two".into()).into()),
                    (
                        Occur::Should,
                        MultiMatchQuery::try_new("beta".into(), vec!["text".into()])
                            .unwrap()
                            .into(),
                    ),
                    (Occur::MustNot, MatchQuery::new("filler".into()).into()),
                ])
                .into(),
            ),
        ];

        for (name, query) in queries {
            let expected = reference_all_open_prepare(&indices, &query, &search_params)
                .await
                .unwrap_or_else(|e| panic!("reference failed for {name}: {e}"));

            // Stream strictly one segment at a time under both sync_df_enabled=true and false.
            for sync_df_enabled in [true, false] {
                let mut leaf_queries = Vec::new();
                collect_leaf_queries(&query, &mut leaf_queries).unwrap();
                let mut acc = FtsGlobalStatisticsAccumulator::from_leaves_with_sync_df_enabled(
                    indices[0].as_ref(),
                    leaf_queries,
                    &search_params,
                    sync_df_enabled,
                )
                .unwrap();
                let plan = acc.segment_plan();
                for index in &indices {
                    let delta = plan
                        .collect_segment_delta(index.as_ref(), None)
                        .await
                        .unwrap();
                    acc.merge_delta(delta).unwrap();
                    if name == "fuzzy_prefix_disjoint_reverse_cap" {
                        // Evicted candidates must be pruned immediately from global_df.
                        assert!(
                            acc.global_df.len() <= 12,
                            "global_df grew unbounded ({}) after eviction",
                            acc.global_df.len()
                        );
                    }
                }
                let actual = acc.finish().unwrap();
                assert_prepared_stats_eq(&actual, &expected);

                // Unused exact preference terms must never leak into exported scorer.
                if name == "fuzzy_fair_and_exact_outside_prefix_and_unused_exact_not_leaked" {
                    assert!(!actual.scorer().token_docs.contains_key("neverpresentexact"));
                    assert!(actual.scorer().token_docs.contains_key("zzzexact"));
                }
                if name == "fuzzy_prefix_disjoint_reverse_cap" {
                    // Verify segments 'a' and 'b' displaced earlier segments 'p'..'c'.
                    assert_eq!(actual.scorer().token_docs.len(), 12);
                    assert!(actual.scorer().token_docs.contains_key("prefa00"));
                    assert!(actual.scorer().token_docs.contains_key("prefb01"));
                    assert!(!actual.scorer().token_docs.contains_key("prefp00"));
                }
            }

            // Also verify wave accumulation through prepare_fts_global_statistics.
            let wave_actual =
                super::super::prepare_fts_global_statistics(&indices, &query, &search_params, None)
                    .await
                    .unwrap();
            assert_prepared_stats_eq(&wave_actual, &expected);
        }
    }

    #[tokio::test]
    async fn streaming_accumulator_matches_admitted_reader_rejection() {
        let tempdir = tempfile::tempdir().unwrap();
        let cache = Arc::new(LanceCache::with_capacity(0));
        let base_store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path()).unwrap(),
            cache.clone(),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["alpha beta"])),
                Arc::new(UInt64Array::from(vec![0u64])),
            ],
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        InvertedIndexBuilder::new(InvertedIndexParams::default())
            .update(stream, base_store.as_ref(), None)
            .await
            .unwrap();

        let pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool> =
            Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let admitted_store = Arc::new(
            LanceIndexStore::with_format_version(
                Arc::new(Storage::local()),
                Path::from_filesystem_path(tempdir.path()).unwrap(),
                cache.clone(),
                lance_file::version::ConcreteFileVersion::V2_2,
            )
            .with_payload_read_budget(memory),
        );
        let admitted = InvertedIndex::load(admitted_store, None, &cache)
            .await
            .unwrap();

        let query: FtsQuery = MatchQuery::new("alpha".into()).into();
        let params = FtsSearchParams::new();
        let acc = FtsGlobalStatisticsAccumulator::new(admitted.as_ref(), &query, &params).unwrap();
        let err = acc
            .segment_plan()
            .collect_segment_delta(admitted.as_ref(), None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Backpressure { .. }),
            "expected backpressure error for admitted reader, got: {err:?}"
        );

        let ref_err = reference_all_open_prepare(&[admitted], &query, &params)
            .await
            .unwrap_err();
        assert!(matches!(ref_err, Error::Backpressure { .. }));
    }

    #[tokio::test]
    async fn streaming_accumulator_preserves_cross_leaf_terms_on_eviction_and_out_of_order_arrival()
    {
        let params = InvertedIndexParams::default()
            .lower_case(true)
            .stem(false)
            .with_position(false);

        // Build 8 segments with disjoint prefix terms `tokh0..` down to `toka0..`
        // plus shared occurrences of `tokh0` across multiple segments.
        // Leaf A has budget=2 (evicts `tokh0` as soon as smaller segments arrive).
        // Leaf B is an exact Match on `tokh0`.
        // Leaf C is a fuzzy Match on `tok` with budget=20 (keeps `tokh0`).
        let mut _dirs = Vec::new();
        let mut indices = Vec::new();
        for seg in 0..8usize {
            let letter = (b'h' - seg as u8) as char;
            let docs = vec![
                format!("tok{letter}0 tok{letter}1 tokh0"),
                format!("tok{letter}2"),
            ];
            let row_ids = vec![(seg as u64) << 32, ((seg as u64) << 32) | 1];
            let (dir, index) = build_segment(&docs, &row_ids, params.clone()).await;
            _dirs.push(dir);
            indices.push(index);
        }

        let query: FtsQuery = BooleanQuery::new([
            (
                Occur::Should,
                MatchQuery::new("tok".into())
                    .with_last_as_prefix(true)
                    .with_max_expansions(2)
                    .into(),
            ),
            (Occur::Must, MatchQuery::new("tokh0".into()).into()),
            (
                Occur::Should,
                MatchQuery::new("tok".into())
                    .with_last_as_prefix(true)
                    .with_max_expansions(20)
                    .into(),
            ),
        ])
        .into();
        let search_params = FtsSearchParams::new();
        let expected = reference_all_open_prepare(&indices, &query, &search_params)
            .await
            .unwrap();

        // Simulate out-of-order delta arrival as produced by `buffer_unordered(W)`.
        let arrival_order = [0usize, 5, 2, 7, 1, 6, 3, 4];
        let mut acc =
            FtsGlobalStatisticsAccumulator::new(indices[0].as_ref(), &query, &search_params)
                .unwrap();
        let plan = acc.segment_plan();
        for &seg_idx in &arrival_order {
            let delta = plan
                .collect_segment_delta(indices[seg_idx].as_ref(), None)
                .await
                .unwrap();
            acc.merge_delta(delta).unwrap();
        }
        let actual = acc.finish().unwrap();
        assert_prepared_stats_eq(&actual, &expected);
        // `tokh0` appears once in every segment -> df must equal 8.
        assert_eq!(actual.scorer().token_docs.get("tokh0"), Some(&8));
    }
}
