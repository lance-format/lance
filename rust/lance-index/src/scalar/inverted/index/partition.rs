// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::token_set::DictionaryOpenBudget;
use super::*;
use crate::scalar::inverted::builder::inverted_list_schema_for_version_with_block_size;
use crate::scalar::inverted::document_tokenizer::DocType;
use crate::scalar::inverted::index::posting_prewarm::ChunkPostingMode;
use crate::scalar::inverted::remap_budget;
use crate::scalar::inverted::scorer::finite_doc_weight_upper_bound;
use crate::scalar::inverted::search_memory::{FtsSearchMemory, FtsSearchResults, reserve_bytes};
use crate::scalar::lance_format::index_payload_budget;
use datafusion_execution::memory_pool::MemoryReservation;
use smallvec::SmallVec;
use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;

mod search_union;

const UNICODE_LEVENSHTEIN_STATE_LIMIT: usize = 10_000;

type ByteTransitions = Box<[Option<usize>; 256]>;

struct UnicodeDfaState {
    transitions: ByteTransitions,
    is_match: bool,
}

/// A Unicode-scalar Levenshtein automaton for FST dictionaries.
///
/// `fst` 0.4's built-in automaton can lose exact transitions when multiple
/// non-ASCII query scalars share a UTF-8 lead byte. This implementation fixes
/// that overlap while retaining the same execution model: query construction
/// interns bounded Levenshtein rows and compiles a byte DFA, then FST traversal
/// performs one table lookup per byte without allocating.
pub(in crate::scalar::inverted) struct UnicodeLevenshtein {
    states: Vec<UnicodeDfaState>,
    start_state: usize,
    #[cfg(test)]
    exact_override_counts: Vec<usize>,
}

#[derive(Debug)]
struct UnicodeLevenshteinError {
    state_limit: usize,
}

impl std::fmt::Display for UnicodeLevenshteinError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "Unicode Levenshtein automaton exceeds state limit of {}",
            self.state_limit
        )
    }
}

#[derive(Default)]
struct ExactUtf8Trie {
    target: Option<usize>,
    children: BTreeMap<u8, Self>,
}

impl ExactUtf8Trie {
    fn insert(&mut self, bytes: &[u8], target: usize) {
        let mut node = self;
        for byte in bytes {
            node = node.children.entry(*byte).or_default();
        }
        node.target = Some(target);
    }
}

struct UnicodeLevenshteinBuilder {
    query: Vec<char>,
    exact_prefix: Vec<u8>,
    max_distance: usize,
    state_limit: usize,
    states: Vec<UnicodeDfaState>,
    rows: HashMap<Vec<usize>, usize>,
    pending_rows: VecDeque<Vec<usize>>,
    default_utf8_transitions: HashMap<usize, ByteTransitions>,
    #[cfg(test)]
    exact_override_counts: Vec<usize>,
}

impl UnicodeLevenshtein {
    fn new(
        fuzzy_suffix: &str,
        exact_prefix: &str,
        max_distance: u32,
    ) -> std::result::Result<Self, UnicodeLevenshteinError> {
        Self::new_with_limit(
            fuzzy_suffix,
            exact_prefix,
            max_distance,
            UNICODE_LEVENSHTEIN_STATE_LIMIT,
        )
    }

    fn new_with_limit(
        fuzzy_suffix: &str,
        exact_prefix: &str,
        max_distance: u32,
        state_limit: usize,
    ) -> std::result::Result<Self, UnicodeLevenshteinError> {
        UnicodeLevenshteinBuilder {
            query: fuzzy_suffix.chars().collect(),
            exact_prefix: exact_prefix.as_bytes().to_vec(),
            max_distance: max_distance as usize,
            state_limit,
            states: Vec::new(),
            rows: HashMap::new(),
            pending_rows: VecDeque::new(),
            default_utf8_transitions: HashMap::new(),
            #[cfg(test)]
            exact_override_counts: Vec::new(),
        }
        .build()
    }
}

impl Automaton for UnicodeLevenshtein {
    type State = Option<usize>;

    #[inline]
    fn start(&self) -> Self::State {
        Some(self.start_state)
    }

    #[inline]
    fn is_match(&self, state: &Self::State) -> bool {
        state.is_some_and(|state| self.states[state].is_match)
    }

    #[inline]
    fn can_match(&self, state: &Self::State) -> bool {
        state.is_some()
    }

    #[inline]
    fn accept(&self, state: &Self::State, byte: u8) -> Self::State {
        state.and_then(|state| self.states[state].transitions[byte as usize])
    }
}

pub(in crate::scalar::inverted) struct AsciiFuzzyAutomaton {
    levenshtein: fst::automaton::Levenshtein,
    exact_prefix: Vec<u8>,
}

#[derive(Clone, Copy)]
pub(in crate::scalar::inverted) struct AsciiFuzzyState {
    levenshtein: Option<usize>,
    exact_prefix_bytes_matched: Option<usize>,
}

impl Automaton for AsciiFuzzyAutomaton {
    type State = AsciiFuzzyState;

    #[inline]
    fn start(&self) -> Self::State {
        AsciiFuzzyState {
            levenshtein: self.levenshtein.start(),
            exact_prefix_bytes_matched: Some(0),
        }
    }

    #[inline]
    fn is_match(&self, state: &Self::State) -> bool {
        self.levenshtein.is_match(&state.levenshtein)
            && state.exact_prefix_bytes_matched == Some(self.exact_prefix.len())
    }

    #[inline]
    fn can_match(&self, state: &Self::State) -> bool {
        self.levenshtein.can_match(&state.levenshtein) && state.exact_prefix_bytes_matched.is_some()
    }

    #[inline]
    fn accept(&self, state: &Self::State, byte: u8) -> Self::State {
        let exact_prefix_bytes_matched = state.exact_prefix_bytes_matched.and_then(|position| {
            if position == self.exact_prefix.len() {
                Some(position)
            } else if self.exact_prefix[position] == byte {
                Some(position + 1)
            } else {
                None
            }
        });
        AsciiFuzzyState {
            levenshtein: self.levenshtein.accept(&state.levenshtein, byte),
            exact_prefix_bytes_matched,
        }
    }
}

enum FuzzyAutomatonInner {
    Ascii(AsciiFuzzyAutomaton),
    Unicode(UnicodeLevenshtein),
    /// Accepts every term that starts with these bytes.
    Prefix(Vec<u8>),
}

enum FuzzyAutomatonState {
    Ascii(AsciiFuzzyState),
    Unicode(Option<usize>),
    /// Bytes of the prefix matched so far, `None` once a byte differs.
    Prefix(Option<usize>),
}

/// Compiled fuzzy/prefix matcher matching FST dictionary traversal byte-for-byte.
#[doc(hidden)]
pub struct FuzzyAutomaton(FuzzyAutomatonInner);

impl FuzzyAutomaton {
    /// The automaton for one query token. With `as_prefix` it accepts every
    /// term that starts with `token`, as `last_as_prefix` asks for the last
    /// query position. Otherwise it applies the fuzzy options in `params`.
    pub fn new(
        token: &str,
        token_type: &DocType,
        params: &FtsSearchParams,
        as_prefix: bool,
    ) -> Result<Self> {
        if as_prefix {
            return Ok(Self(FuzzyAutomatonInner::Prefix(token.as_bytes().to_vec())));
        }
        let fuzzy = fuzzy_term_options(token, token_type, params.fuzziness, params.prefix_length);
        if token.is_ascii() {
            let levenshtein = fst::automaton::Levenshtein::new(token, fuzzy.edit_distance)
                .map_err(|error| {
                    Error::invalid_input(format!(
                        "failed to construct fuzzy query with fuzziness {}: {error}; reduce fuzziness or shorten the query",
                        fuzzy.edit_distance
                    ))
                })?;
            Ok(Self(FuzzyAutomatonInner::Ascii(AsciiFuzzyAutomaton {
                levenshtein,
                exact_prefix: fuzzy.exact_prefix.as_bytes().to_vec(),
            })))
        } else {
            let levenshtein = UnicodeLevenshtein::new(
                fuzzy.fuzzy_suffix,
                fuzzy.exact_prefix,
                fuzzy.edit_distance,
            )
            .map_err(|error| {
                Error::invalid_input(format!(
                    "failed to construct fuzzy query with fuzziness {}: {error}; reduce fuzziness or shorten the query",
                    fuzzy.edit_distance
                ))
            })?;
            Ok(Self(FuzzyAutomatonInner::Unicode(levenshtein)))
        }
    }

    /// Whether `candidate` is accepted by this fuzzy automaton (exact prefix +
    /// bounded edit distance), matching FST dictionary traversal byte-for-byte.
    #[inline]
    pub fn matches_str(&self, candidate: &str) -> bool {
        let mut state = self.0.start();
        for &byte in candidate.as_bytes() {
            state = self.0.accept(&state, byte);
            if !self.0.can_match(&state) {
                return false;
            }
        }
        self.0.is_match(&state)
    }
}

impl Automaton for FuzzyAutomatonInner {
    type State = FuzzyAutomatonState;

    #[inline]
    fn start(&self) -> Self::State {
        match self {
            Self::Ascii(automaton) => FuzzyAutomatonState::Ascii(automaton.start()),
            Self::Unicode(automaton) => FuzzyAutomatonState::Unicode(automaton.start()),
            Self::Prefix(_) => FuzzyAutomatonState::Prefix(Some(0)),
        }
    }

    #[inline]
    fn is_match(&self, state: &Self::State) -> bool {
        match (self, state) {
            (Self::Ascii(automaton), FuzzyAutomatonState::Ascii(state)) => {
                automaton.is_match(state)
            }
            (Self::Unicode(automaton), FuzzyAutomatonState::Unicode(state)) => {
                automaton.is_match(state)
            }
            (Self::Prefix(prefix), FuzzyAutomatonState::Prefix(matched)) => {
                *matched == Some(prefix.len())
            }
            _ => false,
        }
    }

    #[inline]
    fn can_match(&self, state: &Self::State) -> bool {
        match (self, state) {
            (Self::Ascii(automaton), FuzzyAutomatonState::Ascii(state)) => {
                automaton.can_match(state)
            }
            (Self::Unicode(automaton), FuzzyAutomatonState::Unicode(state)) => {
                automaton.can_match(state)
            }
            (Self::Prefix(_), FuzzyAutomatonState::Prefix(matched)) => matched.is_some(),
            _ => false,
        }
    }

    #[inline]
    fn accept(&self, state: &Self::State, byte: u8) -> Self::State {
        match (self, state) {
            (Self::Ascii(automaton), FuzzyAutomatonState::Ascii(state)) => {
                FuzzyAutomatonState::Ascii(automaton.accept(state, byte))
            }
            (Self::Unicode(automaton), FuzzyAutomatonState::Unicode(state)) => {
                FuzzyAutomatonState::Unicode(automaton.accept(state, byte))
            }
            (Self::Ascii(_), _) => FuzzyAutomatonState::Ascii(AsciiFuzzyState {
                levenshtein: None,
                exact_prefix_bytes_matched: None,
            }),
            (Self::Prefix(prefix), FuzzyAutomatonState::Prefix(matched)) => {
                FuzzyAutomatonState::Prefix(matched.and_then(|position| {
                    if position == prefix.len() {
                        Some(position)
                    } else if prefix[position] == byte {
                        Some(position + 1)
                    } else {
                        None
                    }
                }))
            }
            (Self::Unicode(_), _) => FuzzyAutomatonState::Unicode(None),
            (Self::Prefix(_), _) => FuzzyAutomatonState::Prefix(None),
        }
    }
}

impl UnicodeLevenshteinBuilder {
    fn empty_transitions() -> ByteTransitions {
        Box::new([None; 256])
    }

    fn add_state(
        &mut self,
        transitions: ByteTransitions,
        is_match: bool,
    ) -> std::result::Result<usize, UnicodeLevenshteinError> {
        if self.states.len() >= self.state_limit {
            return Err(UnicodeLevenshteinError {
                state_limit: self.state_limit,
            });
        }
        let state = self.states.len();
        self.states.push(UnicodeDfaState {
            transitions,
            is_match,
        });
        Ok(state)
    }

    fn advance_row(&self, distances: &[usize], candidate: Option<char>) -> Vec<usize> {
        let cutoff = self.max_distance.saturating_add(1);
        let mut next = Vec::with_capacity(self.query.len() + 1);
        next.push(distances[0].saturating_add(1).min(cutoff));
        for (query_index, query) in self.query.iter().enumerate() {
            let substitution_cost = usize::from(Some(*query) != candidate);
            let insertion = distances[query_index + 1].saturating_add(1);
            let deletion = next[query_index].saturating_add(1);
            let substitution = distances[query_index].saturating_add(substitution_cost);
            next.push(insertion.min(deletion).min(substitution).min(cutoff));
        }
        next
    }

    fn intern_row(
        &mut self,
        distances: Vec<usize>,
    ) -> std::result::Result<Option<usize>, UnicodeLevenshteinError> {
        if distances
            .iter()
            .all(|distance| *distance > self.max_distance)
        {
            return Ok(None);
        }
        if let Some(state) = self.rows.get(&distances) {
            return Ok(Some(*state));
        }
        let is_match = distances
            .last()
            .is_some_and(|distance| *distance <= self.max_distance);
        let state = self.add_state(Self::empty_transitions(), is_match)?;
        self.rows.insert(distances.clone(), state);
        self.pending_rows.push_back(distances);
        Ok(Some(state))
    }

    fn state_with_range(
        &mut self,
        start: u8,
        end: u8,
        target: usize,
    ) -> std::result::Result<usize, UnicodeLevenshteinError> {
        let mut transitions = Self::empty_transitions();
        transitions[start as usize..=end as usize].fill(Some(target));
        self.add_state(transitions, false)
    }

    fn build_default_utf8_transitions(
        &mut self,
        target: usize,
    ) -> std::result::Result<ByteTransitions, UnicodeLevenshteinError> {
        if let Some(transitions) = self.default_utf8_transitions.get(&target) {
            return Ok(transitions.clone());
        }

        let one_continuation = self.state_with_range(0x80, 0xbf, target)?;
        let two_continuations = self.state_with_range(0x80, 0xbf, one_continuation)?;
        let three_continuations = self.state_with_range(0x80, 0xbf, two_continuations)?;
        let e0_second = self.state_with_range(0xa0, 0xbf, one_continuation)?;
        let ed_second = self.state_with_range(0x80, 0x9f, one_continuation)?;
        let f0_second = self.state_with_range(0x90, 0xbf, two_continuations)?;
        let f4_second = self.state_with_range(0x80, 0x8f, two_continuations)?;

        let mut transitions = Self::empty_transitions();
        transitions[0x00..=0x7f].fill(Some(target));
        transitions[0xc2..=0xdf].fill(Some(one_continuation));
        transitions[0xe0] = Some(e0_second);
        transitions[0xe1..=0xec].fill(Some(two_continuations));
        transitions[0xed] = Some(ed_second);
        transitions[0xee..=0xef].fill(Some(two_continuations));
        transitions[0xf0] = Some(f0_second);
        transitions[0xf1..=0xf3].fill(Some(three_continuations));
        transitions[0xf4] = Some(f4_second);
        self.default_utf8_transitions
            .insert(target, transitions.clone());
        Ok(transitions)
    }

    fn overlay_exact_trie(
        &mut self,
        transitions: &mut ByteTransitions,
        trie: &ExactUtf8Trie,
    ) -> std::result::Result<(), UnicodeLevenshteinError> {
        for (byte, child) in &trie.children {
            if let Some(target) = child.target {
                debug_assert!(child.children.is_empty());
                transitions[*byte as usize] = Some(target);
                continue;
            }

            let mut child_transitions = transitions[*byte as usize]
                .map(|state| self.states[state].transitions.clone())
                .unwrap_or_else(Self::empty_transitions);
            self.overlay_exact_trie(&mut child_transitions, child)?;
            transitions[*byte as usize] = Some(self.add_state(child_transitions, false)?);
        }
        Ok(())
    }

    fn build_boundary_state(
        &mut self,
        distances: &[usize],
    ) -> std::result::Result<(), UnicodeLevenshteinError> {
        let boundary_state = self.rows[distances];
        let mismatch = self.advance_row(distances, None);
        let mismatch_state = self.intern_row(mismatch)?;
        let mut transitions = match mismatch_state {
            Some(target) => self.build_default_utf8_transitions(target)?,
            None => Self::empty_transitions(),
        };

        let mut exact_trie = ExactUtf8Trie::default();
        let mut exact_scalars = SmallVec::<[char; 8]>::new();
        for (query_index, query_scalar) in self.query.iter().copied().enumerate() {
            if distances[query_index] <= self.max_distance && !exact_scalars.contains(&query_scalar)
            {
                exact_scalars.push(query_scalar);
            }
        }
        #[cfg(test)]
        self.exact_override_counts.push(exact_scalars.len());
        for query_scalar in exact_scalars {
            let exact = self.advance_row(distances, Some(query_scalar));
            if let Some(target) = self.intern_row(exact)? {
                let mut encoded = [0; 4];
                exact_trie.insert(query_scalar.encode_utf8(&mut encoded).as_bytes(), target);
            }
        }
        self.overlay_exact_trie(&mut transitions, &exact_trie)?;
        self.states[boundary_state].transitions = transitions;
        Ok(())
    }

    fn build(mut self) -> std::result::Result<UnicodeLevenshtein, UnicodeLevenshteinError> {
        let cutoff = self.max_distance.saturating_add(1);
        let initial_distances = (0..=self.query.len())
            .map(|distance| distance.min(cutoff))
            .collect::<Vec<_>>();
        let initial_is_match = initial_distances
            .last()
            .is_some_and(|distance| *distance <= self.max_distance);
        let suffix_start = self.add_state(Self::empty_transitions(), initial_is_match)?;
        self.rows.insert(initial_distances.clone(), suffix_start);
        self.pending_rows.push_back(initial_distances);
        while let Some(distances) = self.pending_rows.pop_front() {
            self.build_boundary_state(&distances)?;
        }

        let mut start_state = suffix_start;
        for byte in std::mem::take(&mut self.exact_prefix).into_iter().rev() {
            let mut transitions = Self::empty_transitions();
            transitions[byte as usize] = Some(start_state);
            start_state = self.add_state(transitions, false)?;
        }

        Ok(UnicodeLevenshtein {
            states: self.states,
            start_state,
            #[cfg(test)]
            exact_override_counts: self.exact_override_counts,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PositionMatchSummary {
    exact_scoring_required: bool,
    every_position_matched: bool,
}

#[derive(Debug, Clone, Copy)]
pub(in super::super) struct PostingLoadOptions {
    read_policy: PostingReadPolicy,
}

impl PostingLoadOptions {
    pub(super) const fn read_ahead() -> Self {
        Self {
            read_policy: PostingReadPolicy::ReadAhead,
        }
    }

    pub(in super::super) const fn cache_aware_exact() -> Self {
        Self {
            read_policy: PostingReadPolicy::CacheAwareExact,
        }
    }
}

fn summarize_position_matches(mut positions: SmallVec<[(u32, bool); 8]>) -> PositionMatchSummary {
    positions.sort_unstable_by_key(|(position, _)| *position);

    let mut exact_scoring_required = false;
    let mut every_position_matched = true;
    let mut group_start = 0;
    while group_start < positions.len() {
        let position = positions[group_start].0;
        let mut group_end = group_start + 1;
        let mut group_matched = positions[group_start].1;
        while group_end < positions.len() && positions[group_end].0 == position {
            exact_scoring_required = true;
            group_matched |= positions[group_end].1;
            group_end += 1;
        }
        every_position_matched &= group_matched;
        group_start = group_end;
    }

    PositionMatchSummary {
        exact_scoring_required,
        every_position_matched,
    }
}

pub(super) fn validate_no_impact_scorer_upper_bound(
    token: &str,
    scorer: &MemBM25Scorer,
) -> Result<()> {
    let query_weight = scorer.query_weight(token);
    if !query_weight.is_finite() || query_weight < 0.0 {
        return Err(Error::invalid_input(format!(
            "global BM25 query weight for token {token:?} must be finite and non-negative, got {query_weight}"
        )));
    }
    let has_finite_bound = finite_doc_weight_upper_bound(scorer)
        .is_some_and(|bound| (query_weight * bound).is_finite());
    if !has_finite_bound {
        return Err(Error::invalid_input(format!(
            "global BM25 scorer cannot provide a finite no-impact upper bound for token {token:?}"
        )));
    }
    Ok(())
}

fn token_dictionary_may_match(
    dictionary: &TokenSet,
    tokens: &Tokens,
    operator: Operator,
    is_phrase_query: bool,
) -> bool {
    tokens_may_match(tokens, operator, is_phrase_query, |index| {
        dictionary.get(tokens.get_token(index)).is_some()
    })
}

/// [`InvertedPartition::may_match_tokens`] for token ids already resolved
/// against the partition's dictionary.
pub(super) fn token_ids_may_match(
    tokens: &Tokens,
    term_ids: PartitionTermIds<'_>,
    operator: Operator,
    is_phrase_query: bool,
) -> bool {
    tokens_may_match(tokens, operator, is_phrase_query, |index| {
        term_ids.token_id(index).is_some()
    })
}

fn tokens_may_match(
    tokens: &Tokens,
    operator: Operator,
    is_phrase_query: bool,
    mut in_dictionary: impl FnMut(usize) -> bool,
) -> bool {
    if tokens.is_empty() {
        return false;
    }
    if operator != Operator::And && !is_phrase_query {
        return (0..tokens.len()).any(in_dictionary);
    }

    // Query positions are normally adjacent, but `Tokens::with_positions` is
    // public and does not require that ordering. Keep the exact behavior
    // without allocating two hash tables for every leaf in every partition.
    let mut positions = SmallVec::<[(u32, bool); 8]>::new();
    for index in 0..tokens.len() {
        positions.push((
            tokens.position_for_query(index, is_phrase_query),
            in_dictionary(index),
        ));
    }
    summarize_position_matches(positions).every_position_matched
}

fn posting_group_demand_counts(
    inverted_list: &PostingListReader,
    token_ids: &[(u32, usize, u32)],
    restored_bounds: Option<&PostingGroupBoundaries>,
) -> HashMap<(u32, u32), usize> {
    let mut demanded_token_ids = token_ids
        .iter()
        .map(|(token_id, _, _)| *token_id)
        .collect::<Vec<_>>();
    demanded_token_ids.sort_unstable();
    demanded_token_ids.dedup();

    let mut counts = HashMap::new();
    for token_id in demanded_token_ids {
        if let Some(group) =
            inverted_list.group_range_for_token_with_bounds(token_id, restored_bounds)
        {
            *counts.entry(group).or_default() += 1;
        }
    }
    counts
}

fn effective_posting_read_policy(
    inverted_list: &PostingListReader,
    requested_policy: PostingReadPolicy,
    group_demand_counts: &HashMap<(u32, u32), usize>,
    has_expansions: bool,
    token_id: u32,
    restored_bounds: Option<&PostingGroupBoundaries>,
) -> PostingReadPolicy {
    if requested_policy == PostingReadPolicy::ReadAhead {
        return PostingReadPolicy::ReadAhead;
    }
    let Some(group) = inverted_list.group_range_for_token_with_bounds(token_id, restored_bounds)
    else {
        return PostingReadPolicy::CacheAwareExact;
    };
    let demand_count = group_demand_counts.get(&group).copied();
    // Prewarm may publish byte boundaries after this query counted demand
    // using the unplanned ranges. Exact loading remains safe across that transition.
    if demand_count.is_none() {
        return PostingReadPolicy::CacheAwareExact;
    }
    // Keep alternatives coalesced, even when a fuzzy expansion covers only a
    // small part of a group. Ordinary sparse terms need no such read ahead.
    if demand_count.is_some_and(|count| {
        count == 1 || (!has_expansions && count < ((group.1 - group.0) as usize).div_ceil(2))
    }) {
        PostingReadPolicy::CacheAwareExact
    } else {
        PostingReadPolicy::ReadAhead
    }
}

/// Query-level inputs for a grouped-term score upper bound.
///
/// The exact grouped score multiplies and then sums every expansion term in a
/// stable order. Computing the bound from the `f32` sum of query weights can
/// round below that score, so retain the `f64` sum and widen once for the term
/// multiplications plus the final `f32` additions.
#[derive(Debug, Clone, Copy)]
struct GroupedScoreUpperBound {
    query_weight: f32,
    exact_query_weight_sum: f64,
    rounding_factor: f64,
}

impl GroupedScoreUpperBound {
    fn new(query_weights: impl Iterator<Item = f32>) -> Self {
        let mut query_weight = 0.0_f32;
        let mut exact_query_weight_sum = 0.0_f64;
        let mut num_terms = 0usize;
        for weight in query_weights {
            query_weight += weight;
            exact_query_weight_sum += f64::from(weight);
            num_terms += 1;
        }
        Self {
            query_weight,
            exact_query_weight_sum,
            // Two extra stages cover each term's rounded BM25 evaluation and
            // multiplication before the grouped f32 sum.
            rounding_factor: score_sum_upper_bound_factor(num_terms.saturating_add(2)),
        }
    }

    #[inline]
    fn score(self, union_freq: u32, doc_length: u32, scorer: &MemBM25Scorer) -> f32 {
        outward_f32_upper_bound(
            self.exact_query_weight_sum
                * f64::from(scorer.doc_weight(union_freq, doc_length))
                * self.rounding_factor,
        )
    }
}

#[derive(Debug, Clone, DeepSizeOf)]
pub struct InvertedPartition {
    // 0 for legacy format
    pub(super) id: u64,
    pub(super) store: Arc<dyn IndexStore>,
    pub(crate) tokens: Arc<TokenSet>,
    pub(crate) inverted_list: Arc<PostingListReader>,
    /// Legacy documents stay in their original complete `DocSet`; modern
    /// documents use typed, independently-loaded lengths and addresses.
    pub(in super::super) docs: PartitionDocumentStore,
    pub(super) token_set_format: TokenSetFormat,
    /// Test oracle: merge same-position postings up front, as legacy lists
    /// must, so tests can compare the lazy group with the eager union.
    #[cfg(test)]
    pub(super) is_same_position_union_eager: bool,
    /// Test counter, shared with every group this partition loads, of the
    /// `Wand::seek` calls that find a group split.
    #[cfg(test)]
    pub(super) member_split_probe: Option<Arc<AtomicUsize>>,
}

#[derive(Default)]
pub(super) struct CursorPruningOptions {
    pub(super) min_doc_id: u64,
    pub(super) max_doc_id_exclusive: Option<u64>,
    pub(super) cursor_tie_kth_row_addr: Option<Arc<AtomicU64>>,
    pub(super) strict_prefix_of_cursor: bool,
    pub(super) partition_min_row_addr: Option<u64>,
    pub(super) initial_floor: Option<(f32, super::super::wand::CompetitiveFloorMode)>,
    pub(super) postings_memory: Option<MemoryReservation>,
}

impl InvertedPartition {
    /// Check if this partition belongs to the specified fragment.
    ///
    /// This method encapsulates the bit manipulation logic for fragment filtering
    /// in distributed indexing scenarios.
    ///
    /// # Arguments
    /// * `fragment_mask` - A mask with fragment_id in high 32 bits
    ///
    /// # Returns
    /// * `true` if the partition belongs to the fragment, `false` otherwise
    pub fn belongs_to_fragment(&self, fragment_mask: u64) -> bool {
        (self.id() & fragment_mask) == fragment_mask
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn store(&self) -> &dyn IndexStore {
        self.store.as_ref()
    }

    pub(in super::super) fn store_arc(&self) -> Arc<dyn IndexStore> {
        self.store.clone()
    }

    pub(in super::super) fn token_set_format(&self) -> TokenSetFormat {
        self.token_set_format
    }

    pub(in super::super) fn format_version(&self) -> Result<InvertedListFormatVersion> {
        self.inverted_list.reader.format_version()
    }

    pub(in super::super) async fn can_copy_unchanged(
        &self,
        filter: Option<&crate::scalar::OldIndexDataFilter>,
    ) -> Result<bool> {
        match self.docs.modern() {
            Some(docs) => docs.can_copy_unchanged(filter).await,
            None => Ok(false),
        }
    }

    pub fn is_legacy(&self) -> bool {
        self.inverted_list.is_legacy_layout()
    }

    /// This partition's `(num_rows, per_term_row_freq)` counted over distinct
    /// row ids rather than documents. See
    /// [`InvertedIndex::bm25_row_stats_for_terms`] for why the distinction
    /// exists and when this runs.
    ///
    /// A partition whose documents map one-to-one onto rows takes the same
    /// single-metadata-row `posting_len_for_token` lookup the document-granularity
    /// statistics use, so only a partition that really indexed one document per
    /// list element pays for reading posting lists.
    pub(super) async fn row_stats_for_terms(
        &self,
        terms: &[String],
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(usize, Vec<usize>)> {
        let io_stats = metrics.and_then(|m| m.io_stats().map(|s| s.recorder()));
        let docs = self.docs.address_keyed_with_io_stats(io_stats).await?;
        let num_rows = docs.num_distinct_rows();
        let one_document_per_row = num_rows == docs.len();
        let is_legacy = self.is_legacy();
        let mut row_freqs = Vec::with_capacity(terms.len());
        for term in terms {
            let Some(token_id) = self.tokens.get(term) else {
                row_freqs.push(0);
                continue;
            };
            if one_document_per_row {
                row_freqs.push(
                    self.inverted_list
                        .posting_len_for_token(token_id, metrics)
                        .await?,
                );
                continue;
            }
            // Deduplicating needs the postings themselves; `posting_len_for_token`
            // only knows how many documents there are. The read is cached, and a
            // partition that reaches this branch forces the full-read fallback in
            // `combined_fields_search` anyway (legacy layout or non-ascending
            // row_ids), so nothing that would otherwise have been pruned is read.
            let posting = self
                .inverted_list
                .posting_list(token_id, false, metrics.unwrap_or(&NoOpMetricsCollector))
                .await?;
            let mut rows = RoaringTreemap::new();
            for (row_id, _) in live_posting_rows(&posting, &docs, is_legacy) {
                rows.insert(row_id);
            }
            row_freqs.push(rows.len() as usize);
        }
        Ok((num_rows, row_freqs))
    }

    /// This partition's share of `stale_rows`, counted the same way
    /// [`Self::row_stats_for_terms`] counts the whole partition, so the caller can
    /// subtract one from the other.
    ///
    /// Rows this partition holds no document for are skipped, so it is fine to pass
    /// rows that live elsewhere.
    pub(super) async fn stale_row_stats_for_terms(
        &self,
        terms: &[String],
        stale_rows: &RowAddrTreeMap,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(u64, usize, Vec<usize>)> {
        let mut row_freqs = vec![0usize; terms.len()];
        let Some(addresses) = stale_rows.row_addrs() else {
            // A whole-fragment marker names no row to look up in a posting list.
            return Err(Error::invalid_input(
                "FTS corpus statistics cannot subtract overlay-stale rows named by whole fragments"
                    .to_string(),
            ));
        };
        let io_stats = metrics.and_then(|m| m.io_stats().map(|s| s.recorder()));
        let docs = self.docs.address_keyed_with_io_stats(io_stats).await?;
        let mut total_tokens = 0u64;
        let mut stale = RoaringTreemap::new();
        for address in addresses {
            let address = u64::from(address);
            let doc_length = docs.doc_length_at(address);
            if doc_length == 0 {
                continue;
            }
            total_tokens += doc_length;
            stale.insert(address);
        }
        if stale.is_empty() {
            return Ok((0, 0, row_freqs));
        }
        let is_legacy = self.is_legacy();
        // The stale rows' DocIds, ascending, with the row address each belongs to.
        // Resolved once so a compressed posting list can be probed for just these
        // documents instead of being decoded and mapped back to addresses in full.
        let resolve_stale_docs = || -> Option<(Vec<u32>, Vec<u64>)> {
            let mut pairs = Vec::with_capacity(stale.len() as usize);
            for address in stale.iter() {
                pairs.extend(docs.doc_ids_at(address)?.map(|doc_id| (doc_id, address)));
            }
            pairs.sort_unstable();
            Some(pairs.into_iter().unzip())
        };
        let stale_docs = if is_legacy {
            None
        } else {
            resolve_stale_docs()
        };
        for (slot, term) in terms.iter().enumerate() {
            let Some(token_id) = self.tokens.get(term) else {
                continue;
            };
            // Whether a row held the term before the overlay is only visible in the
            // posting list itself, so this reads it rather than taking the
            // `posting_len_for_token` count the unrestricted path uses.
            let posting = self
                .inverted_list
                .query_posting(token_id, false, metrics.unwrap_or(&NoOpMetricsCollector))
                .await?;
            let mut rows = RoaringTreemap::new();
            match (&posting, &stale_docs) {
                (QueryPosting::Singleton(singleton), Some((doc_ids, addresses))) => {
                    let mut idx = doc_ids.partition_point(|&doc| doc < singleton.doc_id);
                    while doc_ids.get(idx) == Some(&singleton.doc_id) {
                        rows.insert(addresses[idx]);
                        idx += 1;
                    }
                }
                (QueryPosting::Compressed(posting), Some((doc_ids, addresses))) => {
                    for (address, contained) in addresses.iter().zip(posting.contains_each(doc_ids))
                    {
                        if contained {
                            rows.insert(*address);
                        }
                    }
                }
                _ => {
                    let posting = posting.into_posting_list();
                    for (row_id, _) in live_posting_rows(&posting, &docs, is_legacy) {
                        if stale.contains(row_id) {
                            rows.insert(row_id);
                        }
                    }
                }
            }
            row_freqs[slot] = rows.len() as usize;
        }
        Ok((total_tokens, stale.len() as usize, row_freqs))
    }

    pub async fn load(
        store: Arc<dyn IndexStore>,
        id: u64,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        token_set_format: TokenSetFormat,
    ) -> Result<Self> {
        Self::load_with_dictionary_budget(
            store,
            id,
            frag_reuse_index,
            index_cache,
            token_set_format,
            None,
        )
        .await
    }

    pub(in crate::scalar::inverted) async fn load_with_dictionary_budget(
        store: Arc<dyn IndexStore>,
        id: u64,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        token_set_format: TokenSetFormat,
        dict_budget: Option<&Arc<DictionaryOpenBudget>>,
    ) -> Result<Self> {
        let token_path = token_file_path(id);
        let posting_path = posting_file_path(id);
        let docs_path_owned = doc_file_path(id);
        let (tokens, mut inverted_list, docs_reader) = tokio::try_join!(
            TokenSet::load_partition_dictionary_with_budget(
                index_cache,
                store.as_ref(),
                &token_path,
                token_set_format,
                dict_budget,
            ),
            async {
                let invert_list_file = store.open_index_file(&posting_path).await?;
                let validation_res = match dict_budget {
                    Some(budget) => {
                        let (peak, resident) = PostingListReader::validation_roster_budget_bytes(
                            invert_list_file.as_ref(),
                        );
                        Some((budget.try_reserve(peak)?, resident))
                    }
                    None => None,
                };
                let budget = index_payload_budget(store.as_ref());
                let reader =
                    PostingListReader::try_new_with_budget(invert_list_file, index_cache, budget)
                        .await?;
                if let Some((res, resident)) = validation_res {
                    res.commit(resident)?;
                }
                Result::Ok(reader)
            },
            store.open_index_file(&docs_path_owned),
        )?;
        let docs = PartitionDocuments::try_new(
            store.clone(),
            docs_path_owned,
            id,
            WeakLanceCache::from(index_cache),
            docs_reader.as_ref(),
            frag_reuse_index,
            // 256-document blocks score with quantized document lengths.
            inverted_list.block_size() == MAX_POSTING_BLOCK_SIZE,
        )?;
        inverted_list.modern_num_docs = Some(docs.len());

        Ok(Self {
            id,
            store,
            tokens,
            inverted_list: Arc::new(inverted_list),
            docs: PartitionDocumentStore::Modern(Arc::new(docs)),
            token_set_format,
            #[cfg(test)]
            is_same_position_union_eager: false,
            #[cfg(test)]
            member_split_probe: None,
        })
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    pub(super) async fn load_with_remapping_and_dictionary_budget(
        store: Arc<dyn IndexStore>,
        id: u64,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        token_set_format: TokenSetFormat,
        dict_budget: Option<&Arc<DictionaryOpenBudget>>,
    ) -> Result<Self> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let token_path = token_file_path(id);
        let posting_path = posting_file_path(id);
        let docs_path = doc_file_path(id);
        let (tokens, mut inverted_list, docs_reader) = tokio::try_join!(
            TokenSet::load_partition_dictionary_with_budget(
                index_cache,
                store.as_ref(),
                &token_path,
                token_set_format,
                dict_budget,
            ),
            async {
                let invert_list_file = store.open_index_file(&posting_path).await?;
                let validation_res = match dict_budget {
                    Some(budget) => {
                        let (peak, resident) = PostingListReader::validation_roster_budget_bytes(
                            invert_list_file.as_ref(),
                        );
                        Some((budget.try_reserve(peak)?, resident))
                    }
                    None => None,
                };
                let budget = index_payload_budget(store.as_ref());
                let reader =
                    PostingListReader::try_new_with_budget(invert_list_file, index_cache, budget)
                        .await?;
                if let Some((res, resident)) = validation_res {
                    res.commit(resident)?;
                }
                Result::Ok(reader)
            },
            store.open_index_file(&docs_path),
        )?;
        let docs = PartitionDocuments::try_new_with_remapping(
            store.clone(),
            docs_path,
            id,
            WeakLanceCache::from(index_cache),
            docs_reader.as_ref(),
            remapping,
            // 256-document blocks score with quantized document lengths.
            inverted_list.block_size() == MAX_POSTING_BLOCK_SIZE,
        )?;
        inverted_list.modern_num_docs = Some(docs.len());

        Ok(Self {
            id,
            store,
            tokens,
            inverted_list: Arc::new(inverted_list),
            docs: PartitionDocumentStore::Modern(Arc::new(docs)),
            token_set_format,
            #[cfg(test)]
            is_same_position_union_eager: false,
            #[cfg(test)]
            member_split_probe: None,
        })
    }

    pub(super) fn map(&self, token: &str) -> Option<u32> {
        self.tokens.get(token)
    }

    /// Return whether this partition's token dictionary can satisfy a query
    /// leaf without reading any posting data.
    ///
    /// Fuzzy expansions and identifier subwords that belong to the same
    /// original query position are alternatives. AND and phrase leaves need
    /// at least one dictionary term for every original position; OR leaves
    /// need any term. A `false` result is therefore an exact empty-source
    /// proof, while `true` remains conservative until postings are loaded.
    pub(in super::super) fn may_match_tokens(
        &self,
        tokens: &Tokens,
        operator: Operator,
        is_phrase_query: bool,
    ) -> bool {
        token_dictionary_may_match(&self.tokens, tokens, operator, is_phrase_query)
    }

    pub fn expand_fuzzy(&self, tokens: &Tokens, params: &FtsSearchParams) -> Result<Tokens> {
        let mut new_tokens = Vec::with_capacity(min(tokens.len(), params.max_expansions));
        let mut new_positions = Vec::with_capacity(new_tokens.capacity());
        let mut new_groups = Vec::with_capacity(new_tokens.capacity());
        let mut seen = HashSet::new();
        let mut seen_source_terms = HashSet::new();
        let prefix_group = prefix_query_group(tokens, params);
        for token_idx in 0..tokens.len() {
            let remaining = params.max_expansions.saturating_sub(new_tokens.len());
            if remaining == 0 {
                break;
            }
            let token = tokens.get_token(token_idx);
            let position = tokens.position(token_idx);
            let group = tokens.position_for_query(token_idx, params.phrase_slop.is_some());
            if !seen_source_terms.insert((group, token)) {
                continue;
            }
            let mut candidates = BTreeSet::new();
            let automaton = FuzzyAutomaton::new(
                token,
                tokens.token_type(),
                params,
                prefix_group == Some(group),
            )?;
            self.collect_fuzzy_candidates_with_automaton(&automaton, remaining, &mut candidates)?;
            for candidate in candidates {
                if new_tokens.len() >= params.max_expansions {
                    break;
                }
                if seen.insert((candidate.clone(), group)) {
                    new_tokens.push(candidate);
                    new_positions.push(position);
                    new_groups.push(group);
                }
            }
        }
        Ok(
            Tokens::with_positions(new_tokens, new_positions, tokens.token_type().clone())
                .with_term_groups(new_groups),
        )
    }

    /// Collect up to `limit` fuzzy candidates for one query token from this
    /// partition's token FST, in key (lexicographic) order. Callers merge
    /// candidates across partitions and apply the query-wide
    /// `max_expansions` budget; truncating each partition at `limit` is
    /// lossless for that selection because any term among the merged
    /// lexicographically-smallest `limit` is also among its own partition's
    /// smallest `limit`.
    pub(super) fn collect_fuzzy_candidates_with_automaton(
        &self,
        automaton: &FuzzyAutomaton,
        limit: usize,
        candidates: &mut BTreeSet<String>,
    ) -> Result<()> {
        if let TokenMap::Fst(map) = self.tokens.token_map() {
            let mut expanded = Vec::new();
            take_fst_keys(map.search(&automaton.0), &mut expanded, limit);
            candidates.extend(expanded);
            Ok(())
        } else {
            Err(Error::index(
                "tokens is not fst, which is not expected".to_owned(),
            ))
        }
    }

    #[inline]
    fn grouped_score_upper_bound(
        score_upper_bound: GroupedScoreUpperBound,
        union_freq: u32,
        doc_length: u32,
        scorer: &MemBM25Scorer,
    ) -> f32 {
        // BM25's document weight is monotonic in frequency and every IDF is
        // non-negative. Scoring the summed frequency with the summed IDF is
        // therefore an upper bound on the sum of the individual term scores.
        score_upper_bound.score(union_freq, doc_length, scorer)
    }

    fn grouped_block_max_scores(
        doc_ids: &[u32],
        frequencies: &[u32],
        block_size: usize,
        docs: &LoadedDocLengths,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
    ) -> Vec<f32> {
        doc_ids
            .chunks(block_size)
            .zip(frequencies.chunks(block_size))
            .map(|(doc_ids, frequencies)| {
                doc_ids
                    .iter()
                    .zip(frequencies)
                    .map(|(doc_id, freq)| {
                        Self::grouped_score_upper_bound(
                            score_upper_bound,
                            *freq,
                            docs.scoring_num_tokens(*doc_id),
                            scorer,
                        )
                    })
                    .fold(0.0, f32::max)
            })
            .collect()
    }

    fn union_plain_posting_lists(
        postings: Vec<PostingList>,
        docs: &LoadedDocLengths,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
    ) -> Result<PostingList> {
        let mut freqs_by_row_id = BTreeMap::new();
        for posting in postings {
            for (row_id, freq, _) in posting.iter() {
                let entry = freqs_by_row_id.entry(row_id).or_insert(0u32);
                *entry = entry.checked_add(freq).ok_or_else(|| {
                    Error::index(format!("posting frequency overflow for row id {}", row_id))
                })?;
            }
        }
        let mut row_ids = Vec::with_capacity(freqs_by_row_id.len());
        let mut frequencies = Vec::with_capacity(freqs_by_row_id.len());
        let mut max_score = 0.0_f32;
        for (row_id, freq) in freqs_by_row_id {
            max_score = max_score.max(Self::grouped_score_upper_bound(
                score_upper_bound,
                freq,
                docs.num_tokens_by_row_id(row_id),
                scorer,
            ));
            row_ids.push(row_id);
            frequencies.push(freq as f32);
        }
        Ok(PostingList::Plain(PlainPostingList::new(
            ScalarBuffer::from(row_ids),
            ScalarBuffer::from(frequencies),
            Some(max_score),
            None,
        )))
    }

    fn union_plain_posting_lists_with_positions(
        postings: Vec<PostingList>,
        docs: &LoadedDocLengths,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
    ) -> Result<PostingList> {
        let mut positions_by_row_id = BTreeMap::<u64, Vec<u32>>::new();
        for posting in postings {
            for (row_id, _, positions) in posting.iter() {
                let positions = positions.ok_or_else(|| {
                    Error::index("cannot union grouped phrase terms without positions".to_string())
                })?;
                positions_by_row_id
                    .entry(row_id)
                    .or_default()
                    .extend(positions);
            }
        }
        if positions_by_row_id.is_empty() {
            return Ok(PostingList::Plain(PlainPostingList::new(
                ScalarBuffer::from(Vec::<u64>::new()),
                ScalarBuffer::from(Vec::<f32>::new()),
                None,
                None,
            )));
        }

        let mut row_ids = Vec::with_capacity(positions_by_row_id.len());
        let mut frequencies = Vec::with_capacity(positions_by_row_id.len());
        let mut positions_builder = ListBuilder::new(Int32Builder::new());
        let mut max_score = 0.0_f32;
        for (row_id, mut positions) in positions_by_row_id {
            positions.sort_unstable();
            let frequency = positions.len() as u32;
            max_score = max_score.max(Self::grouped_score_upper_bound(
                score_upper_bound,
                frequency,
                docs.num_tokens_by_row_id(row_id),
                scorer,
            ));
            row_ids.push(row_id);
            frequencies.push(frequency as f32);
            for position in positions {
                positions_builder.values().append_value(position as i32);
            }
            positions_builder.append(true);
        }

        Ok(PostingList::Plain(PlainPostingList::new(
            ScalarBuffer::from(row_ids),
            ScalarBuffer::from(frequencies),
            Some(max_score),
            Some(positions_builder.finish()),
        )))
    }

    fn union_compressed_posting_lists(
        postings: Vec<PostingList>,
        docs: &LoadedDocLengths,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
    ) -> Result<PostingList> {
        let block_size = postings
            .iter()
            .find_map(|posting| match posting {
                PostingList::Compressed(posting) => Some(posting.block_size),
                PostingList::Plain(_) => None,
            })
            .unwrap_or(LEGACY_BLOCK_SIZE);
        let mut freqs_by_doc_id = BTreeMap::new();
        for posting in postings {
            for (doc_id, freq, _) in posting.iter() {
                let doc_id = u32::try_from(doc_id).map_err(|_| {
                    Error::index(format!(
                        "compressed posting doc id {} exceeds u32::MAX",
                        doc_id
                    ))
                })?;
                let entry = freqs_by_doc_id.entry(doc_id).or_insert(0u32);
                *entry = entry.checked_add(freq).ok_or_else(|| {
                    Error::index(format!("posting frequency overflow for doc id {}", doc_id))
                })?;
            }
        }
        if freqs_by_doc_id.is_empty() {
            return Ok(PostingList::Plain(PlainPostingList::new(
                ScalarBuffer::from(Vec::<u64>::new()),
                ScalarBuffer::from(Vec::<f32>::new()),
                None,
                None,
            )));
        }

        let mut builder = PostingListBuilder::new_with_block_size(false, block_size);
        let mut doc_ids = Vec::with_capacity(freqs_by_doc_id.len());
        let mut frequencies = Vec::with_capacity(freqs_by_doc_id.len());
        for (doc_id, freq) in freqs_by_doc_id {
            builder.add(doc_id, PositionRecorder::Count(freq));
            doc_ids.push(doc_id);
            frequencies.push(freq);
        }
        let block_max_scores = Self::grouped_block_max_scores(
            &doc_ids,
            &frequencies,
            block_size,
            docs,
            score_upper_bound,
            scorer,
        );
        let batch = builder.to_batch(block_max_scores)?;
        let max_score = batch[MAX_SCORE_COL].as_primitive::<Float32Type>().value(0);
        let length = batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
        PostingList::from_batch(&batch, Some(max_score), Some(length))
    }

    fn union_compressed_posting_lists_with_positions(
        postings: Vec<PostingList>,
        docs: &LoadedDocLengths,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
    ) -> Result<PostingList> {
        let block_size = postings
            .iter()
            .find_map(|posting| match posting {
                PostingList::Compressed(posting) => Some(posting.block_size),
                PostingList::Plain(_) => None,
            })
            .unwrap_or(LEGACY_BLOCK_SIZE);
        let mut positions_by_doc_id = BTreeMap::<u32, Vec<u32>>::new();
        for posting in postings {
            for (doc_id, _, positions) in posting.iter() {
                let doc_id = u32::try_from(doc_id).map_err(|_| {
                    Error::index(format!(
                        "compressed posting doc id {} exceeds u32::MAX",
                        doc_id
                    ))
                })?;
                let positions = positions.ok_or_else(|| {
                    Error::index("cannot union grouped phrase terms without positions".to_string())
                })?;
                positions_by_doc_id
                    .entry(doc_id)
                    .or_default()
                    .extend(positions);
            }
        }
        if positions_by_doc_id.is_empty() {
            return Ok(PostingList::Plain(PlainPostingList::new(
                ScalarBuffer::from(Vec::<u64>::new()),
                ScalarBuffer::from(Vec::<f32>::new()),
                None,
                None,
            )));
        }

        let mut builder = PostingListBuilder::new_with_block_size(true, block_size);
        let mut doc_ids = Vec::with_capacity(positions_by_doc_id.len());
        let mut frequencies = Vec::with_capacity(positions_by_doc_id.len());
        for (doc_id, mut positions) in positions_by_doc_id {
            positions.sort_unstable();
            let frequency = positions.len() as u32;
            builder.add(doc_id, PositionRecorder::Position(positions.into()));
            doc_ids.push(doc_id);
            frequencies.push(frequency);
        }
        let block_max_scores = Self::grouped_block_max_scores(
            &doc_ids,
            &frequencies,
            block_size,
            docs,
            score_upper_bound,
            scorer,
        );
        let batch = builder.to_batch(block_max_scores)?;
        let max_score = batch[MAX_SCORE_COL].as_primitive::<Float32Type>().value(0);
        let length = batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
        PostingList::from_batch(&batch, Some(max_score), Some(length))
    }

    fn union_posting_lists(
        postings: Vec<PostingList>,
        docs: &LoadedDocLengths,
        with_positions: bool,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
    ) -> Result<PostingList> {
        let has_plain = postings
            .iter()
            .any(|posting| matches!(posting, PostingList::Plain(_)));
        let has_compressed = postings
            .iter()
            .any(|posting| matches!(posting, PostingList::Compressed(_)));
        match (has_plain, has_compressed) {
            (true, true) => Err(Error::index(
                "cannot union mixed plain and compressed posting lists".to_owned(),
            )),
            (true, false) if with_positions => Self::union_plain_posting_lists_with_positions(
                postings,
                docs,
                score_upper_bound,
                scorer,
            ),
            (true, false) => {
                Self::union_plain_posting_lists(postings, docs, score_upper_bound, scorer)
            }
            (false, true) if with_positions => Self::union_compressed_posting_lists_with_positions(
                postings,
                docs,
                score_upper_bound,
                scorer,
            ),
            (false, true) => {
                Self::union_compressed_posting_lists(postings, docs, score_upper_bound, scorer)
            }
            (false, false) => Ok(PostingList::Plain(PlainPostingList::new(
                ScalarBuffer::from(Vec::<u64>::new()),
                ScalarBuffer::from(Vec::<f32>::new()),
                None,
                None,
            ))),
        }
    }

    // search the documents that contain the query
    // return the doc info and the doc length
    // ref: https://en.wikipedia.org/wiki/Okapi_BM25
    //
    // Query weights always come from the corpus-global `impact_scorer`, so every
    // partition scores in one space and standard and compound search can share
    // one top-k threshold across partitions. Postings without stored impacts
    // also take their upper bounds from that scorer.
    pub(in super::super) async fn load_posting_lists(
        &self,
        tokens: &Tokens,
        params: &FtsSearchParams,
        operator: Operator,
        impact_scorer: &MemBM25Scorer,
        metrics: &dyn MetricsCollector,
    ) -> Result<LoadedPostings> {
        self.load_posting_lists_with_policy(
            tokens,
            params,
            operator,
            impact_scorer,
            metrics,
            PostingLoadOptions::read_ahead(),
        )
        .await
    }

    pub(in super::super) async fn load_posting_lists_with_policy(
        &self,
        tokens: &Tokens,
        params: &FtsSearchParams,
        operator: Operator,
        impact_scorer: &MemBM25Scorer,
        metrics: &dyn MetricsCollector,
        options: PostingLoadOptions,
    ) -> Result<LoadedPostings> {
        match self
            .fetch_posting_lists(tokens, params, operator, metrics, options, None, None)
            .await?
        {
            Some(fetched) => fetched.into_loaded(tokens, impact_scorer, None),
            None => Ok(LoadedPostings::empty()),
        }
    }

    /// Read the postings a query leaf needs from this partition without
    /// building iterators. Returns `None` when the partition cannot contribute.
    ///
    /// `term_ids`, when present, replaces the dictionary lookup of every final
    /// token with ids resolved earlier against this partition's dictionary.
    #[instrument(name = "load_posting_lists", level = "debug", skip_all)]
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn fetch_posting_lists(
        &self,
        tokens: &Tokens,
        params: &FtsSearchParams,
        operator: Operator,
        metrics: &dyn MetricsCollector,
        options: PostingLoadOptions,
        term_ids: Option<PartitionTermIds<'_>>,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<Option<FetchedPostings>> {
        let PostingLoadOptions {
            read_policy: requested_read_policy,
        } = options;
        let is_phrase_query = params.phrase_slop.is_some();
        let read_positions = is_phrase_query;
        let is_and_query = operator == Operator::And;
        // The caller passes final tokens after any fuzzy expansion. Query groups
        // identify alternatives that must share one posting iterator,
        // including code identifier subwords and fuzzy expansions.
        let mut token_ids = Vec::with_capacity(tokens.len());
        let mut position_matches = SmallVec::<[(u32, bool); 8]>::new();
        for index in 0..tokens.len() {
            let position = tokens.position_for_query(index, is_phrase_query);
            let token_id = match &term_ids {
                Some(term_ids) => term_ids.token_id(index),
                None => self.map(tokens.get_token(index)),
            };
            position_matches.push((position, token_id.is_some()));
            if let Some(token_id) = token_id {
                token_ids.push((token_id, index, position));
            }
        }
        let position_summary = summarize_position_matches(position_matches);
        let exact_scoring_required = position_summary.exact_scoring_required;
        if token_ids.is_empty() {
            return Ok(None);
        }
        if (is_and_query || is_phrase_query) && !position_summary.every_position_matched {
            return Ok(None);
        }

        token_ids.sort_unstable_by_key(|(token_id, _, position)| (*position, *token_id));
        token_ids.dedup_by(|lhs, rhs| lhs.0 == rhs.0 && lhs.2 == rhs.2);

        let has_expansions = token_ids.windows(2).any(|pair| pair[0].2 == pair[1].2);

        let restored_bounds = if requested_read_policy == PostingReadPolicy::CacheAwareExact {
            self.inverted_list
                .ensure_grouping_boundaries_restored()
                .await
        } else {
            None
        };
        let group_demand_counts = if requested_read_policy == PostingReadPolicy::CacheAwareExact {
            posting_group_demand_counts(
                self.inverted_list.as_ref(),
                &token_ids,
                restored_bounds.as_deref(),
            )
        } else {
            HashMap::new()
        };

        let io_parallelism = self.store.io_parallelism();
        let token_count = token_ids.len();
        let reads = token_ids
            .into_iter()
            .map(|(token_id, token_index, position)| {
                let read_policy = effective_posting_read_policy(
                    self.inverted_list.as_ref(),
                    requested_read_policy,
                    &group_demand_counts,
                    has_expansions,
                    token_id,
                    restored_bounds.as_deref(),
                );
                async move {
                    let posting = match read_policy {
                        PostingReadPolicy::ReadAhead => {
                            self.inverted_list
                                .query_posting(token_id, read_positions, metrics)
                                .await?
                        }
                        PostingReadPolicy::CacheAwareExact => {
                            self.inverted_list
                                .query_posting_with_policy(
                                    token_id,
                                    read_positions,
                                    metrics,
                                    read_policy,
                                )
                                .await?
                        }
                    };

                    Result::Ok((token_id, token_index, position, posting))
                }
            });
        // A leaf usually reads a handful of postings; joining them directly
        // avoids a stream task allocation per read. Larger expansions keep the
        // store's read concurrency bound.
        let mut loaded_postings = if token_count <= io_parallelism {
            futures::future::try_join_all(reads).await?
        } else {
            stream::iter(reads)
                .buffered(io_parallelism)
                .try_collect::<Vec<_>>()
                .await?
        };

        let has_same_position = loaded_postings
            .windows(2)
            .any(|window| window[0].2 == window[1].2);
        if (is_and_query || is_phrase_query)
            && !has_same_position
            && loaded_postings
                .iter()
                .any(|(_, _, _, posting)| posting.is_empty())
        {
            return Ok(None);
        }

        if let Some(memory) = memory {
            // The joined leaf first has a complete view of its backing here.
            // The preceding source reads and decoder staging belong to the reader.
            let allocations = loaded_postings
                .iter()
                .map(|(_, _, _, posting)| posting.allocations())
                .collect::<Vec<_>>();
            let strict = index_payload_budget(self.store.as_ref()).is_some();
            let pins = memory.pin_postings(&allocations, strict)?;
            for ((_, _, _, posting), pins) in loaded_postings.iter_mut().zip(pins) {
                posting.pin_for_query(pins);
            }
        }

        // Only legacy lists are still merged up front for AND and phrase; OR
        // and compressed lists iterate each alternative separately.
        #[cfg(not(test))]
        let is_same_position_union_eager = false;
        #[cfg(test)]
        let is_same_position_union_eager = self.is_same_position_union_eager;
        let docs_for_union = if has_same_position
            && (is_and_query || is_phrase_query)
            && (is_same_position_union_eager
                || loaded_postings
                    .iter()
                    .any(|(_, _, _, posting)| matches!(posting, QueryPosting::Plain(_))))
        {
            let io_stats = metrics.io_stats().map(|s| s.recorder());
            Some(match &self.docs {
                PartitionDocumentStore::Legacy(docs) => LoadedDocLengths::Legacy(docs.clone()),
                PartitionDocumentStore::Modern(documents) => {
                    LoadedDocLengths::Modern(documents.lengths_with_io_stats(io_stats).await?)
                }
            })
        } else {
            None
        };

        Ok(Some(FetchedPostings {
            postings: loaded_postings,
            num_docs: self.docs.len(),
            is_and_query,
            is_phrase_query,
            exact_scoring_required,
            docs_for_union,
            #[cfg(test)]
            is_same_position_union_eager,
            #[cfg(test)]
            member_split_probe: self.member_split_probe.clone(),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bm25_search_legacy(
        &self,
        docs: &DocSet,
        params: &FtsSearchParams,
        operator: Operator,
        mask: &RowAddrMask,
        postings: Vec<PostingIterator>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
        search_after: Option<SearchAfterConfig<'_>>,
    ) -> Result<Vec<DocCandidate<u64>>> {
        let documents = LegacyWandDocuments::new(docs, mask);
        self.bm25_search_with_documents(
            &documents,
            params,
            operator,
            postings,
            impact_scorer,
            None,
            metrics,
            shared_threshold,
            search_after,
            false,
            &[],
            None,
            None,
        )
    }

    /// `shared_norm_addends` is used only with `impact_scorer`, and must be
    /// shared only by searches that pass the same impact scorer.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bm25_search_modern(
        &self,
        lengths: &DocLengths,
        visibility: &DocVisibility,
        params: &FtsSearchParams,
        operator: Operator,
        postings: Vec<PostingIterator>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        shared_norm_addends: SharedNormAddends,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
    ) -> Result<Vec<DocCandidate<DocId>>> {
        self.bm25_search_modern_with_search_after(
            lengths,
            visibility,
            params,
            operator,
            postings,
            impact_scorer,
            shared_norm_addends,
            metrics,
            shared_threshold,
            None,
            false,
            &[],
            None,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bm25_search_modern_with_search_after(
        &self,
        lengths: &DocLengths,
        visibility: &DocVisibility,
        params: &FtsSearchParams,
        operator: Operator,
        postings: Vec<PostingIterator>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        shared_norm_addends: SharedNormAddends,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
        search_after: Option<SearchAfterConfig<'_>>,
        monotonic_local_rank_key: bool,
        tiebreak_coordinates: &[arrow_array::UInt32Array],
        memory: Option<&FtsSearchMemory>,
        candidates: Option<&MemoryReservation>,
    ) -> Result<Vec<DocCandidate<DocId>>> {
        self.bm25_search_modern_with_search_after_pruned(
            lengths,
            visibility,
            params,
            operator,
            postings,
            impact_scorer,
            shared_norm_addends,
            metrics,
            shared_threshold,
            search_after,
            monotonic_local_rank_key,
            CursorPruningOptions::default(),
            tiebreak_coordinates,
            memory,
            candidates,
        )
        .map(|(hits, _)| hits)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bm25_search_modern_deferred_tie(
        &self,
        lengths: &DocLengths,
        params: &FtsSearchParams,
        operator: Operator,
        postings: Vec<PostingIterator>,
        postings_memory: Option<MemoryReservation>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        shared_norm_addends: SharedNormAddends,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
        deferred_tie: super::super::wand::DeferredTieConfig,
        tiebreak_coordinates: &[arrow_array::UInt32Array],
        memory: Option<&FtsSearchMemory>,
        candidates: Option<&MemoryReservation>,
    ) -> Result<(
        Vec<DocCandidate<DocId>>,
        super::super::wand::DeferredWandSummary,
    )> {
        if postings.is_empty() {
            return Ok((Vec::new(), Default::default()));
        }
        if let Some(reservation) = postings_memory.as_ref() {
            reserve_bytes(
                Some(reservation),
                super::super::wand::wand_conversion_overlap_bytes(operator, postings.len()),
            )?;
        }
        let documents = ModernWandDocuments::all(lengths);
        if let Some(scorer) = impact_scorer {
            let mut wand = Wand::new(operator, postings.into_iter(), &documents, scorer)
                .with_shared_threshold(shared_threshold)
                .with_shared_norm_addends(shared_norm_addends)
                .with_deferred_tie(deferred_tie)
                .with_tiebreak_coordinates(tiebreak_coordinates)
                .with_memory_handoff(memory, candidates, postings_memory)?;
            let hits = wand.search(params, metrics)?;
            let summary = wand.take_deferred_summary();
            Ok((hits, summary))
        } else {
            let scorer = IndexBM25Scorer::new(std::iter::once(self));
            let mut wand = Wand::new(operator, postings.into_iter(), &documents, scorer)
                .with_shared_threshold(shared_threshold)
                .with_deferred_tie(deferred_tie)
                .with_tiebreak_coordinates(tiebreak_coordinates)
                .with_memory_handoff(memory, candidates, postings_memory)?;
            let hits = wand.search(params, metrics)?;
            let summary = wand.take_deferred_summary();
            Ok((hits, summary))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bm25_search_modern_with_search_after_pruned(
        &self,
        lengths: &DocLengths,
        visibility: &DocVisibility,
        params: &FtsSearchParams,
        operator: Operator,
        postings: Vec<PostingIterator>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        shared_norm_addends: SharedNormAddends,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
        search_after: Option<SearchAfterConfig<'_>>,
        monotonic_local_rank_key: bool,
        cursor_pruning: CursorPruningOptions,
        tiebreak_coordinates: &[arrow_array::UInt32Array],
        memory: Option<&FtsSearchMemory>,
        candidates: Option<&MemoryReservation>,
    ) -> Result<(Vec<DocCandidate<DocId>>, bool)> {
        if visibility.is_all() {
            let documents = ModernWandDocuments::all(lengths);
            self.bm25_search_with_documents_pruned(
                &documents,
                params,
                operator,
                postings,
                impact_scorer,
                Some(shared_norm_addends),
                metrics,
                shared_threshold,
                search_after,
                monotonic_local_rank_key,
                cursor_pruning,
                tiebreak_coordinates,
                memory,
                candidates,
            )
        } else {
            let documents = ModernWandDocuments::filtered(lengths, visibility);
            self.bm25_search_with_documents_pruned(
                &documents,
                params,
                operator,
                postings,
                impact_scorer,
                Some(shared_norm_addends),
                metrics,
                shared_threshold,
                search_after,
                monotonic_local_rank_key,
                cursor_pruning,
                tiebreak_coordinates,
                memory,
                candidates,
            )
        }
    }

    #[instrument(level = "debug", skip_all)]
    #[allow(clippy::too_many_arguments)]
    fn bm25_search_with_documents<D: WandDocuments>(
        &self,
        documents: &D,
        params: &FtsSearchParams,
        operator: Operator,
        postings: Vec<PostingIterator>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        shared_norm_addends: Option<SharedNormAddends>,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
        search_after: Option<SearchAfterConfig<'_>>,
        monotonic_local_rank_key: bool,
        tiebreak_coordinates: &[arrow_array::UInt32Array],
        memory: Option<&FtsSearchMemory>,
        candidates: Option<&MemoryReservation>,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        self.bm25_search_with_documents_pruned(
            documents,
            params,
            operator,
            postings,
            impact_scorer,
            shared_norm_addends,
            metrics,
            shared_threshold,
            search_after,
            monotonic_local_rank_key,
            CursorPruningOptions::default(),
            tiebreak_coordinates,
            memory,
            candidates,
        )
        .map(|(hits, _)| hits)
    }

    #[instrument(level = "debug", skip_all)]
    #[allow(clippy::too_many_arguments)]
    fn bm25_search_with_documents_pruned<D: WandDocuments>(
        &self,
        documents: &D,
        params: &FtsSearchParams,
        operator: Operator,
        postings: Vec<PostingIterator>,
        impact_scorer: Option<Arc<MemBM25Scorer>>,
        shared_norm_addends: Option<SharedNormAddends>,
        metrics: &dyn MetricsCollector,
        shared_threshold: Arc<AtomicU32>,
        search_after: Option<SearchAfterConfig<'_>>,
        monotonic_local_rank_key: bool,
        cursor_pruning: CursorPruningOptions,
        tiebreak_coordinates: &[arrow_array::UInt32Array],
        memory: Option<&FtsSearchMemory>,
        candidates: Option<&MemoryReservation>,
    ) -> Result<(Vec<DocCandidate<D::Candidate>>, bool)> {
        if postings.is_empty() {
            return Ok((Vec::new(), false));
        }

        let postings_memory = cursor_pruning.postings_memory;
        if let Some(reservation) = postings_memory.as_ref() {
            reserve_bytes(
                Some(reservation),
                super::super::wand::wand_conversion_overlap_bytes(operator, postings.len()),
            )?;
        }

        let (hits, saturated) = if let Some(scorer) = impact_scorer {
            let mut wand = Wand::new(operator, postings.into_iter(), documents, scorer)
                .with_shared_threshold(shared_threshold)
                .with_doc_id_range(
                    cursor_pruning.min_doc_id,
                    cursor_pruning.max_doc_id_exclusive,
                );
            if let Some(shared_norm_addends) = shared_norm_addends {
                wand = wand.with_shared_norm_addends(shared_norm_addends);
            }
            if let Some(search_after) = search_after {
                wand = wand.with_search_after_monotonic(search_after, monotonic_local_rank_key);
            }
            if let Some((floor, mode)) = cursor_pruning.initial_floor {
                wand = wand.with_initial_floor(floor, mode);
            }
            if let Some(shared_kth) = cursor_pruning.cursor_tie_kth_row_addr {
                wand = wand.with_cursor_tie_pruning(
                    shared_kth,
                    cursor_pruning.strict_prefix_of_cursor,
                    cursor_pruning.partition_min_row_addr,
                );
            }
            let mut wand = wand
                .with_tiebreak_coordinates(tiebreak_coordinates)
                .with_memory_handoff(memory, candidates, postings_memory)?;
            let hits = wand.search(params, metrics)?;
            (hits, wand.local_cursor_tier_saturated())
        } else {
            let scorer = IndexBM25Scorer::new(std::iter::once(self));
            let mut wand = Wand::new(operator, postings.into_iter(), documents, scorer)
                .with_shared_threshold(shared_threshold)
                .with_doc_id_range(
                    cursor_pruning.min_doc_id,
                    cursor_pruning.max_doc_id_exclusive,
                );
            if let Some(search_after) = search_after {
                wand = wand.with_search_after_monotonic(search_after, monotonic_local_rank_key);
            }
            if let Some((floor, mode)) = cursor_pruning.initial_floor {
                wand = wand.with_initial_floor(floor, mode);
            }
            if let Some(shared_kth) = cursor_pruning.cursor_tie_kth_row_addr {
                wand = wand.with_cursor_tie_pruning(
                    shared_kth,
                    cursor_pruning.strict_prefix_of_cursor,
                    cursor_pruning.partition_min_row_addr,
                );
            }
            let mut wand = wand
                .with_tiebreak_coordinates(tiebreak_coordinates)
                .with_memory_handoff(memory, candidates, postings_memory)?;
            let hits = wand.search(params, metrics)?;
            (hits, wand.local_cursor_tier_saturated())
        };
        Ok((hits, saturated))
    }

    pub(in crate::scalar::inverted) fn remap_format(
        &self,
        segment_format: InvertedListFormatVersion,
        segment_block_size: usize,
    ) -> Result<InvertedListFormatVersion> {
        // Old distributed builds could copy partitions with different physical formats.
        // Remap rewrites each independently and can preserve its encoding.
        if self.inverted_list.posting_tail_codec() == segment_format.posting_tail_codec()
            && self.inverted_list.block_size() == segment_block_size
        {
            Ok(segment_format)
        } else {
            self.inverted_list.reader.format_version()
        }
    }

    /// Load this partition into a builder using the source posting file's format.
    /// Use [`Self::into_builder_for_format`] to select a target format explicitly.
    #[deprecated(note = "use into_builder_for_format(format_version)")]
    pub async fn into_builder(self) -> Result<InnerBuilder> {
        let source_format = self.inverted_list.reader.format_version()?;
        self.into_builder_for_format(source_format).await
    }

    /// Load this partition into a builder using a target posting format compatible
    /// with its encoded postings.
    ///
    /// # Errors
    ///
    /// Returns an error if the target format does not support the partition's
    /// block size or requires a different posting tail codec. For example,
    /// a V1 partition cannot be rewritten as V2 because their tail codecs differ.
    pub async fn into_builder_for_format(
        self,
        format_version: InvertedListFormatVersion,
    ) -> Result<InnerBuilder> {
        Ok(self
            .into_builder_chunked(format_version, None, None, None)
            .await?
            .0)
    }

    pub(in crate::scalar::inverted) async fn into_builder_for_format_with_budget(
        self,
        format_version: InvertedListFormatVersion,
        strict_budget_bytes: Option<usize>,
    ) -> Result<InnerBuilder> {
        Ok(self
            .into_builder_chunked(format_version, None, None, strict_budget_bytes)
            .await?
            .0)
    }

    async fn into_builder_chunked(
        self,
        format_version: InvertedListFormatVersion,
        chunk_tokens_override: Option<usize>,
        max_list_children_override: Option<u64>,
        strict_budget_bytes: Option<usize>,
    ) -> Result<(InnerBuilder, usize)> {
        // Legacy per-document positions require singleton reads to protect Arrow's
        // List<i32> offsets. Cap overlap so remote latency is hidden without
        // multiplying retained decoded posting buffers by the store's full limit.
        const MAX_LEGACY_POSITION_MERGE_CONCURRENCY: usize = 8;

        let legacy_position_concurrency = self
            .store
            .io_parallelism()
            .clamp(1, MAX_LEGACY_POSITION_MERGE_CONCURRENCY);
        let block_size = self.inverted_list.block_size();
        validate_format_version_block_size(format_version, block_size)?;
        // Each posting list retains its source codec when converted back to a builder.
        let source_codec = self.inverted_list.posting_tail_codec();
        let target_codec = format_version.posting_tail_codec();
        if source_codec != target_codec {
            return Err(Error::index(format!(
                "cannot rewrite FTS partition {}: incompatible posting tail codec {source_codec:?}; target format {format_version:?} requires {target_codec:?}",
                self.id
            )));
        }
        if let Some(budget) = strict_budget_bytes {
            let tokens_old = self.tokens.deep_size_of();
            let est_dict = self
                .tokens
                .total_token_bytes()
                .saturating_add(self.tokens.len().saturating_mul(40));
            let (est_docs, doc_row_bytes) = self.docs.estimated_docset_load_bytes();
            let est_doc_load_peak = est_docs
                .saturating_mul(doc_row_bytes)
                .saturating_mul(2)
                .saturating_add(est_docs.saturating_mul(32));
            let est_postings_vec = self
                .inverted_list
                .len()
                .saturating_mul(std::mem::size_of::<PostingListBuilder>());
            let pre_load_peak = tokens_old
                .saturating_add(est_dict)
                .saturating_add(est_doc_load_peak)
                .saturating_add(self.inverted_list.deep_size_of())
                .saturating_add(est_postings_vec);
            if pre_load_peak > budget {
                return Err(remap_budget::refusal(format!(
                    "FTS legacy partition {} pre-load decode estimate ({pre_load_peak} bytes) \
                     exceeds strict budget {budget} bytes",
                    self.id
                )));
            }
        }

        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            self.id,
            self.inverted_list.has_positions(),
            self.token_set_format,
            format_version,
            block_size,
        );
        builder.tokens = TokenDictionary::try_from_token_set(Arc::unwrap_or_clone(self.tokens))?;
        builder.docs = self.docs.load_build_docset().await?;
        // Rewrites keep the source segment's `index_version`, so they must keep
        // the identity column it was read under.
        let identity_column = builder.docs.identity_column;
        builder = builder.with_identity_column(identity_column);

        // Under a strict memory budget, never overlap up to 8 un-admitted
        // positional chunk reads concurrently; serialize chunk reads and verify
        // every chunk against the remaining budget before reading.
        let legacy_position_concurrency = if strict_budget_bytes.is_some() {
            1
        } else {
            legacy_position_concurrency
        };
        let metadata_and_state_overhead = self.inverted_list.len().saturating_mul(40);
        let initial_live_bytes = builder
            .tokens
            .memory_size()
            .saturating_add(builder.docs.deep_size_of())
            .saturating_add(self.inverted_list.deep_size_of())
            .saturating_add(
                self.inverted_list
                    .len()
                    .saturating_mul(std::mem::size_of::<PostingListBuilder>()),
            )
            .saturating_add(metadata_and_state_overhead);
        let strict_chunk_budget = if let Some(budget) = strict_budget_bytes {
            if initial_live_bytes > budget {
                return Err(remap_budget::refusal(format!(
                    "FTS legacy partition {} decode baseline ({initial_live_bytes} bytes) \
                     exceeds strict budget {budget} bytes",
                    self.id
                )));
            }
            let Some(posting_file_bytes) = self.inverted_list.reader.file_size_bytes() else {
                return Err(remap_budget::refusal(format!(
                    "FTS legacy partition {} posting file size unavailable under strict budget \
                     {budget} bytes",
                    self.id
                )));
            };
            let effective_posting_bytes =
                match crate::scalar::lance_format::opened_index_file_uncompressed_bound_bytes(
                    self.store.as_ref(),
                    &posting_file_path(self.id),
                ) {
                    Some(None) => {
                        return Err(remap_budget::refusal(format!(
                            "FTS legacy partition {} posting file uses unbounded compression \
                             under strict budget {budget} bytes",
                            self.id
                        )));
                    }
                    Some(Some(bound)) => posting_file_bytes.max(bound),
                    None => posting_file_bytes,
                };
            let worst_case_chunk_read =
                usize::try_from(effective_posting_bytes).unwrap_or(usize::MAX);
            Some((budget, initial_live_bytes, worst_case_chunk_read))
        } else {
            None
        };

        builder
            .posting_lists
            .reserve_exact(self.inverted_list.len());
        let effective_chunk_tokens = chunk_tokens_override.or_else(|| {
            let target =
                crate::scalar::inverted::builder::constrained_posting_read_chunk_target_bytes(
                    lance_core::memory::cgroup_memory_limit_bytes(),
                );
            (target < POSTING_READ_CHUNK_TARGET_BYTES).then(|| {
                posting_read_chunk_tokens_for_target(
                    self.inverted_list.len(),
                    self.inverted_list.posting_data_size_bytes(),
                    target,
                )
            })
        });
        let chunk_count = self
            .inverted_list
            .for_each_posting_list_chunked(
                self.inverted_list.has_positions(),
                effective_chunk_tokens,
                max_list_children_override,
                legacy_position_concurrency,
                strict_chunk_budget,
                |posting_list, live_bytes, remaining_chunk_bytes| {
                    let estimated_decoded = posting_list.estimated_builder_bytes();
                    if let Some(budget) = strict_budget_bytes {
                        let next = live_bytes
                            .saturating_add(remaining_chunk_bytes)
                            .saturating_add(estimated_decoded);
                        if next > budget {
                            return Err(remap_budget::refusal(format!(
                                "FTS legacy partition {} posting decode requires {next} bytes \
                                 (live={live_bytes}, chunk={remaining_chunk_bytes}, \
                                 decoded={estimated_decoded}), exceeding strict budget {budget} bytes",
                                self.id
                            )));
                        }
                    }
                    let pb = posting_list.into_builder(&builder.docs);
                    let actual_pb_bytes = usize::try_from(pb.size()).unwrap_or(usize::MAX);
                    if let Some(budget) = strict_budget_bytes {
                        let next_live = live_bytes.saturating_add(actual_pb_bytes);
                        if next_live > budget {
                            return Err(remap_budget::refusal(format!(
                                "FTS legacy partition {} accumulated decoded postings \
                                 ({next_live} bytes) exceed strict budget {budget} bytes",
                                self.id
                            )));
                        }
                    }
                    builder.posting_lists.push(pb);
                    Ok(actual_pb_bytes)
                },
            )
            .await?;
        Ok((builder, chunk_count))
    }

    /// Stream-rewrite a modern compressed partition directly to `dest_store`
    /// without materializing all `PostingListBuilder`s in memory simultaneously.
    ///
    /// Returns `Ok(None)` if `old_data_filter` removes every document in the
    /// partition. Peak memory is bounded by `DocSet + TokenSet +
    /// max(read_chunk, largest_single_token_posting) +
    /// 2 * largest_single_token_remap + write_batch + write_buffer`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) async fn stream_filter_rewrite_to(
        self,
        dest_store: &dyn IndexStore,
        partition_id: u64,
        posting_path: &str,
        token_path: &str,
        doc_path: &str,
        format_version: InvertedListFormatVersion,
        old_data_filter: Option<&crate::scalar::OldIndexDataFilter>,
        posting_batch_bytes: usize,
        posting_batch_rows: usize,
        read_chunk_target_bytes: u64,
    ) -> Result<Option<Vec<crate::scalar::IndexFile>>> {
        self.stream_filter_rewrite_to_with_budget(
            dest_store,
            partition_id,
            posting_path,
            token_path,
            doc_path,
            format_version,
            old_data_filter,
            posting_batch_bytes,
            posting_batch_rows,
            read_chunk_target_bytes,
            None,
            None,
            lance_core::memory::cgroup_memory_limit_bytes().is_some(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) async fn stream_filter_rewrite_to_with_budget(
        self,
        dest_store: &dyn IndexStore,
        partition_id: u64,
        posting_path: &str,
        token_path: &str,
        doc_path: &str,
        format_version: InvertedListFormatVersion,
        old_data_filter: Option<&crate::scalar::OldIndexDataFilter>,
        posting_batch_bytes: usize,
        posting_batch_rows: usize,
        read_chunk_target_bytes: u64,
        explicit_budget_bytes: Option<u64>,
        write_buffer_bytes: Option<u64>,
        strict_memory_limit: bool,
    ) -> Result<Option<Vec<crate::scalar::IndexFile>>> {
        if self.is_legacy() {
            return Err(Error::internal(
                "stream_filter_rewrite_to requires a modern compressed FTS partition".to_owned(),
            ));
        }
        let block_size = self.inverted_list.block_size();
        validate_format_version_block_size(format_version, block_size)?;
        let source_codec = self.inverted_list.posting_tail_codec();
        let target_codec = format_version.posting_tail_codec();
        if source_codec != target_codec {
            return Err(Error::index(format!(
                "cannot rewrite FTS partition {}: incompatible posting tail codec {source_codec:?}; target format {format_version:?} requires {target_codec:?}",
                self.id
            )));
        }

        let with_position = self.inverted_list.has_positions();
        let src_format_version = self.inverted_list.reader.format_version()?;
        let posting_format_may_expand = with_position && src_format_version != format_version;
        let can_stream = matches!(
            self.inverted_list.positions_layout,
            PositionsLayout::None | PositionsLayout::SharedStream(_)
        ) && (!with_position || format_version.uses_shared_position_stream())
            && self.inverted_list.posting_tail_codec() == format_version.posting_tail_codec()
            && self.inverted_list.block_size() == block_size;
        let tokens_resident_bytes = self.tokens.deep_size_of();
        let retained_tokens_after_drop = if Arc::strong_count(&self.tokens) > 1 {
            tokens_resident_bytes
        } else {
            0
        };
        let posting_reader_resident_bytes = self.inverted_list.deep_size_of();
        let retained_reader_after_drop = if Arc::strong_count(&self.inverted_list) > 1 {
            posting_reader_resident_bytes
        } else {
            0
        };
        let removed_tokens_bytes = self.tokens.len().saturating_mul(4);
        let target_schema = inverted_list_schema_for_version_with_block_size(
            with_position,
            format_version,
            block_size,
        );
        let physical_posting_cols = 4usize
            + usize::from(target_schema.field_with_name(IMPACT_COL).is_ok()) * 2
            + usize::from(with_position) * 3;
        let writer_retained_bytes = write_buffer_bytes
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or_else(|| physical_posting_cols.saturating_mul(8 << 20));
        let raw_budget = explicit_budget_bytes
            .and_then(|b| usize::try_from(b).ok())
            .or_else(|| {
                lance_core::memory::cgroup_memory_limit_bytes().map(|limit| (limit / 2) as usize)
            })
            .unwrap_or(usize::MAX);
        let write_queue_size = 1usize;
        let compute_stream_pipeline =
            |chunk_b: usize, b_bytes: usize, b_rows: usize, max_tok: usize| -> usize {
                let chunk_tokens = self.tokens.len().min(max_tok);
                let chunk_token_overhead = chunk_tokens
                    .saturating_mul(posting_remap::STREAM_CHUNK_PER_TOKEN_OVERHEAD_BYTES);
                let read_window = chunk_b
                    .saturating_mul(2)
                    .saturating_add(chunk_token_overhead)
                    .saturating_add(posting_remap::chunk_planner_window_bytes(
                        self.tokens.len(),
                        max_tok,
                    ));
                let max_batch_footprint = b_bytes
                    .saturating_add(b_rows.saturating_mul(64))
                    .saturating_mul(2);
                let pipeline = max_batch_footprint.saturating_mul(write_queue_size + 2);
                read_window.saturating_add(pipeline)
            };

        // `LegacyPerDoc` loads per-token metadata (`offsets`/`max_scores`/`lengths`),
        // clones it into `ChunkBuildState`, and builds `chunk_ranges` (~32–40 B/token).
        let legacy_metadata_bytes = if can_stream {
            0
        } else {
            self.tokens.len().saturating_mul(48)
        };

        // Pre-load strict memory admission: reject irreducible partitions
        // BEFORE reading `docs.lance` so even huge document sets cannot spike
        // RSS past the caller's strict memory limit.
        if strict_memory_limit {
            let (est_num_docs, doc_row_bytes) = self.docs.estimated_docset_load_bytes();
            let est_docs_resident = est_num_docs.saturating_mul(doc_row_bytes);
            let est_docs_chunk = est_num_docs.min(65_536).saturating_mul(doc_row_bytes);
            let est_removed_docs = if old_data_filter.is_some() {
                est_num_docs.saturating_mul(4)
            } else {
                0
            };
            let min_pipeline = if can_stream {
                compute_stream_pipeline(16 << 10, 32 << 10, 64, 256)
            } else {
                legacy_metadata_bytes
            };
            let pre_load_required = est_docs_resident
                .saturating_add(est_docs_chunk)
                .saturating_add(est_removed_docs)
                .saturating_add(tokens_resident_bytes)
                .saturating_add(posting_reader_resident_bytes)
                .saturating_add(removed_tokens_bytes)
                .saturating_add(writer_retained_bytes)
                .saturating_add(min_pipeline);
            if pre_load_required > raw_budget {
                return Err(Error::backpressure(format!(
                    "FTS filtered rewrite for partition {} estimated pre-load footprint {} bytes \
                     (docs={}, chunk={}, removed_docs={}, tokens={}, writer_retained={}, min_pipeline={}) \
                     exceeds strict budget {} bytes",
                    self.id,
                    pre_load_required,
                    est_docs_resident,
                    est_docs_chunk,
                    est_removed_docs,
                    tokens_resident_bytes + removed_tokens_bytes,
                    writer_retained_bytes,
                    min_pipeline,
                    raw_budget
                )));
            }
        }

        let mut docs = self.docs.load_build_docset_for_filter().await?;
        let removed = if let Some(filter) = old_data_filter {
            docs.retain_in_place(|row_id| match filter {
                crate::scalar::OldIndexDataFilter::Fragments { to_keep, .. } => {
                    to_keep.contains((row_id >> 32) as u32)
                }
                crate::scalar::OldIndexDataFilter::RowIds(valid_row_ids) => {
                    valid_row_ids.contains(row_id)
                }
                crate::scalar::OldIndexDataFilter::RowAddresses {
                    to_keep,
                    deleted_rows,
                    ..
                } => {
                    to_keep.contains(
                        lance_core::utils::address::RowAddress::from(row_id).fragment_id(),
                    ) && !deleted_rows.contains(row_id)
                }
            })
        } else {
            Vec::new()
        };
        if docs.is_empty() {
            return Ok(None);
        }

        let orig_num_docs = u32::try_from(docs.len() + removed.len()).map_err(|_| {
            Error::index("FTS partition document count exceeds u32 range".to_owned())
        })?;
        let docs_resident_bytes = docs.deep_size_of();
        let removed_docs_bytes = removed.capacity().saturating_mul(4);
        let (_, doc_row_bytes) = self.docs.estimated_docset_load_bytes();
        let mut posting_dest_store = dest_store.clone_arc();
        let mut token_dest_store = dest_store.clone_arc();
        let mut doc_dest_store = dest_store.clone_arc();
        let mut posting_upload_bound = 0usize;
        let mut initial_legacy_upload_cap = 0usize;
        if strict_memory_limit {
            let mut posting_size = self.inverted_list.reader.file_size_bytes();
            let mut token_size = None;
            let need_remote_upload_sizes =
                !crate::scalar::lance_format::index_file_write_uses_local_writer(dest_store);
            if posting_size.is_none() && (need_remote_upload_sizes || !can_stream) {
                let files = self.store.list_files_with_sizes().await?;
                let sizes: HashMap<String, u64> =
                    files.into_iter().map(|f| (f.path, f.size_bytes)).collect();
                posting_size = sizes.get(&posting_file_path(self.id)).copied();
                token_size = sizes.get(&token_file_path(self.id)).copied();
            }
            let posting_src = posting_file_path(self.id);
            let token_src = token_file_path(self.id);
            let doc_src = doc_file_path(self.id);
            let posting_reader_raw = self.inverted_list.reader.get().await?;
            let posting_file_may_expand =
                crate::scalar::lance_format::index_file_rewrite_may_expand_encoding(
                    self.store.as_ref(),
                    &posting_src,
                    Some(posting_reader_raw.as_ref()),
                    dest_store,
                );
            let posting_format_may_expand = posting_format_may_expand || posting_file_may_expand;
            let token_format_may_expand =
                crate::scalar::lance_format::index_file_rewrite_may_expand_encoding(
                    self.store.as_ref(),
                    &token_src,
                    None,
                    dest_store,
                ) || (crate::scalar::lance_format::opened_index_file_version(
                    self.store.as_ref(),
                    &token_src,
                )
                .is_none()
                    && posting_file_may_expand);
            let doc_format_may_expand =
                crate::scalar::lance_format::index_file_rewrite_may_expand_encoding(
                    self.store.as_ref(),
                    &doc_src,
                    None,
                    dest_store,
                ) || (crate::scalar::lance_format::opened_index_file_version(
                    self.store.as_ref(),
                    &doc_src,
                )
                .is_none()
                    && posting_file_may_expand);
            let (selected_posting_store, p_up) =
                crate::scalar::lance_format::select_rewrite_upload_store_and_bound(
                    self.store.as_ref(),
                    &posting_src,
                    Some(posting_reader_raw.as_ref()),
                    dest_store,
                    posting_size,
                    posting_format_may_expand,
                );
            posting_dest_store = selected_posting_store;
            posting_upload_bound = p_up;
            let (_, token_upload_bound) =
                crate::scalar::lance_format::select_rewrite_upload_store_and_bound(
                    self.store.as_ref(),
                    &token_src,
                    None,
                    dest_store,
                    token_size.or(Some(tokens_resident_bytes as u64)),
                    token_format_may_expand,
                );
            let (_, doc_upload_bound) =
                crate::scalar::inverted::builder::select_doc_write_store_and_upload_bound(
                    dest_store,
                    &docs,
                    None,
                    doc_row_bytes,
                    &[],
                    None,
                    doc_format_may_expand,
                );
            let remapped_token_batch_bytes = self
                .tokens
                .estimated_remapped_batch_bytes(self.token_set_format);
            let fst_rebuild_workspace_bytes =
                if self.token_set_format == TokenSetFormat::Fst && old_data_filter.is_some() {
                    fst_builder_workspace_bytes(self.tokens.len(), self.tokens.total_token_bytes())
                } else {
                    0
                };
            let token_phase_non_upload = docs_resident_bytes
                .saturating_add(tokens_resident_bytes)
                .saturating_add(retained_reader_after_drop)
                .saturating_add(fst_rebuild_workspace_bytes)
                .saturating_add(remapped_token_batch_bytes)
                .saturating_add(writer_retained_bytes);
            let token_phase_peak = token_phase_non_upload.saturating_add(token_upload_bound);
            let doc_write_batch_bytes =
                crate::scalar::inverted::builder::estimate_doc_write_batch_bytes(
                    dest_store,
                    &docs,
                    doc_row_bytes,
                );
            let doc_phase_non_upload = docs_resident_bytes
                .saturating_add(retained_tokens_after_drop)
                .saturating_add(retained_reader_after_drop)
                .saturating_add(doc_write_batch_bytes)
                .saturating_add(writer_retained_bytes);
            let doc_phase_peak = doc_phase_non_upload.saturating_add(doc_upload_bound);
            let post_posting_peak = token_phase_peak.max(doc_phase_peak);
            let Some(token_upload_cap) = crate::scalar::lance_format::exclusive_runtime_upload_cap(
                dest_store,
                token_upload_bound,
                raw_budget.saturating_sub(token_phase_non_upload),
            ) else {
                return Err(Error::backpressure(format!(
                    "FTS filtered rewrite for partition {} post-posting write requires \
                     {post_posting_peak} bytes (token_batch={remapped_token_batch_bytes}, \
                     token_upload={token_upload_bound}, doc_upload={doc_upload_bound}), \
                     exceeding strict budget {raw_budget} bytes",
                    self.id
                )));
            };
            let Some(doc_upload_cap) = crate::scalar::lance_format::exclusive_runtime_upload_cap(
                dest_store,
                doc_upload_bound,
                raw_budget.saturating_sub(doc_phase_non_upload),
            ) else {
                return Err(Error::backpressure(format!(
                    "FTS filtered rewrite for partition {} post-posting write requires \
                     {post_posting_peak} bytes (token_batch={remapped_token_batch_bytes}, \
                     token_upload={token_upload_bound}, doc_upload={doc_upload_bound}), \
                     exceeding strict budget {raw_budget} bytes",
                    self.id
                )));
            };
            token_dest_store = crate::scalar::lance_format::index_store_with_upload_memory_cap(
                dest_store,
                token_upload_cap,
            );
            doc_dest_store = crate::scalar::lance_format::index_store_with_upload_memory_cap(
                dest_store,
                doc_upload_cap,
            );
            if !can_stream {
                // `LegacyPerDoc` / V1 reads and decodes an entire token's posting
                // + position payload in one `read_range` before per-token sizes
                // can be inspected. Bound the worst-case single-token workspace
                // using the source posting file size up front before loading
                // metadata or calling `build_chunk_postings`.
                let Some(posting_file_bytes) = posting_size else {
                    return Err(Error::backpressure(format!(
                        "FTS filtered rewrite for legacy partition {} posting file size \
                         unavailable under strict budget {raw_budget} bytes",
                        self.id
                    )));
                };
                let legacy_posting_workspace = usize::try_from(posting_file_bytes)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(if with_position { 4 } else { 2 });
                let non_stream_non_upload = docs_resident_bytes
                    .saturating_add(removed_docs_bytes)
                    .saturating_add(tokens_resident_bytes)
                    .saturating_add(posting_reader_resident_bytes)
                    .saturating_add(removed_tokens_bytes)
                    .saturating_add(writer_retained_bytes)
                    .saturating_add(legacy_metadata_bytes)
                    .saturating_add(legacy_posting_workspace);
                let non_stream_posting_peak =
                    non_stream_non_upload.saturating_add(posting_upload_bound);
                let Some(cap) = crate::scalar::lance_format::exclusive_runtime_upload_cap(
                    dest_store,
                    posting_upload_bound,
                    raw_budget.saturating_sub(non_stream_non_upload),
                ) else {
                    return Err(Error::backpressure(format!(
                        "FTS filtered rewrite for partition {} posting write requires \
                         {non_stream_posting_peak} bytes (posting_upload={posting_upload_bound}, \
                         legacy_metadata={legacy_metadata_bytes}, \
                         legacy_posting_workspace={legacy_posting_workspace}), \
                         exceeding strict budget {raw_budget} bytes",
                        self.id
                    )));
                };
                initial_legacy_upload_cap = cap.min(posting_upload_bound);
            }
        }
        let (posting_file, removed_token_ids) = if can_stream {
            let fixed_resident_bytes = docs_resident_bytes
                .saturating_add(removed_docs_bytes)
                .saturating_add(tokens_resident_bytes)
                .saturating_add(posting_reader_resident_bytes)
                .saturating_add(removed_tokens_bytes)
                .saturating_add(writer_retained_bytes)
                .saturating_add(posting_upload_bound);
            let budget = raw_budget.saturating_sub(fixed_resident_bytes);

            let target_chunk_bytes = usize::try_from(read_chunk_target_bytes)
                .unwrap_or(POSTING_READ_CHUNK_TARGET_BYTES as usize)
                .max(16 << 10);
            let batch_bytes = posting_batch_bytes.max(1);
            let batch_rows = posting_batch_rows.max(1);
            let max_chunk_tokens = POSTING_READ_MAX_CHUNK_TOKENS.min(self.tokens.len().max(256));

            let shrink_stream_pipeline = |target_budget: usize,
                                          mut chunk_b: usize,
                                          mut batch_b: usize,
                                          mut batch_r: usize,
                                          mut max_toks: usize|
             -> (usize, usize, usize, usize, usize) {
                let mut pipe = compute_stream_pipeline(chunk_b, batch_b, batch_r, max_toks);
                if pipe > target_budget {
                    while pipe > target_budget && chunk_b > (16 << 10) {
                        chunk_b = (chunk_b / 2).max(16 << 10);
                        pipe = compute_stream_pipeline(chunk_b, batch_b, batch_r, max_toks);
                    }
                    while pipe > target_budget && batch_b > (32 << 10) {
                        batch_b = (batch_b / 2).max(32 << 10);
                        pipe = compute_stream_pipeline(chunk_b, batch_b, batch_r, max_toks);
                    }
                    while pipe > target_budget && max_toks > 256 {
                        max_toks = (max_toks / 2).max(256);
                        pipe = compute_stream_pipeline(chunk_b, batch_b, batch_r, max_toks);
                    }
                    while pipe > target_budget && batch_r > 64 {
                        batch_r = (batch_r / 2).max(64);
                        pipe = compute_stream_pipeline(chunk_b, batch_b, batch_r, max_toks);
                    }
                }
                (chunk_b, batch_b, batch_r, max_toks, pipe)
            };

            let (
                mut target_chunk_bytes,
                mut batch_bytes,
                mut batch_rows,
                mut max_chunk_tokens,
                pipeline_bytes,
            ) = shrink_stream_pipeline(
                budget,
                target_chunk_bytes,
                batch_bytes,
                batch_rows,
                max_chunk_tokens,
            );
            let stream_fixed_base = fixed_resident_bytes.saturating_sub(posting_upload_bound);
            let stream_non_upload_base = stream_fixed_base.saturating_add(pipeline_bytes);
            let mut max_stream_upload_cap = if strict_memory_limit {
                let Some(cap) = crate::scalar::lance_format::exclusive_runtime_upload_cap(
                    dest_store,
                    posting_upload_bound,
                    raw_budget.saturating_sub(stream_non_upload_base),
                ) else {
                    return Err(Error::backpressure(format!(
                        "FTS filtered rewrite for partition {} requires {} bytes \
                         (resident={}, writer_retained={}, pipeline={}), exceeding strict budget {} bytes",
                        self.id,
                        fixed_resident_bytes.saturating_add(pipeline_bytes),
                        docs_resident_bytes
                            + tokens_resident_bytes
                            + removed_docs_bytes
                            + removed_tokens_bytes,
                        writer_retained_bytes,
                        pipeline_bytes,
                        raw_budget
                    )));
                };
                cap
            } else {
                posting_upload_bound
            };
            let growing_cloud = strict_memory_limit
                && crate::scalar::lance_format::index_file_write_uses_growing_cloud_parts(
                    dest_store,
                );
            let max_reclaimable_stream_upload_cap = if growing_cloud {
                crate::scalar::lance_format::exclusive_runtime_upload_cap(
                    dest_store,
                    posting_upload_bound,
                    raw_budget.saturating_sub(stream_fixed_base),
                )
                .unwrap_or(max_stream_upload_cap)
            } else {
                max_stream_upload_cap
            };
            let mut effective_posting_upload_cap =
                if growing_cloud && posting_upload_bound > max_stream_upload_cap {
                    posting_upload_bound
                        .min(lance_io::object_writer::initial_upload_size().max(1))
                        .min(max_stream_upload_cap)
                } else {
                    posting_upload_bound.min(max_stream_upload_cap)
                };
            let docs_arc = Arc::new(docs);
            let removed_arc = Arc::new(removed);
            let oversized_gate = Arc::new(tokio::sync::Mutex::new(()));
            let stats = loop {
                if strict_memory_limit {
                    posting_dest_store =
                        crate::scalar::lance_format::index_store_with_upload_memory_cap(
                            dest_store,
                            effective_posting_upload_cap,
                        );
                }
                let stream_oversized_budget = raw_budget.saturating_sub(
                    fixed_resident_bytes
                        .saturating_sub(posting_upload_bound)
                        .saturating_add(effective_posting_upload_cap),
                );
                let config = posting_remap::StreamRemapConfig {
                    format_version,
                    posting_batch_bytes: batch_bytes,
                    posting_batch_rows: batch_rows,
                    write_queue_size,
                    target_chunk_bytes,
                    max_chunk_tokens,
                    oversized_gate: oversized_gate.clone(),
                    oversized_headroom_bytes: 0,
                    own_pipeline_bytes: 0,
                    available_budget_bytes: stream_oversized_budget,
                    exclusive_mode: true,
                    strict_memory_limit,
                    #[cfg(test)]
                    on_oversized_entered: None,
                    #[cfg(test)]
                    on_batch_emitted: None,
                };
                match posting_remap::stream_remap_posting_file(
                    &self.inverted_list,
                    posting_dest_store.as_ref(),
                    posting_path,
                    docs_arc.clone(),
                    orig_num_docs,
                    removed_arc.clone(),
                    config,
                )
                .await
                {
                    Ok(posting_remap::StreamRemapOutcome::Completed(stats)) => break stats,
                    Ok(posting_remap::StreamRemapOutcome::NeedsExclusiveRetry) => {
                        unreachable!("exclusive_mode stream remap cannot request exclusive retry")
                    }
                    Ok(posting_remap::StreamRemapOutcome::NeedsSmallerReadChunk) => {
                        let next_chunk_bytes = if target_chunk_bytes > (32 << 10) {
                            (target_chunk_bytes / 2).max(32 << 10)
                        } else {
                            target_chunk_bytes
                        };
                        let next_chunk_tokens = if max_chunk_tokens > 256 {
                            (max_chunk_tokens / 2).max(256)
                        } else {
                            max_chunk_tokens
                        };
                        if next_chunk_bytes == target_chunk_bytes
                            && next_chunk_tokens == max_chunk_tokens
                        {
                            return Err(Error::backpressure(format!(
                                "FTS filtered rewrite for partition {} oversized token exceeds strict memory budget even at minimum read chunk",
                                self.id
                            )));
                        }
                        target_chunk_bytes = next_chunk_bytes;
                        max_chunk_tokens = next_chunk_tokens;
                    }
                    Err(err)
                        if growing_cloud
                            && crate::scalar::lance_format::is_upload_cap_backpressure(&err) =>
                    {
                        if let Some(next_cap) =
                            crate::scalar::lance_format::next_growing_cloud_upload_cap(
                                dest_store,
                                effective_posting_upload_cap,
                                max_stream_upload_cap,
                            )
                        {
                            effective_posting_upload_cap = next_cap;
                            continue;
                        }
                        // Reclaim streaming read/batch pipeline buffers by
                        // replanning against the next higher upload tier before
                        // rejecting with Backpressure.
                        if let Some(candidate_cap) =
                            crate::scalar::lance_format::next_growing_cloud_upload_cap(
                                dest_store,
                                effective_posting_upload_cap,
                                max_reclaimable_stream_upload_cap,
                            )
                        {
                            let target_pipe_budget = raw_budget
                                .saturating_sub(stream_fixed_base.saturating_add(candidate_cap));
                            let (new_chunk_b, new_batch_b, new_batch_r, new_max_toks, new_pipe) =
                                shrink_stream_pipeline(
                                    target_pipe_budget,
                                    target_chunk_bytes,
                                    batch_bytes,
                                    batch_rows,
                                    max_chunk_tokens,
                                );
                            let replan_non_upload = stream_fixed_base.saturating_add(new_pipe);
                            let replan_max_upload_cap =
                                crate::scalar::lance_format::exclusive_runtime_upload_cap(
                                    dest_store,
                                    posting_upload_bound,
                                    raw_budget.saturating_sub(replan_non_upload),
                                )
                                .unwrap_or(0);
                            let chosen_cap = if replan_non_upload.saturating_add(candidate_cap)
                                <= raw_budget
                                && candidate_cap <= replan_max_upload_cap
                            {
                                Some(candidate_cap)
                            } else {
                                crate::scalar::lance_format::next_growing_cloud_upload_cap(
                                    dest_store,
                                    effective_posting_upload_cap,
                                    replan_max_upload_cap,
                                )
                            };
                            if let Some(next_cap) = chosen_cap
                                && replan_non_upload.saturating_add(next_cap) <= raw_budget
                            {
                                target_chunk_bytes = new_chunk_b;
                                batch_bytes = new_batch_b;
                                batch_rows = new_batch_r;
                                max_chunk_tokens = new_max_toks;
                                max_stream_upload_cap = replan_max_upload_cap;
                                effective_posting_upload_cap = next_cap;
                                continue;
                            }
                        }
                        return Err(err);
                    }
                    Err(err) => return Err(err),
                }
            };
            docs = Arc::try_unwrap(docs_arc).unwrap_or_else(|arc| (*arc).clone());
            (
                stats
                    .posting_file
                    .expect("completed stream remap must return posting file"),
                stats.removed_token_ids,
            )
        } else {
            let schema = inverted_list_schema_for_version_with_block_size(
                with_position,
                format_version,
                block_size,
            );
            let pinned_v2 = self.inverted_list.ensure_v2_metadata_pinned().await?;
            let chunk_ranges = self
                .inverted_list
                .posting_read_chunk_ranges_with_byte_target_and_metadata(
                    POSTING_READ_MAX_CHUNK_TOKENS,
                    POSTING_READ_MAX_LIST_CHILDREN,
                    with_position,
                    Some(read_chunk_target_bytes),
                    pinned_v2.as_deref(),
                )?;
            let state = self
                .inverted_list
                .chunk_build_state_with_metadata(pinned_v2);

            let growing_cloud = strict_memory_limit
                && crate::scalar::lance_format::index_file_write_uses_growing_cloud_parts(
                    dest_store,
                );
            let max_cloud_cap = if growing_cloud {
                crate::scalar::lance_format::index_file_write_upload_bound_bytes(
                    dest_store,
                    Some(crate::scalar::lance_format::MAX_GROWING_MULTIPART_OBJECT_BYTES),
                )
                .max(posting_upload_bound)
            } else {
                posting_upload_bound
            };
            let legacy_fixed_without_upload = docs_resident_bytes
                .saturating_add(removed_docs_bytes)
                .saturating_add(tokens_resident_bytes)
                .saturating_add(posting_reader_resident_bytes)
                .saturating_add(removed_tokens_bytes)
                .saturating_add(writer_retained_bytes)
                .saturating_add(legacy_metadata_bytes);
            let mut legacy_posting_upload_cap = if strict_memory_limit {
                if growing_cloud && posting_upload_bound > initial_legacy_upload_cap {
                    posting_upload_bound
                        .min(lance_io::object_writer::initial_upload_size().max(1))
                        .min(initial_legacy_upload_cap)
                } else {
                    initial_legacy_upload_cap
                }
            } else {
                posting_upload_bound
            };
            let initial_batch_cap = if strict_memory_limit {
                posting_batch_rows.clamp(1, 64)
            } else {
                posting_batch_rows.max(1)
            };
            let max_removed_tokens = self.tokens.len();
            let push_removed_token = |vec: &mut Vec<u32>, token_id: u32| {
                if vec.len() == vec.capacity() {
                    let remaining = max_removed_tokens.saturating_sub(vec.len()).max(1);
                    let grow = vec.capacity().max(1024).min(remaining);
                    vec.reserve_exact(grow);
                }
                vec.push(token_id);
            };
            let (posting_file, removed_token_ids) = loop {
                if strict_memory_limit {
                    posting_dest_store =
                        crate::scalar::lance_format::index_store_with_upload_memory_cap(
                            dest_store,
                            legacy_posting_upload_cap,
                        );
                }
                // Always charge the exact active `legacy_posting_upload_cap` in
                // every downstream dynamic builder / remap / flush check so
                // upload headroom can never be double-counted.
                let legacy_fixed_resident =
                    legacy_fixed_without_upload.saturating_add(legacy_posting_upload_cap);
                let mut writer = posting_dest_store
                    .new_index_file(posting_path, schema.clone())
                    .await?;
                let mut batch_builder = PostingListBatchBuilder::new(
                    schema.clone(),
                    with_position,
                    format_version,
                    initial_batch_cap,
                );
                let mut removed_token_ids = Vec::new();
                let mut max_observed_dynamic_bytes = 0usize;
                let mut upload_cap_tripped: Option<Error> = None;
                'chunks: for &(tok_start, tok_end) in &chunk_ranges {
                    let (chunk_postings, chunk_batch_bytes) = self
                        .inverted_list
                        .build_chunk_postings_with_size(
                            tok_start,
                            tok_end,
                            with_position,
                            &state,
                            ChunkPostingMode::Merge,
                        )
                        .await?;
                    let retained_chunk_bytes = if strict_memory_limit {
                        let vec_cap = chunk_postings
                            .capacity()
                            .saturating_mul(std::mem::size_of::<(u32, PostingList)>());
                        let summed_slices = chunk_postings
                            .iter()
                            .fold(0usize, |acc, (_, pl)| acc.saturating_add(pl.deep_size_of()));
                        vec_cap.saturating_add(chunk_batch_bytes.max(summed_slices))
                    } else {
                        0
                    };
                    for (token_id, posting_list) in chunk_postings {
                        if strict_memory_limit {
                            let est_builder = posting_list.estimated_builder_bytes();
                            let base_token_peak = legacy_fixed_resident
                                .saturating_add(retained_chunk_bytes)
                                .saturating_add(est_builder);
                            if base_token_peak.saturating_add(batch_builder.allocated_bytes())
                                > raw_budget
                                && !batch_builder.is_empty()
                            {
                                let batch = batch_builder.finish()?;
                                if let Err(err) = writer.write_record_batch(batch).await {
                                    if growing_cloud
                                        && crate::scalar::lance_format::is_upload_cap_backpressure(
                                            &err,
                                        )
                                    {
                                        upload_cap_tripped = Some(err);
                                        break 'chunks;
                                    }
                                    return Err(err);
                                }
                            }
                            let dyn_bytes = retained_chunk_bytes
                                .saturating_add(est_builder)
                                .saturating_add(batch_builder.allocated_bytes());
                            max_observed_dynamic_bytes = max_observed_dynamic_bytes.max(dyn_bytes);
                            let token_builder_peak =
                                legacy_fixed_resident.saturating_add(dyn_bytes);
                            if token_builder_peak > raw_budget {
                                return Err(Error::backpressure(format!(
                                    "FTS filtered rewrite for partition {} token {token_id} requires \
                                     {token_builder_peak} bytes, exceeding strict budget {raw_budget} bytes",
                                    self.id
                                )));
                            }
                        }
                        let mut pb = posting_list.into_builder(&docs);
                        if !removed.is_empty() {
                            if strict_memory_limit {
                                let pb_size = usize::try_from(pb.size()).unwrap_or(usize::MAX);
                                let scratch = usize::try_from(pb.merge_scratch_bytes()?)
                                    .unwrap_or(usize::MAX);
                                let dyn_bytes = retained_chunk_bytes
                                    .saturating_add(batch_builder.allocated_bytes())
                                    .saturating_add(pb_size.saturating_mul(2))
                                    .saturating_add(scratch);
                                max_observed_dynamic_bytes =
                                    max_observed_dynamic_bytes.max(dyn_bytes);
                                let remap_peak = legacy_fixed_resident.saturating_add(dyn_bytes);
                                if remap_peak > raw_budget {
                                    return Err(Error::backpressure(format!(
                                        "FTS filtered rewrite for partition {} token {token_id} \
                                         posting remap requires {remap_peak} bytes, exceeding strict \
                                         budget {raw_budget} bytes",
                                        self.id
                                    )));
                                }
                            }
                            pb.remap(&removed);
                        }
                        if pb.is_empty() {
                            push_removed_token(&mut removed_token_ids, token_id);
                            continue;
                        }
                        pb.append_to_batch_with_docs(&docs, &mut batch_builder, format_version)?;
                        max_observed_dynamic_bytes = max_observed_dynamic_bytes.max(
                            retained_chunk_bytes.saturating_add(batch_builder.allocated_bytes()),
                        );
                        if batch_builder.len() >= posting_batch_rows.max(1)
                            || batch_builder.payload_bytes() >= posting_batch_bytes
                            || (strict_memory_limit
                                && legacy_fixed_resident
                                    .saturating_add(batch_builder.allocated_bytes())
                                    >= raw_budget)
                        {
                            let batch = batch_builder.finish()?;
                            if let Err(err) = writer.write_record_batch(batch).await {
                                if growing_cloud
                                    && crate::scalar::lance_format::is_upload_cap_backpressure(&err)
                                {
                                    upload_cap_tripped = Some(err);
                                    break 'chunks;
                                }
                                return Err(err);
                            }
                        }
                    }
                }
                if upload_cap_tripped.is_none() && !batch_builder.is_empty() {
                    let batch = batch_builder.finish()?;
                    if let Err(err) = writer.write_record_batch(batch).await {
                        if growing_cloud
                            && crate::scalar::lance_format::is_upload_cap_backpressure(&err)
                        {
                            upload_cap_tripped = Some(err);
                        } else {
                            return Err(err);
                        }
                    }
                }
                if upload_cap_tripped.is_none() {
                    match writer.finish().await {
                        Ok(posting_file) => {
                            drop(batch_builder);
                            break (posting_file, removed_token_ids);
                        }
                        Err(err)
                            if growing_cloud
                                && crate::scalar::lance_format::is_upload_cap_backpressure(
                                    &err,
                                ) =>
                        {
                            upload_cap_tripped = Some(err);
                        }
                        Err(err) => return Err(err),
                    }
                }
                let err = upload_cap_tripped.expect("upload cap trip must carry error");
                drop(writer);
                drop(batch_builder);
                let max_available_cap = raw_budget
                    .saturating_sub(
                        legacy_fixed_without_upload.saturating_add(max_observed_dynamic_bytes),
                    )
                    .min(max_cloud_cap);
                if let Some(next_cap) = crate::scalar::lance_format::next_growing_cloud_upload_cap(
                    dest_store,
                    legacy_posting_upload_cap,
                    max_available_cap,
                ) {
                    legacy_posting_upload_cap = next_cap;
                    continue;
                }
                return Err(err);
            };
            drop(removed);
            (posting_file, removed_token_ids)
        };
        drop(self.inverted_list);

        let token_set_format = self.token_set_format;
        let tokens = self.tokens;
        let max_token_batch_bytes = if strict_memory_limit {
            let removed_ids_bytes = removed_token_ids
                .capacity()
                .saturating_mul(std::mem::size_of::<u32>());
            let rank_scratch_bytes =
                TokenSet::remapped_rank_scratch_bytes(removed_token_ids.len(), tokens.len());
            let fst_workspace_bytes =
                if token_set_format == TokenSetFormat::Fst && !removed_token_ids.is_empty() {
                    fst_builder_workspace_bytes(tokens.len(), tokens.total_token_bytes())
                } else {
                    0
                };
            let build_fixed = docs_resident_bytes
                .saturating_add(tokens_resident_bytes)
                .saturating_add(retained_reader_after_drop)
                .saturating_add(removed_ids_bytes)
                .saturating_add(rank_scratch_bytes)
                .saturating_add(fst_workspace_bytes);
            if build_fixed > raw_budget {
                return Err(Error::backpressure(format!(
                    "FTS filtered rewrite for partition {} token rebuild working set requires \
                     {build_fixed} bytes (docs={docs_resident_bytes}, \
                     tokens={tokens_resident_bytes}, removed_ids={removed_ids_bytes}, \
                     rank_scratch={rank_scratch_bytes}), exceeding strict budget \
                     {raw_budget} bytes",
                    self.id
                )));
            }
            Some(raw_budget - build_fixed)
        } else {
            None
        };
        let token_batch = lance_core::utils::tokio::spawn_cpu(move || {
            tokens.to_remapped_batch_with_budget(
                &removed_token_ids,
                token_set_format,
                max_token_batch_bytes,
            )
        })
        .await?;
        if strict_memory_limit {
            let actual_batch_bytes = token_batch.get_array_memory_size();
            let framed_token_bytes = (actual_batch_bytes as u64).saturating_add(
                crate::scalar::lance_format::lance_file_framing_overhead_bytes(
                    actual_batch_bytes as u64,
                    token_batch.num_rows() as u64,
                    token_batch.num_columns(),
                ),
            );
            let actual_token_upload_bound =
                crate::scalar::lance_format::index_file_write_upload_bound_bytes(
                    dest_store,
                    Some(framed_token_bytes),
                );
            let actual_token_non_upload = docs_resident_bytes
                .saturating_add(retained_tokens_after_drop)
                .saturating_add(retained_reader_after_drop)
                .saturating_add(actual_batch_bytes)
                .saturating_add(writer_retained_bytes);
            let actual_token_write_peak =
                actual_token_non_upload.saturating_add(actual_token_upload_bound);
            let Some(actual_token_upload_cap) =
                crate::scalar::lance_format::exclusive_runtime_upload_cap(
                    dest_store,
                    actual_token_upload_bound,
                    raw_budget.saturating_sub(actual_token_non_upload),
                )
            else {
                return Err(Error::backpressure(format!(
                    "FTS filtered rewrite for partition {} rebuilt token write requires \
                     {actual_token_write_peak} bytes (batch={actual_batch_bytes}, \
                     upload={actual_token_upload_bound}), exceeding strict budget \
                     {raw_budget} bytes",
                    self.id
                )));
            };
            token_dest_store = crate::scalar::lance_format::index_store_with_upload_memory_cap(
                dest_store,
                actual_token_upload_cap,
            );
        }
        let mut token_writer = token_dest_store
            .new_index_file(token_path, token_batch.schema())
            .await?;
        token_writer.write_record_batch(token_batch).await?;
        let token_file = token_writer.finish().await?;
        drop(token_writer);

        let doc_file = InnerBuilder::write_docs_inner(
            partition_id,
            docs.identity_column(),
            doc_dest_store.as_ref(),
            &docs,
            doc_path,
            None,
            None,
        )
        .await?;

        Ok(Some(vec![posting_file, token_file, doc_file]))
    }

    #[cfg(test)]
    pub(super) async fn into_builder_with_chunk_limits(
        self,
        chunk_tokens: usize,
        max_list_children: u64,
    ) -> Result<(InnerBuilder, usize)> {
        let format_version = self.inverted_list.reader.format_version()?;
        self.into_builder_chunked(
            format_version,
            Some(chunk_tokens),
            Some(max_list_children),
            None,
        )
        .await
    }
}

/// Postings one partition read for a query leaf, before any iterator exists.
///
/// Building iterators allocates per-cursor decode state, so the modern search
/// path defers [`Self::into_loaded`] to the CPU task that runs WAND and later
/// frees that state on the same thread.
pub(super) struct FetchedPostings {
    /// `(token_id, token_index, position, posting)` sorted by
    /// `(position, token_id)`; `token_index` indexes the fetched `Tokens`.
    postings: Vec<(u32, usize, u32, QueryPosting)>,
    num_docs: usize,
    is_and_query: bool,
    is_phrase_query: bool,
    exact_scoring_required: bool,
    /// Scoring lengths for unioning same-position postings. Present only for
    /// AND and phrase leaves whose same-position postings are merged up front.
    docs_for_union: Option<LoadedDocLengths>,
    #[cfg(test)]
    is_same_position_union_eager: bool,
    #[cfg(test)]
    member_split_probe: Option<Arc<AtomicUsize>>,
}

impl FetchedPostings {
    pub(super) fn has_grouped_terms(&self) -> bool {
        self.postings.windows(2).any(|pair| pair[0].2 == pair[1].2)
    }

    /// Fast O(1) byte-weight estimate for scoring-batch scheduling, avoiding
    /// per-partition `deepsize::Context` `HashSet` allocations on warm queries.
    pub(super) fn approx_retained_bytes(&self) -> usize {
        self.postings
            .iter()
            .fold(0usize, |total, (_, _, _, posting)| {
                let bytes = match posting {
                    QueryPosting::Plain(posting) => posting.row_ids.len().saturating_mul(12),
                    QueryPosting::Compressed(posting) => {
                        let positions = match &posting.positions {
                            Some(CompressedPositionStorage::LegacyPerDoc(positions)) => {
                                positions.get_buffer_memory_size()
                            }
                            Some(CompressedPositionStorage::SharedStream(positions)) => {
                                positions.size()
                            }
                            None => 0,
                        };
                        let impacts = posting
                            .impacts
                            .as_ref()
                            .map_or(0, |impacts| impacts.entries().get_buffer_memory_size());
                        posting
                            .blocks
                            .get_buffer_memory_size()
                            .saturating_add(positions)
                            .saturating_add(impacts)
                    }
                    QueryPosting::Singleton(posting) => match &posting.positions {
                        Some(CompressedPositionStorage::LegacyPerDoc(positions)) => {
                            positions.get_buffer_memory_size()
                        }
                        Some(CompressedPositionStorage::SharedStream(positions)) => {
                            positions.size()
                        }
                        None => 0,
                    },
                };
                total.saturating_add(bytes)
            })
    }

    /// Approximate the cache-backed payload held until this partition is scored.
    /// Group slices can retain whole Arrow allocations. Shared position streams
    /// already track the capacity accepted by their ownership checks.
    #[cfg(test)]
    pub(super) fn retained_bytes(&self) -> usize {
        let mut context = lance_core::deepsize::Context::default();
        self.postings
            .iter()
            .fold(0usize, |total, (_, _, _, posting)| {
                let bytes = match posting {
                    QueryPosting::Plain(posting) => posting.deep_size_of_children(&mut context),
                    QueryPosting::Compressed(posting) => {
                        let positions = match &posting.positions {
                            Some(CompressedPositionStorage::LegacyPerDoc(positions)) => {
                                super::cache::retained_cache_bytes(positions, &mut context)
                            }
                            Some(CompressedPositionStorage::SharedStream(positions)) => {
                                positions.size()
                            }
                            None => 0,
                        };
                        let impacts = posting.impacts.as_ref().map_or(0, |impacts| {
                            super::cache::retained_cache_bytes(impacts.entries(), &mut context)
                        });
                        super::cache::retained_cache_bytes(&posting.blocks, &mut context)
                            .saturating_add(positions)
                            .saturating_add(impacts)
                    }
                    QueryPosting::Singleton(posting) => match &posting.positions {
                        Some(CompressedPositionStorage::LegacyPerDoc(positions)) => {
                            super::cache::retained_cache_bytes(positions, &mut context)
                        }
                        Some(CompressedPositionStorage::SharedStream(positions)) => {
                            positions.size()
                        }
                        None => 0,
                    },
                };
                total.saturating_add(bytes)
            })
    }

    /// Build the iterators; `tokens` must be the tokens these postings were
    /// fetched for.
    pub(super) fn into_loaded(
        self,
        tokens: &Tokens,
        impact_scorer: &MemBM25Scorer,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<LoadedPostings> {
        let Self {
            postings: loaded_postings,
            num_docs,
            is_and_query,
            is_phrase_query,
            exact_scoring_required,
            docs_for_union,
            #[cfg(test)]
            is_same_position_union_eager,
            #[cfg(test)]
            member_split_probe,
        } = self;
        let has_same_position = loaded_postings
            .windows(2)
            .any(|pair| pair[0].2 == pair[1].2);
        if !has_same_position {
            let impact_safe = loaded_postings
                .iter()
                .all(|(_, _, _, posting)| posting.has_impacts());
            let no_impact_fallback = !impact_safe;
            if no_impact_fallback {
                for (_, token_index, _, posting) in &loaded_postings {
                    if !posting.has_impacts() {
                        validate_no_impact_scorer_upper_bound(
                            tokens.get_token(*token_index),
                            impact_scorer,
                        )?;
                    }
                }
            }
            let exact_scoring_required = exact_scoring_required || no_impact_fallback;
            let (mut postings, postings_memory) =
                reserve_posting_iterators(loaded_postings.len(), memory)?;
            for (token_id, token_index, position, posting) in loaded_postings {
                let token = tokens.get_token(token_index);
                let needs_scorer_upper_bound = !posting.has_impacts();
                let query_weight = impact_scorer.query_weight(token);
                let posting = PostingIterator::with_query_weight(
                    token.to_owned(),
                    token_id,
                    position,
                    query_weight,
                    posting,
                    num_docs,
                );
                let posting = if needs_scorer_upper_bound {
                    posting.with_scorer_upper_bound()
                } else {
                    posting
                };
                postings.push(posting.with_memory(memory)?);
            }
            return Ok(LoadedPostings {
                postings,
                postings_memory,
                grouped_expansions: Vec::new(),
                impact_safe,
                exact_scoring_required,
                #[cfg(test)]
                no_impact_fallback,
            });
        }

        let no_impact_fallback = loaded_postings
            .iter()
            .any(|(_, _, _, posting)| !posting.has_impacts());
        if no_impact_fallback {
            for (_, token_index, _, posting) in &loaded_postings {
                if !posting.has_impacts() {
                    validate_no_impact_scorer_upper_bound(
                        tokens.get_token(*token_index),
                        impact_scorer,
                    )?;
                }
            }
        }

        // OR does not require every expansion. Score each one as its own
        // posting so MAXSCORE can skip blocks. AND and phrase still merge,
        // because a missing alternative must not fail the whole position.
        // Expansions get consecutive term indices, so WAND and the final
        // rescore both fold them left to right in the same order.
        if !is_and_query && !is_phrase_query {
            let non_empty_count = loaded_postings
                .iter()
                .filter(|(_, _, _, posting)| !posting.is_empty())
                .count();
            let (mut postings, postings_memory) =
                reserve_posting_iterators(non_empty_count, memory)?;
            let mut has_no_impact_posting = false;
            for (token_id, token_index, _, posting) in loaded_postings {
                if posting.is_empty() {
                    continue;
                }
                let term_index = u32::try_from(postings.len()).map_err(|_| {
                    Error::index(format!(
                        "OR expansion count {} exceeds the u32 term index range",
                        postings.len()
                    ))
                })?;
                let token = tokens.get_token(token_index);
                let needs_scorer_upper_bound = !posting.has_impacts();
                has_no_impact_posting |= needs_scorer_upper_bound;
                let query_weight = impact_scorer.query_weight(token);
                let posting = PostingIterator::with_query_weight(
                    token.to_owned(),
                    token_id,
                    term_index,
                    query_weight,
                    posting,
                    num_docs,
                )
                .with_memory(memory)?;
                postings.push(if needs_scorer_upper_bound {
                    posting.with_scorer_upper_bound()
                } else {
                    posting
                });
            }
            return Ok(LoadedPostings {
                postings,
                postings_memory,
                grouped_expansions: Vec::new(),
                impact_safe: !has_no_impact_posting,
                exact_scoring_required: exact_scoring_required || has_no_impact_posting,
                #[cfg(test)]
                no_impact_fallback: has_no_impact_posting,
            });
        }

        // WAND's AND mode treats every iterator as required, so the
        // alternatives at one query position form one clause that is on a
        // document when any of them is. Compressed alternatives are iterated
        // lazily, each with its own block skipping and bounds; legacy lists
        // are merged into one posting up front.
        #[cfg(not(test))]
        let is_same_position_union_eager = false;
        // Each alternative of a group records its frequency on a candidate
        // under its own term index, numbered after every query position.
        let mut next_term_index = loaded_postings
            .iter()
            .map(|(_, _, position, _)| *position)
            .max()
            .map_or(Some(0), |position| position.checked_add(1))
            .ok_or_else(|| {
                Error::index("same-position query positions exceed the u32 term index range")
            })?;
        let group_count = loaded_postings.chunk_by(|a, b| a.2 == b.2).count();
        let (mut grouped_postings, postings_memory) =
            reserve_posting_iterators(group_count, memory)?;
        let mut grouped_expansions = Vec::new();
        let mut iter = loaded_postings.into_iter().peekable();
        while let Some((token_id, token_index, position, posting)) = iter.next() {
            let mut group = vec![(token_id, token_index, posting)];
            while matches!(iter.peek(), Some((_, _, next_position, _)) if *next_position == position)
            {
                let (token_id, token_index, _, posting) =
                    iter.next().expect("peeked item must exist");
                group.push((token_id, token_index, posting));
            }

            let (token_id, token_index, posting) = if group.len() == 1 {
                group.pop().expect("single-item group must exist")
            } else if !is_same_position_union_eager
                && group.iter().all(|(_, _, posting)| {
                    matches!(
                        posting,
                        QueryPosting::Compressed(_) | QueryPosting::Singleton(_)
                    )
                })
            {
                let token = tokens.get_token(group[0].1).to_owned();
                let first_term_index = next_term_index;
                let mut query_weights = FtsSearchResults::with_capacity(group.len(), memory)?;
                let mut members = FtsSearchResults::with_capacity(group.len(), memory)?;
                for (member_token_id, member_token_index, posting) in group {
                    if posting.is_empty() {
                        continue;
                    }
                    let member_token = tokens.get_token(member_token_index);
                    let query_weight = impact_scorer.query_weight(member_token);
                    let needs_scorer_upper_bound = !posting.has_impacts();
                    let member = PostingIterator::with_query_weight(
                        member_token.to_owned(),
                        member_token_id,
                        next_term_index,
                        query_weight,
                        posting,
                        num_docs,
                    )
                    .with_memory(memory)?;
                    next_term_index = next_term_index.checked_add(1).ok_or_else(|| {
                        Error::index("same-position alternatives exceed the u32 term index range")
                    })?;
                    query_weights.rows.push(query_weight);
                    members.rows.push(if needs_scorer_upper_bound {
                        member.with_scorer_upper_bound()
                    } else {
                        member
                    });
                }
                // The rescore reads the weights after the group's iterators are
                // dropped, so they keep their own reservation; the group's
                // `with_memory` reserves the slice that holds its members.
                let terms_memory = memory.map(FtsSearchMemory::reservation);
                reserve_bytes(
                    terms_memory.as_ref(),
                    2 * size_of::<usize>() + query_weights.len() * size_of::<f32>(),
                )?;
                let (query_weights, _weights_memory) = query_weights.into_parts();
                let (members, _members_memory) = members.into_parts();
                let Some(posting) =
                    PostingIterator::same_position_union(token, token_id, position, members)
                else {
                    return Ok(LoadedPostings::empty());
                };
                #[cfg(test)]
                let posting = posting.with_seek_probe(member_split_probe.clone());
                grouped_expansions.push(GroupedExpansionTerms {
                    position,
                    first_term_index,
                    query_weights: query_weights.into(),
                    _terms_memory: terms_memory,
                });
                grouped_postings.push(posting.with_memory(memory)?);
                continue;
            } else {
                let token_id = group[0].0;
                let token = tokens.get_token(group[0].1).to_owned();
                let first_term_index = next_term_index;
                let mut terms = FtsSearchResults::with_capacity(group.len(), memory)?;
                let postings = group
                    .into_iter()
                    .map(|(_, token_index, posting)| (token_index, posting.into_posting_list()))
                    .collect::<Vec<_>>();
                for (token_index, posting) in &postings {
                    terms.rows.push(
                        GroupedTermScorer::for_query(
                            impact_scorer.query_weight(tokens.get_token(*token_index)),
                            posting,
                            memory,
                        )?
                        .with_term_index(next_term_index),
                    );
                    next_term_index = next_term_index.checked_add(1).ok_or_else(|| {
                        Error::index("same-position alternatives exceed the u32 term index range")
                    })?;
                }
                // Two `Arc` slices: the term scorers the union posting scores
                // with, and the query weights the rescore reads.
                let terms_memory = memory.map(FtsSearchMemory::reservation);
                reserve_bytes(
                    terms_memory.as_ref(),
                    2 * size_of::<usize>()
                        + terms.len() * size_of::<GroupedTermScorer>()
                        + 2 * size_of::<usize>()
                        + terms.len() * size_of::<f32>(),
                )?;
                let (terms, _vec_memory) = terms.into_parts();
                let terms = Arc::<[GroupedTermScorer]>::from(terms);
                let score_upper_bound =
                    GroupedScoreUpperBound::new(terms.iter().map(GroupedTermScorer::query_weight));
                let query_weight = score_upper_bound.query_weight;
                grouped_expansions.push(GroupedExpansionTerms {
                    position,
                    first_term_index,
                    query_weights: terms.iter().map(GroupedTermScorer::query_weight).collect(),
                    _terms_memory: terms_memory,
                });
                let postings = postings
                    .into_iter()
                    .map(|(_, posting)| posting)
                    .collect::<Vec<_>>();
                let docs = docs_for_union.as_ref().ok_or_else(|| {
                    Error::index("union docs were not loaded for grouped query terms".to_string())
                })?;
                let posting = if let Some(memory) = memory {
                    InvertedPartition::union_compressed_posting_lists_with_memory(
                        postings,
                        docs,
                        is_phrase_query,
                        score_upper_bound,
                        impact_scorer,
                        memory,
                    )?
                } else {
                    InvertedPartition::union_posting_lists(
                        postings,
                        docs,
                        is_phrase_query,
                        score_upper_bound,
                        impact_scorer,
                    )?
                };
                if posting.is_empty() && (is_and_query || is_phrase_query) {
                    return Ok(LoadedPostings::empty());
                }
                grouped_postings.push(
                    PostingIterator::with_query_weight(
                        token,
                        token_id,
                        position,
                        query_weight,
                        posting,
                        num_docs,
                    )
                    .with_grouped_terms(terms)
                    .with_memory(memory)?,
                );
                continue;
            };
            if posting.is_empty() {
                if is_and_query || is_phrase_query {
                    return Ok(LoadedPostings::empty());
                }
                continue;
            }

            let token = tokens.get_token(token_index);
            let query_weight = impact_scorer.query_weight(token);
            let needs_scorer_upper_bound = !posting.has_impacts();
            let posting = PostingIterator::with_query_weight(
                token.to_owned(),
                token_id,
                position,
                query_weight,
                posting,
                num_docs,
            )
            .with_memory(memory)?;
            grouped_postings.push(if needs_scorer_upper_bound {
                posting.with_scorer_upper_bound()
            } else {
                posting
            });
        }

        Ok(LoadedPostings {
            postings: grouped_postings,
            postings_memory,
            grouped_expansions,
            impact_safe: false,
            exact_scoring_required: true,
            #[cfg(test)]
            no_impact_fallback,
        })
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::scalar::inverted::document_tokenizer::DocType;

    #[test]
    fn fetched_postings_weight_counts_shared_backing_once() {
        let unrelated = vec![7u8; 32 * 1024];
        // VarintDelta tail: document 0, frequency 1. The preceding value is
        // outside this posting but its allocation remains owned by the slice.
        let blocks = LargeBinaryArray::from_iter_values([unrelated.as_slice(), &[0, 1]]);
        let backing = blocks.get_buffer_memory_size();
        let posting = PostingList::Compressed(CompressedPostingList::new(
            blocks.slice(1, 1),
            1.0,
            1,
            PostingTailCodec::VarintDelta,
            128,
            None,
            None,
        ));
        let fetched = FetchedPostings {
            postings: vec![(0, 0, 0, posting.clone().into()), (1, 1, 1, posting.into())],
            num_docs: 1,
            is_and_query: true,
            is_phrase_query: false,
            exact_scoring_required: false,
            docs_for_union: None,
            is_same_position_union_eager: false,
            member_split_probe: None,
        };
        let retained = fetched.retained_bytes();
        assert!(retained >= backing);
        assert!(retained < 2 * backing);
    }

    fn dictionary(terms: &[&str]) -> TokenSet {
        let mut dictionary = TokenSet::default();
        for term in terms {
            dictionary.add((*term).to_owned());
        }
        dictionary
    }

    fn position_summary(entries: &[(u32, bool)]) -> PositionMatchSummary {
        summarize_position_matches(entries.iter().copied().collect())
    }

    fn automaton_accepts<A: Automaton>(automaton: &A, candidate: &[u8]) -> bool {
        let mut state = automaton.start();
        for byte in candidate {
            state = automaton.accept(&state, *byte);
            if !automaton.can_match(&state) {
                break;
            }
        }
        automaton.is_match(&state)
    }

    #[rstest]
    #[case::empty("", "", 0, "", true)]
    #[case::empty_with_one_insertion("", "", 1, "é", true)]
    #[case::unicode_deletion("بسرع", "", 1, "بسر", true)]
    #[case::unicode_distance_two("猫咪", "", 2, "小猫咪呀", true)]
    #[case::unicode_over_distance("猫咪", "", 1, "小猫咪呀", false)]
    #[case::exact_unicode_prefix("clair", "é", 1, "éclait", true)]
    #[case::wrong_unicode_prefix("clair", "é", 1, "àclait", false)]
    fn unicode_levenshtein_table_matches_scalar_distance(
        #[case] fuzzy_suffix: &str,
        #[case] exact_prefix: &str,
        #[case] max_distance: u32,
        #[case] candidate: &str,
        #[case] expected: bool,
    ) {
        let automaton = UnicodeLevenshtein::new(fuzzy_suffix, exact_prefix, max_distance).unwrap();

        assert_eq!(
            automaton_accepts(&automaton, candidate.as_bytes()),
            expected
        );
    }

    #[test]
    fn unicode_levenshtein_rejects_invalid_utf8_and_dead_states() {
        let automaton = UnicodeLevenshtein::new("بسرع", "", 1).unwrap();
        let start = automaton.start();
        assert!(automaton.can_match(&start));

        let partial = automaton.accept(&start, 0xd8);
        assert!(automaton.can_match(&partial));
        assert!(!automaton.is_match(&partial));

        let invalid = automaton.accept(&partial, b'a');
        assert!(!automaton.can_match(&invalid));
        assert!(!automaton.is_match(&invalid));

        let empty = UnicodeLevenshtein::new("", "", 0).unwrap();
        let dead = empty.accept(&empty.start(), b'a');
        assert!(!empty.can_match(&dead));
    }

    #[test]
    fn unicode_levenshtein_enforces_construction_state_limit() {
        let Err(error) = UnicodeLevenshtein::new_with_limit("بسرع", "", 1, 1) else {
            panic!("a one-state limit must reject the Unicode fuzzy DFA");
        };

        assert_eq!(error.state_limit, 1);
    }

    #[test]
    fn unicode_levenshtein_only_overrides_row_active_scalars() {
        let query = "ابتثجحخدذرزسشصضطظعغفقكلمن";
        let scalar_count = query.chars().count();
        let automaton = UnicodeLevenshtein::new(query, "", 1).unwrap();
        let row_count = automaton.exact_override_counts.len();
        let override_count = automaton.exact_override_counts.iter().sum::<usize>();

        assert!(row_count > 0);
        assert!(
            automaton
                .exact_override_counts
                .iter()
                .all(|count| *count <= 3),
            "distance=1 has at most a three-position active DP band"
        );
        assert!(
            override_count <= row_count * 3 && override_count < row_count * scalar_count,
            "row-active overrides must stay well below all-scalars-per-row construction"
        );

        let repeated = UnicodeLevenshtein::new("بببببببببببببببب", "", 1).unwrap();
        assert!(
            repeated
                .exact_override_counts
                .iter()
                .all(|count| *count <= 1),
            "the same active scalar must install only one exact override per row"
        );
    }

    #[test]
    fn ascii_fuzzy_automaton_keeps_exact_prefix_semantics() {
        let params = FtsSearchParams::new()
            .with_fuzziness(Some(1))
            .with_prefix_length(1);
        let automaton = FuzzyAutomaton::new("cafe", &DocType::Text, &params, false).unwrap();

        assert!(automaton_accepts(&automaton.0, "café".as_bytes()));
        assert!(!automaton_accepts(&automaton.0, "dafé".as_bytes()));
    }

    #[rstest]
    #[case::ascii("quick")]
    #[case::unicode("éabcdefghijklmnopqrstuvwxyz")]
    fn excessive_fuzziness_is_an_input_error(#[case] token: &str) {
        let params = FtsSearchParams::new().with_fuzziness(Some(10));
        let Err(error) = FuzzyAutomaton::new(token, &DocType::Text, &params, false) else {
            panic!("fuzziness=10 must exceed the automaton construction budget");
        };

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains("fuzziness 10"), "{message}");
        assert!(message.contains("10000"), "{message}");
        assert!(message.contains("reduce fuzziness"), "{message}");
    }

    #[test]
    fn unicode_levenshtein_handles_shared_utf8_lead_bytes() {
        let mut builder = fst::MapBuilder::memory();
        for (token_id, token) in ["assemblees", "café", "بسرعة"].into_iter().enumerate() {
            builder.insert(token, token_id as u64).unwrap();
        }
        let map = builder.into_map();
        let mut matches = Vec::new();

        take_fst_keys(
            map.search(UnicodeLevenshtein::new("بسرع", "", 1).unwrap()),
            &mut matches,
            10,
        );

        assert_eq!(matches, vec!["بسرعة"]);
    }

    #[test]
    fn position_summary_marks_or_duplicates_for_exact_scoring() {
        let summary = position_summary(&[(0, true), (0, false), (1, false)]);

        assert!(summary.exact_scoring_required);
        assert!(!summary.every_position_matched);
    }

    #[test]
    fn position_summary_requires_a_match_in_every_and_group() {
        let complete = position_summary(&[(0, false), (0, true), (1, true)]);
        let incomplete = position_summary(&[(0, true), (1, false), (1, false)]);

        assert!(complete.exact_scoring_required);
        assert!(complete.every_position_matched);
        assert!(incomplete.exact_scoring_required);
        assert!(!incomplete.every_position_matched);
    }

    #[test]
    fn position_summary_groups_nonadjacent_positions() {
        let summary = position_summary(&[(9, false), (1, true), (4, true), (9, true)]);

        assert!(summary.exact_scoring_required);
        assert!(summary.every_position_matched);
    }

    #[test]
    fn position_summary_spills_past_eight_tokens_without_losing_exactness() {
        let mut positions = SmallVec::<[(u32, bool); 8]>::new();
        positions.extend((0..10).map(|position| (position, true)));
        positions.push((3, false));
        assert!(positions.spilled());

        let summary = summarize_position_matches(positions);
        assert!(summary.exact_scoring_required);
        assert!(summary.every_position_matched);
    }

    #[test]
    fn token_dictionary_or_needs_any_expansion() {
        let tokens = Tokens::with_positions(
            vec!["missing".to_owned(), "alpha".to_owned()],
            vec![0, 1],
            DocType::Text,
        );

        assert!(token_dictionary_may_match(
            &dictionary(&["alpha"]),
            &tokens,
            Operator::Or,
            false,
        ));
        assert!(!token_dictionary_may_match(
            &dictionary(&["other"]),
            &tokens,
            Operator::Or,
            false,
        ));
    }

    #[test]
    fn token_dictionary_and_and_phrase_need_every_original_position() {
        let expanded = Tokens::with_positions(
            vec!["alpha".to_owned(), "alphi".to_owned(), "beta".to_owned()],
            vec![0, 0, 1],
            DocType::Text,
        );
        let complete = dictionary(&["alphi", "beta"]);
        let missing_position = dictionary(&["alpha", "alphi"]);

        assert!(token_dictionary_may_match(
            &complete,
            &expanded,
            Operator::And,
            false,
        ));
        assert!(!token_dictionary_may_match(
            &missing_position,
            &expanded,
            Operator::And,
            false,
        ));
        assert!(!token_dictionary_may_match(
            &missing_position,
            &expanded,
            Operator::Or,
            true,
        ));

        let non_adjacent_positions = Tokens::with_positions(
            vec!["beta".to_owned(), "alpha".to_owned(), "alphi".to_owned()],
            vec![1, 0, 1],
            DocType::Text,
        );
        assert!(token_dictionary_may_match(
            &dictionary(&["alpha", "alphi"]),
            &non_adjacent_positions,
            Operator::And,
            false,
        ));
    }

    #[rstest]
    #[case::plain(false)]
    #[case::v3_compressed(true)]
    fn grouped_union_bound_covers_exact_grouped_score(#[case] compressed: bool) {
        let num_docs = 1_975_725usize;
        let total_tokens = num_docs as u64 * u64::from(u32::MAX);
        let token_names = ["t0", "t1"];
        let token_docs = [1_970_713usize, 334_819];
        let frequencies = [138_872u32, 794_767];
        let doc_length = frequencies.into_iter().sum::<u32>();
        let scorer = Arc::new(MemBM25Scorer::new(
            total_tokens,
            num_docs,
            token_names
                .into_iter()
                .zip(token_docs)
                .map(|(token, docs)| (token.to_owned(), docs))
                .collect(),
        ));
        let query_weights = token_names.map(|token| scorer.query_weight(token));
        let exact_score = query_weights.into_iter().zip(frequencies).fold(
            0.0_f32,
            |score, (query_weight, frequency)| {
                score + query_weight * scorer.doc_weight(frequency, doc_length)
            },
        );
        let query_weight = query_weights.into_iter().sum::<f32>();
        let score_upper_bound = GroupedScoreUpperBound::new(query_weights.into_iter());
        let union_frequency = frequencies.into_iter().sum::<u32>();
        let naive_proxy_bound = query_weight * scorer.doc_weight(union_frequency, doc_length);
        let term_postings = query_weights
            .into_iter()
            .zip(frequencies)
            .map(|(query_weight, frequency)| {
                let max_score = query_weight * scorer.doc_weight(frequency, doc_length);
                if compressed {
                    let mut builder =
                        PostingListBuilder::new_with_block_size(false, MAX_POSTING_BLOCK_SIZE);
                    builder.add(0, PositionRecorder::Count(frequency));
                    let batch = builder.to_batch(vec![max_score]).unwrap();
                    let max_score = batch[MAX_SCORE_COL].as_primitive::<Float32Type>().value(0);
                    let length = batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
                    PostingList::from_batch(&batch, Some(max_score), Some(length)).unwrap()
                } else {
                    PostingList::Plain(PlainPostingList::new(
                        ScalarBuffer::from(vec![0u64]),
                        ScalarBuffer::from(vec![frequency as f32]),
                        Some(max_score),
                        None,
                    ))
                }
            })
            .collect::<Vec<_>>();
        let grouped_terms = term_postings
            .iter()
            .zip(query_weights)
            .map(|(posting, query_weight)| GroupedTermScorer::new(query_weight, posting))
            .collect::<Arc<[GroupedTermScorer]>>();
        let mut documents = DocSet::default();
        documents.append(0, doc_length);
        let loaded_documents = LoadedDocLengths::Legacy(Arc::new(documents.clone()));
        let union_posting = InvertedPartition::union_posting_lists(
            term_postings,
            &loaded_documents,
            false,
            score_upper_bound,
            &scorer,
        )
        .unwrap();
        let grouped_bound = union_posting.max_score().unwrap();

        assert_eq!(exact_score.to_bits(), 0x407a_4aa8);
        assert_eq!(naive_proxy_bound.to_bits(), 0x407a_4aa7);
        assert!(grouped_bound >= exact_score);

        let posting = PostingIterator::with_query_weight(
            "group".to_owned(),
            0,
            0,
            query_weight,
            union_posting,
            1,
        )
        .with_grouped_terms(grouped_terms);
        let metrics = NoOpMetricsCollector;
        let params = FtsSearchParams::default();
        let mut cursor = WandCursor::new(
            Operator::Or,
            vec![posting],
            &documents,
            scorer,
            &params,
            &metrics,
        );
        cursor.set_min_competitive_score(exact_score).unwrap();

        assert_eq!(cursor.next().unwrap(), Some(0));
        assert_eq!(
            cursor.current_score().unwrap().to_bits(),
            exact_score.to_bits()
        );
    }
}
