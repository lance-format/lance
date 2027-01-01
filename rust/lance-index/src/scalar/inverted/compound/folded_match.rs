// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Post-analysis leaf folding and direct `Wand::search` execution for pure
//! exact `Boolean` compound queries.
//!
//! A pure `must` or pure `should` `BooleanQuery` over exact (`fuzziness == Some(0)`),
//! same-column `MatchQuery` leaves is bit-for-bit identical (0 ULP) to a single
//! `Match` search once each leaf has been tokenized independently, provided:
//! - multi-leaf folds use unit boost (`1.0_f32`), single-token leaves, and
//!   left-associative-only flattening so IEEE-754 `f32` summation and scaling
//!   order remain bit-identical to `CompoundScorerPlan`;
//! - a single surviving leaf retains any finite positive boost and token count.
//!
//! Folding operates strictly on post-analysis [`Tokens`] (never raw strings)
//! and dispatches directly to [`InvertedIndex`]'s `Wand::search` paths (bulk
//! MAXSCORE for `Or`, bulk AND windows for `And`, `flat_search` under selective
//! prefilters) instead of driving a doc-at-a-time `WandCursor`.

#[cfg(test)]
use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};

use super::super::{
    FtsRankedDocumentHeap, FtsSearchMemory, InvertedIndex, PreparedBm25Query,
    prepare_bm25_query_with_operator,
    query::{FtsQuery, FtsSearchParams, MatchQuery, Operator, Tokens, normalize_fts_score},
    scorer::{MemBM25Scorer, Scorer},
};
use super::{
    LeafQuery, StableCompoundSearch, checked_score, exclusive_scaled_score_floor, tokenize_leaf,
};
use crate::{metrics::MetricsCollector, prefilter::PreFilter};

#[cfg(test)]
tokio::task_local! {
    static FOLDED_WAND_DISPATCHED: Cell<bool>;
    static FOLDED_AFTER_SEARCH_EXECUTED: Cell<bool>;
}

#[cfg(test)]
pub(super) fn mark_folded_wand_dispatch() {
    let _ = FOLDED_WAND_DISPATCHED.try_with(|flag| flag.set(true));
}

#[cfg(test)]
async fn track_folded_wand_dispatch<F, T>(future: F) -> (T, bool)
where
    F: std::future::Future<Output = T>,
{
    FOLDED_WAND_DISPATCHED
        .scope(Cell::new(false), async {
            let output = future.await;
            let dispatched = FOLDED_WAND_DISPATCHED.try_with(Cell::get).unwrap_or(false);
            (output, dispatched)
        })
        .await
}

#[cfg(test)]
fn track_folded_after_search<F, T>(future: F) -> impl std::future::Future<Output = (T, bool)>
where
    F: std::future::Future<Output = T>,
{
    let future = Box::pin(future);
    async move {
        FOLDED_AFTER_SEARCH_EXECUTED
            .scope(Cell::new(false), async move {
                let output = future.await;
                let rerun = FOLDED_AFTER_SEARCH_EXECUTED
                    .try_with(Cell::get)
                    .unwrap_or(false);
                (output, rerun)
            })
            .await
    }
}

pub(super) struct FoldableMatchGroup<'a> {
    pub(super) operator: Operator,
    pub(super) boost: f32,
    pub(super) leaves: Vec<&'a MatchQuery>,
}

pub(super) struct FoldedMatch {
    pub(super) prepared: Arc<PreparedBm25Query>,
    pub(super) params: Arc<FtsSearchParams>,
    pub(super) operator: Operator,
    pub(super) boost: f32,
}

pub(super) enum FoldedMatchOutcome {
    NotFoldable,
    Empty,
    Folded(FoldedMatch),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RankedRow {
    row_id: u64,
    score_bits: u32,
}

impl RankedRow {
    fn new(row_id: u64, score: f32) -> Self {
        Self {
            row_id,
            score_bits: score.to_bits(),
        }
    }

    fn score(self) -> f32 {
        f32::from_bits(self.score_bits)
    }
}

/// Greater compares better: higher score first, then lower `row_id`.
/// Inside `BinaryHeap<Reverse<RankedRow>>`, `peek()` is the worst retained hit
/// and `into_sorted_vec()` emits `(score DESC, row_id ASC)`.
impl Ord for RankedRow {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score()
            .total_cmp(&other.score())
            .then_with(|| other.row_id.cmp(&self.row_id))
    }
}

impl PartialOrd for RankedRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn push_bounded_row(heap: &mut BinaryHeap<Reverse<RankedRow>>, limit: usize, row: RankedRow) {
    if heap.len() < limit {
        heap.push(Reverse(row));
    } else if heap.peek().is_some_and(|worst| worst.0 < row) {
        heap.pop();
        heap.push(Reverse(row));
    }
}

fn unwrap_single_clause_boolean(mut query: &FtsQuery) -> &FtsQuery {
    while let FtsQuery::Boolean(boolean) = query {
        if !boolean.must_not.is_empty() {
            break;
        }
        match (boolean.must.as_slice(), boolean.should.as_slice()) {
            ([only], []) | ([], [only]) => query = only,
            _ => break,
        }
    }
    query
}

fn collect_same_polarity_match_leaves<'a>(
    clauses: &'a [FtsQuery],
    operator: Operator,
    leaves: &mut Vec<&'a MatchQuery>,
) -> bool {
    for (idx, clause) in clauses.iter().enumerate() {
        match unwrap_single_clause_boolean(clause) {
            FtsQuery::Match(match_query) => leaves.push(match_query),
            // Only the leftmost nested same-polarity Boolean (`idx == 0`) keeps
            // bit-exact left-associative f32 summation `((a + b) + c)`. Right-
            // nested `a + (b + c)` can differ by 1 ULP and stays unfolded.
            FtsQuery::Boolean(inner) if idx == 0 && inner.must_not.is_empty() => {
                let inner_clauses = match operator {
                    Operator::And if inner.should.is_empty() && !inner.must.is_empty() => {
                        &inner.must
                    }
                    Operator::Or if inner.must.is_empty() && !inner.should.is_empty() => {
                        &inner.should
                    }
                    _ => return false,
                };
                if !collect_same_polarity_match_leaves(inner_clauses, operator, leaves) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Inspect whether `query` is a `Boolean` tree composed exclusively of exact,
/// same-column, equal-positive-boost `Match` leaves combined under a single
/// polarity (`must` -> `And` or `should` -> `Or`) with no `must_not`.
///
/// Bare root `FtsQuery::Match` queries are intentionally left untouched so
/// `CompoundQueryExec::exact_prepared_match_fallback` replays directly through
/// `CompoundScorerPlan`.
pub(super) fn extract_foldable_match_group(query: &FtsQuery) -> Option<FoldableMatchGroup<'_>> {
    if !matches!(query, FtsQuery::Boolean(_)) {
        return None;
    }

    let mut leaves = Vec::new();
    let operator = match unwrap_single_clause_boolean(query) {
        FtsQuery::Match(match_query) => {
            leaves.push(match_query);
            match_query.operator
        }
        FtsQuery::Boolean(boolean) if boolean.must_not.is_empty() => {
            let (operator, clauses) = match (boolean.must.is_empty(), boolean.should.is_empty()) {
                (false, true) => (Operator::And, boolean.must.as_slice()),
                (true, false) => (Operator::Or, boolean.should.as_slice()),
                _ => return None,
            };
            if !collect_same_polarity_match_leaves(clauses, operator, &mut leaves) {
                return None;
            }
            if leaves.len() == 1 {
                leaves[0].operator
            } else {
                operator
            }
        }
        _ => return None,
    };

    let first = *leaves.first()?;
    if !first.boost.is_finite() || first.boost <= 0.0 {
        return None;
    }
    let boost_bits = first.boost.to_bits();
    for leaf in &leaves {
        // Fuzzy expansion budgets (`max_expansions`) are per-leaf.
        if leaf.expands_vocabulary() {
            return None;
        }
        if leaf.column != first.column {
            return None;
        }
        if !leaf.boost.is_finite() || leaf.boost <= 0.0 || leaf.boost.to_bits() != boost_bits {
            return None;
        }
    }

    Some(FoldableMatchGroup {
        operator,
        boost: first.boost,
        leaves,
    })
}

/// Concatenate post-analysis leaf tokens in query order.
///
/// A single surviving leaf is cloned as-is (preserving multi-token positions
/// and term groups). Multi-leaf folds only admit single-token leaves, so each
/// leaf receives a distinct sequential term group (`0..len`) preserving exact
/// left-to-right summation order and duplicate-term scoring.
fn combine_tokens(leaf_tokens: &[&Tokens]) -> Result<Tokens> {
    let first = leaf_tokens
        .first()
        .ok_or_else(|| Error::internal("cannot combine an empty slice of FTS leaf tokens"))?;
    if leaf_tokens.len() == 1 {
        return Ok((*first).clone());
    }

    let token_type = first.token_type().clone();
    let token_type_discriminant = std::mem::discriminant(&token_type);
    let mut tokens = Vec::with_capacity(leaf_tokens.len());
    let mut positions = Vec::with_capacity(leaf_tokens.len());
    let mut term_groups = Vec::with_capacity(leaf_tokens.len());

    for (idx, leaf) in leaf_tokens.iter().enumerate() {
        if std::mem::discriminant(leaf.token_type()) != token_type_discriminant {
            return Err(Error::invalid_input(
                "cannot fold compound FTS leaves with incompatible document token types",
            ));
        }
        debug_assert_eq!(
            leaf.len(),
            1,
            "multi-leaf folding requires single-token leaves for 0-ULP score equivalence"
        );
        let group = u32::try_from(idx)
            .map_err(|_| Error::index("folded FTS token term groups exceed u32::MAX"))?;
        tokens.push(leaf.get_token(0).to_owned());
        positions.push(group);
        term_groups.push(group);
    }

    Tokens::try_from_parts(tokens, positions, term_groups, token_type)
}

fn merge_prepared_scorers(scorers: &[&Arc<MemBM25Scorer>]) -> Result<Arc<MemBM25Scorer>> {
    let first = *scorers
        .first()
        .ok_or_else(|| Error::internal("cannot merge empty FTS scorer slice"))?;
    if scorers.iter().all(|scorer| Arc::ptr_eq(scorer, first)) {
        return Ok(Arc::clone(first));
    }

    let mut token_docs: HashMap<String, usize> = first.token_docs.clone();
    for scorer in &scorers[1..] {
        if scorer.total_tokens != first.total_tokens || scorer.num_docs != first.num_docs {
            return Err(Error::internal(
                "prepared compound FTS leaves produced inconsistent corpus statistics",
            ));
        }
        for (term, &df) in &scorer.token_docs {
            match token_docs.entry(term.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(df);
                }
                std::collections::hash_map::Entry::Occupied(entry) if *entry.get() != df => {
                    return Err(Error::internal(format!(
                        "prepared compound FTS term '{term}' has inconsistent document frequencies {} and {df}",
                        entry.get()
                    )));
                }
                std::collections::hash_map::Entry::Occupied(_) => {}
            }
        }
    }
    Ok(Arc::new(MemBM25Scorer::new(
        first.total_tokens,
        first.num_docs,
        token_docs,
    )))
}

fn validate_tokens_in_base_scorer(tokens: &Tokens, scorer: &MemBM25Scorer) -> Result<()> {
    for token in tokens {
        if !scorer.token_docs.contains_key(token.as_str()) {
            return Err(Error::invalid_input(format!(
                "injected BM25 scorer is missing compound FTS token '{token}'"
            )));
        }
    }
    Ok(())
}

fn can_dispatch_to_wand(indices: &[Arc<InvertedIndex>], params: &FtsSearchParams) -> bool {
    params.wand_factor == 1.0
        && params.phrase_slop.is_none()
        && indices.iter().all(|index| {
            index.supports_wand_exactness_certificate()
                && !index.params().get_document_granularity().is_list_element()
        })
}

fn has_matching_non_positive_query_weight(
    indices: &[Arc<InvertedIndex>],
    prepared: &PreparedBm25Query,
) -> bool {
    let scorer = prepared.scorer();
    if scorer.num_docs == 0 || scorer.total_tokens == 0 {
        return true;
    }
    let tokens = prepared.tokens();
    (0..tokens.len()).any(|idx| {
        let token = tokens.get_token(idx);
        let weight = scorer.query_weight(token);
        if weight.is_finite() && weight > 0.0 {
            return false;
        }
        // An out-of-vocabulary term has weight 0.0 simply because it has no
        // postings. Only a term present in at least one partition dictionary
        // can match documents with a non-positive score.
        scorer.num_docs_containing_token(token) > 0
            || indices.iter().any(|index| {
                index
                    .partitions
                    .iter()
                    .any(|p| p.tokens.get(token).is_some())
            })
    })
}

fn multi_leaf_fold_is_bit_exact(boost: f32, leaf_tokens: &[&Tokens]) -> bool {
    // IEEE-754 `f32` multiplication does not distribute over addition (`(a * b)
    // + (c * b) != (a + c) * b`), and multi-token leaves after index 0 change
    // addition parenthesization (`a + (b + c) != (a + b) + c`). Restricting
    // multi-leaf folds to unit boost and single-token leaves keeps every score
    // 0-ULP bit-exact with `CompoundScorerPlan` and persisted `search_after` cursors.
    boost.to_bits() == 1.0_f32.to_bits() && leaf_tokens.iter().all(|tokens| tokens.len() == 1)
}

/// Attempt to fold a compound `Boolean` query into one post-analysis
/// [`PreparedBm25Query`] suitable for direct `Wand::search` execution.
pub(super) async fn try_fold_compound_query(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    metrics: &dyn MetricsCollector,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
) -> Result<FoldedMatchOutcome> {
    super::super::reject_admitted_compound_inputs(indices, prepared_leaves)?;
    if !can_dispatch_to_wand(indices, params) {
        return Ok(FoldedMatchOutcome::NotFoldable);
    }
    let Some(group) = extract_foldable_match_group(query) else {
        return Ok(FoldedMatchOutcome::NotFoldable);
    };
    let first_index = indices
        .first()
        .ok_or_else(|| Error::invalid_input("compound FTS requires at least one index segment"))?;

    if let Some(prepared_leaves) = prepared_leaves {
        if prepared_leaves.len() != group.leaves.len() {
            return Err(Error::invalid_input(format!(
                "prepared compound FTS leaves count ({}) does not match query leaf count ({})",
                prepared_leaves.len(),
                group.leaves.len()
            )));
        }
        return fold_prepared_leaves(indices, group, params, prepared_leaves);
    }

    // Tokenize every leaf before short-circuiting so tokenizer errors (e.g.
    // malformed JSON query syntax) and missing `base_scorer` entries are always
    // reported identically to the unfolded path.
    let mut tokenized = Vec::with_capacity(group.leaves.len());
    for leaf in &group.leaves {
        let leaf_query = LeafQuery::Match((*leaf).clone());
        let effective_params = leaf_query.effective_params(params);
        let tokens = tokenize_leaf(first_index, &leaf_query, &effective_params)?;
        if let Some(scorer) = &base_scorer {
            validate_tokens_in_base_scorer(&tokens, scorer.as_ref())?;
        }
        tokenized.push((*leaf, tokens));
    }

    if group.operator == Operator::And && tokenized.iter().any(|(_, tokens)| tokens.is_empty()) {
        return Ok(FoldedMatchOutcome::Empty);
    }

    let surviving: Vec<(&MatchQuery, &Tokens)> = tokenized
        .iter()
        .filter(|(_, tokens)| !tokens.is_empty())
        .map(|(leaf, tokens)| (*leaf, tokens))
        .collect();
    if surviving.is_empty() {
        return Ok(FoldedMatchOutcome::Empty);
    }

    let token_refs: Vec<&Tokens> = surviving.iter().map(|(_, tokens)| *tokens).collect();
    let effective_operator = if surviving.len() == 1 {
        surviving[0].0.operator
    } else {
        if !multi_leaf_fold_is_bit_exact(group.boost, &token_refs) {
            return Ok(FoldedMatchOutcome::NotFoldable);
        }
        group.operator
    };

    let combined_tokens = combine_tokens(&token_refs)?;
    let folded_params = params
        .clone()
        .with_phrase_slop(None)
        .with_fuzziness(Some(0))
        .with_prefix_length(0);
    let prepared = Arc::new(
        prepare_bm25_query_with_operator(
            indices,
            combined_tokens,
            &folded_params,
            effective_operator,
            Some(metrics),
            base_scorer,
        )
        .await?,
    );
    if has_matching_non_positive_query_weight(indices, prepared.as_ref()) {
        return Ok(FoldedMatchOutcome::NotFoldable);
    }

    Ok(FoldedMatchOutcome::Folded(FoldedMatch {
        prepared,
        params: Arc::new(folded_params),
        operator: effective_operator,
        boost: group.boost,
    }))
}

fn fold_prepared_leaves(
    indices: &[Arc<InvertedIndex>],
    group: FoldableMatchGroup<'_>,
    params: &FtsSearchParams,
    prepared_leaves: &[Arc<PreparedBm25Query>],
) -> Result<FoldedMatchOutcome> {
    super::super::reject_admitted_compound_inputs(indices, Some(prepared_leaves))?;
    if group.operator == Operator::And
        && prepared_leaves
            .iter()
            .any(|leaf| leaf.tokens().is_empty() || !leaf.has_all_query_positions())
    {
        return Ok(FoldedMatchOutcome::Empty);
    }

    let surviving: Vec<(&MatchQuery, &Arc<PreparedBm25Query>)> = group
        .leaves
        .iter()
        .copied()
        .zip(prepared_leaves.iter())
        .filter(|(_, prepared)| !prepared.tokens().is_empty())
        .collect();
    if surviving.is_empty() {
        return Ok(FoldedMatchOutcome::Empty);
    }

    let token_refs: Vec<&Tokens> = surviving
        .iter()
        .map(|(_, prepared)| prepared.tokens().as_ref())
        .collect();
    let effective_operator = if surviving.len() == 1 {
        surviving[0].0.operator
    } else {
        if !multi_leaf_fold_is_bit_exact(group.boost, &token_refs) {
            return Ok(FoldedMatchOutcome::NotFoldable);
        }
        group.operator
    };

    if effective_operator == Operator::And
        && surviving
            .iter()
            .any(|(_, prepared)| !prepared.has_all_query_positions())
    {
        return Ok(FoldedMatchOutcome::Empty);
    }

    let combined_tokens = combine_tokens(&token_refs)?;
    let scorer_refs: Vec<&Arc<MemBM25Scorer>> = surviving
        .iter()
        .map(|(_, prepared)| prepared.scorer())
        .collect();
    let merged_scorer = merge_prepared_scorers(&scorer_refs)?;
    let prepared = Arc::new(PreparedBm25Query::from_parts(
        Arc::new(combined_tokens),
        merged_scorer,
        true,
    ));
    if has_matching_non_positive_query_weight(indices, prepared.as_ref()) {
        return Ok(FoldedMatchOutcome::NotFoldable);
    }

    let folded_params = params
        .clone()
        .with_phrase_slop(None)
        .with_fuzziness(Some(0))
        .with_prefix_length(0);

    Ok(FoldedMatchOutcome::Folded(FoldedMatch {
        prepared,
        params: Arc::new(folded_params),
        operator: effective_operator,
        boost: group.boost,
    }))
}

/// Execute a folded single-leaf exact `Match` directly through [`InvertedIndex`]'s
/// `Wand::search` paths, preserving exact `(score DESC, row_id ASC)` (or stable
/// row-ID) ordering, prefilter masks, score floors, metrics, and memory accounting.
pub(super) async fn execute_folded_match_search(
    indices: &[Arc<InvertedIndex>],
    folded: FoldedMatch,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    initial_score_floor: Option<f32>,
    stable_order: Option<StableCompoundSearch>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    let score_floor = initial_score_floor
        .map(|floor| checked_score(floor, "initial compound score floor"))
        .transpose()?;

    if let Some(stable) = stable_order {
        return search_folded_segments_stable(
            indices,
            folded,
            prefilter,
            metrics,
            score_floor,
            stable,
        )
        .await;
    }

    let raw_initial_floor =
        score_floor.and_then(|floor| exclusive_scaled_score_floor(floor, folded.boost));

    let Some(limit) = folded.params.limit else {
        let (rows, _) = search_folded_segments_documents(
            indices,
            &folded,
            folded.params.clone(),
            prefilter,
            metrics,
            raw_initial_floor,
            score_floor,
        )
        .await?;
        return Ok(unzip_ranked_rows(rows));
    };

    if limit == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    // For bounded OR queries whose address projections are already resident in
    // memory (e.g. prewarmed indexes), single-pass `bm25_search_prepared_after`
    // runs MAXSCORE at exact `limit` (instead of `limit + 1`) with zero extra
    // address-column I/O and avoids any two-pass penalty on cutoff score ties.
    if folded.operator == Operator::Or
        && score_floor.is_none()
        && indices
            .iter()
            .all(|index| index.has_resident_document_projections())
    {
        return search_folded_segments_after(indices, folded, prefilter, metrics, limit, None)
            .await;
    }

    let Some(probe_limit) = limit.checked_add(1) else {
        let unbounded_params = Arc::new(folded.params.as_ref().clone().with_limit(None));
        let (mut rows, _) = search_folded_segments_documents(
            indices,
            &folded,
            unbounded_params,
            prefilter,
            metrics,
            raw_initial_floor,
            score_floor,
        )
        .await?;
        rows.truncate(limit);
        return Ok(unzip_ranked_rows(rows));
    };

    let probe_params = Arc::new(folded.params.as_ref().clone().with_limit(Some(probe_limit)));
    let (mut rows, all_segments_exhaustive) = search_folded_segments_documents(
        indices,
        &folded,
        probe_params,
        prefilter.clone(),
        metrics.clone(),
        raw_initial_floor,
        score_floor,
    )
    .await?;

    // Exactness certificate:
    // - If every segment returned fewer than `probe_limit` raw rows (or
    //   filtering by `score_floor` left fewer than `probe_limit` rows, implying
    //   every segment's WAND threshold stayed strictly below `score_floor`), no
    //   candidate at or above the cutoff could have been pruned.
    // - If the `limit`-th score strictly exceeds the `(limit + 1)`-th score in
    //   the bounded top-`probe_limit` merge, no segment's exclusive threshold
    //   could have reached the `limit`-th score without emitting at least
    //   `limit + 1` rows >= that score.
    // - For an exact unit-boost folded AND without an external floor over a
    //   single modern unremapped row partition whose resident address
    //   projection is already certified strictly ascending by local DocId, the
    //   first pass's ascending DocId traversal and exclusive `(score DESC,
    //   doc_id ASC)` collector retain the exact smallest `row_id`s at the
    //   cutoff score, so truncating `rows` to `limit` is already exact.
    let is_certified_exact = all_segments_exhaustive
        || rows.len() < probe_limit
        || rows[limit - 1].score().total_cmp(&rows[limit].score()) == Ordering::Greater;
    if is_certified_exact
        || can_reuse_ordered_single_partition_and_tie(indices, &folded, score_floor)
    {
        rows.truncate(limit);
        return Ok(unzip_ranked_rows(rows));
    }

    // Ambiguous tie at rank `limit`: resolve exact `(score DESC, row_id ASC)`
    // order using `Wand::search` in `CompetitiveFloorMode::Inclusive`. Filtering
    // the exact global top-`limit` by `score >= floor` preserves the exact prefix
    // of candidates above `floor`.
    search_folded_segments_after(indices, folded, prefilter, metrics, limit, score_floor).await
}

fn can_reuse_ordered_single_partition_and_tie(
    indices: &[Arc<InvertedIndex>],
    folded: &FoldedMatch,
    score_floor: Option<f32>,
) -> bool {
    if folded.operator != Operator::And
        || folded.boost.to_bits() != 1.0_f32.to_bits()
        || score_floor.is_some()
        || !can_dispatch_to_wand(indices, folded.params.as_ref())
    {
        return false;
    }
    let [index] = indices else {
        return false;
    };
    let [partition] = index.partitions.as_slice() else {
        return false;
    };
    partition.docs.modern().is_some_and(|docs| {
        docs.coordinate_rank() == 0 && docs.has_resident_ordered_unremapped_addresses()
    })
}

fn finalize_boosted_score(raw_score: f32, boost: f32) -> Result<f32> {
    let score = if boost == 1.0 {
        raw_score
    } else {
        raw_score * boost
    };
    Ok(normalize_fts_score(checked_score(
        score,
        "MatchQuery boost",
    )?))
}

async fn search_folded_segments_documents(
    indices: &[Arc<InvertedIndex>],
    folded: &FoldedMatch,
    params: Arc<FtsSearchParams>,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    raw_initial_floor: Option<f32>,
    score_floor: Option<f32>,
) -> Result<(Vec<RankedRow>, bool)> {
    let bounded_limit = params.limit;
    if let [index] = indices {
        let raw_rows = index
            .bm25_search_prepared_documents_with_memory(
                folded.prepared.clone(),
                params,
                folded.operator,
                prefilter,
                metrics,
                raw_initial_floor,
                None,
            )
            .await?
            .rows;
        let exhaustive = bounded_limit.is_none_or(|limit| raw_rows.len() < limit);
        let mut ranked = Vec::with_capacity(raw_rows.len());
        for doc in raw_rows {
            let score = finalize_boosted_score(doc.score.0, folded.boost)?;
            if score_floor.is_none_or(|floor| score >= floor) {
                ranked.push(RankedRow::new(doc.row_id, score));
            }
        }
        ranked.sort_unstable_by(|left, right| right.cmp(left));
        return Ok((ranked, exhaustive));
    }

    let searches = indices.iter().cloned().map(|index| {
        let prepared = folded.prepared.clone();
        let params = params.clone();
        let operator = folded.operator;
        let prefilter = prefilter.clone();
        let metrics = metrics.clone();
        async move {
            index
                .bm25_search_prepared_documents_with_memory(
                    prepared,
                    params,
                    operator,
                    prefilter,
                    metrics,
                    raw_initial_floor,
                    None,
                )
                .await
                .map(|results| results.rows)
        }
    });
    let mut searches =
        stream::iter(searches).buffer_unordered(get_num_compute_intensive_cpus().clamp(1, 32));

    if let Some(limit) = bounded_limit {
        // Grows on demand: the limit can be far larger than the matches.
        let mut heap = BinaryHeap::new();
        let mut all_exhaustive = true;
        while let Some(raw_rows) = searches.try_next().await? {
            if raw_rows.len() >= limit {
                all_exhaustive = false;
            }
            for doc in raw_rows {
                let score = finalize_boosted_score(doc.score.0, folded.boost)?;
                if score_floor.is_none_or(|floor| score >= floor) {
                    push_bounded_row(&mut heap, limit, RankedRow::new(doc.row_id, score));
                }
            }
        }
        let ranked = heap
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(row)| row)
            .collect();
        Ok((ranked, all_exhaustive))
    } else {
        let mut ranked = Vec::new();
        while let Some(raw_rows) = searches.try_next().await? {
            ranked.reserve(raw_rows.len());
            for doc in raw_rows {
                let score = finalize_boosted_score(doc.score.0, folded.boost)?;
                if score_floor.is_none_or(|floor| score >= floor) {
                    ranked.push(RankedRow::new(doc.row_id, score));
                }
            }
        }
        ranked.sort_unstable_by(|left, right| right.cmp(left));
        Ok((ranked, true))
    }
}

async fn search_folded_segments_after(
    indices: &[Arc<InvertedIndex>],
    folded: FoldedMatch,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    limit: usize,
    score_floor: Option<f32>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    #[cfg(test)]
    let _ = FOLDED_AFTER_SEARCH_EXECUTED.try_with(|flag| flag.set(true));

    let params = Arc::new(folded.params.as_ref().clone().with_limit(Some(limit)));
    if let [index] = indices {
        let mut rows = index
            .bm25_search_prepared_after_with_memory(
                folded.prepared,
                params,
                folded.operator,
                prefilter,
                metrics,
                None,
                folded.boost,
                None,
                None,
                None,
            )
            .await?
            .rows;
        for &(_, score) in &rows {
            checked_score(score, "MatchQuery boost")?;
        }
        if let Some(floor) = score_floor {
            rows.retain(|(_, score)| *score >= floor);
        }
        return Ok(rows.into_iter().unzip());
    }

    let searches = indices.iter().cloned().map(|index| {
        let prepared = folded.prepared.clone();
        let params = params.clone();
        let operator = folded.operator;
        let prefilter = prefilter.clone();
        let metrics = metrics.clone();
        let boost = folded.boost;
        async move {
            index
                .bm25_search_prepared_after_with_memory(
                    prepared, params, operator, prefilter, metrics, None, boost, None, None, None,
                )
                .await
                .map(|results| results.rows)
        }
    });
    let mut searches =
        stream::iter(searches).buffer_unordered(get_num_compute_intensive_cpus().clamp(1, 32));
    // Grows on demand: the limit can be far larger than the matches.
    let mut heap = BinaryHeap::new();
    while let Some(segment_rows) = searches.try_next().await? {
        for (row_id, score) in segment_rows {
            let score = normalize_fts_score(checked_score(score, "MatchQuery boost")?);
            if score_floor.is_none_or(|floor| score >= floor) {
                push_bounded_row(&mut heap, limit, RankedRow::new(row_id, score));
            }
        }
    }
    let ranked = heap
        .into_sorted_vec()
        .into_iter()
        .map(|Reverse(row)| row)
        .collect();
    Ok(unzip_ranked_rows(ranked))
}

async fn search_folded_segments_stable(
    indices: &[Arc<InvertedIndex>],
    folded: FoldedMatch,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    score_floor: Option<f32>,
    stable: StableCompoundSearch,
) -> Result<(Vec<u64>, Vec<f32>)> {
    let limit = folded.params.limit.unwrap_or(usize::MAX);
    let memory = FtsSearchMemory::for_pool(&stable.pool);

    if let [index] = indices {
        let mut rows = index
            .bm25_search_prepared_with_stable_row_ids(
                folded.prepared,
                folded.params,
                folded.operator,
                prefilter,
                metrics,
                folded.boost,
                stable.resolver,
                Some(stable.pool),
                memory,
                |doc, stored| (stored, doc.score.0),
            )
            .await?
            .rows;
        for &(_, score) in &rows {
            checked_score(score, "MatchQuery boost")?;
        }
        if let Some(floor) = score_floor {
            rows.retain(|(_, score)| *score >= floor);
        }
        return Ok(rows.into_iter().unzip());
    }

    let searches = indices.iter().cloned().map(|index| {
        let prepared = folded.prepared.clone();
        let params = folded.params.clone();
        let operator = folded.operator;
        let prefilter = prefilter.clone();
        let metrics = metrics.clone();
        let boost = folded.boost;
        let resolver = stable.resolver.clone();
        let pool = stable.pool.clone();
        let memory = memory.clone();
        async move {
            index
                .bm25_search_prepared_with_stable_row_ids(
                    prepared,
                    params,
                    operator,
                    prefilter,
                    metrics,
                    boost,
                    resolver,
                    Some(pool),
                    memory,
                    |doc, stored| (doc, stored),
                )
                .await
        }
    });
    let mut searches =
        stream::iter(searches).buffer_unordered(get_num_compute_intensive_cpus().clamp(1, 32));
    let mut ranked = FtsRankedDocumentHeap::new(limit, memory.as_deref());
    while let Some(segment_docs) = searches.try_next().await? {
        ranked.merge_segment(segment_docs)?;
    }
    let mut docs = ranked.into_documents()?.rows;
    for doc in &docs {
        checked_score(doc.score.0, "MatchQuery boost")?;
    }
    if let Some(floor) = score_floor {
        docs.retain(|doc| doc.score.0 >= floor);
    }
    Ok(docs
        .into_iter()
        .map(|doc| (doc.row_id, doc.score.0))
        .unzip())
}

fn unzip_ranked_rows(rows: Vec<RankedRow>) -> (Vec<u64>, Vec<f32>) {
    let mut row_ids = Vec::with_capacity(rows.len());
    let mut scores = Vec::with_capacity(rows.len());
    for row in rows {
        row_ids.push(row.row_id);
        scores.push(row.score());
    }
    (row_ids, scores)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use arrow_array::{RecordBatch, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use lance_core::ROW_ADDR;
    use lance_core::cache::LanceCache;
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;
    use tempfile::TempDir;

    use super::*;
    use crate::Index;
    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::{NoFilter, PreFilter};
    use crate::scalar::inverted::builder::InvertedIndexBuilder;
    use crate::scalar::inverted::compound::{
        CompetitiveScore, SCORE_FLOOR_RESOLUTION_BATCH_SIZE, SinglePartitionOutcome,
        StableCompoundSearch, collect_single_partition, compound_search,
        compound_search_prepared_leaves, compound_search_with_base_scorer,
        compound_search_with_base_scorer_and_score_floor, compound_search_with_scorer_plan,
        compound_search_with_stable_row_ids, load_compound_partition, prepare_compound_query,
        prepare_fts_global_statistics, reqopt_bulk,
    };
    use crate::scalar::inverted::index::InvertedListFormatVersion;
    use crate::scalar::inverted::query::{
        BooleanQuery, BoostQuery, FtsQuery, FtsSearchParams, FtsStableRowIdResolver, MatchQuery,
        Occur, Operator, PhraseQuery, collect_query_tokens,
    };
    use crate::scalar::inverted::scorer::{Scorer, idf};
    use crate::scalar::inverted::tokenizer::InvertedIndexParams;
    use crate::scalar::inverted::wand::reqopt::{MULTI_REVERSED_BATCH, REVERSED_BATCH};
    use crate::scalar::lance_format::LanceIndexStore;

    struct MaskPreFilter(Arc<RowAddrMask>);

    #[async_trait::async_trait]
    impl PreFilter for MaskPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }
        fn is_empty(&self) -> bool {
            self.0.is_select_all()
        }
        fn mask(&self) -> Arc<RowAddrMask> {
            self.0.clone()
        }
        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            row_ids.copied().filter(|id| self.0.selected(*id)).collect()
        }
    }

    async fn build_segment(
        docs: &[&str],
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

    #[tokio::test]
    async fn reqopt_bulk_rejects_unsupported_queries_and_prepared_leaves() {
        let (_dir, index) = build_segment(
            &["required alpha beta gamma", "alpha gamma"],
            &[0, 1],
            InvertedIndexParams::default(),
        )
        .await;
        let params = FtsSearchParams::new().with_limit(Some(10));
        let metrics = NoOpMetricsCollector;
        let make_query = |required, should: [FtsQuery; 2]| {
            FtsQuery::Boolean(BooleanQuery::new(
                [(Occur::Must, required)]
                    .into_iter()
                    .chain(should.map(|query| (Occur::Should, query))),
            ))
        };
        let required = || match_leaf("required", Operator::Or, 1.0);
        let alpha = || match_leaf("alpha", Operator::Or, 1.0);
        let beta = || match_leaf("beta", Operator::Or, 1.0);
        let repeated = make_query(required(), [alpha(), alpha()]);
        let (_, mut leaves) = prepare_compound_query(
            std::slice::from_ref(&index),
            &repeated,
            &params,
            &metrics,
            None,
            None,
        )
        .await
        .unwrap();
        assert!(reqopt_bulk::query_eligibility(&repeated, &leaves).is_some());
        let query = Arc::make_mut(&mut leaves[0].query);
        Arc::make_mut(&mut query.scorer)
            .token_docs
            .insert("alpha".into(), 1);
        assert!(reqopt_bulk::query_eligibility(&repeated, &leaves).is_none());

        let cases = [
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, required()),
                (Occur::Must, beta()),
                (Occur::Should, alpha()),
            ])),
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, required()),
                (Occur::Should, match_leaf("alpha beta", Operator::And, 1.0)),
            ])),
            make_query(required(), [alpha(), match_leaf("beta", Operator::Or, 2.0)]),
            make_query(
                required(),
                [alpha(), match_leaf("beta gamma", Operator::Or, 1.0)],
            ),
            make_query(
                required(),
                [
                    alpha(),
                    FtsQuery::Match(
                        MatchQuery::new("bet".into())
                            .with_column(Some("text".into()))
                            .with_last_as_prefix(true),
                    ),
                ],
            ),
            make_query(
                required(),
                [
                    alpha(),
                    FtsQuery::Match(
                        MatchQuery::new("beta".into()).with_column(Some("other".into())),
                    ),
                ],
            ),
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, required()),
                (Occur::Should, alpha()),
                (Occur::Should, beta()),
                (Occur::MustNot, match_leaf("excluded", Operator::Or, 1.0)),
            ])),
        ];
        for query in cases {
            let (_, leaves) = prepare_compound_query(
                std::slice::from_ref(&index),
                &query,
                &params,
                &metrics,
                None,
                None,
            )
            .await
            .unwrap();
            assert!(!leaves.is_empty());
            assert!(
                reqopt_bulk::query_eligibility(&query, &leaves).is_none(),
                "{query:?}"
            );
        }
    }

    #[rstest]
    #[case::below_guard(15, 4, 4, false, true)]
    #[case::at_guard(16, 4, 4, false, true)]
    #[case::above_guard(17, 4, 4, false, false)]
    #[case::filtered_at_guard(16, 4, 4, true, false)]
    #[case::below_per_term_guard(257, 2, 200, false, false)]
    #[case::at_per_term_guard(257, 3, 200, false, true)]
    #[tokio::test]
    async fn reqopt_bulk_partition_guard(
        #[case] required_count: u64,
        #[case] alpha_count: usize,
        #[case] beta_count: usize,
        #[case] filtered: bool,
        #[case] expected_bulk: bool,
    ) {
        let mut docs = vec!["required"; required_count as usize];
        docs[..alpha_count].fill("required alpha");
        docs[alpha_count..alpha_count + beta_count].fill("required beta");
        let row_ids = (0..required_count).collect::<Vec<_>>();
        let (_dir, index) = build_segment(&docs, &row_ids, InvertedIndexParams::default()).await;
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("alpha", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("beta", Operator::Or, 1.0)),
        ]));
        let mask = if filtered {
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(1..required_count))
        } else {
            RowAddrMask::all_rows()
        };
        assert_reqopt_bulk_partition_parity(&index, &query, mask.clone(), expected_bulk, None, 10)
            .await;
        let grouped = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("alpha beta", Operator::Or, 1.0)),
        ]));
        assert_reqopt_bulk_partition_parity(&index, &grouped, mask, expected_bulk, None, 10).await;
    }

    #[rstest]
    #[case::block128(128)]
    #[case::block256(256)]
    #[tokio::test]
    async fn reqopt_bulk_matches_scalar_with_writer_impacts(#[case] block_size: usize) {
        // Optional lists overlap only locally and start in different blocks.
        // Alternate short and long rows to vary BM25 impact norms.
        let total = 7 * block_size + 35;
        let docs = (0..total)
            .map(|doc| {
                let mut text = if doc % 5 == 3 { "other" } else { "required" }.to_owned();
                if (doc < 2 * block_size || doc >= 5 * block_size + 19) && doc % 7 != 0 {
                    text.push_str(" alpha");
                    if doc % 17 == 0 {
                        text.push_str(" alpha alpha");
                    }
                }
                if (block_size + 13..6 * block_size - 7).contains(&doc) && doc % 4 != 1 {
                    text.push_str(" beta");
                    if doc % 11 == 0 {
                        text.push_str(" beta beta");
                    }
                }
                if doc % 3 == 0 {
                    text.push_str(" gamma");
                }
                text.push_str(&" padding".repeat(doc % 7));
                text
            })
            .collect::<Vec<_>>();
        let docs = docs.iter().map(String::as_str).collect::<Vec<_>>();
        let addresses = (0..total as u64).rev().map(|id| id * 2).collect::<Vec<_>>();
        let (_dir, index) = build_segment(
            &docs,
            &addresses,
            InvertedIndexParams::default()
                .block_size(block_size)
                .unwrap()
                .format_version(InvertedListFormatVersion::V3)
                .num_workers(1),
        )
        .await;
        for (terms, expected) in [
            ("alpha beta", true),
            ("gamma alpha beta", true),
            // A removed stop word leaves a gap in the analyzed positions.
            ("alpha the beta", true),
            ("gamma the alpha the beta", true),
            ("alpha missingterm beta", false),
            ("alpha missingterm", false),
            ("alpha beta missingterm", false),
            ("alpha ALPHA", false),
            ("alpha required", false),
            ("alpha beta gamma padding", false),
        ] {
            let query = FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
                (Occur::Should, match_leaf(terms, Operator::Or, 1.0)),
            ]));
            for limit in [1, 10, 100] {
                assert_reqopt_bulk_partition_parity(
                    &index,
                    &query,
                    RowAddrMask::all_rows(),
                    expected,
                    expected.then_some(block_size),
                    limit,
                )
                .await;
            }
        }
        // The driver is shared even when it occurs in both subtotals.
        // Put repeats at different positions to catch reordered additions.
        for (must, terms) in [
            (1, &["alpha", "beta"][..]),
            (1, &["alpha", "beta", "gamma"]),
            (1, &["alpha", "beta", "alpha"]),
            (1, &["alpha", "alpha", "beta"]),
            (1, &["alpha", "REQUIRED"]),
            (1, &["required", "beta", "gamma"]),
            (1, &["alpha", "alpha"]),
            (1, &["alpha", "ALPHA", "alpha"]),
            (1, &["required"]),
            (1, &["required", "required"]),
            (2, &["alpha"]),
            (2, &["alpha", "required", "alpha"]),
            (3, &["required", "beta"]),
        ] {
            let query = FtsQuery::Boolean(BooleanQuery::new(
                (0..must)
                    .map(|_| (Occur::Must, match_leaf("required", Operator::Or, 1.0)))
                    .chain(
                        terms
                            .iter()
                            .map(|term| (Occur::Should, match_leaf(term, Operator::Or, 1.0))),
                    ),
            ));
            for limit in [10, 100] {
                assert_reqopt_bulk_partition_parity(
                    &index,
                    &query,
                    RowAddrMask::all_rows(),
                    true,
                    Some(block_size),
                    limit,
                )
                .await;
            }
        }
    }

    #[rstest]
    #[case::distinct("alpha")]
    #[case::shared("beta")]
    #[case::driver_alias("required")]
    #[tokio::test]
    async fn reqopt_bulk_reverses_batch_for_one_locally_active_optional(#[case] first: &str) {
        let block_size = 128;
        let total = 8 * block_size;
        let docs = (0..total)
            .map(|doc| {
                if doc < block_size {
                    "required alpha beta padding padding padding padding padding"
                } else if doc >= 5 * block_size {
                    "alpha"
                } else if doc >= 4 * block_size {
                    "alpha beta"
                } else if doc == 2 * block_size {
                    // A high-scoring beta hit in the gap before the next
                    // required block. Probing it must cross to that block
                    // without collecting this row or skipping the next one.
                    "beta beta beta beta beta beta beta beta"
                } else if doc == 2 * block_size + 1 {
                    "required required required required beta beta beta beta beta beta beta beta"
                } else if doc % 32 == 0 {
                    "required beta beta beta beta beta beta beta beta"
                } else {
                    "required padding padding padding padding padding"
                }
            })
            .collect::<Vec<_>>();
        let addresses = (0..total as u64).collect::<Vec<_>>();
        let (_dir, index) = build_segment(
            &docs,
            &addresses,
            InvertedIndexParams::default()
                .block_size(block_size)
                .unwrap()
                .format_version(InvertedListFormatVersion::V3)
                .num_workers(1),
        )
        .await;
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf(first, Operator::Or, 1.0)),
            (Occur::Should, match_leaf("beta", Operator::Or, 1.0)),
        ]));
        REVERSED_BATCH.set(false);
        let rows = assert_reqopt_bulk_partition_parity(
            &index,
            &query,
            RowAddrMask::all_rows(),
            true,
            Some(block_size),
            16,
        )
        .await;
        assert!(REVERSED_BATCH.get());
        assert_eq!(rows.first(), Some(&257));
        assert!(!rows.contains(&256));
    }

    #[rstest]
    #[case::block128(128, false)]
    #[case::block256(256, false)]
    #[case::shared128(128, true)]
    #[case::shared256(256, true)]
    #[tokio::test]
    async fn reqopt_bulk_reverses_batch_for_one_necessary_optional(
        #[case] block_size: usize,
        #[case] repeat_beta: bool,
    ) {
        let limit = 8;
        let total = 8 * block_size;
        let late_tie = block_size + 1;
        let must_miss = 2 * block_size;
        let next_block_winner = must_miss + 1;
        let tied = format!(
            "required alpha{}{}",
            " beta".repeat(8),
            " padding".repeat(16)
        );
        let optional_only = format!("alpha{}", " beta".repeat(16));
        let winner = format!(
            "required required required required alpha{}",
            " beta".repeat(12)
        );
        let docs = (0..total)
            .map(|doc| {
                if doc < limit || doc == late_tie {
                    // The first batch establishes a floor that needs beta.
                    tied.as_str()
                } else if doc == must_miss {
                    // Both optional terms match in the gap before the next MUST block.
                    optional_only.as_str()
                } else if doc == next_block_winner {
                    winner.as_str()
                } else if doc >= 5 * block_size {
                    "alpha"
                } else if doc >= 4 * block_size {
                    // Keep both SHOULD posting counts above the bulk guard
                    // without adding probes to the current MUST window.
                    "alpha beta"
                } else if doc % 8 == 0 {
                    "required alpha padding padding padding padding padding padding"
                } else {
                    "required padding padding padding padding padding padding padding"
                }
            })
            .collect::<Vec<_>>();
        // The later tie must replace an earlier hit with a larger row address.
        let addresses = (0..total as u64).rev().collect::<Vec<_>>();
        let (_dir, index) = build_segment(
            &docs,
            &addresses,
            InvertedIndexParams::default()
                .block_size(block_size)
                .unwrap()
                .format_version(InvertedListFormatVersion::V3)
                .num_workers(1),
        )
        .await;
        let mut clauses = vec![
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("alpha", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("beta", Operator::Or, 1.0)),
        ];
        if repeat_beta {
            clauses.push((Occur::Should, match_leaf("beta", Operator::Or, 1.0)));
        }
        let query = FtsQuery::Boolean(BooleanQuery::new(clauses));
        MULTI_REVERSED_BATCH.set(false);
        let rows = assert_reqopt_bulk_partition_parity(
            &index,
            &query,
            RowAddrMask::all_rows(),
            true,
            Some(block_size),
            limit,
        )
        .await;
        assert!(MULTI_REVERSED_BATCH.get());
        assert!(!rows.contains(&addresses[must_miss]));
        let mut expected = vec![addresses[next_block_winner], addresses[late_tie]];
        expected.extend(addresses[2..limit].iter().rev().copied());
        assert_eq!(rows, expected);
    }

    #[tokio::test]
    async fn reqopt_grouped_should_rounds_the_optional_subtotal_first() {
        // All documents have the average length and each matched term occurs
        // once, so every contribution is exactly its IDF.
        let mut docs = ["padding alpha beta"; 5];
        docs[0] = "required alpha beta";
        let (_dir, index) = build_segment(
            &docs,
            &[0, 1, 2, 3, 4],
            InvertedIndexParams::default()
                .format_version(InvertedListFormatVersion::V3)
                .num_workers(1),
        )
        .await;
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("alpha beta", Operator::Or, 1.0)),
        ]));
        let required = idf(1, 5);
        let optional = idf(5, 5);
        let expected = required + (optional + optional);
        assert_ne!(
            expected.to_bits(),
            ((required + optional) + optional).to_bits()
        );
        let dispatched = Arc::new(AtomicBool::new(false));
        let (rows, scores) = reqopt_bulk::DISPATCH_OBSERVER
            .scope(
                dispatched.clone(),
                compound_search(
                    &[index],
                    &query,
                    &FtsSearchParams::new().with_limit(Some(1)),
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                ),
            )
            .await
            .unwrap();
        assert!(dispatched.load(Ordering::Relaxed));
        assert_eq!(rows, [0]);
        assert_eq!(scores[0].to_bits(), expected.to_bits());
    }

    #[tokio::test]
    async fn reqopt_grouped_should_preserves_ties_across_mixed_partitions() {
        let n = 384;
        let docs = vec!["required alpha beta"; n];
        let missing = vec!["required alpha padding"; n];
        let ids = (0..3 * n as u64).rev().collect::<Vec<_>>();
        let config = InvertedIndexParams::default()
            .format_version(InvertedListFormatVersion::V3)
            .num_workers(1);
        let (_a, a) = build_multi_partition_segment(
            &[(&docs, &ids[..n]), (&missing, &ids[n..2 * n])],
            config.clone(),
        )
        .await;
        let (_b, b) = build_segment(&docs, &ids[2 * n..], config).await;
        let indices = [a, b];
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("alpha beta", Operator::Or, 1.0)),
        ]));
        let params = FtsSearchParams::new().with_limit(Some(7));
        let metrics = Arc::new(NoOpMetricsCollector);
        let (_, leaves) =
            prepare_compound_query(&indices, &query, &params, metrics.as_ref(), None, None)
                .await
                .unwrap();
        let eligible = reqopt_bulk::query_eligibility(&query, &leaves).unwrap();
        let mut accepted = 0;
        for (s, index) in indices.iter().enumerate() {
            for (p, part) in index.partitions.iter().enumerate() {
                let loaded = load_compound_partition(
                    s,
                    p,
                    part.clone(),
                    &leaves,
                    Arc::new(RowAddrMask::all_rows()),
                    metrics.clone(),
                    None,
                )
                .await
                .unwrap()
                .unwrap();
                accepted += usize::from(eligible.partition(&loaded.leaves).is_some());
            }
        }
        assert_eq!(accepted, 2);
        for limit in [Some(7), Some(800), None] {
            let params = FtsSearchParams::new().with_limit(limit);
            let actual = compound_search(
                &indices,
                &query,
                &params,
                Arc::new(NoFilter),
                metrics.clone(),
            )
            .await
            .unwrap();
            let reference = compound_search_with_scorer_plan(
                &indices,
                &query,
                &params,
                Arc::new(NoFilter),
                metrics.clone(),
                None,
                Some(0.0),
                None,
                None,
            )
            .await
            .unwrap();
            assert_eq!(actual.0.len(), limit.unwrap_or(3 * n));
            assert_eq!(to_bit_pairs(actual), to_bit_pairs(reference));
        }
    }

    #[tokio::test]
    async fn reqopt_bulk_preserves_floor_ties_and_reloads_deferred_overflow() {
        let limit = 3;
        let ties = limit + SCORE_FLOOR_RESOLUTION_BATCH_SIZE + 1;
        let boundary_docs = ["required padding padding", "alpha beta padding"];
        let tie_docs = vec!["required alpha beta"; ties];
        let tie_addresses = (0..ties as u64).rev().collect::<Vec<_>>();
        let (_dir, index) = build_multi_partition_segment(
            &[
                (&boundary_docs, &[1_000, 1_001]),
                (&tie_docs, &tie_addresses),
            ],
            InvertedIndexParams::default()
                .format_version(InvertedListFormatVersion::V3)
                .num_workers(1),
        )
        .await;
        assert_eq!(index.partitions.len(), 2);

        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("required", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("alpha", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("beta", Operator::Or, 1.0)),
        ]));
        let params = FtsSearchParams::new().with_limit(Some(limit));
        let metrics = Arc::new(NoOpMetricsCollector);
        let mask = Arc::new(RowAddrMask::all_rows());
        let (plan, leaves) = prepare_compound_query(
            std::slice::from_ref(&index),
            &query,
            &params,
            metrics.as_ref(),
            None,
            None,
        )
        .await
        .unwrap();
        let eligibility = reqopt_bulk::query_eligibility(&query, &leaves);
        assert!(eligibility.is_some());

        let collect = async |partition_ordinal: usize, floor, bulk: Option<_>| {
            let partition = load_compound_partition(
                0,
                partition_ordinal,
                index.partitions[partition_ordinal].clone(),
                &leaves,
                mask.clone(),
                metrics.clone(),
                None,
            )
            .await
            .unwrap()
            .unwrap();
            assert!(eligibility.unwrap().partition(&partition.leaves).is_some());
            let required = &partition.leaves[2].postings[0];
            assert!(required.impact_block_size_for_test().is_some());
            let competitive_score = Arc::new(CompetitiveScore::default());
            competitive_score.raise(floor);
            reqopt_bulk::DISPATCHED.set(false);
            let result = collect_single_partition(
                partition,
                &plan,
                mask.as_ref(),
                metrics.as_ref(),
                limit,
                competitive_score,
                bulk,
            )
            .unwrap();
            assert_eq!(reqopt_bulk::DISPATCHED.get(), bulk.is_some());
            result
        };

        let term_weight = |i: usize| {
            let query = &leaves[i].query;
            query.scorer().query_weight(query.tokens().get_token(0))
        };
        // The lone MUST hit has the maximum frequency and minimum length in
        // its impact block. At frequency one the bound equals its exact score.
        let scorer = leaves.last().unwrap().query.scorer();
        let required_floor = term_weight(2) * scorer.doc_weight(1, 3);
        assert!(required_floor > 0.0);
        assert_eq!(
            required_floor.to_bits(),
            (term_weight(2) * scorer.impact_doc_weight_upper_bound(1, 3)).to_bits()
        );
        for bulk in [eligibility, None] {
            let SinglePartitionOutcome::Deferred(result) = collect(0, required_floor, bulk).await
            else {
                panic!("expected deferred row at the MUST bound");
            };
            assert_eq!(result.rows.len(), 1);
            assert_eq!(result.rows[0].score.to_bits(), required_floor.to_bits());
        }

        let optional_score = |i: usize| term_weight(i) * leaves[i].query.scorer().doc_weight(1, 3);
        let tie_floor = required_floor + (optional_score(0) + optional_score(1));
        assert!(tie_floor > required_floor);
        for bulk in [eligibility, None] {
            assert!(matches!(
                collect(1, tie_floor, bulk).await,
                SinglePartitionOutcome::Overflow(_)
            ));
        }

        let prefilter = Arc::new(MaskPreFilter(mask));
        let indices = [index];
        let (rows, scores) = compound_search(
            &indices,
            &query,
            &params,
            prefilter.clone(),
            metrics.clone(),
        )
        .await
        .unwrap();
        let (scalar_rows, scalar_scores) = compound_search_with_scorer_plan(
            &indices,
            &query,
            &params,
            prefilter,
            metrics,
            None,
            Some(tie_floor),
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(rows, (0..limit as u64).collect::<Vec<_>>());
        assert_eq!(rows, scalar_rows);
        assert!(
            scores
                .into_iter()
                .chain(scalar_scores)
                .all(|score| score.to_bits() == tie_floor.to_bits())
        );
    }

    async fn assert_reqopt_bulk_partition_parity(
        index: &Arc<InvertedIndex>,
        query: &FtsQuery,
        mask: RowAddrMask,
        expected_bulk: bool,
        impact_block_size: Option<usize>,
        limit: usize,
    ) -> Vec<u64> {
        let params = FtsSearchParams::new().with_limit(Some(limit));
        let metrics = Arc::new(NoOpMetricsCollector);
        let mask = Arc::new(mask);
        if let Some(block_size) = impact_block_size {
            let (plan, leaves) = prepare_compound_query(
                std::slice::from_ref(index),
                query,
                &params,
                metrics.as_ref(),
                None,
                None,
            )
            .await
            .unwrap();
            let partition = load_compound_partition(
                0,
                0,
                index.partitions[0].clone(),
                &leaves,
                mask.clone(),
                metrics.clone(),
                None,
            )
            .await
            .unwrap()
            .unwrap();
            assert!(
                reqopt_bulk::query_eligibility(query, &leaves)
                    .unwrap()
                    .partition(&partition.leaves)
                    .unwrap()
                    .1
                    > 2 * block_size
            );
            for (leaf, prepared) in partition.leaves.iter().zip(&leaves) {
                assert_eq!(leaf.postings.len(), prepared.query.tokens().len());
                for posting in &leaf.postings {
                    assert_eq!(posting.impact_block_size_for_test(), Some(block_size));
                }
            }

            // Keep the impact kernel on this thread for kernel-local assertions.
            reqopt_bulk::DISPATCHED.set(false);
            collect_single_partition(
                partition,
                &plan,
                mask.as_ref(),
                metrics.as_ref(),
                limit,
                Arc::new(CompetitiveScore::default()),
                reqopt_bulk::query_eligibility(query, &leaves),
            )
            .unwrap();
            assert_eq!(reqopt_bulk::DISPATCHED.get(), expected_bulk);
        }

        let prefilter = Arc::new(MaskPreFilter(mask));
        let dispatched = Arc::new(AtomicBool::new(false));
        let (rows, scores) = reqopt_bulk::DISPATCH_OBSERVER
            .scope(
                dispatched.clone(),
                compound_search(
                    std::slice::from_ref(index),
                    query,
                    &params,
                    prefilter.clone(),
                    metrics.clone(),
                ),
            )
            .await
            .unwrap();
        assert_eq!(dispatched.load(Ordering::Relaxed), expected_bulk);

        dispatched.store(false, Ordering::Relaxed);
        let (scalar_rows, scalar_scores) = reqopt_bulk::DISPATCH_OBSERVER
            .scope(
                dispatched.clone(),
                compound_search_with_scorer_plan(
                    std::slice::from_ref(index),
                    query,
                    &params,
                    prefilter,
                    metrics,
                    None,
                    Some(0.0),
                    None,
                    None,
                ),
            )
            .await
            .unwrap();
        assert!(!dispatched.load(Ordering::Relaxed));
        assert_eq!(rows.len(), limit);
        assert_eq!(rows, scalar_rows);
        assert_eq!(
            scores.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            scalar_scores
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        );
        rows
    }

    async fn build_multi_partition_segment(
        parts: &[(&[&str], &[u64])],
        params: InvertedIndexParams,
    ) -> (TempDir, Arc<InvertedIndex>) {
        let mut dirs = Vec::with_capacity(parts.len());
        let mut subs = Vec::with_capacity(parts.len());
        for &(docs, row_ids) in parts {
            let (dir, idx) = build_segment(docs, row_ids, params.clone()).await;
            dirs.push(dir);
            subs.push(idx);
        }
        let merged_dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
        let merged_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(merged_dir.path()).unwrap(),
            cache.clone(),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let filters = vec![None; subs.len()];
        InvertedIndexBuilder::new(params.memory_limit_mb(0))
            .update_from_segments(
                Box::pin(RecordBatchStreamAdapter::new(schema, stream::empty())),
                merged_store.as_ref(),
                &subs,
                &filters,
            )
            .await
            .unwrap();
        let index = InvertedIndex::load(merged_store, None, &cache)
            .await
            .unwrap();
        drop(dirs);
        (merged_dir, index)
    }

    fn make_boolean(is_must: bool, leaves: impl IntoIterator<Item = FtsQuery>) -> FtsQuery {
        FtsQuery::Boolean(BooleanQuery::new(leaves.into_iter().map(|leaf| {
            let occur = if is_must { Occur::Must } else { Occur::Should };
            (occur, leaf)
        })))
    }

    fn match_leaf(terms: &str, op: Operator, boost: f32) -> FtsQuery {
        FtsQuery::Match(
            MatchQuery::new(terms.to_owned())
                .with_column(Some("text".to_owned()))
                .with_operator(op)
                .with_boost(boost),
        )
    }

    fn to_bit_pairs(rows: (Vec<u64>, Vec<f32>)) -> Vec<(u64, u32)> {
        rows.0
            .into_iter()
            .zip(rows.1.into_iter().map(f32::to_bits))
            .collect()
    }

    async fn assert_exact_parity(
        indices: &[Arc<InvertedIndex>],
        query: &FtsQuery,
        params: &FtsSearchParams,
        prefilter: Arc<dyn PreFilter>,
        expect_folded: bool,
        label: &str,
    ) -> (Vec<u64>, Vec<f32>) {
        let unfolded = compound_search_with_scorer_plan(
            indices,
            query,
            params,
            prefilter.clone(),
            Arc::new(NoOpMetricsCollector),
            None,
            None,
            None,
            None,
        )
        .await
        .unwrap();
        let (actual, dispatched) = track_folded_wand_dispatch(compound_search(
            indices,
            query,
            params,
            prefilter,
            Arc::new(NoOpMetricsCollector),
        ))
        .await;
        let actual = actual.unwrap();
        assert_eq!(dispatched, expect_folded, "{label}: fold dispatch mismatch");
        assert_eq!(
            to_bit_pairs(actual.clone()),
            to_bit_pairs(unfolded),
            "{label}: results must be 0-ULP bit-exact with unfolded scorer"
        );
        actual
    }

    #[rstest]
    #[case::exact_128(128, 65_536, [65_534, 65_518, 65_535])]
    #[case::quantized_256(256, 33_440, [32_755, 32_754, 32_767])]
    #[tokio::test]
    async fn bm25_top_one_keeps_the_strictly_higher_score(
        #[case] block_size: usize,
        #[case] doc_len: usize,
        #[case] frequencies: [usize; 3],
        #[values(false, true)] winner_first: bool,
    ) {
        let params = InvertedIndexParams::default()
            .block_size(block_size)
            .unwrap()
            .num_workers(1);
        // At these lengths the highest frequency in B scores two ULPs below
        // the winner. Visiting A first sets a threshold between those scores.
        let [runner_up, winner, retained] = frequencies.map(|freq| {
            let mut tokens = vec!["needle"; freq];
            tokens.resize(doc_len, "filler");
            tokens.join(" ")
        });
        let (_dir_a, a) = build_segment(&[&runner_up], &[2000], params.clone()).await;
        let (_dir_b, b) = build_segment(&[&winner, &retained], &[1000, 1001], params).await;
        let indices = if winner_first { [b, a] } else { [a, b] };
        let query = match_leaf("needle", Operator::Or, 1.0);
        let search = async |limit| {
            compound_search(
                &indices,
                &query,
                &FtsSearchParams::new().with_limit(limit),
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
        };

        let full = search(None).await;
        assert_eq!(full.0, [1000, 2000, 1001]);
        assert!(full.1[0] > full.1[1] && full.1[1] > full.1[2]);
        let top_one = search(Some(1)).await;
        assert_eq!(to_bit_pairs(top_one), to_bit_pairs(full)[..1]);
    }

    #[rstest]
    #[case::must_2(true, &["alpha", "beta"][..], Some(5))]
    #[case::must_3(true, &["alpha", "beta", "gamma"][..], Some(5))]
    #[case::must_4(true, &["alpha", "beta", "gamma", "delta"][..], Some(5))]
    #[case::should_2(false, &["alpha", "beta"][..], Some(5))]
    #[case::should_3(false, &["alpha", "beta", "gamma"][..], Some(5))]
    #[case::should_4(false, &["alpha", "beta", "gamma", "delta"][..], Some(5))]
    #[case::must_unbounded(true, &["alpha", "beta", "gamma"][..], None)]
    #[case::should_unbounded(false, &["alpha", "beta", "gamma"][..], None)]
    #[tokio::test]
    async fn folded_match_bit_exact_equivalence_multi_partition_and_segment(
        #[case] is_must: bool,
        #[case] terms: &[&str],
        #[case] limit: Option<usize>,
    ) {
        let vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
        let mut docs: Vec<String> = Vec::with_capacity(80);
        for i in 0..80usize {
            let mut words: Vec<String> = vocab
                .iter()
                .enumerate()
                .flat_map(|(bit, &word)| {
                    let count = usize::from((i >> bit) & 1 == 1 || i % (bit + 2) == 0)
                        + usize::from(i % (bit + 3) == 0);
                    std::iter::repeat_n(word.to_owned(), count)
                })
                .collect();
            for p in 0..=(i % 23) {
                words.push(format!("pad{p}"));
            }
            docs.push(words.join(" "));
        }
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let ids: Vec<u64> = (0..80).collect();

        let idx_params = InvertedIndexParams::default()
            .stem(false)
            .remove_stop_words(false);
        let (_d0, seg0) = build_multi_partition_segment(
            &[(&refs[..20], &ids[..20]), (&refs[20..40], &ids[20..40])],
            idx_params.clone(),
        )
        .await;
        let (_d1, seg1) = build_segment(&refs[40..60], &ids[40..60], idx_params.clone()).await;
        let (_d2, seg2) = build_segment(&refs[60..], &ids[60..], idx_params).await;
        assert_eq!(seg0.partition_count(), 2);
        let indices = vec![seg0.clone(), seg1, seg2];

        let query = make_boolean(
            is_must,
            terms.iter().map(|term| match_leaf(term, Operator::Or, 1.0)),
        );
        let search_params = FtsSearchParams::new().with_limit(limit);
        let folded = assert_exact_parity(
            &indices,
            &query,
            &search_params,
            Arc::new(NoFilter),
            true,
            "multi-segment",
        )
        .await;
        assert!(!folded.0.is_empty());

        // Single-segment also matches bare MatchQuery `bm25_search` 0-ULP bit-exactly.
        let single_folded = assert_exact_parity(
            std::slice::from_ref(&seg0),
            &query,
            &search_params,
            Arc::new(NoFilter),
            true,
            "single-segment",
        )
        .await;
        let bare_tokens = Arc::new(collect_query_tokens(
            &terms.join(" "),
            &mut seg0.tokenizer(),
        ));
        let bare = seg0
            .bm25_search(
                bare_tokens,
                Arc::new(search_params),
                if is_must { Operator::And } else { Operator::Or },
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        let mut bare_sorted: Vec<(u64, f32)> = bare.0.into_iter().zip(bare.1).collect();
        bare_sorted.sort_unstable_by(|l, r| r.1.total_cmp(&l.1).then_with(|| l.0.cmp(&r.0)));
        assert_eq!(
            to_bit_pairs(single_folded),
            bare_sorted
                .into_iter()
                .map(|(id, s)| (id, s.to_bits()))
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn folded_match_left_associative_boost_and_token_count_guards_are_bit_exact() {
        let docs = [
            "alpha beta gamma",
            "alpha alpha beta gamma",
            "alpha beta beta gamma",
            "alpha gamma",
            "beta gamma",
            "alpha beta",
        ];
        let ids: Vec<u64> = (0..docs.len() as u64).collect();
        let (_dir, index) = build_segment(
            &docs,
            &ids,
            InvertedIndexParams::default()
                .stem(false)
                .remove_stop_words(false),
        )
        .await;
        let indices = vec![index];
        let params = FtsSearchParams::new().with_limit(Some(5));

        let cases: Vec<(&str, FtsQuery, bool)> = vec![
            // Positive: single-clause Boolean with non-unit boost (bit-exact `s * 1.5`).
            (
                "single_clause_boost_1_5",
                make_boolean(true, [match_leaf("alpha beta", Operator::And, 1.5)]),
                true,
            ),
            // Positive: left-nested `((alpha + beta) + gamma)` is 0-ULP bit-exact.
            (
                "left_nested_must",
                make_boolean(
                    true,
                    [
                        make_boolean(
                            true,
                            [
                                match_leaf("alpha", Operator::Or, 1.0),
                                match_leaf("beta", Operator::Or, 1.0),
                            ],
                        ),
                        match_leaf("gamma", Operator::Or, 1.0),
                    ],
                ),
                true,
            ),
            // Negative: right-nested `alpha + (beta + gamma)` stays unfolded for 0-ULP exactness.
            (
                "right_nested_must",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        make_boolean(
                            true,
                            [
                                match_leaf("beta", Operator::Or, 1.0),
                                match_leaf("gamma", Operator::Or, 1.0),
                            ],
                        ),
                    ],
                ),
                false,
            ),
            // Negative: multi-leaf non-unit equal boost stays unfolded for 0-ULP exactness.
            (
                "multi_leaf_boost_1_5",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 1.5),
                        match_leaf("beta", Operator::Or, 1.5),
                    ],
                ),
                false,
            ),
            (
                "multi_leaf_boost_2_0",
                make_boolean(
                    false,
                    [
                        match_leaf("alpha", Operator::Or, 2.0),
                        match_leaf("beta", Operator::Or, 2.0),
                    ],
                ),
                false,
            ),
            // Negative: multi-token leaves in multi-leaf Boolean (both mismatched and matching op).
            (
                "mismatched_must_or_leaf",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha beta", Operator::Or, 1.0),
                        match_leaf("gamma", Operator::Or, 1.0),
                    ],
                ),
                false,
            ),
            (
                "mismatched_should_and_leaf",
                make_boolean(
                    false,
                    [
                        match_leaf("alpha beta", Operator::And, 1.0),
                        match_leaf("gamma", Operator::Or, 1.0),
                    ],
                ),
                false,
            ),
            (
                "multi_token_multi_leaf_and",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha beta", Operator::And, 1.0),
                        match_leaf("gamma", Operator::Or, 1.0),
                    ],
                ),
                false,
            ),
        ];

        for (label, query, expect_folded) in cases {
            assert_exact_parity(
                &indices,
                &query,
                &params,
                Arc::new(NoFilter),
                expect_folded,
                label,
            )
            .await;
        }
    }

    #[tokio::test]
    async fn folded_match_ngram_and_json_tokenizers_are_post_analysis_and_bit_exact() {
        // 1. NGram bigram index: single-token leaves ("ab", "cd") fold without generating
        //    cross-boundary bigrams ("b ", " c"), while multi-token leaves ("abcd", "efgh")
        //    stay unfolded for 0-ULP bit-exactness.
        let ngram_docs = ["ab cd", "ab xx", "yy cd", "b c", "abcd efgh", "ab ef"];
        let ids: Vec<u64> = (0..ngram_docs.len() as u64).collect();
        let (_d_ngram, ngram_idx) = build_segment(
            &ngram_docs,
            &ids,
            InvertedIndexParams::default()
                .base_tokenizer("ngram".to_owned())
                .ngram_min_length(2)
                .ngram_max_length(2)
                .with_position(false),
        )
        .await;
        let ngram_indices = vec![ngram_idx];
        let params = FtsSearchParams::new().with_limit(Some(10));

        for is_must in [true, false] {
            let single_bigram_leaves = make_boolean(
                is_must,
                [
                    match_leaf("ab", Operator::Or, 1.0),
                    match_leaf("cd", Operator::Or, 1.0),
                ],
            );
            let res = assert_exact_parity(
                &ngram_indices,
                &single_bigram_leaves,
                &params,
                Arc::new(NoFilter),
                true,
                "ngram single-token leaves",
            )
            .await;
            assert!(
                !res.0.contains(&3),
                "cross-boundary doc 'b c' must not match post-analysis fold"
            );
        }
        let multi_bigram_leaves = make_boolean(
            false,
            [
                match_leaf("abcd", Operator::Or, 1.0),
                match_leaf("efgh", Operator::Or, 1.0),
            ],
        );
        assert_exact_parity(
            &ngram_indices,
            &multi_bigram_leaves,
            &params,
            Arc::new(NoFilter),
            false,
            "ngram multi-token leaves stay unfolded for 0-ULP exactness",
        )
        .await;

        // 2. JSON tokenizer: post-analysis structured path leaves fold bit-exactly.
        let json_docs = [
            r#"{"a":{"b":"fox"},"c":{"d":"dog"}}"#,
            r#"{"a":{"b":"fox"},"c":{"d":"cat"}}"#,
            r#"{"a":{"b":"wolf"},"c":{"d":"dog"}}"#,
            r#"{"a":{"b":"dog"},"c":{"d":"fox"}}"#,
        ];
        let json_ids: Vec<u64> = (0..json_docs.len() as u64).collect();
        let (_d_json, json_idx) = build_segment(
            &json_docs,
            &json_ids,
            InvertedIndexParams::default()
                .lance_tokenizer("json".to_owned())
                .stem(false)
                .remove_stop_words(false),
        )
        .await;
        let json_indices = vec![json_idx];
        let leaf_ab = FtsQuery::Match(
            MatchQuery::new("fox".to_owned())
                .with_column(Some("text".to_owned()))
                .with_json_path("a.b")
                .unwrap(),
        );
        let leaf_cd = FtsQuery::Match(
            MatchQuery::new("dog".to_owned())
                .with_column(Some("text".to_owned()))
                .with_json_path("c.d")
                .unwrap(),
        );
        for (is_must, expected_ids) in [(true, vec![0]), (false, vec![0, 1, 2])] {
            let query = make_boolean(is_must, [leaf_ab.clone(), leaf_cd.clone()]);
            let res = assert_exact_parity(
                &json_indices,
                &query,
                &params,
                Arc::new(NoFilter),
                true,
                "json structured path leaves",
            )
            .await;
            let mut got = res.0;
            got.sort_unstable();
            assert_eq!(got, expected_ids);
        }

        // Malformed JSON syntax in a later leaf must still error even if an earlier leaf is empty.
        let bad_query = make_boolean(
            true,
            [
                FtsQuery::Match(
                    MatchQuery::new("   ".to_owned())
                        .with_column(Some("text".to_owned()))
                        .with_json_path("a.b")
                        .unwrap(),
                ),
                match_leaf("not_a_json_triple", Operator::Or, 1.0),
            ],
        );
        let err = compound_search(
            &json_indices,
            &bad_query,
            &params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }

    #[tokio::test]
    async fn folded_match_duplicates_stopwords_and_oov_are_bit_exact() {
        let docs = [
            "alpha beta",
            "alpha alpha beta",
            "alpha gamma",
            "beta gamma",
            "alpha",
        ];
        let ids: Vec<u64> = (0..docs.len() as u64).collect();
        let (_dir, index) = build_segment(
            &docs,
            &ids,
            InvertedIndexParams::default()
                .stem(false)
                .remove_stop_words(true),
        )
        .await;
        let indices = vec![index];
        let params = FtsSearchParams::new().with_limit(Some(10));

        let cases = [
            (
                "dup_must",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        match_leaf("alpha", Operator::Or, 1.0),
                    ],
                ),
            ),
            (
                "dup_should",
                make_boolean(
                    false,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        match_leaf("alpha", Operator::Or, 1.0),
                    ],
                ),
            ),
            (
                "stopword_must_empty",
                make_boolean(
                    true,
                    [
                        match_leaf("the", Operator::Or, 1.0),
                        match_leaf("alpha", Operator::Or, 1.0),
                    ],
                ),
            ),
            (
                "stopword_should_survives",
                make_boolean(
                    false,
                    [
                        match_leaf("the", Operator::Or, 1.5),
                        match_leaf("alpha", Operator::Or, 1.5),
                    ],
                ),
            ),
            (
                "stopword_should_all_empty",
                make_boolean(
                    false,
                    [
                        match_leaf("the", Operator::Or, 1.0),
                        match_leaf("   ", Operator::Or, 1.0),
                    ],
                ),
            ),
            (
                "stopword_should_single_multi_token_and",
                make_boolean(
                    false,
                    [
                        match_leaf("the", Operator::Or, 1.0),
                        match_leaf("alpha beta", Operator::And, 1.0),
                    ],
                ),
            ),
            (
                "oov_should_stays_folded",
                make_boolean(
                    false,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        match_leaf("nonexistentoov", Operator::Or, 1.0),
                    ],
                ),
            ),
        ];
        for (label, query) in cases {
            assert_exact_parity(&indices, &query, &params, Arc::new(NoFilter), true, label).await;
        }

        // Incomplete base_scorer must still error even when an earlier MUST leaf is a stopword.
        let stopword_must = make_boolean(
            true,
            [
                match_leaf("the", Operator::Or, 1.0),
                match_leaf("alpha", Operator::Or, 1.0),
            ],
        );
        let err = compound_search_with_base_scorer(
            &indices,
            &stopword_must,
            &params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Arc::new(MemBM25Scorer::new(10, 5, HashMap::new())),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("alpha"), "{err}");
    }

    #[tokio::test]
    async fn folded_match_ties_prefilter_floor_stable_prepared_and_prewarmed() {
        // 3 segments of identical docs -> exercises bounded streaming multi-segment
        // merge and Ambiguous cutoff tie-break across all 3 segments.
        let docs = vec!["alpha beta"; 10];
        let idx_params = InvertedIndexParams::default()
            .stem(false)
            .remove_stop_words(false);
        let (_d0, seg0) =
            build_segment(&docs, &(200..210).collect::<Vec<_>>(), idx_params.clone()).await;
        let (_d1, seg1) =
            build_segment(&docs, &(10..20).collect::<Vec<_>>(), idx_params.clone()).await;
        let (_d2, seg2) = build_segment(&docs, &(100..110).collect::<Vec<_>>(), idx_params).await;
        let indices = vec![seg0, seg1, seg2];
        let params = FtsSearchParams::new().with_limit(Some(5));

        let must_query = make_boolean(
            true,
            [
                match_leaf("alpha", Operator::Or, 1.0),
                match_leaf("beta", Operator::Or, 1.0),
            ],
        );
        let should_query = make_boolean(
            false,
            [
                match_leaf("alpha", Operator::Or, 1.0),
                match_leaf("beta", Operator::Or, 1.0),
            ],
        );

        // 1. Cutoff tie across 3 segments selects lowest 5 row IDs [10..15].
        let tied = assert_exact_parity(
            &indices,
            &must_query,
            &params,
            Arc::new(NoFilter),
            true,
            "3-segment tie",
        )
        .await;
        assert_eq!(tied.0, vec![10, 11, 12, 13, 14]);

        // 2. Selective prefilter (triggers flat_search for OR).
        let allow_mask = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            12_u64, 105_u64, 209_u64,
        ])));
        let pf_res = assert_exact_parity(
            &indices,
            &should_query,
            &params,
            Arc::new(MaskPreFilter(allow_mask)),
            true,
            "selective prefilter",
        )
        .await;
        assert_eq!(pf_res.0, vec![12, 105, 209]);

        // 3. Initial score floor (at-floor and strictly above-floor) + prepared_leaves.
        let tie_score = tied.1[0];
        let stats = prepare_fts_global_statistics(&indices, &must_query, &params, None)
            .await
            .unwrap();
        let at_floor = compound_search_with_base_scorer_and_score_floor(
            &indices,
            &must_query,
            &params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            stats.scorer().clone(),
            tie_score,
        )
        .await
        .unwrap();
        assert_eq!(to_bit_pairs(at_floor), to_bit_pairs(tied.clone()));
        let above_floor = compound_search_with_base_scorer_and_score_floor(
            &indices,
            &must_query,
            &params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            stats.scorer().clone(),
            tie_score.next_up(),
        )
        .await
        .unwrap();
        assert!(above_floor.0.is_empty());

        let prepared_leaves: Vec<Arc<PreparedBm25Query>> = stats
            .query_leaves()
            .iter()
            .map(|leaf| match leaf {
                crate::scalar::inverted::PreparedFtsQueryLeaf::Match(q)
                | crate::scalar::inverted::PreparedFtsQueryLeaf::Phrase(q) => Arc::new(q.clone()),
            })
            .collect();
        let (prepared_res, dispatched) =
            track_folded_wand_dispatch(compound_search_prepared_leaves(
                &indices,
                &must_query,
                &params,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                &prepared_leaves,
            ))
            .await;
        assert!(dispatched);
        assert_eq!(to_bit_pairs(prepared_res.unwrap()), to_bit_pairs(tied));

        // 4. Stable row IDs with reversed logical order.
        let reversed_resolver = FtsStableRowIdResolver::RowAddresses(Arc::new(|_fragments| {
            Box::pin(async {
                Ok(Arc::new(|stored: u64| Ok(Some(1_000 - stored)))
                    as crate::scalar::inverted::query::FtsStableRowIdFn)
            })
        }));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let unfolded_stable = compound_search_with_scorer_plan(
            &indices,
            &must_query,
            &params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            None,
            None,
            Some(StableCompoundSearch {
                resolver: reversed_resolver.clone(),
                pool: pool.clone(),
            }),
        )
        .await
        .unwrap();
        let (folded_stable, dispatched) =
            track_folded_wand_dispatch(compound_search_with_stable_row_ids(
                &indices,
                &must_query,
                &params,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                None,
                reversed_resolver,
                pool,
            ))
            .await;
        let folded_stable = folded_stable.unwrap();
        assert!(dispatched);
        assert_eq!(folded_stable.0, vec![209, 208, 207, 206, 205]);
        assert_eq!(to_bit_pairs(folded_stable), to_bit_pairs(unfolded_stable));

        // 5. Prewarmed single-pass resident OR across all 3 segments.
        for index in &indices {
            index.prewarm().await.unwrap();
        }
        let resident_or = assert_exact_parity(
            &indices,
            &should_query,
            &params,
            Arc::new(NoFilter),
            true,
            "prewarmed resident OR",
        )
        .await;
        assert_eq!(resident_or.0, vec![10, 11, 12, 13, 14]);
    }

    #[tokio::test]
    async fn folded_match_negative_controls_stay_unfolded() {
        let docs = [
            "alpha beta gamma blocked",
            "alpha beta gamma",
            "alphx beta",
            "alpha",
            "beta",
        ];
        let ids: Vec<u64> = (0..docs.len() as u64).collect();
        let (_dir, index) = build_segment(
            &docs,
            &ids,
            InvertedIndexParams::default()
                .stem(false)
                .remove_stop_words(false)
                .with_position(true),
        )
        .await;
        let indices = vec![index];
        let default_params = FtsSearchParams::new().with_limit(Some(5));

        let cases: Vec<(&str, FtsQuery, FtsSearchParams)> = vec![
            (
                "fuzzy_explicit",
                make_boolean(
                    true,
                    [
                        FtsQuery::Match(
                            MatchQuery::new("alpha".to_owned())
                                .with_column(Some("text".to_owned()))
                                .with_fuzziness(Some(1)),
                        ),
                        match_leaf("beta", Operator::Or, 1.0),
                    ],
                ),
                default_params.clone(),
            ),
            (
                "fuzzy_auto",
                make_boolean(
                    true,
                    [
                        FtsQuery::Match(
                            MatchQuery::new("alpha".to_owned())
                                .with_column(Some("text".to_owned()))
                                .with_fuzziness(None),
                        ),
                        match_leaf("beta", Operator::Or, 1.0),
                    ],
                ),
                default_params.clone(),
            ),
            (
                "different_columns",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        FtsQuery::Match(
                            MatchQuery::new("beta".to_owned())
                                .with_column(Some("other".to_owned())),
                        ),
                    ],
                ),
                default_params.clone(),
            ),
            (
                "different_boosts",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        match_leaf("beta", Operator::Or, 2.0),
                    ],
                ),
                default_params.clone(),
            ),
            (
                "zero_boost",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 0.0),
                        match_leaf("beta", Operator::Or, 0.0),
                    ],
                ),
                default_params.clone(),
            ),
            (
                "must_not",
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Must, match_leaf("alpha", Operator::Or, 1.0)),
                    (Occur::MustNot, match_leaf("blocked", Operator::Or, 1.0)),
                ])),
                default_params.clone(),
            ),
            (
                "boost_query",
                FtsQuery::Boost(BoostQuery::new(
                    match_leaf("alpha", Operator::Or, 1.0),
                    match_leaf("blocked", Operator::Or, 1.0),
                    Some(0.5),
                )),
                default_params.clone(),
            ),
            (
                "phrase_in_boolean",
                make_boolean(
                    true,
                    [
                        FtsQuery::Phrase(
                            PhraseQuery::new("alpha beta".to_owned())
                                .with_column(Some("text".to_owned())),
                        ),
                        match_leaf("gamma", Operator::Or, 1.0),
                    ],
                ),
                default_params.clone(),
            ),
            (
                "mixed_must_and_should",
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Must, match_leaf("alpha", Operator::Or, 1.0)),
                    (Occur::Should, match_leaf("gamma", Operator::Or, 1.0)),
                ])),
                default_params.clone(),
            ),
            (
                "non_unit_wand_factor",
                make_boolean(
                    true,
                    [
                        match_leaf("alpha", Operator::Or, 1.0),
                        match_leaf("beta", Operator::Or, 1.0),
                    ],
                ),
                default_params.clone().with_wand_factor(1.5),
            ),
        ];

        for (label, query, params) in cases {
            assert_exact_parity(&indices, &query, &params, Arc::new(NoFilter), false, label).await;
        }

        // Synthetic zero-weight base_scorer for a present term must stay unfolded.
        let zero_weight_query = make_boolean(
            true,
            [
                match_leaf("alpha", Operator::Or, 1.0),
                match_leaf("beta", Operator::Or, 1.0),
            ],
        );
        let zero_scorer = Arc::new(MemBM25Scorer::new(
            20,
            5,
            HashMap::from([("alpha".to_owned(), 0), ("beta".to_owned(), 3)]),
        ));
        let unfolded = compound_search_with_scorer_plan(
            &indices,
            &zero_weight_query,
            &default_params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            Some(zero_scorer.clone()),
            None,
            None,
            None,
        )
        .await
        .unwrap();
        let (actual, dispatched) = track_folded_wand_dispatch(compound_search_with_base_scorer(
            &indices,
            &zero_weight_query,
            &default_params,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            zero_scorer,
        ))
        .await;
        assert!(!dispatched);
        assert_eq!(to_bit_pairs(actual.unwrap()), to_bit_pairs(unfolded));
    }

    async fn assert_tie_rerun(
        indices: &[Arc<InvertedIndex>],
        query: &FtsQuery,
        limit: usize,
        expect_rerun: bool,
        label: &str,
    ) -> (Vec<u64>, Vec<f32>) {
        let params = FtsSearchParams::new().with_limit(Some(limit));
        let (res, rerun) = track_folded_after_search(assert_exact_parity(
            indices,
            query,
            &params,
            Arc::new(NoFilter),
            true,
            label,
        ))
        .await;
        assert_eq!(rerun, expect_rerun, "{label}: unexpected tie rerun");
        res
    }

    #[rstest]
    #[case::block128(128)]
    #[case::block256(256)]
    #[tokio::test]
    async fn folded_and_ordered_single_partition_skips_tie_rerun(#[case] block_size: usize) {
        let docs: Vec<&str> = (0..300)
            .map(|i| match i {
                5 | 145 | 275 => "alpha alpha beta common",
                _ if i % 20 == 0 => "rare alpha beta common",
                _ if i % 20 == 19 => "alpha common pad0 pad1",
                _ => "alpha beta common pad0",
            })
            .collect();
        let row_ids: Vec<u64> = (0..300u64).map(|i| 100 + i * 2).collect();
        let idx_params = InvertedIndexParams::default()
            .stem(false)
            .remove_stop_words(false)
            .block_size(block_size)
            .unwrap()
            .format_version(InvertedListFormatVersion::V3)
            .num_workers(1);
        let (_dir, index) = build_segment(&docs, &row_ids, idx_params).await;
        let indices = std::slice::from_ref(&index);
        let pair = make_boolean(
            true,
            [
                match_leaf("alpha", Operator::Or, 1.0),
                match_leaf("beta", Operator::Or, 1.0),
            ],
        );

        // Cold: reruns on cutoff tie without triggering ordered validation.
        let params10 = FtsSearchParams::new().with_limit(Some(10));
        let ((cold, cold_dispatched), cold_rerun) =
            track_folded_after_search(track_folded_wand_dispatch(compound_search(
                indices,
                &pair,
                &params10,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )))
            .await;
        let cold = cold.unwrap();
        assert!(cold_dispatched && cold_rerun);
        let part_docs = index.partitions[0].docs.modern().unwrap();
        assert!(!part_docs.prewarm_status().ascending_addresses_ready);
        assert!(
            part_docs
                .resident_address_projection()
                .is_none_or(|p| p.ordered_validation_visited_docs() == 0)
        );

        // Warm ordered single partition: skips rerun across narrow, wide, and prefilter.
        index.prewarm().await.unwrap();
        let warm = assert_tie_rerun(indices, &pair, 10, false, "warm narrow").await;
        assert_eq!(to_bit_pairs(warm.clone()), to_bit_pairs(cold));
        assert_eq!(warm.0[..3], [110, 390, 650]);
        assert_eq!(warm.1[8].to_bits(), warm.1[9].to_bits());

        let wide_q = make_boolean(
            true,
            [
                match_leaf("rare", Operator::Or, 1.0),
                match_leaf("alpha", Operator::Or, 1.0),
                match_leaf("common", Operator::Or, 1.0),
            ],
        );
        let wide = assert_tie_rerun(indices, &wide_q, 10, false, "warm wide").await;
        assert_eq!(wide.1[0].to_bits(), wide.1[9].to_bits());

        let allow = Arc::new(MaskPreFilter(Arc::new(RowAddrMask::from_allowed(
            RowAddrTreeMap::from_iter(row_ids.iter().step_by(3).copied()),
        ))));
        let (_, pf_rerun) = track_folded_after_search(assert_exact_parity(
            indices,
            &pair,
            &params10,
            allow,
            true,
            "warm prefilter",
        ))
        .await;
        assert!(!pf_rerun);
    }

    #[tokio::test]
    async fn folded_and_tie_falls_back_on_unordered_and_excluded_boundaries() {
        let idx_params = InvertedIndexParams::default()
            .stem(false)
            .remove_stop_words(false)
            .num_workers(1);
        let pair = make_boolean(
            true,
            [
                match_leaf("alpha", Operator::Or, 1.0),
                match_leaf("beta", Operator::Or, 1.0),
            ],
        );

        // Unordered [30, 20, 10], K=1: Pass 1 retains {30, 20}; rerun recovers 10.
        let (_uo_dir, unordered) = build_segment(
            &["alpha beta", "alpha beta", "alpha beta", "gamma"],
            &[30, 20, 10, 40],
            idx_params.clone(),
        )
        .await;
        unordered.prewarm().await.unwrap();
        let uo = assert_tie_rerun(&[unordered], &pair, 1, true, "unordered").await;
        assert_eq!(uo.0, [10]);

        // Multi-partition (internally Ordered) and multi-segment both rerun.
        let tied = ["alpha beta"; 10];
        let high: Vec<u64> = (100..110).collect();
        let low: Vec<u64> = (10..20).collect();
        let (_mp_dir, multi_part) =
            build_multi_partition_segment(&[(&tied, &high), (&tied, &low)], idx_params.clone())
                .await;
        assert_eq!(multi_part.partition_count(), 2);
        multi_part.prewarm().await.unwrap();
        let mp = assert_tie_rerun(&[multi_part], &pair, 5, true, "multi-partition").await;
        assert_eq!(mp.0, [10, 11, 12, 13, 14]);

        let (_s0_dir, seg0) = build_segment(&tied, &high, idx_params.clone()).await;
        let (_s1_dir, seg1) = build_segment(&tied, &low, idx_params.clone()).await;
        seg0.prewarm().await.unwrap();
        seg1.prewarm().await.unwrap();
        let ms = assert_tie_rerun(&[seg0.clone(), seg1], &pair, 5, true, "multi-segment").await;
        assert_eq!(ms.0, [10, 11, 12, 13, 14]);

        // Non-unit boost collapse: r1 < r2 collapse to f32::from_bits(1), so rerun recovers 10.
        let (_b_dir, boost_idx) = build_segment(
            &["alpha beta pad", "alpha beta", "alpha beta", "gamma"],
            &[10, 20, 30, 40],
            idx_params,
        )
        .await;
        boost_idx.prewarm().await.unwrap();
        let boost = f32::from_bits(1);
        let boost_q = make_boolean(true, [match_leaf("alpha beta", Operator::And, boost)]);
        let b_res = assert_tie_rerun(&[boost_idx], &boost_q, 1, true, "non-unit boost").await;
        assert_eq!(b_res.0, [10]);
        assert_eq!(b_res.1[0].to_bits(), boost.to_bits());

        // External score_floor reruns on the same prewarmed single partition that skips without a floor.
        let base = assert_tie_rerun(std::slice::from_ref(&seg0), &pair, 5, false, "no-floor").await;
        let params5 = FtsSearchParams::new().with_limit(Some(5));
        let stats =
            prepare_fts_global_statistics(std::slice::from_ref(&seg0), &pair, &params5, None)
                .await
                .unwrap();
        let ((floor_res, floor_dispatched), floor_rerun) = track_folded_after_search(
            track_folded_wand_dispatch(compound_search_with_base_scorer_and_score_floor(
                std::slice::from_ref(&seg0),
                &pair,
                &params5,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                stats.scorer().clone(),
                base.1[0],
            )),
        )
        .await;
        assert!(floor_dispatched && floor_rerun);
        assert_eq!(to_bit_pairs(floor_res.unwrap()), to_bit_pairs(base));
    }

    #[tokio::test]
    async fn multi_partition_compound_concurrent_matches_serial() {
        let part0 = vec![
            "alpha beta gamma delta",
            "alpha beta epsilon",
            "alpha zeta",
            "beta gamma",
        ];
        let part1 = vec![
            "alpha beta gamma",
            "alpha beta gamma gamma",
            "delta epsilon",
            "alpha delta",
        ];
        let part2 = vec![
            "alpha beta theta",
            "alpha beta gamma delta epsilon",
            "gamma delta",
            "beta theta",
        ];
        let part3 = vec![
            "alpha beta",
            "alpha beta gamma",
            "alpha beta delta",
            "epsilon theta",
        ];
        let ids0: Vec<u64> = (0..4).collect();
        let ids1: Vec<u64> = (4..8).collect();
        let ids2: Vec<u64> = (8..12).collect();
        let ids3: Vec<u64> = (12..16).collect();
        let config = InvertedIndexParams::default()
            .format_version(InvertedListFormatVersion::V3)
            .num_workers(1);
        let (_dir, index) = build_multi_partition_segment(
            &[
                (&part0, &ids0),
                (&part1, &ids1),
                (&part2, &ids2),
                (&part3, &ids3),
            ],
            config,
        )
        .await;
        assert_eq!(index.partition_count(), 4);

        // 2 MUST + 1 SHOULD stays unfolded and exercises multi-partition
        // `compound_search_with_scorer_plan` across `lance-cpu` chunks.
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("alpha", Operator::Or, 1.0)),
            (Occur::Must, match_leaf("beta", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("gamma", Operator::Or, 1.0)),
        ]));
        for limit in [6usize, 7usize] {
            let params = FtsSearchParams::new().with_limit(Some(limit));
            let (baseline_res, dispatched) = track_folded_wand_dispatch(compound_search(
                std::slice::from_ref(&index),
                &query,
                &params,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            ))
            .await;
            assert!(!dispatched);
            let baseline = to_bit_pairs(baseline_res.unwrap());
            assert_eq!(baseline.len(), limit);

            // Deterministically exercise both the single-`spawn_cpu` fast path
            // (`workers = 1` -> `chunk_size = 4 >= 4`) and the multi-chunk
            // `buffer_unordered` path (`workers = 2` -> `chunk_size = 2 < 4`).
            for workers in [1usize, 2usize] {
                let res = lance_core::utils::tokio::with_compute_concurrency(
                    std::num::NonZeroUsize::new(workers).unwrap(),
                    compound_search(
                        std::slice::from_ref(&index),
                        &query,
                        &params,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                    ),
                )
                .await
                .unwrap();
                assert_eq!(to_bit_pairs(res), baseline);
            }

            // Also run 32 concurrent searches simultaneously and assert
            // bit-exact determinism under shared `MODERN_SEARCHES` pressure.
            let tasks = (0..32).map(|_| {
                let index = index.clone();
                let query = query.clone();
                let params = params.clone();
                tokio::spawn(async move {
                    compound_search(
                        &[index],
                        &query,
                        &params,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                    )
                    .await
                })
            });
            for result in futures::future::try_join_all(tasks).await.unwrap() {
                assert_eq!(to_bit_pairs(result.unwrap()), baseline);
            }
        }
    }

    #[tokio::test]
    async fn multi_partition_compound_over_16_partitions_matches_with_compute_concurrency() {
        let num_partitions = 20usize;
        let part_docs: Vec<Vec<&str>> = (0..num_partitions)
            .map(|p| {
                if p % 2 == 0 {
                    vec!["alpha beta gamma", "alpha beta delta"]
                } else {
                    vec!["alpha beta", "alpha beta gamma gamma"]
                }
            })
            .collect();
        let part_ids: Vec<Vec<u64>> = (0..num_partitions)
            .map(|p| vec![(p * 2) as u64, (p * 2 + 1) as u64])
            .collect();
        let specs: Vec<(&[&str], &[u64])> = part_docs
            .iter()
            .zip(part_ids.iter())
            .map(|(d, ids)| (d.as_slice(), ids.as_slice()))
            .collect();
        let config = InvertedIndexParams::default()
            .format_version(InvertedListFormatVersion::V3)
            .num_workers(1);
        let (_dir, index) = build_multi_partition_segment(&specs, config).await;
        assert_eq!(index.partition_count(), num_partitions);

        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, match_leaf("alpha", Operator::Or, 1.0)),
            (Occur::Must, match_leaf("beta", Operator::Or, 1.0)),
            (Occur::Should, match_leaf("gamma", Operator::Or, 1.0)),
        ]));
        let params = FtsSearchParams::new().with_limit(Some(10));
        let baseline = to_bit_pairs(
            compound_search(
                std::slice::from_ref(&index),
                &query,
                &params,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap(),
        );
        assert_eq!(baseline.len(), 10);

        // With `num_partitions = 20 > DEFAULT_FTS_SEARCH_CHUNK (16)` and
        // `workers = 1`, `compound_scheduling` returns `(16, 1)` and executes
        // two chunks sequentially via `buffer_unordered(1)`.
        let constrained = to_bit_pairs(
            lance_core::utils::tokio::with_compute_concurrency(
                std::num::NonZeroUsize::new(1).unwrap(),
                compound_search(
                    std::slice::from_ref(&index),
                    &query,
                    &params,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                ),
            )
            .await
            .unwrap(),
        );
        assert_eq!(constrained, baseline);
    }
}
