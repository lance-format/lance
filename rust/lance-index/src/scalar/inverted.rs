// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Full-text search: inverted index construction, storage and querying.
//!
//! # Ordering and cutoffs in a bounded search
//!
//! A bounded query -- one with a `limit`, or paging with `limit` and `offset`
//! -- is cut **four** separate times, and each cut ranks on the identity it
//! has in hand, which is not the same identity at every level. Most ordering
//! bugs in this subsystem come from reasoning about one of them in isolation,
//! so they are listed here together; the detail lives in each level's own doc
//! comment.
//!
//! | # | level | where | ranks a tie by |
//! |---|-------|-------|----------------|
//! | 1 | per-partition top-k | `wand::collector::TopKCollector` | posting doc id ascending -- the resolved `_rowaddr` under search-after |
//! | 2 | cross-partition merge | `index::search_candidates` (`ScoredPartitionDoc`, `RankedScoredDoc`) | `(partition ordinal, doc id)`, or the stored identifier |
//! | 3 | cross-segment merge | `lance::io::exec::fts::segments` (`RankedSegmentDoc`) | `(segment ordinal, rank within that segment)` |
//! | 4 | the plan's sort + fetch | `lance::dataset::scanner::fts::fts_score_sort_exprs` | `_rowaddr` ascending |
//!
//! ## The invariant
//!
//! **A bounded result must be a prefix of the order it is finally emitted
//! in.** Equivalently: every cut must rank on the same key as the order above
//! it.
//!
//! When a lower cut ranks on a different key it can discard a document that
//! the order above would have placed *higher* than one it kept, and nothing
//! above can recover it -- the document never arrives. Two symptoms follow,
//! and they are the ones worth recognising:
//!
//! * paging skips and repeats rows, because the prefix returned for `limit`
//!   is not the first `limit` of the answer returned for a larger one;
//! * the top-k is a legitimate top-k *by score* but not the top-k by the
//!   order the caller is shown.
//!
//! Both only bite on **exactly equal** scores, which is why they hide in
//! ordinary testing. Such scores are not a corner case here: for a
//! single-term query BM25 is a function of the term frequency and a document
//! length quantized to a `u8` norm code, so the number of distinct scores a
//! term can produce is bounded however many documents match, and a common
//! term over short documents ties in the thousands.
//!
//! ## Score alone is never the key
//!
//! [`ScoredDoc`](builder::ScoredDoc) implements `Ord` as
//! `self.score.cmp(&other.score)` and nothing else. Every level above wraps it
//! in a type that adds a tiebreak -- `RankedScoredDoc`, `ScoredPartitionDoc`,
//! `RankedSegmentDoc`, the collector's heap tuple -- because a heap of bare
//! `ScoredDoc`s holds an arbitrary member of the worst score class at its
//! root, so a full heap evicts an arbitrary one rather than the one that
//! should actually go. A new merge that reaches for `ScoredDoc`'s own order
//! reintroduces that bug; reach for a wrapper.
//!
//! The collector is the one to read carefully, because admission and eviction
//! are not symmetric there. Outside search-after it admits only a *strictly*
//! greater score, so a tie never displaces an incumbent -- which leaves the
//! tie key with exactly one job: choosing which incumbent leaves when a
//! higher-scoring candidate does arrive. Its heap entry stores that key
//! reversed for that reason, putting the lowest score holding the *highest*
//! posting doc id at the root. Reason about the admission rule alone and the
//! eviction looks free; get the reversal backwards and a higher-scoring
//! arrival evicts the earliest member of a tie rather than the latest.
//!
//! ## Where the keys still disagree
//!
//! Levels 1-3 rank on identities the index already holds at cut time: a
//! posting doc id, a partition ordinal, a position in the list a segment
//! returned. Level 4 sorts on the row address. Those agree only while a
//! partition's addresses ascend with its doc ids -- which a fragment-reuse
//! remap, a parallel build or a consolidation all break (see
//! `AddressDocIdLookup::build`, which tests exactly that and falls back to a
//! sorted view).
//!
//! A segment written before [`INVERTED_ROW_ADDR_DOMAIN_VERSION`] disagrees
//! outright: it cuts its top-k on the row ids it stores, and its hits are
//! converted to addresses afterwards, so the order it selected in is not the
//! order it leaves in at all.
//!
//! ## What closes the gap
//!
//! Not the merges -- `lance::io::exec::fts::segments` compensates above them.
//! On a dataset with stable row ids (`fts_completes_cutoff_ties`) a bounded
//! search runs `FTS_TIE_RERANK_BUDGET` candidates wide
//! (`widen_limit_for_tie_rerank`), so a tie group at the cutoff survives
//! selection whole rather than being cut on a key the plan disagrees with; the
//! survivors are re-sorted on `(score DESC, _rowaddr ASC)` before the real
//! `limit` is applied (`finalize_row_addrs_and_scores`); and a tie that
//! outgrew the budget falls back to re-running the search unbounded
//! (`cutoff_tie_unresolved`), where there is no cutoff for a tie to straddle.
//! Without stable row ids a row id *is* a row address, and nothing is widened
//! -- but that is a statement about cost, not about agreement. Selection there
//! still cuts on the doc id, so the disagreement above is present and simply
//! not paid for; `fts_completes_cutoff_ties` carries the reasoning for why
//! closing it belongs in its own change.
//!
//! Cursor pagination takes the other route instead of compensating: with an
//! [`FtsSearchAfter`] cursor the collector resolves each candidate's
//! `_rowaddr` and selects on `(score DESC, _rowaddr ASC)` exactly, so cut 1
//! already ranks on the plan's own key.
//!
//! The thing to take from this: agreement with the plan's key is a property of
//! those two paths, not of the merges. Removing or bypassing one is only safe
//! once every cut below it ranks on the key the plan sorts by.
//!
//! ## Pruning interacts with all of this
//!
//! WAND prunes against a competitive floor that sits *at* the k-th score
//! (`CompetitiveFloorMode::Exclusive` is the default, and the default
//! `wand_factor` is `1.0`, so the threshold is the k-th score exactly).
//! Documents scoring exactly the cutoff are therefore pruned before any
//! collector sees them. A scheme that wants to consider tied candidates has to
//! make the floor inclusive first -- which the search-after path does
//! outright, and which a partition does for as long as a *sibling's* shared
//! floor rather than its own k-th is holding it up -- or it will be handed
//! none to consider.
//!
//! ## If you change one of these cuts
//!
//! * Say which key the level ranks on, and check it against the level above.
//! * Test with **exactly equal** scores -- a corpus of identical documents --
//!   and with a tie that straddles a page boundary. Distinct scores exercise
//!   none of this.
//! * Check determinism across runs, not just correctness within one: levels 2
//!   and 3 merge sources that are searched concurrently
//!   (`buffer_unordered`), so a cut that falls through to arrival order is
//!   not reproducible.
//! * Remember that removing a compensating path (such as the completion above)
//!   is only safe once *every* cut below it agrees with the order above.

pub mod builder;
mod cache_codec;
mod combined;
mod compound;
mod cross_column;
mod documents;
mod encoding;
mod fuzzy;
mod impact;
mod index;
mod iter;
pub mod json;
/// Brute-force scoring reference for tests and benches. Never built normally; see
/// the module docs for the gating.
#[cfg(any(test, feature = "test-oracle"))]
pub mod oracle;
pub mod parser;
pub(crate) mod remap_budget;

pub mod query;
#[doc(hidden)]
pub use fuzzy::select_fuzzy_terms;
mod scorer;
mod search_memory;
pub mod tokenizer;
mod wand;

use futures::{StreamExt, TryStreamExt, stream};
use lance_index_core::remapping::BatchRowIdRemapper;
use lance_table::format::IndexDetailsType;
use prost::Message;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use arrow_schema::{DataType, Field};
pub use builder::InvertedIndexBuilder;
#[doc(hidden)]
pub use combined::unique_terms as combined_fields_terms;
pub use combined::{
    AdmittedCombinedFields, CombinedCorpusStats, CombinedFieldColumn, FlatFieldStats,
    build_combined_bm25_scorer, build_combined_bm25_scorer_from_totals,
    collect_flat_combined_field_stats, combined_fields_score_window_admitted,
    combined_fields_score_window_admitted_with_residual,
    combined_fields_score_windows_admitted_with_residual, combined_fields_search,
    combined_fields_search_with_stable_row_ids, flat_combined_fields_search_stream,
    flat_combined_fields_search_with_scorer_stream, prepare_combined_fields_admitted,
    prepare_combined_fields_admitted_with_residual, validate_combined_tokenizers,
};
#[doc(hidden)]
pub use compound::{
    FtsGlobalStatisticsAccumulator, FtsGlobalStatisticsSegmentPlan, SegmentStatsDelta,
    validate_fts_global_statistics_query,
};
pub use compound::{
    PreparedFtsGlobalStatistics, PreparedFtsQueryLeaf, compound_search,
    compound_search_prepared_leaves, compound_search_prepared_leaves_with_score_floor,
    compound_search_prepared_match, compound_search_prepared_match_with_score_floor,
    compound_search_with_base_scorer, compound_search_with_base_scorer_and_score_floor,
    compound_search_with_stable_row_ids, exclusive_scaled_score_floor, materialized_compound_top_k,
    materialized_compound_top_k_with_tiebreak, prepare_fts_global_statistics,
};
#[doc(hidden)]
pub use cross_column::{
    CrossColumnScorerOverride, cross_column_compound_search,
    cross_column_compound_search_prepared_leaves, cross_column_compound_search_with_base_scorers,
    cross_column_compound_search_with_stable_row_ids,
    cross_column_compound_search_with_stable_row_ids_and_override,
};
use datafusion_execution::SendableRecordBatchStream;
use documents::DocumentRemapping;
pub use index::*;
use lance_core::{ROW_ADDR, ROW_ID, Result, cache::LanceCache};
use lance_derive::async_trait;
pub use lance_tokenizer::Language;
pub use query::{FtsSearchAfter, RowIdToAddrFn, normalize_fts_score};
pub use scorer::{CombinedFieldsBM25Scorer, MemBM25Scorer, Scorer};
#[doc(hidden)]
pub use search_memory::{
    FtsSearchMemory, FtsSearchResultMemory, FtsSearchResults, reserve_bytes, reserve_heap,
};
pub use tokenizer::*;
#[doc(hidden)]
pub use wand::PhraseTextMatcher;

use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};

/// Snapshot that supplied the optional stored values. Byte copies and row remaps
/// preserve this hint. A reader without a verifiable source can still use table Take.
pub const COVERING_SOURCE: &str = "lance.fts.covering_source";

/// Physical names reserved for FTS document roles or dataset system columns.
pub fn is_reserved_document_column(name: &str) -> bool {
    lance_core::is_system_column(name)
        || matches!(name, NUM_TOKEN_COL | DOC_INDEX_COL | SCORE_COL)
        || name.starts_with(DOC_INDEX_STORAGE_PREFIX)
}

/// Only unextended document files carry list coordinates. In a row-level
/// covering file, even an invalid physical payload name must never affect scoring.
fn stored_document_coordinates(
    schema: &lance_core::datatypes::Schema,
) -> &[lance_core::datatypes::Field] {
    if schema.metadata.contains_key("covering_field_ids") {
        return &[];
    }
    let [row, tokens, trailing @ ..] = schema.fields.as_slice() else {
        return &[];
    };
    if !matches!(row.name.as_str(), ROW_ID | ROW_ADDR) || tokens.name != NUM_TOKEN_COL {
        return &[];
    }
    let rank = trailing
        .iter()
        .enumerate()
        .take_while(|(rank, field)| {
            field.name == doc_index_storage_column(*rank)
                && field.data_type() == DataType::UInt32
                && !field.nullable
        })
        .count();
    &trailing[..rank]
}

/// Bind the carried columns in a row-level document file to their logical
/// dataset field IDs. Files without a complete unambiguous mapping can still
/// serve ordinary FTS queries.
pub fn covering_document_fields<'a>(
    schema: &'a lance_core::datatypes::Schema,
    declared: &[i32],
) -> Option<HashMap<i32, &'a lance_core::datatypes::Field>> {
    let [row, tokens, payload @ ..] = schema.fields.as_slice() else {
        return None;
    };
    if !matches!(row.name.as_str(), ROW_ID | ROW_ADDR)
        || row.data_type() != DataType::UInt64
        || tokens.name != NUM_TOKEN_COL
        || tokens.data_type() != DataType::UInt32
        || payload.is_empty()
    {
        return None;
    }
    let mut ids = schema.metadata.get("covering_field_ids")?.split(',');
    let mut names = HashSet::with_capacity(payload.len());
    let mut mapping = HashMap::with_capacity(payload.len());
    for field in payload {
        let text = ids.next()?;
        let id = text.parse::<i32>().ok()?;
        if id < 0
            || !declared.contains(&id)
            || text != id.to_string()
            || is_reserved_document_column(&field.name)
            || !names.insert(field.name.as_str())
            || mapping.insert(id, field).is_some()
        {
            return None;
        }
    }
    ids.next().is_none().then_some(mapping)
}

/// Canonical token vocabulary and BM25 statistics for one indexed query leaf.
///
/// Keeping these values together prevents a search path from expanding one
/// vocabulary while scoring another. Positions on `tokens` identify fuzzy
/// alternatives belonging to the same original query position.
#[derive(Clone)]
pub struct PreparedBm25Query {
    tokens: Arc<Tokens>,
    scorer: Arc<MemBM25Scorer>,
    has_all_query_positions: bool,
    can_reuse_scorer: bool,
    term_ids: Option<Arc<PreparedTermIds>>,
    admitted_budget: Option<crate::scalar::lance_format::AdmittedBudgetIdentity>,
    _admitted_stats: Option<Arc<dyn Send + Sync>>,
}

impl std::fmt::Debug for PreparedBm25Query {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedBm25Query")
            .field("token_count", &self.tokens.len())
            .field("has_all_query_positions", &self.has_all_query_positions)
            .field("can_reuse_scorer", &self.can_reuse_scorer)
            .field("scorer", &self.scorer)
            .finish()
    }
}

pub(super) fn reject_admitted_compound_inputs(
    indices: &[Arc<InvertedIndex>],
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
) -> Result<()> {
    for index in indices {
        index.ensure_live()?;
    }
    if indices.iter().any(|index| {
        index
            .store_ref()
            .is_some_and(|store| crate::scalar::lance_format::index_payload_budget(store).is_some())
    }) {
        return Err(Error::backpressure(
            "compound FTS search does not support strict admitted index readers",
        ));
    }
    if prepared_leaves
        .is_some_and(|leaves| leaves.iter().any(|leaf| leaf.admitted_budget.is_some()))
    {
        return Err(Error::invalid_input(
            "admitted FTS prepared queries cannot be replayed through compound FTS search",
        ));
    }
    Ok(())
}

impl PreparedBm25Query {
    /// Reconstruct the canonical vocabulary and statistics selected by query
    /// preparation. These must describe the same corpus and query.
    ///
    /// `has_all_query_positions` records whether every original query group
    /// survived expansion. It cannot be inferred from the surviving tokens:
    /// `false` makes AND and phrase searches return no matches.
    ///
    /// Dictionary term IDs and scorer-reuse eligibility are process-local
    /// optimizations and are cleared. The destination resolves its own term IDs
    /// without repeating vocabulary expansion or changing the supplied scorer.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::Result;
    /// # use lance_index::scalar::inverted::{MemBM25Scorer, PreparedBm25Query};
    /// # use lance_index::scalar::inverted::query::Tokens;
    /// # fn rebuild(prepared: &PreparedBm25Query) -> Result<PreparedBm25Query> {
    /// let tokens = prepared.tokens();
    /// let decoded = Tokens::try_from_parts(
    ///     (0..tokens.len()).map(|i| tokens.get_token(i).to_owned()).collect(),
    ///     (0..tokens.len()).map(|i| tokens.position(i)).collect(),
    ///     (0..tokens.len()).map(|i| tokens.term_group(i)).collect(),
    ///     tokens.token_type().clone(),
    /// )?;
    /// let scorer = prepared.scorer();
    /// Ok(PreparedBm25Query::from_parts(
    ///     Arc::new(decoded),
    ///     Arc::new(MemBM25Scorer::new(
    ///         scorer.total_tokens, scorer.num_docs, scorer.token_docs.clone(),
    ///     )),
    ///     prepared.has_all_query_positions(),
    /// ))
    /// # }
    /// ```
    pub fn from_parts(
        tokens: Arc<Tokens>,
        scorer: Arc<MemBM25Scorer>,
        has_all_query_positions: bool,
    ) -> Self {
        Self {
            tokens,
            scorer,
            has_all_query_positions,
            can_reuse_scorer: false,
            term_ids: None,
            admitted_budget: None,
            _admitted_stats: None,
        }
    }

    /// Canonical terms, phrase offsets and logical groups selected for the corpus.
    pub fn tokens(&self) -> &Arc<Tokens> {
        &self.tokens
    }

    /// Corpus statistics paired with the canonical vocabulary. Keep the
    /// prepared query alive while borrowing an admitted scorer.
    pub fn scorer(&self) -> &Arc<MemBM25Scorer> {
        &self.scorer
    }

    pub(crate) fn reusable_scorer(&self) -> Option<&Arc<MemBM25Scorer>> {
        self.can_reuse_scorer.then_some(&self.scorer)
    }

    /// Whether every original group survived vocabulary expansion. Preserve this
    /// when reconstructing; see [`Self::from_parts`].
    pub fn has_all_query_positions(&self) -> bool {
        self.has_all_query_positions
    }

    /// Keep the admitted input backing alive with the prepared query. This
    /// includes tokens and masks captured by a started native scoring task.
    #[doc(hidden)]
    pub fn with_input_reservation(
        mut self,
        reservation: datafusion_execution::memory_pool::MemoryReservation,
    ) -> Self {
        self._admitted_stats = Some(Arc::new((self._admitted_stats.take(), reservation)));
        self
    }

    pub(in crate::scalar::inverted) fn term_ids(&self) -> Option<&PreparedTermIds> {
        self.term_ids.as_deref()
    }

    pub(in crate::scalar::inverted) fn is_admitted(&self) -> bool {
        self.admitted_budget.is_some()
    }

    #[doc(hidden)]
    pub fn matches_budget(&self, budget: &dyn lance_io::scheduler::PayloadReadBudget) -> bool {
        self.admitted_budget
            .as_ref()
            .is_some_and(|admitted| admitted.matches(budget))
    }
}

pub(crate) fn final_query_tokens(
    indices: &[Arc<InvertedIndex>],
    query_tokens: &Tokens,
    params: &FtsSearchParams,
    operator: Operator,
) -> Result<Tokens> {
    if !params.expands_vocabulary() {
        return Ok(query_tokens.clone());
    }
    expand_fuzzy_vocabulary(
        indices.iter().map(Arc::as_ref),
        query_tokens,
        params,
        operator,
        None,
    )
}

/// Deduplicated terms in first-occurrence order, plus each token's term
/// ordinal.
fn unique_terms(tokens: &Tokens) -> (Vec<String>, Box<[usize]>) {
    let mut terms = Vec::with_capacity(tokens.len());
    let mut term_ordinals = HashMap::with_capacity(tokens.len());
    let term_by_token = tokens
        .into_iter()
        .map(|token| {
            *term_ordinals.entry(token.as_str()).or_insert_with(|| {
                terms.push(token.clone());
                terms.len() - 1
            })
        })
        .collect();
    (terms, term_by_token)
}

pub(crate) fn has_all_query_positions(
    query_tokens: &Tokens,
    final_tokens: &Tokens,
    is_phrase_query: bool,
) -> bool {
    let surviving_positions = (0..final_tokens.len())
        .map(|index| final_tokens.position_for_query(index, is_phrase_query))
        .collect::<HashSet<_>>();
    (0..query_tokens.len()).all(|index| {
        surviving_positions.contains(&query_tokens.position_for_query(index, is_phrase_query))
    })
}

const LANCE_FTS_SYNC_DF_ENV: &str = "LANCE_FTS_SYNC_DF";

fn sync_df_enabled_from_value(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        let value = value.trim();
        value == "0" || value.eq_ignore_ascii_case("off")
    })
}

pub(in crate::scalar::inverted) static LANCE_FTS_SYNC_DF_ENABLED: LazyLock<bool> =
    LazyLock::new(|| {
        sync_df_enabled_from_value(std::env::var(LANCE_FTS_SYNC_DF_ENV).ok().as_deref())
    });

/// A global scorer plus each segment's partition-major token ids for the
/// scored terms, which the statistics had to resolve anyway.
type LoadedScorer = (Arc<MemBM25Scorer>, Vec<Box<[Option<u32>]>>);

/// Build the global scorer without futures when a completed full prewarm made
/// every segment statistic and posting-length table synchronously available.
/// Returning `None` leaves the existing asynchronous path entirely in charge.
fn bm25_scorer_from_loaded_stats(
    indices: &[Arc<InvertedIndex>],
    terms: &[String],
) -> Result<Option<LoadedScorer>> {
    bm25_scorer_from_loaded_stats_with_enabled(indices, terms, *LANCE_FTS_SYNC_DF_ENABLED)
}

fn bm25_scorer_from_loaded_stats_with_enabled(
    indices: &[Arc<InvertedIndex>],
    terms: &[String],
    is_enabled: bool,
) -> Result<Option<LoadedScorer>> {
    // Keep the kill switch first so an ablation does not even probe prewarm
    // state or resident metadata.
    if !is_enabled {
        return Ok(None);
    }

    let mut loaded_stats = Vec::with_capacity(indices.len());
    let mut token_ids = Vec::with_capacity(indices.len());
    for index in indices {
        let Some(loaded) = index.bm25_stats_for_terms_if_loaded(terms)? else {
            return Ok(None);
        };
        loaded_stats.push(loaded.stats);
        token_ids.push(loaded.token_ids);
    }

    Ok(merge_loaded_bm25_stats(terms, loaded_stats)?.map(|scorer| (scorer, token_ids)))
}

fn merge_loaded_bm25_stats(
    terms: &[String],
    loaded_stats: Vec<(u64, usize, Vec<usize>)>,
) -> Result<Option<Arc<MemBM25Scorer>>> {
    let mut loaded_stats = loaded_stats.into_iter();
    let Some((mut total_tokens, mut num_docs, first_token_docs)) = loaded_stats.next() else {
        return Ok(None);
    };
    if first_token_docs.len() != terms.len() {
        return Err(lance_core::Error::internal(format!(
            "loaded FTS document-frequency count is {}, expected {}",
            first_token_docs.len(),
            terms.len()
        )));
    }
    let mut token_docs = HashMap::with_capacity(terms.len());
    for (term, count) in terms.iter().cloned().zip(first_token_docs) {
        token_docs.insert(term, count);
    }
    for (segment_total_tokens, segment_num_docs, segment_token_docs) in loaded_stats {
        if segment_token_docs.len() != terms.len() {
            return Err(lance_core::Error::internal(format!(
                "loaded FTS document-frequency count is {}, expected {}",
                segment_token_docs.len(),
                terms.len()
            )));
        }
        total_tokens = total_tokens
            .checked_add(segment_total_tokens)
            .ok_or_else(|| lance_core::Error::index("FTS corpus token count overflows u64"))?;
        num_docs = num_docs
            .checked_add(segment_num_docs)
            .ok_or_else(|| lance_core::Error::index("FTS corpus document count overflows usize"))?;
        for (term, count) in terms.iter().zip(segment_token_docs) {
            let total = token_docs.get_mut(term).ok_or_else(|| {
                lance_core::Error::internal(format!(
                    "global scorer term '{term}' was not initialized"
                ))
            })?;
            *total = total.checked_add(count).ok_or_else(|| {
                lance_core::Error::index(format!(
                    "FTS document frequency for term '{term}' overflows usize"
                ))
            })?;
        }
    }
    Ok(Some(Arc::new(MemBM25Scorer::new(
        total_tokens,
        num_docs,
        token_docs,
    ))))
}

/// Expand and score one indexed query leaf with the default OR operator.
/// Use [`prepare_bm25_query_with_operator`] for a fuzzy AND leaf.
///
/// Expansion consumes one deterministic `max_expansions` budget in query
/// group order, with terms ordered lexicographically across every physical
/// segment and partition and deduplicated by `(term, group)`. Match groups
/// identify independent terms; phrase groups retain tokenizer offsets. The scorer's
/// document frequencies are then merged for exactly those final terms.
///
/// `base_scorer` is an API-compatibility hook for distributed/mixed callers
/// that already own corpus-wide statistics. It is validated against the final
/// vocabulary before being paired with the tokens.
#[doc(hidden)]
pub async fn prepare_bm25_query(
    indices: &[Arc<InvertedIndex>],
    query_tokens: Tokens,
    params: &FtsSearchParams,
    metrics: Option<&dyn crate::scalar::MetricsCollector>,
    base_scorer: Option<Arc<MemBM25Scorer>>,
) -> Result<PreparedBm25Query> {
    prepare_bm25_query_with_operator(
        indices,
        query_tokens,
        params,
        Operator::Or,
        metrics,
        base_scorer,
    )
    .await
}

fn expand_query_tokens(
    indices: &[Arc<InvertedIndex>],
    query_tokens: Tokens,
    params: &FtsSearchParams,
    operator: Operator,
) -> Result<(Arc<Tokens>, bool)> {
    if params.expands_vocabulary() {
        let tokens = Arc::new(final_query_tokens(
            indices,
            &query_tokens,
            params,
            operator,
        )?);
        let has_all =
            has_all_query_positions(&query_tokens, tokens.as_ref(), params.phrase_slop.is_some());
        Ok((tokens, has_all))
    } else {
        Ok((Arc::new(query_tokens), true))
    }
}

async fn load_bm25_stats_for_terms(
    indices: &[Arc<InvertedIndex>],
    terms: &[String],
    term_by_token: Box<[usize]>,
    metrics: Option<&dyn crate::scalar::MetricsCollector>,
) -> Result<(Arc<MemBM25Scorer>, Option<Arc<PreparedTermIds>>)> {
    if let Some((scorer, segment_token_ids)) = bm25_scorer_from_loaded_stats(indices, terms)? {
        let term_ids =
            PreparedTermIds::from_segments(indices, term_by_token, terms.len(), segment_token_ids)?;
        return Ok((scorer, Some(Arc::new(term_ids))));
    }
    // Read the segments' statistics together rather than one segment
    // after another, up to the largest IO parallelism among the segments'
    // stores, so uncached statistics cost about one segment's read latency
    // per window instead of the sum over all segments.
    let parallelism = indices
        .iter()
        .map(|index| index.store_ref().map_or(1, IndexStore::io_parallelism))
        .max()
        .unwrap_or(1)
        .min(indices.len());
    // Collected first: holding a lazily mapped iterator across the await
    // makes rustc check `Send` for the closure over every lifetime
    // (rust-lang/rust#64552), which fails where callers box this future.
    let fetches = indices
        .iter()
        .map(|index| index.bm25_stats_for_terms(terms, metrics))
        .collect::<Vec<_>>();
    let segment_stats = stream::iter(fetches)
        .buffered(parallelism)
        .try_collect::<Vec<_>>()
        .await?;
    let scorer = merge_loaded_bm25_stats(terms, segment_stats)?.ok_or_else(|| {
        lance_core::Error::internal("BM25 scorer aggregation requires at least one segment")
    })?;
    Ok((scorer, None))
}

/// Residual statistics for a single native Match or Phrase leaf.
#[doc(hidden)]
pub struct ResidualBm25Stats<'a> {
    pub total_tokens: u64,
    pub doc_count: usize,
    /// Counts in first-seen unique query term order.
    pub doc_freqs: &'a [usize],
}

/// Prepare an exact leaf with integer statistics from its residual fragments.
#[doc(hidden)]
pub async fn prepare_bm25_with_residual_admitted(
    indices: &[Arc<InvertedIndex>],
    tokens: Tokens,
    residual: ResidualBm25Stats<'_>,
    memory: &FtsSearchMemory,
    metrics: Option<&dyn crate::scalar::MetricsCollector>,
) -> Result<PreparedBm25Query> {
    let first = indices.first().ok_or_else(|| {
        lance_core::Error::invalid_input("admitted BM25 requires a bound document analyzer")
    })?;
    for index in indices {
        if !first.params().same_tokenization(index.params()) {
            return Err(lance_core::Error::invalid_input(
                "admitted BM25 requires one analyzer for the entire column",
            ));
        }
        index.validate_admitted_row_documents(memory)?;
    }
    prepare_exact_bm25_admitted(indices, tokens, memory, metrics, None, Some(residual)).await
}

async fn prepare_exact_bm25_admitted(
    indices: &[Arc<InvertedIndex>],
    query_tokens: Tokens,
    budget: &dyn lance_io::scheduler::PayloadReadBudget,
    metrics: Option<&dyn crate::scalar::MetricsCollector>,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    residual: Option<ResidualBm25Stats<'_>>,
) -> Result<PreparedBm25Query> {
    let bound_overflow = || lance_core::Error::backpressure("FTS statistics workspace overflows");
    let identity = crate::scalar::lance_format::AdmittedBudgetIdentity::from_store(
        indices[0].live_store()?.as_ref(),
    )
    .ok_or_else(|| {
        lance_core::Error::internal("admitted FTS segment is missing its budget identity")
    })?;
    if let Some(scorer) = base_scorer {
        for term in &query_tokens {
            if !scorer.token_docs.contains_key(term.as_str()) {
                return Err(lance_core::Error::invalid_input(format!(
                    "injected BM25 scorer is missing compound FTS token '{term}'"
                )));
            }
        }
        let scorer_map_bytes = scorer
            .token_docs
            .capacity()
            .checked_mul(size_of::<(String, usize)>() + 8)
            .and_then(|map_bytes| {
                scorer
                    .token_docs
                    .keys()
                    .try_fold(map_bytes, |acc, key| acc.checked_add(key.capacity()))
            })
            .ok_or_else(bound_overflow)?;
        let token_bytes = (&query_tokens).into_iter().try_fold(0usize, |acc, term| {
            acc.checked_add(term.len().saturating_add(32))
                .ok_or_else(bound_overflow)
        })?;
        let injected_bytes = scorer_map_bytes
            .checked_add(token_bytes)
            .and_then(|bytes| bytes.checked_add(size_of::<MemBM25Scorer>() + 256))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(bound_overflow)?;
        let admission = budget.reserve(injected_bytes)?;
        let mut prepared = PreparedBm25Query::from_parts(Arc::new(query_tokens), scorer, true);
        prepared.admitted_budget = Some(identity);
        prepared._admitted_stats = Some(admission.into());
        return Ok(prepared);
    }

    let bytes = (&query_tokens).into_iter().try_fold(0_u64, |bytes, term| {
        bytes
            .checked_add(term.len() as u64)
            .ok_or_else(bound_overflow)
    })?;
    // Account for both maps during vocabulary construction and for the
    // retained scorer map, plus both owned copies of the term strings.
    const BYTES_PER_TERM: u64 = (16 * (size_of::<(String, usize)>() + 1)) as u64;
    let bytes = (query_tokens.len() as u64)
        .checked_mul(BYTES_PER_TERM)
        .and_then(|entries| entries.checked_add(bytes.checked_mul(2)?))
        .and_then(|bytes| bytes.checked_add(512))
        .ok_or_else(bound_overflow)?;
    let admission = budget.reserve(bytes)?;
    let (terms, _) = unique_terms(&query_tokens);
    let (mut frequencies, mut num_docs, mut total_tokens) = if let Some(residual) = residual {
        if residual.doc_freqs.len() != terms.len()
            || residual
                .doc_freqs
                .iter()
                .any(|&count| count > residual.doc_count)
        {
            return Err(lance_core::Error::invalid_input(
                "residual BM25 statistics do not match the prepared vocabulary",
            ));
        }
        (
            residual.doc_freqs.to_vec(),
            residual.doc_count,
            residual.total_tokens,
        )
    } else {
        (vec![0; terms.len()], 0, 0)
    };
    for index in indices {
        let (tokens, docs) = index
            .accumulate_bm25_stats_with_budget(&terms, &mut frequencies, budget, metrics)
            .await?;
        num_docs = num_docs
            .checked_add(docs)
            .ok_or_else(|| lance_core::Error::index("FTS corpus document count overflows usize"))?;
        total_tokens = total_tokens
            .checked_add(tokens)
            .ok_or_else(|| lance_core::Error::index("FTS corpus token count overflows u64"))?;
    }
    let token_docs = terms.into_iter().zip(frequencies).collect();
    let scorer = Arc::new(MemBM25Scorer::new(total_tokens, num_docs, token_docs));
    let mut prepared = PreparedBm25Query::from_parts(Arc::new(query_tokens), scorer, true);
    prepared.admitted_budget = Some(identity);
    prepared._admitted_stats = Some(admission.into());
    Ok(prepared)
}

/// Prepare a Match operator's bounded vocabulary and its corpus statistics. Replay
/// this vocabulary on workers that search a subset of the corpus.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::Result;
/// # use lance_index::scalar::inverted::{InvertedIndex, prepare_bm25_query_with_operator};
/// # use lance_index::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};
/// # async fn example(segments: &[Arc<InvertedIndex>], tokens: Tokens) -> Result<()> {
/// let params = FtsSearchParams::new().with_fuzziness(Some(1)).with_max_expansions(3);
/// let leaf = prepare_bm25_query_with_operator(
///     segments, tokens, &params, Operator::And, None, None,
/// ).await?;
/// assert!(leaf.tokens().len() <= 3);
/// # Ok(())
/// # }
/// ```
#[doc(hidden)]
pub async fn prepare_bm25_query_with_operator(
    indices: &[Arc<InvertedIndex>],
    query_tokens: Tokens,
    params: &FtsSearchParams,
    operator: Operator,
    metrics: Option<&dyn crate::scalar::MetricsCollector>,
    base_scorer: Option<Arc<MemBM25Scorer>>,
) -> Result<PreparedBm25Query> {
    if indices.is_empty() {
        return Err(lance_core::Error::invalid_input(
            "FTS index requires at least one segment",
        ));
    }
    for index in indices {
        index.ensure_live()?;
    }
    let mut shared_budget = None;
    let mut has_unadmitted_segment = false;
    for index in indices {
        match index
            .store_ref()
            .and_then(crate::scalar::lance_format::index_payload_budget)
        {
            Some(budget) if shared_budget.is_none() => shared_budget = Some(budget),
            Some(budget)
                if shared_budget.is_some_and(|shared| std::ptr::addr_eq(shared, budget)) => {}
            Some(_) => {
                return Err(lance_core::Error::invalid_input(
                    "preparing admitted FTS requires all input segments to share one budget",
                ));
            }
            None => has_unadmitted_segment = true,
        }
    }
    if let Some(shared) = shared_budget {
        if has_unadmitted_segment {
            return Err(lance_core::Error::invalid_input(
                "preparing admitted FTS requires all input segments to share one budget",
            ));
        }
        if params.expands_vocabulary() {
            return Err(lance_core::Error::backpressure(
                "cannot size admitted FTS vocabulary expansion before preparing the query",
            ));
        }
        let analyzer = indices[0].params();
        if indices
            .iter()
            .any(|index| !analyzer.same_tokenization(index.params()))
        {
            return Err(lance_core::Error::backpressure(
                "admitted FTS requires one analyzer for the entire indexed corpus",
            ));
        }
        return prepare_exact_bm25_admitted(
            indices,
            query_tokens,
            shared,
            metrics,
            base_scorer,
            None,
        )
        .await;
    }
    let (tokens, has_all_query_positions) =
        expand_query_tokens(indices, query_tokens, params, operator)?;
    let (terms, term_by_token) = unique_terms(tokens.as_ref());
    let (scorer, can_reuse_scorer, term_ids) = if let Some(scorer) = base_scorer {
        if let Some(missing) = terms
            .iter()
            .find(|term| !scorer.token_docs.contains_key(term.as_str()))
        {
            return Err(lance_core::Error::invalid_input(format!(
                "injected BM25 scorer is missing compound FTS token '{missing}'"
            )));
        }
        (scorer, false, None)
    } else {
        let (scorer, term_ids) =
            load_bm25_stats_for_terms(indices, &terms, term_by_token, metrics).await?;
        (scorer, true, term_ids)
    };

    Ok(PreparedBm25Query {
        tokens,
        scorer,
        has_all_query_positions,
        can_reuse_scorer,
        term_ids,
        admitted_budget: None,
        _admitted_stats: None,
    })
}

/// Build a shared [`MemBM25Scorer`] across a set of FTS index segments.
///
/// Compatibility wrapper for callers that only need statistics. Indexed
/// execution should retain the [`PreparedBm25Query`] returned by
/// [`prepare_bm25_query_with_operator`] so the same final vocabulary reaches search.
///
/// Aggregates each segment's `(total_tokens, num_docs, per_term_doc_freq)`
/// statistics into a single corpus-wide scorer.
///
/// `metrics`, when provided, is forwarded to the per-token metadata cache
/// boundary on each segment so callers running under an `ExecutionPlan`
/// (e.g. `MatchQueryExec`) see the reads triggered here in their per-query
/// `index_cache_hits`/`index_cache_misses` counters.
///
/// For exact queries this remains the compatibility producer paired with the
/// `with_base_scorer` consumer on FTS exec types. Fuzzy distributed execution
/// must retain the full [`PreparedBm25Query`] from [`prepare_bm25_query_with_operator`]; a
/// scorer alone cannot preserve the canonical expansion vocabulary.
pub async fn build_global_bm25_scorer(
    indices: &[Arc<InvertedIndex>],
    query_tokens: &Tokens,
    params: &FtsSearchParams,
    metrics: Option<&dyn crate::scalar::MetricsCollector>,
) -> Result<MemBM25Scorer> {
    if indices.iter().any(|index| {
        index
            .store_ref()
            .is_some_and(|store| crate::scalar::lance_format::index_payload_budget(store).is_some())
    }) {
        return Err(Error::backpressure(
            "retain the prepared query when using admitted FTS statistics",
        ));
    }
    let prepared = prepare_bm25_query(indices, query_tokens.clone(), params, metrics, None).await?;
    Ok(prepared.scorer.as_ref().clone())
}

use lance_core::Error;

use crate::pbold;
use crate::progress::IndexBuildProgress;
use crate::scalar::{
    CreatedIndex, RowIdRemapper, ScalarIndex,
    expression::{FtsQueryParser, ScalarQueryParser},
    registry::{
        BasicTrainer, ScalarIndexCacheKey, ScalarIndexLoad, ScalarIndexPlugin,
        StoreBoundScalarIndexCacheEntry, TrainingCriteria, TrainingOrdering, TrainingRequest,
        single_flight_store_bound_open_with_snapshot,
    },
};

use super::IndexStore;

#[derive(Debug, Default)]
pub struct InvertedIndexPlugin;

impl InvertedIndexPlugin {
    /// Train a segment in the row-address domain, at
    /// [`INVERTED_ROW_ADDR_DOMAIN_VERSION`].
    ///
    /// The training data must carry [`ROW_ADDR`], which is also the column the
    /// segment stores its document identities under. A caller on a dataset
    /// without stable row ids -- where a row id and a row address are the same
    /// value, so an older reader can still be served -- passes
    /// [`Self::legacy_index_version`] to
    /// [`Self::train_inverted_index_at_version`] instead.
    /// The fragment IDs are retained for API compatibility and ignored.
    /// The caller selects fragments when preparing the stream.
    pub async fn train_inverted_index(
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        params: InvertedIndexParams,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        Self::train_inverted_index_at_version(
            data,
            index_store,
            params,
            progress,
            INVERTED_ROW_ADDR_DOMAIN_VERSION,
        )
        .await
    }

    /// Like [`Self::train_inverted_index`], committing the finished segment at
    /// `index_version`.
    ///
    /// The version is the single input that decides the stored layout: the
    /// document identity column follows from it through
    /// [`Self::identity_column_for_version`], so a segment can never be
    /// labelled one way and written the other. `index_version` must be one
    /// this build writes for `params` -- either
    /// [`INVERTED_ROW_ADDR_DOMAIN_VERSION`] or the pre-migration
    /// [`Self::legacy_index_version`] for them.
    pub async fn train_inverted_index_at_version(
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        params: InvertedIndexParams,
        progress: Arc<dyn IndexBuildProgress>,
        index_version: u32,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("FTS training")?;
        params.validate_format_version()?;
        let legacy_version = Self::legacy_index_version(&params);
        if index_version != INVERTED_ROW_ADDR_DOMAIN_VERSION && index_version != legacy_version {
            return Err(Error::invalid_input(format!(
                "cannot train an FTS segment at index_version {index_version}: this build \
                 writes {INVERTED_ROW_ADDR_DOMAIN_VERSION} (the row-address domain) or \
                 {legacy_version} (the pre-migration version for these parameters)"
            )));
        }
        let details = pbold::InvertedIndexDetails::try_from(&params)?;
        let mut inverted_index = InvertedIndexBuilder::new(params)
            .with_progress(progress)
            .at_index_version(index_version);
        let files = inverted_index.update(data, index_store, None).await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&details).unwrap(),
            index_version,
            files,
        })
    }

    /// The column a segment committed at `index_version` stores its document
    /// identities under.
    ///
    /// The two are one decision, never two: from
    /// [`INVERTED_ROW_ADDR_DOMAIN_VERSION`] a segment holds physical row
    /// addresses and names the column [`ROW_ADDR`]; below it the column holds
    /// row ids under [`ROW_ID`], the name an older reader looks for. Deriving
    /// the name here is what keeps a v4 segment from being written with a
    /// `_rowid` column, which the format does not allow.
    pub fn identity_column_for_version(index_version: u32) -> &'static str {
        if index_version >= INVERTED_ROW_ADDR_DOMAIN_VERSION {
            ROW_ADDR
        } else {
            ROW_ID
        }
    }

    /// The version a freshly trained segment takes on a dataset without stable
    /// row ids, where a row id and a row address are the same value so the
    /// trained data is identical in either domain.
    ///
    /// Writing that version instead of [`INVERTED_ROW_ADDR_DOMAIN_VERSION`]
    /// keeps the segment readable by builds predating the migration. It is the
    /// version implied by the posting format, except that
    /// list-element-granularity documents require the V3 reader capability
    /// (element-document coordinates) whatever the posting format.
    pub fn legacy_index_version(params: &InvertedIndexParams) -> u32 {
        if params.get_document_granularity().is_list_element() {
            INVERTED_INDEX_VERSION_V3
        } else {
            params.resolved_format_version().index_version()
        }
    }

    /// Return true if the query can be used to speed up contains_tokens queries
    fn can_accelerate_queries(details: &pbold::InvertedIndexDetails) -> bool {
        details.base_tokenizer == Some("simple".to_string())
            && details.max_token_length.is_none()
            && details.language == serde_json::to_string(&Language::English).unwrap()
            && !details.stem
    }
}

struct InvertedIndexTrainingRequest {
    parameters: InvertedIndexParams,
    criteria: TrainingCriteria,
    /// The `index_version` the trained segment will be committed with, which
    /// also decides the column it writes document identities under (see
    /// [`InvertedIndexPlugin::identity_column_for_version`]). Defaults to the
    /// row-address domain the training data is always scanned in;
    /// [`TrainingRequest::set_stable_row_ids`] lowers it where an older reader
    /// can still be served.
    index_version: u32,
}

impl InvertedIndexTrainingRequest {
    pub fn new(parameters: InvertedIndexParams) -> Self {
        Self {
            parameters,
            index_version: INVERTED_ROW_ADDR_DOMAIN_VERSION,
            criteria: TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
        }
    }
}

impl TrainingRequest for InvertedIndexTrainingRequest {
    fn set_stable_row_ids(&mut self, stable_row_ids: bool) {
        // Training always scans row addresses. Without stable row ids a row id
        // is that same value, so the segment can be committed in the
        // pre-migration format an older reader still understands -- and
        // naming the version here, before training, is what makes it write
        // that format's `ROW_ID` column too.
        self.index_version = if stable_row_ids {
            INVERTED_ROW_ADDR_DOMAIN_VERSION
        } else {
            InvertedIndexPlugin::legacy_index_version(&self.parameters)
        };
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }
}

#[async_trait]
impl BasicTrainer for InvertedIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        match field.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::LargeBinary => (),
            DataType::List(field) | DataType::LargeList(field)
                if matches!(
                    field.data_type(),
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) => (),

            _ => return Err(Error::invalid_input_source(format!(
                "An inverted index can only be created on a Utf8, LargeUtf8, or Utf8View field/list or LargeBinary field. Column has type {:?}",
                field.data_type()
            )
                .into()))
        }

        let params = InvertedIndexParams::from_training_json(params)?;
        Ok(Box::new(InvertedIndexTrainingRequest::new(params)))
    }

    /// Train a new index
    ///
    /// The provided data must fulfill all the criteria returned by `training_criteria`.
    /// It is the caller's responsibility to ensure this.
    ///
    /// Returns index details that describe the index.  These details can potentially be
    /// useful for planning (although this will currently require inside information on
    /// the index type) and they will need to be provided when loading the index.
    ///
    /// It is the caller's responsibility to store these details somewhere.
    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("inverted trainer")?;
        let request = (request as Box<dyn std::any::Any>)
            .downcast::<InvertedIndexTrainingRequest>()
            .map_err(|_| {
                Error::invalid_input_source(
                    "must provide training request created by new_training_request".into(),
                )
            })?;
        Self::train_inverted_index_at_version(
            data,
            index_store,
            request.parameters.clone(),
            progress,
            request.index_version,
        )
        .await
    }
}

impl InvertedIndexPlugin {
    /// Load an inverted index restricted to an explicit non-empty subset of
    /// physical postings-partition IDs, validating declared document granularity
    /// and sharing `segment_cache / part-{id}` entries with whole-segment loads.
    #[allow(clippy::too_many_arguments)]
    pub async fn load_index_partitions(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        batch_remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        partition_ids: Arc<[u64]>,
        segment_cache: &LanceCache,
    ) -> Result<Arc<InvertedIndex>> {
        let index = match batch_remapping {
            Some(remapping) => {
                InvertedIndex::load_with_remapping(index_store, Some(remapping), segment_cache)
                    .in_domain_of_version(index_version)
                    .with_partition_ids(partition_ids)
                    .with_physical_cache()
                    .await?
            }
            None => {
                InvertedIndex::load(index_store, frag_reuse_index, segment_cache)
                    .in_domain_of_version(index_version)
                    .with_partition_ids(partition_ids)
                    .with_physical_cache()
                    .await?
            }
        };
        let details = decode_inverted_details(index_details)?;
        warn_raw_legacy_pre_frostem_details(&details);
        let expected_granularity = DocumentGranularity::try_from(details.document_granularity)?;
        let physical_granularity = index.params().get_document_granularity();
        if physical_granularity != expected_granularity {
            return Err(Error::index(format!(
                "FTS document granularity in index details is {expected_granularity:?}, but the physical document schema implies {physical_granularity:?}"
            )));
        }
        Ok(index)
    }

    /// Rebind a cached [`InvertedIndex`] snapshot to a new store, optional
    /// remapper, and live segment-scoped `segment_cache` (so partition posting
    /// and document readers stay attached to a live cache across session turnover).
    pub fn rebind_cached_index(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        batch_remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        segment_cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let remapping = match (batch_remapping, frag_reuse_index) {
            (Some(batch), _) => {
                lance_index_core::remapping::check_batch_remapping_entry()?;
                Some(DocumentRemapping::Batch(batch))
            }
            (None, Some(sync)) => Some(DocumentRemapping::Sync(sync)),
            (None, None) => None,
        };
        index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .ok_or_else(|| Error::internal("cached FTS index has an unexpected type"))?
            .with_store_and_cache(index_store, remapping, Some(segment_cache))
            .map(|index| index.map(|index| Arc::new(index) as Arc<dyn ScalarIndex>))
    }
}

/// Scope an uncached scalar-index load to physical FTS remap. Dictionary
/// reservations can fail while other partitions are decoding, so retry once
/// with serialized dictionary opens before treating a refusal as terminal.
#[doc(hidden)]
pub async fn open_with_fts_remap_budget<T, F, Fut>(open: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let constrained = lance_core::memory::constrained_cgroup_limit_bytes(
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
    .is_some();
    remap_budget::open(open, constrained).await
}

/// Warn once per process when a direct `lance-index` caller passes raw
/// un-normalized `InvertedIndexDetails` from a pre-Lance-11 (`rust-stemmers`)
/// stemmed segment. Callers in `lance` normalize details before reaching the
/// plugin and emit per-segment query warnings from their own shared openers.
fn warn_raw_legacy_pre_frostem_details(details: &pbold::InvertedIndexDetails) {
    if !should_warn_raw_legacy_pre_frostem_details(details) {
        return;
    }
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    log::warn!(
        "Full-text index segment predates Lance 11.0.0 (rust-stemmers / Snowball 2), \
         while Lance >=11.0.0 uses frostem (Snowball 3). Stemmed queries may miss older \
         documents for affected words until the index is rebuilt via optimize_indices() \
         or create_index(..., replace=True)."
    );
}

fn should_warn_raw_legacy_pre_frostem_details(details: &pbold::InvertedIndexDetails) -> bool {
    details.posting_format_version.is_none() && details.stem
}

#[async_trait]
impl ScalarIndexPlugin for InvertedIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "Inverted"
    }

    fn supports_live_cache_reuse(&self) -> bool {
        true
    }

    fn provides_exact_answer(&self) -> bool {
        false
    }

    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        INVERTED_ROW_ADDR_DOMAIN_VERSION
    }

    fn new_query_parser(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        let Ok(index_details) = decode_inverted_details(index_details) else {
            return None;
        };

        if Self::can_accelerate_queries(&index_details) {
            let mut parser = FtsQueryParser::new(index_name, self.name().to_string());
            if let Ok(params) = InvertedIndexParams::try_from(&index_details) {
                parser = parser.with_tokenizer_params(params);
            }
            Some(Box::new(parser))
        } else {
            None
        }
    }

    /// Load an index from storage
    ///
    /// The index details should match the details that were returned when the index was
    /// originally trained.
    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let index = InvertedIndex::load(index_store, frag_reuse_index, cache)
            .in_domain_of_version(index_version)
            .with_physical_cache()
            .await?;
        let details = decode_inverted_details(index_details)?;
        warn_raw_legacy_pre_frostem_details(&details);
        let expected_granularity = DocumentGranularity::try_from(details.document_granularity)?;
        let physical_granularity = index.params().get_document_granularity();
        if physical_granularity != expected_granularity {
            return Err(Error::index(format!(
                "FTS document granularity in index details is {expected_granularity:?}, but the physical document schema implies {physical_granularity:?}"
            )));
        }
        Ok(index as Arc<dyn ScalarIndex>)
    }

    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(INVERTED_ROW_ADDR_DOMAIN_VERSION)
    }

    fn supports_eager_remap(&self) -> bool {
        true
    }

    fn supports_merge(&self) -> bool {
        true
    }

    fn supports_staged_v0_translation(&self) -> bool {
        false
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let index = InvertedIndex::load_with_remapping(index_store, frag_reuse_index, cache)
            .in_domain_of_version(index_version)
            .with_physical_cache()
            .await?;
        let details = decode_inverted_details(index_details)?;
        warn_raw_legacy_pre_frostem_details(&details);
        let expected_granularity = DocumentGranularity::try_from(details.document_granularity)?;
        let physical_granularity = index.params().get_document_granularity();
        if physical_granularity != expected_granularity {
            return Err(Error::index(format!(
                "FTS document granularity in index details is {expected_granularity:?}, but the physical document schema implies {physical_granularity:?}"
            )));
        }
        Ok(index as Arc<dyn ScalarIndex>)
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        if crate::scalar::lance_format::physical_store_identity(index_store.as_ref()).is_none() {
            return load.await;
        }
        let rebind_store = index_store.clone();
        let rebind_cache = cache.clone();
        single_flight_store_bound_open_with_snapshot(
            index_store,
            cache,
            load,
            move |index| async move {
                let index = index
                    .as_any()
                    .downcast_ref::<InvertedIndex>()
                    .ok_or_else(|| Error::internal("cached FTS index has an unexpected type"))?;
                index
                    .with_store_and_cache(
                        rebind_store,
                        frag_reuse_index.map(DocumentRemapping::Sync),
                        Some(&rebind_cache),
                    )
                    .map(|index| index.map(|index| Arc::new(index) as Arc<dyn ScalarIndex>))
            },
            |index| self.cache_snapshot(index),
        )
        .await
    }

    async fn put_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        if crate::scalar::lance_format::physical_store_identity(index_store.as_ref()).is_none()
            || index
                .as_any()
                .downcast_ref::<InvertedIndex>()
                .is_some_and(|inverted| inverted.unverified_physical_store)
        {
            return Ok(());
        }
        let snapshot = self.cache_snapshot(index.as_ref())?;
        cache
            .insert_unsized_with_key(
                &ScalarIndexCacheKey,
                Arc::new(StoreBoundScalarIndexCacheEntry::with_snapshot(
                    index_store,
                    index,
                    snapshot,
                    cache,
                )),
            )
            .await;
        Ok(())
    }

    fn cache_snapshot(&self, index: &dyn ScalarIndex) -> Result<Option<Arc<dyn ScalarIndex>>> {
        index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .ok_or_else(|| Error::internal("cached FTS index has an unexpected type"))?
            .cache_snapshot()
            .map(|index| index.map(|index| Arc::new(index) as Arc<dyn ScalarIndex>))
    }

    fn rebind_with_remapping(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .ok_or_else(|| Error::internal("cached FTS index has an unexpected type"))?
            .with_store(index_store, remapping.map(DocumentRemapping::Batch))
            .map(|index| index.map(|index| Arc::new(index) as Arc<dyn ScalarIndex>))
    }

    fn rebind_with_remapping_and_cache(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .ok_or_else(|| Error::internal("cached FTS index has an unexpected type"))?
            .with_store_and_cache(
                index_store,
                remapping.map(DocumentRemapping::Batch),
                Some(cache),
            )
            .map(|index| index.map(|index| Arc::new(index) as Arc<dyn ScalarIndex>))
    }

    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        if crate::scalar::lance_format::physical_store_identity(index_store.as_ref()).is_none() {
            return Ok(None);
        }
        let Some(entry) = cache.get_unsized_with_key(&ScalarIndexCacheKey).await else {
            return Ok(None);
        };
        if let Some(index) = entry.index_for_store(&index_store, cache) {
            return Ok(Some(index));
        }
        let index = entry.index();
        index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .ok_or_else(|| Error::internal("cached FTS index has an unexpected type"))?
            .with_store_and_cache(
                index_store,
                frag_reuse_index.map(DocumentRemapping::Sync),
                Some(cache),
            )
            .map(|index| index.map(|index| Arc::new(index) as Arc<dyn ScalarIndex>))
    }

    fn details_as_json(&self, details: &prost_types::Any) -> Result<serde_json::Value> {
        let index_details = decode_inverted_details(details)?;
        let index_params = InvertedIndexParams::try_from(&index_details)?;
        Ok(index_params.to_details_json()?)
    }
}

/// Whether the URL identifies a registered inverted index details message.
pub fn is_inverted_details_type(type_url: &str) -> bool {
    IndexDetailsType::from_url(type_url) == Some(IndexDetailsType::Inverted)
}

fn decode_inverted_details(details: &prost_types::Any) -> Result<pbold::InvertedIndexDetails> {
    if !is_inverted_details_type(&details.type_url) {
        return Err(Error::invalid_input(format!(
            "Unrecognized inverted index details type {}",
            details.type_url
        )));
    }
    Ok(pbold::InvertedIndexDetails::decode(
        details.value.as_slice(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::NoFilter;
    use crate::progress::noop_progress;
    use crate::scalar::inverted::document_tokenizer::DocType;
    use crate::scalar::inverted::query::Operator;
    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::{BuiltinIndexType, ScalarIndexParams};
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow_array::{
        ArrayRef, GenericListArray, OffsetSizeTrait, RecordBatch, StringArray, StringViewArray,
        UInt64Array,
    };
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use lance_core::{ROW_ID, utils::tempfile::TempDir};
    use lance_io::storage::Storage;
    use rstest::rstest;

    #[test]
    fn test_sync_df_kill_switch_parser() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("false")] {
            assert!(
                sync_df_enabled_from_value(value),
                "unexpected disable: {value:?}"
            );
        }
        for value in [Some("0"), Some("off"), Some("OFF"), Some(" off ")] {
            assert!(
                !sync_df_enabled_from_value(value),
                "unexpected enable: {value:?}"
            );
        }
    }

    #[test]
    fn test_prepared_query_from_parts_keeps_scorer_ineligible_for_reuse() {
        let tokens = Arc::new(Tokens::new(
            vec!["term".to_owned()],
            crate::scalar::inverted::document_tokenizer::DocType::Text,
        ));
        let scorer = Arc::new(MemBM25Scorer::new(1, 1, HashMap::new()));
        let prepared = PreparedBm25Query::from_parts(tokens, scorer.clone(), true);

        assert!(Arc::ptr_eq(prepared.scorer(), &scorer));
        assert!(prepared.reusable_scorer().is_none());
        assert_eq!(Arc::strong_count(&scorer), 2);
    }

    #[test]
    fn test_sync_df_merge_reports_checked_overflow_and_invalid_shape() {
        let terms = vec!["term".to_string()];
        for (stats, expected) in [
            (
                vec![(u64::MAX, 1, vec![1]), (1, 1, vec![1])],
                "corpus token count overflows u64",
            ),
            (
                vec![(1, usize::MAX, vec![1]), (1, 1, vec![1])],
                "corpus document count overflows usize",
            ),
            (
                vec![(1, 1, vec![usize::MAX]), (1, 1, vec![1])],
                "document frequency for term 'term' overflows usize",
            ),
        ] {
            let error = merge_loaded_bm25_stats(&terms, stats).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "unexpected error: {error}"
            );
        }

        let error = merge_loaded_bm25_stats(&terms, vec![(1, 1, Vec::new())]).unwrap_err();
        assert!(matches!(error, lance_core::Error::Internal { .. }));
        assert!(
            error
                .to_string()
                .contains("document-frequency count is 0, expected 1"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_plugin_version_tracks_row_addr_domain_gate() {
        let plugin = InvertedIndexPlugin;
        assert_eq!(plugin.version(), INVERTED_ROW_ADDR_DOMAIN_VERSION);
    }

    fn list_documents<Offset: OffsetSizeTrait>(values: ArrayRef) -> ArrayRef {
        Arc::new(GenericListArray::<Offset>::new(
            Arc::new(Field::new_list_field(values.data_type().clone(), true)),
            OffsetBuffer::from_lengths([2, 1, 0, 2, 1]),
            values,
            Some(NullBuffer::from(vec![true, false, true, true, true])),
        ))
    }

    #[rstest]
    #[case::scalar(std::convert::identity, &[0, 2, 3])]
    #[case::list(list_documents::<i32>, &[0, 3])]
    #[case::large_list(list_documents::<i64>, &[0, 3])]
    #[tokio::test]
    async fn train_and_search_utf8_view(
        #[case] documents: fn(ArrayRef) -> ArrayRef,
        #[case] expected_rows: &[u64],
    ) {
        // In the list cases, row 1 is null but its child contains a matching term.
        let values = vec![
            Some("alpha"),
            None,
            Some("alpha hidden"),
            Some("a longer alpha document"),
            None,
            Some("beta"),
        ];
        let plugin = InvertedIndexPlugin;
        let mut scored_results = Vec::with_capacity(2);
        for values in [
            Arc::new(StringArray::from(values.clone())) as ArrayRef,
            Arc::new(StringViewArray::from(values)) as ArrayRef,
        ] {
            let docs = documents(values);
            let rows = Arc::new(UInt64Array::from_iter_values(0..docs.len() as u64)) as ArrayRef;
            let batch =
                RecordBatch::try_from_iter([("text", docs.clone()), (ROW_ID, rows.clone())])
                    .unwrap();
            assert_eq!(
                flat_full_text_search(&[&batch], "text", "alpha", None).unwrap(),
                expected_rows,
            );

            // The flat path reads `ROW_ID`; training scans row addresses
            // (`InvertedIndexTrainingRequest`). This fixture has no stable row
            // ids, so the two are the same values under either name.
            let training = RecordBatch::try_from_iter([("text", docs), (ROW_ADDR, rows)]).unwrap();
            let schema = training.schema();
            let request = plugin.new_training_request("{}", schema.field(0)).unwrap();
            let input =
                RecordBatchStreamAdapter::new(schema, futures::stream::iter([Ok(training)]));
            let cache = Arc::new(LanceCache::no_cache());
            let directory = TempDir::default();
            let store = Arc::new(LanceIndexStore::new(
                Storage::local().into(),
                directory.obj_path(),
                cache.clone(),
            ));
            plugin
                .train_index(
                    Box::pin(input),
                    store.as_ref(),
                    request,
                    None,
                    noop_progress(),
                )
                .await
                .unwrap();
            let index = InvertedIndex::load(store, None, &cache).await.unwrap();
            let tokens = Arc::new(Tokens::new(vec!["alpha".into()], DocType::Text));
            let (row_ids, scores) = index
                .bm25_search(
                    tokens,
                    Arc::new(FtsSearchParams::default()),
                    Operator::Or,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap();
            let mut scored = row_ids.into_iter().zip(scores).collect::<Vec<_>>();
            scored.sort_by_key(|(row_id, _)| *row_id);
            assert_eq!(
                scored.iter().map(|(row_id, _)| *row_id).collect::<Vec<_>>(),
                expected_rows,
            );
            scored_results.push(scored);
        }
        assert_eq!(scored_results[0], scored_results[1]);
    }

    #[test]
    fn test_details_json_includes_document_granularity() {
        let details = pbold::InvertedIndexDetails {
            document_granularity: pbold::inverted_index_details::DocumentGranularity::ListElement
                as i32,
            ..Default::default()
        };
        let details = prost_types::Any::from_msg(&details).unwrap();

        let json = InvertedIndexPlugin.details_as_json(&details).unwrap();

        assert_eq!(json["document_granularity"], "list_element");
    }

    #[test]
    fn test_new_training_request_defaults_missing_block_size_to_128() {
        let plugin = InvertedIndexPlugin;
        let field = Field::new("text", DataType::Utf8, true);

        let cases = [
            (
                ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
                false,
            ),
            (ScalarIndexParams::new("inverted".to_string()), false),
            (
                ScalarIndexParams::new("inverted".to_string())
                    .with_params(&serde_json::json!({ "with_position": true })),
                true,
            ),
        ];

        for (params, expected_with_position) in cases {
            let request = plugin
                .new_training_request(params.params.as_deref().unwrap_or("{}"), &field)
                .unwrap();
            let request = request
                .as_any()
                .downcast_ref::<InvertedIndexTrainingRequest>()
                .unwrap();

            assert_eq!(request.parameters.posting_block_size(), DEFAULT_BLOCK_SIZE);
            assert_eq!(request.parameters.has_positions(), expected_with_position);
        }
    }

    #[test]
    fn test_should_warn_raw_legacy_pre_frostem_details() {
        let legacy_stemmed = pbold::InvertedIndexDetails {
            stem: true,
            posting_format_version: None,
            ..Default::default()
        };
        assert!(should_warn_raw_legacy_pre_frostem_details(&legacy_stemmed));

        let legacy_unstemmed = pbold::InvertedIndexDetails {
            stem: false,
            posting_format_version: None,
            ..Default::default()
        };
        assert!(!should_warn_raw_legacy_pre_frostem_details(
            &legacy_unstemmed
        ));

        let modern_stemmed = pbold::InvertedIndexDetails {
            stem: true,
            posting_format_version: Some(2),
            ..Default::default()
        };
        assert!(!should_warn_raw_legacy_pre_frostem_details(&modern_stemmed));
    }

    #[tokio::test]
    async fn test_load_index_with_remapping_accepts_raw_legacy_pre_frostem_details() {
        use crate::scalar::lance_format::LanceIndexStore;
        use crate::scalar::registry::VALUE_COLUMN_NAME;
        use arrow_array::{RecordBatch, StringArray, UInt64Array};
        use arrow_schema::Schema;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use lance_core::ROW_ADDR;
        use lance_core::cache::LanceCache;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_io::storage::{Path as ObjectPath, Storage};

        let dir = TempStrDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            ObjectPath::from_filesystem_path(dir.as_str()).unwrap(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["university", "school"])),
                Arc::new(UInt64Array::from(vec![0u64, 1u64])),
            ],
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(vec![Ok(batch)]),
        ));
        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default().stem(true))
            .at_index_version(2);
        builder.update(stream, store.as_ref(), None).await.unwrap();

        let raw_details = prost_types::Any::from_msg(&pbold::InvertedIndexDetails {
            stem: true,
            posting_format_version: None,
            ..Default::default()
        })
        .unwrap();
        let cache = LanceCache::no_cache();
        let plugin = InvertedIndexPlugin;

        // Exercise all three raw-details load entrypoints (load_index,
        // load_index_with_remapping, load_index_partitions) with raw
        // pre-Lance-11 details (`posting_format_version: None, stem: true`).
        plugin
            .load_index(store.clone(), &raw_details, 2, None, &cache)
            .await
            .unwrap();
        plugin
            .load_index_with_remapping(store.clone(), &raw_details, 2, None, &cache)
            .await
            .unwrap();
        plugin
            .load_index_partitions(
                store,
                &raw_details,
                2,
                None,
                None,
                Arc::from([0u64]),
                &cache,
            )
            .await
            .unwrap();
    }
}
