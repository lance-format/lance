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
pub use combined::{
    CombinedCorpusStats, CombinedFieldColumn, FlatFieldStats, build_combined_bm25_scorer,
    build_combined_bm25_scorer_from_totals, collect_flat_combined_field_stats,
    combined_fields_search, combined_fields_search_with_stable_row_ids,
    flat_combined_fields_search_stream, flat_combined_fields_search_with_scorer_stream,
    validate_combined_tokenizers,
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
    cross_column_compound_search, cross_column_compound_search_with_stable_row_ids,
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

use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens, uses_fuzzy_expansion};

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
        }
    }

    /// Canonical terms, phrase offsets and logical groups selected for the corpus.
    pub fn tokens(&self) -> &Arc<Tokens> {
        &self.tokens
    }

    /// Corpus statistics paired with the canonical vocabulary.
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

    pub(in crate::scalar::inverted) fn term_ids(&self) -> Option<&PreparedTermIds> {
        self.term_ids.as_deref()
    }
}

pub(crate) fn final_query_tokens(
    indices: &[Arc<InvertedIndex>],
    query_tokens: &Tokens,
    params: &FtsSearchParams,
    operator: Operator,
) -> Result<Tokens> {
    if !uses_fuzzy_expansion(params.fuzziness) {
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

static LANCE_FTS_SYNC_DF_ENABLED: LazyLock<bool> = LazyLock::new(|| {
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
    let (tokens, has_all_query_positions) = if uses_fuzzy_expansion(params.fuzziness) {
        let tokens = Arc::new(final_query_tokens(
            indices,
            &query_tokens,
            params,
            operator,
        )?);
        let has_all_query_positions =
            has_all_query_positions(&query_tokens, tokens.as_ref(), params.phrase_slop.is_some());
        (tokens, has_all_query_positions)
    } else {
        (Arc::new(query_tokens), true)
    };
    let (terms, term_by_token) = unique_terms(tokens.as_ref());
    let mut term_ids = None;
    let (scorer, can_reuse_scorer) = if let Some(scorer) = base_scorer {
        if let Some(missing) = terms
            .iter()
            .find(|term| !scorer.token_docs.contains_key(term.as_str()))
        {
            return Err(lance_core::Error::invalid_input(format!(
                "injected BM25 scorer is missing compound FTS token '{missing}'"
            )));
        }
        (scorer, false)
    } else if let Some((scorer, segment_token_ids)) =
        bm25_scorer_from_loaded_stats(indices, &terms)?
    {
        let mut prepared_term_ids = PreparedTermIds::new(term_by_token, terms.len());
        for (index, token_ids) in indices.iter().zip(segment_token_ids) {
            prepared_term_ids.push_segment(index, token_ids)?;
        }
        term_ids = Some(Arc::new(prepared_term_ids));
        (scorer, true)
    } else {
        // Read the segments' statistics together rather than one segment
        // after another, up to the largest IO parallelism among the segments'
        // stores, so uncached statistics cost about one segment's read latency
        // per window instead of the sum over all segments.
        let parallelism = indices
            .iter()
            .map(|index| index.store.io_parallelism())
            .max()
            .unwrap_or(1)
            .min(indices.len());
        // Collected first: holding a lazily mapped iterator across the await
        // makes rustc check `Send` for the closure over every lifetime
        // (rust-lang/rust#64552), which fails where callers box this future.
        let fetches = indices
            .iter()
            .map(|index| index.bm25_stats_for_terms(&terms, metrics))
            .collect::<Vec<_>>();
        let segment_stats = stream::iter(fetches)
            .buffered(parallelism)
            .try_collect::<Vec<_>>()
            .await?;
        let scorer = merge_loaded_bm25_stats(&terms, segment_stats)?.ok_or_else(|| {
            lance_core::Error::internal("BM25 scorer aggregation requires at least one segment")
        })?;
        (scorer, true)
    };

    Ok(PreparedBm25Query {
        tokens,
        scorer,
        has_all_query_positions,
        can_reuse_scorer,
        term_ids,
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
    pub async fn train_inverted_index(
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        params: InvertedIndexParams,
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        let index_version = Self::preserving_folding_index_version(&params)
            .unwrap_or(INVERTED_ROW_ADDR_DOMAIN_VERSION);
        Self::train_inverted_index_at_version(
            data,
            index_store,
            params,
            fragment_ids,
            progress,
            index_version,
        )
        .await
    }

    /// The version a segment trained with `params` must be committed at
    /// because it folds with the preserving algorithm, or `None` when it
    /// folds with the historical one and the usual version rules apply.
    ///
    /// The format version is the only record of the algorithm: a segment that
    /// folds with [`AsciiFoldingPolicy::PreserveNonAscii`] is committed at
    /// [`INVERTED_PRESERVING_FOLDING_VERSION`], which readers that do not
    /// know the algorithm do not support, so they skip it rather than fold
    /// query text differently from the indexed text. It is always in the
    /// row-address domain.
    pub fn preserving_folding_index_version(params: &InvertedIndexParams) -> Option<u32> {
        params
            .writes_preserving_folding()
            .then_some(INVERTED_PRESERVING_FOLDING_VERSION)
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
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
        index_version: u32,
    ) -> Result<CreatedIndex> {
        let fragment_mask = fragment_ids.as_ref().and_then(|frag_ids| {
            if !frag_ids.is_empty() {
                // Create a mask with fragment_id in high 32 bits for distributed indexing
                // This mask is used to filter partitions belonging to specific fragments
                // If multiple fragments processed, use first fragment_id <<32 as mask
                Some((frag_ids[0] as u64) << 32)
            } else {
                None
            }
        });

        params.validate_format_version()?;
        if let Some(required) = Self::preserving_folding_index_version(&params) {
            if index_version != required {
                return Err(Error::invalid_input(format!(
                    "cannot train an FTS segment at index_version {index_version}: a segment \
                     that folds with {:?} is committed at {required}",
                    params.effective_ascii_folding_policy()
                )));
            }
        } else {
            let legacy_version = Self::legacy_index_version(&params);
            if index_version != INVERTED_ROW_ADDR_DOMAIN_VERSION && index_version != legacy_version
            {
                return Err(Error::invalid_input(format!(
                    "cannot train an FTS segment at index_version {index_version}: this build \
                     writes {INVERTED_ROW_ADDR_DOMAIN_VERSION} (the row-address domain) or \
                     {legacy_version} (the pre-migration version for these parameters)"
                )));
            }
        }
        let details = pbold::InvertedIndexDetails::try_from(&params)?;
        let mut inverted_index =
            InvertedIndexBuilder::new_with_fragment_mask(params, fragment_mask)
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
    /// Whether the dataset trained over uses stable row ids (see
    /// [`TrainingRequest::set_stable_row_ids`]). Assumed until told
    /// otherwise, which keeps the row-address domain the training data is
    /// always scanned in.
    stable_row_ids: bool,
    /// The `index_version` the trained segment will be committed with, which
    /// also decides the column it writes document identities under (see
    /// [`InvertedIndexPlugin::identity_column_for_version`]) and the ASCII
    /// folding algorithm it selects. Always derived from the other fields by
    /// [`Self::resolve_index_version`].
    index_version: u32,
}

impl InvertedIndexTrainingRequest {
    pub fn new(parameters: InvertedIndexParams) -> Self {
        let mut request = Self {
            parameters,
            criteria: TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
            stable_row_ids: true,
            index_version: INVERTED_ROW_ADDR_DOMAIN_VERSION,
        };
        request.resolve_index_version();
        request
    }

    fn resolve_index_version(&mut self) {
        self.index_version = if let Some(version) =
            InvertedIndexPlugin::preserving_folding_index_version(&self.parameters)
        {
            // The version selects the preserving algorithm and gates the
            // segment from readers that predate it, whatever the row-id
            // layout.
            version
        } else if self.stable_row_ids {
            INVERTED_ROW_ADDR_DOMAIN_VERSION
        } else {
            // Training always scans row addresses. Without stable row ids a
            // row id is that same value, so the segment can be committed in
            // the pre-migration format an older reader still understands --
            // and naming the version here, before training, is what makes it
            // write that format's `ROW_ID` column too.
            InvertedIndexPlugin::legacy_index_version(&self.parameters)
        };
    }
}

impl TrainingRequest for InvertedIndexTrainingRequest {
    fn set_stable_row_ids(&mut self, stable_row_ids: bool) {
        self.stable_row_ids = stable_row_ids;
        self.resolve_index_version();
    }

    /// The segment folds the way segments at `index_version` do, so it is
    /// written at a version that selects the same algorithm.
    fn set_compatible_index_version(&mut self, index_version: u32) {
        self.parameters.ascii_folding_policy =
            Some(ascii_folding_policy_for_version(index_version));
        self.resolve_index_version();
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
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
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
            fragment_ids,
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
        let details = decode_inverted_details(index_details)?;
        let policy = ascii_folding_policy_for_version(index_version);
        let index = match batch_remapping {
            Some(remapping) => {
                InvertedIndex::load_with_remapping(index_store, Some(remapping), segment_cache)
                    .in_domain_of_version(index_version)
                    .with_ascii_folding_policy(policy)
                    .with_partition_ids(partition_ids)
                    .await?
            }
            None => {
                InvertedIndex::load(index_store, frag_reuse_index, segment_cache)
                    .in_domain_of_version(index_version)
                    .with_ascii_folding_policy(policy)
                    .with_partition_ids(partition_ids)
                    .await?
            }
        };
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
        INVERTED_PRESERVING_FOLDING_VERSION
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
        let details = decode_inverted_details(index_details)?;
        let policy = ascii_folding_policy_for_version(index_version);
        let index = InvertedIndex::load(index_store, frag_reuse_index, cache)
            .in_domain_of_version(index_version)
            .with_ascii_folding_policy(policy)
            .await?;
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

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let details = decode_inverted_details(index_details)?;
        let policy = ascii_folding_policy_for_version(index_version);
        let index = InvertedIndex::load_with_remapping(index_store, frag_reuse_index, cache)
            .in_domain_of_version(index_version)
            .with_ascii_folding_policy(policy)
            .await?;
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
        let snapshot = self.cache_snapshot(index.as_ref())?;
        cache
            .insert_unsized_with_key(
                &ScalarIndexCacheKey,
                Arc::new(StoreBoundScalarIndexCacheEntry::with_snapshot(
                    index_store,
                    index,
                    snapshot,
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
        let Some(entry) = cache.get_unsized_with_key(&ScalarIndexCacheKey).await else {
            return Ok(None);
        };
        if let Some(index) = entry.index_for_store(&index_store) {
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
    use lance_io::object_store::ObjectStore;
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
    fn test_plugin_version_tracks_preserving_folding_version() {
        let plugin = InvertedIndexPlugin;
        assert_eq!(plugin.version(), INVERTED_PRESERVING_FOLDING_VERSION);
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
                ObjectStore::local().into(),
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

    /// Train an FTS segment through the plugin, as `create_index` does; with
    /// `compatible_version`, as a build extending segments at that version
    /// does.
    async fn train_fts_through_plugin(
        params: &str,
        compatible_version: Option<u32>,
        values: &[&str],
    ) -> (CreatedIndex, Arc<LanceIndexStore>, TempDir) {
        let plugin = InvertedIndexPlugin;
        let docs = Arc::new(StringArray::from(values.to_vec())) as ArrayRef;
        let rows = Arc::new(UInt64Array::from_iter_values(0..values.len() as u64)) as ArrayRef;
        let training = RecordBatch::try_from_iter([("text", docs), (ROW_ADDR, rows)]).unwrap();
        let schema = training.schema();
        let mut request = plugin
            .new_training_request(params, schema.field(0))
            .unwrap();
        if let Some(version) = compatible_version {
            request.set_compatible_index_version(version);
        }
        let input = RecordBatchStreamAdapter::new(schema, futures::stream::iter([Ok(training)]));
        let directory = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            ObjectStore::local().into(),
            directory.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let created = plugin
            .train_index(
                Box::pin(input),
                store.as_ref(),
                request,
                None,
                noop_progress(),
            )
            .await
            .unwrap();
        (created, store, directory)
    }

    async fn load_fts_through_plugin(
        store: Arc<LanceIndexStore>,
        details: &prost_types::Any,
        index_version: u32,
    ) -> Result<Arc<dyn ScalarIndex>> {
        InvertedIndexPlugin
            .load_index(store, details, index_version, None, &LanceCache::no_cache())
            .await
    }

    fn query_tokens(index: &InvertedIndex, query: &str) -> Vec<String> {
        let mut tokenizer = index.tokenizer();
        let mut stream = tokenizer.token_stream_for_search(query);
        let mut tokens = Vec::new();
        while stream.advance() {
            tokens.push(stream.token().text.clone());
        }
        tokens
    }

    async fn fts_rows(index: &InvertedIndex, query: &str) -> Vec<u64> {
        let tokens = Arc::new(Tokens::new(query_tokens(index, query), DocType::Text));
        let (mut rows, _) = index
            .bm25_search(
                tokens,
                Arc::new(FtsSearchParams::default()),
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        rows.sort();
        rows
    }

    /// A new FTS index is written at the version that selects the preserving
    /// algorithm; a segment trained to extend segments written before that
    /// version builds what every older writer built. The details are the same
    /// either way. Each folds query text the way it folded the documents.
    #[rstest]
    // Folding runs on each token after splitting, so "½" stays one token, "1/2",
    // and no longer matches the "12" of the third document.
    #[case::new_index(None, INVERTED_PRESERVING_FOLDING_VERSION, &["1/2"], &[0])]
    #[case::extends_v4(
        Some(INVERTED_ROW_ADDR_DOMAIN_VERSION),
        INVERTED_ROW_ADDR_DOMAIN_VERSION,
        &["12"],
        &[0, 2]
    )]
    #[case::extends_v5(
        Some(INVERTED_PRESERVING_FOLDING_VERSION),
        INVERTED_PRESERVING_FOLDING_VERSION,
        &["1/2"],
        &[0]
    )]
    #[tokio::test]
    async fn test_fts_ascii_folding_round_trip(
        #[case] compatible_version: Option<u32>,
        #[case] expected_version: u32,
        #[case] expected_tokens: &[&str],
        #[case] expected_rows: &[u64],
    ) {
        let (created, store, _directory) = train_fts_through_plugin(
            "{}",
            compatible_version,
            &["\u{bd} cup", "1/2 cup", "12 cup"],
        )
        .await;
        assert_eq!(created.index_version, expected_version);
        let details = decode_inverted_details(&created.index_details).unwrap();
        assert_eq!(
            details,
            pbold::InvertedIndexDetails::try_from(
                &InvertedIndexParams::from_training_json("{}").unwrap()
            )
            .unwrap()
        );

        let index = load_fts_through_plugin(store, &created.index_details, created.index_version)
            .await
            .unwrap();
        let index = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(query_tokens(index, "\u{bd}"), expected_tokens);
        assert_eq!(fts_rows(index, "\u{bd}").await, expected_rows);

        // The derived parameters name no algorithm: a segment trained from
        // them alone is a new index, and one told it extends this segment
        // keeps this segment's version.
        let derived = index.derive_index_params().unwrap();
        let derived_json = derived.params.as_deref().unwrap();
        let value: serde_json::Value = serde_json::from_str(derived_json).unwrap();
        assert!(value.get("ascii_folding_policy").is_none(), "{value}");
        let (extended, _store, _directory) =
            train_fts_through_plugin(derived_json, Some(created.index_version), &["\u{bd} cup"])
                .await;
        assert_eq!(extended.index_version, created.index_version);
    }

    /// The folding algorithm is not a creation option: a request naming one
    /// is an unknown key, which the parameters ignore, and builds a new index.
    #[tokio::test]
    async fn test_fts_ascii_folding_policy_is_not_a_training_param() {
        let (created, _store, _directory) = train_fts_through_plugin(
            r#"{"ascii_folding_policy":"historical"}"#,
            None,
            &["\u{bd} cup"],
        )
        .await;
        assert_eq!(created.index_version, INVERTED_PRESERVING_FOLDING_VERSION);
    }

    /// "㈜" (U+321C) folds to "(주)" with the preserving algorithm, and to
    /// "()" with the historical one, which then matches a document that spells
    /// "()".
    #[rstest]
    #[case::new_index(
        None,
        INVERTED_PRESERVING_FOLDING_VERSION,
        "(\u{c8fc})\u{d55c}\u{ad6d}",
        &[0]
    )]
    #[case::extends_v4(
        Some(INVERTED_ROW_ADDR_DOMAIN_VERSION),
        INVERTED_ROW_ADDR_DOMAIN_VERSION,
        "()\u{d55c}\u{ad6d}",
        &[0, 1]
    )]
    #[tokio::test]
    async fn test_fts_folds_parenthesized_hangul(
        #[case] compatible_version: Option<u32>,
        #[case] expected_version: u32,
        #[case] expected_token: &str,
        #[case] expected_rows: &[u64],
    ) {
        let (created, store, _directory) = train_fts_through_plugin(
            r#"{"base_tokenizer":"whitespace"}"#,
            compatible_version,
            &["\u{321c}\u{d55c}\u{ad6d}", "()\u{d55c}\u{ad6d}"],
        )
        .await;
        assert_eq!(created.index_version, expected_version);
        let index = load_fts_through_plugin(store, &created.index_details, created.index_version)
            .await
            .unwrap();
        let index = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
        let query = "\u{321c}\u{d55c}\u{ad6d}";
        assert_eq!(query_tokens(index, query), [expected_token]);
        assert_eq!(fts_rows(index, query).await, expected_rows);
    }

    /// The version a segment is opened at alone selects how query text is
    /// folded: versions 4 and 5 share a layout, so the same files open at
    /// either.
    #[rstest]
    #[case::historical_at_v5(
        Some(INVERTED_ROW_ADDR_DOMAIN_VERSION),
        INVERTED_PRESERVING_FOLDING_VERSION,
        "1/2"
    )]
    #[case::preserving_at_v4(None, INVERTED_ROW_ADDR_DOMAIN_VERSION, "12")]
    #[tokio::test]
    async fn test_fts_version_selects_query_folding(
        #[case] compatible_version: Option<u32>,
        #[case] index_version: u32,
        #[case] expected: &str,
    ) {
        let (created, store, _directory) =
            train_fts_through_plugin("{}", compatible_version, &["alpha"]).await;
        let index = load_fts_through_plugin(store, &created.index_details, index_version)
            .await
            .unwrap();
        let index = index.as_any().downcast_ref::<InvertedIndex>().unwrap();
        assert_eq!(query_tokens(index, "\u{bd}"), [expected]);
    }

    /// Without folding the algorithm changes no token, so a new index keeps
    /// the version written before the preserving algorithm existed.
    #[tokio::test]
    async fn test_fts_without_folding_keeps_row_addr_version() {
        let (created, _store, _directory) =
            train_fts_through_plugin(r#"{"ascii_folding":false}"#, None, &["\u{bd} cup"]).await;
        assert_eq!(created.index_version, INVERTED_ROW_ADDR_DOMAIN_VERSION);
    }
}
