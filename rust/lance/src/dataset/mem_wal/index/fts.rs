// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! In-memory Full-Text Search (FTS) index with single-writer / multi-reader
//! semantics.
//!
//! # Concurrency model
//!
//! - **One writer** (`insert` / `insert_with_batch_position`) at a time per
//!   index. Callers are responsible for that invariant; this is consistent
//!   with `IndexStore`'s usage from `ShardWriter`.
//! - **Many readers** (`search*`, `expand_fuzzy`, `to_index_builder`)
//!   in parallel with the writer. Reads are lock-free aside from a brief
//!   tokenizer-pool checkout.
//! - **Background workers** build frozen tails into partitions and merge
//!   partitions. A freeze and a partition publish each store a new
//!   [`IndexState`] under one lock, so neither loses the other's update.
//! - **Per-batch monotonic visibility**: a reader either sees every row of
//!   batch `b` or none of them. A reader never sees a batch numbered above
//!   the published `visible_count`. BM25 statistics observed by a reader
//!   (`doc_count`, `total_tokens`, per-term `df`) are mutually consistent
//!   with the postings the reader walks.
//!
//! # Partition-structured layout
//!
//! The index is a set of immutable [`Partition`]s plus a bounded mutable
//! `tail` ([`TailIndex`]). Each partition holds a frozen slice of inserts as
//! on-disk-shaped posting lists and is queried with block-max WAND in
//! ≈O(matches). The tail accumulates recent inserts in a per-batch-chunk
//! layout and is searched in place. Once it crosses `freeze_threshold_rows`
//! the writer moves it to a short queue of frozen tails and starts a fresh
//! one; a background worker builds each frozen tail into a new partition and
//! publishes it in the frozen tail's place, so a put never waits for the
//! build. The `{partitions, frozen, tail}` triple lives behind one
//! [`ArcSwap`] ([`IndexState`]) and every document is in exactly one of them,
//! so a reader never sees a doc twice or misses one across a freeze or a
//! publish.
//!
//! Within the tail, visibility is published atomically by replacing a single
//! `Snapshot` via `ArcSwap`. The writer first installs all term chunks into
//! the per-term `ArcSwap<TermSlice>` slots, then atomically swaps in a new
//! `Snapshot` whose `visible_count` covers the new batch. Readers load the
//! `Snapshot` first and filter every term chunk by `batch_position <
//! snapshot.visible_count`. Frozen partitions are fully visible by
//! construction, and a frozen tail's snapshot no longer changes.
//!
//! # On-disk format
//!
//! At flush time we hand off to `lance_index::scalar::inverted::builder::InnerBuilder`
//! via `to_index_builder`, which merges every partition and the tail
//! into one builder. The on-disk format is unchanged from Lance's existing
//! inverted index.

#![allow(clippy::type_complexity)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use arc_swap::ArcSwap;
use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_schema::Field as ArrowField;
use crossbeam_skiplist::SkipMap;
use fst::automaton::{Automaton, Levenshtein, Str};
use fst::{IntoStreamer, Map, Streamer};
use lance_arrow::json::{convert_lance_json_to_arrow, has_json_fields};
use lance_bitpacking::{BitPacker, BitPacker4x};
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_index::scalar::IndexStore as _;
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::inverted::query::{
    FtsQuery, Operator, Tokens, collect_query_tokens, fuzzy_term_options,
};
use lance_index::scalar::inverted::tokenizer::document_tokenizer::LanceTokenizer;
use lance_index::scalar::inverted::{DocSet, MemBM25Scorer, Scorer, TokenSet, select_fuzzy_terms};
use lance_table::format::IndexMetadata;
use lance_tokenizer::TokenStream;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use lance_index::IndexType;
use lance_index::pbold;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
use prost::Message as _;

use super::super::memtable::batch_store::StoredBatch;
use super::RowPosition;
use super::plugin::{
    FlushContext, FlushOutcome, MemIndex, MemIndexBuildContext, MemIndexPlugin, MemIndexSpec,
    ResolveContext, ResolvedIndex,
};
use super::query::{FtsMemQuery, MemMatches, MemQuery, RankedMatch, SearchContext};
use crate::index::scalar::inverted::{FtsDocument, ResolvedFtsField, resolve_fts_field};

/// In-memory FTS index entry returned from search.
#[derive(Debug, Clone)]
pub struct FtsEntry {
    /// Row position in MemTable.
    pub row_position: RowPosition,
    /// Root-to-leaf physical list ordinals for a ListElement document.
    pub doc_index: Option<Vec<u32>>,
    /// BM25 score for this document.
    pub score: f32,
}

/// The documents of `batch` for the index's field. A put batch carries a JSON
/// column as stored JSONB, while the traversal reads JSON text: decode only the
/// indexed column, as the base index build's scan does. A batch whose indexed
/// column holds no JSON is read as is.
fn extract_documents(resolved: &ResolvedFtsField, batch: &RecordBatch) -> Result<Vec<FtsDocument>> {
    let schema = batch.schema_ref();
    match schema.column_with_name(&resolved.root_column) {
        Some((index, field)) if has_json_fields(field) => {
            let decoded = convert_lance_json_to_arrow(&batch.project(&[index])?)?;
            resolved.documents_from_batch(&decoded)
        }
        _ => resolved.documents_from_batch(batch),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct DocumentKey {
    row_position: RowPosition,
    doc_index: Vec<u32>,
}

impl FtsEntry {
    fn key(&self) -> DocumentKey {
        DocumentKey {
            row_position: self.row_position,
            doc_index: self.doc_index.clone().unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone)]
struct DocumentMetadata {
    key: DocumentKey,
    num_tokens: u32,
}

fn doc_set_key(docs: &DocSet, doc_id: u32) -> DocumentKey {
    DocumentKey {
        row_position: docs.row_id(doc_id),
        doc_index: (0..docs.coordinate_rank())
            .map(|rank| docs.coordinate(doc_id, rank))
            .collect(),
    }
}

fn public_doc_index(coordinates: &[u32]) -> Option<Vec<u32>> {
    (!coordinates.is_empty()).then(|| coordinates.to_vec())
}

/// Full-text search query expression for composable queries.
#[derive(Debug, Clone)]
pub enum FtsQueryExpr {
    /// Simple term match query.
    Match {
        /// Column this leaf searches. `None` binds to the query's single column;
        /// a tree whose leaves name different columns carries `Some` on each.
        column: Option<String>,
        /// The search query string.
        query: String,
        /// The operator used to combine tokenized query terms.
        operator: Operator,
        /// Boost factor applied to the score (default 1.0).
        boost: f32,
    },
    /// Phrase query with optional slop.
    Phrase {
        /// Column this leaf searches. `None` binds to the query's single column;
        /// a tree whose leaves name different columns carries `Some` on each.
        column: Option<String>,
        /// The phrase to search for.
        query: String,
        /// Maximum allowed distance between consecutive tokens.
        slop: u32,
        /// Boost factor applied to the score (default 1.0).
        boost: f32,
    },
    /// Fuzzy match query with typo tolerance.
    Fuzzy {
        /// Column this leaf searches. `None` binds to the query's single column;
        /// a tree whose leaves name different columns carries `Some` on each.
        column: Option<String>,
        /// The search query string.
        query: String,
        /// Maximum edit distance (Levenshtein distance).
        /// `None` means auto-fuzziness based on token length.
        fuzziness: Option<u32>,
        /// Number of initial characters that must match exactly.
        prefix_length: u32,
        /// Maximum number of terms to expand to.
        max_expansions: usize,
        /// `Or` unions every expansion; `And` requires a match from each query
        /// term's expansions.
        operator: Operator,
        /// Boost factor applied to the score (default 1.0).
        boost: f32,
    },
    /// Boolean combination of queries.
    Boolean {
        /// All MUST clauses must match and contribute to the score.
        must: Vec<Self>,
        /// At least one SHOULD clause should match (adds to score).
        should: Vec<Self>,
        /// No MUST_NOT clause may match (excludes documents).
        must_not: Vec<Self>,
    },
    /// Boosting query with a positive and an optional negative component.
    Boost {
        /// Documents must match this query.
        positive: Box<Self>,
        /// Optional query whose matches are demoted.
        negative: Option<Box<Self>>,
        /// How strongly a document matching `negative` is demoted: its score
        /// becomes `positive - negative_boost * negative_score`. `0.0` is no
        /// demotion, and larger values demote harder — the same contract the
        /// compound scorer applies to committed data, so both tiers rank a
        /// boost query identically. Scores may go negative.
        negative_boost: f32,
    },
    /// Disjunction scored by the best child: a document's score is the highest
    /// among the children that match it (`DisjunctionScore::Max`), which is how
    /// the compound scorer ranks a multi-match over committed data. The
    /// children are the leaves of an index-level multi-match, each bound to its
    /// own column, so a tree spanning fields still routes leaf by leaf.
    MultiMatch {
        /// The alternatives, scored independently.
        children: Vec<Self>,
    },
}

/// Default maximum number of fuzzy expansions.
pub const DEFAULT_MAX_EXPANSIONS: usize = 50;

/// Default WAND factor for full recall (no early termination).
pub const DEFAULT_WAND_FACTOR: f32 = 1.0;

/// Search options for controlling performance/recall tradeoffs.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// WAND factor for early termination (0.0 to 1.0).
    /// 1.0 = full recall (default).
    pub wand_factor: f32,
    /// Maximum number of results to return. None means unlimited.
    pub limit: Option<usize>,
    /// Whether to also search the mutable tail (rows written since the last
    /// freeze). `true` (default) is read-your-writes: every completed batch is
    /// visible, at the cost of scanning the un-indexed tail on each query.
    /// `false` searches only frozen rows — the immutable partitions and any
    /// frozen tail whose partition is still being built — the Lucene model (a
    /// reader sees only flushed segments), which removes the tail scan from
    /// the hot path. Trades read-recency for query latency.
    pub include_tail: bool,
    /// Whether to skip the whole tail scan when its score upper bound cannot
    /// beat the current top-k threshold (block-max-style tail pruning). `true`
    /// (default) prunes; `false` always scans the visible tail. Only affects
    /// top-k term queries; exposed mainly to A/B the optimization.
    pub tail_skip: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            wand_factor: DEFAULT_WAND_FACTOR,
            limit: None,
            include_tail: true,
            tail_skip: true,
        }
    }
}

impl SearchOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the WAND factor for early termination.
    pub fn with_wand_factor(mut self, wand_factor: f32) -> Self {
        self.wand_factor = wand_factor.clamp(0.0, 1.0);
        self
    }

    /// Set the maximum number of results to return.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Set whether to search the mutable tail (see [`Self::include_tail`]).
    pub fn with_include_tail(mut self, include_tail: bool) -> Self {
        self.include_tail = include_tail;
        self
    }

    /// Set whether to prune the tail scan by score bound (see [`Self::tail_skip`]).
    pub fn with_tail_skip(mut self, tail_skip: bool) -> Self {
        self.tail_skip = tail_skip;
        self
    }
}

impl FtsQueryExpr {
    pub fn match_query(query: impl Into<String>) -> Self {
        Self::match_query_with_operator(query, Operator::Or)
    }

    pub fn match_query_with_operator(query: impl Into<String>, operator: Operator) -> Self {
        Self::Match {
            column: None,
            query: query.into(),
            operator,
            boost: 1.0,
        }
    }

    pub fn phrase(query: impl Into<String>) -> Self {
        Self::Phrase {
            column: None,
            query: query.into(),
            slop: 0,
            boost: 1.0,
        }
    }

    pub fn phrase_with_slop(query: impl Into<String>, slop: u32) -> Self {
        Self::Phrase {
            column: None,
            query: query.into(),
            slop,
            boost: 1.0,
        }
    }

    /// Fuzzy leaf with AUTO distance, OR semantics, and default options.
    pub fn fuzzy(query: impl Into<String>) -> Self {
        Self::Fuzzy {
            column: None,
            query: query.into(),
            fuzziness: None,
            prefix_length: 0,
            max_expansions: DEFAULT_MAX_EXPANSIONS,
            operator: Operator::Or,
            boost: 1.0,
        }
    }

    /// Fuzzy leaf with a fixed edit distance and OR semantics.
    pub fn fuzzy_with_distance(query: impl Into<String>, fuzziness: u32) -> Self {
        Self::Fuzzy {
            column: None,
            query: query.into(),
            fuzziness: Some(fuzziness),
            prefix_length: 0,
            max_expansions: DEFAULT_MAX_EXPANSIONS,
            operator: Operator::Or,
            boost: 1.0,
        }
    }

    /// Fuzzy leaf with OR semantics; `fuzziness: None` selects AUTO distance.
    pub fn fuzzy_with_options(
        query: impl Into<String>,
        fuzziness: Option<u32>,
        prefix_length: u32,
        max_expansions: usize,
    ) -> Self {
        Self::Fuzzy {
            column: None,
            query: query.into(),
            fuzziness,
            prefix_length,
            max_expansions,
            operator: Operator::Or,
            boost: 1.0,
        }
    }

    pub fn boolean() -> BooleanQueryBuilder {
        BooleanQueryBuilder::new()
    }

    pub fn boosting(positive: Self) -> Self {
        Self::Boost {
            positive: Box::new(positive),
            negative: None,
            negative_boost: 1.0,
        }
    }

    pub fn boosting_with_negative(positive: Self, negative: Self, negative_boost: f32) -> Self {
        Self::Boost {
            positive: Box::new(positive),
            negative: Some(Box::new(negative)),
            negative_boost,
        }
    }

    /// Set how a `Match` or `Fuzzy` leaf combines its terms; compound shapes
    /// carry no operator and are returned unchanged.
    pub fn with_operator(self, operator: Operator) -> Self {
        match self {
            Self::Match {
                column,
                query,
                boost,
                ..
            } => Self::Match {
                column,
                query,
                operator,
                boost,
            },
            Self::Fuzzy {
                column,
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                boost,
                ..
            } => Self::Fuzzy {
                column,
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                operator,
                boost,
            },
            other => other,
        }
    }

    /// Set a leaf's boost; compound shapes are returned unchanged.
    pub fn with_boost(self, boost: f32) -> Self {
        match self {
            Self::Match {
                column,
                query,
                operator,
                ..
            } => Self::Match {
                column,
                query,
                operator,
                boost,
            },
            Self::Phrase {
                column,
                query,
                slop,
                ..
            } => Self::Phrase {
                column,
                query,
                slop,
                boost,
            },
            Self::Fuzzy {
                column,
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                operator,
                ..
            } => Self::Fuzzy {
                column,
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                operator,
                boost,
            },
            // Compound nodes don't carry a top-level boost field today.
            // Preserved as-is to keep behavior identical to the previous impl.
            other @ (Self::Boolean { .. } | Self::Boost { .. } | Self::MultiMatch { .. }) => other,
        }
    }

    /// Bind this leaf to `column`. Compound nodes carry no binding of their
    /// own; bind their leaves instead.
    pub fn with_column(self, column: impl Into<String>) -> Self {
        let bound = Some(column.into());
        match self {
            Self::Match {
                query,
                operator,
                boost,
                ..
            } => Self::Match {
                column: bound,
                query,
                operator,
                boost,
            },
            Self::Phrase {
                query, slop, boost, ..
            } => Self::Phrase {
                column: bound,
                query,
                slop,
                boost,
            },
            Self::Fuzzy {
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                operator,
                boost,
                ..
            } => Self::Fuzzy {
                column: bound,
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                operator,
                boost,
            },
            other @ (Self::Boolean { .. } | Self::Boost { .. } | Self::MultiMatch { .. }) => other,
        }
    }

    /// The column this leaf searches, or `None` for a compound node or an
    /// unbound leaf.
    pub fn column(&self) -> Option<&str> {
        match self {
            Self::Match { column, .. }
            | Self::Phrase { column, .. }
            | Self::Fuzzy { column, .. } => column.as_deref(),
            Self::Boolean { .. } | Self::Boost { .. } | Self::MultiMatch { .. } => None,
        }
    }

    /// Bind every leaf that names no column to `column`, leaving bound leaves
    /// alone. Lets a tree built from bare terms be attached to one field.
    pub fn bind_unbound_leaves(self, column: &str) -> Self {
        match self {
            Self::Boolean {
                must,
                should,
                must_not,
            } => Self::Boolean {
                must: bind_all(must, column),
                should: bind_all(should, column),
                must_not: bind_all(must_not, column),
            },
            Self::Boost {
                positive,
                negative,
                negative_boost,
            } => Self::Boost {
                positive: Box::new(positive.bind_unbound_leaves(column)),
                negative: negative.map(|n| Box::new(n.bind_unbound_leaves(column))),
                negative_boost,
            },
            Self::MultiMatch { children } => Self::MultiMatch {
                children: bind_all(children, column),
            },
            leaf if leaf.column().is_some() => leaf,
            leaf => leaf.with_column(column),
        }
    }

    /// Whether any leaf of this tree names no column. Cross-column routing has
    /// no single column to fall back to, so such a tree cannot be evaluated.
    pub fn has_unbound_leaf(&self) -> bool {
        match self {
            Self::Boolean {
                must,
                should,
                must_not,
            } => must
                .iter()
                .chain(should)
                .chain(must_not)
                .any(Self::has_unbound_leaf),
            Self::Boost {
                positive, negative, ..
            } => {
                positive.has_unbound_leaf()
                    || negative.as_ref().is_some_and(|n| n.has_unbound_leaf())
            }
            Self::MultiMatch { children } => children.iter().any(Self::has_unbound_leaf),
            leaf => leaf.column().is_none(),
        }
    }

    /// Every leaf that names a column, with that column, in tree order.
    pub fn bound_leaves(&self) -> Vec<(&str, &Self)> {
        fn visit<'a>(expr: &'a FtsQueryExpr, out: &mut Vec<(&'a str, &'a FtsQueryExpr)>) {
            match expr {
                FtsQueryExpr::Boolean {
                    must,
                    should,
                    must_not,
                } => must
                    .iter()
                    .chain(should)
                    .chain(must_not)
                    .for_each(|child| visit(child, out)),
                FtsQueryExpr::Boost {
                    positive, negative, ..
                } => {
                    visit(positive, out);
                    if let Some(negative) = negative {
                        visit(negative, out);
                    }
                }
                FtsQueryExpr::MultiMatch { children } => {
                    children.iter().for_each(|child| visit(child, out))
                }
                leaf => {
                    if let Some(column) = leaf.column() {
                        out.push((column, leaf));
                    }
                }
            }
        }
        let mut out = Vec::new();
        visit(self, &mut out);
        out
    }

    /// Distinct columns this tree's leaves name, in tree order. An unbound leaf
    /// contributes nothing, so an all-unbound tree yields an empty vec.
    pub fn columns(&self) -> Vec<&str> {
        fn visit<'a>(expr: &'a FtsQueryExpr, out: &mut Vec<&'a str>) {
            match expr {
                FtsQueryExpr::Boolean {
                    must,
                    should,
                    must_not,
                } => {
                    for child in must.iter().chain(should).chain(must_not) {
                        visit(child, out);
                    }
                }
                FtsQueryExpr::Boost {
                    positive, negative, ..
                } => {
                    visit(positive, out);
                    if let Some(negative) = negative {
                        visit(negative, out);
                    }
                }
                FtsQueryExpr::MultiMatch { children } => {
                    for child in children {
                        visit(child, out);
                    }
                }
                leaf => {
                    if let Some(column) = leaf.column()
                        && !out.contains(&column)
                    {
                        out.push(column);
                    }
                }
            }
        }
        let mut out = Vec::new();
        visit(self, &mut out);
        out
    }
}

fn bind_all(exprs: Vec<FtsQueryExpr>, column: &str) -> Vec<FtsQueryExpr> {
    exprs
        .into_iter()
        .map(|expr| expr.bind_unbound_leaves(column))
        .collect()
}

/// Levenshtein distance using two-row dynamic programming.
pub fn levenshtein_distance(a: &str, b: &str) -> u32 {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    if m == 0 {
        return n as u32;
    }
    if n == 0 {
        return m as u32;
    }

    let mut prev_row: Vec<u32> = (0..=n as u32).collect();
    let mut curr_row: Vec<u32> = vec![0; n + 1];

    for (i, a_char) in a_chars.iter().enumerate() {
        curr_row[0] = (i + 1) as u32;
        for (j, b_char) in b_chars.iter().enumerate() {
            let cost = if a_char == b_char { 0 } else { 1 };
            curr_row[j + 1] = (prev_row[j + 1] + 1)
                .min(curr_row[j] + 1)
                .min(prev_row[j] + cost);
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    prev_row[n]
}

/// Longest ASCII term, in bytes, that fuzzy expansion builds a Levenshtein
/// automaton for. The work per automaton state grows with the term length,
/// and with two edits `fst` already gives up at about 50 bytes for most terms,
/// so a longer term scans the dictionary.
const FUZZY_AUTOMATON_MAX_TERM_BYTES: usize = 64;

/// Prefixed partition terms per automaton state that fuzzy expansion may
/// build. Building a state costs about as much as an edit distance or two, so
/// with more than a few hundred such terms, a build that reaches this limit
/// and falls back costs at most about as much as the edit distances the
/// fallback then computes.
const FUZZY_AUTOMATON_TERMS_PER_STATE: usize = 4;

/// Most automaton states fuzzy expansion builds, `fst`'s default limit for
/// `Levenshtein::new`.
const FUZZY_AUTOMATON_MAX_STATES: usize = 10_000;

/// The Levenshtein automaton that expands `term` over partitions holding
/// `prefixed_terms` terms with the required prefix, or `None` to check those
/// terms one by one instead. `fst`'s automaton can miss matches for a non-ASCII
/// term (lance-index keeps its own Unicode automaton for those), and building
/// one for a long term or for few terms with the prefix can cost far more
/// than the scan it replaces.
fn fuzzy_automaton(term: &str, max_distance: u32, prefixed_terms: usize) -> Option<Levenshtein> {
    let state_limit =
        (prefixed_terms / FUZZY_AUTOMATON_TERMS_PER_STATE).min(FUZZY_AUTOMATON_MAX_STATES);
    if !term.is_ascii() || term.len() > FUZZY_AUTOMATON_MAX_TERM_BYTES || state_limit == 0 {
        return None;
    }
    Levenshtein::new_with_limit(term, max_distance, state_limit).ok()
}

// Counts dictionary terms whose edit distance `expand_fuzzy_term` computed for
// a partition, so tests can tell an automaton search from a dictionary scan.
#[cfg(test)]
thread_local! {
    static FUZZY_DISTANCES_COMPUTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_fuzzy_distance_computed() {
    FUZZY_DISTANCES_COMPUTED.with(|count| count.set(count.get() + 1));
}

// Counts posting merges for a flush run on this thread, so tests can tell
// that a flush leaves the merge to the CPU pool.
#[cfg(test)]
thread_local! {
    static POSTING_MERGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Posting merges for a flush that have run on the calling thread.
#[cfg(test)]
pub fn posting_merges_on_this_thread() -> usize {
    POSTING_MERGES.with(|count| count.get())
}

fn query_tokens_to_vec(tokens: &Tokens) -> Vec<String> {
    (0..tokens.len())
        .map(|idx| tokens.get_token(idx).to_string())
        .collect()
}

fn has_grouped_terms(tokens: &Tokens) -> bool {
    let mut seen = HashSet::new();
    (0..tokens.len()).any(|idx| !seen.insert(tokens.term_group(idx)))
}

struct QueryPositionGroup {
    position: u32,
    tokens: Vec<String>,
}

fn query_position_groups(tokens: &Tokens, is_phrase_query: bool) -> Vec<QueryPositionGroup> {
    let mut groups = Vec::with_capacity(tokens.len());
    let mut current_position = None;
    for idx in 0..tokens.len() {
        let position = if is_phrase_query {
            tokens.position(idx)
        } else {
            tokens.term_group(idx)
        };
        if current_position != Some(position) {
            current_position = Some(position);
            groups.push(QueryPositionGroup {
                position,
                tokens: Vec::new(),
            });
        }
        let group = groups
            .last_mut()
            .expect("a group should exist after pushing for position");
        let token = tokens.get_token(idx).to_string();
        if !group.tokens.contains(&token) {
            group.tokens.push(token);
        }
    }
    groups
}

fn position_groups_to_tokens(groups: &[QueryPositionGroup]) -> Vec<String> {
    groups
        .iter()
        .flat_map(|group| &group.tokens)
        .cloned()
        .collect()
}

/// Builder for constructing Boolean queries.
#[derive(Debug, Clone, Default)]
pub struct BooleanQueryBuilder {
    must: Vec<FtsQueryExpr>,
    should: Vec<FtsQueryExpr>,
    must_not: Vec<FtsQueryExpr>,
}

impl BooleanQueryBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn must(mut self, query: FtsQueryExpr) -> Self {
        self.must.push(query);
        self
    }

    pub fn should(mut self, query: FtsQueryExpr) -> Self {
        self.should.push(query);
        self
    }

    pub fn must_not(mut self, query: FtsQueryExpr) -> Self {
        self.must_not.push(query);
        self
    }

    pub fn build(self) -> FtsQueryExpr {
        FtsQueryExpr::Boolean {
            must: self.must,
            should: self.should,
            must_not: self.must_not,
        }
    }
}

// ============================================================================
// Internal types
// ============================================================================

/// Compressed sparse row (CSR) layout for per-document positions.
///
/// `offsets[i]..offsets[i+1]` is the slice of `data` belonging to the i-th
/// document in this `TermChunk`. `offsets.len() == row_positions.len() + 1`.
#[derive(Debug)]
struct Positions {
    offsets: Vec<u32>,
    data: Vec<u32>,
}

impl Positions {
    fn doc_positions(&self, doc_idx: usize) -> &[u32] {
        let start = self.offsets[doc_idx] as usize;
        let end = self.offsets[doc_idx + 1] as usize;
        &self.data[start..end]
    }

    fn resident_bytes(&self) -> usize {
        self.offsets.capacity() * std::mem::size_of::<u32>()
            + self.data.capacity() * std::mem::size_of::<u32>()
    }
}

/// Postings produced by a single batch insert for a single term.
///
/// SoA layout for cache locality and trivial handoff to
/// `PostingListBuilder`. `row_positions` is sorted ascending.
#[derive(Debug)]
struct TermChunk {
    batch_position: usize,
    row_positions: Vec<u64>,
    frequencies: Vec<u32>,
    /// Largest frequency in the chunk; `doc_weight(max_freq, 1)` bounds any
    /// doc's tf-component, used to skip the whole tail scan when it cannot beat
    /// the top-k threshold.
    max_freq: u32,
    /// Per-doc token positions. Always `Some` in the current
    /// implementation (the writer tracks positions unconditionally so
    /// in-memory phrase queries work even when `params.has_positions()`
    /// is false). Kept as `Option` for forward compatibility with a
    /// future "no-positions" mode that drops the allocation.
    positions: Option<Positions>,
}

impl TermChunk {
    fn doc_count(&self) -> usize {
        self.row_positions.len()
    }

    fn resident_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>()
            + self.row_positions.capacity() * std::mem::size_of::<u64>()
            + self.frequencies.capacity() * std::mem::size_of::<u32>();
        base + self.positions.as_ref().map_or(0, Positions::resident_bytes)
    }
}

/// Append-only list of `TermChunk`s for a single term, replaced atomically
/// via `ArcSwap`.
#[derive(Debug, Default)]
/// One term's tail postings as a persistent singly-linked list of chunks,
/// newest first. Appending shares the existing list (the new head points at the
/// old slice), so a reader holding an older `Arc<TermSlice>` keeps a consistent
/// view while the writer extends it — and append is O(1) instead of the O(n)
/// copy-per-append that made tail inserts quadratic in batches-per-generation.
/// Order is newest-first; every consumer either sorts by doc id or is
/// order-agnostic.
struct TermSlice {
    /// This node's chunk; `None` only for the empty root.
    chunk: Option<Arc<TermChunk>>,
    /// The slice before this chunk was appended (older chunks).
    prev: Option<Arc<Self>>,
}

impl TermSlice {
    fn empty() -> Arc<Self> {
        Arc::new(Self {
            chunk: None,
            prev: None,
        })
    }

    /// O(1) append: a fresh head holding `chunk` and linking to `prev`. `prev`
    /// is left unchanged so any reader holding it sees a consistent state.
    fn push(prev: Arc<Self>, chunk: Arc<TermChunk>) -> Arc<Self> {
        Arc::new(Self {
            chunk: Some(chunk),
            prev: Some(prev),
        })
    }

    /// Iterate the term's chunks, newest first.
    fn chunks(&self) -> TermChunkIter<'_> {
        TermChunkIter { cur: Some(self) }
    }

    fn resident_bytes(&self) -> usize {
        // Each node: the struct itself plus its chunk's payload.
        self.chunks()
            .map(|c| std::mem::size_of::<Self>() + c.resident_bytes())
            .sum::<usize>()
            + std::mem::size_of::<Self>() // empty root node
    }
}

/// Newest-first iterator over a [`TermSlice`] cons-list.
struct TermChunkIter<'a> {
    cur: Option<&'a TermSlice>,
}

impl<'a> Iterator for TermChunkIter<'a> {
    type Item = &'a Arc<TermChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        // Walk links; the empty root has no chunk and ends iteration.
        while let Some(node) = self.cur {
            self.cur = node.prev.as_deref();
            if let Some(chunk) = &node.chunk {
                return Some(chunk);
            }
        }
        None
    }
}

/// Per-batch document metadata.
#[derive(Debug)]
struct BatchMeta {
    batch_position: usize,
    /// Dense tail-local document position of `documents[0]`.
    document_position_start: u64,
    documents: Vec<DocumentMetadata>,
}

impl BatchMeta {
    fn document(&self, document_position: u64) -> Option<&DocumentMetadata> {
        if document_position < self.document_position_start {
            return None;
        }
        let idx = (document_position - self.document_position_start) as usize;
        self.documents.get(idx)
    }

    fn dl(&self, document_position: u64) -> Option<u32> {
        self.document(document_position).map(|doc| doc.num_tokens)
    }

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.documents.capacity() * std::mem::size_of::<DocumentMetadata>()
    }
}

/// Per-entry overhead charged for a `SkipMap` node (tower + links) when sizing
/// the tail's term map. An estimate — the node layout is crossbeam-internal.
const SKIPMAP_ENTRY_OVERHEAD: usize = 32;

/// Size of a frozen batch block. Small enough that copying the partial tail
/// block on append stays cheap; large enough that freezing (which clones the
/// block-pointer vec) is rare.
const BATCH_BLOCK: usize = 64;

/// Append-only, structurally-shared log of visible batch metadata. Frozen full
/// blocks are immutable and shared across snapshots; only the current partial
/// block is copied on append, so publishing a batch is amortized O(1) (instead
/// of copying every batch pointer per publish — O(batches²) per generation)
/// while keeping O(1) index for `batch_for`.
#[derive(Debug, Clone)]
struct BatchLog {
    /// Immutable full blocks (each `BATCH_BLOCK` long), shared across snapshots.
    frozen: Arc<Vec<Arc<[Arc<BatchMeta>]>>>,
    /// The current partial block (`< BATCH_BLOCK` entries).
    tail: Arc<[Arc<BatchMeta>]>,
    len: usize,
}

impl BatchLog {
    fn empty() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            tail: Arc::from(Vec::<Arc<BatchMeta>>::new().into_boxed_slice()),
            len: 0,
        }
    }

    /// A new log with `meta` appended; shares every frozen block with `self`,
    /// copying only the partial tail block.
    fn pushed(&self, meta: Arc<BatchMeta>) -> Self {
        let mut tail: Vec<Arc<BatchMeta>> = self.tail.to_vec();
        tail.push(meta);
        if tail.len() == BATCH_BLOCK {
            let mut frozen = (*self.frozen).clone();
            frozen.push(Arc::from(tail.into_boxed_slice()));
            Self {
                frozen: Arc::new(frozen),
                tail: Arc::from(Vec::<Arc<BatchMeta>>::new().into_boxed_slice()),
                len: self.len + 1,
            }
        } else {
            Self {
                frozen: Arc::clone(&self.frozen),
                tail: Arc::from(tail.into_boxed_slice()),
                len: self.len + 1,
            }
        }
    }

    fn get(&self, i: usize) -> Option<&Arc<BatchMeta>> {
        let block = i / BATCH_BLOCK;
        let off = i % BATCH_BLOCK;
        match self.frozen.get(block) {
            Some(b) => b.get(off),
            None if block == self.frozen.len() => self.tail.get(off),
            None => None,
        }
    }

    fn iter(&self) -> impl Iterator<Item = &Arc<BatchMeta>> {
        self.frozen
            .iter()
            .flat_map(|b| b.iter())
            .chain(self.tail.iter())
    }
}

/// Atomic snapshot of the visible state. Replaced via `ArcSwap` after each
/// batch is fully linked.
#[derive(Debug)]
struct Snapshot {
    /// Number of batches visible to readers. `0` means empty index.
    visible_count: usize,
    /// Visible-batch metadata in publish order. `batches.len() ==
    /// visible_count` for any snapshot the writer has stored (each publish
    /// appends one entry and bumps `visible_count`).
    batches: BatchLog,
    /// `Σ batches[i].documents.len()` for `i < visible_count`.
    cumulative_doc_count: u64,
    /// `Σ batches[i].documents[*].num_tokens` for `i < visible_count`.
    cumulative_total_tokens: u64,
}

impl Snapshot {
    fn empty() -> Arc<Self> {
        Arc::new(Self {
            visible_count: 0,
            batches: BatchLog::empty(),
            cumulative_doc_count: 0,
            cumulative_total_tokens: 0,
        })
    }

    fn batch_for(&self, batch_position: usize) -> Option<&Arc<BatchMeta>> {
        // Fast path: batch_position equals the index (true when callers use the
        // no-arg `insert()` and let the index assign sequential positions). With
        // explicit, possibly sparse positions, fall back to a linear search.
        self.batches
            .get(batch_position)
            .filter(|m| m.batch_position == batch_position)
            .or_else(|| {
                self.batches
                    .iter()
                    .find(|m| m.batch_position == batch_position)
            })
    }
}

/// Bounded pool of reader tokenizers with a writer-dedicated slot.
///
/// `LanceTokenizer::token_stream_for_*` takes `&mut self`, so each concurrent
/// caller needs its own tokenizer instance. Builds are cheap for English but
/// can load dictionaries for CJK tokenizers, so we amortize via the pool.
struct TokenizerPool {
    template: Box<dyn LanceTokenizer>,
    free: Mutex<Vec<Box<dyn LanceTokenizer>>>,
    cap: usize,
}

impl std::fmt::Debug for TokenizerPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenizerPool")
            .field("cap", &self.cap)
            .finish()
    }
}

impl TokenizerPool {
    fn new(params: &InvertedIndexParams, cap: usize) -> Result<Self> {
        Ok(Self::from_template(params.build()?, cap))
    }

    fn from_template(template: Box<dyn LanceTokenizer>, cap: usize) -> Self {
        Self {
            template,
            free: Mutex::new(Vec::new()),
            cap: cap.max(1),
        }
    }

    /// Acquire a tokenizer. Pops from the free list, otherwise clones the
    /// template.
    fn acquire(&self) -> Box<dyn LanceTokenizer> {
        if let Some(t) = self.free.lock().ok().and_then(|mut g| g.pop()) {
            return t;
        }
        self.template.box_clone()
    }

    /// Return a tokenizer to the pool, dropping it if the pool is at cap.
    fn release(&self, tokenizer: Box<dyn LanceTokenizer>) {
        if let Ok(mut g) = self.free.lock()
            && g.len() < self.cap
        {
            g.push(tokenizer);
        }
    }
}

/// RAII guard that returns the tokenizer to the pool on drop.
struct PooledTokenizer<'a> {
    pool: &'a TokenizerPool,
    inner: Option<Box<dyn LanceTokenizer>>,
}

impl<'a> PooledTokenizer<'a> {
    fn new(pool: &'a TokenizerPool) -> Self {
        Self {
            pool,
            inner: Some(pool.acquire()),
        }
    }

    fn get_mut(&mut self) -> &mut Box<dyn LanceTokenizer> {
        self.inner.as_mut().expect("tokenizer in scope")
    }
}

impl<'a> Drop for PooledTokenizer<'a> {
    fn drop(&mut self) {
        if let Some(t) = self.inner.take() {
            self.pool.release(t);
        }
    }
}

// ============================================================================
// FtsMemIndex
// ============================================================================

/// Heap bytes of the writer's term cache at `capacity`: its hash table only,
/// since its keys and values are clones of `Arc`s the `SkipMap` already owns.
///
/// Mirrors the table `std::collections::HashMap` allocates: a power-of-two
/// bucket count kept at most 7/8 full (fully usable below 8 buckets), one
/// entry and one control byte per bucket, plus a trailing control group.
fn term_cache_bytes(capacity: usize) -> usize {
    const CONTROL_GROUP_BYTES: usize = 16;
    if capacity == 0 {
        return 0;
    }
    let buckets = if capacity < 8 {
        capacity + 1
    } else {
        capacity / 7 * 8
    };
    buckets * (std::mem::size_of::<(Arc<str>, Arc<ArcSwap<TermSlice>>)>() + 1) + CONTROL_GROUP_BYTES
}

/// In-memory full-text search index. See module docs for the concurrency
/// model and visibility contract.
/// The bounded mutable accumulator: recent inserts since the last freeze, in
/// the per-batch-chunk layout. Searched in place; frozen into a [`Partition`]
/// once it crosses the freeze threshold.
struct TailIndex {
    /// Per-term posting slices. `Arc<str>` interns the term so a single
    /// allocation backs every chunk that mentions it.
    terms: SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    /// Atomically-swapped visibility snapshot.
    snapshot: ArcSwap<Snapshot>,
    /// Strictly-monotonic, dense, 0-based batch position counter. Dense
    /// positions are required by the `batch_position < visible_count`
    /// visibility filter; the tail therefore assigns its own.
    next_batch_position: AtomicUsize,
    /// Writer-only fast path: term -> its posting slot. Only a term's *first*
    /// appearance in this tail generation pays the sorted `SkipMap` lookup;
    /// later batches reuse the cached handle, so the per-batch cost is a flat
    /// hash probe instead of a skiplist search. Reset implicitly when the tail
    /// is replaced on freeze. Uncontended — the single writer holds it briefly.
    writer_term_cache: Mutex<FxHashMap<Arc<str>, Arc<ArcSwap<TermSlice>>>>,
    /// Running total mirroring [`Self::resident_bytes`], maintained by
    /// `append_batch`. Exists so the write path can budget memtable memory
    /// without the O(terms) walk. `test_tail_bytes_tracks_memory_size` pins the
    /// two together.
    bytes: AtomicUsize,
}

impl TailIndex {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            terms: SkipMap::new(),
            snapshot: ArcSwap::from(Snapshot::empty()),
            next_batch_position: AtomicUsize::new(0),
            writer_term_cache: Mutex::new(FxHashMap::default()),
            bytes: AtomicUsize::new(std::mem::size_of::<Self>()),
        })
    }

    /// [`Self::resident_bytes`] without the walk. See [`Self::bytes`].
    fn resident_bytes_cached(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    fn snapshot(&self) -> Arc<Snapshot> {
        self.snapshot.load_full()
    }

    fn doc_count(&self) -> u64 {
        self.snapshot.load().cumulative_doc_count
    }

    fn visible_count(&self) -> usize {
        self.snapshot.load().visible_count
    }

    /// Next dense batch position for an incoming batch.
    fn next_position(&self) -> usize {
        self.next_batch_position.fetch_add(1, Ordering::Relaxed)
    }

    /// Install one batch's term chunks then publish a new visibility snapshot.
    #[allow(clippy::too_many_arguments)] // one batch's fields, threaded together
    fn append_batch(
        &self,
        batch_position: usize,
        document_position_start: u64,
        documents: Vec<DocumentMetadata>,
        total_tokens: u64,
        term_builders: FxHashMap<Arc<str>, BatchTermBuilder>,
        with_position: bool,
    ) {
        let mut cache = self
            .writer_term_cache
            .lock()
            .expect("writer term cache poisoned — single-writer invariant violated");
        // Mirrors `memory_size`'s per-term arithmetic; keep the two in step.
        let cache_before = term_cache_bytes(cache.capacity());
        let mut added = 0;
        for (term, builder) in term_builders {
            let chunk = builder.build(batch_position, with_position);
            added += std::mem::size_of::<TermSlice>() + chunk.resident_bytes();
            if !cache.contains_key(&term) {
                // First sight this generation: the SkipMap entry plus the
                // slice's empty root node.
                added += std::mem::size_of::<Arc<str>>()
                    + term.len()
                    + SKIPMAP_ENTRY_OVERHEAD
                    + std::mem::size_of::<TermSlice>();
            }
            // First sight of the term this generation populates the SkipMap
            // (so readers can find it) and caches the slot; later batches hit
            // only the cache.
            let slot = cache.entry(term).or_insert_with_key(|term| {
                self.terms
                    .get_or_insert_with(term.clone(), TermSlice::empty_arc_swap)
                    .value()
                    .clone()
            });
            let cur = slot.load_full();
            slot.store(TermSlice::push(cur, chunk));
        }
        // The cache only grows within a tail generation, so this never goes
        // negative; a freeze drops it along with the tail.
        added += term_cache_bytes(cache.capacity()) - cache_before;
        drop(cache);
        let document_count = documents.len() as u64;
        let new_meta = Arc::new(BatchMeta {
            batch_position,
            document_position_start,
            documents,
        });
        added += new_meta.resident_bytes();
        self.bytes.fetch_add(added, Ordering::Relaxed);
        let cur = self.snapshot.load();
        debug_assert_eq!(document_position_start, cur.cumulative_doc_count);
        self.snapshot.store(Arc::new(Snapshot {
            visible_count: cur.visible_count + 1,
            batches: cur.batches.pushed(new_meta),
            cumulative_doc_count: cur.cumulative_doc_count + document_count,
            cumulative_total_tokens: cur.cumulative_total_tokens + total_tokens,
        }));
    }

    fn resident_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        total += term_cache_bytes(
            self.writer_term_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .capacity(),
        );
        for entry in self.terms.iter() {
            let term: &Arc<str> = entry.key();
            total += std::mem::size_of::<Arc<str>>() + term.len() + SKIPMAP_ENTRY_OVERHEAD;
            total += entry.value().load().resident_bytes();
        }
        total += self
            .snapshot
            .load()
            .batches
            .iter()
            .map(|b| b.resident_bytes())
            .sum::<usize>();
        total
    }
}

/// Atomically-published index state: the immutable partitions, the frozen
/// tails whose partitions are still being built, and the live mutable tail.
/// They live behind one `ArcSwap` so a freeze (which queues the tail and
/// resets it) and a publish (which replaces a frozen tail with its partition)
/// are each observed atomically.
struct IndexState {
    partitions: Arc<[Arc<Partition>]>,
    /// Oldest first. The writer no longer appends to these, so they count as
    /// frozen data: every search and every corpus statistic includes them,
    /// whether or not it includes the live tail.
    frozen: Arc<[Arc<TailIndex>]>,
    tail: Arc<TailIndex>,
}

/// Pin the immutable partitions, the frozen tails and the visible prefix of the
/// mutable tail for vocabulary selection, document frequencies and posting
/// traversal.
struct IndexSnapshot<'a> {
    state: &'a IndexState,
    tail: Arc<Snapshot>,
}

impl IndexSnapshot<'_> {
    fn contains_term(&self, term: &str, include_tail: bool) -> bool {
        self.tails(include_tail).any(|(tail, snap)| {
            tail.terms
                .get(term)
                .is_some_and(|entry| has_visible_chunk(&entry.value().load(), snap.visible_count))
        }) || self
            .state
            .partitions
            .iter()
            .any(|partition| partition.contains_token(term))
    }

    /// The non-empty tails a search scans, each with the snapshot to read it
    /// through: every frozen tail, then the live tail when `include_tail`.
    fn tails(&self, include_tail: bool) -> impl Iterator<Item = (&TailIndex, Arc<Snapshot>)> {
        let frozen = self
            .state
            .frozen
            .iter()
            .map(|tail| (tail.as_ref(), tail.snapshot()));
        let live = include_tail.then(|| (self.state.tail.as_ref(), self.tail.clone()));
        frozen
            .chain(live)
            .filter(|(_, snap)| snap.visible_count > 0)
    }
}

impl IndexState {
    fn snapshot(&self) -> IndexSnapshot<'_> {
        IndexSnapshot {
            state: self,
            tail: self.tail.snapshot(),
        }
    }

    fn empty() -> Arc<Self> {
        Arc::new(Self {
            partitions: Arc::from(Vec::<Arc<Partition>>::new().into_boxed_slice()),
            frozen: Arc::from(Vec::<Arc<TailIndex>>::new().into_boxed_slice()),
            tail: TailIndex::new(),
        })
    }

    /// Every tail holding documents: the frozen ones, then the live one.
    fn all_tails(&self) -> impl Iterator<Item = &Arc<TailIndex>> {
        self.frozen.iter().chain(std::iter::once(&self.tail))
    }
}

/// In-memory full-text search index. See module docs for the concurrency
/// model and visibility contract.
pub struct FtsMemIndex {
    field_id: i32,
    column: String,
    params: InvertedIndexParams,
    resolved_field: OnceLock<ResolvedFtsField>,

    tokenizer_pool: Arc<TokenizerPool>,
    /// Writer-only tokenizer slot. Held under a Mutex purely so `insert`
    /// can take `&self`. Single-writer assumption means this is uncontested.
    writer_tokenizer: Mutex<Box<dyn LanceTokenizer>>,

    /// `{partitions, frozen, tail}` published atomically. The tail mutates in
    /// place between freezes; the whole state is swapped on a freeze and when
    /// the background worker publishes a frozen tail's partition.
    state: Arc<ArcSwap<IndexState>>,

    /// The tail freezes into a partition once it reaches this many docs.
    freeze_threshold_rows: usize,

    /// Query-local materializations disable freezes and tiered merges. Their
    /// lifetime is bounded by one query, so background maintenance would only
    /// outlive cancellation without providing reuse.
    background_maintenance: bool,

    /// Background tiered-merge slot. `None` = idle; `Some` with `result: None`
    /// = a merge is running on a worker thread; `Some` with `result: Some` =
    /// the merged partition is ready to install with the next published
    /// partition. The merge worker is read-only and just fills `result`.
    merge: Arc<Mutex<Option<PendingMerge>>>,

    /// Background build of frozen tails into partitions. Every `state` store
    /// happens under its lock.
    freezer: Arc<Freezer>,
}

/// Query-owned term-only postings for one residual scan.
///
/// This deliberately exposes only the immutable feature-materialization API
/// needed by hybrid execution. Unlike [`FtsMemIndex`], it never freezes or
/// starts a detached tiered merge; dropping the query drops all residual
/// postings.
#[derive(Debug)]
pub struct QueryLocalFtsIndex {
    inner: FtsMemIndex,
}

#[derive(Debug, Default)]
pub struct QueryLocalFtsStats {
    doc_count: usize,
    total_tokens: u64,
    token_docs: FxHashMap<String, usize>,
}

impl QueryLocalFtsStats {
    pub(crate) fn checked_add_assign(&mut self, other: Self) -> Result<()> {
        self.doc_count = self
            .doc_count
            .checked_add(other.doc_count)
            .ok_or_else(|| Error::internal("query-local FTS document count overflow"))?;
        self.total_tokens = self
            .total_tokens
            .checked_add(other.total_tokens)
            .ok_or_else(|| Error::internal("query-local FTS total token count overflow"))?;
        for (token, df) in other.token_docs {
            let current = self.token_docs.entry(token).or_default();
            *current = current
                .checked_add(df)
                .ok_or_else(|| Error::internal("query-local FTS term document count overflow"))?;
        }
        Ok(())
    }

    pub(crate) fn add_to_scorer(&self, scorer: &mut MemBM25Scorer) -> Result<()> {
        scorer.num_docs = scorer
            .num_docs
            .checked_add(self.doc_count)
            .ok_or_else(|| Error::internal("residual BM25 document count overflow"))?;
        scorer.total_tokens = scorer
            .total_tokens
            .checked_add(self.total_tokens)
            .ok_or_else(|| Error::internal("residual BM25 total token count overflow"))?;
        for (token, df) in &self.token_docs {
            let current = scorer.token_docs.entry(token.clone()).or_default();
            *current = current
                .checked_add(*df)
                .ok_or_else(|| Error::internal("residual BM25 term document count overflow"))?;
        }
        Ok(())
    }
}

impl QueryLocalFtsIndex {
    #[cfg(test)]
    pub(crate) fn try_with_params(
        field_id: i32,
        column_name: String,
        params: InvertedIndexParams,
    ) -> Result<Self> {
        Ok(Self {
            inner: FtsMemIndex::try_with_params_and_maintenance(
                field_id,
                column_name,
                params,
                false,
            )?,
        })
    }

    pub(crate) fn try_with_loaded_tokenizer(
        field_id: i32,
        column_name: String,
        params: InvertedIndexParams,
        tokenizer: Box<dyn LanceTokenizer>,
    ) -> Result<Self> {
        params.validate_format_version()?;
        let pool = TokenizerPool::from_template(tokenizer, FtsMemIndex::DEFAULT_TOKENIZER_POOL_CAP);
        Ok(Self {
            inner: FtsMemIndex::with_tokenizer_pool_and_maintenance(
                field_id,
                column_name,
                params,
                pool,
                false,
            ),
        })
    }

    /// Create an empty query-local shard without rebuilding tokenizer assets.
    ///
    /// The tokenizer pool and its loaded template are shared with the seed;
    /// each shard only clones a writer tokenizer from that in-memory template.
    pub(crate) fn empty_sibling(&self) -> Self {
        let resolved_field = OnceLock::new();
        if let Some(resolved) = self.inner.resolved_field.get() {
            resolved_field
                .set(resolved.clone())
                .expect("new query-local shard traversal is empty");
        }

        Self {
            inner: FtsMemIndex {
                field_id: self.inner.field_id,
                column: self.inner.column.clone(),
                params: self.inner.params.clone(),
                resolved_field,
                tokenizer_pool: self.inner.tokenizer_pool.clone(),
                writer_tokenizer: Mutex::new(self.inner.tokenizer_pool.acquire()),
                state: Arc::new(ArcSwap::from(IndexState::empty())),
                freeze_threshold_rows: self.inner.freeze_threshold_rows,
                background_maintenance: false,
                merge: Arc::new(Mutex::new(None)),
                freezer: Arc::default(),
            },
        }
    }

    pub(crate) fn exact_query_terms(&self, query: &FtsQuery) -> Result<Vec<String>> {
        self.inner.exact_query_terms(query)
    }

    pub(crate) fn insert_with_row_ids_for_terms(
        &self,
        batch: &RecordBatch,
        row_ids: &UInt64Array,
        terms: &FxHashSet<String>,
    ) -> Result<QueryLocalFtsStats> {
        self.inner
            .insert_with_row_ids_for_terms(batch, row_ids, terms)
    }

    #[cfg(test)]
    fn doc_count(&self) -> usize {
        self.inner.doc_count()
    }

    pub(crate) fn exact_leaf_results(
        &self,
        query: &FtsQuery,
        scorer: &MemBM25Scorer,
    ) -> Result<Vec<Vec<(u64, f32)>>> {
        self.inner.exact_leaf_results(query, scorer)
    }
}

/// A tiered merge dispatched to a background worker.
struct PendingMerge {
    /// `Arc::as_ptr` of each source partition, for identity-matching the
    /// merged-away partitions when the writer installs the result.
    sources: Vec<usize>,
    /// Filled by the worker when the merge completes.
    result: Option<Arc<Partition>>,
}

fn publish_pending_merge(slot: &Mutex<Option<PendingMerge>>, merged: Result<Partition>) {
    let Ok(mut guard) = slot.lock() else {
        return;
    };
    match merged {
        Ok(merged) => {
            if let Some(pending) = guard.as_mut() {
                pending.result = Some(Arc::new(merged));
            }
        }
        Err(error) => {
            tracing::error!(?error, "background FTS tiered merge failed");
            *guard = None;
        }
    }
}

/// Builds frozen tails into partitions on one background worker thread, so the
/// writer only moves a full tail into `IndexState::frozen` and goes on.
///
/// Every `state` store happens under `worker_running`'s lock and from the state
/// current under it: the writer's freeze changes only `frozen` and `tail`, the
/// worker's publish only `partitions` and `frozen`, and neither loses the
/// other's update.
#[derive(Default)]
struct Freezer {
    /// Whether a worker thread is building the queued frozen tails. The worker
    /// clears it, under the lock, only once the queue is empty or a build
    /// failed.
    worker_running: Mutex<bool>,
    /// Signalled after every publish and when the worker stops.
    progress: Condvar,
    #[cfg(test)]
    hooks: FreezeTestHooks,
}

#[cfg(test)]
#[derive(Default)]
struct FreezeTestHooks {
    /// While set, each background build first waits for a message, so a test
    /// can hold the worker. Dropping the sender releases every build.
    hold: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    /// Makes every partition build, background or synchronous, fail.
    fail: AtomicBool,
}

impl Freezer {
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, bool>> {
        self.worker_running
            .lock()
            .map_err(|_| Error::internal("FTS freeze mutex poisoned"))
    }

    fn wait<'a>(
        &self,
        guard: std::sync::MutexGuard<'a, bool>,
    ) -> Result<std::sync::MutexGuard<'a, bool>> {
        self.progress
            .wait(guard)
            .map_err(|_| Error::internal("FTS freeze mutex poisoned"))
    }

    /// Build `tail` into a partition. The background worker builds serially:
    /// fanning out on the global rayon pool would queue the put path's
    /// tokenizer tasks behind the build.
    fn build(&self, tail: &TailIndex, parallel: bool) -> Result<Option<Partition>> {
        #[cfg(test)]
        if self.hooks.fail.load(Ordering::Relaxed) {
            return Err(Error::internal("injected FTS partition build failure"));
        }
        Partition::from_tail(tail, parallel)
    }

    /// Body of the background worker: build the oldest frozen tail and publish
    /// its partition in its place, until the queue is empty.
    fn run(
        self: Arc<Self>,
        state: Arc<ArcSwap<IndexState>>,
        merge: Arc<Mutex<Option<PendingMerge>>>,
    ) {
        loop {
            // Only this worker removes frozen tails, so the oldest one stays put
            // while it builds.
            let Some(tail) = state.load().frozen.first().cloned() else {
                return self.stop();
            };
            #[cfg(test)]
            if let Ok(hold) = self.hooks.hold.lock()
                && let Some(hold) = hold.as_ref()
            {
                let _ = hold.recv();
            }
            let started = Instant::now();
            let built =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.build(&tail, false)))
                    .unwrap_or_else(|_| Err(Error::internal("FTS partition build panicked")));
            let built = match built {
                Ok(built) => built,
                Err(error) => {
                    // The tail stays frozen: still searched, still flushed. The
                    // writer retries on its next freeze, or freezes
                    // synchronously once the queue is full.
                    tracing::error!(?error, "background FTS partition build failed");
                    return self.stop();
                }
            };
            let build_ms = started.elapsed().as_secs_f64() * 1e3;
            let Ok(mut running) = self.lock() else {
                return;
            };
            let cur = state.load_full();
            if !cur
                .frozen
                .first()
                .is_some_and(|oldest| Arc::ptr_eq(oldest, &tail))
            {
                tracing::error!("FTS frozen tail changed during its background build");
                *running = false;
                self.progress.notify_all();
                return;
            }
            let published = FtsMemIndex::publish_partitions(
                &state,
                &merge,
                &cur,
                built.into_iter().map(Arc::new).collect(),
                Arc::from(&cur.frozen[1..]),
                cur.tail.clone(),
            );
            let remaining = cur.frozen.len() - 1;
            drop(cur);
            if let Err(error) = published {
                tracing::error!(?error, "failed to publish a background FTS partition");
                *running = false;
                self.progress.notify_all();
                return;
            }
            tracing::debug!(
                rows = tail.doc_count(),
                build_ms,
                remaining,
                "published an FTS partition built from a frozen tail"
            );
            self.progress.notify_all();
            if remaining == 0 {
                *running = false;
                return;
            }
            drop(running);
            // `tail` is dropped here, after the publish: whoever drops the
            // last reference frees the whole tail, and that must not be the
            // writer.
        }
    }

    fn stop(&self) {
        if let Ok(mut running) = self.lock() {
            *running = false;
        }
        self.progress.notify_all();
    }
}

impl std::fmt::Debug for FtsMemIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.state.load();
        f.debug_struct("FtsMemIndex")
            .field("field_id", &self.field_id)
            .field("column", &self.column_name())
            .field("doc_count", &self.doc_count())
            .field("partitions", &st.partitions.len())
            .field("frozen_tails", &st.frozen.len())
            .field("params", &self.params)
            .finish()
    }
}

impl FtsMemIndex {
    async fn write_fts_metadata(
        &self,
        index_store: &lance_index::scalar::lance_format::LanceIndexStore,
        partition_id: u64,
    ) -> Result<()> {
        use arrow_array::{RecordBatch, StringArray};
        use arrow_schema::{DataType, Field, Schema};
        use std::sync::Arc;

        use lance_index::scalar::inverted::{
            FTS_FORMAT_VERSION_KEY, POSITIONS_CODEC_KEY, POSITIONS_LAYOUT_KEY,
            POSITIONS_LAYOUT_SHARED_STREAM_V2, POSTING_BLOCK_SIZE_KEY, POSTING_TAIL_CODEC_KEY,
            TOKEN_SET_FORMAT_KEY, TokenSetFormat,
        };

        // The reader takes params and partitions from the schema metadata.
        let params_json = serde_json::to_string(&self.params)?;
        let partitions_json = serde_json::to_string(&[partition_id])?;
        let token_set_format = TokenSetFormat::default().to_string();
        let format_version = self.params.resolved_format_version();
        let mut metadata = [
            ("params".to_string(), params_json),
            ("partitions".to_string(), partitions_json),
            (TOKEN_SET_FORMAT_KEY.to_string(), token_set_format),
            (
                POSTING_TAIL_CODEC_KEY.to_string(),
                format_version.posting_tail_codec().as_str().to_string(),
            ),
            (
                FTS_FORMAT_VERSION_KEY.to_string(),
                format_version.index_version().to_string(),
            ),
            (
                POSTING_BLOCK_SIZE_KEY.to_string(),
                self.params.posting_block_size().to_string(),
            ),
        ]
        .into_iter()
        .collect::<std::collections::HashMap<_, _>>();
        if self.params.has_positions()
            && let Some(codec) = format_version
                .position_codec()
                .filter(|_| format_version.uses_shared_position_stream())
        {
            metadata.insert(
                POSITIONS_LAYOUT_KEY.to_string(),
                POSITIONS_LAYOUT_SHARED_STREAM_V2.to_string(),
            );
            metadata.insert(POSITIONS_CODEC_KEY.to_string(), codec.as_str().to_string());
        }

        let schema = Arc::new(
            Schema::new(vec![Field::new("_placeholder", DataType::Utf8, true)])
                .with_metadata(metadata),
        );

        // A placeholder row; only the schema metadata is read.
        let placeholder_array = Arc::new(StringArray::from(vec![None::<&str>]));
        let batch = RecordBatch::try_new(schema.clone(), vec![placeholder_array])?;

        let mut writer = index_store.new_index_file("metadata.lance", schema).await?;
        writer.write_record_batch(batch).await?;
        writer.finish().await?;

        Ok(())
    }

    /// Default reader-tokenizer pool capacity. Small but enough to absorb
    /// short bursts of concurrent search calls without thrashing.
    const DEFAULT_TOKENIZER_POOL_CAP: usize = 8;

    /// Default tail freeze threshold (docs). Analogous to Lucene's
    /// `ramBufferSizeMB`: large enough that the per-query tail scan stays
    /// cheap, small enough to bound it independent of corpus size.
    const DEFAULT_FREEZE_THRESHOLD_ROWS: usize = 50_000;

    /// Smallest run of document text (bytes) handed to one tokenizer task.
    /// Below this the rayon handoff costs more than the tokenizing it spreads.
    const MIN_PARALLEL_RUN_BYTES: usize = 128 * 1024;

    /// Most input (Arrow bytes) tokenized ahead of publication in one window,
    /// bounding the transient term maps of a large multi-batch insert.
    const MAX_TOKENIZE_WINDOW_BYTES: usize = 64 * 1024 * 1024;

    /// Hard cap on live partitions: when a freeze would exceed it, all
    /// partitions are merged into one synchronously. This is only a safety net;
    /// the background tiered merge normally keeps the count far below it.
    const MAX_PARTITIONS: usize = 32;

    /// Background tiered-merge factor: once a size tier (partitions bucketed by
    /// `floor(log2(doc_count))`) accumulates this many partitions, they are
    /// merged into one larger partition off the writer thread. Mirrors Lucene's
    /// tiered merge — it bounds the live partition count to ~`O(log n)` (so
    /// per-query overhead and posting fragmentation stay low) while amortizing
    /// total merge work, and runs in the background so write throughput is
    /// unaffected.
    const MERGE_FACTOR: usize = 8;

    /// Most frozen tails waiting for their background partition build: one
    /// building and the next one queued. A freeze that finds the queue full
    /// waits for the build, which bounds the rows held in unbuilt tails.
    const MAX_FROZEN_TAILS: usize = 2;

    /// Create a new FTS index for the given field with default parameters.
    pub fn new(field_id: i32, column_name: String) -> Self {
        Self::with_params(field_id, column_name, InvertedIndexParams::default())
    }

    /// Create a new FTS index with custom tokenizer parameters.
    pub fn with_params(field_id: i32, column_name: String, params: InvertedIndexParams) -> Self {
        Self::try_with_params(field_id, column_name, params)
            .expect("invalid MemWAL FTS index parameters")
    }

    /// Try to create a new FTS index with custom tokenizer parameters.
    pub fn try_with_params(
        field_id: i32,
        column_name: String,
        params: InvertedIndexParams,
    ) -> Result<Self> {
        Self::try_with_params_and_maintenance(field_id, column_name, params, true)
    }

    fn try_with_params_and_maintenance(
        field_id: i32,
        column_name: String,
        params: InvertedIndexParams,
        background_maintenance: bool,
    ) -> Result<Self> {
        params.validate_format_version()?;
        let pool = TokenizerPool::new(&params, Self::DEFAULT_TOKENIZER_POOL_CAP)?;
        Ok(Self::with_tokenizer_pool_and_maintenance(
            field_id,
            column_name,
            params,
            pool,
            background_maintenance,
        ))
    }

    fn with_tokenizer_pool_and_maintenance(
        field_id: i32,
        column_name: String,
        params: InvertedIndexParams,
        pool: TokenizerPool,
        background_maintenance: bool,
    ) -> Self {
        let writer_tokenizer = pool.template.box_clone();
        Self {
            field_id,
            column: column_name,
            params,
            resolved_field: OnceLock::new(),
            tokenizer_pool: Arc::new(pool),
            writer_tokenizer: Mutex::new(writer_tokenizer),
            state: Arc::new(ArcSwap::from(IndexState::empty())),
            freeze_threshold_rows: Self::DEFAULT_FREEZE_THRESHOLD_ROWS,
            background_maintenance,
            merge: Arc::new(Mutex::new(None)),
            freezer: Arc::default(),
        }
    }

    pub(crate) fn try_with_resolved_field(
        field_id: i32,
        column_name: String,
        params: InvertedIndexParams,
        resolved_field: ResolvedFtsField,
    ) -> Result<Self> {
        let index = Self::try_with_params(field_id, column_name, params)?;
        index.resolved_field.set(resolved_field).map_err(|_| {
            Error::internal("MemWAL FTS traversal was initialized twice".to_string())
        })?;
        Ok(index)
    }

    /// Override the tail freeze threshold (docs) — the analogue of Lucene's
    /// `ramBufferSizeMB`. Larger keeps more rows in the un-indexed mutable tail
    /// (cheaper writes, costlier read-your-writes scans); smaller freezes into
    /// block-max-searchable partitions sooner.
    pub fn with_freeze_threshold_rows(mut self, rows: usize) -> Self {
        self.freeze_threshold_rows = rows.max(1);
        self
    }

    pub fn field_id(&self) -> i32 {
        self.field_id
    }

    pub fn column_name(&self) -> &str {
        &self.column
    }

    pub fn params(&self) -> &InvertedIndexParams {
        &self.params
    }

    pub fn document_granularity(&self) -> lance_index::scalar::inverted::DocumentGranularity {
        self.params.get_document_granularity()
    }

    /// Number of visible documents across all partitions and tails.
    pub fn doc_count(&self) -> usize {
        let st = self.state.load();
        st.partitions.iter().map(|p| p.doc_count()).sum::<usize>()
            + st.all_tails()
                .map(|t| t.doc_count() as usize)
                .sum::<usize>()
    }

    /// Whether there are any visible documents.
    pub fn is_empty(&self) -> bool {
        let st = self.state.load();
        st.partitions.is_empty() && st.all_tails().all(|t| t.doc_count() == 0)
    }

    /// Total number of visible (term, doc) postings.
    pub fn entry_count(&self) -> usize {
        let st = self.state.load_full();
        let part: usize = st.partitions.iter().map(|p| p.entry_count()).sum();
        let tails: usize = st
            .all_tails()
            .map(|tail| {
                let visible = tail.visible_count();
                tail.terms
                    .iter()
                    .map(|e| {
                        e.value()
                            .load()
                            .chunks()
                            .filter(|c| c.batch_position < visible)
                            .map(|c| c.doc_count())
                            .sum::<usize>()
                    })
                    .sum::<usize>()
            })
            .sum();
        part + tails
    }

    /// Estimated bytes of heap memory held by this index.
    ///
    /// Walks every tail term. Prefer `resident_bytes` on the write path.
    pub fn resident_bytes_exact(&self) -> usize {
        let st = self.state.load_full();
        let mut total = std::mem::size_of::<Self>();
        total += st
            .partitions
            .iter()
            .map(|p| p.resident_bytes())
            .sum::<usize>();
        total += st.all_tails().map(|t| t.resident_bytes()).sum::<usize>();
        total
    }

    /// [`Self::resident_bytes_exact`] without the per-term walk: partitions are capped
    /// at `MAX_PARTITIONS` and size themselves in O(1), and the tail keeps a
    /// running total. Cheap enough for the write path.
    pub(crate) fn resident_bytes(&self) -> usize {
        let st = self.state.load();
        std::mem::size_of::<Self>()
            + st.partitions
                .iter()
                .map(|p| p.resident_bytes())
                .sum::<usize>()
            + st.all_tails()
                .map(|t| t.resident_bytes_cached())
                .sum::<usize>()
    }

    /// Component memory breakdown (bytes), for diagnostics:
    /// `(num_partitions, term_strings, postings_meta, block_meta, doc_freq, pos, docs, tail)`,
    /// where `tail` includes frozen tails whose partitions are still being built.
    pub fn memory_breakdown(&self) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let st = self.state.load_full();
        let (mut terms, mut postings, mut blocks, mut df, mut pos, mut docs) = (0, 0, 0, 0, 0, 0);
        for p in st.partitions.iter() {
            terms += p.term_fst.as_fst().as_bytes().len();
            postings += p.postings.len() * std::mem::size_of::<PostingRef>();
            blocks += p.block_bytes.len();
            df += p.doc_freq_data.len();
            pos += p.pos_data.len();
            docs += p.docs.len() * (std::mem::size_of::<u64>() + std::mem::size_of::<u32>());
        }
        (
            st.partitions.len(),
            terms,
            postings,
            blocks,
            df,
            pos,
            docs,
            st.all_tails().map(|t| t.resident_bytes()).sum(),
        )
    }

    // ------------------------------------------------------------------
    // Insert
    // ------------------------------------------------------------------

    /// Insert a batch into the mutable tail.
    pub fn insert(&self, batch: &RecordBatch, row_offset: u64) -> Result<()> {
        self.insert_rows(&[(batch, row_offset)], Self::MIN_PARALLEL_RUN_BYTES)
    }

    /// Insert a batch. The explicit `batch_position` is accepted for API
    /// compatibility but not used for placement: the tail assigns its own
    /// dense, 0-based positions (required by the visibility filter).
    pub fn insert_with_batch_position(
        &self,
        batch: &RecordBatch,
        row_offset: u64,
        _batch_position: usize,
    ) -> Result<()> {
        self.insert_rows(&[(batch, row_offset)], Self::MIN_PARALLEL_RUN_BYTES)
    }

    /// Insert explicit, potentially non-contiguous rows while retaining
    /// postings only for query terms.
    /// The tokenizer still visits the complete document so BM25 document
    /// lengths remain accurate when scoring with committed-index statistics.
    pub(crate) fn insert_with_row_ids_for_terms(
        &self,
        batch: &RecordBatch,
        row_ids: &UInt64Array,
        terms: &FxHashSet<String>,
    ) -> Result<QueryLocalFtsStats> {
        if row_ids.len() != batch.num_rows() || row_ids.null_count() != 0 {
            return Err(Error::invalid_input(format!(
                "MemWAL FTS explicit row ids require {} non-null values, got len={} nulls={}",
                batch.num_rows(),
                row_ids.len(),
                row_ids.null_count()
            )));
        }
        self.insert_batch_with_keys(batch, |row_index| Ok(row_ids.value(row_index)), Some(terms))
    }

    /// Serial reference insert: one batch tokenized on the writer thread.
    /// The equivalence tests pin [`Self::insert_rows`] to it.
    #[cfg(test)]
    fn insert_batch(&self, batch: &RecordBatch, row_offset: u64) -> Result<()> {
        self.insert_batch_with_keys(
            batch,
            |row_index| {
                row_offset
                    .checked_add(row_index as u64)
                    .ok_or_else(|| Error::invalid_input("MemWAL FTS row position overflow"))
            },
            None,
        )
        .map(|_| ())
    }

    fn insert_batch_with_keys(
        &self,
        batch: &RecordBatch,
        row_position: impl Fn(usize) -> Result<u64>,
        allowed_terms: Option<&FxHashSet<String>>,
    ) -> Result<QueryLocalFtsStats> {
        // Hold only the live tail: holding the whole state could leave the
        // writer dropping the last reference to a frozen tail the background
        // worker has just replaced with its partition.
        let tail = self.state.load().tail.clone();
        let document_position_start = tail.doc_count();
        let resolved = self.resolve_field(batch)?;
        let extracted_documents = extract_documents(resolved, batch)?;

        let mut tok_guard = self
            .writer_tokenizer
            .lock()
            .expect("writer tokenizer poisoned — single-writer invariant violated");
        let tokenizer: &mut dyn LanceTokenizer = tok_guard.as_mut();

        // Per-term postings for this batch. Tokens are appended directly
        // (`observe`) as they stream out of the tokenizer, avoiding the
        // per-document map and per-`(term, doc)` `Vec` allocation that
        // dominated insert cost. `FxHashMap` skips SipHash on the hot lookup.
        let mut term_builders: FxHashMap<Arc<str>, BatchTermBuilder> = FxHashMap::default();
        let mut documents: Vec<DocumentMetadata> = if allowed_terms.is_some() {
            Vec::new()
        } else {
            Vec::with_capacity(batch.num_rows())
        };
        let mut total_tokens: u64 = 0;
        let mut query_local_corpus_doc_count = 0usize;
        let mut query_local_corpus_total_tokens = 0u64;
        let preserve_zero_token_documents =
            self.params.get_document_granularity().is_list_element();
        let mut index_document = |key: DocumentKey, text: &str| -> Result<()> {
            let document_position = document_position_start + documents.len() as u64;
            let (num_tokens, retained_term) = match allowed_terms {
                Some(allowed_terms) => index_text_filtered(
                    text,
                    document_position,
                    tokenizer,
                    &mut term_builders,
                    allowed_terms,
                )?,
                None => (
                    index_text(text, document_position, tokenizer, &mut term_builders)?,
                    false,
                ),
            };
            let belongs_in_corpus = preserve_zero_token_documents || num_tokens > 0;
            if allowed_terms.is_some() && belongs_in_corpus {
                query_local_corpus_doc_count = query_local_corpus_doc_count
                    .checked_add(1)
                    .ok_or_else(|| Error::internal("query-local FTS document count overflow"))?;
                query_local_corpus_total_tokens = query_local_corpus_total_tokens
                    .checked_add(num_tokens as u64)
                    .ok_or_else(|| Error::internal("query-local FTS total token count overflow"))?;
            }
            let retain_document = if allowed_terms.is_some() {
                retained_term
            } else {
                belongs_in_corpus
            };
            if retain_document {
                documents.push(DocumentMetadata { key, num_tokens });
                total_tokens += num_tokens as u64;
            }
            Ok(())
        };

        for document in extracted_documents {
            index_document(
                DocumentKey {
                    row_position: row_position(document.row_index)?,
                    doc_index: document.doc_index,
                },
                &document.text,
            )?;
        }

        let query_local_stats = if allowed_terms.is_some() {
            QueryLocalFtsStats {
                doc_count: query_local_corpus_doc_count,
                total_tokens: query_local_corpus_total_tokens,
                token_docs: term_builders
                    .iter()
                    .map(|(term, builder)| (term.to_string(), builder.row_positions.len()))
                    .collect(),
            }
        } else {
            QueryLocalFtsStats::default()
        };

        if documents.is_empty() {
            return Ok(query_local_stats);
        }

        // Drop the tokenizer guard before publishing so we don't hold it
        // across the snapshot install.
        drop(tok_guard);

        let batch_position = tail.next_position();
        tail.append_batch(
            batch_position,
            document_position_start,
            documents,
            total_tokens,
            term_builders,
            self.params.has_positions(),
        );

        if self.background_maintenance && tail.doc_count() >= self.freeze_threshold_rows as u64 {
            self.freeze()?;
        }
        Ok(query_local_stats)
    }

    /// Resolve (once) the document traversal for this index's column from the
    /// schema of the first batch it sees.
    fn resolve_field(&self, batch: &RecordBatch) -> Result<&ResolvedFtsField> {
        if self.resolved_field.get().is_none() {
            let schema = LanceSchema::try_from(batch.schema().as_ref())?;
            let resolved = resolve_fts_field(
                &schema,
                self.column_name(),
                self.params.get_document_granularity(),
            )?;
            let _ = self.resolved_field.set(resolved);
        }
        self.resolved_field
            .get()
            .ok_or_else(|| Error::internal("MemWAL FTS traversal was not initialized".to_string()))
    }

    /// Insert `batches` (each `(batch, row_offset)`) in order, tokenizing in
    /// parallel and publishing on the calling (writer) thread.
    ///
    /// Each batch's documents are split into runs of roughly
    /// `min_run_bytes`..(text / 4·threads) bytes; runs from every batch of a
    /// window are tokenized concurrently as rayon tasks, each with a pooled
    /// tokenizer and run-local document positions. Meanwhile the calling
    /// thread, batch by batch as each batch's runs finish, shifts each run to
    /// its tail document position, concatenates the runs in document order
    /// (so postings stay sorted) and publishes the batch through the same
    /// single `append_batch` + freeze check as the serial path, so publication
    /// overlaps the tokenizing of later batches. The result is identical to inserting the batches one at a
    /// time with [`Self::insert_batch_with_keys`]; on error, every batch before
    /// the failing one is published, as in the serial loop.
    fn insert_rows(&self, batches: &[(&RecordBatch, u64)], min_run_bytes: usize) -> Result<()> {
        let mut start = 0;
        while start < batches.len() {
            // Bound how much tokenized-but-unpublished state a window holds.
            let mut end = start + 1;
            let mut bytes = batches[start].0.get_array_memory_size();
            while end < batches.len() && bytes < Self::MAX_TOKENIZE_WINDOW_BYTES {
                bytes += batches[end].0.get_array_memory_size();
                end += 1;
            }
            self.insert_rows_window(&batches[start..end], min_run_bytes)?;
            start = end;
        }
        Ok(())
    }

    fn insert_rows_window(
        &self,
        batches: &[(&RecordBatch, u64)],
        min_run_bytes: usize,
    ) -> Result<()> {
        let Some((first, _)) = batches.first() else {
            return Ok(());
        };
        let resolved = self.resolve_field(first)?;
        let extracted: Vec<Result<Vec<FtsDocument>>> = if batches.len() == 1 {
            vec![extract_documents(resolved, first)]
        } else {
            batches
                .par_iter()
                .map(|(batch, _)| extract_documents(resolved, batch))
                .collect()
        };
        // The serial loop never reaches the batches after one that fails to
        // extract: process those before it, then report its error.
        let mut documents: Vec<Vec<FtsDocument>> = Vec::with_capacity(extracted.len());
        let mut extract_error = None;
        for docs in extracted {
            match docs {
                Ok(docs) => documents.push(docs),
                Err(err) => {
                    extract_error = Some(err);
                    break;
                }
            }
        }

        let total_bytes: usize = documents.iter().flatten().map(|doc| doc.text.len()).sum();
        let threads = rayon::current_num_threads().max(1);
        let run_bytes = min_run_bytes.max(total_bytes.div_ceil(threads * 4)).max(1);

        // Split every batch's documents into runs of consecutive documents.
        let mut runs: Vec<(usize, u64, &mut [FtsDocument])> = Vec::new();
        for (batch_idx, docs) in documents.iter_mut().enumerate() {
            let row_offset = batches[batch_idx].1;
            let mut rest: &mut [FtsDocument] = docs.as_mut_slice();
            while !rest.is_empty() {
                let mut len = 0;
                let mut acc = 0;
                while len < rest.len() && (len == 0 || acc < run_bytes) {
                    acc += rest[len].text.len();
                    len += 1;
                }
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
                runs.push((batch_idx, row_offset, head));
                rest = tail;
            }
        }
        let run_batches: Vec<usize> = runs.iter().map(|(batch_idx, _, _)| *batch_idx).collect();
        let preserve_zero_token_documents =
            self.params.get_document_granularity().is_list_element();

        // Blocking on results is only safe off the rayon pool, and only worth
        // it with more than one run and more than one worker.
        let parallel = runs.len() > 1 && threads > 1 && rayon::current_thread_index().is_none();
        let published = if parallel {
            // Tokenize every run as its own pool task (injected FIFO, so runs
            // finish roughly in order) while this thread publishes finished
            // batches in order — publication overlaps later tokenization.
            let pool = self.tokenizer_pool.as_ref();
            let (tx, rx) = std::sync::mpsc::channel();
            rayon::in_place_scope(|scope| {
                for (run_idx, (_, row_offset, docs)) in runs.into_iter().enumerate() {
                    let tx = tx.clone();
                    scope.spawn(move |_| {
                        let mut tokenizer = PooledTokenizer::new(pool);
                        let run = tokenize_run(
                            docs,
                            row_offset,
                            tokenizer.get_mut().as_mut(),
                            preserve_zero_token_documents,
                        );
                        let _ = tx.send((run_idx, run));
                    });
                }
                drop(tx);
                let mut pending: Vec<Option<Result<TokenizedRun>>> =
                    (0..run_batches.len()).map(|_| None).collect();
                self.publish_in_order(&run_batches, |run_idx| {
                    while pending[run_idx].is_none() {
                        let (idx, run) = rx.recv().map_err(|_| {
                            Error::internal("MemWAL FTS tokenizer task vanished".to_string())
                        })?;
                        pending[idx] = Some(run);
                    }
                    pending[run_idx].take().expect("received above")
                })
            })
        } else {
            let mut tok_guard = self
                .writer_tokenizer
                .lock()
                .expect("writer tokenizer poisoned — single-writer invariant violated");
            let mut runs = runs.into_iter();
            self.publish_in_order(&run_batches, |_| {
                let (_, row_offset, docs) = runs.next().expect("one run per index");
                tokenize_run(
                    docs,
                    row_offset,
                    tok_guard.as_mut(),
                    preserve_zero_token_documents,
                )
            })
        };
        published?;
        extract_error.map_or(Ok(()), Err)
    }

    /// Publish runs `0..run_batches.len()` (fetched in order through
    /// `next_run`), one batch at a time; `run_batches[i]` is run `i`'s batch.
    /// Stops at the first failing run, leaving earlier batches published.
    fn publish_in_order(
        &self,
        run_batches: &[usize],
        mut next_run: impl FnMut(usize) -> Result<TokenizedRun>,
    ) -> Result<()> {
        let mut run_idx = 0;
        while run_idx < run_batches.len() {
            let batch_idx = run_batches[run_idx];
            let mut batch_runs = Vec::new();
            while run_idx < run_batches.len() && run_batches[run_idx] == batch_idx {
                batch_runs.push(next_run(run_idx)?);
                run_idx += 1;
            }
            self.publish_runs(batch_runs)?;
        }
        Ok(())
    }

    /// Merge one batch's tokenized runs at the tail's next document position
    /// and publish them as a single batch — the serial path's tail step.
    fn publish_runs(&self, runs: Vec<TokenizedRun>) -> Result<()> {
        // Only the live tail; see `insert_batch_with_keys`.
        let tail = self.state.load().tail.clone();
        let document_position_start = tail.doc_count();
        let merged = TokenizedRun::concat(runs, document_position_start);
        if merged.documents.is_empty() {
            return Ok(());
        }
        let batch_position = tail.next_position();
        tail.append_batch(
            batch_position,
            document_position_start,
            merged.documents,
            merged.total_tokens,
            merged.term_builders,
            self.params.has_positions(),
        );
        if self.background_maintenance && tail.doc_count() >= self.freeze_threshold_rows as u64 {
            self.freeze()?;
        }
        Ok(())
    }

    /// Analyze every exact leaf and return the deduplicated query terms in
    /// canonical leaf traversal order.
    pub(crate) fn exact_query_terms(&self, query: &FtsQuery) -> Result<Vec<String>> {
        fn visit(index: &FtsMemIndex, query: &FtsQuery, terms: &mut Vec<String>) -> Result<()> {
            match query {
                FtsQuery::Match(query) => {
                    if query.fuzziness != Some(0) {
                        return Err(Error::invalid_input(
                            "residual compound FTS only supports exact Match leaves",
                        ));
                    }
                    terms.extend(index.analyze_for_search(&query.terms));
                }
                FtsQuery::Phrase(query) => {
                    terms.extend(index.analyze_for_search(&query.terms));
                }
                FtsQuery::Boost(query) => {
                    visit(index, &query.positive, terms)?;
                    visit(index, &query.negative, terms)?;
                }
                FtsQuery::MultiMatch(query) => {
                    for query in &query.match_queries {
                        visit(index, &FtsQuery::Match(query.clone()), terms)?;
                    }
                }
                FtsQuery::Boolean(query) => {
                    for query in query
                        .should
                        .iter()
                        .chain(&query.must)
                        .chain(&query.must_not)
                    {
                        visit(index, query, terms)?;
                    }
                }
                FtsQuery::CombinedFields(_) => {
                    return Err(Error::invalid_input(
                        "residual compound FTS does not support combined_fields (BM25F) leaves",
                    ));
                }
            }
            Ok(())
        }

        let mut terms = Vec::new();
        visit(self, query, &mut terms)?;
        let mut seen = HashSet::with_capacity(terms.len());
        terms.retain(|term| seen.insert(term.clone()));
        Ok(terms)
    }

    /// Materialize each exact leaf with a caller-supplied scorer. Compound
    /// semantics are deliberately evaluated by the canonical lance-index
    /// scorer instead of being duplicated here.
    pub(crate) fn exact_leaf_results(
        &self,
        query: &FtsQuery,
        scorer: &MemBM25Scorer,
    ) -> Result<Vec<Vec<(u64, f32)>>> {
        fn visit(
            index: &FtsMemIndex,
            query: &FtsQuery,
            scorer: &MemBM25Scorer,
            leaves: &mut Vec<Vec<(u64, f32)>>,
        ) -> Result<()> {
            match query {
                FtsQuery::Match(query) => {
                    if query.fuzziness != Some(0) {
                        return Err(Error::invalid_input(
                            "residual compound FTS only supports exact Match leaves",
                        ));
                    }
                    let st = index.state.load_full();
                    let tokens = index.analyze_for_search(&query.terms);
                    let rows = index
                        .search_match_with_scorer(&st, &tokens, query.operator, scorer)
                        .into_iter()
                        .map(|entry| (entry.row_position, entry.score))
                        .collect();
                    leaves.push(rows);
                }
                FtsQuery::Phrase(query) => {
                    let st = index.state.load_full();
                    let tokens = index.analyze_for_search(&query.terms);
                    let rows = index
                        .search_phrase_with_scorer(&st, &tokens, query.slop, scorer)
                        .into_iter()
                        .map(|entry| (entry.row_position, entry.score))
                        .collect();
                    leaves.push(rows);
                }
                FtsQuery::Boost(query) => {
                    visit(index, &query.positive, scorer, leaves)?;
                    visit(index, &query.negative, scorer, leaves)?;
                }
                FtsQuery::MultiMatch(query) => {
                    for query in &query.match_queries {
                        visit(index, &FtsQuery::Match(query.clone()), scorer, leaves)?;
                    }
                }
                FtsQuery::Boolean(query) => {
                    for query in query
                        .should
                        .iter()
                        .chain(&query.must)
                        .chain(&query.must_not)
                    {
                        visit(index, query, scorer, leaves)?;
                    }
                }
                FtsQuery::CombinedFields(_) => {
                    return Err(Error::invalid_input(
                        "residual compound FTS does not support combined_fields (BM25F) leaves",
                    ));
                }
            }
            Ok(())
        }

        let mut leaves = Vec::new();
        visit(self, query, scorer, &mut leaves)?;
        Ok(leaves)
    }

    /// Queue the full live tail for a background partition build and start a
    /// fresh empty tail. Only the writer calls this; readers snapshotting the
    /// old `IndexState` keep a consistent view across the freeze. Waits only
    /// when `MAX_FROZEN_TAILS` tails are already queued.
    fn freeze(&self) -> Result<()> {
        let mut running = self.freezer.lock()?;
        loop {
            let cur = self.state.load_full();
            if cur.tail.visible_count() == 0 {
                return Ok(());
            }
            if cur.frozen.len() < Self::MAX_FROZEN_TAILS {
                let frozen: Vec<Arc<TailIndex>> = cur.all_tails().cloned().collect();
                tracing::debug!(
                    rows = cur.tail.doc_count(),
                    frozen = frozen.len(),
                    "queued an FTS tail for a background partition build"
                );
                self.state.store(Arc::new(IndexState {
                    partitions: cur.partitions.clone(),
                    frozen: Arc::from(frozen.into_boxed_slice()),
                    tail: TailIndex::new(),
                }));
                if !*running {
                    self.start_worker(&mut running);
                }
                return Ok(());
            }
            if !*running {
                // A build failed, so nothing drains the full queue: freeze
                // synchronously, as before background builds.
                return self.freeze_now();
            }
            // Holding `cur` across the wait could leave this thread freeing a
            // frozen tail the worker publishes meanwhile.
            drop(cur);
            tracing::debug!("waiting for a background FTS partition build");
            running = self.freezer.wait(running)?;
        }
    }

    /// Install a completed background merge into `partitions` (in place):
    /// drop the merged-away source partitions and append the merged one.
    /// No-op while a merge is still running or none is pending.
    fn install_pending_merge(
        merge: &Mutex<Option<PendingMerge>>,
        partitions: &mut Vec<Arc<Partition>>,
    ) -> Result<()> {
        let mut guard = merge
            .lock()
            .map_err(|_| Error::internal("FTS merge slot mutex poisoned"))?;
        let Some(pending) = guard.as_mut() else {
            return Ok(());
        };
        let Some(merged) = pending.result.take() else {
            return Ok(()); // still running
        };
        let sources: HashSet<usize> = pending.sources.iter().copied().collect();
        *guard = None;
        // Install only if every source is still live. If a synchronous
        // `MAX_PARTITIONS` collapse merged the sources away while this merge
        // ran, the merged docs are already present — appending it would
        // double-count, so discard the stale result instead.
        let present = partitions
            .iter()
            .filter(|p| sources.contains(&(Arc::as_ptr(p) as usize)))
            .count();
        if present == sources.len() {
            partitions.retain(|p| !sources.contains(&(Arc::as_ptr(p) as usize)));
            partitions.push(merged);
        }
        Ok(())
    }

    /// If no merge is in flight and some size tier of `partitions` holds at
    /// least `MERGE_FACTOR` partitions, dispatch their merge to a background
    /// thread.
    fn maybe_start_merge(
        merge: &Arc<Mutex<Option<PendingMerge>>>,
        partitions: &[Arc<Partition>],
    ) -> Result<()> {
        let mut guard = merge
            .lock()
            .map_err(|_| Error::internal("FTS merge slot mutex poisoned"))?;
        if guard.is_some() {
            return Ok(()); // one merge at a time
        }
        let Some(group) = select_merge_group(partitions, Self::MERGE_FACTOR) else {
            return Ok(());
        };
        let sources: Vec<usize> = group.iter().map(|p| Arc::as_ptr(p) as usize).collect();
        *guard = Some(PendingMerge {
            sources,
            result: None,
        });
        drop(guard);
        let slot = Arc::clone(merge);
        // Read-only merge off the writer thread; the result is installed with
        // the next published partition. The worker shares ownership of `slot`
        // (and, via `group`, the source partitions), so it is safe even if the
        // index is dropped mid-merge.
        std::thread::spawn(move || {
            publish_pending_merge(slot.as_ref(), Partition::merge(&group));
        });
        Ok(())
    }

    fn start_worker(&self, running: &mut bool) {
        let freezer = self.freezer.clone();
        let state = self.state.clone();
        let merge = self.merge.clone();
        let spawned = std::thread::Builder::new()
            .name("lance-fts-freeze".to_string())
            .spawn(move || freezer.run(state, merge));
        match spawned {
            Ok(_) => *running = true,
            // The queued tail stays searchable; a later freeze retries.
            Err(error) => tracing::warn!(?error, "failed to start the FTS freeze worker"),
        }
    }

    /// Build every frozen tail and the live tail into partitions on this
    /// thread and publish them with a fresh empty tail. Call under the freezer
    /// lock with no worker running.
    fn freeze_now(&self) -> Result<()> {
        let cur = self.state.load_full();
        let mut built = Vec::new();
        for tail in cur.all_tails() {
            if let Some(partition) = self.freezer.build(tail, true)? {
                built.push(Arc::new(partition));
            }
        }
        Self::publish_partitions(
            &self.state,
            &self.merge,
            &cur,
            built,
            Arc::from(Vec::<Arc<TailIndex>>::new().into_boxed_slice()),
            TailIndex::new(),
        )
    }

    /// Store `{cur.partitions + built, frozen, tail}`, folding in a finished
    /// tiered merge and collapsing past `MAX_PARTITIONS`, then start a merge if
    /// a size tier is over-full. Call under the freezer lock.
    fn publish_partitions(
        state: &ArcSwap<IndexState>,
        merge: &Arc<Mutex<Option<PendingMerge>>>,
        cur: &IndexState,
        built: Vec<Arc<Partition>>,
        frozen: Arc<[Arc<TailIndex>]>,
        tail: Arc<TailIndex>,
    ) -> Result<()> {
        let mut partitions: Vec<Arc<Partition>> = cur.partitions.iter().cloned().collect();
        partitions.extend(built);
        Self::install_pending_merge(merge, &mut partitions)?;
        if partitions.len() > Self::MAX_PARTITIONS {
            partitions = vec![Arc::new(Partition::merge(&partitions)?)];
        }
        let partitions: Arc<[Arc<Partition>]> = Arc::from(partitions.into_boxed_slice());
        state.store(Arc::new(IndexState {
            partitions: partitions.clone(),
            frozen,
            tail,
        }));
        Self::maybe_start_merge(merge, &partitions)
    }

    #[cfg(test)]
    fn wait_for_freezes(&self) {
        let mut running = self.freezer.lock().unwrap();
        while *running {
            running = self.freezer.wait(running).unwrap();
        }
    }

    // ------------------------------------------------------------------
    // Read path
    // ------------------------------------------------------------------

    /// Search for documents containing a term.
    ///
    /// The term is tokenized using the configured tokenizer. Returns all
    /// matching documents with BM25 scores. Result order is unspecified;
    /// use `search_with_options` for sorted/limited output.
    pub fn search(&self, term: &str) -> Vec<FtsEntry> {
        let st = self.state.load_full();
        let tokens = self.analyze_for_search(term);
        self.search_match(
            &st.snapshot(),
            &tokens,
            Operator::Or,
            &SearchOptions::new(),
            RowPosition::MAX,
        )
    }

    /// Search for documents containing an exact phrase, optionally allowing
    /// `slop` intervening tokens between consecutive query tokens.
    pub fn search_phrase(&self, phrase: &str, slop: u32) -> Vec<FtsEntry> {
        let st = self.state.load_full();
        let tokens = self.analyze_for_search(phrase);
        self.search_phrase_tokens(&st.snapshot(), &tokens, slop, true)
    }

    /// Freeze the current mutable tail into an immutable partition, so a
    /// subsequent `include_tail = false` search sees all rows written so far
    /// (the analogue of a Lucene commit/flush before opening a reader). Waits
    /// for pending background builds first. No-op when the tail is empty.
    /// Writer-side: callers hold the single-writer role.
    pub fn flush(&self) {
        let flushed = self.freezer.lock().and_then(|mut running| {
            while *running {
                running = self.freezer.wait(running)?;
            }
            let st = self.state.load();
            if st.frozen.is_empty() && st.tail.visible_count() == 0 {
                return Ok(());
            }
            drop(st);
            self.freeze_now()
        });
        if let Err(error) = flushed {
            tracing::error!(?error, "failed to freeze the FTS MemWAL tail");
        }
    }

    /// The `max_expansions` lexicographically smallest terms within
    /// `max_distance` of `term`, as `(term, distance)` pairs in term order.
    pub fn expand_fuzzy(
        &self,
        term: &str,
        max_distance: u32,
        max_expansions: usize,
    ) -> Vec<(String, u32)> {
        let st = self.state.load_full();
        self.expand_fuzzy_term(&st.snapshot(), term, max_distance, "", max_expansions, true)
    }

    /// Search for documents using fuzzy matching on each query token.
    pub fn search_fuzzy(
        &self,
        query: &str,
        fuzziness: Option<u32>,
        max_expansions: usize,
    ) -> Vec<FtsEntry> {
        let st = self.state.load_full();
        let tokens = self.tokenize_fuzzy_query(query, fuzziness);
        self.search_fuzzy_tokens(
            &st.snapshot(),
            &tokens,
            Operator::Or,
            fuzziness,
            0,
            max_expansions,
            true,
        )
    }

    /// BM25 OR-search over the query tokens, scored with one corpus-wide
    /// [`MemBM25Scorer`]. With a result limit, all partitions and the tail
    /// feed a single shared top-k heap: the tail is scanned first to warm the
    /// pruning threshold, then each partition's WAND prunes against the
    /// shared rising threshold (instead of every partition cold-starting).
    /// Without a limit, an exact O(matches) scan across partitions + tail.
    fn search_match(
        &self,
        view: &IndexSnapshot<'_>,
        query_tokens: &Tokens,
        operator: Operator,
        options: &SearchOptions,
        max_visible: RowPosition,
    ) -> Vec<FtsEntry> {
        if operator == Operator::And && has_grouped_terms(query_tokens) {
            let groups = query_position_groups(query_tokens, false)
                .into_iter()
                .map(|group| group.tokens)
                .collect();
            return self.search_groups_and(view, groups, options.include_tail);
        }
        let tokens = query_tokens_to_vec(query_tokens);
        self.search_match_strings(view, &tokens, operator, options, max_visible)
    }

    fn search_match_strings(
        &self,
        view: &IndexSnapshot<'_>,
        tokens: &[String],
        operator: Operator,
        options: &SearchOptions,
        max_visible: RowPosition,
    ) -> Vec<FtsEntry> {
        if tokens.is_empty() {
            return Vec::new();
        }
        // The view pinned the tail once, so the scorer's stats and the scanned
        // tail postings are from the same visibility point.
        let st = view.state;
        let scorer = build_scorer(view, tokens, options.include_tail);
        if scorer.num_docs() == 0 {
            return Vec::new();
        }
        match (operator, options.limit) {
            (Operator::Or, Some(k)) if k > 0 => {
                let mut topk = TopK::new(k, max_visible);
                // Scan the block-max partitions first to warm the shared
                // threshold, then the (un-skippable) tail last — so the tail
                // scan can be skipped wholesale when its score bound can't beat
                // the threshold. `tail_skip = false` forces a full tail scan.
                for p in st.partitions.iter() {
                    p.or_topk_into(tokens, &scorer, &mut topk);
                }
                for (tail, snap) in view.tails(options.include_tail) {
                    let theta = if options.tail_skip {
                        topk.threshold()
                    } else {
                        f32::NEG_INFINITY
                    };
                    for e in score_terms(
                        &snap,
                        &tail.terms,
                        tokens,
                        Operator::Or,
                        &scorer,
                        theta,
                        false,
                    ) {
                        topk.offer(e.score, e.key());
                    }
                }
                topk.into_entries()
            }
            _ => {
                let mut results = Vec::new();
                for p in st.partitions.iter() {
                    results.extend(p.search_match(tokens, operator, &scorer));
                }
                for (tail, snap) in view.tails(options.include_tail) {
                    results.extend(score_terms(
                        &snap,
                        &tail.terms,
                        tokens,
                        operator,
                        &scorer,
                        f32::NEG_INFINITY,
                        false,
                    ));
                }
                results
            }
        }
    }

    fn search_match_with_scorer(
        &self,
        st: &IndexState,
        query_tokens: &Tokens,
        operator: Operator,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        if operator == Operator::And && has_grouped_terms(query_tokens) {
            let mut result_map: Option<HashMap<DocumentKey, f32>> = None;
            for group in query_position_groups(query_tokens, false) {
                let group_results =
                    self.search_match_strings_with_scorer(st, &group.tokens, Operator::Or, scorer);
                let group_map = group_results
                    .into_iter()
                    .map(|entry| (entry.key(), entry.score))
                    .collect::<HashMap<_, _>>();
                let Some(current) = result_map.as_mut() else {
                    result_map = Some(group_map);
                    continue;
                };
                current.retain(|key, score| {
                    if let Some(group_score) = group_map.get(key) {
                        *score += group_score;
                        true
                    } else {
                        false
                    }
                });
            }
            return result_map
                .unwrap_or_default()
                .into_iter()
                .map(|(key, score)| FtsEntry {
                    row_position: key.row_position,
                    doc_index: public_doc_index(&key.doc_index),
                    score,
                })
                .collect();
        }
        let tokens = query_tokens_to_vec(query_tokens);
        self.search_match_strings_with_scorer(st, &tokens, operator, scorer)
    }

    fn search_match_strings_with_scorer(
        &self,
        st: &IndexState,
        tokens: &[String],
        operator: Operator,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut results = Vec::new();
        for partition in st.partitions.iter() {
            results.extend(partition.search_match(tokens, operator, scorer));
        }
        for (tail, snap) in st.snapshot().tails(true) {
            results.extend(score_terms(
                &snap,
                &tail.terms,
                tokens,
                operator,
                scorer,
                f32::NEG_INFINITY,
                true,
            ));
        }
        results
    }

    /// Conjunction over term groups: a document must match at least one term of
    /// every group, and its score is the sum of the per-group OR scores.
    fn search_groups_and(
        &self,
        view: &IndexSnapshot<'_>,
        groups: Vec<Vec<String>>,
        include_tail: bool,
    ) -> Vec<FtsEntry> {
        let mut result_map: Option<HashMap<DocumentKey, f32>> = None;
        let options = SearchOptions::new().with_include_tail(include_tail);
        for group in groups {
            let group_results =
                self.search_match_strings(view, &group, Operator::Or, &options, RowPosition::MAX);
            let group_map = group_results
                .into_iter()
                .map(|entry| (entry.key(), entry.score))
                .collect::<HashMap<_, _>>();
            let Some(current) = result_map.as_mut() else {
                result_map = Some(group_map);
                continue;
            };
            current.retain(|key, score| {
                if let Some(group_score) = group_map.get(key) {
                    *score += group_score;
                    true
                } else {
                    false
                }
            });
            if current.is_empty() {
                return Vec::new();
            }
        }

        result_map
            .unwrap_or_default()
            .into_iter()
            .map(|(key, score)| FtsEntry {
                row_position: key.row_position,
                doc_index: public_doc_index(&key.doc_index),
                score,
            })
            .collect()
    }

    fn search_phrase_tokens(
        &self,
        view: &IndexSnapshot<'_>,
        query_tokens: &Tokens,
        slop: u32,
        include_tail: bool,
    ) -> Vec<FtsEntry> {
        if query_tokens.is_empty() {
            return Vec::new();
        }
        let groups = query_position_groups(query_tokens, true);
        if groups.is_empty() {
            return Vec::new();
        }
        if groups.len() == 1 {
            // A single-token phrase reduces to a regular term search.
            return self.search_match_strings(
                view,
                &groups[0].tokens,
                Operator::Or,
                &SearchOptions::new().with_include_tail(include_tail),
                RowPosition::MAX,
            );
        }
        // A multi-token phrase needs token positions; without them (the index
        // was built `with_position = false`) phrase search is unsupported, as
        // on disk and in Lucene (`DOCS_AND_FREQS`).
        if !self.params.has_positions() {
            return Vec::new();
        }
        let has_grouped_terms = groups.iter().any(|group| group.tokens.len() > 1);
        let tokens = position_groups_to_tokens(&groups);
        let st = view.state;
        let scorer = build_scorer(view, &tokens, include_tail);
        if scorer.num_docs() == 0 {
            return Vec::new();
        }
        let mut results = Vec::new();
        for p in st.partitions.iter() {
            if has_grouped_terms {
                results.extend(p.search_phrase_groups(&groups, slop, &scorer));
            } else {
                results.extend(p.search_phrase(&tokens, &groups, slop, &scorer));
            }
        }
        for (tail, snap) in view.tails(include_tail) {
            if has_grouped_terms {
                results.extend(phrase_search_tail_groups(
                    &snap,
                    &tail.terms,
                    &groups,
                    slop,
                    &scorer,
                ));
            } else {
                results.extend(phrase_search_tail(
                    &snap,
                    &tail.terms,
                    &tokens,
                    &groups,
                    slop,
                    &scorer,
                ));
            }
        }
        results
    }

    fn search_phrase_with_scorer(
        &self,
        st: &IndexState,
        query_tokens: &Tokens,
        slop: u32,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        if query_tokens.is_empty() || scorer.num_docs() == 0 {
            return Vec::new();
        }
        let groups = query_position_groups(query_tokens, true);
        if groups.is_empty() {
            return Vec::new();
        }
        if groups.len() == 1 {
            return self.search_match_strings_with_scorer(
                st,
                &groups[0].tokens,
                Operator::Or,
                scorer,
            );
        }
        if !self.params.has_positions() {
            return Vec::new();
        }
        let has_grouped_terms = groups.iter().any(|group| group.tokens.len() > 1);
        let tokens = position_groups_to_tokens(&groups);
        let mut results = Vec::new();
        for partition in st.partitions.iter() {
            if has_grouped_terms {
                results.extend(partition.search_phrase_groups(&groups, slop, scorer));
            } else {
                results.extend(partition.search_phrase(&tokens, &groups, slop, scorer));
            }
        }
        for (tail, snap) in st.snapshot().tails(true) {
            if has_grouped_terms {
                results.extend(phrase_search_tail_groups(
                    &snap,
                    &tail.terms,
                    &groups,
                    slop,
                    scorer,
                ));
            } else {
                results.extend(phrase_search_tail(
                    &snap,
                    &tail.terms,
                    &tokens,
                    &groups,
                    slop,
                    scorer,
                ));
            }
        }
        results
    }

    /// Expand each token within its edit distance, then combine per `operator`:
    /// `Or` is one BM25 OR over all expansions; `And` requires a term from each
    /// token's expansions and scores like [`Self::search_groups_and`].
    #[allow(clippy::too_many_arguments)]
    fn search_fuzzy_tokens(
        &self,
        view: &IndexSnapshot<'_>,
        tokens: &Tokens,
        operator: Operator,
        fuzziness: Option<u32>,
        prefix_length: u32,
        max_expansions: usize,
        include_tail: bool,
    ) -> Vec<FtsEntry> {
        if tokens.is_empty() {
            return Vec::new();
        }
        // OR historically spends its budget on each analyzed token in sequence.
        let independent;
        let tokens = if operator == Operator::Or && has_grouped_terms(tokens) {
            independent = Tokens::new(query_tokens_to_vec(tokens), tokens.token_type().clone());
            &independent
        } else {
            tokens
        };
        let expanded = select_fuzzy_terms(
            tokens,
            operator,
            false,
            max_expansions,
            |_, term| view.contains_term(term, include_tail),
            |_, sources, limit| {
                let mut candidates = BTreeSet::new();
                for &source in sources {
                    let options =
                        fuzzy_term_options(source, tokens.token_type(), fuzziness, prefix_length);
                    candidates.extend(
                        self.expand_fuzzy_term(
                            view,
                            source,
                            options.edit_distance,
                            options.exact_prefix,
                            limit,
                            include_tail,
                        )
                        .into_iter()
                        .map(|(term, _)| term),
                    );
                    while candidates.len() > limit {
                        candidates.pop_last();
                    }
                }
                Ok::<_, std::convert::Infallible>(candidates)
            },
        )
        .unwrap();
        let groups: Vec<_> = query_position_groups(&expanded, false)
            .into_iter()
            .map(|g| g.tokens)
            .collect();
        if operator == Operator::And
            && groups.len()
                != (0..tokens.len())
                    .map(|i| tokens.term_group(i))
                    .collect::<HashSet<_>>()
                    .len()
        {
            return Vec::new();
        }
        match operator {
            Operator::And => self.search_groups_and(view, groups, include_tail),
            Operator::Or => {
                let mut seen: HashSet<String> = HashSet::new();
                let expanded: Vec<String> = groups
                    .into_iter()
                    .flatten()
                    .filter(|term| seen.insert(term.clone()))
                    .collect();
                if expanded.is_empty() {
                    return Vec::new();
                }
                self.search_match_strings(
                    view,
                    &expanded,
                    Operator::Or,
                    &SearchOptions::new().with_include_tail(include_tail),
                    RowPosition::MAX,
                )
            }
        }
    }

    /// Expand `term` against every partition's and frozen tail's dictionary (and
    /// the visible tail, when `include_tail`), keeping the `max_expansions` lexicographically
    /// smallest matches, as the committed index does.
    fn expand_fuzzy_term(
        &self,
        view: &IndexSnapshot<'_>,
        term: &str,
        max_distance: u32,
        prefix: &str,
        max_expansions: usize,
        include_tail: bool,
    ) -> Vec<(String, u32)> {
        if max_expansions == 0 {
            return Vec::new();
        }
        if max_distance == 0 {
            return if view.contains_term(term, include_tail) {
                vec![(term.to_string(), 0)]
            } else {
                Vec::new()
            };
        }
        let st = view.state;
        let mut matches: BTreeMap<String, u32> = BTreeMap::new();
        for (tail, snap) in view.tails(include_tail) {
            for entry in tail.terms.iter() {
                if !has_visible_chunk(&entry.value().load(), snap.visible_count) {
                    continue;
                }
                let key: &Arc<str> = entry.key();
                if !key.starts_with(prefix) {
                    continue;
                }
                let dist = levenshtein_distance(term, key);
                if dist <= max_distance {
                    matches.insert(key.to_string(), dist);
                }
            }
        }
        // A partition's dictionary is an FST, so a Levenshtein automaton
        // yields only the terms within `max_distance`, as the committed index
        // does. Without one, every partition term with the prefix is checked.
        let prefixed_terms = st
            .partitions
            .iter()
            .map(|p| p.count_terms_with_prefix(prefix))
            .sum();
        let automaton = fuzzy_automaton(term, max_distance, prefixed_terms);
        for p in st.partitions.iter() {
            match &automaton {
                Some(automaton) => {
                    let mut stream = p
                        .term_fst
                        .search(automaton.intersection(Str::new(prefix).starts_with()))
                        .into_stream();
                    // Matches stream in term order, and only the
                    // `max_expansions` smallest are kept overall.
                    let mut kept = 0;
                    while kept < max_expansions
                        && let Some((key, _)) = stream.next()
                    {
                        let key = std::str::from_utf8(key).expect("FTS terms are UTF-8");
                        #[cfg(test)]
                        count_fuzzy_distance_computed();
                        matches.insert(key.to_string(), levenshtein_distance(term, key));
                        kept += 1;
                    }
                }
                None => {
                    let mut stream = p
                        .term_fst
                        .search(Str::new(prefix).starts_with())
                        .into_stream();
                    while let Some((key, _)) = stream.next() {
                        let key = std::str::from_utf8(key).expect("FTS terms are UTF-8");
                        #[cfg(test)]
                        count_fuzzy_distance_computed();
                        let dist = levenshtein_distance(term, key);
                        if dist <= max_distance {
                            matches.insert(key.to_string(), dist);
                        }
                    }
                }
            }
        }
        matches.into_iter().take(max_expansions).collect()
    }

    /// Execute a query expression and return matching documents with scores.
    ///
    /// Snapshots the index state once at entry so the entire compound
    /// query — including every leaf invoked recursively from `Boolean` /
    /// `Boost` — sees the same `{partitions, tail}` view. This preserves the
    /// per-batch monotonic visibility contract for compound queries.
    pub fn search_query(&self, query: &FtsQueryExpr) -> Vec<FtsEntry> {
        let st = self.state.load_full();
        self.search_query_in_snapshot(
            query,
            &st.snapshot(),
            &SearchOptions::new(),
            RowPosition::MAX,
        )
    }

    /// The caller's top-k is threaded down so a top-level `Match`
    /// leaf can prune with WAND. Compound branches (`Boolean`/`Boost`/
    /// `MultiMatch`) need their children's full result sets, so they pass
    /// unlimited options downward while preserving the tail policy.
    fn search_query_in_snapshot(
        &self,
        query: &FtsQueryExpr,
        view: &IndexSnapshot<'_>,
        options: &SearchOptions,
        max_visible: RowPosition,
    ) -> Vec<FtsEntry> {
        match query {
            FtsQueryExpr::Boolean { .. }
            | FtsQueryExpr::Boost { .. }
            | FtsQueryExpr::MultiMatch { .. } => {
                // Every leaf of this subtree searches this index, so the leaf
                // evaluator ignores the binding and keeps the one snapshot.
                let options = SearchOptions::new().with_include_tail(options.include_tail);
                combine_compound(query, &|leaf| {
                    self.search_leaf_in_snapshot(leaf, view, &options, max_visible)
                })
            }
            leaf => self.search_leaf_in_snapshot(leaf, view, options, max_visible),
        }
    }

    /// Score one `Match` / `Phrase` / `Fuzzy` leaf against this index.
    ///
    /// The leaf's own column binding is not consulted: the caller routes a leaf
    /// to the index holding its column.
    fn search_leaf_in_snapshot(
        &self,
        leaf: &FtsQueryExpr,
        view: &IndexSnapshot<'_>,
        options: &SearchOptions,
        max_visible: RowPosition,
    ) -> Vec<FtsEntry> {
        match leaf {
            FtsQueryExpr::Match {
                query,
                operator,
                boost,
                ..
            } => {
                let tokens = self.analyze_for_search(query);
                let mut results = self.search_match(view, &tokens, *operator, options, max_visible);
                apply_boost(&mut results, *boost);
                results
            }
            FtsQueryExpr::Phrase {
                query, slop, boost, ..
            } => {
                let tokens = self.analyze_for_search(query);
                let mut results =
                    self.search_phrase_tokens(view, &tokens, *slop, options.include_tail);
                apply_boost(&mut results, *boost);
                results
            }
            FtsQueryExpr::Fuzzy {
                query,
                fuzziness,
                prefix_length,
                max_expansions,
                operator,
                boost,
                ..
            } => {
                let tokens = self.tokenize_fuzzy_query(query, *fuzziness);
                let mut results = self.search_fuzzy_tokens(
                    view,
                    &tokens,
                    *operator,
                    *fuzziness,
                    *prefix_length,
                    *max_expansions,
                    options.include_tail,
                );
                apply_boost(&mut results, *boost);
                results
            }
            // `combine_compound` routes compound nodes itself and only ever
            // hands a leaf here.
            FtsQueryExpr::Boolean { .. }
            | FtsQueryExpr::Boost { .. }
            | FtsQueryExpr::MultiMatch { .. } => Vec::new(),
        }
    }

    /// Execute a query with options (sort + WAND prune + limit).
    pub fn search_with_options(
        &self,
        query: &FtsQueryExpr,
        options: SearchOptions,
    ) -> Vec<FtsEntry> {
        self.search_with_options_at(query, options, RowPosition::MAX)
    }

    fn search_with_options_at(
        &self,
        query: &FtsQueryExpr,
        options: SearchOptions,
        max_visible: RowPosition,
    ) -> Vec<FtsEntry> {
        if options.limit == Some(0) {
            return Vec::new();
        }

        let st = self.state.load_full();
        let mut results =
            self.search_query_in_snapshot(query, &st.snapshot(), &options, max_visible);
        if max_visible != RowPosition::MAX {
            // Collected query paths have yet to apply any score cutoff or limit.
            results.retain(|entry| entry.row_position <= max_visible);
        }
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if options.wand_factor < 1.0 {
            if let Some(limit) = options.limit {
                if results.len() > limit {
                    let threshold =
                        relaxed_score_threshold(results[limit - 1].score, options.wand_factor);
                    results.retain(|e| e.score >= threshold);
                }
            } else if let Some(max_entry) = results.first() {
                let threshold = relaxed_score_threshold(max_entry.score, options.wand_factor);
                results.retain(|e| e.score >= threshold);
            }
        }
        if let Some(limit) = options.limit {
            results.truncate(limit);
        }
        results
    }

    #[cfg(test)]
    fn tokenize_for_search(&self, text: &str) -> Vec<String> {
        query_tokens_to_vec(&self.analyze_for_search(text))
    }

    fn tokenize_fuzzy_query(&self, text: &str, fuzziness: Option<u32>) -> Tokens {
        if let Some(mut tokenizer) = self
            .params
            .match_query_tokenizer_override(self.tokenizer_pool.template.as_ref(), fuzziness)
        {
            return collect_query_tokens(text, &mut tokenizer);
        }
        self.analyze_for_search(text)
    }

    fn analyze_for_search(&self, text: &str) -> Tokens {
        let mut tokenizer = PooledTokenizer::new(&self.tokenizer_pool);
        collect_query_tokens(text, tokenizer.get_mut())
    }

    // ------------------------------------------------------------------
    // Flush to Lance inverted index format
    // ------------------------------------------------------------------

    /// Export the in-memory FTS index to an `InnerBuilder` ready to be
    /// written to disk.
    ///
    /// Stored documents are kept in insert order and retain their positions in
    /// the forward-written flush data file. `total_rows` is used only to
    /// validate positions.
    /// The `index_version` a flushed segment is committed at, and so also the
    /// column it writes document identities under. A flushed mem-WAL segment
    /// stays in the pre-migration domain, which
    /// [`InvertedIndexPlugin::legacy_index_version`] defines for these params.
    pub(crate) fn flushed_index_version(&self) -> u32 {
        lance_index::scalar::inverted::InvertedIndexPlugin::legacy_index_version(&self.params)
    }

    pub fn to_index_builder(
        &self,
        partition_id: u64,
        total_rows: usize,
    ) -> Result<lance_index::scalar::inverted::builder::InnerBuilder> {
        Self::build_index(
            &self.state.load_full(),
            &self.params,
            partition_id,
            total_rows,
        )
    }

    /// [`Self::to_index_builder`] over one published state, so a flush can run
    /// it on the CPU pool without borrowing the index.
    fn build_index(
        st: &IndexState,
        params: &InvertedIndexParams,
        partition_id: u64,
        total_rows: usize,
    ) -> Result<lance_index::scalar::inverted::builder::InnerBuilder> {
        use lance_index::scalar::inverted::PostingListBuilder;
        use lance_index::scalar::inverted::builder::{InnerBuilder, PositionRecorder};

        #[cfg(test)]
        POSTING_MERGES.with(|count| count.set(count.get() + 1));
        let with_position = params.has_positions();
        let block_size = params.posting_block_size();
        let format_version = params.resolved_format_version();
        let posting_tail_codec = format_version.posting_tail_codec();
        let total_rows_u64 = total_rows as u64;
        // The column follows the version this segment will be committed at, so
        // the two cannot disagree -- `InvertedIndex::load` rejects a segment
        // where they do.
        let identity_column =
            lance_index::scalar::inverted::InvertedIndexPlugin::identity_column_for_version(
                lance_index::scalar::inverted::InvertedIndexPlugin::legacy_index_version(params),
            );

        // Step 1: collect (document key, num_tokens) for every doc across all
        // immutable partitions, the frozen tails and the visible tail.
        let mut all_docs: Vec<(DocumentKey, u32)> = Vec::new();
        for p in st.partitions.iter() {
            for (doc_id, (_, num_tokens)) in p.docs.iter().enumerate() {
                all_docs.push((doc_set_key(&p.docs, doc_id as u32), *num_tokens));
            }
        }
        let view = st.snapshot();
        let tails: Vec<(&TailIndex, Arc<Snapshot>)> = view.tails(true).collect();
        for (_, tail_snap) in &tails {
            for batch in tail_snap.batches.iter().take(tail_snap.visible_count) {
                for document in &batch.documents {
                    all_docs.push((document.key.clone(), document.num_tokens));
                }
            }
        }
        if all_docs.is_empty() {
            return Ok(InnerBuilder::new_with_format_version_and_block_size(
                partition_id,
                with_position,
                Default::default(),
                format_version,
                block_size,
            )
            .with_identity_column(identity_column));
        }

        // Step 2: assign doc_ids in ascending insert-position order while
        // preserving each document's position in the forward-written data file.
        let mut entries: Vec<(DocumentKey, u32)> = Vec::with_capacity(all_docs.len());
        for (key, num_tokens) in &all_docs {
            if key.row_position >= total_rows_u64 {
                return Err(Error::io(format!(
                    "FTS flush: row position {} >= total_rows {}",
                    key.row_position, total_rows
                )));
            }
            entries.push((key.clone(), *num_tokens));
        }
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        let mut docs = DocSet::default();
        let mut original_to_doc_id: HashMap<DocumentKey, u32> =
            HashMap::with_capacity(entries.len());
        for (key, num_tokens) in &entries {
            let doc_id = if !key.doc_index.is_empty() {
                docs.append_with_doc_index(key.row_position, *num_tokens, &key.doc_index)?
            } else {
                docs.append(key.row_position, *num_tokens)
            };
            original_to_doc_id.insert(key.clone(), doc_id);
        }

        // Step 3: merge per-term postings across every partition and tail.
        let mut term_postings: HashMap<String, Vec<(u32, u32, Option<Vec<u32>>)>> = HashMap::new();
        for p in st.partitions.iter() {
            for (term_id, term) in p.collect_terms().into_iter().enumerate() {
                let term_id = term_id as u32;
                let bucket = term_postings.entry(term.to_string()).or_default();
                let mut cursor = PostingCursor::new(p, term_id);
                while let Some(local_doc) = cursor.doc() {
                    let key = doc_set_key(&p.docs, local_doc);
                    if let Some(&doc_id) = original_to_doc_id.get(&key) {
                        let pos = if with_position {
                            Some(cursor.positions().to_vec())
                        } else {
                            None
                        };
                        bucket.push((doc_id, cursor.freq(), pos));
                    }
                    cursor.advance();
                }
            }
        }
        for (tail, tail_snap) in &tails {
            for entry in tail.terms.iter() {
                let token: &Arc<str> = entry.key();
                let slice = entry.value().load();
                let bucket = term_postings.entry(token.to_string()).or_default();
                for chunk in slice.chunks() {
                    if chunk.batch_position >= tail_snap.visible_count {
                        continue;
                    }
                    for (i, document_position) in chunk.row_positions.iter().enumerate() {
                        let Some(document) = lookup_document(tail_snap, *document_position) else {
                            continue;
                        };
                        let Some(&doc_id) = original_to_doc_id.get(&document.key) else {
                            continue;
                        };
                        let pos = if with_position {
                            Some(
                                chunk
                                    .positions
                                    .as_ref()
                                    .map(|p| p.doc_positions(i).to_vec())
                                    .unwrap_or_default(),
                            )
                        } else {
                            None
                        };
                        bucket.push((doc_id, chunk.frequencies[i], pos));
                    }
                }
            }
        }

        // Step 4: emit posting lists; tokens in sorted order for determinism.
        let mut sorted_tokens: Vec<String> = term_postings.keys().cloned().collect();
        sorted_tokens.sort_unstable();
        let mut tokens = TokenSet::default();
        let mut posting_lists: Vec<PostingListBuilder> = Vec::with_capacity(sorted_tokens.len());
        for token in sorted_tokens {
            let mut docs_for_term = term_postings.remove(&token).unwrap_or_default();
            if docs_for_term.is_empty() {
                continue;
            }
            docs_for_term.sort_by_key(|(doc_id, _, _)| *doc_id);
            let token_id = tokens.add(token) as usize;
            debug_assert_eq!(token_id, posting_lists.len());
            posting_lists.push(
                PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                    with_position,
                    posting_tail_codec,
                    block_size,
                ),
            );
            let plb = &mut posting_lists[token_id];
            for (doc_id, freq, pos) in docs_for_term {
                let recorder = if with_position {
                    PositionRecorder::Position(pos.unwrap_or_default().into())
                } else {
                    PositionRecorder::Count(freq)
                };
                plb.add(doc_id, recorder);
            }
        }

        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            partition_id,
            with_position,
            Default::default(),
            format_version,
            block_size,
        )
        .with_identity_column(identity_column);
        builder.set_tokens(tokens);
        builder.set_docs(docs);
        builder.set_posting_lists(posting_lists);
        Ok(builder)
    }
}

// ============================================================================
// Internal helpers
// ============================================================================

impl TermSlice {
    fn empty_arc_swap() -> Arc<ArcSwap<Self>> {
        Arc::new(ArcSwap::from(Self::empty()))
    }
}

/// Accumulates one batch's postings for a single term in a flat,
/// allocation-light layout. Tokens are appended directly as they stream out
/// of the tokenizer (`observe`), so there is no intermediate per-document map
/// or per-`(term, doc)` `Vec` — the dominant insert-path allocation cost.
///
/// `row_positions[i]`/`frequencies[i]` describe the i-th document this term
/// appears in (documents are observed in ascending row order, so
/// `row_positions` is sorted). `pos_data` is every position concatenated in
/// document order; document `i`'s slice is delimited by the `frequencies`
/// prefix sum, materialized into a CSR `Positions` at `build`.
struct BatchTermBuilder {
    row_positions: Vec<u64>,
    frequencies: Vec<u32>,
    pos_data: Vec<u32>,
}

impl BatchTermBuilder {
    /// Start a builder seeded with the term's first observed occurrence.
    fn with_first(row_position: u64, position: u32) -> Self {
        Self {
            row_positions: vec![row_position],
            frequencies: vec![1],
            pos_data: vec![position],
        }
    }

    /// Record one token occurrence of this term at `position` in document
    /// `row_position`. Documents must be observed in non-decreasing row order.
    fn observe(&mut self, row_position: u64, position: u32) {
        if self.row_positions.last().copied() != Some(row_position) {
            self.row_positions.push(row_position);
            self.frequencies.push(0);
        }
        *self.frequencies.last_mut().expect("seeded on construction") += 1;
        self.pos_data.push(position);
    }

    /// Move every recorded document position up by `offset`.
    fn shift(&mut self, offset: u64) {
        for row_position in &mut self.row_positions {
            *row_position += offset;
        }
    }

    /// Append `other`'s postings, all of whose documents follow this
    /// builder's last one.
    fn append(&mut self, other: Self) {
        debug_assert!(
            self.row_positions.last() < other.row_positions.first(),
            "runs must be appended in document order"
        );
        self.row_positions.extend(other.row_positions);
        self.frequencies.extend(other.frequencies);
        self.pos_data.extend(other.pos_data);
    }

    /// Freeze the accumulated postings into a `TermChunk`. Positions are stored
    /// only when `with_position` (the column's FTS index config) is set — the
    /// same contract as the on-disk format and Lucene's
    /// `DOCS_AND_FREQS_AND_POSITIONS` vs `DOCS_AND_FREQS`. Without positions,
    /// term/BM25 search works but phrase search is unsupported.
    fn build(self, batch_position: usize, with_position: bool) -> Arc<TermChunk> {
        let positions = with_position.then(|| {
            // CSR offsets are the frequency prefix sum.
            let mut offsets = Vec::with_capacity(self.frequencies.len() + 1);
            offsets.push(0u32);
            let mut acc = 0u32;
            for &f in &self.frequencies {
                acc += f;
                offsets.push(acc);
            }
            Positions {
                offsets,
                data: self.pos_data,
            }
        });
        let max_freq = self.frequencies.iter().copied().max().unwrap_or(0);
        Arc::new(TermChunk {
            batch_position,
            row_positions: self.row_positions,
            frequencies: self.frequencies,
            max_freq,
            positions,
        })
    }
}

/// One tokenized run of consecutive documents from a single batch. Postings
/// carry run-local document positions (`0..documents.len()`) until
/// [`TokenizedRun::concat`] places the run at its tail position.
struct TokenizedRun {
    term_builders: FxHashMap<Arc<str>, BatchTermBuilder>,
    documents: Vec<DocumentMetadata>,
    total_tokens: u64,
}

impl TokenizedRun {
    /// Concatenate one batch's runs, in document order, starting at tail
    /// document position `document_position_start`. Each run's positions are
    /// shifted past every earlier run's documents, so every term's postings
    /// remain sorted and match a serial pass over the same documents.
    fn concat(runs: Vec<Self>, document_position_start: u64) -> Self {
        let mut runs = runs.into_iter();
        let Some(mut merged) = runs.next() else {
            return Self {
                term_builders: FxHashMap::default(),
                documents: Vec::new(),
                total_tokens: 0,
            };
        };
        if document_position_start != 0 {
            for builder in merged.term_builders.values_mut() {
                builder.shift(document_position_start);
            }
        }
        let mut offset = document_position_start + merged.documents.len() as u64;
        for run in runs {
            // A run with no retained documents has no postings either: only
            // documents that produced tokens (or, at list-element granularity,
            // every document) are retained, and only tokens make postings.
            if run.documents.is_empty() {
                continue;
            }
            for (term, mut builder) in run.term_builders {
                builder.shift(offset);
                match merged.term_builders.entry(term) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        entry.into_mut().append(builder)
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(builder);
                    }
                }
            }
            offset += run.documents.len() as u64;
            merged.documents.extend(run.documents);
            merged.total_tokens += run.total_tokens;
        }
        merged
    }
}

/// Tokenize `documents` (consecutive documents of one batch whose row `n` is
/// at `row_offset + n`) into a run with run-local document positions. Mirrors
/// the unfiltered arm of [`FtsMemIndex::insert_batch_with_keys`].
fn tokenize_run(
    documents: &mut [FtsDocument],
    row_offset: u64,
    tokenizer: &mut dyn LanceTokenizer,
    preserve_zero_token_documents: bool,
) -> Result<TokenizedRun> {
    let mut run = TokenizedRun {
        term_builders: FxHashMap::default(),
        documents: Vec::with_capacity(documents.len()),
        total_tokens: 0,
    };
    for document in documents {
        let row_position = row_offset
            .checked_add(document.row_index as u64)
            .ok_or_else(|| Error::invalid_input("MemWAL FTS row position overflow"))?;
        let document_position = run.documents.len() as u64;
        let num_tokens = index_text(
            &document.text,
            document_position,
            tokenizer,
            &mut run.term_builders,
        )?;
        if preserve_zero_token_documents || num_tokens > 0 {
            run.documents.push(DocumentMetadata {
                key: DocumentKey {
                    row_position,
                    doc_index: std::mem::take(&mut document.doc_index),
                },
                num_tokens,
            });
            run.total_tokens += num_tokens as u64;
        }
    }
    Ok(run)
}

fn index_text(
    text: &str,
    document_position: u64,
    tokenizer: &mut dyn LanceTokenizer,
    term_builders: &mut FxHashMap<Arc<str>, BatchTermBuilder>,
) -> Result<u32> {
    index_text_with_predicate(text, document_position, tokenizer, term_builders, |_| true)
        .map(|(num_tokens, _)| num_tokens)
}

fn index_text_filtered(
    text: &str,
    document_position: u64,
    tokenizer: &mut dyn LanceTokenizer,
    term_builders: &mut FxHashMap<Arc<str>, BatchTermBuilder>,
    allowed_terms: &FxHashSet<String>,
) -> Result<(u32, bool)> {
    index_text_with_predicate(text, document_position, tokenizer, term_builders, |term| {
        allowed_terms.contains(term)
    })
}

#[inline]
fn index_text_with_predicate(
    text: &str,
    document_position: u64,
    tokenizer: &mut dyn LanceTokenizer,
    term_builders: &mut FxHashMap<Arc<str>, BatchTermBuilder>,
    mut retain_term: impl FnMut(&str) -> bool,
) -> Result<(u32, bool)> {
    let discount_overlaps = tokenizer.discount_overlaps();
    let mut stream = tokenizer.token_stream_for_doc(text);
    let mut num_tokens = 0u32;
    let mut last_position = None;
    let mut retained_term = false;
    while let Some(token) = stream.next() {
        let position = u32::try_from(token.position).map_err(|_| {
            Error::invalid_input(format!(
                "token position overflow for document_position={document_position}: token_position={}",
                token.position
            ))
        })?;
        let term = token.text.as_str();
        if retain_term(term) {
            retained_term = true;
            if let Some(builder) = term_builders.get_mut(term) {
                builder.observe(document_position, position);
            } else {
                term_builders.insert(
                    Arc::<str>::from(term),
                    BatchTermBuilder::with_first(document_position, position),
                );
            }
        }
        if !discount_overlaps || last_position != Some(token.position) {
            num_tokens = num_tokens.checked_add(1).ok_or_else(|| {
                Error::invalid_input(format!(
                    "document length overflow for document_position={document_position}"
                ))
            })?;
        }
        last_position = Some(token.position);
    }
    Ok((num_tokens, retained_term))
}

fn has_visible_chunk(slice: &TermSlice, visible_count: usize) -> bool {
    slice.chunks().any(|c| c.batch_position < visible_count)
}

fn lookup_document(snap: &Snapshot, document_position: u64) -> Option<DocumentMetadata> {
    snap.batches
        .iter()
        .find_map(|batch| batch.document(document_position).cloned())
}

fn lookup_dl(snap: &Snapshot, document_position: u64) -> Option<u32> {
    lookup_document(snap, document_position).map(|document| document.num_tokens)
}

fn find_doc_in_chunks(
    chunks: &[Arc<TermChunk>],
    document_position: u64,
) -> Option<(&Arc<TermChunk>, usize)> {
    for chunk in chunks {
        if let Ok(idx) = chunk.row_positions.binary_search(&document_position) {
            return Some((chunk, idx));
        }
    }
    None
}

/// Build a corpus-wide BM25 scorer for the (deduplicated) query tokens. A
/// single scorer makes partition-WAND scores and tail-scan scores directly
/// comparable. The corpus stats span exactly what the caller searches through
/// `view`: the partitions and frozen tails always, plus the live tail when
/// `include_tail` is set, read through the snapshot `view` pinned, so the stats
/// and the scanned postings stay mutually consistent.
fn build_scorer(view: &IndexSnapshot<'_>, tokens: &[String], include_tail: bool) -> MemBM25Scorer {
    let st = view.state;
    let tails: Vec<(&TailIndex, Arc<Snapshot>)> = view.tails(include_tail).collect();
    let (mut total_tokens, mut num_docs) = (0, 0);
    for (_, snap) in &tails {
        total_tokens += snap.cumulative_total_tokens;
        num_docs += snap.cumulative_doc_count as usize;
    }
    for p in st.partitions.iter() {
        total_tokens += p.total_tokens();
        num_docs += p.doc_count();
    }
    let mut token_docs: HashMap<String, usize> = HashMap::new();
    for token in tokens {
        if token_docs.contains_key(token) {
            continue;
        }
        let mut df: usize = tails
            .iter()
            .map(|(tail, snap)| tail_token_df(&tail.terms, token, snap.visible_count))
            .sum();
        for p in st.partitions.iter() {
            df += p.token_df(token);
        }
        token_docs.insert(token.clone(), df);
    }
    MemBM25Scorer::new(total_tokens, num_docs, token_docs)
}

/// Number of visible tail docs containing `token`.
fn tail_token_df(
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    token: &str,
    visible_count: usize,
) -> usize {
    match terms.get(token) {
        Some(e) => e
            .value()
            .load()
            .chunks()
            .filter(|c| c.batch_position < visible_count)
            .map(|c| c.doc_count())
            .sum(),
        None => 0,
    }
}

/// Score `tokens` against the visible tail, summing each token's BM25
/// contribution per document. Uses the shared corpus-wide `scorer`.
///
/// `retain_zero_weight_matches` is reserved for query-local residual postings
/// scored with committed-index statistics. A term absent from the committed
/// corpus has zero BM25 weight, but its fresh matching rows must remain visible
/// to compound membership and MUST_NOT evaluation.
fn score_terms(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    tokens: &[String],
    operator: Operator,
    scorer: &MemBM25Scorer,
    theta: f32,
    retain_zero_weight_matches: bool,
) -> Vec<FtsEntry> {
    // Per-token tail data + its score upper bound (max freq over visible chunks,
    // scored at the most generous doc length of 1). If even the sum of those
    // bounds cannot beat the current top-k threshold, no tail doc can enter the
    // results, so skip the whole tail scan. Sound: `doc_weight` is monotone.
    let mut tail_ub = 0.0f32;
    let mut tail_terms: Vec<(f32, Arc<TermSlice>)> = Vec::with_capacity(tokens.len());
    for token in tokens {
        let Some(entry) = terms.get(token.as_str()) else {
            if operator == Operator::And {
                return Vec::new();
            }
            continue;
        };
        let qw = scorer.query_weight(token);
        if qw == 0.0 && !retain_zero_weight_matches {
            continue;
        }
        let slice = entry.value().load_full();
        let max_freq = slice
            .chunks()
            .filter(|c| c.batch_position < snap.visible_count)
            .map(|c| c.max_freq)
            .max()
            .unwrap_or(0);
        if qw != 0.0 {
            tail_ub += qw * scorer.doc_weight(max_freq, 1);
        }
        tail_terms.push((qw, slice));
    }
    if tail_ub <= theta {
        return Vec::new();
    }
    let mut doc_scores: HashMap<u64, f32> = HashMap::new();
    let mut doc_hits: Option<HashMap<u64, u32>> = (operator == Operator::And).then(HashMap::new);
    for (qw, slice) in tail_terms {
        for chunk in slice.chunks() {
            if chunk.batch_position >= snap.visible_count {
                continue;
            }
            let Some(meta) = snap.batch_for(chunk.batch_position) else {
                continue;
            };
            for (i, &document_position) in chunk.row_positions.iter().enumerate() {
                let score = if qw == 0.0 {
                    0.0
                } else {
                    let dl = meta.dl(document_position).unwrap_or(1);
                    qw * scorer.doc_weight(chunk.frequencies[i], dl)
                };
                *doc_scores.entry(document_position).or_default() += score;
                if let Some(doc_hits) = &mut doc_hits {
                    *doc_hits.entry(document_position).or_default() += 1;
                }
            }
        }
    }
    doc_scores
        .into_iter()
        .filter(|(document_position, _)| {
            operator == Operator::Or
                || doc_hits
                    .as_ref()
                    .and_then(|doc_hits| doc_hits.get(document_position))
                    .is_some_and(|hits| *hits >= tokens.len() as u32)
        })
        .filter_map(|(document_position, score)| {
            lookup_document(snap, document_position).map(|document| FtsEntry {
                row_position: document.key.row_position,
                doc_index: public_doc_index(&document.key.doc_index),
                score,
            })
        })
        .collect()
}

/// Phrase-search the visible tail. Callers shortcut the single-token case, so
/// `tokens.len() >= 2` here. Scored with the shared corpus-wide `scorer`.
fn phrase_search_tail(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    tokens: &[String],
    query_groups: &[QueryPositionGroup],
    slop: u32,
    scorer: &MemBM25Scorer,
) -> Vec<FtsEntry> {
    // Gather visible chunks per query token; any missing token => no match.
    let mut per_token_chunks: Vec<Vec<Arc<TermChunk>>> = Vec::with_capacity(tokens.len());
    for tok in tokens {
        match terms.get(tok.as_str()) {
            Some(entry) => {
                let slice = entry.value().load_full();
                let visible: Vec<Arc<TermChunk>> = slice
                    .chunks()
                    .filter(|c| c.batch_position < snap.visible_count)
                    .cloned()
                    .collect();
                if visible.is_empty() {
                    return Vec::new();
                }
                per_token_chunks.push(visible);
            }
            None => return Vec::new(),
        }
    }
    // Constant per token; resolved once instead of once per matched document.
    let query_weights: Vec<f32> = tokens.iter().map(|tok| scorer.query_weight(tok)).collect();
    // Drive the intersection from the rarest token to bound work.
    let smallest_idx = (0..per_token_chunks.len())
        .min_by_key(|&i| {
            per_token_chunks[i]
                .iter()
                .map(|c| c.doc_count())
                .sum::<usize>()
        })
        .unwrap();

    let mut results = Vec::new();
    for chunk in &per_token_chunks[smallest_idx] {
        for (doc_idx, &document_position) in chunk.row_positions.iter().enumerate() {
            let Some(pos) = chunk
                .positions
                .as_ref()
                .map(|p| p.doc_positions(doc_idx).to_vec())
            else {
                continue;
            };
            let mut all_positions: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
            all_positions[smallest_idx] = pos;
            let mut frequencies = vec![0u32; tokens.len()];
            frequencies[smallest_idx] = chunk.frequencies[doc_idx];
            let mut all_present = true;
            for (ti, chunks) in per_token_chunks.iter().enumerate() {
                if ti == smallest_idx {
                    continue;
                }
                match find_doc_in_chunks(chunks, document_position) {
                    Some((c, other_idx)) => {
                        frequencies[ti] = c.frequencies[other_idx];
                        all_positions[ti] = c
                            .positions
                            .as_ref()
                            .map(|p| p.doc_positions(other_idx).to_vec())
                            .unwrap_or_default();
                    }
                    None => {
                        all_present = false;
                        break;
                    }
                }
            }
            if !all_present || !phrase_matches(&all_positions, query_groups, slop) {
                continue;
            }
            let dl = lookup_dl(snap, document_position).unwrap_or(1);
            let score: f32 = query_weights
                .iter()
                .zip(&frequencies)
                .map(|(&qw, &f)| qw * scorer.doc_weight(f, dl))
                .sum();
            if let Some(document) = lookup_document(snap, document_position) {
                results.push(FtsEntry {
                    row_position: document.key.row_position,
                    doc_index: public_doc_index(&document.key.doc_index),
                    score,
                });
            }
        }
    }
    results
}

#[derive(Default, Clone)]
struct PhraseGroupDoc {
    positions: Vec<u32>,
    score: f32,
}

struct PhraseCandidate {
    positions_by_group: Vec<Vec<u32>>,
    score: f32,
}

fn merge_phrase_group<K>(
    candidates: &mut Option<HashMap<K, PhraseCandidate>>,
    group_idx: usize,
    group_count: usize,
    group_docs: HashMap<K, PhraseGroupDoc>,
) -> bool
where
    K: Eq + std::hash::Hash,
{
    let Some(current) = candidates.as_mut() else {
        *candidates = Some(
            group_docs
                .into_iter()
                .map(|(doc, group_doc)| {
                    let mut positions_by_group = vec![Vec::new(); group_count];
                    positions_by_group[group_idx] = group_doc.positions;
                    (
                        doc,
                        PhraseCandidate {
                            positions_by_group,
                            score: group_doc.score,
                        },
                    )
                })
                .collect(),
        );
        return true;
    };

    current.retain(|doc, candidate| {
        if let Some(group_doc) = group_docs.get(doc) {
            candidate.positions_by_group[group_idx] = group_doc.positions.clone();
            candidate.score += group_doc.score;
            true
        } else {
            false
        }
    });
    !current.is_empty()
}

fn phrase_search_tail_groups(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    groups: &[QueryPositionGroup],
    slop: u32,
    scorer: &MemBM25Scorer,
) -> Vec<FtsEntry> {
    let mut candidates: Option<HashMap<DocumentKey, PhraseCandidate>> = None;
    for (group_idx, group) in groups.iter().enumerate() {
        let group_docs = tail_phrase_group_docs(snap, terms, &group.tokens, scorer);
        if group_docs.is_empty()
            || !merge_phrase_group(&mut candidates, group_idx, groups.len(), group_docs)
        {
            return Vec::new();
        }
    }

    candidates
        .unwrap_or_default()
        .into_iter()
        .filter(|(_, candidate)| phrase_matches(&candidate.positions_by_group, groups, slop))
        .map(|(key, candidate)| FtsEntry {
            row_position: key.row_position,
            doc_index: public_doc_index(&key.doc_index),
            score: candidate.score,
        })
        .collect()
}

fn tail_phrase_group_docs(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    group: &[String],
    scorer: &MemBM25Scorer,
) -> HashMap<DocumentKey, PhraseGroupDoc> {
    let mut docs: HashMap<DocumentKey, PhraseGroupDoc> = HashMap::new();
    for token in group {
        let Some(entry) = terms.get(token.as_str()) else {
            continue;
        };
        let qw = scorer.query_weight(token);
        let slice = entry.value().load_full();
        for chunk in slice.chunks() {
            if chunk.batch_position >= snap.visible_count {
                continue;
            }
            let Some(meta) = snap.batch_for(chunk.batch_position) else {
                continue;
            };
            let Some(positions) = &chunk.positions else {
                continue;
            };
            for (i, &document_position) in chunk.row_positions.iter().enumerate() {
                let Some(document) = meta.document(document_position) else {
                    continue;
                };
                let entry = docs.entry(document.key.clone()).or_default();
                entry
                    .positions
                    .extend_from_slice(positions.doc_positions(i));
                let dl = document.num_tokens;
                entry.score += qw * scorer.doc_weight(chunk.frequencies[i], dl);
            }
        }
    }
    for doc in docs.values_mut() {
        doc.positions.sort_unstable();
        doc.positions.dedup();
    }
    docs
}

fn phrase_matches<T: AsRef<[u32]>>(
    positions: &[T],
    query_groups: &[QueryPositionGroup],
    slop: u32,
) -> bool {
    debug_assert_eq!(
        positions.len(),
        query_groups.len(),
        "each query group must have one document position list"
    );
    if positions.is_empty() {
        return false;
    }
    for &first_pos in positions[0].as_ref() {
        if phrase_from_position(positions, query_groups, first_pos, slop) {
            return true;
        }
    }
    false
}

fn phrase_from_position<T: AsRef<[u32]>>(
    positions: &[T],
    query_groups: &[QueryPositionGroup],
    first_pos: u32,
    slop: u32,
) -> bool {
    let mut expected = first_pos;
    for (idx, token_positions) in positions.iter().enumerate().skip(1) {
        // Query filters remove tokens without collapsing their positions.
        let Some(query_delta) = query_groups[idx]
            .position
            .checked_sub(query_groups[idx - 1].position)
        else {
            return false;
        };
        let min = u64::from(expected) + u64::from(query_delta);
        let max = min + u64::from(slop);
        match token_positions
            .as_ref()
            .iter()
            .filter(|&&p| u64::from(p) >= min && u64::from(p) <= max)
            .min()
        {
            Some(&p) => expected = p,
            None => return false,
        }
    }
    true
}

/// Loosen `anchor` by `factor`, in the direction that admits *more* results
/// whatever the sign.
///
/// For a non-negative anchor this is exactly `anchor * factor`, the form this
/// has always used — `|x| == x` there, so `anchor - (1 - f) * anchor == anchor *
/// f`. The two only diverge once scores can be negative, which a boost query's
/// `positive - negative_boost * negative` makes reachable: multiplying a
/// negative anchor by a factor below one moves the threshold *up*, tightening
/// the filter rather than loosening it, and can then discard the entire top-k.
fn relaxed_score_threshold(anchor: f32, factor: f32) -> f32 {
    anchor - (1.0 - factor) * anchor.abs()
}

/// Evaluate a query tree, combining its clauses over leaves scored by
/// `eval_leaf`.
///
/// The clause algebra is the contract the committed compound scorer applies:
/// MUST intersects and sums (`RequiredConjunctionScorer`), SHOULD sums into the
/// surviving set (`DisjunctionScore::Sum`), MUST_NOT excludes, a boost
/// subtracts `negative_boost * negative_score`, and a multi-match keeps each
/// document's best child (`DisjunctionScore::Max`). It is the same whether the
/// leaves all come from one index or from one index per column — only
/// `eval_leaf` differs.
fn combine_compound<F>(expr: &FtsQueryExpr, eval_leaf: &F) -> Vec<FtsEntry>
where
    F: Fn(&FtsQueryExpr) -> Vec<FtsEntry>,
{
    match expr {
        FtsQueryExpr::Boolean {
            must,
            should,
            must_not,
        } => combine_boolean(must, should, must_not, eval_leaf),
        FtsQueryExpr::Boost {
            positive,
            negative,
            negative_boost,
        } => combine_boost(positive, negative.as_deref(), *negative_boost, eval_leaf),
        FtsQueryExpr::MultiMatch { children } => combine_multi_match(children, eval_leaf),
        leaf => eval_leaf(leaf),
    }
}

fn combine_multi_match<F>(children: &[FtsQueryExpr], eval_leaf: &F) -> Vec<FtsEntry>
where
    F: Fn(&FtsQueryExpr) -> Vec<FtsEntry>,
{
    // A document matching several children is in several result sets and
    // comes back once, at the highest of its scores.
    let mut best: HashMap<DocumentKey, f32> = HashMap::new();
    for child in children {
        for entry in combine_compound(child, eval_leaf) {
            best.entry(entry.key())
                .and_modify(|score| *score = score.max(entry.score))
                .or_insert(entry.score);
        }
    }
    best.into_iter()
        .map(|(key, score)| FtsEntry {
            row_position: key.row_position,
            doc_index: public_doc_index(&key.doc_index),
            score,
        })
        .collect()
}

fn combine_boost<F>(
    positive: &FtsQueryExpr,
    negative: Option<&FtsQueryExpr>,
    negative_boost: f32,
    eval_leaf: &F,
) -> Vec<FtsEntry>
where
    F: Fn(&FtsQueryExpr) -> Vec<FtsEntry>,
{
    let mut results = combine_compound(positive, eval_leaf);
    let Some(neg) = negative else {
        return results;
    };
    let negative_results = combine_compound(neg, eval_leaf);
    // Subtractive, matching the compound scorer's contract exactly:
    // `positive - negative_boost * negative_score` for a document the
    // negative clause also matches, `positive` otherwise
    // (`BoostScorer::score`). The negative *score* is needed, not just
    // membership, which is why this keeps a map rather than a set.
    //
    // Scores may go negative; only non-finite values are an error upstream
    // (`checked_score`), so nothing is clamped here.
    let negative_scores: HashMap<DocumentKey, f32> = negative_results
        .iter()
        .map(|entry| (entry.key(), entry.score))
        .collect();
    for entry in &mut results {
        if let Some(negative) = negative_scores.get(&entry.key()) {
            entry.score -= negative_boost * negative;
        }
    }
    results
}

fn combine_boolean<F>(
    must: &[FtsQueryExpr],
    should: &[FtsQueryExpr],
    must_not: &[FtsQueryExpr],
    eval_leaf: &F,
) -> Vec<FtsEntry>
where
    F: Fn(&FtsQueryExpr) -> Vec<FtsEntry>,
{
    let excluded: HashSet<DocumentKey> = must_not
        .iter()
        .flat_map(|q| combine_compound(q, eval_leaf))
        .map(|entry| entry.key())
        .collect();

    let mut result_map: HashMap<DocumentKey, f32> = if must.is_empty() {
        let mut map: HashMap<DocumentKey, f32> = HashMap::new();
        for q in should {
            for entry in combine_compound(q, eval_leaf) {
                *map.entry(entry.key()).or_default() += entry.score;
            }
        }
        map
    } else {
        let first_results = combine_compound(&must[0], eval_leaf);
        let mut map: HashMap<DocumentKey, f32> = first_results
            .into_iter()
            .map(|entry| (entry.key(), entry.score))
            .collect();
        for q in must.iter().skip(1) {
            let results = combine_compound(q, eval_leaf);
            let result_set: HashMap<DocumentKey, f32> = results
                .into_iter()
                .map(|entry| (entry.key(), entry.score))
                .collect();
            map = map
                .into_iter()
                .filter_map(|(pos, score)| result_set.get(&pos).map(|s| (pos, score + s)))
                .collect();
        }
        for q in should {
            for entry in combine_compound(q, eval_leaf) {
                if let Some(score) = map.get_mut(&entry.key()) {
                    *score += entry.score;
                }
            }
        }
        map
    };

    for pos in &excluded {
        result_map.remove(pos);
    }

    result_map
        .into_iter()
        .map(|(key, score)| FtsEntry {
            row_position: key.row_position,
            doc_index: public_doc_index(&key.doc_index),
            score,
        })
        .collect()
}

/// Evaluate a tree whose leaves may name different columns: `eval_leaf`
/// answers each leaf from the index on its column, and the first error it
/// returns fails the search.
pub fn search_cross_column<F>(expr: &FtsQueryExpr, eval_leaf: F) -> Result<Vec<FtsEntry>>
where
    F: Fn(&str, &FtsQueryExpr) -> Result<Vec<FtsEntry>>,
{
    if expr.has_unbound_leaf() {
        return Err(Error::invalid_input(
            "cross-column full-text search needs every leaf bound to a column".to_string(),
        ));
    }
    let failure: std::cell::RefCell<Option<Error>> = std::cell::RefCell::new(None);
    let combined = combine_compound(expr, &|leaf| {
        let Some(column) = leaf.column() else {
            debug_assert!(false, "every leaf was checked to be bound");
            return Vec::new();
        };
        eval_leaf(column, leaf).unwrap_or_else(|error| {
            failure.borrow_mut().get_or_insert(error);
            Vec::new()
        })
    });
    match failure.into_inner() {
        Some(error) => Err(error),
        None => Ok(combined),
    }
}

fn apply_boost(results: &mut [FtsEntry], boost: f32) {
    if boost == 1.0 {
        return;
    }
    for r in results.iter_mut() {
        r.score *= boost;
    }
}

// ============================================================================
// Immutable partition (compressed posting storage)
// ============================================================================

/// Docs per posting block. Blocks bound WAND skip granularity and carry the
/// per-block score bound; a block's payload is self-delimiting.
const POSTING_BLOCK: usize = 128;

/// Number of docs in block `b` (0-based within a term) of a `doc_count`-long
/// posting list.
fn block_len(doc_count: u32, b: u32) -> usize {
    (doc_count as usize - b as usize * POSTING_BLOCK).min(POSTING_BLOCK)
}

/// Append `v` as an unsigned LEB128 varint.
fn put_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

/// Read an unsigned LEB128 varint from `buf` at `*pos`, advancing `*pos`.
fn read_varint(buf: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = buf[*pos];
        *pos += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    v
}

/// Bit width needed to represent `v` (0 for `v == 0`).
fn bit_width(v: u32) -> u8 {
    (32 - v.leading_zeros()) as u8
}

/// Pack `values` (each `< 2^width`) into `buf` as little-endian `width`-bit
/// fields. `width == 0` writes nothing.
fn bitpack_put(buf: &mut Vec<u8>, values: &[u32], width: u8) {
    if width == 0 {
        return;
    }
    let mut acc: u64 = 0;
    let mut bits: u32 = 0;
    for &v in values {
        acc |= (v as u64) << bits;
        bits += width as u32;
        while bits >= 8 {
            buf.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        buf.push(acc as u8);
    }
}

/// Unpack `n` little-endian `width`-bit values starting at `buf[start]`,
/// appending them to `out`.
fn bitpack_get(buf: &[u8], start: usize, n: usize, width: u8, out: &mut Vec<u32>) {
    if width == 0 {
        out.resize(out.len() + n, 0);
        return;
    }
    let mask: u64 = if width >= 32 {
        u32::MAX as u64
    } else {
        (1u64 << width) - 1
    };
    let mut acc: u64 = 0;
    let mut bits: u32 = 0;
    let mut byte = start;
    for _ in 0..n {
        while bits < width as u32 {
            acc |= (buf[byte] as u64) << bits;
            byte += 1;
            bits += 8;
        }
        out.push((acc & mask) as u32);
        acc >>= width;
        bits -= width as u32;
    }
}

/// Number of bytes a width-`width` bit-packed block of `n` values occupies.
/// Identical for the scalar and `BitPacker4x` codecs.
fn bitpack_len(n: usize, width: u8) -> usize {
    (n * width as usize).div_ceil(8)
}

/// Bit-pack `values` into `buf`: SIMD `BitPacker4x` for a full 128-element
/// block (the common-term hot path), scalar `bitpack_put` for a shorter
/// final block.
fn pack_block(bp: &BitPacker4x, buf: &mut Vec<u8>, values: &[u32], width: u8) {
    if values.len() == POSTING_BLOCK && width > 0 {
        let mut input = [0u32; POSTING_BLOCK];
        input.copy_from_slice(values);
        let mut out = [0u8; POSTING_BLOCK * 4];
        let n = bp.compress(&input, &mut out, width);
        buf.extend_from_slice(&out[..n]);
    } else {
        bitpack_put(buf, values, width);
    }
}

/// Unpack `n` values of `width` bits from `buf[start..]` into `out` (cleared
/// first) — SIMD for a full 128-element block, scalar otherwise.
fn unpack_block(
    bp: &BitPacker4x,
    buf: &[u8],
    start: usize,
    n: usize,
    width: u8,
    out: &mut Vec<u32>,
) {
    out.clear();
    if n == POSTING_BLOCK && width > 0 {
        let mut decoded = [0u32; POSTING_BLOCK];
        let bytes = bitpack_len(POSTING_BLOCK, width);
        bp.decompress(&buf[start..start + bytes], &mut decoded, width);
        out.extend_from_slice(&decoded);
    } else {
        bitpack_get(buf, start, n, width, out);
    }
}

/// Bit width for a block of ascending doc ids encoded as consecutive gaps from
/// `first` (`docs[0] == first`, so the leading gap is 0). This is far smaller
/// than a frame-of-reference width (`bit_width(last - first)`) for dense terms —
/// the width tracks the largest gap, not the block's span.
fn doc_block_width(bp: &BitPacker4x, docs: &[u32], first: u32) -> u8 {
    if docs.len() == POSTING_BLOCK {
        let mut input = [0u32; POSTING_BLOCK];
        input.copy_from_slice(docs);
        bp.num_bits_sorted(first, &input)
    } else {
        let mut prev = first;
        let mut max_gap = 0u32;
        for &d in docs {
            max_gap = max_gap.max(d - prev);
            prev = d;
        }
        bit_width(max_gap)
    }
}

/// Pack ascending doc ids as consecutive gaps from `first`: SIMD
/// `compress_sorted` for a full block, scalar gaps otherwise.
fn pack_doc_block(bp: &BitPacker4x, buf: &mut Vec<u8>, docs: &[u32], first: u32, width: u8) {
    if docs.len() == POSTING_BLOCK && width > 0 {
        let mut input = [0u32; POSTING_BLOCK];
        input.copy_from_slice(docs);
        let mut out = [0u8; POSTING_BLOCK * 4];
        let n = bp.compress_sorted(first, &input, &mut out, width);
        buf.extend_from_slice(&out[..n]);
    } else {
        let mut gaps: Vec<u32> = Vec::with_capacity(docs.len());
        let mut prev = first;
        for &d in docs {
            gaps.push(d - prev);
            prev = d;
        }
        bitpack_put(buf, &gaps, width);
    }
}

/// Inverse of `pack_doc_block`: reconstruct ascending doc ids into `out`.
fn unpack_doc_block(
    bp: &BitPacker4x,
    buf: &[u8],
    start: usize,
    n: usize,
    width: u8,
    first: u32,
    out: &mut Vec<u32>,
) {
    out.clear();
    if n == POSTING_BLOCK && width > 0 {
        let mut decoded = [0u32; POSTING_BLOCK];
        let bytes = bitpack_len(POSTING_BLOCK, width);
        bp.decompress_sorted(first, &buf[start..start + bytes], &mut decoded, width);
        out.extend_from_slice(&decoded);
    } else {
        bitpack_get(buf, start, n, width, out); // gaps
        let mut acc = first;
        for g in out.iter_mut() {
            acc += *g;
            *g = acc;
        }
    }
}

/// Random-access read of `n` width-`width` values at logical index `s` from a
/// bit-packed stream whose first value starts at byte `base` of `buf`. Used to
/// decode one document's positions without touching the rest of the block.
fn bitpack_read_at(buf: &[u8], base: usize, s: usize, n: usize, width: u8, out: &mut Vec<u32>) {
    if n == 0 {
        return;
    }
    if width == 0 {
        out.resize(out.len() + n, 0);
        return;
    }
    let w = width as u32;
    let mask: u64 = if w >= 32 {
        u32::MAX as u64
    } else {
        (1u64 << w) - 1
    };
    let start_bit = s * width as usize;
    let mut byte = base + start_bit / 8;
    let skip = (start_bit % 8) as u32;
    let mut acc = (buf[byte] as u64) >> skip;
    let mut bits = 8 - skip;
    byte += 1;
    for _ in 0..n {
        while bits < w {
            acc |= (buf[byte] as u64) << bits;
            byte += 1;
            bits += 8;
        }
        out.push((acc & mask) as u32);
        acc >>= w;
        bits -= w;
    }
}

/// Per-128-doc-block metadata — enough to skip and score-bound a block
/// without decoding its payload.
/// One block's metadata, parsed on demand from the varint `block_bytes` stream
/// by [`BlockReader`]. `df_offset`/`pos_offset`/`n` are reconstructed by the
/// reader (the doc/freq offset is derived from per-block widths; the position
/// offset accumulates the stored per-block byte length), so they are not stored.
#[derive(Clone, Copy)]
struct BlockMeta<'a> {
    /// first / last doc id in the block (block doc ids are ascending).
    first_doc: u32,
    last_doc: u32,
    /// start offset of the block's doc/freq payload in `doc_freq_data`.
    df_offset: u32,
    /// start offset of the block's position payload in `pos_data`.
    pos_offset: u32,
    /// number of docs in this block.
    n: usize,
    /// bit width of the packed doc-id gaps and freqs.
    doc_width: u8,
    freq_width: u8,
    /// bit width of the packed position deltas.
    pos_width: u8,
    /// Block-local BM25 "impacts": the Pareto `(freq, dl)` frontier of the
    /// block's docs (no doc dominated by another with both higher freq and
    /// shorter length), stored as `impacts_len` varint pairs. Because
    /// `doc_weight` rises with freq and falls with dl, the block's max score is
    /// `max` over this frontier — a tight (exact) bound used to skip
    /// non-competitive blocks (block-max WAND). A loose single `(max_freq,
    /// min_dl)` pair would inflate the bound and defeat skipping.
    impacts: &'a [u8],
    impacts_len: u32,
}

impl BlockMeta<'_> {
    /// Tight block-max BM25 bound: `qw * max_d doc_weight(freq_d, dl_d)` over the
    /// block, evaluated at the Pareto frontier (the only docs that can be the max
    /// for any `avgdl`). Sound: every block doc is dominated by a frontier point.
    fn block_ub(&self, scorer: &MemBM25Scorer, qw: f32) -> f32 {
        let mut pos = 0usize;
        let mut best = 0.0f32;
        for _ in 0..self.impacts_len {
            let freq = read_varint(self.impacts, &mut pos) as u32;
            let dl = read_varint(self.impacts, &mut pos) as u32;
            best = best.max(scorer.doc_weight(freq, dl));
        }
        qw * best
    }
}

/// Per-term locator. The term's per-block metadata lives in the partition's
/// `block_bytes` varint stream starting at `meta_offset`.
#[derive(Clone, Copy)]
struct PostingRef {
    /// byte offset of the term's metadata in `block_bytes`.
    meta_offset: u32,
    /// number of blocks the term spans.
    block_count: u32,
    /// number of docs (postings) for the term.
    doc_count: u32,
}

/// Forward-sequential parser over a term's blocks in `block_bytes`. The cursor
/// only ever moves forward (new -> block 0; advance -> next; skip_to walks
/// forward), so block metadata is parsed on demand instead of being stored as a
/// 32-byte struct per block.
struct BlockReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    doc_count: u32,
    block_count: u32,
    block_idx: u32,
    prev_last_doc: u32,
    df_offset: usize,
    pos_offset: usize,
}

impl<'a> BlockReader<'a> {
    fn new(part: &'a Partition, pref: &PostingRef) -> Self {
        let mut pos = pref.meta_offset as usize;
        let df_offset = read_varint(&part.block_bytes, &mut pos) as usize;
        let pos_offset = read_varint(&part.block_bytes, &mut pos) as usize;
        Self {
            bytes: &part.block_bytes,
            pos,
            doc_count: pref.doc_count,
            block_count: pref.block_count,
            block_idx: 0,
            prev_last_doc: 0,
            df_offset,
            pos_offset,
        }
    }

    /// Parse the next block's metadata (without decoding its payload), advancing
    /// the derived doc/freq and position offsets. `None` once exhausted.
    fn next_meta(&mut self) -> Option<BlockMeta<'a>> {
        if self.block_idx >= self.block_count {
            return None;
        }
        let n = block_len(self.doc_count, self.block_idx);
        let first_field = read_varint(self.bytes, &mut self.pos) as u32;
        let first_doc = if self.block_idx == 0 {
            first_field
        } else {
            self.prev_last_doc + first_field
        };
        let last_doc = first_doc + read_varint(self.bytes, &mut self.pos) as u32;
        let doc_width = self.bytes[self.pos];
        let freq_width = self.bytes[self.pos + 1];
        let pos_width = self.bytes[self.pos + 2];
        self.pos += 3;
        let pos_bytes = read_varint(self.bytes, &mut self.pos) as usize;
        // Pareto `(freq, dl)` frontier: a count followed by that many varint
        // pairs. Capture the pair bytes as a slice and skip past them.
        let impacts_len = read_varint(self.bytes, &mut self.pos) as u32;
        let impacts_start = self.pos;
        for _ in 0..impacts_len {
            read_varint(self.bytes, &mut self.pos);
            read_varint(self.bytes, &mut self.pos);
        }
        let bm = BlockMeta {
            first_doc,
            last_doc,
            df_offset: self.df_offset as u32,
            pos_offset: self.pos_offset as u32,
            n,
            doc_width,
            freq_width,
            pos_width,
            impacts: &self.bytes[impacts_start..self.pos],
            impacts_len,
        };
        self.df_offset += bitpack_len(n, doc_width) + bitpack_len(n, freq_width);
        self.pos_offset += pos_bytes;
        self.prev_last_doc = last_doc;
        self.block_idx += 1;
        Some(bm)
    }
}

/// An immutable, frozen FTS partition. Posting lists are byte-compressed
/// (VByte + delta, 128-doc blocks) into three shared buffers, so per-term
/// overhead is one `PostingRef`. See `compress-fts-partition-memory/DESIGN.md`.
struct Partition {
    /// Term dictionary: a compact FST mapping each term's bytes to its local
    /// term id (0-based, dense, in sorted order). Replaces a sorted
    /// `Box<[Arc<str>]>` searched by binary search; smaller (prefix-shared, no
    /// per-term pointers) with O(term length) lookup.
    term_fst: Map<Vec<u8>>,
    /// per term, indexed by the FST's term id.
    postings: Box<[PostingRef]>,
    /// per-term, per-block metadata as a varint stream (see [`BlockReader`]) —
    /// replaces a 32-byte `BlockMeta` struct per block.
    block_bytes: Box<[u8]>,
    /// VByte(doc-id gaps) then VByte(freqs) for every block, concatenated.
    doc_freq_data: Box<[u8]>,
    /// per doc per block: VByte(count) then VByte(delta positions), concatenated.
    pos_data: Box<[u8]>,
    /// local doc id -> (MemTable row position, token count).
    docs: DocSet,
}

/// Maximum stored `(freq, dl)` impacts per block. The frontier can't exceed the
/// number of distinct freqs in a block, so it is naturally small; beyond this a
/// block falls back to the single loose `(max_freq, min_dl)` point (still a sound
/// bound), capping storage for rare high-freq-variance blocks.
const MAX_BLOCK_IMPACTS: usize = 16;

/// Pareto `(freq, dl)` frontier of a block's docs: the points not dominated by
/// another with both `freq' >= freq` and `dl' <= dl`. Since `doc_weight` rises
/// with freq and falls with dl, the block's max BM25 score for ANY `avgdl` is
/// reached on this frontier — so `max` over it is a tight (exact) block bound.
/// `pairs` is sorted in place.
fn block_impacts(pairs: &mut [(u32, u32)]) -> Vec<(u32, u32)> {
    // dl ascending, then freq descending: sweep keeping a running max freq; a
    // point joins the frontier iff its freq exceeds every point with a
    // smaller-or-equal dl seen so far (each added point has a strictly larger
    // freq, so |frontier| <= distinct freqs).
    pairs.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)));
    let mut frontier: Vec<(u32, u32)> = Vec::new();
    let mut max_f = 0u32;
    for &(f, d) in pairs.iter() {
        if frontier.is_empty() || f > max_f {
            frontier.push((f, d.max(1)));
            max_f = f;
        }
    }
    if frontier.len() > MAX_BLOCK_IMPACTS {
        let max_freq = frontier.iter().map(|&(f, _)| f).max().unwrap_or(0);
        let min_dl = frontier.iter().map(|&(_, d)| d).min().unwrap_or(1).max(1);
        return vec![(max_freq, min_dl)];
    }
    frontier
}

/// Build a partition from `(term, sorted (doc, freq, positions))` entries.
/// Each term's docs must already be sorted ascending by doc id.
fn build_partition(
    mut entries: Vec<(Arc<str>, Vec<(u32, u32, Vec<u32>)>)>,
    docs: DocSet,
) -> Partition {
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let bp = BitPacker4x::new();
    // Terms are inserted in sorted order; the FST value is the dense term id.
    let mut term_builder = fst::MapBuilder::memory();
    let mut postings = Vec::with_capacity(entries.len());
    let mut block_bytes: Vec<u8> = Vec::new();
    let mut doc_freq_data: Vec<u8> = Vec::new();
    let mut pos_data: Vec<u8> = Vec::new();
    for (term, docs_for_term) in entries {
        let doc_count = docs_for_term.len() as u32;
        let meta_offset = block_bytes.len() as u32;
        // Term-level start offsets; per-block doc/freq offsets are derived from
        // widths, position offsets accumulate the stored per-block byte length.
        put_varint(&mut block_bytes, doc_freq_data.len() as u64);
        put_varint(&mut block_bytes, pos_data.len() as u64);
        let mut block_count = 0u32;
        let mut prev_last_doc = 0u32;
        for chunk in docs_for_term.chunks(POSTING_BLOCK) {
            let pos_offset_before = pos_data.len();
            let first_doc = chunk[0].0;
            let last_doc = chunk[chunk.len() - 1].0;
            // doc ids: bit-pack consecutive gaps from `first_doc` (width tracks
            // the largest gap, not the block span — much tighter for dense terms).
            let docs_block: Vec<u32> = chunk.iter().map(|&(d, _, _)| d).collect();
            let doc_width = doc_block_width(&bp, &docs_block, first_doc);
            pack_doc_block(&bp, &mut doc_freq_data, &docs_block, first_doc, doc_width);
            // frequencies: bit-pack at a fixed block width.
            let blk_max_freq = chunk.iter().map(|&(_, f, _)| f).max().unwrap_or(0);
            let freq_width = bit_width(blk_max_freq);
            let freqs: Vec<u32> = chunk.iter().map(|&(_, f, _)| f).collect();
            pack_block(&bp, &mut doc_freq_data, &freqs, freq_width);
            // positions: one bit-packed delta stream for the whole block.
            // A doc's position count equals its frequency, so no count is
            // stored — doc `i`'s slice is found from the freq prefix sum.
            let mut pos_deltas: Vec<u32> = Vec::new();
            let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(chunk.len());
            for &(d, f, ref positions) in chunk {
                let mut prev_p = 0u32;
                for &p in positions {
                    pos_deltas.push(p - prev_p);
                    prev_p = p;
                }
                pairs.push((f, docs.num_tokens(d)));
            }
            let pos_width = bit_width(pos_deltas.iter().copied().max().unwrap_or(0));
            bitpack_put(&mut pos_data, &pos_deltas, pos_width);
            // Emit the block's varint metadata record.
            let first_field = if block_count == 0 {
                first_doc
            } else {
                first_doc - prev_last_doc
            };
            put_varint(&mut block_bytes, first_field as u64);
            put_varint(&mut block_bytes, (last_doc - first_doc) as u64);
            block_bytes.push(doc_width);
            block_bytes.push(freq_width);
            block_bytes.push(pos_width);
            put_varint(
                &mut block_bytes,
                (pos_data.len() - pos_offset_before) as u64,
            );
            // Block-max impacts: the Pareto (freq, dl) frontier, as a count then
            // that many varint pairs (read back by `BlockReader::next_meta`).
            let impacts = block_impacts(&mut pairs);
            put_varint(&mut block_bytes, impacts.len() as u64);
            for (f, d) in impacts {
                put_varint(&mut block_bytes, f as u64);
                put_varint(&mut block_bytes, d as u64);
            }
            prev_last_doc = last_doc;
            block_count += 1;
        }
        let term_id = postings.len() as u64;
        postings.push(PostingRef {
            meta_offset,
            block_count,
            doc_count,
        });
        term_builder
            .insert(term.as_bytes(), term_id)
            .expect("terms inserted in sorted, unique order");
    }
    let term_fst =
        Map::new(term_builder.into_inner().expect("fst build")).expect("valid fst bytes");
    Partition {
        term_fst,
        postings: postings.into_boxed_slice(),
        block_bytes: block_bytes.into_boxed_slice(),
        doc_freq_data: doc_freq_data.into_boxed_slice(),
        pos_data: pos_data.into_boxed_slice(),
        docs,
    }
}

/// Pick a size tier (partitions bucketed by `floor(log2(doc_count))`) holding
/// at least `factor` partitions and return its members to merge. Prefers the
/// smallest such tier, so a merge fuses similarly-sized partitions and total
/// merge work stays amortized (a partition is re-merged only as it climbs
/// tiers). `None` when no tier is over-full.
fn select_merge_group(partitions: &[Arc<Partition>], factor: usize) -> Option<Vec<Arc<Partition>>> {
    let mut buckets: HashMap<u32, Vec<Arc<Partition>>> = HashMap::new();
    for p in partitions {
        let tier = u64::BITS - (p.doc_count().max(1) as u64).leading_zeros();
        buckets.entry(tier).or_default().push(p.clone());
    }
    buckets
        .into_iter()
        .filter(|(_, g)| g.len() >= factor)
        .min_by_key(|(tier, _)| *tier)
        .map(|(_, g)| g)
}

impl Partition {
    fn doc_count(&self) -> usize {
        self.docs.len()
    }

    fn total_tokens(&self) -> u64 {
        self.docs.total_tokens_num()
    }

    fn entry_count(&self) -> usize {
        self.postings.iter().map(|p| p.doc_count as usize).sum()
    }

    /// Local term id of `token`, via the FST term dictionary.
    fn term_id(&self, token: &str) -> Option<u32> {
        self.term_fst.get(token.as_bytes()).map(|v| v as u32)
    }

    fn contains_token(&self, token: &str) -> bool {
        self.term_id(token).is_some()
    }

    /// All terms, indexed by term id (recovered from the FST). Used by the
    /// flush and merge paths; not on the hot search path.
    fn collect_terms(&self) -> Vec<Arc<str>> {
        let mut out: Vec<Arc<str>> = vec![Arc::from(""); self.term_fst.len()];
        let mut stream = self.term_fst.stream();
        while let Some((key, id)) = stream.next() {
            out[id as usize] = Arc::from(std::str::from_utf8(key).expect("utf8 term"));
        }
        out
    }

    /// Number of terms that start with `prefix`. Term ids are dense and follow
    /// term order, so this is the difference between the ids of the first
    /// terms at or after `prefix` and after every term with it, found without
    /// walking the terms in between.
    fn count_terms_with_prefix(&self, prefix: &str) -> usize {
        if prefix.is_empty() {
            return self.term_fst.len();
        }
        let first_id_at_or_after = |key: &[u8]| {
            self.term_fst
                .range()
                .ge(key)
                .into_stream()
                .next()
                .map_or(self.term_fst.len(), |(_, id)| id as usize)
        };
        // A UTF-8 term never contains the byte 0xFF, so every term with the
        // prefix sorts before the prefix followed by 0xFF.
        let mut end = prefix.as_bytes().to_vec();
        end.push(0xFF);
        first_id_at_or_after(&end) - first_id_at_or_after(prefix.as_bytes())
    }

    /// Exact upper bound on a term's BM25 contribution to any doc: the max over
    /// its per-block impact frontiers. Walks block metadata (no payload decode),
    /// so it is cheap relative to scoring; used as the MaxScore lane bound.
    fn term_ub(&self, term_id: u32, scorer: &MemBM25Scorer, qw: f32) -> f32 {
        let pref = self.postings[term_id as usize];
        let mut reader = BlockReader::new(self, &pref);
        let mut ub = 0.0f32;
        while let Some(bm) = reader.next_meta() {
            ub = ub.max(bm.block_ub(scorer, qw));
        }
        ub
    }

    /// Number of docs in this partition containing `token`.
    fn token_df(&self, token: &str) -> usize {
        self.term_id(token)
            .map(|id| self.postings[id as usize].doc_count as usize)
            .unwrap_or(0)
    }

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.term_fst.as_fst().as_bytes().len()
            + self.postings.len() * std::mem::size_of::<PostingRef>()
            + self.block_bytes.len()
            + self.doc_freq_data.len()
            + self.pos_data.len()
            + self.docs.len() * (std::mem::size_of::<u64>() + 2 * std::mem::size_of::<u32>())
    }

    /// Freeze the visible contents of `tail` into a new partition, building the
    /// per-term posting lists on the rayon pool when `parallel`. Returns `None`
    /// if the tail has no visible docs.
    fn from_tail(tail: &TailIndex, parallel: bool) -> Result<Option<Self>> {
        let snap = tail.snapshot();
        if snap.visible_count == 0 {
            return Ok(None);
        }
        // Assign dense local doc ids in row-position order.
        let mut docs = DocSet::default();
        let mut pos_to_doc: HashMap<u64, u32> = HashMap::new();
        for batch in snap.batches.iter().take(snap.visible_count) {
            for (offset, document) in batch.documents.iter().enumerate() {
                let doc_id = if !document.key.doc_index.is_empty() {
                    docs.append_with_doc_index(
                        document.key.row_position,
                        document.num_tokens,
                        &document.key.doc_index,
                    )?
                } else {
                    docs.append(document.key.row_position, document.num_tokens)
                };
                pos_to_doc.insert(batch.document_position_start + offset as u64, doc_id);
            }
        }
        if docs.is_empty() {
            return Ok(None);
        }
        // Snapshot the term slices (a cheap sequential skip-list walk of Arc
        // clones), then build each term's sorted posting list — the per-term
        // work (chunk traversal + sort) dominates the freeze and is independent
        // across terms. `pos_to_doc`/`snap` are shared read-only.
        let term_slices: Vec<(Arc<str>, Arc<TermSlice>)> = tail
            .terms
            .iter()
            .map(|e| (e.key().clone(), e.value().load_full()))
            .collect();
        let term_postings = |(key, slice): (Arc<str>, Arc<TermSlice>)| {
            let mut docs_for_term: Vec<(u32, u32, Vec<u32>)> = Vec::new();
            for chunk in slice.chunks() {
                if chunk.batch_position >= snap.visible_count {
                    continue;
                }
                for (i, rp) in chunk.row_positions.iter().enumerate() {
                    let Some(&doc_id) = pos_to_doc.get(rp) else {
                        continue;
                    };
                    let pos = chunk
                        .positions
                        .as_ref()
                        .map(|p| p.doc_positions(i).to_vec())
                        .unwrap_or_default();
                    docs_for_term.push((doc_id, chunk.frequencies[i], pos));
                }
            }
            if docs_for_term.is_empty() {
                return None;
            }
            docs_for_term.sort_by_key(|(d, _, _)| *d);
            Some((key, docs_for_term))
        };
        let entries: Vec<(Arc<str>, Vec<(u32, u32, Vec<u32>)>)> = if parallel {
            term_slices
                .into_par_iter()
                .filter_map(term_postings)
                .collect()
        } else {
            term_slices.into_iter().filter_map(term_postings).collect()
        };
        Ok(Some(build_partition(entries, docs)))
    }

    /// Merge several partitions into one. Local doc ids are reassigned by
    /// concatenation, which keeps each merged per-term posting list sorted.
    fn merge(parts: &[Arc<Self>]) -> Result<Self> {
        let mut merged: HashMap<Arc<str>, Vec<(u32, u32, Vec<u32>)>> = HashMap::new();
        let mut docs = DocSet::default();
        let mut doc_offset: u32 = 0;
        let coordinate_rank = parts
            .first()
            .map_or(0, |partition| partition.docs.coordinate_rank());
        for p in parts {
            if p.docs.coordinate_rank() != coordinate_rank {
                return Err(Error::index(format!(
                    "cannot merge MemWAL FTS partitions with coordinate ranks {coordinate_rank} and {}",
                    p.docs.coordinate_rank()
                )));
            }
            for (doc_id, (row_position, num_tokens)) in p.docs.iter().enumerate() {
                if coordinate_rank > 0 {
                    docs.append_with_doc_index(
                        *row_position,
                        *num_tokens,
                        &p.docs.doc_index(doc_id as u32),
                    )?;
                } else {
                    docs.append(*row_position, *num_tokens);
                }
            }
            let terms = p.collect_terms();
            for (term_id, term) in terms.into_iter().enumerate() {
                let term_id = term_id as u32;
                let bucket = merged.entry(term).or_default();
                let mut cursor = PostingCursor::new(p, term_id);
                while let Some(doc) = cursor.doc() {
                    let positions = cursor.positions().to_vec();
                    bucket.push((doc + doc_offset, cursor.freq(), positions));
                    cursor.advance();
                }
            }
            doc_offset += p.docs.len() as u32;
        }
        Ok(build_partition(merged.into_iter().collect(), docs))
    }

    /// Exact O(matches) BM25 OR/AND-search of the partition by direct posting
    /// scan. The pruned top-k path is `or_topk_into`; this is the unbounded and
    /// AND path. Scored with `scorer`, so scores match `score_terms`.
    fn search_match(
        &self,
        tokens: &[String],
        operator: Operator,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        // Resolve present query tokens to (local term id, query weight).
        // Repeated query tokens are kept so scores match `score_terms`.
        let mut terms: Vec<(u32, f32)> = Vec::with_capacity(tokens.len());
        let mut all_present = true;
        for token in tokens {
            match self.term_id(token) {
                Some(id) => terms.push((id, scorer.query_weight(token))),
                None => all_present = false,
            }
        }
        if terms.is_empty() || (operator == Operator::And && !all_present) {
            return Vec::new();
        }
        self.scan_match(&terms, operator, tokens.len() as u32, scorer)
    }

    /// Exact direct scan: accumulate every match into flat arrays indexed by
    /// the dense local doc id. Used for unbounded and AND queries.
    fn scan_match(
        &self,
        terms: &[(u32, f32)],
        operator: Operator,
        need: u32,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        let n = self.docs.len();
        let mut scores = vec![0.0f32; n];
        let mut hits = vec![0u32; n];
        for &(id, qw) in terms {
            let mut cursor = PostingCursor::new(self, id);
            while let Some(doc) = cursor.doc() {
                let dl = self.docs.num_tokens(doc);
                scores[doc as usize] += qw * scorer.doc_weight(cursor.freq(), dl);
                hits[doc as usize] += 1;
                cursor.advance();
            }
        }
        let mut results = Vec::new();
        for doc in 0..n {
            // AND requires the doc to be hit once per query-token slot.
            if hits[doc] == 0 || (operator == Operator::And && hits[doc] < need) {
                continue;
            }
            let key = doc_set_key(&self.docs, doc as u32);
            results.push(FtsEntry {
                row_position: key.row_position,
                doc_index: public_doc_index(&key.doc_index),
                score: scores[doc],
            });
        }
        results
    }

    /// Single-term top-k with block-max skipping. For each 128-doc block, the
    /// per-block upper bound `qw * doc_weight(block.max_freq, block.min_dl)`
    /// bounds every doc's score in the block; when the top-k heap is full and
    /// that bound cannot beat the current k-th score, the block is skipped
    /// without decoding. This keeps cost ~O(competitive blocks) instead of
    /// O(df), the gap behind term-query latency scaling with corpus size.
    /// Exactness is preserved: the bound is sound, so no top-k doc is dropped.
    fn score_single_into(&self, term_id: u32, qw: f32, scorer: &MemBM25Scorer, topk: &mut TopK) {
        let pref = self.postings[term_id as usize];
        let bp = BitPacker4x::new();
        let mut docs: Vec<u32> = Vec::new();
        let mut freqs: Vec<u32> = Vec::new();
        let mut reader = BlockReader::new(self, &pref);
        while let Some(bm) = reader.next_meta() {
            let block_ub = bm.block_ub(scorer, qw);
            if block_ub <= topk.threshold() {
                continue; // no doc in this block can enter the top-k
            }
            let n = bm.n;
            let df_start = bm.df_offset as usize;
            unpack_doc_block(
                &bp,
                &self.doc_freq_data,
                df_start,
                n,
                bm.doc_width,
                bm.first_doc,
                &mut docs,
            );
            let freq_start = df_start + bitpack_len(n, bm.doc_width);
            unpack_block(
                &bp,
                &self.doc_freq_data,
                freq_start,
                n,
                bm.freq_width,
                &mut freqs,
            );
            for i in 0..n {
                let doc = docs[i];
                let dl = self.docs.num_tokens(doc);
                let score = qw * scorer.doc_weight(freqs[i], dl);
                topk.offer(score, doc_set_key(&self.docs, doc));
            }
        }
    }

    /// Top-k OR over the query tokens, contributing into the caller's shared
    /// [`TopK`]. Single-term uses block-max skipping; multi-term uses MaxScore
    /// (see [`Self::maxscore_loop`]). Exact, and because the threshold is shared
    /// across all partitions and the tail, a partition processed late prunes
    /// against an already-warm threshold instead of cold-starting.
    fn or_topk_into(&self, tokens: &[String], scorer: &MemBM25Scorer, topk: &mut TopK) {
        // Single-term top-k: block-max skip. Multi-term: MaxScore below.
        if tokens.len() == 1 {
            if let Some(id) = self.term_id(&tokens[0]) {
                let qw = scorer.query_weight(&tokens[0]);
                self.score_single_into(id, qw, scorer, topk);
            }
            return;
        }
        let mut lanes: Vec<WandLane> = Vec::with_capacity(tokens.len());
        for token in tokens {
            if let Some(id) = self.term_id(token) {
                let qw = scorer.query_weight(token);
                let cursor = PostingCursor::new(self, id);
                let doc = cursor.doc();
                lanes.push(WandLane {
                    cursor,
                    qw,
                    // Exact term max contribution (tightest sound bound): the
                    // max over the term's per-block impact frontiers. A loose
                    // `doc_weight(max_freq, min_dl)` would over-bound and keep
                    // terms "essential" longer, shrinking MaxScore's prune.
                    ub: self.term_ub(id, scorer, qw),
                    doc,
                });
            }
        }
        lanes.retain(|l| l.doc.is_some());
        if lanes.is_empty() {
            return;
        }
        self.maxscore_loop(lanes, scorer, topk);
    }

    /// MaxScore top-k over an OR query. Terms are sorted by their max
    /// contribution (`ub`) ascending; the longest prefix whose `ub` sum can't
    /// reach the current threshold is "non-essential" — a doc matching only
    /// those can't enter the top-k, so candidates are generated from the
    /// "essential" suffix alone (iterating fewer lists than WAND) and the
    /// non-essential lists are only probed per candidate, highest-`ub` first,
    /// with an early exit once the remaining bound can't beat the threshold.
    /// Exact: same bounds as WAND, just a different traversal.
    fn maxscore_loop(&self, mut lanes: Vec<WandLane>, scorer: &MemBM25Scorer, topk: &mut TopK) {
        // Fixed ascending-`ub` order so the non-essential prefix is well-defined.
        lanes.sort_by(|a, b| a.ub.partial_cmp(&b.ub).unwrap_or(std::cmp::Ordering::Equal));
        loop {
            let theta = topk.threshold();
            // Non-essential prefix [0..ne): cumulative `ub` sum <= theta.
            let mut ne = 0;
            let mut cum = 0.0f32;
            while ne < lanes.len() && cum + lanes[ne].ub <= theta {
                cum += lanes[ne].ub;
                ne += 1;
            }
            if ne == lanes.len() {
                break; // no remaining doc can reach theta
            }
            // Candidate: min current doc among the essential lanes.
            let mut cand: Option<u32> = None;
            for l in &lanes[ne..] {
                if let Some(d) = l.doc {
                    cand = Some(cand.map_or(d, |c| c.min(d)));
                }
            }
            let Some(cand) = cand else {
                break; // essential lanes exhausted
            };
            let dl = self.docs.num_tokens(cand);
            let mut score = 0.0f32;
            for l in lanes[ne..].iter_mut() {
                if l.doc == Some(cand) {
                    score += l.qw * scorer.doc_weight(l.cursor.freq(), dl);
                }
            }
            // Probe non-essential lanes high-`ub` first; stop once even the max
            // remaining contribution can't lift the score past theta.
            let mut rem = cum;
            let mut alive = true;
            for i in (0..ne).rev() {
                if score + rem <= theta {
                    alive = false;
                    break;
                }
                rem -= lanes[i].ub;
                lanes[i].cursor.skip_to(cand);
                lanes[i].doc = lanes[i].cursor.doc();
                if lanes[i].doc == Some(cand) {
                    score += lanes[i].qw * scorer.doc_weight(lanes[i].cursor.freq(), dl);
                }
            }
            if alive {
                topk.offer(score, doc_set_key(&self.docs, cand));
            }
            // Advance the essential lanes that were positioned at the candidate.
            for l in lanes[ne..].iter_mut() {
                if l.doc == Some(cand) {
                    l.cursor.advance();
                    l.doc = l.cursor.doc();
                }
            }
            lanes.retain(|l| l.doc.is_some());
            if lanes.is_empty() {
                break;
            }
        }
    }

    /// Phrase-search by intersecting posting lists: drive from the rarest
    /// token, require every other token to contain the doc, and verify the
    /// token positions satisfy the phrase. `tokens.len() >= 2`.
    fn search_phrase(
        &self,
        tokens: &[String],
        query_groups: &[QueryPositionGroup],
        slop: u32,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        let mut term_ids: Vec<u32> = Vec::with_capacity(tokens.len());
        // Constant per token; resolved once instead of once per matched document.
        let mut query_weights: Vec<f32> = Vec::with_capacity(tokens.len());
        for token in tokens {
            match self.term_id(token) {
                Some(id) => {
                    term_ids.push(id);
                    query_weights.push(scorer.query_weight(token));
                }
                // A phrase needs every token present in this partition.
                None => return Vec::new(),
            }
        }
        let rarest = (0..term_ids.len())
            .min_by_key(|&i| self.postings[term_ids[i] as usize].doc_count)
            .unwrap();
        let mut cursors: Vec<PostingCursor> = term_ids
            .iter()
            .map(|&id| PostingCursor::new(self, id))
            .collect();
        let mut results = Vec::new();
        // Reused across candidate docs to avoid per-doc allocation (the hot
        // phrase cost when the rarest term still has a high doc count).
        let mut all_positions: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
        let mut freqs = vec![0u32; tokens.len()];
        while let Some(doc) = cursors[rarest].cursor_doc() {
            let mut present = true;
            for ti in 0..tokens.len() {
                if ti != rarest {
                    cursors[ti].skip_to(doc);
                }
                if cursors[ti].doc() == Some(doc) {
                    freqs[ti] = cursors[ti].freq();
                    all_positions[ti].clear();
                    all_positions[ti].extend_from_slice(cursors[ti].positions());
                } else {
                    present = false;
                    break;
                }
            }
            if present && phrase_matches(&all_positions, query_groups, slop) {
                let dl = self.docs.num_tokens(doc);
                let score: f32 = query_weights
                    .iter()
                    .zip(&freqs)
                    .map(|(&qw, &f)| qw * scorer.doc_weight(f, dl))
                    .sum();
                let key = doc_set_key(&self.docs, doc);
                results.push(FtsEntry {
                    row_position: key.row_position,
                    doc_index: public_doc_index(&key.doc_index),
                    score,
                });
            }
            cursors[rarest].advance();
        }
        results
    }

    fn search_phrase_groups(
        &self,
        groups: &[QueryPositionGroup],
        slop: u32,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        let mut candidates: Option<HashMap<u32, PhraseCandidate>> = None;
        for (group_idx, group) in groups.iter().enumerate() {
            let group_docs = self.phrase_group_docs(&group.tokens, scorer);
            if group_docs.is_empty()
                || !merge_phrase_group(&mut candidates, group_idx, groups.len(), group_docs)
            {
                return Vec::new();
            }
        }

        candidates
            .unwrap_or_default()
            .into_iter()
            .filter(|(_, candidate)| phrase_matches(&candidate.positions_by_group, groups, slop))
            .map(|(doc, candidate)| FtsEntry {
                row_position: self.docs.row_id(doc),
                doc_index: public_doc_index(&self.docs.doc_index(doc)),
                score: candidate.score,
            })
            .collect()
    }

    fn phrase_group_docs(
        &self,
        group: &[String],
        scorer: &MemBM25Scorer,
    ) -> HashMap<u32, PhraseGroupDoc> {
        let mut docs: HashMap<u32, PhraseGroupDoc> = HashMap::new();
        for token in group {
            let Some(term_id) = self.term_id(token) else {
                continue;
            };
            let qw = scorer.query_weight(token);
            let mut cursor = PostingCursor::new(self, term_id);
            while let Some(doc) = cursor.cursor_doc() {
                let positions = cursor.positions().to_vec();
                let freq = cursor.freq();
                let dl = self.docs.num_tokens(doc);
                let entry = docs.entry(doc).or_default();
                entry.positions.extend_from_slice(&positions);
                entry.score += qw * scorer.doc_weight(freq, dl);
                cursor.advance();
            }
        }
        for doc in docs.values_mut() {
            doc.positions.sort_unstable();
            doc.positions.dedup();
        }
        docs
    }
}

/// A scored MemTable row, ordered by score then row position (`total_cmp`,
/// so a stray non-finite score cannot panic the heap).
struct ScoredEntry {
    score: f32,
    key: DocumentKey,
}

impl PartialEq for ScoredEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for ScoredEntry {}
impl PartialOrd for ScoredEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ScoredEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then(self.key.cmp(&other.key))
    }
}

/// A bounded top-k collector shared across all partitions and the tail of a
/// single query. `threshold()` is the score of the weakest entry once full —
/// the WAND pruning bound — and rises monotonically as entries are offered.
struct TopK {
    k: usize,
    max_visible: RowPosition,
    heap: BinaryHeap<Reverse<ScoredEntry>>,
}

impl TopK {
    fn new(k: usize, max_visible: RowPosition) -> Self {
        Self {
            k,
            max_visible,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    /// Score a doc must beat to enter the top-k (`-inf` until the heap fills).
    fn threshold(&self) -> f32 {
        if self.heap.len() >= self.k {
            self.heap.peek().unwrap().0.score
        } else {
            f32::NEG_INFINITY
        }
    }

    fn offer(&mut self, score: f32, key: DocumentKey) {
        // An out-of-prefix hit cannot fill a slot or raise the pruning threshold.
        if key.row_position > self.max_visible {
            return;
        }
        if self.heap.len() < self.k {
            self.heap.push(Reverse(ScoredEntry { score, key }));
        } else if score > self.heap.peek().unwrap().0.score {
            self.heap.pop();
            self.heap.push(Reverse(ScoredEntry { score, key }));
        }
    }

    fn into_entries(self) -> Vec<FtsEntry> {
        self.heap
            .into_iter()
            .map(|Reverse(e)| FtsEntry {
                row_position: e.key.row_position,
                doc_index: public_doc_index(&e.key.doc_index),
                score: e.score,
            })
            .collect()
    }
}

/// One WAND lane: a posting cursor plus its query weight and score bound.
struct WandLane<'a> {
    cursor: PostingCursor<'a>,
    qw: f32,
    /// Upper bound on this term's contribution to any doc's score.
    ub: f32,
    /// Cached `cursor.doc()`, refreshed only when the lane moves. The WAND loop
    /// reads this field (not `cursor.doc()`) in its per-iteration retain / sort /
    /// pivot, which dominates OR latency (~20 iterations per scored doc).
    doc: Option<u32>,
}

/// A decoding cursor over one term's compressed posting list. Decodes a
/// 128-doc block at a time; `skip_to` jumps whole blocks via `BlockMeta`
/// without decoding them.
struct PostingCursor<'a> {
    part: &'a Partition,
    /// Forward-only parser over the term's block metadata.
    reader: BlockReader<'a>,
    /// Metadata of the block currently decoded into `docs`/`freqs`, or `None`
    /// when the posting list is exhausted.
    cur: Option<BlockMeta<'a>>,
    /// Whether `docs`/`freqs` hold `cur`'s payload (false while `skip_to` walks
    /// past whole blocks without decoding them).
    decoded: bool,
    docs: Vec<u32>,
    freqs: Vec<u32>,
    /// freq prefix sum of the current block (`len == freqs.len() + 1`), indexing
    /// the position stream for random per-doc access. Valid when `prefix_valid`.
    prefix: Vec<u32>,
    prefix_valid: bool,
    /// scratch for the most recently decoded doc's positions.
    pos_scratch: Vec<u32>,
    /// index within the current block.
    i: usize,
    /// SIMD bit-(un)packer for full 128-doc blocks.
    bp: BitPacker4x,
}

impl<'a> PostingCursor<'a> {
    fn new(part: &'a Partition, term_id: u32) -> Self {
        let pref = part.postings[term_id as usize];
        let mut reader = BlockReader::new(part, &pref);
        let cur = reader.next_meta();
        let mut cursor = Self {
            part,
            reader,
            cur,
            decoded: false,
            docs: Vec::new(),
            freqs: Vec::new(),
            prefix: Vec::new(),
            prefix_valid: false,
            pos_scratch: Vec::new(),
            i: 0,
            bp: BitPacker4x::new(),
        };
        if let Some(bm) = cursor.cur {
            cursor.decode(bm);
        }
        cursor
    }

    /// Decode the doc ids + freqs of block `bm` into `docs`/`freqs`.
    fn decode(&mut self, bm: BlockMeta<'a>) {
        let df_start = bm.df_offset as usize;
        unpack_doc_block(
            &self.bp,
            &self.part.doc_freq_data,
            df_start,
            bm.n,
            bm.doc_width,
            bm.first_doc,
            &mut self.docs,
        );
        let freq_start = df_start + bitpack_len(bm.n, bm.doc_width);
        unpack_block(
            &self.bp,
            &self.part.doc_freq_data,
            freq_start,
            bm.n,
            bm.freq_width,
            &mut self.freqs,
        );
        self.decoded = true;
        self.prefix_valid = false;
    }

    /// Move to the next block (parse + decode it), or exhaust.
    fn next_block(&mut self) {
        self.cur = self.reader.next_meta();
        self.i = 0;
        self.prefix_valid = false;
        self.decoded = false;
        if let Some(bm) = self.cur {
            self.decode(bm);
        }
    }

    /// Ensure `prefix` holds the freq prefix sum of the current block.
    fn ensure_prefix(&mut self) {
        if self.prefix_valid {
            return;
        }
        self.prefix.clear();
        self.prefix.push(0);
        let mut sum = 0u32;
        for &f in &self.freqs {
            sum += f;
            self.prefix.push(sum);
        }
        self.prefix_valid = true;
    }

    /// Current doc id, or `None` once the list is exhausted.
    fn doc(&self) -> Option<u32> {
        self.cur?;
        self.docs.get(self.i).copied()
    }

    /// `doc()` under a `&mut` receiver — for use as a loop condition while the
    /// cursor is borrowed mutably elsewhere.
    fn cursor_doc(&mut self) -> Option<u32> {
        self.doc()
    }

    /// Frequency of the current posting.
    fn freq(&self) -> u32 {
        self.freqs[self.i]
    }

    /// Positions of the current posting — decoded on demand for this one
    /// document only (random access into the block's position stream).
    fn positions(&mut self) -> &[u32] {
        self.ensure_prefix();
        let bm = self.cur.expect("positions() on exhausted cursor");
        let s = self.prefix[self.i] as usize;
        let n = self.prefix[self.i + 1] as usize - s;
        self.pos_scratch.clear();
        bitpack_read_at(
            &self.part.pos_data,
            bm.pos_offset as usize,
            s,
            n,
            bm.pos_width,
            &mut self.pos_scratch,
        );
        // un-delta in place.
        let mut last = 0u32;
        for d in &mut self.pos_scratch {
            last += *d;
            *d = last;
        }
        &self.pos_scratch
    }

    /// Step to the next posting.
    fn advance(&mut self) {
        self.i += 1;
        if self.i >= self.docs.len() {
            self.next_block();
        }
    }

    /// Advance to the first posting with `doc_id >= target` (or exhaust),
    /// skipping whole blocks via their `last_doc` without decoding them.
    fn skip_to(&mut self, target: u32) {
        if self.doc().is_some_and(|d| d >= target) {
            return;
        }
        loop {
            let Some(bm) = self.cur else {
                return; // exhausted
            };
            if bm.last_doc >= target {
                if !self.decoded {
                    self.decode(bm);
                }
                // `last_doc >= target`, so this block holds a doc >= target.
                self.i += self.docs[self.i..].partition_point(|&d| d < target);
                return;
            }
            // Whole block precedes `target`; skip it without decoding.
            self.cur = self.reader.next_meta();
            self.i = 0;
            self.decoded = false;
            self.prefix_valid = false;
        }
    }
}

#[lance_derive::async_trait]
impl MemIndex for FtsMemIndex {
    fn columns(&self) -> &[String] {
        std::slice::from_ref(&self.column)
    }

    /// Answers only a query at the granularity this index was built for.
    fn can_answer(&self, query: &dyn MemQuery) -> bool {
        self.text_query(query).is_some()
    }

    fn insert(&self, batch: &RecordBatch, row_offset: RowPosition) -> Result<()> {
        Self::insert(self, batch, row_offset)
    }

    /// Tokenizes the batches of one write in parallel, then publishes them in
    /// order exactly as one-at-a-time inserts would.
    fn insert_batches(&self, batches: &[StoredBatch]) -> Result<()> {
        let batches: Vec<(&RecordBatch, u64)> = batches
            .iter()
            .map(|stored| (&stored.data, stored.row_offset))
            .collect();
        self.insert_rows(&batches, Self::MIN_PARALLEL_RUN_BYTES)
    }

    fn resident_bytes(&self) -> usize {
        Self::resident_bytes(self)
    }

    fn search(&self, query: &dyn MemQuery, ctx: &SearchContext) -> Result<Option<MemMatches>> {
        let Some(query) = self.text_query(query) else {
            return Ok(None);
        };
        Ok(Some(MemMatches::Ranked(
            self.search_with_options_at(&query.expr, query.options.clone(), ctx.max_visible)
                .into_iter()
                .map(RankedMatch::from)
                .collect(),
        )))
    }

    /// Writes the inverted index from the partitions it holds.
    async fn flush(&self, ctx: &FlushContext<'_>) -> Result<FlushOutcome> {
        let generation = ctx.generation()?;
        if self.is_empty() {
            return Ok(FlushOutcome::Skip);
        }

        let partition_id = uuid::Uuid::new_v4().as_u64_pair().0;
        // The merge takes seconds for a full memtable. Inline, it would hold a
        // worker of the caller's runtime, stalling its timers and I/O.
        let state = self.state.load_full();
        let params = self.params.clone();
        let total_rows = generation.total_rows;
        let mut builder =
            spawn_cpu(move || Self::build_index(&state, &params, partition_id, total_rows)).await?;
        let (uuid, dir) = generation.new_index_dir();
        let store = LanceIndexStore::new(
            generation.object_store.clone(),
            dir,
            Arc::new(LanceCache::no_cache()),
        );
        builder.write(&store).await?;
        self.write_fts_metadata(&store, partition_id).await?;

        let details =
            prost_types::Any::from_msg(&pbold::InvertedIndexDetails::try_from(&self.params)?)
                .map_err(|e| Error::internal(format!("failed to encode index details: {e}")))?;
        let index_version = self.flushed_index_version();
        Ok(FlushOutcome::Wrote(Box::new(generation.index_metadata(
            uuid,
            vec![self.field_id],
            details,
            index_version as i32,
        ))))
    }
}

impl FtsMemIndex {
    /// `query` as a full-text search at this index's granularity.
    fn text_query<'a>(&self, query: &'a dyn MemQuery) -> Option<&'a FtsMemQuery> {
        query
            .as_any()
            .downcast_ref::<FtsMemQuery>()
            .filter(|query| query.granularity == self.document_granularity())
    }
}

impl From<FtsEntry> for RankedMatch {
    fn from(entry: FtsEntry) -> Self {
        Self {
            position: entry.row_position,
            score: entry.score,
            element: entry.doc_index,
        }
    }
}

impl From<RankedMatch> for FtsEntry {
    fn from(hit: RankedMatch) -> Self {
        Self {
            row_position: hit.position,
            doc_index: hit.element,
            score: hit.score,
        }
    }
}

/// Declares the built-in full-text memtable index.
#[derive(Debug, Default)]
pub struct FtsMemIndexPlugin;

#[lance_derive::async_trait]
impl MemIndexPlugin for FtsMemIndexPlugin {
    fn name(&self) -> &str {
        "Inverted"
    }

    fn details_message(&self) -> &str {
        "InvertedIndexDetails"
    }

    fn flush_index_type(&self) -> IndexType {
        IndexType::Inverted
    }

    fn training_criteria(&self) -> TrainingCriteria {
        // Unused: this index writes its own file at flush.
        TrainingCriteria::new(TrainingOrdering::None)
    }

    async fn resolve(&self, ctx: &ResolveContext<'_>) -> Result<ResolvedIndex> {
        Self::resolve_from_metadata(ctx.name, ctx.schema, ctx.index_meta)
    }

    fn validate(&self, ctx: &MemIndexBuildContext<'_>) -> Result<()> {
        let (column, field_id) = ctx.single_column()?;
        let params = ctx.params::<FtsParams>()?;
        params
            .params
            .validate_format_version()
            .map_err(|error| Error::invalid_input(format!("FTS index '{}': {error}", ctx.name)))?;

        // Resolved at open, so an index that cannot be built fails the open
        // rather than a durable write.
        let resolved = match &params.resolved_field {
            Some(resolved) => resolved.clone(),
            None => resolve_fts_field(ctx.schema, column, params.params.get_document_granularity())
                .map_err(|error| {
                    Error::invalid_input(format!(
                        "FTS index '{}' is invalid for field path '{column}': {error}",
                        ctx.name
                    ))
                })?,
        };

        if resolved.final_field_id != field_id {
            return Err(Error::invalid_input(format!(
                "index '{}' is configured with field_id {field_id} but its field path \
                 '{column}' has final field_id {} in the shard schema",
                ctx.name, resolved.final_field_id,
            )));
        }
        Ok(())
    }

    fn create(&self, ctx: &MemIndexBuildContext<'_>) -> Result<Arc<dyn MemIndex>> {
        let (column, field_id) = ctx.single_column()?;
        let params = ctx.params::<FtsParams>()?;
        // The base-table index details do not carry the document tokenizer: resolve it from the
        // field as a base build does, so the MemTable, its flushed segment and the base tokenize
        // the column alike.
        let field = ctx.schema.field_by_id(field_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS index '{}' covers field id {field_id}, which is not in the shard schema",
                ctx.name
            ))
        })?;
        let tokenizer_params = params
            .params
            .clone()
            .resolve_document_tokenizer(&ArrowField::from(field))?;
        let index = match &params.resolved_field {
            Some(resolved) => FtsMemIndex::try_with_resolved_field(
                field_id,
                column.to_string(),
                tokenizer_params,
                resolved.clone(),
            )?,
            None => FtsMemIndex::try_with_params(field_id, column.to_string(), tokenizer_params)?,
        };
        Ok(Arc::new(index))
    }
}

impl FtsMemIndexPlugin {
    /// What a full-text index covers and needs, read from the base-table index
    /// entry and the schema alone.
    pub(crate) fn resolve_from_metadata(
        name: &str,
        schema: &LanceSchema,
        index_meta: &IndexMetadata,
    ) -> Result<ResolvedIndex> {
        let [field_id] = index_meta.keyed_fields() else {
            return Err(Error::invalid_input(format!(
                "index '{name}' covers {} columns, but this kind covers exactly one",
                index_meta.keyed_fields().len()
            )));
        };

        let details = match &index_meta.index_details {
            Some(details) => pbold::InvertedIndexDetails::decode(details.value.as_slice())
                .map_err(|err| {
                    Error::io(format!(
                        "failed to decode InvertedIndexDetails for MemWAL FTS index \
                         '{name}': {err}"
                    ))
                })?,
            None => pbold::InvertedIndexDetails::default(),
        };
        let details =
            crate::index::scalar::inverted::normalize_inverted_details(index_meta, details)?;
        let params = InvertedIndexParams::try_from(&details)?;

        // The index covers the resolved path, the name a query uses.
        let resolved = crate::index::scalar::inverted::resolve_fts_field_by_id(
            schema,
            *field_id,
            params.get_document_granularity(),
        )?;

        let field_id = resolved.final_field_id;
        Ok(ResolvedIndex::with_params(
            vec![resolved.canonical_path.clone()],
            FtsParams {
                params,
                resolved_field: Some(resolved),
            },
        )
        .with_field_ids(vec![field_id]))
    }
}

/// What an in-memory full-text index needs before it takes a row.
#[derive(Debug, Clone)]
pub struct FtsParams {
    /// Tokenizer, granularity and format, from the base-table index.
    pub params: InvertedIndexParams,
    /// The path through nested types the index covers; `None` resolves it
    /// from the first batch.
    pub(crate) resolved_field: Option<ResolvedFtsField>,
}

/// Compares `params` only: `resolved_field` caches a schema lookup.
impl PartialEq for FtsParams {
    fn eq(&self, other: &Self) -> bool {
        self.params == other.params
    }
}

impl MemIndexSpec {
    /// A full-text index over one column, with default parameters.
    pub fn fts(name: impl Into<String>, field_id: i32, column: impl Into<String>) -> Self {
        Self::fts_with_params(name, field_id, column, Default::default())
    }

    /// A full-text index over one column.
    pub fn fts_with_params(
        name: impl Into<String>,
        field_id: i32,
        column: impl Into<String>,
        params: InvertedIndexParams,
    ) -> Self {
        Self::single_column(
            name,
            field_id,
            column,
            Arc::new(FtsMemIndexPlugin),
            Arc::new(FtsParams {
                params,
                resolved_field: None,
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{Array, Int32Array, ListArray, StringArray, StructArray};
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
    use lance_index::scalar::inverted::DocumentGranularity;
    use lance_index::scalar::inverted::query::PhraseQuery;
    use rstest::rstest;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    fn create_test_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("description", DataType::Utf8, true),
        ]))
    }

    /// A position-enabled index — required for phrase search. The default
    /// `InvertedIndexParams` (`with_position = false`) indexes no positions, so
    /// phrase tests must opt in, mirroring the on-disk / Lucene contract.
    fn position_index(field_id: i32, column: &str) -> FtsMemIndex {
        FtsMemIndex::with_params(
            field_id,
            column.to_string(),
            InvertedIndexParams::default().with_position(true),
        )
    }

    fn create_test_batch(schema: &ArrowSchema) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec![
                    "hello world",
                    "goodbye world",
                    "hello again",
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn query_term_allowlist_preserves_document_lengths_with_external_scorer() {
        let schema = create_test_schema();
        let batch = create_test_batch(schema.as_ref());
        let row_ids = UInt64Array::from(vec![900, 42, 777]);
        let terms = FxHashSet::from_iter(["hello".to_string()]);
        let index = QueryLocalFtsIndex::try_with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::default(),
        )
        .unwrap();
        let full_index = FtsMemIndex::new(1, "description".to_string());

        let stats = index
            .insert_with_row_ids_for_terms(&batch, &row_ids, &terms)
            .unwrap();
        full_index.insert(&batch, 0).unwrap();

        // The unmatched nonempty row (row id 42) contributes no postings or
        // metadata, but remains part of the approximate residual BM25 corpus.
        assert_eq!(index.doc_count(), 2);
        assert_eq!(index.inner.entry_count(), 2);
        assert_eq!(stats.doc_count, 3);
        assert_eq!(stats.total_tokens, 5);
        assert_eq!(stats.token_docs.get("hello"), Some(&2));
        let committed_scorer = MemBM25Scorer::new(6, 3, HashMap::from([("hello".to_string(), 2)]));
        let mut residual_scorer = committed_scorer.clone();
        stats.add_to_scorer(&mut residual_scorer).unwrap();
        assert_eq!(residual_scorer.num_docs, 6);
        assert_eq!(residual_scorer.total_tokens, 11);
        assert_eq!(residual_scorer.token_docs.get("hello"), Some(&4));

        let query = FtsQuery::Match(
            lance_index::scalar::inverted::query::MatchQuery::new("hello".to_string())
                .with_column(Some("description".to_string())),
        );
        let leaves = index.exact_leaf_results(&query, &committed_scorer).unwrap();
        let full_leaves = full_index
            .exact_leaf_results(&query, &committed_scorer)
            .unwrap();
        let mut actual = leaves[0]
            .iter()
            .map(|(row_id, _)| *row_id)
            .collect::<Vec<_>>();
        actual.sort_unstable();
        assert_eq!(actual, vec![777, 900]);
        let mut actual_scores = leaves[0]
            .iter()
            .map(|(_, score)| score.to_bits())
            .collect::<Vec<_>>();
        let mut full_scores = full_leaves[0]
            .iter()
            .map(|(_, score)| score.to_bits())
            .collect::<Vec<_>>();
        actual_scores.sort_unstable();
        full_scores.sort_unstable();
        assert_eq!(actual_scores, full_scores);
    }

    #[test]
    fn query_local_external_empty_scorer_retains_zero_score_membership() {
        let schema = create_test_schema();
        let batch = create_test_batch(schema.as_ref());
        let row_ids = UInt64Array::from(vec![900, 42, 777]);
        let terms = FxHashSet::from_iter(["hello".to_string()]);
        let index = QueryLocalFtsIndex::try_with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::default(),
        )
        .unwrap();
        index
            .insert_with_row_ids_for_terms(&batch, &row_ids, &terms)
            .unwrap();

        let committed_scorer = MemBM25Scorer::new(0, 0, HashMap::from([("hello".to_string(), 0)]));
        let query = FtsQuery::Match(
            lance_index::scalar::inverted::query::MatchQuery::new("hello".to_string())
                .with_column(Some("description".to_string())),
        );
        let leaves = index.exact_leaf_results(&query, &committed_scorer).unwrap();

        let mut actual = leaves[0].clone();
        actual.sort_unstable_by_key(|(row_id, _)| *row_id);
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0].0, 777);
        assert_eq!(actual[1].0, 900);
        assert!(actual.iter().all(|(_, score)| score.to_bits() == 0));
    }

    #[test]
    fn query_local_materialization_never_starts_background_maintenance() {
        let schema = create_test_schema();
        let batch = create_test_batch(schema.as_ref());
        let row_ids = UInt64Array::from(vec![900, 42, 777]);
        let terms = FxHashSet::from_iter(["hello".to_string()]);
        let params = InvertedIndexParams::default();
        let tokenizer = params.build().unwrap();
        let mut index = QueryLocalFtsIndex::try_with_loaded_tokenizer(
            1,
            "description".to_string(),
            params,
            tokenizer,
        )
        .unwrap();
        // Crossing the normal freeze threshold would create a partition and
        // may launch a detached tiered merge. Query-local materialization must
        // remain entirely in its query-owned tail instead.
        index.inner.freeze_threshold_rows = 1;
        index
            .insert_with_row_ids_for_terms(&batch, &row_ids, &terms)
            .unwrap();

        assert!(index.inner.state.load().partitions.is_empty());
        assert!(index.inner.merge.lock().unwrap().is_none());
        assert_eq!(index.doc_count(), 2);

        let sibling = index.empty_sibling();
        assert!(Arc::ptr_eq(
            &index.inner.tokenizer_pool,
            &sibling.inner.tokenizer_pool
        ));
        assert_eq!(sibling.doc_count(), 0);
        sibling
            .insert_with_row_ids_for_terms(&batch, &UInt64Array::from(vec![901, 43, 778]), &terms)
            .unwrap();
        assert_eq!(index.doc_count(), 2);
        assert_eq!(sibling.doc_count(), 2);
        assert!(sibling.inner.state.load().partitions.is_empty());
        assert!(sibling.inner.merge.lock().unwrap().is_none());
    }

    fn create_element_test_batch() -> RecordBatch {
        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("alpha beta");
        tags.values().append_null();
        tags.values().append_value("");
        tags.values().append_value("beta gamma");
        tags.append(true);
        tags.values().append_value("alpha");
        tags.values().append_value("beta");
        tags.append(true);
        let tags = tags.finish();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tags", tags.data_type().clone(), true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(tags)],
        )
        .unwrap()
    }

    #[test]
    fn test_element_document_search_and_flush_identity() {
        let params = InvertedIndexParams::default()
            .with_position(true)
            .document_granularity(DocumentGranularity::ListElement);
        let index = FtsMemIndex::try_with_params(1, "tags".to_string(), params)
            .unwrap()
            .with_freeze_threshold_rows(1);
        assert_eq!(index.column_name(), "tags");

        index.insert(&create_element_test_batch(), 0).unwrap();
        assert_eq!(index.doc_count(), 6);

        let mut beta = index.search("beta");
        beta.sort_by_key(|entry| (entry.row_position, entry.doc_index.clone()));
        assert_eq!(
            beta.iter()
                .map(|entry| (entry.row_position, entry.doc_index.clone()))
                .collect::<Vec<_>>(),
            vec![(0, Some(vec![0])), (0, Some(vec![3])), (1, Some(vec![1]))]
        );

        let phrase = index.search_phrase("beta gamma", 0);
        assert_eq!(phrase.len(), 1);
        assert_eq!(
            (phrase[0].row_position, phrase[0].doc_index.clone()),
            (0, Some(vec![3]))
        );

        let conjunctive = FtsQueryExpr::boolean()
            .must(FtsQueryExpr::match_query("alpha"))
            .must(FtsQueryExpr::match_query("beta"))
            .build();
        let results = index.search_query(&conjunctive);
        assert_eq!(results.len(), 1);
        assert_eq!(
            (results[0].row_position, results[0].doc_index.clone()),
            (0, Some(vec![0]))
        );

        index.to_index_builder(7, 2).unwrap();
    }

    #[test]
    fn test_nested_element_documents_keep_all_list_ordinals() {
        let doc_fields = Fields::from(vec![Field::new("content", DataType::Utf8, true)]);
        let doc_values = StructArray::new(
            doc_fields.clone(),
            vec![Arc::new(StringArray::from(vec!["alpha", "beta", "alpha"]))],
            None,
        );
        let doc_item = Arc::new(Field::new("item", DataType::Struct(doc_fields), true));
        let docs_type = DataType::List(doc_item.clone());
        let docs = ListArray::new(
            doc_item,
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 3])),
            Arc::new(doc_values),
            None,
        );
        let group_fields = Fields::from(vec![Field::new("docs", docs_type, true)]);
        let group_values = StructArray::new(group_fields.clone(), vec![Arc::new(docs)], None);
        let group_item = Arc::new(Field::new("item", DataType::Struct(group_fields), true));
        let groups = ListArray::new(
            group_item,
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2])),
            Arc::new(group_values),
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "groups",
                groups.data_type().clone(),
                true,
            )])),
            vec![Arc::new(groups)],
        )
        .unwrap();
        let index = FtsMemIndex::try_with_params(
            1,
            "groups.docs.content".to_string(),
            InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement),
        )
        .unwrap()
        .with_freeze_threshold_rows(1);

        index.insert(&batch, 7).unwrap();
        let mut entries = index.search("alpha");
        entries.sort_by_key(|entry| entry.doc_index.clone());
        assert_eq!(
            entries
                .iter()
                .map(|entry| (entry.row_position, entry.doc_index.clone()))
                .collect::<Vec<_>>(),
            vec![(7, Some(vec![0, 0])), (7, Some(vec![1, 1]))]
        );

        index.insert(&batch, 8).unwrap();
        index.wait_for_freezes();
        let state = index.state.load_full();
        assert_eq!(state.partitions.len(), 2);
        let merged = Partition::merge(&state.partitions).unwrap();
        assert_eq!(merged.docs.coordinate_rank(), 2);
        assert_eq!(
            (0..merged.docs.len() as u32)
                .map(|doc_id| doc_set_key(&merged.docs, doc_id))
                .collect::<Vec<_>>(),
            vec![
                DocumentKey {
                    row_position: 7,
                    doc_index: vec![0, 0],
                },
                DocumentKey {
                    row_position: 7,
                    doc_index: vec![1, 0],
                },
                DocumentKey {
                    row_position: 7,
                    doc_index: vec![1, 1],
                },
                DocumentKey {
                    row_position: 8,
                    doc_index: vec![0, 0],
                },
                DocumentKey {
                    row_position: 8,
                    doc_index: vec![1, 0],
                },
                DocumentKey {
                    row_position: 8,
                    doc_index: vec![1, 1],
                },
            ]
        );
        index.to_index_builder(8, 9).unwrap();
    }

    #[test]
    fn test_failed_background_merge_releases_pending_slot() {
        let slot = Mutex::new(Some(PendingMerge {
            sources: vec![1],
            result: None,
        }));

        publish_pending_merge(
            &slot,
            Err(Error::index("inconsistent test partitions".to_string())),
        );

        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn test_zero_token_element_documents_remain_addressable_after_flush() {
        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_null();
        tags.values().append_value("");
        tags.values().append_value("!!!");
        tags.append(true);
        let tags = tags.finish();
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "tags",
                tags.data_type().clone(),
                true,
            )])),
            vec![Arc::new(tags)],
        )
        .unwrap();
        let index = FtsMemIndex::try_with_params(
            1,
            "tags".to_string(),
            InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement),
        )
        .unwrap();

        index.insert(&batch, 0).unwrap();
        index.flush();

        assert!(!index.is_empty());
        assert_eq!(index.doc_count(), 3);
        assert!(index.search("missing").is_empty());
    }

    #[test]
    fn test_fts_index_insert_and_search() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        assert_eq!(index.doc_count(), 3);

        let entries = index.search("hello");
        assert_eq!(entries.len(), 2);

        let entries = index.search("world");
        assert_eq!(entries.len(), 2);

        let entries = index.search("goodbye");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 1);

        let entries = index.search("nonexistent");
        assert!(entries.is_empty());
    }

    #[rstest::rstest]
    #[case::exact(FtsQueryExpr::match_query_with_operator("getUserName", Operator::And))]
    #[case::fuzzy(FtsQueryExpr::fuzzy_with_distance("getUsrName", 1).with_operator(Operator::And))]
    fn test_code_analyzer_and_query_uses_position_alternatives(#[case] query: FtsQueryExpr) {
        let schema = create_test_schema();
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::code().split_identifiers(true),
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(StringArray::from(vec!["get user name", "getUserName"])),
            ],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();

        let mut rows = index
            .search_query(&query)
            .into_iter()
            .map(|entry| entry.row_position)
            .collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(rows, vec![0, 1]);
    }

    #[test]
    fn test_grouped_and_top_k_keeps_visible_hit() {
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::code().split_identifiers(true),
        );
        let batch = arrow_array::record_batch!((
            "description",
            Utf8,
            vec![
                "get user name alpha beta gamma delta epsilon zeta theta omega",
                "get user name",
            ]
        ))
        .unwrap();
        index.insert(&batch, 0).unwrap();
        let terms = "getUserName";
        assert!(has_grouped_terms(&index.analyze_for_search(terms)));
        let query = FtsQueryExpr::match_query_with_operator(terms, Operator::And);
        let options = SearchOptions::new().with_limit(1).with_wand_factor(0.8);
        assert_eq!(
            index.search_with_options(&query, options.clone())[0].row_position,
            1
        );
        let query = FtsMemQuery {
            expr: query,
            options,
            granularity: index.document_granularity(),
        };
        let matches = MemIndex::search(&index, &query, &SearchContext::new(0))
            .unwrap()
            .unwrap();
        let hits = matches.as_ranked().unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].position, 0);
    }

    #[rstest]
    #[case::bigrams((2, 2), "abcd", &[0, 5], &[0, 1, 2, 3, 5, 6])]
    #[case::mixed_lengths((1, 3), "abcd", &[0], &[0, 1, 2, 3, 5, 6])]
    #[case::missing_gram((2, 2), "abcde", &[], &[0, 1, 2, 3, 5, 6])]
    #[case::repeated_gram((2, 2), "abab", &[6], &[0, 1, 5, 6])]
    fn test_ngram_match_groups_preserve_phrase_behavior(
        #[case] ngram_lengths: (u32, u32),
        #[case] query: &str,
        #[case] expected_and: &[u64],
        #[case] expected_or: &[u64],
        #[values(false, true)] with_position: bool,
    ) {
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::default()
                .base_tokenizer("ngram".into())
                .ngram_min_length(ngram_lengths.0)
                .ngram_max_length(ngram_lengths.1)
                .with_position(with_position),
        );
        let batch = arrow_array::record_batch!((
            "description",
            Utf8,
            vec![
                Some("abcd"),
                Some("ab"),
                Some("bc"),
                Some("cd"),
                Some("zz"),
                Some("ab bc cd"),
                Some("abab"),
                None,
                Some("")
            ]
        ))
        .unwrap();
        let batch_size = batch.num_rows() as u64;

        // Exercise the tail, frozen partitions, and a partition with a new tail.
        for copy in 0..2 {
            index.insert(&batch, copy * batch_size).unwrap();
            for is_flushed in [false, true] {
                if is_flushed {
                    index.flush();
                }
                let state = index.state.load_full();
                let tokens = index.analyze_for_search(query);
                let terms = query_tokens_to_vec(&tokens);
                let scorer = build_scorer(&state.snapshot(), &terms, true);
                for (operator, expected) in
                    [(Operator::And, expected_and), (Operator::Or, expected_or)]
                {
                    let expected = (0..=copy)
                        .flat_map(|copy| expected.iter().map(move |row| row + copy * batch_size))
                        .collect::<Vec<_>>();
                    let query = FtsQueryExpr::match_query_with_operator(query, operator);
                    for entries in [
                        index.search_query(&query),
                        index.search_with_options(&query, SearchOptions::new().with_limit(20)),
                        index.search_match_with_scorer(&state, &tokens, operator, &scorer),
                    ] {
                        assert_eq!(
                            rows(entries),
                            expected,
                            "{operator:?}, copy={copy}, is_flushed={is_flushed}"
                        );
                    }
                }

                // Ngram phrase offsets remain zero, preserving their existing
                // same-position alternatives independently of Match coverage.
                let expected_phrase = (0..=copy)
                    .flat_map(|copy| expected_or.iter().map(move |row| row + copy * batch_size))
                    .collect::<Vec<_>>();
                for entries in [
                    index.search_phrase(query, 0),
                    index.search_query(&FtsQueryExpr::phrase(query)),
                    index.search_phrase_with_scorer(&state, &tokens, 0, &scorer),
                ] {
                    assert_eq!(
                        rows(entries),
                        expected_phrase,
                        "phrase, copy={copy}, is_flushed={is_flushed}"
                    );
                }
            }
        }
    }

    #[rstest]
    #[case::full(false)]
    #[case::query_filtered(true)]
    fn test_code_document_lengths_and_frequencies(#[case] is_filtered: bool) {
        let mut tokenizer = InvertedIndexParams::code()
            .split_identifiers(true)
            .build()
            .unwrap();
        let mut terms = FxHashMap::default();
        let allowed = FxHashSet::from_iter(["get".to_string()]);
        for (row, text, expected) in [
            (0, "getUserName", 3),
            (1, "get_user_name", 3),
            (2, "get user name", 3),
            (3, "user name get", 3),
            (4, "getUserName getUserName", 6),
            (5, "otherIdentifier", 2),
        ] {
            let length = if is_filtered {
                index_text_filtered(text, row, tokenizer.as_mut(), &mut terms, &allowed)
                    .unwrap()
                    .0
            } else {
                index_text(text, row, tokenizer.as_mut(), &mut terms).unwrap()
            };
            assert_eq!(length, expected, "{text}");
        }
        assert_eq!(terms["get"].frequencies, vec![1, 1, 1, 1, 2]);
        if !is_filtered {
            assert_eq!(terms["getusername"].frequencies, vec![1, 2]);
            assert_eq!(terms["getusername"].pos_data, vec![0, 0, 3]);
            assert_eq!(terms["get_user_name"].frequencies, vec![1]);
        }
    }

    #[test]
    fn test_code_analyzer_queries_keep_element_document_identity() {
        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("get");
        tags.values().append_value("x user name");
        tags.append(true);
        tags.values().append_value("getUserName");
        tags.append(true);
        let tags = tags.finish();
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "tags",
                tags.data_type().clone(),
                true,
            )])),
            vec![Arc::new(tags)],
        )
        .unwrap();
        let index = FtsMemIndex::try_with_params(
            1,
            "tags".to_string(),
            InvertedIndexParams::code()
                .with_position(true)
                .split_identifiers(true)
                .document_granularity(DocumentGranularity::ListElement),
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();

        let and_query = FtsQueryExpr::match_query_with_operator("getUserName", Operator::And);
        let phrase_query = FtsQueryExpr::phrase("getUserName");
        for entries in [
            index.search_query(&and_query),
            index.search_query(&phrase_query),
        ] {
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].row_position, 1);
            assert_eq!(entries[0].doc_index, Some(vec![0]));
        }

        index.flush();
        let partition_only = SearchOptions::new().with_include_tail(false);
        for entries in [
            index.search_with_options(&and_query, partition_only.clone()),
            index.search_with_options(&phrase_query, partition_only),
        ] {
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].row_position, 1);
            assert_eq!(entries[0].doc_index, Some(vec![0]));
        }
    }

    fn tail_positions_for(index: &FtsMemIndex, term: &str, row_position: RowPosition) -> Vec<u32> {
        let st = index.state.load_full();
        let snap = st.tail.snapshot();
        let entry = st.tail.terms.get(term).expect("term should be indexed");
        let slice = entry.value().load();
        for chunk in slice.chunks() {
            if chunk.batch_position >= snap.visible_count {
                continue;
            }
            if let Ok(doc_idx) = chunk.row_positions.binary_search(&row_position) {
                return chunk
                    .positions
                    .as_ref()
                    .expect("test index stores positions")
                    .doc_positions(doc_idx)
                    .to_vec();
            }
        }
        panic!("term {term} should be present in row {row_position}");
    }

    #[test]
    fn test_code_analyzer_phrase_uses_token_positions_and_alternatives() {
        let schema = create_test_schema();
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::code()
                .with_position(true)
                .split_identifiers(true),
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    "get user name",
                    "getUserName",
                    "get user",
                    "get fast user name",
                ])),
            ],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();

        assert_eq!(tail_positions_for(&index, "getusername", 1), vec![0]);
        assert_eq!(tail_positions_for(&index, "get", 1), vec![0]);
        assert_eq!(tail_positions_for(&index, "user", 1), vec![1]);
        assert_eq!(tail_positions_for(&index, "name", 1), vec![2]);

        let query = FtsQueryExpr::phrase("getUserName");
        assert_eq!(rows(index.search_phrase("getUserName", 0)), vec![0, 1]);
        assert_eq!(rows(index.search_query(&query)), vec![0, 1]);

        index.flush();
        let partition_only = SearchOptions::new().with_include_tail(false);
        assert_eq!(
            rows(index.search_with_options(&query, partition_only)),
            vec![0, 1]
        );
    }

    #[rstest]
    #[case::long_token("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", false)]
    #[case::stop_word("the", true)]
    fn test_code_analyzer_phrase_preserves_query_gaps(
        #[case] removed_token: &str,
        #[case] remove_stop_words: bool,
        #[values(false, true)] split_identifiers: bool,
    ) {
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::code()
                .with_position(true)
                .split_identifiers(split_identifiers)
                .remove_stop_words(remove_stop_words),
        );
        let batch = arrow_array::record_batch!((
            "description",
            Utf8,
            vec![
                format!("foo {removed_token} bar"),
                format!("getUserName {removed_token} bar"),
                "foo bar getUserName baz".to_string(),
                format!("foo {removed_token} extra bar"),
                format!("getUserName {removed_token} extra bar"),
                format!("foo {removed_token} {removed_token} qux"),
                "foo qux".to_string(),
            ]
        ))
        .unwrap();
        index.insert(&batch, 0).unwrap();

        for stage in 0..3 {
            if stage > 0 {
                index.flush();
            }
            if stage == 1 {
                index.insert(&batch, 100).unwrap();
            }
            for (text, slop, expected) in [
                (format!("foo {removed_token} bar"), 0, vec![0]),
                (format!("getUserName {removed_token} bar"), 0, vec![1]),
                ("foo bar".to_string(), 0, vec![2]),
                ("getUserName baz".to_string(), 0, vec![2]),
                (format!("foo {removed_token} bar"), 1, vec![0, 3]),
                (format!("getUserName {removed_token} bar"), 1, vec![1, 4]),
                (
                    format!("foo {removed_token} {removed_token} qux"),
                    0,
                    vec![5],
                ),
                (
                    format!("{removed_token} foo {removed_token} bar"),
                    0,
                    vec![0],
                ),
            ] {
                let mut all_expected = expected.clone();
                if stage > 0 {
                    all_expected.extend(expected.iter().map(|row| row + 100));
                }
                let query = FtsQueryExpr::phrase_with_slop(&text, slop);
                assert_eq!(rows(index.search_phrase(&text, slop)), all_expected);
                assert_eq!(rows(index.search_query(&query)), all_expected);
                let partition_expected = match stage {
                    0 => vec![],
                    1 => expected,
                    _ => all_expected.clone(),
                };
                assert_eq!(
                    rows(index.search_with_options(
                        &query,
                        SearchOptions::new().with_include_tail(false),
                    )),
                    partition_expected,
                );

                let st = index.state.load_full();
                let tokens = query_tokens_to_vec(&index.analyze_for_search(&text));
                let scorer = build_scorer(&st.snapshot(), &tokens, true);
                let query = FtsQuery::Phrase(PhraseQuery::new(text).with_slop(slop));
                let leaves = index.exact_leaf_results(&query, &scorer).unwrap();
                let mut leaf_rows = leaves[0].iter().map(|(row, _)| *row).collect::<Vec<_>>();
                leaf_rows.sort_unstable();
                assert_eq!(leaf_rows, all_expected);
            }
        }
    }

    #[test]
    fn test_zero_token_documents_are_skipped_across_memwal_paths() {
        let params =
            InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
                .remove_stop_words(true)
                .stem(false)
                .max_token_length(Some(6));
        let schema = create_test_schema();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
                Arc::new(StringArray::from(vec![
                    Some(""),
                    Some("   "),
                    Some("the"),
                    Some("overlength"),
                    None,
                    Some("hello"),
                ])),
            ],
        )
        .unwrap();
        let index = FtsMemIndex::with_params(1, "description".to_string(), params.clone());
        index.insert(&batch, 0).unwrap();

        assert_eq!(index.doc_count(), 1);
        let st = index.state.load_full();
        let tokens = vec!["hello".to_string()];
        let tail_scorer = build_scorer(&st.snapshot(), &tokens, true);
        let expected_scorer = MemBM25Scorer::new(1, 1, HashMap::from([("hello".to_string(), 1)]));
        assert_eq!(tail_scorer.total_tokens, 1);
        assert_eq!(tail_scorer.num_docs(), 1);
        assert_eq!(tail_scorer.num_docs_containing_token("hello"), 1);
        assert_eq!(
            tail_scorer.avg_doc_length(),
            expected_scorer.avg_doc_length()
        );
        assert_eq!(
            tail_scorer.query_weight("hello"),
            expected_scorer.query_weight("hello")
        );
        let tail_results = index.search("hello");
        assert_eq!(rows(tail_results.clone()), vec![5]);
        let tail_score = tail_results[0].score;
        assert!(!index.to_index_builder(0, 6).unwrap().is_empty());

        index.flush();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 1);
        assert_eq!(
            st.partitions[0]
                .docs
                .iter()
                .map(|(row_id, num_tokens)| (*row_id, *num_tokens))
                .collect::<Vec<_>>(),
            vec![(5, 1)]
        );
        let frozen_scorer = build_scorer(&st.snapshot(), &tokens, true);
        assert_eq!(frozen_scorer.total_tokens, 1);
        assert_eq!(frozen_scorer.num_docs(), 1);
        assert_eq!(frozen_scorer.num_docs_containing_token("hello"), 1);
        assert_eq!(
            frozen_scorer.avg_doc_length(),
            expected_scorer.avg_doc_length()
        );
        assert_eq!(
            frozen_scorer.query_weight("hello"),
            expected_scorer.query_weight("hello")
        );
        let frozen_results = index.search("hello");
        assert_eq!(rows(frozen_results.clone()), vec![5]);
        assert!((frozen_results[0].score - tail_score).abs() < f32::EPSILON);

        let all_zero_batch = batch.slice(0, 5);
        let all_zero_index = FtsMemIndex::with_params(1, "description".to_string(), params);
        all_zero_index.insert(&all_zero_batch, 0).unwrap();
        assert!(all_zero_index.is_empty());
        assert_eq!(all_zero_index.doc_count(), 0);
        assert!(all_zero_index.to_index_builder(0, 5).unwrap().is_empty());
        all_zero_index.flush();
        assert!(all_zero_index.state.load().partitions.is_empty());
    }

    fn create_phrase_test_batch(schema: &ArrowSchema) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "alpha beta gamma",
                    "beta alpha gamma",
                    "alpha delta beta gamma",
                    "alpha gamma",
                    "alpha delta epsilon beta gamma",
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_phrase_search_exact_match() {
        let schema = create_test_schema();
        let index = position_index(1, "description");

        let batch = create_phrase_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_phrase("alpha beta", 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 0);

        let batch2 = create_test_batch(&schema);
        let index2 = position_index(1, "description");
        index2.insert(&batch2, 0).unwrap();

        let entries = index2.search_phrase("hello world", 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 0);

        let entries = index2.search_phrase("goodbye world", 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 1);
    }

    #[test]
    fn test_phrase_search_with_slop() {
        let schema = create_test_schema();
        let index = position_index(1, "description");

        let batch = create_phrase_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_phrase("alpha beta", 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 0);

        let entries = index.search_phrase("alpha beta", 1);
        assert_eq!(entries.len(), 2);
        let positions: Vec<_> = entries.iter().map(|e| e.row_position).collect();
        assert!(positions.contains(&0));
        assert!(positions.contains(&2));

        let entries = index.search_phrase("alpha beta", 2);
        assert_eq!(entries.len(), 3);

        let entries = index.search_phrase("alpha gamma", 0);
        assert_eq!(entries.len(), 2);

        let entries = index.search_phrase("alpha gamma", 1);
        assert_eq!(entries.len(), 3);
    }

    #[test]
    fn test_phrase_search_no_match() {
        let schema = create_test_schema();
        let index = position_index(1, "description");

        let batch = create_phrase_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_phrase("beta alpha", 0);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 1);

        let entries = index.search_phrase("nonexistent phrase", 0);
        assert!(entries.is_empty());

        let entries = index.search_phrase("alpha hello", 0);
        assert!(entries.is_empty());

        let entries = index.search_phrase("gamma alpha", 0);
        assert!(entries.is_empty());
    }

    #[test]
    fn test_phrase_search_single_token() {
        let schema = create_test_schema();
        let index = position_index(1, "description");

        let batch = create_phrase_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let phrase_entries = index.search_phrase("alpha", 0);
        let search_entries = index.search("alpha");
        assert_eq!(phrase_entries.len(), search_entries.len());
    }

    #[test]
    fn test_phrase_search_empty() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_phrase("", 0);
        assert!(entries.is_empty());
    }

    #[test]
    fn test_without_positions_disables_phrase_and_skips_storage() {
        // Default params (`with_position = false`): the index stores no token
        // positions, so term/BM25 search works but phrase search does not — the
        // same contract as the on-disk format and Lucene `DOCS_AND_FREQS`.
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(1);
        index.insert(&create_test_batch(&schema), 0).unwrap();
        index.wait_for_freezes();

        assert_eq!(index.search("hello").len(), 2);
        assert!(
            index.search_phrase("hello world", 0).is_empty(),
            "phrase search requires positions"
        );
        // The frozen partition stored no positions.
        let (_, _, _, _, _, pos, _, _) = index.memory_breakdown();
        assert_eq!(pos, 0, "no positions stored when with_position = false");

        // With positions enabled the same phrase matches.
        let with_pos = position_index(1, "description").with_freeze_threshold_rows(1);
        with_pos.insert(&create_test_batch(&schema), 0).unwrap();
        with_pos.wait_for_freezes();
        assert_eq!(with_pos.search_phrase("hello world", 0).len(), 1);
        let (_, _, _, _, _, pos2, _, _) = with_pos.memory_breakdown();
        assert!(pos2 > 0, "positions stored when with_position = true");
    }

    fn create_boolean_test_batch(schema: &ArrowSchema) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "rust programming language",
                    "python programming language",
                    "rust web server",
                    "python web framework",
                    "javascript programming",
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_boolean_must_only() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let rust = FtsQueryExpr::match_query("rust").with_boost(2.0);
        let programming = FtsQueryExpr::match_query("programming").with_boost(3.0);
        let rust_score = index
            .search_query(&rust)
            .into_iter()
            .find(|entry| entry.row_position == 0)
            .unwrap()
            .score;
        let programming_score = index
            .search_query(&programming)
            .into_iter()
            .find(|entry| entry.row_position == 0)
            .unwrap()
            .score;
        let query = FtsQueryExpr::boolean()
            .must(rust.clone())
            .must(programming.clone())
            .build();

        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 0);
        let expected_score = rust_score + programming_score;
        assert!((entries[0].score - expected_score).abs() < 1e-6);

        let reversed = FtsQueryExpr::boolean().must(programming).must(rust).build();
        let reversed_entries = index.search_query(&reversed);
        assert_eq!(reversed_entries.len(), 1);
        assert!((reversed_entries[0].score - expected_score).abs() < 1e-6);
    }

    #[test]
    fn test_boolean_should_only() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .should(FtsQueryExpr::match_query("rust"))
            .should(FtsQueryExpr::match_query("python"))
            .build();

        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 4);
        let positions: Vec<_> = entries.iter().map(|e| e.row_position).collect();
        assert!(positions.contains(&0));
        assert!(positions.contains(&1));
        assert!(positions.contains(&2));
        assert!(positions.contains(&3));
    }

    /// A multi-match keeps each document's best child — the compound scorer's
    /// `DisjunctionScore::Max` — rather than the sum a SHOULD would give.
    #[test]
    fn test_multi_match_scores_best_child() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());
        index
            .insert(&create_boolean_test_batch(&schema), 0)
            .unwrap();

        let rust = FtsQueryExpr::match_query("rust");
        let programming = FtsQueryExpr::match_query("programming").with_boost(3.0);
        // Row 0 matches both children; row 2 matches `rust` alone.
        let rust_at_0 = index
            .search_query(&rust)
            .into_iter()
            .find(|entry| entry.row_position == 0)
            .unwrap()
            .score;
        let programming_at_0 = index
            .search_query(&programming)
            .into_iter()
            .find(|entry| entry.row_position == 0)
            .unwrap()
            .score;
        let rust_at_2 = index
            .search_query(&rust)
            .into_iter()
            .find(|entry| entry.row_position == 2)
            .unwrap()
            .score;

        let query = FtsQueryExpr::MultiMatch {
            children: vec![rust, programming],
        };
        let entries = index.search_query(&query);
        let mut positions: Vec<_> = entries.iter().map(|e| e.row_position).collect();
        positions.sort_unstable();
        assert_eq!(
            positions,
            vec![0, 1, 2, 4],
            "every child's matches, each row once"
        );
        let at = |row| {
            entries
                .iter()
                .find(|e| e.row_position == row)
                .unwrap()
                .score
        };
        assert!(
            (at(0) - rust_at_0.max(programming_at_0)).abs() < 1e-6,
            "best child, not the sum: {} vs {rust_at_0} / {programming_at_0}",
            at(0)
        );
        assert!((at(2) - rust_at_2).abs() < 1e-6);
    }

    #[test]
    fn test_boolean_must_not_only() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .must_not(FtsQueryExpr::match_query("rust"))
            .build();

        let entries = index.search_query(&query);
        assert!(entries.is_empty());
    }

    #[test]
    fn test_boolean_must_with_should() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .must(FtsQueryExpr::match_query("programming"))
            .should(FtsQueryExpr::match_query("rust"))
            .build();

        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 3);

        let doc0 = entries.iter().find(|e| e.row_position == 0).unwrap();
        let doc1 = entries.iter().find(|e| e.row_position == 1).unwrap();
        assert!(doc0.score > doc1.score);
    }

    #[test]
    fn test_boolean_must_with_must_not() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .must(FtsQueryExpr::match_query("programming"))
            .must_not(FtsQueryExpr::match_query("python"))
            .build();

        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 2);

        let positions: Vec<_> = entries.iter().map(|e| e.row_position).collect();
        assert!(positions.contains(&0));
        assert!(positions.contains(&4));
        assert!(!positions.contains(&1));
    }

    #[test]
    fn test_boolean_combined() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .must(FtsQueryExpr::match_query("web"))
            .should(FtsQueryExpr::match_query("rust"))
            .must_not(FtsQueryExpr::match_query("framework"))
            .build();

        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 2);
    }

    #[test]
    fn test_boolean_nested_phrase() {
        let schema = create_test_schema();
        let index = position_index(1, "description");

        let batch = create_boolean_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .must(FtsQueryExpr::phrase("programming language"))
            .build();

        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 2);
        let positions: Vec<_> = entries.iter().map(|e| e.row_position).collect();
        assert!(positions.contains(&0));
        assert!(positions.contains(&1));
    }

    #[test]
    fn test_search_query_match() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("hello");
        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn test_search_query_phrase() {
        let schema = create_test_schema();
        let index = position_index(1, "description");

        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::phrase("hello world");
        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_position, 0);
    }

    #[test]
    fn test_search_query_with_boost() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query_no_boost = FtsQueryExpr::match_query("hello");
        let query_with_boost = FtsQueryExpr::match_query("hello").with_boost(2.0);

        let entries_no_boost = index.search_query(&query_no_boost);
        let entries_with_boost = index.search_query(&query_with_boost);

        assert_eq!(entries_no_boost.len(), entries_with_boost.len());
        for e1 in &entries_no_boost {
            let e2 = entries_with_boost
                .iter()
                .find(|e| e.row_position == e1.row_position)
                .unwrap();
            let expected = e1.score * 2.0;
            assert!((e2.score - expected).abs() < 0.001);
        }
    }

    #[test]
    fn test_levenshtein_distance() {
        assert_eq!(levenshtein_distance("hello", "hello"), 0);
        assert_eq!(levenshtein_distance("hello", "hallo"), 1);
        assert_eq!(levenshtein_distance("hello", "hell"), 1);
        assert_eq!(levenshtein_distance("hello", "helloo"), 1);
        assert_eq!(levenshtein_distance("hello", "hxllo"), 1);
        assert_eq!(levenshtein_distance("hello", "hxxlo"), 2);
        assert_eq!(levenshtein_distance("abc", "xyz"), 3);
        assert_eq!(levenshtein_distance("", ""), 0);
        assert_eq!(levenshtein_distance("hello", ""), 5);
        assert_eq!(levenshtein_distance("", "hello"), 5);
        assert_eq!(levenshtein_distance("Hello", "hello"), 1);
    }

    fn create_fuzzy_test_batch(schema: &ArrowSchema) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "alpha beta gamma",
                    "alpho beta delta",
                    "alpha delta epsilon",
                    "omega zeta",
                    "alphax gamma",
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_expand_fuzzy_exact_match() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let matches = index.expand_fuzzy("alpha", 0, 50);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].0, "alpha");
        assert_eq!(matches[0].1, 0);

        let matches = index.expand_fuzzy("nonexistent", 0, 50);
        assert!(matches.is_empty());
    }

    #[test]
    fn test_expand_fuzzy_single_edit() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let matches = index.expand_fuzzy("alpho", 1, 50);
        assert!(matches.iter().any(|(t, d)| t == "alpha" && *d == 1));
        assert!(matches.iter().any(|(t, _)| t == "alpho"));
    }

    #[test]
    fn test_expand_fuzzy_max_expansions() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let matches = index.expand_fuzzy("a", 10, 3);
        assert!(matches.len() <= 3);
    }

    #[rstest]
    #[case::two_edits("bravo", 2, 10_000, true)]
    #[case::small_dictionary("bravo", 2, 100, false)]
    #[case::no_partitions("bravo", 2, 0, false)]
    #[case::non_ascii("café", 1, usize::MAX, false)]
    #[case::longest_term(
        "bravobravobravobravobravobravobravobravobravobravobravobravobrav",
        1,
        usize::MAX,
        true
    )]
    #[case::too_long(
        "bravobravobravobravobravobravobravobravobravobravobravobravobravo",
        1,
        usize::MAX,
        false
    )]
    #[case::too_many_states("bravobravobravob", 3, usize::MAX, false)]
    fn test_fuzzy_automaton_bounds(
        #[case] term: &str,
        #[case] max_distance: u32,
        #[case] prefixed_terms: usize,
        #[case] builds: bool,
    ) {
        assert_eq!(
            fuzzy_automaton(term, max_distance, prefixed_terms).is_some(),
            builds
        );
    }

    #[rstest]
    #[case::empty("", 7)]
    #[case::shared("bra", 3)]
    #[case::whole_term("brave", 2)]
    #[case::longer_than_a_term("bravest", 0)]
    #[case::before_all("a", 0)]
    #[case::between_terms("zz", 0)]
    #[case::shared_with_non_ascii_term("caf", 2)]
    #[case::non_ascii("ü", 1)]
    #[case::after_all("ž", 0)]
    fn test_count_terms_with_prefix(#[case] prefix: &str, #[case] expected: usize) {
        let terms = [
            "banana", "brava", "brave", "bravery", "cafe", "café", "über",
        ];
        let mut docs = DocSet::default();
        docs.append(0, terms.len() as u32);
        let entries = terms
            .iter()
            .map(|term| (Arc::from(*term), vec![(0, 1, vec![0])]))
            .collect();
        let partition = build_partition(entries, docs);
        assert_eq!(partition.count_terms_with_prefix(prefix), expected);
    }

    /// Partitions expand an ASCII term with a Levenshtein automaton over their
    /// term FST; the result must equal a scan of every dictionary term,
    /// including non-ASCII terms, prefix lengths, and a `max_expansions` cap.
    #[rstest]
    #[case::one_edit("cafe", 1, 0, 50, 2_000, true)]
    #[case::two_edits("bravo", 2, 0, 50, 2_000, true)]
    #[case::prefix("bravo", 2, 1, 50, 2_000, true)]
    #[case::capped("cafe", 2, 0, 3, 2_000, true)]
    #[case::non_ascii_query("café", 1, 0, 50, 2_000, false)]
    // Too few terms to pay for building the automaton.
    #[case::small_dictionary("bravo", 2, 0, 50, 0, false)]
    // Plenty of terms, but few of them with the prefix.
    #[case::few_prefixed_terms("cafe", 2, 1, 50, 2_000, false)]
    fn test_expand_fuzzy_matches_dictionary_scan(
        #[case] term: &str,
        #[case] max_distance: u32,
        #[case] prefix_length: u32,
        #[case] max_expansions: usize,
        #[case] fillers_per_partition: usize,
        #[case] uses_automaton: bool,
    ) {
        let schema = create_test_schema();
        let params = InvertedIndexParams::default()
            .ascii_folding(false)
            .stem(false)
            .remove_stop_words(false);
        let mut index = FtsMemIndex::with_params(1, "description".to_string(), params)
            .with_freeze_threshold_rows(1);
        let rows = [
            "cafe café cave care face cafes bravo brave bravos grave crave",
            "cafe cake safe caff brava bravi bravo drove über uber naïve naive banana cucumber",
            "zebra cafeteria calf cage bravado bravery bravobravobravo",
        ];
        let batch = |text: &str| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(StringArray::from(vec![text])),
                ],
            )
            .unwrap()
        };
        // Far from every query term, these only grow the dictionary, and the
        // set of terms starting with "b".
        let fillers: Vec<String> = (0..fillers_per_partition)
            .map(|i| format!("b{i:05}"))
            .collect();
        let fillers = fillers.join(" ");
        // The first two rows freeze into separate partitions, the third stays
        // in the tail.
        index
            .insert(&batch(&format!("{} {fillers}", rows[0])), 0)
            .unwrap();
        index
            .insert(&batch(&format!("{} {fillers}", rows[1])), 1)
            .unwrap();
        index.freeze_threshold_rows = usize::MAX;
        index.insert(&batch(rows[2]), 2).unwrap();
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 2);

        let prefix: String = term.chars().take(prefix_length as usize).collect();
        let mut dictionary: BTreeMap<String, u32> = BTreeMap::new();
        let tail_terms = st.tail.terms.iter().map(|entry| entry.key().to_string());
        let partition_terms = st
            .partitions
            .iter()
            .flat_map(|partition| partition.collect_terms())
            .map(|key| key.to_string());
        for key in tail_terms.chain(partition_terms) {
            let distance = levenshtein_distance(term, &key);
            if key.starts_with(&prefix) && distance <= max_distance {
                dictionary.insert(key, distance);
            }
        }
        let expected: Vec<(String, u32)> = dictionary.into_iter().take(max_expansions).collect();
        assert!(!expected.is_empty());

        FUZZY_DISTANCES_COMPUTED.with(|count| count.set(0));
        let expanded = index.expand_fuzzy_term(
            &st.snapshot(),
            term,
            max_distance,
            &prefix,
            max_expansions,
            true,
        );
        assert_eq!(expanded, expected);

        // The automaton reaches only the matching partition terms; the
        // fallback scans every partition term with the prefix.
        let partition_matches: usize = st
            .partitions
            .iter()
            .map(|partition| {
                partition
                    .collect_terms()
                    .iter()
                    .filter(|key| {
                        key.starts_with(&prefix) && levenshtein_distance(term, key) <= max_distance
                    })
                    .count()
                    .min(max_expansions)
            })
            .sum();
        let partition_terms: usize = st
            .partitions
            .iter()
            .map(|partition| {
                partition
                    .collect_terms()
                    .iter()
                    .filter(|key| key.starts_with(&prefix))
                    .count()
            })
            .sum();
        // Otherwise the count cannot tell the two paths apart.
        assert_ne!(partition_matches, partition_terms);
        let computed = FUZZY_DISTANCES_COMPUTED.with(|count| count.get());
        assert_eq!(
            fuzzy_automaton(term, max_distance, partition_terms).is_some(),
            uses_automaton
        );
        if uses_automaton {
            assert_eq!(computed, partition_matches);
        } else {
            assert_eq!(computed, partition_terms);
        }
    }

    #[test]
    fn test_search_fuzzy_basic() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_fuzzy("alpho", Some(1), 50);
        assert!(!entries.is_empty());
    }

    #[test]
    fn test_search_fuzzy_auto_fuzziness() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_fuzzy("alpho", None, 50);
        assert!(!entries.is_empty());
    }

    #[rstest::rstest]
    #[case::typo("title,str,FOZ")]
    #[case::matching_value("title,str,FOX")]
    fn test_fuzzy_json_keeps_path_exact_and_analyzes_value(#[case] terms: &str) {
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::default().lance_tokenizer("json".into()),
        );
        let batch = arrow_array::record_batch!((
            "description",
            Utf8,
            vec![
                r#"{"title":"fox"}"#,
                r#"{"titles":"fox"}"#,
                r#"{"title":"box"}"#
            ]
        ))
        .unwrap();
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::fuzzy_with_options(terms, Some(1), 1, 50);
        let rows: Vec<_> = index
            .search_query(&query)
            .into_iter()
            .map(|entry| entry.row_position)
            .collect();
        assert_eq!(rows, vec![0]);
    }

    /// `alpho beta` at distance 1 expands to {alpha, alpho} and {beta, zeta};
    /// AND keeps only rows with a term from each group.
    #[test]
    fn test_search_fuzzy_and_requires_every_term() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());
        index.insert(&create_fuzzy_test_batch(&schema), 0).unwrap();
        let st = index.state.load_full();
        let tokens = index.tokenize_fuzzy_query("alpho beta", Some(1));
        let rows = |operator: Operator| {
            let mut rows: Vec<RowPosition> = index
                .search_fuzzy_tokens(&st.snapshot(), &tokens, operator, Some(1), 0, 50, true)
                .into_iter()
                .map(|entry| entry.row_position)
                .collect();
            rows.sort_unstable();
            rows
        };
        assert_eq!(rows(Operator::And), vec![0, 1]);
        assert_eq!(rows(Operator::Or), vec![0, 1, 2, 3]);

        for query in ["alpho beta", "beta alpho"] {
            let query =
                FtsQueryExpr::fuzzy_with_options(query, Some(1), 0, 2).with_operator(Operator::And);
            let matched: Vec<_> = index
                .search_query(&query)
                .into_iter()
                .map(|hit| hit.row_position)
                .collect();
            assert_eq!(matched, vec![1]);
        }

        // A term that expands to nothing empties the conjunction.
        let unmatched = index.tokenize_fuzzy_query("alpho xyz", Some(1));
        assert!(
            index
                .search_fuzzy_tokens(
                    &st.snapshot(),
                    &unmatched,
                    Operator::And,
                    Some(1),
                    0,
                    50,
                    true
                )
                .is_empty()
        );
    }

    #[test]
    fn test_fuzzy_and_budget_pins_tail_during_expansion_and_scoring() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".into());
        let insert = |id: i32, text: &str| {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![id])),
                    Arc::new(StringArray::from(vec![text])),
                ],
            )
            .unwrap();
            index.insert(&batch, id as RowPosition).unwrap();
        };
        insert(0, "bat dig");
        let state = index.state.load_full();
        let view = state.snapshot();
        let leaf =
            FtsQueryExpr::fuzzy_with_options("cat dog", Some(1), 0, 2).with_operator(Operator::And);
        let compound = FtsQueryExpr::boolean()
            .must(leaf.clone())
            .must(leaf)
            .build();
        let results = |view: &IndexSnapshot<'_>| {
            index
                .search_query_in_snapshot(&compound, view, &SearchOptions::new(), RowPosition::MAX)
                .into_iter()
                .map(|hit| (hit.row_position, hit.score.to_bits()))
                .collect::<Vec<_>>()
        };
        let before = results(&view);
        assert_eq!(before.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0]);
        insert(1, "cat dog");
        assert!(Arc::ptr_eq(&state, &index.state.load_full()));
        assert_eq!(results(&view), before);
        assert_eq!(
            results(&state.snapshot())
                .iter()
                .map(|h| h.0)
                .collect::<Vec<_>>(),
            vec![1]
        );
    }

    /// AUTO leaves `xy` exact, but each required group still needs a slot.
    #[test]
    fn test_search_fuzzy_and_zero_distance_term_respects_exhausted_budget() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0])),
                Arc::new(StringArray::from(vec!["alpha xy"])),
            ],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();
        let query =
            FtsQueryExpr::fuzzy_with_options("alpha xy", None, 0, 1).with_operator(Operator::And);
        assert!(index.search_query(&query).is_empty());
    }

    #[test]
    fn test_search_fuzzy_no_match() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let entries = index.search_fuzzy("xyz", Some(0), 50);
        assert!(entries.is_empty());
    }

    #[test]
    fn test_search_query_fuzzy() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::fuzzy("alpho");
        let entries = index.search_query(&query);
        assert!(!entries.is_empty());
    }

    #[test]
    fn test_search_query_fuzzy_with_distance() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::fuzzy_with_distance("alpho", 1);
        let entries = index.search_query(&query);
        assert!(!entries.is_empty());
    }

    #[test]
    fn test_search_query_fuzzy_respects_prefix_length() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::fuzzy_with_options("alpha", Some(5), 2, 50);
        let entries = index.search_query(&query);
        assert!(!entries.is_empty());
        assert!(
            entries.iter().all(|entry| entry.row_position != 3),
            "the omega row is within edit distance but does not share the required prefix"
        );
    }

    /// `prefix_length` counts characters, not bytes.
    #[test]
    fn test_search_query_fuzzy_prefix_length_uses_char_boundaries() {
        let schema = create_test_schema();
        // Keep the multibyte prefix in the analyzed query and indexed vocabulary.
        let index = FtsMemIndex::with_params(
            1,
            "description".to_string(),
            InvertedIndexParams::default().ascii_folding(false),
        );

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(StringArray::from(vec!["éclair", "xclair"])),
            ],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::fuzzy_with_options("éclair", Some(2), 1, 50);
        let entries = index.search_query(&query);
        assert!(!entries.is_empty());
        assert!(
            entries.iter().all(|entry| entry.row_position != 1),
            "the ASCII-prefixed row is within edit distance but not the character prefix"
        );
    }

    #[test]
    fn test_search_query_fuzzy_with_boost() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query_no_boost = FtsQueryExpr::fuzzy("alpho");
        let query_with_boost = FtsQueryExpr::fuzzy("alpho").with_boost(2.0);

        let entries_no_boost = index.search_query(&query_no_boost);
        let entries_with_boost = index.search_query(&query_with_boost);
        assert_eq!(entries_no_boost.len(), entries_with_boost.len());

        for e1 in &entries_no_boost {
            let e2 = entries_with_boost
                .iter()
                .find(|e| e.row_position == e1.row_position)
                .unwrap();
            let expected = e1.score * 2.0;
            assert!((e2.score - expected).abs() < 0.001);
        }
    }

    #[test]
    fn test_boolean_with_fuzzy() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_fuzzy_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .must(FtsQueryExpr::fuzzy_with_distance("alpho", 1))
            .must_not(FtsQueryExpr::match_query("delta"))
            .build();

        let entries = index.search_query(&query);
        let positions: Vec<_> = entries.iter().map(|e| e.row_position).collect();
        assert!(!positions.contains(&1));
        assert!(!positions.contains(&2));
        assert!(positions.contains(&0));
    }

    fn create_boost_test_batch(schema: &ArrowSchema) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "rust programming language",
                    "python programming language",
                    "rust web server",
                    "python web framework",
                    "javascript programming",
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_boost_query_positive_only() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boost_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boosting(FtsQueryExpr::match_query("programming"));
        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 3);
    }

    #[test]
    fn test_boost_query_with_negative() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boost_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boosting_with_negative(
            FtsQueryExpr::match_query("programming"),
            FtsQueryExpr::match_query("python"),
            0.5,
        );
        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 3);

        let doc0 = entries.iter().find(|e| e.row_position == 0).unwrap();
        let doc1 = entries.iter().find(|e| e.row_position == 1).unwrap();
        let doc4 = entries.iter().find(|e| e.row_position == 4).unwrap();
        assert!(doc1.score < doc0.score);
        assert!(doc1.score < doc4.score);
    }

    #[test]
    fn test_boost_query_negative_boost_factor() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boost_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query_full_demote = FtsQueryExpr::boosting_with_negative(
            FtsQueryExpr::match_query("programming"),
            FtsQueryExpr::match_query("python"),
            1.0,
        );
        let query_half_demote = FtsQueryExpr::boosting_with_negative(
            FtsQueryExpr::match_query("programming"),
            FtsQueryExpr::match_query("python"),
            0.5,
        );
        let query_zero_demote = FtsQueryExpr::boosting_with_negative(
            FtsQueryExpr::match_query("programming"),
            FtsQueryExpr::match_query("python"),
            0.0,
        );

        let r_no = index.search_query(&query_full_demote);
        let r_half = index.search_query(&query_half_demote);
        let r_zero = index.search_query(&query_zero_demote);

        let s_no = r_no.iter().find(|e| e.row_position == 1).unwrap().score;
        let s_half = r_half.iter().find(|e| e.row_position == 1).unwrap().score;
        let s_zero = r_zero.iter().find(|e| e.row_position == 1).unwrap().score;

        // Subtractive: `positive - negative_boost * negative`. `0.0` leaves the
        // positive score untouched and larger factors demote further, so the
        // three are evenly spaced by the negative score.
        let positive = index
            .search_query(&FtsQueryExpr::match_query("programming"))
            .into_iter()
            .find(|e| e.row_position == 1)
            .unwrap()
            .score;
        let negative = index
            .search_query(&FtsQueryExpr::match_query("python"))
            .into_iter()
            .find(|e| e.row_position == 1)
            .unwrap()
            .score;
        assert!((s_zero - positive).abs() < 0.001, "0.0 must not demote");
        assert!((s_half - (positive - 0.5 * negative)).abs() < 0.001);
        assert!((s_no - (positive - negative)).abs() < 0.001);
        assert!(
            s_no < s_half && s_half < s_zero,
            "larger factor demotes more"
        );
    }

    #[test]
    fn test_boost_query_no_negative_match() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_boost_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boosting_with_negative(
            FtsQueryExpr::match_query("rust"),
            FtsQueryExpr::match_query("python"),
            0.1,
        );
        let entries = index.search_query(&query);
        assert_eq!(entries.len(), 2);

        let baseline = index.search_query(&FtsQueryExpr::match_query("rust"));
        for entry in &entries {
            let b = baseline
                .iter()
                .find(|e| e.row_position == entry.row_position)
                .unwrap();
            assert!((entry.score - b.score).abs() < 0.001);
        }
    }

    #[test]
    fn test_search_options_default() {
        let options = SearchOptions::default();
        assert_eq!(options.wand_factor, 1.0);
        assert!(options.limit.is_none());
    }

    #[test]
    fn test_search_options_builder() {
        let options = SearchOptions::new().with_wand_factor(0.5).with_limit(10);
        assert_eq!(options.wand_factor, 0.5);
        assert_eq!(options.limit, Some(10));
    }

    #[test]
    fn test_search_options_wand_factor_clamped() {
        let options = SearchOptions::new().with_wand_factor(2.0);
        assert_eq!(options.wand_factor, 1.0);
        let options = SearchOptions::new().with_wand_factor(-0.5);
        assert_eq!(options.wand_factor, 0.0);
    }

    fn create_wand_test_batch(schema: &ArrowSchema) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "alpha alpha alpha beta",
                    "alpha beta gamma",
                    "beta gamma delta",
                    "alpha alpha",
                    "alpha",
                ])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_search_with_options_full_recall() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("alpha");
        let results = index.search_with_options(&query, SearchOptions::default());
        assert_eq!(results.len(), 4);
        for i in 1..results.len() {
            assert!(results[i - 1].score >= results[i].score);
        }
    }

    #[test]
    fn test_search_with_options_with_limit() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("alpha");
        let options = SearchOptions::new().with_limit(2);
        let results = index.search_with_options(&query, options);
        assert_eq!(results.len(), 2);

        let mut full = index.search_query(&query);
        full.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        assert_eq!(results[0].row_position, full[0].row_position);
        assert_eq!(results[1].row_position, full[1].row_position);
    }

    /// Boost makes negative scores reachable, and the factor threshold has to
    /// stay a *relaxation* at that point. Multiplying a negative k-th score by a
    /// factor below one moves the threshold toward zero — tightening the filter
    /// — which can drop every result including the actual top-k.
    #[test]
    fn boost_negative_scores_preserve_top_k_with_wand_factor() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());
        let batch = create_boost_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        // Same clause on both sides with a factor above 1 drives every match
        // negative: `positive - 2.0 * positive`.
        let query = FtsQueryExpr::boosting_with_negative(
            FtsQueryExpr::match_query("programming"),
            FtsQueryExpr::match_query("programming"),
            2.0,
        );
        let exhaustive = index.search_with_options(&query, SearchOptions::default());
        assert!(
            exhaustive.iter().all(|entry| entry.score < 0.0),
            "fixture must actually produce negative scores"
        );

        let limited = index.search_with_options(
            &query,
            SearchOptions::new().with_limit(1).with_wand_factor(0.5),
        );
        assert_eq!(limited.len(), 1, "factor pruning removed the actual top-k");
        // Compare scores, not keys: the fixture's two best documents tie, so
        // which one a stable sort surfaces is not a property of pruning.
        assert_eq!(
            limited[0].score, exhaustive[0].score,
            "the surviving result must be a best-scoring one"
        );
    }

    /// The relaxation is bit-identical to the old `anchor * factor` wherever
    /// scores are non-negative, which is every query but boost.
    #[test]
    fn relaxed_score_threshold_matches_multiplication_when_non_negative() {
        for anchor in [0.0f32, 0.25, 1.0, 12.5] {
            for factor in [0.0f32, 0.25, 0.5, 0.99] {
                assert_eq!(
                    relaxed_score_threshold(anchor, factor),
                    anchor * factor,
                    "anchor={anchor} factor={factor}"
                );
            }
        }
        // Negative anchors relax downward instead of upward.
        assert!(relaxed_score_threshold(-0.3, 0.5) < -0.3);
        assert_eq!(relaxed_score_threshold(-0.3, 1.0), -0.3);
    }

    #[test]
    fn test_search_with_options_wand_factor_pruning() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("alpha");
        let mut full = index.search_query(&query);
        full.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

        let options = SearchOptions::new().with_wand_factor(0.5);
        let results = index.search_with_options(&query, options);

        if !results.is_empty() {
            let max_score = full[0].score;
            let threshold = max_score * 0.5;
            for result in &results {
                assert!(result.score >= threshold - 0.001);
            }
        }
    }

    #[test]
    fn test_search_with_options_wand_factor_with_limit() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("alpha");
        let options = SearchOptions::new().with_limit(2).with_wand_factor(0.5);
        let results = index.search_with_options(&query, options);
        assert!(results.len() <= 2);
        if results.len() > 1 {
            assert!(results[0].score >= results[1].score);
        }
    }

    #[test]
    fn test_search_with_options_zero_limit_with_wand_factor() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("alpha");
        let options = SearchOptions::new().with_limit(0).with_wand_factor(0.5);
        let results = index.search_with_options(&query, options);
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_with_options_empty_results() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::match_query("nonexistent");
        let options = SearchOptions::new().with_limit(10).with_wand_factor(0.5);
        let results = index.search_with_options(&query, options);
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_with_options_boolean_query() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = create_wand_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let query = FtsQueryExpr::boolean()
            .should(FtsQueryExpr::match_query("alpha"))
            .should(FtsQueryExpr::match_query("beta"))
            .build();

        let options = SearchOptions::new().with_limit(3);
        let results = index.search_with_options(&query, options);
        assert!(results.len() <= 3);
        for i in 1..results.len() {
            assert!(results[i - 1].score >= results[i].score);
        }
    }

    // ====== New tests for SWMR semantics, Utf8View, memory accounting ======

    #[test]
    fn test_utf8view_insert_and_search() {
        // Mirror of test_fts_index_insert_and_search but with a Utf8View column.
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("description", DataType::Utf8View, true),
        ]));
        let index = FtsMemIndex::new(1, "description".to_string());

        let view =
            arrow_array::StringViewArray::from(vec!["hello world", "goodbye world", "hello again"]);
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(view)],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();

        assert_eq!(index.doc_count(), 3);
        assert_eq!(index.search("hello").len(), 2);
        assert_eq!(index.search("world").len(), 2);
        assert_eq!(index.search("goodbye").len(), 1);
    }

    #[test]
    fn test_memory_usage_grows_with_inserts() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());

        let empty = index.resident_bytes_exact();
        index.insert(&create_test_batch(&schema), 0).unwrap();
        let after_one = index.resident_bytes_exact();
        index
            .insert(&create_phrase_test_batch(&schema), 100)
            .unwrap();
        let after_two = index.resident_bytes_exact();

        assert!(after_one > empty, "memory should grow after first insert");
        assert!(
            after_two > after_one,
            "memory should grow after second insert"
        );
    }

    /// The term cache is charged for the table `HashMap` allocates: a
    /// power-of-two bucket count whose usable share is what `capacity()`
    /// reports. Checked against real maps across every growth step.
    #[test]
    fn test_term_cache_bytes_follows_the_table() {
        let entry = std::mem::size_of::<(Arc<str>, Arc<ArcSwap<TermSlice>>)>() + 1;
        assert_eq!(term_cache_bytes(0), 0);
        let mut cache: FxHashMap<Arc<str>, Arc<ArcSwap<TermSlice>>> = FxHashMap::default();
        for i in 0..5_000 {
            cache.insert(Arc::from(i.to_string()), TermSlice::empty_arc_swap());
            let capacity = cache.capacity();
            let buckets = (term_cache_bytes(capacity) - 16) / entry;
            assert!(
                buckets.is_power_of_two(),
                "{buckets} buckets at capacity {capacity}"
            );
            let usable = if buckets <= 8 {
                buckets - 1
            } else {
                buckets / 8 * 7
            };
            assert_eq!(
                usable, capacity,
                "{buckets} buckets do not hold capacity {capacity}"
            );
        }
    }

    /// The tail's running byte counter must stay exactly in step with the walk
    /// it replaces, including across a freeze (which swaps in a fresh tail).
    #[test]
    fn test_tail_bytes_tracks_resident_bytes() {
        let schema = create_test_schema();
        // Freeze partway through so the counter is checked on both a live tail
        // and a post-freeze one.
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(4);

        for round in 0..6 {
            let batch = if round % 2 == 0 {
                create_test_batch(&schema)
            } else {
                create_phrase_test_batch(&schema)
            };
            index.insert(&batch, round * 100).unwrap();

            index.wait_for_freezes();
            let st = index.state.load();
            assert_eq!(
                st.tail.resident_bytes_cached(),
                st.tail.resident_bytes(),
                "tail byte counter drifted from the walk at round {round}"
            );
            assert_eq!(
                index.resident_bytes(),
                index.resident_bytes_exact(),
                "index memory_size drifted from memory_usage at round {round}"
            );
        }
    }

    #[test]
    fn test_partial_doc_never_visible_phrase() {
        // A phrase query inside a single document must either match fully
        // (both phrase tokens present) or not match at all — readers must
        // never observe a half-inserted doc that contains only one of the
        // phrase tokens. Since `search_phrase` only returns rows where
        // every token's position constraint holds, any returned entry
        // implicitly proves both tokens were visible together.
        let schema = create_test_schema();
        let index = Arc::new(position_index(1, "description"));

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let idx = index.clone();
            let stop = stop.clone();
            readers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let entries = idx.search_phrase("hello world", 0);
                    for e in &entries {
                        // "hello world" appears as the doc at offset 0 of
                        // every inserted batch, whose row_offset is a
                        // multiple of 100 — so any matched row_position
                        // must be a multiple of 100 (the row_offset itself,
                        // not offset+1 or offset+2).
                        assert_eq!(
                            e.row_position % 100,
                            0,
                            "phrase 'hello world' should only match the row_offset row of each batch, but got row_position {}",
                            e.row_position
                        );
                        assert!(e.score.is_finite() && e.score >= 0.0);
                    }
                }
            }));
        }

        for i in 0..50 {
            let batch = create_test_batch(&schema);
            index.insert(&batch, (i * 100) as u64).unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        stop.store(true, Ordering::Relaxed);

        for r in readers {
            r.join().unwrap();
        }
    }

    #[test]
    fn test_swmr_visibility_torture() {
        let schema = create_test_schema();
        let index = Arc::new(FtsMemIndex::new(1, "description".to_string()));
        let stop = Arc::new(AtomicBool::new(false));

        // 8 reader threads issuing match queries.
        let mut readers = Vec::new();
        for _ in 0..8 {
            let idx = index.clone();
            let stop = stop.clone();
            readers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let r = idx.search("hello");
                    // BM25 scores must be finite and non-negative.
                    for e in &r {
                        assert!(e.score.is_finite());
                        assert!(e.score >= 0.0);
                    }
                }
            }));
        }

        // One writer thread.
        let writer = {
            let idx = index.clone();
            std::thread::spawn(move || {
                for i in 0..200 {
                    let batch = create_test_batch(&schema);
                    idx.insert(&batch, (i * 100) as u64).unwrap();
                }
            })
        };

        writer.join().unwrap();
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }

        // After all inserts, doc_count must be 200 batches × 3 rows.
        assert_eq!(index.doc_count(), 600);
    }

    #[test]
    fn test_to_index_builder_smoke() {
        // Ensure flush works on a minimal input.
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string());
        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let merges = posting_merges_on_this_thread();
        let builder = index.to_index_builder(42, 3).unwrap();
        // The builder can be consumed by callers; we just check it built.
        assert!(builder.id() > 0 || builder.id() == 42);
        // A direct call merges on the caller's thread; a flush must not.
        assert_eq!(posting_merges_on_this_thread(), merges + 1);
    }

    #[test]
    fn test_to_index_builder_supports_block_size_256() {
        let schema = create_test_schema();
        let params = InvertedIndexParams::default().block_size(256).unwrap();
        let index = FtsMemIndex::try_with_params(1, "description".to_string(), params).unwrap();
        let batch = create_test_batch(&schema);
        index.insert(&batch, 0).unwrap();

        let builder = index.to_index_builder(42, 3).unwrap();
        assert_eq!(builder.id(), 42);
    }

    #[test]
    fn test_unsupported_column_type_errors() {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("description", DataType::Int32, true),
        ]));
        let index = FtsMemIndex::new(1, "description".to_string());

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(Int32Array::from(vec![1, 2])),
            ],
        )
        .unwrap();

        let err = index.insert(&batch, 0).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("must resolve to Utf8, LargeUtf8, Utf8View, or JSON")
                && message.contains("got Int32"),
            "{err}"
        );
    }

    // ===== Partition-structured redesign =====

    /// Sorted row positions of a result set.
    fn rows(mut entries: Vec<FtsEntry>) -> Vec<u64> {
        entries.sort_by_key(|e| e.row_position);
        entries.into_iter().map(|e| e.row_position).collect()
    }

    /// An index whose 4 docs (row positions 100..104) have all been frozen
    /// into a single partition (`freeze_threshold_rows = 1`).
    fn build_test_partition_index() -> FtsMemIndex {
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(1);
        let batch = RecordBatch::try_new(
            create_test_schema(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    "apple banana",
                    "apple cherry",
                    "banana",
                    "apple apple date",
                ])),
            ],
        )
        .unwrap();
        index.insert(&batch, 100).unwrap();
        index.wait_for_freezes();
        index
    }

    #[test]
    fn test_partition_build_and_search() {
        let index = build_test_partition_index();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 1, "the batch should have frozen");
        assert_eq!(st.tail.visible_count(), 0, "the tail should be empty");

        let p = &st.partitions[0];
        assert_eq!(p.doc_count(), 4);
        assert_eq!(p.total_tokens(), 8); // 2 + 2 + 1 + 3
        // Term dictionary stores the *tokenized* form, so probe via the
        // configured tokenizer rather than the raw word.
        let tok = |w: &str| index.tokenize_for_search(w).pop().unwrap();
        assert_eq!(p.token_df(&tok("apple")), 3);
        assert_eq!(p.token_df(&tok("banana")), 2);
        assert_eq!(p.token_df("definitely_missing"), 0);

        // Searching the index must return the partition's row positions.
        assert_eq!(rows(index.search("apple")), vec![100, 101, 103]);
        assert_eq!(rows(index.search("banana")), vec![100, 102]);
        assert_eq!(rows(index.search("date")), vec![103]);
        assert!(index.search("definitely_missing").is_empty());
    }

    #[test]
    fn test_partition_and_query_short_circuits_missing_term() {
        let index = build_test_partition_index();
        let st = index.state.load_full();
        let p = &st.partitions[0];
        let apple = index.tokenize_for_search("apple").pop().unwrap();
        // "apple" is present -> an OR search over it matches.
        let or_scorer = build_scorer(&st.snapshot(), std::slice::from_ref(&apple), true);
        let or_hits = p.search_match(std::slice::from_ref(&apple), Operator::Or, &or_scorer);
        assert_eq!(or_hits.len(), 3);
        // Adding an absent term to an AND query short-circuits to nothing.
        let and_tokens = vec![apple, "definitely_missing".to_string()];
        let and_scorer = build_scorer(&st.snapshot(), &and_tokens, true);
        let and_hits = p.search_match(&and_tokens, Operator::And, &and_scorer);
        assert!(and_hits.is_empty());
    }

    #[test]
    fn test_freeze_produces_multiple_partitions() {
        // freeze_threshold_rows = 3 with 3-row batches => one partition per
        // batch insert.
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(3);
        for i in 0..5 {
            index
                .insert(&create_test_batch(&schema), (i * 100) as u64)
                .unwrap();
        }
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 5, "every batch should have frozen");
        assert_eq!(st.tail.visible_count(), 0);
        assert_eq!(index.doc_count(), 15);

        // "hello" appears in docs 0 and 2 of every batch; "world" in 0 and 1.
        assert_eq!(
            rows(index.search("hello")),
            vec![0, 2, 100, 102, 200, 202, 300, 302, 400, 402]
        );
        assert_eq!(
            rows(index.search("world")),
            vec![0, 1, 100, 101, 200, 201, 300, 301, 400, 401]
        );
        assert!(index.search("definitely_missing").is_empty());
        // Every score must be finite and positive.
        for e in index.search("world") {
            assert!(e.score.is_finite() && e.score > 0.0);
        }
    }

    #[test]
    fn test_search_spans_partitions_and_tail() {
        // freeze_threshold_rows = 5, 3-row batches: batch 1 -> tail(3);
        // batch 2 -> tail(6) freezes -> partition(6); batch 3 -> tail(3).
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(5);
        index.insert(&create_test_batch(&schema), 0).unwrap();
        index.insert(&create_test_batch(&schema), 100).unwrap();
        index.insert(&create_test_batch(&schema), 200).unwrap();
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 1, "the first two batches froze");
        assert_eq!(st.tail.visible_count(), 1, "the third batch is in the tail");
        assert_eq!(index.doc_count(), 9);

        // Results must merge the partition (rows 0..200) and the tail (200..).
        assert_eq!(rows(index.search("hello")), vec![0, 2, 100, 102, 200, 202]);
        assert_eq!(rows(index.search("goodbye")), vec![1, 101, 201]);
    }

    #[test]
    fn test_flush_merges_partitions_and_tail() {
        // A frozen partition plus a live tail must all reach the builder.
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(5);
        index.insert(&create_test_batch(&schema), 0).unwrap();
        index.insert(&create_test_batch(&schema), 100).unwrap();
        index.insert(&create_test_batch(&schema), 200).unwrap();
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 1);
        assert_eq!(st.tail.visible_count(), 1);

        let builder = index.to_index_builder(7, 300).unwrap();
        assert_eq!(builder.id(), 7);
        // A non-empty builder proves the partition and the tail both reached
        // the flush; end-to-end flush correctness is covered by the MemTable
        // flush integration tests.
        assert!(
            !builder.is_empty(),
            "9 docs across partition + tail must flush"
        );
    }

    #[test]
    fn test_phrase_across_partitions() {
        let schema = create_test_schema();
        let index = position_index(1, "description").with_freeze_threshold_rows(3);
        // Each batch has "hello world" at its row_offset row.
        for i in 0..4 {
            index
                .insert(&create_test_batch(&schema), (i * 100) as u64)
                .unwrap();
        }
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 4);
        // The phrase must be found in every partition.
        assert_eq!(
            rows(index.search_phrase("hello world", 0)),
            vec![0, 100, 200, 300]
        );
        // A phrase not present anywhere returns nothing.
        assert!(index.search_phrase("world hello", 0).is_empty());
    }

    /// Phrase scores are exact BM25 sums on both the partition and the tail
    /// path. Row 1 has different frequencies for the two tokens, so pairing a
    /// token's weight with the other token's frequency changes its score.
    #[rstest]
    #[case::partition(3, 1)]
    #[case::tail(usize::MAX, 0)]
    fn test_phrase_exact_bm25_scores(
        #[case] freeze_threshold_rows: usize,
        #[case] partitions: usize,
    ) {
        let schema = create_test_schema();
        let index =
            position_index(1, "description").with_freeze_threshold_rows(freeze_threshold_rows);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "alpha beta",
                    "beta alpha beta gamma delta epsilon omega",
                    "alpha beta alpha beta",
                    "alpha gamma delta alpha",
                    "sigma tau omega",
                ])),
            ],
        )
        .unwrap();
        index.insert(&batch, 0).unwrap();
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), partitions);

        let entries = index.search_phrase("alpha beta", 0);
        assert_eq!(rows(entries.clone()), vec![0, 1, 2]);

        // Corpus stats the query scorer sees: 5 docs, 20 tokens total;
        // "alpha" occurs in 4 docs, "beta" in 3.
        let scorer = MemBM25Scorer::new(
            20,
            5,
            HashMap::from([("alpha".to_string(), 4), ("beta".to_string(), 3)]),
        );
        // Bit-exact: query_weight(token) * doc_weight(freq, doc_length),
        // summed over the tokens.
        let expected = |fa: u32, fb: u32, dl: u32| {
            scorer.query_weight("alpha") * scorer.doc_weight(fa, dl)
                + scorer.query_weight("beta") * scorer.doc_weight(fb, dl)
        };
        let by_row: HashMap<u64, f32> = entries.iter().map(|e| (e.row_position, e.score)).collect();
        assert_eq!(by_row[&0], expected(1, 1, 2));
        assert_eq!(by_row[&1], expected(1, 2, 7));
        assert_eq!(by_row[&2], expected(2, 2, 4));
    }

    #[test]
    fn test_merge_caps_partition_count() {
        // freeze_threshold_rows = 1 freezes every 3-row batch; past
        // MAX_PARTITIONS (32) the partitions are merged into one.
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(1);
        for i in 0..40 {
            index
                .insert(&create_test_batch(&schema), (i * 100) as u64)
                .unwrap();
        }
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert!(
            st.partitions.len() <= FtsMemIndex::MAX_PARTITIONS,
            "partition count {} should be capped",
            st.partitions.len()
        );
        assert_eq!(index.doc_count(), 120);
        // Merge must preserve every posting: "hello" hits 2 docs per batch.
        assert_eq!(index.search("hello").len(), 80);
        for e in index.search("hello") {
            assert!(e.score.is_finite() && e.score > 0.0);
        }
    }

    #[test]
    fn test_include_tail_option_and_flush() {
        let schema = create_test_schema();
        // threshold 5 with 3-row batches: batch@0 stays in tail; batch@100
        // pushes the tail to 6 and freezes both; batch@200 stays in the tail.
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(5);
        index.insert(&create_test_batch(&schema), 0).unwrap();
        index.insert(&create_test_batch(&schema), 100).unwrap();
        index.insert(&create_test_batch(&schema), 200).unwrap();
        let immutable = SearchOptions::new().with_include_tail(false);
        let match_hello = FtsQueryExpr::match_query("hello");

        // Read-your-writes (default) sees all three batches (2 "hello"/batch).
        assert_eq!(index.search("hello").len(), 6);
        // Immutable-only sees only the two frozen batches.
        assert_eq!(
            index
                .search_with_options(&match_hello, immutable.clone())
                .len(),
            4
        );
        // Flushing the tail makes it immutable; immutable-only now sees all.
        index.flush();
        assert_eq!(index.search_with_options(&match_hello, immutable).len(), 6);
        assert_eq!(index.search("hello").len(), 6);
    }

    #[test]
    fn test_block_impacts_frontier_is_tight_and_sound() {
        // The Pareto (freq, dl) frontier must dominate every input pair (sound
        // upper bound) and contain no dominated pair (minimal/tight).
        let dominates = |a: (u32, u32), b: (u32, u32)| a.0 >= b.0 && a.1 <= b.1;
        let cases: Vec<Vec<(u32, u32)>> = vec![
            vec![(3, 10), (1, 5), (2, 8), (5, 20), (1, 4)],
            vec![(1, 100); 5], // all identical => single frontier point
            vec![(9, 2)],      // single doc
            vec![(1, 9), (2, 8), (3, 7), (4, 6), (5, 5)], // fully Pareto-optimal
        ];
        for input in cases {
            let mut pairs = input.clone();
            let frontier = block_impacts(&mut pairs);
            assert!(!frontier.is_empty());
            // Soundness: every input pair is dominated by some frontier pair.
            for &p in &input {
                let dl = (p.0, p.1.max(1));
                assert!(
                    frontier.iter().any(|&f| dominates(f, dl)),
                    "{p:?} not dominated by frontier {frontier:?}"
                );
            }
            // Tightness: no frontier pair dominates another.
            for (i, &a) in frontier.iter().enumerate() {
                for (j, &b) in frontier.iter().enumerate() {
                    assert!(
                        i == j || !dominates(a, b),
                        "frontier not minimal: {frontier:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_multi_term_wand_and_tail_skip_match_exhaustive() {
        // Multi-term OR across frozen partitions + a non-empty tail. The
        // block-max-pruned WAND (limited) + tail-skip must return the same
        // top-k scores as the exhaustive (unlimited) scan.
        let schema = create_test_schema();
        // threshold 5 with 3-row batches leaves the last batch in the tail.
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(5);
        for i in 0..5 {
            index
                .insert(&create_test_batch(&schema), (i * 100) as u64)
                .unwrap();
        }
        let query = FtsQueryExpr::match_query("hello world");
        let mut exhaustive = index.search_query(&query);
        exhaustive.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        for k in [1usize, 3, 10] {
            // Tail-skip is only an optimization: pruning the tail (default) and
            // forcing a full tail scan must both equal the exhaustive top-k.
            for tail_skip in [true, false] {
                let limited = index.search_with_options(
                    &query,
                    SearchOptions::new().with_limit(k).with_tail_skip(tail_skip),
                );
                let mut got: Vec<f32> = limited.iter().map(|e| e.score).collect();
                got.sort_by(|a, b| b.partial_cmp(a).unwrap());
                let want: Vec<f32> = exhaustive.iter().take(k).map(|e| e.score).collect();
                assert_eq!(got.len(), want.len(), "k={k} tail_skip={tail_skip}");
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "k={k} tail_skip={tail_skip}: {g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_multi_term_wand_prune_keeps_multi_match_docs() {
        // Regression: the block-max prune must bound a pivot doc by *every* lane
        // positioned at it (the same set the scorer sums), not just lanes up to
        // the pivot index. A doc matching several query terms is high-scoring
        // but has contributing lanes that can sort *after* the pivot; bounding
        // only `lanes[..=pivot]` under-counts its score and unsoundly skips it,
        // dropping true top-k results (silent recall loss on OR queries).
        //
        // Needs a corpus rich in multi-term-match docs across frozen partitions
        // (so block-max applies) with a warm threshold — a small fixed corpus
        // never exercises the faulty branch.
        let schema = create_test_schema();
        // A 12-word vocab with Zipfian inclusion + skewed per-term frequencies:
        // query terms have very different df/idf and per-doc tf, so a contributing
        // lane's `ub` can be small enough to sort it *after* the pivot. Generated
        // from a deterministic LCG so the case is reproducible without `rand`.
        let vocab: Vec<String> = (0..12).map(|i| format!("w{i}")).collect();
        let make_batch = |start: i32, count: i32| -> RecordBatch {
            let ids: Vec<i32> = (start..start + count).collect();
            let texts: Vec<String> = (start..start + count)
                .map(|i| {
                    let mut rng = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
                    let mut next = || {
                        rng = rng
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (rng >> 33) as u32
                    };
                    let mut words: Vec<&str> = Vec::new();
                    for (j, w) in vocab.iter().enumerate() {
                        // Rarer words (higher j) included less often; when present,
                        // a skewed term frequency (larger for low j).
                        if next() % (j as u32 + 2) == 0 {
                            let reps = 1 + (next() % (8u32.saturating_sub(j as u32 / 2).max(1)));
                            for _ in 0..reps {
                                words.push(w);
                            }
                        }
                    }
                    if words.is_empty() {
                        words.push(&vocab[0]);
                    }
                    words.join(" ")
                })
                .collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(texts)),
                ],
            )
            .unwrap()
        };

        // 40 freezes of 100 docs (threshold 250) => multiple multi-block
        // partitions (so a block's max_freq differs from the partition max,
        // making the block bound straddle the threshold) plus a live tail.
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(250);
        for b in 0..40 {
            index
                .insert(&make_batch(b * 100, 100), (b * 100) as u64)
                .unwrap();
        }
        index.wait_for_freezes();
        assert!(index.state.load_full().partitions.len() >= 2);

        // Sweep every common+common and common+rare pair/triple so the lanes have
        // a wide spread of upper bounds — the condition that exposes the prune.
        let mut queries: Vec<String> = Vec::new();
        for a in 0..6 {
            for b in (a + 1)..8 {
                queries.push(format!("w{a} w{b}"));
                for c in (b + 1)..10 {
                    queries.push(format!("w{a} w{b} w{c}"));
                }
            }
        }
        for query_text in &queries {
            let query = FtsQueryExpr::match_query(query_text.as_str());
            let mut exhaustive = index.search_query(&query);
            exhaustive.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
            for k in [1usize, 5, 10, 25] {
                let limited = index.search_with_options(&query, SearchOptions::new().with_limit(k));
                let mut got: Vec<f32> = limited.iter().map(|e| e.score).collect();
                got.sort_by(|a, b| b.partial_cmp(a).unwrap());
                let want: Vec<f32> = exhaustive.iter().take(k).map(|e| e.score).collect();
                assert_eq!(got.len(), want.len(), "q={query_text:?} k={k}");
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "q={query_text:?} k={k}: WAND returned {g}, exhaustive top-k has {w} \
                         (block-max prune dropped a higher-scoring multi-term-match doc)"
                    );
                }
            }
        }
    }

    #[test]
    fn test_background_tiered_merge_reduces_partition_count() {
        // 16 single-batch freezes (freeze_threshold_rows = 1) make 16 tiny
        // same-tier partitions. The tiered merge (MERGE_FACTOR = 8) runs in the
        // background and is installed with a later published partition. Total inserts
        // stay below MAX_PARTITIONS (32), so any reduction is from the tier
        // merge — not the synchronous safety-net collapse.
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(1);
        for i in 0..16 {
            index
                .insert(&create_test_batch(&schema), (i * 100) as u64)
                .unwrap();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut total = 16u64;
        while index.state.load().partitions.len() >= 16
            && total < 30
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(5));
            index
                .insert(&create_test_batch(&schema), total * 100)
                .unwrap();
            total += 1;
        }
        let parts = index.state.load().partitions.len();
        assert!(
            parts < 16,
            "background tier merge should reduce partitions below 16, got {parts}"
        );
        // Merge is doc-preserving: counts are exact regardless of timing.
        assert_eq!(index.doc_count(), total as usize * 3);
        assert_eq!(index.search("hello").len(), total as usize * 2);
        for e in index.search("hello") {
            assert!(e.score.is_finite() && e.score > 0.0);
        }
    }

    #[test]
    fn test_freeze_during_concurrent_search() {
        // Searches running concurrently with freezes must never observe a
        // doc twice or miss one: every result row is valid and scored.
        let schema = create_test_schema();
        let index =
            Arc::new(FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(6));
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let idx = index.clone();
            let stop = stop.clone();
            readers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    for e in idx.search("world") {
                        // "world" only ever appears in docs 0 and 1 of a
                        // batch, whose row_offset is a multiple of 100.
                        assert!(e.row_position % 100 < 2);
                        assert!(e.score.is_finite() && e.score >= 0.0);
                    }
                }
            }));
        }
        for i in 0..60 {
            index
                .insert(&create_test_batch(&schema), (i * 100) as u64)
                .unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }
        assert_eq!(index.doc_count(), 180);
        assert_eq!(index.search("world").len(), 120);
    }

    /// Hold `index`'s background partition builds: each waits for a message on
    /// the returned sender, and dropping the sender releases them all.
    fn hold_freezes(index: &FtsMemIndex) -> std::sync::mpsc::Sender<()> {
        let (release, hold) = std::sync::mpsc::channel();
        *index.freezer.hooks.hold.lock().unwrap() = Some(hold);
        release
    }

    /// The postings and documents a flush of `index` writes, without the token
    /// map (a `HashMap`, whose `Debug` order varies).
    fn flushed_postings(index: &FtsMemIndex, total_rows: usize) -> String {
        let builder = format!("{:?}", index.to_index_builder(0, total_rows).unwrap());
        builder.split_once("posting_lists:").unwrap().1.to_string()
    }

    #[test]
    fn test_freeze_does_not_wait_for_partition_build() {
        let schema = create_test_schema();
        // threshold 5 with 3-row batches: batch@100 fills the tail, which is
        // frozen while its build is held; batch@200 goes to a fresh tail.
        let index = position_index(1, "description").with_freeze_threshold_rows(5);
        let reference = position_index(1, "description").with_freeze_threshold_rows(usize::MAX);
        let release = hold_freezes(&index);
        for offset in [0, 100, 200] {
            index.insert(&create_test_batch(&schema), offset).unwrap();
            reference
                .insert(&create_test_batch(&schema), offset)
                .unwrap();
        }
        let st = index.state.load_full();
        assert!(st.partitions.is_empty(), "the build is held");
        assert_eq!(st.frozen.len(), 1);
        assert_eq!(st.frozen[0].doc_count(), 6);
        assert_eq!(st.tail.doc_count(), 3);
        drop(st);

        let hello = FtsQueryExpr::match_query("hello");
        let partition_only = SearchOptions::new().with_include_tail(false);
        let scores = |index: &FtsMemIndex| -> Vec<(u64, f32)> {
            let mut entries: Vec<(u64, f32)> = index
                .search("hello")
                .into_iter()
                .map(|e| (e.row_position, e.score))
                .collect();
            entries.sort_by_key(|(row, _)| *row);
            entries
        };
        let expected_scores = scores(&reference);
        let check = |stage: &str| {
            // Every document once, scored with the same corpus statistics.
            let got = scores(&index);
            assert_eq!(got.len(), expected_scores.len(), "{stage}");
            for ((row, score), (want_row, want_score)) in got.iter().zip(&expected_scores) {
                assert_eq!(row, want_row, "{stage}");
                assert!((score - want_score).abs() <= 1e-5 * want_score, "{stage}");
            }
            assert_eq!(
                rows(index.search_phrase("hello world", 0)),
                vec![0, 100, 200],
                "{stage}"
            );
            // Frozen rows count as frozen even before their partition exists.
            assert_eq!(
                rows(index.search_with_options(&hello, partition_only.clone())),
                vec![0, 2, 100, 102],
                "{stage}"
            );
            assert_eq!(
                flushed_postings(&index, 203),
                flushed_postings(&reference, 203),
                "{stage}"
            );
            assert_eq!(index.doc_count(), 9, "{stage}");
            assert_eq!(index.entry_count(), reference.entry_count(), "{stage}");
        };
        check("pending");

        drop(release);
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 1);
        assert!(st.frozen.is_empty());
        drop(st);
        check("published");
    }

    #[test]
    fn test_search_across_pending_freezes_with_concurrent_readers() {
        let schema = create_test_schema();
        let index =
            Arc::new(FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(6));
        let release = hold_freezes(&index);
        let inserted = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let (index, inserted, stop) = (index.clone(), inserted.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut checks = 0;
                    while checks == 0 || !stop.load(Ordering::SeqCst) {
                        let done = inserted.load(Ordering::SeqCst) as u64;
                        // "world" is in docs 0 and 1 of every batch.
                        let found = rows(index.search("world"));
                        let distinct: BTreeSet<u64> = found.iter().copied().collect();
                        assert_eq!(distinct.len(), found.len(), "a document came back twice");
                        assert!(found.iter().all(|row| row % 100 < 2));
                        for batch in 0..done {
                            assert!(
                                distinct.contains(&(batch * 100))
                                    && distinct.contains(&(batch * 100 + 1)),
                                "batch {batch} is missing"
                            );
                        }
                        checks += 1;
                    }
                    checks
                })
            })
            .collect();
        let insert = |batch: u64| {
            index
                .insert(&create_test_batch(&schema), batch * 100)
                .unwrap();
            inserted.fetch_add(1, Ordering::SeqCst);
        };
        // Two freezes queue behind the held build while the readers run.
        for batch in 0..5 {
            insert(batch);
        }
        assert_eq!(index.state.load().frozen.len(), 2);
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(release);
        for batch in 5..60 {
            insert(batch);
        }
        stop.store(true, Ordering::SeqCst);
        for reader in readers {
            assert!(reader.join().unwrap() > 0);
        }
        index.wait_for_freezes();
        assert!(index.state.load().frozen.is_empty());
        assert_eq!(index.doc_count(), 180);
        assert_eq!(index.search("world").len(), 120);
    }

    #[test]
    fn test_background_freeze_publish_installs_finished_merge() {
        let schema = create_test_schema();
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(1);
        // Eight same-tier partitions: publishing the eighth starts a tiered
        // merge.
        for batch in 0..8 {
            index
                .insert(&create_test_batch(&schema), batch * 100)
                .unwrap();
            index.wait_for_freezes();
        }
        assert_eq!(index.state.load().partitions.len(), 8);
        assert!(index.merge.lock().unwrap().is_some());

        // A freeze queued while the merge runs; the merge finishes first.
        let release = hold_freezes(&index);
        index.insert(&create_test_batch(&schema), 800).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while index
            .merge
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|merge| merge.result.is_none())
        {
            assert!(Instant::now() < deadline, "the tiered merge did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let expected: Vec<u64> = (0..9).flat_map(|b| [b * 100, b * 100 + 2]).collect();
        assert_eq!(rows(index.search("hello")), expected);

        // Publishing the frozen tail's partition installs the merge with it.
        drop(release);
        index.wait_for_freezes();
        let st = index.state.load_full();
        assert_eq!(
            st.partitions.len(),
            2,
            "the merged partition and the new one"
        );
        assert!(st.frozen.is_empty());
        drop(st);
        assert!(index.merge.lock().unwrap().is_none());
        assert_eq!(rows(index.search("hello")), expected);
        assert_eq!(index.doc_count(), 27);
    }

    #[test]
    fn test_full_freeze_queue_falls_back_when_builds_fail() {
        let schema = create_test_schema();
        let index =
            Arc::new(FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(3));
        let release = hold_freezes(&index);
        // Two freezes fill the queue without waiting for the held build.
        index.insert(&create_test_batch(&schema), 0).unwrap();
        index.insert(&create_test_batch(&schema), 100).unwrap();
        assert_eq!(index.state.load().frozen.len(), 2);

        // A third freeze waits while the worker is still running...
        let writer = {
            let index = index.clone();
            let batch = create_test_batch(&schema);
            std::thread::spawn(move || index.insert(&batch, 200))
        };
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(
            !writer.is_finished(),
            "a freeze must wait while the queue is full"
        );
        // ...and once the build fails, freezes synchronously, which fails too.
        index.freezer.hooks.fail.store(true, Ordering::Relaxed);
        release.send(()).unwrap();
        let err = writer.join().unwrap().unwrap_err();
        assert!(
            err.to_string()
                .contains("injected FTS partition build failure"),
            "{err}"
        );

        // Nothing is lost: both frozen tails and the new batch stay searchable.
        let st = index.state.load_full();
        assert!(st.partitions.is_empty());
        assert_eq!(st.frozen.len(), 2);
        assert_eq!(st.tail.doc_count(), 3);
        drop(st);
        let expected = vec![0, 2, 100, 102, 200, 202];
        assert_eq!(rows(index.search("hello")), expected);
        let hello = FtsQueryExpr::match_query("hello");
        let partition_only = SearchOptions::new().with_include_tail(false);
        assert_eq!(
            rows(index.search_with_options(&hello, partition_only.clone())),
            vec![0, 2, 100, 102]
        );

        // Once builds succeed again, a flush folds every tail into partitions.
        index.freezer.hooks.fail.store(false, Ordering::Relaxed);
        index.flush();
        let st = index.state.load_full();
        assert_eq!(st.partitions.len(), 3);
        assert!(st.frozen.is_empty());
        assert_eq!(st.tail.visible_count(), 0);
        drop(st);
        assert_eq!(
            rows(index.search_with_options(&hello, partition_only)),
            expected
        );
        assert_eq!(index.doc_count(), 9);
    }

    #[test]
    fn test_limited_search_returns_exact_top_k_across_partitions() {
        // Regression: a limited `search_with_options` over many partitions
        // must still return the *exact* global top-k. Per-partition WAND must
        // not prune by a limit it cannot bound (in-memory posting lists carry
        // no `max_score`), or valid top-k docs are silently dropped.
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(2);
        // 8 docs (4 batches of 2) -> 4 partitions. "lion" appears with tf
        // 1..=6, so the 6 matching docs have strictly distinct BM25 scores.
        let texts = [
            ["lion", "lion lion"],
            ["lion lion lion", "lion lion lion lion"],
            ["cat", "lion lion lion lion lion"],
            ["lion lion lion lion lion lion", "dog"],
        ];
        for (b, pair) in texts.iter().enumerate() {
            let batch = RecordBatch::try_new(
                create_test_schema(),
                vec![
                    Arc::new(Int32Array::from(vec![0, 1])),
                    Arc::new(StringArray::from(pair.to_vec())),
                ],
            )
            .unwrap();
            index.insert(&batch, (b * 100) as u64).unwrap();
        }
        index.wait_for_freezes();
        assert_eq!(index.state.load_full().partitions.len(), 4);

        // Exact full ranking via the unbounded search path.
        let mut full = index.search("lion");
        full.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        assert_eq!(full.len(), 6);

        // The limited top-3 must equal the first 3 of the full ranking.
        let limited = index.search_with_options(
            &FtsQueryExpr::match_query("lion"),
            SearchOptions::new().with_limit(3),
        );
        assert_eq!(limited.len(), 3);
        let got: Vec<u64> = limited.iter().map(|e| e.row_position).collect();
        let expected: Vec<u64> = full.iter().take(3).map(|e| e.row_position).collect();
        assert_eq!(got, expected, "limited search must return the exact top-3");
    }

    #[test]
    fn test_wand_topk_matches_exact_full_scan() {
        // WAND must produce the exact same top-k as an unbounded scan, at a
        // scale where pruning genuinely engages. 40 docs across ~8 partitions;
        // "alpha" appears with tf 1..=40, giving 40 strictly distinct scores.
        let index = FtsMemIndex::new(1, "description".to_string()).with_freeze_threshold_rows(5);
        for i in 0..40u64 {
            let text = "alpha ".repeat((i + 1) as usize);
            let batch = RecordBatch::try_new(
                create_test_schema(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(StringArray::from(vec![text.as_str()])),
                ],
            )
            .unwrap();
            index.insert(&batch, i).unwrap();
        }
        index.wait_for_freezes();
        assert!(index.state.load_full().partitions.len() >= 2);

        // Exact ranking from the unbounded path.
        let mut full = index.search("alpha");
        assert_eq!(full.len(), 40);
        full.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap()
                .then(a.row_position.cmp(&b.row_position))
        });

        // For several k, WAND-pruned top-k must equal the exact top-k.
        for k in [1usize, 3, 10, 25, 40, 50] {
            let limited = index.search_with_options(
                &FtsQueryExpr::match_query("alpha"),
                SearchOptions::new().with_limit(k),
            );
            let expect_len = k.min(40);
            assert_eq!(limited.len(), expect_len, "k={k}");
            let got: Vec<u64> = limited.iter().map(|e| e.row_position).collect();
            let expected: Vec<u64> = full
                .iter()
                .take(expect_len)
                .map(|e| e.row_position)
                .collect();
            assert_eq!(got, expected, "WAND top-{k} must equal the exact top-{k}");
        }
    }

    #[test]
    fn test_bitpack_read_at_random_access() {
        // Pack a stream, then random-access arbitrary [s, s+n) ranges.
        let vals: Vec<u32> = (0..200u32).map(|i| (i * 7 + 3) % 1000).collect();
        let width = bit_width(*vals.iter().max().unwrap());
        let mut buf = Vec::new();
        bitpack_put(&mut buf, &vals, width);
        for &(s, n) in &[(0usize, 5usize), (1, 1), (63, 10), (130, 70), (199, 1)] {
            let mut out = Vec::new();
            bitpack_read_at(&buf, 0, s, n, width, &mut out);
            assert_eq!(out, &vals[s..s + n], "s={s} n={n}");
        }
    }

    #[test]
    fn test_bitpack_roundtrip() {
        // Cover width 0 (all-zero), sub-byte, byte-crossing, and full widths.
        let cases: [(Vec<u32>, u8); 6] = [
            (vec![0u32; 5], 0),
            (vec![0, 1, 0, 1, 1, 0, 1], 1),
            (vec![3, 0, 7, 5, 2, 6, 1, 4], 3),
            (vec![200, 17, 255, 0, 130], 8),
            (vec![1000, 5, 65535, 42], 16),
            (vec![1, u32::MAX, 0, 123_456_789], 32),
        ];
        for (values, width) in &cases {
            let mut buf = Vec::new();
            bitpack_put(&mut buf, values, *width);
            assert_eq!(
                buf.len(),
                bitpack_len(values.len(), *width),
                "width={width}"
            );
            let mut out = Vec::new();
            bitpack_get(&buf, 0, values.len(), *width, &mut out);
            assert_eq!(&out, values, "width={width}");
        }
    }

    #[test]
    fn test_posting_cursor_codec_roundtrip() {
        // One term spanning 3 blocks (300 docs), varied freqs + positions.
        let mut docs = DocSet::default();
        let mut docs_for_term: Vec<(u32, u32, Vec<u32>)> = Vec::new();
        for d in 0..300u32 {
            docs.append(1000 + d as u64, (d % 7) + 1);
            let freq = (d % 5) + 1;
            let positions: Vec<u32> = (0..freq).map(|p| p * 3).collect();
            docs_for_term.push((d, freq, positions));
        }
        let part = build_partition(vec![(Arc::from("term"), docs_for_term.clone())], docs);

        // Full iteration must reproduce the input exactly.
        let mut c = PostingCursor::new(&part, 0);
        for (d, f, pos) in &docs_for_term {
            assert_eq!(c.doc(), Some(*d));
            assert_eq!(c.freq(), *f);
            assert_eq!(c.positions(), pos.as_slice());
            c.advance();
        }
        assert_eq!(c.doc(), None, "cursor exhausted after the last doc");

        // skip_to must land correctly across and within block boundaries.
        for &(target, expect) in &[
            (5u32, Some(5u32)), // within block 0
            (128, Some(128)),   // exact block-1 boundary
            (200, Some(200)),   // within block 1
            (299, Some(299)),   // last doc
            (300, None),        // past the end
        ] {
            let mut c = PostingCursor::new(&part, 0);
            c.skip_to(target);
            assert_eq!(c.doc(), expect, "skip_to({target})");
        }
        // Sequential skips on one cursor.
        let mut c = PostingCursor::new(&part, 0);
        c.skip_to(100);
        assert_eq!(c.doc(), Some(100));
        c.skip_to(260);
        assert_eq!(c.doc(), Some(260));
    }
}

/// Parallel (`insert_rows`) vs serial (`insert_batch`) ingest equivalence, and
/// an ignored ingest-throughput micro-benchmark.
#[cfg(test)]
mod parallel_insert_tests {
    use super::*;
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{ArrayRef, StringArray};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_index::scalar::inverted::DocumentGranularity;
    use rstest::rstest;
    use std::time::Instant;

    /// Deterministic xorshift64* generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Synthetic English-like vocabulary: a few real (incl. stop) words plus
    /// pseudo-words built from syllables, picked with a Zipf-ish skew.
    struct Corpus {
        vocab: Vec<String>,
        rng: Rng,
    }

    impl Corpus {
        fn new(seed: u64, vocab_size: usize) -> Self {
            const COMMON: &[&str] = &[
                "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with",
                "learning", "students", "running", "runs", "water", "history", "science",
            ];
            const SYLLABLES: &[&str] = &[
                "ka", "lo", "mi", "ter", "son", "pra", "vel", "dun", "ex", "qui", "ra", "to",
                "ing", "ed", "ness", "al", "ous", "be", "con", "re", "st", "an", "or", "ly",
            ];
            let mut rng = Rng(seed | 1);
            let mut vocab: Vec<String> = COMMON.iter().map(|w| w.to_string()).collect();
            while vocab.len() < vocab_size {
                let n = 1 + rng.below(4) as usize;
                let word: String = (0..n)
                    .map(|_| SYLLABLES[rng.below(SYLLABLES.len() as u64) as usize])
                    .collect();
                vocab.push(word);
            }
            Self { vocab, rng }
        }

        fn word(&mut self) -> &str {
            // Squaring a uniform draw skews toward low (common) ranks.
            let u = self.rng.below(1 << 20) as f64 / (1u64 << 20) as f64;
            let idx = ((u * u * u) * self.vocab.len() as f64) as usize;
            &self.vocab[idx.min(self.vocab.len() - 1)]
        }

        fn document(&mut self, max_words: u64) -> String {
            let words = self.rng.below(max_words + 1);
            let mut text = String::new();
            for i in 0..words {
                if i > 0 {
                    text.push(if self.rng.below(12) == 0 { '.' } else { ' ' });
                    text.push(' ');
                }
                let w = self.word().to_string();
                text.push_str(&w);
            }
            text
        }

        /// Row-granularity batch: nulls, empty / stop-word-only (zero token)
        /// rows, and documents of varying length.
        fn text_batch(&mut self, rows: usize, max_words: u64) -> RecordBatch {
            let values: Vec<Option<String>> = (0..rows)
                .map(|_| match self.rng.below(20) {
                    0 => None,
                    1 => Some(String::new()),
                    2 => Some("the of and".to_string()),
                    _ => Some(self.document(max_words)),
                })
                .collect();
            let schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "text",
                DataType::Utf8,
                true,
            )]));
            RecordBatch::try_new(
                schema,
                vec![Arc::new(StringArray::from(values)) as ArrayRef],
            )
            .unwrap()
        }

        /// List-element batch: each row a list of short documents, some empty.
        fn list_batch(&mut self, rows: usize) -> RecordBatch {
            let mut builder = ListBuilder::new(StringBuilder::new());
            for _ in 0..rows {
                if self.rng.below(15) == 0 {
                    builder.append_null();
                    continue;
                }
                for _ in 0..self.rng.below(4) {
                    if self.rng.below(6) == 0 {
                        builder.values().append_value("");
                    } else {
                        let doc = self.document(12);
                        builder.values().append_value(doc);
                    }
                }
                builder.append(true);
            }
            let list = builder.finish();
            let schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "tags",
                list.data_type().clone(),
                true,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(list) as ArrayRef]).unwrap()
        }
    }

    type ChunkState = (usize, Vec<u64>, Vec<u32>, u32, Option<(Vec<u32>, Vec<u32>)>);

    /// Every observable piece of index state, in a comparable form.
    #[derive(Debug, PartialEq)]
    struct IndexDump {
        partitions: Vec<PartitionDump>,
        tail_terms: Vec<(String, Vec<ChunkState>)>,
        tail_batches: Vec<(usize, u64, Vec<(DocumentKey, u32)>)>,
        tail_visible: usize,
        tail_doc_count: u64,
        tail_total_tokens: u64,
        tail_next_position: usize,
    }

    #[derive(Debug, PartialEq)]
    struct PartitionDump {
        term_fst: Vec<u8>,
        postings: Vec<(u32, u32, u32)>,
        block_bytes: Vec<u8>,
        doc_freq_data: Vec<u8>,
        pos_data: Vec<u8>,
        docs: Vec<(DocumentKey, u32)>,
        total_tokens: u64,
    }

    fn dump(index: &FtsMemIndex) -> IndexDump {
        index.wait_for_freezes();
        let st = index.state.load_full();
        let partitions = st
            .partitions
            .iter()
            .map(|p| PartitionDump {
                term_fst: p.term_fst.as_fst().as_bytes().to_vec(),
                postings: p
                    .postings
                    .iter()
                    .map(|r| (r.meta_offset, r.block_count, r.doc_count))
                    .collect(),
                block_bytes: p.block_bytes.to_vec(),
                doc_freq_data: p.doc_freq_data.to_vec(),
                pos_data: p.pos_data.to_vec(),
                docs: (0..p.docs.len() as u32)
                    .map(|d| (doc_set_key(&p.docs, d), p.docs.num_tokens(d)))
                    .collect(),
                total_tokens: p.docs.total_tokens_num(),
            })
            .collect();
        let tail = &st.tail;
        let snap = tail.snapshot();
        let tail_terms = tail
            .terms
            .iter()
            .map(|entry| {
                let mut chunks: Vec<ChunkState> = entry
                    .value()
                    .load()
                    .chunks()
                    .map(|c| {
                        (
                            c.batch_position,
                            c.row_positions.clone(),
                            c.frequencies.clone(),
                            c.max_freq,
                            c.positions
                                .as_ref()
                                .map(|p| (p.offsets.clone(), p.data.clone())),
                        )
                    })
                    .collect();
                chunks.sort_by_key(|c| c.0);
                (entry.key().to_string(), chunks)
            })
            .collect();
        let tail_batches = snap
            .batches
            .iter()
            .map(|b| {
                (
                    b.batch_position,
                    b.document_position_start,
                    b.documents
                        .iter()
                        .map(|d| (d.key.clone(), d.num_tokens))
                        .collect(),
                )
            })
            .collect();
        IndexDump {
            partitions,
            tail_terms,
            tail_batches,
            tail_visible: snap.visible_count,
            tail_doc_count: snap.cumulative_doc_count,
            tail_total_tokens: snap.cumulative_total_tokens,
            tail_next_position: tail.next_batch_position.load(Ordering::Relaxed),
        }
    }

    fn sorted_results(mut entries: Vec<FtsEntry>) -> Vec<(u64, Option<Vec<u32>>, u32)> {
        let mut out: Vec<_> = entries
            .drain(..)
            .map(|e| (e.row_position, e.doc_index, e.score.to_bits()))
            .collect();
        out.sort();
        out
    }

    fn queries(corpus: &mut Corpus, with_position: bool) -> Vec<FtsQueryExpr> {
        let mut out = Vec::new();
        for _ in 0..12 {
            let a = corpus.word().to_string();
            let b = corpus.word().to_string();
            out.push(FtsQueryExpr::match_query(a.clone()));
            out.push(FtsQueryExpr::match_query(format!("{a} {b}")));
            out.push(FtsQueryExpr::match_query_with_operator(
                format!("{a} {b}"),
                Operator::And,
            ));
            out.push(FtsQueryExpr::fuzzy(a.clone()));
            if with_position {
                out.push(FtsQueryExpr::phrase(format!("{a} {b}")));
                out.push(FtsQueryExpr::phrase_with_slop(format!("{a} {b}"), 2));
            }
        }
        out
    }

    fn assert_same_search(
        serial: &FtsMemIndex,
        parallel: &FtsMemIndex,
        queries: &[FtsQueryExpr],
        column: &str,
    ) {
        for query in queries {
            let query = query.clone().bind_unbound_leaves(column);
            let s = sorted_results(serial.search_with_options(&query, SearchOptions::new()));
            let p = sorted_results(parallel.search_with_options(&query, SearchOptions::new()));
            assert_eq!(s, p, "query {query:?}");
            let s = sorted_results(
                serial.search_with_options(&query, SearchOptions::new().with_limit(10)),
            );
            let p = sorted_results(
                parallel.search_with_options(&query, SearchOptions::new().with_limit(10)),
            );
            assert_eq!(s, p, "top-10 query {query:?}");
        }
    }

    fn row_batches(corpus: &mut Corpus, count: usize) -> Vec<(RecordBatch, u64)> {
        let mut offset = 0u64;
        (0..count)
            .map(|i| {
                // > 64 rows per batch, uneven sizes.
                let rows = 65 + (i * 37) % 160;
                let batch = corpus.text_batch(rows, 40);
                let out = (batch, offset);
                offset += rows as u64;
                out
            })
            .collect()
    }

    /// The parallel path yields exactly the serial index — partitions, tail,
    /// batch metadata, counters — and identical search results, across
    /// several freezes. `min_run_bytes` 1 forces many runs per batch; the
    /// large value keeps one run per batch so parallelism is across batches.
    #[rstest]
    #[case::positions_many_runs(true, 1)]
    #[case::positions_batch_runs(true, usize::MAX / 2)]
    #[case::no_positions_many_runs(false, 1)]
    fn parallel_insert_matches_serial(#[case] with_position: bool, #[case] min_run_bytes: usize) {
        let mut corpus = Corpus::new(7, 3_000);
        let batches = row_batches(&mut corpus, 60);
        let total_docs: usize = batches.iter().map(|(b, _)| b.num_rows()).sum();
        let threshold = 1_500;
        assert!(
            total_docs > 3 * threshold,
            "must cross the freeze threshold"
        );
        let params = InvertedIndexParams::default().with_position(with_position);
        let new_index = || {
            FtsMemIndex::try_with_params(1, "text".to_string(), params.clone())
                .unwrap()
                .with_freeze_threshold_rows(threshold)
        };

        let serial = new_index();
        for (batch, offset) in &batches {
            serial.insert_batch(batch, *offset).unwrap();
        }

        // Feed the parallel index in uneven multi-batch writes.
        let parallel = new_index();
        let refs: Vec<(&RecordBatch, u64)> = batches.iter().map(|(b, o)| (b, *o)).collect();
        let mut start = 0;
        for (i, len) in [1usize, 7, 3, 20, 2, 27].into_iter().enumerate() {
            let end = (start + len).min(refs.len());
            if i % 2 == 0 {
                parallel
                    .insert_rows(&refs[start..end], min_run_bytes)
                    .unwrap();
            } else {
                let stored: Vec<StoredBatch> = refs[start..end]
                    .iter()
                    .enumerate()
                    .map(|(j, (b, o))| StoredBatch::new((*b).clone(), *o, start + j))
                    .collect();
                // Through the `MemIndex` trait, as the WAL applier calls it.
                MemIndex::insert_batches(&parallel, &stored).unwrap();
            }
            start = end;
        }
        assert_eq!(start, refs.len());

        let serial_dump = dump(&serial);
        assert!(serial_dump.partitions.len() >= 3);
        assert!(!serial_dump.tail_batches.is_empty());
        assert_eq!(serial_dump, dump(&parallel));
        assert_eq!(serial.doc_count(), parallel.doc_count());
        assert_eq!(serial.entry_count(), parallel.entry_count());

        let qs = queries(&mut corpus, with_position);
        assert_same_search(&serial, &parallel, &qs, "text");
    }

    /// List-element granularity retains zero-token documents, which shifts
    /// every later document position; runs must account for them.
    #[test]
    fn parallel_insert_matches_serial_list_elements() {
        let mut corpus = Corpus::new(11, 500);
        let mut offset = 0u64;
        let batches: Vec<(RecordBatch, u64)> = (0..12)
            .map(|_| {
                let batch = corpus.list_batch(120);
                let out = (batch, offset);
                offset += 120;
                out
            })
            .collect();
        let params = InvertedIndexParams::default()
            .with_position(true)
            .document_granularity(DocumentGranularity::ListElement);
        let new_index = || {
            FtsMemIndex::try_with_params(1, "tags".to_string(), params.clone())
                .unwrap()
                .with_freeze_threshold_rows(400)
        };
        let serial = new_index();
        for (batch, offset) in &batches {
            serial.insert_batch(batch, *offset).unwrap();
        }
        let parallel = new_index();
        let refs: Vec<(&RecordBatch, u64)> = batches.iter().map(|(b, o)| (b, *o)).collect();
        parallel.insert_rows(&refs, 1).unwrap();

        let serial_dump = dump(&serial);
        assert!(!serial_dump.partitions.is_empty());
        assert_eq!(serial_dump, dump(&parallel));
        let qs = queries(&mut corpus, true);
        assert_same_search(&serial, &parallel, &qs, "tags");
    }

    /// A failing batch stops the write after publishing every earlier batch,
    /// exactly as the serial one-at-a-time loop does.
    #[test]
    fn parallel_insert_publishes_batches_before_a_failure() {
        let mut corpus = Corpus::new(3, 200);
        let good = corpus.text_batch(100, 20);
        let other_schema = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "other",
                DataType::Utf8,
                true,
            )])),
            vec![Arc::new(StringArray::from(vec!["x"; 80])) as ArrayRef],
        )
        .unwrap();
        let serial = FtsMemIndex::new(1, "text".to_string());
        serial.insert_batch(&good, 0).unwrap();
        serial.insert_batch(&other_schema, 100).unwrap_err();

        let parallel = FtsMemIndex::new(1, "text".to_string());
        parallel
            .insert_rows(&[(&good, 0), (&other_schema, 100), (&good, 180)], 1)
            .unwrap_err();
        assert_eq!(dump(&serial), dump(&parallel));
        assert_eq!(parallel.doc_count(), serial.doc_count());

        // A failure while tokenizing (row position overflow) behaves the same.
        let near_max = u64::MAX - 10;
        serial.insert_batch(&good, 200).unwrap();
        serial.insert_batch(&good, near_max).unwrap_err();
        parallel
            .insert_rows(&[(&good, 200), (&good, near_max), (&good, 300)], 1)
            .unwrap_err();
        assert_eq!(dump(&serial), dump(&parallel));
    }

    /// Ingest throughput, serial vs parallel, over ~200 MB of synthetic
    /// English-like text in 512-row batches written 8 batches at a time.
    ///
    /// `cargo test -p lance --release --lib fts_ingest_throughput -- --ignored --nocapture`
    /// (`FTS_BENCH_MB` overrides the corpus size).
    #[test]
    #[ignore]
    #[allow(clippy::print_stdout)]
    fn fts_ingest_throughput() {
        let target_mb: usize = std::env::var("FTS_BENCH_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(200);
        let mut corpus = Corpus::new(42, 60_000);
        let rows_per_batch = 512;
        let mut batches: Vec<(RecordBatch, u64)> = Vec::new();
        let mut bytes = 0usize;
        let mut offset = 0u64;
        while bytes < target_mb * 1_000_000 {
            // ~600 words ≈ 4 KB average, close to FineWeb-Edu documents.
            let batch = corpus.text_batch(rows_per_batch, 1_200);
            let text = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            bytes += text.value_data().len();
            batches.push((batch, offset));
            offset += rows_per_batch as u64;
        }
        let rows = offset as f64;
        let mb = bytes as f64 / 1e6;
        println!(
            "corpus: {} batches, {} rows, {:.1} MB text, rayon threads {}",
            batches.len(),
            offset,
            mb,
            rayon::current_num_threads()
        );
        for with_position in [false, true] {
            let params = InvertedIndexParams::default().with_position(with_position);
            let serial =
                FtsMemIndex::try_with_params(1, "text".to_string(), params.clone()).unwrap();
            let t = Instant::now();
            for (batch, offset) in &batches {
                serial.insert_batch(batch, *offset).unwrap();
            }
            let serial_secs = t.elapsed().as_secs_f64();

            let parallel = FtsMemIndex::try_with_params(1, "text".to_string(), params).unwrap();
            let t = Instant::now();
            for group in batches.chunks(8) {
                let stored: Vec<StoredBatch> = group
                    .iter()
                    .enumerate()
                    .map(|(j, (b, o))| StoredBatch::new(b.clone(), *o, j))
                    .collect();
                MemIndex::insert_batches(&parallel, &stored).unwrap();
            }
            let parallel_secs = t.elapsed().as_secs_f64();
            assert_eq!(serial.doc_count(), parallel.doc_count());
            println!(
                "with_position={with_position}: serial {:.0} rows/s {:.1} MB/s ({:.2}s) | parallel {:.0} rows/s {:.1} MB/s ({:.2}s) | speedup {:.2}x",
                rows / serial_secs,
                mb / serial_secs,
                serial_secs,
                rows / parallel_secs,
                mb / parallel_secs,
                parallel_secs,
                serial_secs / parallel_secs
            );
        }
    }
}
