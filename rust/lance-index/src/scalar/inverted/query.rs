// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::scalar::inverted::DocumentGranularity;
use crate::scalar::inverted::document_tokenizer::{DocType, encode_json_query, is_json_path_query};
use crate::scalar::inverted::tokenizer::document_tokenizer::LanceTokenizer;
use arrow_schema::Field as ArrowField;
use lance_arrow::json::JsonEncoding;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Return whether a Match query requires vocabulary expansion.
///
/// `None` selects automatic fuzziness, while `Some(0)` is the only exact
/// Match mode. Keeping this predicate here prevents tokenization, scorer
/// preparation, and posting search from assigning different meanings to the
/// same wire value.
pub fn uses_fuzzy_expansion(fuzziness: Option<u32>) -> bool {
    fuzziness != Some(0)
}

/// The query group whose terms `last_as_prefix` matches as prefixes: the last
/// position of the analyzed query. `None` when the flag is off, for phrase
/// searches, or when the query has no tokens.
pub fn prefix_query_group(tokens: &Tokens, params: &FtsSearchParams) -> Option<u32> {
    if !params.last_as_prefix || params.phrase_slop.is_some() {
        return None;
    }
    (0..tokens.len())
        .map(|index| tokens.position_for_query(index, false))
        .max()
}

/// Fully resolved fuzzy options for one token.
pub struct FuzzyTermOptions<'a> {
    /// Maximum number of edits in the value.
    pub edit_distance: u32,
    /// Leading bytes that every matching term must share.
    pub exact_prefix: &'a str,
    pub(crate) fuzzy_suffix: &'a str,
}

/// Resolve automatic edit distance and the exact prefix for one token.
///
/// JSON tokens have the form `path,type,value`. The path and type are always
/// exact; automatic fuzziness and the caller's prefix length apply only to the
/// value. Prefix lengths count Unicode scalar values, even though the returned
/// prefix remains a byte slice for the FST automaton.
///
/// ```
/// use lance_index::scalar::inverted::{document_tokenizer::DocType, query::fuzzy_term_options};
///
/// let options = fuzzy_term_options("title,str,fox", &DocType::Json, Some(1), 1);
/// assert_eq!(options.edit_distance, 1);
/// assert_eq!(options.exact_prefix, "title,str,f");
/// ```
pub fn fuzzy_term_options<'a>(
    token: &'a str,
    token_type: &DocType,
    fuzziness: Option<u32>,
    prefix_length: u32,
) -> FuzzyTermOptions<'a> {
    let value_start = token_type.prefix_len(token);
    let value = &token[value_start..];
    let edit_distance = fuzziness.unwrap_or_else(|| MatchQuery::auto_fuzziness(value));
    let value_prefix_end = value
        .char_indices()
        .nth(prefix_length as usize)
        .map_or(value.len(), |(offset, _)| offset);
    FuzzyTermOptions {
        edit_distance,
        exact_prefix: &token[..value_start + value_prefix_end],
        fuzzy_suffix: &value[value_prefix_end..],
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtsSearchParams {
    /// Controls result completeness for each recursively planned FTS node.
    ///
    /// `Some(k)` permits bounded top-k execution. Posting-backed compound
    /// queries apply it only at their root collector and propagate the
    /// resulting competitive score through child scorers. The exact
    /// DataFusion fallback passes `None` recursively so intermediate children
    /// remain complete.
    pub limit: Option<usize>,
    pub wand_factor: f32,
    pub fuzziness: Option<u32>,
    /// Final fuzzy vocabulary budget for one Match leaf across all selected
    /// segments and partitions.
    pub max_expansions: usize,
    // None means not a phrase query
    // Some(n) means a phrase query with slop n
    pub phrase_slop: Option<u32>,
    /// The number of beginning characters being unchanged for fuzzy matching.
    pub prefix_length: u32,
    /// Match the last query position as a prefix of dictionary terms. See
    /// [`MatchQuery::last_as_prefix`].
    #[serde(default)]
    pub last_as_prefix: bool,
}

impl FtsSearchParams {
    pub fn new() -> Self {
        Self {
            limit: None,
            wand_factor: 1.0,
            fuzziness: Some(0),
            max_expansions: 50,
            phrase_slop: None,
            prefix_length: 0,
            last_as_prefix: false,
        }
    }

    /// Whether this search expands query terms against the dictionary, either
    /// by edit distance or by prefix.
    pub fn expands_vocabulary(&self) -> bool {
        uses_fuzzy_expansion(self.fuzziness) || self.last_as_prefix
    }

    pub fn with_last_as_prefix(mut self, last_as_prefix: bool) -> Self {
        self.last_as_prefix = last_as_prefix;
        self
    }

    pub fn with_limit(mut self, limit: Option<usize>) -> Self {
        self.limit = limit;
        self
    }

    pub fn with_wand_factor(mut self, factor: f32) -> Self {
        self.wand_factor = factor;
        self
    }

    pub fn with_fuzziness(mut self, fuzziness: Option<u32>) -> Self {
        self.fuzziness = fuzziness;
        self
    }

    pub fn with_max_expansions(mut self, max_expansions: usize) -> Self {
        self.max_expansions = max_expansions;
        self
    }

    pub fn with_phrase_slop(mut self, phrase_slop: Option<u32>) -> Self {
        self.phrase_slop = phrase_slop;
        self
    }

    pub fn with_prefix_length(mut self, prefix_length: u32) -> Self {
        self.prefix_length = prefix_length;
        self
    }
}

impl Default for FtsSearchParams {
    fn default() -> Self {
        Self::new()
    }
}

/// Callback mapping a stored legacy row ID to its physical snapshot `_rowaddr`
/// (`Ok(None)` when the row is deleted/absent, `Err` on row-id-index corruption).
pub type RowIdToAddrFn = std::sync::Arc<dyn Fn(u64) -> Result<Option<u64>> + Send + Sync>;

/// Look up the stable row ID for an index's stored identity. Missing rows are excluded.
#[doc(hidden)]
pub type FtsStableRowIdFn = std::sync::Arc<dyn Fn(u64) -> Result<Option<u64>> + Send + Sync>;

type LoadStableRowIds = dyn Fn(roaring::RoaringBitmap) -> futures::future::BoxFuture<'static, Result<FtsStableRowIdFn>>
    + Send
    + Sync;

/// Prepare a synchronous stable-row-ID lookup for the fragments a scorer can visit.
#[doc(hidden)]
#[derive(Clone)]
pub enum FtsStableRowIdResolver {
    /// The postings already store stable row IDs.
    StoredIds,
    /// Resolve a scope of physical fragments before entering a CPU scorer.
    RowAddresses(std::sync::Arc<LoadStableRowIds>),
}

impl FtsStableRowIdResolver {
    /// Whether the scorer needs a scope of physical fragments.
    pub fn needs_fragment_scope(&self) -> bool {
        matches!(self, Self::RowAddresses(_))
    }

    /// Prepare a lookup for the given fragments of the pinned dataset version.
    pub async fn prepare(&self, fragments: roaring::RoaringBitmap) -> Result<FtsStableRowIdFn> {
        match self {
            Self::StoredIds => Ok(std::sync::Arc::new(|id| Ok(Some(id)))),
            Self::RowAddresses(prepare) => prepare(fragments).await,
        }
    }
}

/// Normalize negative zero (`-0.0`) to positive zero (`+0.0`) so FTS score
/// ordering and [`FtsSearchAfter`] cursor bit comparisons are canonical.
#[inline]
pub fn normalize_fts_score(score: f32) -> f32 {
    if score == 0.0 { 0.0 } else { score }
}

/// Exclusive cursor bound for exact `(score DESC, _rowaddr ASC)` FTS pagination.
///
/// Passed orthogonally to [`FtsSearchParams`] so existing struct-literal callers
/// remain source-compatible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FtsSearchAfter {
    /// Canonical IEEE-754 `f32::to_bits` of the last delivered row's normalized score.
    pub score_bits: u32,
    /// Physical `_rowaddr` of the last delivered row (tie-breaker in ascending order).
    pub row_addr: u64,
}

impl FtsSearchAfter {
    /// Construct a cursor from a score and physical `_rowaddr`, normalizing `-0.0` to `+0.0`.
    pub fn new(score: f32, row_addr: u64) -> Self {
        Self {
            score_bits: normalize_fts_score(score).to_bits(),
            row_addr,
        }
    }

    /// Construct a cursor from raw IEEE-754 score bits and `_rowaddr`, normalizing `-0.0` bits.
    pub fn from_raw(score_bits: u32, row_addr: u64) -> Self {
        Self::new(f32::from_bits(score_bits), row_addr)
    }

    /// Return the normalized `f32` score of this cursor.
    #[inline]
    pub fn score(&self) -> f32 {
        f32::from_bits(self.score_bits)
    }

    /// Return `true` iff `(score, row_addr)` comes strictly after this cursor in
    /// canonical `(score DESC, _rowaddr ASC)` order.
    #[inline]
    pub fn accepts(&self, score: f32, row_addr: u64) -> bool {
        let cursor_score = self.score();
        let normalized = normalize_fts_score(score);
        if !cursor_score.is_finite() || !normalized.is_finite() {
            return false;
        }
        match normalized.total_cmp(&cursor_score) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Equal => row_addr > self.row_addr,
            std::cmp::Ordering::Greater => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Operator {
    And,
    #[default]
    Or,
}

impl TryFrom<&str> for Operator {
    type Error = Error;
    fn try_from(value: &str) -> Result<Self> {
        match value.to_ascii_uppercase().as_str() {
            "AND" => Ok(Self::And),
            "OR" => Ok(Self::Or),
            _ => Err(Error::invalid_input(format!("Invalid operator: {}", value))),
        }
    }
}

impl From<Operator> for &'static str {
    fn from(operator: Operator) -> Self {
        match operator {
            Operator::And => "AND",
            Operator::Or => "OR",
        }
    }
}

pub trait FtsQueryNode {
    fn columns(&self) -> HashSet<String>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FtsQuery {
    // leaf queries
    Match(MatchQuery),
    Phrase(PhraseQuery),

    // compound queries
    Boost(BoostQuery),
    MultiMatch(MultiMatchQuery),
    CombinedFields(CombinedFieldsQuery),
    Boolean(BooleanQuery),
}

impl std::fmt::Display for FtsQuery {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Match(query) => write!(f, "Match({:?})", query),
            Self::Phrase(query) => write!(f, "Phrase({:?})", query),
            Self::Boost(query) => write!(
                f,
                "Boosting(positive={}, negative={}, negative_boost={})",
                query.positive, query.negative, query.negative_boost
            ),
            Self::MultiMatch(query) => write!(f, "MultiMatch({:?})", query),
            Self::CombinedFields(query) => write!(f, "CombinedFields({:?})", query),
            Self::Boolean(query) => {
                write!(
                    f,
                    "Boolean(must={:?}, should={:?}, must_not={:?})",
                    query.must, query.should, query.must_not
                )
            }
        }
    }
}

impl FtsQueryNode for FtsQuery {
    fn columns(&self) -> HashSet<String> {
        match self {
            Self::Match(query) => query.columns(),
            Self::Phrase(query) => query.columns(),
            Self::Boost(query) => {
                let mut columns = query.positive.columns();
                columns.extend(query.negative.columns());
                columns
            }
            Self::MultiMatch(query) => {
                let mut columns = HashSet::new();
                for match_query in &query.match_queries {
                    columns.extend(match_query.columns());
                }
                columns
            }
            Self::CombinedFields(query) => query.columns(),
            Self::Boolean(query) => query.columns(),
        }
    }
}

impl FtsQuery {
    /// Validate the targets of literal JSON-path match and phrase queries against a schema.
    ///
    /// Resolve missing query columns before calling this method. It checks every
    /// match and phrase leaf, including negative clauses and per-column multi-match queries,
    /// so all execution paths reject JSON-path queries against ordinary text.
    ///
    /// ```
    /// use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery};
    /// # fn example(schema: &lance_core::datatypes::Schema) -> lance_core::Result<()> {
    /// let query: FtsQuery = MatchQuery::new("x;y".to_owned())
    ///     .with_column(Some("document".to_owned()))
    ///     .with_json_path("a,b")?
    ///     .into();
    /// query.validate_json_path_targets(schema)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_json_path_targets(&self, schema: &Schema) -> Result<()> {
        fn validate_leaf(column: Option<&str>, terms: &str, schema: &Schema) -> Result<()> {
            if !is_json_path_query(terms) {
                return Ok(());
            }
            let column =
                column.ok_or_else(|| Error::invalid_input("json_path requires a target column"))?;
            let field = schema.field(column).ok_or_else(|| {
                Error::invalid_input(format!("json_path target column {column:?} does not exist"))
            })?;
            let field = ArrowField::from(field);
            if JsonEncoding::of_field(&field).is_none() {
                return Err(Error::invalid_input(format!(
                    "json_path requires a JSON column; column {column:?} has type {}",
                    field.data_type()
                )));
            }
            Ok(())
        }

        match self {
            Self::Match(query) => validate_leaf(query.column.as_deref(), &query.terms, schema),
            Self::Phrase(query) => validate_leaf(query.column.as_deref(), &query.terms, schema),
            Self::MultiMatch(query) => {
                for child in &query.match_queries {
                    validate_leaf(child.column.as_deref(), &child.terms, schema)?;
                }
                Ok(())
            }
            Self::Boost(query) => {
                query.positive.validate_json_path_targets(schema)?;
                query.negative.validate_json_path_targets(schema)
            }
            Self::Boolean(query) => {
                for child in query
                    .must
                    .iter()
                    .chain(&query.should)
                    .chain(&query.must_not)
                {
                    child.validate_json_path_targets(schema)?;
                }
                Ok(())
            }
            Self::CombinedFields(_) => Ok(()),
        }
    }

    /// Whether any leaf in this query expands query terms against the index
    /// dictionary (via fuzzy edit distance or `last_as_prefix`).
    ///
    /// [`MatchQuery`] leaves carry their own fuzziness and `last_as_prefix`
    /// settings and override `params`, whereas [`PhraseQuery`] leaves inherit
    /// `params`. [`CombinedFieldsQuery`] matches terms exactly.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_index::scalar::inverted::query::{
    ///     FtsQuery, FtsSearchParams, MatchQuery, PhraseQuery,
    /// };
    ///
    /// let exact_params = FtsSearchParams::new();
    /// let fuzzy_params = FtsSearchParams::new().with_fuzziness(Some(1));
    ///
    /// let exact_match: FtsQuery = MatchQuery::new("lance".to_string()).into();
    /// assert!(!exact_match.expands_vocabulary(&fuzzy_params));
    ///
    /// let fuzzy_match: FtsQuery = MatchQuery::new("lance".to_string())
    ///     .with_fuzziness(Some(1))
    ///     .into();
    /// assert!(fuzzy_match.expands_vocabulary(&exact_params));
    ///
    /// let phrase: FtsQuery = PhraseQuery::new("lance db".to_string()).into();
    /// assert!(!phrase.expands_vocabulary(&exact_params));
    /// assert!(phrase.expands_vocabulary(&fuzzy_params));
    /// ```
    pub fn expands_vocabulary(&self, params: &FtsSearchParams) -> bool {
        match self {
            Self::Match(query) => query.expands_vocabulary(),
            Self::Phrase(_) => params.expands_vocabulary(),
            Self::CombinedFields(_) => false,
            Self::Boost(query) => {
                query.positive.expands_vocabulary(params)
                    || query.negative.expands_vocabulary(params)
            }
            Self::MultiMatch(query) => query
                .match_queries
                .iter()
                .any(MatchQuery::expands_vocabulary),
            Self::Boolean(query) => query
                .should
                .iter()
                .chain(&query.must)
                .chain(&query.must_not)
                .any(|child| child.expands_vocabulary(params)),
        }
    }

    pub fn query(&self) -> String {
        match self {
            Self::Match(query) => query.terms.clone(),
            Self::Phrase(query) => format!("\"{}\"", query.terms), // Phrase queries are quoted
            Self::Boost(query) => query.positive.query(),
            Self::MultiMatch(query) => query.match_queries[0].terms.clone(),
            Self::CombinedFields(query) => query.terms().to_string(),
            Self::Boolean(_) => {
                // Bool queries don't have a single query string, they are composed of multiple queries
                String::new()
            }
        }
    }

    pub fn is_missing_column(&self) -> bool {
        match self {
            Self::Match(query) => query.column.is_none(),
            Self::Phrase(query) => query.column.is_none(),
            Self::Boost(query) => {
                query.positive.is_missing_column() || query.negative.is_missing_column()
            }
            Self::MultiMatch(query) => query.match_queries.iter().any(|q| q.column.is_none()),
            // `try_new` rejects an empty column list, so the target columns of a
            // combined_fields query are always known.
            Self::CombinedFields(_) => false,
            Self::Boolean(query) => {
                query.must.iter().any(|q| q.is_missing_column())
                    || query.should.iter().any(|q| q.is_missing_column())
                    || query.must_not.iter().any(|q| q.is_missing_column())
            }
        }
    }

    pub fn with_column(self, column: String) -> Self {
        match self {
            Self::Match(query) => Self::Match(query.with_column(Some(column))),
            Self::Phrase(query) => Self::Phrase(query.with_column(Some(column))),
            Self::Boost(query) => {
                let positive = query.positive.with_column(column.clone());
                let negative = query.negative.with_column(column);
                Self::Boost(BoostQuery {
                    positive: Box::new(positive),
                    negative: Box::new(negative),
                    negative_boost: query.negative_boost,
                })
            }
            Self::MultiMatch(query) => {
                let match_queries = query
                    .match_queries
                    .into_iter()
                    .map(|q| q.with_column(Some(column.clone())))
                    .collect();
                Self::MultiMatch(MultiMatchQuery { match_queries })
            }
            Self::CombinedFields(query) => {
                // combined_fields carries all target columns (and their per-column
                // boosts) at construction, so a single-column override is a no-op.
                Self::CombinedFields(query)
            }
            Self::Boolean(query) => {
                let must = query
                    .must
                    .into_iter()
                    .map(|q| q.with_column(column.clone()))
                    .collect();
                let should = query
                    .should
                    .into_iter()
                    .map(|q| q.with_column(column.clone()))
                    .collect();
                let must_not = query
                    .must_not
                    .into_iter()
                    .map(|q| q.with_column(column.clone()))
                    .collect();
                Self::Boolean(BooleanQuery {
                    must,
                    should,
                    must_not,
                })
            }
        }
    }
}

impl From<MatchQuery> for FtsQuery {
    fn from(query: MatchQuery) -> Self {
        Self::Match(query)
    }
}

impl From<PhraseQuery> for FtsQuery {
    fn from(query: PhraseQuery) -> Self {
        Self::Phrase(query)
    }
}

impl From<BoostQuery> for FtsQuery {
    fn from(query: BoostQuery) -> Self {
        Self::Boost(query)
    }
}

impl From<MultiMatchQuery> for FtsQuery {
    fn from(query: MultiMatchQuery) -> Self {
        Self::MultiMatch(query)
    }
}

impl From<CombinedFieldsQuery> for FtsQuery {
    fn from(query: CombinedFieldsQuery) -> Self {
        Self::CombinedFields(query)
    }
}

impl From<BooleanQuery> for FtsQuery {
    fn from(query: BooleanQuery) -> Self {
        Self::Boolean(query)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchQuery {
    // The column to search in.
    // If None, it will be determined at query time.
    pub column: Option<String>,
    pub terms: String,

    /// Finite, non-negative score multiplier. Validation occurs at the FTS
    /// query boundary so direct struct deserialization follows the same
    /// contract as builder-created queries.
    #[serde(default = "MatchQuery::default_boost")]
    pub boost: f32,

    /// Maximum edit distance. The default, `Some(0)`, requires an exact match.
    /// With `None`, analyzed terms of up to two characters use zero edits, terms of
    /// three to five use one, and longer terms use two.
    #[serde(default = "MatchQuery::default_fuzziness")]
    pub fuzziness: Option<u32>,

    /// The maximum final vocabulary size for this Match leaf.
    ///
    /// One budget is shared across all query positions and every selected
    /// physical segment and partition. Sibling Match leaves, including fields
    /// of a MultiMatch query, have independent budgets. Defaults to 50.
    /// Multi-group AND shares slots in rounds across required groups, preferring
    /// their present exact terms. A cap below the group count cannot match.
    #[serde(default = "MatchQuery::default_max_expansions")]
    pub max_expansions: usize,

    /// The operator to use for combining terms.
    /// This can be either `And` or `Or`, it's 'Or' by default.
    /// - `And`: All terms must match.
    /// - `Or`: At least one term must match.
    #[serde(default)]
    pub operator: Operator,

    /// The number of beginning characters being unchanged for fuzzy matching.
    /// Default to 0.
    #[serde(default)]
    pub prefix_length: u32,

    /// Match the last query term as a prefix, for search-as-you-type.
    ///
    /// The last analyzed term matches every dictionary term that starts with
    /// it, and each matching term is scored with BM25 like a fuzzy expansion.
    /// Every other term matches as `fuzziness` says. The terms share the
    /// `max_expansions` budget, which keeps the lexicographically smallest
    /// matches. The prefix applies to the analyzed form of the term, so with
    /// stemming `running` becomes `run` and matches `runner`. Defaults to false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub last_as_prefix: bool,

    /// The requested logical document unit.
    ///
    /// When absent, query planning uses the granularity stored by the unique
    /// FTS index on `column`. If no index exists, planning defaults to row
    /// documents. Callers must set this when both row and list-element indexes
    /// exist on the same field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_granularity: Option<DocumentGranularity>,
}

impl MatchQuery {
    pub fn new(terms: String) -> Self {
        Self {
            column: None,
            terms,
            boost: 1.0,
            fuzziness: Self::default_fuzziness(),
            max_expansions: 50,
            operator: Operator::Or,
            prefix_length: 0,
            last_as_prefix: false,
            document_granularity: None,
        }
    }

    pub(crate) fn default_boost() -> f32 {
        1.0
    }

    pub(crate) fn default_fuzziness() -> Option<u32> {
        Some(0)
    }

    pub(crate) fn default_max_expansions() -> usize {
        50
    }

    pub fn with_column(mut self, column: Option<String>) -> Self {
        self.column = column;
        self
    }

    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    pub fn with_fuzziness(mut self, fuzziness: Option<u32>) -> Self {
        self.fuzziness = fuzziness;
        self
    }

    pub fn with_max_expansions(mut self, max_expansions: usize) -> Self {
        self.max_expansions = max_expansions;
        self
    }

    pub fn with_operator(mut self, operator: Operator) -> Self {
        self.operator = operator;
        self
    }

    pub fn with_prefix_length(mut self, prefix_length: u32) -> Self {
        self.prefix_length = prefix_length;
        self
    }

    /// Whether this query expands its terms against the dictionary, either by
    /// edit distance or because the last term is a prefix.
    pub fn expands_vocabulary(&self) -> bool {
        uses_fuzzy_expansion(self.fuzziness) || self.last_as_prefix
    }

    /// See [`Self::last_as_prefix`].
    pub fn with_last_as_prefix(mut self, last_as_prefix: bool) -> Self {
        self.last_as_prefix = last_as_prefix;
        self
    }

    /// Match this query's text at a JSON path without triplet-syntax escaping.
    ///
    /// The path and text may contain commas, semicolons, and quotes. This form
    /// requires exact matching (`fuzziness=Some(0)` and `prefix_length=0`) and
    /// must target a JSON column with a whole-column INVERTED index. Without
    /// that index, the current flat-search fallback does not enforce the JSON
    /// path. It uses the existing index token encoding.
    ///
    /// ```
    /// use lance_index::scalar::inverted::query::MatchQuery;
    /// # fn example() -> lance_core::Result<()> {
    /// let query = MatchQuery::new("x;y".to_string())
    ///     .with_column(Some("document".to_string()))
    ///     .with_json_path("a,b")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_json_path(mut self, json_path: &str) -> Result<Self> {
        if self.fuzziness != Some(0) || self.prefix_length != 0 {
            let fuzziness = self
                .fuzziness
                .map_or_else(|| "None".to_string(), |distance| distance.to_string());
            return Err(Error::invalid_input(format!(
                "json_path requires fuzziness=0 and prefix_length=0; \
                 got fuzziness={fuzziness}, prefix_length={}",
                self.prefix_length
            )));
        }
        self.terms = encode_json_query(json_path, &self.terms)?;
        Ok(self)
    }

    pub fn with_document_granularity(mut self, document_granularity: DocumentGranularity) -> Self {
        self.document_granularity = Some(document_granularity);
        self
    }

    pub fn auto_fuzziness(token: &str) -> u32 {
        match token.chars().count() {
            0..=2 => 0,
            3..=5 => 1,
            _ => 2,
        }
    }
}

impl FtsQueryNode for MatchQuery {
    fn columns(&self) -> HashSet<String> {
        let mut columns = HashSet::new();
        if let Some(column) = &self.column {
            columns.insert(column.clone());
        }
        columns
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhraseQuery {
    // The column to search in.
    // If None, it will be determined at query time.
    pub column: Option<String>,
    pub terms: String,
    #[serde(default = "u32::default")]
    pub slop: u32,
    /// Confirm the phrase on the text of each candidate row if the index
    /// stores no positions, instead of failing.
    ///
    /// The rows and scores are those of an index with positions, but reading
    /// and tokenizing the text is much slower. The flag has no effect when the
    /// index has positions. A phrase inside a Boolean or Boost query always
    /// needs positions, and so do list-element documents and the ngram and JSON
    /// tokenizers. Defaults to false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_text_fallback: bool,
    /// The requested logical document unit.
    ///
    /// When absent, query planning uses the granularity stored by the unique
    /// FTS index on `column`. If no index exists, planning defaults to row
    /// documents. Callers must set this when both row and list-element indexes
    /// exist on the same field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_granularity: Option<DocumentGranularity>,
}

impl PhraseQuery {
    pub fn new(terms: String) -> Self {
        Self {
            column: None,
            terms,
            slop: 0,
            allow_text_fallback: false,
            document_granularity: None,
        }
    }

    pub fn with_column(mut self, column: Option<String>) -> Self {
        self.column = column;
        self
    }

    pub fn with_slop(mut self, slop: u32) -> Self {
        self.slop = slop;
        self
    }

    /// See [`Self::allow_text_fallback`].
    pub fn with_allow_text_fallback(mut self, allow_text_fallback: bool) -> Self {
        self.allow_text_fallback = allow_text_fallback;
        self
    }

    /// Match this phrase at a JSON path without triplet-syntax escaping.
    ///
    /// The path and phrase may contain commas, semicolons, and quotes. This
    /// form must target a JSON column with a whole-column INVERTED index that
    /// stores positions. It uses the existing index token encoding.
    ///
    /// ```
    /// use lance_index::scalar::inverted::query::PhraseQuery;
    /// # fn example() -> lance_core::Result<()> {
    /// let query = PhraseQuery::new("red fox;".to_string())
    ///     .with_column(Some("document".to_string()))
    ///     .with_json_path("a,b")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_json_path(mut self, json_path: &str) -> Result<Self> {
        self.terms = encode_json_query(json_path, &self.terms)?;
        Ok(self)
    }

    pub fn with_document_granularity(mut self, document_granularity: DocumentGranularity) -> Self {
        self.document_granularity = Some(document_granularity);
        self
    }
}

impl FtsQueryNode for PhraseQuery {
    fn columns(&self) -> HashSet<String> {
        let mut columns = HashSet::new();
        if let Some(column) = &self.column {
            columns.insert(column.clone());
        }
        columns
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoostQuery {
    pub positive: Box<FtsQuery>,
    pub negative: Box<FtsQuery>,
    /// Finite, non-negative multiplier subtracted from the positive score.
    #[serde(default = "BoostQuery::default_negative_boost")]
    pub negative_boost: f32,
}

impl BoostQuery {
    pub fn new(positive: FtsQuery, negative: FtsQuery, negative_boost: Option<f32>) -> Self {
        Self {
            positive: Box::new(positive),
            negative: Box::new(negative),
            negative_boost: negative_boost.unwrap_or(0.5),
        }
    }

    fn default_negative_boost() -> f32 {
        0.5
    }
}

impl FtsQueryNode for BoostQuery {
    fn columns(&self) -> HashSet<String> {
        let mut columns = self.positive.columns();
        columns.extend(self.negative.columns());
        columns
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MultiMatchQuery {
    // each query must be a match query with specified column
    pub match_queries: Vec<MatchQuery>,
}

/// Serializes every leaf under `match_queries`. The legacy `query`, `columns`
/// and `boost` keys are also written when every leaf names a column, so a reader
/// that predates `match_queries` degrades as before: it rebuilds default leaves
/// from the first leaf's terms.
impl Serialize for MultiMatchQuery {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let first = self.match_queries.first().ok_or(serde::ser::Error::custom(
            "MultiMatchQuery must have at least one MatchQuery".to_string(),
        ))?;
        let legacy_columns = self
            .match_queries
            .iter()
            .map(|q| q.column.as_deref())
            .collect::<Option<Vec<&str>>>();

        let mut map =
            serializer.serialize_map(Some(if legacy_columns.is_some() { 4 } else { 1 }))?;
        if let Some(columns) = legacy_columns {
            map.serialize_entry("query", &first.terms)?;
            map.serialize_entry("columns", &columns)?;
            let boosts = self
                .match_queries
                .iter()
                .map(|q| q.boost)
                .collect::<Vec<f32>>();
            map.serialize_entry("boost", &boosts)?;
        }
        map.serialize_entry("match_queries", &self.match_queries)?;
        map.end()
    }
}

/// Reads `match_queries` when present. Otherwise falls back to the legacy
/// `{query, columns, boost}` shape, which carries no per-leaf settings.
impl<'de> Deserialize<'de> for MultiMatchQuery {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct MultiMatchQueryData {
            match_queries: Option<Vec<MatchQuery>>,
            query: Option<String>,
            columns: Option<Vec<String>>,
            boost: Option<Vec<f32>>,
        }

        let data = MultiMatchQueryData::deserialize(deserializer)?;
        if let Some(match_queries) = data.match_queries {
            if match_queries.is_empty() {
                return Err(serde::de::Error::custom(
                    "Cannot create MultiMatchQuery with no match queries",
                ));
            }
            return Ok(Self { match_queries });
        }

        let query = data
            .query
            .ok_or_else(|| serde::de::Error::missing_field("query"))?;
        let columns = data
            .columns
            .ok_or_else(|| serde::de::Error::missing_field("columns"))?;
        let boosts = data.boost.unwrap_or(vec![1.0; columns.len()]);
        Self::try_new(query, columns)
            .map_err(serde::de::Error::custom)?
            .try_with_boosts(boosts)
            .map_err(serde::de::Error::custom)
    }
}

impl MultiMatchQuery {
    pub fn try_new(query: String, columns: Vec<String>) -> Result<Self> {
        if columns.is_empty() {
            return Err(Error::invalid_input(
                "Cannot create MultiMatchQuery with no columns".to_string(),
            ));
        }

        let match_queries = columns
            .into_iter()
            .map(|column| MatchQuery::new(query.clone()).with_column(Some(column)))
            .collect();
        Ok(Self { match_queries })
    }

    pub fn try_with_boosts(mut self, boosts: Vec<f32>) -> Result<Self> {
        if boosts.len() != self.match_queries.len() {
            return Err(Error::invalid_input(
                "The number of boosts must match the number of queries".to_string(),
            ));
        }

        for (query, boost) in self.match_queries.iter_mut().zip(boosts) {
            query.boost = boost;
        }
        Ok(self)
    }

    pub fn with_operator(mut self, operator: Operator) -> Self {
        for query in &mut self.match_queries {
            query.operator = operator;
        }
        self
    }
}

impl FtsQueryNode for MultiMatchQuery {
    fn columns(&self) -> HashSet<String> {
        let mut columns = HashSet::with_capacity(self.match_queries.len());
        for query in &self.match_queries {
            columns.extend(query.columns());
        }
        columns
    }
}

/// A cross-field (BM25F) full-text query, exposing Elasticsearch's
/// `combined_fields` semantics: the target columns are treated as one virtual
/// field so term statistics (document frequency, term frequency, and document
/// length) are blended across fields rather than scored independently.
///
/// This contrasts with [`MultiMatchQuery`], which fans out into one
/// [`MatchQuery`] per column and fuses the per-field scores by taking the
/// maximum (Elasticsearch `best_fields`). A `CombinedFieldsQuery` stays a single
/// node and is scored once over the blended statistics.
///
/// Per-column weights follow Lucene's `CombinedFieldQuery`; see
/// [`Self::try_with_boosts`] for the accepted range. To multiply the final
/// blended score, use [`Self::try_with_boost`].
///
/// Each column is stored together with its weight and every field is private, so
/// the pairing cannot go out of sync: [`Self::try_new`] and
/// [`Self::try_with_boosts`] are the only constructors and no accessor hands out a
/// `&mut`.
#[derive(Debug, Clone, PartialEq)]
pub struct CombinedFieldsQuery {
    /// The columns combined into the virtual field, each paired with its BM25F
    /// weight `w_f`. Non-empty, column names unique, weights in
    /// `[MIN_BOOST, MAX_BOOST]`.
    weighted_columns: Vec<(String, f32)>,
    /// The query string, tokenized once and matched against every target column.
    terms: String,
    scoring: CombinedFieldsScoring,
}

/// Term matching and final score scaling for a BM25F scan.
/// Passing an [`Operator`] alone uses the default multiplier of one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombinedFieldsScoring {
    pub(crate) operator: Operator,
    pub(crate) boost: f32,
}

impl From<Operator> for CombinedFieldsScoring {
    fn from(operator: Operator) -> Self {
        Self {
            operator,
            boost: 1.0,
        }
    }
}

impl From<&CombinedFieldsQuery> for CombinedFieldsScoring {
    fn from(query: &CombinedFieldsQuery) -> Self {
        query.scoring
    }
}

impl CombinedFieldsScoring {
    pub(crate) fn scale_score(self, score: f32) -> Result<f32> {
        super::compound::checked_score(score * self.boost, "CombinedFieldsQuery boost")
    }
}

impl CombinedFieldsQuery {
    /// Minimum allowed per-column weight (Lucene `CombinedFieldQuery` constraint).
    const MIN_BOOST: f32 = 1.0;

    /// Maximum allowed per-column weight.
    ///
    /// The blended length `dl'(d) = Σ_f w_f · dl_f(d)` and the identically shaped
    /// `tf'` are accumulated in `f32`, and a per-column document length is a `u32`
    /// token count. One term of that sum is therefore at most
    /// `2^20 · (2^32 - 1) < 2^52`, so with `f32::MAX ≈ 2^128` it would take more
    /// than `2^76` maximally long columns to reach infinity. The column count is
    /// bounded by the schema, many orders of magnitude below that, so an accepted
    /// weight cannot turn a score into `Inf`/`NaN`.
    const MAX_BOOST: f32 = 1_048_576.0; // 2^20

    /// Create a combined-fields query over `columns`, with every weight
    /// defaulting to `1.0` and the `Or` operator.
    ///
    /// Returns an error if `columns` is empty or contains duplicates.
    pub fn try_new(terms: String, columns: Vec<String>) -> Result<Self> {
        if columns.is_empty() {
            return Err(Error::invalid_input(
                "Cannot create CombinedFieldsQuery with no columns".to_string(),
            ));
        }
        // A duplicate column would double-count its postings and inflate
        // sum_total_term_freq, skewing the blended BM25F statistics.
        let mut seen = HashSet::with_capacity(columns.len());
        for column in &columns {
            if !seen.insert(column.as_str()) {
                return Err(Error::invalid_input(format!(
                    "CombinedFieldsQuery columns must be unique, but '{}' is duplicated",
                    column
                )));
            }
        }
        Ok(Self {
            weighted_columns: columns
                .into_iter()
                .map(|column| (column, Self::MIN_BOOST))
                .collect(),
            terms,
            scoring: Operator::Or.into(),
        })
    }

    /// Set per-column weights, positionally aligned with the columns passed to
    /// [`Self::try_new`].
    ///
    /// Returns an error if the number of boosts does not match the number of
    /// columns, or if any weight falls outside `[1, 2^20]`. The lower bound
    /// mirrors Lucene's `CombinedFieldQuery`, which requires `weight >= 1` so the
    /// combined length norm stays additive; the upper bound keeps the blended
    /// length finite in `f32`. `NaN` and infinities are outside the range and so
    /// rejected too.
    pub fn try_with_boosts(mut self, boosts: Vec<f32>) -> Result<Self> {
        if boosts.len() != self.weighted_columns.len() {
            return Err(Error::invalid_input(format!(
                "The number of boosts ({}) must match the number of columns ({})",
                boosts.len(),
                self.weighted_columns.len()
            )));
        }
        for ((column, _), &boost) in self.weighted_columns.iter().zip(&boosts) {
            if !(Self::MIN_BOOST..=Self::MAX_BOOST).contains(&boost) {
                return Err(Error::invalid_input(format!(
                    "combined_fields boost for column '{}' must be a finite value in [{}, {}], got {}",
                    column,
                    Self::MIN_BOOST,
                    Self::MAX_BOOST,
                    boost
                )));
            }
        }
        for ((_, weight), boost) in self.weighted_columns.iter_mut().zip(boosts) {
            *weight = boost;
        }
        Ok(self)
    }

    /// Multiply the final BM25F score by a finite, non-negative factor.
    /// Zero preserves matching rows with a score of zero. The default is one.
    /// JSON stores this multiplier as `query_boost` and per-column weights as `boost`.
    ///
    /// ```
    /// # use lance_index::scalar::inverted::query::CombinedFieldsQuery;
    /// let query = CombinedFieldsQuery::try_new("mysql".into(), vec!["title".into(), "body".into()])?
    ///     .try_with_boost(3.0)?;
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn try_with_boost(mut self, boost: f32) -> Result<Self> {
        if !boost.is_finite() || boost < 0.0 {
            return Err(Error::invalid_input(format!(
                "CombinedFieldsQuery boost must be finite and non-negative, got {boost}"
            )));
        }
        self.scoring.boost = if boost == 0.0 { 0.0 } else { boost };
        Ok(self)
    }

    /// The multiplier applied after blending and scoring the fields.
    pub fn boost(&self) -> f32 {
        self.scoring.boost
    }

    /// Set the operator used to combine terms.
    pub fn with_operator(mut self, operator: Operator) -> Self {
        self.scoring.operator = operator;
        self
    }

    /// The query string, tokenized once and matched against every target column.
    pub fn terms(&self) -> &str {
        &self.terms
    }

    /// How the query terms are combined.
    pub fn operator(&self) -> Operator {
        self.scoring.operator
    }

    /// The target columns in query order.
    pub fn column_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.weighted_columns
            .iter()
            .map(|(column, _)| column.as_str())
    }

    /// Each target column paired with its BM25F weight, in query order.
    ///
    /// Iterating the pairs is the only way to read the weights, so an execution
    /// path cannot pair a column with the wrong weight or silently drop a column
    /// that has no weight.
    pub fn weighted_columns(&self) -> impl ExactSizeIterator<Item = (&str, f32)> {
        self.weighted_columns
            .iter()
            .map(|(column, weight)| (column.as_str(), *weight))
    }
}

impl Serialize for CombinedFieldsQuery {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let has_boost = self.boost() != 1.0;
        let mut map = serializer.serialize_map(Some(4 + usize::from(has_boost)))?;
        map.serialize_entry("query", &self.terms)?;
        map.serialize_entry("columns", &self.column_names().collect::<Vec<_>>())?;
        map.serialize_entry(
            "boost",
            &self
                .weighted_columns()
                .map(|(_, weight)| weight)
                .collect::<Vec<_>>(),
        )?;
        map.serialize_entry("operator", &self.operator())?;
        if has_boost {
            map.serialize_entry("query_boost", &self.boost())?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for CombinedFieldsQuery {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct CombinedFieldsQueryData {
            query: String,
            columns: Vec<String>,
            boost: Option<Vec<f32>>,
            #[serde(default = "MatchQuery::default_boost")]
            query_boost: f32,
            #[serde(default)]
            operator: Operator,
        }

        let data = CombinedFieldsQueryData::deserialize(deserializer)?;
        let query = Self::try_new(data.query, data.columns).map_err(serde::de::Error::custom)?;
        let query = match data.boost {
            Some(boosts) => query
                .try_with_boosts(boosts)
                .map_err(serde::de::Error::custom)?,
            None => query,
        };
        query
            .with_operator(data.operator)
            .try_with_boost(data.query_boost)
            .map_err(serde::de::Error::custom)
    }
}

impl FtsQueryNode for CombinedFieldsQuery {
    fn columns(&self) -> HashSet<String> {
        self.column_names().map(String::from).collect()
    }
}

pub enum Occur {
    /// The clause may match and contributes its score when it does.
    Should,
    /// The clause must match and contributes its score.
    Must,
    /// The clause must not match and never contributes to the score.
    MustNot,
}

impl TryFrom<&str> for Occur {
    type Error = Error;
    fn try_from(value: &str) -> Result<Self> {
        match value.to_ascii_uppercase().as_str() {
            "SHOULD" => Ok(Self::Should),
            "MUST" => Ok(Self::Must),
            "MUST_NOT" => Ok(Self::MustNot),
            _ => Err(Error::invalid_input(format!(
                "Invalid occur value: {}",
                value
            ))),
        }
    }
}

impl From<Occur> for &'static str {
    fn from(occur: Occur) -> Self {
        match occur {
            Occur::Should => "SHOULD",
            Occur::Must => "MUST",
            Occur::MustNot => "MUST_NOT",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BooleanQuery {
    /// Optional scoring clauses, at least one of which must match when there are no MUST clauses.
    pub should: Vec<FtsQuery>,
    /// Required scoring clauses whose scores are summed.
    pub must: Vec<FtsQuery>,
    /// Prohibited non-scoring clauses.
    pub must_not: Vec<FtsQuery>,
}

impl BooleanQuery {
    pub fn new(iter: impl IntoIterator<Item = (Occur, FtsQuery)>) -> Self {
        let mut should = Vec::new();
        let mut must = Vec::new();
        let mut must_not = Vec::new();
        for (occur, query) in iter {
            match occur {
                Occur::Should => should.push(query),
                Occur::Must => must.push(query),
                Occur::MustNot => must_not.push(query),
            }
        }
        Self {
            should,
            must,
            must_not,
        }
    }

    pub fn with_should(mut self, query: FtsQuery) -> Self {
        self.should.push(query);
        self
    }

    pub fn with_must(mut self, query: FtsQuery) -> Self {
        self.must.push(query);
        self
    }

    pub fn with_must_not(mut self, query: FtsQuery) -> Self {
        self.must_not.push(query);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg(test)]
pub(crate) struct BooleanMatchPlan {
    pub column: String,
    pub should: Vec<MatchQuery>,
    pub must: Vec<MatchQuery>,
    pub must_not: Vec<MatchQuery>,
}

#[cfg(test)]
impl BooleanMatchPlan {
    pub(crate) fn try_build(query: &FtsQuery) -> Option<Self> {
        match query {
            FtsQuery::Match(match_query) => {
                let mut column = None;
                let mut should = Vec::new();
                Self::push_match(&mut should, &mut column, match_query)?;
                Some(Self {
                    column: column?,
                    should,
                    must: Vec::new(),
                    must_not: Vec::new(),
                })
            }
            FtsQuery::Boolean(bool_query) => {
                let mut column = None;
                let should = Self::collect_matches(&bool_query.should, &mut column)?;
                let must = Self::collect_matches(&bool_query.must, &mut column)?;
                let must_not = Self::collect_matches(&bool_query.must_not, &mut column)?;

                if should.is_empty() && must.is_empty() {
                    return None;
                }
                Some(Self {
                    column: column?,
                    should,
                    must,
                    must_not,
                })
            }
            _ => None,
        }
    }

    fn push_match(
        dest: &mut Vec<MatchQuery>,
        column: &mut Option<String>,
        query: &MatchQuery,
    ) -> Option<()> {
        let query_column = query.column.as_ref()?;
        if let Some(existing) = column.as_ref() {
            if existing != query_column {
                return None;
            }
        } else {
            *column = Some(query_column.clone());
        }
        dest.push(query.clone());
        Some(())
    }

    fn collect_matches(
        queries: &[FtsQuery],
        column: &mut Option<String>,
    ) -> Option<Vec<MatchQuery>> {
        let mut matches = Vec::with_capacity(queries.len());
        for query in queries {
            let FtsQuery::Match(match_query) = query else {
                return None;
            };
            Self::push_match(&mut matches, column, match_query)?;
        }
        Some(matches)
    }
}

impl FtsQueryNode for BooleanQuery {
    fn columns(&self) -> HashSet<String> {
        let mut columns = HashSet::new();
        for query in &self.should {
            columns.extend(query.columns());
        }
        for query in &self.must {
            columns.extend(query.columns());
        }
        for query in &self.must_not {
            columns.extend(query.columns());
        }
        columns
    }
}

#[derive(Clone)]
pub struct Tokens {
    tokens: Vec<String>,
    positions: Vec<u32>,
    // None means term groups follow phrase positions. Ngrams require independent
    // Match groups even though their tokenizer emits all tokens at position zero.
    term_groups: Option<Vec<u32>>,
    tokens_map: HashMap<String, usize>,
    token_type: DocType,
}

impl Tokens {
    /// Reconstruct token values, phrase offsets and logical Match groups.
    ///
    /// Each vector must have one entry per token. Tokens sharing a Match group
    /// are alternatives; different groups remain independent even when their
    /// phrase offsets are equal. The token lookup map is rebuilt from values.
    ///
    /// ```
    /// use lance_index::scalar::inverted::query::Tokens;
    /// use lance_index::scalar::inverted::document_tokenizer::DocType;
    /// let tokens = Tokens::try_from_parts(
    ///     vec!["ab".into(), "bc".into()], vec![0, 0], vec![0, 1], DocType::Text,
    /// ).unwrap();
    /// assert_ne!(tokens.term_group(0), tokens.term_group(1));
    /// ```
    pub fn try_from_parts(
        tokens: Vec<String>,
        positions: Vec<u32>,
        term_groups: Vec<u32>,
        token_type: DocType,
    ) -> Result<Self> {
        if tokens.len() != positions.len() || tokens.len() != term_groups.len() {
            return Err(Error::invalid_input(format!(
                "FTS token state has {} tokens, {} phrase positions and {} Match groups; lengths must agree",
                tokens.len(),
                positions.len(),
                term_groups.len(),
            )));
        }
        Ok(Self::with_positions(tokens, positions, token_type).with_term_groups(term_groups))
    }

    pub fn new(tokens: Vec<String>, token_type: DocType) -> Self {
        let positions = (0..tokens.len() as u32).collect();
        Self::with_positions(tokens, positions, token_type)
    }

    pub fn with_positions(tokens: Vec<String>, positions: Vec<u32>, token_type: DocType) -> Self {
        debug_assert_eq!(tokens.len(), positions.len());
        let mut tokens_vec = vec![];
        let mut tokens_map = HashMap::new();
        for (idx, token) in tokens.into_iter().enumerate() {
            tokens_vec.push(token.clone());
            tokens_map.insert(token, idx);
        }

        Self {
            tokens: tokens_vec,
            positions,
            term_groups: None,
            tokens_map,
            token_type,
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub(crate) fn has_repeated_terms(&self) -> bool {
        self.tokens_map.len() < self.tokens.len()
    }

    pub fn token_type(&self) -> &DocType {
        &self.token_type
    }

    pub fn contains(&self, token: &str) -> bool {
        self.tokens_map.contains_key(token)
    }

    pub fn token_index(&self, token: &str) -> Option<usize> {
        self.tokens_map.get(token).copied()
    }

    pub fn get_token(&self, index: usize) -> &str {
        &self.tokens[index]
    }

    pub fn position(&self, index: usize) -> u32 {
        self.positions[index]
    }

    /// The logical Match group for a token. Tokens in one group are alternatives;
    /// an AND query requires a match in every group. Defaults to the token's
    /// phrase position, but ngrams receive independent groups.
    ///
    /// ```
    /// use lance_index::scalar::inverted::query::Tokens;
    /// use lance_index::scalar::inverted::tokenizer::document_tokenizer::DocType;
    /// let tokens = Tokens::with_positions(
    ///     vec!["getusername".into(), "get".into(), "user".into()],
    ///     vec![0, 0, 1],
    ///     DocType::Text,
    /// );
    /// assert_eq!(tokens.term_group(0), tokens.term_group(1));
    /// assert_ne!(tokens.term_group(1), tokens.term_group(2));
    /// ```
    pub fn term_group(&self, index: usize) -> u32 {
        self.term_groups
            .as_ref()
            .map_or_else(|| self.position(index), |groups| groups[index])
    }

    pub(crate) fn with_term_groups(mut self, term_groups: Vec<u32>) -> Self {
        debug_assert_eq!(self.len(), term_groups.len());
        self.term_groups = Some(term_groups);
        self
    }

    /// Posting unions use phrase offsets for phrases and logical groups for Match.
    pub(crate) fn position_for_query(&self, index: usize, is_phrase_query: bool) -> u32 {
        if is_phrase_query {
            self.position(index)
        } else {
            self.term_group(index)
        }
    }
}

impl IntoIterator for Tokens {
    type Item = String;
    type IntoIter = std::vec::IntoIter<String>;

    fn into_iter(self) -> Self::IntoIter {
        self.tokens.into_iter()
    }
}

impl<'a> IntoIterator for &'a Tokens {
    type Item = &'a String;
    type IntoIter = std::slice::Iter<'a, String>;

    fn into_iter(self) -> Self::IntoIter {
        self.tokens.iter()
    }
}

pub fn collect_query_tokens(text: &str, tokenizer: &mut Box<dyn LanceTokenizer>) -> Tokens {
    let token_type = tokenizer.doc_type();
    let has_independent_query_tokens = tokenizer.query_tokens_are_independent();
    let stream = tokenizer.token_stream_for_search(text);
    collect_tokens(stream, token_type, has_independent_query_tokens)
}

/// Tokenize search text, returning tokenizer-specific query syntax errors.
pub fn try_collect_query_tokens(
    text: &str,
    tokenizer: &mut Box<dyn LanceTokenizer>,
) -> Result<Tokens> {
    let token_type = tokenizer.doc_type();
    let has_independent_query_tokens = tokenizer.query_tokens_are_independent();
    let stream = tokenizer.token_stream_for_search(text);
    try_collect_tokens(stream, token_type, has_independent_query_tokens)
}

fn collect_tokens(
    mut stream: lance_tokenizer::BoxTokenStream<'_>,
    token_type: DocType,
    has_independent_query_tokens: bool,
) -> Tokens {
    let mut tokens = Vec::new();
    let mut positions = Vec::new();
    while let Some(token) = stream.next() {
        tokens.push(token.text.clone());
        positions.push(token.position as u32);
    }
    finish_tokens(tokens, positions, token_type, has_independent_query_tokens)
}

fn try_collect_tokens(
    mut stream: lance_tokenizer::BoxTokenStream<'_>,
    token_type: DocType,
    has_independent_query_tokens: bool,
) -> Result<Tokens> {
    let mut tokens = Vec::new();
    let mut positions = Vec::new();
    while let Some(token) = stream
        .try_next()
        .map_err(lance_core::Error::invalid_input)?
    {
        tokens.push(token.text.clone());
        positions.push(token.position as u32);
    }
    Ok(finish_tokens(
        tokens,
        positions,
        token_type,
        has_independent_query_tokens,
    ))
}

fn finish_tokens(
    tokens: Vec<String>,
    mut positions: Vec<u32>,
    token_type: DocType,
    has_independent_query_tokens: bool,
) -> Tokens {
    if let Some(min_position) = positions.iter().copied().min() {
        // Token streams such as Jieba's search mode may emit overlapping terms out of position
        // order. Rebase from the minimum so every position remains valid while preserving gaps.
        for position in &mut positions {
            *position -= min_position;
        }
    }
    let tokens = Tokens::with_positions(tokens, positions, token_type);
    if has_independent_query_tokens {
        let term_groups = (0..tokens.len() as u32).collect();
        tokens.with_term_groups(term_groups)
    } else {
        tokens
    }
}

pub fn has_query_token(
    text: &str,
    tokenizer: &mut Box<dyn LanceTokenizer>,
    query_tokens: &Tokens,
) -> bool {
    let mut stream = tokenizer.token_stream_for_doc(text);
    while let Some(token) = stream.next() {
        if query_tokens.contains(&token.text) {
            return true;
        }
    }
    false
}

fn fill_match_query_columns(
    query: &MatchQuery,
    columns: &[String],
    replace: bool,
) -> Result<Vec<MatchQuery>> {
    if query.column.is_some() && !replace {
        return Ok(vec![query.clone()]);
    }
    if columns.is_empty() {
        return Err(Error::invalid_input(
            "Cannot perform full text search unless an INVERTED index has been created on at least one column".to_string(),
        ));
    }
    Ok(columns
        .iter()
        .map(|column| query.clone().with_column(Some(column.clone())))
        .collect())
}

pub fn fill_fts_query_column(
    query: &FtsQuery,
    columns: &[String],
    replace: bool,
) -> Result<FtsQuery> {
    if !query.is_missing_column() && !replace {
        return Ok(query.clone());
    }
    match query {
        FtsQuery::Match(match_query) => {
            let match_queries = fill_match_query_columns(match_query, columns, replace)?;
            if let [match_query] = match_queries.as_slice() {
                Ok(FtsQuery::Match(match_query.clone()))
            } else {
                Ok(FtsQuery::MultiMatch(MultiMatchQuery { match_queries }))
            }
        }
        FtsQuery::Phrase(phrase_query) => {
            match columns.len() {
                0 => {
                    Err(Error::invalid_input("Cannot perform full text search unless an INVERTED index has been created on at least one column".to_string()))
                }
                1 => {
                    let column = columns[0].clone();
                    let query = phrase_query.clone().with_column(Some(column));
                    Ok(FtsQuery::Phrase(query))
                }
                _ => {
                    Err(Error::invalid_input("the column must be specified in the query".to_string()))
                }
            }
        }
       FtsQuery::Boost(boost_query) => {
            let positive = fill_fts_query_column(&boost_query.positive, columns, replace)?;
            let negative = fill_fts_query_column(&boost_query.negative, columns, replace)?;
            Ok(FtsQuery::Boost(BoostQuery {
                positive: Box::new(positive),
                negative: Box::new(negative),
                negative_boost: boost_query.negative_boost,
            }))
        }
        FtsQuery::MultiMatch(multi_match_query) => {
            let match_queries = multi_match_query
                .match_queries
                .iter()
                .map(|query| fill_match_query_columns(query, columns, replace))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect();
            Ok(FtsQuery::MultiMatch(MultiMatchQuery { match_queries }))
       }
        FtsQuery::CombinedFields(combined_query) => {
            // combined_fields carries its target columns (and per-column boosts)
            // at construction, so there is nothing to fill or replace.
            Ok(FtsQuery::CombinedFields(combined_query.clone()))
        }
        FtsQuery::Boolean(bool_query) => {
            let must = bool_query
                .must
                .iter()
                .map(|query| fill_fts_query_column(query, columns, replace))
                .collect::<Result<Vec<_>>>()?;
            let should = bool_query
                .should
                .iter()
                .map(|query| fill_fts_query_column(query, columns, replace))
                .collect::<Result<Vec<_>>>()?;
            let must_not = bool_query
                .must_not
                .iter()
                .map(|query| fill_fts_query_column(query, columns, replace))
                .collect::<Result<Vec<_>>>()?;
            Ok(FtsQuery::Boolean(BooleanQuery { must, should, must_not }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[case::ngram(
        crate::scalar::inverted::InvertedIndexParams::default()
            .base_tokenizer("ngram".into()).ngram_min_length(2).ngram_max_length(2),
        "abcd", vec!["ab", "bc", "cd"], vec![0, 1, 2], vec![0, 0, 0]
    )]
    #[case::code(
        crate::scalar::inverted::InvertedIndexParams::code().split_identifiers(true),
        "getUserName", vec!["getusername", "get", "user", "name"],
        vec![0, 0, 1, 2], vec![0, 0, 1, 2]
    )]
    #[test]
    fn test_collect_query_tokens_independent_terms_and_alternatives(
        #[case] params: crate::scalar::inverted::InvertedIndexParams,
        #[case] query: &str,
        #[case] expected_tokens: Vec<&str>,
        #[case] expected_term_groups: Vec<u32>,
        #[case] expected_doc_positions: Vec<usize>,
    ) {
        let mut tokenizer = params.build().unwrap();
        for tokens in [
            collect_query_tokens(query, &mut tokenizer),
            try_collect_query_tokens(query, &mut tokenizer).unwrap(),
        ] {
            assert_eq!(tokens.tokens, expected_tokens);
            assert_eq!(
                (0..tokens.len())
                    .map(|index| tokens.term_group(index))
                    .collect::<Vec<_>>(),
                expected_term_groups
            );
            assert_eq!(
                tokens.positions,
                expected_doc_positions
                    .iter()
                    .map(|position| *position as u32)
                    .collect::<Vec<_>>()
            );
        }
        let mut stream = tokenizer.token_stream_for_doc(query);
        let mut doc_positions = Vec::new();
        while let Some(token) = stream.next() {
            doc_positions.push(token.position);
        }
        assert_eq!(doc_positions, expected_doc_positions);
    }

    #[cfg(feature = "tokenizer-jieba")]
    #[test]
    fn test_collect_query_tokens_normalizes_unordered_jieba_positions() {
        let mut jieba = jieba_rs::Jieba::empty();
        jieba.add_word("NGP渗透率", Some(1_000_000), None);
        jieba.add_word("渗透", Some(10_000), None);
        jieba.add_word("透率", Some(10_000), None);
        let analyzer = lance_tokenizer::JiebaTokenizer::new(jieba).analyzer();
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(
            crate::scalar::inverted::tokenizer::document_tokenizer::TextTokenizer::new(analyzer),
        );

        let query = "NGP渗透率";
        let tokens = collect_query_tokens(query, &mut tokenizer);
        let positions = (0..tokens.len())
            .map(|index| tokens.position(index))
            .collect::<Vec<_>>();

        assert_eq!(positions, vec![3, 4, 0]);
    }

    #[test]
    fn test_fuzzy_expansion_mode_and_unicode_auto_boundaries() {
        assert!(!uses_fuzzy_expansion(Some(0)));
        assert!(uses_fuzzy_expansion(Some(1)));
        assert!(uses_fuzzy_expansion(None));

        for (token, expected) in [
            ("", 0),
            ("a", 0),
            ("ab", 0),
            ("abc", 1),
            ("abcd", 1),
            ("abcde", 1),
            ("abcdef", 2),
            ("programming", 2),
            ("你好", 0),
            ("你好啊", 1),
            ("你好啊世界", 1),
            ("你好啊世界呀", 2),
        ] {
            assert_eq!(
                MatchQuery::auto_fuzziness(token),
                expected,
                "unexpected automatic fuzziness for {token:?}"
            );
        }
    }

    #[test]
    fn test_json_fuzzy_options_keep_path_and_type_exact() {
        let automatic = fuzzy_term_options("payload,str,éclair", &DocType::Json, None, 1);
        assert_eq!(automatic.edit_distance, 2);
        assert_eq!(automatic.exact_prefix, "payload,str,é");
        assert_eq!(automatic.fuzzy_suffix, "clair");

        let explicit = fuzzy_term_options("payload,str,éclair", &DocType::Json, Some(1), 0);
        assert_eq!(explicit.edit_distance, 1);
        assert_eq!(explicit.exact_prefix, "payload,str,");
        assert_eq!(explicit.fuzzy_suffix, "éclair");

        let text = fuzzy_term_options("éclair", &DocType::Text, None, 1);
        assert_eq!(text.edit_distance, 2);
        assert_eq!(text.exact_prefix, "é");
        assert_eq!(text.fuzzy_suffix, "clair");
    }

    #[test]
    fn test_boolean_query_introspection_includes_must_not() {
        let implicit = MatchQuery::new("exclude".to_string())
            .with_boost(3.0)
            .with_fuzziness(Some(1))
            .with_max_expansions(10)
            .with_operator(Operator::And)
            .with_prefix_length(2)
            .with_document_granularity(DocumentGranularity::Row);
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Must,
                MatchQuery::new("include".to_string())
                    .with_column(Some("positive_text".to_string()))
                    .into(),
            ),
            (Occur::MustNot, implicit.clone().into()),
        ]));

        assert_eq!(
            query.columns(),
            HashSet::from(["positive_text".to_string()])
        );
        assert!(query.is_missing_column());

        let filled = fill_fts_query_column(
            &query,
            &["positive_text".to_string(), "negative_text".to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            filled.columns(),
            HashSet::from(["positive_text".to_string(), "negative_text".to_string()])
        );
        let FtsQuery::Boolean(filled) = filled else {
            unreachable!()
        };
        let FtsQuery::MultiMatch(expanded) = &filled.must_not[0] else {
            unreachable!()
        };
        assert_eq!(
            expanded.match_queries,
            ["positive_text", "negative_text"]
                .into_iter()
                .map(|column| implicit.clone().with_column(Some(column.to_string())))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_fill_partial_multi_match_columns() {
        use super::*;

        let implicit = MatchQuery::new("include".to_string()).with_boost(2.0);
        let query = FtsQuery::MultiMatch(MultiMatchQuery {
            match_queries: vec![
                MatchQuery::new("include".to_string())
                    .with_column(Some("a".to_string()))
                    .with_boost(3.0),
                implicit.clone(),
            ],
        });

        let filled =
            fill_fts_query_column(&query, &["a".to_string(), "b".to_string()], false).unwrap();
        let FtsQuery::MultiMatch(filled) = filled else {
            unreachable!()
        };
        assert_eq!(
            filled.match_queries,
            vec![
                MatchQuery::new("include".to_string())
                    .with_column(Some("a".to_string()))
                    .with_boost(3.0),
                implicit.clone().with_column(Some("a".to_string())),
                implicit.with_column(Some("b".to_string())),
            ]
        );
    }

    #[test]
    fn test_match_query_serde() {
        use super::*;
        use serde_json::json;

        let query = MatchQuery::new("hello world".to_string())
            .with_column(Some("text".to_string()))
            .with_boost(2.0)
            .with_fuzziness(Some(1))
            .with_max_expansions(10)
            .with_operator(Operator::And);

        let serialized = serde_json::to_value(&query).unwrap();
        let expected = json!({
            "column": "text",
            "terms": "hello world",
            "boost": 2.0,
            "fuzziness": 1,
            "max_expansions": 10,
            "operator": "And",
            "prefix_length": 0,
        });
        assert_eq!(serialized, expected);

        let expected = json!({
            "column": "text",
            "terms": "hello world",
        });
        let query = serde_json::from_str::<MatchQuery>(&expected.to_string()).unwrap();
        assert_eq!(query.column, Some("text".to_owned()));
        assert_eq!(query.terms, "hello world");
        assert_eq!(query.boost, 1.0);
        assert_eq!(query.fuzziness, Some(0));
        assert_eq!(query.max_expansions, 50);
        assert_eq!(query.operator, Operator::Or);
        assert_eq!(query.prefix_length, 0);
        assert_eq!(query.document_granularity, None);

        let auto: MatchQuery = serde_json::from_value(json!({
            "column": "text",
            "terms": "hello world",
            "fuzziness": null,
        }))
        .unwrap();
        assert_eq!(auto.fuzziness, None);

        assert!(!query.last_as_prefix);
        let prefix = query.clone().with_last_as_prefix(true);
        let serialized = serde_json::to_value(&prefix).unwrap();
        assert_eq!(serialized["last_as_prefix"], true);
        assert_eq!(
            serde_json::from_value::<MatchQuery>(serialized).unwrap(),
            prefix
        );

        let query = query.with_document_granularity(DocumentGranularity::ListElement);
        assert_eq!(
            query.document_granularity,
            Some(DocumentGranularity::ListElement)
        );
        let serialized = serde_json::to_value(&query).unwrap();
        assert_eq!(serialized["document_granularity"], "list_element");
        assert_eq!(
            serde_json::from_value::<MatchQuery>(serialized).unwrap(),
            query
        );
    }

    #[test]
    fn test_phrase_query_serde() {
        use super::*;
        use serde_json::json;

        let query = json!({
            "terms": "hello world",
        });
        let expected = PhraseQuery::new("hello world".to_string());
        let query: PhraseQuery = serde_json::from_value(query).unwrap();
        assert_eq!(query, expected);

        let query = json!({
            "terms": "hello world",
            "column": "text",
            "slop": 2,
        });
        let expected = PhraseQuery::new("hello world".to_string())
            .with_column(Some("text".to_string()))
            .with_slop(2);
        let query: PhraseQuery = serde_json::from_value(query).unwrap();
        assert_eq!(query, expected);

        assert!(!query.allow_text_fallback);
        let serialized = serde_json::to_value(&query).unwrap();
        assert!(serialized.get("allow_text_fallback").is_none());
        let fallback = query.clone().with_allow_text_fallback(true);
        let serialized = serde_json::to_value(&fallback).unwrap();
        assert_eq!(serialized["allow_text_fallback"], true);
        assert_eq!(
            serde_json::from_value::<PhraseQuery>(serialized).unwrap(),
            fallback
        );

        let query = query.with_document_granularity(DocumentGranularity::ListElement);
        let serialized = serde_json::to_value(&query).unwrap();
        assert_eq!(serialized["document_granularity"], "list_element");
        assert_eq!(
            serde_json::from_value::<PhraseQuery>(serialized).unwrap(),
            query
        );
    }

    #[test]
    fn test_boolean_match_plan_match_query() {
        use super::*;

        let query = MatchQuery::new("hello".to_string()).with_column(Some("text".to_string()));
        let plan = BooleanMatchPlan::try_build(&FtsQuery::Match(query.clone())).unwrap();
        assert_eq!(plan.column, "text");
        assert_eq!(plan.should, vec![query]);
        assert!(plan.must.is_empty());
        assert!(plan.must_not.is_empty());
    }

    #[test]
    fn test_boolean_match_plan_boolean_query() {
        use super::*;

        let should = MatchQuery::new("a".to_string()).with_column(Some("text".to_string()));
        let must = MatchQuery::new("b".to_string()).with_column(Some("text".to_string()));
        let must_not = MatchQuery::new("c".to_string()).with_column(Some("text".to_string()));
        let query = BooleanQuery::new(vec![
            (Occur::Should, should.clone().into()),
            (Occur::Must, must.clone().into()),
            (Occur::MustNot, must_not.clone().into()),
        ]);
        let plan = BooleanMatchPlan::try_build(&FtsQuery::Boolean(query)).unwrap();
        assert_eq!(plan.column, "text");
        assert_eq!(plan.should, vec![should]);
        assert_eq!(plan.must, vec![must]);
        assert_eq!(plan.must_not, vec![must_not]);
    }

    #[test]
    fn test_boolean_query_columns_include_must_not() {
        use super::*;

        let must = MatchQuery::new("required".to_string()).with_column(Some("title".to_string()));
        let must_not = MatchQuery::new("blocked".to_string()).with_column(Some("body".to_string()));
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, must.into()),
            (Occur::MustNot, must_not.into()),
        ]));

        assert_eq!(
            query.columns(),
            HashSet::from(["title".to_string(), "body".to_string()])
        );
        assert!(!query.is_missing_column());
    }

    #[test]
    fn test_boolean_query_missing_must_not_column_is_detected() {
        use super::*;

        let must = MatchQuery::new("required".to_string()).with_column(Some("title".to_string()));
        let must_not = MatchQuery::new("blocked".to_string());
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, must.into()),
            (Occur::MustNot, must_not.into()),
        ]));

        assert!(query.is_missing_column());
    }

    #[test]
    fn test_boolean_match_plan_rejects_mixed_columns() {
        use super::*;

        let should = MatchQuery::new("a".to_string()).with_column(Some("text".to_string()));
        let must = MatchQuery::new("b".to_string()).with_column(Some("title".to_string()));
        let query = BooleanQuery::new(vec![
            (Occur::Should, should.into()),
            (Occur::Must, must.into()),
        ]);
        assert!(BooleanMatchPlan::try_build(&FtsQuery::Boolean(query)).is_none());
    }

    #[test]
    fn test_boolean_match_plan_rejects_non_match_queries() {
        use super::*;

        let phrase =
            PhraseQuery::new("hello world".to_string()).with_column(Some("text".to_string()));
        let query = BooleanQuery::new(vec![(Occur::Should, phrase.into())]);
        assert!(BooleanMatchPlan::try_build(&FtsQuery::Boolean(query)).is_none());
    }

    #[test]
    fn test_boolean_match_plan_rejects_only_must_not() {
        use super::*;

        let must_not = MatchQuery::new("c".to_string()).with_column(Some("text".to_string()));
        let query = BooleanQuery::new(vec![(Occur::MustNot, must_not.into())]);
        assert!(BooleanMatchPlan::try_build(&FtsQuery::Boolean(query)).is_none());
    }

    #[test]
    fn test_boolean_match_plan_rejects_missing_column() {
        use super::*;

        let query = MatchQuery::new("hello".to_string());
        assert!(BooleanMatchPlan::try_build(&FtsQuery::Match(query)).is_none());
    }

    #[test]
    fn test_combined_fields_query_serde() {
        use super::*;
        use serde_json::json;

        let query = CombinedFieldsQuery::try_new(
            "hello world".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap()
        .try_with_boosts(vec![2.0, 1.0])
        .unwrap()
        .with_operator(Operator::And);

        // Serializes with multi_match-style keys, plus a round-tripped operator.
        let serialized = serde_json::to_value(&query).unwrap();
        let expected = json!({
            "query": "hello world",
            "columns": ["title", "body"],
            "boost": [2.0, 1.0],
            "operator": "And",
        });
        assert_eq!(serialized, expected);

        // The wire format is a contract, so pin the exact bytes (key order
        // included), not just the equivalent `Value`.
        assert_eq!(
            serde_json::to_string(&query).unwrap(),
            r#"{"query":"hello world","columns":["title","body"],"boost":[2.0,1.0],"operator":"And"}"#
        );

        let deserialized: CombinedFieldsQuery = serde_json::from_value(serialized).unwrap();
        assert_eq!(deserialized, query);
        assert_eq!(deserialized.boost(), 1.0);

        let query = query.try_with_boost(0.5).unwrap();
        let serialized = serde_json::to_value(&query).unwrap();
        assert_eq!(serialized["boost"], json!([2.0, 1.0]));
        assert_eq!(serialized["query_boost"], json!(0.5));

        // Round-trips as a wrapped FtsQuery variant under the "combined_fields" tag.
        let wrapped = FtsQuery::CombinedFields(query);
        let value = serde_json::to_value(&wrapped).unwrap();
        assert!(value.get("combined_fields").is_some());
        let round_trip: FtsQuery = serde_json::from_value(value).unwrap();
        assert_eq!(round_trip, wrapped);
    }

    fn per_leaf_multi_match() -> MultiMatchQuery {
        MultiMatchQuery {
            match_queries: vec![
                MatchQuery::new("alpha beta".to_string())
                    .with_column(Some("title".to_string()))
                    .with_operator(Operator::And)
                    .with_boost(2.0)
                    .with_fuzziness(None)
                    .with_document_granularity(DocumentGranularity::Row),
                MatchQuery::new("gamma delta".to_string())
                    .with_column(Some("body".to_string()))
                    .with_operator(Operator::And)
                    .with_fuzziness(Some(2))
                    .with_max_expansions(7)
                    .with_prefix_length(3),
            ],
        }
    }

    #[test]
    fn test_multi_match_query_serde_round_trip() {
        let query = FtsQuery::MultiMatch(per_leaf_multi_match());
        let json = serde_json::to_string(&query).unwrap();
        let round_trip: FtsQuery = serde_json::from_str(&json).unwrap();
        assert_eq!(round_trip, query);
    }

    #[test]
    fn test_multi_match_query_serde_nested_round_trip() {
        let query = FtsQuery::Boost(BoostQuery::new(
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, FtsQuery::MultiMatch(per_leaf_multi_match())),
                (
                    Occur::MustNot,
                    FtsQuery::Match(
                        MatchQuery::new("epsilon".to_string())
                            .with_column(Some("body".to_string())),
                    ),
                ),
            ])),
            FtsQuery::MultiMatch(per_leaf_multi_match()),
            Some(0.3),
        ));
        let json = serde_json::to_string(&query).unwrap();
        let round_trip: FtsQuery = serde_json::from_str(&json).unwrap();
        assert_eq!(round_trip, query);
    }

    #[test]
    fn test_multi_match_query_legacy_serde() {
        use serde_json::json;

        // Writers predating `match_queries` send only these keys; every leaf is
        // a default `MatchQuery` over the shared terms.
        let legacy = json!({
            "query": "alpha beta",
            "columns": ["title", "body"],
            "boost": [2.0, 1.0],
        });
        let query: MultiMatchQuery = serde_json::from_value(legacy).unwrap();
        let expected = MultiMatchQuery::try_new(
            "alpha beta".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap()
        .try_with_boosts(vec![2.0, 1.0])
        .unwrap();
        assert_eq!(query, expected);

        let without_boost: MultiMatchQuery =
            serde_json::from_value(json!({"query": "alpha", "columns": ["title"]})).unwrap();
        assert_eq!(without_boost.match_queries[0].boost, 1.0);

        let error = serde_json::from_value::<MultiMatchQuery>(json!({"columns": ["title"]}))
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing field `query`"), "{error}");
        let error = serde_json::from_value::<MultiMatchQuery>(json!({"match_queries": []}))
            .unwrap_err()
            .to_string();
        assert!(error.contains("no match queries"), "{error}");

        // A reader predating `match_queries` still finds the legacy keys and
        // degrades as before: the first leaf's terms over every column.
        let serialized = serde_json::to_value(per_leaf_multi_match()).unwrap();
        assert_eq!(serialized["query"], "alpha beta");
        assert_eq!(serialized["columns"], json!(["title", "body"]));
        assert_eq!(serialized["boost"], json!([2.0, 1.0]));
    }

    #[test]
    fn test_combined_fields_query_defaults() {
        use super::*;
        use serde_json::json;

        // Omitting boost + operator defaults weights to 1.0 and the operator to Or.
        let value = json!({
            "query": "hello",
            "columns": ["title", "body"],
        });
        let query: CombinedFieldsQuery = serde_json::from_value(value).unwrap();
        assert_eq!(query.terms(), "hello");
        assert_eq!(
            query.weighted_columns().collect::<Vec<_>>(),
            vec![("title", 1.0), ("body", 1.0)]
        );
        assert_eq!(query.operator(), Operator::Or);
    }

    #[test]
    fn test_combined_fields_query_validation() {
        use super::*;

        // Assert the result is an invalid-input error whose message names the
        // rejected cause, not just that it failed.
        let assert_invalid_input = |result: Result<CombinedFieldsQuery>, needle: &str| {
            let err = result.unwrap_err();
            assert!(
                matches!(&err, Error::InvalidInput { .. }),
                "expected InvalidInput, got {err:?}"
            );
            assert!(
                err.to_string().contains(needle),
                "error {err:?} should mention {needle:?}"
            );
        };

        // Empty columns are rejected.
        assert_invalid_input(
            CombinedFieldsQuery::try_new("hello".to_string(), vec![]),
            "no columns",
        );

        // Duplicate columns are rejected (they would double-count postings).
        assert_invalid_input(
            CombinedFieldsQuery::try_new(
                "hello".to_string(),
                vec!["title".to_string(), "title".to_string()],
            ),
            "duplicated",
        );

        let query = CombinedFieldsQuery::try_new(
            "hello".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap();

        for boost in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_invalid_input(
                query.clone().try_with_boost(boost),
                "finite and non-negative",
            );
        }
        assert_eq!(
            query
                .clone()
                .try_with_boost(-0.0)
                .unwrap()
                .boost()
                .to_bits(),
            0
        );
        // A boost count that does not match the column count is rejected in both
        // directions, and the message names both lengths.
        assert_invalid_input(
            query.clone().try_with_boosts(vec![1.0]),
            "number of boosts (1) must match the number of columns (2)",
        );
        assert_invalid_input(
            query.clone().try_with_boosts(vec![1.0, 1.0, 1.0]),
            "number of boosts (3) must match the number of columns (2)",
        );

        // Weights outside [1, 2^20] are rejected: below 1 breaks Lucene's
        // additive length norm, above 2^20 could overflow the blended length.
        // NaN and the infinities fall outside the range as well.
        let out_of_range = "must be a finite value in [1, 1048576]";
        for boosts in [
            vec![1.0, 0.5],
            vec![0.0, 1.0],
            vec![f32::NAN, 1.0],
            vec![f32::INFINITY, 1.0],
            vec![f32::NEG_INFINITY, 1.0],
            vec![1.0, f32::MAX],
            vec![1.0, 1_048_577.0],
        ] {
            assert_invalid_input(query.clone().try_with_boosts(boosts), out_of_range);
        }
        // The message names the offending column and its value.
        assert_invalid_input(query.clone().try_with_boosts(vec![1.0, 0.5]), "'body'");
        assert_invalid_input(query.clone().try_with_boosts(vec![1.0, 0.5]), "got 0.5");

        // Fractional weights >= 1 are accepted, and so is the upper bound itself.
        assert!(query.clone().try_with_boosts(vec![1.5, 2.0]).is_ok());
        assert!(query.try_with_boosts(vec![1.0, 1_048_576.0]).is_ok());
    }

    /// The columns and their weights cannot be desynced by any operation the type
    /// permits, which is what the execution boundary relies on when it iterates
    /// [`CombinedFieldsQuery::weighted_columns`].
    ///
    /// Field privacy carries the structural half and the compiler enforces it, so
    /// the only thing left to check at runtime is that `try_new` and
    /// `try_with_boosts`, the sole mutation paths, keep the pairs aligned.
    #[test]
    fn test_combined_fields_query_pairing_is_stable() {
        use super::*;

        let query = CombinedFieldsQuery::try_new(
            "hello".to_string(),
            vec!["title".to_string(), "body".to_string(), "tags".to_string()],
        )
        .unwrap();
        // Defaults: one weight per column, in query order.
        assert_eq!(
            query.weighted_columns().collect::<Vec<_>>(),
            vec![("title", 1.0), ("body", 1.0), ("tags", 1.0)]
        );

        let query = query.try_with_boosts(vec![3.0, 1.0, 2.5]).unwrap();
        assert_eq!(
            query.weighted_columns().collect::<Vec<_>>(),
            vec![("title", 3.0), ("body", 1.0), ("tags", 2.5)]
        );
        // The name-only view and the pair view agree on order and length, so a
        // consumer that reads either sees the same columns.
        assert_eq!(
            query.column_names().collect::<Vec<_>>(),
            query
                .weighted_columns()
                .map(|(column, _)| column)
                .collect::<Vec<_>>()
        );
        assert_eq!(query.column_names().len(), 3);
        // The `FtsQueryNode` set view still reports the target columns, and is not
        // shadowed by the inherent accessors.
        assert_eq!(
            FtsQueryNode::columns(&query),
            HashSet::from(["title".to_string(), "body".to_string(), "tags".to_string()])
        );

        // A rejected boost list leaves no partially updated query behind: the
        // builder consumes `self`, so the caller keeps the validated value.
        let rejected = query.clone().try_with_boosts(vec![1.0, f32::MAX, 1.0]);
        assert!(rejected.is_err());
        assert_eq!(
            query.weighted_columns().collect::<Vec<_>>(),
            vec![("title", 3.0), ("body", 1.0), ("tags", 2.5)]
        );

        // Clone/PartialEq compare the pairs, so a differing weight is a differing
        // query even when the column lists match.
        assert_eq!(query.clone(), query);
        let reweighted = query.clone().try_with_boosts(vec![3.0, 1.0, 2.0]).unwrap();
        assert_ne!(reweighted, query);
        // Debug renders the columns with their weights.
        let debug = format!("{:?}", query);
        assert!(debug.contains("title"), "unexpected Debug output: {debug}");
        assert!(debug.contains("2.5"), "unexpected Debug output: {debug}");
    }

    #[test]
    fn test_fts_query_expands_vocabulary() {
        use super::*;

        let exact_params = FtsSearchParams::new();
        let fuzzy_params = FtsSearchParams::new().with_fuzziness(Some(1));
        let auto_params = FtsSearchParams::new().with_fuzziness(None);
        let prefix_params = FtsSearchParams::new().with_last_as_prefix(true);

        // Match leaves own their fuzziness and prefix settings and override params.
        let exact_match: FtsQuery = MatchQuery::new("lance".to_string()).into();
        assert!(!exact_match.expands_vocabulary(&exact_params));
        assert!(!exact_match.expands_vocabulary(&fuzzy_params));
        assert!(!exact_match.expands_vocabulary(&prefix_params));

        let fuzzy_match: FtsQuery = MatchQuery::new("lance".to_string())
            .with_fuzziness(Some(1))
            .into();
        let auto_match: FtsQuery = MatchQuery::new("lance".to_string())
            .with_fuzziness(None)
            .into();
        let prefix_match: FtsQuery = MatchQuery::new("lance".to_string())
            .with_last_as_prefix(true)
            .into();
        assert!(fuzzy_match.expands_vocabulary(&exact_params));
        assert!(auto_match.expands_vocabulary(&exact_params));
        assert!(prefix_match.expands_vocabulary(&exact_params));

        // Phrase leaves inherit top-level params.
        let phrase: FtsQuery = PhraseQuery::new("lance db".to_string()).into();
        assert!(!phrase.expands_vocabulary(&exact_params));
        assert!(phrase.expands_vocabulary(&fuzzy_params));
        assert!(phrase.expands_vocabulary(&auto_params));
        assert!(phrase.expands_vocabulary(&prefix_params));

        // CombinedFields matches terms exactly regardless of params.
        let combined: FtsQuery = CombinedFieldsQuery::try_new(
            "lance".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap()
        .into();
        assert!(!combined.expands_vocabulary(&exact_params));
        assert!(!combined.expands_vocabulary(&fuzzy_params));
        assert!(!combined.expands_vocabulary(&prefix_params));

        // Boost checks both positive and negative branches.
        let boost_exact: FtsQuery =
            BoostQuery::new(exact_match.clone(), exact_match.clone(), Some(0.5)).into();
        assert!(!boost_exact.expands_vocabulary(&fuzzy_params));
        let boost_pos: FtsQuery =
            BoostQuery::new(fuzzy_match.clone(), exact_match.clone(), Some(0.5)).into();
        assert!(boost_pos.expands_vocabulary(&exact_params));
        let boost_neg: FtsQuery =
            BoostQuery::new(exact_match.clone(), prefix_match, Some(0.5)).into();
        assert!(boost_neg.expands_vocabulary(&exact_params));
        let boost_phrase: FtsQuery =
            BoostQuery::new(exact_match.clone(), phrase.clone(), Some(0.5)).into();
        assert!(!boost_phrase.expands_vocabulary(&exact_params));
        assert!(boost_phrase.expands_vocabulary(&fuzzy_params));

        // MultiMatch checks every child MatchQuery.
        let multi_exact: FtsQuery = MultiMatchQuery::try_new(
            "lance".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap()
        .into();
        assert!(!multi_exact.expands_vocabulary(&fuzzy_params));
        let multi_expanding: FtsQuery = MultiMatchQuery {
            match_queries: vec![
                MatchQuery::new("lance".to_string()).with_column(Some("title".to_string())),
                MatchQuery::new("lance".to_string())
                    .with_column(Some("body".to_string()))
                    .with_last_as_prefix(true),
            ],
        }
        .into();
        assert!(multi_expanding.expands_vocabulary(&exact_params));

        // Boolean checks empty, must, should, and must_not clauses.
        let bool_empty: FtsQuery = BooleanQuery::new(std::iter::empty()).into();
        assert!(!bool_empty.expands_vocabulary(&fuzzy_params));
        let occur_makers: [fn() -> Occur; 3] =
            [|| Occur::Must, || Occur::Should, || Occur::MustNot];
        for make_occur in occur_makers {
            let exact_bool: FtsQuery =
                BooleanQuery::new([(make_occur(), exact_match.clone())]).into();
            assert!(!exact_bool.expands_vocabulary(&fuzzy_params));

            let fuzzy_bool: FtsQuery =
                BooleanQuery::new([(make_occur(), fuzzy_match.clone())]).into();
            assert!(fuzzy_bool.expands_vocabulary(&exact_params));

            let phrase_bool: FtsQuery = BooleanQuery::new([(make_occur(), phrase.clone())]).into();
            assert!(!phrase_bool.expands_vocabulary(&exact_params));
            assert!(phrase_bool.expands_vocabulary(&prefix_params));
        }
    }
}
