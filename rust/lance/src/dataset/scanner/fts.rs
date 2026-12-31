// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Full-text query preparation and physical FTS planning.
//!
//! This module resolves query columns and document granularity, checks segment
//! and fragment coverage, and chooses indexed, residual, hybrid, or flat plans.
//! Statistics, overlay visibility, WAND bounds, prefilter masks, and score
//! ordering must remain exact; unsupported coverage falls back without changing
//! query semantics. Tests live below and in
//! `dataset/tests/dataset_scanner_plans.rs`.

use crate::dataset::rowids::DomainMask;
use crate::io::exec::AddRowAddrExec;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::{DataType, Schema as ArrowSchema, SortOptions};
use async_recursion::async_recursion;
use datafusion::common::{JoinType, NullEquality};
use datafusion::functions_aggregate;
use datafusion::logical_expr::lit;
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{ExecutionPlan, expressions};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{LexOrdering, Partitioning, PhysicalExpr};
use datafusion_physical_plan::empty::EmptyExec;
use datafusion_physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion_physical_plan::projection::ProjectionExec;
use futures::future::BoxFuture;
use lance_arrow::SchemaExt as ArrowSchemaExt;
use lance_core::datatypes::{OnMissing, format_field_path_minimal};
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{
    BooleanQuery, CombinedFieldsQuery, FtsQuery, FtsSearchParams, MatchQuery, Operator,
    PhraseQuery, fill_fts_query_column,
};
use lance_index::scalar::inverted::{
    CombinedFieldsBM25Scorer, DocumentGranularity, FtsGlobalStatisticsAccumulator,
    FtsIdentityDomain, INVERTED_INDEX_VERSION_V2, INVERTED_INDEX_VERSION_V3, PreparedFtsQueryLeaf,
    SCORE_COL, SCORE_FIELD, fts_schema, validate_fts_global_statistics_query,
};
use lance_index::scalar::registry::VALUE_COLUMN_NAME;
use lance_index::vector::DIST_COL;
use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::Dataset;
use crate::dataset::index::IndexReadSchedulers;
use crate::index::loading::{DatasetIndexInternalExt, load_all_indices};
use crate::index::scalar::fetch_index_details;
use crate::index::scalar::inverted::{
    load_segment_details, normalize_inverted_details, resolve_fts_field,
    resolve_query_document_granularity, validate_combined_fields_target_column,
};
use crate::index::visibility::IndexVisibility;
use crate::io::exec::fts::segments::{
    MIN_CGROUP_FTS_STATS_OPEN_MEMORY_BUDGET_BYTES, estimated_fts_stats_segment_bytes,
    fts_global_statistics_open_concurrency, fts_stats_budget_permits, fts_stats_first_wave_len,
    fts_stats_open_memory_budget_for_cgroup, open_fts_segment_without_coverage_shared,
};
use crate::io::exec::fts::{
    BoolSlot, BooleanQueryExec, BoostQueryExec, CombinedFieldsQueryExec, CompoundQueryExec,
    CrossColumnCompoundQueryExec, FlatCombinedFieldsExec, FlatMatchFilterExec, FlatMatchQueryExec,
    FlatStatsCoverage, FlatStatsScope, FtsDocumentExec, HybridCompoundQueryExec, MatchQueryExec,
    MinimumShouldMatchExec, PhraseQueryExec, SharedFtsScorer, SharedFtsScorerExec,
    SharedRerankInputExec, build_boolean_query_children_with_schema,
};
use crate::io::exec::utils::PreFilterMasks;
use crate::io::exec::{
    FilterPlan as ExprFilterPlan, LanceFilterExec, PreFilterSource, RowAddrMaskFilterExec,
};
use crate::{Error, Result};

use super::minhash::UncoveredRowIdentity;
use super::vector::VectorFilter;
use super::{FilterPlan, PlannedFilteredScan, Scanner, fts_indexed_columns};

/// Filter inputs shared by every leaf of a full-text query. Each leaf
/// supplies its own stale rows and may have a different prefilter source.
#[derive(Clone, Copy)]
struct FtsPlanContext<'a> {
    filter_plan: &'a ExprFilterPlan,
    overlay_domain: MaskDomain,
    external_mask: Option<&'a Arc<RowAddrMask>>,
}

impl FtsPlanContext<'_> {
    async fn masks(&self, stale_rows: &IndexVisibility) -> Result<PreFilterMasks> {
        PreFilterMasks::from_visibility(
            stale_rows,
            self.overlay_domain,
            self.external_mask.cloned(),
        )
        .await
    }
}

pub(super) enum FtsOverlayPlan {
    Unchanged(Option<Vec<IndexMetadata>>),
    RowLevel {
        stale_rows: IndexVisibility,
        segments: Vec<IndexMetadata>,
    },
    FullScan,
}

fn collect_fts_columns_in_order(query: &FtsQuery) -> Vec<String> {
    fn visit(query: &FtsQuery, columns: &mut Vec<String>, seen: &mut HashSet<String>) {
        match query {
            FtsQuery::Match(query) => {
                if let Some(column) = &query.column
                    && seen.insert(column.clone())
                {
                    columns.push(column.clone());
                }
            }
            FtsQuery::Phrase(query) => {
                if let Some(column) = &query.column
                    && seen.insert(column.clone())
                {
                    columns.push(column.clone());
                }
            }
            FtsQuery::Boost(query) => {
                visit(&query.positive, columns, seen);
                visit(&query.negative, columns, seen);
            }
            FtsQuery::MultiMatch(query) => {
                for match_query in &query.match_queries {
                    if let Some(column) = &match_query.column
                        && seen.insert(column.clone())
                    {
                        columns.push(column.clone());
                    }
                }
            }
            FtsQuery::Boolean(query) => {
                for child in query
                    .should
                    .iter()
                    .chain(&query.must)
                    .chain(&query.must_not)
                {
                    visit(child, columns, seen);
                }
            }
            FtsQuery::CombinedFields(query) => {
                for column in query.column_names() {
                    if seen.insert(column.to_string()) {
                        columns.push(column.to_string());
                    }
                }
            }
        }
    }

    let mut columns = Vec::new();
    let mut seen = HashSet::new();
    visit(query, &mut columns, &mut seen);
    columns
}

fn collect_phrase_columns(query: &FtsQuery, columns: &mut HashSet<String>) {
    match query {
        FtsQuery::Phrase(query) => {
            if let Some(column) = &query.column {
                columns.insert(column.clone());
            }
        }
        FtsQuery::Boost(query) => {
            collect_phrase_columns(&query.positive, columns);
            collect_phrase_columns(&query.negative, columns);
        }
        FtsQuery::Boolean(query) => {
            for child in query
                .should
                .iter()
                .chain(&query.must)
                .chain(&query.must_not)
            {
                collect_phrase_columns(child, columns);
            }
        }
        // combined_fields is term-based; it never needs positions.
        FtsQuery::Match(_) | FtsQuery::MultiMatch(_) | FtsQuery::CombinedFields(_) => {}
    }
}

pub(super) async fn load_physical_fts_details(
    dataset: &Dataset,
    column: &str,
    segment: &IndexMetadata,
) -> Result<InvertedIndexDetails> {
    let details = fetch_index_details(dataset, column, segment).await?;
    let details = InvertedIndexDetails::decode(details.value.as_slice()).map_err(|err| {
        Error::io(format!(
            "failed to decode InvertedIndexDetails payload: {err}"
        ))
    })?;
    normalize_inverted_details(segment, details)
}

/// The error for a phrase on an index without positions. Only a `standalone`
/// phrase query can use `allow_text_fallback`: the compound scorer checks positions
/// while it iterates postings and cannot read text, so a phrase inside a Boolean
/// or Boost query needs positions, even when each leaf gets its own plan.
pub(super) fn phrase_needs_positions(index_name: &str, standalone: bool) -> Error {
    let hint = if standalone {
        ", or set allow_text_fallback=True on the phrase query to check each candidate row's text"
    } else {
        ""
    };
    Error::invalid_input(format!(
        "position is not found but required for phrase queries, try recreating the index with \
         positions (with_position=True){hint} (FTS index '{index_name}')"
    ))
}

fn supports_compound_scorer(query: &FtsQuery) -> bool {
    fn supports_shape(query: &FtsQuery) -> bool {
        match query {
            FtsQuery::Match(_) | FtsQuery::Phrase(_) | FtsQuery::MultiMatch(_) => true,
            // BM25F blends term statistics across columns, so it cannot be a leaf
            // of the single-index compound scorer. Such trees keep the
            // union/sort plan built by `plan_combined_fields_query`.
            FtsQuery::CombinedFields(_) => false,
            FtsQuery::Boolean(query) => {
                (!query.should.is_empty() || !query.must.is_empty())
                    && query
                        .should
                        .iter()
                        .chain(&query.must)
                        .chain(&query.must_not)
                        .all(supports_shape)
            }
            FtsQuery::Boost(query) => {
                supports_shape(&query.positive) && supports_shape(&query.negative)
            }
        }
    }

    if matches!(query, FtsQuery::Match(_) | FtsQuery::Phrase(_)) || !supports_shape(query) {
        return false;
    }
    let columns = collect_fts_columns_in_order(query);
    !columns.is_empty() && (!matches!(query, FtsQuery::MultiMatch(_)) || columns.len() == 1)
}

fn supports_indexed_stats_residual_compound(query: &FtsQuery) -> bool {
    match query {
        // The residual path matches exact analyzed terms. A leaf that expands
        // its vocabulary needs the indexed plus flat fallback.
        FtsQuery::Match(query) => !query.expands_vocabulary(),
        // MemWAL phrase matching currently collapses tokenizer position gaps.
        // Keep phrase queries on the established fallback until it can retain
        // those gaps exactly (notably when stop words are configured).
        FtsQuery::Phrase(_) => false,
        FtsQuery::Boost(query) => {
            supports_indexed_stats_residual_compound(&query.positive)
                && supports_indexed_stats_residual_compound(&query.negative)
        }
        FtsQuery::MultiMatch(query) => query
            .match_queries
            .iter()
            .all(|query| !query.expands_vocabulary()),
        FtsQuery::Boolean(query) => query
            .should
            .iter()
            .chain(&query.must)
            .chain(&query.must_not)
            .all(supports_indexed_stats_residual_compound),
        // The compound scorer scores each leaf from one column's index, which a
        // cross-field blend cannot be expressed as.
        FtsQuery::CombinedFields(_) => false,
    }
}

/// Whether any leaf picks its terms from the vocabulary, as fuzzy and
/// `last_as_prefix` leaves do. Those terms come from every fragment, not only
/// the scanned ones, so the leaf result depends on what is unindexed anywhere.
fn has_vocabulary_expansion(query: &FtsQuery) -> bool {
    match query {
        FtsQuery::Match(query) => query.expands_vocabulary(),
        FtsQuery::Phrase(_) => false,
        FtsQuery::MultiMatch(query) => query
            .match_queries
            .iter()
            .any(|query| query.expands_vocabulary()),
        FtsQuery::CombinedFields(_) => false,
        FtsQuery::Boost(query) => {
            has_vocabulary_expansion(&query.positive) || has_vocabulary_expansion(&query.negative)
        }
        FtsQuery::Boolean(query) => query
            .should
            .iter()
            .chain(&query.must)
            .chain(&query.must_not)
            .any(has_vocabulary_expansion),
    }
}

const MAX_QUERY_LOCAL_RESIDUAL_ROWS: usize = 100_000;

fn has_bounded_query_local_residual_rows(fragments: &[Fragment]) -> bool {
    fragments
        .iter()
        .try_fold(0usize, |total, fragment| {
            total.checked_add(fragment.physical_rows?)
        })
        .is_some_and(|total| total <= MAX_QUERY_LOCAL_RESIDUAL_ROWS)
}

fn has_complete_hybrid_fts_coverage(
    segments: &[IndexMetadata],
    residual_fragments: &[Fragment],
    target_fragments: &[Fragment],
) -> bool {
    let Some(target) = target_fragments
        .iter()
        .map(|fragment| u32::try_from(fragment.id).ok())
        .collect::<Option<RoaringBitmap>>()
    else {
        return false;
    };
    let Some(residual) = residual_fragments
        .iter()
        .map(|fragment| u32::try_from(fragment.id).ok())
        .collect::<Option<RoaringBitmap>>()
    else {
        return false;
    };
    let mut indexed = RoaringBitmap::new();
    for segment in segments {
        let Some(coverage) = segment.fragment_bitmap.as_ref() else {
            return false;
        };
        if !indexed.is_disjoint(coverage) {
            return false;
        }
        indexed |= coverage;
    }
    if !indexed.is_subset(&target) || !indexed.is_disjoint(&residual) {
        return false;
    }
    indexed | residual == target
}

/// An empty FTS result for an explicit zero candidate budget.
///
/// A zero fetch must not reach `SortExec`: DataFusion lowers it into a `TopK`
/// heap that asserts `k > 0`. Filtering with a false predicate keeps the input
/// schema and still executes the child, so checks that only run during
/// execution (notably `combined_fields` tokenizer compatibility) still report
/// their errors. The coalesce gives the sort its single input partition, and a
/// fetch-less sort is not a distribution-only operator, so `EnforceDistribution`
/// cannot strip the single-partition output. The sort also consumes the whole
/// child stream, which keeps those errors observable.
pub fn zero_candidate_plan(
    input: Arc<dyn ExecutionPlan>,
    ordering: LexOrdering,
) -> Result<Arc<dyn ExecutionPlan>> {
    let filtered = Arc::new(LanceFilterExec::try_new(lit(false), input)?);
    let single_partition = Arc::new(CoalescePartitionsExec::new(filtered));
    Ok(Arc::new(SortExec::new(ordering, single_partition)))
}

pub(super) fn validate_fts_query_contract(query: &FtsQuery) -> Result<()> {
    fn validate_multiplier(name: &str, value: f32) -> Result<()> {
        if value.is_finite() && value >= 0.0 {
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "{name} must be finite and non-negative, got {value}"
            )))
        }
    }

    match query {
        FtsQuery::Match(query) => validate_multiplier("MatchQuery boost", query.boost),
        FtsQuery::Phrase(_) => Ok(()),
        // The combined-fields builders validate both the column weights and
        // query boost, including on deserialization.
        FtsQuery::CombinedFields(_) => Ok(()),
        FtsQuery::Boost(query) => {
            validate_multiplier("BoostQuery negative_boost", query.negative_boost)?;
            validate_fts_query_contract(&query.positive)?;
            validate_fts_query_contract(&query.negative)
        }
        FtsQuery::MultiMatch(query) => {
            for match_query in &query.match_queries {
                validate_multiplier("MultiMatchQuery boost", match_query.boost)?;
            }
            Ok(())
        }
        FtsQuery::Boolean(query) => {
            if query.should.is_empty() && query.must.is_empty() {
                return Err(Error::invalid_input(
                    "boolean query must have at least one should/must query",
                ));
            }
            for child in query
                .should
                .iter()
                .chain(&query.must)
                .chain(&query.must_not)
            {
                validate_fts_query_contract(child)?;
            }
            Ok(())
        }
    }
}

fn normalize_fts_zero_boosts(query: &mut FtsQuery) {
    fn normalize_zero(value: &mut f32) {
        if *value == 0.0 {
            *value = 0.0;
        }
    }

    match query {
        FtsQuery::Match(query) => normalize_zero(&mut query.boost),
        // CombinedFieldsQuery normalizes its boost at construction.
        FtsQuery::Phrase(_) | FtsQuery::CombinedFields(_) => {}
        FtsQuery::Boost(query) => {
            normalize_zero(&mut query.negative_boost);
            normalize_fts_zero_boosts(&mut query.positive);
            normalize_fts_zero_boosts(&mut query.negative);
        }
        FtsQuery::MultiMatch(query) => {
            for match_query in &mut query.match_queries {
                normalize_zero(&mut match_query.boost);
            }
        }
        FtsQuery::Boolean(query) => {
            for child in query
                .should
                .iter_mut()
                .chain(&mut query.must)
                .chain(&mut query.must_not)
            {
                normalize_fts_zero_boosts(child);
            }
        }
    }
}

fn flatten_leftmost_boolean_clauses(
    clauses: Vec<FtsQuery>,
    can_flatten: impl Fn(&lance_index::scalar::inverted::query::BooleanQuery) -> bool,
    extract: impl Fn(lance_index::scalar::inverted::query::BooleanQuery) -> Vec<FtsQuery>,
) -> Vec<FtsQuery> {
    let mut iter = clauses.into_iter();
    let Some(first) = iter.next() else {
        return Vec::new();
    };
    match first {
        FtsQuery::Boolean(inner) if can_flatten(&inner) => {
            let mut flattened = extract(inner);
            flattened.extend(iter);
            flattened
        }
        other => std::iter::once(other).chain(iter).collect(),
    }
}

fn flatten_all_boolean_clauses(
    clauses: Vec<FtsQuery>,
    can_flatten: impl Fn(&lance_index::scalar::inverted::query::BooleanQuery) -> bool,
    extract: impl Fn(lance_index::scalar::inverted::query::BooleanQuery) -> Vec<FtsQuery>,
) -> Vec<FtsQuery> {
    let mut flattened = Vec::with_capacity(clauses.len());
    for clause in clauses {
        match clause {
            FtsQuery::Boolean(inner) if can_flatten(&inner) => {
                flattened.extend(extract(inner));
            }
            other => flattened.push(other),
        }
    }
    flattened
}

fn can_unwrap_single_clause_boolean_child(child: &FtsQuery) -> bool {
    match child {
        // Keep zero-boost Match queries inside the compound scorer so
        // `ScaleScorer(0.0)` preserves exact row-id tie breaking before top-k
        // cutoff on datasets without stable-row-id tie completion.
        FtsQuery::Match(query) => query.boost.is_finite() && query.boost > 0.0,
        // Top-level cross-column MultiMatch intentionally bypasses
        // `CrossColumnCompoundFtsScorer` (see `supports_compound_scorer`),
        // whereas a Boolean-wrapped cross-column MultiMatch opts into it.
        FtsQuery::MultiMatch(_) => collect_fts_columns_in_order(child).len() <= 1,
        FtsQuery::Phrase(_)
        | FtsQuery::Boost(_)
        | FtsQuery::Boolean(_)
        | FtsQuery::CombinedFields(_) => true,
    }
}

fn normalize_boolean_query(
    boolean: &mut lance_index::scalar::inverted::query::BooleanQuery,
) -> Option<FtsQuery> {
    for child in boolean
        .should
        .iter_mut()
        .chain(&mut boolean.must)
        .chain(&mut boolean.must_not)
    {
        normalize_fts_query(child);
    }

    // Flatten only the leftmost nested same-polarity Boolean in `must`/`should`
    // so IEEE-754 `f32` left-associative summation `((a + b) + c)` stays 0-ULP
    // bit-exact (`a + (b + c)` stays nested).
    boolean.must = flatten_leftmost_boolean_clauses(
        std::mem::take(&mut boolean.must),
        |inner| !inner.must.is_empty() && inner.should.is_empty() && inner.must_not.is_empty(),
        |inner| inner.must,
    );
    boolean.should = flatten_leftmost_boolean_clauses(
        std::mem::take(&mut boolean.should),
        |inner| !inner.should.is_empty() && inner.must.is_empty() && inner.must_not.is_empty(),
        |inner| inner.should,
    );
    // `must_not` never contributes to score, so flattening pure-`should` at any
    // index preserves exact membership (`NOT (A OR B) == NOT A AND NOT B`).
    boolean.must_not = flatten_all_boolean_clauses(
        std::mem::take(&mut boolean.must_not),
        |inner| !inner.should.is_empty() && inner.must.is_empty() && inner.must_not.is_empty(),
        |inner| inner.should,
    );

    if !boolean.must_not.is_empty() {
        return None;
    }
    match (boolean.must.as_slice(), boolean.should.as_slice()) {
        ([only], []) if can_unwrap_single_clause_boolean_child(only) => boolean.must.pop(),
        ([], [only]) if can_unwrap_single_clause_boolean_child(only) => boolean.should.pop(),
        _ => None,
    }
}

/// Structurally normalize redundant `Boolean` wrappers before FTS planning.
///
/// - Recursively flattens leftmost same-polarity nested `Boolean` queries when
///   the inner node has no `must_not` and no clauses of the opposite polarity
///   (preserving 0-ULP left-associative `f32` score summation), and flattens
///   pure-`should` nested `Boolean` inside `must_not`.
/// - Unwraps single-clause `Boolean` queries with no `must_not` so single-leaf
///   shapes on fully-indexed tables plan directly as bare `Match`/`Phrase`
///   (`MatchQueryExec`/`PhraseQueryExec -> Wand::search`).
pub(super) fn normalize_fts_query(query: &mut FtsQuery) {
    match query {
        FtsQuery::Match(_)
        | FtsQuery::Phrase(_)
        | FtsQuery::MultiMatch(_)
        | FtsQuery::CombinedFields(_) => {}
        FtsQuery::Boost(boost) => {
            normalize_fts_query(&mut boost.positive);
            normalize_fts_query(&mut boost.negative);
        }
        FtsQuery::Boolean(boolean) => {
            if let Some(unwrapped) = normalize_boolean_query(boolean) {
                *query = unwrapped;
            }
        }
    }
}

/// A restricted corpus scan must count every document before selecting output rows.
pub(super) enum FlatMatchFilter<'a> {
    BeforeScoring(&'a ExprFilterPlan),
    AtEmission(PreFilterSource),
}

fn page_search_limit(limit: Option<i64>, offset: Option<i64>) -> Result<Option<usize>> {
    let Some(limit) = limit else {
        return Ok(None);
    };
    let search_limit = limit
        .checked_add(offset.unwrap_or(0))
        .and_then(|search_limit| usize::try_from(search_limit).ok())
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS search limit {limit} plus offset {offset:?} is out of range",
            ))
        })?;
    Ok(Some(search_limit))
}

impl Scanner {
    /// Return opaque protobuf-encoded global BM25 statistics for this scanner's
    /// full-text query.
    ///
    /// Statistics are aggregated across every committed physical segment of
    /// the selected logical FTS index. The payload is bound to the current
    /// dataset version, exact segment UUIDs, indexed column, document
    /// granularity, and the prepared Match term groups or Phrase token
    /// positions, including fuzzy expansions. It does not include documents in
    /// unindexed fragments. Scanner filters, fragment or segment selection,
    /// limits, and offsets do not restrict the corpus.
    ///
    /// The query must resolve to exactly one indexed column. The returned bytes
    /// are an opaque transport handle intended for Lance bindings and
    /// distributed query planning. The caller must attach them only to the same
    /// query used to produce them; V1 consumers cannot independently verify the
    /// source query identity.
    ///
    /// ```no_run
    /// # use lance::{Dataset, Result};
    /// # use lance_index::scalar::FullTextSearchQuery;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let mut scanner = dataset.scan();
    /// scanner.full_text_search(
    ///     FullTextSearchQuery::new("hello".to_string()).with_column("text".to_string())?,
    /// )?;
    /// let statistics = scanner.fts_global_statistics().await?;
    /// assert!(!statistics.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn fts_global_statistics(&self) -> Result<Vec<u8>> {
        use futures::{StreamExt, TryStreamExt, stream};

        if self.index_segments.is_some() {
            return Err(Error::not_supported(
                "fts_global_statistics is not supported with with_index_segments",
            ));
        }
        let query = self.full_text_query.as_ref().ok_or_else(|| {
            Error::invalid_input("fts_global_statistics requires a full-text query")
        })?;
        let query = self.resolve_full_text_search_query(query).await?;
        validate_fts_query_contract(&query.query)?;
        validate_fts_global_statistics_query(&query.query)?;

        let document_granularity = self.fts_document_granularity(&query.query)?;
        let columns = query
            .columns()
            .into_iter()
            .map(|column| {
                resolve_fts_field(self.dataset.schema(), &column, document_granularity)
                    .map(|field| field.canonical_path)
            })
            .collect::<Result<HashSet<_>>>()?;
        if columns.len() != 1 {
            return Err(Error::not_supported(format!(
                "fts_global_statistics requires exactly one indexed column, got {}",
                columns.len()
            )));
        }
        let column = columns.into_iter().next().ok_or_else(|| {
            Error::invalid_input("fts_global_statistics query does not reference a column")
        })?;
        let segments = self.fts_segments(&column, document_granularity)
            .await?
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "No Inverted index found for column {column} and document granularity {document_granularity:?}"
                ))
            })?;
        if segments.is_empty() {
            return Err(Error::invalid_input(
                "FTS index requires at least one segment",
            ));
        }
        if self
            .dataset
            .fts_segments_have_legacy_withdrawals(&segments)
            .await?
        {
            return Err(Error::not_supported(format!(
                "fts_global_statistics does not support legacy row-ID-domain FTS index '{}' \
                 with withdrawn fragment coverage; rebuild the index before exporting \
                 distributed BM25 statistics",
                segments[0].name
            )));
        }
        load_segment_details(&self.dataset, &column, &segments).await?;

        let params = query.params();
        let stored = load_all_indices(&self.dataset).await?;
        let schedulers = IndexReadSchedulers::default();
        let open_concurrency =
            fts_global_statistics_open_concurrency(&self.dataset, &segments).await;
        let budget_bytes = fts_stats_open_memory_budget_bytes(&segments);
        let wave0_len = fts_stats_first_wave_len(&segments, open_concurrency, budget_bytes);

        // Wave 0: open the leading byte-budgeted batch preserving segment 0 so
        // its tokenizer builds the shared accumulator. Small/medium tables fit
        // entirely in Wave 0 (single parallel wave, full pre-DF cutoff pruning);
        // large multi-segment tables drop Wave 0 handles before streaming the
        // remaining segments under the same byte budget.
        let wave0_opened = stream::iter((0..wave0_len).map(|idx| {
            let segment = &segments[idx];
            let dataset = &self.dataset;
            let column = column.as_str();
            let stored = stored.as_slice();
            let schedulers = &schedulers;
            async move {
                let index = open_fts_segment_without_coverage_shared(
                    dataset, column, segment, stored, schedulers,
                )
                .await?;
                #[cfg(test)]
                let guard = TrackedFtsHandleGuard::enter();
                #[cfg(test)]
                return Ok::<_, Error>((index, guard));
                #[cfg(not(test))]
                Ok::<_, Error>(index)
            }
        }))
        .buffered(wave0_len)
        .try_collect::<Vec<_>>()
        .await?;

        #[cfg(test)]
        let (wave0, wave0_guards): (Vec<_>, Vec<_>) = wave0_opened.into_iter().unzip();
        #[cfg(not(test))]
        let wave0 = wave0_opened;

        let mut accumulator =
            FtsGlobalStatisticsAccumulator::new(&wave0[0], &query.query, &params)?;
        accumulator.accumulate_wave(&wave0, None, wave0_len).await?;
        drop(wave0);
        #[cfg(test)]
        drop(wave0_guards);

        if wave0_len < segments.len() {
            let plan = accumulator.segment_plan();
            let total_permits = fts_stats_budget_permits(budget_bytes);
            let byte_gate = Arc::new(tokio::sync::Semaphore::new(total_permits as usize));
            let mut remaining = stream::iter((wave0_len..segments.len()).map(|idx| {
                let segment = &segments[idx];
                let plan = Arc::clone(&plan);
                let byte_gate = Arc::clone(&byte_gate);
                let dataset = &self.dataset;
                let column = column.as_str();
                let stored = stored.as_slice();
                let schedulers = &schedulers;
                let needed = fts_stats_budget_permits(estimated_fts_stats_segment_bytes(segment))
                    .min(total_permits);
                async move {
                    let permit = byte_gate
                        .acquire_many_owned(needed)
                        .await
                        .map_err(|_| Error::internal("FTS statistics open byte gate closed"))?;
                    let index = open_fts_segment_without_coverage_shared(
                        dataset, column, segment, stored, schedulers,
                    )
                    .await?;
                    #[cfg(test)]
                    let guard = TrackedFtsHandleGuard::enter();
                    let delta = plan.collect_segment_delta(index.as_ref(), None).await;
                    drop(index);
                    #[cfg(test)]
                    drop(guard);
                    drop(permit);
                    delta
                }
            }))
            .buffer_unordered(open_concurrency);

            while let Some(delta) = remaining.try_next().await? {
                accumulator.merge_delta(delta)?;
            }
        }

        let prepared = accumulator.finish()?;
        let scorer = prepared.scorer();

        let num_docs = u64::try_from(scorer.num_docs).map_err(|_| {
            Error::internal(format!(
                "FTS document count {} exceeds u64::MAX",
                scorer.num_docs
            ))
        })?;
        let total_tokens = scorer.total_tokens;
        let mut term_statistics = scorer
            .token_docs
            .iter()
            .map(|(term, document_frequency)| (term.clone(), *document_frequency))
            .collect::<Vec<_>>();
        term_statistics.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        let mut term_indices = HashMap::with_capacity(term_statistics.len());
        let mut terms = Vec::with_capacity(term_statistics.len());
        let mut corpus_terms = Vec::with_capacity(term_statistics.len());
        for (term_index, (term, document_frequency)) in term_statistics.iter().enumerate() {
            let term_index = u32::try_from(term_index).map_err(|_| {
                Error::internal(format!(
                    "FTS global term count {} exceeds u32::MAX",
                    term_statistics.len()
                ))
            })?;
            term_indices.insert(term.as_str(), term_index);
            terms.push(term.clone());
            corpus_terms.push(crate::pb::FtsCorpusTermStatisticsProto {
                term_index: Some(term_index),
                document_frequency: Some(u64::try_from(*document_frequency).map_err(|_| {
                    Error::internal(format!(
                        "FTS document frequency for term '{term}' exceeds u64::MAX"
                    ))
                })?),
            });
        }
        let query_leaves = prepared
            .query_leaves()
            .iter()
            .enumerate()
            .map(|(leaf_ordinal, prepared_leaf)| {
                let is_phrase_query = matches!(prepared_leaf, PreparedFtsQueryLeaf::Phrase(_));
                let (kind, prepared_leaf) = match prepared_leaf {
                    PreparedFtsQueryLeaf::Match(query) => (crate::pb::FtsQueryLeafKind::Match, query),
                    PreparedFtsQueryLeaf::Phrase(query) => (crate::pb::FtsQueryLeafKind::Phrase, query),
                };
                let leaf_ordinal = u32::try_from(leaf_ordinal).map_err(|_| {
                    Error::internal(format!(
                        "FTS prepared query leaf count {} exceeds u32::MAX",
                        prepared.query_leaves().len()
                    ))
                })?;
                let prepared_tokens = prepared_leaf.tokens();
                let mut tokens = Vec::with_capacity(prepared_tokens.len());
                for token_index in 0..prepared_tokens.len() {
                    let term = prepared_tokens.get_token(token_index);
                    let term_index = term_indices.get(term).copied().ok_or_else(|| {
                        Error::internal(format!(
                            "FTS prepared leaf {leaf_ordinal} references missing global term '{term}'"
                        ))
                    })?;
                    let query_position = if is_phrase_query {
                        prepared_tokens.position(token_index)
                    } else {
                        prepared_tokens.term_group(token_index)
                    };
                    tokens.push((query_position, term_index));
                }
                tokens.sort_unstable();
                tokens.dedup();
                let tokens = tokens
                    .into_iter()
                    .map(
                        |(query_position, term_index)| crate::pb::FtsPreparedTokenProto {
                            term_index: Some(term_index),
                            query_position: Some(query_position),
                        },
                    )
                    .collect();
                Ok(crate::pb::FtsPreparedQueryLeafProto {
                    leaf_ordinal: Some(leaf_ordinal),
                    kind: kind as i32,
                    corpus_indices: vec![0],
                    tokens,
                    has_all_query_positions: Some(prepared_leaf.has_all_query_positions()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let index_name = segments
            .first()
            .ok_or_else(|| Error::internal("FTS index has no committed segments"))?
            .name
            .clone();
        if let Some(segment) = segments.iter().find(|segment| segment.name != index_name) {
            return Err(Error::internal(format!(
                "FTS segment {} belongs to logical index '{}', expected '{}'",
                segment.uuid, segment.name, index_name
            )));
        }
        let document_granularity = match document_granularity {
            DocumentGranularity::Row => crate::pb::FtsDocumentGranularity::Row,
            DocumentGranularity::ListElement => crate::pb::FtsDocumentGranularity::ListElement,
        };
        let mut segment_uuids = segments
            .iter()
            .map(|segment| segment.uuid.as_bytes().to_vec())
            .collect::<Vec<_>>();
        segment_uuids.sort_unstable();
        if let Some(duplicate) = segment_uuids.windows(2).find(|uuids| uuids[0] == uuids[1]) {
            return Err(Error::internal(format!(
                "FTS logical index '{index_name}' contains duplicate segment UUID {}",
                Uuid::from_slice(&duplicate[0]).map_err(|error| Error::internal(format!(
                    "FTS segment UUID must contain 16 bytes: {error}"
                )))?
            )));
        }
        Ok(crate::pb::FtsGlobalStatisticsProto {
            schema_version: crate::pb::FtsGlobalStatisticsSchemaVersion::V1 as i32,
            dataset_version: self.dataset.version_id(),
            terms,
            corpora: vec![crate::pb::FtsCorpusStatisticsProto {
                index_name,
                column,
                document_granularity: document_granularity as i32,
                count_unit: crate::pb::FtsCorpusCountUnit::Document as i32,
                segment_uuids,
                num_docs: Some(num_docs),
                total_tokens: Some(total_tokens),
                terms: corpus_terms,
            }],
            query_leaves,
        }
        .encode_to_vec())
    }

    pub(super) async fn fts_search_source(
        &self,
        filter_plan: &mut FilterPlan,
        query: &FullTextSearchQuery,
        overlay_domain: MaskDomain,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!("source is an fts search");
        if self.include_deleted_rows {
            return Err(Error::invalid_input_source(
                "Cannot include deleted rows in an FTS search".into(),
            ));
        }

        // The source is an FTS search
        if self.prefilter {
            let source: Arc<dyn ExecutionPlan> = match &filter_plan.vector_filter() {
                Some(vector_query) => {
                    // Perform vector search first then rerank according to BM25 scores
                    let vector_plan = self
                        .vector_search(
                            &VectorFilter::scalar(&filter_plan.expr_filter_plan, overlay_domain),
                            vector_query,
                        )
                        .await?;
                    self.fts_rerank(vector_plan, query, overlay_domain).await?
                }
                None => {
                    self.fts(
                        &filter_plan.expr_filter_plan,
                        query,
                        self.fts_page_params(query)?,
                        overlay_domain,
                    )
                    .await?
                }
            };
            // If we are prefiltering then the fts node will take care of the filter
            filter_plan.disable_refine();
            Ok(source)
        } else {
            // If we are postfiltering then we can't use scalar indices for the filter
            // and will need to run the postfilter in memory
            let params = if filter_plan.vector_filter().is_some() {
                query.params()
            } else {
                self.fts_page_params(query)?
            };
            filter_plan.make_refine_only();
            self.fts(&ExprFilterPlan::default(), query, params, overlay_domain)
                .await
        }
    }

    /// Convert element-document hits into the row-selection semantics required
    /// when FTS is used as a filter for another query.
    pub(super) fn deduplicate_fts_filter_rows(
        &self,
        input: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = input.schema();
        let group_expr = vec![(
            expressions::col(ROW_ADDR, schema.as_ref())?,
            ROW_ADDR.to_string(),
        )];
        let input = Arc::new(RepartitionExec::try_new(
            input,
            Partitioning::RoundRobinBatch(1),
        )?);
        Ok(Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(group_expr),
            Vec::new(),
            Vec::new(),
            input,
            schema,
        )?))
    }

    async fn fragments_covered_by_fts_leaf(
        &self,
        column: &str,
        document_granularity: DocumentGranularity,
        accum: &mut RoaringBitmap,
    ) -> Result<bool> {
        let Some(fragment_bitmap) = self
            .fts_fragment_bitmap(column, document_granularity)
            .await?
        else {
            return Ok(false);
        };
        *accum |= fragment_bitmap;

        Ok(true)
    }

    // Boxed by hand: the lifetime bounds `#[async_recursion]` adds stop rustc from caching
    // the `Send` proof, which made this slow to compile. See `lance_derive::async_trait`.
    fn fragments_covered_by_fts_query_helper<'a>(
        &'a self,
        query: &'a FtsQuery,
        accum: &'a mut RoaringBitmap,
    ) -> BoxFuture<'a, Result<bool>> {
        Box::pin(self.fragments_covered_by_fts_query_helper_impl(query, accum))
    }

    async fn fragments_covered_by_fts_query_helper_impl(
        &self,
        query: &FtsQuery,
        accum: &mut RoaringBitmap,
    ) -> Result<bool> {
        match query {
            FtsQuery::Match(match_query) => {
                let document_granularity = match_query.document_granularity.ok_or_else(|| {
                    Error::internal("FTS Match query granularity was not resolved".to_string())
                })?;
                self.fragments_covered_by_fts_leaf(
                    match_query.column.as_ref().ok_or(Error::invalid_input(
                        "the column must be specified in the query".to_string(),
                    ))?,
                    document_granularity,
                    accum,
                )
                .await
            }
            FtsQuery::Boost(boost) => Ok(self
                .fragments_covered_by_fts_query_helper(&boost.negative, accum)
                .await?
                & self
                    .fragments_covered_by_fts_query_helper(&boost.positive, accum)
                    .await?),
            FtsQuery::MultiMatch(multi_match) => {
                for mq in &multi_match.match_queries {
                    let document_granularity = mq.document_granularity.ok_or_else(|| {
                        Error::internal(
                            "FTS MultiMatch query granularity was not resolved".to_string(),
                        )
                    })?;
                    if !self
                        .fragments_covered_by_fts_leaf(
                            mq.column.as_ref().ok_or(Error::invalid_input(
                                "the column must be specified in the query".to_string(),
                            ))?,
                            document_granularity,
                            accum,
                        )
                        .await?
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            FtsQuery::Phrase(phrase_query) => {
                let document_granularity = phrase_query.document_granularity.ok_or_else(|| {
                    Error::internal("FTS Phrase query granularity was not resolved".to_string())
                })?;
                self.fragments_covered_by_fts_leaf(
                    phrase_query.column.as_ref().ok_or(Error::invalid_input(
                        "the column must be specified in the query".to_string(),
                    ))?,
                    document_granularity,
                    accum,
                )
                .await
            }
            FtsQuery::CombinedFields(combined) => {
                // A doc's fragment must be covered by every target column's index
                // for the prefilter to be exact, mirroring MultiMatch.
                for column in combined.column_names() {
                    if !self
                        .fragments_covered_by_fts_leaf(column, DocumentGranularity::Row, accum)
                        .await?
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            FtsQuery::Boolean(bool_query) => {
                for query in bool_query
                    .must
                    .iter()
                    .chain(&bool_query.should)
                    .chain(&bool_query.must_not)
                {
                    if !self
                        .fragments_covered_by_fts_query_helper(query, accum)
                        .await?
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    pub(super) async fn fragments_covered_by_fts_query(
        &self,
        query: &FtsQuery,
    ) -> Result<RoaringBitmap> {
        let all_fragments = self.get_fragments_as_bitmap();

        let mut referenced_fragments = RoaringBitmap::new();
        if !self
            .fragments_covered_by_fts_query_helper(query, &mut referenced_fragments)
            .await?
        {
            // One or more indices is missing the fragment bitmap, require all fragments in prefilter
            Ok(all_fragments)
        } else {
            // Fragments required for prefilter is intersection of index fragments and query fragments
            Ok(all_fragments & referenced_fragments)
        }
    }

    pub(in crate::dataset) fn fts_document_granularity(
        &self,
        query: &FtsQuery,
    ) -> Result<DocumentGranularity> {
        #[derive(Default)]
        struct TargetState {
            granularity: Option<DocumentGranularity>,
            list_element_field_id: Option<i32>,
        }

        fn add_leaf(
            schema: &lance_core::datatypes::Schema,
            column: Option<&str>,
            document_granularity: Option<DocumentGranularity>,
            state: &mut TargetState,
        ) -> Result<()> {
            let document_granularity = document_granularity.ok_or_else(|| {
                Error::internal("FTS query document granularity was not resolved".to_string())
            })?;
            if let Some(existing) = state.granularity
                && existing != document_granularity
            {
                return Err(Error::invalid_input(
                    "FTS queries cannot mix Row and ListElement document granularities".to_string(),
                ));
            }
            state.granularity = Some(document_granularity);

            let Some(column) = column else {
                if document_granularity.is_list_element() {
                    return Err(Error::invalid_input(
                        "ListElement FTS queries must explicitly specify a field path".to_string(),
                    ));
                }
                return Ok(());
            };
            let resolved = resolve_fts_field(schema, column, document_granularity)?;
            if document_granularity.is_list_element() {
                if let Some(existing) = state.list_element_field_id
                    && existing != resolved.final_field_id
                {
                    return Err(Error::invalid_input(
                        "all leaves in a ListElement FTS query must use the same final field"
                            .to_string(),
                    ));
                }
                state.list_element_field_id = Some(resolved.final_field_id);
            }
            Ok(())
        }

        fn visit(
            schema: &lance_core::datatypes::Schema,
            query: &FtsQuery,
            state: &mut TargetState,
        ) -> Result<()> {
            match query {
                FtsQuery::Match(query) => add_leaf(
                    schema,
                    query.column.as_deref(),
                    query.document_granularity,
                    state,
                ),
                FtsQuery::Phrase(query) => add_leaf(
                    schema,
                    query.column.as_deref(),
                    query.document_granularity,
                    state,
                ),
                FtsQuery::Boost(query) => {
                    visit(schema, &query.positive, state)?;
                    visit(schema, &query.negative, state)
                }
                FtsQuery::Boolean(query) => {
                    for child in query
                        .must
                        .iter()
                        .chain(&query.should)
                        .chain(&query.must_not)
                    {
                        visit(schema, child, state)?;
                    }
                    Ok(())
                }
                FtsQuery::MultiMatch(query) => {
                    for child in &query.match_queries {
                        if child
                            .document_granularity
                            .is_some_and(|value| value.is_list_element())
                        {
                            return Err(Error::not_supported(
                                "MultiMatch does not support ListElement document granularity"
                                    .to_string(),
                            ));
                        }
                        add_leaf(
                            schema,
                            child.column.as_deref(),
                            child.document_granularity,
                            state,
                        )?;
                    }
                    Ok(())
                }
                FtsQuery::CombinedFields(query) => {
                    // BM25F sums each target column's contribution for one row,
                    // so combined_fields is row-granular by construction. A
                    // target column that only has a list-element index was
                    // already rejected by
                    // `resolve_fts_query_document_granularity`.
                    for column in query.column_names() {
                        add_leaf(schema, Some(column), Some(DocumentGranularity::Row), state)?;
                    }
                    Ok(())
                }
            }
        }

        let mut state = TargetState::default();
        visit(self.dataset.schema(), query, &mut state)?;
        state.granularity.ok_or_else(|| {
            Error::invalid_input("FTS query must contain at least one leaf query".to_string())
        })
    }

    #[async_recursion]
    async fn resolve_fts_query_document_granularity(&self, query: FtsQuery) -> Result<FtsQuery> {
        match query {
            FtsQuery::Match(mut query) => {
                let column = query.column.as_deref().ok_or_else(|| {
                    Error::invalid_input("the column must be specified in the query".to_string())
                })?;
                query.document_granularity = Some(
                    resolve_query_document_granularity(
                        self.dataset.as_ref(),
                        column,
                        query.document_granularity,
                    )
                    .await?,
                );
                Ok(FtsQuery::Match(query))
            }
            FtsQuery::Phrase(mut query) => {
                let column = query.column.as_deref().ok_or_else(|| {
                    Error::invalid_input("the column must be specified in the query".to_string())
                })?;
                query.document_granularity = Some(
                    resolve_query_document_granularity(
                        self.dataset.as_ref(),
                        column,
                        query.document_granularity,
                    )
                    .await?,
                );
                Ok(FtsQuery::Phrase(query))
            }
            FtsQuery::Boost(mut query) => {
                query.positive = Box::new(
                    self.resolve_fts_query_document_granularity(*query.positive)
                        .await?,
                );
                query.negative = Box::new(
                    self.resolve_fts_query_document_granularity(*query.negative)
                        .await?,
                );
                Ok(FtsQuery::Boost(query))
            }
            FtsQuery::Boolean(mut query) => {
                let mut must = Vec::with_capacity(query.must.len());
                for child in query.must {
                    must.push(self.resolve_fts_query_document_granularity(child).await?);
                }
                let mut should = Vec::with_capacity(query.should.len());
                for child in query.should {
                    should.push(self.resolve_fts_query_document_granularity(child).await?);
                }
                let mut must_not = Vec::with_capacity(query.must_not.len());
                for child in query.must_not {
                    must_not.push(self.resolve_fts_query_document_granularity(child).await?);
                }
                query.must = must;
                query.should = should;
                query.must_not = must_not;
                Ok(FtsQuery::Boolean(query))
            }
            FtsQuery::MultiMatch(mut query) => {
                for child in &mut query.match_queries {
                    let column = child.column.as_deref().ok_or_else(|| {
                        Error::invalid_input(
                            "the column must be specified in the query".to_string(),
                        )
                    })?;
                    child.document_granularity = Some(
                        resolve_query_document_granularity(
                            self.dataset.as_ref(),
                            column,
                            child.document_granularity,
                        )
                        .await?,
                    );
                }
                Ok(FtsQuery::MultiMatch(query))
            }
            FtsQuery::CombinedFields(query) => {
                // There is nothing to resolve: a combined_fields query carries no
                // granularity because BM25F only makes sense over row documents.
                // Reject a target column that cannot supply them.
                for column in query.column_names() {
                    validate_combined_fields_target_column(self.dataset.as_ref(), column).await?;
                }
                Ok(FtsQuery::CombinedFields(query))
            }
        }
    }

    fn set_missing_query_granularity(
        query: &mut FtsQuery,
        document_granularity: DocumentGranularity,
    ) {
        match query {
            FtsQuery::Match(query) => {
                query
                    .document_granularity
                    .get_or_insert(document_granularity);
            }
            FtsQuery::Phrase(query) => {
                query
                    .document_granularity
                    .get_or_insert(document_granularity);
            }
            FtsQuery::Boost(query) => {
                Self::set_missing_query_granularity(&mut query.positive, document_granularity);
                Self::set_missing_query_granularity(&mut query.negative, document_granularity);
            }
            FtsQuery::Boolean(query) => {
                for child in query
                    .must
                    .iter_mut()
                    .chain(&mut query.should)
                    .chain(&mut query.must_not)
                {
                    Self::set_missing_query_granularity(child, document_granularity);
                }
            }
            FtsQuery::MultiMatch(query) => {
                for child in &mut query.match_queries {
                    child
                        .document_granularity
                        .get_or_insert(document_granularity);
                }
            }
            // Row-granular by construction, and it carries no field to fill in.
            FtsQuery::CombinedFields(_) => {}
        }
    }

    fn query_requests_list_element(query: &FtsQuery) -> bool {
        match query {
            FtsQuery::Match(query) => query
                .document_granularity
                .is_some_and(DocumentGranularity::is_list_element),
            FtsQuery::Phrase(query) => query
                .document_granularity
                .is_some_and(DocumentGranularity::is_list_element),
            FtsQuery::Boost(query) => {
                Self::query_requests_list_element(&query.positive)
                    || Self::query_requests_list_element(&query.negative)
            }
            FtsQuery::Boolean(query) => query
                .must
                .iter()
                .chain(&query.should)
                .chain(&query.must_not)
                .any(Self::query_requests_list_element),
            FtsQuery::MultiMatch(query) => query.match_queries.iter().any(|query| {
                query
                    .document_granularity
                    .is_some_and(DocumentGranularity::is_list_element)
            }),
            FtsQuery::CombinedFields(_) => false,
        }
    }

    pub(in crate::dataset) async fn resolve_full_text_search_query(
        &self,
        query: &FullTextSearchQuery,
    ) -> Result<FullTextSearchQuery> {
        let mut resolved = query.clone();
        normalize_fts_zero_boosts(&mut resolved.query);
        if let Some(index) = self.selected_fts_index().await? {
            self.bind_named_fts_query(&mut resolved.query, index)?;
        } else if resolved.query.is_missing_column() {
            if Self::query_requests_list_element(&resolved.query) {
                return Err(Error::invalid_input(
                    "ListElement FTS queries must explicitly specify a field path".to_string(),
                ));
            }
            let indexed_columns = fts_indexed_columns(self.dataset.clone()).await?;
            resolved.query = fill_fts_query_column(&resolved.query, &indexed_columns, false)?;
            Self::set_missing_query_granularity(&mut resolved.query, DocumentGranularity::Row);
        }
        resolved
            .query
            .validate_json_path_targets(self.dataset.schema())?;
        if self.fts_index_name().is_none() && self.fts_index_segments().is_none() {
            resolved.query = self
                .resolve_fts_query_document_granularity(resolved.query)
                .await?;
        }
        self.fts_document_granularity(&resolved.query)?;
        Ok(resolved)
    }

    /// The search parameters of an FTS query whose relevance order selects the
    /// scan's page, so it only needs the first `limit + offset` results.
    ///
    /// An FTS query combined with a vector search (as its filter, re-ranking its
    /// candidates, or re-ranked by it) must use [`FullTextSearchQuery::params`]
    /// instead: the vector search bounds the candidates the page is taken from.
    fn fts_page_params(&self, query: &FullTextSearchQuery) -> Result<FtsSearchParams> {
        let params = query.params();
        // A column sort must select the page before relevance can truncate its candidates.
        if params.limit.is_some() || self.ordering.is_some() {
            return Ok(params);
        }
        let search_limit = page_search_limit(self.limit, self.offset)?;
        Ok(params.with_limit(search_limit))
    }

    async fn can_unwrap_root_boolean_to_single_leaf(&self, leaf: &FtsQuery) -> Result<bool> {
        if self.fast_search {
            return Ok(true);
        }
        let column = match leaf {
            FtsQuery::Match(query) => query.column.as_deref(),
            FtsQuery::Phrase(query) => query.column.as_deref(),
            _ => return Ok(true),
        };
        let Some(column) = column else {
            return Ok(false);
        };
        let document_granularity = self.fts_document_granularity(leaf)?;
        let Some(index) = self
            .fts_index_metadata(column, document_granularity)
            .await?
        else {
            return Ok(false);
        };
        let all_unindexed = self.dataset.unindexed_fragments(&index.name).await?;
        let is_fuzzy = matches!(
            leaf,
            FtsQuery::Match(query) if query.expands_vocabulary()
        );
        let relevant_unindexed = if is_fuzzy {
            all_unindexed
        } else {
            self.retain_target_fragments(all_unindexed)
        };
        Ok(relevant_unindexed.is_empty())
    }

    // Create an execution plan to do full text search
    pub(super) async fn fts(
        &self,
        filter_plan: &ExprFilterPlan,
        query: &FullTextSearchQuery,
        params: FtsSearchParams,
        overlay_domain: MaskDomain,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let raw_query = &query.query;
        validate_fts_query_contract(raw_query)?;
        let context = FtsPlanContext {
            filter_plan,
            overlay_domain,
            external_mask: self.external_row_mask.as_ref(),
        };

        // TODO: Could maybe walk the query here to find all the indices that will be
        // involved in the query to calculate a more accuarate required_fragments than
        // get_fragments_as_bitmap but this is safe for now.
        let prefilter_source = self
            .prefilter_source(
                filter_plan,
                self.fragments_covered_by_fts_query(raw_query).await?,
                MaskDomain::RowAddress,
            )
            .await?;
        if let Some(minimum) = self.minimum_should_match {
            let FtsQuery::Boolean(boolean) = raw_query else {
                return Err(Error::invalid_input(
                    "minimum_should_match requires a root Boolean full-text query",
                ));
            };
            let granularity = self.fts_document_granularity(raw_query)?;
            if granularity.is_list_element() {
                return Err(Error::not_supported(
                    "minimum_should_match supports row-level FTS only",
                ));
            }
            let default_minimum = usize::from(boolean.must.is_empty());
            if minimum > default_minimum {
                // Keep each immediate SHOULD clause intact. Flattening a nested OR
                // would change the number of votes, and a bounded child search
                // could omit documents that qualify after combining clauses.
                return self
                    .plan_boolean_query(
                        boolean,
                        &params,
                        context,
                        &prefilter_source,
                        granularity,
                        Some(minimum),
                    )
                    .await;
            }
        }
        // Choose corpus-aware scoring only for a resolved root Match or Phrase. Recursive
        // leaves retain their existing scoring and approximation contracts.
        if let Some(plan) = self
            .plan_corpus_query(raw_query, &params, filter_plan, &prefilter_source)
            .await?
        {
            return Ok(plan);
        }
        // Phrases below the root pass `false`; see `phrase_needs_positions`.
        if let FtsQuery::Phrase(query) = raw_query {
            return self
                .plan_phrase_query(query, &params, context, &prefilter_source, true)
                .await;
        }
        // Normalize Boolean wrappers after `plan_corpus_query` so a root
        // Boolean never switches into corpus-aware `SharedFtsScorer`. On
        // partial index coverage (non-`fast_search`), keep a root single-clause
        // Boolean wrapped so `HybridCompoundQueryExec` / `BooleanQueryExec`
        // preserve exact pre-existing BM25 statistics and cursor continuity.
        let mut normalized_query = raw_query.clone();
        normalize_fts_query(&mut normalized_query);
        let query = if matches!(raw_query, FtsQuery::Boolean(_))
            && matches!(normalized_query, FtsQuery::Match(_) | FtsQuery::Phrase(_))
            && !self
                .can_unwrap_root_boolean_to_single_leaf(&normalized_query)
                .await?
        {
            raw_query
        } else {
            &normalized_query
        };
        // Data overlay masking blocks stale rows from indexed leaves and re-evaluates only those
        // rows from their current values on the flat-text path.
        let fts_exec = self
            .plan_fts(query, &params, context, &prefilter_source)
            .await?;
        Ok(fts_exec)
    }

    async fn plan_compound_scorer(
        &self,
        query: &FtsQuery,
        params: &FtsSearchParams,
        filter_plan: &ExprFilterPlan,
        prefilter_source: &PreFilterSource,
        document_granularity: DocumentGranularity,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let columns = collect_fts_columns_in_order(query);
        if columns.is_empty() {
            return Ok(None);
        }
        let cross_column = columns.len() > 1;
        if cross_column && params.limit.is_none() {
            // Candidate-driven cross-column execution requires a bounded top-k
            // collector. The existing DataFusion plan remains the exact path
            // for callers that request the full result set.
            return Ok(None);
        }

        let target_fragments: &[Fragment] = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        if target_fragments.is_empty() {
            return Ok(None);
        }
        let mut phrase_columns = HashSet::new();
        collect_phrase_columns(query, &mut phrase_columns);
        // Query-local residual scoring intentionally reuses committed-index
        // BM25 statistics. Matching remains exact for the supported leaf
        // shapes, but ranking is approximate until the appended rows are
        // incorporated into a persistent index.
        let allow_indexed_stats_residual = !cross_column
            && !self.fast_search
            && self.fragments.is_none()
            && filter_plan.is_empty()
            && self.external_row_mask.is_none()
            && params.limit.is_some()
            && document_granularity == DocumentGranularity::Row
            && target_fragments
                .iter()
                .all(|fragment| fragment.deletion_file.is_none())
            && supports_indexed_stats_residual_compound(query);

        let expands_vocabulary = has_vocabulary_expansion(query);

        let segment_groups = futures::future::try_join_all(columns.into_iter().map(|column| {
            let phrase_columns = &phrase_columns;
            async move {
                let index = self.fts_index_metadata(&column, document_granularity)
                    .await?;
                let Some(index) = index else {
                    return Ok(None);
                };

                // A standalone expanding leaf builds its vocabulary from every
                // fragment, so unindexed fragments and overlays outside the
                // scan targets can change its terms. The compound scorer only
                // sees indexed terms, so either one sends such a tree to the
                // fallback. Under explicit segment selection, keep the scope
                // confined to the selected segments / target fragments.
                let default_overlay_scope = if expands_vocabulary
                    && self.fts_index_segments().is_none()
                {
                    self.dataset.fragments()
                } else {
                    target_fragments
                };
                let overlay_scope = self
                    .fts_overlay_scope(&column, document_granularity, default_overlay_scope)
                    .await?;
                let (unindexed_fragments, overlay_plan) = futures::future::try_join(
                    self.fts_unindexed_fragments(&index.name, &column, document_granularity),
                    self.fts_overlay_plan(&column, document_granularity, overlay_scope.as_ref()),
                )
                .await?;
                let unindexed_fragments = if expands_vocabulary && !self.fast_search {
                    unindexed_fragments
                } else {
                    self.retain_target_fragments(unindexed_fragments)
                };
                let has_bounded_residual = allow_indexed_stats_residual
                    && has_bounded_query_local_residual_rows(&unindexed_fragments);
                if !unindexed_fragments.is_empty()
                    && (!self.fast_search || unindexed_fragments.len() == target_fragments.len())
                    && !(has_bounded_residual
                        && unindexed_fragments.len() < target_fragments.len())
                {
                    // Flat and posting-backed leaves do not share a document
                    // domain, so preserve the exact fallback for partial index
                    // coverage. Fast search deliberately excludes unindexed
                    // fragments, so its indexed-only domain remains valid for
                    // the compound scorer when at least one target fragment is
                    // indexed.
                    return Ok(None);
                }
                let segments = match overlay_plan {
                    FtsOverlayPlan::Unchanged(Some(segments)) => segments,
                    FtsOverlayPlan::Unchanged(None) => {
                        self.fts_segments(&column, document_granularity)
                            .await?
                            .ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "No Inverted index found for column {column}"
                                ))
                            })?
                    }
                    FtsOverlayPlan::RowLevel { .. } | FtsOverlayPlan::FullScan => return Ok(None),
                };
                if has_bounded_residual && !unindexed_fragments.is_empty() {
                    if !has_complete_hybrid_fts_coverage(
                        &segments,
                        &unindexed_fragments,
                        target_fragments,
                    ) {
                        return Ok(None);
                    }
                    if segments.is_empty() {
                        return Err(Error::internal(
                            "hybrid compound FTS requires one indexed segment",
                        ));
                    }
                    // Preserve the established semantic mismatch error before
                    // constructing query-local postings with the same tokenizer.
                    load_segment_details(&self.dataset, &column, &segments).await?;
                }

                if cross_column {
                    let details = futures::future::try_join_all(
                        segments.iter().map(|segment| {
                            load_physical_fts_details(&self.dataset, &column, segment)
                        }),
                    )
                    .await?;
                    if phrase_columns.contains(&column)
                        && details.iter().any(|details| !details.with_position)
                    {
                        return Err(Error::invalid_input(
                            "position is not found but required for phrase queries, try recreating the index with positions (with_position=True)"
                                .to_string(),
                        ));
                    }
                    let all_modern = details.iter().all(|details| {
                        matches!(
                            details.posting_format_version,
                            Some(INVERTED_INDEX_VERSION_V2 | INVERTED_INDEX_VERSION_V3)
                        )
                    });
                    if !all_modern {
                        return Ok(None);
                    }
                } else if phrase_columns.contains(&column) {
                    let details = load_segment_details(&self.dataset, &column, &segments).await?;
                    if !details.with_position {
                        return Err(Error::invalid_input(
                            "position is not found but required for phrase queries, try recreating the index with positions (with_position=True)"
                                .to_string(),
                        ));
                    }
                }

                Ok(Some((column, segments, unindexed_fragments)))
            }
        }))
        .await?;
        let Some(segment_groups) = segment_groups.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };

        if !cross_column {
            let (column, segments, unindexed_fragments) =
                segment_groups.into_iter().next().ok_or_else(|| {
                    Error::internal("compound scorer requires one column".to_string())
                })?;
            if allow_indexed_stats_residual && !unindexed_fragments.is_empty() {
                let resolved =
                    resolve_fts_field(self.dataset.schema(), &column, document_granularity)?;
                let scan_column = if resolved.has_lists() {
                    resolved.root_column.clone()
                } else {
                    resolved.canonical_path.clone()
                };
                // The residual rows are ranked against the indexed arm's
                // hits on the identifier its postings store, so they are read
                // by address too (see `fts_score_sort_exprs`).
                let scan_projection = self
                    .dataset
                    .empty_projection()
                    .with_row_addr()
                    .union_columns(&[scan_column], OnMissing::Error)?;
                let PlannedFilteredScan { plan, .. } = self
                    .filtered_read(
                        &ExprFilterPlan::default(),
                        scan_projection,
                        /* make_deletions_null */ false,
                        Some(Arc::new(unindexed_fragments)),
                        None,
                        /* is_prefilter */ true,
                        None,
                    )
                    .await?;
                let mut exec = HybridCompoundQueryExec::new(
                    self.dataset.clone(),
                    query.clone(),
                    params.clone(),
                    column,
                    segments,
                    plan,
                );
                if let Some(index_name) = self.fts_index_name() {
                    exec = exec.with_index_name(index_name)?;
                }
                return Ok(Some(Arc::new(exec)));
            }
            let mut exec = CompoundQueryExec::new_with_segments(
                self.dataset.clone(),
                query.clone(),
                params.clone(),
                prefilter_source.clone(),
                segments,
            )
            .with_external_mask(self.external_row_mask.clone());
            if let Some(index_name) = self.fts_index_name() {
                exec = exec.with_index_name(index_name)?;
            }
            return Ok(Some(Arc::new(exec)));
        }

        let mut coverage_groups = segment_groups.iter();
        let Some((_, _, first_unindexed_fragments)) = coverage_groups.next() else {
            return Ok(None);
        };
        let first_unindexed_fragment_ids = first_unindexed_fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect::<RoaringBitmap>();
        if coverage_groups.any(|(_, _, unindexed_fragments)| {
            unindexed_fragments
                .iter()
                .map(|fragment| fragment.id as u32)
                .collect::<RoaringBitmap>()
                != first_unindexed_fragment_ids
        }) {
            // The cross-column scorer builds one shared prefilter. If column
            // coverage differs, that prefilter's union can re-admit stale
            // postings from a fragment invalidated only for another column.
            // Keep the field-local fallback, which preserves each column's
            // own index domain.
            return Ok(None);
        }
        let segment_groups = segment_groups
            .into_iter()
            .map(|(column, segments, _)| (column, segments))
            .collect();
        let exec = CrossColumnCompoundQueryExec::new_with_segments(
            self.dataset.clone(),
            query.clone(),
            params.clone(),
            prefilter_source.clone(),
            segment_groups,
        )?
        .with_external_mask(self.external_row_mask.clone());
        Ok(Some(Arc::new(exec)))
    }

    async fn plan_fts(
        &self,
        query: &FtsQuery,
        params: &FtsSearchParams,
        context: FtsPlanContext<'_>,
        prefilter_source: &PreFilterSource,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let document_granularity = self.fts_document_granularity(query)?;
        if !document_granularity.is_list_element()
            && supports_compound_scorer(query)
            && let Some(plan) = self
                .plan_compound_scorer(
                    query,
                    params,
                    context.filter_plan,
                    prefilter_source,
                    document_granularity,
                )
                .await?
        {
            return Ok(plan);
        }

        // Unsupported, unbounded, partial-index, and overlay-backed cross-column
        // shapes retain the exact DataFusion fallback.
        let plan: Arc<dyn ExecutionPlan> = match query {
            FtsQuery::Match(query) => {
                self.plan_match_query(query, params, context, prefilter_source)
                    .await?
            }
            FtsQuery::Phrase(query) => {
                self.plan_phrase_query(query, params, context, prefilter_source, false)
                    .await?
            }

            FtsQuery::Boost(query) => {
                // for boost query, we need to erase the limit so that we can find
                // the documents that are not in the top-k results of the positive query,
                // but in the final top-k results.
                let unlimited_params = params.clone().with_limit(None);
                // Both children must read one shared prefilter materialization;
                // see `PreFilterSource::shared_for_consumers`.
                let prefilter_sources = prefilter_source.shared_for_consumers(2);
                let positive_exec = Box::pin(self.plan_fts(
                    &query.positive,
                    &unlimited_params,
                    context,
                    &prefilter_sources[0],
                ));
                let negative_exec = Box::pin(self.plan_fts(
                    &query.negative,
                    &unlimited_params,
                    context,
                    &prefilter_sources[1],
                ));
                let (positive_exec, negative_exec) =
                    futures::future::try_join(positive_exec, negative_exec).await?;
                Arc::new(BoostQueryExec::new(
                    query.clone(),
                    params.clone(),
                    positive_exec,
                    negative_exec,
                ))
            }

            FtsQuery::MultiMatch(query) => {
                // A top-level cross-column MultiMatch scores each field independently and takes
                // the maximum score for each row. A field's bounded compound top-k is therefore
                // sufficient to determine the global top-k independently of the other fields.
                // Preserve that bounded plan for every eligible field, while planning only
                // partial-index and overlay-backed fields through the exhaustive leaf fallback.
                let unlimited_params = params.clone().with_limit(None);
                let can_use_bounded_compound =
                    !document_granularity.is_list_element() && params.limit.is_some();
                let field_prefilter_sources =
                    prefilter_source.shared_for_consumers(query.match_queries.len());
                let children = futures::future::try_join_all(
                    query
                        .match_queries
                        .iter()
                        .zip(field_prefilter_sources.iter())
                        .map(|(match_query, field_prefilter_source)| {
                            let unlimited_params = &unlimited_params;
                            async move {
                                if can_use_bounded_compound {
                                    let child_query = FtsQuery::Match(match_query.clone());
                                    if let Some(plan) = self
                                        .plan_compound_scorer(
                                            &child_query,
                                            params,
                                            context.filter_plan,
                                            field_prefilter_source,
                                            document_granularity,
                                        )
                                        .await?
                                    {
                                        return Ok(plan);
                                    }
                                }

                                self.plan_match_query(
                                    match_query,
                                    unlimited_params,
                                    context,
                                    field_prefilter_source,
                                )
                                .await
                            }
                        }),
                )
                .await?;

                let schema = children[0].schema();
                let group_expr = vec![(
                    expressions::col(ROW_ADDR, schema.as_ref())?,
                    ROW_ADDR.to_string(),
                )];

                let fts_node = UnionExec::try_new(children)?;
                let fts_node = Arc::new(RepartitionExec::try_new(
                    fts_node,
                    Partitioning::RoundRobinBatch(1),
                )?);
                // dedup by row_id and return the max score as final score
                let fts_node = Arc::new(AggregateExec::try_new(
                    AggregateMode::Single,
                    PhysicalGroupBy::new_single(group_expr),
                    vec![Arc::new(
                        datafusion_physical_expr::aggregate::AggregateExprBuilder::new(
                            functions_aggregate::min_max::max_udaf(),
                            vec![expressions::col(SCORE_COL, &schema)?],
                        )
                        .schema(schema.clone())
                        .alias(SCORE_COL)
                        .build()?,
                    )],
                    vec![None],
                    fts_node,
                    schema,
                )?);
                let sort_exprs = Self::fts_score_sort_exprs(fts_node.schema().as_ref())?;
                if params.limit == Some(0) {
                    return zero_candidate_plan(fts_node, sort_exprs.into());
                }

                // `params.limit` is the recursive planning contract. Compound
                // parents pass `None` when they require every candidate.
                Arc::new(SortExec::new(sort_exprs.into(), fts_node).with_fetch(params.limit))
            }
            FtsQuery::CombinedFields(query) => {
                self.plan_combined_fields_query(query, params, context, prefilter_source)
                    .await?
            }
            FtsQuery::Boolean(query) => {
                self.plan_boolean_query(
                    query,
                    params,
                    context,
                    prefilter_source,
                    document_granularity,
                    None,
                )
                .await?
            }
        };

        Ok(plan)
    }

    async fn plan_boolean_query(
        &self,
        query: &BooleanQuery,
        params: &FtsSearchParams,
        context: FtsPlanContext<'_>,
        prefilter_source: &PreFilterSource,
        document_granularity: DocumentGranularity,
        minimum_should_match: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // TODO: rewrite the query for better performance

        // we need to remove the limit from the params,
        // so that we won't miss possible matches
        let unlimited_params = params.clone().with_limit(None);

        // Every leaf must read one shared prefilter materialization;
        // see `PreFilterSource::shared_for_consumers`.
        let mut prefilter_sources = prefilter_source
            .shared_for_consumers(query.should.len() + query.must.len() + query.must_not.len())
            .into_iter();

        let mut should = Vec::with_capacity(query.should.len());
        for (subquery, prefilter_source) in query.should.iter().zip(prefilter_sources.by_ref()) {
            should.push(
                Box::pin(self.plan_fts(subquery, &unlimited_params, context, &prefilter_source))
                    .await?,
            );
        }
        let mut must = Vec::with_capacity(query.must.len());
        for (subquery, prefilter_source) in query.must.iter().zip(prefilter_sources.by_ref()) {
            must.push(
                Box::pin(self.plan_fts(subquery, &unlimited_params, context, &prefilter_source))
                    .await?,
            );
        }
        let mut must_not = Vec::with_capacity(query.must_not.len());
        for (subquery, prefilter_source) in query.must_not.iter().zip(prefilter_sources) {
            must_not.push(
                Box::pin(self.plan_fts(subquery, &unlimited_params, context, &prefilter_source))
                    .await?,
            );
        }

        let boolean_schema = fts_schema(document_granularity, FtsIdentityDomain::RowAddr);
        let must =
            build_boolean_query_children_with_schema(BoolSlot::Must, must, boolean_schema.clone())?;
        let must_not = build_boolean_query_children_with_schema(
            BoolSlot::MustNot,
            must_not,
            boolean_schema.clone(),
        )?
        .ok_or_else(|| {
            Error::internal("boolean must-not planning returned no execution plan".to_string())
        })?;

        if query.should.is_empty() && must.is_none() {
            return Err(Error::invalid_input(
                "boolean query must have at least one should/must query".to_string(),
            ));
        }

        if let Some(minimum) = minimum_should_match {
            return Ok(Arc::new(MinimumShouldMatchExec::new(
                should,
                must,
                must_not,
                boolean_schema,
                minimum,
                params.limit,
            )));
        }

        let should =
            build_boolean_query_children_with_schema(BoolSlot::Should, should, boolean_schema)?
                .ok_or_else(|| {
                    Error::internal(
                        "boolean should planning returned no execution plan".to_string(),
                    )
                })?;
        Ok(Arc::new(BooleanQueryExec::new(
            query.clone(),
            params.clone(),
            should,
            must,
            must_not,
        )))
    }

    async fn plan_phrase_query(
        &self,
        query: &PhraseQuery,
        params: &FtsSearchParams,
        context: FtsPlanContext<'_>,
        prefilter_source: &PreFilterSource,
        standalone: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let filter_plan = context.filter_plan;
        let column = query.column.clone().ok_or(Error::invalid_input(
            "the column must be specified in the query".to_string(),
        ))?;
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::internal("FTS Phrase query granularity was not resolved".to_string())
        })?;
        resolve_fts_field(self.dataset.schema(), &column, document_granularity)?;
        let output_schema = fts_schema(document_granularity, FtsIdentityDomain::RowAddr);
        let index = self
            .fts_index_metadata(&column, document_granularity)
            .await?;
        let target_fragments: &[Fragment] = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        if self.fragments.as_ref().is_some_and(Vec::is_empty) {
            return Ok(Arc::new(EmptyExec::new(output_schema)));
        }
        let flat_query = MatchQuery::new(query.terms.clone())
            .with_column(Some(column.clone()))
            .with_operator(Operator::And)
            .with_document_granularity(document_granularity);
        let flat_params = params.clone().with_phrase_slop(Some(query.slop));

        let (phrase_plan, flat_phrase_plan, shared_scorer) = match &index {
            Some(index) => {
                let overlay_scope = self
                    .fts_overlay_scope(&column, document_granularity, target_fragments)
                    .await?;
                let (stale_rows, preset_segments) = match self
                    .fts_overlay_plan(&column, document_granularity, overlay_scope.as_ref())
                    .await?
                {
                    FtsOverlayPlan::Unchanged(segments) => (
                        IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                        segments,
                    ),
                    FtsOverlayPlan::RowLevel {
                        stale_rows,
                        segments,
                    } => (stale_rows, Some(segments)),
                    FtsOverlayPlan::FullScan => {
                        if self.fast_search || target_fragments.is_empty() {
                            return Ok(Arc::new(EmptyExec::new(output_schema)));
                        }
                        let flat_phrase_plan = if self.fts_index_segments().is_some() {
                            let scoped_frags = overlay_scope.as_ref().to_vec();
                            if scoped_frags.is_empty() {
                                return Ok(Arc::new(EmptyExec::new(output_schema)));
                            }
                            self.plan_flat_match_query_with_segments(
                                scoped_frags,
                                IndexVisibility::from_physical_rows(
                                    self.dataset.clone(),
                                    HashMap::new(),
                                ),
                                &flat_query,
                                &flat_params,
                                FlatMatchFilter::BeforeScoring(filter_plan),
                                None,
                                Some(Vec::new()),
                            )
                            .await?
                        } else {
                            self.plan_whole_corpus_flat_match_query(
                                &flat_query,
                                &flat_params,
                                filter_plan,
                            )
                            .await?
                        };
                        return Self::combine_fts_leaf_plans(None, Some(flat_phrase_plan), params);
                    }
                };

                let unindexed_fragments = self.retain_target_fragments(
                    self.fts_unindexed_fragments(&index.name, &column, document_granularity)
                        .await?,
                );
                if !target_fragments.is_empty()
                    && unindexed_fragments.len() == target_fragments.len()
                {
                    if self.fast_search {
                        return Ok(Arc::new(EmptyExec::new(output_schema)));
                    }
                    let flat_phrase_plan = self
                        .plan_flat_match_query(
                            unindexed_fragments,
                            IndexVisibility::from_physical_rows(
                                self.dataset.clone(),
                                HashMap::new(),
                            ),
                            &flat_query,
                            &flat_params,
                            FlatMatchFilter::BeforeScoring(filter_plan),
                            None,
                        )
                        .await?;
                    return Self::combine_fts_leaf_plans(None, Some(flat_phrase_plan), params);
                }
                let segments = match preset_segments {
                    Some(segments) => segments,
                    None => self
                        .fts_segments(&column, document_granularity)
                        .await?
                        .ok_or_else(|| {
                            Error::internal(format!(
                                "FTS metadata routed column {column} without loadable segments"
                            ))
                        })?,
                };
                let details = load_segment_details(&self.dataset, &column, &segments).await?;
                if !details.with_position && !(standalone && query.allow_text_fallback) {
                    return Err(phrase_needs_positions(&index.name, standalone));
                }

                let has_flat_path = !self.fast_search
                    && (!unindexed_fragments.is_empty() || !stale_rows.is_empty());
                let shared_scorer = (has_flat_path && document_granularity.is_list_element())
                    .then(|| Arc::new(SharedFtsScorer::new()));
                let mut phrase_exec = PhraseQueryExec::new_with_segments_and_document_granularity(
                    self.dataset.clone(),
                    query.clone(),
                    params.clone(),
                    prefilter_source.clone(),
                    segments,
                    document_granularity,
                );
                if let Some(index_name) = self.fts_index_name() {
                    phrase_exec = phrase_exec.with_index_name(index_name)?;
                }
                if let Some(shared_scorer) = &shared_scorer {
                    phrase_exec = phrase_exec.with_shared_scorer(shared_scorer.clone());
                }
                phrase_exec = phrase_exec.with_masks(context.masks(&stale_rows).await?);
                let phrase_plan = Some(Arc::new(phrase_exec) as Arc<dyn ExecutionPlan>);
                let flat_phrase_plan = if has_flat_path {
                    Some(
                        self.plan_flat_match_query(
                            unindexed_fragments,
                            stale_rows,
                            &flat_query,
                            &flat_params,
                            FlatMatchFilter::BeforeScoring(filter_plan),
                            shared_scorer.clone(),
                        )
                        .await?,
                    )
                } else {
                    None
                };
                (phrase_plan, flat_phrase_plan, shared_scorer)
            }
            None => {
                if target_fragments.is_empty() {
                    return Ok(Arc::new(EmptyExec::new(output_schema)));
                }
                if self.fast_search {
                    return Ok(Arc::new(EmptyExec::new(output_schema)));
                }
                let flat_phrase_plan = self
                    .plan_flat_match_query(
                        target_fragments.to_vec(),
                        IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                        &flat_query,
                        &flat_params,
                        FlatMatchFilter::BeforeScoring(filter_plan),
                        None,
                    )
                    .await?;
                (None, Some(flat_phrase_plan), None)
            }
        };

        let plan = Self::combine_fts_leaf_plans(phrase_plan, flat_phrase_plan, params)?;
        // Preserve the shared statistics boundary for replay and remote placement.
        Ok(match shared_scorer {
            Some(shared_scorer) => Arc::new(SharedFtsScorerExec::new(plan, shared_scorer)),
            None => plan,
        })
    }

    /// Use global corpus statistics independently of the selected candidates: the
    /// statistics stored in the index segments, which still count rows deleted after
    /// indexing, plus those of the live rows in unindexed fragments.
    /// Exact root scalar-text matches and phrases share this corpus with and without
    /// candidate restrictions. Other query shapes retain their existing planner.
    async fn plan_corpus_query(
        &self,
        query: &FtsQuery,
        params: &FtsSearchParams,
        filter_plan: &ExprFilterPlan,
        prefilter_source: &PreFilterSource,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // The flat arm runs a phrase as an AND match of its terms that must also match
        // their positions, as `plan_phrase_query` does.
        let (phrase, match_query, match_params) = match query {
            FtsQuery::Match(query) if !query.expands_vocabulary() => {
                (None, query.clone(), params.clone())
            }
            FtsQuery::Phrase(query)
                if query.document_granularity == Some(DocumentGranularity::Row) =>
            {
                (
                    Some(query),
                    MatchQuery::new(query.terms.clone())
                        .with_column(query.column.clone())
                        .with_operator(Operator::And)
                        .with_document_granularity(DocumentGranularity::Row),
                    params.clone().with_phrase_slop(Some(query.slop)),
                )
            }
            _ => return Ok(None),
        };
        let is_primary_fts = self.full_text_query.is_some()
            && self.nearest.is_none()
            && self.filter.query_filter.is_none();
        if !is_primary_fts
            || self.fast_search
            || self.fts_index_segments().is_some()
            || params.wand_factor != 1.0
            || params.phrase_slop.is_some()
            || match_query.document_granularity != Some(DocumentGranularity::Row)
        {
            return Ok(None);
        }
        let Some(column) = match_query.column.as_ref() else {
            return Ok(None);
        };
        let resolved = resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)?;
        if resolved.has_lists()
            || !self
                .dataset
                .schema()
                .field_by_id(resolved.final_field_id)
                .is_some_and(|field| {
                    matches!(
                        field.data_type(),
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    )
                })
        {
            return Ok(None);
        }
        if params.limit == Some(0)
            || self.dataset.fragments().is_empty()
            || self.fragments.as_ref().is_some_and(Vec::is_empty)
        {
            return Ok(Some(Arc::new(EmptyExec::new(fts_schema(
                DocumentGranularity::Row,
                FtsIdentityDomain::RowAddr,
            )))));
        }

        let index = self
            .fts_index_metadata(column, DocumentGranularity::Row)
            .await?;
        let (corpus_fragments, segments) = if let Some(index) = index {
            // Keep the full residual corpus, including fragments outside candidate selection.
            let corpus_fragments = self.dataset.unindexed_fragments(&index.name).await?;
            if corpus_fragments.is_empty() {
                return Ok(None);
            }
            let FtsOverlayPlan::Unchanged(segments) = self
                .fts_overlay_plan(column, DocumentGranularity::Row, self.dataset.fragments())
                .await?
            else {
                return Ok(None);
            };
            let segments = match segments {
                Some(segments) => segments,
                None => self
                    .fts_segments(column, DocumentGranularity::Row)
                    .await?
                    .ok_or_else(|| Error::internal("FTS index has no physical segments"))?,
            };
            let details = futures::future::try_join_all(
                segments
                    .iter()
                    .map(|segment| load_physical_fts_details(&self.dataset, column, segment)),
            )
            .await?;
            if details.iter().any(|details| {
                !matches!(
                    details.posting_format_version,
                    Some(INVERTED_INDEX_VERSION_V2 | INVERTED_INDEX_VERSION_V3)
                )
            }) {
                return Ok(None);
            }
            // An index without positions cannot run an indexed phrase unless it may read text.
            // Its phrase planner keeps reporting that, or scans a selection of unindexed
            // fragments only.
            if phrase.is_some_and(|phrase| !phrase.allow_text_fallback)
                && details.iter().any(|details| !details.with_position)
            {
                return Ok(None);
            }
            (corpus_fragments, Some(segments))
        } else {
            (self.dataset.fragments().to_vec(), None)
        };
        let candidate_filter = self
            .prefilter_source(
                filter_plan,
                corpus_fragments
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
                MaskDomain::RowAddress,
            )
            .await?;
        let (indexed_plan, shared_scorer) = match segments {
            Some(segments) => {
                let shared_scorer = Arc::new(SharedFtsScorer::new());
                let indexed_plan: Arc<dyn ExecutionPlan> = match phrase {
                    Some(phrase) => {
                        let mut exec = PhraseQueryExec::new_with_segments_and_document_granularity(
                            self.dataset.clone(),
                            phrase.clone(),
                            params.clone(),
                            prefilter_source.clone(),
                            segments,
                            DocumentGranularity::Row,
                        )
                        .with_shared_scorer(shared_scorer.clone())
                        .with_external_mask(self.external_row_mask.clone());
                        if let Some(index_name) = self.fts_index_name() {
                            exec = exec.with_index_name(index_name)?;
                        }
                        Arc::new(exec)
                    }
                    None => {
                        let mut exec = MatchQueryExec::new_with_segments_and_document_granularity(
                            self.dataset.clone(),
                            match_query.clone(),
                            params.clone(),
                            prefilter_source.clone(),
                            segments,
                            DocumentGranularity::Row,
                        )
                        .with_shared_scorer(shared_scorer.clone())
                        .with_external_mask(self.external_row_mask.clone());
                        if let Some(index_name) = self.fts_index_name() {
                            exec = exec.with_index_name(index_name)?;
                        }
                        Arc::new(exec)
                    }
                };
                (Some(indexed_plan), Some(shared_scorer))
            }
            None => (None, None),
        };
        // Retain this producer even when the selected residual domain is empty. Its
        // scorer must be published before indexed candidates can be pruned to top-k.
        let flat_plan = self
            .plan_flat_match_query(
                corpus_fragments,
                IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                &match_query,
                &match_params,
                FlatMatchFilter::AtEmission(candidate_filter),
                shared_scorer.clone(),
            )
            .await?;
        let plan = Self::combine_fts_leaf_plans(indexed_plan, Some(flat_plan), params)?;
        Ok(Some(match shared_scorer {
            Some(shared_scorer) => Arc::new(SharedFtsScorerExec::new(plan, shared_scorer)),
            None => plan,
        }))
    }

    async fn plan_match_query(
        &self,
        query: &MatchQuery,
        params: &FtsSearchParams,
        context: FtsPlanContext<'_>,
        prefilter_source: &PreFilterSource,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let filter_plan = context.filter_plan;
        let column = query
            .column
            .as_ref()
            .ok_or(Error::invalid_input(
                "the column must be specified in the query".to_string(),
            ))?
            .clone();
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::internal("FTS Match query granularity was not resolved".to_string())
        })?;
        resolve_fts_field(self.dataset.schema(), &column, document_granularity)?;
        let output_schema = fts_schema(document_granularity, FtsIdentityDomain::RowAddr);

        let index = self
            .fts_index_metadata(&column, document_granularity)
            .await?;

        // Get target fragments
        let target_fragments: &[Fragment] = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        if self.fragments.as_ref().is_some_and(Vec::is_empty) {
            return Ok(Arc::new(EmptyExec::new(output_schema)));
        }

        let is_fuzzy = query.expands_vocabulary();
        let (match_plan, flat_match_plan, shared_scorer) = match &index {
            Some(index) => {
                let default_overlay_scope = if is_fuzzy && self.fts_index_segments().is_none() {
                    self.dataset.fragments()
                } else {
                    target_fragments
                };
                let overlay_scope = self
                    .fts_overlay_scope(&column, document_granularity, default_overlay_scope)
                    .await?;
                let (stale_rows, preset_segments) = match self
                    .fts_overlay_plan(&column, document_granularity, overlay_scope.as_ref())
                    .await?
                {
                    FtsOverlayPlan::Unchanged(segments) => (
                        IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                        segments,
                    ),
                    FtsOverlayPlan::RowLevel {
                        stale_rows,
                        segments,
                    } => (stale_rows, Some(segments)),
                    FtsOverlayPlan::FullScan => {
                        if self.fast_search || target_fragments.is_empty() {
                            return Ok(Arc::new(EmptyExec::new(output_schema)));
                        }
                        let flat_match_plan = if self.fts_index_segments().is_some() {
                            let scoped_frags = overlay_scope.as_ref().to_vec();
                            if scoped_frags.is_empty() {
                                return Ok(Arc::new(EmptyExec::new(output_schema)));
                            }
                            let flat_filter = self
                                .fts_flat_match_filter(is_fuzzy, &scoped_frags, filter_plan)
                                .await?;
                            self.plan_flat_match_query_with_segments(
                                scoped_frags,
                                IndexVisibility::from_physical_rows(
                                    self.dataset.clone(),
                                    HashMap::new(),
                                ),
                                query,
                                params,
                                flat_filter,
                                None,
                                Some(Vec::new()),
                            )
                            .await?
                        } else {
                            self.plan_whole_corpus_flat_match_query(query, params, filter_plan)
                                .await?
                        };
                        return Self::combine_fts_leaf_plans(None, Some(flat_match_plan), params);
                    }
                };

                let all_unindexed = self
                    .fts_unindexed_fragments(&index.name, &column, document_granularity)
                    .await?;
                let unindexed_fragments = self.retain_target_fragments(all_unindexed.clone());
                if !target_fragments.is_empty()
                    && unindexed_fragments.len() == target_fragments.len()
                {
                    if self.fast_search {
                        return Ok(Arc::new(EmptyExec::new(output_schema)));
                    }
                    // Under explicit segment selection, keep the fuzzy/prefix corpus
                    // confined to the caller's target fragments while still applying
                    // candidate filters at emission so filters never alter the
                    // capped expanded vocabulary.
                    let flat_frags = if is_fuzzy && self.fts_index_segments().is_none() {
                        all_unindexed
                    } else {
                        unindexed_fragments
                    };
                    let flat_filter = self
                        .fts_flat_match_filter(is_fuzzy, &flat_frags, filter_plan)
                        .await?;
                    let flat_match_plan = self
                        .plan_flat_match_query(
                            flat_frags,
                            IndexVisibility::from_physical_rows(
                                self.dataset.clone(),
                                HashMap::new(),
                            ),
                            query,
                            params,
                            flat_filter,
                            None,
                        )
                        .await?;
                    return Self::combine_fts_leaf_plans(None, Some(flat_match_plan), params);
                }
                let flat_fragments = if is_fuzzy && self.fts_index_segments().is_none() {
                    all_unindexed
                } else {
                    unindexed_fragments
                };
                let has_flat_path =
                    !self.fast_search && (!flat_fragments.is_empty() || !stale_rows.is_empty());
                let shared_scorer = (has_flat_path
                    && (document_granularity.is_list_element() || is_fuzzy))
                    .then(|| Arc::new(SharedFtsScorer::new()));
                let resolved_segments = match preset_segments {
                    Some(segments) => Some(segments),
                    None if self.fts_index_segments().is_some() => Some(
                        self.fts_segments(&column, document_granularity)
                            .await?
                            .ok_or_else(|| {
                                Error::internal(format!(
                                    "FTS metadata routed column {column} without loadable segments"
                                ))
                            })?,
                    ),
                    None => None,
                };
                let mut match_exec = match resolved_segments {
                    Some(segments) => MatchQueryExec::new_with_segments_and_document_granularity(
                        self.dataset.clone(),
                        query.clone(),
                        params.clone(),
                        prefilter_source.clone(),
                        segments,
                        document_granularity,
                    ),
                    None => MatchQueryExec::new_with_document_granularity(
                        self.dataset.clone(),
                        query.clone(),
                        params.clone(),
                        prefilter_source.clone(),
                        document_granularity,
                    ),
                };
                if let Some(index_name) = self.fts_index_name() {
                    match_exec = match_exec.with_index_name(index_name)?;
                }
                if let Some(shared_scorer) = &shared_scorer {
                    match_exec = match_exec.with_shared_scorer(shared_scorer.clone());
                }
                match_exec = match_exec.with_masks(context.masks(&stale_rows).await?);
                let match_plan = Some(Arc::new(match_exec) as Arc<dyn ExecutionPlan>);
                let flat_match_plan = if has_flat_path {
                    let flat_filter = self
                        .fts_flat_match_filter(is_fuzzy, overlay_scope.as_ref(), filter_plan)
                        .await?;
                    Some(
                        self.plan_flat_match_query(
                            flat_fragments,
                            stale_rows,
                            query,
                            params,
                            flat_filter,
                            shared_scorer.clone(),
                        )
                        .await?,
                    )
                } else {
                    None
                };
                (match_plan, flat_match_plan, shared_scorer)
            }
            None => {
                if target_fragments.is_empty() {
                    return Ok(Arc::new(EmptyExec::new(output_schema)));
                }
                if self.fast_search {
                    return Ok(Arc::new(EmptyExec::new(output_schema)));
                }
                // No index (or explicit segments disjoint from `fragments`): flat
                // search the explicit corpus (for fuzzy/prefix, discover vocabulary
                // over the unfiltered corpus and apply candidate restrictions at
                // emission so filters never shift the expansion cap). Under explicit
                // segment selection, keep the corpus confined to `target_fragments`
                // rather than widening to the whole dataset.
                let flat_frags = if is_fuzzy && self.fts_index_segments().is_none() {
                    self.dataset.fragments().to_vec()
                } else {
                    target_fragments.to_vec()
                };
                let flat_filter = self
                    .fts_flat_match_filter(is_fuzzy, &flat_frags, filter_plan)
                    .await?;
                let flat_match_plan = self
                    .plan_flat_match_query(
                        flat_frags,
                        IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                        query,
                        params,
                        flat_filter,
                        None,
                    )
                    .await?;
                (None, Some(flat_match_plan), None)
            }
        };

        let plan = Self::combine_fts_leaf_plans(match_plan, flat_match_plan, params)?;
        // Preserve the shared statistics boundary for replay and remote placement.
        Ok(match shared_scorer {
            Some(shared_scorer) => Arc::new(SharedFtsScorerExec::new(plan, shared_scorer)),
            None => plan,
        })
    }

    async fn fts_flat_match_filter<'a>(
        &self,
        is_fuzzy: bool,
        corpus_fragments: &[Fragment],
        filter_plan: &'a ExprFilterPlan,
    ) -> Result<FlatMatchFilter<'a>> {
        if is_fuzzy {
            let candidate_filter = self
                .prefilter_source(
                    filter_plan,
                    corpus_fragments.iter().map(|f| f.id as u32).collect(),
                    MaskDomain::RowAddress,
                )
                .await?;
            Ok(FlatMatchFilter::AtEmission(candidate_filter))
        } else {
            Ok(FlatMatchFilter::BeforeScoring(filter_plan))
        }
    }

    fn combine_fts_leaf_plans(
        indexed_plan: Option<Arc<dyn ExecutionPlan>>,
        flat_plan: Option<Arc<dyn ExecutionPlan>>,
        params: &FtsSearchParams,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan = match (indexed_plan, flat_plan) {
            (Some(indexed_plan), Some(flat_plan)) => {
                UnionExec::try_new(vec![indexed_plan, flat_plan])?
            }
            (Some(indexed_plan), None) => return Ok(indexed_plan),
            (None, Some(flat_plan)) if params.limit.is_none() => return Ok(flat_plan),
            (None, Some(flat_plan)) => flat_plan,
            (None, None) => {
                return Err(Error::internal(
                    "FTS leaf planning produced neither an indexed nor a flat plan".to_string(),
                ));
            }
        };
        if params.limit == Some(0) {
            let sort_exprs = Self::fts_score_sort_exprs(plan.schema().as_ref())?;
            return zero_candidate_plan(plan, sort_exprs.into());
        }
        let plan = Arc::new(RepartitionExec::try_new(
            plan,
            Partitioning::RoundRobinBatch(1),
        )?);
        // Both children now identify their documents the same way -- the flat
        // side projects the `_rowaddr` the indexed side's postings store -- so
        // this sort can carry a tiebreak at last. Score alone left a tie to
        // arrival order, and the union's children are read concurrently, so the
        // fetch below kept a different member of the tie run to run.
        let sort_exprs = Self::fts_score_sort_exprs(plan.schema().as_ref())?;
        Ok(Arc::new(
            SortExec::new(sort_exprs.into(), plan).with_fetch(params.limit),
        ))
    }

    /// Plan a standalone whole-corpus flat FTS scan with an explicit empty
    /// indexed-segment scope.
    ///
    /// Retains the index's tokenizer metadata without importing immutable
    /// on-disk index document/term statistics, and collects whole-corpus BM25
    /// statistics before applying candidate filters or fragment selections.
    async fn plan_whole_corpus_flat_match_query(
        &self,
        query: &MatchQuery,
        params: &FtsSearchParams,
        filter_plan: &ExprFilterPlan,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::internal("FTS Match query granularity was not resolved".to_string())
        })?;
        let all_frags = self.dataset.fragments().to_vec();
        if all_frags.is_empty() {
            return Ok(Arc::new(EmptyExec::new(fts_schema(
                document_granularity,
                FtsIdentityDomain::RowAddr,
            ))));
        }
        let candidate_filter = self
            .prefilter_source(
                filter_plan,
                all_frags.iter().map(|f| f.id as u32).collect(),
                MaskDomain::RowAddress,
            )
            .await?;
        self.plan_flat_match_query_with_segments(
            all_frags,
            IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
            query,
            params,
            FlatMatchFilter::AtEmission(candidate_filter),
            None,
            Some(Vec::new()),
        )
        .await
    }

    /// Plan match query on unindexed fragments
    pub(super) async fn plan_flat_match_query(
        &self,
        fragments: Vec<Fragment>,
        stale_rows: IndexVisibility,
        query: &MatchQuery,
        params: &FtsSearchParams,
        filter: FlatMatchFilter<'_>,
        shared_scorer: Option<Arc<SharedFtsScorer>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.plan_flat_match_query_with_segments(
            fragments,
            stale_rows,
            query,
            params,
            filter,
            shared_scorer,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn plan_flat_match_query_with_segments(
        &self,
        fragments: Vec<Fragment>,
        stale_rows: IndexVisibility,
        query: &MatchQuery,
        params: &FtsSearchParams,
        filter: FlatMatchFilter<'_>,
        shared_scorer: Option<Arc<SharedFtsScorer>>,
        preset_segments: Option<Vec<IndexMetadata>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let unfiltered = ExprFilterPlan::default();
        let (filter_plan, candidate_filter) = match filter {
            FlatMatchFilter::BeforeScoring(filter_plan) => (filter_plan, None),
            FlatMatchFilter::AtEmission(candidate_filter) => (&unfiltered, Some(candidate_filter)),
        };
        let column = query
            .column
            .as_ref()
            .ok_or(Error::invalid_input(
                "the column must be specified in the query".to_string(),
            ))?
            .clone();
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::internal("FTS Match query granularity was not resolved".to_string())
        })?;
        let resolved = resolve_fts_field(self.dataset.schema(), &column, document_granularity)?;
        let scan_column = if resolved.has_lists() {
            resolved.root_column.clone()
        } else {
            resolved.canonical_path.clone()
        };
        let document_column = if resolved.has_lists() {
            VALUE_COLUMN_NAME.to_string()
        } else {
            resolved.canonical_path.clone()
        };
        // FTS tokenization is slower than decoding. Keep read-ahead from holding
        // entire large text fragments while it waits, without reducing decode
        // concurrency. Explicit scanner and dataset byte targets take precedence.
        let mut tail_scan = self.clone();
        if tail_scan
            .resolved_file_reader_options()
            .and_then(|options| options.batch_size_bytes)
            .is_none()
        {
            tail_scan.batch_size_bytes(16 * 1024 * 1024);
        }
        if candidate_filter.is_some() {
            // The scorer sees the whole residual corpus and the candidate filter
            // picks output rows at emission. Stale rows outside the scan targets
            // must still be read, or an expanding leaf would choose its terms
            // without them and change its answer with the fragment selection.
            tail_scan.fragments = None;
            tail_scan.external_row_mask = None;
        }
        let mut plan = tail_scan
            .plan_uncovered_rows_scan(
                fragments,
                stale_rows,
                vec![scan_column],
                filter_plan,
                UncoveredRowIdentity::RowAddr,
            )
            .await?;
        if resolved.has_lists() {
            plan = Arc::new(FtsDocumentExec::new(plan, resolved.clone()));
        } else {
            plan = self.ensure_column_alias(plan, &document_column)?;
        }
        // Under explicit segment selection, pin FlatMatchQueryExec to the active selected
        // segments (which may be empty when `fragments` is disjoint) so residual execution
        // never opens unselected segments on disk and still resolves the selected index's
        // tokenizer metadata.
        let effective_segments = match preset_segments {
            Some(segments) => Some(segments),
            None if self.fts_index_segments().is_some() => Some(
                self.fts_segments(&column, document_granularity)
                    .await?
                    .unwrap_or_default(),
            ),
            None => None,
        };
        let mut flat_match_plan = match effective_segments {
            Some(segments) => FlatMatchQueryExec::new_with_segments_and_document_granularity(
                self.dataset.clone(),
                query.clone(),
                params.clone(),
                plan,
                segments,
                document_granularity,
                document_column,
            ),
            None => FlatMatchQueryExec::new_with_document_granularity(
                self.dataset.clone(),
                query.clone(),
                params.clone(),
                plan,
                document_granularity,
                document_column,
            ),
        };
        let selected_fts = self.selected_fts_index().await?;
        if let Some(selected) = selected_fts {
            flat_match_plan = flat_match_plan.with_tokenizer_segment(selected.segments[0].clone());
        }
        let resolved_index_name = if let Some(index_name) = self.fts_index_name() {
            Some(index_name.to_owned())
        } else {
            selected_fts.map(|selected| selected.segments[0].name.clone())
        };
        if let Some(index_name) = resolved_index_name {
            flat_match_plan = flat_match_plan.with_index_name(index_name)?;
        }
        if let Some(tokenizer_params) = self.flat_fts_params_for(&column)? {
            flat_match_plan = flat_match_plan.with_tokenizer_params(tokenizer_params.clone());
        }
        if let Some(shared_scorer) = shared_scorer {
            flat_match_plan = flat_match_plan.with_shared_scorer(shared_scorer);
        }
        if let Some(candidate_filter) = candidate_filter {
            flat_match_plan = flat_match_plan.with_candidate_filter(candidate_filter);
        }
        let flat_match_plan: Arc<dyn ExecutionPlan> = Arc::new(flat_match_plan);
        // Unindexed fragments and stale rows never reach the index-side prefilter,
        // so the external mask is applied to the flat FTS results here (mirrors
        // the ANN flat branch). Applied before the caller's top-k so masked-out
        // rows do not consume result slots.
        //
        // `with_row_id_prefilter` takes the mask in the dataset's logical row-id
        // space, while this branch emits the row addresses the FTS path ranks
        // on, so it is translated first -- the same translation
        // `build_prefilter` does for the indexed sibling's copy of it.
        // Without it a stable-row-id search would filter addresses against row
        // ids and drop allowed rows.
        if let Some(mask) = self.external_row_mask.clone() {
            let mask = DomainMask::row_ids(mask)
                .into_domain(&self.dataset, MaskDomain::RowAddress)
                .await?;
            return Ok(Arc::new(RowAddrMaskFilterExec::new_by_row_addr(
                flat_match_plan,
                mask,
            )));
        }
        Ok(flat_match_plan)
    }

    /// Which query shapes preserve the index's tie order -- and which do not.
    ///
    /// This is cut 4 of the four a bounded FTS query passes through, and the
    /// one whose key the other three have to agree with; see "Ordering and
    /// cutoffs in a bounded search" in the `lance_index::scalar::inverted`
    /// module docs for what each of them ranks on today.
    ///
    /// The inverted index cuts its top-k on `(score DESC, segment ASC,
    /// partition ASC, doc id ASC)`, a total order, so a bounded search returns a
    /// prefix of the order it emits in and `limit`/`offset` paging through a tie
    /// neither skips nor repeats a row. That guarantee survives only where
    /// nothing re-cuts the result on a *different* key.
    ///
    /// **Holds** for a single-column `Match`/`Phrase` over a fully indexed
    /// dataset: [`Self::combine_fts_leaf_plans`] returns the indexed plan
    /// unwrapped, so no sort sits above the leaf and the limit node slices the
    /// order the index emitted. Both segment searches merge through one shared
    /// `merge_segment_hits`, so neither shape can drift onto a score-only cut,
    /// and the shared cross-partition floor admits scores equal to a sibling's
    /// floor so a tied winner is never pruned before the merge can rank it.
    ///
    /// **Does not hold**, today, in two places:
    ///
    /// * `Match`/`Phrase` over a dataset with *unindexed fragments*. The indexed
    ///   and flat plans are unioned and sorted on score alone, with no tiebreak.
    ///   A `SortExec` carrying a fetch runs DataFusion's `TopK`, which rejects a
    ///   row tying the heap max and so keeps whichever tied rows arrive first --
    ///   and the union's `RepartitionExec` does not preserve input order, so
    ///   arrival is a race between the two subtrees. Which tied rows survive,
    ///   and the order they emit in, both vary run to run.
    /// * `MultiMatch`. Its arms are bounded by the page's own `limit + offset`
    ///   and each selects by the index's doc-identity order, while this sort
    ///   re-cuts the union on `(score, _rowaddr)`. Widening the page admits arm
    ///   hits whose addresses interleave with the ones already returned, so a page
    ///   can repeat a row and drop another -- deterministically, which makes it
    ///   harder to notice than a race.
    ///
    /// `CombinedFields` is **not** affected: `combined_fields_search` selects on
    /// `(score DESC, stored identifier ASC)` -- the row address for an
    /// address-domain segment, which is the key this sort applies -- and its
    /// flat child is unbounded, so the re-cut sees every candidate.
    ///
    /// Closing either gap needs more than a tiebreak key. Lucene and
    /// Elasticsearch pair the `(score, shard, doc)` order with cursor
    /// pagination (`search_after` over a point-in-time view) precisely because
    /// offset paging has to re-run the query wider for every page and re-cut the
    /// result; Elasticsearch caps `from`/`size` at `index.max_result_window` and
    /// steers deep paging to the cursor instead. Fixing these here means either
    /// adopting a cursor, or carrying the index's tiebreak out as a sort column
    /// through the `AggregateExec` that dedups by row id. Left to a follow-up.
    ///
    /// # Sort keys
    ///
    /// Sort keys for an FTS plan whose scores come from more than one source, or
    /// from a source that does not sort.
    ///
    /// `_rowaddr ASC` is a required second key, not a nicety: a score-only sort
    /// over concurrently read sources breaks ties by arrival order, so
    /// equal-scoring documents would come back in a different order run to run
    /// and `limit`/`offset` pagination could skip and repeat rows.
    /// `combined_fields` needs it for the same reason: `combined_fields_search`
    /// visits candidates in ascending stored-identifier order, so its top-k is
    /// reproducible, but it does not order ties itself (`ScoredDoc` compares on
    /// score alone), so this sort is what decides which of two equal-scoring
    /// rows comes first.
    ///
    /// The second key is the row *address* because that is the identifier every
    /// FTS source ranks on -- the one its postings store, and the one the flat
    /// siblings project (see
    /// [`FTS_SCHEMA`](lance_index::scalar::inverted::FTS_SCHEMA)). Keying the
    /// sort on anything else would reorder ties *after* each source had already
    /// cut its own top-k on them, which is how paging a tie skips and repeats
    /// rows: each source keeps the lowest-address members of the tie group
    /// while the sort promotes different ones.
    ///
    /// What this does *not* promise is a tie order that survives compaction for
    /// a reader that does not pin a dataset version: a row's address moves when
    /// it is rewritten. Same-version determinism and pagination consistency are
    /// the contract, and they are what ties need (any delete already shifts
    /// `docCount`/`avgdl`/`docFreq` and so moves the scores themselves).
    fn fts_score_sort_exprs(schema: &ArrowSchema) -> Result<[PhysicalSortExpr; 2]> {
        Ok([
            PhysicalSortExpr {
                expr: expressions::col(SCORE_COL, schema)?,
                options: SortOptions {
                    descending: true,
                    nulls_first: false,
                },
            },
            PhysicalSortExpr {
                expr: expressions::col(ROW_ADDR, schema)?,
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            },
        ])
    }

    /// Plan a cross-field (BM25F) `combined_fields` query.
    ///
    /// Unlike a single-column match, coverage here is per column: a BM25F score is
    /// only complete when every target column's index covers the row's fragment,
    /// because `dl'` sums each column's document length and the per-column lookup
    /// (`AddressKeyedDocuments::doc_length_at` over that partition's `DocLengths`)
    /// returns 0 for a row that column's index holds no document for. So the
    /// fragments the index scan must not touch are the union of the per-column
    /// unindexed sets, not their intersection: a fragment indexed for `title` but
    /// not `body` would otherwise be emitted with a partial `tf'`/`dl'`.
    ///
    /// Those fragments are routed to [`FlatCombinedFieldsExec`] instead, and the
    /// two sides are unioned and re-sorted by score, mirroring
    /// [`Self::plan_match_query`].
    ///
    /// Rows whose index entries a newer data overlay made stale, in any target
    /// column, are routed the same way but one row at a time: the indexed scan
    /// blocks them, so it neither returns a pre-overlay hit nor hides a new one,
    /// and the flat side takes them by address. See [`Self::fts_overlay_plan`].
    async fn plan_combined_fields_query(
        &self,
        query: &CombinedFieldsQuery,
        params: &FtsSearchParams,
        context: FtsPlanContext<'_>,
        prefilter_source: &PreFilterSource,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let filter_plan = context.filter_plan;
        let target_fragments: &[Fragment] = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        // An explicitly empty fragment list selects no rows. The prefilter would
        // already reject every row, but without this the fully covered branch below
        // still opens the segments, builds the scorer and runs a full scan to return
        // nothing. `plan_match_query` and `plan_phrase_query` short-circuit the same way.
        if self.fragments.as_ref().is_some_and(Vec::is_empty) {
            return Ok(Arc::new(EmptyExec::new(fts_schema(
                DocumentGranularity::Row,
                FtsIdentityDomain::RowAddr,
            ))));
        }

        // Candidate fragments do not define the corpus: even an index-only
        // selection needs statistics from unindexed rows outside that selection.
        let corpus_fragments = if self.fast_search {
            target_fragments
        } else {
            self.dataset.fragments()
        };

        // Kept per column; see `FlatStatsCoverage`.
        let mut per_column_coverage = Vec::with_capacity(query.column_names().len());
        let mut uncovered = RoaringBitmap::new();
        // Stale rows of every target column, by fragment id and row offset.
        let mut stale_addresses: HashMap<u32, RoaringBitmap> = HashMap::new();
        let mut any_indexed = false;
        let mut needs_whole_corpus = false;
        for column in query.column_names() {
            let column_uncovered: RoaringBitmap = match self
                .fts_index_metadata(column, DocumentGranularity::Row)
                .await?
            {
                Some(index) => {
                    any_indexed = true;
                    self.dataset
                        .unindexed_fragments(&index.name)
                        .await?
                        .iter()
                        .map(|fragment| fragment.id as u32)
                        .collect()
                }
                // No index on this column at all, so no fragment is covered for it.
                None => corpus_fragments
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
            };

            // Rows this column's index does hold documents for, but whose entries a
            // newer data overlay made stale. A row's BM25F score needs every target
            // column's `tf_f`/`dl_f`, so a row stale in any column is scored wholly on
            // the flat side from its current values, and the indexed side blocks it.
            // The rows also join this column's fold, so a term the overlay introduced
            // reaches `docFreq_f`.
            let mut column_stale_rows = RowAddrTreeMap::new();
            match self
                .fts_overlay_plan(column, DocumentGranularity::Row, corpus_fragments)
                .await?
            {
                FtsOverlayPlan::Unchanged(_) => {}
                FtsOverlayPlan::RowLevel { stale_rows, .. } => {
                    // Addresses, not the overlay's own result domain: both
                    // consumers key by address -- the index side looks each row
                    // up in `docs` to subtract its pre-overlay statistics, and
                    // the flat side allows it through a row-address stats mask.
                    column_stale_rows = stale_rows.physical_selection();
                    for (&fragment_id, offsets) in stale_rows.physical_rows() {
                        *stale_addresses.entry(fragment_id).or_default() |= offsets;
                    }
                }
                // A legacy segment reports no fragment coverage, so no target fragment
                // can be proven free of stale entries and no row can be named as one.
                FtsOverlayPlan::FullScan => {
                    uncovered.extend(corpus_fragments.iter().map(|fragment| fragment.id as u32));
                    needs_whole_corpus = true;
                }
            }

            uncovered |= &column_uncovered;
            per_column_coverage.push(FlatStatsCoverage {
                fragments: column_uncovered,
                stale_rows: Arc::new(column_stale_rows),
            });
        }

        // BM25F needs one shared tokenizer configuration across the target columns
        // (`validate_combined_tokenizers`), and it is read off an index. Error out
        // when no target column has one rather than silently falling back to a
        // default tokenizer that may not match the data.
        if !any_indexed {
            return Err(Error::invalid_input(format!(
                "combined_fields requires an inverted index on at least one of {:?}",
                query.column_names().collect::<Vec<_>>()
            )));
        }

        // A stale row in a fragment the flat side reads whole is already read there.
        stale_addresses.retain(|fragment_id, _| !uncovered.contains(*fragment_id));
        let stale_rows = IndexVisibility::from_physical_rows(self.dataset.clone(), stale_addresses);
        let masks = context.masks(&stale_rows).await?;

        let uncovered_fragments: Vec<Fragment> = corpus_fragments
            .iter()
            .filter(|fragment| uncovered.contains(fragment.id as u32))
            .cloned()
            .collect();
        // The complement: fragments every target column indexes, and so the only
        // ones the indexed scan can score completely.
        let covered: RoaringBitmap = target_fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .filter(|fragment_id| !uncovered.contains(*fragment_id))
            .collect();

        // The only construction site for the indexed side, so the options every
        // shape needs cannot be set on one path and forgotten on another.
        //
        // `covered` restricts the scan to the fragments every target column indexes;
        // `None` means there is nothing to restrict. The overlay block keeps the
        // stale rows in those fragments out of the results. Segments stay
        // unrestricted either way: dropping a segment would drop its documents from
        // the corpus statistics too.
        //
        // `shared_scorer` is set only when a flat sibling exists: that side alone
        // sees the rows no index covers, so it publishes the corpus statistics both
        // children must score against.
        let index_exec = |covered: Option<RoaringBitmap>,
                          shared_scorer: Option<Arc<SharedFtsScorer<CombinedFieldsBM25Scorer>>>|
         -> Result<Arc<dyn ExecutionPlan>> {
            let mut exec = CombinedFieldsQueryExec::new(
                self.dataset.clone(),
                query.clone(),
                params.clone(),
                prefilter_source.clone(),
            )
            .with_masks(masks.clone());
            if let Some(index_name) = self.fts_index_name() {
                exec = exec.with_index_name(index_name)?;
            }
            if let Some(covered) = covered {
                exec = exec.with_covered_fragments(covered);
            }
            if let Some(shared_scorer) = shared_scorer {
                exec = exec.with_shared_scorer(shared_scorer);
            }
            Ok(Arc::new(exec))
        };

        // Every target column covers every target fragment, with no overlay-stale
        // entries anywhere: one unified scan that already emits merged hits sorted
        // by score with the top-k limit applied, so no union/sort is needed, and
        // there are no fragments to restrict the prefilter to.
        if uncovered_fragments.is_empty() && stale_rows.is_empty() {
            return index_exec(None, None);
        }
        // `fast_search` is index-only by contract, but must still drop the
        // partially covered fragments and the stale rows so no partial or
        // pre-overlay score is emitted. When no
        // fragment is covered the answer is definitionally empty, and the index
        // exec would instead fail on the target column that has no segments.
        if self.fast_search {
            if covered.is_empty() {
                return Ok(Arc::new(EmptyExec::new(fts_schema(
                    DocumentGranularity::Row,
                    FtsIdentityDomain::RowAddr,
                ))));
            }
            return index_exec(Some(covered), None);
        }

        // A legacy segment names no stale rows, so nothing can be folded on top of the
        // index and the corpus has to be re-measured from every target fragment. That
        // is a full scan, so it stays confined to that case.
        let (flat_fragments, stats_scope) = if needs_whole_corpus {
            (corpus_fragments.to_vec(), FlatStatsScope::WholeCorpus)
        } else {
            (
                uncovered_fragments,
                FlatStatsScope::PerColumn(per_column_coverage),
            )
        };
        let mut scanned_fragments: RoaringBitmap = flat_fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        scanned_fragments.extend(stale_rows.physical_rows().keys().copied());
        // The flat side reads unfiltered and applies the filter only to the rows it
        // emits, as the indexed side does, so every row it reads counts toward the
        // corpus. Pushing the filter into the scan would make the corpus depend on
        // the filter, and on which rows an overlay routed onto this side.
        //
        // The emission prefilter is built over the fragments this scan reads, not
        // reused from the indexed child. `prefilter_source` spans the fragments the
        // target columns' indexes cover, so it names no row in an unindexed fragment,
        // and an allow-list can only be narrowed afterwards
        // (`build_prefilter_restricted_to_fragments`), never widened. Reusing it would
        // drop every match an unindexed fragment holds.
        let emit_prefilter = self
            .prefilter_source(
                filter_plan,
                scanned_fragments.clone(),
                MaskDomain::RowAddress,
            )
            .await?;
        // Only a plan with both children needs the two to agree on a corpus, and a
        // whole-corpus scan leaves no fragment for an indexed child.
        let is_mixed = !needs_whole_corpus && !covered.is_empty();
        let shared_scorer = is_mixed.then(|| Arc::new(SharedFtsScorer::new()));
        let flat_plan = self
            .plan_flat_combined_fields_query(
                flat_fragments,
                stale_rows,
                scanned_fragments,
                stats_scope,
                emit_prefilter,
                query,
                params,
                shared_scorer.clone(),
            )
            .await?;
        // The flat exec emits in scan order and applies no limit, so even with no
        // index child the plan still needs the score sort and top-k fetch.
        let scored_plan = if !is_mixed {
            flat_plan
        } else {
            let union = UnionExec::try_new(vec![
                index_exec(Some(covered), shared_scorer.clone())?,
                flat_plan,
            ])?;
            Arc::new(RepartitionExec::try_new(
                union,
                Partitioning::RoundRobinBatch(1),
            )?)
        };
        let plan: Arc<dyn ExecutionPlan> = if params.limit == Some(0) {
            let sort_exprs = Self::fts_score_sort_exprs(scored_plan.schema().as_ref())?;
            zero_candidate_plan(scored_plan, sort_exprs.into())?
        } else {
            Arc::new(
                SortExec::new(
                    Self::fts_score_sort_exprs(scored_plan.schema().as_ref())?.into(),
                    scored_plan,
                )
                .with_fetch(params.limit),
            )
        };
        Ok(match shared_scorer {
            Some(shared_scorer) => Arc::new(SharedFtsScorerExec::new_combined(plan, shared_scorer)),
            None => plan,
        })
    }

    /// Plan the flat (unindexed) side of a `combined_fields` query: one scan over
    /// `fragments` and the `stale_rows` taken by address, projecting every target
    /// column, scored as one virtual field. `scanned_fragments` names every
    /// fragment either input reads from.
    ///
    /// The scan is unfiltered; `emit_prefilter` picks the rows it emits.
    ///
    /// Emits in scan order with no limit applied; the caller supplies the score
    /// sort and top-k fetch.
    #[allow(clippy::too_many_arguments)]
    async fn plan_flat_combined_fields_query(
        &self,
        fragments: Vec<Fragment>,
        stale_rows: IndexVisibility,
        scanned_fragments: RoaringBitmap,
        stats_scope: FlatStatsScope,
        emit_prefilter: PreFilterSource,
        query: &CombinedFieldsQuery,
        params: &FtsSearchParams,
        shared_scorer: Option<Arc<SharedFtsScorer<CombinedFieldsBM25Scorer>>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // A path that continues past a `List` is not addressable by a projection,
        // so such a column is scanned through its list root and walked down to the
        // leaf by `FlatCombinedFieldsExec`, exactly as `plan_flat_match_query`
        // does for a single column.
        let resolved_fields = query
            .column_names()
            .map(|column| {
                resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)
            })
            .collect::<Result<Vec<_>>>()?;
        let columns = resolved_fields
            .iter()
            .map(|resolved| {
                if resolved.has_lists() {
                    resolved.root_column.clone()
                } else {
                    resolved.canonical_path.clone()
                }
            })
            .collect::<Vec<_>>();
        // Corpus statistics include documents outside the emission mask and
        // `with_fragments` selection. In particular, stale-row takes must
        // replace every invalidated indexed document, even when the query
        // cannot return that document.
        let mut corpus_scanner = self.clone();
        corpus_scanner.external_row_mask = None;
        corpus_scanner.fragments = None;
        let mut plan = corpus_scanner
            .plan_uncovered_rows_scan(
                fragments,
                stale_rows,
                columns,
                &ExprFilterPlan::default(),
                UncoveredRowIdentity::RowAddr,
            )
            .await?;
        // A nested target column needs a flat alias so the exec can resolve it by
        // name in the batch schema. A list-bearing one gets its flat column from
        // the exec instead, since no projection can produce it.
        for (column, resolved) in query.column_names().zip(&resolved_fields) {
            if !resolved.has_lists() {
                plan = self.ensure_column_alias(plan, column)?;
            }
        }

        let mut flat_plan = FlatCombinedFieldsExec::try_new(
            self.dataset.clone(),
            query.clone(),
            params.clone(),
            plan,
            scanned_fragments,
            stats_scope,
            emit_prefilter,
        )?;
        if let Some(index_name) = self.fts_index_name() {
            flat_plan = flat_plan.with_index_name(index_name)?;
        }
        if let Some(shared_scorer) = shared_scorer {
            flat_plan = flat_plan.with_shared_scorer(shared_scorer);
        }
        let flat_plan: Arc<dyn ExecutionPlan> = Arc::new(flat_plan);
        // The rows this side scores never reach an index-side prefilter, so the
        // external mask is applied to its output here, as the flat MatchQuery
        // branch does -- translated out of the logical row-id space
        // `with_row_id_prefilter` takes it in, for the same reason. It restricts
        // what is emitted, not the corpus the scores are computed against, so
        // both children of a mixed plan keep scoring against the same statistics.
        if let Some(mask) = self.external_row_mask.clone() {
            let mask = DomainMask::row_ids(mask)
                .into_domain(&self.dataset, MaskDomain::RowAddress)
                .await?;
            return Ok(Arc::new(RowAddrMaskFilterExec::new_by_row_addr(
                flat_plan, mask,
            )));
        }
        Ok(flat_plan)
    }

    /// Plan FTS overlay handling at row granularity.
    ///
    /// Modern segments remain searchable while their overlay-stale rows are blocked and
    /// re-evaluated from current values. A legacy segment without fragment coverage falls back
    /// to a full target scan when a relevant overlay exists because its indexed row set is
    /// unknown.
    pub(super) async fn fts_overlay_plan(
        &self,
        column: &str,
        document_granularity: DocumentGranularity,
        target_fragments: &[Fragment],
    ) -> Result<FtsOverlayPlan> {
        let has_overlays = target_fragments.iter().any(|f| !f.overlays.is_empty());
        if !has_overlays && !self.dataset.manifest.uses_stable_row_ids() {
            return Ok(FtsOverlayPlan::Unchanged(None));
        }

        let Some(segments) = self.fts_segments(column, document_granularity).await? else {
            return Ok(FtsOverlayPlan::Unchanged(None));
        };

        // When any legacy row-ID-domain FTS segment has query-time withdrawn
        // fragments, its immutable on-disk postings/doc-stats may still retain
        // entries for those fragments. Fall back to a whole-corpus flat scan so
        // BM25 / BM25F statistics are never double-counted with withdrawn
        // fragments (whether withdrawn due to real corruption or an exhausted
        // history verification budget).
        if self
            .dataset
            .fts_segments_have_legacy_withdrawals(&segments)
            .await?
        {
            return Ok(FtsOverlayPlan::FullScan);
        }

        if !has_overlays {
            return Ok(FtsOverlayPlan::Unchanged(Some(segments)));
        }

        let stale_rows =
            IndexVisibility::from_segments(self.dataset.clone(), &segments, target_fragments)?;
        if stale_rows.has_stale_unknown_coverage() {
            return Ok(FtsOverlayPlan::FullScan);
        }

        if stale_rows.is_empty() {
            Ok(FtsOverlayPlan::Unchanged(Some(segments)))
        } else {
            Ok(FtsOverlayPlan::RowLevel {
                stale_rows,
                segments,
            })
        }
    }

    /// Here we use a full text search as a post-filter. Rows are retained
    /// according to the match query's token operator.
    ///
    /// Only valid (currently) for match queries.
    pub(super) async fn flat_fts_filter(
        &self,
        input: Arc<dyn ExecutionPlan>,
        q: &FullTextSearchQuery,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let fts_query = &q.query;

        match fts_query {
            FtsQuery::Match(match_query) => {
                let column = match_query
                    .column
                    .as_ref()
                    .ok_or(Error::invalid_input(
                        "the column must be specified in the query".to_string(),
                    ))?
                    .clone();
                let document_granularity = match_query.document_granularity.ok_or_else(|| {
                    Error::internal("FTS Match query granularity was not resolved".to_string())
                })?;
                let resolved =
                    resolve_fts_field(self.dataset.schema(), &column, document_granularity)?;
                // The filter walks from the complete root column to the text, so
                // take whatever part of it the input does not carry yet.
                let root_projection = self.dataset.empty_projection().union_column(
                    format_field_path_minimal(&[&resolved.root_column]),
                    OnMissing::Error,
                )?;
                let input = self.take(input, root_projection)?;

                let mut exec = FlatMatchFilterExec::new_with_resolved_field(
                    input,
                    self.dataset.clone(),
                    match_query.clone(),
                    q.params(),
                    resolved,
                );
                if let Some(index_name) = self.fts_index_name() {
                    exec = exec.with_index_name(index_name)?;
                }
                Ok(Arc::new(exec))
            }
            _ => Err(Error::not_supported(
                "Only Match queries are supported currently when using FTS as a post-filter",
            )),
        }
    }

    /// Join FTS candidate scores (`[_rowaddr, (_doc_indices)?, _score]`) with
    /// vector candidates (`vector_input`), sort by BM25 score descending with
    /// explicit vector-order tie-breaking (`_distance ASC`, then `_rowid` or
    /// `_rowaddr` ASC), apply `params.limit`, and project back to the FTS
    /// output schema.
    fn rank_fts_candidates_with_vector_tiebreak(
        &self,
        vector_input: Arc<dyn ExecutionPlan>,
        fts_plan: Arc<dyn ExecutionPlan>,
        params: &FtsSearchParams,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let vector_input = if vector_input.schema().column_with_name(ROW_ADDR).is_none() {
            Arc::new(AddRowAddrExec::try_new(
                vector_input,
                self.dataset.clone(),
                0,
            )?) as Arc<dyn ExecutionPlan>
        } else {
            vector_input
        };
        let vector_schema = vector_input.schema();
        let fts_schema = fts_plan.schema();
        let vector_row_addr = Column::new_with_schema(ROW_ADDR, vector_schema.as_ref())?;
        let fts_row_addr = Column::new_with_schema(ROW_ADDR, fts_schema.as_ref())?;
        let join = Arc::new(HashJoinExec::try_new(
            vector_input,
            fts_plan,
            vec![(Arc::new(vector_row_addr), Arc::new(fts_row_addr))],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNull,
            false,
        )?);

        let left_len = vector_schema.fields().len();
        let fts_score_idx = left_len + fts_schema.index_of(SCORE_COL)?;
        let fts_row_addr_idx = left_len + fts_schema.index_of(ROW_ADDR)?;
        let mut sort_exprs = vec![PhysicalSortExpr {
            expr: Arc::new(Column::new(SCORE_COL, fts_score_idx)),
            options: SortOptions {
                descending: true,
                nulls_first: false,
            },
        }];
        if let Ok(dist_idx) = vector_schema.index_of(DIST_COL) {
            sort_exprs.push(PhysicalSortExpr {
                expr: Arc::new(Column::new(DIST_COL, dist_idx)),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            });
        }
        if let Ok(row_id_idx) = vector_schema.index_of(ROW_ID) {
            sort_exprs.push(PhysicalSortExpr {
                expr: Arc::new(Column::new(ROW_ID, row_id_idx)),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            });
        } else {
            sort_exprs.push(PhysicalSortExpr {
                expr: Arc::new(Column::new(ROW_ADDR, fts_row_addr_idx)),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            });
        }
        let ordering = LexOrdering::new(sort_exprs).expect("non-empty FTS rerank sort ordering");
        let sorted: Arc<dyn ExecutionPlan> = if params.limit == Some(0) {
            zero_candidate_plan(join, ordering)?
        } else {
            let single_partition = Arc::new(RepartitionExec::try_new(
                join,
                Partitioning::RoundRobinBatch(1),
            )?);
            Arc::new(SortExec::new(ordering, single_partition).with_fetch(params.limit))
        };

        let projection_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = fts_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(offset, field)| {
                (
                    Arc::new(Column::new(field.name(), left_len + offset)) as Arc<dyn PhysicalExpr>,
                    field.name().clone(),
                )
            })
            .collect();
        Ok(Arc::new(ProjectionExec::try_new(projection_exprs, sorted)?))
    }

    /// Here we consume all input (as unindexed) and rerank according to BM25 scores
    ///
    /// If there is an index on the column then we still use the index to determine the
    /// tokenizer and inform the BM25 scoring (e.g. avg doc length, token frequency, etc.)
    async fn fts_rerank(
        &self,
        input: Arc<dyn ExecutionPlan>,
        q: &FullTextSearchQuery,
        overlay_domain: MaskDomain,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let fts_query = &q.query;

        match fts_query {
            FtsQuery::Match(match_query) => {
                let column = match_query
                    .column
                    .as_ref()
                    .ok_or(Error::invalid_input(
                        "the column must be specified in the query".to_string(),
                    ))?
                    .clone();
                let document_granularity = match_query.document_granularity.ok_or_else(|| {
                    Error::internal("FTS Match query granularity was not resolved".to_string())
                })?;
                let params = q.params();
                let unbounded_params = params.clone().with_limit(None);
                let index = self
                    .fts_index_metadata(&column, document_granularity)
                    .await?;
                let overlay_plan = self
                    .fts_overlay_plan(&column, document_granularity, self.dataset.fragments())
                    .await?;
                let (preset_segments, force_whole_corpus_flat) = match overlay_plan {
                    // Whole-corpus live flat scan for withdrawn legacy segments
                    // and live row-level text overlays so stale indexed postings
                    // and replacement overlay rows are never double-counted.
                    FtsOverlayPlan::FullScan | FtsOverlayPlan::RowLevel { .. } => (None, true),
                    FtsOverlayPlan::Unchanged(segments) => (segments, false),
                };

                let all_unindexed = match &index {
                    Some(index) if !force_whole_corpus_flat => {
                        self.dataset.unindexed_fragments(&index.name).await?
                    }
                    _ => Vec::new(),
                };
                let all_fragments_unindexed = index.is_some()
                    && !self.dataset.fragments().is_empty()
                    && all_unindexed.len() == self.dataset.fragments().len();

                let input_with_row_addr = if input.schema().column_with_name(ROW_ADDR).is_none() {
                    Arc::new(AddRowAddrExec::try_new(input, self.dataset.clone(), 0)?)
                        as Arc<dyn ExecutionPlan>
                } else {
                    input
                };

                // Vector-prefiltered FTS reranking retains its flat execution
                // semantics regardless of `self.fast_search` (see
                // `Scanner::with_fts_index_name`).
                if force_whole_corpus_flat || all_fragments_unindexed {
                    if self.dataset.fragments().is_empty() {
                        return Ok(Arc::new(EmptyExec::new(fts_schema(
                            document_granularity,
                            FtsIdentityDomain::RowAddr,
                        ))));
                    }
                    let mut shares =
                        SharedRerankInputExec::shares(input_with_row_addr, 2).into_iter();
                    let vector_for_join = shares.next().expect("2 rerank shares");
                    let vector_for_flat = shares.next().expect("2 rerank shares");
                    let all_frags = self.dataset.fragments().to_vec();
                    let flat_plan = self
                        .plan_flat_match_query_with_segments(
                            all_frags,
                            IndexVisibility::from_physical_rows(
                                self.dataset.clone(),
                                HashMap::new(),
                            ),
                            match_query,
                            &unbounded_params,
                            FlatMatchFilter::AtEmission(PreFilterSource::FilteredRowIds(
                                vector_for_flat,
                            )),
                            None,
                            Some(Vec::new()),
                        )
                        .await?;
                    return self.rank_fts_candidates_with_vector_tiebreak(
                        vector_for_join,
                        flat_plan,
                        &params,
                    );
                }

                // Partially indexed table (with no stale text overlays): count
                // every corpus document once across the indexed segments and
                // disjoint unindexed fragments via `SharedFtsScorer`, while
                // restricting both indexed and flat hit emission to the shared
                // vector candidates.
                if index.is_some() && !all_unindexed.is_empty() {
                    if self.dataset.fragments().is_empty() {
                        return Ok(Arc::new(EmptyExec::new(fts_schema(
                            document_granularity,
                            FtsIdentityDomain::RowAddr,
                        ))));
                    }
                    let empty_stale =
                        IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new());
                    let masks = PreFilterMasks::from_visibility(
                        &empty_stale,
                        overlay_domain,
                        self.external_row_mask.clone(),
                    )
                    .await?;
                    let mut shares =
                        SharedRerankInputExec::shares(input_with_row_addr, 3).into_iter();
                    let vector_for_join = shares.next().expect("3 rerank shares");
                    let vector_for_match = shares.next().expect("3 rerank shares");
                    let vector_for_flat = shares.next().expect("3 rerank shares");
                    let shared_scorer = Arc::new(SharedFtsScorer::new());
                    let mut match_exec = match &preset_segments {
                        Some(segments) => {
                            MatchQueryExec::new_with_segments_and_document_granularity(
                                self.dataset.clone(),
                                match_query.clone(),
                                unbounded_params.clone(),
                                PreFilterSource::FilteredRowIds(vector_for_match),
                                segments.clone(),
                                document_granularity,
                            )
                        }
                        None => MatchQueryExec::new_with_document_granularity(
                            self.dataset.clone(),
                            match_query.clone(),
                            unbounded_params.clone(),
                            PreFilterSource::FilteredRowIds(vector_for_match),
                            document_granularity,
                        ),
                    };
                    if let Some(index_name) = self.fts_index_name() {
                        match_exec = match_exec.with_index_name(index_name)?;
                    }
                    match_exec = match_exec
                        .with_shared_scorer(shared_scorer.clone())
                        .with_masks(masks);
                    let match_plan: Arc<dyn ExecutionPlan> = Arc::new(match_exec);
                    let flat_plan = self
                        .plan_flat_match_query_with_segments(
                            all_unindexed,
                            empty_stale,
                            match_query,
                            &unbounded_params,
                            FlatMatchFilter::AtEmission(PreFilterSource::FilteredRowIds(
                                vector_for_flat,
                            )),
                            Some(shared_scorer.clone()),
                            preset_segments,
                        )
                        .await?;
                    let union_plan = UnionExec::try_new(vec![match_plan, flat_plan])?;
                    let coalesced = Arc::new(RepartitionExec::try_new(
                        union_plan,
                        Partitioning::RoundRobinBatch(1),
                    )?);
                    let fts_plan: Arc<dyn ExecutionPlan> =
                        Arc::new(SharedFtsScorerExec::new(coalesced, shared_scorer));
                    return self.rank_fts_candidates_with_vector_tiebreak(
                        vector_for_join,
                        fts_plan,
                        &params,
                    );
                }

                // Fully indexed healthy table (O(k) fast path using exact
                // indexed corpus statistics without double-counting candidates)
                // or unindexed table (no index segments).
                let fully_indexed = index.is_some();
                let mut shares = SharedRerankInputExec::shares(input_with_row_addr, 2).into_iter();
                let vector_for_join = shares.next().expect("2 rerank shares");
                let vector_for_flat = shares.next().expect("2 rerank shares");
                let schema =
                    Arc::new((vector_for_flat.schema()).try_with_column(SCORE_FIELD.clone())?);
                let resolved =
                    resolve_fts_field(self.dataset.schema(), &column, document_granularity)?;
                let scan_column = if resolved.has_lists() {
                    resolved.root_column.clone()
                } else {
                    resolved.canonical_path.clone()
                };
                let document_column = if resolved.has_lists() {
                    VALUE_COLUMN_NAME.to_string()
                } else {
                    resolved.canonical_path.clone()
                };
                let flat_input = if schema.column_with_name(&scan_column).is_none() {
                    let projection = self
                        .dataset
                        .empty_projection()
                        .union_column(&scan_column, OnMissing::Error)?;
                    let flat_input = self.take(vector_for_flat, projection)?;
                    if resolved.has_lists() {
                        flat_input
                    } else {
                        self.ensure_column_alias(flat_input, &document_column)?
                    }
                } else {
                    vector_for_flat
                };
                let flat_input = if resolved.has_lists() {
                    Arc::new(FtsDocumentExec::new(flat_input, resolved)) as Arc<dyn ExecutionPlan>
                } else {
                    flat_input
                };

                let mut exec = match preset_segments {
                    Some(segments) => {
                        FlatMatchQueryExec::new_with_segments_and_document_granularity(
                            self.dataset.clone(),
                            match_query.clone(),
                            unbounded_params,
                            flat_input,
                            segments,
                            document_granularity,
                            document_column,
                        )
                    }
                    None => FlatMatchQueryExec::new_with_document_granularity(
                        self.dataset.clone(),
                        match_query.clone(),
                        unbounded_params,
                        flat_input,
                        document_granularity,
                        document_column,
                    ),
                };
                if let Some(index_name) = self.fts_index_name() {
                    exec = exec.with_index_name(index_name)?;
                }
                if let Some(tokenizer_params) = self.flat_fts_params_for(&column)? {
                    exec = exec.with_tokenizer_params(tokenizer_params.clone());
                }
                if fully_indexed {
                    exec = exec.with_indexed_corpus_scoring_only();
                }
                self.rank_fts_candidates_with_vector_tiebreak(
                    vector_for_join,
                    Arc::new(exec),
                    &params,
                )
            }
            _ => {
                let default_filter = ExprFilterPlan::default();
                let fts_plan = self
                    .fts(&default_filter, q, q.params(), overlay_domain)
                    .await?;

                // An FTS plan identifies its hits by row address, so the vector
                // candidates it re-ranks have to carry one to join on. A vector
                // scan already projecting `_rowaddr` keeps the column it has;
                // otherwise one is derived from its `_rowid` here and dropped
                // again below, so the join is the only thing that sees it.
                let vector_carries_row_addr = input.schema().column_with_name(ROW_ADDR).is_some();
                let input = if vector_carries_row_addr {
                    input
                } else {
                    Arc::new(AddRowAddrExec::try_new(input, self.dataset.clone(), 0)?)
                };
                let vector_row_addr = Column::new_with_schema(ROW_ADDR, input.schema().as_ref())?;
                let fts_row_addr = Column::new_with_schema(ROW_ADDR, fts_plan.schema().as_ref())?;
                let join = HashJoinExec::try_new(
                    input,
                    fts_plan,
                    vec![(Arc::new(vector_row_addr), Arc::new(fts_row_addr))],
                    None,
                    &JoinType::Inner,
                    None,
                    PartitionMode::CollectLeft,
                    NullEquality::NullEqualsNull,
                    false,
                )?;

                let schema = join.schema();
                let mut projection_exprs = Vec::new();
                let mut seen_row_id = false;
                let mut seen_row_addr = false;
                for field in schema.fields() {
                    if field.name() == ROW_ID {
                        if seen_row_id {
                            continue;
                        }
                        seen_row_id = true;
                    }
                    if field.name() == ROW_ADDR {
                        // Both sides joined on it; keep at most the one the
                        // caller asked for, and none if it was only derived.
                        if seen_row_addr || !vector_carries_row_addr {
                            continue;
                        }
                        seen_row_addr = true;
                    }
                    projection_exprs.push((
                        Arc::new(Column::new_with_schema(field.name(), schema.as_ref())?)
                            as Arc<dyn PhysicalExpr>,
                        field.name().clone(),
                    ));
                }

                let projection_exec = ProjectionExec::try_new(projection_exprs, Arc::new(join))?;
                Ok(Arc::new(projection_exec))
            }
        }
    }
}

#[cfg(test)]
pub struct FtsStatsHandleTracker {
    live: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
    opened: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl FtsStatsHandleTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            live: std::sync::atomic::AtomicUsize::new(0),
            peak: std::sync::atomic::AtomicUsize::new(0),
            opened: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub fn live(&self) -> usize {
        self.live.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn peak(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn opened(&self) -> usize {
        self.opened.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn on_open(&self) {
        self.opened
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let current = self.live.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        self.peak
            .fetch_max(current, std::sync::atomic::Ordering::SeqCst);
    }

    fn on_drop(&self) {
        self.live.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
tokio::task_local! {
    pub static FTS_STATS_LIVE_HANDLE_TRACKER: Arc<FtsStatsHandleTracker>;
    pub static FTS_STATS_OPEN_MEMORY_BUDGET_OVERRIDE: usize;
}

fn fts_stats_open_memory_budget_bytes(segments: &[IndexMetadata]) -> usize {
    #[cfg(test)]
    if let Ok(override_bytes) = FTS_STATS_OPEN_MEMORY_BUDGET_OVERRIDE.try_with(|bytes| *bytes) {
        return override_bytes;
    }
    let estimated_total = segments.iter().fold(0usize, |acc, segment| {
        acc.saturating_add(estimated_fts_stats_segment_bytes(segment))
    });
    if estimated_total <= MIN_CGROUP_FTS_STATS_OPEN_MEMORY_BUDGET_BYTES {
        return MIN_CGROUP_FTS_STATS_OPEN_MEMORY_BUDGET_BYTES;
    }
    fts_stats_open_memory_budget_for_cgroup(lance_core::memory::cgroup_memory_limit_bytes())
}

#[cfg(test)]
struct TrackedFtsHandleGuard(Option<Arc<FtsStatsHandleTracker>>);

#[cfg(test)]
impl TrackedFtsHandleGuard {
    fn enter() -> Self {
        let tracker = FTS_STATS_LIVE_HANDLE_TRACKER.try_with(Arc::clone).ok();
        if let Some(tracker) = &tracker {
            tracker.on_open();
        }
        Self(tracker)
    }
}

#[cfg(test)]
impl Drop for TrackedFtsHandleGuard {
    fn drop(&mut self) {
        if let Some(tracker) = &self.0 {
            tracker.on_drop();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use arrow::datatypes::{Float32Type, Int32Type};
    use arrow_array::RecordBatchIterator;
    use arrow_array::cast::AsArray;
    use futures::TryStreamExt;
    use lance_core::utils::address::RowAddress;
    use lance_index::IndexType;
    use lance_index::scalar::InvertedIndexParams;
    use lance_index::scalar::inverted::query::{
        BooleanQuery, BoostQuery, FtsQuery, MatchQuery, MultiMatchQuery, Occur, PhraseQuery,
    };

    use super::*;
    use crate::dataset::WriteParams;
    use crate::dataset::scanner::{MetadataRequest, PageRequest};
    use crate::index::DatasetIndexExt;
    use crate::io::exec::fts::search_after::{
        last_indexed_search_after_stats_for_column, reset_indexed_search_after_stats_for_column,
    };

    #[tokio::test]
    async fn test_fts_overlay_and_external_mask_domains() {
        let batch = arrow_array::record_batch!(("text", Utf8, ["a", "b", "c", "d"])).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let stale = IndexVisibility::from_physical_rows(
            Arc::new(dataset),
            HashMap::from([(1, RoaringBitmap::from_iter([0]))]),
        );
        let external = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([2])));
        let native = FtsPlanContext {
            filter_plan: &ExprFilterPlan::default(),
            overlay_domain: MaskDomain::RowAddress,
            external_mask: Some(&external),
        };
        let masks = native.masks(&stale).await.unwrap();
        let block = masks.overlay_block.unwrap();
        assert_eq!(block.domain, MaskDomain::RowAddress);
        let address = RowAddress::new_from_parts(1, 0).into();
        assert!(!block.mask.selected(address));
        assert!(block.mask.selected(2));
        let candidates = masks.external_mask.unwrap();
        assert_eq!(candidates.domain, MaskDomain::RowId);
        assert!(Arc::ptr_eq(&candidates.mask, &external));

        let exported = FtsPlanContext {
            overlay_domain: MaskDomain::RowId,
            ..native
        };
        let masks = exported.masks(&stale).await.unwrap();
        let block = masks.row_id_overlay_block().unwrap();
        assert!(!block.selected(2));
        assert!(block.selected(address));
    }

    #[test]
    fn test_page_search_limit_rejects_overflow() {
        let error = page_search_limit(Some(i64::MAX), Some(1)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("limit"));
        assert!(message.contains(&i64::MAX.to_string()));
        assert!(message.contains("offset"));
        assert!(message.contains("out of range"));

        assert_eq!(page_search_limit(Some(2), Some(1)).unwrap(), Some(3));
        assert_eq!(page_search_limit(Some(2), None).unwrap(), Some(2));
        assert_eq!(page_search_limit(None, Some(1)).unwrap(), None);
        assert_eq!(page_search_limit(None, None).unwrap(), None);
    }

    #[test]
    fn test_fts_query_contract_rejects_invalid_values() {
        let negative_match = FtsQuery::Match(MatchQuery::new("hello".to_string()).with_boost(-1.0));
        let error = validate_fts_query_contract(&negative_match).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("finite and non-negative"));

        let empty_boolean = FtsQuery::Boolean(BooleanQuery::new(Vec::<(Occur, FtsQuery)>::new()));
        let error = validate_fts_query_contract(&empty_boolean).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("at least one should/must query"));

        let infinite_boost = FtsQuery::Boost(BoostQuery::new(
            MatchQuery::new("hello".to_string()).into(),
            MatchQuery::new("world".to_string()).into(),
            Some(f32::INFINITY),
        ));
        let error = validate_fts_query_contract(&infinite_boost).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("BoostQuery negative_boost"));
    }

    #[test]
    fn test_query_local_residual_row_bound() {
        let fragment_with_rows = |id, physical_rows| {
            let mut fragment = Fragment::new(id);
            fragment.physical_rows = physical_rows;
            fragment
        };

        assert!(has_bounded_query_local_residual_rows(&[
            fragment_with_rows(0, Some(40_000)),
            fragment_with_rows(1, Some(60_000)),
        ]));
        assert!(!has_bounded_query_local_residual_rows(&[
            fragment_with_rows(0, Some(40_000)),
            fragment_with_rows(1, Some(60_001)),
        ]));
        assert!(!has_bounded_query_local_residual_rows(&[
            fragment_with_rows(0, Some(1)),
            fragment_with_rows(1, None),
        ]));
    }

    #[test]
    fn test_normalize_fts_zero_boosts_recurses_and_preserves_nonzero_values() {
        fn boost_bits(query: &FtsQuery) -> Vec<u32> {
            match query {
                FtsQuery::Match(query) => vec![query.boost.to_bits()],
                FtsQuery::Phrase(_) | FtsQuery::CombinedFields(_) => Vec::new(),
                FtsQuery::Boost(query) => std::iter::once(query.negative_boost.to_bits())
                    .chain(boost_bits(&query.positive))
                    .chain(boost_bits(&query.negative))
                    .collect(),
                FtsQuery::MultiMatch(query) => query
                    .match_queries
                    .iter()
                    .map(|query| query.boost.to_bits())
                    .collect(),
                FtsQuery::Boolean(query) => query
                    .should
                    .iter()
                    .chain(&query.must)
                    .chain(&query.must_not)
                    .flat_map(boost_bits)
                    .collect(),
            }
        }

        let match_query =
            |terms: &str, boost| MatchQuery::new(terms.to_string()).with_boost(boost).into();
        let multi_match = MultiMatchQuery::try_new(
            "needle".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap()
        .try_with_boosts(vec![-0.0, 2.5])
        .unwrap();
        let negative = BooleanQuery::new([
            (Occur::Should, multi_match.into()),
            (Occur::Must, match_query("required", 3.5)),
            (Occur::MustNot, match_query("blocked", -0.0)),
        ]);
        let boost = BoostQuery::new(match_query("positive", -0.0), negative.into(), Some(-0.0));
        let mut query: FtsQuery = BooleanQuery::new([
            (Occur::Should, match_query("outer", -0.0)),
            (Occur::Must, boost.into()),
            (Occur::MustNot, match_query("unchanged", 4.5)),
        ])
        .into();

        let nz = (-0.0_f32).to_bits();
        let pz = 0.0_f32.to_bits();
        let b2 = 2.5_f32.to_bits();
        let b3 = 3.5_f32.to_bits();
        let b4 = 4.5_f32.to_bits();
        assert_eq!(boost_bits(&query), vec![nz, nz, nz, nz, b2, b3, nz, b4]);
        normalize_fts_zero_boosts(&mut query);
        assert_eq!(boost_bits(&query), vec![pz, pz, pz, pz, b2, b3, pz, b4]);
    }

    #[test]
    fn test_compound_scorer_shape_supports_cross_column_boolean_queries() {
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Should,
                MatchQuery::new("alpha".to_string())
                    .with_column(Some("title".to_string()))
                    .into(),
            ),
            (
                Occur::Must,
                MatchQuery::new("beta".to_string())
                    .with_column(Some("body".to_string()))
                    .into(),
            ),
            (
                Occur::MustNot,
                MatchQuery::new("gamma".to_string())
                    .with_column(Some("summary".to_string()))
                    .into(),
            ),
        ]));

        assert!(supports_compound_scorer(&query));
        assert_eq!(
            collect_fts_columns_in_order(&query),
            ["title", "body", "summary"]
        );
    }

    #[test]
    fn test_compound_scorer_leaves_top_level_cross_column_multi_match_on_existing_path() {
        let single_column = FtsQuery::MultiMatch(
            MultiMatchQuery::try_new("alpha".to_string(), vec!["title".to_string()]).unwrap(),
        );
        let cross_column = FtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "alpha".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        );

        assert!(supports_compound_scorer(&single_column));
        assert!(!supports_compound_scorer(&cross_column));
    }

    #[test]
    fn test_collect_phrase_columns_traverses_prohibited_subtrees() {
        let phrase =
            PhraseQuery::new("exact phrase".to_string()).with_column(Some("body".to_string()));
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Must,
                MatchQuery::new("alpha".to_string())
                    .with_column(Some("title".to_string()))
                    .into(),
            ),
            (Occur::MustNot, phrase.into()),
        ]));
        let mut columns = HashSet::new();

        collect_phrase_columns(&query, &mut columns);

        assert_eq!(columns, HashSet::from(["body".to_string()]));
    }

    #[test]
    fn test_normalize_fts_query_unwraps_and_flattens_preserving_semantics() {
        let m = |terms: &str| {
            FtsQuery::Match(
                MatchQuery::new(terms.to_string()).with_column(Some("text".to_string())),
            )
        };
        let phrase = FtsQuery::Phrase(
            PhraseQuery::new("alpha beta".to_string()).with_column(Some("text".to_string())),
        );

        // 1. Single-clause Boolean (must / should / nested) unwraps to bare Match / Phrase.
        let mut single_must = FtsQuery::Boolean(BooleanQuery::new([(Occur::Must, m("alpha"))]));
        normalize_fts_query(&mut single_must);
        assert_eq!(single_must, m("alpha"));
        assert!(!supports_compound_scorer(&single_must));

        let mut single_should_phrase =
            FtsQuery::Boolean(BooleanQuery::new([(Occur::Should, phrase.clone())]));
        normalize_fts_query(&mut single_should_phrase);
        assert_eq!(single_should_phrase, phrase);
        assert!(!supports_compound_scorer(&single_should_phrase));

        let mut deep_single = FtsQuery::Boolean(BooleanQuery::new([(
            Occur::Must,
            FtsQuery::Boolean(BooleanQuery::new([(Occur::Should, m("alpha"))])),
        )]));
        normalize_fts_query(&mut deep_single);
        assert_eq!(deep_single, m("alpha"));

        // 2. Left-associative same-polarity nested Boolean flattens recursively,
        //    whereas right-nested `a + (b + c)` stays nested for 0-ULP f32 exactness.
        let mut left_nested_must = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Must,
                FtsQuery::Boolean(BooleanQuery::new([
                    (
                        Occur::Must,
                        FtsQuery::Boolean(BooleanQuery::new([
                            (Occur::Must, m("alpha")),
                            (Occur::Must, m("beta")),
                        ])),
                    ),
                    (Occur::Must, m("gamma")),
                ])),
            ),
            (Occur::Must, m("delta")),
        ]));
        normalize_fts_query(&mut left_nested_must);
        assert_eq!(
            left_nested_must,
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, m("alpha")),
                (Occur::Must, m("beta")),
                (Occur::Must, m("gamma")),
                (Occur::Must, m("delta")),
            ]))
        );
        assert!(supports_compound_scorer(&left_nested_must));

        let right_nested_should_orig = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Should, m("alpha")),
            (
                Occur::Should,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Should, m("beta")),
                    (Occur::Should, m("gamma")),
                ])),
            ),
        ]));
        let mut right_nested_should = right_nested_should_orig.clone();
        normalize_fts_query(&mut right_nested_should);
        assert_eq!(right_nested_should, right_nested_should_orig);

        let mut left_nested_should = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Should,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Should, m("alpha")),
                    (Occur::Should, m("beta")),
                ])),
            ),
            (Occur::Should, m("gamma")),
        ]));
        normalize_fts_query(&mut left_nested_should);
        assert_eq!(
            left_nested_should,
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Should, m("alpha")),
                (Occur::Should, m("beta")),
                (Occur::Should, m("gamma")),
            ]))
        );

        // 3. Pure-should inside must_not flattens (`NOT (A OR B) == NOT A AND NOT B`).
        let mut nested_must_not = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, m("alpha")),
            (
                Occur::MustNot,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Should, m("bad1")),
                    (Occur::Should, m("bad2")),
                ])),
            ),
        ]));
        normalize_fts_query(&mut nested_must_not);
        assert_eq!(
            nested_must_not,
            FtsQuery::Boolean(BooleanQuery::new([
                (Occur::Must, m("alpha")),
                (Occur::MustNot, m("bad1")),
                (Occur::MustNot, m("bad2")),
            ]))
        );

        // 4. Semantic boundaries that MUST NOT be collapsed:
        //    - must_not prevents unwrapping
        let with_must_not_orig = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, m("alpha")),
            (Occur::MustNot, m("blocked")),
        ]));
        let mut with_must_not = with_must_not_orig.clone();
        normalize_fts_query(&mut with_must_not);
        assert_eq!(with_must_not, with_must_not_orig);

        //    - opposite polarity nested Boolean (e.g. `(a OR b) AND c`) MUST NOT flatten
        let opposite_orig = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Must,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Should, m("alpha")),
                    (Occur::Should, m("beta")),
                ])),
            ),
            (Occur::Must, m("gamma")),
        ]));
        let mut opposite = opposite_orig.clone();
        normalize_fts_query(&mut opposite);
        assert_eq!(opposite, opposite_orig);

        //    - inner must_not prevents flattening into outer must
        let inner_must_not_orig = FtsQuery::Boolean(BooleanQuery::new([
            (Occur::Must, m("alpha")),
            (
                Occur::Must,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Must, m("beta")),
                    (Occur::MustNot, m("blocked")),
                ])),
            ),
        ]));
        let mut inner_must_not = inner_must_not_orig.clone();
        normalize_fts_query(&mut inner_must_not);
        assert_eq!(inner_must_not, inner_must_not_orig);

        //    - zero-boost Match stays inside Boolean so ScaleScorer(0.0) keeps exact tie-breaking
        let zero_boost_orig = FtsQuery::Boolean(BooleanQuery::new([(
            Occur::Must,
            FtsQuery::Match(
                MatchQuery::new("alpha".to_string())
                    .with_column(Some("text".to_string()))
                    .with_boost(0.0),
            ),
        )]));
        let mut zero_boost = zero_boost_orig.clone();
        normalize_fts_query(&mut zero_boost);
        assert_eq!(zero_boost, zero_boost_orig);

        //    - cross-column MultiMatch wrapped in Boolean stays wrapped for CrossColumnCompoundFtsScorer
        let cross_mm_orig = FtsQuery::Boolean(BooleanQuery::new([(
            Occur::Must,
            FtsQuery::MultiMatch(
                MultiMatchQuery::try_new(
                    "alpha".to_string(),
                    vec!["title".to_string(), "body".to_string()],
                )
                .unwrap(),
            ),
        )]));
        let mut cross_mm = cross_mm_orig.clone();
        normalize_fts_query(&mut cross_mm);
        assert_eq!(cross_mm, cross_mm_orig);
        assert!(supports_compound_scorer(&cross_mm));

        //    - Boost unwraps outer redundant Boolean and normalizes its positive/negative children
        let mut wrapped_boost = FtsQuery::Boolean(BooleanQuery::new([(
            Occur::Must,
            FtsQuery::Boost(BoostQuery::new(
                FtsQuery::Boolean(BooleanQuery::new([(Occur::Must, m("alpha"))])),
                FtsQuery::Boolean(BooleanQuery::new([(Occur::Should, m("penalty"))])),
                Some(0.5),
            )),
        )]));
        normalize_fts_query(&mut wrapped_boost);
        assert_eq!(
            wrapped_boost,
            FtsQuery::Boost(BoostQuery::new(m("alpha"), m("penalty"), Some(0.5)))
        );

        //    - CombinedFields unwraps outer redundant Boolean (stays off compound scorer)
        let cf = FtsQuery::CombinedFields(
            CombinedFieldsQuery::try_new(
                "alpha".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        );
        let mut wrapped_cf = FtsQuery::Boolean(BooleanQuery::new([(Occur::Must, cf.clone())]));
        normalize_fts_query(&mut wrapped_cf);
        assert_eq!(wrapped_cf, cf);
        assert!(!supports_compound_scorer(&wrapped_cf));

        //    - Invalid empty Boolean is never silently dropped
        let empty_orig = FtsQuery::Boolean(BooleanQuery::new(Vec::<(Occur, FtsQuery)>::new()));
        let mut empty = empty_orig.clone();
        normalize_fts_query(&mut empty);
        assert_eq!(empty, empty_orig);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_minimum_should_match_root_boolean(
        #[values(false, true)] partial_index: bool,
        #[values(false, true)] required: bool,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "body",
                Utf8,
                vec![
                    "headphones wireless bluetooth",
                    "headphones wireless noise cancelling",
                    "headphones bluetooth travel",
                    "headphones noise cancelling travel",
                    "headphones wireless noise cancelling used",
                    "speaker wireless travel",
                    "headphones bluetooth noise cancelling travel",
                    "headphones headphones headphones",
                ]
            ),
            ("category", Int32, [1, 1, 1, 1, 1, 1, 2, 1])
        )
        .unwrap();

        let initial = if partial_index {
            batch.slice(0, 5)
        } else {
            batch.clone()
        };
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(initial)], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(true)
                .stem(false)
                .remove_stop_words(false),
            false,
        )
        .await
        .unwrap();
        if partial_index {
            ds.append(
                RecordBatchIterator::new([Ok(batch.slice(5, 3))], batch.schema()),
                None,
            )
            .await
            .unwrap();
        }
        let leaf = |text: &str| {
            FtsQuery::Match(MatchQuery::new(text.into()).with_column(Some("body".into())))
        };
        let either = BooleanQuery::new([
            (Occur::Should, leaf("wireless")),
            (Occur::Should, leaf("bluetooth")),
        ]);
        let mut root = BooleanQuery::new([
            (Occur::Should, either.into()),
            (
                Occur::Should,
                PhraseQuery::new("noise cancelling".into())
                    .with_column(Some("body".into()))
                    .into(),
            ),
            (
                Occur::Should,
                MatchQuery::new("travel".into())
                    .with_column(Some("body".into()))
                    .with_boost(0.0)
                    .into(),
            ),
            (Occur::MustNot, leaf("used")),
        ]);
        if required {
            root = root.with_must(leaf("headphones"));
        }
        let query = FullTextSearchQuery::new_query(root.into());
        // Unbounded ordinary Boolean results provide the expected scores, while
        // the fixture independently specifies which documents match two clauses.
        // In particular, row 0 matches both terms in the nested OR but only one
        // immediate root clause, rows 2/3 match a zero-score clause, and row 4
        // is prohibited. Row 6 passes lexical membership but not the prefilter.
        let eligible: &[i32] = if required { &[1, 2, 3] } else { &[1, 2, 3, 5] };
        let mut normal = ds.scan();
        normal
            .full_text_search(query.clone())
            .unwrap()
            .project(&["id", SCORE_COL])
            .unwrap()
            .prefilter(true)
            .filter("category = 1")
            .unwrap();
        let normal_results = normal.try_into_batch().await.unwrap();
        let rows = |result: &arrow_array::RecordBatch| {
            result["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .zip(
                    result[SCORE_COL]
                        .as_primitive::<Float32Type>()
                        .values()
                        .iter()
                        .copied(),
                )
                .collect::<Vec<_>>()
        };
        let expected = rows(&normal_results)
            .into_iter()
            .filter(|(id, _)| eligible.contains(id))
            .collect::<Vec<_>>();
        assert_eq!(expected.len(), eligible.len());
        let mut constrained = normal.clone();
        constrained.with_minimum_should_match(Some(2));
        assert!(
            constrained
                .explain_plan(false)
                .await
                .unwrap()
                .contains("MinimumShouldMatch")
        );
        let actual = rows(&constrained.try_into_batch().await.unwrap());
        assert_eq!(actual.len(), expected.len());
        for ((actual_id, actual_score), (expected_id, expected_score)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(actual_id, expected_id);
            assert!((actual_score - expected_score).abs() < 1e-5);
        }
        constrained.limit(Some(2), None).unwrap();
        assert_eq!(
            rows(&constrained.try_into_batch().await.unwrap()),
            actual[..2]
        );
        // An explicit default-equivalent threshold leaves existing scores and
        // plans unchanged, rather than introducing a new execution path.
        normal.with_minimum_should_match(Some(usize::from(!required)));
        assert_eq!(
            rows(&normal.try_into_batch().await.unwrap()),
            rows(&normal_results)
        );
    }

    /// `MinimumShouldMatchExec` prunes a document once its current vote count
    /// plus every clause it hasn't been checked against yet still falls short
    /// of `minimum`. With only three immediate SHOULD clauses the prior test
    /// never exercises that path: pruning only has somewhere to act once a
    /// document's achievable upper bound can actually drop below `minimum`
    /// partway through, which needs more clauses than votes required. Six
    /// clauses with `minimum = 3` gives every row a mix of how early its fate
    /// is decided: rows that can never reach three votes, rows that clear it
    /// immediately, and rows that only clear it on the final clause.
    #[tokio::test]
    async fn test_minimum_should_match_prunes_documents_across_many_clauses() {
        let terms = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
        // Term counts per row: 1, 2, 3, 4, 5, 2, 1, 6.
        let bodies = [
            "alpha",
            "alpha beta",
            "alpha beta gamma",
            "alpha beta gamma delta",
            "beta gamma delta epsilon zeta",
            "gamma delta",
            "epsilon",
            "alpha beta gamma delta epsilon zeta",
        ];
        let batch = arrow_array::record_batch!(
            ("id", Int32, (0..bodies.len() as i32).collect::<Vec<_>>()),
            ("body", Utf8, bodies.to_vec())
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(false)
                .stem(false)
                .remove_stop_words(false),
            false,
        )
        .await
        .unwrap();

        let root = BooleanQuery::new(
            terms
                .iter()
                .map(|term| {
                    (
                        Occur::Should,
                        FtsQuery::Match(
                            MatchQuery::new((*term).into()).with_column(Some("body".into())),
                        ),
                    )
                })
                .collect::<Vec<_>>(),
        );
        let query = FullTextSearchQuery::new_query(root.into());
        // Rows with at least 3 of the 6 terms: 2 (3), 3 (4), 4 (5), 7 (6).
        let eligible: &[i32] = &[2, 3, 4, 7];

        let mut normal = ds.scan();
        normal
            .full_text_search(query.clone())
            .unwrap()
            .project(&["id", SCORE_COL])
            .unwrap();
        let normal_results = normal.try_into_batch().await.unwrap();
        let rows = |result: &arrow_array::RecordBatch| {
            result["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .zip(
                    result[SCORE_COL]
                        .as_primitive::<Float32Type>()
                        .values()
                        .iter()
                        .copied(),
                )
                .collect::<Vec<_>>()
        };
        let expected = rows(&normal_results)
            .into_iter()
            .filter(|(id, _)| eligible.contains(id))
            .collect::<Vec<_>>();
        assert_eq!(expected.len(), eligible.len());

        let mut constrained = normal.clone();
        constrained.with_minimum_should_match(Some(3));
        assert!(
            constrained
                .explain_plan(false)
                .await
                .unwrap()
                .contains("MinimumShouldMatch")
        );
        let actual = rows(&constrained.try_into_batch().await.unwrap());
        assert_eq!(actual.len(), expected.len());
        for ((actual_id, actual_score), (expected_id, expected_score)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(actual_id, expected_id);
            assert!((actual_score - expected_score).abs() < 1e-5);
        }
    }

    #[tokio::test]
    async fn test_planner_normalizes_boolean_plans_and_search_after_pages() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
            1_700_000_000,
        ));
        const COL: &str = "norm_plan_text";
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "norm_plan_text",
                Utf8,
                [
                    "alpha beta gamma",
                    "alpha beta beta gamma",
                    "alpha gamma",
                    "beta gamma",
                    "alpha beta",
                    "alpha",
                    "beta",
                    "gamma"
                ]
            )
        )
        .unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &[COL],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default()
                    .with_position(true)
                    .stem(false)
                    .remove_stop_words(false),
                false,
            )
            .await
            .unwrap();

        let leaf = |terms: &str| {
            FtsQuery::Match(MatchQuery::new(terms.to_string()).with_column(Some(COL.to_string())))
        };

        // 1. Single-clause Boolean unwraps and plans as MatchQueryExec (not CompoundFtsScorer).
        let single_match_bool =
            FtsQuery::Boolean(BooleanQuery::new([(Occur::Must, leaf("alpha"))]));
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(single_match_bool.clone()))
            .unwrap()
            .limit(Some(4), None)
            .unwrap();
        let single_plan = scanner.explain_plan(false).await.unwrap();
        assert!(
            single_plan.contains("MatchQuery:"),
            "single-clause Boolean must plan as MatchQueryExec:\n{single_plan}"
        );
        assert!(
            !single_plan.contains("CompoundFtsScorer"),
            "single-clause Boolean must not plan as CompoundFtsScorer:\n{single_plan}"
        );

        // 2. Single-clause Boolean wrapping Phrase plans as PhraseQueryExec.
        let single_phrase_bool = FtsQuery::Boolean(BooleanQuery::new([(
            Occur::Should,
            FtsQuery::Phrase(
                PhraseQuery::new("alpha beta".to_string()).with_column(Some(COL.to_string())),
            ),
        )]));
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(single_phrase_bool))
            .unwrap()
            .limit(Some(4), None)
            .unwrap();
        let phrase_plan = scanner.explain_plan(false).await.unwrap();
        assert!(
            phrase_plan.contains("PhraseQuery:"),
            "single-clause Boolean wrapping Phrase must plan as PhraseQueryExec:\n{phrase_plan}"
        );
        assert!(
            !phrase_plan.contains("CompoundFtsScorer"),
            "single-clause Phrase Boolean must not plan as CompoundFtsScorer:\n{phrase_plan}"
        );

        // 3. Nested same-polarity Boolean flattens cleanly and returns bit-exact results
        //    identical to bare MatchQuery("alpha beta gamma", And).
        let nested_must = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Must,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Must, leaf("alpha")),
                    (Occur::Must, leaf("beta")),
                ])),
            ),
            (Occur::Must, leaf("gamma")),
        ]));
        let bare_and = FtsQuery::Match(
            MatchQuery::new("alpha beta gamma".to_string())
                .with_column(Some(COL.to_string()))
                .with_operator(Operator::And),
        );
        let run_ids_scores = |q: FtsQuery| {
            let dataset = dataset.clone();
            async move {
                let mut scanner = dataset.scan();
                scanner
                    .project(&["id"])
                    .unwrap()
                    .full_text_search(FullTextSearchQuery::new_query(q))
                    .unwrap()
                    .limit(Some(5), None)
                    .unwrap();
                let batch = scanner.try_into_batch().await.unwrap();
                let ids = batch["id"].as_primitive::<Int32Type>().values();
                let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
                ids.iter()
                    .copied()
                    .zip(scores.iter().map(|s| s.to_bits()))
                    .collect::<Vec<_>>()
            }
        };
        assert_eq!(
            run_ids_scores(nested_must).await,
            run_ids_scores(bare_and).await
        );

        // 4. Cursor pagination (`search_after`) works identically on single-clause Boolean
        //    (Path 3A: direct `bm25_search_prepared_after`) and multi-clause Boolean (Path 3B).
        for (expect_indexed_path, query) in [
            (true, single_match_bool),
            (
                false,
                FtsQuery::Boolean(BooleanQuery::new([
                    (Occur::Should, leaf("alpha")),
                    (Occur::Should, leaf("beta")),
                ])),
            ),
        ] {
            reset_indexed_search_after_stats_for_column(COL);
            let expected = {
                let mut scanner = dataset.scan();
                scanner
                    .project(&["id"])
                    .unwrap()
                    .with_row_address()
                    .full_text_search(FullTextSearchQuery::new_query(query.clone()))
                    .unwrap();
                let batch = scanner.try_into_batch().await.unwrap();
                let ids = batch["id"].as_primitive::<Int32Type>().values();
                let addrs = batch[ROW_ADDR]
                    .as_primitive::<arrow::datatypes::UInt64Type>()
                    .values();
                let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
                let mut rows: Vec<(i32, u64, u32)> = ids
                    .iter()
                    .copied()
                    .zip(addrs.iter().copied())
                    .zip(scores.iter().map(|s| s.to_bits()))
                    .map(|((id, addr), bits)| (id, addr, bits))
                    .collect();
                rows.sort_unstable_by(|left, right| {
                    f32::from_bits(right.2)
                        .total_cmp(&f32::from_bits(left.2))
                        .then_with(|| left.1.cmp(&right.1))
                });
                rows
            };
            let mut paged = Vec::new();
            let mut token: Option<String> = None;
            loop {
                let mut scanner = dataset.scan();
                scanner
                    .project(&["id"])
                    .unwrap()
                    .with_row_address()
                    .full_text_search(FullTextSearchQuery::new_query(query.clone()))
                    .unwrap();
                let mut req = PageRequest::new(NonZeroUsize::new(2).unwrap());
                if let Some(tok) = token.take() {
                    req = req.with_page_token(tok);
                }
                scanner.paginate(req);
                let mut stream = scanner
                    .try_into_stream_with_metadata(MetadataRequest::new())
                    .await
                    .unwrap();
                while let Some(batch) = stream.try_next().await.unwrap() {
                    let ids = batch["id"].as_primitive::<Int32Type>().values();
                    let addrs = batch[ROW_ADDR]
                        .as_primitive::<arrow::datatypes::UInt64Type>()
                        .values();
                    let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
                    paged.extend(
                        ids.iter()
                            .copied()
                            .zip(addrs.iter().copied())
                            .zip(scores.iter().map(|s| s.to_bits()))
                            .map(|((id, addr), bits)| (id, addr, bits)),
                    );
                }
                token = stream.metadata().unwrap().next_page_token.clone();
                if token.is_none() {
                    break;
                }
            }
            assert_eq!(paged, expected);
            let (indexed_limit, _) = last_indexed_search_after_stats_for_column(COL);
            assert_eq!(
                indexed_limit > 0,
                expect_indexed_path,
                "single-clause Boolean should route through indexed Path 3A search-after"
            );
        }
    }

    #[tokio::test]
    async fn test_single_clause_boolean_preserves_bm25_stats_and_cursor_on_partial_coverage() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
            1_700_000_000,
        ));
        const COL: &str = "partial_cov_text";
        let indexed_batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1]),
            ("partial_cov_text", Utf8, ["alpha", "alpha"])
        )
        .unwrap();
        let schema = indexed_batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![indexed_batch].into_iter().map(Ok), schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &[COL],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default()
                    .with_position(true)
                    .stem(false)
                    .remove_stop_words(false),
                false,
            )
            .await
            .unwrap();

        // Append 1 unindexed row ("beta") so the table has partial FTS index coverage:
        // indexed-only stats have N=2, df("alpha")=2 -> idf = ln(1 + 0.5/2.5) ~= 0.1823,
        // whereas corpus-aware SharedFtsScorer would have N=3, df=2 -> idf = ln(1 + 1.5/2.5) ~= 0.4700.
        let unindexed_batch =
            arrow_array::record_batch!(("id", Int32, [2]), ("partial_cov_text", Utf8, ["beta"]))
                .unwrap();
        let unindexed_schema = unindexed_batch.schema();
        dataset
            .append(
                RecordBatchIterator::new(
                    vec![unindexed_batch].into_iter().map(Ok),
                    unindexed_schema,
                ),
                None,
            )
            .await
            .unwrap();

        let single_bool = FtsQuery::Boolean(BooleanQuery::new([(
            Occur::Must,
            FtsQuery::Match(
                MatchQuery::new("alpha".to_string()).with_column(Some(COL.to_string())),
            ),
        )]));

        // 1. Bounded scan must NOT jump to SharedFtsScorer (keeps pre-PR indexed-only BM25 score).
        let mut bounded_scanner = dataset.scan();
        bounded_scanner
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(single_bool.clone()))
            .unwrap()
            .limit(Some(2), None)
            .unwrap();
        let bounded_plan = bounded_scanner.explain_plan(false).await.unwrap();
        assert!(
            !bounded_plan.contains("SharedFtsScorer"),
            "single-clause Boolean on partial coverage must not switch into SharedFtsScorer:\n{bounded_plan}"
        );
        let bounded_batch = bounded_scanner.try_into_batch().await.unwrap();
        let bounded_ids = bounded_batch["id"].as_primitive::<Int32Type>().values();
        let bounded_scores = bounded_batch[SCORE_COL]
            .as_primitive::<Float32Type>()
            .values();
        assert_eq!(bounded_ids, &[0, 1]);
        let expected_idf = (1.0_f32 + (2.0 - 2.0 + 0.5) / (2.0 + 0.5)).ln();
        for &score in bounded_scores {
            assert!(
                (score - expected_idf).abs() < 1e-4,
                "expected indexed-only BM25 score ~{expected_idf}, got {score} (must not jump to corpus-aware ~0.47)"
            );
        }

        // 2. Unbounded scan and `search_after` pagination (page_size=1) must stay on Path 3B,
        //    keep the exact same bit-for-bit scores, and deliver both rows with no skips/duplicates.
        reset_indexed_search_after_stats_for_column(COL);
        let mut paged_ids = Vec::new();
        let mut paged_score_bits = Vec::new();
        let mut token: Option<String> = None;
        loop {
            let mut scanner = dataset.scan();
            scanner
                .project(&["id"])
                .unwrap()
                .full_text_search(FullTextSearchQuery::new_query(single_bool.clone()))
                .unwrap();
            let mut req = PageRequest::new(NonZeroUsize::new(1).unwrap());
            if let Some(tok) = token.take() {
                req = req.with_page_token(tok);
            }
            scanner.paginate(req);
            let mut stream = scanner
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            while let Some(batch) = stream.try_next().await.unwrap() {
                paged_ids.extend_from_slice(batch["id"].as_primitive::<Int32Type>().values());
                paged_score_bits.extend(
                    batch[SCORE_COL]
                        .as_primitive::<Float32Type>()
                        .values()
                        .iter()
                        .map(|s| s.to_bits()),
                );
            }
            token = stream.metadata().unwrap().next_page_token.clone();
            if token.is_none() {
                break;
            }
        }
        assert_eq!(paged_ids, vec![0, 1]);
        assert_eq!(
            paged_score_bits,
            bounded_scores
                .iter()
                .map(|s| s.to_bits())
                .collect::<Vec<_>>()
        );
        let (indexed_limit, _) = last_indexed_search_after_stats_for_column(COL);
        assert_eq!(
            indexed_limit, 0,
            "single-clause Boolean on partial coverage must stay off Path 3A mixed SharedFtsScorer"
        );
    }
}
