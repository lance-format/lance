// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Full-text search planner for LSM scanner (local scoring).
//!
//! Builds an execution plan that scores an FTS query across the base
//! table, SSTable generations, and the active/frozen-undrained
//! in-memory memtables, returning rows ordered by BM25 `_score` DESC.
//!
//! # Scoring
//!
//! Each source scores with its own corpus statistics (local BM25), and
//! the coordinator unions the per-source plans and merges by `_score`
//! (per-partition top-k sort + sort-preserving merge). Each source ranks
//! its own hits exactly. Scores across sources are only approximately
//! comparable because their corpus statistics differ.
//! This mirrors the default
//! `query_then_fetch` trade-off of distributed search systems.
//!
//! A globally-consistent scoring mode (aggregate corpus statistics
//! across sources, then rescore) is a deliberate follow-up: the
//! benchmark in this PR shows it carries a real latency penalty, so the
//! local path lands first and the global option is optimized separately.
//!
//! A row superseded by a newer generation is filtered by primary key before
//! the global top-k. A bounded search widens a source's candidate budget
//! only if that filter leaves too few live hits.
//!
//! Fuzzy expansion is also per source: each spends `max_expansions` over its
//! own vocabulary, not the merged one, so under a binding cap a source can
//! match rows a merged index would not, and results shift as rows change tiers.
//!
//! Everything here is contained in the `mem_wal` module — it reuses the
//! existing per-source FTS read paths (`scanner.full_text_search` for
//! base/SSTable Lance datasets, `MemTableScanner` for the active
//! memtable) and requires no changes to `lance-index`.

mod refill;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::prelude::Expr;
use lance_core::datatypes::parse_field_path;
use lance_core::{Error, ROW_ADDR, Result, is_system_column};
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, CombinedFieldsQuery, FtsQuery as IndexFtsQuery, MultiMatchQuery,
};
use lance_index::scalar::inverted::{DOC_INDEX_COL, DOC_INDEX_FIELD, DocumentGranularity};
use tracing::instrument;

use self::refill::{SourceScanner, SourceSearch};
use super::block_list::{GenMembership, source_block_lists};
use super::collector::LsmDataSourceCollector;
use super::data_source::{LsmDataSource, LsmGeneration};
use super::exec::{FirstByPkExec, PkBlockFilterExec, SearchRefillExec};
use super::generation_read::{GenerationRead, memtable_matches_table};
use super::planner::fold_not_tombstone;
use super::projection::{
    SystemColumns, project_to_canonical, resolve_data_fields, top_level_of,
    validate_projection_names,
};
use super::sstable_cache::{DatasetCache, SsTableWarmer, open_sstable};
use super::unload_blob_v2_schema;
use crate::dataset::mem_wal::TOMBSTONE;
use crate::dataset::mem_wal::index::{FtsMemIndex, FtsMemQuery};
use crate::dataset::mem_wal::memtable::scanner::{
    MemTableScanner, TransientFtsIndexSpec, local_fts_query,
};
use crate::dataset::scanner::fts::zero_candidate_plan;
use crate::index::scalar::inverted::{
    indexed_fts_document_granularities, load_fts_tokenizer_params, resolve_fts_field,
};
use crate::session::Session;
use lance_io::storage::StorageParams;

/// `_score` column name in FTS results — kept aligned with
/// `lance_index::scalar::inverted::SCORE_COL` so this module doesn't
/// require an import for one string constant.
pub const SCORE_COLUMN: &str = "_score";

fn computed_columns(granularity: DocumentGranularity) -> &'static [&'static str] {
    if granularity.is_list_element() {
        &[SCORE_COLUMN, DOC_INDEX_COL]
    } else {
        &[SCORE_COLUMN]
    }
}

fn requested_query_document_granularity(
    query: &IndexFtsQuery,
) -> Result<Option<DocumentGranularity>> {
    fn merge(
        current: &mut Option<DocumentGranularity>,
        requested: Option<DocumentGranularity>,
    ) -> Result<()> {
        let Some(requested) = requested else {
            return Ok(());
        };
        if let Some(current) = current
            && *current != requested
        {
            return Err(Error::invalid_input(
                "FTS queries cannot mix Row and ListElement document granularities".to_string(),
            ));
        }
        *current = Some(requested);
        Ok(())
    }

    fn visit(query: &IndexFtsQuery, current: &mut Option<DocumentGranularity>) -> Result<()> {
        match query {
            IndexFtsQuery::Match(query) => merge(current, query.document_granularity),
            IndexFtsQuery::Phrase(query) => merge(current, query.document_granularity),
            IndexFtsQuery::Boost(query) => {
                visit(&query.positive, current)?;
                visit(&query.negative, current)
            }
            IndexFtsQuery::Boolean(query) => {
                for child in query
                    .must
                    .iter()
                    .chain(&query.should)
                    .chain(&query.must_not)
                {
                    visit(child, current)?;
                }
                Ok(())
            }
            IndexFtsQuery::MultiMatch(query) => {
                for child in &query.match_queries {
                    merge(current, child.document_granularity)?;
                }
                Ok(())
            }
            // BM25F blends the target columns per row, so combined_fields is
            // row-granular by construction and carries no granularity field.
            // Merging Row still catches a tree that mixes it with a
            // list-element leaf.
            IndexFtsQuery::CombinedFields(_) => merge(current, Some(DocumentGranularity::Row)),
        }
    }

    let mut requested = None;
    visit(query, &mut requested)?;
    Ok(requested)
}

fn set_query_document_granularity(
    query: &mut IndexFtsQuery,
    document_granularity: DocumentGranularity,
) {
    match query {
        IndexFtsQuery::Match(query) => {
            query.document_granularity = Some(document_granularity);
        }
        IndexFtsQuery::Phrase(query) => {
            query.document_granularity = Some(document_granularity);
        }
        IndexFtsQuery::Boost(query) => {
            set_query_document_granularity(&mut query.positive, document_granularity);
            set_query_document_granularity(&mut query.negative, document_granularity);
        }
        IndexFtsQuery::Boolean(query) => {
            for child in query
                .must
                .iter_mut()
                .chain(&mut query.should)
                .chain(&mut query.must_not)
            {
                set_query_document_granularity(child, document_granularity);
            }
        }
        IndexFtsQuery::MultiMatch(query) => {
            for child in &mut query.match_queries {
                child.document_granularity = Some(document_granularity);
            }
        }
        // Row-granular by construction, and it carries no field to set.
        IndexFtsQuery::CombinedFields(_) => {}
    }
}

fn query_document_granularity(query: &FullTextSearchQuery) -> Result<DocumentGranularity> {
    requested_query_document_granularity(&query.query)?.ok_or_else(|| {
        Error::internal("LSM FTS query document granularity was not resolved".to_string())
    })
}

fn resolve_document_granularity_from_candidates(
    column: &str,
    requested: Option<DocumentGranularity>,
    mut available: Vec<DocumentGranularity>,
) -> Result<DocumentGranularity> {
    available.sort_by_key(|document_granularity| match document_granularity {
        DocumentGranularity::Row => 0,
        DocumentGranularity::ListElement => 1,
    });
    available.dedup();
    match requested {
        Some(requested) if available.is_empty() || available.contains(&requested) => Ok(requested),
        Some(requested) => Err(Error::invalid_input(format!(
            "FTS query for field '{column}' requested {requested:?} document granularity, but \
             the MemWAL sources use a different indexed granularity: {available:?}"
        ))),
        None if available.is_empty() => Ok(DocumentGranularity::Row),
        None if available.len() == 1 => Ok(available[0]),
        None => Err(Error::invalid_input(format!(
            "FTS query for field '{column}' is ambiguous because Row and ListElement indexes \
             coexist across MemWAL sources; specify document_granularity"
        ))),
    }
}

fn validate_source_document_granularities(
    column: &str,
    resolved: DocumentGranularity,
    source_granularities: &[Vec<DocumentGranularity>],
) -> Result<()> {
    for granularities in source_granularities {
        if !granularities.is_empty() && !granularities.contains(&resolved) {
            return Err(Error::invalid_input(format!(
                "FTS query for field '{column}' resolved to {resolved:?}, but a MemWAL source has \
                 only incompatible indexed granularities: {granularities:?}"
            )));
        }
    }
    Ok(())
}

/// `query` as a source that stores each column under `stored_name` can answer
/// it: every column renamed to the source's name for it, and the clauses over
/// a column it does not store taken out. `None` when what is left cannot match.
///
/// A `should` over an absent column contributes nothing, a `must` cannot be
/// satisfied and a `must_not` is satisfied by every row. `CombinedFields` keeps
/// its stored columns with their weights: an absent column adds no term
/// frequency and no length to any row, as an empty one would.
fn to_stored_columns(
    query: &IndexFtsQuery,
    stored_name: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<IndexFtsQuery>> {
    // `plan_search` refuses a leaf with no column, so none reaches here; one
    // would be kept as it is.
    let rebind = |column: &Option<String>| match column {
        None => Some(None),
        Some(column) => stored_name(column).map(Some),
    };
    Ok(match query {
        IndexFtsQuery::Match(leaf) => rebind(&leaf.column)
            .map(|column| IndexFtsQuery::Match(leaf.clone().with_column(column))),
        IndexFtsQuery::Phrase(leaf) => rebind(&leaf.column)
            .map(|column| IndexFtsQuery::Phrase(leaf.clone().with_column(column))),
        IndexFtsQuery::Boost(boost) => {
            let Some(positive) = to_stored_columns(&boost.positive, stored_name)? else {
                return Ok(None);
            };
            // An unanswerable negative side subtracts nothing.
            Some(match to_stored_columns(&boost.negative, stored_name)? {
                Some(negative) => IndexFtsQuery::Boost(BoostQuery {
                    positive: Box::new(positive),
                    negative: Box::new(negative),
                    negative_boost: boost.negative_boost,
                }),
                None => positive,
            })
        }
        IndexFtsQuery::MultiMatch(multi) => {
            let match_queries: Vec<_> = multi
                .match_queries
                .iter()
                .filter_map(|leaf| {
                    rebind(&leaf.column).map(|column| leaf.clone().with_column(column))
                })
                .collect();
            (!match_queries.is_empty())
                .then_some(IndexFtsQuery::MultiMatch(MultiMatchQuery { match_queries }))
        }
        IndexFtsQuery::CombinedFields(combined) => {
            remap_combined_fields(combined, |column| stored_name(column))?
                .map(IndexFtsQuery::CombinedFields)
        }
        IndexFtsQuery::Boolean(boolean) => {
            let narrow_all = |clauses: &[IndexFtsQuery]| -> Result<Vec<IndexFtsQuery>> {
                let mut kept = Vec::with_capacity(clauses.len());
                for clause in clauses {
                    kept.extend(to_stored_columns(clause, stored_name)?);
                }
                Ok(kept)
            };
            let must = narrow_all(&boolean.must)?;
            if must.len() != boolean.must.len() {
                return Ok(None);
            }
            let should = narrow_all(&boolean.should)?;
            if must.is_empty() && should.is_empty() && !boolean.should.is_empty() {
                return Ok(None);
            }
            Some(IndexFtsQuery::Boolean(BooleanQuery {
                should,
                must,
                must_not: narrow_all(&boolean.must_not)?,
            }))
        }
    })
}

/// `combined` over the columns `rename` keeps, each under the name it returns,
/// with their weights and operator; `None` when it keeps none.
fn remap_combined_fields(
    combined: &CombinedFieldsQuery,
    rename: impl Fn(&str) -> Option<String>,
) -> Result<Option<CombinedFieldsQuery>> {
    let (columns, weights): (Vec<String>, Vec<f32>) = combined
        .weighted_columns()
        .filter_map(|(column, weight)| rename(column).map(|renamed| (renamed, weight)))
        .unzip();
    if columns.is_empty() {
        return Ok(None);
    }
    let remapped = CombinedFieldsQuery::try_new(combined.terms().to_string(), columns)?
        .try_with_boosts(weights)?
        .try_with_boost(combined.boost())?
        .with_operator(combined.operator());
    Ok(Some(remapped))
}

/// `query` as one source can answer it.
struct SourceQuery {
    /// Under the source's column names.
    query: FullTextSearchQuery,
    /// Each column the narrowed query names, as the table names it, paired with
    /// the name the source stores it under.
    stored_columns: Vec<(String, String)>,
}

/// Whether any stored column referenced by the narrowed FTS query is a stored
/// primary-key column. Tombstone rows keep primary-key values intact and set
/// all other columns to NULL, so only queries touching a PK column can match
/// a tombstone row.
fn queries_pk_column(stored_columns: &[(String, String)], stored_pk_columns: &[String]) -> bool {
    !stored_pk_columns.is_empty()
        && stored_columns
            .iter()
            .any(|(_, stored)| stored_pk_columns.iter().any(|pk| pk == stored))
}

/// Narrow `query` to a source, `None` when nothing can match there.
/// `stored_name` maps a table column to the source's name for it.
fn narrow_to_source(
    query: &FullTextSearchQuery,
    stored_name: impl Fn(&str) -> Option<String>,
) -> Result<Option<SourceQuery>> {
    let Some(narrowed) = to_stored_columns(&query.query, &stored_name)? else {
        return Ok(None);
    };
    // From the table's columns, keeping those the narrowed query still names: a
    // dropped clause can take a stored column with it.
    let kept = collect_query_columns(&narrowed);
    let stored_columns = collect_query_columns(&query.query)
        .into_iter()
        .filter_map(|column| {
            stored_name(&column)
                .filter(|stored| kept.contains(stored))
                .map(|stored| (column, stored))
        })
        .collect();
    Ok(Some(SourceQuery {
        query: FullTextSearchQuery {
            query: narrowed,
            ..query.clone()
        },
        stored_columns,
    }))
}

/// Reject the query shapes the active memtable arm cannot evaluate.
fn validate_lsm_fts_query(query: &FullTextSearchQuery) -> Result<()> {
    fn visit(query: &IndexFtsQuery) -> Result<()> {
        match query {
            IndexFtsQuery::Match(_) | IndexFtsQuery::Phrase(_) | IndexFtsQuery::MultiMatch(_) => {
                Ok(())
            }
            IndexFtsQuery::Boost(b) => {
                visit(&b.positive)?;
                visit(&b.negative)
            }
            IndexFtsQuery::Boolean(b) => {
                for child in b.must.iter().chain(&b.should).chain(&b.must_not) {
                    visit(child)?;
                }
                Ok(())
            }
            // BM25F needs corpus-wide field statistics that the memtable's
            // in-memory index does not maintain.
            IndexFtsQuery::CombinedFields(_) => Err(Error::not_supported(
                "LSM full-text search does not support combined_fields (BM25F)".to_string(),
            )),
        }
    }
    visit(&query.query)
}

struct ColumnIndexContract {
    params: InvertedIndexParams,
    from_base: bool,
}

fn query_has_phrase_on_column(query: &IndexFtsQuery, column: &str) -> bool {
    match query {
        IndexFtsQuery::Phrase(phrase) => phrase.column.as_deref() == Some(column),
        IndexFtsQuery::Match(_)
        | IndexFtsQuery::MultiMatch(_)
        | IndexFtsQuery::CombinedFields(_) => false,
        IndexFtsQuery::Boost(boost) => {
            query_has_phrase_on_column(&boost.positive, column)
                || query_has_phrase_on_column(&boost.negative, column)
        }
        IndexFtsQuery::Boolean(boolean) => boolean
            .must
            .iter()
            .chain(&boolean.should)
            .chain(&boolean.must_not)
            .any(|child| query_has_phrase_on_column(child, column)),
    }
}

fn fts_index_params_match(
    expected: &InvertedIndexParams,
    actual: &InvertedIndexParams,
    needs_positions: bool,
) -> bool {
    expected.same_tokenization(actual)
        && (!needs_positions || !expected.has_positions() || actual.has_positions())
}

/// Whether the active memtable's own indexes answer this search with the
/// resolved tokenizer and position contract, asked the question each index
/// will receive.
fn active_source_answers_fts(
    source: &LsmDataSource,
    query: &FullTextSearchQuery,
    stored_contracts: &HashMap<&str, &ColumnIndexContract>,
) -> bool {
    let LsmDataSource::ActiveMemTable {
        batch_store,
        index_store,
        visible_batch_count,
        ..
    } = source
    else {
        return false;
    };
    // A row is visible only once every index holds it.
    if batch_store.max_visible_row(*visible_batch_count).is_none() {
        return false;
    }
    let Ok(local) = local_fts_query(query.clone(), Some(index_store)) else {
        return false;
    };
    let questions = local.index_questions();
    !questions.is_empty()
        && questions.iter().all(|(column, question)| {
            let Some(index) = index_store.index_answering(column, question) else {
                return false;
            };
            let Some(expected) = stored_contracts
                .get(*column)
                .filter(|contract| contract.from_base)
            else {
                return true;
            };
            (index.as_ref() as &dyn std::any::Any)
                .downcast_ref::<FtsMemIndex>()
                .is_some_and(|fts| {
                    fts_index_params_match(
                        &expected.params,
                        fts.params(),
                        query_has_phrase_on_column(&query.query, column),
                    )
                })
        })
}

fn active_source_can_execute_fts(
    source: &LsmDataSource,
    column: &str,
    document_granularity: DocumentGranularity,
) -> bool {
    match source {
        LsmDataSource::ActiveMemTable {
            batch_store,
            index_store,
            visible_batch_count,
            ..
        } => {
            index_store
                .index_answering(column, &FtsMemQuery::probe(document_granularity))
                .is_some()
                // A row is visible only once every index holds it.
                && batch_store
                    .max_visible_row(*visible_batch_count)
                    .is_some()
        }
        _ => false,
    }
}

/// Validate and build a deferred [`TransientFtsIndexSpec`] for `columns` over
/// the memtable's first `visible_batch_count` batches without eagerly
/// tokenizing or populating an [`IndexStore`] at plan time.
///
/// The actual throwaway `IndexStore` is constructed lazily inside
/// `FtsIndexExec::execute` under the query's DataFusion `MemoryPool`, keeping
/// transient indexing bounded by the task memory pool and releasing memory as
/// soon as search/materialization completes.
///
/// Returns `None` when the memtable has no visible batches, so an empty
/// memtable pays nothing.
fn build_transient_fts_index_spec(
    visible_batch_count: usize,
    schema: &SchemaRef,
    columns: &[String],
    document_granularity: DocumentGranularity,
    pk_columns: &[String],
    index_params: &HashMap<&str, InvertedIndexParams>,
) -> Result<Option<TransientFtsIndexSpec>> {
    if visible_batch_count == 0 {
        return Ok(None);
    }

    let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref())?;
    let resolved_pk = if pk_columns.is_empty() {
        Vec::new()
    } else {
        pk_columns
            .iter()
            .map(|name| {
                schema
                    .index_of(name)
                    .map(|idx| (name.clone(), idx as i32))
                    .map_err(|_| {
                        Error::invalid_input(format!(
                            "primary-key column '{name}' is not in the MemWAL schema"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?
    };

    // Inherit the persisted index's analyzer and positional settings. Resolve
    // fields at plan time without eagerly building and discarding a throwaway
    // analyzer (e.g., loading multi-MiB Jieba dictionaries twice); analyzer
    // construction is bounded under `TaskContext::memory_pool()` in
    // `FtsIndexExec::build_deferred_store`.
    let mut resolved_columns = Vec::with_capacity(columns.len());
    for column in columns {
        let resolved_field = resolve_fts_field(&lance_schema, column, document_granularity)?;
        let params = index_params
            .get(column.as_str())
            .cloned()
            .unwrap_or_else(|| InvertedIndexParams::default().with_position(true))
            .document_granularity(document_granularity);
        resolved_columns.push((column.clone(), resolved_field, params));
    }

    Ok(Some(TransientFtsIndexSpec {
        schema: schema.clone(),
        columns: resolved_columns,
        pk_columns: resolved_pk,
    }))
}

/// How the planner routes a query across the columns it names.
enum FtsPlanShape {
    /// One predicate, evaluated whole by every source against these columns.
    /// Usually one; several when the tree's leaves name different fields.
    Bound(Vec<String>),
    /// A top-level multi-match spanning columns: one independent search per
    /// leaf, unioned and collapsed to the best hit per row.
    PerColumn(Vec<(String, IndexFtsQuery)>),
}

/// Decide how `query` reaches the columns it names.
///
/// A top-level multi-match spanning columns decomposes: its leaves are
/// independent matches — usually one per column, but a column may carry
/// several — which is exactly what the base-table path scores separately
/// before taking the best per row. Naming one column, it is a single-index
/// query like any other and stays bound: the memtable scores it as a
/// best-child node and the dataset scanner keeps it on its compound scorer, so
/// it needs no primary key to collapse by. Every other shape spanning columns
/// is *one* predicate over several fields — `must: [a in title, b in body]` is
/// a conjunction, not a union of per-column results — so it stays whole and
/// each source evaluates it across all of them.
fn fts_plan_shape(query: &IndexFtsQuery) -> Result<FtsPlanShape> {
    let columns = collect_query_columns(query);
    if let IndexFtsQuery::MultiMatch(multi) = query {
        // Row documents only, whatever the column count: the dataset scanner
        // refuses element documents for any multi-match, and collapsing arms
        // per primary key would drop elements anyway.
        if requested_query_document_granularity(query)?
            .is_some_and(|granularity| granularity.is_list_element())
        {
            return Err(Error::not_supported(
                "multi-match full-text search supports row documents only, not list elements"
                    .to_string(),
            ));
        }
        if columns.len() <= 1 {
            return Ok(FtsPlanShape::Bound(columns));
        }
        return multi
            .match_queries
            .iter()
            .map(|leaf| {
                let column = leaf.column.clone().ok_or_else(|| {
                    Error::invalid_input(
                        "multi-match leaf has no bound column; they are bound at construction"
                            .to_string(),
                    )
                })?;
                Ok((column, IndexFtsQuery::Match(leaf.clone())))
            })
            .collect::<Result<Vec<_>>>()
            .map(FtsPlanShape::PerColumn);
    }
    if columns.len() <= 1 {
        return Ok(FtsPlanShape::Bound(columns));
    }
    // The on-disk cross-column path accepts Row documents only
    // (`validate_row_leaf_granularities`); match that contract rather than
    // inventing a broader one here.
    if requested_query_document_granularity(query)?
        .is_some_and(|granularity| granularity.is_list_element())
    {
        return Err(Error::not_supported(
            "cross-column full-text search supports row documents only, not list elements"
                .to_string(),
        ));
    }
    Ok(FtsPlanShape::Bound(columns))
}

/// The columns `query` names, in tree order and deduplicated.
///
/// `FtsQueryNode::columns` returns a `HashSet`, and the order decides which
/// column a single-column plan binds to and the order arms are built in, so it
/// is derived from the tree here instead.
fn collect_query_columns(query: &IndexFtsQuery) -> Vec<String> {
    fn visit(query: &IndexFtsQuery, out: &mut Vec<String>) {
        let mut push = |column: &Option<String>| {
            if let Some(column) = column
                && !out.contains(column)
            {
                out.push(column.clone());
            }
        };
        match query {
            IndexFtsQuery::Match(query) => push(&query.column),
            IndexFtsQuery::Phrase(query) => push(&query.column),
            IndexFtsQuery::CombinedFields(query) => {
                for column in query.column_names() {
                    push(&Some(column.to_string()));
                }
            }
            IndexFtsQuery::MultiMatch(query) => {
                for leaf in &query.match_queries {
                    push(&leaf.column);
                }
            }
            IndexFtsQuery::Boost(query) => {
                visit(&query.positive, out);
                visit(&query.negative, out);
            }
            IndexFtsQuery::Boolean(query) => {
                for child in query
                    .must
                    .iter()
                    .chain(&query.should)
                    .chain(&query.must_not)
                {
                    visit(child, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    visit(query, &mut out);
    out
}

/// Plans local-scoring FTS queries over LSM data.
pub struct LsmFtsSearchPlanner {
    collector: LsmDataSourceCollector,
    pk_columns: Vec<String>,
    base_schema: SchemaRef,
    /// The same schema with each field's id, which resolves a generation's
    /// stored columns to the table's.
    identity_schema: SchemaRef,
    /// Session threaded into SSTable opens (shared caches).
    session: Option<Arc<Session>>,
    /// Store params for opening SSTables, reusing the base dataset's store.
    store_params: Option<StorageParams>,
    /// Cache of opened SSTable datasets.
    sstable_cache: Option<Arc<dyn DatasetCache>>,
    /// Optional warmer fired on first open of an SSTable.
    warmer: Option<Arc<dyn SsTableWarmer>>,
    /// Optional candidate budget for a source whose hits may be superseded.
    overfetch_factor: Option<f64>,
    system_columns: SystemColumns,
    /// Optional prefilter predicate applied to every source arm so FTS hits
    /// failing the predicate are dropped. Base/SSTable arms use the dataset
    /// scanner's native filter; memtable arms filter the materialized hits.
    filter: Option<Expr>,
}

impl LsmFtsSearchPlanner {
    /// Create a new planner.
    pub fn new(
        collector: LsmDataSourceCollector,
        pk_columns: Vec<String>,
        base_schema: SchemaRef,
    ) -> Self {
        let base_schema = Arc::new(unload_blob_v2_schema(&base_schema));
        Self {
            collector,
            pk_columns,
            identity_schema: base_schema.clone(),
            base_schema,
            session: None,
            store_params: None,
            sstable_cache: None,
            warmer: None,
            overfetch_factor: None,
            system_columns: SystemColumns::default(),
            filter: None,
        }
    }

    /// Attach an optional prefilter predicate. Every source arm restricts its
    /// FTS hits to rows matching the predicate, matching a normal filtered
    /// full-text scan over base ∪ SSTables ∪ in-memory data.
    pub fn with_filter(mut self, filter: Option<Expr>) -> Self {
        self.filter = filter;
        self
    }

    /// Opt into a bounded candidate fetch on blocked sources. A finite
    /// multiple can return fewer than `k` live hits when higher-ranked rows
    /// are stale. By default the limit applies after filtering those rows.
    /// Values below `1.0` are rejected by [`Self::plan_search`].
    pub fn with_overfetch_factor(mut self, factor: f64) -> Self {
        self.overfetch_factor = Some(factor);
        self
    }

    pub(super) fn with_system_columns(mut self, columns: SystemColumns) -> Self {
        self.system_columns = columns;
        self
    }

    /// The table's schema carrying each field's id, which is what resolves a
    /// generation's stored columns to the table's.
    ///
    /// Defaults to the base schema, so a caller that has no ids to give is
    /// matched by name as it was.
    pub fn with_identity_schema(mut self, schema: SchemaRef) -> Self {
        self.identity_schema = Arc::new(unload_blob_v2_schema(&schema));
        self
    }

    /// Set the session used to open SSTables.
    pub fn with_session(mut self, session: Arc<Session>) -> Self {
        self.session = Some(session);
        self
    }

    /// Set the store params used to open SSTables.
    pub fn with_store_params(mut self, store_params: StorageParams) -> Self {
        self.store_params = Some(store_params);
        self
    }

    /// Inject a cache of opened SSTable datasets, making repeated
    /// searches against the same generation a pure `Arc::clone`.
    pub fn with_sstable_cache(mut self, cache: Arc<dyn DatasetCache>) -> Self {
        self.sstable_cache = Some(cache);
        self
    }

    /// Inject the warmer fired on first open of an SSTable.
    pub fn with_warmer(mut self, warmer: Arc<dyn SsTableWarmer>) -> Self {
        self.warmer = Some(warmer);
        self
    }

    /// Build the FTS execution plan (local scoring).
    ///
    /// # Arguments
    ///
    /// * `query` names the columns to search. Bind them with
    ///   [`FullTextSearchQuery::with_columns`] if supplied separately.
    ///   In-memory sources cannot evaluate a combined-fields clause.
    /// * `limit` bounds the number of merged hits.
    /// * `projection` selects the output columns. Results also include the
    ///   primary key and `_score`.
    ///
    /// Each source is scored independently (local BM25), normalized to a
    /// canonical schema, unioned, and merged by `_score` DESC.
    #[instrument(name = "lsm_fts_search", level = "info", skip_all, fields(limit))]
    pub async fn plan_search(
        &self,
        query: FullTextSearchQuery,
        limit: Option<usize>,
        projection: Option<&[String]>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // The query is the only source of the columns to search. Unlike the base
        // scanner, this planner cannot fill them in from the dataset's indexes:
        // the fresh tier may carry no base table at all, and a memtable's
        // inverted indexes are built on demand rather than declared up front, so
        // there is no authoritative set to enumerate.
        if query.query.is_missing_column() {
            return Err(Error::invalid_input(
                "LSM full-text search requires the query to name the columns to search; \
                 bind them with `FullTextSearchQuery::with_columns` before planning"
                    .to_string(),
            ));
        }

        let per_column = match fts_plan_shape(&query.query)? {
            FtsPlanShape::Bound(columns) => {
                // The bound check above rules out a query naming no column.
                if columns.is_empty() {
                    return Err(Error::internal(
                        "full-text query names no column after the bound check".to_string(),
                    ));
                }
                return self
                    .plan_bound_search(&columns, query, limit, projection)
                    .await
                    .map(|(plan, _)| plan);
            }
            FtsPlanShape::PerColumn(per_column) => per_column,
        };

        // Collapsing field hits needs a row identity to collapse *by*. Without
        // one every matching field contributes its own row, which is not a
        // partial answer to a multi-match — it is a different one, with inflated
        // counts and a ranking that double-counts rows matching in two fields.
        if self.pk_columns.is_empty() {
            return Err(Error::not_supported(
                "cross-column full-text search requires a primary key: a row matching in \
                 several columns is scored once per column, and collapsing those hits to \
                 one row needs a stable identity to collapse by"
                    .to_string(),
            ));
        }

        // One single-column plan per leaf, unioned and collapsed. Each leaf is
        // scored independently and a row takes its best leaf's score, which is
        // what the base-table path does for a MultiMatch
        // (`DisjunctionScore::Max`). Reusing the single-column planner per leaf
        // keeps every per-source behavior — granularity resolution, prefilter,
        // the cross-generation block-list — identical to a single-column search,
        // at the cost of one pass over the sources per leaf.
        //
        // Each arm is cut at `k * leaves` rather than `k`: the final top-k is
        // over *rows*, and a row can occupy up to one slot per leaf, so a
        // tighter per-arm cut could leave fewer than `k` rows after the collapse
        // even when more matching rows exist.
        let candidate_limit = limit.map(|k| k.saturating_mul(per_column.len().max(1)));
        let mut per_column_plans = Vec::with_capacity(per_column.len());
        for (field, sub_query) in per_column {
            let mut bounded = FullTextSearchQuery::new_query(sub_query);
            bounded.limit = query.limit;
            bounded.wand_factor = query.wand_factor;
            let (plan, granularity) = Box::pin(self.plan_bound_search(
                std::slice::from_ref(&field),
                bounded,
                candidate_limit,
                projection,
            ))
            .await?;
            // Collapsing by row key would discard distinct matching elements.
            if granularity.is_list_element() {
                return Err(Error::not_supported(
                    "cross-column full-text search supports row documents only: element hits carry a per-element coordinate".to_string(),
                ));
            }
            per_column_plans.push(plan);
        }

        // `UnionExec::try_new` only rejects inputs with different field counts
        // and does not compare field types, so check the schemas here and report
        // any divergence as an unsupported cross-column query.
        if let Some((first, rest)) = per_column_plans.split_first()
            && let Some(mismatch) = rest.iter().find(|plan| plan.schema() != first.schema())
        {
            return Err(Error::not_supported(format!(
                "cross-column full-text search requires every column to produce the same \
                 schema; got {:?} and {:?}",
                first.schema(),
                mismatch.schema()
            )));
        }

        // `try_new` returns a single plan as is instead of wrapping it in a union.
        let merged = UnionExec::try_new(per_column_plans)?;
        // A zero candidate budget is already an empty result; skip the
        // collapse and outer truncation, which have nothing left to do.
        if candidate_limit == Some(0) {
            return self.sort_by_score(merged, candidate_limit);
        }
        // Order the candidates, collapse duplicates, *then* cut to k. Cutting
        // before the collapse spends the budget on repeat hits of the same row.
        // The input is sorted by `_score` descending, so keeping the first
        // occurrence per primary key takes the maximum — see `FirstByPkExec`.
        let sorted = self.sort_by_score(merged, candidate_limit)?;
        let collapsed: Arc<dyn ExecutionPlan> =
            Arc::new(FirstByPkExec::new(sorted, self.pk_columns.clone()));
        Ok(match limit {
            Some(k) => Arc::new(GlobalLimitExec::new(collapsed, 0, Some(k))),
            None => collapsed,
        })
    }

    /// Plan one query evaluated whole against `columns` on every source.
    ///
    /// One column is the ordinary case. Several means the tree's leaves name
    /// different fields and the predicate spans them — a MUST across columns is
    /// an intersection, so it cannot be split into per-column arms the way a
    /// multi-match can. Each source evaluates the whole tree instead: the base
    /// and SSTable arms through the dataset scanner's own cross-column path,
    /// the memtable arm by routing each leaf to that column's in-memory index.
    #[instrument(
        name = "lsm_fts_search_columns",
        level = "info",
        skip_all,
        fields(columns = ?columns, limit)
    )]
    async fn plan_bound_search(
        &self,
        columns: &[String],
        mut query: FullTextSearchQuery,
        limit: Option<usize>,
        projection: Option<&[String]>,
    ) -> Result<(Arc<dyn ExecutionPlan>, DocumentGranularity)> {
        let sources = self.collector.collect_uncompacted().await?;
        let requested = requested_query_document_granularity(&query.query)?;

        // Resolve each column independently, then require the results to agree.
        // The arm emits one schema per source, and `_doc_index` is present for
        // the whole batch or not at all, so columns that resolved to different
        // document units could not be merged.
        let mut document_granularity: Option<DocumentGranularity> = None;
        let mut index_params: HashMap<&str, ColumnIndexContract> =
            HashMap::with_capacity(columns.len());
        for column in columns {
            let (granularity, params) = self
                .resolve_column_index_contract(&sources, column, requested)
                .await?;
            match document_granularity {
                None => document_granularity = Some(granularity),
                Some(previous) if previous != granularity => {
                    return Err(Error::not_supported(format!(
                        "cross-column full-text search resolved {previous:?} document \
                         granularity for an earlier column and {granularity:?} for \
                         '{column}'; they must agree"
                    )));
                }
                Some(_) => {}
            }
            if let Some(params) = params {
                index_params.insert(column.as_str(), params);
            }
        }
        let document_granularity = document_granularity.ok_or_else(|| {
            Error::internal("full-text query names no column after the bound check".to_string())
        })?;
        // Same contract the committed cross-column scorer enforces
        // (`validate_row_leaf_granularities`): an element hit carries a
        // per-element coordinate, and the clauses meet on row identity.
        if columns.len() > 1 && document_granularity.is_list_element() {
            return Err(Error::not_supported(
                "cross-column full-text search supports row documents only: element hits \
                 carry a per-element coordinate the clauses cannot be joined on"
                    .to_string(),
            ));
        }

        let schema = lance_core::datatypes::Schema::try_from(self.base_schema.as_ref())?;
        for column in columns {
            resolve_fts_field(&schema, column, document_granularity)?;
        }
        set_query_document_granularity(&mut query.query, document_granularity);
        if sources.iter().any(|source| {
            columns
                .iter()
                .any(|column| active_source_can_execute_fts(source, column, document_granularity))
        }) {
            validate_lsm_fts_query(&query)?;
        }
        let (target_schema, data_columns) =
            self.fts_projection(projection, document_granularity)?;
        let overfetch = self
            .overfetch_factor
            .map(super::validate_overfetch_factor)
            .transpose()?;

        if sources.is_empty() {
            let empty = self.empty_plan(&target_schema)?;
            return Ok((
                self.system_columns
                    .tag_generation(empty, LsmGeneration::BASE_TABLE),
                document_granularity,
            ));
        }

        // Per-source PK block sets for cross-generation dedup (NEWER(G) per
        // shard; base = union of all gens). Query-type-agnostic — same call the
        // vector planner makes. `Box::pin` keeps the future off
        // `clippy::large_futures`.
        let block_lists = Box::pin(source_block_lists(
            &sources,
            &self.pk_columns,
            self.session.as_ref(),
            self.store_params.as_ref(),
            self.sstable_cache.as_ref(),
        ))
        .await?;

        // Source scans share one visibility snapshot. A refill reuses that
        // source's scanner and memberships even if more writes arrive.
        let built = futures::future::try_join_all(sources.iter().map(|source| {
            let blocked = block_lists
                .get(&(source.shard_id(), source.generation()))
                .filter(|_| !self.pk_columns.is_empty())
                .map(Vec::as_slice);
            Box::pin(self.build_source_plan(
                source,
                columns,
                &query,
                limit,
                blocked,
                overfetch,
                &data_columns,
                &index_params,
                &target_schema,
            )) as futures::future::BoxFuture<'_, _>
        }))
        .await?;

        let mut per_source_plans = Vec::with_capacity(sources.len());
        for (source, plan) in sources.iter().zip(built) {
            per_source_plans.push(self.system_columns.tag_generation(
                project_to_canonical(plan, &target_schema)?,
                source.generation(),
            ));
        }

        // A single source is returned as is, without a union. Otherwise the
        // downstream `SortPreservingMergeExec` already spawns one driver task per
        // input partition (one per union arm) via `spawn_buffered`, so each arm's
        // per-arm CPU (posting decode, BM25) runs on its own task without an
        // extra repartition.
        let merged = UnionExec::try_new(per_source_plans)?;

        Ok((self.sort_by_score(merged, limit)?, document_granularity))
    }

    /// Resolve one column's document granularity across every source, plus the
    /// analyzer/positional settings its persisted index was built with.
    ///
    /// The settings are part of the query contract — a phrase needs positions,
    /// and a stemming or n-gram tokenizer changes which terms a document
    /// produces — so the transient memtable arm rebuilds against them rather
    /// than against defaults. Which one applies is only known once the
    /// granularity is settled: row and list-element indexes may coexist on a
    /// column with different settings.
    async fn resolve_column_index_contract(
        &self,
        sources: &[LsmDataSource],
        column: &str,
        requested: Option<DocumentGranularity>,
    ) -> Result<(DocumentGranularity, Option<ColumnIndexContract>)> {
        let mut available = Vec::new();
        let mut source_granularities = Vec::with_capacity(sources.len());
        // `LsmDataSourceCollector` always lists the base table first, followed
        // by SSTables; keep each opened dataset so it is not opened again here.
        let mut persisted: Vec<(Arc<crate::dataset::Dataset>, String, bool)> = Vec::new();
        for source in sources {
            let granularities = match source {
                LsmDataSource::BaseTable { dataset } => {
                    persisted.push((dataset.clone(), column.to_string(), true));
                    indexed_fts_document_granularities(dataset, column)
                        .await?
                        .into_iter()
                        .map(|(_, document_granularity)| document_granularity)
                        .collect::<Vec<_>>()
                }
                LsmDataSource::SsTable { path, .. } => {
                    let dataset = open_sstable(
                        path,
                        self.session.as_ref(),
                        self.store_params.as_ref(),
                        self.sstable_cache.as_ref(),
                        self.warmer.as_ref(),
                    )
                    .await?;
                    // The index is on this generation's own column, under the
                    // name it had when the generation was frozen. A generation
                    // frozen before the column existed has no index on it and
                    // offers no granularity.
                    let generation = GenerationRead::new(
                        dataset.schema(),
                        &self.identity_schema,
                        &self.pk_columns,
                        Vec::new(),
                    );
                    match generation.stored_fts_name(column).map(str::to_string) {
                        None => Vec::new(),
                        Some(stored_column) => {
                            let granularities =
                                indexed_fts_document_granularities(&dataset, &stored_column)
                                    .await?
                                    .into_iter()
                                    .map(|(_, document_granularity)| document_granularity)
                                    .collect::<Vec<_>>();
                            persisted.push((dataset, stored_column, false));
                            granularities
                        }
                    }
                }
                LsmDataSource::ActiveMemTable {
                    index_store,
                    schema,
                    ..
                } => {
                    // A memtable created before a schema change indexes the
                    // column under its old name, or not at all if it is newer.
                    if memtable_matches_table(schema, &self.identity_schema) {
                        index_store.fts_granularities_on(column)
                    } else {
                        let generation = GenerationRead::for_memtable(
                            schema,
                            &self.identity_schema,
                            &self.pk_columns,
                            Vec::new(),
                        );
                        match generation.stored_fts_name(column) {
                            None => Vec::new(),
                            Some(stored_column) => index_store.fts_granularities_on(stored_column),
                        }
                    }
                }
            };
            available.extend(granularities.iter().copied());
            source_granularities.push(granularities);
        }
        let document_granularity =
            resolve_document_granularity_from_candidates(column, requested, available)?;
        validate_source_document_granularities(
            column,
            document_granularity,
            &source_granularities,
        )?;
        let mut contract = None;
        for (dataset, stored_column, from_base) in persisted {
            if let Some(found) =
                load_fts_tokenizer_params(&dataset, &stored_column, document_granularity, None)
                    .await?
            {
                contract = Some(ColumnIndexContract {
                    params: found.document_granularity(document_granularity),
                    from_base,
                });
                break;
            }
        }
        Ok((document_granularity, contract))
    }

    /// Order a merged FTS result by `_score` descending, capped at `limit`.
    ///
    /// Per-partition sort with `fetch=k` so each upstream partition can
    /// early-terminate at k; the preserving merge then does a K-way heap merge
    /// also capped at k. Same pattern as `LsmVectorSearchPlanner`.
    ///
    /// A zero limit returns a schema-preserving empty plan instead: a zero
    /// fetch reaches DataFusion's `TopK` heap, which asserts `k > 0`.
    fn sort_by_score(
        &self,
        merged: Arc<dyn ExecutionPlan>,
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let score_idx = merged.schema().index_of(SCORE_COLUMN).map_err(|_| {
            Error::internal(format!(
                "{SCORE_COLUMN} missing from canonical FTS schema after merge"
            ))
        })?;

        let sort_expr = vec![PhysicalSortExpr {
            expr: Arc::new(Column::new(SCORE_COLUMN, score_idx)),
            options: SortOptions {
                descending: true,
                nulls_first: false,
            },
        }];
        let lex_ordering = LexOrdering::new(sort_expr).ok_or_else(|| {
            Error::internal("Failed to build LexOrdering for FTS _score sort".to_string())
        })?;

        if limit == Some(0) {
            return zero_candidate_plan(merged, lex_ordering);
        }

        let per_partition_sorted: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(lex_ordering.clone(), merged)
                .with_preserve_partitioning(true)
                .with_fetch(limit),
        );
        Ok(Arc::new(
            SortPreservingMergeExec::new(lex_ordering, per_partition_sorted).with_fetch(limit),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_source_plan(
        &self,
        source: &LsmDataSource,
        columns: &[String],
        query: &FullTextSearchQuery,
        limit: Option<usize>,
        blocked: Option<&[GenMembership]>,
        overfetch: Option<f64>,
        data_columns: &[String],
        index_params: &HashMap<&str, ColumnIndexContract>,
        // What every arm is normalized to, so an arm with nothing to offer can
        // stand in for itself.
        target_schema: &SchemaRef,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // One column: bind every leaf to it, which is what lets a tree built
        // from bare terms reach the right field. Several: the leaves already
        // carry their bindings and rebinding would collapse the query onto one
        // column, so the dataset scanner gets the tree untouched.
        let bind = |query: &FullTextSearchQuery| match columns {
            [column] => query.clone().with_column(column.clone()),
            _ => Ok(query.clone()),
        };
        let document_granularity = query_document_granularity(query)?;
        let (scanner, bound_query, reconciliation, active_has_filter) = match source {
            LsmDataSource::BaseTable { dataset } => {
                let mut scanner = dataset.scan();
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(&dataset.schema().project(data_columns)?)?;
                // An address in any other source belongs to a different dataset.
                // Those arms leave it absent for the canonical typed NULL.
                if target_schema.column_with_name(ROW_ADDR).is_some() {
                    scanner.with_row_address();
                }
                if let Some(ref filter) = self.filter {
                    // `prefilter(true)` is required: without it the scanner
                    // post-filters the unfiltered BM25 top-k, dropping matching
                    // rows that scored below non-matching ones.
                    scanner.filter_expr(filter.clone());
                    scanner.prefilter(true);
                }
                (
                    SourceScanner::Dataset(Box::new(scanner)),
                    bind(query)?,
                    None,
                    false,
                )
            }
            LsmDataSource::SsTable { path, .. } => {
                let dataset = open_sstable(
                    path,
                    self.session.as_ref(),
                    self.store_params.as_ref(),
                    self.sstable_cache.as_ref(),
                    self.warmer.as_ref(),
                )
                .await?;
                let mut scanner = dataset.scan();
                // Asked of this generation under its own names: a rename moved
                // the table's name while the file still holds the old one.
                let mut generation = GenerationRead::new(
                    dataset.schema(),
                    &self.identity_schema,
                    &self.pk_columns,
                    data_columns.to_vec(),
                );
                // A rename moves the table's name while the file still holds
                // the old one; a column added since is absent.
                let Some(narrowed) = narrow_to_source(query, |column| {
                    generation.stored_fts_name(column).map(str::to_string)
                })?
                else {
                    return self.empty_plan(target_schema);
                };
                // A predicate this generation cannot answer as written runs
                // above the reconciliation, where the columns it names exist.
                let (stored_filter, above) = generation.split_fts_filter(
                    self.filter.as_ref(),
                    computed_columns(document_granularity),
                )?;
                let stored_pk_columns = generation.stored_pk_columns()?;
                let filter_tombstones = dataset.schema().field(TOMBSTONE).is_some()
                    && queries_pk_column(&narrowed.stored_columns, &stored_pk_columns);
                let folded;
                let effective_filter = if filter_tombstones {
                    folded = fold_not_tombstone(stored_filter.as_ref());
                    Some(&folded)
                } else {
                    stored_filter.as_ref()
                };
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(
                    &dataset.schema().project(&generation.stored_projection())?,
                )?;
                if let Some(stored) = effective_filter {
                    // See the base arm: `prefilter(true)` makes this a true
                    // prefilter rather than a lossy post-filter on the BM25 top-k.
                    scanner.filter_expr(stored.clone());
                    scanner.prefilter(true);
                }
                // `combined_fields` reads its tokenizer from each source's own index.
                if validate_lsm_fts_query(&narrowed.query).is_ok() {
                    for (asked, stored) in &narrowed.stored_columns {
                        let Some(expected) = index_params
                            .get(asked.as_str())
                            .filter(|contract| contract.from_base)
                        else {
                            continue;
                        };
                        let needs_positions =
                            query_has_phrase_on_column(&narrowed.query.query, stored);
                        let actual =
                            load_fts_tokenizer_params(&dataset, stored, document_granularity, None)
                                .await?;
                        if !actual.as_ref().is_some_and(|actual| {
                            fts_index_params_match(&expected.params, actual, needs_positions)
                        }) {
                            scanner.with_flat_fts_params(stored, expected.params.clone())?;
                        }
                    }
                }
                (
                    SourceScanner::Dataset(Box::new(scanner)),
                    narrowed.query,
                    Some((generation, above)),
                    false,
                )
            }
            LsmDataSource::ActiveMemTable {
                batch_store,
                index_store,
                schema,
                visible_batch_count,
                ..
            } => {
                // `Some` only for a memtable created before a schema change.
                let generation =
                    (!memtable_matches_table(schema, &self.identity_schema)).then(|| {
                        GenerationRead::for_memtable(
                            schema,
                            &self.identity_schema,
                            &self.pk_columns,
                            data_columns.to_vec(),
                        )
                    });
                let Some(narrowed) = narrow_to_source(query, |column| match &generation {
                    None => Some(column.to_string()),
                    Some(generation) => generation.stored_fts_name(column).map(str::to_string),
                })?
                else {
                    return self.empty_plan(target_schema);
                };
                let query = &narrowed.query;
                let stored_columns = narrowed.stored_columns.as_slice();
                let stored_names: Vec<String> = stored_columns
                    .iter()
                    .map(|(_, stored)| stored.clone())
                    .collect();
                let pk_columns = match &generation {
                    None => self.pk_columns.clone(),
                    Some(generation) => generation.stored_pk_columns()?,
                };
                // The persisted index's settings are keyed by the table's names.
                let stored_contracts: HashMap<&str, &ColumnIndexContract> = stored_columns
                    .iter()
                    .filter_map(|(asked, stored)| {
                        index_params
                            .get(asked.as_str())
                            .map(|contract| (stored.as_str(), contract))
                    })
                    .collect();

                // A column outside the write spec's maintained set has no
                // in-memory inverted index, so the memtable cannot be searched
                // through `index_store`. Build one over the visible prefix for
                // this query rather than contributing nothing: an empty arm is a
                // silently short answer, since those rows are present and do
                // match. `None` means there is nothing to index.
                //
                // One missing column sends every queried column through the
                // transient store: the arm routes leaves to indexes from a
                // single store, and re-indexing a maintained column costs one
                // tokenize pass over a memtable that is already paying for the
                // missing one.
                let transient_spec = if active_source_answers_fts(source, query, &stored_contracts)
                {
                    None
                } else {
                    let stored_index_params: HashMap<&str, InvertedIndexParams> = stored_contracts
                        .iter()
                        .map(|(&stored, contract)| (stored, contract.params.clone()))
                        .collect();
                    match build_transient_fts_index_spec(
                        *visible_batch_count,
                        schema,
                        &stored_names,
                        document_granularity,
                        &pk_columns,
                        &stored_index_params,
                    )? {
                        Some(spec) => Some(spec),
                        None => {
                            return self.empty_plan(target_schema);
                        }
                    }
                };
                validate_lsm_fts_query(query)?;
                // Read the same batches the block lists cover, so every row this arm
                // returns has its older copies blocked.
                let mut scanner = MemTableScanner::new_at_readable_count(
                    batch_store.clone(),
                    index_store.clone(),
                    schema.clone(),
                    *visible_batch_count,
                );
                if let Some(spec) = transient_spec {
                    scanner.with_transient_fts(spec);
                }
                // The append-only inverted index keeps an updated row's old
                // postings live, so the memtable FTS exec needs PK columns to
                // drop stale hits before it applies the query limit.
                let filter_tombstones = schema.column_with_name(TOMBSTONE).is_some()
                    && queries_pk_column(stored_columns, &pk_columns);
                if !pk_columns.is_empty() {
                    scanner.with_pk_columns(pk_columns);
                }

                let (bound_query, reconciliation, active_has_filter) =
                    if let Some(mut generation) = generation {
                        let (stored_filter, above) = generation.split_fts_filter(
                            self.filter.as_ref(),
                            computed_columns(document_granularity),
                        )?;
                        scanner.project(&generation.stored_projection())?;
                        let effective = if filter_tombstones {
                            Some(fold_not_tombstone(stored_filter.as_ref()))
                        } else {
                            stored_filter
                        };
                        let has_filter = effective.is_some();
                        if let Some(stored) = effective {
                            scanner.filter_expr(stored);
                        }
                        (narrowed.query, Some((generation, above)), has_filter)
                    } else {
                        scanner.project(data_columns)?;
                        let effective = if filter_tombstones {
                            Some(fold_not_tombstone(self.filter.as_ref()))
                        } else {
                            self.filter.clone()
                        };
                        let has_filter = effective.is_some();
                        if let Some(filter) = effective {
                            scanner.filter_expr(filter);
                        }
                        (bind(query)?, None, has_filter)
                    };
                (
                    SourceScanner::MemTable(Box::new(scanner)),
                    bound_query,
                    reconciliation,
                    active_has_filter,
                )
            }
        };

        let needs_refill = blocked.is_some() && overfetch.is_none();
        let can_bound = match source {
            LsmDataSource::ActiveMemTable {
                index_store,
                batch_store,
                visible_batch_count,
                ..
            } => {
                // Keep exact cross-generation blocking on the single-pass
                // path for filters, multi-column queries, or a suffix
                // already known to be outside the requested prefix.
                let can_prune = !active_has_filter
                    && columns.len() == 1
                    && batch_store.len() <= *visible_batch_count;
                (self.pk_columns.is_empty()
                    || (index_store.has_pk_index() && !index_store.pk_has_overrides()))
                    && (!needs_refill || can_prune)
            }
            _ => true,
        };
        let deferred_filter = matches!(&reconciliation, Some((_, Some(_))));
        let fetch = limit.filter(|&k| k == 0 || (can_bound && !deferred_filter));
        let budget = match (blocked, overfetch) {
            (Some(_), Some(factor)) => fetch.map(|k| ((k as f64) * factor).ceil() as usize),
            _ => fetch,
        };
        let search = SourceSearch {
            scanner,
            query: bound_query,
            reconciliation,
        };
        let first = Box::pin(search.plan(budget)).await?;
        let Some(blocked) = blocked else {
            return Ok(first);
        };
        if let Some(k) = fetch.filter(|&k| k > 0 && overfetch.is_none()) {
            let search = Arc::new(search);
            return Ok(Arc::new(SearchRefillExec::new(
                "FtsRefillExec",
                first,
                move |budget| {
                    let search = search.clone();
                    Box::pin(async move { search.plan(Some(budget)).await })
                },
                k,
                self.pk_columns.clone(),
                blocked.to_vec(),
            )));
        }
        Ok(Arc::new(PkBlockFilterExec::new(
            first,
            self.pk_columns.clone(),
            blocked.to_vec(),
            fetch.unwrap_or(0),
        )))
    }

    /// The merged output schema and the physical columns each source must read.
    ///
    /// Data columns resolve through [`resolve_data_fields`], the same
    /// nested-path resolver [`canonical_output_schema`] uses, so `meta.a`
    /// contributes `meta: Struct<a>` and sibling leaves collapse into one
    /// field at the parent's first-mentioned position. The FTS-specific
    /// columns (`_score`, `_doc_index`) are appended around it.
    ///
    /// [`canonical_output_schema`]: super::projection::canonical_output_schema
    fn fts_projection(
        &self,
        user_projection: Option<&[String]>,
        document_granularity: DocumentGranularity,
    ) -> Result<(SchemaRef, Vec<String>)> {
        let computed_columns = computed_columns(document_granularity);
        if let Some(pk) = self
            .pk_columns
            .iter()
            .find(|pk| computed_columns.contains(&pk.as_str()))
        {
            return Err(Error::invalid_input(format!(
                "full-text search cannot return both the primary key and a computed column named {pk}"
            )));
        }
        let mut ordered: Vec<String> = if let Some(projection) = user_projection {
            let mut names = Vec::with_capacity(projection.len());
            for path in projection {
                let parts = parse_field_path(path)?;
                let root = &parts[0];
                if computed_columns.contains(&root.as_str()) || is_system_column(root) {
                    if parts.len() > 1 {
                        return Err(Error::invalid_input(format!(
                            "cannot project {path} within full-text search output column {root}"
                        )));
                    }
                    if !names.contains(root) {
                        names.push(root.clone());
                    }
                } else {
                    names.push(path.clone());
                }
            }
            validate_projection_names(Some(&names), &self.base_schema, computed_columns)?;
            names
        } else {
            self.base_schema
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect()
        };
        for pk in &self.pk_columns {
            if !ordered.contains(pk) {
                ordered.push(pk.clone());
            }
        }
        if document_granularity.is_list_element() && !ordered.iter().any(|c| c == DOC_INDEX_COL) {
            ordered.push(DOC_INDEX_COL.to_string());
        }
        if !ordered.iter().any(|c| c == SCORE_COLUMN) {
            ordered.push(SCORE_COLUMN.to_string());
        }

        let data_names: Vec<String> = ordered
            .iter()
            .filter(|name| !computed_columns.contains(&name.as_str()) && !is_system_column(name))
            .cloned()
            .collect();
        let mut by_name: HashMap<String, Arc<Field>> =
            resolve_data_fields(&data_names, &self.base_schema)?
                .into_iter()
                .map(|f| (f.name().clone(), f))
                .collect();

        let mut fields: Vec<Arc<Field>> = Vec::with_capacity(ordered.len());
        for name in &ordered {
            if name == SCORE_COLUMN {
                fields.push(Arc::new(Field::new(SCORE_COLUMN, DataType::Float32, true)));
            } else if document_granularity.is_list_element() && name == DOC_INDEX_COL {
                fields.push(Arc::new(DOC_INDEX_FIELD.clone()));
            } else if is_system_column(name) {
                fields.push(Arc::new(Field::new(name.clone(), DataType::UInt64, true)));
            } else if let Some(field) = by_name.remove(&top_level_of(name)?) {
                // `remove` is what collapses a second mention of the same
                // parent (`meta.a` then `meta.c`) into the single merged field.
                fields.push(field);
            }
        }
        Ok((
            self.system_columns
                .append_row_address(Arc::new(Schema::new(fields)))?,
            data_names,
        ))
    }

    fn empty_plan(&self, schema: &SchemaRef) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::physical_plan::empty::EmptyExec;
        Ok(Arc::new(EmptyExec::new(schema.clone())))
    }
}

#[cfg(test)]
mod tombstone_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::mem_wal::index::IndexStore;
    use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
    use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
    use crate::dataset::{Dataset, WriteParams};
    use crate::index::DatasetIndexExt;
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::cast::AsArray;
    use arrow_array::{
        Array, BooleanArray, Float32Array, Int32Array, ListArray, RecordBatch, RecordBatchIterator,
        StringArray, UInt32Array,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_index::IndexType;
    use lance_index::scalar::inverted::query::{MatchQuery, Occur, Operator, PhraseQuery};
    use std::collections::HashMap;

    fn fts_schema() -> Arc<ArrowSchema> {
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);
        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("text", DataType::Utf8, true),
        ]))
    }

    /// Two independently searchable text columns, for cross-column queries.
    fn two_column_fts_schema() -> Arc<ArrowSchema> {
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);
        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("title", DataType::Utf8, true),
            Field::new("body", DataType::Utf8, true),
        ]))
    }

    fn make_two_column_batch(schema: &ArrowSchema, rows: &[(i32, &str, &str)]) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(
                    rows.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    rows.iter().map(|(_, t, _)| *t).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    rows.iter().map(|(_, _, b)| *b).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    }

    fn fts_tombstone_schema() -> Arc<ArrowSchema> {
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);
        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("text", DataType::Utf8, true),
            Field::new(crate::dataset::mem_wal::TOMBSTONE, DataType::Boolean, false),
        ]))
    }

    fn make_batch(schema: &ArrowSchema, ids: &[i32], texts: &[&str]) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from(texts.to_vec())),
            ],
        )
        .unwrap()
    }

    fn make_tombstone_batch(
        schema: &ArrowSchema,
        rows: &[(i32, Option<&str>, bool)],
    ) -> RecordBatch {
        let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
        let texts: Vec<Option<&str>> = rows.iter().map(|(_, text, _)| *text).collect();
        let tombstones: Vec<bool> = rows.iter().map(|(_, _, tombstone)| *tombstone).collect();
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
                Arc::new(BooleanArray::from(tombstones)),
            ],
        )
        .unwrap()
    }

    async fn write_dataset(uri: &str, batches: Vec<RecordBatch>) -> Dataset {
        let schema = batches[0].schema();
        let has_id = schema.column_with_name("id").is_some();
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema);
        let dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap();
        if has_id {
            crate::dataset::mem_wal::scanner::block_list::write_pk_sidecar(uri, &batches, &["id"])
                .await
                .unwrap();
        }
        dataset
    }

    /// `fts_schema` plus `meta: Struct<a: Int64, b: Utf8>`.
    fn nested_fts_schema() -> Arc<ArrowSchema> {
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
            Field::new("meta", DataType::Struct(nested_meta_fields()), true),
        ]))
    }

    fn nested_meta_fields() -> arrow_schema::Fields {
        arrow_schema::Fields::from(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ])
    }

    /// The children `meta` carries in `schema`, in order.
    fn meta_children(schema: &ArrowSchema) -> Vec<String> {
        let DataType::Struct(fields) = schema
            .field_with_name("meta")
            .expect("meta survived canonicalization")
            .data_type()
            .clone()
        else {
            panic!("meta is not a struct");
        };
        fields.iter().map(|f| f.name().clone()).collect()
    }

    /// The FTS planner builds its own canonical target, so it needs the same
    /// nested-path resolver as every other arm. A flat `field_with_name`
    /// lookup misses `meta.a` entirely and `project_to_canonical` then drops
    /// the column from every source — a silent truncation, since
    /// `validate_projection_names` accepts the name.
    #[tokio::test]
    async fn nested_projection_survives_fts_canonicalization() {
        let schema = nested_fts_schema();
        let meta = arrow_array::StructArray::new(
            nested_meta_fields(),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![10i64, 20])) as Arc<dyn Array>,
                Arc::new(StringArray::from(vec!["b_1", "b_2"])) as Arc<dyn Array>,
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["lance rocks", "unrelated"])),
                Arc::new(meta),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(indexes),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let projection = vec!["meta.a".to_string()];
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                Some(&projection),
            )
            .await
            .unwrap();

        assert_eq!(meta_children(&plan.schema()), vec!["a"]);

        let ctx = datafusion::prelude::SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1, "only id=1 contains 'lance'");
        let hit = batches.iter().find(|b| b.num_rows() > 0).unwrap();
        assert_eq!(meta_children(hit.schema_ref()), vec!["a"]);
        assert_eq!(
            hit.column_by_name("meta")
                .unwrap()
                .as_struct()
                .column_by_name("a")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap()
                .value(0),
            10
        );

        let zero_plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .limit(Some(0)),
                Some(0),
                Some(&projection),
            )
            .await
            .unwrap();
        assert_eq!(meta_children(&zero_plan.schema()), vec!["a"]);
        assert!(zero_plan.schema().column_with_name(SCORE_COLUMN).is_some());
        let zero_schema = zero_plan.schema();
        let batches: Vec<RecordBatch> = zero_plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            0
        );
        for batch in &batches {
            assert_eq!(batch.schema(), zero_schema);
        }
    }

    /// The no-source arm builds the same canonical target, so an empty result
    /// still reports the narrowed struct rather than dropping it.
    #[tokio::test]
    async fn empty_fts_plan_preserves_nested_projection() {
        let schema = nested_fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let projection = vec!["meta.a".to_string()];
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                Some(&projection),
            )
            .await
            .unwrap();

        assert_eq!(meta_children(&plan.schema()), vec!["a"]);
    }

    #[tokio::test]
    async fn rejects_missing_projection_column() {
        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let projection = vec!["missing".to_string()];
        let err = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                Some(&projection),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing-column projection error: {err}"
        );
    }

    #[test]
    fn resolves_document_granularity_from_memwal_indexes() {
        assert_eq!(
            resolve_document_granularity_from_candidates("tags", None, vec![]).unwrap(),
            DocumentGranularity::Row
        );
        assert_eq!(
            resolve_document_granularity_from_candidates(
                "tags",
                None,
                vec![DocumentGranularity::ListElement],
            )
            .unwrap(),
            DocumentGranularity::ListElement
        );
        assert!(
            resolve_document_granularity_from_candidates(
                "tags",
                Some(DocumentGranularity::Row),
                vec![DocumentGranularity::ListElement],
            )
            .unwrap_err()
            .to_string()
            .contains("different indexed granularity")
        );
        let both = vec![DocumentGranularity::Row, DocumentGranularity::ListElement];
        assert!(
            resolve_document_granularity_from_candidates("tags", None, both.clone())
                .unwrap_err()
                .to_string()
                .contains("ambiguous")
        );
        assert_eq!(
            resolve_document_granularity_from_candidates(
                "tags",
                Some(DocumentGranularity::ListElement),
                both,
            )
            .unwrap(),
            DocumentGranularity::ListElement
        );
        assert!(
            validate_source_document_granularities(
                "tags",
                DocumentGranularity::ListElement,
                &[
                    vec![DocumentGranularity::ListElement],
                    vec![DocumentGranularity::Row],
                ],
            )
            .unwrap_err()
            .to_string()
            .contains("incompatible indexed granularities")
        );
    }

    #[tokio::test]
    async fn memwal_rejects_list_element_without_a_list_path() {
        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance".to_string())
                .with_document_granularity(DocumentGranularity::ListElement),
        ));

        let error = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(1),
                None,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("has no List layer"), "{error}");
    }

    #[tokio::test]
    async fn active_element_document_search_returns_physical_ordinals() {
        use lance_index::scalar::inverted::InvertedIndexParams;

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);

        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("alpha");
        tags.values().append_value("beta gamma");
        tags.values().append_null();
        tags.values().append_value("beta");
        tags.append(true);
        tags.append(true);
        tags.values().append_value("beta");
        tags.append(true);
        let tags = tags.finish();
        let schema = Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("tags", tags.data_type().clone(), true),
        ]));
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(tags)],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes
            .add_fts_with_params(
                "tags_list_element_fts".to_string(),
                1,
                "tags".to_string(),
                InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
            )
            .unwrap();
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(indexes),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema.clone());
        let projection = vec!["id".to_string()];
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new_query(IndexFtsQuery::Match(MatchQuery::new(
                    "beta".to_string(),
                )))
                .with_column("tags".to_string())
                .unwrap(),
                Some(10),
                Some(&projection),
            )
            .await
            .unwrap();

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut hits = Vec::new();
        for batch in batches {
            let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
            let doc_indices = batch[DOC_INDEX_COL]
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            for row in 0..batch.num_rows() {
                let coordinate = doc_indices
                    .value(row)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .value(0);
                hits.push((ids.value(row), coordinate));
            }
        }
        hits.sort_unstable();
        assert_eq!(hits, vec![(1, 1), (1, 3), (3, 0)]);
    }

    #[tokio::test]
    async fn element_document_search_unions_base_and_active_sources() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::InvertedIndexParams;

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let schema = Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("tags", list_type, true),
        ]));

        let mut base_tags = ListBuilder::new(StringBuilder::new());
        base_tags.values().append_value("beta");
        base_tags.values().append_value("other");
        base_tags.append(true);
        let base_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(base_tags.finish()),
            ],
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(base_batch)], schema.clone()),
            &base_uri,
            None,
        )
        .await
        .unwrap();
        base_ds
            .create_index(
                &["tags"],
                IndexType::Inverted,
                Some("tags_list_element_fts".to_string()),
                &InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        let mut active_tags = ListBuilder::new(StringBuilder::new());
        active_tags.values().append_value("other");
        active_tags.values().append_value("beta");
        active_tags.append(true);
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(active_tags.finish()),
            ],
        )
        .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes
            .add_fts_with_params(
                "tags_list_element_fts".to_string(),
                1,
                "tags".to_string(),
                InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
            )
            .unwrap();
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: Arc::new(indexes),
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let projection = vec!["id".to_string(), DOC_INDEX_COL.to_string()];
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new_query(IndexFtsQuery::Match(MatchQuery::new(
                    "beta".to_string(),
                )))
                .with_column("tags".to_string())
                .unwrap(),
                Some(10),
                Some(&projection),
            )
            .await
            .unwrap();

        let ctx = datafusion::prelude::SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut hits = Vec::new();
        for batch in batches {
            let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
            let coordinates = batch[DOC_INDEX_COL]
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            for row in 0..batch.num_rows() {
                let coordinate = coordinates
                    .value(row)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .value(0);
                hits.push((ids.value(row), coordinate));
            }
        }
        hits.sort_unstable();
        assert_eq!(hits, vec![(1, 0), (2, 1)]);
    }

    #[tokio::test]
    async fn local_mode_unions_base_and_active_with_consistent_score_schema() {
        // Regression for the `_score` nullability mismatch between
        // FtsIndexExec (active arm) and FTS_SCHEMA (base/SSTable). The
        // active-only test below would not catch this — UnionExec rejects
        // schema-inequality, so we need at least one base + one active
        // source to exercise that code path.
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();

        // Base Lance dataset with FTS index on the `text` column.
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(
                &schema,
                &[1, 2],
                &["lance rocks", "unrelated text"],
            )],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // Active memtable with its own FTS index, containing a matching row.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(
            &schema,
            &[3, 4],
            &["lance memwal goes fast", "completely unrelated"],
        );
        batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce a base+active union plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        // Both base id=1 ("lance rocks") and active id=3 ("lance memwal ...")
        // should match. id=2 / id=4 do not contain "lance".
        assert!(
            total >= 2,
            "expected at least the 2 'lance' rows from base+active, got {total}"
        );

        // Both sources must agree on _score nullability — verifies the fix.
        let out = batches[0].schema();
        let score_field = out
            .field_with_name(SCORE_COLUMN)
            .expect("_score column missing from output");
        assert!(
            score_field.is_nullable(),
            "_score must be nullable to stay union-compatible across base+active"
        );

        // Sanity: ids contain at least one base hit (id=1) and one active hit (id=3).
        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        assert!(ids.contains(&1), "missing base hit id=1; got ids={ids:?}");
        assert!(ids.contains(&3), "missing active hit id=3; got ids={ids:?}");
    }

    /// A prefilter on a full-text search must drop hits failing the predicate
    /// from both the base arm (native scanner filter) and the active memtable
    /// arm (materialized-hit mask), even though they match the query text.
    #[tokio::test]
    async fn prefilter_drops_nonmatching_hits_across_base_and_active() {
        use crate::index::DatasetIndexExt;
        use datafusion::prelude::{col, lit};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();

        // Base rows 1 and 2 both contain "lance".
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(&schema, &[1, 2], &["lance one", "lance two"])],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // Active memtable rows 0 and 3 both contain "lance".
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(&schema, &[0, 3], &["lance zero", "lance three"]);
        batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            // `id >= 2` keeps base id=2 and active id=3; drops base id=1 and active id=0.
            .with_filter(Some(col("id").gt_eq(lit(2i32))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce a filtered base+active plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        ids.sort();
        assert_eq!(
            ids,
            vec![2, 3],
            "prefilter must keep only id>=2 across base (id=2) and active (id=3), \
            dropping base id=1 and active id=0; got {ids:?}"
        );
    }

    /// A predicate over several columns, one renamed since the generation was
    /// written, searches each column under the name the generation stores it.
    #[tokio::test]
    async fn a_cross_column_predicate_over_a_renamed_generation_searches_each_column() {
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use lance_core::datatypes::LANCE_FIELD_ID_KEY;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::query::{
            BooleanQuery, MatchQuery, MultiMatchQuery, Occur, PhraseQuery,
        };
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let stored_schema = two_column_fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();

        // The generation holds `title` and `body`, indexed under those names.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let mut gen1 = write_dataset(
            &gen1_uri,
            vec![make_two_column_batch(
                &stored_schema,
                &[(1, "alpha", "beta")],
            )],
        )
        .await;
        for column in ["title", "body"] {
            gen1.create_index(
                &[column],
                IndexType::Inverted,
                Some(format!("{column}_fts")),
                &InvertedIndexParams::default().with_position(true),
                false,
            )
            .await
            .unwrap();
        }

        // The table has since renamed `title` to `heading`. The id stays, which
        // is what lets the generation be recognised as holding the same column.
        let stamp = |name: &str, id: i32, nullable: bool| {
            Field::new(name, DataType::Utf8, nullable).with_metadata(HashMap::from([(
                LANCE_FIELD_ID_KEY.to_string(),
                id.to_string(),
            )]))
        };
        let mut pk_meta = HashMap::from([(LANCE_FIELD_ID_KEY.to_string(), "0".to_string())]);
        pk_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let table_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(pk_meta),
            stamp("heading", 1, true),
            stamp("body", 2, true),
        ]));

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector =
            LsmDataSourceCollector::without_base_table(base_uri.clone(), vec![snapshot]);
        let planner =
            LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], table_schema.clone())
                .with_identity_schema(Arc::clone(&table_schema));

        // One predicate over both fields, under the names the table uses now.
        let query = |in_heading: &str, in_body: &str| {
            FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (
                    Occur::Must,
                    MatchQuery::new(in_heading.to_string())
                        .with_column(Some("heading".to_string()))
                        .into(),
                ),
                (
                    Occur::Must,
                    MatchQuery::new(in_body.to_string())
                        .with_column(Some("body".to_string()))
                        .into(),
                ),
            ])))
        };

        // `heading` is the generation's `title`, so the row matches.
        assert_eq!(
            search_ids(&planner, query("alpha", "beta").query).await,
            vec![1]
        );
        // And not its `body`: `beta` is in `body` only.
        assert!(
            search_ids(&planner, query("beta", "beta").query)
                .await
                .is_empty()
        );
        // The same holds for a phrase, and for one text over both columns
        // inside a predicate (a top-level one is split per column first).
        let phrase = PhraseQuery::new("alpha".to_string()).with_column(Some("heading".to_string()));
        assert_eq!(search_ids(&planner, phrase.into()).await, vec![1]);
        let both = |text: &str| {
            IndexFtsQuery::Boolean(BooleanQuery::new(vec![(
                Occur::Must,
                MultiMatchQuery::try_new(text.to_string(), vec!["heading".into(), "body".into()])
                    .unwrap()
                    .into(),
            )]))
        };
        assert_eq!(search_ids(&planner, both("alpha")).await, vec![1]);
        assert_eq!(search_ids(&planner, both("beta")).await, vec![1]);
    }

    /// The SSTable arm must apply the filter as a true FTS prefilter, and that
    /// prefiltered candidate set must compose with cross-generation block-list
    /// filtering plus over-fetch. Gen 1's best predicate-matching hit (id=3) is
    /// superseded by gen 2; with over-fetch, gen 1 should still contribute id=4.
    #[tokio::test]
    async fn prefilter_on_sstable_composes_with_block_list() {
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use datafusion::prelude::{col, lit};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();

        // Gen 1: id=1 matches strongly but fails the predicate. id=3 matches
        // strongly but is stale (blocked by gen 2). id=4 is the next live
        // predicate match that only survives if the SSTable arm prefilters and
        // over-fetches before the block-list drops id=3.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let mut gen1 = write_dataset(
            &gen1_uri,
            vec![make_batch(
                &schema,
                &[1, 3, 4],
                &["lance lance lance lance", "lance lance lance", "lance"],
            )],
        )
        .await;
        gen1.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        // Gen 2: newer id=3 shadows gen 1's match but does not match the query.
        let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
        let mut gen2 =
            write_dataset(&gen2_uri, vec![make_batch(&schema, &[3], &["other text"])]).await;
        gen2.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![snapshot]);

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_filter(Some(col("id").gt_eq(lit(3i32))))
            .with_overfetch_factor(2.0);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                None,
            )
            .await
            .expect("planner should produce a filtered SSTable plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        assert_eq!(
            ids,
            vec![4],
            "SSTable FTS prefilter should return live id=4 after stale id=3 is blocked; got {ids:?}"
        );
    }

    #[rstest::rstest]
    #[case::unrelated_append(&[9], Some(1), 1)]
    #[case::one_stale(&[1], Some(2), 3)]
    #[case::two_stale(&[1, 2], Some(3), 7)]
    #[case::all_stale(&[1, 2, 3, 4], None, 11)]
    #[tokio::test]
    async fn bounded_base_fts_refills_after_shadowed_hits(
        #[case] newer_ids: &[i32],
        #[case] expected: Option<i32>,
        #[case] candidates: usize,
    ) {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let base_schema = fts_schema();
        let mem_schema = fts_tombstone_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());

        let base_rows = make_batch(
            &base_schema,
            &[1, 2, 3, 4],
            &[
                "lance lance lance lance",
                "lance lance lance x",
                "lance lance x x",
                "lance x x x",
            ],
        );
        let mut base = Dataset::write(
            RecordBatchIterator::new([Ok(base_rows)], base_schema.clone()),
            &base_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(base.get_fragments().len(), 2);
        base.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        let updates: Vec<_> = newer_ids
            .iter()
            .map(|&id| {
                if id == 9 {
                    (id, Some("other"), false)
                } else {
                    (id, None, true)
                }
            })
            .collect();
        let newer = make_tombstone_batch(&mem_schema, &updates);
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), 0)]);
        index_store.add_fts("text_fts".to_string(), 1, "text".to_string());
        let (batch_position, row_offset, _) = batch_store.append(newer.clone()).unwrap();
        index_store
            .insert_with_batch_position(&newer, row_offset, Some(batch_position))
            .unwrap();
        let index_store = Arc::new(index_store);

        let collector = LsmDataSourceCollector::new(Arc::new(base), vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: mem_schema,
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], base_schema);

        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                None,
            )
            .await
            .unwrap();
        let stream = plan
            .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let ids: Vec<_> = batches
            .iter()
            .flat_map(|batch| {
                batch["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ids, expected.into_iter().collect::<Vec<_>>());
        let mut metrics = Default::default();
        lance_datafusion::exec::collect_execution_metrics(plan.as_ref(), &mut metrics);
        assert_eq!(metrics.all_counts.get("candidates_read"), Some(&candidates));
    }

    #[rstest::rstest]
    #[case::unfiltered(false)]
    #[case::filtered(true)]
    #[tokio::test]
    async fn active_update_and_tombstone_mask_frozen_fts_hits(#[case] filtered: bool) {
        let base_schema = fts_schema();
        let mem_schema = fts_tombstone_schema();

        let frozen_batch = make_tombstone_batch(
            &mem_schema,
            &[
                (1, Some("lance stale update"), false),
                (2, Some("lance live"), false),
                (3, Some("lance deleted"), false),
            ],
        );
        let frozen_batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut frozen_index_store = IndexStore::new();
        frozen_index_store.enable_pk_index(&[("id".to_string(), 0)]);
        frozen_index_store.add_fts("text_fts".to_string(), 1, "text".to_string());
        let (frozen_batch_position, frozen_row_offset, _) =
            frozen_batch_store.append(frozen_batch.clone()).unwrap();
        frozen_index_store
            .insert_with_batch_position(
                &frozen_batch,
                frozen_row_offset,
                Some(frozen_batch_position),
            )
            .unwrap();

        let active_batch = make_tombstone_batch(
            &mem_schema,
            &[(1, Some("fresh other text"), false), (3, None, true)],
        );
        let active_batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut active_index_store = IndexStore::new();
        active_index_store.enable_pk_index(&[("id".to_string(), 0)]);
        active_index_store.add_fts("text_fts".to_string(), 1, "text".to_string());
        let (active_batch_position, active_row_offset, _) =
            active_batch_store.append(active_batch.clone()).unwrap();
        active_index_store
            .insert_with_batch_position(
                &active_batch,
                active_row_offset,
                Some(active_batch_position),
            )
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: active_batch_store,
                        index_store: Arc::new(active_index_store),
                        schema: mem_schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![InMemoryMemTableRef {
                        batch_store: frozen_batch_store,
                        index_store: Arc::new(frozen_index_store),
                        schema: mem_schema,
                        generation: 1,
                    }],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], base_schema)
            .with_filter(filtered.then(|| datafusion::prelude::col("id").is_not_null()));

        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                None,
            )
            .await
            .unwrap();
        let displayed = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(false)
            .to_string();
        assert_eq!(
            displayed.contains("FtsRefillExec"),
            !filtered,
            "{displayed}"
        );
        let stream = plan
            .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![2],
            "active update id=1 and tombstone id=3 must block stale frozen FTS hits; got {ids:?}"
        );
    }

    /// A single-column multi-match takes the same bound path as a plain match:
    /// without a primary key there is nothing to collapse by, and nothing that
    /// needs collapsing.
    #[rstest::rstest]
    #[case::match_query(false)]
    #[case::single_column_multi_match(true)]
    #[tokio::test]
    async fn active_filtered_search_without_pk_applies_small_limit_after_filter(
        #[case] multi_match: bool,
    ) {
        use datafusion::prelude::{col, lit};
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(
            &schema,
            &[1, 2, 3],
            &["lance", "lance filler", "lance filler filler"],
        );
        batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec![], schema)
            .with_filter(Some(col("id").gt_eq(lit(1i32))));
        let query = if multi_match {
            FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
                MultiMatchQuery::try_new("lance".to_string(), vec!["text".to_string()]).unwrap(),
            ))
        } else {
            FullTextSearchQuery::new("lance".to_string())
                .with_column("text".to_string())
                .unwrap()
        };
        let plan = planner
            .plan_search(query, Some(2), None)
            .await
            .expect("planner should produce an active-only filtered plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2],
            "no-PK filtered active search must apply the limit after filtering \
             and keep the top-scoring matching hits; got ids={ids:?}"
        );
    }

    /// `lance memwel` at distance 1 with AND keeps the row with both words and
    /// drops the one with only `lance`.
    #[tokio::test]
    async fn fuzzy_and_query_is_served_by_the_active_memtable() {
        use lance_index::scalar::inverted::query::{
            FtsQuery as IndexFtsQuery, MatchQuery, Operator,
        };

        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(&schema, &[1, 2], &["lance memwal", "lance other"]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec![], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance memwel".to_string())
                .with_operator(Operator::And)
                .with_fuzziness(Some(1)),
        ));

        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("fuzzy AND is served by the active memtable");
        let stream = plan
            .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(
            ids,
            vec![1],
            "only the row matching every fuzzy term survives"
        );
    }

    /// Fuzzy AND treats an indexed base row and an identical active row alike.
    #[rstest::rstest]
    #[case::fuzzy_and_matches_both_tiers("alphb beta", Some(1), 50, vec![1, 2])]
    #[case::auto_fuzziness_matches_both_tiers("alphb beta", None, 50, vec![1, 2])]
    #[case::exact_and_excludes_typo("alphb beta", Some(0), 50, vec![])]
    #[case::fuzzy_drops_stop_words("ALPHA the", Some(1), 50, vec![1, 2])]
    #[case::expansion_budget_spans_the_leaf("alpha beta", Some(1), 1, vec![])]
    #[tokio::test]
    async fn fuzzy_and_matches_identically_on_base_and_active(
        #[case] terms: &str,
        #[case] fuzziness: Option<u32>,
        #[case] max_expansions: usize,
        #[case] expected_ids: Vec<i32>,
    ) {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::query::Operator;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds =
            write_dataset(&base_uri, vec![make_batch(&schema, &[1], &["alpha beta"])]).await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(&schema, &[2], &["alpha beta"]);
        batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: Arc::new(indexes),
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new(terms.to_string())
                .with_fuzziness(fuzziness)
                .with_operator(Operator::And)
                .with_max_expansions(max_expansions),
        ));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                None,
            )
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = plan
            .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, expected_ids);
    }

    #[tokio::test]
    async fn base_only_boolean_query_uses_dataset_scanner_support() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::query::{
            BooleanQuery, FtsQuery as IndexFtsQuery, MatchQuery, Occur,
        };
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(
                &schema,
                &[1, 2],
                &["lance rocks", "unrelated text"],
            )],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());
        let collector = LsmDataSourceCollector::new(base_ds, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(
            vec![(Occur::Must, MatchQuery::new("lance".to_string()).into())],
        )));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .expect("base-only boolean query should be delegated to dataset scanner");
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(ids, vec![1]);
    }

    /// An active memtable with no FTS index on the column is now indexed for
    /// the query rather than skipped, so a boolean query reaches it. This
    /// memtable's row carries none of the query's terms, so the answer is
    /// unchanged — what changed is that it was actually searched.
    #[tokio::test]
    async fn boolean_query_searches_active_memtable_without_a_maintained_fts_index() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::query::{
            BooleanQuery, FtsQuery as IndexFtsQuery, MatchQuery, Occur,
        };
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(
                &schema,
                &[1, 2],
                &["lance rocks", "unrelated text"],
            )],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let active_batch = make_batch(&schema, &[99], &["active text has no fts index"]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);
        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(
            vec![(Occur::Must, MatchQuery::new("lance".to_string()).into())],
        )));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .expect("an unmaintained column must be indexed for the query, not skipped");
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(ids, vec![1]);
    }

    /// A boolean query has to reach the active memtable, not just the base
    /// table, and every clause has to survive the trip: the MUST clause selects
    /// and the MUST_NOT clause excludes, on memtable rows as much as base rows.
    ///
    /// Before this, `local_fts_query` refused any compound query outright, so a
    /// memtable holding an FTS index on the searched column made the whole
    /// query fail — and the LSM validator rejected it one layer up.
    #[tokio::test]
    async fn boolean_query_reaches_the_active_memtable() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::query::{
            BooleanQuery, FtsQuery as IndexFtsQuery, MatchQuery, Occur,
        };
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(
                &schema,
                &[1, 2],
                &["lance rocks", "unrelated text"],
            )],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // Active memtable with its own FTS index on the searched column: one
        // row the query should keep, one the MUST_NOT clause should drop.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(&schema, &[10, 11], &["lance memwal", "lance beta"]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);
        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let leaf = |terms: &str| IndexFtsQuery::from(MatchQuery::new(terms.to_string()));
        let query =
            FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, leaf("lance")),
                (Occur::MustNot, leaf("beta")),
            ])));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .expect("an active memtable with an FTS index must serve a boolean query");
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 10],
            "id=1 from base and id=10 from the memtable match MUST 'lance'; \
             id=2 lacks it and id=11 is excluded by MUST_NOT 'beta'"
        );
    }

    /// An FTS index the write spec does not maintain used to make the active
    /// memtable contribute nothing — `empty_plan()`, not an error — so the query
    /// returned a base-only answer under a plan that said it consulted the
    /// memtable. Index the visible prefix for the query instead.
    #[tokio::test]
    async fn unmaintained_column_is_indexed_for_the_query() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(&schema, &[1, 2], &["lance rocks", "unrelated"])],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // PK index maintained, FTS index not — the shape you get when the FTS
        // index is built after `set_lsm_write_spec`.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let active_batch = make_batch(&schema, &[10, 11], &["lance in memtable", "no match here"]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);
        assert!(
            indexes.fts_granularities_on("text").is_empty(),
            "precondition: the memtable maintains no FTS index on the column"
        );

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Match(MatchQuery::new(
            "lance".to_string(),
        )));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 10],
            "id=10 lives only in the memtable and matches 'lance'; without a \
             transient index the arm contributes nothing and only id=1 comes back"
        );
    }

    /// The transient index has to inherit the persisted index's analyzer and
    /// positional settings, not defaults. Positions are the sharpest case:
    /// `InvertedIndexParams::default()` has `with_position = false`, so a phrase
    /// that matches in base silently matches nothing in the active prefix —
    /// fewer rows, no error. Tokenizer settings diverge the same way.
    #[tokio::test]
    async fn transient_index_inherits_persisted_index_params() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::query::PhraseQuery;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(&schema, &[1, 2], &["lance rocks", "unrelated"])],
        )
        .await;
        // Built *with* positions, so phrase is a supported query on this table.
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default().with_position(true),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let active_batch = make_batch(&schema, &[10], &["lance rocks in memtable"]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Phrase(PhraseQuery::new(
            "lance rocks".to_string(),
        )));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 10],
            "id=10 carries the phrase in the memtable; a default-params transient \
             index has no positions and drops it"
        );
    }

    /// Row and list-element indexes may coexist on one column with *different*
    /// settings, and the query selects between them by its resolved
    /// granularity. Taking whichever index came first would rebuild the
    /// transient arm against the wrong contract — here the row index has no
    /// positions, so a list-element phrase query would analyze the active rows
    /// positionlessly and silently match nothing.
    #[tokio::test]
    async fn transient_index_uses_params_for_selected_granularity() {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::InvertedIndexParams;
        use lance_index::scalar::inverted::query::PhraseQuery;

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let schema = Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("tags", list_type, true),
        ]));

        let mut base_tags = ListBuilder::new(StringBuilder::new());
        base_tags.values().append_value("lance rocks");
        base_tags.append(true);
        let base_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(base_tags.finish()),
            ],
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(base_batch)], schema.clone()),
            &base_uri,
            None,
        )
        .await
        .unwrap();
        // Row index first, without positions; list-element index second, with.
        // Order matters: a first-match lookup picks the positionless one.
        base_ds
            .create_index(
                &["tags"],
                IndexType::Inverted,
                Some("tags_row_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        base_ds
            .create_index(
                &["tags"],
                IndexType::Inverted,
                Some("tags_element_fts".to_string()),
                &InvertedIndexParams::default()
                    .with_position(true)
                    .document_granularity(DocumentGranularity::ListElement),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // Precondition: both granularities really do coexist, with different
        // positional settings, or this test proves nothing.
        let row = load_fts_tokenizer_params(&base_ds, "tags", DocumentGranularity::Row, None)
            .await
            .unwrap()
            .expect("row index");
        let element =
            load_fts_tokenizer_params(&base_ds, "tags", DocumentGranularity::ListElement, None)
                .await
                .unwrap()
                .expect("list-element index");
        assert!(!row.has_positions(), "row index must lack positions");
        assert!(element.has_positions(), "element index must have positions");

        // Active memtable with no maintained FTS index on the column.
        let mut active_tags = ListBuilder::new(StringBuilder::new());
        active_tags.values().append_value("lance rocks");
        active_tags.append(true);
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10])),
                Arc::new(active_tags.finish()),
            ],
        )
        .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Phrase(
            PhraseQuery::new("lance rocks".to_string())
                .with_document_granularity(DocumentGranularity::ListElement),
        ));
        let plan = planner
            .plan_search(
                query.with_column("tags".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(
            ids,
            vec![1, 10],
            "id=10 is in the memtable; rebuilding against the row index's \
             positionless settings drops it"
        );
    }

    /// An empty memtable pays nothing: there is nothing to index, so the arm
    /// stays empty rather than building a tokenizer pool over no rows.""""""
    #[tokio::test]
    async fn empty_memtable_builds_no_transient_index() {
        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let indexes = Arc::new(indexes);
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Match(MatchQuery::new(
            "lance".to_string(),
        )));
        let plan = planner
            .plan_search(
                query.with_column("text".to_string()).unwrap(),
                Some(10),
                Some(&["id".to_string()]),
            )
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    }

    /// A multi-match decomposes per leaf only when its leaves span columns.
    /// Naming one column — through however many leaves — it is a single-index
    /// query and stays on the bound path, which needs no primary key.
    #[rstest::rstest]
    #[case::one_leaf(vec!["text"], false)]
    #[case::two_leaves_one_column(vec!["text", "text"], false)]
    #[case::one_leaf_per_column(vec!["title", "body"], true)]
    #[case::mixed(vec!["title", "title", "body"], true)]
    fn multi_match_decomposes_only_when_it_spans_columns(
        #[case] leaves: Vec<&str>,
        #[case] spans_columns: bool,
    ) {
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let multi = MultiMatchQuery::try_new(
            "lance".to_string(),
            leaves.iter().map(|leaf| leaf.to_string()).collect(),
        )
        .unwrap();
        match fts_plan_shape(&IndexFtsQuery::MultiMatch(multi)).unwrap() {
            FtsPlanShape::Bound(columns) => {
                assert!(!spans_columns, "expected one arm per leaf for {leaves:?}");
                assert_eq!(columns, vec![leaves[0].to_string()]);
            }
            FtsPlanShape::PerColumn(arms) => {
                assert!(spans_columns, "expected the bound path for {leaves:?}");
                assert_eq!(
                    arms.iter()
                        .map(|(column, _)| column.as_str())
                        .collect::<Vec<_>>(),
                    leaves
                );
            }
        }
    }

    /// Two leaves on one column evaluate whole on the bound path, each row
    /// scored by its best leaf — the same rows and scores as the dominating
    /// leaf alone.
    #[tokio::test]
    async fn single_column_multi_match_scores_each_row_by_its_best_leaf() {
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_batch(
            &schema,
            &[1, 2, 3],
            &["lance rocks", "lance lance", "nothing"],
        );
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let ctx = datafusion::prelude::SessionContext::new();
        let scores_for = |query: FullTextSearchQuery| {
            let planner = &planner;
            let ctx = &ctx;
            async move {
                let plan = planner
                    .plan_search(query, Some(10), Some(&["id".to_string()]))
                    .await
                    .expect("plans");
                let batches: Vec<RecordBatch> = plan
                    .execute(0, ctx.task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let mut scores: Vec<(i32, f32)> = batches
                    .iter()
                    .flat_map(|batch| {
                        let ids = batch
                            .column_by_name("id")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap();
                        let scores = batch
                            .column_by_name(SCORE_COLUMN)
                            .unwrap()
                            .as_any()
                            .downcast_ref::<Float32Array>()
                            .unwrap();
                        (0..batch.num_rows())
                            .map(|i| (ids.value(i), scores.value(i)))
                            .collect::<Vec<_>>()
                    })
                    .collect();
                scores.sort_by_key(|(id, _)| *id);
                scores
            }
        };

        let multi = MultiMatchQuery::try_new(
            "lance".to_string(),
            vec!["text".to_string(), "text".to_string()],
        )
        .unwrap()
        .try_with_boosts(vec![1.0, 2.0])
        .unwrap();
        let fused = scores_for(FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            multi,
        )))
        .await;
        let dominating = scores_for(FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance".to_string())
                .with_column(Some("text".to_string()))
                .with_boost(2.0),
        )))
        .await;

        assert_eq!(
            fused.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![1, 2],
            "each matching row once; id=3 matches nothing"
        );
        assert_eq!(fused.len(), dominating.len());
        for ((id, fused_score), (_, dominating_score)) in fused.iter().zip(&dominating) {
            assert!(
                (fused_score - dominating_score).abs() < 1e-6,
                "id={id}: best-leaf score {fused_score} != boost-2 leaf alone {dominating_score}"
            );
        }
    }

    /// A multi-match below the root is one clause of the enclosing tree. The
    /// memtable scores it as a best-child node and routes each leaf to its own
    /// column's index, so a MUST over it excludes what MUST_NOT names.
    #[tokio::test]
    async fn nested_multi_match_reaches_the_active_memtable() {
        use lance_index::scalar::inverted::query::{BooleanQuery, MultiMatchQuery, Occur};

        let schema = two_column_fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("title_fts".to_string(), 1, "title".to_string());
        indexes.add_fts("body_fts".to_string(), 2, "body".to_string());
        let active_batch = make_two_column_batch(
            &schema,
            &[
                (1, "lance title", "unrelated body"),  // title only
                (2, "unrelated title", "lance body"),  // body only
                (3, "lance title", "lance body"),      // both -> once
                (4, "spam lance title", "lance body"), // excluded by MUST_NOT
                (5, "nothing", "nothing"),             // neither
            ],
        );
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let multi = IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        );
        let spam = IndexFtsQuery::Match(
            MatchQuery::new("spam".to_string()).with_column(Some("title".to_string())),
        );
        let query =
            FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, multi),
                (Occur::MustNot, spam),
            ])));
        let plan = planner
            .plan_search(query, Some(10), Some(&["id".to_string()]))
            .await
            .expect("a boolean over a multi-match must plan");
        let ctx = datafusion::prelude::SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "both columns searched through the nested multi-match, id=4 excluded, id=3 once"
        );
    }

    /// A column with no FTS index is served by a transient index over the
    /// visible prefix. The base answers a phrase there from a flat scan, so the
    /// transient index has to carry positions or every phrase hit in fresh rows
    /// is silently lost while a plain match on the same rows succeeds.
    #[tokio::test]
    async fn phrase_over_an_unindexed_column_reaches_the_active_memtable() {
        use lance_index::scalar::inverted::query::PhraseQuery;

        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        // Deliberately no FTS index on `text`.
        let active_batch = make_batch(
            &schema,
            &[1, 2, 3],
            &["alpha prose here", "prose alpha reversed", "nothing"],
        );
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let ctx = datafusion::prelude::SessionContext::new();
        let ids_for = |query: FullTextSearchQuery| {
            let planner = &planner;
            let ctx = &ctx;
            async move {
                let plan = planner
                    .plan_search(query, Some(10), Some(&["id".to_string()]))
                    .await
                    .expect("plans");
                let batches: Vec<RecordBatch> = plan
                    .execute(0, ctx.task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let mut ids: Vec<i32> = batches
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column_by_name("id")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .values()
                            .to_vec()
                    })
                    .collect();
                ids.sort_unstable();
                ids
            }
        };

        let matched = ids_for(FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("alpha".to_string()).with_column(Some("text".to_string())),
        )))
        .await;
        assert_eq!(
            matched,
            vec![1, 2],
            "precondition: the transient index serves a match"
        );

        let phrase = ids_for(FullTextSearchQuery::new_query(IndexFtsQuery::Phrase(
            PhraseQuery::new("alpha prose".to_string()).with_column(Some("text".to_string())),
        )))
        .await;
        assert_eq!(
            phrase,
            vec![1],
            "the phrase matches row 1 only; row 2 carries the terms reversed"
        );
    }

    #[rstest::rstest]
    #[case::maintained(true)]
    #[case::transient(false)]
    #[tokio::test]
    async fn memwal_phrase_positions_match_flat(#[case] maintained: bool) {
        let schema = fts_schema();
        let batch = make_batch(
            &schema,
            &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[
                "alpha beta beta delta gamma",
                "alpha beta gamma",
                "alpha beta delta gamma",
                "alpha beta delta epsilon gamma",
                "alpha beta alpha beta delta gamma",
                "alpha beta delta beta delta gamma",
                "alpha beta beta beta filler gamma",
                "alpha beta gamma delta gamma",
                "gamma beta alpha",
            ],
        );
        let params = InvertedIndexParams::default().with_position(true);
        let mut flat = write_dataset(
            "memory://",
            vec![make_batch(&schema, &[99], &["unrelated"])],
        )
        .await;
        flat.create_index(&["text"], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();
        // Appended rows run through the flat scanner with the index's analyzer.
        flat.append(
            RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
            None,
        )
        .await
        .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        if maintained {
            indexes
                .add_fts_with_params("text_fts".to_string(), 1, "text".to_string(), params)
                .unwrap();
        }
        let (_, row_offset, batch_position) = batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, row_offset, Some(batch_position))
            .unwrap();
        let collector = LsmDataSourceCollector::without_base_table("memory://".to_string(), vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(indexes),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        for (phrase, slop, expected) in [
            ("alpha beta gamma", 1, &[1, 2, 3, 5, 8][..]),
            ("alpha beta gamma", 0, &[2, 8][..]),
            ("alpha the beta gamma", 1, &[1, 5, 6, 7][..]),
            ("alpha beta the the gamma", 0, &[1, 4, 8][..]),
            ("beta beta gamma", 1, &[1, 5, 6, 7][..]),
            ("beta gamma", 1, &[1, 2, 3, 5, 6, 7, 8][..]),
            ("beta gamma", 0, &[2, 8][..]),
        ] {
            let query = IndexFtsQuery::Phrase(
                PhraseQuery::new(phrase.to_string())
                    .with_column(Some("text".to_string()))
                    .with_slop(slop),
            );
            let flat_batch = flat
                .scan()
                .full_text_search(FullTextSearchQuery::new_query(query.clone()))
                .unwrap()
                .project(&["id"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let mut flat_ids = flat_batch["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .to_vec();
            flat_ids.sort_unstable();
            assert_eq!(flat_ids, expected, "flat: {phrase:?}, slop={slop}");
            assert_eq!(
                search_ids(&planner, query).await,
                expected,
                "MemWAL: {phrase:?}, slop={slop}"
            );
        }
    }

    /// A multi-match reaches the active memtable across every queried column,
    /// and a row matching in more than one is returned once rather than per
    /// column.
    #[tokio::test]
    async fn multi_match_searches_every_column_and_collapses_duplicates() {
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let schema = two_column_fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("title_fts".to_string(), 1, "title".to_string());
        indexes.add_fts("body_fts".to_string(), 2, "body".to_string());
        let active_batch = make_two_column_batch(
            &schema,
            &[
                (1, "lance title", "unrelated body"), // title only
                (2, "unrelated title", "lance body"), // body only
                (3, "lance title", "lance body"),     // both -> must appear once
                (4, "nothing", "nothing"),            // neither
            ],
        );
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let query = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        ));
        let plan = planner
            .plan_search(query, Some(10), Some(&["id".to_string()]))
            .await
            .expect("a cross-column multi-match must plan");
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            vec![1, 2, 3],
            "every column must be searched; id=4 matches neither"
        );
        assert_eq!(
            ids.len(),
            3,
            "id=3 matches in both columns and must collapse to one row, got {ids:?}"
        );
    }

    /// The top-k is over *rows*, so the cut has to happen after duplicates
    /// collapse. Cutting the union to `k` field hits first lets one row that
    /// ranks highly in several fields spend the whole budget on itself, and the
    /// query returns fewer than `k` rows while more matching rows exist.
    #[tokio::test]
    async fn cross_column_limit_counts_rows_not_field_hits() {
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let schema = two_column_fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("title_fts".to_string(), 1, "title".to_string());
        indexes.add_fts("body_fts".to_string(), 2, "body".to_string());
        let active_batch = make_two_column_batch(
            &schema,
            &[
                // Ranks top in both fields, so it occupies two of the union's
                // slots on its own.
                (3, "lance lance lance", "lance lance lance"),
                (1, "lance title", "unrelated body"),
                (2, "unrelated title", "lance body"),
            ],
        );
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        ));
        let plan = planner
            .plan_search(query, Some(2), Some(&["id".to_string()]))
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(
            ids.len(),
            2,
            "limit 2 must return two distinct rows, got {ids:?}"
        );
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 2, "rows must be distinct, got {ids:?}");

        let zero_query = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        ))
        .limit(Some(0));
        let zero_plan = planner
            .plan_search(zero_query, Some(0), Some(&["id".to_string()]))
            .await
            .unwrap();
        assert_eq!(
            zero_plan
                .properties()
                .output_partitioning()
                .partition_count(),
            1,
            "the zero-candidate plan must keep the sort's single-partition contract"
        );
        assert!(zero_plan.schema().column_with_name(SCORE_COLUMN).is_some());
        let zero_schema = zero_plan.schema();
        let batches: Vec<RecordBatch> = zero_plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            0
        );
        for batch in &batches {
            assert_eq!(batch.schema(), zero_schema);
        }
    }

    /// The query is the only source of the columns to search, so an unbound one
    /// is a caller error rather than something to fill in from the sources: the
    /// fresh tier may carry no base table, and a memtable's inverted indexes are
    /// built on demand rather than declared up front.
    #[tokio::test]
    async fn unbound_query_columns_are_refused() {
        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let err = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string()),
                Some(10),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("name the columns to search"),
            "unexpected unbound-column error: {err}"
        );
    }

    /// Without a primary key there is no identity to collapse field hits by, so
    /// the query is refused rather than returning one row per matching field.
    #[tokio::test]
    async fn cross_column_without_a_primary_key_is_refused() {
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let schema = two_column_fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec![], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                vec!["title".to_string(), "body".to_string()],
            )
            .unwrap(),
        ));
        let err = planner
            .plan_search(query, Some(10), Some(&["id".to_string()]))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("requires a primary key"),
            "unexpected error: {err}"
        );
    }

    /// A list-element leaf makes one arm carry `_doc_index` and the other not.
    /// Refuse it before building the union: the on-disk cross-column contract
    /// is row documents only.
    #[tokio::test]
    async fn cross_column_list_element_granularity_is_refused() {
        use lance_index::scalar::inverted::query::{MatchQuery, MultiMatchQuery};

        let schema = two_column_fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        let mut multi = MultiMatchQuery::try_new(
            "lance".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap();
        multi.match_queries[1] = MatchQuery::new("lance".to_string())
            .with_column(Some("body".to_string()))
            .with_document_granularity(DocumentGranularity::ListElement);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(multi));
        let err = planner
            .plan_search(query, Some(10), Some(&["id".to_string()]))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("row documents only"),
            "unexpected error: {err}"
        );
    }

    /// The implicit case the explicit-request guard cannot see: a default
    /// multi-match names no granularity, so nothing is rejected up front, and
    /// if every column carries a list-element index each arm resolves to
    /// `ListElement` on its own. Their schemas then *agree*, so a
    /// schema-equality check passes too — and the collapse would key element
    /// hits by row primary key, dropping every matching element of a row but
    /// one.
    #[tokio::test]
    async fn cross_column_implicit_list_element_granularity_is_refused() {
        use lance_index::scalar::inverted::InvertedIndexParams;
        use lance_index::scalar::inverted::query::MultiMatchQuery;

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_meta);
        let list_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let schema = Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("tags", list_type.clone(), true),
            Field::new("notes", list_type, true),
        ]));

        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("lance");
        tags.append(true);
        let mut notes = ListBuilder::new(StringBuilder::new());
        notes.values().append_value("lance");
        notes.append(true);
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(tags.finish()),
                Arc::new(notes.finish()),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        for (name, field_id, column) in [
            ("tags_element_fts", 1, "tags"),
            ("notes_element_fts", 2, "notes"),
        ] {
            indexes
                .add_fts_with_params(
                    name.to_string(),
                    field_id,
                    column.to_string(),
                    InvertedIndexParams::default()
                        .document_granularity(DocumentGranularity::ListElement),
                )
                .unwrap();
        }
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);

        // No explicit granularity: both arms resolve to ListElement themselves.
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                vec!["tags".to_string(), "notes".to_string()],
            )
            .unwrap(),
        ));
        let err = planner
            .plan_search(query, Some(10), Some(&["id".to_string()]))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("row documents only"),
            "unexpected error: {err}"
        );
    }

    /// Rows and their `_score`s from a cross-column plan over the standard
    /// two-column fixture, in plan order.
    async fn run_cross_column(
        rows: &[(i32, &str, &str)],
        indexed_columns: &[&str],
        query: IndexFtsQuery,
        limit: usize,
    ) -> Vec<(i32, f32)> {
        let schema = two_column_fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        for column in indexed_columns {
            let field_id = match *column {
                "title" => 1,
                "body" => 2,
                other => panic!("unknown fixture column '{other}'"),
            };
            indexes.add_fts(format!("{column}_fts"), field_id, column.to_string());
        }
        let active_batch = make_two_column_batch(&schema, rows);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        search(&planner, query, limit, Some(&["id".to_string()]))
            .await
            .iter()
            .flat_map(|batch| {
                let ids = batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                let scores = batch
                    .column_by_name(SCORE_COLUMN)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::Float32Array>()
                    .unwrap();
                (0..batch.num_rows())
                    .map(|row| (ids.value(row), scores.value(row)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn match_leaf(terms: &str, column: &str) -> IndexFtsQuery {
        use lance_index::scalar::inverted::query::MatchQuery;
        IndexFtsQuery::Match(
            MatchQuery::new(terms.to_string()).with_column(Some(column.to_string())),
        )
    }

    /// A MUST spanning columns is an intersection: the row has to match in
    /// *both* fields. Decomposing it into per-column arms and unioning them —
    /// the way a multi-match decomposes — would return rows matching in only
    /// one, which is a different query.
    #[tokio::test]
    async fn cross_column_boolean_must_intersects_the_columns() {
        use lance_index::scalar::inverted::query::{BooleanQuery, Occur};

        let results = run_cross_column(
            &[
                (1, "alpha title", "beta body"),
                (2, "alpha title", "unrelated body"),
                (3, "unrelated title", "beta body"),
                (4, "unrelated title", "unrelated body"),
            ],
            &["title", "body"],
            IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, match_leaf("alpha", "title")),
                (Occur::Must, match_leaf("beta", "body")),
            ])),
            10,
        )
        .await;
        let ids: Vec<i32> = results.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![1],
            "only the row matching in both columns satisfies a cross-column MUST"
        );
    }

    /// The MUST_NOT clause reaches across columns too: a row matching the
    /// excluded term in the *other* field is dropped. This is the hazard the
    /// sophon-side fragment descent used to invert — arming only the MUST_NOT
    /// clause returns exactly the rows the caller asked to leave out.
    #[tokio::test]
    async fn cross_column_boolean_must_not_excludes_across_columns() {
        use lance_index::scalar::inverted::query::{BooleanQuery, Occur};

        let results = run_cross_column(
            &[
                (1, "alpha title", "beta body"),
                (2, "alpha title", "unrelated body"),
            ],
            &["title", "body"],
            IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, match_leaf("alpha", "title")),
                (Occur::MustNot, match_leaf("beta", "body")),
            ])),
            10,
        )
        .await;
        let ids: Vec<i32> = results.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![2], "id=1 carries the excluded term in `body`");
    }

    /// A boost demotes rather than drops: the row matching the negative clause
    /// in the other column still comes back, ranked below the one that does
    /// not. Dropping it would be a boolean MUST_NOT, a different query.
    #[tokio::test]
    async fn cross_column_boost_demotes_rather_than_drops() {
        use lance_index::scalar::inverted::query::BoostQuery;

        let results = run_cross_column(
            &[
                (1, "alpha title", "beta body"),
                (2, "alpha title", "unrelated body"),
            ],
            &["title", "body"],
            IndexFtsQuery::Boost(BoostQuery::new(
                match_leaf("alpha", "title"),
                match_leaf("beta", "body"),
                Some(1.0),
            )),
            10,
        )
        .await;
        let ids: Vec<i32> = results.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![2, 1],
            "both rows come back, and the demoted one ranks last"
        );
        let demoted = results.iter().find(|(id, _)| *id == 1).unwrap().1;
        let kept = results.iter().find(|(id, _)| *id == 2).unwrap().1;
        assert!(
            demoted < kept,
            "the negative clause must subtract from the score: {demoted} vs {kept}"
        );
    }

    /// A column outside the maintained set still contributes: the transient
    /// store covers every queried column, so the clause on `body` is evaluated
    /// rather than silently matching nothing — which on a MUST would empty the
    /// whole result.
    #[tokio::test]
    async fn cross_column_builds_transient_indexes_for_unmaintained_columns() {
        use lance_index::scalar::inverted::query::{BooleanQuery, Occur};

        let results = run_cross_column(
            &[
                (1, "alpha title", "beta body"),
                (2, "alpha title", "unrelated body"),
            ],
            // `body` has no maintained in-memory index.
            &["title"],
            IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, match_leaf("alpha", "title")),
                (Occur::Must, match_leaf("beta", "body")),
            ])),
            10,
        )
        .await;
        let ids: Vec<i32> = results.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![1],
            "the unmaintained column must still be searched"
        );
    }

    /// A leaf naming no column cannot be routed: once the tree spans fields
    /// there is no single index to fall back to, and binding it to one of the
    /// others would silently answer a different query. Refused at planning.
    #[tokio::test]
    async fn cross_column_unbound_leaf_is_refused() {
        use lance_index::scalar::inverted::query::{BooleanQuery, MatchQuery, Occur};

        let schema = two_column_fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("title_fts".to_string(), 1, "title".to_string());
        indexes.add_fts("body_fts".to_string(), 2, "body".to_string());
        let active_batch = make_two_column_batch(&schema, &[(1, "alpha title", "beta body")]);
        let (_, row_offset, batch_position) = batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, row_offset, Some(batch_position))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query =
            FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, match_leaf("alpha", "title")),
                (
                    Occur::Must,
                    IndexFtsQuery::Match(MatchQuery::new("beta".to_string())),
                ),
            ])));
        let err = planner
            .plan_search(query, Some(10), Some(&["id".to_string()]))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("name the columns to search"),
            "unexpected error for an unbound leaf: {err}"
        );
    }

    /// The base arm must apply the filter as a true *prefilter*, not a
    /// post-filter on the BM25 top-k. With `k = 1` and the higher-scoring base
    /// doc failing the predicate, a post-filter would return zero rows; a
    /// prefilter restricts BM25 to matching rows and returns the lower-scoring
    /// match. Regression for a missing `scanner.prefilter(true)` on the base arm.
    #[tokio::test]
    async fn prefilter_on_base_is_not_a_lossy_postfilter() {
        use crate::index::DatasetIndexExt;
        use datafusion::prelude::{col, lit};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();

        // id=1 is a short doc ("lance") so it scores higher under BM25 length
        // normalization; id=2 buries "lance" among filler so it scores lower.
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_batch(
                &schema,
                &[1, 2],
                &["lance", "lance filler filler filler filler filler"],
            )],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // Base-only collector (no in-memory memtables): isolates the base arm.
        let collector = LsmDataSourceCollector::new(base_ds, vec![]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            // Keeps only id=2, which is the *lower*-scoring match. A post-filter
            // on the top-1 (id=1) would drop everything.
            .with_filter(Some(col("id").gt_eq(lit(2i32))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                None,
            )
            .await
            .expect("planner should produce a filtered base plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        assert_eq!(
            ids,
            vec![2],
            "prefilter must return the lower-scoring match id=2, not post-filter \
             the top-1 (id=1) down to nothing; got {ids:?}"
        );
    }

    /// The active memtable FTS arm must also apply the predicate before its
    /// top-k cap. With `k = 1` and the higher-scoring active doc failing the
    /// predicate, pushing the limit into the index would return zero rows.
    #[tokio::test]
    async fn prefilter_on_active_is_not_a_lossy_postfilter() {
        use datafusion::prelude::{col, lit};

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
            Field::new("status", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![
                    "lance",
                    "lance filler filler filler filler filler",
                ])),
                Arc::new(StringArray::from(vec!["archived", "active"])),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_filter(Some(col("status").eq(lit("active"))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                None,
            )
            .await
            .expect("planner should produce a filtered active plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        assert_eq!(
            ids,
            vec![2],
            "active FTS prefilter must return the lower-scoring matching row, \
             not post-filter the top-1 down to nothing; got {ids:?}"
        );
    }

    /// The active FTS arm must also avoid capping before newest-PK filtering.
    /// A stale high-scoring hit can be removed by `FtsIndexExec`; a lower
    /// scoring live hit must still be available for the final global top-k.
    #[tokio::test]
    async fn active_limit_applies_after_newest_pk_recency_filter() {
        use datafusion::prelude::{col, lit};

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
            Field::new("status", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 1])),
                Arc::new(StringArray::from(vec![
                    "lance",
                    "lance filler filler filler filler filler",
                    "other text",
                ])),
                Arc::new(StringArray::from(vec!["active", "active", "active"])),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_filter(Some(col("status").eq(lit("active"))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(1),
                None,
            )
            .await
            .expect("planner should produce a filtered active plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        assert_eq!(
            ids,
            vec![2],
            "active FTS limit must apply after newest-PK filtering; got {ids:?}"
        );
    }

    /// An in-memtable update whose *newest* version fails the prefilter must
    /// exclude the PK, not leak the stale older hit that still passes. Both
    /// versions of pk=5 match the query text "lance", but only the older one is
    /// "active"; the current version is "archived" and must be dropped.
    /// Regression for filter-before-dedup on the active FTS arm.
    #[tokio::test]
    async fn prefilter_excludes_pk_whose_newest_version_fails() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use arrow_schema::{DataType, Field};
        use datafusion::prelude::{col, lit};

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
            Field::new("status", DataType::Utf8, false),
        ]));
        let make_row = |statuses: &[&str]| -> RecordBatch {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![5; statuses.len()])),
                    Arc::new(StringArray::from(vec!["lance text"; statuses.len()])),
                    Arc::new(StringArray::from(statuses.to_vec())),
                ],
            )
            .unwrap()
        };

        // Base unindexed → contributes nothing; isolate the active arm.
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let base_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![999])),
                Arc::new(StringArray::from(vec!["unrelated"])),
                Arc::new(StringArray::from(vec!["active"])),
            ],
        )
        .unwrap();
        let base_ds = Arc::new(write_dataset(&base_uri, vec![base_batch]).await);

        // Active memtable: pk=5 appended twice (active then archived), both "lance".
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_row(&["active", "archived"]);
        batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_filter(Some(col("status").eq(lit("active"))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce a filtered active plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            total, 0,
            "pk=5's current version is 'archived' and must be excluded; the stale \
             'active' older hit must not leak (filter evaluated on newest version)"
        );
    }

    /// Cross-arm stale hits must be blocked even if the newer active row fails
    /// the prefilter. The base copy of pk=5 matches both text and status, but
    /// the newer active copy is archived; pk=5 must not leak from the base arm.
    #[tokio::test]
    async fn prefilter_blocks_base_hit_when_active_newest_fails() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::DatasetIndexExt;
        use datafusion::prelude::{col, lit};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
            Field::new("status", DataType::Utf8, false),
        ]));
        let make_rows = |rows: &[(i32, &str, &str)]| -> RecordBatch {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(
                        rows.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        rows.iter().map(|(_, text, _)| *text).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        rows.iter()
                            .map(|(_, _, status)| *status)
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        };

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut base_ds = write_dataset(
            &base_uri,
            vec![make_rows(&[
                (5, "lance base stale", "active"),
                (6, "lance base live", "active"),
            ])],
        )
        .await;
        base_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let base_ds = Arc::new(Dataset::open(&base_uri).await.unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let active_batch = make_rows(&[(5, "lance active newest", "archived")]);
        batch_store.append(active_batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let collector = LsmDataSourceCollector::new(base_ds, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: indexes,
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_filter(Some(col("status").eq(lit("active"))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce a filtered base+active plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut ids = Vec::new();
        for batch in &batches {
            let id_array = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                ids.push(id_array.value(row));
            }
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![6],
            "base pk=5 passes the filter but is superseded by active archived pk=5; got {ids:?}"
        );
    }

    #[tokio::test]
    async fn local_mode_active_memtable_only_returns_score_sorted_hits() {
        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        // text column has field_id 1 in fts_schema()
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let batch = make_batch(
            &schema,
            &[1, 2, 3, 4],
            &[
                "lance is a columnar data format",
                "memwal handles streaming writes",
                "lance memwal lance lance",
                "completely unrelated",
            ],
        );
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("local mode planner should produce a plan");

        // Plan executes and emits _score-sorted rows.
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(
            total >= 2,
            "expected at least the 2 'lance' rows, got {total}"
        );

        // Schema must include _score and the PK id.
        let out = batches[0].schema();
        assert!(out.field_with_name(SCORE_COLUMN).is_ok());
        assert!(out.field_with_name("id").is_ok());

        // _score must be non-ascending across the result.
        let mut prev_score: Option<f32> = None;
        for batch in &batches {
            let score = batch
                .column_by_name(SCORE_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .unwrap();
            for i in 0..batch.num_rows() {
                let s = score.value(i);
                if let Some(p) = prev_score {
                    assert!(p >= s, "scores not sorted DESC: {p} then {s}");
                }
                prev_score = Some(s);
            }
        }
    }

    #[tokio::test]
    async fn active_match_query_preserves_and_operator() {
        use lance_index::scalar::inverted::query::{
            FtsQuery as IndexFtsQuery, MatchQuery, Operator,
        };

        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        let batch = make_batch(
            &schema,
            &[1, 2, 3],
            &["lance only", "memwal only", "lance memwal"],
        );
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance memwal".to_string())
                .with_operator(Operator::And)
                .with_column(Some("text".to_string())),
        ));
        let plan = planner
            .plan_search(query, Some(10), None)
            .await
            .expect("planner should produce an active-only plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![3],
            "AND query must only return rows containing both terms; got ids={ids:?}"
        );
    }

    #[tokio::test]
    async fn local_mode_active_dedups_updated_pk_keeping_newest() {
        // The active memtable is an append log and the FTS index is
        // append-only, so a PK updated before flush is searchable as two
        // row-positions. WithinSourceDedupExec(KeepMaxRowAddr) must collapse
        // them to the newest insert. Without it the same PK would surface
        // twice (criterion 2 violation).
        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());

        // First append (positions 0,1): id=1 is the stale version of the PK.
        let batch_old = make_batch(&schema, &[1, 2], &["lance stale version", "other doc"]);
        batch_store.append(batch_old.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch_old, 0, Some(0))
            .unwrap();

        // Second append (position 2): id=1 updated — same PK, later row.
        let batch_new = make_batch(&schema, &[1], &["lance fresh version"]);
        batch_store.append(batch_new.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch_new, 2, Some(1))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce an active-only plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut rows: Vec<(i32, String)> = Vec::new();
        for b in &batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let texts = b
                .column_by_name("text")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.push((ids.value(i), texts.value(i).to_string()));
            }
        }

        // id=1 must appear exactly once, and it must be the *newest* version.
        let id1: Vec<&(i32, String)> = rows.iter().filter(|(id, _)| *id == 1).collect();
        assert_eq!(
            id1.len(),
            1,
            "updated PK id=1 must be deduped to one row; got {rows:?}"
        );
        assert_eq!(
            id1[0].1, "lance fresh version",
            "dedup must keep the newest (max row-position) version"
        );
    }

    #[tokio::test]
    async fn active_stale_update_predicate_crossing_leaks() {
        // A PK update that crosses out of the match set: pk=1 inserted as
        // "alpha lance", then updated to "beta lance". The append-only inverted
        // index keeps the old "alpha" posting live, so an "alpha" search still
        // matches the STALE pk=1 row — and the fresh "beta lance" row isn't even
        // a candidate, so a result-set dedup has nothing to suppress it against.
        // `FtsIndexExec` drops it predicate-independently: pk=1's newest visible
        // row is "beta lance", so the "alpha" hit is not the newest.
        let schema = fts_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());

        // Insert pk=1 ("alpha lance") and an unrelated live pk=2 ("alpha foo").
        let b1 = make_batch(&schema, &[1, 2], &["alpha lance", "alpha foo"]);
        let (bp1, off1, _) = batch_store.append(b1.clone()).unwrap();
        indexes
            .insert_with_batch_position(&b1, off1, Some(bp1))
            .unwrap();

        // Update pk=1 → "beta lance" (no longer matches "alpha").
        let b2 = make_batch(&schema, &[1], &["beta lance"]);
        let (bp2, off2, _) = batch_store.append(b2.clone()).unwrap();
        indexes
            .insert_with_batch_position(&b2, off2, Some(bp2))
            .unwrap();
        let indexes = Arc::new(indexes);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: indexes,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("alpha".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce a plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }

        assert!(
            !ids.contains(&1),
            "stale pk=1 (now 'beta lance') leaked on an 'alpha' search; got ids={ids:?}"
        );
        assert!(
            ids.contains(&2),
            "live pk=2 ('alpha foo') must still match 'alpha'; got ids={ids:?}"
        );
    }

    #[tokio::test]
    async fn cross_gen_stale_update_blocked_by_newer_memtable() {
        // The cross-generation analog of `active_stale_update_predicate_crossing_leaks`:
        // pk=1's stale "alpha" version lives in a FROZEN memtable and its fresh
        // "beta" version in the ACTIVE one. The frozen arm's recency filter is
        // per-generation and can't see the newer gen, so only the cross-gen
        // block-list can drop the stale "alpha" hit. The cluster constantly
        // freezes memtables, so an insert and its later update/delete split
        // across in-memory generations — this is the residual fuzz phantom.
        let schema = fts_schema();

        // Frozen gen=1: pk=1 "alpha lance" (matches), pk=2 "alpha foo" (live).
        let frozen_store = Arc::new(BatchStore::with_capacity(16));
        let mut frozen_idx = IndexStore::new();
        frozen_idx.enable_pk_index(&[("id".to_string(), 0)]);
        frozen_idx.add_fts("text_fts".to_string(), 1, "text".to_string());
        let fb = make_batch(&schema, &[1, 2], &["alpha lance", "alpha foo"]);
        let (bp, off, _) = frozen_store.append(fb.clone()).unwrap();
        frozen_idx
            .insert_with_batch_position(&fb, off, Some(bp))
            .unwrap();

        // Active gen=2: pk=1 updated to "beta lance" (no longer matches "alpha").
        let active_store = Arc::new(BatchStore::with_capacity(16));
        let mut active_idx = IndexStore::new();
        active_idx.enable_pk_index(&[("id".to_string(), 0)]);
        active_idx.add_fts("text_fts".to_string(), 1, "text".to_string());
        let ab = make_batch(&schema, &[1], &["beta lance"]);
        let (bp, off, _) = active_store.append(ab.clone()).unwrap();
        active_idx
            .insert_with_batch_position(&ab, off, Some(bp))
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: active_store,
                        index_store: Arc::new(active_idx),
                        schema: schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![InMemoryMemTableRef {
                        batch_store: frozen_store,
                        index_store: Arc::new(frozen_idx),
                        schema: schema.clone(),
                        generation: 1,
                    }],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("alpha".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .expect("planner should produce a plan");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }

        assert!(
            !ids.contains(&1),
            "stale frozen pk=1 ('alpha lance', now 'beta lance' in the active gen) \
             leaked on an 'alpha' search; got ids={ids:?}"
        );
        assert!(
            ids.contains(&2),
            "live pk=2 ('alpha foo', only in the frozen gen) must still match; got ids={ids:?}"
        );
    }

    fn boolean(clauses: Vec<(Occur, IndexFtsQuery)>) -> IndexFtsQuery {
        IndexFtsQuery::Boolean(BooleanQuery::new(clauses))
    }

    fn boost(positive: &str, negative: &str) -> IndexFtsQuery {
        IndexFtsQuery::Boost(BoostQuery::new(
            match_leaf("lance", positive),
            match_leaf("lance", negative),
            Some(0.5),
        ))
    }

    /// `lance` over `columns`, weighted 2, 3, ... in order, all terms required.
    fn combined(columns: &[&str]) -> IndexFtsQuery {
        combined_weighted(
            columns,
            (0..columns.len()).map(|i| 2.0 + i as f32).collect(),
        )
    }

    fn combined_weighted(columns: &[&str], weights: Vec<f32>) -> IndexFtsQuery {
        IndexFtsQuery::CombinedFields(
            CombinedFieldsQuery::try_new(
                "lance".to_string(),
                columns.iter().map(|column| column.to_string()).collect(),
            )
            .unwrap()
            .try_with_boosts(weights)
            .unwrap()
            .with_operator(Operator::And),
        )
    }

    fn multi_match(columns: &[&str]) -> IndexFtsQuery {
        IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "lance".to_string(),
                columns.iter().map(|column| column.to_string()).collect(),
            )
            .unwrap(),
        )
    }

    /// Queries over `title`, which every source stores, and `body`, which the
    /// source under test predates, with the ids each should find there.
    fn predating_cases() -> Vec<(&'static str, IndexFtsQuery, Vec<i32>)> {
        vec![
            (
                "or",
                boolean(vec![
                    (Occur::Should, match_leaf("lance", "title")),
                    (Occur::Should, match_leaf("lance", "body")),
                ]),
                vec![1],
            ),
            (
                "must_not",
                boolean(vec![
                    (Occur::Must, match_leaf("lance", "title")),
                    (Occur::MustNot, match_leaf("lance", "body")),
                ]),
                vec![1],
            ),
            ("combined_fields", combined(&["title", "body"]), vec![1]),
            (
                "must",
                boolean(vec![
                    (Occur::Must, match_leaf("lance", "body")),
                    (Occur::Should, match_leaf("lance", "title")),
                ]),
                vec![],
            ),
        ]
    }

    /// The table schema, and a source written before `body` was added holding
    /// one row with `lance` in its `title`.
    fn predating_source() -> (Arc<ArrowSchema>, Arc<ArrowSchema>, RecordBatch) {
        let table_schema = two_column_fts_schema();
        let stored_schema = Arc::new(table_schema.project(&[0, 1]).unwrap());
        let batch = make_two_column_batch(&table_schema, &[(1, "lance rocks", "")])
            .project(&[0, 1])
            .unwrap();
        (table_schema, stored_schema, batch)
    }

    async fn search(
        planner: &LsmFtsSearchPlanner,
        query: IndexFtsQuery,
        limit: usize,
        projection: Option<&[String]>,
    ) -> Vec<RecordBatch> {
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new_query(query),
                Some(limit),
                projection,
            )
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        plan.execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap()
    }

    async fn search_scores(planner: &LsmFtsSearchPlanner, query: IndexFtsQuery) -> Vec<f32> {
        search(planner, query, 10, None)
            .await
            .iter()
            .flat_map(|batch| {
                batch[SCORE_COLUMN]
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    async fn search_ids(planner: &LsmFtsSearchPlanner, query: IndexFtsQuery) -> Vec<i32> {
        let mut ids: Vec<i32> = search(planner, query, 10, None)
            .await
            .iter()
            .flat_map(|batch| {
                batch["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    #[rstest::rstest]
    #[case::should_keeps_the_answerable_clause(
        boolean(vec![(Occur::Should, match_leaf("lance", "title")), (Occur::Should, match_leaf("lance", "body"))]),
        Some(boolean(vec![(Occur::Should, match_leaf("lance", "title"))]))
    )]
    #[case::should_alone_asks_for_nothing(
        boolean(vec![(Occur::Should, match_leaf("lance", "body"))]),
        None
    )]
    #[case::must_is_unsatisfiable(
        boolean(vec![(Occur::Must, match_leaf("lance", "body")), (Occur::Should, match_leaf("lance", "title"))]),
        None
    )]
    #[case::must_not_is_dropped(
        boolean(vec![(Occur::Must, match_leaf("lance", "title")), (Occur::MustNot, match_leaf("lance", "body"))]),
        Some(boolean(vec![(Occur::Must, match_leaf("lance", "title"))]))
    )]
    #[case::multi_match_keeps_its_stored_leaves(
        multi_match(&["title", "body"]),
        Some(multi_match(&["title"]))
    )]
    #[case::boost_drops_its_negative_side(
        boost("title", "body"),
        Some(match_leaf("lance", "title"))
    )]
    #[case::boost_without_its_positive_side_is_gone(boost("body", "title"), None)]
    #[case::combined_fields_keeps_each_columns_weight_and_operator(
        combined(&["body", "title"]),
        Some(combined_weighted(&["title"], vec![3.0]))
    )]
    #[case::combined_fields_over_absent_columns_is_gone(combined(&["body"]), None)]
    #[case::a_nested_or_keeps_its_answerable_side(
        boolean(vec![(
            Occur::Must,
            boolean(vec![(Occur::Should, match_leaf("lance", "title")), (Occur::Should, match_leaf("lance", "body"))])
        )]),
        Some(boolean(vec![(
            Occur::Must,
            boolean(vec![(Occur::Should, match_leaf("lance", "title"))])
        )]))
    )]
    #[case::a_nested_must_sinks_its_parent(
        boolean(vec![
            (Occur::Must, boolean(vec![(Occur::Must, match_leaf("lance", "body"))])),
            (Occur::Should, match_leaf("lance", "title"))
        ]),
        None
    )]
    fn to_stored_columns_keeps_what_the_source_can_answer(
        #[case] query: IndexFtsQuery,
        #[case] expected: Option<IndexFtsQuery>,
    ) {
        let stored_name = |column: &str| (column != "body").then(|| column.to_string());
        assert_eq!(to_stored_columns(&query, &stored_name).unwrap(), expected);
    }

    /// A boost with nothing to match here is dropped whole, so its negative
    /// side's column is not one the narrowed query searches.
    #[test]
    fn narrow_to_source_pairs_only_the_columns_it_keeps() {
        let query = FullTextSearchQuery::new_query(boolean(vec![
            (Occur::Should, match_leaf("lance", "title")),
            (Occur::Should, boost("body", "heading")),
        ]));
        let narrowed = narrow_to_source(&query, |column| {
            (column != "body").then(|| column.to_string())
        })
        .unwrap()
        .unwrap();
        assert_eq!(
            narrowed.stored_columns,
            vec![("title".to_string(), "title".to_string())]
        );
    }

    /// Queries naming a column added since an in-memory memtable was created
    /// still find what the memtable holds in the columns it does store.
    #[tokio::test]
    async fn a_memtable_that_predates_a_column_still_answers_the_rest() {
        let (table_schema, stored_schema, batch) = predating_source();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("title_fts".to_string(), 1, "title".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let collector = LsmDataSourceCollector::without_base_table("memory://".to_string(), vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(indexes),
                        schema: stored_schema,
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], table_schema);
        // The memtable arm refuses BM25F whatever the columns.
        for (case, query, expected) in predating_cases() {
            if case == "combined_fields" {
                continue;
            }
            assert_eq!(search_ids(&planner, query).await, expected, "{case}");
        }
    }

    /// A `CombinedFields` over a renamed column searches the field the name
    /// now means. The generation holds `title` (id 1) and `heading` (id 2); the
    /// table dropped `heading`, renamed `title` to `heading` and added `body`,
    /// so the generation's own `heading` is a different, dropped field.
    #[rstest::rstest]
    #[case::alone(&["heading"])]
    #[case::beside_an_absent_column(&["heading", "body"])]
    #[tokio::test]
    async fn combined_fields_over_a_renamed_column_searches_the_field_it_names(
        #[case] columns: &[&str],
    ) {
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use lance_core::datatypes::LANCE_FIELD_ID_KEY;
        use lance_index::IndexType;

        let stored_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("title", DataType::Utf8, true),
            Field::new("heading", DataType::Utf8, true),
        ]));
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        // Row 1 says `lance` in `title`, row 2 in the old `heading`.
        let batch = RecordBatch::try_new(
            stored_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["lance rocks", "other words"])),
                Arc::new(StringArray::from(vec!["other words", "lance rocks"])),
            ],
        )
        .unwrap();
        let mut generation = write_dataset(
            &format!("{base_uri}/_mem_wal/{shard_id}/gen_1"),
            vec![batch],
        )
        .await;
        for column in ["title", "heading"] {
            generation
                .create_index(
                    &[column],
                    IndexType::Inverted,
                    Some(format!("{column}_fts")),
                    &InvertedIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }

        let stamp = |name: &str, id: i32| {
            Field::new(name, DataType::Utf8, true).with_metadata(HashMap::from([(
                LANCE_FIELD_ID_KEY.to_string(),
                id.to_string(),
            )]))
        };
        let table_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                LANCE_FIELD_ID_KEY.to_string(),
                "0".to_string(),
            )])),
            stamp("heading", 1),
            stamp("body", 3),
        ]));
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![snapshot]);
        let planner =
            LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], table_schema.clone())
                .with_identity_schema(table_schema);

        assert_eq!(search_ids(&planner, combined(columns)).await, vec![1]);
    }

    /// The same queries over a generation frozen before `body` existed.
    #[tokio::test]
    async fn a_generation_that_predates_a_column_still_answers_the_rest() {
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;

        let (table_schema, _, batch) = predating_source();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let mut generation = write_dataset(
            &format!("{base_uri}/_mem_wal/{shard_id}/gen_1"),
            vec![batch],
        )
        .await;
        generation
            .create_index(
                &["title"],
                IndexType::Inverted,
                Some("title_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![snapshot]);
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], table_schema);
        for (case, query, expected) in predating_cases() {
            assert_eq!(search_ids(&planner, query).await, expected, "{case}");
        }

        // An absent column adds nothing, so each row scores as it would
        // without that part of the query.
        let or = boolean(vec![
            (Occur::Should, match_leaf("lance", "title")),
            (Occur::Should, match_leaf("lance", "body")),
        ]);
        assert_eq!(
            search_scores(&planner, or).await,
            search_scores(&planner, match_leaf("lance", "title")).await
        );
        assert_eq!(
            search_scores(&planner, combined(&["title", "body"])).await,
            search_scores(&planner, combined(&["title"])).await
        );
    }

    /// Full-text search on a field inside a list of structs still matches after
    /// an unrelated column is added to the table.
    #[tokio::test]
    async fn a_list_of_struct_fts_still_matches_after_an_unrelated_column_is_added() {
        let item_fields: arrow_schema::Fields = vec![
            Arc::new(Field::new("a", DataType::Int64, true)),
            Arc::new(Field::new("body", DataType::Utf8, true)),
        ]
        .into();
        let item = Arc::new(Field::new(
            "item",
            DataType::Struct(item_fields.clone()),
            true,
        ));
        let stored_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tags", DataType::List(item.clone()), true),
        ]));
        let values = arrow_array::StructArray::new(
            item_fields,
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![10i64])) as Arc<dyn Array>,
                Arc::new(StringArray::from(vec!["lance rocks"])) as Arc<dyn Array>,
            ],
            None,
        );
        let tags = arrow_array::ListArray::new(
            item,
            arrow_buffer::OffsetBuffer::new(vec![0, 1].into()),
            Arc::new(values),
            None,
        );
        let batch = RecordBatch::try_new(
            stored_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1])), Arc::new(tags)],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("list_fts".to_string(), 3, "tags.body".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);

        let mut fields = stored_schema.fields().to_vec();
        fields.push(Arc::new(Field::new("extra", DataType::Int64, true)));
        let evolved_schema = Arc::new(ArrowSchema::new(fields));

        for table_schema in [stored_schema.clone(), evolved_schema] {
            let collector =
                LsmDataSourceCollector::without_base_table("memory://".to_string(), vec![])
                    .with_in_memory_memtables(
                        uuid::Uuid::new_v4(),
                        InMemoryMemTables {
                            active: InMemoryMemTableRef {
                                batch_store: batch_store.clone(),
                                index_store: indexes.clone(),
                                schema: stored_schema.clone(),
                                generation: 1,
                            },
                            frozen: vec![],
                        },
                    );
            let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], table_schema);
            let plan = planner
                .plan_search(
                    FullTextSearchQuery::new("lance".to_string())
                        .with_column("tags.body".to_string())
                        .unwrap(),
                    Some(10),
                    None,
                )
                .await
                .unwrap();
            let ctx = datafusion::prelude::SessionContext::new();
            let batches: Vec<RecordBatch> = plan
                .execute(0, ctx.task_ctx())
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let count: usize = batches.iter().map(|batch| batch.num_rows()).sum();
            assert_eq!(
                count, 1,
                "the list's text field still matches under its full-text path"
            );
        }
    }

    #[tokio::test]
    async fn a_nested_fts_still_matches_after_an_unrelated_column_is_added() {
        let stored_schema = nested_fts_schema();
        let meta = arrow_array::StructArray::new(
            nested_meta_fields(),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![10i64])) as Arc<dyn Array>,
                Arc::new(StringArray::from(vec!["lance rocks"])) as Arc<dyn Array>,
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            stored_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["unrelated"])),
                Arc::new(meta),
            ],
        )
        .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("nested_fts".to_string(), 4, "meta.b".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(indexes);
        let mut fields = stored_schema.fields().to_vec();
        fields.push(Arc::new(Field::new("extra", DataType::Int64, true)));
        let evolved_schema = Arc::new(ArrowSchema::new(fields));
        for table_schema in [stored_schema.clone(), evolved_schema] {
            let collector =
                LsmDataSourceCollector::without_base_table("memory://".to_string(), vec![])
                    .with_in_memory_memtables(
                        uuid::Uuid::new_v4(),
                        InMemoryMemTables {
                            active: InMemoryMemTableRef {
                                batch_store: batch_store.clone(),
                                index_store: indexes.clone(),
                                schema: stored_schema.clone(),
                                generation: 1,
                            },
                            frozen: vec![],
                        },
                    );
            let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], table_schema);
            let plan = planner
                .plan_search(
                    FullTextSearchQuery::new("lance".to_string())
                        .with_column("meta.b".to_string())
                        .unwrap(),
                    Some(10),
                    None,
                )
                .await
                .unwrap();
            let ctx = datafusion::prelude::SessionContext::new();
            let batches: Vec<RecordBatch> = plan
                .execute(0, ctx.task_ctx())
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let count: usize = batches.iter().map(|batch| batch.num_rows()).sum();
            assert_eq!(count, 1, "the unchanged nested text field still matches");
        }
    }

    /// A row that becomes visible in the active memtable while a search is
    /// being planned must not be returned alongside the older copy it replaces.
    #[tokio::test]
    async fn write_during_planning_returns_key_once() {
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::dataset::mem_wal::scanner::sstable_cache::RunOnOpen;
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();

        // Gen 1 (SSTable) holds id=1; the active gen 2 holds only id=2.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let mut gen1 =
            write_dataset(&gen1_uri, vec![make_batch(&schema, &[1], &["lance old"])]).await;
        gen1.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), 0)]);
        index_store.add_fts("text_fts".to_string(), 1, "text".to_string());
        let initial = make_batch(&schema, &[2], &["lance other"]);
        let (position, offset, _) = batch_store.append(initial.clone()).unwrap();
        index_store
            .insert_with_batch_position(&initial, offset, Some(position))
            .unwrap();
        let index_store = Arc::new(index_store);

        // The concurrent write: a new version of id=1, appended and indexed so
        // the active memtable's visible count grows mid-plan. The planner's
        // first open resolves the index contract; the second loads the PK
        // index for the block lists.
        let cache = Arc::new(RunOnOpen::new(2, {
            let batch_store = batch_store.clone();
            let index_store = index_store.clone();
            let update = make_batch(&schema, &[1], &["lance new"]);
            move || {
                let (position, offset, _) = batch_store.append(update.clone()).unwrap();
                index_store
                    .insert_with_batch_position(&update, offset, Some(position))
                    .unwrap();
            }
        }));
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![snapshot])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: batch_store.clone(),
                        index_store: index_store.clone(),
                        schema: schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_sstable_cache(cache.clone());

        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(10),
                None,
            )
            .await
            .unwrap();
        assert!(cache.has_run(), "the write must land during planning");
        let batches: Vec<RecordBatch> = plan
            .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            ids.extend((0..b.num_rows()).map(|i| col.value(i)));
        }
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "each key must be returned once");
    }

    async fn write_indexed(
        uri: &str,
        batch: RecordBatch,
        indexes: &[(&str, &InvertedIndexParams)],
    ) -> Dataset {
        let mut ds = write_dataset(uri, vec![batch]).await;
        for &(col, params) in indexes {
            let name = Some(format!("{col}_fts"));
            ds.create_index(&[col], IndexType::Inverted, name, params, false)
                .await
                .unwrap();
        }
        Dataset::open(uri).await.unwrap()
    }

    fn shard_planner(
        base: Arc<Dataset>,
        shard: uuid::Uuid,
        gens: u64,
        schema: SchemaRef,
    ) -> LsmFtsSearchPlanner {
        let mut snap = crate::dataset::mem_wal::scanner::data_source::ShardSnapshot::new(shard)
            .with_current_generation(gens + 1);
        for g in 1..=gens {
            snap = snap.with_sstable(g, format!("gen_{g}"));
        }
        LsmFtsSearchPlanner::new(
            LsmDataSourceCollector::new(base, vec![snap]),
            vec!["id".into()],
            schema,
        )
    }

    async fn assert_plan(plan: Arc<dyn ExecutionPlan>, expected: &[i32], expect_flat: bool) {
        let ctx = datafusion::prelude::SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, expected);
        let text = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(false)
            .to_string();
        assert_eq!(text.contains("FlatMatchQuery:"), expect_flat, "{text}");
    }

    #[rstest::rstest]
    #[case::unindexed_default_capitalized(
        InvertedIndexParams::default(), None,
        &[(1, "Apple pie")], &[(2, "Apple tart"), (3, "Banana")],
        match_leaf("apple", "text"), &[1, 2], true,
    )]
    #[case::replaced_case_sensitive_drops_false_positives(
        InvertedIndexParams::default().lower_case(false),
        Some(InvertedIndexParams::default().lower_case(true)),
        &[(1, "Apple"), (2, "apple")], &[(3, "Apple"), (4, "apple")],
        match_leaf("Apple", "text"), &[1, 3], true,
    )]
    #[case::replaced_custom_stop_words(
        InvertedIndexParams::default().remove_stop_words(true).custom_stop_words(Some(vec!["apple".into()])),
        Some(InvertedIndexParams::default().remove_stop_words(true)),
        &[(1, "apple pie"), (2, "the pie")], &[(3, "apple tart"), (4, "the tart")],
        match_leaf("the", "text"), &[2, 4], true,
    )]
    #[case::replaced_with_position_phrase(
        InvertedIndexParams::default().with_position(true),
        Some(InvertedIndexParams::default().with_position(false)),
        &[(1, "Apple pie")], &[(2, "Apple pie"), (3, "pie Apple")],
        IndexFtsQuery::Phrase(PhraseQuery::new("apple pie".into()).with_column(Some("text".into()))),
        &[1, 2], true,
    )]
    #[case::matching_index_with_different_block_size(
        InvertedIndexParams::default().block_size(256).unwrap(),
        Some(InvertedIndexParams::default()),
        &[(1, "Apple pie")], &[(2, "Apple tart"), (3, "Banana")],
        match_leaf("apple", "text"), &[1, 2], false,
    )]
    #[tokio::test]
    async fn sstable_fts_uses_resolved_index_params(
        #[case] base_params: InvertedIndexParams,
        #[case] sstable_params: Option<InvertedIndexParams>,
        #[case] base_rows: &[(i32, &str)],
        #[case] sstable_rows: &[(i32, &str)],
        #[case] query: IndexFtsQuery,
        #[case] expected: &[i32],
        #[case] expect_flat: bool,
    ) {
        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let shard = uuid::Uuid::new_v4();
        let rows = |r: &[(i32, &str)]| {
            let (ids, texts): (Vec<_>, Vec<_>) = r.iter().copied().unzip();
            make_batch(&schema, &ids, &texts)
        };
        let base = Arc::new(write_indexed(uri, rows(base_rows), &[("text", &base_params)]).await);
        let sst_idx: Vec<_> = sstable_params.iter().map(|p| ("text", p)).collect();
        let sst_uri = format!("{uri}/_mem_wal/{shard}/gen_1");
        let _ = write_indexed(&sst_uri, rows(sstable_rows), &sst_idx).await;
        let planner = shard_planner(base, shard, 1, schema);
        let q = FullTextSearchQuery::new_query(query);
        let plan = planner.plan_search(q, Some(10), None).await.unwrap();
        assert_plan(plan, expected, expect_flat).await;
    }

    #[tokio::test]
    async fn sstable_fts_renamed_multi_column_uses_resolved_params() {
        let pk = HashMap::from([("lance-schema:unenforced-primary-key".into(), "true".into())]);
        let base_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(pk),
            Field::new("heading", DataType::Utf8, true),
            Field::new("body", DataType::Utf8, true),
        ]));
        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let shard = uuid::Uuid::new_v4();
        let (cs, stem) = (
            InvertedIndexParams::default().lower_case(false),
            InvertedIndexParams::default().stem(true),
        );
        let b0 = make_two_column_batch(&base_schema, &[(1, "Apple", "running")]);
        let base = Arc::new(write_indexed(uri, b0, &[("heading", &cs), ("body", &stem)]).await);
        let id_schema = Arc::new(crate::dataset::mem_wal::arrow_schema_with_field_ids(
            base.schema(),
        ));
        let b1 = make_two_column_batch(
            &two_column_fts_schema(),
            &[
                (2, "Apple", "running"),
                (3, "apple", "running"),
                (4, "Apple", "resting"),
            ],
        );
        let old = InvertedIndexParams::default().lower_case(true);
        let sst = format!("{uri}/_mem_wal/{shard}/gen_1");
        let _ = write_indexed(&sst, b1, &[("title", &old)]).await;
        let planner = shard_planner(base, shard, 1, base_schema).with_identity_schema(id_schema);
        let q = boolean(vec![
            (Occur::Must, match_leaf("Apple", "heading")),
            (Occur::Must, match_leaf("run", "body")),
        ]);
        assert_eq!(search_ids(&planner, q).await, vec![1, 2]);
    }

    #[rstest::rstest]
    #[case::top_level("text", 1, true)]
    #[case::nested("meta.b", 4, true)]
    #[case::nested_not_maintained("meta.b", 4, false)]
    #[tokio::test]
    async fn stale_active_memtable_index_uses_resolved_params(
        #[case] column: &str,
        #[case] field_id: i32,
        #[case] maintained: bool,
    ) {
        let schema = nested_fts_schema();
        let batch = |ids: [i32; 2]| {
            let texts: Arc<dyn Array> = Arc::new(StringArray::from(vec!["Apple", "apple"]));
            let meta: Vec<Arc<dyn Array>> = vec![
                Arc::new(arrow_array::Int64Array::from(vec![0, 0])),
                texts.clone(),
            ];
            let meta = arrow_array::StructArray::new(nested_meta_fields(), meta, None);
            let ids = Arc::new(Int32Array::from(ids.to_vec()));
            RecordBatch::try_new(schema.clone(), vec![ids, texts, Arc::new(meta)]).unwrap()
        };
        let tmp = tempfile::tempdir().unwrap();
        let cs = InvertedIndexParams::default().lower_case(false);
        let uri = tmp.path().to_str().unwrap();
        let base = Arc::new(write_indexed(uri, batch([1, 2]), &[(column, &cs)]).await);
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".into(), 0)]);
        if maintained {
            let old = InvertedIndexParams::default().lower_case(true);
            indexes
                .add_fts_with_params("old_fts".into(), field_id, column.into(), old)
                .unwrap();
        }
        let b1 = batch([3, 4]);
        let (pos, off, _) = batch_store.append(b1.clone()).unwrap();
        indexes
            .insert_with_batch_position(&b1, off, Some(pos))
            .unwrap();
        let active = InMemoryMemTableRef {
            batch_store,
            index_store: Arc::new(indexes),
            schema: schema.clone(),
            generation: 1,
        };
        let collector = LsmDataSourceCollector::new(base, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
            InMemoryMemTables {
                active,
                frozen: vec![],
            },
        );
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".into()], schema);
        assert_eq!(
            search_ids(&planner, match_leaf("Apple", column)).await,
            vec![1, 3]
        );
    }

    #[rstest::rstest]
    #[case::custom_stop_words(
        InvertedIndexParams::default().custom_stop_words(Some(vec!["apple".into()])),
        &["apple pie", "the pie"], &["apple tart", "the tart"], "the",
    )]
    #[case::json(
        InvertedIndexParams::default().lance_tokenizer("json".into()),
        &[r#"{"t":"pear"}"#, r#"{"t":"apple"}"#], &[r#"{"t":"pear"}"#, r#"{"t":"apple"}"#],
        "t,str,apple",
    )]
    #[tokio::test]
    async fn writer_maintained_index_uses_all_base_settings(
        #[case] params: InvertedIndexParams,
        #[case] base_texts: &[&str],
        #[case] new_texts: &[&str],
        #[case] terms: &str,
    ) {
        use crate::dataset::mem_wal::{DatasetMemWalExt, LsmScanner};

        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let shard = uuid::Uuid::new_v4();
        let b0 = make_batch(&schema, &[1, 2], base_texts);
        let mut base = write_indexed(tmp.path().to_str().unwrap(), b0, &[("text", &params)]).await;
        base.initialize_mem_wal().execute().await.unwrap();
        let writer = base
            .mem_wal_writer_builder(shard)
            .with_max_wal_flush_interval(std::time::Duration::from_millis(10))
            .open()
            .await
            .unwrap();
        let b1 = make_batch(&schema, &[3, 4], new_texts);
        writer.put(vec![b1]).await.unwrap();
        let base = Arc::new(base);
        let q = || FullTextSearchQuery::new_query(match_leaf(terms, "text"));

        let mems = writer.in_memory_memtable_refs().await.unwrap();
        let active = LsmScanner::latest(base.clone())
            .await
            .unwrap()
            .with_in_memory_memtables(shard, mems)
            .full_text_search(q())
            .unwrap()
            .create_plan()
            .await
            .unwrap();
        assert_plan(active, &[2, 4], false).await;

        writer
            .force_freeze_active()
            .await
            .unwrap()
            .wait()
            .await
            .unwrap();
        writer.close().await.unwrap();
        let flushed = LsmScanner::latest(base)
            .await
            .unwrap()
            .full_text_search(q())
            .unwrap()
            .create_plan()
            .await
            .unwrap();
        assert_plan(flushed, &[2, 4], false).await;
    }

    #[tokio::test]
    async fn sstable_combined_fields_with_custom_stop_words_keeps_index() {
        let schema = two_column_fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let shard = uuid::Uuid::new_v4();
        let custom = InvertedIndexParams::default()
            .remove_stop_words(true)
            .custom_stop_words(Some(vec!["foo".into()]));
        let def = InvertedIndexParams::default();
        let b0 = make_two_column_batch(&schema, &[(1, "apple pie", "other")]);
        let base = Arc::new(write_indexed(uri, b0, &[("title", &custom), ("body", &custom)]).await);
        let b1 = make_two_column_batch(&schema, &[(2, "other", "apple tart")]);
        let sst = format!("{uri}/_mem_wal/{shard}/gen_1");
        let _ = write_indexed(&sst, b1, &[("title", &def), ("body", &def)]).await;
        let planner = shard_planner(base, shard, 1, schema);
        let cf = CombinedFieldsQuery::try_new("apple".into(), vec!["title".into(), "body".into()])
            .unwrap();
        assert_eq!(
            search_ids(&planner, IndexFtsQuery::CombinedFields(cf)).await,
            vec![1, 2]
        );
    }

    #[tokio::test]
    async fn dropped_base_index_keeps_newer_sstable_index() {
        let schema = fts_schema();
        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let shard = uuid::Uuid::new_v4();
        let base = Arc::new(write_dataset(uri, vec![make_batch(&schema, &[1], &["other"])]).await);
        for (g, id, text, lower) in [(1, 2, "apple", false), (2, 3, "Apple", true)] {
            let p = InvertedIndexParams::default().lower_case(lower);
            let sst = format!("{uri}/_mem_wal/{shard}/gen_{g}");
            let _ = write_indexed(&sst, make_batch(&schema, &[id], &[text]), &[("text", &p)]).await;
        }
        let planner = shard_planner(base, shard, 2, schema);
        assert_eq!(
            search_ids(&planner, match_leaf("apple", "text")).await,
            vec![2, 3]
        );
    }

    #[tokio::test]
    async fn test_search_refill_retry_with_memory_pool_and_selective_prefilter() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion::prelude::{col, lit};

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
            Field::new("status", DataType::Utf8, false),
        ]));

        // Frozen gen 1 has 40 docs matching "lance"; the top-scoring 35 are either
        // shadowed by active gen 2 or fail `status = 'active'`, forcing SearchRefillExec
        // to expand the candidate fetch and retry across generations.
        let frozen_ids: Vec<i32> = (1..=40).collect();
        let frozen_texts: Vec<String> = (1..=40)
            .map(|i| format!("lance {}", "pad ".repeat(i as usize)))
            .collect();
        let frozen_status: Vec<&str> = (1..=40)
            .map(|i| if i >= 36 { "active" } else { "archived" })
            .collect();
        let frozen_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(frozen_ids)),
                Arc::new(StringArray::from(frozen_texts)),
                Arc::new(StringArray::from(frozen_status)),
            ],
        )
        .unwrap();
        let frozen_store = Arc::new(BatchStore::with_capacity(16));
        let mut frozen_indexes = IndexStore::new();
        frozen_indexes.enable_pk_index(&[("id".to_string(), 0)]);
        frozen_indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        frozen_store.append(frozen_batch.clone()).unwrap();
        frozen_indexes
            .insert_with_batch_position(&frozen_batch, 0, Some(0))
            .unwrap();

        // Active gen 2 shadows id=36 and id=37 (moving them to archived), leaving
        // ids 38, 39, 40 in frozen gen 1 as the only surviving hits for limit=3.
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![36, 37])),
                Arc::new(StringArray::from(vec!["lance newest", "lance newest"])),
                Arc::new(StringArray::from(vec!["archived", "archived"])),
            ],
        )
        .unwrap();
        let active_store = Arc::new(BatchStore::with_capacity(16));
        let mut active_indexes = IndexStore::new();
        active_indexes.enable_pk_index(&[("id".to_string(), 0)]);
        // Leave active FTS unindexed so the deferred transient build path also participates!
        active_store.append(active_batch.clone()).unwrap();
        active_indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: active_store,
                        index_store: Arc::new(active_indexes),
                        schema: schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![InMemoryMemTableRef {
                        batch_store: frozen_store,
                        index_store: Arc::new(frozen_indexes),
                        schema: schema.clone(),
                        generation: 1,
                    }],
                },
            );

        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema)
            .with_filter(Some(col("status").eq(lit("active"))));
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(3),
                None,
            )
            .await
            .unwrap();

        // Ample finite pool: SearchRefillExec retries and finds exact surviving rows 38, 39, 40.
        let ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
        let ample_ctx = Arc::new(
            datafusion::execution::TaskContext::default().with_runtime(Arc::new(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(ample.clone())
                    .build()
                    .unwrap(),
            )),
        );
        let batches: Vec<RecordBatch> = plan
            .execute(0, ample_ctx)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![38, 39, 40]);
        assert_eq!(ample.reserved(), 0);

        // Tight pool: fails closed cleanly with ResourcesExhausted and zero leak.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let tight_ctx = Arc::new(
            datafusion::execution::TaskContext::default().with_runtime(Arc::new(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(tight.clone())
                    .build()
                    .unwrap(),
            )),
        );
        let err = match plan.execute(0, tight_ctx) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(
                err,
                datafusion::error::DataFusionError::ResourcesExhausted(_)
            ),
            "expected ResourcesExhausted under tight pool, got {err:?}"
        );
        assert_eq!(tight.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::maintained_frozen(true)]
    #[case::deferred_transient_frozen(false)]
    #[tokio::test]
    async fn test_shadow_only_fts_refill_exec_under_memory_pool(#[case] frozen_indexed: bool) {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion::physical_plan::displayable;

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("text", DataType::Utf8, true),
        ]));

        // Frozen gen 1 has 40 docs matching "lance" (shorter docs 1..=37 have
        // higher BM25 scores than longer docs 38..=40).
        let frozen_ids: Vec<i32> = (1..=40).collect();
        let frozen_texts: Vec<String> = (1..=40)
            .map(|i| format!("lance {}", "pad ".repeat(i as usize)))
            .collect();
        let frozen_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(frozen_ids)),
                Arc::new(StringArray::from(frozen_texts)),
            ],
        )
        .unwrap();
        let frozen_store = Arc::new(BatchStore::with_capacity(16));
        let mut frozen_indexes = IndexStore::new();
        frozen_indexes.enable_pk_index(&[("id".to_string(), 0)]);
        if frozen_indexed {
            frozen_indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        }
        frozen_store.append(frozen_batch.clone()).unwrap();
        frozen_indexes
            .insert_with_batch_position(&frozen_batch, 0, Some(0))
            .unwrap();

        // Active gen 2 shadows top-scoring ids 1..=37 with non-matching text
        // (no prefilter!), forcing `FtsRefillExec` to retry with growing budgets
        // until surviving frozen rows 38, 39, 40 fill k = 3.
        let active_ids: Vec<i32> = (1..=37).collect();
        let active_texts: Vec<&str> = vec!["shadowed other"; 37];
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(active_ids)),
                Arc::new(StringArray::from(active_texts)),
            ],
        )
        .unwrap();
        let active_store = Arc::new(BatchStore::with_capacity(16));
        let mut active_indexes = IndexStore::new();
        active_indexes.enable_pk_index(&[("id".to_string(), 0)]);
        if frozen_indexed {
            active_indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        }
        active_store.append(active_batch.clone()).unwrap();
        active_indexes
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: active_store,
                        index_store: Arc::new(active_indexes),
                        schema: schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![InMemoryMemTableRef {
                        batch_store: frozen_store,
                        index_store: Arc::new(frozen_indexes),
                        schema: schema.clone(),
                        generation: 1,
                    }],
                },
            );

        // No prefilter: planner installs `FtsRefillExec` for the shadowed frozen source.
        let planner = LsmFtsSearchPlanner::new(collector, vec!["id".to_string()], schema);
        let plan = planner
            .plan_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
                Some(3),
                None,
            )
            .await
            .unwrap();

        let plan_text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            plan_text.contains("FtsRefillExec"),
            "expected FtsRefillExec in shadow-only plan (frozen_indexed={frozen_indexed}), got:\n{plan_text}"
        );

        let ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
        let ample_ctx = Arc::new(
            datafusion::execution::TaskContext::default().with_runtime(Arc::new(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(ample.clone())
                    .build()
                    .unwrap(),
            )),
        );
        let batches: Vec<RecordBatch> = plan
            .execute(0, ample_ctx)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![38, 39, 40]);
        assert_eq!(ample.reserved(), 0);

        let mut metrics = Default::default();
        lance_datafusion::exec::collect_execution_metrics(plan.as_ref(), &mut metrics);
        let candidates_read = metrics
            .all_counts
            .get("candidates_read")
            .copied()
            .unwrap_or(0);
        assert!(
            candidates_read > 3,
            "expected FtsRefillExec retry with candidates_read > k=3 (frozen_indexed={frozen_indexed}), got {candidates_read}"
        );

        // Tight pool fails closed cleanly with ResourcesExhausted and zero leak.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let tight_ctx = Arc::new(
            datafusion::execution::TaskContext::default().with_runtime(Arc::new(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(tight.clone())
                    .build()
                    .unwrap(),
            )),
        );
        let err = match plan.execute(0, tight_ctx) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(
                err,
                datafusion::error::DataFusionError::ResourcesExhausted(_)
            ),
            "expected ResourcesExhausted under tight pool (frozen_indexed={frozen_indexed}), got {err:?}"
        );
        assert_eq!(tight.reserved(), 0);
    }
}
