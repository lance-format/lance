// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemTableScanner builder for creating query execution plans.

use std::sync::Arc;

use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Field, SchemaRef};
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::{Expr, SessionContext};
use datafusion_physical_expr::PhysicalExprRef;
use futures::TryStreamExt;
use lance_core::datatypes::{Schema as LanceSchema, parse_field_path};
use lance_core::{Error, ROW_ID, Result};
use lance_datafusion::planner::Planner;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{FtsQuery as IndexFtsQuery, Operator};
use lance_index::scalar::inverted::{DOC_INDEX_FIELD, DocumentGranularity};
use lance_linalg::distance::DistanceType;
use tokio::sync::watch;

use super::exec::{
    FtsIndexExec, MemTableBruteForceVectorExec, MemTableDedupScanExec, MemTableScanExec,
    SCORE_COLUMN, ScalarMemIndexExec, TransientFtsIndexSpec, VectorIndexExec,
};
use crate::dataset::mem_wal::index::{FtsQueryExpr, IndexedFilter, MemTableVisibility};
use crate::dataset::mem_wal::scanner::{
    SearchQuery, SearchState, exec::validate_pk_types, normalize_vector_query_to_fsl,
    parse_filter_expr, reject_unresolved_multivector_query, resolve_field_in_schema,
    resolve_vector_column_shape, validate_nearest_query, validate_vector_distance_type,
};

use crate::dataset::mem_wal::index::IndexStore;
use crate::dataset::mem_wal::index::{
    FtsMemQuery, SearchOptions, VectorMemQuery, plan_filter, plan_scoped_filter,
};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::nested_btree::NestedBTree;

/// Vector search query parameters.
#[derive(Debug, Clone)]
pub struct VectorQuery {
    /// Column name containing vectors.
    pub column: String,
    /// Query vector.
    pub query_vector: Arc<dyn Array>,
    /// Number of results to return.
    pub k: usize,
    /// The minimum number of probes to search. More partitions may be searched
    /// if needed to satisfy k results or recall requirements. Defaults to 1.
    pub nprobes: usize,
    /// The maximum number of probes to search. If None, all partitions may be
    /// searched if needed to satisfy k results.
    pub maximum_nprobes: Option<usize>,
    /// Distance metric type. If None, uses the index's metric.
    pub distance_type: Option<DistanceType>,
    /// Number of candidates to reserve for HNSW search.
    pub ef: Option<usize>,
    /// Refine factor for re-ranking results using original vectors.
    pub refine_factor: Option<u32>,
    /// The lower bound (inclusive) of the distance to be searched.
    pub distance_lower_bound: Option<f32>,
    /// The upper bound (exclusive) of the distance to be searched.
    pub distance_upper_bound: Option<f32>,
}

impl VectorQuery {
    /// The question a vector index is asked, exactly as it will be searched.
    pub(crate) fn mem_query(&self) -> Result<VectorMemQuery> {
        use arrow_array::cast::AsArray;

        crate::dataset::mem_wal::scanner::validate_query_non_null(self.query_vector.as_ref())?;
        let vector = match self.query_vector.as_fixed_size_list_opt() {
            Some(vectors) => vectors.clone(),
            None => {
                let values = self.query_vector.clone();
                let dim = values.len() as i32;
                let item = Arc::new(Field::new("item", values.data_type().clone(), true));
                arrow_array::FixedSizeListArray::try_new(item, dim, values, None).map_err(|e| {
                    Error::invalid_input(format!(
                        "the query vector does not form a vector of dimension {dim}: {e}"
                    ))
                })?
            }
        };
        Ok(VectorMemQuery {
            vector,
            k: self.k,
            ef: self.ef,
            distance_type: self.distance_type,
        })
    }
}

/// Full-text search query parameters.
///
/// The query itself is an [`FtsQueryExpr`] — the same tree the in-memory
/// inverted index evaluates — so every shape the index supports (nested
/// boolean, boost with a negative clause, phrase, fuzzy) reaches it without a
/// lossy intermediate form. Everything outside the tree here is execution
/// policy rather than the query: which document unit and the recall/latency
/// knobs. The columns searched live on the tree's leaves — [`Self::columns`]
/// reads them back out — so there is no second copy to fall out of step with it.
#[derive(Debug, Clone)]
pub struct FtsQuery {
    /// The query tree, evaluated as given by the memtable's inverted index.
    /// Every leaf names the column it searches; the memtable routes each leaf
    /// to that column's index.
    pub expr: FtsQueryExpr,
    /// Logical document unit. Defaults to one document per dataset row.
    pub document_granularity: DocumentGranularity,
    /// WAND factor for early termination (0.0 to 1.0).
    /// 1.0 = full recall (default), <1.0 = faster but may miss low-scoring results.
    pub wand_factor: f32,
    /// Query-level result limit.
    pub limit: Option<usize>,
    /// Whether to also search the mutable tail (rows written since the last
    /// freeze). `true` (default) = read-your-writes; `false` = search only the
    /// immutable frozen partitions (the Lucene model), trading read-recency for
    /// query latency. See [`crate::dataset::mem_wal::index::SearchOptions`].
    pub include_tail: bool,
}

/// Default WAND factor for full recall (no early termination).
pub const DEFAULT_WAND_FACTOR: f32 = 1.0;

impl FtsQuery {
    /// What each index this search reaches is asked: the whole tree for a
    /// search over one column, each leaf for a tree spanning several. Search
    /// options are left at their defaults; they must not decide the answer.
    pub(crate) fn index_questions(&self) -> Vec<(&str, FtsMemQuery)> {
        let ask = |expr: &FtsQueryExpr| FtsMemQuery {
            expr: expr.clone(),
            options: SearchOptions::new(),
            granularity: self.document_granularity,
        };
        match self.columns().as_slice() {
            [column] => vec![(column, ask(&self.expr))],
            _ => self
                .expr
                .bound_leaves()
                .into_iter()
                .map(|(column, leaf)| (column, ask(leaf)))
                .collect(),
        }
    }

    /// Whether every index this search reaches is there and answers its part.
    pub(crate) fn is_answered_by(&self, indexes: &IndexStore) -> bool {
        let questions = self.index_questions();
        !questions.is_empty()
            && questions
                .iter()
                .all(|(column, question)| indexes.index_answering(column, question).is_some())
    }

    /// Wrap an already-built query tree, binding every unbound leaf to
    /// `column`. Leaves that already name a column keep it.
    pub fn new(column: impl Into<String>, expr: FtsQueryExpr) -> Self {
        Self {
            expr: expr.bind_unbound_leaves(&column.into()),
            document_granularity: DocumentGranularity::Row,
            wand_factor: DEFAULT_WAND_FACTOR,
            limit: None,
            include_tail: true,
        }
    }

    /// Wrap a tree whose leaves name several columns. Every leaf must already
    /// carry its binding — there is no single column to fall back to.
    pub fn cross_column(expr: FtsQueryExpr) -> Result<Self> {
        let num_columns = expr.columns().len();
        if num_columns < 2 {
            return Err(Error::invalid_input(format!(
                "cross-column MemTable full-text search needs at least two bound columns, \
                 got {num_columns}"
            )));
        }
        if expr.has_unbound_leaf() {
            return Err(Error::invalid_input(
                "cross-column MemTable full-text search needs every leaf bound to a column; \
                 there is no single index to fall back to"
                    .to_string(),
            ));
        }
        Ok(Self {
            expr,
            document_granularity: DocumentGranularity::Row,
            wand_factor: DEFAULT_WAND_FACTOR,
            limit: None,
            include_tail: true,
        })
    }

    /// Distinct columns this query's leaves name, in tree order. A tree with
    /// no leaves at all (an empty boolean) names none.
    pub fn columns(&self) -> Vec<&str> {
        self.expr.columns()
    }

    /// Create a simple term match query.
    pub fn match_query(column: impl Into<String>, query: impl Into<String>) -> Self {
        Self::new(column, FtsQueryExpr::match_query(query))
    }

    pub fn match_query_with_operator(
        column: impl Into<String>,
        query: impl Into<String>,
        operator: Operator,
    ) -> Self {
        Self::new(
            column,
            FtsQueryExpr::match_query_with_operator(query, operator),
        )
    }

    /// Create a phrase query.
    pub fn phrase(column: impl Into<String>, query: impl Into<String>, slop: u32) -> Self {
        Self::new(column, FtsQueryExpr::phrase_with_slop(query, slop))
    }

    /// Create a Boolean query over plain terms. Nested clauses go through
    /// [`Self::new`] with a tree built on [`FtsQueryExpr::boolean`].
    pub fn boolean(
        column: impl Into<String>,
        must: Vec<String>,
        should: Vec<String>,
        must_not: Vec<String>,
    ) -> Self {
        let mut builder = FtsQueryExpr::boolean();
        for term in must {
            builder = builder.must(FtsQueryExpr::match_query(term));
        }
        for term in should {
            builder = builder.should(FtsQueryExpr::match_query(term));
        }
        for term in must_not {
            builder = builder.must_not(FtsQueryExpr::match_query(term));
        }
        Self::new(column, builder.build())
    }

    /// Create a fuzzy match query with auto-fuzziness.
    ///
    /// Auto-fuzziness is calculated based on token length:
    /// - 0-2 chars: 0 (exact match)
    /// - 3-5 chars: 1 edit allowed
    /// - 6+ chars: 2 edits allowed
    pub fn fuzzy(column: impl Into<String>, query: impl Into<String>) -> Self {
        Self::new(column, FtsQueryExpr::fuzzy(query))
    }

    /// Create a fuzzy match query with specified edit distance.
    pub fn fuzzy_with_distance(
        column: impl Into<String>,
        query: impl Into<String>,
        fuzziness: u32,
    ) -> Self {
        Self::new(column, FtsQueryExpr::fuzzy_with_distance(query, fuzziness))
    }

    /// Create a fuzzy match query with full options.
    pub fn fuzzy_with_options(
        column: impl Into<String>,
        query: impl Into<String>,
        fuzziness: Option<u32>,
        prefix_length: u32,
        max_expansions: usize,
    ) -> Self {
        Self::new(
            column,
            FtsQueryExpr::fuzzy_with_options(query, fuzziness, prefix_length, max_expansions),
        )
    }

    /// Set the WAND factor for early termination.
    ///
    /// - 1.0 = full recall (default)
    /// - 0.5 = prune documents scoring below 50% of the k-th best score
    /// - 0.0 = only return the absolute best match
    pub fn with_wand_factor(mut self, wand_factor: f32) -> Self {
        self.wand_factor = wand_factor.clamp(0.0, 1.0);
        self
    }

    pub fn with_limit(mut self, limit: Option<usize>) -> Self {
        self.limit = limit;
        self
    }

    /// Set whether to search the mutable tail (read-your-writes) or only the
    /// immutable frozen partitions (the Lucene model). Default `true`.
    pub fn with_include_tail(mut self, include_tail: bool) -> Self {
        self.include_tail = include_tail;
        self
    }

    pub fn with_document_granularity(mut self, document_granularity: DocumentGranularity) -> Self {
        self.document_granularity = document_granularity;
        self
    }
}

/// Convert an index-level [`FullTextSearchQuery`] into the MemTable's local
/// [`FtsQuery`], so the MemTable scanner shares the dataset `Scanner`'s FTS
/// entry type.
///
/// Every shape the in-memory inverted index can evaluate is carried across:
/// match (exact and fuzzy), phrase, boolean and boost, nested to any depth, and
/// over one column or several. Multi-match is the exception — its fields are
/// scored independently and fused by max, which the LSM planner decomposes
/// above this layer rather than expressing as one tree.
fn resolve_memtable_document_granularity(
    column: &str,
    requested: Option<DocumentGranularity>,
    indexes: Option<&IndexStore>,
) -> Result<DocumentGranularity> {
    let available = indexes
        .map(|indexes| indexes.fts_granularities_on(column))
        .unwrap_or_default();
    match requested {
        Some(requested) if available.is_empty() || available.contains(&requested) => Ok(requested),
        Some(requested) => Err(Error::invalid_input(format!(
            "FTS query for field '{column}' requested {requested:?} document granularity, but \
             the active MemTable FTS index uses a different granularity: {available:?}"
        ))),
        None if available.is_empty() => Ok(DocumentGranularity::Row),
        None if available.len() == 1 => Ok(available[0]),
        None => Err(Error::invalid_input(format!(
            "FTS query for field '{column}' is ambiguous because Row and ListElement active \
             MemTable indexes coexist; specify document_granularity"
        ))),
    }
}

pub fn local_fts_query(
    query: FullTextSearchQuery,
    indexes: Option<&IndexStore>,
) -> Result<FtsQuery> {
    let wand_factor = query.wand_factor.unwrap_or(DEFAULT_WAND_FACTOR);
    let limit = query
        .limit
        .map(|limit| {
            if limit < 0 {
                Err(Error::invalid_input(
                    "full-text search limit must be non-negative".to_string(),
                ))
            } else {
                Ok(limit as usize)
            }
        })
        .transpose()?;
    let require_column = |column: Option<String>| {
        column.ok_or_else(|| {
            Error::invalid_input(
                "full-text search requires a column; set it with \
                 `FullTextSearchQuery::with_column`"
                    .to_string(),
            )
        })
    };
    let requested = requested_document_granularity(&query.query)?;
    let expr = to_local_expr(&query.query)?;
    // Taken from the mapped tree rather than the index-level query: it is what
    // the arm evaluates, and its order is the tree's rather than a hash set's.
    let columns = expr
        .columns()
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let local = if columns.len() > 1 {
        // Each column resolves its granularity against its own index, and they
        // have to agree: the arm emits one schema, and `_doc_index` is present
        // or absent for the whole batch.
        let mut resolved = None;
        for column in &columns {
            let granularity = resolve_memtable_document_granularity(column, requested, indexes)?;
            match resolved {
                None => resolved = Some(granularity),
                Some(previous) if previous != granularity => {
                    return Err(Error::invalid_input(format!(
                        "cross-column full-text search resolved {previous:?} document \
                         granularity for an earlier column and {granularity:?} for \
                         '{column}'; they must agree"
                    )));
                }
                Some(_) => {}
            }
        }
        let document_granularity = resolved.unwrap_or(DocumentGranularity::Row);
        FtsQuery::cross_column(expr)?.with_document_granularity(document_granularity)
    } else {
        let column = require_column(columns.into_iter().next())?;
        let document_granularity =
            resolve_memtable_document_granularity(&column, requested, indexes)?;
        FtsQuery::new(column, expr).with_document_granularity(document_granularity)
    };
    Ok(local.with_wand_factor(wand_factor).with_limit(limit))
}

/// The document granularity the query asks for, erroring if its leaves disagree
/// — the memtable evaluates one index, so one granularity.
fn requested_document_granularity(query: &IndexFtsQuery) -> Result<Option<DocumentGranularity>> {
    fn visit(query: &IndexFtsQuery, current: &mut Option<DocumentGranularity>) -> Result<()> {
        let requested = match query {
            IndexFtsQuery::Match(m) => m.document_granularity,
            IndexFtsQuery::Phrase(p) => p.document_granularity,
            IndexFtsQuery::Boost(b) => {
                visit(&b.positive, current)?;
                return visit(&b.negative, current);
            }
            IndexFtsQuery::Boolean(b) => {
                for child in b.must.iter().chain(&b.should).chain(&b.must_not) {
                    visit(child, current)?;
                }
                return Ok(());
            }
            IndexFtsQuery::MultiMatch(m) => {
                for leaf in &m.match_queries {
                    visit(&IndexFtsQuery::Match(leaf.clone()), current)?;
                }
                return Ok(());
            }
            // BM25F blends the target columns per row, so combined_fields is
            // row-granular by construction and carries no granularity field.
            IndexFtsQuery::CombinedFields(_) => Some(DocumentGranularity::Row),
        };
        match (*current, requested) {
            (_, None) => {}
            (None, Some(requested)) => *current = Some(requested),
            (Some(current), Some(requested)) if current != requested => {
                return Err(Error::invalid_input(
                    "FTS queries cannot mix Row and ListElement document granularities".to_string(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
    let mut granularity = None;
    visit(query, &mut granularity)?;
    Ok(granularity)
}

/// Map an index-level query onto the tree the in-memory index evaluates.
///
/// Each leaf keeps the column the planner bound it to, so a tree spanning
/// several fields stays routable. Document granularity is still resolved once
/// for the whole query by the caller: the arm emits one schema.
fn to_local_expr(query: &IndexFtsQuery) -> Result<FtsQueryExpr> {
    fn bind(expr: FtsQueryExpr, column: Option<&String>) -> FtsQueryExpr {
        match column {
            Some(column) => expr.with_column(column.clone()),
            None => expr,
        }
    }
    Ok(match query {
        IndexFtsQuery::Match(m) if m.last_as_prefix => {
            return Err(Error::not_supported(
                "last_as_prefix is not supported for MemTable full text search yet",
            ));
        }
        IndexFtsQuery::Match(m) => bind(
            match m.fuzziness {
                // `Some(0)` is an exact match in the index model.
                Some(0) => FtsQueryExpr::match_query_with_operator(m.terms.clone(), m.operator)
                    .with_boost(m.boost),
                fuzziness => FtsQueryExpr::fuzzy_with_options(
                    m.terms.clone(),
                    fuzziness,
                    m.prefix_length,
                    m.max_expansions,
                )
                .with_operator(m.operator)
                .with_boost(m.boost),
            },
            m.column.as_ref(),
        ),
        IndexFtsQuery::Phrase(p) if p.allow_text_fallback => {
            return Err(Error::not_supported(
                "allow_text_fallback is not supported for MemTable full text search yet",
            ));
        }
        IndexFtsQuery::Phrase(p) => bind(
            FtsQueryExpr::phrase_with_slop(p.terms.clone(), p.slop),
            p.column.as_ref(),
        ),
        IndexFtsQuery::Boost(b) => FtsQueryExpr::boosting_with_negative(
            to_local_expr(&b.positive)?,
            to_local_expr(&b.negative)?,
            b.negative_boost,
        ),
        IndexFtsQuery::Boolean(b) => {
            let mut builder = FtsQueryExpr::boolean();
            for child in &b.must {
                builder = builder.must(to_local_expr(child)?);
            }
            for child in &b.should {
                builder = builder.should(to_local_expr(child)?);
            }
            for child in &b.must_not {
                builder = builder.must_not(to_local_expr(child)?);
            }
            builder.build()
        }
        IndexFtsQuery::MultiMatch(m) => FtsQueryExpr::MultiMatch {
            children: m
                .match_queries
                .iter()
                .map(|leaf| to_local_expr(&IndexFtsQuery::Match(leaf.clone())))
                .collect::<Result<_>>()?,
        },
        // BM25F needs corpus-wide field statistics that the in-memory index
        // does not maintain, so there is no local expression for it.
        IndexFtsQuery::CombinedFields(_) => {
            return Err(Error::not_supported(
                "MemTable full-text search does not support combined_fields (BM25F)".to_string(),
            ));
        }
    })
}

/// Scanner builder for querying MemTable data.
///
/// Provides a builder pattern similar to Lance's Scanner interface
/// for constructing DataFusion execution plans over in-memory data.
///
/// # Readable Prefix
///
/// The scanner snapshots one readable prefix at construction, so every plan it
/// builds cuts at the same bound. [`MemTableVisibility`] selects which prefix:
/// published, or the writer's own indexed prefix.
///
/// # Example
///
/// The builder methods take `&mut self` (mirroring
/// [`crate::dataset::scanner::Scanner`]), so configure the scanner with
/// statements rather than a fluent chain:
///
/// ```ignore
/// let mut scanner = MemTableScanner::new(batch_store, indexes, schema);
/// scanner.project(&["id", "name"])?;
/// scanner.filter("id > 10")?;
/// scanner.limit(Some(100), None)?;
///
/// let stream = scanner.try_into_stream().await?;
/// ```
#[derive(Clone)]
pub struct MemTableScanner {
    batch_store: Arc<BatchStore>,
    indexes: Arc<IndexStore>,
    schema: SchemaRef,
    /// Readable prefix frozen at scanner construction. Which `IndexStore`
    /// cursor it came from is this scanner's [`MemTableVisibility`].
    readable_count: usize,
    projection: Option<Vec<String>>,
    filter: Option<Expr>,
    limit: Option<usize>,
    offset: Option<usize>,
    /// Vector KNN and full-text search; mutually exclusive at plan time.
    search: SearchState<VectorQuery, FtsQuery>,
    use_index: bool,
    batch_size: Option<usize>,
    /// Whether to include _rowid column in output.
    /// In MemTable, _rowid is the row_position (global row offset).
    with_row_id: bool,
    /// Whether to include _rowaddr column in output.
    /// Same value as _rowid but named for compatibility with LSM scanner.
    with_row_address: bool,
    /// Primary-key columns, supplied by the LSM planner. When set, a filtered
    /// vector/FTS search evaluates the predicate against the newest version of
    /// each PK only, so an in-memtable update whose current version fails the
    /// predicate is excluded rather than leaking a stale older match.
    pk_columns: Option<Vec<String>>,
    /// Whether [`Self::create_dedup_plan`] may answer a filter from the filter
    /// indexes. Off reads every visible row.
    memtable_filter_indexes: bool,
    /// Optional deferred transient FTS index specification built lazily during
    /// `FtsIndexExec::execute` under the query's DataFusion `MemoryPool`.
    transient_fts: Option<TransientFtsIndexSpec>,
}

impl MemTableScanner {
    /// Create a new scanner over the published prefix.
    ///
    /// # Arguments
    ///
    /// * `batch_store` - Lock-free batch store containing the data
    /// * `indexes` - Index registry (carries the visibility cursors)
    /// * `schema` - Schema of the data
    pub fn new(batch_store: Arc<BatchStore>, indexes: Arc<IndexStore>, schema: SchemaRef) -> Self {
        Self::new_at_visibility(batch_store, indexes, schema, MemTableVisibility::Published)
    }

    /// As [`Self::new`], bounded by `visibility`. Snapshotted at construction,
    /// so every plan this scanner builds keys on one stable cursor.
    pub fn new_at_visibility(
        batch_store: Arc<BatchStore>,
        indexes: Arc<IndexStore>,
        schema: SchemaRef,
        visibility: MemTableVisibility,
    ) -> Self {
        let readable_count = indexes.prefix_count(visibility);
        Self::new_at_readable_count(batch_store, indexes, schema, readable_count)
    }

    /// As [`Self::new`], bounded by the first `readable_count` published batches
    /// the caller already snapshotted, so one query reads the memtable through a
    /// single cursor.
    pub(crate) fn new_at_readable_count(
        batch_store: Arc<BatchStore>,
        indexes: Arc<IndexStore>,
        schema: SchemaRef,
        readable_count: usize,
    ) -> Self {
        Self {
            batch_store,
            indexes,
            schema,
            readable_count,
            projection: None,
            filter: None,
            limit: None,
            offset: None,
            search: SearchState::new(),
            use_index: true,
            batch_size: None,
            with_row_id: false,
            with_row_address: false,
            pk_columns: None,
            memtable_filter_indexes: false,
            transient_fts: None,
        }
    }

    /// Configure a deferred query-local transient FTS index specification to be
    /// materialized lazily inside `FtsIndexExec::execute` under `TaskContext::memory_pool()`.
    pub(crate) fn with_transient_fts(&mut self, spec: TransientFtsIndexSpec) -> &mut Self {
        self.transient_fts = Some(spec);
        self
    }

    /// Let [`Self::create_dedup_plan`] answer a filter from the filter indexes,
    /// keeping a match only when it is its key's newest visible version. Past
    /// the match budget, or without a primary-key index, every visible row is
    /// read.
    pub fn with_memtable_filter_indexes(&mut self, enabled: bool) -> &mut Self {
        self.memtable_filter_indexes = enabled;
        self
    }

    /// Provide the primary-key columns. When set, a filtered vector/FTS search
    /// evaluates the predicate against the newest version of each PK only,
    /// preventing a stale older match from leaking past an in-memtable update
    /// whose current version fails the predicate.
    pub fn with_pk_columns(&mut self, pk_columns: Vec<String>) -> &mut Self {
        self.pk_columns = if pk_columns.is_empty() {
            None
        } else {
            Some(pk_columns)
        };
        self
    }

    /// Project only the specified columns. Mirrors
    /// [`crate::dataset::scanner::Scanner::project`].
    ///
    /// Special columns:
    /// - `_rowid`: Returns the row position (global row offset in MemTable)
    ///
    /// After [`Self::with_row_id`] or [`Self::with_row_address`], an empty list
    /// returns only those columns. To keep every data column, do not call this
    /// method.
    pub fn project<T: AsRef<str>>(&mut self, columns: &[T]) -> Result<&mut Self> {
        // Check if _rowid is requested in projection
        let mut filtered_columns = Vec::new();
        for col in columns {
            let col = col.as_ref();
            if col == ROW_ID {
                self.with_row_id = true;
            } else {
                filtered_columns.push(col.to_string());
            }
        }
        // Only set projection if there are non-special columns
        if !filtered_columns.is_empty() || self.with_row_id || self.with_row_address {
            self.projection = Some(filtered_columns);
        }
        Ok(self)
    }

    /// Include the _rowid column in output.
    ///
    /// In MemTable, _rowid is the row_position (global row offset).
    pub fn with_row_id(&mut self) -> &mut Self {
        self.with_row_id = true;
        self
    }

    /// The readable-prefix snapshot this scanner latched at construction. A
    /// downstream recency filter must key on this same snapshot (not a fresh
    /// read of the IndexStore cursor, which a concurrent append could have
    /// advanced) so it stays consistent with the rows the search saw.
    pub fn readable_count(&self) -> usize {
        self.readable_count
    }

    /// Include the _rowaddr column in output.
    ///
    /// Same value as _rowid but named for compatibility with LSM scanner.
    /// Used when scanning MemTable as part of a unified LSM scan.
    pub fn with_row_address(&mut self) -> &mut Self {
        self.with_row_address = true;
        self
    }

    /// Set a filter expression using SQL-like syntax.
    ///
    /// Column names resolve as described in [`parse_filter_expr`].
    pub fn filter(&mut self, filter_expr: &str) -> Result<&mut Self> {
        let expr = parse_filter_expr(self.schema.as_ref(), filter_expr)?;
        self.filter = Some(expr);
        Ok(self)
    }

    /// Set a filter expression directly.
    pub fn filter_expr(&mut self, expr: Expr) -> &mut Self {
        self.filter = Some(expr);
        self
    }

    /// Limit the number of results, with an optional offset. Mirrors
    /// [`crate::dataset::scanner::Scanner::limit`]: both bounds are `Option<i64>`
    /// and must be non-negative.
    pub fn limit(&mut self, limit: Option<i64>, offset: Option<i64>) -> Result<&mut Self> {
        if let Some(value) = limit
            && value < 0
        {
            return Err(Error::invalid_input(
                "limit must be non-negative".to_string(),
            ));
        }
        if let Some(value) = offset
            && value < 0
        {
            return Err(Error::invalid_input(
                "offset must be non-negative".to_string(),
            ));
        }
        self.limit = limit.map(|value| value as usize);
        self.offset = offset.map(|value| value as usize);
        Ok(self)
    }

    /// Set up a vector similarity search. Mirrors
    /// [`crate::dataset::scanner::Scanner::nearest`] — the query vector is passed
    /// by reference.
    ///
    /// # Arguments
    ///
    /// * `column` - The name of the vector column to search.
    /// * `query` - The query vector.
    /// * `k` - Number of nearest neighbors to return.
    pub fn nearest(&mut self, column: &str, query: &dyn Array, k: usize) -> Result<&mut Self> {
        validate_nearest_query(query, k)?;
        let query_vector: Arc<dyn Array> =
            if resolve_field_in_schema(&self.schema, column).is_some() {
                let shape = resolve_vector_column_shape(&self.schema, column)?;
                Arc::new(normalize_vector_query_to_fsl(query, &shape, column)?)
            } else {
                query.slice(0, query.len())
            };
        self.search.set_vector(VectorQuery {
            column: column.to_string(),
            query_vector,
            k,
            nprobes: 1,
            maximum_nprobes: None,
            distance_type: None,
            ef: None,
            refine_factor: None,
            distance_lower_bound: None,
            distance_upper_bound: None,
        });
        Ok(self)
    }

    /// Set the number of probes for IVF search.
    ///
    /// Sets both the minimum and maximum to `n`.
    pub fn nprobes(&mut self, n: usize) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.nprobes = n;
            q.maximum_nprobes = Some(n);
        } else {
            log::warn!("nprobes is not set because nearest has not been called yet");
        }
        self
    }

    /// Set the minimum number of probes for IVF search.
    ///
    /// This is the minimum number of partitions to search. More partitions may be
    /// searched if needed to satisfy k results or recall requirements. Defaults to 1.
    pub fn minimum_nprobes(&mut self, n: usize) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.nprobes = n;
        } else {
            log::warn!("minimum_nprobes is not set because nearest has not been called yet");
        }
        self
    }

    /// Set the maximum number of probes for IVF search.
    ///
    /// If not set, all partitions may be searched if needed to satisfy k results.
    pub fn maximum_nprobes(&mut self, n: usize) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.maximum_nprobes = Some(n);
        } else {
            log::warn!("maximum_nprobes is not set because nearest has not been called yet");
        }
        self
    }

    /// Set the distance metric type for vector search.
    ///
    /// If not set, uses the index's default metric type.
    pub fn distance_metric(&mut self, metric: DistanceType) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.distance_type = Some(metric);
        } else {
            log::warn!("distance_metric is not set because nearest has not been called yet");
        }
        self
    }

    /// Set the ef parameter for HNSW search.
    ///
    /// The number of candidates to reserve while searching. This controls the
    /// accuracy/speed tradeoff for HNSW-based indices.
    pub fn ef(&mut self, ef: usize) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.ef = Some(ef);
        } else {
            log::warn!("ef is not set because nearest has not been called yet");
        }
        self
    }

    /// Set the refine factor for re-ranking results.
    ///
    /// When set, the search will first retrieve `k * refine_factor` candidates
    /// using the approximate index, then re-rank them using the original vectors.
    pub fn refine(&mut self, factor: u32) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.refine_factor = Some(factor);
        } else {
            log::warn!("refine is not set because nearest has not been called yet");
        }
        self
    }

    /// Set the distance range for filtering results.
    ///
    /// * `lower` - The lower bound (inclusive) of the distance.
    /// * `upper` - The upper bound (exclusive) of the distance.
    pub fn distance_range(&mut self, lower: Option<f32>, upper: Option<f32>) -> &mut Self {
        if let Some(q) = self.search.vector_mut() {
            q.distance_lower_bound = lower;
            q.distance_upper_bound = upper;
        } else {
            log::warn!("distance_range is not set because nearest has not been called yet");
        }
        self
    }

    /// Set up a full-text search. Mirrors
    /// [`crate::dataset::scanner::Scanner::full_text_search`], taking a
    /// [`FullTextSearchQuery`] whose column is set via
    /// `FullTextSearchQuery::with_column`. Match (exact/fuzzy) and phrase leaf
    /// queries are supported; compound queries (boolean/boost/multi-match) are
    /// not yet supported by the MemTable path and return an error.
    pub fn full_text_search(&mut self, query: FullTextSearchQuery) -> Result<&mut Self> {
        let indexes = if self.transient_fts.is_some() {
            None
        } else {
            Some(self.indexes.as_ref())
        };
        self.search.set_full_text(local_fts_query(query, indexes)?);
        Ok(self)
    }

    /// Set up a full-text phrase search.
    ///
    /// # Arguments
    ///
    /// * `column` - The column to search.
    /// * `phrase` - The phrase to search for.
    /// * `slop` - Maximum allowed distance between consecutive tokens.
    ///   0 means exact phrase match (tokens must be adjacent).
    pub fn full_text_phrase(&mut self, column: &str, phrase: &str, slop: u32) -> &mut Self {
        self.search
            .set_full_text(FtsQuery::phrase(column, phrase, slop));
        self
    }

    /// Set up a full-text Boolean search.
    ///
    /// # Arguments
    ///
    /// * `column` - The column to search.
    /// * `must` - Terms that must match (intersection).
    /// * `should` - Terms that should match (adds to score).
    /// * `must_not` - Terms that must not match (exclusion).
    pub fn full_text_boolean(
        &mut self,
        column: &str,
        must: Vec<String>,
        should: Vec<String>,
        must_not: Vec<String>,
    ) -> &mut Self {
        self.search
            .set_full_text(FtsQuery::boolean(column, must, should, must_not));
        self
    }

    /// Set up a full-text fuzzy search with auto-fuzziness.
    ///
    /// Auto-fuzziness is calculated based on token length:
    /// - 0-2 chars: 0 (exact match)
    /// - 3-5 chars: 1 edit allowed
    /// - 6+ chars: 2 edits allowed
    ///
    /// # Arguments
    ///
    /// * `column` - The column to search.
    /// * `query` - The search query (may contain typos).
    pub fn full_text_fuzzy(&mut self, column: &str, query: &str) -> &mut Self {
        self.search.set_full_text(FtsQuery::fuzzy(column, query));
        self
    }

    /// Set up a full-text fuzzy search with specified edit distance.
    ///
    /// # Arguments
    ///
    /// * `column` - The column to search.
    /// * `query` - The search query (may contain typos).
    /// * `fuzziness` - Maximum edit distance (Levenshtein distance).
    pub fn full_text_fuzzy_with_distance(
        &mut self,
        column: &str,
        query: &str,
        fuzziness: u32,
    ) -> &mut Self {
        self.search
            .set_full_text(FtsQuery::fuzzy_with_distance(column, query, fuzziness));
        self
    }

    /// Set up a full-text fuzzy search with full options.
    ///
    /// # Arguments
    ///
    /// * `column` - The column to search.
    /// * `query` - The search query (may contain typos).
    /// * `fuzziness` - Maximum edit distance. None means auto-fuzziness.
    /// * `max_expansions` - Maximum number of terms to expand to.
    pub fn full_text_fuzzy_with_options(
        &mut self,
        column: &str,
        query: &str,
        fuzziness: Option<u32>,
        max_expansions: usize,
    ) -> &mut Self {
        self.search.set_full_text(FtsQuery::fuzzy_with_options(
            column,
            query,
            fuzziness,
            0,
            max_expansions,
        ));
        self
    }

    /// Set the WAND factor for FTS queries to control performance/recall tradeoff.
    ///
    /// This only applies when a full-text query is set.
    ///
    /// - 1.0 = full recall (default)
    /// - 0.5 = prune documents scoring below 50% of the k-th best score
    /// - 0.0 = only return the absolute best match
    ///
    /// # Arguments
    ///
    /// * `wand_factor` - Value between 0.0 and 1.0
    pub fn fts_wand_factor(&mut self, wand_factor: f32) -> &mut Self {
        if let Some(q) = self.search.full_text_mut() {
            q.wand_factor = wand_factor.clamp(0.0, 1.0);
        } else {
            log::warn!(
                "fts_wand_factor is not set because full_text_query has not been called yet"
            );
        }
        self
    }

    /// Choose whether FTS searches the mutable tail (read-your-writes, default)
    /// or only the immutable frozen partitions (the Lucene model — lower latency,
    /// does not reflect rows written since the last freeze). Only applies when a
    /// full-text query is set.
    pub fn fts_include_tail(&mut self, include_tail: bool) -> &mut Self {
        if let Some(q) = self.search.full_text_mut() {
            q.include_tail = include_tail;
        } else {
            log::warn!(
                "fts_include_tail is not set because full_text_query has not been called yet"
            );
        }
        self
    }

    /// Enable or disable index usage.
    pub fn use_index(&mut self, use_index: bool) -> &mut Self {
        self.use_index = use_index;
        self
    }

    /// Set the batch size for output.
    pub fn batch_size(&mut self, size: usize) -> &mut Self {
        self.batch_size = Some(size);
        self
    }

    /// Execute the scan and return a stream of record batches.
    pub async fn try_into_stream(&self) -> Result<SendableRecordBatchStream> {
        let plan = self.create_plan().await?;
        let ctx = SessionContext::new();
        let task_ctx = ctx.task_ctx();
        plan.execute(0, task_ctx)
            .map_err(|e| Error::io(format!("Failed to execute plan: {}", e)))
    }

    /// Execute the scan and collect all results into a single RecordBatch.
    pub async fn try_into_batch(&self) -> Result<RecordBatch> {
        let plan = self.create_plan().await?;
        let output_schema = plan.schema();
        let ctx = SessionContext::new();
        let task_ctx = ctx.task_ctx();
        let stream = plan
            .execute(0, task_ctx)
            .map_err(|e| Error::io(format!("Failed to execute plan: {}", e)))?;
        let batches: Vec<RecordBatch> = stream
            .try_collect()
            .await
            .map_err(|e| Error::io(format!("Failed to collect batches: {}", e)))?;

        if batches.is_empty() {
            return Ok(RecordBatch::new_empty(output_schema));
        }

        arrow_select::concat::concat_batches(&output_schema, &batches)
            .map_err(|e| Error::io(format!("Failed to concatenate batches: {}", e)))
    }

    /// Count the number of rows that match the query.
    pub async fn count_rows(&self) -> Result<u64> {
        let stream = self.try_into_stream().await?;
        let batches: Vec<RecordBatch> = stream
            .try_collect()
            .await
            .map_err(|e| Error::io(format!("Failed to count rows: {}", e)))?;

        Ok(batches.iter().map(|b| b.num_rows() as u64).sum())
    }

    /// Get the output schema after projection.
    ///
    /// If `with_row_id` is true, adds `_rowid` column at the end.
    /// If `with_row_address` is true, adds `_rowaddr` column at the end.
    pub fn output_schema(&self) -> Result<SchemaRef> {
        use super::exec::ROW_ADDRESS_COLUMN;

        let mut fields: Vec<Field> = self.projected_data_fields()?;

        // Add _rowid column if requested
        if self.with_row_id {
            fields.push(Field::new(ROW_ID, DataType::UInt64, true));
        }

        // Add _rowaddr column if requested
        if self.with_row_address {
            fields.push(Field::new(ROW_ADDRESS_COLUMN, DataType::UInt64, true));
        }

        Ok(Arc::new(arrow_schema::Schema::new(fields)))
    }

    /// Get the base output schema after projection, WITHOUT special columns like _rowid.
    /// This is used by index execs that add their own special columns.
    fn base_output_schema(&self) -> Result<SchemaRef> {
        Ok(Arc::new(arrow_schema::Schema::new(
            self.projected_data_fields()?,
        )))
    }

    /// Data columns this scan emits, with nested paths narrowed to the leaves
    /// they select — a projected `meta.a` yields `meta: Struct<a>`.
    ///
    /// An unresolvable column is an error here, matching
    /// [`Self::compute_projection_indices`].
    fn projected_data_fields(&self) -> Result<Vec<Field>> {
        let Some(ref projection) = self.projection else {
            return Ok(self
                .schema
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect());
        };
        let lance_schema = LanceSchema::try_from(self.schema.as_ref())?;
        let projected = lance_schema.project(projection)?;
        let arrow = arrow_schema::Schema::from(&projected);
        Ok(arrow.fields().iter().map(|f| f.as_ref().clone()).collect())
    }

    /// Create the execution plan based on the query configuration.
    pub async fn create_plan(&self) -> Result<Arc<dyn ExecutionPlan>> {
        match self
            .search
            .resolve("MemTableScanner cannot combine vector and full-text search")?
        {
            SearchQuery::Vector(query) => return self.plan_vector_search(query).await,
            SearchQuery::FullText(query) => return self.plan_fts_search(query).await,
            SearchQuery::Scan => {}
        }

        // Split the filter into index searches and whatever is left.
        if self.use_index
            && let Some(filter) = &self.filter
        {
            // Plan from the optimized expression the full scan evaluates; one
            // the optimizer rejects is reported by `plan_full_scan`.
            let planner = Planner::new(self.schema.clone());
            if let Ok(optimized) = planner.optimize_expr(filter.clone())
                && let Some(indexed) = plan_filter(&optimized, self.indexes.filter_catalog())?
            {
                return self.plan_index_query(indexed).await;
            }
        }

        // Fall back to full scan
        self.plan_full_scan().await
    }

    /// Plan a full table scan.
    async fn plan_full_scan(&self) -> Result<Arc<dyn ExecutionPlan>> {
        let projection_indices = self.compute_projection_indices()?;

        // Build filter predicate if present
        // Note: optimize_expr() must be called before create_physical_expr() to handle
        // type coercion (e.g., Int64 literal -> Int32 to match column type)
        let (filter_predicate, filter_expr) = if let Some(ref filter) = self.filter {
            let planner = Planner::new(self.schema.clone());
            let optimized = planner.optimize_expr(filter.clone())?;
            let predicate = planner.create_physical_expr(&optimized)?;
            (Some(predicate), Some(optimized))
        } else {
            (None, None)
        };

        let scan = MemTableScanExec::with_filter(
            self.batch_store.clone(),
            self.readable_count,
            projection_indices,
            self.output_schema()?,
            self.schema.clone(),
            self.with_row_id,
            self.with_row_address,
            filter_predicate,
            filter_expr,
        );

        let mut plan: Arc<dyn ExecutionPlan> = Arc::new(scan);

        // Apply limit / offset if present.
        if self.limit.is_some() || self.offset.unwrap_or(0) > 0 {
            plan = Arc::new(GlobalLimitExec::new(
                plan,
                self.offset.unwrap_or(0),
                self.limit,
            ));
        }

        Ok(plan)
    }

    /// Plan a newest-per-PK active-arm scan via `MemTableDedupScanExec` —
    /// dedup runs before the predicate so a PK whose newest version fails the
    /// filter cannot leak an older version that passes. With
    /// [`Self::with_memtable_filter_indexes`] on, a filter the indexes answer
    /// within the match budget is read from their matches instead, each kept
    /// only if it is its key's newest visible version. It never pushes a limit (the LSM caps
    /// results above the cross-source merge).
    pub async fn create_dedup_plan(&self, pk_columns: &[String]) -> Result<Arc<dyn ExecutionPlan>> {
        self.create_scoped_dedup_plan(pk_columns, None).await
    }

    pub(crate) async fn create_scoped_dedup_plan(
        &self,
        pk_columns: &[String],
        scope: Option<&NestedBTree>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.plan_dedup_scan(pk_columns, scope, false, None).await
    }

    /// Use the captured PK index for incremental count scans. Scalar index
    /// plans can accumulate all matches before yielding any results.
    pub(crate) async fn create_count_dedup_plan(
        &self,
        pk_columns: &[String],
        caller: Option<&watch::Receiver<()>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.plan_dedup_scan(pk_columns, None, true, caller).await
    }

    async fn plan_dedup_scan(
        &self,
        pk_columns: &[String],
        scope: Option<&NestedBTree>,
        is_count: bool,
        caller: Option<&watch::Receiver<()>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let pk_columns = &self.key_columns(pk_columns)?;
        validate_pk_types(&self.schema, pk_columns)?;

        let pk_indices = pk_columns
            .iter()
            .map(|name| {
                self.schema
                    .column_with_name(name)
                    .map(|(idx, _)| idx)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Primary key column '{}' not found in schema",
                            name
                        ))
                    })
            })
            .collect::<Result<Vec<usize>>>()?;

        let projection_indices = self.compute_projection_indices()?;

        // optimize_expr() must run before create_physical_expr() for type coercion.
        let (filter_predicate, filter_expr, logical_filter) = if let Some(ref filter) = self.filter
        {
            let planner = Planner::new(self.schema.clone());
            let optimized = planner.optimize_expr(filter.clone())?;
            let refine = if let Some(scope) = scope {
                scope.refine(optimized.clone())?
            } else {
                optimized.clone()
            };
            let predicate = planner.create_physical_expr(&refine)?;
            (Some(predicate), Some(refine), Some(optimized))
        } else {
            (None, None, None)
        };

        let dedup_scan = MemTableDedupScanExec::new(
            self.batch_store.clone(),
            self.readable_count,
            projection_indices.clone(),
            self.output_schema()?,
            pk_indices.clone(),
            self.with_row_id,
            self.with_row_address,
            filter_predicate.clone(),
            filter_expr,
        );
        if is_count {
            let scan = if self.indexes.has_pk_index() {
                dedup_scan.with_count_pk_index(self.indexes.clone(), caller.cloned())
            } else {
                dedup_scan
            };
            return Ok(Arc::new(scan));
        }
        let dedup_scan: Arc<dyn ExecutionPlan> = Arc::new(dedup_scan);

        // The newest-version check needs the primary-key index.
        let (true, Some(filter), true) = (
            self.memtable_filter_indexes,
            logical_filter.as_ref(),
            self.indexes.has_pk_index(),
        ) else {
            return Ok(dedup_scan);
        };
        let Some(indexed) = plan_scoped_filter(filter, self.indexes.filter_catalog(), scope)?
        else {
            return Ok(dedup_scan);
        };
        let index_exec = ScalarMemIndexExec::new(
            self.batch_store.clone(),
            self.indexes.clone(),
            indexed.searches,
            filter_predicate,
            indexed.is_whole_filter,
            self.readable_count,
            projection_indices,
            self.output_schema()?,
            self.with_row_id,
            self.with_row_address,
        )
        .with_newest_check(pk_indices, dedup_scan);
        Ok(Arc::new(index_exec))
    }

    /// Plan a filter answered from the memtable's indexes.
    ///
    /// When an index narrows or declines, or part of the filter has no index,
    /// the rows read are checked against the whole filter.
    async fn plan_index_query(&self, indexed: IndexedFilter) -> Result<Arc<dyn ExecutionPlan>> {
        let projection_indices = self.compute_projection_indices()?;
        let index_exec = ScalarMemIndexExec::new(
            self.batch_store.clone(),
            self.indexes.clone(),
            indexed.searches,
            self.filter_predicate()?,
            indexed.is_whole_filter,
            self.readable_count,
            projection_indices,
            self.output_schema()?,
            self.with_row_id,
            self.with_row_address,
        );
        self.apply_post_index_ops(Arc::new(index_exec)).await
    }

    /// Compile the optional logical `filter` into a physical predicate against
    /// the memtable schema, the way [`Self::plan_full_scan`] does.
    fn filter_predicate(&self) -> Result<Option<PhysicalExprRef>> {
        let Some(ref filter) = self.filter else {
            return Ok(None);
        };
        let planner = Planner::new(self.schema.clone());
        let optimized = planner.optimize_expr(filter.clone())?;
        Ok(Some(planner.create_physical_expr(&optimized)?))
    }

    /// Plan a vector similarity search.
    ///
    /// Always emits a plan whose output schema includes `_distance`: dispatches
    /// to [`VectorIndexExec`] when an index answers the search, otherwise to
    /// [`MemTableBruteForceVectorExec`]. The brute-force arm exists because the
    /// active memtable is the LSM's unindexed-rows path — when the HNSW config
    /// hasn't reached this writer yet (cold-start, or rows written between an
    /// index commit and the next memtable rotation), KNN must still produce
    /// correct, distance-bearing results so the LSM-level merge stays sound.
    async fn plan_vector_search(&self, query: &VectorQuery) -> Result<Arc<dyn ExecutionPlan>> {
        let max_readable = self.readable_count;
        let projection_indices = self.compute_projection_indices()?;
        let base_schema = self.base_output_schema()?;
        let filter_predicate = self.filter_predicate()?;
        let pk_columns = self
            .pk_columns
            .as_deref()
            .map(|columns| self.key_columns(columns))
            .transpose()?;
        if let Some(pk_columns) = &pk_columns {
            validate_pk_types(&self.schema, pk_columns)?;
        }

        // With a prefilter we use brute force rather than an ANN index because
        // traversal cannot honor an arbitrary predicate. With PK rewrites, we
        // also need exact newest-before-top-k semantics: a stale near vector
        // must not consume a top-k slot and hide the next live row. Pure
        // append-only PK data can always use the index; once overrides exist,
        // indexed search remains safe iff `IndexStore` has a complete
        // `SupersededLog` and the answering index natively filters superseded
        // rows. Raw scans (`pk_columns.is_none()`) leave `dedup_pk = false` so
        // superseded rows are always retained.
        // Resolve column shape and validate query + metric eagerly so empty
        // memtables fail closed on unsupported metrics/shapes, and skip HNSW
        // lookup for multivector columns (HnswMemIndex only indexes
        // FixedSizeList).
        let column_shape = if resolve_field_in_schema(&self.schema, &query.column).is_some() {
            let shape = resolve_vector_column_shape(&self.schema, &query.column)?;
            let normalized =
                normalize_vector_query_to_fsl(query.query_vector.as_ref(), &shape, &query.column)?;
            validate_vector_distance_type(
                query.distance_type.unwrap_or(DistanceType::L2),
                &shape,
                &normalized.value_type(),
            )?;
            Some(shape)
        } else {
            reject_unresolved_multivector_query(query.query_vector.as_ref(), &query.column)?;
            None
        };
        let is_multivector = column_shape
            .as_ref()
            .is_some_and(|shape| shape.is_multivector);
        let answering_index = if is_multivector {
            None
        } else {
            let mem_query = query.mem_query()?;
            self.indexes.index_answering(&query.column, &mem_query)
        };
        let dedup_pk = pk_columns.is_some();
        let hnsw_safe_with_pk = pk_columns
            .as_ref()
            .map(|_| {
                self.indexes.has_pk_index()
                    && (!self.indexes.pk_has_overrides()
                        || (self.indexes.superseded_log_is_complete()
                            && answering_index
                                .as_ref()
                                .is_some_and(|idx| idx.supports_superseded_filtering())))
            })
            .unwrap_or(true);
        // A distance lower bound excludes the *nearest* rows, and
        // `VectorIndexExec` can only drop them after the graph search has
        // already cut to k — leaving fewer than k in-range rows, or none.
        // Brute force filters the complete candidate set before its cut, so it
        // is the only correct arm here. An upper bound is safe on HNSW: it
        // trims the far tail, which the top-k would have dropped anyway.
        let hnsw_safe_with_bounds = query.distance_lower_bound.is_none();
        let exec: Arc<dyn ExecutionPlan> = if self.use_index
            && filter_predicate.is_none()
            && hnsw_safe_with_pk
            && hnsw_safe_with_bounds
            && answering_index.is_some()
        {
            Arc::new(
                VectorIndexExec::new(
                    self.batch_store.clone(),
                    self.indexes.clone(),
                    query.clone(),
                    max_readable,
                    projection_indices,
                    base_schema,
                    self.with_row_id,
                )?
                .with_dedup_pk(dedup_pk),
            )
        } else {
            let mut exec = MemTableBruteForceVectorExec::new(
                self.batch_store.clone(),
                query.clone(),
                max_readable,
                projection_indices,
                base_schema,
                self.with_row_id,
            )?
            .with_filter(filter_predicate)
            .with_pk_columns(pk_columns)
            .with_indexes(self.indexes.clone())
            .with_column_shape(column_shape);
            // Rank only the rows a filtered scan would read, via the same
            // index/leftover split of the filter.
            if self.use_index
                && let Some(filter) = &self.filter
            {
                let optimized = Planner::new(self.schema.clone()).optimize_expr(filter.clone())?;
                if let Some(indexed) = plan_filter(&optimized, self.indexes.filter_catalog())? {
                    exec = exec.with_index_filter(indexed.searches, indexed.is_whole_filter);
                }
            }
            Arc::new(exec)
        };
        self.apply_post_index_ops(exec).await
    }

    /// Plan a full-text search.
    ///
    /// Uses the effective visibility (min of max_readable and max_indexed) to ensure
    /// queries only see indexed data.
    async fn plan_fts_search(&self, query: &FtsQuery) -> Result<Arc<dyn ExecutionPlan>> {
        let max_readable = self.readable_count;
        let projection_indices = self.compute_projection_indices()?;
        let filter_predicate = self.filter_predicate()?;

        if let Some(ref spec) = self.transient_fts {
            if !spec.answers(query) {
                return self.empty_fts_plan(query.document_granularity);
            }
            let pk_columns = self
                .pk_columns
                .as_deref()
                .map(|columns| {
                    if spec.pk_columns.is_empty() {
                        Ok(columns.to_vec())
                    } else {
                        let spec_keys: Vec<String> =
                            spec.pk_columns.iter().map(|(n, _)| n.clone()).collect();
                        if columns.len() != spec_keys.len()
                            || !spec_keys.iter().all(|c| columns.contains(c))
                        {
                            return Err(Error::invalid_input(format!(
                                "primary-key columns {columns:?} differ from the transient FTS key columns {spec_keys:?}"
                            )));
                        }
                        Ok(spec_keys)
                    }
                })
                .transpose()?;
            if let Some(pk_columns) = &pk_columns {
                validate_pk_types(&self.schema, pk_columns)?;
            }
            let index_exec = FtsIndexExec::new_deferred(
                self.batch_store.clone(),
                spec.clone(),
                query.clone(),
                max_readable,
                projection_indices,
                self.base_output_schema()?,
                self.with_row_id,
            )?
            .with_filter(filter_predicate)
            .with_pk_columns(pk_columns);
            return self.apply_post_index_ops(Arc::new(index_exec)).await;
        }

        // A column without an answering index leaves the search unanswered.
        if !query.is_answered_by(&self.indexes) {
            return self.empty_fts_plan(query.document_granularity);
        }

        let pk_columns = self
            .pk_columns
            .as_deref()
            .map(|columns| self.key_columns(columns))
            .transpose()?;
        if let Some(pk_columns) = &pk_columns {
            validate_pk_types(&self.schema, pk_columns)?;
        }

        let index_exec = FtsIndexExec::new(
            self.batch_store.clone(),
            self.indexes.clone(),
            query.clone(),
            max_readable,
            projection_indices,
            self.base_output_schema()?,
            self.with_row_id,
        )?
        .with_filter(filter_predicate)
        .with_pk_columns(pk_columns);
        self.apply_post_index_ops(Arc::new(index_exec)).await
    }

    /// `pk_columns` in the key index's order, which its lookups expect. Errors
    /// if they name another key.
    fn key_columns(&self, pk_columns: &[String]) -> Result<Vec<String>> {
        let Some(index_key) = self.indexes.pk_columns() else {
            return Ok(pk_columns.to_vec());
        };
        if pk_columns.len() != index_key.len()
            || !index_key.iter().all(|column| pk_columns.contains(column))
        {
            return Err(Error::invalid_input(format!(
                "primary-key columns {pk_columns:?} differ from the memtable's key index columns {index_key:?}"
            )));
        }
        Ok(index_key.to_vec())
    }

    fn empty_fts_plan(
        &self,
        document_granularity: DocumentGranularity,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::physical_plan::empty::EmptyExec;

        let mut fields: Vec<Field> = self
            .base_output_schema()?
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        if document_granularity.is_list_element() {
            fields.push(DOC_INDEX_FIELD.clone());
        }
        fields.push(Field::new(SCORE_COLUMN, DataType::Float32, true));
        if self.with_row_id {
            fields.push(Field::new(ROW_ID, DataType::UInt64, true));
        }
        let schema = Arc::new(arrow_schema::Schema::new(fields));
        Ok(Arc::new(EmptyExec::new(schema)))
    }

    /// Apply limit and other post-processing operations.
    async fn apply_post_index_ops(
        &self,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut result = plan;

        if self.limit.is_some() || self.offset.unwrap_or(0) > 0 {
            result = Arc::new(GlobalLimitExec::new(
                result,
                self.offset.unwrap_or(0),
                self.limit,
            ));
        }

        Ok(result)
    }

    /// Compute column indices for projection.
    /// Top-level column indices this scan must materialize.
    ///
    /// A nested path contributes its *parent* index — the memtable batch stores
    /// whole columns, so `meta.a` is served by taking `meta` and narrowing it
    /// to [`Self::projected_data_fields`] downstream. Sibling leaves of one
    /// parent therefore collapse to a single index.
    fn compute_projection_indices(&self) -> Result<Option<Vec<usize>>> {
        let Some(ref columns) = self.projection else {
            return Ok(None);
        };
        let mut indices: Vec<usize> = Vec::with_capacity(columns.len());
        for name in columns {
            let top = parse_field_path(name)?
                .into_iter()
                .next()
                .ok_or_else(|| Error::invalid_input(format!("empty projection name: {}", name)))?;
            let (idx, _) = self.schema.column_with_name(&top).ok_or_else(|| {
                Error::invalid_input(format!("Column '{}' not found in schema", name))
            })?;
            if !indices.contains(&idx) {
                indices.push(idx);
            }
        }
        Ok(Some(indices))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::cast::AsArray;
    use datafusion::common::{DFSchema, stats::Precision};
    use datafusion::config::ConfigOptions;
    use datafusion::functions_aggregate::count::count_all;
    use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion::physical_expr::execution_props::ExecutionProps;
    use datafusion::physical_optimizer::{
        PhysicalOptimizerRule, aggregate_statistics::AggregateStatistics,
    };
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion_physical_expr::aggregate::LoweredAggregateBuilder;

    use crate::dataset::mem_wal::memtable::scanner::{fallback_reads, newest_checks};

    /// A deduplicated filtered read from the filter indexes returns what
    /// reading every row returns, across overwrites, deletes, rows not yet
    /// visible, every key type, single and composite, and filters over one
    /// index, two, or an index beside a predicate it cannot answer.
    #[tokio::test]
    async fn memtable_filter_indexes_answer_like_reading_every_row() {
        use crate::dataset::mem_wal::TOMBSTONE;
        use crate::dataset::mem_wal::wal::WriterCursors;
        use arrow_array::cast::AsArray;
        use lance_core::datatypes::Schema as LanceSchema;

        const COLOURS: [&str; 16] = [
            "red", "blue", "green", "amber", "black", "white", "grey", "pink", "cyan", "teal",
            "navy", "lime", "plum", "rose", "sand", "gold",
        ];
        const FILTERS: [&str; 17] = [
            "colour = 'red'",
            "colour IN ('red', 'blue')",
            "colour IS NULL",
            "colour = 'red' OR colour = 'green'",
            "colour > 'c'",
            "colour = 'red' AND b > 1",
            // Empty ranges: inverted, and a single point excluded at one end.
            "colour BETWEEN 'red' AND 'blue'",
            "colour > 'red' AND colour < 'blue'",
            "colour > 'red' AND colour <= 'red'",
            "n = 3",
            "n IN (1, 2)",
            "n < 3",
            "n BETWEEN 30 AND 10",
            "n > 20 AND n <= 20",
            // Both indexes in one filter, and an index beside a predicate it
            // cannot answer.
            "n > 30 AND colour = 'red'",
            "n = 3 OR colour = 'blue'",
            "n = 3 AND colour LIKE 'r%'",
        ];
        // Every key type a memtable key index accepts.
        const KEY_TYPES: [DataType; 13] = [
            DataType::Int32,
            DataType::Utf8,
            DataType::Int8,
            DataType::Int16,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Boolean,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary,
        ];

        let mut seed: u64 = 0x5eed;
        let mut next = |bound: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        let (mut checked_reads, mut full_reads) = (0, 0);
        // Twice through every pairing of key type with single or composite key.
        for round in 0..2 * 3 * KEY_TYPES.len() {
            let composite = round % 3 == 1;
            let key_type = KEY_TYPES[round % KEY_TYPES.len()].clone();
            let string_key = matches!(
                key_type,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
            );
            let schema = Arc::new(Schema::new(vec![
                Field::new("a", key_type.clone(), false),
                Field::new("b", DataType::Int32, false),
                Field::new("colour", DataType::Utf8, true),
                Field::new("n", DataType::Int32, true),
                Field::new(TOMBSTONE, DataType::Boolean, false),
            ]));
            let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
            let mut indexes = IndexStore::from_specs(
                &[
                    MemIndexSpec::btree("colour_idx", 2, "colour"),
                    MemIndexSpec::btree("n_idx", 3, "n"),
                ],
                &lance_schema,
                1024,
                64,
            )
            .unwrap();
            let pk: Vec<(String, i32)> = if composite {
                vec![("a".to_string(), 0), ("b".to_string(), 1)]
            } else {
                vec![("a".to_string(), 0)]
            };
            indexes.enable_pk_index(&pk);
            let cursors = Arc::new(WriterCursors::new(true));
            indexes.set_durability(cursors.clone(), 0);
            let batch_store = Arc::new(BatchStore::with_capacity(64));
            let batches = 1 + next(40) as usize;
            for position in 0..batches {
                let rows = 1 + next(16) as usize;
                let (mut a, mut b, mut colour, mut n, mut tombstone) =
                    (vec![], vec![], vec![], vec![], vec![]);
                for _ in 0..rows {
                    a.push(next(60) as i32);
                    b.push(if composite { next(3) as i32 } else { 1 });
                    let deleted = next(7) == 0;
                    colour.push(match next(17) {
                        _ if deleted => None,
                        16 => None,
                        c => Some(COLOURS[c as usize]),
                    });
                    n.push((!deleted && next(12) != 0).then(|| next(40) as i32));
                    tombstone.push(deleted);
                }
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        arrow_cast::cast(
                            &if string_key {
                                Arc::new(StringArray::from_iter_values(
                                    a.iter().map(|key| format!("key{key:03}")),
                                )) as arrow_array::ArrayRef
                            } else {
                                Arc::new(Int32Array::from(a)) as arrow_array::ArrayRef
                            },
                            &key_type,
                        )
                        .unwrap(),
                        Arc::new(Int32Array::from(b)),
                        Arc::new(StringArray::from(colour)),
                        Arc::new(Int32Array::from(n)),
                        Arc::new(BooleanArray::from(tombstone)),
                    ],
                )
                .unwrap();
                let (_, offset, _) = batch_store.append(batch.clone()).unwrap();
                indexes
                    .insert_with_batch_position(&batch, offset, Some(position))
                    .unwrap();
            }
            // Every batch is indexed; only a prefix is durable, so a newer
            // version of a key can sit in the index without being visible.
            cursors.advance_durable(next(batches as u64 + 1) as usize);
            let indexes = Arc::new(indexes);
            let pk_columns: Vec<String> = pk.iter().map(|(name, _)| name.clone()).collect();

            for filter in FILTERS {
                let filter = format!("({filter}) AND NOT {TOMBSTONE}");
                let read = async |from_indexes: bool| {
                    let mut scanner =
                        MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
                    scanner.filter(&filter).unwrap();
                    scanner.with_row_address();
                    scanner.with_memtable_filter_indexes(from_indexes);
                    let plan = scanner.create_dedup_plan(&pk_columns).await.unwrap();
                    let ctx = datafusion::prelude::SessionContext::new();
                    let batches = datafusion::physical_plan::collect(plan.clone(), ctx.task_ctx())
                        .await
                        .unwrap();
                    let mut rows: Vec<(u64, String, i32)> = Vec::new();
                    for batch in &batches {
                        let column = |name: &str| batch.column_by_name(name).unwrap().clone();
                        let address = column("_rowaddr");
                        let address = address.as_primitive::<arrow_array::types::UInt64Type>();
                        let a = arrow_cast::cast(&column("a"), &DataType::Utf8).unwrap();
                        let a = a.as_string::<i32>();
                        let b = column("b");
                        let b = b.as_primitive::<arrow_array::types::Int32Type>();
                        for row in 0..batch.num_rows() {
                            rows.push((address.value(row), a.value(row).to_string(), b.value(row)));
                        }
                    }
                    rows.sort_unstable();
                    (rows, newest_checks(&plan))
                };
                let (expected, _) = read(false).await;
                let (actual, checks) = read(true).await;
                assert_eq!(actual, expected, "round {round}, filter {filter}");
                if checks > 0 {
                    checked_reads += 1;
                } else {
                    full_reads += 1;
                }
            }
        }
        assert!(
            checked_reads > 100 && full_reads > 50,
            "both ways must be exercised: {checked_reads} checked, {full_reads} read in full"
        );
    }

    /// An index that lists matches past the budget still gets every row read
    /// rather than each match checked.
    #[tokio::test]
    async fn memtable_filter_indexes_read_every_row_past_the_budget_whatever_the_index() {
        use crate::dataset::mem_wal::index::test_plugin::{Deviation, wrapped};
        use lance_core::datatypes::Schema as LanceSchema;

        let schema = create_test_schema();
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let spec = wrapped(
            MemIndexSpec::btree("name_idx", 1, "name"),
            Deviation::IgnoresMatchBudget,
        );
        let mut indexes = IndexStore::from_specs(&[spec], &lance_schema, 1024, 16).unwrap();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        for position in 0..10 {
            let batch = create_test_batch(&schema, position as i32 * 10, 10);
            let (_, offset, _) = batch_store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, offset, Some(position))
                .unwrap();
        }
        let indexes = Arc::new(indexes);

        for (filter, rows, checked) in [
            ("name = 'name_42'", 1, true),
            ("name >= 'name_2'", 88, false),
        ] {
            let mut scanner =
                MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
            scanner.filter(filter).unwrap();
            scanner.with_memtable_filter_indexes(true);
            let plan = scanner
                .create_dedup_plan(&["id".to_string()])
                .await
                .unwrap();
            let ctx = datafusion::prelude::SessionContext::new();
            let batches = datafusion::physical_plan::collect(plan.clone(), ctx.task_ctx())
                .await
                .unwrap();
            assert_eq!(
                batches.iter().map(|b| b.num_rows()).sum::<usize>(),
                rows,
                "{filter}"
            );
            assert_eq!(newest_checks(&plan) > 0, checked, "{filter}");
            assert_eq!(fallback_reads(&plan), usize::from(!checked), "{filter}");
        }
    }

    use crate::dataset::mem_wal::index::MemIndexSpec;
    use crate::dataset::mem_wal::index::test_plugin::{Deviation, wrapped};
    use arrow_array::{
        ArrayRef, BooleanArray, Date32Array, Float64Array, Int32Array, Int64Array, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};

    fn create_test_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn create_test_batch(schema: &Schema, start_id: i32, count: usize) -> RecordBatch {
        let ids: Vec<i32> = (start_id..start_id + count as i32).collect();
        let names: Vec<String> = ids.iter().map(|id| format!("name_{}", id)).collect();

        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(names)),
            ],
        )
        .unwrap()
    }

    /// Create an IndexStore and insert batches with batch position tracking.
    fn create_index_store_with_batches(
        batch_store: &Arc<BatchStore>,
        schema: &Schema,
        batches: &[(i32, usize)], // (start_id, count)
    ) -> Arc<IndexStore> {
        let lance_schema = LanceSchema::try_from(schema).unwrap();
        let index_store = IndexStore::from_specs(
            &[MemIndexSpec::btree("id_idx", 0, "id")],
            &lance_schema,
            1_000,
            batches.len(),
        )
        .unwrap();

        let mut row_offset = 0u64;
        for (batch_pos, (start_id, count)) in batches.iter().enumerate() {
            let batch = create_test_batch(schema, *start_id, *count);
            batch_store.append(batch.clone()).unwrap();

            // Insert into indexes with batch position tracking
            index_store
                .insert_with_batch_position(&batch, row_offset, Some(batch_pos))
                .unwrap();

            row_offset += *count as u64;
        }

        Arc::new(index_store)
    }

    #[tokio::test]
    async fn test_scanner_basic_scan() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Insert test data with index tracking
        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let scanner = MemTableScanner::new(batch_store, indexes, schema.clone());

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 10);
    }

    #[tokio::test]
    async fn test_scanner_visibility_filtering() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Create index store and insert 2 batches (positions 0, 1)
        let mut index_store = IndexStore::new();
        index_store.add_btree("id_idx".to_string(), 0, "id".to_string());

        let batch1 = create_test_batch(&schema, 0, 10);
        batch_store.append(batch1.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch1, 0, Some(0))
            .unwrap();

        let batch2 = create_test_batch(&schema, 10, 10);
        batch_store.append(batch2.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch2, 10, Some(1))
            .unwrap();

        // Add a third batch to batch_store but DON'T index it
        let batch3 = create_test_batch(&schema, 20, 10);
        batch_store.append(batch3).unwrap();

        // Scanner should only see indexed data (batches 0 and 1)
        let indexes = Arc::new(index_store);
        let scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        let result = scanner.try_into_batch().await.unwrap();
        // readable_count is 1, so we see batches 0 and 1 (20 rows)
        assert_eq!(result.num_rows(), 20);
    }

    #[tokio::test]
    async fn test_scanner_projection() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.project(&["id"]).unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_columns(), 1);
        assert_eq!(result.schema().field(0).name(), "id");
    }

    /// `meta: Struct<a, b>` beside a flat column, for nested projection.
    fn nested_test_schema() -> SchemaRef {
        use arrow_schema::Fields;
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    Field::new("a", DataType::Int64, true),
                    Field::new("b", DataType::Utf8, true),
                ])),
                true,
            ),
        ]))
    }

    #[tokio::test]
    async fn projecting_a_struct_leaf_narrows_the_memtable_output() {
        use arrow_array::{Int64Array, StructArray};
        use arrow_schema::Fields;

        let schema = nested_test_schema();
        let meta_fields = Fields::from(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ]);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StructArray::new(
                    meta_fields,
                    vec![
                        Arc::new(Int64Array::from(vec![10, 20])),
                        Arc::new(StringArray::from(vec!["x", "y"])),
                    ],
                    None,
                )),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(8));
        batch_store.append(batch.clone()).unwrap();
        // Publishing through the index store is what makes the batch readable.
        let index_store = IndexStore::new();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let indexes = Arc::new(index_store);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);
        scanner.project(&["meta.a"]).unwrap();
        let result = scanner.try_into_batch().await.unwrap();

        assert_eq!(result.num_rows(), 2);
        assert_eq!(result.num_columns(), 1);
        let field = result.schema().field(0).clone();
        assert_eq!(field.name(), "meta");
        let DataType::Struct(children) = field.data_type() else {
            panic!("meta is not a struct: {:?}", field.data_type());
        };
        let names: Vec<&str> = children.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            vec!["a"],
            "sibling `b` must not survive the projection"
        );
    }

    #[tokio::test]
    async fn test_scanner_limit() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 100)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.limit(Some(10), None).unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 10);
    }

    #[tokio::test]
    async fn test_scanner_offset_without_limit() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.limit(Some(3), None).unwrap();
        scanner.limit(None, Some(2)).unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        let ids = result
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(ids, vec![2, 3, 4, 5, 6, 7, 8, 9]);
    }

    /// The B-tree answers what its parser claims; a negated list and a filter on
    /// an unindexed column are left to the scan, which still returns their rows.
    #[rstest::rstest]
    #[case::not_in("id NOT IN (1, 2)", vec![0, 3, 4, 5, 6, 7, 8, 9], "MemTableScanExec")]
    #[case::unindexed("name = 'name_3'", vec![3], "MemTableScanExec")]
    #[case::at_most("id <= 5", vec![0, 1, 2, 3, 4, 5], "ScalarMemIndexExec")]
    #[case::above("id > 5", vec![6, 7, 8, 9], "ScalarMemIndexExec")]
    #[tokio::test]
    async fn each_filter_takes_the_route_its_indexes_allow(
        #[case] filter: &str,
        #[case] expected: Vec<i32>,
        #[case] route: &str,
    ) {
        let schema = create_test_schema();
        let mut scanner = memtable_over(
            &[MemIndexSpec::btree("id_idx", 0, "id")],
            create_test_batch(&schema, 0, 10),
        );
        scanner.filter(filter).unwrap();
        let (ids, plan) = found(scanner).await.unwrap();
        assert!(plan.contains(route), "{filter} should take {route}: {plan}");
        assert_eq!(ids, expected);
    }

    /// A boost query routed through the public entry point has to score the way
    /// the compound scorer does — `positive - negative_boost * negative` — or
    /// active rows rank differently from committed rows for the same query, and
    /// can even differ in sign. Pins the formula, not just the ordering.
    #[test]
    fn public_boost_query_keeps_subtractive_scoring_in_memtable() {
        use crate::dataset::mem_wal::index::FtsMemIndex;
        use lance_index::scalar::inverted::query::{BoostQuery, MatchQuery};

        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![0, 1])),
                Arc::new(arrow_array::StringArray::from(vec!["alpha", "alpha beta"])),
            ],
        )
        .unwrap();
        let index = FtsMemIndex::new(1, "text".to_string());
        index.insert(&batch, 0).unwrap();

        let leaf = |terms: &str| {
            IndexFtsQuery::Match(
                MatchQuery::new(terms.to_string()).with_column(Some("text".to_string())),
            )
        };
        let negative_boost = 0.5;
        let query = FullTextSearchQuery::new_query(IndexFtsQuery::Boost(BoostQuery::new(
            leaf("alpha"),
            leaf("beta"),
            Some(negative_boost),
        )));
        let local = local_fts_query(query, None).unwrap();

        let score_of = |expr: &FtsQueryExpr| {
            index
                .search_query(expr)
                .into_iter()
                .find(|entry| entry.row_position == 1)
                .unwrap()
                .score
        };
        // Row 1 matches both clauses, so it is the one the demotion applies to.
        let actual = score_of(&local.expr);
        let positive = score_of(&FtsQueryExpr::match_query("alpha"));
        let negative = score_of(&FtsQueryExpr::match_query("beta"));
        assert!(
            (actual - (positive - negative_boost * negative)).abs() < 1e-5,
            "expected positive - {negative_boost} * negative = {}, got {actual}",
            positive - negative_boost * negative
        );
    }

    /// Each index query shape maps to its local form; a leaf without a column is rejected.
    #[test]
    fn local_fts_query_maps_leaf_shapes_and_rejects_the_rest() {
        use lance_index::scalar::inverted::query::{
            BooleanQuery, BoostQuery, MatchQuery, MultiMatchQuery, Occur, Operator, PhraseQuery,
        };

        // Exact match (default fuzziness Some(0)) -> local Match, preserving the
        // old `full_text_search(col, terms)` behavior.
        let q = FullTextSearchQuery::new("hello".to_string())
            .with_column("text".to_string())
            .unwrap();
        let local = local_fts_query(q, None).unwrap();
        assert_eq!(local.columns(), ["text"]);
        assert!(
            matches!(local.expr, FtsQueryExpr::Match { query, operator, .. }
                if query == "hello" && operator == Operator::Or)
        );

        let mut indexes = IndexStore::new();
        indexes
            .add_fts_with_params(
                "tags_list_element_idx".to_string(),
                1,
                "tags".to_string(),
                lance_index::scalar::inverted::InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
            )
            .unwrap();
        let inferred = FullTextSearchQuery::new("hello".to_string())
            .with_column("tags".to_string())
            .unwrap();
        let inferred = local_fts_query(inferred, Some(&indexes)).unwrap();
        assert_eq!(
            inferred.document_granularity,
            DocumentGranularity::ListElement
        );
        let conflicting = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("hello".to_string())
                .with_column(Some("tags".to_string()))
                .with_document_granularity(DocumentGranularity::Row),
        ));
        assert!(
            local_fts_query(conflicting, Some(&indexes))
                .unwrap_err()
                .to_string()
                .contains("different granularity")
        );
        indexes
            .add_fts_with_params(
                "tags_idx".to_string(),
                1,
                "tags".to_string(),
                lance_index::scalar::inverted::InvertedIndexParams::default(),
            )
            .unwrap();
        let ambiguous = FullTextSearchQuery::new("hello".to_string())
            .with_column("tags".to_string())
            .unwrap();
        assert!(
            local_fts_query(ambiguous, Some(&indexes))
                .unwrap_err()
                .to_string()
                .contains("ambiguous")
        );

        let exact_and = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("hello world".to_string())
                .with_operator(Operator::And)
                .with_boost(3.0)
                .with_column(Some("text".to_string())),
        ));
        let local = local_fts_query(exact_and, None).unwrap();
        assert!(
            matches!(local.expr, FtsQueryExpr::Match { query, operator, boost, .. }
                if query == "hello world" && operator == Operator::And && boost == 3.0)
        );

        // Fuzzy match -> local Fuzzy carrying edit distance, prefix length, and boost.
        let fuzzy = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance".to_string())
                .with_fuzziness(Some(2))
                .with_prefix_length(2)
                .with_boost(2.5)
                .with_column(Some("text".to_string())),
        ));
        let local = local_fts_query(fuzzy, None).unwrap();
        assert!(
            matches!(local.expr, FtsQueryExpr::Fuzzy { fuzziness, prefix_length, boost, .. }
                if fuzziness == Some(2) && prefix_length == 2 && boost == 2.5)
        );

        // The MemTable index has no prefix expansion yet, so it refuses the
        // flag instead of matching `mem` exactly.
        let prefix = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance mem".to_string())
                .with_last_as_prefix(true)
                .with_column(Some("text".to_string())),
        ));
        let err = local_fts_query(prefix, None).unwrap_err();
        assert!(err.to_string().contains("last_as_prefix"), "{err}");

        let fuzzy_and = FullTextSearchQuery::new_query(IndexFtsQuery::Match(
            MatchQuery::new("lance memwal".to_string())
                .with_operator(Operator::And)
                .with_fuzziness(Some(1))
                .with_column(Some("text".to_string())),
        ));
        let local = local_fts_query(fuzzy_and, None).unwrap();
        assert!(
            matches!(
                local.expr,
                FtsQueryExpr::Fuzzy {
                    operator: Operator::And,
                    fuzziness: Some(1),
                    ..
                }
            ),
            "fuzzy AND maps to a conjunctive Fuzzy leaf"
        );

        // Phrase -> local Phrase.
        let phrase =
            PhraseQuery::new("quick fox".to_string()).with_column(Some("text".to_string()));
        let query = FullTextSearchQuery::new_query(phrase.clone().into());
        let local = local_fts_query(query, None).unwrap();
        assert!(matches!(local.expr, FtsQueryExpr::Phrase { .. }));

        // A MemTable index without positions finds no phrase, so the flag is
        // refused instead of losing the unflushed rows.
        let fallback = FullTextSearchQuery::new_query(phrase.with_allow_text_fallback(true).into());
        let err = local_fts_query(fallback, None).unwrap_err();
        assert!(err.to_string().contains("allow_text_fallback"), "{err}");

        // Compound (boolean) -> mapped onto the index's own tree, clause for
        // clause, rather than refused.
        let leaf = |terms: &str| {
            IndexFtsQuery::Match(
                MatchQuery::new(terms.to_string()).with_column(Some("text".to_string())),
            )
        };
        let boolean =
            FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(vec![
                (Occur::Must, leaf("x")),
                (Occur::MustNot, leaf("y")),
            ])));
        let local = local_fts_query(boolean, None).unwrap();
        let FtsQueryExpr::Boolean {
            must,
            should,
            must_not,
        } = &local.expr
        else {
            panic!("expected a Boolean expr, got {:?}", local.expr);
        };
        assert!(should.is_empty());
        assert!(
            matches!(&must[..], [FtsQueryExpr::Match { query, .. }] if query == "x"),
            "MUST clause lost: {must:?}"
        );
        assert!(
            matches!(&must_not[..], [FtsQueryExpr::Match { query, .. }] if query == "y"),
            "MUST_NOT clause lost: {must_not:?}"
        );

        // Boost -> positive and negative both carried, with the demotion factor.
        let boost = FullTextSearchQuery::new_query(IndexFtsQuery::Boost(BoostQuery::new(
            leaf("keep"),
            leaf("demote"),
            Some(0.25),
        )));
        let local = local_fts_query(boost, None).unwrap();
        let FtsQueryExpr::Boost {
            positive,
            negative,
            negative_boost,
        } = &local.expr
        else {
            panic!("expected a Boost expr, got {:?}", local.expr);
        };
        assert!(matches!(positive.as_ref(), FtsQueryExpr::Match { query, .. } if query == "keep"));
        let negative = negative.as_ref().expect("negative clause carried");
        assert!(
            matches!(negative.as_ref(), FtsQueryExpr::Match { query, .. } if query == "demote")
        );
        assert_eq!(*negative_boost, 0.25);

        // Nested: a boolean whose clause is itself a boolean.
        let nested =
            FullTextSearchQuery::new_query(IndexFtsQuery::Boolean(BooleanQuery::new(vec![(
                Occur::Must,
                IndexFtsQuery::Boolean(BooleanQuery::new(vec![(Occur::Should, leaf("deep"))])),
            )])));
        let local = local_fts_query(nested, None).unwrap();
        let FtsQueryExpr::Boolean { must, .. } = &local.expr else {
            panic!("expected a Boolean expr, got {:?}", local.expr);
        };
        assert!(
            matches!(&must[..], [FtsQueryExpr::Boolean { .. }]),
            "nesting flattened: {must:?}"
        );

        // Multi-match maps to a best-child node whose leaves keep their own
        // columns, so a tree spanning fields still routes leaf by leaf.
        let multi = FullTextSearchQuery::new_query(IndexFtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "x".to_string(),
                vec!["text".to_string(), "other".to_string()],
            )
            .unwrap(),
        ));
        let local = local_fts_query(multi, None).unwrap();
        let FtsQueryExpr::MultiMatch { children } = &local.expr else {
            panic!("expected a MultiMatch expr, got {:?}", local.expr);
        };
        assert_eq!(
            children
                .iter()
                .map(|child| child.column())
                .collect::<Vec<_>>(),
            [Some("text"), Some("other")]
        );
        assert_eq!(local.columns(), ["text", "other"]);

        // Missing column -> error.
        let no_col = FullTextSearchQuery::new("hi".to_string());
        assert!(
            local_fts_query(no_col, None).is_err(),
            "missing column must error"
        );
    }

    #[tokio::test]
    async fn full_text_search_honors_query_limit() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    "lance",
                    "lance filler",
                    "lance filler filler",
                ])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .limit(Some(1)),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            result.num_rows(),
            1,
            "query-level FTS limit must cap direct MemTableScanner results"
        );
    }

    #[tokio::test]
    async fn full_text_search_without_index_returns_empty_score_schema() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["needle", "needle"])),
            ],
        )
        .unwrap();
        batch_store.append(batch).unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(IndexStore::new()), schema);
        scanner
            .full_text_search(
                FullTextSearchQuery::new("needle".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 0);
        assert!(
            result.schema().field_with_name("_score").is_ok(),
            "missing FTS indexes should produce an empty FTS-shaped result"
        );
    }

    #[tokio::test]
    async fn full_text_search_prefilter_null_predicate_excludes_rows() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
            Field::new("active", DataType::Boolean, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["needle", "needle", "needle"])),
                Arc::new(BooleanArray::from(vec![None, Some(true), Some(false)])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.filter("active = true").unwrap();
        scanner
            .full_text_search(
                FullTextSearchQuery::new("needle".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        let ids = result
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(
            ids,
            vec![2],
            "NULL predicate results must be excluded from FTS prefilter candidates"
        );
    }

    #[tokio::test]
    async fn full_text_search_prefilter_disables_wand_pruning() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
            Field::new("active", DataType::Boolean, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["alpha beta gamma delta", "alpha"])),
                Arc::new(BooleanArray::from(vec![Some(false), Some(true)])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.filter("active = true").unwrap();
        scanner
            .full_text_search(
                FullTextSearchQuery::new("alpha beta gamma delta".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .wand_factor(Some(0.99)),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        let ids = result
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(
            ids,
            vec![2],
            "filtered FTS must not let WAND prune rows before the prefilter is applied"
        );
    }

    #[tokio::test]
    async fn full_text_search_append_only_pk_keeps_wand_pruning() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["alpha beta gamma delta", "alpha"])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.with_pk_columns(vec!["id".to_string()]);
        scanner
            .full_text_search(
                FullTextSearchQuery::new("alpha beta gamma delta".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .wand_factor(Some(0.99)),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        let ids = result
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(
            ids,
            vec![1],
            "append-only PK data should keep index WAND pruning enabled"
        );
    }

    #[tokio::test]
    async fn full_text_search_with_pk_rewrite_disables_index_limit_pushdown() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    "alpha beta gamma delta epsilon",
                    "other",
                    "alpha beta gamma delta",
                    "alpha",
                ])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.with_pk_columns(vec!["id".to_string()]);
        scanner
            .full_text_search(
                FullTextSearchQuery::new("alpha beta gamma delta epsilon".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .limit(Some(2)),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        let ids = result
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(
            ids,
            vec![2, 3],
            "FTS-only PK rewrites must disable index limit pushdown so live lower-scoring PKs can backfill"
        );
    }

    #[tokio::test]
    async fn full_text_search_with_pk_columns_drops_stale_filtered_hits() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
            Field::new("active", DataType::Boolean, false),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 1])),
                Arc::new(StringArray::from(vec!["needle", "needle"])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.with_pk_columns(vec!["id".to_string()]);
        scanner.filter("active = true").unwrap();
        scanner
            .full_text_search(
                FullTextSearchQuery::new("needle".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            result.num_rows(),
            0,
            "the older matching version must not leak when the newest PK fails the filter"
        );
    }

    #[tokio::test]
    async fn full_text_search_with_pk_columns_falls_back_without_pk_index() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
                Arc::new(StringArray::from(vec![
                    "needle stale",
                    "other",
                    "other",
                    "needle fresh",
                ])),
            ],
        )
        .unwrap();
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.with_pk_columns(vec!["id".to_string()]);
        scanner
            .full_text_search(
                FullTextSearchQuery::new("needle".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();

        let result = scanner
            .try_into_batch()
            .await
            .expect("FTS PK recency should fall back without a PK index");
        let ids = result
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(
            ids,
            vec![2],
            "without a PK index the batch-scan fallback must drop stale id=1 \
             but keep id=2 whose newest version still matches"
        );
    }

    #[tokio::test]
    async fn test_scanner_count_rows() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 50)]);

        let scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        let count = scanner.count_rows().await.unwrap();
        assert_eq!(count, 50);
    }

    #[tokio::test]
    async fn test_scanner_with_row_id() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.with_row_id();

        // Verify output schema includes _rowid
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 3);
        assert_eq!(output_schema.field(0).name(), "id");
        assert_eq!(output_schema.field(1).name(), "name");
        assert_eq!(output_schema.field(2).name(), "_rowid");
        assert_eq!(output_schema.field(2).data_type(), &DataType::UInt64);

        // Verify data includes correct row IDs
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_columns(), 3);
        assert_eq!(result.schema().field(2).name(), "_rowid");

        let row_ids = result
            .column(2)
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        assert_eq!(row_ids.len(), 10);
        // Row IDs should be 0-9 for a single batch
        for i in 0..10 {
            assert_eq!(row_ids.value(i), i as u64);
        }
    }

    #[tokio::test]
    async fn test_scanner_project_with_row_id() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        // Project only "id" and "_rowid"
        scanner.project(&["id", "_rowid"]).unwrap();

        // Verify output schema
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 2);
        assert_eq!(output_schema.field(0).name(), "id");
        assert_eq!(output_schema.field(1).name(), "_rowid");

        // Verify data
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_columns(), 2);
        assert_eq!(result.schema().field(0).name(), "id");
        assert_eq!(result.schema().field(1).name(), "_rowid");
    }

    #[tokio::test]
    async fn test_scanner_row_id_across_batches() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Insert two batches with 5 rows each
        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 5), (5, 5)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.with_row_id();

        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 10);

        let row_ids = result
            .column(2)
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();

        // Row IDs should be 0-9 across both batches
        for i in 0..10 {
            assert_eq!(row_ids.value(i), i as u64);
        }
    }

    #[test]
    fn test_output_schema_with_row_id() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let indexes = Arc::new(IndexStore::new());

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);

        // Without with_row_id, schema should not include _rowid
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 2);
        assert!(output_schema.field_with_name("_rowid").is_err());

        // With with_row_id, schema should include _rowid
        scanner.with_row_id();
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 3);
        assert!(output_schema.field_with_name("_rowid").is_ok());
    }

    #[test]
    fn test_project_extracts_row_id() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let indexes = Arc::new(IndexStore::new());

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);

        // Project with _rowid should set with_row_id flag
        scanner.project(&["id", "_rowid"]).unwrap();

        // with_row_id should be true now
        assert!(scanner.with_row_id);

        // _rowid should not be in projection list (it's handled separately)
        assert_eq!(scanner.projection, Some(vec!["id".to_string()]));

        // Output schema should include _rowid at the end
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 2);
        assert_eq!(output_schema.field(0).name(), "id");
        assert_eq!(output_schema.field(1).name(), "_rowid");
    }

    #[tokio::test]
    async fn test_scan_plan_with_row_id() {
        use crate::utils::test::assert_plan_node_equals;

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.with_row_id();

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan structure using assert_plan_node_equals
        assert_plan_node_equals(
            plan,
            "MemTableScanExec: projection=[id, name, _rowid], with_row_id=true",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_scan_plan_projection_with_row_id() {
        use crate::utils::test::assert_plan_node_equals;

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.project(&["id", "_rowid"]).unwrap();

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan structure with projection
        assert_plan_node_equals(
            plan,
            "MemTableScanExec: projection=[id, _rowid], with_row_id=true",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_scan_plan_without_row_id() {
        use crate::utils::test::assert_plan_node_equals;

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let scanner = MemTableScanner::new(batch_store, indexes, schema.clone());

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan structure without _rowid
        assert_plan_node_equals(
            plan,
            "MemTableScanExec: projection=[id, name], with_row_id=false",
        )
        .await
        .unwrap();
    }

    #[test]
    fn test_output_schema_with_row_address() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let indexes = Arc::new(IndexStore::new());

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);

        // Without with_row_address, schema should not include _rowaddr
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 2);
        assert!(output_schema.field_with_name("_rowaddr").is_err());

        // With with_row_address, schema should include _rowaddr
        scanner.with_row_address();
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 3);
        assert!(output_schema.field_with_name("_rowaddr").is_ok());
    }

    #[tokio::test]
    async fn test_scanner_with_row_address() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.with_row_address();

        // Verify output schema includes _rowaddr
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 3);
        assert_eq!(output_schema.field(0).name(), "id");
        assert_eq!(output_schema.field(1).name(), "name");
        assert_eq!(output_schema.field(2).name(), "_rowaddr");
        assert_eq!(output_schema.field(2).data_type(), &DataType::UInt64);

        // Verify data includes correct row addresses
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_columns(), 3);
        assert_eq!(result.schema().field(2).name(), "_rowaddr");

        let row_addrs = result
            .column(2)
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        assert_eq!(row_addrs.len(), 10);
        // Row addresses should be 0-9 for a single batch
        for i in 0..10 {
            assert_eq!(row_addrs.value(i), i as u64);
        }
    }

    #[tokio::test]
    async fn test_scan_plan_with_row_address() {
        use crate::utils::test::assert_plan_node_equals;

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 10)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.with_row_address();

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan structure with _rowaddr
        assert_plan_node_equals(
            plan,
            "MemTableScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_scanner_with_both_row_id_and_row_address() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let indexes = create_index_store_with_batches(&batch_store, &schema, &[(0, 5)]);

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        scanner.with_row_id();
        scanner.with_row_address();

        // Verify output schema includes both _rowid and _rowaddr
        let output_schema = scanner.output_schema().unwrap();
        assert_eq!(output_schema.fields().len(), 4);
        assert_eq!(output_schema.field(2).name(), "_rowid");
        assert_eq!(output_schema.field(3).name(), "_rowaddr");

        // Verify data
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_columns(), 4);

        let row_ids = result
            .column(2)
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        let row_addrs = result
            .column(3)
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();

        // Both should have the same values
        for i in 0..5 {
            assert_eq!(row_ids.value(i), i as u64);
            assert_eq!(row_addrs.value(i), i as u64);
        }
    }

    /// Regression: vector search against a column with no HNSW must still
    /// emit a plan whose output schema contains `_distance`. The earlier
    /// behaviour fell back to `plan_full_scan` (no `_distance`), which broke
    /// the LSM caller's `sort_by_distance` chain. Now the planner dispatches
    /// to `MemTableBruteForceVectorExec` instead — see
    /// [`super::super::exec::MemTableBruteForceVectorExec`].
    #[tokio::test]
    async fn test_plan_vector_search_without_hnsw_produces_distance_schema() {
        use std::sync::Arc;

        const DISTANCE_COLUMN: &str = "_distance";

        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));

        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let indexes = Arc::new(IndexStore::new()); // intentionally no HNSW

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema.clone());
        let query: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::Float32Array::from(vec![0.0_f32, 0.0_f32]));
        scanner.nearest("vector", query.as_ref(), 5).unwrap();

        let plan = scanner
            .create_plan()
            .await
            .expect("planner must produce a plan when no HNSW exists");
        let out_schema = plan.schema();
        assert!(
            out_schema.field_with_name(DISTANCE_COLUMN).is_ok(),
            "plan output schema missing `{DISTANCE_COLUMN}` — got {:?}",
            out_schema
        );
    }

    /// The HNSW graph's metric is baked into its structure, so a query asking
    /// for a different one must brute-force rather than traverse it. Without
    /// this the memtable silently answers in the graph's metric while the base
    /// arm answers in the requested one, and the union merges two scales.
    #[tokio::test]
    async fn vector_search_routes_to_brute_force_on_a_metric_mismatch() {
        use lance_linalg::distance::DistanceType;
        use std::sync::Arc;

        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));

        let plan_rendering_for = |requested: Option<DistanceType>| {
            let schema = schema.clone();
            async move {
                let batch_store = Arc::new(BatchStore::with_capacity(4));
                let mut indexes = IndexStore::new();
                indexes.add_hnsw(
                    "vector_hnsw".to_string(),
                    1,
                    "vector".to_string(),
                    DistanceType::Cosine,
                    64,
                    8,
                );
                let mut scanner =
                    MemTableScanner::new(batch_store, Arc::new(indexes), schema.clone());
                let query: Arc<dyn arrow_array::Array> =
                    Arc::new(arrow_array::Float32Array::from(vec![0.0_f32, 0.0_f32]));
                scanner.nearest("vector", query.as_ref(), 5).unwrap();
                if let Some(metric) = requested {
                    scanner.distance_metric(metric);
                }
                let plan = scanner.create_plan().await.unwrap();
                // The chosen exec sits under `apply_post_index_ops`'s wrappers,
                // so match on the rendered tree rather than the root node.
                format!(
                    "{}",
                    datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
                )
            }
        };

        let uses_graph = |rendered: &str| rendered.contains("VectorIndex");
        let uses_brute_force = |rendered: &str| rendered.contains("MemTableBruteForceVector");

        // Unset means "use the index's metric", so the graph is still usable.
        let unset = plan_rendering_for(None).await;
        assert!(uses_graph(&unset), "{unset}");
        // Matching the graph's own metric keeps the graph.
        let matching = plan_rendering_for(Some(DistanceType::Cosine)).await;
        assert!(uses_graph(&matching), "{matching}");
        // Disagreeing with it must not.
        for mismatched in [DistanceType::Dot, DistanceType::L2] {
            let rendered = plan_rendering_for(Some(mismatched)).await;
            assert!(
                uses_brute_force(&rendered) && !uses_graph(&rendered),
                "{mismatched:?} query must not traverse a cosine graph: {rendered}"
            );
        }
    }

    #[tokio::test]
    async fn test_nearest_rejects_invalid_query_shape() {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let indexes = Arc::new(IndexStore::new());

        let mut scanner =
            MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
        let query: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::Float32Array::from(vec![0.0_f32, 0.0_f32]));
        let Err(err) = scanner.nearest("vector", query.as_ref(), 0) else {
            panic!("zero-k vector search should fail");
        };
        assert!(
            err.to_string().contains("k must be positive"),
            "unexpected zero-k error: {err}"
        );

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);
        let empty_query: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::Float32Array::from(Vec::<f32>::new()));
        let Err(err) = scanner.nearest("vector", empty_query.as_ref(), 5) else {
            panic!("empty vector search should fail");
        };
        assert!(
            err.to_string().contains("non-zero length"),
            "unexpected empty-query error: {err}"
        );
    }

    #[tokio::test]
    async fn test_create_plan_rejects_vector_and_fts_combination() {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let indexes = Arc::new(IndexStore::new());

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);
        let query: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::Float32Array::from(vec![0.0_f32, 0.0_f32]));
        scanner.nearest("vector", query.as_ref(), 5).unwrap();
        scanner
            .full_text_search(
                FullTextSearchQuery::new("needle".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();

        let err = scanner
            .create_plan()
            .await
            .expect_err("vector and FTS search must not be silently combined");
        assert!(
            err.to_string().contains("vector and full-text search"),
            "unexpected combined-search error: {err}"
        );
    }

    #[tokio::test]
    async fn test_plan_vector_search_validates_pk_types() {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Float64, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let indexes = Arc::new(IndexStore::new());

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);
        scanner.with_pk_columns(vec!["id".to_string()]);
        let query: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::Float32Array::from(vec![0.0_f32, 0.0_f32]));
        scanner.nearest("vector", query.as_ref(), 5).unwrap();

        let err = scanner
            .create_plan()
            .await
            .expect_err("unsupported vector PK type must be rejected");
        assert!(
            err.to_string().contains("unsupported type Float64"),
            "unexpected error: {err}"
        );
    }

    /// A null is in no range, though each B-tree backend sorts null keys
    /// first.
    #[rstest::rstest]
    #[case::int(Arc::new(Int32Array::from(vec![None, Some(1), Some(3)])) as ArrayRef, "v < 2")]
    #[case::string(Arc::new(StringArray::from(vec![None, Some("a"), Some("c")])) as ArrayRef, "v < 'b'")]
    #[case::float(Arc::new(Float64Array::from(vec![None, Some(1.0), Some(3.0)])) as ArrayRef, "v < 2.0")]
    #[tokio::test]
    async fn an_open_lower_bound_excludes_nulls(#[case] values: ArrayRef, #[case] filter: &str) {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "v",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
        let mut scanner = memtable_over(&[MemIndexSpec::btree("v_idx", 0, "v")], batch);
        scanner.filter(filter).unwrap();
        let plan = scanner.create_plan().await.unwrap();
        assert!(
            datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string()
                .contains("ScalarMemIndexExec"),
            "the filter must reach the B-tree"
        );
        let found = scanner.try_into_batch().await.unwrap();
        assert_eq!(found.num_rows(), 1);
        assert_eq!(found["v"].null_count(), 0);
    }

    fn ids(batch: &RecordBatch) -> Vec<i32> {
        let mut ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        ids.sort_unstable();
        ids
    }

    /// A memtable holding `batch`, maintaining `specs`.
    fn memtable_over(specs: &[MemIndexSpec], batch: RecordBatch) -> MemTableScanner {
        let schema = batch.schema();
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let indexes = IndexStore::from_specs(specs, &lance_schema, 100, 4).unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let (position, offset, _) = batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, offset, Some(position))
            .unwrap();
        // Appended but never indexed, so not yet readable.
        batch_store.append(batch).unwrap();
        MemTableScanner::new(batch_store, Arc::new(indexes), schema)
    }

    fn id_btree(deviation: Deviation) -> MemIndexSpec {
        wrapped(MemIndexSpec::btree("id_idx", 0, "id"), deviation)
    }

    /// A filter whose leftover reads a column the projection drops still applies
    /// it, and each row keeps its own address.
    #[tokio::test]
    async fn the_index_route_rechecks_before_projecting() {
        let schema = create_test_schema();
        let mut scanner = memtable_over(
            &[MemIndexSpec::btree("id_idx", 0, "id")],
            create_test_batch(&schema, 0, 10),
        );
        scanner.filter("id >= 4 AND name = 'name_5'").unwrap();
        scanner.project(&["id"]).unwrap().with_row_address();
        let plan = scanner.create_plan().await.unwrap();
        assert!(
            datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string()
                .contains("ScalarMemIndexExec"),
            "the filter must reach the B-tree"
        );
        let found = scanner.try_into_batch().await.unwrap();
        assert!(found.column_by_name("name").is_none());
        assert_eq!(ids(&found), vec![5]);
        let addresses = found[super::super::exec::ROW_ADDRESS_COLUMN]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        assert_eq!(addresses.values().to_vec(), vec![5]);
    }

    /// With no maintained index on the key column, a key filter is answered by
    /// the memtable's own key index.
    #[rstest::rstest]
    #[case::equal("id = 4", vec![4])]
    #[case::listed("id IN (1, 7)", vec![1, 7])]
    #[case::range("id >= 8", vec![8, 9])]
    #[tokio::test]
    async fn a_key_filter_uses_the_memtables_own_key_index(
        #[case] filter: &str,
        #[case] expected: Vec<i32>,
    ) {
        let schema = create_test_schema();
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let mut indexes = IndexStore::from_specs(&[], &lance_schema, 100, 4).unwrap();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let batch = create_test_batch(&schema, 0, 10);
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let (position, offset, _) = batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, offset, Some(position))
            .unwrap();
        let mut scanner = MemTableScanner::new(batch_store, Arc::new(indexes), schema);
        scanner.filter(filter).unwrap();
        let (ids, plan) = found(scanner).await.unwrap();
        assert!(plan.contains("ScalarMemIndexExec"), "{plan}");
        assert_eq!(ids, expected);
    }

    /// Rows an index offers past what is readable are dropped before the read.
    #[tokio::test]
    async fn an_index_answer_past_the_readable_rows_is_cut() {
        let schema = create_test_schema();
        let mut scanner = memtable_over(
            &[id_btree(Deviation::AnswersPastVisible)],
            create_test_batch(&schema, 0, 10),
        );
        scanner.filter("id < 9").unwrap();
        let (ids, plan) = found(scanner).await.unwrap();
        assert!(plan.contains("ScalarMemIndexExec"), "{plan}");
        assert_eq!(ids, (0..9).collect::<Vec<_>>());
    }

    /// Rows an index offers only as candidates are checked against the filter
    /// before they are returned.
    #[tokio::test]
    async fn candidate_rows_are_rechecked_against_the_filter() {
        let schema = create_test_schema();
        let mut scanner = memtable_over(
            &[id_btree(Deviation::AnswersCandidates)],
            create_test_batch(&schema, 0, 10),
        );
        scanner.filter("id = 1").unwrap();
        assert_eq!(ids(&scanner.try_into_batch().await.unwrap()), vec![1]);
    }

    /// The ids `scanner` finds, and the plan that found them.
    async fn found(scanner: MemTableScanner) -> Result<(Vec<i32>, String)> {
        let plan = scanner.create_plan().await?;
        let plan = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
        );
        Ok((ids(&scanner.try_into_batch().await?), plan))
    }

    fn vector_batch() -> RecordBatch {
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let mut vectors = FixedSizeListBuilder::new(Float32Builder::new(), 2);
        for id in 0..20 {
            vectors.values().append_value(id as f32);
            vectors.values().append_value(id as f32 * 0.5);
            vectors.append(true);
        }
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..20).collect::<Vec<_>>())),
                Arc::new(vectors.finish()),
            ],
        )
        .unwrap()
    }

    #[rstest::rstest]
    #[case::fewer_than_k(3, 2, None, None, 3, 3)]
    #[case::empty(0, 0, None, None, 0, 0)]
    #[case::no_visible_rows(20, 0, None, None, 0, 0)]
    #[case::visibility(20, 1, None, None, 2, 2)]
    #[case::prefilter(20, 2, Some("id = 1"), None, 1, 10)]
    #[case::prefilter_no_matches(20, 2, Some("id > 99"), None, 0, 10)]
    #[case::distance_bound(20, 2, None, Some(0.5), 1, 10)]
    #[case::full_top_k(20, 2, None, None, 10, 10)]
    #[tokio::test]
    async fn vector_count_uses_actual_output(
        #[values(false, true)] has_index: bool,
        #[case] stored_rows: usize,
        #[case] readable_count: usize,
        #[case] filter: Option<&str>,
        #[case] distance_upper_bound: Option<f32>,
        #[case] expected_rows: usize,
        #[case] estimated_rows: usize,
    ) {
        let batch = vector_batch().slice(0, stored_rows);
        let schema = batch.schema();
        let batch_store = Arc::new(BatchStore::with_capacity(2));
        let mut indexes = IndexStore::new();
        if has_index {
            indexes.add_hnsw(
                "vector_idx".to_string(),
                1,
                "vector".to_string(),
                DistanceType::L2,
                32,
                2,
            );
        }
        // Split the visible prefix from later rows to exercise snapshot bounds.
        let first_rows = stored_rows.min(2);
        for (offset, rows) in [(0, first_rows), (first_rows, stored_rows - first_rows)] {
            if rows == 0 {
                continue;
            }
            let batch = batch.slice(offset, rows);
            let (position, row_offset, _) = batch_store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, row_offset, Some(position))
                .unwrap();
        }
        let mut scanner = MemTableScanner::new_at_readable_count(
            batch_store,
            Arc::new(indexes),
            schema,
            readable_count,
        );
        scanner
            .nearest(
                "vector",
                &arrow_array::Float32Array::from(vec![0.0, 0.0]),
                10,
            )
            .unwrap();
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        scanner.distance_range(None, distance_upper_bound);
        let input = scanner.create_plan().await.unwrap();
        let plan = datafusion::physical_plan::displayable(input.as_ref())
            .indent(true)
            .to_string();
        let route = if has_index && filter.is_none() {
            "VectorIndexExec"
        } else {
            "MemTableBruteForceVectorExec"
        };
        assert!(plan.contains(route), "{plan}");
        assert_eq!(
            scanner.try_into_batch().await.unwrap().num_rows(),
            expected_rows
        );

        let expr = count_all();
        let input_schema = input.schema();
        let df_schema = DFSchema::try_from(input_schema.as_ref().clone()).unwrap();
        let aggregate = LoweredAggregateBuilder::new(
            &expr,
            &df_schema,
            input_schema.as_ref(),
            &ExecutionProps::default(),
            &PhysicalPlanningContext::default(),
        )
        .with_name(expr.schema_name().to_string())
        .with_human_display(expr.human_display().to_string())
        .build()
        .unwrap()
        .aggregate;
        let count_plan = Arc::new(
            AggregateExec::try_new(
                AggregateMode::Single,
                PhysicalGroupBy::default(),
                vec![aggregate],
                vec![None],
                input.clone(),
                input_schema,
            )
            .unwrap(),
        );
        let optimized = AggregateStatistics::new()
            .optimize(count_plan, &ConfigOptions::default())
            .unwrap();
        let result =
            datafusion::physical_plan::collect(optimized, SessionContext::new().task_ctx())
                .await
                .unwrap();
        assert_eq!(
            result[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            expected_rows as i64,
            "optimized COUNT(*) must count the rows emitted by {route}"
        );
        assert_eq!(
            StatisticsContext::new()
                .compute(input.as_ref(), &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Inexact(estimated_rows)
        );
    }

    /// The three nearest neighbours, through an HNSW that deviates.
    fn nearest(deviation: Deviation) -> MemTableScanner {
        let mut scanner = memtable_over(
            &[wrapped(
                MemIndexSpec::hnsw("vector_idx", 1, "vector", DistanceType::L2),
                deviation,
            )],
            vector_batch(),
        );
        let query: Arc<dyn Array> = Arc::new(arrow_array::Float32Array::from(vec![3.0_f32, 1.5]));
        scanner.nearest("vector", query.as_ref(), 3).unwrap();
        scanner
    }

    /// A vector index is chosen by the search it will run: one that declines it
    /// leaves every vector to be read, one that only declines probes answers.
    #[rstest::rstest]
    #[case::declines_the_search(Deviation::DeclinesRealSearches, "MemTableBruteForceVector")]
    #[case::declines_only_probes(Deviation::DeclinesProbes, "VectorIndex")]
    #[tokio::test]
    async fn a_vector_index_is_chosen_by_the_real_search(
        #[case] deviation: Deviation,
        #[case] route: &str,
    ) {
        let (ids, plan) = found(nearest(deviation)).await.unwrap();
        assert_eq!(ids, vec![2, 3, 4]);
        assert!(plan.contains(route), "{plan}");
    }

    /// A text search for `5` in `name`, through a full-text index that deviates.
    fn name_search(deviation: Deviation) -> MemTableScanner {
        let schema = create_test_schema();
        let mut scanner = memtable_over(
            &[wrapped(MemIndexSpec::fts("name_fts", 1, "name"), deviation)],
            create_test_batch(&schema, 0, 10),
        );
        scanner
            .full_text_search(
                FullTextSearchQuery::new("5".to_string())
                    .with_column("name".to_string())
                    .unwrap(),
            )
            .unwrap();
        scanner
    }

    /// A full-text index that declines only the granularity probe still answers.
    #[tokio::test]
    async fn a_full_text_index_is_chosen_by_the_real_search() {
        let (ids, _) = found(name_search(Deviation::DeclinesProbes)).await.unwrap();
        assert_eq!(ids, vec![5]);
    }

    /// One text search over `title` and `body`, the index on `title` deviating.
    fn title_and_body_search(deviation: Deviation) -> MemTableScanner {
        use lance_index::scalar::inverted::query::{FtsQuery, MultiMatchQuery};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("title", DataType::Utf8, true),
            Field::new("body", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec!["red apple", "green pear", "plum"])),
                Arc::new(StringArray::from(vec!["sweet", "red skin", "sour"])),
            ],
        )
        .unwrap();
        let mut scanner = memtable_over(
            &[
                wrapped(MemIndexSpec::fts("title_fts", 1, "title"), deviation),
                MemIndexSpec::fts("body_fts", 2, "body"),
            ],
            batch,
        );
        let columns = vec!["title".to_string(), "body".to_string()];
        scanner
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::MultiMatch(
                MultiMatchQuery::try_new("red".to_string(), columns).unwrap(),
            )))
            .unwrap();
        scanner
    }

    #[derive(Debug, Clone, Copy)]
    enum Search {
        Filter,
        Nearest,
        Text,
        TextAcrossColumns,
    }

    impl Search {
        fn scanner(self, deviation: Deviation) -> MemTableScanner {
            match self {
                Self::Filter => {
                    let schema = create_test_schema();
                    let mut scanner =
                        memtable_over(&[id_btree(deviation)], create_test_batch(&schema, 0, 10));
                    scanner.filter("id < 3").unwrap();
                    scanner
                }
                Self::Nearest => nearest(deviation),
                Self::Text => name_search(deviation),
                Self::TextAcrossColumns => title_and_body_search(deviation),
            }
        }

        /// The ids an index that keeps its contract finds, and the plan node
        /// that asks it.
        fn expected(self) -> (Vec<i32>, &'static str) {
            match self {
                Self::Filter => (vec![0, 1, 2], "ScalarMemIndexExec"),
                Self::Nearest => (vec![2, 3, 4], "VectorIndexExec"),
                Self::Text => (vec![5], "FtsIndexExec"),
                Self::TextAcrossColumns => (vec![0, 1], "FtsIndexExec"),
            }
        }
    }

    /// Every search goes to its index and never returns a row past what is
    /// readable. An index that fails a search it accepted fails the search, and
    /// so does one that declines it, except for a filter, which then reads
    /// every row.
    #[rstest::rstest]
    #[tokio::test]
    async fn a_search_holds_its_index_to_what_it_accepted(
        #[values(
            Search::Filter,
            Search::Nearest,
            Search::Text,
            Search::TextAcrossColumns
        )]
        search: Search,
        #[values(
            Deviation::None,
            Deviation::AnswersPastVisible,
            Deviation::AcceptsThenDeclines,
            Deviation::AcceptsThenFails
        )]
        deviation: Deviation,
    ) {
        let result = found(search.scanner(deviation)).await;
        let message = match deviation {
            Deviation::AcceptsThenDeclines if !matches!(search, Search::Filter) => {
                "then did not answer it"
            }
            Deviation::AcceptsThenFails => "search failed",
            _ => {
                let (ids, route) = search.expected();
                let (found, plan) = result.unwrap();
                assert_eq!(found, ids);
                assert!(plan.contains(route), "{plan}");
                return;
            }
        };
        let error = result.unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    /// Twelve rows in three batches of the values a comparison most often gets
    /// wrong: nulls, both NaN signs, both zeros, the infinities, empty and
    /// non-ASCII text.
    /// Each `indexed` column has a B-tree, one on a `declining` column declines
    /// every filter, and `rid` names each row with no index.
    fn differential_memtable(
        indexed: &[&str],
        declining: &[&str],
    ) -> (Arc<BatchStore>, Arc<IndexStore>, SchemaRef) {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("rid", DataType::Int32, false),
            Field::new("i", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("b", DataType::Boolean, true),
            Field::new("d", DataType::Date32, true),
        ]));
        let ints = [
            Some(0i64),
            Some(-3),
            None,
            Some(7),
            Some(7),
            Some(i64::MIN),
            Some(i64::MAX),
            Some(2),
            None,
            Some(-1),
            Some(5),
            Some(0),
        ];
        let floats = [
            Some(0.0f64),
            Some(-0.0),
            None,
            Some(f64::NAN),
            Some(1.5),
            Some(-2.5),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(1.5),
            None,
            Some(3.0),
            Some(-f64::NAN),
        ];
        let strs = [
            Some("apple"),
            Some(""),
            None,
            Some("app"),
            Some("apricot"),
            Some("b"),
            Some("é"),
            Some("apple"),
            None,
            Some("zz"),
            Some("ap%"),
            Some("a_b"),
        ];
        let bools = [
            Some(true),
            Some(false),
            None,
            Some(true),
            Some(false),
            Some(false),
            Some(true),
            None,
            Some(true),
            Some(true),
            Some(false),
            None,
        ];
        let dates = [
            Some(0i32),
            Some(19000),
            None,
            Some(-1),
            Some(19000),
            Some(20000),
            Some(1),
            None,
            Some(19999),
            Some(0),
            Some(-365),
            Some(19001),
        ];
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let specs: Vec<MemIndexSpec> = indexed
            .iter()
            .map(|column| {
                let field_id = lance_schema.field(column).unwrap().id;
                let spec = MemIndexSpec::btree(format!("{column}_idx"), field_id, *column);
                if declining.contains(column) {
                    wrapped(spec, Deviation::AcceptsThenDeclines)
                } else {
                    spec
                }
            })
            .collect();
        let indexes = IndexStore::from_specs(&specs, &lance_schema, 1000, 16).unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        for chunk in 0..3usize {
            let range = chunk * 4..chunk * 4 + 4;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(
                        range.clone().map(|r| r as i32).collect::<Vec<_>>(),
                    )),
                    Arc::new(Int64Array::from(ints[range.clone()].to_vec())),
                    Arc::new(Float64Array::from(floats[range.clone()].to_vec())),
                    Arc::new(StringArray::from(strs[range.clone()].to_vec())),
                    Arc::new(BooleanArray::from(bools[range.clone()].to_vec())),
                    Arc::new(Date32Array::from(dates[range].to_vec())),
                ],
            )
            .unwrap();
            let (position, offset, _) = batch_store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, offset, Some(position))
                .unwrap();
        }
        (batch_store, Arc::new(indexes), schema)
    }

    async fn filtered_rids(
        memtable: &(Arc<BatchStore>, Arc<IndexStore>, SchemaRef),
        filter: &str,
        use_index: bool,
    ) -> Vec<i32> {
        let (batch_store, indexes, schema) = memtable;
        let mut scanner =
            MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
        scanner.filter(filter).unwrap();
        scanner.use_index(use_index);
        let batch = scanner.try_into_batch().await.unwrap();
        let mut rids = batch["rid"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        rids.sort_unstable();
        rids
    }

    /// Float filters treat both signs of zero and NaN as one value, through the
    /// B-tree and through a scan alike. The rows are asserted because a scan and an
    /// index can agree on the same wrong total-order answer.
    #[rstest::rstest]
    #[case::zero("f = 0.0", &[0, 1])]
    #[case::zero_list("f IN (0.0, 1.5)", &[0, 1, 4, 8])]
    #[case::nan("f = 'NaN'", &[3, 11])]
    #[case::upper_bound("f < 0.0", &[5, 7])]
    #[case::lower_bound("f > 1.0", &[3, 4, 6, 8, 10, 11])]
    #[case::two_sided_bound("f BETWEEN -3.0 AND 2.0", &[0, 1, 4, 5, 8])]
    #[case::negative_infinity_lower_bound("f >= '-Infinity'", &[0, 1, 3, 4, 5, 6, 7, 8, 10, 11])]
    #[case::infinity_upper_bound("f <= 'Infinity'", &[0, 1, 4, 5, 6, 7, 8, 10])]
    #[tokio::test]
    async fn indexed_float_filters_ignore_sign_encodings(
        #[case] filter: &str,
        #[case] expected: &[i32],
    ) {
        let memtable = differential_memtable(&["f"], &[]);
        let (batch_store, indexes, schema) = &memtable;
        let mut scanner =
            MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
        scanner.filter(filter).unwrap();
        let plan = scanner.create_plan().await.unwrap();
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(false)
            .to_string();
        assert!(plan.contains("ScalarMemIndexExec"), "{filter}: {plan}");
        for use_index in [false, true] {
            assert_eq!(
                filtered_rids(&memtable, filter, use_index).await,
                expected,
                "{filter} with use_index={use_index}"
            );
        }
    }

    /// Every filter returns the same rows through the indexes as reading every
    /// row, with indexes on some columns so filters mix both, and with an index
    /// that declines inside `AND` and `OR`.
    #[tokio::test]
    async fn an_index_answers_every_filter_the_way_a_scan_does() {
        let filters = [
            "i = 7",
            "i = 0",
            "i <> 7",
            "i < 0",
            "i <= 0",
            "i > 2",
            "i >= 2",
            "i BETWEEN -3 AND 5",
            "i IN (0, 7, 99)",
            "i IN (0, NULL)",
            "i NOT IN (0, 7)",
            "i IS NULL",
            "i IS NOT NULL",
            "i < -9223372036854775807",
            "i >= 9223372036854775807",
            "f = 0.0",
            "f = -0.0",
            "f = 'NaN'",
            "f > 1.0",
            "f >= 1.5",
            "f < 0.0",
            "f <= 0.0",
            "f < 'Infinity'",
            "f > '-Infinity'",
            "f IN (1.5, 3.0)",
            "f IS NULL",
            "f IS NOT NULL",
            "f BETWEEN -1.0 AND 1.0",
            "s = 'apple'",
            "s = ''",
            "s < 'b'",
            "s >= 'app'",
            "s > 'apple'",
            "s IN ('b', 'zz')",
            "s IS NULL",
            "s LIKE 'ap%'",
            "s LIKE 'app%'",
            "s LIKE 'a_b'",
            "s LIKE 'ap\\%%'",
            "s LIKE '%'",
            "s LIKE ''",
            "s = 'é'",
            "s > 'z'",
            "i > 0 AND s = 'apple'",
            "i > 0 OR s = 'b'",
            "i = 7 AND f = 1.5",
            "i = 7 OR f IS NULL",
            "(i < 0 OR i > 5) AND s IS NOT NULL",
            "NOT (i = 7)",
            "i = 7 AND rid > 3",
            "i = 7 OR rid = 0",
            "(i = 7 AND rid > 3) OR s = 'b'",
            "(i > 0 AND rid < 6) OR (s = 'apple' AND rid >= 6)",
            "rid >= 6 AND f > 0.0",
            "b",
            "NOT b",
            "b = true",
            "b = false",
            "b IS NULL",
            "b IS NOT TRUE",
            "b AND i > 0",
            "d = DATE '2022-01-08'",
            "d > DATE '1970-01-01'",
            "d <= DATE '1970-01-01'",
            "d BETWEEN DATE '1969-01-01' AND DATE '2022-01-08'",
            "d IS NULL",
            "d < DATE '2024-01-01' AND b",
        ];
        for (indexed, declining) in [
            (&["i", "f", "s", "b", "d"][..], &[][..]),
            (&["i"][..], &[][..]),
            (&["s", "f"][..], &[][..]),
            (&["b", "d"][..], &[][..]),
            (&["i", "f", "s", "b", "d"][..], &["s"][..]),
        ] {
            let memtable = differential_memtable(indexed, declining);
            if declining.is_empty() && indexed.len() == 5 {
                for filter in [
                    "i = 7",
                    "f = 0.0",
                    "s LIKE 'ap%'",
                    "b",
                    "d = DATE '2022-01-08'",
                    "(i = 7 AND rid > 3) OR s = 'b'",
                    "(i > 0 AND rid < 6) OR (s = 'apple' AND rid >= 6)",
                ] {
                    let (batch_store, indexes, schema) = &memtable;
                    let mut scanner =
                        MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
                    scanner.filter(filter).unwrap();
                    let plan = scanner.create_plan().await.unwrap();
                    let plan = datafusion::physical_plan::displayable(plan.as_ref())
                        .indent(false)
                        .to_string();
                    assert!(plan.contains("ScalarMemIndexExec"), "{filter}: {plan}");
                }
            }
            for filter in filters {
                let scanned = filtered_rids(&memtable, filter, false).await;
                let indexed_rids = filtered_rids(&memtable, filter, true).await;
                assert_eq!(
                    indexed_rids, scanned,
                    "`{filter}` with indexes on {indexed:?}, {declining:?} declining: index route vs reading every row"
                );
            }
        }
    }

    /// One row of [`prefilter_memtable`], kept for computing expected answers.
    struct PrefilterRow {
        id: i64,
        category: Option<String>,
        /// `None` for a delete: a newer version of the key with no vector.
        vector: Option<Vec<f32>>,
        batch: usize,
    }

    /// A memtable keyed on `id`, with a B-tree on `category` (16 values plus
    /// nulls) and an unindexed `vector`. Batches after the first rewrite
    /// `rewrites` earlier keys and delete `deletes` more. All batches are
    /// indexed; only the first `visible_batches` are visible.
    fn prefilter_memtable(
        batches: usize,
        batch_rows: usize,
        dim: i32,
        rewrites: usize,
        deletes: usize,
        visible_batches: usize,
    ) -> (
        Arc<BatchStore>,
        Arc<IndexStore>,
        SchemaRef,
        Vec<PrefilterRow>,
    ) {
        use crate::dataset::mem_wal::wal::WriterCursors;
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};

        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("category", DataType::Utf8, true),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
                true,
            ),
        ]));
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let mut indexes = IndexStore::from_specs(
            &[MemIndexSpec::btree("category_idx", 1, "category")],
            &lance_schema,
            batches * batch_rows,
            batches,
        )
        .unwrap();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        let cursors = Arc::new(WriterCursors::new(true));
        indexes.set_durability(cursors.clone(), 0);
        let batch_store = Arc::new(BatchStore::with_capacity(batches));

        let mut seed: u64 = 0x9e3779b97f4a7c15;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };
        let mut rows = Vec::new();
        let mut next_id = 0i64;
        for batch_index in 0..batches {
            let (mut ids, mut categories) = (vec![], vec![]);
            let mut vectors = FixedSizeListBuilder::new(Float32Builder::new(), dim);
            for row in 0..batch_rows {
                let id = if batch_index > 0 && row < rewrites + deletes {
                    (next() % next_id as u64) as i64
                } else {
                    next_id += 1;
                    next_id - 1
                };
                let deleted = batch_index > 0 && (rewrites..rewrites + deletes).contains(&row);
                let category = match next() % 17 {
                    _ if deleted => None,
                    16 => None,
                    c => Some(format!("cat{c:02}")),
                };
                let vector: Option<Vec<f32>> =
                    (!deleted).then(|| (0..dim).map(|_| (next() % 1000) as f32 / 1000.0).collect());
                match &vector {
                    Some(vector) => {
                        vectors.values().append_slice(vector);
                        vectors.append(true);
                    }
                    None => {
                        vectors.values().append_nulls(dim as usize);
                        vectors.append(false);
                    }
                }
                ids.push(id);
                categories.push(category.clone());
                rows.push(PrefilterRow {
                    id,
                    category,
                    vector,
                    batch: batch_index,
                });
            }
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(categories)),
                    Arc::new(vectors.finish()),
                ],
            )
            .unwrap();
            let (position, offset, _) = batch_store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, offset, Some(position))
                .unwrap();
        }
        cursors.advance_durable(visible_batches);
        (batch_store, Arc::new(indexes), schema, rows)
    }

    /// `(id, _distance)` of a prefiltered search, nearest first.
    async fn prefiltered_nearest(
        batch_store: &Arc<BatchStore>,
        indexes: &Arc<IndexStore>,
        schema: &SchemaRef,
        filter: &str,
        query: &[f32],
        (lower, upper): (Option<f32>, Option<f32>),
        k: usize,
    ) -> Vec<(i64, f32)> {
        use arrow_array::cast::AsArray;

        let mut scanner =
            MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
        scanner.with_pk_columns(vec!["id".to_string()]);
        scanner.filter(filter).unwrap();
        let query: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::Float32Array::from(query.to_vec()));
        scanner.nearest("vector", query.as_ref(), k).unwrap();
        scanner.distance_range(lower, upper);
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
        let distances = batch["_distance"].as_primitive::<arrow_array::types::Float32Type>();
        let mut out: Vec<(i64, f32)> = ids
            .values()
            .iter()
            .zip(distances.values().iter())
            .map(|(&id, &distance)| (id, distance))
            .collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        out
    }

    /// The nearest `k` keys whose newest version passes `keep`, computed
    /// directly from the rows written.
    fn expected_nearest(
        rows: &[PrefilterRow],
        visible_batches: usize,
        keep: impl Fn(&PrefilterRow) -> bool,
        query: &[f32],
        (lower, upper): (Option<f32>, Option<f32>),
        k: usize,
    ) -> Vec<(i64, f32)> {
        let mut newest: std::collections::HashMap<i64, &PrefilterRow> =
            std::collections::HashMap::new();
        for row in rows.iter().filter(|row| row.batch < visible_batches) {
            newest.insert(row.id, row);
        }
        let l2 = DistanceType::L2.try_func::<f32>().unwrap();
        let mut out: Vec<(i64, f32)> = newest
            .values()
            .filter(|row| keep(row))
            .filter_map(|row| Some((row.id, l2(query, row.vector.as_ref()?))))
            .filter(|&(_, d)| lower.is_none_or(|lb| d >= lb) && upper.is_none_or(|ub| d < ub))
            .collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        out.truncate(k);
        out
    }

    /// A prefiltered search ranks exactly the keys whose newest visible version
    /// passes the filter, with exact, partial, or no index answers, across
    /// rewrites, deletes, indexed-but-invisible rows, and distance bounds.
    #[tokio::test]
    async fn a_prefiltered_vector_search_ranks_only_the_newest_matching_versions() {
        type Keep = fn(&PrefilterRow) -> bool;
        let cases: [(&str, Keep); 5] = [
            ("category = 'cat03'", |row| {
                row.category.as_deref() == Some("cat03")
            }),
            ("category IN ('cat01', 'cat05', 'cat09')", |row| {
                matches!(row.category.as_deref(), Some("cat01" | "cat05" | "cat09"))
            }),
            // Matches about half the rows.
            ("category < 'cat08'", |row| {
                row.category.as_deref().is_some_and(|c| c < "cat08")
            }),
            // Only half of it is indexed.
            ("category = 'cat03' AND id % 2 = 0", |row| {
                row.category.as_deref() == Some("cat03") && row.id % 2 == 0
            }),
            // Nothing indexed.
            ("id % 7 = 3", |row| row.id % 7 == 3),
        ];
        // Six batches, the last two indexed but not yet visible.
        let (batch_store, indexes, schema, rows) = prefilter_memtable(6, 500, 4, 120, 30, 4);
        assert!(indexes.pk_has_overrides(), "the fixture must rewrite keys");
        for (filter, keep) in cases {
            for query in [[0.1, 0.2, 0.3, 0.4], [0.9, 0.1, 0.5, 0.7]] {
                for bounds in [(None, None), (Some(0.05), Some(0.6))] {
                    let got = prefiltered_nearest(
                        &batch_store,
                        &indexes,
                        &schema,
                        filter,
                        &query,
                        bounds,
                        10,
                    )
                    .await;
                    let expected = expected_nearest(&rows, 4, keep, &query, bounds, 10);
                    assert_eq!(
                        got.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                        expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                        "filter: {filter}, bounds: {bounds:?}"
                    );
                    for ((_, got), (_, expected)) in got.iter().zip(&expected) {
                        assert!((got - expected).abs() < 1e-5, "filter: {filter}");
                    }
                }
            }
        }
    }

    /// A memtable keyed on `(a, b)` with a B-tree on `category`: 64 keys
    /// `(i, 0)` in category `old`, then key `(3, 0)` rewritten into `new`.
    fn composite_key_memtable() -> (Arc<BatchStore>, Arc<IndexStore>, SchemaRef) {
        use arrow_array::FixedSizeListArray;
        use arrow_array::types::Float32Type;

        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("category", DataType::Utf8, true),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let mut indexes = IndexStore::from_specs(
            &[MemIndexSpec::btree("category_idx", 2, "category")],
            &lance_schema,
            128,
            4,
        )
        .unwrap();
        indexes.enable_pk_index(&[("a".to_string(), 0), ("b".to_string(), 1)]);
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let batch = |a: Vec<i32>, category: &str| {
            let rows = a.len();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(a.clone())),
                    Arc::new(Int32Array::from(vec![0; rows])),
                    Arc::new(StringArray::from(vec![category; rows])),
                    Arc::new(
                        FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                            a.iter().map(|&a| Some([Some(a as f32), Some(0.0)])),
                            2,
                        ),
                    ),
                ],
            )
            .unwrap()
        };
        for batch in [batch((0..64).collect(), "old"), batch(vec![3], "new")] {
            let (position, offset, _) = batch_store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, offset, Some(position))
                .unwrap();
        }
        assert!(indexes.pk_has_overrides());
        (batch_store, Arc::new(indexes), schema)
    }

    /// Key columns given in another order than the key index's still keep
    /// exactly each key's newest version, whether the filter is selective
    /// enough to seek the key index or broad enough to hash every key.
    #[rstest::rstest]
    #[case::seek("category = 'new'", 1)]
    #[case::hash("category IN ('old', 'new')", 64)]
    #[tokio::test]
    async fn reordered_composite_key_columns_keep_the_newest_version(
        #[case] filter: &str,
        #[case] expected_rows: usize,
    ) {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;

        let (batch_store, indexes, schema) = composite_key_memtable();
        let newest_of_3 = |batch: &RecordBatch| {
            let a = batch["a"].as_primitive::<Int32Type>();
            let category = batch["category"].as_string::<i32>();
            let versions: Vec<&str> = (0..batch.num_rows())
                .filter(|&row| a.value(row) == 3)
                .map(|row| category.value(row))
                .collect();
            assert_eq!(versions, ["new"], "filter: {filter}");
            assert_eq!(batch.num_rows(), expected_rows, "filter: {filter}");
        };
        let reordered = vec!["b".to_string(), "a".to_string()];

        let mut scanner =
            MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
        scanner.with_pk_columns(reordered.clone());
        scanner.filter(filter).unwrap();
        let query = arrow_array::Float32Array::from(vec![3.0, 0.0]);
        scanner.nearest("vector", &query, 100).unwrap();
        newest_of_3(&scanner.try_into_batch().await.unwrap());

        let mut scanner = MemTableScanner::new(batch_store, indexes, schema);
        scanner.filter(filter).unwrap();
        scanner.with_memtable_filter_indexes(true);
        let ctx = SessionContext::new();
        for plan in [
            scanner.create_dedup_plan(&reordered).await.unwrap(),
            scanner
                .create_count_dedup_plan(&reordered, None)
                .await
                .unwrap(),
        ] {
            let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx())
                .await
                .unwrap();
            newest_of_3(
                &arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap(),
            );
        }
    }

    /// Key columns naming another key than the key index's are rejected.
    #[tokio::test]
    async fn key_columns_naming_another_key_are_rejected() {
        let (batch_store, indexes, schema) = composite_key_memtable();
        let mut scanner =
            MemTableScanner::new(batch_store.clone(), indexes.clone(), schema.clone());
        scanner.with_pk_columns(vec!["a".to_string()]);
        let query = arrow_array::Float32Array::from(vec![3.0, 0.0]);
        scanner.nearest("vector", &query, 10).unwrap();
        let error = scanner.try_into_batch().await.unwrap_err().to_string();
        assert!(error.contains("key index"), "{error}");

        let scanner = MemTableScanner::new(batch_store, indexes, schema);
        let error = scanner
            .create_dedup_plan(&["a".to_string()])
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("key index"), "{error}");
    }

    /// Timing for prefiltered searches over 100,000 rows of 128-dim vectors,
    /// with and without key rewrites. Run optimized with `--ignored --nocapture`.
    #[tokio::test]
    #[ignore]
    #[allow(clippy::print_stdout)]
    async fn time_a_prefiltered_vector_search_over_a_large_memtable() {
        let query: Vec<f32> = (0..128).map(|i| (i % 10) as f32 / 10.0).collect();
        for rewrites in [0, 1_000] {
            let (batch_store, indexes, schema, _) =
                prefilter_memtable(10, 10_000, 128, rewrites, 0, 10);
            for filter in ["category = 'cat03'", "id % 16 = 3", "category < 'cat08'"] {
                let mut times = Vec::new();
                for _ in 0..11 {
                    let start = std::time::Instant::now();
                    prefiltered_nearest(
                        &batch_store,
                        &indexes,
                        &schema,
                        filter,
                        &query,
                        (None, None),
                        10,
                    )
                    .await;
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "rewrites={rewrites:5} filter={filter:20} median={:7.1} ms",
                    times[times.len() / 2]
                );
            }
        }
    }
}
