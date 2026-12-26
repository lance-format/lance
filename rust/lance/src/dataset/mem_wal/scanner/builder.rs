// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! LSM Scanner builder.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, FixedSizeListArray, RecordBatch};
use arrow_schema::{DataType, Field, SchemaRef};
use datafusion::common::ScalarValue;
use datafusion::logical_expr::Operator;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::{Expr, SessionContext};
use futures::TryStreamExt;
use lance_core::{Error, Result, is_system_column};
use lance_datafusion::expr::safe_coerce_scalar;
use lance_index::scalar::FullTextSearchQuery;
use lance_linalg::distance::DistanceType;
use tokio::sync::watch;
use uuid::Uuid;

use super::collector::{InMemoryMemTableRef, InMemoryMemTables, LsmDataSourceCollector};
use super::data_source::{FreshTierWatermark, ShardSnapshot};
use super::planner::{LsmScanPlanner, sort_top_k};
use super::point_lookup::LsmPointLookupPlanner;
use super::projection::{SystemColumns, validate_projection_names};
use super::sstable_cache::{DatasetCache, SsTableWarmer};
use super::vector_search::ProbeBounds;
use super::{SearchQuery, SearchState, unload_blob_v2_schema, validate_nearest_query};
use crate::dataset::Dataset;
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::dataset::mem_wal::nested_btree::NestedBTree;
use crate::dataset::mem_wal::util::derived_store_params;
use crate::dataset::scanner::ColumnOrdering;
use crate::dataset::utils::to_logical_stream;
use crate::session::Session;
use lance_io::storage::StorageParams;

/// Vector (KNN) search state, set by [`LsmScanner::nearest`] and friends. Mirrors
/// the subset of `lance::dataset::scanner::Query` the LSM vector planner honors.
#[derive(Debug, Clone)]
struct LsmVectorQuery {
    /// Vector column to search.
    column: String,
    /// Flat query vector (one vector; validated against the column dim in `create_plan`).
    key: Arc<dyn Array>,
    /// Number of nearest neighbors to fetch per source before the global merge.
    k: usize,
    /// IVF partition probe bounds for indexed arms.
    probe_bounds: ProbeBounds,
    /// Refine factor for the base and SSTable arms; `None` leaves them unrefined.
    refine_factor: Option<u32>,
    /// Distance metric; `None` defaults to L2 (matching the unindexed memtable arm).
    metric_type: Option<DistanceType>,
}

/// If `filter` is a point-lookup shape on `pk_col` — `pk = lit` (either
/// operand order) or `pk IN (lit, …)` — return the literal key values. Any
/// other shape returns `None`, so the scanner falls through to the general
/// scan plan. `IN` keys are normalized to `pk_type` only for deduplication;
/// the first original literal is retained so the lookup path still chooses
/// between its exact-type fast path and coercing fallback. A literal that
/// cannot be normalized routes the expression through the general scan.
fn extract_pk_point_keys(
    filter: &Expr,
    pk_col: &str,
    pk_type: &DataType,
) -> Option<Vec<ScalarValue>> {
    match filter {
        Expr::BinaryExpr(b) if matches!(b.op, Operator::Eq) => {
            match (b.left.as_ref(), b.right.as_ref()) {
                (Expr::Column(c), Expr::Literal(lit, _))
                | (Expr::Literal(lit, _), Expr::Column(c))
                    if c.name == pk_col =>
                {
                    Some(vec![lit.clone()])
                }
                _ => None,
            }
        }
        Expr::InList(in_list) if !in_list.negated => {
            let Expr::Column(c) = in_list.expr.as_ref() else {
                return None;
            };
            if c.name != pk_col {
                return None;
            }
            let mut vals = Vec::with_capacity(in_list.list.len());
            let mut seen = HashSet::with_capacity(in_list.list.len());
            for e in &in_list.list {
                let Expr::Literal(lit, _) = e else {
                    return None; // a non-literal IN element → not a point lookup
                };
                let identity = safe_coerce_scalar(lit, pk_type)?;
                if seen.insert(identity) {
                    vals.push(lit.clone());
                }
            }
            (!vals.is_empty()).then_some(vals)
        }
        _ => None,
    }
}

/// Either a base Lance table, or an explicit base path used to resolve
/// SSTable directories when no base dataset is configured.
enum BaseSource {
    Table(Arc<Dataset>),
    PathOnly(String),
}

/// The fixed-size-list element type and dimension of `column` in `schema`. Errors if the column
/// is missing or is not a fixed-size-list vector column.
fn vector_shape<'a>(schema: &'a arrow_schema::Schema, column: &str) -> Result<(&'a DataType, i32)> {
    let field = schema
        .field_with_name(column)
        .map_err(|_| Error::invalid_input(format!("vector column '{}' not found", column)))?;
    match field.data_type() {
        DataType::FixedSizeList(item, dim) => Ok((item.data_type(), *dim)),
        other => Err(Error::invalid_input(format!(
            "column '{}' is not a fixed-size-list vector (got {:?})",
            column, other
        ))),
    }
}

/// Wrap a flat Float32 or compatible Float16 query vector into a single-row `FixedSizeListArray` of
/// `dim`, as the vector planner expects. A pre-built single-row FSL passes
/// through unchanged. The query length must match the column dimension.
fn key_to_fsl(key: &dyn Array, dim: i32, element: &DataType) -> Result<FixedSizeListArray> {
    super::validate_query_non_null(key)?;
    if let Some(fsl) = key.as_any().downcast_ref::<FixedSizeListArray>() {
        // The LSM cross-source merge assumes a single query vector; a multi-row
        // FSL would otherwise flow through and silently produce wrong results.
        if fsl.len() != 1 {
            return Err(Error::invalid_input(format!(
                "LSM vector search supports a single query vector, got {} rows",
                fsl.len()
            )));
        }
        if fsl.value_length() != dim {
            return Err(Error::invalid_input(format!(
                "query vector dimension {} does not match column dimension {}",
                fsl.value_length(),
                dim
            )));
        }
        return Ok(fsl.clone());
    }
    if !(key.data_type() == &DataType::Float32
        || (element == &DataType::Float16 && key.data_type() == &DataType::Float16))
    {
        return Err(Error::invalid_input(if element == &DataType::Float16 {
            "query vector must be Float16 or Float32"
        } else {
            "query vector must be Float32"
        }));
    }
    if key.len() != dim as usize {
        return Err(Error::invalid_input(format!(
            "query vector dimension {} does not match column dimension {}",
            key.len(),
            dim
        )));
    }
    Ok(FixedSizeListArray::try_new(
        Arc::new(Field::new("item", key.data_type().clone(), true)),
        dim,
        key.slice(0, key.len()),
        None,
    )?)
}

/// Scanner for LSM tree data spanning base table, SSTables, and active MemTable.
///
/// This scanner provides a unified interface for querying data across multiple
/// LSM tree levels:
/// - Base table (compacted data, generation = 0)
/// - SSTables (persisted but not yet compacted, generation = 1, 2, ...)
/// - Active MemTable (in-memory buffer, highest generation)
///
/// The scanner automatically handles deduplication by primary key, keeping
/// the newest version based on generation number and row address.
///
/// # Example
///
/// ```ignore
/// let scanner = LsmScanner::new(base_table, shard_snapshots, vec!["pk".to_string()])
///     .project(&["id", "name"])?
///     .filter("id > 10")?
///     .limit(Some(100), None)?;
///
/// let results = scanner.try_into_batch().await?;
/// ```
///
/// The query-building methods mirror [`crate::dataset::scanner::Scanner`]:
/// [`Self::nearest`] (+ [`Self::nprobes`] / [`Self::minimum_nprobes`] /
/// [`Self::maximum_nprobes`] / [`Self::refine`] / [`Self::distance_metric`])
/// for vector search and [`Self::full_text_search`] for FTS are state setters,
/// and [`Self::create_plan`] dispatches to the right planner — so an LSM read
/// reads like a normal scan.
pub struct LsmScanner {
    // Data sources
    base: BaseSource,
    /// Schema used for projection, empty plans, and filter parsing.
    /// Derived from the base dataset when one is present, otherwise supplied
    /// explicitly by [`Self::without_base_table`].
    schema: SchemaRef,
    /// [`Self::schema`] with each field's id, which is what resolves a
    /// generation's stored columns to the table's.
    identity_schema: SchemaRef,
    shard_snapshots: Vec<ShardSnapshot>,
    /// In-memory memtables by shard (active + frozen-awaiting-flush), so
    /// the scanner path carries frozen-undrained generations too.
    in_memory_memtables: HashMap<Uuid, InMemoryMemTables>,
    watermarks: HashMap<Uuid, FreshTierWatermark>,
    /// The MemWAL's `dir_id`, handed to the collector.
    mem_wal_dir_id: String,

    // Query configuration
    projection: Option<Vec<String>>,
    filter: Option<Expr>,
    limit: Option<usize>,
    offset: Option<usize>,
    /// Sort keys for a plain scan, applied above the union so the top-k is
    /// taken over live rows. Only the scan path honors it; the vector and FTS
    /// planners rank by `_distance` / `_score` instead.
    ordering: Option<Vec<ColumnOrdering>>,
    /// Vector KNN and full-text search; mutually exclusive at plan time.
    search: SearchState<LsmVectorQuery, FullTextSearchQuery>,

    // Internal columns
    system_columns: SystemColumns,

    // Primary key columns (required for deduplication)
    pk_columns: Vec<String>,

    /// Session for opening SSTables (shares the base's caches).
    /// Defaults to the base table's session.
    session: Option<Arc<Session>>,
    bounded_count_caller: Option<watch::Receiver<()>>,
    /// Store params for opening SSTables, reusing the base dataset's
    /// store. Defaults to the base table's params.
    store_params: Option<StorageParams>,
    /// Cache of opened SSTable datasets. When set, repeated
    /// queries against the same generation skip the manifest read entirely.
    sstable_cache: Option<Arc<dyn DatasetCache>>,
    /// Optional warmer fired on first open of an SSTable.
    warmer: Option<Arc<dyn SsTableWarmer>>,
    /// Over-fetch multiple for block-listed sources in search plans
    /// (see [`super::LsmFtsSearchPlanner::with_overfetch_factor`]).
    overfetch_factor: Option<f64>,
    /// See [`Self::with_memtable_filter_indexes`].
    memtable_filter_indexes: bool,
}

impl LsmScanner {
    /// Create a new LSM scanner.
    ///
    /// # Arguments
    ///
    /// * `base_table` - The base Lance table (compacted data)
    /// * `shard_snapshots` - Snapshots of shard states from MemWAL index
    /// * `pk_columns` - Primary key column names for deduplication
    pub fn new(
        base_table: Arc<Dataset>,
        shard_snapshots: Vec<ShardSnapshot>,
        pk_columns: Vec<String>,
    ) -> Self {
        let lance_schema = base_table.schema();
        let arrow_schema = unload_blob_v2_schema(&arrow_schema::Schema::from(lance_schema));
        let identity_schema = Arc::new(unload_blob_v2_schema(
            &crate::dataset::mem_wal::arrow_schema_with_field_ids(lance_schema),
        ));
        // Default the session to the base table's so the common path reuses
        // the shared index / metadata caches without extra wiring. An
        // explicit `with_session` still overrides this.
        let session = Some(base_table.session());
        let store_params = base_table.store_params().map(derived_store_params);
        Self {
            identity_schema,
            base: BaseSource::Table(base_table),
            schema: Arc::new(arrow_schema),
            shard_snapshots,
            in_memory_memtables: HashMap::new(),
            watermarks: HashMap::new(),
            mem_wal_dir_id: String::new(),
            projection: None,
            filter: None,
            limit: None,
            offset: None,
            ordering: None,
            search: SearchState::new(),
            system_columns: SystemColumns::default(),
            pk_columns,
            session,
            bounded_count_caller: None,
            store_params,
            sstable_cache: None,
            warmer: None,
            overfetch_factor: None,
            memtable_filter_indexes: false,
        }
    }

    /// A scanner over `base_table` and every row the MemWAL shards of that
    /// table have flushed, as listed by
    /// [`DatasetMemWalExt::mem_wal_shard_snapshots`].
    ///
    /// The primary key is the table's unenforced primary key. Rows still in a
    /// writer's MemTable or WAL are not read; a writer's own
    /// read-your-writes view covers those.
    pub async fn latest(base_table: Arc<Dataset>) -> Result<Self> {
        let pk_columns: Vec<String> = base_table
            .schema()
            .unenforced_primary_key()
            .iter()
            .map(|field| field.name.clone())
            .collect();
        if pk_columns.is_empty() {
            return Err(Error::invalid_input(
                "LsmScanner::latest requires an unenforced primary key on the base table",
            ));
        }
        let dir_id = base_table
            .mem_wal_index_details()
            .await?
            .map(|details| details.dir_id)
            .unwrap_or_default();
        let snapshots = base_table.mem_wal_shard_snapshots().await?;
        Ok(Self::new(base_table, snapshots, pk_columns).with_mem_wal_dir_id(dir_id))
    }

    /// Create a scanner that reads only the fresh tier (active memtable and
    /// SSTables) without including a base Lance table.
    ///
    /// This is useful when the caller owns the base read path separately and
    /// only needs the WAL's contribution: active memtable ∪ SSTables.
    /// Deduplication semantics are unchanged — newer generations
    /// still win on PK conflicts.
    ///
    /// # Arguments
    ///
    /// * `schema` - Schema used for projection, filter parsing, and empty plans.
    ///   Should match the schema SSTables were written with.
    /// * `base_path` - Table-root URI used to resolve relative SSTable paths.
    /// * `shard_snapshots` - Snapshots of shard states from MemWAL index.
    /// * `pk_columns` - Primary key column names for deduplication.
    pub fn without_base_table(
        schema: SchemaRef,
        base_path: impl Into<String>,
        shard_snapshots: Vec<ShardSnapshot>,
        pk_columns: Vec<String>,
    ) -> Self {
        let schema = Arc::new(unload_blob_v2_schema(&schema));
        Self {
            // Name matching until the caller supplies ids, as it was before
            // ids existed. See [`Self::with_identity_schema`].
            identity_schema: schema.clone(),
            base: BaseSource::PathOnly(base_path.into()),
            schema,
            shard_snapshots,
            in_memory_memtables: HashMap::new(),
            watermarks: HashMap::new(),
            mem_wal_dir_id: String::new(),
            projection: None,
            filter: None,
            limit: None,
            offset: None,
            ordering: None,
            search: SearchState::new(),
            system_columns: SystemColumns::default(),
            pk_columns,
            session: None,
            bounded_count_caller: None,
            store_params: None,
            sstable_cache: None,
            warmer: None,
            overfetch_factor: None,
            memtable_filter_indexes: false,
        }
    }

    /// Set a shard's active memtable. Back-compat / test entry point; the
    /// read path uses [`Self::with_in_memory_memtables`]. Replaces the
    /// active memtable, preserving any frozen memtables already registered.
    pub fn with_active_memtable(mut self, shard_id: Uuid, memtable: InMemoryMemTableRef) -> Self {
        match self.in_memory_memtables.entry(shard_id) {
            Entry::Occupied(mut e) => e.get_mut().active = memtable,
            Entry::Vacant(e) => {
                e.insert(InMemoryMemTables {
                    active: memtable,
                    frozen: Vec::new(),
                });
            }
        }
        self
    }

    /// Supply [`Self::schema`] with each field's id, so a flushed generation's
    /// columns resolve to the table's by id rather than by name. A rename keeps
    /// the id and moves the name, so without this a renamed column reads as
    /// absent. Built with
    /// [`arrow_schema_with_field_ids`](crate::dataset::mem_wal::arrow_schema_with_field_ids).
    ///
    /// Set for you by [`Self::new`], which has the dataset to read them from.
    pub fn with_identity_schema(mut self, identity_schema: SchemaRef) -> Self {
        self.identity_schema = Arc::new(unload_blob_v2_schema(&identity_schema));
        self
    }

    /// Register a shard's in-memory memtables (active + frozen-awaiting-
    /// flush) captured atomically by `ShardWriter::in_memory_memtable_refs`.
    /// The read path's entry point — closes the concurrent-read-vs-flush
    /// hole by carrying frozen-undrained generations into the scan.
    pub fn with_in_memory_memtables(
        mut self,
        shard_id: Uuid,
        memtables: InMemoryMemTables,
    ) -> Self {
        self.in_memory_memtables.insert(shard_id, memtables);
        self
    }

    /// Pin one shard to a previously captured published prefix for scan,
    /// point lookup and ranked search. For example,
    /// `scanner.with_fresh_tier_watermark(shard_id, watermark)` leaves other
    /// shards live.
    pub fn with_fresh_tier_watermark(
        mut self,
        shard_id: Uuid,
        watermark: FreshTierWatermark,
    ) -> Self {
        self.watermarks.insert(shard_id, watermark);
        self
    }

    /// Set the MemWAL `dir_id` the snapshots' SSTables live under. See
    /// [`LsmDataSourceCollector::with_mem_wal_dir_id`].
    pub fn with_mem_wal_dir_id(mut self, dir_id: impl Into<String>) -> Self {
        self.mem_wal_dir_id = dir_id.into();
        self
    }

    /// Set the session used to open SSTables. Defaults to the base
    /// table's; set explicitly on a fresh-tier-only scanner (no base table).
    pub fn with_session(mut self, session: Arc<Session>) -> Self {
        self.session = Some(session);
        self
    }

    /// Enable budgeted count and membership on a pinned fresh-tier view.
    ///
    /// Set the session read budget and the watermark for each shard first.
    /// The caller closes the channel when the operation can no longer return
    /// a result. Existing scan plans and explicit membership cuts are unchanged.
    /// Count predicates must have bounded intermediates. Expanding functions
    /// and unsupported expression forms return a resource error before planning.
    #[doc(hidden)]
    pub fn with_bounded_wal_count(mut self, caller: watch::Receiver<()>) -> Result<Self> {
        self.bounded_count_caller = Some(caller);
        self.strict_count_session()?;
        Ok(self)
    }

    /// Set the store params used to open SSTables. Defaults to the
    /// base table's; set explicitly on a fresh-tier-only scanner (no base table).
    ///
    /// Generation URIs inherit storage options, wrappers, and credentials.
    pub fn with_store_params(mut self, store_params: StorageParams) -> Self {
        self.store_params = Some(derived_store_params(&store_params));
        self
    }

    /// Inject a cache of opened SSTable datasets.
    ///
    /// With a cache, repeated queries against the same generation become a
    /// pure `Arc::clone` with no manifest read or object-store I/O. The cache
    /// is owned and sized by the caller (any [`DatasetCache`] impl, e.g.
    /// [`SsTableCache`](super::SsTableCache)); not set by
    /// default, so behavior is unchanged unless opted in.
    pub fn with_sstable_cache(mut self, cache: Arc<dyn DatasetCache>) -> Self {
        self.sstable_cache = Some(cache);
        self
    }

    /// Inject the warmer fired on first open of an SSTable. Not set by
    /// default, so behavior is unchanged unless opted in.
    pub fn with_warmer(mut self, warmer: Arc<dyn SsTableWarmer>) -> Self {
        self.warmer = Some(warmer);
        self
    }

    /// Answer a filtered scan of in-memory memtables from their filter indexes,
    /// keeping a match only when it is its key's newest visible version. A
    /// filter matching too many rows to check one by one reads every in-memory
    /// row instead. Off by default: every in-memory row is read.
    pub fn with_memtable_filter_indexes(mut self, enabled: bool) -> Self {
        self.memtable_filter_indexes = enabled;
        self
    }

    /// Bound candidate fetches from sources shadowed by newer generations.
    /// A finite multiple may underfill the requested limit after stale hits are
    /// removed. By default searches refill live hits when stale candidates
    /// exhaust a source's budget. Values below 1.0 are rejected when planning.
    pub fn with_overfetch_factor(mut self, factor: f64) -> Self {
        self.overfetch_factor = Some(factor);
        self
    }

    /// Project specific columns.
    ///
    /// If not called, all columns from the base schema are included.
    /// Primary key columns are always included for deduplication.
    pub fn project<T: AsRef<str>>(mut self, columns: &[T]) -> Result<Self> {
        self.projection = Some(columns.iter().map(|s| s.as_ref().to_string()).collect());
        Ok(self)
    }

    /// Set filter expression using SQL-like syntax.
    ///
    /// Column names resolve as described in [`super::parse_filter_expr`].
    ///
    /// The filter is pushed down to each data source when possible.
    pub fn filter(mut self, filter_expr: &str) -> Result<Self> {
        let expr = super::parse_filter_expr(self.schema.as_ref(), filter_expr)?;
        self.filter = Some(expr);
        Ok(self)
    }

    /// Set filter expression directly.
    pub fn filter_expr(mut self, expr: Expr) -> Self {
        self.filter = Some(expr);
        self
    }

    /// Limit the number of results, with an optional offset. Matches
    /// [`crate::dataset::scanner::Scanner::limit`]: both bounds are `Option<i64>`
    /// and must be non-negative.
    pub fn limit(mut self, limit: Option<i64>, offset: Option<i64>) -> Result<Self> {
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

    /// Sort the scan by `ordering`, mirroring
    /// [`crate::dataset::scanner::Scanner::order_by`]. Every key must be a
    /// top-level column in the scan's projection. An empty list clears it.
    ///
    /// Ordering applies to the plain scan only; it is rejected alongside a
    /// vector or full-text query, which rank by `_distance` / `_score`.
    pub fn order_by(mut self, ordering: Option<Vec<ColumnOrdering>>) -> Result<Self> {
        let ordering = ordering.filter(|o| !o.is_empty());
        if let Some(ordering) = &ordering {
            for column in ordering {
                self.schema
                    .field_with_name(&column.column_name)
                    .map_err(|_| {
                        Error::invalid_input(format!(
                            "order_by column '{}' not found",
                            column.column_name
                        ))
                    })?;
            }
        }
        self.ordering = ordering;
        Ok(self)
    }

    /// Find the `k` nearest neighbors of `key` in `column`. Routes `create_plan`
    /// through the LSM vector planner (base ∪ SSTables ∪ in-memory). Mirrors
    /// [`crate::dataset::scanner::Scanner::nearest`]; the LSM path supports a
    /// single Float32 query vector, or a Float16 query for a Float16 column.
    /// When combined with an offset, the LSM path
    /// fetches `k + offset` per source before applying the final page. Tune with
    /// [`Self::nprobes`], [`Self::minimum_nprobes`], [`Self::maximum_nprobes`],
    /// [`Self::refine`], and [`Self::distance_metric`].
    pub fn nearest(mut self, column: &str, key: &dyn Array, k: usize) -> Result<Self> {
        self.set_nearest(column, key, k, None)?;
        Ok(self)
    }

    /// Configure a vector search as in [`Self::nearest`] while retaining the
    /// scanner if the query arguments are invalid. An absent metric uses L2.
    ///
    /// ```
    /// use arrow_array::Float32Array;
    /// use lance::dataset::mem_wal::LsmScanner;
    ///
    /// fn configure_search(scanner: &mut LsmScanner) -> lance::Result<()> {
    ///     let query = Float32Array::from(vec![0.0, 1.0]);
    ///     scanner.set_nearest("vector", &query, 10, None)
    /// }
    /// ```
    pub fn set_nearest(
        &mut self,
        column: &str,
        key: &dyn Array,
        k: usize,
        metric_type: Option<DistanceType>,
    ) -> Result<()> {
        validate_nearest_query(key, k)?;
        self.search.set_vector(LsmVectorQuery {
            column: column.to_string(),
            key: key.slice(0, key.len()),
            k,
            probe_bounds: ProbeBounds::default(),
            refine_factor: None,
            metric_type,
        });
        Ok(())
    }

    /// Search exactly `nprobes` IVF partitions on indexed arms by setting both
    /// probe bounds. No-op unless [`Self::nearest`] was called.
    pub fn nprobes(mut self, nprobes: usize) -> Self {
        if let Some(q) = self.search.vector_mut() {
            q.probe_bounds.minimum_nprobes = Some(nprobes);
            q.probe_bounds.maximum_nprobes = Some(nprobes);
        }
        self
    }

    /// Set the minimum number of IVF partitions to search on indexed arms.
    ///
    /// When unset, the underlying Lance scanner supplies its default. No-op
    /// unless [`Self::nearest`] was called.
    pub fn minimum_nprobes(mut self, minimum_nprobes: usize) -> Self {
        if let Some(q) = self.search.vector_mut() {
            q.probe_bounds.minimum_nprobes = Some(minimum_nprobes);
        }
        self
    }

    /// Set the maximum number of IVF partitions to search on indexed arms.
    ///
    /// When unset, all partitions may be searched if needed. No-op unless
    /// [`Self::nearest`] was called.
    pub fn maximum_nprobes(mut self, maximum_nprobes: usize) -> Self {
        if let Some(q) = self.search.vector_mut() {
            q.probe_bounds.maximum_nprobes = Some(maximum_nprobes);
        }
        self
    }

    /// Re-rank base and SSTable candidates by exact distance over `refine_factor`
    /// times as many. `0` clears it; no-op unless `nearest` was set.
    pub fn refine(mut self, refine_factor: u32) -> Self {
        if let Some(q) = self.search.vector_mut() {
            q.refine_factor = (refine_factor > 0).then_some(refine_factor);
        }
        self
    }

    /// Distance metric for the vector search. Defaults to L2. No-op unless
    /// [`Self::nearest`] was called.
    pub fn distance_metric(mut self, metric: DistanceType) -> Self {
        if let Some(q) = self.search.vector_mut() {
            q.metric_type = Some(metric);
        }
        self
    }

    /// Include `_rowaddr` column in output.
    ///
    /// Base rows carry their physical address in the scanned version.
    /// Rows from SSTables and in-memory generations have no base address.
    pub fn with_row_address(mut self) -> Self {
        self.system_columns.row_address = true;
        self
    }

    /// Include `_memtable_gen` column in output.
    ///
    /// The generation column shows which data source each row came from:
    /// - 0: Base table
    /// - 1, 2, ...: MemTable generations (higher = newer)
    pub fn with_memtable_gen(mut self) -> Self {
        self.system_columns.memtable_gen = true;
        self
    }

    /// Get the output schema.
    pub fn schema(&self) -> SchemaRef {
        // For now, return the configured schema. Full implementation would
        // compute the projected schema with optional _gen/_rowaddr columns.
        self.schema.clone()
    }

    /// Whether the projection requests any system column (e.g. `_rowaddr`,
    /// `_memtable_gen`), which only the union scan path can produce.
    fn projection_has_system_columns(&self) -> bool {
        self.projection
            .as_ref()
            .map(|p| p.iter().any(|c| is_system_column(c)))
            .unwrap_or(false)
    }

    /// Create the execution plan.
    pub async fn create_plan(&self) -> Result<Arc<dyn ExecutionPlan>> {
        // Dispatch by builder state, mirroring `Scanner::create_plan` and
        // `MemTableScanner::create_plan`: vector search, then full-text search,
        // then the (point-lookup or union) plain scan. The LSM path has no
        // hybrid mode, so `SearchState` rejects a combined search rather than
        // silently dropping the full-text query under the vector dispatch.
        if self.ordering.is_some() && self.search.has_search() {
            return Err(Error::invalid_input(
                "LSM scanner does not support order_by with vector or full-text search".to_string(),
            ));
        }
        match self
            .search
            .resolve("LSM scanner does not support combined vector and full-text search")?
        {
            SearchQuery::Vector(query) => self.plan_vector(query).await,
            SearchQuery::FullText(query) => self.plan_fts(query).await,
            SearchQuery::Scan => {
                self.plan_scan(self.projection.as_deref(), self.ordering.as_deref(), false)
                    .await
            }
        }
    }

    /// Apply the builder's `limit`/`offset` on top of a search plan. The plain
    /// scan applies them inside the planner; the vector/FTS arms wrap here.
    fn apply_limit_offset(&self, plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let skip = self.offset.unwrap_or(0);
        if skip == 0 && self.limit.is_none() {
            return plan;
        }
        Arc::new(GlobalLimitExec::new(plan, skip, self.limit))
    }

    /// Vector (KNN) search across base ∪ SSTables ∪ in-memory, via the LSM vector
    /// planner. Honors the builder filter as a prefilter.
    async fn plan_vector(&self, nearest: &LsmVectorQuery) -> Result<Arc<dyn ExecutionPlan>> {
        let base_schema = self.schema();
        let (element, dim) = vector_shape(base_schema.as_ref(), &nearest.column)?;
        let query_fsl = key_to_fsl(nearest.key.as_ref(), dim, element)?;
        let distance_type = nearest.metric_type.unwrap_or(DistanceType::L2);

        let collector = self.build_collector();
        let mut planner = super::LsmVectorSearchPlanner::new(
            collector,
            self.pk_columns.clone(),
            base_schema,
            nearest.column.clone(),
            distance_type,
        )
        .with_identity_schema(Arc::clone(&self.identity_schema))
        .with_filter(self.filter.clone())
        .with_system_columns(self.system_columns)
        .with_refine_factor(nearest.refine_factor);
        if let BaseSource::Table(dataset) = &self.base {
            planner = planner.with_dataset(dataset.clone());
        }
        if let Some(session) = &self.session {
            planner = planner.with_session(session.clone());
        }
        if let Some(store_params) = &self.store_params {
            planner = planner.with_store_params(store_params.clone());
        }
        if let Some(cache) = &self.sstable_cache {
            planner = planner.with_sstable_cache(cache.clone());
        }
        if let Some(warmer) = &self.warmer {
            planner = planner.with_warmer(warmer.clone());
        }
        // Over-fetch by `offset` so the per-source top-k still yields `k` live
        // rows after `apply_limit_offset` skips the first `offset` (mirrors the
        // FTS arm, which folds `offset` into its `k`).
        let per_source_k = nearest.k.saturating_add(self.offset.unwrap_or(0));
        let plan = planner
            .plan_search_with_probe_bounds(
                &query_fsl,
                per_source_k,
                nearest.probe_bounds,
                self.projection.as_deref(),
                false,
                self.overfetch_factor,
            )
            .await?;
        Ok(self.apply_limit_offset(plan))
    }

    /// Full-text search across base ∪ SSTables ∪ in-memory, via the LSM FTS
    /// planner. Query/scanner limits bound per-source fetches when present;
    /// otherwise the search remains unbounded and any offset is applied above.
    async fn plan_fts(&self, query: &FullTextSearchQuery) -> Result<Arc<dyn ExecutionPlan>> {
        let base_schema = self.schema();
        let query_limit = query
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
        // Match the dataset Scanner: a query-level FTS limit is the hard
        // search cap, and scanner offset pages within that capped result set.
        let source_limit = match query_limit {
            Some(limit) => Some(limit),
            None => self
                .limit
                .map(|limit| limit.saturating_add(self.offset.unwrap_or(0))),
        };

        let collector = self.build_collector();
        let mut planner =
            super::LsmFtsSearchPlanner::new(collector, self.pk_columns.clone(), base_schema)
                .with_identity_schema(Arc::clone(&self.identity_schema))
                .with_filter(self.filter.clone())
                .with_system_columns(self.system_columns);
        if let Some(session) = &self.session {
            planner = planner.with_session(session.clone());
        }
        if let Some(store_params) = &self.store_params {
            planner = planner.with_store_params(store_params.clone());
        }
        if let Some(cache) = &self.sstable_cache {
            planner = planner.with_sstable_cache(cache.clone());
        }
        if let Some(warmer) = &self.warmer {
            planner = planner.with_warmer(warmer.clone());
        }
        if let Some(factor) = self.overfetch_factor {
            planner = planner.with_overfetch_factor(factor);
        }
        let plan = planner
            .plan_search(query.clone(), source_limit, self.projection.as_deref())
            .await?;
        Ok(self.apply_limit_offset(plan))
    }

    /// Plain (filter / projection / limit) scan over base ∪ SSTables ∪ in-memory.
    ///
    /// `projection` is what the plan returns: the caller's projection, or an
    /// empty one for `count_rows`. Validation and routing follow the caller's
    /// projection either way. `ordering` is the builder's sort keys, or `None`
    /// for `count_rows`, which needs no ranking and projects no sort column.
    async fn plan_scan(
        &self,
        projection: Option<&[String]>,
        ordering: Option<&[ColumnOrdering]>,
        is_prefix_count: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let collector = self.build_collector();
        let base_schema = self.schema();
        validate_projection_names(self.projection.as_deref(), &base_schema, &[])?;

        // Fast point-lookup routing: a `pk = lit` / `pk IN (..)` filter on the
        // single pk column — with no offset and no scan-only system columns —
        // bypasses the union/dedup scan for the direct BTree point-lookup path
        // (`LsmPointLookupPlanner`), composed as a normal `ExecutionPlan` so a
        // `limit` still applies on top. Any other shape falls through to the
        // general scan, so this never changes results for unmatched queries.
        if !is_prefix_count
            && self.pk_columns.len() == 1
            && self.offset.is_none()
            && !self.system_columns.memtable_gen
            && !self.system_columns.row_address
            && !self.projection_has_system_columns()
            && let Some(filter) = &self.filter
            && let Ok(pk_field) = base_schema.field_with_name(&self.pk_columns[0])
            && let Some(keys) =
                extract_pk_point_keys(filter, &self.pk_columns[0], pk_field.data_type())
        {
            let mut planner = LsmPointLookupPlanner::new(
                collector,
                self.pk_columns.clone(),
                base_schema.clone(),
            )?
            .with_identity_schema(Arc::clone(&self.identity_schema));
            if let Some(session) = &self.session {
                planner = planner.with_session(session.clone());
            }
            if let Some(store_params) = &self.store_params {
                planner = planner.with_store_params(store_params.clone());
            }
            if let Some(cache) = &self.sstable_cache {
                planner = planner.with_sstable_cache(cache.clone());
            }
            if let Some(warmer) = &self.warmer {
                planner = planner.with_warmer(warmer.clone());
            }
            let mut plan = planner.plan_point_lookup(&keys, projection).await?;
            // `pk IN (..)` can return many rows, so an ordering still has to be
            // applied — and above the lookup, before the limit trims it.
            if let Some(ordering) = ordering {
                plan = sort_top_k(plan, ordering, &base_schema, self.limit, 0)?;
            }
            return Ok(match self.limit {
                Some(n) => Arc::new(GlobalLimitExec::new(plan, 0, Some(n))),
                None => plan,
            });
        }

        let mut planner = LsmScanPlanner::new(
            collector,
            self.pk_columns.clone(),
            base_schema,
            Arc::clone(&self.identity_schema),
        );
        planner = planner.with_memtable_filter_indexes(self.memtable_filter_indexes);
        planner = planner.with_prefix_count(is_prefix_count);
        if let (BaseSource::Table(dataset), Some(filter)) = (&self.base, &self.filter) {
            planner = planner.with_nested_btree(NestedBTree::for_scan(dataset, filter).await?);
        }
        if let Some(session) = &self.session {
            planner = planner.with_session(session.clone());
        }
        if let Some(store_params) = &self.store_params {
            planner = planner.with_store_params(store_params.clone());
        }
        if let Some(cache) = &self.sstable_cache {
            planner = planner.with_sstable_cache(cache.clone());
        }
        if let Some(warmer) = &self.warmer
            && !is_prefix_count
        {
            planner = planner.with_warmer(warmer.clone());
        }

        planner
            .plan_scan(
                projection,
                self.filter.as_ref(),
                self.limit,
                self.offset,
                ordering,
                self.system_columns.memtable_gen,
                self.system_columns.row_address,
            )
            .await
    }

    /// Find rows matching a full-text query. Routes `create_plan` through the
    /// LSM FTS planner (base ∪ SSTables ∪ in-memory), local-scored by BM25 and
    /// merged by `_score` DESC. Mirrors
    /// [`crate::dataset::scanner::Scanner::full_text_search`]: the searched
    /// column(s) come from the query (set via `FullTextSearchQuery::with_column`);
    /// the query limit caps the merged hits, and scanner limit/offset page
    /// through them. In-memory sources do not support combined-fields queries.
    pub fn full_text_search(mut self, query: FullTextSearchQuery) -> Result<Self> {
        self.search.set_full_text(query);
        Ok(self)
    }

    /// Execute the scan and return a stream of record batches.
    ///
    /// Lance JSON columns are returned as Arrow JSON, as
    /// [`crate::dataset::scanner::Scanner::try_into_stream`] does.
    pub async fn try_into_stream(&self) -> Result<SendableRecordBatchStream> {
        let stream = self.execute_plan().await?;
        Ok(to_logical_stream(stream))
    }

    /// Execute the scan without converting Lance JSON columns to Arrow JSON.
    async fn execute_plan(&self) -> Result<SendableRecordBatchStream> {
        let plan = self.create_plan().await?;
        Self::execute_created_plan(plan)
    }

    /// Run an already-built plan as a record batch stream.
    fn execute_created_plan(plan: Arc<dyn ExecutionPlan>) -> Result<SendableRecordBatchStream> {
        let ctx = SessionContext::new();
        let task_ctx = ctx.task_ctx();
        plan.execute(0, task_ctx)
            .map_err(|e| Error::io(format!("Failed to execute plan: {}", e)))
    }

    /// Execute the scan and collect all results into a single RecordBatch.
    pub async fn try_into_batch(&self) -> Result<RecordBatch> {
        let stream = self.try_into_stream().await?;
        let output_schema = stream.schema();
        let batches: Vec<RecordBatch> = stream
            .try_collect()
            .await
            .map_err(|e| Error::io(format!("Failed to collect batches: {}", e)))?;

        if batches.is_empty() {
            return Ok(RecordBatch::new_empty(output_schema));
        }

        let schema = batches[0].schema();
        arrow_select::concat::concat_batches(&schema, &batches)
            .map_err(|e| Error::io(format!("Failed to concatenate batches: {}", e)))
    }

    /// Count the number of rows that match the query.
    pub async fn count_rows(&self) -> Result<u64> {
        if let Some((session, caller)) = self.strict_count_session()? {
            let collector = self.build_collector();
            let schema = self.schema();
            validate_projection_names(self.projection.as_deref(), &schema, &[])?;
            let read = super::count::CountRead::new(
                session,
                caller.clone(),
                self.store_params.as_ref(),
                collector.collect_uncompacted().await?,
                &self.pk_columns,
            )
            .expect("strict count has an explicit read budget");
            let planner = LsmScanPlanner::new(
                collector,
                self.pk_columns.clone(),
                schema,
                self.identity_schema.clone(),
            )
            .with_count_caller(caller.clone());
            return read
                .count_rows(&planner, &self.identity_schema, self.filter.as_ref())
                .await;
        }
        // Counting needs no JSON conversion, so skip decoding the values. A
        // plain scan needs none of the projected columns either, so it reads
        // only the key and filter columns instead of a possibly wide
        // projection. Searches keep their own plan.
        let plan = if self.search.has_search() {
            self.create_plan().await?
        } else {
            let is_prefix_count =
                matches!(&self.base, BaseSource::PathOnly(_)) && !self.watermarks.is_empty();
            self.plan_scan(Some(&[]), None, is_prefix_count).await?
        };
        Self::execute_created_plan(plan)?
            .try_fold(0u64, |count, batch| async move {
                Ok(count + batch.num_rows() as u64)
            })
            .await
            .map_err(|e| Error::io(format!("Failed to count rows: {}", e)))
    }

    /// Test which `pks` have been (re)written in the WAL fresh tier — the active
    /// and frozen memtables and SSTables this scanner spans — i.e.
    /// are shadowed above the base table. `pks` is a batch whose columns include
    /// the primary-key columns; the returned `Vec<bool>` is aligned with its
    /// rows. Hashing matches the scanner's internal dedup, so the caller never
    /// hashes PKs itself. Flushed membership comes from the injected
    /// [`DatasetCache`] when one is set.
    pub async fn contains_pks(&self, pks: &RecordBatch) -> Result<Vec<bool>> {
        self.contains_pks_at(pks, None).await
    }

    /// As-of variant of [`Self::contains_pks`]. Membership is evaluated against
    /// a per-shard watermark on the fresh tier, supplied via `watermarks` (see
    /// [`FreshTierWatermark`]), matching the tier a prior scan observed and
    /// avoiding the two-snapshot skew that would drop a base row with no
    /// delivered replacement. `None` evaluates against the live tier.
    pub async fn contains_pks_at(
        &self,
        pks: &RecordBatch,
        watermarks: Option<&HashMap<Uuid, FreshTierWatermark>>,
    ) -> Result<Vec<bool>> {
        let sources = self.build_collector().collect_uncompacted().await?;
        if watermarks.is_none()
            && let Some((session, caller)) = self.strict_count_session()?
        {
            let read = super::count::CountRead::new(
                session,
                caller.clone(),
                self.store_params.as_ref(),
                sources,
                &self.pk_columns,
            )
            .expect("strict count has an explicit read budget");
            return read.contains_pks(pks).await;
        }
        let memberships = super::block_list::fresh_tier_block_list(
            &sources,
            self.session.as_ref(),
            self.store_params.as_ref(),
            self.sstable_cache.as_ref(),
            watermarks,
        )
        .await?;
        let pk_indices = super::exec::resolve_pk_indices(pks, &self.pk_columns)
            .map_err(|e| Error::invalid_input(e.to_string()))?;
        // One key per row, in the index key space (typed value, or encoded
        // `Binary` tuple for a composite PK).
        let keys = super::block_list::on_disk_pk_keys(pks, &pk_indices)?;

        super::exec::probe_blocked_keys(&keys, &memberships).await
    }

    fn strict_count_session(&self) -> Result<Option<(&Session, &watch::Receiver<()>)>> {
        let Some(caller) = &self.bounded_count_caller else {
            return Ok(None);
        };
        let Some(session) = self
            .session
            .as_deref()
            .filter(|session| session.read_budget().is_some())
        else {
            return Err(Error::invalid_input(
                "bounded WAL count requires a session read budget",
            ));
        };
        if !matches!(&self.base, BaseSource::PathOnly(_))
            || self.watermarks.is_empty()
            || self
                .shard_snapshots
                .iter()
                .any(|shard| !self.watermarks.contains_key(&shard.shard_id))
            || self
                .in_memory_memtables
                .keys()
                .any(|shard| !self.watermarks.contains_key(shard))
            || self.pk_columns.is_empty()
            || self.search.has_search()
            || self.limit.is_some()
            || self.offset.is_some()
        {
            return Err(Error::invalid_input(
                "bounded WAL count requires a pinned keyed fresh-tier scan without search, limit or offset",
            ));
        }
        Ok(Some((session, caller)))
    }

    /// Build the data source collector.
    fn build_collector(&self) -> LsmDataSourceCollector {
        let mut collector = match &self.base {
            BaseSource::Table(dataset) => {
                LsmDataSourceCollector::new(dataset.clone(), self.shard_snapshots.clone())
            }
            BaseSource::PathOnly(path) => LsmDataSourceCollector::without_base_table(
                path.clone(),
                self.shard_snapshots.clone(),
            ),
        }
        .with_mem_wal_dir_id(self.mem_wal_dir_id.clone());

        for (shard_id, mems) in &self.in_memory_memtables {
            collector = collector.with_in_memory_memtables(*shard_id, mems.clone());
        }
        for (shard_id, watermark) in &self.watermarks {
            collector = collector.with_fresh_tier_watermark(*shard_id, *watermark);
        }

        collector
    }
}

impl std::fmt::Debug for LsmScanner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (label, value) = match &self.base {
            BaseSource::Table(dataset) => ("base_table", dataset.uri().to_string()),
            BaseSource::PathOnly(path) => ("base_path", path.clone()),
        };
        f.debug_struct("LsmScanner")
            .field(label, &value)
            .field("num_shards", &self.shard_snapshots.len())
            .field(
                "num_in_memory_memtables",
                &self
                    .in_memory_memtables
                    .values()
                    .map(|m| 1 + m.frozen.len())
                    .sum::<usize>(),
            )
            .field("projection", &self.projection)
            .field("limit", &self.limit)
            .field("offset", &self.offset)
            .field("pk_columns", &self.pk_columns)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_array::{
        Int32Array, Int64Array, ListArray, RecordBatchIterator, StringArray, StructArray,
        UInt32Array,
    };
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};
    use arrow_schema::{Field, Fields, Schema};
    use datafusion::common::Column;
    use lance_datafusion::planner::Planner;
    use lance_index::scalar::inverted::{DOC_INDEX_COL, DocumentGranularity, InvertedIndexParams};

    use crate::dataset::mem_wal::index::IndexStore;
    use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
    use crate::dataset::mem_wal::scanner::{parse_filter_expr, write_pk_sidecar};
    use crate::dataset::mem_wal::util::sstable_uri;

    #[test]
    fn test_lsm_scanner_builder() {
        // Test that the builder pattern compiles and works
        // Full integration tests would require a real dataset

        let pk_columns = ["id".to_string()];
        let shard_snapshots: Vec<ShardSnapshot> = vec![];

        // We can't easily create an Arc<Dataset> without I/O,
        // so just test the type construction
        assert_eq!(pk_columns.len(), 1);
        assert!(shard_snapshots.is_empty());
    }

    #[test]
    fn point_lookup_extraction_requires_normalizable_literals() {
        use datafusion::prelude::{col, lit};

        let filters = [
            col("id").in_list(vec![lit(1i32), lit("not an integer")], false),
            col("id").in_list(vec![lit(1i32), col("other")], false),
        ];
        for filter in filters {
            assert!(
                extract_pk_point_keys(&filter, "id", &DataType::Int32).is_none(),
                "unsupported point-lookup filter must use the scan path: {filter}"
            );
        }
    }

    #[test]
    fn test_shard_snapshot_construction() {
        use super::super::data_source::ShardSnapshot;

        let shard_id = Uuid::new_v4();
        let snapshot = ShardSnapshot::new(shard_id)
            .with_spec_id(1)
            .with_current_generation(5)
            .with_sstable(1, "path/gen_1".to_string())
            .with_sstable(2, "path/gen_2".to_string());

        assert_eq!(snapshot.shard_id, shard_id);
        assert_eq!(snapshot.spec_id, 1);
        assert_eq!(snapshot.current_generation, 5);
        assert_eq!(snapshot.sstables.len(), 2);
    }

    #[test]
    fn test_in_memory_memtable_ref() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;

        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let index_store = Arc::new(IndexStore::new());
        let schema = Arc::new(arrow_schema::Schema::empty());

        let memtable_ref = InMemoryMemTableRef {
            batch_store,
            index_store,
            schema,
            generation: 10,
        };

        assert_eq!(memtable_ref.generation, 10);
    }

    /// Single-column `id: Int32` schema used by the PK-membership tests.
    fn pk_schema() -> SchemaRef {
        use arrow_schema::{DataType, Field, Schema};
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]))
    }

    /// A `RecordBatch` of `id` values against [`pk_schema`].
    fn id_pk_batch(ids: &[i32]) -> RecordBatch {
        use arrow_array::Int32Array;
        RecordBatch::try_new(pk_schema(), vec![Arc::new(Int32Array::from(ids.to_vec()))]).unwrap()
    }

    /// An active/frozen memtable holding `ids` at `generation`, with a single
    /// batch and a maintained primary-key index on `id`.
    fn mk_pk_memtable(ids: &[i32], generation: u64) -> InMemoryMemTableRef {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        let store = BatchStore::with_capacity(8);
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        let b = id_pk_batch(ids);
        let (bp, off, _) = store.append(b.clone()).unwrap();
        index.insert_with_batch_position(&b, off, Some(bp)).unwrap();
        InMemoryMemTableRef {
            batch_store: Arc::new(store),
            index_store: Arc::new(index),
            schema: pk_schema(),
            generation,
        }
    }

    #[rstest::rstest]
    #[case::drop_matching_count(None)]
    #[case::close_nonmatching_count(Some("id < 0"))]
    #[tokio::test]
    async fn cancelling_count_stops_before_probing_the_next_batch(#[case] filter: Option<&str>) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Poll;

        use crate::dataset::mem_wal::index::MemIndexSpec;
        use crate::dataset::mem_wal::index::test_plugin::wrapped_with_key_probes;

        let schema = pk_schema();
        let probes = Arc::new(AtomicUsize::new(0));
        let spec = wrapped_with_key_probes(MemIndexSpec::btree("id", 0, "id"), probes.clone());
        let mut index = IndexStore::from_specs(
            &[spec],
            &lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap(),
            8,
            1,
        )
        .unwrap();
        index.enable_pk_index(&[("id".into(), 0)]);
        let store = BatchStore::with_capacity(8);
        for id in 0..3 {
            let batch = id_pk_batch(&[id]);
            let (position, offset, _) = store.append(batch.clone()).unwrap();
            index
                .insert_with_batch_position(&batch, offset, Some(position))
                .unwrap();
        }
        let store = Arc::new(store);
        let index = Arc::new(index);
        let batch_ref = Arc::downgrade(&store);
        let index_ref = Arc::downgrade(&index);
        let shard = Uuid::new_v4();
        let scanner =
            LsmScanner::without_base_table(schema.clone(), "memory://t", vec![], vec!["id".into()])
                .with_in_memory_memtables(
                    shard,
                    InMemoryMemTables {
                        active: InMemoryMemTableRef {
                            batch_store: store,
                            index_store: index,
                            schema,
                            generation: 1,
                        },
                        frozen: vec![],
                    },
                )
                .with_fresh_tier_watermark(
                    shard,
                    FreshTierWatermark {
                        active_generation: 1,
                        active_batch_count: 3,
                    },
                );

        let (caller, cancellation) = watch::channel(());
        let scanner = if let Some(filter) = filter {
            scanner
                .with_session(Arc::new(Session::default().with_read_memory_limit(1 << 20)))
                .with_bounded_wal_count(cancellation)
                .unwrap()
                .filter(filter)
                .unwrap()
        } else {
            scanner
        };

        probes.store(0, Ordering::Relaxed);
        {
            let mut count = Box::pin(scanner.count_rows());
            assert!(matches!(futures::poll!(count.as_mut()), Poll::Pending));
            assert_eq!(probes.load(Ordering::Relaxed), 1);
            drop(caller);
            if filter.is_some() {
                let error = count.await.unwrap_err();
                assert!(error.to_string().contains("WAL count stream closed"));
            }
        }
        drop(scanner);
        tokio::task::yield_now().await;
        assert_eq!(probes.load(Ordering::Relaxed), 1);
        assert!(batch_ref.upgrade().is_none());
        assert!(index_ref.upgrade().is_none());
    }

    #[tokio::test]
    async fn overfetch_factor_only_applies_to_searches() {
        // Plain scans refill exactly via LocalLimitExec, so overfetch_factor is
        // search-only and must not affect scan planning.
        let scan = LsmScanner::without_base_table(
            pk_schema(),
            "memory://scan",
            vec![],
            vec!["id".to_string()],
        )
        .with_overfetch_factor(0.5)
        .try_into_batch()
        .await
        .unwrap();
        assert_eq!(scan.num_rows(), 0);

        let vector_schema = pk_schema_with(arrow_schema::Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                4,
            ),
            false,
        ));
        let vector_search = LsmScanner::without_base_table(
            vector_schema,
            "memory://vector",
            vec![],
            vec!["id".to_string()],
        )
        .nearest(
            "vector",
            &arrow_array::Float32Array::from(vec![0.0f32, 0.0, 0.0, 0.0]),
            1,
        )
        .unwrap()
        .with_overfetch_factor(0.5);
        let Err(err) = vector_search.try_into_stream().await else {
            panic!("invalid overfetch factor should fail vector search planning");
        };
        assert!(
            err.to_string().contains("overfetch_factor"),
            "unexpected error for invalid overfetch factor: {err}"
        );

        let fts_search = LsmScanner::without_base_table(
            pk_schema_with(arrow_schema::Field::new("text", DataType::Utf8, true)),
            "memory://fts",
            vec![],
            vec!["id".to_string()],
        )
        .full_text_search(
            FullTextSearchQuery::new("lance".to_string())
                .with_column("text".to_string())
                .unwrap(),
        )
        .unwrap()
        .with_overfetch_factor(0.5);
        let Err(err) = fts_search.try_into_stream().await else {
            panic!("invalid overfetch factor should fail full-text search planning");
        };
        assert!(
            err.to_string().contains("overfetch_factor"),
            "unexpected error for invalid overfetch factor: {err}"
        );
    }

    #[tokio::test]
    async fn unknown_scan_projection_column_is_rejected() {
        let scanner = LsmScanner::without_base_table(
            pk_schema(),
            "memory://t",
            vec![],
            vec!["id".to_string()],
        )
        .project(&["missing"])
        .unwrap();

        let Err(err) = scanner.try_into_stream().await else {
            panic!("unknown projection column should fail planning");
        };
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing-column projection error: {err}"
        );
    }

    #[tokio::test]
    async fn point_lookup_fast_route_rejects_missing_projection_column() {
        let shard = Uuid::new_v4();
        let scanner = LsmScanner::without_base_table(
            pk_schema(),
            "memory://t",
            vec![],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard,
            InMemoryMemTables {
                active: mk_pk_memtable(&[1, 2], 2),
                frozen: vec![],
            },
        )
        .project(&["missing"])
        .unwrap()
        .filter("id = 1")
        .unwrap();

        let Err(err) = scanner.try_into_stream().await else {
            panic!("unknown projection column should fail on point-lookup fast route");
        };
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing-column point lookup error: {err}"
        );
    }

    /// `count_rows` needs only PK rows, never payload: counting a projection
    /// that names a wide `vector` column must not decode that column's pages.
    /// Asserted via the base store's IO stats — the bytes read while counting
    /// must be a small fraction of the vector payload.
    #[tokio::test]
    async fn count_rows_skips_projected_payload_reads() {
        use crate::dataset::{Dataset, WriteParams};
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_array::{Int32Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field};

        const ROWS: i32 = 512;
        const DIM: i32 = 1024;
        let vector_payload_bytes = ROWS as u64 * DIM as u64 * 4;

        let schema = pk_schema_with(Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
            false,
        ));
        let ids: Vec<i32> = (0..ROWS).collect();
        let mut vb = FixedSizeListBuilder::with_capacity(
            Float32Builder::with_capacity((ROWS * DIM) as usize),
            DIM,
            ROWS as usize,
        );
        for id in &ids {
            for d in 0..DIM {
                // Noisy values so page compression cannot shrink the payload
                // enough to blur the read-bytes signal.
                vb.values()
                    .append_value((id * 7919 + d * 104729).rem_euclid(65521) as f32 / 65521.0);
            }
            vb.append(true);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), Arc::new(vb.finish())],
        )
        .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let base = Arc::new(
            Dataset::write(reader, &uri, Some(WriteParams::default()))
                .await
                .unwrap(),
        );

        let scanner = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
            .project(&["vector"])
            .unwrap();
        let _ = base.table_state.storage.io_stats_incremental(); // reset
        let count = scanner.count_rows().await.unwrap();
        let stats = base.table_state.storage.io_stats_incremental();

        assert_eq!(count, ROWS as u64, "count must match the base row count");
        assert!(
            stats.read_bytes * 8 < vector_payload_bytes,
            "count_rows read {} bytes for a {} byte vector payload; \
             counting must not decode the projected column",
            stats.read_bytes,
            vector_payload_bytes,
        );
    }

    /// The count plans with an empty projection but still validates the
    /// caller's; an unknown column must fail as the scan path does.
    #[tokio::test]
    async fn count_rows_rejects_unknown_projection_column() {
        let scanner = LsmScanner::without_base_table(
            pk_schema(),
            "memory://t",
            vec![],
            vec!["id".to_string()],
        )
        .project(&["missing"])
        .unwrap();

        let Err(err) = scanner.count_rows().await else {
            panic!("unknown projection column should fail counting");
        };
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing-column count error: {err}"
        );
    }

    /// The count must stay correct when the filter names a column outside the
    /// count's (empty) projection: each source scan resolves filter columns
    /// itself, so only the count, not the predicate, must survive the
    /// projection override. `limit` continues to cap the counted rows.
    #[tokio::test]
    async fn count_rows_honors_filter_and_limit() {
        use crate::dataset::{Dataset, WriteParams};
        use arrow_array::{Int32Array, Int64Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field};

        let schema = pk_schema_with(Field::new("value", DataType::Int64, true));
        let ids: Vec<i32> = (0..10).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int64Array::from(vec![9i64, 8, 7, 6, 5, 4, 3, 2, 1, 0])),
            ],
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let base = Arc::new(
            Dataset::write(reader, &uri, Some(WriteParams::default()))
                .await
                .unwrap(),
        );

        let filtered = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
            .project(&["value"])
            .unwrap()
            .filter("value >= 3")
            .unwrap();
        assert_eq!(filtered.count_rows().await.unwrap(), 7);

        let limited = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .project(&["value"])
            .unwrap()
            .filter("value >= 3")
            .unwrap()
            .limit(Some(5), None)
            .unwrap();
        assert_eq!(limited.count_rows().await.unwrap(), 5);
    }

    /// The one place a scanner reads its rows from.
    #[derive(Clone, Copy)]
    enum Tier {
        Base,
        SsTable,
        MemTable,
    }

    /// Rows that hold 1, 2, 3 in `key` and 10, 20, 30 in `value`.
    fn batch_with_names(key: &str, value: &str) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new(key, DataType::Int64, false),
            Field::new(value, DataType::Int64, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        )
        .unwrap()
    }

    /// A scanner over [`batch_with_names`], stored in `tier` with `key` as the
    /// primary key. The directory must outlive the scanner.
    async fn scanner_with_names(
        tier: Tier,
        key: &str,
        value: &str,
    ) -> (tempfile::TempDir, LsmScanner) {
        let batch = batch_with_names(key, value);
        let schema = batch.schema();
        let reader = RecordBatchIterator::new([Ok(batch.clone())], schema.clone());
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let shard = Uuid::new_v4();
        let pk_columns = vec![key.to_string()];
        let scanner = match tier {
            Tier::Base => {
                let base = Dataset::write(reader, uri, None).await.unwrap();
                LsmScanner::new(Arc::new(base), vec![], pk_columns)
            }
            Tier::SsTable => {
                let path = sstable_uri(uri, "names", &shard, "gen_1");
                Dataset::write(reader, &path, None).await.unwrap();
                write_pk_sidecar(&path, &[batch], &[key]).await.unwrap();
                let snapshot = ShardSnapshot::new(shard)
                    .with_current_generation(2)
                    .with_sstable(1, "gen_1".to_string());
                LsmScanner::without_base_table(schema, uri, vec![snapshot], pk_columns)
                    .with_mem_wal_dir_id("names")
            }
            Tier::MemTable => {
                let store = BatchStore::with_capacity(8);
                let mut index = IndexStore::new();
                index.enable_pk_index(&[(key.to_string(), 0)]);
                let (position, offset, _) = store.append(batch.clone()).unwrap();
                index
                    .insert_with_batch_position(&batch, offset, Some(position))
                    .unwrap();
                let active = InMemoryMemTableRef {
                    batch_store: Arc::new(store),
                    index_store: Arc::new(index),
                    schema: schema.clone(),
                    generation: 1,
                };
                LsmScanner::without_base_table(schema, uri, vec![], pk_columns)
                    .with_active_memtable(shard, active)
            }
        };
        (dir, scanner)
    }

    async fn sorted_keys(scanner: &LsmScanner, key: &str) -> Vec<i64> {
        let batch = scanner.try_into_batch().await.unwrap();
        let mut keys = batch[key].as_primitive::<Int64Type>().values().to_vec();
        keys.sort_unstable();
        keys
    }

    /// `=` and `IN` on the key take the point lookup, which builds its own
    /// filter on the key column for each table it reads. A memtable's key index
    /// answers without one, unless the literal has another type than the key.
    #[rstest::rstest]
    #[case::equals(r#""UserId" = 2"#, &[2])]
    #[case::in_list(r#""UserId" IN (1, 3, 9)"#, &[1, 3])]
    #[case::other_literal_type(r#""UserId" = 2.0"#, &[2])]
    #[case::unquoted_equals("UserId = 2", &[2])]
    #[case::unquoted_in_list("USERID IN (1, 3, 9)", &[1, 3])]
    #[tokio::test]
    async fn filter_on_mixed_case_key_returns_rows(
        #[values(Tier::Base, Tier::SsTable, Tier::MemTable)] tier: Tier,
        #[case] filter: &str,
        #[case] expected: &[i64],
    ) {
        let (_dir, scanner) = scanner_with_names(tier, "UserId", "value").await;
        let scanner = scanner.filter(filter).unwrap();
        assert_eq!(sorted_keys(&scanner, "UserId").await, expected);
    }

    #[rstest::rstest]
    #[case::equals(r#""UserId" = 2"#, 1)]
    #[case::in_list(r#""UserId" IN (1, 3, 9)"#, 2)]
    #[tokio::test]
    async fn count_rows_with_mixed_case_key_filter(
        #[values(Tier::Base, Tier::SsTable)] tier: Tier,
        #[case] filter: &str,
        #[case] expected: u64,
    ) {
        let (_dir, scanner) = scanner_with_names(tier, "UserId", "value").await;
        let scanner = scanner.filter(filter).unwrap();
        assert_eq!(scanner.count_rows().await.unwrap(), expected);
    }

    #[rstest::rstest]
    #[case::exact("MyVal", "MyVal = 20")]
    #[case::other_case("MyVal", "MYVAL = 20")]
    #[case::sql_keyword("User", "User = 20")]
    #[case::sql_keyword_other_case("User", "USER = 20")]
    #[tokio::test]
    async fn unquoted_filter_on_mixed_case_column(
        #[values(Tier::Base, Tier::SsTable, Tier::MemTable)] tier: Tier,
        #[case] column: &str,
        #[case] filter: &str,
    ) {
        let (_dir, scanner) = scanner_with_names(tier, "id", column).await;
        let scanner = scanner.filter(filter).unwrap();
        assert_eq!(sorted_keys(&scanner, "id").await, [2]);
        assert_eq!(scanner.count_rows().await.unwrap(), 1);
    }

    /// These filters already worked while unquoted mixed-case names failed.
    #[rstest::rstest]
    #[case::other_case_key("id", "value", "ID = 2")]
    #[case::other_case_column("id", "value", "VALUE = 20")]
    #[case::quoted_column("id", "MyVal", r#""MyVal" = 20"#)]
    #[case::backtick_column("id", "MyVal", "`MyVal` = 20")]
    #[case::quoted_key_range("UserId", "value", r#""UserId" >= 2 AND "UserId" <= 2"#)]
    #[tokio::test]
    async fn filter_accepts_other_case_and_quoted_names(
        #[values(Tier::Base, Tier::SsTable, Tier::MemTable)] tier: Tier,
        #[case] key: &str,
        #[case] value: &str,
        #[case] filter: &str,
    ) {
        let (_dir, scanner) = scanner_with_names(tier, key, value).await;
        let scanner = scanner.filter(filter).unwrap();
        assert_eq!(sorted_keys(&scanner, key).await, [2]);
    }

    /// Of `userid` and `UserId`, an unquoted `UserId` reads the exact match.
    #[rstest::rstest]
    #[tokio::test]
    async fn unquoted_filter_prefers_exact_name(
        #[values(Tier::Base, Tier::SsTable, Tier::MemTable)] tier: Tier,
    ) {
        let (_dir, scanner) = scanner_with_names(tier, "userid", "UserId").await;
        let scanner = scanner.filter("UserId = 20").unwrap();
        assert_eq!(sorted_keys(&scanner, "userid").await, [2]);
    }

    /// A dataset scan gives the filter of `unquoted_filter_prefers_exact_name`
    /// the same answer.
    #[tokio::test]
    async fn dataset_scan_prefers_exact_name() {
        let batch = batch_with_names("userid", "UserId");
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let dataset = Dataset::write(reader, "memory://", None).await.unwrap();
        let mut scan = dataset.scan();
        scan.filter("UserId = 20").unwrap();
        let rows = scan.try_into_batch().await.unwrap();
        assert_eq!(rows["userid"].as_primitive::<Int64Type>().values(), &[2]);
    }

    fn names_differing_by_case() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("UserId", DataType::Int64, true),
            Field::new("userid", DataType::Int64, true),
            Field::new("User", DataType::Int64, true),
            Field::new("user", DataType::Int64, true),
        ]))
    }

    #[rstest::rstest]
    #[case::exact_mixed("UserId = 1", "UserId")]
    #[case::exact_lower("userid = 1", "userid")]
    #[case::first_ignoring_case("USERID = 1", "UserId")]
    #[case::sql_keyword("User = 1", "User")]
    #[case::sql_keyword_lower("user = 1", "user")]
    fn unquoted_filter_names_resolve_as_in_a_dataset_scan(
        #[case] filter: &str,
        #[case] column: &str,
    ) {
        let schema = names_differing_by_case();
        let column = Column::from_name(column);
        let expected = HashSet::from([&column]);
        let dataset_filter = Planner::new(schema.clone()).parse_filter(filter).unwrap();
        assert_eq!(dataset_filter.column_refs(), expected);
        let filter = parse_filter_expr(&schema, filter).unwrap();
        assert_eq!(filter.column_refs(), expected);
    }

    #[test]
    fn quoted_filter_names_match_exactly() {
        let schema = names_differing_by_case();
        for name in ["UserId", "userid"] {
            let column = Column::from_name(name);
            for filter in [format!("\"{name}\" = 1"), format!("`{name}` = 1")] {
                let filter = parse_filter_expr(&schema, &filter).unwrap();
                assert_eq!(filter.column_refs(), HashSet::from([&column]));
            }
        }
        assert!(parse_filter_expr(&schema, r#""USERID" = 1"#).is_err());
    }

    #[test]
    fn unquoted_current_date_stays_a_function() {
        let schema = Schema::new(vec![Field::new("Current_Date", DataType::Date32, true)]);
        let filter = parse_filter_expr(&schema, "Current_Date IS NULL").unwrap();
        assert!(filter.column_refs().is_empty());
    }

    /// `X` and `T` match names the subquery defines, ignoring case.
    #[rstest::rstest]
    #[case::column("id IN (SELECT x FROM (VALUES (1), (2)) AS t(x))")]
    #[case::qualified_column("id IN (SELECT t.x FROM (VALUES (1), (2)) AS t(x))")]
    fn subquery_names_do_not_resolve_to_filter_columns(#[case] filter: &str) {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("X", DataType::Int64, true),
            Field::new("T", DataType::Int64, true),
        ]);
        let Expr::InSubquery(filter) = parse_filter_expr(&schema, filter).unwrap() else {
            panic!("expected an IN subquery");
        };
        assert!(filter.subquery.outer_ref_columns.is_empty());
    }

    /// `Score` and `Tags` share their names, ignoring case, with children of
    /// both structs, so a path step resolved as a column would not be found.
    fn struct_filter_schema() -> SchemaRef {
        let item = Arc::new(Field::new("item", DataType::Int64, true));
        let children = Fields::from(vec![
            Field::new("score", DataType::Int64, true),
            Field::new("tags", DataType::List(item), true),
        ]);
        Arc::new(Schema::new(vec![
            Field::new("info", DataType::Struct(children.clone()), true),
            Field::new("Meta", DataType::Struct(children), true),
            Field::new("Score", DataType::Int64, true),
            Field::new("Tags", DataType::Int64, true),
        ]))
    }

    #[rstest::rstest]
    #[case::path("info.score = 5", r#""info"."score" = 5"#)]
    #[case::other_case_path("INFO.SCORE = 5", r#""info"."score" = 5"#)]
    #[case::path_then_index("info.tags[1] = 5", r#""info"."tags"[1] = 5"#)]
    #[case::other_case_path_then_index("INFO.TAGS[1] = 5", r#""info"."tags"[1] = 5"#)]
    #[case::subscript("info['score'] = 5", r#""info"['score'] = 5"#)]
    fn unquoted_struct_paths_ignore_case(#[case] filter: &str, #[case] quoted: &str) {
        let schema = struct_filter_schema();
        assert_eq!(
            parse_filter_expr(&schema, filter).unwrap(),
            parse_filter_expr(&schema, quoted).unwrap()
        );
    }

    #[rstest::rstest]
    #[case::path("Meta.score = 5", r#""Meta"."score" = 5"#)]
    #[case::path_then_index("Meta.tags[1] = 5", r#""Meta"."tags"[1] = 5"#)]
    #[case::subscript("Meta['score'] = 5", r#""Meta"['score'] = 5"#)]
    fn unquoted_mixed_case_struct_paths_resolve(#[case] filter: &str, #[case] quoted: &str) {
        let schema = struct_filter_schema();
        assert_eq!(
            parse_filter_expr(&schema, filter).unwrap(),
            parse_filter_expr(&schema, quoted).unwrap()
        );
    }

    #[tokio::test]
    async fn full_text_search_missing_column_is_rejected() {
        use arrow_schema::{DataType, Field};

        let scanner = LsmScanner::without_base_table(
            pk_schema_with(Field::new("text", DataType::Utf8, true)),
            "memory://t",
            vec![],
            vec!["id".to_string()],
        )
        .full_text_search(
            FullTextSearchQuery::new("lance".to_string())
                .with_column("missing".to_string())
                .unwrap(),
        )
        .unwrap();

        let Err(err) = scanner.try_into_stream().await else {
            panic!("unknown FTS column should fail planning");
        };
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing FTS column error: {err}"
        );
    }

    #[tokio::test]
    async fn contains_pks_reports_fresh_tier_membership() {
        // Fresh-tier only: active gen 2 (pk=1,2) + frozen gen 1 (pk=3).
        let shard = Uuid::new_v4();
        let scanner = LsmScanner::without_base_table(
            pk_schema(),
            "memory://t",
            vec![],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard,
            InMemoryMemTables {
                active: mk_pk_memtable(&[1, 2], 2),
                frozen: vec![mk_pk_memtable(&[3], 1)],
            },
        );

        // pk=1 (active), pk=4 (absent), pk=3 (frozen).
        let result = scanner
            .contains_pks(&id_pk_batch(&[1, 4, 3]))
            .await
            .unwrap();
        assert_eq!(result, vec![true, false, true]);
    }

    /// `contains_pks_at` probes each generation once over the still-unfound
    /// rows, so a multi-PK batch spanning several generations resolves to the
    /// right per-row mask — and a watermark bounds which generations count.
    #[tokio::test]
    async fn contains_pks_at_batched_probe_respects_watermark() {
        use crate::dataset::mem_wal::scanner::data_source::FreshTierWatermark;

        // active gen 2 (pk=1,2) + frozen gen 1 (pk=3,4).
        let shard = Uuid::new_v4();
        let scanner = LsmScanner::without_base_table(
            pk_schema(),
            "memory://t",
            vec![],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard,
            InMemoryMemTables {
                active: mk_pk_memtable(&[1, 2], 2),
                frozen: vec![mk_pk_memtable(&[3, 4], 1)],
            },
        );

        // Duplicate and out-of-order keys exercise the live-row narrowing: each
        // generation only re-probes the rows earlier generations didn't claim.
        let probe = id_pk_batch(&[4, 1, 9, 3, 2, 1]);

        // watermark=None → live tier: every PK present in either generation.
        let live = scanner.contains_pks_at(&probe, None).await.unwrap();
        assert_eq!(live, vec![true, true, false, true, true, true]);

        // watermark at gen 1 → active gen 2 rolled in after the snapshot and is
        // excluded; only the frozen gen 1 keys (3,4) remain members.
        let watermarks: HashMap<Uuid, FreshTierWatermark> = [(
            shard,
            FreshTierWatermark {
                active_generation: 1,
                active_batch_count: u64::MAX,
            },
        )]
        .into_iter()
        .collect();
        let bounded = scanner
            .contains_pks_at(&probe, Some(&watermarks))
            .await
            .unwrap();
        assert_eq!(bounded, vec![true, false, false, true, false, false]);
    }

    #[tokio::test]
    async fn published_watermark_pins_scan_and_point_lookups_before_planning() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use arrow_array::{Int32Array, StringArray};
        use arrow_schema::{DataType, Field, Schema};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        let active = InMemoryMemTableRef {
            batch_store: Arc::new(BatchStore::with_capacity(2)),
            index_store: Arc::new(index),
            schema: schema.clone(),
            generation: 1,
        };
        let append = |ids: Vec<i32>, names: Vec<&str>| {
            let rows = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(names)),
                ],
            )
            .unwrap();
            let (batch, offset, _) = active.batch_store.append(rows.clone()).unwrap();
            active
                .index_store
                .insert_with_batch_position(&rows, offset, Some(batch))
                .unwrap();
        };
        append(vec![1, 2], vec!["match", "old"]);
        let shard = Uuid::new_v4();
        let scanner = || {
            LsmScanner::without_base_table(
                schema.clone(),
                "memory://",
                vec![],
                vec!["id".to_string()],
            )
            .with_in_memory_memtables(
                shard,
                InMemoryMemTables {
                    active: active.clone(),
                    frozen: vec![],
                },
            )
        };
        let watermark = FreshTierWatermark {
            active_generation: active.generation,
            active_batch_count: 1,
        };
        let pinned = scanner().with_fresh_tier_watermark(shard, watermark);
        append(vec![1, 2, 3], vec!["new", "match", "inserted"]);

        let lookup = LsmPointLookupPlanner::new(
            pinned.build_collector(),
            vec!["id".to_string()],
            schema.clone(),
        )
        .unwrap();
        let first = ScalarValue::Int32(Some(1));
        let inserted = ScalarValue::Int32(Some(3));
        let assert_name = |batch: &RecordBatch, expected: &str| {
            let names = batch["name"]
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            assert_eq!(names.iter().collect::<Vec<_>>(), [Some(expected)]);
        };
        assert_name(
            &lookup
                .lookup(std::slice::from_ref(&first), None)
                .await
                .unwrap()
                .unwrap(),
            "match",
        );
        assert_name(
            &lookup
                .lookup_many(&[first.clone(), inserted], None)
                .await
                .unwrap(),
            "match",
        );
        assert_name(
            &lookup
                .lookup_keep_tombstone(&[first], None)
                .await
                .unwrap()
                .unwrap(),
            "match",
        );

        let mask = scanner()
            .contains_pks_at(
                &id_pk_batch(&[1, 2, 3]),
                Some(&HashMap::from([(shard, watermark)])),
            )
            .await
            .unwrap();
        assert_eq!(mask, [true, true, false]);

        for (predicate, count) in [("id = 1", 1), ("id IN (1, 2, 3)", 2), ("name = 'match'", 1)] {
            let scan = scanner()
                .with_fresh_tier_watermark(shard, watermark)
                .with_memtable_filter_indexes(true)
                .filter(predicate)
                .unwrap();
            assert_eq!(scan.count_rows().await.unwrap(), count, "{predicate}");

            let plan = scan.plan_scan(Some(&[]), None, true).await.unwrap();
            let explain = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(false)
                .to_string();
            assert!(explain.contains("indexed_count=true"), "{explain}");
            let plan = scan.create_plan().await.unwrap();
            let explain = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(false)
                .to_string();
            assert!(!explain.contains("indexed_count=true"), "{explain}");
        }

        for (scan, expected) in [(pinned, 1), (scanner(), 2)] {
            let batch = scan
                .filter("name = 'match'")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
            assert_eq!(ids.values(), &[expected]);
        }
    }

    fn pk_schema_with(extra: arrow_schema::Field) -> SchemaRef {
        use arrow_schema::{DataType, Field, Schema};
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            extra,
        ]))
    }

    #[test]
    fn vector_probe_settings_preserve_adaptive_defaults() {
        use arrow_array::Float32Array;
        use arrow_schema::{DataType, Field};

        let schema = pk_schema_with(Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ));
        let new_scanner = || {
            LsmScanner::without_base_table(
                schema.clone(),
                "memory://",
                vec![],
                vec!["id".to_string()],
            )
            .nearest(
                "vector",
                &Float32Array::from(vec![0.0f32, 1.0, 2.0, 3.0]),
                1,
            )
            .unwrap()
        };

        let scanner = new_scanner();
        let query = scanner.search.vector().unwrap();
        assert_eq!(query.probe_bounds.minimum_nprobes, None);
        assert_eq!(query.probe_bounds.maximum_nprobes, None);

        let scanner = new_scanner().nprobes(20);
        let query = scanner.search.vector().unwrap();
        assert_eq!(query.probe_bounds.minimum_nprobes, Some(20));
        assert_eq!(query.probe_bounds.maximum_nprobes, Some(20));

        let scanner = new_scanner().minimum_nprobes(20);
        let query = scanner.search.vector().unwrap();
        assert_eq!(query.probe_bounds.minimum_nprobes, Some(20));
        assert_eq!(query.probe_bounds.maximum_nprobes, None);

        let scanner = new_scanner().maximum_nprobes(20);
        let query = scanner.search.vector().unwrap();
        assert_eq!(query.probe_bounds.minimum_nprobes, None);
        assert_eq!(query.probe_bounds.maximum_nprobes, Some(20));
    }

    /// `LsmScanner::nearest(..).create_plan()` must route through the vector
    /// planner (exercising the Scanner-aligned facade, `key_to_fsl`, and
    /// `vector_dim`) and surface the in-memory matches. Rows the plan may not
    /// read, indexed after it was made or past its watermark, must not hide the
    /// ones it may.
    #[rstest::rstest]
    #[case::live(None, false, [0, 1, 2])]
    #[case::pinned(
        Some(FreshTierWatermark { active_generation: 1, active_batch_count: 1 }),
        false,
        [70, 71, 72]
    )]
    #[case::planned_before_append(None, true, [70, 71, 72])]
    #[tokio::test]
    async fn nearest_dispatches_through_facade(
        #[case] watermark: Option<FreshTierWatermark>,
        #[case] plan_before_append: bool,
        #[case] expected: [i32; 3],
    ) {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::{Dataset, WriteParams};
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_array::{Float32Array, Int32Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field};

        let schema = pk_schema_with(Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ));
        let make_batch = |ids: &[i32]| -> RecordBatch {
            let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            for id in ids {
                let base = *id as f32 * 0.1;
                for d in 0..4 {
                    vb.values().append_value(base + d as f32 * 0.1);
                }
                vb.append(true);
            }
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids.to_vec())),
                    Arc::new(vb.finish()),
                ],
            )
            .unwrap()
        };

        // The base table has no index, so its rows are searched too. They are
        // farther than every memtable row and only appear if those are missed.
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(make_batch(&[100, 200]))], schema.clone());
        let base = Arc::new(
            Dataset::write(reader, &uri, Some(WriteParams::default()))
                .await
                .unwrap(),
        );

        let store = Arc::new(BatchStore::with_capacity(16));
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        index.add_hnsw(
            "vec_hnsw".to_string(),
            1,
            "vector".to_string(),
            DistanceType::L2,
            128,
            8,
        );
        let batch = make_batch(&[70, 71, 72]);
        store.append(batch.clone()).unwrap();
        index
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let shard = Uuid::new_v4();
        let index = Arc::new(index);
        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                shard,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: store.clone(),
                        index_store: index.clone(),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
            // The facade wraps the flat query vector into an FSL.
            .nearest(
                "vector",
                &Float32Array::from(vec![0.0f32, 0.1, 0.2, 0.3]),
                3,
            )
            .unwrap();
        let scanner = match watermark {
            Some(watermark) => scanner.with_fresh_tier_watermark(shard, watermark),
            None => scanner,
        };
        let planned = if plan_before_append {
            Some(scanner.create_plan().await.unwrap())
        } else {
            None
        };
        // One more than the default search beam holds.
        let closest = make_batch(&(0..65).collect::<Vec<_>>());
        let (batch, offset, _) = store.append(closest.clone()).unwrap();
        // One thread, so that every row can be reached in every run.
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| index.insert_with_batch_position(&closest, offset, Some(batch)))
            .unwrap();

        let plan = match planned {
            Some(plan) => plan,
            None => scanner.create_plan().await.unwrap(),
        };
        let batches: Vec<RecordBatch> = LsmScanner::execute_created_plan(plan)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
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
        assert_eq!(ids, expected);
    }

    /// Vector pagination: `limit(Some(2), Some(1))` over-fetches `k + offset`
    /// per source, then skips `offset` and caps at `limit`. With ids ordered by
    /// distance (id=1 nearest), the page must be the 2nd–3rd nearest (id=2, id=3),
    /// not the 1st–2nd. Covers `plan_vector`'s `per_source_k` + `apply_limit_offset`.
    #[tokio::test]
    async fn nearest_pagination_skips_offset_and_caps_limit() {
        use crate::dataset::{Dataset, WriteParams};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_array::{Float32Array, Int32Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field};
        use lance_index::IndexType;

        let schema = pk_schema_with(Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ));
        let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        let ids: Vec<i32> = (1..=6).collect();
        for id in &ids {
            let base = *id as f32 * 0.1;
            for d in 0..4 {
                vb.values().append_value(base + d as f32 * 0.1);
            }
            vb.append(true);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.clone())),
                Arc::new(vb.finish()),
            ],
        )
        .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        // `ivf_flat(1)` is exhaustive within its single partition, so ordering is exact.
        let mut base = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        let ivf_flat = VectorIndexParams::ivf_flat(1, DistanceType::L2);
        base.create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let base = Arc::new(base);

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .nearest(
                "vector",
                &Float32Array::from(vec![0.1f32, 0.2, 0.3, 0.4]),
                2,
            )
            .unwrap()
            .limit(Some(2), Some(1))
            .unwrap();

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut out: Vec<i32> = batches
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
        out.sort();
        assert_eq!(
            out,
            vec![2, 3],
            "offset=1, limit=2 over k=2 must return the 2nd-3rd nearest (id=2, id=3); got {out:?}"
        );
    }

    /// FTS pagination: `limit(Some(1), Some(1))` fetches `limit + offset` per
    /// source then skips `offset`. With BM25 ranking id=1 > id=2 > id=3 (by doc
    /// length), the page must be the 2nd-ranked hit (id=2). Covers `plan_fts`'s
    /// `k = limit + offset` + `apply_limit_offset`.
    #[tokio::test]
    async fn full_text_search_pagination_skips_offset_and_caps_limit() {
        use crate::dataset::{Dataset, WriteParams};
        use crate::index::DatasetIndexExt;
        use arrow_array::{Int32Array, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = pk_schema_with(Field::new("text", DataType::Utf8, true));
        // Shorter docs score higher under BM25 length normalization, so the
        // ranking is deterministically id=1 > id=2 > id=3.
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

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut base = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        base.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let base = Arc::new(Dataset::open(&uri).await.unwrap());

        let query_limited = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .limit(Some(1)),
            )
            .unwrap();
        let batches: Vec<RecordBatch> = query_limited
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let out: Vec<i32> = batches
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
            out,
            vec![1],
            "query-level FTS limit=1 must cap the unpaginated scanner result; got {out:?}"
        );

        let query_limited_with_offset =
            LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                .full_text_search(
                    FullTextSearchQuery::new("lance".to_string())
                        .with_column("text".to_string())
                        .unwrap()
                        .limit(Some(2)),
                )
                .unwrap()
                .limit(None, Some(1))
                .unwrap();
        let batches: Vec<RecordBatch> = query_limited_with_offset
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let out: Vec<i32> = batches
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
            out,
            vec![2],
            "query-level FTS limit=2 plus offset=1 must page within the top 2; got {out:?}"
        );

        // A zero inner candidate budget stays empty even with a positive outer
        // limit, and keeps the projected schema of the same scanner.
        let positive = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .limit(Some(1)),
            )
            .unwrap()
            .limit(Some(2), None)
            .unwrap();
        let expected_schema = positive.create_plan().await.unwrap().schema();

        let zero = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap()
                    .limit(Some(0)),
            )
            .unwrap()
            .limit(Some(2), None)
            .unwrap();
        let plan = zero.create_plan().await.unwrap();
        assert_eq!(plan.schema(), expected_schema);
        assert_eq!(
            plan.properties().output_partitioning().partition_count(),
            1,
            "the zero-candidate plan must keep the sort's single-partition contract"
        );
        let batches: Vec<RecordBatch> = plan
            .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            0
        );
        for batch in &batches {
            assert_eq!(batch.schema(), expected_schema);
        }

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap()
            .limit(Some(1), Some(1))
            .unwrap();

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let out: Vec<i32> = batches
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
            out,
            vec![2],
            "offset=1, limit=1 must return the 2nd-ranked hit (id=2); got {out:?}"
        );
    }

    #[tokio::test]
    async fn full_text_search_without_limit_returns_all_matches() {
        use crate::dataset::{Dataset, WriteParams};
        use crate::index::DatasetIndexExt;
        use arrow_array::{Int32Array, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = pk_schema_with(Field::new("text", DataType::Utf8, true));
        let ids: Vec<i32> = (0..12).collect();
        let texts: Vec<&str> = (0..12).map(|_| "lance").collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut base = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        base.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let base = Arc::new(Dataset::open(&uri).await.unwrap());

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            total, 12,
            "unbounded LSM FTS must not apply the old default top-10 cap"
        );
    }

    /// Setting both `nearest` and `full_text_search` must error rather than
    /// silently running vector search and dropping the full-text query (the LSM
    /// path has no hybrid mode).
    #[tokio::test]
    async fn combined_vector_and_fts_is_rejected() {
        use crate::dataset::{Dataset, WriteParams};
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_array::{Float32Array, Int32Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field};

        let schema = pk_schema_with(Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ));
        let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for d in 0..4 {
            vb.values().append_value(d as f32);
        }
        vb.append(true);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1])), Arc::new(vb.finish())],
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let base = Arc::new(
            Dataset::write(reader, &uri, Some(WriteParams::default()))
                .await
                .unwrap(),
        );

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .nearest(
                "vector",
                &Float32Array::from(vec![0.0f32, 1.0, 2.0, 3.0]),
                1,
            )
            .unwrap()
            .full_text_search(
                FullTextSearchQuery::new("lance".to_string())
                    .with_column("vector".to_string())
                    .unwrap(),
            )
            .unwrap();
        let err = scanner.create_plan().await.unwrap_err();
        assert!(
            err.to_string()
                .contains("combined vector and full-text search"),
            "expected combined-search rejection, got: {err}"
        );
    }

    /// A multi-row query vector must be rejected, not silently flow through the
    /// single-vector LSM merge as wrong results.
    #[tokio::test]
    async fn multi_row_query_vector_is_rejected() {
        use crate::dataset::{Dataset, WriteParams};
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_array::{Int32Array, RecordBatchIterator};
        use arrow_schema::{DataType, Field};

        let schema = pk_schema_with(Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ));
        let mut col = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for d in 0..4 {
            col.values().append_value(d as f32);
        }
        col.append(true);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1])), Arc::new(col.finish())],
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let base = Arc::new(
            Dataset::write(reader, &uri, Some(WriteParams::default()))
                .await
                .unwrap(),
        );

        // A two-row FSL query vector.
        let mut q = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for _ in 0..2 {
            for d in 0..4 {
                q.values().append_value(d as f32);
            }
            q.append(true);
        }
        let query = q.finish();

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .nearest("vector", &query, 1)
            .unwrap();
        let err = scanner.create_plan().await.unwrap_err();
        assert!(
            err.to_string().contains("single query vector"),
            "expected single-query-vector rejection, got: {err}"
        );
    }

    /// `LsmScanner::full_text_search(query).create_plan()` must route through the
    /// FTS planner and surface a memtable-only match.
    #[tokio::test]
    async fn full_text_search_dispatches_through_facade() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::{Dataset, WriteParams};
        use crate::index::DatasetIndexExt;
        use arrow_array::{Int32Array, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field};
        use lance_index::IndexType;
        use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

        let schema = pk_schema_with(Field::new("text", DataType::Utf8, true));
        let make_batch = |ids: &[i32], texts: &[&str]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids.to_vec())),
                    Arc::new(StringArray::from(texts.to_vec())),
                ],
            )
            .unwrap()
        };

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let reader =
            RecordBatchIterator::new(vec![Ok(make_batch(&[1], &["alpha"]))], schema.clone());
        let mut base = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        base.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let base = Arc::new(Dataset::open(&uri).await.unwrap());

        let store = Arc::new(BatchStore::with_capacity(16));
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        index.add_fts("text_fts".to_string(), 1, "text".to_string());
        let batch = make_batch(&[99], &["zebra"]);
        store.append(batch.clone()).unwrap();
        index
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: store,
                        index_store: Arc::new(index),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
            .full_text_search(
                FullTextSearchQuery::new("zebra".to_string())
                    .with_column("text".to_string())
                    .unwrap(),
            )
            .unwrap();

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            rows, 1,
            "facade FTS should surface the memtable 'zebra' row"
        );
    }

    /// A query naming several columns searches all of them and returns one row
    /// per match, not one per matching field. `with_columns` on an unbound query
    /// is the binding path a caller with out-of-band columns takes, and it
    /// expands to the multi-match the cross-column planner decomposes.
    #[tokio::test]
    async fn full_text_search_spans_every_named_column() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use arrow_array::{Int32Array, StringArray};
        use arrow_schema::{DataType, Field, Schema};

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new("title", DataType::Utf8, true),
            Field::new("body", DataType::Utf8, true),
        ]));

        // id=1 matches in `title` only, id=2 in `body` only, id=3 in both — so a
        // planner that kept one hit per field would return four rows, and one
        // that searched only the first column would miss id=2.
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["lance", "unrelated", "lance"])),
                Arc::new(StringArray::from(vec!["unrelated", "lance", "lance"])),
            ],
        )
        .unwrap();

        let store = Arc::new(BatchStore::with_capacity(16));
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        index.add_fts("title_fts".to_string(), 1, "title".to_string());
        index.add_fts("body_fts".to_string(), 2, "body".to_string());
        store.append(batch.clone()).unwrap();
        index
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();

        let scanner = LsmScanner::without_base_table(
            schema.clone(),
            "memory://multi_column_fts",
            vec![],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store: store,
                    index_store: Arc::new(index),
                    schema: schema.clone(),
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .full_text_search(
            FullTextSearchQuery::new("lance".to_string())
                .with_columns(&["title".to_string(), "body".to_string()])
                .unwrap(),
        )
        .unwrap();

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                let column = batch.column_by_name("id").expect("id is projected");
                let ids = column
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("id is Int32");
                ids.values().to_vec()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "every named column must be searched and a row matching in both must collapse to one"
        );
    }

    #[tokio::test]
    async fn full_text_search_supports_nested_list_element_path() {
        let doc_fields = Fields::from(vec![Field::new("content", DataType::Utf8, true)]);
        let doc_values = StructArray::new(
            doc_fields.clone(),
            vec![Arc::new(StringArray::from(vec!["alpha", "beta", "alpha"]))],
            None,
        );
        let doc_item = Arc::new(Field::new("item", DataType::Struct(doc_fields), true));
        let docs = ListArray::new(
            doc_item.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 1, 3])),
            Arc::new(doc_values),
            None,
        );
        let group_fields = Fields::from(vec![Field::new("docs", DataType::List(doc_item), true)]);
        let group_values = StructArray::new(group_fields.clone(), vec![Arc::new(docs)], None);
        let group_item = Arc::new(Field::new("item", DataType::Struct(group_fields), true));
        let groups = ListArray::new(
            group_item,
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2])),
            Arc::new(group_values),
            None,
        );
        let schema = pk_schema_with(Field::new("groups", groups.data_type().clone(), true));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![7])), Arc::new(groups)],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut indexes = IndexStore::new();
        indexes.enable_pk_index(&[("id".to_string(), 0)]);
        indexes
            .add_fts_with_params(
                "content_list_element_fts".to_string(),
                1,
                "groups.docs.content".to_string(),
                InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
            )
            .unwrap();
        let (batch_position, row_offset, _) = batch_store.append(batch.clone()).unwrap();
        indexes
            .insert_with_batch_position(&batch, row_offset, Some(batch_position))
            .unwrap();

        let scanner = LsmScanner::without_base_table(
            schema.clone(),
            "memory://nested_fts",
            vec![],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store: Arc::new(indexes),
                    schema,
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new("alpha".to_string())
                .with_column("groups.docs.content".to_string())
                .unwrap(),
        )
        .unwrap();

        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
        let coordinates = batch[DOC_INDEX_COL]
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let mut hits = (0..batch.num_rows())
            .map(|row| {
                let coordinate = coordinates
                    .value(row)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .values()
                    .to_vec();
                (ids.value(row), coordinate)
            })
            .collect::<Vec<_>>();
        hits.sort_unstable();
        assert_eq!(hits, vec![(7, vec![0, 0]), (7, vec![1, 1])]);
    }

    /// Empty search results must still preserve the execution plan schema.
    #[tokio::test]
    async fn try_into_batch_empty_fts_keeps_score_schema() {
        use arrow_schema::{DataType, Field};

        let schema = pk_schema_with(Field::new("text", DataType::Utf8, true));
        let scanner = LsmScanner::without_base_table(
            schema,
            "memory://empty",
            vec![],
            vec!["id".to_string()],
        )
        .full_text_search(
            FullTextSearchQuery::new("missing".to_string())
                .with_column("text".to_string())
                .unwrap(),
        )
        .unwrap();

        let batch = scanner.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert!(
            batch.schema().field_with_name("_score").is_ok(),
            "empty FTS batch must keep the planned _score column"
        );
    }

    /// One active memtable with a maintained BTree on `id`, all rows visible.
    fn mk_indexed_memtable(schema: &SchemaRef, ids: &[i32], names: &[&str]) -> InMemoryMemTableRef {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use arrow_array::{Int32Array, StringArray};

        let store = BatchStore::with_capacity(8);
        let index = IndexStore::from_specs(
            &[crate::dataset::mem_wal::index::MemIndexSpec::btree(
                "id_idx", 0, "id",
            )],
            &lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap(),
            100,
            8,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from(names.to_vec())),
            ],
        )
        .unwrap();
        let (idx, row_offset, _) = store.append(batch.clone()).unwrap();
        index
            .insert_with_batch_position(&batch, row_offset, Some(idx))
            .unwrap();
        InMemoryMemTableRef {
            batch_store: Arc::new(store),
            index_store: Arc::new(index),
            schema: schema.clone(),
            generation: 1,
        }
    }

    #[tokio::test]
    async fn point_lookup_filter_routes_to_fast_path() {
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::physical_plan::displayable;
        use datafusion::prelude::{SessionContext, col, lit};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let memtable = mk_indexed_memtable(&schema, &[1, 2, 3, 4, 5], &["a", "b", "c", "d", "e"]);
        let shard = Uuid::new_v4();
        let scanner = || {
            LsmScanner::without_base_table(
                schema.clone(),
                "memory://t",
                vec![],
                vec!["id".to_string()],
            )
            .with_in_memory_memtables(
                shard,
                InMemoryMemTables {
                    active: memtable.clone(),
                    frozen: vec![],
                },
            )
        };
        let ctx = SessionContext::new();
        let count = |plan: Arc<dyn ExecutionPlan>| {
            let ctx = ctx.clone();
            async move {
                let rows: Vec<RecordBatch> = plan
                    .execute(0, ctx.task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                rows.iter().map(|b| b.num_rows()).sum::<usize>()
            }
        };
        let collect_ids = |plan: Arc<dyn ExecutionPlan>| {
            let ctx = ctx.clone();
            async move {
                let rows: Vec<RecordBatch> = plan
                    .execute(0, ctx.task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let mut ids = Vec::new();
                for batch in rows {
                    let id_array = batch
                        .column_by_name("id")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<arrow_array::Int32Array>()
                        .unwrap();
                    ids.extend(id_array.values().iter().copied());
                }
                ids.sort_unstable();
                ids
            }
        };

        // `id = 2` routes to the direct point-lookup node (OneShotStream), not the
        // union/dedup scan, and returns the one matching row.
        let plan = scanner()
            .filter_expr(col("id").eq(lit(2i32)))
            .create_plan()
            .await
            .unwrap();
        let disp = format!("{}", displayable(plan.as_ref()).indent(true));
        assert!(disp.contains("OneShotStream"), "pk=lit must route: {disp}");
        assert!(
            !disp.contains("Union"),
            "must not use the union path: {disp}"
        );
        assert_eq!(count(plan).await, 1);

        // `id IN (1, 3)` routes and returns both rows.
        let plan = scanner()
            .filter_expr(col("id").in_list(vec![lit(1i32), lit(3i32)], false))
            .create_plan()
            .await
            .unwrap();
        assert!(
            format!("{}", displayable(plan.as_ref()).indent(true)).contains("OneShotStream"),
            "pk IN (..) must route"
        );
        assert_eq!(count(plan).await, 2);

        // Duplicate literals retain predicate semantics: each matching row is
        // emitted once, including when a limit would otherwise hide a distinct
        // match behind the duplicate.
        let plan = scanner()
            .filter_expr(col("id").in_list(vec![lit(1i32), lit(1i32), lit(2i32)], false))
            .limit(Some(2), None)
            .unwrap()
            .create_plan()
            .await
            .unwrap();
        assert_eq!(collect_ids(plan).await, vec![1, 2]);

        // Distinct literal types can coerce to the same primary-key value and
        // must share one deduplication identity before the limit is applied.
        let plan = scanner()
            .filter_expr(col("id").in_list(vec![lit(1i32), lit(1i64), lit(2i32)], false))
            .limit(Some(2), None)
            .unwrap()
            .create_plan()
            .await
            .unwrap();
        assert_eq!(collect_ids(plan).await, vec![1, 2]);

        // Coercible literals use the per-key fallback and must have the same
        // set semantics as exact-type keys.
        let plan = scanner()
            .filter_expr(col("id").in_list(vec![lit(1i64), lit(1i64), lit(3i64)], false))
            .create_plan()
            .await
            .unwrap();
        assert_eq!(collect_ids(plan).await, vec![1, 3]);

        // NULL literals cannot match, and duplicate NULLs must not affect the
        // non-NULL matches.
        let null = lit(ScalarValue::Int32(None));
        let plan = scanner()
            .filter_expr(col("id").in_list(vec![null.clone(), lit(2i32), null], false))
            .create_plan()
            .await
            .unwrap();
        assert_eq!(collect_ids(plan).await, vec![2]);

        // A range filter is NOT a point lookup → falls through to the scan path.
        let plan = scanner()
            .filter_expr(col("id").gt(lit(2i32)))
            .create_plan()
            .await
            .unwrap();
        assert!(
            !format!("{}", displayable(plan.as_ref()).indent(true)).contains("OneShotStream"),
            "range filter must not route to the point-lookup node"
        );
        assert_eq!(count(plan).await, 3); // 3,4,5

        // Offset changes the semantics, so even a point-lookup-shaped filter
        // must bypass the direct lookup route and use the general scan path.
        let plan = scanner()
            .filter_expr(col("id").in_list(vec![lit(1i32), lit(3i32), lit(5i32)], false))
            .limit(None, Some(1))
            .unwrap()
            .create_plan()
            .await
            .unwrap();
        let disp = format!("{}", displayable(plan.as_ref()).indent(true));
        assert!(
            !disp.contains("OneShotStream"),
            "offset point-lookup filters must use the scan path: {disp}"
        );
        assert_eq!(collect_ids(plan).await, vec![3, 5]);
    }
}
