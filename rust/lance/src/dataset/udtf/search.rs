// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float16Array, Float32Array, Float64Array, UInt8Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::{Session, TableFunctionArgs, TableFunctionImpl, TableProvider};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{
    DFSchema, DataFusionError, ResolvedTableReference, Result, ScalarValue, TableReference,
};
use datafusion::datasource::provider_as_source;
use datafusion::execution::context::SessionState;
use datafusion::functions::core::expr_fn::coalesce;
use datafusion::functions_aggregate::expr_fn::sum;
use datafusion::functions_aggregate::min_max::{max_udaf, min_udaf};
use datafusion::functions_window::expr_fn::row_number;
use datafusion_expr::expr::WindowFunction;
use datafusion_expr::{
    Expr, ExprFunctionExt, ExprSchemable, LogicalPlan, LogicalPlanBuilder, TableType, Volatility,
    cast, col, lit, when,
};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::projection::ProjectionExec;
use lance_core::datatypes::{BlobHandling, OnMissing, Projection, format_field_path_minimal};
use lance_core::{ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, ROW_ID_FIELD};
use lance_datafusion::expr::safe_coerce_scalar;
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::parser::from_json;
use lance_index::vector::DIST_COL;
use serde::Deserialize;
use serde_json::Number;

use crate::datafusion::LanceTableProvider;
use crate::dataset::blob::public_blob_v2_binary_output_schema;
use crate::dataset::scanner::Scanner;
use crate::io::exec::AddRowAddrExec;
use crate::{DIST_FIELD, Dataset};

const RELEVANCE: &str = "_relevance_score";
const RANK: &str = "__hybrid_rank";
const CONTRIBUTION: &str = "__hybrid_contribution";
const MINIMUM: &str = "__hybrid_minimum";
const MAXIMUM: &str = "__hybrid_maximum";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorQuery {
    column: String,
    q: Vec<Number>,
    /// Optional logical vector index name for this vector search branch.
    index_name: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HybridOptions {
    vector_candidates: usize,
    fts_candidates: usize,
    limit: usize,
    fusion: Option<FusionMode>,
    rrf_k: Option<f64>,
    alpha: Option<f64>,
    filter: Option<String>,
    #[serde(default)]
    with_row_id: bool,
    /// Logical FTS index; vector selection is independent.
    index_name: Option<String>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FusionMode {
    Rrf,
    Weighted,
}

/// Resolved fusion parameters for one hybrid evaluation.
#[derive(Debug, Clone, Copy)]
enum Fusion {
    /// Reciprocal rank fusion with the given constant.
    Rrf { k: f64 },
    /// Min-max normalized scores weighted by `alpha` (vector) and
    /// `1 - alpha` (full-text).
    Weighted { alpha: f64 },
}

fn validate_count(function: &str, name: &str, value: usize) -> Result<()> {
    if value == 0 || i64::try_from(value).is_err() {
        return Err(DataFusionError::Plan(format!(
            "{function} {name} must be a positive i64 count, got {value}"
        )));
    }
    Ok(())
}

impl HybridOptions {
    fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("vector_candidates", self.vector_candidates),
            ("fts_candidates", self.fts_candidates),
            ("limit", self.limit),
        ] {
            validate_count("hybrid", name, value)?;
        }
        if let Some(value) = self.rrf_k
            && (!value.is_finite() || value <= 0.0)
        {
            return Err(DataFusionError::Plan(format!(
                "hybrid rrf_k must be finite and positive, got {value}"
            )));
        }
        // A NaN alpha fails the range comparison, so no separate finite check.
        if let Some(value) = self.alpha
            && !(0.0..=1.0).contains(&value)
        {
            return Err(DataFusionError::Plan(format!(
                "hybrid alpha must be in [0, 1], got {value}"
            )));
        }
        let weighted = matches!(self.fusion, Some(FusionMode::Weighted));
        if weighted && self.rrf_k.is_some() {
            return Err(DataFusionError::Plan(
                "hybrid rrf_k requires fusion \"rrf\", got fusion \"weighted\"".to_string(),
            ));
        }
        if !weighted && self.alpha.is_some() {
            return Err(DataFusionError::Plan(
                "hybrid alpha requires fusion \"weighted\"".to_string(),
            ));
        }
        Ok(())
    }

    fn fusion(&self) -> Fusion {
        match self.fusion {
            Some(FusionMode::Weighted) => Fusion::Weighted {
                alpha: self.alpha.unwrap_or(0.5),
            },
            _ => Fusion::Rrf {
                k: self.rrf_k.unwrap_or(60.0),
            },
        }
    }
}

impl VectorQuery {
    fn array(&self, schema: &lance_core::datatypes::Schema, function: &str) -> Result<ArrayRef> {
        let field = schema.field(&self.column).ok_or_else(|| {
            DataFusionError::Plan(format!(
                "{function} vector column {} does not exist",
                self.column
            ))
        })?;
        let dtype = field.data_type();
        let DataType::FixedSizeList(element, dimension) = &dtype else {
            return Err(DataFusionError::Plan(format!(
                "{function} vector column {} must be a single FixedSizeList vector, got {}",
                self.column, dtype
            )));
        };
        if *dimension <= 0 || self.q.len() != *dimension as usize {
            return Err(DataFusionError::Plan(format!(
                "{function} vector {} has {} values, expected {dimension}",
                self.column,
                self.q.len()
            )));
        }
        if element.data_type() == &DataType::UInt8 {
            let values = self.q.iter().map(|value| {
                value.as_u64().and_then(|v| u8::try_from(v).ok()).ok_or_else(|| {
                    DataFusionError::Plan(format!("{function} UInt8 vector value must be an integer in 0..=255, got {value}"))
                })
            }).collect::<Result<Vec<_>>>()?;
            return Ok(Arc::new(UInt8Array::from(values)));
        }
        let values = self
            .q
            .iter()
            .map(|value| {
                value.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
                    DataFusionError::Plan(format!(
                        "{function} vector value must be finite, got {value}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        match element.data_type() {
            DataType::Float64 => Ok(Arc::new(Float64Array::from(values))),
            DataType::Float32 => {
                let values = values
                    .into_iter()
                    .map(|value| {
                        let rounded = value as f32;
                        if rounded.is_finite() && (value == 0.0 || rounded != 0.0) {
                            Ok(rounded)
                        } else {
                            Err(DataFusionError::Plan(format!(
                                "{function} vector value {value} is not representable as Float32"
                            )))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(Float32Array::from(values)))
            }
            DataType::Float16 => {
                let values = values
                    .into_iter()
                    .map(|value| {
                        match safe_coerce_scalar(
                            &ScalarValue::Float64(Some(value)),
                            &DataType::Float16,
                        ) {
                            Some(ScalarValue::Float16(Some(value))) => Ok(value),
                            _ => Err(DataFusionError::Plan(format!(
                                "{function} vector value {value} is not representable as Float16"
                            ))),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(Float16Array::from(values)))
            }
            dtype => Err(DataFusionError::Plan(format!(
                "{function} vector values are not supported or representable as {dtype}"
            ))),
        }
    }
}

/// Independent vector and full-text retrieval, fused by rank or weighted score.
///
/// [`Dataset::sql`] registers this function for the selected dataset. Its first argument
/// names the SQL table (`dataset` by default). The SQL builder's scan settings apply
/// to retrieval and payload reads. Use [`HybridQueryUDTFBuilder`] with your own session.
///
/// SQL arguments are `(table_name, vector_json, fts_json, options_json)`.
/// The vector object contains `column`, a single numeric array `q`, and an
/// optional `index_name` selecting one logical vector index for the vector branch
/// (absent or null preserves unnamed selection).
/// Values must be finite and representable in the vector column's element type.
/// Float16 and Float32 values may round to the nearest representable value;
/// overflow and nonzero values that underflow to zero are rejected.
/// The FTS object uses the existing full-text query syntax. Options require positive
/// `vector_candidates`, `fts_candidates` and `limit`. `fusion` selects how the
/// candidate sets combine: `"rrf"` (the default) or `"weighted"`.
/// With `"rrf"`, each row's Float64 `_relevance_score` is the sum of
/// `1 / (rrf_k + rank)` over its appearances, with one-based ranks in each
/// independent candidate set; `rrf_k` defaults to 60 and requires `"rrf"`.
/// With `"weighted"`, each branch min-max normalizes its candidate values so the
/// best candidate maps to 1 and the worst to 0 — smaller distances and larger
/// full-text scores are better — or every candidate to 0.5 when all values in
/// the branch are equal. `_relevance_score` is then `alpha` times the vector
/// value plus `1 - alpha` times the full-text value, counting only the branches
/// a row appears in. `alpha` must be in [0, 1], defaults to 0.5 and requires
/// `"weighted"`. Normalization uses the finite values of each candidate set;
/// null and non-finite values contribute nothing. An `alpha` of 0 or 1 keeps
/// the zero-weighted branch's rows, which score 0 and can fill unused `limit` slots.
/// Optional `index_name` in `options_json` selects one logical FTS index for the
/// full-text branch; absent or null preserves unnamed selection. Vector index
/// selection is configured independently via `index_name` in `vector_json`.
/// Ties within the returned candidates are resolved by logical row ID.
/// Vector search inherits Scanner's index metric, or its column-type default
/// (Hamming for UInt8 and L2 otherwise) when no index is used.
///
/// `filter` is an optional deterministic SQL predicate on the dataset, applied
/// before both searches. Parsing this SQL option requires a DataFusion
/// [`SessionState`]; searches without it support any planning [`Session`].
/// Vector column paths use Scanner's field-path syntax, including quoted and
/// nested fields. Outer SQL WHERE and LIMIT apply after the intrinsic
/// top-k, and may return fewer rows. Use ORDER BY for presentation order.
/// `with_row_id` defaults to false. Branch distance and FTS scores are hidden.
/// Candidate filters use Scanner's default Blob descriptors. Winner payloads
/// use the SQL builder's Blob handling setting, or the default projection.
/// List-element full-text queries and multivectors are unsupported. Top-level
/// `_relevance_score`, `_score` and `_distance` business columns are unsupported
/// (the last two names are checked without regard to ASCII case).
///
/// Both searches and payload reads use the registered dataset snapshot. Fusion
/// uses DataFusion operators and the caller's runtime; only final winners need
/// output payload reads. Candidate budgets bound fusion state, not search-index
/// memory or the amount of data examined by a flat search.
/// Final payload reads use Scanner's version-dispatched reader and inherit the
/// dataset's read options. Output byte targets split batches after decode and
/// allow an oversized single row; they are not a peak-memory limit. Cancellation
/// drops modern row-batch tasks, while submitted I/O or blocking CPU work may drain.
///
/// ```
/// use std::sync::Arc;
/// use datafusion::prelude::SessionContext;
/// use lance::{Dataset, dataset::udtf::HybridQueryUDTFBuilder};
/// # async fn example(dataset: Arc<Dataset>) -> datafusion::error::Result<()> {
/// let ctx = SessionContext::new();
/// ctx.register_udtf("hybrid", Arc::new(HybridQueryUDTFBuilder::builder()
///     .register_table("documents", dataset).build()));
/// let result = ctx.sql(r#"SELECT text, _relevance_score FROM hybrid(
///     'documents', '{"column":"embedding","q":[0.1,0.2]}',
///     '{"match":{"column":"text","terms":"lakehouse"}}',
///     '{"vector_candidates":100,"fts_candidates":100,"limit":20}')
///     ORDER BY _relevance_score DESC"#).await?;
/// let batches = result.collect().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct HybridQueryUDTF {
    tables: SearchTables,
}

#[derive(Debug)]
enum SearchTables {
    Registered(HashMap<String, Arc<Dataset>>),
    DatasetSql(ResolvedTableReference, Arc<LanceTableProvider>),
}

impl HybridQueryUDTF {
    pub(in crate::dataset) fn for_dataset_sql(
        name: ResolvedTableReference,
        table: Arc<LanceTableProvider>,
    ) -> Self {
        Self {
            tables: SearchTables::DatasetSql(name, table),
        }
    }
}

/// Registers resolved dataset snapshots for a [`HybridQueryUDTF`].
#[derive(Debug, Default)]
pub struct HybridQueryUDTFBuilder {
    datasets: HashMap<String, Arc<Dataset>>,
}

impl HybridQueryUDTFBuilder {
    /// Start an empty registry. See [`HybridQueryUDTF`] for a SQL example.
    pub fn builder() -> Self {
        Self::default()
    }

    /// Register a snapshot by name, replacing any earlier registration of it.
    pub fn register_table(mut self, table_name: impl Into<String>, dataset: Arc<Dataset>) -> Self {
        self.datasets.insert(table_name.into(), dataset);
        self
    }

    /// Build the function for registration with a DataFusion session.
    pub fn build(self) -> HybridQueryUDTF {
        HybridQueryUDTF {
            tables: SearchTables::Registered(self.datasets),
        }
    }
}

/// Search one vector column of a registered dataset with
/// `vector_search(table_name, vector_json, options_json)`.
///
/// The vector object has the same `column`, `q`, and optional `index_name` fields
/// as [`HybridQueryUDTF`].
/// The output contains the dataset columns and a Float32 `_distance` column.
/// A top-level field named `_distance` (case insensitive) would conflict with it.
/// The options object requires a positive `limit` and accepts an optional
/// deterministic SQL `filter` and `with_row_id` (default false). The filter
/// restricts candidates **before** the nearest-neighbor search. An outer SQL
/// `WHERE` or `LIMIT` applies to the resulting hits. Order by `_distance` for
/// nearest first. Distance and index selection follow [`Scanner::nearest`].
/// Candidate filters see Blob descriptors even when the SQL builder requests
/// binary payloads.
///
/// [`Dataset::sql`] registers this function for the selected snapshot. To use
/// it in an independent DataFusion session, register the datasets explicitly:
///
/// ```
/// use std::sync::Arc;
/// use datafusion::prelude::SessionContext;
/// use lance::{Dataset, dataset::udtf::VectorQueryUDTFBuilder};
/// # async fn example(dataset: Arc<Dataset>) -> datafusion::error::Result<()> {
/// let ctx = SessionContext::new();
/// let search = VectorQueryUDTFBuilder::builder().register_table("docs", dataset).build();
/// ctx.register_udtf("vector_search", Arc::new(search));
/// let hits = ctx.sql(r#"SELECT id, _distance FROM vector_search(
///     'docs', '{"column":"embedding","q":[0.1,0.2]}',
///     '{"limit":10,"filter":"id > 0"}'
/// ) ORDER BY _distance"#).await?.collect().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct VectorQueryUDTF {
    tables: SearchTables,
}

impl VectorQueryUDTF {
    pub(in crate::dataset) fn for_dataset_sql(
        name: ResolvedTableReference,
        table: Arc<LanceTableProvider>,
    ) -> Self {
        Self {
            tables: SearchTables::DatasetSql(name, table),
        }
    }
}

/// Registers dataset snapshots for a [`VectorQueryUDTF`].
#[derive(Debug, Default)]
pub struct VectorQueryUDTFBuilder {
    datasets: HashMap<String, Arc<Dataset>>,
}

impl VectorQueryUDTFBuilder {
    /// Start an empty registry. See [`VectorQueryUDTF`] for a SQL example.
    pub fn builder() -> Self {
        Self::default()
    }

    /// Register a dataset snapshot by name, replacing any earlier registration.
    pub fn register_table(mut self, table_name: impl Into<String>, dataset: Arc<Dataset>) -> Self {
        self.datasets.insert(table_name.into(), dataset);
        self
    }

    /// Build the function for registration with a DataFusion session.
    pub fn build(self) -> VectorQueryUDTF {
        VectorQueryUDTF {
            tables: SearchTables::Registered(self.datasets),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorOptions {
    limit: usize,
    filter: Option<String>,
    #[serde(default)]
    with_row_id: bool,
}

impl TableFunctionImpl for VectorQueryUDTF {
    fn call_with_args(&self, args: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
        let [table, vector, options] = string_args(
            args.exprs(),
            "vector_search",
            ["table_name", "vector_json", "options_json"],
        )?;
        self.tables
            .provider(args.session(), table, vector, None, options)
    }
}

impl TableFunctionImpl for HybridQueryUDTF {
    fn call_with_args(&self, args: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
        let [table, vector, fts, options] = string_args(
            args.exprs(),
            "hybrid",
            ["table_name", "vector_json", "fts_json", "options_json"],
        )?;
        self.tables
            .provider(args.session(), table, vector, Some(fts), options)
    }
}

fn string_args<'a, const N: usize>(
    exprs: &'a [Expr],
    function: &str,
    names: [&str; N],
) -> Result<[&'a str; N]> {
    if exprs.len() != N {
        return Err(DataFusionError::Plan(format!(
            "{function} requires {}; got {} arguments",
            names.join(", "),
            exprs.len()
        )));
    }
    let mut strings = [""; N];
    for (i, expr) in exprs.iter().enumerate() {
        strings[i] = match expr {
            Expr::Literal(
                ScalarValue::Utf8(Some(value))
                | ScalarValue::LargeUtf8(Some(value))
                | ScalarValue::Utf8View(Some(value)),
                _,
            ) => value,
            _ => {
                return Err(DataFusionError::Plan(format!(
                    "{function} argument {} must be a non-null string literal",
                    i + 1
                )));
            }
        };
    }
    Ok(strings)
}

#[derive(Debug)]
enum Search {
    Vector(VectorOptions),
    Hybrid {
        fts_query: Box<FullTextSearchQuery>,
        options: HybridOptions,
    },
}

impl SearchTables {
    fn provider(
        &self,
        session: &dyn Session,
        name: &str,
        vector: &str,
        fts: Option<&str>,
        options: &str,
    ) -> Result<Arc<dyn TableProvider>> {
        let function = if fts.is_some() {
            "hybrid"
        } else {
            "vector_search"
        };
        let unregistered =
            || DataFusionError::Plan(format!("{function} table {name} is not registered"));
        let (dataset, sql_table) = match self {
            Self::Registered(tables) => (tables.get(name).ok_or_else(unregistered)?.clone(), None),
            Self::DatasetSql(registered, table) => {
                let catalog = &session.config_options().catalog;
                if TableReference::from(name)
                    .resolve(&catalog.default_catalog, &catalog.default_schema)
                    != *registered
                {
                    return Err(unregistered());
                }
                (table.dataset(), Some(table.clone()))
            }
        };
        let vector: VectorQuery = serde_json::from_str(vector)
            .map_err(|e| DataFusionError::Plan(format!("invalid {function} vector JSON: {e}")))?;
        let invalid_options =
            |e| DataFusionError::Plan(format!("invalid {function} options JSON: {e}"));
        let search = if let Some(fts) = fts {
            let options: HybridOptions = serde_json::from_str(options).map_err(invalid_options)?;
            options.validate()?;
            Search::Hybrid {
                fts_query: Box::new(FullTextSearchQuery::new_query(from_json(fts)?)),
                options,
            }
        } else {
            let options: VectorOptions = serde_json::from_str(options).map_err(invalid_options)?;
            validate_count(function, "limit", options.limit)?;
            Search::Vector(options)
        };
        let (filter, with_row_id, score) = match &search {
            Search::Vector(options) => (&options.filter, options.with_row_id, DIST_FIELD.clone()),
            Search::Hybrid { options, .. } => (
                &options.filter,
                options.with_row_id,
                Field::new(RELEVANCE, DataType::Float64, false),
            ),
        };
        let projection = sql_table.as_ref().map_or_else(
            || Projection::full(dataset.clone()),
            |table| table.dataset_projection(),
        );
        let projected = projection.to_bare_schema();
        let mut schema = Schema::from(&public_blob_v2_binary_output_schema(&projected));
        for field in schema.fields() {
            let name = field.name();
            if name.eq_ignore_ascii_case(DIST_COL)
                || (fts.is_some() && (name == RELEVANCE || name.eq_ignore_ascii_case("_score")))
            {
                return Err(DataFusionError::Plan(format!(
                    "{function} conflicts with top-level dataset field {name}"
                )));
            }
        }
        let query = vector.array(dataset.schema(), function)?;
        let filter = filter
            .as_deref()
            .map(|sql| parse_filter(session, &dataset, function, sql))
            .transpose()?;
        let mut fields = schema.fields().to_vec();
        fields.push(Arc::new(score));
        if with_row_id || projection.with_row_id {
            fields.push(Arc::new(ROW_ID_FIELD.clone()));
        }
        if projection.with_row_addr {
            fields.push(Arc::new(ROW_ADDR_FIELD.clone()));
        }
        schema = Schema::new_with_metadata(fields, schema.metadata().clone());
        Ok(Arc::new(SearchTableProvider {
            dataset,
            sql_table,
            blob_handling: projection.blob_handling,
            vector_column: vector.column,
            vector_index_name: vector.index_name,
            query,
            search,
            filter,
            schema: Arc::new(schema),
        }))
    }
}

fn parse_filter(
    session: &dyn Session,
    dataset: &Arc<Dataset>,
    function: &str,
    sql: &str,
) -> Result<Expr> {
    let state = session
        .as_any()
        .downcast_ref::<SessionState>()
        .ok_or_else(|| {
            DataFusionError::NotImplemented(format!(
                "{function} SQL filters require a DataFusion SessionState"
            ))
        })?;
    let predicate_schema = dataset.full_projection().to_bare_schema();
    let df_schema = DFSchema::try_from(Schema::from(&public_blob_v2_binary_output_schema(
        &predicate_schema,
    )))?;
    let expr = state.create_logical_expr(sql, &df_schema)?;
    expr.apply(|expr| {
        let allowed = match expr {
            Expr::Column(_)
            | Expr::Literal(_, _)
            | Expr::BinaryExpr(_)
            | Expr::Not(_)
            | Expr::IsNull(_)
            | Expr::IsNotNull(_)
            | Expr::IsTrue(_)
            | Expr::IsFalse(_)
            | Expr::IsNotTrue(_)
            | Expr::IsNotFalse(_)
            | Expr::IsUnknown(_)
            | Expr::IsNotUnknown(_)
            | Expr::Negative(_)
            | Expr::Between(_)
            | Expr::Case(_)
            | Expr::Cast(_)
            | Expr::TryCast(_)
            | Expr::InList(_)
            | Expr::Like(_)
            | Expr::SimilarTo(_) => true,
            Expr::ScalarFunction(function) => {
                function.func.signature().volatility == Volatility::Immutable
            }
            _ => false,
        };
        if !allowed {
            return Err(DataFusionError::Plan(format!(
                "{function} filter requires deterministic scalar expressions, got {expr}"
            )));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if expr.get_type(&df_schema)? != DataType::Boolean {
        return Err(DataFusionError::Plan(format!(
            "{function} filter must be Boolean"
        )));
    }
    Ok(expr)
}

#[derive(Debug)]
pub(in crate::dataset) struct SearchTableProvider {
    dataset: Arc<Dataset>,
    sql_table: Option<Arc<LanceTableProvider>>,
    blob_handling: BlobHandling,
    vector_column: String,
    vector_index_name: Option<String>,
    query: ArrayRef,
    search: Search,
    filter: Option<Expr>,
    schema: SchemaRef,
}

impl SearchTableProvider {
    pub(in crate::dataset) fn reads_from(&self, table: &Arc<LanceTableProvider>) -> bool {
        self.sql_table
            .as_ref()
            .is_some_and(|source| Arc::ptr_eq(source, table))
    }

    fn scanner(&self) -> Scanner {
        self.sql_table
            .as_ref()
            .map_or_else(|| self.dataset.scan(), |source| source.dataset_scanner())
    }

    // Candidate filters use the default Blob descriptors. Keep payload reads
    // separate so that the SQL builder may request binary output for the same column.
    async fn search_plan(&self, state: &dyn Session) -> Result<Arc<dyn ExecutionPlan>> {
        let mut vector = self.scanner();
        let k = match &self.search {
            Search::Vector(options) => options.limit,
            Search::Hybrid { options, .. } => options.vector_candidates,
        };
        vector.nearest(&self.vector_column, self.query.as_ref(), k)?;
        if let Some(index_name) = &self.vector_index_name {
            vector.with_vector_index_name(index_name)?;
        }
        vector.disable_scoring_autoprojection().prefilter(true);
        if let Some(filter) = &self.filter {
            vector.filter_expr(filter.clone());
        }
        vector.project(&[ROW_ID, DIST_COL])?;
        let vector = vector.create_plan_with_session(state).await?;
        let Search::Hybrid { fts_query, options } = &self.search else {
            return Ok(vector);
        };

        let mut fts = self.scanner();
        if let Some(index_name) = &options.index_name {
            fts.with_fts_index_name(index_name)?;
        }
        let query = fts.resolve_full_text_search_query(fts_query).await?;
        if fts
            .fts_document_granularity(&query.query)?
            .is_list_element()
        {
            return Err(DataFusionError::Plan(
                "hybrid requires row-level FTS; ListElement queries are unsupported".to_string(),
            ));
        }
        fts.full_text_search(query)?;
        fts.disable_scoring_autoprojection().prefilter(true);
        fts.project(&[ROW_ID, "_score"])?;
        fts.limit(Some(options.fts_candidates as i64), None)?;
        if let Some(filter) = &self.filter {
            fts.filter_expr(filter.clone());
        }
        let fts = fts.create_plan_with_session(state).await?;
        let logical = fuse_candidates(vector, fts, options.fusion(), options.limit)?;
        state.create_physical_plan(&logical).await
    }
}

#[async_trait]
impl TableProvider for SearchTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Outer SQL filters and limit hints apply after the intrinsic top-k.
        let mut plan = self.search_plan(state).await?;
        let hit_schema = plan.schema();
        let indices = projection
            .cloned()
            .unwrap_or_else(|| (0..self.schema.fields().len()).collect());
        let projected_schema = self.schema.project(&indices)?;
        let mut payload =
            Projection::empty(self.dataset.clone()).with_blob_handling(self.blob_handling.clone());
        for &index in &indices {
            let name = self.schema.field(index).name();
            if name == ROW_ADDR {
                payload = payload.with_row_addr();
            } else if hit_schema.column_with_name(name).is_none() {
                payload =
                    payload.union_column(format_field_path_minimal(&[name]), OnMissing::Error)?;
            }
        }
        if payload.with_row_addr
            && self
                .dataset
                .manifest()
                .data_storage_format
                .lance_file_format()
                == ConcreteFileVersion::V1
        {
            // Legacy take carries existing addresses. Resolve them once for the
            // hits before taking any payload fields.
            plan = Arc::new(AddRowAddrExec::try_new(plan, self.dataset.clone(), 0)?);
        }
        plan = self.scanner().take(plan, payload)?;
        let expressions = indices
            .iter()
            .map(|&index| {
                let name = self.schema.field(index).name();
                Ok((
                    Arc::new(Column::new_with_schema(name, plan.schema().as_ref())?) as _,
                    name.clone(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(ProjectionExec::try_new_with_schema_metadata(
            expressions,
            plan,
            &projected_schema,
        )?))
    }
}

fn fuse_candidates(
    vector: Arc<dyn ExecutionPlan>,
    fts: Arc<dyn ExecutionPlan>,
    fusion: Fusion,
    limit: usize,
) -> Result<LogicalPlan> {
    contributions(vector, DIST_COL, true, fusion)?
        .union(contributions(fts, "_score", false, fusion)?.build()?)?
        .aggregate(
            vec![col(ROW_ID)],
            vec![sum(col(CONTRIBUTION)).alias(CONTRIBUTION)],
        )?
        .project(vec![
            col(ROW_ID),
            coalesce(vec![col(CONTRIBUTION), lit(0.0_f64)]).alias(RELEVANCE),
        ])?
        .sort(vec![
            col(RELEVANCE).sort(false, false),
            col(ROW_ID).sort(true, false),
        ])?
        .limit(0, Some(limit))?
        .build()
}

// A logical leaf lets the caller's planner enforce global window/aggregate
// distribution while preserving Scanner's snapshot and search coverage plan.
#[derive(Debug)]
struct CandidatePlan(Arc<dyn ExecutionPlan>);

#[async_trait]
impl TableProvider for CandidatePlan {
    fn schema(&self) -> SchemaRef {
        self.0.schema()
    }
    fn table_type(&self) -> TableType {
        TableType::Temporary
    }
    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match projection {
            None => Ok(self.0.clone()),
            Some(indices) => {
                let expressions = indices
                    .iter()
                    .map(|&index| {
                        let name = self.0.schema().field(index).name().clone();
                        (Arc::new(Column::new(&name, index)) as _, name)
                    })
                    .collect::<Vec<_>>();
                Ok(Arc::new(ProjectionExec::try_new(
                    expressions,
                    self.0.clone(),
                )?))
            }
        }
    }
}

/// True when `expr` is a finite floating-point value: NaN fails both
/// comparisons and each infinity fails one of them. Nulls yield null, which
/// conditional expressions treat as false.
fn finite_value(expr: Expr) -> Expr {
    let value = cast(expr, DataType::Float64);
    value
        .clone()
        .lt(lit(f64::INFINITY))
        .and(value.gt(lit(f64::NEG_INFINITY)))
}

fn contributions(
    plan: Arc<dyn ExecutionPlan>,
    metric: &str,
    ascending: bool,
    fusion: Fusion,
) -> Result<LogicalPlanBuilder> {
    let scan = LogicalPlanBuilder::scan(
        "candidates",
        provider_as_source(Arc::new(CandidatePlan(plan))),
        None,
    )?;
    match fusion {
        Fusion::Rrf { k } => {
            let rank = row_number()
                .order_by(vec![
                    col(metric).sort(ascending, false),
                    col(ROW_ID).sort(true, false),
                ])
                .build()?
                .alias(RANK);
            scan.window(vec![rank])?.project(vec![
                col(ROW_ID),
                (lit(1.0_f64) / (lit(k) + cast(col(RANK), DataType::Float64))).alias(CONTRIBUTION),
            ])
        }
        Fusion::Weighted { alpha } => {
            // The vector branch sorts ascending and weights by alpha; the
            // full-text branch sorts descending and weights by 1 - alpha.
            let weight = if ascending { alpha } else { 1.0 - alpha };
            // Normalization bounds skip null and non-finite values, such as
            // the NaN cosine distance of a zero-norm vector.
            let finite = when(finite_value(col(metric)), col(metric)).end()?;
            let minimum = Expr::WindowFunction(Box::new(WindowFunction::new(
                min_udaf(),
                vec![finite.clone()],
            )))
            .alias(MINIMUM);
            let maximum =
                Expr::WindowFunction(Box::new(WindowFunction::new(max_udaf(), vec![finite])))
                    .alias(MAXIMUM);
            let scan = scan.window(vec![minimum, maximum])?;
            let metric64 = cast(col(metric), DataType::Float64);
            let minimum64 = cast(col(MINIMUM), DataType::Float64);
            let maximum64 = cast(col(MAXIMUM), DataType::Float64);
            // Smaller is better for ascending metrics, so their best value is
            // the minimum; larger is better for descending ones. Normalization
            // maps the best candidate to 1 and the worst to 0, or every
            // candidate to 0.5 when all finite values in the branch are equal.
            // Null and non-finite candidates contribute nothing to their
            // branch, the same outcome as a missing branch candidate.
            let (worst, best) = if ascending {
                (maximum64.clone(), minimum64.clone())
            } else {
                (minimum64.clone(), maximum64.clone())
            };
            let normalized = when(
                finite_value(col(metric)).is_not_true(),
                lit(ScalarValue::Float64(None)),
            )
            .when(maximum64.eq(minimum64), lit(0.5_f64))
            .otherwise((metric64 - worst.clone()) / (best - worst))?;
            scan.project(vec![
                col(ROW_ID),
                (lit(weight) * normalized).alias(CONTRIBUTION),
            ])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float16Type, Float64Type, UInt8Type, UInt64Type};
    use arrow_array::{RecordBatch, UInt64Array};
    use datafusion::execution::TaskContext;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion_physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion_physical_plan::{SendableRecordBatchStream, collect};
    use futures::stream;
    use rstest::rstest;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::sync::Notify;

    struct LiveStream(Arc<AtomicUsize>);

    impl Drop for LiveStream {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct CandidateSource {
        schema: SchemaRef,
        batch: RecordBatch,
        live: Arc<AtomicUsize>,
        pending: bool,
        failure: Option<Arc<Notify>>,
    }

    impl PartitionStream for CandidateSource {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
            self.live.fetch_add(1, Ordering::SeqCst);
            let state = (
                Some(self.batch.clone()),
                LiveStream(self.live.clone()),
                self.pending,
                self.failure.clone(),
            );
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                stream::unfold(state, |(batch, guard, pending, failure)| async move {
                    if let Some(batch) = batch {
                        return Some((Ok(batch), (None, guard, pending, failure)));
                    }
                    if let Some(failure) = failure {
                        failure.notified().await;
                        return Some((
                            Err(DataFusionError::Execution(
                                "candidate branch failed".to_string(),
                            )),
                            (None, guard, true, None),
                        ));
                    }
                    if pending {
                        std::future::pending::<()>().await;
                    }
                    None
                }),
            ))
        }
    }

    fn candidate_exec(
        metric: &str,
        rows: Vec<(u64, Option<f32>)>,
        live: Arc<AtomicUsize>,
        pending: bool,
        failure: Option<Arc<Notify>>,
    ) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            ROW_ID_FIELD.clone(),
            Field::new(metric, DataType::Float32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(
                    rows.iter().map(|(row, _)| *row).collect::<Vec<_>>(),
                )),
                Arc::new(Float32Array::from(
                    rows.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let partition = Arc::new(CandidateSource {
            schema: schema.clone(),
            batch,
            live,
            pending,
            failure,
        });
        Arc::new(
            StreamingTableExec::try_new(schema, vec![partition], None, [], false, None).unwrap(),
        )
    }

    fn candidate_source(
        metric: &str,
        live: Arc<AtomicUsize>,
        pending: bool,
        failure: Option<Arc<Notify>>,
    ) -> Arc<dyn ExecutionPlan> {
        let rows = (0..32)
            .rev()
            .zip(0..32)
            .map(|(row, value)| (row as u64, Some(value as f32)))
            .collect();
        candidate_exec(metric, rows, live, pending, failure)
    }

    fn candidate_rows(metric: &str, rows: Vec<(u64, Option<f32>)>) -> Arc<dyn ExecutionPlan> {
        candidate_exec(metric, rows, Arc::new(AtomicUsize::new(0)), false, None)
    }

    #[rstest]
    #[case::rrf(Fusion::Rrf { k: 60.0 })]
    #[case::weighted(Fusion::Weighted { alpha: 0.5 })]
    #[tokio::test]
    async fn fusion_charges_caller_memory_pool(#[case] fusion: Fusion) {
        let pool = Arc::new(GreedyMemoryPool::new(1));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build()
            .unwrap();
        let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), Arc::new(runtime));
        let live = Arc::new(AtomicUsize::new(0));
        let logical = fuse_candidates(
            candidate_source("_distance", live.clone(), false, None),
            candidate_source("_score", live.clone(), false, None),
            fusion,
            10,
        )
        .unwrap();
        let plan = ctx.state().create_physical_plan(&logical).await.unwrap();
        // These leaves do not reserve memory: the failure must come from fusion.
        let error = collect(plan, ctx.task_ctx()).await.unwrap_err();
        assert!(
            matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)),
            "{error}"
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            while live.load(Ordering::SeqCst) != 0 || pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    // Null and non-finite candidates contribute nothing but keep their rows.
    #[rstest]
    // Finite vector distances are {0, 1}: row 0 normalizes to 1 and row 1 to 0.
    // Finite full-text scores are {10, 20}: row 2 keeps its 0.5 contribution
    // even though its vector distance is NaN. Row 4 is null in both branches.
    #[case::mixed(
        vec![
            (0, Some(0.0)),
            (1, Some(1.0)),
            (2, Some(f32::NAN)),
            (3, Some(f32::INFINITY)),
            (4, None),
        ],
        vec![(1, Some(10.0)), (2, Some(20.0)), (4, None)],
        vec![0, 2, 1, 3, 4],
        vec![0.5, 0.5, 0.0, 0.0, 0.0]
    )]
    // The vector branch has no finite value, so its bounds are null and every
    // vector candidate contributes nothing.
    #[case::no_finite_branch(
        vec![(0, Some(f32::NAN)), (1, None)],
        vec![(0, Some(1.0)), (1, Some(2.0))],
        vec![1, 0],
        vec![0.5, 0.0]
    )]
    #[tokio::test]
    async fn fusion_weighted_skips_null_and_non_finite_candidates(
        #[case] vector: Vec<(u64, Option<f32>)>,
        #[case] fts: Vec<(u64, Option<f32>)>,
        #[case] expected_rows: Vec<u64>,
        #[case] expected_relevance: Vec<f64>,
    ) {
        let ctx = SessionContext::new();
        let logical = fuse_candidates(
            candidate_rows("_distance", vector),
            candidate_rows("_score", fts),
            Fusion::Weighted { alpha: 0.5 },
            8,
        )
        .unwrap();
        let plan = ctx.state().create_physical_plan(&logical).await.unwrap();
        let schema = plan.schema();
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        let batch = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
        assert_eq!(
            batch[ROW_ID].as_primitive::<UInt64Type>().values(),
            expected_rows.as_slice()
        );
        assert_eq!(
            batch[RELEVANCE].as_primitive::<Float64Type>().values(),
            expected_relevance.as_slice()
        );
    }

    #[rstest]
    #[case::cancellation(false)]
    #[case::branch_error(true)]
    #[tokio::test]
    async fn fusion_releases_both_branches(#[case] fail: bool) {
        let pool = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build()
            .unwrap();
        let ctx = SessionContext::new_with_config_rt(
            SessionConfig::new().with_target_partitions(2),
            Arc::new(runtime),
        );
        let live = Arc::new(AtomicUsize::new(0));
        let failure = Arc::new(Notify::new());
        let logical = fuse_candidates(
            candidate_source("_distance", live.clone(), true, Some(failure.clone())),
            candidate_source("_score", live.clone(), true, None),
            Fusion::Rrf { k: 60.0 },
            10,
        )
        .unwrap();
        let plan = ctx.state().create_physical_plan(&logical).await.unwrap();
        let mut result = Box::pin(collect(plan, ctx.task_ctx()));
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                tokio::select! {
                    result = &mut result => panic!("branches finished early: {result:?}"),
                    _ = tokio::task::yield_now() => {
                        if live.load(Ordering::SeqCst) == 2 && pool.reserved() > 0 {
                            break;
                        }
                    }
                }
            }
        })
        .await
        .unwrap();
        if fail {
            failure.notify_one();
            let error = tokio::time::timeout(Duration::from_secs(1), &mut result)
                .await
                .unwrap()
                .unwrap_err();
            assert!(
                error.to_string().contains("candidate branch failed"),
                "{error}"
            );
        }
        drop(result);
        tokio::time::timeout(Duration::from_secs(1), async {
            while live.load(Ordering::SeqCst) != 0 || pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    fn vector_schema(dtype: DataType) -> lance_core::datatypes::Schema {
        lance_core::datatypes::Schema::try_from(&Schema::new(vec![Field::new(
            "v",
            DataType::FixedSizeList(Arc::new(Field::new("item", dtype, true)), 2),
            false,
        )]))
        .unwrap()
    }

    #[rstest]
    #[case::f16(DataType::Float16)]
    #[case::f32(DataType::Float32)]
    #[case::f64(DataType::Float64)]
    #[case::u8(DataType::UInt8)]
    fn preserves_vector_representation(#[case] dtype: DataType) {
        let query: VectorQuery = serde_json::from_str(r#"{"column":"v","q":[1,2]}"#).unwrap();
        let values = query
            .array(&vector_schema(dtype.clone()), "hybrid")
            .unwrap();
        assert_eq!(values.data_type(), &dtype);
        assert_eq!(values.len(), 2);
    }

    #[test]
    fn preserves_double_precision_and_unsigned_bytes() {
        let query: VectorQuery =
            serde_json::from_str(r#"{"column":"v","q":[1.0000000000001,2]}"#).unwrap();
        assert_eq!(
            query
                .array(&vector_schema(DataType::Float64), "hybrid")
                .unwrap()
                .as_primitive::<Float64Type>()
                .value(0),
            1.0000000000001
        );
        let query: VectorQuery = serde_json::from_str(r#"{"column":"v","q":[0,255]}"#).unwrap();
        assert_eq!(
            query
                .array(&vector_schema(DataType::UInt8), "hybrid")
                .unwrap()
                .as_primitive::<UInt8Type>()
                .values(),
            &[0, 255]
        );
    }

    #[test]
    fn rounds_single_precision_without_losing_nonzero_values() {
        let query: VectorQuery =
            serde_json::from_str(r#"{"column":"v","q":[1.00000006,1e-45]}"#).unwrap();
        let values = query
            .array(&vector_schema(DataType::Float32), "hybrid")
            .unwrap();
        let values = values.as_primitive::<arrow_array::types::Float32Type>();
        assert_eq!(values.value(0).to_bits(), 1.0_f32.to_bits() + 1);
        assert_eq!(values.value(1).to_bits(), 1);
        let query: VectorQuery = serde_json::from_str(r#"{"column":"v","q":[0,-0.0]}"#).unwrap();
        let values = query
            .array(&vector_schema(DataType::Float32), "hybrid")
            .unwrap();
        let values = values.as_primitive::<arrow_array::types::Float32Type>();
        assert_eq!(values.value(0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(values.value(1).to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn rounds_half_precision_without_double_rounding() {
        let query: VectorQuery =
            serde_json::from_str(r#"{"column":"v","q":[1.0004882812500002,1.00048828125]}"#)
                .unwrap();
        let values = query
            .array(&vector_schema(DataType::Float16), "hybrid")
            .unwrap();
        let values = values.as_primitive::<Float16Type>();
        assert_eq!(values.value(0).to_bits(), 0x3c01);
        assert_eq!(values.value(1).to_bits(), 0x3c00);
        let query: VectorQuery = serde_json::from_str(r#"{"column":"v","q":[1e-100,0]}"#).unwrap();
        let error = query
            .array(&vector_schema(DataType::Float16), "hybrid")
            .unwrap_err();
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert!(error.to_string().contains("not representable as Float16"));
    }

    #[rstest]
    #[case::fraction("1.5")]
    #[case::negative("-1")]
    #[case::overflow("256")]
    fn rejects_lossy_byte_conversion(#[case] value: &str) {
        let query: VectorQuery =
            serde_json::from_str(&format!(r#"{{"column":"v","q":[{value},0]}}"#)).unwrap();
        let error = query
            .array(&vector_schema(DataType::UInt8), "hybrid")
            .unwrap_err();
        assert!(matches!(error, DataFusionError::Plan(_)));
        assert!(error.to_string().contains("integer in 0..=255"));
    }
}
