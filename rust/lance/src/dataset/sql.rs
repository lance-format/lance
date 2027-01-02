// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::Dataset;
use crate::datafusion::LanceTableProvider;
use crate::dataset::scanner::validate_batch_size;
use crate::dataset::udtf::{HybridQueryUDTF, VectorQueryUDTF, search::SearchTableProvider};
use crate::dataset::utils::to_logical_stream;
use crate::io::exec::WidenDictionaryKeys;
use arrow_array::RecordBatch;
use datafusion::common::{
    DataFusionError, ParamValues, TableReference,
    tree_node::{TreeNode, TreeNodeRecursion},
};
use datafusion::dataframe::DataFrame;
use datafusion::datasource::{MemTable, TableProvider, source_as_provider};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SendableRecordBatchStream, SessionStateBuilder};
use datafusion::logical_expr::{
    Expr as LogicalExpr, LogicalPlan,
    logical_plan::{Projection, TableScan, TableScanBuilder},
};
use datafusion::optimizer::Optimizer;
use datafusion::physical_plan::execute_stream;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion::sql::{
    parser::Statement as DFStatement,
    planner::{IdentNormalizer, object_name_to_table_reference},
    sqlparser::ast::{
        ExcludeSelectItem, Expr, GroupByExpr, Ident, JoinOperator, ObjectName, ObjectNamePart,
        Query, Select, SelectItem, SelectItemQualifiedWildcardKind, SetExpr, Statement, TableAlias,
        TableFactor, TableWithJoins, VisitMut, VisitorMut, WildcardAdditionalOptions,
    },
};
use futures::TryStreamExt;
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_core::{ROW_ADDR, ROW_ID, datatypes::BlobHandling};
use lance_datafusion::simplify_expressions::replace_simplify_expressions_rule;
use lance_datafusion::udf::register_functions;
use std::{convert::Infallible, ops::ControlFlow, sync::Arc};

/// A SQL builder to prepare options for running SQL queries against a Lance dataset.
#[derive(Clone, Debug)]
pub struct SqlQueryBuilder {
    /// The dataset to run the SQL query
    pub(crate) dataset: Arc<Dataset>,

    /// The SQL query to run
    pub(crate) sql: String,

    /// the name of the table to register in the datafusion context
    pub(crate) table_name: String,

    /// If true, the query result will include the internal row id
    pub(crate) with_row_id: bool,

    /// If true, the query result will include the internal row address
    pub(crate) with_row_addr: bool,

    /// Override how blob columns are materialized for this query.
    pub(crate) blob_handling: Option<BlobHandling>,

    /// Additional tables to register in the DataFusion context before running the query (name to provider).
    /// This lets a `Dataset.sql` query join a caller-supplied relation, such as an in-memory `MemTable` (for
    /// example a ranked id set to semi-join), another Lance dataset (`LanceTableProvider`), or a custom
    /// `TableProvider`.
    pub(crate) extra_tables: Vec<(String, Arc<dyn TableProvider>)>,
    /// Override the maximum number of rows in each scan batch.
    pub(crate) batch_size: Option<usize>,

    /// Override the approximate maximum bytes in each scan batch.
    pub(crate) batch_size_bytes: Option<u64>,

    /// Values to bind to SQL placeholders, or None to leave them unbound.
    pub(crate) parameters: Option<Arc<ParamValues>>,
}

impl SqlQueryBuilder {
    pub fn new(dataset: Dataset, sql: &str) -> Self {
        Self {
            dataset: Arc::new(dataset),
            sql: sql.to_string(),
            table_name: "dataset".to_string(),
            with_row_id: false,
            with_row_addr: false,
            blob_handling: None,
            extra_tables: Vec::new(),
            batch_size: None,
            batch_size_bytes: None,
            parameters: None,
        }
    }

    /// Register an additional table named `name` in the query's DataFusion context, joinable alongside the
    /// dataset. Accepts any `TableProvider`, such as a `MemTable` (an in-memory Arrow relation), another Lance
    /// dataset's `LanceTableProvider`, or a view.
    ///
    /// `name` is parsed as a SQL identifier, so an unquoted name is lowercased (`IDs` registers the table
    /// `ids`) while a quoted one keeps its case (`"IDs"` registers the table `IDs`). May be called more than
    /// once; if two names resolve to the same table, the later registration wins. Registering a name that
    /// resolves to the query's own [`Self::table_name`] would hide the dataset, so [`Self::build`] rejects it
    /// with an invalid-input error.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use tokio::runtime::Runtime;
    /// # use arrow_array::{RecordBatch, RecordBatchIterator, Int32Array};
    /// # use arrow_schema::{Schema, Field, DataType};
    /// # use datafusion::datasource::MemTable;
    /// # use lance::dataset::{WriteParams, Dataset};
    /// #
    /// # let rt = Runtime::new().unwrap();
    /// # rt.block_on(async {
    /// # let test_dir = tempfile::tempdir().unwrap();
    /// # let uri = test_dir.path().to_str().unwrap().to_string();
    /// # let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    /// # let batch = RecordBatch::try_new(
    /// #     schema.clone(),
    /// #     vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    /// # ).unwrap();
    /// # let reader = RecordBatchIterator::new(vec![batch.clone()].into_iter().map(Ok), schema.clone());
    /// # let dataset = Dataset::write(reader, &uri, Some(WriteParams::default())).await.unwrap();
    /// #
    /// // Register any `TableProvider` (here a `MemTable`) and join it in the query.
    /// let ids = Arc::new(MemTable::try_new(schema.clone(), vec![vec![batch]]).unwrap());
    /// let batches = dataset
    ///     .sql("SELECT id FROM data WHERE id IN (SELECT id FROM ids)")
    ///     .table_name("data")
    ///     .register_table("ids", ids)
    ///     .build()
    ///     .await?
    ///     .into_batch_records()
    ///     .await?;
    /// # assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    /// # Ok::<(), lance_core::Error>(())
    /// # }).unwrap();
    /// ```
    pub fn register_table(mut self, name: &str, provider: Arc<dyn TableProvider>) -> Self {
        self.extra_tables.push((name.to_string(), provider));
        self
    }

    /// Convenience over [`Self::register_table`] that wraps in-memory Arrow `batches` in a `MemTable`. `batches`
    /// must be non-empty (the schema is derived from the first batch); for an empty relation, build a `MemTable`
    /// yourself and pass it to [`Self::register_table`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use tokio::runtime::Runtime;
    /// # use arrow_array::{RecordBatch, RecordBatchIterator, Int32Array};
    /// # use arrow_schema::{Schema, Field, DataType};
    /// # use lance::dataset::{WriteParams, Dataset};
    /// #
    /// # let rt = Runtime::new().unwrap();
    /// # rt.block_on(async {
    /// # let test_dir = tempfile::tempdir().unwrap();
    /// # let uri = test_dir.path().to_str().unwrap().to_string();
    /// # let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    /// # let batch = RecordBatch::try_new(
    /// #     schema.clone(),
    /// #     vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
    /// # ).unwrap();
    /// # let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    /// # let dataset = Dataset::write(reader, &uri, Some(WriteParams::default())).await.unwrap();
    /// #
    /// // A caller-supplied relation to semi-join against the dataset.
    /// let ids = RecordBatch::try_new(
    ///     Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)])),
    ///     vec![Arc::new(Int32Array::from(vec![2, 3]))],
    /// ).unwrap();
    /// let batches = dataset
    ///     .sql("SELECT id FROM data WHERE id IN (SELECT id FROM ids)")
    ///     .table_name("data")
    ///     .register_arrow("ids", vec![ids])?
    ///     .build()
    ///     .await?
    ///     .into_batch_records()
    ///     .await?;
    /// # assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    /// # Ok::<(), lance_core::Error>(())
    /// # }).unwrap();
    /// ```
    pub fn register_arrow(self, name: &str, batches: Vec<RecordBatch>) -> lance_core::Result<Self> {
        let n_batches = batches.len();
        let schema = batches.first().map(|b| b.schema()).ok_or_else(|| {
            lance_core::Error::invalid_input(format!(
                "register_arrow for table '{name}' requires a non-empty relation to derive a schema \
                 (received {n_batches} batches); use register_table with a MemTable for an empty relation"
            ))
        })?;
        // Arrow panics on a dictionary with more entries than its keys address when the
        // query filters, sorts or joins the rows.
        let batches = batches.into_iter().map(trim_batch_dictionaries).collect();
        Ok(self.register_table(name, Arc::new(MemTable::try_new(schema, vec![batches])?)))
    }

    /// The table name to register in the datafusion context.
    /// This is used to specify a "table name" for the dataset.
    /// So that you can run SQL queries against it.
    /// If not set, the default table name is "dataset".
    pub fn table_name(mut self, table_name: &str) -> Self {
        self.table_name = table_name.to_string();
        self
    }

    /// Specify if the query result should include the internal row id.
    /// If true, the query result will include an additional column named "_rowid".
    ///
    /// The column is appended only when output rows map one-to-one to dataset
    /// rows. For other queries (DISTINCT, GROUP BY, aggregates, ...) it is not
    /// appended, but can still be referenced explicitly in the SQL text.
    pub fn with_row_id(mut self, row_id: bool) -> Self {
        self.with_row_id = row_id;
        self
    }

    /// Specify if the query result should include the internal row address.
    /// If true, the query result will include an additional column named "_rowaddr".
    ///
    /// The column is appended only when output rows map one-to-one to dataset
    /// rows. For other queries (DISTINCT, GROUP BY, aggregates, ...) it is not
    /// appended, but can still be referenced explicitly in the SQL text.
    pub fn with_row_addr(mut self, row_addr: bool) -> Self {
        self.with_row_addr = row_addr;
        self
    }

    /// Override how blob columns are materialized for this query.
    ///
    /// When unset, the underlying dataset scan uses its default
    /// [`BlobHandling::BlobsDescriptions`] policy.
    pub fn blob_handling(mut self, blob_handling: BlobHandling) -> Self {
        self.blob_handling = Some(blob_handling);
        self
    }

    /// Set the maximum number of rows produced by each query batch.
    ///
    /// The batch size must be between 1 and [`u32::MAX`], inclusive.
    ///
    /// When [`Self::batch_size_bytes`] is also set, both limits apply and the
    /// one reached first determines the scan batch size.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Set the approximate maximum number of bytes produced by each scan batch.
    ///
    /// When [`Self::batch_size`] is also set, both limits apply and the one
    /// reached first determines the scan batch size.
    pub fn batch_size_bytes(mut self, batch_size_bytes: u64) -> Self {
        self.batch_size_bytes = Some(batch_size_bytes);
        self
    }

    /// Bind values to SQL placeholders before query optimization and execution.
    ///
    /// A vector binds positional placeholders (`$1`, `$2`, ...). A map binds
    /// named placeholders (`$name`), with keys that omit the `$` prefix.
    /// Calling this again replaces the previous bindings.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use datafusion::common::ScalarValue;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let query = dataset.sql("SELECT * FROM dataset WHERE id = $1")
    ///     .with_parameters(vec![ScalarValue::from(42i64)])
    ///     .build().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_parameters(mut self, parameters: impl Into<ParamValues>) -> Self {
        self.parameters = Some(Arc::new(parameters.into()));
        self
    }

    pub async fn build(self) -> lance_core::Result<SqlQuery> {
        if let Some(batch_size) = self.batch_size {
            validate_batch_size(batch_size)?;
        }

        let session_config = if let Some(batch_size) = self.batch_size {
            SessionConfig::new().with_batch_size(batch_size)
        } else {
            SessionConfig::new()
        };
        let state = SessionStateBuilder::new()
            .with_config(session_config)
            .with_runtime_env(Arc::new(RuntimeEnv::default()))
            .with_default_features()
            .with_optimizer_rules(replace_simplify_expressions_rule(Optimizer::new().rules))
            .with_physical_optimizer_rule(Arc::new(WidenDictionaryKeys))
            .build();
        let ctx = SessionContext::new_with_state(state);
        let columns = [(self.with_row_id, ROW_ID), (self.with_row_addr, ROW_ADDR)];
        // DataFusion parses a table name as a SQL identifier, lowercasing the unquoted parts, and
        // resolves it to a catalog.schema.table slot. Resolve names the same way here so the
        // duplicate detection below keys on the identifier DataFusion will actually register.
        let config = ctx.copied_config();
        let catalog_options = &config.options().catalog;
        let resolve = |name: &str| {
            TableReference::from(name).resolve(
                &catalog_options.default_catalog,
                &catalog_options.default_schema,
            )
        };
        let dataset_table = resolve(&self.table_name);
        let make_provider = |row_id, row_addr| {
            let mut provider = LanceTableProvider::new(self.dataset.clone(), row_id, row_addr);
            if let Some(blob_handling) = self.blob_handling.clone() {
                provider = provider.with_blob_handling(blob_handling);
            }
            if let Some(batch_size) = self.batch_size {
                provider = provider.with_batch_size(batch_size);
            }
            if let Some(batch_size_bytes) = self.batch_size_bytes {
                provider = provider.with_batch_size_bytes(batch_size_bytes);
            }
            Arc::new(provider)
        };
        let register_dataset = |provider: &Arc<LanceTableProvider>| {
            ctx.register_table(self.table_name.as_str(), provider.clone())?;
            ctx.register_udtf(
                "hybrid",
                Arc::new(HybridQueryUDTF::for_dataset_sql(
                    dataset_table.clone(),
                    provider.clone(),
                )),
            );
            ctx.register_udtf(
                "vector_search",
                Arc::new(VectorQueryUDTF::for_dataset_sql(
                    dataset_table.clone(),
                    provider.clone(),
                )),
            );
            Ok::<_, DataFusionError>(())
        };
        let data_provider = make_provider(false, false);
        register_dataset(&data_provider)?;
        // Register the extra tables, keeping the LAST provider for a name registered more than once (registering
        // the same name into the context twice would otherwise error). Iterate in reverse and skip names already
        // registered, so a later duplicate wins.
        let mut registered = std::collections::HashMap::new();
        for (name, provider) in self.extra_tables.into_iter().rev() {
            if name.trim().is_empty() {
                return Err(lance_core::Error::invalid_input(format!(
                    "registered table name must be non-empty, got '{name}'"
                )));
            }
            let table_ref = resolve(&name);
            // An extra table on the dataset's own slot would hide the dataset from the query, so
            // reject it rather than letting either one silently win.
            if table_ref == dataset_table {
                return Err(lance_core::Error::invalid_input(format!(
                    "registered table name '{name}' resolves to '{table_ref}', the same table as \
                     the query's table name '{}'; register it under a different name",
                    self.table_name
                )));
            }
            if let std::collections::hash_map::Entry::Vacant(entry) = registered.entry(table_ref) {
                let schema = provider.schema();
                entry.insert(system_name_mask(&columns, |name| {
                    schema.index_of(name).is_ok()
                }));
                ctx.register_table(name, provider)?;
            }
        }
        register_functions(&ctx);
        let state = ctx.state();
        let dialect = state.config_options().sql_parser.dialect;
        let mut statement = state
            .sql_to_statement(&self.sql, &dialect)
            .map_err(planning_error)?;
        let plan = if self.with_row_id || self.with_row_addr {
            // DataFusion expands wildcards during planning. If the table already
            // exposes system fields, they become deduplication keys or set
            // operation inputs before we can check whether appending them is safe.
            let base_plan = state.statement_to_plan(statement.clone()).await;
            match base_plan {
                Ok(plan) if system_column_scan(&plan, &columns, &data_provider).is_none() => plan,
                base_plan => {
                    // Use the system fields for row-preserving queries. Also try
                    // this schema when the base query cannot plan (e.g. it
                    // explicitly selects a system field, even in an aggregate).
                    ctx.deregister_table(self.table_name.as_str())?;
                    let provider = make_provider(self.with_row_id, self.with_row_addr);
                    register_dataset(&provider)?;
                    let state = ctx.state();
                    protect_implicit_wildcards(
                        &mut statement,
                        &columns,
                        state.config_options().sql_parser.enable_ident_normalization,
                        |table| {
                            let resolved = table.clone().resolve(
                                &catalog_options.default_catalog,
                                &catalog_options.default_schema,
                            );
                            if resolved == dataset_table {
                                WildcardLineage::implicit(system_name_mask(&columns, |_| true))
                            } else {
                                WildcardLineage::ordinary(
                                    registered.get(&resolved).copied().unwrap_or(u8::MAX),
                                )
                            }
                        },
                    );
                    let mut projected = statement.clone();
                    match state.statement_to_plan(statement).await {
                        Ok(plan) => {
                            let system_scan = system_column_scan(&plan, &columns, &provider);
                            if let Ok(base_plan) = base_plan
                                && (system_scan.is_none()
                                    || subquery_projects_system_columns(&plan, &columns))
                            {
                                if let Some(system_scan) = system_scan {
                                    graft_outer_system_columns(
                                        &base_plan,
                                        &data_provider,
                                        system_scan,
                                        &columns,
                                    )
                                    .ok()
                                    .flatten()
                                    .unwrap_or(base_plan)
                                } else {
                                    base_plan
                                }
                            } else if system_scan.is_some()
                                && project_system_columns(&mut projected, &columns)
                            {
                                state.statement_to_plan(projected).await.unwrap_or(plan)
                            } else {
                                plan
                            }
                        }
                        // For example, an implicit extra field can make a
                        // derived table's explicit alias list incompatible.
                        Err(error) => base_plan.or(Err(error)).map_err(planning_error)?,
                    }
                }
            }
        } else {
            state
                .statement_to_plan(statement)
                .await
                .map_err(planning_error)?
        };
        let plan = if let Some(parameters) = self.parameters {
            plan.with_param_values(Arc::unwrap_or_clone(parameters))
                .map_err(planning_error)?
        } else {
            plan
        };
        let df = ctx
            .execute_logical_plan(plan)
            .await
            .map_err(planning_error)?;
        Ok(SqlQuery::new(df))
    }
}

/// An expression subquery's wildcard is expanded against the same provider,
/// even when its outer query preserves row identity. If any nested projection
/// produces a system-like name, keep the original scalar plans. The name may
/// belong to an ordinary relation; in either case it is not a reason to drop
/// requested system fields from the outer scan.
fn subquery_projects_system_columns(plan: &LogicalPlan, columns: &[(bool, &str)]) -> bool {
    let traversal = plan.apply(|node| {
        node.apply_subqueries(|subquery| {
            subquery.apply_with_subqueries(|inner| {
                let has_system_column = matches!(inner, LogicalPlan::Projection(projection)
                    if projection.expr.iter().any(|expr| matches!(expr, LogicalExpr::Column(column)
                        if columns.iter().any(|&(enabled, name)| enabled && column.name == name))));
                Ok(if has_system_column {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })
        })
    });
    !matches!(traversal, Ok(TreeNodeRecursion::Continue))
}

/// Add metadata along a proven row-preserving spine of the data-only plan.
/// Reuse its expressions verbatim so scalar subqueries keep their original
/// datasets, wildcard arity, grouping keys, and results. Reuse the resolved
/// source from the enriched plan, including any already configured search query.
fn graft_outer_system_columns(
    plan: &LogicalPlan,
    data_provider: &Arc<LanceTableProvider>,
    system_scan: &TableScan,
    columns: &[(bool, &str)],
) -> datafusion::error::Result<Option<LogicalPlan>> {
    match plan {
        LogicalPlan::TableScan(scan) => {
            let base = source_as_provider(&scan.source)?;
            let with_system = &system_scan.source;
            let enriched = source_as_provider(with_system)?;
            let same_source = if let Some(table) = base.downcast_ref::<LanceTableProvider>() {
                std::ptr::eq(table, data_provider.as_ref())
                    && enriched.downcast_ref::<LanceTableProvider>().is_some()
            } else if let Some(search) = base.downcast_ref::<SearchTableProvider>() {
                search.reads_from(data_provider)
                    && enriched.downcast_ref::<SearchTableProvider>().is_some()
            } else {
                false
            };
            let schema = with_system.schema();
            // Original projection indices still refer to the same fields.
            if !same_source
                || scan.table_name != system_scan.table_name
                || !schema.fields().starts_with(scan.source.schema().fields())
            {
                return Ok(None);
            }
            let projection = if let Some(indices) = &scan.projection {
                let mut indices = indices.clone();
                for &(enabled, name) in columns {
                    if enabled {
                        let index = schema.index_of(name)?;
                        if !indices.contains(&index) {
                            indices.push(index);
                        }
                    }
                }
                Some(indices)
            } else {
                None
            };
            let scan = TableScanBuilder::new(scan.table_name.clone(), with_system.clone())
                .with_projection(projection)
                .with_filters(scan.filters.clone())
                .with_fetch(scan.fetch)
                .with_statistics_requests(scan.statistics_requests.clone())
                .build()?;
            Ok(Some(LogicalPlan::TableScan(scan)))
        }
        LogicalPlan::Projection(project) => {
            let Some(input) =
                graft_outer_system_columns(&project.input, data_provider, system_scan, columns)?
            else {
                return Ok(None);
            };
            let mut expr = project.expr.clone();
            for &(enabled, name) in columns {
                if enabled
                    && !project.schema.has_column_with_unqualified_name(name)
                    && let Some(field) = input
                        .schema()
                        .iter()
                        .find(|(_, field)| field.name() == name)
                {
                    expr.push(LogicalExpr::from(field));
                }
            }
            Ok(Some(LogicalPlan::Projection(Projection::try_new(
                expr,
                Arc::new(input),
            )?)))
        }
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::SubqueryAlias(_) => {
            let Some(input) =
                graft_outer_system_columns(plan.inputs()[0], data_provider, system_scan, columns)?
            else {
                return Ok(None);
            };
            Ok(Some(plan.with_new_exprs(plan.expressions(), vec![input])?))
        }
        _ => Ok(None),
    }
}

// Only the enabled system names are tracked. 'named' may overestimate the
// available names; never infer that an ordinary field is synthetic.
#[derive(Clone, Copy, Default)]
struct WildcardLineage {
    named: u8,
    implicit: u8,
}

impl WildcardLineage {
    fn implicit(names: u8) -> Self {
        Self {
            named: names,
            implicit: names,
        }
    }

    fn ordinary(names: u8) -> Self {
        Self {
            named: names,
            implicit: 0,
        }
    }

    fn combine(self, other: Self) -> Self {
        Self {
            named: self.named | other.named,
            implicit: (self.implicit | other.implicit) & !(self.named & other.named),
        }
    }
}

fn system_name_mask(columns: &[(bool, &str)], present: impl Fn(&str) -> bool) -> u8 {
    columns
        .iter()
        .enumerate()
        .fold(0, |mask, (index, &(enabled, name))| {
            mask | (u8::from(enabled && present(name)) << index)
        })
}

/// Track which dataset metadata fields a wildcard implicitly projects, not
/// merely which outputs have system-like names. Keep the fields available for
/// explicit SQL references. Exclude them only from wildcards that feed
/// DISTINCT, grouping, set operations, or an expression subquery's output.
fn protect_implicit_wildcards(
    statement: &mut DFStatement,
    columns: &[(bool, &str)],
    normalize_idents: bool,
    table_lineage: impl Fn(&TableReference) -> WildcardLineage,
) {
    struct Source {
        qualifier: Option<TableReference>,
        lineage: WildcardLineage,
    }

    struct Wildcards<'a, F> {
        columns: &'a [(bool, &'a str)],
        normalize_idents: bool,
        table_lineage: F,
        ctes: Vec<(String, WildcardLineage)>,
    }

    struct Expressions<'a, 'b, F> {
        wildcards: &'a mut Wildcards<'b, F>,
        // rewrite_query walks the first query and its children with lexical
        // scope; do not also rewrite those children during the AST visit.
        depth: usize,
    }

    impl<F: Fn(&TableReference) -> WildcardLineage> VisitorMut for Expressions<'_, '_, F> {
        type Break = Infallible;

        fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<Self::Break> {
            if self.depth == 0 {
                self.wildcards.rewrite_query(query, true);
            }
            self.depth += 1;
            ControlFlow::Continue(())
        }

        fn post_visit_query(&mut self, _: &mut Query) -> ControlFlow<Self::Break> {
            self.depth -= 1;
            ControlFlow::Continue(())
        }
    }

    impl<F: Fn(&TableReference) -> WildcardLineage> Wildcards<'_, F> {
        fn rewrite_query(&mut self, query: &mut Query, protect_output: bool) -> WildcardLineage {
            let previous_ctes = self.ctes.len();
            if let Some(with) = &mut query.with {
                // Match DataFusion's declaration order for lexical CTE scope.
                let normalizer = IdentNormalizer::new(self.normalize_idents);
                for cte in &mut with.cte_tables {
                    let alias = normalizer.normalize(cte.alias.name.clone());
                    let before_definition = self.ctes.len();
                    if with.recursive {
                        // Recursive work-table fields are not dataset metadata.
                        self.ctes
                            .push((alias.clone(), WildcardLineage::ordinary(u8::MAX)));
                    }
                    let lineage = self.rewrite_query(&mut cte.query, false);
                    self.ctes.truncate(before_definition);
                    self.ctes
                        .push((alias, self.alias_lineage(Some(&cte.alias), lineage)));
                }
            }
            let implicit = self.rewrite_set(&mut query.body, protect_output);
            self.rewrite_expressions(&mut query.order_by);
            self.rewrite_expressions(&mut query.limit_clause);
            self.ctes.truncate(previous_ctes);
            implicit
        }

        fn rewrite_expressions(&mut self, nodes: &mut impl VisitMut) {
            let _ = nodes.visit(&mut Expressions {
                wildcards: self,
                depth: 0,
            });
        }

        fn rewrite_set(&mut self, body: &mut SetExpr, protect_output: bool) -> WildcardLineage {
            match body {
                SetExpr::Query(query) => self.rewrite_query(query, protect_output),
                SetExpr::SetOperation { left, right, .. } => {
                    let left = self.rewrite_set(left, true);
                    self.rewrite_set(right, true);
                    WildcardLineage::ordinary(left.named)
                }
                SetExpr::Select(select) => self.rewrite_select(select, protect_output),
                SetExpr::Values(_) => {
                    self.rewrite_expressions(body);
                    WildcardLineage::default()
                }
                _ => {
                    self.rewrite_expressions(body);
                    WildcardLineage::ordinary(u8::MAX)
                }
            }
        }

        fn rewrite_select(&mut self, select: &mut Select, protect_output: bool) -> WildcardLineage {
            let protect_output = protect_output
                || select.distinct.is_some()
                || !matches!(&select.group_by, GroupByExpr::Expressions(exprs, _) if exprs.is_empty());
            let mut from = std::mem::take(&mut select.from);
            let sources: Vec<_> = from
                .iter_mut()
                .flat_map(|entry| self.join_sources(entry))
                .collect();
            self.rewrite_expressions(select);
            select.from = from;

            let all_sources = self.combine_sources(&sources);
            let mut output = WildcardLineage::default();
            for item in &mut select.projection {
                let lineage = match item {
                    SelectItem::Wildcard(options) => {
                        self.wildcard(options, all_sources, protect_output)
                    }
                    SelectItem::QualifiedWildcard(
                        SelectItemQualifiedWildcardKind::ObjectName(name),
                        options,
                    ) => {
                        let name =
                            object_name_to_table_reference(name.clone(), self.normalize_idents)
                                .ok();
                        let qualified: Vec<_> = sources
                            .iter()
                            .filter(|source| {
                                name.as_ref()
                                    .zip(source.qualifier.as_ref())
                                    .is_some_and(|(name, qualifier)| name.resolved_eq(qualifier))
                            })
                            .collect();
                        if let [source] = qualified.as_slice() {
                            self.wildcard(options, source.lineage, protect_output)
                        } else {
                            WildcardLineage::ordinary(u8::MAX)
                        }
                    }
                    item => WildcardLineage::ordinary(self.explicit_item_names(item)),
                };
                output = output.combine(lineage);
            }
            output
        }

        fn explicit_item_names(&self, item: &SelectItem) -> u8 {
            match item {
                SelectItem::ExprWithAlias { alias, .. } => {
                    system_name_mask(self.columns, |name| ident_matches(alias, name))
                }
                SelectItem::UnnamedExpr(expr) => self.expression_names(expr),
                _ => u8::MAX,
            }
        }

        fn expression_names(&self, expr: &Expr) -> u8 {
            use datafusion::sql::sqlparser::ast::UnaryOperator;

            match expr {
                Expr::Identifier(ident) => {
                    system_name_mask(self.columns, |name| ident_matches(ident, name))
                }
                Expr::CompoundIdentifier(idents) => system_name_mask(self.columns, |name| {
                    idents
                        .last()
                        .is_some_and(|ident| ident_matches(ident, name))
                }),
                // DataFusion retains the input name for casts and unary +.
                Expr::Nested(expr)
                | Expr::Cast { expr, .. }
                | Expr::UnaryOp {
                    op: UnaryOperator::Plus,
                    expr,
                } => self.expression_names(expr),
                Expr::Subquery(query) => self.scalar_output_names(&query.body),
                // UNNEST can expose its struct's field names rather than an
                // ordinary function-expression name.
                Expr::Function(function)
                    if function.name.to_string().eq_ignore_ascii_case("unnest") =>
                {
                    u8::MAX
                }
                // Other unnamed outputs use the name of the whole expression,
                // e.g. abs(id) or Int64(42), not a bare input column name.
                _ => 0,
            }
        }

        fn scalar_output_names(&self, body: &SetExpr) -> u8 {
            match body {
                SetExpr::Select(select) => match select.projection.as_slice() {
                    [item] => self.explicit_item_names(item),
                    _ => u8::MAX,
                },
                SetExpr::Query(query) => self.scalar_output_names(&query.body),
                SetExpr::SetOperation { left, .. } => self.scalar_output_names(left),
                SetExpr::Values(_) => 0,
                _ => u8::MAX,
            }
        }

        fn combine_sources(&self, sources: &[Source]) -> WildcardLineage {
            sources
                .iter()
                .fold(WildcardLineage::default(), |output, source| {
                    output.combine(source.lineage)
                })
        }

        fn join_sources(&mut self, entry: &mut TableWithJoins) -> Vec<Source> {
            let mut left = self.source(&mut entry.relation);
            for join in &mut entry.joins {
                let right = self.source(&mut join.relation);
                self.rewrite_expressions(&mut join.join_operator);
                // These joins expose only one side. Do not use a system
                // column that exists solely on a non-output input.
                match join.join_operator {
                    JoinOperator::LeftSemi(_) | JoinOperator::LeftAnti(_) => {}
                    JoinOperator::RightSemi(_) | JoinOperator::RightAnti(_) => left = right,
                    _ => left.extend(right),
                }
            }
            left
        }

        fn source(&mut self, relation: &mut TableFactor) -> Vec<Source> {
            let source = match relation {
                TableFactor::Table {
                    name,
                    alias,
                    args: None,
                    ..
                } => {
                    let qualifier =
                        object_name_to_table_reference(name.clone(), self.normalize_idents).ok();
                    let lineage =
                        qualifier
                            .as_ref()
                            .map_or(WildcardLineage::ordinary(u8::MAX), |table| {
                                let name = table.to_string();
                                if let Some((_, lineage)) =
                                    self.ctes.iter().rev().find(|(cte, _)| *cte == name)
                                {
                                    *lineage
                                } else {
                                    (self.table_lineage)(table)
                                }
                            });
                    self.aliased_source(qualifier, alias.as_ref(), lineage)
                }
                TableFactor::Derived {
                    subquery, alias, ..
                } => {
                    let lineage = self.rewrite_query(subquery, false);
                    self.aliased_source(None, alias.as_ref(), lineage)
                }
                TableFactor::NestedJoin {
                    table_with_joins,
                    alias,
                } => {
                    let sources = self.join_sources(table_with_joins);
                    if let Some(alias) = alias {
                        self.aliased_source(None, Some(alias), self.combine_sources(&sources))
                    } else {
                        return sources;
                    }
                }
                _ => {
                    self.rewrite_expressions(relation);
                    Source {
                        qualifier: None,
                        lineage: WildcardLineage::ordinary(u8::MAX),
                    }
                }
            };
            vec![source]
        }

        fn alias_lineage(
            &self,
            alias: Option<&TableAlias>,
            lineage: WildcardLineage,
        ) -> WildcardLineage {
            match alias {
                // DataFusion requires aliases for every field when a column list is present.
                Some(alias) if !alias.columns.is_empty() => {
                    WildcardLineage::ordinary(system_name_mask(self.columns, |name| {
                        alias
                            .columns
                            .iter()
                            .any(|column| ident_matches(&column.name, name))
                    }))
                }
                _ => lineage,
            }
        }

        fn aliased_source(
            &self,
            qualifier: Option<TableReference>,
            alias: Option<&TableAlias>,
            lineage: WildcardLineage,
        ) -> Source {
            let qualifier = alias
                .map(|alias| {
                    TableReference::bare(
                        IdentNormalizer::new(self.normalize_idents).normalize(alias.name.clone()),
                    )
                })
                .or(qualifier);
            Source {
                qualifier,
                lineage: self.alias_lineage(alias, lineage),
            }
        }

        fn wildcard(
            &self,
            options: &mut WildcardAdditionalOptions,
            lineage: WildcardLineage,
            protect_output: bool,
        ) -> WildcardLineage {
            if lineage.named == 0 {
                return lineage;
            }
            let mut excluded = match options.opt_exclude.take() {
                None => Vec::new(),
                Some(ExcludeSelectItem::Single(name)) => vec![name],
                Some(ExcludeSelectItem::Multiple(names)) => names,
            };
            let mut output = lineage;
            for (index, &(_, name)) in self.columns.iter().enumerate() {
                let bit = 1 << index;
                let explicitly_excluded = excluded.iter().any(|object| {
                    matches!(object.0.as_slice(), [part] if part.as_ident()
                        .is_some_and(|ident| ident_matches(ident, name)))
                }) || options.opt_except.as_ref().is_some_and(|except| {
                    std::iter::once(&except.first_element)
                        .chain(&except.additional_elements)
                        .any(|ident| ident_matches(ident, name))
                });
                if explicitly_excluded {
                    output.named &= !bit;
                    output.implicit &= !bit;
                    continue;
                }
                // Replacements are explicit outputs. Bare-star pruning only
                // removes names proven unique across the inputs by combine().
                if options.opt_replace.as_ref().is_some_and(|replace| {
                    replace
                        .items
                        .iter()
                        .any(|item| item.column_name.value == name)
                }) {
                    output.implicit &= !bit;
                    continue;
                }
                if protect_output && lineage.implicit & bit != 0 {
                    excluded.push(ObjectName(vec![ObjectNamePart::Identifier(Ident::new(
                        name,
                    ))]));
                    output.named &= !bit;
                    output.implicit &= !bit;
                }
            }
            if !excluded.is_empty() {
                options.opt_exclude = Some(ExcludeSelectItem::Multiple(excluded));
            }
            output
        }
    }

    if let DFStatement::Statement(statement) = statement
        && let Statement::Query(query) = statement.as_mut()
    {
        Wildcards {
            columns,
            normalize_idents,
            table_lineage,
            ctes: Vec::new(),
        }
        .rewrite_query(query, false);
    }
}

/// Returns the source scan when appending the enabled system columns to the
/// query's top-level SELECT list is provably safe:
///
/// 1. Row identity: every output row maps to exactly one scanned source row
///    (whitelist of row-preserving operators; aggregates, DISTINCT, joins,
///    unions, ... collapse, duplicate, or synthesize rows), so the injection
///    cannot change the other columns' values or cardinality.
/// 2. Name lineage: no intermediate projection redefines an enabled system
///    column name (e.g. `SELECT (_rowid + 1) AS _rowid` in a subquery), so
///    the injected identifiers can only bind to the real scan columns.
/// 3. Table identity: the scan reads the selected dataset directly or through
///    its search functions. Other registered tables may use system-like names.
fn system_column_scan<'a>(
    plan: &'a LogicalPlan,
    columns: &[(bool, &str)],
    dataset_table: &Arc<LanceTableProvider>,
) -> Option<&'a TableScan> {
    match plan {
        LogicalPlan::TableScan(scan) => {
            let source = source_as_provider(&scan.source).ok()?;
            (source
                .downcast_ref::<LanceTableProvider>()
                .is_some_and(|table| std::ptr::eq(table, dataset_table.as_ref()))
                || source
                    .downcast_ref::<SearchTableProvider>()
                    .is_some_and(|search| search.reads_from(dataset_table)))
            .then_some(scan)
        }
        LogicalPlan::Projection(projection) => {
            let shadows_system_column = projection
                .schema
                .fields()
                .iter()
                .zip(&projection.expr)
                .filter(|(field, _)| {
                    columns
                        .iter()
                        .any(|&(enabled, name)| enabled && field.name().as_str() == name)
                })
                .any(|(field, expr)| {
                    let mut expr = expr;
                    while let LogicalExpr::Alias(alias) = expr {
                        expr = &alias.expr;
                    }
                    !matches!(expr, LogicalExpr::Column(column) if &column.name == field.name())
                });
            if shadows_system_column {
                None
            } else {
                system_column_scan(&projection.input, columns, dataset_table)
            }
        }
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::SubqueryAlias(_) => {
            system_column_scan(plan.inputs()[0], columns, dataset_table)
        }
        _ => None,
    }
}

/// Appends each enabled system column in `columns` to the statement's SELECT
/// list unless the query already projects it (directly or via a wildcard).
/// Returns true if the statement was modified.
///
/// Only rewrites top-level `SELECT` statements; the caller must separately
/// verify that the injection is safe (see [`system_column_scan`])
/// before planning the rewritten statement.
fn project_system_columns(statement: &mut DFStatement, columns: &[(bool, &str)]) -> bool {
    let DFStatement::Statement(statement) = statement else {
        return false;
    };
    let Statement::Query(query) = statement.as_mut() else {
        return false;
    };
    let SetExpr::Select(select) = query.body.as_mut() else {
        return false;
    };

    let mut changed = false;
    for &(enabled, name) in columns {
        if !enabled {
            continue;
        }
        let already_projected = select
            .projection
            .iter()
            .any(|item| projects_column(item, name));
        if already_projected {
            continue;
        }
        select
            .projection
            .push(SelectItem::UnnamedExpr(Expr::Identifier(Ident::new(name))));
        changed = true;
    }
    changed
}

/// Returns true if the SELECT item already yields the column `name`, either
/// as a bare/qualified identifier (e.g. `_rowid`, `t._rowid`) or through a
/// wildcard (`*`, `t.*`), so injecting it again would duplicate the column.
///
/// Expressions that merely reference the column (e.g. `_rowid + 1`, aliases)
/// intentionally don't count: they produce a different output column.
fn projects_column(item: &SelectItem, name: &str) -> bool {
    match item {
        SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _) => true,
        SelectItem::UnnamedExpr(Expr::Identifier(ident)) => ident_matches(ident, name),
        SelectItem::UnnamedExpr(Expr::CompoundIdentifier(idents)) => idents
            .last()
            .is_some_and(|ident| ident_matches(ident, name)),
        _ => false,
    }
}

fn ident_matches(ident: &Ident, name: &str) -> bool {
    if ident.quote_style.is_some() {
        ident.value == name
    } else {
        ident.value.eq_ignore_ascii_case(name)
    }
}

pub struct SqlQuery {
    dataframe: DataFrame,
}

/// Classify a failure raised while DataFusion was building a plan.
///
/// A query that fails to plan is malformed input, but DataFusion does not
/// report these under a consistent error variant: `get_field` rejects an
/// unsupported base type with `exec_err!`, and the analyzer wraps that in
/// `Context`, so it would otherwise reach callers as an internal failure.
///
/// Only the execution category is re-classified. Every other category is either
/// already accurate or describes a failure the caller did not cause: an
/// unreachable object store is not a malformed query, and any other SQL would
/// have hit it too.
///
/// Errors Lance itself raised reach DataFusion through `External` and keep the
/// category they came with. Lance uses the execution category for its own
/// internal failures as well — a spill file that cannot be created, a poisoned
/// lock — and those are not bad input either.
fn planning_error(error: DataFusionError) -> lance_core::Error {
    let raised_by_lance = matches!(error.find_root(), DataFusionError::External(_));
    let error = lance_core::Error::from(error);
    if raised_by_lance {
        return error;
    }
    match error {
        error @ lance_core::Error::Execution { .. } => {
            lance_core::Error::invalid_input_source(Box::new(error))
        }
        error => error,
    }
}

impl SqlQuery {
    pub fn new(dataframe: DataFrame) -> Self {
        Self { dataframe }
    }

    pub async fn into_stream(self) -> lance_core::Result<SendableRecordBatchStream> {
        // Physical planning runs the analyzer, so a malformed query can still
        // fail here rather than in `SqlQueryBuilder::build`. Keep it separate
        // from execution so the two phases can be classified differently.
        let task_ctx = Arc::new(self.dataframe.task_ctx());
        let plan = self
            .dataframe
            .create_physical_plan()
            .await
            .map_err(planning_error)?;
        let plan = crate::io::exec::export_blob_descriptors(plan)?;
        let exec_node = execute_stream(plan, task_ctx).map_err(lance_core::Error::from)?;
        Ok(to_logical_stream(exec_node))
    }

    pub async fn into_batch_records(self) -> lance_core::Result<Vec<RecordBatch>> {
        self.into_stream()
            .await?
            .try_collect::<Vec<_>>()
            .await
            .map_err(|e| e.into())
    }

    pub fn into_dataframe(self) -> DataFrame {
        self.dataframe
    }
}

#[cfg(test)]
mod tests {
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, assert_string_matches};
    use crate::{BlobArrayBuilder, blob_field};
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::planning_error;
    use crate::dataset::ReadParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::write::WriteParams;
    use crate::{Dataset, Error};
    use all_asserts::assert_true;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int8Type, Int32Type, Int64Type, UInt64Type};
    use arrow_array::{
        Array, ArrayRef, DictionaryArray, Int32Array, RecordBatch, RecordBatchIterator,
        StringArray, UInt64Array,
    };
    use arrow_schema::Schema as ArrowSchema;
    use arrow_schema::{DataType, Field};
    use datafusion::common::{DataFusionError, ParamValues, ScalarValue};
    use datafusion::datasource::{MemTable, TableProvider};
    use lance_arrow::json::ARROW_JSON_EXT_NAME;
    use lance_arrow::{ARROW_EXT_NAME_KEY, SchemaExt};
    use lance_core::datatypes::BlobHandling;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::{ROW_ADDR, ROW_ID};
    use lance_datagen::{array, gen_batch};
    use lance_file::reader::FileReaderOptions;
    use lance_file::version::LanceFileVersion;
    use rstest::rstest;

    #[tokio::test]
    async fn test_sql_execute() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .col("y", array::step_custom::<Int32Type>(0, 2))
            .into_dataset(
                "memory://test_sql_dataset",
                FragmentCount::from(10),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        let results = ds
            .sql("SELECT SUM(x) FROM foo WHERE y > 100")
            .table_name("foo")
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(results.len(), 1);
        let results = results.into_iter().next().unwrap();
        pretty_assertions::assert_eq!(results.num_columns(), 1);
        pretty_assertions::assert_eq!(results.num_rows(), 1);
        // SUM(0..100) - SUM(0..50) = 3675
        pretty_assertions::assert_eq!(results.column(0).as_primitive::<Int64Type>().value(0), 3675);

        let results = ds
            .sql("SELECT x, y, _rowid, _rowaddr FROM foo where y > 100")
            .table_name("foo")
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let total_rows: usize = results.iter().map(|batch| batch.num_rows()).sum();
        let expect_rows = ds.count_rows(Some("y > 100".to_string())).await.unwrap();
        pretty_assertions::assert_eq!(total_rows, expect_rows);
        let results = results.into_iter().next().unwrap();
        pretty_assertions::assert_eq!(results.num_columns(), 4);
        assert_true!(results.column(2).as_primitive::<UInt64Type>().value(0) > 100);
        assert_true!(results.column(3).as_primitive::<UInt64Type>().value(0) > 100);
    }

    #[rstest]
    #[case::positional(
        "SELECT x FROM dataset WHERE x >= $1 AND x < $2 ORDER BY x",
        vec![ScalarValue::from(1i32), ScalarValue::from(3i32)].into(),
        vec![1, 2]
    )]
    #[case::named_repeated(
        "SELECT x FROM dataset WHERE x = $value OR x = $value ORDER BY x",
        vec![("value", ScalarValue::from(2i32))].into(),
        vec![2]
    )]
    #[case::aggregate(
        "SELECT CAST(COUNT(*) AS INT) AS x FROM dataset WHERE x = $1",
        vec![ScalarValue::from(2i32)].into(),
        vec![1]
    )]
    #[case::limit(
        "SELECT x FROM dataset ORDER BY x LIMIT $1",
        vec![ScalarValue::from(2i64)].into(),
        vec![0, 1]
    )]
    #[case::subquery(
        "SELECT x FROM dataset WHERE x IN (SELECT x FROM dataset WHERE x = $value)",
        vec![("value", ScalarValue::from(2i32))].into(),
        vec![2]
    )]
    #[case::null(
        "SELECT x FROM dataset WHERE $1 IS NULL ORDER BY x",
        vec![ScalarValue::Null].into(),
        vec![0, 1, 2, 3]
    )]
    #[tokio::test]
    async fn test_sql_parameters(
        #[case] sql: &str,
        #[case] parameters: ParamValues,
        #[case] expected: Vec<i32>,
    ) {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset(
                "memory://",
                FragmentCount::from(2),
                FragmentRowCount::from(2),
            )
            .await
            .unwrap();
        let batches = ds
            .sql(sql)
            .with_parameters(parameters)
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let actual: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch["x"]
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn test_sql_missing_parameter() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset(
                "memory://",
                FragmentCount::from(1),
                FragmentRowCount::from(1),
            )
            .await
            .unwrap();
        let error = ds
            .sql("SELECT x FROM dataset WHERE x = $1")
            .with_parameters(Vec::<ScalarValue>::new())
            .build()
            .await
            .err()
            .unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("No value found for placeholder with id $1")
        );
    }

    /// Requested system columns are appended after the user's columns when
    /// injection is safe, are not duplicated when already projected under any
    /// accepted spelling, and are skipped when a subquery alias shadows them
    /// (the injected identifiers would bind to the derived expressions and
    /// return arbitrary values as row metadata).
    #[rstest]
    #[case::plain("SELECT x FROM dataset", vec!["x", "_rowid", "_rowaddr"], vec![0, 1])]
    #[case::filter_sort_limit(
        "SELECT x FROM dataset WHERE x >= 0 ORDER BY x DESC LIMIT 2",
        vec!["x", "_rowid", "_rowaddr"],
        vec![1, 0]
    )]
    #[case::wildcard("SELECT * FROM dataset", vec!["x", "_rowid", "_rowaddr"], vec![0, 1])]
    #[case::qualified_wildcard(
        "SELECT t.* FROM dataset t ORDER BY x",
        vec!["x", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::already_projected(
        "SELECT x, _rowid, _rowaddr FROM dataset",
        vec!["x", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::unquoted_uppercase(
        "SELECT x, _ROWID, _ROWADDR FROM dataset",
        vec!["x", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::quoted(
        r#"SELECT x, "_rowid", "_rowaddr" FROM dataset"#,
        vec!["x", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::table_qualified(
        "SELECT x, dataset._rowid, dataset._rowaddr FROM dataset",
        vec!["x", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::expression_reference(
        "SELECT _rowid + 1 AS y FROM dataset",
        vec!["y", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::system_columns_only("SELECT _rowid FROM dataset", vec!["_rowid", "_rowaddr"], vec![0, 1])]
    #[case::passthrough_subquery(
        "SELECT x FROM (SELECT x, _rowid, _rowaddr FROM dataset) s",
        vec!["x", "_rowid", "_rowaddr"],
        vec![0, 1]
    )]
    #[case::shadowed_subquery(
        "SELECT x FROM (SELECT x, (_rowid + 1) AS _rowid, (_rowaddr + 1) AS _rowaddr FROM dataset) s",
        vec!["x"],
        vec![]
    )]
    #[tokio::test]
    async fn test_sql_system_column_injection(
        #[case] sql: &str,
        #[case] expected_columns: Vec<&str>,
        #[case] expected_row_ids: Vec<u64>,
    ) {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset(
                "memory://test_sql_system_column_injection",
                FragmentCount::from(1),
                FragmentRowCount::from(2),
            )
            .await
            .unwrap();

        let batches = ds
            .sql(sql)
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();

        let batch = &batches[0];
        assert_eq!(batch.schema().field_names(), expected_columns);
        for name in ["_rowid", "_rowaddr"] {
            if expected_columns.contains(&name) {
                assert_eq!(
                    batch[name].as_primitive::<UInt64Type>().values().as_ref(),
                    expected_row_ids.as_slice(),
                    "unexpected values for column {name}",
                );
            }
        }
    }

    /// System columns must never be injected into queries whose output rows
    /// are not one-to-one with dataset rows: under GROUP BY ALL or DISTINCT
    /// the injected columns would become extra grouping/dedup keys and change
    /// the relational results.
    #[rstest]
    #[case::group_by_all("SELECT x % 1 AS k, COUNT(*) AS n FROM dataset GROUP BY ALL ORDER BY k")]
    #[case::group_by_expr("SELECT x % 1 AS k, COUNT(*) AS n FROM dataset GROUP BY k ORDER BY k")]
    #[case::distinct("SELECT DISTINCT x % 1 AS k FROM dataset ORDER BY k")]
    #[case::distinct_in_subquery(
        "SELECT k FROM (SELECT DISTINCT x % 1 AS k FROM dataset) ORDER BY k"
    )]
    #[case::bare_aggregate("SELECT COUNT(*) AS n FROM dataset")]
    #[tokio::test]
    async fn test_sql_system_columns_skip_cardinality_changing_queries(#[case] sql: &str) {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset(
                "memory://test_sql_system_columns_cardinality",
                FragmentCount::from(1),
                FragmentRowCount::from(2),
            )
            .await
            .unwrap();

        let baseline = ds
            .sql(sql)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();

        let with_system_columns = ds
            .sql(sql)
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();

        pretty_assertions::assert_eq!(with_system_columns, baseline);
    }

    #[rstest]
    #[case::distinct("SELECT DISTINCT * FROM dataset ORDER BY id", vec![1, 2])]
    #[case::qualified_distinct("SELECT DISTINCT t.* FROM dataset t ORDER BY id", vec![1, 2])]
    #[case::distinct_in_cte(
        "WITH d AS (SELECT DISTINCT * FROM dataset) SELECT * FROM d ORDER BY id",
        vec![1, 2]
    )]
    #[case::union("SELECT * FROM dataset UNION SELECT * FROM dataset ORDER BY id", vec![1, 2])]
    #[case::mixed_union("SELECT * FROM dataset UNION SELECT id FROM dataset ORDER BY id", vec![1, 2])]
    #[case::union_all(
        "SELECT * FROM dataset UNION ALL SELECT id FROM dataset ORDER BY id",
        vec![1, 1, 1, 1, 2, 2]
    )]
    #[case::intersect(
        "SELECT * FROM dataset INTERSECT SELECT id FROM dataset ORDER BY id",
        vec![1, 2]
    )]
    #[case::except(
        "SELECT * FROM dataset EXCEPT SELECT id FROM dataset WHERE id = 1 ORDER BY id",
        vec![2]
    )]
    #[case::group_by_all("SELECT * FROM dataset GROUP BY ALL ORDER BY id", vec![1, 2])]
    #[tokio::test]
    async fn test_sql_system_metadata_does_not_change_wildcard_results(
        #[case] sql: &str,
        #[case] expected: Vec<i32>,
        #[values((true, false), (false, true), (true, true))] flags: (bool, bool),
    ) {
        let batch = ids_batch(vec![1, 1, 2]);
        let ds = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let result = ds
            .sql(sql)
            .with_row_id(flags.0)
            .with_row_addr(flags.1)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert!(
            result
                .iter()
                .all(|batch| batch.schema().field_names() == ["id"])
        );
        assert_eq!(collect_ids(&result), expected);
    }

    #[rstest]
    #[case::filtered_distinct(
        "SELECT DISTINCT * FROM dataset WHERE _rowid < 3 ORDER BY id",
        "SELECT DISTINCT id FROM dataset WHERE _rowid < 3 ORDER BY id"
    )]
    #[case::qualified_filtered_distinct(
        "SELECT DISTINCT t.* FROM dataset t WHERE t._rowaddr < 3 ORDER BY id",
        "SELECT DISTINCT id FROM dataset t WHERE t._rowaddr < 3 ORDER BY id"
    )]
    #[case::filtered_union(
        "SELECT * FROM dataset WHERE _rowid < 3 UNION SELECT id FROM dataset ORDER BY id",
        "SELECT id FROM dataset WHERE _rowid < 3 UNION SELECT id FROM dataset ORDER BY id"
    )]
    #[case::filtered_distinct_in_cte(
        "WITH d AS (SELECT DISTINCT * FROM dataset WHERE _rowid < 3) SELECT * FROM d ORDER BY id",
        "WITH d AS (SELECT DISTINCT id FROM dataset WHERE _rowid < 3) SELECT * FROM d ORDER BY id"
    )]
    #[tokio::test]
    async fn test_sql_explicit_metadata_filter_does_not_expand_wildcard(
        #[case] wildcard: &str,
        #[case] explicit: &str,
    ) {
        let batch = ids_batch(vec![1, 1, 2, 3]);
        let input = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds = Dataset::write(input, "memory://", None).await.unwrap();
        for sql in [wildcard, explicit] {
            let result = ds
                .sql(sql)
                .with_row_id(true)
                .with_row_addr(true)
                .build()
                .await
                .unwrap()
                .into_batch_records()
                .await
                .unwrap();
            assert!(
                result
                    .iter()
                    .all(|batch| batch.schema().field_names() == ["id"])
            );
            let expected = if sql.contains("UNION") {
                vec![1, 2, 3]
            } else {
                vec![1, 2]
            };
            assert_eq!(collect_ids(&result), expected);
        }
    }

    #[tokio::test]
    async fn test_sql_metadata_does_not_change_scalar_subquery_result() {
        let batch = ids_batch(vec![1, 1, 2]);
        let input = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds = Dataset::write(input, "memory://", None).await.unwrap();
        let result = ds
            .sql("SELECT id, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM dataset)) AS n FROM dataset ORDER BY id LIMIT 1")
            .with_row_id(true)
            .with_row_addr(true)
            .build().await.unwrap()
            .into_batch_records().await.unwrap();
        assert_eq!(
            result[0].schema().field_names(),
            ["id", "n", "_rowid", "_rowaddr"]
        );
        assert_eq!(result[0]["n"].as_primitive::<Int64Type>().value(0), 2);
    }

    #[rstest]
    #[case::replace(
        "SELECT DISTINCT * REPLACE (id + 10 AS id) FROM dataset WHERE _rowid < 3 ORDER BY id",
        vec![11, 12]
    )]
    #[case::qualified_replace_and_exclude(
        "SELECT DISTINCT t.* EXCLUDE (_rowaddr) REPLACE (t.id + 10 AS id) FROM dataset t WHERE t._rowid < 3 ORDER BY id",
        vec![11, 12]
    )]
    #[case::replacement_uses_a_metadata_field(
        "SELECT DISTINCT * REPLACE (_rowid % 2 AS id) FROM dataset WHERE _rowaddr < 3 ORDER BY id",
        vec![0, 1]
    )]
    #[case::explicit_exclusion_wins_over_replacement(
        "SELECT DISTINCT * EXCLUDE (_rowid) REPLACE (42 AS _rowid) FROM dataset WHERE _rowid < 3 ORDER BY id",
        vec![1, 2]
    )]
    #[case::derived_table(
        "SELECT * FROM (SELECT DISTINCT * FROM dataset WHERE _rowid < 3) d ORDER BY id",
        vec![1, 2]
    )]
    #[case::nonrecursive_cte_definition_reads_dataset(
        "WITH dataset AS (SELECT DISTINCT * FROM dataset WHERE _rowid < 3) SELECT * FROM dataset ORDER BY id",
        vec![1, 2]
    )]
    #[case::nested_set_operands(
        "SELECT * FROM ((SELECT * FROM dataset WHERE _rowid < 3) UNION (SELECT id FROM dataset)) d ORDER BY id",
        vec![1, 2, 3]
    )]
    #[case::filter_subquery(
        "SELECT id FROM dataset WHERE id IN (SELECT DISTINCT * FROM dataset WHERE _rowid < 3) ORDER BY id",
        vec![1, 1, 2]
    )]
    #[tokio::test]
    async fn test_sql_metadata_review_wildcards(#[case] sql: &str, #[case] expected: Vec<i32>) {
        let batch = ids_batch(vec![1, 1, 2, 3]);
        let input = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds = Dataset::write(input, "memory://", None).await.unwrap();
        let result = ds
            .sql(sql)
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let schema = result[0].schema();
        let fields = schema.field_names();
        if sql.contains(" IN ") {
            // An outer data projection can safely append its own metadata.
            assert_eq!(fields, ["id", "_rowid", "_rowaddr"]);
        } else {
            assert_eq!(fields, ["id"]);
        }
        let actual: Vec<i32> = result
            .iter()
            .flat_map(|batch| {
                arrow_cast::cast(&batch["id"], &DataType::Int32)
                    .unwrap()
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn test_sql_metadata_review_explicit_replacement_target() {
        let batch = ids_batch(vec![1, 1, 2, 3]);
        let input = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds = Dataset::write(input, "memory://", None).await.unwrap();
        let result = ds
            .sql("SELECT DISTINCT * REPLACE (42 AS _rowid) FROM dataset WHERE _rowid < 3 ORDER BY id")
            .with_row_id(true).with_row_addr(true).build().await.unwrap()
            .into_batch_records().await.unwrap();
        assert_eq!(result[0].schema().field_names(), ["id", "_rowid"]);
        assert_eq!(collect_ids(&result), [1, 2]);
        assert!(result.iter().all(|batch| {
            batch["_rowid"]
                .as_primitive::<Int64Type>()
                .values()
                .iter()
                .all(|id| *id == 42)
        }));
    }

    #[tokio::test]
    async fn test_sql_metadata_review_scalar_subquery_and_cte_provenance() {
        let batch = ids_batch(vec![1, 1, 2, 3]);
        let input = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds = Dataset::write(input, "memory://", None).await.unwrap();
        let result = ds.sql(
            "WITH dataset(id, _rowid, _rowaddr) AS (VALUES (1, 0, 10), (1, 1, 11)) \
             SELECT (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM dataset) AS cte_rows) AS cte_count, \
                    (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM datafusion.public.dataset WHERE _rowid < 3) AS base_rows) AS base_count",
        ).with_row_id(true).with_row_addr(true).build().await.unwrap()
         .into_batch_records().await.unwrap();
        assert_eq!(
            result[0]["cte_count"].as_primitive::<Int64Type>().value(0),
            2
        );
        assert_eq!(
            result[0]["base_count"].as_primitive::<Int64Type>().value(0),
            2
        );
    }

    async fn provenance_dataset(ids: Vec<i32>) -> Dataset {
        let batch = ids_batch(ids);
        let schema = batch.schema();
        let input = arrow_array::RecordBatchIterator::new([Ok(batch)], schema);
        Dataset::write(input, "memory://", None).await.unwrap()
    }

    #[rstest]
    #[case::derived_distinct(
        "SELECT DISTINCT * FROM (SELECT * FROM dataset WHERE {filter}) d ORDER BY id"
    )]
    #[case::nested_qualified(
        "SELECT DISTINCT q.* FROM (SELECT d.* FROM (SELECT * FROM dataset WHERE {filter}) d) q ORDER BY id"
    )]
    #[case::derived_set(
        "SELECT * FROM (SELECT * FROM dataset WHERE {filter}) d UNION SELECT id FROM dataset WHERE id < 3 ORDER BY id"
    )]
    #[case::cte_projection_lineage(
        "WITH a AS (SELECT * FROM dataset WHERE {filter}), b AS (SELECT a.* FROM a) SELECT DISTINCT * FROM b ORDER BY id"
    )]
    #[case::derived_union_all(
        "SELECT * FROM (SELECT * FROM dataset WHERE {filter}) d UNION ALL SELECT id FROM dataset WHERE id < 3 ORDER BY id"
    )]
    #[case::derived_intersect(
        "SELECT * FROM (SELECT * FROM dataset WHERE {filter}) d INTERSECT SELECT id FROM dataset WHERE id < 3 ORDER BY id"
    )]
    #[case::derived_except(
        "SELECT * FROM (SELECT * FROM dataset WHERE {filter}) d EXCEPT SELECT id FROM dataset WHERE id = 3 ORDER BY id"
    )]
    #[case::derived_group_by_all(
        "SELECT * FROM (SELECT * FROM dataset WHERE {filter}) d GROUP BY ALL ORDER BY id"
    )]
    #[tokio::test]
    async fn test_sql_provenance_review_derived_wildcards(
        #[case] sql: &str,
        #[values((false, false), (true, false), (false, true), (true, true))] flags: (bool, bool),
    ) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let filter = match flags {
            (false, false) => "id <= 2",
            (true, false) => "_rowid < 3",
            (false, true) => "_rowaddr < 3",
            (true, true) => "_rowid < 3 AND _rowaddr < 3",
        };
        let query = sql.replace("{filter}", filter);
        let result = ds
            .sql(&query)
            .with_row_id(flags.0)
            .with_row_addr(flags.1)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let expected: &[i32] = if sql.contains("UNION ALL") {
            &[1, 1, 1, 1, 2, 2]
        } else {
            &[1, 2]
        };
        assert_eq!(collect_ids(&result), expected);
        assert_eq!(result[0].schema().field_names(), ["id"]);
    }

    #[rstest]
    #[case::explicit_outer(
        "SELECT DISTINCT *, d._rowid AS chosen FROM (SELECT * FROM dataset WHERE _rowid < 3) d ORDER BY chosen",
        "_rowid",
        "chosen"
    )]
    #[case::explicit_inner(
        "SELECT DISTINCT * FROM (SELECT id, _rowid FROM dataset WHERE _rowid < 3) d ORDER BY _rowid",
        "_rowid",
        "_rowid"
    )]
    #[case::explicit_inner_alias(
        "SELECT DISTINCT * FROM (SELECT id, _rowaddr AS chosen FROM dataset WHERE _rowaddr < 3) d ORDER BY chosen",
        "_rowaddr",
        "chosen"
    )]
    #[tokio::test]
    async fn test_sql_provenance_review_explicit_derived_columns(
        #[case] sql: &str,
        #[case] source: &str,
        #[case] output: &str,
    ) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let result = ds
            .sql(sql)
            .with_row_id(source == "_rowid")
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(collect_ids(&result), [1, 1, 2]);
        assert_eq!(result[0].schema().field_names(), ["id", output]);
        assert_eq!(
            result[0][output]
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[0, 1, 2]
        );
    }

    #[rstest]
    #[case::dataset(
        "SELECT x.id, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM dataset) d) AS n FROM dataset x ORDER BY x.id LIMIT 1",
        3
    )]
    #[case::ordinary_cte(
        "WITH same_name(id, _rowid, _rowaddr) AS (VALUES (7, 1, 91), (7, 2, 92)) SELECT x.id, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM same_name) d) AS n FROM dataset x ORDER BY x.id LIMIT 1",
        2
    )]
    #[case::ordinary_extra(
        "SELECT x.id, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM same_name) d) AS n FROM dataset x ORDER BY x.id LIMIT 1",
        2
    )]
    #[tokio::test]
    async fn test_sql_provenance_review_scalar_outer_metadata(
        #[case] sql: &str,
        #[case] expected: i64,
    ) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let mut query = ds.sql(sql).with_row_id(true).with_row_addr(true);
        if !sql.starts_with("WITH") && sql.contains("same_name") {
            let batch = RecordBatch::try_from_iter([
                (
                    "id",
                    Arc::new(Int32Array::from(vec![7, 7])) as arrow_array::ArrayRef,
                ),
                (
                    "_rowid",
                    Arc::new(Int32Array::from(vec![1, 2])) as arrow_array::ArrayRef,
                ),
                (
                    "_rowaddr",
                    Arc::new(Int32Array::from(vec![91, 92])) as arrow_array::ArrayRef,
                ),
            ])
            .unwrap();
            query = query.register_arrow("same_name", vec![batch]).unwrap();
        }
        let result = query
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(
            result[0].schema().field_names(),
            ["id", "n", "_rowid", "_rowaddr"]
        );
        assert_eq!(result[0]["id"].as_primitive::<Int32Type>().value(0), 1);
        assert_eq!(
            result[0]["n"].as_primitive::<Int64Type>().value(0),
            expected
        );
        for name in [ROW_ID, ROW_ADDR] {
            assert!(result[0][name].as_primitive::<UInt64Type>().value(0) < 2);
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_sql_provenance_review_row_preserving_derived_wildcard(
        #[values((false, false), (true, false), (false, true), (true, true))] flags: (bool, bool),
    ) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let filter = match flags {
            (false, false) => "id < 3",
            (true, false) => "_rowid < 3",
            (false, true) => "_rowaddr < 3",
            (true, true) => "_rowid < 3 AND _rowaddr < 3",
        };
        let result = ds
            .sql(&format!(
                "SELECT d.* FROM (SELECT * FROM dataset WHERE {filter}) d ORDER BY id"
            ))
            .with_row_id(flags.0)
            .with_row_addr(flags.1)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(collect_ids(&result), [1, 1, 2]);
        let mut fields = vec!["id"];
        for (enabled, name) in [(flags.0, ROW_ID), (flags.1, ROW_ADDR)] {
            if enabled {
                fields.push(name);
                let mut values: Vec<_> = result
                    .iter()
                    .flat_map(|batch| batch[name].as_primitive::<UInt64Type>().values().to_vec())
                    .collect();
                values.sort_unstable();
                assert_eq!(values, [0, 1, 2]);
            }
        }
        assert_eq!(result[0].schema().field_names(), fields);
    }

    #[tokio::test]
    async fn test_sql_provenance_review_derived_replace_exclude() {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let result = ds
            .sql(
                "SELECT DISTINCT d.* REPLACE (CAST(id + 10 AS INT) AS id) FROM \
             (SELECT * EXCLUDE (_rowaddr) REPLACE (42 AS _rowid) FROM dataset WHERE _rowid < 3) d \
             ORDER BY id",
            )
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(result[0].schema().field_names(), ["id", "_rowid"]);
        assert_eq!(collect_ids(&result), [11, 12]);
        assert_eq!(
            result[0]["_rowid"]
                .as_primitive::<Int64Type>()
                .values()
                .as_ref(),
            &[42, 42]
        );
    }

    #[rstest]
    #[case::using("JOIN ordinary o USING(id)")]
    #[case::natural("NATURAL JOIN ordinary o")]
    #[tokio::test]
    async fn test_sql_provenance_review_scalar_join_count_keeps_outer_metadata(
        #[case] join: &str,
        #[values((false, false), (true, false), (false, true), (true, true))] flags: (bool, bool),
    ) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let ordinary = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from(vec![1, 2])) as arrow_array::ArrayRef,
            ),
            (
                "payload",
                Arc::new(Int32Array::from(vec![91, 92])) as arrow_array::ArrayRef,
            ),
        ])
        .unwrap();
        let result = ds
            .sql(&format!(
                "SELECT x.id, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM dataset d {join}) j) n \
            FROM dataset x ORDER BY x.id LIMIT 1"
            ))
            .with_row_id(flags.0)
            .with_row_addr(flags.1)
            .register_arrow("ordinary", vec![ordinary])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let mut fields = vec!["id", "n"];
        for (enabled, name) in [(flags.0, ROW_ID), (flags.1, ROW_ADDR)] {
            if enabled {
                fields.push(name);
                assert!(result[0][name].as_primitive::<UInt64Type>().value(0) < 2);
            }
        }
        assert_eq!(result[0].schema().field_names(), fields);
        assert_eq!(result[0]["id"].as_primitive::<Int32Type>().value(0), 1);
        assert_eq!(result[0]["n"].as_primitive::<Int64Type>().value(0), 2);
    }

    #[tokio::test]
    async fn test_sql_provenance_review_safe_scalar_keeps_wildcard_order() {
        let ds = provenance_dataset(vec![1, 1, 2]).await;
        let result = ds
            .sql("SELECT x.*, (SELECT 42) AS n FROM dataset x ORDER BY id LIMIT 1")
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(
            result[0].schema().field_names(),
            ["id", "_rowid", "_rowaddr", "n"]
        );
        assert_eq!(result[0]["id"].as_primitive::<Int32Type>().value(0), 1);
        assert_eq!(result[0]["n"].as_primitive::<Int64Type>().value(0), 42);
    }

    const HYBRID_SCALAR_INPUT: &str = r#"hybrid(
        'dataset', '{"column":"vec","q":[0,0]}',
        '{"match":{"column":"body","terms":"lake"}}',
        '{"vector_candidates":3,"fts_candidates":3,"limit":4}')"#;

    async fn hybrid_scalar_dataset() -> Dataset {
        use crate::index::DatasetIndexExt;
        use arrow_array::{ArrayRef, FixedSizeListArray, types::Float32Type};
        use lance_index::{IndexType, scalar::InvertedIndexParams};

        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [0.0, 1.0, 1.0, 3.0, 8.0].map(|value| Some([Some(value), Some(0.0)])),
            2,
        );
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from(vec![0, 1, 1, 2, 3])) as ArrayRef,
            ),
            (
                "body",
                Arc::new(StringArray::from(vec![
                    "quiet",
                    "lake",
                    "lake",
                    "lake lake",
                    "other",
                ])) as ArrayRef,
            ),
            ("vec", Arc::new(vectors) as ArrayRef),
        ])
        .unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["body"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn hybrid_scalar_result(
        dataset: &Dataset,
        sql: &str,
        flags: (bool, bool),
    ) -> RecordBatch {
        let batches = dataset
            .sql(sql)
            .with_row_id(flags.0)
            .with_row_addr(flags.1)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
    }

    #[rstest]
    #[case::ordinary_same_name("SELECT DISTINCT * FROM ordinary")]
    #[case::nested_using("SELECT DISTINCT * FROM dataset d JOIN ordinary_ids o USING(id)")]
    #[tokio::test]
    async fn test_sql_hybrid_scalar_outer_metadata(
        #[case] distinct: &str,
        #[values((false, false), (true, false), (false, true), (true, true))] flags: (bool, bool),
    ) {
        let dataset = hybrid_scalar_dataset().await;
        let sql = format!(
            "WITH ordinary(id, _rowid, _rowaddr) AS (VALUES (7, 1, 91), (7, 2, 92)), \
             ordinary_ids(id) AS (VALUES (1), (2)) \
             SELECT h.id, h._relevance_score, (SELECT COUNT(*) FROM ({distinct}) d) AS n \
             FROM {HYBRID_SCALAR_INPUT} h ORDER BY h._relevance_score DESC, h.id",
        );
        let control_sql = format!(
            "SELECT h.id, h._relevance_score FROM {HYBRID_SCALAR_INPUT} h \
             ORDER BY h._relevance_score DESC, h.id",
        );
        let result = hybrid_scalar_result(&dataset, &sql, flags).await;
        let control = hybrid_scalar_result(&dataset, &control_sql, flags).await;
        assert_eq!(result.num_rows(), 4);
        assert_eq!(
            result["n"].as_primitive::<Int64Type>().values().as_ref(),
            &[2, 2, 2, 2],
        );
        let mut expected_fields = vec!["id", "_relevance_score", "n"];
        for (enabled, name) in [(flags.0, ROW_ID), (flags.1, ROW_ADDR)] {
            if enabled {
                expected_fields.push(name);
            }
        }
        assert_eq!(result.schema().field_names(), expected_fields);
        for name in control.schema().field_names() {
            assert_eq!(result[name].to_data(), control[name].to_data(), "{name}");
        }
    }

    #[rstest]
    #[case::explicit_rowid(false, "h._rowid", (true, false), "_rowid", None)]
    #[case::explicit_rowaddr(false, "h._rowaddr", (false, true), "_rowaddr", None)]
    #[case::explicit_udtf_rowid(true, "h._rowid", (true, true), "_rowid", Some("_rowaddr"))]
    #[tokio::test]
    async fn test_sql_hybrid_scalar_explicit_metadata(
        #[case] udtf_rowid: bool,
        #[case] explicit: &str,
        #[case] flags: (bool, bool),
        #[case] metadata: &str,
        #[case] appended: Option<&str>,
    ) {
        let dataset = hybrid_scalar_dataset().await;
        let relation = if udtf_rowid {
            HYBRID_SCALAR_INPUT.replace("\"limit\":4", "\"limit\":4,\"with_row_id\":true")
        } else {
            HYBRID_SCALAR_INPUT.to_string()
        };
        let sql = format!(
            "WITH ordinary(id, _rowid, _rowaddr) AS (VALUES (7, 1, 91), (7, 2, 92)) \
             SELECT {explicit}, h.id, h._relevance_score, \
             (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM ordinary) d) AS n \
             FROM {relation} h ORDER BY h._relevance_score DESC, h.id",
        );
        let control_sql = format!(
            "SELECT {explicit}, h.id, h._relevance_score FROM {relation} h \
             ORDER BY h._relevance_score DESC, h.id",
        );
        let result = hybrid_scalar_result(&dataset, &sql, flags).await;
        let control = hybrid_scalar_result(&dataset, &control_sql, flags).await;
        assert_eq!(result.num_rows(), 4);
        assert_eq!(
            result["n"].as_primitive::<Int64Type>().values().as_ref(),
            &[2; 4]
        );
        let mut fields = vec![metadata, "id", "_relevance_score", "n"];
        fields.extend(appended);
        assert_eq!(result.schema().field_names(), fields);
        for name in control.schema().field_names() {
            assert_eq!(result[name].to_data(), control[name].to_data(), "{name}");
        }
    }

    #[rstest]
    #[case::using("SELECT DISTINCT * FROM dataset d JOIN ordinary o USING(id) WHERE {filter} ORDER BY id", vec![1,2], vec!["id"])]
    #[case::qualified("SELECT DISTINCT d.* FROM dataset d JOIN ordinary o USING(id) WHERE {filter} ORDER BY id", vec![1,2], vec!["id"])]
    #[case::natural("SELECT DISTINCT * FROM dataset d NATURAL JOIN ordinary o WHERE {filter} ORDER BY id", vec![1,2], vec!["id"])]
    #[case::group("SELECT d.*, COUNT(*) n FROM dataset d JOIN ordinary o USING(id) WHERE {filter} GROUP BY ALL ORDER BY id", vec![1,2], vec!["id", "n"])]
    #[case::union("SELECT * FROM dataset d JOIN ordinary o USING(id) WHERE {filter} UNION SELECT id FROM dataset WHERE id=3 ORDER BY id", vec![1,2,3], vec!["id"])]
    #[case::union_all("SELECT * FROM dataset d JOIN ordinary o USING(id) WHERE {filter} UNION ALL SELECT id FROM dataset WHERE id=3 ORDER BY id", vec![1,1,2,3], vec!["id"])]
    #[case::intersect("SELECT * FROM dataset d JOIN ordinary o USING(id) WHERE {filter} INTERSECT SELECT id FROM dataset WHERE id=2 ORDER BY id", vec![2], vec!["id"])]
    #[case::except("SELECT * FROM dataset d JOIN ordinary o USING(id) WHERE {filter} EXCEPT SELECT id FROM dataset WHERE id=2 ORDER BY id", vec![1], vec!["id"])]
    #[case::derived("SELECT DISTINCT * FROM (SELECT * FROM dataset d JOIN ordinary o USING(id) WHERE {filter}) x ORDER BY id", vec![1,2], vec!["id"])]
    #[case::cte("WITH plain(id) AS (VALUES (1),(2),(3)), x AS (SELECT d.* FROM dataset d JOIN plain o USING(id) WHERE {filter}) SELECT DISTINCT x.* FROM x ORDER BY id", vec![1,2], vec!["id"])]
    #[case::distinct_on("SELECT DISTINCT ON (d.id) d.* FROM dataset d JOIN ordinary o USING(id) WHERE {filter} ORDER BY d.id", vec![1,2], vec!["id"])]
    #[case::semi("SELECT DISTINCT * FROM dataset d LEFT SEMI JOIN ordinary o USING(id) WHERE {filter} ORDER BY id", vec![1,2], vec!["id"])]
    #[tokio::test]
    async fn test_sql_join_wildcard_lineage(
        #[case] sql: &str,
        #[case] expected: Vec<i32>,
        #[case] fields: Vec<&str>,
        #[values((false, false), (true, false), (false, true), (true, true))] flags: (bool, bool),
    ) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let filter = match flags {
            (false, false) => "d.id < 3",
            (true, false) => "d._rowid < 3",
            (false, true) => "d._rowaddr < 3",
            (true, true) => "d._rowid < 3 AND d._rowaddr < 3",
        };
        let results = ds
            .sql(&sql.replace("{filter}", filter))
            .with_row_id(flags.0)
            .with_row_addr(flags.1)
            .register_arrow("ordinary", vec![ids_batch(vec![1, 2, 3])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(results[0].schema().field_names(), fields);
        assert_eq!(collect_ids(&results), expected);
        if fields.contains(&"n") {
            assert_eq!(
                results
                    .iter()
                    .flat_map(|batch| {
                        batch["n"]
                            .as_primitive::<Int64Type>()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>(),
                [2, 1]
            );
        }
    }

    #[tokio::test]
    async fn test_sql_join_wildcard_preserves_ordinary_metadata_names() {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let ordinary = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from(vec![1, 2, 3])) as arrow_array::ArrayRef,
            ),
            (
                "_rowid",
                Arc::new(Int32Array::from(vec![71, 82, 93])) as arrow_array::ArrayRef,
            ),
        ])
        .unwrap();
        let results = ds
            .sql(
                "SELECT DISTINCT d.*, o._rowid FROM dataset d JOIN ordinary o USING(id)
             WHERE d._rowid < 3 ORDER BY id",
            )
            .with_row_id(true)
            .with_row_addr(true)
            .register_arrow("ordinary", vec![ordinary.clone()])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(results[0].schema().field_names(), ["id", "_rowid"]);
        assert_eq!(collect_ids(&results), [1, 2]);
        assert_eq!(
            results[0]["_rowid"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[71, 82]
        );

        let explicit = ds
            .sql(
                "SELECT DISTINCT d.id, d._rowid FROM dataset d JOIN ordinary o USING(id)
             WHERE d._rowid < 3 ORDER BY d._rowid",
            )
            .with_row_id(true)
            .with_row_addr(true)
            .register_arrow("ordinary", vec![ordinary])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(explicit[0].schema().field_names(), ["id", "_rowid"]);
        assert_eq!(collect_ids(&explicit), [1, 1, 2]);
    }

    #[tokio::test]
    async fn test_sql_join_wildcard_nested_scalar_count() {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let result = ds
            .sql(
                "SELECT (SELECT COUNT(*) FROM (SELECT DISTINCT d.* FROM dataset d
             JOIN ordinary o USING(id) WHERE d._rowid < 3) j) AS n",
            )
            .with_row_id(true)
            .with_row_addr(true)
            .register_arrow("ordinary", vec![ids_batch(vec![1, 2, 3])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(result[0].schema().field_names(), ["n"]);
        assert_eq!(result[0]["n"].as_primitive::<Int64Type>().value(0), 2);
    }

    #[rstest]
    #[case::literal("42")]
    #[case::arithmetic("id + 10")]
    #[case::function("abs(id)")]
    #[case::scalar("(SELECT 42)")]
    #[tokio::test]
    async fn test_sql_join_lineage_does_not_regress_unaliased_outputs(#[case] added: &str) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let result = ds.sql(&format!(
            "SELECT DISTINCT * FROM (SELECT *, {added} FROM dataset WHERE _rowid < 3) x ORDER BY id"
        )).with_row_id(true).with_row_addr(true).build().await.unwrap()
           .into_batch_records().await.unwrap();
        assert_eq!(result[0].num_columns(), 2);
        assert_eq!(collect_ids(&result), [1, 2]);
        assert_ne!(result[0].schema().field(1).name(), ROW_ID);
        assert_ne!(result[0].schema().field(1).name(), ROW_ADDR);
    }

    #[rstest]
    #[case::left("LEFT OUTER JOIN")]
    #[case::right("RIGHT OUTER JOIN")]
    #[case::full("FULL OUTER JOIN")]
    #[tokio::test]
    async fn test_sql_join_wildcard_preserves_outer_using_output(#[case] join: &str) {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let ordinary = ids_batch(vec![1, 2, 4]);
        let query = |field| {
            format!(
                "SELECT DISTINCT * FROM dataset d {join} ordinary o USING(id)
             WHERE d.{field} < 3 OR d.{field} IS NULL ORDER BY id NULLS LAST"
            )
        };
        let baseline = ds
            .sql(&query("id"))
            .register_arrow("ordinary", vec![ordinary.clone()])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let result = ds
            .sql(&query("_rowid"))
            .with_row_id(true)
            .with_row_addr(true)
            .register_arrow("ordinary", vec![ordinary])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let baseline = arrow::compute::concat_batches(&baseline[0].schema(), &baseline).unwrap();
        let result = arrow::compute::concat_batches(&result[0].schema(), &result).unwrap();
        assert_eq!(result, baseline);
    }

    #[tokio::test]
    async fn test_sql_provenance_review_derived_order_alias_and_limit() {
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;
        let result = ds
            .sql(
                "SELECT DISTINCT d.*, -d.id AS rank FROM \
             (SELECT * FROM dataset WHERE _rowid < 3) d ORDER BY rank LIMIT 2",
            )
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(result[0].schema().field_names(), ["id", "rank"]);
        assert_eq!(collect_ids(&result), [2, 1]);
        assert_eq!(
            result[0]["rank"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &[-2, -1]
        );
    }

    #[tokio::test]
    async fn test_sql_provenance_review_arrow_stream_consumer() {
        use crate::dataset::scanner::DatasetRecordBatchStream;
        use arrow::ffi_stream::ArrowArrayStreamReader;
        use lance_io::ffi::to_ffi_arrow_array_stream;
        let ds = provenance_dataset(vec![1, 1, 2, 3]).await;

        for (sql, fields, counts, rows) in [
            (
                "SELECT DISTINCT * FROM (SELECT * FROM dataset WHERE _rowid < 3) d ORDER BY id",
                vec!["id"],
                None,
                vec![1, 2],
            ),
            (
                "SELECT x.id, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM dataset) d) AS n \
              FROM dataset x ORDER BY x.id LIMIT 1",
                vec!["id", "n", "_rowid", "_rowaddr"],
                Some(3),
                vec![1],
            ),
        ] {
            let stream = ds
                .sql(sql)
                .with_row_id(true)
                .with_row_addr(true)
                .build()
                .await
                .unwrap()
                .into_stream()
                .await
                .unwrap();
            let ffi = to_ffi_arrow_array_stream(
                DatasetRecordBatchStream::new(stream),
                tokio::runtime::Handle::current(),
            )
            .unwrap();
            let result = tokio::task::spawn_blocking(move || {
                let reader = ArrowArrayStreamReader::try_new(ffi).unwrap();
                let schema = arrow_array::RecordBatchReader::schema(&reader);
                let result = reader.collect::<Result<Vec<_>, _>>().unwrap();
                (schema, result)
            })
            .await
            .unwrap();
            assert_eq!(result.0.field_names(), fields);
            assert_eq!(collect_ids(&result.1), rows);
            if let Some(n) = counts {
                assert_eq!(result.1[0]["n"].as_primitive::<Int64Type>().value(0), n);
                for name in [ROW_ID, ROW_ADDR] {
                    assert!(result.1[0][name].as_primitive::<UInt64Type>().value(0) < 2);
                }
            }
        }
    }

    #[tokio::test]
    async fn test_sql_system_metadata_keeps_explicit_distinct_keys() {
        let batch = ids_batch(vec![1, 1, 2]);
        let ds = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let result = ds
            .sql("SELECT DISTINCT id, _rowid, dataset._rowaddr FROM dataset ORDER BY _rowid")
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(collect_ids(&result), vec![1, 1, 2]);
        assert_eq!(
            result[0].schema().field_names(),
            ["id", "_rowid", "_rowaddr"]
        );
        for column in [ROW_ID, ROW_ADDR] {
            assert_eq!(
                result[0][column]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .as_ref(),
                &[0, 1, 2]
            );
        }
    }

    /// Every fragment has a dictionary of its own, and an `Int8` key addresses 128
    /// values. The fragments have 330 values together, or the same 120, for which
    /// Arrow's merge reports an overflow as well.
    #[rstest]
    #[case::order_by_id("SELECT id, tag FROM dataset ORDER BY id DESC")]
    #[case::order_by_tag("SELECT id, tag FROM dataset ORDER BY tag, id")]
    #[case::limit("SELECT id, tag FROM dataset ORDER BY id LIMIT 300")]
    #[case::join("SELECT a.id, b.tag FROM dataset a JOIN dataset b ON a.id = b.id")]
    #[case::join_filter(
        "SELECT a.id, b.tag FROM dataset a LEFT JOIN dataset b \
         ON a.id = b.id AND a.id <= b.id ORDER BY a.id"
    )]
    #[tokio::test]
    async fn test_sql_gathers_rows_of_different_dictionaries(
        #[case] sql: &str,
        #[values(true, false)] shares_values: bool,
    ) {
        const ROWS_PER_FRAGMENT: i32 = 120;
        let tag = |id: i32| {
            let value = if shares_values {
                (id * 7 + id / ROWS_PER_FRAGMENT * 13) % 120
            } else {
                id
            };
            (id % 11 != 0).then(|| format!("tag-{value}"))
        };
        let batches = (0..3)
            .map(|fragment| {
                let ids = fragment * ROWS_PER_FRAGMENT..(fragment + 1) * ROWS_PER_FRAGMENT;
                let tags = ids.clone().map(tag).collect::<Vec<_>>();
                let tags = tags
                    .iter()
                    .map(|tag| tag.as_deref())
                    .collect::<DictionaryArray<Int8Type>>();
                RecordBatch::try_from_iter_with_nullable([
                    (
                        "id",
                        Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
                        false,
                    ),
                    ("tag", Arc::new(tags) as ArrayRef, true),
                ])
                .unwrap()
            })
            .collect::<Vec<_>>();
        let schema = batches[0].schema();
        let dataset = Dataset::write(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: ROWS_PER_FRAGMENT as usize,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        let batches = dataset
            .sql(sql)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let mut rows = Vec::new();
        for batch in &batches {
            assert_eq!(batch.column(1).data_type(), schema.field(1).data_type());
            let ids = batch.column(0).as_primitive::<Int32Type>();
            let tags = arrow_cast::cast(batch.column(1), &DataType::Utf8).unwrap();
            let tags = tags.as_string::<i32>();
            rows.extend(
                ids.values()
                    .iter()
                    .zip(tags)
                    .map(|(id, tag)| (*id, tag.map(str::to_string))),
            );
        }

        let mut expected = (0..3 * ROWS_PER_FRAGMENT)
            .map(|id| (id, tag(id)))
            .collect::<Vec<_>>();
        if sql.contains("DESC") {
            expected.reverse();
        } else if sql.contains("ORDER BY tag") {
            // Nulls are last.
            expected.sort_by_key(|(id, tag)| (tag.is_none(), tag.clone(), *id));
        } else if sql.contains("LIMIT") {
            expected.truncate(300);
        } else if !sql.contains("ORDER BY") {
            rows.sort();
        }
        assert_eq!(rows, expected);
    }

    #[tokio::test]
    async fn test_sql_batch_size() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset(
                "memory://test_sql_batch_size",
                FragmentCount::from(2),
                FragmentRowCount::from(25),
            )
            .await
            .unwrap();

        let batches = ds
            .sql("SELECT x FROM dataset")
            .batch_size(7)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();

        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 50);
        assert!(batches.iter().all(|batch| batch.num_rows() <= 7));
    }

    #[tokio::test]
    async fn test_sql_rejects_invalid_batch_size() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset(
                "memory://test_sql_rejects_invalid_batch_size",
                FragmentCount::from(1),
                FragmentRowCount::from(3),
            )
            .await
            .unwrap();

        for batch_size in [0, u32::MAX as usize + 1] {
            let error = ds
                .sql("SELECT x FROM dataset")
                .batch_size(batch_size)
                .build()
                .await
                .err()
                .expect("invalid batch size should be rejected");
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(
                error
                    .to_string()
                    .contains(&format!("batch_size must be between 1 and {}", u32::MAX))
            );
        }
    }

    #[tokio::test]
    async fn test_sql_batch_size_bytes_overrides_dataset_default() {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "x",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1000))],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let dataset = DatasetBuilder::from_uri(&test_dir)
            .with_read_params(ReadParams {
                file_reader_options: Some(FileReaderOptions {
                    batch_size_bytes: Some(8_000),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let batches = dataset
            .sql("SELECT x FROM dataset")
            .batch_size_bytes(64)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();

        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            1000
        );
        assert!(batches.iter().all(|batch| batch.num_rows() <= 16));
    }

    #[tokio::test]
    async fn test_sql_blob_all_binary() {
        let schema = Arc::new(ArrowSchema::new(vec![blob_field("blob", true)]));
        let mut blobs = BlobArrayBuilder::new(2);
        blobs.push_bytes(b"foo").unwrap();
        blobs.push_bytes(b"bar").unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://test_sql_blob_all_binary",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let batches = dataset
            .sql("SELECT blob FROM dataset")
            .blob_handling(BlobHandling::AllBinary)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let blobs = batches[0].column(0).as_binary::<i64>();
        assert_eq!(blobs.value(0), b"foo");
        assert_eq!(blobs.value(1), b"bar");

        // Expressions over the blob column require the planner to see the
        // materialized LargeBinary type instead of the blob descriptor struct.
        let batches = dataset
            .sql("SELECT blob = X'666f6f' FROM dataset")
            .blob_handling(BlobHandling::AllBinary)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let is_foo = batches[0].column(0).as_boolean();
        assert!(is_foo.value(0));
        assert!(!is_foo.value(1));

        let batches = dataset
            .sql("SELECT blob, _rowid, _rowaddr FROM dataset")
            .with_row_id(true)
            .with_row_addr(true)
            .blob_handling(BlobHandling::AllBinary)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let batch = &batches[0];
        let blobs = batch.column(0).as_binary::<i64>();
        assert_eq!(blobs.value(0), b"foo");
        assert_eq!(blobs.value(1), b"bar");
        let row_ids = batch.column(1).as_primitive::<UInt64Type>();
        assert_eq!(row_ids.value(0), 0);
        assert_eq!(row_ids.value(1), 1);
        let row_addrs = batch.column(2).as_primitive::<UInt64Type>();
        assert_eq!(row_addrs.value(0), 0);
        assert_eq!(row_addrs.value(1), 1);
    }

    async fn make_nullable_blob_v2_dataset() -> Dataset {
        let mut field = blob_field("blob", true);
        field
            .metadata_mut()
            .insert("fixture".into(), "blob-sql".into());
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let mut blobs = BlobArrayBuilder::new(12);
        for _ in 0..4 {
            blobs.push_bytes(b"payload").unwrap();
            blobs.push_null().unwrap();
            blobs.push_bytes(b"").unwrap();
        }
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://test_sql_nullable_blob_v2",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 4,
                max_rows_per_group: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.count_fragments(), 3);
        dataset
    }

    #[rstest]
    #[case::unfiltered("", (12, 8))]
    #[case::extension("WHERE arrow_metadata(blob, 'ARROW:extension:name') = 'lance.blob.v2'", (12, 8))]
    #[case::annotation("WHERE arrow_metadata(blob, 'fixture') = 'blob-sql'", (12, 8))]
    #[case::non_matching_annotation("WHERE arrow_metadata(blob, 'fixture') = 'other'", (0, 0))]
    #[tokio::test]
    async fn test_sql_count_nullable_blob_v2(
        #[case] predicate: &str,
        #[case] expected: (i64, i64),
    ) {
        let dataset = make_nullable_blob_v2_dataset().await;
        let sql =
            format!("SELECT COUNT(*) AS total, COUNT(blob) AS present FROM dataset {predicate}");
        let batches = dataset
            .sql(&sql)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        assert_eq!(
            batches[0]["total"].as_primitive::<Int64Type>().value(0),
            expected.0
        );
        assert_eq!(
            batches[0]["present"].as_primitive::<Int64Type>().value(0),
            expected.1
        );
    }

    #[tokio::test]
    async fn test_sql_exports_blob_v2_descriptors() {
        let dataset = make_nullable_blob_v2_dataset().await;
        // Expressions see the logical metadata. Arrow consumers receive the
        // physical descriptor, including when a query nests it in a struct.
        let batches = dataset
            .sql(
                "SELECT arrow_metadata(blob, 'ARROW:extension:name') AS ext, blob, \
                 named_struct('v', blob) AS nested FROM dataset LIMIT 1",
            )
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let result = &batches[0];
        assert_eq!(
            result["ext"].as_string::<i32>().value(0),
            lance_arrow::BLOB_V2_EXT_NAME
        );
        for descriptor in [
            result.schema().field_with_name("blob").unwrap(),
            result["nested"].as_struct().fields()[0].as_ref(),
        ] {
            assert!(
                !descriptor
                    .metadata()
                    .contains_key(lance_arrow::ARROW_EXT_NAME_KEY)
            );
            assert!(
                matches!(descriptor.data_type(), arrow_schema::DataType::Struct(children) if children.find("size").is_some())
            );
        }
    }

    #[tokio::test]
    async fn test_sql_count() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .col("y", array::step_custom::<Int32Type>(0, 2))
            .into_dataset(
                "memory://test_sql_dataset",
                FragmentCount::from(10),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        let results = ds
            .sql("SELECT COUNT(*) FROM foo")
            .table_name("foo")
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(results.len(), 1);
        let results = results.into_iter().next().unwrap();
        pretty_assertions::assert_eq!(results.num_columns(), 1);
        pretty_assertions::assert_eq!(results.num_rows(), 1);
        pretty_assertions::assert_eq!(results.column(0).as_primitive::<Int64Type>().value(0), 100);

        let results = ds
            .sql("SELECT COUNT(*) FROM foo where y >= 100")
            .table_name("foo")
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(results.len(), 1);
        let results = results.into_iter().next().unwrap();
        pretty_assertions::assert_eq!(results.num_columns(), 1);
        pretty_assertions::assert_eq!(results.num_rows(), 1);
        pretty_assertions::assert_eq!(results.column(0).as_primitive::<Int64Type>().value(0), 50);
    }

    #[rstest]
    #[case::row_id(false, ROW_ID)]
    #[case::row_addr(false, ROW_ADDR)]
    #[case::stable_row_id(true, ROW_ID)]
    #[case::stable_row_addr(true, ROW_ADDR)]
    #[tokio::test]
    async fn test_sql_count_row_selection(#[case] stable_row_ids: bool, #[case] column: &str) {
        // Both predicates take the row-selection path while COUNT(*) requests
        // no data fields.
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_dataset_with_params(
                "memory://",
                FragmentCount::from(4),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: stable_row_ids,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // A stable row id is the row's position here, which differs from its
        // address outside fragment 0
        let keys = [(0, 0), (0, 1), (3, 5)].map(|(fragment_id, row_offset)| {
            let key = if stable_row_ids && column == ROW_ID {
                u64::from(fragment_id * 10 + row_offset)
            } else {
                u64::from(RowAddress::new_from_parts(fragment_id, row_offset))
            };
            key.to_string()
        });
        let results = ds
            .sql(&format!(
                "SELECT COUNT(*) FROM foo WHERE {column} IN ({})",
                keys.join(", ")
            ))
            .table_name("foo")
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(results.len(), 1);
        pretty_assertions::assert_eq!(results[0].column(0).as_primitive::<Int64Type>().value(0), 3);
    }

    #[tokio::test]
    async fn test_explain() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .col("y", array::step_custom::<Int32Type>(0, 2))
            .into_dataset(
                "memory://test_sql_dataset",
                FragmentCount::from(10),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        let results = ds
            .sql("EXPLAIN SELECT * FROM foo where y >= 100")
            .table_name("foo")
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let results = results.into_iter().next().unwrap();

        let plan = format!("{:?}", results);
        let expected_pattern = r#"...columns: [StringArray
[
  "logical_plan",
  "physical_plan",
], StringArray
[
  "TableScan: foo projection=[x, y], full_filters=[foo.y >= Int32(100)]",
  "ProjectionExec: expr=[x@0 as x, y@1 as y]\n  CooperativeExec\n    LanceRead: uri=test_sql_dataset/data, projection=[x, y], num_fragments=10, range_before=None, range_after=None, row_id=true, row_addr=false, full_filter=y >= Int32(100), refine_filter=y >= Int32(100)\n",
]], row_count: 2 }"#;
        assert_string_matches(&plan, expected_pattern).unwrap();
    }

    #[tokio::test]
    async fn test_analyze() {
        let ds = gen_batch()
            .col("x", array::step::<Int32Type>())
            .col("y", array::step_custom::<Int32Type>(0, 2))
            .into_dataset(
                "memory://test_sql_dataset",
                FragmentCount::from(10),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        let results = ds
            .sql("EXPLAIN ANALYZE SELECT * FROM foo where y >= 100")
            .table_name("foo")
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let results = results.into_iter().next().unwrap();

        let plan = format!("{:?}", results);
        let expected_pattern = r#"...columns: [StringArray
[
  "Plan with Metrics",
], StringArray
[
  "ProjectionExec: expr=[x@0 as x, y@1 as y], metrics=[output_rows=50, elapsed_compute=...]\n  CooperativeExec, metrics=[]\n    LanceRead: uri=test_sql_dataset/data, projection=[x, y], num_fragments=..., range_before=None, range_after=None, row_id=true, row_addr=false, full_filter=y >= Int32(100), refine_filter=y >= Int32(100), metrics=[output_rows=..., elapsed_compute=..., fragments_scanned=..., ranges_scanned=..., rows_scanned=..., bytes_read=..., iops=..., requests=..., decode_time=..., task_wait_time=...]\n",
]], row_count: 1 }"#;
        assert_string_matches(&plan, expected_pattern).unwrap();
        // The timers must run on the executed path, not just be registered.
        assert!(!plan.contains("task_wait_time=0ns"), "{plan}");
        assert!(!plan.contains("decode_time=0ns"), "{plan}");
    }

    #[tokio::test]
    async fn test_nested_json_access() {
        let json_rows = vec![
            Some(r#"{"user": {"profile": {"name": "Alice", "settings": {"theme": "dark"}}}}"#),
            Some(r#"{"user": {"profile": {"name": "Bob", "settings": {"theme": "light"}}}}"#),
        ];
        let json_array = StringArray::from(json_rows);
        let id_array = Int32Array::from(vec![1, 2]);

        let mut metadata = HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("data", DataType::Utf8, true).with_metadata(metadata),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(id_array), Arc::new(json_array)],
        )
        .unwrap();

        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
        let ds = Dataset::write(reader, "memory://test_nested_json_access", None)
            .await
            .unwrap();

        let results = ds
            .sql(
                "SELECT id FROM dataset WHERE \
                 json_get_string(json_get(json_get(data, 'user'), 'profile'), 'name') = 'Alice'",
            )
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let batch = results.into_iter().next().unwrap();
        pretty_assertions::assert_eq!(batch.num_rows(), 1);
        pretty_assertions::assert_eq!(batch.num_columns(), 1);
        pretty_assertions::assert_eq!(batch.column(0).as_primitive::<Int32Type>().value(0), 1);

        let results = ds
            .sql(
                "SELECT id FROM dataset WHERE \
                 json_extract(data, '$.user.profile.settings.theme') = '\"dark\"'",
            )
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let batch = results.into_iter().next().unwrap();
        pretty_assertions::assert_eq!(batch.num_rows(), 1);
        pretty_assertions::assert_eq!(batch.num_columns(), 1);
        pretty_assertions::assert_eq!(batch.column(0).as_primitive::<Int32Type>().value(0), 1);
    }

    /// A dataset with an `id` column = 0..=99 across 10 fragments (for the register-table tests below).
    async fn ids_dataset(uri: &str) -> Dataset {
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_dataset(uri, FragmentCount::from(10), FragmentRowCount::from(10))
            .await
            .unwrap()
    }

    /// A one-batch relation `(id: Int32)` from `ids`.
    fn ids_batch(ids: Vec<i32>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(ids))]).unwrap()
    }

    fn collect_ids(batches: &[RecordBatch]) -> Vec<i32> {
        batches
            .iter()
            .flat_map(|b| b["id"].as_primitive::<Int32Type>().values().to_vec())
            .collect()
    }

    #[tokio::test]
    async fn test_sql_register_arrow() {
        let ds = ids_dataset("memory://test_sql_register_arrow").await;

        // Semi-join against a registered in-memory relation; 200 is absent from the dataset.
        let results = ds
            .sql("SELECT id FROM t WHERE id IN (SELECT id FROM ids) ORDER BY id")
            .table_name("t")
            .register_arrow("ids", vec![ids_batch(vec![5, 10, 42, 200])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        // 200 is dropped (not in the dataset); the rest are the intersection, in order.
        pretty_assertions::assert_eq!(collect_ids(&results), vec![5, 10, 42]);

        // The registered relation is also selectable directly.
        let counted = ds
            .sql("SELECT count(*) AS n FROM ids")
            .table_name("t")
            .register_arrow("ids", vec![ids_batch(vec![5, 10, 42, 200])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(counted[0]["n"].as_primitive::<Int64Type>().value(0), 4);

        // Registering the same name twice: the later relation replaces the earlier one.
        let dup = ds
            .sql("SELECT id FROM ids ORDER BY id")
            .table_name("t")
            .register_arrow("ids", vec![ids_batch(vec![1, 2])])
            .unwrap()
            .register_arrow("ids", vec![ids_batch(vec![7, 8, 9])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(collect_ids(&dup), vec![7, 8, 9]);

        // register_arrow with no batches cannot derive a schema, so it returns an InvalidInput error.
        let err = ds
            .sql("SELECT 1")
            .table_name("t")
            .register_arrow("ids", vec![])
            .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains("schema"),
            "message should mention the missing schema: {err}"
        );
    }

    #[tokio::test]
    async fn test_sql_register_table_provider() {
        let ds = ids_dataset("memory://test_sql_register_table_provider").await;
        let schema = ids_batch(vec![]).schema();

        // The general path: register any TableProvider (here a MemTable) and join it.
        let table = Arc::new(
            MemTable::try_new(schema.clone(), vec![vec![ids_batch(vec![7, 88])]]).unwrap(),
        );
        let results = ds
            .sql("SELECT id FROM t WHERE id IN (SELECT id FROM ids) ORDER BY id")
            .table_name("t")
            .register_table("ids", table)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(collect_ids(&results), vec![7, 88]);

        // An empty registered relation is a valid table (schema, zero rows), so the semi-join returns zero rows
        // rather than a "table not found" error. (`vec![vec![]]` is one partition with no batches; MemTable
        // requires at least one partition.)
        let empty = Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap());
        let results = ds
            .sql("SELECT id FROM t WHERE id IN (SELECT id FROM ids)")
            .table_name("t")
            .register_table("ids", empty)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(collect_ids(&results), Vec::<i32>::new());

        // A blank relation name is rejected when the query is built.
        let blank = Arc::new(MemTable::try_new(ids_batch(vec![]).schema(), vec![vec![]]).unwrap());
        let err = ds
            .sql("SELECT 1")
            .table_name("t")
            .register_table("  ", blank)
            .build()
            .await
            .err()
            .expect("expected an error for a blank table name");
        assert!(
            matches!(&err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains("non-empty"),
            "message should mention the empty name: {err}"
        );
    }

    /// DataFusion parses a registered name as a SQL identifier and resolves it to a
    /// catalog.schema.table slot, so two spellings of the same table are one registration and the
    /// later one wins.
    #[rstest]
    #[case::later_lowercase("IDs", "ids")]
    #[case::later_mixed_case("ids", "IDs")]
    #[case::later_quoted("ids", "\"ids\"")]
    #[case::later_schema_qualified("ids", "public.ids")]
    #[case::earlier_fully_qualified("datafusion.public.ids", "ids")]
    #[case::both_qualified("public.IDs", "datafusion.public.ids")]
    #[tokio::test]
    async fn test_sql_register_duplicate_name_resolution(
        #[case] first: &str,
        #[case] second: &str,
    ) {
        let ds = ids_dataset("memory://").await;

        let results = ds
            .sql("SELECT id FROM ids ORDER BY id")
            .table_name("t")
            .register_arrow(first, vec![ids_batch(vec![1, 2])])
            .unwrap()
            .register_arrow(second, vec![ids_batch(vec![7, 8, 9])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(collect_ids(&results), vec![7, 8, 9]);
    }

    #[tokio::test]
    async fn test_sql_register_quoted_name_keeps_case() {
        let ds = ids_dataset("memory://").await;

        // A quoted identifier is not lowercased, so `"IDs"` and `ids` are two different tables and
        // both stay registered.
        let results = ds
            .sql(r#"SELECT id FROM "IDs" UNION ALL SELECT id FROM ids ORDER BY id"#)
            .table_name("t")
            .register_arrow(r#""IDs""#, vec![ids_batch(vec![1, 2])])
            .unwrap()
            .register_arrow("ids", vec![ids_batch(vec![7, 8, 9])])
            .unwrap()
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        pretty_assertions::assert_eq!(collect_ids(&results), vec![1, 2, 7, 8, 9]);
    }

    /// A registered name that resolves to the query's own table name would shadow the dataset, so
    /// it is rejected instead of reaching DataFusion's opaque "table already exists" error.
    #[rstest]
    #[case::exact("t")]
    #[case::different_case("T")]
    #[case::quoted("\"t\"")]
    #[tokio::test]
    async fn test_sql_register_collides_with_table_name(#[case] name: &str) {
        let ds = ids_dataset("memory://").await;

        let err = ds
            .sql("SELECT id FROM t")
            .table_name("t")
            .register_arrow(name, vec![ids_batch(vec![1, 2])])
            .unwrap()
            .build()
            .await
            .err()
            .expect("expected an error for a name colliding with the query's table name");
        assert!(
            matches!(&err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains(name) && message.contains("table name 't'"),
            "message should name the registered table and the query table: {message}"
        );
    }

    /// System-column injection must only target the registered dataset provider.
    /// A query whose top-level scan is an extra provider's ordinary `_rowid` /
    /// `_rowaddr` columns must not gain them as dataset system identifiers.
    #[tokio::test]
    async fn test_sql_register_arrow_extra_only_not_injected_as_system_columns() {
        let ds = ids_dataset("memory://test_sql_register_arrow_extra_system_columns").await;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![7, 8])),
                Arc::new(UInt64Array::from(vec![70, 80])),
                Arc::new(UInt64Array::from(vec![700, 800])),
            ],
        )
        .unwrap();
        let extra: Arc<dyn TableProvider> =
            Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap());

        // The top-level scan comes from the extra provider, so requesting a
        // dataset row id/address must not append the extra provider's ordinary
        // system-like columns.
        let results = ds
            .sql("SELECT id FROM extra ORDER BY id")
            .table_name("t")
            .register_table("extra", Arc::clone(&extra))
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let names: Vec<String> = results[0]
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        pretty_assertions::assert_eq!(names, vec!["id".to_string()]);
        pretty_assertions::assert_eq!(collect_ids(&results), vec![7, 8]);

        // Ordinary extra-table columns with system-like names remain directly
        // selectable.
        let results = ds
            .sql("SELECT _rowid, _rowaddr FROM extra ORDER BY _rowid")
            .table_name("t")
            .register_table("extra", extra)
            .with_row_id(true)
            .with_row_addr(true)
            .build()
            .await
            .unwrap()
            .into_batch_records()
            .await
            .unwrap();
        let batch = &results[0];
        pretty_assertions::assert_eq!(
            batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec(),
            vec![70, 80]
        );
        pretty_assertions::assert_eq!(
            batch[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec(),
            vec![700, 800]
        );
    }

    /// A malformed query is user error and must surface as [`Error::InvalidInput`]
    /// so that bindings and servers can map it to a client error rather than a
    /// generic failure.
    ///
    /// The cases differ in how DataFusion reports them: a syntax error is a
    /// `SQL` error, an unknown function is a `Plan` error wrapped in
    /// `Diagnostic`, and a subscript on a non-struct column is `exec_err!`
    /// wrapped in `Context`. Only the first is classified as user input on its
    /// own; the other two would otherwise read as internal failures.
    #[rstest]
    #[case::syntax_error("SELEC id FROM dataset", "found: SELEC at")]
    #[case::unknown_function(
        "SELECT id FROM dataset WHERE no_such_function(data) = 'Alice'",
        "no_such_function"
    )]
    #[case::subscript_on_json_column(
        "SELECT id FROM dataset WHERE data['user'] = 'Alice'",
        "Cannot access field"
    )]
    #[tokio::test]
    async fn test_sql_malformed_query_is_invalid_input(
        #[case] sql: &str,
        #[case] expected_message: &str,
    ) {
        let mut metadata = HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("data", DataType::Utf8, true).with_metadata(metadata),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec![Some(r#"{"user": "Alice"}"#)])),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let ds = Dataset::write(reader, "memory://test_sql_malformed_query", None)
            .await
            .unwrap();

        let result = async { ds.sql(sql).build().await?.into_batch_records().await }.await;
        let Err(error) = result else {
            panic!("expected `{sql}` to fail");
        };
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        assert!(
            error.to_string().contains(expected_message),
            "expected the message to name {expected_message:?}, got: {error}"
        );
    }

    /// `LanceTableProvider::scan` runs during physical planning and reports
    /// every Lance failure as `DataFusionError::External`. Lance raises
    /// [`Error::Execution`] for its own internal failures, which is the one
    /// category `planning_error` re-classifies, so these must be recognized as
    /// Lance's own and left alone rather than blamed on the query.
    #[test]
    fn test_planning_error_keeps_lance_error_category() {
        let df_error = DataFusionError::Context(
            "while scanning".to_string(),
            Box::new(DataFusionError::from(Error::execution(
                "failed to create spill file",
            ))),
        );

        match planning_error(df_error) {
            Error::Execution { message, .. } => assert!(
                message.contains("failed to create spill file"),
                "expected the original message, got: {message}"
            ),
            other => panic!("expected the original execution error, got {other:?}"),
        }
    }

    /// A failure that is neither the caller's fault nor Lance's own — DataFusion
    /// hitting a resource limit while planning — must not be reported as a
    /// malformed query just because it surfaced during planning.
    #[test]
    fn test_planning_error_keeps_internal_datafusion_error() {
        let df_error = DataFusionError::Context(
            "while planning".to_string(),
            Box::new(DataFusionError::ResourcesExhausted(
                "failed to allocate memory".to_string(),
            )),
        );

        let error = planning_error(df_error);
        assert!(
            !matches!(error, Error::InvalidInput { .. }),
            "expected the error not to be blamed on the query, got {error:?}"
        );
    }
}
