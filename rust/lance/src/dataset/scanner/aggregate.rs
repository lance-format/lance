// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Aggregate expression construction and physical aggregation planning.
//!
//! [`AggregateExpr`] and [`AggregateExprBuilder`] keep grouping and aggregate
//! expressions in one representation, while the `Scanner` implementation
//! lowers them without changing null, empty-input, or ordering semantics.
//! Integration coverage lives in `dataset/tests/dataset_aggregate.rs`.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_row::{RowConverter, SortField};
use arrow_schema::{DataType, Schema as ArrowSchema, SchemaRef, SortOptions};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRewriter};
use datafusion::common::{Column, DFSchema, TableReference};
use datafusion::functions::utils::make_scalar_function;
use datafusion::functions_aggregate::{
    self,
    average::Avg,
    count::Count,
    first_last::{FirstValue, LastValue},
    min_max::{Max, Min},
    sum::Sum,
};
use datafusion::logical_expr::{Expr, lit};
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion_expr::execution_props::ExecutionProps;
use datafusion_expr::expr::{AggregateFunction, Sort};
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{AggregateUDF, ExprSchemable, Volatility, create_udf};
use datafusion_physical_expr::aggregate::{AggregateFunctionExpr, LoweredAggregateBuilder};
use datafusion_physical_expr::{PhysicalExpr, create_physical_expr};
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_datafusion::aggregate::Aggregate;

use crate::{Error, Result};

use super::Scanner;

mod accumulators;
mod ordered_collection;
mod tuple_count;

use ordered_collection::OrderedCollection;

/// Aggregate expression from Substrait or DataFusion.
#[derive(Debug, Clone)]
pub enum AggregateExpr {
    #[cfg(feature = "substrait")]
    Substrait(Vec<u8>),
    Datafusion {
        group_by: Vec<Expr>,
        aggregates: Vec<Expr>,
    },
}

impl AggregateExpr {
    /// Create a new builder for aggregate expressions.
    ///
    /// # Example
    /// ```
    /// # use lance::dataset::scanner::AggregateExpr;
    /// let agg = AggregateExpr::builder()
    ///     .group_by("category")
    ///     .count_star().alias("total_count")
    ///     .count_distinct("customer").alias("customers")
    ///     .sum("amount").alias("total_amount")
    ///     .avg("price")
    ///     .build();
    /// ```
    pub fn builder() -> AggregateExprBuilder<false> {
        AggregateExprBuilder::new()
    }

    /// Create from a Substrait plan rooted at an aggregate. Omit its input
    /// or use a read of the scanned table that preserves field positions.
    /// Apply WHERE with [`Scanner::filter`] and keep per-measure filters in the plan.
    /// Only global aggregation and a single grouping set are supported.
    /// Output mappings may reorder grouping keys and select or reorder measures.
    /// Keep all grouping keys before measures; repeated fields and empty outputs
    /// require a separate projection after the scan.
    #[cfg(feature = "substrait")]
    pub fn substrait(bytes: impl Into<Vec<u8>>) -> Self {
        Self::Substrait(bytes.into())
    }

    /// Create from DataFusion expressions.
    /// Use `.alias()` on expressions to set output column names.
    pub fn datafusion(group_by: Vec<Expr>, aggregates: Vec<Expr>) -> Self {
        Self::Datafusion {
            group_by,
            aggregates,
        }
    }

    /// Parse into a unified Aggregate structure.
    ///
    /// For Substrait, this parses the bytes into DataFusion expressions.
    /// For DataFusion, this resolves the names from the builder and wraps the expressions.
    ///
    /// The schema is used to resolve field references and names from the builder.
    pub(super) fn parse(self, schema: Arc<ArrowSchema>) -> Result<Aggregate> {
        match self {
            #[cfg(feature = "substrait")]
            Self::Substrait(bytes) => {
                use lance_datafusion::exec::{LanceExecutionOptions, get_session_context};
                use lance_datafusion::substrait::parse_substrait_aggregate;

                let ctx = get_session_context(&LanceExecutionOptions::default());
                parse_substrait_aggregate(&bytes, schema, &ctx.state())
                    .now_or_never()
                    .expect("could not parse the Substrait aggregate in a synchronous fashion")
            }
            Self::Datafusion {
                group_by,
                aggregates,
            } => {
                let resolve = |exprs: Vec<Expr>| {
                    exprs
                        .into_iter()
                        .map(|expr| resolve_builder_columns(expr, &schema))
                        .collect::<Result<Vec<_>>>()
                };
                Ok(Aggregate::new(resolve(group_by)?, resolve(aggregates)?))
            }
        }
    }
}

/// Marks a column whose name from the builder has not been compared with a schema.
const UNRESOLVED: &str = "lance: unresolved builder column";

/// Refer to a column by the name given to the builder. Without a schema, a name
/// such as `UserId` can be the exact name or a SQL identifier for `userid`.
fn builder_column(name: impl Into<String>) -> Expr {
    let name = name.into();
    let identifier = Column::from(name.as_str());
    if identifier == Column::from_name(name.as_str()) {
        Expr::Column(identifier)
    } else {
        Expr::Column(Column::new(Some(TableReference::bare(UNRESOLVED)), name))
    }
}

/// Keep a name from the builder that `schema` has, and read any other as a SQL
/// identifier. Columns of expressions that the caller made are already resolved.
fn resolve_builder_columns(expr: Expr, schema: &ArrowSchema) -> Result<Expr> {
    Ok(expr
        .transform(|expr| match expr {
            Expr::Column(column)
                if column.relation.as_ref().map(|r| r.table()) == Some(UNRESOLVED) =>
            {
                let has = |name: &str| schema.field_with_name(name).is_ok();
                let identifier = Column::from(column.name.as_str());
                // The exact name only wins over another case of it. `"UserId"` still
                // means `UserId`, also if a column has the quotes in its name.
                let differs_in_case = identifier.name.eq_ignore_ascii_case(&column.name);
                let sql_name = identifier.relation.is_none() && has(&identifier.name);
                let column = if has(&column.name) && (differs_in_case || !sql_name) {
                    Column::from_name(column.name)
                } else {
                    identifier
                };
                Ok(Transformed::yes(Expr::Column(column)))
            }
            _ => Ok(Transformed::no(expr)),
        })?
        .data)
}

/// Builder for creating aggregate expressions without using DataFusion or Substrait directly.
///
/// Pass a column name exactly as the dataset has it, such as `UserId`. A name the
/// dataset does not have is read as a SQL identifier: lowercase, unless it is quoted.
/// A quoted name means the column without the quotes if the dataset has one.
///
/// An output column without an alias is named after the column that was read, such as
/// `sum(UserId)`. Use `alias` to look up a result by a name of your own.
///
/// The const generic `HAS_PENDING` tracks whether there's a pending aggregate that can be aliased.
/// When `HAS_PENDING` is `true`, the last item in `aggregates` is the pending aggregate.
#[derive(Debug, Clone)]
pub struct AggregateExprBuilder<const HAS_PENDING: bool> {
    group_by: Vec<Expr>,
    aggregates: Vec<Expr>,
}

impl Default for AggregateExprBuilder<false> {
    fn default() -> Self {
        Self {
            group_by: Vec::new(),
            aggregates: Vec::new(),
        }
    }
}

impl AggregateExprBuilder<false> {
    /// Create a new builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build the aggregate expression.
    pub fn build(self) -> AggregateExpr {
        AggregateExpr::Datafusion {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }
}

impl<const HAS_PENDING: bool> AggregateExprBuilder<HAS_PENDING> {
    /// Add a column to group by.
    ///
    /// Multiple invocations will add to the list (not replace it).
    /// E.g. `.group_by("x").group_by("y")` will group by both `x` and `y`.
    pub fn group_by(mut self, column: impl Into<String>) -> AggregateExprBuilder<false> {
        self.group_by.push(builder_column(column));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add multiple columns to group by.
    ///
    /// Multiple invocations will add to the list (not replace it).
    /// E.g. `.group_by("x").group_by_columns(["y", "z"])` will group by `x`, `y`, and `z`.
    pub fn group_by_columns(
        mut self,
        columns: impl IntoIterator<Item = impl Into<String>>,
    ) -> AggregateExprBuilder<false> {
        for column in columns {
            self.group_by.push(builder_column(column));
        }
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add COUNT(*) aggregate that counts all rows.
    pub fn count_star(mut self) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(functions_aggregate::count::count(lit(1)));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add COUNT(column) aggregate.
    ///
    /// Unlike `count_star`, this will only count the number of rows where `column`
    /// is not NULL.
    pub fn count(mut self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(functions_aggregate::count::count(builder_column(column)));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add SUM(column) aggregate.
    pub fn sum(mut self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(functions_aggregate::sum::sum(builder_column(column)));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add AVG(column) aggregate.
    pub fn avg(mut self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(functions_aggregate::average::avg(builder_column(column)));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add MIN(column) aggregate.
    pub fn min(mut self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(functions_aggregate::min_max::min(builder_column(column)));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Add MAX(column) aggregate.
    pub fn max(mut self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(functions_aggregate::min_max::max(builder_column(column)));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Count distinct non-null values per group. See [`AggregateExpr::builder`].
    pub fn count_distinct(self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.distinct(functions_aggregate::count::count_udaf(), [column])
    }

    /// Count distinct tuples per group, skipping rows with a null in any argument.
    /// For one column, use [`Self::count_distinct`].
    ///
    /// ```
    /// # use lance::dataset::scanner::AggregateExpr;
    /// let agg = AggregateExpr::builder()
    ///     .count_distinct_columns("shop", "customer", []).alias("pairs")
    ///     .count_distinct_columns("shop", "customer", ["day"]).alias("visits")
    ///     .build();
    /// ```
    pub fn count_distinct_columns<S: Into<String>>(
        self,
        first: S,
        second: S,
        rest: impl IntoIterator<Item = S>,
    ) -> AggregateExprBuilder<true> {
        self.distinct(
            functions_aggregate::count::count_udaf(),
            [first, second].into_iter().chain(rest),
        )
    }

    /// Sum each distinct non-null value once per group.
    pub fn sum_distinct(self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.distinct(functions_aggregate::sum::sum_udaf(), [column])
    }

    /// Average the distinct non-null values per group. As in a single scan,
    /// integer inputs are converted to `Float64` before deduplication.
    pub fn avg_distinct(self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.distinct(functions_aggregate::average::avg_udaf(), [column])
    }

    /// Add `MIN(DISTINCT column)`. Duplicates do not affect the minimum.
    pub fn min_distinct(self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.distinct(functions_aggregate::min_max::min_udaf(), [column])
    }

    /// Add `MAX(DISTINCT column)`. Duplicates do not affect the maximum.
    pub fn max_distinct(self, column: impl Into<String>) -> AggregateExprBuilder<true> {
        self.distinct(functions_aggregate::min_max::max_udaf(), [column])
    }

    fn distinct(
        mut self,
        function: Arc<AggregateUDF>,
        columns: impl IntoIterator<Item = impl Into<String>>,
    ) -> AggregateExprBuilder<true> {
        self.aggregates
            .push(Expr::AggregateFunction(AggregateFunction::new_udf(
                function,
                columns.into_iter().map(builder_column).collect(),
                true,
                None,
                vec![],
                None,
            )));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }
}

impl AggregateExprBuilder<true> {
    /// Set an alias for the pending aggregate (the last added aggregate).
    pub fn alias(mut self, name: impl Into<String>) -> AggregateExprBuilder<false> {
        let pending = self.aggregates.pop().expect("pending aggregate must exist");
        self.aggregates.push(pending.alias(name.into()));
        AggregateExprBuilder {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }

    /// Build the aggregate expression.
    pub fn build(self) -> AggregateExpr {
        AggregateExpr::Datafusion {
            group_by: self.group_by,
            aggregates: self.aggregates,
        }
    }
}

// A group can exceed the 32-bit offset limit for values or ordering keys
// even when each input batch fits.
fn wide_state_type(input: &DataType) -> Option<DataType> {
    match input {
        DataType::Utf8 => Some(DataType::LargeUtf8),
        DataType::Binary => Some(DataType::LargeBinary),
        DataType::Dictionary(keys, values) => {
            wide_state_type(values).map(|wide| DataType::Dictionary(keys.clone(), Box::new(wide)))
        }
        _ => None,
    }
}

fn contains_union(data_type: &DataType) -> bool {
    match data_type {
        DataType::Union(..) => true,
        DataType::Struct(fields) => fields.iter().any(|f| contains_union(f.data_type())),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _)
        | DataType::RunEndEncoded(_, f) => contains_union(f.data_type()),
        DataType::Dictionary(_, values) => contains_union(values),
        _ => false,
    }
}

// DataFusion compares arrays within a batch and ScalarValues across batches.
// Nested scalars with null children can compare differently. Encode only
// these keys in Arrow sort order so both comparisons use the same bytes.
fn nested_sort_key(key: Sort, data_type: DataType, mode: AggregateMode) -> Result<Sort> {
    // Arrow 59 orders union type IDs before checking child nulls and does
    // not reverse child values for DESC. Keep the single scan's native key.
    if contains_union(&data_type) {
        if mode == AggregateMode::Partial {
            return Err(Error::not_supported(format!(
                "aggregate split sort keys cannot contain Arrow unions: {data_type}"
            )));
        }
        return Ok(key);
    }
    let options = SortOptions {
        descending: !key.asc,
        nulls_first: key.nulls_first,
    };
    let converter = RowConverter::new(vec![SortField::new_with_options(
        data_type.clone(),
        options,
    )])?;
    let encode = create_udf(
        "lance_sort_key",
        vec![data_type],
        DataType::Binary,
        Volatility::Immutable,
        Arc::new(make_scalar_function(
            move |arrays| {
                Ok(Arc::new(
                    converter.convert_columns(arrays)?.try_into_binary()?,
                ))
            },
            vec![],
        )),
    );
    // Direction and null placement are already encoded in the bytes.
    Ok(encode.call(vec![key.expr]).sort(true, false))
}

// The scanner builds physical expressions without running DataFusion's logical
// analyzer. Coerce scalar operands bottom-up, leaving aggregate signatures and
// the requirement for a Boolean FILTER to the scanner.
fn coerce_scalar_inputs(expr: &Expr, schema: &DFSchema) -> Result<Expr> {
    let mut rewriter = TypeCoercionRewriter::new(schema);
    Ok(expr
        .clone()
        .transform_up(|expr| match expr {
            Expr::AggregateFunction(_) => Ok(Transformed::no(expr)),
            _ => rewriter.f_up(expr),
        })?
        .data)
}

impl Scanner {
    /// Create an execution plan with aggregation.
    ///
    /// Requires `aggregate()` to be called first.
    #[deprecated(note = "Use create_plan() instead, which now applies aggregate automatically")]
    pub fn create_aggregate_plan(&self) -> BoxFuture<'_, Result<Arc<dyn ExecutionPlan>>> {
        async move {
            if self.aggregate.is_none() {
                return Err(Error::invalid_input(
                    "create_aggregate_plan called but no aggregate was set",
                ));
            }
            // create_plan() now applies aggregate automatically when set
            self.create_plan().await
        }
        .boxed()
    }

    pub(super) fn aggregate_exec(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        agg: &Aggregate,
        mode: AggregateMode,
    ) -> Result<AggregateExec> {
        let schema = plan.schema();
        let df_schema = DFSchema::try_from(schema.as_ref().clone())?;

        let group_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = agg
            .group_by
            .iter()
            .map(|expr| {
                let name = expr.schema_name().to_string();
                let expr = coerce_scalar_inputs(expr, &df_schema)?;
                let physical_expr = create_physical_expr(
                    &expr,
                    &df_schema,
                    &ExecutionProps::default(),
                    &PhysicalPlanningContext::default(),
                )?;
                Ok((physical_expr, name))
            })
            .collect::<Result<_>>()?;

        #[allow(clippy::type_complexity)]
        let aggr_results: Vec<(Arc<AggregateFunctionExpr>, Option<Arc<dyn PhysicalExpr>>)> = agg
            .aggregates
            .iter()
            .map(|expr| self.build_physical_aggregate_expr(expr, &df_schema, &schema, mode))
            .collect::<Result<_>>()?;

        let (aggr_exprs, filters): (Vec<_>, Vec<_>) = aggr_results.into_iter().unzip();

        Ok(AggregateExec::try_new(
            mode,
            PhysicalGroupBy::new_single(group_exprs),
            aggr_exprs,
            filters,
            plan,
            schema,
        )?)
    }

    #[allow(clippy::type_complexity)]
    fn build_physical_aggregate_expr(
        &self,
        expr: &Expr,
        df_schema: &DFSchema,
        input_schema: &SchemaRef,
        mode: AggregateMode,
    ) -> Result<(Arc<AggregateFunctionExpr>, Option<Arc<dyn PhysicalExpr>>)> {
        let inputs = coerce_scalar_inputs(expr, df_schema)?;
        let mut coerced_expr = self.coerce_aggregate_expr(&inputs, df_schema, mode)?;

        // DataFusion includes casts in FILTER and ORDER BY when formatting
        // aggregate names. Keep implicit casts out of the output schema.
        let name = match expr {
            Expr::Alias(alias) => alias.name.clone(),
            _ => expr.schema_name().to_string(),
        };
        let execution_props = ExecutionProps::default();
        let planning_ctx = PhysicalPlanningContext::default();
        // DataFusion 55 can pass ORDER BY keys to the accumulator as extra
        // arguments. Keep them in the display name and validate them before
        // dropping them from the physical inputs of these built-ins.
        let mut inner = &mut coerced_expr;
        while let Expr::Alias(alias) = inner {
            inner = &mut alias.expr;
        }
        if let Expr::AggregateFunction(agg) = inner
            && !agg.params.order_by.is_empty()
        {
            let func = agg.func.inner();
            if func.is::<Count>()
                || func.is::<Avg>()
                || func.is::<Sum>()
                || func.is::<Min>()
                || func.is::<Max>()
                || func.is::<tuple_count::TupleCount>()
                || func.is::<accumulators::ScannerAggregate>()
            {
                for key in &agg.params.order_by {
                    create_physical_expr(&key.expr, df_schema, &execution_props, &planning_ctx)?
                        .data_type(input_schema)?;
                }
                agg.params.order_by.clear();
            } else if func.is::<FirstValue>()
                || func.is::<LastValue>()
                || (func.is::<OrderedCollection>() && !agg.params.distinct)
            {
                // DataFusion's ordered accumulators deduplicate physical keys
                // in LexOrdering, but the input arrays and state fields keep
                // duplicates. Keep the first occurrence with its sort options.
                let mut seen = HashSet::with_capacity(agg.params.order_by.len());
                let mut keys = Vec::with_capacity(agg.params.order_by.len());
                for mut key in agg.params.order_by.drain(..) {
                    let data_type = key.expr.get_type(df_schema)?;
                    let collection = func.is::<OrderedCollection>();
                    if data_type.is_nested()
                        || (collection && matches!(data_type, DataType::Dictionary(..)))
                    {
                        key = nested_sort_key(key, data_type, mode)?;
                    }
                    // A worker materializes all keys for a group in one array.
                    // Widen before deduplication since an explicit cast in the
                    // next key can now be identical to this key.
                    if collection
                        && mode == AggregateMode::Partial
                        && let Some(wide) = wide_state_type(&key.expr.get_type(df_schema)?)
                    {
                        key.expr = key.expr.cast_to(&wide, df_schema)?;
                    }
                    let expr = create_physical_expr(
                        &key.expr,
                        df_schema,
                        &execution_props,
                        &planning_ctx,
                    )?;
                    if seen.insert(expr) {
                        keys.push(key);
                    }
                }
                agg.params.order_by = keys;
            }
        }
        let lowered = LoweredAggregateBuilder::new(
            &coerced_expr,
            df_schema,
            input_schema.as_ref(),
            &execution_props,
            &planning_ctx,
        )
        .with_human_display(expr.human_display().to_string())
        .with_name(name)
        .build()?;
        if lowered.aggregate.fun().inner().is::<OrderedCollection>()
            && lowered.aggregate.is_distinct()
        {
            let args = lowered.aggregate.expressions();
            if !matches!(lowered.aggregate.order_bys(), [key] if key.expr.eq(&args[0])) {
                return Err(Error::invalid_input(format!(
                    "aggregate {expr} with DISTINCT requires ORDER BY on the value expression alone"
                )));
            }
        }
        // Grouped aggregation downcasts its filter directly to a BooleanArray.
        if let Some(filter) = &lowered.filter {
            let ty = filter.data_type(input_schema)?;
            if ty != DataType::Boolean {
                return Err(Error::invalid_input(format!(
                    "aggregate {expr} requires a Boolean FILTER, got {ty}"
                )));
            }
        }
        // Validate distinct and ordered states even when pruning leaves no workers.
        if mode == AggregateMode::Partial
            && (lowered.aggregate.is_distinct() || !lowered.aggregate.order_bys().is_empty())
        {
            lowered.aggregate.create_accumulator().map_err(|err| {
                Error::not_supported(format!("cannot split aggregate {expr}: {err}"))
            })?;
        }
        Ok((lowered.aggregate, lowered.filter))
    }

    /// Apply type coercion to aggregate arguments for UserDefined signature functions.
    ///
    /// Most aggregate functions (SUM, COUNT, MIN, MAX) have explicit type signatures that
    /// DataFusion handles automatically. However, some functions like AVG use UserDefined
    /// type signatures in the Substrait consumer, which means DataFusion doesn't know the
    /// expected input types and won't perform automatic coercion. We must explicitly coerce
    /// arguments to the types returned by `func.coerce_types()`.
    fn coerce_aggregate_expr(
        &self,
        expr: &Expr,
        schema: &DFSchema,
        mode: AggregateMode,
    ) -> Result<Expr> {
        use datafusion::logical_expr::Expr;
        use datafusion::logical_expr::type_coercion::functions::fields_with_udf;

        match expr {
            Expr::AggregateFunction(agg_func) => {
                let func = &agg_func.func;
                let args = &agg_func.params.args;

                let collection = OrderedCollection::for_aggregate(agg_func, expr)?;
                if args.is_empty() {
                    if agg_func.params.distinct {
                        return Err(Error::invalid_input(format!(
                            "DISTINCT aggregate {expr} requires an argument"
                        )));
                    }
                    return Ok(expr.clone());
                }

                let current_fields: Vec<arrow_schema::FieldRef> = args
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        let dt = e.get_type(schema)?;
                        Ok(Arc::new(arrow_schema::Field::new(
                            format!("arg_{i}"),
                            dt,
                            true,
                        )))
                    })
                    .collect::<std::result::Result<_, datafusion::common::DataFusionError>>()?;

                let coerced_fields =
                    fields_with_udf(&current_fields, func.as_ref()).map_err(|err| {
                        if mode == AggregateMode::Partial {
                            Error::not_supported(format!("cannot split aggregate {expr}: {err}"))
                        } else {
                            err.into()
                        }
                    })?;
                let mut coerced_args: Vec<Expr> = args
                    .iter()
                    .zip(coerced_fields.iter())
                    .map(|(arg, target_field)| {
                        let arg_type = arg.get_type(schema)?;
                        let target_type = target_field.data_type();
                        if arg_type == *target_type {
                            Ok(arg.clone())
                        } else {
                            arg.clone().cast_to(target_type, schema)
                        }
                    })
                    .collect::<std::result::Result<_, _>>()?;

                let mut function = func.clone();
                if let Some(collection) = collection {
                    OrderedCollection::validate_value(
                        expr,
                        &coerced_fields[0],
                        mode,
                        agg_func.params.distinct,
                    )?;
                    function = Arc::new(AggregateUDF::from(collection));
                } else if let [input] = coerced_fields.as_slice() {
                    let ty = input.data_type();
                    // DataFusion 55 computes a decimal average by dividing by
                    // 10^scale. A negative scale makes that divisor zero.
                    if func.inner().is::<Avg>()
                        && matches!(
                            ty,
                            DataType::Decimal32(_, ..0)
                                | DataType::Decimal64(_, ..0)
                                | DataType::Decimal128(_, ..0)
                                | DataType::Decimal256(_, ..0)
                        )
                    {
                        return Err(Error::not_supported(format!(
                            "cannot compute {expr} over {ty} with a negative scale"
                        )));
                    }
                    if mode == AggregateMode::Partial
                        && agg_func.params.distinct
                        && func.inner().is::<Count>()
                        && let Some(wide) = wide_state_type(ty)
                    {
                        coerced_args[0] = coerced_args[0].clone().cast_to(&wide, schema)?;
                    }
                    let grouped = self
                        .aggregate
                        .as_ref()
                        .is_some_and(|agg| !agg.group_by.is_empty());
                    accumulators::specialize(&mut function, ty, grouped, agg_func.params.distinct);
                } else if agg_func.params.distinct
                    && func.inner().is::<Count>()
                    && coerced_args.len() > 1
                {
                    function = Arc::new(AggregateUDF::from(tuple_count::TupleCount::try_new(
                        &coerced_fields,
                    )?));
                }
                Ok(Expr::AggregateFunction(AggregateFunction::new_udf(
                    function,
                    coerced_args,
                    agg_func.params.distinct,
                    agg_func.params.filter.clone(),
                    agg_func.params.order_by.clone(),
                    agg_func.params.null_treatment,
                )))
            }
            Expr::Alias(alias) => {
                // Recursively coerce the inner expression and preserve the alias
                let coerced_inner = self.coerce_aggregate_expr(&alias.expr, schema, mode)?;
                Ok(coerced_inner.alias(&alias.name))
            }
            other => Err(Error::invalid_input(format!(
                "Expected aggregate function expression, got {:?}",
                other.variant_name()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow::compute::{sort_to_indices, take_record_batch};
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_array::{RecordBatchIterator, record_batch};
    use datafusion::common::ScalarValue;
    use datafusion::functions_aggregate::{
        average::avg,
        count::{count, count_udaf},
        min_max::{max, min},
        sum::sum,
    };
    use datafusion::logical_expr::{ExprFunctionExt, col, lit};
    #[cfg(feature = "substrait")]
    use datafusion::prelude::SessionContext;
    #[cfg(feature = "substrait")]
    use datafusion_substrait::logical_plan::producer::to_substrait_plan;
    #[cfg(feature = "substrait")]
    use prost::Message;

    use super::AggregateExpr;
    use crate::dataset::WriteParams;
    use crate::{Dataset, Error, Result};

    async fn dataset() -> Result<Dataset> {
        let batch = record_batch!(
            ("k", Int32, [0, 0, 1, 0, 1, 1]),
            ("x", Int32, [Some(2), Some(4), None, Some(2), Some(8), None]),
            (
                "t",
                Int32,
                [Some(6), None, Some(9), Some(1), Some(7), Some(0)]
            )
        )?;
        let schema = batch.schema();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
    }

    #[cfg(feature = "substrait")]
    #[tokio::test]
    async fn substrait_rollup_is_not_silently_flattened() -> Result<()> {
        let ds = dataset().await?;
        let ctx = SessionContext::new();
        ctx.register_batch("source", ds.scan().try_into_batch().await?)?;
        let query = ctx
            .sql("SELECT k, sum(x) FROM source GROUP BY ROLLUP(k)")
            .await?;
        // The scanner takes the aggregate beneath the SQL projection.
        let aggregate = query.logical_plan().inputs()[0];
        let bytes = to_substrait_plan(aggregate, &ctx.state())?.encode_to_vec();
        let mut scan = ds.scan();
        let Err(err) = scan.aggregate(AggregateExpr::substrait(bytes)) else {
            panic!("ROLLUP must not be accepted as a single GROUP BY");
        };
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("multiple grouping sets"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn count_ignores_null_sort_keys_and_preserves_output_names() -> Result<()> {
        let ds = dataset().await?;
        let plain = count(col("x"));
        let ordered = plain
            .clone()
            .order_by(vec![(col("t") + lit(1_i64)).sort(true, false)])
            .build()?;
        let names = [
            plain.schema_name().to_string(),
            ordered.schema_name().to_string(),
        ];
        let batch = ds
            .scan()
            .aggregate(AggregateExpr::datafusion(vec![], vec![plain, ordered]))?
            .try_into_batch()
            .await?;
        assert_ne!(names[0], names[1]);
        for name in names {
            assert_eq!(batch[name.as_str()].as_primitive::<Int64Type>().value(0), 4);
        }
        Ok(())
    }

    #[tokio::test]
    async fn grouped_scalar_aggregates_only_consume_their_arguments() -> Result<()> {
        let ds = dataset().await?;
        let keys = vec![
            col("t").sort(true, false),
            (col("x") + lit(1)).sort(false, true),
        ];
        let measures = vec![
            count(col("x")).order_by(keys.clone()).build()?.alias("n"),
            avg(col("x")).order_by(keys.clone()).build()?.alias("mean"),
            sum(col("x"))
                .order_by(keys.clone())
                .filter(col("t").is_null())
                .build()?
                .alias("filtered"),
            min(col("x")).order_by(keys.clone()).build()?.alias("lo"),
            max(col("x")).order_by(keys.clone()).build()?.alias("hi"),
            min(lit(f64::INFINITY)).order_by(keys).build()?.alias("inf"),
        ];
        let batch = ds
            .scan()
            .aggregate(AggregateExpr::datafusion(vec![col("k")], measures))?
            .try_into_batch()
            .await?;
        let sorted = take_record_batch(&batch, &sort_to_indices(&batch["k"], None, None)?)?;
        let expected = record_batch!(
            ("k", Int32, [0, 1]),
            ("n", Int64, [3, 1]),
            ("mean", Float64, [8.0 / 3.0, 8.0]),
            ("filtered", Int64, [Some(4), None]),
            ("lo", Int32, [2, 8]),
            ("hi", Int32, [4, 8]),
            ("inf", Float64, [f64::INFINITY, f64::INFINITY])
        )?;
        assert_eq!(sorted.columns(), expected.columns());
        Ok(())
    }

    #[tokio::test]
    async fn distinct_aggregates_do_not_treat_sort_keys_as_arguments() -> Result<()> {
        let ds = dataset().await?;
        let keys = vec![col("x").sort(false, true)];
        let measures = vec![
            count(col("x")).distinct().order_by(keys.clone()).build()?,
            avg(col("x")).distinct().order_by(keys.clone()).build()?,
            count_udaf()
                .call(vec![col("x"), col("t")])
                .distinct()
                .filter(col("k").eq(lit(0)))
                .order_by(keys)
                .build()?,
        ];
        let batch = ds
            .scan()
            .aggregate(AggregateExpr::datafusion(vec![], measures))?
            .try_into_batch()
            .await?;
        let expected = record_batch!(
            ("n", Int64, [3]),
            ("mean", Float64, [14.0 / 3.0]),
            ("pairs", Int64, [2])
        )?;
        assert_eq!(batch.columns(), expected.columns());
        Ok(())
    }

    #[tokio::test]
    async fn count_validates_discarded_sort_expressions() -> Result<()> {
        let ds = dataset().await?;
        let measure = count(lit(1))
            .order_by(vec![
                col("t").sort(true, false),
                sum(col("x")).sort(true, false),
            ])
            .build()?;
        let err = ds
            .scan()
            .aggregate(AggregateExpr::datafusion(vec![], vec![measure]))?
            .create_plan()
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("AggregateFunction"),
            "{err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn ordered_avg_still_rejects_negative_decimal_scales() -> Result<()> {
        let ds = dataset().await?;
        let measure = avg(lit(ScalarValue::Decimal128(Some(1), 10, -1)))
            .order_by(vec![col("t").sort(true, false)])
            .build()?;
        let err = ds
            .scan()
            .aggregate(AggregateExpr::datafusion(vec![], vec![measure]))?
            .try_into_batch()
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }) && err.to_string().contains("negative scale"),
            "{err}"
        );
        Ok(())
    }
}
