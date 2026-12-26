// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optimizer rule applying Lance's expression simplification safeguards to SQL plans.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, DFSchemaRef, DataFusionError, Result as DFResult};
use datafusion::logical_expr::logical_plan::{DmlStatement, LogicalPlan, WriteOp};
use datafusion::logical_expr::utils::merge_schema;
use datafusion::logical_expr::{BinaryExpr, Expr, Operator};
use datafusion::optimizer::simplify_expressions::{SimplifyContext, SimplifyExpressions};
use datafusion::optimizer::utils::NamePreserver;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::cast_preservation::CastPreservingSimplifier;
use crate::membership::protect_memberships;
use crate::numeric_coercion::fold_decimal_casts;
use crate::timestamp_coercion::unwrap_timestamp_widening_casts;

/// Replaces DataFusion's [`SimplifyExpressions`] with Lance's
/// `fold_decimal_casts`, `unwrap_timestamp_widening_casts`,
/// `protect_memberships`, and [`CastPreservingSimplifier`].
///
/// Safe [`LogicalPlan::Aggregate`] nodes (whose grouping and aggregate
/// expressions contain no casts, `IN`-lists, `BETWEEN`, comparisons, scalar
/// functions, or subqueries) delegate directly to DataFusion's
/// [`SimplifyExpressions`], preserving `rewrite_multiple_linear_aggregates`
/// (such as `SUM(x + 1), SUM(x + 2)`) and
/// `rewrite_aggregate_non_aggregate_aggr_expr`. Other plans (and aggregates
/// containing any safeguard candidate) skip `unwrap_widening_casts`,
/// `signed_zero`, `arrow_cast` to `Time32`, and those aggregate-specific
/// private rewrites.
#[derive(Default, Debug)]
pub struct LanceSimplifyExpressions;

fn expr_needs_lance_safeguards(expr: &Expr) -> bool {
    expr.exists(|node| {
        Ok(matches!(
            node,
            Expr::Cast(_)
                | Expr::TryCast(_)
                | Expr::InList(_)
                | Expr::Between(_)
                | Expr::ScalarFunction(_)
                | Expr::ScalarSubquery(_)
                | Expr::InSubquery(_)
                | Expr::Exists(_)
                | Expr::BinaryExpr(BinaryExpr {
                    op: Operator::Eq
                        | Operator::NotEq
                        | Operator::Lt
                        | Operator::LtEq
                        | Operator::Gt
                        | Operator::GtEq
                        | Operator::IsDistinctFrom
                        | Operator::IsNotDistinctFrom,
                    ..
                })
        ))
    })
    .unwrap_or(true)
}

/// Replace `"simplify_expressions"` in place with [`LanceSimplifyExpressions`].
pub fn replace_simplify_expressions_rule(
    rules: Vec<Arc<dyn OptimizerRule + Send + Sync>>,
) -> Vec<Arc<dyn OptimizerRule + Send + Sync>> {
    rules
        .into_iter()
        .map(|rule| {
            if rule.name() == "simplify_expressions" {
                Arc::new(LanceSimplifyExpressions) as Arc<dyn OptimizerRule + Send + Sync>
            } else {
                rule
            }
        })
        .collect()
}

impl OptimizerRule for LanceSimplifyExpressions {
    fn name(&self) -> &str {
        "lance_simplify_expressions"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> DFResult<Transformed<LogicalPlan>> {
        if let LogicalPlan::Aggregate(agg) = &plan
            && agg
                .group_expr
                .iter()
                .chain(&agg.aggr_expr)
                .all(|expr| !expr_needs_lance_safeguards(expr))
        {
            return SimplifyExpressions::new().rewrite(plan, config);
        }
        let schema = if let LogicalPlan::Dml(DmlStatement {
            op: WriteOp::MergeInto(_),
            table_name,
            target,
            ..
        }) = &plan
        {
            let mut merged = merge_schema(&plan.inputs());
            merged.merge(&DFSchema::try_from_qualified_schema(
                table_name.clone(),
                &target.schema(),
            )?);
            DFSchemaRef::new(merged)
        } else if !plan.inputs().is_empty() {
            DFSchemaRef::new(merge_schema(&plan.inputs()))
        } else if let LogicalPlan::TableScan(scan) = &plan {
            Arc::new(DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                &scan.source.schema(),
            )?)
        } else {
            Arc::new(DFSchema::empty())
        };
        let info = SimplifyContext::builder()
            .with_schema(schema.clone())
            .with_config_options(config.options())
            .with_query_execution_start_time(config.query_execution_start_time())
            .build();
        let simplifier = CastPreservingSimplifier::new(info)
            .with_canonicalize(!matches!(plan, LogicalPlan::Join(_)));
        let simplify_part = |part: Expr| -> DFResult<Expr> {
            let fallback = part.clone();
            Ok(simplifier.simplify(part).unwrap_or(fallback))
        };
        let simplify_operand = |operand: Expr| -> DFResult<Expr> {
            let fallback = operand.clone();
            let simplified = protect_memberships(operand, &schema, &simplify_part)
                .and_then(|part| simplifier.simplify(part));
            Ok(simplified.unwrap_or(fallback))
        };
        let name_preserver = NamePreserver::new(&plan);
        let mut rewrite_expr = |expr: Expr| {
            let name = name_preserver.save(&expr);
            let orig = expr.clone();
            let expr = fold_decimal_casts(expr, &schema, &|part| simplifier.simplify(part))?;
            let expr = unwrap_timestamp_widening_casts(expr, &simplify_operand, &schema)
                .map_err(DataFusionError::from)?;
            let expr = protect_memberships(expr, &schema, &simplify_part)?;
            let restored = name.restore(simplifier.simplify(expr)?);
            let changed = restored != orig;
            Ok(Transformed::new_transformed(restored, changed))
        };
        plan.map_expressions(|expr| match &expr {
            Expr::GroupingSet(_) => expr.map_children(&mut rewrite_expr),
            _ => rewrite_expr(expr),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_array::{Array, Decimal128Array, Int64Array, RecordBatch};
    use arrow_cast::display::{ArrayFormatter, FormatOptions};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::execution::runtime_env::RuntimeEnv;
    use datafusion::optimizer::Optimizer;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use rstest::rstest;

    fn test_ctx(batch: RecordBatch) -> SessionContext {
        let schema = batch.schema();
        let state = SessionStateBuilder::new()
            .with_config(SessionConfig::new())
            .with_runtime_env(Arc::new(RuntimeEnv::default()))
            .with_default_features()
            .with_optimizer_rules(replace_simplify_expressions_rule(Optimizer::new().rules))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table(
            "t",
            Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
        )
        .unwrap();
        ctx
    }

    async fn explain_logical(ctx: &SessionContext, sql: &str) -> String {
        let batches = ctx
            .sql(&format!("EXPLAIN {sql}"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let opts = FormatOptions::default();
        let mut out = String::new();
        for batch in &batches {
            let kfmt = ArrayFormatter::try_new(batch.column(0).as_ref(), &opts).unwrap();
            let vfmt = ArrayFormatter::try_new(batch.column(1).as_ref(), &opts).unwrap();
            for r in 0..batch.num_rows() {
                if kfmt.value(r).to_string() == "logical_plan" {
                    out.push_str(&vfmt.value(r).to_string());
                    out.push('\n');
                }
            }
        }
        out
    }

    #[test]
    fn test_replace_simplify_expressions_rule_in_place() {
        let orig: Vec<_> = Optimizer::new()
            .rules
            .into_iter()
            .map(|r| r.name().to_string())
            .collect();
        let repl: Vec<_> = replace_simplify_expressions_rule(Optimizer::new().rules)
            .into_iter()
            .map(|r| r.name().to_string())
            .collect();
        let idx = orig
            .iter()
            .position(|n| n == "simplify_expressions")
            .unwrap();
        assert_eq!(repl[idx], "lance_simplify_expressions");
        assert_eq!(repl.len(), orig.len());
        assert!(
            orig.iter()
                .zip(&repl)
                .enumerate()
                .all(|(i, (a, b))| i == idx || a == b)
        );
    }

    #[tokio::test]
    async fn test_linear_aggregate_rewrite_preserved() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from(vec![Some(1), Some(2), None]))],
        )
        .unwrap();
        let ctx = test_ctx(batch);
        let plan = explain_logical(&ctx, "SELECT SUM(x + 1), SUM(x + 2) FROM t").await;
        assert!(plan.contains("count(t.x)"), "{plan}");
    }

    #[tokio::test]
    async fn test_aggregate_with_cast_filter_keeps_safeguard() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new("d", DataType::Decimal128(10, 2), true),
        ]));
        let d = Decimal128Array::from(vec![Some(0), Some(100), Some(150), Some(199), Some(200)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
                Arc::new(d),
            ],
        )
        .unwrap();
        let ctx = test_ctx(batch);
        let sql = "SELECT SUM(x + 1) FILTER (WHERE CAST(d AS INT) = 1), SUM(x + 2) FROM t";
        let plan = explain_logical(&ctx, sql).await;
        assert!(
            plan.to_ascii_lowercase().contains("cast(t.d as int32)"),
            "{plan}"
        );
        assert!(!plan.contains("Decimal128(Some(100"), "{plan}");
        let out = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let row = out.iter().find(|r| r.num_rows() > 0).unwrap();
        assert_eq!(row.column(0).as_primitive::<Int64Type>().value(0), 93);
    }

    /// SQL reads `8.05` as a double, which still equals the decimal `8.05`.
    #[rstest]
    #[case::equal("SELECT count(*) FROM t WHERE d = 8.05", 1)]
    #[case::not_equal("SELECT count(*) FROM t WHERE d <> 8.05", 1)]
    #[case::list("SELECT count(*) FROM t WHERE d IN (8.05, 1.5)", 1)]
    #[case::default("SELECT count(*) FROM t WHERE coalesce(d, 8.05) = 8.05", 2)]
    #[case::computed("SELECT count(*) FROM t WHERE d = abs(-8.05)", 1)]
    #[case::subquery("SELECT count(*) FROM t WHERE d = (SELECT 8.05)", 1)]
    #[case::join("SELECT count(*) FROM t a JOIN t b ON a.d = b.d AND a.d = 8.05", 1)]
    #[case::aggregate_filter("SELECT count(*) FILTER (WHERE d = 8.05) FROM t", 1)]
    #[tokio::test]
    async fn test_double_literal_equals_decimal(#[case] sql: &str, #[case] expected: i64) {
        let schema = Schema::new(vec![Field::new("d", DataType::Decimal128(10, 2), true)]);
        let d = Decimal128Array::from(vec![Some(805), Some(806), None])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(d)]).unwrap();
        let ctx = test_ctx(batch);
        let out = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(
            out[0].column(0).as_primitive::<Int64Type>().value(0),
            expected
        );
    }

    #[tokio::test]
    async fn test_constant_cast_to_decimal_uses_session_time_zone() {
        let d = Decimal128Array::from(vec![0])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let schema = Schema::new(vec![Field::new("d", d.data_type().clone(), true)]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(d)]).unwrap();
        let ctx = test_ctx(batch);
        ctx.sql("SET datafusion.execution.time_zone = '+02:00'")
            .await
            .unwrap();
        let sql = "SELECT count(*) FROM t \
                   WHERE d = CAST(to_unixtime('1970-01-01T02:00:00') AS DOUBLE)";
        let out = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(out[0].column(0).as_primitive::<Int64Type>().value(0), 1);
    }
}
