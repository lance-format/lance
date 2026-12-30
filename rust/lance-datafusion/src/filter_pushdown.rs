// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optimizer rule keeping DataFusion's physical filter pushdown off the wrong column.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::Schema;
use datafusion::common::config::ConfigOptions;
use datafusion::common::{JoinType, Result as DFResult};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::expressions::Column;

/// Runs a DataFusion filter pushdown rule only on plans where it cannot mistake
/// one column for another.
///
/// DataFusion 55 looks up a pushed filter's columns in the input by name, so it
/// can filter the wrong column and lose rows when:
/// - an input has two columns of the same name, such as a join of two tables that
///   both have an `id`;
/// - a semi join copies a filter on its key to the other side, where the key has
///   another name, such as `a.x IN (SELECT y FROM b)`.
///
/// DataFusion 56 looks them up by position
/// (<https://github.com/apache/datafusion/pull/25259>).
// TODO: remove once Lance depends on DataFusion 56.
#[derive(Debug)]
struct GuardedFilterPushdown(Arc<dyn PhysicalOptimizerRule + Send + Sync>);

/// Wrap DataFusion's `FilterPushdown` rules in place with [`GuardedFilterPushdown`].
pub fn guard_filter_pushdown_rules(
    rules: Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>>,
) -> Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>> {
    rules
        .into_iter()
        .map(|rule| {
            if rule.name().starts_with("FilterPushdown") {
                Arc::new(GuardedFilterPushdown(rule))
                    as Arc<dyn PhysicalOptimizerRule + Send + Sync>
            } else {
                rule
            }
        })
        .collect()
}

fn has_repeated_names(schema: &Schema) -> bool {
    let mut names = HashSet::new();
    schema
        .fields()
        .iter()
        .any(|field| !names.insert(field.name()))
}

fn is_semi_join_on_different_names(plan: &dyn ExecutionPlan) -> bool {
    let name = |key: &PhysicalExprRef| Some(key.downcast_ref::<Column>()?.name().to_string());
    plan.downcast_ref::<HashJoinExec>().is_some_and(|join| {
        matches!(join.join_type(), JoinType::LeftSemi | JoinType::RightSemi)
            && join
                .on()
                .iter()
                .any(|(left, right)| name(left) != name(right))
    })
}

fn can_mistake_columns(plan: &Arc<dyn ExecutionPlan>) -> bool {
    is_semi_join_on_different_names(plan.as_ref())
        || plan
            .children()
            .into_iter()
            .any(|child| has_repeated_names(&child.schema()) || can_mistake_columns(child))
}

impl PhysicalOptimizerRule for GuardedFilterPushdown {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if can_mistake_columns(&plan) {
            return Ok(plan);
        }
        self.0.optimize(plan, config)
    }

    fn name(&self) -> &str {
        self.0.name()
    }

    fn schema_check(&self) -> bool {
        self.0.schema_check()
    }
}
