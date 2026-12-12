// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Prove that a scan's consumers only observe list structure before omitting values.

use std::collections::{BTreeMap, HashMap, HashSet};

use arrow_schema::DataType;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::functions_nested::flatten::Flatten;
use datafusion::functions_nested::length::ArrayLength;
use datafusion::functions_nested::set_ops::ArrayDistinct;
use datafusion::functions_nested::sort::ArraySort;
use datafusion::logical_expr::{Expr, Operator};
use datafusion::scalar::ScalarValue;
use datafusion_functions::core::getfield::GetFieldFunc;
use lance_core::datatypes::{Field, FieldId};
use lance_encoding::decoder::ListReadMode;

use super::Scanner;
use crate::Result;

fn literal_is(expr: &Expr, expected: i64) -> bool {
    matches!(expr, Expr::Literal(ScalarValue::Int64(Some(value)), _) if *value == expected)
        || matches!(expr, Expr::Literal(ScalarValue::UInt64(Some(value)), _) if i64::try_from(*value) == Ok(expected))
}

fn column_path(expr: &Expr) -> Option<Vec<String>> {
    match expr {
        Expr::Column(column) => Some(vec![column.name.clone()]),
        Expr::ScalarFunction(function)
            if function.args.len() == 2
                && function
                    .func
                    .inner()
                    .downcast_ref::<GetFieldFunc>()
                    .is_some() =>
        {
            let mut path = column_path(&function.args[0])?;
            let Expr::Literal(ScalarValue::Utf8(Some(name)), _) = &function.args[1] else {
                return None;
            };
            path.push(name.clone());
            Some(path)
        }
        _ => None,
    }
}

/// `array_sort`, `array_distinct`, and `flatten` do not need list values to
/// determine null-ness when their options are literals. A NULL sort option
/// can make the result NULL, but replacing list values cannot change it.
fn null_preserving_list_function(expr: &Expr) -> Option<&Expr> {
    let Expr::ScalarFunction(function) = expr else {
        return None;
    };
    let inner = function.func.inner();
    if inner.downcast_ref::<ArraySort>().is_none()
        && inner.downcast_ref::<ArrayDistinct>().is_none()
        && inner.downcast_ref::<Flatten>().is_none()
    {
        return None;
    }
    if !function
        .args
        .iter()
        .skip(1)
        .all(|arg| matches!(arg, Expr::Literal(..)))
    {
        return None;
    }
    function.args.first()
}

/// Peel list transforms to find the column whose structure suffices to
/// evaluate a null check.
fn null_preserving_column(expr: &Expr) -> Option<Vec<String>> {
    let mut current = expr;
    while let Some(next) = null_preserving_list_function(current) {
        current = next;
    }
    column_path(current)
}

/// Sorting with literal options does not need values to determine outer length.
/// Callers must establish that only the outer dimension is observed.
fn peel_length_preserving(expr: &Expr) -> &Expr {
    let mut current = expr;
    while let Expr::ScalarFunction(function) = current
        && function.func.inner().downcast_ref::<ArraySort>().is_some()
        && function
            .args
            .iter()
            .skip(1)
            .all(|arg| matches!(arg, Expr::Literal(..)))
        && let Some(argument) = function.args.first()
    {
        current = argument;
    }
    current
}

fn length_column(expr: &Expr) -> Option<Vec<String>> {
    let Expr::ScalarFunction(function) = expr else {
        return None;
    };
    // A user-defined function with the same name may inspect the payload.
    function.func.inner().downcast_ref::<ArrayLength>()?;
    if !(1..=2).contains(&function.args.len()) {
        return None;
    }
    // Sorting ragged sublists can change the first sublist and thus its length.
    let argument = if function.args.len() == 1 || literal_is(&function.args[1], 1) {
        peel_length_preserving(&function.args[0])
    } else {
        &function.args[0]
    };
    column_path(argument)
}

#[derive(Default)]
struct Demands {
    structure: HashMap<Vec<String>, ListReadMode>,
    values: HashSet<Vec<String>>,
}

impl Demands {
    fn add(&mut self, column: Vec<String>, mode: ListReadMode) {
        self.structure
            .entry(column)
            .and_modify(|current| {
                if mode == ListReadMode::Length {
                    *current = mode;
                }
            })
            .or_insert(mode);
    }

    fn visit(&mut self, expr: &Expr) -> Result<()> {
        expr.apply(|expr| {
            if let Expr::BinaryExpr(binary) = expr
                && binary.op == Operator::Gt
                && literal_is(&binary.right, 0)
                && let Some(column) = length_column(&binary.left)
                && matches!(binary.left.as_ref(), Expr::ScalarFunction(function) if function.args.len() == 1 || literal_is(&function.args[1], 1))
            {
                self.add(column, ListReadMode::NonEmpty);
                return Ok(TreeNodeRecursion::Jump);
            }
            if let Some(column) = length_column(expr) {
                self.add(column, ListReadMode::Length);
                if let Expr::ScalarFunction(function) = expr
                    && let Some(dimension) = function.args.get(1)
                {
                    self.visit(dimension).map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?;
                }
                return Ok(TreeNodeRecursion::Jump);
            }
            if let Expr::IsNull(inner) | Expr::IsNotNull(inner) = expr
                && let Some(column) = null_preserving_column(inner)
            {
                self.add(column, ListReadMode::NonEmpty);
                return Ok(TreeNodeRecursion::Jump);
            }
            if let Some(column) = column_path(expr) {
                self.values.insert(column);
                return Ok(TreeNodeRecursion::Jump);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(())
    }
}

impl Scanner {
    pub(super) fn list_structure_modes(&self) -> Result<BTreeMap<FieldId, ListReadMode>> {
        if self.nearest.is_some() || self.full_text_query.is_some() || self.minhash_query.is_some()
        {
            return Ok(BTreeMap::new());
        }
        let mut demands = Demands::default();
        for output in &self.projection_plan.requested_output_expr {
            demands.visit(&output.expr)?;
        }
        if let Some(filter) = self.get_expr_filter()? {
            demands.visit(&filter)?;
        }
        if let Some(aggregate) = &self.aggregate {
            for expr in aggregate.group_by.iter().chain(&aggregate.aggregates) {
                demands.visit(expr)?;
            }
        }
        if let Some(ordering) = &self.ordering {
            demands.values.extend(ordering.iter().map(|order| {
                lance_core::datatypes::parse_field_path(&order.column_name)
                    .unwrap_or_else(|_| vec![order.column_name.clone()])
            }));
        }
        fn collect(
            field: &Field,
            path: &mut Vec<String>,
            demands: &Demands,
            modes: &mut BTreeMap<FieldId, ListReadMode>,
        ) {
            path.push(field.name.clone());
            if !demands.values.iter().any(|value| path.starts_with(value)) && !field.is_blob() {
                if let Some(mode) = demands.structure.get(path)
                    && !demands.values.iter().any(|value| value.starts_with(path))
                    && matches!(
                        field.data_type(),
                        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _)
                    )
                {
                    modes.insert(field.id, *mode);
                }
                for child in &field.children {
                    collect(child, path, demands, modes);
                }
            }
            path.pop();
        }
        let mut modes = BTreeMap::new();
        for field in &self.dataset.schema().fields {
            collect(field, &mut Vec::new(), &demands, &mut modes);
        }
        Ok(modes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::functions_nested::flatten::flatten;
    use datafusion::functions_nested::length::{array_length, array_length_udf};
    use datafusion::functions_nested::set_ops::array_distinct;
    use datafusion::functions_nested::sort::array_sort_udf;
    use datafusion::logical_expr::expr::ScalarFunction;
    use datafusion::logical_expr::{col, lit};
    use rstest::rstest;

    fn array_sort(arg: Expr) -> Expr {
        Expr::ScalarFunction(ScalarFunction::new_udf(array_sort_udf(), vec![arg]))
    }

    fn demands_for(expr: &Expr) -> Demands {
        let mut demands = Demands::default();
        demands.visit(expr).unwrap();
        demands
    }

    #[test]
    fn test_null_preserving_list_functions_skip_values() {
        let cases = [
            (array_sort(col("items")).is_null(), "items"),
            (array_distinct(col("items")).is_not_null(), "items"),
            (flatten(col("nested")).is_null(), "nested"),
        ];
        for (expr, column) in cases {
            let demands = demands_for(&expr);
            assert_eq!(
                demands.structure.get(&vec![column.to_string()]),
                Some(&ListReadMode::NonEmpty)
            );
            assert!(demands.values.is_empty(), "{expr}");
        }
    }

    #[rstest]
    #[case::omitted(None, true)]
    #[case::outer(Some(lit(1_i64)), true)]
    #[case::unsigned_outer(Some(lit(1_u64)), true)]
    #[case::inner(Some(lit(2_i64)), false)]
    #[case::dynamic(Some(col("dimension")), false)]
    #[case::null(Some(lit(ScalarValue::Int64(None))), false)]
    fn test_array_length_array_sort_skips_values(
        #[case] dimension: Option<Expr>,
        #[case] skips_values: bool,
        #[values(false, true)] nonempty: bool,
    ) {
        let mut args = vec![array_sort(col("items"))];
        args.extend(dimension);
        let expr = Expr::ScalarFunction(ScalarFunction::new_udf(array_length_udf(), args));
        let expr = if nonempty { expr.gt(lit(0_i64)) } else { expr };
        let demands = demands_for(&expr);
        let column = vec!["items".to_string()];
        if skips_values {
            assert_eq!(
                demands.structure.get(&column),
                Some(&if nonempty {
                    ListReadMode::NonEmpty
                } else {
                    ListReadMode::Length
                })
            );
            assert!(demands.values.is_empty());
        } else {
            assert!(!demands.structure.contains_key(&column));
            assert!(demands.values.contains(&column));
        }
    }

    #[rstest]
    #[case::literal(vec![lit("DESC"), lit("NULLS LAST")], true)]
    #[case::null_literal(vec![lit(ScalarValue::Utf8(None))], true)]
    #[case::dynamic_order(vec![col("order")], false)]
    #[case::dynamic_null_order(vec![lit("ASC"), col("null_order")], false)]
    fn test_array_sort_option_dependencies(
        #[case] options: Vec<Expr>,
        #[case] skips_values: bool,
        #[values(false, true)] length: bool,
        #[values(false, true)] nested: bool,
    ) {
        let mut args = vec![col("items")];
        args.extend(options);
        let sorted = Expr::ScalarFunction(ScalarFunction::new_udf(array_sort_udf(), args));
        let sorted = if nested { array_sort(sorted) } else { sorted };
        let expr = if length {
            array_length(sorted)
        } else {
            sorted.is_null()
        };
        let demands = demands_for(&expr);
        let column = vec!["items".to_string()];
        if skips_values {
            assert_eq!(
                demands.structure.get(&column),
                Some(&if length {
                    ListReadMode::Length
                } else {
                    ListReadMode::NonEmpty
                })
            );
            assert!(demands.values.is_empty());
        } else {
            assert!(demands.structure.is_empty());
            assert!(demands.values.contains(&column));
            assert!(
                demands.values.contains(&vec!["order".to_string()])
                    || demands.values.contains(&vec!["null_order".to_string()])
            );
        }
    }
}
