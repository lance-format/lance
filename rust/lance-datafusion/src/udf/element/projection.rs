// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read dependencies of scalar predicates on list elements.

use std::collections::BTreeSet;

use arrow_schema::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::prelude::Expr;
use datafusion_common::ScalarValue;
use lance_core::datatypes::{Projectable, Schema, format_field_path_minimal};

use super::{ANY_ELEMENT, AnyElementUdf, CountElements, element_schema, predicate_str};
use crate::planner::Planner;

fn is_scalar_element_predicate(call: &ScalarFunction) -> bool {
    call.func.inner().is::<AnyElementUdf>() || call.func.inner().is::<CountElements>()
}

/// Find the element fields needed by a count or existential predicate. These
/// functions produce scalars, so the rest of the list value is unobservable.
fn predicate_columns(call: &ScalarFunction, schema: &Schema) -> Option<BTreeSet<String>> {
    if !is_scalar_element_predicate(call) {
        return None;
    }
    let [Expr::Column(column), Expr::Literal(predicate, _)] = call.args.as_slice() else {
        return None;
    };
    let predicate = predicate_str(predicate)?;
    let field = schema
        .fields
        .iter()
        .find(|field| field.name == column.name)?;
    let list_type = field.data_type();
    let (DataType::List(item) | DataType::LargeList(item)) = &list_type else {
        return None;
    };
    if field.children.first()?.is_packed_struct() {
        return None;
    }
    let element_schema = element_schema(&list_type, ANY_ELEMENT).ok()?;
    let planner = Planner::new(element_schema.clone());
    // Keep dependencies of the original predicate, before simplification.
    // The function will plan that same literal again on the narrower input.
    let predicate = planner.parse_filter(predicate).ok()?;
    let mut columns = BTreeSet::new();
    let mut supported = true;
    predicate
        .apply(|node| {
            match node {
                Expr::Column(child) => {
                    let Ok(child) = element_schema.field_with_name(&child.name) else {
                        supported = false;
                        return Ok(TreeNodeRecursion::Stop);
                    };
                    let ty = child.data_type();
                    if !(ty.is_numeric()
                        || matches!(
                            ty,
                            DataType::Boolean
                                | DataType::Utf8
                                | DataType::LargeUtf8
                                | DataType::Utf8View
                        ))
                        || child.metadata().contains_key("ARROW:extension:name")
                    {
                        supported = false;
                        return Ok(TreeNodeRecursion::Stop);
                    }
                    columns.insert(format_field_path_minimal(&[
                        &column.name,
                        item.name(),
                        child.name(),
                    ]));
                }
                Expr::Literal(..)
                | Expr::BinaryExpr(_)
                | Expr::Not(_)
                | Expr::IsNull(_)
                | Expr::IsNotNull(_)
                | Expr::Cast(_)
                | Expr::TryCast(_)
                | Expr::Negative(_) => {}
                _ => {
                    supported = false;
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .ok()?;

    // A constant predicate still needs the list's structure. Keep the ordinary
    // read for it, and for any expression we have not proved can be narrowed.
    (supported && !columns.is_empty()).then_some(columns)
}

pub fn read_columns_in_expr(expr: &Expr, base: &dyn Projectable) -> Vec<String> {
    // Avoid cloning an expression tree on the common path without these UDFs.
    let mut has_element_predicate = false;
    let _ = expr.apply(|node| {
        if matches!(node, Expr::ScalarFunction(call) if is_scalar_element_predicate(call)) {
            has_element_predicate = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    if !has_element_predicate || !base.supports_list_element_pruning() {
        return Planner::column_names_in_expr(expr);
    }
    let schema = base.schema();

    // Remove only proven scalar list consumers from a copy used to discover
    // dependencies, not from the executable expression. Another use of the
    // list remains visible to the ordinary dependency collector.
    let mut columns = BTreeSet::new();
    let remaining = expr.clone().transform_down(|node| {
        if let Expr::ScalarFunction(call) = &node
            && let Some(required) = predicate_columns(call, schema)
        {
            columns.extend(required);
            return Ok(Transformed::yes(Expr::Literal(ScalarValue::Null, None)));
        }
        Ok(Transformed::no(node))
    });
    match remaining {
        Ok(remaining) => {
            columns.extend(Planner::column_names_in_expr(&remaining.data));
            columns.into_iter().collect()
        }
        Err(_) => Planner::column_names_in_expr(expr),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_schema::{Field, Schema as ArrowSchema};

    #[rstest::rstest]
    #[case::count("count_elements(items, 'score > 0.5')", &["items.item.score"])]
    #[case::any("any_element(items, 'label = 1 AND score > 0.5') AND id > 2", &["id", "items.item.label", "items.item.score"])]
    #[case::null_check("count_elements(items, 'score IS NULL')", &["items.item.score"])]
    #[case::whole_list("any_element(items, 'label = 1') AND items IS NOT NULL", &["items", "items.item.label"])]
    #[case::constant("count_elements(items, 'true')", &["items"])]
    #[case::other_function("count_elements(items, 'abs(score) > 0.5')", &["items"])]
    #[case::returns_list("filter_elements(items, 'label = 1')", &["items"])]
    fn test_element_predicate_dependencies(#[case] expression: &str, #[case] expected: &[&str]) {
        let item = Field::new(
            "item",
            DataType::Struct(
                vec![
                    Field::new("label", DataType::Int32, true),
                    Field::new("score", DataType::Float32, true),
                    Field::new(
                        "embedding",
                        DataType::FixedSizeList(
                            Arc::new(Field::new("item", DataType::Float32, false)),
                            768,
                        ),
                        true,
                    ),
                ]
                .into(),
            ),
            true,
        );
        let arrow_schema = ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("items", DataType::List(Arc::new(item)), true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let expr = Planner::new(Arc::new(arrow_schema))
            .parse_expr(expression)
            .unwrap();
        assert_eq!(read_columns_in_expr(&expr, &schema), expected);
    }
    #[test]
    fn test_packed_element_dependency_falls_back() {
        let item = Field::new(
            "item",
            DataType::Struct(vec![Field::new("score", DataType::Float32, true)].into()),
            true,
        )
        .with_metadata(std::collections::HashMap::from([(
            "lance-encoding:packed".to_string(),
            "true".to_string(),
        )]));
        let arrow_schema = ArrowSchema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(item)),
            true,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let expr = Planner::new(Arc::new(arrow_schema))
            .parse_expr("count_elements(items, 'score > 0.5')")
            .unwrap();
        assert_eq!(read_columns_in_expr(&expr, &schema), vec!["items"]);
    }
}
