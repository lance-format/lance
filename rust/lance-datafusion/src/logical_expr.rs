// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Extends logical expression.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow_schema::DataType;

use crate::expr::safe_coerce_scalar;
use crate::numeric_coercion::{extract_literal, fold_decimal_casts, rewrite as rewrite_numeric};
use crate::planner::Planner;
use datafusion::common::DFSchema;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::expr::Case;
use datafusion::logical_expr::{Between, ScalarUDFImpl};
use datafusion::logical_expr::{BinaryExpr, Operator};
use datafusion::optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext};
use datafusion::prelude::*;
use datafusion::scalar::ScalarValue;
use datafusion_functions::core::expr_ext::FieldAccessor;
use datafusion_functions::core::getfield::GetFieldFunc;
use lance_arrow::DataTypeExt;

use arrow_schema::Schema as ArrowSchema;
use lance_core::datatypes::{Schema, parse_field_path};
use lance_core::{Error, Result};

/// Column type lookup for resolving filter expressions.
pub trait ColumnTypes {
    /// The type of the field at `path`: a column name, which may itself be a
    /// field path, then the names of nested struct fields.
    fn column_type(&self, path: &[&str]) -> Option<DataType>;
}

impl ColumnTypes for Schema {
    fn column_type(&self, path: &[&str]) -> Option<DataType> {
        let (first, rest) = path.split_first()?;
        let mut field = self.field(first)?;
        for name in rest {
            if field.data_type().is_struct() {
                field = field.children.iter().find(|f| &f.name == name)?;
            } else {
                return None;
            }
        }
        Some(field.data_type())
    }
}

impl ColumnTypes for ArrowSchema {
    /// Resolves like the Lance [`Schema`] converted to it.
    fn column_type(&self, path: &[&str]) -> Option<DataType> {
        fn children(data_type: &DataType) -> &[arrow_schema::FieldRef] {
            match data_type {
                DataType::Struct(fields) => fields,
                DataType::List(item) | DataType::LargeList(item) | DataType::Map(item, _) => {
                    std::slice::from_ref(item)
                }
                // Lance keeps a fixed-size list's item only when it is a struct.
                DataType::FixedSizeList(item, _) if item.data_type().is_struct() => {
                    std::slice::from_ref(item)
                }
                _ => &[],
            }
        }
        let (first, rest) = path.split_first()?;
        let segments = parse_field_path(first).ok()?;
        let (top, nested) = segments.split_first()?;
        let mut field = self.fields().iter().find(|f| f.name() == top)?;
        for name in nested {
            field = children(field.data_type())
                .iter()
                .find(|f| f.name() == name)?;
        }
        for name in rest {
            match field.data_type() {
                DataType::Struct(fields) => {
                    field = fields.iter().find(|f| f.name() == name)?;
                }
                _ => return None,
            }
        }
        Some(field.data_type().clone())
    }
}

impl<T: ColumnTypes + ?Sized> ColumnTypes for Arc<T> {
    fn column_type(&self, path: &[&str]) -> Option<DataType> {
        self.as_ref().column_type(path)
    }
}

/// Resolve a Value
fn resolve_value(expr: &Expr, data_type: &DataType) -> Result<Expr> {
    match expr {
        Expr::Literal(scalar_value, metadata) => {
            Ok(Expr::Literal(safe_coerce_scalar(scalar_value, data_type).ok_or_else(|| Error::invalid_input(format!("Received literal {expr} and could not convert to literal of type '{data_type:?}'")))?, metadata.clone()))
        }
        _ => Err(Error::invalid_input(format!("Expected a literal of type '{data_type:?}' but received: {expr}"))),
    }
}

/// A simple helper function that interprets an Expr as a string scalar
/// or returns None if it is not.
pub fn get_as_string_scalar_opt(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Literal(ScalarValue::Utf8(Some(s)), _) => Some(s),
        _ => None,
    }
}

/// Given a column or nested `get_field` expression, get the data type of the referenced
/// field in the schema.
///
/// If the column is not found in the schema, return None. If the expression is
/// not a field reference, also returns None.
pub fn resolve_column_type(expr: &Expr, schema: &dyn ColumnTypes) -> Option<DataType> {
    let mut field_path = Vec::new();
    let mut current_expr = expr;
    // We are looping from outer-most reference to inner-most.
    loop {
        match current_expr {
            Expr::Column(c) => {
                field_path.push(c.name.as_str());
                break;
            }
            Expr::ScalarFunction(udf) if udf.name() == GetFieldFunc::default().name() => {
                // `get_field(s, 'a', 'b')` names every step in one call.
                let (base, names) = udf.args.split_first().filter(|(_, n)| !n.is_empty())?;
                for name in names.iter().rev() {
                    field_path.push(get_as_string_scalar_opt(name)?);
                }
                current_expr = base;
            }
            _ => return None,
        }
    }

    field_path.reverse();
    schema.column_type(&field_path)
}

fn is_literal_expression(expr: &Expr, allow_casts: bool) -> bool {
    match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            (op.is_numerical_operators()
                || matches!(
                    op,
                    Operator::BitwiseShiftLeft
                        | Operator::BitwiseShiftRight
                        | Operator::StringConcat
                ))
                && is_literal_expression(left, allow_casts)
                && is_literal_expression(right, allow_casts)
        }
        Expr::Cast(cast) if allow_casts && cast.field.data_type().is_numeric() => {
            is_literal_expression(&cast.expr, allow_casts)
        }
        Expr::TryCast(cast) if allow_casts && cast.field.data_type().is_numeric() => {
            is_literal_expression(&cast.expr, allow_casts)
        }
        Expr::Literal(..) => true,
        _ => false,
    }
}

/// Look through numeric casts for arithmetic, leaving casts of bare literals
/// to the existing comparison rules. Folding evaluates the casts as written.
fn is_constant_expr(expr: &Expr, allow_casts: bool) -> bool {
    match expr {
        Expr::BinaryExpr(_) => is_literal_expression(expr, allow_casts),
        Expr::Cast(cast) if allow_casts && cast.field.data_type().is_numeric() => {
            is_constant_expr(&cast.expr, allow_casts)
        }
        Expr::TryCast(cast) if allow_casts && cast.field.data_type().is_numeric() => {
            is_constant_expr(&cast.expr, allow_casts)
        }
        _ => false,
    }
}

/// Folds a constant expression to a literal, or returns `None` when it does not fold.
fn simplify_constant(expr: Expr) -> Option<ScalarValue> {
    let schema = Arc::new(DFSchema::empty());
    let context = SimplifyContext::builder().with_schema(schema.clone());
    let simplifier = ExprSimplifier::new(context.build());
    let folded = simplifier
        .coerce(expr, &schema)
        .and_then(|expr| fold_decimal_casts(expr, &schema, &|part| simplifier.simplify(part)))
        .and_then(|expr| simplifier.simplify(expr))
        .ok()?;
    match folded {
        Expr::Literal(value, _) => Some(value),
        _ => None,
    }
}

/// The exact value of `+`, `-`, `*`, `/`, `%`, `<<` and `>>` on integer
/// literals, or `None` for any other operator or operand, a division by zero,
/// or a value beyond `i128`. A shift count of any width is masked to 0..=63,
/// as the 64-bit literal types mask it, while the shifted value stays exact.
fn exact_integer(expr: &Expr) -> Option<i128> {
    let shift = |by: i128| (by & 63) as u32;
    match expr {
        Expr::Literal(value, _) => match value {
            ScalarValue::Int8(Some(v)) => Some((*v).into()),
            ScalarValue::Int16(Some(v)) => Some((*v).into()),
            ScalarValue::Int32(Some(v)) => Some((*v).into()),
            ScalarValue::Int64(Some(v)) => Some((*v).into()),
            ScalarValue::UInt8(Some(v)) => Some((*v).into()),
            ScalarValue::UInt16(Some(v)) => Some((*v).into()),
            ScalarValue::UInt32(Some(v)) => Some((*v).into()),
            ScalarValue::UInt64(Some(v)) => Some((*v).into()),
            _ => None,
        },
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            let (left, right) = (exact_integer(left)?, exact_integer(right)?);
            match op {
                Operator::Plus => left.checked_add(right),
                Operator::Minus => left.checked_sub(right),
                Operator::Multiply => left.checked_mul(right),
                Operator::Divide => left.checked_div(right),
                Operator::Modulo => left.checked_rem(right),
                Operator::BitwiseShiftLeft => left.checked_mul(1 << shift(right)),
                Operator::BitwiseShiftRight => Some(left >> shift(right)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `value` as a scalar of the integer type `data_type`, when that type holds it.
fn integer_scalar(value: i128, data_type: &DataType) -> Option<ScalarValue> {
    Some(match data_type {
        DataType::Int8 => ScalarValue::Int8(Some(value.try_into().ok()?)),
        DataType::Int16 => ScalarValue::Int16(Some(value.try_into().ok()?)),
        DataType::Int32 => ScalarValue::Int32(Some(value.try_into().ok()?)),
        DataType::Int64 => ScalarValue::Int64(Some(value.try_into().ok()?)),
        DataType::UInt8 => ScalarValue::UInt8(Some(value.try_into().ok()?)),
        DataType::UInt16 => ScalarValue::UInt16(Some(value.try_into().ok()?)),
        DataType::UInt32 => ScalarValue::UInt32(Some(value.try_into().ok()?)),
        DataType::UInt64 => ScalarValue::UInt64(Some(value.try_into().ok()?)),
        _ => return None,
    })
}

/// Folds a constant expression compared with a column of type `data_type`.
///
/// The expression is evaluated as written, in its literals' own types, so it
/// keeps its arithmetic, NULL and errors: `(1 << 7) > i` compares with 128 on
/// an `Int8` column, and `7 / 0 = f` is left to fail as before. Only the result
/// is then resolved like any literal compared with the column, which narrows it
/// to the column type when it fits. Integer arithmetic whose exact result the
/// column's integer type holds folds to that result, so `u = (1 << 63)` matches
/// 2^63 on a `UInt64` column although `Int64` wraps it.
fn fold_constant(expr: &Expr, data_type: Option<&DataType>) -> Option<Expr> {
    // A Float32 column must still widen for an explicit DOUBLE.
    let allow_casts = data_type.is_some_and(|ty| ty.is_integer() || ty.is_decimal());
    if !is_constant_expr(expr, allow_casts) {
        return None;
    }
    if let Some(value) =
        data_type.and_then(|data_type| integer_scalar(exact_integer(expr)?, data_type))
    {
        return Some(lit(value));
    }
    let value = simplify_constant(expr.clone())?;
    // A NULL result compares as NULL whatever its type.
    let value = match data_type {
        Some(data_type) if value.is_null() => ScalarValue::try_from(data_type).unwrap_or(value),
        _ => value,
    };
    Some(lit(value))
}

/// Whether `op` compares values, including NULL-safe equality.
/// Only these narrow a constant operand to the other side's column type;
/// arithmetic keeps DataFusion's promotion, so a projection such as
/// `(25 * 2) + i` is not narrowed.
fn is_comparison(op: &Operator) -> bool {
    matches!(
        op,
        Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom
    )
}

/// Folds the constant operands of a comparison, `BETWEEN` or `IN` list, which
/// are then resolved like any other literal. Returns `None` when no operand folds.
fn fold_constant_operands(expr: &Expr, schema: &dyn ColumnTypes) -> Option<Expr> {
    let candidate = |expr: &Expr| is_constant_expr(expr, true);
    let fold = |operand: &Expr, column: &Expr| {
        fold_constant(operand, resolve_column_type(column, schema).as_ref())
            .unwrap_or_else(|| operand.clone())
    };
    let folded = match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right })
            if is_comparison(op) && (candidate(left) || candidate(right)) =>
        {
            Expr::BinaryExpr(BinaryExpr::new(
                Box::new(fold(left, right)),
                *op,
                Box::new(fold(right, left)),
            ))
        }
        Expr::Between(between) if candidate(&between.low) || candidate(&between.high) => {
            Expr::Between(Between {
                low: Box::new(fold(&between.low, &between.expr)),
                high: Box::new(fold(&between.high, &between.expr)),
                ..between.clone()
            })
        }
        Expr::InList(in_list) if in_list.list.iter().any(candidate) => Expr::in_list(
            in_list.expr.as_ref().clone(),
            in_list
                .list
                .iter()
                .map(|item| fold(item, &in_list.expr))
                .collect(),
            in_list.negated,
        ),
        _ => return None,
    };
    (folded != *expr).then_some(folded)
}

/// Resolve logical expression `expr`.
///
/// Parameters
///
/// - *expr*: a datafusion logical expression
/// - *schema*: lance schema.
pub fn resolve_expr(expr: &Expr, schema: &dyn ColumnTypes) -> Result<Expr> {
    if let Some(folded) = fold_constant_operands(expr, schema) {
        return resolve_expr(&folded, schema);
    }
    if let Some(rewritten) = rewrite_numeric(expr, schema) {
        // On a decimal column the rewrite keeps non-literal `IN` items and
        // `BETWEEN` bounds, which may hold a CASE.
        return resolve_nested(&rewritten, schema);
    }
    if let Some((equal, distinct)) = distinct_from_equality(expr, schema) {
        let equal = resolve_nested(&equal, schema)?;
        return Ok(if distinct {
            equal.is_not_true()
        } else {
            equal.is_true()
        });
    }
    match expr {
        // A predicate wrapped in NOT or IS [NOT] TRUE/FALSE compares the same
        // literal, so it has to be narrowed the same way.
        Expr::Not(inner) => Ok(Expr::Not(Box::new(resolve_expr(inner.as_ref(), schema)?))),
        Expr::IsTrue(inner) => Ok(Expr::IsTrue(Box::new(resolve_expr(inner, schema)?))),
        Expr::IsFalse(inner) => Ok(Expr::IsFalse(Box::new(resolve_expr(inner, schema)?))),
        Expr::IsNotTrue(inner) => Ok(Expr::IsNotTrue(Box::new(resolve_expr(inner, schema)?))),
        Expr::IsNotFalse(inner) => Ok(Expr::IsNotFalse(Box::new(resolve_expr(inner, schema)?))),
        Expr::Between(Between {
            expr: inner_expr,
            low,
            high,
            negated,
        }) => {
            if let Some(inner_expr_type) = resolve_column_type(inner_expr.as_ref(), schema) {
                Ok(Expr::Between(Between {
                    expr: inner_expr.clone(),
                    low: Box::new(coerce_compared_operand(low, &inner_expr_type, schema)?),
                    high: Box::new(coerce_compared_operand(high, &inner_expr_type, schema)?),
                    negated: *negated,
                }))
            } else {
                resolve_nested(expr, schema)
            }
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            let coerce = if is_comparison_expr(expr) {
                coerce_compared_operand
            } else {
                coerce_operand
            };
            if matches!(op, Operator::And | Operator::Or) {
                Ok(Expr::BinaryExpr(BinaryExpr {
                    left: Box::new(resolve_expr(left.as_ref(), schema)?),
                    op: *op,
                    right: Box::new(resolve_expr(right.as_ref(), schema)?),
                }))
            } else if let Some(left_type) = resolve_column_type(left.as_ref(), schema) {
                match right.as_ref() {
                    Expr::Literal(..) | Expr::Cast(_) => match coerce(right, &left_type, schema) {
                        Ok(right) => Ok(Expr::BinaryExpr(BinaryExpr {
                            left: left.clone(),
                            op: *op,
                            right: Box::new(right),
                        })),
                        Err(_) if is_arithmetic(op) => resolve_nested(expr, schema),
                        Err(error) => Err(error),
                    },
                    // Let DataFusion coerce other expressions. Recursively resolving them
                    // can narrow literals to an inner column's type before arithmetic promotes
                    // its operands, for example the 0.5 in `float_col = int_col + 0.5`.
                    _ => resolve_nested(expr, schema),
                }
            } else if let Some(right_type) = resolve_column_type(right.as_ref(), schema) {
                match left.as_ref() {
                    Expr::Literal(..) | Expr::Cast(_) => match coerce(left, &right_type, schema) {
                        Ok(left) => Ok(Expr::BinaryExpr(BinaryExpr {
                            left: Box::new(left),
                            op: *op,
                            right: right.clone(),
                        })),
                        Err(_) if is_arithmetic(op) => resolve_nested(expr, schema),
                        Err(error) => Err(error),
                    },
                    _ => resolve_nested(expr, schema),
                }
            } else {
                resolve_nested(expr, schema)
            }
        }
        Expr::InList(in_list) => {
            if let Some(resolved_type) = resolve_column_type(in_list.expr.as_ref(), schema) {
                // Like a comparison operand, only a literal is narrowed to the
                // column type. Narrowing the literals of a compound item can
                // overflow before DataFusion promotes it, such as the 128 in `x + 128`.
                let resolved_values = in_list
                    .list
                    .iter()
                    .map(|item| match item {
                        Expr::Literal(..) | Expr::Cast(_) => {
                            coerce_compared_operand(item, &resolved_type, schema)
                        }
                        _ => resolve_operand(item, schema),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Expr::in_list(
                    in_list.expr.as_ref().clone(),
                    resolved_values,
                    in_list.negated,
                ))
            } else {
                resolve_nested(expr, schema)
            }
        }
        Expr::Case(case) => match lower_simple_case(case) {
            Some(lowered) => resolve_expr(&lowered, schema),
            None => resolve_nested(expr, schema),
        },
        _ => resolve_nested(expr, schema),
    }
}

/// `x IS NOT DISTINCT FROM v` with a non-NULL literal `v` is `(x = v) IS TRUE`,
/// and `IS DISTINCT FROM` is `(x = v) IS NOT TRUE`. Returns that equality, as
/// `numeric_coercion::rewrite` resolves it, and whether the operator is `IS
/// DISTINCT FROM`, when the equality needs that rewrite: the literal is one the
/// column type cannot hold, such as 200 on an `Int8` column or 1.255 on a
/// `Decimal(10, 2)` column, which the plain literal coercion rejects.
fn distinct_from_equality(expr: &Expr, schema: &dyn ColumnTypes) -> Option<(Expr, bool)> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expr else {
        return None;
    };
    let distinct = match op {
        Operator::IsDistinctFrom => true,
        Operator::IsNotDistinctFrom => false,
        _ => return None,
    };
    let is_value = |expr: &Expr| extract_literal(expr).is_some_and(|value| !value.is_null());
    if !is_value(left) && !is_value(right) {
        return None;
    }
    let equal = Expr::BinaryExpr(BinaryExpr::new(left.clone(), Operator::Eq, right.clone()));
    Some((rewrite_numeric(&equal, schema)?, distinct))
}

/// Lowers a simple `CASE operand WHEN value ...` to `CASE WHEN operand = value
/// ...`, so each equality is resolved like a plain comparison. Lance's parser
/// already does this, but DataFusion builds a function argument's CASE with
/// its operand attached. A volatile operand is left alone, since lowering
/// would evaluate it once per WHEN; the planner rejects such a CASE.
fn lower_simple_case(case: &Case) -> Option<Expr> {
    let operand = case.expr.as_deref()?;
    if operand.is_volatile() {
        return None;
    }
    let when_then_expr = case
        .when_then_expr
        .iter()
        .map(|(when, then)| {
            (
                Box::new(operand.clone().eq(when.as_ref().clone())),
                then.clone(),
            )
        })
        .collect();
    Some(Expr::Case(Case::new(
        None,
        when_then_expr,
        case.else_expr.clone(),
    )))
}

/// Coerces an operand compared with a column to the column's type, then
/// resolves what is inside it, such as a CASE under a CAST, which
/// `coerce_expr` leaves as it is.
fn coerce_operand(expr: &Expr, dtype: &DataType, schema: &dyn ColumnTypes) -> Result<Expr> {
    resolve_operand(&coerce_expr(expr, dtype)?, schema)
}

/// Like `coerce_operand`, but leaves a string compared with a date, time or
/// timestamp column for DataFusion to parse as a date, a time in the column's
/// unit or a nanosecond timestamp, as it does in a comparison nested in
/// another expression.
fn coerce_compared_operand(
    expr: &Expr,
    dtype: &DataType,
    schema: &dyn ColumnTypes,
) -> Result<Expr> {
    let is_string = matches!(
        expr,
        Expr::Literal(
            ScalarValue::Utf8(_) | ScalarValue::LargeUtf8(_) | ScalarValue::Utf8View(_),
            _
        )
    );
    let is_temporal = matches!(
        dtype,
        DataType::Timestamp(..)
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
    );
    if is_string && is_temporal {
        Ok(expr.clone())
    } else {
        coerce_operand(expr, dtype, schema)
    }
}

/// Resolves every comparison nested in `expr` as a standalone filter would be
/// resolved, wherever it sits: in a CASE branch, a function argument or a
/// comparison on a boolean. Nothing else is coerced: arithmetic and other
/// operands are left for DataFusion to promote, since narrowing their
/// literals to a column type can overflow, for example the 300 in
/// `uint8_col + 300`. `expr` itself is left to the caller.
///
/// Narrowing a nested comparison is best effort. DataFusion parses function
/// arguments itself, so `0.06` there is a double, which may not convert to the
/// column type the way Lance's own literals do. Such a comparison is left for
/// DataFusion to coerce.
fn resolve_nested(expr: &Expr, schema: &dyn ColumnTypes) -> Result<Expr> {
    Ok(expr
        .clone()
        .map_children(|child| Ok(Transformed::yes(resolve_operand(&child, schema)?)))?
        .data)
}

/// Resolves `expr` with `resolve_expr` when it is a comparison or a simple
/// CASE, otherwise only the comparisons nested in it. A comparison whose
/// literal does not convert to the column type is kept as it is, with only
/// the comparisons nested in it resolved.
fn resolve_operand(expr: &Expr, schema: &dyn ColumnTypes) -> Result<Expr> {
    match expr {
        Expr::Case(Case { expr: Some(_), .. }) => resolve_expr(expr, schema),
        // A generated filter can chain hundreds of operands, one level each.
        Expr::BinaryExpr(BinaryExpr { op, .. }) if is_logical(op) => {
            let operands = logical_operands(expr, op)
                .into_iter()
                .map(|operand| resolve_operand(operand, schema))
                .collect::<Result<VecDeque<_>>>()?;
            Planner::balanced_binary_expr(operands, *op)
        }
        Expr::Not(inner) => Ok(Expr::Not(Box::new(resolve_operand(inner, schema)?))),
        _ if is_comparison_expr(expr) => {
            resolve_expr(expr, schema).or_else(|_| resolve_nested(expr, schema))
        }
        _ => resolve_nested(expr, schema),
    }
}

fn is_logical(op: &Operator) -> bool {
    matches!(op, Operator::And | Operator::Or)
}

/// The operands of the chain of `op` at the top of `expr`, in order.
fn logical_operands<'a>(expr: &'a Expr, op: &Operator) -> Vec<&'a Expr> {
    let mut operands = Vec::new();
    let mut pending = vec![expr];
    while let Some(expr) = pending.pop() {
        match expr {
            Expr::BinaryExpr(chain) if chain.op == *op => {
                pending.extend([chain.right.as_ref(), chain.left.as_ref()]);
            }
            operand => operands.push(operand),
        }
    }
    operands
}

/// How deep [`resolve_comparisons`] recurses, where a chain of `AND` or `OR` is
/// one level. A level can take over 10 KiB of a 2 MiB stack in a debug build.
const MAX_RESOLVED_DEPTH: usize = 64;

fn is_nested_deeper_than(expr: &Expr, max_depth: usize) -> Result<bool> {
    let mut pending = vec![(expr, 0)];
    while let Some((parent, depth)) = pending.pop() {
        if depth > max_depth {
            return Ok(true);
        }
        let chain = match parent {
            Expr::BinaryExpr(BinaryExpr { op, .. }) if is_logical(op) => Some(op),
            _ => None,
        };
        parent.apply_children(|child| {
            let continues_chain = matches!(
                child,
                Expr::BinaryExpr(BinaryExpr { op, .. }) if Some(op) == chain
            );
            pending.push((child, depth + usize::from(!continues_chain)));
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    Ok(false)
}

/// Narrows the literals compared with a column in `expr` to the column's type,
/// as [`resolve_expr`] does, so `float32_col = 0.1` compares as `Float32`.
///
/// Unlike [`resolve_expr`], a comparison whose literal does not convert to the
/// column type, such as `int32_col = '3'`, is kept for DataFusion to coerce. Use
/// it for expressions that DataFusion's own SQL planner built.
///
/// Chains of `AND` and `OR` can have any length, and come back as balanced trees.
/// An expression with more than 64 other levels, such as a sum of 100 terms, is
/// returned unchanged, since resolving it could overflow the stack.
pub fn resolve_comparisons(expr: &Expr, schema: &dyn ColumnTypes) -> Result<Expr> {
    if is_nested_deeper_than(expr, MAX_RESOLVED_DEPTH)? {
        return Ok(expr.clone());
    }
    resolve_operand(expr, schema)
}

/// Whether `op` is arithmetic on its operands. A literal operand of
/// arithmetic on a column is narrowed to the column's type when it converts,
/// so `int32_col * 2` stays `Int32`. One that does not, such as the `1.5` in
/// `int32_col * 1.5` or the `300` in `uint8_col + 300`, is left for DataFusion
/// to promote, as it is in arithmetic nested in another expression.
fn is_arithmetic(op: &Operator) -> bool {
    op.is_numerical_operators()
        || matches!(
            op,
            Operator::BitwiseAnd
                | Operator::BitwiseOr
                | Operator::BitwiseXor
                | Operator::BitwiseShiftLeft
                | Operator::BitwiseShiftRight
        )
}

/// Whether `expr` is a comparison `resolve_expr` narrows a literal operand of.
/// Arithmetic is not, so `uint8_col + 300` still promotes; a comparison on it,
/// such as `uint8_col + 300 > 400`, leaves the arithmetic to DataFusion.
fn is_comparison_expr(expr: &Expr) -> bool {
    match expr {
        Expr::BinaryExpr(BinaryExpr { op, .. }) => is_comparison(op),
        Expr::Between(_) | Expr::InList(_) => true,
        _ => false,
    }
}

/// Coerce expression of literals to column type.
///
/// Parameters
///
/// - *expr*: a datafusion logical expression
/// - *dtype*: a lance data type
pub fn coerce_expr(expr: &Expr, dtype: &DataType) -> Result<Expr> {
    match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => Ok(Expr::BinaryExpr(BinaryExpr {
            left: Box::new(coerce_expr(left, dtype)?),
            op: *op,
            right: Box::new(coerce_expr(right, dtype)?),
        })),
        // As a `Float32`, `1e-50` is zero and `1e39` is infinity, which a column
        // may hold. DataFusion widens the column to compare it with such a double.
        Expr::Literal(ScalarValue::Float64(Some(value)), _)
            if is_float32(dtype) && !fits_float32(*value) =>
        {
            Ok(expr.clone())
        }
        literal_expr @ Expr::Literal(..) => Ok(resolve_value(literal_expr, dtype)?),
        Expr::Cast(_) => Ok(narrow_double_literal(expr, dtype).unwrap_or_else(|| expr.clone())),
        _ => Ok(expr.clone()),
    }
}

/// Whether a column of type `dtype` holds `Float32` values, plain or in a
/// dictionary.
fn is_float32(dtype: &DataType) -> bool {
    match dtype {
        DataType::Dictionary(_, value_type) => **value_type == DataType::Float32,
        _ => *dtype == DataType::Float32,
    }
}

/// Whether `value` as a `Float32` is at most rounded. A nonzero value must not
/// become zero, nor a finite one infinity.
fn fits_float32(value: f64) -> bool {
    let narrowed = value as f32;
    (narrowed == 0.0) == (value == 0.0) && narrowed.is_infinite() == value.is_infinite()
}

/// Narrows a double literal such as `CAST(0.5 AS double)` to a `Float32` column's
/// type when the value converts exactly, so the column is not cast and stays
/// indexable.
fn narrow_double_literal(expr: &Expr, dtype: &DataType) -> Option<Expr> {
    let Expr::Cast(cast) = expr else {
        return None;
    };
    let Expr::Literal(value, _) = cast.expr.as_ref() else {
        return None;
    };
    if *dtype != DataType::Float32 || *cast.field.data_type() != DataType::Float64 {
        return None;
    }
    let ScalarValue::Float64(value) = value.cast_to(&DataType::Float64).ok()? else {
        return None;
    };
    let narrowed = value.map(|value| value as f32);
    // `total_cmp` also tells NaN signs and signed zeros apart.
    let is_exact = value
        .zip(narrowed)
        .is_none_or(|(value, narrowed)| f64::from(narrowed).total_cmp(&value).is_eq());
    is_exact.then(|| lit(ScalarValue::Float32(narrowed)))
}

/// Coerce logical expression for filters to boolean.
///
/// Parameters
///
/// - *expr*: a datafusion logical expression
pub fn coerce_filter_type_to_boolean(expr: Expr) -> Expr {
    match expr {
        // Coerce regexp_match to boolean by checking for non-null
        Expr::ScalarFunction(sf) if sf.func.name() == "regexp_match" => {
            log::warn!(
                "regexp_match now is coerced to boolean, this may be changed in the future, please use `regexp_like` instead"
            );
            Expr::IsNotNull(Box::new(Expr::ScalarFunction(sf)))
        }

        // Only boolean operands need coercion. Null checks and comparisons must
        // preserve regexp_match's nullable list result.
        Expr::BinaryExpr(BinaryExpr { left, op, right })
            if matches!(op, Operator::And | Operator::Or) =>
        {
            Expr::BinaryExpr(BinaryExpr {
                left: Box::new(coerce_filter_type_to_boolean(*left)),
                op,
                right: Box::new(coerce_filter_type_to_boolean(*right)),
            })
        }
        Expr::Not(inner) => Expr::Not(Box::new(coerce_filter_type_to_boolean(*inner))),

        // Pass-through for all other nodes
        other => other,
    }
}

/// Convert a field path string into a DataFusion expression.
///
/// This function handles:
/// - Simple column names: "column"
/// - Nested paths: "parent.child" or "parent.child.grandchild"
/// - Backtick-escaped field names: "parent.`field.with.dots`"
///
/// # Arguments
///
/// * `field_path` - The field path to convert. Supports simple columns, nested paths,
///   and backtick-escaped field names.
///
/// # Returns
///
/// Returns `Result<Expr>` - Ok with the DataFusion expression, or Err if the path
/// could not be parsed.
///
/// # Example
///
/// ```
/// use lance_datafusion::logical_expr::field_path_to_expr;
///
/// // Simple column
/// let expr = field_path_to_expr("column_name").unwrap();
///
/// // Nested field
/// let expr = field_path_to_expr("parent.child").unwrap();
///
/// // Backtick-escaped field with dots
/// let expr = field_path_to_expr("parent.`field.with.dots`").unwrap();
/// ```
pub fn field_path_to_expr(field_path: &str) -> Result<Expr> {
    // Parse the field path to handle nested fields and backtick-escaped names
    let parts = lance_core::datatypes::parse_field_path(field_path)?;

    if parts.is_empty() {
        return Err(Error::invalid_input(format!(
            "Invalid empty field path: {}",
            field_path
        )));
    }

    // Build the column expression, handling nested fields.
    let mut expr = Expr::Column(datafusion::common::Column::new_unqualified(
        parts[0].clone(),
    ));
    for part in &parts[1..] {
        expr = expr.field(part.as_str());
    }

    Ok(expr)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::{Array, RecordBatch};
    use arrow_schema::{Field, Schema as ArrowSchema};
    use datafusion::common::Column;

    #[test]
    fn test_resolve_comparisons_keeps_unconvertible_literals() {
        let schema = ArrowSchema::new(vec![
            Field::new("f", DataType::Float32, true),
            Field::new("i", DataType::Int32, true),
        ]);
        let column = |name: &str| Expr::Column(Column::from_name(name));
        let kept = column("i").eq(lit("3"));
        assert!(resolve_expr(&kept, &schema).is_err());

        let expr = column("f").eq(lit(0.1_f64)).and(kept.clone());
        assert_eq!(
            resolve_comparisons(&expr, &schema).unwrap(),
            column("f").eq(lit(0.1_f32)).and(kept.clone())
        );

        let expr = !column("f")
            .in_list(vec![lit(0.1_f64)], false)
            .or(kept.clone());
        assert_eq!(
            resolve_comparisons(&expr, &schema).unwrap(),
            !column("f").in_list(vec![lit(0.1_f32)], false).or(kept)
        );
    }

    /// DataFusion nests a chain one level per operator. Resolving it must not
    /// recurse as deep, or a generated filter overflows the stack.
    #[rstest::rstest]
    #[case::top_level(|chain: Expr| chain)]
    #[case::negated(|chain: Expr| !chain)]
    #[case::operand(|chain: Expr| chain.is_true())]
    fn test_resolve_comparisons_in_long_chain(#[case] wrap: fn(Expr) -> Expr) {
        let schema = ArrowSchema::new(vec![Field::new("f", DataType::Float32, true)]);
        let column = || Expr::Column(Column::from_name("f"));
        let chain = (0..400)
            .map(|i| column().eq(lit(f64::from(i) + 0.1)))
            .reduce(Expr::or)
            .unwrap();
        let resolved = resolve_comparisons(&wrap(chain), &schema).unwrap();

        let mut narrowed = Vec::new();
        resolved
            .apply(|expr| {
                if let Expr::Literal(value, _) = expr {
                    narrowed.push(value.clone());
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        let expected = (0..400)
            .map(|i| ScalarValue::Float32(Some((f64::from(i) + 0.1) as f32)))
            .collect::<Vec<_>>();
        assert_eq!(narrowed, expected);
    }

    /// DataFusion's planner recurses over the chain too, so a filter that it plans
    /// is balanced first.
    #[test]
    fn test_plan_and_resolve_long_sql_chain() {
        let schema = ArrowSchema::new(vec![Field::new("f", DataType::Float32, true)]);
        let ctx = SessionContext::new();
        let state = ctx.state();
        let dialect = state.config_options().sql_parser.dialect;
        let filter = ["f = 0.1"; 1000].join(" OR ");
        let mut sql = state.sql_to_expr_with_alias(&filter, &dialect).unwrap();
        crate::udf::balance_filter_chains(&mut sql.expr);
        let df_schema = DFSchema::try_from(schema.clone()).unwrap();
        let expr = state
            .create_logical_expr_from_sql_expr(sql, &df_schema)
            .unwrap();
        let resolved = resolve_comparisons(&expr, &schema).unwrap();
        assert_eq!(resolved.to_string().matches("Float32(0.1)").count(), 1000);
    }

    #[test]
    fn test_resolve_comparisons_keeps_deep_arithmetic() {
        let schema = ArrowSchema::new(vec![Field::new("i", DataType::Int32, true)]);
        let sum = (0..400).fold(Expr::Column(Column::from_name("i")), |sum, _| {
            sum + lit(1_i64)
        });
        let filter = sum.gt(lit(5_i64));
        assert_eq!(resolve_comparisons(&filter, &schema).unwrap(), filter);
    }

    #[test]
    fn test_arrow_column_types_match_lance() {
        let leaf = |name: &str| Arc::new(Field::new(name, DataType::Int32, true));
        let inner = DataType::Struct(vec![leaf("x"), leaf("y.z")].into());
        let arrow = ArrowSchema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new(
                "s",
                DataType::Struct(
                    vec![leaf("x"), Arc::new(Field::new("t", inner.clone(), true))].into(),
                ),
                true,
            ),
            Field::new(
                "l",
                DataType::List(Arc::new(Field::new("item", inner.clone(), true))),
                true,
            ),
            Field::new("fl", DataType::FixedSizeList(leaf("item"), 2), true),
            Field::new(
                "fs",
                DataType::FixedSizeList(Arc::new(Field::new("item", inner, true)), 2),
                true,
            ),
            Field::new("ll", DataType::LargeList(leaf("item")), true),
            Field::new(
                "m",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Arc::new(Field::new("key", DataType::Utf8, false)),
                                leaf("value"),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false,
                ),
                true,
            ),
            Field::new(
                "d",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
        ]);
        let lance = Schema::try_from(&arrow).unwrap();
        let paths: &[&[&str]] = &[
            &["a"],
            &["missing"],
            &["dotted.name"],
            &["`dotted.name`"],
            &["s"],
            &["s", "x"],
            &["s", "t", "y.z"],
            &["s.x"],
            &["s.t.x"],
            &["s.t.`y.z`"],
            &["s", "missing"],
            &["s.missing"],
            &["a", "x"],
            &["l"],
            &["l.item"],
            &["l.item.x"],
            &["l", "item"],
            &["fl.item"],
            &["fs.item"],
            &["fs.item.x"],
            &["fs", "item"],
            &["ll.item"],
            &["m.entries.key"],
            &["m.entries"],
            &["m.entries.value"],
            &["m", "entries"],
            &["d"],
            &["`s`.x"],
            &[""],
            &[],
        ];
        for path in paths {
            assert_eq!(arrow.column_type(path), lance.column_type(path), "{path:?}");
        }
    }

    #[test]
    fn test_field_path_to_expr_preserves_case_sensitive_root_column() {
        let expr = field_path_to_expr("VECTOR").unwrap();

        assert_eq!(expr, Expr::Column(Column::new_unqualified("VECTOR")));
    }

    #[rstest::rstest]
    #[case::nested("Parent.Child", "Parent", vec!["Child"])]
    #[case::deeply_nested("Parent.Child.Leaf", "Parent", vec!["Child", "Leaf"])]
    #[case::escaped_child("Parent.`Child.With.Dot`", "Parent", vec!["Child.With.Dot"])]
    #[case::escaped_root("`Parent.With.Dot`.Child", "Parent.With.Dot", vec!["Child"])]
    #[case::escaped_nested(
        "`Parent.With.Dot`.`Child.With.Dot`.Leaf",
        "Parent.With.Dot",
        vec!["Child.With.Dot", "Leaf"]
    )]
    fn test_field_path_to_expr_preserves_nested_names(
        #[case] path: &str,
        #[case] root: &str,
        #[case] children: Vec<&str>,
    ) {
        let expr = field_path_to_expr(path).unwrap();
        let mut expected = Expr::Column(Column::new_unqualified(root));
        for name in children {
            expected = get_field(expected, name);
        }

        assert_eq!(expr, expected);
    }

    #[test]
    fn test_resolve_large_utf8() {
        let arrow_schema = ArrowSchema::new(vec![Field::new("a", DataType::LargeUtf8, false)]);
        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column("a".to_string().into())),
            op: Operator::Eq,
            right: Box::new(Expr::Literal(
                ScalarValue::Utf8(Some("a".to_string())),
                None,
            )),
        });

        let resolved = resolve_expr(&expr, &Schema::try_from(&arrow_schema).unwrap()).unwrap();
        match resolved {
            Expr::BinaryExpr(be) => {
                assert_eq!(
                    be.right.as_ref(),
                    &Expr::Literal(ScalarValue::LargeUtf8(Some("a".to_string())), None)
                )
            }
            _ => unreachable!("Expected BinaryExpr"),
        };
    }

    #[test]
    fn test_resolve_binary_expr_on_right() {
        let arrow_schema = ArrowSchema::new(vec![Field::new("a", DataType::Float64, false)]);
        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column("a".to_string().into())),
            op: Operator::Eq,
            right: Box::new(Expr::BinaryExpr(BinaryExpr {
                left: Box::new(Expr::Literal(ScalarValue::Int64(Some(2)), None)),
                op: Operator::Minus,
                right: Box::new(Expr::Literal(ScalarValue::Int64(Some(-1)), None)),
            })),
        });
        let resolved = resolve_expr(&expr, &Schema::try_from(&arrow_schema).unwrap()).unwrap();

        // The constant is folded first, then the result is coerced to the column type.
        assert_eq!(resolved, col("a").eq(lit(3.0_f64)));
    }

    #[test]
    fn test_resolve_expr_accepts_arc_schemas() {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "a",
            DataType::Float32,
            false,
        )]));
        let lance_schema = Arc::new(Schema::try_from(arrow_schema.as_ref()).unwrap());
        let expr = col("a").eq(lit(1_i64));

        let expected = col("a").eq(lit(1.0_f32));
        assert_eq!(resolve_expr(&expr, &lance_schema).unwrap(), expected);
        assert_eq!(resolve_expr(&expr, &arrow_schema).unwrap(), expected);
    }

    #[test]
    fn test_resolve_in_expr() {
        // Type coercion should apply for `A IN (0)` or `A NOT IN (0)`
        let arrow_schema = ArrowSchema::new(vec![Field::new("a", DataType::Float32, false)]);
        let expr = Expr::in_list(
            Expr::Column("a".to_string().into()),
            vec![Expr::Literal(ScalarValue::Float64(Some(0.0)), None)],
            false,
        );
        let resolved = resolve_expr(&expr, &Schema::try_from(&arrow_schema).unwrap()).unwrap();
        let expected = Expr::in_list(
            Expr::Column("a".to_string().into()),
            vec![Expr::Literal(ScalarValue::Float32(Some(0.0)), None)],
            false,
        );
        assert_eq!(resolved, expected);

        let expr = Expr::in_list(
            Expr::Column("a".to_string().into()),
            vec![Expr::Literal(ScalarValue::Float64(Some(0.0)), None)],
            true,
        );
        let resolved = resolve_expr(&expr, &Schema::try_from(&arrow_schema).unwrap()).unwrap();
        let expected = Expr::in_list(
            Expr::Column("a".to_string().into()),
            vec![Expr::Literal(ScalarValue::Float32(Some(0.0)), None)],
            true,
        );
        assert_eq!(resolved, expected);
    }

    /// An `IN` list on a `Float32` field of a struct is coerced to the field
    /// type, as on a top-level column, so 0.3 matches the stored 0.3f32.
    #[rstest::rstest]
    #[case::in_list("s.x IN (0.3, 0.4)", vec![Some(true), Some(false), None])]
    #[case::not_in_list("s.x NOT IN (0.3, 0.4)", vec![Some(false), Some(true), None])]
    #[case::with_null("s.x IN (0.3, NULL)", vec![Some(true), None, None])]
    #[case::top_level("x IN (0.3, 0.4)", vec![Some(true), Some(false), None])]
    fn test_resolve_in_list_on_nested_float32(
        #[case] sql: &str,
        #[case] expected: Vec<Option<bool>>,
    ) {
        use arrow_array::{
            Array, ArrayRef, BooleanArray, Float32Array, RecordBatch, StructArray, cast::AsArray,
        };
        let values: ArrayRef = Arc::new(Float32Array::from(vec![Some(0.3), Some(0.5), None]));
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Float32, true)),
            values.clone(),
        )]);
        let batch =
            RecordBatch::try_from_iter([("s", Arc::new(nested) as ArrayRef), ("x", values)])
                .unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner.parse_filter(sql).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result.as_boolean(), &BooleanArray::from(expected), "{sql}");
    }

    /// A compound item of an `IN` list on an `Int8` field keeps numeric
    /// promotion: `100 + 100` is 200 rather than the -56 it wraps to as `Int8`,
    /// and `x + 128` adds as `Int64` rather than failing to narrow 128.
    #[rstest::rstest]
    #[case::nested_constant_sum("s.q IN (100 + 100, 44)", [Some(false), Some(true), Some(false), None])]
    #[case::nested_column_sum("s.q IN (x + 128)", [Some(false), Some(false), Some(true), None])]
    #[case::nested_not_in_column_sum("s.q NOT IN (x + 128)", [Some(true), Some(true), Some(false), None])]
    #[case::constant_sum("q IN (100 + 100, 44)", [Some(false), Some(true), Some(false), None])]
    #[case::column_sum("q IN (x + 128)", [Some(false), Some(false), Some(true), None])]
    fn test_resolve_in_list_compound_items_on_int8(
        #[case] sql: &str,
        #[case] expected: [Option<bool>; 4],
    ) {
        use arrow_array::{
            ArrayRef, BooleanArray, Int8Array, Int64Array, RecordBatch, StructArray, cast::AsArray,
        };
        let q: ArrayRef = Arc::new(Int8Array::from(vec![Some(-56), Some(44), Some(1), None]));
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("q", DataType::Int8, true)),
            q.clone(),
        )]);
        let x: ArrayRef = Arc::new(Int64Array::from(vec![0, 0, -127, 0]));
        let batch =
            RecordBatch::try_from_iter([("s", Arc::new(nested) as ArrayRef), ("q", q), ("x", x)])
                .unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner
            .parse_filter(sql)
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_boolean(),
            &BooleanArray::from(expected.to_vec()),
            "{sql}"
        );
    }

    #[rstest::rstest]
    #[case::half("x > CAST(0.5 AS DOUBLE)", col("x").gt(lit(0.5_f32)))]
    #[case::reversed("CAST(0.5 AS DOUBLE) < x", lit(0.5_f32).lt(col("x")))]
    #[case::negative_infinity("x < CAST('-inf' AS DOUBLE)", col("x").lt(lit(f32::NEG_INFINITY)))]
    #[case::null("x > CAST(NULL AS DOUBLE)", col("x").gt(lit(ScalarValue::Float32(None))))]
    #[case::between(
        "x BETWEEN 0.0 AND CAST(0.5 AS DOUBLE)",
        col("x").between(lit(0.0_f32), lit(0.5_f32))
    )]
    #[case::in_list("x IN (CAST(0.5 AS DOUBLE))", col("x").in_list(vec![lit(0.5_f32)], false))]
    #[case::inexact(
        "x = CAST(0.1 AS DOUBLE)",
        col("x").eq(cast(lit(0.1), DataType::Float64))
    )]
    #[case::inexact_sum(
        "x = CAST(1.0 + 0.2 AS DOUBLE)",
        col("x").eq(cast(lit(1.0) + lit(0.2), DataType::Float64))
    )]
    #[case::overflow(
        "x > CAST(1e300 AS DOUBLE)",
        col("x").gt(cast(lit(1e300), DataType::Float64))
    )]
    #[case::underflow(
        "x > CAST(1e-300 AS DOUBLE)",
        col("x").gt(cast(lit(1e-300), DataType::Float64))
    )]
    #[case::bare_rounded("x = 0.1", col("x").eq(lit(0.1_f32)))]
    #[case::bare_overflow("x = 1e39", col("x").eq(lit(1e39)))]
    #[case::bare_underflow("-1e-50 < x", lit(-1e-50).lt(col("x")))]
    #[case::case_when(
        "CASE WHEN x = 0.5 THEN TRUE ELSE FALSE END",
        Expr::Case(Case::new(
            None,
            vec![(Box::new(col("x").eq(lit(0.5_f32))), Box::new(lit(true)))],
            Some(Box::new(lit(false)))
        ))
    )]
    #[case::simple_case(
        "CASE x WHEN 0.5 THEN TRUE ELSE FALSE END",
        Expr::Case(Case::new(
            None,
            vec![(Box::new(col("x").eq(lit(0.5_f32))), Box::new(lit(true)))],
            Some(Box::new(lit(false)))
        ))
    )]
    #[case::case_compared(
        "CASE WHEN x = 0.5 THEN 1 ELSE 0 END = 1",
        Expr::Case(Case::new(
            None,
            vec![(Box::new(col("x").eq(lit(0.5_f32))), Box::new(lit(1_i64)))],
            Some(Box::new(lit(0_i64)))
        ))
        .eq(lit(1_i64))
    )]
    fn test_resolve_double_literal_on_float32(#[case] sql: &str, #[case] expected: Expr) {
        let schema = ArrowSchema::new(vec![Field::new("x", DataType::Float32, true)]);
        let planner = crate::planner::Planner::new(Arc::new(schema));
        assert_eq!(planner.parse_filter(sql).unwrap(), expected, "{sql}");
    }

    /// A literal that `Float32` turns into zero or infinity does not match the
    /// zeros and infinities of the column.
    #[rstest::rstest]
    #[case::underflow_eq("x = 1e-50", [false, false, false, false, false])]
    #[case::underflow_not_eq("x != 1e-50", [true, true, true, true, true])]
    #[case::underflow_gt_eq("x >= 1e-50", [false, false, true, true, true])]
    #[case::underflow_lt("x < 1e-50", [true, true, false, false, false])]
    #[case::negative_underflow("x > -1e-50", [true, true, true, true, true])]
    #[case::overflow_eq("x = 1e39", [false, false, false, false, false])]
    #[case::overflow_gt("x > 1e39", [false, false, false, false, true])]
    #[case::overflow_lt("x < 1e39", [true, true, true, true, false])]
    #[case::between("x BETWEEN 1e-50 AND 1e39", [false, false, true, true, false])]
    #[case::in_list("x IN (1e-50, 0.1, 1e39)", [false, false, true, false, false])]
    fn test_double_outside_float32_range(
        #[case] sql: &str,
        #[case] expected: [bool; 5],
        #[values(false, true)] is_dictionary: bool,
    ) {
        let values = arrow_array::Float32Array::from(vec![0.0, -0.0, 0.1, f32::MAX, f32::INFINITY]);
        let x: arrow_array::ArrayRef = if is_dictionary {
            let keys = arrow_array::Int32Array::from_iter_values(0..5);
            Arc::new(arrow_array::DictionaryArray::new(keys, Arc::new(values)))
        } else {
            Arc::new(values)
        };
        let batch = RecordBatch::try_from_iter([("x", x)]).unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_filter(sql).unwrap())
            .unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_boolean(),
            &arrow_array::BooleanArray::from(expected.to_vec()),
            "{sql}"
        );
    }

    #[test]
    fn test_resolve_column_type() {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("int", DataType::Int32, true),
            Field::new(
                "st",
                DataType::Struct(
                    vec![
                        Field::new("str", DataType::Utf8, true),
                        Field::new("Child.With.Dot", DataType::Int32, true),
                        Field::new(
                            "st",
                            DataType::Struct(
                                vec![Field::new("float", DataType::Float64, true)].into(),
                            ),
                            true,
                        ),
                    ]
                    .into(),
                ),
                true,
            ),
        ]));
        let schema = Schema::try_from(schema.as_ref()).unwrap();

        assert_eq!(
            resolve_column_type(&col("int"), &schema),
            Some(DataType::Int32)
        );
        assert_eq!(
            resolve_column_type(&col("st").field("str"), &schema),
            Some(DataType::Utf8)
        );
        assert_eq!(
            resolve_column_type(&col("st").field("st").field("float"), &schema),
            Some(DataType::Float64)
        );

        assert_eq!(
            resolve_column_type(&field_path_to_expr("st.`Child.With.Dot`").unwrap(), &schema),
            Some(DataType::Int32)
        );

        let variadic = |names: &[&str]| {
            let args = std::iter::once(col("st")).chain(names.iter().map(|name| lit(*name)));
            datafusion_functions::core::get_field().call(args.collect())
        };
        assert_eq!(
            resolve_column_type(&variadic(&["st", "float"]), &schema),
            Some(DataType::Float64)
        );
        assert_eq!(resolve_column_type(&variadic(&[]), &schema), None);

        assert_eq!(resolve_column_type(&col("x"), &schema), None);
        assert_eq!(resolve_column_type(&col("str"), &schema), None);
        assert_eq!(resolve_column_type(&col("float"), &schema), None);
        assert_eq!(
            resolve_column_type(&col("st").field("str").eq(lit("x")), &schema),
            None
        );
    }

    #[test]
    fn test_resolve_utf8view_literal_against_utf8_column() {
        // Simulates DataFusion 43+ producing a Utf8View literal (e.g. from md5())
        // being compared against a Utf8 column stored in Lance.
        let arrow_schema = ArrowSchema::new(vec![Field::new("hash", DataType::Utf8, false)]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column("hash".to_string().into())),
            op: Operator::Eq,
            right: Box::new(Expr::Literal(
                ScalarValue::Utf8View(Some("abc".to_string())),
                None,
            )),
        });

        let resolved = resolve_expr(&expr, &schema).unwrap();
        match resolved {
            Expr::BinaryExpr(be) => {
                assert_eq!(
                    be.right.as_ref(),
                    &Expr::Literal(ScalarValue::Utf8(Some("abc".to_string())), None)
                )
            }
            _ => unreachable!("Expected BinaryExpr"),
        }
    }

    #[test]
    fn test_resolve_typed_null_against_dictionary_column() {
        // A dictionary-encoded string column, e.g. a categorical field.
        let dict_ty = DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8));
        let arrow_schema = ArrowSchema::new(vec![Field::new("etld", dict_ty, true)]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        // A typed null must be wrapped in the dictionary type, not left as a bare
        // `Utf8(None)` literal sitting next to a `Dictionary(...)` column.
        let expected_null = Expr::Literal(
            ScalarValue::Dictionary(Box::new(DataType::Int16), Box::new(ScalarValue::Utf8(None))),
            None,
        );

        // `etld = <typed null>` built directly via the API, as opposed to coming
        // through SQL parsing.
        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column("etld".to_string().into())),
            op: Operator::Eq,
            right: Box::new(Expr::Literal(ScalarValue::Utf8(None), None)),
        });
        match resolve_expr(&expr, &schema).unwrap() {
            Expr::BinaryExpr(be) => assert_eq!(be.right.as_ref(), &expected_null),
            other => unreachable!("Expected BinaryExpr, got {other:?}"),
        }

        // `etld IN ('a', <typed null>)` — a typed value mixed with a typed null,
        // both already typed as Utf8. Every list element is wrapped in the
        // dictionary type.
        let expr = Expr::in_list(
            Expr::Column("etld".to_string().into()),
            vec![
                Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(None), None),
            ],
            false,
        );
        let expected = Expr::in_list(
            Expr::Column("etld".to_string().into()),
            vec![
                Expr::Literal(
                    ScalarValue::Dictionary(
                        Box::new(DataType::Int16),
                        Box::new(ScalarValue::Utf8(Some("a".to_string()))),
                    ),
                    None,
                ),
                expected_null,
            ],
            false,
        );
        assert_eq!(resolve_expr(&expr, &schema).unwrap(), expected);
    }

    fn constant_expression_batch() -> arrow_array::RecordBatch {
        use arrow_array::{Float64Array, Int8Array, UInt8Array};
        arrow_array::RecordBatch::try_from_iter(vec![
            (
                "i",
                Arc::new(Int8Array::from(vec![Some(-56), Some(50), Some(100), None]))
                    as arrow_array::ArrayRef,
            ),
            (
                "u",
                Arc::new(UInt8Array::from(vec![Some(0), Some(10), Some(255), None])),
            ),
            (
                "f",
                Arc::new(Float64Array::from(vec![
                    Some(3.0),
                    Some(3.5),
                    Some(1.0),
                    None,
                ])),
            ),
        ])
        .unwrap()
    }

    /// Plans the filter `sql` on [`constant_expression_batch`] and evaluates it,
    /// returning the first planning or evaluation error as text.
    fn evaluate_filter(sql: &str) -> std::result::Result<arrow_array::ArrayRef, String> {
        let batch = constant_expression_batch();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner.parse_filter(sql).map_err(|e| e.to_string())?;
        let expr = planner.optimize_expr(expr).map_err(|e| e.to_string())?;
        let expr = planner
            .create_physical_expr(&expr)
            .map_err(|e| e.to_string())?;
        let value = expr.evaluate(&batch).map_err(|e| e.to_string())?;
        value
            .into_array(batch.num_rows())
            .map_err(|e| e.to_string())
    }

    /// A constant expression keeps its own value whichever side of the
    /// comparison it is on: `i < 100 + 100` matches the same rows as
    /// `100 + 100 > i` and `i < 200`, rather than adding the literals as `Int8`.
    /// It is evaluated as written, in its literals' own types, before only its
    /// result is narrowed to the column type.
    #[rstest::rstest]
    #[case::sum_above_type("i < 100 + 100", [Some(true), Some(true), Some(true), None])]
    #[case::sum_above_type_reversed("100 + 100 > i", [Some(true), Some(true), Some(true), None])]
    #[case::gt_sum_above_type("i > 100 + 100", [Some(false), Some(false), Some(false), None])]
    #[case::eq_sum_above_type("i = 100 + 100", [Some(false), Some(false), Some(false), None])]
    #[case::in_sum_above_type("i IN (100 + 100)", [Some(false), Some(false), Some(false), None])]
    #[case::between_sum_above_type(
        "i BETWEEN 100 + 100 AND 127",
        [Some(false), Some(false), Some(false), None]
    )]
    #[case::max_plus_one("i < 127 + 1", [Some(true), Some(true), Some(true), None])]
    #[case::operand_above_type("i < 200 - 100", [Some(true), Some(true), Some(false), None])]
    #[case::float_operand("i > 1.5 + 1", [Some(false), Some(true), Some(true), None])]
    #[case::in_range("i = 25 * 2", [Some(false), Some(true), Some(false), None])]
    #[case::shift_above_type("(1 << 7) > i", [Some(true), Some(true), Some(true), None])]
    #[case::shift_above_type_column_first("i < (1 << 7)", [Some(true), Some(true), Some(true), None])]
    #[case::unsigned_below_zero("u > 0 - 1", [Some(true), Some(true), Some(true), None])]
    #[case::unsigned_difference_below_zero(
        "u < 5 - 10",
        [Some(false), Some(false), Some(false), None]
    )]
    #[case::integers_before_float(
        "9007199254740993 - 9007199254740992 = f",
        [Some(false), Some(false), Some(true), None]
    )]
    #[case::integers_before_float_column_first(
        "f = 9007199254740993 - 9007199254740992",
        [Some(false), Some(false), Some(true), None]
    )]
    #[case::integer_division("7 / 2 = f", [Some(true), Some(false), Some(false), None])]
    #[case::integer_division_column_first("f = 7 / 2", [Some(true), Some(false), Some(false), None])]
    #[case::float_division("f = 7.0 / 2.0", [Some(false), Some(true), Some(false), None])]
    #[case::distinct_from_sum_above_type(
        "i IS DISTINCT FROM 100 + 100",
        [Some(true), Some(true), Some(true), Some(true)]
    )]
    #[case::null_operand("i = 1 + NULL", [None, None, None, None])]
    #[case::null_operand_reversed("1 + NULL = i", [None, None, None, None])]
    fn constant_expressions_keep_their_value(
        #[case] sql: &str,
        #[case] expected: [Option<bool>; 4],
    ) {
        use arrow_array::{BooleanArray, cast::AsArray};

        let result = evaluate_filter(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(
            result.as_boolean(),
            &BooleanArray::from(expected.to_vec()),
            "{sql}"
        );
    }

    /// A constant expression that fails, such as a division by zero, still
    /// fails instead of being evaluated in the column type.
    #[rstest::rstest]
    #[case::constant_first("7 / 0 = f")]
    #[case::column_first("f = 7 / 0")]
    #[case::integer_column("i = 7 / 0")]
    #[case::remainder("i = 7 % 0")]
    fn constant_expressions_keep_their_errors(#[case] sql: &str) {
        let error = evaluate_filter(sql).expect_err(sql);
        assert!(error.contains("Divide by zero"), "{sql}: {error}");
    }

    /// A folded constant that fits the column type is still narrowed to it, so
    /// the comparison stays on the bare column and a scalar index applies.
    #[rstest::rstest]
    #[case::sum("i = 25 * 2", col("i").eq(lit(50_i8)))]
    #[case::reversed("25 * 2 = i", lit(50_i8).eq(col("i")))]
    #[case::in_list("i IN (25 * 2)", col("i").in_list(vec![lit(50_i8)], false))]
    fn constant_expressions_plan_on_column(#[case] sql: &str, #[case] expected: Expr) {
        let batch = constant_expression_batch();
        let planner = crate::planner::Planner::new(batch.schema());
        assert_eq!(planner.parse_filter(sql).unwrap(), expected, "{sql}");
    }

    /// A shift whose exact result a `UInt64` column holds compares with that
    /// result on the bare column, although it wraps as `Int64`.
    #[rstest::rstest]
    #[case::column_first("w = (1 << 63)", col("w").eq(lit(1_u64 << 63)))]
    #[case::constant_first("(1 << 63) = w", lit(1_u64 << 63).eq(col("w")))]
    fn exact_shift_plans_on_unsigned_column(#[case] sql: &str, #[case] expected: Expr) {
        let batch = arrow_array::record_batch!(("w", UInt64, [1_u64 << 63, 3])).unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        assert_eq!(planner.parse_filter(sql).unwrap(), expected, "{sql}");
    }

    /// Every integer operator a constant expression may hold keeps its exact
    /// value before the result is narrowed, so `(1 << 63) / 2` compares with
    /// 2^62 on a `UInt64` column rather than with a negative `Int64`.
    #[rstest::rstest]
    #[case::divide("w >= (1 << 63) / 2", [Some(false), Some(false), Some(true), Some(true), None])]
    #[case::divide_reversed("(1 << 63) / 2 <= w", [Some(false), Some(false), Some(true), Some(true), None])]
    #[case::right_shift("w >= (1 << 63) >> 1", [Some(false), Some(false), Some(true), Some(true), None])]
    #[case::masked_right_shift("w >= (1 << 63) >> 64", [Some(false), Some(false), Some(false), Some(true), None])]
    #[case::masked_right_shift_by_65("w >= (1 << 63) >> 65", [Some(false), Some(false), Some(true), Some(true), None])]
    #[case::masked_left_shift("w = 1 << 64", [Some(false), Some(true), Some(false), Some(false), None])]
    #[case::wide_right_shift_count(
        "w >= (1 << 63) >> (1 << 63)",
        [Some(false), Some(false), Some(false), Some(true), None]
    )]
    #[case::wide_left_shift_count(
        "w >= (1 << 63) << (1 << 63)",
        [Some(false), Some(false), Some(false), Some(true), None]
    )]
    #[case::wide_shift_count_plus_one(
        "w >= (1 << 63) >> ((1 << 63) + 1)",
        [Some(false), Some(false), Some(true), Some(true), None]
    )]
    #[case::wide_shift_count_literal(
        "w >= (1 << 63) >> 9223372036854775808",
        [Some(false), Some(false), Some(false), Some(true), None]
    )]
    #[case::remainder(
        "w = (1 << 63) % 9223372036854775807",
        [Some(false), Some(true), Some(false), Some(false), None]
    )]
    #[case::between(
        "w BETWEEN (1 << 63) >> 1 AND (1 << 63) / 1",
        [Some(false), Some(false), Some(true), Some(true), None]
    )]
    fn exact_integer_arithmetic_on_unsigned_column(
        #[case] sql: &str,
        #[case] expected: [Option<bool>; 5],
    ) {
        use arrow_array::{BooleanArray, cast::AsArray};

        let batch = arrow_array::record_batch!((
            "w",
            UInt64,
            [Some(0), Some(1), Some(1_u64 << 62), Some(1_u64 << 63), None]
        ))
        .unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_filter(sql).unwrap())
            .unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_boolean(),
            &BooleanArray::from(expected.to_vec()),
            "{sql}"
        );
    }

    /// Arithmetic with a constant operand is not narrowed to the column type,
    /// so a projection keeps DataFusion's promotion instead of wrapping.
    #[rstest::rstest]
    #[case::sum("(25 * 2) + i", "150")]
    #[case::product("(1 + 1) * u", "510")]
    fn constant_operands_do_not_narrow_arithmetic(#[case] sql: &str, #[case] expected: &str) {
        let batch = arrow_array::record_batch!(("i", Int8, [100]), ("u", UInt8, [255])).unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_expr(sql).unwrap())
            .unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(1)
            .unwrap();
        let value = ScalarValue::try_from_array(result.as_ref(), 0).unwrap();
        assert_eq!(value.to_string(), expected, "{sql}: {value:?}");
    }

    /// `IS [NOT] DISTINCT FROM` a value the column type cannot hold compares
    /// exactly, as `=` does, rather than failing to convert the literal.
    #[rstest::rstest]
    #[case::above_type("i IS DISTINCT FROM 200", [true, true, true, true])]
    #[case::above_type_not("i IS NOT DISTINCT FROM 200", [false, false, false, false])]
    #[case::literal_first("200 IS DISTINCT FROM i", [true, true, true, true])]
    #[case::below_type("i IS NOT DISTINCT FROM -129", [false, false, false, false])]
    #[case::float_zero("i IS NOT DISTINCT FROM 0.0", [false, true, false, false])]
    #[case::float_zero_distinct("i IS DISTINCT FROM 0.0", [true, false, true, true])]
    #[case::fraction("i IS NOT DISTINCT FROM 1.5", [false, false, false, false])]
    #[case::unsigned_negative("u IS NOT DISTINCT FROM -1", [false, false, false, false])]
    #[case::unsigned_negative_distinct("u IS DISTINCT FROM -1", [true, true, true, true])]
    #[case::decimal("d IS NOT DISTINCT FROM 3.5", [true, false, false, false])]
    #[case::decimal_distinct("d IS DISTINCT FROM 3.5", [false, true, true, true])]
    #[case::decimal_finer_scale("d IS DISTINCT FROM 1.255", [true, true, true, true])]
    #[case::decimal_finer_scale_not("d IS NOT DISTINCT FROM 1.255", [false, false, false, false])]
    #[case::in_range("i IS NOT DISTINCT FROM 1", [true, false, false, false])]
    #[case::null("i IS DISTINCT FROM NULL", [true, true, true, false])]
    #[case::null_cast("i IS NOT DISTINCT FROM TRY_CAST('bad' AS DOUBLE)", [false, false, false, true])]
    #[case::null_sum("i IS DISTINCT FROM 1 + NULL", [true, true, true, false])]
    fn test_distinct_from_value_outside_column_type(
        #[case] sql: &str,
        #[case] expected: [bool; 4],
    ) {
        let batch = RecordBatch::try_from_iter(vec![
            (
                "i",
                Arc::new(arrow_array::Int8Array::from(vec![
                    Some(1),
                    Some(0),
                    Some(-128),
                    None,
                ])) as arrow_array::ArrayRef,
            ),
            (
                "u",
                Arc::new(arrow_array::UInt8Array::from(vec![
                    Some(0),
                    Some(255),
                    Some(7),
                    None,
                ])),
            ),
            (
                "d",
                Arc::new(
                    arrow_array::Decimal128Array::from(vec![Some(350), Some(125), Some(0), None])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ),
        ])
        .unwrap();
        let planner = crate::planner::Planner::new(batch.schema());
        let expr = planner.parse_filter(sql).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        let result = result.as_boolean();
        assert_eq!(result.null_count(), 0, "{sql}");
        assert_eq!(
            result.values().iter().collect::<Vec<_>>(),
            expected,
            "{sql}"
        );
    }
}
