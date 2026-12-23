// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Simplification that keeps the result of casts that change values.
//!
//! DataFusion's simplifier moves a cast from a column onto the literal the
//! column is compared with. That is exact when the cast keeps every value, but
//! `CAST(price AS INT) = 5` became `price = 5.00`, which misses a price of 5.30,
//! and `TRY_CAST(big AS INT) != 5` became `big != 5`, which matches a value that
//! does not fit and should be NULL (or, for `CAST`, an overflow error).
//! [`CastPreservingSimplifier`] shows such a cast to the simplifier as an
//! opaque function, volatile when the cast is volatile, and puts it back
//! afterwards.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields};
use datafusion::common::internal_err;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, DFSchema};
use datafusion::error::Result;
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::interval_arithmetic::NullableInterval;
use datafusion::logical_expr::{
    Cast, ColumnarValue, ExprSchemable, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, TryCast, Volatility,
};
use datafusion::optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext};
use datafusion::prelude::Expr;
use datafusion::scalar::ScalarValue;

/// An [`ExprSimplifier`] that does not unwrap casts that change values.
pub struct CastPreservingSimplifier {
    context: SimplifyContext,
    guarantees: Vec<(Expr, NullableInterval)>,
}

impl CastPreservingSimplifier {
    pub fn new(context: SimplifyContext) -> Self {
        Self {
            context,
            guarantees: Vec::new(),
        }
    }

    /// See [`ExprSimplifier::with_guarantees`].
    pub fn with_guarantees(mut self, guarantees: Vec<(Expr, NullableInterval)>) -> Self {
        self.guarantees = guarantees;
        self
    }

    /// See [`ExprSimplifier::coerce`].
    pub fn coerce(&self, expr: Expr, schema: &DFSchema) -> Result<Expr> {
        ExprSimplifier::new(self.context.clone()).coerce(expr, schema)
    }

    /// See [`ExprSimplifier::simplify`].
    pub fn simplify(&self, expr: Expr) -> Result<Expr> {
        let schema = self.context.schema();
        if !expr.exists(|node| Ok(value_changing_cast(node, schema).is_some()))? {
            return self.simplify_in(self.context.clone(), expr);
        }

        let mut prefix = "__cast_".to_string();
        while schema
            .fields()
            .iter()
            .any(|f| f.name().starts_with(&prefix))
        {
            prefix.push('_');
        }
        // The column that stands for `casts[i]` is named `{prefix}{i}`.
        let mut casts: Vec<Expr> = Vec::new();
        let mut fields = Vec::new();
        let expr = expr
            .transform_down(|node| {
                let Some(cast) = value_changing_cast(&node, schema) else {
                    return Ok(Transformed::no(node));
                };
                // The simplifier will not see the input of the cast.
                let cast = match cast {
                    Expr::Cast(Cast { expr, field }) => {
                        Expr::Cast(Cast::new_from_field(Box::new(self.simplify(*expr)?), field))
                    }
                    Expr::TryCast(TryCast { expr, field }) => Expr::TryCast(
                        TryCast::new_from_field(Box::new(self.simplify(*expr)?), field),
                    ),
                    other => other,
                };
                let field = Field::new(
                    format!("{prefix}{}", casts.len()),
                    cast.get_type(schema.as_ref())?,
                    cast.nullable(schema.as_ref())?,
                );
                // Each evaluation of a volatile cast can differ, so every one
                // gets its own placeholder, which is volatile too.
                if cast.is_volatile() {
                    casts.push(cast);
                    let placeholder = CastPlaceholder::volatile(field);
                    return Ok(Transformed::yes(Expr::ScalarFunction(
                        ScalarFunction::new_udf(
                            Arc::new(ScalarUDF::new_from_impl(placeholder)),
                            vec![],
                        ),
                    )));
                }
                // Equal casts share a placeholder: a function of a hidden column.
                // A bare column would let the simplifier turn `c = 1 OR c = 2`
                // into `c IN (1, 2)` and intersect it with another list on `c`
                // by comparing items as expressions, which drops matches when an
                // item is not a literal. Those rules leave functions alone, and
                // the column keeps the function from being evaluated as a
                // constant.
                let known = casts.iter().position(|other| *other == cast);
                let index = known.unwrap_or(casts.len());
                let placeholder = CastPlaceholder::opaque(Field::new(
                    format!("{prefix}{index}"),
                    field.data_type().clone(),
                    field.is_nullable(),
                ));
                if known.is_none() {
                    fields.push(field);
                    casts.push(cast);
                }
                Ok(Transformed::yes(Expr::ScalarFunction(
                    ScalarFunction::new_udf(
                        Arc::new(ScalarUDF::new_from_impl(placeholder)),
                        vec![Expr::Column(Column::from_name(format!("{prefix}{index}")))],
                    ),
                )))
            })?
            .data;

        let hidden = DFSchema::from_unqualified_fields(Fields::from(fields), HashMap::new())?;
        let context = SimplifyContext::builder()
            .with_schema(Arc::new(schema.join(&hidden)?))
            .with_config_options(self.context.config_options().clone())
            .with_query_execution_start_time(self.context.query_execution_start_time())
            .build();
        let expr = self.simplify_in(context, expr)?;

        let hidden_cast = |name: &str| {
            let index = name.strip_prefix(&prefix)?;
            casts.get(index.parse::<usize>().ok()?).cloned()
        };
        Ok(expr
            .transform_up(|node| {
                let cast = match &node {
                    Expr::ScalarFunction(ScalarFunction { func, .. })
                        if func.inner().is::<CastPlaceholder>() =>
                    {
                        hidden_cast(func.name())
                    }
                    _ => None,
                };
                Ok(match cast {
                    Some(cast) => Transformed::yes(cast),
                    None => Transformed::no(node),
                })
            })?
            .data)
    }

    fn simplify_in(&self, context: SimplifyContext, expr: Expr) -> Result<Expr> {
        ExprSimplifier::new(context)
            .with_guarantees(self.guarantees.clone())
            .simplify(expr)
    }
}

/// `expr` as a cast, if it is a cast of a column expression that DataFusion
/// would unwrap although the cast can change the value.
fn value_changing_cast(expr: &Expr, schema: &DFSchema) -> Option<Expr> {
    let (input, target, is_try) = match expr {
        Expr::Cast(cast) => (cast.expr.as_ref(), cast.field.data_type().clone(), false),
        Expr::TryCast(cast) => (cast.expr.as_ref(), cast.field.data_type().clone(), true),
        // The simplifier turns these into casts before it unwraps them.
        Expr::ScalarFunction(ScalarFunction { func, args })
            if matches!(func.name(), "arrow_cast" | "arrow_try_cast") =>
        {
            let [input, Expr::Literal(ScalarValue::Utf8(Some(target)), _)] = args.as_slice() else {
                return None;
            };
            (input, target.parse().ok()?, func.name() == "arrow_try_cast")
        }
        _ => return None,
    };
    let source = input.get_type(schema).ok()?;
    if !input.any_column_refs() || !changes_values(&source, &target) {
        return None;
    }
    Some(match expr {
        Expr::ScalarFunction(_) if is_try => {
            Expr::TryCast(TryCast::new(Box::new(input.clone()), target))
        }
        Expr::ScalarFunction(_) => Expr::Cast(Cast::new(Box::new(input.clone()), target)),
        cast => cast.clone(),
    })
}

/// Whether a cast between two of the exact numeric types whose casts DataFusion
/// unwraps can drop fractional digits or meet a value that does not fit, which
/// `TRY_CAST` turns into NULL and `CAST` reports as an error.
fn changes_values(source: &DataType, target: &DataType) -> bool {
    let (Some(source_scale), Some(target_scale)) = (scale(source), scale(target)) else {
        return false;
    };
    source_scale > target_scale || !holds_every_value(source, target)
}

/// Stands for a cast while the simplifier runs.
#[derive(Debug, PartialEq, Eq, Hash)]
struct CastPlaceholder {
    field: FieldRef,
    signature: Signature,
}

impl CastPlaceholder {
    /// For a volatile cast: takes no input and is volatile itself, so the
    /// simplifier neither merges nor reorders evaluations of it.
    fn volatile(field: Field) -> Self {
        Self {
            field: Arc::new(field),
            signature: Signature::nullary(Volatility::Volatile),
        }
    }

    /// For any other cast: takes the hidden column that stands for the cast.
    fn opaque(field: Field) -> Self {
        Self {
            field: Arc::new(field),
            signature: Signature::any(1, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for CastPlaceholder {
    fn name(&self) -> &str {
        self.field.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.field.data_type().clone())
    }

    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(self.field.clone())
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!("{} stands for a cast and is never evaluated", self.name())
    }
}

fn scale(data_type: &DataType) -> Option<i8> {
    match data_type {
        DataType::Decimal32(_, scale)
        | DataType::Decimal64(_, scale)
        | DataType::Decimal128(_, scale) => Some(*scale),
        integer if integer.is_integer() => Some(0),
        _ => None,
    }
}

/// Whether `target`, whose scale is not smaller, holds every value of `source`.
fn holds_every_value(source: &DataType, target: &DataType) -> bool {
    use DataType::{Decimal32, Decimal64, Decimal128};
    match (source, target) {
        (
            Decimal32(source, source_scale)
            | Decimal64(source, source_scale)
            | Decimal128(source, source_scale),
            Decimal32(target, target_scale)
            | Decimal64(target, target_scale)
            | Decimal128(target, target_scale),
        ) => {
            i16::from(*source) - i16::from(*source_scale)
                <= i16::from(*target) - i16::from(*target_scale)
        }
        (source, target) if source.is_integer() && target.is_integer() => {
            // Bits left for the magnitude, without the sign.
            let bits = |data_type: &DataType| {
                data_type
                    .primitive_width()
                    .map(|bytes| bytes * 8 - usize::from(data_type.is_signed_integer()))
            };
            (target.is_signed_integer() || source.is_unsigned_integer())
                && bits(source) <= bits(target)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::fraction_to_integer(DataType::Decimal128(10, 2), DataType::Int32, true)]
    #[case::smaller_scale(DataType::Decimal128(10, 2), DataType::Decimal128(10, 1), true)]
    #[case::larger_scale(DataType::Decimal128(10, 2), DataType::Decimal128(12, 4), false)]
    #[case::fewer_digits(DataType::Decimal128(10, 2), DataType::Decimal128(5, 2), true)]
    #[case::narrower_integer(DataType::Int64, DataType::Int32, true)]
    #[case::wider_integer(DataType::Int32, DataType::Int64, false)]
    #[case::unsigned_to_signed(DataType::UInt32, DataType::Int32, true)]
    #[case::unsigned_to_wider_signed(DataType::UInt32, DataType::Int64, false)]
    #[case::signed_to_unsigned(DataType::Int32, DataType::UInt64, true)]
    #[case::integer_to_string(DataType::Int32, DataType::Utf8, false)]
    fn test_changes_values(
        #[case] source: DataType,
        #[case] target: DataType,
        #[case] expected: bool,
    ) {
        assert_eq!(changes_values(&source, &target), expected);
    }
}
