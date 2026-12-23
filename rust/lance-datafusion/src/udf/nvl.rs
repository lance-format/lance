// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `nvl(value, default)`, also called `ifnull`, with exact argument types.

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef};
use datafusion::error::Result as DFResult;
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::type_coercion::binary::type_union_resolution;
use datafusion::logical_expr::type_coercion::functions::fields_with_udf;
use datafusion::logical_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion::prelude::Expr;
use datafusion_common::plan_err;
use datafusion_functions::core::nvl::NVLFunc;

/// DataFusion's `nvl` with the argument types of `coalesce`.
///
/// DataFusion casts both arguments of `nvl` to one type of a fixed list, which has no
/// decimal, temporal or binary types. It reads `nvl(uint64_column, 0)` as `Float32` and
/// `nvl(decimal_column, 0)` as `Float64`, which changes the values that are not NULL.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Nvl {
    inner: NVLFunc,
    signature: Signature,
}

pub(super) fn nvl_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(Nvl {
        inner: NVLFunc::new(),
        signature: Signature::user_defined(Volatility::Immutable),
    })
}

/// The type of the values, looking through a dictionary.
fn value_type(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, values) => values,
        _ => data_type,
    }
}

fn holds_strings(data_type: &DataType) -> bool {
    value_type(data_type).is_string()
}

/// `coalesce` reads a float and a decimal as a decimal, which rounds small floats to
/// the decimal's scale (apache/datafusion#14272). DataFusion's `nvl` returns a float.
fn mixes_float_and_decimal(arg_types: &[DataType]) -> bool {
    arg_types.iter().any(|t| value_type(t).is_floating())
        && arg_types.iter().any(|t| {
            matches!(
                value_type(t),
                DataType::Decimal32(_, _)
                    | DataType::Decimal64(_, _)
                    | DataType::Decimal128(_, _)
                    | DataType::Decimal256(_, _)
            )
        })
}

impl ScalarUDFImpl for Nvl {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn aliases(&self) -> &[String] {
        self.inner.aliases()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> DFResult<Vec<DataType>> {
        if arg_types.len() != 2 {
            return plan_err!("nvl takes 2 arguments, got {}", arg_types.len());
        }
        // With a string argument, DataFusion returns the other argument as text, which
        // is exact. `coalesce` would parse the string instead, and fail if it cannot.
        // With a float and a decimal, DataFusion's float keeps the float values.
        if !arg_types.iter().any(holds_strings)
            && !mixes_float_and_decimal(arg_types)
            && let Some(common_type) = type_union_resolution(arg_types)
        {
            return Ok(vec![common_type; 2]);
        }
        let fields = arg_types
            .iter()
            .map(|data_type| Arc::new(Field::new("", data_type.clone(), true)))
            .collect::<Vec<_>>();
        Ok(
            fields_with_udf(&fields, datafusion_functions::core::nvl().as_ref())?
                .iter()
                .map(|field| field.data_type().clone())
                .collect(),
        )
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        self.inner.return_type(arg_types)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        self.inner.return_field_from_args(args)
    }

    fn simplify(&self, args: Vec<Expr>, info: &SimplifyContext) -> DFResult<ExprSimplifyResult> {
        self.inner.simplify(args, info)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        self.inner.invoke_with_args(args)
    }

    fn conditional_arguments<'a>(
        &self,
        args: &'a [Expr],
    ) -> Option<(Vec<&'a Expr>, Vec<&'a Expr>)> {
        self.inner.conditional_arguments(args)
    }

    fn short_circuits(&self) -> bool {
        self.inner.short_circuits()
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }
}
