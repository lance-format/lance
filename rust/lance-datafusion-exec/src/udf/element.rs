// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The type of the `any_element(list, predicate)` function, which lets an index
//! plan a call's predicate without depending on the SQL planner.
//!
//! Evaluating the function and planning its predicate string both need
//! `lance-datafusion`'s `Planner`, and so the `datafusion` umbrella crate. An
//! index that answers `any_element` must plan the predicate exactly as the
//! function does, but `lance-index` must not wait for `datafusion` to compile.
//! So [`AnyElementUdf`] is declared here around an [`AnyElementImpl`] that
//! `lance-datafusion` provides, and an index calls
//! [`AnyElementUdf::plan_predicate`] on the function it finds in the query.

use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow_schema::{DataType, FieldRef};
use datafusion_common::{Result as DFResult, ScalarValue};
use datafusion_expr::{
    ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use lance_core::Result;

/// The name `any_element` is registered under.
pub const ANY_ELEMENT: &str = "any_element";

/// The string held by a predicate argument, or `None` when `value` is NULL or
/// not a string.
pub fn predicate_str(value: &ScalarValue) -> Option<&str> {
    match value {
        ScalarValue::Utf8(Some(predicate))
        | ScalarValue::LargeUtf8(Some(predicate))
        | ScalarValue::Utf8View(Some(predicate)) => Some(predicate),
        _ => None,
    }
}

/// The predicate of an `any_element` call, given its second argument: the
/// string literal, or `None` when the argument is anything else.
pub fn any_element_predicate(arg: &Expr) -> Option<&str> {
    match arg {
        Expr::Literal(value, _) => predicate_str(value),
        _ => None,
    }
}

/// What `any_element` needs the SQL planner for.
///
/// Implementations hold no state: two [`AnyElementUdf`]s are equal when their
/// implementations have the same type.
pub trait AnyElementImpl: std::fmt::Debug + Any + Send + Sync {
    /// See [`AnyElementUdf::plan_predicate`].
    fn plan_predicate(&self, list_type: &DataType, predicate: &str) -> Result<Expr>;

    /// See [`ScalarUDFImpl::return_type`].
    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType>;

    /// See [`ScalarUDFImpl::return_field_from_args`].
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef>;

    /// See [`ScalarUDFImpl::invoke_with_args`].
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue>;
}

/// The `any_element(list, predicate)` function.
///
/// Every `any_element` a query can name has this type, so it can be recovered
/// from a [`ScalarUDF`](datafusion_expr::ScalarUDF) with
/// `func.inner().downcast_ref::<AnyElementUdf>()`.
#[derive(Debug)]
pub struct AnyElementUdf {
    signature: Signature,
    implementation: Arc<dyn AnyElementImpl>,
}

impl AnyElementUdf {
    pub fn new(implementation: Arc<dyn AnyElementImpl>) -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
            implementation,
        }
    }

    /// Parse and optimize `predicate` over the elements of `list_type` exactly as
    /// `any_element` does before evaluating it, so an index can plan the same
    /// expression the scan evaluates.
    ///
    /// Fails, with the error `any_element` reports, when `list_type` is not a list
    /// of structs or the predicate does not plan over the element fields.
    pub fn plan_predicate(&self, list_type: &DataType, predicate: &str) -> Result<Expr> {
        self.implementation.plan_predicate(list_type, predicate)
    }

    fn implementation_type(&self) -> std::any::TypeId {
        let implementation: &dyn Any = self.implementation.as_ref();
        implementation.type_id()
    }
}

impl PartialEq for AnyElementUdf {
    fn eq(&self, other: &Self) -> bool {
        self.implementation_type() == other.implementation_type()
    }
}

impl Eq for AnyElementUdf {}

impl Hash for AnyElementUdf {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.implementation_type().hash(state);
    }
}

impl ScalarUDFImpl for AnyElementUdf {
    fn name(&self) -> &str {
        ANY_ELEMENT
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        self.implementation.return_type(arg_types)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        self.implementation.return_field_from_args(args)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        self.implementation.invoke_with_args(args)
    }
}
