// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exec plan planner

use std::borrow::Cow;
use std::collections::{BTreeSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use crate::cast_preservation::CastPreservingSimplifier;
use crate::exec::{LanceExecutionOptions, get_session_context};
use crate::expr::safe_coerce_scalar;
use crate::logical_expr::{
    ColumnTypes, coerce_filter_type_to_boolean, get_as_string_scalar_opt, resolve_expr,
};
use crate::membership::protect_memberships;
use crate::numeric_coercion::{fold_decimal_casts, unwrap_widening_casts};
use crate::signed_zero::{normalize_float_comparisons, rewrite_float_comparisons};
use crate::sql::{parse_sql_expr, parse_sql_filter};
use crate::timestamp_coercion::unwrap_timestamp_widening_casts;
use crate::udf::json::json_extract_udf;
use arrow::compute::CastOptions;
use arrow_array::ListArray;
use arrow_buffer::{OffsetBuffer, i256};
use arrow_cast::cast_with_options;
use arrow_cast::parse::string_to_datetime;
use arrow_schema::{
    DECIMAL128_MAX_PRECISION, DECIMAL256_MAX_PRECISION, DataType as ArrowDataType, Field, Fields,
    SchemaRef, TimeUnit,
};
use arrow_select::concat::concat;
use datafusion::catalog::Session;
use datafusion::common::DFSchema;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::error::Result as DFResult;
use datafusion::execution::context::{SessionContext, SessionState};
use datafusion::logical_expr::expr::{Case, ScalarFunction};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::planner::{ExprPlanner, PlannerResult, RawFieldAccessExpr};
use datafusion::logical_expr::type_coercion::binary::comparison_coercion;
use datafusion::logical_expr::{
    AggregateUDF, ColumnarValue, ExprSchemable, GetFieldAccess, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility, WindowUDF,
};
use datafusion::optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext};
use datafusion::sql::planner::{
    ContextProvider, NullOrdering, ParserOptions, PlannerContext, SqlToRel,
};
use datafusion::sql::sqlparser::ast::{
    AccessExpr, Array as SQLArray, BinaryOperator, CaseWhen, CeilFloorKind,
    DataType as SQLDataType, DateTimeField, ExactNumberInfo, Expr as SQLExpr, Function,
    FunctionArg, FunctionArgExpr, FunctionArguments, Ident, ObjectNamePart, Subscript,
    TimezoneInfo, TypedString, UnaryOperator, Value, ValueWithSpan, visit_expressions,
    visit_expressions_mut,
};
use datafusion::{
    common::{Column, TableReference},
    logical_expr::{Between, BinaryExpr, Like, Operator, UNNAMED_TABLE},
    physical_plan::PhysicalExpr,
    prelude::{Expr, lit},
    scalar::ScalarValue,
};
use datafusion_functions::core::getfield::GetFieldFunc;
use lance_arrow::json::is_json_field;
use lance_core::datatypes::{Schema, parse_field_path};
use lance_core::error::LanceOptionExt;

use chrono::{FixedOffset, Utc};
use lance_core::{Error, Result};

pub(crate) const IS_VALID_FUNCTION: &str = "is_valid";
pub(crate) const CAST_LIST_F16_FUNCTION: &str = "_cast_list_f16";

/// Encode a JSON string into a JSONB `LargeBinary` literal expression.
fn encode_jsonb(json_str: &str) -> Result<Expr> {
    let bytes = lance_arrow::json::encode_json(json_str)
        .map_err(|e| Error::invalid_input(format!("Failed to encode JSONB: {e}")))?;
    Ok(Expr::Literal(ScalarValue::LargeBinary(Some(bytes)), None))
}

/// Parses the text of a SQL number, such as `0.05`, `.5` or `1.5e-3`, as a
/// decimal holding exactly its digits. `None` when its digits, counting the
/// zeros after the decimal point, are more than a 256-bit decimal holds, or
/// its exponent puts the scale outside `i8`; such a number stays a float.
pub(crate) fn parse_decimal(number: &str, negative: bool) -> Option<ScalarValue> {
    let (mantissa, exponent) = match number.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().ok()?),
        None => (number, 0),
    };
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{integer}{fraction}");
    if digits.is_empty() || !digits.bytes().all(|digit| digit.is_ascii_digit()) {
        return None;
    }
    let digits = digits.trim_start_matches('0');
    let scale = i32::try_from(fraction.len()).ok()?.checked_sub(exponent)?;
    let scale = i8::try_from(scale).ok()?;
    // Arrow requires the scale to fit the precision.
    let precision = u8::try_from(
        digits
            .len()
            .max(1)
            .max(usize::from(scale.max(0).unsigned_abs())),
    )
    .ok()?;
    if precision > DECIMAL256_MAX_PRECISION {
        return None;
    }
    let value = i256::from_string(if digits.is_empty() { "0" } else { digits })?;
    let value = if negative {
        value.checked_neg()?
    } else {
        value
    };
    if precision <= DECIMAL128_MAX_PRECISION {
        Some(ScalarValue::Decimal128(
            Some(value.to_i128()?),
            precision,
            scale,
        ))
    } else {
        Some(ScalarValue::Decimal256(Some(value), precision, scale))
    }
}

/// The error for a simple CASE whose operand is volatile: lowering it to
/// `operand = value` per WHEN would evaluate it once per WHEN.
fn volatile_case_operand(operand: impl std::fmt::Display) -> Error {
    Error::invalid_input(format!(
        "CASE operand '{operand}' is volatile and would be evaluated once per WHEN; use the searched form CASE WHEN ... THEN ... END instead"
    ))
}

// The escape in `LIKE/ILIKE ... ESCAPE '<char>'` must be exactly one character.
// Reject empty or multi-character escape strings rather than silently treating
// them as "no escape" or truncating to the first character.
fn parse_like_escape_char(escape_char: &Option<ValueWithSpan>) -> Result<Option<char>> {
    let Some(value) = escape_char else {
        return Ok(None);
    };
    let ValueWithSpan {
        value: Value::SingleQuotedString(escape),
        ..
    } = value
    else {
        return Err(Error::invalid_input(format!(
            "Invalid escape character in LIKE expression. Expected a single character wrapped with single quotes, got {value}"
        )));
    };
    let mut chars = escape.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(Some(c)),
        _ => Err(Error::invalid_input(format!(
            "Invalid escape character in LIKE expression. Expected a single character, got '{escape}'"
        ))),
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub(crate) struct CastListF16Udf {
    signature: Signature,
}

impl CastListF16Udf {
    pub fn new() -> Self {
        Self {
            signature: Signature::any(1, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for CastListF16Udf {
    fn name(&self) -> &str {
        CAST_LIST_F16_FUNCTION
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[ArrowDataType]) -> DFResult<ArrowDataType> {
        let input = &arg_types[0];
        match input {
            ArrowDataType::FixedSizeList(field, size) => {
                if field.data_type() != &ArrowDataType::Float32
                    && field.data_type() != &ArrowDataType::Float16
                {
                    return Err(datafusion::error::DataFusionError::Execution(
                        "cast_list_f16 only supports list of float32 or float16".to_string(),
                    ));
                }
                Ok(ArrowDataType::FixedSizeList(
                    Arc::new(Field::new(
                        field.name(),
                        ArrowDataType::Float16,
                        field.is_nullable(),
                    )),
                    *size,
                ))
            }
            ArrowDataType::List(field) => {
                if field.data_type() != &ArrowDataType::Float32
                    && field.data_type() != &ArrowDataType::Float16
                {
                    return Err(datafusion::error::DataFusionError::Execution(
                        "cast_list_f16 only supports list of float32 or float16".to_string(),
                    ));
                }
                Ok(ArrowDataType::List(Arc::new(Field::new(
                    field.name(),
                    ArrowDataType::Float16,
                    field.is_nullable(),
                ))))
            }
            _ => Err(datafusion::error::DataFusionError::Execution(
                "cast_list_f16 only supports FixedSizeList/List arguments".to_string(),
            )),
        }
    }

    fn invoke_with_args(&self, func_args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let ColumnarValue::Array(arr) = &func_args.args[0] else {
            return Err(datafusion::error::DataFusionError::Execution(
                "cast_list_f16 only supports array arguments".to_string(),
            ));
        };

        let to_type = match arr.data_type() {
            ArrowDataType::FixedSizeList(field, size) => ArrowDataType::FixedSizeList(
                Arc::new(Field::new(
                    field.name(),
                    ArrowDataType::Float16,
                    field.is_nullable(),
                )),
                *size,
            ),
            ArrowDataType::List(field) => ArrowDataType::List(Arc::new(Field::new(
                field.name(),
                ArrowDataType::Float16,
                field.is_nullable(),
            ))),
            _ => {
                return Err(datafusion::error::DataFusionError::Execution(
                    "cast_list_f16 only supports array arguments".to_string(),
                ));
            }
        };

        let res = cast_with_options(arr.as_ref(), &to_type, &CastOptions::default())?;
        Ok(ColumnarValue::Array(res))
    }
}

// Adapter that instructs datafusion how lance expects expressions to be interpreted
struct LanceContextProvider {
    options: datafusion::config::ConfigOptions,
    // Functions are looked up in the session's shared state rather than in a
    // clone of it: planners are created several times per query, and cloning
    // every function map and rule list for each one is a measurable share of
    // CPU for short queries.
    session: SessionContext,
    expr_planners: Vec<Arc<dyn ExprPlanner>>,
}

impl LanceContextProvider {
    fn new(session: SessionContext) -> Self {
        let expr_planners = session.state_ref().read().expr_planners().to_vec();
        Self {
            options: ConfigOptions::default(),
            session,
            expr_planners,
        }
    }

    fn with_state<T>(&self, read: impl FnOnce(&SessionState) -> T) -> T {
        read(&self.session.state_ref().read())
    }
}

impl Default for LanceContextProvider {
    fn default() -> Self {
        Self::new(get_session_context(&LanceExecutionOptions::default()))
    }
}

impl ContextProvider for LanceContextProvider {
    fn get_table_source(
        &self,
        name: datafusion::common::TableReference,
    ) -> DFResult<Arc<dyn datafusion::logical_expr::TableSource>> {
        Err(datafusion::error::DataFusionError::NotImplemented(format!(
            "Attempt to reference inner table {} not supported",
            name
        )))
    }

    fn get_aggregate_meta(&self, name: &str) -> Option<Arc<AggregateUDF>> {
        self.with_state(|state| state.aggregate_functions().get(name).cloned())
    }

    fn get_window_meta(&self, name: &str) -> Option<Arc<WindowUDF>> {
        self.with_state(|state| state.window_functions().get(name).cloned())
    }

    fn get_higher_order_meta(
        &self,
        name: &str,
    ) -> Option<Arc<datafusion::logical_expr::HigherOrderUDF>> {
        self.with_state(|state| state.higher_order_functions().get(name).cloned())
    }

    fn get_function_meta(&self, f: &str) -> Option<Arc<ScalarUDF>> {
        match f {
            // TODO: cast should go thru CAST syntax instead of UDF
            // Going thru UDF makes it hard for the optimizer to find no-ops
            CAST_LIST_F16_FUNCTION => {
                Some(Arc::new(ScalarUDF::new_from_impl(CastListF16Udf::new())))
            }
            _ => self.with_state(|state| state.scalar_functions().get(f).cloned()),
        }
    }

    fn get_variable_type(&self, _: &[String]) -> Option<ArrowDataType> {
        // Variables (things like @@LANGUAGE) not supported
        None
    }

    fn options(&self) -> &datafusion::config::ConfigOptions {
        &self.options
    }

    fn udf_names(&self) -> Vec<String> {
        self.with_state(|state| state.scalar_functions().keys().cloned().collect())
    }

    fn udaf_names(&self) -> Vec<String> {
        self.with_state(|state| state.aggregate_functions().keys().cloned().collect())
    }

    fn udwf_names(&self) -> Vec<String> {
        self.with_state(|state| state.window_functions().keys().cloned().collect())
    }

    fn higher_order_function_names(&self) -> Vec<String> {
        self.with_state(|state| state.higher_order_functions().keys().cloned().collect())
    }

    fn get_expr_planners(&self) -> &[Arc<dyn ExprPlanner>] {
        &self.expr_planners
    }
}

/// Element type of a SQL array literal such as `[0, 0.5, NULL]`.
///
/// Untyped `NULL` elements do not take part in the choice, and integer
/// elements mixed with floating point elements widen to `Float64`, so the
/// order of the elements does not change the result. Otherwise the first
/// non-null element decides and the others are coerced to it.
fn array_literal_element_type(values: &[ScalarValue]) -> ArrowDataType {
    let mut types = values
        .iter()
        .map(ScalarValue::data_type)
        .filter(|data_type| !data_type.is_null());
    let Some(first) = types.next() else {
        return ArrowDataType::Null;
    };
    let mut has_float = first.is_floating();
    let mut all_numeric = first.is_numeric();
    for data_type in types {
        has_float |= data_type.is_floating();
        all_numeric &= data_type.is_numeric();
    }
    if has_float && all_numeric && !first.is_floating() {
        ArrowDataType::Float64
    } else {
        first
    }
}

/// Quote a JSONPath key unless it is a plain name, so `a.b` stays one key.
/// JSON indices match paths as text, so plain names keep the usual spelling.
fn json_path_key(key: &str) -> Cow<'_, str> {
    if !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Cow::Borrowed(key)
    } else {
        let escaped = key.replace('\\', r"\\").replace('"', r#"\""#);
        Cow::Owned(format!("\"{escaped}\""))
    }
}

/// Find a top-level column by name: the exact match, or else the first one that
/// matches ignoring ASCII case.
///
/// ```
/// use arrow_schema::{DataType, Field, Fields};
/// use lance_datafusion::planner::resolve_column;
///
/// let columns = Fields::from(vec![
///     Field::new("userid", DataType::Int64, true),
///     Field::new("UserId", DataType::Int64, true),
/// ]);
/// assert_eq!(resolve_column(&columns, "UserId").unwrap().name(), "UserId");
/// assert_eq!(resolve_column(&columns, "USERID").unwrap().name(), "userid");
/// assert!(resolve_column(&columns, "user_id").is_none());
/// ```
pub fn resolve_column<'a>(columns: &'a Fields, name: &str) -> Option<&'a Field> {
    // Try exact match first. Avoid listing every field on a miss.
    if let Some((_, field)) = columns.find(name) {
        return Some(field);
    }
    columns
        .iter()
        .find(|field| field.name().eq_ignore_ascii_case(name))
        .map(|field| field.as_ref())
}

pub struct Planner {
    schema: SchemaRef,
    context_provider: LanceContextProvider,
    has_backtick_prefix: OnceLock<bool>,
    enable_relations: bool,
}

impl Planner {
    pub fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            context_provider: LanceContextProvider::default(),
            has_backtick_prefix: OnceLock::new(),
            enable_relations: false,
        }
    }

    /// Like [`Self::new`], but resolves functions against `session` instead of
    /// Lance's default session, so functions registered on it can be planned.
    pub fn new_with_session(schema: SchemaRef, session: SessionContext) -> Self {
        Self {
            schema,
            context_provider: LanceContextProvider::new(session),
            has_backtick_prefix: OnceLock::new(),
            enable_relations: false,
        }
    }

    /// If passed with `true`, then the first identifier in column reference
    /// is parsed as the relation. For example, `table.field.inner` will be
    /// read as the nested field `field.inner` (`inner` on struct field `field`)
    /// on the `table` relation. If `false` (the default), then no relations
    /// are used and all identifiers are assumed to be a nested column path.
    pub fn with_enable_relations(mut self, enable_relations: bool) -> Self {
        self.enable_relations = enable_relations;
        self
    }

    /// Resolve a column name using case-insensitive matching against the schema.
    /// Returns the actual field name if found, otherwise returns the original name.
    fn resolve_column_name(&self, name: &str) -> String {
        match resolve_column(self.schema.fields(), name) {
            Some(field) => field.name().clone(),
            // Not found in schema - return original (might be computed column, system column, etc.)
            None => name.to_string(),
        }
    }

    fn column(&self, idents: &[Ident]) -> Expr {
        fn handle_remaining_idents(expr: &mut Expr, idents: &[Ident]) {
            for ident in idents {
                *expr = Expr::ScalarFunction(ScalarFunction {
                    args: vec![
                        std::mem::take(expr),
                        Expr::Literal(ScalarValue::Utf8(Some(ident.value.clone())), None),
                    ],
                    func: Arc::new(ScalarUDF::new_from_impl(GetFieldFunc::default())),
                });
            }
        }

        if self.enable_relations && idents.len() > 1 {
            // Create qualified column reference (relation.column)
            let relation = &idents[0].value;
            let column_name = self.resolve_column_name(&idents[1].value);
            let column = Expr::Column(Column::new(Some(relation.clone()), column_name));
            let mut result = column;
            handle_remaining_idents(&mut result, &idents[2..]);
            result
        } else {
            // Default behavior - treat as struct field access
            // Use resolved column name to handle case-insensitive matching
            let resolved_name = self.resolve_column_name(&idents[0].value);
            let mut column = Expr::Column(Column::from_name(resolved_name));
            handle_remaining_idents(&mut column, &idents[1..]);
            column
        }
    }

    fn binary_op(&self, op: &BinaryOperator) -> Result<Operator> {
        Ok(match op {
            BinaryOperator::Plus => Operator::Plus,
            BinaryOperator::Minus => Operator::Minus,
            BinaryOperator::Multiply => Operator::Multiply,
            BinaryOperator::Divide => Operator::Divide,
            BinaryOperator::Modulo => Operator::Modulo,
            BinaryOperator::StringConcat => Operator::StringConcat,
            BinaryOperator::Gt => Operator::Gt,
            BinaryOperator::Lt => Operator::Lt,
            BinaryOperator::GtEq => Operator::GtEq,
            BinaryOperator::LtEq => Operator::LtEq,
            BinaryOperator::Eq => Operator::Eq,
            BinaryOperator::NotEq => Operator::NotEq,
            BinaryOperator::And => Operator::And,
            BinaryOperator::Or => Operator::Or,
            BinaryOperator::PGBitwiseShiftLeft => Operator::BitwiseShiftLeft,
            BinaryOperator::PGBitwiseShiftRight => Operator::BitwiseShiftRight,
            BinaryOperator::PGRegexMatch => Operator::RegexMatch,
            BinaryOperator::PGRegexIMatch => Operator::RegexIMatch,
            BinaryOperator::PGRegexNotMatch => Operator::RegexNotMatch,
            BinaryOperator::PGRegexNotIMatch => Operator::RegexNotIMatch,
            _ => {
                return Err(Error::invalid_input(format!(
                    "Operator {op} is not supported"
                )));
            }
        })
    }

    fn is_logical_binary_op(op: &BinaryOperator) -> bool {
        matches!(op, BinaryOperator::And | BinaryOperator::Or)
    }

    fn is_same_logical_binary_op(left: &BinaryOperator, right: &BinaryOperator) -> bool {
        matches!(
            (left, right),
            (BinaryOperator::And, BinaryOperator::And) | (BinaryOperator::Or, BinaryOperator::Or)
        )
    }

    fn flatten_logical_binary_exprs<'a>(
        left: &'a SQLExpr,
        op: &BinaryOperator,
        right: &'a SQLExpr,
    ) -> Vec<&'a SQLExpr> {
        let mut leaves = Vec::new();
        let mut stack = vec![right, left];

        while let Some(expr) = stack.pop() {
            match expr {
                SQLExpr::BinaryOp {
                    left,
                    op: child_op,
                    right,
                } if Self::is_same_logical_binary_op(op, child_op) => {
                    stack.push(right.as_ref());
                    stack.push(left.as_ref());
                }
                _ => leaves.push(expr),
            }
        }

        leaves
    }

    pub(crate) fn balanced_binary_expr(mut exprs: VecDeque<Expr>, op: Operator) -> Result<Expr> {
        if exprs.is_empty() {
            return Err(Error::invalid_input("Binary expression has no operands"));
        }

        while exprs.len() > 1 {
            let mut next = VecDeque::with_capacity(exprs.len().div_ceil(2));
            while let Some(left) = exprs.pop_front() {
                if let Some(right) = exprs.pop_front() {
                    next.push_back(Expr::BinaryExpr(BinaryExpr::new(
                        Box::new(left),
                        op,
                        Box::new(right),
                    )));
                } else {
                    next.push_back(left);
                }
            }
            exprs = next;
        }

        exprs
            .pop_front()
            .ok_or_else(|| Error::invalid_input("Binary expression has no operands"))
    }

    fn binary_expr(&self, left: &SQLExpr, op: &BinaryOperator, right: &SQLExpr) -> Result<Expr> {
        let df_op = self.binary_op(op)?;
        if Self::is_logical_binary_op(op) {
            let leaves = Self::flatten_logical_binary_exprs(left, op, right);
            let mut exprs = VecDeque::with_capacity(leaves.len());
            for leaf in leaves {
                exprs.push_back(self.parse_sql_expr(leaf)?);
            }
            return Self::balanced_binary_expr(exprs, df_op);
        }

        if matches!(
            df_op,
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
        ) {
            return self.comparison(left, df_op, right);
        }
        Ok(Expr::BinaryExpr(BinaryExpr::new(
            Box::new(self.parse_sql_expr(left)?),
            df_op,
            Box::new(self.parse_sql_expr(right)?),
        )))
    }

    /// A comparison of `left` and `right`, keeping a fractional number compared
    /// with a decimal column as an exact decimal literal.
    fn comparison(&self, left: &SQLExpr, op: Operator, right: &SQLExpr) -> Result<Expr> {
        let mut left_expr = self.parse_sql_expr(left)?;
        let mut right_expr = self.parse_sql_expr(right)?;
        if let Some(decimal) = self.decimal_operand(right, &left_expr)? {
            right_expr = decimal;
        } else if let Some(decimal) = self.decimal_operand(left, &right_expr)? {
            left_expr = decimal;
        }
        Ok(Expr::BinaryExpr(BinaryExpr::new(
            Box::new(left_expr),
            op,
            Box::new(right_expr),
        )))
    }

    /// The type of the column or nested field `expr` refers to.
    fn column_type(&self, expr: &Expr) -> Option<ArrowDataType> {
        Some(self.field(expr)?.data_type().clone())
    }

    /// The schema field that a column or nested `get_field` expression reads.
    fn field(&self, expr: &Expr) -> Option<&Field> {
        match expr {
            Expr::Column(column) => self.schema.field_with_name(&column.name).ok(),
            Expr::ScalarFunction(function) if function.name() == GetFieldFunc::default().name() => {
                let (base, names) = function.args.split_first().filter(|(_, n)| !n.is_empty())?;
                let mut field = self.field(base)?;
                for name in names {
                    let ArrowDataType::Struct(fields) = field.data_type() else {
                        return None;
                    };
                    field = fields.find(get_as_string_scalar_opt(name)?)?.1;
                }
                Some(field)
            }
            _ => None,
        }
    }

    /// Whether DataFusion compares `expr`, such as `price * 2` on a decimal
    /// column, with `literal` as decimals. Only the coerced expression tells: a
    /// `CASE` whose first branch is a decimal can still compute a float, and
    /// the widest decimals share no decimal type with every literal. The common
    /// type is capped at the variant's precision, so it must also keep every
    /// integral and fractional digit of both sides: `abs(d)` on a
    /// `Decimal128(38, 0)` column would otherwise be cast to `Decimal128(38, 20)`
    /// to meet `0.00000000000000000001`, which overflows past 18 integral digits.
    fn compares_as_decimal(&self, expr: &Expr, literal: &ScalarValue) -> bool {
        let coerced_type = || {
            let schema = Arc::new(DFSchema::try_from(self.schema.as_ref().clone())?);
            let context = SimplifyContext::builder()
                .with_schema(schema.clone())
                .build();
            ExprSimplifier::new(context)
                .coerce(expr.clone(), &schema)?
                .get_type(&schema)
        };
        coerced_type().is_ok_and(|data_type: ArrowDataType| {
            let literal_type = literal.data_type();
            data_type.is_decimal()
                && comparison_coercion(&data_type, &literal_type).is_some_and(|common| {
                    decimal_holds(&common, &data_type) && decimal_holds(&common, &literal_type)
                })
        })
    }

    /// The decimal literal that `expr` compares with exactly: `literal` itself
    /// when the common type keeps every digit of both sides, or otherwise the
    /// same value as a `Decimal256`, whose common type with a `Decimal128` has
    /// room for 76 digits. `None` when neither keeps every digit.
    fn exact_decimal_literal(&self, expr: &Expr, literal: ScalarValue) -> Option<ScalarValue> {
        if self.compares_as_decimal(expr, &literal) {
            return Some(literal);
        }
        let ScalarValue::Decimal128(Some(value), precision, scale) = literal else {
            return None;
        };
        let wide = ScalarValue::Decimal256(Some(i256::from_i128(value)), precision, scale);
        self.compares_as_decimal(expr, &wide).then_some(wide)
    }

    /// Replace `get_field` on JSON columns, which are not structs, with
    /// `json_extract`. Dots, brackets and function arguments are planned
    /// separately, but all of them produce `get_field`.
    fn rewrite_json_access(&self, expr: Expr) -> Result<Expr> {
        let rewritten = expr.transform_down(|expr| {
            Ok(match self.json_access(&expr) {
                Some((json, path)) => {
                    Transformed::yes(json_extract_udf().call(vec![json.clone(), lit(path)]))
                }
                None => Transformed::no(expr),
            })
        })?;
        Ok(rewritten.data)
    }

    /// The JSON column that nested `get_field` calls read, and the JSONPath of
    /// their keys. `None` if they do not read a JSON column.
    fn json_access<'a>(&self, expr: &'a Expr) -> Option<(&'a Expr, String)> {
        let Expr::ScalarFunction(function) = expr else {
            return None;
        };
        if function.name() != GetFieldFunc::default().name() {
            return None;
        }
        let [source, key] = function.args.as_slice() else {
            return None;
        };
        let key = get_as_string_scalar_opt(key)?;
        let (json, path) = if self.field(source).is_some_and(is_json_field) {
            (source, "$".to_string())
        } else {
            self.json_access(source)?
        };
        Some((json, format!("{path}.{}", json_path_key(key))))
    }

    /// `operand` as an exact decimal literal when it is a fractional number
    /// such as `0.05` and `column` is a decimal column, or an expression that
    /// computes a decimal. Parsed as a float, its digits would no longer be
    /// known, so a comparison with the column could neither be exact nor use an
    /// index on it.
    fn decimal_operand(&self, operand: &SQLExpr, column: &Expr) -> Result<Option<Expr>> {
        let (number, negative) = match operand {
            SQLExpr::Value(ValueWithSpan {
                value: Value::Number(number, _),
                ..
            }) => (number, false),
            SQLExpr::UnaryOp {
                op: UnaryOperator::Minus,
                expr,
            } => match expr.as_ref() {
                SQLExpr::Value(ValueWithSpan {
                    value: Value::Number(number, _),
                    ..
                }) => (number, true),
                _ => return Ok(None),
            },
            SQLExpr::Nested(inner) => return self.decimal_operand(inner, column),
            _ => return Ok(None),
        };
        // Integers keep the integer literal the planner builds for them, which
        // the lowering compares exactly. A negative literal past `i64` is
        // built as a float, so it is parsed here too.
        let is_integer =
            number.parse::<i64>().is_ok() || (!negative && number.parse::<u64>().is_ok());
        if is_integer {
            return Ok(None);
        }
        let Some(column_type) = self.column_type(column) else {
            // DataFusion coerces this comparison, without the lowering that lets
            // a column be compared with a number of any size. A number whose
            // common decimal type with the expression would drop digits is
            // compared as a `Decimal256`; one that no decimal type holds stays a
            // float.
            let decimal = parse_decimal(number, negative)
                .filter(|decimal| matches!(decimal, ScalarValue::Decimal128(_, _, 0..)))
                .and_then(|decimal| self.exact_decimal_literal(column, decimal));
            return Ok(decimal.map(|decimal| Expr::Literal(decimal, None)));
        };
        if !column_type.is_decimal() {
            return Ok(None);
        }
        // Parsed as a float, such a number would round, and the lowering would
        // compare the rounded value as if it were exact.
        let decimal = parse_decimal(number, negative).ok_or_else(|| {
            let sign = if negative { "-" } else { "" };
            Error::invalid_input(format!(
                "Cannot compare a decimal column with {sign}{number}: its digits as written do not fit a 256-bit decimal"
            ))
        })?;
        Ok(Some(Expr::Literal(decimal, None)))
    }

    fn unary_expr(&self, op: &UnaryOperator, expr: &SQLExpr) -> Result<Expr> {
        Ok(match op {
            UnaryOperator::Not | UnaryOperator::BitwiseNot => {
                Expr::Not(Box::new(self.parse_sql_expr(expr)?))
            }

            UnaryOperator::Minus => {
                match expr {
                    // Parse the sign with the digits: 9223372036854775808 does
                    // not fit `i64`, but -9223372036854775808 is `i64::MIN`.
                    SQLExpr::Value(ValueWithSpan {
                        value: Value::Number(n, _),
                        ..
                    }) => self.number(n, true)?,
                    _ => Expr::Negative(Box::new(self.parse_sql_expr(expr)?)),
                }
            }

            _ => {
                return Err(Error::invalid_input(format!(
                    "Unary operator '{:?}' is not supported",
                    op
                )));
            }
        })
    }

    // See datafusion `sqlToRel::parse_sql_number()`
    fn number(&self, value: &str, negative: bool) -> Result<Expr> {
        use datafusion::logical_expr::lit;
        let value: Cow<str> = if negative {
            Cow::Owned(format!("-{}", value))
        } else {
            Cow::Borrowed(value)
        };
        if let Ok(n) = value.parse::<i64>() {
            Ok(lit(n))
        } else if let Ok(n) = value.parse::<u64>() {
            Ok(lit(n))
        } else {
            value.parse::<f64>().map(lit).map_err(|_| {
                Error::invalid_input(format!("'{value}' is not supported number value."))
            })
        }
    }

    fn value(&self, value: &Value) -> Result<Expr> {
        Ok(match value {
            Value::Number(v, _) => self.number(v.as_str(), false)?,
            Value::SingleQuotedString(s) => Expr::Literal(ScalarValue::Utf8(Some(s.clone())), None),
            Value::HexStringLiteral(hsl) => {
                Expr::Literal(ScalarValue::Binary(Self::try_decode_hex_literal(hsl)), None)
            }
            Value::DoubleQuotedString(s) => Expr::Literal(ScalarValue::Utf8(Some(s.clone())), None),
            Value::Boolean(v) => Expr::Literal(ScalarValue::Boolean(Some(*v)), None),
            Value::Null => Expr::Literal(ScalarValue::Null, None),
            _ => {
                return Err(Error::invalid_input(format!(
                    "Unsupported SQL value: {value:?}"
                )));
            }
        })
    }

    fn parse_function_args(&self, func_args: &FunctionArg) -> Result<Expr> {
        match func_args {
            FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => self.parse_sql_expr(expr),
            _ => Err(Error::invalid_input(format!(
                "Unsupported function args: {:?}",
                func_args
            ))),
        }
    }

    // We now use datafusion to parse functions.  This allows us to use datafusion's
    // entire collection of functions (previously we had just hard-coded support for two functions).
    //
    // Unfortunately, one of those two functions was is_valid and the reason we needed it was because
    // this is a function that comes from duckdb.  Datafusion does not consider is_valid to be a function
    // but rather an AST node (Expr::IsNotNull) and so we need to handle this case specially.
    fn legacy_parse_function(&self, func: &Function) -> Result<Expr> {
        match &func.args {
            FunctionArguments::List(args) => {
                if func.name.0.len() != 1 {
                    return Err(Error::invalid_input(format!(
                        "Function name must have 1 part, got: {:?}",
                        func.name.0
                    )));
                }
                if args.args.len() != 1 {
                    return Err(Error::invalid_input(format!(
                        "is_valid() takes exactly one argument, got {}",
                        args.args.len()
                    )));
                }
                Ok(Expr::IsNotNull(Box::new(
                    self.parse_function_args(&args.args[0])?,
                )))
            }
            _ => Err(Error::invalid_input(format!(
                "Unsupported function args: {:?}",
                func.args
            ))),
        }
    }

    /// The schema DataFusion plans `expr` against when relations are enabled,
    /// so that it reads columns as [`Self::column`] does: every field once
    /// under each relation a compound identifier in `expr` starts with, so
    /// `relation.column` is that relation's column, and once under DataFusion's
    /// unnamed table, which makes an unqualified name an unqualified column.
    fn relation_qualified_schema(&self, expr: &SQLExpr) -> Result<DFSchema> {
        let mut relations = BTreeSet::new();
        let _ = visit_expressions(expr, |expr| {
            if let SQLExpr::CompoundIdentifier(idents) = expr
                && let [relation, _, ..] = idents.as_slice()
            {
                relations.insert(relation.value.clone());
            }
            ControlFlow::<()>::Continue(())
        });
        let qualified_fields = std::iter::once(UNNAMED_TABLE.to_string())
            .chain(relations)
            .flat_map(|relation| {
                self.schema
                    .fields()
                    .iter()
                    .map(move |field| (Some(TableReference::bare(relation.clone())), field.clone()))
            })
            .collect();
        Ok(DFSchema::new_with_metadata(
            qualified_fields,
            self.schema.metadata().clone(),
        )?)
    }

    fn parse_function(&self, function: SQLExpr) -> Result<Expr> {
        if let SQLExpr::Function(function) = &function
            && let Some(ObjectNamePart::Identifier(name)) = &function.name.0.first()
            && name.value == IS_VALID_FUNCTION
        {
            return self.legacy_parse_function(function);
        }
        let sql_to_rel = SqlToRel::new_with_options(
            &self.context_provider,
            ParserOptions {
                parse_float_as_decimal: false,
                enable_ident_normalization: false,
                support_varchar_with_length: false,
                enable_options_value_normalization: false,
                collect_spans: false,
                map_string_types_to_utf8view: false,
                default_null_ordering: NullOrdering::NullsMax,
            },
        );

        let mut planner_context = PlannerContext::default();
        let schema = if self.enable_relations {
            self.relation_qualified_schema(&function)?
        } else {
            DFSchema::try_from(self.schema.as_ref().clone())?
        };
        let mut function = function;
        let marked = mark_typed_strings(&mut function);
        let expr = sql_to_rel
            .sql_to_expr(function, &schema, &mut planner_context)
            .map_err(|e| Error::invalid_input(format!("Error parsing function: {e}")))?;
        let expr = if marked {
            keep_timestamp_offsets(expr)?
        } else {
            expr
        };
        // DataFusion keeps the operand of a simple CASE in an argument, which
        // resolution lowers to one equality per WHEN, so reject a volatile
        // operand as `parse_sql_expr` does.
        let mut volatile_operand = None;
        expr.apply(|e| {
            if let Expr::Case(Case {
                expr: Some(operand),
                ..
            }) = e
                && operand.is_volatile()
            {
                volatile_operand = Some(operand.clone());
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        match volatile_operand {
            Some(operand) => Err(volatile_case_operand(operand)),
            None => Ok(expr),
        }
    }

    fn parse_type(&self, data_type: &SQLDataType) -> Result<ArrowDataType> {
        const SUPPORTED_TYPES: [&str; 13] = [
            "int [unsigned]",
            "tinyint [unsigned]",
            "smallint [unsigned]",
            "bigint [unsigned]",
            "float",
            "double",
            "string",
            "binary",
            "date",
            "timestamp(precision)",
            "datetime(precision)",
            "decimal(precision,scale)",
            "boolean",
        ];
        match data_type {
            SQLDataType::String(_) => Ok(ArrowDataType::Utf8),
            SQLDataType::Binary(_) => Ok(ArrowDataType::Binary),
            SQLDataType::Float(_) => Ok(ArrowDataType::Float32),
            SQLDataType::Double(_) => Ok(ArrowDataType::Float64),
            SQLDataType::Boolean => Ok(ArrowDataType::Boolean),
            SQLDataType::TinyInt(_) => Ok(ArrowDataType::Int8),
            SQLDataType::SmallInt(_) => Ok(ArrowDataType::Int16),
            SQLDataType::Int(_) | SQLDataType::Integer(_) => Ok(ArrowDataType::Int32),
            SQLDataType::BigInt(_) => Ok(ArrowDataType::Int64),
            SQLDataType::TinyIntUnsigned(_) => Ok(ArrowDataType::UInt8),
            SQLDataType::SmallIntUnsigned(_) => Ok(ArrowDataType::UInt16),
            SQLDataType::IntUnsigned(_) | SQLDataType::IntegerUnsigned(_) => {
                Ok(ArrowDataType::UInt32)
            }
            SQLDataType::BigIntUnsigned(_) => Ok(ArrowDataType::UInt64),
            SQLDataType::Date => Ok(ArrowDataType::Date32),
            SQLDataType::Timestamp(resolution, tz) => {
                match tz {
                    TimezoneInfo::None => {}
                    _ => {
                        return Err(Error::invalid_input(
                            "Timezone not supported in timestamp".to_string(),
                        ));
                    }
                };
                let time_unit = match resolution {
                    // Default to microsecond to match PyArrow
                    None => TimeUnit::Microsecond,
                    Some(0) => TimeUnit::Second,
                    Some(3) => TimeUnit::Millisecond,
                    Some(6) => TimeUnit::Microsecond,
                    Some(9) => TimeUnit::Nanosecond,
                    _ => {
                        return Err(Error::invalid_input(format!(
                            "Unsupported datetime resolution: {:?}",
                            resolution
                        )));
                    }
                };
                Ok(ArrowDataType::Timestamp(time_unit, None))
            }
            SQLDataType::Datetime(resolution) => {
                let time_unit = match resolution {
                    None => TimeUnit::Microsecond,
                    Some(0) => TimeUnit::Second,
                    Some(3) => TimeUnit::Millisecond,
                    Some(6) => TimeUnit::Microsecond,
                    Some(9) => TimeUnit::Nanosecond,
                    _ => {
                        return Err(Error::invalid_input(format!(
                            "Unsupported datetime resolution: {:?}",
                            resolution
                        )));
                    }
                };
                Ok(ArrowDataType::Timestamp(time_unit, None))
            }
            SQLDataType::Decimal(number_info) => match number_info {
                ExactNumberInfo::PrecisionAndScale(precision, scale) => {
                    decimal_type(*precision, *scale)
                }
                _ => Err(Error::invalid_input(format!(
                    "Must provide precision and scale for decimal: {:?}",
                    number_info
                ))),
            },
            _ => Err(Error::invalid_input(format!(
                "Unsupported data type: {:?}. Supported types: {:?}",
                data_type, SUPPORTED_TYPES
            ))),
        }
    }

    fn plan_field_access(&self, mut field_access_expr: RawFieldAccessExpr) -> Result<Expr> {
        let df_schema = DFSchema::try_from(self.schema.as_ref().clone())?;
        for planner in self.context_provider.get_expr_planners() {
            match planner.plan_field_access(field_access_expr, &df_schema)? {
                PlannerResult::Planned(expr) => return Ok(expr),
                PlannerResult::Original(expr) => {
                    field_access_expr = expr;
                }
            }
        }
        Err(Error::invalid_input("Field access could not be planned"))
    }

    fn parse_sql_expr(&self, expr: &SQLExpr) -> Result<Expr> {
        match expr {
            SQLExpr::Identifier(id) => {
                // Users can pass string literals wrapped in `"`.
                // (Normally SQL only allows single quotes.)
                if id.quote_style == Some('"') {
                    Ok(Expr::Literal(
                        ScalarValue::Utf8(Some(id.value.clone())),
                        None,
                    ))
                // Users can wrap identifiers with ` to reference non-standard
                // names, such as uppercase or spaces.
                } else if id.quote_style == Some('`') {
                    Ok(Expr::Column(Column::from_name(id.value.clone())))
                } else {
                    Ok(self.column(vec![id.clone()].as_slice()))
                }
            }
            SQLExpr::CompoundIdentifier(ids) => Ok(self.column(ids.as_slice())),
            SQLExpr::BinaryOp { left, op, right } => self.binary_expr(left, op, right),
            SQLExpr::UnaryOp { op, expr } => self.unary_expr(op, expr),
            SQLExpr::Value(value) => self.value(&value.value),
            SQLExpr::Array(SQLArray { elem, .. }) => {
                let mut values = vec![];

                let array_literal_error = |pos: usize, value: &_| {
                    Err(Error::invalid_input(format!(
                        "Expected a literal value in array, instead got {} at position {}",
                        value, pos
                    )))
                };

                for (pos, expr) in elem.iter().enumerate() {
                    match expr {
                        SQLExpr::Value(value) => {
                            if let Expr::Literal(value, _) = self.value(&value.value)? {
                                values.push(value);
                            } else {
                                return array_literal_error(pos, expr);
                            }
                        }
                        SQLExpr::UnaryOp {
                            op: UnaryOperator::Minus,
                            expr,
                        } => {
                            if let SQLExpr::Value(ValueWithSpan {
                                value: Value::Number(number, _),
                                ..
                            }) = expr.as_ref()
                            {
                                if let Expr::Literal(value, _) = self.number(number, true)? {
                                    values.push(value);
                                } else {
                                    return array_literal_error(pos, expr);
                                }
                            } else {
                                return array_literal_error(pos, expr);
                            }
                        }
                        _ => {
                            return array_literal_error(pos, expr);
                        }
                    }
                }

                let data_type = array_literal_element_type(&values);
                let values = values
                    .into_iter()
                    .map(|value| {
                        if value.data_type() == data_type {
                            Ok(value)
                        } else if value.is_null() {
                            ScalarValue::try_from(&data_type).map_err(Error::from)
                        } else {
                            safe_coerce_scalar(&value, &data_type).ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "Array expressions must have a consistent datatype. Expected: {}, got: {}",
                                    data_type,
                                    value.data_type()
                                ))
                            })
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let values = if values.is_empty() {
                    arrow_array::new_empty_array(&data_type)
                } else {
                    let values = values
                        .iter()
                        .map(|v| v.to_array().map_err(Error::from))
                        .collect::<Result<Vec<_>>>()?;
                    let array_refs = values.iter().map(|v| v.as_ref()).collect::<Vec<_>>();
                    concat(&array_refs)?
                };
                let field = Field::new("item", data_type, true);
                let values = ListArray::try_new(
                    field.into(),
                    OffsetBuffer::from_lengths([values.len()]),
                    values,
                    None,
                )?;

                Ok(Expr::Literal(ScalarValue::List(Arc::new(values)), None))
            }
            // JSONB literal: jsonb '{"key": "value"}'
            SQLExpr::TypedString(TypedString {
                data_type: SQLDataType::JSONB,
                value,
                ..
            }) => match &value.value {
                Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => encode_jsonb(s),
                _ => Err(Error::invalid_input(
                    "Expected a string value for JSONB literal",
                )),
            },
            // For example, DATE '2020-01-01'
            SQLExpr::TypedString(TypedString {
                data_type, value, ..
            }) => {
                let value = value.clone().into_string().expect_ok()?;
                let data_type = with_utc_zone_if_offset(&value, self.parse_type(data_type)?);
                Ok(Expr::Cast(datafusion::logical_expr::Cast::new(
                    Box::new(Expr::Literal(ScalarValue::Utf8(Some(value)), None)),
                    data_type,
                )))
            }
            SQLExpr::IsFalse(expr) => Ok(Expr::IsFalse(Box::new(self.parse_sql_expr(expr)?))),
            SQLExpr::IsNotFalse(expr) => Ok(Expr::IsNotFalse(Box::new(self.parse_sql_expr(expr)?))),
            SQLExpr::IsTrue(expr) => Ok(Expr::IsTrue(Box::new(self.parse_sql_expr(expr)?))),
            SQLExpr::IsNotTrue(expr) => Ok(Expr::IsNotTrue(Box::new(self.parse_sql_expr(expr)?))),
            SQLExpr::IsNull(expr) => Ok(Expr::IsNull(Box::new(self.parse_sql_expr(expr)?))),
            SQLExpr::IsNotNull(expr) => Ok(Expr::IsNotNull(Box::new(self.parse_sql_expr(expr)?))),
            SQLExpr::IsDistinctFrom(left, right) => {
                self.comparison(left, Operator::IsDistinctFrom, right)
            }
            SQLExpr::IsNotDistinctFrom(left, right) => {
                self.comparison(left, Operator::IsNotDistinctFrom, right)
            }
            SQLExpr::InList {
                expr,
                list,
                negated,
            } => {
                let value_expr = self.parse_sql_expr(expr)?;
                let list_exprs = list
                    .iter()
                    .map(|e| match self.decimal_operand(e, &value_expr)? {
                        Some(decimal) => Ok(decimal),
                        None => self.parse_sql_expr(e),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(value_expr.in_list(list_exprs, *negated))
            }
            SQLExpr::Nested(inner) => self.parse_sql_expr(inner.as_ref()),
            SQLExpr::Substring {
                expr,
                substring_from,
                substring_for,
                ..
            } => {
                let string = self.parse_sql_expr(expr)?;
                let from = substring_from
                    .as_ref()
                    .map(|expr| self.parse_sql_expr(expr))
                    .transpose()?;
                let for_expr = substring_for
                    .as_ref()
                    .map(|expr| self.parse_sql_expr(expr))
                    .transpose()?;

                match (from, for_expr) {
                    (Some(from), Some(for_expr)) => Ok(
                        datafusion_functions::unicode::expr_fn::substring(string, from, for_expr),
                    ),
                    (Some(from), None) => {
                        Ok(datafusion_functions::unicode::expr_fn::substr(string, from))
                    }
                    (None, Some(for_expr)) => {
                        Ok(datafusion_functions::unicode::expr_fn::substring(
                            string,
                            Expr::Literal(ScalarValue::Int64(Some(1)), None),
                            for_expr,
                        ))
                    }
                    (None, None) => Err(Error::invalid_input(
                        "SUBSTRING requires a FROM or FOR clause",
                    )),
                }
            }
            SQLExpr::Floor { expr, field } => match field {
                CeilFloorKind::DateTimeField(DateTimeField::NoDateTime) => Ok(
                    datafusion_functions::math::expr_fn::floor(self.parse_sql_expr(expr)?),
                ),
                _ => Err(Error::invalid_input(
                    "FLOOR with datetime or scale is not supported",
                )),
            },
            SQLExpr::Ceil { expr, field } => match field {
                CeilFloorKind::DateTimeField(DateTimeField::NoDateTime) => Ok(
                    datafusion_functions::math::expr_fn::ceil(self.parse_sql_expr(expr)?),
                ),
                _ => Err(Error::invalid_input(
                    "CEIL with datetime or scale is not supported",
                )),
            },
            SQLExpr::Case {
                operand,
                conditions,
                else_result,
                ..
            } => {
                if let Some(operand) = operand
                    && self.parse_sql_expr(operand)?.is_volatile()
                {
                    return Err(volatile_case_operand(operand));
                }
                let when_then_expr = conditions
                    .iter()
                    .map(|CaseWhen { condition, result }| {
                        // A simple CASE is lowered to `operand = value` so each
                        // comparison gets the same literal narrowing, exact
                        // decimals and signed-zero handling as a plain filter,
                        // which the operand form of `Expr::Case` would skip.
                        let when = match operand {
                            Some(operand) => {
                                self.binary_expr(operand, &BinaryOperator::Eq, condition)?
                            }
                            None => self.parse_sql_expr(condition)?,
                        };
                        Ok((Box::new(when), Box::new(self.parse_sql_expr(result)?)))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let else_expr = else_result
                    .as_deref()
                    .map(|expr| self.parse_sql_expr(expr))
                    .transpose()?
                    .map(Box::new);
                Ok(Expr::Case(Case::new(None, when_then_expr, else_expr)))
            }
            SQLExpr::Function(_) => self.parse_function(expr.clone()),
            SQLExpr::ILike {
                negated,
                expr,
                pattern,
                escape_char,
                any: _,
            } => Ok(Expr::Like(Like::new(
                *negated,
                Box::new(self.parse_sql_expr(expr)?),
                Box::new(self.parse_sql_expr(pattern)?),
                parse_like_escape_char(escape_char)?,
                true,
            ))),
            SQLExpr::Like {
                negated,
                expr,
                pattern,
                escape_char,
                any: _,
            } => Ok(Expr::Like(Like::new(
                *negated,
                Box::new(self.parse_sql_expr(expr)?),
                Box::new(self.parse_sql_expr(pattern)?),
                parse_like_escape_char(escape_char)?,
                false,
            ))),
            // JSONB cast: CAST('...' AS JSONB) or '...'::jsonb
            SQLExpr::Cast {
                data_type: SQLDataType::JSONB,
                expr: inner,
                ..
            } => match inner.as_ref() {
                SQLExpr::Value(ValueWithSpan {
                    value: Value::SingleQuotedString(s) | Value::DoubleQuotedString(s),
                    ..
                }) => encode_jsonb(s),
                _ => Err(Error::invalid_input(
                    "CAST to JSONB only supports string literals",
                )),
            },
            SQLExpr::Cast {
                expr,
                data_type,
                kind,
                ..
            } => match kind {
                datafusion::sql::sqlparser::ast::CastKind::TryCast
                | datafusion::sql::sqlparser::ast::CastKind::SafeCast => {
                    Ok(Expr::TryCast(datafusion::logical_expr::TryCast::new(
                        Box::new(self.parse_sql_expr(expr)?),
                        self.parse_type(data_type)?,
                    )))
                }
                _ => Ok(Expr::Cast(datafusion::logical_expr::Cast::new(
                    Box::new(self.parse_sql_expr(expr)?),
                    self.parse_type(data_type)?,
                ))),
            },
            SQLExpr::JsonAccess { .. } => Err(Error::invalid_input("JSON access is not supported")),
            SQLExpr::CompoundFieldAccess { root, access_chain } => {
                let mut expr = self.parse_sql_expr(root)?;

                for access in access_chain {
                    let field_access = match access {
                        // x.y or x['y']
                        AccessExpr::Dot(SQLExpr::Identifier(Ident { value: s, .. }))
                        | AccessExpr::Subscript(Subscript::Index {
                            index:
                                SQLExpr::Value(ValueWithSpan {
                                    value:
                                        Value::SingleQuotedString(s) | Value::DoubleQuotedString(s),
                                    ..
                                }),
                        }) => GetFieldAccess::NamedStructField {
                            name: ScalarValue::from(s.as_str()),
                        },
                        AccessExpr::Subscript(Subscript::Index { index }) => {
                            let key = Box::new(self.parse_sql_expr(index)?);
                            GetFieldAccess::ListIndex { key }
                        }
                        AccessExpr::Subscript(Subscript::Slice {
                            lower_bound,
                            upper_bound,
                            stride,
                        }) => GetFieldAccess::ListRange {
                            // Match DataFusion SQL: both bounds are required and
                            // the array_slice kernel owns index/stride semantics.
                            start: Box::new(self.parse_sql_expr(
                                lower_bound.as_ref().ok_or_else(|| {
                                    Error::invalid_input("Slice subscript requires a lower bound")
                                })?,
                            )?),
                            stop: Box::new(self.parse_sql_expr(
                                upper_bound.as_ref().ok_or_else(|| {
                                    Error::invalid_input("Slice subscript requires an upper bound")
                                })?,
                            )?),
                            stride: Box::new(match stride {
                                Some(stride) => self.parse_sql_expr(stride)?,
                                None => Expr::Literal(ScalarValue::Int64(Some(1)), None),
                            }),
                        },
                        _ => {
                            // Handle other cases like JSON access
                            // Note: JSON access is not supported in lance
                            return Err(Error::invalid_input(
                                "Only dot notation, index access, or array slicing is supported for field access",
                            ));
                        }
                    };

                    let field_access_expr = RawFieldAccessExpr { expr, field_access };
                    expr = self.plan_field_access(field_access_expr)?;
                }

                Ok(expr)
            }
            SQLExpr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                // Parse the main expression and bounds
                let expr = self.parse_sql_expr(expr)?;
                let low = match self.decimal_operand(low, &expr)? {
                    Some(decimal) => decimal,
                    None => self.parse_sql_expr(low)?,
                };
                let high = match self.decimal_operand(high, &expr)? {
                    Some(decimal) => decimal,
                    None => self.parse_sql_expr(high)?,
                };

                let between = Expr::Between(Between::new(
                    Box::new(expr),
                    *negated,
                    Box::new(low),
                    Box::new(high),
                ));
                Ok(between)
            }
            _ => Err(Error::invalid_input(format!(
                "Expression '{expr}' is not supported SQL in lance"
            ))),
        }
    }

    /// Create Logical [Expr] from a SQL filter clause.
    ///
    /// Note: the returned expression must be passed through `optimize_expr()`
    /// before being passed to `create_physical_expr()`.
    pub fn parse_filter(&self, filter: &str) -> Result<Expr> {
        let schema = Schema::try_from_arrow_without_primary_key_validation(self.schema.as_ref())?;
        self.parse_filter_with_schema(filter, &schema)
    }

    /// Like [`Self::parse_filter`], but resolves column types against `schema`
    /// instead of converting the planner's Arrow schema on every call.
    ///
    /// `schema` must describe the same fields as the planner's Arrow schema.
    pub fn parse_filter_with_schema(&self, filter: &str, schema: &dyn ColumnTypes) -> Result<Expr> {
        // Allow sqlparser to parse filter as part of ONE SQL statement.
        let mut ast_expr = parse_sql_filter(filter)?;
        self.rewrite_filter_lambdas(&mut ast_expr)?;
        let expr = self.rewrite_json_access(self.parse_sql_expr(&ast_expr)?)?;
        let resolved = resolve_expr(&expr, schema).map_err(|e| {
            Error::invalid_input(format!("Error resolving filter expression {filter}: {e}"))
        })?;

        Ok(coerce_filter_type_to_boolean(resolved))
    }

    /// Rewrite supported list predicate lambdas in a filter to scalar calls.
    pub(crate) fn rewrite_filter_lambdas(&self, filter: &mut SQLExpr) -> Result<()> {
        crate::udf::rewrite_element_lambdas(filter, |list| {
            let expr = self.parse_sql_expr(list)?;
            let schema = if self.enable_relations {
                self.relation_qualified_schema(list)?
            } else {
                DFSchema::try_from(self.schema.as_ref().clone())?
            };
            Ok(expr.get_type(&schema)?)
        })
    }

    /// Create Logical [Expr] from a SQL expression.
    ///
    /// Plain column names (e.g. `id`) and backtick-quoted column names (e.g.
    /// `` `order` ``), as produced by
    /// [`lance_core::datatypes::escape_field_path_for_project`], are resolved
    /// directly against the schema without going through the SQL parser,
    /// producing the same expression the SQL parser would. Anything else,
    /// including nested field paths, falls through to the full SQL parser.
    ///
    /// Note: the returned expression must be passed through `optimize_filter()`
    /// before being passed to `create_physical_expr()`.
    pub fn parse_expr(&self, expr: &str) -> Result<Expr> {
        // Literal names win. Skip quoted spellings if none can match.
        if !expr.starts_with('`')
            || *self.has_backtick_prefix.get_or_init(|| {
                self.schema
                    .fields()
                    .iter()
                    .any(|f| f.name().starts_with('`'))
            })
        {
            let resolved_name = self.resolve_column_name(expr);
            if self.schema.fields().find(&resolved_name).is_some() {
                return Ok(Expr::Column(Column::from_name(resolved_name)));
            }
        }

        // Match quoted names exactly. Leave paths like `parent.child + 1` to SQL.
        if let Ok(path) = parse_field_path(expr)
            && let [name] = path.as_slice()
            && self.schema.fields().find(name).is_some()
        {
            return Ok(Expr::Column(Column::from_name(name)));
        }

        // Parse as SQL expression
        let ast_expr = parse_sql_expr(expr)?;
        let expr = self.rewrite_json_access(self.parse_sql_expr(&ast_expr)?)?;
        let schema = Schema::try_from_arrow_without_primary_key_validation(self.schema.as_ref())?;
        let resolved = resolve_expr(&expr, &schema)?;
        Ok(resolved)
    }

    /// Try to decode bytes from hex literal string.
    ///
    /// Copied from datafusion because this is not public.
    ///
    /// TODO: use SqlToRel from Datafusion directly?
    fn try_decode_hex_literal(s: &str) -> Option<Vec<u8>> {
        let hex_bytes = s.as_bytes();
        let mut decoded_bytes = Vec::with_capacity(hex_bytes.len().div_ceil(2));

        let start_idx = hex_bytes.len() % 2;
        if start_idx > 0 {
            // The first byte is formed of only one char.
            decoded_bytes.push(Self::try_decode_hex_char(hex_bytes[0])?);
        }

        for i in (start_idx..hex_bytes.len()).step_by(2) {
            let high = Self::try_decode_hex_char(hex_bytes[i])?;
            let low = Self::try_decode_hex_char(hex_bytes[i + 1])?;
            decoded_bytes.push((high << 4) | low);
        }

        Some(decoded_bytes)
    }

    /// Try to decode a byte from a hex char.
    ///
    /// None will be returned if the input char is hex-invalid.
    const fn try_decode_hex_char(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'F' => Some(c - b'A' + 10),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'0'..=b'9' => Some(c - b'0'),
            _ => None,
        }
    }

    /// Convert the literal keys that a `get_field` call looks up in maps to the
    /// key types of those maps. DataFusion compares a key with the stored keys as
    /// it is, so the `Int64` key of `m[1]` fails on a map with `Int32` keys. No
    /// map holds an integer that its key type cannot, so such a lookup is null.
    fn coerce_map_keys(
        mut lookup: ScalarFunction,
        schema: &DFSchema,
    ) -> DFResult<Transformed<Expr>> {
        let mut is_changed = false;
        let mut is_missing = false;
        if let Some((source, names)) = lookup.args.split_first_mut()
            && let Ok(mut data_type) = source.get_type(schema)
        {
            for name in names {
                let next = match &data_type {
                    ArrowDataType::Struct(fields) => get_as_string_scalar_opt(name)
                        .and_then(|name| fields.find(name))
                        .map(|(_, field)| field.data_type().clone()),
                    ArrowDataType::Map(entries, _) => {
                        let ArrowDataType::Struct(entry) = entries.data_type() else {
                            break;
                        };
                        let [key, value] = &entry[..] else {
                            break;
                        };
                        if let Expr::Literal(literal, _) = name
                            && !literal.is_null()
                            && literal.data_type() != *key.data_type()
                        {
                            let literal_type = literal.data_type();
                            let is_integer =
                                literal_type.is_integer() && key.data_type().is_integer();
                            let is_string = literal_type.is_string() && key.data_type().is_string();
                            if is_integer || is_string {
                                match safe_coerce_scalar(literal, key.data_type()) {
                                    Some(coerced) => {
                                        *literal = coerced;
                                        is_changed = true;
                                    }
                                    None => is_missing |= is_integer,
                                }
                            }
                        }
                        Some(value.data_type().clone())
                    }
                    _ => None,
                };
                match next {
                    Some(next) => data_type = next,
                    None => break,
                }
            }
        }
        let expr = Expr::ScalarFunction(lookup);
        if is_missing {
            let null = ScalarValue::try_new_null(&expr.get_type(schema)?)?;
            return Ok(Transformed::yes(Expr::Literal(null, None)));
        }
        Ok(Transformed::new(
            expr,
            is_changed,
            TreeNodeRecursion::Continue,
        ))
    }

    /// Optimize the filter expression and coerce data types.
    pub fn optimize_expr(&self, expr: Expr) -> Result<Expr> {
        let df_schema = Arc::new(DFSchema::try_from(self.schema.as_ref().clone())?);
        let simplify_context = SimplifyContext::builder()
            .with_schema(df_schema)
            .with_query_execution_start_time(Some(Utc::now()))
            .build();
        Self::optimize_expr_with_context(expr, simplify_context)
    }

    /// Like [`Self::optimize_expr`], using an existing [`SimplifyContext`] to
    /// preserve its schema qualifiers, configuration options, and query start time.
    pub fn optimize_expr_with_context(
        expr: Expr,
        simplify_context: SimplifyContext,
    ) -> Result<Expr> {
        let df_schema = simplify_context.schema().clone();

        // DataFusion rewrites arrow_cast to Expr::Cast, whose Arrow kernel does not support
        // integer-to-Time32 casts. Convert literal values with Lance's scalar coercion first.
        let expr = expr
            .transform_up(|expr| {
                let coerced = match &expr {
                    Expr::ScalarFunction(ScalarFunction { func, args })
                        if func.name() == "arrow_cast" =>
                    {
                        match args.as_slice() {
                            [
                                Expr::Literal(value, metadata),
                                Expr::Literal(ScalarValue::Utf8(Some(data_type)), _),
                            ] => data_type
                                .parse::<ArrowDataType>()
                                .ok()
                                .filter(|data_type| matches!(data_type, ArrowDataType::Time32(_)))
                                .and_then(|data_type| {
                                    if matches!(value, ScalarValue::Null) {
                                        ScalarValue::try_new_null(&data_type).ok()
                                    } else {
                                        safe_coerce_scalar(value, &data_type)
                                    }
                                })
                                .map(|value| Expr::Literal(value, metadata.clone())),
                            _ => None,
                        }
                    }
                    _ => None,
                };

                Ok(match coerced {
                    Some(coerced) => Transformed::yes(coerced),
                    None => Transformed::no(expr),
                })
            })?
            .data;

        // DataFusion needs the coerce and simplify passes to be applied before
        // expressions can be handled by the physical planner.
        let simplifier = CastPreservingSimplifier::new(simplify_context);
        // Simplify a part of the filter with the same membership protection the
        // whole filter gets below. The passes before it fold operands, such as the
        // `x IN (..) AND x IN (..)` in `(..) = TRUE`, and DataFusion's set rules
        // would otherwise drop the NULL of such an operand there.
        let simplify_operand = |operand: Expr| -> DFResult<Expr> {
            let operand =
                protect_memberships(operand, &df_schema, &|part| simplifier.simplify(part))?;
            simplifier.simplify(operand)
        };

        // Coerce before simplify to match DataFusion's analyzer-before-optimizer pipeline.
        let expr = simplifier.coerce(expr, &df_schema)?;

        // After coercion, which gives the branches of a `CASE` over maps one type,
        // and before `simplify`, which folds a lookup in a constant map.
        let expr = expr
            .transform_up(|expr| match expr {
                Expr::ScalarFunction(function)
                    if function.name() == GetFieldFunc::default().name() =>
                {
                    Self::coerce_map_keys(function, &df_schema)
                }
                expr => Ok(Transformed::no(expr)),
            })?
            .data;

        // After coercion, which casts the default in `coalesce(price, 8.05)`, and
        // before `simplify`, which folds the cast.
        let expr = fold_decimal_casts(expr, &df_schema, &|part| simplifier.simplify(part))?;

        // After coercion, which is what casts a `Float32` column compared with a
        // `Float64` literal, and before the float comparison rewrite, which would
        // otherwise turn a comparison on the cast into ranges on the cast.
        let expr = unwrap_widening_casts(expr, &df_schema)?;

        // Also after coercion, which casts a timestamp column compared with an
        // operand in a finer unit to that unit, and before `simplify`, which would
        // move the cast back onto the operand by truncating it to the column's unit.
        let expr = unwrap_timestamp_widening_casts(expr, &simplify_operand, &df_schema)?;

        // Fold each comparison's own operands and rewrite it before anything above
        // it folds. `simplify` folds an operand and everything above it in one
        // pass, so a fully constant predicate whose zero appears only as a result
        // of folding never presents a zero literal to the rewrite:
        // `-1.0 * 0.0 < (1.0 - 1.0)` answered `true` where IEEE says false, and a
        // wrapper such as `IS TRUE` or a `CAST` did the same to the comparison's
        // own result.
        let expr = normalize_float_comparisons(expr, &simplify_operand, &df_schema)?;

        let expr = protect_memberships(expr, &df_schema, &|part| simplifier.simplify(part))?;
        let expr = simplifier.simplify(expr)?;

        // Again after simplify, which is what expands `BETWEEN` into two
        // comparisons and folds the casts `coerce` inserts, so those forms only
        // become visible on this pass.
        //
        // Running the rewrite more than once is safe because its output is a fixed
        // point of `optimize_expr`; `optimizing_twice_changes_nothing` pins that.
        let expr = rewrite_float_comparisons(expr, &df_schema)?;

        Ok(expr)
    }

    /// Create the [`PhysicalExpr`] from a logical [`Expr`]
    pub fn create_physical_expr(&self, expr: &Expr) -> Result<Arc<dyn PhysicalExpr>> {
        let df_schema = Arc::new(DFSchema::try_from(self.schema.as_ref().clone())?);
        Ok(datafusion::physical_expr::create_physical_expr(
            expr,
            df_schema.as_ref(),
            &Default::default(),
            &PhysicalPlanningContext::default(),
        )?)
    }

    /// Create a [`PhysicalExpr`] using the caller's DataFusion session.
    ///
    /// A session behind the DataFusion FFI receives the expression by function
    /// name, so it cannot plan functions it has not registered, such as the
    /// ones [`Self::optimize_expr`] adds to compare floats. Such expressions are
    /// planned here with the session's execution properties and configuration.
    pub fn create_physical_expr_with_session(
        &self,
        expr: &Expr,
        session: &dyn Session,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let df_schema = DFSchema::try_from(self.schema.as_ref().clone())?;
        let functions = session.scalar_functions();
        let has_unregistered_function = expr.exists(|expr| {
            Ok(matches!(
                expr,
                Expr::ScalarFunction(function) if !functions.contains_key(function.name())
            ))
        })?;
        if has_unregistered_function {
            // A session behind the FFI returns default execution properties, so
            // take the configuration (such as the time zone) from the session
            // itself; the other functions in the filter must see it too.
            let mut props = session.execution_props().clone();
            props.config_options = Some(Arc::new(session.config_options().clone()));
            return Ok(datafusion::physical_expr::create_physical_expr(
                expr,
                &df_schema,
                &props,
                &PhysicalPlanningContext::default(),
            )?);
        }
        Ok(session.create_physical_expr(expr.clone(), &df_schema)?)
    }

    /// Collect the columns in the expression.
    ///
    /// The columns are returned in sorted order.
    ///
    /// If the expr refers to nested columns these will be returned
    /// as dotted paths (x.y.z)
    pub fn column_names_in_expr(expr: &Expr) -> Vec<String> {
        lance_datafusion_exec::expr::column_names_in_expr(expr)
    }

    /// Collect the physical read dependencies, narrowing list predicates to
    /// their required element fields when doing so preserves the expression.
    pub fn read_columns_in_expr(
        expr: &Expr,
        base: &dyn lance_core::datatypes::Projectable,
    ) -> Vec<String> {
        crate::udf::read_columns_in_expr(expr, base)
    }
}

/// The integral and fractional digits of a decimal type.
fn decimal_digits(data_type: &ArrowDataType) -> Option<(i16, i8)> {
    let (precision, scale) = match data_type {
        ArrowDataType::Decimal32(precision, scale)
        | ArrowDataType::Decimal64(precision, scale)
        | ArrowDataType::Decimal128(precision, scale)
        | ArrowDataType::Decimal256(precision, scale) => (*precision, *scale),
        _ => return None,
    };
    Some((i16::from(precision) - i16::from(scale), scale))
}

/// Whether every value of the decimal type `data_type` fits the decimal type
/// `common` without losing a digit.
fn decimal_holds(common: &ArrowDataType, data_type: &ArrowDataType) -> bool {
    match (decimal_digits(common), decimal_digits(data_type)) {
        (Some((common_integral, common_scale)), Some((integral, scale))) => {
            common_integral >= integral && common_scale >= scale
        }
        _ => false,
    }
}

/// The decimal type `DECIMAL(precision, scale)` names: `Decimal128` up to 38
/// digits and `Decimal256` up to 76, as DataFusion's SQL planner chooses. Any
/// other precision, or a scale greater than the precision, has no Arrow
/// decimal type. A negative scale, such as in `DECIMAL(5, -6)`, is valid.
fn decimal_type(precision: u64, scale: i64) -> Result<ArrowDataType> {
    let invalid = || {
        Error::invalid_input(format!(
            "Decimal precision must be between 1 and {DECIMAL256_MAX_PRECISION} and the scale \
             must not be greater than the precision, got DECIMAL({precision}, {scale})"
        ))
    };
    let precision = u8::try_from(precision)
        .ok()
        .filter(|precision| (1..=DECIMAL256_MAX_PRECISION).contains(precision))
        .ok_or_else(invalid)?;
    let scale = i8::try_from(scale)
        .ok()
        .filter(|scale| i16::from(*scale) <= i16::from(precision))
        .ok_or_else(invalid)?;
    Ok(if precision <= DECIMAL128_MAX_PRECISION {
        ArrowDataType::Decimal128(precision, scale)
    } else {
        ArrowDataType::Decimal256(precision, scale)
    })
}

/// Gives a zoneless timestamp type the UTC zone when `value` has an explicit UTC offset,
/// such as `2024-01-01T12:00:00Z`. Casting the string to the zoneless type keeps only its
/// UTC wall time, which a column with a time zone then reads as local time in its own
/// zone, while the zoned type keeps the instant. The result stays a cast rather than a
/// literal so that DataFusion still coerces it against other column types, such as dates.
fn with_utc_zone_if_offset(value: &str, data_type: ArrowDataType) -> ArrowDataType {
    let ArrowDataType::Timestamp(unit, None) = data_type else {
        return data_type;
    };
    // Only a string with its own offset parses to the same instant in every zone.
    let has_offset = match (
        string_to_datetime(&Utc, value),
        FixedOffset::east_opt(3600).map(|zone| string_to_datetime(&zone, value)),
    ) {
        (Ok(utc), Some(Ok(other))) => utc == other,
        _ => false,
    };
    ArrowDataType::Timestamp(unit, has_offset.then(|| Arc::from("+00:00")))
}

/// Put in front of the text of each typed literal by [`mark_typed_strings`]. A
/// literal's text never holds a NUL, so no other string starts with this.
const TYPED_STRING_MARK: &str = "\u{0}lance-typed-string\u{0}";

/// Marks the text of each typed literal in `expr`, such as the `2020-01-01` of
/// `DATE '2020-01-01'`, and returns whether there was any. DataFusion plans
/// `TIMESTAMP '...'` as the same cast as `CAST('...' AS TIMESTAMP)`, so the mark is
/// what tells the literal apart from an explicit cast of the same text in
/// [`keep_timestamp_offsets`].
///
/// Text in any quote style, such as `$$...$$`, `N'...'` or `R'...'`, is rewritten
/// as a single-quoted string first, as [`Planner::parse_sql_expr`] reads it
/// outside of function calls. Byte and hex strings are left as they are.
fn mark_typed_strings(expr: &mut SQLExpr) -> bool {
    let mut marked = false;
    let _ = visit_expressions_mut(expr, |expr| {
        if let SQLExpr::TypedString(TypedString { value, .. }) = expr
            && !matches!(
                value.value,
                Value::SingleQuotedByteStringLiteral(_)
                    | Value::DoubleQuotedByteStringLiteral(_)
                    | Value::TripleSingleQuotedByteStringLiteral(_)
                    | Value::TripleDoubleQuotedByteStringLiteral(_)
                    | Value::HexStringLiteral(_)
            )
            && let Some(text) = value.value.clone().into_string()
        {
            value.value = Value::SingleQuotedString(format!("{TYPED_STRING_MARK}{text}"));
            marked = true;
        }
        ControlFlow::<()>::Continue(())
    });
    marked
}

/// Removes the marks of [`mark_typed_strings`] from `expr` and applies
/// [`with_utc_zone_if_offset`] to the timestamp literals they marked. Explicit
/// casts keep the type they were written with.
fn keep_timestamp_offsets(expr: Expr) -> Result<Expr> {
    let unmark = |value: &str| value.strip_prefix(TYPED_STRING_MARK).map(str::to_string);
    // Top-down, so a cast is seen before the literal inside it is unmarked.
    let expr = expr.transform_down(|expr| {
        Ok(match expr {
            Expr::Cast(cast) => {
                let text = match cast.expr.as_ref() {
                    Expr::Literal(ScalarValue::Utf8(Some(value)), _) => unmark(value),
                    _ => None,
                };
                match text {
                    Some(text) => {
                        let data_type = cast.field.data_type();
                        let zoned_type = with_utc_zone_if_offset(&text, data_type.clone());
                        let literal = Box::new(Expr::Literal(ScalarValue::Utf8(Some(text)), None));
                        Transformed::yes(if zoned_type == *data_type {
                            Expr::Cast(datafusion::logical_expr::Cast::new_from_field(
                                literal, cast.field,
                            ))
                        } else {
                            Expr::Cast(datafusion::logical_expr::Cast::new(literal, zoned_type))
                        })
                    }
                    None => Transformed::no(Expr::Cast(cast)),
                }
            }
            Expr::Literal(ScalarValue::Utf8(Some(value)), metadata) => match unmark(&value) {
                Some(text) => {
                    Transformed::yes(Expr::Literal(ScalarValue::Utf8(Some(text)), metadata))
                }
                None => Transformed::no(Expr::Literal(ScalarValue::Utf8(Some(value)), metadata)),
            },
            expr => Transformed::no(expr),
        })
    })?;
    Ok(expr.data)
}

#[cfg(test)]
mod tests {

    use super::*;

    use arrow::array::AsArray;
    use arrow::datatypes::{Float64Type, Int64Type};
    use arrow_array::{
        Array, ArrayRef, BinaryArray, BooleanArray, Decimal128Array, Float32Array, Float64Array,
        Int32Array, Int64Array, RecordBatch, StringArray, StructArray, Time32SecondArray,
        TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray, UInt64Array,
    };
    use arrow_schema::{DataType, Fields, Schema};
    use datafusion::{
        logical_expr::{Cast, col, lit},
        prelude::{array_element, get_field},
    };
    use datafusion_functions::core::expr_ext::FieldAccessor;
    use lance_arrow::json::{JsonArray, json_field};
    use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
    use rstest::rstest;

    /// Literal spellings the planner has no mapping for, such as placeholders
    /// and national strings, used to reach a `todo!()`.
    #[rstest]
    #[case::named_placeholder("i = :id")]
    #[case::numbered_placeholder("i = $1")]
    #[case::question_placeholder("i = ?")]
    #[case::national_string("s = N'abc'")]
    #[case::in_array_literal("s = [N'abc']")]
    fn test_parse_filter_rejects_unsupported_literals(#[case] filter: &str) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8, true),
            Field::new("i", DataType::Int32, false),
        ]));
        let planner = Planner::new(schema);

        let err = planner.parse_filter(filter).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput for {filter}, got {err:?}"
        );
        assert!(
            err.to_string().contains("Unsupported SQL value"),
            "error should name the unsupported value for {filter}, got {err}"
        );
    }

    /// Compare complete arrays, including validity bits, across both optimizer passes.
    fn assert_optimization_preserves_values(
        planner: &Planner,
        batch: &RecordBatch,
        original: Expr,
    ) -> Expr {
        let evaluate = |expr: &Expr| {
            planner
                .create_physical_expr(expr)
                .unwrap()
                .evaluate(batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };
        let expected = evaluate(&original);
        let optimized = planner.optimize_expr(original.clone()).unwrap();
        let twice = planner.optimize_expr(optimized.clone()).unwrap();
        for actual in [&optimized, &twice] {
            assert_eq!(
                evaluate(actual).as_ref(),
                expected.as_ref(),
                "{original:?} => {actual:?}"
            );
        }
        optimized
    }

    #[rstest]
    #[case::disjoint_in("i IN (1,2) AND i IN (3,4)")]
    #[case::disjoint_not_in("i NOT IN (1,2) OR i NOT IN (3,4)")]
    #[case::excluded("i IN (1,2) AND i NOT IN (2,1,3)")]
    #[case::excluded_reversed("i NOT IN (2,1,3) AND i IN (1,2)")]
    #[case::overlapping("i IN (1,2,3) AND i IN (2,3,4)")]
    #[case::three_lists("i IN (1,2) AND i IN (2,3) AND i IN (3,4)")]
    #[case::constant_between("i IN (1,2) AND TRUE AND i IN (3,4)")]
    #[case::constant_comparison("i IN (1,2) AND (1 = 1 AND i IN (3,4))")]
    #[case::negated_region("NOT (i NOT IN (1,2) OR i IN (1,2,3))")]
    #[case::string("s NOT IN ('a','b') OR s NOT IN ('c','d')")]
    #[case::float("f NOT IN (1.0,2.0) OR f NOT IN (3.0,4.0)")]
    #[case::computed("i + 1 IN (1,2) AND i + 1 IN (3,4)")]
    #[case::null_item("s IN ('a',NULL) AND s IN ('a','b','c')")]
    #[case::null_item_negated("s NOT IN ('a',NULL) OR s NOT IN ('a','b','c')")]
    #[case::column_items("i IN (j,100) AND i IN (k,200)")]
    #[case::column_items_excluded("i IN (j,100) AND i NOT IN (k,200)")]
    #[case::column_items_negated("i NOT IN (j,100) OR i NOT IN (k,200)")]
    fn test_adjacent_memberships_preserve_values(#[case] filter: &str) {
        let batch = arrow_array::record_batch!(
            ("i", Int64, [Some(1), Some(2), Some(3), Some(9), None]),
            ("j", Int64, [Some(1), Some(7), Some(3), None, Some(1)]),
            ("k", Int64, [Some(1), Some(2), Some(8), Some(9), None]),
            (
                "s",
                Utf8,
                [Some("a"), Some("c"), Some("z"), Some("b"), None]
            ),
            (
                "f",
                Float64,
                [Some(1.0), Some(3.0), Some(9.0), Some(2.0), None]
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner.parse_filter(filter).unwrap();
        for original in [expr.clone(), !expr.clone(), expr.is_null()] {
            assert_optimization_preserves_values(&planner, &batch, original);
        }
    }

    #[rstest]
    #[case::equal_true("({}) = TRUE")]
    #[case::equal_false("({}) = FALSE")]
    #[case::not_equal_false("({}) <> FALSE")]
    #[case::is_not_distinct_true("({}) IS NOT DISTINCT FROM TRUE")]
    #[case::in_true("({}) IN (TRUE)")]
    #[case::cast("CAST(({}) AS BOOLEAN)")]
    #[case::is_true("({}) IS TRUE")]
    fn test_wrapped_adjacent_memberships_preserve_values(#[case] wrapper: &str) {
        let batch = arrow_array::record_batch!(
            ("i", Int64, [Some(1), Some(2), Some(3), Some(9), None]),
            ("j", Int64, [Some(1), Some(7), Some(3), None, Some(1)]),
            ("k", Int64, [Some(1), Some(2), Some(8), Some(9), None])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        for membership in [
            "i IN (1,2) AND i IN (3,4)",
            "i NOT IN (1,2) OR i NOT IN (3,4)",
            "i IN (j,100) AND i IN (k,200)",
        ] {
            let expr = planner
                .parse_filter(&wrapper.replace("{}", membership))
                .unwrap();
            for original in [expr.clone(), !expr.clone(), expr.is_null()] {
                assert_optimization_preserves_values(&planner, &batch, original);
            }
        }
    }

    #[rstest]
    #[case::equal_true("({}) = TRUE")]
    #[case::equal_false("({}) = FALSE")]
    #[case::not_equal_false("({}) <> FALSE")]
    #[case::greater_false("({}) > FALSE")]
    #[case::less_true("({}) < TRUE")]
    #[case::is_distinct_false("({}) IS DISTINCT FROM FALSE")]
    #[case::is_not_distinct_true("({}) IS NOT DISTINCT FROM TRUE")]
    #[case::in_true("({}) IN (TRUE)")]
    #[case::reverse_in_true("TRUE IN ({})")]
    #[case::not_in_false("({}) NOT IN (FALSE)")]
    #[case::or_false("({}) OR FALSE")]
    #[case::and_true("({}) AND TRUE")]
    #[case::cast("CAST(({}) AS BOOLEAN)")]
    #[case::try_cast("TRY_CAST(({}) AS BOOLEAN)")]
    #[case::is_true("({}) IS TRUE")]
    #[case::is_not_true("({}) IS NOT TRUE")]
    #[case::is_not_false("({}) IS NOT FALSE")]
    fn test_wrapped_memberships_preserve_separators(#[case] wrapper: &str) {
        let values = [Some("a"), Some("outside"), None];
        let batch = arrow_array::record_batch!(
            (
                "s",
                Utf8,
                values
                    .iter()
                    .flat_map(|s| values.iter().map(move |_| *s))
                    .collect::<Vec<_>>()
            ),
            (
                "t",
                Utf8,
                values
                    .iter()
                    .flat_map(|_| values.iter().copied())
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        for membership in [
            "s IN ('a','b','c','d')",
            "s NOT IN ('a','b','c','d')",
            "s IN ('a',NULL)",
        ] {
            let wrapped = wrapper.replace("{}", membership);
            for operator in ["AND", "OR"] {
                let sql = format!(
                    "((s IN ('a','b','c','d') {operator} t = 'a') {operator} ({wrapped})) {operator} t = 'a'"
                );
                let expr = planner.parse_filter(&sql).unwrap();
                for original in [expr.clone(), !expr.clone(), expr.is_false()] {
                    assert_optimization_preserves_values(&planner, &batch, original);
                }
            }
        }
    }

    #[rstest]
    #[case::array_has("array_has(['x','y','z','w'], s)")]
    #[case::array_has_eq_true("(array_has(['x','y','z','w'], s)) = TRUE")]
    #[case::like_union("s LIKE 'x' OR s LIKE 'y'")]
    #[case::or_false_boundary("s NOT IN ('a','b','c','d') OR FALSE")]
    #[case::or_false_nullable_list("s NOT IN ('a', NULL) OR FALSE")]
    #[case::absorbed_boundary(
        "s NOT IN ('a','b','c','d') OR (s NOT IN ('a','b','c','d') AND t = 'x')"
    )]
    #[case::range_equality_boundary(
        "(s >= 'x' AND s <= 'x') OR (s >= 'y' AND s <= 'y') OR (s >= 'z' AND s <= 'z') OR (s >= 'w' AND s <= 'w')"
    )]
    #[case::cast_column("CAST(s AS STRING) NOT IN ('a','b','c','d')")]
    #[case::concat_identity("concat(s, '') NOT IN ('a','b','c','d')")]
    fn test_hidden_memberships_preserve_separators(#[case] hidden: &str) {
        let values = [Some("a"), Some("x"), Some("outside"), None];
        let batch = arrow_array::record_batch!(
            (
                "s",
                Utf8,
                values
                    .iter()
                    .flat_map(|s| values.iter().map(move |_| *s))
                    .collect::<Vec<_>>()
            ),
            (
                "t",
                Utf8,
                values
                    .iter()
                    .flat_map(|_| values.iter().copied())
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        for sql in [
            format!("((s IN ('a','b','c','d') AND t='a') AND ({hidden})) AND t='a'"),
            format!("(((s IN ('a','b','c','d') OR FALSE) AND t='a') AND ({hidden})) AND t='a'"),
            format!("((s NOT IN ('a','b') OR t='a') OR (({hidden}) AND TRUE)) OR t='a'"),
        ] {
            let expr = planner.parse_filter(&sql).unwrap();
            for original in [expr.clone(), !expr.clone(), expr.is_false()] {
                assert_optimization_preserves_values(&planner, &batch, original);
            }
        }
    }

    #[rstest]
    #[case::separated(
        "s IN ('a','b','c','d') AND i = 1 AND s IN ('b','c')",
        "i = 1 AND s IN ('b','c')"
    )]
    #[case::reversed(
        "s IN ('b','c') AND i = 1 AND s IN ('a','b','c','d')",
        "i = 1 AND s IN ('b','c')"
    )]
    #[case::duplicate(
        "s IN ('a','b','b') AND i = 1 AND s IN ('b','a')",
        "i = 1 AND s IN ('a','b')"
    )]
    #[case::nullable(
        "s IN ('a','b',NULL) AND i = 1 AND s IN ('b',NULL)",
        "s IN ('a','b',NULL) AND i = 1 AND s IN ('b',NULL)"
    )]
    #[case::disjoint(
        "s IN ('a','b') AND i = 1 AND s IN ('c','d')",
        "s IN ('a','b') AND i = 1 AND s IN ('c','d')"
    )]
    #[case::or_boundary(
        "s IN ('a','b','c') AND (i = 1 OR s IN ('a','b'))",
        "s IN ('a','b','c') AND (i = 1 OR s IN ('a','b'))"
    )]
    #[case::not_in(
        "s NOT IN ('a','b','c') AND i = 1 AND s IN ('a','b')",
        "s NOT IN ('a','b','c') AND i = 1 AND s IN ('a','b')"
    )]
    #[case::intersection("s IN ('a','b') AND i = 1 AND s IN ('b','c')", "i = 1 AND s = 'b'")]
    #[case::difference(
        "s IN ('a','b','c') AND i = 1 AND s NOT IN ('b','d')",
        "i = 1 AND s IN ('a','c')"
    )]
    #[case::negative_union(
        "s NOT IN ('a','b') AND i = 1 AND s NOT IN ('b','c')",
        "i = 1 AND s NOT IN ('a','b','c')"
    )]
    #[case::three_memberships(
        "s IN ('a','b','c','d') AND i = 1 AND s IN ('b','c','d') AND s NOT IN ('c','d')",
        "i = 1 AND s = 'b'"
    )]
    #[case::equality("s = 'b' AND i = 1 AND s IN ('a','b','c')", "i = 1 AND s = 'b'")]
    #[case::reversed_equality("'b' = s AND i = 1 AND s IN ('a','b','c')", "i = 1 AND s = 'b'")]
    #[case::inequality(
        "s IN ('a','b','c') AND i = 1 AND s <> 'b'",
        "i = 1 AND s IN ('a','c')"
    )]
    #[case::folded_literal(
        "s IN (concat('a', ''),'b','c') AND i = 1 AND s IN ('b','c')",
        "i = 1 AND s IN ('b','c')"
    )]
    #[case::right_nested(
        "s IN ('a','b','c') AND (i = 1 AND s IN ('b','c'))",
        "i = 1 AND s IN ('b','c')"
    )]
    #[case::separated_or(
        "s IN ('a','b') OR i = 1 OR s IN ('b','c')",
        "i = 1 OR s IN ('a','b','c')"
    )]
    #[case::coerced_integer("i IN (1,2,3) AND s = 'b' AND i IN (1,2)", "s = 'b' AND i IN (1,2)")]
    #[case::two_columns(
        "i IN (1,2,3) AND s IN ('a','b','c') AND i IN (1,2) AND s = 'b'",
        "i IN (1,2) AND s = 'b'"
    )]
    #[case::positive_union("s IN ('a','b') OR s IN ('b','c')", "s IN ('a','b','c')")]
    #[case::boundary_becomes_same_operator(
        "(s NOT IN ('a','b','c') OR s NOT IN ('a','b','d')) AND i IN (1,2,3) AND i IN (1,2)",
        "s NOT IN ('a','b') AND i IN (1,2)"
    )]
    #[case::nested_not(
        "i = 1 AND NOT (s IN ('a','b','c') AND i = 2 AND s IN ('b','c'))",
        "i = 1 AND NOT (i = 2 AND s IN ('b','c'))"
    )]
    #[case::not_boolean(
        "s IN ('a','b','c') AND NOT b AND s IN ('b','c')",
        "NOT b AND s IN ('b','c')"
    )]
    #[case::not_greater_than(
        "s IN ('a','b','c') AND NOT (i > 100) AND s IN ('b')",
        "NOT (i > 100) AND s = 'b'"
    )]
    #[case::not_less_equal(
        "s IN ('a','b','c') AND NOT (i <= 0) AND s IN ('b')",
        "NOT (i <= 0) AND s = 'b'"
    )]
    #[case::not_reversed_comparison(
        "s IN ('a','b','c') AND NOT (100 < i) AND s IN ('b')",
        "NOT (100 < i) AND s = 'b'"
    )]
    #[case::not_double_comparison(
        "s IN ('a','b','c') AND NOT NOT (i >= 0) AND s IN ('b')",
        "i >= 0 AND s = 'b'"
    )]
    #[case::not_is_null(
        "s IN ('a','b','c') AND NOT (i IS NULL) AND s IN ('b','c')",
        "NOT (i IS NULL) AND s IN ('b','c')"
    )]
    #[case::independent_float(
        "s IN ('a','b','c') AND f IN (1.0,2.0) AND s IN ('b','c')",
        "f IN (1.0,2.0) AND s IN ('b','c')"
    )]
    #[case::independent_computed_membership(
        "s IN ('a','b','c') AND lower(s) IN ('b') AND s IN ('b','c')",
        "lower(s) IN ('b') AND s IN ('b','c')"
    )]
    #[case::column_comparison(
        "s IN ('a','b','c') AND i = j AND s IN ('b','c')",
        "i = j AND s IN ('b','c')"
    )]
    fn test_simplify_membership_regions(#[case] filter: &str, #[case] expected: &str) {
        let batch = arrow_array::record_batch!(
            (
                "s",
                Utf8,
                [Some("a"), Some("b"), Some("c"), Some("d"), None, None]
            ),
            ("i", Int64, [Some(1), Some(1), Some(0), None, Some(1), None]),
            ("j", Int64, [Some(1), Some(2), Some(0), None, None, Some(1)]),
            (
                "b",
                Boolean,
                [Some(true), Some(false), None, Some(false), None, Some(true)]
            ),
            (
                "f",
                Float64,
                [
                    Some(1.0),
                    Some(2.0),
                    Some(f64::NAN),
                    Some(-0.0),
                    None,
                    Some(0.0)
                ]
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let original = planner.parse_filter(filter).unwrap();
        let optimized = assert_optimization_preserves_values(&planner, &batch, original);
        let expected = planner
            .optimize_expr(planner.parse_filter(expected).unwrap())
            .unwrap();
        assert_eq!(optimized, expected);
    }

    #[rstest]
    #[case::equal(
        "CAST(price AS INT) = 5",
        [Some(true), Some(true), Some(false), Some(false), None]
    )]
    #[case::not_equal(
        "CAST(price AS INT) != 5",
        [Some(false), Some(false), Some(true), Some(true), None]
    )]
    #[case::less(
        "CAST(price AS INT) < 0",
        [Some(false), Some(false), Some(false), Some(false), None]
    )]
    #[case::greater(
        "CAST(price AS INT) > 5",
        [Some(false), Some(false), Some(true), Some(false), None]
    )]
    #[case::reversed(
        "5 = CAST(price AS INT)",
        [Some(true), Some(true), Some(false), Some(false), None]
    )]
    #[case::distinct(
        "CAST(price AS INT) IS DISTINCT FROM 5",
        [Some(false), Some(false), Some(true), Some(true), Some(true)]
    )]
    #[case::in_list(
        "CAST(price AS INT) IN (5, 9)",
        [Some(true), Some(true), Some(false), Some(false), None]
    )]
    #[case::not_in_list(
        "CAST(price AS INT) NOT IN (5, 9)",
        [Some(false), Some(false), Some(true), Some(true), None]
    )]
    #[case::between(
        "CAST(price AS INT) BETWEEN 5 AND 5",
        [Some(true), Some(true), Some(false), Some(false), None]
    )]
    #[case::smaller_scale(
        "CAST(price AS DECIMAL(10, 0)) = 5",
        [Some(true), Some(true), Some(false), Some(false), None]
    )]
    #[case::two_casts(
        "CAST(price AS INT) = 5 AND CAST(price AS INT) != 6",
        [Some(true), Some(true), Some(false), Some(false), None]
    )]
    #[case::in_case(
        "CASE WHEN price > 0 THEN CAST(price AS INT) = 5 ELSE FALSE END",
        [Some(true), Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::try_equal(
        "TRY_CAST(big AS INT) = 5",
        [Some(true), None, Some(false), Some(false), None]
    )]
    #[case::try_not_equal(
        "TRY_CAST(big AS INT) != 5",
        [Some(false), None, Some(true), Some(true), None]
    )]
    #[case::try_not_in_list(
        "TRY_CAST(big AS INT) NOT IN (5, 9)",
        [Some(false), None, Some(true), Some(true), None]
    )]
    fn test_value_changing_casts_preserve_values(
        #[case] filter: &str,
        #[case] expected: [Option<bool>; 5],
    ) {
        // As INT these are 5, 5, 6, 0 and NULL.
        let price = Decimal128Array::from(vec![Some(530), Some(500), Some(675), Some(-40), None])
            .with_precision_and_scale(10, 2)
            .unwrap();
        // The second value does not fit an INT, so TRY_CAST makes it NULL.
        let big = Int64Array::from(vec![Some(5), Some(3_000_000_000), Some(-7), Some(0), None]);
        let batch = RecordBatch::try_from_iter_with_nullable([
            ("price", Arc::new(price) as ArrayRef, true),
            ("big", Arc::new(big) as ArrayRef, true),
        ])
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner.parse_filter(filter).unwrap();
        for (expr, expected) in [
            (expr.clone(), expected),
            (
                !expr.clone(),
                expected.map(|value| value.map(|value| !value)),
            ),
            (expr.is_null(), expected.map(|value| Some(value.is_none()))),
        ] {
            let optimized = planner.optimize_expr(expr).unwrap();
            let result = planner
                .create_physical_expr(&optimized)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(
                result.as_ref(),
                &BooleanArray::from(expected.to_vec()),
                "{optimized}"
            );
        }
    }

    #[rstest]
    #[case::wider("CAST(i AS BIGINT) = 5")]
    #[case::try_wider("TRY_CAST(i AS BIGINT) = 5")]
    fn test_value_preserving_casts_are_unwrapped(#[case] filter: &str) {
        let batch = arrow_array::record_batch!(("i", Int32, [5]), ("big", Int64, [5])).unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_filter(filter).unwrap())
            .unwrap();
        // A cast left on the column would hide it from a scalar index.
        assert!(!expr.to_string().contains("CAST"), "{expr}");
    }

    #[rstest]
    #[case::not_equal("CAST(big AS INT) != 5")]
    #[case::not_in_list("CAST(big AS INT) NOT IN (5, 9)")]
    #[case::fewer_digits("CAST(price AS DECIMAL(5, 2)) != 5")]
    fn test_overflowing_casts_still_fail(#[case] filter: &str) {
        // Each column holds one value that does not fit the cast type.
        let price = Decimal128Array::from(vec![530, 1_234_567])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let big = Int64Array::from(vec![5, 3_000_000_000]);
        let batch = RecordBatch::try_from_iter([
            ("price", Arc::new(price) as ArrayRef),
            ("big", Arc::new(big) as ArrayRef),
        ])
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner.parse_filter(filter).unwrap();
        let evaluate = |expr: &Expr| planner.create_physical_expr(expr).unwrap().evaluate(&batch);
        // The unsimplified filter, only coerced so that it can be planned.
        let schema = Arc::new(DFSchema::try_from(batch.schema().as_ref().clone()).unwrap());
        let coerced = ExprSimplifier::new(
            SimplifyContext::builder()
                .with_schema(schema.clone())
                .build(),
        )
        .coerce(expr.clone(), &schema)
        .unwrap();
        assert!(evaluate(&coerced).is_err());
        let optimized = planner.optimize_expr(expr).unwrap();
        let result = evaluate(&optimized);
        assert!(result.is_err(), "{optimized}: {result:?}");
    }

    #[test]
    fn test_temporal_value_changing_casts_preserve_semantics() {
        use arrow_array::{Date64Array, TimestampSecondArray};

        // 1. TRY_CAST widening Timestamp(Second) -> Timestamp(Nanosecond) overflows
        //    3000-01-01 into NULL instead of matching `>=` / `!=` / `IN`.
        let ts_batch = RecordBatch::try_from_iter_with_nullable([(
            "ts",
            Arc::new(TimestampSecondArray::from(vec![
                Some(1_704_067_200),  // 2024-01-01 00:00:00
                Some(32_503_680_000), // 3000-01-01 00:00:00 (overflows i64 nanos)
                None,
            ])) as ArrayRef,
            true,
        )])
        .unwrap();
        let ts_planner = Planner::new(ts_batch.schema());
        for (filter, expected) in [
            (
                "TRY_CAST(ts AS TIMESTAMP(9)) >= TIMESTAMP '2024-01-01 00:00:00.5'",
                vec![Some(false), None, None],
            ),
            (
                "TRY_CAST(ts AS TIMESTAMP(9)) >= TIMESTAMP '2024-01-01 00:00:00'",
                vec![Some(true), None, None],
            ),
            (
                "TRY_CAST(ts AS TIMESTAMP(9)) != TIMESTAMP '2024-01-01 00:00:00'",
                vec![Some(false), None, None],
            ),
            (
                "TRY_CAST(ts AS TIMESTAMP(9)) IS NULL",
                vec![Some(false), Some(true), Some(true)],
            ),
            (
                "arrow_try_cast(ts, 'Timestamp(Nanosecond, None)') >= TIMESTAMP '2024-01-01 00:00:00.5'",
                vec![Some(false), None, None],
            ),
        ] {
            let expr = ts_planner.parse_filter(filter).unwrap();
            let optimized = ts_planner.optimize_expr(expr).unwrap();
            let result = ts_planner
                .create_physical_expr(&optimized)
                .unwrap()
                .evaluate(&ts_batch)
                .unwrap()
                .into_array(ts_batch.num_rows())
                .unwrap();
            assert_eq!(
                result.as_ref(),
                &BooleanArray::from(expected),
                "{filter} -> {optimized}"
            );
            // Fixed point check (scan optimizes twice).
            assert_eq!(
                ts_planner.optimize_expr(optimized.clone()).unwrap(),
                optimized
            );
        }

        // 2. Zoneless Timestamp(Second) compared with a non-UTC (+05:00) timestamp
        //    must keep the timezone-adjusting cast (both same unit and finer unit).
        let tz_batch = RecordBatch::try_from_iter_with_nullable([(
            "ts",
            Arc::new(TimestampSecondArray::from(vec![
                Some(1_704_067_200), // 2024-01-01 00:00:00 -> 2023-12-31 19:00:00Z in +05:00
                Some(1_704_049_200), // 2023-12-31 19:00:00 -> 2023-12-31 14:00:00Z in +05:00
                None,
            ])) as ArrayRef,
            true,
        )])
        .unwrap();
        let tz_planner = Planner::new(tz_batch.schema());
        for (rhs, expected) in [
            (
                ScalarValue::TimestampSecond(Some(1_704_049_200), Some("+05:00".into())),
                vec![Some(true), Some(false), None],
            ),
            (
                ScalarValue::TimestampMicrosecond(
                    Some(1_704_049_200_500_000),
                    Some("+05:00".into()),
                ),
                vec![Some(false), Some(false), None],
            ),
        ] {
            let expr = col("ts").eq(lit(rhs.clone()));
            let optimized = tz_planner.optimize_expr(expr).unwrap();
            let result = tz_planner
                .create_physical_expr(&optimized)
                .unwrap()
                .evaluate(&tz_batch)
                .unwrap()
                .into_array(tz_batch.num_rows())
                .unwrap();
            assert_eq!(
                result.as_ref(),
                &BooleanArray::from(expected),
                "ts = {rhs:?} -> {optimized}"
            );
        }

        // 3. Narrowing temporal <-> numeric casts (Date64 -> INT, Timestamp -> INT,
        //    Int64 -> Date32) must preserve NULL on overflow for TRY_CAST and fail for CAST.
        let narrow_batch = RecordBatch::try_from_iter_with_nullable([
            (
                "d64",
                Arc::new(Date64Array::from(vec![
                    Some(5),
                    Some(1_704_067_200_000), // > i32::MAX
                    None,
                ])) as ArrayRef,
                true,
            ),
            (
                "ts",
                Arc::new(TimestampSecondArray::from(vec![
                    Some(5),
                    Some(2_524_608_000), // 2050-01-01 > i32::MAX
                    None,
                ])) as ArrayRef,
                true,
            ),
            (
                "big",
                Arc::new(Int64Array::from(vec![
                    Some(5),
                    Some(3_000_000_000), // > i32::MAX
                    None,
                ])) as ArrayRef,
                true,
            ),
        ])
        .unwrap();
        let narrow_planner = Planner::new(narrow_batch.schema());
        for (filter, expected) in [
            ("TRY_CAST(d64 AS INT) != 5", vec![Some(false), None, None]),
            ("TRY_CAST(ts AS INT) != 5", vec![Some(false), None, None]),
            (
                "arrow_try_cast(big, 'Date32') != DATE '1970-01-06'",
                vec![Some(false), None, None],
            ),
        ] {
            let expr = narrow_planner.parse_filter(filter).unwrap();
            let optimized = narrow_planner.optimize_expr(expr).unwrap();
            let result = narrow_planner
                .create_physical_expr(&optimized)
                .unwrap()
                .evaluate(&narrow_batch)
                .unwrap()
                .into_array(narrow_batch.num_rows())
                .unwrap();
            assert_eq!(
                result.as_ref(),
                &BooleanArray::from(expected),
                "{filter} -> {optimized}"
            );
        }
        for failing_filter in ["CAST(d64 AS INT) != 5", "CAST(ts AS INT) != 5"] {
            let expr = narrow_planner.parse_filter(failing_filter).unwrap();
            let optimized = narrow_planner.optimize_expr(expr).unwrap();
            let res = narrow_planner
                .create_physical_expr(&optimized)
                .unwrap()
                .evaluate(&narrow_batch);
            assert!(res.is_err(), "{failing_filter} -> {optimized}: {res:?}");
        }

        // 4. Lossless Timestamp -> Int64 cast is still unwrapped for index pushdown.
        let lossless = narrow_planner
            .optimize_expr(
                narrow_planner
                    .parse_filter("CAST(ts AS BIGINT) = 5")
                    .unwrap(),
            )
            .unwrap();
        assert!(
            !lossless.to_string().contains("CAST"),
            "expected lossless CAST(ts AS BIGINT) to unwrap, got {lossless}"
        );
    }

    #[rstest]
    #[case::equal_casts(false)]
    #[case::equal_try_casts(true)]
    fn test_repeated_volatile_casts_are_evaluated_separately(#[case] is_try: bool) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Returns 5 and 6 in turn, so two calls never agree.
        let calls = Arc::new(AtomicUsize::new(0));
        let udf_calls = calls.clone();
        let alternating = datafusion::logical_expr::create_udf(
            "alternating",
            vec![DataType::Int32],
            DataType::Int64,
            Volatility::Volatile,
            Arc::new(move |_| {
                let call = udf_calls.fetch_add(1, Ordering::SeqCst) as i64;
                Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(
                    5 + call % 2,
                ))))
            }),
        );
        let input = Box::new(alternating.call(vec![col("id")]));
        let cast = if is_try {
            Expr::TryCast(datafusion::logical_expr::TryCast::new(
                input,
                DataType::Int32,
            ))
        } else {
            Expr::Cast(datafusion::logical_expr::Cast::new(input, DataType::Int32))
        };
        let batch = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let planner = Planner::new(batch.schema());
        let evaluate = |expr: &Expr| {
            calls.store(0, Ordering::SeqCst);
            planner
                .create_physical_expr(expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };
        for expr in [
            cast.clone().eq(cast.clone()),
            cast.clone()
                .eq(cast.clone())
                .and(cast.clone().eq(lit(5i32))),
            cast.clone().eq(lit(5i32)).and(cast.not_eq(lit(5i32))),
        ] {
            let expected = evaluate(&expr);
            let optimized = planner.optimize_expr(expr).unwrap();
            assert_eq!(
                evaluate(&optimized).as_ref(),
                expected.as_ref(),
                "{optimized}"
            );
        }
    }

    /// A narrowing cast compared with a list that holds a column must not be
    /// merged with a list built from `=` comparisons of the same cast: lists
    /// are intersected by comparing items as expressions, so `peer` never
    /// matched `1` even in rows where `peer = 1`.
    #[rstest]
    #[case::or_of_equalities(
        "(CAST(big AS INT) IN (peer, CAST(3 AS INT)) AND (CAST(big AS INT) = CAST(1 AS INT) \
         OR CAST(big AS INT) = CAST(2 AS INT))) IS FALSE"
    )]
    #[case::two_lists("CAST(big AS INT) IN (peer, 3) AND CAST(big AS INT) IN (1, 2)")]
    #[case::try_cast(
        "(TRY_CAST(big AS INT) IN (peer, 3) AND (TRY_CAST(big AS INT) = 1 \
         OR TRY_CAST(big AS INT) = 2)) IS FALSE"
    )]
    fn test_value_changing_cast_memberships_keep_column_items(#[case] filter: &str) {
        let batch = RecordBatch::try_from_iter_with_nullable([
            (
                "big",
                Arc::new(Int64Array::from(vec![
                    Some(1),
                    Some(1),
                    Some(3),
                    Some(2),
                    None,
                ])) as ArrayRef,
                true,
            ),
            (
                "peer",
                Arc::new(Int32Array::from(vec![
                    Some(1),
                    Some(2),
                    Some(1),
                    Some(2),
                    Some(1),
                ])) as ArrayRef,
                true,
            ),
        ])
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner.parse_filter(filter).unwrap();
        let evaluate = |expr: &Expr| {
            planner
                .create_physical_expr(expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };
        // The unsimplified filter, only coerced so that it can be planned.
        let schema = Arc::new(DFSchema::try_from(batch.schema().as_ref().clone()).unwrap());
        let coerced = ExprSimplifier::new(
            SimplifyContext::builder()
                .with_schema(schema.clone())
                .build(),
        )
        .coerce(expr.clone(), &schema)
        .unwrap();
        for (expr, coerced) in [
            (expr.clone(), coerced.clone()),
            (!expr.clone(), !coerced.clone()),
            (expr.is_null(), coerced.is_null()),
        ] {
            let optimized = planner.optimize_expr(expr).unwrap();
            assert_eq!(
                evaluate(&optimized).as_ref(),
                evaluate(&coerced).as_ref(),
                "{optimized}"
            );
        }
    }

    #[test]
    fn test_many_same_column_memberships() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        let planner = Planner::new(schema);
        // An odd count also exercises unpaired terms while building each level.
        let mut level: Vec<_> = (0..1025)
            .map(|i| {
                col("s").in_list(
                    vec![lit("a"), lit("b"), lit("c"), lit(format!("v{i}"))],
                    false,
                )
            })
            .collect();
        while level.len() > 1 {
            level = level
                .chunks(2)
                .map(|pair| match pair {
                    [left, right] => left.clone().and(right.clone()),
                    [only] => only.clone(),
                    _ => unreachable!(),
                })
                .collect();
        }
        let optimized = planner.optimize_expr(level.pop().unwrap()).unwrap();
        let expected = planner
            .optimize_expr(col("s").in_list(vec![lit("a"), lit("b"), lit("c")], false))
            .unwrap();
        assert_eq!(optimized, expected);
    }

    #[derive(Clone, Copy, Debug)]
    enum MembershipSet {
        A,
        B,
        AB,
        Null,
        ANull,
        BNull,
        ABNull,
        Abc,
    }

    impl MembershipSet {
        fn expression(self, column: &str, negated: bool) -> Expr {
            let values: &[Option<&str>] = match self {
                Self::A => &[Some("a")],
                Self::B => &[Some("b")],
                Self::AB => &[Some("a"), Some("b")],
                Self::Null => &[None],
                Self::ANull => &[Some("a"), None],
                Self::BNull => &[Some("b"), None],
                Self::ABNull => &[Some("a"), Some("b"), None],
                Self::Abc => &[Some("a"), Some("b"), Some("c")],
            };
            col(column).in_list(
                values
                    .iter()
                    .map(|v| lit(ScalarValue::Utf8(v.map(str::to_owned))))
                    .collect(),
                negated,
            )
        }
    }

    #[rstest]
    #[case::all_positive([false, false, false, false])]
    #[case::first_s_negative([true, false, false, false])]
    #[case::first_t_negative([false, true, false, false])]
    #[case::first_pair_negative([true, true, false, false])]
    #[case::second_s_negative([false, false, true, false])]
    #[case::both_s_negative([true, false, true, false])]
    #[case::middle_pair_negative([false, true, true, false])]
    #[case::first_three_negative([true, true, true, false])]
    #[case::second_t_negative([false, false, false, true])]
    #[case::outer_pair_negative([true, false, false, true])]
    #[case::both_t_negative([false, true, false, true])]
    #[case::only_second_s_positive([true, true, false, true])]
    #[case::last_pair_negative([false, false, true, true])]
    #[case::only_first_t_positive([true, false, true, true])]
    #[case::last_three_negative([false, true, true, true])]
    #[case::all_negative([true, true, true, true])]
    fn test_interleaved_membership_groups(
        #[case] negated: [bool; 4],
        #[values(Operator::And, Operator::Or)] operator: Operator,
        #[values(
            MembershipSet::A,
            MembershipSet::B,
            MembershipSet::ANull,
            MembershipSet::Abc
        )]
        first_set: MembershipSet,
    ) {
        let values = [Some("a"), Some("b"), Some("c"), Some("outside"), None];
        let batch = arrow_array::record_batch!(
            (
                "s",
                Utf8,
                values
                    .iter()
                    .flat_map(|s| values.iter().map(move |_| *s))
                    .collect::<Vec<_>>()
            ),
            (
                "t",
                Utf8,
                values
                    .iter()
                    .flat_map(|_| values.iter().copied())
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let join = |left: Expr, right: Expr| {
            Expr::BinaryExpr(BinaryExpr::new(Box::new(left), operator, Box::new(right)))
        };
        for second_set in [MembershipSet::A, MembershipSet::B, MembershipSet::AB] {
            for third_set in [
                MembershipSet::A,
                MembershipSet::B,
                MembershipSet::AB,
                MembershipSet::Null,
                MembershipSet::ANull,
                MembershipSet::BNull,
                MembershipSet::ABNull,
                MembershipSet::Abc,
            ] {
                let a = first_set.expression("s", negated[0]);
                let b = second_set.expression("t", negated[1]);
                let c = third_set.expression("s", negated[2]);
                // These single-group cases do not depend on the fourth term.
                for original in [
                    join(join(a.clone(), b.clone()), c.clone()),
                    join(c.clone(), join(b.clone(), a.clone())),
                ] {
                    for original in [original.clone(), !original] {
                        assert_optimization_preserves_values(&planner, &batch, original);
                    }
                }
                for fourth_set in [MembershipSet::A, MembershipSet::B, MembershipSet::AB] {
                    let d = fourth_set.expression("t", negated[3]);
                    // All five parenthesizations of four interleaved terms.
                    for original in [
                        join(join(join(a.clone(), b.clone()), c.clone()), d.clone()),
                        join(join(a.clone(), join(b.clone(), c.clone())), d.clone()),
                        join(a.clone(), join(join(b.clone(), c.clone()), d.clone())),
                        join(a.clone(), join(b.clone(), join(c.clone(), d.clone()))),
                        join(join(a.clone(), b.clone()), join(c.clone(), d)),
                    ] {
                        for original in [original.clone(), !original] {
                            assert_optimization_preserves_values(&planner, &batch, original);
                        }
                    }
                }
            }
        }
    }

    #[rstest]
    #[case::in_list("s IN ('a')")]
    #[case::equal("s = 'a'")]
    #[case::not_equal("s <> 'a'")]
    #[case::not_in("NOT (s IN ('a'))")]
    #[case::not_equal_expr("NOT (s = 'a')")]
    #[case::not_not_equal("NOT (s <> 'a')")]
    fn test_membership_syntax_variants(#[case] left_sql: &str) {
        let values = [Some("a"), Some("b"), None];
        let batch = arrow_array::record_batch!(
            (
                "s",
                Utf8,
                values
                    .iter()
                    .flat_map(|s| values.iter().map(move |_| *s))
                    .collect::<Vec<_>>()
            ),
            (
                "t",
                Utf8,
                values
                    .iter()
                    .flat_map(|_| values.iter().copied())
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let left = planner.parse_filter(left_sql).unwrap();
        for right_sql in [
            "t IN ('a')",
            "t = 'a'",
            "t <> 'a'",
            "NOT (t IN ('a'))",
            "NOT (t = 'a')",
            "NOT (t <> 'a')",
        ] {
            let right = planner.parse_filter(right_sql).unwrap();
            for expr in [
                left.clone()
                    .and(right.clone())
                    .and(left.clone())
                    .and(right.clone()),
                left.clone()
                    .and(right.clone().and(left.clone()))
                    .and(right.clone()),
                // Explicit NOT also covers the nullable contradiction regression.
                left.clone()
                    .and(right.clone())
                    .and(Expr::Not(Box::new(left.clone())))
                    .and(right),
            ] {
                for original in [expr.clone(), !expr] {
                    assert_optimization_preserves_values(&planner, &batch, original);
                }
            }
        }
    }

    #[rstest]
    #[case::float("f IN (1.0,2.0)", "f NOT IN (1.0,2.0)")]
    #[case::computed("lower(s) IN ('a','b')", "lower(s) NOT IN ('a','b')")]
    #[case::nullable("s IN ('a',NULL)", "s NOT IN ('a',NULL)")]
    fn test_ineligible_memberships_keep_separators(#[case] left: &str, #[case] right: &str) {
        let batch = arrow_array::record_batch!(
            (
                "s",
                Utf8,
                [Some("a"), Some("b"), None, Some("C"), Some("a"), None]
            ),
            (
                "t",
                Utf8,
                [Some("a"), Some("b"), Some("a"), None, Some("a"), None]
            ),
            (
                "f",
                Float64,
                [
                    Some(1.0),
                    Some(2.0),
                    None,
                    Some(-0.0),
                    Some(0.0),
                    Some(f64::NAN)
                ]
            )
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        for operator in ["AND", "OR"] {
            let sql =
                format!("((({left}) {operator} t = 'a') {operator} ({right})) {operator} t = 'a'");
            let original = planner.parse_filter(&sql).unwrap();
            for expr in [original.clone(), !original] {
                assert_optimization_preserves_values(&planner, &batch, expr);
            }
        }
    }

    #[rstest]
    #[case::intersection("AND", false)]
    #[case::union("OR", true)]
    fn test_membership_preserves_float_normalization(#[case] operator: &str, #[case] value: bool) {
        let batch = arrow_array::record_batch!(
            (
                "f",
                Float64,
                [
                    Some(-0.0),
                    Some(0.0),
                    Some(f64::NAN),
                    Some(-f64::NAN),
                    Some(1.0),
                    None
                ]
            ),
            ("t", Utf8, vec![Some("a"); 6])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let sql = format!(
            "((f IN (-0.0,0.0,'NaN'::DOUBLE) {operator} t = 'a') \
            {operator} f NOT IN (0.0,'NaN'::DOUBLE)) {operator} t = 'a'"
        );
        let optimized = planner
            .optimize_expr(planner.parse_filter(&sql).unwrap())
            .unwrap();
        let twice = planner.optimize_expr(optimized.clone()).unwrap();
        // Lance normalizes both zero and NaN signs; Arrow's raw physical
        // comparison is therefore not the reference for this input.
        let expected = BooleanArray::from(vec![
            Some(value),
            Some(value),
            Some(value),
            Some(value),
            Some(value),
            if value { Some(true) } else { None },
        ]);
        for expr in [optimized, twice] {
            let actual = planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(actual.as_ref(), &expected, "{expr:?}");
        }
    }

    #[test]
    fn test_parse_filter_checks_is_valid_arity() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        let planner = Planner::new(schema);

        // Zero arguments used to panic on `args[0]`; extra ones were dropped.
        for filter in ["is_valid()", "is_valid(s, s)"] {
            let err = planner.parse_filter(filter).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "expected InvalidInput for {filter}, got {err:?}"
            );
            assert!(
                err.to_string()
                    .contains("is_valid() takes exactly one argument"),
                "unexpected error for {filter}: {err}"
            );
        }
        assert_eq!(
            planner.parse_filter("is_valid(s)").unwrap(),
            col("s").is_not_null()
        );
    }

    #[test]
    fn test_parse_expr_rejects_multiple_expressions() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        let planner = Planner::new(schema);

        // A misplaced parenthesis turns `coalesce(s, 'x')` into two items;
        // keeping only the first would silently compute `coalesce(s)`.
        let err = planner.parse_expr("coalesce(s), 'x'").unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains("Expression is not valid"),
            "unexpected error: {err}"
        );
        assert!(planner.parse_expr("coalesce(s, 'x')").is_ok());
    }

    #[test]
    fn test_parse_filter_simple() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
            Field::new(
                "st",
                DataType::Struct(Fields::from(vec![
                    Field::new("x", DataType::Float32, false),
                    Field::new("y", DataType::Float32, false),
                ])),
                true,
            ),
        ]));

        let planner = Planner::new(schema.clone());

        let expected = col("i")
            .gt(lit(3_i32))
            .and(col("st").field("x").lt_eq(lit(5.0_f32)))
            .and(
                col("s")
                    .eq(lit("str-4"))
                    .or(col("s").in_list(vec![lit("str-4"), lit("str-5")], false)),
            );

        // double quotes
        let expr = planner
            .parse_filter("i > 3 AND st.x <= 5.0 AND (s == 'str-4' OR s in ('str-4', 'str-5'))")
            .unwrap();
        assert_eq!(expr, expected);

        // single quote
        let expr = planner
            .parse_filter("i > 3 AND st.x <= 5.0 AND (s = 'str-4' OR s in ('str-4', 'str-5'))")
            .unwrap();

        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..10)) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    (0..10).map(|v| format!("str-{}", v)),
                )),
                Arc::new(StructArray::from(vec![
                    (
                        Arc::new(Field::new("x", DataType::Float32, false)),
                        Arc::new(Float32Array::from_iter_values((0..10).map(|v| v as f32)))
                            as ArrayRef,
                    ),
                    (
                        Arc::new(Field::new("y", DataType::Float32, false)),
                        Arc::new(Float32Array::from_iter_values(
                            (0..10).map(|v| (v * 10) as f32),
                        )),
                    ),
                ])),
            ],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, false, true, true, false, false, false, false
            ])
        );
    }

    #[rstest]
    #[case::not_equal_to_integer_expression(
        "flag != (id > 0)",
        [false, false, true]
    )]
    #[case::equal_to_float_expression("flag = (x > 1.0)", [false, false, false])]
    #[case::expression_on_left("(id > 0) != flag", [false, false, true])]
    #[case::literal_expression("flag != (1 > 0)", [false, true, false])]
    #[case::boolean_literal("flag != TRUE", [false, true, false])]
    fn test_parse_boolean_column_compared_to_expression(
        #[case] filter: &str,
        #[case] expected: [bool; 3],
    ) {
        let batch = arrow_array::record_batch!(
            ("flag", Boolean, [true, false, true]),
            ("id", Int32, [1, 0, -1]),
            ("x", Float32, [0.5, 2.0, 1.0])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(filter).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();

        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(expected.to_vec())
        );
    }

    #[rstest]
    #[case::shift("u = (1 << 63)", [true, false, false])]
    #[case::string_concat("s = ('a' || 'b')", [true, false, false])]
    fn test_parse_comparison_to_same_type_literal_expression(
        #[case] filter: &str,
        #[case] expected: [bool; 3],
    ) {
        let batch = arrow_array::record_batch!(
            ("u", UInt64, [1_u64 << 63, 3, 0]),
            ("s", LargeUtf8, ["ab", "a", "b"])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(filter).unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();

        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(expected.to_vec())
        );
    }

    #[rstest]
    #[case::float_literal("f = n + 0.5")]
    #[case::float_literal_on_left("f = 0.5 + n")]
    #[case::float_expression_on_left("n + 0.5 = f")]
    #[case::wide_integer_literal("wide = small + 128")]
    #[case::wide_integer_literal_on_left("wide = 128 + small")]
    #[case::integer_expression_on_left("small + 128 = wide")]
    fn test_parse_comparison_to_mixed_type_expression(#[case] filter: &str) {
        let batch = arrow_array::record_batch!(
            ("f", Float64, [Some(1.5), Some(1.5), None, Some(1.5)]),
            ("n", Int64, [Some(1), Some(2), Some(1), None]),
            ("wide", Int64, [Some(129), Some(129), Some(129), None]),
            ("small", Int8, [Some(1), Some(2), None, Some(1)])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(filter).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();

        assert_eq!(
            predicates.into_array(batch.num_rows()).unwrap().as_ref(),
            &BooleanArray::from(vec![Some(true), Some(false), None, None])
        );
    }

    #[rstest]
    #[case::nullable_key(true, false)]
    #[case::nullable_ancestor(false, true)]
    fn test_plan_expression_with_nullable_primary_key(
        #[case] is_key_nullable: bool,
        #[case] is_ancestor_nullable: bool,
    ) {
        let key = Field::new("id", DataType::Utf8, is_key_nullable).with_metadata(
            std::collections::HashMap::from([(
                LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
                "true".to_string(),
            )]),
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "info",
            DataType::Struct(Fields::from(vec![key])),
            is_ancestor_nullable,
        )]));
        let planner = Planner::new(schema);
        let key_expr = get_field(col("info"), "id");
        assert_eq!(planner.parse_expr("info.id").unwrap(), key_expr);
        assert_eq!(
            planner.parse_filter("info.id = 'a'").unwrap(),
            key_expr.eq(lit("a"))
        );
    }

    /// A map key is found whatever the type of the literal that names it, and an
    /// integer that the key type cannot hold is in no map.
    #[rstest]
    #[case::int8(DataType::Int8, "1", "300")]
    #[case::int32(DataType::Int32, "1", "3000000000")]
    #[case::uint32(DataType::UInt32, "1", "-1")]
    #[case::uint64(DataType::UInt64, "1", "-1")]
    #[case::int64(DataType::Int64, "1", "3")]
    #[case::large_string(DataType::LargeUtf8, "'1'", "'3'")]
    fn test_map_lookup_converts_the_key(
        #[case] key_type: DataType,
        #[case] present: &str,
        #[case] absent: &str,
    ) {
        // {1: 10}, {2: 20, 1: 30}, null
        let keys = arrow::compute::cast(&Int64Array::from(vec![1, 2, 1]), &key_type).unwrap();
        let entries = StructArray::from(vec![
            (Arc::new(Field::new("key", key_type, false)), keys),
            (
                Arc::new(Field::new("value", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef,
            ),
        ]);
        let map = arrow_array::MapArray::new(
            Arc::new(Field::new("entries", entries.data_type().clone(), false)),
            OffsetBuffer::new(vec![0, 1, 3, 3].into()),
            entries,
            Some(vec![true, true, false].into()),
            false,
        );
        let map: ArrayRef = Arc::new(map);
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("m", map.data_type().clone(), true)),
            map.clone(),
        )]);
        let batch =
            RecordBatch::try_from_iter([("m", map), ("st", Arc::new(nested) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());
        let evaluate = |expr: &str| {
            let expr = planner
                .optimize_expr(planner.parse_expr(expr).unwrap())
                .unwrap();
            let physical = planner.create_physical_expr(&expr).unwrap();
            physical.evaluate(&batch).unwrap().into_array(3).unwrap()
        };

        for lookup in ["m[KEY]", "st.m[KEY]", "get_field(st, 'm', KEY)"] {
            let found = evaluate(&lookup.replace("KEY", present));
            assert_eq!(
                found.as_ref(),
                &Int32Array::from(vec![Some(10), Some(30), None]),
                "{lookup}"
            );
            let missing = evaluate(&lookup.replace("KEY", absent));
            assert_eq!(missing.as_ref(), &Int32Array::new_null(3), "{lookup}");
        }
    }

    /// The branches of a `CASE` can be maps with different key types. The key is
    /// looked up in the type they are all cast to, not in that of the first.
    #[rstest]
    #[case::beyond_the_first_type("300", [None, Some(20)])]
    #[case::in_both("1", [Some(10), Some(30)])]
    #[case::absent("7", [None, None])]
    fn test_map_lookup_in_case_of_key_types(
        #[case] key: &str,
        #[case] expected: [Option<i32>; 2],
        #[values(true, false)] is_narrow_first: bool,
    ) {
        // `narrow` is {1: 10} and `wide` is {300: 20, 1: 30} in both rows.
        let map = |key_type: DataType, keys: Vec<i64>, values: Vec<i32>| -> ArrayRef {
            let size = keys.len() as i32 / 2;
            let keys = arrow::compute::cast(&Int64Array::from(keys), &key_type).unwrap();
            let entries = StructArray::from(vec![
                (Arc::new(Field::new("key", key_type, false)), keys),
                (
                    Arc::new(Field::new("value", DataType::Int32, true)),
                    Arc::new(Int32Array::from(values)) as ArrayRef,
                ),
            ]);
            Arc::new(arrow_array::MapArray::new(
                Arc::new(Field::new("entries", entries.data_type().clone(), false)),
                OffsetBuffer::new(vec![0, size, 2 * size].into()),
                entries,
                None,
                false,
            ))
        };
        let narrow = map(DataType::Int8, vec![1, 1], vec![10, 10]);
        let wide = map(DataType::Int64, vec![300, 1, 300, 1], vec![20, 30, 20, 30]);
        let pick_narrow: ArrayRef = Arc::new(BooleanArray::from(vec![true, false]));
        let batch = RecordBatch::try_from_iter([
            ("narrow", narrow),
            ("wide", wide),
            ("pick_narrow", pick_narrow),
        ])
        .unwrap();
        let source = if is_narrow_first {
            "CASE WHEN pick_narrow THEN narrow ELSE wide END"
        } else {
            "CASE WHEN NOT pick_narrow THEN wide ELSE narrow END"
        };
        let planner = Planner::new(batch.schema());
        let expr = planner
            .parse_expr(&format!("get_field({source}, {key})"))
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let physical = planner.create_physical_expr(&expr).unwrap();
        let actual = physical.evaluate(&batch).unwrap().into_array(2).unwrap();
        assert_eq!(
            actual.as_ref(),
            &Int32Array::from(expected.to_vec()),
            "{expr:?}"
        );
    }

    /// One `get_field` call can name every step to a nested field.
    #[rstest]
    #[case::float("st.a.f > 0.3", "get_field(st, 'a', 'f') > 0.3", [false, true])]
    #[case::long_decimal(
        "st.a.d = 0.10000000000000000001",
        "get_field(st, 'a', 'd') = 0.10000000000000000001",
        [true, false]
    )]
    fn test_get_field_with_several_names(
        #[case] path: &str,
        #[case] variadic: &str,
        #[case] expected: [bool; 2],
    ) {
        fn parent(children: Vec<(&str, ArrayRef)>) -> ArrayRef {
            let children = children.into_iter().map(|(name, array)| {
                let field = Field::new(name, array.data_type().clone(), true);
                (Arc::new(field), array)
            });
            Arc::new(StructArray::from(children.collect::<Vec<_>>()))
        }
        let decimals = Decimal128Array::from(vec![10_000_000_000_000_000_001, 10_i128.pow(19)])
            .with_precision_and_scale(38, 20)
            .unwrap();
        let a = parent(vec![
            (
                "f",
                Arc::new(Float32Array::from(vec![0.3, 0.5])) as ArrayRef,
            ),
            ("d", Arc::new(decimals) as ArrayRef),
        ]);
        let batch = RecordBatch::try_from_iter([("st", parent(vec![("a", a)]))]).unwrap();
        let planner = Planner::new(batch.schema());

        for sql in [path, variadic] {
            let expr = planner.parse_filter(sql).unwrap();
            let expr = planner.optimize_expr(expr).unwrap();
            let matches = planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(
                matches.as_boolean(),
                &BooleanArray::from(expected.to_vec()),
                "{sql}"
            );
        }
    }

    /// Too few arguments used to panic instead of returning an error.
    #[rstest]
    #[case::no_arguments("get_field() = 1", &[])]
    #[case::no_name("get_field(st) IS NULL", &["st"])]
    #[case::decimal_without_name("get_field(d) = 1e200", &["d"])]
    fn test_get_field_without_name(#[case] filter: &str, #[case] columns: &[&str]) {
        let children = Fields::from(vec![Field::new("a", DataType::Int64, true)]);
        let schema = Schema::new(vec![
            Field::new("st", DataType::Struct(children), true),
            Field::new("d", DataType::Decimal128(10, 2), true),
        ]);
        let planner = Planner::new(Arc::new(schema));

        let result = planner.parse_filter(filter).and_then(|expr| {
            assert_eq!(Planner::column_names_in_expr(&expr), columns);
            planner.optimize_expr(expr)
        });
        let message = result.unwrap_err().to_string();
        assert!(message.contains("get_field requires"), "{message}");
    }

    #[test]
    fn test_parse_filter_with_schema_matches_parse_filter() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
            Field::new(
                "st",
                DataType::Struct(Fields::from(vec![Field::new(
                    "x",
                    DataType::Float32,
                    false,
                )])),
                true,
            ),
        ]));
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let planner = Planner::new(schema);

        for filter in [
            "i > 3 AND st.x <= 5.0",
            "i BETWEEN 1 AND 7 OR s IN ('a', 'b')",
            "NOT (i = 2.5) AND s IS NOT NULL",
        ] {
            assert_eq!(
                planner
                    .parse_filter_with_schema(filter, &lance_schema)
                    .unwrap(),
                planner.parse_filter(filter).unwrap(),
                "{filter}"
            );
        }
    }

    #[test]
    fn test_parse_filter_scalar_expressions() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Float32, true),
            Field::new("text", DataType::Utf8, true),
        ]));
        let planner = Planner::new(schema.clone());
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float32Array::from(vec![
                    Some(1.2),
                    Some(-1.2),
                    Some(2.0),
                    None,
                ])),
                Arc::new(StringArray::from(vec![
                    Some("hello"),
                    Some("world"),
                    Some("lance"),
                    None,
                ])),
            ],
        )
        .unwrap();

        let cases = [
            (
                "floor(value) = -2",
                vec![Some(false), Some(true), Some(false), None],
            ),
            (
                "ceil(value) = 2",
                vec![Some(true), Some(false), Some(true), None],
            ),
            (
                "substring(text FROM 2 FOR 3) = 'ell'",
                vec![Some(true), Some(false), Some(false), None],
            ),
            (
                "substring(text FROM 2) = 'ello'",
                vec![Some(true), Some(false), Some(false), None],
            ),
            (
                "substring(text FOR 3) = 'wor'",
                vec![Some(false), Some(true), Some(false), None],
            ),
            (
                "substring(text, 2, 3) = 'ell'",
                vec![Some(true), Some(false), Some(false), None],
            ),
            (
                "substr(text, 2, 3) = 'ell'",
                vec![Some(true), Some(false), Some(false), None],
            ),
        ];

        for (filter, expected) in cases {
            let expr = planner
                .optimize_expr(planner.parse_filter(filter).unwrap())
                .unwrap();
            let physical_expr = planner.create_physical_expr(&expr).unwrap();
            let result = physical_expr
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(result.as_ref(), &BooleanArray::from(expected), "{filter}");
        }
    }

    #[rstest]
    #[case::searched_float32_literal(
        "CASE WHEN value = 1.2 THEN 1 ELSE 0 END = 1",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::simple_float32_literal(
        "CASE value WHEN 1.2 THEN 1 ELSE 0 END = 1",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::literal_operand(
        "CASE 1.2 WHEN value THEN TRUE ELSE FALSE END",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::under_is_true(
        "(CASE WHEN value = 1.2 THEN TRUE ELSE FALSE END) IS TRUE",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::not_predicate(
        "CASE WHEN NOT (value != 1.2) THEN TRUE ELSE FALSE END",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::simple_signed_zero(
        "CASE value WHEN 0.0 THEN 'z' ELSE 'n' END = 'z'",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::searched_signed_zero(
        "CASE WHEN value = 0.0 THEN 'z' ELSE 'n' END = 'z'",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::zero_operand(
        "CASE 0.0 WHEN value THEN TRUE ELSE FALSE END",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::negative_zero_value(
        "CASE value WHEN -0.0 THEN TRUE ELSE FALSE END",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::first_matching_zero(
        "CASE value WHEN 0.0 THEN 'first' WHEN -0.0 THEN 'second' ELSE 'n' END = 'first'",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::nested(
        "CASE WHEN value = 1.2 THEN CASE value WHEN 0.0 THEN 'zero' ELSE 'pos' END ELSE 'n' END = 'pos'",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::no_else(
        "CASE WHEN value = 1.2 THEN TRUE END",
        vec![Some(true), None, None, None]
    )]
    #[case::no_else_is_null(
        "CASE WHEN value = 1.2 THEN 1 END IS NULL",
        vec![Some(false), Some(true), Some(true), Some(true)]
    )]
    #[case::null_operand_row(
        "CASE value WHEN 1.2 THEN 'a' ELSE 'other' END = 'other'",
        vec![Some(false), Some(true), Some(true), Some(true)]
    )]
    #[case::when_null(
        "CASE value WHEN NULL THEN TRUE ELSE FALSE END",
        vec![Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::null_operand(
        "CASE NULL WHEN NULL THEN TRUE ELSE FALSE END",
        vec![Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::string_result(
        "CASE WHEN i > 1 THEN 'high' ELSE 'low' END = 'high'",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::boolean_column_result(
        "CASE WHEN i > 1 THEN b ELSE FALSE END",
        vec![Some(false), Some(false), None, Some(false)]
    )]
    #[case::numeric_result(
        "CASE WHEN i > 1 THEN i * 10 ELSE 0 END >= 20",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case::compared_to_column(
        "CASE WHEN s = 'a' THEN 1 ELSE 3 END = i",
        vec![Some(true), Some(false), Some(true), None]
    )]
    #[case::in_list_item(
        "i IN (CASE WHEN value = 1.2 THEN 1 ELSE 2 END)",
        vec![Some(true), Some(true), Some(false), None]
    )]
    #[case::between_bound(
        "i BETWEEN CASE WHEN value = 1.2 THEN 1 ELSE 2 END AND 3",
        vec![Some(true), Some(true), Some(true), None]
    )]
    #[case::under_cast(
        "i = CAST(CASE WHEN value = 1.2 THEN 1 ELSE 2 END AS INT)",
        vec![Some(true), Some(true), Some(false), None]
    )]
    #[case::under_cast_swapped(
        "CAST(CASE WHEN value = 1.2 THEN 1 ELSE 2 END AS INT) = i",
        vec![Some(true), Some(true), Some(false), None]
    )]
    #[case::simple_strings(
        "CASE s WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END = 2",
        vec![Some(false), Some(true), Some(false), Some(false)]
    )]
    #[case::under_and(
        "CASE WHEN i > 1 THEN 'high' ELSE 'low' END = 'high' AND s != 'c'",
        vec![Some(false), Some(true), Some(false), Some(false)]
    )]
    fn test_case_filters(#[case] filter: &str, #[case] expected: Vec<Option<bool>>) {
        let batch = arrow_array::record_batch!(
            ("value", Float32, [Some(1.2), Some(-0.0), Some(0.0), None]),
            ("i", Int32, [Some(1), Some(2), Some(3), None]),
            ("s", Utf8, [Some("a"), Some("b"), Some("c"), None]),
            ("b", Boolean, [Some(true), Some(false), None, Some(true)])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_filter(filter).unwrap())
            .unwrap();
        // A cast on the column would mean the WHEN literals were not narrowed,
        // and the comparison could no longer use an index on `value`.
        assert!(!expr.to_string().contains("CAST(value"), "{expr}");
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(result.as_ref(), &BooleanArray::from(expected), "{filter}");
    }

    #[test]
    fn test_case_result_type_mismatch() {
        let planner = Planner::new(Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Float32,
            true,
        )])));
        let expr = planner
            .parse_filter("CASE WHEN value > 1 THEN TRUE ELSE 1 END")
            .unwrap();
        let error = planner.optimize_expr(expr).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("Failed to coerce then (Boolean) and else (Int64)"),
            "{error}"
        );
    }

    #[rstest]
    #[case::then("CASE WHEN flag THEN value = 1.2 ELSE FALSE END", vec![true, false, false])]
    #[case::else_branch("CASE WHEN flag THEN FALSE ELSE value = 1.2 END", vec![false, true, true])]
    #[case::simple_then(
        "CASE flag WHEN TRUE THEN value = 1.2 ELSE FALSE END",
        vec![true, false, false]
    )]
    #[case::nested(
        "CASE WHEN flag THEN CASE WHEN value > 1 THEN value = 1.2 ELSE FALSE END ELSE FALSE END",
        vec![true, false, false]
    )]
    #[case::and_not(
        "CASE WHEN flag THEN FALSE ELSE value = 1.2 AND NOT (value != 1.2) END",
        vec![false, true, true]
    )]
    #[case::in_list(
        "CASE WHEN flag THEN value IN (1.2) ELSE FALSE END",
        vec![true, false, false]
    )]
    #[case::simple_when_value(
        "CASE TRUE WHEN value = 1.2 THEN TRUE ELSE FALSE END",
        vec![true, true, true]
    )]
    #[case::simple_operand(
        "CASE value = 1.2 WHEN TRUE THEN TRUE ELSE FALSE END",
        vec![true, true, true]
    )]
    #[case::simple_column_operand(
        "CASE flag WHEN value = 1.2 THEN TRUE ELSE FALSE END",
        vec![true, false, false]
    )]
    #[case::compared_result(
        "CASE WHEN flag THEN (value = 1.2) = TRUE ELSE FALSE END",
        vec![true, false, false]
    )]
    #[case::distinct_result(
        "CASE WHEN flag THEN (value = 1.2) IS NOT DISTINCT FROM TRUE ELSE FALSE END",
        vec![true, false, false]
    )]
    #[case::function_result(
        "CASE WHEN flag THEN coalesce(value = 1.2, FALSE) ELSE FALSE END",
        vec![true, false, false]
    )]
    fn test_case_result_predicates(
        #[case] sql: &str,
        #[case] expected: Vec<bool>,
        #[values(true, false)] is_filter: bool,
    ) {
        let batch = arrow_array::record_batch!(
            ("value", Float32, [Some(1.2), Some(1.2), Some(1.2)]),
            ("flag", Boolean, [Some(true), Some(false), None])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let parsed = if is_filter {
            planner.parse_filter(sql)
        } else {
            planner.parse_expr(sql)
        };
        let expr = planner.optimize_expr(parsed.unwrap()).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_ref(),
            &BooleanArray::from(expected),
            "{sql}: {expr}"
        );
        assert!(!expr.to_string().contains("CAST(value"), "{expr}");
    }

    /// DataFusion parses function arguments itself, so a comparison there can
    /// hold a literal Lance would have typed differently, such as a double
    /// compared with a decimal or a string compared with a date. Narrowing such
    /// a comparison is best effort: one whose literal does not convert is left
    /// for DataFusion to coerce. A simple CASE in a function argument is
    /// lowered to equalities like one at the top level.
    #[rstest]
    #[case::decimal_eq("coalesce(d = 0.06, FALSE)", vec![Some(true), Some(false), Some(false), Some(false), Some(false)])]
    #[case::decimal_gt("coalesce(d > 0.051, FALSE)", vec![Some(true), Some(true), Some(false), Some(true), Some(false)])]
    #[case::decimal_between_units("coalesce(d = 0.055, FALSE)", vec![Some(false); 5])]
    #[case::decimal_in("coalesce(d IN (0.06, 0.055), FALSE)", vec![Some(true), Some(false), Some(false), Some(false), Some(false)])]
    #[case::decimal_nullif("nullif(d = 0.06, FALSE)", vec![Some(true), None, None, None, None])]
    #[case::int_string("coalesce(i = '2', FALSE)", vec![Some(false), Some(true), Some(false), Some(false), Some(false)])]
    #[case::large_integer(
        "coalesce(big = 9007199254740992.0, FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::large_integer_case(
        "coalesce(CASE WHEN big = 9007199254740992.0 THEN TRUE ELSE FALSE END, FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::large_integer_cast_sum(
        "coalesce(big = CAST(9007199254740992 AS DOUBLE) + 0.0, FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::large_integer_sum_cast(
        "coalesce(big = TRY_CAST(9007199254740991 + 1 AS DOUBLE), FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::not_distinct_cast(
        "coalesce(big IS NOT DISTINCT FROM CAST(9007199254740992 AS DOUBLE), FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::distinct_sum(
        "coalesce(9007199254740992.0 + 0.0 IS DISTINCT FROM big, FALSE)",
        vec![Some(false), Some(true), Some(true), Some(true), Some(true)]
    )]
    #[case::explicit_column_cast(
        "coalesce(CAST(big AS DOUBLE) = 9007199254740992.0, FALSE)",
        vec![Some(true), Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case::date_string("coalesce(dt = '2024-01-02', FALSE)", vec![Some(false), Some(true), Some(false), Some(false), Some(false)])]
    #[case::date_string_compared("(dt = '2024-01-02') = TRUE", vec![Some(false), Some(true), Some(false), Some(false), Some(false)])]
    #[case::timestamp_string("coalesce(ts > '2024-01-01T12:00:00Z', FALSE)", vec![Some(false), Some(true), Some(false), Some(true), Some(false)])]
    #[case::case_in_function(
        "coalesce(CASE WHEN d = 0.06 THEN TRUE ELSE FALSE END, FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::simple_case_float32(
        "coalesce(CASE f32 WHEN 1.2 THEN TRUE ELSE FALSE END, FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::simple_case_signed_zero(
        "coalesce(CASE f64 WHEN 0.0 THEN TRUE ELSE FALSE END, FALSE)",
        vec![Some(false), Some(true), Some(true), Some(false), Some(false)]
    )]
    #[case::simple_case_arithmetic(
        "abs(CASE f32 WHEN 1.2 THEN 1 ELSE 0 END) = 1",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    #[case::simple_case_decimal(
        "coalesce(CASE d WHEN 0.06 THEN TRUE ELSE FALSE END, FALSE)",
        vec![Some(true), Some(false), Some(false), Some(false), Some(false)]
    )]
    fn test_comparisons_in_function_arguments(
        #[case] sql: &str,
        #[case] expected: Vec<Option<bool>>,
        #[values(true, false)] is_filter: bool,
    ) {
        use arrow_array::{Date32Array, Decimal128Array, Float64Array};

        const DAY: i32 = 19_723; // 2024-01-01
        const HOUR_US: i64 = 3_600_000_000;
        let ts0 = DAY as i64 * 24 * HOUR_US;
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "big",
                Arc::new(Int64Array::from(vec![
                    Some(9007199254740992),
                    Some(9007199254740993),
                    Some(9007199254740994),
                    None,
                    Some(0),
                ])),
            ),
            (
                "d",
                Arc::new(
                    Decimal128Array::from(vec![Some(6), Some(120), None, Some(500), Some(5)])
                        .with_precision_and_scale(15, 2)
                        .unwrap(),
                ),
            ),
            (
                "i",
                Arc::new(Int32Array::from(vec![
                    Some(1),
                    Some(2),
                    Some(3),
                    None,
                    Some(5),
                ])),
            ),
            ("dt", Arc::new(Date32Array::from_iter_values(DAY..DAY + 5))),
            (
                "ts",
                Arc::new(TimestampMicrosecondArray::from(vec![
                    Some(ts0),
                    Some(ts0 + 24 * HOUR_US),
                    None,
                    Some(ts0 + 48 * HOUR_US),
                    Some(ts0 + 6 * HOUR_US),
                ])),
            ),
            (
                "f32",
                Arc::new(Float32Array::from(vec![
                    Some(1.2),
                    Some(-0.0),
                    Some(0.0),
                    None,
                    Some(5.0),
                ])),
            ),
            (
                "f64",
                Arc::new(Float64Array::from(vec![
                    Some(1.2),
                    Some(-0.0),
                    Some(0.0),
                    None,
                    Some(5.0),
                ])),
            ),
        ];
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let planner = Planner::new(batch.schema());
        let parsed = if is_filter {
            planner.parse_filter(sql)
        } else {
            planner.parse_expr(sql)
        };
        let expr = planner.optimize_expr(parsed.unwrap()).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_ref(),
            &BooleanArray::from(expected),
            "{sql}: {expr}"
        );
        assert!(!expr.to_string().contains("CAST(f32"), "{expr}");
    }

    #[rstest::rstest]
    #[case("id + 0.5 > 1.0", vec![Some(false), Some(true), Some(true), None])]
    #[case("id + 300 = 300", vec![Some(true), Some(false), Some(false), None])]
    #[case(
        "CASE WHEN id + 0.5 > 1.0 THEN TRUE ELSE FALSE END",
        vec![Some(false), Some(true), Some(true), Some(false)]
    )]
    #[case(
        "CASE WHEN id + 300 = 300 THEN TRUE ELSE FALSE END",
        vec![Some(true), Some(false), Some(false), Some(false)]
    )]
    #[case(
        "CASE WHEN id = 1 THEN id + 300 ELSE 0 END = 301",
        vec![Some(false), Some(true), Some(false), Some(false)]
    )]
    #[case(
        "CASE WHEN id > 0 THEN id + 300 > 301 ELSE FALSE END",
        vec![Some(false), Some(false), Some(true), Some(false)]
    )]
    #[case(
        "CASE WHEN id > 0 THEN FALSE ELSE NOT (id + 300 > 300) END",
        vec![Some(true), Some(false), Some(false), None]
    )]
    #[case(
        "CASE WHEN id > 0 THEN (id + 300 > 301) = TRUE ELSE FALSE END",
        vec![Some(false), Some(false), Some(true), Some(false)]
    )]
    #[case(
        "CASE TRUE WHEN id + 300 > 301 THEN TRUE ELSE FALSE END",
        vec![Some(false), Some(false), Some(true), Some(false)]
    )]
    #[case(
        "coalesce(id + 300 > 301, FALSE)",
        vec![Some(false), Some(false), Some(true), Some(false)]
    )]
    fn test_arithmetic_filter_preserves_numeric_promotion(
        #[case] filter: &str,
        #[case] expected: Vec<Option<bool>>,
    ) {
        let batch =
            arrow_array::record_batch!(("id", UInt8, [Some(0), Some(1), Some(2), None])).unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_filter(filter).unwrap())
            .unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(result.as_ref(), &BooleanArray::from(expected), "{filter}");
    }

    #[rstest::rstest]
    #[case("floor(value TO DAY)", "FLOOR with datetime or scale is not supported")]
    #[case("ceil(value, 2)", "CEIL with datetime or scale is not supported")]
    #[case("substring(text)", "SUBSTRING requires a FROM or FOR clause")]
    #[case("CASE random() WHEN 0.5 THEN TRUE ELSE FALSE END", "is volatile")]
    #[case(
        "coalesce(CASE random() WHEN 0.5 THEN TRUE ELSE FALSE END, FALSE)",
        "is volatile"
    )]
    fn test_unsupported_scalar_expression_forms(#[case] filter: &str, #[case] message: &str) {
        let planner = Planner::new(Arc::new(Schema::new(vec![
            Field::new("value", DataType::Float32, true),
            Field::new("text", DataType::Utf8, true),
        ])));
        let error = planner.parse_filter(filter).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_parse_filter_uint64_literal_above_i64_max() {
        let value = u64::MAX - 1;
        let batch = arrow_array::record_batch!(("id", UInt64, [1, value])).unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(&format!("id = {value}")).unwrap();
        assert_eq!(expr, col("id").eq(lit(value)));

        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![false, true])
        );

        // Since a negative literal on an unsigned column folds to a constant
        // comparison, the second WHEN never matches instead of failing.
        for (filter, expected) in [
            (
                format!("CASE id WHEN {value} THEN 1 ELSE 0 END = 1"),
                vec![false, true],
            ),
            (
                "CASE id WHEN -1 THEN 1 ELSE 0 END = 1".to_string(),
                vec![false, false],
            ),
        ] {
            let expr = planner
                .optimize_expr(planner.parse_filter(&filter).unwrap())
                .unwrap();
            let predicates = planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap();
            assert_eq!(
                predicates.into_array(0).unwrap().as_ref(),
                &BooleanArray::from(expected),
                "{filter}"
            );
        }

        let expr = planner
            .parse_expr("arrow_cast(NULL, 'Time32(Second)')")
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        assert_eq!(expr, Expr::Literal(ScalarValue::Time32Second(None), None));
    }

    fn column_resolution_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("order", DataType::Utf8, true),
            Field::new("a`b", DataType::Int32, false),
            Field::new(
                "parent",
                DataType::Struct(Fields::from(vec![Field::new(
                    "child",
                    DataType::Int32,
                    false,
                )])),
                false,
            ),
        ]))
    }

    /// Parse `input` through the SQL parser only, bypassing the field path
    /// fast path in `parse_expr`.
    fn parse_expr_via_sql(planner: &Planner, input: &str) -> Expr {
        let ast_expr = parse_sql_expr(input).unwrap();
        let expr = planner.parse_sql_expr(&ast_expr).unwrap();
        let schema = lance_core::datatypes::Schema::try_from(planner.schema.as_ref()).unwrap();
        resolve_expr(&expr, &schema).unwrap()
    }

    #[rstest]
    #[case::bare("id", col("id"))]
    #[case::backtick_quoted("`id`", col("id"))]
    #[case::case_insensitive("ID", col("id"))]
    #[case::reserved_word("`order`", col("order"))]
    #[case::escaped_backtick("`a``b`", col("a`b"))]
    fn test_parse_expr_column_resolution(#[case] input: &str, #[case] expected: Expr) {
        let planner = Planner::new(column_resolution_schema());

        let expr = planner.parse_expr(input).unwrap();
        assert_eq!(expr, expected);
        // The fast path must produce the same expression as the SQL parser.
        assert_eq!(expr, parse_expr_via_sql(&planner, input));
    }

    /// Inputs the fast path does not resolve must behave exactly like the SQL path.
    #[rstest]
    #[case::unknown_column("`missing`")]
    #[case::quoted_wrong_case("`ID`")]
    #[case::unknown_nested_root("`missing`.`child`")]
    #[case::not_a_path("id + 1")]
    #[case::nested("`parent`.`child`")]
    #[case::nested_unquoted("parent.child")]
    #[case::nested_case_insensitive("`PARENT`.`child`")]
    #[case::nested_arithmetic("parent.child + 1")]
    #[case::nested_comparison("parent.child > 1")]
    #[case::nested_null_test("parent.child IS NULL")]
    #[case::nested_cast("parent.child::BIGINT")]
    #[case::quoted_nested_arithmetic("`parent`.`child` + 1")]
    fn test_parse_expr_column_resolution_falls_back_to_sql(#[case] input: &str) {
        let planner = Planner::new(column_resolution_schema());

        let fast = planner.parse_expr(input);
        let sql = parse_sql_expr(input)
            .and_then(|ast| planner.parse_sql_expr(&ast))
            .and_then(|expr| {
                let schema = lance_core::datatypes::Schema::try_from(planner.schema.as_ref())?;
                resolve_expr(&expr, &schema)
            });
        assert_eq!(fast.is_ok(), sql.is_ok(), "{input}: {fast:?} vs {sql:?}");
        if let (Ok(fast), Ok(sql)) = (fast, sql) {
            assert_eq!(fast, sql);
        }
    }

    #[test]
    fn test_parse_expr_literal_backtick_name_beats_quoted_name() {
        let batch = arrow_array::record_batch!(("`a`", Int32, [1]), ("a", Int32, [2])).unwrap();
        let planner = Planner::new(batch.schema());
        let expected = Expr::Column(Column::from_name("`a`"));
        assert_eq!(planner.parse_expr("`a`").unwrap(), expected);
        // Reuse the cached guard.
        assert_eq!(planner.parse_expr("`a`").unwrap(), expected);
    }

    /// A literal column whose name contains a dot must win over the nested
    /// field interpretation of the same string (see #4825).
    #[test]
    fn test_parse_expr_literal_dotted_column_beats_nested_path() {
        let child = Arc::new(Field::new("child", DataType::Int32, false));
        let parent = StructArray::new(
            vec![child].into(),
            vec![Arc::new(Int32Array::from(vec![7, 10]))],
            None,
        );
        let batch = RecordBatch::try_from_iter([
            ("parent", Arc::new(parent) as ArrayRef),
            (
                "parent.child",
                Arc::new(Int32Array::from(vec![100, 200])) as ArrayRef,
            ),
        ])
        .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_expr("parent.child").unwrap();
        assert_eq!(expr, Expr::Column(Column::from_name("parent.child")));
        let expr = planner.optimize_expr(expr).unwrap();
        let physical = planner.create_physical_expr(&expr).unwrap();
        let actual = physical.evaluate(&batch).unwrap().into_array(2).unwrap();
        let expected: ArrayRef = Arc::new(Int32Array::from(vec![100, 200]));
        assert_eq!(actual.as_ref(), expected.as_ref());
    }

    #[test]
    fn test_parse_expr_with_relations_uses_sql_path() {
        let planner = Planner::new(column_resolution_schema()).with_enable_relations(true);

        // With relations enabled, the first segment is a relation name.
        let expr = planner.parse_expr("`t`.`id`").unwrap();
        assert_eq!(expr, Expr::Column(Column::new(Some("t"), "id")));
    }

    /// With relations enabled, a function argument reads a column the way the
    /// same column outside a function is read, qualified or not.
    #[rstest]
    #[case::qualified("target.a")]
    #[case::other_relation("source.a")]
    #[case::unqualified("a")]
    #[case::nested("target.s.x")]
    fn test_parse_function_args_with_relations(#[case] column: &str) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new(
                "s",
                DataType::Struct(vec![Field::new("x", DataType::Int64, true)].into()),
                true,
            ),
        ]));
        let planner = Planner::new(schema).with_enable_relations(true);
        let expected = planner.parse_filter(&format!("{column} > 1")).unwrap();
        let Expr::BinaryExpr(BinaryExpr { left: expected, .. }) = expected else {
            panic!("{column} > 1 did not parse as a comparison");
        };
        let Expr::ScalarFunction(function) = planner.parse_expr(&format!("abs({column})")).unwrap()
        else {
            panic!("abs({column}) did not parse as a function");
        };
        assert_eq!(function.args, vec![*expected], "{column}");
    }

    #[test]
    fn test_parse_expr_sql_fallback() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let planner = Planner::new(schema);

        let expr = planner.parse_expr("id + 1").unwrap();
        assert_eq!(expr, col("id") + lit(1_i32));
    }

    #[test]
    fn test_parse_deep_logical_filter() {
        let planner = Planner::new(Arc::new(Schema::empty()));

        for op in ["AND", "OR"] {
            let filter = std::iter::repeat_n("true", 1000)
                .collect::<Vec<_>>()
                .join(&format!(" {op} "));

            let expr = planner.parse_filter(&filter).unwrap();
            let optimized = planner.optimize_expr(expr).unwrap();

            assert_eq!(optimized, lit(true));
        }
    }

    #[derive(Debug, Eq, PartialEq, Hash)]
    struct StrictFloat64Udf {
        signature: Signature,
    }

    impl StrictFloat64Udf {
        fn new() -> Self {
            Self {
                signature: Signature::exact(vec![DataType::Float64], Volatility::Immutable),
            }
        }
    }

    impl ScalarUDFImpl for StrictFloat64Udf {
        fn name(&self) -> &str {
            "strict_float64"
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
            Ok(DataType::Float64)
        }

        fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
            let data_type = args.args[0].data_type();
            assert_eq!(
                data_type,
                DataType::Float64,
                "strict_float64 expected Float64, got {data_type}"
            );
            Ok(ColumnarValue::Scalar(ScalarValue::Float64(Some(0.0))))
        }
    }

    #[test]
    fn test_coerce_before_simplify() {
        let planner = Planner::new(Arc::new(Schema::empty()));
        let strict_float64 = Arc::new(ScalarUDF::new_from_impl(StrictFloat64Udf::new()));
        let expr = Expr::ScalarFunction(ScalarFunction::new_udf(strict_float64, vec![lit(0_i64)]))
            .eq(lit(0.0_f64));

        let optimized = planner.optimize_expr(expr).unwrap();

        planner.create_physical_expr(&optimized).unwrap();
    }

    #[test]
    fn test_nested_col_refs() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s0", DataType::Utf8, true),
            Field::new(
                "st",
                DataType::Struct(Fields::from(vec![
                    Field::new("s1", DataType::Utf8, true),
                    Field::new(
                        "st",
                        DataType::Struct(Fields::from(vec![Field::new(
                            "s2",
                            DataType::Utf8,
                            true,
                        )])),
                        true,
                    ),
                ])),
                true,
            ),
        ]));

        let planner = Planner::new(schema);

        fn assert_column_eq(planner: &Planner, expr: &str, expected: &Expr) {
            let expr = planner.parse_filter(&format!("{expr} = 'val'")).unwrap();
            assert!(matches!(
                expr,
                Expr::BinaryExpr(BinaryExpr {
                    left: _,
                    op: Operator::Eq,
                    right: _
                })
            ));
            if let Expr::BinaryExpr(BinaryExpr { left, .. }) = expr {
                assert_eq!(left.as_ref(), expected);
            }
        }

        let expected = Expr::Column(Column::new_unqualified("s0"));
        assert_column_eq(&planner, "s0", &expected);
        assert_column_eq(&planner, "`s0`", &expected);

        let expected = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(ScalarUDF::new_from_impl(GetFieldFunc::default())),
            args: vec![
                Expr::Column(Column::new_unqualified("st")),
                Expr::Literal(ScalarValue::Utf8(Some("s1".to_string())), None),
            ],
        });
        assert_column_eq(&planner, "st.s1", &expected);
        assert_column_eq(&planner, "`st`.`s1`", &expected);
        assert_column_eq(&planner, "st.`s1`", &expected);

        let expected = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(ScalarUDF::new_from_impl(GetFieldFunc::default())),
            args: vec![
                Expr::ScalarFunction(ScalarFunction {
                    func: Arc::new(ScalarUDF::new_from_impl(GetFieldFunc::default())),
                    args: vec![
                        Expr::Column(Column::new_unqualified("st")),
                        Expr::Literal(ScalarValue::Utf8(Some("st".to_string())), None),
                    ],
                }),
                Expr::Literal(ScalarValue::Utf8(Some("s2".to_string())), None),
            ],
        });

        assert_column_eq(&planner, "st.st.s2", &expected);
        assert_column_eq(&planner, "`st`.`st`.`s2`", &expected);
        assert_column_eq(&planner, "st.st.`s2`", &expected);
        assert_column_eq(&planner, "st['st'][\"s2\"]", &expected);
    }

    /// A JSON column `meta`, and a struct `st` with a JSON child `meta`.
    fn json_batch() -> RecordBatch {
        let json = [
            r#"{"kind": {"tags": ["A"]}, "a.b": 1, "q\"\\": 2, "": 3}"#,
            "{}",
        ];
        let json = JsonArray::try_from_iter(json.map(Some)).unwrap();
        let json: ArrayRef = Arc::new(json.into_inner());
        let meta = json_field("meta", true);
        let st = StructArray::new(vec![meta.clone()].into(), vec![json.clone()], None);
        let schema = Schema::new(vec![meta, Field::new("st", st.data_type().clone(), true)]);
        RecordBatch::try_new(Arc::new(schema), vec![json, Arc::new(st)]).unwrap()
    }

    /// Field access on a JSON column plans as the `json_extract` it stands for.
    #[rstest]
    #[case::column("meta.kind.tags", "json_extract(meta, '$.kind.tags')", r#"["A"]"#)]
    #[case::column_case("META.kind", "json_extract(meta, '$.kind')", r#"{"tags":["A"]}"#)]
    #[case::struct_child(
        "st.meta.kind.tags",
        "json_extract(st.meta, '$.kind.tags')",
        r#"["A"]"#
    )]
    #[case::brackets(
        "meta['kind']['tags']",
        "json_extract(meta, '$.kind.tags')",
        r#"["A"]"#
    )]
    #[case::argument(
        "lower(meta.kind.tags)",
        "lower(json_extract(meta, '$.kind.tags'))",
        r#"["a"]"#
    )]
    #[case::dotted_key("meta.`a.b`", r#"json_extract(meta, '$."a.b"')"#, "1")]
    #[case::escaped_key(r#"meta.`q"\`"#, r#"json_extract(meta, '$."q\"\\"')"#, "2")]
    #[case::empty_key("meta['']", r#"json_extract(meta, '$.""')"#, "3")]
    fn test_json_field_access(#[case] access: &str, #[case] extract: &str, #[case] value: &str) {
        let batch = json_batch();
        let planner = Planner::new(batch.schema());
        let expr = planner.parse_expr(access).unwrap();
        assert_eq!(expr, planner.parse_expr(extract).unwrap());

        let expr = planner.optimize_expr(expr).unwrap();
        let physical = planner.create_physical_expr(&expr).unwrap();
        let actual = physical.evaluate(&batch).unwrap().into_array(2).unwrap();
        // The second row has none of the keys.
        assert_eq!(
            actual.as_string::<i32>(),
            &StringArray::from(vec![Some(value), None])
        );
    }

    #[rstest]
    #[case::column("target.meta.kind = 'a'", "json_extract(target.meta, '$.kind') = 'a'")]
    #[case::argument(
        "lower(target.meta.kind) = 'a'",
        "lower(json_extract(target.meta, '$.kind')) = 'a'"
    )]
    fn test_json_field_access_with_relations(#[case] access: &str, #[case] extract: &str) {
        let planner = Planner::new(json_batch().schema()).with_enable_relations(true);
        let expr = planner.parse_filter(access).unwrap();
        assert_eq!(expr, planner.parse_filter(extract).unwrap());
    }

    #[test]
    fn test_nested_list_refs() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "l",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::from(vec![Field::new("f1", DataType::Utf8, true)])),
                true,
            ))),
            true,
        )]));

        let planner = Planner::new(schema);

        let expected = array_element(col("l"), lit(0_i64));
        let expr = planner.parse_expr("l[0]").unwrap();
        assert_eq!(expr, expected);

        let expected = get_field(array_element(col("l"), lit(0_i64)), "f1");
        let expr = planner.parse_expr("l[0]['f1']").unwrap();
        assert_eq!(expr, expected);

        // FIXME: This should work, but sqlparser doesn't recognize anything
        // after the period for some reason.
        // let expr = planner.parse_expr("l[0].f1").unwrap();
        // assert_eq!(expr, expected);
    }

    #[test]
    fn test_negative_expressions() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));

        let planner = Planner::new(schema.clone());

        let expected = col("x")
            .gt(lit(-3_i64))
            .and(col("x").lt(-(lit(-5_i64) + lit(3_i64))));

        let expr = planner.parse_filter("x > -3 AND x < -(-5 + 3)").unwrap();

        assert_eq!(expr, expected);

        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from_iter_values(-5..5)) as ArrayRef],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, true, true, true, true, false, false, false
            ])
        );
    }

    /// As a float, the literal would equal `i64::MIN + 1` cast to `Float64`,
    /// and the filter would drop that row.
    #[test]
    fn test_negative_literal_i64_min() {
        let batch = arrow_array::record_batch!(("x", Int64, [i64::MIN, i64::MIN + 1, 0])).unwrap();
        let planner = Planner::new(batch.schema());

        assert_eq!(
            planner.parse_expr("-9223372036854775808").unwrap(),
            lit(i64::MIN)
        );

        let expr = planner
            .parse_filter("x + 0 > -9223372036854775808")
            .unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![false, true, true])
        );
    }

    /// A literal under NOT or IS [NOT] TRUE/FALSE is narrowed to the column
    /// type like one outside it. Otherwise the Float32 column is cast to
    /// Float64, `0.1f32` no longer equals `0.1`, and the wrapped predicate
    /// disagrees with the bare one on that row.
    #[rstest]
    #[case::eq("f = 0.1", vec![true, false])]
    #[case::gt("f > 0.1", vec![false, true])]
    #[case::between("f BETWEEN 0.0 AND 0.1", vec![true, false])]
    #[case::in_list("f IN (0.1, 0.2)", vec![true, false])]
    fn test_parse_filter_narrows_under_not_and_is(
        #[case] filter: &str,
        #[case] expected: Vec<bool>,
    ) {
        let batch = RecordBatch::try_from_iter([(
            "f",
            Arc::new(Float32Array::from(vec![0.1, 0.5])) as ArrayRef,
        )])
        .unwrap();
        let planner = Planner::new(batch.schema());
        let evaluate = |filter: &str| {
            let expr = planner
                .optimize_expr(planner.parse_filter(filter).unwrap())
                .unwrap();
            planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };

        let negated = BooleanArray::from(expected.iter().map(|m| !m).collect::<Vec<_>>());
        let expected = BooleanArray::from(expected);
        assert_eq!(evaluate(filter).as_ref(), &expected);
        assert_eq!(evaluate(&format!("NOT ({filter})")).as_ref(), &negated);
        assert_eq!(evaluate(&format!("({filter}) IS TRUE")).as_ref(), &expected);
        assert_eq!(evaluate(&format!("({filter}) IS FALSE")).as_ref(), &negated);
        assert_eq!(
            evaluate(&format!("({filter}) IS NOT TRUE")).as_ref(),
            &negated
        );
        assert_eq!(
            evaluate(&format!("({filter}) IS NOT FALSE")).as_ref(),
            &expected
        );
    }

    #[rstest]
    #[case::right("value >> 32", Operator::BitwiseShiftRight, vec![0, 1, 3])]
    #[case::left(
        "value << 1",
        Operator::BitwiseShiftLeft,
        vec![0, 2_u64 << 32, ((3_u64 << 32) + 7) << 1]
    )]
    fn test_bitwise_shift_expressions(
        #[case] sql: &str,
        #[case] expected_op: Operator,
        #[case] expected: Vec<u64>,
    ) {
        let input = vec![0, 1_u64 << 32, (3_u64 << 32) + 7];
        let batch =
            RecordBatch::try_from_iter([("value", Arc::new(UInt64Array::from(input)) as ArrayRef)])
                .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_expr(sql).unwrap();
        let Expr::BinaryExpr(binary_expr) = &expr else {
            panic!("expected binary expression for {sql}, got {expr}");
        };
        assert_eq!(binary_expr.op, expected_op);

        let expr = planner.optimize_expr(expr).unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let values = physical_expr
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(values.as_ref(), &UInt64Array::from(expected));
    }

    #[test]
    fn test_negative_array_expressions() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));

        let planner = Planner::new(schema);

        let expected = Expr::Literal(
            ScalarValue::List(Arc::new(
                ListArray::from_iter_primitive::<Float64Type, _, _>(vec![Some(
                    [-1_f64, -2.0, -3.0, -4.0, -5.0].map(Some),
                )]),
            )),
            None,
        );

        let expr = planner
            .parse_expr("[-1.0, -2.0, -3.0, -4.0, -5.0]")
            .unwrap();

        assert_eq!(expr, expected);
    }

    #[rstest]
    #[case::inclusive("1:3", "1, 3", vec![Some(10), None, Some(30)])]
    #[case::stride("1:4:2", "1, 4, 2", vec![Some(10), Some(30)])]
    #[case::negative("-3:-1", "-3, -1", vec![None, Some(30), Some(40)])]
    #[case::reverse("4:1:-2", "4, 1, -2", vec![Some(40), None])]
    #[case::clamped("-10:20", "-10, 20", vec![Some(10), None, Some(30), Some(40)])]
    #[case::outside("8:10", "8, 10", vec![])]
    #[case::wrong_direction("3:1", "3, 1", vec![])]
    #[case::expression("1 + 1:4 - 1", "1 + 1, 4 - 1", vec![None, Some(30)])]
    fn test_array_slice_expression(
        #[case] bounds: &str,
        #[case] arguments: &str,
        #[case] expected: Vec<Option<i64>>,
        #[values(false, true)] large: bool,
    ) {
        let rows = vec![
            Some(vec![Some(10), None, Some(30), Some(40)]),
            Some(vec![]),
            None,
        ];
        let input: ArrayRef = if large {
            Arc::new(arrow_array::LargeListArray::from_iter_primitive::<
                Int64Type,
                _,
                _,
            >(rows))
        } else {
            Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(rows))
        };
        let batch = RecordBatch::try_from_iter([("items", input)]).unwrap();
        let planner = Planner::new(batch.schema());
        let slice = planner.parse_expr(&format!("items[{bounds}]")).unwrap();
        let function = planner
            .parse_expr(&format!("array_slice(items, {arguments})"))
            .unwrap();
        let evaluate = |expr| {
            let expr = planner.optimize_expr(expr).unwrap();
            planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };
        let actual = evaluate(slice);
        assert_eq!(actual.as_ref(), evaluate(function).as_ref());
        let expected_rows = vec![Some(expected), Some(vec![]), None];
        let expected: ArrayRef = if large {
            Arc::new(arrow_array::LargeListArray::from_iter_primitive::<
                Int64Type,
                _,
                _,
            >(expected_rows))
        } else {
            Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
                expected_rows,
            ))
        };
        assert_eq!(actual.as_ref(), expected.as_ref());
    }

    #[rstest]
    #[case::lower("items[:2]", "lower bound")]
    #[case::upper("items[1:]", "upper bound")]
    #[case::both("items[:]", "lower bound")]
    fn test_array_slice_requires_bounds(#[case] sql: &str, #[case] message: &str) {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        )]));
        let error = Planner::new(schema).parse_expr(sql).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_array_slice_dynamic_bounds() {
        let values = ListArray::from_iter_primitive::<Int64Type, _, _>(
            (0..4).map(|_| Some(vec![Some(10), Some(20), Some(30), Some(40)])),
        );
        let batch = RecordBatch::try_from_iter(vec![
            ("items", Arc::new(values) as ArrayRef),
            (
                "lo",
                Arc::new(Int64Array::from(vec![Some(1), Some(4), None, Some(1)])),
            ),
            (
                "hi",
                Arc::new(Int64Array::from(vec![Some(4), Some(1), Some(3), Some(4)])),
            ),
            (
                "step",
                Arc::new(Int64Array::from(vec![Some(2), Some(-2), Some(1), None])),
            ),
        ])
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_expr("items[lo:hi:step]").unwrap())
            .unwrap();
        let actual = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(4)
            .unwrap();
        let expected = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
            Some(vec![Some(10), Some(30)]),
            Some(vec![Some(40), Some(20)]),
            None,
            None,
        ]);
        assert_eq!(actual.as_ref(), &expected);
    }

    #[test]
    fn test_array_slice_nested_fixed_size_list() {
        let values = arrow_array::FixedSizeListArray::from_iter_primitive::<Int64Type, _, _>(
            vec![Some(vec![Some(10), Some(20), Some(30)])],
            3,
        );
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("items", values.data_type().clone(), true)),
            Arc::new(values) as ArrayRef,
        )]);
        let batch = RecordBatch::try_from_iter([("nested", Arc::new(nested) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_expr("nested.items[1:3:2][2]").unwrap())
            .unwrap();
        let actual = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(1)
            .unwrap();
        assert_eq!(actual.as_ref(), &Int64Array::from(vec![30]));
    }

    #[test]
    fn test_array_slice_zero_stride() {
        let values =
            ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(vec![Some(1), Some(2)])]);
        let batch = RecordBatch::try_from_iter([("items", Arc::new(values) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_expr("items[1:2:0]").unwrap())
            .unwrap();
        let error = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap_err();
        assert!(
            matches!(error, datafusion::error::DataFusionError::Execution(_)),
            "{error}"
        );
        assert!(error.to_string().contains("cannot be 0"), "{error}");
    }

    #[test]
    fn test_array_literal_element_types() {
        let float64 = |values: Vec<Option<f64>>| {
            ListArray::from_iter_primitive::<Float64Type, _, _>(vec![Some(values)])
        };
        let int64 = |values: Vec<Option<i64>>| {
            ListArray::from_iter_primitive::<Int64Type, _, _>(vec![Some(values)])
        };
        let empty = ListArray::new(
            Arc::new(Field::new("item", DataType::Null, true)),
            OffsetBuffer::from_lengths([0]),
            arrow_array::new_empty_array(&DataType::Null),
            None,
        );
        let cases = [
            (
                "[0, 0.5, 1]",
                float64(vec![Some(0.0), Some(0.5), Some(1.0)]),
            ),
            ("[-1, 0.5]", float64(vec![Some(-1.0), Some(0.5)])),
            ("[NULL, 1]", int64(vec![None, Some(1)])),
            ("[1, NULL]", int64(vec![Some(1), None])),
            ("[1, NULL, 0.5]", float64(vec![Some(1.0), None, Some(0.5)])),
            ("[1, 2, 3]", int64(vec![Some(1), Some(2), Some(3)])),
            ("[]", empty),
        ];

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let planner = Planner::new(schema);
        let mismatches = cases
            .into_iter()
            .filter_map(|(sql, expected)| {
                let expected = Expr::Literal(ScalarValue::List(Arc::new(expected)), None);
                match planner.parse_expr(sql) {
                    Ok(actual) if actual == expected => None,
                    Ok(actual) => Some(format!("{sql}: planned {actual:?}")),
                    Err(err) => Some(format!("{sql}: {err}")),
                }
            })
            .collect::<Vec<_>>();
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    #[test]
    fn test_array_literal_rejects_incompatible_elements() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let planner = Planner::new(schema);

        let err = planner.parse_expr("[1, 'a']").unwrap_err();

        assert!(
            err.to_string().contains("consistent datatype"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_sql_like() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));

        let planner = Planner::new(schema.clone());

        let expected = col("s").like(lit("str-4"));
        // single quote
        let expr = planner.parse_filter("s LIKE 'str-4'").unwrap();
        assert_eq!(expr, expected);
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from_iter_values(
                (0..10).map(|v| format!("str-{}", v)),
            ))],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, false, true, false, false, false, false, false
            ])
        );
    }

    #[test]
    fn test_not_like() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));

        let planner = Planner::new(schema.clone());

        let expected = col("s").not_like(lit("str-4"));
        // single quote
        let expr = planner.parse_filter("s NOT LIKE 'str-4'").unwrap();
        assert_eq!(expr, expected);
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from_iter_values(
                (0..10).map(|v| format!("str-{}", v)),
            ))],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                true, true, true, true, false, true, true, true, true, true
            ])
        );
    }

    #[test]
    fn test_like_escape_char() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        let planner = Planner::new(schema);

        // A valid single-character escape is captured for both LIKE and ILIKE.
        for filter in ["s LIKE 'a!%' ESCAPE '!'", "s ILIKE 'a!%' ESCAPE '!'"] {
            match planner.parse_filter(filter).unwrap() {
                Expr::Like(like) => assert_eq!(like.escape_char, Some('!'), "{filter}"),
                other => panic!("expected a LIKE expression for `{filter}`, got {other:?}"),
            }
        }

        // Empty and multi-character escapes are rejected rather than silently
        // dropped or truncated to the first character.
        for filter in [
            "s LIKE 'x' ESCAPE ''",
            "s LIKE 'x' ESCAPE 'ab'",
            "s ILIKE 'x' ESCAPE ''",
            "s ILIKE 'x' ESCAPE 'ab'",
        ] {
            let err = planner.parse_filter(filter).unwrap_err();
            assert!(
                err.to_string()
                    .contains("Invalid escape character in LIKE expression"),
                "unexpected error for `{filter}`: {err}"
            );
        }
    }

    #[test]
    fn test_sql_is_in() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));

        let planner = Planner::new(schema.clone());

        let expected = col("s").in_list(vec![lit("str-4"), lit("str-5")], false);
        // single quote
        let expr = planner.parse_filter("s IN ('str-4', 'str-5')").unwrap();
        assert_eq!(expr, expected);
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from_iter_values(
                (0..10).map(|v| format!("str-{}", v)),
            ))],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, false, true, true, false, false, false, false
            ])
        );
    }

    #[test]
    fn test_sql_is_null() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));

        let planner = Planner::new(schema.clone());

        let expected = col("s").is_null();
        let expr = planner.parse_filter("s IS NULL").unwrap();
        assert_eq!(expr, expected);
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from_iter((0..10).map(|v| {
                if v % 3 == 0 {
                    Some(format!("str-{}", v))
                } else {
                    None
                }
            })))],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, true, true, false, true, true, false, true, true, false
            ])
        );

        let expr = planner.parse_filter("s IS NOT NULL").unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                true, false, false, true, false, false, true, false, false, true,
            ])
        );
    }

    #[rstest]
    #[case::distinct("a IS DISTINCT FROM b", [false, true, true, false])]
    #[case::not_distinct("a IS NOT DISTINCT FROM b", [true, false, false, true])]
    fn test_sql_is_distinct_from(#[case] filter: &str, #[case] expected: [bool; 4]) {
        let batch = arrow_array::record_batch!(
            ("a", Int32, [Some(1), None, Some(2), None]),
            ("b", Int32, [Some(1), Some(2), None, None])
        )
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner.optimize_expr(planner.parse_filter(filter).unwrap());
        let physical = planner.create_physical_expr(&expr.unwrap()).unwrap();
        let result = physical.evaluate(&batch).unwrap().into_array(4).unwrap();
        assert_eq!(result.as_ref(), &BooleanArray::from(expected.to_vec()));
    }

    /// `IS [NOT] DISTINCT FROM` binds tighter than `NOT`, `AND` and `OR`, so its right
    /// operand must end before them.
    #[rstest]
    #[case::and("a IS DISTINCT FROM b AND c", "(a IS DISTINCT FROM b) AND c")]
    #[case::or("a IS NOT DISTINCT FROM b OR c", "(a IS NOT DISTINCT FROM b) OR c")]
    #[case::chain(
        "a IS DISTINCT FROM b AND c OR b IS NOT DISTINCT FROM c AND a",
        "((a IS DISTINCT FROM b) AND c) OR ((b IS NOT DISTINCT FROM c) AND a)"
    )]
    #[case::not("NOT a IS DISTINCT FROM b AND c", "(NOT (a IS DISTINCT FROM b)) AND c")]
    #[case::literal(
        "a IS DISTINCT FROM NULL AND x < 3",
        "(a IS DISTINCT FROM NULL) AND x < 3"
    )]
    #[case::arithmetic("x IS DISTINCT FROM x + 1 AND c", "(x IS DISTINCT FROM (x + 1)) AND c")]
    #[case::lower_case("a is distinct from b and c", "(a IS DISTINCT FROM b) AND c")]
    fn test_distinct_from_precedence(#[case] sql: &str, #[case] grouped: &str) {
        let planner = Planner::new(Arc::new(Schema::new(vec![
            Field::new("a", DataType::Boolean, true),
            Field::new("b", DataType::Boolean, true),
            Field::new("c", DataType::Boolean, true),
            Field::new("x", DataType::Int32, true),
        ])));
        assert_eq!(
            planner.parse_filter(sql).unwrap(),
            planner.parse_filter(grouped).unwrap()
        );
        assert_eq!(
            planner.parse_expr(sql).unwrap(),
            planner.parse_expr(grouped).unwrap()
        );
    }

    #[test]
    fn test_sql_invert() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Boolean, true)]));

        let planner = Planner::new(schema.clone());

        let expr = planner.parse_filter("NOT s").unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(BooleanArray::from_iter(
                (0..10).map(|v| Some(v % 3 == 0)),
            ))],
        )
        .unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, true, true, false, true, true, false, true, true, false
            ])
        );
    }

    #[test]
    fn test_sql_cast() {
        let cases = &[
            (
                "x = cast('2021-01-01 00:00:00' as timestamp)",
                ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
            ),
            (
                "x = cast('2021-01-01 00:00:00' as timestamp(0))",
                ArrowDataType::Timestamp(TimeUnit::Second, None),
            ),
            (
                "x = cast('2021-01-01 00:00:00.123' as timestamp(9))",
                ArrowDataType::Timestamp(TimeUnit::Nanosecond, None),
            ),
            (
                "x = cast('2021-01-01 00:00:00.123' as datetime(9))",
                ArrowDataType::Timestamp(TimeUnit::Nanosecond, None),
            ),
            ("x = cast('2021-01-01' as date)", ArrowDataType::Date32),
            (
                "x = cast('1.238' as decimal(9,3))",
                ArrowDataType::Decimal128(9, 3),
            ),
            ("x = cast(1 as float)", ArrowDataType::Float32),
            ("x = cast(1 as double)", ArrowDataType::Float64),
            ("x = cast(1 as tinyint)", ArrowDataType::Int8),
            ("x = cast(1 as smallint)", ArrowDataType::Int16),
            ("x = cast(1 as int)", ArrowDataType::Int32),
            ("x = cast(1 as integer)", ArrowDataType::Int32),
            ("x = cast(1 as bigint)", ArrowDataType::Int64),
            ("x = cast(1 as tinyint unsigned)", ArrowDataType::UInt8),
            ("x = cast(1 as smallint unsigned)", ArrowDataType::UInt16),
            ("x = cast(1 as int unsigned)", ArrowDataType::UInt32),
            ("x = cast(1 as integer unsigned)", ArrowDataType::UInt32),
            ("x = cast(1 as bigint unsigned)", ArrowDataType::UInt64),
            ("x = cast(1 as boolean)", ArrowDataType::Boolean),
            ("x = cast(1 as string)", ArrowDataType::Utf8),
        ];

        for (sql, expected_data_type) in cases {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "x",
                expected_data_type.clone(),
                true,
            )]));
            let planner = Planner::new(schema.clone());
            let expr = planner.parse_filter(sql).unwrap();

            // Get the thing after 'cast(` but before ' as'.
            let expected_value_str = sql
                .split("cast(")
                .nth(1)
                .unwrap()
                .split(" as")
                .next()
                .unwrap();
            // Remove any quote marks
            let expected_value_str = expected_value_str.trim_matches('\'');

            match expr {
                Expr::BinaryExpr(BinaryExpr { right, .. }) => match right.as_ref() {
                    Expr::Cast(Cast { expr, field }) => {
                        match expr.as_ref() {
                            Expr::Literal(ScalarValue::Utf8(Some(value_str)), _) => {
                                assert_eq!(value_str, expected_value_str);
                            }
                            Expr::Literal(ScalarValue::Int64(Some(value)), _) => {
                                assert_eq!(*value, 1);
                            }
                            _ => panic!("Expected cast to be applied to literal"),
                        }
                        assert_eq!(field.data_type(), expected_data_type);
                    }
                    _ => panic!("Expected right to be a cast"),
                },
                _ => panic!("Expected binary expression"),
            }
        }
    }

    #[test]
    fn test_arrow_cast_int_literal_to_time32() {
        let batch = RecordBatch::try_from_iter([(
            "v",
            Arc::new(Time32SecondArray::from(vec![3725, 3726])) as ArrayRef,
        )])
        .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner
            .parse_filter("v = arrow_cast(3726, 'Time32(Second)')")
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let predicates = physical_expr.evaluate(&batch).unwrap();

        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![false, true])
        );
    }

    #[test]
    fn test_sql_literals() {
        let cases = &[
            (
                "x = timestamp '2021-01-01 00:00:00'",
                ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
            ),
            (
                "x = timestamp(0) '2021-01-01 00:00:00'",
                ArrowDataType::Timestamp(TimeUnit::Second, None),
            ),
            (
                "x = timestamp(9) '2021-01-01 00:00:00.123'",
                ArrowDataType::Timestamp(TimeUnit::Nanosecond, None),
            ),
            ("x = date '2021-01-01'", ArrowDataType::Date32),
            ("x = decimal(9,3) '1.238'", ArrowDataType::Decimal128(9, 3)),
        ];

        for (sql, expected_data_type) in cases {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "x",
                expected_data_type.clone(),
                true,
            )]));
            let planner = Planner::new(schema.clone());
            let expr = planner.parse_filter(sql).unwrap();

            let expected_value_str = sql.split('\'').nth(1).unwrap();

            match expr {
                Expr::BinaryExpr(BinaryExpr { right, .. }) => match right.as_ref() {
                    Expr::Cast(Cast { expr, field }) => {
                        match expr.as_ref() {
                            Expr::Literal(ScalarValue::Utf8(Some(value_str)), _) => {
                                assert_eq!(value_str, expected_value_str);
                            }
                            _ => panic!("Expected cast to be applied to literal"),
                        }
                        assert_eq!(field.data_type(), expected_data_type);
                    }
                    _ => panic!("Expected right to be a cast"),
                },
                _ => panic!("Expected binary expression"),
            }
        }
    }

    /// `DECIMAL(p, s)` with more than 38 digits is a `Decimal256`, as in
    /// DataFusion SQL, so a filter or a projection casting to it plans and
    /// runs. A precision or scale no Arrow decimal holds is an error rather
    /// than a type DataFusion cannot plan with.
    #[rstest]
    #[case::decimal128("DECIMAL(38, 2)", ArrowDataType::Decimal128(38, 2))]
    #[case::decimal256("DECIMAL(50, 2)", ArrowDataType::Decimal256(50, 2))]
    #[case::max_precision("DECIMAL(76, 0)", ArrowDataType::Decimal256(76, 0))]
    fn test_sql_cast_decimal_precision(#[case] decimal: &str, #[case] expected: ArrowDataType) {
        let batch = RecordBatch::try_from_iter([(
            "x",
            Arc::new(Int32Array::from(vec![Some(1), Some(-2), Some(300), None])) as ArrayRef,
        )])
        .unwrap();
        let planner = Planner::new(batch.schema());

        let projected = planner
            .parse_expr(&format!("CAST(x AS {decimal})"))
            .unwrap();
        let projected = planner.optimize_expr(projected).unwrap();
        let df_schema = DFSchema::try_from(batch.schema().as_ref().clone()).unwrap();
        assert_eq!(
            projected.get_type(&df_schema).unwrap(),
            expected,
            "{decimal}"
        );

        let filter = planner
            .parse_filter(&format!("CAST(x AS {decimal}) > 100"))
            .unwrap();
        let filter = planner.optimize_expr(filter).unwrap();
        let result = planner
            .create_physical_expr(&filter)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_ref(),
            &BooleanArray::from(vec![Some(false), Some(false), Some(true), None]) as &dyn Array,
            "{decimal}"
        );
    }

    /// A negative scale rounds to a power of ten: 1000000 as `DECIMAL(5, -6)`
    /// is stored as the coefficient 1.
    #[test]
    fn test_sql_cast_decimal_negative_scale() {
        let batch =
            RecordBatch::try_from_iter([("x", Arc::new(Int32Array::from(vec![1])) as ArrayRef)])
                .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .parse_expr("CAST(1000000 AS DECIMAL(5, -6))")
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(result.data_type(), &ArrowDataType::Decimal128(5, -6));
        let result = result.as_any().downcast_ref::<Decimal128Array>().unwrap();
        assert_eq!(result.value(0), 1);
    }

    #[rstest]
    #[case::precision_above_decimal256("DECIMAL(77, 2)")]
    #[case::precision_above_u8("DECIMAL(300, 2)")]
    #[case::zero_precision("DECIMAL(0, 0)")]
    #[case::scale_above_precision("DECIMAL(5, 10)")]
    #[case::scale_one_above_precision("DECIMAL(5, 6)")]
    #[case::scale_below_i8("DECIMAL(5, -200)")]
    fn test_sql_cast_invalid_decimal(#[case] decimal: &str) {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let planner = Planner::new(schema);
        for sql in [
            format!("CAST(x AS {decimal}) > 1"),
            format!("x > {decimal} '1'"),
        ] {
            let error = planner.parse_filter(&sql).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("Decimal precision must be between 1 and 76"),
                "{sql}: {error}"
            );
        }
    }

    #[test]
    fn test_sql_array_literals() {
        let cases = [
            (
                "x = [1, 2, 3]",
                ArrowDataType::List(Arc::new(Field::new("item", ArrowDataType::Int64, true))),
            ),
            (
                "x = [1, 2, 3]",
                ArrowDataType::FixedSizeList(
                    Arc::new(Field::new("item", ArrowDataType::Int64, true)),
                    3,
                ),
            ),
        ];

        for (sql, expected_data_type) in cases {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "x",
                expected_data_type.clone(),
                true,
            )]));
            let planner = Planner::new(schema.clone());
            let expr = planner.parse_filter(sql).unwrap();
            let expr = planner.optimize_expr(expr).unwrap();

            match expr {
                Expr::BinaryExpr(BinaryExpr { right, .. }) => match right.as_ref() {
                    Expr::Literal(value, _) => {
                        assert_eq!(&value.data_type(), &expected_data_type);
                    }
                    _ => panic!("Expected right to be a literal"),
                },
                _ => panic!("Expected binary expression"),
            }
        }
    }

    #[test]
    fn test_sql_between() {
        use arrow_array::{Float64Array, Int32Array, TimestampMicrosecondArray};
        use arrow_schema::{DataType, Field, Schema, TimeUnit};
        use std::sync::Arc;

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Float64, false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
        ]));

        let planner = Planner::new(schema.clone());

        // Test integer BETWEEN
        let expr = planner
            .parse_filter("x BETWEEN CAST(3 AS INT) AND CAST(7 AS INT)")
            .unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        // Create timestamp array with values representing:
        // 2024-01-01 00:00:00 to 2024-01-01 00:00:09 (in microseconds)
        let base_ts = 1704067200000000_i64; // 2024-01-01 00:00:00
        let ts_array = TimestampMicrosecondArray::from_iter_values(
            (0..10).map(|i| base_ts + i * 1_000_000), // Each value is 1 second apart
        );

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..10)) as ArrayRef,
                Arc::new(Float64Array::from_iter_values((0..10).map(|v| v as f64))),
                Arc::new(ts_array),
            ],
        )
        .unwrap();

        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, true, true, true, true, true, false, false
            ])
        );

        // Test NOT BETWEEN
        let expr = planner
            .parse_filter("x NOT BETWEEN CAST(3 AS INT) AND CAST(7 AS INT)")
            .unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                true, true, true, false, false, false, false, false, true, true
            ])
        );

        // Test floating point BETWEEN
        let expr = planner.parse_filter("y BETWEEN 2.5 AND 6.5").unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, true, true, true, true, false, false, false
            ])
        );

        // Test timestamp BETWEEN
        let expr = planner
            .parse_filter(
                "ts BETWEEN timestamp '2024-01-01 00:00:03' AND timestamp '2024-01-01 00:00:07'",
            )
            .unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let predicates = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            predicates.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![
                false, false, false, true, true, true, true, true, false, false
            ])
        );
    }

    // Each expression is meant to select the final 5 rows
    #[rstest]
    #[case::timestamp_s("timestamp_s >= TIMESTAMP '1970-01-01 00:00:05'")]
    #[case::timestamp_ms("timestamp_ms >= TIMESTAMP '1970-01-01 00:00:00.005'")]
    #[case::timestamp_us("timestamp_us >= TIMESTAMP '1970-01-01 00:00:00.000005'")]
    #[case::timestamp_ns("timestamp_ns >= TIMESTAMP '1970-01-01 00:00:00.000005'")]
    #[case::string_timestamp_s("timestamp_s >= '1970-01-01 00:00:05'")]
    #[case::string_timestamp_ms("timestamp_ms >= '1970-01-01 00:00:00.005'")]
    #[case::string_timestamp_us("timestamp_us >= '1970-01-01 00:00:00.000005'")]
    #[case::string_timestamp_ns("timestamp_ns >= '1970-01-01 00:00:00.000005'")]
    // Truncated to microseconds, the string would select every row.
    #[case::string_nanoseconds("timestamp_ns > '1970-01-01 00:00:00.000004999'")]
    fn test_sql_comparison(#[case] expression: &str) {
        // Create a batch with all data types
        let batch: Vec<(&str, ArrayRef)> = vec![
            (
                "timestamp_s",
                Arc::new(TimestampSecondArray::from_iter_values(0..10)),
            ),
            (
                "timestamp_ms",
                Arc::new(TimestampMillisecondArray::from_iter_values(0..10)),
            ),
            (
                "timestamp_us",
                Arc::new(TimestampMicrosecondArray::from_iter_values(0..10)),
            ),
            (
                "timestamp_ns",
                Arc::new(TimestampNanosecondArray::from_iter_values(4995..5005)),
            ),
        ];
        let batch = RecordBatch::try_from_iter(batch).unwrap();

        let planner = Planner::new(batch.schema());

        let expected: ArrayRef = Arc::new(BooleanArray::from_iter(
            std::iter::repeat_n(Some(false), 5).chain(std::iter::repeat_n(Some(true), 5)),
        ));
        // convert to physical expression
        let logical_expr = planner.parse_filter(expression).unwrap();
        let logical_expr = planner.optimize_expr(logical_expr).unwrap();
        let physical_expr = planner.create_physical_expr(&logical_expr).unwrap();

        // Evaluate and assert they have correct results
        let result = physical_expr.evaluate(&batch).unwrap();
        let result = result.into_array(batch.num_rows()).unwrap();
        assert_eq!(&expected, &result, "unexpected result for {}", expression);
    }

    // 12:00:00 to 12:00:05 UTC, which is 07:00:00 to 07:00:05 in New York.
    #[rstest]
    #[case::utc_designator("ts >= TIMESTAMP '2024-01-01T12:00:03Z'", [3, 4, 5])]
    #[case::numeric_offset("ts >= TIMESTAMP '2024-01-01 17:00:03+05:00'", [3, 4, 5])]
    #[case::second_precision("ts = TIMESTAMP(0) '2024-01-01T12:00:02.9Z'", [2])]
    #[case::in_list("ts IN (TIMESTAMP '2024-01-01T12:00:01Z', TIMESTAMP '2024-01-01T12:00:04Z')", [1, 4])]
    #[case::between(
        "ts BETWEEN TIMESTAMP '2024-01-01T11:00:00-01:00' AND TIMESTAMP '2024-01-01T12:00:01Z'",
        [0, 1]
    )]
    #[case::no_offset_is_column_local_time("ts >= TIMESTAMP '2024-01-01 07:00:04'", [4, 5])]
    #[case::string_utc_designator("ts >= '2024-01-01T12:00:03Z'", [3, 4, 5])]
    #[case::string_numeric_offset("ts >= '2024-01-01 17:00:03+05:00'", [3, 4, 5])]
    #[case::string_in_list("ts IN ('2024-01-01T12:00:01Z', '2024-01-01T12:00:04Z')", [1, 4])]
    #[case::string_between(
        "ts BETWEEN '2024-01-01T11:00:00-01:00' AND '2024-01-01T12:00:01Z'",
        [0, 1]
    )]
    #[case::string_no_offset_is_column_local_time("ts >= '2024-01-01 07:00:04'", [4, 5])]
    fn test_sql_comparison_with_zoned_timestamp<const N: usize>(
        #[case] filter: &str,
        #[case] expected_rows: [usize; N],
    ) {
        let start = 1_704_110_400_000_000_i64;
        let ts = TimestampMicrosecondArray::from_iter_values((0..6).map(|i| start + i * 1_000_000))
            .with_timezone("America/New_York");
        let batch = RecordBatch::try_from_iter(vec![("ts", Arc::new(ts) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(filter).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();

        let expected = BooleanArray::from_iter((0..6).map(|i| Some(expected_rows.contains(&i))));
        assert_eq!(result.as_ref(), &expected, "unexpected result for {filter}");
    }

    // 12:00:00 to 12:00:03 UTC, then a null.
    #[rstest]
    #[case::fill_null("coalesce(ts, TIMESTAMP '2024-01-01T12:00:09Z')", [Some(0), Some(1), Some(2), Some(3), Some(9)])]
    #[case::numeric_offset(
        "coalesce(ts, TIMESTAMP '2024-01-01 17:00:09+05:00')",
        [Some(0), Some(1), Some(2), Some(3), Some(9)]
    )]
    #[case::second_precision(
        "coalesce(ts, TIMESTAMP(0) '2024-01-01T12:00:09Z')",
        [Some(0), Some(1), Some(2), Some(3), Some(9)]
    )]
    #[case::nullif("nullif(ts, TIMESTAMP '2024-01-01T12:00:02Z')", [Some(0), Some(1), None, Some(3), None])]
    #[case::greatest(
        "greatest(ts, TIMESTAMP '2024-01-01T12:00:02Z')",
        [Some(2), Some(2), Some(2), Some(3), Some(2)]
    )]
    #[case::comparison(
        "nullif(ts, CASE WHEN ts > TIMESTAMP '2024-01-01T12:00:01Z' THEN ts END)",
        [Some(0), Some(1), None, None, None]
    )]
    fn test_zoned_timestamp_literal_in_function(
        #[case] sql: &str,
        #[case] expected_seconds: [Option<i64>; 5],
        #[values(Some("America/New_York"), Some("UTC"), None)] column_tz: Option<&str>,
    ) {
        let start = 1_704_110_400_000_000_i64;
        let to_micros = |seconds: Option<i64>| seconds.map(|s| start + s * 1_000_000);
        let ts = TimestampMicrosecondArray::from_iter(
            [Some(0), Some(1), Some(2), Some(3), None].map(to_micros),
        )
        .with_timezone_opt(column_tz);
        let column_type = ts.data_type().clone();
        let batch = RecordBatch::try_from_iter(vec![("ts", Arc::new(ts) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());
        let df_schema = DFSchema::try_from(batch.schema().as_ref().clone()).unwrap();

        // Cast to the column's type, as `UpdateBuilder::set` does.
        let expr = planner
            .parse_expr(sql)
            .unwrap()
            .cast_to(&column_type, &df_schema)
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();

        let expected = TimestampMicrosecondArray::from_iter(expected_seconds.map(to_micros))
            .with_timezone_opt(column_tz);
        assert_eq!(result.as_ref(), &expected, "unexpected result for {sql}");
    }

    /// An explicit cast keeps its type when a timestamp literal elsewhere in the
    /// call has the same text. The first argument of `coalesce` is never NULL
    /// for a non-NULL `ts`, so the result must match the explicit cast alone.
    #[rstest]
    fn test_explicit_cast_beside_timestamp_literal_with_same_text(
        #[values("TIMESTAMP(6)", "TIMESTAMP")] precision: &str,
        #[values(Some("America/New_York"), Some("UTC"), None)] column_tz: Option<&str>,
    ) {
        let start = 1_704_110_400_000_000_i64;
        let ts = TimestampMicrosecondArray::from_iter(
            [Some(0), Some(1), Some(2), Some(3), None].map(|s| s.map(|s| start + s * 1_000_000)),
        )
        .with_timezone_opt(column_tz);
        let batch = RecordBatch::try_from_iter(vec![("ts", Arc::new(ts) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());
        let evaluate = |sql: &str| {
            let expr = planner.parse_expr(sql).unwrap();
            let expr = planner.optimize_expr(expr).unwrap();
            planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };

        let text = "'2024-01-01T12:00:02Z'";
        let cast = format!("ts = CAST({text} AS {precision})");
        let expected = evaluate(&format!("coalesce({cast})"));
        for sql in [
            format!("coalesce({cast}, ts = {precision} {text})"),
            format!("coalesce({cast}, ts > {precision} {text})"),
        ] {
            assert_eq!(evaluate(&sql).as_ref(), expected.as_ref(), "{sql}");
        }
    }

    /// A timestamp literal inside a function call names the same instant whatever
    /// quotes its text is written with. 12:00 and 17:00 UTC, so only the first row
    /// is at `2024-01-01T12:00:00Z`.
    #[rstest]
    fn test_timestamp_literal_quote_styles_in_function(
        #[values(
            "$$2024-01-01T12:00:00Z$$",
            "N'2024-01-01T12:00:00Z'",
            "R'2024-01-01T12:00:00Z'"
        )]
        text: &str,
        #[values(Some("America/New_York"), Some("UTC"), None)] column_tz: Option<&str>,
    ) {
        let ts = TimestampMicrosecondArray::from(vec![
            Some(1_704_110_400_000_000),
            Some(1_704_128_400_000_000),
        ])
        .with_timezone_opt(column_tz);
        let batch = RecordBatch::try_from_iter(vec![("ts", Arc::new(ts) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());
        let evaluate = |sql: &str| {
            let expr = planner.parse_expr(sql).unwrap();
            let expr = planner.optimize_expr(expr).unwrap();
            planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
        };

        let single_quoted = evaluate("coalesce(ts = TIMESTAMP '2024-01-01T12:00:00Z', false)");
        let sql = format!("coalesce(ts = TIMESTAMP {text}, false)");
        assert_eq!(evaluate(&sql).as_ref(), single_quoted.as_ref(), "{sql}");
        if column_tz.is_some() {
            assert_eq!(
                evaluate(&sql).as_ref(),
                &BooleanArray::from(vec![true, false]),
                "{sql}"
            );
        }
    }

    #[test]
    fn test_timestamp_with_offset_does_not_cast_zoned_column() {
        let column_type =
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into()));
        let planner = Planner::new(Arc::new(Schema::new(vec![Field::new(
            "ts",
            column_type,
            true,
        )])));

        let expr = planner
            .parse_filter("ts >= TIMESTAMP '2024-01-01T12:00:00Z'")
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();

        assert_eq!(
            expr,
            col("ts").gt_eq(lit(ScalarValue::TimestampMicrosecond(
                Some(1_704_110_400_000_000),
                Some("America/New_York".into())
            )))
        );
    }

    // How `UpdateBuilder::set` turns a value into a column's type.
    #[rstest]
    #[case::zoned_column(Some("America/New_York"))]
    #[case::zoneless_column(None)]
    fn test_timestamp_with_offset_cast_to_column(#[case] column_tz: Option<&str>) {
        let column_type = DataType::Timestamp(TimeUnit::Microsecond, column_tz.map(Arc::from));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "ts",
            column_type.clone(),
            true,
        )]));
        let planner = Planner::new(schema.clone());
        let df_schema = DFSchema::try_from(schema.as_ref().clone()).unwrap();

        let expr = planner
            .parse_expr("TIMESTAMP '2024-01-01T17:00:00+05:00'")
            .unwrap()
            .cast_to(&column_type, &df_schema)
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();

        assert_eq!(
            expr,
            lit(ScalarValue::TimestampMicrosecond(
                Some(1_704_110_400_000_000),
                column_tz.map(Arc::from)
            ))
        );
    }

    #[rstest]
    #[case::date32(Arc::new(arrow_array::Date32Array::from(vec![0, 1])) as ArrayRef)]
    #[case::date64(Arc::new(arrow_array::Date64Array::from(vec![0, 86_400_000])) as ArrayRef)]
    fn test_date_column_comparison(
        #[case] dates: ArrayRef,
        #[values(
            "d = TIMESTAMP '1970-01-01T00:00:00Z'",
            "d = DATE '1970-01-01'",
            "d = '1970-01-01'"
        )]
        filter: &str,
    ) {
        let batch = RecordBatch::try_from_iter(vec![("d", dates)]).unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(filter).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();

        assert_eq!(
            result.as_ref(),
            &BooleanArray::from(vec![Some(true), Some(false)]),
            "unexpected result for {filter}"
        );
    }

    #[rstest]
    #[case::gt("ts > '2024-06-01'", "ts > TIMESTAMP '2024-06-01'")]
    #[case::literal_first("'2024-06-01' < ts", "TIMESTAMP '2024-06-01' < ts")]
    #[case::not("NOT (ts > '2024-06-01')", "NOT (ts > TIMESTAMP '2024-06-01')")]
    #[case::between(
        "ts BETWEEN '2024-06-01' AND '2024-06-30'",
        "ts BETWEEN TIMESTAMP '2024-06-01' AND TIMESTAMP '2024-06-30'"
    )]
    #[case::in_list(
        "ts IN ('2024-06-01', '2024-07-01')",
        "ts IN (TIMESTAMP '2024-06-01', TIMESTAMP '2024-07-01')"
    )]
    fn test_timestamp_string_optimizes_like_typed_literal(
        #[case] filter: &str,
        #[case] typed_filter: &str,
    ) {
        let planner = Planner::new(Arc::new(Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        )])));
        let optimize = |filter| {
            planner
                .optimize_expr(planner.parse_filter(filter).unwrap())
                .unwrap()
        };

        assert_eq!(optimize(filter), optimize(typed_filter));
    }

    /// A string compared with a time column is read as a time of the column's
    /// type, as DataFusion reads it, so the filter matches the SQL one and
    /// compares the bare column with a literal of its own type.
    #[rstest]
    #[case::gt("t > '01:30:00'", [false, false, true, true])]
    #[case::literal_first("'01:30:00' < t", [false, false, true, true])]
    #[case::not("NOT (t > '01:30:00')", [true, true, false, false])]
    #[case::between("t BETWEEN '01:00:00' AND '02:00:00'", [false, true, true, false])]
    #[case::in_list("t IN ('01:00:00', '03:00:00')", [false, true, false, true])]
    #[case::distinct_from("t IS DISTINCT FROM '02:00:00'", [true, true, false, true])]
    fn test_time_string_comparison(
        #[case] filter: &str,
        #[case] expected: [bool; 4],
        #[values(
            DataType::Time32(TimeUnit::Second),
            DataType::Time32(TimeUnit::Millisecond),
            DataType::Time64(TimeUnit::Microsecond),
            DataType::Time64(TimeUnit::Nanosecond)
        )]
        data_type: DataType,
    ) {
        let seconds = [0, 3600, 7200, 10800];
        let times: ArrayRef = match &data_type {
            DataType::Time32(TimeUnit::Second) => {
                Arc::new(Time32SecondArray::from(seconds.to_vec()))
            }
            DataType::Time32(_) => Arc::new(arrow_array::Time32MillisecondArray::from(
                seconds.map(|s| s * 1_000).to_vec(),
            )),
            DataType::Time64(TimeUnit::Microsecond) => {
                Arc::new(arrow_array::Time64MicrosecondArray::from(
                    seconds.map(|s| i64::from(s) * 1_000_000).to_vec(),
                ))
            }
            _ => Arc::new(arrow_array::Time64NanosecondArray::from(
                seconds.map(|s| i64::from(s) * 1_000_000_000).to_vec(),
            )),
        };
        let batch = RecordBatch::try_from_iter(vec![("t", times)]).unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter(filter).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        // BETWEEN and IN expand to comparisons joined by AND / OR.
        if let Expr::BinaryExpr(BinaryExpr { left, op, right }) = &expr
            && !matches!(op, Operator::And | Operator::Or)
        {
            let (column, literal) = match (left.as_ref(), right.as_ref()) {
                (Expr::Column(_), Expr::Literal(value, _)) => (left, value),
                (Expr::Literal(value, _), Expr::Column(_)) => (right, value),
                _ => panic!("{filter} optimizes to {expr}, not a column compared with a literal"),
            };
            assert_eq!(column.as_ref(), &col("t"), "{filter}");
            assert_eq!(literal.data_type(), data_type, "{filter}");
        }
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_ref(),
            &BooleanArray::from(expected.to_vec()) as &dyn Array,
            "{filter} on {data_type}"
        );
    }

    // Only a comparison reads a string as a date or timestamp.
    #[rstest]
    #[case::string_on_integer_column(
        Planner::parse_filter,
        "n > '1'",
        "Received literal Utf8(\"1\") and could not convert to literal of type 'Int64'"
    )]
    #[case::integer_on_timestamp_column(
        Planner::parse_filter,
        "ts > 1",
        "Received literal Int64(1) and could not convert to literal of type 'Timestamp(Microsecond, None)'"
    )]
    #[case::string_concatenated_with_timestamp(
        Planner::parse_expr,
        "ts || 'x'",
        "Received literal Utf8(\"x\") and could not convert to literal of type 'Timestamp(Microsecond, None)'"
    )]
    fn test_unconvertible_literal(
        #[case] parse: fn(&Planner, &str) -> Result<Expr>,
        #[case] expr: &str,
        #[case] message: &str,
    ) {
        let planner = Planner::new(Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
            Field::new("n", DataType::Int64, true),
        ])));

        let error = parse(&planner, expr).unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_unparsable_timestamp_string() {
        let planner = Planner::new(Arc::new(Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        )])));

        // A string compared with a timestamp column is parsed by the optimizer.
        let expr = planner.parse_filter("ts > 'yesterday'").unwrap();
        let error = planner.optimize_expr(expr).unwrap_err();

        assert!(matches!(error, Error::Arrow { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("Error parsing timestamp from 'yesterday'"),
            "{error}"
        );
    }

    #[rstest]
    #[case::plain("st", "st.s1", "st.st.s2")]
    #[case::backtick("st`x", "`st``x`.s1", "`st``x`.st.s2")]
    fn test_columns_in_expr(#[case] root: &str, #[case] child: &str, #[case] nested: &str) {
        let expr = col("s0").gt(lit("value")).and(
            Expr::Column(Column::from_name(root))
                .field("st")
                .field("s2")
                .eq(lit("value"))
                .or(Expr::Column(Column::from_name(root))
                    .field("s1")
                    .in_list(vec![lit("value 1"), lit("value 2")], false)),
        );

        let columns = Planner::column_names_in_expr(&expr);
        let mut expected = vec!["s0", child, nested];
        expected.sort_unstable();
        assert_eq!(columns, expected);

        // A call that names several fields reads all of the first one.
        let args = vec![Expr::Column(Column::from_name(root)), lit("s1"), lit("s2")];
        let several = datafusion_functions::core::get_field().call(args);
        assert_eq!(Planner::column_names_in_expr(&several.field("s3")), [child]);
    }

    #[test]
    fn test_parse_binary_expr() {
        let bin_str = "x'616263'";

        let schema = Arc::new(Schema::new(vec![Field::new(
            "binary",
            DataType::Binary,
            true,
        )]));
        let planner = Planner::new(schema);
        let expr = planner.parse_expr(bin_str).unwrap();
        assert_eq!(
            expr,
            Expr::Literal(ScalarValue::Binary(Some(vec![b'a', b'b', b'c'])), None)
        );
    }

    #[test]
    fn test_lance_context_provider_expr_planners() {
        let ctx_provider = LanceContextProvider::default();
        assert!(!ctx_provider.get_expr_planners().is_empty());
    }

    /// `nvl` and `ifnull` must not change the values that are not NULL.
    #[rstest]
    #[case::uint64(
        Arc::new(UInt64Array::from(vec![Some(u64::MAX), Some((1 << 24) + 1), None])) as ArrayRef,
        "0",
        Arc::new(UInt64Array::from(vec![u64::MAX, (1 << 24) + 1, 0])) as ArrayRef
    )]
    #[case::decimal(
        Arc::new(
            Decimal128Array::from(vec![Some(1_234_567_890_123_456_789_012), Some(10), None])
                .with_precision_and_scale(38, 2)
                .unwrap()
        ) as ArrayRef,
        "0",
        Arc::new(
            Decimal128Array::from(vec![1_234_567_890_123_456_789_012, 10, 0])
                .with_precision_and_scale(38, 2)
                .unwrap()
        ) as ArrayRef
    )]
    #[case::binary(
        Arc::new(BinaryArray::from(vec![Some(b"\xff".as_slice()), Some(b"a".as_slice()), None])) as ArrayRef,
        "X'00'",
        Arc::new(BinaryArray::from(vec![b"\xff".as_slice(), b"a".as_slice(), b"\0".as_slice()])) as ArrayRef
    )]
    #[case::int64(
        Arc::new(Int64Array::from(vec![Some(i64::MAX), Some((1 << 53) + 1), None])) as ArrayRef,
        "0",
        Arc::new(Int64Array::from(vec![i64::MAX, (1 << 53) + 1, 0])) as ArrayRef
    )]
    fn test_nvl_keeps_values(
        #[case] values: ArrayRef,
        #[case] default: &str,
        #[case] expected: ArrayRef,
        #[values("nvl", "ifnull")] function: &str,
    ) {
        let batch = RecordBatch::try_from_iter_with_nullable([("v", values, true)]).unwrap();
        let planner = Planner::new(batch.schema());
        let df_schema = DFSchema::try_from(batch.schema().as_ref().clone()).unwrap();

        // Cast to the column's type, as `UpdateBuilder::set` does.
        let expr = planner
            .parse_expr(&format!("{function}(v, {default})"))
            .unwrap()
            .cast_to(expected.data_type(), &df_schema)
            .unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(&result, &expected);
    }

    /// With a float and a decimal argument, `nvl` stays a float, so the float values that
    /// are not NULL keep their value instead of being rounded to the decimal's scale.
    #[rstest]
    fn test_nvl_float_and_decimal_stays_float(#[values("nvl", "ifnull")] function: &str) {
        let values = Float64Array::from(vec![Some(1e-16), Some(0.125), None]);
        let defaults = Decimal128Array::from(vec![Some(100), Some(200), Some(456)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let batch = RecordBatch::try_from_iter_with_nullable([
            ("v", Arc::new(values) as ArrayRef, true),
            ("d", Arc::new(defaults) as ArrayRef, true),
        ])
        .unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_expr(&format!("{function}(v, d)")).unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_ref(),
            &Float64Array::from(vec![1e-16, 0.125, 4.56])
        );
    }

    #[test]
    fn test_nvl_with_string_returns_text() {
        let values = Int64Array::from(vec![Some(3), None]);
        let batch = RecordBatch::try_from_iter([("v", Arc::new(values) as ArrayRef)]).unwrap();
        let planner = Planner::new(batch.schema());

        let expr = planner.parse_filter("nvl(v, 'none') = 'none'").unwrap();
        let expr = planner.optimize_expr(expr).unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(result.as_ref(), &BooleanArray::from(vec![false, true]));
    }

    #[test]
    fn test_lance_context_provider_resolves_session_functions() {
        let session = crate::exec::new_session_context(&LanceExecutionOptions::default());
        let ctx_provider = LanceContextProvider::new(session.clone());
        assert!(ctx_provider.get_function_meta("contains_tokens").is_some());
        assert!(ctx_provider.get_function_meta("lower").is_some());
        assert!(ctx_provider.get_aggregate_meta("sum").is_some());
        assert!(ctx_provider.get_window_meta("row_number").is_some());
        assert!(ctx_provider.get_function_meta("registered_later").is_none());

        // The provider reads the session's functions instead of a copy, so a
        // function registered on the session afterwards resolves as well.
        session.register_udf(datafusion::logical_expr::create_udf(
            "registered_later",
            vec![DataType::Utf8],
            DataType::Utf8,
            Volatility::Immutable,
            Arc::new(|args: &[ColumnarValue]| Ok(args[0].clone())),
        ));
        assert!(ctx_provider.get_function_meta("registered_later").is_some());
        assert!(
            ctx_provider
                .udf_names()
                .contains(&"registered_later".to_string())
        );
    }

    #[test]
    fn test_planner_with_session_plans_session_functions() {
        let session = crate::exec::new_session_context(&LanceExecutionOptions::default());
        session.register_udf(datafusion::logical_expr::create_udf(
            "echo",
            vec![DataType::Utf8],
            DataType::Utf8,
            Volatility::Immutable,
            Arc::new(|args: &[ColumnarValue]| Ok(args[0].clone())),
        ));
        let batch = arrow_array::record_batch!(("s", Utf8, ["a", "b"])).unwrap();

        let err = Planner::new(batch.schema())
            .parse_expr("echo(s)")
            .unwrap_err();
        assert!(err.to_string().contains("Invalid function 'echo'"), "{err}");

        let planner = Planner::new_with_session(batch.schema(), session);
        let expr = planner.parse_expr("echo(s)").unwrap();
        let physical = planner.create_physical_expr(&expr).unwrap();
        let result = physical.evaluate(&batch).unwrap().into_array(2).unwrap();
        assert_eq!(result.as_ref(), batch.column(0).as_ref());
    }

    #[test]
    fn test_regexp_match_and_non_empty_captions() {
        // Repro for a bug where regexp_match inside an AND chain wasn't coerced to boolean,
        // causing planning/evaluation failures. This should evaluate successfully.
        let schema = Arc::new(Schema::new(vec![
            Field::new("keywords", DataType::Utf8, true),
            Field::new("natural_caption", DataType::Utf8, true),
            Field::new("poetic_caption", DataType::Utf8, true),
        ]));

        let planner = Planner::new(schema.clone());

        let expr = planner
            .parse_filter(
                "regexp_match(keywords, 'Liberty|revolution') AND \
                 (natural_caption IS NOT NULL AND natural_caption <> '' AND \
                  poetic_caption IS NOT NULL AND poetic_caption <> '')",
            )
            .unwrap();

        let physical_expr = planner.create_physical_expr(&expr).unwrap();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![
                    Some("Liberty for all"),
                    Some("peace"),
                    Some("revolution now"),
                    Some("Liberty"),
                    Some("revolutionary"),
                    Some("none"),
                ])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("b"),
                    None,
                    Some(""),
                    Some("c"),
                    Some("d"),
                ])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some("x"),
                    Some(""),
                    Some("y"),
                    Some("z"),
                    None,
                    Some("w"),
                ])) as ArrayRef,
            ],
        )
        .unwrap();

        let result = physical_expr.evaluate(&batch).unwrap();
        assert_eq!(
            result.into_array(0).unwrap().as_ref(),
            &BooleanArray::from(vec![true, false, false, false, false, false])
        );
    }

    #[rstest]
    #[case::bare("regexp_match(name, 'e[12]')", [false, true, true, false, false, false])]
    #[case::is_not_null(
        "regexp_match(name, 'e[12]') IS NOT NULL",
        [false, true, true, false, false, false]
    )]
    #[case::is_null(
        "regexp_match(name, 'e[12]') IS NULL",
        [true, false, false, true, true, true]
    )]
    #[case::not_bare(
        "NOT regexp_match(name, 'e[12]')",
        [true, false, false, true, true, true]
    )]
    #[case::and_bare(
        "regexp_match(name, 'e[12]') AND name <> 'name2'",
        [false, true, false, false, false, false]
    )]
    #[case::or_bare(
        "regexp_match(name, 'e[12]') OR name IS NULL",
        [false, true, true, true, false, false]
    )]
    #[case::not_is_not_null(
        "NOT (regexp_match(name, 'e[12]') IS NOT NULL)",
        [true, false, false, true, true, true]
    )]
    #[case::and_is_null(
        "regexp_match(name, 'e[12]') IS NULL AND name IS NOT NULL",
        [true, false, false, false, true, true]
    )]
    #[case::or_is_not_null(
        "regexp_match(name, 'e[12]') IS NOT NULL OR name IS NULL",
        [false, true, true, true, false, false]
    )]
    fn test_regexp_match_filter_coercion(#[case] filter: &str, #[case] expected: [bool; 6]) {
        let batch = arrow_array::record_batch!((
            "name",
            Utf8,
            [
                Some("name0"),
                Some("name1"),
                Some("name2"),
                None,
                Some("name4"),
                Some("name5")
            ]
        ))
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner.parse_filter(filter).unwrap();
        let physical_expr = planner.create_physical_expr(&expr).unwrap();
        let result = physical_expr.evaluate(&batch).unwrap();

        assert_eq!(
            result.into_array(batch.num_rows()).unwrap().as_ref(),
            &BooleanArray::from(expected.to_vec())
        );
    }

    #[rstest]
    #[case::matches("name ~ 'e[12]'", [Some(false), Some(true), Some(false), None])]
    #[case::imatches("name ~* 'e[12]'", [Some(false), Some(true), Some(true), None])]
    #[case::not_matches("name !~ 'e[12]'", [Some(true), Some(false), Some(true), None])]
    #[case::not_imatches("name !~* 'e[12]'", [Some(true), Some(false), Some(false), None])]
    #[case::negated("NOT name ~ 'e[12]'", [Some(true), Some(false), Some(true), None])]
    fn test_regex_operators(#[case] filter: &str, #[case] expected: [Option<bool>; 4]) {
        let batch = arrow_array::record_batch!((
            "name",
            Utf8,
            [Some("name0"), Some("name1"), Some("NAME2"), None]
        ))
        .unwrap();
        let planner = Planner::new(batch.schema());
        let expr = planner
            .optimize_expr(planner.parse_filter(filter).unwrap())
            .unwrap();
        let result = planner
            .create_physical_expr(&expr)
            .unwrap()
            .evaluate(&batch)
            .unwrap();

        assert_eq!(
            result.into_array(batch.num_rows()).unwrap().as_ref(),
            &BooleanArray::from(expected.to_vec())
        );
    }

    #[rstest]
    #[case::is_not_null("regexp_match(name, 'e[12]') IS NOT NULL")]
    #[case::is_null("regexp_match(name, 'e[12]') IS NULL")]
    #[case::comparison("regexp_match(name, 'e[12]') = regexp_match(name, 'e[12]')")]
    fn test_regexp_match_preserves_value_contexts(#[case] filter: &str) {
        let schema = Arc::new(Schema::new(vec![Field::new("name", DataType::Utf8, true)]));
        let planner = Planner::new(schema);

        assert_eq!(
            planner.parse_filter(filter).unwrap(),
            planner.parse_expr(filter).unwrap()
        );
    }

    #[test]
    fn test_jsonb_literals() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "j",
            DataType::LargeBinary,
            true,
        )]));
        let planner = Planner::new(schema);

        let cases = [
            ("jsonb '{\"key\": \"value\"}'", r#"{"key":"value"}"#),
            ("cast('{\"a\": 1}' as jsonb)", r#"{"a":1}"#),
            ("'{\"a\": 1}'::jsonb", r#"{"a":1}"#),
        ];
        for (sql, expected) in cases {
            let ast = parse_sql_expr(sql).unwrap();
            let expr = planner.parse_sql_expr(&ast).unwrap();
            match expr {
                Expr::Literal(ScalarValue::LargeBinary(Some(bytes)), _) => {
                    assert_eq!(
                        lance_arrow::json::try_decode_json(&bytes).unwrap(),
                        expected,
                        "failed for: {sql}"
                    );
                }
                other => panic!("Expected LargeBinary literal for '{sql}', got: {other:?}"),
            }
        }
    }

    #[test]
    fn test_jsonb_literal_errors() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "j",
            DataType::LargeBinary,
            true,
        )]));
        let planner = Planner::new(schema);

        // Invalid JSON content
        let ast = parse_sql_expr("jsonb 'not valid json'").unwrap();
        let err = planner.parse_sql_expr(&ast).unwrap_err();
        assert!(
            err.to_string().contains("Failed to encode JSONB"),
            "expected JSONB encoding error, got: {err}"
        );

        // CAST with non-literal expression
        let ast = parse_sql_expr("cast(j as jsonb)").unwrap();
        let err = planner.parse_sql_expr(&ast).unwrap_err();
        assert!(
            err.to_string()
                .contains("CAST to JSONB only supports string literals"),
            "got: {err}"
        );
    }
}
