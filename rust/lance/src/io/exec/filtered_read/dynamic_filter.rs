// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! DataFusion dynamic and static physical filter pushdown support for [`FilteredReadExec`].

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema as ArrowSchema, SchemaRef};
use datafusion::common::Column as LogicalColumn;
use datafusion::common::ScalarValue;
use datafusion::common::format::DEFAULT_CAST_OPTIONS;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_expr::{Cast, Expr, Like, Operator, TryCast, expr::InList};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, DynamicFilterTracker,
    DynamicFilterTracking, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal, NotExpr,
    TryCastExpr, lit,
};
use lance_core::{Error, ROW_ADDR, Result, is_system_column};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use tokio::sync::Mutex as AsyncMutex;

use crate::Dataset;
use crate::dataset::fragment_pruning::CachedPruningIndices;
use crate::index::scalar_logical::OpenedScalarIndexCache;

/// Remap every [`Column`] in `expr` by name onto `schema`.
pub(super) fn remap_physical_expr_columns(
    expr: Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
) -> Result<Arc<dyn PhysicalExpr>> {
    Ok(expr
        .transform_up(|node| {
            let Some(column) = node.downcast_ref::<Column>() else {
                return Ok(Transformed::no(node));
            };
            let index = schema.index_of(column.name())?;
            Ok(Transformed::yes(
                Arc::new(Column::new(column.name(), index)) as Arc<dyn PhysicalExpr>,
            ))
        })?
        .data)
}

/// Verify that every [`Column`] referenced in `expr` matches `schema` by both index and name.
pub(super) fn validate_physical_expr_columns(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
) -> bool {
    let mut valid = true;
    let _ = expr.apply(|node| {
        if let Some(column) = node.downcast_ref::<Column>() {
            let matches = schema
                .fields()
                .get(column.index())
                .is_some_and(|field| field.name() == column.name());
            if !matches {
                valid = false;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    valid
}

/// Combine multiple physical predicates into a single conjunction via [`Operator::And`].
pub(super) fn combine_physical_conjuncts(
    filters: &[Arc<dyn PhysicalExpr>],
) -> Option<Arc<dyn PhysicalExpr>> {
    filters.iter().cloned().reduce(|acc, next| {
        Arc::new(BinaryExpr::new(acc, Operator::And, next)) as Arc<dyn PhysicalExpr>
    })
}

fn is_utc_timezone(tz: &str) -> bool {
    matches!(tz, "UTC" | "utc" | "+00:00" | "+0000" | "Z" | "z")
}

/// Feature-independent allowlist of column types that round-trip losslessly across
/// Lance's Substrait protobuf filter wire codec.
fn is_wire_safe_column_type(dt: &DataType) -> bool {
    match dt {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::FixedSizeBinary(_)
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_)
        | DataType::Timestamp(_, None)
        | DataType::Decimal128(_, _) => true,
        DataType::Timestamp(_, Some(tz)) => is_utc_timezone(tz.as_ref()),
        _ => false,
    }
}

/// Upstream `datafusion-substrait` rejects `Date64` literals and drops non-UTC named timezones.
fn is_wire_safe_literal_type(dt: &DataType) -> bool {
    !matches!(dt, DataType::Date64) && is_wire_safe_column_type(dt)
}

/// Cast target types must also exclude `Date64` and non-UTC named-timezone `Timestamp`s
/// so timezone-free text -> named-timezone casts are never altered remotely.
fn is_wire_safe_cast_target_type(dt: &DataType) -> bool {
    !matches!(dt, DataType::Date64) && is_wire_safe_column_type(dt)
}

fn is_floating_data_type(dt: &DataType) -> bool {
    match dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::Dictionary(_, value) => is_floating_data_type(value),
        _ => false,
    }
}

fn has_floating_type(expr: &Arc<dyn PhysicalExpr>, schema: &ArrowSchema) -> bool {
    expr.data_type(schema)
        .map(|dt| is_floating_data_type(&dt))
        .unwrap_or(true)
}

/// Conservative lossless conversion from a static [`PhysicalExpr`] (bound to `output_schema`)
/// to a wire-safe logical [`Expr`]. Returns `None` for dynamic filters, opaque UDFs, or
/// any expression containing types outside the wire-safe allowlist.
pub(super) fn physical_expr_to_logical_expr(
    expr: &Arc<dyn PhysicalExpr>,
    output_schema: &ArrowSchema,
) -> Option<Expr> {
    if expr.downcast_ref::<DynamicFilterPhysicalExpr>().is_some() {
        return None;
    }
    if let Some(column) = expr.downcast_ref::<Column>() {
        let field = output_schema.fields().get(column.index())?;
        if field.name() != column.name() {
            return None;
        }
        return Some(Expr::Column(LogicalColumn::new_unqualified(column.name())));
    }
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        if !is_wire_safe_literal_type(&literal.value().data_type()) {
            return None;
        }
        return Some(Expr::Literal(literal.value().clone(), None));
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        let op @ (Operator::Eq
        | Operator::NotEq
        | Operator::Lt
        | Operator::LtEq
        | Operator::Gt
        | Operator::GtEq
        | Operator::And
        | Operator::Or
        | Operator::IsDistinctFrom
        | Operator::IsNotDistinctFrom) = *binary.op()
        else {
            return None;
        };
        // Lance's `signed_zero` planner rewrite alters NaN sign-bit ordering relative to
        // DataFusion's physical float comparison (e.g. rewriting `x < c` to `x >= -inf AND x < c`).
        // Decline static pushdown for floating-point comparisons so DataFusion's FilterExec
        // preserves exact physical comparison semantics.
        if !matches!(op, Operator::And | Operator::Or)
            && (has_floating_type(binary.left(), output_schema)
                || has_floating_type(binary.right(), output_schema))
        {
            return None;
        }
        let left = physical_expr_to_logical_expr(binary.left(), output_schema)?;
        let right = physical_expr_to_logical_expr(binary.right(), output_schema)?;
        return Some(Expr::BinaryExpr(datafusion_expr::BinaryExpr::new(
            Box::new(left),
            op,
            Box::new(right),
        )));
    }
    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        let inner = physical_expr_to_logical_expr(not.arg(), output_schema)?;
        return Some(Expr::Not(Box::new(inner)));
    }
    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        let inner = physical_expr_to_logical_expr(is_null.arg(), output_schema)?;
        return Some(Expr::IsNull(Box::new(inner)));
    }
    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        let inner = physical_expr_to_logical_expr(is_not_null.arg(), output_schema)?;
        return Some(Expr::IsNotNull(Box::new(inner)));
    }
    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        if has_floating_type(in_list.expr(), output_schema) {
            return None;
        }
        let target = physical_expr_to_logical_expr(in_list.expr(), output_schema)?;
        let mut items = Vec::with_capacity(in_list.list().len());
        for item in in_list.list() {
            let literal = item.downcast_ref::<Literal>()?;
            if !is_wire_safe_literal_type(&literal.value().data_type()) {
                return None;
            }
            items.push(Expr::Literal(literal.value().clone(), None));
        }
        return Some(Expr::InList(InList::new(
            Box::new(target),
            items,
            in_list.negated(),
        )));
    }
    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        let target = physical_expr_to_logical_expr(like.expr(), output_schema)?;
        let pattern = physical_expr_to_logical_expr(like.pattern(), output_schema)?;
        return Some(Expr::Like(Like::new(
            like.negated(),
            Box::new(target),
            Box::new(pattern),
            None,
            like.case_insensitive(),
        )));
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        // Logical `Expr::Cast` reconstructs DataFusion's `DEFAULT_CAST_OPTIONS` (`safe: false`).
        // Decline static pushdown when physical cast options differ (e.g. `safe: true` or custom
        // format options) so malformed inputs never turn from NULL into an execution error.
        if cast.cast_options() != &DEFAULT_CAST_OPTIONS
            || !is_wire_safe_cast_target_type(cast.cast_type())
        {
            return None;
        }
        let inner = physical_expr_to_logical_expr(cast.expr(), output_schema)?;
        return Some(Expr::Cast(Cast::new(
            Box::new(inner),
            cast.cast_type().clone(),
        )));
    }
    if let Some(try_cast) = expr.downcast_ref::<TryCastExpr>() {
        if !is_wire_safe_cast_target_type(try_cast.cast_type()) {
            return None;
        }
        let inner = physical_expr_to_logical_expr(try_cast.expr(), output_schema)?;
        return Some(Expr::TryCast(TryCast::new(
            Box::new(inner),
            try_cast.cast_type().clone(),
        )));
    }
    None
}

/// Check that every column referenced by `logical_expr` exists in `dataset_schema`
/// (rejecting virtual/system columns such as `_rowid`, `_rowaddr`, `_fragid`) and has
/// a wire-safe column type. Unrelated columns on `dataset_schema` (such as
/// `FixedSizeList` vector columns or `Float16` columns) do NOT block scalar filters.
pub(super) fn is_wire_safe_static_filter(
    logical_expr: &Expr,
    dataset_schema: &ArrowSchema,
) -> bool {
    logical_expr.column_refs().into_iter().all(|column| {
        if is_system_column(&column.name) {
            return false;
        }
        dataset_schema
            .field_with_name(&column.name)
            .ok()
            .is_some_and(|field| is_wire_safe_column_type(field.data_type()))
    })
}

/// Soundness guard against upstream DataFusion 55.3.0 `AggregateExec` dynamic filter bugs:
/// `AggregateExec` publishes pure strict `<` / `>` disjunctions (including projection-remapped
/// forms like `CAST(a AS BIGINT) < 1`) that omit NULL-valued, `FILTER`-clause, or expression-keyed
/// sibling accumulators. `HashJoinExec` (`>=`/`<=`/`AND`/`IN`/`HashTableLookupExpr`/`CaseExpr`/
/// `lit(false)`/`OR key IS NULL`) and distinguishable `SortExec` TopK (`NULLS FIRST` `IsNullExpr`,
/// multi-column `And`/`Eq`) are never pure strict `<` / `>` disjunctions.
fn is_pure_disjunctive_strict_range(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    match binary.op() {
        Operator::Or => {
            is_pure_disjunctive_strict_range(binary.left())
                && is_pure_disjunctive_strict_range(binary.right())
        }
        Operator::Lt | Operator::Gt => {
            let left_is_lit = binary.left().downcast_ref::<Literal>().is_some();
            let right_is_lit = binary.right().downcast_ref::<Literal>().is_some();
            left_is_lit || right_is_lit
        }
        _ => false,
    }
}

/// Unwrap every [`DynamicFilterPhysicalExpr`] inside `expr` through the soundness guard,
/// replacing any pure strict `<` / `>` disjunction snapshot with `lit(true)`.
pub(super) fn resolve_safe_dynamic_snapshot(
    expr: &Arc<dyn PhysicalExpr>,
) -> Result<Arc<dyn PhysicalExpr>> {
    Ok(expr
        .clone()
        .transform_up(|node| {
            let Some(dynamic) = node.downcast_ref::<DynamicFilterPhysicalExpr>() else {
                return Ok(Transformed::no(node));
            };
            let snapshot = dynamic.current()?;
            if is_pure_disjunctive_strict_range(&snapshot) {
                return Ok(Transformed::yes(lit(true)));
            }
            let resolved = resolve_safe_dynamic_snapshot(&snapshot)?;
            Ok(Transformed::yes(resolved))
        })?
        .data)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrivialBool {
    True,
    False,
    Dynamic,
}

fn classify_trivial_bool(expr: &Arc<dyn PhysicalExpr>) -> TrivialBool {
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        return match literal.value() {
            ScalarValue::Boolean(Some(true)) => TrivialBool::True,
            ScalarValue::Boolean(Some(false)) | ScalarValue::Boolean(None) => TrivialBool::False,
            _ => TrivialBool::Dynamic,
        };
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        match binary.op() {
            Operator::And => {
                let left = classify_trivial_bool(binary.left());
                let right = classify_trivial_bool(binary.right());
                return match (left, right) {
                    (TrivialBool::False, _) | (_, TrivialBool::False) => TrivialBool::False,
                    (TrivialBool::True, TrivialBool::True) => TrivialBool::True,
                    _ => TrivialBool::Dynamic,
                };
            }
            Operator::Or => {
                let left = classify_trivial_bool(binary.left());
                let right = classify_trivial_bool(binary.right());
                return match (left, right) {
                    (TrivialBool::True, _) | (_, TrivialBool::True) => TrivialBool::True,
                    (TrivialBool::False, TrivialBool::False) => TrivialBool::False,
                    _ => TrivialBool::Dynamic,
                };
            }
            _ => {}
        }
    }
    TrivialBool::Dynamic
}

/// Evaluate the post-projection dynamic filter conjunction on `batch` (already matching
/// `FilteredReadExec::schema()`), short-circuiting trivial `AlwaysTrue` / `AlwaysFalse`
/// snapshots and applying the `AggregateExec` soundness guard.
pub(super) fn apply_dynamic_batch_filter(
    batch: RecordBatch,
    dynamic_conjunction: &Arc<dyn PhysicalExpr>,
) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    let resolved = resolve_safe_dynamic_snapshot(dynamic_conjunction)?;
    match classify_trivial_bool(&resolved) {
        TrivialBool::True => Ok(batch),
        TrivialBool::False => Ok(RecordBatch::new_empty(batch.schema())),
        TrivialBool::Dynamic => datafusion_physical_plan::filter::batch_filter(&batch, &resolved)
            .map_err(|e| {
                Error::execution(format!(
                    "Error applying dynamic filter expression to batch: {e}"
                ))
            }),
    }
}

/// Classification of an unwrapped snapshot for execute-time whole-fragment pruning.
#[derive(Debug, Clone)]
pub(super) enum SnapshotPruning {
    AlwaysTrue,
    AlwaysFalse,
    Expr(Expr),
}

enum ExtractedPredicate {
    AlwaysTrue { exact: bool },
    AlwaysFalse { exact: bool },
    Opaque,
    Expr { expr: Expr, exact: bool },
}

impl ExtractedPredicate {
    fn into_inexact(self) -> Self {
        match self {
            Self::AlwaysTrue { .. } => Self::AlwaysTrue { exact: false },
            Self::AlwaysFalse { .. } => Self::AlwaysFalse { exact: false },
            Self::Opaque => Self::Opaque,
            Self::Expr { expr, .. } => Self::Expr { expr, exact: false },
        }
    }
}

fn extract_prunable_value(
    expr: &Arc<dyn PhysicalExpr>,
    output_schema: &ArrowSchema,
    dataset_schema: &ArrowSchema,
) -> Option<Expr> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        let field = output_schema.fields().get(column.index())?;
        if field.name() != column.name() {
            return None;
        }
        // Only columns backed by dataset storage (or `_rowaddr`) can be sent to
        // `Dataset::fragment_pruning`. Synthetic columns like `_fragid` return `None`.
        if column.name() != ROW_ADDR && dataset_schema.field_with_name(column.name()).is_err() {
            return None;
        }
        return Some(Expr::Column(LogicalColumn::new_unqualified(column.name())));
    }
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        return Some(Expr::Literal(literal.value().clone(), None));
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        if cast.cast_options() != &DEFAULT_CAST_OPTIONS {
            return None;
        }
        let inner = extract_prunable_value(cast.expr(), output_schema, dataset_schema)?;
        return Some(Expr::Cast(Cast::new(
            Box::new(inner),
            cast.cast_type().clone(),
        )));
    }
    if let Some(try_cast) = expr.downcast_ref::<TryCastExpr>() {
        let inner = extract_prunable_value(try_cast.expr(), output_schema, dataset_schema)?;
        return Some(Expr::TryCast(TryCast::new(
            Box::new(inner),
            try_cast.cast_type().clone(),
        )));
    }
    None
}

fn extract_predicate(
    expr: &Arc<dyn PhysicalExpr>,
    output_schema: &ArrowSchema,
    dataset_schema: &ArrowSchema,
) -> ExtractedPredicate {
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        return match literal.value() {
            ScalarValue::Boolean(Some(true)) => ExtractedPredicate::AlwaysTrue { exact: true },
            ScalarValue::Boolean(Some(false)) => ExtractedPredicate::AlwaysFalse { exact: true },
            // In SQL 3-valued logic, NULL is falsy in filter context, but NOT(NULL) is still
            // NULL (falsy), not true — mark inexact so NotExpr never inverts it to AlwaysTrue.
            ScalarValue::Boolean(None) => ExtractedPredicate::AlwaysFalse { exact: false },
            _ => ExtractedPredicate::Opaque,
        };
    }

    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        match *binary.op() {
            Operator::And => {
                let left = extract_predicate(binary.left(), output_schema, dataset_schema);
                let right = extract_predicate(binary.right(), output_schema, dataset_schema);
                return match (left, right) {
                    (ExtractedPredicate::AlwaysFalse { exact: true }, _)
                    | (_, ExtractedPredicate::AlwaysFalse { exact: true }) => {
                        ExtractedPredicate::AlwaysFalse { exact: true }
                    }
                    (ExtractedPredicate::AlwaysFalse { exact: false }, _)
                    | (_, ExtractedPredicate::AlwaysFalse { exact: false }) => {
                        ExtractedPredicate::AlwaysFalse { exact: false }
                    }
                    (ExtractedPredicate::AlwaysTrue { exact: true }, other)
                    | (other, ExtractedPredicate::AlwaysTrue { exact: true }) => other,
                    (
                        ExtractedPredicate::AlwaysTrue { exact: false }
                        | ExtractedPredicate::Opaque,
                        other,
                    )
                    | (
                        other,
                        ExtractedPredicate::AlwaysTrue { exact: false }
                        | ExtractedPredicate::Opaque,
                    ) => other.into_inexact(),
                    (
                        ExtractedPredicate::Expr {
                            expr: le,
                            exact: el,
                        },
                        ExtractedPredicate::Expr {
                            expr: re,
                            exact: er,
                        },
                    ) => ExtractedPredicate::Expr {
                        expr: le.and(re),
                        exact: el && er,
                    },
                };
            }
            Operator::Or => {
                let left = extract_predicate(binary.left(), output_schema, dataset_schema);
                let right = extract_predicate(binary.right(), output_schema, dataset_schema);
                return match (left, right) {
                    (ExtractedPredicate::AlwaysTrue { exact: true }, _)
                    | (_, ExtractedPredicate::AlwaysTrue { exact: true }) => {
                        ExtractedPredicate::AlwaysTrue { exact: true }
                    }
                    (
                        ExtractedPredicate::AlwaysTrue { exact: false }
                        | ExtractedPredicate::Opaque,
                        _,
                    )
                    | (
                        _,
                        ExtractedPredicate::AlwaysTrue { exact: false }
                        | ExtractedPredicate::Opaque,
                    ) => ExtractedPredicate::AlwaysTrue { exact: false },
                    (ExtractedPredicate::AlwaysFalse { exact: true }, other)
                    | (other, ExtractedPredicate::AlwaysFalse { exact: true }) => other,
                    (ExtractedPredicate::AlwaysFalse { exact: false }, other)
                    | (other, ExtractedPredicate::AlwaysFalse { exact: false }) => {
                        other.into_inexact()
                    }
                    (
                        ExtractedPredicate::Expr {
                            expr: le,
                            exact: el,
                        },
                        ExtractedPredicate::Expr {
                            expr: re,
                            exact: er,
                        },
                    ) => ExtractedPredicate::Expr {
                        expr: le.or(re),
                        exact: el && er,
                    },
                };
            }
            op @ (Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq) => {
                // Decline float comparison pruning: Lance's `signed_zero` rewrite adds `x >= -inf`
                // to upper bounds, which can exclude fragments containing negative NaNs even though
                // DataFusion's physical float comparison accepts them.
                if has_floating_type(binary.left(), output_schema)
                    || has_floating_type(binary.right(), output_schema)
                {
                    return ExtractedPredicate::Opaque;
                }
                let Some(left) =
                    extract_prunable_value(binary.left(), output_schema, dataset_schema)
                else {
                    return ExtractedPredicate::Opaque;
                };
                let Some(right) =
                    extract_prunable_value(binary.right(), output_schema, dataset_schema)
                else {
                    return ExtractedPredicate::Opaque;
                };
                return ExtractedPredicate::Expr {
                    expr: Expr::BinaryExpr(datafusion_expr::BinaryExpr::new(
                        Box::new(left),
                        op,
                        Box::new(right),
                    )),
                    exact: true,
                };
            }
            _ => return ExtractedPredicate::Opaque,
        }
    }

    if let Some(case_expr) = expr.downcast_ref::<CaseExpr>() {
        // Conservative OR-union over every `THEN` branch and `ELSE` expression
        // (e.g. Partitioned `HashJoinExec` publishing per-partition bounds via CASE).
        // Because WHEN conditions are dropped, the result is strictly an over-approximation
        // (`exact: false`) and must never be inverted by an enclosing `NotExpr`.
        let mut combined = ExtractedPredicate::AlwaysFalse { exact: false };
        let branches = case_expr
            .when_then_expr()
            .iter()
            .map(|(_, then_expr)| then_expr)
            .chain(case_expr.else_expr());
        for branch in branches {
            match extract_predicate(branch, output_schema, dataset_schema) {
                ExtractedPredicate::AlwaysTrue { .. } | ExtractedPredicate::Opaque => {
                    return ExtractedPredicate::AlwaysTrue { exact: false };
                }
                ExtractedPredicate::AlwaysFalse { .. } => {}
                ExtractedPredicate::Expr {
                    expr: branch_expr, ..
                } => {
                    combined = match combined {
                        ExtractedPredicate::AlwaysFalse { .. } => ExtractedPredicate::Expr {
                            expr: branch_expr,
                            exact: false,
                        },
                        ExtractedPredicate::Expr { expr: prev, .. } => ExtractedPredicate::Expr {
                            expr: prev.or(branch_expr),
                            exact: false,
                        },
                        _ => unreachable!(),
                    };
                }
            }
        }
        return combined;
    }

    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        if in_list.negated() || has_floating_type(in_list.expr(), output_schema) {
            return ExtractedPredicate::Opaque;
        }
        if in_list.is_empty() {
            return ExtractedPredicate::AlwaysFalse { exact: true };
        }
        let Some(target) = extract_prunable_value(in_list.expr(), output_schema, dataset_schema)
        else {
            return ExtractedPredicate::Opaque;
        };
        let mut literals = Vec::with_capacity(in_list.list().len());
        for item in in_list.list() {
            let Some(literal) = item.downcast_ref::<Literal>() else {
                return ExtractedPredicate::Opaque;
            };
            literals.push(Expr::Literal(literal.value().clone(), None));
        }
        return ExtractedPredicate::Expr {
            expr: Expr::InList(InList::new(Box::new(target), literals, false)),
            exact: true,
        };
    }

    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        return match extract_prunable_value(is_null.arg(), output_schema, dataset_schema) {
            Some(inner) => ExtractedPredicate::Expr {
                expr: Expr::IsNull(Box::new(inner)),
                exact: true,
            },
            None => ExtractedPredicate::Opaque,
        };
    }

    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        return match extract_prunable_value(is_not_null.arg(), output_schema, dataset_schema) {
            Some(inner) => ExtractedPredicate::Expr {
                expr: Expr::IsNotNull(Box::new(inner)),
                exact: true,
            },
            None => ExtractedPredicate::Opaque,
        };
    }

    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        let Some(target) = extract_prunable_value(like.expr(), output_schema, dataset_schema)
        else {
            return ExtractedPredicate::Opaque;
        };
        let Some(pattern) = extract_prunable_value(like.pattern(), output_schema, dataset_schema)
        else {
            return ExtractedPredicate::Opaque;
        };
        return ExtractedPredicate::Expr {
            expr: Expr::Like(Like::new(
                like.negated(),
                Box::new(target),
                Box::new(pattern),
                None,
                like.case_insensitive(),
            )),
            exact: true,
        };
    }

    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        // Only negate when inner extraction is exact (`original <=> extracted`). Negating an
        // over-approximation (e.g. `NOT(opaque OR k = 1)` -> `NOT(AlwaysTrue)` -> `AlwaysFalse`)
        // would invert the implication and silently drop matching fragments.
        return match extract_predicate(not.arg(), output_schema, dataset_schema) {
            ExtractedPredicate::AlwaysTrue { exact: true } => {
                ExtractedPredicate::AlwaysFalse { exact: true }
            }
            ExtractedPredicate::AlwaysFalse { exact: true } => {
                ExtractedPredicate::AlwaysTrue { exact: true }
            }
            ExtractedPredicate::Expr {
                expr: inner,
                exact: true,
            } => ExtractedPredicate::Expr {
                expr: Expr::Not(Box::new(inner)),
                exact: true,
            },
            _ => ExtractedPredicate::Opaque,
        };
    }

    ExtractedPredicate::Opaque
}

/// Extract a sound, sargable logical expression from an already-unwrapped safe snapshot.
pub(super) fn extract_prunable_expr(
    safe_snapshot: &Arc<dyn PhysicalExpr>,
    output_schema: &ArrowSchema,
    dataset_schema: &ArrowSchema,
) -> SnapshotPruning {
    match extract_predicate(safe_snapshot, output_schema, dataset_schema) {
        ExtractedPredicate::AlwaysTrue { .. } | ExtractedPredicate::Opaque => {
            SnapshotPruning::AlwaysTrue
        }
        ExtractedPredicate::AlwaysFalse { .. } => SnapshotPruning::AlwaysFalse,
        ExtractedPredicate::Expr { expr, .. } => SnapshotPruning::Expr(expr),
    }
}

struct PrunerRefreshState {
    pruning_cache: Option<CachedPruningIndices>,
}

/// Thread-safe execute-time whole-fragment pruner driven by pushed dynamic filters.
///
/// Subscribes via [`DynamicFilterTracking::classify`] before taking the initial snapshot
/// so concurrent updates during planning are never missed. On `Watching` filters,
/// [`Self::fragment_may_match`] polls [`DynamicFilterTracker::changed`] under a short-lived
/// synchronous lock (always dropped before any `.await`) and lazily reuses cached
/// `PruningIndices` metadata across generation updates.
pub(super) async fn non_manifest_fragment_bitmap(
    dataset: &Dataset,
    explicit_fragments: Option<&[Fragment]>,
) -> Result<RoaringBitmap> {
    let mut unverified = RoaringBitmap::new();
    let Some(fragments) = explicit_fragments else {
        return Ok(unverified);
    };
    let current_fragments = dataset.load_all_fragments().await?;
    let current_fragments: HashMap<u64, &Fragment> = current_fragments
        .iter()
        .map(|fragment| (fragment.id, fragment))
        .collect();
    for fragment in fragments {
        // Conservatively retain explicit descriptors whose ID is absent from the
        // current manifest OR whose descriptor differs (e.g. an older fragment
        // snapshot with the same ID prior to partial deletions or index rebuild).
        let matches_current = current_fragments
            .get(&fragment.id)
            .is_some_and(|current| *current == fragment);
        if !matches_current {
            unverified.insert(fragment.id as u32);
        }
    }
    Ok(unverified)
}

pub(super) struct DynamicFragmentPruner {
    dataset: Arc<Dataset>,
    output_schema: SchemaRef,
    dataset_schema: Arc<ArrowSchema>,
    conjunction: Arc<dyn PhysicalExpr>,
    use_scalar_index: bool,
    ignored_scalar_index_names: Arc<HashSet<String>>,
    non_manifest_fragments: RoaringBitmap,
    opened_indices: OpenedScalarIndexCache,
    tracker: StdMutex<Option<DynamicFilterTracker>>,
    cached_candidates: StdRwLock<Option<Arc<RoaringBitmap>>>,
    refresh_state: AsyncMutex<PrunerRefreshState>,
}

impl DynamicFragmentPruner {
    /// Construct a pruner and return `(pruner, is_watching)`.
    /// Subscribes to [`DynamicFilterTracking::classify`] before any snapshot is taken.
    pub(super) async fn new(
        dataset: Arc<Dataset>,
        output_schema: SchemaRef,
        conjunction: Arc<dyn PhysicalExpr>,
        use_scalar_index: bool,
        ignored_scalar_index_names: Arc<HashSet<String>>,
        explicit_fragments: Option<&[Fragment]>,
        opened_indices: OpenedScalarIndexCache,
    ) -> Result<(Self, bool)> {
        let dataset_schema = Arc::new(ArrowSchema::from(dataset.schema()));
        let non_manifest_fragments =
            non_manifest_fragment_bitmap(dataset.as_ref(), explicit_fragments).await?;
        let tracking = DynamicFilterTracking::classify(&conjunction);
        let tracker = match tracking {
            DynamicFilterTracking::Watching(tracker) => Some(tracker),
            DynamicFilterTracking::AllComplete | DynamicFilterTracking::Static => None,
        };
        let is_watching = tracker.is_some();
        let pruner = Self {
            dataset,
            output_schema,
            dataset_schema,
            conjunction,
            use_scalar_index,
            ignored_scalar_index_names,
            non_manifest_fragments,
            opened_indices,
            tracker: StdMutex::new(tracker),
            cached_candidates: StdRwLock::new(None),
            refresh_state: AsyncMutex::new(PrunerRefreshState {
                pruning_cache: None,
            }),
        };
        Ok((pruner, is_watching))
    }

    async fn evaluate_current_snapshot(
        &self,
        state: &mut PrunerRefreshState,
    ) -> Result<Option<Arc<RoaringBitmap>>> {
        let safe_snapshot = resolve_safe_dynamic_snapshot(&self.conjunction)?;
        match extract_prunable_expr(&safe_snapshot, &self.output_schema, &self.dataset_schema) {
            SnapshotPruning::AlwaysTrue => Ok(None),
            SnapshotPruning::AlwaysFalse => Ok(Some(Arc::new(RoaringBitmap::new()))),
            SnapshotPruning::Expr(logical_expr) => {
                let mut candidates = self
                    .dataset
                    .candidate_fragment_ids_for_expr_cached(
                        &logical_expr,
                        self.use_scalar_index,
                        self.ignored_scalar_index_names.as_ref(),
                        &mut state.pruning_cache,
                        Some(&self.opened_indices),
                    )
                    .await?;
                // Conservatively retain explicit fragment descriptors not present in the
                // current manifest (which `candidate_fragment_ids_for_expr_cached` never sees).
                candidates |= &self.non_manifest_fragments;
                Ok(Some(Arc::new(candidates)))
            }
        }
    }

    /// Evaluate the initial snapshot before planning/opening fragments.
    /// Returns `Ok(None)` when no pruning applies (`AlwaysTrue`), or `Ok(Some(bitmap))`
    /// with the candidate fragment IDs (empty bitmap for `AlwaysFalse`).
    pub(super) async fn initial_candidates(&self) -> Result<Option<Arc<RoaringBitmap>>> {
        let mut state = self.refresh_state.lock().await;
        let candidates = self.evaluate_current_snapshot(&mut state).await?;
        *self.cached_candidates.write().unwrap() = candidates.clone();
        Ok(candidates)
    }

    /// Check whether `fragment_id` may still contain matching rows under the latest
    /// dynamic filter snapshot, refreshing cached candidates whenever the producer
    /// advances its generation.
    pub(super) async fn fragment_may_match(&self, fragment_id: u32) -> Result<bool> {
        let changed = {
            let mut guard = self.tracker.lock().unwrap();
            guard.as_mut().is_some_and(DynamicFilterTracker::changed)
        };
        if !changed {
            let cached = self.cached_candidates.read().unwrap().clone();
            return Ok(cached.is_none_or(|candidates| candidates.contains(fragment_id)));
        }

        let mut state = self.refresh_state.lock().await;
        let candidates = self.evaluate_current_snapshot(&mut state).await?;
        *self.cached_candidates.write().unwrap() = candidates.clone();
        Ok(candidates.is_none_or(|candidates| candidates.contains(fragment_id)))
    }
}
