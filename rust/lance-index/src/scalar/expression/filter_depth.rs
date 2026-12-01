// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion_common::{
    DataFusionError,
    tree_node::{Transformed, TreeNode, TreeNodeRecursion},
};
use datafusion_expr::{BinaryExpr, Expr, Operator, lit};
use lance_core::{Error, Result};

// Scalar index evaluation recursively polls child futures. Keep its depth
// budget independent of the logical expressions used for row refinement.
pub(super) const MAX_SCALAR_INDEX_DEPTH: usize = 64;

// Allow existing comparison chains while bounding recursion in DataFusion.
pub(super) const MAX_FILTER_DEPTH: usize = 256;

pub(super) fn exceeds_filter_depth(expr: &Expr, limit: usize) -> Result<bool> {
    let mut pending = vec![(expr, 1)];
    while let Some((expr, depth)) = pending.pop() {
        if depth > limit {
            return Ok(true);
        }
        expr.apply_children(|child| {
            pending.push((child, depth + 1));
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    Ok(false)
}

/// Move the immediate children out of an expression, retaining its shape so
/// the same variant can be rebuilt around normalized children.
fn take_filter_children(expr: Expr, children: &mut Vec<Expr>) -> Result<Expr> {
    Ok(expr
        .map_children(|child| {
            children.push(child);
            Ok(Transformed::yes(lit(false)))
        })?
        .data)
}

fn rebuild_boolean_region(mut operands: Vec<Expr>, op: Operator) -> Result<Expr> {
    while operands.len() > 1 {
        let mut next = Vec::with_capacity(operands.len().div_ceil(2));
        let mut pairs = operands.into_iter();
        while let Some(left) = pairs.next() {
            next.push(match pairs.next() {
                Some(right) => {
                    Expr::BinaryExpr(BinaryExpr::new(Box::new(left), op, Box::new(right)))
                }
                None => left,
            });
        }
        operands = next;
    }
    operands
        .pop()
        .ok_or_else(|| Error::internal("empty boolean region"))
}

/// Reassociate only contiguous AND or OR regions, preserving operand order
/// and SQL three-valued logic. Visit other expressions without changing
/// their grouping. A deep input is never cloned or dropped recursively.
pub(super) fn normalize_filter(expr: Expr) -> Result<Expr> {
    // Start balancing at the lower index budget so an indexable AND or OR
    // chain still fits when it is turned into a scalar index tree.
    if !exceeds_filter_depth(&expr, MAX_SCALAR_INDEX_DEPTH)? {
        return Ok(expr);
    }

    enum Step {
        Visit(Expr),
        Boolean(Operator, usize),
        Restore(Expr, usize),
    }

    let mut steps = vec![Step::Visit(expr)];
    let mut normalized = Vec::new();
    while let Some(step) = steps.pop() {
        match step {
            Step::Visit(expr) => {
                let mut children = Vec::new();
                match expr {
                    Expr::BinaryExpr(binary)
                        if matches!(binary.op, Operator::And | Operator::Or) =>
                    {
                        let op = binary.op;
                        let mut region = vec![binary.right, binary.left];
                        while let Some(operand) = region.pop() {
                            match *operand {
                                Expr::BinaryExpr(nested) if nested.op == op => {
                                    region.push(nested.right);
                                    region.push(nested.left);
                                }
                                other => children.push(other),
                            }
                        }
                        steps.push(Step::Boolean(op, children.len()));
                    }
                    other => {
                        let shape = take_filter_children(other, &mut children)?;
                        steps.push(Step::Restore(shape, children.len()));
                    }
                }
                steps.extend(children.into_iter().rev().map(Step::Visit));
            }
            Step::Boolean(op, count) => {
                let operands = normalized.split_off(normalized.len() - count);
                normalized.push(rebuild_boolean_region(operands, op)?);
            }
            Step::Restore(shape, count) => {
                let child_start = normalized.len() - count;
                let expr = {
                    let mut children = normalized.drain(child_start..);
                    shape.map_children(|_| {
                        children.next().map(Transformed::yes).ok_or_else(|| {
                            DataFusionError::Internal("missing normalized filter child".into())
                        })
                    })?
                };
                normalized.push(expr.data);
            }
        }
    }
    let expr = normalized
        .pop()
        .ok_or_else(|| Error::internal("missing normalized filter"))?;
    if exceeds_filter_depth(&expr, MAX_FILTER_DEPTH)? {
        let mut pending = vec![expr];
        while let Some(expr) = pending.pop() {
            take_filter_children(expr, &mut pending)?;
        }
        return Err(Error::invalid_input(format!(
            "filter nesting exceeds {MAX_FILTER_DEPTH} levels after balancing AND/OR expressions"
        )));
    }
    Ok(expr)
}
