// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Leaves out of a read the struct children that the projection above it never uses.
//!
//! DataFusion prunes top-level columns only. For `SELECT image['path']` it asks
//! the table for all of `image` and extracts `path` in a [`ProjectionExec`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::Schema as ArrowSchema;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::error::Result as DataFusionResult;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_physical_expr::expressions::{Column, Literal};
use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion_physical_plan::projection::ProjectionExec;
use lance_core::datatypes::{Field, OnMissing};

use super::FilteredReadExec;

/// How the expressions of a projection use one top-level column.
#[derive(Default)]
struct ColumnUse {
    /// Some expression reads the column itself, so all of it is needed.
    is_whole: bool,
    /// The fields that the subfield accesses need.
    field_ids: HashSet<i32>,
}

impl FilteredReadExec {
    /// Rewrites `projection`, whose input is this read, to read only the struct
    /// children it accesses. Returns `None` when it needs everything that is read.
    pub(super) fn try_narrow_structs(
        &self,
        projection: &ProjectionExec,
    ) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
        let output_schema = self.schema();
        let base_schema = self.options.projection.base_schema();
        // The dataset field behind each output column, if it has one.
        let columns = output_schema
            .fields()
            .iter()
            .map(|column| {
                base_schema
                    .fields
                    .iter()
                    .find(|field| &field.name == column.name())
            })
            .collect::<Vec<_>>();

        let mut uses = HashMap::new();
        for projected in projection.expr() {
            collect_uses(&projected.expr, &columns, &mut uses);
        }
        let mut unused = HashSet::new();
        for (index, column_use) in &uses {
            if column_use.is_whole {
                continue;
            }
            if let Some(Some(field)) = columns.get(*index) {
                let mut field_ids = HashSet::new();
                add_field_ids(field, &mut field_ids);
                unused.extend(field_ids.difference(&column_use.field_ids).copied());
            }
        }

        let mut narrowed = self.options.projection.clone();
        narrowed.field_ids.retain(|id| !unused.contains(id));
        if narrowed.field_ids.len() == self.options.projection.field_ids.len() {
            return Ok(None);
        }

        let Some(input) = self.row_stream_input() else {
            let read = self.with_projection(narrowed)?;
            return with_input(projection, output_schema.as_ref(), Arc::new(read)).map(Some);
        };
        // The rows can already carry every field that is left, for example when
        // the filter below read them. There is nothing to add to them then.
        let is_carried = narrowed
            .clone()
            .subtract_arrow_schema(input.schema().as_ref(), OnMissing::Ignore)?
            .is_empty();
        let input = if is_carried {
            // An optimizer rule must not change the metadata of the plan's schema.
            if input.schema().metadata() != output_schema.metadata() {
                return Ok(None);
            }
            input.clone()
        } else {
            let options = self
                .options
                .clone()
                .with_projection_keeping_filters(narrowed)?;
            let read = Self::try_new(self.dataset.clone(), options, Some(input.clone()))?;
            Arc::new(self.carry_read_estimates(read)) as Arc<dyn ExecutionPlan>
        };
        with_input(projection, output_schema.as_ref(), input).map(Some)
    }
}

/// `projection` over `input`, which has the columns of `schema` that the
/// expressions use, possibly at other positions.
fn with_input(
    projection: &ProjectionExec,
    schema: &ArrowSchema,
    input: Arc<dyn ExecutionPlan>,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let input_schema = input.schema();
    let expressions = projection
        .expr()
        .iter()
        .map(|projected| {
            let expr = projected
                .expr
                .clone()
                .transform(|expr| {
                    let Some(column) = expr.downcast_ref::<Column>() else {
                        return Ok(Transformed::no(expr));
                    };
                    let name = schema.field(column.index()).name();
                    let index = input_schema.index_of(name)?;
                    Ok(Transformed::yes(
                        Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>
                    ))
                })?
                .data;
            Ok((expr, projected.alias.clone()))
        })
        .collect::<DataFusionResult<Vec<_>>>()?;
    Ok(Arc::new(ProjectionExec::try_new(expressions, input)?))
}

/// Records how `expr` uses each of `columns`, by position.
fn collect_uses(
    expr: &Arc<dyn PhysicalExpr>,
    columns: &[Option<&Field>],
    uses: &mut HashMap<usize, ColumnUse>,
) {
    let mut path = Vec::new();
    let Some(column) = subfield_path(expr, &mut path) else {
        for child in expr.children() {
            collect_uses(child, columns, uses);
        }
        return;
    };
    let field = columns.get(column.index()).copied().flatten();
    let column_use = uses.entry(column.index()).or_default();
    match field.and_then(|field| subfield_ids(field, &path)) {
        Some(field_ids) => column_use.field_ids.extend(field_ids),
        None => column_use.is_whole = true,
    }
}

/// The column that `expr` is, or extracts a subfield of. The names of the
/// subfields on the way are added to `path`, outermost first.
fn subfield_path<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    path: &mut Vec<&'a str>,
) -> Option<&'a Column> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return Some(column);
    }
    let get_field = ScalarFunctionExpr::try_downcast_func::<GetFieldFunc>(expr.as_ref())?;
    let (base, names) = get_field.args().split_first()?;
    let column = subfield_path(base, path)?;
    for name in names {
        path.push(name.downcast_ref::<Literal>()?.value().try_as_str()??);
    }
    Some(column)
}

/// The fields needed to read the value at `path` below `field`: every ancestor
/// and all that is below the value. `None` if `path` is empty or does not lead
/// through structs only. A map lookup, for example, needs the whole map.
fn subfield_ids(mut field: &Field, path: &[&str]) -> Option<HashSet<i32>> {
    if path.is_empty() {
        return None;
    }
    let mut field_ids = HashSet::new();
    for name in path {
        // The children of a packed struct are stored together, so leaving some
        // out would save no reads.
        if !field.logical_type.is_struct() || field.is_blob() || field.is_packed_struct() {
            return None;
        }
        field_ids.insert(field.id);
        field = field.child(name)?;
    }
    add_field_ids(field, &mut field_ids);
    Some(field_ids)
}

fn add_field_ids(field: &Field, field_ids: &mut HashSet<i32>) {
    field_ids.insert(field.id);
    for child in &field.children {
        add_field_ids(child, field_ids);
    }
}
