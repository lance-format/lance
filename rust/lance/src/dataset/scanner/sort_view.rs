// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, FieldRef, Schema};
use datafusion::common::Result as DFResult;
use datafusion::logical_expr::ColumnarValue;
use datafusion::logical_expr::interval_arithmetic::Interval;
use datafusion::logical_expr::sort_properties::ExprProperties;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion_physical_expr::expressions::{CastExpr, Column};
use datafusion_physical_expr::{LexOrdering, PhysicalExpr};
use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_META_KEY};
use lance_core::datatypes::Projection;

pub(super) fn sort_with_byte_views(
    input: Arc<dyn ExecutionPlan>,
    ordering: LexOrdering,
    requested: &Projection,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let mut view_types = HashMap::new();
    for column in ordering
        .iter()
        .filter_map(|key| key.expr.downcast_ref::<Column>())
    {
        let field = schema.field(column.index());
        if field.metadata().contains_key(ARROW_EXT_NAME_KEY)
            || field.metadata().contains_key(BLOB_META_KEY)
        {
            continue;
        }
        let view_type = match field.data_type() {
            DataType::Utf8 => DataType::Utf8View,
            // DataFusion has a specialized merge cursor for a single Binary
            // key. BinaryView would fall back to encoding keys as rows.
            DataType::Binary if ordering.len() > 1 => DataType::BinaryView,
            _ => continue,
        };
        view_types.insert(column.index(), view_type);
    }
    if view_types.is_empty() {
        return Ok(Arc::new(SortExec::new(ordering, input)));
    }

    let view_projection = schema.fields().iter().enumerate().map(|(index, field)| {
        let column = Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>;
        let expr = match view_types.get(&index) {
            Some(data_type) => Arc::new(CastExpr::new(column, data_type.clone(), None)),
            None => column,
        };
        (expr, field.name().clone())
    });
    let views = Arc::new(ProjectionExec::try_new(view_projection, input)?);
    let sorted = Arc::new(SortExec::new(ordering, views));

    let requested = requested.to_arrow_schema();
    let restore = schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(index, field)| {
            let column = Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>;
            let expr = match view_types.get(&index) {
                None => column,
                Some(_) if requested.field_with_name(field.name()).is_err() => return None,
                Some(_) => Arc::new(RestoreByteArray(CastExpr::new_with_target_field(
                    column,
                    field.clone(),
                    None,
                ))),
            };
            Some((expr, field.name().clone()))
        });
    Ok(Arc::new(ProjectionExec::try_new(restore, sorted)?))
}

/// The view and offset layouts compare the same bytes. DataFusion's general
/// cast does not advertise this, which would hide the scanner's output order.
#[derive(Debug, PartialEq, Eq, Hash)]
struct RestoreByteArray(CastExpr);

impl Display for RestoreByteArray {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.0, formatter)
    }
}

impl PhysicalExpr for RestoreByteArray {
    fn return_field(&self, input_schema: &Schema) -> DFResult<FieldRef> {
        self.0.return_field(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> DFResult<ColumnarValue> {
        self.0.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.0.children()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> DFResult<Arc<dyn PhysicalExpr>> {
        let [column] = children.as_slice() else {
            return datafusion::common::internal_err!("Restoring a byte array requires one column");
        };
        Ok(Arc::new(Self(CastExpr::new_with_target_field(
            column.clone(),
            self.0.target_field().clone(),
            None,
        ))))
    }

    fn get_properties(&self, children: &[ExprProperties]) -> DFResult<ExprProperties> {
        Ok(children[0]
            .clone()
            .with_range(Interval::make_unbounded(self.0.cast_type())?))
    }

    fn fmt_sql(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt_sql(formatter)
    }
}
