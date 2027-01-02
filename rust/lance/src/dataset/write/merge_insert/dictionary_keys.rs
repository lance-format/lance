// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wider dictionary keys for the join of a merge.
//!
//! A hash join gathers rows of many batches: all of its build side, and the
//! probe rows of an output batch. Every batch can carry a dictionary of its
//! own, and the gathered rows need one dictionary with all of their values. An
//! `Int8` key addresses only 128 of them, so the join would fail on a table
//! whose fragments are all valid. The join runs on `Int32` keys instead, and
//! its output gets the original types back, in smaller batches where one batch
//! has too many distinct values.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use datafusion::common::Result as DFResult;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use datafusion_physical_expr::utils::collect_columns;
use futures::{StreamExt, stream};

/// Runs the hash joins in `plan` with `Int32` keys for the top-level dictionary
/// columns that have narrower ones. The schema of every other node stays as it
/// is.
///
/// Join keys keep their type, because both sides and the filter that the join
/// pushes into the probe scan must agree on it.
pub(super) fn widen_join_dictionaries(
    plan: Arc<dyn ExecutionPlan>,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let Some(join) = node.downcast_ref::<HashJoinExec>() else {
            return Ok(Transformed::no(node));
        };
        if join.filter().is_some() {
            return Ok(Transformed::no(node));
        }
        let left = widen(join.left(), join.on().iter().map(|(left, _)| left));
        let right = widen(join.right(), join.on().iter().map(|(_, right)| right));
        if left.is_none() && right.is_none() {
            return Ok(Transformed::no(node));
        }
        let children = vec![
            left.unwrap_or_else(|| join.left().clone()),
            right.unwrap_or_else(|| join.right().clone()),
        ];
        let schema = node.schema();
        let join = node.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        let restored: Arc<dyn ExecutionPlan> = Arc::new(DictionaryKeysExec::new(join, schema));
        Ok(Transformed::yes(restored))
    })
    .data()
}

/// `input` with `Int32` keys for its narrow dictionary columns that no join key
/// reads, or `None` when it has none.
fn widen<'a>(
    input: &Arc<dyn ExecutionPlan>,
    join_keys: impl Iterator<Item = &'a Arc<dyn PhysicalExpr>>,
) -> Option<Arc<dyn ExecutionPlan>> {
    let key_columns = join_keys
        .flat_map(collect_columns)
        .map(|column| column.index())
        .collect::<Vec<_>>();
    let schema = input.schema();
    let mut changed = false;
    let fields = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| match field.data_type() {
            DataType::Dictionary(key, value)
                if !key_columns.contains(&index)
                    && is_narrow(key)
                    && matches!(
                        value.as_ref(),
                        DataType::Utf8
                            | DataType::LargeUtf8
                            | DataType::Binary
                            | DataType::LargeBinary
                    ) =>
            {
                changed = true;
                let data_type = DataType::Dictionary(Box::new(DataType::Int32), value.clone());
                Arc::new(Field::clone(field).with_data_type(data_type))
            }
            _ => field.clone(),
        })
        .collect::<Vec<_>>();
    changed.then(|| {
        let schema = Schema::new_with_metadata(fields, schema.metadata().clone());
        Arc::new(DictionaryKeysExec::new(input.clone(), Arc::new(schema))) as _
    })
}

fn is_narrow(key: &DataType) -> bool {
    matches!(
        key,
        DataType::Int8 | DataType::Int16 | DataType::UInt8 | DataType::UInt16
    )
}

/// Changes the key types of dictionary columns to those of `schema`, keeping
/// the order of the rows.
#[derive(Debug)]
struct DictionaryKeysExec {
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
}

impl DictionaryKeysExec {
    fn new(input: Arc<dyn ExecutionPlan>, schema: SchemaRef) -> Self {
        let input_properties = input.properties();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            input_properties.output_partitioning().clone(),
            input_properties.emission_type,
            input_properties.boundedness,
        ));
        Self {
            input,
            schema,
            properties,
        }
    }
}

impl DisplayAs for DictionaryKeysExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "DictionaryKeysExec")
    }
}

impl ExecutionPlan for DictionaryKeysExec {
    fn name(&self) -> &str {
        "DictionaryKeysExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self::new(
            children[0].clone(),
            self.schema.clone(),
        )))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema = self.schema.clone();
        let batches = input.flat_map(move |batch| {
            let changed = batch.and_then(|batch| Ok(change_keys(batch, &schema)?));
            stream::iter(match changed {
                Ok(batches) => batches.into_iter().map(Ok).collect::<Vec<_>>(),
                Err(error) => vec![Err(error)],
            })
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            batches,
        )))
    }
}

/// The rows of `batch` with the types of `schema`, in order, halved until the
/// distinct values of each part fit the keys.
fn change_keys(batch: RecordBatch, schema: &SchemaRef) -> Result<Vec<RecordBatch>, ArrowError> {
    let mut changed = Vec::with_capacity(1);
    let mut pending = vec![batch];
    while let Some(rows) = pending.pop() {
        let columns = rows
            .columns()
            .iter()
            .zip(schema.fields())
            .map(|(column, field)| change_column(column, field.data_type()))
            .collect::<Result<Vec<_>, _>>();
        match columns {
            Ok(columns) => {
                let options = RecordBatchOptions::new().with_row_count(Some(rows.num_rows()));
                changed.push(RecordBatch::try_new_with_options(
                    schema.clone(),
                    columns,
                    &options,
                )?);
            }
            Err(ArrowError::DictionaryKeyOverflowError) if rows.num_rows() > 1 => {
                let middle = rows.num_rows() / 2;
                // The first half is pushed last so that it is handled first.
                pending.push(rows.slice(middle, rows.num_rows() - middle));
                pending.push(rows.slice(0, middle));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(changed)
}

fn change_column(column: &ArrayRef, target: &DataType) -> Result<ArrayRef, ArrowError> {
    match target {
        _ if column.data_type() == target => Ok(column.clone()),
        DataType::Dictionary(key, _) if is_narrow(key) => {
            // Only the entries that a row uses count. Encoding them drops the
            // duplicates, and `take` then maps every row to its new entry.
            let used = arrow_select::dictionary::garbage_collect_any_dictionary(
                column.as_any_dictionary(),
            )?;
            let used = used.as_any_dictionary();
            let entries = arrow_cast::cast(used.values(), target)?;
            arrow_select::take::take(&entries, used.keys(), None)
        }
        _ => arrow_cast::cast(column, target),
    }
}
