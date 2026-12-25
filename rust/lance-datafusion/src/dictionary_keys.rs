// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wider dictionary keys for operators that gather rows of many batches.
//!
//! Batches of one column can carry different dictionaries. An operator such as a
//! sort puts rows of several of them into one batch, and that batch needs a
//! dictionary with the values of all its rows. The values may not fit the key type
//! of the column: an `Int8` key addresses 128. Arrow also reports an overflow for
//! values that do fit, because it merges dictionaries without removing every
//! duplicate.
//!
//! [`widen_dictionary_keys`] gives the operator's input 32-bit keys, and
//! [`narrow_dictionary_keys`] restores the column types of its output, in smaller
//! batches where one batch has too many distinct values.

use std::fmt::Formatter;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, MapArray, OffsetSizeTrait, RecordBatch,
    RecordBatchOptions, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{ArrowError, DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::Result;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties,
};
use futures::{StreamExt, stream};

/// Casts the keys of `input`'s dictionary columns, also nested ones, to `Int32`
/// where they are narrower. Returns `input` itself when there are none.
pub fn widen_dictionary_keys(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let schema = input.schema();
    let fields = schema.fields().iter().map(widen_field).collect::<Vec<_>>();
    if fields.iter().all(Option::is_none) {
        return input;
    }
    let fields = schema
        .fields()
        .iter()
        .zip(fields)
        .map(|(field, widened)| widened.unwrap_or_else(|| field.clone()))
        .collect::<Vec<_>>();
    let widened = Schema::new_with_metadata(fields, schema.metadata().clone());
    Arc::new(DictionaryKeysExec::new(
        input,
        Arc::new(widened),
        KeyChange::Widen,
    ))
}

/// Gives the columns of `input` the types they have in `original`, the schema that
/// [`widen_dictionary_keys`] started from. `input` may have dropped some columns.
///
/// Keeps the order of the rows. Returns `input` itself when no type differs.
pub fn narrow_dictionary_keys(
    input: Arc<dyn ExecutionPlan>,
    original: &Schema,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let fields = schema
        .fields()
        .iter()
        .map(|field| Ok(Arc::new(original.field_with_name(field.name())?.clone())))
        .collect::<Result<Vec<_>>>()?;
    let is_same =
        |(field, original): (&FieldRef, &FieldRef)| field.data_type() == original.data_type();
    if schema.fields().iter().zip(&fields).all(is_same) {
        return Ok(input);
    }
    let narrowed = Schema::new_with_metadata(fields, schema.metadata().clone());
    Ok(Arc::new(DictionaryKeysExec::new(
        input,
        Arc::new(narrowed),
        KeyChange::Narrow,
    )))
}

/// `field` with wider dictionary keys, or `None` when it has no narrow ones.
fn widen_field(field: &FieldRef) -> Option<FieldRef> {
    use DataType::*;
    let widened = match field.data_type() {
        Dictionary(key, value)
            if matches!(key.as_ref(), Int8 | Int16 | UInt8 | UInt16) && is_encodable(value) =>
        {
            Dictionary(Box::new(Int32), value.clone())
        }
        Struct(children) => {
            let widened = children.iter().map(widen_field).collect::<Vec<_>>();
            if widened.iter().all(Option::is_none) {
                return None;
            }
            Struct(
                children
                    .iter()
                    .zip(widened)
                    .map(|(child, widened)| widened.unwrap_or_else(|| child.clone()))
                    .collect(),
            )
        }
        List(item) => List(widen_field(item)?),
        LargeList(item) => LargeList(widen_field(item)?),
        FixedSizeList(item, size) => FixedSizeList(widen_field(item)?, *size),
        Map(entries, ordered) => Map(widen_field(entries)?, *ordered),
        _ => return None,
    };
    Some(Arc::new(Field::clone(field).with_data_type(widened)))
}

/// Whether Arrow can build a dictionary without duplicates from values of this type.
fn is_encodable(value: &DataType) -> bool {
    use DataType::*;
    value.is_numeric()
        || matches!(
            value,
            Date32
                | Date64
                | Time32(_)
                | Time64(_)
                | Timestamp(_, _)
                | Utf8
                | LargeUtf8
                | Utf8View
                | Binary
                | LargeBinary
                | BinaryView
                | FixedSizeBinary(_)
        )
}

#[derive(Clone, Copy, Debug)]
enum KeyChange {
    Widen,
    Narrow,
}

/// Changes the key types of dictionary columns to those of its schema.
#[derive(Debug)]
struct DictionaryKeysExec {
    input: Arc<dyn ExecutionPlan>,
    change: KeyChange,
    properties: Arc<PlanProperties>,
}

impl DictionaryKeysExec {
    fn new(input: Arc<dyn ExecutionPlan>, schema: SchemaRef, change: KeyChange) -> Self {
        // Dictionaries are compared by value, so the order does not depend on the keys.
        let equivalence =
            EquivalenceProperties::new_with_orderings(schema, input.output_ordering().cloned());
        let properties = PlanProperties::new(
            equivalence,
            Partitioning::UnknownPartitioning(input.output_partitioning().partition_count()),
            input.pipeline_behavior(),
            input.boundedness(),
        );
        Self {
            input,
            change,
            properties: Arc::new(properties),
        }
    }
}

impl DisplayAs for DictionaryKeysExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "DictionaryKeysExec: {:?}", self.change)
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
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self::new(
            children[0].clone(),
            self.schema(),
            self.change,
        )))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema = self.schema();
        let target = schema.clone();
        let change = self.change;
        let batches = input.flat_map(move |batch| {
            let changed = batch.and_then(|batch| match change {
                KeyChange::Widen => Ok(vec![widen_batch(&batch, &target)?]),
                KeyChange::Narrow => narrow_batch(batch, &target),
            });
            stream::iter(match changed {
                Ok(batches) => batches.into_iter().map(Ok).collect::<Vec<_>>(),
                Err(error) => vec![Err(error)],
            })
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}

fn change_columns(
    batch: &RecordBatch,
    schema: &SchemaRef,
    change: impl Fn(&ArrayRef, &DataType) -> std::result::Result<ArrayRef, ArrowError>,
) -> std::result::Result<RecordBatch, ArrowError> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| change(column, field.data_type()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(schema.clone(), columns, &options)
}

fn widen_batch(batch: &RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    Ok(change_columns(batch, schema, |column, data_type| {
        arrow_cast::cast(column, data_type)
    })?)
}

/// The rows of `batch` with the types of `schema`, in order, halved until the
/// distinct values of each part fit the keys.
fn narrow_batch(batch: RecordBatch, schema: &SchemaRef) -> Result<Vec<RecordBatch>> {
    let mut narrowed = Vec::with_capacity(1);
    let mut pending = vec![batch];
    while let Some(rows) = pending.pop() {
        match change_columns(&rows, schema, narrow) {
            Ok(rows) => narrowed.push(rows),
            Err(ArrowError::DictionaryKeyOverflowError) if rows.num_rows() > 1 => {
                let middle = rows.num_rows() / 2;
                // The first half is pushed last so that it is handled first.
                pending.push(rows.slice(middle, rows.num_rows() - middle));
                pending.push(rows.slice(0, middle));
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(narrowed)
}

/// Undoes [`widen_field`] for the values of `array`.
fn narrow(array: &ArrayRef, target: &DataType) -> std::result::Result<ArrayRef, ArrowError> {
    use DataType::*;
    if array.data_type() == target {
        return Ok(array.clone());
    }
    Ok(match target {
        Dictionary(_, _) => {
            // Only entries that a row uses count. Encoding them finds the duplicates
            // and maps each entry to its new key, without copying a value per row.
            let used = arrow_select::dictionary::garbage_collect_any_dictionary(
                array.as_any_dictionary(),
            )?;
            let used = used.as_any_dictionary();
            let entries = arrow_cast::cast(used.values(), target)?;
            arrow_select::take::take(&entries, used.keys(), None)?
        }
        Struct(fields) => {
            let array = array.as_struct();
            let children = array
                .columns()
                .iter()
                .zip(fields)
                .map(|(child, field)| narrow(child, field.data_type()))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Arc::new(StructArray::try_new(
                fields.clone(),
                children,
                array.nulls().cloned(),
            )?)
        }
        List(item) => narrow_list(array.as_list::<i32>(), item)?,
        LargeList(item) => narrow_list(array.as_list::<i64>(), item)?,
        FixedSizeList(item, size) => {
            let array = array.as_fixed_size_list();
            let values = narrow(array.values(), item.data_type())?;
            Arc::new(FixedSizeListArray::try_new(
                item.clone(),
                *size,
                values,
                array.nulls().cloned(),
            )?)
        }
        Map(field, ordered) => {
            let array = array.as_map();
            let entries: ArrayRef = Arc::new(array.entries().clone());
            let (offsets, entries) = referenced_values(array.offsets(), &entries);
            let entries = narrow(&entries, field.data_type())?;
            Arc::new(MapArray::try_new(
                field.clone(),
                offsets,
                entries.as_struct().clone(),
                array.nulls().cloned(),
                *ordered,
            )?)
        }
        _ => arrow_cast::cast(array, target)?,
    })
}

fn narrow_list<O: OffsetSizeTrait>(
    array: &GenericListArray<O>,
    item: &FieldRef,
) -> std::result::Result<ArrayRef, ArrowError> {
    let (offsets, values) = referenced_values(array.offsets(), array.values());
    let values = narrow(&values, item.data_type())?;
    Ok(Arc::new(GenericListArray::try_new(
        item.clone(),
        offsets,
        values,
        array.nulls().cloned(),
    )?))
}

/// The part of `values` between the first and the last offset. A slice of a list
/// array keeps the values of all lists, which would count towards the key type.
fn referenced_values<O: OffsetSizeTrait>(
    offsets: &OffsetBuffer<O>,
    values: &ArrayRef,
) -> (OffsetBuffer<O>, ArrayRef) {
    let start = offsets[0];
    let end = offsets[offsets.len() - 1];
    let values = values.slice(start.as_usize(), (end - start).as_usize());
    let offsets = offsets.iter().map(|offset| *offset - start).collect();
    (OffsetBuffer::new(offsets), values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::{LanceExecutionOptions, OneShotExec, execute_plan};
    use arrow_array::types::{Int32Type, UInt8Type};
    use arrow_array::{DictionaryArray, Int8Array, Int32Array, ListArray, StringArray};
    use arrow_schema::SortOptions;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::sorts::sort::SortExec;
    use futures::TryStreamExt;
    use rstest::rstest;

    const ROWS: i32 = 100;

    fn tag(id: i32, categories: i32) -> Option<String> {
        (id % 7 != 0).then(|| format!("tag-{:03}", id % categories))
    }

    /// Row `id` of the table has the value `tag(id, categories)`. Every batch has its
    /// own dictionary, in its own order.
    fn batches(categories: i32, batches: i32, shape: Shape) -> Vec<RecordBatch> {
        (0..batches)
            .map(|batch| {
                let ids = (batch * ROWS..(batch + 1) * ROWS).collect::<Vec<_>>();
                let mut values = ids
                    .iter()
                    .filter_map(|id| tag(*id, categories))
                    .collect::<Vec<_>>();
                values.sort();
                values.dedup();
                let shift = (batch * 13) as usize % values.len();
                values.rotate_left(shift);
                let keys = ids
                    .iter()
                    .map(|id| {
                        let tag = tag(*id, categories)?;
                        values.iter().position(|v| *v == tag).map(|key| key as i8)
                    })
                    .collect::<Int8Array>();
                let tags: ArrayRef = Arc::new(DictionaryArray::new(
                    keys,
                    Arc::new(StringArray::from(values)),
                ));
                let item = Arc::new(Field::new("item", tags.data_type().clone(), true));
                let tags: ArrayRef = match shape {
                    Shape::Plain => tags,
                    Shape::Struct => Arc::new(StructArray::from(vec![(item, tags)])),
                    Shape::List => Arc::new(ListArray::new(
                        item,
                        OffsetBuffer::from_lengths(vec![1; ROWS as usize]),
                        tags,
                        None,
                    )),
                    Shape::FixedSizeList => Arc::new(FixedSizeListArray::new(item, 1, tags, None)),
                };
                RecordBatch::try_from_iter([
                    ("id", Arc::new(Int32Array::from(ids)) as ArrayRef),
                    ("tag", tags),
                ])
                .unwrap()
            })
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum Shape {
        Plain,
        Struct,
        List,
        FixedSizeList,
    }

    fn sort(input: Vec<RecordBatch>, key: &str, descending: bool) -> Arc<dyn ExecutionPlan> {
        let schema = input[0].schema();
        let input =
            RecordBatchStreamAdapter::new(schema.clone(), stream::iter(input.into_iter().map(Ok)));
        let widened = widen_dictionary_keys(Arc::new(OneShotExec::new(Box::pin(input))));
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col(key, &widened.schema()).unwrap(),
            SortOptions {
                descending,
                nulls_first: true,
            },
        )])
        .unwrap();
        let sorted = Arc::new(SortExec::new(ordering, widened));
        let plan = narrow_dictionary_keys(sorted, &schema).unwrap();
        assert_eq!(plan.schema(), schema);
        assert!(plan.output_ordering().is_some());
        plan
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> Vec<RecordBatch> {
        execute_plan(plan, LanceExecutionOptions::default())
            .unwrap()
            .try_collect()
            .await
            .unwrap()
    }

    fn ids_and_tags(batches: &[RecordBatch]) -> Vec<(i32, Option<String>)> {
        batches
            .iter()
            .flat_map(|batch| {
                let ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
                let tags = match batch["tag"].data_type() {
                    DataType::Struct(_) => batch["tag"].as_struct().column(0).clone(),
                    DataType::List(_) => {
                        let tags = batch["tag"].as_list::<i32>();
                        assert!(tags.iter().all(|tags| tags.unwrap().len() == 1));
                        tags.values().clone()
                    }
                    DataType::FixedSizeList(_, _) => {
                        batch["tag"].as_fixed_size_list().values().clone()
                    }
                    _ => batch["tag"].clone(),
                };
                let tags = arrow_cast::cast(&tags, &DataType::Utf8).unwrap();
                let tags = tags
                    .as_string::<i32>()
                    .iter()
                    .map(|tag| tag.map(str::to_string))
                    .collect::<Vec<_>>();
                ids.into_iter().zip(tags)
            })
            .collect()
    }

    /// Sorts tables whose batches have different dictionaries. All categories
    /// together fit an `Int8` key in the first cases and do not in the last.
    #[rstest]
    #[tokio::test]
    async fn test_sort_batches_with_different_dictionaries(
        #[values(10, 120, 128, 400)] categories: i32,
        #[values(Shape::Plain, Shape::Struct, Shape::List, Shape::FixedSizeList)] shape: Shape,
        #[values(false, true)] descending: bool,
    ) {
        let sorted = run(sort(batches(categories, 4, shape), "id", descending)).await;
        let mut expected = (0..4 * ROWS)
            .map(|id| (id, tag(id, categories)))
            .collect::<Vec<_>>();
        if descending {
            expected.reverse();
        }
        assert_eq!(ids_and_tags(&sorted), expected);
        if categories <= 128 {
            assert_eq!(sorted.len(), 1, "a batch is only split when it has to be");
        }
    }

    #[tokio::test]
    async fn test_sort_by_dictionary_values() {
        let sorted = run(sort(batches(400, 4, Shape::Plain), "tag", false)).await;
        let tags = ids_and_tags(&sorted)
            .into_iter()
            .map(|(id, value)| {
                assert_eq!(value, tag(id, 400));
                value
            })
            .collect::<Vec<_>>();
        assert_eq!(tags.len(), 4 * ROWS as usize);
        assert!(tags.is_sorted());
    }

    #[test]
    fn test_only_narrow_keys_are_widened() {
        let plan = |key: DataType, value: DataType| -> Arc<dyn ExecutionPlan> {
            let field = Field::new_dictionary("tag", key, value, true);
            let schema = Arc::new(Schema::new(vec![field]));
            Arc::new(OneShotExec::from_batch(RecordBatch::new_empty(schema)))
        };
        for (key, value) in [
            (DataType::Int32, DataType::Utf8),
            (DataType::UInt64, DataType::Utf8),
            (DataType::Int8, DataType::Boolean),
        ] {
            let input = plan(key, value);
            let widened = widen_dictionary_keys(input.clone());
            assert!(Arc::ptr_eq(&widened, &input));
            let narrowed = narrow_dictionary_keys(widened, &input.schema()).unwrap();
            assert!(Arc::ptr_eq(&narrowed, &input));
        }
        let input = plan(DataType::UInt16, DataType::Int64);
        let widened = widen_dictionary_keys(input.clone()).schema();
        assert_eq!(
            widened.field(0).data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int64))
        );
    }

    /// A row keeps its value when the dictionary has unused, repeated and null entries.
    #[test]
    fn test_narrow_merges_entries() {
        let values = (0..400)
            .map(|entry| (entry != 1).then(|| format!("{}", entry % 200)))
            .collect::<StringArray>();
        let keys = Int32Array::from(vec![Some(200), None, Some(0), Some(1), Some(399)]);
        let array: ArrayRef = Arc::new(DictionaryArray::new(keys, Arc::new(values)));
        let target = DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8));
        let narrowed = narrow(&array, &target).unwrap();
        let narrowed = narrowed.as_dictionary::<UInt8Type>();
        assert_eq!(narrowed.values().len(), 2);
        let rows = arrow_cast::cast(narrowed, &DataType::Utf8).unwrap();
        assert_eq!(
            rows.as_string::<i32>().iter().collect::<Vec<_>>(),
            [Some("0"), None, Some("0"), None, Some("199")]
        );
    }
}
