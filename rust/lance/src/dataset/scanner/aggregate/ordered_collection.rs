// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Ordered ARRAY_AGG and STRING_AGG use DataFusion's sorted partial lists.

use std::sync::Arc;

use arrow::compute::cast;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, LargeListArray, MapArray, StructArray, cast::AsArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, FieldRef, Schema};
use datafusion::common::{Result, ScalarValue, exec_err};
use datafusion::functions_aggregate::{
    array_agg::{ArrayAgg, array_agg_udaf},
    string_agg::{StringAgg, string_agg_udaf},
};
use datafusion::logical_expr::expr::{AggregateFunction, NullTreatment};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::AggregateOrderSensitivity;
use datafusion::logical_expr::{Accumulator, AggregateUDF, AggregateUDFImpl, Expr, Signature};
use datafusion::physical_plan::aggregates::AggregateMode;
use lance_arrow::list::ListArrayExt;

use crate::Error;

// DataFusion 55 can reverse an aggregate to share a sort with another
// measure. Its DISTINCT collection accumulator ignores the reversal flag,
// and a reversed partial state can disagree with the coordinator's keys.
// Keep each measure's requested ordering. Both built-ins sort internally.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct OrderedCollection(Arc<AggregateUDF>);

impl OrderedCollection {
    pub(super) fn for_aggregate(
        agg: &AggregateFunction,
        expr: &Expr,
    ) -> crate::Result<Option<Self>> {
        if agg.params.order_by.is_empty() {
            return Ok(None);
        }
        // Input ordering hints from other plans do not apply to arbitrary
        // fragment slices. Start with an unconfigured built-in.
        let (function, arity, expected) = if agg.func.inner().is::<ArrayAgg>() {
            (array_agg_udaf(), 1, "one argument")
        } else if agg.func.inner().is::<StringAgg>() {
            if agg.params.null_treatment == Some(NullTreatment::RespectNulls) {
                return Err(Error::not_supported(format!(
                    "aggregate {expr} cannot respect nulls: STRING_AGG skips null values"
                )));
            }
            (string_agg_udaf(), 2, "two arguments")
        } else {
            return Ok(None);
        };
        if agg.params.args.len() != arity {
            return Err(Error::invalid_input(format!(
                "aggregate {expr} expected {expected}, got {}",
                agg.params.args.len()
            )));
        }
        Ok(Some(Self(function)))
    }

    pub(super) fn validate_value(
        expr: &Expr,
        field: &FieldRef,
        mode: AggregateMode,
        distinct: bool,
    ) -> crate::Result<()> {
        if mode != AggregateMode::Partial && !distinct {
            return Ok(());
        }
        // Arrow row decoding cannot handle arbitrary union IDs, and grouped
        // take can lose the length of zero-width arrays. Run ends can overflow
        // when partial lists are combined.
        for f in Schema::new(vec![field.clone()]).flattened_fields() {
            if matches!(
                f.data_type(),
                DataType::Union(..) | DataType::FixedSizeBinary(0) | DataType::FixedSizeList(_, 0)
            ) || (mode == AggregateMode::Partial
                && matches!(f.data_type(), DataType::RunEndEncoded(..)))
            {
                return Err(Error::not_supported(format!(
                    "cannot compute aggregate {expr} with value type {}",
                    f.data_type()
                )));
            }
        }
        Ok(())
    }
}

// A group can outgrow the byte offsets of its input batches, even inside
// a struct. Keep wide offsets until Arrow checks the cast to the result
// type. Decode dictionary values too: the native list builder assigns one
// dictionary key per row, which can overflow even for repeated values.
fn state_field(field: &FieldRef) -> FieldRef {
    let mut input = field.data_type();
    while let DataType::Dictionary(_, value) = input {
        input = value;
    }
    let ty = match input {
        DataType::Utf8 => DataType::LargeUtf8,
        DataType::Binary => DataType::LargeBinary,
        DataType::Struct(children) => DataType::Struct(children.iter().map(state_field).collect()),
        DataType::List(child) | DataType::LargeList(child) => {
            DataType::LargeList(state_field(child))
        }
        DataType::FixedSizeList(child, n) => DataType::FixedSizeList(state_field(child), *n),
        DataType::Map(child, sorted) => DataType::Map(state_field(child), *sorted),
        other => other.clone(),
    };
    if &ty == field.data_type() {
        return field.clone();
    }
    Arc::new(field.as_ref().clone().with_data_type(ty))
}

fn state_inputs(fields: &[FieldRef]) -> Vec<FieldRef> {
    let mut inputs = fields.to_vec();
    inputs[0] = state_field(&fields[0]);
    inputs
}

// DataFusion slices one batch per group. Arrow casts the entire child of a
// sliced list or map, so narrow each child range before widening its offsets.
fn cast_group_values(value: &ArrayRef, target: &DataType) -> Result<ArrayRef> {
    if value.data_type() == target {
        return Ok(value.clone());
    }
    match (value.data_type(), target) {
        (DataType::List(_) | DataType::LargeList(_), DataType::LargeList(item)) => {
            let (offsets, values) = if let Some(list) = value.as_list_opt::<i32>() {
                (
                    OffsetBuffer::from_lengths(list.offsets().lengths()),
                    list.trimmed_values(),
                )
            } else {
                let list = value.as_list::<i64>();
                (list.trimmed_offsets(), list.trimmed_values())
            };
            Ok(Arc::new(LargeListArray::try_new(
                item.clone(),
                offsets,
                cast_group_values(&values, item.data_type())?,
                value.nulls().cloned(),
            )?))
        }
        (DataType::Struct(_), DataType::Struct(fields)) => {
            let children = value
                .as_struct()
                .columns()
                .iter()
                .zip(fields)
                .map(|(column, field)| cast_group_values(column, field.data_type()))
                .collect::<Result<_>>()?;
            Ok(Arc::new(StructArray::try_new(
                fields.clone(),
                children,
                value.nulls().cloned(),
            )?))
        }
        (DataType::FixedSizeList(..), DataType::FixedSizeList(item, size)) => {
            let values = value.as_fixed_size_list().values();
            Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                item.clone(),
                *size,
                cast_group_values(values, item.data_type())?,
                value.nulls().cloned(),
                value.len(),
            )?))
        }
        (DataType::Map(..), DataType::Map(field, sorted)) => {
            let map = value.as_map();
            let offsets = map.offsets();
            let start = offsets[0];
            let len = offsets[map.len()] - start;
            let entries: ArrayRef = Arc::new(map.entries().slice(start as usize, len as usize));
            let entries = cast_group_values(&entries, field.data_type())?;
            Ok(Arc::new(MapArray::try_new(
                field.clone(),
                offsets.clone().subtract(start),
                entries.as_struct().clone(),
                value.nulls().cloned(),
                *sorted,
            )?))
        }
        _ => Ok(cast(value, target)?),
    }
}

impl AggregateUDFImpl for OrderedCollection {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn signature(&self) -> &Signature {
        self.0.signature()
    }

    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        self.0.return_type(args)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.0.state_fields(StateFieldsArgs {
            input_fields: &state_inputs(args.input_fields),
            ..args
        })
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let fields = state_inputs(args.expr_fields);
        let ignore_nulls = args.ignore_nulls || self.0.inner().is::<StringAgg>();
        let inner = self.0.accumulator(AccumulatorArgs {
            expr_fields: &fields,
            ignore_nulls,
            ..args.clone()
        })?;
        Ok(Box::new(CollectionAccumulator {
            inner,
            value_field: fields[0].clone(),
            output: args.return_field,
            ignore_nulls,
            distinct: args.is_distinct,
            count: 0,
        }))
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Beneficial
    }

    fn with_beneficial_ordering(
        self: Arc<Self>,
        _ordered: bool,
    ) -> Result<Option<Arc<dyn AggregateUDFImpl>>> {
        Ok(None)
    }
}

#[derive(Debug)]
struct CollectionAccumulator {
    inner: Box<dyn Accumulator>,
    value_field: FieldRef,
    output: FieldRef,
    ignore_nulls: bool,
    distinct: bool,
    count: usize,
}

impl CollectionAccumulator {
    // Even STRING_AGG, which returns LargeUtf8, builds an Arrow List with
    // 32-bit element offsets before joining the strings.
    fn reserve_items(&mut self, additional: usize) -> Result<()> {
        let max = i32::MAX as usize;
        if self.distinct && additional > max - self.count {
            // Rows seen are only an upper bound. Refresh it from the native
            // set before rejecting a group with many repeated values.
            if let [ScalarValue::List(list)] = self.inner.state()?.as_slice() {
                self.count = list.value_length(0) as usize;
            }
        }
        if additional > max - self.count {
            return exec_err!(
                "ordered aggregate cannot fit {} existing and {additional} incoming values in a List",
                self.count
            );
        }
        self.count += additional;
        Ok(())
    }
}

impl Accumulator for CollectionAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let Some(value) = values.first() else {
            return Ok(());
        };
        let nulls = if self.ignore_nulls {
            value.logical_null_count()
        } else {
            0
        };
        self.reserve_items(value.len() - nulls)?;
        if value.data_type() == self.value_field.data_type() {
            return self.inner.update_batch(values);
        }
        let mut columns = values.to_vec();
        columns[0] = cast_group_values(value, self.value_field.data_type())?;
        self.inner.update_batch(&columns)
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        if let Some(values) = states.first() {
            let lists = values.as_list::<i32>();
            let offsets = lists.value_offsets();
            self.reserve_items((offsets[lists.len()] - offsets[0]) as usize)?;
        }
        self.inner.merge_batch(states)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.inner.state()
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let value = self.inner.evaluate()?;
        if value.data_type() == *self.output.data_type() {
            Ok(value)
        } else {
            value.cast_to(self.output.data_type())
        }
    }

    fn size(&self) -> usize {
        size_of::<Self>() + self.inner.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::{
        FixedSizeListBuilder, LargeListBuilder, ListBuilder, MapBuilder, StringBuilder,
    };
    use arrow_array::{Int32Array, ListArray, types::Int32Type};
    use arrow_schema::Field;
    use datafusion::functions_aggregate::array_agg::{
        ArrayAggAccumulator, DistinctArrayAggAccumulator,
    };

    #[test]
    fn grouped_collection_trims_nested_values() -> Result<()> {
        let mut tags = LargeListBuilder::new(ListBuilder::new(StringBuilder::new()));
        tags.append_value([Some([Some("before")])]);
        tags.append_value([Some([Some("tag"), None]), None]);
        tags.append(true);
        tags.append_null();
        tags.append_value([Some([Some("after")])]);
        let tags = tags.finish();

        // A group slice still references both neighboring groups' children.
        // Use an accumulator that exposes the cast array before sorting copies it.
        let group = tags.slice(1, 3);
        let field = Arc::new(Field::new("tags", tags.data_type().clone(), true));
        let value_field = state_field(&field);
        let mut acc = CollectionAccumulator {
            inner: Box::new(ArrayAggAccumulator::try_new(
                value_field.data_type(),
                false,
            )?),
            value_field,
            output: Arc::new(Field::new("a", DataType::List(field), true)),
            ignore_nulls: false,
            distinct: false,
            count: 0,
        };
        acc.update_batch(&[Arc::new(group.clone())])?;
        let ScalarValue::List(state) = &acc.state()?[0] else {
            panic!("expected a list")
        };
        let outer = state.values().as_list::<i64>();
        let inner = outer.values().as_list::<i64>();
        assert_eq!(outer.value_offsets(), [0, 2, 2, 2]);
        assert_eq!(inner.value_offsets(), [0, 2, 2]);
        assert_eq!(inner.values().len(), 2);
        assert_eq!(cast(outer, tags.data_type())?.as_ref(), &group);
        Ok(())
    }

    #[test]
    fn grouped_collection_trims_lists_inside_map_entries() -> Result<()> {
        let tags = FixedSizeListBuilder::new(LargeListBuilder::new(StringBuilder::new()), 1);
        let mut maps = MapBuilder::new(None, StringBuilder::new(), tags);
        for tag in ["before", "tag", "after"] {
            maps.keys().append_value("key");
            maps.values().values().append_value([Some(tag)]);
            maps.values().append(true);
            maps.append(true)?;
        }
        let group: ArrayRef = Arc::new(maps.finish().slice(1, 1));
        let field = Arc::new(Field::new("m", group.data_type().clone(), true));
        let state = cast_group_values(&group, state_field(&field).data_type())?;
        let map = state.as_map();
        assert_eq!(map.value_offsets(), [0, 1]);
        assert_eq!(map.keys().len(), 1);
        let lists = map.values().as_fixed_size_list().values().as_list::<i64>();
        assert_eq!(lists.values().len(), 1);
        assert_eq!(cast(&state, group.data_type())?.as_ref(), group.as_ref());
        Ok(())
    }

    #[test]
    fn list_offsets_account_for_slices_nulls_and_distinct_values() -> Result<()> {
        let mut acc = CollectionAccumulator {
            inner: Box::new(ArrayAggAccumulator::try_new(&DataType::Int32, true)?),
            value_field: Arc::new(Field::new("v", DataType::Int32, true)),
            output: Arc::new(Field::new(
                "a",
                DataType::new_list(DataType::Int32, true),
                true,
            )),
            ignore_nulls: true,
            distinct: false,
            count: i32::MAX as usize - 2,
        };
        let values: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(1)]));
        acc.update_batch(std::slice::from_ref(&values))?;
        let lists = ListArray::from_iter_primitive::<Int32Type, _, _>([
            Some(vec![Some(1), Some(2)]),
            Some(vec![Some(3)]),
        ]);
        let slice: ArrayRef = Arc::new(lists.slice(1, 1));
        acc.merge_batch(std::slice::from_ref(&slice))?;
        assert_eq!(acc.count, i32::MAX as usize);
        assert!(
            acc.update_batch(std::slice::from_ref(&values))
                .unwrap_err()
                .to_string()
                .contains("cannot fit")
        );
        assert!(
            acc.merge_batch(&[slice])
                .unwrap_err()
                .to_string()
                .contains("cannot fit")
        );

        // The number of input rows alone cannot rule out a small DISTINCT set.
        acc.inner = Box::new(DistinctArrayAggAccumulator::try_new(
            &DataType::Int32,
            None,
            true,
        )?);
        acc.distinct = true;
        acc.inner.update_batch(std::slice::from_ref(&values))?;
        acc.update_batch(&[values])?;
        let ScalarValue::List(unique) = acc.evaluate()? else {
            panic!("expected a list")
        };
        assert_eq!(unique.value_length(0), 1);
        Ok(())
    }
}
