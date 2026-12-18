// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact multi-argument COUNT(DISTINCT) for single and distributed scans.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::ArrayData;
use arrow::compute::{cast, concat, take};
use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowDictionaryKeyType, RunEndIndexType};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, GenericListArray, LargeBinaryArray, LargeListArray,
    LargeStringArray, ListArray, OffsetSizeTrait, PrimitiveArray, RunArray, StructArray,
    downcast_dictionary_array, downcast_run_array, make_array, new_empty_array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_row::{OwnedRow, RowConverter, SortField};
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema};
use datafusion::common::utils::SingleRowListArrayBuilder;
use datafusion::common::{Result, ScalarValue, exec_datafusion_err, exec_err};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{Accumulator, AggregateUDFImpl, Signature, Volatility};
use lance_arrow::list::ListArrayExt;

use crate::dataset::merge_join::compact_dictionary_keys;

/// DataFusion's built-in distinct count only accepts one argument. Keep the
/// arguments separate so each expression is evaluated once, including literals.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct TupleCount {
    signature: Signature,
    fields: Fields,
    chunked: bool,
}

impl TupleCount {
    pub(super) fn try_new(inputs: &[FieldRef]) -> crate::Result<Self> {
        let fields: Fields = inputs
            .iter()
            .enumerate()
            .map(|(i, field)| Field::new(format!("f{i}"), state_type(field.data_type()), false))
            .collect();
        // Arrow 59 can panic decoding unions with non-contiguous type IDs.
        // Its take kernel, also used by grouped aggregation, loses the length
        // of zero-width fixed-size arrays without a validity bitmap.
        for field in Schema::new(fields.clone()).flattened_fields() {
            if matches!(
                field.data_type(),
                DataType::Union(..) | DataType::FixedSizeBinary(0) | DataType::FixedSizeList(_, 0)
            ) {
                return Err(crate::Error::not_supported(format!(
                    "COUNT(DISTINCT) tuples cannot contain {}",
                    field.data_type()
                )));
            }
        }
        let chunked = Schema::new(inputs.to_vec())
            .flattened_fields()
            .iter()
            .any(|f| {
                matches!(
                    f.data_type(),
                    DataType::Dictionary(..)
                        | DataType::RunEndEncoded(..)
                        | DataType::Utf8View
                        | DataType::BinaryView
                        | DataType::ListView(_)
                        | DataType::LargeListView(_)
                )
            });
        let types = inputs.iter().map(|f| f.data_type().clone()).collect();
        Ok(Self {
            signature: Signature::exact(types, Volatility::Immutable),
            fields,
            chunked,
        })
    }
}

// Dictionary keys are local to each batch. A group's unique values can also
// exceed 32-bit offsets even if every input batch fits.
fn state_type(input: &DataType) -> DataType {
    let child = |field: &FieldRef| {
        Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(state_type(field.data_type())),
        )
    };
    match input {
        DataType::Dictionary(_, values) => state_type(values),
        DataType::Utf8 | DataType::Utf8View => DataType::LargeUtf8,
        DataType::Binary | DataType::BinaryView => DataType::LargeBinary,
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(child).collect()),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::Map(f, _) => DataType::LargeList(child(f)),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(child(f), *n),
        DataType::RunEndEncoded(_, values) => state_type(values.data_type()),
        other => other.clone(),
    }
}

// DataFusion slices the batch per group, but Arrow casts all of list.values().
// Trim before descending so nested lists also visit only this group's values.
fn prepare_list<O: OffsetSizeTrait>(list: GenericListArray<O>) -> Result<ArrayData> {
    // A null list may have a nonempty physical range. Its keys are unused.
    if list.null_count() > 0
        && list
            .offsets()
            .lengths()
            .enumerate()
            .any(|(i, n)| n != 0 && list.is_null(i))
    {
        let (field, _, _, nulls) = list.clone().into_parts();
        return prepare_ranges(&field, nulls, list.iter());
    }
    let values = prepare_nested(list.trimmed_values().as_ref())?;
    let offsets = list.trimmed_offsets();
    let len = list.len();
    let (field, _, _, nulls) = list.into_parts();
    let field = Arc::new(
        field
            .as_ref()
            .clone()
            .with_data_type(values.data_type().clone()),
    );
    // ListArray::try_new rejects non-nullable items if a dictionary contains
    // an unused null. Preserve the physical validity until the cast decodes it.
    let ty = GenericListArray::<O>::DATA_TYPE_CONSTRUCTOR(field);
    Ok(ArrayData::builder(ty)
        .len(len)
        .nulls(nulls)
        .add_buffer(offsets.into_inner().into_inner())
        .add_child_data(values)
        .build()?)
}

// Select complex values by slice. Taking them before decoding can reject a
// required list item because of an unused null in its backing dictionary.
fn cast_slices(ty: &DataType, slices: impl Iterator<Item = ArrayRef>) -> Result<ArrayRef> {
    let target = state_type(ty);
    let parts = slices
        .map(|slice| {
            let prepared = make_array(prepare_nested(slice.as_ref())?);
            Ok(cast(&prepared, &target)?)
        })
        .collect::<Result<Vec<_>>>()?;
    match parts.as_slice() {
        [] => Ok(new_empty_array(&target)),
        [part] => Ok(part.clone()),
        _ => Ok(concat(
            &parts.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
        )?),
    }
}

fn prepare_dictionary<K: ArrowDictionaryKeyType>(dict: &DictionaryArray<K>) -> Result<ArrayData> {
    // Arrow casts every dictionary value before gathering the keys. Select
    // each referenced value once so duplicates cannot overflow narrow offsets
    // before the cast widens them.
    let (keys, indices) = compact_dictionary_keys(dict.keys())?;
    let values = dict.values();
    let rows = indices.values().iter().map(|&i| i as usize);
    let selected: ArrayRef = match values.data_type() {
        // Arrow's take on a byte view clones every backing buffer descriptor.
        DataType::Utf8View => {
            let view = values.as_string_view();
            let items = rows.map(|i| view.is_valid(i).then(|| view.value(i)));
            Arc::new(LargeStringArray::from_iter(items))
        }
        DataType::BinaryView => {
            let view = values.as_binary_view();
            let items = rows.map(|i| view.is_valid(i).then(|| view.value(i)));
            Arc::new(LargeBinaryArray::from_iter(items))
        }
        ty if ty.is_nested()
            || matches!(ty, DataType::Dictionary(..) | DataType::RunEndEncoded(..)) =>
        {
            cast_slices(ty, rows.map(|i| values.slice(i, 1)))?
        }
        _ if indices.len() == 1 => values.slice(indices.value(0) as usize, 1),
        _ => take(values, &indices, None)?,
    };
    Ok(DictionaryArray::<K>::try_new(keys, selected)?.into_data())
}

// List views can overlap and reference disjoint ranges. Visit valid ranges
// in logical order before combining them with wide offsets.
fn prepare_ranges(
    field: &FieldRef,
    nulls: Option<NullBuffer>,
    rows: impl ExactSizeIterator<Item = Option<ArrayRef>>,
) -> Result<ArrayData> {
    let mut lengths = Vec::with_capacity(rows.len());
    let slices = rows
        .inspect(|row| lengths.push(row.as_ref().map_or(0, |values| values.len())))
        .flatten();
    let values = cast_slices(field.data_type(), slices)?;
    let field = field
        .as_ref()
        .clone()
        .with_data_type(values.data_type().clone());
    Ok(LargeListArray::try_new(
        Arc::new(field),
        OffsetBuffer::from_lengths(lengths),
        values,
        nulls,
    )?
    .into_data())
}

fn prepare_runs<R: RunEndIndexType>(runs: &RunArray<R>) -> Result<ArrayData> {
    let ends = PrimitiveArray::<R>::from_iter_values(runs.run_ends().sliced_values());
    let values = make_array(prepare_nested(runs.values_slice().as_ref())?);
    let values = cast(&values, &state_type(values.data_type()))?;
    Ok(RunArray::<R>::try_new(&ends, values.as_ref())?.into_data())
}

fn prepare_nested(array: &dyn Array) -> Result<ArrayData> {
    downcast_dictionary_array!(array => return prepare_dictionary(array), _ => {});
    downcast_run_array!(array => return prepare_runs(array), _ => {});
    let children = match array.data_type() {
        // Preserve entry order without converting the entire map to ArrayData.
        DataType::Map(..) => {
            let (field, offsets, entries, nulls, _) = array.as_map().clone().into_parts();
            return prepare_list(ListArray::try_new(
                field,
                offsets,
                Arc::new(entries),
                nulls,
            )?);
        }
        DataType::Utf8View => {
            return Ok(LargeStringArray::from_iter(array.as_string_view().iter()).into_data());
        }
        DataType::BinaryView => {
            return Ok(LargeBinaryArray::from_iter(array.as_binary_view().iter()).into_data());
        }
        DataType::List(_) => return prepare_list(array.as_list::<i32>().clone()),
        DataType::LargeList(_) => return prepare_list(array.as_list::<i64>().clone()),
        DataType::ListView(f) => {
            return prepare_ranges(
                f,
                array.nulls().cloned(),
                array.as_list_view::<i32>().iter(),
            );
        }
        DataType::LargeListView(f) => {
            return prepare_ranges(
                f,
                array.nulls().cloned(),
                array.as_list_view::<i64>().iter(),
            );
        }
        DataType::Struct(_) => array.as_struct().columns(),
        DataType::FixedSizeList(..) => std::slice::from_ref(array.as_fixed_size_list().values()),
        ty if !ty.is_nested() => return Ok(array.to_data()),
        other => return exec_err!("unsupported COUNT(DISTINCT) input {other}"),
    };
    let children = children
        .iter()
        .map(|a| prepare_nested(a.as_ref()))
        .collect::<Result<Vec<_>>>()?;
    let child = |i: usize, f: &FieldRef| {
        Arc::new(
            f.as_ref()
                .clone()
                .with_data_type(children[i].data_type().clone()),
        )
    };
    let ty = match array.data_type() {
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(child(0, f), *n),
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .enumerate()
                .map(|(i, f)| child(i, f))
                .collect(),
        ),
        other => return exec_err!("unsupported COUNT(DISTINCT) input {other}"),
    };
    Ok(ArrayData::builder(ty)
        .len(array.len())
        .nulls(array.nulls().cloned())
        .child_data(children)
        .build()?)
}

// Follow only the current key or run. Calling logical_nulls on a dictionary
// of dictionaries would build a mask for the entire inner dictionary.
fn argument_is_valid(array: &dyn Array, row: usize) -> bool {
    downcast_dictionary_array!(
        array => return array.key(row).is_some_and(|i| argument_is_valid(array.values().as_ref(), i)),
        _ => {}
    );
    downcast_run_array!(
        array => argument_is_valid(array.values().as_ref(), array.get_physical_index(row)),
        DataType::Null => false,
        _ => array.is_valid(row),
    )
}

fn argument_nulls(array: &ArrayRef) -> Option<NullBuffer> {
    match array.data_type() {
        DataType::Dictionary(..) | DataType::RunEndEncoded(..) => array.is_nullable().then(|| {
            NullBuffer::from_iter((0..array.len()).map(|i| argument_is_valid(array.as_ref(), i)))
        }),
        _ => array.logical_nulls(),
    }
}

impl AggregateUDFImpl for TupleCount {
    fn name(&self) -> &str {
        "count"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn is_nullable(&self) -> bool {
        false
    }

    fn default_value(&self, _: &DataType) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(0)))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let tuples = DataType::new_large_list(DataType::Struct(self.fields.clone()), true);
        Ok(vec![Arc::new(Field::new(
            format!("{}[distinct tuples]", args.name),
            tuples,
            false,
        ))])
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(TupleAccumulator::try_new(self)?))
    }
}

// ScalarValue::Struct can keep an entire input batch alive for one key.
// Store only the complete row bytes locally and exchange typed Arrow values.
#[derive(Debug)]
struct TupleAccumulator {
    fields: Fields,
    chunked: bool,
    converter: RowConverter,
    keys: HashSet<OwnedRow>,
    key_bytes: usize,
}

impl TupleAccumulator {
    fn try_new(udf: &TupleCount) -> Result<Self> {
        let fields = udf.fields.clone();
        let converter = RowConverter::new(
            fields
                .iter()
                .map(|f| SortField::new(f.data_type().clone()))
                .collect(),
        )?;
        Ok(Self {
            fields,
            chunked: udf.chunked,
            converter,
            keys: HashSet::new(),
            key_bytes: 0,
        })
    }

    fn insert(&mut self, columns: &[ArrayRef], nulls: Option<&NullBuffer>) -> Result<()> {
        let rows = self.converter.convert_columns(columns)?;
        for (index, row) in rows.iter().enumerate() {
            if nulls.is_some_and(|n| n.is_null(index)) {
                continue;
            }
            if self.keys.insert(row.owned()) {
                self.key_bytes = self
                    .key_bytes
                    .checked_add(row.data().len())
                    .ok_or_else(|| exec_datafusion_err!("COUNT(DISTINCT) tuple size overflow"))?;
            }
        }
        Ok(())
    }

    fn update_chunk(&mut self, values: &[ArrayRef]) -> Result<()> {
        // A null child of a valid struct is part of the key. Only a null
        // argument, including a dictionary key referring to null, disqualifies it.
        let nulls = values.iter().fold(None, |mask, column| {
            NullBuffer::union(mask.as_ref(), argument_nulls(column).as_ref())
        });
        if nulls.as_ref().is_some_and(|n| n.null_count() == n.len()) {
            return Ok(());
        }
        let mut columns = Vec::with_capacity(values.len());
        for (value, field) in values.iter().zip(&self.fields) {
            columns.push(if value.data_type() == field.data_type() {
                value.clone()
            } else {
                let prepared = make_array(prepare_nested(value.as_ref())?);
                cast(&prepared, field.data_type())?
            });
        }
        self.insert(&columns, nulls.as_ref())
    }
}

impl Accumulator for TupleAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        // A small dictionary or view can reference the same large value thousands
        // of times. Limit how many copies we materialize before deduplication.
        const CHUNK_ROWS: usize = 64;
        let len = values[0].len();
        if len <= CHUNK_ROWS || !self.chunked {
            return self.update_chunk(values);
        }
        for offset in (0..len).step_by(CHUNK_ROWS) {
            let size = CHUNK_ROWS.min(len - offset);
            let chunk = values
                .iter()
                .map(|v| v.slice(offset, size))
                .collect::<Vec<_>>();
            self.update_chunk(&chunk)?;
        }
        Ok(())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let columns = self
            .converter
            .convert_rows(self.keys.iter().map(OwnedRow::row))?;
        let tuples = StructArray::try_new(self.fields.clone(), columns, None)?;
        Ok(vec![
            SingleRowListArrayBuilder::new(Arc::new(tuples)).build_large_list_scalar(),
        ])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let [state] = states else {
            return exec_err!("expected one COUNT(DISTINCT) state, got {}", states.len());
        };
        let lists = state.as_list_opt::<i64>().ok_or_else(|| {
            exec_datafusion_err!("expected a tuple list, got {}", state.data_type())
        })?;
        for tuples in lists.iter() {
            let tuples =
                tuples.ok_or_else(|| exec_datafusion_err!("null COUNT(DISTINCT) tuple state"))?;
            let tuples = tuples.as_struct_opt().ok_or_else(|| {
                exec_datafusion_err!("expected a struct, got {}", tuples.data_type())
            })?;
            if tuples.null_count() != 0 {
                return exec_err!("null tuple in COUNT(DISTINCT) state");
            }
            self.insert(tuples.columns(), None)?;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let count = i64::try_from(self.keys.len())
            .map_err(|_| exec_datafusion_err!("COUNT(DISTINCT) exceeds Int64"))?;
        Ok(ScalarValue::Int64(Some(count)))
    }

    fn size(&self) -> usize {
        // The plan shares the tuple fields across all groups. RowConverter::size
        // includes the converter itself, already counted in the accumulator.
        size_of_val(self) - size_of::<RowConverter>()
            + self.converter.size()
            + self.keys.capacity() * size_of::<OwnedRow>()
            + self.key_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::{
        LargeListBuilder, ListBuilder, MapBuilder, StringBuilder, StringDictionaryBuilder,
    };
    use arrow_array::types::{Int8Type, Int32Type};
    use arrow_array::{
        Int8Array, Int32Array, Int64Array, LargeListViewArray, StringArray, StringViewArray,
    };
    use arrow_buffer::Buffer;
    use datafusion::logical_expr::{EmitTo, GroupsAccumulator};
    use datafusion::physical_expr::GroupsAccumulatorAdapter;
    use rstest::rstest;

    #[rstest]
    #[case::direct(false, 0)]
    #[case::list(true, 1)]
    fn tuple_count_limits_dictionary_cast_to_group_keys(
        #[case] nested: bool,
        #[case] null_count: i64,
    ) {
        // Two keys name "red". A null key and a key mapping to null are
        // equivalent inside a valid list, but disqualify a direct argument.
        let keys = Int32Array::from(vec![Some(0), Some(1), Some(2), Some(3), Some(4), None]);
        let values = StringArray::from(vec![
            Some("red"),
            Some("blue"),
            Some("red"),
            Some("green"),
            None,
        ]);
        let mut tags: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(keys, Arc::new(values)).unwrap());
        if nested {
            tags = Arc::new(ListArray::new(
                Arc::new(Field::new_list_field(tags.data_type().clone(), true)),
                OffsetBuffer::from_repeated_length(1, tags.len()),
                tags,
                None,
            ));
        }
        let input = [
            tags.clone(),
            Arc::new(Int32Array::from(vec![1; tags.len()])),
        ];
        let fields = input
            .each_ref()
            .map(|a| Arc::new(Field::new("arg", a.data_type().clone(), true)));
        let udf = TupleCount::try_new(&fields).unwrap();
        let mut groups =
            GroupsAccumulatorAdapter::new(move || Ok(Box::new(TupleAccumulator::try_new(&udf)?)));
        groups
            .update_batch(&input, &[1, 0, 1, 0, 2, 2], None, 3)
            .unwrap();
        // The next batch assigns different compact keys to the same values.
        let next = input.each_ref().map(|arg| arg.slice(0, 2));
        groups.update_batch(&next, &[0, 0], None, 3).unwrap();
        let counts = groups.evaluate(EmitTo::All).unwrap();
        assert_eq!(counts.as_ref(), &Int64Array::from(vec![3, 1, null_count]));

        // Counts alone cannot detect casting the entire dictionary per group.
        let group = make_array(prepare_nested(tags.slice(1, 1).as_ref()).unwrap());
        let dictionary = if nested {
            group.as_list::<i32>().values()
        } else {
            &group
        };
        assert_eq!(
            dictionary.as_any_dictionary().values().as_string::<i32>(),
            &StringArray::from(vec!["blue"])
        );
    }

    #[rstest]
    #[case::first(0)]
    #[case::middle(1)]
    #[case::empty(2)]
    fn tuple_count_limits_list_cast_to_group_slice(#[case] row: usize) {
        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.append_value([Some("before")]);
        tags.append_value([Some("tag"), None]);
        tags.append(true);
        tags.append_value([Some("after")]);
        let tags = tags.finish();

        // DataFusion passes each group a slice with the entire batch's children.
        let group = tags.slice(row, 1);
        let prepared = make_array(prepare_nested(&group).unwrap());
        let list = prepared.as_list::<i32>();
        assert_eq!(list.values(), &tags.value(row));
        assert_eq!(list, &group);
    }

    #[test]
    fn tuple_count_trims_each_level_of_a_nested_list() {
        let mut lists = LargeListBuilder::new(ListBuilder::new(StringBuilder::new()));
        lists.append_value([Some([Some("before")])]);
        lists.append_value([Some([Some("tag")]), None]);
        lists.append_value([Some([Some("after")])]);
        let group = lists.finish().slice(1, 1);
        let prepared = make_array(prepare_nested(&group).unwrap());
        let outer = prepared.as_list::<i64>();
        let inner = outer.values().as_list::<i32>();
        assert_eq!(outer, &group);
        assert_eq!(inner.len(), 2);
        assert_eq!(inner.values().len(), 1);
    }

    #[rstest]
    #[case::list(false, vec![Some("tag"), Some("second")])]
    #[case::dictionary_of_lists(true, vec![Some("second"), Some("tag"), Some("second")])]
    fn tuple_count_preserves_required_list_items_with_unused_dictionary_nulls(
        #[case] wrapped: bool,
        #[case] expected: Vec<Option<&str>>,
    ) {
        let dictionary = DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![0, 1]),
            Arc::new(StringArray::from(vec![Some("tag"), Some("second"), None])),
        )
        .unwrap();
        let ty = DataType::new_list(dictionary.data_type().clone(), false);
        let list = ArrayData::builder(ty.clone())
            .len(2)
            .add_buffer(Buffer::from_slice_ref([0_i32, 1, 2]))
            .add_child_data(dictionary.to_data())
            .build()
            .unwrap();
        let input = if wrapped {
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![1, 0, 1]), make_array(list))
                .unwrap()
                .into_data()
        } else {
            list
        };
        let prepared = make_array(prepare_nested(make_array(input).as_ref()).unwrap());
        let casted = cast(&prepared, &state_type(&ty)).unwrap();
        let items = casted.as_list::<i64>().values().as_string::<i64>();
        assert_eq!(items.iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn tuple_count_skips_dictionary_values_under_null_lists() {
        let dict = DictionaryArray::<Int8Type>::from_iter(["hidden", "hidden", "kept"]);
        let lists = ListArray::new(
            Arc::new(Field::new_list_field(dict.data_type().clone(), true)),
            OffsetBuffer::from_lengths([2, 1]),
            Arc::new(dict),
            Some(NullBuffer::from(vec![false, true])),
        );
        let prepared = make_array(prepare_nested(&lists).unwrap());
        let lists = prepared.as_list::<i64>();
        assert!(lists.is_null(0));
        assert_eq!(lists.value_offsets(), [0, 0, 1]);
        assert_eq!(lists.values().as_string::<i64>().value(0), "kept");
    }

    #[test]
    fn tuple_count_follows_nulls_through_dictionary_runs() {
        let strings = StringViewArray::from(vec![None, Some("selected string view")]);
        let dict = DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![Some(1), Some(0), None]),
            Arc::new(strings),
        )
        .unwrap();
        let runs = RunArray::<Int32Type>::try_new(&Int32Array::from(vec![2, 4, 5]), &dict).unwrap();
        let keys = Int8Array::from(vec![3, 1, 4, 0]);
        let input: ArrayRef =
            Arc::new(DictionaryArray::<Int8Type>::try_new(keys, Arc::new(runs)).unwrap());
        assert_eq!(
            argument_nulls(&input),
            Some(NullBuffer::from(vec![false, true, false, true]))
        );
        let prepared = make_array(prepare_nested(input.as_ref()).unwrap());
        let casted = cast(&prepared, &DataType::LargeUtf8).unwrap();
        assert_eq!(
            casted.as_string::<i64>().iter().collect::<Vec<_>>(),
            [
                None,
                Some("selected string view"),
                None,
                Some("selected string view")
            ]
        );
    }

    #[test]
    fn tuple_count_selects_sliced_views_of_dictionary_runs() {
        let dict = DictionaryArray::<Int32Type>::from_iter(["unused", "a", "b", "c"]);
        let runs =
            RunArray::<Int32Type>::try_new(&Int32Array::from(vec![1, 2, 3, 5]), &dict).unwrap();
        let views = LargeListViewArray::new(
            Arc::new(Field::new_list_field(runs.data_type().clone(), true)),
            vec![0, 2, 1, 0].into(),
            vec![1, 2, 2, 1].into(),
            Arc::new(runs),
            None,
        );
        let prepared = make_array(prepare_nested(&views.slice(1, 2)).unwrap());
        let lists = prepared.as_list::<i64>();
        assert_eq!(lists.value_offsets(), [0, 2, 4]);
        assert_eq!(
            lists.values().as_string::<i64>().iter().collect::<Vec<_>>(),
            [Some("b"), Some("c"), Some("a"), Some("b")]
        );
    }

    #[test]
    fn tuple_count_ignores_logical_nulls_and_keeps_only_distinct_keys() {
        let values = Arc::new(StringArray::from(vec![Some("a"), None, Some("a")]));
        // Repeat across chunk boundaries, including a final short chunk.
        let keys = Int8Array::from([0, 1, 2].repeat(45));
        let dict = DictionaryArray::<Int8Type>::try_new(keys, values).unwrap();
        let mut tags = ["b", "irrelevant", "b"].repeat(45);
        *tags.last_mut().unwrap() = "last";
        let input = [
            Arc::new(dict) as ArrayRef,
            Arc::new(StringArray::from(tags)),
        ];
        let fields: Vec<_> = input
            .iter()
            .map(|a| Arc::new(Field::new("arg", a.data_type().clone(), true)))
            .collect();
        let udf = TupleCount::try_new(&fields).unwrap();
        let mut count = TupleAccumulator::try_new(&udf).unwrap();
        count.update_batch(&input).unwrap();
        let size = count.size();
        count.update_batch(&input).unwrap();
        assert_eq!(count.size(), size);
        assert_eq!(count.evaluate().unwrap(), ScalarValue::Int64(Some(2)));
        let state = count.state().unwrap();
        let ScalarValue::LargeList(list) = &state[0] else {
            panic!("expected a list of tuples")
        };
        let tuples = list.values().as_struct();
        assert_eq!(tuples.len(), 2);
        assert!(
            tuples
                .column(0)
                .as_string::<i64>()
                .iter()
                .all(|v| v == Some("a"))
        );
        let mut tags = tuples
            .column(1)
            .as_string::<i64>()
            .iter()
            .collect::<Vec<_>>();
        tags.sort_unstable();
        assert_eq!(tags, [Some("b"), Some("last")]);
    }

    #[test]
    fn tuple_count_round_trips_nested_dictionaries() {
        let mut map = MapBuilder::new(
            None,
            StringBuilder::new(),
            StringDictionaryBuilder::<Int8Type>::new(),
        );
        for value in ["a", "b", "a"] {
            map.keys().append_value("key");
            map.values().append(value).unwrap();
            map.append(true).unwrap();
        }
        let dictionary = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let view = DataType::ListView(Arc::new(Field::new_list_field(dictionary, true)));
        let lists = cast(&StringArray::from(vec!["x", "x", "y"]), &view).unwrap();
        let input = [Arc::new(map.finish()) as ArrayRef, lists];
        let fields: Vec<_> = input
            .iter()
            .map(|a| Arc::new(Field::new("arg", a.data_type().clone(), true)))
            .collect();
        let udf = TupleCount::try_new(&fields).unwrap();
        let mut worker = TupleAccumulator::try_new(&udf).unwrap();
        for row in 0..input[0].len() {
            let group = input.each_ref().map(|arg| arg.slice(row, 1));
            worker.update_batch(&group).unwrap();
        }
        let state = worker.state().unwrap()[0].to_array_of_size(1).unwrap();
        let mut merger = TupleAccumulator::try_new(&udf).unwrap();
        merger.merge_batch(&[state]).unwrap();
        assert_eq!(merger.evaluate().unwrap(), ScalarValue::Int64(Some(3)));

        assert!(matches!(
            worker.fields[0].data_type(),
            DataType::LargeList(_)
        ));
    }
}
