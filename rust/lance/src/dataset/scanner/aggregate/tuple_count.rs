// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact multi-argument COUNT(DISTINCT) for single and distributed scans.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::ArrayData;
use arrow::compute::{cast, take_arrays};
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, GenericListArray, LargeListArray, ListArray, MapArray, OffsetSizeTrait,
    StructArray, UInt64Array, make_array,
};
use arrow_buffer::NullBuffer;
use arrow_row::{OwnedRow, RowConverter, SortField};
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema};
use datafusion::common::utils::SingleRowListArrayBuilder;
use datafusion::common::{Result, ScalarValue, exec_datafusion_err, exec_err};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{Accumulator, AggregateUDFImpl, Signature, Volatility};
use lance_arrow::list::ListArrayExt;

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
    let values = prepare_nested(list.trimmed_values().to_data())?;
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

fn prepare_nested(data: ArrayData) -> Result<ArrayData> {
    match data.data_type() {
        // Maps use the list layout. Keep entry order when widening their offsets.
        DataType::Map(..) => return prepare_list(ListArray::from(MapArray::from(data))),
        DataType::List(_) => return prepare_list(ListArray::from(data)),
        DataType::LargeList(_) => return prepare_list(LargeListArray::from(data)),
        ty if !ty.is_nested() => return Ok(data),
        _ => {}
    }
    let children = data
        .child_data()
        .iter()
        .cloned()
        .map(prepare_nested)
        .collect::<Result<Vec<_>>>()?;
    let child = |i: usize, f: &FieldRef| {
        Arc::new(
            f.as_ref()
                .clone()
                .with_data_type(children[i].data_type().clone()),
        )
    };
    let ty = match data.data_type() {
        DataType::ListView(f) => DataType::ListView(child(0, f)),
        DataType::LargeListView(f) => DataType::LargeListView(child(0, f)),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(child(0, f), *n),
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .enumerate()
                .map(|(i, f)| child(i, f))
                .collect(),
        ),
        DataType::Dictionary(k, _) => {
            DataType::Dictionary(k.clone(), Box::new(children[0].data_type().clone()))
        }
        DataType::RunEndEncoded(ends, f) => DataType::RunEndEncoded(ends.clone(), child(1, f)),
        other => return exec_err!("unsupported COUNT(DISTINCT) input {other}"),
    };
    Ok(data
        .into_builder()
        .data_type(ty)
        .child_data(children)
        .build()?)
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
            NullBuffer::union(mask.as_ref(), column.logical_nulls().as_ref())
        });
        if nulls.as_ref().is_some_and(|n| n.null_count() == n.len()) {
            return Ok(());
        }
        let mut columns = Vec::with_capacity(values.len());
        for (value, field) in values.iter().zip(&self.fields) {
            columns.push(if value.data_type() == field.data_type() {
                value.clone()
            } else if value.data_type().is_nested() {
                let prepared = make_array(prepare_nested(value.to_data())?);
                cast(&prepared, field.data_type())?
            } else {
                cast(value, field.data_type())?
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
            // Slicing lists leaves the entire child array attached. Take just
            // these rows so a cast cannot unpack the full child on each chunk.
            let indices = UInt64Array::from_iter_values(
                (offset..offset + CHUNK_ROWS.min(len - offset)).map(|i| i as u64),
            );
            self.update_chunk(&take_arrays(values, &indices, None)?)?;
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
    use arrow_array::types::Int8Type;
    use arrow_array::{DictionaryArray, Int8Array, StringArray};
    use arrow_buffer::Buffer;
    use rstest::rstest;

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
        let prepared = make_array(prepare_nested(group.to_data()).unwrap());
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
        let prepared = make_array(prepare_nested(group.to_data()).unwrap());
        let outer = prepared.as_list::<i64>();
        let inner = outer.values().as_list::<i32>();
        assert_eq!(outer, &group);
        assert_eq!(inner.len(), 2);
        assert_eq!(inner.values().len(), 1);
    }

    #[test]
    fn tuple_count_preserves_required_list_items_with_unused_dictionary_nulls() {
        let dictionary = DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![0]),
            Arc::new(StringArray::from(vec![Some("tag"), None])),
        )
        .unwrap();
        let ty = DataType::new_list(dictionary.data_type().clone(), false);
        let list = ArrayData::builder(ty.clone())
            .len(1)
            .add_buffer(Buffer::from_slice_ref([0_i32, 1]))
            .add_child_data(dictionary.to_data())
            .build()
            .unwrap();
        let prepared = make_array(prepare_nested(list).unwrap());
        let casted = cast(&prepared, &state_type(&ty)).unwrap();
        let items = casted.as_list::<i64>().values().as_string::<i64>();
        assert_eq!(items.iter().collect::<Vec<_>>(), [Some("tag")]);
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
