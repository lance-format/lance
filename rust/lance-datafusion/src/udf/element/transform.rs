// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vectorized SQL expressions over list elements, with inferred output types.

use super::{
    Compiled, MAX_COMPILED, element_schema, filtered_list_type, first_non_immutable_function,
    predicate_str, with_nulls_pushed_down,
};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use arrow::compute::{cast, take};
use arrow_array::builder::UInt64Builder;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, GenericListArray, OffsetSizeTrait, RecordBatch, RecordBatchOptions,
    StructArray,
};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, FieldRef};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_common::{DataFusionError, Result, exec_err, plan_err};

use crate::planner::Planner;

const TRANSFORM_ELEMENTS: &str = "transform_elements";
type ExpressionKey = (String, DataType);
static COMPILED: LazyLock<Mutex<HashMap<ExpressionKey, Compiled>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn compile(expression: &str, list_type: &DataType) -> Result<Compiled> {
    let key = (expression.to_string(), list_type.clone());
    if let Some(compiled) = COMPILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
    {
        return Ok(compiled.clone());
    }
    let schema = element_schema(list_type, TRANSFORM_ELEMENTS)?;
    let planner = Planner::new(schema.clone());
    let expression_error = |err: lance_core::Error| {
        DataFusionError::Plan(format!(
            "{TRANSFORM_ELEMENTS}: cannot plan expression '{expression}' over element fields: {err}"
        ))
    };
    let expr = planner.parse_expr(expression).map_err(expression_error)?;
    // Reject before constant folding: cached expressions cannot depend on time
    // or invocation order.
    if let Some(function) = first_non_immutable_function(&expr)? {
        return plan_err!(
            "{TRANSFORM_ELEMENTS}: expression '{expression}' calls non-immutable {function}()"
        );
    }
    let expr = planner.optimize_expr(expr).map_err(expression_error)?;
    let physical = planner
        .create_physical_expr(&expr)
        .map_err(expression_error)?;
    let compiled = (schema, physical);
    let mut cache = COMPILED.lock().unwrap_or_else(PoisonError::into_inner);
    if cache.len() >= MAX_COMPILED {
        cache.clear();
    }
    cache.insert(key, compiled.clone());
    Ok(compiled)
}

fn output_type(input: &DataType, compiled: &Compiled) -> Result<DataType> {
    let (schema, physical) = compiled;
    let item = Arc::new(Field::new(
        "item",
        physical.data_type(schema.as_ref())?,
        true,
    ));
    Ok(match input {
        DataType::LargeList(_) => DataType::LargeList(item),
        _ => DataType::List(item),
    })
}

fn evaluate_elements(elements: &StructArray, compiled: &Compiled) -> Result<ArrayRef> {
    let (schema, physical) = compiled;
    let columns = elements
        .columns()
        .iter()
        .map(|column| with_nulls_pushed_down(column, None))
        .collect::<Result<Vec<_>>>()?;
    let batch = RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(elements.len())),
    )?;
    physical.evaluate(&batch)?.into_array(batch.num_rows())
}

fn transform_with_nulls<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    elements: &StructArray,
    compiled: &Compiled,
) -> Result<(OffsetBuffer<O>, ArrayRef)> {
    let mut indices = UInt64Builder::new();
    let mut restored_indices = UInt64Builder::new();
    let mut lengths = Vec::with_capacity(list.len());
    let mut position = 0u64;
    for row in 0..list.len() {
        if list.is_null(row) {
            lengths.push(0);
            continue;
        }
        let start = list.value_offsets()[row].as_usize();
        let end = list.value_offsets()[row + 1].as_usize();
        lengths.push(end - start);
        for index in start..end {
            if elements.is_null(index) {
                restored_indices.append_null();
            } else {
                indices.append_value(index as u64);
                restored_indices.append_value(position);
                position += 1;
            }
        }
    }
    // Neither NULL lists nor NULL elements may expose their backing values to
    // fallible expressions. Restore NULL elements after vectorized evaluation.
    let selected = take(elements, &indices.finish(), None)?;
    let values = evaluate_elements(selected.as_struct(), compiled)?;
    let values = take(&values, &restored_indices.finish(), None)?;
    Ok((OffsetBuffer::from_lengths(lengths), values))
}

fn push_buffer_range(buf: &arrow::buffer::Buffer, out: &mut Vec<(usize, usize)>) {
    let start = buf.as_ptr() as usize;
    out.push((start, start.saturating_add(buf.len().saturating_sub(1))));
}

fn collect_buffer_ranges(data: &arrow::array::ArrayData, out: &mut Vec<(usize, usize)>) {
    if let Some(nulls) = data.nulls() {
        push_buffer_range(nulls.buffer(), out);
    }
    for buf in data.buffers() {
        push_buffer_range(buf, out);
    }
    for child in data.child_data() {
        collect_buffer_ranges(child, out);
    }
}

fn contains_nested_collection(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::FixedSizeList(_, _)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Map(_, _) => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| contains_nested_collection(f.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| contains_nested_collection(f.data_type())),
        DataType::Dictionary(_, value) => contains_nested_collection(value),
        DataType::RunEndEncoded(_, value) => contains_nested_collection(value.data_type()),
        _ => false,
    }
}

fn contains_view_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::Map(f, _) => contains_view_type(f.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| contains_view_type(f.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| contains_view_type(f.data_type())),
        DataType::Dictionary(_, value) => contains_view_type(value),
        DataType::RunEndEncoded(_, value) => contains_view_type(value.data_type()),
        _ => false,
    }
}

fn shares_buffer_range(input: &arrow::array::ArrayData, output: &arrow::array::ArrayData) -> bool {
    let mut input_ranges = Vec::new();
    let mut output_ranges = Vec::new();
    collect_buffer_ranges(input, &mut input_ranges);
    collect_buffer_ranges(output, &mut output_ranges);
    input_ranges.sort_unstable();
    output_ranges.sort_unstable();
    let (mut i, mut j) = (0, 0);
    while i < input_ranges.len() && j < output_ranges.len() {
        let (is, ie) = input_ranges[i];
        let (os, oe) = output_ranges[j];
        if is <= oe && os <= ie {
            return true;
        }
        if ie <= oe {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

fn transform<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    compiled: &Compiled,
    output: &DataType,
) -> Result<ArrayRef> {
    let item = match output {
        DataType::List(item) | DataType::LargeList(item) => item.clone(),
        other => return exec_err!("{TRANSFORM_ELEMENTS}: unexpected output type {other}"),
    };
    let elements = list.values().as_struct();
    let value_offsets = list.value_offsets();
    let start = value_offsets[0].as_usize();
    let end = value_offsets[list.len()].as_usize();
    let (offsets, values) = if list.null_count() == 0
        && elements.null_count() == 0
        && !elements.is_empty()
        && start == 0
        && end == elements.len()
        && !contains_nested_collection(elements.data_type())
        && !contains_view_type(item.data_type())
    {
        let values = evaluate_elements(elements, compiled)?;
        let values = if shares_buffer_range(&elements.to_data(), &values.to_data()) {
            // Compact the already-evaluated result without re-running the expression
            // when output buffers overlap input allocations.
            let indices = arrow_array::UInt64Array::from_iter_values(0..values.len() as u64);
            take(&values, &indices, None)?
        } else {
            values
        };
        let offsets = OffsetBuffer::new(ScalarBuffer::from(value_offsets.to_vec()));
        (offsets, values)
    } else {
        transform_with_nulls(list, elements, compiled)?
    };
    Ok(Arc::new(GenericListArray::<O>::try_new(
        item,
        offsets,
        values,
        list.nulls().cloned(),
    )?))
}

/// Transform each non-NULL struct element with an immutable SQL expression.
#[derive(Debug, PartialEq, Eq, Hash)]
struct TransformElements {
    signature: Signature,
}

impl Default for TransformElements {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for TransformElements {
    fn name(&self) -> &str {
        TRANSFORM_ELEMENTS
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        plan_err!("{TRANSFORM_ELEMENTS}: output type requires a non-null expression string literal")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [list, expression] = args.arg_fields else {
            return plan_err!(
                "{TRANSFORM_ELEMENTS} takes (list<struct>, expression string literal)"
            );
        };
        if !matches!(
            expression.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return plan_err!("{TRANSFORM_ELEMENTS}: expression must be a non-null string literal");
        }
        let Some(Some(literal)) = args.scalar_arguments.get(1) else {
            return plan_err!("{TRANSFORM_ELEMENTS}: expression must be a non-null string literal");
        };
        let Some(expression) = predicate_str(literal) else {
            return plan_err!("{TRANSFORM_ELEMENTS}: expression must be a non-null string literal");
        };
        let input = filtered_list_type(list.data_type());
        let compiled = compile(expression, &input)?;
        Ok(Arc::new(Field::new(
            TRANSFORM_ELEMENTS,
            output_type(&input, &compiled)?,
            list.is_nullable(),
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [list, ColumnarValue::Scalar(literal)] = args.args.as_slice() else {
            return exec_err!(
                "{TRANSFORM_ELEMENTS} takes (list<struct>, expression string literal)"
            );
        };
        let Some(expression) = predicate_str(literal) else {
            return exec_err!("{TRANSFORM_ELEMENTS}: expression must be a non-null string literal");
        };
        let list = list.to_array(args.number_rows)?;
        let input = filtered_list_type(list.data_type());
        let compiled = compile(expression, &input)?;
        let output = output_type(&input, &compiled)?;
        let list = if list.data_type() == &input {
            list
        } else {
            cast(&list, &input)?
        };
        let result = match list.data_type() {
            DataType::List(_) => transform(list.as_list::<i32>(), &compiled, &output)?,
            DataType::LargeList(_) => transform(list.as_list::<i64>(), &compiled, &output)?,
            other => return exec_err!("{TRANSFORM_ELEMENTS}: unexpected input type {other}"),
        };
        Ok(ColumnarValue::Array(result))
    }
}

/// The expression transform registered alongside the element predicates.
pub fn transform_elements_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(TransformElements::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, StringArray};
    use arrow_buffer::{BooleanBuffer, NullBuffer};
    use arrow_schema::Fields;
    use datafusion_common::ScalarValue;

    fn struct_fields() -> Fields {
        Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("label", DataType::Utf8, true),
        ])
    }

    fn make_elements(
        a: Vec<Option<i32>>,
        labels: Vec<Option<&str>>,
        element_nulls: Option<Vec<bool>>,
    ) -> StructArray {
        let nulls = element_nulls.map(|v| NullBuffer::from(BooleanBuffer::from(v)));
        StructArray::try_new(
            struct_fields(),
            vec![
                Arc::new(Int32Array::from(a)),
                Arc::new(StringArray::from(labels)),
            ],
            nulls,
        )
        .unwrap()
    }

    fn make_list<O: OffsetSizeTrait>(
        elements: StructArray,
        offsets: Vec<O>,
        nulls: Option<NullBuffer>,
    ) -> GenericListArray<O> {
        let item = Arc::new(Field::new("item", elements.data_type().clone(), true));
        GenericListArray::<O>::try_new(
            item,
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(elements),
            nulls,
        )
        .unwrap()
    }

    fn run_transform<O: OffsetSizeTrait>(list: &GenericListArray<O>, expr: &str) -> ArrayRef {
        let input = list.data_type().clone();
        let compiled = compile(expr, &input).unwrap();
        let output = output_type(&input, &compiled).unwrap();
        transform(list, &compiled, &output).unwrap()
    }

    #[test]
    fn test_fast_path_nonnull_list_and_large_list() {
        let elements = make_elements(
            vec![Some(1), Some(2), Some(5), Some(10)],
            vec![Some("a"), Some("b"), Some("c"), Some("d")],
            None,
        );

        let list = make_list::<i32>(elements.clone(), vec![0, 2, 2, 4], None);
        let out = run_transform(&list, "10 / a");
        let out_list = out.as_list::<i32>();
        assert_eq!(out_list.value_offsets(), &[0, 2, 2, 4]);
        assert_eq!(
            out_list
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![10, 5, 2, 1])
        );

        let large_list = make_list::<i64>(elements, vec![0, 2, 2, 4], None);
        let out = run_transform(&large_list, "10 / a");
        let out_list = out.as_list::<i64>();
        assert_eq!(out_list.value_offsets(), &[0, 2, 2, 4]);
        assert_eq!(
            out_list
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![10, 5, 2, 1])
        );
    }

    #[test]
    fn test_sliced_uses_compact_buffers_and_excludes_out_of_slice_values() {
        // Prefix and suffix slices each isolate one endpoint guard against fallible values.
        let elements = make_elements(
            vec![Some(0), Some(2), Some(5), Some(0)],
            vec![Some("head"), Some("ok1"), Some("ok2"), Some("tail")],
            None,
        );
        let list = make_list::<i32>(elements, vec![0, 1, 2, 3, 4], None);

        let prefix_list = make_list::<i32>(
            make_elements(
                vec![Some(2), Some(5), Some(0)],
                vec![Some("ok1"), Some("ok2"), Some("tail")],
                None,
            ),
            vec![0, 1, 2, 3],
            None,
        );
        let out_prefix_div = run_transform(&prefix_list.slice(0, 2), "10 / a");
        assert_eq!(
            out_prefix_div
                .as_list::<i32>()
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![5, 2])
        );

        let suffix_list = make_list::<i32>(
            make_elements(
                vec![Some(0), Some(2), Some(5)],
                vec![Some("head"), Some("ok1"), Some("ok2")],
                None,
            ),
            vec![0, 1, 2, 3],
            None,
        );
        let out_suffix_div = run_transform(&suffix_list.slice(1, 2), "10 / a");
        assert_eq!(
            out_suffix_div
                .as_list::<i32>()
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![5, 2])
        );

        // Partial child range projection must not retain the full backing child buffer.
        let out_proj = run_transform(&list.slice(0, 1), "a");
        let out_proj_list = out_proj.as_list::<i32>();
        assert_eq!(out_proj_list.values().len(), 1);
        assert_eq!(
            out_proj_list.values().to_data().buffers()[0].len(),
            std::mem::size_of::<i32>()
        );

        // A full-span list wrapping an already-sliced child array must not retain the
        // large backing child allocation when projecting a column directly.
        let wide_elements =
            make_elements((0..1024).map(Some).collect(), vec![Some("x"); 1024], None);
        let sliced_elements = wide_elements.slice(0, 1);
        let wrapped = make_list::<i32>(sliced_elements, vec![0, 1], None);
        let out_wrapped = run_transform(&wrapped, "a");
        let out_data = out_wrapped.as_list::<i32>().values().to_data();
        let out_buf = &out_data.buffers()[0];
        assert_eq!(out_wrapped.as_list::<i32>().values().len(), 1);
        assert!(
            out_buf.capacity() <= 64,
            "expected compact child buffer capacity, got {}",
            out_buf.capacity()
        );

        // Sliced empty-element LargeList must not retain the full backing offset buffer.
        let empty_elements = make_elements(vec![], vec![], None);
        let many_empty = make_list::<i64>(empty_elements, vec![0; 1025], None);
        let one_empty = many_empty.slice(0, 1);
        let out_empty = run_transform(&one_empty, "42");
        let out_empty_list = out_empty.as_list::<i64>();
        assert_eq!(out_empty_list.value_offsets(), &[0, 0]);
        assert_ne!(
            out_empty_list.offsets().inner().inner().as_ptr(),
            one_empty.offsets().inner().inner().as_ptr()
        );

        // Full-span list with oversized Utf8 backing buffer must fall back to gather.
        let big_str = String::from_utf8(vec![b'x'; 4096]).unwrap();
        let big_str_arr = StringArray::from(vec![big_str.as_str()]);
        let big_data = arrow::array::ArrayData::builder(DataType::Utf8)
            .len(1)
            .add_buffer(arrow::buffer::Buffer::from_slice_ref([0i32, 1i32]))
            .add_buffer(big_str_arr.to_data().buffers()[1].clone())
            .build()
            .unwrap();
        let str_struct = StructArray::try_new(
            Fields::from(vec![Field::new("label", DataType::Utf8, true)]),
            vec![arrow::array::make_array(big_data)],
            None,
        )
        .unwrap();
        let str_list = make_list::<i32>(str_struct, vec![0, 1], None);
        let out_str = run_transform(&str_list, "label");
        let out_str_data = out_str.as_list::<i32>().values().to_data();
        assert!(out_str_data.buffers()[1].capacity() <= 64);

        // Zero-length Utf8 data buffer sliced from a large allocation must not be retained
        // when cast to LargeUtf8.
        let zero_slice_buf = big_str_arr.to_data().buffers()[1].slice_with_length(0, 0);
        let zero_data = arrow::array::ArrayData::builder(DataType::Utf8)
            .len(1)
            .add_buffer(arrow::buffer::Buffer::from_slice_ref([0i32, 0i32]))
            .add_buffer(zero_slice_buf.clone())
            .build()
            .unwrap();
        let zero_struct = StructArray::try_new(
            Fields::from(vec![Field::new("label", DataType::Utf8, true)]),
            vec![arrow::array::make_array(zero_data)],
            None,
        )
        .unwrap();
        let zero_list = make_list::<i32>(zero_struct, vec![0, 1], None);
        let out_zero = run_transform(&zero_list, "arrow_cast(label, 'LargeUtf8')");
        let out_zero_data = out_zero.as_list::<i32>().values().to_data();
        assert_ne!(out_zero_data.buffers()[1].as_ptr(), zero_slice_buf.as_ptr());

        // Zero-length custom allocation at the boundary address usize::MAX must not keep its owner alive.
        let owner = Arc::new(vec![0u8; 4096]);
        let weak_owner = Arc::downgrade(&owner);
        let max_ptr = std::ptr::NonNull::new(usize::MAX as *mut u8).unwrap();
        let custom_buf =
            unsafe { arrow::buffer::Buffer::from_custom_allocation(max_ptr, 0, owner) };
        let custom_data = arrow::array::ArrayData::builder(DataType::Utf8)
            .len(1)
            .add_buffer(arrow::buffer::Buffer::from_slice_ref([0i32, 0i32]))
            .add_buffer(custom_buf)
            .build()
            .unwrap();
        let custom_struct = StructArray::try_new(
            Fields::from(vec![Field::new("label", DataType::Utf8, true)]),
            vec![arrow::array::make_array(custom_data)],
            None,
        )
        .unwrap();
        let custom_list = make_list::<i32>(custom_struct, vec![0, 1], None);
        let out_custom = run_transform(&custom_list, "arrow_cast(label, 'LargeUtf8')");
        drop(custom_list);
        assert!(weak_owner.upgrade().is_none());
        assert_eq!(out_custom.len(), 1);

        // Full-span list with oversized child validity buffer must fall back to gather.
        let mut big_bits = vec![true; 4096];
        big_bits[1] = false;
        let big_nulls = NullBuffer::from(BooleanBuffer::from(big_bits)).slice(0, 2);
        let a_arr = Int32Array::new(ScalarBuffer::from(vec![1, 2]), Some(big_nulls));
        let null_struct = StructArray::try_new(
            Fields::from(vec![Field::new("a", DataType::Int32, true)]),
            vec![Arc::new(a_arr)],
            None,
        )
        .unwrap();
        let null_list = make_list::<i32>(null_struct, vec![0, 2], None);
        let out_null = run_transform(&null_list, "a");
        assert!(
            out_null
                .as_list::<i32>()
                .values()
                .nulls()
                .is_none_or(|n| n.buffer().capacity() <= 64)
        );

        // Nested list with unreferenced backing values must fall back to gather so
        // strict casts never inspect hidden elements.
        let inner_values = Arc::new(StringArray::from(vec!["bad", "7"])) as ArrayRef;
        let inner_item = Arc::new(Field::new("item", DataType::Utf8, true));
        let nested_list = arrow_array::ListArray::try_new(
            inner_item,
            OffsetBuffer::new(ScalarBuffer::from(vec![1i32, 2i32])),
            inner_values,
            None,
        )
        .unwrap();
        let nested_struct = StructArray::try_new(
            Fields::from(vec![Field::new(
                "nested",
                nested_list.data_type().clone(),
                true,
            )]),
            vec![Arc::new(nested_list)],
            None,
        )
        .unwrap();
        let outer = make_list::<i32>(nested_struct, vec![0, 1], None);
        let out_nested = run_transform(&outer, "arrow_cast(nested, 'List(Int32)')");
        let inner_out = out_nested.as_list::<i32>().values().as_list::<i32>();
        assert_eq!(inner_out.value_offsets(), &[0, 1]);
        assert_eq!(
            inner_out
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![7])
        );
    }

    #[test]
    fn test_fast_path_empty_and_empty_slices() {
        // Completely empty list.
        let empty_elements = make_elements(vec![], vec![], None);
        let empty = make_list::<i32>(empty_elements, vec![0], None);
        let out = run_transform(&empty, "10 / a");
        assert_eq!(out.len(), 0);
        assert_eq!(out.as_list::<i32>().value_offsets(), &[0]);

        // Empty slice with start > 0.
        let elements = make_elements(vec![Some(0), Some(0)], vec![Some("x"), Some("y")], None);
        let list = make_list::<i32>(elements, vec![0, 1, 2], None);
        let empty_slice = list.slice(1, 0);
        let out = run_transform(&empty_slice, "10 / a");
        assert_eq!(out.len(), 0);
        assert_eq!(out.as_list::<i32>().value_offsets(), &[0]);

        // List of empty lists: [[], []].
        let elements = make_elements(vec![], vec![], None);
        let empty_inner = make_list::<i32>(elements, vec![0, 0, 0], None);
        let out = run_transform(&empty_inner, "10 / a");
        assert_eq!(out.len(), 2);
        assert_eq!(out.as_list::<i32>().value_offsets(), &[0, 0, 0]);
        assert_eq!(out.as_list::<i32>().values().len(), 0);
    }

    #[test]
    fn test_fast_path_preserves_all_valid_null_buffer() {
        let elements = make_elements(vec![Some(2), Some(5)], vec![Some("a"), Some("b")], None);
        let all_valid = NullBuffer::from(BooleanBuffer::from(vec![true, true]));
        let list = make_list::<i32>(elements, vec![0, 1, 2], Some(all_valid));
        assert_eq!(list.null_count(), 0);
        assert!(list.nulls().is_some());

        let out = run_transform(&list, "10 / a");
        let out_list = out.as_list::<i32>();
        assert_eq!(out_list.null_count(), 0);
        assert!(out_list.nulls().is_some());
        assert_eq!(
            out_list
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![5, 2])
        );
    }

    #[test]
    fn test_slow_path_null_list_and_null_elements_and_nested_nulls() {
        // Row 0: valid [a=2]
        // Row 1: NULL list spanning backing element a=0 (must NOT be evaluated)
        // Row 2: valid [NULL struct (a=0), a=5] (NULL struct must NOT be evaluated)
        let elements = make_elements(
            vec![Some(2), Some(0), Some(0), Some(5)],
            vec![Some("ok"), Some("hidden"), None, Some("ok2")],
            Some(vec![true, true, false, true]),
        );
        let list_nulls = NullBuffer::from(BooleanBuffer::from(vec![true, false, true]));
        let list = make_list::<i32>(elements, vec![0, 1, 2, 4], Some(list_nulls));
        let out = run_transform(&list, "10 / a");
        let out_list = out.as_list::<i32>();
        assert_eq!(out_list.null_count(), 1);
        assert!(out_list.is_null(1));
        assert_eq!(out_list.value_offsets(), &[0, 1, 1, 3]);
        assert_eq!(
            out_list
                .values()
                .as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![Some(5), None, Some(2)])
        );

        // Nested struct child null with non-null outer list and non-null outer struct.
        let inner_fields = Fields::from(vec![Field::new("x", DataType::Int32, true)]);
        let inner = StructArray::try_new(
            inner_fields.clone(),
            vec![Arc::new(Int32Array::from(vec![Some(0), Some(5)]))],
            Some(NullBuffer::from(BooleanBuffer::from(vec![false, true]))),
        )
        .unwrap();
        let outer = StructArray::try_new(
            Fields::from(vec![Field::new(
                "nested",
                DataType::Struct(inner_fields),
                true,
            )]),
            vec![Arc::new(inner)],
            None,
        )
        .unwrap();
        let list = make_list::<i32>(outer, vec![0, 2], None);
        let out = run_transform(&list, "coalesce(10 / nested.x, -1)");
        let out_list = out.as_list::<i32>();
        assert_eq!(
            out_list
                .values()
                .as_primitive::<arrow_array::types::Int64Type>(),
            &arrow_array::Int64Array::from(vec![Some(-1), Some(2)])
        );
    }

    #[test]
    fn test_udf_entrypoint_parity() {
        let elements = make_elements(
            vec![Some(1), Some(2), Some(3), Some(4)],
            vec![Some("a"), Some("b"), Some("c"), Some("d")],
            None,
        );
        let list = Arc::new(make_list::<i32>(elements, vec![0, 2, 4], None)) as ArrayRef;
        let udf = transform_elements_udf();
        let expr_scalar = ScalarValue::Utf8(Some("upper(label)".to_string()));
        let args = ScalarFunctionArgs {
            args: vec![
                datafusion::logical_expr::ColumnarValue::Array(list.clone()),
                datafusion::logical_expr::ColumnarValue::Scalar(expr_scalar),
            ],
            arg_fields: vec![
                Arc::new(Field::new("l", list.data_type().clone(), true)),
                Arc::new(Field::new("e", DataType::Utf8, false)),
            ],
            number_rows: list.len(),
            return_field: Arc::new(Field::new(
                TRANSFORM_ELEMENTS,
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            )),
            config_options: Arc::new(Default::default()),
        };
        let out = udf.invoke_with_args(args).unwrap().into_array(2).unwrap();
        assert_eq!(
            out.as_list::<i32>().values().as_string::<i32>(),
            &StringArray::from(vec!["A", "B", "C", "D"])
        );
    }
}
