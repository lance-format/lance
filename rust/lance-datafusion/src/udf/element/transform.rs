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
};
use arrow_buffer::OffsetBuffer;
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

fn transform<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    compiled: &Compiled,
    output: &DataType,
) -> Result<ArrayRef> {
    let (schema, physical) = compiled;
    let elements = list.values().as_struct();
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
    let selected = selected.as_struct();
    let columns = selected
        .columns()
        .iter()
        .map(|column| with_nulls_pushed_down(column, None))
        .collect::<Result<Vec<_>>>()?;
    let batch = RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(selected.len())),
    )?;
    let values = physical.evaluate(&batch)?.into_array(batch.num_rows())?;
    let values = take(&values, &restored_indices.finish(), None)?;
    let item = match output {
        DataType::List(item) | DataType::LargeList(item) => item.clone(),
        other => return exec_err!("{TRANSFORM_ELEMENTS}: unexpected output type {other}"),
    };
    Ok(Arc::new(GenericListArray::<O>::try_new(
        item,
        OffsetBuffer::from_lengths(lengths),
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
