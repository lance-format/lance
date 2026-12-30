// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `any_element(list, predicate)`: a predicate on the elements of a
//! `list<struct>` column, written as an ordinary scalar function call.
//!
//! ```sql
//! any_element(detections, 'label = ''car'' AND confidence > 0.9')
//! ```
//!
//! is TRUE for a row when some element of `detections` satisfies the predicate,
//! with every condition evaluated on that one element. Two separate conditions
//! on the list (`array_has(...) AND ...`) cannot express this: they may each be
//! satisfied by a different element.
//!
//! The predicate is a SQL string literal over the element struct's fields,
//! written as plain column names (`label`, not `d.label`). It is planned with
//! Lance's filter planner against a schema made of those fields, so it accepts
//! what a Lance filter accepts, and it may not name columns outside the element.
//! Because it is a string literal, the call needs no lambda support in the SQL
//! dialect or in Substrait.
//!
//! The result follows SQL three-valued logic, like
//! `array_any_match(list, x -> predicate)`:
//!
//! - NULL when the list is NULL;
//! - TRUE when the predicate is TRUE on at least one element;
//! - otherwise NULL when it is NULL on at least one element (a NULL element
//!   reads as NULL in every field);
//! - otherwise FALSE, which includes the empty list.
//!
//! The predicate is compiled once per (predicate, element type) and cached for
//! the process, so it may only call immutable functions: a call to `now()` or
//! `random()` is rejected when the query is planned.
//!
//! `all_elements(list, predicate)` is the universal counterpart: it is TRUE when
//! every element satisfies the predicate, with the same three-valued logic, so
//! the empty list is TRUE.
//!
//! `count_elements(list, 'predicate')` returns how many elements satisfy the
//! predicate (0 for the empty list, NULL for a NULL list).
//!
//! `find_element(list, 'predicate')` returns the first element whose predicate
//! is TRUE, or NULL when the list is NULL or no element matches.
//!
//! `filter_elements(list, 'predicate')` uses the same predicate rules, returning
//! only elements for which it is TRUE, in their original order. NULL lists stay
//! NULL; empty lists stay empty. List and LargeList preserve their item field;
//! FixedSizeList returns List. For example:
//!
//! ```sql
//! filter_elements(detections, 'label = ''car'' AND confidence > 0.9')
//! ```
//!
//! `transform_elements(list, 'expression')` derives a new value from each
//! non-NULL struct element. The immutable SQL expression determines the result
//! element type. Order, NULL lists, and NULL elements are preserved; hidden
//! backing values are excluded before evaluation. List and LargeList keep
//! their offset width, while FixedSizeList returns List. For example:
//!
//! ```sql
//! transform_elements(detections, 'upper(label)')
//! transform_elements(detections, 'confidence * 100')
//! ```

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use arrow::compute::{cast, filter, is_null, nullif, take};
use arrow_array::builder::{BooleanBuilder, Int64Builder, UInt64Builder};
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BooleanArray, GenericListArray, Int64Array, OffsetSizeTrait, RecordBatch,
    RecordBatchOptions, StructArray, make_array,
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion::physical_plan::PhysicalExpr;
use datafusion::prelude::Expr;
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue, exec_err, plan_err};
use lance_core::{Error, Result};
use lance_datafusion_exec::udf::element::{
    ANY_ELEMENT, AnyElementImpl, AnyElementUdf, predicate_str,
};

use crate::planner::Planner;

mod lambda;
mod projection;
mod transform;

pub use projection::read_columns_in_expr;

pub use lambda::{balance_filter_chains, rewrite_element_lambdas};
pub(super) use transform::transform_elements_udf;

const FILTER_ELEMENTS: &str = "filter_elements";

const ALL_ELEMENTS: &str = "all_elements";

const COUNT_ELEMENTS: &str = "count_elements";

const FIND_ELEMENT: &str = "find_element";

/// Compiled predicates kept per process; the cache is cleared when it is full.
const MAX_COMPILED: usize = 1024;

/// The fields of the struct elements of `list_type` (`List` or `LargeList` of
/// `Struct`), as the schema an `any_element` predicate is planned against.
///
/// Every field is nullable there, because a NULL element reads as NULL in each
/// of its fields.
fn element_schema(list_type: &DataType, function: &str) -> Result<SchemaRef> {
    let element = match list_type {
        DataType::List(field) | DataType::LargeList(field) => field.data_type(),
        other => {
            return Err(Error::invalid_input(format!(
                "{function} needs a list<struct> column, got {other}"
            )));
        }
    };
    let DataType::Struct(fields) = element else {
        return Err(Error::invalid_input(format!(
            "{function} needs a list<struct> column, got a list of {element}"
        )));
    };
    Ok(Arc::new(Schema::new(
        fields
            .iter()
            .map(|field| field.as_ref().clone().with_nullable(true))
            .collect::<Vec<Field>>(),
    )))
}

/// Parse and optimize an `any_element` predicate over the elements of
/// `list_type`, the way Lance plans a filter.
///
/// Compiled predicates are reused across queries, and optimizing folds a stable
/// function such as `now()` into a constant. So the predicate is checked for
/// functions that are not immutable before it is optimized.
fn parse_element_predicate(planner: &Planner, predicate: &str, function: &str) -> Result<Expr> {
    let cannot_plan = |err: Error| {
        Error::invalid_input(format!(
            "{function}: cannot plan the predicate '{predicate}' over the element fields: {err}"
        ))
    };
    let expr = planner.parse_filter(predicate).map_err(cannot_plan)?;
    if let Some(called_function) = first_non_immutable_function(&expr)? {
        return Err(Error::invalid_input(format!(
            "{function}: the predicate '{predicate}' calls {called_function}(), which is not \
             immutable; {function} predicates may only call immutable functions"
        )));
    }
    planner.optimize_expr(expr).map_err(cannot_plan)
}

/// The first function `expr` calls whose result can change between calls with
/// the same arguments, such as `now()` or `random()`.
fn first_non_immutable_function(expr: &Expr) -> Result<Option<String>> {
    let mut found = None;
    expr.apply(|node| {
        if let Expr::ScalarFunction(call) = node
            && call.func.signature().volatility != Volatility::Immutable
        {
            found = Some(call.func.name().to_string());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(found)
}

type Compiled = (SchemaRef, Arc<dyn PhysicalExpr>);
type PredicateKey = (String, DataType, &'static str);

static COMPILED: LazyLock<Mutex<HashMap<PredicateKey, Compiled>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn compile(predicate: &str, list_type: &DataType, function: &'static str) -> Result<Compiled> {
    // Function identity keeps their input contracts separate: filter_elements
    // accepts an untyped NULL predicate without changing any_element.
    let key = (predicate.to_string(), list_type.clone(), function);
    // The cache only holds finished entries, so a panic while it was locked
    // cannot leave it inconsistent.
    if let Some(compiled) = COMPILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
    {
        return Ok(compiled.clone());
    }
    let schema = element_schema(list_type, function)?;
    let planner = Planner::new(schema.clone());
    let expr = parse_element_predicate(&planner, predicate, function)?;
    let mut physical = planner.create_physical_expr(&expr)?;
    let data_type = physical.data_type(schema.as_ref())?;
    if function == FILTER_ELEMENTS && data_type == DataType::Null {
        physical =
            planner.create_physical_expr(&Expr::Literal(ScalarValue::Boolean(None), None))?;
    } else if data_type != DataType::Boolean {
        return Err(Error::invalid_input(format!(
            "{function}: the predicate '{predicate}' is {data_type}, not boolean"
        )));
    }
    let compiled = (schema, physical);
    let mut cache = COMPILED.lock().unwrap_or_else(PoisonError::into_inner);
    if cache.len() >= MAX_COMPILED {
        cache.clear();
    }
    cache.insert(key, compiled.clone());
    Ok(compiled)
}

/// `array` with `null_mask` (TRUE where NULL) applied, and every struct's nulls
/// pushed down into its children, so a field read below a NULL struct is NULL.
///
/// Arrow allows any values under a NULL slot, and DataFusion's `get_field`
/// returns a struct's child as stored, without the struct's own nulls.
/// Descend through collections too, because element access can expose their
/// struct values to a subsequent field access.
fn with_nulls_pushed_down(
    array: &ArrayRef,
    null_mask: Option<&BooleanArray>,
) -> DFResult<ArrayRef> {
    let array = match null_mask {
        Some(mask) => nullif(array, mask)?,
        None => array.clone(),
    };
    let DataType::Struct(fields) = array.data_type() else {
        let data = array.to_data();
        if data.child_data().is_empty() {
            return Ok(array);
        }
        let children = data
            .child_data()
            .iter()
            .map(|child| {
                with_nulls_pushed_down(&make_array(child.clone()), None)
                    .map(|child| child.to_data())
            })
            .collect::<DFResult<Vec<_>>>()?;
        return Ok(make_array(
            data.into_builder().child_data(children).build()?,
        ));
    };
    if fields.is_empty() {
        return Ok(array);
    }
    let parent = array.as_struct();
    let child_mask = parent
        .nulls()
        .filter(|nulls| nulls.null_count() > 0)
        .map(|nulls| BooleanArray::new(!nulls.inner(), None));
    let children = parent
        .columns()
        .iter()
        .map(|child| with_nulls_pushed_down(child, child_mask.as_ref()))
        .collect::<DFResult<Vec<ArrayRef>>>()?;
    Ok(Arc::new(StructArray::try_new(
        fields.clone(),
        children,
        parent.nulls().cloned(),
    )?))
}

fn evaluate_elements(
    elements: &StructArray,
    schema: &SchemaRef,
    predicate: &Arc<dyn PhysicalExpr>,
) -> DFResult<BooleanArray> {
    // A NULL element reads as NULL in every field, at every nesting level,
    // whatever its child slots hold.
    let element_is_null = (elements.null_count() > 0)
        .then(|| is_null(elements))
        .transpose()?;
    let columns = elements
        .columns()
        .iter()
        .map(|column| with_nulls_pushed_down(column, element_is_null.as_ref()))
        .collect::<DFResult<Vec<ArrayRef>>>()?;
    let batch = RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(elements.len())),
    )?;
    let matched = predicate.evaluate(&batch)?.into_array(batch.num_rows())?;
    Ok(matched.as_boolean().clone())
}

/// Exclude NULL lists' backing values before evaluating fallible expressions.
fn visible_list_values<O: OffsetSizeTrait>(list: &GenericListArray<O>) -> DFResult<ArrayRef> {
    let offsets = list.value_offsets();
    let start = offsets[0].as_usize();
    let end = offsets[list.len()].as_usize();
    let values = list.values().slice(start, end - start);
    if list.null_count() == 0
        || !(0..list.len()).any(|row| list.is_null(row) && offsets[row] != offsets[row + 1])
    {
        return Ok(values);
    }
    let mut visible = BooleanBuilder::with_capacity(end - start);
    for row in 0..list.len() {
        visible.append_n(
            offsets[row + 1].as_usize() - offsets[row].as_usize(),
            list.is_valid(row),
        );
    }
    Ok(filter(&values, &visible.finish())?)
}

/// Check whether a bit range contains any set bit (`ANY = true`) or is all set
/// bits (`ANY = false`).
#[inline]
fn fold_bits_in_range<const ANY: bool>(bits: &BooleanBuffer, offset: usize, len: usize) -> bool {
    if len == 0 {
        return !ANY;
    }
    let target = if ANY { 0u8 } else { u8::MAX };
    let target_word = if ANY { 0u64 } else { u64::MAX };
    let raw = bits.values();
    let start = bits.offset() + offset;
    let mut byte_idx = start >> 3;
    let bit_off = start & 7;
    let first_bits = 8 - bit_off;
    let check_bits = len.min(first_bits);
    let mask = ((1u16 << check_bits) - 1) as u8;
    if ((raw[byte_idx] >> bit_off) & mask) != (target & mask) {
        return ANY;
    }
    let mut remaining = len - check_bits;
    if remaining == 0 {
        return !ANY;
    }
    byte_idx += 1;
    while remaining >= 64 {
        let word = u64::from_le_bytes(raw[byte_idx..byte_idx + 8].try_into().unwrap());
        if word != target_word {
            return ANY;
        }
        byte_idx += 8;
        remaining -= 64;
    }
    while remaining >= 8 {
        if raw[byte_idx] != target {
            return ANY;
        }
        byte_idx += 1;
        remaining -= 8;
    }
    if remaining > 0 {
        let mask = (1u8 << remaining) - 1;
        if (raw[byte_idx] & mask) != (target & mask) {
            return ANY;
        }
    }
    !ANY
}

#[inline]
fn read_byte_shifted(raw: &[u8], bit_pos: usize, count: usize) -> u8 {
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let lo = raw[byte_idx] >> bit_off;
    let val = if bit_off + count > 8 {
        lo | (raw[byte_idx + 1] << (8 - bit_off))
    } else {
        lo
    };
    val & (((1u16 << count) - 1) as u8)
}

/// Fold a nullable boolean range in SQL three-valued logic (`ANY = true` for
/// `any_element`, `ANY = false` for `all_elements`).
#[inline]
fn fold_nullable_bits_in_range<const ANY: bool>(
    values: &BooleanBuffer,
    validity: &BooleanBuffer,
    offset: usize,
    len: usize,
) -> Option<bool> {
    if len == 0 {
        return Some(!ANY);
    }
    let v_raw = values.values();
    let m_raw = validity.values();
    let mut v_pos = values.offset() + offset;
    let mut m_pos = validity.offset() + offset;
    let mut rem = len;
    let mut has_null = false;
    while rem > 0 {
        let chunk = rem.min(8);
        let mask = ((1u16 << chunk) - 1) as u8;
        let v = read_byte_shifted(v_raw, v_pos, chunk);
        let m = read_byte_shifted(m_raw, m_pos, chunk);
        let hit = if ANY { v & m } else { !v & m };
        if hit != 0 {
            return Some(ANY);
        }
        if m != mask {
            has_null = true;
        }
        v_pos += chunk;
        m_pos += chunk;
        rem -= chunk;
    }
    if has_null { None } else { Some(!ANY) }
}

/// Fold element-level predicate matches into one boolean per list row using SQL
/// three-valued logic. `matched` holds only the visible (non-NULL list) elements
/// in row order, matching the output of [`visible_list_values`].
fn fold_element_matches<O: OffsetSizeTrait, const ANY: bool>(
    list: &GenericListArray<O>,
    matched: &BooleanArray,
) -> BooleanArray {
    let offsets = list.value_offsets();
    let list_nulls = list.nulls().filter(|nulls| nulls.null_count() > 0);
    let matched_values = matched.values();
    let matched_nulls = matched
        .nulls()
        .filter(|nulls| nulls.null_count() > 0)
        .map(NullBuffer::inner);
    let mut out = BooleanBuilder::with_capacity(list.len());
    let mut position = 0;

    match (list_nulls, matched_nulls) {
        (None, None) => {
            for window in offsets.windows(2) {
                let len = window[1].as_usize() - window[0].as_usize();
                out.append_value(fold_bits_in_range::<ANY>(matched_values, position, len));
                position += len;
            }
        }
        (Some(list_nulls), None) => {
            for row in 0..list.len() {
                if list_nulls.is_null(row) {
                    out.append_null();
                    continue;
                }
                let len = offsets[row + 1].as_usize() - offsets[row].as_usize();
                out.append_value(fold_bits_in_range::<ANY>(matched_values, position, len));
                position += len;
            }
        }
        (None, Some(matched_valid)) => {
            for window in offsets.windows(2) {
                let len = window[1].as_usize() - window[0].as_usize();
                out.append_option(fold_nullable_bits_in_range::<ANY>(
                    matched_values,
                    matched_valid,
                    position,
                    len,
                ));
                position += len;
            }
        }
        (Some(list_nulls), Some(matched_valid)) => {
            for row in 0..list.len() {
                if list_nulls.is_null(row) {
                    out.append_null();
                    continue;
                }
                let len = offsets[row + 1].as_usize() - offsets[row].as_usize();
                out.append_option(fold_nullable_bits_in_range::<ANY>(
                    matched_values,
                    matched_valid,
                    position,
                    len,
                ));
                position += len;
            }
        }
    }
    out.finish()
}

/// Evaluate `predicate` on every element of `list` and fold the element
/// results into one value per list, in SQL three-valued logic.
fn any_element<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    schema: &SchemaRef,
    predicate: &Arc<dyn PhysicalExpr>,
) -> DFResult<BooleanArray> {
    let elements = visible_list_values(list)?;
    let matched = evaluate_elements(elements.as_struct(), schema, predicate)?;
    Ok(fold_element_matches::<O, true>(list, &matched))
}

/// `any_element(list, predicate)`; see the [module documentation](self).
#[derive(Debug)]
struct AnyElement;

impl AnyElementImpl for AnyElement {
    fn plan_predicate(&self, list_type: &DataType, predicate: &str) -> Result<Expr> {
        parse_element_predicate(
            &Planner::new(element_schema(list_type, ANY_ELEMENT)?),
            predicate,
            ANY_ELEMENT,
        )
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        let [list, predicate] = arg_types else {
            return plan_err!("{ANY_ELEMENT} takes (list<struct>, predicate string)");
        };
        if let Err(err) = element_schema(list, ANY_ELEMENT) {
            return plan_err!("{err}");
        }
        if !matches!(
            predicate,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return plan_err!(
                "{ANY_ELEMENT}: the predicate must be a string literal, got {predicate}"
            );
        }
        Ok(DataType::Boolean)
    }

    // Planning passes the predicate literal here, so a bad predicate fails when
    // the query is planned, not in the middle of a scan. When the literal is
    // not available, `invoke_with_args` checks it instead.
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        let [list, predicate] = args.arg_fields else {
            return plan_err!("{ANY_ELEMENT} takes (list<struct>, predicate string)");
        };
        let return_type =
            self.return_type(&[list.data_type().clone(), predicate.data_type().clone()])?;
        if let Some(Some(literal)) = args.scalar_arguments.get(1) {
            let Some(predicate) = predicate_str(literal) else {
                return plan_err!("{ANY_ELEMENT}: the predicate must be a non-null string literal");
            };
            compile(predicate, list.data_type(), ANY_ELEMENT).map_err(DataFusionError::from)?;
        }
        Ok(Arc::new(Field::new(ANY_ELEMENT, return_type, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let [list, predicate] = args.args.as_slice() else {
            return exec_err!("{ANY_ELEMENT} takes (list<struct>, predicate string)");
        };
        let ColumnarValue::Scalar(predicate) = predicate else {
            return exec_err!("{ANY_ELEMENT}: the predicate must be a non-null string literal");
        };
        let Some(predicate) = predicate_str(predicate) else {
            return exec_err!("{ANY_ELEMENT}: the predicate must be a non-null string literal");
        };
        let list = list.to_array(args.number_rows)?;
        let (schema, physical) =
            compile(predicate, list.data_type(), ANY_ELEMENT).map_err(DataFusionError::from)?;
        let result = match list.data_type() {
            DataType::List(_) => any_element(list.as_list::<i32>(), &schema, &physical)?,
            DataType::LargeList(_) => any_element(list.as_list::<i64>(), &schema, &physical)?,
            other => return exec_err!("{ANY_ELEMENT} needs a list<struct> column, got {other}"),
        };
        Ok(ColumnarValue::Array(Arc::new(result)))
    }
}

/// The `any_element` function, registered by [`super::register_functions`].
pub fn any_element_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(AnyElementUdf::new(Arc::new(AnyElement)))
}

/// Evaluate `predicate` on every element of `list` and fold the element
/// results into one value per list, in SQL three-valued logic.
fn all_elements<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    schema: &SchemaRef,
    predicate: &Arc<dyn PhysicalExpr>,
) -> DFResult<BooleanArray> {
    let elements = visible_list_values(list)?;
    let matched = evaluate_elements(elements.as_struct(), schema, predicate)?;
    Ok(fold_element_matches::<O, false>(list, &matched))
}

/// `all_elements(list, predicate)`; the universal counterpart of
/// [`any_element`](AnyElement).
#[derive(Debug, PartialEq, Eq, Hash)]
struct AllElements {
    signature: Signature,
}

impl Default for AllElements {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for AllElements {
    fn name(&self) -> &str {
        ALL_ELEMENTS
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        let [list, predicate] = arg_types else {
            return plan_err!("{ALL_ELEMENTS} takes (list<struct>, predicate string)");
        };
        if let Err(err) = element_schema(list, ALL_ELEMENTS) {
            return plan_err!("{err}");
        }
        if !matches!(
            predicate,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return plan_err!(
                "{ALL_ELEMENTS}: the predicate must be a string literal, got {predicate}"
            );
        }
        Ok(DataType::Boolean)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        let [list, predicate] = args.arg_fields else {
            return plan_err!("{ALL_ELEMENTS} takes (list<struct>, predicate string)");
        };
        let return_type =
            self.return_type(&[list.data_type().clone(), predicate.data_type().clone()])?;
        if let Some(Some(literal)) = args.scalar_arguments.get(1) {
            let Some(predicate) = predicate_str(literal) else {
                return plan_err!(
                    "{ALL_ELEMENTS}: the predicate must be a non-null string literal"
                );
            };
            compile(predicate, list.data_type(), ALL_ELEMENTS).map_err(DataFusionError::from)?;
        }
        Ok(Arc::new(Field::new(ALL_ELEMENTS, return_type, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let [list, predicate] = args.args.as_slice() else {
            return exec_err!("{ALL_ELEMENTS} takes (list<struct>, predicate string)");
        };
        let ColumnarValue::Scalar(predicate) = predicate else {
            return exec_err!("{ALL_ELEMENTS}: the predicate must be a non-null string literal");
        };
        let Some(predicate) = predicate_str(predicate) else {
            return exec_err!("{ALL_ELEMENTS}: the predicate must be a non-null string literal");
        };
        let list = list.to_array(args.number_rows)?;
        let (schema, physical) =
            compile(predicate, list.data_type(), ALL_ELEMENTS).map_err(DataFusionError::from)?;
        let result = match list.data_type() {
            DataType::List(_) => all_elements(list.as_list::<i32>(), &schema, &physical)?,
            DataType::LargeList(_) => all_elements(list.as_list::<i64>(), &schema, &physical)?,
            other => return exec_err!("{ALL_ELEMENTS} needs a list<struct> column, got {other}"),
        };
        Ok(ColumnarValue::Array(Arc::new(result)))
    }
}

/// The `all_elements` function, registered by [`super::register_functions`].
pub(super) fn all_elements_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(AllElements::default())
}

/// Count the elements of `list` whose predicate is TRUE, per list.
fn count_elements<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    schema: &SchemaRef,
    predicate: &Arc<dyn PhysicalExpr>,
) -> DFResult<Int64Array> {
    let offsets = list.value_offsets();
    let start = offsets[0].as_usize();
    let end = offsets[list.len()].as_usize();
    let mut elements = list.values().slice(start, end - start);
    // Hidden values under NULL lists must not reach fallible predicates.
    let has_hidden_values = list.null_count() > 0
        && (0..list.len()).any(|row| list.is_null(row) && offsets[row] != offsets[row + 1]);
    if has_hidden_values {
        let mut visible = BooleanBuilder::with_capacity(end - start);
        for row in 0..list.len() {
            visible.append_n(
                offsets[row + 1].as_usize() - offsets[row].as_usize(),
                list.is_valid(row),
            );
        }
        elements = filter(&elements, &visible.finish())?;
    }
    let matched = evaluate_elements(elements.as_struct(), schema, predicate)?;
    let mut out = Int64Builder::with_capacity(list.len());
    let mut position = 0;
    for row in 0..list.len() {
        if list.is_null(row) {
            out.append_null();
            continue;
        }
        let length = offsets[row + 1].as_usize() - offsets[row].as_usize();
        out.append_value(matched.slice(position, length).true_count() as i64);
        position += length;
    }
    Ok(out.finish())
}

/// `count_elements(list, predicate)`; the number of elements whose predicate is
/// TRUE, or NULL when the list is NULL.
#[derive(Debug, PartialEq, Eq, Hash)]
struct CountElements {
    signature: Signature,
}

impl Default for CountElements {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for CountElements {
    fn name(&self) -> &str {
        COUNT_ELEMENTS
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        let [list, predicate] = arg_types else {
            return plan_err!("{COUNT_ELEMENTS} takes (list<struct>, predicate string)");
        };
        if let Err(err) = element_schema(list, COUNT_ELEMENTS) {
            return plan_err!("{err}");
        }
        if !matches!(
            predicate,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return plan_err!(
                "{COUNT_ELEMENTS}: the predicate must be a string literal, got {predicate}"
            );
        }
        Ok(DataType::Int64)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        let [list, predicate] = args.arg_fields else {
            return plan_err!("{COUNT_ELEMENTS} takes (list<struct>, predicate string)");
        };
        let return_type =
            self.return_type(&[list.data_type().clone(), predicate.data_type().clone()])?;
        if let Some(Some(literal)) = args.scalar_arguments.get(1) {
            let Some(predicate) = predicate_str(literal) else {
                return plan_err!(
                    "{COUNT_ELEMENTS}: the predicate must be a non-null string literal"
                );
            };
            compile(predicate, list.data_type(), COUNT_ELEMENTS).map_err(DataFusionError::from)?;
        }
        Ok(Arc::new(Field::new(COUNT_ELEMENTS, return_type, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let [list, predicate] = args.args.as_slice() else {
            return exec_err!("{COUNT_ELEMENTS} takes (list<struct>, predicate string)");
        };
        let ColumnarValue::Scalar(predicate) = predicate else {
            return exec_err!("{COUNT_ELEMENTS}: the predicate must be a non-null string literal");
        };
        let Some(predicate) = predicate_str(predicate) else {
            return exec_err!("{COUNT_ELEMENTS}: the predicate must be a non-null string literal");
        };
        let list = list.to_array(args.number_rows)?;
        let (schema, physical) =
            compile(predicate, list.data_type(), COUNT_ELEMENTS).map_err(DataFusionError::from)?;
        let result = match list.data_type() {
            DataType::List(_) => count_elements(list.as_list::<i32>(), &schema, &physical)?,
            DataType::LargeList(_) => count_elements(list.as_list::<i64>(), &schema, &physical)?,
            other => return exec_err!("{COUNT_ELEMENTS} needs a list<struct> column, got {other}"),
        };
        Ok(ColumnarValue::Array(Arc::new(result)))
    }
}

/// The `count_elements` function, registered by [`super::register_functions`].
pub(super) fn count_elements_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(CountElements::default())
}

/// Return the offset of the first set bit in `bits[offset..offset + len]`.
#[inline]
fn find_first_set_bit(bits: &BooleanBuffer, offset: usize, len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let raw = bits.values();
    let start = bits.offset() + offset;
    let mut byte_idx = start >> 3;
    let bit_off = start & 7;
    let mut remaining = len;
    let mut rel = 0;
    if bit_off != 0 {
        let first_bits = 8 - bit_off;
        let check_bits = remaining.min(first_bits);
        let mask = ((1u16 << check_bits) - 1) as u8;
        let first = (raw[byte_idx] >> bit_off) & mask;
        if first != 0 {
            return Some(offset + first.trailing_zeros() as usize);
        }
        remaining -= check_bits;
        rel += check_bits;
        byte_idx += 1;
    }
    while remaining >= 64 {
        let word = u64::from_le_bytes(raw[byte_idx..byte_idx + 8].try_into().unwrap());
        if word != 0 {
            return Some(offset + rel + word.trailing_zeros() as usize);
        }
        byte_idx += 8;
        rel += 64;
        remaining -= 64;
    }
    while remaining >= 8 {
        let byte = raw[byte_idx];
        if byte != 0 {
            return Some(offset + rel + byte.trailing_zeros() as usize);
        }
        byte_idx += 1;
        rel += 8;
        remaining -= 8;
    }
    if remaining > 0 {
        let mask = (1u8 << remaining) - 1;
        let byte = raw[byte_idx] & mask;
        if byte != 0 {
            return Some(offset + rel + byte.trailing_zeros() as usize);
        }
    }
    None
}

/// Return the offset of the first valid set bit in `[offset..offset + len]`.
#[inline]
fn find_first_valid_set_bit(
    values: &BooleanBuffer,
    validity: &BooleanBuffer,
    offset: usize,
    len: usize,
) -> Option<usize> {
    let v_raw = values.values();
    let m_raw = validity.values();
    let mut v_pos = values.offset() + offset;
    let mut m_pos = validity.offset() + offset;
    let mut rem = len;
    let mut rel = 0;
    while rem > 0 {
        let chunk = rem.min(8);
        let v = read_byte_shifted(v_raw, v_pos, chunk);
        let m = read_byte_shifted(m_raw, m_pos, chunk);
        let hit = v & m;
        if hit != 0 {
            return Some(offset + rel + hit.trailing_zeros() as usize);
        }
        v_pos += chunk;
        m_pos += chunk;
        rel += chunk;
        rem -= chunk;
    }
    None
}

/// Build the per-row first-match element index array for `find_element`.
/// `matched` holds only the visible (non-NULL list) elements in row order.
fn find_element_indices<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    matched: &BooleanArray,
) -> arrow_array::UInt64Array {
    let offsets = list.value_offsets();
    let list_nulls = list.nulls().filter(|nulls| nulls.null_count() > 0);
    let matched_values = matched.values();
    let matched_nulls = matched
        .nulls()
        .filter(|nulls| nulls.null_count() > 0)
        .map(NullBuffer::inner);
    let mut indices = UInt64Builder::with_capacity(list.len());
    let mut position = 0;

    match (list_nulls, matched_nulls) {
        (None, None) => {
            for window in offsets.windows(2) {
                let len = window[1].as_usize() - window[0].as_usize();
                match find_first_set_bit(matched_values, position, len) {
                    Some(index) => indices.append_value(index as u64),
                    None => indices.append_null(),
                }
                position += len;
            }
        }
        (Some(list_nulls), None) => {
            for row in 0..list.len() {
                if list_nulls.is_null(row) {
                    indices.append_null();
                    continue;
                }
                let len = offsets[row + 1].as_usize() - offsets[row].as_usize();
                match find_first_set_bit(matched_values, position, len) {
                    Some(index) => indices.append_value(index as u64),
                    None => indices.append_null(),
                }
                position += len;
            }
        }
        (None, Some(matched_valid)) => {
            for window in offsets.windows(2) {
                let len = window[1].as_usize() - window[0].as_usize();
                match find_first_valid_set_bit(matched_values, matched_valid, position, len) {
                    Some(index) => indices.append_value(index as u64),
                    None => indices.append_null(),
                }
                position += len;
            }
        }
        (Some(list_nulls), Some(matched_valid)) => {
            for row in 0..list.len() {
                if list_nulls.is_null(row) {
                    indices.append_null();
                    continue;
                }
                let len = offsets[row + 1].as_usize() - offsets[row].as_usize();
                match find_first_valid_set_bit(matched_values, matched_valid, position, len) {
                    Some(index) => indices.append_value(index as u64),
                    None => indices.append_null(),
                }
                position += len;
            }
        }
    }
    indices.finish()
}

/// Return the first element of `list` whose predicate is TRUE, per list.
fn find_element<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    schema: &SchemaRef,
    predicate: &Arc<dyn PhysicalExpr>,
) -> DFResult<ArrayRef> {
    let offsets = list.value_offsets();
    let start = offsets[0].as_usize();
    let end = offsets[list.len()].as_usize();
    let mut elements = list.values().slice(start, end - start);
    // NULL lists may retain values on which a fallible predicate would fail.
    let has_hidden_values = list.null_count() > 0
        && (0..list.len()).any(|row| list.is_null(row) && offsets[row] != offsets[row + 1]);
    if has_hidden_values {
        let mut visible = BooleanBuilder::with_capacity(end - start);
        for row in 0..list.len() {
            visible.append_n(
                offsets[row + 1].as_usize() - offsets[row].as_usize(),
                list.is_valid(row),
            );
        }
        elements = filter(&elements, &visible.finish())?;
    }
    let matched = evaluate_elements(elements.as_struct(), schema, predicate)?;
    // A NULL struct can match TRUE or IS NULL. Preserve first-match order,
    // but mask its children (including nested structs) before field access.
    with_nulls_pushed_down(
        &take(&elements, &find_element_indices(list, &matched), None)?,
        None,
    )
}

/// `find_element(list, predicate)`; the first element whose predicate is TRUE,
/// or NULL when the list is NULL or no element matches.
#[derive(Debug, PartialEq, Eq, Hash)]
struct FindElement {
    signature: Signature,
}

impl Default for FindElement {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for FindElement {
    fn name(&self) -> &str {
        FIND_ELEMENT
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        let [list, predicate] = arg_types else {
            return plan_err!("{FIND_ELEMENT} takes (list<struct>, predicate string)");
        };
        if let Err(err) = element_schema(list, FIND_ELEMENT) {
            return plan_err!("{err}");
        }
        if !matches!(
            predicate,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return plan_err!(
                "{FIND_ELEMENT}: the predicate must be a string literal, got {predicate}"
            );
        }
        match list {
            DataType::List(item) | DataType::LargeList(item) => Ok(item.data_type().clone()),
            other => plan_err!("{FIND_ELEMENT}: needs a list<struct> column, got {other}"),
        }
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        let [list, predicate] = args.arg_fields else {
            return plan_err!("{FIND_ELEMENT} takes (list<struct>, predicate string)");
        };
        let return_type =
            self.return_type(&[list.data_type().clone(), predicate.data_type().clone()])?;
        if let Some(Some(literal)) = args.scalar_arguments.get(1) {
            let Some(predicate) = predicate_str(literal) else {
                return plan_err!(
                    "{FIND_ELEMENT}: the predicate must be a non-null string literal"
                );
            };
            compile(predicate, list.data_type(), FIND_ELEMENT).map_err(DataFusionError::from)?;
        }
        Ok(Arc::new(Field::new(FIND_ELEMENT, return_type, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let [list, predicate] = args.args.as_slice() else {
            return exec_err!("{FIND_ELEMENT} takes (list<struct>, predicate string)");
        };
        let ColumnarValue::Scalar(predicate) = predicate else {
            return exec_err!("{FIND_ELEMENT}: the predicate must be a non-null string literal");
        };
        let Some(predicate) = predicate_str(predicate) else {
            return exec_err!("{FIND_ELEMENT}: the predicate must be a non-null string literal");
        };
        let list = list.to_array(args.number_rows)?;
        let (schema, physical) =
            compile(predicate, list.data_type(), FIND_ELEMENT).map_err(DataFusionError::from)?;
        let result = match list.data_type() {
            DataType::List(_) => find_element(list.as_list::<i32>(), &schema, &physical)?,
            DataType::LargeList(_) => find_element(list.as_list::<i64>(), &schema, &physical)?,
            other => return exec_err!("{FIND_ELEMENT} needs a list<struct> column, got {other}"),
        };
        Ok(ColumnarValue::Array(result))
    }
}

/// The `find_element` function, registered by [`super::register_functions`].
pub(super) fn find_element_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(FindElement::default())
}

/// Filtering changes the length of each row, so fixed-size lists return List.
fn filtered_list_type(list: &DataType) -> DataType {
    match list {
        DataType::FixedSizeList(item, _) => DataType::List(item.clone()),
        other => other.clone(),
    }
}

fn filter_elements<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    schema: &SchemaRef,
    predicate: &Arc<dyn PhysicalExpr>,
) -> DFResult<ArrayRef> {
    let offsets = list.value_offsets();
    let start = offsets[0].as_usize();
    let end = offsets[list.len()].as_usize();
    let mut elements = list.values().slice(start, end - start);
    // NULL lists can hide arbitrary values, including inputs on which the
    // predicate would fail. Exclude those values before evaluating it.
    let has_hidden_values =
        (0..list.len()).any(|row| list.is_null(row) && offsets[row] != offsets[row + 1]);
    if has_hidden_values {
        let mut visible = BooleanBuilder::with_capacity(end - start);
        for row in 0..list.len() {
            visible.append_n(
                offsets[row + 1].as_usize() - offsets[row].as_usize(),
                list.is_valid(row),
            );
        }
        elements = filter(&elements, &visible.finish())?;
    }
    let matched = evaluate_elements(elements.as_struct(), schema, predicate)?;
    let mut lengths = Vec::with_capacity(list.len());
    let mut position = 0;
    for row in 0..list.len() {
        let length = if list.is_null(row) {
            0
        } else {
            offsets[row + 1].as_usize() - offsets[row].as_usize()
        };
        lengths.push(matched.slice(position, length).true_count());
        position += length;
    }
    // Filter the original elements, not the temporary columns whose struct
    // nulls were pushed down for predicate evaluation.
    let values = filter(&elements, &matched)?;
    let item = match list.data_type() {
        DataType::List(item) | DataType::LargeList(item) => item.clone(),
        other => return exec_err!("{FILTER_ELEMENTS}: unexpected list type {other}"),
    };
    Ok(Arc::new(GenericListArray::<O>::try_new(
        item,
        OffsetBuffer::from_lengths(lengths),
        values,
        list.nulls().cloned(),
    )?))
}

/// Keep elements whose predicate is TRUE, preserving order and NULL lists.
#[derive(Debug, PartialEq, Eq, Hash)]
struct FilterElements {
    signature: Signature,
}

impl Default for FilterElements {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for FilterElements {
    fn name(&self) -> &str {
        FILTER_ELEMENTS
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        let [list, predicate] = arg_types else {
            return plan_err!("{FILTER_ELEMENTS} takes (list<struct>, predicate string)");
        };
        let output = filtered_list_type(list);
        element_schema(&output, FILTER_ELEMENTS).map_err(DataFusionError::from)?;
        if !matches!(
            predicate,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return plan_err!(
                "{FILTER_ELEMENTS}: the predicate must be a string literal, got {predicate}"
            );
        }
        Ok(output)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        let types = args
            .arg_fields
            .iter()
            .map(|f| f.data_type().clone())
            .collect::<Vec<_>>();
        let output = self.return_type(&types)?;
        if let Some(Some(literal)) = args.scalar_arguments.get(1) {
            let Some(predicate) = predicate_str(literal) else {
                return plan_err!(
                    "{FILTER_ELEMENTS}: the predicate must be a non-null string literal"
                );
            };
            compile(predicate, &output, FILTER_ELEMENTS).map_err(DataFusionError::from)?;
        }
        Ok(Arc::new(Field::new(FILTER_ELEMENTS, output, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        let [list, ColumnarValue::Scalar(literal)] = args.args.as_slice() else {
            return exec_err!(
                "{FILTER_ELEMENTS} takes (list<struct>, non-null predicate string literal)"
            );
        };
        let Some(predicate) = predicate_str(literal) else {
            return exec_err!("{FILTER_ELEMENTS}: the predicate must be a non-null string literal");
        };
        let list = list.to_array(args.number_rows)?;
        let output = filtered_list_type(list.data_type());
        let (schema, physical) =
            compile(predicate, &output, FILTER_ELEMENTS).map_err(DataFusionError::from)?;
        let list = if list.data_type() == &output {
            list
        } else {
            cast(&list, &output)?
        };
        let result = match list.data_type() {
            DataType::List(_) => filter_elements(list.as_list::<i32>(), &schema, &physical)?,
            DataType::LargeList(_) => filter_elements(list.as_list::<i64>(), &schema, &physical)?,
            other => {
                return exec_err!("{FILTER_ELEMENTS} needs a list<struct> column, got {other}");
            }
        };
        Ok(ColumnarValue::Array(result))
    }
}

/// The list-preserving predicate function registered alongside `any_element`.
pub(super) fn filter_elements_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(FilterElements::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::compute::cast;
    use arrow_array::{Float32Array, Int32Array, ListArray, StringArray};
    use arrow_buffer::{BooleanBufferBuilder, NullBuffer, OffsetBuffer};
    use arrow_schema::Fields;
    use datafusion::prelude::SessionContext;
    use rstest::rstest;

    use crate::exec::{LanceExecutionOptions, get_session_context};
    use crate::udf::{is_builtin_scalar_udf, register_functions};

    /// label, confidence, area
    type Det = (Option<&'static str>, Option<f32>, Option<f32>);

    fn fields() -> Fields {
        Fields::from(vec![
            Field::new("label", DataType::Utf8, true),
            Field::new("confidence", DataType::Float32, true),
            Field::new("area", DataType::Float32, true),
        ])
    }

    fn list_type(is_large: bool) -> DataType {
        let item = Arc::new(Field::new("item", DataType::Struct(fields()), true));
        if is_large {
            DataType::LargeList(item)
        } else {
            DataType::List(item)
        }
    }

    fn schema(is_large: bool) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("width", DataType::Int32, false),
            Field::new("detections", list_type(is_large), true),
        ]))
    }

    /// A `None` list is a null list. A `None` element is a null detection whose
    /// child slots hold a matching car, since Arrow allows any values under a
    /// null slot.
    fn batch(rows: &[(i32, Option<Vec<Option<Det>>>)], is_large: bool) -> RecordBatch {
        let (mut labels, mut confidences, mut areas) = (vec![], vec![], vec![]);
        let (mut valid, mut lengths, mut list_valid, mut widths) = (vec![], vec![], vec![], vec![]);
        for (width, dets) in rows {
            widths.push(*width);
            list_valid.push(dets.is_some());
            let dets = dets.clone().unwrap_or_default();
            lengths.push(dets.len());
            for det in dets {
                valid.push(det.is_some());
                let (l, c, a) = det.unwrap_or((Some("car"), Some(0.99), Some(99999.0)));
                labels.push(l);
                confidences.push(c);
                areas.push(a);
            }
        }
        let elements = StructArray::try_new(
            fields(),
            vec![
                Arc::new(StringArray::from(labels)) as ArrayRef,
                Arc::new(Float32Array::from(confidences)),
                Arc::new(Float32Array::from(areas)),
            ],
            Some(NullBuffer::from(valid)),
        )
        .unwrap();
        let list: ArrayRef = Arc::new(
            ListArray::try_new(
                Arc::new(Field::new("item", DataType::Struct(fields()), true)),
                OffsetBuffer::from_lengths(lengths),
                Arc::new(elements),
                Some(NullBuffer::from(list_valid)),
            )
            .unwrap(),
        );
        let list = cast(&list, &list_type(is_large)).unwrap();
        RecordBatch::try_new(
            schema(is_large),
            vec![Arc::new(Int32Array::from(widths)), list],
        )
        .unwrap()
    }

    fn car(c: f32, a: f32) -> Option<Det> {
        Some((Some("car"), Some(c), Some(a)))
    }

    fn person(c: f32, a: f32) -> Option<Det> {
        Some((Some("person"), Some(c), Some(a)))
    }

    fn rows() -> Vec<(i32, Option<Vec<Option<Det>>>)> {
        vec![
            // 0: the trap: a low-confidence car next to a high-confidence person.
            (1280, Some(vec![car(0.30, 20000.0), person(0.95, 5000.0)])),
            // 1: a matching car.
            (1280, Some(vec![car(0.95, 500.0)])),
            // 2: empty list.
            (3840, Some(vec![])),
            // 3: null list.
            (3840, None),
            // 4: a null detection next to a matching car.
            (3840, Some(vec![None, car(0.95, 20000.0)])),
            // 5: only a null detection (its hidden children would match).
            (1280, Some(vec![None])),
            // 6: a car with a null confidence.
            (1280, Some(vec![Some((Some("car"), None, Some(20000.0)))])),
            // 7: confidence exactly at the boundary.
            (3840, Some(vec![car(0.90, 20000.0)])),
            // 8: the area holds on another detection.
            (2560, Some(vec![car(0.95, 9999.0), person(0.10, 20000.0)])),
        ]
    }

    fn try_eval(filter: &str, is_large: bool) -> Result<BooleanArray> {
        let planner = Planner::new(schema(is_large));
        let expr = planner.optimize_expr(planner.parse_filter(filter)?)?;
        let physical = planner.create_physical_expr(&expr)?;
        let out = physical
            .evaluate(&batch(&rows(), is_large))?
            .into_array(rows().len())?;
        Ok(out.as_boolean().clone())
    }

    fn eval(filter: &str, is_large: bool) -> BooleanArray {
        try_eval(filter, is_large).unwrap()
    }

    fn evaluate_projection(batch: &RecordBatch, sql: &str) -> Result<ArrayRef> {
        let planner = Planner::new(batch.schema());
        let expr = planner.optimize_expr(planner.parse_expr(sql)?)?;
        Ok(planner
            .create_physical_expr(&expr)?
            .evaluate(batch)?
            .into_array(batch.num_rows())?)
    }

    #[rstest]
    fn test_transform_elements(#[values(false, true)] is_large: bool) {
        let batch = batch(&rows(), is_large);
        let output =
            evaluate_projection(&batch, "transform_elements(detections, 'upper(label)')").unwrap();
        let check = |list: &dyn Array, values: &ArrayRef, offsets: Vec<usize>| {
            assert_eq!(list.len(), rows().len());
            assert!(list.is_null(3));
            assert_eq!(offsets, vec![0, 2, 3, 3, 3, 5, 6, 7, 8, 10]);
            assert_eq!(
                values.as_string::<i32>(),
                &StringArray::from(vec![
                    Some("CAR"),
                    Some("PERSON"),
                    Some("CAR"),
                    None,
                    Some("CAR"),
                    None,
                    Some("CAR"),
                    Some("CAR"),
                    Some("CAR"),
                    Some("PERSON"),
                ])
            );
        };
        if is_large {
            let list = output.as_list::<i64>();
            check(
                list,
                list.values(),
                list.value_offsets().iter().map(|o| *o as usize).collect(),
            );
        } else {
            let list = output.as_list::<i32>();
            check(
                list,
                list.values(),
                list.value_offsets().iter().map(|o| *o as usize).collect(),
            );
        }
        let sliced = batch.slice(1, 5);
        let transformed =
            evaluate_projection(&sliced, "transform_elements(detections, 'upper(label)')").unwrap();
        assert_eq!(transformed.as_ref(), output.slice(1, 5).as_ref());
    }

    #[rstest]
    #[case::numeric("confidence * 2", DataType::Float32)]
    #[case::boolean("confidence > 0.9", DataType::Boolean)]
    #[case::constant("42", DataType::Int64)]
    #[case::null("NULL", DataType::Null)]
    fn test_transform_elements_result_types(#[case] expression: &str, #[case] expected: DataType) {
        let batch = batch(&rows(), false);
        let output = evaluate_projection(
            &batch,
            &format!("transform_elements(detections, '{expression}')"),
        )
        .unwrap();
        let list = output.as_list::<i32>();
        assert_eq!(list.values().data_type(), &expected);
        assert!(list.is_null(3));
        let nulls = list.values().logical_nulls().unwrap();
        assert!(nulls.is_null(3));
        assert!(nulls.is_null(5));
        if expected == DataType::Int64 {
            assert_eq!(
                list.value(0)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values(),
                &[42, 42]
            );
        }
        if expected == DataType::Float32 {
            assert_eq!(
                list.value(0)
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values(),
                &[0.6, 1.9]
            );
        }
    }

    #[rstest]
    #[case::outside_field("'width'", "width")]
    #[case::bad_expression("'label +'", "cannot plan")]
    #[case::volatile("'random()'", "non-immutable")]
    #[case::stable("'now()'", "non-immutable")]
    #[case::dynamic("CAST(width AS VARCHAR)", "string literal")]
    #[case::null("NULL", "string literal")]
    #[case::number("42", "string literal")]
    fn test_transform_elements_rejects_invalid(#[case] expression: &str, #[case] message: &str) {
        let batch = batch(&rows(), false);
        let err = evaluate_projection(
            &batch,
            &format!("transform_elements(detections, {expression})"),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains(message), "{err}");
    }

    #[test]
    fn test_transform_elements_composition() {
        let batch = batch(&rows(), false);
        let output = evaluate_projection(
            &batch,
            "transform_elements(filter_elements(detections, 'label = ''car'''), \
             'named_struct(''label'', upper(label), ''confidence'', confidence)')",
        )
        .unwrap();
        let list = output.as_list::<i32>();
        assert_eq!(list.value_length(0), 1);
        let first = list.value(0);
        let first = first.as_struct();
        assert_eq!(
            first
                .column_by_name("label")
                .unwrap()
                .as_string::<i32>()
                .value(0),
            "CAR"
        );
        assert_eq!(
            first
                .column_by_name("confidence")
                .unwrap()
                .as_primitive::<arrow_array::types::Float32Type>()
                .value(0),
            0.3
        );
        assert!(list.is_null(3));
    }

    #[rstest]
    fn test_transform_elements_hidden_values(
        #[values(false, true)] is_large: bool,
        #[values(false, true)] sliced: bool,
    ) {
        let values = StructArray::new(
            Fields::from(vec![Field::new("value", DataType::Utf8, false)]),
            vec![Arc::new(StringArray::from(vec![
                "1", "invalid", "invalid", "2",
            ]))],
            Some(NullBuffer::from(vec![true, true, false, true])),
        );
        let list = ListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 1, 2]),
            Arc::new(values),
            Some(NullBuffer::from(vec![true, false, true])),
        );
        let ty = if is_large {
            let DataType::List(item) = list.data_type() else {
                unreachable!()
            };
            DataType::LargeList(item.clone())
        } else {
            list.data_type().clone()
        };
        let list = cast(&list, &ty).unwrap();
        let batch = RecordBatch::try_from_iter(vec![("items", list)]).unwrap();
        let batch = if sliced { batch.slice(1, 2) } else { batch };
        let output =
            evaluate_projection(&batch, "transform_elements(items, 'CAST(value AS INT)')").unwrap();
        let check = |output: &dyn Array, last: ArrayRef| {
            assert!(output.is_null(if sliced { 0 } else { 1 }));
            assert_eq!(last.as_ref(), &Int32Array::from(vec![None, Some(2)]));
        };
        if is_large {
            let list = output.as_list::<i64>();
            check(list, list.value(list.len() - 1));
        } else {
            let list = output.as_list::<i32>();
            check(list, list.value(list.len() - 1));
        }
    }

    #[rstest]
    #[case::empty_batch(Vec::new())]
    #[case::empty_lists(vec![(1, Some(vec![]))])]
    #[case::null_lists(vec![(1, None)])]
    #[case::null_elements(vec![(1, Some(vec![None]))])]
    fn test_transform_elements_empty_inputs(#[case] input: Vec<(i32, Option<Vec<Option<Det>>>)>) {
        let batch = batch(&input, false);
        let output =
            evaluate_projection(&batch, "transform_elements(detections, 'upper(label)')").unwrap();
        assert_eq!(output.len(), input.len());
        if let Some((_, row)) = input.first() {
            let list = output.as_list::<i32>();
            assert_eq!(list.is_null(0), row.is_none());
            assert_eq!(
                list.value_length(0) as usize,
                row.as_ref().map_or(0, Vec::len)
            );
            assert_eq!(list.values().null_count(), row.as_ref().map_or(0, Vec::len));
        }
    }

    #[test]
    fn test_transform_elements_fixed_size() {
        let input = batch(
            &[
                (1, Some(vec![car(0.5, 1.0), None])),
                (2, Some(vec![person(0.2, 2.0), car(0.8, 3.0)])),
            ],
            false,
        );
        let list = input.column_by_name("detections").unwrap();
        let DataType::List(item) = list.data_type() else {
            unreachable!()
        };
        let fixed = cast(list, &DataType::FixedSizeList(item.clone(), 2)).unwrap();
        let fixed = RecordBatch::try_from_iter(vec![("detections", fixed)]).unwrap();
        let sql = "transform_elements(detections, 'upper(label)')";
        assert_eq!(
            evaluate_projection(&fixed, sql).unwrap().as_ref(),
            evaluate_projection(&input, sql).unwrap().as_ref()
        );
    }

    #[test]
    fn test_transform_elements_visible_invalid() {
        let input = batch(&[(1, Some(vec![car(0.5, 1.0)]))], false);
        let error = evaluate_projection(
            &input,
            "transform_elements(detections, 'CAST(label AS INT)')",
        )
        .unwrap_err();
        assert!(matches!(error, Error::Arrow { .. }), "{error:?}");
        assert!(
            error.to_string().contains("Cannot cast string 'car'"),
            "{error}"
        );
    }

    #[test]
    fn test_transform_elements_nested_nulls() {
        let nested = StructArray::new(
            Fields::from(vec![Field::new("value", DataType::Utf8, false)]),
            vec![Arc::new(StringArray::from(vec!["invalid", "7"]))],
            Some(NullBuffer::from(vec![false, true])),
        );
        let elements = StructArray::from(vec![(
            Arc::new(Field::new("nested", nested.data_type().clone(), true)),
            Arc::new(nested) as ArrayRef,
        )]);
        let list = ListArray::new(
            Arc::new(Field::new("item", elements.data_type().clone(), false)),
            OffsetBuffer::from_lengths([2]),
            Arc::new(elements),
            None,
        );
        let batch =
            RecordBatch::try_from_iter(vec![("items", Arc::new(list) as ArrayRef)]).unwrap();
        let output = evaluate_projection(
            &batch,
            "transform_elements(items, 'coalesce(CAST(nested.value AS INT), 0)')",
        )
        .unwrap();
        assert_eq!(
            output.as_list::<i32>().values().as_ref(),
            &Int64Array::from(vec![0, 7])
        );
    }

    #[rstest]
    #[case::list("list")]
    #[case::large_list("large_list")]
    #[case::fixed_size_list("fixed_size_list")]
    fn test_transform_elements_nested_collection_nulls(
        #[case] kind: &str,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_sliced: bool,
    ) {
        let nested = StructArray::new(
            Fields::from(vec![Field::new("value", DataType::Int32, true)]),
            vec![Arc::new(Int32Array::from(vec![13, 99, 7, 9]))],
            Some(NullBuffer::from(vec![true, false, true, true])),
        );
        let nested = ListArray::new(
            Arc::new(Field::new("item", nested.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 1, 1, 1]),
            Arc::new(nested),
            Some(NullBuffer::from(vec![true, true, true, false])),
        );
        let DataType::List(item) = nested.data_type() else {
            unreachable!()
        };
        let nested_type = match kind {
            "list" => nested.data_type().clone(),
            "large_list" => DataType::LargeList(item.clone()),
            "fixed_size_list" => DataType::FixedSizeList(item.clone(), 1),
            _ => unreachable!(),
        };
        let nested = cast(&nested, &nested_type).unwrap().slice(1, 3);
        let elements = StructArray::from(vec![(
            Arc::new(Field::new("nested", nested_type, true)),
            nested,
        )]);
        let list = ListArray::new(
            Arc::new(Field::new("item", elements.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 2]),
            Arc::new(elements),
            None,
        );
        let DataType::List(item) = list.data_type() else {
            unreachable!()
        };
        let list_type = if is_large {
            DataType::LargeList(item.clone())
        } else {
            list.data_type().clone()
        };
        let list = cast(&list, &list_type).unwrap();
        let input = RecordBatch::try_from_iter(vec![("items", list)]).unwrap();
        let input = if is_sliced { input.slice(0, 1) } else { input };
        let output =
            evaluate_projection(&input, "transform_elements(items, 'nested[1][''value'']')")
                .unwrap();
        let expected = if is_sliced {
            Int32Array::from(vec![None])
        } else {
            Int32Array::from(vec![None, Some(7), None])
        };
        let values = if is_large {
            output.as_list::<i64>().values()
        } else {
            output.as_list::<i32>().values()
        };
        assert_eq!(values.as_ref(), &expected);
    }

    #[rstest]
    #[case::matching("d.label = 'car' AND d.confidence > 0.9", 0)]
    #[case::null_elements("d.label IS NULL", 1)]
    #[case::all("TRUE", 2)]
    #[case::none("FALSE", 3)]
    #[case::unknown("NULL", 3)]
    fn test_filter_elements_values(
        #[case] predicate: &str,
        #[case] mode: usize,
        #[values(false, true)] is_large: bool,
    ) {
        let mut input = rows();
        input.push((
            1280,
            Some(vec![car(0.99, 1.0), person(0.99, 2.0), car(0.99, 1.0)]),
        ));
        let expected = input
            .iter()
            .map(|(width, list)| {
                let list = list.as_ref().map(|elements| {
                    elements
                        .iter()
                        .copied()
                        .filter(|element| match mode {
                            0 => element.is_some_and(|(label, confidence, _)| {
                                label == Some("car") && confidence.is_some_and(|c| c > 0.9)
                            }),
                            1 => element.is_none_or(|(label, _, _)| label.is_none()),
                            2 => true,
                            _ => false,
                        })
                        .collect()
                });
                (*width, list)
            })
            .collect::<Vec<_>>();
        let input = batch(&input, is_large);
        let expected = batch(&expected, is_large);
        let sql = format!(
            "filter_elements(detections, '{}')",
            predicate.replace("d.", "").replace('\'', "''")
        );
        assert_eq!(
            evaluate_projection(&input, &sql).unwrap().as_ref(),
            expected["detections"].as_ref(),
        );
        // Sliced input offsets need not start at zero; empty batches are valid.
        for (offset, length) in [(1, 6), (2, 0)] {
            assert_eq!(
                evaluate_projection(&input.slice(offset, length), &sql)
                    .unwrap()
                    .as_ref(),
                expected["detections"].slice(offset, length).as_ref(),
            );
        }
    }

    #[rstest]
    #[case::string("filter_elements(detections, 'label = ''car'' AND confidence > 0.9')")]
    #[case::chained(
        "filter_elements(filter_elements(detections, 'label = ''car'''), 'confidence > 0.9')"
    )]
    fn test_filter_elements_composition(#[case] sql: &str) {
        let input = batch(&rows(), false);
        let expected = evaluate_projection(
            &input,
            "filter_elements(detections, 'label = ''car'' AND confidence > 0.9')",
        )
        .unwrap();
        assert_eq!(
            evaluate_projection(&input, sql).unwrap().as_ref(),
            expected.as_ref()
        );
        assert_eq!(
            eval(
                &format!("array_any_match({sql}, x -> x.confidence > 0.9)"),
                false
            ),
            BooleanArray::from(vec![F, T, F, N, T, F, F, F, T]),
        );
    }

    #[rstest]
    #[case::single("array_filter(detections, d -> d.label = 'car' AND d.confidence > 0.9)")]
    #[case::chained(
        "array_filter(array_filter(detections, d -> d.label = 'car'), x -> x.confidence > 0.9)"
    )]
    fn test_filter_elements_lambda_in_filter(#[case] sql: &str) {
        assert_eq!(
            eval(&format!("array_length({sql}) > 0"), false),
            BooleanArray::from(vec![F, T, F, N, T, F, F, F, T]),
        );
    }

    #[test]
    fn test_filter_elements_null_predicate_cache_is_separate() {
        let input = batch(&rows(), false);
        evaluate_projection(&input, "filter_elements(detections, 'NULL')").unwrap();
        let err = try_eval("any_element(detections, 'NULL')", false).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("any_element"), "{err}");
        assert!(err.to_string().contains("not boolean"), "{err}");
    }

    #[rstest]
    fn test_filter_elements_scalar(
        #[values(false, true)] is_large: bool,
        #[values(0, 3)] row: usize,
    ) {
        let input = batch(&rows(), is_large);
        let list = ScalarValue::try_from_array(&input["detections"], row).unwrap();
        let output_type = input["detections"].data_type().clone();
        let result = filter_elements_udf()
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![
                    ColumnarValue::Scalar(list),
                    ColumnarValue::Scalar(ScalarValue::Utf8(Some("label = 'car'".into()))),
                ],
                arg_fields: vec![
                    input
                        .schema()
                        .field_with_name("detections")
                        .unwrap()
                        .clone()
                        .into(),
                    Arc::new(Field::new("predicate", DataType::Utf8, false)),
                ],
                number_rows: 3,
                return_field: Arc::new(Field::new(FILTER_ELEMENTS, output_type, true)),
                config_options: Arc::default(),
            })
            .unwrap()
            .into_array(3)
            .unwrap();
        let expected_rows = vec![
            if row == 3 {
                (3840, None)
            } else {
                (1280, Some(vec![car(0.30, 20000.0)]))
            };
            3
        ];
        assert_eq!(
            result.as_ref(),
            batch(&expected_rows, is_large)["detections"].as_ref()
        );
    }

    #[rstest]
    #[case::outside_column("filter_elements(detections, 'width > 1')", "width")]
    #[case::not_a_list("filter_elements(width, 'x > 1')", "list<struct>")]
    #[case::not_boolean("filter_elements(detections, 'area + 1')", "not boolean")]
    #[case::stable("filter_elements(detections, 'now() IS NOT NULL')", "calls now()")]
    #[case::volatile(
        "filter_elements(detections, 'confidence < random()')",
        "calls random()"
    )]
    #[case::null_predicate("filter_elements(detections, CAST(NULL AS STRING))", "non-null")]
    #[case::dynamic_predicate("filter_elements(detections, CAST(width AS STRING))", "literal")]
    fn test_filter_elements_errors(#[case] sql: &str, #[case] reason: &str) {
        let err = evaluate_projection(&batch(&rows(), false), sql).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. } | Error::Execution { .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains(reason), "{err}");
    }

    #[rstest]
    fn test_filter_elements_hidden_values_and_metadata(#[values(false, true)] fixed_size: bool) {
        let field = Arc::new(
            Field::new(
                "entry",
                DataType::Struct(Fields::from(vec![Field::new(
                    "value",
                    DataType::Utf8,
                    false,
                )])),
                false,
            )
            .with_metadata(HashMap::from([("source".into(), "test".into())])),
        );
        let elements = StructArray::from(vec![(
            Arc::new(Field::new("value", DataType::Utf8, false)),
            Arc::new(StringArray::from(vec![
                "1", "3", "invalid", "invalid", "2", "4",
            ])) as ArrayRef,
        )]);
        let list = ListArray::new(
            field.clone(),
            OffsetBuffer::from_lengths([2, 2, 2]),
            Arc::new(elements),
            Some(NullBuffer::from(vec![true, false, true])),
        );
        let input_type = if fixed_size {
            DataType::FixedSizeList(field.clone(), 2)
        } else {
            list.data_type().clone()
        };
        let array = cast(&list, &input_type).unwrap();
        let input = RecordBatch::try_from_iter(vec![("items", array)]).unwrap();
        let result =
            evaluate_projection(&input, "filter_elements(items, 'CAST(value AS INT) > 2')")
                .unwrap();
        assert_eq!(result.data_type(), &DataType::List(field));
        let result = result.as_list::<i32>();
        assert_eq!(result.value_offsets(), &[0, 1, 1, 2]);
        assert!(result.is_null(1));
        assert_eq!(
            result.values().as_struct().column(0).as_string::<i32>(),
            &StringArray::from(vec!["3", "4"]),
        );
        let sliced = evaluate_projection(
            &input.slice(1, 2),
            "filter_elements(items, 'CAST(value AS INT) > 2')",
        )
        .unwrap();
        assert_eq!(sliced.as_ref(), &result.slice(1, 2));
    }

    const T: Option<bool> = Some(true);
    const F: Option<bool> = Some(false);
    const N: Option<bool> = None;

    const Q1: &str = "any_element(detections, 'label = ''car'' AND confidence > 0.9')";

    #[rstest]
    #[case::list(false)]
    #[case::large_list(true)]
    fn test_same_element_semantics_and_nulls(#[case] is_large: bool) {
        assert_eq!(
            eval(Q1, is_large),
            BooleanArray::from(vec![F, T, F, N, T, N, N, F, T])
        );
        assert_eq!(
            eval(&format!("NOT {Q1}"), is_large),
            BooleanArray::from(vec![T, F, T, N, F, N, N, T, F])
        );
        // A third condition binds to the same element as the others.
        assert_eq!(
            eval(
                "any_element(detections, 'label = ''car'' AND confidence > 0.9 AND area > 10000')",
                is_large
            ),
            BooleanArray::from(vec![F, F, F, N, T, N, N, F, F])
        );
        // NULL AND FALSE is FALSE: rows 5 and 6 are narrow.
        assert_eq!(
            eval(&format!("{Q1} AND width > 1920"), is_large),
            BooleanArray::from(vec![F, F, F, N, T, F, F, F, T])
        );
    }

    const Q_ALL: &str = "all_elements(detections, 'label = ''car'' AND confidence > 0.9')";

    #[rstest]
    #[case::list(false)]
    #[case::large_list(true)]
    fn test_all_elements_semantics_and_nulls(#[case] is_large: bool) {
        // Empty lists are vacuously TRUE, a NULL element keeps the result
        // unknown when no element is FALSE, and a FALSE element decides FALSE.
        assert_eq!(
            eval(Q_ALL, is_large),
            BooleanArray::from(vec![F, T, T, N, N, N, N, F, F])
        );
        // NULL AND FALSE is FALSE: rows 5 and 6 are narrow.
        assert_eq!(
            eval(&format!("{Q_ALL} AND width > 1920"), is_large),
            BooleanArray::from(vec![F, F, T, N, N, F, F, F, F])
        );
    }

    /// The lambda form plans to the same `all_elements` call.
    #[rstest]
    fn test_all_elements_lambda_form() {
        let lambda = "array_all_match(detections, d -> d.label = 'car' AND d.confidence > 0.9)";
        assert_eq!(eval(lambda, false), eval(Q_ALL, false));
    }

    const Q_COUNT: &str = "count_elements(detections, 'label = ''car'' AND confidence > 0.9')";

    #[rstest]
    #[case::list(false)]
    #[case::large_list(true)]
    fn test_count_elements_semantics(#[case] is_large: bool) {
        let input = batch(&rows(), is_large);
        let expected: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(0),
            Some(1),
            Some(0),
            None,
            Some(1),
            Some(0),
            Some(0),
            Some(0),
            Some(1),
        ]));
        assert_eq!(
            evaluate_projection(&input, Q_COUNT).unwrap().as_ref(),
            expected.as_ref()
        );
        // Sliced input offsets need not start at zero.
        let expected: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(1),
            Some(0),
            None,
            Some(1),
            Some(0),
            Some(0),
        ]));
        assert_eq!(
            evaluate_projection(&input.slice(1, 6), Q_COUNT)
                .unwrap()
                .as_ref(),
            expected.as_ref()
        );
    }

    #[rstest]
    #[case::whole(0, 4, true)]
    #[case::sliced(1, 3, true)]
    #[case::all_null(1, 1, true)]
    #[case::empty_batch(2, 0, true)]
    #[case::visible_only(3, 1, true)]
    #[case::visible_invalid(1, 1, false)]
    fn test_count_and_find_elements_hidden_values(
        #[case] offset: usize,
        #[case] length: usize,
        #[case] is_hidden: bool,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] is_find: bool,
    ) {
        let elements = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("value", DataType::Utf8, false)),
            Arc::new(StringArray::from(vec![
                "1", "invalid", "invalid", "-1", "2", "3",
            ])) as ArrayRef,
        )]));
        let item = Arc::new(Field::new("item", elements.data_type().clone(), false));
        let nulls = Some(NullBuffer::from(vec![true, !is_hidden, true, true]));
        let list: ArrayRef = if is_large {
            Arc::new(GenericListArray::<i64>::new(
                item,
                OffsetBuffer::from_lengths([1, 2, 0, 3]),
                elements,
                nulls,
            ))
        } else {
            Arc::new(ListArray::new(
                item,
                OffsetBuffer::from_lengths([1, 2, 0, 3]),
                elements,
                nulls,
            ))
        };
        let input = RecordBatch::try_from_iter(vec![("items", list)])
            .unwrap()
            .slice(offset, length);
        let (sql, baseline, expected): (&str, &str, ArrayRef) = if is_find {
            (
                "get_field(find_element(items, 'CAST(value AS INT) > 0'), 'value')",
                "get_field(array_element(filter_elements(items, 'CAST(value AS INT) > 0'), 1), 'value')",
                Arc::new(StringArray::from(vec![Some("1"), None, None, Some("2")])),
            )
        } else {
            (
                "count_elements(items, 'CAST(value AS INT) > 0')",
                "CAST(array_length(filter_elements(items, 'CAST(value AS INT) > 0')) AS BIGINT)",
                Arc::new(Int64Array::from(vec![Some(1), None, Some(0), Some(2)])),
            )
        };
        let expected = expected.slice(offset, length);
        let result = evaluate_projection(&input, sql);
        if !is_hidden {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Arrow { .. }), "{error:?}");
            assert!(
                error.to_string().contains("Cannot cast string 'invalid'"),
                "{error}"
            );
            return;
        }
        let result = result.unwrap();
        assert_eq!(result.as_ref(), expected.as_ref());
        let filtered = evaluate_projection(&input, baseline).unwrap();
        assert_eq!(result.as_ref(), filtered.as_ref());
    }

    #[rstest]
    #[case::any("any_element", false)]
    #[case::all("all_elements", true)]
    fn test_quantifiers_ignore_hidden_list_values(
        #[case] function: &str,
        #[case] empty_result: bool,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] sliced: bool,
    ) {
        let values = StructArray::from(vec![(
            Arc::new(Field::new("value", DataType::Utf8, false)),
            Arc::new(StringArray::from(vec!["1", "invalid", "-1", "2"])) as ArrayRef,
        )]);
        let list = ListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), false)),
            OffsetBuffer::from_lengths([1, 1, 0, 2]),
            Arc::new(values),
            Some(NullBuffer::from(vec![true, false, true, true])),
        );
        let list: ArrayRef = Arc::new(list);
        let list = if is_large {
            let DataType::List(item) = list.data_type() else {
                unreachable!()
            };
            cast(&list, &DataType::LargeList(item.clone())).unwrap()
        } else {
            list
        };
        let input = RecordBatch::try_from_iter(vec![("items", list)]).unwrap();
        let expected = BooleanArray::from(vec![
            Some(true),
            None,
            Some(empty_result),
            Some(!empty_result),
        ]);
        let (input, expected) = if sliced {
            (input.slice(1, 3), expected.slice(1, 3))
        } else {
            (input, expected)
        };
        let result = evaluate_projection(
            &input,
            &format!("{function}(items, 'CAST(value AS INT) > 0')"),
        )
        .unwrap();
        assert_eq!(result.as_ref(), &expected);
    }

    const Q_FIND: &str = "find_element(detections, 'label = ''car'' AND confidence > 0.9')";

    #[rstest]
    #[case::constant("TRUE")]
    #[case::null_field("label IS NULL")]
    fn test_find_element_null_first_match(
        #[case] predicate: &str,
        #[values(false, true)] is_large: bool,
        #[values(false, true)] sliced: bool,
    ) {
        let input = batch(
            &[
                (1, Some(vec![person(0.9, 1.0)])),
                (1, Some(vec![None, car(0.9, 2.0)])),
                (1, Some(vec![None, Some((None, Some(0.9), Some(3.0)))])),
            ],
            is_large,
        );
        let input = if sliced { input.slice(1, 2) } else { input };
        let found =
            evaluate_projection(&input, &format!("find_element(detections, '{predicate}')"))
                .unwrap();
        // A matching NULL must stop the search, even if a later element matches.
        for row in input.num_rows() - 2..input.num_rows() {
            assert!(found.is_null(row));
        }
        let labels = evaluate_projection(
            &input,
            &format!("get_field(find_element(detections, '{predicate}'), 'label')"),
        )
        .unwrap();
        let expected = if sliced {
            vec![None, None]
        } else {
            vec![(predicate == "TRUE").then_some("person"), None, None]
        };
        assert_eq!(labels.as_ref(), &StringArray::from(expected));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn test_find_element_large_list_wide_indices() {
        let boundary = 1_usize << 32;
        // Packed booleans exercise a real position beyond u32 without wide values.
        let mut bits = BooleanBufferBuilder::new(boundary + 1);
        bits.append_n(boundary, false);
        bits.append(true);
        let values = StructArray::from(vec![(
            Arc::new(Field::new("flag", DataType::Boolean, false)),
            Arc::new(BooleanArray::new(bits.finish(), None)) as ArrayRef,
        )]);
        let item = Arc::new(Field::new("item", values.data_type().clone(), false));
        let list = GenericListArray::<i64>::new(
            item,
            OffsetBuffer::new(vec![0, boundary as i64, boundary as i64 + 1].into()),
            Arc::new(values),
            None,
        );
        let input =
            RecordBatch::try_from_iter(vec![("items", Arc::new(list) as ArrayRef)]).unwrap();
        let result =
            evaluate_projection(&input, "get_field(find_element(items, 'TRUE'), 'flag')").unwrap();
        assert_eq!(result.as_ref(), &BooleanArray::from(vec![false, true]));
    }

    #[rstest]
    #[case::list(false)]
    #[case::large_list(true)]
    fn test_find_element_semantics(#[case] is_large: bool) {
        let input = batch(&rows(), is_large);
        let expected: ArrayRef = Arc::new(
            StructArray::try_new(
                fields(),
                vec![
                    Arc::new(StringArray::from(vec![
                        None,
                        Some("car"),
                        None,
                        None,
                        Some("car"),
                        None,
                        None,
                        None,
                        Some("car"),
                    ])) as ArrayRef,
                    Arc::new(Float32Array::from(vec![
                        None,
                        Some(0.95),
                        None,
                        None,
                        Some(0.95),
                        None,
                        None,
                        None,
                        Some(0.95),
                    ])),
                    Arc::new(Float32Array::from(vec![
                        None,
                        Some(500.0),
                        None,
                        None,
                        Some(20000.0),
                        None,
                        None,
                        None,
                        Some(9999.0),
                    ])),
                ],
                Some(NullBuffer::from(vec![
                    false, true, false, false, true, false, false, false, true,
                ])),
            )
            .unwrap(),
        );
        assert_eq!(
            evaluate_projection(&input, Q_FIND).unwrap().as_ref(),
            expected.as_ref()
        );
        // Sliced input offsets need not start at zero.
        assert_eq!(
            evaluate_projection(&input.slice(1, 6), Q_FIND)
                .unwrap()
                .as_ref(),
            expected.slice(1, 6).as_ref()
        );
    }

    /// The lambda form plans to the same `any_element` call, so it gets the
    /// same answers, literal handling and Substrait encoding.
    #[rstest]
    #[case::same_element(
        "array_any_match(detections, d -> d.label = 'car' AND d.confidence > 0.9)",
        Q1
    )]
    #[case::inclusive_float_bound(
        "array_any_match(detections, d -> d.label = 'car' AND d.confidence >= 0.9)",
        "any_element(detections, 'label = ''car'' AND confidence >= 0.9')"
    )]
    #[case::alias_and_null_test(
        "any_match(detections, (x) -> x.confidence IS NULL)",
        "any_element(detections, 'confidence IS NULL')"
    )]
    #[case::negated_with_row_column(
        "NOT array_any_match(detections, d -> d['label'] IN ('person', 'truck')) AND width > 1920",
        "NOT any_element(detections, '`label` IN (''person'', ''truck'')') AND width > 1920"
    )]
    fn test_lambda_form_is_any_element(#[case] lambda: &str, #[case] call: &str) {
        let planner = Planner::new(schema(false));
        assert_eq!(
            planner.parse_filter(lambda).unwrap(),
            planner.parse_filter(call).unwrap()
        );
        assert_eq!(eval(lambda, false), eval(call, false));
    }

    #[rstest]
    #[case::comparison_chain(
        "array_any_match(detections, d -> (d.confidence > 0.5) >= (d.area > 1000) >= (d.label = 'car'))",
        "any_element(detections, '(confidence > 0.5) >= (area > 1000) >= (label = ''car'')')"
    )]
    #[case::longer_chain_under_not(
        "array_any_match(detections, d -> NOT ((d.confidence > 0.5) >= (d.area > 1000) >= (d.label = 'car') >= (d.area > 0)))",
        "any_element(detections, 'NOT ((confidence > 0.5) >= (area > 1000) >= (label = ''car'') >= (area > 0))')"
    )]
    fn test_lambda_boolean_comparison_grouping(#[case] lambda: &str, #[case] call: &str) {
        assert_eq!(eval(lambda, false), eval(call, false));
    }

    /// A deep chain below `NOT` is balanced before the recursive visitors
    /// reach it, and its lambda calls are still rewritten: if they were not,
    /// the filter could not be parsed.
    #[test]
    fn test_deep_filter_with_lambda_calls() {
        let lambda = "array_any_match(detections, d -> d.label = 'car' AND d.confidence > 0.9)";
        let chain = std::iter::repeat_n(lambda, 1000)
            .collect::<Vec<_>>()
            .join(" OR ");
        assert_eq!(
            eval(&format!("NOT ({chain})"), false),
            BooleanArray::from(vec![T, F, T, N, F, N, N, T, F])
        );
    }

    /// A deep predicate inside the lambda body is balanced before the body is
    /// cloned, checked and printed, all of which recurse over the AST.
    #[test]
    fn test_deep_lambda_body() {
        let predicate = std::iter::repeat_n("d.label = 'car'", 1000)
            .collect::<Vec<_>>()
            .join(" OR ");
        assert_eq!(
            eval(
                &format!("array_any_match(detections, d -> {predicate})"),
                false
            ),
            BooleanArray::from(vec![T, T, F, N, T, N, T, T, T])
        );
    }

    #[test]
    fn test_predicate_forms() {
        // >=, IN, BETWEEN, IS NULL and OR inside the element predicate.
        let cases = [
            (
                "any_element(detections, 'label = ''car'' AND confidence >= 0.9')",
                vec![F, T, F, N, T, N, N, T, T],
            ),
            (
                "any_element(detections, 'label IN (''person'', ''truck'') AND confidence > 0.9')",
                vec![T, F, F, N, N, N, F, F, F],
            ),
            (
                "any_element(detections, 'confidence BETWEEN 0.25 AND 0.35')",
                vec![T, F, F, N, N, N, N, F, F],
            ),
            (
                "any_element(detections, 'confidence IS NULL')",
                vec![F, F, F, N, T, T, T, F, F],
            ),
            (
                "any_element(detections, 'label = ''person'' OR area < 1000')",
                vec![T, T, F, N, N, N, F, F, T],
            ),
        ];
        for (filter, want) in cases {
            assert_eq!(eval(filter, false), BooleanArray::from(want), "{filter}");
        }
    }

    /// A field read below a NULL struct is NULL, whether the NULL is the
    /// element itself or a struct field of the element.
    #[test]
    fn test_nested_fields_below_a_null_struct_are_null() {
        let label = Field::new("label", DataType::Utf8, true);
        let element_fields = Fields::from(vec![Field::new(
            "details",
            DataType::Struct(Fields::from(vec![label.clone()])),
            true,
        )]);
        // Every hidden label is 'car': under a NULL element (row 0) and under a
        // NULL `details` (row 1). Rows 2 and 3 hold a car and a truck.
        let details = StructArray::try_new(
            Fields::from(vec![label]),
            vec![Arc::new(StringArray::from(vec!["car", "car", "car", "truck"])) as ArrayRef],
            Some(NullBuffer::from(vec![true, false, true, true])),
        )
        .unwrap();
        let elements = StructArray::try_new(
            element_fields.clone(),
            vec![Arc::new(details) as ArrayRef],
            Some(NullBuffer::from(vec![false, true, true, true])),
        )
        .unwrap();
        let item = Arc::new(Field::new("item", DataType::Struct(element_fields), true));
        let list = ListArray::try_new(
            item.clone(),
            OffsetBuffer::from_lengths([1, 1, 1, 1]),
            Arc::new(elements),
            None,
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "detections",
            DataType::List(item),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)]).unwrap();
        let planner = Planner::new(schema);
        let eval = |filter: &str| {
            let expr = planner
                .optimize_expr(planner.parse_filter(filter).unwrap())
                .unwrap();
            let physical = planner.create_physical_expr(&expr).unwrap();
            physical
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap()
                .as_boolean()
                .clone()
        };
        assert_eq!(
            eval("any_element(detections, 'details.label = ''car''')"),
            BooleanArray::from(vec![N, N, T, F])
        );
        assert_eq!(
            eval("any_element(detections, 'details.label IS NULL')"),
            BooleanArray::from(vec![T, T, F, F])
        );
        assert_eq!(
            eval("array_any_match(detections, d -> d.details.label = 'car')"),
            BooleanArray::from(vec![N, N, T, F])
        );
        let found_labels = evaluate_projection(
            &batch,
            "get_field(get_field(find_element(detections, 'TRUE'), 'details'), 'label')",
        )
        .unwrap();
        assert_eq!(
            found_labels.as_ref(),
            &StringArray::from(vec![None, None, Some("car"), Some("truck")])
        );
        let filtered = evaluate_projection(
            &batch,
            "filter_elements(detections, 'details.label IS NULL')",
        )
        .unwrap();
        let filtered = filtered.as_list::<i32>();
        assert_eq!(filtered.value_offsets(), &[0, 1, 2, 2, 2]);
        // Preserve the actual elements, including hidden child payloads.
        assert_eq!(
            filtered.values().as_ref(),
            batch["detections"]
                .as_list::<i32>()
                .values()
                .slice(0, 2)
                .as_ref()
        );
    }

    fn registered_any_element(session: &SessionContext) -> ScalarUDF {
        session.state().scalar_functions()[ANY_ELEMENT]
            .as_ref()
            .clone()
    }

    fn user_session() -> SessionContext {
        let session = SessionContext::new();
        register_functions(&session);
        session
    }

    fn planned_any_element() -> ScalarUDF {
        let planner = Planner::new(schema(false));
        let expr = planner
            .parse_filter("any_element(detections, 'label = ''car''')")
            .and_then(|expr| planner.optimize_expr(expr))
            .unwrap();
        let Expr::ScalarFunction(call) = expr else {
            panic!("planned as {expr}");
        };
        call.func.as_ref().clone()
    }

    /// An index recognizes `any_element` by its type. If a session registered
    /// anything else, such as an aliased copy, queries would silently scan.
    #[rstest]
    #[case::cached_session(registered_any_element(&get_session_context(
        &LanceExecutionOptions::default(),
    )))]
    #[case::user_session(registered_any_element(&user_session()))]
    #[case::planned_filter(planned_any_element())]
    fn test_index_can_plan_any_element_predicates(#[case] func: ScalarUDF) {
        let any_element = func
            .inner()
            .downcast_ref::<AnyElementUdf>()
            .expect("any_element should be an AnyElementUdf");
        let predicate = "label = 'car' AND confidence > 0.9";
        let planned = any_element
            .plan_predicate(&list_type(false), predicate)
            .unwrap();
        let elements = Planner::new(element_schema(&list_type(false), ANY_ELEMENT).unwrap());
        let evaluated = elements
            .optimize_expr(elements.parse_filter(predicate).unwrap())
            .unwrap();
        assert_eq!(planned, evaluated);
        // Sessions hold separate instances, which must compare equal.
        assert!(is_builtin_scalar_udf(&func));
    }

    #[test]
    fn test_bad_predicate_fails_at_planning() {
        let planner = Planner::new(schema(false));
        let planned = planner
            .parse_filter("any_element(detections, 'width > 1')")
            .and_then(|expr| planner.optimize_expr(expr))
            .and_then(|expr| planner.create_physical_expr(&expr));
        let err = planned.expect_err("planning should reject the predicate");
        assert!(err.to_string().contains("width"), "{err}");
    }

    #[rstest]
    #[case::outside_column("any_element(detections, 'width > 1')", "width")]
    #[case::not_a_list("any_element(width, 'x > 1')", "list<struct>")]
    #[case::not_boolean("any_element(detections, 'area + 1')", "not boolean")]
    #[case::stable_function("any_element(detections, 'now() IS NOT NULL')", "calls now()")]
    #[case::volatile_function("any_element(detections, 'confidence < random()')", "calls random()")]
    fn test_predicate_errors_are_clear(#[case] filter: &str, #[case] message: &str) {
        let err = try_eval(filter, false).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains(ANY_ELEMENT) && text.contains(message),
            "{filter}: {text}"
        );
    }

    fn fold_oracle<O: OffsetSizeTrait, const ANY: bool>(
        list: &GenericListArray<O>,
        matched: &BooleanArray,
    ) -> BooleanArray {
        let offsets = list.value_offsets();
        let mut out = BooleanBuilder::with_capacity(list.len());
        let mut position = 0;
        for row in 0..list.len() {
            if list.is_null(row) {
                out.append_null();
                continue;
            }
            let first = position;
            position += offsets[row + 1].as_usize() - offsets[row].as_usize();
            let last = position;
            let mut is_unknown = false;
            let mut decided = false;
            for element in first..last {
                if matched.is_null(element) {
                    is_unknown = true;
                } else if matched.value(element) == ANY {
                    decided = true;
                    break;
                }
            }
            out.append_option(if decided {
                Some(ANY)
            } else if is_unknown {
                None
            } else {
                Some(!ANY)
            });
        }
        out.finish()
    }

    fn make_test_list<O: OffsetSizeTrait>(
        lengths: &[Option<usize>],
    ) -> (GenericListArray<O>, usize) {
        let mut offsets = Vec::with_capacity(lengths.len() + 1);
        let mut valid = Vec::with_capacity(lengths.len());
        offsets.push(O::from_usize(0).unwrap());
        let mut total = 0usize;
        for len in lengths {
            match len {
                Some(n) => {
                    valid.push(true);
                    total += *n;
                    offsets.push(O::from_usize(total).unwrap());
                }
                None => {
                    valid.push(false);
                    offsets.push(O::from_usize(total).unwrap());
                }
            }
        }
        let values: ArrayRef = Arc::new(Int64Array::from(vec![0i64; total]));
        let field = Arc::new(Field::new("item", DataType::Int64, true));
        let nulls = NullBuffer::from(valid);
        let list = GenericListArray::<O>::new(
            field,
            OffsetBuffer::new(offsets.into()),
            values,
            Some(nulls),
        );
        (list, total)
    }

    fn assert_fold_matches_oracle<O: OffsetSizeTrait>(
        list: &GenericListArray<O>,
        matched: &BooleanArray,
        label: &str,
    ) {
        assert_eq!(
            fold_element_matches::<O, true>(list, matched),
            fold_oracle::<O, true>(list, matched),
            "any_element mismatch: {label}"
        );
        assert_eq!(
            fold_element_matches::<O, false>(list, matched),
            fold_oracle::<O, false>(list, matched),
            "all_elements mismatch: {label}"
        );
    }

    #[test]
    fn test_fold_three_valued_logic_matrix() {
        // Empty, single-element, and pair combinations across all 3-valued states.
        let rows: Vec<Option<Vec<Option<bool>>>> = vec![
            None,
            Some(vec![]),
            Some(vec![Some(true)]),
            Some(vec![Some(false)]),
            Some(vec![None]),
            Some(vec![Some(true), None]),
            Some(vec![Some(false), None]),
            Some(vec![None, None]),
            Some(vec![Some(true), Some(true)]),
            Some(vec![Some(false), Some(false)]),
            Some(vec![Some(false), Some(true)]),
            Some(vec![Some(true), Some(false)]),
        ];
        let lengths: Vec<Option<usize>> = rows.iter().map(|r| r.as_ref().map(Vec::len)).collect();
        let flat: Vec<Option<bool>> = rows
            .iter()
            .filter_map(Option::as_ref)
            .flatten()
            .copied()
            .collect();
        let matched = BooleanArray::from(flat);

        let (list32, _) = make_test_list::<i32>(&lengths);
        assert_fold_matches_oracle(&list32, &matched, "3vl_i32");
        assert_eq!(
            fold_element_matches::<i32, true>(&list32, &matched),
            BooleanArray::from(vec![N, F, T, F, N, T, N, N, T, F, T, T])
        );
        assert_eq!(
            fold_element_matches::<i32, false>(&list32, &matched),
            BooleanArray::from(vec![N, T, T, F, N, N, F, N, T, F, F, F])
        );

        let (list64, _) = make_test_list::<i64>(&lengths);
        assert_fold_matches_oracle(&list64, &matched, "3vl_i64");
    }

    #[test]
    fn test_fold_word_boundaries_and_null_densities() {
        // Ranges designed to span 8-bit byte and 64-bit word boundaries:
        // 0..0, 0..1, 1..62, 62..68, 68..132, 132..133, 133..263
        let lengths = vec![
            Some(0),
            Some(1),
            Some(61),
            Some(6),
            Some(64),
            Some(1),
            Some(130),
            None,
            Some(7),
            Some(65),
        ];
        let (list32, total) = make_test_list::<i32>(&lengths);
        let (list64, _) = make_test_list::<i64>(&lengths);

        // 0% nulls: all false, all true, alternating, single bit at boundary edges.
        let patterns: Vec<(&str, BooleanArray)> = vec![
            ("all_false_0null", BooleanArray::from(vec![false; total])),
            ("all_true_0null", BooleanArray::from(vec![true; total])),
            (
                "boundary_bits_0null",
                BooleanArray::from(
                    (0..total)
                        .map(|i| matches!(i, 0 | 61 | 62 | 67 | 68 | 131 | 262))
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "inverted_boundary_bits_0null",
                BooleanArray::from(
                    (0..total)
                        .map(|i| !matches!(i, 0 | 61 | 62 | 67 | 68 | 131 | 262))
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "5pct_nulls",
                BooleanArray::from(
                    (0..total)
                        .map(|i| if i % 20 == 7 { None } else { Some(i % 13 == 0) })
                        .collect::<Vec<_>>(),
                ),
            ),
            ("all_nulls", BooleanArray::from(vec![None; total])),
        ];

        for (label, matched) in &patterns {
            assert_fold_matches_oracle(&list32, matched, label);
            assert_fold_matches_oracle(&list64, matched, label);
        }

        // 100% null lists with 0 visible elements.
        let (all_null_list, _) = make_test_list::<i32>(&[None, None, None]);
        let empty_matched = BooleanArray::from(Vec::<bool>::new());
        assert_fold_matches_oracle(&all_null_list, &empty_matched, "all_null_lists");
    }

    #[test]
    fn test_fold_sliced_lists_and_mismatched_matched_offsets() {
        // Build a list where the middle slice has 0 nulls but retains an all-true validity bitmap.
        let lengths = vec![None, Some(3), Some(6), Some(64), Some(5), None];
        let (full_list32, _) = make_test_list::<i32>(&lengths);
        let sliced32 = full_list32.slice(1, 4);
        assert_eq!(sliced32.null_count(), 0);
        assert!(sliced32.nulls().is_some());

        let (full_list64, _) = make_test_list::<i64>(&lengths);
        let sliced64 = full_list64.slice(1, 4);
        assert_eq!(sliced64.null_count(), 0);
        assert!(sliced64.nulls().is_some());

        let visible_len = 3 + 6 + 64 + 5;
        // Slice matched values from offset 5 and nulls from offset 11 so their
        // underlying BooleanBuffers have different bit offsets.
        let values_padded = BooleanBuffer::from(
            (0..visible_len + 16)
                .map(|i| i % 9 == 0)
                .collect::<Vec<_>>(),
        )
        .slice(5, visible_len);
        let validity_padded = BooleanBuffer::from(
            (0..visible_len + 20)
                .map(|i| i % 11 != 0)
                .collect::<Vec<_>>(),
        )
        .slice(11, visible_len);
        let mismatched_matched = BooleanArray::new(
            values_padded.clone(),
            Some(NullBuffer::new(validity_padded)),
        );

        assert_fold_matches_oracle(
            &sliced32,
            &mismatched_matched,
            "sliced_i32_mismatched_offsets",
        );
        assert_fold_matches_oracle(
            &sliced64,
            &mismatched_matched,
            "sliced_i64_mismatched_offsets",
        );

        // Also test sliced matched with an all-true validity bitmap (null_count == 0).
        let all_true_validity = BooleanBuffer::new_set(visible_len + 10).slice(7, visible_len);
        let matched_all_valid =
            BooleanArray::new(values_padded, Some(NullBuffer::new(all_true_validity)));
        assert_eq!(matched_all_valid.null_count(), 0);
        assert!(matched_all_valid.nulls().is_some());
        assert_fold_matches_oracle(&sliced32, &matched_all_valid, "sliced_i32_all_valid_bitmap");
        assert_fold_matches_oracle(&sliced64, &matched_all_valid, "sliced_i64_all_valid_bitmap");
    }

    fn oracle_find_element_indices<O: OffsetSizeTrait>(
        list: &GenericListArray<O>,
        matched: &BooleanArray,
    ) -> arrow_array::UInt64Array {
        let offsets = list.value_offsets();
        let mut indices = UInt64Builder::with_capacity(list.len());
        let mut position = 0;
        for row in 0..list.len() {
            if list.is_null(row) {
                indices.append_null();
                continue;
            }
            let length = offsets[row + 1].as_usize() - offsets[row].as_usize();
            let last = position + length;
            let mut found = None;
            for element in position..last {
                if matched.is_valid(element) && matched.value(element) {
                    found = Some(element as u64);
                    break;
                }
            }
            match found {
                Some(index) => indices.append_value(index),
                None => indices.append_null(),
            }
            position = last;
        }
        indices.finish()
    }

    fn assert_find_indices_match_oracle<O: OffsetSizeTrait>(
        list: &GenericListArray<O>,
        matched: &BooleanArray,
        label: &str,
    ) {
        let expected = oracle_find_element_indices(list, matched);
        let actual = find_element_indices(list, matched);
        assert_eq!(actual, expected, "find_element_indices mismatch on {label}");
    }

    #[test]
    fn test_find_element_indices_matches_oracle_across_patterns_and_offsets() {
        let lengths = vec![
            Some(0),
            None,
            Some(1),
            Some(2),
            Some(7),
            Some(8),
            Some(9),
            Some(63),
            Some(64),
            Some(65),
            Some(130),
            None,
            Some(0),
            Some(17),
        ];
        let (list32, visible_len) = make_test_list::<i32>(&lengths);
        let (list64, _) = make_test_list::<i64>(&lengths);
        let (no_null_list32, no_null_len) =
            make_test_list::<i32>(&[Some(0), Some(1), Some(7), Some(64), Some(65), Some(130)]);
        let (no_null_list64, _) =
            make_test_list::<i64>(&[Some(0), Some(1), Some(7), Some(64), Some(65), Some(130)]);

        // Test unaligned bit offsets including 1, 7, 13, 63, 65.
        for bit_offset in [0usize, 1, 7, 13, 63, 65] {
            for (len, l32, l64, tag) in [
                (visible_len, &list32, &list64, "with_list_nulls"),
                (
                    no_null_len,
                    &no_null_list32,
                    &no_null_list64,
                    "no_list_nulls",
                ),
            ] {
                let total = len + bit_offset + 16;
                // All false, all true, sparse late-match, early-match, cross-word.
                for (name, pred) in [
                    ("all_false", (0..total).map(|_| false).collect::<Vec<_>>()),
                    ("all_true", (0..total).map(|_| true).collect::<Vec<_>>()),
                    (
                        "sparse_late",
                        (0..total).map(|i| i % 67 == 62).collect::<Vec<_>>(),
                    ),
                    (
                        "early_match",
                        (0..total).map(|i| i % 11 == 2).collect::<Vec<_>>(),
                    ),
                    (
                        "word_boundary",
                        (0..total)
                            .map(|i| i % 64 == 63 || i % 64 == 0)
                            .collect::<Vec<_>>(),
                    ),
                ] {
                    let values = BooleanBuffer::from(pred).slice(bit_offset, len);
                    let label = format!("{tag}_{name}_off{bit_offset}");

                    // 0% matched nulls
                    let non_null = BooleanArray::new(values.clone(), None);
                    assert_find_indices_match_oracle(l32, &non_null, &format!("{label}_i32_nn"));
                    assert_find_indices_match_oracle(l64, &non_null, &format!("{label}_i64_nn"));

                    // ~5% matched nulls with shifted validity offset
                    let validity = BooleanBuffer::from(
                        (0..len + bit_offset + 23)
                            .map(|i| i % 20 != 0)
                            .collect::<Vec<_>>(),
                    )
                    .slice(bit_offset + 3, len);
                    let nullable =
                        BooleanArray::new(values.clone(), Some(NullBuffer::new(validity)));
                    assert_find_indices_match_oracle(l32, &nullable, &format!("{label}_i32_null5"));
                    assert_find_indices_match_oracle(l64, &nullable, &format!("{label}_i64_null5"));

                    // All-null matched
                    let all_null = BooleanArray::new(values, Some(NullBuffer::new_null(len)));
                    assert_find_indices_match_oracle(
                        l32,
                        &all_null,
                        &format!("{label}_i32_allnull"),
                    );
                    assert_find_indices_match_oracle(
                        l64,
                        &all_null,
                        &format!("{label}_i64_allnull"),
                    );
                }
            }
        }
    }

    #[test]
    fn test_find_element_indices_all_null_and_sliced_lists() {
        // All-null list with zero visible elements.
        let (all_null32, vis) = make_test_list::<i32>(&[None, None, None]);
        let (all_null64, _) = make_test_list::<i64>(&[None, None, None]);
        assert_eq!(vis, 0);
        let empty = BooleanArray::new(BooleanBuffer::new_unset(0), None);
        assert_find_indices_match_oracle(&all_null32, &empty, "all_null_i32");
        assert_find_indices_match_oracle(&all_null64, &empty, "all_null_i64");

        // Sliced list with all-valid bitmap (null_count == 0) and non-zero offset.
        let lengths = vec![None, Some(3), Some(64), Some(5), None];
        let (full32, _) = make_test_list::<i32>(&lengths);
        let (full64, _) = make_test_list::<i64>(&lengths);
        let sliced32 = full32.slice(1, 3);
        let sliced64 = full64.slice(1, 3);
        assert_eq!(sliced32.null_count(), 0);
        assert!(sliced32.nulls().is_some());
        let vis_len = 3 + 64 + 5;
        let values =
            BooleanBuffer::from((0..vis_len + 17).map(|i| i % 13 == 12).collect::<Vec<_>>())
                .slice(7, vis_len);
        let validity = BooleanBuffer::new_set(vis_len + 19).slice(13, vis_len);
        let matched = BooleanArray::new(values, Some(NullBuffer::new(validity)));
        assert_eq!(matched.null_count(), 0);
        assert_find_indices_match_oracle(&sliced32, &matched, "sliced_all_valid_i32");
        assert_find_indices_match_oracle(&sliced64, &matched, "sliced_all_valid_i64");

        // Null list row with a non-empty hidden child range in the backing ListArray.
        let values_struct = StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Int32, true)),
            Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
        )]);
        let item = Arc::new(Field::new("item", values_struct.data_type().clone(), true));
        let hidden_list = GenericListArray::<i32>::new(
            item,
            OffsetBuffer::new(vec![0, 2, 4].into()),
            Arc::new(values_struct),
            Some(NullBuffer::from(vec![false, true])),
        );
        let batch_hidden =
            RecordBatch::try_from_iter(vec![("items", Arc::new(hidden_list) as ArrayRef)]).unwrap();
        let res = evaluate_projection(
            &batch_hidden,
            "get_field(find_element(items, 'x > 2'), 'x')",
        )
        .unwrap();
        assert_eq!(
            res.as_ref(),
            &arrow_array::Int32Array::from(vec![None, Some(3)])
        );
    }
}
