// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Native DataFusion `MemoryPool` accounting helpers for `FtsIndexExec`
//! materialization and conservative prefilter admission.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::dataset::merge_join::accounting::interleave_selection_workspace_bytes;
use crate::dataset::merge_join::array_range_bytes;
use arrow_array::cast::AsArray;
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Schema};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr,
    Literal, NegativeExpr, NotExpr, TryCastExpr,
};

#[inline]
pub(super) fn checked_add(a: usize, b: usize, ctx: &str) -> DataFusionResult<usize> {
    a.checked_add(b)
        .ok_or_else(|| DataFusionError::ResourcesExhausted(format!("{ctx}: byte count overflow")))
}

#[inline]
pub(super) fn checked_mul(a: usize, b: usize, ctx: &str) -> DataFusionResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| DataFusionError::ResourcesExhausted(format!("{ctx}: byte count overflow")))
}

#[inline]
fn reject_saturated(bytes: usize, ctx: &str) -> DataFusionResult<usize> {
    if bytes == usize::MAX {
        return Err(DataFusionError::ResourcesExhausted(format!(
            "{ctx}: byte count overflow"
        )));
    }
    Ok(bytes)
}

#[inline]
fn bool_array_bytes(rows: usize) -> DataFusionResult<usize> {
    let raw = rows.div_ceil(8);
    checked_add(raw, 64, "boolean array alignment")
}

/// Upper-bound peak memory required by `interleave_batches(raw_batches, row_indices)`,
/// including output buffers, nested child-index selection workspaces, and both
/// dictionary merge and fallback concatenation paths (top-level and nested).
pub(super) fn estimate_interleave_bytes(
    raw_batches: &[&RecordBatch],
    row_indices: &[(usize, usize)],
) -> DataFusionResult<usize> {
    let Some(first) = raw_batches.first() else {
        return Ok(0);
    };
    if row_indices.is_empty() || first.num_columns() == 0 {
        return Ok(0);
    }

    let num_rows = row_indices.len();
    let num_cols = first.num_columns();
    let mut total = 0usize;

    let first_schema = first.schema();
    for col_idx in 0..num_cols {
        let col_dt = first_schema.field(col_idx).data_type();
        // Per-column trailing offset + null bitmap + alignment slack.
        let base_overhead = checked_add(bool_array_bytes(num_rows)?, 64, "interleave column base")?;
        total = checked_add(total, base_overhead, "interleave total")?;

        for &(batch_idx, row_idx) in row_indices {
            let array = raw_batches[batch_idx].column(col_idx).as_ref();
            let data = reject_saturated(
                array_range_bytes(array, row_idx, 1),
                "interleave array_range_bytes",
            )?;
            let work = reject_saturated(
                interleave_selection_workspace_bytes(array, row_idx, 1),
                "interleave selection workspace",
            )?;
            total = checked_add(total, data, "interleave output bytes")?;
            total = checked_add(total, work, "interleave workspace bytes")?;
        }

        if data_type_has_dictionary(col_dt) {
            let col_arrays: Vec<&dyn Array> = raw_batches
                .iter()
                .map(|b| b.column(col_idx).as_ref())
                .collect();
            let spans: Vec<(usize, usize, usize)> = row_indices
                .iter()
                .map(|&(batch_idx, row_idx)| (batch_idx, row_idx, 1))
                .collect();
            let dict_bytes = estimate_dictionary_interleave_workspace(&col_arrays, &spans)?;
            total = checked_add(total, dict_bytes, "interleave dictionary workspace")?;
        }
    }

    Ok(total)
}

fn data_type_has_dictionary(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _) => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_has_dictionary(f.data_type())),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => data_type_has_dictionary(field.data_type()),
        _ => false,
    }
}

/// Recursively charge `arrow_select::interleave`'s dictionary intern/merge AND
/// fallback concatenation workspace, tracking exact `(batch_idx, start, len)`
/// child spans so nested `List<Dictionary>` / `Struct<Dictionary>` uses actual
/// selected child element cardinality rather than outer chunk rows.
fn estimate_dictionary_interleave_workspace(
    arrays: &[&dyn Array],
    spans: &[(usize, usize, usize)],
) -> DataFusionResult<usize> {
    let Some(first) = arrays.first() else {
        return Ok(0);
    };
    if spans.is_empty() {
        return Ok(0);
    }

    match first.data_type() {
        DataType::Dictionary(key_dt, val_dt) => {
            let selected_elems = spans.iter().try_fold(0usize, |acc, &(_, _, len)| {
                checked_add(acc, len, "dictionary selected elements")
            })?;
            let key_width = key_dt.primitive_width().unwrap_or(8);

            let mut total = 0usize;
            // Per-source-batch masks + key_mappings + Interner + fallback values concat.
            let outer_vec = checked_mul(
                arrays.len(),
                std::mem::size_of::<Vec<usize>>(),
                "dictionary key_mappings outer vec",
            )?;
            total = checked_add(total, outer_vec, "dictionary workspace")?;

            let mut total_dict_entries = 0usize;
            let mut total_values_bytes = 0usize;
            let mut dict_value_arrays: Vec<&dyn Array> = Vec::with_capacity(arrays.len());
            for array in arrays {
                let dict_values = dictionary_values_ref(*array)?;
                let dict_len = dict_values.len();
                total_dict_entries =
                    checked_add(total_dict_entries, dict_len, "dictionary total entries")?;

                // `interleave_dictionaries` allocates a selection bitmask sized
                // to each source `array.len()` (`dictionary.len()`) plus up to
                // two value bitmasks sized to `dict_values.len()`.
                let selection_mask = bool_array_bytes(array.len())?;
                let value_masks =
                    checked_mul(bool_array_bytes(dict_len)?, 2, "dictionary value bitmasks")?;
                let mask_bytes =
                    checked_add(selection_mask, value_masks, "dictionary source bitmasks")?;
                total = checked_add(total, mask_bytes, "dictionary bitmasks")?;

                let range_bytes = reject_saturated(
                    array_range_bytes(dict_values, 0, dict_len),
                    "dictionary values range bytes",
                )?;
                let mem_bytes = dict_values.get_array_memory_size();
                let val_bytes = range_bytes.max(mem_bytes);
                total_values_bytes =
                    checked_add(total_values_bytes, val_bytes, "dictionary values total")?;
                dict_value_arrays.push(dict_values);
            }

            // `values_mask` (1 B/entry) + `key_mappings` (`usize`/entry) + Interner / merge index scratch.
            let per_entry = 1usize
                .saturating_add(std::mem::size_of::<usize>())
                .saturating_add(std::mem::size_of::<(usize, usize)>())
                .saturating_add(16);
            let entry_workspace = checked_mul(
                total_dict_entries,
                per_entry,
                "dictionary entry mapping workspace",
            )?;
            total = checked_add(total, entry_workspace, "dictionary entry workspace")?;

            // Output keys + nulls + selection scratch per selected element.
            let per_selected = key_width.saturating_add(std::mem::size_of::<(usize, usize)>());
            let selected_workspace = checked_mul(
                selected_elems,
                per_selected,
                "dictionary selected element keys",
            )?;
            total = checked_add(total, selected_workspace, "dictionary keys workspace")?;
            total = checked_add(
                total,
                bool_array_bytes(selected_elems)?,
                "dictionary output key nulls",
            )?;

            // Charge 2x total source dictionary values to bound BOTH `Interner` /
            // `merge_dictionary_values` AND `arrow-select`'s fallback `concat`
            // of all source dictionary value arrays.
            let values_peak = checked_mul(
                total_values_bytes,
                2,
                "dictionary values merge/fallback concat",
            )?;
            total = checked_add(total, values_peak, "dictionary values peak")?;

            // If the dictionary value type itself contains a nested Dictionary,
            // account for interleaving the full dictionary values too.
            if data_type_has_dictionary(val_dt) {
                let value_spans: Vec<(usize, usize, usize)> = dict_value_arrays
                    .iter()
                    .enumerate()
                    .map(|(idx, arr)| (idx, 0, arr.len()))
                    .collect();
                let nested =
                    estimate_dictionary_interleave_workspace(&dict_value_arrays, &value_spans)?;
                total = checked_add(total, nested, "nested dictionary values workspace")?;
            }

            Ok(total)
        }
        DataType::Struct(fields) => {
            let mut total = 0usize;
            for (child_idx, field) in fields.iter().enumerate() {
                if !data_type_has_dictionary(field.data_type()) {
                    continue;
                }
                let child_arrays: Vec<&dyn Array> = arrays
                    .iter()
                    .map(|a| a.as_struct().column(child_idx).as_ref())
                    .collect();
                let child_bytes = estimate_dictionary_interleave_workspace(&child_arrays, spans)?;
                total = checked_add(total, child_bytes, "struct nested dictionary workspace")?;
            }
            Ok(total)
        }
        DataType::List(field) if data_type_has_dictionary(field.data_type()) => {
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_list::<i32>().values().as_ref())
                .collect();
            let mut child_spans = Vec::with_capacity(spans.len());
            for &(batch_idx, start, len) in spans {
                let list = arrays[batch_idx].as_list::<i32>();
                if len == 0 || start >= list.len() {
                    continue;
                }
                let end = start.saturating_add(len).min(list.len());
                let offsets = list.value_offsets();
                let child_start = offsets[start].max(0) as usize;
                let child_end = offsets[end].max(0) as usize;
                let child_len = child_end.saturating_sub(child_start);
                if child_len > 0 {
                    child_spans.push((batch_idx, child_start, child_len));
                }
            }
            estimate_dictionary_interleave_workspace(&child_arrays, &child_spans)
        }
        DataType::LargeList(field) if data_type_has_dictionary(field.data_type()) => {
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_list::<i64>().values().as_ref())
                .collect();
            let mut child_spans = Vec::with_capacity(spans.len());
            for &(batch_idx, start, len) in spans {
                let list = arrays[batch_idx].as_list::<i64>();
                if len == 0 || start >= list.len() {
                    continue;
                }
                let end = start.saturating_add(len).min(list.len());
                let offsets = list.value_offsets();
                let child_start = offsets[start].max(0) as usize;
                let child_end = offsets[end].max(0) as usize;
                let child_len = child_end.saturating_sub(child_start);
                if child_len > 0 {
                    child_spans.push((batch_idx, child_start, child_len));
                }
            }
            estimate_dictionary_interleave_workspace(&child_arrays, &child_spans)
        }
        DataType::FixedSizeList(field, size) if data_type_has_dictionary(field.data_type()) => {
            let stride = (*size).max(0) as usize;
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_fixed_size_list().values().as_ref())
                .collect();
            let mut child_spans = Vec::with_capacity(spans.len());
            for &(batch_idx, start, len) in spans {
                let child_start = checked_mul(start, stride, "FSL dictionary child start")?;
                let child_len = checked_mul(len, stride, "FSL dictionary child len")?;
                if child_len > 0 {
                    child_spans.push((batch_idx, child_start, child_len));
                }
            }
            estimate_dictionary_interleave_workspace(&child_arrays, &child_spans)
        }
        DataType::Map(field, _) if data_type_has_dictionary(field.data_type()) => {
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_map().entries() as &dyn Array)
                .collect();
            let mut child_spans = Vec::with_capacity(spans.len());
            for &(batch_idx, start, len) in spans {
                let map = arrays[batch_idx].as_map();
                if len == 0 || start >= map.len() {
                    continue;
                }
                let end = start.saturating_add(len).min(map.len());
                let offsets = map.value_offsets();
                let child_start = offsets[start].max(0) as usize;
                let child_end = offsets[end].max(0) as usize;
                let child_len = child_end.saturating_sub(child_start);
                if child_len > 0 {
                    child_spans.push((batch_idx, child_start, child_len));
                }
            }
            estimate_dictionary_interleave_workspace(&child_arrays, &child_spans)
        }
        _ => Ok(0),
    }
}

fn dictionary_values_ref(array: &dyn Array) -> DataFusionResult<&dyn Array> {
    use arrow_array::types::*;
    match array.data_type() {
        DataType::Dictionary(key_dt, _) => match key_dt.as_ref() {
            DataType::Int8 => Ok(array.as_dictionary::<Int8Type>().values().as_ref()),
            DataType::Int16 => Ok(array.as_dictionary::<Int16Type>().values().as_ref()),
            DataType::Int32 => Ok(array.as_dictionary::<Int32Type>().values().as_ref()),
            DataType::Int64 => Ok(array.as_dictionary::<Int64Type>().values().as_ref()),
            DataType::UInt8 => Ok(array.as_dictionary::<UInt8Type>().values().as_ref()),
            DataType::UInt16 => Ok(array.as_dictionary::<UInt16Type>().values().as_ref()),
            DataType::UInt32 => Ok(array.as_dictionary::<UInt32Type>().values().as_ref()),
            DataType::UInt64 => Ok(array.as_dictionary::<UInt64Type>().values().as_ref()),
            other => Err(DataFusionError::ResourcesExhausted(format!(
                "unsupported dictionary key type in FTS interleave accounting: {other:?}"
            ))),
        },
        other => Err(DataFusionError::Internal(format!(
            "expected Dictionary array, got {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Conservative bounded-predicate prefilter admission under finite MemoryPool
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cardinality {
    Scalar,
    Array,
}

#[derive(Debug, Clone, Copy)]
struct ExprFootprint {
    cardinality: Cardinality,
    /// Worst-case byte size of this node's output `ColumnarValue`.
    bytes: usize,
    /// Cumulative temporary + output scratch allocated while evaluating this subtree.
    total_scratch: usize,
}

impl ExprFootprint {
    fn expanded_bytes(&self, rows: usize) -> DataFusionResult<usize> {
        match self.cardinality {
            Cardinality::Array => Ok(self.bytes),
            Cardinality::Scalar => checked_mul(self.bytes, rows, "scalar predicate broadcast"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum UdfWorkspaceKind {
    /// Fixed-width / boolean / numeric / datetime output (<= 16 B/row).
    FixedWidth,
    /// Fixed-size hash digest string/binary output (<= 128 B/row, e.g. md5/sha*).
    CryptoHash,
    /// Array membership checks (`array_has*` / `list_has*`) that may allocate
    /// hash sets proportional to argument bytes.
    ArrayMembership,
    /// Substring / slice / coalesce / field extraction bounded by 2x arg bytes.
    ArgSliceCopy2x,
    /// `split_part` may collect split slices (`Vec<&str>`, up to 16 B/byte) plus output.
    SplitPart18x,
    /// Unicode case folding / reversal (`lower`, `upper`, `initcap`, `reverse`): 8x input.
    StringCase8x,
    /// String concatenation (`concat`): 2x sum of expanded argument bytes.
    Concat2x,
    /// String concatenation with separator (`concat_ws`): separator repeated
    /// `args.len().saturating_sub(2)` times per row plus remaining arguments.
    ConcatWs2x,
}

fn classify_builtin_udf_name(name: &str) -> Option<UdfWorkspaceKind> {
    match name {
        // Core math / numeric / bit (fixed-width output)
        "abs" | "acos" | "acosh" | "asin" | "asinh" | "atan" | "atan2" | "atanh" | "cbrt"
        | "ceil" | "cos" | "cosh" | "cot" | "degrees" | "exp" | "factorial" | "floor" | "gcd"
        | "isnan" | "iszero" | "lcm" | "ln" | "log" | "log10" | "log2" | "nanvl" | "pi" | "pow"
        | "power" | "radians" | "random" | "round" | "signum" | "sin" | "sinh" | "sqrt" | "tan"
        | "tanh" | "trunc" => Some(UdfWorkspaceKind::FixedWidth),

        // Datetime / clocks (fixed-width output)
        "now"
        | "current_date"
        | "current_time"
        | "date_part"
        | "date_trunc"
        | "date_bin"
        | "extract"
        | "to_timestamp"
        | "to_timestamp_millis"
        | "to_timestamp_micros"
        | "to_timestamp_nanos"
        | "to_timestamp_seconds"
        | "from_unixtime"
        | "to_unixtime"
        | "to_date"
        | "make_date" => Some(UdfWorkspaceKind::FixedWidth),

        // String metrics & boolean predicates (fixed-width output)
        "ascii" | "bit_length" | "char_length" | "character_length" | "length" | "octet_length"
        | "strpos" | "instr" | "find_in_set" | "starts_with" | "ends_with" | "contains"
        | "str_contains" => Some(UdfWorkspaceKind::FixedWidth),

        // Array metrics (fixed-width output)
        "array_length" | "list_length" | "array_ndims" | "list_ndims" | "cardinality"
        | "array_empty" | "empty" | "array_position" | "list_position" => {
            Some(UdfWorkspaceKind::FixedWidth)
        }

        // Array membership predicates (boolean output, bounded hash-set scratch)
        "array_has" | "list_has" | "array_has_all" | "list_has_all" | "array_has_any"
        | "list_has_any" => Some(UdfWorkspaceKind::ArrayMembership),

        // Fixed-width crypto hash functions
        "md5" | "sha224" | "sha256" | "sha384" | "sha512" => Some(UdfWorkspaceKind::CryptoHash),

        // Bounded slice / trim / coalesce / struct field extraction
        "substr" | "substring" | "substr_index" | "left" | "right" | "trim" | "btrim" | "ltrim"
        | "rtrim" | "get_field" | "coalesce" | "nullif" | "nvl" | "nvl2" | "greatest" | "least" => {
            Some(UdfWorkspaceKind::ArgSliceCopy2x)
        }

        // `split_part` may allocate `Vec<&str>` over split delimiters for negative indices
        "split_part" => Some(UdfWorkspaceKind::SplitPart18x),

        // Unicode case folding / reversal (up to ~3x UTF-8 expansion + builder doubling)
        "lower" | "upper" | "initcap" | "reverse" => Some(UdfWorkspaceKind::StringCase8x),

        // String concatenation over explicit arguments
        "concat" => Some(UdfWorkspaceKind::Concat2x),
        "concat_ws" => Some(UdfWorkspaceKind::ConcatWs2x),

        // Everything else (e.g. `array_to_string`, `string_to_array`, `regexp_match`,
        // `regexp_replace`, `repeat`, `array_repeat`, `array_resize`, `range`,
        // `generate_series`, `arrays_zip`, `lpad`, `rpad`, `replace`, `translate`,
        // `levenshtein`, lambda/custom UDFs) fails closed under a finite MemoryPool.
        _ => None,
    }
}

/// Exact `TypeId`-keyed registry of built-in DataFusion `ScalarUDFImpl`s
/// admitted under a finite `MemoryPool`. Keying by concrete `TypeId` prevents
/// user-registered custom UDFs from spoofing built-in names.
fn builtin_udf_table() -> &'static HashMap<TypeId, UdfWorkspaceKind> {
    static TABLE: OnceLock<HashMap<TypeId, UdfWorkspaceKind>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = HashMap::new();
        for udf in datafusion::functions::all_default_functions()
            .into_iter()
            .chain(datafusion::functions_nested::all_default_nested_functions())
        {
            if let Some(kind) = classify_builtin_udf_name(udf.name()) {
                map.insert((udf.inner().as_ref() as &dyn std::any::Any).type_id(), kind);
            }
        }
        map
    })
}

/// Validate that every node and `ScalarUDF` in `predicate` belongs to the
/// conservative bounded-predicate allowlist under a finite `MemoryPool`.
/// Called once before materialization so unsupported expressions fail closed
/// immediately without allocating chunk buffers.
pub(super) fn validate_predicate_admitted(
    schema: &Schema,
    predicate: &PhysicalExprRef,
) -> DataFusionResult<()> {
    let empty = RecordBatch::new_empty(std::sync::Arc::new(schema.clone()));
    eval_expr_footprint(&empty, predicate, 0).map(|_| ())
}

/// Conservative upper-bound scratch + filtered-output bytes required to evaluate
/// `predicate` and apply `arrow_select::filter::filter` to `batch` under a
/// finite `MemoryPool`.
///
/// Any expression node or `ScalarUDF` outside the conservative bounded
/// allowlist fails closed with `DataFusionError::ResourcesExhausted` under a
/// finite `MemoryPool` (while remaining unrestricted under `UnboundedMemoryPool`).
pub(super) fn estimate_predicate_scratch_bytes(
    batch: &RecordBatch,
    predicate: &PhysicalExprRef,
) -> DataFusionResult<usize> {
    let rows = batch.num_rows();
    if rows == 0 {
        return Ok(0);
    }

    let mut batch_copy_bytes = 0usize;
    for col in batch.columns() {
        let col_bytes = column_materialized_bytes(col.as_ref())?;
        batch_copy_bytes = checked_add(batch_copy_bytes, col_bytes, "prefilter batch copy")?;
    }

    let fp = eval_expr_footprint(batch, predicate, batch_copy_bytes)?;
    let mask_bytes = bool_array_bytes(rows)?;
    // `arrow_select::filter::filter` builds a `FilterPredicate` (slice ranges)
    // and copies surviving rows of every column in `batch`.
    let filter_slices = checked_mul(rows, 16, "prefilter slices workspace")?;
    // Filtered score + row_position + doc_index metadata vectors.
    let meta_bytes = checked_mul(
        rows,
        std::mem::size_of::<f32>()
            + std::mem::size_of::<u64>()
            + std::mem::size_of::<Option<Vec<u32>>>(),
        "prefilter metadata vectors",
    )?;

    let mut total = checked_add(fp.total_scratch, mask_bytes, "prefilter mask")?;
    total = checked_add(total, filter_slices, "prefilter slices")?;
    total = checked_add(total, batch_copy_bytes, "prefilter output copy")?;
    checked_add(total, meta_bytes, "prefilter metadata")
}

/// Estimate the materialized byte footprint of `array` in `batch`, taking the
/// maximum of Arrow's memory size, selected range bytes, and logically expanded
/// dictionary bytes so compact dictionary-encoded columns do not under-estimate
/// when cast or copied.
fn column_materialized_bytes(array: &dyn Array) -> DataFusionResult<usize> {
    let n = array.len();
    let range_bytes = reject_saturated(array_range_bytes(array, 0, n), "column range bytes")?;
    let mem_bytes = array.get_array_memory_size();
    let expanded = logical_expanded_bytes(array)?;
    Ok(range_bytes.max(mem_bytes).max(expanded))
}

fn logical_expanded_bytes(array: &dyn Array) -> DataFusionResult<usize> {
    let n = array.len();
    if n == 0 {
        return Ok(0);
    }
    match array.data_type() {
        DataType::Dictionary(key_dt, _) => {
            use arrow_array::types::*;
            fn sum_dict<K: arrow_array::types::ArrowDictionaryKeyType>(
                array: &dyn Array,
            ) -> DataFusionResult<usize> {
                let dict = array.as_dictionary::<K>();
                let values = dict.values().as_ref();
                let mut total = bool_array_bytes(dict.len())?;
                for idx in 0..dict.len() {
                    if let Some(key) = dict.key(idx) {
                        let elem = reject_saturated(
                            array_range_bytes(values, key, 1),
                            "dictionary expanded element",
                        )?;
                        total = checked_add(total, elem, "dictionary expanded bytes")?;
                    }
                }
                Ok(total)
            }
            match key_dt.as_ref() {
                DataType::Int8 => sum_dict::<Int8Type>(array),
                DataType::Int16 => sum_dict::<Int16Type>(array),
                DataType::Int32 => sum_dict::<Int32Type>(array),
                DataType::Int64 => sum_dict::<Int64Type>(array),
                DataType::UInt8 => sum_dict::<UInt8Type>(array),
                DataType::UInt16 => sum_dict::<UInt16Type>(array),
                DataType::UInt32 => sum_dict::<UInt32Type>(array),
                DataType::UInt64 => sum_dict::<UInt64Type>(array),
                _ => Ok(array.get_array_memory_size()),
            }
        }
        DataType::Struct(_) => {
            let s = array.as_struct();
            let mut total = bool_array_bytes(n)?;
            for col in s.columns() {
                let c = logical_expanded_bytes(col.as_ref())?;
                total = checked_add(total, c, "struct expanded bytes")?;
            }
            Ok(total)
        }
        DataType::List(_) => {
            let l = array.as_list::<i32>();
            let offsets = checked_mul(n + 1, 4, "list offsets")?;
            let vals = logical_expanded_bytes(l.values().as_ref())?;
            checked_add(offsets, vals, "list expanded bytes")
        }
        DataType::LargeList(_) => {
            let l = array.as_list::<i64>();
            let offsets = checked_mul(n + 1, 8, "large list offsets")?;
            let vals = logical_expanded_bytes(l.values().as_ref())?;
            checked_add(offsets, vals, "large list expanded bytes")
        }
        DataType::FixedSizeList(_, _) => {
            logical_expanded_bytes(array.as_fixed_size_list().values().as_ref())
        }
        _ => Ok(0),
    }
}

fn fixed_width_type_bytes(dt: &DataType, rows: usize) -> Option<DataFusionResult<usize>> {
    let elem_width = match dt {
        DataType::Null => 0,
        DataType::Boolean => return Some(bool_array_bytes(rows)),
        dt if dt.primitive_width().is_some() => dt.primitive_width().unwrap_or(8),
        DataType::FixedSizeBinary(w) => (*w).max(0) as usize,
        _ => return None,
    };
    Some(
        checked_mul(rows, elem_width, "fixed-width array data").and_then(|data| {
            bool_array_bytes(rows)
                .and_then(|nulls| checked_add(data, nulls, "fixed-width array total"))
        }),
    )
}

fn is_string_or_binary(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    )
}

fn is_bounded_cast_source_to_string(dt: &DataType) -> bool {
    dt.is_primitive()
        || matches!(
            dt,
            DataType::Boolean | DataType::Null | DataType::FixedSizeBinary(_)
        )
        || is_string_or_binary(dt)
        || matches!(dt, DataType::Dictionary(_, v) if is_bounded_cast_source_to_string(v.as_ref()))
}

fn contains_like_wildcard_or_escape(s: &str) -> bool {
    s.bytes().any(|b| matches!(b, b'%' | b'_' | b'\\'))
}

/// Returns `true` iff `arrow-string::predicate::Predicate::like` evaluates
/// `pattern` purely via non-regex string matching (`Eq`, `StartsWith`,
/// `EndsWith`, or `Contains(memmem::Finder)`), never compiling a `regex::Regex`.
fn is_non_regex_like_literal(pattern: &str) -> bool {
    if !contains_like_wildcard_or_escape(pattern) {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix('%')
        && !contains_like_wildcard_or_escape(prefix)
    {
        return true;
    }
    if let Some(suffix) = pattern.strip_prefix('%')
        && !contains_like_wildcard_or_escape(suffix)
    {
        return true;
    }
    if let Some(inner) = pattern.strip_prefix('%').and_then(|p| p.strip_suffix('%'))
        && !contains_like_wildcard_or_escape(inner)
    {
        return true;
    }
    false
}

fn literal_like_pattern(expr: &PhysicalExprRef) -> Option<Option<&str>> {
    let lit = (expr.as_ref() as &dyn std::any::Any).downcast_ref::<Literal>()?;
    match lit.value() {
        datafusion::scalar::ScalarValue::Null => Some(None),
        datafusion::scalar::ScalarValue::Utf8(v)
        | datafusion::scalar::ScalarValue::LargeUtf8(v)
        | datafusion::scalar::ScalarValue::Utf8View(v) => Some(v.as_deref()),
        _ => None,
    }
}

fn eval_expr_footprint(
    batch: &RecordBatch,
    expr: &PhysicalExprRef,
    batch_bytes: usize,
) -> DataFusionResult<ExprFootprint> {
    let rows = batch.num_rows();
    let any = expr.as_ref() as &dyn std::any::Any;

    if let Some(col) = any.downcast_ref::<Column>() {
        let idx = col.index();
        let array = batch.columns().get(idx).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "FTS prefilter column index {idx} out of bounds for {} columns",
                batch.num_columns()
            ))
        })?;
        let bytes = column_materialized_bytes(array.as_ref())?;
        return Ok(ExprFootprint {
            cardinality: Cardinality::Array,
            bytes,
            total_scratch: 0,
        });
    }

    if let Some(lit) = any.downcast_ref::<Literal>() {
        let bytes = lit.value().size();
        // DataFusion clones `ScalarValue` during `Literal::evaluate`, may clone
        // again during `normalize_cmp_input`, and materializes an Arrow buffer
        // via `to_scalar()`, so up to 4 copies can coexist during evaluation.
        let total_scratch = checked_mul(bytes, 4, "literal evaluation copies")?;
        return Ok(ExprFootprint {
            cardinality: Cardinality::Scalar,
            bytes,
            total_scratch,
        });
    }

    if let Some(e) = any.downcast_ref::<IsNullExpr>() {
        let child = eval_expr_footprint(batch, e.arg(), batch_bytes)?;
        let out = match child.cardinality {
            Cardinality::Scalar => 16,
            Cardinality::Array => bool_array_bytes(rows)?,
        };
        return Ok(ExprFootprint {
            cardinality: child.cardinality,
            bytes: out,
            total_scratch: checked_add(child.total_scratch, out, "is_null scratch")?,
        });
    }

    if let Some(e) = any.downcast_ref::<IsNotNullExpr>() {
        let child = eval_expr_footprint(batch, e.arg(), batch_bytes)?;
        let out = match child.cardinality {
            Cardinality::Scalar => 16,
            Cardinality::Array => bool_array_bytes(rows)?,
        };
        return Ok(ExprFootprint {
            cardinality: child.cardinality,
            bytes: out,
            total_scratch: checked_add(child.total_scratch, out, "is_not_null scratch")?,
        });
    }

    if let Some(e) = any.downcast_ref::<NotExpr>() {
        let child = eval_expr_footprint(batch, e.arg(), batch_bytes)?;
        let out = match child.cardinality {
            Cardinality::Scalar => 16,
            Cardinality::Array => bool_array_bytes(rows)?,
        };
        return Ok(ExprFootprint {
            cardinality: child.cardinality,
            bytes: out,
            total_scratch: checked_add(child.total_scratch, out, "not scratch")?,
        });
    }

    if let Some(e) = any.downcast_ref::<NegativeExpr>() {
        let child = eval_expr_footprint(batch, e.arg(), batch_bytes)?;
        let out = child.bytes;
        return Ok(ExprFootprint {
            cardinality: child.cardinality,
            bytes: out,
            total_scratch: checked_add(child.total_scratch, out, "negative scratch")?,
        });
    }

    if let Some(e) = any.downcast_ref::<InListExpr>() {
        let probe = eval_expr_footprint(batch, e.expr(), batch_bytes)?;
        let mut scratch = probe.total_scratch;
        let mut has_array_item = false;
        let mut item_footprints = Vec::with_capacity(e.list().len());
        for item in e.list() {
            let fp = eval_expr_footprint(batch, item, batch_bytes)?;
            scratch = checked_add(scratch, fp.total_scratch, "in_list item scratch")?;
            if fp.cardinality == Cardinality::Array {
                has_array_item = true;
            }
            item_footprints.push(fp);
        }
        let out_card = if probe.cardinality == Cardinality::Array || has_array_item {
            Cardinality::Array
        } else {
            Cardinality::Scalar
        };
        let out_bytes = match out_card {
            Cardinality::Scalar => 16,
            Cardinality::Array => bool_array_bytes(rows)?,
        };
        if has_array_item {
            // Dynamic IN evaluates per-item equality and may broadcast scalar
            // probe or scalar list entries across all rows.
            if probe.cardinality == Cardinality::Scalar {
                let broadcast = probe.expanded_bytes(rows)?;
                scratch = checked_add(scratch, broadcast, "in_list probe broadcast")?;
            }
            for fp in &item_footprints {
                if fp.cardinality == Cardinality::Scalar {
                    let broadcast = fp.expanded_bytes(rows)?;
                    scratch = checked_add(scratch, broadcast, "in_list item broadcast")?;
                }
                scratch = checked_add(scratch, out_bytes, "in_list item cmp mask")?;
            }
        } else {
            // Static literal IN list (hash/binary-search lookup table + boolean output).
            let list_bytes = item_footprints.iter().try_fold(0usize, |acc, fp| {
                checked_add(acc, fp.bytes.saturating_add(16), "in_list static entries")
            })?;
            scratch = checked_add(scratch, list_bytes, "in_list static filter")?;
        }
        scratch = checked_add(scratch, out_bytes, "in_list output")?;
        return Ok(ExprFootprint {
            cardinality: out_card,
            bytes: out_bytes,
            total_scratch: scratch,
        });
    }

    if let Some(e) = any.downcast_ref::<LikeExpr>() {
        let lhs = eval_expr_footprint(batch, e.expr(), batch_bytes)?;
        let pat = eval_expr_footprint(batch, e.pattern(), batch_bytes)?;
        if pat.cardinality == Cardinality::Array {
            return Err(DataFusionError::ResourcesExhausted(
                "FTS prefilter rejects non-literal LIKE/ILIKE pattern under finite MemoryPool"
                    .to_string(),
            ));
        }
        // `arrow_string::predicate::Predicate::ilike` falls back to `regex::Regex`
        // for any non-ASCII haystack or `%contains%` pattern, and `Predicate::like`
        // compiles a `regex::Regex` (with a 2 MiB lazy-DFA cache and unbudgeted
        // compiler workspace) for any pattern containing `_`, `\`, or interior `%`
        // (e.g. `LIKE 'X%1______________'`). Under a finite `MemoryPool`, only admit
        // literal case-sensitive `LIKE` patterns guaranteed to hit the non-regex
        // fast paths (`Eq`, `StartsWith`, `EndsWith`, `Contains`) or NULL literals.
        if e.case_insensitive() {
            return Err(DataFusionError::ResourcesExhausted(
                "FTS prefilter rejects regex-backed ILIKE pattern under finite MemoryPool"
                    .to_string(),
            ));
        }
        let Some(opt_pat) = literal_like_pattern(e.pattern()) else {
            return Err(DataFusionError::ResourcesExhausted(
                "FTS prefilter rejects non-literal LIKE pattern under finite MemoryPool"
                    .to_string(),
            ));
        };
        if let Some(pat_str) = opt_pat {
            if pat_str.len() > 4096 {
                return Err(DataFusionError::ResourcesExhausted(
                    "FTS prefilter rejects oversized LIKE pattern under finite MemoryPool"
                        .to_string(),
                ));
            }
            if !is_non_regex_like_literal(pat_str) {
                return Err(DataFusionError::ResourcesExhausted(
                    "FTS prefilter rejects regex-backed LIKE pattern under finite MemoryPool"
                        .to_string(),
                ));
            }
        }
        let out_bytes = match lhs.cardinality {
            Cardinality::Scalar => 16,
            Cardinality::Array => bool_array_bytes(rows)?,
        };
        // `StringViewArray` StartsWith/EndsWith collects `Vec<bool>` (`rows` bytes)
        // before packing `BooleanBuffer`; `memmem::Finder` uses O(1) stack state.
        let fast_scratch = match lhs.cardinality {
            Cardinality::Scalar => 64,
            Cardinality::Array => checked_add(rows, 256, "like fast-path scratch")?,
        };
        let mut scratch = checked_add(lhs.total_scratch, pat.total_scratch, "like children")?;
        scratch = checked_add(scratch, fast_scratch, "like fast scratch")?;
        scratch = checked_add(scratch, out_bytes, "like output")?;
        return Ok(ExprFootprint {
            cardinality: lhs.cardinality,
            bytes: out_bytes,
            total_scratch: scratch,
        });
    }

    if let Some(e) = any.downcast_ref::<BinaryExpr>() {
        let lhs = eval_expr_footprint(batch, e.left(), batch_bytes)?;
        let rhs = eval_expr_footprint(batch, e.right(), batch_bytes)?;
        let out_card =
            if lhs.cardinality == Cardinality::Array || rhs.cardinality == Cardinality::Array {
                Cardinality::Array
            } else {
                Cardinality::Scalar
            };
        let mut scratch = checked_add(lhs.total_scratch, rhs.total_scratch, "binary children")?;

        match e.op() {
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom => {
                let out_bytes = match out_card {
                    Cardinality::Scalar => 16,
                    Cardinality::Array => bool_array_bytes(rows)?,
                };
                scratch = checked_add(scratch, out_bytes, "binary comparison output")?;
                return Ok(ExprFootprint {
                    cardinality: out_card,
                    bytes: out_bytes,
                    total_scratch: scratch,
                });
            }
            Operator::And | Operator::Or => {
                // DataFusion `BinaryExpr` `ShortCircuitStrategy::PreSelection`
                // calls `filter_record_batch(batch, &mask)` before evaluating
                // the RHS, so nested `AND`/`OR` nodes can hold overlapping
                // filtered batch copies simultaneously on the call stack.
                let out_bytes = match out_card {
                    Cardinality::Scalar => 16,
                    Cardinality::Array => bool_array_bytes(rows)?,
                };
                let preselect_work = if rows > 0 && lhs.cardinality == Cardinality::Array {
                    checked_add(batch_bytes, bool_array_bytes(rows)?, "and/or preselection")?
                } else {
                    0
                };
                scratch = checked_add(scratch, preselect_work, "and/or preselection batch")?;
                scratch = checked_add(scratch, out_bytes, "and/or output")?;
                return Ok(ExprFootprint {
                    cardinality: out_card,
                    bytes: out_bytes,
                    total_scratch: scratch,
                });
            }
            Operator::Plus
            | Operator::Minus
            | Operator::Multiply
            | Operator::Divide
            | Operator::Modulo
            | Operator::BitwiseAnd
            | Operator::BitwiseOr
            | Operator::BitwiseXor
            | Operator::BitwiseShiftLeft
            | Operator::BitwiseShiftRight => {
                let out_dt = expr.data_type(batch.schema_ref())?;
                // Bitwise operators fall through to `into_array(rows)` even for
                // scalar-scalar inputs in DataFusion `BinaryExpr::evaluate`.
                let eff_card = if rows > 0
                    && matches!(
                        e.op(),
                        Operator::BitwiseAnd
                            | Operator::BitwiseOr
                            | Operator::BitwiseXor
                            | Operator::BitwiseShiftLeft
                            | Operator::BitwiseShiftRight
                    ) {
                    Cardinality::Array
                } else {
                    out_card
                };
                let out_bytes = match eff_card {
                    Cardinality::Scalar => 32,
                    Cardinality::Array => fixed_width_type_bytes(&out_dt, rows).ok_or_else(
                        || {
                            DataFusionError::ResourcesExhausted(format!(
                                "FTS prefilter rejects non-fixed-width arithmetic result {out_dt:?} under finite MemoryPool"
                            ))
                        },
                    )??,
                };
                let work = checked_mul(out_bytes, 3, "binary arithmetic workspace")?;
                scratch = checked_add(scratch, work, "binary arithmetic scratch")?;
                return Ok(ExprFootprint {
                    cardinality: eff_card,
                    bytes: out_bytes,
                    total_scratch: scratch,
                });
            }
            Operator::StringConcat => {
                // DataFusion `BinaryExpr::evaluate` falls through to
                // `lhs.into_array(rows)` + `rhs.into_array(rows)` for
                // `StringConcat` even when both operands are scalar literals,
                // broadcasting both and returning a `rows`-element array.
                let eff_card = if rows > 0 {
                    Cardinality::Array
                } else {
                    Cardinality::Scalar
                };
                let offsets = checked_mul(rows + 1, 8, "concat offsets")?;
                let l = lhs.expanded_bytes(rows)?;
                let r = rhs.expanded_bytes(rows)?;
                let out_bytes = match eff_card {
                    Cardinality::Scalar => checked_add(lhs.bytes, rhs.bytes, "concat scalar")?,
                    Cardinality::Array => {
                        checked_add(checked_add(l, r, "concat data")?, offsets, "concat total")?
                    }
                };
                if eff_card == Cardinality::Array {
                    if lhs.cardinality == Cardinality::Scalar {
                        let lb = checked_add(l, offsets, "concat lhs broadcast")?;
                        scratch = checked_add(scratch, lb, "concat lhs broadcast")?;
                    }
                    if rhs.cardinality == Cardinality::Scalar {
                        let rb = checked_add(r, offsets, "concat rhs broadcast")?;
                        scratch = checked_add(scratch, rb, "concat rhs broadcast")?;
                    }
                }
                let work = checked_mul(out_bytes, 2, "string concat workspace")?;
                scratch = checked_add(scratch, work, "string concat scratch")?;
                return Ok(ExprFootprint {
                    cardinality: eff_card,
                    bytes: out_bytes,
                    total_scratch: scratch,
                });
            }
            Operator::RegexMatch
            | Operator::RegexIMatch
            | Operator::RegexNotMatch
            | Operator::RegexNotIMatch => {
                // Pattern length does not bound counted repetitions (e.g. `\w{100}`,
                // `a{100000}`), Unicode character-class expansion, or regex compiler
                // workspace inside `arrow_string::regexp` / `regex::Regex::new`.
                // Fail closed under finite `MemoryPool`, matching `regexp_match` /
                // `regexp_replace` (unbounded pools remain unrestricted).
                return Err(DataFusionError::ResourcesExhausted(format!(
                    "FTS prefilter rejects unbounded regex operator '{}' under finite MemoryPool",
                    e.op()
                )));
            }
            other => {
                return Err(DataFusionError::ResourcesExhausted(format!(
                    "FTS prefilter rejects unbounded binary operator '{other}' under finite MemoryPool"
                )));
            }
        }
    }

    if let Some(e) = any.downcast_ref::<CastExpr>() {
        return eval_cast_footprint(batch, e.expr(), e.cast_type(), batch_bytes);
    }

    if let Some(e) = any.downcast_ref::<TryCastExpr>() {
        return eval_cast_footprint(batch, e.expr(), e.cast_type(), batch_bytes);
    }

    if let Some(e) = any.downcast_ref::<CaseExpr>() {
        let mut scratch = 0usize;
        // Both `case_when_with_expr` (`ResultBuilder`) and scalar-only searched
        // `CASE` (`zip(&when_value, &then_value, &else_)` in `case.rs`) return
        // a `rows`-element `ColumnarValue::Array` whenever `rows > 0`.
        let mut out_card = if rows > 0 {
            Cardinality::Array
        } else {
            Cardinality::Scalar
        };
        if let Some(base) = e.expr() {
            let fp = eval_expr_footprint(batch, base, batch_bytes)?;
            scratch = checked_add(scratch, fp.total_scratch, "case base scratch")?;
            // `CaseExpr::case_when_with_expr` unconditionally broadcasts `base`
            // via `into_array(rows)` and may copy it again via `filter_array`
            // across partial branch matches (`datafusion-physical-expr::case`).
            let base_offsets = checked_mul(rows + 1, 8, "case base broadcast offsets")?;
            let base_array = checked_add(
                fp.expanded_bytes(rows)?,
                base_offsets,
                "case base broadcast array",
            )?;
            let base_work = checked_mul(base_array, 2, "case base broadcast + filter")?;
            scratch = checked_add(scratch, base_work, "case base workspace")?;
            if fp.cardinality == Cardinality::Array {
                out_card = Cardinality::Array;
            }
        }
        let mut branch_fps = Vec::with_capacity(e.when_then_expr().len() + 1);
        for (when, then) in e.when_then_expr() {
            let w = eval_expr_footprint(batch, when, batch_bytes)?;
            let t = eval_expr_footprint(batch, then, batch_bytes)?;
            scratch = checked_add(scratch, w.total_scratch, "case when scratch")?;
            scratch = checked_add(scratch, t.total_scratch, "case then scratch")?;
            if w.cardinality == Cardinality::Array || t.cardinality == Cardinality::Array {
                out_card = Cardinality::Array;
            }
            branch_fps.push(t);
        }
        if let Some(else_expr) = e.else_expr() {
            let el = eval_expr_footprint(batch, else_expr, batch_bytes)?;
            scratch = checked_add(scratch, el.total_scratch, "case else scratch")?;
            if el.cardinality == Cardinality::Array {
                out_card = Cardinality::Array;
            }
            branch_fps.push(el);
        }

        // Partial branch matches in `CaseExpr` filter `remainder_batch` into
        // `then_batch` and the next `remainder_batch` (up to 2x batch bytes)
        // plus `remainder_rows` / `then_rows` (`UInt32Array`).
        if rows > 0 && !e.when_then_expr().is_empty() {
            let batch_filter_work = checked_mul(batch_bytes, 2, "case filter_record_batch")?;
            let row_indices_work = checked_mul(rows, 8, "case remainder/then row indices")?;
            scratch = checked_add(scratch, batch_filter_work, "case batch filter work")?;
            scratch = checked_add(scratch, row_indices_work, "case row index work")?;
        }

        let mut max_out = 0usize;
        let out_offsets = if out_card == Cardinality::Array {
            checked_mul(rows + 1, 8, "case output offsets")?
        } else {
            0
        };
        for fp in &branch_fps {
            let b = match out_card {
                Cardinality::Scalar => fp.bytes,
                Cardinality::Array => {
                    checked_add(fp.expanded_bytes(rows)?, out_offsets, "case branch output")?
                }
            };
            max_out = max_out.max(b);
        }
        let masks = checked_mul(
            e.when_then_expr().len(),
            bool_array_bytes(rows)?,
            "case branch masks",
        )?;
        let zip_work = checked_mul(max_out, 2, "case zip workspace")?;
        scratch = checked_add(scratch, masks, "case masks")?;
        scratch = checked_add(scratch, zip_work, "case zip")?;
        return Ok(ExprFootprint {
            cardinality: out_card,
            bytes: max_out,
            total_scratch: scratch,
        });
    }

    if let Some(func) = any.downcast_ref::<ScalarFunctionExpr>() {
        return eval_scalar_udf_footprint(batch, func, batch_bytes);
    }

    Err(DataFusionError::ResourcesExhausted(format!(
        "FTS prefilter rejects unsupported expression '{expr}' under finite MemoryPool"
    )))
}

fn eval_cast_footprint(
    batch: &RecordBatch,
    inner: &PhysicalExprRef,
    target_dt: &DataType,
    batch_bytes: usize,
) -> DataFusionResult<ExprFootprint> {
    let rows = batch.num_rows();
    let child = eval_expr_footprint(batch, inner, batch_bytes)?;
    let source_dt = inner.data_type(batch.schema_ref())?;

    let out_bytes = if let Some(fixed) = fixed_width_type_bytes(target_dt, rows) {
        match child.cardinality {
            Cardinality::Scalar => 32,
            Cardinality::Array => fixed?,
        }
    } else if is_string_or_binary(target_dt) {
        if !is_bounded_cast_source_to_string(&source_dt) {
            return Err(DataFusionError::ResourcesExhausted(format!(
                "FTS prefilter rejects unbounded cast from {source_dt:?} to {target_dt:?} under finite MemoryPool"
            )));
        }
        match child.cardinality {
            Cardinality::Scalar => child.bytes.max(64),
            Cardinality::Array => {
                if is_string_or_binary(&source_dt)
                    || matches!(&source_dt, DataType::Dictionary(_, v) if is_string_or_binary(v.as_ref()))
                {
                    let offsets = checked_mul(rows + 1, 16, "cast string offsets")?;
                    checked_add(child.bytes, offsets, "cast string output")?
                } else {
                    // Primitive / temporal / decimal -> formatted string (<= 64 B/row).
                    checked_mul(rows, 64, "cast primitive to string")?
                }
            }
        }
    } else if let DataType::Dictionary(_, val_dt) = target_dt
        && is_bounded_cast_source_to_string(val_dt.as_ref())
        && is_bounded_cast_source_to_string(&source_dt)
    {
        match child.cardinality {
            Cardinality::Scalar => child.bytes.max(64),
            Cardinality::Array => {
                let overhead = checked_mul(rows + 1, 16, "cast dictionary overhead")?;
                checked_add(
                    child.bytes.max(checked_mul(rows, 64, "cast dict values")?),
                    overhead,
                    "cast dict output",
                )?
            }
        }
    } else {
        return Err(DataFusionError::ResourcesExhausted(format!(
            "FTS prefilter rejects cast to {target_dt:?} under finite MemoryPool"
        )));
    };

    let work = checked_mul(out_bytes, 2, "cast workspace")?;
    Ok(ExprFootprint {
        cardinality: child.cardinality,
        bytes: out_bytes,
        total_scratch: checked_add(child.total_scratch, work, "cast total scratch")?,
    })
}

fn eval_scalar_udf_footprint(
    batch: &RecordBatch,
    func: &ScalarFunctionExpr,
    batch_bytes: usize,
) -> DataFusionResult<ExprFootprint> {
    let rows = batch.num_rows();
    let udf_type_id = (func.fun().inner().as_ref() as &dyn std::any::Any).type_id();
    let Some(&kind) = builtin_udf_table().get(&udf_type_id) else {
        return Err(DataFusionError::ResourcesExhausted(format!(
            "FTS prefilter rejects unbounded or custom scalar function '{}' under finite MemoryPool",
            func.name()
        )));
    };

    let mut arg_fps = Vec::with_capacity(func.args().len());
    let mut children_scratch = 0usize;
    // Volatile UDFs (e.g. `random()`) evaluate per-row and return a full
    // `ColumnarValue::Array` even with zero or scalar-only arguments.
    let mut out_card = if matches!(
        func.fun().signature().volatility,
        datafusion::logical_expr::Volatility::Volatile
    ) {
        Cardinality::Array
    } else {
        Cardinality::Scalar
    };
    for arg in func.args() {
        let fp = eval_expr_footprint(batch, arg, batch_bytes)?;
        children_scratch = checked_add(children_scratch, fp.total_scratch, "udf arg scratch")?;
        if fp.cardinality == Cardinality::Array {
            out_card = Cardinality::Array;
        }
        arg_fps.push(fp);
    }

    // DataFusion's `make_scalar_function` / `values_to_arrays` broadcasts any
    // `Cardinality::Scalar` argument to a full `rows`-element Arrow array
    // whenever another argument is an array (`out_card == Cardinality::Array`),
    // e.g. `strpos(large_utf8_literal, column)`.
    let mut scalar_broadcast_scratch = 0usize;
    if out_card == Cardinality::Array {
        let offset_overhead = checked_mul(rows + 1, 8, "udf scalar broadcast offsets")?;
        for fp in &arg_fps {
            if fp.cardinality == Cardinality::Scalar {
                let broadcast_bytes = checked_add(
                    fp.expanded_bytes(rows)?,
                    offset_overhead,
                    "udf scalar broadcast arg",
                )?;
                scalar_broadcast_scratch = checked_add(
                    scalar_broadcast_scratch,
                    broadcast_bytes,
                    "udf scalar broadcast total",
                )?;
            }
        }
    }

    let (out_bytes, udf_work) = match kind {
        UdfWorkspaceKind::FixedWidth => {
            let out_dt = func.return_type();
            let out = match out_card {
                Cardinality::Scalar => 32,
                Cardinality::Array => fixed_width_type_bytes(out_dt, rows)
                    .unwrap_or_else(|| checked_mul(rows, 16, "fixed-width udf fallback"))?,
            };
            let work = checked_mul(out, 2, "fixed-width udf work")?;
            (out, work)
        }
        UdfWorkspaceKind::CryptoHash => {
            let out = match out_card {
                Cardinality::Scalar => 128,
                Cardinality::Array => checked_mul(rows, 128, "crypto hash output")?,
            };
            let work = checked_mul(out, 2, "crypto hash work")?;
            (out, work)
        }
        UdfWorkspaceKind::ArrayMembership => {
            let out = match out_card {
                Cardinality::Scalar => 16,
                Cardinality::Array => bool_array_bytes(rows)?,
            };
            let mut args_sum = 0usize;
            for fp in &arg_fps {
                let b = match out_card {
                    Cardinality::Scalar => fp.bytes,
                    Cardinality::Array => fp.expanded_bytes(rows)?,
                };
                args_sum = checked_add(args_sum, b, "array membership arg sum")?;
            }
            let hash_work = checked_add(
                checked_mul(args_sum, 4, "array membership hash workspace")?,
                checked_mul(rows, 64, "array membership per-row overhead")?,
                "array membership work",
            )?;
            (out, checked_add(out, hash_work, "array membership total")?)
        }
        UdfWorkspaceKind::ArgSliceCopy2x => {
            let mut max_arg = 0usize;
            for fp in &arg_fps {
                let b = match out_card {
                    Cardinality::Scalar => fp.bytes,
                    Cardinality::Array => fp.expanded_bytes(rows)?,
                };
                max_arg = max_arg.max(b);
            }
            let row_overhead = match out_card {
                Cardinality::Scalar => 32,
                Cardinality::Array => checked_mul(rows, 16, "slice udf row overhead")?,
            };
            let out = checked_add(max_arg, row_overhead, "slice udf output")?;
            let work = checked_mul(out, 2, "slice udf 2x workspace")?;
            (out, work)
        }
        UdfWorkspaceKind::SplitPart18x => {
            let arg0 = arg_fps.first().copied().unwrap_or(ExprFootprint {
                cardinality: Cardinality::Scalar,
                bytes: 0,
                total_scratch: 0,
            });
            let base = match out_card {
                Cardinality::Scalar => arg0.bytes,
                Cardinality::Array => arg0.expanded_bytes(rows)?,
            };
            let row_overhead = match out_card {
                Cardinality::Scalar => 32,
                Cardinality::Array => checked_mul(rows, 16, "split_part row overhead")?,
            };
            let out = checked_add(base, row_overhead, "split_part output")?;
            let work = checked_mul(out, 18, "split_part 18x workspace")?;
            (out, work)
        }
        UdfWorkspaceKind::StringCase8x => {
            let arg0 = arg_fps.first().copied().unwrap_or(ExprFootprint {
                cardinality: Cardinality::Scalar,
                bytes: 0,
                total_scratch: 0,
            });
            let base = match out_card {
                Cardinality::Scalar => arg0.bytes,
                Cardinality::Array => arg0.expanded_bytes(rows)?,
            };
            let row_overhead = match out_card {
                Cardinality::Scalar => 32,
                Cardinality::Array => checked_mul(rows, 16, "string case row overhead")?,
            };
            let out = checked_add(
                checked_mul(base, 4, "unicode case expansion")?,
                row_overhead,
                "string case output",
            )?;
            let work = checked_mul(out, 2, "string case 8x peak")?;
            (out, work)
        }
        UdfWorkspaceKind::Concat2x => {
            let mut sum = 0usize;
            for fp in &arg_fps {
                let b = match out_card {
                    Cardinality::Scalar => fp.bytes,
                    Cardinality::Array => fp.expanded_bytes(rows)?,
                };
                sum = checked_add(sum, b, "concat arg sum")?;
            }
            let row_overhead = match out_card {
                Cardinality::Scalar => 32,
                Cardinality::Array => checked_mul(rows, 16, "concat row overhead")?,
            };
            let out = checked_add(sum, row_overhead, "concat output")?;
            let work = checked_mul(out, 2, "concat 2x workspace")?;
            (out, work)
        }
        UdfWorkspaceKind::ConcatWs2x => {
            // DataFusion repeats separator `args.len() - 2` times per row.
            let sep_reps = arg_fps.len().saturating_sub(2).max(1);
            let mut sum = 0usize;
            for (idx, fp) in arg_fps.iter().enumerate() {
                let b = match out_card {
                    Cardinality::Scalar => fp.bytes,
                    Cardinality::Array => fp.expanded_bytes(rows)?,
                };
                let contrib = if idx == 0 {
                    checked_mul(b, sep_reps, "concat_ws separator repetitions")?
                } else {
                    b
                };
                sum = checked_add(sum, contrib, "concat_ws arg sum")?;
            }
            let row_overhead = match out_card {
                Cardinality::Scalar => 32,
                Cardinality::Array => checked_mul(rows, 16, "concat_ws row overhead")?,
            };
            let out = checked_add(sum, row_overhead, "concat_ws output")?;
            let work = checked_mul(out, 2, "concat_ws 2x workspace")?;
            (out, work)
        }
    };

    let total_scratch = checked_add(
        checked_add(
            children_scratch,
            scalar_broadcast_scratch,
            "udf children + broadcast",
        )?,
        udf_work,
        "udf total scratch",
    )?;

    Ok(ExprFootprint {
        cardinality: out_card,
        bytes: out_bytes,
        total_scratch,
    })
}
