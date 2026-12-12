// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector row-eligibility and finite-distance filtering around flat KNN / exact
//! refinement in MemWAL `LsmVectorSearchPlanner`.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, ListArray, PrimitiveArray, RecordBatch,
    cast::AsArray,
    types::{ArrowPrimitiveType, Float16Type, Float32Type, Float64Type, Int8Type, UInt8Type},
};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, FieldRef, Schema as ArrowSchema, SchemaRef};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::physical_plan::ExecutionPlan;
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;

use crate::dataset::mem_wal::hnsw::{HnswElement, all_fsl_rows_eligible, is_fsl_row_eligible};

/// Private policy distinguishing native Lance MemWAL eligibility from strict
/// downstream multivector token eligibility through one shared implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildNullPolicy {
    /// Native Lance MemWAL / `normalize_fsl` semantics: under `Cosine`, null
    /// child elements count as zero (ignoring backing bytes); under non-`Cosine`
    /// metrics, any child null disqualifies the vector.
    CosineZeroFill,
    /// Strict component-validity semantics: any child null disqualifies the
    /// vector under all metrics (including `Cosine`), and float `Cosine`
    /// eligibility uses widened (`f64`) / `max_abs`-scaled norms so compacted
    /// scoring batches carry zero child nulls.
    RejectAnyChildNull,
}

/// Classification of a schema column's multivector shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultivectorColumnKind {
    /// Supported `List<FixedSizeList<T, D>>` multivector column (`D > 0`).
    SupportedList {
        item_field: FieldRef,
        elem_type: DataType,
        dim: usize,
    },
    /// Explicitly unsupported `LargeList<FixedSizeList<T, D>>` column (must fail closed).
    UnsupportedLargeList,
    /// Not a multivector column (single vector or scalar).
    NotMultivector,
}

impl MultivectorColumnKind {
    /// Returns `true` for any multivector column (`List<FixedSizeList>` or
    /// unsupported `LargeList<FixedSizeList>`), allowing flat-FSL optimizers
    /// to guard both shapes.
    pub fn is_multivector(&self) -> bool {
        !matches!(self, Self::NotMultivector)
    }
}

/// Result of validating a flattened multivector query payload before dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultivectorQueryValidation {
    /// Query is valid and every token has a non-zero norm under `Cosine` (or
    /// any finite norm under non-`Cosine` metrics).
    Valid,
    /// Query is syntactically valid and finite, but under `Cosine` at least one
    /// query token has zero L2 norm, so cosine MaxSim deterministically yields
    /// zero finite matches.
    ZeroNormCosine,
}

fn classify_multivector_data_type(dt: &DataType) -> MultivectorColumnKind {
    match dt {
        DataType::List(item) => match item.data_type() {
            DataType::FixedSizeList(elem, dim) if *dim > 0 => {
                MultivectorColumnKind::SupportedList {
                    item_field: Arc::clone(item),
                    elem_type: elem.data_type().clone(),
                    dim: *dim as usize,
                }
            }
            _ => MultivectorColumnKind::NotMultivector,
        },
        DataType::LargeList(item) => match item.data_type() {
            DataType::FixedSizeList(_, _) => MultivectorColumnKind::UnsupportedLargeList,
            _ => MultivectorColumnKind::NotMultivector,
        },
        _ => MultivectorColumnKind::NotMultivector,
    }
}

/// Inspect `column` (top-level or nested struct path) in `schema` and classify
/// whether it is a supported `List<FixedSizeList>`, an unsupported
/// `LargeList<FixedSizeList>`, or not a multivector column.
pub fn classify_multivector_column(schema: &ArrowSchema, column: &str) -> MultivectorColumnKind {
    resolve_field_in_schema(schema, column)
        .map(|field| classify_multivector_data_type(field.data_type()))
        .unwrap_or(MultivectorColumnKind::NotMultivector)
}

/// Validate that `distance_type` is supported for multivector element type
/// `element_type` (rejecting `Int8` explicitly before delegating to
/// [`crate::index::vector::utils::validate_distance_type_for`]).
pub(in crate::dataset::mem_wal) fn validate_multivector_distance_type(
    distance_type: DistanceType,
    element_type: &DataType,
) -> Result<()> {
    if element_type == &DataType::Int8 {
        return Err(Error::invalid_input(
            "Multivector distance does not support Int8 vectors".to_string(),
        ));
    }
    crate::index::vector::utils::validate_distance_type_for(distance_type, element_type)
}

fn validate_float_query_tokens<T: ArrowPrimitiveType>(
    values: &PrimitiveArray<T>,
    dim: usize,
    distance_type: DistanceType,
    to_f64: fn(T::Native) -> f64,
) -> Result<MultivectorQueryValidation> {
    let data = values.values();
    let mut any_zero_norm = false;
    for token in data.chunks_exact(dim) {
        let mut norm_sq = 0.0f64;
        for &v in token {
            let f = to_f64(v);
            if !f.is_finite() {
                return Err(Error::invalid_input(format!(
                    "multivector query contains non-finite (NaN/Inf) {} values",
                    T::DATA_TYPE
                )));
            }
            norm_sq += f * f;
        }
        if distance_type == DistanceType::Cosine && norm_sq == 0.0 {
            any_zero_norm = true;
        }
    }
    Ok(if any_zero_norm {
        MultivectorQueryValidation::ZeroNormCosine
    } else {
        MultivectorQueryValidation::Valid
    })
}

/// Validate a flattened multivector query array (`M * dim` primitive values)
/// against `dim` and `distance_type`.
///
/// Validates metric compatibility (`validate_multivector_distance_type`),
/// rejects empty/misaligned/null/non-finite queries across all tokens before
/// checking zero-norm `Cosine` tokens, and accumulates float token norms in
/// `f64` so tiny finite `Float32` tokens (such as `[1e-30, 0.0]`) remain
/// [`MultivectorQueryValidation::Valid`].
pub fn validate_multivector_query(
    query_values: &dyn Array,
    dim: usize,
    distance_type: DistanceType,
) -> Result<MultivectorQueryValidation> {
    if dim == 0 {
        return Err(Error::invalid_input(
            "multivector query dimension must be > 0".to_string(),
        ));
    }
    let len = query_values.len();
    if len == 0 {
        return Err(Error::invalid_input(
            "multivector query must contain at least one token".to_string(),
        ));
    }
    if !len.is_multiple_of(dim) {
        return Err(Error::invalid_input(format!(
            "multivector query length {len} is not a multiple of vector dimension {dim}"
        )));
    }
    if query_values.null_count() > 0 {
        return Err(Error::invalid_input(
            "multivector query must not contain null components".to_string(),
        ));
    }

    validate_multivector_distance_type(distance_type, query_values.data_type())?;

    match query_values.data_type() {
        DataType::Float16 => validate_float_query_tokens::<Float16Type>(
            query_values.as_primitive::<Float16Type>(),
            dim,
            distance_type,
            |v| v.to_f64(),
        ),
        DataType::Float32 => validate_float_query_tokens::<Float32Type>(
            query_values.as_primitive::<Float32Type>(),
            dim,
            distance_type,
            f64::from,
        ),
        DataType::Float64 => validate_float_query_tokens::<Float64Type>(
            query_values.as_primitive::<Float64Type>(),
            dim,
            distance_type,
            |v| v,
        ),
        DataType::UInt8 => Ok(MultivectorQueryValidation::Valid),
        other => Err(Error::invalid_input(format!(
            "unsupported multivector query element type: {other}"
        ))),
    }
}

fn floating_eligible_mask<T: HnswElement>(
    fsl: &FixedSizeListArray,
    dim: usize,
    distance_type: DistanceType,
) -> Option<BooleanArray> {
    let values = fsl.values().as_primitive::<T>();
    if all_fsl_rows_eligible::<T>(fsl, values, dim, distance_type) {
        return None;
    }
    let mask = BooleanArray::from_iter((0..fsl.len()).map(|row| {
        Some(is_fsl_row_eligible::<T>(
            fsl,
            values,
            dim,
            row,
            distance_type,
        ))
    }));
    (mask.true_count() != fsl.len()).then_some(mask)
}

#[inline]
fn row_has_no_nulls(
    outer_nulls: Option<&NullBuffer>,
    child_nulls: Option<&NullBuffer>,
    row: usize,
    dim: usize,
) -> bool {
    if outer_nulls.is_some_and(|n| !n.is_valid(row)) {
        return false;
    }
    if let Some(nulls) = child_nulls {
        let start = row * dim;
        if !(start..start + dim).all(|i| nulls.is_valid(i)) {
            return false;
        }
    }
    true
}

#[inline]
fn is_f32_strict_cosine_slice_eligible(slice: &[f32]) -> bool {
    let mut norm_sq = 0.0f64;
    for &v in slice {
        if !v.is_finite() {
            return false;
        }
        let f = f64::from(v);
        norm_sq += f * f;
    }
    let norm = norm_sq.sqrt();
    norm > 0.0 && norm.is_finite() && slice.iter().all(|&v| (f64::from(v) / norm).is_finite())
}

#[inline]
fn is_f64_cosine_slice_eligible(slice: &[f64]) -> bool {
    let norm_sq: f64 = slice.iter().map(|&x| x * x).sum();
    if norm_sq.is_finite() {
        norm_sq > 0.0
    } else {
        let l2_norm = norm_sq.sqrt();
        slice
            .iter()
            .fold(true, |acc, &x| acc & (x / l2_norm).is_finite())
    }
}

#[inline]
fn is_f64_cosine_row_with_nulls_eligible(
    data: &[f64],
    child_nulls: &NullBuffer,
    start: usize,
    end: usize,
) -> bool {
    let norm_sq: f64 = (start..end)
        .map(|i| {
            if child_nulls.is_valid(i) {
                let x = data[i];
                x * x
            } else {
                0.0
            }
        })
        .sum();
    if norm_sq.is_finite() {
        norm_sq > 0.0
    } else {
        let l2_norm = norm_sq.sqrt();
        (start..end).fold(true, |acc, i| {
            let x = if child_nulls.is_valid(i) {
                data[i]
            } else {
                0.0
            };
            acc & (x / l2_norm).is_finite()
        })
    }
}

#[inline]
fn is_f64_strict_cosine_slice_eligible(slice: &[f64]) -> bool {
    let mut max_abs = 0.0f64;
    for &v in slice {
        if !v.is_finite() {
            return false;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return false;
    }
    let scaled_sq: f64 = slice
        .iter()
        .map(|&v| {
            let s = v / max_abs;
            s * s
        })
        .sum();
    let norm = max_abs * scaled_sq.sqrt();
    norm > 0.0 && norm.is_finite() && slice.iter().all(|&v| (v / norm).is_finite())
}

fn strict_float_eligible_mask<T: ArrowPrimitiveType>(
    fsl: &FixedSizeListArray,
    dim: usize,
    slice_eligible: impl Fn(&[T::Native]) -> bool,
) -> Option<BooleanArray> {
    let values = fsl.values().as_primitive::<T>();
    let outer_nulls = fsl.nulls().filter(|n| n.null_count() > 0);
    let child_nulls = values.nulls().filter(|n| n.null_count() > 0);
    let data = &values.values()[..fsl.len() * dim];

    if outer_nulls.is_none() && child_nulls.is_none() && data.chunks_exact(dim).all(&slice_eligible)
    {
        return None;
    }

    let mask = BooleanArray::from_iter((0..fsl.len()).map(|row| {
        if !row_has_no_nulls(outer_nulls, child_nulls, row, dim) {
            return Some(false);
        }
        let start = row * dim;
        Some(slice_eligible(&data[start..start + dim]))
    }));
    (mask.true_count() != fsl.len()).then_some(mask)
}

fn f64_native_cosine_eligible_mask(fsl: &FixedSizeListArray, dim: usize) -> Option<BooleanArray> {
    let values = fsl.values().as_primitive::<Float64Type>();
    let outer_nulls = fsl.nulls().filter(|n| n.null_count() > 0);
    let child_nulls = values.nulls().filter(|n| n.null_count() > 0);
    let data = &values.values()[..fsl.len() * dim];

    if outer_nulls.is_none()
        && child_nulls.is_none()
        && data.chunks_exact(dim).all(is_f64_cosine_slice_eligible)
    {
        return None;
    }

    let mask = BooleanArray::from_iter((0..fsl.len()).map(|row| {
        if outer_nulls.is_some_and(|n| !n.is_valid(row)) {
            return Some(false);
        }
        let start = row * dim;
        let end = start + dim;
        let ok = match child_nulls {
            None => is_f64_cosine_slice_eligible(&data[start..end]),
            Some(nulls) => is_f64_cosine_row_with_nulls_eligible(data, nulls, start, end),
        };
        Some(ok)
    }));
    (mask.true_count() != fsl.len()).then_some(mask)
}

fn int_eligible_mask<T: ArrowPrimitiveType>(
    fsl: &FixedSizeListArray,
    dim: usize,
    distance_type: DistanceType,
    policy: ChildNullPolicy,
) -> Option<BooleanArray>
where
    T::Native: Copy + Default + PartialEq,
{
    let values = fsl.values().as_primitive::<T>();
    let zero = T::Native::default();
    let outer_nulls = fsl.nulls().filter(|n| n.null_count() > 0);
    let child_nulls = values.nulls().filter(|n| n.null_count() > 0);
    let data = &values.values()[..fsl.len() * dim];

    if outer_nulls.is_none() && child_nulls.is_none() {
        if distance_type != DistanceType::Cosine {
            return None;
        }
        if data
            .chunks_exact(dim)
            .all(|row| row.iter().any(|&x| x != zero))
        {
            return None;
        }
    }

    let mask = BooleanArray::from_iter((0..fsl.len()).map(|row| {
        if outer_nulls.is_some_and(|n| !n.is_valid(row)) {
            return Some(false);
        }
        let start = row * dim;
        let end = start + dim;
        let ok = match (distance_type, policy, child_nulls) {
            (DistanceType::Cosine, ChildNullPolicy::CosineZeroFill, Some(nulls)) => {
                // Null elements count as zero in `lance-linalg::distance::arrow::vector_values`;
                // ignore non-zero backing bytes under null slots.
                (start..end).any(|i| nulls.is_valid(i) && data[i] != zero)
            }
            (DistanceType::Cosine, ChildNullPolicy::RejectAnyChildNull, Some(nulls)) => {
                (start..end).all(|i| nulls.is_valid(i))
                    && data[start..end].iter().any(|&x| x != zero)
            }
            (DistanceType::Cosine, _, None) => data[start..end].iter().any(|&x| x != zero),
            (_, _, Some(nulls)) => (start..end).all(|i| nulls.is_valid(i)),
            (_, _, None) => true,
        };
        Some(ok)
    }));
    (mask.true_count() != fsl.len()).then_some(mask)
}

fn eligible_fsl_mask_with_policy(
    fsl: &FixedSizeListArray,
    distance_type: DistanceType,
    policy: ChildNullPolicy,
) -> Result<Option<BooleanArray>> {
    if fsl.is_empty() {
        return Ok(None);
    }
    let dim = fsl.value_length() as usize;
    if dim == 0 {
        return Ok(Some(BooleanArray::new(
            BooleanBuffer::new_unset(fsl.len()),
            None,
        )));
    }

    match (fsl.value_type(), policy) {
        (DataType::Float16, ChildNullPolicy::CosineZeroFill) => Ok(floating_eligible_mask::<
            Float16Type,
        >(
            fsl, dim, distance_type
        )),
        (DataType::Float16, ChildNullPolicy::RejectAnyChildNull) => {
            Ok(strict_float_eligible_mask::<Float16Type>(fsl, dim, |row| {
                Float16Type::row_eligible(row, distance_type)
            }))
        }
        (DataType::Float32, ChildNullPolicy::CosineZeroFill) => Ok(floating_eligible_mask::<
            Float32Type,
        >(
            fsl, dim, distance_type
        )),
        (DataType::Float32, ChildNullPolicy::RejectAnyChildNull) => {
            if distance_type == DistanceType::Cosine {
                Ok(strict_float_eligible_mask::<Float32Type>(
                    fsl,
                    dim,
                    is_f32_strict_cosine_slice_eligible,
                ))
            } else {
                Ok(strict_float_eligible_mask::<Float32Type>(
                    fsl,
                    dim,
                    Float32Type::all_finite,
                ))
            }
        }
        (DataType::Float64, ChildNullPolicy::CosineZeroFill)
            if distance_type == DistanceType::Cosine =>
        {
            Ok(f64_native_cosine_eligible_mask(fsl, dim))
        }
        (DataType::Float64, ChildNullPolicy::RejectAnyChildNull)
            if distance_type == DistanceType::Cosine =>
        {
            Ok(strict_float_eligible_mask::<Float64Type>(
                fsl,
                dim,
                is_f64_strict_cosine_slice_eligible,
            ))
        }
        (DataType::Float64, _) => {
            let values = fsl.values().as_primitive::<Float64Type>();
            if fsl.null_count() == 0
                && values.null_count() == 0
                && values.values()[..fsl.len() * dim]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return Ok(None);
            }
            let mask = lance_index::vector::utils::is_finite(fsl);
            Ok((mask.true_count() != fsl.len()).then_some(mask))
        }
        (DataType::UInt8, policy) => Ok(int_eligible_mask::<UInt8Type>(
            fsl,
            dim,
            distance_type,
            policy,
        )),
        (DataType::Int8, policy) => Ok(int_eligible_mask::<Int8Type>(
            fsl,
            dim,
            distance_type,
            policy,
        )),
        (_, ChildNullPolicy::CosineZeroFill) => Ok(None),
        (other, ChildNullPolicy::RejectAnyChildNull) => Err(Error::invalid_input(format!(
            "unsupported FixedSizeList element type for multivector eligibility: {other}"
        ))),
    }
}

/// Compute a row-eligibility mask for a `FixedSizeListArray` under `distance_type`,
/// returning `Ok(None)` when every row in `fsl` is eligible (zero-copy fast path)
/// and `Ok(Some(mask))` when one or more rows must be excluded.
///
/// Matches `IvfTransformer::with_sq` and `coverage_gaps`:
/// - `Cosine`: null elements count as zero (ignoring non-zero/NaN backing bytes)
///   and normalized values must be finite (non-zero norm, no `NaN`/`±inf`).
/// - Other metrics (`L2`, `Dot`, `Hamming`): outer and child slots must be valid
///   and all floating-point components must be finite.
pub fn eligible_fsl_mask(
    fsl: &FixedSizeListArray,
    distance_type: DistanceType,
) -> Result<Option<BooleanArray>> {
    eligible_fsl_mask_with_policy(fsl, distance_type, ChildNullPolicy::CosineZeroFill)
}

/// Resolve `column` (top-level literal name, backtick-quoted name, or nested
/// struct path) in `schema`, returning both the matched `FieldRef` and its
/// canonical minimally escaped path (matching `GenerationRead`'s keys while
/// preserving literal dotted column names).
pub(super) fn resolve_field_with_canonical_path(
    schema: &arrow_schema::Schema,
    column: &str,
) -> Option<(arrow_schema::FieldRef, String)> {
    if let Ok(field) = schema.field_with_name(column) {
        let canonical = lance_core::datatypes::format_field_path_minimal(&[field.name().as_str()]);
        return Some((Arc::new(field.clone()), canonical));
    }
    let parts = lance_core::datatypes::parse_field_path(column).ok()?;
    let (first, rest) = parts.split_first()?;
    let mut current = Arc::new(schema.field_with_name(first).ok()?.clone());
    for part in rest {
        let arrow_schema::DataType::Struct(children) = current.data_type() else {
            return None;
        };
        current = children.iter().find(|f| f.name() == part)?.clone();
    }
    let segs: Vec<&str> = parts.iter().map(String::as_str).collect();
    let canonical = lance_core::datatypes::format_field_path_minimal(&segs);
    Some((current, canonical))
}

/// Resolve `column` (top-level or nested struct path) in `schema` and return its
/// `FieldRef`, or `None` if absent.
pub(in crate::dataset::mem_wal) fn resolve_field_in_schema(
    schema: &arrow_schema::Schema,
    column: &str,
) -> Option<arrow_schema::FieldRef> {
    resolve_field_with_canonical_path(schema, column).map(|(field, _)| field)
}

/// Choose a collision-free temporary scoring column name not present in any
/// schema in `schemas`.
pub fn allocate_scoring_column_name(schemas: &[&ArrowSchema]) -> String {
    const BASE: &str = "__lance_memwal_eligible_multivec";
    if schemas.iter().all(|s| s.column_with_name(BASE).is_none()) {
        return BASE.to_string();
    }
    let mut suffix = 1usize;
    loop {
        let candidate = format!("{BASE}_{suffix}");
        if schemas
            .iter()
            .all(|s| s.column_with_name(&candidate).is_none())
        {
            return candidate;
        }
        suffix += 1;
    }
}

/// Gather specific token rows from a `FixedSizeList<Primitive, D>` array
/// directly into an exact-sized `FixedSizeListArray` without expanding
/// `indices` into an uncharged `4 * tokens * dim` byte primitive-index buffer.
pub fn gather_fsl_tokens(fsl: &FixedSizeListArray, indices: &[u32]) -> Result<ArrayRef> {
    let item_field = match fsl.data_type() {
        DataType::FixedSizeList(field, _) => Arc::clone(field),
        other => {
            return Err(Error::invalid_input(format!(
                "expected FixedSizeList, got {other}"
            )));
        }
    };
    let dim = usize::try_from(fsl.value_length()).map_err(|_| {
        Error::invalid_input(format!(
            "invalid FixedSizeList width {}",
            fsl.value_length()
        ))
    })?;
    if indices.is_empty() {
        return Ok(arrow_array::new_empty_array(fsl.data_type()));
    }
    let fsl_len = fsl.len();
    for &idx in indices {
        if (idx as usize) >= fsl_len {
            return Err(Error::invalid_input(format!(
                "gather_fsl_tokens index {idx} out of bounds for length {fsl_len}"
            )));
        }
    }

    let fsl_nulls = fsl
        .nulls()
        .filter(|n| n.null_count() > 0)
        .and_then(|nulls| {
            let mut builder = BooleanBufferBuilder::new(indices.len());
            let mut any_null = false;
            for &idx in indices {
                let valid = nulls.is_valid(idx as usize);
                any_null |= !valid;
                builder.append(valid);
            }
            any_null.then(|| NullBuffer::new(builder.finish()))
        });

    fn copy_prim<T: ArrowPrimitiveType>(
        fsl: &FixedSizeListArray,
        indices: &[u32],
        dim: usize,
    ) -> ArrayRef {
        let src = fsl.values().as_primitive::<T>();
        let src_vals = src.values();
        let total = indices.len().saturating_mul(dim);
        let mut out_vals: Vec<T::Native> = Vec::with_capacity(total);
        for &idx in indices {
            let base = (idx as usize) * dim;
            out_vals.extend_from_slice(&src_vals[base..base + dim]);
        }
        let out_nulls = src
            .nulls()
            .filter(|n| n.null_count() > 0)
            .and_then(|nulls| {
                let mut builder = BooleanBufferBuilder::new(total);
                let mut any_null = false;
                for &idx in indices {
                    let base = (idx as usize) * dim;
                    for pos in base..base + dim {
                        let valid = nulls.is_valid(pos);
                        any_null |= !valid;
                        builder.append(valid);
                    }
                }
                any_null.then(|| NullBuffer::new(builder.finish()))
            });
        Arc::new(PrimitiveArray::<T>::new(
            ScalarBuffer::from(out_vals),
            out_nulls,
        ))
    }

    let gathered_values: ArrayRef = match fsl.values().data_type() {
        DataType::Float32 => copy_prim::<Float32Type>(fsl, indices, dim),
        DataType::Float16 => copy_prim::<Float16Type>(fsl, indices, dim),
        DataType::Float64 => copy_prim::<Float64Type>(fsl, indices, dim),
        DataType::UInt8 => copy_prim::<UInt8Type>(fsl, indices, dim),
        DataType::Int8 => copy_prim::<Int8Type>(fsl, indices, dim),
        _ => {
            let idx_arr = arrow_array::UInt32Array::from(indices.to_vec());
            return arrow_select::take::take(fsl, &idx_arr, None).map_err(Error::from);
        }
    };

    let out = FixedSizeListArray::try_new(item_field, dim as i32, gathered_values, fsl_nulls)?;
    Ok(Arc::new(out))
}

fn empty_multivector_list(item_field: FieldRef, fsl_type: &DataType) -> ListArray {
    ListArray::new(
        item_field,
        OffsetBuffer::new_empty(),
        arrow_array::new_empty_array(fsl_type),
        None,
    )
}

fn filter_multivector_list_with_policy(
    list: &ListArray,
    parent_nulls: Option<&NullBuffer>,
    distance_type: DistanceType,
    policy: ChildNullPolicy,
) -> DataFusionResult<(ListArray, Option<BooleanArray>)> {
    let MultivectorColumnKind::SupportedList { item_field, .. } =
        classify_multivector_data_type(list.data_type())
    else {
        return Err(DataFusionError::Execution(format!(
            "expected List<FixedSizeList<T, D>> with D > 0 for multivector filtering, got {}",
            list.data_type()
        )));
    };

    let backing_fsl = list.values().as_fixed_size_list();
    let backing_has_nulls = backing_fsl.null_count() > 0 || backing_fsl.values().null_count() > 0;

    if list.is_empty() {
        return if policy == ChildNullPolicy::RejectAnyChildNull && backing_has_nulls {
            Ok((
                empty_multivector_list(item_field, backing_fsl.data_type()),
                None,
            ))
        } else {
            Ok((list.clone(), None))
        };
    }

    let combined_nulls = NullBuffer::union(parent_nulls, list.nulls());
    let offsets = list.value_offsets();
    let start_tok = offsets[0] as usize;
    let end_tok = offsets[list.len()] as usize;
    if start_tok == end_tok {
        return Ok((
            empty_multivector_list(item_field, backing_fsl.data_type()),
            Some(BooleanArray::new(
                BooleanBuffer::new_unset(list.len()),
                None,
            )),
        ));
    }

    let flat_tokens = list.values().slice(start_tok, end_tok - start_tok);
    let fsl = flat_tokens.as_fixed_size_list();
    let token_mask = eligible_fsl_mask_with_policy(fsl, distance_type, policy)
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

    // Fast path: all outer rows valid, every document non-empty, and all active
    // tokens eligible. Under strict policy, also require zero nulls anywhere in
    // the backing child buffer (including inactive sliced prefix/suffix) so
    // downstream distance kernels borrow without allocating a zero-filled copy.
    if token_mask.is_none()
        && combined_nulls.as_ref().is_none_or(|n| n.null_count() == 0)
        && offsets.windows(2).all(|w| w[0] < w[1])
        && (policy != ChildNullPolicy::RejectAnyChildNull || !backing_has_nulls)
    {
        return Ok((list.clone(), None));
    }

    let (doc_keep, kept_token_indices, new_offsets) = collect_eligible_multivector_indices(
        offsets,
        start_tok,
        end_tok,
        combined_nulls.as_ref(),
        token_mask.as_ref(),
    )?;

    let row_mask = (!doc_keep.iter().all(|&k| k)).then(|| BooleanArray::from(doc_keep));
    if kept_token_indices.is_empty() {
        return Ok((
            empty_multivector_list(item_field, fsl.data_type()),
            row_mask,
        ));
    }

    let filtered_tokens = gather_fsl_tokens(fsl, &kept_token_indices)
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
    let eligible_list = ListArray::new(
        item_field,
        OffsetBuffer::new(new_offsets.into()),
        filtered_tokens,
        None,
    );
    Ok((eligible_list, row_mask))
}

/// Filter ineligible tokens from a multivector `List<FixedSizeList>` array
/// under strict per-token eligibility (`RejectAnyChildNull`), dropping null
/// lists, null ancestor structs, empty lists, and documents whose every token
/// is ineligible.
///
/// Returns `(filtered_list_for_surviving_rows, row_keep_mask_if_any_dropped)`.
/// Guarantees the returned `ListArray` has zero outer or child nulls anywhere
/// in its backing buffers.
pub fn filter_multivector_list(
    list: &ListArray,
    parent_nulls: Option<&NullBuffer>,
    distance_type: DistanceType,
) -> DataFusionResult<(ListArray, Option<BooleanArray>)> {
    filter_multivector_list_with_policy(
        list,
        parent_nulls,
        distance_type,
        ChildNullPolicy::RejectAnyChildNull,
    )
}

fn extract_multivector_list_column_with_rowid_policy(
    batch: &RecordBatch,
    column: &str,
    include_rowid_nulls: bool,
) -> DataFusionResult<(ListArray, Option<NullBuffer>)> {
    let (arr, parent_nulls) = if include_rowid_nulls {
        resolve_vector_with_parent_nulls(batch, column)?
    } else {
        resolve_column_with_struct_nulls(batch, column)?
    };
    let list = arr.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "column `{column}` is not a ListArray (got {})",
            arr.data_type()
        ))
    })?;
    Ok((list.clone(), parent_nulls))
}

/// Extract the `ListArray` and combined ancestor-struct null bitmap for
/// `column` (top-level or nested struct path) from `batch`.
///
/// Unions ancestor `StructArray` nulls only (does NOT union `_rowid` nulls, so
/// WAL rows carrying `NULL` `_rowid` are preserved).
pub fn extract_multivector_list_column(
    batch: &RecordBatch,
    column: &str,
) -> DataFusionResult<(ListArray, Option<NullBuffer>)> {
    extract_multivector_list_column_with_rowid_policy(batch, column, false)
}

fn filter_multivector_batch_with_policy(
    batch: &RecordBatch,
    column: &str,
    distance_type: DistanceType,
    scoring_column: Option<&str>,
    include_rowid_nulls: bool,
    policy: ChildNullPolicy,
) -> DataFusionResult<RecordBatch> {
    let (list, parent_nulls) =
        extract_multivector_list_column_with_rowid_policy(batch, column, include_rowid_nulls)?;
    let MultivectorColumnKind::SupportedList { item_field, .. } =
        classify_multivector_data_type(list.data_type())
    else {
        return Err(DataFusionError::Execution(format!(
            "column `{column}` is not List<FixedSizeList<T, D>> with D > 0, got {}",
            list.data_type()
        )));
    };

    if batch.num_rows() == 0 {
        return match scoring_column {
            None => {
                let col_idx = batch.schema().index_of(column).map_err(|e| {
                    DataFusionError::Execution(format!(
                        "in-place multivector eligibility requires top-level column `{column}`: {e}"
                    ))
                })?;
                let backing_fsl = list.values().as_fixed_size_list();
                let backing_has_nulls =
                    backing_fsl.null_count() > 0 || backing_fsl.values().null_count() > 0;
                if policy == ChildNullPolicy::RejectAnyChildNull && backing_has_nulls {
                    let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
                    cols[col_idx] =
                        Arc::new(empty_multivector_list(item_field, backing_fsl.data_type()));
                    RecordBatch::try_new(batch.schema(), cols)
                        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
                } else {
                    Ok(batch.clone())
                }
            }
            Some(scoring_col) => {
                let out_schema = Arc::new(
                    batch
                        .schema()
                        .as_ref()
                        .clone()
                        .try_with_column(Field::new(scoring_col, DataType::List(item_field), true))
                        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?,
                );
                Ok(RecordBatch::new_empty(out_schema))
            }
        };
    }

    let (filtered_list, row_mask) =
        filter_multivector_list_with_policy(&list, parent_nulls.as_ref(), distance_type, policy)?;

    let filtered_batch = match &row_mask {
        Some(mask) => arrow::compute::filter_record_batch(batch, mask)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?,
        None => batch.clone(),
    };

    match scoring_column {
        Some(scoring_col) => filtered_batch
            .try_with_column(
                Field::new(scoring_col, DataType::List(item_field), true),
                Arc::new(filtered_list),
            )
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None)),
        None => {
            let col_idx = filtered_batch.schema().index_of(column).map_err(|e| {
                DataFusionError::Execution(format!(
                    "in-place multivector eligibility requires top-level column `{column}`: {e}"
                ))
            })?;
            let mut cols: Vec<ArrayRef> = filtered_batch.columns().to_vec();
            cols[col_idx] = Arc::new(filtered_list);
            RecordBatch::try_new(filtered_batch.schema(), cols)
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
        }
    }
}

/// Apply strict per-token multivector eligibility filtering to a `RecordBatch`.
///
/// - `scoring_column = Some(name)`: preserves the original stored `column`
///   untouched and appends temporary top-level column `name` with eligible
///   tokens (preserving schema metadata).
/// - `scoring_column = None`: replaces top-level `column` in place.
///
/// Unions ancestor `StructArray` nulls only (preserving WAL rows with `NULL`
/// `_rowid`).
pub fn filter_multivector_batch(
    batch: &RecordBatch,
    column: &str,
    distance_type: DistanceType,
    scoring_column: Option<&str>,
) -> DataFusionResult<RecordBatch> {
    filter_multivector_batch_with_policy(
        batch,
        column,
        distance_type,
        scoring_column,
        false,
        ChildNullPolicy::RejectAnyChildNull,
    )
}

/// Wrap every `KNNVectorDistanceExec` inside a base or SSTable subplan so flat
/// KNN and exact refinement exclude ineligible vectors (and, for multivector
/// `List<FixedSizeList>` columns, ineligible individual tokens matching IVF's
/// `Flatten` + `NormalizeTransformer` + `KeepFiniteVectors` pipeline) and
/// non-finite distances before flat `SortExec(fetch=k)` top-k selection, while
/// leaving unrefined `ANNIvfSubIndexExec` plans (and their selective-prefilter
/// `+inf` placeholder distances) untouched.
pub(super) fn wrap_knn_vector_distance_exec(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    use datafusion::common::tree_node::{Transformed, TreeNode};
    use datafusion::physical_plan::replace_children_if_necessary;

    use crate::io::exec::{KNNVectorDistanceExec, knn::KnnBatchParams};

    plan.transform_up(|node| {
        let Some(knn_exec) =
            (node.as_ref() as &dyn std::any::Any).downcast_ref::<KNNVectorDistanceExec>()
        else {
            return Ok(Transformed::no(node));
        };

        let multivector_item =
            match classify_multivector_column(knn_exec.input.schema().as_ref(), &knn_exec.column) {
                MultivectorColumnKind::SupportedList { item_field, .. } => Some(item_field),
                _ => None,
            };

        if let Some(item_field) = multivector_item {
            let scoring_col = allocate_scoring_column_name(&[
                knn_exec.input.schema().as_ref(),
                knn_exec.schema().as_ref(),
            ]);
            let mode = EligibilityMode::Multivector {
                scoring_column: Some(scoring_col.clone()),
                item_field,
            };
            let filtered_input: Arc<dyn ExecutionPlan> =
                Arc::new(MemWalEligibleVectorsExec::try_new_internal(
                    knn_exec.input.clone(),
                    knn_exec.column.clone(),
                    knn_exec.distance_type,
                    mode,
                    true,
                    ChildNullPolicy::CosineZeroFill,
                )?);
            let updated_knn: Arc<dyn ExecutionPlan> = Arc::new(
                KNNVectorDistanceExec::try_new_batch(
                    filtered_input,
                    &scoring_col,
                    knn_exec.query.clone(),
                    KnnBatchParams {
                        is_batch: knn_exec.is_batch,
                        query_count: knn_exec.query_count,
                        k: knn_exec.k,
                        lower_bound: knn_exec.lower_bound,
                        upper_bound: knn_exec.upper_bound,
                        distance_type: knn_exec.distance_type,
                        retain_vector: false,
                    },
                )
                .map_err(|e| DataFusionError::External(Box::new(e)))?,
            );
            let finite_exec =
                MemWalFiniteDistanceExec::new_projected(updated_knn, knn_exec.schema());
            Ok(Transformed::yes(Arc::new(finite_exec)))
        } else {
            let filtered_input: Arc<dyn ExecutionPlan> =
                Arc::new(MemWalEligibleVectorsExec::try_new_internal(
                    knn_exec.input.clone(),
                    knn_exec.column.clone(),
                    knn_exec.distance_type,
                    EligibilityMode::SingleVector,
                    true,
                    ChildNullPolicy::CosineZeroFill,
                )?);
            let updated_knn = replace_children_if_necessary(node, vec![filtered_input])?;
            Ok(Transformed::yes(Arc::new(MemWalFiniteDistanceExec::new(
                updated_knn,
            ))))
        }
    })
    .map(|transformed| transformed.data)
    .map_err(Error::from)
}

#[derive(Clone, Debug)]
enum EligibilityMode {
    SingleVector,
    Multivector {
        scoring_column: Option<String>,
        item_field: FieldRef,
    },
}

/// DataFusion `ExecutionPlan` that filters ineligible vectors or multivector
/// tokens before flat KNN or exact refinement.
#[derive(Debug, Clone)]
pub struct MemWalEligibleVectorsExec {
    input: Arc<dyn ExecutionPlan>,
    column: String,
    distance_type: DistanceType,
    mode: EligibilityMode,
    include_rowid_nulls: bool,
    child_null_policy: ChildNullPolicy,
    output_schema: SchemaRef,
    properties: Arc<datafusion::physical_plan::PlanProperties>,
}

impl MemWalEligibleVectorsExec {
    fn try_new_internal(
        input: Arc<dyn ExecutionPlan>,
        column: String,
        distance_type: DistanceType,
        mode: EligibilityMode,
        include_rowid_nulls: bool,
        child_null_policy: ChildNullPolicy,
    ) -> DataFusionResult<Self> {
        use datafusion::physical_expr::EquivalenceProperties;
        use datafusion::physical_plan::Partitioning;

        let input_schema = input.schema();
        let (output_schema, properties) = match &mode {
            EligibilityMode::SingleVector => (input_schema, input.properties().clone()),
            EligibilityMode::Multivector {
                scoring_column: None,
                ..
            } => {
                if input_schema.column_with_name(&column).is_none() {
                    return Err(DataFusionError::Plan(format!(
                        "MemWalEligibleVectorsExec: nested column `{column}` requires a scoring_column"
                    )));
                }
                // In-place token filtering mutates values in `column`, invalidating
                // orderings, equivalence classes, constants, and value-dependent
                // partitioning (Hash / Range) inherited from the input plan.
                let mut props = input
                    .properties()
                    .as_ref()
                    .clone()
                    .with_eq_properties(EquivalenceProperties::new(input_schema.clone()));
                if matches!(
                    props.partitioning,
                    Partitioning::Hash(_, _) | Partitioning::Range(_)
                ) {
                    let num_partitions = props.partitioning.partition_count();
                    props =
                        props.with_partitioning(Partitioning::UnknownPartitioning(num_partitions));
                }
                (input_schema, Arc::new(props))
            }
            EligibilityMode::Multivector {
                scoring_column: Some(scoring_col),
                item_field,
            } => {
                if input_schema.column_with_name(scoring_col).is_some() {
                    return Err(DataFusionError::Plan(format!(
                        "MemWalEligibleVectorsExec: scoring_column `{scoring_col}` already exists in input schema"
                    )));
                }
                let schema = Arc::new(
                    input_schema
                        .as_ref()
                        .clone()
                        .try_with_column(Field::new(
                            scoring_col,
                            DataType::List(item_field.clone()),
                            true,
                        ))
                        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?,
                );
                let props = Arc::new(
                    input
                        .properties()
                        .as_ref()
                        .clone()
                        .with_eq_properties(EquivalenceProperties::new(schema.clone())),
                );
                (schema, props)
            }
        };

        Ok(Self {
            input,
            column,
            distance_type,
            mode,
            include_rowid_nulls,
            child_null_policy,
            output_schema,
            properties,
        })
    }

    /// Construct a strict multivector token-eligibility plan (`RejectAnyChildNull`,
    /// struct parent nulls only, preserving WAL rows with `NULL` `_rowid`).
    ///
    /// Fails closed with `DataFusionError::NotImplemented` on unsupported
    /// `LargeList<FixedSizeList>` columns and `DataFusionError::Plan` on missing,
    /// non-multivector, duplicate `scoring_column`, or nested in-place columns.
    pub fn try_new_multivector(
        input: Arc<dyn ExecutionPlan>,
        column: String,
        distance_type: DistanceType,
        scoring_column: Option<String>,
    ) -> DataFusionResult<Self> {
        let input_schema = input.schema();
        let field = resolve_field_in_schema(input_schema.as_ref(), &column).ok_or_else(|| {
            DataFusionError::Plan(format!(
                "MemWalEligibleVectorsExec: column `{column}` not found in input schema"
            ))
        })?;
        let item_field = match classify_multivector_data_type(field.data_type()) {
            MultivectorColumnKind::SupportedList { item_field, .. } => item_field,
            MultivectorColumnKind::UnsupportedLargeList => {
                return Err(DataFusionError::NotImplemented(format!(
                    "MemWalEligibleVectorsExec: LargeList multivector column `{column}` is unsupported"
                )));
            }
            MultivectorColumnKind::NotMultivector => {
                return Err(DataFusionError::Plan(format!(
                    "MemWalEligibleVectorsExec: column `{column}` is not List<FixedSizeList>, got {}",
                    field.data_type()
                )));
            }
        };

        Self::try_new_internal(
            input,
            column,
            distance_type,
            EligibilityMode::Multivector {
                scoring_column,
                item_field,
            },
            false,
            ChildNullPolicy::RejectAnyChildNull,
        )
    }

    /// Returns `true` iff this node was constructed as a strict multivector
    /// eligibility plan via [`Self::try_new_multivector`] (distinguishing it
    /// from native MemWAL single-vector and native MemWAL multivector nodes
    /// for remote plan codecs and optimizers).
    pub fn is_strict_multivector(&self) -> bool {
        matches!(self.mode, EligibilityMode::Multivector { .. })
            && self.child_null_policy == ChildNullPolicy::RejectAnyChildNull
            && !self.include_rowid_nulls
    }

    /// Target vector or multivector column name (top-level or nested path).
    pub fn column(&self) -> &str {
        &self.column
    }

    /// Distance metric governing eligibility checks.
    pub fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    /// Optional temporary scoring column name (`None` for in-place filtering or
    /// single-vector filtering).
    pub fn scoring_column(&self) -> Option<&str> {
        match &self.mode {
            EligibilityMode::SingleVector => None,
            EligibilityMode::Multivector { scoring_column, .. } => scoring_column.as_deref(),
        }
    }

    fn filter_batch(
        batch: RecordBatch,
        column: &str,
        distance_type: DistanceType,
        mode: &EligibilityMode,
        include_rowid_nulls: bool,
        child_null_policy: ChildNullPolicy,
        output_schema: &SchemaRef,
    ) -> DataFusionResult<RecordBatch> {
        use arrow_array::make_array;

        match mode {
            EligibilityMode::Multivector { scoring_column, .. } => {
                filter_multivector_batch_with_policy(
                    &batch,
                    column,
                    distance_type,
                    scoring_column.as_deref(),
                    include_rowid_nulls,
                    child_null_policy,
                )
            }
            EligibilityMode::SingleVector => {
                if batch.num_rows() == 0 {
                    return if batch.schema() == *output_schema {
                        Ok(batch)
                    } else {
                        Ok(RecordBatch::new_empty(output_schema.clone()))
                    };
                }
                let (vectors, parent_nulls) = if include_rowid_nulls {
                    resolve_vector_with_parent_nulls(&batch, column)?
                } else {
                    resolve_column_with_struct_nulls(&batch, column)?
                };
                if !matches!(vectors.data_type(), DataType::FixedSizeList(_, _)) {
                    return Ok(batch);
                }
                let vectors = if parent_nulls.is_some() {
                    let combined = NullBuffer::union(parent_nulls.as_ref(), vectors.nulls());
                    vectors
                        .into_data()
                        .into_builder()
                        .nulls(combined)
                        .build()
                        .map(make_array)
                        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?
                } else {
                    vectors
                };
                let fsl = vectors.as_fixed_size_list();
                let mask = eligible_fsl_mask_with_policy(fsl, distance_type, child_null_policy)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                match mask {
                    None => Ok(batch),
                    Some(mask) => arrow::compute::filter_record_batch(&batch, &mask)
                        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None)),
                }
            }
        }
    }
}

#[inline]
fn extend_from_word(kept: &mut Vec<u32>, base: u32, mut word: u64) {
    if word == u64::MAX {
        kept.extend(base..base + 64);
    } else {
        while word != 0 {
            kept.push(base + word.trailing_zeros());
            word &= word - 1;
        }
    }
}

#[inline]
fn extend_from_bit_chunks(
    kept: &mut Vec<u32>,
    values: &arrow_buffer::BooleanBuffer,
    start: usize,
    end: usize,
) {
    use arrow_buffer::bit_chunk_iterator::BitChunks;

    let len = end - start;
    let chunks = BitChunks::new(values.values(), values.offset() + start, len);
    let mut base = start as u32;
    for word in chunks.iter() {
        extend_from_word(kept, base, word);
        base += 64;
    }
    extend_from_word(kept, base, chunks.remainder_bits());
}

#[inline]
fn extend_from_nullable_bit_chunks(
    kept: &mut Vec<u32>,
    values: &arrow_buffer::BooleanBuffer,
    validity: &arrow_buffer::NullBuffer,
    start: usize,
    end: usize,
) {
    use arrow_buffer::bit_chunk_iterator::BitChunks;

    let len = end - start;
    let val_chunks = BitChunks::new(values.values(), values.offset() + start, len);
    let null_chunks = BitChunks::new(validity.validity(), validity.offset() + start, len);
    let mut base = start as u32;
    for (val_word, null_word) in val_chunks.iter().zip(null_chunks.iter()) {
        extend_from_word(kept, base, val_word & null_word);
        base += 64;
    }
    extend_from_word(
        kept,
        base,
        val_chunks.remainder_bits() & null_chunks.remainder_bits(),
    );
}

#[inline]
fn push_new_offset(new_offsets: &mut Vec<i32>, len: usize) -> datafusion::error::Result<()> {
    let next_off = i32::try_from(len).map_err(|_| {
        datafusion::error::DataFusionError::Internal(
            "MemWalEligibleVectorsExec multivector token offset overflow".to_string(),
        )
    })?;
    new_offsets.push(next_off);
    Ok(())
}

/// Resolve a top-level or nested struct column in `batch`, unioning ONLY
/// ancestor `StructArray` nulls into the returned parent null bitmap (ignoring
/// `_rowid` nulls so WAL-sourced rows with `NULL` `_rowid` are preserved).
fn resolve_column_with_struct_nulls(
    batch: &RecordBatch,
    column: &str,
) -> DataFusionResult<(ArrayRef, Option<NullBuffer>)> {
    if let Some(col) = batch.column_by_name(column) {
        return Ok((col.clone(), None));
    }

    let parts = lance_core::datatypes::parse_field_path(column).map_err(|e| {
        DataFusionError::Internal(format!(
            "MemWalEligibleVectorsExec failed to parse vector column path '{column}': {e}"
        ))
    })?;
    if parts.is_empty() {
        return Err(DataFusionError::Internal(format!(
            "MemWalEligibleVectorsExec has empty vector column path '{column}'"
        )));
    }
    let mut current = batch.column_by_name(&parts[0]).cloned().ok_or_else(|| {
        DataFusionError::Internal(format!(
            "MemWalEligibleVectorsExec missing root field '{}' for '{column}'",
            parts[0]
        ))
    })?;
    let mut acc_nulls: Option<NullBuffer> = None;
    for part in &parts[1..] {
        let struct_array = current
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MemWalEligibleVectorsExec expected struct parent of '{part}' in '{column}'"
                ))
            })?;
        acc_nulls = NullBuffer::union(acc_nulls.as_ref(), struct_array.nulls());
        current = struct_array.column_by_name(part).cloned().ok_or_else(|| {
            DataFusionError::Internal(format!(
                "MemWalEligibleVectorsExec missing nested field '{part}' in '{column}'"
            ))
        })?;
    }
    Ok((current, acc_nulls))
}

/// Resolve a top-level or nested struct vector column in `batch`, unioning any
/// `_rowid` and ancestor struct nulls into the returned parent null bitmap.
pub(in crate::dataset::mem_wal) fn resolve_vector_with_parent_nulls(
    batch: &RecordBatch,
    column: &str,
) -> DataFusionResult<(ArrayRef, Option<NullBuffer>)> {
    let rowid_nulls = batch
        .column_by_name(lance_core::ROW_ID)
        .and_then(|rowids| rowids.nulls().cloned());
    let (current, struct_nulls) = resolve_column_with_struct_nulls(batch, column)?;
    let combined = NullBuffer::union(rowid_nulls.as_ref(), struct_nulls.as_ref());
    Ok((current, combined))
}

pub(in crate::dataset::mem_wal) fn collect_eligible_multivector_indices(
    offsets: &[i32],
    start_tok: usize,
    end_tok: usize,
    combined_nulls: Option<&arrow_buffer::NullBuffer>,
    token_mask: Option<&BooleanArray>,
) -> datafusion::error::Result<(Vec<bool>, Vec<u32>, Vec<i32>)> {
    use arrow_array::Array;

    let num_docs = offsets.len().saturating_sub(1);
    let mut doc_keep = Vec::with_capacity(num_docs);
    let mut kept_token_indices = Vec::with_capacity(end_tok - start_tok);
    let mut new_offsets = Vec::with_capacity(num_docs + 1);
    new_offsets.push(0i32);

    let effective_nulls = combined_nulls.filter(|n| n.null_count() > 0);

    macro_rules! for_each_row {
        ($nulls:expr, $on_non_empty:expr) => {
            match $nulls {
                None => {
                    for w in offsets.windows(2) {
                        let row_start = w[0] as usize - start_tok;
                        let row_end = w[1] as usize - start_tok;
                        if row_start == row_end {
                            doc_keep.push(false);
                        } else {
                            $on_non_empty(row_start, row_end)?;
                        }
                    }
                }
                Some(nulls) => {
                    for (row, w) in offsets.windows(2).enumerate() {
                        if nulls.is_null(row) {
                            doc_keep.push(false);
                            continue;
                        }
                        let row_start = w[0] as usize - start_tok;
                        let row_end = w[1] as usize - start_tok;
                        if row_start == row_end {
                            doc_keep.push(false);
                        } else {
                            $on_non_empty(row_start, row_end)?;
                        }
                    }
                }
            }
        };
    }

    match token_mask {
        None => {
            for_each_row!(effective_nulls, |row_start: usize, row_end: usize| {
                kept_token_indices.extend(row_start as u32..row_end as u32);
                doc_keep.push(true);
                push_new_offset(&mut new_offsets, kept_token_indices.len())
            });
        }
        Some(mask) => {
            let values = mask.values();
            match mask.nulls().filter(|n| n.null_count() > 0) {
                None => {
                    for_each_row!(effective_nulls, |row_start: usize, row_end: usize| {
                        let before = kept_token_indices.len();
                        extend_from_bit_chunks(&mut kept_token_indices, values, row_start, row_end);
                        if kept_token_indices.len() == before {
                            doc_keep.push(false);
                            Ok::<(), datafusion::error::DataFusionError>(())
                        } else {
                            doc_keep.push(true);
                            push_new_offset(&mut new_offsets, kept_token_indices.len())
                        }
                    });
                }
                Some(mask_nulls) => {
                    for_each_row!(effective_nulls, |row_start: usize, row_end: usize| {
                        let before = kept_token_indices.len();
                        extend_from_nullable_bit_chunks(
                            &mut kept_token_indices,
                            values,
                            mask_nulls,
                            row_start,
                            row_end,
                        );
                        if kept_token_indices.len() == before {
                            doc_keep.push(false);
                            Ok::<(), datafusion::error::DataFusionError>(())
                        } else {
                            doc_keep.push(true);
                            push_new_offset(&mut new_offsets, kept_token_indices.len())
                        }
                    });
                }
            }
        }
    }

    Ok((doc_keep, kept_token_indices, new_offsets))
}

impl datafusion::physical_plan::DisplayAs for MemWalEligibleVectorsExec {
    fn fmt_as(
        &self,
        _t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match &self.mode {
            EligibilityMode::SingleVector => write!(
                f,
                "MemWalEligibleVectorsExec: column={}, metric={}",
                self.column, self.distance_type
            ),
            EligibilityMode::Multivector { scoring_column, .. } => write!(
                f,
                "MemWalEligibleVectorsExec: column={}, metric={}, scoring_column={scoring_column:?}",
                self.column, self.distance_type
            ),
        }
    }
}

impl ExecutionPlan for MemWalEligibleVectorsExec {
    fn name(&self) -> &str {
        "MemWalEligibleVectorsExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> datafusion::error::Result<
            datafusion::common::tree_node::TreeNodeRecursion,
        >,
    ) -> datafusion::error::Result<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "MemWalEligibleVectorsExec requires exactly one child".to_string(),
            ));
        }
        let child = children.pop().expect("length checked");
        let rebuilt = if self.is_strict_multivector() {
            Self::try_new_multivector(
                child,
                self.column.clone(),
                self.distance_type,
                self.scoring_column().map(str::to_owned),
            )?
        } else {
            Self::try_new_internal(
                child,
                self.column.clone(),
                self.distance_type,
                self.mode.clone(),
                self.include_rowid_nulls,
                self.child_null_policy,
            )?
        };
        Ok(Arc::new(rebuilt))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use futures::StreamExt;

        let schema = self.schema();
        let out_schema_for_batch = schema.clone();
        let column = self.column.clone();
        let distance_type = self.distance_type;
        let mode = self.mode.clone();
        let include_rowid_nulls = self.include_rowid_nulls;
        let child_null_policy = self.child_null_policy;
        let stream = self
            .input
            .execute(partition, context)?
            .map(move |batch_res| {
                batch_res.and_then(|batch| {
                    Self::filter_batch(
                        batch,
                        &column,
                        distance_type,
                        &mode,
                        include_rowid_nulls,
                        child_null_policy,
                        &out_schema_for_batch,
                    )
                })
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

#[derive(Debug)]
struct MemWalFiniteDistanceExec {
    input: Arc<dyn ExecutionPlan>,
    projected_schema: Option<SchemaRef>,
    output_schema: SchemaRef,
    properties: Arc<datafusion::physical_plan::PlanProperties>,
}

impl MemWalFiniteDistanceExec {
    fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        let output_schema = input.schema();
        let properties = input.properties().clone();
        Self {
            input,
            projected_schema: None,
            output_schema,
            properties,
        }
    }

    fn new_projected(input: Arc<dyn ExecutionPlan>, output_schema: SchemaRef) -> Self {
        use datafusion::physical_expr::EquivalenceProperties;

        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(EquivalenceProperties::new(output_schema.clone())),
        );
        Self {
            input,
            projected_schema: Some(output_schema.clone()),
            output_schema,
            properties,
        }
    }

    fn filter_batch(
        batch: arrow_array::RecordBatch,
        projected_schema: Option<&SchemaRef>,
    ) -> datafusion::error::Result<arrow_array::RecordBatch> {
        use arrow_array::{Array, BooleanArray, RecordBatch, cast::AsArray, types::Float32Type};
        use datafusion::error::DataFusionError;
        use lance_index::vector::DIST_COL;

        if batch.num_rows() == 0 {
            return match projected_schema {
                Some(schema) if batch.schema() != *schema => {
                    Ok(RecordBatch::new_empty(schema.clone()))
                }
                _ => Ok(batch),
            };
        }
        let filtered = if let Some(dist_col) = batch.column_by_name(DIST_COL) {
            let distances = dist_col.as_primitive::<Float32Type>();
            let values = distances.values();
            if distances.null_count() == 0 && values.iter().all(|v| v.is_finite()) {
                batch
            } else {
                let mask = BooleanArray::from_iter(
                    (0..distances.len())
                        .map(|i| Some(distances.is_valid(i) && values[i].is_finite())),
                );
                arrow::compute::filter_record_batch(&batch, &mask)
                    .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?
            }
        } else {
            batch
        };
        match projected_schema {
            Some(schema) if filtered.schema() != *schema => filtered
                .project_by_schema(schema.as_ref())
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None)),
            _ => Ok(filtered),
        }
    }
}

impl datafusion::physical_plan::DisplayAs for MemWalFiniteDistanceExec {
    fn fmt_as(
        &self,
        _t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        write!(f, "MemWalFiniteDistanceExec")
    }
}

impl ExecutionPlan for MemWalFiniteDistanceExec {
    fn name(&self) -> &str {
        "MemWalFiniteDistanceExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> datafusion::error::Result<
            datafusion::common::tree_node::TreeNodeRecursion,
        >,
    ) -> datafusion::error::Result<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(datafusion::error::DataFusionError::Internal(
                "MemWalFiniteDistanceExec requires exactly one child".to_string(),
            ));
        }
        let child = children.pop().expect("length checked");
        Ok(Arc::new(match &self.projected_schema {
            Some(schema) => Self::new_projected(child, schema.clone()),
            None => Self::new(child),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use futures::StreamExt;

        let schema = self.schema();
        let projected_schema = self.projected_schema.clone();
        let stream = self
            .input
            .execute(partition, context)?
            .map(move |batch_res| {
                batch_res.and_then(|batch| Self::filter_batch(batch, projected_schema.as_ref()))
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{FixedSizeListArray, Int32Array, RecordBatch, RecordBatchIterator};
    use lance_core::FieldId;

    use super::super::{DISTANCE_COLUMN, LsmDataSourceCollector, LsmVectorSearchPlanner};
    use crate::dataset::Dataset;
    use crate::index::DatasetIndexExt;

    fn collect_id_dist(batches: &[RecordBatch]) -> Vec<(i32, f32)> {
        let mut rows = Vec::new();
        for b in batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let dist = b
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.push((ids.value(i), dist.value(i)));
            }
        }
        rows
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_all_ineligible_flushed_generation_flat_knn_pk_override_and_filters(
        #[values(
            lance_linalg::distance::DistanceType::L2,
            lance_linalg::distance::DistanceType::Cosine,
            lance_linalg::distance::DistanceType::Dot
        )]
        metric: lance_linalg::distance::DistanceType,
    ) {
        use arrow_array::Float32Array;
        use arrow_schema::{DataType, Field, Schema};
        use futures::TryStreamExt;
        use lance_io::storage::{Storage, StorageParams};
        use uuid::Uuid;

        use crate::dataset::mem_wal::index::{IndexStore, MemIndexSpec};
        use crate::dataset::mem_wal::manifest::ShardManifestStore;
        use crate::dataset::mem_wal::memtable::MemTable;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
        use crate::dataset::mem_wal::scanner::{
            InMemoryMemTableRef, InMemoryMemTables, LsmScanner, ShardSnapshot,
        };

        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("file://{}", temp_dir.path().display());
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(
            [(
                "lance-schema:unenforced-primary-key".to_string(),
                "true".to_string(),
            )]
            .into(),
        );
        let schema = Arc::new(Schema::new(vec![
            id_field,
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let specs = vec![MemIndexSpec::hnsw("vec_idx", 1, "vector", metric)];

        let make_batch = |rows: &[(i32, Option<[Option<f32>; 2]>)]| {
            let ids = Int32Array::from_iter_values(rows.iter().map(|(id, _)| *id));
            let vecs = FixedSizeListArray::from_iter_primitive::<
                arrow_array::types::Float32Type,
                _,
                _,
            >(rows.iter().map(|(_, v)| *v), 2);
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vecs)]).unwrap()
        };

        // Base table: id=0 ([0.5, 0.1]) and id=1 ([1.0, 1.0], later overridden in Gen 2!).
        let base_batch = make_batch(&[
            (0, Some([Some(0.5), Some(0.1)])),
            (1, Some([Some(1.0), Some(1.0)])),
        ]);
        let base_dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(base_batch)], schema.clone()),
                &base_uri,
                None,
            )
            .await
            .unwrap(),
        );

        let (store, base_path) =
            Storage::from_uri_and_params(Default::default(), &base_uri, &StorageParams::default())
                .await
                .unwrap();
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();
        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );

        // Gen 1: valid indexed SSTable (`id=2` [0.8, 0.6], `id=3` [0.9, 0.9] overridden in Gen 2).
        let mut mt1 = MemTable::new(schema.clone(), 1, vec![FieldId::from(0)]).unwrap();
        let mut mt1_indexes = IndexStore::from_specs(&specs, &lance_schema, 32, 4).unwrap();
        mt1_indexes.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        mt1.set_indexes(mt1_indexes);
        let d1 = mt1
            .insert(make_batch(&[
                (2, Some([Some(0.8), Some(0.6)])),
                (3, Some([Some(0.9), Some(0.9)])),
            ]))
            .await
            .unwrap()
            + 1;
        let res1 = flusher
            .flush_with_indexes(&mt1, epoch, &specs, 1, d1)
            .await
            .unwrap();

        // Gen 2: 100% INELIGIBLE generation (`FlushOutcome::Skip` -> no vector index on SSTable!).
        // Overrides `id=1` with `[+inf, 1.0]` (which under Dot against `[1.0, 1.0]` produces `-inf`!),
        // plus `-inf`, `NaN`, outer `null`, and on L2/Dot overrides `id=3` with child-null `[Some(1.0), None]`
        // (on Cosine, child-null is eligible, so use `[0.0, 0.0]` on `id=3` so Gen 2 stays 100% ineligible!).
        let gen2_id3 = if metric == lance_linalg::distance::DistanceType::Cosine {
            Some([Some(0.0), Some(0.0)])
        } else {
            Some([Some(1.0), None])
        };
        let mut mt2 = MemTable::new(schema.clone(), 2, vec![FieldId::from(0)]).unwrap();
        let mut mt2_indexes = IndexStore::from_specs(&specs, &lance_schema, 32, 4).unwrap();
        mt2_indexes.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        mt2.set_indexes(mt2_indexes);
        let d2 = mt2
            .insert(make_batch(&[
                (1, Some([Some(f32::INFINITY), Some(1.0)])),
                (3, gen2_id3),
                (10, Some([Some(f32::NEG_INFINITY), Some(1.0)])),
                (11, Some([Some(f32::NAN), Some(1.0)])),
                (12, None),
            ]))
            .await
            .unwrap()
            + 1;
        let res2 = flusher
            .flush_with_indexes(&mt2, epoch, &specs, 2, d2)
            .await
            .unwrap();

        // Confirm Gen 1 has an index and Gen 2 skipped index creation (`FlushOutcome::Skip`).
        let gen1_ds = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            res1.sstable.path
        ))
        .await
        .unwrap();
        assert_eq!(gen1_ds.load_indices().await.unwrap().len(), 1);
        let gen2_ds = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            res2.sstable.path
        ))
        .await
        .unwrap();
        assert!(
            gen2_ds.load_indices().await.unwrap().is_empty(),
            "all-ineligible generation must skip vector index creation"
        );

        // Active MemTable (Gen 3): valid `id=4` ([1.0, 0.9]) + ineligible `id=13` ([+inf, 1.0]).
        let mt3_batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut mt3_index_store = IndexStore::from_specs(&specs, &lance_schema, 32, 4).unwrap();
        mt3_index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        let mt3_batch = make_batch(&[
            (4, Some([Some(1.0), Some(0.9)])),
            (13, Some([Some(f32::INFINITY), Some(1.0)])),
        ]);
        let (pos3, off3, _) = mt3_batch_store.append(mt3_batch.clone()).unwrap();
        mt3_index_store
            .insert_with_batch_position(&mt3_batch, off3, Some(pos3))
            .unwrap();
        let mt3_index_store = Arc::new(mt3_index_store);

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(2, res2.sstable.path)
            .with_sstable(1, res1.sstable.path);
        let in_mem = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store: mt3_batch_store,
                index_store: mt3_index_store,
                schema: schema.clone(),
                generation: 3,
            },
            frozen: vec![],
        };

        let query = Float32Array::from(vec![1.0_f32, 1.0]);
        for (k, filter_opt, refine_opt) in [
            (1usize, None, None),
            (10usize, None, None),
            (10usize, Some("id >= 1"), None),
            (10usize, Some("id >= 1"), Some(2u32)),
        ] {
            let mut scanner = LsmScanner::new(
                base_dataset.clone(),
                vec![snapshot.clone()],
                vec!["id".to_string()],
            )
            .with_in_memory_memtables(shard_id, in_mem.clone())
            .nearest("vector", &query, k)
            .unwrap()
            .distance_metric(metric);
            if let Some(f) = filter_opt {
                scanner = scanner.filter(f).unwrap();
            }
            if let Some(rf) = refine_opt {
                scanner = scanner.refine(rf);
            }
            let batches: Vec<RecordBatch> = scanner
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let got = collect_id_dist(&batches);
            for (id, dist) in &got {
                assert!(
                    dist.is_finite(),
                    "metric={metric:?} k={k} filter={filter_opt:?}: non-finite _distance {dist} for id={id}"
                );
                assert!(
                    ![1, 3, 10, 11, 12, 13].contains(id),
                    "metric={metric:?} k={k} filter={filter_opt:?}: ineligible or superseded id={id} leaked in {got:?}"
                );
            }
            if k == 1 {
                assert_eq!(
                    got.len(),
                    1,
                    "metric={metric:?}: k=1 must return a valid finite match rather than dropping after flat top-1"
                );
                assert_eq!(got[0].0, 4);
            } else if filter_opt.is_some() {
                let mut ids: Vec<i32> = got.iter().map(|(id, _)| *id).collect();
                ids.sort_unstable();
                assert_eq!(ids, vec![2, 4]);
            } else {
                let mut ids: Vec<i32> = got.iter().map(|(id, _)| *id).collect();
                ids.sort_unstable();
                assert_eq!(ids, vec![0, 2, 4]);
            }
        }
    }

    #[tokio::test]
    async fn test_selective_prefilter_indexed_base_preserves_unseen_inf_placeholders() {
        use arrow_array::{ArrayRef, Float32Array};
        use arrow_schema::{DataType, Field, Schema};
        use futures::TryStreamExt;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::IndexType;
        use lance_index::vector::hnsw::builder::HnswBuildParams;
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_index::vector::sq::builder::SQBuildParams;
        use lance_linalg::distance::DistanceType;

        use crate::dataset::mem_wal::scanner::LsmScanner;
        use crate::index::vector::VectorIndexParams;

        // Build a 32-partition IVF_HNSW_SQ base table with 32 well-separated clusters (8 rows each)
        // along axis 0 (`[cluster * 100.0, 1.0, 0.0, 0.0]`), a BTree scalar index on `id` (so
        // `DatasetPreFilter` builds an `AllowList` mask with known `max_len() == Some(4)`),
        // no newer MemWAL generations, and no refinement.
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
        ]));
        let num_clusters = 32usize;
        let rows_per_cluster = 8usize;
        let mut centers = Vec::with_capacity(num_clusters);
        let mut ids = Vec::with_capacity(num_clusters * rows_per_cluster);
        let mut vals = Vec::with_capacity(num_clusters * rows_per_cluster * 4);
        for cluster in 0..num_clusters {
            let center = [(cluster as f32) * 100.0, 1.0, 0.0, 0.0];
            centers.push(center);
            for offset in 0..rows_per_cluster {
                ids.push((cluster * 100 + offset) as i32);
                for &c in &center {
                    vals.push(c + (offset as f32) * 1e-3);
                }
            }
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)) as ArrayRef,
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 4).unwrap(),
                ) as ArrayRef,
            ],
        )
        .unwrap();
        let mut base = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values(centers.iter().flatten().copied()),
                4,
            )
            .unwrap(),
        );
        let ivf = IvfBuildParams::try_with_centroids(num_clusters, centroids).unwrap();
        let params = VectorIndexParams::with_ivf_hnsw_sq_params(
            DistanceType::L2,
            ivf,
            HnswBuildParams::default(),
            SQBuildParams::default(),
        );
        base.create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        base.create_index(
            &["id"],
            IndexType::BTree,
            None,
            &lance_index::scalar::ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        let base = Arc::new(base);

        // Query sits on cluster 0; filter selects 1 row from cluster 0 and 3 distant clusters (4 <= k=10).
        let query = Float32Array::from(vec![0.0_f32, 1.0, 0.0, 0.0]);
        let filter = "id IN (0, 2000, 3000, 3100)";

        // 1. Fixed budget (`minimum_nprobes = 1, maximum_nprobes = 1`): probes only partition 0.
        let fixed_batches: Vec<RecordBatch> =
            LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                .filter(filter)
                .unwrap()
                .nearest("vector", &query, 10)
                .unwrap()
                .nprobes(1)
                .distance_metric(DistanceType::L2)
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
        let fixed = collect_id_dist(&fixed_batches);
        assert_eq!(fixed.len(), 1);
        assert_eq!(fixed[0].0, 0);
        assert!(fixed[0].1.is_finite());

        // 2. Adaptive probe (`minimum_nprobes = 1 < maximum_nprobes = 32`, no refinement):
        // initially found id=0 keeps its finite distance, while unseen valid ids (2000, 3000, 3100)
        // in distant unprobed partitions survive with `+inf` placeholder distances (`test_fewer_than_k_results` parity).
        let adaptive_batches: Vec<RecordBatch> =
            LsmScanner::new(base, vec![], vec!["id".to_string()])
                .filter(filter)
                .unwrap()
                .nearest("vector", &query, 10)
                .unwrap()
                .minimum_nprobes(1)
                .maximum_nprobes(32)
                .distance_metric(DistanceType::L2)
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
        let adaptive = collect_id_dist(&adaptive_batches);
        assert_eq!(
            adaptive.len(),
            4,
            "all 4 valid prefiltered rows must survive: {adaptive:?}"
        );
        for &(id, dist) in &adaptive {
            if id == 0 {
                assert!(
                    dist.is_finite(),
                    "initially probed id=0 must retain finite distance"
                );
            } else {
                assert!(
                    [2000, 3000, 3100].contains(&id),
                    "unexpected id={id} in adaptive results"
                );
                assert_eq!(
                    dist,
                    f32::INFINITY,
                    "unseen valid prefilter row id={id} must retain +inf placeholder"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_non_f32_and_multivector_flat_and_refined_eligibility_parity() {
        use arrow_array::{
            Array, ArrayRef, Float16Array, Float32Array, ListArray, UInt8Array, types::Float16Type,
            types::UInt8Type,
        };
        use arrow_buffer::OffsetBuffer;
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use half::f16;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_linalg::distance::DistanceType;

        // 1. Float16 flat search under Dot: `[+inf, 1.0]`, `[NaN, 1.0]`, and child-null `[1.0, null]`
        // must be excluded BEFORE flat top-1 selection so valid `[1.0, 1.0]` wins at k=1!
        let f16_vecs = FixedSizeListArray::from_iter_primitive::<Float16Type, _, _>(
            [
                Some([Some(f16::INFINITY), Some(f16::ONE)]),
                Some([Some(f16::NAN), Some(f16::ONE)]),
                Some([Some(f16::ONE), None]),
                Some([Some(f16::ONE), Some(f16::ONE)]),
            ],
            2,
        );
        let f16_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vector", f16_vecs.data_type().clone(), true),
        ]));
        let f16_batch = RecordBatch::try_new(
            f16_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
                Arc::new(f16_vecs) as ArrayRef,
            ],
        )
        .unwrap();
        let f16_base = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(f16_batch)], f16_schema.clone()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let f16_query = FixedSizeListArray::try_new_from_values(
            Float16Array::from(vec![f16::ONE, f16::ONE]),
            2,
        )
        .unwrap();
        let f16_plan = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(f16_base, vec![]),
            vec!["id".to_string()],
            f16_schema,
            "vector".to_string(),
            DistanceType::Dot,
        )
        .plan_search(&f16_query, 1, 1, None, false, 1.0)
        .await
        .unwrap();
        let f16_out: Vec<RecordBatch> = f16_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let f16_hits = collect_id_dist(&f16_out);
        assert_eq!(f16_hits.len(), 1);
        assert_eq!(f16_hits[0].0, 3);
        assert!(f16_hits[0].1.is_finite());

        // 2. UInt8 Hamming flat search: child-null row excluded, valid row returned.
        let u8_vecs = FixedSizeListArray::from_iter_primitive::<UInt8Type, _, _>(
            [
                Some([Some(0xFF), None]),
                None,
                Some([Some(0xFF), Some(0x0F)]),
            ],
            2,
        );
        let u8_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vector", u8_vecs.data_type().clone(), true),
        ]));
        let u8_batch = RecordBatch::try_new(
            u8_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 11, 12])) as ArrayRef,
                Arc::new(u8_vecs) as ArrayRef,
            ],
        )
        .unwrap();
        let u8_base = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(u8_batch)], u8_schema.clone()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let u8_query =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0xFF, 0x0F]), 2).unwrap();
        let u8_plan = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(u8_base, vec![]),
            vec!["id".to_string()],
            u8_schema,
            "vector".to_string(),
            DistanceType::Hamming,
        )
        .plan_search(&u8_query, 5, 1, None, false, 1.0)
        .await
        .unwrap();
        let u8_out: Vec<RecordBatch> = u8_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let u8_hits = collect_id_dist(&u8_out);
        assert_eq!(u8_hits.len(), 1);
        assert_eq!(u8_hits[0].0, 12);

        // 3. Multivector (`List<FixedSizeList<Float32>>`) per-token eligibility across BOTH
        // flat plans AND indexed refinement (`IVF_HNSW_SQ` + `.with_refine_factor(2)`):
        // - id=0: `[[+inf, 1.0]]` -> 0 eligible tokens, excluded before top-k
        // - id=1: `[]` -> empty token list, excluded before top-k
        // - id=2: `[[10.0, null]]` -> child-null token excluded under Dot so it NEVER outranks `[[1.0, 1.0]]`
        // - id=3: `[[+inf, 1.0], [2.0, 2.0]]` -> `[+inf, 1.0]` stripped while valid token `[2.0, 2.0]`
        //         survives with exact Dot `_distance = -4.0` AND projected `"vector"` retains both stored tokens!
        // - id=4: `[[1.0, 1.0]]` -> valid token with Dot `_distance = -2.0`
        let mv_tokens = Arc::new(FixedSizeListArray::from_iter_primitive::<
            arrow_array::types::Float32Type,
            _,
            _,
        >(
            [
                Some([Some(f32::INFINITY), Some(1.0)]), // tok 0 (id=0)
                Some([Some(10.0), None]),               // tok 1 (id=2: child null!)
                Some([Some(f32::INFINITY), Some(1.0)]), // tok 2 (id=3: ineligible token)
                Some([Some(2.0), Some(2.0)]),           // tok 3 (id=3: valid token -> -4.0!)
                Some([Some(1.0), Some(1.0)]),           // tok 4 (id=4: valid token -> -2.0!)
            ],
            2,
        ));
        let mv_docs = ListArray::new(
            Arc::new(Field::new("item", mv_tokens.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 1, 1, 2, 4, 5].into()),
            mv_tokens,
            None,
        );
        let mv_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vector", mv_docs.data_type().clone(), true),
        ]));
        let mv_batch = RecordBatch::try_new(
            mv_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef,
                Arc::new(mv_docs) as ArrayRef,
            ],
        )
        .unwrap();
        let mv_unindexed = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(mv_batch)], mv_schema.clone()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );

        let mv_query =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0_f32, 1.0]), 2)
                .unwrap();
        let proj = vec!["id".to_string(), "vector".to_string()];

        // Lance multivector indexes only support `Cosine` (`vector.rs:1211`), so `Dot`
        // exercises flat `KNNVectorDistanceExec` while Part 4 exercises BOTH flat and
        // indexed-refined (`IVF_HNSW_SQ` + `.with_refine_factor(Some(2))`) `Cosine` plans.
        let mv_plan = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(mv_unindexed, vec![]),
            vec!["id".to_string()],
            mv_schema.clone(),
            "vector".to_string(),
            DistanceType::Dot,
        )
        .plan_search(&mv_query, 5, 1, Some(&proj), false, 1.0)
        .await
        .unwrap();
        let plan_str = datafusion::physical_plan::displayable(mv_plan.as_ref())
            .indent(false)
            .to_string();
        assert!(
            plan_str.contains("MemWalEligibleVectorsExec"),
            "flat Dot: expected MemWalEligibleVectorsExec in plan:\n{plan_str}"
        );
        let mv_out: Vec<RecordBatch> = mv_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mv_hits = collect_id_dist(&mv_out);
        assert_eq!(
            mv_hits.len(),
            2,
            "flat Dot: only id=3 and id=4 have eligible tokens, got {mv_hits:?}"
        );
        assert_eq!(mv_hits[0].0, 3, "flat Dot: id=3 ([2,2]) must rank first");
        assert!(
            (mv_hits[0].1 - (-3.0)).abs() < 1e-5,
            "flat Dot: id=3 valid token [2,2] must score 1 - dot = -3.0, got {}",
            mv_hits[0].1
        );
        assert_eq!(mv_hits[1].0, 4, "flat Dot: id=4 ([1,1]) must rank second");
        assert!(
            (mv_hits[1].1 - (-1.0)).abs() < 1e-5,
            "flat Dot: id=4 valid token [1,1] must score 1 - dot = -1.0, got {}",
            mv_hits[1].1
        );
        let returned_vec_col = mv_out[0]
            .column_by_name("vector")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert_eq!(
            returned_vec_col.value(0).len(),
            2,
            "flat Dot: projected multivector column must retain original stored tokens untouched"
        );

        // 4. Multivector Cosine parity across BOTH flat AND indexed-refined (`IVF_HNSW_SQ` +
        // `.with_refine_factor(Some(2))`) plans:
        // - id=10: `[[0.0, 0.0], [3.0, null]]` -> `[0.0, 0.0]` dropped, child-null `[3.0, null]`
        //          normalizes to `[1.0, 0.0]` (`_distance = 0.0` against `[1.0, 0.0]`)
        // - id=11: `[[0.0, 0.0], [+inf, 1.0]]` -> 0 eligible tokens, doc excluded
        // - id=12: `[[+inf, 1.0], [0.8, 0.6]]` -> `[+inf, 1.0]` dropped, valid `[0.8, 0.6]`
        //          survives (`_distance = 0.2`), and projected `"vector"` retains both stored tokens!
        // - id=13: `[[0.0, 1.0]]` -> orthogonal (`_distance = 1.0`)
        let cos_tokens = Arc::new(FixedSizeListArray::from_iter_primitive::<
            arrow_array::types::Float32Type,
            _,
            _,
        >(
            [
                Some([Some(0.0), Some(0.0)]), // tok 0 (id=10: zero-norm, dropped)
                Some([Some(3.0), None]),      // tok 1 (id=10: child-null -> [1.0, 0.0] on Cosine!)
                Some([Some(0.0), Some(0.0)]), // tok 2 (id=11: zero-norm)
                Some([Some(f32::INFINITY), Some(1.0)]), // tok 3 (id=11: +inf -> doc dropped)
                Some([Some(f32::INFINITY), Some(1.0)]), // tok 4 (id=12: +inf dropped)
                Some([Some(0.8), Some(0.6)]), // tok 5 (id=12: valid -> Cosine dist 0.2!)
                Some([Some(0.0), Some(1.0)]), // tok 6 (id=13: orthogonal -> Cosine dist 1.0)
            ],
            2,
        ));
        let cos_docs = ListArray::new(
            Arc::new(Field::new("item", cos_tokens.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2, 4, 6, 7].into()),
            cos_tokens,
            None,
        );
        let cos_batch = RecordBatch::try_new(
            mv_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 11, 12, 13])) as ArrayRef,
                Arc::new(cos_docs) as ArrayRef,
            ],
        )
        .unwrap();
        let cos_unindexed = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(cos_batch.clone())], mv_schema.clone()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let mut cos_indexed_ds = Dataset::write(
            RecordBatchIterator::new([Ok(cos_batch)], mv_schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let cos_centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0_f32, 0.0]), 2)
                .unwrap(),
        );
        let cos_params = crate::index::vector::VectorIndexParams::with_ivf_hnsw_sq_params(
            DistanceType::Cosine,
            lance_index::vector::ivf::IvfBuildParams::try_with_centroids(1, cos_centroids).unwrap(),
            lance_index::vector::hnsw::builder::HnswBuildParams::default(),
            lance_index::vector::sq::builder::SQBuildParams::default(),
        );
        cos_indexed_ds
            .create_index(
                &["vector"],
                lance_index::IndexType::Vector,
                None,
                &cos_params,
                true,
            )
            .await
            .unwrap();
        let cos_indexed = Arc::new(cos_indexed_ds);
        let cos_query =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0_f32, 0.0]), 2)
                .unwrap();
        for (label, ds, refine) in [
            ("cosine_flat", cos_unindexed, None),
            ("cosine_indexed_refined", cos_indexed, Some(2u32)),
        ] {
            let mut planner = LsmVectorSearchPlanner::new(
                LsmDataSourceCollector::new(ds, vec![]),
                vec!["id".to_string()],
                mv_schema.clone(),
                "vector".to_string(),
                DistanceType::Cosine,
            );
            if let Some(rf) = refine {
                planner = planner.with_refine_factor(Some(rf));
            }
            let cos_plan = planner
                .plan_search(&cos_query, 5, 1, Some(&proj), refine.is_some(), 1.0)
                .await
                .unwrap();
            let plan_str = datafusion::physical_plan::displayable(cos_plan.as_ref())
                .indent(false)
                .to_string();
            assert!(
                plan_str.contains("MemWalEligibleVectorsExec"),
                "{label}: expected MemWalEligibleVectorsExec in plan:\n{plan_str}"
            );
            if refine.is_some() {
                assert!(
                    plan_str.contains("ANNSubIndex:"),
                    "{label}: expected indexed ANNSubIndex + refinement in plan:\n{plan_str}"
                );
            }
            let cos_out: Vec<RecordBatch> = cos_plan
                .execute(0, SessionContext::new().task_ctx())
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let cos_hits = collect_id_dist(&cos_out);
            assert_eq!(cos_hits.len(), 3, "{label}: {cos_hits:?}");
            assert_eq!(cos_hits[0].0, 10);
            assert!(cos_hits[0].1.abs() < 1e-5, "{label}: {cos_hits:?}");
            assert_eq!(cos_hits[1].0, 12);
            assert!((cos_hits[1].1 - 0.2).abs() < 1e-5, "{label}: {cos_hits:?}");
            assert_eq!(cos_hits[2].0, 13);
            assert!((cos_hits[2].1 - 1.0).abs() < 1e-5, "{label}: {cos_hits:?}");
            let returned_vec_col = cos_out[0]
                .column_by_name("vector")
                .unwrap()
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            assert_eq!(
                returned_vec_col.value(1).len(),
                2,
                "{label}: projected multivector column on id=12 must retain both original stored tokens"
            );
        }
    }

    #[tokio::test]
    async fn test_null_and_non_eligible_queries_across_lsm_and_memtable_scanners() {
        use arrow_array::{ArrayRef, Float32Array, types::Float32Type};
        use arrow_schema::{DataType, Field, Schema};
        use futures::TryStreamExt;
        use lance_linalg::distance::DistanceType;

        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;
        use crate::dataset::mem_wal::scanner::LsmScanner;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some([Some(1.0), Some(0.0)]), Some([Some(0.0), Some(1.0)])],
            2,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(vecs) as ArrayRef,
            ],
        )
        .unwrap();
        let base = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        let (_, _, _) = batch_store.append(batch).unwrap();
        let index_store = Arc::new(IndexStore::new());

        let flat_null_q = Float32Array::from(vec![Some(1.0_f32), None]);
        let outer_null_fsl = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [None::<[Option<f32>; 2]>],
            2,
        );
        let child_null_fsl = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some([Some(1.0), None])],
            2,
        );
        let parent_fsl = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [
                Some([Some(1.0), None]),      // row 0: child null
                Some([Some(1.0), Some(0.0)]), // row 1: valid!
                None,                         // row 2: outer null
            ],
            2,
        );
        let sliced_bad = parent_fsl.slice(0, 1);
        let sliced_good = parent_fsl.slice(1, 1);

        // 1. All null query shapes fail before conversion in LsmScanner, MemTableScanner, and LsmVectorSearchPlanner.
        for bad in [
            &flat_null_q as &dyn arrow_array::Array,
            &outer_null_fsl,
            &child_null_fsl,
            &sliced_bad,
        ] {
            assert!(
                LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                    .nearest("vector", bad, 2)
                    .is_err()
            );
            let mut mt_scan =
                MemTableScanner::new(batch_store.clone(), index_store.clone(), schema.clone());
            assert!(mt_scan.nearest("vector", bad, 2).is_err());
        }
        for bad_fsl in [&outer_null_fsl, &child_null_fsl, &sliced_bad] {
            let err = LsmVectorSearchPlanner::new(
                LsmDataSourceCollector::new(base.clone(), vec![]),
                vec!["id".to_string()],
                schema.clone(),
                "vector".to_string(),
                DistanceType::Cosine,
            )
            .plan_search(bad_fsl, 2, 1, None, false, 1.0)
            .await;
            assert!(err.is_err());
        }

        // 2. Sliced FSL whose nulls sit OUTSIDE the slice succeeds cleanly.
        let ok_batches: Vec<RecordBatch> =
            LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                .nearest("vector", &sliced_good, 1)
                .unwrap()
                .distance_metric(DistanceType::Cosine)
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
        assert_eq!(collect_id_dist(&ok_batches)[0].0, 1);

        // 3. Non-null NaN / ±inf / Cosine zero-norm queries return 0 rows cleanly.
        for (metric, q_vals) in [
            (DistanceType::L2, vec![f32::NAN, 1.0]),
            (DistanceType::Dot, vec![f32::INFINITY, 1.0]),
            (DistanceType::Cosine, vec![f32::NEG_INFINITY, 1.0]),
            (DistanceType::Cosine, vec![0.0, 0.0]),
        ] {
            let q_arr = Float32Array::from(q_vals);
            let lsm_res: Vec<RecordBatch> =
                LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                    .nearest("vector", &q_arr, 2)
                    .unwrap()
                    .distance_metric(metric)
                    .try_into_stream()
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
            assert!(collect_id_dist(&lsm_res).is_empty());

            let mut mt_scan =
                MemTableScanner::new(batch_store.clone(), index_store.clone(), schema.clone());
            mt_scan
                .nearest("vector", &q_arr, 2)
                .unwrap()
                .distance_metric(metric);
            let mt_res: Vec<RecordBatch> = mt_scan
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert_eq!(mt_res.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        }
    }

    fn oracle_collect_eligible_multivector_indices(
        offsets: &[i32],
        start_tok: usize,
        combined_nulls: Option<&arrow_buffer::NullBuffer>,
        token_mask: Option<&arrow_array::BooleanArray>,
    ) -> (Vec<bool>, Vec<u32>, Vec<i32>) {
        use arrow_array::Array;

        let num_docs = offsets.len().saturating_sub(1);
        let mut doc_keep = Vec::with_capacity(num_docs);
        let mut kept_token_indices = Vec::new();
        let mut new_offsets = Vec::with_capacity(num_docs + 1);
        new_offsets.push(0i32);

        for row in 0..num_docs {
            if combined_nulls.is_some_and(|n| n.is_null(row)) {
                doc_keep.push(false);
                continue;
            }
            let row_start = offsets[row] as usize - start_tok;
            let row_end = offsets[row + 1] as usize - start_tok;
            let before = kept_token_indices.len();
            for tok in row_start..row_end {
                if token_mask.is_none_or(|m| m.is_valid(tok) && m.value(tok)) {
                    kept_token_indices.push(tok as u32);
                }
            }
            if kept_token_indices.len() == before {
                doc_keep.push(false);
            } else {
                doc_keep.push(true);
                new_offsets.push(kept_token_indices.len() as i32);
            }
        }

        (doc_keep, kept_token_indices, new_offsets)
    }

    #[test]
    fn test_collect_eligible_multivector_indices_oracle_parity() {
        use super::collect_eligible_multivector_indices;
        use arrow_array::BooleanArray;
        use arrow_buffer::{BooleanBuffer, NullBuffer};

        // Covers: non-zero start_tok (sliced ListArray), empty doc list, null doc with
        // non-empty child offset interval, single-element doc, and rows crossing 64-bit
        // word boundaries.
        let offsets: Vec<i32> = vec![11, 11, 12, 19, 85, 160, 160, 224];
        let start_tok = offsets[0] as usize;
        let end_tok = offsets[offsets.len() - 1] as usize;
        let total = end_tok - start_tok;
        let num_docs = offsets.len() - 1;

        let doc_nulls_none: Option<NullBuffer> = None;
        let doc_nulls_all_valid = Some(NullBuffer::new_valid(num_docs));
        let doc_nulls_mixed = Some(NullBuffer::from(vec![
            true, false, true, false, true, true, true,
        ]));
        let doc_nulls_all_null = Some(NullBuffer::new_null(num_docs));

        // Non-zero bit offsets for both values and nulls (different offsets!).
        let pad_v = 7usize;
        let pad_n = 13usize;
        let vals_raw = BooleanBuffer::from_iter((0..total + pad_v + 19).map(|i| {
            // Include a full 64-bit run of true values as well as mixed/sparse regions.
            if (pad_v + 8..pad_v + 74).contains(&i) {
                true
            } else {
                (i * 17 + 5) % 11 < 6
            }
        }));
        let nulls_raw =
            NullBuffer::from_iter((0..total + pad_n + 23).map(|i| (i * 13 + 3) % 7 != 0));
        let non_null_mask_sliced = BooleanArray::new(vals_raw.slice(pad_v, total), None);
        let nullable_mask_sliced = BooleanArray::new(
            vals_raw.slice(pad_v, total),
            Some(nulls_raw.slice(pad_n, total)),
        );
        let all_false_mask = BooleanArray::from(vec![false; total]);
        let all_true_mask = BooleanArray::from(vec![true; total]);

        let mask_cases: Vec<(&str, Option<&BooleanArray>)> = vec![
            ("none", None),
            ("all_true", Some(&all_true_mask)),
            ("all_false", Some(&all_false_mask)),
            ("non_null_sliced", Some(&non_null_mask_sliced)),
            ("nullable_sliced_diff_offsets", Some(&nullable_mask_sliced)),
        ];
        let null_cases: Vec<(&str, Option<&NullBuffer>)> = vec![
            ("none", doc_nulls_none.as_ref()),
            ("all_valid", doc_nulls_all_valid.as_ref()),
            ("mixed", doc_nulls_mixed.as_ref()),
            ("all_null", doc_nulls_all_null.as_ref()),
        ];

        for (null_name, doc_nulls) in &null_cases {
            for (mask_name, mask) in &mask_cases {
                let got = collect_eligible_multivector_indices(
                    &offsets, start_tok, end_tok, *doc_nulls, *mask,
                )
                .unwrap();
                let expected = oracle_collect_eligible_multivector_indices(
                    &offsets, start_tok, *doc_nulls, *mask,
                );
                assert_eq!(
                    got, expected,
                    "mismatch for nulls={null_name}, mask={mask_name}"
                );
            }
        }
    }

    #[test]
    fn test_collect_eligible_multivector_indices_empty() {
        use super::collect_eligible_multivector_indices;
        use arrow_array::BooleanArray;

        // Empty list rows (start_tok == end_tok).
        let empty_offsets = [3i32, 3, 3];
        let empty_mask = BooleanArray::from(Vec::<bool>::new());
        let got =
            collect_eligible_multivector_indices(&empty_offsets, 3, 3, None, Some(&empty_mask))
                .unwrap();
        assert_eq!(got, (vec![false, false], vec![], vec![0]));
    }

    #[test]
    fn test_int_cosine_child_null_nonzero_backing_buffers() {
        use super::{ChildNullPolicy, eligible_fsl_mask, eligible_fsl_mask_with_policy};
        use arrow_array::{Array, FixedSizeListArray, Int8Array, UInt8Array};
        use arrow_buffer::{NullBuffer, ScalarBuffer};
        use arrow_schema::{DataType, Field};
        use lance_linalg::distance::DistanceType;

        // Rows (dim = 2):
        // 0: [3, 4]             (all valid, nonzero)
        // 1: [0, 0]             (all valid, zero)
        // 2: [null(7), null(9)] (all null, nonzero backing bytes!)
        // 3: [0, null(7)]       (valid zero + null nonzero backing byte!)
        // 4: [3, null(7)]       (valid nonzero + null nonzero backing byte)
        // 5: outer-null([5, 6]) (outer null)
        let child_nulls = NullBuffer::from(vec![
            true, true, // row 0
            true, true, // row 1
            false, false, // row 2
            true, false, // row 3
            true, false, // row 4
            true, true, // row 5
        ]);
        let outer_nulls = NullBuffer::from(vec![true, true, true, true, true, false]);

        let u8_vals = UInt8Array::new(
            ScalarBuffer::from(vec![3u8, 4, 0, 0, 7, 9, 0, 7, 3, 7, 5, 6]),
            Some(child_nulls.clone()),
        );
        let u8_fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            2,
            Arc::new(u8_vals),
            Some(outer_nulls.clone()),
        );
        let i8_vals = Int8Array::new(
            ScalarBuffer::from(vec![3i8, -4, 0, 0, -7, 9, 0, -7, -3, 7, 5, 6]),
            Some(child_nulls),
        );
        let i8_fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Int8, true)),
            2,
            Arc::new(i8_vals),
            Some(outer_nulls),
        );

        for (label, fsl) in [("u8", &u8_fsl), ("i8", &i8_fsl)] {
            // Native Cosine (CosineZeroFill): rows 2 & 3 MUST be excluded (null backing
            // bytes ignored); row 4 [3, null(7)] -> [3, 0] is retained.
            let native_cos = eligible_fsl_mask(fsl, DistanceType::Cosine)
                .unwrap()
                .expect("expected mask");
            let got: Vec<bool> = (0..fsl.len()).map(|i| native_cos.value(i)).collect();
            assert_eq!(
                got,
                vec![true, false, false, false, true, false],
                "{label} native cosine"
            );

            // Strict Cosine (RejectAnyChildNull): row 4 is also excluded.
            let strict_cos = eligible_fsl_mask_with_policy(
                fsl,
                DistanceType::Cosine,
                ChildNullPolicy::RejectAnyChildNull,
            )
            .unwrap()
            .expect("expected mask");
            let got_strict: Vec<bool> = (0..fsl.len()).map(|i| strict_cos.value(i)).collect();
            assert_eq!(
                got_strict,
                vec![true, false, false, false, false, false],
                "{label} strict cosine"
            );

            // Non-Cosine metrics reject all child nulls & outer nulls under both policies.
            for metric in [DistanceType::L2, DistanceType::Dot, DistanceType::Hamming] {
                for policy in [
                    ChildNullPolicy::CosineZeroFill,
                    ChildNullPolicy::RejectAnyChildNull,
                ] {
                    let mask = eligible_fsl_mask_with_policy(fsl, metric, policy)
                        .unwrap()
                        .expect("expected mask");
                    let got_m: Vec<bool> = (0..fsl.len()).map(|i| mask.value(i)).collect();
                    assert_eq!(
                        got_m,
                        vec![true, true, false, false, false, false],
                        "{label} {metric:?} {policy:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_f64_cosine_parity_oracle_and_strict_tiny_norms() {
        use super::{ChildNullPolicy, eligible_fsl_mask, eligible_fsl_mask_with_policy};
        use arrow_array::{Array, FixedSizeListArray, Float32Array, Float64Array};
        use arrow_buffer::{NullBuffer, ScalarBuffer};
        use arrow_schema::{DataType, Field};
        use lance_linalg::distance::DistanceType;

        // Comprehensive IEEE-754 Float64 rows (dim = 2):
        // 0: [3.0, 4.0]              -> normal finite
        // 1: [0.0, 0.0]              -> zero norm
        // 2: [1e200, 0.0]            -> norm_sq overflows to inf, x/inf = 0.0 (passes normalize_fsl!)
        // 3: [1e-200, 0.0]           -> norm_sq underflows to 0.0 (native fails, strict scaled passes!)
        // 4: [1e-155, 0.0]           -> subnormal norm_sq > 0 (passes!)
        // 5: [inf, 1.0]              -> infinite component (fails!)
        // 6: [NaN, 1.0]              -> NaN component (fails!)
        // 7: [3.0, null(NaN)]        -> partial null with NaN backing byte (native passes, strict fails)
        // 8: [0.0, null(100.0)]      -> zero + null with nonzero backing byte (both fail)
        // 9: [null(5.0), null(inf)]  -> all-null with nonzero/inf backing bytes (both fail)
        // 10: [1e200, null(NaN)]     -> overflow + null with NaN backing byte (native passes, strict fails)
        // 11: outer-null([1.0, 2.0]) -> outer null (both fail)
        let raw_vals = vec![
            3.0f64,
            4.0,
            0.0,
            0.0,
            1e200,
            0.0,
            1e-200,
            0.0,
            1e-155,
            0.0,
            f64::INFINITY,
            1.0,
            f64::NAN,
            1.0,
            3.0,
            f64::NAN,
            0.0,
            100.0,
            5.0,
            f64::INFINITY,
            1e200,
            f64::NAN,
            1.0,
            2.0,
        ];
        let child_nulls = NullBuffer::from(vec![
            true, true, // 0
            true, true, // 1
            true, true, // 2
            true, true, // 3
            true, true, // 4
            true, true, // 5
            true, true, // 6
            true, false, // 7
            true, false, // 8
            false, false, // 9
            true, false, // 10
            true, true, // 11
        ]);
        let outer_nulls = NullBuffer::from(vec![
            true, true, true, true, true, true, true, true, true, true, true, false,
        ]);
        let f64_arr = Float64Array::new(ScalarBuffer::from(raw_vals), Some(child_nulls));
        let full_fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float64, true)),
            2,
            Arc::new(f64_arr),
            Some(outer_nulls),
        );

        // Verify exact bit-for-bit parity against `is_finite(&normalize_fsl(&fsl))`
        // on both the full FSL and a non-zero-offset sliced FSL.
        for (label, fsl) in [
            ("full", full_fsl.clone()),
            ("sliced", full_fsl.slice(2, full_fsl.len() - 3)),
        ] {
            let normalized = lance_linalg::kernels::normalize_fsl(&fsl).unwrap();
            let oracle = lance_index::vector::utils::is_finite(&normalized);
            let got = eligible_fsl_mask(&fsl, DistanceType::Cosine)
                .unwrap()
                .expect("expected mask");
            let oracle_vec: Vec<bool> = (0..fsl.len()).map(|i| oracle.value(i)).collect();
            let got_vec: Vec<bool> = (0..fsl.len()).map(|i| got.value(i)).collect();
            assert_eq!(got_vec, oracle_vec, "f64 native cosine parity ({label})");
        }

        // Strict policy keeps [1e-200, 0.0] (max_abs-scaled) and rejects partial nulls (rows 7, 10).
        let strict_f64 = eligible_fsl_mask_with_policy(
            &full_fsl,
            DistanceType::Cosine,
            ChildNullPolicy::RejectAnyChildNull,
        )
        .unwrap()
        .expect("expected mask");
        let strict_vec: Vec<bool> = (0..full_fsl.len()).map(|i| strict_f64.value(i)).collect();
        assert_eq!(
            strict_vec,
            vec![
                true,  // 0: [3, 4]
                false, // 1: [0, 0]
                true,  // 2: [1e200, 0]
                true,  // 3: [1e-200, 0] retained by max_abs scaling
                true,  // 4: [1e-155, 0]
                false, // 5: [inf, 1]
                false, // 6: [NaN, 1]
                false, // 7: [3, null(NaN)] rejected
                false, // 8: [0, null(100)]
                false, // 9: [null, null]
                false, // 10: [1e200, null(NaN)] rejected
                false, // 11: outer null
            ]
        );

        // Strict Float32 Cosine retains tiny finite [1e-30f32, 0.0] (widened f64 norm),
        // while native Lance Float32 Cosine underflows in f32 and excludes it.
        let tiny_f32 = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            2,
            Arc::new(Float32Array::from(vec![1e-30f32, 0.0, 0.0, 0.0])),
            None,
        );
        let native_f32 = eligible_fsl_mask(&tiny_f32, DistanceType::Cosine)
            .unwrap()
            .expect("expected mask");
        assert!(!native_f32.value(0));
        assert!(!native_f32.value(1));
        let strict_f32 = eligible_fsl_mask_with_policy(
            &tiny_f32,
            DistanceType::Cosine,
            ChildNullPolicy::RejectAnyChildNull,
        )
        .unwrap()
        .expect("expected mask");
        assert!(strict_f32.value(0));
        assert!(!strict_f32.value(1));
    }

    #[test]
    fn test_f16_child_nulls_and_backing_buffers_all_metrics() {
        use super::{ChildNullPolicy, eligible_fsl_mask, eligible_fsl_mask_with_policy};
        use arrow_array::{FixedSizeListArray, Float16Array};
        use arrow_buffer::{NullBuffer, ScalarBuffer};
        use arrow_schema::{DataType, Field};
        use half::f16;
        use lance_linalg::distance::DistanceType;

        // 0: [1.0, 2.0]
        // 1: [0.0, null(10.0)]
        // 2: [2.0, null(NaN)]
        // 3: [NaN, 1.0]
        let vals = Float16Array::new(
            ScalarBuffer::from(vec![
                f16::from_f32(1.0),
                f16::from_f32(2.0),
                f16::ZERO,
                f16::from_f32(10.0),
                f16::from_f32(2.0),
                f16::NAN,
                f16::NAN,
                f16::from_f32(1.0),
            ]),
            Some(NullBuffer::from(vec![
                true, true, true, false, true, false, true, true,
            ])),
        );
        let fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float16, true)),
            2,
            Arc::new(vals),
            None,
        );

        let native_cos = eligible_fsl_mask(&fsl, DistanceType::Cosine)
            .unwrap()
            .unwrap();
        assert_eq!(
            (0..4).map(|i| native_cos.value(i)).collect::<Vec<_>>(),
            vec![true, false, true, false]
        );
        let strict_cos = eligible_fsl_mask_with_policy(
            &fsl,
            DistanceType::Cosine,
            ChildNullPolicy::RejectAnyChildNull,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (0..4).map(|i| strict_cos.value(i)).collect::<Vec<_>>(),
            vec![true, false, false, false]
        );
        for metric in [DistanceType::L2, DistanceType::Dot] {
            let mask = eligible_fsl_mask(&fsl, metric).unwrap().unwrap();
            assert_eq!(
                (0..4).map(|i| mask.value(i)).collect::<Vec<_>>(),
                vec![true, false, false, false]
            );
        }
    }

    #[tokio::test]
    async fn test_strict_vs_native_partial_null_wal_null_rowid_and_with_new_children() {
        use super::{
            ChildNullPolicy, EligibilityMode, MemWalEligibleVectorsExec,
            allocate_scoring_column_name, filter_multivector_batch,
        };
        use arrow_array::{
            Array, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch,
            UInt64Array, cast::AsArray,
        };
        use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
        use arrow_schema::{DataType, Field, Schema as ArrowSchema};
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion::physical_plan::{ExecutionPlan, collect};
        use datafusion::prelude::SessionContext;
        use lance_linalg::distance::DistanceType;
        use std::collections::HashMap;

        // Sharpest Gate 1 failure test: sliced doc containing only [null(7.0), 2.0]
        // and [null(NaN), 2.0], alongside a clean doc [0.0, 1.0], with BOTH valid and
        // NULL `_rowid` (WAL-sourced rows), tested before and after `with_new_children`.
        let elem_field = Arc::new(Field::new("item", DataType::Float32, true));
        let item_field = Arc::new(Field::new(
            "item",
            DataType::FixedSizeList(elem_field.clone(), 2),
            true,
        ));
        let raw_vals = Float32Array::new(
            ScalarBuffer::from(vec![
                1.0f32,
                1.0, // doc 0 (sliced out)
                7.0,
                2.0, // doc 1: [null(7.0), 2.0]
                f32::NAN,
                2.0, // doc 2: [null(NaN), 2.0]
                0.0,
                1.0, // doc 3: [0.0, 1.0] (valid, WAL NULL _rowid)
            ]),
            Some(NullBuffer::from(vec![
                true, true, // doc 0
                false, true, // doc 1
                false, true, // doc 2
                true, true, // doc 3
            ])),
        );
        let fsl = FixedSizeListArray::new(elem_field, 2, Arc::new(raw_vals), None);
        let full_list = ListArray::new(
            item_field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2, 3, 4])),
            Arc::new(fsl),
            None,
        );
        let sliced_list = full_list.slice(1, 3); // docs 1, 2, 3

        let mut meta = HashMap::new();
        meta.insert("custom_key".to_string(), "custom_val".to_string());
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int32, false),
                Field::new(lance_core::ROW_ID, DataType::UInt64, true),
                Field::new("mv", sliced_list.data_type().clone(), true),
            ],
            meta,
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30])),
                Arc::new(UInt64Array::from(vec![Some(100), None, None])),
                Arc::new(sliced_list.clone()),
            ],
        )
        .unwrap();

        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![100, 200, 300])),
                Arc::new(UInt64Array::from(vec![Some(101), None, None])),
                Arc::new(sliced_list),
            ],
        )
        .unwrap();

        let scoring_col = allocate_scoring_column_name(&[schema.as_ref()]);

        // 1. Strict `try_new_multivector` (temporary scoring column): drops docs 1 & 2
        //    (partial child nulls), preserves doc 3 even though `_rowid` is NULL, preserves
        //    metadata, and retains all policy/schema state across `with_new_children` with
        //    a distinct child carrying distinguishable rows ([100, 200, 300]).
        let mem: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], schema.clone(), None).unwrap();
        let mem2: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[vec![batch2]], schema.clone(), None).unwrap();
        assert!(!Arc::ptr_eq(&mem, &mem2));

        let strict_exec = Arc::new(
            MemWalEligibleVectorsExec::try_new_multivector(
                mem.clone(),
                "mv".to_string(),
                DistanceType::Cosine,
                Some(scoring_col.clone()),
            )
            .unwrap(),
        );
        assert!(strict_exec.is_strict_multivector());
        assert_eq!(strict_exec.column(), "mv");
        assert_eq!(strict_exec.distance_type(), DistanceType::Cosine);
        assert_eq!(strict_exec.scoring_column(), Some(scoring_col.as_str()));
        assert_eq!(
            strict_exec.schema().metadata().get("custom_key"),
            Some(&"custom_val".to_string())
        );

        let strict_dyn: Arc<dyn ExecutionPlan> = strict_exec.clone();
        #[allow(deprecated)]
        let rebuilt = strict_exec.with_new_children(vec![mem2.clone()]).unwrap();
        assert!(!Arc::ptr_eq(&rebuilt, &strict_dyn));
        assert_eq!(rebuilt.schema(), strict_dyn.schema());
        let rebuilt_exec = (rebuilt.as_ref() as &dyn std::any::Any)
            .downcast_ref::<MemWalEligibleVectorsExec>()
            .unwrap();
        assert!(rebuilt_exec.is_strict_multivector());
        assert_eq!(rebuilt_exec.column(), "mv");
        assert_eq!(rebuilt_exec.distance_type(), DistanceType::Cosine);
        assert_eq!(rebuilt_exec.scoring_column(), Some(scoring_col.as_str()));

        let ctx = SessionContext::new();
        let out = collect(rebuilt, ctx.task_ctx()).await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>()
                .values(),
            &[300]
        );
        assert_eq!(
            out[0].schema().metadata().get("custom_key"),
            Some(&"custom_val".to_string())
        );
        let scored_list = out[0]
            .column_by_name(&scoring_col)
            .unwrap()
            .as_list::<i32>();
        assert_eq!(
            scored_list
                .values()
                .as_fixed_size_list()
                .values()
                .null_count(),
            0
        );

        // 2. Strict in-place mode (`scoring_column = None`) via exec `with_new_children` & batch helper:
        let inplace_exec = Arc::new(
            MemWalEligibleVectorsExec::try_new_multivector(
                mem.clone(),
                "mv".to_string(),
                DistanceType::Cosine,
                None,
            )
            .unwrap(),
        );
        assert!(inplace_exec.is_strict_multivector());
        assert_eq!(inplace_exec.scoring_column(), None);
        let inplace_dyn: Arc<dyn ExecutionPlan> = inplace_exec.clone();
        #[allow(deprecated)]
        let inplace_rebuilt = inplace_exec.with_new_children(vec![mem2.clone()]).unwrap();
        assert!(!Arc::ptr_eq(&inplace_rebuilt, &inplace_dyn));
        assert_eq!(inplace_rebuilt.schema(), inplace_dyn.schema());
        let inplace_rebuilt_exec = (inplace_rebuilt.as_ref() as &dyn std::any::Any)
            .downcast_ref::<MemWalEligibleVectorsExec>()
            .unwrap();
        assert!(inplace_rebuilt_exec.is_strict_multivector());
        assert_eq!(inplace_rebuilt_exec.scoring_column(), None);

        let inplace_out = collect(inplace_rebuilt, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            inplace_out[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>()
                .values(),
            &[300]
        );
        let inplace_scored = inplace_out[0]
            .column_by_name("mv")
            .unwrap()
            .as_list::<i32>();
        assert_eq!(
            inplace_scored
                .values()
                .as_fixed_size_list()
                .values()
                .null_count(),
            0
        );
        let direct_inplace =
            filter_multivector_batch(&batch, "mv", DistanceType::Cosine, None).unwrap();
        assert_eq!(
            direct_inplace
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>()
                .values(),
            &[30]
        );

        // 3. Native MemWAL multivector exec (`CosineZeroFill`, `include_rowid_nulls: true`):
        //    retains doc 1 ([null(7.0), 2.0] -> scored as [0.0, 2.0] with valid `_rowid`),
        //    drops docs 2 & 3 (NULL `_rowid`), and `is_strict_multivector()` MUST be `false`
        //    both before and after `with_new_children` so remote codecs cannot incorrectly serialize it!
        let native_mv = Arc::new(
            MemWalEligibleVectorsExec::try_new_internal(
                mem.clone(),
                "mv".to_string(),
                DistanceType::Cosine,
                EligibilityMode::Multivector {
                    scoring_column: Some(scoring_col.clone()),
                    item_field,
                },
                true,
                ChildNullPolicy::CosineZeroFill,
            )
            .unwrap(),
        );
        assert!(!native_mv.is_strict_multivector());
        let native_dyn: Arc<dyn ExecutionPlan> = native_mv.clone();
        #[allow(deprecated)]
        let native_rebuilt = native_mv.with_new_children(vec![mem2]).unwrap();
        assert!(!Arc::ptr_eq(&native_rebuilt, &native_dyn));
        assert_eq!(native_rebuilt.schema(), native_dyn.schema());
        let native_rebuilt_exec = (native_rebuilt.as_ref() as &dyn std::any::Any)
            .downcast_ref::<MemWalEligibleVectorsExec>()
            .unwrap();
        assert!(!native_rebuilt_exec.is_strict_multivector());
        assert_eq!(
            native_rebuilt_exec.scoring_column(),
            Some(scoring_col.as_str())
        );

        let native_out = collect(native_rebuilt, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            native_out[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>()
                .values(),
            &[100]
        );
        let native_scored = native_out[0]
            .column_by_name(&scoring_col)
            .unwrap()
            .as_list::<i32>();
        let query = Float32Array::from(vec![0.0f32, 1.0]);
        let dists = DistanceType::Cosine
            .multivec(&query, native_scored)
            .unwrap();
        assert!(
            dists[0].abs() < 1e-5,
            "native Cosine must score [null(7.0), 2.0] as [0.0, 2.0] (distance 0.0 vs [0,1]), got {}",
            dists[0]
        );

        // 4. Native MemWAL single-vector exec (`try_new`): `is_strict_multivector()` MUST be
        //    `false` before and after `with_new_children`, retaining partial-null Cosine row with
        //    valid `_rowid` while dropping NULL `_rowid` rows from the replacement child.
        let single_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(lance_core::ROW_ID, DataType::UInt64, true),
            Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]));
        let single_vals = Float32Array::new(
            ScalarBuffer::from(vec![7.0f32, 2.0, 7.0, 2.0, 1.0, 2.0]),
            Some(NullBuffer::from(vec![false, true, false, true, true, true])),
        );
        let single_fsl = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            2,
            Arc::new(single_vals),
            None,
        );
        let single_batch1 = RecordBatch::try_new(
            single_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![11, 21, 31])),
                Arc::new(UInt64Array::from(vec![Some(1), None, None])),
                Arc::new(single_fsl.clone()),
            ],
        )
        .unwrap();
        let single_batch2 = RecordBatch::try_new(
            single_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![101, 201, 301])),
                Arc::new(UInt64Array::from(vec![Some(101), None, None])),
                Arc::new(single_fsl),
            ],
        )
        .unwrap();
        let single_mem1: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[vec![single_batch1]], single_schema.clone(), None)
                .unwrap();
        let single_mem2: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[vec![single_batch2]], single_schema, None).unwrap();
        let native_single = Arc::new(
            MemWalEligibleVectorsExec::try_new_internal(
                single_mem1,
                "vec".to_string(),
                DistanceType::Cosine,
                EligibilityMode::SingleVector,
                true,
                ChildNullPolicy::CosineZeroFill,
            )
            .unwrap(),
        );
        assert!(!native_single.is_strict_multivector());
        assert_eq!(native_single.column(), "vec");
        assert_eq!(native_single.distance_type(), DistanceType::Cosine);
        assert_eq!(native_single.scoring_column(), None);

        let single_dyn: Arc<dyn ExecutionPlan> = native_single.clone();
        #[allow(deprecated)]
        let single_rebuilt = native_single.with_new_children(vec![single_mem2]).unwrap();
        assert!(!Arc::ptr_eq(&single_rebuilt, &single_dyn));
        assert_eq!(single_rebuilt.schema(), single_dyn.schema());
        let single_rebuilt_exec = (single_rebuilt.as_ref() as &dyn std::any::Any)
            .downcast_ref::<MemWalEligibleVectorsExec>()
            .unwrap();
        assert!(!single_rebuilt_exec.is_strict_multivector());
        assert_eq!(single_rebuilt_exec.column(), "vec");
        assert_eq!(single_rebuilt_exec.distance_type(), DistanceType::Cosine);
        assert_eq!(single_rebuilt_exec.scoring_column(), None);

        let single_out = collect(single_rebuilt, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            single_out[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>()
                .values(),
            &[101]
        );
    }

    #[tokio::test]
    async fn test_inplace_multivector_invalidates_ordering_and_hash_partitioning() {
        use arrow_array::{
            Array, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch,
            cast::AsArray, types::Int32Type,
        };
        use arrow_buffer::OffsetBuffer;
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
        use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr, expressions::Column};
        use datafusion::physical_optimizer::{
            PhysicalOptimizerRule, ensure_requirements::EnsureRequirements,
        };
        use datafusion::physical_plan::{
            ExecutionPlan, Partitioning, collect, repartition::RepartitionExec,
            sorts::sort::SortExec,
        };
        use datafusion::prelude::SessionContext;
        use lance_linalg::distance::DistanceType;

        let tokens = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            2,
            Arc::new(Float32Array::from(vec![0.0, 0.0, 9.0, 0.0, 1.0, 0.0])),
            None,
        );
        let docs = ListArray::new(
            Arc::new(Field::new("item", tokens.data_type().clone(), false)),
            OffsetBuffer::new(vec![0_i32, 2, 3].into()),
            Arc::new(tokens),
            None,
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("mv", docs.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(docs)],
        )
        .unwrap();
        let ordering = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new(
            "mv", 1,
        )))])
        .unwrap();
        let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)
            .unwrap()
            .try_with_sort_information(vec![ordering.clone()])
            .unwrap();
        let sorted: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(source);

        // Separate scoring column control preserves original `mv` values.
        let control: Arc<dyn ExecutionPlan> = Arc::new(
            super::MemWalEligibleVectorsExec::try_new_multivector(
                sorted.clone(),
                "mv".into(),
                DistanceType::Cosine,
                Some("scored".into()),
            )
            .unwrap(),
        );
        let scored_order = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(
            Column::new("scored", 2),
        ))])
        .unwrap();
        let control: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(scored_order, control));
        let control = EnsureRequirements::new()
            .optimize(control, &Default::default())
            .unwrap();
        let ctx = SessionContext::new();
        let control_batches = collect(control, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            control_batches[0]
                .column(0)
                .as_primitive::<Int32Type>()
                .values(),
            &[2, 1]
        );

        // In-place filtering mutates `mv` (`[[0,0],[9,0]]` -> `[[9,0]]`), so it MUST
        // clear inherited ordering and `EnsureRequirements` MUST retain the downstream sort.
        let filtered: Arc<dyn ExecutionPlan> = Arc::new(
            super::MemWalEligibleVectorsExec::try_new_multivector(
                sorted.clone(),
                "mv".into(),
                DistanceType::Cosine,
                None,
            )
            .unwrap(),
        );
        assert!(
            filtered
                .properties()
                .eq_properties
                .output_ordering()
                .is_none()
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(ordering, filtered));
        let optimized = EnsureRequirements::new()
            .optimize(plan.clone(), &Default::default())
            .unwrap();
        let plain = collect(plan, ctx.task_ctx()).await.unwrap();
        let optimized_batches = collect(optimized, ctx.task_ctx()).await.unwrap();
        let ids = |batches: &[RecordBatch]| {
            batches
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<Int32Type>().values().to_vec())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&plain), vec![2, 1]);
        assert_eq!(
            ids(&optimized_batches),
            vec![2, 1],
            "optimizer must retain the sort after in-place token mutation"
        );

        // In-place filtering MUST also invalidate inherited Hash partitioning while
        // preserving partition count; separate scoring-column mode preserves Hash partitioning.
        let hashed_input: Arc<dyn ExecutionPlan> = Arc::new(
            RepartitionExec::try_new(
                sorted,
                Partitioning::Hash(vec![Arc::new(Column::new("mv", 1))], 2),
            )
            .unwrap(),
        );
        let inplace_hashed = super::MemWalEligibleVectorsExec::try_new_multivector(
            hashed_input.clone(),
            "mv".into(),
            DistanceType::Cosine,
            None,
        )
        .unwrap();
        assert!(matches!(
            inplace_hashed.properties().partitioning,
            Partitioning::UnknownPartitioning(2)
        ));
        let scored_hashed = super::MemWalEligibleVectorsExec::try_new_multivector(
            hashed_input,
            "mv".into(),
            DistanceType::Cosine,
            Some("scored".into()),
        )
        .unwrap();
        assert!(matches!(
            scored_hashed.properties().partitioning,
            Partitioning::Hash(_, 2)
        ));
    }
}
