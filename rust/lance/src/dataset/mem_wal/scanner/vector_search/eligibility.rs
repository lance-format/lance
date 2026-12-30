// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector row-eligibility and finite-distance filtering around flat KNN / exact
//! refinement in MemWAL `LsmVectorSearchPlanner`.

use std::sync::Arc;

use arrow_array::{BooleanArray, FixedSizeListArray, cast::AsArray};
use lance_linalg::distance::DistanceType;

use crate::dataset::mem_wal::hnsw::{HnswElement, all_fsl_rows_eligible, is_fsl_row_eligible};
use arrow_schema::SchemaRef;
use datafusion::physical_plan::ExecutionPlan;
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::{Error, Result};

fn floating_eligible_mask<T: HnswElement>(
    fsl: &FixedSizeListArray,
    dim: usize,
    distance_type: DistanceType,
) -> Option<BooleanArray> {
    use arrow_array::Array;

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

/// Compute a row-eligibility mask for a `FixedSizeListArray` under `distance_type`,
/// returning `Ok(None)` when every row in `fsl` is eligible (zero-copy fast path)
/// and `Ok(Some(mask))` when one or more rows must be excluded.
///
/// Matches `IvfTransformer::with_sq` and `coverage_gaps`:
/// - `Cosine`: `normalize_fsl` drops component nulls and requires finite normalized
///   values (non-zero finite norm, no `NaN`/`±inf`).
/// - Other metrics (`L2`, `Dot`, `Hamming`): outer and child slots must be valid
///   and all floating-point components must be finite.
pub fn eligible_fsl_mask(
    fsl: &FixedSizeListArray,
    distance_type: DistanceType,
) -> Result<Option<BooleanArray>> {
    use arrow_array::Array;
    use arrow_array::types::{Float16Type, Float32Type, Int8Type, UInt8Type};
    use arrow_schema::DataType;

    if fsl.is_empty() {
        return Ok(None);
    }
    let dim = fsl.value_length() as usize;
    if dim == 0 {
        return Ok(Some(BooleanArray::from(vec![false; fsl.len()])));
    }

    match fsl.value_type() {
        DataType::Float16 if distance_type == DistanceType::Cosine => {
            let mask = floating_eligible_mask::<Float16Type>(fsl, dim, distance_type);
            Ok(mask)
        }
        DataType::Float32 => Ok(floating_eligible_mask::<Float32Type>(
            fsl,
            dim,
            distance_type,
        )),
        DataType::Float16 | DataType::Float64 => {
            let mask = if distance_type == DistanceType::Cosine {
                let normalized = lance_linalg::kernels::normalize_fsl(fsl)?;
                lance_index::vector::utils::is_finite(&normalized)
            } else {
                lance_index::vector::utils::is_finite(fsl)
            };
            Ok((mask.true_count() != fsl.len()).then_some(mask))
        }
        DataType::UInt8 => {
            let values = fsl.values().as_primitive::<UInt8Type>();
            let child_nulls = values.nulls();
            let data = values.values();
            let mask = BooleanArray::from_iter((0..fsl.len()).map(|row| {
                if !fsl.is_valid(row) {
                    return Some(false);
                }
                let start = row * dim;
                let end = start + dim;
                if distance_type != DistanceType::Cosine
                    && let Some(nulls) = child_nulls
                    && !(start..end).all(|i| nulls.is_valid(i))
                {
                    return Some(false);
                }
                if distance_type == DistanceType::Cosine {
                    Some(data[start..end].iter().any(|&x| x != 0))
                } else {
                    Some(true)
                }
            }));
            Ok((mask.true_count() != fsl.len()).then_some(mask))
        }
        DataType::Int8 => {
            let values = fsl.values().as_primitive::<Int8Type>();
            let child_nulls = values.nulls();
            let data = values.values();
            let mask = BooleanArray::from_iter((0..fsl.len()).map(|row| {
                if !fsl.is_valid(row) {
                    return Some(false);
                }
                let start = row * dim;
                let end = start + dim;
                if distance_type != DistanceType::Cosine
                    && let Some(nulls) = child_nulls
                    && !(start..end).all(|i| nulls.is_valid(i))
                {
                    return Some(false);
                }
                if distance_type == DistanceType::Cosine {
                    Some(data[start..end].iter().any(|&x| x != 0))
                } else {
                    Some(true)
                }
            }));
            Ok((mask.true_count() != fsl.len()).then_some(mask))
        }
        _ => Ok(None),
    }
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
    use arrow_schema::DataType;
    use datafusion::common::tree_node::{Transformed, TreeNode};
    use datafusion::error::DataFusionError;
    use datafusion::physical_plan::replace_children_if_necessary;

    use crate::io::exec::{KNNVectorDistanceExec, knn::KnnBatchParams};

    plan.transform_up(|node| {
        let Some(knn_exec) =
            (node.as_ref() as &dyn std::any::Any).downcast_ref::<KNNVectorDistanceExec>()
        else {
            return Ok(Transformed::no(node));
        };

        let multivector_item = resolve_field_in_schema(
            knn_exec.input.schema().as_ref(),
            &knn_exec.column,
        )
        .and_then(|field| match field.data_type() {
            DataType::List(item) if matches!(item.data_type(), DataType::FixedSizeList(_, _)) => {
                Some(item.clone())
            }
            _ => None,
        });

        if let Some(item_field) = multivector_item {
            let mut scoring_col = "__lance_memwal_eligible_multivec".to_string();
            let mut suffix = 0usize;
            while knn_exec
                .input
                .schema()
                .column_with_name(&scoring_col)
                .is_some()
                || knn_exec.schema().column_with_name(&scoring_col).is_some()
            {
                suffix += 1;
                scoring_col = format!("__lance_memwal_eligible_multivec_{suffix}");
            }
            let mv_scoring = MultivectorScoringColumn {
                scoring_column: scoring_col.clone(),
                item_field,
            };
            let filtered_input: Arc<dyn ExecutionPlan> = Arc::new(
                MemWalEligibleVectorsExec::try_new(
                    knn_exec.input.clone(),
                    knn_exec.column.clone(),
                    knn_exec.distance_type,
                    Some(mv_scoring),
                )
                .map_err(|e| DataFusionError::External(Box::new(e)))?,
            );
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
            let filtered_input: Arc<dyn ExecutionPlan> = Arc::new(
                MemWalEligibleVectorsExec::try_new(
                    knn_exec.input.clone(),
                    knn_exec.column.clone(),
                    knn_exec.distance_type,
                    None,
                )
                .map_err(|e| DataFusionError::External(Box::new(e)))?,
            );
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
struct MultivectorScoringColumn {
    scoring_column: String,
    item_field: arrow_schema::FieldRef,
}

#[derive(Debug)]
struct MemWalEligibleVectorsExec {
    input: Arc<dyn ExecutionPlan>,
    column: String,
    distance_type: lance_linalg::distance::DistanceType,
    multivector_scoring: Option<MultivectorScoringColumn>,
    output_schema: SchemaRef,
    properties: Arc<datafusion::physical_plan::PlanProperties>,
}

impl MemWalEligibleVectorsExec {
    fn try_new(
        input: Arc<dyn ExecutionPlan>,
        column: String,
        distance_type: lance_linalg::distance::DistanceType,
        multivector_scoring: Option<MultivectorScoringColumn>,
    ) -> Result<Self> {
        use arrow_schema::{DataType, Field};
        use datafusion::physical_expr::EquivalenceProperties;

        let (output_schema, properties) = match &multivector_scoring {
            None => (input.schema(), input.properties().clone()),
            Some(mv) => {
                let schema =
                    Arc::new(input.schema().as_ref().clone().try_with_column(Field::new(
                        &mv.scoring_column,
                        DataType::List(mv.item_field.clone()),
                        true,
                    ))?);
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
            multivector_scoring,
            output_schema,
            properties,
        })
    }

    fn resolve_vector_with_parent_nulls(
        batch: &arrow_array::RecordBatch,
        column: &str,
    ) -> datafusion::error::Result<(arrow_array::ArrayRef, Option<arrow_buffer::NullBuffer>)> {
        resolve_vector_with_parent_nulls(batch, column)
    }

    fn filter_multivector_batch(
        batch: arrow_array::RecordBatch,
        vectors: arrow_array::ArrayRef,
        parent_nulls: Option<arrow_buffer::NullBuffer>,
        distance_type: lance_linalg::distance::DistanceType,
        mv: &MultivectorScoringColumn,
        output_schema: &SchemaRef,
    ) -> datafusion::error::Result<arrow_array::RecordBatch> {
        use arrow_array::{
            Array, BooleanArray, ListArray, RecordBatch, UInt32Array, cast::AsArray,
        };
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use arrow_schema::{DataType, Field};
        use datafusion::error::DataFusionError;

        let list = vectors.as_list::<i32>();
        let combined_nulls = NullBuffer::union(parent_nulls.as_ref(), list.nulls());
        let offsets = list.value_offsets();
        let start_tok = offsets[0] as usize;
        let end_tok = offsets[list.len()] as usize;
        if start_tok == end_tok {
            return Ok(RecordBatch::new_empty(output_schema.clone()));
        }

        let flat_tokens = list.values().slice(start_tok, end_tok - start_tok);
        let fsl = flat_tokens.as_fixed_size_list();
        let token_mask = eligible_fsl_mask(fsl, distance_type)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let scoring_field = Field::new(
            &mv.scoring_column,
            DataType::List(mv.item_field.clone()),
            true,
        );

        // Fast path: all outer rows valid, every document non-empty, and all tokens eligible.
        if token_mask.is_none()
            && combined_nulls.as_ref().is_none_or(|n| n.null_count() == 0)
            && offsets.windows(2).all(|w| w[0] < w[1])
        {
            return batch
                .try_with_column(scoring_field, Arc::new(list.clone()))
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None));
        }

        let (doc_keep, kept_token_indices, new_offsets) = collect_eligible_multivector_indices(
            offsets,
            start_tok,
            end_tok,
            combined_nulls.as_ref(),
            token_mask.as_ref(),
        )?;

        if kept_token_indices.is_empty() {
            return Ok(RecordBatch::new_empty(output_schema.clone()));
        }

        let filtered_batch = if doc_keep.iter().all(|&k| k) {
            batch
        } else {
            let keep_mask = BooleanArray::from(doc_keep);
            arrow::compute::filter_record_batch(&batch, &keep_mask)
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?
        };
        let filtered_tokens = arrow_select::take::take(
            flat_tokens.as_ref(),
            &UInt32Array::from(kept_token_indices),
            None,
        )
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
        let eligible_list = ListArray::new(
            mv.item_field.clone(),
            OffsetBuffer::new(new_offsets.into()),
            filtered_tokens,
            None,
        );
        filtered_batch
            .try_with_column(scoring_field, Arc::new(eligible_list))
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }

    fn filter_batch(
        batch: arrow_array::RecordBatch,
        column: &str,
        distance_type: lance_linalg::distance::DistanceType,
        multivector_scoring: Option<&MultivectorScoringColumn>,
        output_schema: &SchemaRef,
    ) -> datafusion::error::Result<arrow_array::RecordBatch> {
        use arrow_array::{Array, RecordBatch, cast::AsArray, make_array};
        use arrow_buffer::NullBuffer;
        use arrow_schema::DataType;
        use datafusion::error::DataFusionError;

        if batch.num_rows() == 0 {
            return if batch.schema() == *output_schema {
                Ok(batch)
            } else {
                Ok(RecordBatch::new_empty(output_schema.clone()))
            };
        }
        let (vectors, parent_nulls) = Self::resolve_vector_with_parent_nulls(&batch, column)?;
        if let Some(mv) = multivector_scoring {
            return Self::filter_multivector_batch(
                batch,
                vectors,
                parent_nulls,
                distance_type,
                mv,
                output_schema,
            );
        }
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
        let mask = eligible_fsl_mask(fsl, distance_type)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        match mask {
            None => Ok(batch),
            Some(mask) => arrow::compute::filter_record_batch(&batch, &mask)
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None)),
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

/// Resolve a top-level or nested struct vector column in `batch`, unioning any
/// `_rowid` and ancestor struct nulls into the returned parent null bitmap.
pub(in crate::dataset::mem_wal) fn resolve_vector_with_parent_nulls(
    batch: &arrow_array::RecordBatch,
    column: &str,
) -> datafusion::error::Result<(arrow_array::ArrayRef, Option<arrow_buffer::NullBuffer>)> {
    use arrow_array::Array;
    use arrow_buffer::NullBuffer;
    use datafusion::error::DataFusionError;

    let mut acc_nulls = batch
        .column_by_name(lance_core::ROW_ID)
        .and_then(|rowids| rowids.nulls().cloned());

    if let Some(col) = batch.column_by_name(column) {
        return Ok((col.clone(), acc_nulls));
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
        write!(
            f,
            "MemWalEligibleVectorsExec: column={}, metric={}",
            self.column, self.distance_type
        )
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
            return Err(datafusion::error::DataFusionError::Internal(
                "MemWalEligibleVectorsExec requires exactly one child".to_string(),
            ));
        }
        Ok(Arc::new(
            Self::try_new(
                children.pop().expect("length checked"),
                self.column.clone(),
                self.distance_type,
                self.multivector_scoring.clone(),
            )
            .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?,
        ))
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
        let mv_scoring = self.multivector_scoring.clone();
        let stream = self
            .input
            .execute(partition, context)?
            .map(move |batch_res| {
                batch_res.and_then(|batch| {
                    Self::filter_batch(
                        batch,
                        &column,
                        distance_type,
                        mv_scoring.as_ref(),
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
        let mut mt1 = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        let mut mt1_indexes = IndexStore::from_specs(&specs, &lance_schema, 32, 4).unwrap();
        mt1_indexes.enable_pk_index(&[("id".to_string(), 0)]);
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
        let mut mt2 = MemTable::new(schema.clone(), 2, vec![0]).unwrap();
        let mut mt2_indexes = IndexStore::from_specs(&specs, &lance_schema, 32, 4).unwrap();
        mt2_indexes.enable_pk_index(&[("id".to_string(), 0)]);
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
        mt3_index_store.enable_pk_index(&[("id".to_string(), 0)]);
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
}
