// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::ArrayData;
use arrow::datatypes::DataType;
use arrow_array::new_empty_array;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, RecordBatch, cast::AsArray};
use arrow_buffer::{Buffer, MutableBuffer};
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance_arrow::DataTypeExt;
use lance_core::datatypes::Schema;
use lance_index::IndexType;
use lance_linalg::{distance::DistanceType, kernels::normalize_arrow};
use log::{info, warn};
use rand::rngs::SmallRng;
use rand::seq::{IteratorRandom, SliceRandom};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use roaring::RoaringTreemap;
use tokio::sync::Mutex;

use crate::dataset::{Dataset, ProjectionRequest, TakeBuilder, row_offsets_to_row_addresses};
use crate::{Error, Result};

// Target the vector payload size, independently of the storage block size.
const TRAINING_SAMPLE_BATCH_BYTES: usize = 64 * 1024 * 1024;

// Upper bound on decoded vector bytes prefetched ahead of `values_buf`.
// Keeping this at 2 GiB (32 x 64 MiB chunks) spans ~14+ fragments in parallel
// to saturate 25 Gbps cloud S3 links while preventing high-`io_parallelism`
// workers from holding 4+ GiB of prefetched chunks alongside `values_buf`.
const MAX_TRAINING_SAMPLE_PREFETCH_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Bytes of the column [`sample_fsl_uniform`] may scan per sampled row to read
/// the sample with one scan instead of `take`, see [`sample_fsl_by_scan`].
///
/// `take` pays for every sampled row, a scan for every byte of the column, so
/// the narrower the rows the sparser the sample a scan wins at. With the data
/// in memory on a 96-vCPU host, taking a row costs as long as scanning 63 KiB
/// of 1,024-dim and 44 KiB of 128-dim `f32` vectors; this stays below both.
const DENSE_SAMPLE_SCAN_BYTES_PER_ROW: usize = 32 * 1024;

/// Rows of a training sample one parallel task checks for non-finite values.
const FINITE_CHECK_ROWS: usize = 8192;

/// Whether to read `sample_rows` of `num_rows` rows `byte_width` wide with one
/// scan rather than `take`.
fn samples_by_scan(num_rows: usize, sample_rows: usize, byte_width: usize) -> bool {
    num_rows.saturating_mul(byte_width)
        <= sample_rows.saturating_mul(DENSE_SAMPLE_SCAN_BYTES_PER_ROW)
}

/// Bound each training read to about 64 MiB of fixed-width vector values,
/// shrinking to the constrained cgroup batch budget when `< 2 GiB`.
/// A vector wider than the target still needs one complete row per batch.
fn training_sample_batch_rows_for_limit(
    byte_width: usize,
    memory_limit: Option<u64>,
) -> Result<usize> {
    if byte_width == 0 {
        return Err(Error::invalid_input(
            "Training vector byte width must be greater than zero, got 0".to_string(),
        ));
    }
    let batch_bytes = super::builder::constrained_vector_batch_bytes_for_limit(memory_limit)
        .unwrap_or(TRAINING_SAMPLE_BATCH_BYTES);
    Ok((batch_bytes / byte_width).max(1))
}

fn training_sample_batch_rows(byte_width: usize) -> Result<usize> {
    training_sample_batch_rows_for_limit(
        byte_width,
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
}

/// Budget prefetched vector values to the smaller of one output sample and a
/// memory-limit-aware prefetch cap, separately from the output buffer itself.
/// Under constrained cgroups (`< 2 GiB`), keep readahead at 1 so prefetch does
/// not stack multiple raw chunks alongside `values_buf`.
fn training_sample_readahead_for_limit(
    sample_size: usize,
    byte_width: usize,
    io_parallelism: usize,
    memory_limit: Option<u64>,
) -> Result<usize> {
    let sample_bytes = sample_size.checked_mul(byte_width).ok_or_else(|| {
        Error::invalid_input(format!(
            "Training sample byte size overflows usize: sample_size={sample_size}, byte_width={byte_width}"
        ))
    })?;
    if super::builder::constrained_vector_batch_bytes_for_limit(memory_limit).is_some() {
        return Ok(1);
    }
    // Reserve `sample_bytes` for the materialized output buffer first, then
    // budget prefetched chunks to `headroom / 20` (clamped to `[64 MiB, 2 GiB]`).
    // Under tight cgroups (e.g. 10 GiB with a 3.66 GiB sample), this keeps
    // readahead conservative (5 chunks, ~7.4 GiB peak), while ample cgroups
    // (e.g. 48 GiB / 80 GiB) retain the full 2 GiB (32-chunk) cloud pipeline.
    let memory_cap = memory_limit.map_or(MAX_TRAINING_SAMPLE_PREFETCH_BYTES, |limit| {
        let headroom = limit.saturating_sub(sample_bytes as u64);
        (headroom / 20).clamp(
            TRAINING_SAMPLE_BATCH_BYTES as u64,
            MAX_TRAINING_SAMPLE_PREFETCH_BYTES as u64,
        ) as usize
    });
    let prefetch_budget = sample_bytes.min(memory_cap);
    Ok(io_parallelism
        .min((prefetch_budget / TRAINING_SAMPLE_BATCH_BYTES).max(1))
        .max(1))
}

fn training_sample_readahead(
    sample_size: usize,
    byte_width: usize,
    io_parallelism: usize,
) -> Result<usize> {
    training_sample_readahead_for_limit(
        sample_size,
        byte_width,
        io_parallelism,
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
}

/// Sets how many consecutive rows each random draw of a FixedSizeList IVF
/// training sample reads. Unset or `1` samples rows independently. A larger
/// value reads the same number of rows as contiguous runs, which object storage
/// serves in about one request per run, at the cost of a sample correlated
/// within a run. Quantizer samples are too small to stay representative in
/// runs, so they always draw independent rows.
const IVF_TRAINING_SAMPLE_BLOCK_ROWS_ENV: &str = "LANCE_IVF_TRAINING_SAMPLE_BLOCK_ROWS";

/// Parse the value of [`IVF_TRAINING_SAMPLE_BLOCK_ROWS_ENV`]; `None` means unset.
fn parse_ivf_training_sample_block_rows(raw: Option<&str>) -> Result<usize> {
    let Some(raw) = raw else {
        return Ok(1);
    };
    raw.parse::<usize>()
        .ok()
        .filter(|block_rows| *block_rows > 0)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "{IVF_TRAINING_SAMPLE_BLOCK_ROWS_ENV} must be a positive integer, got '{raw}'"
            ))
        })
}

fn ivf_training_sample_block_rows() -> Result<usize> {
    parse_ivf_training_sample_block_rows(
        std::env::var(IVF_TRAINING_SAMPLE_BLOCK_ROWS_ENV)
            .ok()
            .as_deref(),
    )
}

/// Returns true when the leaf field or any enclosing parent struct along
/// `column` is nullable in `schema`.
pub(crate) fn field_path_is_nullable(schema: &Schema, column: &str) -> bool {
    if let Some(field) = schema.fields.iter().find(|f| f.name == column) {
        return field.nullable;
    }
    let Ok(parts) = lance_core::datatypes::parse_field_path(column) else {
        return schema.field(column).is_none_or(|f| f.nullable);
    };
    let Some((root, rest)) = parts.split_first() else {
        return true;
    };
    let Some(mut field) = schema.fields.iter().find(|f| f.name == *root) else {
        return true;
    };
    if field.nullable {
        return true;
    }
    for part in rest {
        let Some(child) = field.children.iter().find(|c| c.name == *part) else {
            return true;
        };
        if child.nullable {
            return true;
        }
        field = child;
    }
    false
}

/// Helper function to extract a column from a RecordBatch, supporting nested field paths.
///
/// This function handles:
/// - Simple column names: "column"
/// - Nested paths: "parent.child" or "parent.child.grandchild"
/// - Backtick-escaped field names: "parent.`field.with.dots`"
///
/// Any null validity on enclosing `StructArray` parents is unioned onto the
/// returned leaf array so rows under a null parent struct stay null.
pub(crate) fn get_column_from_batch(batch: &RecordBatch, column: &str) -> Result<ArrayRef> {
    // Try to get the column directly first (fast path for simple columns)
    if let Some(col) = batch.column_by_name(column) {
        return Ok(col.clone());
    }

    // Parse the field path using Lance's field path parsing logic
    // This properly handles backtick-escaped field names
    let parts = lance_core::datatypes::parse_field_path(column)
        .map_err(|e| Error::index(format!("Failed to parse field path '{}': {}", column, e)))?;

    if parts.is_empty() {
        return Err(Error::index(format!(
            "Invalid empty field path: {}",
            column
        )));
    }

    // Get the root column
    let mut current_array: ArrayRef = batch
        .column_by_name(&parts[0])
        .ok_or_else(|| {
            Error::index(format!(
                "Column '{}' does not exist in batch (looking for root field '{}')",
                column, parts[0]
            ))
        })?
        .clone();

    let mut validity: Option<arrow_buffer::NullBuffer> = None;

    // Navigate through nested struct fields, propagating enclosing struct nulls
    for part in &parts[1..] {
        let struct_array = current_array
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .ok_or_else(|| {
                Error::index(format!(
                    "Cannot access nested field '{}' in column '{}': parent is not a struct",
                    part, column
                ))
            })?;

        validity = arrow_buffer::NullBuffer::union(validity.as_ref(), struct_array.nulls());

        current_array = struct_array
            .column_by_name(part)
            .ok_or_else(|| {
                Error::index(format!(
                    "Nested field '{}' does not exist in column '{}'",
                    part, column
                ))
            })?
            .clone();
    }

    if validity.is_some() {
        let merged = arrow_buffer::NullBuffer::union(validity.as_ref(), current_array.nulls());
        current_array = match current_array.data_type().clone() {
            DataType::FixedSizeList(field, size) => {
                let fsl = current_array.as_fixed_size_list();
                let values = if fsl.offset() == 0 {
                    fsl.values().clone()
                } else {
                    fsl.values()
                        .slice(fsl.offset() * size as usize, fsl.len() * size as usize)
                };
                Arc::new(FixedSizeListArray::try_new(field, size, values, merged)?)
            }
            DataType::List(field) => {
                let list = current_array.as_list::<i32>();
                let offsets = list.offsets().slice(list.offset(), list.len());
                Arc::new(arrow_array::ListArray::try_new(
                    field,
                    offsets,
                    list.values().clone(),
                    merged,
                )?)
            }
            _ => {
                let owned = if current_array.offset() == 0 {
                    current_array
                } else {
                    arrow::compute::concat(&[current_array.as_ref()])?
                };
                arrow_array::make_array(owned.to_data().into_builder().nulls(merged).build()?)
            }
        };
    }

    Ok(current_array)
}

const MIN_MULTIVECTOR_SAMPLE_BYTES: usize = 64 * 1024 * 1024;

/// Approximate bytes of one multivector row of `data_type` holding `vectors_per_row` vectors.
pub(crate) fn multivector_row_bytes(
    data_type: &arrow::datatypes::DataType,
    vectors_per_row: usize,
) -> Result<usize> {
    let dim = infer_vector_dim(data_type)?;
    let element_bytes = infer_vector_element_type(data_type)?
        .primitive_width()
        .unwrap_or(4);
    Ok((vectors_per_row * dim * element_bytes).max(1))
}

fn rng_from_seed(seed: Option<u64>) -> SmallRng {
    seed.map_or_else(SmallRng::from_os_rng, SmallRng::seed_from_u64)
}

pub(crate) async fn estimate_multivector_vectors_per_row(
    dataset: &Dataset,
    column: &str,
    num_rows: usize,
    fragments: Option<&[u32]>,
) -> Result<usize> {
    estimate_multivector_vectors_per_row_with_seed(dataset, column, num_rows, fragments, None).await
}

async fn estimate_multivector_vectors_per_row_with_seed(
    dataset: &Dataset,
    column: &str,
    num_rows: usize,
    fragments: Option<&[u32]>,
    rng_seed: Option<u64>,
) -> Result<usize> {
    if num_rows == 0 {
        return Ok(1030);
    }

    let projection = dataset.schema().project(&[column])?;
    let mut rng = rng_seed.map(SmallRng::seed_from_u64);

    // Try a few random samples first (fast path). The first is one row, which
    // sizes the rest so a sample of large rows stays near
    // MIN_MULTIVECTOR_SAMPLE_BYTES.
    let mut sample_rows = 1;
    for _ in 0..8 {
        let take_rows = sample_rows.min(num_rows);
        let batch = if let Some(rng) = rng.as_mut() {
            let offsets = generate_random_indices_with_rng(num_rows, take_rows, rng);
            dataset
                .take_offsets(&offsets, &projection, fragments)
                .await?
        } else {
            dataset.sample(take_rows, &projection, fragments).await?
        };
        let array = get_column_from_batch(&batch, column)?;
        let list_array = array.as_list::<i32>();
        // The mean over the sample, rounded down, so callers sizing a sample
        // by it read at least as many vectors as they asked for.
        let lengths = (0..list_array.len())
            .filter(|&i| !list_array.is_null(i))
            .map(|i| list_array.value_length(i) as usize)
            .filter(|&len| len > 0);
        let (rows, vectors) = lengths.fold((0_usize, 0_usize), |(rows, vectors), len| {
            (rows + 1, vectors + len)
        });
        if vectors == 0 {
            // Null and empty rows say nothing about the size of the others.
            continue;
        }
        let per_row = (vectors / rows).max(1);
        let affordable = (MIN_MULTIVECTOR_SAMPLE_BYTES
            / multivector_row_bytes(list_array.data_type(), per_row)?)
        .clamp(1, 64);
        if sample_rows >= affordable.min(num_rows) {
            return Ok(per_row);
        }
        sample_rows = affordable;
    }

    // Fallback: scan a small prefix to find a non-null example. This avoids rare
    // flakiness when values are extremely sparse. One row at a time: nothing
    // is known yet about how large a row is.
    let mut scanner = dataset.scan();
    scanner.project(&[column])?;
    if let Some(fragments) = fragments {
        scanner.with_fragments(resolve_scan_fragments(dataset, fragments)?);
    }
    let column_expr = lance_datafusion::logical_expr::field_path_to_expr(column)?;
    scanner.filter_expr(column_expr.is_not_null());
    scanner.limit(Some(std::cmp::min(num_rows, 1024) as i64), None)?;
    scanner
        .batch_size(1)
        .batch_readahead(1)
        .fragment_readahead(1);
    let mut batches = scanner.try_into_stream().await?;
    while let Some(batch) = batches.try_next().await? {
        let array = get_column_from_batch(&batch, column)?;
        let list_array = array.as_list::<i32>();
        if let Some(len) = (0..list_array.len())
            .map(|i| list_array.value_length(i) as usize)
            .find(|&len| len > 0)
        {
            return Ok(len);
        }
    }

    warn!(
        "Could not find a non-empty multivector value for column {}, falling back to n=1030",
        column
    );
    Ok(1030)
}

/// Get the vector dimension of the given column in the schema.
pub fn get_vector_dim(schema: &Schema, column: &str) -> Result<usize> {
    let field = schema.field(column).ok_or(Error::index(format!(
        "Column {} does not exist in schema {}",
        column, schema
    )))?;
    infer_vector_dim(&field.data_type())
}

/// Infer the vector dimension from the given data type.
pub fn infer_vector_dim(data_type: &arrow::datatypes::DataType) -> Result<usize> {
    infer_vector_dim_impl(data_type, false)
}

fn infer_vector_dim_impl(data_type: &arrow::datatypes::DataType, in_list: bool) -> Result<usize> {
    match (data_type, in_list) {
        (arrow::datatypes::DataType::FixedSizeList(_, dim), _) => Ok(*dim as usize),
        (arrow::datatypes::DataType::List(inner), false) => {
            infer_vector_dim_impl(inner.data_type(), true)
        }
        _ => Err(Error::invalid_input(format!(
            "Data type is not a vector (FixedSizeListArray or List<FixedSizeListArray>), but {:?}",
            data_type
        ))),
    }
}

/// Checks whether the given column is with a valid vector type
/// returns the vector type (FixedSizeList for vectors, or List for multivectors),
/// and element type (Float16/Float32/Float64/Int8 or UInt8 for binary vectors).
pub fn get_vector_type(
    schema: &Schema,
    column: &str,
) -> Result<(arrow_schema::DataType, arrow_schema::DataType)> {
    let field = schema.field(column).ok_or(Error::index(format!(
        "column {} does not exist in schema {}",
        column, schema
    )))?;
    Ok((
        field.data_type(),
        infer_vector_element_type(&field.data_type())?,
    ))
}

// Multivector columns use cosine distance for training and index builds.
pub(super) fn vector_shape_supports_metric(
    vector_type: &DataType,
    distance_type: DistanceType,
) -> bool {
    !matches!(vector_type, DataType::List(_)) || distance_type == DistanceType::Cosine
}

/// Returns the default distance type for the given vector element type.
pub fn default_distance_type_for(element_type: &arrow_schema::DataType) -> DistanceType {
    match element_type {
        arrow_schema::DataType::UInt8 => DistanceType::Hamming,
        _ => DistanceType::L2,
    }
}

/// Validate that the distance type is supported by the vector element type.
///
/// This checks distance computation only. It is necessary but not sufficient for
/// building an index; use [`validate_vector_index`] to check build support.
pub fn validate_distance_type_for(
    distance_type: DistanceType,
    element_type: &arrow_schema::DataType,
) -> Result<()> {
    let supported = match element_type {
        arrow_schema::DataType::UInt8 => matches!(distance_type, DistanceType::Hamming),
        arrow_schema::DataType::Int8
        | arrow_schema::DataType::Float16
        | arrow_schema::DataType::Float32
        | arrow_schema::DataType::Float64 => {
            matches!(
                distance_type,
                DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
            )
        }
        _ => false,
    };

    if supported {
        Ok(())
    } else {
        Err(Error::invalid_input(format!(
            "Distance type {} does not support {} vectors",
            distance_type, element_type
        )))
    }
}

/// Validate the column type and distance supported by a vector index build.
///
/// This schema-only check runs before training and can also be used to validate
/// requests before queuing them. Pass the concrete index type (for example,
/// [`IndexType::IvfPq`]), rather than [`IndexType::Vector`]. Other build parameters,
/// such as dimension divisibility and training data size, are checked separately.
///
/// Float16/Float32/Float64 support L2, cosine and dot on all vector index types.
/// UInt8 supports hamming on IVF_FLAT and IVF_HNSW_FLAT. Int8 supports L2 on
/// IVF_PQ/IVF_HNSW_PQ and L2/dot on IVF_RQ/IVF_HNSW_RQ. Multivectors require cosine.
///
/// ```
/// use std::sync::Arc;
/// use arrow_schema::{DataType, Field};
/// use lance::index::vector::utils::validate_vector_index;
/// use lance_index::IndexType;
/// use lance_linalg::distance::DistanceType;
///
/// let column_type = DataType::FixedSizeList(
///     Arc::new(Field::new("item", DataType::Int8, true)), 8,
/// );
/// assert!(validate_vector_index(IndexType::IvfPq, DistanceType::L2, &column_type).is_ok());
/// assert!(validate_vector_index(IndexType::IvfFlat, DistanceType::L2, &column_type).is_err());
/// ```
pub fn validate_vector_index(
    index_type: IndexType,
    distance_type: DistanceType,
    data_type: &DataType,
) -> Result<()> {
    let element_type = infer_vector_element_type(data_type)?;
    if !vector_shape_supports_metric(data_type, distance_type) {
        return Err(Error::invalid_input(format!(
            "{index_type}: multivector type supports only cosine distance, got {distance_type} for {data_type}"
        )));
    }

    let supported = match (&element_type, index_type) {
        (
            DataType::Float16 | DataType::Float32 | DataType::Float64,
            IndexType::IvfFlat
            | IndexType::IvfPq
            | IndexType::IvfSq
            | IndexType::IvfRq
            | IndexType::IvfHnswFlat
            | IndexType::IvfHnswPq
            | IndexType::IvfHnswSq
            | IndexType::IvfHnswRq,
        ) => validate_distance_type_for(distance_type, &element_type).is_ok(),
        (DataType::UInt8, IndexType::IvfFlat | IndexType::IvfHnswFlat) => {
            distance_type == DistanceType::Hamming
        }
        (DataType::Int8, IndexType::IvfPq | IndexType::IvfHnswPq) => {
            distance_type == DistanceType::L2
        }
        (DataType::Int8, IndexType::IvfRq | IndexType::IvfHnswRq) => {
            matches!(distance_type, DistanceType::L2 | DistanceType::Dot)
        }
        _ => false,
    };
    if supported {
        Ok(())
    } else {
        Err(Error::invalid_input(format!(
            "{index_type} does not support the {distance_type} metric for vector column type {data_type}"
        )))
    }
}

/// If the data type is a fixed size list or list of fixed size list return the inner element type
/// and verify it is a supported vector element type.
///
/// Return an error if the data type is any other type. Use [`validate_vector_index`]
/// to check whether a particular index type and distance can build this column.
pub fn infer_vector_element_type(
    data_type: &arrow::datatypes::DataType,
) -> Result<arrow_schema::DataType> {
    infer_vector_element_type_impl(data_type, false)
}

fn infer_vector_element_type_impl(
    data_type: &arrow::datatypes::DataType,
    in_list: bool,
) -> Result<arrow_schema::DataType> {
    match (data_type, in_list) {
        (arrow::datatypes::DataType::FixedSizeList(element_field, _), _) => {
            match element_field.data_type() {
                arrow::datatypes::DataType::Float16
                | arrow::datatypes::DataType::Float32
                | arrow::datatypes::DataType::Float64
                | arrow::datatypes::DataType::UInt8
                | arrow::datatypes::DataType::Int8 => Ok(element_field.data_type().clone()),
                _ => Err(Error::index(format!(
                    "vector element is not expected type (Float16/Float32/Float64/Int8 or UInt8): {:?}",
                    element_field.data_type()
                ))),
            }
        }
        (arrow::datatypes::DataType::List(inner), false) => {
            infer_vector_element_type_impl(inner.data_type(), true)
        }
        _ => Err(Error::invalid_input(format!(
            "Data type is not a vector (FixedSizeListArray or List<FixedSizeListArray>), but {:?}",
            data_type
        ))),
    }
}

async fn count_rows(dataset: &Dataset, fragment_ids: Option<&[u32]>) -> Result<usize> {
    match fragment_ids {
        None => dataset.count_rows(None).await,
        Some(fragment_ids) => dataset.count_rows_in_fragments(fragment_ids).await,
    }
}

/// Maybe sample training data from dataset, specified by column name.
///
/// Returns a [FixedSizeListArray], containing the training dataset.
///
pub async fn maybe_sample_training_data(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    fragment_ids: Option<&[u32]>,
) -> Result<FixedSizeListArray> {
    sample_or_scan_training_data(dataset, column, sample_size_hint, fragment_ids, 1, None).await
}

/// [`maybe_sample_training_data`] for the IVF centroid sample, which honors
/// [`IVF_TRAINING_SAMPLE_BLOCK_ROWS_ENV`].
pub(crate) async fn maybe_sample_ivf_training_data(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    fragment_ids: Option<&[u32]>,
) -> Result<FixedSizeListArray> {
    maybe_sample_ivf_training_data_with_seed(dataset, column, sample_size_hint, fragment_ids, None)
        .await
}

pub(crate) async fn maybe_sample_ivf_training_data_with_seed(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    fragment_ids: Option<&[u32]>,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray> {
    let block_rows = ivf_training_sample_block_rows()?;
    sample_or_scan_training_data(
        dataset,
        column,
        sample_size_hint,
        fragment_ids,
        block_rows,
        rng_seed,
    )
    .await
}

async fn sample_or_scan_training_data(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    fragment_ids: Option<&[u32]>,
    block_rows: usize,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray> {
    let vector_field = dataset.schema().field(column).ok_or(Error::index(format!(
        "Sample training data: column {} does not exist in schema",
        column
    )))?;

    if sample_size_hint == 0 {
        info!("No sampling required, skipping sampling and returning empty array");
        let data_type = vector_field.data_type();
        let dimension = infer_vector_dim(&data_type)?;
        let element_type = infer_vector_element_type(&data_type)?;
        let fsl_type = DataType::FixedSizeList(
            Arc::new(arrow_schema::Field::new("item", element_type, false)),
            dimension as i32,
        );
        return Ok(new_empty_array(&fsl_type).as_fixed_size_list().clone());
    }

    let num_rows = count_rows(dataset, fragment_ids).await?;

    let is_nullable = field_path_is_nullable(dataset.schema(), column);

    let sample_size_hint = match vector_field.data_type() {
        arrow::datatypes::DataType::List(_) => {
            // for multivector, we need `sample_size_hint` vectors for training,
            // but each multivector is a list of vectors, but we don't know how many
            // vectors are in each multivector. Estimate this from a sample of rows.
            // The multivector futures are boxed so they add nothing to the
            // size of an index build's future.
            let vectors_per_row = Box::pin(estimate_multivector_vectors_per_row_with_seed(
                dataset,
                column,
                num_rows,
                fragment_ids,
                rng_seed,
            ))
            .await?;
            let row_bytes = multivector_row_bytes(&vector_field.data_type(), vectors_per_row)?;
            if row_bytes >= LARGE_MULTIVECTOR_ROW_BYTES {
                let rows =
                    (LARGE_ROW_SAMPLE_READ_BYTES / row_bytes).clamp(1, LARGE_ROW_SAMPLE_ROWS);
                return Box::pin(sample_across_rows(
                    dataset,
                    column,
                    sample_size_hint,
                    rows,
                    num_rows,
                    fragment_ids,
                    rng_seed,
                ))
                .await;
            }
            // Set a minimum sample size of 128 to avoid too small samples,
            // it's not a problem because 128 rows under
            // LARGE_MULTIVECTOR_ROW_BYTES is at most 128 MiB
            sample_size_hint.div_ceil(vectors_per_row).max(128)
        }
        _ => sample_size_hint,
    };

    let should_sample = num_rows > sample_size_hint;
    if should_sample {
        info!(
            "Sample training data: sampling {} rows from {} rows for column {} in runs of {} rows",
            sample_size_hint, num_rows, column, block_rows
        );
        sample_training_data(
            dataset,
            column,
            sample_size_hint,
            num_rows,
            vector_field,
            is_nullable,
            fragment_ids,
            block_rows,
            rng_seed,
        )
        .await
    } else {
        // too small to require sampling
        info!(
            "Sample training data: scanning all {} rows for column {}",
            num_rows, column
        );
        if matches!(vector_field.data_type(), DataType::FixedSizeList(_, _))
            && let Some(batch_bytes) = super::builder::constrained_vector_batch_bytes()
        {
            return scan_all_fsl_training_data_constrained(
                dataset,
                column,
                vector_field,
                is_nullable,
                num_rows,
                fragment_ids,
                batch_bytes,
            )
            .await;
        }
        let batch = scan_all_training_data(dataset, column, is_nullable, fragment_ids).await?;
        vector_column_to_fsl(&batch, column)
    }
}

/// Multivector rows at least this large are sampled by [`sample_across_rows`].
const LARGE_MULTIVECTOR_ROW_BYTES: usize = 1024 * 1024;
/// Bytes of large multivector rows read to draw one training sample.
const LARGE_ROW_SAMPLE_READ_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Large multivector rows one training sample draws from, at most.
const LARGE_ROW_SAMPLE_ROWS: usize = 64;

/// About `num_vectors` vectors of a multivector column, drawn in equal shares
/// from `rows` distinct non-empty rows chosen at random. A sample of whole rows
/// would cover only the few rows that fill it. Rows are read one at a time,
/// except across runs of rows that hold nothing. When fewer than `rows` rows
/// hold vectors, those rows are read again for a larger share each.
async fn sample_across_rows(
    dataset: &Dataset,
    column: &str,
    num_vectors: usize,
    rows: usize,
    num_rows: usize,
    fragment_ids: Option<&[u32]>,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray> {
    let rows = rows.clamp(1, num_rows.max(1));
    let per_row = num_vectors.div_ceil(rows);
    let projection = dataset.schema().project(&[column])?;
    let mut samples: Vec<ArrayRef> = Vec::with_capacity(rows);
    let mut sampled_offsets = Vec::with_capacity(rows);
    let mut rng = rng_from_seed(rng_seed);
    // Every row is a candidate, so a sparse column still yields its vectors.
    let candidates = rand::seq::index::sample(&mut rng, num_rows, num_rows).into_vec();
    let (mut start, mut step) = (0, 1);
    while start < candidates.len() && samples.len() < rows {
        let end = start.saturating_add(step).min(candidates.len());
        let mut offsets = candidates[start..end]
            .iter()
            .map(|&offset| offset as u64)
            .collect::<Vec<_>>();
        offsets.sort_unstable();
        let batch = dataset
            .take_offsets(&offsets, &projection, fragment_ids)
            .await?;
        let lists = get_column_from_batch(&batch, column)?;
        let lists = lists.as_list::<i32>();
        let found = samples.len();
        for (row, &offset) in offsets.iter().enumerate().take(lists.len()) {
            if samples.len() < rows && !lists.is_null(row) && lists.value_length(row) > 0 {
                samples.push(sample_row_vectors(lists.value(row), per_row, &mut rng)?);
                sampled_offsets.push(offset);
            }
        }
        // Rows that hold nothing are cheap to read, so a run of them is
        // crossed in doubling steps.
        step = if samples.len() == found {
            (step * 2).min(1024)
        } else {
            1
        };
        start = end;
    }
    let sampled = samples.iter().map(|vectors| vectors.len()).sum::<usize>();
    if samples.len() < rows && sampled < num_vectors {
        let per_row = num_vectors.div_ceil(samples.len().max(1));
        for (sample, offset) in samples.iter_mut().zip(sampled_offsets) {
            let batch = dataset
                .take_offsets(&[offset], &projection, fragment_ids)
                .await?;
            let lists = get_column_from_batch(&batch, column)?;
            *sample = sample_row_vectors(lists.as_list::<i32>().value(0), per_row, &mut rng)?;
        }
    }
    info!(
        "Sample training data: drew vectors from {} rows of column {}",
        samples.len(),
        column
    );
    if samples.is_empty() {
        let batch = RecordBatch::new_empty(Arc::new((&projection).into()));
        return vector_column_to_fsl(&batch, column);
    }
    let samples = samples.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
    Ok(arrow::compute::concat(&samples)?
        .as_fixed_size_list()
        .clone())
}

/// At most `count` of `vectors`, evenly spaced from a random start.
fn sample_row_vectors(vectors: ArrayRef, count: usize, rng: &mut impl Rng) -> Result<ArrayRef> {
    if vectors.len() <= count {
        return Ok(vectors);
    }
    let stride = vectors.len() as f64 / count as f64;
    let phase = rng.random::<f64>() * stride;
    let picks = arrow_array::UInt32Array::from_iter_values(
        (0..count).map(|i| ((phase + i as f64 * stride) as usize).min(vectors.len() - 1) as u32),
    );
    Ok(arrow::compute::take(&vectors, &picks, None)?)
}

/// Sample `sample_size` non-null vectors from a FixedSizeList column, drawing
/// only rows that no earlier call sharing `drawn_offsets` drew.
///
/// The set holds row offsets within the selected fragments, so every call
/// sharing it must select the same fragments. Drawing stops once the set holds
/// `max_drawn` offsets, nulls included, so the sample can hold fewer vectors.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn sample_unseen_training_data(
    dataset: &Dataset,
    column: &str,
    sample_size: usize,
    fragment_ids: Option<&[u32]>,
    drawn_offsets: Arc<Mutex<RoaringTreemap>>,
    max_drawn: usize,
) -> Result<FixedSizeListArray> {
    sample_unseen_training_data_with_seed(
        dataset,
        column,
        sample_size,
        fragment_ids,
        drawn_offsets,
        max_drawn,
        None,
    )
    .await
}

pub(crate) async fn sample_unseen_training_data_with_seed(
    dataset: &Dataset,
    column: &str,
    sample_size: usize,
    fragment_ids: Option<&[u32]>,
    drawn_offsets: Arc<Mutex<RoaringTreemap>>,
    max_drawn: usize,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray> {
    let vector_field = dataset.schema().field(column).ok_or(Error::index(format!(
        "Sample training data: column {} does not exist in schema",
        column
    )))?;
    if !matches!(vector_field.data_type(), DataType::FixedSizeList(_, _)) {
        return Err(Error::index(format!(
            "Sample training data: column {} is not a FixedSizeList vector column",
            column
        )));
    }
    let byte_width = vector_field
        .data_type()
        .byte_width_opt()
        .unwrap_or(4 * 1024);
    let num_rows = count_rows(dataset, fragment_ids).await?;
    // Reserve no more than the rows the cap still lets this call draw
    let sample_size = sample_size.min(
        max_drawn
            .min(num_rows)
            .saturating_sub(drawn_offsets.lock().await.len() as usize),
    );
    let still_needed = Arc::new(AtomicUsize::new(sample_size));
    let scan = sample_training_data_scan_by_indices(
        dataset,
        column,
        num_rows,
        training_sample_batch_rows(byte_width)?,
        training_sample_readahead(
            sample_size,
            byte_width,
            dataset.table_state.storage.io_parallelism(),
        )?,
        fragment_ids,
        still_needed.clone(),
        Some(drawn_offsets),
        Some(max_drawn),
        ivf_training_sample_block_rows()?,
        rng_seed,
    )?;
    sample_nullable_fsl(
        column,
        sample_size,
        byte_width,
        vector_field,
        scan,
        Some(still_needed),
        rng_seed,
    )
    .await
}

// Quantizers operate on normalized coordinates for cosine. Sampling has already
// excluded nulls, and normalization can produce non-finite values.
pub(super) fn prepare_quantizer_training_data(
    data: FixedSizeListArray,
    distance_type: DistanceType,
) -> Result<FixedSizeListArray> {
    let data = if distance_type == DistanceType::Cosine {
        lance_linalg::kernels::normalize_fsl_owned(data)?
    } else {
        data
    };
    filter_finite_training_data(data)
}

/// Filter out non-finite vectors from sampled training data.
///
/// This is a no-op when all rows are finite, avoiding an unnecessary copy.
pub fn filter_finite_training_data(
    training_data: FixedSizeListArray,
) -> Result<FixedSizeListArray> {
    // A sample can hold many GB and is almost always all finite, so confirm
    // that in parallel before building the per-row mask.
    let num_rows = training_data.len();
    let all_finite = (0..num_rows.div_ceil(FINITE_CHECK_ROWS))
        .into_par_iter()
        .all(|chunk| {
            let start = chunk * FINITE_CHECK_ROWS;
            all_vectors_finite(&training_data.slice(start, FINITE_CHECK_ROWS.min(num_rows - start)))
        });
    if all_finite {
        return Ok(training_data);
    }
    let finite_mask = lance_index::vector::utils::is_finite(&training_data);
    if finite_mask.true_count() == training_data.len() {
        Ok(training_data)
    } else {
        let filtered = arrow::compute::filter(&training_data, &finite_mask)?;
        Ok(filtered.as_fixed_size_list().clone())
    }
}

/// Whether every vector and value is non-null and every float value is finite:
/// [`lance_index::vector::utils::is_finite`] for all rows, without a per-row array.
fn all_vectors_finite(vectors: &FixedSizeListArray) -> bool {
    fn all_finite<T: Copy>(values: &[T], is_finite: impl Fn(T) -> bool) -> bool {
        // No early exit, so the check vectorizes.
        values
            .iter()
            .fold(true, |all, &value| all & is_finite(value))
    }
    let values = vectors.values();
    vectors.null_count() == 0
        && values.null_count() == 0
        && match values.data_type() {
            DataType::Float16 => all_finite(values.as_primitive::<Float16Type>().values(), |v| {
                v.is_finite()
            }),
            DataType::Float32 => all_finite(values.as_primitive::<Float32Type>().values(), |v| {
                v.is_finite()
            }),
            DataType::Float64 => all_finite(values.as_primitive::<Float64Type>().values(), |v| {
                v.is_finite()
            }),
            _ => true,
        }
}

#[derive(Debug)]
pub struct PartitionLoadLock {
    partition_locks: Vec<Arc<Mutex<()>>>,
}

impl PartitionLoadLock {
    pub fn new(num_partitions: usize) -> Self {
        Self {
            partition_locks: (0..num_partitions)
                .map(|_| Arc::new(Mutex::new(())))
                .collect(),
        }
    }

    pub fn get_partition_mutex(&self, partition_id: usize) -> Arc<Mutex<()>> {
        let mtx = &self.partition_locks[partition_id];

        mtx.clone()
    }
}

/// Extract a vector column from a batch as a flat [`FixedSizeListArray`].
///
/// Handles both regular vector columns (FixedSizeList) and multivector columns
/// (List\<FixedSizeList\>), flattening the latter.
fn vector_column_to_fsl(batch: &RecordBatch, column: &str) -> Result<FixedSizeListArray> {
    let array = get_column_from_batch(batch, column)?;
    match array.data_type() {
        arrow::datatypes::DataType::FixedSizeList(_, _) => Ok(array.as_fixed_size_list().clone()),
        arrow::datatypes::DataType::List(_) => {
            let list_array = array.as_list::<i32>();
            let vectors = list_array.values().as_fixed_size_list();
            Ok(vectors.clone())
        }
        _ => Err(Error::index(format!(
            "Sample training data: column {} is not a vector column",
            column
        ))),
    }
}

/// Scan the entire dataset to collect training data, optionally filtering nulls.
///
/// Used when the dataset is small enough that random sampling is unnecessary.
async fn scan_all_training_data(
    dataset: &Dataset,
    column: &str,
    is_nullable: bool,
    fragment_ids: Option<&[u32]>,
) -> Result<RecordBatch> {
    let mut scanner = dataset.scan();
    scanner.project(&[column])?;
    if let Some(fragment_ids) = fragment_ids {
        scanner.with_fragments(resolve_scan_fragments(dataset, fragment_ids)?);
    }
    if is_nullable {
        let column_expr = lance_datafusion::logical_expr::field_path_to_expr(column)?;
        scanner.filter_expr(column_expr.is_not_null());
    }
    let batch = scanner.try_into_batch().await?;
    info!(
        "Sample training data: retrieved {} rows scanning full dataset",
        batch.num_rows()
    );
    Ok(batch)
}

/// Stream a full FixedSizeList column directly into a single flat buffer under
/// constrained cgroups (`< 2 GiB`), avoiding `try_into_batch()` holding all
/// source batches alongside a concatenated copy.
async fn scan_all_fsl_training_data_constrained(
    dataset: &Dataset,
    column: &str,
    vector_field: &lance_core::datatypes::Field,
    is_nullable: bool,
    num_rows: usize,
    fragment_ids: Option<&[u32]>,
    batch_bytes: usize,
) -> Result<FixedSizeListArray> {
    let byte_width = vector_field
        .data_type()
        .byte_width_opt()
        .unwrap_or(4 * 1024);
    let mut scanner = dataset.scan();
    scanner.project(&[column])?;
    if let Some(fragment_ids) = fragment_ids {
        scanner.with_fragments(resolve_scan_fragments(dataset, fragment_ids)?);
    }
    if is_nullable {
        let column_expr = lance_datafusion::logical_expr::field_path_to_expr(column)?;
        scanner.filter_expr(column_expr.is_not_null());
    }
    super::builder::configure_constrained_vector_scan(&mut scanner, dataset, column, batch_bytes)?;
    let mut stream = scanner.try_into_stream().await?;
    let mut values_buf = MutableBuffer::with_capacity(num_rows.saturating_mul(byte_width));
    let mut total_rows = 0usize;
    while let Some(batch) = stream.try_next().await? {
        let array = get_column_from_batch(&batch, column)?;
        copy_valid_fsl_rows(
            &mut values_buf,
            &mut total_rows,
            &array,
            byte_width,
            usize::MAX,
        )?;
    }
    info!(
        "Sample training data: retrieved {} valid rows streaming full dataset under constrained cgroup",
        total_rows
    );
    fsl_values_to_array(vector_field, values_buf, total_rows)
}

/// Sample training data from the dataset.
///
/// Dispatches to the most efficient strategy based on column type and nullability:
/// - Non-nullable FSL: [`sample_fsl_uniform`] — true uniform random row indices via chunked `take`.
/// - Nullable FSL, or any FSL when [`IVF_TRAINING_SAMPLE_BLOCK_ROWS_ENV`] is above 1:
///   [`sample_nullable_fsl`] — batched random row reads with null filtering.
/// - Non-FSL (multivector): [`sample_nullable_fallback`] — streaming range-based reads.
#[allow(clippy::too_many_arguments)]
async fn sample_training_data(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    num_rows: usize,
    vector_field: &lance_core::datatypes::Field,
    is_nullable: bool,
    fragment_ids: Option<&[u32]>,
    block_rows: usize,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray> {
    let byte_width = vector_field
        .data_type()
        .byte_width_opt()
        .unwrap_or(4 * 1024);
    let batch_rows = training_sample_batch_rows(byte_width)?;
    let batch_readahead = training_sample_readahead(
        sample_size_hint,
        byte_width,
        dataset.table_state.storage.io_parallelism(),
    )?;

    if let Some(fragment_ids) = fragment_ids {
        // `Dataset::sample` draws rows independently and buffers the full sample
        // without batch/readahead bounds, so FSL reads always take the bounded
        // streaming index scan below (which accumulates directly into one flat
        // buffer, refills rows rejected for outer/inner nulls, and shuffles the
        // final sample in place).
        let is_fsl = matches!(vector_field.data_type(), DataType::FixedSizeList(_, _));
        if !is_nullable && !is_fsl && rng_seed.is_none() {
            let projection = dataset.schema().project(&[column])?;
            let batch = dataset
                .sample(sample_size_hint, &projection, Some(fragment_ids))
                .await?;
            info!(
                "Sample training data: retrieved {} rows by fragment-limited random sampling",
                batch.num_rows()
            );
            return vector_column_to_fsl(&batch, column);
        }
        // Rows the consumer still needs. The fragment producer sizes each
        // prefetch round to this outstanding demand, keeping reads bounded by
        // the requested sample size.
        let still_needed = Arc::new(AtomicUsize::new(sample_size_hint));
        let scan = sample_training_data_scan_by_indices(
            dataset,
            column,
            num_rows,
            batch_rows,
            batch_readahead,
            Some(fragment_ids),
            still_needed.clone(),
            None,
            None,
            block_rows,
            rng_seed,
        )?;
        return match vector_field.data_type() {
            DataType::FixedSizeList(_, _) => {
                sample_nullable_fsl(
                    column,
                    sample_size_hint,
                    byte_width,
                    vector_field,
                    scan,
                    Some(still_needed),
                    rng_seed,
                )
                .await
            }
            _ => {
                sample_nullable_fallback(
                    column,
                    sample_size_hint,
                    is_nullable,
                    scan,
                    Some(still_needed),
                )
                .await
            }
        };
    }

    match vector_field.data_type() {
        DataType::FixedSizeList(_, _) if !is_nullable && block_rows == 1 => {
            sample_fsl_uniform(
                dataset,
                column,
                sample_size_hint,
                num_rows,
                byte_width,
                vector_field,
                rng_seed,
            )
            .await
        }
        DataType::FixedSizeList(_, _) => {
            let still_needed = Arc::new(AtomicUsize::new(sample_size_hint));
            let scan = sample_training_data_scan_by_indices(
                dataset,
                column,
                num_rows,
                batch_rows,
                batch_readahead,
                None,
                still_needed.clone(),
                None,
                None,
                block_rows,
                rng_seed,
            )?;
            sample_nullable_fsl(
                column,
                sample_size_hint,
                byte_width,
                vector_field,
                scan,
                Some(still_needed),
                rng_seed,
            )
            .await
        }
        _ => {
            let scan = sample_training_data_scan(
                dataset,
                column,
                sample_size_hint,
                num_rows,
                byte_width,
                rng_seed,
            )?;
            sample_nullable_fallback(column, sample_size_hint, is_nullable, scan, None).await
        }
    }
}

/// Create a streaming scan over random ranges for sampling.
fn sample_training_data_scan(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    num_rows: usize,
    byte_width: usize,
    rng_seed: Option<u64>,
) -> Result<crate::dataset::scanner::DatasetRecordBatchStream> {
    let block_size = dataset.table_state.storage.as_ref().block_size();
    let ranges = random_ranges(num_rows, sample_size_hint, block_size, byte_width, rng_seed);
    Ok(dataset.take_scan(
        Box::pin(futures::stream::iter(ranges).map(Ok)),
        Arc::new(dataset.schema().project(&[column])?),
        dataset.table_state.storage.as_ref().io_parallelism(),
    ))
}

/// Build a batch stream over uniform random rows, optionally within fragments.
///
/// Each round is sized to `still_needed` (the consumer's outstanding demand),
/// sorted, then read in bounded concurrent chunks so storage can coalesce nearby rows.
/// A round must be consumed before the next one is planned: prefetching another
/// round would use stale demand and read beyond the sample's memory budget.
/// Null filtering can request another round without repeating rows. Visited offsets
/// are tracked in a [`RoaringTreemap`] because sparse or all-null columns
/// force the stream to visit most selected rows before it can terminate, and
/// a compressed bitmap keeps that persistent state near `num_rows / 8` bytes
/// even when fully populated. Streams over the same selection can share that
/// set through `drawn_offsets` so their samples never repeat a row; the stream
/// stops drawing once the set holds `max_drawn` offsets, nulls included.
/// Each draw takes the unseen rows of one aligned run of `block_rows` rows, so
/// `1` draws independent rows. A round draws single rows once it needs fewer
/// than `block_rows` more.
#[allow(clippy::too_many_arguments)]
fn sample_training_data_scan_by_indices(
    dataset: &Dataset,
    column: &str,
    num_rows: usize,
    batch_rows: usize,
    batch_readahead: usize,
    fragment_ids: Option<&[u32]>,
    still_needed: Arc<AtomicUsize>,
    drawn_offsets: Option<Arc<Mutex<RoaringTreemap>>>,
    max_drawn: Option<usize>,
    block_rows: usize,
    rng_seed: Option<u64>,
) -> Result<Pin<Box<dyn Stream<Item = Result<RecordBatch>> + Send>>> {
    if fragment_ids.is_some_and(|ids| ids.is_empty()) {
        return Err(Error::invalid_input(
            "Training fragment filter must not be empty".to_string(),
        ));
    }

    let selected_fragments = Arc::new(match fragment_ids {
        Some(ids) => dataset.get_fragments_from_ids(ids)?,
        None => dataset.get_fragments(),
    });
    let dataset = Arc::new(dataset.clone());
    let projection = Arc::new(
        ProjectionRequest::from(dataset.schema().project(&[column])?)
            .into_projection_plan(dataset.clone())?,
    );
    let max_drawn = max_drawn.map_or(num_rows, |max_drawn| max_drawn.min(num_rows));

    let stream = stream::try_unfold(
        (
            dataset,
            projection,
            selected_fragments,
            drawn_offsets.unwrap_or_default(),
            rng_from_seed(rng_seed),
            still_needed,
        ),
        move |(dataset, projection, selected_fragments, drawn_offsets, mut rng, still_needed)| async move {
            let still = still_needed.load(Ordering::Relaxed);
            let mut seen_offsets = drawn_offsets.lock().await;
            if still == 0 || seen_offsets.len() as usize >= max_drawn {
                return Ok(None);
            }

            let remaining = num_rows.saturating_sub(seen_offsets.len() as usize);
            let target = still.min(max_drawn - seen_offsets.len() as usize);
            let mut sampled_offsets = if remaining <= target.saturating_mul(4) {
                // Few offsets remain unseen, so shuffling the unseen set is
                // cheaper than repeatedly rejecting already-sampled offsets.
                let mut unseen_indices = (0..num_rows as u64)
                    .filter(|index| !seen_offsets.contains(*index))
                    .collect::<Vec<_>>();
                unseen_indices.shuffle(&mut rng);
                unseen_indices.truncate(target);
                seen_offsets.extend(unseen_indices.iter().copied());
                unseen_indices
            } else {
                let mut sampled_offsets = Vec::with_capacity(target);
                while sampled_offsets.len() < target {
                    // A partial run would take the first rows of its run. A null
                    // refill shorter than a null run prefix would then read only
                    // such prefixes, so the tail of a round draws single rows.
                    let run_rows = if target - sampled_offsets.len() < block_rows {
                        1
                    } else {
                        block_rows as u64
                    };
                    let start =
                        rng.random_range(0..(num_rows as u64).div_ceil(run_rows)) * run_rows;
                    let end = (start + run_rows).min(num_rows as u64);
                    for offset in start..end {
                        if seen_offsets.insert(offset) {
                            sampled_offsets.push(offset);
                        }
                    }
                }
                sampled_offsets
            };
            drop(seen_offsets);
            sampled_offsets.sort_unstable();

            let chunks =
                stream::unfold(sampled_offsets.into_iter(), move |mut offsets| async move {
                    let chunk = offsets.by_ref().take(batch_rows).collect::<Vec<_>>();
                    (!chunk.is_empty()).then_some((chunk, offsets))
                });
            let read_dataset = dataset.clone();
            let read_projection = projection.clone();
            let read_fragments = selected_fragments.clone();
            let batches = chunks
                .map(move |offsets| {
                    let dataset = read_dataset.clone();
                    let projection = read_projection.clone();
                    let fragments = read_fragments.clone();
                    async move {
                        let mut row_addrs =
                            row_offsets_to_row_addresses(&fragments, &offsets).await?;
                        row_addrs.sort_unstable();
                        TakeBuilder::try_new_from_addresses(dataset, row_addrs, projection)?
                            .execute()
                            .await
                    }
                })
                .buffered(batch_readahead);

            Ok::<_, Error>(Some((
                batches,
                (
                    dataset,
                    projection,
                    selected_fragments,
                    drawn_offsets,
                    rng,
                    still_needed,
                ),
            )))
        },
    );
    Ok(Box::pin(stream.try_flatten()))
}

fn resolve_scan_fragments(
    dataset: &Dataset,
    fragment_ids: &[u32],
) -> Result<Vec<lance_table::format::Fragment>> {
    dataset.get_fragment_metadata_from_ids(fragment_ids)
}

/// Build a FixedSizeListArray from raw flat value bytes.
fn fsl_values_to_array(
    field: &lance_core::datatypes::Field,
    mut values_buf: MutableBuffer,
    num_rows: usize,
) -> Result<FixedSizeListArray> {
    let (inner_field, dim) = match field.data_type() {
        DataType::FixedSizeList(f, d) => (f, d as usize),
        other => {
            return Err(Error::index(format!(
                "Expected FixedSizeList, got {:?}",
                other
            )));
        }
    };

    let elem_size = inner_field.data_type().primitive_width().ok_or_else(|| {
        Error::index(format!(
            "FixedSizeList inner type {:?} has no fixed width",
            inner_field.data_type()
        ))
    })?;

    let expected_bytes = num_rows * dim * elem_size;
    debug_assert_eq!(values_buf.len(), expected_bytes);
    values_buf.truncate(expected_bytes);
    let buf: Buffer = values_buf.into();
    let values_array = arrow_array::make_array(ArrayData::try_new(
        inner_field.data_type().clone(),
        num_rows * dim,
        None,
        0,
        vec![buf],
        vec![],
    )?);

    Ok(FixedSizeListArray::try_new(
        inner_field,
        dim as i32,
        values_array,
        None,
    )?)
}

/// Shuffle whole vectors without allocating a second training buffer.
fn shuffle_training_rows(
    values: &mut [u8],
    num_rows: usize,
    byte_width: usize,
    rng: &mut impl Rng,
) {
    debug_assert_eq!(values.len(), num_rows * byte_width);
    for i in (1..num_rows).rev() {
        let j = rng.random_range(0..=i);
        if i != j {
            let (left, right) = values.split_at_mut(i * byte_width);
            left[j * byte_width..(j + 1) * byte_width].swap_with_slice(&mut right[..byte_width]);
        }
    }
}

/// Stream-and-compact sampling for nullable FixedSizeList vector columns.
///
/// Unlike [`sample_nullable_fallback`], which must collect all source batches
/// in memory, this exploits the fixed-width layout of FSL columns to
/// accumulate non-null vector bytes directly into a flat buffer, dropping
/// each source batch immediately. This keeps peak memory proportional to the
/// output sample rather than the input scan.
async fn sample_nullable_fsl<S>(
    column: &str,
    sample_size_hint: usize,
    byte_width: usize,
    vector_field: &lance_core::datatypes::Field,
    mut scan: S,
    still_needed: Option<Arc<AtomicUsize>>,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray>
where
    S: Stream<Item = Result<RecordBatch>> + Unpin,
{
    let mut values_buf = MutableBuffer::with_capacity(sample_size_hint * byte_width);
    let mut num_non_null: usize = 0;
    let mut batch_count: usize = 0;
    let mut rows_scanned: usize = 0;

    while num_non_null < sample_size_hint {
        let remaining_rows = sample_size_hint - num_non_null;
        // The producer sizes each sampling round to this outstanding demand.
        if let Some(still_needed) = &still_needed {
            still_needed.store(remaining_rows, Ordering::Relaxed);
        }
        let Some(batch) = scan.next().await else {
            break;
        };
        let batch = batch?;
        batch_count += 1;
        rows_scanned += batch.num_rows();
        let array = get_column_from_batch(&batch, column)?;
        if array.logical_null_count() >= array.len() {
            info!(
                "Sample training data: batch {} read {} rows ({} scanned, {}/{} sampled after null filtering)",
                batch_count,
                batch.num_rows(),
                rows_scanned,
                num_non_null.min(sample_size_hint),
                sample_size_hint
            );
            continue;
        }
        let previous_num_non_null = num_non_null;
        // `remaining_rows` keeps `values_buf` within its pre-allocated
        // `sample_size_hint * byte_width` capacity.
        accumulate_fsl_values(
            &mut values_buf,
            &mut num_non_null,
            &array,
            byte_width,
            true,
            remaining_rows,
        )?;
        info!(
            "Sample training data: batch {} read {} rows, accepted {} rows ({} scanned, {}/{} sampled after null filtering)",
            batch_count,
            batch.num_rows(),
            num_non_null - previous_num_non_null,
            rows_scanned,
            num_non_null.min(sample_size_hint),
            sample_size_hint
        );
    }

    // Zero the demand so any further poll of the producer terminates instead
    // of reading another round.
    if let Some(still_needed) = &still_needed {
        still_needed.store(0, Ordering::Relaxed);
    }
    let num_rows_out = num_non_null.min(sample_size_hint);
    values_buf.truncate(num_rows_out * byte_width);

    // Reads are sorted for locality, but hierarchical k-means trains on a
    // prefix. Randomize the output so that prefix represents the whole sample.
    let mut shuffle_rng = rng_from_seed(rng_seed.map(|s| s ^ 0x9e37_79b9_7f4a_7c15));
    shuffle_training_rows(
        values_buf.as_slice_mut(),
        num_rows_out,
        byte_width,
        &mut shuffle_rng,
    );

    info!(
        "Sample training data: retrieved {} non-null rows by batched sampling",
        num_rows_out
    );

    fsl_values_to_array(vector_field, values_buf, num_rows_out)
}
/// True uniform random sampling for non-nullable FixedSizeList columns.
///
/// Generates truly random row indices, sorts them, and fetches via
/// `dataset.take()` in chunks. Each chunk's RecordBatch is consumed into a flat
/// byte buffer and dropped immediately, keeping peak memory proportional to the
/// output sample.
async fn sample_fsl_uniform(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    num_rows: usize,
    byte_width: usize,
    vector_field: &lance_core::datatypes::Field,
    rng_seed: Option<u64>,
) -> Result<FixedSizeListArray> {
    let mut rng = rng_from_seed(rng_seed);
    let indices = generate_random_indices_with_rng(num_rows, sample_size_hint, &mut rng);
    if samples_by_scan(num_rows, indices.len(), byte_width) {
        return sample_fsl_by_scan(dataset, column, &indices, byte_width, vector_field).await;
    }
    let projection = Arc::new(dataset.schema().project(&[column])?);

    let batch_rows = training_sample_batch_rows(byte_width)?;
    let batch_readahead = training_sample_readahead(
        sample_size_hint,
        byte_width,
        dataset.table_state.storage.io_parallelism(),
    )?;
    let mut values_buf = MutableBuffer::with_capacity(sample_size_hint * byte_width);
    let mut total_rows: usize = 0;

    let total_chunks = indices.len().div_ceil(batch_rows);
    let dataset = Arc::new(dataset.clone());
    let mut batches = stream::iter(indices.chunks(batch_rows).map(<[u64]>::to_vec))
        .map(move |chunk| {
            let dataset = dataset.clone();
            let projection = projection.clone();
            async move { dataset.take(&chunk, projection).await }
        })
        .buffered(batch_readahead)
        .enumerate();
    while let Some((chunk_idx, batch)) = batches.next().await {
        let batch = batch?;
        let array = get_column_from_batch(&batch, column)?;
        accumulate_fsl_values(
            &mut values_buf,
            &mut total_rows,
            &array,
            byte_width,
            false,
            usize::MAX,
        )?;
        info!(
            "Sample training data: batch {}/{} read {} rows ({}/{} sampled by uniform random sampling)",
            chunk_idx + 1,
            total_chunks,
            batch.num_rows(),
            total_rows.min(sample_size_hint),
            sample_size_hint
        );
    }

    info!(
        "Sample training data: retrieved {} rows by uniform random sampling",
        total_rows,
    );

    fsl_values_to_array(vector_field, values_buf, total_rows)
}

/// Read the rows at sorted `indices` with one sequential scan of `column`
/// instead of `take`: the same uniform sample, read at scan speed.
///
/// `take` of a dense sample is bound by the latency of one small read per row,
/// while a scan streams whole pages, so once the sample is dense enough (see
/// [`DENSE_SAMPLE_SCAN_BYTES_PER_ROW`]) reading every row and keeping the
/// sampled ones is faster.
async fn sample_fsl_by_scan(
    dataset: &Dataset,
    column: &str,
    indices: &[u64],
    byte_width: usize,
    vector_field: &lance_core::datatypes::Field,
) -> Result<FixedSizeListArray> {
    let mut scanner = dataset.scan();
    scanner.project(&[column])?.scan_in_order(true);
    if let Some(batch_bytes) = super::builder::constrained_vector_batch_bytes() {
        super::builder::configure_constrained_vector_scan(
            &mut scanner,
            dataset,
            column,
            batch_bytes,
        )?;
    }
    let mut stream = scanner.try_into_stream().await?;
    let mut values_buf = MutableBuffer::with_capacity(indices.len() * byte_width);
    let mut total_rows = 0;
    let mut batch_start = 0u64;
    let mut remaining = indices;
    while let Some(batch) = stream.try_next().await? {
        let batch_end = batch_start + batch.num_rows() as u64;
        let in_batch = remaining.partition_point(|&index| index < batch_end);
        if in_batch > 0 {
            // Copy each sampled row straight into the sample: a `take` first
            // would copy it twice, once into a fresh array per batch.
            let array = get_column_from_batch(&batch, column)?;
            let fsl = array.as_fixed_size_list();
            let has_nulls = fsl.null_count() > 0 || fsl.values().null_count() > 0;
            let values = fsl.values().to_data();
            let elem_size = byte_width / fsl.value_length() as usize;
            let bytes = &values.buffers()[0].as_slice()[values.offset() * elem_size..];
            for &index in &remaining[..in_batch] {
                let local_row = (index - batch_start) as usize;
                if has_nulls && !fsl_row_is_valid(fsl, local_row) {
                    continue;
                }
                let start = (fsl.value_offset(local_row) as usize) * elem_size;
                values_buf.extend_from_slice(&bytes[start..start + byte_width]);
                total_rows += 1;
            }
            remaining = &remaining[in_batch..];
        }
        if remaining.is_empty() {
            break;
        }
        batch_start = batch_end;
    }
    if !remaining.is_empty() {
        return Err(Error::internal(format!(
            "Sample training data: the scan of column {column} ended at row {batch_start} \
             before sampled row {}",
            remaining[0]
        )));
    }
    info!(
        "Sample training data: retrieved {} rows by uniform random sampling over a scan",
        total_rows
    );
    fsl_values_to_array(vector_field, values_buf, total_rows)
}

/// Returns true when row `row` of `fsl` is non-null AND every inner element of
/// that vector is non-null.
fn fsl_row_is_valid(fsl: &FixedSizeListArray, row: usize) -> bool {
    if !fsl.is_valid(row) {
        return false;
    }
    let values = fsl.values();
    if values.null_count() == 0 {
        return true;
    }
    let dim = fsl.value_length() as usize;
    let start = fsl.value_offset(row) as usize;
    (start..start + dim).all(|idx| values.is_valid(idx))
}

/// Append valid FixedSizeList rows into a flat byte buffer, filtering out both
/// null vectors and vectors with any null inner element before dropping
/// validity bitmaps.
pub(crate) fn copy_valid_fsl_rows(
    values_buf: &mut MutableBuffer,
    num_rows: &mut usize,
    array: &ArrayRef,
    byte_width: usize,
    max_rows: usize,
) -> Result<()> {
    if max_rows == 0 {
        return Ok(());
    }
    let fsl = array.as_fixed_size_list();
    if fsl.is_empty() {
        return Ok(());
    }
    let values = fsl.values();
    let values_data = values.to_data();
    let elem_size = byte_width / fsl.value_length() as usize;
    let bytes = &values_data.buffers()[0].as_slice()[values_data.offset() * elem_size..];

    if fsl.null_count() == 0 && values.null_count() == 0 {
        let take = fsl.len().min(max_rows);
        let start = (fsl.value_offset(0) as usize) * elem_size;
        let total_bytes = take * byte_width;
        values_buf.extend_from_slice(&bytes[start..start + total_bytes]);
        *num_rows += take;
        return Ok(());
    }

    let mut appended = 0usize;
    for row in 0..fsl.len() {
        if appended >= max_rows {
            break;
        }
        if !fsl_row_is_valid(fsl, row) {
            continue;
        }
        let start = (fsl.value_offset(row) as usize) * elem_size;
        values_buf.extend_from_slice(&bytes[start..start + byte_width]);
        appended += 1;
    }
    *num_rows += appended;
    Ok(())
}

/// Append values from a FixedSizeList array into a flat byte buffer.
///
/// Always checks both outer list validity and inner element validity before
/// dropping validity bitmaps; when both null counts are zero, copies raw bytes
/// directly in one slice copy.
/// At most `max_rows` rows are appended so callers can stop copying once their
/// sample is full; otherwise one oversized source batch can grow `values_buf`
/// far beyond the intended cap.
fn accumulate_fsl_values(
    values_buf: &mut MutableBuffer,
    num_rows: &mut usize,
    array: &ArrayRef,
    byte_width: usize,
    _filter_nulls: bool,
    max_rows: usize,
) -> Result<()> {
    copy_valid_fsl_rows(values_buf, num_rows, array, byte_width, max_rows)
}

/// Fallback sampling for non-FixedSizeList columns (e.g. multivector List
/// columns). Collects batches and concatenates them. When `is_nullable` is
/// true, filters null rows from each batch.
async fn sample_nullable_fallback<S>(
    column: &str,
    sample_size_hint: usize,
    is_nullable: bool,
    mut scan: S,
    still_needed: Option<Arc<AtomicUsize>>,
) -> Result<FixedSizeListArray>
where
    S: Stream<Item = Result<RecordBatch>> + Unpin,
{
    let mut schema = None;
    let mut filtered = Vec::new();
    let mut num_non_null: usize = 0;
    let mut batch_count: usize = 0;
    let mut rows_scanned: usize = 0;

    while num_non_null < sample_size_hint {
        let remaining_rows = sample_size_hint - num_non_null;
        // A fragment-limited producer sizes its next prefetch round to this
        // outstanding demand.
        if let Some(still_needed) = &still_needed {
            still_needed.store(remaining_rows, Ordering::Relaxed);
        }
        let Some(batch) = scan.next().await else {
            break;
        };
        let batch = batch?;
        batch_count += 1;
        let batch_rows = batch.num_rows();
        rows_scanned += batch_rows;
        let array = get_column_from_batch(&batch, column)?;
        if is_nullable && array.logical_null_count() >= array.len() {
            info!(
                "Sample training data (fallback): batch {} read {} rows ({} scanned, {}/{} sampled after null filtering)",
                batch_count,
                batch_rows,
                rows_scanned,
                num_non_null.min(sample_size_hint),
                sample_size_hint
            );
            continue;
        }
        schema.get_or_insert_with(|| batch.schema());
        let batch = if is_nullable {
            filter_non_null_rows(array, batch)?
        } else {
            batch
        };
        // Slicing to the outstanding demand keeps the retained batches, and
        // the post-loop `concat_batches`, bounded by the sample size.
        let accepted_rows = batch.num_rows().min(remaining_rows);
        let batch = if accepted_rows < batch.num_rows() {
            batch.slice(0, accepted_rows)
        } else {
            batch
        };
        num_non_null += accepted_rows;
        info!(
            "Sample training data (fallback): batch {} read {} rows, accepted {} rows ({} scanned, {}/{} sampled)",
            batch_count,
            batch_rows,
            accepted_rows,
            rows_scanned,
            num_non_null.min(sample_size_hint),
            sample_size_hint
        );
        filtered.push(batch);
    }

    // Zero the demand so any further poll of the producer terminates instead
    // of reading another round.
    if let Some(still_needed) = &still_needed {
        still_needed.store(0, Ordering::Relaxed);
    }

    let Some(schema) = schema else {
        return Err(Error::index("No non-null training data found".to_string()));
    };
    let batch = arrow::compute::concat_batches(&schema, &filtered)?;
    let num_rows_out = batch.num_rows().min(sample_size_hint);
    let batch = batch.slice(0, num_rows_out);

    info!(
        "Sample training data (fallback): retrieved {} rows by sampling after filtering out nulls",
        num_rows_out
    );

    vector_column_to_fsl(&batch, column)
}

/// Filter a batch to only include rows where `array` is non-null.
fn filter_non_null_rows(array: ArrayRef, batch: RecordBatch) -> Result<RecordBatch> {
    if let Some(nulls) = array.nulls() {
        let mask = arrow_array::BooleanArray::from(nulls.inner().clone());
        Ok(arrow::compute::filter_record_batch(&batch, &mask)?)
    } else {
        Ok(batch)
    }
}

/// Generate `k` unique sorted random row indices from `[0, num_rows)`.
///
/// Uses two strategies depending on sparsity:
/// - Sparse (`k * 2 < num_rows`): HashSet rejection sampling, O(k) expected.
/// - Dense: Fisher-Yates partial shuffle, O(num_rows) allocation.
#[cfg_attr(not(test), allow(dead_code))]
fn generate_random_indices(num_rows: usize, k: usize) -> Vec<u64> {
    let mut rng = SmallRng::from_os_rng();
    generate_random_indices_with_rng(num_rows, k, &mut rng)
}

fn generate_random_indices_with_rng(num_rows: usize, k: usize, rng: &mut impl Rng) -> Vec<u64> {
    assert!(k <= num_rows);
    let mut indices = if k * 2 < num_rows {
        let mut set = std::collections::HashSet::with_capacity(k);
        while set.len() < k {
            set.insert(rng.random_range(0..num_rows as u64));
        }
        set.into_iter().collect::<Vec<_>>()
    } else {
        let mut all: Vec<u64> = (0..num_rows as u64).collect();
        // Partial Fisher-Yates: only shuffle first k elements.
        for i in 0..k {
            let j = rng.random_range(i..all.len());
            all.swap(i, j);
        }
        all.truncate(k);
        all
    };
    indices.sort_unstable();
    indices
}

/// Generate random ranges to sample from a dataset.
///
/// This will return an iterator of ranges that cover the whole dataset. It
/// provides an unbound iterator so that the caller can decide when to stop.
/// This is useful when the caller wants to sample a fixed number of rows, but
/// has an additional filter that must be applied.
///
/// Parameters:
/// * `num_rows`: number of rows in the dataset
/// * `sample_size_hint`: the target number of rows to be sampled in the end.
///   This is a hint for the minimum number of rows that will be consumed, but
///   the caller may consume more than this.
/// * `block_size`: the byte size of ranges that should be used.
/// * `byte_width`: the byte width of the vectors that will be sampled.
fn random_ranges(
    num_rows: usize,
    sample_size_hint: usize,
    block_size: usize,
    byte_width: usize,
    rng_seed: Option<u64>,
) -> impl Iterator<Item = std::ops::Range<u64>> + Send {
    let rows_per_batch = 1.max(block_size / byte_width);
    let mut rng = rng_from_seed(rng_seed);
    let num_bins = num_rows.div_ceil(rows_per_batch);

    let bins_iter: Box<dyn Iterator<Item = usize> + Send> = if sample_size_hint * 5 >= num_rows {
        // It's faster to just allocate and shuffle
        let mut indices = (0..num_bins).collect::<Vec<_>>();
        indices.shuffle(&mut rng);
        Box::new(indices.into_iter())
    } else {
        // If the sample is a small proportion, then we can instead use a set
        // to track which bins we have seen. We start by using the sample_size_hint
        // to provide an efficient start, and from there we randomly choose bins
        // one by one.
        let num_bins = num_rows.div_ceil(rows_per_batch);
        // Start with the minimum number we will need.
        let min_sample_size = sample_size_hint / rows_per_batch;
        let starting_bins = (0..num_bins).choose_multiple(&mut rng, min_sample_size);
        let mut seen = starting_bins
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();

        let additional = std::iter::from_fn(move || {
            loop {
                if seen.len() >= num_bins {
                    break None;
                }
                let next = (0..num_bins).choose(&mut rng).unwrap();
                if seen.contains(&next) {
                    continue;
                } else {
                    seen.insert(next);
                    return Some(next);
                }
            }
        });

        Box::new(starting_bins.into_iter().chain(additional))
    };

    bins_iter.map(move |i| {
        let start = (i * rows_per_batch) as u64;
        let end = ((i + 1) * rows_per_batch) as u64;
        let end = std::cmp::min(end, num_rows as u64);
        start..end
    })
}

/// Whether `query` has no direction for a cosine distance, because
/// [`normalize_arrow`] would divide it by zero.
pub(crate) fn has_zero_norm(query: &dyn Array) -> bool {
    // The norm comes back as `f32`, where the norm of a small `f64` vector can round to zero.
    normalize_arrow(query).is_ok_and(|(_, norm)| {
        norm == 0.0
            && query
                .as_primitive_opt::<Float64Type>()
                .is_none_or(|query| query.iter().flatten().all(|v| v * v == 0.0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dataset::{InsertBuilder, WriteParams};
    use arrow_array::{
        ArrayRef, Float32Array, Int32Array, RecordBatchIterator, types::Float32Type,
    };
    use arrow_buffer::{BooleanBufferBuilder, NullBuffer};
    use arrow_schema::{DataType, Field};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{ArrayGeneratorExt, Dimension, RowCount, array, gen_batch};

    #[rstest::rstest]
    #[case::flat(IndexType::IvfFlat, &[], &[DistanceType::Hamming])]
    #[case::pq(IndexType::IvfPq, &[DistanceType::L2], &[])]
    #[case::sq(IndexType::IvfSq, &[], &[])]
    #[case::rq(IndexType::IvfRq, &[DistanceType::L2, DistanceType::Dot], &[])]
    #[case::hnsw_flat(IndexType::IvfHnswFlat, &[], &[DistanceType::Hamming])]
    #[case::hnsw_pq(IndexType::IvfHnswPq, &[DistanceType::L2], &[])]
    #[case::hnsw_sq(IndexType::IvfHnswSq, &[], &[])]
    #[case::hnsw_rq(IndexType::IvfHnswRq, &[DistanceType::L2, DistanceType::Dot], &[])]
    #[test]
    fn test_validate_vector_index(
        #[case] index_type: IndexType,
        #[case] int8_metrics: &[DistanceType],
        #[case] binary_metrics: &[DistanceType],
        #[values(
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::Int8,
            DataType::UInt8
        )]
        element_type: DataType,
        #[values(
            DistanceType::L2,
            DistanceType::Cosine,
            DistanceType::Dot,
            DistanceType::Hamming
        )]
        distance_type: DistanceType,
        #[values(false, true)] is_multivector: bool,
    ) {
        let vector_type =
            DataType::FixedSizeList(Arc::new(Field::new("item", element_type.clone(), true)), 8);
        let data_type = if is_multivector {
            DataType::List(Arc::new(Field::new("item", vector_type, true)))
        } else {
            vector_type
        };
        let expected = match element_type {
            DataType::Int8 => int8_metrics.contains(&distance_type),
            DataType::UInt8 => binary_metrics.contains(&distance_type),
            _ => distance_type != DistanceType::Hamming,
        } && (!is_multivector || distance_type == DistanceType::Cosine);
        let result = validate_vector_index(index_type, distance_type, &data_type);
        assert_eq!(result.is_ok(), expected, "{result:?}");
        if let Err(err) = result {
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
            let message = err.to_string();
            assert!(message.contains(&index_type.to_string()), "{message}");
            assert!(message.contains(&distance_type.to_string()), "{message}");
            assert!(message.contains(&data_type.to_string()), "{message}");
        }
    }

    #[rstest::rstest]
    #[case::generic(IndexType::Vector)]
    #[case::scalar(IndexType::BTree)]
    #[test]
    fn test_validate_vector_index_requires_concrete_vector_index(#[case] index_type: IndexType) {
        let data_type =
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 8);
        let err = validate_vector_index(index_type, DistanceType::L2, &data_type).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains(&index_type.to_string()));
    }

    #[rstest::rstest]
    #[case::f32_1024(DataType::Float32, 1024, 16_384)]
    #[case::f32_2048(DataType::Float32, 2048, 8192)]
    #[case::f64_2048(DataType::Float64, 2048, 4096)]
    #[case::binary_2048(DataType::UInt8, 2048, 32_768)]
    #[case::oversized_row(DataType::UInt8, 128 * 1024 * 1024, 1)]
    #[test]
    fn test_training_sample_batch_rows(
        #[case] element_type: DataType,
        #[case] dim: i32,
        #[case] expected_rows: usize,
    ) {
        let vector_type =
            DataType::FixedSizeList(Arc::new(Field::new("item", element_type, false)), dim);
        let byte_width = vector_type.byte_width_opt().unwrap();
        assert_eq!(
            training_sample_batch_rows(byte_width).unwrap(),
            expected_rows
        );
    }

    #[test]
    fn test_training_sample_batch_rows_rejects_zero_width() {
        let err = training_sample_batch_rows(0).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("byte width must be greater than zero")
        );
    }

    #[rstest::rstest]
    #[case::partial_batch(256, 8192, 16, 1)]
    #[case::one_batch(8192, 8192, 16, 1)]
    #[case::memory_limited(32_768, 8192, 16, 4)]
    #[case::io_limited(1_048_576, 8192, 16, 16)]
    #[case::narrow_vectors(32_768, 4096, 16, 2)]
    #[test]
    fn test_training_sample_readahead(
        #[case] sample_size: usize,
        #[case] byte_width: usize,
        #[case] io_parallelism: usize,
        #[case] expected: usize,
    ) {
        assert_eq!(
            training_sample_readahead_for_limit(sample_size, byte_width, io_parallelism, None)
                .unwrap(),
            expected
        );
    }

    #[rstest::rstest]
    #[case::constrained_512m(2_560_000, 6144, 64, Some(512 * 1024 * 1024), 1)]
    #[case::limit_4g(2_560_000, 6144, 64, Some(4 * 1024 * 1024 * 1024), 1)]
    #[case::limit_10g_10m_sample(640_000, 6144, 64, Some(10 * 1024 * 1024 * 1024), 5)]
    #[case::limit_16g_10m_sample(640_000, 6144, 64, Some(16 * 1024 * 1024 * 1024), 9)]
    #[case::limit_48g_10m_sample(640_000, 6144, 64, Some(48 * 1024 * 1024 * 1024), 32)]
    #[case::limit_80g_capped(2_560_000, 6144, 64, Some(80 * 1024 * 1024 * 1024), 32)]
    #[case::unbounded_capped(2_560_000, 6144, 64, None, 32)]
    #[case::small_sample_uses_sample_budget(32_768, 8192, 64, Some(80 * 1024 * 1024 * 1024), 4)]
    #[test]
    fn test_training_sample_readahead_for_limit(
        #[case] sample_size: usize,
        #[case] byte_width: usize,
        #[case] io_parallelism: usize,
        #[case] memory_limit: Option<u64>,
        #[case] expected: usize,
    ) {
        assert_eq!(
            training_sample_readahead_for_limit(
                sample_size,
                byte_width,
                io_parallelism,
                memory_limit,
            )
            .unwrap(),
            expected
        );
    }

    #[test]
    fn test_training_sample_readahead_rejects_overflow() {
        let err = training_sample_readahead(usize::MAX, 2, 16).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("Training sample byte size overflows")
        );
    }

    #[rstest::rstest]
    #[case::empty(0)]
    #[case::single(1)]
    #[case::ordered_groups(64)]
    #[test]
    fn test_shuffle_training_rows_preserves_vectors(#[case] rows: usize) {
        let mut values = (0..rows as u32)
            .flat_map(|id| [id.to_le_bytes(), (!id).to_le_bytes()].concat())
            .collect::<Vec<_>>();
        shuffle_training_rows(&mut values, rows, 8, &mut SmallRng::seed_from_u64(42));
        let ids = values
            .as_chunks::<8>()
            .0
            .iter()
            .map(|row| {
                let id = u32::from_le_bytes(row[..4].try_into().unwrap());
                assert_eq!(u32::from_le_bytes(row[4..].try_into().unwrap()), !id);
                id
            })
            .collect::<Vec<_>>();
        if rows == 64 {
            // A training prefix must not remain confined to the first group.
            assert!(ids[..16].iter().any(|id| *id >= 32));
            assert!(ids[..16].iter().any(|id| *id < 32));
        }
        let mut sorted = ids;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..rows as u32).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn test_nullable_vector_sampling_batches_wide_rows() {
        // Sampling all but one row must coalesce into a few reads. Sparse
        // random samples can legitimately still need many physical ranges.
        const ROWS: usize = 512;
        const SAMPLE_ROWS: usize = ROWS - 1;
        let data = gen_batch()
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(2048)))
            .into_batch_rows(RowCount::from(ROWS as u64))
            .unwrap();
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            data.column(0).data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), data.columns().to_vec()).unwrap();
        let dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 128,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 4);

        let still_needed = Arc::new(AtomicUsize::new(SAMPLE_ROWS));
        let mut scan = sample_training_data_scan_by_indices(
            &dataset,
            "vec",
            ROWS,
            training_sample_batch_rows(2048 * 4).unwrap(),
            1,
            None,
            still_needed.clone(),
            None,
            None,
            1,
            None,
        )
        .unwrap();
        let batch = scan.next().await.unwrap().unwrap();
        assert_eq!(batch.num_rows(), SAMPLE_ROWS);
        still_needed.store(0, Ordering::Relaxed);
        assert!(scan.next().await.is_none());

        // Retain the old range-reader path as an I/O control. With an 8 KiB
        // vector and a 4 KiB local block it returns one row per batch.
        dataset.table_state.storage.io_stats_incremental();
        let point_scan =
            sample_training_data_scan(&dataset, "vec", SAMPLE_ROWS, ROWS, 2048 * 4, None).unwrap();
        let point_sample = sample_nullable_fsl(
            "vec",
            SAMPLE_ROWS,
            2048 * 4,
            dataset.schema().field("vec").unwrap(),
            point_scan,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(point_sample.len(), SAMPLE_ROWS);
        let point_reads = dataset.table_state.storage.io_stats_incremental();
        let sample = maybe_sample_training_data(&dataset, "vec", SAMPLE_ROWS, None)
            .await
            .unwrap();
        let reads = dataset.table_state.storage.io_stats_incremental();
        assert_eq!(sample.len(), SAMPLE_ROWS);
        assert_eq!(sample.null_count(), 0);
        assert!(
            reads.read_iops < point_reads.read_iops / 2,
            "batch sampling issued {} reads; single-row sampling issued {} reads",
            reads.read_iops,
            point_reads.read_iops
        );
    }

    /// Four equal fragments whose vectors hold their row id. With
    /// `with_nulls_and_deletions`, only every fourth row has a vector and every
    /// seventh row is deleted. Also returns the ids a sample of `fragments` may hold.
    async fn write_id_vectors(
        rows: usize,
        with_nulls_and_deletions: bool,
        fragments: Option<&[u32]>,
    ) -> (Dataset, roaring::RoaringBitmap) {
        let rows_per_fragment = rows / 4;
        let vectors = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            2,
            Arc::new(Float32Array::from_iter_values(
                (0..rows * 2).map(|i| (i / 2) as f32),
            )),
            Some(NullBuffer::from(
                (0..rows)
                    .map(|i| !with_nulls_and_deletions || i % 4 == 0)
                    .collect::<Vec<_>>(),
            )),
        );
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vec", vectors.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..rows as i32)),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: rows_per_fragment,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        if with_nulls_and_deletions {
            dataset.delete("id % 7 = 0").await.unwrap();
        }
        let expected = (0..rows as u32)
            .filter(|id| !with_nulls_and_deletions || (id % 4 == 0 && id % 7 != 0))
            .filter(|id| fragments.is_none_or(|f| f.contains(&(id / rows_per_fragment as u32))))
            .collect();
        (dataset, expected)
    }

    #[rstest::rstest]
    #[case::small(256, 8, true)]
    #[case::exhausted(256, 64, true)]
    #[case::multiple_batches(256, 63, false)]
    #[tokio::test]
    async fn test_nullable_vector_sampling_refills_without_duplicates(
        #[case] rows: usize,
        #[case] sample_size: usize,
        #[case] with_nulls_and_deletions: bool,
        #[values(None, Some(vec![1, 3]))] fragments: Option<Vec<u32>>,
        #[values(1, 4)] batch_readahead: usize,
        #[values(1, 8)] block_rows: usize,
    ) {
        let (dataset, expected) =
            write_id_vectors(rows, with_nulls_and_deletions, fragments.as_deref()).await;

        // Exercise chunk boundaries with a small budget so the fixture stays
        // lightweight independently of the production 64 MiB batch target.
        let still_needed = Arc::new(AtomicUsize::new(sample_size));
        let scan = sample_training_data_scan_by_indices(
            &dataset,
            "vec",
            count_rows(&dataset, fragments.as_deref()).await.unwrap(),
            32,
            batch_readahead,
            fragments.as_deref(),
            still_needed.clone(),
            None,
            None,
            block_rows,
            None,
        )
        .unwrap();
        let sample = sample_nullable_fsl(
            "vec",
            sample_size,
            2 * 4,
            dataset.schema().field("vec").unwrap(),
            scan,
            Some(still_needed),
            None,
        )
        .await
        .unwrap();
        assert_eq!(sample.len(), sample_size.min(expected.len() as usize));
        assert_eq!(sample.null_count(), 0);
        let values = sample.values().as_primitive::<Float32Type>();
        let ids: roaring::RoaringBitmap = (0..sample.len())
            .map(|i| values.value(i * 2) as u32)
            .collect();
        assert_eq!(ids.len(), sample.len() as u64, "sample contains duplicates");
        assert!(
            ids.is_subset(&expected),
            "sample contains null, deleted, or unselected rows"
        );
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_block_sampling_reads_whole_runs_without_nulls(
        #[values(None, Some(vec![1, 3]))] fragments: Option<Vec<u32>>,
    ) {
        const SAMPLE_ROWS: usize = 64;
        const BLOCK_ROWS: usize = 16;
        let (dataset, _) = write_id_vectors(1024, false, fragments.as_deref()).await;
        // A non-nullable column must leave the independent-row paths too.
        let sample = sample_training_data(
            &dataset,
            "vec",
            SAMPLE_ROWS,
            count_rows(&dataset, fragments.as_deref()).await.unwrap(),
            dataset.schema().field("vec").unwrap(),
            false,
            fragments.as_deref(),
            BLOCK_ROWS,
            None,
        )
        .await
        .unwrap();
        assert_eq!(sample.len(), SAMPLE_ROWS);
        let values = sample.values().as_primitive::<Float32Type>();
        let ids: roaring::RoaringBitmap = (0..sample.len())
            .map(|i| values.value(i * 2) as u32)
            .collect();
        assert_eq!(ids.len(), SAMPLE_ROWS as u64, "sample contains duplicates");
        let blocks: roaring::RoaringBitmap = ids.iter().map(|id| id / BLOCK_ROWS as u32).collect();
        assert_eq!(blocks.len(), (SAMPLE_ROWS / BLOCK_ROWS) as u64);
    }

    #[tokio::test]
    async fn test_block_sampling_refills_past_null_run_prefixes() {
        // Every run of 64 rows starts with four or five nulls. A refill smaller
        // than that prefix must not keep reading the null starts of new runs.
        const ROWS: usize = 16384;
        const SAMPLE_ROWS: usize = 1024;
        const BLOCK_ROWS: usize = 64;
        let vectors = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            2,
            Arc::new(Float32Array::from_iter_values(
                (0..ROWS * 2).map(|i| (i / 2) as f32),
            )),
            Some(NullBuffer::from(
                (0..ROWS)
                    .map(|i| i % BLOCK_ROWS >= 4 + (i / BLOCK_ROWS) % 2)
                    .collect::<Vec<_>>(),
            )),
        );
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            vectors.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();

        let still_needed = Arc::new(AtomicUsize::new(SAMPLE_ROWS));
        let rounds = Arc::new(AtomicUsize::new(0));
        let round_count = rounds.clone();
        // One batch per round, so batches count the sequential refill rounds.
        let scan = sample_training_data_scan_by_indices(
            &dataset,
            "vec",
            ROWS,
            SAMPLE_ROWS,
            1,
            None,
            still_needed.clone(),
            None,
            None,
            BLOCK_ROWS,
            None,
        )
        .unwrap()
        .inspect_ok(move |_| {
            round_count.fetch_add(1, Ordering::Relaxed);
        });
        let sample = sample_nullable_fsl(
            "vec",
            SAMPLE_ROWS,
            2 * 4,
            dataset.schema().field("vec").unwrap(),
            Box::pin(scan),
            Some(still_needed),
            None,
        )
        .await
        .unwrap();
        assert_eq!(sample.len(), SAMPLE_ROWS);
        assert_eq!(sample.null_count(), 0);
        let rounds = rounds.load(Ordering::Relaxed);
        assert!(rounds <= 8, "sampling took {rounds} refill rounds");
    }

    #[rstest::rstest]
    #[case::unset(None, Some(1))]
    #[case::rows(Some("64"), Some(64))]
    #[case::zero(Some("0"), None)]
    #[case::not_a_number(Some("many"), None)]
    fn test_parse_ivf_training_sample_block_rows(
        #[case] raw: Option<&str>,
        #[case] expected: Option<usize>,
    ) {
        match (parse_ivf_training_sample_block_rows(raw), expected) {
            (Ok(block_rows), Some(expected)) => assert_eq!(block_rows, expected),
            (Err(error), None) => {
                assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
                assert!(
                    error
                        .to_string()
                        .contains("LANCE_IVF_TRAINING_SAMPLE_BLOCK_ROWS"),
                    "{error}"
                );
            }
            (result, expected) => panic!("expected {expected:?}, got {result:?}"),
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_sample_unseen_training_data_never_repeats_rows(
        #[values(None, Some(vec![1, 3]))] fragments: Option<Vec<u32>>,
    ) {
        let (dataset, expected) = write_id_vectors(256, true, fragments.as_deref()).await;
        let num_rows = count_rows(&dataset, fragments.as_deref()).await.unwrap();
        let drawn_offsets = Arc::new(Mutex::new(RoaringTreemap::new()));
        let mut sampled = roaring::RoaringBitmap::new();
        let mut sample = async |sample_size: usize, max_drawn: usize| {
            let sample = sample_unseen_training_data(
                &dataset,
                "vec",
                sample_size,
                fragments.as_deref(),
                drawn_offsets.clone(),
                max_drawn,
            )
            .await
            .unwrap();
            let values = sample.values().as_primitive::<Float32Type>();
            for id in (0..sample.len()).map(|i| values.value(i * 2) as u32) {
                assert!(
                    expected.contains(id),
                    "row {id} is null, deleted or unselected"
                );
                assert!(sampled.insert(id), "row {id} was sampled twice");
            }
            (sample.len(), drawn_offsets.lock().await.len() as usize)
        };

        // The first call reads past nulls until it holds its four vectors
        let (len, drawn) = sample(4, num_rows).await;
        assert_eq!(len, 4);
        // The next one stops at its cap, then the last takes all remaining rows
        let cap = drawn + (num_rows - drawn) / 2;
        assert_eq!(sample(num_rows, cap).await.1, cap);
        assert_eq!(sample(num_rows, num_rows).await.1, num_rows);
        assert_eq!(sample(1, num_rows).await.0, 0);
        assert_eq!(sampled, expected);
    }

    #[rstest::rstest]
    #[test]
    fn test_random_ranges(
        #[values(99, 100, 102)] num_rows: usize,
        #[values(10, 100)] sample_size: usize,
        // A vector wider than the block still gets a one-row range (#3426).
        #[values((10, 10), (101, 1))] byte_width_and_bin_size: (usize, usize),
    ) {
        // We can just assert that the output when sorted is the same as the input
        let block_size = 100;
        let (byte_width, bin_size) = byte_width_and_bin_size;

        let mut ranges =
            random_ranges(num_rows, sample_size, block_size, byte_width, None).collect::<Vec<_>>();
        ranges.sort_by_key(|r| r.start);
        let expected = (0..num_rows as u64).step_by(bin_size).map(|start| {
            let end = std::cmp::min(start + bin_size as u64, num_rows as u64);
            start..end
        });
        assert_eq!(ranges, expected.collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn test_maybe_sample_training_data_multivector_infers_vectors_per_row() {
        let nrows: usize = 2000;
        let dims: u32 = 8;
        let vectors_per_row: u32 = 2;

        let mv = array::cycle_vec_var(
            array::rand_vec::<Float32Type>(Dimension::from(dims)),
            Dimension::from(vectors_per_row),
            Dimension::from(vectors_per_row + 1),
        );

        let data = gen_batch()
            .col("mv", mv)
            .into_batch_rows(RowCount::from(nrows as u64))
            .unwrap();

        let dataset = InsertBuilder::new("memory://")
            .execute(vec![data])
            .await
            .unwrap();

        let training_data = maybe_sample_training_data(&dataset, "mv", 1000, None)
            .await
            .unwrap();
        assert_eq!(training_data.len(), 1000);
    }

    #[rstest::rstest]
    #[case::f16(arrow::datatypes::DataType::Float16, 2)]
    #[case::f32(arrow::datatypes::DataType::Float32, 4)]
    #[case::f64(arrow::datatypes::DataType::Float64, 8)]
    #[test]
    fn test_fsl_values_to_array_roundtrip(
        #[case] elem_type: arrow::datatypes::DataType,
        #[case] elem_size: usize,
    ) {
        let dim = 4;
        let num_rows = 3;
        // Fill with recognizable byte patterns: each element gets its index as bytes.
        let num_elems = num_rows * dim;
        let values_vec: Vec<u8> = (0..num_elems)
            .flat_map(|i| {
                let mut bytes = vec![0u8; elem_size];
                // Write index into the first bytes (little-endian).
                let i_bytes = (i as u32).to_le_bytes();
                bytes[..i_bytes.len().min(elem_size)]
                    .copy_from_slice(&i_bytes[..i_bytes.len().min(elem_size)]);
                bytes
            })
            .collect();
        let expected_bytes = values_vec.clone();
        let values_buf = MutableBuffer::from(values_vec);

        let dt = DataType::FixedSizeList(
            Arc::new(arrow::datatypes::Field::new("item", elem_type, true)),
            dim as i32,
        );
        let field = lance_core::datatypes::Field::new_arrow("vec", dt, true).unwrap();
        let fsl = fsl_values_to_array(&field, values_buf, num_rows).unwrap();
        assert_eq!(fsl.len(), num_rows);
        assert_eq!(fsl.value_length(), dim as i32);

        // Verify the raw bytes round-tripped correctly.
        let out_data = fsl.values().to_data();
        let out_bytes = out_data.buffers()[0].as_slice();
        assert_eq!(&out_bytes[..expected_bytes.len()], &expected_bytes[..]);
    }

    #[rstest::rstest]
    #[case::f32_nullable(array::rand_vec::<Float32Type>(Dimension::from(8)), true)]
    #[case::f64_nullable(array::rand_vec::<arrow_array::types::Float64Type>(Dimension::from(8)), true)]
    #[case::f32_non_nullable(array::rand_vec::<Float32Type>(Dimension::from(8)), false)]
    #[case::f64_non_nullable(array::rand_vec::<arrow_array::types::Float64Type>(Dimension::from(8)), false)]
    #[tokio::test]
    async fn test_maybe_sample_training_data_fsl(
        #[case] vec_gen: Box<dyn lance_datagen::ArrayGenerator>,
        #[case] nullable: bool,
    ) {
        let nrows: usize = 2000;
        let dims: u32 = 8;
        let sample_size: usize = 500;

        let col_gen = if nullable {
            vec_gen.with_random_nulls(0.5)
        } else {
            vec_gen
        };
        let data = gen_batch()
            .col("vec", col_gen)
            .into_batch_rows(RowCount::from(nrows as u64))
            .unwrap();

        let dataset = InsertBuilder::new("memory://fsl_sample_test")
            .execute(vec![data])
            .await
            .unwrap();

        let training_data = maybe_sample_training_data(&dataset, "vec", sample_size, None)
            .await
            .unwrap();

        assert!(training_data.len() > 0 && training_data.len() <= sample_size);
        assert_eq!(training_data.null_count(), 0);
        assert_eq!(training_data.value_length(), dims as i32);
    }

    /// A dense sample read with one scan holds exactly the rows `take` returns
    /// for the same offsets, across fragments and around deleted rows.
    #[tokio::test]
    async fn test_dense_sample_scan_matches_take() {
        let data = gen_batch()
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(8)))
            .col("id", array::step::<arrow_array::types::Int32Type>())
            .into_batch_rows(RowCount::from(3_000))
            .unwrap();
        let mut dataset = InsertBuilder::new("memory://dense_sample_scan")
            .with_params(&WriteParams {
                max_rows_per_file: 700,
                max_rows_per_group: 100,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        dataset.delete("id % 7 = 3").await.unwrap();
        assert!(dataset.get_fragments().len() > 1);

        let num_rows = dataset.count_rows(None).await.unwrap();
        let indices = generate_random_indices(num_rows, num_rows / 2);
        let field = dataset.schema().field("vec").unwrap().clone();
        let scanned = sample_fsl_by_scan(&dataset, "vec", &indices, 8 * 4, &field)
            .await
            .unwrap();

        let projection = dataset.schema().project(&["vec"]).unwrap();
        let taken = dataset.take(&indices, projection).await.unwrap();
        let values =
            |fsl: &FixedSizeListArray| fsl.values().as_primitive::<Float32Type>().values().to_vec();
        assert_eq!(scanned.len(), indices.len());
        assert_eq!(values(&scanned), values(taken["vec"].as_fixed_size_list()));
    }

    #[rstest::rstest]
    #[case::wide_sparse(16 << 20, 1 << 20, 4096, false)]
    #[case::wide_dense(16 << 20, 4 << 20, 4096, true)]
    #[case::narrow_sparse(64 << 20, 65_536, 512, false)]
    #[case::narrow_moderate(64 << 20, 4 << 20, 512, true)]
    #[case::overflowing_column(usize::MAX, 1, 4096, false)]
    fn test_samples_by_scan(
        #[case] num_rows: usize,
        #[case] sample_rows: usize,
        #[case] byte_width: usize,
        #[case] expected: bool,
    ) {
        assert_eq!(samples_by_scan(num_rows, sample_rows, byte_width), expected);
    }

    #[rstest::rstest]
    #[case::sparse(1_000_000, 100)]
    #[case::dense(100, 80)]
    #[case::exact(100, 100)]
    #[test]
    fn test_generate_random_indices(#[case] num_rows: usize, #[case] k: usize) {
        let indices = generate_random_indices(num_rows, k);
        assert_eq!(indices.len(), k);
        assert!(indices.windows(2).all(|w| w[0] < w[1]));
        assert!(indices.iter().all(|&i| (i as usize) < num_rows));
    }

    #[test]
    fn test_accumulate_fsl_values_with_sliced_array() {
        let dim = 4usize;
        let values: Vec<f32> = (0..40).map(|i| i as f32).collect();
        let fsl = FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(values),
            dim as i32,
        )
        .unwrap();
        let sliced = fsl.slice(3, 4);

        let byte_width = dim * std::mem::size_of::<f32>();
        let mut buf = MutableBuffer::new(0);
        let mut num_rows = 0usize;
        let sliced_ref: ArrayRef = Arc::new(sliced);
        accumulate_fsl_values(
            &mut buf,
            &mut num_rows,
            &sliced_ref,
            byte_width,
            false,
            usize::MAX,
        )
        .unwrap();

        assert_eq!(num_rows, 4);
        let expected: Vec<f32> = (12..28).map(|i| i as f32).collect();
        assert_eq!(buf.typed_data::<f32>(), &expected[..]);
    }

    #[test]
    fn test_filter_finite_training_data() {
        let values = Float32Array::from_iter_values([
            1.0,
            2.0, // finite
            f32::NAN,
            0.0, // non-finite
            3.0,
            4.0, // finite
        ]);
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let training_data = FixedSizeListArray::try_new(field, 2, Arc::new(values), None).unwrap();

        let filtered = filter_finite_training_data(training_data).unwrap();
        assert_eq!(filtered.len(), 2);
        let vals = filtered.values().as_primitive::<Float32Type>();
        assert_eq!(vals.values(), &[1.0, 2.0, 3.0, 4.0]);
    }

    /// Rows past the first parallel check chunk are filtered too, whether a
    /// value is not finite, a value is null, or the whole vector is null.
    #[rstest::rstest]
    #[case::all_finite(None)]
    #[case::nan(Some(f32::NAN))]
    #[case::infinite(Some(f32::INFINITY))]
    fn test_filter_finite_training_data_across_chunks(#[case] bad_value: Option<f32>) {
        let num_rows = 2 * FINITE_CHECK_ROWS + 5;
        let bad_value_row = num_rows - 1;
        let null_value_row = FINITE_CHECK_ROWS + 3;
        let null_vector_row = FINITE_CHECK_ROWS + 4;
        let values = Float32Array::from_iter((0..num_rows * 2).map(|i| match (i / 2, bad_value) {
            (row, Some(value)) if row == bad_value_row => Some(value),
            (row, Some(_)) if row == null_value_row && i % 2 == 0 => None,
            _ => Some(i as f32),
        }));
        let vector_validity = NullBuffer::from_iter(
            (0..num_rows).map(|row| bad_value.is_none() || row != null_vector_row),
        );
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let training_data =
            FixedSizeListArray::try_new(field, 2, Arc::new(values), Some(vector_validity)).unwrap();

        let filtered = filter_finite_training_data(training_data.clone()).unwrap();
        let removed = [null_value_row, null_vector_row, bad_value_row];
        let expected_rows: Vec<usize> = (0..num_rows)
            .filter(|row| bad_value.is_none() || !removed.contains(row))
            .collect();
        assert_eq!(filtered.len(), expected_rows.len());
        let expected_values: Vec<f32> = expected_rows
            .iter()
            .flat_map(|&row| [(2 * row) as f32, (2 * row + 1) as f32])
            .collect();
        assert_eq!(
            filtered.values().as_primitive::<Float32Type>().values(),
            &expected_values[..]
        );
    }

    /// A multivector dataset of `lengths.len()` rows in files of
    /// `rows_per_file` rows: row `i` holds `lengths[i]` 4-d vectors whose
    /// values are all `i`, or is null.
    async fn multivector_rows(lengths: &[Option<usize>], rows_per_file: usize) -> Dataset {
        let total = lengths.iter().flatten().sum::<usize>();
        let mut values = Vec::with_capacity(total * 4);
        for (row, len) in lengths.iter().enumerate() {
            values.extend(std::iter::repeat_n(row as f32, len.unwrap_or(0) * 4));
        }
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
        let item = Arc::new(Field::new("item", vectors.data_type().clone(), true));
        let offsets =
            arrow_buffer::OffsetBuffer::from_lengths(lengths.iter().map(|len| len.unwrap_or(0)));
        let nulls = NullBuffer::from_iter(lengths.iter().map(|len| len.is_some()));
        let lists = arrow_array::ListArray::new(item, offsets, Arc::new(vectors), Some(nulls));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "mv",
            lists.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(lists)]).unwrap();
        InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: rows_per_file,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn test_estimate_multivector_vectors_per_row_is_the_mean() {
        let lengths: Vec<_> = (1..=10).map(Some).collect();
        let dataset = multivector_rows(&lengths, 2).await;
        let n = estimate_multivector_vectors_per_row(&dataset, "mv", lengths.len(), None)
            .await
            .unwrap();
        assert_eq!(n, 5);
    }

    /// Each selected row gives an equal share, and null and empty rows none.
    #[rstest::rstest]
    #[case::whole_table(None, 0..8)]
    #[case::fragments(Some(vec![1, 3]), [2, 3, 6, 7])]
    #[tokio::test]
    async fn test_sample_across_rows_draws_from_every_row(
        #[case] fragment_ids: Option<Vec<u32>>,
        #[case] rows: impl IntoIterator<Item = usize>,
    ) {
        let mut lengths = vec![Some(100); 8];
        lengths.extend([None, Some(0)]);
        let dataset = multivector_rows(&lengths, 2).await;
        let rows: Vec<usize> = rows.into_iter().collect();
        let fragment_ids = fragment_ids.as_deref();
        let num_rows = count_rows(&dataset, fragment_ids).await.unwrap();

        let sample = sample_across_rows(
            &dataset,
            "mv",
            rows.len() * 10,
            rows.len(),
            num_rows,
            fragment_ids,
            None,
        )
        .await
        .unwrap();
        let mut drawn = vec![0; lengths.len()];
        for vector in sample
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .chunks(4)
        {
            drawn[vector[0] as usize] += 1;
        }
        let expected: Vec<usize> = (0..lengths.len())
            .map(|row| if rows.contains(&row) { 10 } else { 0 })
            .collect();
        assert_eq!(drawn, expected);
    }

    /// A row at the large-row threshold takes the cross-row path: the sample
    /// holds the vectors asked for, not whole rows.
    #[tokio::test]
    async fn test_maybe_sample_training_data_large_multivector_rows() {
        let vectors_per_row = LARGE_MULTIVECTOR_ROW_BYTES / 16;
        let dataset = multivector_rows(&[Some(vectors_per_row); 4], 2).await;
        let sample = maybe_sample_training_data(&dataset, "mv", 1000, None)
            .await
            .unwrap();
        assert_eq!(sample.len(), 1000);
        let values = sample.values().as_primitive::<Float32Type>().values();
        for row in 0..4 {
            assert_eq!(values.iter().filter(|&&v| v == row as f32).count(), 250 * 4);
        }
    }

    /// A column that is mostly null or empty trains on the rows that hold
    /// vectors, wherever they are. Row size only routes a sample here, so
    /// small rows stand in for large ones.
    #[rstest::rstest]
    #[case::one_row(1)]
    #[case::three_rows(3)]
    #[tokio::test]
    async fn test_sample_across_rows_finds_sparse_rows(#[case] full: usize) {
        const VECTORS_PER_ROW: usize = 64;
        let mut lengths = vec![None; 4000];
        lengths.extend(vec![Some(0); 96 - full]);
        lengths.extend(vec![Some(VECTORS_PER_ROW); full]);
        let dataset = multivector_rows(&lengths, 256).await;
        for _ in 0..4 {
            let sample = sample_across_rows(
                &dataset,
                "mv",
                VECTORS_PER_ROW,
                LARGE_ROW_SAMPLE_ROWS,
                lengths.len(),
                None,
                None,
            )
            .await
            .unwrap();
            assert_eq!(sample.len(), VECTORS_PER_ROW.div_ceil(full) * full);
        }
    }

    /// Rows that hold nothing do not size the estimate, even when the only
    /// row with vectors lies past more null rows than the fallback scan reads.
    #[rstest::rstest]
    #[case::few_empty(60, vec![Some(0), Some(0), Some(7), Some(7)], 2)]
    #[case::sparse(1100, [vec![Some(0); 95], vec![Some(7)]].concat(), 256)]
    #[tokio::test]
    async fn test_estimate_multivector_vectors_per_row_skips_empty_rows(
        #[case] null_rows: usize,
        #[case] tail: Vec<Option<usize>>,
        #[case] rows_per_file: usize,
    ) {
        let mut lengths = vec![None; null_rows];
        lengths.extend(tail);
        let dataset = multivector_rows(&lengths, rows_per_file).await;
        for _ in 0..8 {
            let n = estimate_multivector_vectors_per_row(&dataset, "mv", lengths.len(), None)
                .await
                .unwrap();
            assert_eq!(n, 7);
        }
    }

    #[tokio::test]
    async fn test_estimate_multivector_vectors_per_row_fallback_1030() {
        let nrows: usize = 256;
        let dims: u32 = 8;

        let mv = array::cycle_vec_var(
            array::rand_vec::<Float32Type>(Dimension::from(dims)),
            Dimension::from(2),
            Dimension::from(3),
        )
        .with_random_nulls(1.0);

        let data = gen_batch()
            .col("mv", mv)
            .into_batch_rows(RowCount::from(nrows as u64))
            .unwrap();

        let dataset = InsertBuilder::new("memory://")
            .execute(vec![data])
            .await
            .unwrap();

        let n = estimate_multivector_vectors_per_row(&dataset, "mv", nrows, None)
            .await
            .unwrap();
        assert_eq!(n, 1030);
    }

    /// Training on chosen fragments samples each in proportion to its rows,
    /// in whatever order the fragments are listed.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_fragment_limited_sample_spans_every_fragment(
        #[values(false, true)] nullable: bool,
    ) {
        const DIM: i32 = 4;
        const ROWS: usize = 1000;
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
            nullable,
        )]));
        // Every value of a row names the fragment it was written to.
        let batch = |fragment: usize| {
            let values = Float32Array::from(vec![fragment as f32; ROWS * DIM as usize]);
            let vectors = FixedSizeListArray::try_new_from_values(values, DIM).unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors) as ArrayRef]).unwrap()
        };
        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![batch(0)])
            .await
            .unwrap();
        for fragment in 1..6 {
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(batch(fragment))], schema.clone()),
                    None,
                )
                .await
                .unwrap();
        }
        let ids = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();

        let sample =
            maybe_sample_training_data(&dataset, "vec", 600, Some(&[ids[5], ids[1], ids[3]]))
                .await
                .unwrap();
        let values = sample.values().as_primitive::<Float32Type>();
        let mut counts = [0; 6];
        for row in 0..sample.len() {
            counts[values.value(row * DIM as usize) as usize] += 1;
        }
        assert_eq!(counts[0] + counts[2] + counts[4], 0, "{counts:?}");
        for fragment in [1, 3, 5] {
            assert!((120..=280).contains(&counts[fragment]), "{counts:?}");
        }
    }

    // Creates a dataset with three fragments holding 100, 200, and 150 rows.
    async fn make_three_fragment_dataset() -> Dataset {
        use arrow_array::{RecordBatch, RecordBatchIterator};
        use arrow_schema::Schema as ArrowSchema;

        let schema = Arc::new(ArrowSchema::new(vec![arrow_schema::Field::new(
            "x",
            arrow_schema::DataType::Float32,
            false,
        )]));

        let make_batch = |n: usize| -> RecordBatch {
            let arr: ArrayRef = Arc::new(Float32Array::from_iter_values((0..n).map(|i| i as f32)));
            RecordBatch::try_new(schema.clone(), vec![arr]).unwrap()
        };

        let mut dataset = InsertBuilder::new("memory://test_count_rows_util")
            .execute(vec![make_batch(100)])
            .await
            .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(make_batch(200))], schema.clone()),
                None,
            )
            .await
            .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(make_batch(150))], schema.clone()),
                None,
            )
            .await
            .unwrap();

        dataset
    }

    #[tokio::test]
    async fn test_count_rows_none() {
        let dataset = make_three_fragment_dataset().await;
        assert_eq!(dataset.get_fragments().len(), 3);
        assert_eq!(count_rows(&dataset, None).await.unwrap(), 450);
    }

    #[tokio::test]
    async fn test_count_rows_sorted_fragment_ids() {
        let dataset = make_three_fragment_dataset().await;
        let ids: Vec<u32> = dataset
            .get_fragments()
            .iter()
            .map(|f| f.id() as u32)
            .collect();
        // Skip the middle fragment (200 rows); expect 100 + 150 = 250.
        let result = count_rows(&dataset, Some(&[ids[0], ids[2]])).await.unwrap();
        assert_eq!(result, 250);
    }

    #[tokio::test]
    async fn test_count_rows_unsorted_fragment_ids() {
        let dataset = make_three_fragment_dataset().await;
        let ids: Vec<u32> = dataset
            .get_fragments()
            .iter()
            .map(|f| f.id() as u32)
            .collect();
        // Pass the same two fragments in reverse (unsorted) order; result must match.
        let result = count_rows(&dataset, Some(&[ids[2], ids[0]])).await.unwrap();
        assert_eq!(result, 250);
    }

    /// Nullable FSL with fragment-limited sampling must fill the requested sample
    /// size when enough non-null rows exist, and terminate cleanly when all
    /// selected rows are null.
    #[tokio::test]
    async fn test_maybe_sample_training_data_fsl_nullable_fragment_limited() {
        let nrows: usize = 2000;
        let dims: u32 = 8;
        let sample_size: usize = 500;

        for (case, null_probability, expected_len) in
            [("partial_nulls", 0.5, sample_size), ("all_nulls", 1.0, 0)]
        {
            let col_gen = array::rand_vec::<Float32Type>(Dimension::from(dims))
                .with_random_nulls(null_probability);
            let data = gen_batch()
                .col("vec", col_gen)
                .into_batch_rows(RowCount::from(nrows as u64))
                .unwrap();

            let dataset = InsertBuilder::new("memory://")
                .execute(vec![data])
                .await
                .unwrap();

            let fragment_ids: Vec<u32> = dataset
                .get_fragments()
                .iter()
                .map(|f| f.id() as u32)
                .collect();

            let training_data =
                maybe_sample_training_data(&dataset, "vec", sample_size, Some(&fragment_ids))
                    .await
                    .unwrap();

            assert_eq!(training_data.len(), expected_len, "{case}");
            assert_eq!(training_data.null_count(), 0, "{case}");
            assert_eq!(training_data.value_length(), dims as i32, "{case}");
        }
    }

    /// Scan-side regression: each fragment-limited producer round must read at
    /// most the consumer's outstanding demand. Driving the producer directly
    /// with a fixed `still_needed` and inspecting the raw batch size catches
    /// over-reads that a post-truncation output-length check cannot.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_sample_fragment_scan_round_caps_at_still_needed(
        #[values(1, 4)] batch_readahead: usize,
    ) {
        let nrows: usize = 4000;
        let dims: u32 = 8;
        let still: usize = 500;

        let col_gen = array::rand_vec::<Float32Type>(Dimension::from(dims)).with_random_nulls(0.5);
        let data = gen_batch()
            .col("vec", col_gen)
            .into_batch_rows(RowCount::from(nrows as u64))
            .unwrap();

        let dataset = InsertBuilder::new("memory://fsl_scan_round_cap_test")
            .execute(vec![data])
            .await
            .unwrap();

        let fragment_ids: Vec<u32> = dataset
            .get_fragments()
            .iter()
            .map(|f| f.id() as u32)
            .collect();
        let num_rows = count_rows(&dataset, Some(&fragment_ids)).await.unwrap();

        // Use small batches to exercise prefetch across a round without
        // allocating the production 64 MiB per batch.
        let still_needed = Arc::new(AtomicUsize::new(still));
        let mut scan = sample_training_data_scan_by_indices(
            &dataset,
            "vec",
            num_rows,
            128,
            batch_readahead,
            Some(&fragment_ids),
            still_needed.clone(),
            None,
            None,
            1,
            None,
        )
        .unwrap();

        let mut rows_read = 0;
        while rows_read < still {
            let batch = scan.next().await.unwrap().unwrap();
            assert_eq!(batch.num_rows(), 128.min(still - rows_read));
            rows_read += batch.num_rows();
            still_needed.store(still - rows_read, Ordering::Relaxed);
        }
        // Queuing the next round ahead of the consumer would use stale demand
        // and leave extra prefetched rows here after the sample was satisfied.
        assert!(scan.next().await.is_none());
    }

    #[test]
    fn test_accumulate_fsl_values_respects_max_rows() {
        let dim: usize = 4;
        let total_rows: usize = 100;
        let max_rows: usize = 16;
        let byte_width = dim * std::mem::size_of::<f32>();

        let values: Vec<f32> = (0..total_rows * dim).map(|i| i as f32).collect();
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32)
            .unwrap();
        let arr: ArrayRef = Arc::new(fsl);

        let mut buf = MutableBuffer::new(0);
        let mut num_rows = 0usize;
        accumulate_fsl_values(&mut buf, &mut num_rows, &arr, byte_width, true, max_rows).unwrap();

        assert_eq!(num_rows, max_rows);
        assert_eq!(buf.len(), max_rows * byte_width);

        let values: Vec<f32> = (0..total_rows * dim).map(|i| i as f32).collect();
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));

        // Every other row is null, leaving 50 non-null rows.
        let mut nulls_builder = BooleanBufferBuilder::new(total_rows);
        for i in 0..total_rows {
            nulls_builder.append(i % 2 == 0);
        }
        let nulls = NullBuffer::new(nulls_builder.finish());

        let fsl = FixedSizeListArray::try_new(
            item_field,
            dim as i32,
            Arc::new(Float32Array::from(values)),
            Some(nulls),
        )
        .unwrap();
        let arr: ArrayRef = Arc::new(fsl);

        let mut buf = MutableBuffer::new(0);
        let mut num_rows = 0usize;
        accumulate_fsl_values(&mut buf, &mut num_rows, &arr, byte_width, true, max_rows).unwrap();

        assert_eq!(num_rows, max_rows);
        assert_eq!(buf.len(), max_rows * byte_width);
    }

    #[test]
    fn test_training_sample_batch_and_readahead_for_limit() {
        let byte_width = 256 * 4;
        // Uncapped / >= 2 GiB preserves the 64 MiB default chunk & parallel readahead.
        assert_eq!(
            training_sample_batch_rows_for_limit(byte_width, None).unwrap(),
            TRAINING_SAMPLE_BATCH_BYTES / byte_width
        );
        assert_eq!(
            training_sample_readahead_for_limit(131_072, byte_width, 8, None).unwrap(),
            2
        );
        // Constrained 384 MiB cgroup shrinks batch to limit/64 (6 MiB) and readahead to 1.
        let limit_384m = Some(384 * 1024 * 1024);
        assert_eq!(
            training_sample_batch_rows_for_limit(byte_width, limit_384m).unwrap(),
            (6 * 1024 * 1024) / byte_width
        );
        assert_eq!(
            training_sample_readahead_for_limit(131_072, byte_width, 8, limit_384m).unwrap(),
            1
        );
    }

    #[test]
    fn test_get_column_from_batch_merges_parent_struct_nulls() {
        use arrow_array::StructArray;
        use arrow_buffer::NullBuffer;
        use arrow_schema::{Fields, Schema as ArrowSchema};

        let dim = 2;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_field = Arc::new(Field::new(
            "embedding",
            DataType::FixedSizeList(item_field.clone(), dim),
            false,
        ));
        // 4 rows, all finite child values; row 1 has a null parent struct.
        let values = Float32Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let child =
            Arc::new(FixedSizeListArray::try_new(item_field, dim, Arc::new(values), None).unwrap());
        let parent_nulls = NullBuffer::from(vec![true, false, true, true]);
        let struct_arr = StructArray::try_new(
            Fields::from(vec![vec_field.clone()]),
            vec![child as ArrayRef],
            Some(parent_nulls),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "data",
            struct_arr.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(struct_arr)]).unwrap();

        let extracted = get_column_from_batch(&batch, "data.embedding").unwrap();
        assert_eq!(extracted.len(), 4);
        assert!(extracted.is_valid(0));
        assert!(extracted.is_null(1));
        assert!(extracted.is_valid(2));
        assert!(extracted.is_valid(3));

        // Sliced batch preserves parent validity alignment.
        let sliced = batch.slice(1, 3);
        let extracted_sliced = get_column_from_batch(&sliced, "data.embedding").unwrap();
        assert_eq!(extracted_sliced.len(), 3);
        assert!(extracted_sliced.is_null(0));
        assert!(extracted_sliced.is_valid(1));
        assert!(extracted_sliced.is_valid(2));
    }

    #[tokio::test]
    async fn test_sample_fsl_by_scan_excludes_parent_and_element_nulls() {
        use arrow_array::{RecordBatchIterator, StructArray};
        use arrow_buffer::NullBuffer;
        use arrow_schema::{Fields, Schema as ArrowSchema};

        let dim = 2i32;
        let byte_width = (dim as usize) * std::mem::size_of::<f32>();

        // Case A: Non-null FSL with nullable child element where row 1 has a null component.
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let values_with_null = Float32Array::from(vec![
            Some(10.0),
            Some(11.0), // row 0 valid
            Some(20.0),
            None, // row 1 inner null -> must be excluded
            Some(30.0),
            Some(31.0), // row 2 valid
            Some(40.0),
            Some(41.0), // row 3 valid
        ]);
        let fsl =
            FixedSizeListArray::try_new(item_field.clone(), dim, Arc::new(values_with_null), None)
                .unwrap();
        let schema_a = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            fsl.data_type().clone(),
            false,
        )]));
        let batch_a = RecordBatch::try_new(schema_a.clone(), vec![Arc::new(fsl)]).unwrap();
        let ds_a = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch_a)], schema_a),
            "memory://sample_fsl_by_scan_elem_null",
            None,
        )
        .await
        .unwrap();
        let field_a = ds_a.schema().field("vec").unwrap();
        let sampled_a = sample_fsl_by_scan(&ds_a, "vec", &[0, 1, 2, 3], byte_width, field_a)
            .await
            .unwrap();
        assert_eq!(sampled_a.len(), 3);
        let flat_a = sampled_a.values().as_primitive::<Float32Type>().values();
        assert_eq!(flat_a, &[10.0, 11.0, 30.0, 31.0, 40.0, 41.0]);

        // Case B: Nullable parent struct with finite child values where row 1 parent is null.
        let vec_field = Arc::new(Field::new(
            "embedding",
            DataType::FixedSizeList(item_field.clone(), dim),
            false,
        ));
        let finite_child = FixedSizeListArray::try_new(
            item_field,
            dim,
            Arc::new(Float32Array::from(vec![
                1.0, 2.0, 99.0, 99.0, 5.0, 6.0, 7.0, 8.0,
            ])),
            None,
        )
        .unwrap();
        let struct_arr = StructArray::try_new(
            Fields::from(vec![vec_field]),
            vec![Arc::new(finite_child) as ArrayRef],
            Some(NullBuffer::from(vec![true, false, true, true])),
        )
        .unwrap();
        let schema_b = Arc::new(ArrowSchema::new(vec![Field::new(
            "data",
            struct_arr.data_type().clone(),
            true,
        )]));
        let batch_b = RecordBatch::try_new(schema_b.clone(), vec![Arc::new(struct_arr)]).unwrap();
        let ds_b = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch_b)], schema_b),
            "memory://sample_fsl_by_scan_parent_null",
            None,
        )
        .await
        .unwrap();
        assert!(field_path_is_nullable(ds_b.schema(), "data.embedding"));
        let field_b = ds_b.schema().field("data.embedding").unwrap();
        let sampled_b =
            sample_fsl_by_scan(&ds_b, "data.embedding", &[0, 1, 2, 3], byte_width, field_b)
                .await
                .unwrap();
        assert_eq!(sampled_b.len(), 3);
        let flat_b = sampled_b.values().as_primitive::<Float32Type>().values();
        assert_eq!(flat_b, &[1.0, 2.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[tokio::test]
    async fn test_fragment_scoped_non_nullable_fsl_inner_nulls_refill() {
        use crate::dataset::{WriteMode, WriteParams};
        use arrow_array::RecordBatchIterator;
        use arrow_schema::Schema as ArrowSchema;

        let dim = 4i32;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(item_field.clone(), dim),
            false,
        )]));
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();

        // Two fragments, 100 rows each; every odd row has a null inner element.
        // 100 valid rows exist in total across both fragments.
        for frag_idx in 0..2u32 {
            let mut vals = Vec::with_capacity(100 * dim as usize);
            for row in 0..100u32 {
                let base = (frag_idx * 1000 + row) as f32;
                for d in 0..dim as u32 {
                    if row % 2 == 1 && d == 1 {
                        vals.push(None);
                    } else {
                        vals.push(Some(base + d as f32 * 0.1));
                    }
                }
            }
            let fsl = FixedSizeListArray::try_new(
                item_field.clone(),
                dim,
                Arc::new(Float32Array::from(vals)),
                None,
            )
            .unwrap();
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
            let mode = if frag_idx == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            };
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                uri,
                Some(WriteParams {
                    mode,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        }

        let ds = Dataset::open(uri).await.unwrap();
        let frag_ids: Vec<u32> = ds.get_fragments().iter().map(|f| f.id() as u32).collect();
        assert_eq!(frag_ids.len(), 2);

        // Request 80 rows (< 200 total rows so sampling path is taken); inner-null
        // rows must be rejected and refilled so we receive exactly 80 valid rows.
        let sampled = maybe_sample_training_data(&ds, "vec", 80, Some(&frag_ids))
            .await
            .unwrap();
        assert_eq!(sampled.len(), 80);
        assert_eq!(sampled.null_count(), 0);
        assert_eq!(sampled.values().null_count(), 0);
        let flat = sampled.values().as_primitive::<Float32Type>().values();
        for row in 0..80 {
            let v0 = flat[row * dim as usize];
            assert_eq!(
                (v0.round() as u32) % 2,
                0,
                "odd rows had inner nulls and must be excluded"
            );
        }
    }

    #[tokio::test]
    async fn test_fragment_scoped_non_nullable_fsl_deletions_and_shuffle() {
        use crate::dataset::{WriteMode, WriteParams};
        use arrow_array::{Int32Array, RecordBatchIterator};
        use arrow_schema::Schema as ArrowSchema;

        let dim = 4i32;
        let item_field = Arc::new(Field::new("item", DataType::Float32, false));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(item_field.clone(), dim),
                false,
            ),
        ]));
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();

        // 4 fragments x 200 rows with clustered per-fragment vector values.
        for frag_idx in 0..4i32 {
            let ids: Vec<i32> = (0..200).map(|r| frag_idx * 1000 + r).collect();
            let vals: Vec<f32> = ids
                .iter()
                .flat_map(|&id| std::iter::repeat_n(id as f32, dim as usize))
                .collect();
            let fsl = FixedSizeListArray::try_new(
                item_field.clone(),
                dim,
                Arc::new(Float32Array::from(vals)),
                None,
            )
            .unwrap();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(ids)), Arc::new(fsl)],
            )
            .unwrap();
            let mode = if frag_idx == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            };
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                uri,
                Some(WriteParams {
                    mode,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        }

        // Delete half the rows in every fragment (even IDs).
        let mut ds = Dataset::open(uri).await.unwrap();
        ds.delete("id % 2 = 0").await.unwrap();
        let ds = Dataset::open(uri).await.unwrap();
        let frag_ids: Vec<u32> = ds.get_fragments().iter().map(|f| f.id() as u32).collect();
        assert_eq!(frag_ids.len(), 4);

        // 400 live rows remain across 4 fragments; sample 200 rows.
        let sampled = maybe_sample_training_data(&ds, "vec", 200, Some(&frag_ids))
            .await
            .unwrap();
        assert_eq!(sampled.len(), 200);
        let flat = sampled.values().as_primitive::<Float32Type>().values();
        let mut prefix_frags = std::collections::HashSet::new();
        for row in 0..200 {
            let id = flat[row * dim as usize].round() as i32;
            assert_eq!(id % 2, 1, "deleted even row id={id} must not be sampled");
            if row < 32 {
                prefix_frags.insert(id / 1000);
            }
        }
        // Output must be shuffled so hierarchical k-means training prefixes
        // mix multiple fragments rather than reading only fragment 0.
        assert!(
            prefix_frags.len() >= 2,
            "expected shuffled prefix across clustered fragments, got {:?}",
            prefix_frags
        );
    }
}
