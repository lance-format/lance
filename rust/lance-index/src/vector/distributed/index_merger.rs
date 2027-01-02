// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index merging mechanisms for distributed vector index building

use crate::progress::IndexBuildProgress;
use crate::vector::shared::partition_merger::{
    SupportedIvfIndexType, write_unified_ivf_and_index_metadata,
};
use crate::vector::shared::partition_writer::{
    DEFAULT_MERGE_READ_BATCH_ROWS, PackedRqStreamUnpacker, RQ_PACK_BLOCK_ROWS,
    SpillPqPartitionTransposer, SpillPqPartitionUntransposer, StreamingRqPartitionWriter,
    byte_bounded_batch_rows, estimate_schema_row_bytes, merge_chunk_target_bytes,
    merge_window_byte_budget_for_limit, pq_spill_chunk_bytes, write_pq_batches_in_memory,
};
use arrow::datatypes::Float32Type;
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch};
use futures::StreamExt as _;
use lance_arrow::DataTypeExt;
use lance_core::{Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, ROW_ID_FIELD, Result};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use crate::IndexMetadata as IndexMetaSchema;
use crate::pb;
use crate::scalar::OldIndexDataFilter;
#[cfg(test)]
use crate::vector::bq::storage::RABIT_CODE_COLUMN;
use crate::vector::bq::storage::{
    RABIT_METADATA_KEY, RabitQuantizationMetadata, RabitQueryEstimator, rabit_binary_code_field,
    rabit_ex_code_field,
};
use crate::vector::bq::transform::{
    ADD_FACTORS_FIELD, ERROR_FACTORS_FIELD, EX_ADD_FACTORS_FIELD, EX_SCALE_FACTORS_FIELD,
    SCALE_FACTORS_FIELD,
};
use crate::vector::bq::validate_rq_num_bits;
use crate::vector::flat::index::FlatMetadata;
use crate::vector::ivf::storage::{IVF_METADATA_KEY, IvfModel as IvfStorageModel};
use crate::vector::pq::storage::{PQ_METADATA_KEY, ProductQuantizationMetadata};
use crate::vector::quantizer::QuantizerMetadata;
use crate::vector::sq::storage::{SQ_METADATA_KEY, ScalarQuantizationMetadata};
use crate::vector::storage::STORAGE_METADATA_KEY;
use crate::vector::{DISTANCE_TYPE_KEY, PQ_CODE_COLUMN, SQ_CODE_COLUMN};
use crate::{INDEX_AUXILIARY_FILE_NAME, INDEX_METADATA_SCHEMA_KEY};
use arrow_row::{RowConverter, SortField};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::reader::{FileReader as V2Reader, FileReaderOptions as V2ReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions;
use lance_file::writer::{FileWriter as V2Writer, FileWriter, FileWriterOptions};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::spill::{LocalSpillStore, SpillStore};
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::DistanceType;
use prost::Message;
use std::future::Future;
use std::pin::Pin;
use std::sync::LazyLock;

const ROW_ID_READ_BATCH_SIZE: u32 = 64 * 1024;
const DEFAULT_PARTITION_WINDOW_SIZE: usize = 512;
const PARTITION_WINDOW_SIZE_ENV: &str = "LANCE_IVF_PQ_MERGE_PARTITION_WINDOW_SIZE";
const DEFAULT_PARTITION_PREFETCH_WINDOW_COUNT: usize = 2;
const CONSTRAINED_PARTITION_PREFETCH_WINDOW_COUNT: usize = 1;
const PARTITION_PREFETCH_WINDOW_COUNT_ENV: &str =
    "LANCE_IVF_PQ_MERGE_PARTITION_PREFETCH_WINDOW_COUNT";
const DEFAULT_MAX_SHARD_CONCURRENCY: usize = 16;
const CONSTRAINED_MAX_SHARD_CONCURRENCY: usize = 2;

static PARTITION_WINDOW_SIZE: LazyLock<usize> = LazyLock::new(|| {
    std::env::var(PARTITION_WINDOW_SIZE_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_PARTITION_WINDOW_SIZE)
});
static PARTITION_PREFETCH_WINDOW_COUNT_OVERRIDE: LazyLock<Option<usize>> = LazyLock::new(|| {
    std::env::var(PARTITION_PREFETCH_WINDOW_COUNT_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
});

#[cfg(any(test, feature = "test-oracle"))]
tokio::task_local! {
    static TEST_MERGE_WINDOW_BYTE_BUDGET: usize;
}

/// Test-only task-local override for the distributed merge window byte budget,
/// allowing integration tests in downstream crates (`lance`) to force
/// `PartitionWork::StreamDirect` spilling through `Dataset::execute_index_merge_task`
/// without mutating process-global env vars or allocating multi-hundred-MiB fixtures.
#[cfg(any(test, feature = "test-oracle"))]
#[doc(hidden)]
pub async fn with_merge_window_byte_budget_for_test<F: std::future::Future>(
    budget_bytes: usize,
    fut: F,
) -> F::Output {
    TEST_MERGE_WINDOW_BYTE_BUDGET
        .scope(budget_bytes.max(1), fut)
        .await
}

#[derive(Debug, Clone, Copy)]
struct MergeMemoryConfig {
    partition_window_size: usize,
    window_byte_budget: usize,
    chunk_target_bytes: usize,
    pq_spill_chunk_bytes: usize,
    prefetch_window_count: usize,
    max_shard_concurrency: usize,
    stream_readahead: u32,
}

impl MergeMemoryConfig {
    fn from_env_and_cgroup() -> Self {
        #[allow(unused_mut)]
        let mut cfg = Self::for_memory_limit(
            lance_core::memory::cgroup_memory_limit_bytes(),
            *PARTITION_WINDOW_SIZE,
            *PARTITION_PREFETCH_WINDOW_COUNT_OVERRIDE,
        );
        #[cfg(any(test, feature = "test-oracle"))]
        if let Ok(budget) = TEST_MERGE_WINDOW_BYTE_BUDGET.try_with(|&b| b) {
            cfg.window_byte_budget = budget;
            cfg.chunk_target_bytes = budget.max(1);
            cfg.pq_spill_chunk_bytes = budget.max(1);
        }
        cfg
    }

    fn for_memory_limit(
        memory_limit: Option<u64>,
        partition_window_size: usize,
        prefetch_override: Option<usize>,
    ) -> Self {
        let is_constrained =
            lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some();
        let window_byte_budget = merge_window_byte_budget_for_limit(memory_limit);
        let chunk_target_bytes = merge_chunk_target_bytes(window_byte_budget);
        let spill_chunk_bytes = pq_spill_chunk_bytes(window_byte_budget);
        let prefetch_window_count = prefetch_override.unwrap_or(if is_constrained {
            CONSTRAINED_PARTITION_PREFETCH_WINDOW_COUNT
        } else {
            DEFAULT_PARTITION_PREFETCH_WINDOW_COUNT
        });
        let max_shard_concurrency = if is_constrained {
            CONSTRAINED_MAX_SHARD_CONCURRENCY
        } else {
            DEFAULT_MAX_SHARD_CONCURRENCY
        };
        let stream_readahead = if is_constrained { 1u32 } else { 2u32 };
        Self {
            partition_window_size: partition_window_size.max(1),
            window_byte_budget,
            chunk_target_bytes,
            pq_spill_chunk_bytes: spill_chunk_bytes,
            prefetch_window_count: prefetch_window_count.max(1),
            max_shard_concurrency,
            stream_readahead,
        }
    }
}

/// Strict bitwise equality check for FixedSizeListArray values.
/// Returns true only if length, value_length and all underlying primitive values are equal.
fn fixed_size_list_equal(a: &FixedSizeListArray, b: &FixedSizeListArray) -> bool {
    if a.len() != b.len() || a.value_length() != b.value_length() {
        return false;
    }
    use arrow_schema::DataType;
    match (a.value_type(), b.value_type()) {
        (DataType::Float32, DataType::Float32) => {
            let va = a.values().as_primitive::<Float32Type>();
            let vb = b.values().as_primitive::<Float32Type>();
            va.values() == vb.values()
        }
        (DataType::Float64, DataType::Float64) => {
            let va = a.values().as_primitive::<arrow_array::types::Float64Type>();
            let vb = b.values().as_primitive::<arrow_array::types::Float64Type>();
            va.values() == vb.values()
        }
        (DataType::Float16, DataType::Float16) => {
            let va = a.values().as_primitive::<arrow_array::types::Float16Type>();
            let vb = b.values().as_primitive::<arrow_array::types::Float16Type>();
            va.values() == vb.values()
        }
        (DataType::UInt8, DataType::UInt8) => {
            let va = a.values().as_primitive::<UInt8Type>();
            let vb = b.values().as_primitive::<UInt8Type>();
            va.values() == vb.values()
        }
        _ => false,
    }
}

/// Relaxed numeric equality check within tolerance to accommodate minor serialization
/// differences while still enforcing global-training invariants.
fn fixed_size_list_almost_equal(a: &FixedSizeListArray, b: &FixedSizeListArray, tol: f32) -> bool {
    if a.len() != b.len() || a.value_length() != b.value_length() {
        return false;
    }
    use arrow_schema::DataType;
    match (a.value_type(), b.value_type()) {
        (DataType::Float32, DataType::Float32) => {
            let va = a.values().as_primitive::<Float32Type>();
            let vb = b.values().as_primitive::<Float32Type>();
            let av = va.values();
            let bv = vb.values();
            if av.len() != bv.len() {
                return false;
            }
            for i in 0..av.len() {
                if av[i].is_nan() || bv[i].is_nan() {
                    return false;
                }
                if (av[i] - bv[i]).abs() > tol {
                    return false;
                }
            }
            true
        }
        (DataType::Float64, DataType::Float64) => {
            let va = a.values().as_primitive::<arrow_array::types::Float64Type>();
            let vb = b.values().as_primitive::<arrow_array::types::Float64Type>();
            let av = va.values();
            let bv = vb.values();
            if av.len() != bv.len() {
                return false;
            }
            for i in 0..av.len() {
                if av[i].is_nan() || bv[i].is_nan() {
                    return false;
                }
                if (av[i] - bv[i]).abs() > tol as f64 {
                    return false;
                }
            }
            true
        }
        (DataType::Float16, DataType::Float16) => {
            let va = a.values().as_primitive::<arrow_array::types::Float16Type>();
            let vb = b.values().as_primitive::<arrow_array::types::Float16Type>();
            let av = va.values();
            let bv = vb.values();
            if av.len() != bv.len() {
                return false;
            }
            for i in 0..av.len() {
                let da = av[i].to_f32();
                let db = bv[i].to_f32();
                if da.is_nan() || db.is_nan() {
                    return false;
                }
                if (da - db).abs() > tol {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn ensure_fixed_size_list_compatible(
    what: &str,
    reference: &FixedSizeListArray,
    candidate: &FixedSizeListArray,
) -> Result<()> {
    if !fixed_size_list_equal(reference, candidate) {
        const TOL: f32 = 1e-5;
        if !fixed_size_list_almost_equal(reference, candidate, TOL) {
            return Err(Error::index(format!("{what} mismatch across shards")));
        }
        log::warn!("{what} differs within tolerance; proceeding with first shard value");
    }
    Ok(())
}

/// Each `IVF_RQ` build draws a random rotation unless one is supplied, so segments
/// trained independently do not share a rotation and cannot be merged.
const RQ_SHARED_ROTATION_HINT: &str = "segments are mergeable only when every one is built with the same RQ rotation model (`RQBuildParams::rotation`; `rabitq_model` in Python, `RQBuildParams.Builder.setModel` in Java)";

/// Lists the RQ metadata fields on which `candidate` differs from `reference`, with both
/// values (except the rotation signs), so a failed merge names what to align.
fn rq_shard_mismatches(
    reference: &RabitQuantizationMetadata,
    candidate: &RabitQuantizationMetadata,
) -> Vec<String> {
    let mut mismatches = Vec::new();
    if reference.code_dim != candidate.code_dim {
        mismatches.push(format!(
            "code_dim {} vs {}",
            reference.code_dim, candidate.code_dim
        ));
    }
    if reference.num_bits != candidate.num_bits {
        mismatches.push(format!(
            "num_bits {} vs {}",
            reference.num_bits, candidate.num_bits
        ));
    }
    if reference.rotation_type != candidate.rotation_type {
        mismatches.push(format!(
            "rotation_type {:?} vs {:?}",
            reference.rotation_type, candidate.rotation_type
        ));
    }
    if reference.query_estimator != candidate.query_estimator {
        mismatches.push(format!(
            "query_estimator {:?} vs {:?}",
            reference.query_estimator, candidate.query_estimator
        ));
    }
    if reference.fast_rotation_signs != candidate.fast_rotation_signs {
        mismatches.push("fast_rotation_signs differ".to_string());
    }
    mismatches
}

async fn try_read_ivf_proto(reader: &V2Reader) -> Result<Option<pb::Ivf>> {
    let Some(ivf_idx) = reader.metadata().file_schema.metadata.get(IVF_METADATA_KEY) else {
        return Ok(None);
    };
    let ivf_idx = ivf_idx
        .parse()
        .map_err(|_| Error::index("IVF index parse error".to_string()))?;
    let bytes = reader.read_global_buffer(ivf_idx).await?;
    Ok(Some(pb::Ivf::decode(bytes)?))
}

fn ivf_centroids_from_proto(ivf: &pb::Ivf) -> Result<Option<FixedSizeListArray>> {
    ivf.centroids_tensor
        .as_ref()
        .map(FixedSizeListArray::try_from)
        .transpose()
}

async fn open_sibling_index_reader(
    storage: &lance_io::storage::Storage,
    sched: &Arc<ScanScheduler>,
    idx_path: &lance_io::storage::Path,
) -> Result<Option<V2Reader>> {
    if !storage.exists(idx_path).await? {
        return Ok(None);
    }

    let fh = sched
        .open_file(idx_path, &CachedFileSize::unknown())
        .await?;
    Ok(Some(
        V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?,
    ))
}

fn read_rq_shard_metadata(
    schema_metadata: &std::collections::HashMap<String, String>,
) -> Result<RabitQuantizationMetadata> {
    let parse = |json: &str| {
        serde_json::from_str::<RabitQuantizationMetadata>(json)
            .map_err(|e| Error::index(format!("RQ metadata parse error: {}", e)))
    };
    if let Some(rq_json) = schema_metadata.get(RABIT_METADATA_KEY) {
        return parse(rq_json);
    }
    let Some(storage_meta_json) = schema_metadata.get(STORAGE_METADATA_KEY) else {
        return Err(Error::index("RQ metadata missing".to_string()));
    };
    let storage_metadata_vec: Vec<String> = serde_json::from_str(storage_meta_json)
        .map_err(|e| Error::index(format!("Failed to parse storage metadata: {}", e)))?;
    storage_metadata_vec
        .first()
        .and_then(|first_meta| serde_json::from_str(first_meta).ok())
        .ok_or_else(|| Error::index("RQ metadata missing in storage metadata".to_string()))
}

/// Whether the RQ shard at `aux_path` stores row-major codes, as a
/// distributed build writes them before a merge packs them. A file without
/// readable RQ metadata is not such a shard.
#[doc(hidden)]
pub async fn rq_shard_stores_row_major_codes(
    storage: &lance_io::storage::Storage,
    aux_path: &lance_io::storage::Path,
    size_bytes: u64,
) -> Result<bool> {
    let sched = ScanScheduler::new(
        Arc::new(storage.clone()),
        SchedulerConfig::max_bandwidth(storage),
    );
    let file = sched
        .open_file(aux_path, &CachedFileSize::new(size_bytes))
        .await?;
    let schema = V2Reader::read_schema(&file).await?;
    Ok(read_rq_shard_metadata(&schema.metadata).is_ok_and(|metadata| !metadata.packed))
}

/// Open a segment directory's auxiliary file for metadata or column reads.
async fn open_aux_reader(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
) -> Result<V2Reader> {
    let sched = ScanScheduler::new(
        Arc::new(storage.clone()),
        SchedulerConfig::max_bandwidth(storage),
    );
    let aux_path = segment_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
    let fh = sched
        .open_file(&aux_path, &CachedFileSize::unknown())
        .await?;
    V2Reader::try_open(
        fh,
        None,
        Arc::default(),
        &lance_core::cache::LanceCache::no_cache(),
        V2ReaderOptions::default(),
    )
    .await
}

/// Read a segment's durable IVF centroids, if it stores a tensor model.
pub async fn read_segment_ivf_centroids(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
) -> Result<Option<FixedSizeListArray>> {
    let reader = open_segment_index_reader(storage, segment_dir).await?;
    let Some(ivf) = try_read_ivf_proto(&reader).await? else {
        return Ok(None);
    };
    ivf_centroids_from_proto(&ivf)
}

#[derive(Clone)]
enum SegmentQuantizerModel {
    Rq(RabitQuantizationMetadata),
    Pq(ProductQuantizationMetadata),
    Sq(ScalarQuantizationMetadata),
}

fn parse_quantizer_model(
    json: &str,
    segment_dir: &lance_io::storage::Path,
) -> Result<SegmentQuantizerModel> {
    if let Ok(rq) = serde_json::from_str::<RabitQuantizationMetadata>(json) {
        return Ok(SegmentQuantizerModel::Rq(rq));
    }
    if let Ok(pq) = serde_json::from_str::<ProductQuantizationMetadata>(json) {
        return Ok(SegmentQuantizerModel::Pq(pq));
    }
    if let Ok(sq) = serde_json::from_str::<ScalarQuantizationMetadata>(json) {
        return Ok(SegmentQuantizerModel::Sq(sq));
    }
    Err(Error::index(format!(
        "segment {segment_dir} carries an unrecognized quantizer model"
    )))
}

fn try_parse_quantizer_model(json: &str) -> Option<SegmentQuantizerModel> {
    if let Ok(rq) = serde_json::from_str::<RabitQuantizationMetadata>(json) {
        return Some(SegmentQuantizerModel::Rq(rq));
    }
    if let Ok(pq) = serde_json::from_str::<ProductQuantizationMetadata>(json) {
        return Some(SegmentQuantizerModel::Pq(pq));
    }
    serde_json::from_str::<ScalarQuantizationMetadata>(json)
        .ok()
        .map(SegmentQuantizerModel::Sq)
}

/// The single `storage_metadata` entry the query loader consumes.
///
/// The loader pops one entry and only asserts the length in debug builds, so a
/// second entry would silently change release-build query results. Admission
/// requires the contract the reader assumes.
fn single_storage_entry<'a>(
    entries: &'a [String],
    segment_dir: &lance_io::storage::Path,
) -> Result<&'a str> {
    let [entry] = entries else {
        return Err(Error::index(format!(
            "segment {segment_dir} stores {} entries in {STORAGE_METADATA_KEY}; \
             the query loader requires exactly one",
            entries.len()
        )));
    };
    Ok(entry)
}

/// Read every durable quantizer model a segment carries.
///
/// Writers emit the model both under its format-specific key and inside
/// `storage_metadata`, and the query loader reads the latter. Admission must
/// fence all of them: changing only one copy would otherwise pass while
/// queries decode against the other.
async fn read_segment_quantizer_models(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
) -> Result<Vec<SegmentQuantizerModel>> {
    let reader = open_aux_reader(storage, segment_dir).await?;
    let metadata = &reader.metadata().file_schema.metadata;
    let mut models = Vec::new();
    for key in [RABIT_METADATA_KEY, PQ_METADATA_KEY, SQ_METADATA_KEY] {
        if let Some(json) = metadata.get(key) {
            models.push(parse_quantizer_model(json, segment_dir)?);
        }
    }
    if let Some(json) = metadata.get(STORAGE_METADATA_KEY) {
        let entries: Vec<String> = serde_json::from_str(json)
            .map_err(|err| Error::index(format!("cannot parse storage metadata: {err}")))?;
        // The query loader pops a single entry and only asserts the length in
        // debug builds; a second entry with a different layout would pass
        // admission yet change query results in release builds. Require the
        // contract the reader assumes.
        let entry = single_storage_entry(&entries, segment_dir)?;
        // Flat indexes also write `storage_metadata`; only quantizer entries
        // participate in the model fence.
        if let Some(model) = try_parse_quantizer_model(entry) {
            models.push(model);
        }
    }
    for model in &mut models {
        match model {
            SegmentQuantizerModel::Rq(rq) => {
                if rq.rotation_type == crate::vector::bq::RQRotationType::Matrix
                    && rq.rotate_mat.is_none()
                    && let Some(buffer_index) = rq.buffer_index()
                {
                    let bytes = reader.read_global_buffer(buffer_index).await?;
                    rq.parse_buffer(bytes)?;
                }
            }
            SegmentQuantizerModel::Pq(pq) => {
                // `ProductQuantizationMetadata` skips the codebook in serde; it
                // lives in a global buffer and must be decoded before comparison.
                if pq.codebook.is_none() {
                    let tensor_bytes = reader
                        .read_global_buffer(pq.codebook_position as u32)
                        .await?;
                    let codebook_tensor: crate::pb::Tensor = prost::Message::decode(tensor_bytes)?;
                    pq.codebook = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
                }
            }
            SegmentQuantizerModel::Sq(_) => {}
        }
    }
    Ok(models)
}

fn ensure_rq_compatible(
    first: &RabitQuantizationMetadata,
    other: &RabitQuantizationMetadata,
) -> Result<()> {
    let mismatches = rq_shard_mismatches(first, other);
    if !mismatches.is_empty() {
        return Err(Error::index(format!(
            "RQ quantizer mismatch: {}",
            mismatches.join(", ")
        )));
    }
    let matrices_match = match (&first.rotate_mat, &other.rotate_mat) {
        (Some(a), Some(b)) => fixed_size_list_equal(a, b),
        (None, None) => true,
        _ => false,
    };
    if !matrices_match {
        return Err(Error::index("RQ rotation matrix mismatch".to_string()));
    }
    Ok(())
}

fn ensure_pq_compatible(
    first: &ProductQuantizationMetadata,
    other: &ProductQuantizationMetadata,
) -> Result<()> {
    if first.num_sub_vectors != other.num_sub_vectors
        || first.nbits != other.nbits
        || first.dimension != other.dimension
    {
        return Err(Error::index(format!(
            "PQ structure mismatch: first(dim={}, m={}, nbits={}), current(dim={}, m={}, nbits={})",
            first.dimension,
            first.num_sub_vectors,
            first.nbits,
            other.dimension,
            other.num_sub_vectors,
            other.nbits
        )));
    }
    match (&first.codebook, &other.codebook) {
        (Some(a), Some(b)) if !fixed_size_list_equal(a, b) => {
            Err(Error::index("PQ codebook content mismatch".to_string()))
        }
        (Some(_), None) | (None, Some(_)) => {
            Err(Error::index("PQ codebook missing on one side".to_string()))
        }
        _ => Ok(()),
    }
}

fn ensure_quantizer_models_compatible(
    reference: &[SegmentQuantizerModel],
    candidate: &[SegmentQuantizerModel],
) -> Result<()> {
    let rq_reference = reference
        .iter()
        .filter_map(|model| match model {
            SegmentQuantizerModel::Rq(rq) => Some(rq),
            _ => None,
        })
        .collect::<Vec<_>>();
    let rq_candidate = candidate
        .iter()
        .filter_map(|model| match model {
            SegmentQuantizerModel::Rq(rq) => Some(rq),
            _ => None,
        })
        .collect::<Vec<_>>();
    if rq_reference.is_empty() != rq_candidate.is_empty() {
        return Err(Error::index("RQ quantizer missing on one side".to_string()));
    }
    for first in &rq_reference {
        for other in &rq_candidate {
            ensure_rq_compatible(first, other)?;
        }
    }

    let pq_reference = reference
        .iter()
        .filter_map(|model| match model {
            SegmentQuantizerModel::Pq(pq) => Some(pq),
            _ => None,
        })
        .collect::<Vec<_>>();
    let pq_candidate = candidate
        .iter()
        .filter_map(|model| match model {
            SegmentQuantizerModel::Pq(pq) => Some(pq),
            _ => None,
        })
        .collect::<Vec<_>>();
    if pq_reference.is_empty() != pq_candidate.is_empty() {
        return Err(Error::index("PQ quantizer missing on one side".to_string()));
    }
    for first in &pq_reference {
        for other in &pq_candidate {
            ensure_pq_compatible(first, other)?;
        }
    }

    let sq_reference = reference
        .iter()
        .filter_map(|model| match model {
            SegmentQuantizerModel::Sq(sq) => Some(sq),
            _ => None,
        })
        .collect::<Vec<_>>();
    let sq_candidate = candidate
        .iter()
        .filter_map(|model| match model {
            SegmentQuantizerModel::Sq(sq) => Some(sq),
            _ => None,
        })
        .collect::<Vec<_>>();
    if sq_reference.is_empty() != sq_candidate.is_empty() {
        return Err(Error::index("SQ quantizer missing on one side".to_string()));
    }
    for first in &sq_reference {
        for other in &sq_candidate {
            if first != other {
                return Err(Error::index(
                    "SQ quantizer metadata mismatch across shards".to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Fence a merged output to the complete quantizer model of its sources.
///
/// `VectorIndexDetails` names only the family and code shape. The values that
/// decode the stored codes (RQ rotation signs/matrix, PQ codebook, SQ bounds)
/// must also match, or the published index silently scores against another
/// model.
pub async fn ensure_segment_quantizer_models_match(
    storage: &lance_io::storage::Storage,
    reference_dir: &lance_io::storage::Path,
    candidate_dir: &lance_io::storage::Path,
) -> Result<()> {
    let reference = read_segment_quantizer_models(storage, reference_dir).await?;
    let candidate = read_segment_quantizer_models(storage, candidate_dir).await?;
    ensure_quantizer_models_compatible(&reference, &candidate)
}

/// Fence two segments to the same IVF centroid model.
///
/// Matching metric and partition counts are not enough: with different
/// centroids a query routes to partitions the rows were never placed in, so
/// rows disappear from results even though their payloads are intact.
pub fn ensure_ivf_centroids_compatible(
    reference: &FixedSizeListArray,
    candidate: &FixedSizeListArray,
) -> Result<()> {
    ensure_fixed_size_list_compatible("IVF centroids", reference, candidate)
}

/// Open a segment's top-level `index.idx` reader.
async fn open_segment_index_reader(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
) -> Result<V2Reader> {
    let scheduler = ScanScheduler::new(
        Arc::new(storage.clone()),
        SchedulerConfig::max_bandwidth(storage),
    );
    let index_path = segment_dir.clone().join(crate::INDEX_FILE_NAME);
    let file = scheduler
        .open_file(&index_path, &CachedFileSize::unknown())
        .await?;
    V2Reader::try_open(
        file,
        None,
        Arc::default(),
        &lance_core::cache::LanceCache::no_cache(),
        V2ReaderOptions::default(),
    )
    .await
}

/// Order independent multiset digest of a segment's stored row ids.
///
/// Two independently prefixed std hash lanes accumulate by wrapping addition,
/// so the digest ignores read order and batch boundaries, and disjoint
/// segments combine by [`Self::merge`]. Never persist it: both sides are
/// computed in one process, which makes the unversioned std hasher safe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RowIdentityDigest {
    lanes: [u64; 2],
}

impl RowIdentityDigest {
    /// Fold one row id into the digest.
    pub fn insert(&mut self, row_id: u64) {
        self.lanes[0] = self.lanes[0].wrapping_add(row_id_lane_hash(0, row_id));
        self.lanes[1] = self.lanes[1].wrapping_add(row_id_lane_hash(1, row_id));
    }

    /// Combine with the digest of another segment's row ids.
    pub fn merge(&mut self, other: &Self) {
        self.lanes[0] = self.lanes[0].wrapping_add(other.lanes[0]);
        self.lanes[1] = self.lanes[1].wrapping_add(other.lanes[1]);
    }
}

/// Hash one row id into a digest lane, keyed by the lane's prefix.
fn row_id_lane_hash(lane: u64, row_id: u64) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    lane.hash(&mut hasher);
    row_id.hash(&mut hasher);
    hasher.finish()
}

/// Durable row identity of a segment: its stored row count and a digest of
/// the row ids it holds.
#[derive(Debug, Clone, Copy)]
pub struct SegmentRowIdentity {
    /// Rows the storage actually holds.
    pub num_rows: u64,
    /// Order independent digest of the stored row ids.
    pub digest: RowIdentityDigest,
}

/// Read a segment's durable row identity from its auxiliary file.
///
/// The stored row ids prove which rows a segment holds. They are digested as
/// opaque u64 identities, never decoded into fragments, so physical
/// addresses, stable row ids, and pre remap addresses validate identically.
pub async fn read_segment_row_ids(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
) -> Result<SegmentRowIdentity> {
    use lance_core::ROW_ID;

    let reader = open_aux_reader(storage, segment_dir).await?;
    let file_schema = reader.schema().clone();
    let column = file_schema
        .fields
        .iter()
        .position(|field| field.name == ROW_ID)
        .ok_or_else(|| {
            Error::index(format!(
                "segment {segment_dir} stores no {ROW_ID} column, so its row provenance \
                 cannot be proven"
            ))
        })?;
    let projected = file_schema.project(&[ROW_ID])?;
    let projection = lance_file::reader::ReaderProjection {
        schema: Arc::new(projected),
        column_indices: vec![column as u32],
    };
    let mut stream = reader
        .read_stream_projected(
            lance_io::ReadBatchParams::RangeFull,
            ROW_ID_READ_BATCH_SIZE,
            4,
            projection,
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await?;
    let mut digest = RowIdentityDigest::default();
    let mut num_rows = 0u64;
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let row_ids = batch
            .column(0)
            .as_primitive_opt::<arrow_array::types::UInt64Type>()
            .ok_or_else(|| {
                Error::index(format!(
                    "segment {segment_dir} stores a non u64 {ROW_ID} column ({})",
                    batch.column(0).data_type()
                ))
            })?;
        num_rows += row_ids.len() as u64;
        for row_id in row_ids.values() {
            digest.insert(*row_id);
        }
    }
    Ok(SegmentRowIdentity { num_rows, digest })
}

/// Rows decoded per content-digest batch.
const CONTENT_READ_BATCH_SIZE: u32 = 64 * 1024;

/// Order-independent multiset digest of a segment's `(row id, payload)` pairs.
///
/// Two BLAKE3-derived 64-bit lanes accumulate by wrapping addition, so the
/// digest ignores read order and batch boundaries and disjoint segments combine
/// by [`Self::merge`]. The row payload is hashed, not just its identity, so a
/// look-alike segment built from different vectors cannot match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SegmentContentDigest {
    lanes: [u64; 2],
    /// Number of rows folded into the digest.
    pub num_rows: u64,
}

impl SegmentContentDigest {
    /// Fold one row into the digest.
    ///
    /// The IVF partition is part of the identity: a row moved to another
    /// partition while keeping its payload must not match, because a query that
    /// probes only a subset of partitions would stop finding it.
    pub fn insert(&mut self, partition: u32, row_id: u64, payload: &[u8]) {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&partition.to_le_bytes());
        hasher.update(&row_id.to_le_bytes());
        hasher.update(payload);
        let hash = hasher.finalize();
        let bytes = hash.as_bytes();
        let mut first = [0u8; 8];
        first.copy_from_slice(&bytes[0..8]);
        let mut second = [0u8; 8];
        second.copy_from_slice(&bytes[8..16]);
        self.lanes[0] = self.lanes[0].wrapping_add(u64::from_le_bytes(first));
        self.lanes[1] = self.lanes[1].wrapping_add(u64::from_le_bytes(second));
        self.num_rows += 1;
    }

    /// Fold another segment's digest into this one.
    pub fn merge(&mut self, other: &Self) {
        for (lane, other_lane) in self.lanes.iter_mut().zip(other.lanes) {
            *lane = lane.wrapping_add(other_lane);
        }
        self.num_rows += other.num_rows;
    }
}

/// Layout flags a segment's codes were written with.
fn segment_layout_flags(reader: &V2Reader) -> Result<(bool, bool)> {
    let metadata = &reader.metadata().file_schema.metadata;
    let rq_direct = metadata
        .get(RABIT_METADATA_KEY)
        .and_then(|json| serde_json::from_str::<RabitQuantizationMetadata>(json).ok());
    let pq_direct = metadata
        .get(PQ_METADATA_KEY)
        .and_then(|json| serde_json::from_str::<ProductQuantizationMetadata>(json).ok());
    let storage_model = metadata.get(STORAGE_METADATA_KEY).and_then(|json| {
        let models: Vec<String> = serde_json::from_str(json).ok()?;
        try_parse_quantizer_model(models.first()?)
    });
    let (rq_storage, pq_storage) = match storage_model.as_ref() {
        Some(SegmentQuantizerModel::Rq(rq)) => (Some(rq), None),
        Some(SegmentQuantizerModel::Pq(pq)) => (None, Some(pq)),
        _ => (None, None),
    };
    let unpack_rq = resolve_rq_packed(rq_direct.as_ref(), rq_storage)?;
    let untranspose_pq = resolve_pq_transposed(pq_direct.as_ref(), pq_storage)?;
    Ok((unpack_rq, untranspose_pq))
}

/// Whether a segment's RaBitQ codes were written in the packed layout.
///
/// The query loader reads `storage_metadata`, so a disagreement with the
/// `lance:rabit` copy would make the digest reason about a different layout
/// than the reader uses. Only the two copies within one file must agree;
/// separate shards may still use different layouts.
fn resolve_rq_packed(
    direct: Option<&RabitQuantizationMetadata>,
    storage: Option<&RabitQuantizationMetadata>,
) -> Result<bool> {
    match (direct, storage) {
        (Some(direct), Some(storage)) if direct.packed != storage.packed => {
            Err(Error::index(format!(
                "segment layout metadata disagrees with itself: {RABIT_METADATA_KEY} says \
                 packed={} but {STORAGE_METADATA_KEY} says packed={}",
                direct.packed, storage.packed
            )))
        }
        (Some(direct), _) => Ok(direct.packed),
        (_, Some(storage)) => Ok(storage.packed),
        (None, None) => Ok(false),
    }
}

/// Whether a segment's PQ codes were written transposed.
///
/// The query loader reads `storage_metadata`, so a disagreement with the
/// `lance:pq` copy would make the digest reason about a different layout than
/// the reader uses. Only the two copies within one file must agree; separate
/// shards may still use different layouts.
fn resolve_pq_transposed(
    direct: Option<&ProductQuantizationMetadata>,
    storage: Option<&ProductQuantizationMetadata>,
) -> Result<bool> {
    match (direct, storage) {
        (Some(direct), Some(storage)) if direct.transposed != storage.transposed => {
            Err(Error::index(format!(
                "segment layout metadata disagrees with itself: {PQ_METADATA_KEY} says \
                 transposed={} but {STORAGE_METADATA_KEY} says transposed={}",
                direct.transposed, storage.transposed
            )))
        }
        (Some(direct), _) => Ok(direct.transposed),
        (_, Some(storage)) => Ok(storage.transposed),
        (None, None) => Ok(false),
    }
}

/// Digest a segment's stored row identities together with its logical payload values.
///
/// Codes are restored per IVF partition to their row-major representation, so
/// packed RaBitQ and transposed PQ outputs compare equal to the row-major
/// sources they were built from. The identity column is excluded from the
/// payload, which is serialized through Arrow's row format so nested types are covered.
pub async fn read_segment_content_digest(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
) -> Result<SegmentContentDigest> {
    read_segment_content_digest_with_filter(storage, segment_dir, None).await
}

/// Digest a segment's logical payload, optionally dropping rows that a merge
/// would filter out.
///
/// Stable-row-id datasets drop ids deleted after indexing, so the expected
/// digest of a task's sources must apply the same per-shard filter as
/// execution or a valid post-deletion merge would be rejected.
pub async fn read_segment_content_digest_with_filter(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
    row_filter: Option<&OldIndexDataFilter>,
) -> Result<SegmentContentDigest> {
    read_segment_content_digest_with_filter_and_spill_store(storage, segment_dir, row_filter, None)
        .await
}

/// Digest a segment's logical payload, optionally dropping rows that a merge
/// would filter out and routing oversized transposed-PQ inverse-transpose
/// scratch through `spill_store`.
#[doc(hidden)]
pub async fn read_segment_content_digest_with_filter_and_spill_store(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
    row_filter: Option<&OldIndexDataFilter>,
    spill_store: Option<Arc<dyn SpillStore>>,
) -> Result<SegmentContentDigest> {
    let chunk_bytes = MergeMemoryConfig::from_env_and_cgroup().pq_spill_chunk_bytes;
    read_segment_content_digest_inner(storage, segment_dir, row_filter, spill_store, chunk_bytes)
        .await
}

async fn read_segment_content_digest_inner(
    storage: &lance_io::storage::Storage,
    segment_dir: &lance_io::storage::Path,
    row_filter: Option<&OldIndexDataFilter>,
    spill_store: Option<Arc<dyn SpillStore>>,
    pq_spill_chunk_bytes: usize,
) -> Result<SegmentContentDigest> {
    let reader = open_aux_reader(storage, segment_dir).await?;
    let file_schema = reader.schema().clone();
    let identity_column = crate::vector::storage::file_identity_column(&file_schema);
    let row_id_index = file_schema
        .fields
        .iter()
        .position(|field| field.name == identity_column)
        .ok_or_else(|| {
            Error::index(format!(
                "segment {segment_dir} stores no {identity_column} column, so its content provenance \
                 cannot be proven"
            ))
        })?;
    let mut payload_indices = (0..file_schema.fields.len())
        .filter(|&index| index != row_id_index)
        .collect::<Vec<_>>();
    // Canonicalize by name so segments that store the same columns in a
    // different physical order still compare equal.
    payload_indices.sort_by(|&left, &right| {
        file_schema.fields[left]
            .name
            .cmp(&file_schema.fields[right].name)
    });
    if payload_indices.is_empty() {
        return Err(Error::index(format!(
            "segment {segment_dir} stores no payload columns next to {identity_column}"
        )));
    }
    let payload_fields = payload_indices
        .iter()
        .map(|&index| file_schema.fields[index].clone())
        .collect::<Vec<_>>();
    let converter = RowConverter::new(
        payload_fields
            .iter()
            .map(|field| SortField::new(field.data_type()))
            .collect(),
    )
    .map_err(|err| Error::index(format!("cannot build payload row converter: {err}")))?;

    let (unpack_rq, untranspose_pq) = segment_layout_flags(&reader)?;
    let mut lengths = try_read_ivf_proto(&reader)
        .await?
        .map(|ivf| ivf.lengths)
        .unwrap_or_default();
    // Flattened IVF stores partition lengths in `index.idx`; only quantized
    // storage repeats them in the auxiliary file.
    if lengths.is_empty() {
        let index_reader = open_segment_index_reader(storage, segment_dir).await?;
        lengths = try_read_ivf_proto(&index_reader)
            .await?
            .map(|ivf| ivf.lengths)
            .unwrap_or_default();
    }
    // A single-partition segment may omit lengths entirely, and a remapped
    // segment can carry zeroed placeholder lengths. Flattened storage has no
    // per-partition layout to restore, so it can be read as one range then.
    let read_full_range = lengths.is_empty() || lengths.iter().all(|length| *length == 0);
    if read_full_range && (unpack_rq || untranspose_pq) {
        return Err(Error::index(format!(
            "segment {segment_dir} stores optimized code layouts but no partition \
             lengths, so its row-major payload cannot be reconstructed"
        )));
    }
    let projection = lance_file::reader::ReaderProjection {
        schema: file_schema.clone(),
        column_indices: (0..file_schema.fields.len() as u32).collect(),
    };

    // Keep the true partition ordinal: empty partitions must not shift the
    // identity of the non-empty ones that follow.
    let partition_ranges = if read_full_range {
        vec![(0u32, 0usize, None)]
    } else {
        let mut ranges = Vec::with_capacity(lengths.len());
        let mut start = 0usize;
        for (partition, length) in lengths.into_iter().enumerate() {
            let end = start + length as usize;
            if length > 0 {
                ranges.push((partition as u32, start, Some(end)));
            }
            start = end;
        }
        ranges
    };

    let pq_spill_width = if untranspose_pq && !unpack_rq && file_schema.fields.len() == 2 {
        file_schema
            .fields
            .iter()
            .find(|f| f.name == PQ_CODE_COLUMN)
            .and_then(|f| match f.data_type() {
                DataType::FixedSizeList(child, len)
                    if matches!(child.data_type(), DataType::UInt8) && len > 0 =>
                {
                    Some(len as usize)
                }
                _ => None,
            })
    } else {
        None
    };

    let digest_batch = |digest: &mut SegmentContentDigest,
                        partition: u32,
                        batch: &RecordBatch,
                        pre_filtered: bool|
     -> Result<()> {
        let row_ids = batch
            .column(row_id_index)
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| {
                Error::index(format!(
                    "segment {segment_dir} stores a non u64 {identity_column} column ({})",
                    batch.column(row_id_index).data_type()
                ))
            })?;
        let payload = batch.project(&payload_indices)?;
        let rows = converter
            .convert_columns(payload.columns())
            .map_err(|err| Error::index(format!("cannot serialize payload rows: {err}")))?;
        let keep = if pre_filtered {
            None
        } else {
            row_filter.map(|filter| filter.filter_row_ids(row_ids))
        };
        for (index, row_id) in row_ids.values().iter().enumerate() {
            if let Some(keep) = &keep
                && !keep.value(index)
            {
                continue;
            }
            digest.insert(partition, *row_id, rows.row(index).as_ref());
        }
        Ok(())
    };

    let mut digest = SegmentContentDigest::default();
    for (partition, start, end) in partition_ranges {
        let params = match end {
            Some(end) => lance_io::ReadBatchParams::Range(start..end),
            None => lance_io::ReadBatchParams::RangeFull,
        };
        let mut stream = reader
            .read_stream_projected(
                params,
                CONTENT_READ_BATCH_SIZE,
                4,
                projection.clone(),
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await?;

        if !unpack_rq && !untranspose_pq {
            // Row-major layouts need no per-partition restoration; stream directly
            // without collecting the whole partition into memory.
            while let Some(batch) = stream.next().await {
                let batch = batch?;
                digest_batch(&mut digest, partition, &batch, false)?;
            }
            continue;
        }

        let partition_rows = end.map(|e| e.saturating_sub(start));
        let use_bounded_pq_untranspose = pq_spill_width.is_some_and(|width| {
            partition_rows.is_some_and(|rows| rows.saturating_mul(width) > pq_spill_chunk_bytes)
        });

        if use_bounded_pq_untranspose {
            let store = match &spill_store {
                Some(store) => store.clone(),
                None => Arc::new(LocalSpillStore::new()?),
            };
            let mut untransposer =
                SpillPqPartitionUntransposer::from_stream(stream, store, pq_spill_chunk_bytes)
                    .await?;
            while let Some(batch) = untransposer.next_block(row_filter).await? {
                // `SpillPqPartitionUntransposer` emits `[identity_col, PQ_CODE_COLUMN]`,
                // so locate columns by name instead of physical file ordinal.
                let row_ids = batch
                    .column(0)
                    .as_primitive_opt::<UInt64Type>()
                    .ok_or_else(|| {
                        Error::index(format!(
                            "segment {segment_dir} stores a non u64 {identity_column} column ({})",
                            batch.column(0).data_type()
                        ))
                    })?;
                let rows = converter
                    .convert_columns(&[batch.column(1).clone()])
                    .map_err(|err| Error::index(format!("cannot serialize payload rows: {err}")))?;
                for (index, row_id) in row_ids.values().iter().enumerate() {
                    digest.insert(partition, *row_id, rows.row(index).as_ref());
                }
            }
            continue;
        }

        // Small partition (fits within chunk budget) or packed RQ: restore layout
        // in memory.
        let mut partition_batches = Vec::new();
        while let Some(batch) = stream.next().await {
            partition_batches.push(batch?);
        }
        let mut per_partition = [partition_batches];
        crate::vector::distributed::layout::restore_partition_layout(
            &mut per_partition,
            |batch| {
                let batch = if unpack_rq {
                    crate::vector::distributed::layout::unpack_rq_partition(batch)?
                } else {
                    batch
                };
                if untranspose_pq {
                    crate::vector::distributed::layout::untranspose_pq_partition(batch)
                } else {
                    Ok(batch)
                }
            },
        )?;
        for batch in per_partition.into_iter().flatten() {
            digest_batch(&mut digest, partition, &batch, false)?;
        }
    }
    Ok(digest)
}

/// Initialize schema-level metadata on a writer for a given storage.
///
/// It writes the distance type and the storage metadata (as a vector payload),
/// and optionally the raw storage metadata under a storage-specific metadata
/// key (e.g. [`PQ_METADATA_KEY`] or [`SQ_METADATA_KEY`]).
fn init_writer_for_storage(
    w: &mut FileWriter,
    dt: DistanceType,
    storage_meta_json: &str,
    storage_meta_key: &str,
) -> Result<()> {
    // distance type
    w.add_schema_metadata(DISTANCE_TYPE_KEY, dt.to_string());
    // storage metadata (vector of one entry for future extensibility)
    let meta_vec_json = serde_json::to_string(&vec![storage_meta_json.to_string()])?;
    w.add_schema_metadata(STORAGE_METADATA_KEY, meta_vec_json);
    if !storage_meta_key.is_empty() {
        w.add_schema_metadata(storage_meta_key, storage_meta_json.to_string());
    }
    Ok(())
}

/// The identity field a merged auxiliary file is written with: whichever one
/// the shards it merges use (see
/// [`file_identity_column`](crate::vector::storage::file_identity_column)).
/// Every shard of one distributed build is written by that build, so they all
/// agree.
pub fn shard_identity_field(schema: &LanceSchema) -> Field {
    if crate::vector::storage::file_identity_column(schema) == ROW_ADDR {
        (*ROW_ADDR_FIELD).clone()
    } else {
        (*ROW_ID_FIELD).clone()
    }
}

/// Constrained writer cache cap (`limit / 64`) for Phase 2 Flat/SQ merged
/// auxiliary writers so tight cgroups do not retain default 8 MiB/column caches.
fn merger_file_writer_options() -> FileWriterOptions {
    let data_cache_bytes = lance_core::memory::constrained_cgroup_limit_bytes(
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
    .map(|limit| (limit / 64).clamp(1, 32 * 1024 * 1024));
    FileWriterOptions {
        data_cache_bytes,
        ..Default::default()
    }
}

/// Create and initialize a unified writer for FLAT storage.
pub async fn init_writer_for_flat(
    storage: &lance_io::storage::Storage,
    aux_out: &lance_io::storage::Path,
    d0: usize,
    item_type: &DataType,
    dt: DistanceType,
    format_version: ConcreteFileVersion,
    identity_field: &Field,
) -> Result<FileWriter> {
    let arrow_schema = ArrowSchema::new(vec![
        identity_field.clone(),
        Field::new(
            crate::vector::flat::storage::FLAT_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", item_type.clone(), true)),
                d0 as i32,
            ),
            true,
        ),
    ]);
    let writer = storage.create(aux_out).await?;
    let mut w = versions::create_writer(
        format_version,
        writer,
        LanceSchema::try_from(&arrow_schema)?,
        merger_file_writer_options(),
    )?;
    let meta_json = serde_json::to_string(&FlatMetadata { dim: d0 })?;
    init_writer_for_storage(&mut w, dt, &meta_json, "")?;
    Ok(w)
}

/// Create and initialize a unified writer for PQ storage.
///
/// This always writes the codebook into the unified file and resets
/// `buffer_index` in the metadata to point at the new location.
pub async fn init_writer_for_pq(
    storage: &lance_io::storage::Storage,
    aux_out: &lance_io::storage::Path,
    dt: DistanceType,
    pm: &ProductQuantizationMetadata,
    format_version: ConcreteFileVersion,
    identity_field: &Field,
) -> Result<FileWriter> {
    let num_bytes = if pm.nbits == 4 {
        pm.num_sub_vectors / 2
    } else {
        pm.num_sub_vectors
    };
    let arrow_schema = ArrowSchema::new(vec![
        identity_field.clone(),
        Field::new(
            PQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                num_bytes as i32,
            ),
            true,
        ),
    ]);
    let writer = storage.create(aux_out).await?;
    let mut w = versions::create_writer(
        format_version,
        writer,
        LanceSchema::try_from(&arrow_schema)?,
        FileWriterOptions::default(),
    )?;
    let mut pm_init = pm.clone();
    let cb = pm_init
        .codebook
        .as_ref()
        .ok_or_else(|| Error::index("PQ codebook missing".to_string()))?;
    let codebook_tensor: pb::Tensor = pb::Tensor::try_from(cb)?;
    let buf = Bytes::from(codebook_tensor.encode_to_vec());
    let pos = w.add_global_buffer(buf).await?;
    pm_init.set_buffer_index(pos);
    let pm_json = serde_json::to_string(&pm_init)?;
    init_writer_for_storage(&mut w, dt, &pm_json, PQ_METADATA_KEY)?;
    Ok(w)
}

/// Create and initialize a unified writer for SQ storage.
pub async fn init_writer_for_sq(
    storage: &lance_io::storage::Storage,
    aux_out: &lance_io::storage::Path,
    dt: DistanceType,
    sq_meta: &ScalarQuantizationMetadata,
    format_version: ConcreteFileVersion,
    identity_field: &Field,
) -> Result<FileWriter> {
    let d0 = sq_meta.dim;
    let arrow_schema = ArrowSchema::new(vec![
        identity_field.clone(),
        Field::new(
            SQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                d0 as i32,
            ),
            true,
        ),
    ]);
    let writer = storage.create(aux_out).await?;
    let mut w = versions::create_writer(
        format_version,
        writer,
        LanceSchema::try_from(&arrow_schema)?,
        merger_file_writer_options(),
    )?;
    let meta_json = serde_json::to_string(sq_meta)?;
    init_writer_for_storage(&mut w, dt, &meta_json, SQ_METADATA_KEY)?;
    Ok(w)
}

fn rq_output_schema(
    rq_meta: &RabitQuantizationMetadata,
    identity_field: &Field,
) -> Result<ArrowSchema> {
    let mut fields = vec![
        identity_field.clone(),
        rabit_binary_code_field(rq_meta.rotated_dim()),
        ADD_FACTORS_FIELD.clone(),
        SCALE_FACTORS_FIELD.clone(),
    ];
    if rq_meta.query_estimator == RabitQueryEstimator::RawQuery {
        fields.push(ERROR_FACTORS_FIELD.clone());
    }
    if let Some(ex_code_field) = rabit_ex_code_field(rq_meta.rotated_dim(), rq_meta.num_bits)? {
        fields.push(ex_code_field);
        fields.push(EX_ADD_FACTORS_FIELD.clone());
        fields.push(EX_SCALE_FACTORS_FIELD.clone());
    }
    Ok(ArrowSchema::new(fields))
}

/// Create and initialize a unified writer for RQ storage.
pub async fn init_writer_for_rq(
    storage: &lance_io::storage::Storage,
    aux_out: &lance_io::storage::Path,
    dt: DistanceType,
    rq_meta: &RabitQuantizationMetadata,
    format_version: ConcreteFileVersion,
    identity_field: &Field,
) -> Result<FileWriter> {
    let arrow_schema = rq_output_schema(rq_meta, identity_field)?;
    let writer = storage.create(aux_out).await?;
    let mut w = versions::create_writer(
        format_version,
        writer,
        LanceSchema::try_from(&arrow_schema)?,
        FileWriterOptions::default(),
    )?;

    let mut rq_meta_init = rq_meta.clone();
    rq_meta_init.packed = true;
    if let Some(extra_metadata) = rq_meta_init.extra_metadata()? {
        let pos = w.add_global_buffer(extra_metadata).await?;
        rq_meta_init.set_buffer_index(pos);
    }
    let rq_meta_json = serde_json::to_string(&rq_meta_init)?;
    init_writer_for_storage(&mut w, dt, &rq_meta_json, RABIT_METADATA_KEY)?;
    Ok(w)
}

/// Rows per batch when streaming a shard partition into the merged file. A
/// batch size of `u32::MAX` makes the reader decode the whole partition range
/// as one batch, so memory grows with the partition instead of staying flat.
const MERGE_READ_BATCH_ROWS: u32 = 10_240;

fn non_transformed_stream_read_params(
    schema: &ArrowSchema,
    memory_config: MergeMemoryConfig,
) -> (u32, u32) {
    let row_bytes = estimate_schema_row_bytes(schema);
    let batch_rows = byte_bounded_batch_rows(
        row_bytes,
        memory_config.chunk_target_bytes,
        MERGE_READ_BATCH_ROWS,
        1,
    );
    (batch_rows, memory_config.stream_readahead.max(1))
}

/// Stream and write a range of rows from reader into writer.
///
/// The caller is responsible for ensuring that `range` corresponds to a
/// contiguous row interval for a single IVF partition.
pub async fn write_partition_rows(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
) -> Result<()> {
    let schema: ArrowSchema = reader.schema().as_ref().into();
    let (batch_rows, readahead) =
        non_transformed_stream_read_params(&schema, MergeMemoryConfig::from_env_and_cgroup());
    write_partition_rows_with_limits(reader, w, range, batch_rows, readahead).await
}

/// Target decoded bytes per row-subrange passed to `V2Reader::read_stream`
/// during large-partition streaming merges so `schedule_structural_ranges`
/// never eagerly schedules unbounded multi-page partitions while preserving
/// S3 Standard throughput.
const CONSTRAINED_STREAM_SUBRANGE_BYTES: usize = 16 * 1024 * 1024;
const UNCAPPED_STREAM_SUBRANGE_BYTES: usize = 128 * 1024 * 1024;

fn merge_stream_subrange_rows(
    schema: &ArrowSchema,
    batch_rows: u32,
    readahead: u32,
    memory_limit: Option<u64>,
) -> usize {
    let target_bytes = if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some()
    {
        CONSTRAINED_STREAM_SUBRANGE_BYTES
    } else {
        UNCAPPED_STREAM_SUBRANGE_BYTES
    };
    let row_bytes = estimate_schema_row_bytes(schema).max(1);
    let min_rows = (batch_rows.max(1) as usize)
        .saturating_mul((readahead.max(1) as usize).saturating_add(1))
        .max(1);
    (target_bytes / row_bytes).max(min_rows).max(1)
}

async fn write_partition_rows_with_limits(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
    batch_rows: u32,
    readahead: u32,
) -> Result<()> {
    let schema: ArrowSchema = reader.schema().as_ref().into();
    let subrange_rows = merge_stream_subrange_rows(
        &schema,
        batch_rows,
        readahead,
        lance_core::memory::cgroup_memory_limit_bytes(),
    );
    write_partition_rows_with_subrange(reader, w, range, batch_rows, readahead, subrange_rows).await
}

async fn write_partition_rows_with_subrange(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
    batch_rows: u32,
    readahead: u32,
    subrange_rows: usize,
) -> Result<()> {
    use futures::StreamExt as _;
    let step = subrange_rows.max(1);
    let mut sub_start = range.start;
    while sub_start < range.end {
        let sub_end = sub_start.saturating_add(step).min(range.end);
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::Range(sub_start..sub_end),
                batch_rows.max(1),
                readahead.max(1),
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await?;
        while let Some(rb) = stream.next().await {
            let rb = rb?;
            w.write_batch(&rb).await?;
        }
        sub_start = sub_end;
    }
    Ok(())
}

/// Stream a partition range, retain its owned rows, and return the number written.
async fn write_filtered_partition_rows(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
    row_filter: &OldIndexDataFilter,
    batch_rows: u32,
    readahead: u32,
) -> Result<usize> {
    let schema: ArrowSchema = reader.schema().as_ref().into();
    let subrange_rows = merge_stream_subrange_rows(
        &schema,
        batch_rows,
        readahead,
        lance_core::memory::cgroup_memory_limit_bytes(),
    );
    write_filtered_partition_rows_with_subrange(
        reader,
        w,
        range,
        row_filter,
        batch_rows,
        readahead,
        subrange_rows,
    )
    .await
}

async fn write_filtered_partition_rows_with_subrange(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
    row_filter: &OldIndexDataFilter,
    batch_rows: u32,
    readahead: u32,
    subrange_rows: usize,
) -> Result<usize> {
    let step = subrange_rows.max(1);
    let mut written_rows = 0usize;
    let mut sub_start = range.start;
    while sub_start < range.end {
        let sub_end = sub_start.saturating_add(step).min(range.end);
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::Range(sub_start..sub_end),
                batch_rows.max(1),
                readahead.max(1),
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await?;
        while let Some(batch) = stream.next().await {
            let batch = filter_batch_to_owned_rows(&batch?, row_filter)?;
            if batch.num_rows() == 0 {
                continue;
            }
            written_rows = written_rows.checked_add(batch.num_rows()).ok_or_else(|| {
                Error::index("Filtered partition row count exceeds usize capacity".to_string())
            })?;
            w.write_batch(&batch).await?;
        }
        sub_start = sub_end;
    }
    Ok(written_rows)
}

/// Detect and return supported index type from reader and schema.
///
/// This is a lightweight wrapper around SupportedIndexType::detect to keep
/// detection logic self-contained within this module.
fn detect_supported_index_type(
    reader: &V2Reader,
    schema: &ArrowSchema,
) -> Result<SupportedIvfIndexType> {
    SupportedIvfIndexType::detect_from_reader_and_schema(reader, schema)
}

#[derive(Debug)]
struct ShardInfo {
    reader: Arc<V2Reader>,
    lengths: Vec<u32>,
    partition_offsets: Vec<usize>,
    total_rows: usize,
    row_filter: Option<Arc<OldIndexDataFilter>>,
    unpack_rq_codes: bool,
    untranspose_pq_codes: bool,
}

// This is the combined decoded payload target across all shard buffers.
// Encoder, decoder, and I/O allocations are governed by their own limits.
const NON_TRANSFORMED_READ_AHEAD_BYTES: usize = 2 * 1024 * 1024;
const MAX_SHARDS_WITH_READ_AHEAD: usize = 4;

fn supports_non_transformed_read_ahead(store: &lance_io::storage::Storage) -> bool {
    store.scheme() == "s3"
        && store.list_is_lexically_ordered
        && !store.use_constant_size_upload_parts
}

async fn stream_shard_partition(
    shard: &ShardInfo,
    writer: &mut FileWriter,
    range: Range<usize>,
    memory_config: MergeMemoryConfig,
) -> Result<usize> {
    let schema: ArrowSchema = shard.reader.schema().as_ref().into();
    let (batch_rows, readahead) = non_transformed_stream_read_params(&schema, memory_config);
    if let Some(filter) = shard.row_filter.as_deref() {
        write_filtered_partition_rows(&shard.reader, writer, range, filter, batch_rows, readahead)
            .await
    } else {
        let rows = range.len();
        write_partition_rows_with_limits(&shard.reader, writer, range, batch_rows, readahead)
            .await?;
        Ok(rows)
    }
}

fn non_transformed_read_ahead_rows(shards: &[ShardInfo]) -> Option<usize> {
    let width = shards.iter().try_fold(0usize, |width, shard| {
        let schema: ArrowSchema = shard.reader.schema().as_ref().into();
        schema.fields.iter().try_fold(width, |width, field| {
            // Allow one byte per row for each field's validity bits.
            width.checked_add(field.data_type().byte_width_opt()?.checked_add(1)?)
        })
    })?;
    let rows = NON_TRANSFORMED_READ_AHEAD_BYTES.checked_div(width)?;
    (rows > 0).then_some(rows.min(MERGE_READ_BATCH_ROWS as usize))
}

#[derive(Default)]
struct ShardReadAhead {
    batches: VecDeque<RecordBatch>,
    consumed: usize,
}

impl ShardReadAhead {
    async fn write_partition(
        &mut self,
        shard: &ShardInfo,
        writer: &mut FileWriter,
        range: Range<usize>,
        read_ahead_rows: usize,
        memory_config: MergeMemoryConfig,
    ) -> Result<usize> {
        if self.batches.is_empty() {
            // Stop on a partition boundary. Reading ahead is useful only if
            // multiple nonempty partitions fit, so large partitions can keep
            // streaming without splitting into smaller independent reads.
            let limit = range.start.saturating_add(read_ahead_rows);
            let end = if shard.total_rows <= limit {
                shard.total_rows
            } else {
                let end = shard
                    .partition_offsets
                    .partition_point(|&start| start <= limit);
                shard.partition_offsets[end - 1]
            };
            if end <= range.end {
                return stream_shard_partition(shard, writer, range, memory_config).await;
            }
            let schema: ArrowSchema = shard.reader.schema().as_ref().into();
            let (batch_rows, _) = non_transformed_stream_read_params(&schema, memory_config);
            let mut stream = shard
                .reader
                .read_stream(
                    lance_io::ReadBatchParams::Range(range.start..end),
                    batch_rows,
                    1,
                    lance_encoding::decoder::FilterExpression::no_filter(),
                )
                .await?;
            let mut decoded_rows = 0;
            while let Some(batch) = stream.next().await {
                let batch = batch?;
                if batch.num_rows() > 0 {
                    decoded_rows += batch.num_rows();
                    self.batches.push_back(batch);
                }
            }
            if decoded_rows != end - range.start {
                return Err(Error::index(format!(
                    "Read {decoded_rows} shard rows for range {}..{end}, expected {}",
                    range.start,
                    end - range.start,
                )));
            }
        }

        let mut remaining = range.len();
        let mut written = 0;
        while remaining > 0 {
            let batch = self.batches.front().ok_or_else(|| {
                Error::index("Shard read-ahead ended before the partition boundary".to_string())
            })?;
            let batch_rows = batch.num_rows();
            let count = remaining.min(batch_rows - self.consumed);
            let mut slice = batch.slice(self.consumed, count);
            self.consumed += count;
            if self.consumed == batch_rows {
                self.batches.pop_front();
                self.consumed = 0;
            }
            if let Some(filter) = shard.row_filter.as_deref() {
                slice = filter_batch_to_owned_rows(&slice, filter)?;
            }
            if count < batch_rows && slice.num_rows() == count {
                // An unfiltered slice can keep the whole coalesced batch alive
                // when the writer buffers rows. A selective filter owns its output.
                slice = lance_arrow::deepcopy::deep_copy_batch_sliced(&slice)?;
            }
            if slice.num_rows() > 0 {
                writer.write_batch(&slice).await?;
                written += slice.num_rows();
            }
            remaining -= count;
        }
        Ok(written)
    }
}

#[derive(Debug)]
struct ShardWindowReadJob {
    reader: Arc<V2Reader>,
    window_lengths: Vec<u32>,
    window_total_rows: usize,
    start_offset: usize,
    end_offset: usize,
    row_filter: Option<Arc<OldIndexDataFilter>>,
    unpack_rq_codes: bool,
    untranspose_pq_codes: bool,
}

#[derive(Debug)]
struct PartitionWindowBatches {
    window_start: usize,
    per_partition_batches: Vec<Vec<RecordBatch>>,
}

type PartitionWindowFuture = Pin<Box<dyn Future<Output = Result<PartitionWindowBatches>> + Send>>;

#[derive(Debug)]
enum PartitionWork {
    Windowed {
        partition_id: usize,
        batches: Vec<RecordBatch>,
    },
    StreamDirect {
        partition_id: usize,
    },
}

struct ShardMergeReader {
    shard_infos: Arc<Vec<ShardInfo>>,
    nlist: usize,
    partition_estimated_bytes: Vec<usize>,
    memory_config: MergeMemoryConfig,
    read_batch_rows: u32,
    next_window_start: usize,
    pending_direct_partition: Option<usize>,
    in_flight_windows: futures::stream::FuturesOrdered<PartitionWindowFuture>,
    current_window: Option<PartitionWindowBatches>,
    current_partition_offset: usize,
}

impl ShardMergeReader {
    fn new(
        shard_infos: Arc<Vec<ShardInfo>>,
        nlist: usize,
        partition_estimated_bytes: Vec<usize>,
        memory_config: MergeMemoryConfig,
        read_batch_rows: u32,
    ) -> Self {
        let mut this = Self {
            shard_infos,
            nlist,
            partition_estimated_bytes,
            memory_config,
            read_batch_rows: read_batch_rows.max(1),
            next_window_start: 0,
            pending_direct_partition: None,
            in_flight_windows: futures::stream::FuturesOrdered::new(),
            current_window: None,
            current_partition_offset: 0,
        };
        this.fill_prefetch();
        this
    }

    fn fill_prefetch(&mut self) {
        // Do not prefetch windows past an oversized partition until that
        // partition has been drained and streamed directly.
        while self.pending_direct_partition.is_none()
            && self.in_flight_windows.len() < self.memory_config.prefetch_window_count
            && self.next_window_start < self.nlist
        {
            let window_start = self.next_window_start;
            let first_bytes = self.partition_estimated_bytes[window_start];
            if first_bytes > self.memory_config.window_byte_budget {
                self.pending_direct_partition = Some(window_start);
                self.next_window_start = window_start + 1;
                break;
            }

            let max_end = std::cmp::min(
                window_start + self.memory_config.partition_window_size,
                self.nlist,
            );
            let mut window_end = window_start + 1;
            let mut window_bytes = first_bytes;
            while window_end < max_end {
                let next_bytes = self.partition_estimated_bytes[window_end];
                if next_bytes > self.memory_config.window_byte_budget {
                    break;
                }
                let combined = window_bytes.saturating_add(next_bytes);
                if combined > self.memory_config.window_byte_budget {
                    break;
                }
                window_bytes = combined;
                window_end += 1;
            }
            self.next_window_start = window_end;

            let shard_infos = Arc::clone(&self.shard_infos);
            let nlist = self.nlist;
            let max_shard_concurrency = self.memory_config.max_shard_concurrency;
            let read_batch_rows = self.read_batch_rows;
            let stream_readahead = self.memory_config.stream_readahead;
            let fut: PartitionWindowFuture = Box::pin(async move {
                read_partition_window(
                    shard_infos,
                    nlist,
                    window_start,
                    window_end,
                    max_shard_concurrency,
                    read_batch_rows,
                    stream_readahead,
                )
                .await
            });
            self.in_flight_windows.push_back(fut);
        }
    }

    async fn next_partition(&mut self) -> Result<Option<PartitionWork>> {
        loop {
            if let Some(window) = self.current_window.as_mut() {
                if self.current_partition_offset < window.per_partition_batches.len() {
                    let partition_id = window.window_start + self.current_partition_offset;
                    let batches = std::mem::take(
                        &mut window.per_partition_batches[self.current_partition_offset],
                    );
                    self.current_partition_offset += 1;
                    if self.current_partition_offset == window.per_partition_batches.len() {
                        self.current_window = None;
                        self.current_partition_offset = 0;
                    }
                    self.fill_prefetch();
                    return Ok(Some(PartitionWork::Windowed {
                        partition_id,
                        batches,
                    }));
                }
                self.current_window = None;
                self.current_partition_offset = 0;
                continue;
            }

            if let Some(window) = self.in_flight_windows.next().await {
                self.current_window = Some(window?);
                self.current_partition_offset = 0;
                continue;
            }

            // All prior prefetched windows are completely drained; yield the
            // oversized partition for direct streaming with zero concurrent
            // prefetch competition.
            if let Some(partition_id) = self.pending_direct_partition.take() {
                return Ok(Some(PartitionWork::StreamDirect { partition_id }));
            }

            self.fill_prefetch();
            if self.in_flight_windows.is_empty() && self.pending_direct_partition.is_none() {
                return Ok(None);
            }
        }
    }
}

async fn read_partition_window(
    shard_infos: Arc<Vec<ShardInfo>>,
    nlist: usize,
    window_start: usize,
    window_end: usize,
    max_shard_concurrency: usize,
    read_batch_rows: u32,
    stream_readahead: u32,
) -> Result<PartitionWindowBatches> {
    let window_len = window_end - window_start;

    let shard_jobs: Vec<ShardWindowReadJob> = shard_infos
        .iter()
        .map(|shard| {
            let window_lengths = shard.lengths[window_start..window_end].to_vec();
            let window_total_rows = window_lengths.iter().map(|len| *len as usize).sum();
            let start_offset = shard.partition_offsets[window_start];
            let end_offset = if window_end < nlist {
                shard.partition_offsets[window_end]
            } else {
                shard.total_rows
            };

            ShardWindowReadJob {
                reader: Arc::clone(&shard.reader),
                window_lengths,
                window_total_rows,
                start_offset,
                end_offset,
                row_filter: shard.row_filter.clone(),
                unpack_rq_codes: shard.unpack_rq_codes,
                untranspose_pq_codes: shard.untranspose_pq_codes,
            }
        })
        .collect();

    let shard_parallelism = shard_jobs.len().clamp(1, max_shard_concurrency.max(1));
    let mut shard_results_stream = futures::stream::iter(shard_jobs.into_iter().enumerate().map(
        |(shard_idx, shard_job)| async move {
            let per_partition_batches = read_shard_window_partitions(
                shard_job,
                window_start,
                window_end,
                window_len,
                read_batch_rows,
                stream_readahead,
            )
            .await?;
            Ok::<(usize, Vec<Vec<RecordBatch>>), Error>((shard_idx, per_partition_batches))
        },
    ))
    .buffer_unordered(shard_parallelism);

    let mut shard_results: Vec<(usize, Vec<Vec<RecordBatch>>)> =
        Vec::with_capacity(shard_parallelism);
    while let Some(shard_result) = shard_results_stream.next().await {
        shard_results.push(shard_result?);
    }
    shard_results.sort_by_key(|(shard_idx, _)| *shard_idx);

    let mut per_partition_batches: Vec<Vec<RecordBatch>> = vec![Vec::new(); window_len];
    for (_, mut shard_partition_batches) in shard_results {
        for rel_partition in 0..window_len {
            per_partition_batches[rel_partition]
                .append(&mut shard_partition_batches[rel_partition]);
        }
    }

    Ok(PartitionWindowBatches {
        window_start,
        per_partition_batches,
    })
}

async fn read_shard_window_partitions(
    shard_job: ShardWindowReadJob,
    window_start: usize,
    window_end: usize,
    window_len: usize,
    read_batch_rows: u32,
    stream_readahead: u32,
) -> Result<Vec<Vec<RecordBatch>>> {
    let mut per_partition_batches: Vec<Vec<RecordBatch>> = vec![Vec::new(); window_len];
    if shard_job.window_total_rows == 0 {
        return Ok(per_partition_batches);
    }

    let mut stream = shard_job
        .reader
        .read_stream(
            lance_io::ReadBatchParams::Range(shard_job.start_offset..shard_job.end_offset),
            read_batch_rows,
            stream_readahead.max(1),
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await?;

    let mut rel_partition = 0usize;
    while rel_partition < window_len && shard_job.window_lengths[rel_partition] == 0 {
        rel_partition += 1;
    }
    let mut remaining = if rel_partition < window_len {
        shard_job.window_lengths[rel_partition] as usize
    } else {
        0
    };

    while let Some(rb) = stream.next().await {
        let rb = rb?;
        let mut consumed = 0usize;

        while consumed < rb.num_rows() {
            while rel_partition < window_len && remaining == 0 {
                rel_partition += 1;
                if rel_partition < window_len {
                    remaining = shard_job.window_lengths[rel_partition] as usize;
                }
            }

            if rel_partition >= window_len {
                return Err(Error::index(format!(
                    "Shard has more rows than declared lengths in partition window [{}, {})",
                    window_start, window_end
                )));
            }

            let to_take = std::cmp::min(remaining, rb.num_rows() - consumed);
            let partition_batch = rb.slice(consumed, to_take);
            if partition_batch.num_rows() > 0 {
                per_partition_batches[rel_partition].push(partition_batch);
            }
            consumed += to_take;
            remaining -= to_take;
        }
    }

    while rel_partition < window_len && remaining == 0 {
        rel_partition += 1;
        if rel_partition < window_len {
            remaining = shard_job.window_lengths[rel_partition] as usize;
        }
    }

    if rel_partition != window_len {
        return Err(Error::index(format!(
            "Shard has fewer rows than declared lengths in partition window [{}, {})",
            window_start, window_end
        )));
    }

    // Restore row-major per shard before the merge stage concatenates
    // partitions across shards and applies the query-optimized layout once.
    if shard_job.unpack_rq_codes {
        super::layout::restore_partition_layout(
            &mut per_partition_batches,
            super::layout::unpack_rq_partition,
        )?;
    }
    if shard_job.untranspose_pq_codes {
        super::layout::restore_partition_layout(
            &mut per_partition_batches,
            super::layout::untranspose_pq_partition,
        )?;
    }

    // Filter only after the complete partition is back in row-major form:
    // packed RQ and transposed PQ codes are addressed by physical row, so
    // filtering shortened bytes first would decode retained rows against the
    // wrong codes.
    if let Some(row_filter) = shard_job.row_filter.as_deref() {
        for batches in per_partition_batches.iter_mut() {
            let mut kept = Vec::with_capacity(batches.len());
            for batch in batches.drain(..) {
                let filtered = filter_batch_to_owned_rows(&batch, row_filter)?;
                if filtered.num_rows() > 0 {
                    kept.push(filtered);
                }
            }
            *batches = kept;
        }
    }

    Ok(per_partition_batches)
}

fn filter_batch_to_owned_rows(
    batch: &RecordBatch,
    row_filter: &OldIndexDataFilter,
) -> Result<RecordBatch> {
    // Named for its domain in the shard (see `file_identity_column`), and
    // this filter names whichever one the shard carries.
    let row_ids = batch
        .column_by_name(ROW_ADDR)
        .or_else(|| batch.column_by_name(ROW_ID))
        .ok_or_else(|| {
            Error::index(format!(
                "Column {ROW_ADDR} or {ROW_ID} missing in auxiliary shard"
            ))
        })?
        .as_primitive_opt::<UInt64Type>()
        .ok_or_else(|| {
            Error::index("The auxiliary shard's identity column is not UInt64".to_string())
        })?;
    let keep = row_filter.filter_row_ids(row_ids);
    Ok(arrow::compute::filter_record_batch(batch, &keep)?)
}

/// Merge the selected segment auxiliary files into `target_dir`.
///
/// This is the storage merge kernel for vector segment build. Callers choose
/// which segments belong to one built segment and pass the
/// corresponding auxiliary files here. The merge writes one unified
/// `auxiliary.idx` into `target_dir`.
///
/// Supports IVF_FLAT, IVF_PQ, IVF_SQ, IVF_HNSW_FLAT, IVF_HNSW_PQ, and
/// IVF_HNSW_SQ storage types. For PQ and SQ, this assumes all selected source
/// segments share the same quantizer/codebook and distance type; it reuses the
/// first encountered metadata. SQ models with different dimensions, bit widths,
/// or bounds are rejected because codes are copied without requantization.
pub async fn merge_partial_vector_auxiliary_files(
    storage: &lance_io::storage::Storage,
    aux_paths: &[lance_io::storage::Path],
    target_dir: &lance_io::storage::Path,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<lance_table::format::IndexFile> {
    crate::resources::admission::check_unscoped_index_build("vector auxiliary merge")?;
    merge_partial_vector_auxiliary_files_inner(
        storage,
        aux_paths,
        target_dir,
        None,
        progress,
        supports_non_transformed_read_ahead(storage),
    )
    .await
}

/// Merge auxiliary files while retaining only rows owned by each source segment.
pub async fn merge_partial_vector_auxiliary_files_with_row_filters(
    storage: &lance_io::storage::Storage,
    aux_paths: &[lance_io::storage::Path],
    target_dir: &lance_io::storage::Path,
    row_filters: &[OldIndexDataFilter],
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<lance_table::format::IndexFile> {
    crate::resources::admission::check_unscoped_index_build("filtered vector auxiliary merge")?;
    if aux_paths.len() != row_filters.len() {
        return Err(Error::invalid_input(format!(
            "Expected one row filter per auxiliary file, got {} files and {} filters",
            aux_paths.len(),
            row_filters.len()
        )));
    }
    merge_partial_vector_auxiliary_files_inner(
        storage,
        aux_paths,
        target_dir,
        Some(row_filters),
        progress,
        supports_non_transformed_read_ahead(storage),
    )
    .await
}

/// Merge auxiliary files with optional row filters and an explicit session
/// `SpillStore` for oversized partition spill scratch.
#[doc(hidden)]
pub async fn merge_partial_vector_auxiliary_files_with_spill_store(
    storage: &lance_io::storage::Storage,
    aux_paths: &[lance_io::storage::Path],
    target_dir: &lance_io::storage::Path,
    row_filters: Option<&[OldIndexDataFilter]>,
    progress: Arc<dyn IndexBuildProgress>,
    spill_store: Option<Arc<dyn SpillStore>>,
) -> Result<lance_table::format::IndexFile> {
    let stage = if row_filters.is_some() {
        "filtered vector auxiliary merge"
    } else {
        "vector auxiliary merge"
    };
    crate::resources::admission::check_unscoped_index_build(stage)?;
    if let Some(filters) = row_filters
        && aux_paths.len() != filters.len()
    {
        return Err(Error::invalid_input(format!(
            "Expected one row filter per auxiliary file, got {} files and {} filters",
            aux_paths.len(),
            filters.len()
        )));
    }
    merge_partial_vector_auxiliary_files_with_config_and_spill_store(
        storage,
        aux_paths,
        target_dir,
        row_filters,
        progress,
        supports_non_transformed_read_ahead(storage),
        MergeMemoryConfig::from_env_and_cgroup(),
        spill_store,
    )
    .await
}

async fn merge_partial_vector_auxiliary_files_inner(
    storage: &lance_io::storage::Storage,
    aux_paths: &[lance_io::storage::Path],
    target_dir: &lance_io::storage::Path,
    row_filters: Option<&[OldIndexDataFilter]>,
    progress: Arc<dyn IndexBuildProgress>,
    allow_read_ahead: bool,
) -> Result<lance_table::format::IndexFile> {
    merge_partial_vector_auxiliary_files_with_config_and_spill_store(
        storage,
        aux_paths,
        target_dir,
        row_filters,
        progress,
        allow_read_ahead,
        MergeMemoryConfig::from_env_and_cgroup(),
        None,
    )
    .await
}

#[cfg_attr(not(test), allow(dead_code))]
async fn merge_partial_vector_auxiliary_files_with_config(
    storage: &lance_io::storage::Storage,
    aux_paths: &[lance_io::storage::Path],
    target_dir: &lance_io::storage::Path,
    row_filters: Option<&[OldIndexDataFilter]>,
    progress: Arc<dyn IndexBuildProgress>,
    allow_read_ahead: bool,
    memory_config: MergeMemoryConfig,
) -> Result<lance_table::format::IndexFile> {
    merge_partial_vector_auxiliary_files_with_config_and_spill_store(
        storage,
        aux_paths,
        target_dir,
        row_filters,
        progress,
        allow_read_ahead,
        memory_config,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn merge_partial_vector_auxiliary_files_with_config_and_spill_store(
    storage: &lance_io::storage::Storage,
    aux_paths: &[lance_io::storage::Path],
    target_dir: &lance_io::storage::Path,
    row_filters: Option<&[OldIndexDataFilter]>,
    progress: Arc<dyn IndexBuildProgress>,
    allow_read_ahead: bool,
    memory_config: MergeMemoryConfig,
    spill_store: Option<Arc<dyn SpillStore>>,
) -> Result<lance_table::format::IndexFile> {
    if aux_paths.is_empty() {
        return Err(Error::index(
            "No partial auxiliary files were selected for merge".to_string(),
        ));
    }

    // Prepare IVF model and storage metadata aggregation
    let mut distance_type: Option<DistanceType> = None;
    let mut pq_meta: Option<ProductQuantizationMetadata> = None;
    let mut sq_meta: Option<ScalarQuantizationMetadata> = None;
    let mut rq_meta: Option<RabitQuantizationMetadata> = None;
    let mut dim: Option<usize> = None;
    let mut detected_index_type: Option<SupportedIvfIndexType> = None;
    // Inherit file format version from the first shard (set on first iteration)
    let mut format_version: Option<ConcreteFileVersion> = None;

    // Prepare output path; we'll create writer once when we know schema
    let aux_out = target_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);

    // We'll delay creating the V2 writer until we know the vector schema (dim and quantizer type)
    let mut v2w_opt: Option<V2Writer> = None;

    // We'll also need a scheduler to open readers efficiently
    let sched = ScanScheduler::new(
        Arc::new(storage.clone()),
        SchedulerConfig::max_bandwidth(storage),
    );

    // Track IVF partition count consistency and accumulate lengths per partition
    let mut nlist_opt: Option<usize> = None;
    let mut accumulated_lengths: Vec<u32> = Vec::new();
    let mut first_centroids: Option<FixedSizeListArray> = None;

    // Track per-shard readers, IVF lengths, and precomputed partition offsets.
    // This avoids reopening each shard file for every partition during merge.
    let mut shard_infos: Vec<ShardInfo> = Vec::new();

    progress
        .stage_start(
            "read_shard_metadata",
            Some(aux_paths.len() as u64),
            "shards",
        )
        .await?;

    // Opening a shard reads its footer. Those reads are independent, so
    // prefetch them in order while the previous shard is being validated; the
    // readers are then moved into `shard_infos` below. The IVF protobuf is
    // decoded only in the serial consumption loop: it owns the full centroid
    // tensor, so buffering decoded protobufs would multiply centroid memory by
    // the prefetch concurrency and bypass the merge memory budget.
    let shard_prefetch_concurrency = storage.io_parallelism().clamp(1, aux_paths.len().max(1));
    let mut prefetched = futures::stream::iter(0..aux_paths.len())
        .map(|index| {
            let aux = &aux_paths[index];
            let sched = &sched;
            async move {
                let fh = sched.open_file(aux, &CachedFileSize::unknown()).await?;
                let reader = V2Reader::try_open(
                    fh,
                    None,
                    Arc::default(),
                    &lance_core::cache::LanceCache::no_cache(),
                    V2ReaderOptions::default(),
                )
                .await?;
                let meta = reader.metadata();
                let shard_format_version = meta.version();
                let dt = meta
                    .file_schema
                    .metadata
                    .get(DISTANCE_TYPE_KEY)
                    .cloned()
                    .ok_or_else(|| {
                        Error::index(format!("Missing {} in shard", DISTANCE_TYPE_KEY))
                    })?;
                Ok::<_, Error>((reader, shard_format_version, dt))
            }
        })
        .buffered(shard_prefetch_concurrency);

    // Iterate over each shard auxiliary file and merge its metadata and collect lengths
    for (idx, aux) in aux_paths.iter().enumerate() {
        let (reader, shard_format_version, dt) = prefetched
            .next()
            .await
            .ok_or_else(|| Error::internal("shard prefetch ended early".to_string()))??;
        let idx_path = aux
            .parent()
            .unwrap_or_default()
            .join(crate::INDEX_FILE_NAME);
        let mut idx_reader: Option<V2Reader> = None;
        let mut idx_reader_checked = false;

        // Inherit format version from the first shard file
        if format_version.is_none() {
            format_version = Some(shard_format_version);
        }

        // Read distance type
        let dt: DistanceType = DistanceType::try_from(dt.as_str())?;
        if distance_type.is_none() {
            distance_type = Some(dt);
        } else if distance_type.as_ref().map(|v| *v != dt).unwrap_or(false) {
            return Err(Error::index(
                "Distance type mismatch across shards".to_string(),
            ));
        }

        // Detect index type (first iteration only)
        if detected_index_type.is_none() {
            // Try to derive precise type from sibling partial index.idx metadata if available
            if !idx_reader_checked {
                idx_reader = open_sibling_index_reader(storage, &sched, &idx_path).await?;
                idx_reader_checked = true;
            }
            if let Some(idx_reader) = idx_reader.as_ref()
                && let Some(idx_meta_json) = idx_reader
                    .metadata()
                    .file_schema
                    .metadata
                    .get(INDEX_METADATA_SCHEMA_KEY)
            {
                let idx_meta: IndexMetaSchema = serde_json::from_str(idx_meta_json)?;
                detected_index_type = Some(match idx_meta.index_type.as_str() {
                    "IVF_FLAT" => SupportedIvfIndexType::IvfFlat,
                    "IVF_PQ" => SupportedIvfIndexType::IvfPq,
                    "IVF_SQ" => SupportedIvfIndexType::IvfSq,
                    "IVF_RQ" => SupportedIvfIndexType::IvfRq,
                    "IVF_HNSW_FLAT" => SupportedIvfIndexType::IvfHnswFlat,
                    "IVF_HNSW_PQ" => SupportedIvfIndexType::IvfHnswPq,
                    "IVF_HNSW_SQ" => SupportedIvfIndexType::IvfHnswSq,
                    "IVF_HNSW_RQ" => SupportedIvfIndexType::IvfHnswRq,
                    other => {
                        return Err(Error::index(format!(
                            "Unsupported index type in shard index.idx: {}",
                            other
                        )));
                    }
                });
            }
            // Fallback: infer from auxiliary schema
            if detected_index_type.is_none() {
                let schema_arrow: ArrowSchema = reader.schema().as_ref().into();
                detected_index_type = Some(detect_supported_index_type(&reader, &schema_arrow)?);
            }
        }

        // Read IVF lengths from the global buffer only now, in the serial
        // consumer, so decoded centroid tensors are not retained per queued
        // shard.
        let pb_ivf = try_read_ivf_proto(&reader)
            .await?
            .ok_or_else(|| Error::index("IVF meta missing".to_string()))?;
        let lengths = pb_ivf.lengths.clone();
        let nlist = lengths.len();

        let mut current_centroids = ivf_centroids_from_proto(&pb_ivf)?;
        if current_centroids.is_none() {
            if !idx_reader_checked {
                idx_reader = open_sibling_index_reader(storage, &sched, &idx_path).await?;
            }
            if let Some(idx_reader) = idx_reader.as_ref()
                && let Some(index_ivf) = try_read_ivf_proto(idx_reader).await?
            {
                current_centroids = ivf_centroids_from_proto(&index_ivf)?;
            }
        }
        if nlist_opt.is_none() {
            nlist_opt = Some(nlist);
            accumulated_lengths = vec![0; nlist];
            if let Some(arr) = current_centroids {
                let d0 = arr.value_length() as usize;
                if dim.is_none() {
                    dim = Some(d0);
                }
                first_centroids = Some(arr);
            }
        } else if nlist_opt.as_ref().map(|v| *v != nlist).unwrap_or(false) {
            return Err(Error::index(
                "IVF partition count mismatch across shards".to_string(),
            ));
        } else {
            match (&first_centroids, &current_centroids) {
                (Some(reference), Some(candidate)) => {
                    ensure_fixed_size_list_compatible("IVF centroids", reference, candidate)?;
                }
                (Some(_), None) => {
                    return Err(Error::index("IVF centroids missing from shard".to_string()));
                }
                (None, Some(_)) => {
                    return Err(Error::index(
                        "IVF centroids missing from first shard".to_string(),
                    ));
                }
                (None, None) => {}
            }
        }

        // Handle logic based on detected index type
        let idx_type = detected_index_type
            .ok_or_else(|| Error::index("Unable to detect index type".to_string()))?;

        // Preserve the historical fallback while keeping the writer boundary exact.
        let fv = format_version.unwrap_or(ConcreteFileVersion::V2_0);
        let mut shard_unpack_rq_codes = false;
        let mut shard_untranspose_pq_codes = false;

        match idx_type {
            SupportedIvfIndexType::IvfSq => {
                // Handle Scalar Quantization (SQ) storage for IVF_SQ
                let sq_json = if let Some(sq_json) =
                    reader.metadata().file_schema.metadata.get(SQ_METADATA_KEY)
                {
                    sq_json.clone()
                } else if let Some(storage_meta_json) = reader
                    .metadata()
                    .file_schema
                    .metadata
                    .get(STORAGE_METADATA_KEY)
                {
                    // Try to extract SQ metadata from storage metadata
                    let storage_metadata_vec: Vec<String> = serde_json::from_str(storage_meta_json)
                        .map_err(|e| {
                            Error::index(format!("Failed to parse storage metadata: {}", e))
                        })?;
                    if let Some(first_meta) = storage_metadata_vec.first() {
                        // Check if this is SQ metadata by trying to parse it
                        if let Ok(_sq_meta) =
                            serde_json::from_str::<ScalarQuantizationMetadata>(first_meta)
                        {
                            first_meta.clone()
                        } else {
                            return Err(Error::index(
                                "SQ metadata missing in storage metadata".to_string(),
                            ));
                        }
                    } else {
                        return Err(Error::index(
                            "SQ metadata missing in storage metadata".to_string(),
                        ));
                    }
                } else {
                    return Err(Error::index("SQ metadata missing".to_string()));
                };

                let sq_meta_parsed: ScalarQuantizationMetadata = serde_json::from_str(&sq_json)
                    .map_err(|e| Error::index(format!("SQ metadata parse error: {}", e)))?;

                let d0 = sq_meta_parsed.dim;
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }

                if let Some(expected) = &sq_meta {
                    if expected != &sq_meta_parsed {
                        return Err(Error::index(format!(
                            "SQ quantizer metadata mismatch across shards: expected {expected:?}, got {sq_meta_parsed:?}"
                        )));
                    }
                } else {
                    sq_meta = Some(sq_meta_parsed.clone());
                }
                if v2w_opt.is_none() {
                    let w = init_writer_for_sq(
                        storage,
                        &aux_out,
                        dt,
                        &sq_meta_parsed,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfRq | SupportedIvfIndexType::IvfHnswRq => {
                let mut rq_meta_parsed =
                    read_rq_shard_metadata(&reader.metadata().file_schema.metadata)?;
                if rq_meta_parsed.rotation_type == crate::vector::bq::RQRotationType::Matrix
                    && rq_meta_parsed.rotate_mat.is_none()
                    && let Some(buf_idx) = rq_meta_parsed.buffer_index()
                {
                    let rotate_mat_bytes = reader.read_global_buffer(buf_idx).await?;
                    rq_meta_parsed.parse_buffer(rotate_mat_bytes)?;
                }
                validate_rq_num_bits(rq_meta_parsed.num_bits)?;
                shard_unpack_rq_codes = rq_meta_parsed.packed;

                let d0 = rq_meta_parsed.rotated_dim();
                if d0 == 0 {
                    return Err(Error::index(
                        "Invalid RQ metadata: rotated dimension is zero".to_string(),
                    ));
                }
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }
                if let Some(existing_rq) = rq_meta.as_ref() {
                    let mismatches = rq_shard_mismatches(existing_rq, &rq_meta_parsed);
                    if !mismatches.is_empty() {
                        let hint = if existing_rq.fast_rotation_signs
                            != rq_meta_parsed.fast_rotation_signs
                        {
                            format!("; {RQ_SHARED_ROTATION_HINT}")
                        } else {
                            String::new()
                        };
                        return Err(Error::index(format!(
                            "Distributed RQ merge: source shard {idx} does not match the first shard: {}{hint}",
                            mismatches.join(", ")
                        )));
                    }
                    let rotation_matrix_matches =
                        match (&existing_rq.rotate_mat, &rq_meta_parsed.rotate_mat) {
                            (Some(reference), Some(candidate)) => {
                                ensure_fixed_size_list_compatible(
                                    "RQ rotation matrix",
                                    reference,
                                    candidate,
                                )
                                .is_ok()
                            }
                            (Some(_), None) | (None, Some(_)) => false,
                            (None, None) => true,
                        };
                    if !rotation_matrix_matches {
                        return Err(Error::index(format!(
                            "Distributed RQ merge: source shard {idx} has a different rotation matrix than the first shard; {RQ_SHARED_ROTATION_HINT}"
                        )));
                    }
                }
                if rq_meta.is_none() {
                    rq_meta = Some(rq_meta_parsed.clone());
                }
                if v2w_opt.is_none() {
                    let w = init_writer_for_rq(
                        storage,
                        &aux_out,
                        dt,
                        &rq_meta_parsed,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfPq => {
                // Handle Product Quantization (PQ) storage
                // Load PQ metadata JSON; construct ProductQuantizationMetadata
                let pm_json = if let Some(pm_json) =
                    reader.metadata().file_schema.metadata.get(PQ_METADATA_KEY)
                {
                    pm_json.clone()
                } else if let Some(storage_meta_json) = reader
                    .metadata()
                    .file_schema
                    .metadata
                    .get(STORAGE_METADATA_KEY)
                {
                    // Try to extract PQ metadata from storage metadata
                    let storage_metadata_vec: Vec<String> = serde_json::from_str(storage_meta_json)
                        .map_err(|e| {
                            Error::index(format!("Failed to parse storage metadata: {}", e))
                        })?;
                    if let Some(first_meta) = storage_metadata_vec.first() {
                        // Check if this is PQ metadata by trying to parse it
                        if let Ok(_pq_meta) =
                            serde_json::from_str::<ProductQuantizationMetadata>(first_meta)
                        {
                            first_meta.clone()
                        } else {
                            return Err(Error::index(
                                "PQ metadata missing in storage metadata".to_string(),
                            ));
                        }
                    } else {
                        return Err(Error::index(
                            "PQ metadata missing in storage metadata".to_string(),
                        ));
                    }
                } else {
                    return Err(Error::index("PQ metadata missing".to_string()));
                };
                let mut pm: ProductQuantizationMetadata = serde_json::from_str(&pm_json)
                    .map_err(|e| Error::index(format!("PQ metadata parse error: {}", e)))?;
                shard_untranspose_pq_codes = pm.transposed;
                // Load codebook from global buffer if not present
                if pm.codebook.is_none() {
                    let tensor_bytes = reader
                        .read_global_buffer(pm.codebook_position as u32)
                        .await?;
                    let codebook_tensor: crate::pb::Tensor = prost::Message::decode(tensor_bytes)?;
                    pm.codebook = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
                }
                let d0 = pm.dimension;
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }
                if let Some(existing_pm) = pq_meta.as_ref() {
                    // Enforce structural equality
                    if existing_pm.num_sub_vectors != pm.num_sub_vectors
                        || existing_pm.nbits != pm.nbits
                        || existing_pm.dimension != pm.dimension
                    {
                        return Err(Error::index(format!(
                            "Distributed PQ merge: structural mismatch across shards; first(dim={}, m={}, nbits={}), current(dim={}, m={}, nbits={})",
                            existing_pm.dimension,
                            existing_pm.num_sub_vectors,
                            existing_pm.nbits,
                            pm.dimension,
                            pm.num_sub_vectors,
                            pm.nbits
                        )));
                    }
                    // Enforce codebook equality with tolerance for minor serialization diffs
                    let existing_cb = existing_pm.codebook.as_ref().ok_or_else(|| {
                        Error::index("PQ codebook missing in first shard".to_string())
                    })?;
                    let current_cb = pm
                        .codebook
                        .as_ref()
                        .ok_or_else(|| Error::index("PQ codebook missing in shard".to_string()))?;
                    ensure_fixed_size_list_compatible(
                        "PQ codebook content",
                        existing_cb,
                        current_cb,
                    )?;
                }
                if pq_meta.is_none() {
                    pq_meta = Some(pm.clone());
                }
                if v2w_opt.is_none() {
                    let mut pm_for_unified = pm.clone();
                    pm_for_unified.transposed = true;
                    let w = init_writer_for_pq(
                        storage,
                        &aux_out,
                        dt,
                        &pm_for_unified,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfFlat => {
                // Handle FLAT storage
                // FLAT: infer dimension from vector column using first shard's schema
                let schema: ArrowSchema = reader.schema().as_ref().into();
                let flat_field = schema
                    .fields
                    .iter()
                    .find(|f| f.name() == crate::vector::flat::storage::FLAT_COLUMN)
                    .ok_or_else(|| Error::index("FLAT column missing".to_string()))?;
                let (d0, item_type) = match flat_field.data_type() {
                    DataType::FixedSizeList(item, sz) => (*sz as usize, item.data_type().clone()),
                    _ => {
                        return Err(Error::index(
                            "FLAT column is not a FixedSizeList in shard schema".to_string(),
                        ));
                    }
                };
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }
                if v2w_opt.is_none() {
                    let w = init_writer_for_flat(
                        storage,
                        &aux_out,
                        d0,
                        &item_type,
                        dt,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfHnswFlat => {
                // Treat HNSW_FLAT storage the same as FLAT and preserve the actual flat item dtype.
                let schema_arrow: ArrowSchema = reader.schema().as_ref().into();
                let Some(flat_field) = schema_arrow
                    .fields
                    .iter()
                    .find(|f| f.name() == crate::vector::flat::storage::FLAT_COLUMN)
                else {
                    return Err(Error::index(
                        "FLAT column missing from IVF_HNSW_FLAT shard schema".to_string(),
                    ));
                };
                let (d0, item_type) = match flat_field.data_type() {
                    DataType::FixedSizeList(item, sz) => (*sz as usize, item.data_type().clone()),
                    _ => {
                        return Err(Error::index(
                            "FLAT column is not a FixedSizeList in IVF_HNSW_FLAT shard schema"
                                .to_string(),
                        ));
                    }
                };
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }
                if v2w_opt.is_none() {
                    let w = init_writer_for_flat(
                        storage,
                        &aux_out,
                        d0,
                        &item_type,
                        dt,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfHnswPq => {
                // Treat HNSW_PQ storage the same as PQ: reuse PQ metadata and schema creation
                let pm_json = if let Some(pm_json) =
                    reader.metadata().file_schema.metadata.get(PQ_METADATA_KEY)
                {
                    pm_json.clone()
                } else if let Some(storage_meta_json) = reader
                    .metadata()
                    .file_schema
                    .metadata
                    .get(STORAGE_METADATA_KEY)
                {
                    let storage_metadata_vec: Vec<String> = serde_json::from_str(storage_meta_json)
                        .map_err(|e| {
                            Error::index(format!("Failed to parse storage metadata: {}", e))
                        })?;
                    if let Some(first_meta) = storage_metadata_vec.first() {
                        if let Ok(_pq_meta) =
                            serde_json::from_str::<ProductQuantizationMetadata>(first_meta)
                        {
                            first_meta.clone()
                        } else {
                            return Err(Error::index(
                                "PQ metadata missing in storage metadata".to_string(),
                            ));
                        }
                    } else {
                        return Err(Error::index(
                            "PQ metadata missing in storage metadata".to_string(),
                        ));
                    }
                } else {
                    return Err(Error::index("PQ metadata missing".to_string()));
                };
                let mut pm: ProductQuantizationMetadata = serde_json::from_str(&pm_json)
                    .map_err(|e| Error::index(format!("PQ metadata parse error: {}", e)))?;
                shard_untranspose_pq_codes = pm.transposed;
                if pm.codebook.is_none() {
                    let tensor_bytes = reader
                        .read_global_buffer(pm.codebook_position as u32)
                        .await?;
                    let codebook_tensor: crate::pb::Tensor = prost::Message::decode(tensor_bytes)?;
                    pm.codebook = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
                }
                let d0 = pm.dimension;
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }
                if let Some(existing_pm) = pq_meta.as_ref() {
                    // Enforce structural equality
                    if existing_pm.num_sub_vectors != pm.num_sub_vectors
                        || existing_pm.nbits != pm.nbits
                        || existing_pm.dimension != pm.dimension
                    {
                        return Err(Error::index(format!(
                            "Distributed PQ merge (HNSW_PQ): structural mismatch across shards; first(dim={}, m={}, nbits={}), current(dim={}, m={}, nbits={})",
                            existing_pm.dimension,
                            existing_pm.num_sub_vectors,
                            existing_pm.nbits,
                            pm.dimension,
                            pm.num_sub_vectors,
                            pm.nbits
                        )));
                    }
                    // Enforce codebook equality with tolerance for minor serialization diffs
                    let existing_cb = existing_pm.codebook.as_ref().ok_or_else(|| {
                        Error::index("PQ codebook missing in first shard".to_string())
                    })?;
                    let current_cb = pm
                        .codebook
                        .as_ref()
                        .ok_or_else(|| Error::index("PQ codebook missing in shard".to_string()))?;
                    ensure_fixed_size_list_compatible(
                        "PQ codebook content",
                        existing_cb,
                        current_cb,
                    )?;
                }
                if pq_meta.is_none() {
                    pq_meta = Some(pm.clone());
                }
                if v2w_opt.is_none() {
                    let mut pm_for_unified = pm.clone();
                    pm_for_unified.transposed = true;
                    let w = init_writer_for_pq(
                        storage,
                        &aux_out,
                        dt,
                        &pm_for_unified,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfHnswSq => {
                // Treat HNSW_SQ storage the same as SQ: reuse SQ metadata and schema creation
                let sq_json = if let Some(sq_json) =
                    reader.metadata().file_schema.metadata.get(SQ_METADATA_KEY)
                {
                    sq_json.clone()
                } else if let Some(storage_meta_json) = reader
                    .metadata()
                    .file_schema
                    .metadata
                    .get(STORAGE_METADATA_KEY)
                {
                    let storage_metadata_vec: Vec<String> = serde_json::from_str(storage_meta_json)
                        .map_err(|e| {
                            Error::index(format!("Failed to parse storage metadata: {}", e))
                        })?;
                    if let Some(first_meta) = storage_metadata_vec.first() {
                        if let Ok(_sq_meta) =
                            serde_json::from_str::<ScalarQuantizationMetadata>(first_meta)
                        {
                            first_meta.clone()
                        } else {
                            return Err(Error::index(
                                "SQ metadata missing in storage metadata".to_string(),
                            ));
                        }
                    } else {
                        return Err(Error::index(
                            "SQ metadata missing in storage metadata".to_string(),
                        ));
                    }
                } else {
                    return Err(Error::index("SQ metadata missing".to_string()));
                };
                let sq_meta_parsed: ScalarQuantizationMetadata = serde_json::from_str(&sq_json)
                    .map_err(|e| Error::index(format!("SQ metadata parse error: {}", e)))?;
                let d0 = sq_meta_parsed.dim;
                dim.get_or_insert(d0);
                if let Some(dprev) = dim
                    && dprev != d0
                {
                    return Err(Error::index("Dimension mismatch across shards".to_string()));
                }
                if let Some(expected) = &sq_meta {
                    if expected != &sq_meta_parsed {
                        return Err(Error::index(format!(
                            "SQ quantizer metadata mismatch across shards: expected {expected:?}, got {sq_meta_parsed:?}"
                        )));
                    }
                } else {
                    sq_meta = Some(sq_meta_parsed.clone());
                }
                if v2w_opt.is_none() {
                    let w = init_writer_for_sq(
                        storage,
                        &aux_out,
                        dt,
                        &sq_meta_parsed,
                        fv,
                        &shard_identity_field(reader.schema()),
                    )
                    .await?;
                    v2w_opt = Some(w);
                }
            }
        }

        let mut partition_offsets = Vec::with_capacity(nlist);
        let mut running_offset = 0usize;
        for len in &lengths {
            partition_offsets.push(running_offset);
            running_offset = running_offset.saturating_add(*len as usize);
        }

        // Accumulate overall lengths per partition for unified IVF model.
        for pid in 0..nlist {
            let part_len = lengths[pid];
            accumulated_lengths[pid] = accumulated_lengths[pid].saturating_add(part_len);
        }

        // Keep one opened reader per shard and reuse it during partition merge.
        shard_infos.push(ShardInfo {
            reader: Arc::new(reader),
            lengths,
            partition_offsets,
            total_rows: running_offset,
            row_filter: row_filters.map(|filters| Arc::new(filters[idx].clone())),
            unpack_rq_codes: shard_unpack_rq_codes,
            untranspose_pq_codes: shard_untranspose_pq_codes,
        });
        progress
            .stage_progress("read_shard_metadata", idx as u64 + 1)
            .await?;
    }
    progress.stage_complete("read_shard_metadata").await?;

    // Write rows grouped by partition across all shards to ensure contiguous ranges per partition

    if v2w_opt.is_none() {
        return Err(Error::index(
            "Failed to initialize unified writer".to_string(),
        ));
    }
    let nlist = nlist_opt.ok_or_else(|| Error::index("Missing IVF partition count".to_string()))?;
    let idx_type_final = detected_index_type
        .ok_or_else(|| Error::index("Unable to detect index type".to_string()))?;

    let total_rows = accumulated_lengths
        .iter()
        .map(|length| *length as u64)
        .sum::<u64>();
    progress
        .stage_start("merge_partitions", Some(total_rows), "rows")
        .await?;
    let mut merged_rows = 0u64;
    let mut merged_lengths = vec![0u32; nlist];

    match idx_type_final {
        SupportedIvfIndexType::IvfPq | SupportedIvfIndexType::IvfHnswPq => {
            // For PQ-backed indices, transpose PQ codes while merging partitions
            // so that the unified file stores column-major PQ codes. Normal
            // partitions transpose in a single copy in memory; oversized skewed
            // partitions bypass window buffering and stream through a 2-FD
            // chunk-transposed local spill.
            let estimated_row_bytes = shard_infos
                .iter()
                .map(|shard| {
                    let schema: ArrowSchema = shard.reader.schema().as_ref().into();
                    estimate_schema_row_bytes(&schema)
                })
                .max()
                .unwrap_or(1);
            let read_batch_rows = byte_bounded_batch_rows(
                estimated_row_bytes,
                memory_config.chunk_target_bytes,
                DEFAULT_MERGE_READ_BATCH_ROWS,
                1,
            );
            let partition_estimated_bytes: Vec<usize> = accumulated_lengths
                .iter()
                .map(|&len| (len as usize).saturating_mul(estimated_row_bytes))
                .collect();
            let shard_infos = Arc::new(shard_infos);
            let mut shard_merge_reader = ShardMergeReader::new(
                Arc::clone(&shard_infos),
                nlist,
                partition_estimated_bytes,
                memory_config,
                read_batch_rows,
            );

            while let Some(work) = shard_merge_reader.next_partition().await? {
                let (pid, partition_len) = match work {
                    PartitionWork::Windowed {
                        partition_id,
                        batches,
                    } => {
                        let written = if let Some(w) = v2w_opt.as_mut() {
                            write_pq_batches_in_memory(w, batches, read_batch_rows as usize).await?
                        } else {
                            0
                        };
                        (partition_id, written)
                    }
                    PartitionWork::StreamDirect { partition_id } => {
                        let partition_spill_store: Arc<dyn SpillStore> = match &spill_store {
                            Some(store) => store.clone(),
                            None => Arc::new(LocalSpillStore::new()?),
                        };
                        let mut transposer = SpillPqPartitionTransposer::try_new_with_spill_store(
                            memory_config.pq_spill_chunk_bytes,
                            read_batch_rows as usize,
                            partition_spill_store.clone(),
                        )?;
                        for shard in shard_infos.iter() {
                            let source_len = shard.lengths[partition_id] as usize;
                            if source_len == 0 {
                                continue;
                            }
                            let offset = shard.partition_offsets[partition_id];
                            let mut stream = shard
                                .reader
                                .read_stream(
                                    lance_io::ReadBatchParams::Range(offset..offset + source_len),
                                    read_batch_rows,
                                    memory_config.stream_readahead.max(1),
                                    lance_encoding::decoder::FilterExpression::no_filter(),
                                )
                                .await?;
                            if shard.untranspose_pq_codes {
                                // Invert the column-major source partition in
                                // bounded O(pq_spill_chunk_bytes) memory through
                                // the shared SpillStore; shard scratch is dropped
                                // immediately once this shard completes.
                                let mut untransposer = SpillPqPartitionUntransposer::from_stream(
                                    stream,
                                    partition_spill_store.clone(),
                                    memory_config.pq_spill_chunk_bytes,
                                )
                                .await?;
                                while let Some(batch) =
                                    untransposer.next_block(shard.row_filter.as_deref()).await?
                                {
                                    transposer.push_batch(&batch).await?;
                                }
                            } else {
                                while let Some(batch) = stream.next().await {
                                    let mut batch = batch?;
                                    if let Some(filter) = shard.row_filter.as_deref() {
                                        batch = filter_batch_to_owned_rows(&batch, filter)?;
                                    }
                                    if batch.num_rows() > 0 {
                                        transposer.push_batch(&batch).await?;
                                    }
                                }
                            }
                        }
                        let written = if let Some(w) = v2w_opt.as_mut() {
                            transposer.finish(w).await?
                        } else {
                            0
                        };
                        (partition_id, written)
                    }
                };
                if partition_len == 0 {
                    continue;
                }
                merged_lengths[pid] = u32::try_from(partition_len).map_err(|_| {
                    Error::index(format!("Merged partition {pid} exceeds u32 row capacity"))
                })?;
                merged_rows = merged_rows.saturating_add(partition_len as u64);
                progress
                    .stage_progress("merge_partitions", merged_rows)
                    .await?;
            }
        }
        SupportedIvfIndexType::IvfRq | SupportedIvfIndexType::IvfHnswRq => {
            let rq_meta_ref = rq_meta.as_ref().ok_or_else(|| {
                Error::index("RQ metadata missing during partition merge".to_string())
            })?;
            let rq_target_schema = Arc::new(rq_output_schema(
                rq_meta_ref,
                &shard_identity_field(shard_infos[0].reader.schema()),
            )?);
            let estimated_row_bytes = estimate_schema_row_bytes(&rq_target_schema).max(
                shard_infos
                    .iter()
                    .map(|shard| {
                        let schema: ArrowSchema = shard.reader.schema().as_ref().into();
                        estimate_schema_row_bytes(&schema)
                    })
                    .max()
                    .unwrap_or(1),
            );
            let read_batch_rows = byte_bounded_batch_rows(
                estimated_row_bytes,
                memory_config.chunk_target_bytes,
                DEFAULT_MERGE_READ_BATCH_ROWS,
                RQ_PACK_BLOCK_ROWS,
            );
            let partition_estimated_bytes: Vec<usize> = accumulated_lengths
                .iter()
                .map(|&len| (len as usize).saturating_mul(estimated_row_bytes))
                .collect();
            let shard_infos = Arc::new(shard_infos);
            let mut shard_merge_reader = ShardMergeReader::new(
                Arc::clone(&shard_infos),
                nlist,
                partition_estimated_bytes,
                memory_config,
                read_batch_rows,
            );

            while let Some(work) = shard_merge_reader.next_partition().await? {
                let mut rq_writer = StreamingRqPartitionWriter::new(
                    Arc::clone(&rq_target_schema),
                    rq_meta_ref.rotated_dim(),
                    rq_meta_ref.num_bits,
                    read_batch_rows as usize,
                );
                let pid = match work {
                    PartitionWork::Windowed {
                        partition_id,
                        batches,
                    } => {
                        if let Some(w) = v2w_opt.as_mut() {
                            for batch in batches {
                                rq_writer.push_batch(w, batch).await?;
                            }
                        }
                        partition_id
                    }
                    PartitionWork::StreamDirect { partition_id } => {
                        if let Some(w) = v2w_opt.as_mut() {
                            for shard in shard_infos.iter() {
                                let source_len = shard.lengths[partition_id] as usize;
                                if source_len == 0 {
                                    continue;
                                }
                                let offset = shard.partition_offsets[partition_id];
                                let mut stream = shard
                                    .reader
                                    .read_stream(
                                        lance_io::ReadBatchParams::Range(
                                            offset..offset + source_len,
                                        ),
                                        read_batch_rows,
                                        memory_config.stream_readahead.max(1),
                                        lance_encoding::decoder::FilterExpression::no_filter(),
                                    )
                                    .await?;
                                if shard.unpack_rq_codes {
                                    let mut unpacker =
                                        PackedRqStreamUnpacker::new(read_batch_rows as usize);
                                    while let Some(batch) = stream.next().await {
                                        for mut chunk in unpacker.push_batch(batch?)? {
                                            if let Some(filter) = shard.row_filter.as_deref() {
                                                chunk = filter_batch_to_owned_rows(&chunk, filter)?;
                                            }
                                            if chunk.num_rows() > 0 {
                                                rq_writer.push_batch(w, chunk).await?;
                                            }
                                        }
                                    }
                                    if let Some(mut tail) = unpacker.finish()? {
                                        if let Some(filter) = shard.row_filter.as_deref() {
                                            tail = filter_batch_to_owned_rows(&tail, filter)?;
                                        }
                                        if tail.num_rows() > 0 {
                                            rq_writer.push_batch(w, tail).await?;
                                        }
                                    }
                                } else {
                                    while let Some(batch) = stream.next().await {
                                        let mut batch = batch?;
                                        if let Some(filter) = shard.row_filter.as_deref() {
                                            batch = filter_batch_to_owned_rows(&batch, filter)?;
                                        }
                                        if batch.num_rows() > 0 {
                                            rq_writer.push_batch(w, batch).await?;
                                        }
                                    }
                                }
                            }
                        }
                        partition_id
                    }
                };
                let partition_len = if let Some(w) = v2w_opt.as_mut() {
                    rq_writer.finish(w).await?
                } else {
                    0
                };
                if partition_len == 0 {
                    continue;
                }
                merged_lengths[pid] = u32::try_from(partition_len).map_err(|_| {
                    Error::index(format!("Merged partition {pid} exceeds u32 row capacity"))
                })?;
                merged_rows = merged_rows.saturating_add(partition_len as u64);
                progress
                    .stage_progress("merge_partitions", merged_rows)
                    .await?;
            }
        }
        _ => {
            // FLAT and SQ can coalesce adjacent reads without changing row
            // order. Keep the streaming path for local stores and S3 backends
            // with specialized directory or multipart behavior.
            let read_ahead_shards = shard_infos.len().min(MAX_SHARDS_WITH_READ_AHEAD);
            let mut read_ahead = allow_read_ahead
                .then(|| non_transformed_read_ahead_rows(&shard_infos[..read_ahead_shards]))
                .flatten()
                .map(|rows| {
                    let buffers = (0..read_ahead_shards)
                        .map(|_| ShardReadAhead::default())
                        .collect::<Vec<_>>();
                    (buffers, rows)
                });
            for (pid, merged_length) in merged_lengths.iter_mut().enumerate() {
                let mut partition_len = 0usize;
                for (shard_id, shard) in shard_infos.iter().enumerate() {
                    let source_len = shard.lengths[pid] as usize;
                    if source_len == 0 {
                        continue;
                    }
                    let offset = shard.partition_offsets[pid];
                    let writer = v2w_opt.as_mut().ok_or_else(|| {
                        Error::index("Failed to initialize unified writer".to_string())
                    })?;
                    let range = offset..offset + source_len;
                    let retained = read_ahead.as_mut().and_then(|(buffers, rows)| {
                        buffers.get_mut(shard_id).map(|buffer| (buffer, *rows))
                    });
                    let written = if let Some((buffer, rows)) = retained {
                        buffer
                            .write_partition(shard, writer, range, rows, memory_config)
                            .await?
                    } else {
                        stream_shard_partition(shard, writer, range, memory_config).await?
                    };
                    partition_len = partition_len.checked_add(written).ok_or_else(|| {
                        Error::index(format!("Merged partition {pid} exceeds usize row capacity"))
                    })?;
                }
                if partition_len == 0 {
                    continue;
                }
                *merged_length = u32::try_from(partition_len).map_err(|_| {
                    Error::index(format!("Merged partition {pid} exceeds u32 row capacity"))
                })?;
                merged_rows = merged_rows.saturating_add(partition_len as u64);
                progress
                    .stage_progress("merge_partitions", merged_rows)
                    .await?;
            }
        }
    }
    progress.stage_complete("merge_partitions").await?;

    // Write unified IVF metadata into global buffer & set schema metadata
    if let Some(w) = v2w_opt.as_mut() {
        progress
            .stage_start("write_auxiliary_index", Some(1), "files")
            .await?;
        let mut ivf_model = if let Some(c) = first_centroids {
            IvfStorageModel::new(c, None)
        } else {
            IvfStorageModel::empty()
        };
        for len in merged_lengths.iter() {
            ivf_model.add_partition(*len);
        }
        let dt2 = distance_type.ok_or_else(|| Error::index("Distance type missing".to_string()))?;
        write_unified_ivf_and_index_metadata(w, &ivf_model, dt2, idx_type_final).await?;
        let result = w.finish_with_metadata_size().await?;
        progress.stage_progress("write_auxiliary_index", 1).await?;
        progress.stage_complete("write_auxiliary_index").await?;
        Ok(lance_table::format::IndexFile {
            path: INDEX_AUXILIARY_FILE_NAME.to_string(),
            size_bytes: result.summary().size_bytes,
            file_metadata_size_bytes: Some(result.metadata_size_bytes()),
        })
    } else {
        Err(Error::index(
            "Failed to initialize unified writer".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{
        ArrayRef, FixedSizeListArray, Float32Array, Float64Array, RecordBatch, UInt8Array,
        UInt64Array,
    };
    use arrow_schema::Field;
    use bytes::Bytes;
    use futures::StreamExt;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::ROW_ID_FIELD;
    use lance_file::writer::FileWriterOptions as V2WriterOptions;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use lance_io::utils::CachedFileSize;
    use lance_linalg::distance::DistanceType;
    use prost::Message;

    use crate::vector::bq::RQRotationType;
    use crate::vector::bq::storage::{RABIT_BLOCKED_EX_CODE_COLUMN, RabitQueryEstimator};
    use crate::vector::bq::transform::{EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN};
    lance_testing::define_stage_event_progress!(
        RecordingProgress,
        IndexBuildProgress,
        lance_core::Result<()>
    );

    #[test]
    fn test_uint8_fixed_size_list_compatibility() {
        let values = (0_u8..16).collect::<Vec<_>>();
        let reference =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(values.clone()), 8).unwrap();
        let matching =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(values.clone()), 8).unwrap();

        ensure_fixed_size_list_compatible("IVF centroids", &reference, &matching).unwrap();

        let mut differing_values = values;
        differing_values[15] = 16;
        let differing =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(differing_values), 8).unwrap();
        let error =
            ensure_fixed_size_list_compatible("IVF centroids", &reference, &differing).unwrap_err();

        assert!(matches!(&error, Error::Index { .. }));
        assert!(
            error
                .to_string()
                .contains("IVF centroids mismatch across shards")
        );
    }

    /// Centroid-bearing shards must merge under a constrained memory budget.
    /// The prefetch holds readers only, so the decoded centroid tensors are
    /// never retained per queued shard.
    #[tokio::test]
    async fn test_merge_centroid_bearing_shards_under_constrained_budget() {
        let storage = Storage::memory();
        let index_dir = Path::from("constrained/uuid");
        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let dim = 8_i32;
        let nlist = 4_usize;
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values((0..nlist * dim as usize).map(|v| v as f32)),
            dim,
        )
        .unwrap();

        write_flat_partial_aux_with_centroids(
            &storage,
            &aux0,
            dim,
            &[2, 1, 0, 1],
            0,
            DistanceType::L2,
            ConcreteFileVersion::V2_2,
            Some(centroids.clone()),
        )
        .await
        .unwrap();
        write_flat_partial_aux_with_centroids(
            &storage,
            &aux1,
            dim,
            &[1, 0, 2, 1],
            4,
            DistanceType::L2,
            ConcreteFileVersion::V2_2,
            Some(centroids),
        )
        .await
        .unwrap();

        let output_dir = Path::from("constrained/output");
        let config = MergeMemoryConfig::for_memory_limit(Some(64 * 1024 * 1024), 512, Some(1));
        merge_partial_vector_auxiliary_files_with_config(
            &storage,
            &[aux0, aux1],
            &output_dir,
            None,
            crate::progress::noop_progress(),
            false,
            config,
        )
        .await
        .unwrap();

        let digest = read_segment_content_digest(&storage, &output_dir)
            .await
            .unwrap();
        assert_eq!(digest.num_rows, 8);
    }

    async fn write_flat_partial_aux(
        store: &Storage,
        aux_path: &Path,
        dim: i32,
        lengths: &[u32],
        base_row_id: u64,
        distance_type: DistanceType,
        file_version: ConcreteFileVersion,
    ) -> Result<usize> {
        write_flat_partial_aux_with_centroids(
            store,
            aux_path,
            dim,
            lengths,
            base_row_id,
            distance_type,
            file_version,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_flat_partial_aux_with_centroids(
        store: &Storage,
        aux_path: &Path,
        dim: i32,
        lengths: &[u32],
        base_row_id: u64,
        distance_type: DistanceType,
        file_version: ConcreteFileVersion,
        centroids: Option<FixedSizeListArray>,
    ) -> Result<usize> {
        let arrow_schema = ArrowSchema::new(vec![
            (*ROW_ID_FIELD).clone(),
            Field::new(
                crate::vector::flat::storage::FLAT_COLUMN,
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
                true,
            ),
        ]);

        let writer = store.create(aux_path).await?;
        let mut v2w = versions::create_writer(
            file_version,
            writer,
            lance_core::datatypes::Schema::try_from(&arrow_schema)?,
            V2WriterOptions::default(),
        )?;

        // Distance type metadata for this shard.
        v2w.add_schema_metadata(DISTANCE_TYPE_KEY, distance_type.to_string());

        // IVF metadata: lengths are always needed; centroids only when the
        // caller supplies them (used to exercise the centroid-bearing path).
        let ivf_meta = pb::Ivf {
            centroids: Vec::new(),
            offsets: Vec::new(),
            lengths: lengths.to_vec(),
            centroids_tensor: centroids.as_ref().map(pb::Tensor::try_from).transpose()?,
            loss: None,
        };
        let buf = Bytes::from(ivf_meta.encode_to_vec());
        let pos = v2w.add_global_buffer(buf).await?;
        v2w.add_schema_metadata(IVF_METADATA_KEY, pos.to_string());

        // Build row ids and vectors grouped by partition so that ranges match lengths.
        let total_rows: usize = lengths.iter().map(|v| *v as usize).sum();
        let mut row_ids = Vec::with_capacity(total_rows);
        let mut values = Vec::with_capacity(total_rows * dim as usize);

        let mut current_row_id = base_row_id;
        for (pid, len) in lengths.iter().enumerate() {
            for _ in 0..*len {
                row_ids.push(current_row_id);
                current_row_id += 1;
                for d in 0..dim {
                    // Simple deterministic payload; only layout matters for merge.
                    values.push(pid as f32 + d as f32 * 0.01);
                }
            }
        }

        let row_id_arr = UInt64Array::from(row_ids);
        let value_arr = Float32Array::from(values);
        let fsl = FixedSizeListArray::try_new_from_values(value_arr, dim).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema),
            vec![Arc::new(row_id_arr), Arc::new(fsl)],
        )
        .unwrap();

        v2w.write_batch(&batch).await?;
        v2w.finish().await?;
        Ok(total_rows)
    }

    async fn write_flat_partial_aux_f64(
        store: &Storage,
        aux_path: &Path,
        dim: i32,
        lengths: &[u32],
        base_row_id: u64,
        distance_type: DistanceType,
    ) -> Result<usize> {
        let arrow_schema = ArrowSchema::new(vec![
            (*ROW_ID_FIELD).clone(),
            Field::new(
                crate::vector::flat::storage::FLAT_COLUMN,
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), dim),
                true,
            ),
        ]);

        let writer = store.create(aux_path).await?;
        let mut v2w = versions::v2_1::create_writer(
            writer,
            lance_core::datatypes::Schema::try_from(&arrow_schema)?,
            V2WriterOptions::default(),
        )?;
        v2w.add_schema_metadata(DISTANCE_TYPE_KEY, distance_type.to_string());

        let ivf_meta = pb::Ivf {
            centroids: Vec::new(),
            offsets: Vec::new(),
            lengths: lengths.to_vec(),
            centroids_tensor: None,
            loss: None,
        };
        let buf = Bytes::from(ivf_meta.encode_to_vec());
        let pos = v2w.add_global_buffer(buf).await?;
        v2w.add_schema_metadata(IVF_METADATA_KEY, pos.to_string());

        let total_rows: usize = lengths.iter().map(|v| *v as usize).sum();
        let mut row_ids = Vec::with_capacity(total_rows);
        let mut values = Vec::with_capacity(total_rows * dim as usize);

        let mut current_row_id = base_row_id;
        for (pid, len) in lengths.iter().enumerate() {
            for _ in 0..*len {
                row_ids.push(current_row_id);
                current_row_id += 1;
                for d in 0..dim {
                    values.push(pid as f64 + d as f64 * 0.01);
                }
            }
        }

        let row_id_arr = UInt64Array::from(row_ids);
        let value_arr = Float64Array::from(values);
        let fsl = FixedSizeListArray::try_new_from_values(value_arr, dim).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema),
            vec![Arc::new(row_id_arr), Arc::new(fsl)],
        )
        .unwrap();

        v2w.write_batch(&batch).await?;
        v2w.finish().await?;
        Ok(total_rows)
    }

    /// Packed RQ codes must be restored before a row filter shortens the
    /// partition, and the same must hold on the oversized streaming path.
    #[rstest::rstest]
    #[case::windowed_unfiltered(false, false)]
    #[case::windowed_filtered(false, true)]
    #[case::spill_unfiltered(true, false)]
    #[case::spill_filtered(true, true)]
    #[tokio::test]
    async fn test_packed_rq_preserves_content_after_filtering(
        #[case] force_spill: bool,
        #[case] filtered: bool,
    ) {
        let store = Storage::memory();
        let source_dir = Path::from("gate/source");
        let source_aux = source_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let metadata = RabitQuantizationMetadata {
            rotate_mat: None,
            rotate_mat_position: None,
            fast_rotation_signs: Some(vec![0xAA; 2]),
            rotation_type: RQRotationType::Fast,
            code_dim: 16,
            num_bits: 1,
            packed: true,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        write_rq_partial_aux(&store, &source_aux, &metadata, &[64], 0, DistanceType::L2)
            .await
            .unwrap();
        let filters = filtered.then(|| {
            vec![OldIndexDataFilter::RowIds(
                lance_select::RowAddrTreeMap::from_iter((0u64..64).filter(|id| id % 2 == 0)),
            )]
        });
        let expected = read_segment_content_digest_with_filter(
            &store,
            &source_dir,
            filters.as_ref().map(|f| &f[0]),
        )
        .await
        .unwrap();
        let mut config = MergeMemoryConfig::for_memory_limit(None, 512, Some(1));
        if force_spill {
            config.window_byte_budget = 1;
        }
        let output_dir = Path::from("gate/output");
        merge_partial_vector_auxiliary_files_with_config(
            &store,
            &[source_aux],
            &output_dir,
            filters.as_deref(),
            crate::progress::noop_progress(),
            false,
            config,
        )
        .await
        .unwrap();
        let actual = read_segment_content_digest(&store, &output_dir)
            .await
            .unwrap();
        assert_eq!(
            actual, expected,
            "merge must preserve each retained row's logical payload"
        );
    }

    #[tokio::test]
    async fn test_merge_ivf_flat_success_basic() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths0 = vec![2_u32, 1_u32];
        let lengths1 = vec![1_u32, 2_u32];
        let dim = 2_i32;

        write_flat_partial_aux(
            &storage,
            &aux0,
            dim,
            &lengths0,
            0,
            DistanceType::L2,
            ConcreteFileVersion::V2_2,
        )
        .await
        .unwrap();
        write_flat_partial_aux(
            &storage,
            &aux1,
            dim,
            &lengths1,
            100,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap();

        let progress = Arc::new(RecordingProgress::default());
        merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            progress.clone(),
        )
        .await
        .unwrap();

        let events = progress.recorded_events();
        let tags = events
            .iter()
            .map(|(kind, stage, _)| format!("{kind}:{stage}"))
            .collect::<Vec<_>>();
        let merge_total = events
            .iter()
            .find_map(|(kind, stage, value)| {
                if kind == "start" && stage == "merge_partitions" {
                    Some(*value)
                } else {
                    None
                }
            })
            .expect("missing merge_partitions start total");
        let merged_rows = events
            .iter()
            .filter_map(|(kind, stage, value)| {
                if kind == "progress" && stage == "merge_partitions" {
                    Some(*value)
                } else {
                    None
                }
            })
            .next_back()
            .unwrap_or_default();
        let read_start = tags
            .iter()
            .position(|e| e == "start:read_shard_metadata")
            .expect("missing read_shard_metadata start");
        let read_complete = tags
            .iter()
            .position(|e| e == "complete:read_shard_metadata")
            .expect("missing read_shard_metadata complete");
        let merge_start = tags
            .iter()
            .position(|e| e == "start:merge_partitions")
            .expect("missing merge_partitions start");
        let merge_complete = tags
            .iter()
            .position(|e| e == "complete:merge_partitions")
            .expect("missing merge_partitions complete");
        let write_start = tags
            .iter()
            .position(|e| e == "start:write_auxiliary_index")
            .expect("missing write_auxiliary_index start");
        let write_complete = tags
            .iter()
            .position(|e| e == "complete:write_auxiliary_index")
            .expect("missing write_auxiliary_index complete");
        assert!(read_start < read_complete);
        assert!(read_complete < merge_start);
        assert!(merge_start < merge_complete);
        assert!(merge_complete < write_start);
        assert!(write_start < write_complete);
        assert!(
            tags.iter().any(|e| e == "progress:read_shard_metadata"),
            "expected read_shard_metadata progress callbacks"
        );
        assert!(
            tags.iter().any(|e| e == "progress:merge_partitions"),
            "expected merge_partitions progress callbacks"
        );
        assert_eq!(merge_total, 6, "expected merge_partitions total rows");
        assert_eq!(merged_rows, 6, "expected merge_partitions completed rows");
        assert!(
            tags.iter().any(|e| e == "progress:write_auxiliary_index"),
            "expected write_auxiliary_index progress callbacks"
        );

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        assert!(storage.exists(&aux_out).await.unwrap());

        // Use ScanScheduler to obtain a FileScheduler (required by V2Reader::try_open)
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let fh = sched
            .open_file(&aux_out, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let meta = reader.metadata();
        assert_eq!(meta.version(), ConcreteFileVersion::V2_2);

        // Validate IVF lengths aggregation.
        let ivf_idx: u32 = meta
            .file_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .unwrap()
            .parse()
            .unwrap();
        let bytes = reader.read_global_buffer(ivf_idx).await.unwrap();
        let pb_ivf: pb::Ivf = prost::Message::decode(bytes).unwrap();
        let expected_lengths: Vec<u32> = lengths0
            .iter()
            .zip(lengths1.iter())
            .map(|(a, b)| *a + *b)
            .collect();
        assert_eq!(pb_ivf.lengths, expected_lengths);

        // Validate index metadata schema.
        let idx_meta_json = meta
            .file_schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .unwrap();
        let idx_meta: IndexMetaSchema = serde_json::from_str(idx_meta_json).unwrap();
        assert_eq!(idx_meta.index_type, "IVF_FLAT");
        assert_eq!(idx_meta.distance_type, DistanceType::L2.to_string());

        // Validate total number of rows.
        let mut total_rows = 0usize;
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                u32::MAX,
                4,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        while let Some(batch) = stream.next().await {
            total_rows += batch.unwrap().num_rows();
        }
        let expected_total: usize = expected_lengths.iter().map(|v| *v as usize).sum();
        assert_eq!(total_rows, expected_total);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_merge_ivf_flat_filters_each_source_by_ownership(
        #[values(false, true)] allow_read_ahead: bool,
    ) {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid");
        let aux0 = index_dir
            .clone()
            .join("stale")
            .join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = index_dir
            .clone()
            .join("fresh")
            .join(INDEX_AUXILIARY_FILE_NAME);
        let lengths = vec![2_u32, 0_u32, 1_u32];

        write_flat_partial_aux(
            &storage,
            &aux0,
            2,
            &lengths,
            0,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap();
        write_flat_partial_aux(
            &storage,
            &aux1,
            2,
            &lengths,
            100,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap();

        merge_partial_vector_auxiliary_files_inner(
            &storage,
            &[aux0, aux1],
            &index_dir,
            Some(&[
                OldIndexDataFilter::Fragments {
                    to_keep: roaring::RoaringBitmap::new(),
                    to_remove: roaring::RoaringBitmap::new(),
                },
                OldIndexDataFilter::RowIds(lance_select::RowAddrTreeMap::from_iter(100_u64..103)),
            ]),
            Arc::new(RecordingProgress::default()),
            allow_read_ahead,
        )
        .await
        .unwrap();

        let aux_out = index_dir.join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let reader = V2Reader::try_open(
            sched
                .open_file(&aux_out, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let merged_ivf = try_read_ivf_proto(&reader).await.unwrap().unwrap();
        assert_eq!(merged_ivf.lengths, lengths);

        let mut row_ids: Vec<u64> = Vec::new();
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                u32::MAX,
                4,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            row_ids.extend(batch[ROW_ID].as_primitive::<UInt64Type>().values());
        }
        assert_eq!(
            row_ids,
            [100, 101, 102],
            "stale source rows must not be copied"
        );
    }

    /// A partition longer than one read batch is streamed in several batches;
    /// the filter and the per-partition counts must hold across them.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_merge_streams_partitions_longer_than_a_read_batch(
        #[values(false, true)] filtered: bool,
    ) {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid");
        let aux = index_dir
            .clone()
            .join("shard")
            .join(INDEX_AUXILIARY_FILE_NAME);
        let batch_rows = MERGE_READ_BATCH_ROWS;
        let lengths = vec![batch_rows * 2 + 7, 3, batch_rows + 1];
        let total = write_flat_partial_aux(
            &storage,
            &aux,
            2,
            &lengths,
            0,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap() as u64;

        // Drop every third row, so each read batch loses some of its rows.
        let kept: Vec<u64> = (0..total).filter(|id| !filtered || id % 3 != 0).collect();
        if filtered {
            merge_partial_vector_auxiliary_files_with_row_filters(
                &storage,
                std::slice::from_ref(&aux),
                &index_dir,
                &[OldIndexDataFilter::RowIds(
                    lance_select::RowAddrTreeMap::from_iter(kept.iter().copied()),
                )],
                Arc::new(RecordingProgress::default()),
            )
            .await
            .unwrap();
        } else {
            merge_partial_vector_auxiliary_files(
                &storage,
                std::slice::from_ref(&aux),
                &index_dir,
                Arc::new(RecordingProgress::default()),
            )
            .await
            .unwrap();
        }

        let aux_out = index_dir.join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let reader = V2Reader::try_open(
            sched
                .open_file(&aux_out, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let mut offset = 0;
        let expected_lengths: Vec<u32> = lengths
            .iter()
            .map(|&len| {
                let range = offset..offset + len as u64;
                offset = range.end;
                kept.iter().filter(|id| range.contains(id)).count() as u32
            })
            .collect();
        let merged_ivf = try_read_ivf_proto(&reader).await.unwrap().unwrap();
        assert_eq!(merged_ivf.lengths, expected_lengths);

        let mut row_ids = Vec::new();
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                u32::MAX,
                4,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            row_ids.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
        }
        assert_eq!(row_ids, kept);
    }

    #[rstest::rstest]
    #[case::bounds_mismatch(8, 0.0..2.0)]
    #[case::bits_mismatch(4, 0.0..1.0)]
    #[tokio::test]
    async fn test_merge_sq_model_mismatch(
        #[values("IVF_SQ", "IVF_HNSW_SQ")] index_type: &str,
        #[case] num_bits: u16,
        #[case] bounds: Range<f64>,
    ) {
        let store = Storage::memory();
        let target = Path::from("merged");
        let mut paths = Vec::with_capacity(2);
        for shard in 0..2 {
            let path = Path::from(format!("shard_{shard}/{INDEX_AUXILIARY_FILE_NAME}"));
            let metadata = ScalarQuantizationMetadata {
                dim: 2,
                num_bits: if shard == 0 { 8 } else { num_bits },
                bounds: if shard == 0 { 0.0..1.0 } else { bounds.clone() },
            };
            let mut writer = init_writer_for_sq(
                &store,
                &path,
                DistanceType::L2,
                &metadata,
                ConcreteFileVersion::V2_1,
                &ROW_ID_FIELD,
            )
            .await
            .unwrap();
            let ivf = pb::Ivf {
                lengths: vec![1],
                ..Default::default()
            };
            let position = writer
                .add_global_buffer(Bytes::from(ivf.encode_to_vec()))
                .await
                .unwrap();
            writer.add_schema_metadata(IVF_METADATA_KEY, position.to_string());
            let codes =
                FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0, 255]), 2).unwrap();
            let batch = RecordBatch::try_from_iter(vec![
                (
                    ROW_ID,
                    Arc::new(UInt64Array::from(vec![shard as u64])) as ArrayRef,
                ),
                (SQ_CODE_COLUMN, Arc::new(codes) as ArrayRef),
            ])
            .unwrap();
            writer.write_batch(&batch).await.unwrap();
            writer.finish().await.unwrap();

            let index_path = Path::from(format!("shard_{shard}/{}", crate::INDEX_FILE_NAME));
            let mut index_writer = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&index_path).await.unwrap(),
                LanceSchema::try_from(&ArrowSchema::new(vec![(*ROW_ID_FIELD).clone()])).unwrap(),
                V2WriterOptions::default(),
            )
            .unwrap();
            index_writer.add_schema_metadata(
                INDEX_METADATA_SCHEMA_KEY,
                serde_json::to_string(&IndexMetaSchema {
                    index_type: index_type.to_string(),
                    distance_type: DistanceType::L2.to_string(),
                })
                .unwrap(),
            );
            index_writer.finish().await.unwrap();
            paths.push(path);
        }
        let result = merge_partial_vector_auxiliary_files(
            &store,
            &paths,
            &target,
            crate::progress::noop_progress(),
        )
        .await;
        let error = result.unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        assert!(
            error
                .to_string()
                .contains("SQ quantizer metadata mismatch across shards"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_merge_distance_type_mismatch() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths = vec![2_u32, 2_u32];
        let dim = 2_i32;

        write_flat_partial_aux(
            &storage,
            &aux0,
            dim,
            &lengths,
            0,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap();
        write_flat_partial_aux(
            &storage,
            &aux1,
            dim,
            &lengths,
            100,
            DistanceType::Cosine,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap();

        let res = merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await;
        match res {
            Err(Error::Index { message, .. }) => {
                assert!(
                    message.contains("Distance type mismatch"),
                    "unexpected message: {}",
                    message
                );
            }
            other => panic!(
                "expected Error::Index for distance type mismatch, got {:?}",
                other
            ),
        }
    }

    #[tokio::test]
    async fn test_merge_ivf_flat_preserves_float64_schema() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/float64_uuid");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths = vec![2_u32, 2_u32];
        let dim = 3_i32;

        write_flat_partial_aux_f64(&storage, &aux0, dim, &lengths, 0, DistanceType::L2)
            .await
            .unwrap();
        write_flat_partial_aux_f64(&storage, &aux1, dim, &lengths, 100, DistanceType::L2)
            .await
            .unwrap();

        merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            Arc::new(RecordingProgress::default()),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let fh = sched
            .open_file(&aux_out, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();

        let flat_field = reader
            .schema()
            .field(crate::vector::flat::storage::FLAT_COLUMN)
            .unwrap();
        let DataType::FixedSizeList(item, _) = flat_field.data_type() else {
            panic!("flat column should be a fixed size list");
        };
        assert_eq!(item.data_type(), &DataType::Float64);
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_pq_partial_aux(
        store: &Storage,
        aux_path: &Path,
        nbits: u32,
        num_sub_vectors: usize,
        dimension: usize,
        lengths: &[u32],
        base_row_id: u64,
        distance_type: DistanceType,
        codebook: &FixedSizeListArray,
        transposed: bool,
    ) -> Result<usize> {
        let num_bytes = if nbits == 4 {
            // Two 4-bit codes per byte.
            num_sub_vectors / 2
        } else {
            num_sub_vectors
        };

        let arrow_schema = ArrowSchema::new(vec![
            (*ROW_ID_FIELD).clone(),
            Field::new(
                crate::vector::PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    num_bytes as i32,
                ),
                true,
            ),
        ]);

        let writer = store.create(aux_path).await?;
        let mut v2w = versions::v2_1::create_writer(
            writer,
            lance_core::datatypes::Schema::try_from(&arrow_schema)?,
            V2WriterOptions::default(),
        )?;

        // Distance type metadata for this shard.
        v2w.add_schema_metadata(DISTANCE_TYPE_KEY, distance_type.to_string());

        // PQ metadata with codebook stored in a global buffer.
        let mut pq_meta = ProductQuantizationMetadata {
            codebook_position: 0,
            nbits,
            num_sub_vectors,
            dimension,
            codebook: Some(codebook.clone()),
            codebook_tensor: Vec::new(),
            transposed,
        };

        let codebook_tensor: pb::Tensor = pb::Tensor::try_from(codebook)?;
        let codebook_buf = Bytes::from(codebook_tensor.encode_to_vec());
        let codebook_pos = v2w.add_global_buffer(codebook_buf).await?;
        pq_meta.codebook_position = codebook_pos as usize;

        let pq_meta_json = serde_json::to_string(&pq_meta)?;
        v2w.add_schema_metadata(PQ_METADATA_KEY, pq_meta_json);

        // IVF metadata: only lengths are needed by the merger.
        let ivf_meta = pb::Ivf {
            centroids: Vec::new(),
            offsets: Vec::new(),
            lengths: lengths.to_vec(),
            centroids_tensor: None,
            loss: None,
        };
        let buf = Bytes::from(ivf_meta.encode_to_vec());
        let ivf_pos = v2w.add_global_buffer(buf).await?;
        v2w.add_schema_metadata(IVF_METADATA_KEY, ivf_pos.to_string());

        // Build row ids and PQ codes grouped by partition so that ranges match lengths.
        let total_rows: usize = lengths.iter().map(|v| *v as usize).sum();
        let mut row_ids = Vec::with_capacity(total_rows);
        let mut codes = Vec::with_capacity(total_rows * num_bytes);

        let mut current_row_id = base_row_id;
        for (pid, len) in lengths.iter().enumerate() {
            for _ in 0..*len {
                row_ids.push(current_row_id);
                current_row_id += 1;
                for b in 0..num_bytes {
                    // Simple deterministic payload; merge only cares about layout.
                    codes.push((pid + b) as u8);
                }
            }
        }

        let row_id_arr = UInt64Array::from(row_ids);
        let codes_arr = UInt8Array::from(codes);
        let codes_fsl =
            FixedSizeListArray::try_new_from_values(codes_arr, num_bytes as i32).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema),
            vec![Arc::new(row_id_arr), Arc::new(codes_fsl)],
        )
        .unwrap();

        v2w.write_batch(&batch).await?;
        v2w.finish().await?;
        Ok(total_rows)
    }

    async fn write_rq_partial_aux(
        store: &Storage,
        aux_path: &Path,
        metadata: &RabitQuantizationMetadata,
        lengths: &[u32],
        base_row_id: u64,
        distance_type: DistanceType,
    ) -> Result<usize> {
        let num_bytes = (metadata.code_dim as usize).div_ceil(u8::BITS as usize);
        let ex_code_field = rabit_ex_code_field(metadata.code_dim as usize, metadata.num_bits)?;
        let ex_code_bytes = ex_code_field.as_ref().map(|field| {
            let DataType::FixedSizeList(_, num_bytes) = field.data_type() else {
                panic!("RQ ex-code field should be FixedSizeList");
            };
            *num_bytes as usize
        });
        let mut fields = vec![
            (*ROW_ID_FIELD).clone(),
            Field::new(
                RABIT_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    num_bytes as i32,
                ),
                true,
            ),
            ADD_FACTORS_FIELD.clone(),
            SCALE_FACTORS_FIELD.clone(),
        ];
        if metadata.query_estimator == RabitQueryEstimator::RawQuery {
            fields.push(ERROR_FACTORS_FIELD.clone());
        }
        if let Some(field) = ex_code_field {
            fields.push(field);
            fields.push(EX_ADD_FACTORS_FIELD.clone());
            fields.push(EX_SCALE_FACTORS_FIELD.clone());
        }
        let arrow_schema = ArrowSchema::new(fields);

        let writer = store.create(aux_path).await?;
        let mut v2w = versions::v2_1::create_writer(
            writer,
            lance_core::datatypes::Schema::try_from(&arrow_schema)?,
            V2WriterOptions::default(),
        )?;
        v2w.add_schema_metadata(DISTANCE_TYPE_KEY, distance_type.to_string());

        // Like the index writer, keep a matrix rotation in a global buffer: the JSON
        // metadata skips it.
        let mut stored_metadata = metadata.clone();
        if let Some(rotate_mat) = metadata.extra_metadata()? {
            let position = v2w.add_global_buffer(rotate_mat).await?;
            stored_metadata.set_buffer_index(position);
        }
        let rq_meta_json = serde_json::to_string(&stored_metadata)?;
        v2w.add_schema_metadata(RABIT_METADATA_KEY, rq_meta_json);

        let ivf_meta = pb::Ivf {
            centroids: Vec::new(),
            offsets: Vec::new(),
            lengths: lengths.to_vec(),
            centroids_tensor: None,
            loss: None,
        };
        let buf = Bytes::from(ivf_meta.encode_to_vec());
        let ivf_pos = v2w.add_global_buffer(buf).await?;
        v2w.add_schema_metadata(IVF_METADATA_KEY, ivf_pos.to_string());

        let total_rows: usize = lengths.iter().map(|v| *v as usize).sum();
        let mut row_ids = Vec::with_capacity(total_rows);
        let mut codes = Vec::with_capacity(total_rows * num_bytes);
        let mut add_factors = Vec::with_capacity(total_rows);
        let mut scale_factors = Vec::with_capacity(total_rows);
        let mut error_factors = Vec::with_capacity(total_rows);
        let mut ex_codes =
            ex_code_bytes.map(|num_bytes| Vec::with_capacity(total_rows * num_bytes));
        let mut ex_add_factors = Vec::with_capacity(total_rows);
        let mut ex_scale_factors = Vec::with_capacity(total_rows);

        let mut current_row_id = base_row_id;
        for (pid, len) in lengths.iter().enumerate() {
            for row_offset in 0..*len as usize {
                row_ids.push(current_row_id);
                current_row_id += 1;
                for b in 0..num_bytes {
                    codes.push((pid + row_offset + b) as u8);
                }
                add_factors.push(pid as f32 + row_offset as f32 * 0.1);
                scale_factors.push(pid as f32 + row_offset as f32 * 0.2);
                error_factors.push(pid as f32 + row_offset as f32 * 0.3);
                if let (Some(ex_codes), Some(ex_code_bytes)) = (ex_codes.as_mut(), ex_code_bytes) {
                    for b in 0..ex_code_bytes {
                        ex_codes.push((17 + pid + row_offset + b) as u8);
                    }
                    ex_add_factors.push(pid as f32 + 10.0 + row_offset as f32 * 0.2);
                    ex_scale_factors.push(pid as f32 + 1.0 + row_offset as f32 * 0.2);
                }
            }
        }

        let mut columns: Vec<Arc<dyn Array>> = vec![
            Arc::new(UInt64Array::from(row_ids)),
            Arc::new(FixedSizeListArray::try_new_from_values(
                UInt8Array::from(codes),
                num_bytes as i32,
            )?),
            Arc::new(Float32Array::from(add_factors)),
            Arc::new(Float32Array::from(scale_factors)),
        ];
        if metadata.query_estimator == RabitQueryEstimator::RawQuery {
            columns.push(Arc::new(Float32Array::from(error_factors)));
        }
        if let (Some(ex_codes), Some(ex_code_bytes)) = (ex_codes, ex_code_bytes) {
            columns.push(Arc::new(FixedSizeListArray::try_new_from_values(
                UInt8Array::from(ex_codes),
                ex_code_bytes as i32,
            )?));
            columns.push(Arc::new(Float32Array::from(ex_add_factors)));
            columns.push(Arc::new(Float32Array::from(ex_scale_factors)));
        }
        let batch = RecordBatch::try_new(Arc::new(arrow_schema), columns)?;

        v2w.write_batch(&batch).await?;
        v2w.finish().await?;
        Ok(total_rows)
    }

    #[tokio::test]
    async fn test_merge_ivf_pq_success() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_pq");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths0 = vec![2_u32, 1_u32];
        let lengths1 = vec![1_u32, 2_u32];

        // PQ parameters.
        let nbits = 4_u32;
        let num_sub_vectors = 2_usize;
        let dimension = 8_usize;

        // Deterministic PQ codebook shared by both shards.
        let num_centroids = 1_usize << nbits;
        let num_codebook_vectors = num_centroids * num_sub_vectors;
        let total_values = num_codebook_vectors * dimension;
        let values = Float32Array::from_iter((0..total_values).map(|v| v as f32));
        let codebook = FixedSizeListArray::try_new_from_values(values, dimension as i32).unwrap();

        // Non-overlapping row id ranges across shards.
        write_pq_partial_aux(
            &storage,
            &aux0,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths0,
            0,
            DistanceType::L2,
            &codebook,
            false,
        )
        .await
        .unwrap();

        write_pq_partial_aux(
            &storage,
            &aux1,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths1,
            1_000,
            DistanceType::L2,
            &codebook,
            false,
        )
        .await
        .unwrap();

        // Merge PQ auxiliary files.
        merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        // 3) Unified auxiliary file exists.
        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        assert!(storage.exists(&aux_out).await.unwrap());

        // Open merged auxiliary file.
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let fh = sched
            .open_file(&aux_out, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let meta = reader.metadata();

        // 4) Unified IVF metadata lengths equal shard-wise sums.
        let ivf_idx: u32 = meta
            .file_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .unwrap()
            .parse()
            .unwrap();
        let bytes = reader.read_global_buffer(ivf_idx).await.unwrap();
        let pb_ivf: pb::Ivf = prost::Message::decode(bytes).unwrap();
        let expected_lengths: Vec<u32> = lengths0
            .iter()
            .zip(lengths1.iter())
            .map(|(a, b)| *a + *b)
            .collect();
        assert_eq!(pb_ivf.lengths, expected_lengths);

        // 5) Index metadata schema reports IVF_PQ and correct distance type.
        let idx_meta_json = meta
            .file_schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .unwrap();
        let idx_meta: IndexMetaSchema = serde_json::from_str(idx_meta_json).unwrap();
        assert_eq!(idx_meta.index_type, "IVF_PQ");
        assert_eq!(idx_meta.distance_type, DistanceType::L2.to_string());

        // 6) PQ metadata and codebook are preserved.
        let pq_meta_json = meta.file_schema.metadata.get(PQ_METADATA_KEY).unwrap();
        let pq_meta: ProductQuantizationMetadata = serde_json::from_str(pq_meta_json).unwrap();
        assert_eq!(pq_meta.nbits, nbits);
        assert_eq!(pq_meta.num_sub_vectors, num_sub_vectors);
        assert_eq!(pq_meta.dimension, dimension);

        let codebook_pos = pq_meta.codebook_position as u32;
        let cb_bytes = reader.read_global_buffer(codebook_pos).await.unwrap();
        let cb_tensor: pb::Tensor = prost::Message::decode(cb_bytes).unwrap();
        let merged_codebook = FixedSizeListArray::try_from(&cb_tensor).unwrap();

        assert!(fixed_size_list_equal(&codebook, &merged_codebook));
    }

    #[test]
    fn test_pq_layout_disagreement_is_rejected() {
        let direct = ProductQuantizationMetadata {
            codebook_position: 0,
            nbits: 4,
            num_sub_vectors: 2,
            dimension: 8,
            codebook: None,
            codebook_tensor: Vec::new(),
            transposed: true,
        };
        let mut storage = direct.clone();
        storage.transposed = false;

        let error = resolve_pq_transposed(Some(&direct), Some(&storage))
            .expect_err("the two PQ metadata copies must agree");
        assert!(matches!(error, Error::Index { .. }), "{error}");
        assert!(
            error.to_string().contains("disagrees with itself"),
            "{error}"
        );

        assert!(resolve_pq_transposed(Some(&direct), Some(&direct)).unwrap());
        assert!(!resolve_pq_transposed(None, Some(&storage)).unwrap());
        assert!(!resolve_pq_transposed(None, None).unwrap());
    }

    #[test]
    fn test_rq_layout_disagreement_is_rejected() {
        let direct: RabitQuantizationMetadata =
            serde_json::from_str(r#"{"num_bits":4,"packed":true}"#).unwrap();
        let storage: RabitQuantizationMetadata =
            serde_json::from_str(r#"{"num_bits":4,"packed":false}"#).unwrap();

        let error = resolve_rq_packed(Some(&direct), Some(&storage))
            .expect_err("the two RQ metadata copies must agree");
        assert!(matches!(error, Error::Index { .. }), "{error}");
        assert!(
            error.to_string().contains("disagrees with itself"),
            "{error}"
        );

        assert!(resolve_rq_packed(Some(&direct), Some(&direct)).unwrap());
        assert!(!resolve_rq_packed(None, Some(&storage)).unwrap());
        assert!(!resolve_rq_packed(None, None).unwrap());
    }

    #[test]
    fn test_storage_metadata_requires_single_entry() {
        let dir = Path::from("index/uuid");
        let one = vec!["{}".to_string()];
        assert_eq!(single_storage_entry(&one, &dir).unwrap(), "{}");

        let two = vec![
            "{}".to_string(),
            r#"{"num_bits":4,"packed":true}"#.to_string(),
        ];
        let error = single_storage_entry(&two, &dir)
            .expect_err("the query loader consumes exactly one entry");
        assert!(matches!(error, Error::Index { .. }), "{error}");
        assert!(
            error.to_string().contains("requires exactly one"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_merge_ivf_pq_accepts_transposed_source_shard() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_pq_transposed");

        let partial0 = index_dir.clone().join("partial_0");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let lengths = vec![2_u32, 1_u32];

        let nbits = 4_u32;
        let num_sub_vectors = 2_usize;
        let dimension = 8_usize;
        let num_centroids = 1_usize << nbits;
        let num_codebook_vectors = num_centroids * num_sub_vectors;
        let total_values = num_codebook_vectors * dimension;
        let values = Float32Array::from_iter((0..total_values).map(|v| v as f32));
        let codebook = FixedSizeListArray::try_new_from_values(values, dimension as i32).unwrap();

        write_pq_partial_aux(
            &storage,
            &aux0,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths,
            0,
            DistanceType::L2,
            &codebook,
            true,
        )
        .await
        .unwrap();

        let expected = read_segment_content_digest(&storage, &partial0)
            .await
            .unwrap();
        merge_partial_vector_auxiliary_files(
            &storage,
            std::slice::from_ref(&aux0),
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap_or_else(|err| panic!("transposed PQ source shard must merge: {err:?}"));
        let actual = read_segment_content_digest(&storage, &index_dir)
            .await
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn test_merge_ivf_rq_success() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_rq");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths0 = vec![2_u32, 1_u32];
        let lengths1 = vec![1_u32, 2_u32];

        let rq_meta = RabitQuantizationMetadata {
            rotate_mat: None,
            rotate_mat_position: None,
            fast_rotation_signs: Some(vec![0xAA; 2]),
            rotation_type: RQRotationType::Fast,
            code_dim: 16,
            num_bits: 1,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };

        write_rq_partial_aux(&storage, &aux0, &rq_meta, &lengths0, 0, DistanceType::L2)
            .await
            .unwrap();
        write_rq_partial_aux(
            &storage,
            &aux1,
            &rq_meta,
            &lengths1,
            1_000,
            DistanceType::L2,
        )
        .await
        .unwrap();

        merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        assert!(storage.exists(&aux_out).await.unwrap());

        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let fh = sched
            .open_file(&aux_out, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let meta = reader.metadata();

        let ivf_idx: u32 = meta
            .file_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .unwrap()
            .parse()
            .unwrap();
        let bytes = reader.read_global_buffer(ivf_idx).await.unwrap();
        let pb_ivf: pb::Ivf = prost::Message::decode(bytes).unwrap();
        let expected_lengths: Vec<u32> = lengths0
            .iter()
            .zip(lengths1.iter())
            .map(|(a, b)| *a + *b)
            .collect();
        assert_eq!(pb_ivf.lengths, expected_lengths);

        let idx_meta_json = meta
            .file_schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .unwrap();
        let idx_meta: IndexMetaSchema = serde_json::from_str(idx_meta_json).unwrap();
        assert_eq!(idx_meta.index_type, "IVF_RQ");
        assert_eq!(idx_meta.distance_type, DistanceType::L2.to_string());

        let rq_meta_json = meta.file_schema.metadata.get(RABIT_METADATA_KEY).unwrap();
        let merged_rq_meta: RabitQuantizationMetadata = serde_json::from_str(rq_meta_json).unwrap();
        assert_eq!(merged_rq_meta.code_dim, rq_meta.code_dim);
        assert_eq!(merged_rq_meta.num_bits, rq_meta.num_bits);
        assert!(merged_rq_meta.packed);

        let mut total_rows = 0usize;
        let mut checked_code_width = false;
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                u32::MAX,
                4,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            if !checked_code_width {
                let schema = batch.schema();
                let code_field = schema.field_with_name(RABIT_CODE_COLUMN).unwrap();
                let DataType::FixedSizeList(_, code_bytes) = code_field.data_type() else {
                    panic!("RQ code field should be FixedSizeList");
                };
                assert_eq!(*code_bytes, rq_meta.binary_code_bytes() as i32);
                checked_code_width = true;
            }
            total_rows += batch.num_rows();
        }
        assert!(checked_code_width);
        let expected_total: usize = expected_lengths.iter().map(|v| *v as usize).sum();
        assert_eq!(total_rows, expected_total);
    }

    #[tokio::test]
    async fn test_merge_ivf_rq_accepts_packed_source_shard() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_rq_packed");

        let partial0 = index_dir.clone().join("partial_0");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let lengths = vec![2_u32, 1_u32];

        let rq_meta = RabitQuantizationMetadata {
            rotate_mat: None,
            rotate_mat_position: None,
            fast_rotation_signs: Some(vec![0xAA; 2]),
            rotation_type: RQRotationType::Fast,
            code_dim: 16,
            num_bits: 1,
            packed: true,
            query_estimator: RabitQueryEstimator::RawQuery,
        };

        write_rq_partial_aux(&storage, &aux0, &rq_meta, &lengths, 0, DistanceType::L2)
            .await
            .unwrap();

        let expected = read_segment_content_digest(&storage, &partial0)
            .await
            .unwrap();
        merge_partial_vector_auxiliary_files(
            &storage,
            std::slice::from_ref(&aux0),
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap_or_else(|err| panic!("packed RQ source shard must merge: {err:?}"));
        let actual = read_segment_content_digest(&storage, &index_dir)
            .await
            .unwrap();
        assert_eq!(actual, expected);
    }

    fn rq_test_rotation_matrix(offset: f32) -> FixedSizeListArray {
        let values: Vec<f32> = (0..16 * 16).map(|i| i as f32 + offset).collect();
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), 16).unwrap()
    }

    /// Independently trained segments differ only in their random rotation, which the
    /// old message did not print; the error must name the field and, for rotations,
    /// point to the shared rotation model.
    #[rstest::rstest]
    #[case::fast_rotation_signs(
        RQRotationType::Fast,
        |m: &mut RabitQuantizationMetadata| m.fast_rotation_signs = Some(vec![0x55; 2]),
        "fast_rotation_signs differ",
        true
    )]
    #[case::rotation_matrix(
        RQRotationType::Matrix,
        |m: &mut RabitQuantizationMetadata| m.rotate_mat = Some(rq_test_rotation_matrix(1.0)),
        "different rotation matrix",
        true
    )]
    #[case::num_bits(
        RQRotationType::Fast,
        |m: &mut RabitQuantizationMetadata| m.num_bits = 2,
        "num_bits 1 vs 2",
        false
    )]
    #[tokio::test]
    async fn test_merge_ivf_rq_names_mismatched_shard_metadata(
        #[case] rotation_type: RQRotationType,
        #[case] edit: fn(&mut RabitQuantizationMetadata),
        #[case] expected: &str,
        #[case] expects_rotation_hint: bool,
    ) {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_rq_mismatch");
        let first = RabitQuantizationMetadata {
            rotate_mat: (rotation_type == RQRotationType::Matrix)
                .then(|| rq_test_rotation_matrix(0.0)),
            rotate_mat_position: None,
            fast_rotation_signs: (rotation_type == RQRotationType::Fast).then(|| vec![0xAA; 2]),
            rotation_type,
            code_dim: 16,
            num_bits: 1,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let mut second = first.clone();
        edit(&mut second);

        let mut aux_paths = Vec::with_capacity(2);
        for (shard, metadata) in [&first, &second].into_iter().enumerate() {
            let aux = index_dir
                .clone()
                .join(format!("partial_{shard}"))
                .join(INDEX_AUXILIARY_FILE_NAME);
            write_rq_partial_aux(
                &storage,
                &aux,
                metadata,
                &[2, 1],
                shard as u64 * 3,
                DistanceType::L2,
            )
            .await
            .unwrap();
            aux_paths.push(aux);
        }

        let res = merge_partial_vector_auxiliary_files(
            &storage,
            &aux_paths,
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await;
        match res {
            Err(Error::Index { message, .. }) => {
                assert!(
                    message.contains("source shard 1"),
                    "unexpected message: {message}"
                );
                assert!(message.contains(expected), "unexpected message: {message}");
                assert_eq!(
                    message.contains("rabitq_model"),
                    expects_rotation_hint,
                    "unexpected message: {message}"
                );
            }
            other => panic!("expected Error::Index for mismatched RQ shards, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_merge_ivf_rq_multi_bit_preserves_split_columns() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_rq_multi_bit");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths0 = vec![2_u32, 1_u32];
        let lengths1 = vec![1_u32, 2_u32];

        let rq_meta = RabitQuantizationMetadata {
            rotate_mat: None,
            rotate_mat_position: None,
            fast_rotation_signs: Some(vec![0xAA; 2]),
            rotation_type: RQRotationType::Fast,
            code_dim: 16,
            num_bits: 4,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };

        write_rq_partial_aux(&storage, &aux0, &rq_meta, &lengths0, 0, DistanceType::L2)
            .await
            .unwrap();
        write_rq_partial_aux(
            &storage,
            &aux1,
            &rq_meta,
            &lengths1,
            1_000,
            DistanceType::L2,
        )
        .await
        .unwrap();

        merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let fh = sched
            .open_file(&aux_out, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let meta = reader.metadata();
        let rq_meta_json = meta.file_schema.metadata.get(RABIT_METADATA_KEY).unwrap();
        let merged_rq_meta: RabitQuantizationMetadata = serde_json::from_str(rq_meta_json).unwrap();
        assert_eq!(merged_rq_meta.num_bits, 4);
        assert!(merged_rq_meta.packed);

        let mut total_rows = 0usize;
        let mut checked_split_columns = false;
        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                u32::MAX,
                4,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            if !checked_split_columns {
                let schema = batch.schema();
                let ex_code_field = schema
                    .field_with_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                    .unwrap();
                let DataType::FixedSizeList(_, ex_code_bytes) = ex_code_field.data_type() else {
                    panic!("RQ ex-code field should be FixedSizeList");
                };
                // code_dim=16 padded to one 64-dim block at ex_bits=3.
                assert_eq!(*ex_code_bytes, 24);
                assert!(schema.field_with_name(ERROR_FACTORS_FIELD.name()).is_ok());
                assert!(schema.field_with_name(EX_ADD_FACTORS_COLUMN).is_ok());
                assert!(schema.field_with_name(EX_SCALE_FACTORS_COLUMN).is_ok());
                checked_split_columns = true;
            }
            total_rows += batch.num_rows();
        }
        assert!(checked_split_columns);
        let expected_total: usize = lengths0
            .iter()
            .zip(lengths1.iter())
            .map(|(a, b)| (*a + *b) as usize)
            .sum();
        assert_eq!(total_rows, expected_total);
    }

    #[tokio::test]
    async fn test_merge_ivf_pq_codebook_mismatch() {
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_pq_mismatch");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths0 = vec![2_u32, 1_u32];
        let lengths1 = vec![1_u32, 2_u32];

        // PQ parameters.
        let nbits = 4_u32;
        let num_sub_vectors = 2_usize;
        let dimension = 8_usize;

        // Base PQ codebook for shard 0.
        let num_centroids = 1_usize << nbits;
        let num_codebook_vectors = num_centroids * num_sub_vectors;
        let total_values = num_codebook_vectors * dimension;
        let values0 = Float32Array::from_iter((0..total_values).map(|v| v as f32));
        let codebook0 = FixedSizeListArray::try_new_from_values(values0, dimension as i32).unwrap();

        // Different PQ codebook for shard 1 with values shifted beyond tolerance.
        let values1 = Float32Array::from_iter((0..total_values).map(|v| v as f32 + 1.0));
        let codebook1 = FixedSizeListArray::try_new_from_values(values1, dimension as i32).unwrap();

        // Non-overlapping row id ranges across shards.
        write_pq_partial_aux(
            &storage,
            &aux0,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths0,
            0,
            DistanceType::L2,
            &codebook0,
            false,
        )
        .await
        .unwrap();

        write_pq_partial_aux(
            &storage,
            &aux1,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths1,
            1_000,
            DistanceType::L2,
            &codebook1,
            false,
        )
        .await
        .unwrap();

        let res = merge_partial_vector_auxiliary_files(
            &storage,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await;
        match res {
            Err(Error::Index { message, .. }) => {
                assert!(
                    message.contains("PQ codebook content mismatch"),
                    "unexpected message: {}",
                    message
                );
            }
            other => panic!(
                "expected Error::Index with PQ codebook content mismatch, got {:?}",
                other
            ),
        }
    }

    #[tokio::test]
    async fn test_merge_partial_order_tie_breaker() {
        // Two partial directories that map to the same (min_fragment_id, dataset_version)
        // but differ in their parent directory name. This exercises the third
        // lexicographic tie-breaker component of the sort key.
        let storage = Storage::memory();
        let index_dir = Path::from("index/uuid_tie");

        let partial_a = index_dir.clone().join("partial_1_10");
        let partial_b = index_dir.clone().join("partial_1_10b");
        let aux_a = partial_a.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux_b = partial_b.clone().join(INDEX_AUXILIARY_FILE_NAME);

        // Equal-length shards to simulate the tie scenario where per-partition
        // row counts alone cannot disambiguate ordering.
        let lengths = vec![2_u32, 2_u32];

        // PQ parameters shared by both shards.
        let nbits = 4_u32;
        let num_sub_vectors = 2_usize;
        let dimension = 8_usize;

        let num_centroids = 1_usize << nbits;
        let num_codebook_vectors = num_centroids * num_sub_vectors;
        let total_values = num_codebook_vectors * dimension;
        let values = Float32Array::from_iter((0..total_values).map(|v| v as f32));
        let codebook = FixedSizeListArray::try_new_from_values(values, dimension as i32).unwrap();

        // Shard A: base_row_id = 0.
        write_pq_partial_aux(
            &storage,
            &aux_a,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths,
            0,
            DistanceType::L2,
            &codebook,
            false,
        )
        .await
        .unwrap();

        // Shard B: base_row_id = 1_000, identical lengths and PQ metadata.
        write_pq_partial_aux(
            &storage,
            &aux_b,
            nbits,
            num_sub_vectors,
            dimension,
            &lengths,
            1_000,
            DistanceType::L2,
            &codebook,
            false,
        )
        .await
        .unwrap();

        // Merge must succeed and produce a unified auxiliary file.
        merge_partial_vector_auxiliary_files(
            &storage,
            &[aux_a.clone(), aux_b.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        assert!(storage.exists(&aux_out).await.unwrap());

        // Open merged auxiliary file and verify that the per-partition write
        // order follows the lexicographic parent-dir tiebreaker: rows from
        // `partial_1_10` (row ids starting at 0) should precede rows from
        // `partial_1_10b` (row ids starting at 1_000) for the first partition.
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let fh = sched
            .open_file(&aux_out, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();

        let mut stream = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                u32::MAX,
                4,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();

        let mut row_ids = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.unwrap();
            let arr = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for i in 0..arr.len() {
                row_ids.push(arr.value(i));
            }
        }

        // We expect two partitions with aggregated lengths [4, 4].
        assert_eq!(row_ids.len(), 8);
        let first_partition_ids = &row_ids[..4];
        assert_eq!(first_partition_ids, &[0, 1, 1_000, 1_001]);
    }

    #[tokio::test]
    async fn test_merge_ivf_pq_forced_spill_matches_in_memory() {
        let storage = Storage::memory();
        let aux_a = Path::from("index/pq_spill_test/shard_a").join(INDEX_AUXILIARY_FILE_NAME);
        let aux_b = Path::from("index/pq_spill_test/shard_b").join(INDEX_AUXILIARY_FILE_NAME);

        // 4-bit PQ (physical byte width = num_sub_vectors / 2 = 4 bytes) with skewed
        // partition 1 (120 rows across shards) and partition 2 filtered to empty.
        let nbits = 4_u32;
        let num_sub_vectors = 8_usize;
        let dimension = 16_usize;
        let num_centroids = 1_usize << nbits;
        let total_values = num_centroids * num_sub_vectors * dimension;
        let codebook = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter((0..total_values).map(|v| v as f32 * 0.1)),
            dimension as i32,
        )
        .unwrap();

        write_pq_partial_aux(
            &storage,
            &aux_a,
            nbits,
            num_sub_vectors,
            dimension,
            &[15, 70, 5],
            0,
            DistanceType::L2,
            &codebook,
            false,
        )
        .await
        .unwrap();
        write_pq_partial_aux(
            &storage,
            &aux_b,
            nbits,
            num_sub_vectors,
            dimension,
            &[10, 50, 4],
            10_000,
            DistanceType::L2,
            &codebook,
            false,
        )
        .await
        .unwrap();

        // Filter retains owned rows only: drops all rows of partition 2 (85..90 in shard_a,
        // 10060..10064 in shard_b) plus 3 rows of skewed partition 1 (20, 21, 10015).
        let keep_a = lance_select::RowAddrTreeMap::from_iter(
            (0_u64..85).filter(|id| *id != 20 && *id != 21),
        );
        let keep_b = lance_select::RowAddrTreeMap::from_iter(
            (10_000_u64..10_060).filter(|id| *id != 10_015),
        );
        let filters = vec![
            OldIndexDataFilter::RowIds(keep_a),
            OldIndexDataFilter::RowIds(keep_b),
        ];

        // 1. Reference merge: large window budget (all in-memory).
        let ref_dir = Path::from("index/pq_spill_test/out_ref");
        merge_partial_vector_auxiliary_files_with_config(
            &storage,
            &[aux_a.clone(), aux_b.clone()],
            &ref_dir,
            Some(&filters),
            crate::progress::noop_progress(),
            false,
            MergeMemoryConfig::for_memory_limit(None, 512, Some(2)),
        )
        .await
        .unwrap();

        // 2. Forced spill merge: tiny window budget forces partition 1 onto StreamDirect
        //    with multi-chunk SpillPqPartitionTransposer while partition 0 stays windowed.
        let spill_dir = Path::from("index/pq_spill_test/out_spill");
        let spill_cfg = MergeMemoryConfig {
            partition_window_size: 512,
            window_byte_budget: 600,
            chunk_target_bytes: 256,
            pq_spill_chunk_bytes: 128,
            prefetch_window_count: 1,
            max_shard_concurrency: 2,
            stream_readahead: 1,
        };
        merge_partial_vector_auxiliary_files_with_config(
            &storage,
            &[aux_a, aux_b],
            &spill_dir,
            Some(&filters),
            crate::progress::noop_progress(),
            false,
            spill_cfg,
        )
        .await
        .unwrap();

        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let open_aux = |dir: Path| {
            let sched = sched.clone();
            async move {
                let path = dir.join(INDEX_AUXILIARY_FILE_NAME);
                let fh = sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap();
                V2Reader::try_open(
                    fh,
                    None,
                    Arc::default(),
                    &lance_core::cache::LanceCache::no_cache(),
                    V2ReaderOptions::default(),
                )
                .await
                .unwrap()
            }
        };

        let ref_reader = open_aux(ref_dir).await;
        let spill_reader = open_aux(spill_dir).await;

        let ref_ivf = try_read_ivf_proto(&ref_reader).await.unwrap().unwrap();
        let spill_ivf = try_read_ivf_proto(&spill_reader).await.unwrap().unwrap();
        assert_eq!(ref_ivf.lengths, vec![25, 117, 0]);
        assert_eq!(spill_ivf.lengths, ref_ivf.lengths);

        let read_all = |reader: V2Reader| async move {
            let schema: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let batches: Vec<RecordBatch> = reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    1024,
                    1,
                    lance_encoding::decoder::FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
                .await;
            arrow::compute::concat_batches(&schema, batches.iter()).unwrap()
        };
        let ref_batch = read_all(ref_reader).await;
        let spill_batch = read_all(spill_reader).await;
        assert_eq!(spill_batch.num_rows(), ref_batch.num_rows());
        assert_eq!(
            spill_batch[ROW_ID].as_primitive::<UInt64Type>().values(),
            ref_batch[ROW_ID].as_primitive::<UInt64Type>().values()
        );
        assert_eq!(
            spill_batch[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values(),
            ref_batch[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values()
        );
    }

    #[tokio::test]
    async fn test_pq_merge_preserves_null_row_ids_in_memory_and_spill() {
        use arrow::buffer::ScalarBuffer;
        use arrow_array::builder::NullBufferBuilder;
        use arrow_schema::DataType;

        let storage = lance_io::storage::Storage::memory();
        let dim = 16usize;
        let num_sub_vectors = 4usize;
        let num_bits = 8u32;
        let nlist = 2usize;
        let centroids_f32: Vec<f32> = (0..nlist * dim).map(|i| i as f32 * 0.1).collect();
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(centroids_f32), dim as i32)
                .unwrap();
        let codebook_f32: Vec<f32> = (0..256 * dim).map(|i| (i % 97) as f32 * 0.01).collect();
        let codebook =
            FixedSizeListArray::try_new_from_values(Float32Array::from(codebook_f32), dim as i32)
                .unwrap();

        let schema = Arc::new(ArrowSchema::new(vec![
            arrow_schema::Field::new(ROW_ID, DataType::UInt64, true),
            arrow_schema::Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::UInt8, true)),
                    num_sub_vectors as i32,
                ),
                true,
            ),
        ]));

        // Single PQ shard containing null `_rowid` entries backed by raw `0` values.
        let p0_expected: Vec<Option<u64>> = vec![Some(10), None, Some(20), None, Some(30)];
        let p1_expected: Vec<Option<u64>> = (0..40)
            .map(|i| {
                if i % 5 == 0 {
                    None
                } else {
                    Some(1000 + i as u64)
                }
            })
            .collect();
        let all_expected: Vec<Option<u64>> = p0_expected
            .iter()
            .chain(p1_expected.iter())
            .copied()
            .collect();

        let shard_dir = Path::from("index/pq_null_rowid_test/shard_0");
        let shard_aux = shard_dir.join(INDEX_AUXILIARY_FILE_NAME);
        let pq_meta = ProductQuantizationMetadata {
            codebook_position: 0,
            nbits: num_bits,
            num_sub_vectors,
            dimension: dim,
            codebook: Some(codebook),
            codebook_tensor: Vec::new(),
            transposed: false,
        };
        let mut w = init_writer_for_pq(
            &storage,
            &shard_aux,
            DistanceType::L2,
            &pq_meta,
            ConcreteFileVersion::V2_1,
            &ROW_ID_FIELD,
        )
        .await
        .unwrap();

        let mut raw_ids = Vec::with_capacity(all_expected.len());
        let mut nulls = NullBufferBuilder::new(all_expected.len());
        let mut codes = Vec::with_capacity(all_expected.len() * num_sub_vectors);
        for (r, opt) in all_expected.iter().enumerate() {
            match opt {
                Some(v) => {
                    raw_ids.push(*v);
                    nulls.append_non_null();
                }
                None => {
                    raw_ids.push(0);
                    nulls.append_null();
                }
            }
            for s in 0..num_sub_vectors {
                codes.push(((r * 13 + s * 7 + 3) & 0xFF) as u8);
            }
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::new(
                    ScalarBuffer::from(raw_ids),
                    nulls.finish(),
                )),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(codes),
                        num_sub_vectors as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        w.write_batch(&batch).await.unwrap();
        let mut ivf_model = IvfStorageModel::new(centroids, None);
        ivf_model.add_partition(p0_expected.len() as u32);
        ivf_model.add_partition(p1_expected.len() as u32);
        write_unified_ivf_and_index_metadata(
            &mut w,
            &ivf_model,
            DistanceType::L2,
            SupportedIvfIndexType::IvfPq,
        )
        .await
        .unwrap();
        w.finish().await.unwrap();

        // Merge the same shard via BOTH in-memory windowed PQ merge and spill PQ merge.
        let mem_dir = Path::from("index/pq_null_rowid_test/out_mem");
        merge_partial_vector_auxiliary_files_with_config(
            &storage,
            std::slice::from_ref(&shard_aux),
            &mem_dir,
            None,
            crate::progress::noop_progress(),
            false,
            MergeMemoryConfig::for_memory_limit(None, 512, Some(2)),
        )
        .await
        .unwrap();

        let spill_dir = Path::from("index/pq_null_rowid_test/out_spill");
        let spill_cfg = MergeMemoryConfig {
            partition_window_size: 512,
            window_byte_budget: 100,
            chunk_target_bytes: 64,
            pq_spill_chunk_bytes: 32,
            prefetch_window_count: 1,
            max_shard_concurrency: 1,
            stream_readahead: 1,
        };
        merge_partial_vector_auxiliary_files_with_config(
            &storage,
            std::slice::from_ref(&shard_aux),
            &spill_dir,
            None,
            crate::progress::noop_progress(),
            false,
            spill_cfg,
        )
        .await
        .unwrap();

        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        for (label, out_dir) in [("in-memory", mem_dir), ("spill", spill_dir)] {
            let fh = sched
                .open_file(
                    &out_dir.join(INDEX_AUXILIARY_FILE_NAME),
                    &CachedFileSize::unknown(),
                )
                .await
                .unwrap();
            let reader = V2Reader::try_open(
                fh,
                None,
                Arc::default(),
                &lance_core::cache::LanceCache::no_cache(),
                V2ReaderOptions::default(),
            )
            .await
            .unwrap();
            let out_schema: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let batches: Vec<RecordBatch> = reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    1024,
                    1,
                    lance_encoding::decoder::FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
                .await;
            let merged = arrow::compute::concat_batches(&out_schema, batches.iter()).unwrap();
            let ids = merged[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(ids.len(), all_expected.len(), "{label}: merged row count");
            let expected_nulls = all_expected.iter().filter(|x| x.is_none()).count();
            assert_eq!(ids.null_count(), expected_nulls, "{label}: null count");
            for (i, exp) in all_expected.iter().enumerate() {
                match exp {
                    Some(v) => {
                        assert!(ids.is_valid(i), "{label}: row {i} must remain valid");
                        assert_eq!(ids.value(i), *v, "{label}: row {i} id mismatch");
                    }
                    None => {
                        assert!(ids.is_null(i), "{label}: row {i} must remain null");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn test_non_transformed_stream_read_params_and_flat_merge_bounded() {
        use arrow_schema::DataType;

        // 16,384-dim Float32 FLAT schema (~64 KiB/row): previously decoded 10,240 rows
        // (~640 MiB) per batch, exceeding a 384 MiB cgroup in a single decode batch.
        let wide_flat_schema = ArrowSchema::new(vec![
            arrow_schema::Field::new(ROW_ID, DataType::UInt64, true),
            arrow_schema::Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                    16_384,
                ),
                true,
            ),
        ]);
        let cfg_384m = MergeMemoryConfig::for_memory_limit(Some(384 * 1024 * 1024), 512, None);
        let (rows_384m, ra_384m) = non_transformed_stream_read_params(&wide_flat_schema, cfg_384m);
        assert_eq!(ra_384m, 1);
        assert!((1..=100).contains(&rows_384m), "rows_384m={rows_384m}");
        assert!(
            (rows_384m as usize) * estimate_schema_row_bytes(&wide_flat_schema)
                <= cfg_384m.chunk_target_bytes
        );

        let cfg_uncapped = MergeMemoryConfig::for_memory_limit(None, 512, None);
        let (rows_uncapped, ra_uncapped) =
            non_transformed_stream_read_params(&wide_flat_schema, cfg_uncapped);
        assert_eq!(ra_uncapped, 2);
        assert!(
            (1..=130).contains(&rows_uncapped),
            "rows_uncapped={rows_uncapped}"
        );

        // Narrow 256-dim UInt8 SQ keeps full MERGE_READ_BATCH_ROWS.
        let narrow_sq_schema = ArrowSchema::new(vec![
            arrow_schema::Field::new(ROW_ID, DataType::UInt64, true),
            arrow_schema::Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::UInt8, true)),
                    256,
                ),
                true,
            ),
        ]);
        let (rows_sq, _) = non_transformed_stream_read_params(&narrow_sq_schema, cfg_384m);
        assert_eq!(rows_sq, MERGE_READ_BATCH_ROWS);

        // End-to-end FLAT merge across unfiltered and filtered paths with tight byte budget
        // (exercising both local streaming and large-partition read-ahead fallback).
        let storage = lance_io::storage::Storage::memory();
        let dim = 256usize;
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; 2 * dim]),
            dim as i32,
        )
        .unwrap();
        let flat_schema = Arc::new(ArrowSchema::new(vec![
            arrow_schema::Field::new(ROW_ID, DataType::UInt64, true),
            arrow_schema::Field::new(
                crate::vector::flat::storage::FLAT_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));
        let shard_aux = Path::from("index/flat_bounded_test/shard_0/auxiliary.idx");
        let mut w = init_writer_for_flat(
            &storage,
            &shard_aux,
            dim,
            &arrow_schema::DataType::Float32,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
            &ROW_ID_FIELD,
        )
        .await
        .unwrap();
        let n_rows = 30usize;
        let ids: Vec<u64> = (0..n_rows as u64).collect();
        let vecs: Vec<f32> = (0..n_rows * dim).map(|i| (i % 19) as f32).collect();
        let batch = RecordBatch::try_new(
            flat_schema,
            vec![
                Arc::new(UInt64Array::from(ids)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(vecs), dim as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        w.write_batch(&batch).await.unwrap();
        let mut ivf_model = IvfStorageModel::new(centroids, None);
        ivf_model.add_partition(25);
        ivf_model.add_partition(5);
        write_unified_ivf_and_index_metadata(
            &mut w,
            &ivf_model,
            DistanceType::L2,
            SupportedIvfIndexType::IvfFlat,
        )
        .await
        .unwrap();
        w.finish().await.unwrap();

        let tight_cfg = MergeMemoryConfig {
            partition_window_size: 512,
            window_byte_budget: 4 * 1024,
            chunk_target_bytes: 4 * 1024,
            pq_spill_chunk_bytes: 4 * 1024,
            prefetch_window_count: 1,
            max_shard_concurrency: 1,
            stream_readahead: 1,
        };
        let keep = lance_select::RowAddrTreeMap::from_iter((0u64..30).filter(|id| id % 2 == 0));
        let filters = vec![OldIndexDataFilter::RowIds(keep)];

        for (label, allow_ra, row_filters, expected_len) in [
            ("unfiltered_local", false, None, 30usize),
            (
                "filtered_readahead",
                true,
                Some(filters.as_slice()),
                15usize,
            ),
        ] {
            let out_dir = Path::from(format!("index/flat_bounded_test/out_{label}"));
            merge_partial_vector_auxiliary_files_with_config(
                &storage,
                std::slice::from_ref(&shard_aux),
                &out_dir,
                row_filters,
                crate::progress::noop_progress(),
                allow_ra,
                tight_cfg,
            )
            .await
            .unwrap();
            let sched = ScanScheduler::new(
                Arc::new(storage.clone()),
                SchedulerConfig::max_bandwidth(&storage),
            );
            let fh = sched
                .open_file(
                    &out_dir.join(INDEX_AUXILIARY_FILE_NAME),
                    &CachedFileSize::unknown(),
                )
                .await
                .unwrap();
            let reader = V2Reader::try_open(
                fh,
                None,
                Arc::default(),
                &lance_core::cache::LanceCache::no_cache(),
                V2ReaderOptions::default(),
            )
            .await
            .unwrap();
            let ivf = try_read_ivf_proto(&reader).await.unwrap().unwrap();
            assert_eq!(
                ivf.lengths.iter().map(|&x| x as usize).sum::<usize>(),
                expected_len,
                "{label}: merged row count"
            );
        }
    }

    #[tokio::test]
    async fn test_write_partition_rows_and_filtered_multi_subrange_parity() {
        use futures::TryStreamExt;
        let storage = lance_io::storage::Storage::memory();
        let dim = 8usize;
        let num_rows = 30usize;
        let row_ids: Vec<u64> = (0..num_rows as u64).map(|i| (i % 3) << 32 | i).collect();
        let vectors: Vec<f32> = (0..num_rows * dim).map(|i| (i as f32) * 0.25).collect();
        let fsl = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vectors.clone()),
            dim as i32,
        )
        .unwrap();
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ROW_ID_FIELD.clone(),
            Field::new(
                crate::vector::flat::storage::FLAT_COLUMN,
                fsl.data_type().clone(),
                true,
            ),
        ]));
        let src_batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(UInt64Array::from(row_ids.clone())), Arc::new(fsl)],
        )
        .unwrap();

        let src_path = Path::from("index/subrange_parity_test/src/auxiliary.idx");
        let mut src_w = init_writer_for_flat(
            &storage,
            &src_path,
            dim,
            &DataType::Float32,
            DistanceType::L2,
            ConcreteFileVersion::V2_3,
            &ROW_ID_FIELD,
        )
        .await
        .unwrap();
        src_w.write_batch(&src_batch).await.unwrap();
        src_w.finish().await.unwrap();

        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let src_reader = V2Reader::try_open(
            sched
                .open_file(&src_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();

        // Unfiltered multi-subrange parity with non-divisible subrange=7 across 30 rows.
        let out_unfiltered = Path::from("index/subrange_parity_test/unfiltered/auxiliary.idx");
        let mut w_unfiltered = init_writer_for_flat(
            &storage,
            &out_unfiltered,
            dim,
            &DataType::Float32,
            DistanceType::L2,
            ConcreteFileVersion::V2_3,
            &ROW_ID_FIELD,
        )
        .await
        .unwrap();
        write_partition_rows_with_subrange(&src_reader, &mut w_unfiltered, 0..num_rows, 4, 1, 7)
            .await
            .unwrap();
        w_unfiltered.finish().await.unwrap();

        let r_unfiltered = V2Reader::try_open(
            sched
                .open_file(&out_unfiltered, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = r_unfiltered
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let merged = arrow::compute::concat_batches(&arrow_schema, &batches).unwrap();
        assert_eq!(
            merged
                .column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec(),
            row_ids
        );
        assert_eq!(
            merged
                .column(1)
                .as_fixed_size_list()
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .to_vec(),
            vectors
        );

        // Filtered multi-subrange parity (retaining only fragment 0 and 2 rows) across subrange=7.
        let mut to_keep = roaring::RoaringBitmap::new();
        to_keep.insert(0);
        to_keep.insert(2);
        let filter = OldIndexDataFilter::Fragments {
            to_keep,
            to_remove: roaring::RoaringBitmap::new(),
        };
        let out_filtered = Path::from("index/subrange_parity_test/filtered/auxiliary.idx");
        let mut w_filtered = init_writer_for_flat(
            &storage,
            &out_filtered,
            dim,
            &DataType::Float32,
            DistanceType::L2,
            ConcreteFileVersion::V2_3,
            &ROW_ID_FIELD,
        )
        .await
        .unwrap();
        let written = write_filtered_partition_rows_with_subrange(
            &src_reader,
            &mut w_filtered,
            0..num_rows,
            &filter,
            4,
            1,
            7,
        )
        .await
        .unwrap();
        w_filtered.finish().await.unwrap();

        let expected_indices: Vec<usize> = (0..num_rows).filter(|i| i % 3 != 1).collect();
        assert_eq!(written, expected_indices.len());
        let r_filtered = V2Reader::try_open(
            sched
                .open_file(&out_filtered, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &lance_core::cache::LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = r_filtered
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let merged = arrow::compute::concat_batches(&arrow_schema, &batches).unwrap();
        let expected_ids: Vec<u64> = expected_indices.iter().map(|&i| row_ids[i]).collect();
        let expected_vecs: Vec<f32> = expected_indices
            .iter()
            .flat_map(|&i| vectors[i * dim..(i + 1) * dim].iter().copied())
            .collect();
        assert_eq!(
            merged
                .column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec(),
            expected_ids
        );
        assert_eq!(
            merged
                .column(1)
                .as_fixed_size_list()
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .to_vec(),
            expected_vecs
        );
    }

    /// Gate-1 sharpest failure test: merge multi-shard already-transposed (`transposed=true`)
    /// PQ auxiliary files whose largest partition exceeds `pq_spill_chunk_bytes`, with
    /// noncontiguous row ownership filtering, then validate BOTH source and merged output
    /// digests through bounded SpillStore inverse-transpose (plus DiskCapExceeded + cleanup).
    #[tokio::test]
    async fn test_merge_oversized_transposed_pq_and_coordinator_digest_spill() {
        let storage = Storage::memory();
        let shard_a_dir = Path::from("index/pq_transposed_spill_test/shard_a");
        let shard_b_dir = Path::from("index/pq_transposed_spill_test/shard_b");
        let aux_a = shard_a_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux_b = shard_b_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let nbits = 8_u32;
        let num_sub_vectors = 8_usize;
        let dimension = 16_usize;
        let num_centroids = 1_usize << nbits;
        let total_values = num_centroids * num_sub_vectors * dimension;
        let codebook = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter((0..total_values).map(|v| (v % 97) as f32 * 0.1)),
            dimension as i32,
        )
        .unwrap();

        // Write ALREADY-TRANSPOSED (`transposed=true`) shards with skewed partition 1.
        write_pq_partial_aux(
            &storage,
            &aux_a,
            nbits,
            num_sub_vectors,
            dimension,
            &[13, 95, 7],
            0,
            DistanceType::L2,
            &codebook,
            true,
        )
        .await
        .unwrap();
        write_pq_partial_aux(
            &storage,
            &aux_b,
            nbits,
            num_sub_vectors,
            dimension,
            &[11, 83, 6],
            10_000,
            DistanceType::L2,
            &codebook,
            true,
        )
        .await
        .unwrap();

        // Ownership filter removes noncontiguous rows across partition 1 and all of partition 2.
        let keep_a = lance_select::RowAddrTreeMap::from_iter(
            (0_u64..108).filter(|id| id % 5 != 2 && !(40..55).contains(id)),
        );
        let keep_b = lance_select::RowAddrTreeMap::from_iter(
            (10_000_u64..10_094).filter(|id| id % 4 != 1 && !(10_030..10_045).contains(id)),
        );
        let filters = vec![
            OldIndexDataFilter::RowIds(keep_a),
            OldIndexDataFilter::RowIds(keep_b),
        ];

        // 1) In-memory reference merge (large window budget).
        let ref_dir = Path::from("index/pq_transposed_spill_test/out_ref");
        merge_partial_vector_auxiliary_files_with_config(
            &storage,
            &[aux_a.clone(), aux_b.clone()],
            &ref_dir,
            Some(&filters),
            crate::progress::noop_progress(),
            false,
            MergeMemoryConfig::for_memory_limit(None, 512, Some(2)),
        )
        .await
        .unwrap();

        // 2) Forced StreamDirect + bounded untranspose/re-transpose spill merge via tracked SpillStore.
        let spill_dir = Path::from("index/pq_transposed_spill_test/out_spill");
        let worker_store = Arc::new(LocalSpillStore::new().unwrap());
        let worker_metrics = worker_store.metrics();
        let spill_cfg = MergeMemoryConfig {
            partition_window_size: 512,
            window_byte_budget: 300,
            chunk_target_bytes: 256,
            pq_spill_chunk_bytes: 128,
            prefetch_window_count: 1,
            max_shard_concurrency: 2,
            stream_readahead: 1,
        };
        merge_partial_vector_auxiliary_files_with_config_and_spill_store(
            &storage,
            &[aux_a.clone(), aux_b.clone()],
            &spill_dir,
            Some(&filters),
            crate::progress::noop_progress(),
            false,
            spill_cfg,
            Some(worker_store),
        )
        .await
        .unwrap();

        let worker_usage = worker_metrics.snapshot();
        assert!(
            worker_usage.files_created >= 4,
            "expected untranspose + transpose spills on worker: {worker_usage:?}"
        );
        assert_eq!(worker_usage.live_files, 0, "{worker_usage:?}");
        assert_eq!(worker_usage.charged_bytes, 0, "{worker_usage:?}");

        // Compare decoded PQ bytes, row IDs, validity, and partition lengths against in-memory oracle.
        let sched = ScanScheduler::new(
            Arc::new(storage.clone()),
            SchedulerConfig::max_bandwidth(&storage),
        );
        let open_aux = |dir: Path| {
            let sched = sched.clone();
            async move {
                let path = dir.join(INDEX_AUXILIARY_FILE_NAME);
                let fh = sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap();
                V2Reader::try_open(
                    fh,
                    None,
                    Arc::default(),
                    &lance_core::cache::LanceCache::no_cache(),
                    V2ReaderOptions::default(),
                )
                .await
                .unwrap()
            }
        };
        let ref_reader = open_aux(ref_dir).await;
        let spill_reader = open_aux(spill_dir.clone()).await;
        assert_eq!(
            try_read_ivf_proto(&spill_reader)
                .await
                .unwrap()
                .unwrap()
                .lengths,
            try_read_ivf_proto(&ref_reader)
                .await
                .unwrap()
                .unwrap()
                .lengths
        );
        let read_all = |reader: V2Reader| async move {
            let schema: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let batches: Vec<RecordBatch> = reader
                .read_stream(
                    lance_io::ReadBatchParams::RangeFull,
                    1024,
                    1,
                    lance_encoding::decoder::FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
                .await;
            arrow::compute::concat_batches(&schema, batches.iter()).unwrap()
        };
        let ref_batch = read_all(ref_reader).await;
        let spill_batch = read_all(spill_reader).await;
        assert_eq!(spill_batch.num_rows(), ref_batch.num_rows());
        assert_eq!(
            spill_batch[ROW_ID].as_primitive::<UInt64Type>().values(),
            ref_batch[ROW_ID].as_primitive::<UInt64Type>().values()
        );
        assert_eq!(
            spill_batch[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values(),
            ref_batch[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values()
        );

        // 3) Coordinator digest validation with small pq_spill_chunk_bytes forces SpillStore
        //    inverse-transpose on BOTH source shards (filtered) and merged output (unfiltered).
        let coord_store = Arc::new(LocalSpillStore::new().unwrap());
        let coord_metrics = coord_store.metrics();
        let out_digest_spilled = read_segment_content_digest_inner(
            &storage,
            &spill_dir,
            None,
            Some(coord_store.clone()),
            128,
        )
        .await
        .unwrap();
        let out_digest_in_mem =
            read_segment_content_digest_inner(&storage, &spill_dir, None, None, 1024 * 1024)
                .await
                .unwrap();
        assert_eq!(out_digest_spilled, out_digest_in_mem);

        let mut src_digest = SegmentContentDigest::default();
        for (dir, filter) in [(&shard_a_dir, &filters[0]), (&shard_b_dir, &filters[1])] {
            let shard_digest = read_segment_content_digest_inner(
                &storage,
                dir,
                Some(filter),
                Some(coord_store.clone()),
                128,
            )
            .await
            .unwrap();
            src_digest.merge(&shard_digest);
        }
        assert_eq!(src_digest, out_digest_spilled);
        let coord_usage = coord_metrics.snapshot();
        assert!(
            coord_usage.files_created >= 4,
            "expected coordinator digest spill activation: {coord_usage:?}"
        );
        assert_eq!(coord_usage.live_files, 0, "{coord_usage:?}");
        assert_eq!(coord_usage.charged_bytes, 0, "{coord_usage:?}");

        // 4) DiskCapExceeded propagates cleanly on both worker merge and coordinator digest.
        let capped_worker = Arc::new(LocalSpillStore::with_cap(0).unwrap());
        let err = merge_partial_vector_auxiliary_files_with_config_and_spill_store(
            &storage,
            &[aux_a.clone(), aux_b.clone()],
            &Path::from("index/pq_transposed_spill_test/out_cap"),
            Some(&filters),
            crate::progress::noop_progress(),
            false,
            spill_cfg,
            Some(capped_worker.clone()),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }),
            "expected DiskCapExceeded from worker merge, got: {err:?}"
        );
        assert_eq!(capped_worker.metrics().snapshot().live_files, 0);

        let capped_coord = Arc::new(LocalSpillStore::with_cap(0).unwrap());
        let err = read_segment_content_digest_inner(
            &storage,
            &spill_dir,
            None,
            Some(capped_coord.clone()),
            128,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }),
            "expected DiskCapExceeded from coordinator digest, got: {err:?}"
        );
        assert_eq!(capped_coord.metrics().snapshot().live_files, 0);
    }
}
