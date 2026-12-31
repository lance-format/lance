// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::scalar::RowAddrTranslator;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::{collections::HashMap, pin::Pin};

use arrow::array::AsArray as _;
use arrow::compute::sort_to_indices;
use arrow::datatypes::{self};
use arrow::datatypes::{Float16Type, Float64Type, UInt8Type, UInt64Type};
use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, FixedSizeListArray, PrimitiveArray,
    RecordBatch, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields};
use datafusion::execution::memory_pool::MemoryPool;
use futures::{FutureExt, stream, stream::BoxStream};
use futures::{
    Stream,
    prelude::stream::{StreamExt, TryStreamExt},
};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::datatypes::Schema;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, ROW_ADDR_FIELD, ROW_ID_FIELD, Result};
use lance_core::{ROW_ADDR, ROW_ID};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;
use lance_file::writer::FileWriterOptions;
use lance_index::frag_reuse::{CompactFragReuseIndex, CompactFragReuseIndexHandle};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::progress::{IndexBuildProgress, NoopIndexBuildProgress};
use lance_index::scalar::RowIdRemapper;
use lance_index::vector::bq::storage::{RABIT_CODE_COLUMN, unpack_codes};
use lance_index::vector::hnsw::HNSW;
use lance_index::vector::hnsw::merge::{
    DeltaMergeStrategy, PartitionGraph, choose_merge_strategy_for_rows, merge_deltas_with,
};
use lance_index::vector::hnsw::remap::{remap_graph_batch, remap_graph_repair};
use lance_index::vector::kmeans::KMeansParams;
use lance_index::vector::pq::storage::transpose;
use lance_index::vector::quantizer::{
    QuantizationMetadata, QuantizationType, QuantizerBuildParams,
};
use lance_index::vector::quantizer::{QuantizerMetadata, QuantizerStorage};
use lance_index::vector::segment_ef::SegmentRows;
use lance_index::vector::shared::{SupportedIvfIndexType, write_unified_ivf_and_index_metadata};
use lance_index::vector::storage::STORAGE_METADATA_KEY;
use lance_index::vector::storage::identity_column_for_version;
use lance_index::vector::transform::Flatten;
use lance_index::vector::v3::shuffler::memory::{
    BoundedReadBudget, MemoryPoolBroker, MemoryPoolLease, default_vector_build_memory_pool,
    vector_memory_pool_spill_metrics,
};
use lance_index::vector::v3::shuffler::{
    DEFAULT_PARTITION_WINDOW_BYTES, EmptyReader, IvfShufflerReader,
};
use lance_index::vector::v3::subindex::SubIndexType;
use lance_index::vector::{LOSS_METADATA_KEY, PART_ID_COLUMN, PQ_CODE_COLUMN, VectorIndex};
use lance_index::vector::{PART_ID_FIELD, ivf::IvfTransformer, ivf::storage::IvfModel};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, pb,
    vector::{
        DISTANCE_TYPE_KEY,
        ivf::{IvfBuildParams, storage::IVF_METADATA_KEY},
        quantizer::Quantization,
        storage::{StorageBuilder, VectorStore},
        transform::Transformer,
        v3::{
            shuffler::{ShuffleReader, Shuffler},
            subindex::IvfSubIndex,
        },
    },
};
use lance_index::{
    INDEX_METADATA_SCHEMA_KEY, IndexMetadata, IndexType, MAX_PARTITION_SIZE_FACTOR,
    MIN_PARTITION_SIZE_PERCENT, VECTOR_ROW_ADDR_DOMAIN_VERSION, scalar::OldIndexDataFilter,
};
use lance_io::local::to_local_path;
use lance_io::spill::SpillStore;
use lance_io::storage::Path;
use lance_io::stream::{BatchStream, RecordBatchStream};
use lance_io::{storage::Storage, stream::RecordBatchStreamAdapter};
use lance_linalg::distance::{DistanceType, Dot, L2, Normalize};
use lance_linalg::kernels::normalize_fsl;
use lance_table::format::IndexFile;
use log::info;
use prost::Message;
use roaring::{RoaringBitmap, RoaringTreemap};
use tokio::sync::{OnceCell, OwnedSemaphorePermit, Semaphore, SemaphorePermit};
use tracing::{Level, instrument, span};

use crate::Dataset;
use crate::dataset::index::dataset_format_version;
use crate::dataset::{ProjectionRequest, TakeBuilder};
use crate::index::append::build_old_data_filter;
use crate::index::vector::bounded_partition_stream::{
    BoundedPartitionStream, Budgeted, OrderedPartitionResults, PoolFallback, SharedDecodedBudget,
    WeightedJob,
};
use crate::index::vector::utils::{
    estimate_multivector_vectors_per_row, infer_vector_dim, multivector_row_bytes,
};

use super::v2::IVFIndex;
use super::{
    fresh_vector_build_address_domain, has_unowned_fragment_rows,
    ivf::load_precomputed_partitions_if_available,
    partition_artifact::PartitionArtifactShuffleReader,
    remap_for_owned_fragments, resolve_shared_remap,
    utils::{self, get_vector_type},
};

// the number of partitions to evaluate for reassigning
const REASSIGN_RANGE: usize = 64;

pub(in crate::index::vector) mod input;
mod ivf_update;
pub(crate) mod memory_pool;
pub(in crate::index) mod pipeline;
mod streaming;

/// Training vectors sampled per centroid when a partition is split.
const SPLIT_SAMPLE_RATE: usize = 256;
/// Upper bound on the number of partitions one oversized partition is split into
/// in a single optimize pass; anything still oversized waits for the next pass.
const MAX_SPLIT_WAYS: usize = 1024;
/// Approximate decoded vector bytes per fetch and processing batch. Oversized
/// multivector rows are fetched whole, then split before assignment.
pub(in crate::index) const RAW_VECTOR_FETCH_BYTES: usize = 32 * 1024 * 1024;
/// Fetches of `RAW_VECTOR_FETCH_BYTES` in flight while re-reading a
/// fixed-size vector column.
const RAW_VECTOR_FETCHES_IN_FLIGHT: usize = 2;
/// Single-row fetches in flight while re-reading a multivector column, whose
/// row sizes are unknown until read.
const MULTIVECTOR_FETCHES_IN_FLIGHT: usize = 4;
/// Vectors a join routes and quantizes at a time before handing them to the
/// shuffler, whatever the fetched rows expanded to.
const JOIN_VECTORS_PER_BATCH: usize = 1024;

/// Limit concurrent raw split shuffles in a small process cgroup. A cancelled
/// shuffle can still have a transform running on a Tokio worker.
static CONSTRAINED_SPLIT_SHUFFLE: Semaphore = Semaphore::const_new(1);

/// Limit concurrent IVF model-update scans (`update_ivf`) in tight (`<= 2 GiB`)
/// containers so multiple concurrent `optimize_indices` jobs do not multiply
/// peak planning RAM simultaneously before windowed shuffle starts.
static CONSTRAINED_OPTIMIZE_UPDATE: std::sync::LazyLock<Arc<Semaphore>> =
    std::sync::LazyLock::new(|| Arc::new(Semaphore::new(1)));

/// Limit concurrent split/windowed shuffles inside exact `2 GiB` containers to
/// 2 so multi-job spill-store concurrency still overlaps while bounding RAM.
static BOUNDED_2G_SPLIT_SHUFFLE: Semaphore = Semaphore::const_new(2);

/// Cap raw-vector scan/fetch batches in tight (`<= 2 GiB`) containers to 2 MiB
/// so multi-worker S3/file scans on GNU/Linux do not ratchet glibc's dynamic
/// `mmap_threshold` and retain large per-thread non-main arenas.
pub(in crate::index) const MAX_BOUNDED_VECTOR_SCAN_BATCH_BYTES: usize = 2 * 1024 * 1024;

pub(in crate::index) fn constrained_vector_batch_bytes_for_limit(
    memory_limit: Option<u64>,
) -> Option<usize> {
    let limit = lance_core::memory::constrained_cgroup_limit_bytes(memory_limit)?;
    // Leave room for decoding, transform copies, cached pages and the
    // allocator. Keep the normal pipeline on workers with at least 2 GiB.
    Some((limit / 64).clamp(1, RAW_VECTOR_FETCH_BYTES as u64) as usize)
}

pub(in crate::index) fn constrained_vector_batch_bytes() -> Option<usize> {
    constrained_vector_batch_bytes_for_limit(lance_core::memory::cgroup_memory_limit_bytes())
}

/// Raw-vector scan/fetch batch budget for tight containers (`<= 2 GiB`).
/// Extends [`constrained_vector_batch_bytes`] (`< 2 GiB`) to include exact
/// `2 GiB` containers so high-vCPU hosts inside a `2 GiB` cgroup do not launch
/// dozens of parallel 32 MiB scan readaheads and transform tasks concurrently.
/// Returns `None` above `2 GiB` (zero impact on ample-memory hosts).
pub(in crate::index) fn bounded_vector_scan_batch_bytes() -> Option<usize> {
    let limit = effective_memory_limit_bytes()?;
    if limit <= 2 * 1024 * 1024 * 1024 {
        Some((limit / 64).clamp(1, MAX_BOUNDED_VECTOR_SCAN_BATCH_BYTES as u64) as usize)
    } else {
        None
    }
}

/// Cap `TwoFileShuffler` flush batch accumulation under tight (`<= 2 GiB`)
/// containers so sort/flush working buffers stay bounded alongside OS/allocator
/// overhead. Respects an explicit `LANCE_SHUFFLE_BATCH_BYTES` override and
/// returns `None` above `2 GiB` (zero impact on ample-memory hosts).
pub(in crate::index) fn constrained_shuffle_batch_bytes() -> Option<usize> {
    if std::env::var_os("LANCE_SHUFFLE_BATCH_BYTES").is_some() {
        return None;
    }
    let limit = effective_memory_limit_bytes()?;
    if limit <= 2 * 1024 * 1024 * 1024 {
        Some(((limit / 32) as usize).clamp(16 * 1024 * 1024, 48 * 1024 * 1024))
    } else {
        None
    }
}

#[cfg(test)]
pub(in crate::index) fn effective_memory_limit_bytes_from(
    cgroup_limit: Option<u64>,
    host_total: Option<u64>,
) -> Option<u64> {
    lance_index::vector::v3::shuffler::memory::effective_memory_limit_bytes_from(
        cgroup_limit,
        host_total,
    )
}

/// Tightest finite memory ceiling for this process: the cgroup limit when set,
/// bounded by (or falling back to) Linux host `MemTotal` when uncapped.
pub(in crate::index) fn effective_memory_limit_bytes() -> Option<u64> {
    lance_index::vector::v3::shuffler::memory::effective_memory_limit_bytes()
}

const MIN_SPLIT_SAMPLE_BYTES: usize = 4 * 1024 * 1024;

pub(in crate::index) fn constrained_split_sample_bytes_for_limit(
    memory_limit: Option<u64>,
) -> Option<usize> {
    let limit = memory_limit?;
    let batch_bytes =
        constrained_vector_batch_bytes_for_limit(Some(limit)).unwrap_or(MIN_SPLIT_SAMPLE_BYTES);
    Some(((limit / 16) as usize).max(batch_bytes))
}

pub(in crate::index) fn constrained_split_sample_bytes() -> Option<usize> {
    constrained_split_sample_bytes_for_limit(effective_memory_limit_bytes())
}

/// Apply cgroup-aware scan bounds before decoding any vector fragment when the
/// process runs under a small (< 2 GiB) memory limit.
pub(in crate::index) fn configure_constrained_vector_scan(
    scanner: &mut crate::dataset::scanner::Scanner,
    dataset: &Dataset,
    column: &str,
    batch_bytes: usize,
) -> Result<()> {
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    let is_multivector = matches!(vector_type, datatypes::DataType::List(_));
    let batch_rows = if is_multivector {
        // Multivector row widths are unknown until read: decode one row at a
        // time so we never materialize a 64-row sample or multi-row buffer.
        1
    } else {
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
        let arrow_field = Field::from(field);
        let dimension = utils::get_vector_dim(dataset.schema(), column)?;
        let row_bytes = dimension
            .saturating_mul(vector_field_element_width(&arrow_field))
            .saturating_add(size_of::<u64>());
        (batch_bytes / row_bytes.max(1)).max(1)
    };
    scanner
        .batch_size(batch_rows)
        .batch_readahead(1)
        .fragment_readahead(1)
        .io_buffer_size(batch_bytes as u64);
    Ok(())
}

fn constrained_vector_scan_bytes(
    cgroup_memory_limit: Option<u64>,
    pool_memory_limit: Option<u64>,
    include_exact_2gib_cgroup: bool,
) -> Option<usize> {
    let cgroup_batch_bytes = if include_exact_2gib_cgroup {
        cgroup_memory_limit
            .filter(|&limit| limit <= 2 * 1024 * 1024 * 1024)
            .map(|limit| (limit / 64).clamp(1, MAX_BOUNDED_VECTOR_SCAN_BATCH_BYTES as u64) as usize)
    } else {
        constrained_vector_batch_bytes_for_limit(cgroup_memory_limit)
    };
    let pool_batch_bytes = lance_core::memory::constrained_cgroup_limit_bytes(pool_memory_limit)
        .map(|limit| (limit / 8).clamp(1, RAW_VECTOR_FETCH_BYTES as u64) as usize);
    match (cgroup_batch_bytes, pool_batch_bytes) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

async fn configure_vector_fragment_scan_inner(
    scanner: &mut crate::dataset::scanner::Scanner,
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
    constrained_bytes: Option<usize>,
    multivector_tuning: Option<&tokio::sync::OnceCell<(usize, usize)>>,
) -> Result<()> {
    if let Some(batch_bytes) = constrained_bytes {
        return configure_constrained_vector_scan(scanner, dataset, column, batch_bytes);
    }
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    if matches!(vector_type, datatypes::DataType::List(_)) {
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
        let vector_bytes = multivector_row_bytes(&field.data_type(), 1)?;
        let compute_tuning = || async {
            let num_rows = match fragment_filter {
                Some(ids) => dataset.count_rows_in_existing_fragments(ids).await?,
                None => dataset.count_rows(None).await?,
            };
            let vectors_per_row = Box::pin(estimate_multivector_vectors_per_row(
                dataset,
                column,
                num_rows,
                fragment_filter,
            ))
            .await?;
            Ok::<_, Error>(multivector_scan_shape(
                vectors_per_row.saturating_mul(vector_bytes),
                get_num_compute_intensive_cpus(),
            ))
        };
        let (batch_size, readahead) = match multivector_tuning {
            Some(cell) => *cell.get_or_try_init(compute_tuning).await?,
            None => compute_tuning().await?,
        };
        scanner.batch_size(batch_size).batch_readahead(readahead);
    }
    Ok(())
}

/// Memory and multivector tuning parameters for [`open_bounded_vector_scan_stream_with_tuning`].
pub(super) struct BoundedVectorScanTuning<'a> {
    pub(super) fragment_filter: Option<&'a [u32]>,
    pub(super) cgroup_memory_limit: Option<u64>,
    pub(super) pool_memory_limit: Option<u64>,
    pub(super) include_exact_2gib_cgroup: bool,
    pub(super) multivector_tuning: Option<&'a tokio::sync::OnceCell<(usize, usize)>>,
}

/// Configure `scanner` with memory-aware scan bounds and open a
/// [`RecordBatchStream`] whose identity column is normalized to `_rowid` and
/// whose oversized multivector rows are sliced to stay within the active
/// vector byte budget (shared across both vector index building and
/// fragment append / consolidation verification scans).
pub(super) async fn open_bounded_vector_scan_stream_with_tuning(
    scanner: &mut crate::dataset::scanner::Scanner,
    dataset: &Dataset,
    column: &str,
    tuning: BoundedVectorScanTuning<'_>,
) -> Result<impl RecordBatchStream + Unpin + 'static + use<>> {
    let constrained_bytes = constrained_vector_scan_bytes(
        tuning.cgroup_memory_limit,
        tuning.pool_memory_limit,
        tuning.include_exact_2gib_cgroup,
    );
    configure_vector_fragment_scan_inner(
        scanner,
        dataset,
        column,
        tuning.fragment_filter,
        constrained_bytes,
        tuning.multivector_tuning,
    )
    .await?;
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    let is_multivector = matches!(vector_type, datatypes::DataType::List(_));
    let stream = rename_identity_column_to_row_id(scanner.try_into_stream().await?);
    let schema = stream.schema();
    if is_multivector {
        // A scan batch stays near the vector byte budget however many
        // vectors a row holds, and a row over that is sliced, so the
        // read-ahead and each transform are bounded in bytes.
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
        let vector_bytes = multivector_row_bytes(&field.data_type(), 1)?;
        let budget = constrained_bytes.unwrap_or(RAW_VECTOR_FETCH_BYTES);
        let max_vectors = (budget / vector_bytes).max(1);
        let column = column.to_owned();
        let slices = stream
            .map(move |batch| {
                split_multivector_rows(&batch?, &column, max_vectors)
                    .map(|slices| stream::iter(slices.into_iter().map(Ok)))
            })
            .try_flatten();
        return Ok(RecordBatchStreamAdapter::new(schema, slices.boxed()));
    }
    Ok(RecordBatchStreamAdapter::new(schema, stream.boxed()))
}

/// Configure `scanner` with memory-aware scan bounds and open a
/// [`RecordBatchStream`] whose identity column is normalized to `_rowid` and
/// whose oversized multivector rows are sliced to stay within the active
/// vector byte budget (shared across both vector index building and
/// fragment append / consolidation verification scans).
pub(in crate::index) async fn open_bounded_vector_scan_stream_with_limits(
    scanner: &mut crate::dataset::scanner::Scanner,
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
    cgroup_memory_limit: Option<u64>,
    pool_memory_limit: Option<u64>,
) -> Result<impl RecordBatchStream + Unpin + 'static + use<>> {
    open_bounded_vector_scan_stream_with_tuning(
        scanner,
        dataset,
        column,
        BoundedVectorScanTuning {
            fragment_filter,
            cgroup_memory_limit,
            pool_memory_limit,
            include_exact_2gib_cgroup: false,
            multivector_tuning: None,
        },
    )
    .await
}

pub(in crate::index) async fn open_bounded_vector_scan_stream(
    scanner: &mut crate::dataset::scanner::Scanner,
    dataset: &Dataset,
    column: &str,
    fragment_filter: Option<&[u32]>,
) -> Result<impl RecordBatchStream + Unpin + 'static + use<>> {
    open_bounded_vector_scan_stream_with_limits(
        scanner,
        dataset,
        column,
        fragment_filter,
        lance_core::memory::cgroup_memory_limit_bytes(),
        None,
    )
    .await
}

/// Return freed glibc arena pages to the OS when running under a tight memory
/// limit (`<= 4 GiB`). On high-vCPU GNU/Linux hosts inside 1.5–2 GiB cgroups,
/// glibc's per-thread arenas and dynamic `mmap_threshold` can retain hundreds
/// of MiB of freed Arrow buffers across scan/transform/merge batches.
/// No-op on ample-memory hosts (`> 4 GiB`) and non-GNU targets.
pub(super) const CONSTRAINED_HEAP_TRIM_LIMIT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub(super) const CONSTRAINED_HEAP_TRIM_INTERVAL_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn is_constrained_heap_limit() -> bool {
    effective_memory_limit_bytes().is_some_and(|limit| limit <= CONSTRAINED_HEAP_TRIM_LIMIT_BYTES)
}

pub(super) fn maybe_trim_constrained_heap() {
    if is_constrained_heap_limit() {
        lance_core::memory::trim_glibc_heap();
    }
}

/// Run CPU-bound work inline only when already executing on the dedicated
/// 2-worker `CONSTRAINED_BUILD_RUNTIME` (`<= 2 GiB` on `> 2` CPU hosts) so
/// sequential transforms and partition builds do not hop across the global
/// `lance-cpu` pool and trap per-thread 64 MiB glibc non-main arenas. On
/// caller runtimes (including fresh `create_index` and `<= 2` CPU hosts) and
/// on ample RAM (`> 2 GiB`), always delegates to `spawn_cpu` so caller async
/// workers are never blocked.
pub(super) async fn run_cpu_bounded<F, R>(inline: bool, f: F) -> Result<R>
where
    F: FnOnce() -> Result<R> + Send + 'static,
    R: Send + 'static,
{
    if inline && is_in_constrained_build_runtime() {
        f()
    } else {
        lance_core::utils::tokio::spawn_cpu(f).await
    }
}

tokio::task_local! {
    static IN_CONSTRAINED_BUILD_RUNTIME: bool;
}

/// Shared 2-worker Tokio runtime for tight-memory (`<= 2 GiB`) vector index
/// build/optimize executions on high-vCPU hosts.
///
/// On high-vCPU GNU/Linux hosts inside 1.5–2 GiB cgroups, Lance v2 data page
/// reads (`8–24 MiB`) dispatched across 32+ caller Tokio workers ratchet
/// glibc's process-global `trim_threshold` up to `48 MiB`, leaving `36–54 MiB`
/// in each worker's non-main arena `av->top` that `malloc_trim(0)` cannot
/// reclaim. Confining tight-memory index builds to a shared 2-worker runtime
/// bounds per-worker arena overhead to at most 2 worker arenas while retaining
/// full async object-store I/O concurrency. Never initialized above `2 GiB`.
static CONSTRAINED_BUILD_RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> =
    std::sync::OnceLock::new();
static CONSTRAINED_BUILD_RUNTIME_INIT: Mutex<()> = Mutex::new(());

pub(super) fn is_in_constrained_build_runtime() -> bool {
    IN_CONSTRAINED_BUILD_RUNTIME
        .try_with(|&inside| inside)
        .unwrap_or(false)
}

fn should_use_constrained_build_runtime_for(
    memory_limit: Option<u64>,
    host_cpus: usize,
    already_inside: bool,
) -> bool {
    !already_inside
        && host_cpus > 2
        && memory_limit.is_some_and(|limit| limit <= 2 * 1024 * 1024 * 1024)
}

pub(in crate::index::vector) fn should_use_constrained_build_runtime() -> bool {
    let host_cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    should_use_constrained_build_runtime_for(
        effective_memory_limit_bytes(),
        host_cpus,
        is_in_constrained_build_runtime(),
    )
}

fn constrained_build_runtime() -> Result<&'static tokio::runtime::Runtime> {
    if let Some(rt) = CONSTRAINED_BUILD_RUNTIME.get() {
        return Ok(rt);
    }
    let _init_guard = CONSTRAINED_BUILD_RUNTIME_INIT
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = CONSTRAINED_BUILD_RUNTIME.get() {
        return Ok(rt);
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(2)
        .thread_name("lance-ivf-constrained")
        .enable_all()
        .build()
        .map_err(|e| {
            Error::internal(format!(
                "failed to create constrained IVF build runtime: {e}"
            ))
        })?;
    Ok(CONSTRAINED_BUILD_RUNTIME.get_or_init(|| rt))
}

struct AbortOnDrop<T>(Option<tokio::task::JoinHandle<T>>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

fn spawn_on_constrained_build_runtime<F, T>(
    rt: &'static tokio::runtime::Runtime,
    fut: F,
) -> tokio::task::JoinHandle<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    use tracing::Instrument as _;
    use tracing::instrument::WithSubscriber as _;

    let span = tracing::Span::current();
    let dispatcher = tracing::dispatcher::get_default(Clone::clone);
    let scoped = IN_CONSTRAINED_BUILD_RUNTIME
        .scope(
            true,
            lance_core::utils::tokio::capture_compute_concurrency(fut),
        )
        .instrument(span)
        .with_subscriber(dispatcher);
    rt.handle().spawn(scoped)
}

pub(in crate::index::vector) async fn run_on_constrained_build_runtime<F, T>(fut: F) -> Result<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let rt = constrained_build_runtime()?;
    let mut guard = AbortOnDrop(Some(spawn_on_constrained_build_runtime(rt, fut)));
    let join_res = guard.0.as_mut().expect("join handle initialized").await;
    guard.0 = None;
    match join_res {
        Ok(value) => Ok(value),
        Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
        Err(err) => Err(Error::internal(format!(
            "constrained IVF build task cancelled: {err}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_optimize_partitions<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    dataset: &Dataset,
    options: &OptimizeOptions,
    source_metadata: &[lance_table::format::IndexMetadata],
    build_options: &pipeline::BuildOptions<S, Q>,
    input: &mut pipeline::BuildInput<Q>,
    existing_sources: &mut Vec<ExistingIndex>,
    ivf: IvfModel,
    new_coverage: &RoaringBitmap,
) -> Result<(VectorIndexBuildSummary, bool)> {
    Box::pin(pipeline::prepare_ivf_model(
        build_options,
        input,
        existing_sources,
    ))
    .await?;
    let merged_count = input
        .update
        .as_ref()
        .ok_or_else(|| Error::internal("IVF update result missing"))?
        .num_indices_to_merge(Some(options), existing_sources.len());
    if merged_count == 0
        && matches!(
            input.vectors,
            pipeline::VectorInput::Empty
                | pipeline::VectorInput::Replayable(input::RawVectorSource::Empty)
        )
    {
        return Ok((
            VectorIndexBuildSummary {
                indices_merged: 0,
                files: Vec::new(),
                num_vectors_shuffled: 0,
            },
            false,
        ));
    }
    let mut refreshed = false;
    if merged_count > 0 && !source_metadata.is_empty() {
        if source_metadata.len() != existing_sources.len() {
            return Err(Error::internal(format!(
                "Vector merge has {} source metadata entries for {} sources",
                source_metadata.len(),
                existing_sources.len()
            )));
        }
        let merged_metadata = &source_metadata[source_metadata.len() - merged_count..];
        let live = dataset.load_fragment_bitmap().await?;
        let coverage = merged_metadata
            .iter()
            .filter_map(|metadata| metadata.effective_fragment_bitmap(&live))
            .fold(RoaringBitmap::new(), |coverage, fragments| {
                coverage | fragments
            });
        let output_coverage = &coverage | new_coverage;
        if super::merge::needs_overlay_refresh(dataset, merged_metadata, &output_coverage).await? {
            // Refresh only sources the normal policy actually merges. Resolve
            // partitions again from current values: an overlay can move a row
            // between kept and removed partitions of the first join plan.
            Box::pin(pipeline::refresh_merge_input(
                build_options,
                input,
                &coverage,
            ))
            .await?;
            existing_sources.clear();
            input.ivf = Some(ivf);
            input.update = None;
            refreshed = true;
        }
    }
    let mut summary = Box::pin(pipeline::build_ivf_index(
        build_options,
        input,
        std::mem::take(existing_sources),
    ))
    .await?;
    summary.indices_merged = merged_count;
    Ok((summary, refreshed))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn optimize_partitions<'a, S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    dataset: &'a Dataset,
    column: &'a str,
    index_dir: Path,
    distance_type: DistanceType,
    shuffler: Option<Box<dyn Shuffler>>,
    sub_index_params: S::BuildParams,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    options: &'a OptimizeOptions,
    target_partition_size: Option<usize>,
    ivf: IvfModel,
    quantizer: Q,
    mut existing_sources: Vec<ExistingIndex>,
    source_metadata: &'a [lance_table::format::IndexMetadata],
    unindexed: Option<super::ivf::VectorIndexInput<impl RecordBatchStream + Unpin + 'static>>,
) -> futures::future::BoxFuture<'a, Result<(VectorIndexBuildSummary, bool)>> {
    Box::pin(async move {
        // A segment written here joins the index `existing_sources` belong to
        // and stores what they store, whether it merges them or is appended
        // beside them, so it takes their domain rather than a fresh build's.
        // Appending a row-address delta to a row-id-domain index would leave
        // one index holding both numbering systems, and -- because the delta
        // inherits that index's `index_version` -- announcing the wrong one.
        let address_domain = existing_sources
            .first()
            .map(|existing| existing.stores_row_addrs())
            .ok_or_else(|| {
                Error::internal(format!(
                    "optimizing vector index on column '{column}' found no existing segment to take \
                     its identity domain from"
                ))
            })?;
        let spill_scope = input::OperationSpillScope::try_default_for_session(
            &dataset.session().shared_spill_store(),
        )?;
        let (vectors, new_coverage) = match unindexed {
            Some(super::ivf::VectorIndexInput::Stream { data, fragments }) => {
                (pipeline::VectorInput::Stream(data.boxed()), fragments)
            }
            Some(super::ivf::VectorIndexInput::Fragments {
                fragments,
                filter_nulls,
            }) => {
                let frag_ids: Vec<u32> = fragments.iter().collect();
                let raw = input::RawVectorSource::dataset(
                    Arc::new(dataset.clone()),
                    column.to_owned(),
                    Some(frag_ids),
                    address_domain,
                    filter_nulls,
                    spill_scope.clone(),
                );
                (pipeline::VectorInput::Replayable(raw), fragments)
            }
            None => (pipeline::VectorInput::Empty, RoaringBitmap::new()),
        };
        let build_options = pipeline::BuildOptions::<S, Q> {
            progress: options.progress.clone(),
            optimize_options: Some(options.clone()),
            target_partition_size,
            ..pipeline::BuildOptions::new(
                dataset.clone(),
                column.to_owned(),
                index_dir,
                distance_type,
                shuffler,
                None,
                None,
                sub_index_params,
                frag_reuse_index,
                address_domain,
            )
        };
        let mut input = pipeline::BuildInput {
            update: None,
            ivf: Some(ivf.clone()),
            quantizer: Some(quantizer),
            vectors,
            spill_scope,
        };
        if should_use_constrained_build_runtime() {
            let dataset_owned = dataset.clone();
            let options_owned = options.clone();
            let source_metadata_owned = source_metadata.to_vec();
            run_on_constrained_build_runtime(async move {
                run_optimize_partitions(
                    &dataset_owned,
                    &options_owned,
                    &source_metadata_owned,
                    &build_options,
                    &mut input,
                    &mut existing_sources,
                    ivf,
                    &new_coverage,
                )
                .await
            })
            .await?
        } else {
            run_optimize_partitions(
                dataset,
                options,
                source_metadata,
                &build_options,
                &mut input,
                &mut existing_sources,
                ivf,
                &new_coverage,
            )
            .await
        }
    })
}

pub(super) async fn acquire_constrained_optimize_update_permit()
-> Result<Option<Arc<OwnedSemaphorePermit>>> {
    if bounded_vector_scan_batch_bytes().is_none() {
        return Ok(None);
    }
    let permit = Arc::clone(&CONSTRAINED_OPTIMIZE_UPDATE)
        .acquire_owned()
        .await
        .map_err(|_| Error::internal("IVF optimize update admission closed"))?;
    Ok(Some(Arc::new(permit)))
}

struct SplitShuffleBudget {
    batch_bytes: usize,
    _permit: SemaphorePermit<'static>,
}

impl SplitShuffleBudget {
    async fn acquire() -> Result<Option<Arc<Self>>> {
        if let Some(budget) =
            Self::acquire_for_limit(lance_core::memory::cgroup_memory_limit_bytes()).await?
        {
            return Ok(Some(budget));
        }
        let Some(batch_bytes) = bounded_vector_scan_batch_bytes() else {
            return Ok(None);
        };
        let permit = BOUNDED_2G_SPLIT_SHUFFLE
            .acquire()
            .await
            .map_err(|_| Error::internal("IVF bounded split shuffle admission closed"))?;
        Ok(Some(Arc::new(Self {
            batch_bytes,
            _permit: permit,
        })))
    }

    async fn acquire_for_limit(memory_limit: Option<u64>) -> Result<Option<Arc<Self>>> {
        let Some(batch_bytes) = constrained_vector_batch_bytes_for_limit(memory_limit) else {
            return Ok(None);
        };
        let permit = CONSTRAINED_SPLIT_SHUFFLE
            .acquire()
            .await
            .map_err(|_| Error::internal("IVF split shuffle admission closed"))?;
        Ok(Some(Arc::new(Self {
            batch_bytes: batch_bytes.min(MAX_BOUNDED_VECTOR_SCAN_BATCH_BYTES),
            _permit: permit,
        })))
    }
}

/// One oversized partition and the number of partitions it is split into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PartitionSplit {
    partition: usize,
    ways: usize,
}
/// Maximum decoded input bytes admitted across active builds and completed
/// partitions waiting for their turn to be written.
const PARTITION_BUILD_BUDGET_BYTES: usize = 512 * 1024 * 1024;
/// Bound ready-map overhead even when many consecutive partitions are empty.
const PARTITION_BUILD_ENTRIES_PER_WORKER: usize = 2;
/// Minimum decoded partition window size under a constrained cgroup.
const MIN_CONSTRAINED_PARTITION_WINDOW_BYTES: usize = 1024 * 1024;
/// Minimum decoded partition build budget under a constrained cgroup.
const MIN_CONSTRAINED_PARTITION_BUILD_BUDGET_BYTES: usize = 2 * 1024 * 1024;
/// Maximum outer concurrent HNSW partition builds on uncapped / large hosts.
/// `HNSW::index_vectors` already parallelizes graph construction internally
/// across Rayon threads, so bounding outer partition concurrency avoids
/// 16x-96x graph working-set amplification while retaining read/build overlap.
const MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FreshPartitionBuildLimits {
    window_bytes: usize,
    decoded_budget_bytes: usize,
    window_concurrency: usize,
    partition_concurrency: usize,
    max_entries: usize,
}

impl Default for FreshPartitionBuildLimits {
    fn default() -> Self {
        let cpus = get_num_compute_intensive_cpus().max(1);
        Self {
            window_bytes: DEFAULT_PARTITION_WINDOW_BYTES,
            decoded_budget_bytes: PARTITION_BUILD_BUDGET_BYTES,
            window_concurrency: cpus,
            partition_concurrency: cpus,
            max_entries: cpus.saturating_mul(PARTITION_BUILD_ENTRIES_PER_WORKER),
        }
    }
}

impl FreshPartitionBuildLimits {
    #[cfg(test)]
    fn for_memory_limit(memory_limit: Option<u64>) -> Self {
        fresh_partition_build_limits_for_limit(
            memory_limit,
            false,
            get_num_compute_intensive_cpus(),
        )
    }
}

fn fresh_partition_build_limits_for_limit(
    memory_limit: Option<u64>,
    is_hnsw: bool,
    cpus: usize,
) -> FreshPartitionBuildLimits {
    let cpus = cpus.max(1);
    if let Some(limit) = lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) {
        let (window_divisor, budget_divisor) = if is_hnsw { (64, 32) } else { (32, 16) };
        let window_bytes = (limit / window_divisor).clamp(
            MIN_CONSTRAINED_PARTITION_WINDOW_BYTES as u64,
            DEFAULT_PARTITION_WINDOW_BYTES as u64,
        ) as usize;
        let decoded_budget_bytes = (limit / budget_divisor)
            .clamp(
                MIN_CONSTRAINED_PARTITION_BUILD_BUDGET_BYTES as u64,
                PARTITION_BUILD_BUDGET_BYTES as u64,
            )
            .max(window_bytes as u64) as usize;
        return FreshPartitionBuildLimits {
            window_bytes,
            decoded_budget_bytes,
            window_concurrency: 1,
            partition_concurrency: 1,
            max_entries: PARTITION_BUILD_ENTRIES_PER_WORKER,
        };
    }
    if is_hnsw {
        let window_bytes = memory_limit.map_or(DEFAULT_PARTITION_WINDOW_BYTES, |limit| {
            (limit / 16).clamp(
                MIN_CONSTRAINED_PARTITION_WINDOW_BYTES as u64,
                DEFAULT_PARTITION_WINDOW_BYTES as u64,
            ) as usize
        });
        let decoded_budget_bytes = memory_limit.map_or(PARTITION_BUILD_BUDGET_BYTES, |limit| {
            (limit / 8)
                .clamp(
                    MIN_CONSTRAINED_PARTITION_BUILD_BUDGET_BYTES as u64,
                    PARTITION_BUILD_BUDGET_BYTES as u64,
                )
                .max(window_bytes as u64) as usize
        });
        let concurrency = cpus.clamp(1, MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY);
        return FreshPartitionBuildLimits {
            window_bytes,
            decoded_budget_bytes,
            window_concurrency: concurrency,
            partition_concurrency: concurrency,
            max_entries: concurrency.saturating_mul(PARTITION_BUILD_ENTRIES_PER_WORKER),
        };
    }
    FreshPartitionBuildLimits {
        window_bytes: DEFAULT_PARTITION_WINDOW_BYTES,
        decoded_budget_bytes: PARTITION_BUILD_BUDGET_BYTES,
        window_concurrency: cpus,
        partition_concurrency: cpus,
        max_entries: cpus.saturating_mul(PARTITION_BUILD_ENTRIES_PER_WORKER),
    }
}

/// Build a new centroid array that incorporates the results of partition splits.
///
/// For each `(part_idx, centroids)` in `splits`, `original[part_idx]` is replaced
/// by the first new centroid and the remaining ones are appended after all
/// existing centroids, in split order. Unchanged centroids keep their original
/// indices.
fn apply_centroid_splits(
    original: &FixedSizeListArray,
    splits: &[(usize, Vec<ArrayRef>)],
) -> Result<FixedSizeListArray> {
    let mut new_centroids: Vec<ArrayRef> = original.iter().map(|v| v.unwrap()).collect();
    for (part_idx, centroids) in splits {
        let (first, rest) = centroids.split_first().ok_or_else(|| {
            Error::invalid_input(format!(
                "split of partition {part_idx} produced no centroids"
            ))
        })?;
        new_centroids[*part_idx] = first.clone();
        new_centroids.extend(rest.iter().cloned());
    }
    let refs: Vec<&dyn Array> = new_centroids.iter().map(|a| a.as_ref()).collect();
    let concatenated = arrow::compute::concat(&refs)?;
    Ok(FixedSizeListArray::try_new_from_values(
        concatenated,
        original.value_length(),
    )?)
}

/// Remap one partition of an IVF_HNSW index.
///
/// Every quantizer storage `remap` keeps the surviving vectors in their
/// original order, so when no row was deleted the graph is carried over by
/// [`remap_graph_batch`] unchanged. The graph is read with all columns because
/// search loads skip the distances the index file must keep.
///
/// A deleted row does not rebuild the graph. Edges between survivors are kept,
/// and each node that lost a neighbor is reconnected by
/// [`remap_graph_repair`]: a construction-time beam search over the surviving
/// graph, then the same neighbor heuristic the builder uses. The graph is
/// rebuilt only when that repair cannot be applied.
async fn remap_hnsw_partition<S: IvfSubIndex + 'static, Q: Quantization>(
    index: &IVFIndex<S, Q>,
    partition_id: usize,
    mapping: Arc<RowAddrRemap>,
    owned_fragments: Option<&RoaringBitmap>,
) -> Result<(Q::Storage, S)> {
    let old_storage = index.load_partition_storage(partition_id, None).await?;
    let filtered_mapping;
    let mapping = if let Some(owned_fragments) = owned_fragments
        && has_unowned_fragment_rows(old_storage.row_ids().copied(), owned_fragments)
    {
        filtered_mapping = remap_for_owned_fragments(
            mapping.clone(),
            old_storage.row_ids().copied(),
            owned_fragments,
        );
        &filtered_mapping
    } else {
        mapping.as_ref()
    };
    let storage = old_storage.remap(mapping)?;
    let graph = index.read_sub_index_batch(partition_id, None, None).await?;

    let mut remapped_ids = Vec::with_capacity(old_storage.len());
    let mut num_kept = 0u32;
    for row_id in old_storage.row_ids() {
        if matches!(mapping.get(*row_id), Some(None)) {
            remapped_ids.push(None);
        } else {
            remapped_ids.push(Some(num_kept));
            num_kept += 1;
        }
    }
    // The index opens through the fragment-reuse index, whose deletions
    // `old_storage` already dropped while the graph on disk still holds every
    // node. Compose both removals so the graph is repaired once instead of
    // rebuilt.
    let new_ids: Vec<Option<u32>> = match index
        .dropped_row_positions(partition_id, old_storage.len(), None)
        .await?
    {
        Some(loaded) => loaded
            .into_iter()
            .map(|position| position.and_then(|position| remapped_ids[position as usize]))
            .collect(),
        None => remapped_ids,
    };
    // A graph covering only a prefix of its storage keeps fewer nodes than the
    // storage survivors and falls back to a rebuild for full coverage.
    let num_kept = new_ids.iter().flatten().count();
    let num_deleted = new_ids.len() - num_kept;
    // Repairing or rebuilding the graph scores rows pairwise, staged from the centroid.
    let staged = || {
        let storage = storage
            .clone()
            .with_f32_l2(pipeline::build_l2::<S, Q>(index.metric_type()));
        match index.ivf_model().centroid(partition_id) {
            Some(centroid) => storage.with_centroid(centroid.as_ref()),
            None => Ok(storage),
        }
    };
    if num_kept == storage.len() {
        let repaired = if num_deleted == 0 {
            remap_graph_batch(&graph, &new_ids)
        } else {
            remap_graph_repair(&graph, &new_ids, &staged()?)
        };
        match repaired {
            Ok(graph) => return Ok((storage, S::load(graph)?)),
            // An index written before graphs were bounded to their storage can
            // hold fewer nodes than vectors; rebuilding gives it full coverage.
            Err(e) => log::warn!(
                "Rebuilding the HNSW graph of partition {partition_id} during remap: {e}"
            ),
        }
    } else {
        log::warn!(
            "Rebuilding the HNSW graph of partition {partition_id} during remap: {num_kept} \
             rows survive the remap but the remapped storage has {} rows",
            storage.len()
        );
    }
    let index = S::load(graph)?.remap(mapping, &staged()?)?;
    Ok((storage, index))
}

/// An index segment an optimize pass reads existing rows from, paired with the rows
/// that segment is still allowed to contribute.
///
/// A segment's index file keeps every row it was built with, but the rows it may still
/// contribute shrink afterwards: an update rewrites a row and either prunes its
/// fragment from the segment's bitmap (in-place column rewrite) or deletion-marks the
/// old physical row while the rewritten copy reuses its stable row id. Copying such a
/// row into a merged segment would duplicate it, because the merged coverage also spans
/// the fresh copy and nothing downstream can tell the two apart.
///
/// The filter is resolved on first use rather than up front: under stable row ids
/// building it loads every covered fragment's row-id sequence, and the common optimize
/// pass appends a delta without reading a single existing row.
#[derive(Clone)]
pub struct ExistingIndex {
    pub index: Arc<dyn VectorIndex>,
    /// Whether the segment's stored identifiers are physical row addresses
    /// rather than row ids. Everything that reads those identifiers back --
    /// the coverage filter, a split or join that re-reads their raw vectors --
    /// has to name the same domain the segment stores.
    address_domain: bool,
    coverage: Option<Arc<SegmentCoverage>>,
    // Dataset indices contain one entry per single-vector row. Public builder
    // inputs may instead contain repeated ids, even when coverage is supplied.
    is_dataset_index: bool,
}

/// The inputs [`ExistingIndex::old_data_filter`] needs, plus the filter once built.
struct SegmentCoverage {
    dataset: Dataset,
    effective_frags: RoaringBitmap,
    deleted_frags: RoaringBitmap,
    filter: OnceCell<Option<OldIndexDataFilter>>,
}

impl ExistingIndex {
    /// An existing index whose rows are all still valid.
    pub fn unfiltered(index: Arc<dyn VectorIndex>, address_domain: bool) -> Self {
        Self {
            index,
            address_domain,
            coverage: None,
            is_dataset_index: false,
        }
    }

    /// Whether this segment's stored identifiers are row addresses.
    pub fn stores_row_addrs(&self) -> bool {
        self.address_domain
    }

    /// An existing index that may only contribute rows still live in `effective_frags`.
    ///
    /// `address_domain` is the domain the segment's own stored identifiers are
    /// in; the filter has to name the same thing the segment stores or it
    /// keeps and drops the wrong rows.
    pub fn with_coverage(
        index: Arc<dyn VectorIndex>,
        dataset: Dataset,
        effective_frags: RoaringBitmap,
        deleted_frags: RoaringBitmap,
        address_domain: bool,
    ) -> Self {
        Self {
            index,
            address_domain,
            coverage: Some(Arc::new(SegmentCoverage {
                dataset,
                effective_frags,
                deleted_frags,
                filter: OnceCell::new(),
            })),
            is_dataset_index: false,
        }
    }

    /// A registered dataset index, whose single-vector rows have one stored entry.
    /// Arbitrary caller-built sources must use the public constructors instead.
    pub(crate) fn from_dataset(
        index: Arc<dyn VectorIndex>,
        dataset: Dataset,
        effective_frags: RoaringBitmap,
        deleted_frags: RoaringBitmap,
        address_domain: bool,
    ) -> Self {
        let mut source = Self::with_coverage(
            index,
            dataset,
            effective_frags,
            deleted_frags,
            address_domain,
        );
        source.is_dataset_index = true;
        source
    }

    /// Whether the filter has already been built. A pass that reads no existing rows
    /// must never pay for one.
    #[cfg(test)]
    pub(crate) fn filter_is_built(&self) -> bool {
        self.coverage
            .as_deref()
            .is_some_and(|coverage| coverage.filter.initialized())
    }

    /// The filter to apply to this segment's stored rows, or `None` when every row it
    /// holds is still valid. Built once and shared by all partitions.
    pub(crate) async fn old_data_filter(&self) -> Result<Option<&OldIndexDataFilter>> {
        let Some(coverage) = self.coverage.as_deref() else {
            return Ok(None);
        };
        let filter = coverage
            .filter
            .get_or_try_init(|| {
                build_old_data_filter(
                    &coverage.dataset,
                    &coverage.effective_frags,
                    &coverage.deleted_frags,
                    self.address_domain,
                )
            })
            .await?;
        Ok(filter.as_ref())
    }
}

// Builder for IVF index
// The builder will train the IVF model and quantizer, shuffle the dataset, and build the sub index
// for each partition.
// To build the index for the whole dataset, call `build` method.
// To build the index for given IVF, quantizer, data stream,
// call `with_ivf`, `with_quantizer`, `shuffle_data_input`, and `build` in order.
pub struct IvfIndexBuilder<S: IvfSubIndex, Q: Quantization> {
    store: Storage,
    column: String,
    index_dir: Path,
    distance_type: DistanceType,
    // build params, only needed for building new IVF, quantizer
    dataset: Option<Dataset>,
    shuffler: Option<Arc<dyn Shuffler>>,
    ivf_params: Option<IvfBuildParams>,
    quantizer_params: Option<Arc<Q::BuildParams>>,
    sub_index_params: Option<S::BuildParams>,

    // fields will be set during build
    ivf: Option<IvfModel>,
    quantizer: Option<Q>,
    shuffle_reader: Option<pipeline::PreparedShuffle>,
    // unindexed input stream attached by callers; consumed during `build`'s
    // shuffle stage so progress is reported. Wrapped in Mutex so the builder
    // remains `Sync` (the boxed dyn Stream is not Sync on its own).
    shuffle_data_input: Mutex<Option<pipeline::VectorInput>>,
    ivf_update: Option<ivf_update::IvfUpdate>,
    spill_scope: Option<input::OperationSpillScope>,

    // fields for merging indices / remapping
    existing_indices: Vec<ExistingIndex>,

    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,

    // fragments for distributed indexing
    fragment_filter: Option<Vec<u32>>,

    // optimize options for only incremental build
    optimize_options: Option<OptimizeOptions>,
    // rows per partition the index was created for; `None` falls back to the
    // index type's default when deciding splits and joins
    target_partition_size: Option<usize>,
    // whether to transpose codes when building storage
    transpose_codes: bool,

    // lance file version for writing index files
    format_version: ConcreteFileVersion,

    progress: Arc<dyn IndexBuildProgress>,

    /// Storage batches whose page writes `merge_partitions` may leave pending behind the next
    /// batch's encodes (see `FileWriter::write_batch_deferred`); 0 writes each batch first.
    merge_write_pipeline_depth: usize,

    /// Persistent per-build DataFusion `MemoryPool` shared across `shuffle_data`,
    /// `build`, and retries. Initialized once from `default_vector_build_memory_pool`
    /// in the constructor and overridable via `with_memory_pool`.
    memory_pool: Arc<dyn MemoryPool>,
}

type BuildStream = Pin<Box<dyn Stream<Item = Result<Budgeted<PartitionBuildResult>>> + Send>>;

type FreshWindowBuildStream = Pin<
    Box<
        dyn Stream<
                Item = Result<(
                    PartitionBuildResult,
                    OwnedSemaphorePermit,
                    Option<MemoryPoolLease>,
                )>,
            > + Send,
    >,
>;

/// Builds one partition's storage and sub-index from its input rows, loss and
/// the existing graphs it may reuse, or `None` when there are no rows. This is
/// the only `S × Q`-specific step of partition building, so the scheduling
/// around it is compiled once.
type BuildPartitionFn = Arc<
    dyn Fn(usize, Vec<RecordBatch>, f64, Vec<OldPartitionGraph>) -> Result<Option<BuiltPartition>>
        + Send
        + Sync,
>;
type PartitionInputAdmissionStream<T> =
    Pin<Box<dyn Stream<Item = Result<(T, OwnedSemaphorePermit)>> + Send>>;

fn admit_partition_inputs<T: Send + 'static>(
    inputs: Vec<T>,
    entry_permits: Arc<Semaphore>,
) -> PartitionInputAdmissionStream<T> {
    stream::iter(inputs)
        .then(move |input| {
            let entry_permits = entry_permits.clone();
            async move {
                let entry_permit = entry_permits
                    .acquire_owned()
                    .await
                    .map_err(|_| Error::internal("partition build entry semaphore was closed"))?;
                Ok((input, entry_permit))
            }
        })
        .boxed()
}

fn partition_window_entry_limit(
    partition_range: &std::ops::Range<usize>,
    num_partitions: usize,
    max_entries: usize,
    concurrency: usize,
) -> usize {
    if partition_range.start == 0 && partition_range.end == num_partitions {
        max_entries
    } else {
        max_entries.div_ceil(concurrency)
    }
}

enum PartitionBuildPayload {
    Built(Option<BuiltPartition>),
    Streamed(streaming::StreamPartitionWriterFn),
}

struct PartitionBuildResult {
    partition_id: usize,
    payload: PartitionBuildPayload,
    /// Additional loss (e.g. from a multi-partition shuffle window or M2
    /// staying neighbor rows) added unconditionally even if this partition is
    /// empty.
    extra_loss: f64,
}

impl PartitionBuildResult {
    fn built(partition_id: usize, built: Option<BuiltPartition>) -> Self {
        Self {
            partition_id,
            payload: PartitionBuildPayload::Built(built),
            extra_loss: 0.0,
        }
    }

    fn streamed(partition_id: usize, writer_fn: streaming::StreamPartitionWriterFn) -> Self {
        Self {
            partition_id,
            payload: PartitionBuildPayload::Streamed(writer_fn),
            extra_loss: 0.0,
        }
    }

    fn with_extra_loss(mut self, extra_loss: f64) -> Self {
        self.extra_loss += extra_loss;
        self
    }
}

/// A built partition, already converted to the batches `merge_partitions` writes.
struct BuiltPartition {
    /// `None` when the storage holds no rows.
    storage_batches: Option<Vec<RecordBatch>>,
    index_batch: RecordBatch,
    loss: f64,
    /// Retains the originating decoded window's `MemoryPoolLease` until this
    /// built partition is written and dropped when ample-memory mode skips
    /// `compact_shared_outputs()`.
    _shared_input_guard: Option<Arc<memory_pool::WindowInputGuard>>,
}

impl BuiltPartition {
    fn new<S: IvfSubIndex, Q: Quantization>(
        storage: Q::Storage,
        index: S,
        loss: f64,
    ) -> Result<Self> {
        let storage_batches = if storage.len() == 0 {
            None
        } else {
            Some(storage.to_batches()?.collect())
        };
        Ok(Self {
            storage_batches,
            index_batch: index.to_batch()?,
            loss,
            _shared_input_guard: None,
        })
    }

    fn attach_shared_input_guard(&mut self, guard: Option<Arc<memory_pool::WindowInputGuard>>) {
        self._shared_input_guard = guard;
    }

    /// Detach any Arrow columns shared with a multi-partition decoded window
    /// (or retaining excess capacity / non-zero slice offset) before charging
    /// the per-partition `output_lease` and dropping `WindowInputGuard`.
    fn compact_shared_outputs(&mut self) -> Result<()> {
        if let Some(batches) = self.storage_batches.take() {
            let compacted = batches
                .into_iter()
                .map(|batch| memory_pool::compact_shared_output_batch(batch, false))
                .collect::<Result<Vec<_>>>()?;
            self.storage_batches = Some(compacted);
        }
        Ok(())
    }

    fn owned_memory_bytes(
        &self,
        covered: Option<&lance_arrow::memory::MemoryAccumulator>,
    ) -> usize {
        let storage_iter = self
            .storage_batches
            .iter()
            .flat_map(|batches| batches.iter());
        memory_pool::unique_owned_memory_bytes(
            storage_iter.chain(std::iter::once(&self.index_batch)),
            covered,
        )
    }
}

/// The `S × Q`-specific facts `merge_partitions` needs to write the index files.
struct MergeLayout {
    quantization_type: QuantizationType,
    /// The identity field the auxiliary file is written with: `_rowaddr`
    /// from `VECTOR_ROW_ADDR_DOMAIN_VERSION` onward, `_rowid` below it.
    /// The build pipeline names it `_rowid` throughout, so each batch is
    /// renamed on its way to the writer.
    identity_field: Field,
    /// Storage schema fields when the quantizer stores codes (not flat).
    storage_fields: Vec<Field>,
    index_schema: Schema,
    sub_index_metadata_key: &'static str,
    empty_partition_metadata: String,
    index_type: String,
    quantizer_metadata: QuantizerMetadataWriter,
}

/// The quantizer metadata, with an optional extra global buffer whose position
/// must be recorded in the metadata before it is serialized.
struct QuantizerMetadataWriter {
    extra_buffer: Option<bytes::Bytes>,
    serialize: Box<dyn FnOnce(Option<u32>) -> Result<String> + Send>,
}

/// One existing HNSW graph of a partition, with the row id of each node:
/// `None` for a node whose row a fragment reuse index dropped.
struct OldPartitionGraph {
    row_ids: Vec<Option<u64>>,
    graph: RecordBatch,
}

/// The position in the partition's rows that each node of each old graph
/// keeps, by the node's (remapped) row id in `old_row_ids`, or `None` when the
/// node is deleted.
///
/// A row id held by several old nodes, the subvectors of one multivector row,
/// cannot tell which node's vector a split kept here, so none of those nodes
/// keeps a position and the row is indexed again.
fn claim_old_nodes(
    old_row_ids: &[Vec<Option<u64>>],
    row_positions: &HashMap<u64, u32>,
) -> Vec<Vec<Option<u32>>> {
    let mut holders: HashMap<u64, usize> = HashMap::new();
    for row_id in old_row_ids.iter().flatten().flatten() {
        *holders.entry(*row_id).or_default() += 1;
    }
    old_row_ids
        .iter()
        .map(|row_ids| {
            row_ids
                .iter()
                .map(|row_id| {
                    row_id
                        .filter(|id| holders[id] == 1)
                        .and_then(|id| row_positions.get(&id).copied())
                })
                .collect()
        })
        .collect()
}

struct FreshPartitionInput {
    partition_id: usize,
    batches: Vec<RecordBatch>,
    loss: f64,
}

pub struct VectorIndexBuildSummary {
    pub indices_merged: usize,
    pub files: Vec<IndexFile>,
    /// Vectors the shuffle assigned to partitions. Null and non-finite vectors
    /// are not indexed. Old vectors reread for repartitioning are included;
    /// old entries copied directly into the output are excluded. A train-only
    /// build shuffles nothing and counts zero.
    pub num_vectors_shuffled: usize,
}

/// Retain completed stages and unconsumed input on error or cancellation. The
/// pipeline only sees the explicit input, never the public adapter.
struct BuildInputGuard<'a, S: IvfSubIndex + 'static, Q: Quantization + 'static> {
    builder: &'a mut IvfIndexBuilder<S, Q>,
    input: pipeline::BuildInput<Q>,
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> Drop for BuildInputGuard<'_, S, Q> {
    fn drop(&mut self) {
        self.builder.ivf = self.input.ivf.take();
        self.builder.quantizer = self.input.quantizer.take();
        self.builder.ivf_update = self.input.update.take();
        self.builder.spill_scope = self.input.spill_scope.take();
        self.builder.restore_input(std::mem::replace(
            &mut self.input.vectors,
            pipeline::VectorInput::Dataset,
        ));
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> IvfIndexBuilder<S, Q> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dataset: Dataset,
        column: String,
        index_dir: Path,
        distance_type: DistanceType,
        shuffler: Box<dyn Shuffler>,
        ivf_params: Option<IvfBuildParams>,
        quantizer_params: Option<Q::BuildParams>,
        sub_index_params: S::BuildParams,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    ) -> Result<Self> {
        if let Some(ivf_params) = ivf_params.as_ref() {
            // The legacy IVF_PQ writer checks these combinations in
            // `sanity_check_ivf_params`; this path had no equivalent, so a
            // precomputed input paired with trained centroids was accepted and
            // produced an index whose partition ids belong to other centroids.
            ivf_params.validate()?;
        }
        let format_version = dataset_format_version(&dataset);
        Ok(Self {
            store: dataset.table_state.storage.as_ref().clone(),
            column,
            index_dir,
            distance_type,
            dataset: Some(dataset),
            shuffler: Some(shuffler.into()),
            ivf_params,
            quantizer_params: quantizer_params.map(Arc::new),
            sub_index_params: Some(sub_index_params),
            // fields will be set during build
            ivf: None,
            quantizer: None,
            shuffle_reader: None,
            shuffle_data_input: Mutex::new(None),
            ivf_update: None,
            spill_scope: None,
            existing_indices: Vec::new(),
            frag_reuse_index,
            fragment_filter: None,
            optimize_options: None,
            target_partition_size: None,
            transpose_codes: true,
            format_version,
            progress: Arc::new(NoopIndexBuildProgress),
            merge_write_pipeline_depth: 0,
            memory_pool: default_vector_build_memory_pool(effective_memory_limit_bytes()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_incremental(
        dataset: Dataset,
        column: String,
        index_dir: Path,
        distance_type: DistanceType,
        shuffler: Box<dyn Shuffler>,
        sub_index_params: S::BuildParams,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
        optimize_options: OptimizeOptions,
    ) -> Result<Self> {
        let mut builder = Self::new(
            dataset,
            column,
            index_dir,
            distance_type,
            shuffler,
            None,
            None,
            sub_index_params,
            frag_reuse_index,
        )?;
        builder.optimize_options = Some(optimize_options);
        Ok(builder)
    }

    pub fn new_remapper(
        dataset: Dataset,
        column: String,
        index_dir: Path,
        index: Arc<dyn VectorIndex>,
    ) -> Result<Self> {
        lance_index::resources::admission::check_unscoped_index_build("IVF remap")?;
        let ivf_index = index
            .as_any()
            .downcast_ref::<IVFIndex<S, Q>>()
            .ok_or(Error::invalid_input("existing index is not IVF index"))?;

        let format_version = dataset_format_version(&dataset);
        Ok(Self {
            store: dataset.table_state.storage.as_ref().clone(),
            column,
            index_dir,
            distance_type: ivf_index.metric_type(),
            dataset: Some(dataset),
            shuffler: None,
            ivf_params: None,
            quantizer_params: None,
            sub_index_params: None,
            ivf: Some(ivf_index.ivf_model().clone()),
            quantizer: Some(ivf_index.quantizer().try_into()?),
            shuffle_reader: None,
            shuffle_data_input: Mutex::new(None),
            ivf_update: None,
            spill_scope: None,
            // Only an address-domain segment is remapped: a row-id-domain one
            // on a stable-row-id dataset keeps its ids through a rewrite, and
            // without stable row ids the two domains coincide.
            existing_indices: vec![ExistingIndex::unfiltered(index, true)],
            frag_reuse_index: None,
            fragment_filter: None,
            optimize_options: None,
            target_partition_size: None,
            transpose_codes: true,
            format_version,
            progress: Arc::new(NoopIndexBuildProgress),
            merge_write_pipeline_depth: 0,
            memory_pool: default_vector_build_memory_pool(effective_memory_limit_bytes()),
        })
    }

    /// Build the index and return the files created by the writer.
    pub async fn build(&mut self) -> Result<VectorIndexBuildSummary> {
        lance_index::resources::admission::check_unscoped_index_build("IVF builder")?;
        let sources = if self.optimize_options.is_some() {
            self.existing_indices.clone()
        } else {
            Vec::new()
        };
        let input = pipeline::BuildInput {
            update: self.ivf_update.take(),
            ivf: self.ivf.take(),
            quantizer: self.quantizer.take(),
            vectors: self.take_input(),
            spill_scope: self.spill_scope.take(),
        };
        let mut guard = BuildInputGuard {
            builder: self,
            input,
        };
        let options = guard.builder.build_options();
        // Box the large generic pipeline future so the multi-arm `(S, Q)`
        // dispatch in `optimize_vector_indices_v2` does not inline a copy per
        // arm onto the calling thread stack under `opt-level = 0` (`linux-arm`).
        Box::pin(pipeline::build_ivf_index(
            &options,
            &mut guard.input,
            sources,
        ))
        .await
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_memory_pool(&mut self, memory_pool: Arc<dyn MemoryPool>) -> &mut Self {
        self.memory_pool = memory_pool;
        self
    }

    fn build_options(&self) -> pipeline::BuildOptions<S, Q> {
        pipeline::BuildOptions {
            dataset: self.dataset.clone(),
            column: self.column.clone(),
            store: self.store.clone(),
            index_dir: self.index_dir.clone(),
            distance_type: self.distance_type,
            shuffler: self.shuffler.clone(),
            ivf_params: self.ivf_params.clone(),
            quantizer_params: self.quantizer_params.clone(),
            sub_index_params: self.sub_index_params.clone(),
            fragment_filter: self.fragment_filter.clone(),
            format_version: self.format_version,
            transpose_codes: self.transpose_codes,
            frag_reuse_index: self.frag_reuse_index.clone(),
            progress: self.progress.clone(),
            merge_write_pipeline_depth: self.merge_write_pipeline_depth,
            optimize_options: self.optimize_options.clone(),
            target_partition_size: self.target_partition_size,
            address_domain: self.address_domain(),
            memory_pool: Arc::clone(&self.memory_pool),
        }
    }

    fn take_input(&self) -> pipeline::VectorInput {
        if let Some(reader) = &self.shuffle_reader {
            return reader.clone().into_input();
        }
        match self.shuffle_data_input.lock().unwrap().take() {
            Some(input) => input,
            None => pipeline::VectorInput::Dataset,
        }
    }

    fn restore_input(&mut self, input: pipeline::VectorInput) {
        match input {
            pipeline::VectorInput::Prepared(reader) => {
                self.shuffle_reader = Some(pipeline::PreparedShuffle::ordinary(reader))
            }
            pipeline::VectorInput::PreparedGroupedArtifact(reader) => {
                self.shuffle_reader = Some(reader)
            }
            input => *self.shuffle_data_input.lock().unwrap() = Some(input),
        }
    }

    fn invalidate_prepared(&mut self) {
        if let Some(update) = self.ivf_update.take()
            && let Some(reference) = update.reference()
        {
            self.ivf = Some(reference.clone());
        }
        let had_prepared = self.shuffle_reader.take().is_some();
        let input = self.shuffle_data_input.get_mut().unwrap();
        *input = match input.take() {
            Some(
                pipeline::VectorInput::Shuffled { source, .. }
                | pipeline::VectorInput::Replayable(source),
            ) => Some(match source {
                input::RawVectorSource::Dataset { .. } => pipeline::VectorInput::Dataset,
                source => pipeline::VectorInput::Replayable(source),
            }),
            None if had_prepared => Some(pipeline::VectorInput::Consumed),
            input => input,
        };
    }

    /// Remap through an in-memory mapping (the legacy entry point). The
    /// per-partition tasks are `'static`, so the map is shared through an
    /// owned translator (the same clone this method always made).
    pub async fn remap(&mut self, mapping: &RowAddrRemap) -> Result<Vec<IndexFile>> {
        lance_index::resources::admission::check_unscoped_index_build("IVF remap")?;
        self.remap_with(RowAddrTranslator::sync(mapping.clone()), None)
            .await
    }

    /// Remap through a translator whose payload may need reads, one
    /// partition's addresses at a time.
    pub async fn remap_streaming(&mut self, mapping: &RowAddrTranslator) -> Result<Vec<IndexFile>> {
        lance_index::resources::admission::check_unscoped_index_build("IVF remap")?;
        self.remap_with(mapping.clone(), None).await
    }

    pub(crate) async fn remap_with(
        &mut self,
        mapping: RowAddrTranslator,
        owned_fragments: Option<&RoaringBitmap>,
    ) -> Result<Vec<IndexFile>> {
        self.remap_with_options(
            mapping,
            owned_fragments,
            None,
            None,
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    pub(crate) async fn remap_with_budget(
        &mut self,
        mapping: RowAddrTranslator,
        owned_fragments: Option<&RoaringBitmap>,
        shared_budget: Option<Arc<SharedDecodedBudget>>,
    ) -> Result<Vec<IndexFile>> {
        self.remap_with_options(
            mapping,
            owned_fragments,
            None,
            None,
            shared_budget,
            #[cfg(test)]
            None,
        )
        .await
    }

    #[cfg(test)]
    pub(crate) async fn remap_with_stream_threshold(
        &mut self,
        mapping: RowAddrTranslator,
        owned_fragments: Option<&RoaringBitmap>,
        stream_threshold_override: Option<usize>,
        streamed_partition_counter: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> Result<Vec<IndexFile>> {
        self.remap_with_options(
            mapping,
            owned_fragments,
            stream_threshold_override,
            streamed_partition_counter,
            None,
            #[cfg(test)]
            None,
        )
        .await
    }

    #[cfg(test)]
    pub(crate) async fn remap_with_stream_options(
        &mut self,
        mapping: RowAddrTranslator,
        owned_fragments: Option<&RoaringBitmap>,
        stream_threshold_override: Option<usize>,
        streamed_partition_counter: Option<Arc<std::sync::atomic::AtomicUsize>>,
        shared_budget: Option<Arc<SharedDecodedBudget>>,
        subrange_rows_override: Option<usize>,
    ) -> Result<Vec<IndexFile>> {
        self.remap_with_options(
            mapping,
            owned_fragments,
            stream_threshold_override,
            streamed_partition_counter,
            shared_budget,
            subrange_rows_override,
        )
        .await
    }

    pub(crate) async fn remap_with_options(
        &mut self,
        mapping: RowAddrTranslator,
        owned_fragments: Option<&RoaringBitmap>,
        stream_threshold_override: Option<usize>,
        streamed_partition_counter: Option<Arc<std::sync::atomic::AtomicUsize>>,
        shared_budget: Option<Arc<SharedDecodedBudget>>,
        #[cfg(test)] subrange_rows_override: Option<usize>,
    ) -> Result<Vec<IndexFile>> {
        lance_index::resources::admission::check_unscoped_index_build("IVF remap")?;
        if self.existing_indices.is_empty() {
            return Err(Error::invalid_input(
                "No existing indices available for remapping",
            ));
        }
        let Some(ivf) = self.ivf.as_ref() else {
            return Err(Error::invalid_input("IVF model not set before remapping"));
        };

        log::info!("remap {} partitions", ivf.num_partitions());
        let existing_index = self.existing_indices[0].index.clone();
        let owned_fragments = owned_fragments.cloned().map(Arc::new);
        let memory_limit = lance_core::memory::cgroup_memory_limit_bytes();
        let is_constrained =
            lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some();
        let remap_concurrency = if is_constrained {
            1
        } else {
            get_num_compute_intensive_cpus()
        };

        let is_flat_subindex = S::name() == lance_index::vector::flat::index::FlatIndex::name();
        let is_flat_row_major_streamable = is_flat_subindex
            && matches!(
                Q::quantization_type(),
                QuantizationType::Flat | QuantizationType::FlatBin | QuantizationType::Scalar
            );
        let is_flat_rq_streamable = self.transpose_codes
            && is_flat_subindex
            && Q::quantization_type() == QuantizationType::Rabit;

        if is_flat_row_major_streamable || is_flat_rq_streamable {
            let ivf_index = existing_index
                .as_any()
                .downcast_ref::<IVFIndex<S, Q>>()
                .ok_or_else(|| Error::invalid_input("existing index is not IVF index"))?;
            let identity_field =
                pipeline::segment_identity_field::<S, Q>(self.writes_row_addr_identity())?;
            let opened_storage_row_bytes =
                lance_index::vector::shared::partition_writer::estimate_schema_row_bytes(
                    &ivf_index.storage().schema(),
                );
            let preserve_rq_error_factors =
                pipeline::indices_preserve_rq_error_factors::<S, Q>([&existing_index]);
            let rq_storage_schema = if is_flat_rq_streamable {
                let quantizer = self
                    .quantizer
                    .as_ref()
                    .ok_or_else(|| Error::invalid_input("quantizer not set before remapping"))?;
                let mut storage_fields = vec![identity_field.clone(), quantizer.field()];
                storage_fields.extend(pipeline::output_storage_extra_fields(
                    quantizer,
                    preserve_rq_error_factors,
                ));
                Some(Arc::new(arrow_schema::Schema::new(storage_fields)))
            } else {
                None
            };
            let storage_row_bytes =
                rq_storage_schema
                    .as_ref()
                    .map_or(opened_storage_row_bytes, |schema| {
                        lance_index::vector::shared::partition_writer::estimate_schema_row_bytes(
                            schema,
                        )
                        .max(opened_storage_row_bytes)
                    });

            let effective_budget = shared_budget.unwrap_or_else(|| {
                Arc::new(SharedDecodedBudget::for_memory_limit(memory_limit, 1))
            });
            let partition_budget_bytes = effective_budget.partition_budget_bytes();
            let threshold_bytes = match stream_threshold_override {
                Some(override_bytes) => override_bytes,
                None => {
                    streaming::flat_remap_stream_threshold_bytes(memory_limit, remap_concurrency)
                        .min(partition_budget_bytes / 2)
                        .max(1)
                }
            };
            let window_budget =
                lance_index::vector::shared::partition_writer::merge_window_byte_budget_for_limit(
                    memory_limit,
                );
            let chunk_target_bytes =
                lance_index::vector::shared::partition_writer::merge_chunk_target_bytes(
                    window_budget,
                );
            let readahead = if is_constrained { 1usize } else { 2usize };
            let streamed_weight_bytes = chunk_target_bytes
                .saturating_mul(readahead + 3)
                .clamp(1024, partition_budget_bytes);

            let flat_stream_config =
                is_flat_row_major_streamable.then(|| streaming::RemapFlatStreamConfig {
                    store: self.store.clone(),
                    storage_path: self.index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
                    format_version: self.format_version,
                    identity_field: identity_field.clone(),
                    #[cfg(test)]
                    subrange_rows_override,
                });

            let num_partitions = ivf.num_partitions();
            let jobs =
                stream::iter((0..num_partitions).map(move |part_id| {
                    let existing_index = existing_index.clone();
                    let mapping = mapping.clone();
                    let owned_fragments = owned_fragments.clone();
                    let streamed_partition_counter = streamed_partition_counter.clone();
                    let identity_field = identity_field.clone();
                    let rq_storage_schema = rq_storage_schema.clone();
                    let flat_stream_config = flat_stream_config.clone();

                    // `partition_size` reads authoritative stored row count from
                    // the opened auxiliary file (covering partial ownership,
                    // multivector rows, and missing manifest `physical_rows`).
                    let part_rows = existing_index.partition_size(part_id);
                    let raw_decoded_bytes = part_rows.saturating_mul(storage_row_bytes);
                    let estimated_working_set_bytes = part_rows.saturating_mul(
                        storage_row_bytes
                            .saturating_mul(2)
                            .saturating_add(size_of::<u64>()),
                    );
                    let should_stream = part_rows > 0
                        && (raw_decoded_bytes > threshold_bytes
                            || estimated_working_set_bytes > partition_budget_bytes);

                    if should_stream {
                        Ok(WeightedJob::with_permit(
                            streamed_weight_bytes,
                            move |permit| async move {
                                if let Some(counter) = streamed_partition_counter {
                                    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                }
                                let writer_fn = if let Some(storage_schema) = rq_storage_schema {
                                    #[cfg(test)]
                                    {
                                        streaming::make_remap_flat_rq_stream_writer_with_subrange::<
                                            S,
                                            Q,
                                        >(
                                            existing_index,
                                            part_id,
                                            mapping,
                                            owned_fragments,
                                            identity_field,
                                            storage_schema,
                                            subrange_rows_override,
                                        )
                                    }
                                    #[cfg(not(test))]
                                    {
                                        streaming::make_remap_flat_rq_stream_writer::<S, Q>(
                                            existing_index,
                                            part_id,
                                            mapping,
                                            owned_fragments,
                                            identity_field,
                                            storage_schema,
                                        )
                                    }
                                } else {
                                    streaming::make_remap_flat_stream_writer::<S, Q>(
                                        existing_index,
                                        part_id,
                                        mapping,
                                        owned_fragments,
                                        flat_stream_config.expect(
                                            "flat stream config must exist for Flat/FlatBin/Scalar",
                                        ),
                                    )
                                };
                                Ok((PartitionBuildResult::streamed(part_id, writer_fn), permit))
                            },
                        ))
                    } else {
                        let weight =
                            estimated_working_set_bytes.clamp(1024, partition_budget_bytes);
                        Ok(WeightedJob::with_permit(
                            weight,
                            move |mut permit| async move {
                                let ivf_index = existing_index
                                    .as_any()
                                    .downcast_ref::<IVFIndex<S, Q>>()
                                    .ok_or_else(|| {
                                        Error::invalid_input("existing index is not IVF index")
                                    })?;
                                let part = ivf_index
                                    .load_partition(part_id, false, &NoOpMetricsCollector)
                                    .await?;

                                let row_ids: Vec<u64> = part.storage.row_ids().copied().collect();
                                let mapping = resolve_shared_remap(&mapping, row_ids).await?;
                                let filtered_mapping;
                                let mapping = if let Some(owned_fragments) =
                                    owned_fragments.as_deref()
                                    && has_unowned_fragment_rows(
                                        part.storage.row_ids().copied(),
                                        owned_fragments,
                                    ) {
                                    filtered_mapping = remap_for_owned_fragments(
                                        mapping.clone(),
                                        part.storage.row_ids().copied(),
                                        owned_fragments,
                                    );
                                    &filtered_mapping
                                } else {
                                    mapping.as_ref()
                                };
                                let storage = part.storage.remap(mapping)?;
                                let index = part.index.remap(mapping, &storage)?;
                                let built = BuiltPartition::new::<S, Q>(storage, index, 0.0)?;
                                permit.reconcile(built.owned_memory_bytes(None));
                                Ok((PartitionBuildResult::built(part_id, Some(built)), permit))
                            },
                        ))
                    }
                }));

            let max_entries = if is_constrained {
                1
            } else {
                remap_concurrency
                    .saturating_mul(PARTITION_BUILD_ENTRIES_PER_WORKER)
                    .max(1)
            };
            let build_stream: BuildStream = BoundedPartitionStream::try_new_with_shared_budget(
                jobs,
                remap_concurrency,
                partition_budget_bytes,
                max_entries,
                Some(Arc::clone(&effective_budget)),
            )?
            .boxed();
            let files = Box::pin(
                self.write_partitions_with_budget(build_stream, Some(effective_budget.as_ref())),
            )
            .await?;
            return Ok(files);
        }

        let build_iter = (0..ivf.num_partitions()).map(move |part_id| {
            let existing_index = existing_index.clone();
            let mapping = mapping.clone();
            let owned_fragments = owned_fragments.clone();
            async move {
                let ivf_index = existing_index
                    .as_any()
                    .downcast_ref::<IVFIndex<S, Q>>()
                    .ok_or(Error::invalid_input("existing index is not IVF index"))?;
                let part = ivf_index
                    .load_partition(part_id, false, &NoOpMetricsCollector)
                    .await?;

                // One partition's addresses are the unit of translation; the
                // partition itself is the working set it always was.
                let row_ids: Vec<u64> = part.storage.row_ids().copied().collect();
                let mapping = resolve_shared_remap(&mapping, row_ids).await?;
                let (storage, index) = if S::name() == HNSW::name() {
                    remap_hnsw_partition(
                        ivf_index,
                        part_id,
                        mapping.clone(),
                        owned_fragments.as_deref(),
                    )
                    .await?
                } else {
                    let filtered_mapping;
                    let mapping = if let Some(owned_fragments) = owned_fragments.as_deref()
                        && has_unowned_fragment_rows(
                            part.storage.row_ids().copied(),
                            owned_fragments,
                        ) {
                        filtered_mapping = remap_for_owned_fragments(
                            mapping.clone(),
                            part.storage.row_ids().copied(),
                            owned_fragments,
                        );
                        &filtered_mapping
                    } else {
                        mapping.as_ref()
                    };
                    let storage = part.storage.remap(mapping)?;
                    let index = part.index.remap(mapping, &storage)?;
                    (storage, index)
                };
                Result::Ok(Budgeted::untracked(PartitionBuildResult::built(
                    part_id,
                    Some(BuiltPartition::new::<S, Q>(storage, index, 0.0)?),
                )))
            }
        });
        let build_stream: BuildStream =
            stream::iter(build_iter).buffered(remap_concurrency).boxed();

        // `merge_partitions` is the bulk of this future; `remap_streaming`/`remap`
        // and the 11-arm v3 dispatch (`remap_index_file_v3`) each carry a copy
        // otherwise. The eager compaction remap polls that chain under Python's
        // `block_on` on the calling thread, which overflowed the Windows
        // main-thread stack in CI (dev-profile wheel, opt-level 0, where every
        // awaited future is also a separate stack temporary of its caller).
        let files = Box::pin(self.write_partitions(build_stream)).await?;
        Ok(files)
    }

    pub fn with_ivf(&mut self, ivf: IvfModel) -> &mut Self {
        self.invalidate_prepared();
        self.ivf = Some(ivf);
        self
    }

    pub fn with_quantizer(&mut self, quantizer: Q) -> &mut Self {
        self.invalidate_prepared();
        self.quantizer = Some(quantizer);
        self
    }

    /// Read existing rows from `indices`, keeping every row they hold, in the
    /// identity domain `address_domain` names (see [`ExistingIndex`]).
    pub fn with_existing_indices(
        &mut self,
        indices: Vec<Arc<dyn VectorIndex>>,
        address_domain: bool,
    ) -> &mut Self {
        self.with_existing_index_sources(
            indices
                .into_iter()
                .map(|index| ExistingIndex::unfiltered(index, address_domain))
                .collect(),
        )
    }

    /// Read existing rows from `sources`, keeping only the rows each segment is still
    /// allowed to contribute. See [`ExistingIndex`].
    pub fn with_existing_index_sources(&mut self, sources: Vec<ExistingIndex>) -> &mut Self {
        if self
            .optimize_options
            .as_ref()
            .is_some_and(|options| !pipeline::uses_fixed_partitions(options))
        {
            self.invalidate_prepared();
        }
        self.existing_indices = sources;
        self
    }

    /// Set fragment filter for distributed indexing
    pub fn with_fragment_filter(&mut self, fragment_ids: Vec<u32>) -> &mut Self {
        // Fragment selection affects scans, but not caller-supplied values.
        if self.shuffle_reader.is_none() {
            self.invalidate_prepared();
        }
        self.fragment_filter = Some(Dataset::normalize_fragment_ids(&fragment_ids));
        self
    }

    pub fn with_optional_fragment_filter(&mut self, fragment_ids: Option<&[u32]>) -> &mut Self {
        if let Some(fragment_ids) = fragment_ids {
            self.with_fragment_filter(fragment_ids.to_vec());
        }
        self
    }

    /// Train the IVF model and quantizer but shuffle no rows, so `build()`
    /// writes an index that carries the model and nothing else.
    pub fn with_train_only(&mut self, train_only: bool) -> &mut Self {
        if train_only {
            self.invalidate_prepared();
            *self.shuffle_data_input.get_mut().unwrap() = Some(pipeline::VectorInput::Empty);
        }
        self
    }

    /// Control whether codes are transposed when building storage.
    /// This mainly affects intermediate PQ/RQ storage when building distributed indices.
    pub fn with_transpose(&mut self, transpose: bool) -> &mut Self {
        self.transpose_codes = transpose;
        self
    }

    /// Rows per partition the index was created for. Split and join thresholds
    /// are derived from it; without it the index type's default is used.
    pub fn with_target_partition_size(
        &mut self,
        target_partition_size: Option<usize>,
    ) -> &mut Self {
        if self
            .optimize_options
            .as_ref()
            .is_some_and(|options| !pipeline::uses_fixed_partitions(options))
        {
            self.invalidate_prepared();
        }
        self.target_partition_size = target_partition_size;
        self
    }

    /// Set the progress callback for index building.
    pub fn with_progress(&mut self, progress: Arc<dyn IndexBuildProgress>) -> &mut Self {
        self.progress = progress;
        self
    }

    /// Let the merge step leave up to `depth` storage batches' page writes pending while the
    /// next batches are encoded. The default, 0, writes each batch before starting the next.
    /// A deeper pipeline holds roughly `depth` partitions of encoded pages in memory.
    pub fn with_merge_write_pipeline_depth(&mut self, depth: usize) -> &mut Self {
        self.merge_write_pipeline_depth = depth;
        self
    }

    #[instrument(name = "load_or_build_ivf", level = "debug", skip_all)]
    /// Attach an unindexed input stream. The shuffle is deferred until
    /// `build()` so progress reporting wraps the actual shuffle work.
    /// Data must have schema | ROW_ID | vector_column |.
    ///
    /// Passing `None` records "no unindexed data", so `build()` will not
    /// fall back to re-scanning the dataset.
    pub fn shuffle_data_input(
        &mut self,
        data: Option<impl RecordBatchStream + Unpin + 'static>,
    ) -> &mut Self {
        self.invalidate_prepared();
        *self.shuffle_data_input.lock().unwrap() = Some(match data {
            Some(data) => pipeline::VectorInput::Stream(data.boxed()),
            None => pipeline::VectorInput::Empty,
        });
        self
    }

    /// Eagerly shuffle the supplied rows. Automatic incremental updates retain
    /// the raw values so a later `build()` can assign them under split centroids.
    /// Input rows must contain `_rowid` and the vector column; `None` selects no
    /// new rows. Fresh and fixed-model builds also accept prepared codes.
    ///
    /// With a process-wide index build policy installed, supplying a stream
    /// returns [`Error::NotSupported`] before polling it or creating scratch.
    /// [`Self::shuffle_data_input`] defers admission to [`Self::build`].
    pub async fn shuffle_data(
        &mut self,
        data: Option<impl Stream<Item = Result<RecordBatch>> + Unpin + Send + 'static>,
    ) -> Result<&mut Self> {
        if data.is_some() {
            lance_index::resources::admission::check_unscoped_index_build("IVF eager shuffle")?;
        }
        if self.ivf.is_none() {
            return Err(Error::invalid_input("IVF not set before shuffle data"));
        }
        self.invalidate_prepared();
        let Some(data) = data else {
            *self.shuffle_data_input.get_mut().unwrap() = Some(pipeline::VectorInput::Empty);
            return Ok(self);
        };
        if self.quantizer.is_none() {
            return Err(Error::invalid_input(
                "quantizer not set before shuffle data",
            ));
        }
        let input = pipeline::BuildInput {
            ivf: self.ivf.take(),
            quantizer: self.quantizer.take(),
            vectors: pipeline::VectorInput::Stream(data.boxed()),
            update: None,
            spill_scope: self.spill_scope.take(),
        };
        {
            let mut guard = BuildInputGuard {
                builder: self,
                input,
            };
            let options = guard.builder.build_options();
            let automatic = options
                .optimize_options
                .as_ref()
                .is_some_and(|options| !pipeline::uses_fixed_partitions(options));
            let raw = if automatic {
                let dataset = options.dataset.as_ref().ok_or_else(|| {
                    Error::invalid_input("dataset missing before explicit shuffle")
                })?;
                let model = guard
                    .input
                    .ivf
                    .as_ref()
                    .ok_or_else(|| Error::internal("IVF missing before explicit shuffle"))?;
                ivf_update::validate_reference(dataset, &options.column, model).await?;
                let op_scope = guard.input.spill_scope.clone();
                Some(
                    pipeline::prepare_replayable(
                        &options,
                        &mut guard.input.vectors,
                        op_scope.as_ref(),
                    )
                    .await?,
                )
            } else {
                None
            };
            let ivf = guard
                .input
                .ivf
                .as_ref()
                .ok_or_else(|| Error::internal("IVF missing during explicit shuffle"))?;
            let quantizer = guard
                .input
                .quantizer
                .as_ref()
                .ok_or_else(|| Error::internal("quantizer missing during explicit shuffle"))?;
            let shuffler = options
                .shuffler
                .as_deref()
                .ok_or_else(|| Error::invalid_input("shuffler not set before shuffle data"))?;
            // Explicit `shuffle_data` uses a non-windowed single-reader shuffler that
            // cannot adaptively subdivide on `DiskCapExceeded`. Follow the same
            // parent-store policy as `pipeline::build_index` rather than inheriting a
            // retained windowed-optimize `OperationSpillScope` cap across retries.
            if let Some(source) = raw {
                let reader = pipeline::shuffle_and_quantize(
                    &options,
                    ivf,
                    quantizer,
                    source.open().await?,
                    shuffler,
                    None,
                    None,
                )
                .await?;
                guard.input.vectors = pipeline::VectorInput::Shuffled { source, reader };
            } else {
                let pipeline::VectorInput::Stream(data) =
                    std::mem::replace(&mut guard.input.vectors, pipeline::VectorInput::Consumed)
                else {
                    return Err(Error::internal("explicit shuffle lost its stream"));
                };
                let reader = pipeline::shuffle_and_quantize(
                    &options, ivf, quantizer, data, shuffler, None, None,
                )
                .await?;
                guard.input.vectors = pipeline::VectorInput::Prepared(reader);
            }
        }
        Ok(self)
    }

    /// Whether the segment this build writes is stamped from
    /// `VECTOR_ROW_ADDR_DOMAIN_VERSION` onward, which is exactly when the
    /// auxiliary file names its identity column `_rowaddr`.
    ///
    /// Without stable row ids a row id and a row address are the same number
    /// and the segment keeps its subtype's `row_id_domain_version`, so the
    /// column keeps the older name too and an older reader still understands
    /// the file it reads.
    fn writes_row_addr_identity(&self) -> bool {
        self.dataset
            .as_ref()
            .is_some_and(|dataset| dataset.manifest.uses_stable_row_ids())
            && self.address_domain()
    }

    /// The identity domain the partitions this build reads and writes are in:
    /// whatever the segments it extends store, and for a fresh build what
    /// [`fresh_vector_build_address_domain`] decides -- the same decision
    /// `create_index` stamps onto the segment's `index_version`, so the two
    /// agree. A split or join re-reads raw vectors by this.
    fn address_domain(&self) -> bool {
        match self.existing_indices.first() {
            Some(existing) => existing.stores_row_addrs(),
            None => self.dataset.as_ref().is_some_and(|dataset| {
                fresh_vector_build_address_domain(dataset, self.ivf_params.as_ref())
            }),
        }
    }

    async fn write_partitions(&self, build_stream: BuildStream) -> Result<Vec<IndexFile>> {
        self.write_partitions_with_budget(build_stream, None).await
    }

    async fn write_partitions_with_budget(
        &self,
        build_stream: BuildStream,
        shared_budget: Option<&SharedDecodedBudget>,
    ) -> Result<Vec<IndexFile>> {
        let ivf = self
            .ivf
            .as_ref()
            .ok_or_else(|| Error::invalid_input("IVF not set before merge partitions"))?;
        let quantizer = self
            .quantizer
            .as_ref()
            .ok_or_else(|| Error::invalid_input("quantizer not set before merge partitions"))?;
        let preserve_rq_error_factors = pipeline::indices_preserve_rq_error_factors::<S, Q>(
            self.existing_indices.iter().map(|source| &source.index),
        );
        let layout = pipeline::merge_layout_with_rq_error_factors::<S, Q>(
            quantizer,
            self.sub_index_params.as_ref(),
            self.transpose_codes,
            self.writes_row_addr_identity(),
            preserve_rq_error_factors,
        )?;
        let target = MergeTarget {
            store: &self.store,
            index_dir: &self.index_dir,
            format_version: self.format_version,
            distance_type: self.distance_type,
            transpose_codes: self.transpose_codes,
            progress: self.progress.clone(),
            // A build adds the loss the shuffle already computed; a remap
            // keeps the loss unchanged.
            shuffle_loss: self
                .shuffle_reader
                .as_ref()
                .map(|shuffle| shuffle.reader.total_loss()),
            write_pipeline_depth: self.merge_write_pipeline_depth,
            non_colocated_writer_cache_bytes: shared_budget
                .map(|budget| budget.per_builder_writer_cache_bytes() as u64),
        };
        merge_partitions(ivf, target, layout, build_stream).await
    }
}

fn effective_target_partition_size<S: IvfSubIndex, Q: Quantization>(
    target: Option<usize>,
) -> Result<usize> {
    match target {
        Some(size) => Ok(size),
        None => Ok(IndexType::try_from(
            index_type_string(S::name().try_into()?, Q::quantization_type()).as_str(),
        )?
        .target_partition_size()),
    }
}

#[cfg(test)]
type OversizedPartitionStreamFn =
    Arc<dyn Fn(Arc<dyn ShuffleReader>, usize) -> streaming::StreamPartitionWriterFn + Send + Sync>;

type OversizedPartitionStreamWithBrokerFn = Arc<
    dyn Fn(
            Arc<dyn ShuffleReader>,
            usize,
            Option<Arc<MemoryPoolBroker>>,
        ) -> streaming::StreamPartitionWriterFn
        + Send
        + Sync,
>;

#[allow(clippy::too_many_arguments)]
fn make_singleton_pool_job(
    reader: Arc<dyn ShuffleReader>,
    partition_id: usize,
    estimated_decoded_bytes: usize,
    build_partition: BuildPartitionFn,
    cpu_permits: Arc<Semaphore>,
    broker: Arc<MemoryPoolBroker>,
    stream_oversized_flat: Option<OversizedPartitionStreamWithBrokerFn>,
) -> WeightedJob<FreshWindowBuildStream> {
    let reader_start = Arc::clone(&reader);
    let broker_start = Arc::clone(&broker);
    let start =
        move |mut admission: crate::index::vector::bounded_partition_stream::AdmissionPermit| async move {
            // Reuse the pre-reserved admission lease budget for bounded physical
            // reads so we never double-charge the pool for the same singleton.
            let read_budget = BoundedReadBudget::PreReserved {
                budget_bytes: admission.reserved_bytes(),
            };
            let mut batches = Vec::new();
            let mut loss = 0.0;
            let mut decoded_bytes = 0usize;
            if let Some(mut stream) = reader_start
                .read_partition_bounded(partition_id, read_budget)
                .await?
            {
                while let Some(batch) = stream.try_next().await? {
                    loss += batch
                        .metadata()
                        .get(LOSS_METADATA_KEY)
                        .map(|value| value.parse::<f64>().unwrap_or(0.0))
                        .unwrap_or(0.0);
                    decoded_bytes =
                        batch
                            .columns()
                            .iter()
                            .try_fold(decoded_bytes, |total, array| {
                                total
                                    .checked_add(array.get_array_memory_size())
                                    .ok_or_else(|| {
                                        Error::internal(format!(
                                            "decoded byte count overflow for partition {}",
                                            partition_id
                                        ))
                                    })
                            })?;
                    batches.push(batch.drop_column(PART_ID_COLUMN)?);
                }
            } else if reader_start.partition_size(partition_id)? > 0 {
                return Err(Error::invalid_input(format!(
                    "partition {} is empty",
                    partition_id
                )));
            }
            admission.reconcile(decoded_bytes);
            let input_guard = admission
                .take_broker_lease()
                .map(|lease| Arc::new(memory_pool::WindowInputGuard::new(lease, &batches)));

            let entry_permits = Arc::new(Semaphore::new(1));
            let entry_permit = entry_permits
                .acquire_owned()
                .await
                .map_err(|_| Error::internal("partition entry semaphore was closed"))?;
            let inline_build = bounded_vector_scan_batch_bytes().is_some();
            let builds: FreshWindowBuildStream = stream::once(async move {
                let _cpu_permit = cpu_permits
                    .acquire_owned()
                    .await
                    .map_err(|_| Error::internal("partition build CPU semaphore was closed"))?;
                let broker_for_cpu = Arc::clone(&broker_start);
                let (built, output_lease) = run_cpu_bounded(inline_build, move || {
                    let mut built = build_partition(partition_id, batches, loss, Vec::new())?;
                    let output_lease = if let Some(built_part) = built.as_mut() {
                        built_part.compact_shared_outputs()?;
                        drop(input_guard);
                        Some(
                            broker_for_cpu
                                .acquire_or_record_debt(built_part.owned_memory_bytes(None)),
                        )
                    } else {
                        drop(input_guard);
                        None
                    };
                    Ok::<_, Error>((built, output_lease))
                })
                .await?;
                Ok((
                    PartitionBuildResult::built(partition_id, built),
                    entry_permit,
                    output_lease,
                ))
            })
            .boxed();
            Ok::<(FreshWindowBuildStream, _), Error>((builds, admission))
        };

    if let Some(make_stream_writer) = stream_oversized_flat {
        let reader_fb = Arc::clone(&reader);
        let broker_fb = Arc::clone(&broker);
        WeightedJob::with_pool_fallback(estimated_decoded_bytes, start, move || {
            vector_memory_pool_spill_metrics()
                .fresh_stream_fallbacks
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PoolFallback::StreamExclusive(Box::new(move |admission| {
                Box::pin(async move {
                    let writer_fn =
                        make_stream_writer(reader_fb, partition_id, Some(Arc::clone(&broker_fb)));
                    let entry_permits = Arc::new(Semaphore::new(1));
                    let entry_permit = entry_permits
                        .acquire_owned()
                        .await
                        .map_err(|_| Error::internal("partition entry semaphore was closed"))?;
                    let builds: FreshWindowBuildStream = stream::once(async move {
                        Ok((
                            PartitionBuildResult::streamed(partition_id, writer_fn),
                            entry_permit,
                            None,
                        ))
                    })
                    .boxed();
                    Ok::<(FreshWindowBuildStream, _), Error>((builds, admission))
                })
            }))
        })
    } else {
        WeightedJob::with_permit(estimated_decoded_bytes, start)
    }
}

#[cfg(test)]
fn build_fresh_partitions_windowed(
    reader: Arc<dyn ShuffleReader>,
    num_partitions: usize,
    build_partition: BuildPartitionFn,
    limits: FreshPartitionBuildLimits,
    stream_oversized_flat: Option<OversizedPartitionStreamFn>,
) -> Result<BuildStream> {
    let wrapped = stream_oversized_flat.map(|f| -> OversizedPartitionStreamWithBrokerFn {
        Arc::new(move |r, pid, _broker| f(r, pid))
    });
    build_fresh_partitions_windowed_with_pool(
        reader,
        num_partitions,
        build_partition,
        limits,
        wrapped,
        None,
    )
}

fn build_fresh_partitions_windowed_with_pool(
    reader: Arc<dyn ShuffleReader>,
    num_partitions: usize,
    build_partition: BuildPartitionFn,
    limits: FreshPartitionBuildLimits,
    stream_oversized_flat: Option<OversizedPartitionStreamWithBrokerFn>,
    memory_pool: Option<Arc<dyn MemoryPool>>,
) -> Result<BuildStream> {
    let compute_cpus = get_num_compute_intensive_cpus().max(1);
    let window_concurrency = limits.window_concurrency.min(compute_cpus).max(1);
    let partition_concurrency = limits.partition_concurrency.min(compute_cpus).max(1);
    let max_entries = limits
        .max_entries
        .max(1)
        .min(partition_concurrency.saturating_mul(PARTITION_BUILD_ENTRIES_PER_WORKER));
    let cpu_permits = Arc::new(Semaphore::new(partition_concurrency));
    let inline_build = bounded_vector_scan_batch_bytes().is_some();
    let broker = memory_pool.map(|pool| MemoryPoolBroker::new(pool, "IvfPartitionBuild"));
    let compact_shared_outputs = broker.as_ref().is_some_and(|broker| {
        memory_pool::should_compact_shared_outputs(
            broker.pool().as_ref(),
            lance_core::memory::cgroup_memory_limit_bytes(),
            limits.decoded_budget_bytes,
        )
    });
    let broker_for_jobs = broker.clone();
    let jobs = stream::try_unfold(0usize, move |next_partition_id| {
        let reader = reader.clone();
        let build_partition = build_partition.clone();
        let cpu_permits = cpu_permits.clone();
        let stream_oversized_flat = stream_oversized_flat.clone();
        let broker = broker_for_jobs.clone();
        async move {
            if next_partition_id == num_partitions {
                return Ok(None);
            }
            let plan = reader.plan_partition_window(
                next_partition_id,
                limits.window_bytes,
            )?;
            if plan.partition_range.start != next_partition_id
                || plan.partition_range.end <= plan.partition_range.start
                || plan.partition_range.end > num_partitions
            {
                return Err(Error::internal(format!(
                    "shuffle reader planned invalid partition window {:?}; expected a non-empty window starting at {} within {} partitions",
                    plan.partition_range, next_partition_id, num_partitions
                )));
            }
            let next_partition_id = plan.partition_range.end;
            let planned_range = plan.partition_range;

            // Oversized singleton for FlatIndex: bypass `read_partition_window`
            // so neither the shuffle reader nor `StorageBuilder::build`
            // materializes the full partition in memory. `BoundedPartitionStream`
            // admits this job only when `current_entries == 0` and holds its
            // permit until `merge_partitions` finishes streaming the partition.
            if planned_range.len() == 1
                && plan.estimated_decoded_bytes > limits.decoded_budget_bytes
                && let Some(make_stream_writer) = stream_oversized_flat.clone()
            {
                let partition_id = planned_range.start;
                if broker.is_some() {
                    vector_memory_pool_spill_metrics()
                        .static_oversized_stream_routes
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let broker_for_stream = broker.clone();
                let start = move |admission: crate::index::vector::bounded_partition_stream::AdmissionPermit| async move {
                    let writer_fn = make_stream_writer(reader, partition_id, broker_for_stream);
                    let entry_permits = Arc::new(Semaphore::new(1));
                    let entry_permit = entry_permits.acquire_owned().await.map_err(|_| {
                        Error::internal("partition entry semaphore was closed")
                    })?;
                    let builds: FreshWindowBuildStream = stream::once(async move {
                        Ok((
                            PartitionBuildResult::streamed(partition_id, writer_fn),
                            entry_permit,
                            None,
                        ))
                    })
                    .boxed();
                    Ok::<(FreshWindowBuildStream, _), Error>((builds, admission))
                };
                let job = if broker.is_some() {
                    WeightedJob::exclusive_streaming(Box::new(move |admission| {
                        Box::pin(start(admission))
                    }))
                } else {
                    WeightedJob::with_permit(plan.estimated_decoded_bytes, start)
                };
                return Ok(Some((job, next_partition_id)));
            }

            if let Some(broker) = &broker
                && planned_range.len() == 1
            {
                let job = make_singleton_pool_job(
                    reader,
                    planned_range.start,
                    plan.estimated_decoded_bytes,
                    build_partition,
                    cpu_permits,
                    Arc::clone(broker),
                    stream_oversized_flat,
                );
                return Ok(Some((job, next_partition_id)));
            }

            let window_entry_limit = partition_window_entry_limit(
                &planned_range,
                num_partitions,
                max_entries,
                window_concurrency,
            );
            let reader_win = Arc::clone(&reader);
            let build_partition_win = Arc::clone(&build_partition);
            let cpu_permits_win = Arc::clone(&cpu_permits);
            let broker_win = broker.clone();
            let planned_range_win = planned_range.clone();
            let start = move |mut admission: crate::index::vector::bounded_partition_stream::AdmissionPermit| async move {
                let mut window = reader_win
                    .read_partition_window(planned_range_win.start, limits.window_bytes)
                    .await?;
                if window.partition_range != planned_range_win
                    || window.partitions.len() != planned_range_win.len()
                {
                    return Err(Error::internal(format!(
                        "shuffle reader returned partition window {:?} with {} entries after planning {:?}",
                        window.partition_range,
                        window.partitions.len(),
                        planned_range_win
                    )));
                }
                for (expected_partition_id, partition) in
                    planned_range_win.clone().zip(&window.partitions)
                {
                    if partition.partition_id != expected_partition_id {
                        return Err(Error::internal(format!(
                            "shuffle reader window {:?} returned partition id {} at position {}",
                            planned_range_win,
                            partition.partition_id,
                            expected_partition_id - planned_range_win.start
                        )));
                    }
                }

                let count_stream_bytes = window.materialized_decoded_bytes.is_none();
                let mut decoded_bytes = window.materialized_decoded_bytes.unwrap_or_default();
                let mut inputs = Vec::with_capacity(window.partitions.len());
                for mut partition in window.partitions.drain(..) {
                    let mut batches = Vec::new();
                    let mut loss = 0.0;
                    if partition.data.is_none()
                        && reader_win.partition_size(partition.partition_id)? > 0
                    {
                        return Err(Error::invalid_input(format!(
                            "partition {} is empty",
                            partition.partition_id
                        )));
                    }
                    if let Some(mut data) = partition.data.take() {
                        while let Some(batch) = data.try_next().await? {
                            loss += batch
                                .metadata()
                                .get(LOSS_METADATA_KEY)
                                .map(|value| value.parse::<f64>().unwrap_or(0.0))
                                .unwrap_or(0.0);
                            if count_stream_bytes {
                                decoded_bytes = batch.columns().iter().try_fold(
                                    decoded_bytes,
                                    |total, array| {
                                        total
                                            .checked_add(array.get_array_memory_size())
                                            .ok_or_else(|| {
                                                Error::internal(format!(
                                                    "decoded byte count overflow for partition {}",
                                                    partition.partition_id
                                                ))
                                            })
                                    },
                                )?;
                            }
                            batches.push(batch.drop_column(PART_ID_COLUMN)?);
                        }
                    }
                    inputs.push(FreshPartitionInput {
                        partition_id: partition.partition_id,
                        batches,
                        loss,
                    });
                }
                admission.reconcile(decoded_bytes);
                // Detach the window's input lease from `AdmissionPermit` into
                // `Arc<WindowInputGuard>` moved into `spawn_cpu` so it drops
                // as soon as the window's builds finish instead of staying
                // pinned behind `OrderedPartitionResults`.
                let input_guard = admission.take_broker_lease().map(|lease| {
                    Arc::new(memory_pool::WindowInputGuard::new(
                        lease,
                        inputs.iter().flat_map(|part| part.batches.iter()),
                    ))
                });

                // Multiple windows each own a small FIFO entry budget so a
                // later window cannot consume every slot needed for the
                // oldest window to make ordered progress. If the whole
                // shuffle fits in one window, that window owns the complete
                // entry budget and can use the full CPU concurrency.
                let entry_permits = Arc::new(Semaphore::new(window_entry_limit));
                let builds = admit_partition_inputs(inputs, entry_permits)
                    .map_ok(move |(input, entry_permit)| {
                        let build_partition = build_partition_win.clone();
                        let cpu_permits = cpu_permits_win.clone();
                        let broker = broker_win.clone();
                        let input_guard = input_guard.clone();
                        async move {
                            let partition_id = input.partition_id;
                            let loss = input.loss;
                            let _cpu_permit =
                                cpu_permits.acquire_owned().await.map_err(|_| {
                                    Error::internal("partition build CPU semaphore was closed")
                                })?;
                            let (built, output_lease) = run_cpu_bounded(inline_build, move || {
                                let mut built = build_partition(
                                    partition_id,
                                    input.batches,
                                    loss,
                                    Vec::new(),
                                )?;
                                let output_lease =
                                    if let (Some(broker), Some(built_part)) = (&broker, built.as_mut())
                                    {
                                        let extra_bytes = if compact_shared_outputs {
                                            built_part.compact_shared_outputs()?;
                                            drop(input_guard);
                                            built_part.owned_memory_bytes(None)
                                        } else {
                                            let covered =
                                                input_guard.as_deref().map(|g| g.covered_memory());
                                            let extra = built_part.owned_memory_bytes(covered);
                                            built_part.attach_shared_input_guard(input_guard);
                                            extra
                                        };
                                        Some(if extra_bytes > 0 {
                                            broker.acquire_or_record_debt(extra_bytes)
                                        } else {
                                            broker.empty_lease()
                                        })
                                    } else {
                                        drop(input_guard);
                                        None
                                    };
                                Ok::<_, Error>((built, output_lease))
                            })
                            .await?;
                            Ok::<_, Error>((
                                PartitionBuildResult::built(partition_id, built),
                                entry_permit,
                                output_lease,
                            ))
                        }
                    })
                    .try_buffer_unordered(partition_concurrency)
                    .boxed();
                Ok::<(FreshWindowBuildStream, _), Error>((builds, admission))
            };

            let job = if let Some(broker) = broker {
                // Fallback when the multi-partition window does not fit the
                // pool: split into ascending singleton jobs via `front_queue`.
                WeightedJob::with_pool_fallback(
                    plan.estimated_decoded_bytes,
                    start,
                    move || {
                        vector_memory_pool_spill_metrics()
                            .window_split_events
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let per_part_est = (plan.estimated_decoded_bytes
                            / planned_range.len().max(1))
                            .max(1);
                        let children = planned_range
                            .map(|pid| {
                                let est = reader
                                    .plan_partition_window(pid, 1)
                                    .map(|p| p.estimated_decoded_bytes)
                                    .unwrap_or(per_part_est);
                                make_singleton_pool_job(
                                    Arc::clone(&reader),
                                    pid,
                                    est,
                                    Arc::clone(&build_partition),
                                    Arc::clone(&cpu_permits),
                                    Arc::clone(&broker),
                                    stream_oversized_flat.clone(),
                                )
                            })
                            .collect();
                        PoolFallback::SplitInto(children)
                    },
                )
            } else {
                WeightedJob::with_permit(plan.estimated_decoded_bytes, start)
            };
            Ok(Some((job, next_partition_id)))
        }
    })
    .boxed();

    let windows = match broker {
        Some(broker) => BoundedPartitionStream::try_new_with_memory_pool(
            jobs,
            window_concurrency,
            limits.decoded_budget_bytes,
            window_concurrency,
            broker,
        )?,
        None => BoundedPartitionStream::try_new(
            jobs,
            window_concurrency,
            limits.decoded_budget_bytes,
            // One admission entry per outstanding window. Together with each
            // window's entry limit above, this bounds partition results by
            // `max_entries` even after an inner stream has finished.
            window_concurrency,
        )?,
    };
    Ok(windows
        .map_ok(|window| {
            let Budgeted {
                value: builds,
                permit,
                entry_permit,
                output_lease: _,
            } = window;
            debug_assert!(entry_permit.is_none());
            builds.map_ok(move |(value, entry_permit, output_lease)| Budgeted {
                value,
                permit: permit.clone(),
                entry_permit: Some(entry_permit),
                output_lease,
            })
        })
        .try_flatten_unordered(Some(window_concurrency))
        .boxed())
}

#[instrument(name = "take_partition_batches", level = "debug", skip_all)]
async fn take_partition_batches(
    part_id: usize,
    existing_indices: &[ExistingIndex],
    reader: Option<&dyn ShuffleReader>,
) -> Result<(Vec<RecordBatch>, f64)> {
    let mut batches = Vec::new();
    for source in existing_indices.iter() {
        // Skip if this partition doesn't exist in the existing index
        // This can happen after a split creates a new partition
        if part_id >= source.index.ivf_model().num_partitions() {
            continue;
        }

        // Resolved before the partition is decoded: partitions are built
        // concurrently, so whichever one builds the filter would otherwise hold a
        // decoded partition per in-flight task while the rest wait on it.
        let old_data_filter = source.old_data_filter().await?;

        let mut part_batches = source.index.partition_storage_batches(part_id).await?;
        // for PQ, the PQ codes are transposed, so we need to transpose them back
        match source.index.sub_index_type().1 {
            QuantizationType::Product => {
                for batch in part_batches.iter_mut() {
                    if batch.num_rows() == 0 {
                        continue;
                    }

                    let codes = batch[PQ_CODE_COLUMN]
                        .as_fixed_size_list()
                        .values()
                        .as_primitive::<datatypes::UInt8Type>();
                    let codes_num_bytes = codes.len() / batch.num_rows();
                    let original_codes = transpose(codes, codes_num_bytes, batch.num_rows());
                    let original_codes = FixedSizeListArray::try_new_from_values(
                        original_codes,
                        codes_num_bytes as i32,
                    )?;
                    *batch = batch
                        .replace_column_by_name(PQ_CODE_COLUMN, Arc::new(original_codes))?
                        .drop_column(PART_ID_COLUMN)?;
                }
            }
            QuantizationType::Rabit => {
                for batch in part_batches.iter_mut() {
                    if batch.num_rows() == 0 {
                        continue;
                    }

                    let codes = batch[RABIT_CODE_COLUMN].as_fixed_size_list();
                    let original_codes = unpack_codes(codes);
                    *batch = batch
                        .replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(original_codes))?
                        .drop_column(PART_ID_COLUMN)?;
                }
            }
            _ => {}
        }

        // Drop rows this segment may no longer contribute. They are physically
        // still in its index file, and the merged segment covers their live copies
        // again, so keeping them would emit the same row twice.
        if let Some(filter) = old_data_filter {
            for batch in part_batches.iter_mut() {
                let keep = filter.filter_row_ids(batch[ROW_ID].as_primitive::<UInt64Type>());
                if keep.true_count() < batch.num_rows() {
                    *batch = arrow::compute::filter_record_batch(batch, &keep)?;
                }
            }
        }

        batches.extend(part_batches);
    }

    let mut loss = 0.0;
    // Skip if this partition doesn't exist in the reader
    // This can happen after a split creates a new partition
    if let Some(reader) = reader
        && reader.partition_size(part_id)? > 0
    {
        let mut partition_data =
            reader
                .read_partition(part_id)
                .await?
                .ok_or(Error::invalid_input(format!(
                    "partition {} is empty",
                    part_id
                )))?;
        while let Some(batch) = partition_data.try_next().await? {
            loss += batch
                .metadata()
                .get(LOSS_METADATA_KEY)
                .map(|s| s.parse::<f64>().unwrap_or(0.0))
                .unwrap_or(0.0);
            batches.push(batch.drop_column(PART_ID_COLUMN)?);
        }
    }

    Ok((batches, loss))
}

/// Where and how `merge_partitions` writes the index files.
struct MergeTarget<'a> {
    store: &'a Storage,
    index_dir: &'a Path,
    format_version: ConcreteFileVersion,
    distance_type: DistanceType,
    transpose_codes: bool,
    progress: Arc<dyn IndexBuildProgress>,
    /// `Some` when building from a shuffle, holding the loss the shuffle
    /// computed; `None` when remapping, which keeps the loss unchanged.
    shuffle_loss: Option<Option<f64>>,
    /// Storage batches whose page writes may stay pending behind the next batch's encodes
    /// (`FileWriter::write_batch_deferred`); 0 writes each batch before the next.
    write_pipeline_depth: usize,
    /// Optional per-builder `FileWriterOptions::data_cache_bytes` cap applied
    /// when `colocate_partition_pages == false` on uncapped hosts so concurrent
    /// remap builders bound aggregate cross-partition writer retention.
    non_colocated_writer_cache_bytes: Option<u64>,
}

/// Heuristic ceiling on estimated `auxiliary.idx` page descriptors
/// (`num_partitions * num_storage_cols`) for default-on per-partition page
/// colocation on flat-subindex `IVF_PQ`, `IVF_RQ`, `IVF_SQ`, and `IVF_FLAT`
/// indexes. Wide vector columns may emit multiple contiguous pages when a
/// partition exceeds `FileWriterOptions::data_cache_bytes`.
const MAX_COLOCATED_AUX_PAGES: usize = 65_536;

fn should_colocate_partition_pages(
    index_type: &str,
    num_partitions: usize,
    num_storage_cols: usize,
) -> bool {
    // Strictly scoped to flat-subindex IVF_PQ, IVF_RQ, IVF_SQ, and IVF_FLAT;
    // HNSW variants (IVF_HNSW_PQ, IVF_HNSW_RQ, IVF_HNSW_SQ, IVF_HNSW_FLAT)
    // stay excluded even under env override.
    if !matches!(index_type, "IVF_PQ" | "IVF_RQ" | "IVF_SQ" | "IVF_FLAT") {
        return false;
    }
    match std::env::var("LANCE_IVF_COLOCATE_PARTITION_PAGES") {
        Ok(value) => !matches!(
            value.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        Err(_) => {
            num_partitions > 0
                && num_storage_cols > 0
                && num_partitions.saturating_mul(num_storage_cols) <= MAX_COLOCATED_AUX_PAGES
        }
    }
}

#[instrument(name = "merge_partitions", level = "debug", skip_all)]
async fn merge_partitions(
    ivf: &IvfModel,
    target: MergeTarget<'_>,
    layout: MergeLayout,
    mut build_stream: BuildStream,
) -> Result<Vec<IndexFile>> {
    let MergeTarget {
        store,
        index_dir,
        format_version,
        distance_type,
        transpose_codes,
        progress,
        shuffle_loss,
        write_pipeline_depth,
        non_colocated_writer_cache_bytes,
    } = target;
    let MergeLayout {
        quantization_type,
        identity_field,
        storage_fields,
        index_schema,
        sub_index_metadata_key,
        empty_partition_metadata,
        index_type: index_type_str,
        quantizer_metadata,
    } = layout;
    let is_pq = quantization_type == QuantizationType::Product;
    let is_rq = quantization_type == QuantizationType::Rabit;
    let is_flat = quantization_type == QuantizationType::Flat;

    // prepare the final writers
    let storage_path = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
    let index_path = index_dir.clone().join(INDEX_FILE_NAME);

    let num_storage_cols = storage_fields.len();
    let num_partitions = ivf.num_partitions();
    let colocate_partition_pages =
        should_colocate_partition_pages(&index_type_str, num_partitions, num_storage_cols);
    let writer_data_cache_bytes = bounded_vector_scan_batch_bytes()
        .map(|bytes| bytes as u64)
        .or_else(|| {
            (!colocate_partition_pages)
                .then_some(non_colocated_writer_cache_bytes)
                .flatten()
        });
    let writer_options = FileWriterOptions {
        data_cache_bytes: writer_data_cache_bytes,
        ..Default::default()
    };
    let mut storage_writer = if is_flat {
        None
    } else {
        let storage_schema: Schema = (&arrow_schema::Schema::new(storage_fields)).try_into()?;
        Some(file_versions::create_writer(
            format_version,
            store.create(&storage_path).await?,
            storage_schema,
            writer_options.clone(),
        )?)
    };
    let mut index_writer = file_versions::create_writer(
        format_version,
        store.create(&index_path).await?,
        index_schema,
        writer_options.clone(),
    )?;

    // maintain the IVF partitions
    let mut storage_ivf = IvfModel::empty();
    let mut index_ivf = IvfModel::new(ivf.centroids.clone().unwrap(), ivf.loss);
    let mut partition_index_metadata = Vec::with_capacity(num_partitions);

    let mut ordered_results = OrderedPartitionResults::new(num_partitions);
    let mut total_loss = 0.0;
    log::info!("merging {} partitions", num_partitions);
    while let Some(result) = build_stream.try_next().await? {
        let partition_id = result.value.partition_id;
        ordered_results.push(partition_id, result)?;

        while let Some((partition_id, result)) = ordered_results.pop_next() {
            let Budgeted {
                value:
                    PartitionBuildResult {
                        payload,
                        extra_loss,
                        ..
                    },
                permit: _permit,
                entry_permit: _entry_permit,
                output_lease: _output_lease,
            } = result;
            total_loss += extra_loss;
            let completed_partitions = partition_id + 1;
            progress
                .stage_progress("merge_partitions", completed_partitions as u64)
                .await?;
            let part = match payload {
                PartitionBuildPayload::Built(part) => part,
                PartitionBuildPayload::Streamed(stream_fn) => {
                    let (updated_writer, written_rows, loss) = stream_fn(
                        storage_writer,
                        colocate_partition_pages,
                        writer_options.clone(),
                    )
                    .await?;
                    storage_writer = updated_writer;
                    total_loss += loss;
                    storage_ivf.add_partition(u32::try_from(written_rows).map_err(|_| {
                        Error::index(format!(
                            "partition {} exceeds u32 row capacity",
                            partition_id
                        ))
                    })?);
                    index_ivf.add_partition(0);
                    partition_index_metadata.push(empty_partition_metadata.clone());
                    continue;
                }
            };
            let Some(BuiltPartition {
                storage_batches,
                index_batch,
                loss,
                _shared_input_guard,
            }) = part
            else {
                log::warn!("partition {} is empty, skipping", partition_id);

                storage_ivf.add_partition(0);
                index_ivf.add_partition(0);
                // Sub-indexes that need per-partition metadata on disk
                // (HNSW) serialize it here; it must carry the segment's
                // build parameters, not type defaults.
                partition_index_metadata.push(empty_partition_metadata.clone());

                continue;
            };
            total_loss += loss;

            match storage_batches {
                None => storage_ivf.add_partition(0),
                Some(storage_batches) => {
                    for mut batch in storage_batches {
                        batch = rename_identity_column(batch, &identity_field)?;
                        if is_pq
                            && !transpose_codes
                            && batch.num_rows() > 0
                            && batch.column_by_name(PQ_CODE_COLUMN).is_some()
                        {
                            let codes_fsl = batch
                                .column_by_name(PQ_CODE_COLUMN)
                                .unwrap()
                                .as_fixed_size_list();
                            let num_rows = batch.num_rows();
                            let bytes_per_code = codes_fsl.value_length() as usize;
                            let codes = codes_fsl.values().as_primitive::<datatypes::UInt8Type>();
                            let original_codes = transpose(codes, bytes_per_code, num_rows);
                            let original_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
                                original_codes,
                                bytes_per_code as i32,
                            )?);
                            batch = batch.replace_column_by_name(PQ_CODE_COLUMN, original_fsl)?;
                        }

                        if is_rq
                            && !transpose_codes
                            && batch.num_rows() > 0
                            && batch.column_by_name(RABIT_CODE_COLUMN).is_some()
                        {
                            let codes_fsl = batch
                                .column_by_name(RABIT_CODE_COLUMN)
                                .unwrap()
                                .as_fixed_size_list();
                            let unpacked = Arc::new(unpack_codes(codes_fsl));
                            batch = batch.replace_column_by_name(RABIT_CODE_COLUMN, unpacked)?;
                        }

                        if storage_writer.is_none() {
                            check_identity_column(batch.schema_ref(), &identity_field)?;
                            let storage_schema: Schema = batch.schema_ref().as_ref().try_into()?;
                            storage_writer = Some(file_versions::create_writer(
                                format_version,
                                store.create(&storage_path).await?,
                                storage_schema,
                                writer_options.clone(),
                            )?);
                        }
                        let writer = storage_writer
                            .as_mut()
                            .expect("storage writer must be initialized before write");
                        if colocate_partition_pages && batch.num_rows() > 0 {
                            writer.prepare_for_flush();
                        }
                        if write_pipeline_depth == 0 {
                            writer.write_batch(&batch).await?;
                        } else {
                            writer
                                .write_batch_deferred(&batch, write_pipeline_depth)
                                .await?;
                        }
                        storage_ivf.add_partition(batch.num_rows() as u32);
                    }
                }
            }

            if index_batch.num_rows() == 0 {
                index_ivf.add_partition(0);
                partition_index_metadata.push(empty_partition_metadata.clone());
            } else {
                index_writer.write_batch(&index_batch).await?;
                index_ivf.add_partition(index_batch.num_rows() as u32);
                partition_index_metadata.push(
                    index_batch
                        .schema()
                        .metadata
                        .get(sub_index_metadata_key)
                        .cloned()
                        .unwrap_or_default(),
                );
            }
        }
    }

    ordered_results.finish()?;

    if let Some(shuffle_loss) = shuffle_loss {
        if let Some(loss) = shuffle_loss {
            total_loss += loss;
        }
        index_ivf.loss = Some(total_loss);
    }

    if storage_writer.is_none() {
        let Some(centroids) = ivf.centroids.as_ref() else {
            return Err(Error::invalid_input(
                "flat storage writer could not infer schema from empty partitions without IVF centroids",
            ));
        };
        let flat_schema = arrow_schema::Schema::new(vec![
            identity_field.clone(),
            arrow_schema::Field::new(
                lance_index::vector::flat::storage::FLAT_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new(
                        "item",
                        centroids.value_type(),
                        true,
                    )),
                    centroids.value_length(),
                ),
                true,
            ),
        ]);
        let storage_schema: Schema = (&flat_schema).try_into()?;
        storage_writer = Some(file_versions::create_writer(
            format_version,
            store.create(&storage_path).await?,
            storage_schema,
            writer_options.clone(),
        )?);
    }

    let storage_writer = storage_writer
        .as_mut()
        .expect("storage writer must be initialized before final metadata write");
    let storage_ivf_pb = pb::Ivf::try_from(&storage_ivf)?;
    storage_writer.add_schema_metadata(DISTANCE_TYPE_KEY, distance_type.to_string());
    let ivf_buffer_pos = storage_writer
        .add_global_buffer(storage_ivf_pb.encode_to_vec().into())
        .await?;
    storage_writer.add_schema_metadata(IVF_METADATA_KEY, ivf_buffer_pos.to_string());
    let QuantizerMetadataWriter {
        extra_buffer,
        serialize,
    } = quantizer_metadata;
    let extra_buffer_index = match extra_buffer {
        Some(extra_buffer) => Some(storage_writer.add_global_buffer(extra_buffer).await?),
        None => None,
    };
    let storage_partition_metadata = vec![serialize(extra_buffer_index)?];
    storage_writer.add_schema_metadata(
        STORAGE_METADATA_KEY,
        serde_json::to_string(&storage_partition_metadata)?,
    );

    if let Some(idx_type) = SupportedIvfIndexType::from_index_type_str(&index_type_str) {
        write_unified_ivf_and_index_metadata(
            &mut index_writer,
            &index_ivf,
            distance_type,
            idx_type,
        )
        .await?;
    } else {
        // Fallback for index types not covered by SupportedIndexType (e.g. IVF_RQ).
        let index_ivf_pb = pb::Ivf::try_from(&index_ivf)?;
        let index_metadata = IndexMetadata {
            index_type: index_type_str,
            distance_type: distance_type.to_string(),
        };
        index_writer.add_schema_metadata(
            INDEX_METADATA_SCHEMA_KEY,
            serde_json::to_string(&index_metadata)?,
        );
        let ivf_buffer_pos = index_writer
            .add_global_buffer(index_ivf_pb.encode_to_vec().into())
            .await?;
        index_writer.add_schema_metadata(IVF_METADATA_KEY, ivf_buffer_pos.to_string());
    }
    index_writer.add_schema_metadata(
        sub_index_metadata_key,
        serde_json::to_string(&partition_index_metadata)?,
    );

    let storage_result = storage_writer.finish_with_metadata_size().await?;
    let index_result = index_writer.finish_with_metadata_size().await?;

    log::info!("merging {} partitions done", ivf.num_partitions());

    Ok(vec![
        IndexFile {
            path: INDEX_AUXILIARY_FILE_NAME.to_string(),
            size_bytes: storage_result.summary().size_bytes,
            file_metadata_size_bytes: Some(storage_result.metadata_size_bytes()),
        },
        IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: index_result.summary().size_bytes,
            file_metadata_size_bytes: Some(index_result.metadata_size_bytes()),
        },
    ])
}

/// Fail unless `schema`, about to create the auxiliary file's writer, names
/// its identity column `identity_field`.
///
/// The `index_version` the segment is stamped with fixes that name, and a
/// reader refuses a file whose column disagrees with it when it opens the
/// segment. Checking here turns a writer path that forgot to rename the
/// column into a failed build instead of a committed, unreadable segment.
pub(super) fn check_identity_column(
    schema: &arrow_schema::Schema,
    identity_field: &Field,
) -> Result<()> {
    if schema.column_with_name(identity_field.name()).is_none() {
        return Err(Error::internal(format!(
            "vector index auxiliary file would be written without its identity column '{}'; \
             the batch schema has columns {:?}",
            identity_field.name(),
            schema.fields().iter().map(|f| f.name()).collect::<Vec<_>>(),
        )));
    }
    Ok(())
}

/// Rename a storage batch's `_rowid` column to the name the auxiliary file
/// gives it. A no-op when the file keeps the `_rowid` name.
pub(super) fn rename_identity_column(
    batch: RecordBatch,
    identity_field: &Field,
) -> Result<RecordBatch> {
    if identity_field.name() == ROW_ID {
        return Ok(batch);
    }
    let fields = batch
        .schema()
        .fields
        .iter()
        .map(|field| {
            if field.name() == ROW_ID {
                Arc::new(identity_field.clone())
            } else {
                field.clone()
            }
        })
        .collect::<Fields>();
    let schema = Arc::new(arrow_schema::Schema::new_with_metadata(
        fields,
        batch.schema().metadata.clone(),
    ));
    Ok(RecordBatch::try_new(schema, batch.columns().to_vec())?)
}

/// Rename whichever identity column `stream` carries to `_rowid`, the name
/// the whole vector build pipeline uses for the one u64 identity per vector.
///
/// A scan of the row-address domain produces `_rowaddr`, and a precomputed
/// shuffle buffer produces `row_id` (it cannot use the reserved `_rowid`
/// name). A stream that already uses `_rowid` is returned untouched. The
/// domain the values are in is recorded by the segment's `index_version`, not
/// by this name.
pub(crate) fn rename_identity_column_to_row_id(
    stream: impl RecordBatchStream + Unpin + 'static,
) -> impl RecordBatchStream + Unpin + 'static {
    let schema = stream.schema();
    let row_id_idx = [ROW_ADDR, "row_id"]
        .into_iter()
        .find_map(|name| schema.column_with_name(name))
        .map(|(index, _)| index);
    let new_schema = Arc::new(arrow_schema::Schema::new(
        stream
            .schema()
            .fields
            .iter()
            .enumerate()
            .map(|(field_idx, field)| {
                if Some(field_idx) == row_id_idx {
                    arrow_schema::Field::new(ROW_ID, field.data_type().clone(), field.is_nullable())
                } else {
                    field.as_ref().clone()
                }
            })
            .collect::<Fields>(),
    ));
    RecordBatchStreamAdapter::new(
        new_schema.clone(),
        stream.map_ok(move |batch| {
            RecordBatch::try_new(new_schema.clone(), batch.columns().to_vec()).unwrap()
        }),
    )
}

/// Assign `data` to partitions and quantize it with `transformer`, then shuffle
/// it by partition. `None` when `data` is empty.
///
/// Not a method of [`IvfIndexBuilder`] so that it is compiled once rather than
/// once per sub-index and quantizer combination.
#[allow(clippy::too_many_arguments)]
async fn shuffle_transformed(
    data: BoxStream<'static, Result<RecordBatch>>,
    spill_store: Option<&dyn SpillStore>,
    memory_pool: Option<Arc<dyn MemoryPool>>,
    transformer: Arc<IvfTransformer>,
    code_column: &'static str,
    ivf_params: Option<&IvfBuildParams>,
    shuffler: &dyn Shuffler,
    split_budget: Option<Arc<SplitShuffleBudget>>,
) -> Result<Option<Box<dyn ShuffleReader>>> {
    let precomputed_partitions = if let Some(params) = ivf_params {
        load_precomputed_partitions_if_available(params)
            .await?
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let partition_map = Arc::new(precomputed_partitions);
    let constrained = constrained_vector_batch_bytes().is_some();
    let inline_transform = constrained && split_budget.is_none();
    let (data, transform_concurrency) = if let Some(budget) = &split_budget {
        // Keep admission while the reader finishes a take or decodes a replay
        // batch, including when the caller drops the shuffle during that read.
        let data = stream::try_unfold((data, budget.clone()), |mut state| async move {
            lance_core::utils::tokio::spawn(async move {
                let batch = state.0.try_next().await?;
                Ok(batch.map(|batch| (batch, state)))
            })
            .await
            .map_err(|err| Error::internal(format!("split shuffle read task failed: {err}")))?
        });
        (data.boxed(), 1)
    } else if constrained || bounded_vector_scan_batch_bytes().is_some() {
        (data, 1)
    } else {
        (data, get_num_compute_intensive_cpus())
    };
    let transform_one = move |batch: Result<RecordBatch>,
                              partition_map: Arc<HashMap<u64, u32>>,
                              ivf_transformer: Arc<IvfTransformer>|
          -> Result<RecordBatch> {
        let mut batch = batch?;
        if !partition_map.is_empty() {
            let row_ids = &batch[ROW_ID];
            let part_ids = UInt32Array::from_iter(
                row_ids
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .map(|row_id| partition_map.get(row_id).copied()),
            );
            let part_ids = UInt32Array::from(part_ids);
            // A batch that already carries the column would make
            // this a duplicate-name error, so report it instead of
            // panicking inside the spawned task.
            batch = batch
                .try_with_column(PART_ID_FIELD.clone(), Arc::new(part_ids.clone()))
                .map_err(|e| {
                    Error::invalid_input(format!(
                        "could not attach the precomputed partition ids to a batch \
                         with schema {}: {e}",
                        batch.schema()
                    ))
                })?;

            if part_ids.null_count() > 0 {
                log::info!(
                    "Filter out rows without valid partition IDs: null_count={}",
                    part_ids.null_count()
                );
                let indices = UInt32Array::from_iter(
                    part_ids
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, v)| v.map(|_| idx as u32)),
                );
                assert_eq!(indices.len(), batch.num_rows() - part_ids.null_count());
                batch = batch.take(&indices)?;
            }
        }

        match batch.schema().column_with_name(code_column) {
            Some(_) => {
                // this batch is already transformed (in case of GPU training)
                Ok(batch)
            }
            None => ivf_transformer.transform(&batch),
        }
    };
    let transformed_stream: Pin<Box<dyn Stream<Item = Result<RecordBatch>> + Send>> =
        if inline_transform {
            // Under constrained cgroups (< 2 GiB) with concurrency 1, run
            // transforms inline on the polling worker rather than hopping
            // across Tokio worker threads (which initializes per-thread glibc
            // malloc arenas on overprovisioned hosts).
            let batches_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            Box::pin(data.map(move |batch| {
                let res = transform_one(batch, partition_map.clone(), transformer.clone());
                if batches_seen
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    .is_multiple_of(8)
                {
                    lance_core::memory::trim_glibc_heap();
                }
                res
            }))
        } else {
            Box::pin(
                data.map(move |batch| {
                    let partition_map = partition_map.clone();
                    let ivf_transformer = transformer.clone();
                    let split_budget = split_budget.clone();
                    lance_core::utils::tokio::spawn(async move {
                        // A task can outlive its caller. Retain admission until it
                        // drops the raw data and any transform intermediates.
                        let _split_budget = split_budget;
                        transform_one(batch, partition_map, ivf_transformer)
                    })
                })
                .buffered(transform_concurrency)
                .map(|x| {
                    x.map_err(|e| Error::internal(format!("shuffle transform task failed: {e}")))?
                }),
            )
        };
    let mut transformed_stream = Box::pin(transformed_stream.peekable());

    let batch = transformed_stream.as_mut().peek_mut().await;
    let schema = match batch {
        Some(Ok(b)) => b.schema(),
        Some(Err(e)) => return Err(std::mem::replace(e, Error::Stop)),
        None => return Ok(None),
    };

    let reader = shuffler
        .shuffle_with_spill_store_and_memory_pool(
            Box::new(RecordBatchStreamAdapter::new(schema, transformed_stream)),
            spill_store,
            memory_pool,
        )
        .await?;
    if constrained {
        lance_core::memory::trim_glibc_heap();
    }
    Ok(Some(reader))
}

/// The raw vectors of `row_ids` in chunks of `rows_per_chunk` rows with up
/// to `prefetch` chunks in flight, each batch with schema | row_id | vector |.
///
/// `row_ids` are whatever the partitions store, so `address_domain` says how
/// to resolve them: a row address names a physical slot directly, while a row
/// id has to go through the row-id index first. Reading a stored address as if
/// it were a row id would return some other row's vector on a stable-row-id
/// dataset.
pub(super) async fn take_vectors_stream(
    dataset: &Dataset,
    column: &str,
    row_ids: &[u64],
    rows_per_chunk: usize,
    prefetch: usize,
    address_domain: bool,
) -> Result<impl Stream<Item = Result<RecordBatch>> + Send + 'static + use<>> {
    let projection = Arc::new(dataset.schema().project(&[column])?);
    let row_ids = if address_domain {
        dataset.filter_deleted_addresses(row_ids).await?
    } else {
        dataset.filter_deleted_ids(row_ids).await?
    };
    let dataset = Arc::new(dataset.clone());
    Ok(fetch_in_chunks(
        &row_ids,
        rows_per_chunk,
        prefetch,
        move |chunk| {
            let dataset = dataset.clone();
            let projection = projection.clone();
            async move {
                let request = ProjectionRequest::Schema(projection);
                if address_domain {
                    let plan = Arc::new(request.into_projection_plan(dataset.clone())?);
                    TakeBuilder::try_new_from_addresses(dataset, chunk, plan)?
                        .execute()
                        .await
                } else {
                    dataset.take_rows(&chunk, request).await
                }
            }
        },
    ))
}

/// Threshold of disjoint contiguous row-address runs inside a single fragment
/// above which a bounded sequential fragment scan + in-memory `RoaringBitmap`
/// filter replaces random per-row `TakeBuilder` range reads. On object stores
/// (e.g. S3 Standard), hundreds of scattered point takes amplify both S3 GET
/// count and decoded page read bytes by 10–100× vs one sequential fragment scan.
const FRAGMENT_SCAN_RUN_THRESHOLD: usize = 64;

/// Maximum row IDs/addresses materialized into a single `Take` batch before
/// handing off to `take_vectors_stream` (`16_384 * 8 B = 128 KiB`), keeping
/// large contiguous selections bounded in RAM even under tight cgroups.
const MAX_TAKE_ADDRESS_CHUNK_ROWS: usize = 16 * 1024;

struct TakeAddressChunks {
    frags: std::vec::IntoIter<(u32, RoaringBitmap)>,
    cur: Option<(u64, roaring::bitmap::IntoIter)>,
    chunk_rows: usize,
}

impl TakeAddressChunks {
    fn new(frags: Vec<(u32, RoaringBitmap)>, chunk_rows: usize) -> Self {
        Self {
            frags: frags.into_iter(),
            cur: None,
            chunk_rows: chunk_rows.max(1),
        }
    }
}

impl Iterator for TakeAddressChunks {
    type Item = Vec<u64>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut chunk = Vec::new();
        while chunk.len() < self.chunk_rows {
            if self.cur.is_none() {
                let Some((frag_id, bitmap)) = self.frags.next() else {
                    break;
                };
                self.cur = Some(((frag_id as u64) << 32, bitmap.into_iter()));
            }
            if let Some((frag_hi, iter)) = self.cur.as_mut() {
                if let Some(off) = iter.next() {
                    if chunk.is_empty() {
                        chunk.reserve(self.chunk_rows.min(1024));
                    }
                    chunk.push(*frag_hi | (off as u64));
                } else {
                    self.cur = None;
                }
            }
        }
        (!chunk.is_empty()).then_some(chunk)
    }
}

struct RoaringTreemapChunks {
    iter: roaring::treemap::IntoIter,
    chunk_rows: usize,
}

impl RoaringTreemapChunks {
    fn new(map: RoaringTreemap, chunk_rows: usize) -> Self {
        Self {
            iter: map.into_iter(),
            chunk_rows: chunk_rows.max(1),
        }
    }
}

impl Iterator for RoaringTreemapChunks {
    type Item = Vec<u64>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut chunk = Vec::new();
        while chunk.len() < self.chunk_rows {
            let Some(id) = self.iter.next() else {
                break;
            };
            if chunk.is_empty() {
                chunk.reserve(self.chunk_rows.min(1024));
            }
            chunk.push(id);
        }
        (!chunk.is_empty()).then_some(chunk)
    }
}

fn fixed_vector_row_bytes(dataset: &Dataset, column: &str) -> Option<u64> {
    dataset.schema().field(column).and_then(|field| {
        let arrow_field = Field::from(field);
        match field.data_type() {
            DataType::FixedSizeList(_, dim) if dim > 0 => {
                Some((dim as u64).saturating_mul(vector_field_element_width(&arrow_field) as u64))
            }
            _ => None,
        }
    })
}

/// Decide whether scattered selected rows should use a sequential fragment/table
/// scan instead of `Take`, unifying local (`4 KiB`) and cloud (`64 KiB`) block
/// coalescing across both physical addresses and stable logical row IDs.
///
/// Only switches to a full scan when `runs > FRAGMENT_SCAN_RUN_THRESHOLD` AND
/// either the average inter-row byte gap is small enough that `block_size`
/// range coalescing would fetch the whole page anyway (`avg_gap_bytes <=
/// block_size`) or `>= 25%` of the rows are selected. When `vector_row_bytes`
/// is unknown (variable-length multivectors), preserves the `1/64` threshold.
pub(super) fn should_scan_selected_rows(
    selected_rows: u64,
    total_rows: u64,
    runs: usize,
    block_size: u64,
    vector_row_bytes: Option<u64>,
) -> bool {
    if runs <= FRAGMENT_SCAN_RUN_THRESHOLD || selected_rows == 0 || total_rows == 0 {
        return false;
    }
    if let Some(row_bytes) = vector_row_bytes {
        let stride_rows = (total_rows / selected_rows).max(1);
        let avg_gap_bytes = stride_rows.saturating_sub(1).saturating_mul(row_bytes);
        avg_gap_bytes <= block_size
            || (selected_rows as u128).saturating_mul(4) >= total_rows as u128
    } else {
        (selected_rows as u128).saturating_mul(64) >= total_rows as u128
    }
}

/// Fetch raw vectors for `selected_ids` using fragment-coalesced sequential
/// scans whenever the requested rows are scattered across a fragment (`runs > 64`),
/// falling back to `take_vectors_stream` for sparse/contiguous lookups.
///
/// Preserves `address_domain`, skips deleted rows, respects
/// `bounded_vector_scan_batch_bytes()` inside tight cgroups, and uses `0 B` of
/// temp disk. For `address_domain == true`, rows are emitted in ascending
/// `RowAddress` order.
pub(super) async fn fetch_selected_vectors_stream(
    dataset: &Dataset,
    column: &str,
    selected_ids: &RoaringTreemap,
    rows_per_chunk: usize,
    prefetch: usize,
    address_domain: bool,
) -> Result<BatchStream> {
    if selected_ids.is_empty() {
        return Ok(stream::empty().boxed());
    }

    let dataset = Arc::new(dataset.clone());
    let column = column.to_owned();
    // When stable row IDs are disabled, logical `_rowid` values are identical
    // to physical `RowAddress` values `(frag_id << 32) | offset`, so we can
    // prune scans strictly to touched fragments instead of full-scanning the
    // entire dataset (including untouched newly appended fragments).
    let ids_are_addresses = address_domain || !dataset.manifest.uses_stable_row_ids();

    // Under tight cgroups, cap outer take batches to `MAX_TAKE_ADDRESS_CHUNK_ROWS`
    // so address vectors and take buffers stay tiny. On ample RAM, let
    // `take_vectors_stream` pipeline across the whole segment (capped at 2 MiB
    // of u64 addresses = 256K rows) instead of adding serial S3 chunk barriers.
    const AMPLE_RAM_TAKE_ADDRESS_CHUNK_ROWS: usize = 256 * 1024;
    let outer_take_chunk_rows = if bounded_vector_scan_batch_bytes().is_some() {
        rows_per_chunk
            .max(1)
            .saturating_mul(prefetch.max(1))
            .clamp(1, MAX_TAKE_ADDRESS_CHUNK_ROWS)
    } else {
        (selected_ids
            .len()
            .min(AMPLE_RAM_TAKE_ADDRESS_CHUNK_ROWS as u64) as usize)
            .max(1)
    };

    if ids_are_addresses {
        enum FragFetchSegment {
            Scan(Vec<u32>),
            Take(Vec<(u32, RoaringBitmap)>),
        }

        // Group physical RowAddresses by fragment_id and count disjoint runs.
        let mut groups: Vec<(u32, RoaringBitmap, usize)> = Vec::new();
        let mut cur_frag: Option<u32> = None;
        let mut cur_bitmap = RoaringBitmap::new();
        let mut prev_offset: Option<u32> = None;
        let mut cur_runs = 0usize;

        for addr in selected_ids.iter() {
            let frag = (addr >> 32) as u32;
            let offset = addr as u32;
            if cur_frag != Some(frag) {
                if let Some(prev_frag) = cur_frag {
                    groups.push((prev_frag, std::mem::take(&mut cur_bitmap), cur_runs));
                }
                cur_frag = Some(frag);
                cur_bitmap.insert(offset);
                prev_offset = Some(offset);
                cur_runs = 1;
            } else {
                cur_bitmap.insert(offset);
                if prev_offset.is_none_or(|p| p.wrapping_add(1) != offset) {
                    cur_runs += 1;
                }
                prev_offset = Some(offset);
            }
        }
        if let Some(last_frag) = cur_frag {
            groups.push((last_frag, cur_bitmap, cur_runs));
        }

        // Resolve existing fragment row counts from in-memory manifest metadata
        // (zero I/O) so sparse scattered lookups (`selectivity < 1/64`) use
        // point takes instead of full-scanning huge fragments, while dense
        // fragments coalesce into parallel fragment-pruned sequential scans.
        let touched_frag_ids: Vec<u32> = groups.iter().map(|(fid, _, _)| *fid).collect();
        let existing_frag_rows: HashMap<u32, usize> = dataset
            .get_existing_fragment_metadata_from_ids(&touched_frag_ids)
            .into_iter()
            .map(|frag| (frag.id as u32, frag.physical_rows.unwrap_or(0)))
            .collect();

        let block_size = dataset.table_state.storage.block_size() as u64;
        let vector_row_bytes = fixed_vector_row_bytes(&dataset, &column);

        let mut segments: Vec<FragFetchSegment> = Vec::new();
        for (frag_id, local_offsets, runs) in groups {
            let Some(&frag_rows) = existing_frag_rows.get(&frag_id) else {
                continue;
            };
            let should_scan = should_scan_selected_rows(
                local_offsets.len(),
                frag_rows as u64,
                runs,
                block_size,
                vector_row_bytes,
            );
            if should_scan {
                if let Some(FragFetchSegment::Scan(frag_ids)) = segments.last_mut() {
                    frag_ids.push(frag_id);
                } else {
                    segments.push(FragFetchSegment::Scan(vec![frag_id]));
                }
            } else if let Some(FragFetchSegment::Take(existing_frags)) = segments.last_mut() {
                existing_frags.push((frag_id, local_offsets));
            } else {
                segments.push(FragFetchSegment::Take(vec![(frag_id, local_offsets)]));
            }
        }

        let selected = Arc::new(selected_ids.clone());
        let per_segment = stream::iter(segments)
            .then(move |segment| {
                let dataset = Arc::clone(&dataset);
                let column = column.clone();
                let selected = Arc::clone(&selected);
                async move {
                    match segment {
                        FragFetchSegment::Scan(frag_ids) => {
                            let scan = pipeline::scan_dataset_vectors_with_options(
                                &dataset,
                                &column,
                                Some(&frag_ids),
                                address_domain,
                                false,
                                None,
                            )
                            .await?;
                            let filtered = scan
                                .and_then(move |batch| {
                                    let selected = Arc::clone(&selected);
                                    async move {
                                        if batch.num_rows() == 0 {
                                            return Ok(batch);
                                        }
                                        let ids = batch
                                            .column_by_name(ROW_ID)
                                            .ok_or_else(|| {
                                                Error::invalid_input("scan batch missing _rowid")
                                            })?
                                            .as_primitive::<UInt64Type>();
                                        let keep = BooleanArray::from_iter(
                                            ids.values()
                                                .iter()
                                                .map(|id| Some(selected.contains(*id))),
                                        );
                                        let kept = keep.true_count();
                                        if kept == 0 {
                                            Ok(RecordBatch::new_empty(batch.schema()))
                                        } else if kept == batch.num_rows() {
                                            Ok(batch)
                                        } else {
                                            Ok(arrow::compute::filter_record_batch(&batch, &keep)?)
                                        }
                                    }
                                })
                                .try_filter(|b| futures::future::ready(b.num_rows() > 0))
                                .boxed();
                            Ok::<BatchStream, Error>(filtered)
                        }
                        FragFetchSegment::Take(frag_bitmaps) => {
                            let s = stream::iter(TakeAddressChunks::new(
                                frag_bitmaps,
                                outer_take_chunk_rows,
                            ))
                            .then(move |addrs| {
                                let dataset = Arc::clone(&dataset);
                                let column = column.clone();
                                async move {
                                    take_vectors_stream(
                                        &dataset,
                                        &column,
                                        &addrs,
                                        rows_per_chunk,
                                        prefetch,
                                        address_domain,
                                    )
                                    .await
                                }
                            })
                            .try_flatten()
                            .boxed();
                            Ok(s)
                        }
                    }
                }
            })
            .try_flatten()
            .boxed();
        return Ok(per_segment);
    }

    // Logical stable-row-ID domain (`address_domain == false`): use a single
    // sequential scan when scattered row IDs have non-trivial selectivity.
    let mut runs = 0usize;
    let mut prev_id: Option<u64> = None;
    for id in selected_ids.iter() {
        if prev_id.is_none_or(|p| p.wrapping_add(1) != id) {
            runs += 1;
        }
        prev_id = Some(id);
        if runs > FRAGMENT_SCAN_RUN_THRESHOLD {
            break;
        }
    }
    if runs > FRAGMENT_SCAN_RUN_THRESHOLD {
        let total_rows = dataset.count_rows(None).await? as u64;
        let block_size = dataset.table_state.storage.block_size() as u64;
        let vector_row_bytes = fixed_vector_row_bytes(&dataset, &column);
        if should_scan_selected_rows(
            selected_ids.len(),
            total_rows,
            runs,
            block_size,
            vector_row_bytes,
        ) {
            let scan = pipeline::scan_dataset_vectors_with_options(
                &dataset, &column, None, false, false, None,
            )
            .await?;
            let selected = Arc::new(selected_ids.clone());
            let filtered = scan
                .and_then(move |batch| {
                    let selected = Arc::clone(&selected);
                    async move {
                        if batch.num_rows() == 0 {
                            return Ok(batch);
                        }
                        let ids = batch
                            .column_by_name(ROW_ID)
                            .ok_or_else(|| Error::invalid_input("scan batch missing _rowid"))?
                            .as_primitive::<UInt64Type>();
                        let keep = BooleanArray::from_iter(
                            ids.values().iter().map(|id| Some(selected.contains(*id))),
                        );
                        let kept = keep.true_count();
                        if kept == 0 {
                            Ok(RecordBatch::new_empty(batch.schema()))
                        } else if kept == batch.num_rows() {
                            Ok(batch)
                        } else {
                            Ok(arrow::compute::filter_record_batch(&batch, &keep)?)
                        }
                    }
                })
                .try_filter(|b| futures::future::ready(b.num_rows() > 0))
                .boxed();
            return Ok(filtered);
        }
    }

    let s = stream::iter(RoaringTreemapChunks::new(
        selected_ids.clone(),
        outer_take_chunk_rows,
    ))
    .then(move |ids| {
        let dataset = Arc::clone(&dataset);
        let column = column.clone();
        async move {
            take_vectors_stream(&dataset, &column, &ids, rows_per_chunk, prefetch, false).await
        }
    })
    .try_flatten()
    .boxed();
    Ok(s)
}

/// Split every partition above `MAX_PARTITION_SIZE_FACTOR` times the target
/// straight to the target size (`ceil(rows / target)` ways, capped at
/// `MAX_SPLIT_WAYS`), so one pass leaves nothing above the threshold. Join away
/// partitions below `MIN_PARTITION_SIZE_PERCENT` of the target, smallest first,
/// as long as enough partitions survive for their room below the threshold to
/// hold every joined row; where each row lands is decided when the join runs
/// ([`choose_join_destination`]).
fn plan_partition_adjustment(
    partition_sizes: &[usize],
    target_partition_size: usize,
) -> (Vec<PartitionSplit>, Vec<usize>) {
    let split_threshold = MAX_PARTITION_SIZE_FACTOR * target_partition_size;
    let join_threshold = MIN_PARTITION_SIZE_PERCENT * target_partition_size / 100;
    let num_partitions = partition_sizes.len();

    let splits = partition_sizes
        .iter()
        .enumerate()
        .filter(|&(_, &num_rows)| num_rows > split_threshold)
        .map(|(partition, &num_rows)| PartitionSplit {
            partition,
            ways: num_rows
                .div_ceil(target_partition_size)
                .clamp(2, MAX_SPLIT_WAYS),
        })
        .collect();
    if num_partitions < 2 {
        return (splits, Vec::new());
    }

    // Every join removes one partition's room below the threshold and adds its
    // rows to the rest, so the survivors can take every joined row only while
    // at least `ceil(total_rows / split_threshold)` of them remain.
    let total_rows: usize = partition_sizes.iter().sum();
    let max_joins = num_partitions.saturating_sub(total_rows.div_ceil(split_threshold).max(1));
    let mut candidates: Vec<(usize, usize)> = partition_sizes
        .iter()
        .enumerate()
        .filter(|&(_, &num_rows)| num_rows < join_threshold)
        .map(|(partition, &num_rows)| (num_rows, partition))
        .collect();
    candidates.sort_unstable();
    let mut joins: Vec<usize> = candidates
        .into_iter()
        .take(max_joins)
        .map(|(_, partition)| partition)
        .collect();
    joins.sort_unstable();
    (splits, joins)
}

/// The candidate nearest to `vector` among those `accept` allows.
fn nearest_candidate<T: ArrowPrimitiveType>(
    distance_type: DistanceType,
    vector: &PrimitiveArray<T>,
    candidate_ids: &UInt32Array,
    candidate_centroids: &FixedSizeListArray,
    accept: impl Fn(u32) -> bool,
) -> Result<Option<u32>>
where
    T::Native: Dot + L2 + Normalize,
{
    let dists = distance_type.batch(vector, candidate_centroids)?;
    Ok(dists
        .values()
        .iter()
        .enumerate()
        .filter(|&(i, _)| accept(candidate_ids.value(i)))
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| candidate_ids.value(i)))
}

/// Where a row of a joined partition goes: the nearest of the `window` (the
/// `REASSIGN_RANGE` nearest surviving partitions of its old centroid) that
/// has `room` below the split threshold. When the whole window is full, the
/// nearest surviving partition anywhere with room, so a join never rebuilds
/// an oversized partition while any partition has room. The planner keeps
/// enough total room for every joined row, so only an index that is already
/// at the threshold everywhere lands a row in a full partition (`false`),
/// which the next optimize splits.
fn choose_join_destination<T: ArrowPrimitiveType>(
    distance_type: DistanceType,
    vector: &PrimitiveArray<T>,
    window_ids: &UInt32Array,
    window_centroids: &FixedSizeListArray,
    ivf: &IvfModel,
    removed: &HashSet<usize>,
    room: &[usize],
) -> Result<(u32, bool)>
where
    T::Native: Dot + L2 + Normalize,
{
    let has_room = |id: u32| room[id as usize] > 0;
    if let Some(target) = nearest_candidate(
        distance_type,
        vector,
        window_ids,
        window_centroids,
        has_room,
    )? {
        return Ok((target, true));
    }
    let anywhere_ids = UInt32Array::from(
        (0..ivf.num_partitions())
            .filter(|&id| !removed.contains(&id) && room[id] > 0)
            .map(|id| id as u32)
            .collect::<Vec<_>>(),
    );
    if !anywhere_ids.is_empty() {
        let centroids = ivf
            .centroids_array()
            .ok_or_else(|| Error::invalid_input("IVF model has no centroids"))?;
        let anywhere_centroids = arrow::compute::take(centroids, &anywhere_ids, None)?
            .as_fixed_size_list()
            .clone();
        if let Some(target) = nearest_candidate(
            distance_type,
            vector,
            &anywhere_ids,
            &anywhere_centroids,
            |_| true,
        )? {
            return Ok((target, true));
        }
    }
    let target = nearest_candidate(distance_type, vector, window_ids, window_centroids, |_| {
        true
    })?
    .ok_or_else(|| Error::internal("a joined partition has no neighbor to receive its rows"))?;
    Ok((target, false))
}

/// Rows per batch and batches of read-ahead for scanning a multivector column
/// of about `row_bytes` a row into the shuffle: 64 rows and one batch per CPU
/// while that fits `RAW_VECTOR_FETCH_BYTES` per CPU, fewer of each for larger rows.
fn multivector_scan_shape(row_bytes: usize, cpus: usize) -> (usize, usize) {
    let row_bytes = row_bytes.max(1);
    let batch_size = (RAW_VECTOR_FETCH_BYTES / row_bytes).clamp(1, 64);
    let budget = cpus.saturating_mul(RAW_VECTOR_FETCH_BYTES);
    let readahead = budget / batch_size.saturating_mul(row_bytes);
    (batch_size, readahead.clamp(1, cpus.max(1)))
}

/// Split `batch` so that no row holds more than `max_vectors` vectors of the
/// multivector `column`: a longer row becomes several one-row batches, each
/// carrying the row's other columns and a slice of its vectors. Rows between
/// long rows stay together.
fn split_multivector_rows(
    batch: &RecordBatch,
    column: &str,
    max_vectors: usize,
) -> Result<Vec<RecordBatch>> {
    let Some((index, _)) = batch.schema().column_with_name(column) else {
        return Ok(vec![batch.clone()]);
    };
    let Some(lists) = batch.column(index).as_list_opt::<i32>() else {
        return Ok(vec![batch.clone()]);
    };
    let is_long =
        |row: usize| lists.is_valid(row) && lists.value_length(row) as usize > max_vectors;
    if !(0..batch.num_rows()).any(is_long) {
        return Ok(vec![batch.clone()]);
    }
    let DataType::List(item) = lists.data_type() else {
        unreachable!("an i32 list array has the List type")
    };
    let mut slices = Vec::new();
    let mut short_rows = 0..0;
    for row in 0..batch.num_rows() {
        if !is_long(row) {
            short_rows.end = row + 1;
            continue;
        }
        if !short_rows.is_empty() {
            slices.push(batch.slice(short_rows.start, short_rows.len()));
        }
        short_rows = row + 1..row + 1;
        let (start, len) = (
            lists.value_offsets()[row] as usize,
            lists.value_length(row) as usize,
        );
        for offset in (0..len).step_by(max_vectors) {
            let count = max_vectors.min(len - offset);
            let slice = arrow_array::ListArray::new(
                item.clone(),
                arrow::buffer::OffsetBuffer::from_lengths([count]),
                lists.values().slice(start + offset, count),
                None,
            );
            let mut columns = batch.slice(row, 1).columns().to_vec();
            columns[index] = Arc::new(slice);
            slices.push(RecordBatch::try_new(batch.schema(), columns)?);
        }
    }
    if !short_rows.is_empty() {
        slices.push(batch.slice(short_rows.start, short_rows.len()));
    }
    Ok(slices)
}

/// The rows of `row_ids` read by `fetch` in chunks of `rows_per_chunk` rows
/// with up to `prefetch` chunks in flight, each batch with a row id column
/// appended.
fn fetch_in_chunks<F, Fut>(
    row_ids: &[u64],
    rows_per_chunk: usize,
    prefetch: usize,
    fetch: F,
) -> impl Stream<Item = Result<RecordBatch>> + Send + use<F, Fut>
where
    F: Fn(Vec<u64>) -> Fut + Send + 'static,
    Fut: Future<Output = Result<RecordBatch>> + Send + 'static,
{
    // arrow uses i32 for index, so we chunk the row ids to avoid large batch causing overflow
    let chunks: Vec<Vec<u64>> = row_ids
        .chunks(rows_per_chunk.max(1))
        .map(|chunk| chunk.to_vec())
        .collect();
    stream::iter(chunks)
        .map(move |chunk| {
            let batch = fetch(chunk.clone());
            async move {
                let batch = batch.await?;
                if batch.num_rows() != chunk.len() {
                    return Err(Error::invalid_input(format!(
                        "batch.num_rows() != chunk.len() ({} != {})",
                        batch.num_rows(),
                        chunk.len()
                    )));
                }
                Ok(batch
                    .try_with_column(ROW_ID_FIELD.clone(), Arc::new(UInt64Array::from(chunk)))?)
            }
        })
        .buffered(prefetch.max(1))
}

/// Rows per fetch and fetches in flight for re-reading the raw vectors of a
/// split or join. A fixed-size vector row has a known size, so a fetch is sized
/// to `RAW_VECTOR_FETCH_BYTES` up front, capped at `max_rows_per_fetch`; a
/// multivector row does not, so those are fetched one at a time and split
/// into bounded vector batches before assignment.
fn raw_vector_fetch_shape(
    multivector: bool,
    dimension: usize,
    vector_field: &Field,
    max_rows_per_fetch: usize,
) -> (usize, usize) {
    if multivector {
        return (1, MULTIVECTOR_FETCHES_IN_FLIGHT);
    }
    let row_bytes = dimension * vector_field_element_width(vector_field);
    (
        (RAW_VECTOR_FETCH_BYTES / row_bytes.max(1)).clamp(1, max_rows_per_fetch.max(1)),
        RAW_VECTOR_FETCHES_IN_FLIGHT,
    )
}

/// `batch` cut into at most `num_slices` zero-copy slices of near-equal rows.
fn slice_evenly(batch: RecordBatch, num_slices: usize) -> impl Iterator<Item = RecordBatch> {
    let num_rows = batch.num_rows();
    let rows_per_slice = num_rows.div_ceil(num_slices.max(1)).max(1);
    (0..num_rows)
        .step_by(rows_per_slice)
        .map(move |offset| batch.slice(offset, rows_per_slice.min(num_rows - offset)))
}

/// Whether `column` holds a list of vectors per row rather than one vector.
fn is_multivector_column(schema: &Schema, column: &str) -> Result<bool> {
    let column_type = schema
        .field(column)
        .map(|field| field.data_type())
        .ok_or_else(|| Error::invalid_input(format!("column {column} not found")))?;
    Ok(matches!(
        column_type,
        DataType::List(_) | DataType::LargeList(_)
    ))
}

/// Bytes of one element of a fixed-size vector field.
fn vector_field_element_width(field: &Field) -> usize {
    match field.data_type() {
        DataType::FixedSizeList(item, _) => item.data_type().primitive_width().unwrap_or(4),
        _ => 4,
    }
}

/// The `REASSIGN_RANGE` nearest surviving partitions to `vector` itself, for a
/// vector of a reindexed multivector row: it may belong to a region far from
/// the joined partition the row was found under, so that partition's window
/// would place it wrongly.
fn window_for_vector(
    distance_type: DistanceType,
    ivf: &IvfModel,
    vector: &ArrayRef,
    removed: &HashSet<usize>,
) -> Result<(UInt32Array, FixedSizeListArray)> {
    select_reassign_candidates_impl(distance_type, ivf, usize::MAX, vector, removed)
}

/// The nearest `REASSIGN_RANGE` partitions to `c0`, skipping `part_idx` itself and
/// every partition in `excluded` (partitions being joined away cannot receive
/// vectors). Non-empty whenever a partition outside `excluded` exists.
fn select_reassign_candidates_impl(
    distance_type: DistanceType,
    ivf: &IvfModel,
    part_idx: usize,
    c0: &ArrayRef,
    excluded: &HashSet<usize>,
) -> Result<(UInt32Array, FixedSizeListArray)> {
    let centroids = ivf.centroids_array().unwrap();
    let centroid_dists = distance_type.batch(c0, centroids)?;
    // Fetch enough neighbors that the exclusions cannot empty the candidate set.
    let fetch = (REASSIGN_RANGE + excluded.len() + 1).min(ivf.num_partitions());
    let nearest = sort_to_indices(&centroid_dists, None, Some(fetch))?;
    let filtered_ids = nearest
        .values()
        .iter()
        .copied()
        .filter(|&idx| idx as usize != part_idx && !excluded.contains(&(idx as usize)))
        .take(REASSIGN_RANGE)
        .collect::<Vec<_>>();
    let reassign_candidate_ids = UInt32Array::from(filtered_ids);
    let reassign_candidate_centroids =
        arrow::compute::take(centroids, &reassign_candidate_ids, None)?;
    Ok((
        reassign_candidate_ids,
        reassign_candidate_centroids.as_fixed_size_list().clone(),
    ))
}

pub(crate) fn index_type_string(sub_index: SubIndexType, quantizer: QuantizationType) -> String {
    // FlatBin is a QuantizationType variant used internally for reconstruction,
    // but the persisted index type string uses "FLAT" (differentiated by DataType).
    let quantizer = match quantizer {
        QuantizationType::FlatBin => QuantizationType::Flat,
        other => other,
    };
    match (sub_index, quantizer) {
        // ignore FLAT sub index,
        // IVF_FLAT_FLAT => IVF_FLAT
        // IVF_FLAT_PQ => IVF_PQ
        (SubIndexType::Flat, quantization_type) => format!("IVF_{}", quantization_type),
        (sub_index_type, quantization_type) => {
            if sub_index_type.to_string() == quantization_type.to_string() {
                // ignore redundant quantization type
                // e.g. IVF_PQ_PQ should be IVF_PQ
                format!("IVF_{}", sub_index_type)
            } else {
                format!("IVF_{}_{}", sub_index_type, quantization_type)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::index::{DatasetIndexExt, vector::VectorIndexParams};
    use arrow_array::{Array, Float32Array, NullArray, RecordBatchIterator};
    use lance_core::utils::tokio::{limit_compute_concurrency, with_compute_concurrency};
    use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::v3::shuffler::{
        ShufflePartition, ShufflePartitionWindow, ShufflePartitionWindowPlan,
    };
    use tokio::sync::Notify;

    #[test]
    #[serial_test::serial]
    fn test_should_colocate_partition_pages_scope_and_cap() {
        // SAFETY: Serialized via #[serial_test::serial].
        unsafe {
            std::env::remove_var("LANCE_IVF_COLOCATE_PARTITION_PAGES");
        }
        // Flat-subindex IVF_PQ, IVF_RQ, IVF_SQ, and IVF_FLAT obey the heuristic page cap (65,536).
        assert!(should_colocate_partition_pages("IVF_RQ", 4096, 8));
        assert!(should_colocate_partition_pages("IVF_RQ", 8192, 8));
        assert!(!should_colocate_partition_pages("IVF_RQ", 8193, 8));
        assert!(should_colocate_partition_pages("IVF_PQ", 32768, 2));
        assert!(!should_colocate_partition_pages("IVF_PQ", 32769, 2));
        assert!(should_colocate_partition_pages("IVF_SQ", 32768, 2));
        assert!(!should_colocate_partition_pages("IVF_SQ", 32769, 2));
        assert!(should_colocate_partition_pages("IVF_FLAT", 32768, 2));
        assert!(!should_colocate_partition_pages("IVF_FLAT", 32769, 2));

        // All HNSW variants stay excluded below threshold by default.
        assert!(!should_colocate_partition_pages("IVF_HNSW_PQ", 128, 2));
        assert!(!should_colocate_partition_pages("IVF_HNSW_RQ", 128, 8));
        assert!(!should_colocate_partition_pages("IVF_HNSW_SQ", 128, 2));
        assert!(!should_colocate_partition_pages("IVF_HNSW_FLAT", 128, 2));

        // Env override = 1 forces flat-subindex IVF variants above cap, but STILL excludes HNSW.
        // SAFETY: Serialized via #[serial_test::serial].
        unsafe {
            std::env::set_var("LANCE_IVF_COLOCATE_PARTITION_PAGES", "1");
        }
        assert!(should_colocate_partition_pages("IVF_RQ", 65536, 8));
        assert!(should_colocate_partition_pages("IVF_PQ", 65536, 2));
        assert!(should_colocate_partition_pages("IVF_SQ", 65536, 2));
        assert!(should_colocate_partition_pages("IVF_FLAT", 65536, 2));
        assert!(!should_colocate_partition_pages("IVF_HNSW_PQ", 128, 2));
        assert!(!should_colocate_partition_pages("IVF_HNSW_RQ", 128, 8));
        assert!(!should_colocate_partition_pages("IVF_HNSW_SQ", 128, 2));
        assert!(!should_colocate_partition_pages("IVF_HNSW_FLAT", 128, 2));

        // Env override = 0 disables colocation even below cap.
        // SAFETY: Serialized via #[serial_test::serial].
        unsafe {
            std::env::set_var("LANCE_IVF_COLOCATE_PARTITION_PAGES", "0");
        }
        assert!(!should_colocate_partition_pages("IVF_RQ", 4096, 8));
        assert!(!should_colocate_partition_pages("IVF_PQ", 4096, 2));
        assert!(!should_colocate_partition_pages("IVF_SQ", 4096, 2));
        assert!(!should_colocate_partition_pages("IVF_FLAT", 4096, 2));
        // SAFETY: Serialized via #[serial_test::serial].
        unsafe {
            std::env::remove_var("LANCE_IVF_COLOCATE_PARTITION_PAGES");
        }
    }

    lance_testing::define_stage_event_progress!(BuildProgress, IndexBuildProgress, Result<()>);

    #[derive(Clone, Copy)]
    enum FreshInput {
        Dataset,
        Stream,
        NoRows,
        TrainOnly,
        FailedStream,
    }

    #[rstest::rstest]
    #[case::dataset(FreshInput::Dataset)]
    #[case::stream(FreshInput::Stream)]
    #[case::no_rows(FreshInput::NoRows)]
    #[case::train_only(FreshInput::TrainOnly)]
    #[case::failed_stream(FreshInput::FailedStream)]
    #[tokio::test]
    async fn fresh_build_input(#[case] input: FreshInput) -> Result<()> {
        use crate::dataset::WriteParams;
        use arrow_array::RecordBatchIterator;
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
        use uuid::Uuid;

        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [
                Some(vec![Some(0.0)]),
                None,
                Some(vec![Some(f32::NAN)]),
                Some(vec![Some(10.0)]),
            ],
            1,
        );
        let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)])?;
        let batches = RecordBatchIterator::new(
            [Ok(batch.slice(0, 2)), Ok(batch.slice(2, 2))],
            batch.schema(),
        );
        let dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);
        let rows = dataset.scan().with_row_id().try_into_batch().await?;
        let row_ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let uuid = Uuid::new_v4();
        let index_dir = dataset.indices_dir().join(uuid.to_string());
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 10.0, 20.0]), 1)?;
        let shuffler = create_owned_ivf_shuffler(3, dataset_format_version(&dataset), None)?;
        let progress = Arc::new(BuildProgress::default());
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset.clone(),
            "vec".into(),
            index_dir.clone(),
            DistanceType::L2,
            shuffler,
            Some(IvfBuildParams::try_with_centroids(
                3,
                Arc::new(centroids.clone()),
            )?),
            Some(()),
            (),
            None,
        )?;
        builder.with_progress(progress.clone());
        let expected = match input {
            FreshInput::Dataset => [vec![row_ids.value(0)], vec![row_ids.value(3)], vec![]],
            FreshInput::Stream => {
                let supplied = rows.slice(3, 1).replace_column_by_name(
                    "vec",
                    Arc::new(FixedSizeListArray::try_new_from_values(
                        Float32Array::from(vec![0.0]),
                        1,
                    )?),
                )?;
                builder.shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                    supplied.schema(),
                    stream::iter([Ok(supplied)]),
                )));
                [vec![row_ids.value(3)], vec![], vec![]]
            }
            FreshInput::NoRows => {
                builder
                    .shuffle_data_input(None::<crate::dataset::scanner::DatasetRecordBatchStream>);
                Default::default()
            }
            FreshInput::TrainOnly => {
                builder
                    .with_train_only(true)
                    .with_target_partition_size(None);
                Default::default()
            }
            FreshInput::FailedStream => {
                builder.shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                    rows.schema(),
                    stream::iter([Err(Error::invalid_input("test input stream failed"))]),
                )));
                let Err(error) = builder.build().await else {
                    panic!("expected the input error");
                };
                assert!(
                    error.to_string().contains("test input stream failed"),
                    "{error}"
                );
                let error = builder.build().await.err().unwrap();
                assert!(matches!(error, Error::InvalidInput { .. }));
                assert!(error.to_string().contains("IVF input was consumed"));
                assert!(
                    !dataset
                        .table_state
                        .storage
                        .exists(&index_dir.join(INDEX_FILE_NAME))
                        .await?
                );
                let transitions = progress.recorded_events();
                assert_eq!(
                    transitions
                        .last()
                        .map(|(event, stage, _)| (event.as_str(), stage.as_str())),
                    Some(("start", "shuffle"))
                );
                return Ok(());
            }
        };
        let summary = builder.build().await?;
        assert_eq!(summary.indices_merged, 0);
        assert_eq!(
            summary.num_vectors_shuffled,
            expected.iter().map(Vec::len).sum::<usize>()
        );
        assert_eq!(summary.files.len(), 2);
        let transitions: Vec<_> = progress
            .recorded_events()
            .into_iter()
            .filter(|(event, _, _)| event != "progress")
            .map(|(event, stage, _)| (event, stage))
            .collect();
        let mut expected_stages = vec!["train_ivf", "train_quantizer"];
        if matches!(input, FreshInput::Dataset | FreshInput::Stream) {
            expected_stages.push("shuffle");
        }
        expected_stages.push("merge_partitions");
        let expected_transitions: Vec<_> = expected_stages
            .into_iter()
            .flat_map(|stage| {
                ["start", "complete"].map(|event| (event.to_owned(), stage.to_owned()))
            })
            .collect();
        assert_eq!(transitions, expected_transitions);

        // The attached stream has been consumed. A second build must use its cached
        // shuffle, even though the dataset still has other indexable vectors.
        if matches!(input, FreshInput::Stream) {
            let repeated_progress = Arc::new(BuildProgress::default());
            let repeated = builder
                .with_progress(repeated_progress.clone())
                .build()
                .await?;
            assert_eq!(repeated.num_vectors_shuffled, summary.num_vectors_shuffled);
            assert!(
                !repeated_progress
                    .recorded_events()
                    .iter()
                    .any(|(_, stage, _)| stage == "shuffle")
            );
        }

        let index = IVFIndex::<FlatIndex, FlatQuantizer>::try_new(
            dataset.table_state.storage.clone(),
            dataset.indices_dir(),
            uuid,
            None,
            dataset.table_state.metadata_cache.as_ref(),
            dataset.index_cache.for_index(&uuid, None),
            HashMap::new(),
            Default::default(),
        )
        .await?;
        assert_eq!(index.ivf_model().centroids.as_ref(), Some(&centroids));
        for (partition, expected_ids) in expected.iter().enumerate() {
            assert_eq!(index.partition_size(partition), expected_ids.len());
            if !expected_ids.is_empty() {
                let mut stream = index
                    .partition_reader(partition, false, &NoOpMetricsCollector)
                    .await?;
                let mut ids = Vec::new();
                while let Some(batch) = stream.try_next().await? {
                    ids.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
                }
                assert_eq!(&ids, expected_ids);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn incremental_build_without_existing_segments_can_join_partitions() -> Result<()> {
        use crate::dataset::scanner::DatasetRecordBatchStream;
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;

        let dataset = write_clusters("memory://", &[(2, 0.0)]).await;
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 12]), 4)?;
        let shuffler = create_owned_ivf_shuffler(3, dataset_format_version(&dataset), None)?;
        let index_dir = dataset.indices_dir().join("empty-delta");
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
            dataset,
            "vec".to_owned(),
            index_dir,
            DistanceType::L2,
            shuffler,
            (),
            None,
            OptimizeOptions::default(),
        )?;
        let summary = builder
            .with_ivf(IvfModel::new(centroids, None))
            .with_quantizer(FlatQuantizer::new(4, DistanceType::L2))
            .shuffle_data_input(None::<DatasetRecordBatchStream>)
            .build()
            .await?;
        assert_eq!(summary.indices_merged, 0);
        assert_eq!(summary.num_vectors_shuffled, 0);
        // A fresh build with the same empty input would retain all three centroids.
        assert_eq!(builder.ivf.as_ref().unwrap().num_partitions(), 1);
        Ok(())
    }

    struct SingleBatchReader {
        batch: RecordBatch,
        partition_id: usize,
    }

    #[lance_derive::async_trait]
    impl ShuffleReader for SingleBatchReader {
        async fn read_partition(
            &self,
            partition_id: usize,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            if partition_id != self.partition_id || self.batch.num_rows() == 0 {
                return Ok(None);
            }

            let schema = self.batch.schema();
            let stream = stream::iter(vec![Ok(self.batch.clone())]);
            Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                schema, stream,
            ))))
        }

        fn partition_size(&self, partition_id: usize) -> Result<usize> {
            Ok(if partition_id == self.partition_id {
                self.batch.num_rows()
            } else {
                0
            })
        }

        fn total_loss(&self) -> Option<f64> {
            None
        }
    }

    /// Window reads run in their own tasks, so give admitted ones time to start.
    async fn settled_windows_read(windows_read: &AtomicUsize) -> usize {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        windows_read.load(Ordering::Relaxed)
    }

    struct WindowedBatchReader {
        batches: Vec<RecordBatch>,
        windows_read: Arc<AtomicUsize>,
        first_window_gate: Arc<Notify>,
    }

    #[lance_derive::async_trait]
    impl ShuffleReader for WindowedBatchReader {
        async fn read_partition(
            &self,
            partition_id: usize,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            let Some(batch) = self.batches.get(partition_id) else {
                return Ok(None);
            };
            Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch.clone())]),
            ))))
        }

        fn plan_partition_window(
            &self,
            start_partition_id: usize,
            max_decoded_bytes: usize,
        ) -> Result<ShufflePartitionWindowPlan> {
            if max_decoded_bytes == 0 {
                return Err(Error::invalid_input(
                    "max_decoded_bytes must be greater than 0",
                ));
            }
            if start_partition_id >= self.batches.len() {
                return Err(Error::invalid_input(format!(
                    "start_partition_id={} is out of range [0, {})",
                    start_partition_id,
                    self.batches.len()
                )));
            }
            let end_partition_id = start_partition_id
                .saturating_add(max_decoded_bytes)
                .min(self.batches.len());
            Ok(ShufflePartitionWindowPlan {
                partition_range: start_partition_id..end_partition_id,
                estimated_decoded_bytes: end_partition_id - start_partition_id,
            })
        }

        async fn read_partition_window(
            &self,
            start_partition_id: usize,
            max_decoded_bytes: usize,
        ) -> Result<ShufflePartitionWindow> {
            let plan = self.plan_partition_window(start_partition_id, max_decoded_bytes)?;
            self.windows_read.fetch_add(1, Ordering::Relaxed);
            if start_partition_id == 0 {
                self.first_window_gate.notified().await;
            }
            let partitions = plan
                .partition_range
                .clone()
                .map(|partition_id| {
                    let batch = self.batches[partition_id].clone();
                    ShufflePartition {
                        partition_id,
                        data: Some(Box::new(RecordBatchStreamAdapter::new(
                            batch.schema(),
                            stream::iter(vec![Ok(batch)]),
                        ))),
                    }
                })
                .collect();
            Ok(ShufflePartitionWindow {
                materialized_decoded_bytes: Some(plan.partition_range.len()),
                partition_range: plan.partition_range,
                partitions,
            })
        }

        fn partition_size(&self, partition_id: usize) -> Result<usize> {
            Ok(self
                .batches
                .get(partition_id)
                .map(RecordBatch::num_rows)
                .unwrap_or(0))
        }

        fn total_loss(&self) -> Option<f64> {
            None
        }
    }

    fn flat_partition_batch(partition_id: usize) -> RecordBatch {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![partition_id as f32, partition_id as f32 + 0.5]),
            2,
        )
        .unwrap();
        RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![
                ROW_ID_FIELD.clone(),
                Field::new("vector", vectors.data_type().clone(), false),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![partition_id as u64])),
                Arc::new(vectors),
            ],
        )
        .unwrap()
    }

    // Helper to read centroid i from a FixedSizeListArray as a Vec<f32>
    fn centroid_values(arr: &FixedSizeListArray, i: usize) -> Vec<f32> {
        arr.value(i).as_primitive::<Float32Type>().values().to_vec()
    }

    #[tokio::test]
    async fn partition_entry_admission_preserves_input_order() {
        let entry_permits = Arc::new(Semaphore::new(1));
        let held_permit = entry_permits.clone().acquire_owned().await.unwrap();
        let mut admitted = admit_partition_inputs(vec![0, 1, 2], entry_permits);

        let first = admitted.next();
        tokio::pin!(first);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), &mut first)
                .await
                .is_err()
        );

        drop(held_permit);
        let (partition_id, first_permit) =
            tokio::time::timeout(std::time::Duration::from_millis(100), &mut first)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(partition_id, 0);

        let second = admitted.next();
        tokio::pin!(second);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), &mut second)
                .await
                .is_err()
        );
        drop(first_permit);
        let (partition_id, _second_permit) =
            tokio::time::timeout(std::time::Duration::from_millis(100), &mut second)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(partition_id, 1);
    }

    #[test]
    fn single_partition_window_uses_full_entry_budget() {
        assert_eq!(partition_window_entry_limit(&(0..64), 64, 32, 16), 32);
        assert_eq!(partition_window_entry_limit(&(0..32), 64, 32, 16), 2);
        assert_eq!(partition_window_entry_limit(&(32..64), 64, 32, 16), 2);
    }

    #[tokio::test]
    async fn fresh_partition_build_runs_multiple_windows_end_to_end() {
        let num_partitions = 6;
        let windows_read = Arc::new(AtomicUsize::new(0));
        let first_window_gate = Arc::new(Notify::new());
        let reader = Arc::new(WindowedBatchReader {
            batches: (0..num_partitions).map(flat_partition_batch).collect(),
            windows_read: windows_read.clone(),
            first_window_gate: first_window_gate.clone(),
        });
        let mut build_stream = build_fresh_partitions_windowed(
            reader,
            num_partitions,
            pipeline::build_partition_fn::<FlatIndex, FlatQuantizer>(
                DistanceType::L2,
                FlatQuantizer::new(2, DistanceType::L2),
                (),
                "vector".to_string(),
                None,
                None,
            ),
            FreshPartitionBuildLimits {
                window_bytes: 2,
                decoded_budget_bytes: 4,
                ..FreshPartitionBuildLimits::default()
            },
            None,
        )
        .unwrap();

        let mut ordered_results = OrderedPartitionResults::new(num_partitions);
        let mut merged_partition_ids = Vec::with_capacity(num_partitions);
        if let std::task::Poll::Ready(result) = futures::poll!(build_stream.try_next()) {
            let result = result.unwrap().unwrap();
            ordered_results
                .push(result.value.partition_id, result)
                .unwrap();
        }
        // The 4-byte budget admits two 2-byte windows while the first window is gated.
        let expected_windows = get_num_compute_intensive_cpus().min(2);
        assert_eq!(settled_windows_read(&windows_read).await, expected_windows);
        first_window_gate.notify_one();
        while let Some(result) = build_stream.try_next().await.unwrap() {
            ordered_results
                .push(result.value.partition_id, result)
                .unwrap();
            while let Some((partition_id, result)) = ordered_results.pop_next() {
                assert!(matches!(
                    result.value.payload,
                    PartitionBuildPayload::Built(Some(_))
                ));
                merged_partition_ids.push(partition_id);
            }
        }
        ordered_results.finish().unwrap();

        assert_eq!(windows_read.load(Ordering::Relaxed), 3);
        assert_eq!(
            merged_partition_ids,
            (0..num_partitions).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn fresh_partition_build_respects_compute_concurrency() {
        let num_partitions = 3;
        let windows_read = Arc::new(AtomicUsize::new(0));
        let first_window_gate = Arc::new(Notify::new());
        let reader = Arc::new(WindowedBatchReader {
            batches: (0..num_partitions).map(flat_partition_batch).collect(),
            windows_read: windows_read.clone(),
            first_window_gate: first_window_gate.clone(),
        });
        let build_partition = pipeline::build_partition_fn::<FlatIndex, FlatQuantizer>(
            DistanceType::L2,
            FlatQuantizer::new(2, DistanceType::L2),
            (),
            "vector".to_string(),
            None,
            None,
        );
        let build_partition: BuildPartitionFn =
            Arc::new(move |partition_id, batches, loss, old_graphs| {
                // Check propagation even when the host's global pool has only one CPU.
                assert_eq!(limit_compute_concurrency(usize::MAX), 1);
                build_partition(partition_id, batches, loss, old_graphs)
            });

        with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
            let mut build_stream = build_fresh_partitions_windowed(
                reader,
                num_partitions,
                build_partition,
                FreshPartitionBuildLimits {
                    window_bytes: 1,
                    decoded_budget_bytes: num_partitions,
                    ..FreshPartitionBuildLimits::default()
                },
                None,
            )
            .unwrap();

            // The byte budget admits every window. Only the compute-stage limit
            // prevents another read while the first window is pending.
            assert!(futures::poll!(build_stream.try_next()).is_pending());
            assert_eq!(settled_windows_read(&windows_read).await, 1);
            assert!(futures::poll!(build_stream.try_next()).is_pending());
            assert_eq!(settled_windows_read(&windows_read).await, 1);
            first_window_gate.notify_one();

            let mut built_partition_ids = Vec::with_capacity(num_partitions);
            while let Some(result) = build_stream.try_next().await.unwrap() {
                let PartitionBuildPayload::Built(Some(built)) = &result.value.payload else {
                    panic!("expected Built(Some) partition payload");
                };
                let rows: usize = built
                    .storage_batches
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(RecordBatch::num_rows)
                    .sum();
                assert_eq!(rows, 1);
                built_partition_ids.push(result.value.partition_id);
            }
            assert_eq!(built_partition_ids, vec![0, 1, 2]);
            assert_eq!(windows_read.load(Ordering::Relaxed), num_partitions);
        })
        .await;
        assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
    }

    #[test]
    fn apply_centroid_splits_correct_count_and_ordering() {
        // 4 original centroids at [0,0], [1,1], [2,2], [3,3].
        // Split partitions 1 and 3; verify that:
        //   - result has 6 centroids (4 original + 2 splits)
        //   - unchanged partition indices 0 and 2 keep their original values
        //   - split partitions 1 and 3 have centroid1 at their original index
        //   - centroid2 for each split is appended at the end (indices 4, 5)
        let original = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0_f32, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
            2,
        )
        .unwrap();

        let c1_for_1: ArrayRef = Arc::new(Float32Array::from(vec![1.1_f32, 1.1]));
        let c2_for_1: ArrayRef = Arc::new(Float32Array::from(vec![0.9_f32, 0.9]));
        let c3_for_1: ArrayRef = Arc::new(Float32Array::from(vec![1.2_f32, 1.2]));
        let c1_for_3: ArrayRef = Arc::new(Float32Array::from(vec![3.1_f32, 3.1]));
        let c2_for_3: ArrayRef = Arc::new(Float32Array::from(vec![2.9_f32, 2.9]));

        // Partition 1 splits three ways, partition 3 two ways.
        let splits = vec![
            (1_usize, vec![c1_for_1, c2_for_1, c3_for_1]),
            (3_usize, vec![c1_for_3, c2_for_3]),
        ];
        let result = apply_centroid_splits(&original, &splits).unwrap();

        assert_eq!(result.len(), 7);
        // Unchanged partitions
        assert_eq!(centroid_values(&result, 0), [0.0, 0.0]);
        assert_eq!(centroid_values(&result, 2), [2.0, 2.0]);
        // Replaced centroids (first new centroid of each split partition)
        assert_eq!(centroid_values(&result, 1), [1.1, 1.1]);
        assert_eq!(centroid_values(&result, 3), [3.1, 3.1]);
        // Appended centroids, in split order
        assert_eq!(centroid_values(&result, 4), [0.9, 0.9]);
        assert_eq!(centroid_values(&result, 5), [1.2, 1.2]);
        assert_eq!(centroid_values(&result, 6), [2.9, 2.9]);
    }

    #[test]
    fn select_reassign_candidates_skips_deleted_partition() {
        let dim = 4;
        let centroid_values = Float32Array::from(vec![0.0_f32; dim * 2]);
        let centroids =
            FixedSizeListArray::try_new_from_values(centroid_values, dim as i32).unwrap();
        let mut ivf = IvfModel::new(centroids, None);
        ivf.lengths = vec![10, 20];
        ivf.offsets = vec![0, 10];

        let c0 = ivf.centroid(1).unwrap();
        let (reassign_ids, reassign_centroids) =
            select_reassign_candidates_impl(DistanceType::L2, &ivf, 1, &c0, &HashSet::new())
                .unwrap();

        assert_eq!(reassign_ids.len(), 1);
        assert_eq!(reassign_ids.value(0), 0);
        assert_eq!(reassign_centroids.len(), 1);

        let expected_centroid = ivf.centroid(0).unwrap();
        assert_eq!(
            reassign_centroids
                .value(0)
                .as_primitive::<Float32Type>()
                .values(),
            expected_centroid.as_primitive::<Float32Type>().values()
        );
    }

    #[tokio::test]
    async fn optimize_split_after_append_pushes_partition_over_threshold() {
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        use crate::index::vector::VectorIndexParams;
        use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};
        use arrow_array::RecordBatchIterator;
        use arrow_schema::Schema as ArrowSchema;
        use lance_index::optimize::OptimizeOptions;
        use lance_linalg::distance::MetricType;

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(item_field, 4),
            false,
        )]));

        // Tiny per-row perturbation gives kmeans something to fit while keeping
        // within-cluster variance negligible relative to the 1000-unit cluster
        // separation, so kmeans (k=2) reliably places one centroid per cluster.
        let make_batch = |num_rows: usize, center: f32| -> RecordBatch {
            let mut values = Vec::with_capacity(num_rows * 4);
            for i in 0..num_rows {
                let p = center + (i as f32) * 0.0001;
                values.extend_from_slice(&[p, p, p, p]);
            }
            let fsl =
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
        };

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();

        // 15k near origin (just under split threshold of 4 * 4096 = 16384) plus
        // 1.5k far away in cluster B.
        let initial = vec![Ok(make_batch(15_000, 0.0)), Ok(make_batch(1_500, 1000.0))];
        let reader = RecordBatchIterator::new(initial, schema.clone());
        let mut dataset = crate::Dataset::write(reader, uri, None).await.unwrap();

        // Pin the type default target so the thresholds above are the ones this
        // test reasons about; a build from a partition count would record its own.
        let params = VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                target_partition_size: Some(IndexType::IvfFlat.target_partition_size()),
                ..IvfBuildParams::new(2)
            },
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("idx").await.unwrap();
        let initial_index = dataset
            .open_vector_index("vec", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let initial_ivf = initial_index.ivf_model();
        assert_eq!(initial_ivf.num_partitions(), 2);
        let max_initial = (0..2).map(|p| initial_ivf.partition_size(p)).max().unwrap();
        assert!(
            max_initial <= 16_384,
            "initial max partition size {max_initial} should be at or under split threshold",
        );

        // Append 3k more cluster-A rows so partition 0 grows past the threshold.
        let append = make_batch(3_000, 0.0);
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![append])
            .await
            .unwrap();

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("idx").await.unwrap();
        assert_eq!(indices.len(), 1, "expected merge-all on split");
        let optimized = dataset
            .open_vector_index("vec", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ivf = optimized.ivf_model();

        // 18k rows split ceil(18_000 / 4096) = 5 ways: 2 original + 4 new.
        assert_eq!(
            ivf.num_partitions(),
            6,
            "expected one 5-way split: 2 original + 4 new = 6 partitions",
        );
        let total_rows: usize = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .sum();
        assert_eq!(total_rows, 19_500, "all vectors preserved across split");
    }

    /// Rows of the vector column of the `k` nearest rows to `[center; 4]`,
    /// probing one partition, so a wrongly placed row shows up as a miss.
    async fn nearest_first_components(dataset: &crate::Dataset, center: f32, k: usize) -> Vec<f32> {
        let query = Float32Array::from(vec![center; 4]);
        let batch = dataset
            .scan()
            .nearest("vec", &query, k)
            .unwrap()
            .minimum_nprobes(1)
            .try_into_batch()
            .await
            .unwrap();
        let vectors = batch["vec"].as_fixed_size_list();
        (0..vectors.len())
            .map(|i| vectors.value(i).as_primitive::<Float32Type>().value(0))
            .collect()
    }

    /// The V3 builder is the current write path, so the contract the legacy
    /// IVF_PQ writer enforces has to hold here too: precomputed partition ids
    /// are only meaningful next to the centroids they were assigned against.
    #[tokio::test]
    async fn test_new_rejects_precomputed_buffers_without_centroids() {
        use lance_index::vector::v3::shuffler::IvfShuffler;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let dataset = write_clusters(uri, &[(8, 0.0)]).await;
        let index_dir = dataset.indices_dir().join("idx");

        let mut ivf_params = IvfBuildParams::new(1);
        ivf_params.precomputed_shuffle_buffers =
            Some((Path::from("buffers/data"), vec!["buffer1.lance".to_owned()]));

        let builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset,
            "vec".to_owned(),
            index_dir.clone(),
            DistanceType::L2,
            Box::new(IvfShuffler::new(index_dir, 1)),
            Some(ivf_params),
            Some(()),
            (),
            None,
        );

        let Err(err) = builder else {
            panic!("expected the constructor to reject the params");
        };
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got: {err:?}"
        );
        assert!(
            err.to_string()
                .contains("precomputed_shuffle_buffers requires centroids"),
            "unexpected message: {err}"
        );
    }

    fn cluster_batch(
        schema: &Arc<arrow_schema::Schema>,
        num_rows: usize,
        center: f32,
    ) -> RecordBatch {
        // Tiny per-row perturbation gives kmeans something to fit while keeping
        // within-cluster variance negligible relative to the 1000-unit cluster
        // separation.
        let mut values = Vec::with_capacity(num_rows * 4);
        for i in 0..num_rows {
            let p = center + (i as f32) * 0.0001;
            values.extend_from_slice(&[p, p, p, p]);
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
    }

    /// IVF_FLAT params with one fixed 4-d centroid `[c; 4]` per center, so the
    /// partition layout does not depend on how k-means is seeded.
    fn ivf_flat_at_centers(
        centers: &[f32],
        target_partition_size: Option<usize>,
    ) -> crate::index::vector::VectorIndexParams {
        use crate::index::vector::VectorIndexParams;
        use lance_linalg::distance::MetricType;
        let values: Vec<f32> = centers.iter().flat_map(|&c| [c; 4]).collect();
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
        let mut ivf_params =
            IvfBuildParams::try_with_centroids(centers.len(), Arc::new(centroids)).unwrap();
        ivf_params.target_partition_size = target_partition_size;
        VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf_params)
    }

    /// A batch that already carries `__ivf_part_id` used to panic inside the
    /// spawned transform task (`try_with_column` rejects the duplicate name and
    /// the call site expected it away), and the panic came back out of the
    /// stream as a `JoinError` that was itself unwrapped. Both steps now report.
    #[tokio::test]
    async fn test_shuffle_data_reports_duplicate_partition_id_column() {
        use lance_index::vector::v3::shuffler::IvfShuffler;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let dataset = write_clusters(uri, &[(8, 0.0)]).await;
        let index_dir = dataset.indices_dir().join("idx");

        // A one-row partition map keyed by a row id the batch below carries.
        let parts_uri = format!("{uri}_parts");
        let parts_schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("row_id", DataType::UInt64, false),
            arrow_schema::Field::new("partition", DataType::UInt32, false),
        ]));
        let parts_batch = RecordBatch::try_new(
            parts_schema.clone(),
            vec![
                Arc::new(UInt64Array::from(vec![0u64])),
                Arc::new(UInt32Array::from(vec![0u32])),
            ],
        )
        .unwrap();
        let reader =
            arrow_array::RecordBatchIterator::new(vec![Ok(parts_batch)], parts_schema.clone());
        crate::Dataset::write(reader, &parts_uri, None)
            .await
            .unwrap();

        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 4]), 4)
                .unwrap();
        let mut ivf_params =
            IvfBuildParams::try_with_centroids(1, Arc::new(centroids.clone())).unwrap();
        ivf_params.precomputed_partitions_file = Some(parts_uri);

        let builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset,
            "vec".to_owned(),
            index_dir.clone(),
            DistanceType::L2,
            Box::new(IvfShuffler::new(index_dir, 1)),
            Some(ivf_params),
            Some(()),
            (),
            None,
        );
        let Ok(mut builder) = builder else {
            panic!("the builder should accept centroids with a partitions file");
        };
        builder
            .with_ivf(IvfModel::new(centroids, None))
            .with_quantizer(FlatQuantizer::new(4, DistanceType::L2));

        // The batch arrives with the partition column already attached.
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            ROW_ID_FIELD.clone(),
            arrow_schema::Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                    4,
                ),
                true,
            ),
            PART_ID_FIELD.clone(),
        ]));
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 4]), 4)
                .unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(vec![0u64])),
                Arc::new(vectors),
                Arc::new(UInt32Array::from(vec![0u32])),
            ],
        )
        .unwrap();

        let result = builder
            .shuffle_data(Some(stream::iter(vec![Ok(batch)])))
            .await;
        let Err(err) = result else {
            panic!("expected the duplicate partition column to be reported");
        };
        assert!(
            err.to_string().contains("precomputed partition ids"),
            "unexpected error: {err}"
        );
    }

    /// `n` random 8-d vectors around `center`, with ids from `first_id`.
    fn random_vectors(first_id: u64, n: usize, center: f32, seed: u64) -> RecordBatch {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let values: Vec<f32> = (0..n * 8)
            .map(|_| center + rng.random_range(-1.0..1.0))
            .collect();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 8).unwrap();
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("vec", vectors.data_type().clone(), false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from_iter_values(first_id..first_id + n as u64)),
                Arc::new(vectors),
            ],
        )
        .unwrap()
    }

    /// The `batch` rows at `ids`, keyed by row id as an index stores them.
    fn partition_rows(batch: &RecordBatch, ids: impl Iterator<Item = u64>) -> RecordBatch {
        let ids: Vec<u64> = ids.collect();
        let taken =
            arrow::compute::take(batch["vec"].as_ref(), &UInt64Array::from(ids.clone()), None)
                .unwrap();
        RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![
                ROW_ID_FIELD.clone(),
                Field::new("vec", taken.data_type().clone(), false),
            ])),
            vec![Arc::new(UInt64Array::from(ids)), taken],
        )
        .unwrap()
    }

    #[rstest::rstest]
    // 50 of the old graph's 500 rows moved out and 100 rows moved in.
    #[case::rows_moved(50..600, 0..500)]
    // 100 rows appended: inserted into the old graph.
    #[case::rows_added(0..600, 0..500)]
    // Nothing changed: the old graph is reused as is.
    #[case::unchanged(0..500, 0..500)]
    // Most old rows moved out: rebuilt.
    #[case::mostly_moved(400..600, 0..500)]
    // No old row survives: rebuilt from the new rows alone.
    #[case::no_old_row_left(500..600, 0..500)]
    fn test_merge_partition_graphs(
        #[case] final_rows: std::ops::Range<u64>,
        #[case] old_rows: std::ops::Range<u64>,
        // Written by a version with misaligned level offsets: rebuilt.
        #[values(false, true)] legacy_level_offsets: bool,
    ) {
        use lance_index::vector::hnsw::builder::HnswBuildParams;

        let all = random_vectors(0, 600, 0.0, 7);
        let params = HnswBuildParams::default().num_edges(12).ef_construction(40);
        let build = |rows: std::ops::Range<u64>| {
            pipeline::build_index::<HNSW, FlatQuantizer>(
                DistanceType::L2,
                FlatQuantizer::new(8, DistanceType::L2),
                params.clone(),
                vec![partition_rows(&all, rows)],
                "vec".to_owned(),
                None,
                None,
            )
            .unwrap()
        };
        let (old_storage, old_graph) = build(old_rows);
        let old_batch = if legacy_level_offsets {
            let batch = old_graph.to_legacy_batch().unwrap();
            assert!(
                HNSW::load(batch.clone())
                    .unwrap()
                    .top_level_node()
                    .is_none()
            );
            batch
        } else {
            old_graph.to_batch().unwrap()
        };
        let old_graphs = vec![OldPartitionGraph {
            row_ids: old_storage.row_ids().copied().map(Some).collect(),
            graph: old_batch,
        }];

        let (storage, graph) = pipeline::merge_partition_graphs::<HNSW, FlatQuantizer>(
            DistanceType::L2,
            FlatQuantizer::new(8, DistanceType::L2),
            params.clone(),
            vec![partition_rows(&all, final_rows.clone())],
            "vec".to_owned(),
            None,
            old_graphs,
        )
        .unwrap();

        let mut row_ids: Vec<u64> = storage.row_ids().copied().collect();
        row_ids.sort_unstable();
        assert_eq!(row_ids, final_rows.clone().collect::<Vec<_>>());
        assert_eq!(graph.len(), storage.len());
        let written = graph.to_batch().unwrap();
        assert_eq!(
            graph.metadata().level_offsets.last().copied(),
            Some(written.num_rows())
        );
        assert!(HNSW::load(written).unwrap().top_level_node().is_some());

        // Each partition row finds itself.
        let query_params = lance_index::vector::hnsw::builder::HnswQueryParams {
            ef: 64,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let found = final_rows
            .clone()
            .step_by(10)
            .filter(|id| {
                let query = all["vec"].as_fixed_size_list().value(*id as usize);
                let (nearest, _) = graph
                    .search_basic(query, 1, &query_params, None, &storage)
                    .unwrap();
                storage.row_id(nearest[0].id) == *id
            })
            .count();
        let queries = final_rows.step_by(10).count();
        assert!(found * 10 >= queries * 9, "found {found} of {queries}");
    }

    /// Subvectors A (node 0) and B (node 1) of row 7 started in this partition,
    /// and a split left one of them; which one is unknown, so neither old node
    /// keeps the row, while row 9 (node 2) keeps its position. A row id the
    /// remapper dropped and one no longer in the partition are deleted.
    #[test]
    fn test_claim_old_nodes_reindexes_ambiguous_multivector_rows() {
        let row_positions = HashMap::from([(7, 0), (9, 1), (11, 2)]);
        let claims = claim_old_nodes(
            &[
                vec![Some(7), Some(7), Some(9), None],
                vec![Some(11), Some(13)],
            ],
            &row_positions,
        );
        assert_eq!(
            claims,
            vec![vec![None, None, Some(1), None], vec![Some(2), None]]
        );
    }

    /// A dataset of `clusters` (first id, rows, center) with an IVF_HNSW_FLAT
    /// index "idx" whose partitions are fixed at the cluster centers and whose
    /// target partition size is 500, so partitions split above 2000 rows and
    /// join below 125.
    async fn hnsw_dataset(uri: &str, clusters: &[(u64, usize, f32)]) -> crate::Dataset {
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::vector::hnsw::builder::HnswBuildParams;

        let batches: Vec<RecordBatch> = clusters
            .iter()
            .map(|(first_id, rows, center)| random_vectors(*first_id, *rows, *center, *first_id))
            .collect();
        let schema = batches[0].schema();
        let reader = arrow_array::RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        let mut dataset = crate::Dataset::write(reader, uri, None).await.unwrap();

        let centers: Vec<f32> = clusters
            .iter()
            .flat_map(|(_, _, center)| [*center; 8])
            .collect();
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(centers), 8).unwrap();
        let params = VectorIndexParams::ivf_hnsw(
            DistanceType::L2,
            IvfBuildParams {
                target_partition_size: Some(500),
                ..IvfBuildParams::try_with_centroids(clusters.len(), Arc::new(centroids)).unwrap()
            },
            HnswBuildParams::default().num_edges(12).ef_construction(40),
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn append_vectors(
        dataset: crate::Dataset,
        first_id: u64,
        rows: usize,
        center: f32,
    ) -> crate::Dataset {
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![random_vectors(first_id, rows, center, first_id)])
            .await
            .unwrap()
    }

    /// Recall@10 of the index against a flat scan, probing every partition, for
    /// queries around each of `centers`; no row with an id in `deleted` may
    /// come back.
    async fn assert_hnsw_recall(
        dataset: &crate::Dataset,
        centers: &[f32],
        deleted: impl Fn(u64) -> bool,
    ) {
        let index = open_single_segment(dataset).await;
        let ids = |batch: RecordBatch| -> HashSet<u64> {
            batch["id"]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied()
                .collect()
        };
        let mut hits = 0;
        let mut total = 0;
        for (i, center) in centers.iter().enumerate() {
            let queries = random_vectors(0, 10, *center, 1000 + i as u64);
            for q in 0..queries.num_rows() {
                let query = queries["vec"].as_fixed_size_list().value(q);
                let truth = ids(dataset
                    .scan()
                    .nearest("vec", query.as_ref(), 10)
                    .unwrap()
                    .use_index(false)
                    .try_into_batch()
                    .await
                    .unwrap());
                let found = ids(dataset
                    .scan()
                    .nearest("vec", query.as_ref(), 10)
                    .unwrap()
                    .minimum_nprobes(index.ivf_model().num_partitions())
                    .ef(100)
                    .try_into_batch()
                    .await
                    .unwrap());
                assert!(
                    found.iter().all(|id| !deleted(*id)),
                    "a deleted row came back: {found:?}"
                );
                hits += truth.intersection(&found).count();
                total += truth.len();
            }
        }
        assert!(hits * 10 >= total * 8, "recall {hits} / {total}");
    }

    #[tokio::test]
    async fn optimize_split_reuses_hnsw_graphs_and_keeps_recall() {
        use crate::index::DatasetIndexExt;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let dataset = hnsw_dataset(uri, &[(0, 1200, 0.0), (1200, 600, 100.0)]).await;

        // A delta segment, then tombstones, then enough rows to split partition 0.
        let mut dataset = append_vectors(dataset, 1800, 300, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(dataset.load_indices_by_name("idx").await.unwrap().len(), 2);
        dataset.delete("id % 10 = 0").await.unwrap();
        let mut dataset = append_vectors(dataset, 2100, 1000, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        assert!(
            open_single_segment(&dataset)
                .await
                .ivf_model()
                .num_partitions()
                > 2
        );
        // Rows appended after the delete reuse no deleted id below 2100.
        assert_hnsw_recall(&dataset, &[0.0, 100.0], |id| id < 2100 && id % 10 == 0).await;
    }

    #[tokio::test]
    async fn optimize_join_reuses_hnsw_graphs_and_keeps_recall() {
        use crate::index::DatasetIndexExt;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        // Removing partition 0 renumbers both survivors. Their storage and
        // graphs must still be loaded using the original partition ids.
        let dataset = hnsw_dataset(
            uri,
            &[(0, 100, -100.0), (100, 1200, 0.0), (1300, 600, 100.0)],
        )
        .await;
        let mut dataset = append_vectors(dataset, 1900, 50, 0.0).await;
        dataset.delete("id % 10 = 0").await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        assert_eq!(
            open_single_segment(&dataset)
                .await
                .ivf_model()
                .num_partitions(),
            2
        );
        assert_hnsw_recall(&dataset, &[0.0, 100.0, -100.0], |id| id % 10 == 0).await;
    }

    #[tokio::test]
    async fn optimize_merge_reuses_hnsw_graphs_and_keeps_recall() {
        use crate::index::DatasetIndexExt;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let mut dataset = hnsw_dataset(uri, &[(0, 1000, 0.0), (1000, 600, 100.0)]).await;
        // Two delta segments, tombstones, then rows no segment indexes yet.
        for (first_id, center) in [(1600, 0.0), (1800, 100.0)] {
            dataset = append_vectors(dataset, first_id, 200, center).await;
            dataset
                .optimize_indices(&OptimizeOptions::default())
                .await
                .unwrap();
        }
        assert_eq!(dataset.load_indices_by_name("idx").await.unwrap().len(), 3);
        dataset.delete("id % 10 = 0").await.unwrap();
        let mut dataset = append_vectors(dataset, 2000, 100, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(3))
            .await
            .unwrap();

        assert_eq!(
            open_single_segment(&dataset)
                .await
                .ivf_model()
                .num_partitions(),
            2
        );
        assert_hnsw_recall(&dataset, &[0.0, 100.0], |id| id < 2000 && id % 10 == 0).await;
    }

    /// A stable-row-id update keeps the row id but replaces the vector, so the
    /// old graph node must not claim the replacement.
    #[tokio::test]
    async fn optimize_merge_reindexes_stable_row_id_updates() {
        use crate::dataset::{MergeInsertBuilder, WhenMatched, WriteParams};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::vector::hnsw::builder::HnswBuildParams;

        let original = random_vectors(0, 2000, 0.0, 7);
        let replacements = random_vectors(1400, 600, 0.0, 19);
        let schema = original.schema();
        let reader = arrow_array::RecordBatchIterator::new([Ok(original)], schema.clone());
        let mut dataset = crate::Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 500,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &VectorIndexParams::ivf_hnsw(
                    DistanceType::L2,
                    IvfBuildParams::new(1),
                    HnswBuildParams::default().num_edges(12).ef_construction(40),
                ),
                false,
            )
            .await
            .unwrap();
        let reader =
            arrow_array::RecordBatchIterator::new([Ok(replacements.clone())], schema.clone());
        let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .try_build()
            .unwrap()
            .execute(lance_datafusion::utils::reader_to_stream(Box::new(reader)))
            .await
            .unwrap();
        let mut dataset = dataset.as_ref().clone();
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();

        // Each replaced vector finds itself.
        let queries = replacements["vec"].as_fixed_size_list();
        let mut found = 0;
        for i in (0..queries.len()).step_by(6) {
            let nearest = dataset
                .scan()
                .nearest("vec", queries.value(i).as_ref(), 1)
                .unwrap()
                .minimum_nprobes(1)
                .ef(64)
                .try_into_batch()
                .await
                .unwrap();
            found +=
                usize::from(nearest["id"].as_primitive::<UInt64Type>().value(0) == 1400 + i as u64);
        }
        assert!(found >= 90, "found {found} of 100 replaced vectors");
    }

    #[tokio::test]
    async fn optimize_merge_reuses_hnsw_graphs_under_deferred_remap() {
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use crate::index::DatasetIndexExt;
        use crate::index::loading::DatasetIndexInternalExt;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let dataset = hnsw_dataset(uri, &[(0, 1000, 0.0), (1000, 600, 100.0)]).await;
        let mut dataset = append_vectors(dataset, 1600, 200, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        dataset.delete("id % 5 = 0").await.unwrap();
        // Compaction drops the deleted rows and moves the rest, so both
        // segments now translate their rows through the fragment reuse index.
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await
                .unwrap()
                .is_some()
        );

        let mut existing = Vec::new();
        for segment in dataset.load_indices_by_name("idx").await.unwrap() {
            let index = dataset
                .open_vector_index("vec", &segment.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            existing.push(ExistingIndex::unfiltered(index, true));
        }
        // Partition 0 holds ids 0..1000 and the delta's 1600..1800; one node in
        // five lost its row.
        let graphs = pipeline::load_partition_graphs::<HNSW, FlatQuantizer>(
            0,
            &existing,
            &RoaringTreemap::new(),
        )
        .await
        .unwrap();
        assert_eq!(graphs.len(), 2);
        for graph in &graphs {
            assert_eq!(
                HNSW::load(graph.graph.clone()).unwrap().len(),
                graph.row_ids.len()
            );
        }
        let dropped = graphs
            .iter()
            .flat_map(|graph| &graph.row_ids)
            .filter(|row_id| row_id.is_none())
            .count();
        assert_eq!(dropped, 240);

        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        assert_hnsw_recall(&dataset, &[0.0, 100.0], |id| id % 5 == 0).await;
    }

    fn cluster_schema() -> Arc<arrow_schema::Schema> {
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(item_field, 4),
            false,
        )]))
    }

    async fn write_clusters(uri: &str, clusters: &[(usize, f32)]) -> crate::Dataset {
        use arrow_array::RecordBatchIterator;
        let schema = cluster_schema();
        let batches = clusters
            .iter()
            .map(|(rows, center)| Ok(cluster_batch(&schema, *rows, *center)))
            .collect::<Vec<_>>();
        let reader = RecordBatchIterator::new(batches, schema);
        crate::Dataset::write(reader, uri, None).await.unwrap()
    }

    async fn append_cluster(dataset: crate::Dataset, rows: usize, center: f32) -> crate::Dataset {
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        let batch = cluster_batch(&cluster_schema(), rows, center);
        InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap()
    }

    async fn open_single_segment(dataset: &crate::Dataset) -> Arc<dyn VectorIndex> {
        use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};
        let indices = dataset.load_indices_by_name("idx").await.unwrap();
        assert_eq!(
            indices.len(),
            1,
            "expected the rebalance to merge into one segment"
        );
        dataset
            .open_vector_index("vec", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn hnsw_build_split_keeps_partitions_searchable_on_a_near_tie() -> Result<()> {
        const DIM: usize = 128;
        // The zero vector is almost equidistant from these two centroids.
        // AVX2 pairwise and batch L2 disagree on which is closer.
        let mut neighbor = [1.0; DIM];
        neighbor[0] = 4096.0;
        let mut proposal = [0.0; DIM];
        proposal[0] = 4096.0;
        proposal[1] = 11.0;
        let twice_proposal = proposal.map(|v| v * 2.0);
        let mut sample = vec![[0.0; DIM], twice_proposal];
        sample.extend((1..=4).map(|i| [16_384.0 * i as f32; DIM]));
        let mut rows = sample.repeat(3);
        let mut partition_ids = vec![0_u32; rows.len()];
        rows.extend([neighbor, twice_proposal]);
        partition_ids.extend([1, 2]);

        let vectors = |rows: &[[f32; DIM]]| {
            FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values(rows.iter().flatten().copied()),
                DIM as i32,
            )
        };
        let batch = |rows: &[[f32; DIM]]| -> Result<RecordBatch> {
            Ok(RecordBatch::try_from_iter([(
                "vec",
                Arc::new(vectors(rows)?) as ArrayRef,
            )])?)
        };
        let reader = |batch: RecordBatch| {
            let schema = batch.schema();
            RecordBatchIterator::new([Ok(batch)], schema)
        };
        let partition_map = RecordBatch::try_from_iter([
            (
                "row_id",
                Arc::new(UInt64Array::from_iter_values(0..rows.len() as u64)) as ArrayRef,
            ),
            (
                "partition",
                Arc::new(UInt32Array::from(partition_ids)) as ArrayRef,
            ),
        ])?;
        let tmp = tempfile::tempdir()?;
        let parts = tmp.path().join("partitions");
        let parts = parts.to_str().unwrap();
        Dataset::write(reader(partition_map), parts, None).await?;
        let mut dataset = Dataset::write(reader(batch(&rows)?), "memory://", None).await?;
        let mut ivf = IvfBuildParams::try_with_centroids(
            3,
            Arc::new(vectors(&[proposal, neighbor, twice_proposal])?),
        )?;
        ivf.target_partition_size = Some(4);
        ivf.precomputed_partitions_file = Some(parts.to_owned());
        let params = VectorIndexParams::ivf_hnsw(DistanceType::L2, ivf, HnswBuildParams::default());
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await?;
        dataset.append(reader(batch(&[neighbor])?), None).await?;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await?;

        let index = open_single_segment(&dataset).await;
        let sizes: Vec<_> = (0..index.ivf_model().num_partitions())
            .map(|part| index.partition_size(part))
            .collect();
        assert!(sizes.len() > 3, "expected a split: {sizes:?}");
        assert!(sizes.iter().all(|&size| size > 0), "{sizes:?}");
        assert_eq!(sizes.iter().sum::<usize>(), rows.len() + 1);
        let query = Float32Array::from(proposal.to_vec());
        let result = dataset
            .scan()
            .nearest("vec", &query, 1)?
            .nprobes(1)
            .try_into_batch()
            .await?;
        assert_eq!(result.num_rows(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn optimize_splits_oversized_partition_to_target_in_one_pass() {
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::optimize::OptimizeOptions;
        use lance_linalg::distance::MetricType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let mut dataset = write_clusters(uri, &[(15_000, 0.0), (1_500, 1000.0)]).await;
        // Pin the type default target so the split below is the one this test
        // reasons about; a build from a partition count would record its own.
        let params = VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                target_partition_size: Some(IndexType::IvfFlat.target_partition_size()),
                ..IvfBuildParams::new(2)
            },
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        // 36k rows in partition 0: ceil(36_000 / 4096) = 9 pieces of the target
        // size, produced by one optimize instead of one halving per call.
        let mut dataset = append_cluster(dataset, 21_000, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        assert_eq!(ivf.num_partitions(), 2 + 8, "one 9-way split");
        let sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        assert_eq!(
            sizes.iter().sum::<usize>(),
            37_500,
            "all vectors preserved across split"
        );
        let max_size = *sizes.iter().max().unwrap();
        assert!(
            max_size <= 4 * 4096,
            "no partition may stay above the split threshold after one pass, got {max_size}"
        );
        // Every piece is findable through its own centroid.
        let found = nearest_first_components(&dataset, 3.0, 5).await;
        assert_eq!(found.len(), 5);
        assert!(found.iter().all(|v| (0.0..=3.6).contains(v)), "{found:?}");
    }

    #[tokio::test]
    async fn optimize_joins_all_undersized_partitions_in_one_pass() {
        use crate::index::DatasetIndexExt;
        use lance_index::optimize::OptimizeOptions;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        // Three partitions under the join threshold (25% of 4096 = 1024 rows).
        let mut dataset = write_clusters(
            uri,
            &[(2_000, 0.0), (100, 1000.0), (100, 2000.0), (100, 3000.0)],
        )
        .await;
        // Pin the type default target the threshold above is computed from; a
        // build from a partition count would record its own.
        let params = ivf_flat_at_centers(
            &[0.0, 1000.0, 2000.0, 3000.0],
            Some(IndexType::IvfFlat.target_partition_size()),
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let mut dataset = append_cluster(dataset, 10, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        let sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        assert_eq!(
            sizes,
            vec![2_310],
            "all three undersized partitions joined in one pass"
        );
        // Rows of a joined partition are still indexed.
        let found = nearest_first_components(&dataset, 3000.0, 3).await;
        assert!(
            found.iter().all(|v| (3000.0..=3000.1).contains(v)),
            "{found:?}"
        );
    }

    #[tokio::test]
    async fn optimize_steady_state_keeps_small_delta_partitions() {
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::optimize::OptimizeOptions;
        use lance_linalg::distance::MetricType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        // Two partitions of 1_500 rows, above the join threshold (25% of 4096).
        let mut dataset = write_clusters(uri, &[(1_500, 0.0), (1_500, 1000.0)]).await;
        // Pin the type default target so the threshold above is the one this
        // test reasons about; a build from a partition count would record its own.
        let params = VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                target_partition_size: Some(IndexType::IvfFlat.target_partition_size()),
                ..IvfBuildParams::new(2)
            },
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        // A small append becomes a delta segment whose partitions hold ~100 rows.
        let dataset = append_cluster(dataset, 100, 0.0).await;
        let mut dataset = append_cluster(dataset, 100, 1000.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let indices = dataset.load_indices_by_name("idx").await.unwrap();
        assert_eq!(indices.len(), 2, "the append is a delta segment");

        // Summed over both segments every partition is normal-sized, so a
        // steady-state optimize must leave the delta's small partitions alone.
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let indices = dataset.load_indices_by_name("idx").await.unwrap();
        assert_eq!(indices.len(), 2, "steady state is a no-op");
        for index in &indices {
            use crate::index::loading::DatasetIndexInternalExt;
            let opened = dataset
                .open_vector_index("vec", &index.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(
                opened.ivf_model().num_partitions(),
                2,
                "no partition was joined away"
            );
        }
    }

    #[tokio::test]
    async fn optimize_split_threshold_honors_persisted_target_partition_size() {
        use crate::index::DatasetIndexExt;
        use crate::index::vector::{StageParams, VectorIndexParams};
        use lance_index::optimize::OptimizeOptions;
        use lance_linalg::distance::MetricType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        let mut dataset = write_clusters(uri, &[(5_000, 0.0), (500, 1000.0)]).await;
        // 5_000 rows exceed 4 x 1024 but not 4 x 4096 (the IVF_FLAT default), so
        // the split only happens when the recorded target is used.
        let mut params = VectorIndexParams::ivf_flat(2, MetricType::L2);
        let StageParams::Ivf(ivf_params) = &mut params.stages[0] else {
            panic!("ivf_flat params start with the IVF stage");
        };
        ivf_params.target_partition_size = Some(1024);
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let mut dataset = append_cluster(dataset, 10, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        assert_eq!(
            ivf.num_partitions(),
            2 + 4,
            "5_010 rows split ceil(5010 / 1024) = 5 ways"
        );
        let total: usize = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .sum();
        assert_eq!(total, 5_510);
    }

    /// Partitions of `sizes` rows with one-dimensional centroids at `positions`.
    fn ivf_on_a_line(positions: &[f32]) -> IvfModel {
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(positions.to_vec()), 1)
                .unwrap();
        IvfModel::new(centroids, None)
    }

    #[test]
    fn plan_partition_adjustment_keeps_room_for_every_joined_row() {
        // Forty partitions of 24 rows at target 100 (threshold 400): 960 rows
        // need three survivors, so at most 37 may be joined even though every
        // one is under the join threshold of 25.
        let (_, joins) = plan_partition_adjustment(&[24; 40], 100);
        assert_eq!(joins.len(), 37, "{joins:?}");
        // Five partitions of 20 rows fit in one survivor.
        let (_, joins) = plan_partition_adjustment(&[20; 5], 100);
        assert_eq!(joins.len(), 4, "{joins:?}");
    }

    #[tokio::test]
    async fn optimize_join_keeps_every_destination_below_the_split_threshold() {
        use crate::index::DatasetIndexExt;
        use lance_index::optimize::OptimizeOptions;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        // The 24 rows of the partition at 0 sit at 4.0, nearer to the 390-row
        // partition at 10 than to the 100-row one at -9. Only ten fit below the
        // split threshold of 400; the other fourteen must go to -9.
        let mut dataset = write_clusters(uri, &[(24, 4.0), (100, -9.0), (390, 10.0)]).await;
        let params = ivf_flat_at_centers(&[0.0, -9.0, 10.0], Some(100));
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let mut dataset = append_cluster(dataset, 1, -9.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        let mut sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        sizes.sort_unstable();
        assert_eq!(sizes, vec![115, 400]);
    }

    /// Rows of 4-d vectors, each row a list with one vector per given center,
    /// nudged apart along the last dimension so no two rows are identical.
    fn multivector_batch(rows: &[Vec<[f32; 4]>], first_id: usize) -> RecordBatch {
        let mut values = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            for center in row {
                let mut vector = *center;
                vector[3] += (first_id + i) as f32 * 0.0001;
                values.extend_from_slice(&vector);
            }
        }
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
        let item_field = Arc::new(Field::new("item", vectors.data_type().clone(), true));
        let offsets = arrow::buffer::OffsetBuffer::from_lengths(rows.iter().map(|row| row.len()));
        let list = arrow_array::ListArray::new(item_field, offsets, Arc::new(vectors), None);
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            list.data_type().clone(),
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(list)]).unwrap()
    }

    #[tokio::test]
    async fn optimize_join_counts_room_after_the_reindexed_rows_leave() {
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use arrow_array::RecordBatchIterator;
        use lance_index::optimize::OptimizeOptions;
        use lance_linalg::distance::MetricType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        const C0: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        const C1: [f32; 4] = [0.0, 1.0, 0.0, 0.0];
        const C2: [f32; 4] = [0.0, 0.0, 1.0, 0.0];
        // Twenty rows with one vector at c0 and eighteen at c1 make up all but
        // one of partition 1's 361 entries; 380 single-vector rows sit at c2.
        // At target 100 partition 0 (20 entries) is joined away, which reindexes
        // those twenty rows: their 360 entries leave partition 1 first, so all
        // 380 of their vectors fit below the split threshold of 400, where the
        // 39 rows of room partition 1 had before could not hold them.
        let mut rows: Vec<Vec<[f32; 4]>> = (0..20)
            .map(|_| {
                std::iter::once(C0)
                    .chain(std::iter::repeat_n(C1, 18))
                    .collect()
            })
            .collect();
        rows.extend((0..380).map(|_| vec![C2]));
        let batch = multivector_batch(&rows, 0);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = crate::Dataset::write(reader, uri, None).await.unwrap();
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from([C0, C1, C2].concat()), 4)
                .unwrap();
        let mut ivf_params = IvfBuildParams::try_with_centroids(3, Arc::new(centroids)).unwrap();
        ivf_params.target_partition_size = Some(100);
        let params = VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf_params);
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let append = multivector_batch(&[vec![C1]], rows.len());
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![append])
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        let sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        assert_eq!(ivf.num_partitions(), 2, "{sizes:?}");
        assert_eq!(
            sizes.iter().sum::<usize>(),
            761,
            "every vector indexed once"
        );
        assert!(
            sizes.iter().all(|&rows| rows <= 400),
            "a join destination exceeds the split threshold: {sizes:?}"
        );
    }

    /// A batch with one `Float32` column `vec` holding `values`.
    fn float_batch(values: Vec<f32>) -> RecordBatch {
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "vec",
            DataType::Float32,
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Float32Array::from(values))]).unwrap()
    }

    #[rstest::rstest]
    fn raw_vector_fetch_shape_bounds_each_fetch_to_the_budget(
        #[values(64 * 1024, 4 * 1024)] block_size: usize,
        #[values(8, 128, 1024, 4096)] dimension: usize,
        #[values(
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::UInt8
        )]
        element_type: DataType,
    ) {
        let width = element_type.primitive_width().unwrap();
        let vector_field = Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", element_type, true)),
                dimension as i32,
            ),
            false,
        );
        let (rows_per_fetch, prefetch) =
            raw_vector_fetch_shape(false, dimension, &vector_field, block_size);
        assert!(rows_per_fetch >= 1);
        assert!(rows_per_fetch <= block_size);
        assert!(
            rows_per_fetch * dimension * width <= RAW_VECTOR_FETCH_BYTES,
            "{rows_per_fetch} rows of {dimension} x {width} bytes exceed the fetch budget"
        );
        assert_eq!(prefetch, RAW_VECTOR_FETCHES_IN_FLIGHT);
    }

    #[rstest::rstest]
    #[case::small_rows(16 * 1024, (64, 8))]
    #[case::one_batch_per_fetch(RAW_VECTOR_FETCH_BYTES / 4, (4, 8))]
    #[case::row_fills_a_fetch(RAW_VECTOR_FETCH_BYTES, (1, 8))]
    #[case::row_over_a_fetch(4 * RAW_VECTOR_FETCH_BYTES, (1, 2))]
    #[case::row_over_the_budget(64 * RAW_VECTOR_FETCH_BYTES, (1, 1))]
    fn multivector_scan_shape_bounds_read_ahead_bytes(
        #[case] row_bytes: usize,
        #[case] expected: (usize, usize),
    ) {
        assert_eq!(multivector_scan_shape(row_bytes, 8), expected);
    }

    /// Every vector comes back once, in order, under its own row id, and no
    /// output row holds more than the limit.
    #[rstest::rstest]
    #[case(1, 11)]
    #[case(2, 7)]
    #[case(3, 3)]
    #[case(100, 1)]
    fn split_multivector_rows_slices_long_rows(
        #[case] max_vectors: usize,
        #[case] expected_batches: usize,
    ) {
        const A: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        let lengths = [5, 0, 1, 3, 2];
        let rows: Vec<Vec<[f32; 4]>> = lengths.iter().map(|&len| vec![A; len]).collect();
        let batch = multivector_batch(&rows, 0)
            .try_with_column(
                ROW_ID_FIELD.clone(),
                Arc::new(UInt64Array::from_iter_values(10..15)),
            )
            .unwrap();
        // Tell the vectors of a row apart.
        let lists = batch["vec"].as_list::<i32>();
        let numbered = Float32Array::from_iter_values((0..11 * 4).map(|i| i as f32));
        let vectors = FixedSizeListArray::try_new_from_values(numbered, 4).unwrap();
        let DataType::List(item) = lists.data_type() else {
            unreachable!()
        };
        let lists = arrow_array::ListArray::new(
            item.clone(),
            lists.offsets().clone(),
            Arc::new(vectors),
            None,
        );
        let batch =
            RecordBatch::try_new(batch.schema(), vec![Arc::new(lists), batch[ROW_ID].clone()])
                .unwrap();

        let slices = split_multivector_rows(&batch, "vec", max_vectors).unwrap();
        let mut regrouped = vec![Vec::<f32>::new(); lengths.len()];
        for slice in &slices {
            let lists = slice["vec"].as_list::<i32>();
            let row_ids = slice[ROW_ID].as_primitive::<UInt64Type>();
            for row in 0..slice.num_rows() {
                let vectors = lists.value(row);
                assert!(vectors.len() <= max_vectors);
                let values = vectors.as_fixed_size_list().values().clone();
                regrouped[row_ids.value(row) as usize - 10]
                    .extend(values.as_primitive::<Float32Type>().values());
            }
        }
        let mut next = 0;
        for (row, &len) in lengths.iter().enumerate() {
            let expected: Vec<f32> = (next..next + len * 4).map(|i| i as f32).collect();
            assert_eq!(regrouped[row], expected, "row {row}");
            next += len * 4;
        }
        // Short rows between long ones stay in one batch.
        assert_eq!(slices.len(), expected_batches);
    }

    #[rstest::rstest]
    fn raw_vector_fetch_shape_fetches_multivectors_one_row_at_a_time(
        #[values(64 * 1024, 4 * 1024)] block_size: usize,
        #[values(8, 1024)] dimension: usize,
    ) {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let vector_field = Field::new(
            "vec",
            DataType::FixedSizeList(item, dimension as i32),
            false,
        );
        assert_eq!(
            raw_vector_fetch_shape(true, dimension, &vector_field, block_size),
            (1, MULTIVECTOR_FETCHES_IN_FLIGHT)
        );
    }

    #[tokio::test]
    async fn fetch_in_chunks_keeps_at_most_prefetch_fetches_in_flight() {
        let prefetch = 3;
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let row_ids: Vec<u64> = (0..100).collect();
        let fetch = {
            let in_flight = in_flight.clone();
            let max_in_flight = max_in_flight.clone();
            move |chunk: Vec<u64>| {
                let in_flight = in_flight.clone();
                let max_in_flight = max_in_flight.clone();
                async move {
                    let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(now, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    Ok(float_batch(vec![0.0; chunk.len()]))
                }
            }
        };
        let batches: Vec<RecordBatch> = fetch_in_chunks(&row_ids, 7, prefetch, fetch)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(max_in_flight.load(Ordering::SeqCst), prefetch);
        assert_eq!(
            batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>(),
            [vec![7; 14], vec![2]].concat()
        );
        let fetched_ids: Vec<u64> = batches
            .iter()
            .flat_map(|b| b[ROW_ID].as_primitive::<UInt64Type>().values().to_vec())
            .collect();
        assert_eq!(fetched_ids, row_ids);
    }

    #[tokio::test]
    async fn fetch_in_chunks_rejects_a_short_fetch() {
        let fetch = |_chunk: Vec<u64>| async { Ok(float_batch(vec![0.0])) };
        let result: Result<Vec<RecordBatch>> =
            fetch_in_chunks(&[0, 1], 2, 1, fetch).try_collect().await;
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("(1 != 2)"), "{error}");
    }

    #[rstest::rstest]
    #[case::fewer_rows_than_slices(3, 8, vec![1, 1, 1])]
    #[case::even(16, 4, vec![4, 4, 4, 4])]
    #[case::uneven(10, 4, vec![3, 3, 3, 1])]
    #[case::one_slice(5, 1, vec![5])]
    #[case::zero_slices(5, 0, vec![5])]
    #[case::empty(0, 4, vec![])]
    fn slice_evenly_cuts_near_equal_slices(
        #[case] num_rows: usize,
        #[case] num_slices: usize,
        #[case] expected: Vec<usize>,
    ) {
        let values: Vec<f32> = (0..num_rows).map(|i| i as f32).collect();
        let slices: Vec<RecordBatch> =
            slice_evenly(float_batch(values.clone()), num_slices).collect();
        assert!(slices.len() <= num_slices.max(1));
        assert_eq!(
            slices.iter().map(|b| b.num_rows()).collect::<Vec<_>>(),
            expected
        );
        let sliced: Vec<f32> = slices
            .iter()
            .flat_map(|b| b["vec"].as_primitive::<Float32Type>().values().to_vec())
            .collect();
        assert_eq!(sliced, values);
    }

    /// A split reshuffles whole logical rows, so a multivector row found in an
    /// affected partition is re-assigned everywhere its vectors live. Its old
    /// entries must leave the unaffected partitions too, or the vectors it
    /// holds there are indexed twice. Partition F's centroid sits far outside
    /// the 64-neighbor window of partition 0's, so F stays unaffected while
    /// partition 0 splits, and the multivector rows' second vectors sit in F.
    #[tokio::test]
    async fn optimize_split_drops_reindexed_rows_old_entries_in_unaffected_partitions() {
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use arrow_array::RecordBatchIterator;
        use lance_index::optimize::OptimizeOptions;
        use lance_linalg::distance::MetricType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        const C0: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        // Cosine compares directions, so F is the direction opposite C0: the
        // farthest a centroid can be from it.
        const CF: [f32; 4] = [-1.0, 0.0, 0.0, 0.0];
        // At target size 8, 26 single-vector rows at C0 plus five rows holding
        // one vector at C0 and one at CF leave partition 0 just under the split
        // threshold of 32; every other partition gets 3 rows, over the join
        // floor of 2.
        const TARGET_PARTITION_SIZE: usize = 8;
        const C0_SINGLE_ROWS: usize = 26;
        const MULTIVECTOR_ROWS: usize = 5;
        const OTHER_PARTITION_ROWS: usize = 3;
        const APPENDED_ROWS: usize = 4;

        // Seventy-eight centroid directions at a fixed small angle from C0,
        // spread so each keeps its own rows, and all nearer to C0 than F's
        // opposite direction is: the split of partition 0 picks its 64
        // neighbors among them and leaves F (partition 79) unaffected.
        let golden = std::f32::consts::PI * (3.0f32.sqrt() - 1.0);
        let ring_angle = 0.5f32;
        let mut centers = vec![C0];
        centers.extend((0..78).map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 78.0;
            let r = (1.0 - y * y).sqrt();
            let phi = golden * i as f32;
            [
                ring_angle.cos(),
                ring_angle.sin() * r * phi.cos(),
                ring_angle.sin() * r * phi.sin(),
                ring_angle.sin() * y,
            ]
        }));
        centers.push(CF);

        let mut rows: Vec<Vec<[f32; 4]>> = (0..C0_SINGLE_ROWS).map(|_| vec![C0]).collect();
        rows.extend((0..MULTIVECTOR_ROWS).map(|_| vec![C0, CF]));
        let mut batches = vec![multivector_batch(&rows, 0)];
        for center in centers[1..].iter() {
            batches.push(multivector_batch(
                &vec![vec![*center]; OTHER_PARTITION_ROWS],
                0,
            ));
        }
        let schema = batches[0].schema();
        let reader =
            RecordBatchIterator::new(batches.into_iter().map(Ok).collect::<Vec<_>>(), schema);
        let mut dataset = crate::Dataset::write(reader, uri, None).await.unwrap();
        let values: Vec<f32> = centers.iter().flat_map(|center| center.to_vec()).collect();
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
        let mut ivf_params =
            IvfBuildParams::try_with_centroids(centers.len(), Arc::new(centroids)).unwrap();
        ivf_params.target_partition_size = Some(TARGET_PARTITION_SIZE);
        let params = VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf_params);
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        // The appended rows also put a vector in F, so F holds entries of
        // reshuffled rows from both the old index and the new data.
        let append = multivector_batch(&vec![vec![C0, CF]; APPENDED_ROWS], 0);
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![append])
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        let sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        assert!(
            ivf.num_partitions() > centers.len(),
            "the oversized partition 0 should have split, not joined: {} partitions, {sizes:?}",
            ivf.num_partitions()
        );
        let total_vectors = C0_SINGLE_ROWS
            + APPENDED_ROWS * 2
            + MULTIVECTOR_ROWS * 2
            + (centers.len() - 1) * OTHER_PARTITION_ROWS;
        assert_eq!(
            sizes.iter().sum::<usize>(),
            total_vectors,
            "every vector indexed once"
        );
    }

    #[test]
    fn join_window_follows_each_vector_of_a_multivector_row() {
        // A row found under joined partition 0 has a vector at 100, whose exact
        // surviving centroid (66) lies outside partition 0's 64-neighbor window
        // of centroids near 0; routed by its own window it goes to 66.
        let mut positions: Vec<f32> = (0..65).map(|i| i as f32 * 0.001).collect();
        positions.extend([100.0, 100.0]);
        let ivf = ivf_on_a_line(&positions);
        let removed: HashSet<usize> = [0, 65].into_iter().collect();
        let vector: ArrayRef = Arc::new(Float32Array::from(vec![100.0_f32]));
        let (window_ids, window_centroids) =
            window_for_vector(DistanceType::L2, &ivf, &vector, &removed).unwrap();
        assert_eq!(window_ids.value(0), 66);
        let room = vec![1; positions.len()];
        let (target, had_room) = choose_join_destination(
            DistanceType::L2,
            vector.as_primitive::<Float32Type>(),
            &window_ids,
            &window_centroids,
            &ivf,
            &removed,
            &room,
        )
        .unwrap();
        assert_eq!((target, had_room), (66, true));
        // Partition 0's own window would have kept it near 0.
        let c0 = ivf.centroid(0).unwrap();
        let (partition_window, _) =
            select_reassign_candidates_impl(DistanceType::L2, &ivf, 0, &c0, &removed).unwrap();
        assert!(!partition_window.values().contains(&66));
    }

    #[test]
    fn plan_partition_adjustment_joins_all_undersized_partitions_but_one() {
        // Four partitions of 66 rows at target 4096 fit in one survivor, and the
        // smallest ones go first.
        let (_, joins) = plan_partition_adjustment(&[66, 65, 66, 66], 4096);
        assert_eq!(joins, vec![0, 1, 2]);
        assert!(plan_partition_adjustment(&[66], 4096).1.is_empty());
    }

    #[tokio::test]
    async fn optimize_join_leaves_no_partition_above_the_split_threshold() {
        use crate::index::DatasetIndexExt;
        use lance_index::optimize::OptimizeOptions;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        // Twenty clusters of 24 rows: at target 100 every partition is under
        // the join threshold (25 rows), while all of them together (480 rows)
        // are above the split threshold (400 rows).
        let centers: Vec<f32> = (0..20).map(|i| i as f32 * 1000.0).collect();
        let clusters: Vec<(usize, f32)> = centers.iter().map(|&c| (24, c)).collect();
        let mut dataset = write_clusters(uri, &clusters).await;
        let params = ivf_flat_at_centers(&centers, Some(100));
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let mut dataset = append_cluster(dataset, 1, 0.0).await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        let sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        assert_eq!(sizes.iter().sum::<usize>(), 481, "all rows preserved");
        assert!(
            ivf.num_partitions() < 20,
            "some partitions were joined: {sizes:?}"
        );
        let max_size = *sizes.iter().max().unwrap();
        assert!(
            max_size <= 4 * 100,
            "a join must not create a partition above the split threshold, got {sizes:?}"
        );
    }

    /// `distinct` vectors, each repeated `repeats` times, at `center + i`.
    fn duplicate_batch(
        schema: &Arc<arrow_schema::Schema>,
        distinct: usize,
        repeats: usize,
        center: f32,
    ) -> RecordBatch {
        let mut values = Vec::with_capacity(distinct * repeats * 4);
        for i in 0..distinct {
            let p = center + i as f32;
            for _ in 0..repeats {
                values.extend_from_slice(&[p, p, p, p]);
            }
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 4).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
    }

    #[tokio::test]
    async fn optimize_splits_duplicate_heavy_partition_as_far_as_its_distinct_rows_allow() {
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        use crate::index::DatasetIndexExt;
        use arrow_array::RecordBatchIterator;
        use lance_index::optimize::OptimizeOptions;

        let tmp = tempfile::tempdir().unwrap();
        let uri = tmp.path().to_str().unwrap();
        // Five distinct vectors repeated 240 times each. At target 4 the
        // partition asks for a ceil(1210 / 4) = 303-way split, which is more
        // than 256 pieces and therefore trained hierarchically. The other
        // partition stays under the split threshold of 16 rows.
        let schema = cluster_schema();
        let batches = vec![
            Ok(duplicate_batch(&schema, 5, 240, 0.0)),
            Ok(duplicate_batch(&schema, 1, 10, 1000.0)),
        ];
        let reader = RecordBatchIterator::new(batches, schema.clone());
        let mut dataset = crate::Dataset::write(reader, uri, None).await.unwrap();
        // Fixed centroids: k-means seeded with two identical duplicate rows would
        // leave one partition empty, which is not what this test is about.
        let params = ivf_flat_at_centers(&[2.0, 1000.0], Some(4));
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let append = duplicate_batch(&schema, 1, 10, 0.0);
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![append])
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let optimized = open_single_segment(&dataset).await;
        let ivf = optimized.ivf_model();
        let mut sizes: Vec<usize> = (0..ivf.num_partitions())
            .map(|p| optimized.partition_size(p))
            .collect();
        // The five duplicate groups come apart, one partition each, even
        // though 303 pieces were asked for.
        sizes.sort_unstable();
        assert_eq!(sizes, vec![10, 240, 240, 240, 240, 250]);
        let found = nearest_first_components(&dataset, 3.0, 5).await;
        assert!(found.iter().all(|v| *v == 3.0), "{found:?}");
    }

    #[tokio::test]
    async fn take_partition_batches_preserves_partition_order_for_large_fixed_size_list() {
        let value_length = 1_073_741_824i32;
        let num_rows = 5usize;
        let row_ids = UInt64Array::from(vec![4_u64, 3, 2, 1, 0]);
        let part_ids = UInt32Array::from(vec![0_u32; num_rows]);
        let values = Arc::new(NullArray::new(num_rows * value_length as usize));
        let item_field = Arc::new(Field::new("item", DataType::Null, true));
        let codes = FixedSizeListArray::try_new(item_field, value_length, values, None).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![
                ROW_ID_FIELD.clone(),
                PART_ID_FIELD.clone(),
                Field::new(PQ_CODE_COLUMN, codes.data_type().clone(), true),
            ])),
            vec![Arc::new(row_ids), Arc::new(part_ids), Arc::new(codes)],
        )
        .unwrap();
        let reader = SingleBatchReader {
            batch,
            partition_id: 0,
        };

        let (batches, loss) = take_partition_batches(0, &[], Some(&reader)).await.unwrap();

        assert_eq!(loss, 0.0);
        assert_eq!(batches.len(), 1);
        assert!(batches[0].column_by_name(PART_ID_COLUMN).is_none());
        let row_ids = batches[0][ROW_ID].as_primitive::<UInt64Type>();
        assert_eq!(row_ids.values(), &[4, 3, 2, 1, 0]);
    }

    /// Synthetic partitions of `rows` PQ codes each, as the build stage hands them to the merge.
    fn synthetic_partition(partition_id: usize, rows: usize, code_width: i32) -> BuiltPartition {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            ROW_ID_FIELD.as_ref().clone(),
            arrow_schema::Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new("item", DataType::UInt8, true)),
                    code_width,
                ),
                true,
            ),
        ]));
        let ids = arrow_array::UInt64Array::from_iter_values(
            (0..rows as u64).map(|r| r + (partition_id * rows) as u64),
        );
        let bytes = arrow_array::UInt8Array::from_iter_values(
            (0..rows * code_width as usize).map(|b| (b as u64).wrapping_mul(2_654_435_761) as u8),
        );
        let codes = FixedSizeListArray::try_new_from_values(bytes, code_width).unwrap();
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(codes)]).unwrap();
        BuiltPartition {
            storage_batches: Some(vec![batch]),
            index_batch: RecordBatch::new_empty(FlatIndex::schema()),
            loss: 0.0,
            _shared_input_guard: None,
        }
    }

    /// Runs `merge_partitions` over synthetic PQ partitions whose "build" burns `build_ms` of CPU
    /// on the shared pool, `concurrency` at a time. Returns (wall, bytes of the storage file).
    async fn run_synthetic_merge(
        dir: &Path,
        num_partitions: usize,
        rows: usize,
        build_ms: u64,
        concurrency: usize,
        depth: usize,
        version: ConcreteFileVersion,
    ) -> (std::time::Duration, usize) {
        let code_width = 256;
        let centroids = FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from_iter_values((0..num_partitions * 4).map(|v| v as f32)),
            4,
        )
        .unwrap();
        let ivf = IvfModel::new(centroids, None);
        let store = Storage::local();
        let quantizer_field = arrow_schema::Field::new(
            PQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(arrow_schema::Field::new("item", DataType::UInt8, true)),
                code_width,
            ),
            true,
        );
        let layout = MergeLayout {
            quantization_type: QuantizationType::Product,
            identity_field: ROW_ID_FIELD.as_ref().clone(),
            storage_fields: vec![ROW_ID_FIELD.clone(), quantizer_field],
            index_schema: FlatIndex::schema().as_ref().try_into().unwrap(),
            sub_index_metadata_key: "flat",
            empty_partition_metadata: String::new(),
            index_type: "IVF_PQ".to_string(),
            quantizer_metadata: QuantizerMetadataWriter {
                extra_buffer: None,
                serialize: Box::new(|_| Ok("{}".to_string())),
            },
        };
        let target = MergeTarget {
            store: &store,
            index_dir: dir,
            format_version: version,
            distance_type: DistanceType::L2,
            transpose_codes: true,
            progress: Arc::new(NoopIndexBuildProgress),
            shuffle_loss: None,
            write_pipeline_depth: depth,
            non_colocated_writer_cache_bytes: None,
        };
        let stream: BuildStream = stream::iter(0..num_partitions)
            .map(move |partition_id| async move {
                lance_core::utils::tokio::spawn_cpu(move || -> Result<_> {
                    let start = std::time::Instant::now();
                    while start.elapsed() < std::time::Duration::from_millis(build_ms) {
                        std::hint::spin_loop();
                    }
                    Ok(Budgeted::untracked(PartitionBuildResult::built(
                        partition_id,
                        Some(synthetic_partition(partition_id, rows, code_width)),
                    )))
                })
                .await
            })
            .buffered(concurrency)
            .boxed();
        let start = std::time::Instant::now();
        let files = merge_partitions(&ivf, target, layout, stream)
            .await
            .unwrap();
        (start.elapsed(), files[0].size_bytes as usize)
    }

    /// Deferring the storage file's page writes in `merge_partitions` writes the same page data.
    /// Nine partitions of about 1 MB each are enough for a page to be emitted before the last one.
    #[rstest::rstest]
    #[case::v2_0(ConcreteFileVersion::V2_0)]
    #[case::v2_1(ConcreteFileVersion::V2_1)]
    #[case::v2_2(ConcreteFileVersion::V2_2)]
    #[case::v2_3(ConcreteFileVersion::V2_3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_merge_partitions_deferred_writes_match_inline(
        #[case] version: ConcreteFileVersion,
    ) {
        let mut outputs = Vec::new();
        // The first two runs are both depth 0: a control for nondeterministic output.
        for depth in [0_usize, 0, 1, 4, 100] {
            let dir = lance_core::utils::tempfile::TempStdDir::default();
            let path = Path::from_filesystem_path(dir.as_ref()).unwrap();
            run_synthetic_merge(&path, 9, 3_700, 0, 4, depth, version).await;
            let storage = std::fs::read(dir.as_ref().join(INDEX_AUXILIARY_FILE_NAME)).unwrap();
            let index = std::fs::read(dir.as_ref().join(INDEX_FILE_NAME)).unwrap();
            outputs.push((storage, index));
        }
        // The global buffers hold the schema metadata in a HashMap, so their byte order varies
        // from run to run even at depth 0. Compare everything else: the page data before the
        // first global buffer, and the column metadata, offsets and footer after the global
        // buffers (the 40-byte footer starts with `column_meta_start`, and its third field
        // locates the table of global buffer offsets).
        let comparable = |file: &[u8]| -> (Vec<u8>, usize) {
            let footer = &file[file.len() - 40..];
            let column_meta_start = u64::from_le_bytes(footer[..8].try_into().unwrap()) as usize;
            let global_offsets = u64::from_le_bytes(footer[16..24].try_into().unwrap()) as usize;
            let first_global =
                u64::from_le_bytes(file[global_offsets..global_offsets + 8].try_into().unwrap())
                    as usize;
            assert!(first_global <= column_meta_start && column_meta_start <= file.len());
            let mut bytes = file[..first_global].to_vec();
            bytes.extend_from_slice(&file[column_meta_start..]);
            (bytes, column_meta_start - first_global)
        };
        let (expected, expected_globals_len) = comparable(&outputs[0].0);
        assert!(
            expected.len() > 1_000,
            "page data should hold the written codes"
        );
        for (i, output) in outputs.iter().enumerate().skip(1) {
            let depth = [0_usize, 0, 1, 4, 100][i];
            let (actual, globals_len) = comparable(&output.0);
            let first_diff = actual.iter().zip(&expected).position(|(a, b)| a != b);
            assert!(
                actual == expected && globals_len == expected_globals_len,
                "storage file differs at depth {depth} outside the global buffers: lengths {} vs {}, first difference {first_diff:?}",
                actual.len(),
                expected.len()
            );
            // The index file only carries empty partitions here, so just check its size.
            assert_eq!(
                output.1.len(),
                outputs[0].1.len(),
                "index file length differs at depth {depth}"
            );
        }
    }

    /// Benchmark, not a test: `cargo test -p lance --release --lib synthetic_merge -- --ignored
    /// --nocapture`. Depth only changes timing, so every depth must write the same bytes.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore]
    #[allow(clippy::print_stderr)]
    async fn bench_synthetic_merge_write_pipeline() {
        let partitions = 1024;
        let rows = 3_700;
        let pool = get_num_compute_intensive_cpus();
        for version in [
            ConcreteFileVersion::V2_0,
            ConcreteFileVersion::V2_1,
            ConcreteFileVersion::V2_2,
            ConcreteFileVersion::V2_3,
        ] {
            for (build_ms, concurrency) in [(0_u64, 1_usize), (5, pool), (20, pool)] {
                let mut sizes = Vec::new();
                for depth in [0_usize, 1, 4, 8] {
                    let mut walls = Vec::new();
                    for _ in 0..3 {
                        let dir = lance_core::utils::tempfile::TempStdDir::default();
                        let path = Path::from_filesystem_path(dir.as_ref()).unwrap();
                        let (wall, size) = run_synthetic_merge(
                            &path,
                            partitions,
                            rows,
                            build_ms,
                            concurrency,
                            depth,
                            version,
                        )
                        .await;
                        walls.push(wall.as_secs_f64());
                        sizes.push(size);
                    }
                    walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    eprintln!(
                        "{version} build_ms={build_ms} conc={concurrency} depth={depth}: median {:.2}s (min {:.2}, max {:.2})",
                        walls[1], walls[0], walls[2]
                    );
                }
                assert!(
                    sizes.windows(2).all(|w| w[0] == w[1]),
                    "sizes differ: {sizes:?}"
                );
            }
        }
    }

    #[test]
    fn test_effective_memory_limit_and_fresh_partition_limits() {
        use lance_index::vector::v3::shuffler::memory::parse_meminfo_total_bytes;

        assert_eq!(
            parse_meminfo_total_bytes("MemTotal:       65536000 kB\nMemFree: 1000 kB\n"),
            Some(65_536_000 * 1024)
        );
        assert_eq!(parse_meminfo_total_bytes("MemFree: 1000 kB\n"), None);
        assert_eq!(
            effective_memory_limit_bytes_from(Some(512), Some(1024)),
            Some(512)
        );
        assert_eq!(
            effective_memory_limit_bytes_from(Some(2048), Some(1024)),
            Some(1024)
        );
        assert_eq!(
            effective_memory_limit_bytes_from(None, Some(1024)),
            Some(1024)
        );
        assert_eq!(effective_memory_limit_bytes_from(None, None), None);

        // Constrained (< 2 GiB) scales window/budget and pins concurrency to 1.
        let lim_384 = FreshPartitionBuildLimits::for_memory_limit(Some(384 * 1024 * 1024));
        assert_eq!(lim_384.window_bytes, 12 * 1024 * 1024);
        assert_eq!(lim_384.decoded_budget_bytes, 24 * 1024 * 1024);
        assert_eq!(lim_384.window_concurrency, 1);
        assert_eq!(lim_384.partition_concurrency, 1);
        assert_eq!(lim_384.max_entries, PARTITION_BUILD_ENTRIES_PER_WORKER);

        // Exact 2 GiB and uncapped keep defaults.
        let cpus = get_num_compute_intensive_cpus().max(1);
        let lim_2g = FreshPartitionBuildLimits::for_memory_limit(Some(2 * 1024 * 1024 * 1024));
        assert_eq!(lim_2g.window_bytes, DEFAULT_PARTITION_WINDOW_BYTES);
        assert_eq!(lim_2g.decoded_budget_bytes, PARTITION_BUILD_BUDGET_BYTES);
        assert_eq!(lim_2g.window_concurrency, cpus);
        assert_eq!(lim_2g.partition_concurrency, cpus);
    }

    #[tokio::test]
    async fn fresh_partition_build_concurrency_one_oversized_and_error_recovery() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        struct FaultyOversizedReader {
            batches: Vec<RecordBatch>,
            fail_once: Arc<AtomicBool>,
        }

        #[lance_derive::async_trait]
        impl ShuffleReader for FaultyOversizedReader {
            async fn read_partition(
                &self,
                partition_id: usize,
            ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
                let batch = self.batches[partition_id].clone();
                Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                    batch.schema(),
                    stream::iter([Ok(batch)]),
                ))))
            }

            fn plan_partition_window(
                &self,
                start_partition_id: usize,
                max_decoded_bytes: usize,
            ) -> Result<lance_index::vector::v3::shuffler::ShufflePartitionWindowPlan> {
                // Partition 0+1 fit in window 1 (2 bytes); partition 2 is an oversized
                // singleton exceeding decoded_budget_bytes; partition 3 is window 3.
                let (end, est) = match start_partition_id {
                    0 => (2.min(self.batches.len()), max_decoded_bytes.min(2)),
                    2 => (3, max_decoded_bytes * 4),
                    p => (p + 1, 1),
                };
                Ok(
                    lance_index::vector::v3::shuffler::ShufflePartitionWindowPlan {
                        partition_range: start_partition_id..end,
                        estimated_decoded_bytes: est,
                    },
                )
            }

            async fn read_partition_window(
                &self,
                start_partition_id: usize,
                max_decoded_bytes: usize,
            ) -> Result<lance_index::vector::v3::shuffler::ShufflePartitionWindow> {
                if start_partition_id == 2 && self.fail_once.swap(false, Ordering::SeqCst) {
                    return Err(Error::io("injected transient read failure".to_string()));
                }
                let plan = self.plan_partition_window(start_partition_id, max_decoded_bytes)?;
                let mut partitions = Vec::new();
                for pid in plan.partition_range.clone() {
                    partitions.push(lance_index::vector::v3::shuffler::ShufflePartition {
                        partition_id: pid,
                        data: self.read_partition(pid).await?,
                    });
                }
                Ok(lance_index::vector::v3::shuffler::ShufflePartitionWindow {
                    partition_range: plan.partition_range,
                    partitions,
                    materialized_decoded_bytes: Some(plan.estimated_decoded_bytes),
                })
            }

            fn partition_size(&self, partition_id: usize) -> Result<usize> {
                Ok(self.batches[partition_id].num_rows())
            }

            fn total_loss(&self) -> Option<f64> {
                Some(0.0)
            }
        }

        let num_partitions = 4;
        let fail_once = Arc::new(AtomicBool::new(true));
        let reader = Arc::new(FaultyOversizedReader {
            batches: (0..num_partitions).map(flat_partition_batch).collect(),
            fail_once: fail_once.clone(),
        });
        let limits = FreshPartitionBuildLimits {
            window_bytes: 2,
            decoded_budget_bytes: 2,
            window_concurrency: 1,
            partition_concurrency: 1,
            max_entries: PARTITION_BUILD_ENTRIES_PER_WORKER,
        };
        let make_builder = || {
            pipeline::build_partition_fn::<FlatIndex, FlatQuantizer>(
                DistanceType::L2,
                FlatQuantizer::new(2, DistanceType::L2),
                (),
                "vector".to_string(),
                None,
                None,
            )
        };

        // First attempt hits injected read error on the oversized singleton window without hanging.
        let mut first_stream = build_fresh_partitions_windowed(
            reader.clone(),
            num_partitions,
            make_builder(),
            limits,
            None,
        )
        .unwrap();
        let err = tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(res) = first_stream.try_next().await? {
                let _ = res;
            }
            Ok::<_, Error>(())
        })
        .await
        .expect("erroring concurrency=1 stream must not deadlock")
        .unwrap_err();
        assert!(err.to_string().contains("injected transient read failure"));
        drop(first_stream);

        // Retry completes all windows (including the oversized singleton) and preserves every row id.
        let mut retry_stream =
            build_fresh_partitions_windowed(reader, num_partitions, make_builder(), limits, None)
                .unwrap();
        let row_ids = tokio::time::timeout(Duration::from_secs(5), async {
            let mut ordered = OrderedPartitionResults::new(num_partitions);
            let mut seen_row_ids = Vec::new();
            while let Some(result) = retry_stream.try_next().await.unwrap() {
                ordered.push(result.value.partition_id, result).unwrap();
                while let Some((_pid, result)) = ordered.pop_next() {
                    let PartitionBuildPayload::Built(Some(built)) = result.value.payload else {
                        panic!("expected Built(Some) partition payload");
                    };
                    for batch in built.storage_batches.unwrap() {
                        let col = batch[ROW_ID].as_primitive::<UInt64Type>();
                        seen_row_ids.extend(col.values().iter().copied());
                    }
                }
            }
            ordered.finish().unwrap();
            seen_row_ids
        })
        .await
        .expect("concurrency=1 windowed merge with oversized singleton must not deadlock");
        assert_eq!(row_ids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_fresh_partition_build_limits_for_limit() {
        const MIB: usize = 1024 * 1024;
        const GIB_U64: u64 = 1024 * 1024 * 1024;

        // Constrained 384 MiB cgroup: HNSW gets tighter 1/64 window & 1/32 budget,
        // non-HNSW gets 1/32 window & 1/16 budget; both serialize window & partition concurrency.
        let hnsw_384m = fresh_partition_build_limits_for_limit(Some(384 * MIB as u64), true, 16);
        assert_eq!(hnsw_384m.window_bytes, 6 * MIB);
        assert_eq!(hnsw_384m.decoded_budget_bytes, 12 * MIB);
        assert_eq!(hnsw_384m.window_concurrency, 1);
        assert_eq!(hnsw_384m.partition_concurrency, 1);
        assert_eq!(hnsw_384m.max_entries, PARTITION_BUILD_ENTRIES_PER_WORKER);

        let pq_384m = fresh_partition_build_limits_for_limit(Some(384 * MIB as u64), false, 16);
        assert_eq!(pq_384m.window_bytes, 12 * MIB);
        assert_eq!(pq_384m.decoded_budget_bytes, 24 * MIB);
        assert_eq!(pq_384m.window_concurrency, 1);
        assert_eq!(pq_384m.partition_concurrency, 1);
        assert_eq!(pq_384m.max_entries, PARTITION_BUILD_ENTRIES_PER_WORKER);

        // Very small cgroup clamps to minimum floors.
        let tiny_hnsw = fresh_partition_build_limits_for_limit(Some(32 * MIB as u64), true, 16);
        assert_eq!(
            tiny_hnsw.window_bytes,
            MIN_CONSTRAINED_PARTITION_WINDOW_BYTES
        );
        assert_eq!(
            tiny_hnsw.decoded_budget_bytes,
            MIN_CONSTRAINED_PARTITION_BUILD_BUDGET_BYTES
        );

        // Unconstrained (>= 2 GiB) or no cgroup: HNSW scales budget with limit up to defaults
        // and caps outer partition concurrency at MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY.
        let hnsw_2g = fresh_partition_build_limits_for_limit(Some(2 * GIB_U64), true, 96);
        assert_eq!(hnsw_2g.window_bytes, 128 * MIB);
        assert_eq!(hnsw_2g.decoded_budget_bytes, 256 * MIB);
        assert_eq!(
            hnsw_2g.window_concurrency,
            MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY
        );
        assert_eq!(
            hnsw_2g.partition_concurrency,
            MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY
        );
        assert_eq!(
            hnsw_2g.max_entries,
            MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY * PARTITION_BUILD_ENTRIES_PER_WORKER
        );

        let hnsw_uncapped_1cpu = fresh_partition_build_limits_for_limit(None, true, 1);
        assert_eq!(
            hnsw_uncapped_1cpu.window_bytes,
            DEFAULT_PARTITION_WINDOW_BYTES
        );
        assert_eq!(
            hnsw_uncapped_1cpu.decoded_budget_bytes,
            PARTITION_BUILD_BUDGET_BYTES
        );
        assert_eq!(hnsw_uncapped_1cpu.window_concurrency, 1);
        assert_eq!(hnsw_uncapped_1cpu.partition_concurrency, 1);

        let hnsw_uncapped_0cpu = fresh_partition_build_limits_for_limit(None, true, 0);
        assert_eq!(hnsw_uncapped_0cpu.window_concurrency, 1);
        assert_eq!(hnsw_uncapped_0cpu.partition_concurrency, 1);

        // Non-HNSW unconstrained preserves full host concurrency and default budgets.
        let pq_uncapped = fresh_partition_build_limits_for_limit(None, false, 16);
        assert_eq!(pq_uncapped.window_bytes, DEFAULT_PARTITION_WINDOW_BYTES);
        assert_eq!(
            pq_uncapped.decoded_budget_bytes,
            PARTITION_BUILD_BUDGET_BYTES
        );
        assert_eq!(pq_uncapped.window_concurrency, 16);
        assert_eq!(pq_uncapped.partition_concurrency, 16);
        assert_eq!(
            pq_uncapped.max_entries,
            16 * PARTITION_BUILD_ENTRIES_PER_WORKER
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_fresh_partition_build_respects_explicit_concurrency_limits() {
        let num_partitions = 6;
        let windows_read = Arc::new(AtomicUsize::new(0));
        let first_window_gate = Arc::new(Notify::new());
        let reader = Arc::new(WindowedBatchReader {
            batches: (0..num_partitions).map(flat_partition_batch).collect(),
            windows_read: windows_read.clone(),
            first_window_gate: first_window_gate.clone(),
        });

        let active_builds = Arc::new(AtomicUsize::new(0));
        let peak_builds = Arc::new(AtomicUsize::new(0));
        let active_builds_cb = active_builds.clone();
        let peak_builds_cb = peak_builds.clone();
        let inner = pipeline::build_partition_fn::<FlatIndex, FlatQuantizer>(
            DistanceType::L2,
            FlatQuantizer::new(2, DistanceType::L2),
            (),
            "vector".to_string(),
            None,
            None,
        );
        let build_partition: BuildPartitionFn =
            Arc::new(move |partition_id, batches, loss, old_graphs| {
                let in_flight = active_builds_cb.fetch_add(1, Ordering::SeqCst) + 1;
                peak_builds_cb.fetch_max(in_flight, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(5));
                let result = inner(partition_id, batches, loss, old_graphs);
                active_builds_cb.fetch_sub(1, Ordering::SeqCst);
                result
            });

        // Even with compute concurrency > 1 and a generous byte budget, explicit
        // `window_concurrency: 1` and `partition_concurrency: 1` must serialize
        // window reads and partition builds.
        with_compute_concurrency(NonZeroUsize::new(4).unwrap(), async {
            let mut build_stream = build_fresh_partitions_windowed(
                reader,
                num_partitions,
                build_partition,
                FreshPartitionBuildLimits {
                    window_bytes: 2,
                    decoded_budget_bytes: num_partitions * 2,
                    window_concurrency: 1,
                    partition_concurrency: 1,
                    max_entries: 2,
                },
                None,
            )
            .unwrap();

            assert!(futures::poll!(build_stream.try_next()).is_pending());
            assert_eq!(settled_windows_read(&windows_read).await, 1);
            assert!(futures::poll!(build_stream.try_next()).is_pending());
            assert_eq!(settled_windows_read(&windows_read).await, 1);
            first_window_gate.notify_one();

            let mut ordered = OrderedPartitionResults::new(num_partitions);
            let mut ids = Vec::with_capacity(num_partitions);
            while let Some(result) = build_stream.try_next().await.unwrap() {
                ordered.push(result.value.partition_id, result).unwrap();
                while let Some((partition_id, _)) = ordered.pop_next() {
                    ids.push(partition_id);
                }
            }
            ordered.finish().unwrap();
            assert_eq!(ids, (0..num_partitions).collect::<Vec<_>>());
            assert_eq!(windows_read.load(Ordering::Relaxed), 3);
            assert_eq!(peak_builds.load(Ordering::SeqCst), 1);
        })
        .await;
    }

    #[tokio::test]
    async fn test_fetch_selected_vectors_stream_prunes_fragments_and_preserves_order() {
        use arrow_array::RecordBatchIterator;
        use arrow_schema::Schema as ArrowSchema;
        use lance_core::utils::tempfile::TempStrDir;

        let dir = TempStrDir::default();
        let dim = 4usize;
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        )]));
        let make_frag_batch = |frag_seed: u32, rows: usize| {
            let mut vals = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                let tag = (frag_seed * 10_000 + r as u32) as f32;
                vals.extend_from_slice(&[tag, tag + 1.0, tag + 2.0, tag + 3.0]);
            }
            let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32)
                .unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
        };

        // Write 5 separate fragments with default non-stable row IDs:
        // - Frag 0, 1: 300 rows each (dense >= 1/64 selectivity, > 64 runs -> coalesced Scan)
        // - Frag 2: 300 rows (3 sparse rows -> Take)
        // - Frag 3: 5000 rows (70 scattered rows, selectivity 1.4% < 1/64 -> coalesced Take)
        // - Frag 4: 300 rows (untouched -> never read)
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(make_frag_batch(0, 300))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        for (frag, rows) in [(1u32, 300usize), (2, 300), (3, 5000), (4, 300)] {
            dataset
                .append(
                    RecordBatchIterator::new([Ok(make_frag_batch(frag, rows))], schema.clone()),
                    None,
                )
                .await
                .unwrap();
        }
        assert!(!dataset.manifest.uses_stable_row_ids());

        // Frag 0 & 1: dense (> FRAGMENT_SCAN_RUN_THRESHOLD runs AND >= 1/64 selectivity)
        // Frag 2: sparse (3 rows -> Take)
        // Frag 3: scattered (> 64 runs) but low selectivity (70/5000 = 1.4% < 1/64 -> Take)
        // Frag 4: untouched (0 rows)
        // Frag 99: nonexistent fragment -> skipped cleanly
        let mut selected = RoaringTreemap::new();
        for off in (0..300u64).step_by(2) {
            selected.insert(off);
            selected.insert((1u64 << 32) | off);
        }
        for off in [5u64, 50, 250] {
            selected.insert((2u64 << 32) | off);
        }
        for k in 0..70u64 {
            selected.insert((3u64 << 32) | (k * 70));
        }
        selected.insert((99u64 << 32) | 1);

        let expected: Vec<u64> = selected.iter().filter(|id| (*id >> 32) < 99).collect();

        for address_domain in [false, true] {
            let mut stream =
                fetch_selected_vectors_stream(&dataset, "vec", &selected, 64, 2, address_domain)
                    .await
                    .unwrap();
            let mut got_ids = Vec::new();
            while let Some(batch) = stream.try_next().await.unwrap() {
                let ids = batch
                    .column_by_name(ROW_ID)
                    .unwrap()
                    .as_primitive::<UInt64Type>();
                let vecs = batch
                    .column_by_name("vec")
                    .unwrap()
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<Float32Type>();
                for (i, &id) in ids.values().iter().enumerate() {
                    let frag = (id >> 32) as u32;
                    let off = id as u32;
                    let expected_tag = (frag * 10_000 + off) as f32;
                    assert_eq!(vecs.value(i * dim), expected_tag);
                    got_ids.push(id);
                }
            }
            assert_eq!(got_ids, expected, "address_domain={address_domain}");
        }
    }

    #[test]
    fn test_take_address_chunks_bounds_batch_size_and_preserves_order() {
        let mut f0 = RoaringBitmap::new();
        f0.insert_range(0..10);
        let mut f2 = RoaringBitmap::new();
        f2.insert_range(100..107);
        let chunks: Vec<Vec<u64>> = TakeAddressChunks::new(vec![(0, f0), (2, f2)], 4).collect();
        assert!(chunks.iter().all(|c| !c.is_empty() && c.len() <= 4));
        assert_eq!(
            chunks.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![4, 4, 4, 4, 1]
        );
        let flat: Vec<u64> = chunks.into_iter().flatten().collect();
        let expected: Vec<u64> = (0..10u64)
            .chain((100..107u64).map(|o| (2u64 << 32) | o))
            .collect();
        assert_eq!(flat, expected);

        let mut tm = RoaringTreemap::new();
        for &id in &expected {
            tm.insert(id);
        }
        let tm_chunks: Vec<Vec<u64>> = RoaringTreemapChunks::new(tm, 4).collect();
        assert!(tm_chunks.iter().all(|c| !c.is_empty() && c.len() <= 4));
        assert_eq!(
            tm_chunks.into_iter().flatten().collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn test_should_use_constrained_build_runtime_policy() {
        let two_gib = 2 * 1024 * 1024 * 1024;
        assert!(should_use_constrained_build_runtime_for(
            Some(1536 * 1024 * 1024),
            32,
            false
        ));
        assert!(should_use_constrained_build_runtime_for(
            Some(two_gib),
            4,
            false
        ));
        // Ample-RAM (> 2 GiB) and uncapped hosts never use the constrained runtime.
        assert!(!should_use_constrained_build_runtime_for(
            Some(two_gib + 1),
            32,
            false
        ));
        assert!(!should_use_constrained_build_runtime_for(None, 32, false));
        // Already small-CPU (<= 2) or re-entrant calls skip double-spawning.
        assert!(!should_use_constrained_build_runtime_for(
            Some(two_gib),
            2,
            false
        ));
        assert!(!should_use_constrained_build_runtime_for(
            Some(two_gib),
            32,
            true
        ));
    }

    #[tokio::test]
    async fn test_run_on_constrained_build_runtime_scopes_and_aborts_on_drop() {
        assert!(!is_in_constrained_build_runtime());
        // Outside the constrained runtime, `run_cpu_bounded(true, ..)` must
        // still offload to `spawn_cpu` so caller async threads are never blocked.
        let caller_tid = std::thread::current().id();
        let outside_tid = run_cpu_bounded(true, move || Ok(std::thread::current().id()))
            .await
            .unwrap();
        assert_ne!(outside_tid, caller_tid);

        let (inside, thread_name, inline_thread_name) = run_on_constrained_build_runtime(async {
            let name = std::thread::current().name().unwrap_or_default().to_owned();
            let inline_name = run_cpu_bounded(true, || {
                Ok(std::thread::current().name().unwrap_or_default().to_owned())
            })
            .await
            .unwrap();
            (is_in_constrained_build_runtime(), name, inline_name)
        })
        .await
        .unwrap();
        assert!(inside);
        assert!(
            thread_name.starts_with("lance-ivf-constrained"),
            "unexpected worker thread name: {thread_name}"
        );
        assert!(
            inline_thread_name.starts_with("lance-ivf-constrained"),
            "expected inline run_cpu_bounded on constrained worker, got: {inline_thread_name}"
        );
        assert!(!is_in_constrained_build_runtime());

        // Dropping the outer future must abort the spawned task on the constrained runtime.
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
        struct NotifyOnDrop(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }
        let mut fut = Box::pin(run_on_constrained_build_runtime(async move {
            let _guard = NotifyOnDrop(Some(dropped_tx));
            let _ = started_tx.send(());
            std::future::pending::<()>().await;
        }));
        tokio::select! {
            _ = &mut fut => panic!("pending task should not complete"),
            _ = started_rx => {}
        }
        drop(fut);
        tokio::time::timeout(std::time::Duration::from_secs(5), dropped_rx)
            .await
            .expect("aborted constrained-runtime task should drop promptly")
            .expect("drop notifier should fire");
    }

    #[tokio::test]
    async fn test_run_on_constrained_build_runtime_preserves_compute_concurrency() {
        use lance_core::utils::tokio::{
            get_global_num_compute_intensive_cpus, limit_compute_concurrency,
            with_compute_concurrency,
        };
        use std::num::NonZeroUsize;

        let global = get_global_num_compute_intensive_cpus();
        let unscoped =
            run_on_constrained_build_runtime(async { limit_compute_concurrency(usize::MAX) })
                .await
                .unwrap();
        assert_eq!(unscoped, usize::MAX);

        let equal_to_global = with_compute_concurrency(
            NonZeroUsize::new(global).unwrap(),
            run_on_constrained_build_runtime(async { limit_compute_concurrency(usize::MAX) }),
        )
        .await
        .unwrap();
        assert_eq!(equal_to_global, global);

        let above_global = with_compute_concurrency(
            NonZeroUsize::new(global.saturating_add(4)).unwrap(),
            run_on_constrained_build_runtime(async { limit_compute_concurrency(usize::MAX) }),
        )
        .await
        .unwrap();
        assert_eq!(above_global, global.saturating_add(4));

        let below_global = with_compute_concurrency(
            NonZeroUsize::new(1).unwrap(),
            run_on_constrained_build_runtime(async { limit_compute_concurrency(usize::MAX) }),
        )
        .await
        .unwrap();
        assert_eq!(below_global, 1);
    }
}
