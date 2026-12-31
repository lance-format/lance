// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! IVF - Inverted File index.

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::scalar::RowAddrTranslator;
use std::marker::PhantomData;
use std::{
    any::Any,
    borrow::Cow,
    collections::BinaryHeap,
    ops::Range,
    sync::{
        Arc, LazyLock, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crate::index::frag_reuse::ResolvedRemapping;
use crate::index::vector::{
    IndexFileVersion, builder::index_type_string, open_timings::OpenReadTimings,
};
use crate::index::{PreFilter, vector::VectorIndex};
use arrow::compute::concat_batches;
use arrow_arith::numeric::sub;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::prelude::stream::{self, TryStreamExt};
use futures::stream::FuturesUnordered;
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::cache::{
    CacheCodec, CacheCodecImpl, CacheEntryOwner, CacheEntryReader, CacheEntryWriter, CacheKey,
    CacheKeySchema, CacheLoadOrigin, CacheTier, KeyBuilder, LanceCache, WeakLanceCache,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::request_planner::{RequestPlanner, RequestPlannerConfig};
use lance_core::utils::tokio::{
    get_global_num_compute_intensive_cpus, get_num_compute_intensive_cpus, spawn_cpu,
};
use lance_core::utils::tracing::{IO_TYPE_LOAD_VECTOR_PART, TRACE_IO_EVENTS};
use lance_core::{Error, ROW_ID, Result};
use lance_derive::async_trait;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::LanceEncodingsIo;
use lance_file::reader::{CachedFileMetadata, FileReader, FileReaderOptions, ReaderProjection};
use lance_index::cache_pb::IvfStateHeader;
use lance_index::metrics::{
    IndexTimer, IndexTiming, LocalMetricsCollector, MetricsCollector, get_cached, get_or_load,
    get_reserved, is_resident, reserve_index_load, unless_resident,
};
use lance_index::prefilter::NoFilter;
use lance_index::vector::VectorIndexCacheEntry;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::ex_dot::{blocked_ex_code_bytes, padded_query_len};
use lance_index::vector::bq::partition_codes::{PartitionCodes, PartitionCodesKey};
use lance_index::vector::bq::planes::{EntryColumns, PlaneBatch, plane_entry_columns};
use lance_index::vector::bq::rabit_ex_bits;
use lance_index::vector::bq::scan_stats;
use lance_index::vector::bq::storage::{RabitQueryEstimator, SEGMENT_NUM_CODES};
use lance_index::vector::flat::index::{FlatBinQuantizer, FlatIndex, FlatMetadata, FlatQuantizer};
use lance_index::vector::graph::{OrderedFloat, OrderedNode};
use lance_index::vector::hnsw::HNSW;
use lance_index::vector::ivf::storage::IvfModel;
use lance_index::vector::pq::{ProductQuantizer, storage::ProductQuantizationMetadata};
use lance_index::vector::quantizer::{
    QuantizationType, Quantizer, QuantizerMetadata, QuantizerStorage,
};
use lance_index::vector::sq::{ScalarQuantizer, storage::ScalarQuantizationMetadata};
use lance_index::vector::storage::{
    DistCalculator, DistanceCalculatorOptions, IndexFileKey, OriginLatencyClass, QueryResidual,
    QueryScratch, QueryScratchCapacity, QueryScratchPool, RABIT_PARTITION_PLANES,
    RabitRawQueryContext, ResidentAttach, ResidentColumns, ResidentColumnsSetting,
    ResidentStoreSize, STORAGE_METADATA_KEY, VectorStore, entry_columns_setting,
    origin_latency_setting, resident_columns_setting, resident_lifetime_setting,
    resident_store_fits, sequential_plane_loads, shares_resident_store,
};
use lance_index::vector::v3::subindex::SubIndexType;
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, Index, IndexType, pb,
    vector::{
        ApproxMode, DISTANCE_TYPE_KEY, PartitionRowDistances, PartitionSearchControl,
        PartitionSearchResult, PreparedPartitionRows, PreparedPartitionSearchHandle, Query,
        VECTOR_RESULT_SCHEMA, ivf::storage::IVF_METADATA_KEY, quantizer::Quantization,
        storage::IvfQuantizationStorage, v3::subindex::IvfSubIndex,
    },
};
use lance_index::{INDEX_METADATA_SCHEMA_KEY, IndexMetadata};
use lance_io::local::to_local_path;
use lance_io::read_budget::Reservation;
use lance_io::scheduler::{FileScheduler, IoStats, ScanStats, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::utils::CachedFileSize;
use lance_io::{ReadBatchParams, scheduler::ScanScheduler, storage::Storage, traits::Reader};
use lance_linalg::distance::DistanceType;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use prost::Message;
use roaring::RoaringBitmap;
use std::time::Instant;
use tracing::{info, instrument};
use uuid::Uuid;

use super::search_memory::{
    ADMITTED_PLANE_0, ADMITTED_PLANE_1, ADMITTED_WHOLE, PartitionInputs, PartitionLoadMode,
    PartitionLoadPlan, PartitionReservation, partition_memory, search_memory,
    with_partition_holder, with_partition_memory,
};
use super::{IvfIndexPartitionStatistics, IvfIndexStatistics, maybe_centroids_for_stats};

mod partition_bytes;
mod partition_search;
mod resident_layout;
#[cfg(test)]
use partition_search::balanced_query_ranges;
mod pq_cache;
mod rabit_direct;
pub mod rabit_scan;
mod request_planning;

use pq_cache::{PqPartitionData, PqPartitionKey};

use partition_search::{
    BatchPartition, NativeRabitScan, PartitionSearchRequest, PartitionSearchSource,
    PreparedPartition,
};
pub(crate) use rabit_scan::RabitIndex;
use rabit_scan::{RabitCacheLayout, RabitScan, RabitScanFactory};

/// Per-segment lazy query preparation shared across all probed partitions of a
/// single `IVF_RQ` quantized-refinement query.
///
/// Bound to one physical index segment and its post-`normalize_query_for_index`
/// query vector. Initialized on the first cache miss so cache-hit queries do
/// zero rotation or distance-table work, while cache-miss queries prepare the
/// partition-independent `RabitRawQueryContext` once instead of `2 * nprobes`
/// times.
pub(crate) struct PreparedRqQuantizedQuery {
    raw_query_context: OnceLock<Option<Arc<RabitRawQueryContext>>>,
}

/// Fixed-slot per-load cache backend holding up to 2 already-accounted
/// RaBitQ planes. Populated exclusively through `LanceCache::insert_with_key`
/// so canonical key construction and entry-size accounting stay single-sourced
/// in `lance-core`.
#[derive(Debug, Default)]
pub(super) struct PinnedPlanesBackend {
    entries: std::sync::RwLock<
        [Option<(
            lance_core::cache::InternalCacheKey,
            lance_core::cache::CacheEntry,
            usize,
        )>; 2],
    >,
}

impl PinnedPlanesBackend {
    fn lookup(
        &self,
        key: &lance_core::cache::InternalCacheKey,
    ) -> Option<lance_core::cache::CacheEntry> {
        let slots = self.entries.read().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .flatten()
            .find(|(k, _, _)| k == key)
            .map(|(_, v, _)| v.clone())
    }
}

#[async_trait]
impl lance_core::cache::CacheBackend for PinnedPlanesBackend {
    fn get_immediate(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) -> lance_core::cache::ImmediateCacheRead {
        lance_core::cache::ImmediateCacheRead::Ready(self.lookup(key))
    }

    fn plane_admission_gated(&self) -> bool {
        false
    }

    async fn get_resident(
        &self,
        key: &lance_core::cache::InternalCacheKey,
    ) -> Option<lance_core::cache::CacheEntry> {
        self.lookup(key)
    }

    async fn get(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) -> Option<lance_core::cache::CacheEntry> {
        self.lookup(key)
    }

    async fn insert(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        entry: lance_core::cache::CacheEntry,
        size_bytes: usize,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) {
        let mut slots = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = slots.iter_mut().flatten().find(|(k, _, _)| k == key) {
            existing.1 = entry;
            existing.2 = size_bytes;
            return;
        }
        if let Some(slot) = slots.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((*key, entry, size_bytes));
        } else {
            debug_assert!(false, "PinnedPlanesBackend holds at most 2 planes");
        }
    }

    async fn get_or_insert<'a>(
        &self,
        key: &lance_core::cache::InternalCacheKey,
        loader: lance_core::cache::CacheLoader<'a>,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) -> Result<(lance_core::cache::CacheEntry, bool)> {
        if let Some(existing) = self.lookup(key) {
            return Ok((existing, true));
        }
        let (entry, _size_bytes) = loader.await?;
        Ok((entry, false))
    }

    async fn clear(&self) {}

    async fn num_entries(&self) -> usize {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .flatten()
            .count()
    }

    async fn size_bytes(&self) -> usize {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .flatten()
            .map(|(_, _, sz)| *sz)
            .sum()
    }
}

pub(super) async fn pinned_plane_cache_from_entries<K, V>(
    entries: impl IntoIterator<Item = (K, Arc<V>)>,
) -> LanceCache
where
    K: CacheKey<ValueType = V>,
    V: DeepSizeOf + Send + Sync + 'static,
{
    let cache = LanceCache::with_backend(Arc::new(PinnedPlanesBackend::default()));
    for (cache_key, value) in entries {
        cache.insert_with_key(&cache_key, value).await;
    }
    cache
}

impl PreparedRqQuantizedQuery {
    pub(crate) fn new() -> Self {
        Self {
            raw_query_context: OnceLock::new(),
        }
    }

    fn get_or_init(
        &self,
        index: &RabitIndex,
        query: &ArrayRef,
    ) -> Result<Option<Arc<RabitRawQueryContext>>> {
        if let Some(cached) = self.raw_query_context.get() {
            return Ok(cached.clone());
        }
        let prepared = index.prepare_rq_raw_query_context(query)?;
        Ok(self.raw_query_context.get_or_init(|| prepared).clone())
    }
}

pub(crate) type RabitSearchCacheCell = Arc<Mutex<Option<Option<Arc<RabitSearchCache>>>>>;

/// Serializable state of an IVF index, sufficient to reconstruct the index
/// without re-reading global buffers from object storage.
///
/// Serializable, type-specific state of an IVF index.
///
/// Generic over `Q` so that the parsed quantizer metadata (`Q::Metadata`) can
/// be stored directly, avoiding repeated JSON round-trips on reconstruction.
/// Produced by [`IVFIndex::to_state_entry`] and wrapped in [`IvfStateEntryBox`]
/// for storage in the index cache.
#[derive(Debug, Clone)]
pub(crate) struct IvfIndexState<Q: Quantization> {
    pub(crate) index_file_path: String,
    pub(crate) uuid: String,
    pub(crate) ivf: IvfModel,
    /// IvfModel for the auxiliary/storage file (quantizer row layout).
    /// The index and aux files have independent row layouts, so we must store
    /// both to avoid using wrong row offsets during reconstruction.
    pub(crate) aux_ivf: IvfModel,
    pub(crate) distance_type: DistanceType,
    pub(crate) sub_index_metadata: Arc<[String]>,
    /// Parsed quantizer metadata — stored directly to avoid JSON re-parsing on
    /// every warm-path reconstruction.
    pub(crate) metadata: <Q::Storage as QuantizerStorage>::Metadata,
    pub(crate) sub_index_type: SubIndexType,
    pub(crate) quantization_type: QuantizationType,
    /// File sizes for the index and auxiliary files, used to avoid HEAD requests
    /// when reconstructing from cache.
    pub(crate) index_file_size: u64,
    pub(crate) aux_file_size: u64,
    /// Runtime-only cache, intentionally excluded from the CacheCodec wire format.
    pub(crate) rq_search_cache: RabitSearchCacheCell,
    /// Runtime-only scratch shared by reconstructed handles. Its retention
    /// budget is fixed before cache admission and excluded from the CacheCodec.
    pub(crate) scratch_pool: Arc<QueryScratchPool>,
    /// Runtime-only: the quantizer with its prepared targets, shared by every
    /// reconstruction of this entry, for the storages that retain one (PQ).
    /// It is a plain value, set when the state is built, so the cache charges
    /// for it on admission. Excluded from the CacheCodec wire format.
    pub(crate) quantizer: Option<Quantizer>,
}

/// Number of prepared partitions handed to a single `spawn_cpu` dispatch on the
/// streaming search path.
///
/// The streaming path deliberately avoids per-partition CPU-task fan-out (a measured
/// 14-30% latency win, see #6475). Searching a batch of partitions per `spawn_cpu`
/// keeps most of that benefit — the per-dispatch overhead is paid once per
/// `STREAMING_SEARCH_BATCH_SIZE` partitions instead of once per partition — while
/// keeping the channel `recv`/`send` in async code so no CPU-pool thread ever parks on
/// a channel (which can deadlock the pool on small hosts, see #7642). `should_stop` is
/// still checked per partition, so early-stop granularity is unchanged.
///
/// This is a tunable knob: larger batches amortize dispatch overhead further and keep
/// more work on a single CPU thread, at the cost of more prepared partitions held in
/// memory at once. The batch is an upper bound: the search loop greedily drains
/// whatever is already prepared rather than waiting for a full batch, so a slow
/// producer yields small batches (matching the old search-as-it-arrives latency) and
/// only a fast producer fills whole ones. Override with the
/// `LANCE_IVF_STREAMING_SEARCH_BATCH_SIZE` environment variable.
pub(crate) const DEFAULT_STREAMING_SEARCH_BATCH_SIZE: usize = 16;

pub(crate) static STREAMING_SEARCH_BATCH_SIZE: LazyLock<usize> = LazyLock::new(|| {
    let batch_size = std::env::var("LANCE_IVF_STREAMING_SEARCH_BATCH_SIZE")
        .map(|value| {
            value
                .parse()
                .expect("failed to parse LANCE_IVF_STREAMING_SEARCH_BATCH_SIZE")
        })
        .unwrap_or(DEFAULT_STREAMING_SEARCH_BATCH_SIZE);
    assert!(
        batch_size > 0,
        "LANCE_IVF_STREAMING_SEARCH_BATCH_SIZE must be greater than 0, got {batch_size}"
    );
    batch_size
});

/// Prepared partition storage (bytes) handed to a single `spawn_cpu` dispatch on the
/// global-top-k search path.
///
/// That path scores every probed partition into one heap, so it streams prepared
/// partitions through scoring in chunks; the chunk is what bounds resident partition
/// memory (together with the prepare window) independently of `nprobes`, see
/// [`PreparedPartitionTracker`]. Chunking by bytes rather than by partition count
/// keeps both the memory bound and the dispatch overhead predictable whatever the
/// partition size: a dispatch costs two thread hops (~100µs), so on a warm cache
/// the 16-partition streaming batch would spend ~40% of a 1024-probe query on
/// dispatch overhead for ~800 KiB partitions, while a fixed large partition count
/// would pin GiBs for the multi-MiB partitions of a billion-row RQ index. 64 MiB is
/// a few milliseconds of scoring per dispatch across those sizes. Override with the
/// `LANCE_IVF_GLOBAL_TOPK_CHUNK_BYTES` environment variable.
pub(crate) const DEFAULT_GLOBAL_TOPK_CHUNK_BYTES: usize = 64 * 1024 * 1024;

pub(crate) static GLOBAL_TOPK_CHUNK_BYTES: LazyLock<usize> = LazyLock::new(|| {
    let chunk_bytes = std::env::var("LANCE_IVF_GLOBAL_TOPK_CHUNK_BYTES")
        .map(|value| {
            value
                .parse()
                .expect("failed to parse LANCE_IVF_GLOBAL_TOPK_CHUNK_BYTES")
        })
        .unwrap_or(DEFAULT_GLOBAL_TOPK_CHUNK_BYTES);
    assert!(
        chunk_bytes > 0,
        "LANCE_IVF_GLOBAL_TOPK_CHUNK_BYTES must be greater than 0, got {chunk_bytes}"
    );
    chunk_bytes
});

/// Upper bound on partitions per global-top-k scoring chunk, so that tiny partitions
/// (far below [`GLOBAL_TOPK_CHUNK_BYTES`]) still leave the resident-partition bound
/// expressible as a partition count: at most the prepare window plus two chunks.
pub(crate) const GLOBAL_TOPK_CHUNK_MAX_PARTITIONS: usize = 128;

/// Fewest prepared-partition bytes one concurrent scoring task of a single
/// query is given when a global-top-k chunk is split across CPU tasks.
///
/// A chunk is scored on one CPU thread unless it holds at least twice this
/// many bytes, so small partitions keep the single-dispatch latency (#6475),
/// while a query over large partitions, which otherwise ran on one core
/// however idle the pool was, spreads its chunk over up to the compute CPUs.
/// Each task costs a dispatch (~100µs); 1 MiB of PQ8 codes scores in several
/// times that. Override with the `LANCE_IVF_SCORING_TASK_BYTES` environment
/// variable.
pub(crate) const DEFAULT_SCORING_TASK_BYTES: usize = 1024 * 1024;

pub(crate) static SCORING_TASK_BYTES: LazyLock<usize> = LazyLock::new(|| {
    let task_bytes = std::env::var("LANCE_IVF_SCORING_TASK_BYTES")
        .map(|value| {
            value
                .parse()
                .expect("failed to parse LANCE_IVF_SCORING_TASK_BYTES")
        })
        .unwrap_or(DEFAULT_SCORING_TASK_BYTES);
    assert!(
        task_bytes > 0,
        "LANCE_IVF_SCORING_TASK_BYTES must be greater than 0, got {task_bytes}"
    );
    task_bytes
});

/// Chunks scored by more than one task, for tests to observe the split.
#[cfg(test)]
pub(crate) static PARALLEL_SCORING_CHUNKS: AtomicUsize = AtomicUsize::new(0);

/// Split `0..bytes.len()` into at most `max_tasks` contiguous ranges of
/// roughly equal bytes, each holding at least `min_task_bytes` where the
/// total allows; a total below `2 * min_task_bytes` is one range.
fn balanced_byte_ranges(
    bytes: &[usize],
    min_task_bytes: usize,
    max_tasks: usize,
) -> Vec<Range<usize>> {
    let total: usize = bytes.iter().sum();
    let task_count = (total / min_task_bytes.max(1))
        .clamp(1, max_tasks.max(1))
        .min(bytes.len().max(1));
    let target = total.div_ceil(task_count);
    let mut ranges = Vec::with_capacity(task_count);
    let mut start = 0;
    let mut sum = 0;
    for (index, &size) in bytes.iter().enumerate() {
        sum += size;
        // Close the range before the next partition overshoots the target, so
        // a partition below the target still gets a task of its own.
        let next = bytes.get(index + 1).copied();
        if ranges.len() + 1 < task_count && next.is_some_and(|next| sum + next > target) {
            ranges.push(start..index + 1);
            start = index + 1;
            sum = 0;
        }
    }
    if start < bytes.len() {
        ranges.push(start..bytes.len());
    }
    ranges
}

/// Merges per-task top-k heaps into the `capacity` best entries, into the
/// first heap.
fn merge_topk_heaps(
    heaps: Vec<BinaryHeap<OrderedNode<u64>>>,
    capacity: usize,
) -> BinaryHeap<OrderedNode<u64>> {
    let mut heaps = heaps.into_iter();
    let mut merged = heaps.next().unwrap_or_default();
    for sub_heap in heaps {
        for node in sub_heap {
            if merged.len() < capacity {
                merged.push(node);
            } else if merged.peek().is_some_and(|worst| worst.dist > node.dist) {
                merged.pop();
                merged.push(node);
            }
        }
    }
    merged
}

/// Largest global-top-k heap converted to the result batch on the async task
/// instead of a `spawn_cpu` dispatch; see the use site for the rationale.
const GLOBAL_TOPK_INLINE_HEAP_LEN: usize = 4096;

const IVF_PREWARM_WINDOW_SIZE_ENV: &str = "LANCE_IVF_PREWARM_WINDOW_SIZE_BYTES";
/// Default encoded-byte target of one prewarm read window.
///
/// Measured on one 1B-row IVF_RQ 1-bit segment (147 GB) read from S3 on
/// r8i.8xlarge with 192 GiB of index cache: 16 MiB windows filled the cache at
/// 500-526 MB/s regardless of how many windows were in flight (30, 128 or 512)
/// or of `LANCE_IO_THREADS` (64, 256, 1024), while 64 MiB windows reached
/// 935 MB/s with the same peak RSS (+1 GB) because the reader issues fewer,
/// larger object-store requests (3.96 MB vs 2.47 MB average).
const DEFAULT_IVF_PREWARM_WINDOW_SIZE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PartitionWindow {
    partitions: Range<usize>,
    estimated_encoded_bytes: u64,
}

#[derive(Clone, Copy)]
struct PrewarmFileLayout<'a> {
    ivf: &'a IvfModel,
    encoded_bytes: u64,
    num_rows: u64,
}

fn parse_prewarm_window_size_bytes(value: Option<&str>) -> Result<u64> {
    let Some(value) = value else {
        return Ok(DEFAULT_IVF_PREWARM_WINDOW_SIZE_BYTES);
    };
    let size = value.parse::<u64>().map_err(|error| {
        Error::invalid_input(format!(
            "{IVF_PREWARM_WINDOW_SIZE_ENV} must be a positive byte count, got {value:?}: {error}"
        ))
    })?;
    if size == 0 {
        return Err(Error::invalid_input(format!(
            "{IVF_PREWARM_WINDOW_SIZE_ENV} must be a positive byte count, got {value:?}"
        )));
    }
    Ok(size)
}

fn prewarm_window_size_bytes() -> Result<u64> {
    let value = std::env::var(IVF_PREWARM_WINDOW_SIZE_ENV).ok();
    parse_prewarm_window_size_bytes(value.as_deref())
}

fn estimate_encoded_bytes(num_data_bytes: u64, num_rows: u64, row_count: usize) -> u64 {
    if row_count == 0 || num_rows == 0 || num_data_bytes == 0 {
        return 0;
    }
    let numerator = u128::from(num_data_bytes) * row_count as u128;
    numerator
        .div_ceil(u128::from(num_rows))
        .min(u64::MAX as u128) as u64
}

/// Plan adjacent partition windows by a metadata-estimated encoded-I/O target.
///
/// The target is measured in bytes, not partition count. It is not a hard
/// decoded-memory cap: compression/page skew can make a window larger, and a
/// single oversized partition is deliberately admitted as a singleton.
fn plan_partition_windows(
    index: PrewarmFileLayout<'_>,
    storage: PrewarmFileLayout<'_>,
    target_bytes: u64,
    max_partitions: usize,
) -> Result<Vec<PartitionWindow>> {
    if target_bytes == 0 {
        return Err(Error::invalid_input(
            "IVF prewarm window target must be positive",
        ));
    }
    if index.ivf.num_partitions() != storage.ivf.num_partitions() {
        return Err(Error::index(format!(
            "IVF index has {} partitions but auxiliary storage has {}",
            index.ivf.num_partitions(),
            storage.ivf.num_partitions()
        )));
    }
    if max_partitions == 0 {
        return Err(Error::invalid_input(
            "IVF prewarm window partition cap must be positive",
        ));
    }

    let mut windows = Vec::new();
    let mut start = 0;
    let mut window_bytes = 0_u64;
    for partition_id in 0..index.ivf.num_partitions() {
        let partition_bytes = estimate_encoded_bytes(
            index.encoded_bytes,
            index.num_rows,
            index.ivf.partition_size(partition_id),
        )
        .checked_add(estimate_encoded_bytes(
            storage.encoded_bytes,
            storage.num_rows,
            storage.ivf.partition_size(partition_id),
        ))
        .ok_or_else(|| Error::index("IVF prewarm partition byte estimate overflowed u64"))?;

        let exceeds_target = window_bytes
            .checked_add(partition_bytes)
            .is_none_or(|bytes| bytes > target_bytes);
        let is_discontinuous = partition_id > start
            && (index.ivf.row_range(partition_id - 1).end
                != index.ivf.row_range(partition_id).start
                || storage.ivf.row_range(partition_id - 1).end
                    != storage.ivf.row_range(partition_id).start);
        let reached_partition_cap = partition_id - start >= max_partitions;
        if partition_id > start && (exceeds_target || is_discontinuous || reached_partition_cap) {
            windows.push(PartitionWindow {
                partitions: start..partition_id,
                estimated_encoded_bytes: window_bytes,
            });
            start = partition_id;
            window_bytes = 0;
        }
        window_bytes = window_bytes
            .checked_add(partition_bytes)
            .ok_or_else(|| Error::index("IVF prewarm window byte estimate overflowed u64"))?;
        if window_bytes > target_bytes {
            windows.push(PartitionWindow {
                partitions: start..partition_id + 1,
                estimated_encoded_bytes: window_bytes,
            });
            start = partition_id + 1;
            window_bytes = 0;
        }
    }
    if start < index.ivf.num_partitions() {
        windows.push(PartitionWindow {
            partitions: start..index.ivf.num_partitions(),
            estimated_encoded_bytes: window_bytes,
        });
    }
    Ok(windows)
}

fn split_window_batches(
    schema: &arrow_schema::SchemaRef,
    partition_lengths: &[usize],
    batches: Vec<RecordBatch>,
) -> Result<Vec<Vec<RecordBatch>>> {
    let expected_rows = partition_lengths
        .iter()
        .try_fold(0_usize, |total, length| {
            total
                .checked_add(*length)
                .ok_or_else(|| Error::index("IVF prewarm window row count overflowed usize"))
        })?;
    let actual_rows = batches.iter().try_fold(0_usize, |total, batch| {
        total
            .checked_add(batch.num_rows())
            .ok_or_else(|| Error::index("IVF prewarm decoded row count overflowed usize"))
    })?;
    if actual_rows != expected_rows {
        return Err(Error::index(format!(
            "IVF prewarm window decoded {actual_rows} rows, expected {expected_rows}"
        )));
    }

    let mut output = Vec::with_capacity(partition_lengths.len());
    let mut batch_id = 0;
    let mut batch_offset = 0;
    for &partition_length in partition_lengths {
        if partition_length == 0 {
            output.push(vec![RecordBatch::new_empty(schema.clone())]);
            continue;
        }
        let mut remaining = partition_length;
        let mut slices = Vec::new();
        while remaining > 0 {
            let batch = batches.get(batch_id).ok_or_else(|| {
                Error::index("IVF prewarm window ended before its partition boundary")
            })?;
            let available = batch.num_rows() - batch_offset;
            let slice_length = available.min(remaining);
            slices.push(batch.slice(batch_offset, slice_length));
            batch_offset += slice_length;
            remaining -= slice_length;
            if batch_offset == batch.num_rows() {
                batch_id += 1;
                batch_offset = 0;
            }
        }
        output.push(slices);
    }
    Ok(output)
}

fn compact_partition_batches(batches: Vec<RecordBatch>) -> Result<RecordBatch> {
    let schema = batches
        .first()
        .ok_or_else(|| Error::internal("IVF prewarm partition has no decoded batches"))?
        .schema();
    if batches.len() == 1 {
        let batch = batches
            .into_iter()
            .next()
            .ok_or_else(|| Error::internal("IVF prewarm partition batch unexpectedly missing"))?;
        if batch.num_rows() == 0 {
            Ok(batch)
        } else {
            Ok(batch.shrink_to_fit()?)
        }
    } else {
        Ok(concat_batches(&schema, batches.iter())?)
    }
}

struct PartitionPrewarmBatches {
    index: Vec<RecordBatch>,
    storage: Vec<RecordBatch>,
}

async fn read_partition_window_batches(
    reader: &FileReader,
    projection: Option<&ReaderProjection>,
    schema: &arrow_schema::SchemaRef,
    ivf: &IvfModel,
    partitions: Range<usize>,
    io_stats: Option<IoStats>,
) -> Result<Vec<Vec<RecordBatch>>> {
    if partitions.is_empty() {
        return Ok(Vec::new());
    }
    let partition_lengths = if reader.num_rows() == 0 {
        vec![0; partitions.len()]
    } else {
        partitions
            .clone()
            .map(|partition_id| ivf.partition_size(partition_id))
            .collect::<Vec<_>>()
    };
    let row_start = if reader.num_rows() == 0 {
        0
    } else {
        ivf.row_range(partitions.start).start
    };
    let row_end = if reader.num_rows() == 0 {
        0
    } else {
        ivf.row_range(partitions.end - 1).end
    };
    let batches = if row_start == row_end {
        Vec::new()
    } else {
        let reader = match &io_stats {
            Some(io_stats) => Cow::Owned(reader.with_io_stats(io_stats.recorder())),
            None => Cow::Borrowed(reader),
        };
        let params = ReadBatchParams::Range(row_start..row_end);
        let stream = match projection {
            Some(projection) => {
                reader
                    .read_stream_projected(
                        params,
                        u32::MAX,
                        1,
                        projection.clone(),
                        FilterExpression::no_filter(),
                    )
                    .await?
            }
            None => {
                reader
                    .read_stream(params, u32::MAX, 1, FilterExpression::no_filter())
                    .await?
            }
        };
        stream.try_collect::<Vec<_>>().await?
    };
    split_window_batches(schema, &partition_lengths, batches)
}

fn global_heap_to_batch(
    heap: BinaryHeap<OrderedNode<u64>>,
    metrics: &dyn MetricsCollector,
) -> Result<RecordBatch> {
    let _result_timer = IndexTimer::new(metrics, IndexTiming::ResultMaterialize);
    let (row_ids, dists): (Vec<_>, Vec<_>) = heap.into_iter().map(|r| (r.id, r.dist.0)).unzip();
    Ok(RecordBatch::try_new(
        VECTOR_RESULT_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(dists)),
            Arc::new(UInt64Array::from(row_ids)),
        ],
    )?)
}

/// The files a prewarm window reads: the index file and the storage file,
/// each with the IVF model that locates its partitions.
#[derive(Clone, Copy)]
struct PrewarmFiles<'a> {
    index_reader: &'a FileReader,
    read_projection: Option<&'a ReaderProjection>,
    index_ivf: &'a IvfModel,
    storage_reader: &'a FileReader,
    storage_ivf: &'a IvfModel,
}

/// The partition-entry cache a prewarm window fills. Building an entry is the
/// only `S × Q`-specific step of prewarm, so the window scheduling around it is
/// compiled once.
trait PrewarmCache: Sync {
    fn is_cached(&self, partition_id: usize) -> BoxFuture<'_, bool>;

    /// Cache the entry built from the batches `load` yields unless one is
    /// cached already, in which case `load` is not polled. Returns whether
    /// an entry was already cached.
    fn insert_with<'a>(
        &'a self,
        partition_id: usize,
        load: BoxFuture<'a, Result<PartitionPrewarmBatches>>,
    ) -> BoxFuture<'a, Result<bool>>;
}

struct PrewarmEntryCache<'a, S: IvfSubIndex + 'static, Q: Quantization + 'static> {
    index: &'a IVFIndex<S, Q>,
    index_cache: WeakLanceCache,
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PrewarmCache
    for PrewarmEntryCache<'_, S, Q>
{
    fn is_cached(&self, partition_id: usize) -> BoxFuture<'_, bool> {
        async move {
            if Q::quantization_type() == QuantizationType::Product {
                self.index_cache
                    .get_with_key(&PqPartitionKey::<S>::new(partition_id))
                    .await
                    .is_some()
            } else {
                self.index_cache
                    .get_with_key(&IVFPartitionKey::<S, Q>::new(partition_id))
                    .await
                    .is_some()
            }
        }
        .boxed()
    }

    fn insert_with<'a>(
        &'a self,
        partition_id: usize,
        load: BoxFuture<'a, Result<PartitionPrewarmBatches>>,
    ) -> BoxFuture<'a, Result<bool>> {
        async move {
            if Q::quantization_type() == QuantizationType::Product {
                let (_, was_cached) = self
                    .index_cache
                    .get_or_insert_with_key_hit(PqPartitionKey::<S>::new(partition_id), || async {
                        PqPartitionData::from_entry(
                            self.index
                                .materialize_prewarm_partition(partition_id, load.await?)
                                .await?,
                        )
                    })
                    .await?;
                return Ok(was_cached);
            }
            let (_, was_cached) = self
                .index_cache
                .get_or_insert_with_key_hit(IVFPartitionKey::<S, Q>::new(partition_id), || async {
                    let entry = self
                        .index
                        .materialize_prewarm_partition(partition_id, load.await?)
                        .await?;
                    debug_assert!(
                        !entry.shares_resident_store(),
                        "prewarmed partition {partition_id} holds memory of a resident store"
                    );
                    Ok(entry)
                })
                .await?;
            Ok(was_cached)
        }
        .boxed()
    }
}

async fn prewarm_partition_window(
    cache: &dyn PrewarmCache,
    files: PrewarmFiles<'_>,
    partitions: Range<usize>,
) -> Result<()> {
    let index_schema = Arc::new(match files.read_projection {
        Some(projection) => projection.schema.as_ref().into(),
        None => files.index_reader.schema().as_ref().into(),
    });
    // Named the way the quantizer storages read it, not the way the file
    // spells it: an auxiliary file from `VECTOR_ROW_ADDR_DOMAIN_VERSION`
    // onward calls its identity column `_rowaddr`.
    let storage_schema = Arc::new(
        lance_index::vector::storage::schema_with_row_id_identity(files.storage_reader.schema())
            .as_ref()
            .into(),
    );
    let mut partition_id = partitions.start;
    while partition_id < partitions.end {
        if cache.is_cached(partition_id).await {
            partition_id += 1;
            continue;
        }

        // Stop at a cached hole. This prevents a warm partition from being
        // included in a larger contiguous read merely because later
        // partitions are cold.
        let mut run_end = partition_id + 1;
        while run_end < partitions.end {
            if cache.is_cached(run_end).await {
                break;
            }
            run_end += 1;
        }
        let run = partition_id..run_end;
        let load_run = async {
            let (index_batches, storage_batches) = tokio::try_join!(
                read_partition_window_batches(
                    files.index_reader,
                    files.read_projection,
                    &index_schema,
                    files.index_ivf,
                    run.clone(),
                    None,
                ),
                read_partition_window_batches(
                    files.storage_reader,
                    None,
                    &storage_schema,
                    files.storage_ivf,
                    run.clone(),
                    None,
                )
            )?;
            // Decoded straight off the reader, so the batches are named by the
            // file; every quantizer storage reads the identity under one name.
            let storage_batches = storage_batches
                .into_iter()
                .map(|batches| {
                    batches
                        .into_iter()
                        .map(lance_index::vector::storage::batch_with_row_id_identity)
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            if index_batches.len() != run.len() || storage_batches.len() != run.len() {
                return Err(Error::internal(format!(
                    "IVF prewarm run {:?} produced {} index and {} storage partitions",
                    run,
                    index_batches.len(),
                    storage_batches.len()
                )));
            }

            let mut payloads = index_batches
                .into_iter()
                .zip(storage_batches)
                .map(|(index, storage)| PartitionPrewarmBatches { index, storage });
            let leader_batches = payloads.next().ok_or_else(|| {
                Error::internal(format!(
                    "IVF prewarm run {:?} did not produce its leader partition",
                    run
                ))
            })?;
            let mut follower_loads = payloads
                .enumerate()
                .map(|(offset, batches)| {
                    cache.insert_with(run.start + offset + 1, async move { Ok(batches) }.boxed())
                })
                .collect::<FuturesUnordered<_>>();
            let mut first_error = None;
            while let Some(result) = follower_loads.next().await {
                if let Err(error) = result
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
            if let Some(error) = first_error {
                return Err(error);
            }
            Ok(leader_batches)
        };
        let was_cached = cache.insert_with(partition_id, load_run.boxed()).await?;
        partition_id = if was_cached {
            // A query or another prewarm owned this key. It may not have
            // populated the remainder of our planned window, so resume at
            // the next partition instead of skipping the full run.
            partition_id + 1
        } else {
            run_end
        };
    }
    Ok(())
}

/// [`Index::prewarm`] of an index that is not native: its partitions,
/// in byte windows ([`IVF_PREWARM_WINDOW_SIZE_ENV`]) read with bounded
/// parallelism.
async fn prewarm_partitions<'a>(
    prewarm_window: &'a (dyn Fn(Range<usize>) -> BoxFuture<'a, Result<()>> + Sync),
    uuid: &Uuid,
    io_parallelism: usize,
    index_layout: PrewarmFileLayout<'_>,
    storage_layout: PrewarmFileLayout<'_>,
) -> Result<()> {
    let cpu_parallelism = get_num_compute_intensive_cpus();
    let target_bytes = prewarm_window_size_bytes()?;
    let parallelism = prewarm_parallelism(io_parallelism, cpu_parallelism);
    let max_partitions = cpu_parallelism.saturating_mul(2).max(1);
    let windows =
        plan_partition_windows(index_layout, storage_layout, target_bytes, max_partitions)?;
    let planned_bytes: u64 = windows.iter().map(|w| w.estimated_encoded_bytes).sum();
    info!(
        uuid = %uuid,
        windows = windows.len(),
        planned_bytes,
        window_bytes = target_bytes,
        parallelism,
        io_parallelism,
        "prewarming IVF partitions in byte windows"
    );
    let started = std::time::Instant::now();
    stream::iter(windows)
        .map(Ok)
        .try_for_each_concurrent(Some(parallelism), |window| {
            prewarm_window(window.partitions)
        })
        .await?;
    let elapsed = started.elapsed();
    info!(
        uuid = %uuid,
        elapsed_ms = elapsed.as_millis() as u64,
        planned_mb_per_s = planned_bytes as f64 / 1e6 / elapsed.as_secs_f64().max(1e-9),
        "prewarmed IVF partitions"
    );
    Ok(())
}

/// Number of prewarm windows kept in flight. Raising this beyond the CPU pool
/// size measured no throughput gain (see `DEFAULT_IVF_PREWARM_WINDOW_SIZE_BYTES`);
/// the window size is the lever.
fn prewarm_parallelism(io_parallelism: usize, cpu_parallelism: usize) -> usize {
    io_parallelism.max(1).min(cpu_parallelism.max(1))
}

struct PreparedPartitionSearch<S: IvfSubIndex, Q: Quantization> {
    /// Shared across every probed partition; only [`Self::dist_q_c`] differs.
    query: Arc<Query>,
    /// Distance from the query to this partition's centroid.
    dist_q_c: f32,
    pre_filter: Arc<dyn PreFilter>,
    partition_id: usize,
    partition_centroid: Option<ArrayRef>,
    rq_search_cache: Option<Arc<RabitSearchCache>>,
    raw_query_context: Option<Arc<RabitRawQueryContext>>,
    part_entry: Arc<PartitionEntry<S, Q>>,
    /// The whole partition's charge when this search pins only its sign plane.
    scheduling_bytes: Option<usize>,
    use_query_residual: bool,
    use_residual_scratch: bool,
    /// Released together with `part_entry`, so the tracker's live count is the
    /// number of partitions whose storage is pinned by in-flight searches.
    _in_flight: PreparedPartitionGuard,
    _marker: PhantomData<(S, Q)>,
}

/// Live count and high-water mark of [`PreparedPartitionSearch`] values for one
/// index.
///
/// A prepared partition holds a strong reference to its [`PartitionEntry`] — the
/// partition's whole quantized storage — until it has been scored and dropped, so
/// the index cache cannot evict it in the meantime. The count is therefore the
/// partition memory a query holds *outside* the cache's budget. Every search path
/// must keep it bounded by its prepare window and scoring chunk size rather than
/// by `nprobes`: a query that probes thousands of partitions of a large RQ index
/// would otherwise pin hundreds of GiB before scoring the first one.
#[derive(Debug, Default)]
pub(crate) struct PreparedPartitionTracker {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

impl PreparedPartitionTracker {
    fn track(self: &Arc<Self>) -> PreparedPartitionGuard {
        let now = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak.fetch_max(now, Ordering::Relaxed);
        PreparedPartitionGuard(self.clone())
    }

    /// Prepared partitions currently alive.
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Most prepared partitions alive at once over the index's lifetime.
    #[cfg(test)]
    pub(crate) fn peak(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }
}

struct PreparedPartitionGuard(Arc<PreparedPartitionTracker>);

impl Drop for PreparedPartitionGuard {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
enum RabitSearchCacheSource {
    Lazy {
        quantizer: Box<RabitQuantizer>,
        centroids: FixedSizeListArray,
    },
    #[cfg(test)]
    Precomputed,
}

#[derive(Debug)]
pub(crate) struct RabitSearchCache {
    source: RabitSearchCacheSource,
    rotated_centroids: Box<[OnceLock<Box<[f32]>>]>,
    code_dim: usize,
}

impl RabitSearchCache {
    fn new_lazy(quantizer: RabitQuantizer, centroids: FixedSizeListArray) -> Self {
        let code_dim = quantizer.code_dim();
        let num_partitions = centroids.len();
        let mut slots = Vec::with_capacity(num_partitions);
        slots.resize_with(num_partitions, OnceLock::new);
        Self {
            source: RabitSearchCacheSource::Lazy {
                quantizer: Box::new(quantizer),
                centroids,
            },
            rotated_centroids: slots.into_boxed_slice(),
            code_dim,
        }
    }

    #[cfg(test)]
    fn from_precomputed(rotated: &[f32], code_dim: usize) -> Self {
        let slots = rotated
            .chunks_exact(code_dim)
            .map(|chunk| {
                let lock = OnceLock::new();
                let _ = lock.set(chunk.to_vec().into_boxed_slice());
                lock
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            source: RabitSearchCacheSource::Precomputed,
            rotated_centroids: slots,
            code_dim,
        }
    }

    fn rotated_partition_centroid(&self, partition_id: usize) -> Option<&[f32]> {
        let slot = self.rotated_centroids.get(partition_id)?;
        let rotated = slot.get_or_init(|| match &self.source {
            RabitSearchCacheSource::Lazy {
                quantizer,
                centroids,
            } => quantizer.rotate_single_fsl_to_f32_validated(centroids, partition_id),
            #[cfg(test)]
            RabitSearchCacheSource::Precomputed => {
                unreachable!("precomputed slots are initialized at construction")
            }
        });
        Some(rotated.as_ref())
    }

    fn estimated_memory_bytes_for(num_partitions: usize, code_dim: usize) -> usize {
        num_partitions.saturating_mul(
            std::mem::size_of::<OnceLock<Box<[f32]>>>()
                .saturating_add(code_dim.saturating_mul(std::mem::size_of::<f32>())),
        )
    }

    fn estimated_memory_bytes(&self) -> usize {
        Self::estimated_memory_bytes_for(self.rotated_centroids.len(), self.code_dim)
    }
}

pub(crate) fn empty_rabit_search_cache_cell() -> RabitSearchCacheCell {
    Arc::new(Mutex::new(None))
}

fn rabit_search_cache_cell(cache: Option<Arc<RabitSearchCache>>) -> RabitSearchCacheCell {
    Arc::new(Mutex::new(Some(cache)))
}

/// A partition loaded for [`VectorIndex::prepare_partition_rows`], held in
/// [`PreparedPartitionRows::handle`].
struct PartitionRowsScan<S: IvfSubIndex, Q: Quantization> {
    partition_id: usize,
    part_entry: Arc<PartitionEntry<S, Q>>,
    pre_filter: Arc<dyn PreFilter>,
    partition_centroid: Option<ArrayRef>,
    /// Each query, preprocessed for the partition, with its original key. The
    /// key's RQ raw-query context is built when scoring, on the CPU pool.
    queries: Vec<(Query, ArrayRef)>,
    /// Counts the scan among the partitions pinned by in-flight searches.
    _in_flight: PreparedPartitionGuard,
}

/// A partition's vectors grouped by row, for scoring every row.
struct PartitionRows {
    /// Rows with a selected vector, strictly ascending.
    row_ids: Arc<[u64]>,
    /// Offsets of the selected vectors, grouped by row in `row_ids` order.
    offsets: Vec<u32>,
    /// `group_ends[r]` is the end in `offsets` of row `row_ids[r]`'s vectors.
    group_ends: Vec<u32>,
}

impl PartitionRows {
    fn new<'a>(row_ids: impl Iterator<Item = &'a u64>, mask: Option<&RowAddrMask>) -> Self {
        let mut vectors = row_ids
            .enumerate()
            .filter(|(_, row_id)| mask.is_none_or(|mask| mask.selected(**row_id)))
            .map(|(offset, &row_id)| (row_id, offset as u32))
            .collect::<Vec<_>>();
        // Partitions usually hold their rows in ascending order already.
        if !vectors.is_sorted() {
            vectors.sort_unstable();
        }
        let mut row_ids = Vec::with_capacity(vectors.len());
        let mut offsets = Vec::with_capacity(vectors.len());
        let mut group_ends = Vec::with_capacity(vectors.len());
        for (row_id, offset) in vectors {
            if row_ids.last() != Some(&row_id) {
                if !offsets.is_empty() {
                    group_ends.push(offsets.len() as u32);
                }
                row_ids.push(row_id);
            }
            offsets.push(offset);
        }
        if !offsets.is_empty() {
            group_ends.push(offsets.len() as u32);
        }
        Self {
            row_ids: row_ids.into(),
            offsets,
            group_ends,
        }
    }

    fn num_vectors(&self) -> usize {
        self.offsets.len()
    }

    /// The smallest `distance(offset)` over each row's vectors, in `row_ids` order.
    fn min_per_row(&self, mut distance: impl FnMut(u32) -> f32) -> Vec<f32> {
        let mut start = 0;
        self.group_ends
            .iter()
            .map(|&end| {
                let end = end as usize;
                let mut closest = f32::INFINITY;
                for &offset in &self.offsets[start..end] {
                    closest = closest.min(distance(offset));
                }
                start = end;
                closest
            })
            .collect()
    }
}

fn rotated_partition_centroid_slice(
    cache: Option<&RabitSearchCache>,
    partition_id: usize,
) -> Option<&[f32]> {
    cache?.rotated_partition_centroid(partition_id)
}

/// `f32` scratch needed for the ex-bit query state: a zero-padded query copy
/// when the rotated dim is not a multiple of the 64-dim kernel block (the
/// FastScan ex LUT is built directly from the query, with no f32 table).
fn rabit_ex_scratch_len(dim: usize, num_bits: u8) -> usize {
    let multi_bit = rabit_ex_bits(num_bits)
        .map(|ex_bits| ex_bits > 0)
        .unwrap_or(true);
    if !multi_bit || dim.is_multiple_of(64) {
        0
    } else {
        padded_query_len(dim)
    }
}

fn rabit_u8_scratch_len(dim: usize, num_bits: u8) -> usize {
    let binary_dist_table_len = dim * 4;
    let ex_dist_table_len = rabit_ex_bits(num_bits)
        .ok()
        .and_then(|ex_bits| match ex_bits {
            2 | 4 | 8 => Some(blocked_ex_code_bytes(dim, ex_bits)),
            _ => None,
        })
        .map(|ex_code_len| ex_code_len * 2 * SEGMENT_NUM_CODES)
        .unwrap_or_default();
    binary_dist_table_len.max(ex_dist_table_len)
}

fn rabit_query_scratch_capacity(
    dim: usize,
    max_partition_len: usize,
    num_bits: u8,
) -> QueryScratchCapacity {
    let dist_table_len = dim * 4;
    let ex_scratch_len = rabit_ex_scratch_len(dim, num_bits);
    let u8_scratch_len = rabit_u8_scratch_len(dim, num_bits);

    QueryScratchCapacity::new(
        max_partition_len,
        dim + dist_table_len + ex_scratch_len,
        max_partition_len.max(dist_table_len),
        u8_scratch_len,
    )
}

pub(super) fn query_scratch_pool<Q: Quantization>(
    ivf: &IvfModel,
    aux_ivf: &IvfModel,
    is_flat: bool,
    metadata: &Q::Metadata,
    distance_type: DistanceType,
) -> Arc<QueryScratchPool> {
    let is_rabit_flat = is_flat && Q::quantization_type() == QuantizationType::Rabit;
    let initial_capacity = if is_rabit_flat {
        let max_partition_len = ivf.lengths.iter().copied().max().unwrap_or_default() as usize;
        let num_bits = match Q::from_metadata(metadata, distance_type) {
            Ok(Quantizer::Rabit(rq)) => rq.metadata_ref().num_bits,
            _ => 9,
        };
        rabit_query_scratch_capacity(ivf.dimension(), max_partition_len, num_bits)
    } else {
        QueryScratchCapacity::default()
    };
    // The flat sub-index itself can have zero rows. The auxiliary file
    // determines how many distances, RaBitQ sums, and offsets a scan can keep.
    let max_rows = if is_flat {
        aux_ivf.lengths.iter().copied().max().unwrap_or_default() as usize
    } else {
        0
    };
    let retained_capacity = QueryScratchCapacity {
        distances: initial_capacity.distances.max(max_rows),
        u16: initial_capacity
            .u16
            .max(if is_rabit_flat { max_rows } else { 0 }),
        u32: max_rows,
        ..initial_capacity
    };
    Arc::new(QueryScratchPool::with_retained_capacity(
        get_global_num_compute_intensive_cpus(),
        initial_capacity,
        retained_capacity,
    ))
}

impl<Q: Quantization> DeepSizeOf for IvfIndexState<Q> {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let rq_search_cache_size = if Q::quantization_type() == QuantizationType::Rabit
            && matches!(self.sub_index_type, SubIndexType::Flat)
            && self.distance_type == DistanceType::Dot
            && let Ok(Quantizer::Rabit(rq)) = Q::from_metadata(&self.metadata, self.distance_type)
            && rq.metadata_ref().query_estimator == RabitQueryEstimator::RawQuery
        {
            RabitSearchCache::estimated_memory_bytes_for(self.ivf.num_partitions(), rq.code_dim())
        } else {
            0
        };
        self.index_file_path.deep_size_of_children(context)
            + self.uuid.deep_size_of_children(context)
            + self.ivf.deep_size_of_children(context)
            + self.aux_ivf.deep_size_of_children(context)
            + self.sub_index_metadata.deep_size_of_children(context)
            + self.metadata.deep_size_of_children(context)
            + rq_search_cache_size
            + self.quantizer.deep_size_of_children(context)
            + self.scratch_pool.deep_size_of_children(context)
    }
}

/// The quantizer a decoded state keeps for its partition storages: only the
/// storages that retain one (PQ) get it built, so an RQ entry does not carry
/// its rotation matrices for nothing.
fn build_retained_quantizer<Q: Quantization>(
    metadata: &<Q::Storage as QuantizerStorage>::Metadata,
    distance_type: DistanceType,
) -> Option<Quantizer> {
    Q::retain_quantizer_for_partition_storage()
        .then(|| Q::from_metadata(metadata, distance_type).ok())
        .flatten()
}

/// Object-safe interface for a type-erased `IvfIndexState<Q>`.
///
/// Stored as `Arc<dyn IvfStateEntry>` inside [`IvfStateEntryBox`], which is
/// the concrete type held in the index cache. Splitting the trait from the
/// wrapper lets the cache infrastructure work with a sized type while the
/// hot paths call `reconstruct` without knowing `Q`.
pub(crate) trait IvfStateEntry: DeepSizeOf + Send + Sync + 'static {
    fn serialize_state(&self, w: &mut CacheEntryWriter<'_>) -> Result<()>;

    fn reconstruct<'a>(
        &'a self,
        storage: Arc<Storage>,
        file_metadata_cache: &'a LanceCache,
        index_cache: LanceCache,
        frag_reuse_index: Option<ResolvedRemapping>,
        context: IvfOpenContext,
    ) -> BoxFuture<'a, Result<Arc<dyn VectorIndex>>>;

    /// Read-only snapshot of the compaction merge model for RAM-resident state
    /// entries, returning `None` when the index type is ineligible for
    /// post-remap merging (HNSW, FlatBin, PQ, RQ).
    fn compaction_model_snapshot(&self) -> Option<super::CompactionModelSnapshot>;

    fn sub_index_type(&self) -> SubIndexType;
    fn quantization_type(&self) -> QuantizationType;
    fn distance_type(&self) -> DistanceType;
    fn index_file_size(&self) -> u64;
    fn aux_file_size(&self) -> u64;
    fn ivf(&self) -> &IvfModel;
    fn aux_ivf(&self) -> &IvfModel;
    fn sub_index_metadata(&self) -> &[String];
    fn quantizer_from_state(&self) -> Result<Quantizer>;
    fn raw_rabit_metadata(
        &self,
    ) -> Option<lance_index::vector::bq::storage::RabitQuantizationMetadata>;

    fn query_summary(&self) -> Result<super::VectorQuerySummary>;

    fn planning_info(&self, index_version: i32) -> Result<super::VectorSegmentPlanningInfo>;

    /// Whether the state carries a prebuilt quantizer for its reconstructions.
    #[cfg(test)]
    fn has_quantizer(&self) -> bool;
}

const MAX_PINNED_LIVE_HANDLES: usize = 4;

/// Sized wrapper around `Arc<dyn IvfStateEntry>` for use as a cache value.
///
/// `IvfStateEntryBox` is the `CacheKey::ValueType` for `IvfIndexStateCacheKey`.
/// `CacheCodecImpl` on this type holds the full deserialization dispatch
/// (matching on `quantization_type`) so callers never need to branch on
/// index type after a cache hit.
///
/// Live reconstructed `VectorIndex` handles are pinned to this entry so they
/// are automatically dropped when `IvfStateEntryBox` is evicted from
/// `LanceCache`.
type ResidentPinLink = (
    usize,
    std::sync::Weak<lance_index::vector::storage::ResidentColumnsEntry>,
);

pub(crate) struct IvfStateEntryBox {
    pub(crate) state: Arc<dyn IvfStateEntry>,
    live_handles: std::sync::Mutex<std::collections::VecDeque<Arc<dyn VectorIndex>>>,
    /// Weak links to `ResidentColumnsEntry` pins so evicting this state entry
    /// first immediately unpins the companion handle on the resident entry.
    resident_links: std::sync::Mutex<std::collections::VecDeque<ResidentPinLink>>,
}

impl IvfStateEntryBox {
    pub(crate) fn new(state: Arc<dyn IvfStateEntry>) -> Self {
        Self {
            state,
            live_handles: std::sync::Mutex::new(std::collections::VecDeque::new()),
            resident_links: std::sync::Mutex::new(std::collections::VecDeque::new()),
        }
    }

    pub(crate) fn pin_live_handle(&self, handle: Arc<dyn VectorIndex>) {
        let mut guard = self.live_handles.lock().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|existing| Arc::ptr_eq(existing, &handle)) {
            return;
        }
        if guard.len() >= MAX_PINNED_LIVE_HANDLES {
            guard.pop_front();
        }
        guard.push_back(handle);
    }

    pub(crate) fn link_resident_handle(
        &self,
        handle_id: usize,
        resident: std::sync::Weak<lance_index::vector::storage::ResidentColumnsEntry>,
    ) {
        let evicted = {
            let mut guard = self
                .resident_links
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.retain(|(id, w)| *id != handle_id && w.strong_count() > 0);
            let evicted = if guard.len() >= MAX_PINNED_LIVE_HANDLES {
                guard.pop_front()
            } else {
                None
            };
            guard.push_back((handle_id, resident));
            evicted
        };
        if let Some((evicted_id, evicted_res)) = evicted
            && let Some(res) = evicted_res.upgrade()
        {
            res.unpin_live_handle(evicted_id);
        }
    }
}

impl Drop for IvfStateEntryBox {
    fn drop(&mut self) {
        let links = std::mem::take(
            self.resident_links
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()),
        );
        for (handle_id, res_weak) in links {
            if let Some(res) = res_weak.upgrade() {
                res.unpin_live_handle(handle_id);
            }
        }
    }
}

impl DeepSizeOf for IvfStateEntryBox {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.state.deep_size_of_children(context)
    }
}

/// Wire format:
/// ```text
/// HEADER   : IvfStateHeader proto (paths, types, quantizer metadata JSON)
/// RAW_BLOB : IVF model protobuf
/// RAW_BLOB : quantizer extra-metadata buffer (may be empty)
/// RAW_BLOB : auxiliary IVF model protobuf
/// ```
impl CacheCodecImpl for IvfStateEntryBox {
    const TYPE_ID: &'static str = "lance.vector.ivf.IvfState";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        self.state.serialize_state(w)
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self> {
        // Parse the common header, then dispatch on quantization_type to
        // construct the right IvfIndexState<Q>.
        let header: IvfStateHeader = r.read_header()?;

        let ivf_bytes = r.read_raw()?;
        let ivf = IvfModel::try_from(
            pb::Ivf::decode(ivf_bytes.as_ref())
                .map_err(|e| lance_core::Error::io(format!("IvfIndexState IVF decode: {e}")))?,
        )?;

        let extra_bytes = r.read_raw()?;

        let aux_ivf_bytes = r.read_raw()?;
        let aux_ivf =
            IvfModel::try_from(pb::Ivf::decode(aux_ivf_bytes.as_ref()).map_err(|e| {
                lance_core::Error::io(format!("IvfIndexState aux IVF decode: {e}"))
            })?)?;

        let distance_type = DistanceType::try_from(header.distance_type.as_str())?;
        let sub_index_type = SubIndexType::try_from(header.sub_index_type.as_str())?;
        let quantization_type = header.quantization_type.parse::<QuantizationType>()?;

        // Helper: parse Q::Metadata from the JSON+extra_bytes in the header,
        // then build an IvfStateEntryBox wrapping IvfIndexState<Q>.
        fn make_entry<Q: Quantization + 'static>(
            header: IvfStateHeader,
            ivf: IvfModel,
            aux_ivf: IvfModel,
            extra_bytes: bytes::Bytes,
            distance_type: DistanceType,
            sub_index_type: SubIndexType,
            quantization_type: QuantizationType,
        ) -> Result<IvfStateEntryBox>
        where
            <Q::Storage as QuantizerStorage>::Metadata:
                serde::de::DeserializeOwned + QuantizerMetadata,
        {
            let mut metadata: <Q::Storage as QuantizerStorage>::Metadata =
                serde_json::from_str(&header.quantizer_metadata_json)
                    .map_err(|e| lance_core::Error::io(format!("IvfIndexState metadata: {e}")))?;
            if !extra_bytes.is_empty() {
                metadata.parse_buffer(extra_bytes)?;
            }
            let quantizer = build_retained_quantizer::<Q>(&metadata, distance_type);
            let scratch_pool = query_scratch_pool::<Q>(
                &ivf,
                &aux_ivf,
                matches!(sub_index_type, SubIndexType::Flat),
                &metadata,
                distance_type,
            );
            Ok(IvfStateEntryBox::new(Arc::new(IvfIndexState::<Q> {
                index_file_path: header.index_file_path,
                uuid: header.uuid,
                ivf,
                aux_ivf,
                distance_type,
                sub_index_metadata: header.sub_index_metadata.into(),
                metadata,
                sub_index_type,
                quantization_type,
                index_file_size: header.index_file_size,
                aux_file_size: header.aux_file_size,
                rq_search_cache: empty_rabit_search_cache_cell(),
                scratch_pool,
                quantizer,
            })))
        }

        match quantization_type {
            QuantizationType::Flat => make_entry::<FlatQuantizer>(
                header,
                ivf,
                aux_ivf,
                extra_bytes,
                distance_type,
                sub_index_type,
                quantization_type,
            ),
            QuantizationType::FlatBin => make_entry::<FlatBinQuantizer>(
                header,
                ivf,
                aux_ivf,
                extra_bytes,
                distance_type,
                sub_index_type,
                quantization_type,
            ),
            QuantizationType::Product => make_entry::<ProductQuantizer>(
                header,
                ivf,
                aux_ivf,
                extra_bytes,
                distance_type,
                sub_index_type,
                quantization_type,
            ),
            QuantizationType::Scalar => make_entry::<ScalarQuantizer>(
                header,
                ivf,
                aux_ivf,
                extra_bytes,
                distance_type,
                sub_index_type,
                quantization_type,
            ),
            QuantizationType::Rabit => make_entry::<RabitQuantizer>(
                header,
                ivf,
                aux_ivf,
                extra_bytes,
                distance_type,
                sub_index_type,
                quantization_type,
            ),
        }
    }
}

impl<Q: Quantization + 'static> IvfStateEntry for IvfIndexState<Q> {
    fn sub_index_type(&self) -> SubIndexType {
        self.sub_index_type
    }

    fn quantization_type(&self) -> QuantizationType {
        self.quantization_type
    }

    fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    fn index_file_size(&self) -> u64 {
        self.index_file_size
    }

    fn aux_file_size(&self) -> u64 {
        self.aux_file_size
    }

    fn ivf(&self) -> &IvfModel {
        &self.ivf
    }

    fn aux_ivf(&self) -> &IvfModel {
        &self.aux_ivf
    }

    fn sub_index_metadata(&self) -> &[String] {
        &self.sub_index_metadata
    }

    fn quantizer_from_state(&self) -> Result<Quantizer> {
        if let Some(quantizer) = &self.quantizer {
            return Ok(quantizer.clone());
        }
        Q::from_metadata(&self.metadata, self.distance_type)
    }

    fn raw_rabit_metadata(
        &self,
    ) -> Option<lance_index::vector::bq::storage::RabitQuantizationMetadata> {
        (&self.metadata as &dyn std::any::Any)
            .downcast_ref::<lance_index::vector::bq::storage::RabitQuantizationMetadata>()
            .cloned()
    }

    fn query_summary(&self) -> Result<super::VectorQuerySummary> {
        let ivf_dim = self.ivf.dimension();
        let dimension = if ivf_dim != 0 {
            ivf_dim
        } else if let Some(quantizer) = &self.quantizer {
            super::quantizer_dimension(quantizer)
        } else {
            let quantizer = Q::from_metadata(&self.metadata, self.distance_type)?;
            super::quantizer_dimension(&quantizer)
        };
        Ok(super::VectorQuerySummary {
            metric: self.distance_type,
            dimension,
            sub_index_type: (self.sub_index_type, self.quantization_type),
            quantization_type: self.quantization_type,
        })
    }

    fn planning_info(&self, index_version: i32) -> Result<super::VectorSegmentPlanningInfo> {
        let owned_quantizer;
        let quantizer = match &self.quantizer {
            Some(quantizer) => quantizer,
            None => {
                owned_quantizer = Q::from_metadata(&self.metadata, self.distance_type)?;
                &owned_quantizer
            }
        };
        let ivf_dim = self.ivf.dimension();
        let dimension = if ivf_dim != 0 {
            ivf_dim
        } else {
            super::quantizer_dimension(quantizer)
        };
        let query = super::VectorQuerySummary {
            metric: self.distance_type,
            dimension,
            sub_index_type: (self.sub_index_type, self.quantization_type),
            quantization_type: quantizer.quantization_type(),
        };
        let type_id = match self.sub_index_type {
            SubIndexType::Flat => std::any::TypeId::of::<IVFIndex<FlatIndex, Q>>(),
            SubIndexType::Hnsw => std::any::TypeId::of::<IVFIndex<HNSW, Q>>(),
        };
        let model = super::VectorSegmentModelRef::from_parts(
            type_id,
            index_version,
            false,
            query,
            self.ivf.centroids_array(),
            quantizer,
        );
        Ok(super::VectorSegmentPlanningInfo {
            model,
            num_partitions: self.ivf.num_partitions(),
            partition_lengths: self.aux_ivf.lengths.clone(),
        })
    }

    #[cfg(test)]
    fn has_quantizer(&self) -> bool {
        self.quantizer.is_some()
    }

    fn serialize_state(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        let quantizer_metadata_json = serde_json::to_string(&self.metadata)
            .map_err(|e| lance_core::Error::io(format!("IvfIndexState metadata: {e}")))?;
        let extra = self.metadata.extra_metadata()?;
        let extra = extra.as_deref().unwrap_or(&[]);

        let header = IvfStateHeader {
            index_file_path: self.index_file_path.clone(),
            uuid: self.uuid.to_string(),
            distance_type: self.distance_type.to_string(),
            sub_index_metadata: self.sub_index_metadata.to_vec(),
            sub_index_type: self.sub_index_type.to_string(),
            quantization_type: self.quantization_type.to_string(),
            quantizer_metadata_json,
            index_file_size: self.index_file_size,
            aux_file_size: self.aux_file_size,
        };
        let ivf_bytes = pb::Ivf::try_from(&self.ivf)?.encode_to_vec();
        let aux_ivf_bytes = pb::Ivf::try_from(&self.aux_ivf)?.encode_to_vec();

        w.write_header(&header)?;
        w.write_raw(&ivf_bytes)?;
        w.write_raw(extra)?;
        w.write_raw(&aux_ivf_bytes)?;
        Ok(())
    }

    fn compaction_model_snapshot(&self) -> Option<super::CompactionModelSnapshot> {
        if !matches!(self.sub_index_type, SubIndexType::Flat) {
            return None;
        }
        let quantizer = match self.quantization_type {
            QuantizationType::Flat => {
                let meta = (&self.metadata as &dyn Any).downcast_ref::<FlatMetadata>()?;
                super::CompactionQuantizer::Flat { dim: meta.dim }
            }
            QuantizationType::Scalar => {
                let meta =
                    (&self.metadata as &dyn Any).downcast_ref::<ScalarQuantizationMetadata>()?;
                super::CompactionQuantizer::Scalar(meta.clone())
            }
            QuantizationType::Product => {
                let meta =
                    (&self.metadata as &dyn Any).downcast_ref::<ProductQuantizationMetadata>()?;
                super::CompactionQuantizer::product(meta)?
            }
            QuantizationType::FlatBin | QuantizationType::Rabit => return None,
        };
        Some(super::CompactionModelSnapshot {
            distance_type: self.distance_type,
            ivf_dimension: self.ivf.dimension(),
            centroids: self.ivf.centroids_array().cloned(),
            quantizer,
        })
    }

    fn reconstruct<'a>(
        &'a self,
        storage: Arc<Storage>,
        file_metadata_cache: &'a LanceCache,
        index_cache: LanceCache,
        frag_reuse_index: Option<ResolvedRemapping>,
        context: IvfOpenContext,
    ) -> BoxFuture<'a, Result<Arc<dyn VectorIndex>>> {
        Box::pin(async move {
            match self.sub_index_type {
                SubIndexType::Flat => {
                    reconstruct_typed::<FlatIndex, Q>(
                        self,
                        storage,
                        file_metadata_cache,
                        index_cache,
                        frag_reuse_index,
                        context,
                    )
                    .await
                }
                SubIndexType::Hnsw => {
                    reconstruct_typed::<HNSW, Q>(
                        self,
                        storage,
                        file_metadata_cache,
                        index_cache,
                        frag_reuse_index,
                        context,
                    )
                    .await
                }
            }
        })
    }
}

pub(crate) struct FileMetadataCacheKey;

impl CacheKey for FileMetadataCacheKey {
    type ValueType = CachedFileMetadata;
    fn type_name() -> &'static str {
        "CachedFileMetadata"
    }
    fn key(&self) -> std::borrow::Cow<'_, str> {
        "".into()
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.ivf-file-metadata-key", 1)
    }

    fn write_key(&self, _builder: &mut KeyBuilder) {}
}

/// Open a FileReader, reusing cached file metadata if available.
async fn open_reader_cached(
    scheduler: &Arc<ScanScheduler>,
    path: &Path,
    cache: &LanceCache,
    known_file_size: u64,
) -> Result<FileReader> {
    let file_cache = cache.with_key_prefix(path.as_ref());
    // CachedFileSize::new(0) == CachedFileSize::unknown(); passing the raw
    // hint directly is safe — the type already encodes 0 as "unknown".
    let cached_size = CachedFileSize::new(known_file_size);

    if let Some(cached_meta) = file_cache.get_with_key(&FileMetadataCacheKey).await {
        let file_scheduler = scheduler.open_file(path, &cached_size).await?;
        let encodings_io = Arc::new(LanceEncodingsIo::new(file_scheduler));
        FileReader::try_open_with_file_metadata(
            encodings_io,
            path.clone(),
            None,
            Arc::<DecoderPlugins>::default(),
            cached_meta,
            cache,
            FileReaderOptions::default(),
        )
        .await
    } else {
        let file_scheduler = scheduler.open_file(path, &cached_size).await?;
        let mut reader = FileReader::try_open(
            file_scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            cache,
            FileReaderOptions::default(),
        )
        .await?;
        // Reconstructions already hold decoded IVF/quantizer models in state;
        // drop retained raw global buffer copies before caching metadata and
        // returning the live reader.
        reader.clear_retained_global_buffers();
        // File metadata is store-free, so it outlives the reader opened here:
        // cache it to spare later reconstructions the footer read.
        file_cache
            .insert_with_key(&FileMetadataCacheKey, reader.metadata().clone())
            .await;
        Ok(reader)
    }
}

/// Keep the read charge through scoring when the active search has no task
/// charge. Outside a partition search the read charge ends with the load.
fn hold_for_scoring(reservation: Option<Reservation>) {
    if let (Some(reservation), Some(partition)) = (reservation, partition_memory()) {
        partition.hold_read(reservation);
    }
}

#[derive(Debug)]
pub struct PartitionEntry<S: IvfSubIndex, Q: Quantization> {
    pub index: S,
    pub storage: Q::Storage,
    partition_rows: OnceLock<Arc<RowAddrTreeMap>>,
    partition_rows_accounted: AtomicBool,
    /// Whether [`IVFIndex::cache_partition_rows`] may cache the entry whole.
    /// An entry built for one read, from a code-only entry or of a native
    /// partition's planes, sets it false: its resident columns may be views
    /// of the resident store, charged their rows' bytes (which the store's
    /// cache entry already charges) yet keeping the whole store column
    /// alive, so such an entry must never be cached.
    cache_whole_partition: bool,
    /// Memoized size of the immutable parts (this struct, the sub-index and the
    /// quantized storage): every query that prepares this partition needs its
    /// size to budget scoring chunks, and the walk over the storage's arrays
    /// costs a few microseconds per partition — measurable on a warm
    /// probe-everything query — while these never change once loaded.
    immutable_bytes: OnceLock<usize>,
    /// Memoized size of `partition_rows`, set when the coverage is built. Kept
    /// apart from `immutable_bytes` because the coverage can appear after an
    /// earlier query already memoized the size; folding it in later keeps
    /// [`Self::size_bytes`] equal to [`DeepSizeOf::deep_size_of`].
    coverage_bytes: OnceLock<usize>,
}

impl<S: IvfSubIndex, Q: Quantization> PartitionEntry<S, Q> {
    pub(super) fn new(index: S, storage: Q::Storage) -> Self {
        let storage = if S::name() == HNSW::name() {
            storage.for_graph_search()
        } else {
            storage
        };
        Self {
            index,
            storage,
            partition_rows: OnceLock::new(),
            partition_rows_accounted: AtomicBool::new(false),
            cache_whole_partition: true,
            immutable_bytes: OnceLock::new(),
            coverage_bytes: OnceLock::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn set_uncached(&mut self) {
        self.cache_whole_partition = false;
    }

    /// Immutable bytes of the partition's index and storage, excluding lazily
    /// populated partition-row coverage (`coverage_bytes`). Used as the stable
    /// scheduling weight so concurrent `cache_partition_rows` calls cannot
    /// shift chunk boundaries or `balanced_byte_ranges` splits.
    pub(super) fn immutable_size_bytes(&self) -> usize {
        *self.immutable_bytes.get_or_init(|| {
            let mut context = lance_core::deepsize::Context::new();
            std::mem::size_of::<Self>()
                + self.index.deep_size_of_children(&mut context)
                + self.storage.deep_size_of_children(&mut context)
        })
    }

    /// Bytes this entry pins in memory, equal to [`DeepSizeOf::deep_size_of`]
    /// but memoized: the immutable parts are computed on first use and the
    /// lazily built partition coverage is added once it exists.
    fn size_bytes(&self) -> usize {
        self.immutable_size_bytes() + self.coverage_bytes.get().copied().unwrap_or_default()
    }

    /// Whether the entry's storage holds memory of a resident store, which
    /// no cached entry may (see [`shares_resident_store`]); the loaders of
    /// partition entries check it in debug builds.
    fn shares_resident_store(&self) -> bool {
        self.storage
            .to_batches()
            .is_ok_and(|mut batches| batches.any(|batch| shares_resident_store(&batch)))
    }

    fn partition_rows(&self) -> Arc<RowAddrTreeMap> {
        let rows = self
            .partition_rows
            .get_or_init(|| Arc::new(self.storage.row_ids().collect()));
        self.coverage_bytes
            .get_or_init(|| rows.deep_size_of_children(&mut lance_core::deepsize::Context::new()));
        rows.clone()
    }
}

impl<S: IvfSubIndex, Q: Quantization> DeepSizeOf for PartitionEntry<S, Q> {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.index.deep_size_of_children(context)
            + self.storage.deep_size_of_children(context)
            + self
                .partition_rows
                .get()
                .map(|rows| rows.deep_size_of_children(context))
                .unwrap_or_default()
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> VectorIndexCacheEntry
    for PartitionEntry<S, Q>
{
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// Cache key for IVF partitions
#[derive(Debug)]
pub struct IVFPartitionKey<S: IvfSubIndex, Q: Quantization> {
    pub partition_id: usize,
    _marker: PhantomData<(S, Q)>,
}

// Not derived: a derive would require the sub-index and quantizer to be Clone.
impl<S: IvfSubIndex, Q: Quantization> Clone for IVFPartitionKey<S, Q> {
    fn clone(&self) -> Self {
        Self::new(self.partition_id)
    }
}

impl<S: IvfSubIndex, Q: Quantization> IVFPartitionKey<S, Q> {
    pub fn new(partition_id: usize) -> Self {
        Self {
            partition_id,
            _marker: PhantomData,
        }
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> CacheKey for IVFPartitionKey<S, Q> {
    type ValueType = PartitionEntry<S, Q>;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("ivf-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "IVFPartition"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.ivf-partition-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(S::name());
        builder.write_variant(match Q::quantization_type() {
            QuantizationType::Flat => 0,
            QuantizationType::FlatBin => 1,
            QuantizationType::Product => 2,
            QuantizationType::Scalar => 3,
            QuantizationType::Rabit => 4,
        });
        builder.write_u64(self.partition_id as u64);
    }

    fn codec() -> Option<CacheCodec> {
        super::partition_serde::partition_entry_codec::<S, Q>()
    }
}

#[derive(Debug)]
struct IVFPartitionRowsKey(usize);

impl CacheKey for IVFPartitionRowsKey {
    type ValueType = RowAddrTreeMap;

    fn key(&self) -> Cow<'_, str> {
        format!("ivf-rows-{}", self.0).into()
    }

    fn type_name() -> &'static str {
        "IVFPartitionRows"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.ivf-partition-rows", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.0 as u64);
    }
}

/// What the session opening an IVF index declares about it, passed to
/// [`IVFIndex::try_new`] and to the reconstruction from a cached
/// [`IvfIndexState`]. The default declares nothing and charges no cache.
#[derive(Debug, Clone, Default)]
pub(crate) struct IvfOpenContext {
    /// Session policy only; deliberately absent from cached index state.
    pub(crate) rabit_scan_factory: Option<Arc<dyn RabitScanFactory>>,
    /// The origin latency class the session declares for the IVF_RQ indexes
    /// it opens (`Session::index_origin_latency`), `None` when it declares
    /// none; see [`IVFIndex::origin_latency_at_open`].
    pub(crate) origin_latency_hint: Option<OriginLatencyClass>,
    /// Whether the session keeps the small columns of the IVF_RQ indexes it
    /// opens resident (`Session::index_resident_columns`), `auto` unless it
    /// sets one; `LANCE_RQ_RESIDENT_COLUMNS` set to `on` or `off` overrides
    /// it. See [`IVFIndex::resident_columns_at_open`].
    pub(crate) resident_columns: ResidentColumnsSetting,
    /// How the session plans partition reads
    /// (`Session::ivf_request_planner`), `None` to read each partition on its
    /// own; `LANCE_IVF_REQUEST_PLANNER` overrides it. See
    /// [`request_planning::request_planner_at_open`].
    pub(crate) request_planner: Option<RequestPlannerConfig>,
    /// The cache pool for immutable index files, without dataset or fragment
    /// reuse translation. Physical file keys scope raw entries and charge
    /// resident stores (see [`ResidentColumns::in_index_cache`]), so snapshots
    /// and shallow clones can share them. `None` keeps the
    /// store charged nowhere, shared with the file's other live indexes.
    pub(crate) file_cache: Option<LanceCache>,
    /// An index from an external base is a shared consumer of its physical file.
    pub(crate) file_owner: Option<CacheEntryOwner>,
    /// A strong reference acquired before opening the index can evict the
    /// cached store. Dropped if the index does not use resident columns.
    pub(crate) resident_columns_handle: Option<ResidentColumns>,
    /// The opening query's I/O stats, which a load of the resident store in
    /// a reconstruction from a cached [`IvfIndexState`] adds to; `None` when
    /// the opener records none. [`IVFIndex::try_new`] ignores it: its own
    /// scheduler records the load with the rest of the open's I/O
    /// ([`VectorIndex::open_io_stats`]).
    pub(crate) io_stats: Option<IoStats>,
    /// Times the reads of [`IVFIndex::try_new_with_readers`] for the opening
    /// query. The caller attaches it to the readers and closes it once the
    /// index is open; `None` when nothing times the open.
    pub(crate) open_timings: Option<Arc<OpenReadTimings>>,
    /// Unconditionally suppress resident-column store checks and loads during
    /// compatibility-only or maintenance-inspection opens, even when
    /// `LANCE_RQ_RESIDENT_COLUMNS=on` is set in the environment.
    pub(crate) disable_resident_columns: bool,
    /// Run fallible `storage.quantizer()?` validation before type erasure so
    /// compatibility/inspection opens fail immediately instead of panicking in
    /// `VectorIndex::quantizer()` on malformed quantizer metadata (e.g.,
    /// `IVF_HNSW_RQ` with `num_bits = 0`).
    pub(crate) validate_quantizer_at_open: bool,
}

impl IvfOpenContext {
    fn bind_file_cache<Q: Quantization>(
        &mut self,
        index_cache: &LanceCache,
        store_prefix: &str,
        aux_path: &Path,
    ) -> WeakLanceCache {
        // Both the resident columns and the raw entries must share one
        // registration. Their cache keys stay in their original namespaces.
        if Q::quantization_type() == QuantizationType::Rabit
            && let Some(cache) = self.file_cache.take()
        {
            self.file_cache =
                Some(cache.with_index_file_owner(store_prefix, aux_path.as_ref(), self.file_owner));
        }
        WeakLanceCache::from(
            &self
                .file_cache
                .as_ref()
                .unwrap_or(index_cache)
                .with_key_prefix(store_prefix)
                .with_key_prefix(aux_path.as_ref()),
        )
    }
}

/// The key of the auxiliary (storage) file of index `uuid` in `index_dir`
/// on `storage`, which IVF_RQ runtime handles, the resident store and
/// the lazy scan's far gather pools, are shared by.
pub(crate) fn aux_file_key(storage: &Storage, index_dir: &Path, uuid: &Uuid) -> IndexFileKey {
    let uuid = uuid.to_string();
    let aux_path = index_dir
        .clone()
        .join(uuid.as_str())
        .join(INDEX_AUXILIARY_FILE_NAME);
    IndexFileKey::new(&uuid, &storage.store_prefix, aux_path.as_ref())
}

/// Warn, once per process, that `LANCE_RQ_RESIDENT_COLUMNS=on` keeps a
/// resident store that the index cache charges `charge` bytes for, more than
/// its largest admissible entry, `max_entry_bytes`. Index handles keep this
/// allocation alive independently of cache capacity.
fn warn_resident_store_oversize(charge: u64, max_entry_bytes: Option<u64>) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        log::warn!(
            "LANCE_RQ_RESIDENT_COLUMNS=on keeps a resident store the index cache charges \
             {charge} bytes for, exceeding its {max_entry_bytes:?} byte entry limit; \
             live index handles retain this memory outside the cache"
        );
    });
}

/// IVF Index.
#[derive(Debug)]
pub struct IVFIndex<S: IvfSubIndex + 'static, Q: Quantization + 'static> {
    /// Local display path (via `to_local_path`), used for statistics.
    uri: String,
    /// Object-store path to the index file (forward-slash separated).
    /// Used by `cacheable_state()` for cross-platform reconstruction.
    index_path: String,
    uuid: Uuid,

    /// Ivf model
    ivf: IvfModel,

    reader: FileReader,
    /// Narrowed read of the index file, when the sub-index declares that
    /// [`IvfSubIndex::load`] consumes only part of what it writes. `None` reads
    /// every column. Built once here because it is fallible and only depends on
    /// the file schema.
    read_projection: Option<ReaderProjection>,
    sub_index_metadata: Arc<[String]>,
    storage: IvfQuantizationStorage<Q>,
    partition_payload_bytes: OnceLock<Option<Vec<u64>>>,

    distance_type: DistanceType,

    index_cache: WeakLanceCache,
    /// Immutable planes and code-only entries, independent of FRI translation.
    raw_cache: WeakLanceCache,

    io_parallelism: usize,
    /// Cumulative I/O performed while opening this index (file footers, IVF
    /// centroids, quantization metadata).  Captured once in `try_new`; exposed
    /// via [`VectorIndex::open_io_stats`] so the opening query can attribute the
    /// one-time open cost to its plan metrics.
    open_io_stats: ScanStats,
    scratch_pool: Arc<QueryScratchPool>,
    use_query_residual: bool,
    use_residual_scratch: bool,
    rq_search_cache: Option<Arc<RabitSearchCache>>,
    prepared_partitions: Arc<PreparedPartitionTracker>,
    rabit_scan: Option<Arc<dyn RabitScan>>,
    /// Latency class of reads from the index's files, resolved when the
    /// index opens; the storage carries the same class.
    origin_latency: OriginLatencyClass,
    /// Plans the reads of the partitions a search loads together, resolved
    /// when the index opens; `None` loads each partition on its own. See
    /// [`request_planning`].
    request_planner: Option<Arc<RequestPlanner>>,
    _marker: PhantomData<(S, Q)>,
}

impl<S: IvfSubIndex, Q: Quantization> DeepSizeOf for IVFIndex<S, Q> {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // `Uuid` is a fixed 16-byte struct with no heap children, so contributes 0.
        self.uri.deep_size_of_children(context)
            + self.index_path.deep_size_of_children(context)
            + self.ivf.deep_size_of_children(context)
            + self.sub_index_metadata.deep_size_of_children(context)
            + self.storage.deep_size_of_children(context)
            + self
                .partition_payload_bytes
                .get()
                .map_or(0, |bytes| bytes.deep_size_of_children(context))
            + self.scratch_pool.deep_size_of_children(context)
            + self
                .rq_search_cache
                .as_ref()
                .map(|cache| cache.estimated_memory_bytes())
                .unwrap_or_default()
        // Skipping session since it is a weak ref
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization> IVFIndex<S, Q> {
    fn read_projection(reader: &FileReader) -> Result<Option<ReaderProjection>> {
        S::read_columns()
            .map(|columns| {
                lance_file::versions::reader_projection_from_column_names(
                    reader.metadata().version(),
                    reader.schema(),
                    columns,
                )
            })
            .transpose()
    }

    async fn cache_partition_rows(
        index_cache: &WeakLanceCache,
        partition_id: usize,
        partition: &Arc<PartitionEntry<S, Q>>,
    ) -> Result<Arc<RowAddrTreeMap>> {
        if Q::quantization_type() == QuantizationType::Product || !partition.cache_whole_partition {
            let partition = partition.clone();
            let reservation = partition_memory();
            return index_cache
                .get_or_insert_with_key(IVFPartitionRowsKey(partition_id), || async move {
                    spawn_cpu(move || {
                        let _reservation = reservation;
                        let partition = partition;
                        #[cfg(test)]
                        if let Some((entered_tx, release_rx)) =
                            take_cache_partition_rows_cpu_hook(partition_id)
                        {
                            let _ = entered_tx.send(());
                            let _ = release_rx.recv();
                        }
                        Ok(partition.storage.row_ids().collect())
                    })
                    .await
                })
                .await;
        }
        let rows = partition.partition_rows();
        if partition.cache_whole_partition
            && !partition.partition_rows_accounted.load(Ordering::Acquire)
        {
            debug_assert!(
                !partition.shares_resident_store(),
                "partition {partition_id} would be cached with memory of a resident store"
            );
            let cache_key = IVFPartitionKey::<S, Q>::new(partition_id);
            if index_cache
                .insert_with_key(&cache_key, partition.clone())
                .await
            {
                partition
                    .partition_rows_accounted
                    .store(true, Ordering::Release);
            }
        }
        Ok(rows)
    }

    async fn prefilter_for_partition(
        index_cache: &WeakLanceCache,
        partition_id: usize,
        partition: &Arc<PartitionEntry<S, Q>>,
        pre_filter: Arc<dyn PreFilter>,
    ) -> Result<Arc<dyn PreFilter>> {
        if pre_filter.is_empty() {
            return Ok(Arc::new(NoFilter));
        }
        if !pre_filter.needs_partition_row_ids() {
            return Ok(pre_filter);
        }
        let rows = Self::cache_partition_rows(index_cache, partition_id, partition).await?;
        if pre_filter.is_empty_for(rows.as_ref()) {
            Ok(Arc::new(NoFilter))
        } else {
            Ok(pre_filter)
        }
    }

    fn use_query_residual(
        storage: &IvfQuantizationStorage<Q>,
        distance_type: DistanceType,
    ) -> bool {
        if Q::quantization_type() == QuantizationType::Rabit
            && let Ok(Quantizer::Rabit(rq)) = storage.quantizer()
        {
            return rq.metadata_ref().query_estimator == RabitQueryEstimator::ResidualQuery;
        }
        Q::use_residual(distance_type)
    }

    fn build_rq_search_cache(
        ivf: &IvfModel,
        storage: &IvfQuantizationStorage<Q>,
    ) -> Result<Option<Arc<RabitSearchCache>>> {
        // HNSW walks its graph without the flat raw-query scan state.
        if Q::quantization_type() != QuantizationType::Rabit || S::name() == HNSW::name() {
            return Ok(None);
        }
        let Quantizer::Rabit(rq) = storage.quantizer()? else {
            return Ok(None);
        };
        if rq.metadata_ref().query_estimator != RabitQueryEstimator::RawQuery {
            return Ok(None);
        }
        let centroids = ivf
            .centroids_array()
            .ok_or_else(|| Error::index("IVF_RQ raw-query search requires centroids"))?;
        // Validate centroids and rotation payload at open time for all RawQuery
        // metrics so malformed indexes fail on open and lazy Dot rotation is infallible.
        rq.validate_centroid_rotation(centroids)?;
        if storage.distance_type() != DistanceType::Dot {
            // Cosine and L2 raw-query factor calculation never reads rotated centroids.
            return Ok(None);
        }
        Ok(Some(Arc::new(RabitSearchCache::new_lazy(
            rq,
            centroids.clone(),
        ))))
    }

    fn rq_search_cache_from_state(
        state: &IvfIndexState<Q>,
        storage: &IvfQuantizationStorage<Q>,
    ) -> Result<Option<Arc<RabitSearchCache>>> {
        let mut cache = state
            .rq_search_cache
            .lock()
            .map_err(|_| Error::internal("RQ search cache lock was poisoned".to_string()))?;
        if let Some(cache) = cache.as_ref() {
            return Ok(cache.clone());
        }
        let built = Self::build_rq_search_cache(&state.ivf, storage)?;
        *cache = Some(built.clone());
        Ok(built)
    }

    fn prepare_rq_raw_query_context(
        &self,
        query: &ArrayRef,
    ) -> Result<Option<Arc<RabitRawQueryContext>>> {
        if Q::quantization_type() != QuantizationType::Rabit
            || self.use_query_residual
            || S::name() == HNSW::name()
        {
            return Ok(None);
        }
        let Quantizer::Rabit(rq) = self.storage.quantizer()? else {
            return Ok(None);
        };
        if rq.metadata_ref().query_estimator != RabitQueryEstimator::RawQuery {
            return Ok(None);
        }
        Ok(Some(Arc::new(
            rq.metadata_ref()
                .prepare_raw_query_context(query.as_ref())?,
        )))
    }

    /// Overlap the partition read with prefilter readiness, then apply its mask.
    #[allow(clippy::too_many_arguments)]
    async fn prepare_partition(
        &self,
        partition_id: usize,
        query: Arc<Query>,
        dist_q_c: f32,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        raw_query_context: Option<Arc<RabitRawQueryContext>>,
        wait_for_prefilter: bool,
        load: impl Future<Output = Result<Arc<PartitionEntry<S, Q>>>>,
    ) -> Result<PreparedPartitionSearch<S, Q>> {
        let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionPrepare);
        let prefilter_ready = async {
            if wait_for_prefilter {
                let _wait_timer = IndexTimer::new(metrics, IndexTiming::PrefilterWait);
                pre_filter.wait_for_ready().await
            } else {
                Ok(())
            }
        };
        let (part_entry, ()) = tokio::try_join!(load, prefilter_ready)?;
        let pre_filter =
            Self::prefilter_for_partition(&self.index_cache, partition_id, &part_entry, pre_filter)
                .await?;
        Ok(self.prepared_search(
            partition_id,
            query,
            dist_q_c,
            pre_filter,
            raw_query_context,
            part_entry,
        ))
    }

    fn prepared_search(
        &self,
        partition_id: usize,
        query: Arc<Query>,
        dist_q_c: f32,
        pre_filter: Arc<dyn PreFilter>,
        raw_query_context: Option<Arc<RabitRawQueryContext>>,
        part_entry: Arc<PartitionEntry<S, Q>>,
    ) -> PreparedPartitionSearch<S, Q> {
        PreparedPartitionSearch {
            query,
            dist_q_c,
            pre_filter,
            partition_id,
            partition_centroid: self.ivf.centroid(partition_id),
            rq_search_cache: self.rq_search_cache.clone(),
            raw_query_context,
            part_entry,
            scheduling_bytes: None,
            use_query_residual: self.use_query_residual,
            use_residual_scratch: self.use_residual_scratch,
            _in_flight: self.prepared_partitions.track(),
            _marker: PhantomData,
        }
    }

    fn query_context_for_scratch<'a>(
        use_query_residual: bool,
        use_residual_scratch: bool,
        partition_id: usize,
        partition_centroid: Option<&'a ArrayRef>,
        rotated_partition_centroid: Option<&'a [f32]>,
        raw_query_context: Option<&'a RabitRawQueryContext>,
    ) -> Result<Option<QueryResidual<'a>>> {
        if use_residual_scratch {
            let partition_centroid = partition_centroid.ok_or_else(|| {
                Error::index(format!("partition centroid {partition_id} does not exist"))
            })?;
            Ok(Some(QueryResidual::Centroid(partition_centroid.as_ref())))
        } else if !use_query_residual
            && (rotated_partition_centroid.is_some() || raw_query_context.is_some())
        {
            Ok(Some(QueryResidual::RabitRawQuery {
                rotated_centroid: rotated_partition_centroid,
                query: raw_query_context,
            }))
        } else {
            Ok(None)
        }
    }

    fn preprocess_partition_query(
        use_query_residual: bool,
        use_residual_scratch: bool,
        partition_id: usize,
        partition_centroid: Option<&ArrayRef>,
        query: &Query,
    ) -> Result<Query> {
        let mut query = query.clone();
        query.key = Self::preprocess_partition_query_key(
            use_query_residual,
            use_residual_scratch,
            partition_id,
            partition_centroid,
            query.key,
        )?;
        Ok(query)
    }

    fn preprocess_partition_query_owned(
        use_query_residual: bool,
        use_residual_scratch: bool,
        partition_id: usize,
        partition_centroid: Option<&ArrayRef>,
        mut query: Query,
    ) -> Result<Query> {
        query.key = Self::preprocess_partition_query_key(
            use_query_residual,
            use_residual_scratch,
            partition_id,
            partition_centroid,
            query.key,
        )?;
        Ok(query)
    }

    /// Residualize the query key for one partition when residual scratch is off.
    /// With residual scratch the key is left as-is and the residual is applied
    /// inside the distance calculator, so this is a no-op Arc clone of `key`.
    fn preprocess_partition_query_key(
        use_query_residual: bool,
        use_residual_scratch: bool,
        partition_id: usize,
        partition_centroid: Option<&ArrayRef>,
        key: ArrayRef,
    ) -> Result<ArrayRef> {
        if use_query_residual {
            let partition_centroid = partition_centroid.ok_or_else(|| {
                Error::index(format!("partition centroid {partition_id} does not exist"))
            })?;
            if use_residual_scratch {
                return Ok(key);
            }
            return Ok(sub(&key, partition_centroid)?);
        }
        Ok(key)
    }

    fn query_centroid_distance(&self, partition_id: usize, query: &Query) -> Result<f32> {
        if partition_id >= self.ivf.num_partitions() {
            return Err(Error::index(format!(
                "partition {partition_id} is out of range for an IVF index with {} partitions",
                self.ivf.num_partitions()
            )));
        }
        let centroid = self.ivf.centroid(partition_id).ok_or_else(|| {
            Error::index(format!("partition centroid {partition_id} does not exist"))
        })?;
        let centroid = FixedSizeListArray::try_new_from_values(
            centroid.clone(),
            i32::try_from(centroid.len()).map_err(|_| {
                Error::index(format!(
                    "partition centroid {partition_id} has unsupported dimension {}",
                    centroid.len()
                ))
            })?,
        )?;
        let distance_type = if self.distance_type == DistanceType::Cosine {
            DistanceType::L2
        } else {
            self.distance_type
        };
        let distances = distance_type.batch(query.key.as_ref(), &centroid)?;
        Ok(distances.value(0))
    }

    fn use_residual_scratch(ivf: &IvfModel, use_query_residual: bool) -> bool {
        Q::quantization_type() == QuantizationType::Rabit
            && use_query_residual
            && ivf
                .centroids_array()
                .map(|centroids| centroids.value_type() == DataType::Float32)
                .unwrap_or(false)
    }

    /// Create a new IVF index.
    #[cfg(test)]
    pub(crate) fn index_reader_retained_global_buffers_len(&self) -> usize {
        self.reader.metadata().retained_global_buffers.len()
    }

    #[cfg(test)]
    pub(crate) fn storage_reader_retained_global_buffers_len(&self) -> usize {
        self.storage
            .reader()
            .metadata()
            .retained_global_buffers
            .len()
    }

    #[cfg(test)]
    pub(crate) fn has_rq_search_cache(&self) -> bool {
        self.rq_search_cache.is_some()
    }

    #[cfg(test)]
    pub(crate) fn rq_search_cache_initialized_slots(&self) -> usize {
        self.rq_search_cache
            .as_ref()
            .map(|c| {
                c.rotated_centroids
                    .iter()
                    .filter(|slot| slot.get().is_some())
                    .count()
            })
            .unwrap_or(0)
    }

    /// Create a new IVF index.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn try_new(
        storage: Arc<Storage>,
        index_dir: Path,
        uuid: Uuid,
        frag_reuse_index: Option<ResolvedRemapping>,
        file_metadata_cache: &LanceCache,
        index_cache: LanceCache,
        file_sizes: std::collections::HashMap<String, u64>,
        context: IvfOpenContext,
    ) -> Result<Self> {
        let uuid_str = uuid.to_string();
        let uri = index_dir
            .clone()
            .join(uuid_str.as_str())
            .join(INDEX_FILE_NAME);
        let aux_path = index_dir
            .clone()
            .join(uuid_str.as_str())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
        let scheduler = ScanScheduler::new(storage.clone(), scheduler_config);

        let cached_size = file_sizes
            .get(INDEX_FILE_NAME)
            .map(|&size| CachedFileSize::new(size))
            .unwrap_or_else(CachedFileSize::unknown);
        let aux_cached_size = file_sizes
            .get(INDEX_AUXILIARY_FILE_NAME)
            .map(|&size| CachedFileSize::new(size))
            .unwrap_or_else(CachedFileSize::unknown);
        let (index_reader, storage_reader) = tokio::try_join!(
            async {
                FileReader::try_open(
                    scheduler.open_file(&uri, &cached_size).await?,
                    None,
                    Arc::<DecoderPlugins>::default(),
                    file_metadata_cache,
                    FileReaderOptions::default(),
                )
                .await
            },
            async {
                FileReader::try_open(
                    scheduler.open_file(&aux_path, &aux_cached_size).await?,
                    None,
                    Arc::<DecoderPlugins>::default(),
                    file_metadata_cache,
                    FileReaderOptions::default(),
                )
                .await
            }
        )?;
        Self::try_new_with_readers(
            storage,
            index_dir,
            uuid,
            frag_reuse_index,
            file_metadata_cache,
            index_cache,
            scheduler,
            index_reader,
            storage_reader,
            context,
        )
        .await
    }

    /// Create a new IVF index from pre-opened `index.idx` and `auxiliary.idx`
    /// readers sharing `scheduler`.
    #[instrument(
        name = "ivf_index_initialize",
        target = TRACE_IO_EVENTS,
        level = "info",
        skip_all,
        fields(index_reader_us, model_read_us, model_decode_us, quantizer_open_us,
            resident_open_us, query_state_us, scheduler_requests, scheduler_bytes)
    )]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn try_new_with_readers(
        storage: Arc<Storage>,
        index_dir: Path,
        uuid: Uuid,
        frag_reuse_index: Option<ResolvedRemapping>,
        file_metadata_cache: &LanceCache,
        index_cache: LanceCache,
        scheduler: Arc<ScanScheduler>,
        mut index_reader: FileReader,
        storage_reader: FileReader,
        mut context: IvfOpenContext,
    ) -> Result<Self> {
        // Consecutive wall intervals include time awaiting their futures. Keep counters
        // on the initialization span so segment fanout does not multiply phase spans.
        // A filtered instrumented future runs in its caller's span.
        let span = Some(tracing::Span::current()).filter(|span| {
            span.metadata().is_some_and(|meta| {
                meta.target() == TRACE_IO_EVENTS && meta.name() == "ivf_index_initialize"
            })
        });
        let record_phases = span.is_some();
        let mut checkpoint = record_phases.then(Instant::now);
        let finish_phase = |field: &'static str, checkpoint: &mut Option<Instant>| {
            if let (Some(span), Some(last)) = (&span, checkpoint.as_mut()) {
                let now = Instant::now();
                span.record(
                    field,
                    i64::try_from((now - *last).as_micros()).unwrap_or(i64::MAX),
                );
                *last = now;
            }
        };
        let io_parallelism = storage.io_parallelism();
        let origin_latency = Self::origin_latency_at_open(&storage, context.origin_latency_hint)?;
        let request_planner = request_planning::request_planner_at_open(
            io_parallelism,
            context.request_planner.as_ref(),
        )?;
        let uuid_str = uuid.to_string();
        let aux_path = index_dir
            .clone()
            .join(uuid_str.as_str())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let index_file = aux_file_key(&storage, &index_dir, &uuid);
        let block_size = storage.block_size();
        let raw_cache =
            context.bind_file_cache::<Q>(&index_cache, &storage.store_prefix, &aux_path);
        let row_address_cache = WeakLanceCache::from(
            &index_cache
                .with_key_prefix(&storage.store_prefix)
                .with_key_prefix(aux_path.as_ref()),
        );
        let uri = index_dir
            .clone()
            .join(uuid_str.as_str())
            .join(INDEX_FILE_NAME);

        let index_metadata: IndexMetadata = serde_json::from_str(
            index_reader
                .schema()
                .metadata
                .get(INDEX_METADATA_SCHEMA_KEY)
                .ok_or(Error::index(format!("{} not found", DISTANCE_TYPE_KEY)))?
                .as_str(),
        )?;
        let distance_type = DistanceType::try_from(index_metadata.distance_type.as_str())?;

        let ivf_pos = index_reader
            .schema()
            .metadata
            .get(IVF_METADATA_KEY)
            .ok_or(Error::index(format!("{} not found", IVF_METADATA_KEY)))?
            .parse()
            .map_err(|e| Error::index(format!("Failed to decode IVF position: {}", e)))?;
        let sub_index_metadata = index_reader
            .schema()
            .metadata
            .get(S::metadata_key())
            .ok_or(Error::index(format!("{} not found", S::metadata_key())))?;
        let sub_index_metadata: Vec<String> = serde_json::from_str(sub_index_metadata)?;
        finish_phase("index_reader_us", &mut checkpoint);

        let ((ivf_pb_bytes, model_read_us), (storage, quantizer_open_us)) = tokio::try_join!(
            async {
                let start = record_phases.then(Instant::now);
                let bytes = index_reader.read_global_buffer(ivf_pos).await?;
                let elapsed_us =
                    start.map(|s| i64::try_from(s.elapsed().as_micros()).unwrap_or(i64::MAX));
                Ok::<_, Error>((bytes, elapsed_us))
            },
            async move {
                let start = record_phases.then(Instant::now);
                let storage = match frag_reuse_index {
                    Some(ResolvedRemapping::V0 { remapper, .. }) => {
                        IvfQuantizationStorage::try_new_with_remapper(
                            storage_reader,
                            Some(remapper),
                        )
                        .await?
                    }
                    Some(ResolvedRemapping::V1Translate { remapper, .. }) => {
                        IvfQuantizationStorage::try_new_with_remapper(storage_reader, None)
                            .await?
                            .with_row_id_remapping(remapper)
                    }
                    // An untouched segment on a tagged dataset decodes the original
                    // way, with no remapper.
                    Some(ResolvedRemapping::V1Identity) | None => {
                        IvfQuantizationStorage::try_new_with_remapper(storage_reader, None).await?
                    }
                };
                let elapsed_us =
                    start.map(|s| i64::try_from(s.elapsed().as_micros()).unwrap_or(i64::MAX));
                Ok::<_, Error>((storage, elapsed_us))
            }
        )?;
        // Drop retained global buffer bytes from the live index reader now that
        // the IVF protobuf has been fetched (storage_reader already cleared its
        // retained buffers inside `IvfQuantizationStorage::try_new_with_remapper`).
        index_reader.clear_retained_global_buffers();
        if let Some(span) = &span {
            if let Some(us) = model_read_us {
                span.record("model_read_us", us);
            }
            if let Some(us) = quantizer_open_us {
                span.record("quantizer_open_us", us);
            }
        }
        if let Some(last) = &mut checkpoint {
            *last = Instant::now();
        }
        let ivf = IvfModel::try_from(pb::Ivf::decode(ivf_pb_bytes)?)?;
        finish_phase("model_decode_us", &mut checkpoint);
        let validate_quantizer_at_open = context.validate_quantizer_at_open;
        let admission = if context.disable_resident_columns {
            ResidentColumnsSetting::Off
        } else {
            Self::resident_columns_at_open(
                &storage,
                context.file_cache.as_ref(),
                context.resident_columns,
            )?
        };
        // A graph walks whole partitions, so it stays off the plane scan.
        let rabit_scan = if S::name() != HNSW::name() && storage.supports_rabit_planes() {
            context
                .rabit_scan_factory
                .as_ref()
                .map(|factory| factory.create(&index_file, origin_latency))
                .transpose()?
        } else {
            None
        };
        let resident_columns = resident_layout::keep_resident::<S, Q>(
            admission,
            &storage,
            ivf.num_partitions(),
            origin_latency,
            rabit_scan.as_deref(),
            block_size,
        );
        let open_timings = context
            .open_timings
            .clone()
            .map(|timings| IoStats::with_recorder(timings));
        let resident_store =
            Self::resident_store_at_open(resident_columns, &index_file, context).await?;
        let storage = storage
            .with_row_address_cache(row_address_cache)
            .with_origin_latency(origin_latency)
            .with_resident_columns(resident_store)
            .with_resident_columns_enabled(resident_columns)
            .with_entry_columns(Self::entry_columns_at_open()?);
        // Load the store before any read needs it. The scheduler records the
        // load's requests with the rest of the open's I/O, so the load adds
        // only its timings to the query.
        storage.load_resident_store(open_timings.as_ref()).await?;
        finish_phase("resident_open_us", &mut checkpoint);

        // Cache file metadata so reconstructions from IvfIndexState can skip
        // footer reads.
        file_metadata_cache
            .with_key_prefix(uri.as_ref())
            .insert_with_key(&FileMetadataCacheKey, index_reader.metadata().clone())
            .await;
        file_metadata_cache
            .with_key_prefix(aux_path.as_ref())
            .insert_with_key(&FileMetadataCacheKey, storage.reader().metadata().clone())
            .await;

        let scratch_pool = query_scratch_pool::<Q>(
            &ivf,
            storage.ivf(),
            S::name() == FlatIndex::name(),
            storage.metadata(),
            distance_type,
        );
        let use_query_residual = Self::use_query_residual(&storage, distance_type);
        let use_residual_scratch = Self::use_residual_scratch(&ivf, use_query_residual);
        let rq_search_cache = Self::build_rq_search_cache(&ivf, &storage)?;
        if validate_quantizer_at_open {
            let _ = storage.quantizer()?;
        }

        // The scheduler is freshly created above and, at this point, has served
        // only the open-time reads (file footers, IVF centroids, quantization
        // metadata, and the resident store's load) -- partition reads happen
        // later, during queries.  So its cumulative stats are exactly the
        // one-time index-open I/O.
        let open_io_stats = scheduler.stats();

        let read_projection = Self::read_projection(&index_reader)?;
        finish_phase("query_state_us", &mut checkpoint);
        if let Some(span) = span {
            span.record(
                "scheduler_requests",
                i64::try_from(open_io_stats.requests).unwrap_or(i64::MAX),
            );
            span.record(
                "scheduler_bytes",
                i64::try_from(open_io_stats.bytes_read).unwrap_or(i64::MAX),
            );
        }
        Ok(Self {
            uri: to_local_path(&uri),
            index_path: uri.as_ref().to_string(),
            uuid,
            scratch_pool,
            use_query_residual,
            use_residual_scratch,
            rq_search_cache,
            ivf,
            reader: index_reader,
            read_projection,
            storage,
            sub_index_metadata: sub_index_metadata.into(),
            partition_payload_bytes: OnceLock::new(),
            distance_type,
            index_cache: WeakLanceCache::from(&index_cache),
            raw_cache,
            io_parallelism,
            open_io_stats,
            prepared_partitions: Arc::default(),
            rabit_scan,
            origin_latency,
            request_planner,
            _marker: PhantomData,
        })
    }

    /// Probe query compatibility for a current-format IVF segment using pre-opened
    /// `index.idx` and `auxiliary.idx` readers WITHOUT downloading the IVF centroid
    /// tensor.
    ///
    /// Preserves 1-to-1 parity with [`Self::try_new_with_readers`] across every
    /// fallible open-time check (origin latency, request planner, index/sub-index
    /// metadata JSON, sub-index read projection, entry columns, `auxiliary.idx`
    /// storage & quantizer decode, `rabit_scan_factory`, unconditional
    /// `storage.quantizer()?`, and RawQuery RQ centroid-rotation validation via
    /// a zero-row typed `FixedSizeListArray`). Only `resident_columns_at_open` /
    /// `load_resident_store` is intentionally suppressed during compatibility
    /// probing.
    ///
    /// Returns `Ok(None)` when header-only probing cannot prove equivalence
    /// (e.g., `dimension == 0`, deprecated v1 float centroids, `Bfloat16`,
    /// alternate protobuf ordering, oversized prefix > 8 MiB, or oversized
    /// auxiliary metadata > 16 MiB), signaling the caller to fall back
    /// sequentially to Tier 2.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn probe_query_compatibility_from_readers(
        storage: Arc<Storage>,
        index_dir: &Path,
        uuid: &Uuid,
        index_file_scheduler: &FileScheduler,
        index_reader: &FileReader,
        storage_reader: FileReader,
        context: &IvfOpenContext,
    ) -> Result<Option<super::compatibility::VectorQueryCompatibility>> {
        const MAX_CONCURRENT_AUX_META_BYTES: u64 = 16 * 1024 * 1024;

        let io_parallelism = storage.io_parallelism();
        let origin_latency = Self::origin_latency_at_open(&storage, context.origin_latency_hint)?;
        let _ = request_planning::request_planner_at_open(
            io_parallelism,
            context.request_planner.as_ref(),
        )?;
        let index_file = aux_file_key(&storage, index_dir, uuid);

        let index_metadata: IndexMetadata = serde_json::from_str(
            index_reader
                .schema()
                .metadata
                .get(INDEX_METADATA_SCHEMA_KEY)
                .ok_or(Error::index(format!("{} not found", DISTANCE_TYPE_KEY)))?
                .as_str(),
        )?;
        let distance_type = DistanceType::try_from(index_metadata.distance_type.as_str())?;

        let ivf_pos: usize = index_reader
            .schema()
            .metadata
            .get(IVF_METADATA_KEY)
            .ok_or(Error::index(format!("{} not found", IVF_METADATA_KEY)))?
            .parse()
            .map_err(|e| Error::index(format!("Failed to decode IVF position: {}", e)))?;
        let Some(ivf_buffer) = index_reader.metadata().file_buffers.get(ivf_pos) else {
            return Err(Error::index(format!(
                "IVF global buffer index {ivf_pos} out of bounds (file has {} global buffers)",
                index_reader.metadata().file_buffers.len()
            )));
        };

        let sub_index_metadata = index_reader
            .schema()
            .metadata
            .get(S::metadata_key())
            .ok_or(Error::index(format!("{} not found", S::metadata_key())))?;
        let _: Vec<String> = serde_json::from_str(sub_index_metadata)?;
        let _ = Self::read_projection(index_reader)?;
        let _ = Self::entry_columns_at_open()?;

        // Check auxiliary global-buffer sizes BEFORE decoding `auxiliary.idx` so
        // oversized aux buffers route sequentially to Tier 2 instead of
        // allocating concurrently.
        let aux_schema = storage_reader.schema();
        let aux_ivf_pos: usize = aux_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .ok_or(Error::index(format!("{} not found", IVF_METADATA_KEY)))?
            .parse()
            .map_err(|e| Error::index(format!("Failed to decode IVF metadata: {}", e)))?;
        let mut aux_meta_strs: Vec<String> = serde_json::from_str(
            aux_schema
                .metadata
                .get(STORAGE_METADATA_KEY)
                .ok_or(Error::index(format!("{} not found", STORAGE_METADATA_KEY)))?
                .as_str(),
        )?;
        let aux_meta_str = aux_meta_strs
            .pop()
            .ok_or(Error::index("metadata is empty".to_string()))?;
        let aux_meta: Q::Metadata = serde_json::from_str(&aux_meta_str)?;
        let aux_buffers = &storage_reader.metadata().file_buffers;
        let aux_ivf_size = aux_buffers.get(aux_ivf_pos).map(|b| b.size).unwrap_or(0);
        let aux_quant_size = aux_meta
            .buffer_index()
            .and_then(|pos| aux_buffers.get(pos as usize))
            .map(|b| b.size)
            .unwrap_or(0);
        if aux_ivf_size.saturating_add(aux_quant_size) > MAX_CONCURRENT_AUX_META_BYTES {
            return Ok(None);
        }

        let Some(shape) =
            super::shape::probe_ivf_header_shape(index_file_scheduler, ivf_buffer).await?
        else {
            return Ok(None);
        };

        // Run the exact existing storage decoder (no partition reads, no resident
        // column load, no cache admission).
        let storage =
            IvfQuantizationStorage::<Q>::try_new_with_remapper(storage_reader, None).await?;
        if S::name() != HNSW::name() && storage.supports_rabit_planes() {
            let _ = context
                .rabit_scan_factory
                .as_ref()
                .map(|factory| factory.create(&index_file, origin_latency))
                .transpose()?;
        }

        // Unconditionally validate quantizer metadata on EVERY subtype (even
        // when `retain_quantizer_for_partition_storage()` is false or for HNSW).
        let quantizer = storage.quantizer()?;
        if Q::quantization_type() == QuantizationType::Rabit
            && S::name() != HNSW::name()
            && let Quantizer::Rabit(rq) = &quantizer
            && rq.metadata_ref().query_estimator == RabitQueryEstimator::RawQuery
        {
            shape
                .partitions
                .checked_mul(shape.dimension)
                .ok_or_else(|| Error::invalid_input("Centroid array dimensions overflow usize"))?;
            let dim_i32 = i32::try_from(shape.dimension).map_err(|_| {
                Error::invalid_input(format!("Vector dimension exceeds i32: {}", shape.dimension))
            })?;
            let empty_values = arrow_array::new_empty_array(&shape.centroid_value_type);
            let zero_row_centroids = FixedSizeListArray::try_new(
                Arc::new(Field::new("item", shape.centroid_value_type.clone(), true)),
                dim_i32,
                empty_values,
                None,
            )?;
            rq.validate_centroid_rotation(&zero_row_centroids)?;
        }

        let sub_index_type = (S::name().try_into()?, Q::quantization_type());
        let quantizer_type = quantizer.quantization_type();
        drop(storage);

        Ok(Some(super::compatibility::VectorQueryCompatibility::new(
            distance_type,
            shape.dimension,
            sub_index_type,
            quantizer_type,
        )))
    }

    /// Reconstruct an IVFIndex from pre-parsed state without any I/O, over
    /// a storage already bound to its resident store.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_cached_state(
        uri: String,
        index_path: String,
        uuid: Uuid,
        ivf: IvfModel,
        reader: FileReader,
        storage: IvfQuantizationStorage<Q>,
        sub_index_metadata: Arc<[String]>,
        distance_type: DistanceType,
        index_cache: LanceCache,
        raw_cache: WeakLanceCache,
        io_parallelism: usize,
        rq_search_cache: Option<Arc<RabitSearchCache>>,
        scratch_pool: Arc<QueryScratchPool>,
        origin_latency: OriginLatencyClass,
    ) -> Result<Self> {
        let storage = storage.with_origin_latency(origin_latency);
        let use_query_residual = Self::use_query_residual(&storage, distance_type);
        let use_residual_scratch = Self::use_residual_scratch(&ivf, use_query_residual);
        let read_projection = Self::read_projection(&reader)?;
        Ok(Self {
            uri,
            index_path,
            uuid,
            scratch_pool,
            use_query_residual,
            use_residual_scratch,
            rq_search_cache,
            ivf,
            reader,
            read_projection,
            storage,
            sub_index_metadata,
            partition_payload_bytes: OnceLock::new(),
            distance_type,
            index_cache: WeakLanceCache::from(&index_cache),
            raw_cache,
            io_parallelism,
            // Reconstruction from cached state re-opens readers on its own path;
            // the open-time I/O is not attributed here (it is a one-time cost,
            // and the first open via `try_new` already accounts for it).
            open_io_stats: ScanStats::default(),
            prepared_partitions: Arc::default(),
            rabit_scan: None,
            origin_latency,
            request_planner: None,
            _marker: PhantomData,
        })
    }

    /// The origin latency class of an index opened on `storage` by a
    /// session that declares `hint`. Only IVF_RQ indexes read (and validate)
    /// `LANCE_RQ_ORIGIN_LATENCY` and take the hint, the setting first (see
    /// [`OriginLatencyClass::resolve_with_hint`]); any other index takes the
    /// class of its store, since no reader policy of theirs depends on it.
    fn origin_latency_at_open(
        storage: &Storage,
        hint: Option<OriginLatencyClass>,
    ) -> Result<OriginLatencyClass> {
        if Q::quantization_type() != QuantizationType::Rabit {
            return Ok(OriginLatencyClass::of_store(storage));
        }
        Ok(OriginLatencyClass::resolve_with_hint(
            origin_latency_setting()?,
            hint,
            storage,
        ))
    }

    /// Latency class of reads from the index's files, resolved when the index
    /// opened; see [`OriginLatencyClass`].
    pub fn origin_latency(&self) -> OriginLatencyClass {
        self.origin_latency
    }

    /// Replace the origin latency class so tests can exercise both classes
    /// over one store in one process.
    #[cfg(test)]
    pub(crate) fn with_origin_latency_for_test(
        mut self,
        origin_latency: OriginLatencyClass,
    ) -> Result<Self> {
        self.origin_latency = origin_latency;
        self.storage = self.storage.with_origin_latency(origin_latency);
        Ok(self)
    }

    /// Apply the session's admission policy before constructing a scan
    /// strategy (see [`ResidentColumnsSetting::admits`]).
    /// The setting is `LANCE_RQ_RESIDENT_COLUMNS` when it is `on` or `off`,
    /// and otherwise `session`, the opening session's
    /// ([`ResidentColumnsSetting::resolve_with_session`]). `off` keeps none
    /// and sizes nothing. `auto` admits one when its charged bytes fit the
    /// cache entry limit; without a cache, only `on` keeps one, shared and
    /// uncharged. A store that does not fit counts
    /// `resident_columns_oversize`. Only IVF_RQ
    /// indexes read (and validate) `LANCE_RQ_RESIDENT_COLUMNS` and
    /// `LANCE_RQ_RESIDENT_LIFETIME`: the resident columns are told apart
    /// from the RaBitQ code columns, so other storages keep none.
    /// Preserve the admitted setting until the strategy is available. Only
    /// Auto can subsequently defer reads based on the physical layout.
    fn resident_columns_at_open(
        storage: &IvfQuantizationStorage<Q>,
        file_cache: Option<&LanceCache>,
        session: ResidentColumnsSetting,
    ) -> Result<ResidentColumnsSetting> {
        if S::name() == HNSW::name() || !storage.supports_rabit_planes() {
            return Ok(ResidentColumnsSetting::Off);
        }
        resident_lifetime_setting()?;
        let setting =
            ResidentColumnsSetting::resolve_with_session(resident_columns_setting()?, session);
        if setting == ResidentColumnsSetting::Off {
            return Ok(ResidentColumnsSetting::Off);
        }
        let store = storage.resident_store_size()?;
        let Some(cache) = file_cache else {
            return Ok(match setting {
                ResidentColumnsSetting::On if store.bytes > 0 => setting,
                _ => ResidentColumnsSetting::Off,
            });
        };
        let max_entry_bytes = cache.max_entry_bytes();
        if store.bytes > 0 && !resident_store_fits(store.charge, max_entry_bytes) {
            scan_stats::counters().resident_columns_oversize.incr();
            if setting == ResidentColumnsSetting::On {
                warn_resident_store_oversize(store.charge, max_entry_bytes);
            }
        }
        Ok(if setting.admits(store, max_entry_bytes) {
            setting
        } else {
            ResidentColumnsSetting::Off
        })
    }

    /// The resident store handle of an index opening on index file `file`:
    /// when the index keeps its small columns `resident`, the store every
    /// live index of the file shares and offered to the ordinary file cache.
    /// The opener's strong reference bridges eviction during index opening.
    /// Otherwise use an independent store that loads only if residency is
    /// enabled later.
    /// The opening index loads the bound store next, unless it is loaded already.
    async fn resident_store_at_open(
        resident: bool,
        file: &IndexFileKey,
        context: IvfOpenContext,
    ) -> Result<ResidentColumns> {
        if !resident {
            return Ok(ResidentColumns::default());
        }
        Ok(match &context.file_cache {
            Some(cache) => {
                ResidentColumns::in_index_cache(
                    cache,
                    file,
                    context.resident_columns_handle,
                    resident_lifetime_setting()?,
                )
                .await
            }
            None => ResidentColumns::shared(file),
        })
    }

    /// Whether reads keep the index's small columns resident and fetch only
    /// its code columns from the file, resolved when the index
    /// opened; see `LANCE_RQ_RESIDENT_COLUMNS`.
    pub fn resident_columns_enabled(&self) -> bool {
        self.storage.resident_columns_enabled()
    }

    /// Bytes the index's resident columns take, whether or not it keeps
    /// them; see [`lance_index::vector::storage::resident_columns_bytes`].
    /// Zero for a storage layout that does not support resident columns.
    pub fn resident_columns_bytes(&self) -> u64 {
        self.storage.resident_columns_bytes()
    }

    /// The size of the index's resident store, whether or not it keeps
    /// one, and what an index cache charges for it once loaded, which the
    /// open compared with the cache's entry limit; see
    /// [`ResidentColumnsSetting::admits`]. Zero for unsupported storage layouts.
    pub fn resident_store_size(&self) -> Result<ResidentStoreSize> {
        self.storage.resident_store_size()
    }

    /// Replace whether reads keep the small columns resident, so tests can
    /// open both in one process. Enabling loads the store through the
    /// index's handle unless it is loaded, as an open that keeps the columns
    /// resident does: a store of the index's own when the open kept none.
    /// Disabling also gives the index a store handle of its own, so that it
    /// never shares the store the open bound.
    #[cfg(test)]
    pub(crate) async fn with_resident_columns_for_test(mut self, enabled: bool) -> Result<Self> {
        if !enabled {
            self.storage = self
                .storage
                .with_resident_columns(ResidentColumns::default());
        }
        self.storage = self.storage.with_resident_columns_enabled(enabled);
        self.storage.load_resident_store(None).await?;
        Ok(self)
    }

    /// The entry columns an opening index asks its storage for: an IVF_RQ
    /// index reads (and validates) `LANCE_RQ_ENTRY_COLUMNS`, and its storage
    /// resolves them against residency (see
    /// [`IvfQuantizationStorage::entry_columns`]); any other index keeps
    /// full entries.
    fn entry_columns_at_open() -> Result<EntryColumns> {
        if Q::quantization_type() != QuantizationType::Rabit {
            return Ok(EntryColumns::All);
        }
        entry_columns_setting()
    }

    /// How reads attach the resident rows to the whole partitions and
    /// planes they never cache; see
    /// [`IvfQuantizationStorage::resident_attach`].
    pub fn resident_attach(&self) -> ResidentAttach {
        self.storage.resident_attach()
    }

    /// Replace how reads attach the resident rows, so tests can run both
    /// modes in one process.
    #[cfg(test)]
    pub(crate) fn with_resident_attach_for_test(mut self, resident_attach: ResidentAttach) -> Self {
        self.storage = self.storage.with_resident_attach(resident_attach);
        self
    }

    /// What the index's cache entries hold, resolved when it opened; see
    /// `LANCE_RQ_ENTRY_COLUMNS`. [`EntryColumns::Codes`] only for an index
    /// whose small columns are resident: its sign and ex plane entries,
    /// or a native flat index's partition entries, which
    /// are then [`PartitionCodes`].
    /// A native index with a graph caches whole partitions.
    pub fn entry_columns(&self) -> EntryColumns {
        if self.uses_rabit_plane_cache() || self.caches_partition_codes() {
            self.storage.entry_columns()
        } else {
            EntryColumns::All
        }
    }

    /// Whether the index caches its partitions as code-only entries: a
    /// native IVF_RQ index with a flat sub-index, which holds nothing but
    /// the storage, and code-only entries (see [`Self::entry_columns`]).
    pub(super) fn caches_partition_codes(&self) -> bool {
        Q::quantization_type() == QuantizationType::Rabit
            && S::name() == <FlatIndex as IvfSubIndex>::name()
            && self.storage.entry_columns() == EntryColumns::Codes
    }

    /// Replace the entry columns the index asks for, so tests can open both
    /// in one process; the storage still resolves them against residency.
    #[cfg(test)]
    pub(crate) fn with_entry_columns_for_test(mut self, entry_columns: EntryColumns) -> Self {
        self.storage = self.storage.with_entry_columns(entry_columns);
        self
    }

    /// Prepared-partition accounting for this index instance; see
    /// [`PreparedPartitionTracker`].
    #[cfg(test)]
    pub(crate) fn prepared_partitions(&self) -> &PreparedPartitionTracker {
        &self.prepared_partitions
    }

    #[instrument(level = "debug", skip(self, metrics))]
    pub async fn load_partition(
        &self,
        partition_id: usize,
        write_cache: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<PartitionEntry<S, Q>>> {
        self.load_partition_attached(partition_id, write_cache, self.resident_attach(), metrics)
            .await
    }

    pub(super) fn validate_partition_id(&self, partition_id: usize) -> Result<()> {
        if partition_id >= self.ivf.num_partitions() {
            return Err(Error::index(format!(
                "partition id {} is out of range of {} partitions",
                partition_id,
                self.ivf.num_partitions()
            )));
        }
        Ok(())
    }

    pub(super) fn validate_query_partition_id(&self, partition_id: usize) -> Result<()> {
        if self.uses_rabit_plane_cache() {
            self.check_plane_partition_id(partition_id)
        } else {
            self.validate_partition_id(partition_id)
        }
    }

    /// [`Self::load_partition`], with the resident rows of a code-only
    /// partition attached as `attach` says; see
    /// [`IvfQuantizationStorage::partition_from_codes`].
    async fn load_partition_attached(
        &self,
        partition_id: usize,
        write_cache: bool,
        attach: ResidentAttach,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<PartitionEntry<S, Q>>> {
        let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
        self.validate_partition_id(partition_id)?;

        if Q::quantization_type() == QuantizationType::Product {
            return self
                .load_pq_partition(partition_id, write_cache, metrics)
                .await;
        }
        if self.caches_partition_codes() {
            return self
                .load_code_only_partition(partition_id, write_cache, attach, metrics)
                .await;
        }

        let (entry, charge) = self
            .load_partition_with_reservation(partition_id, write_cache, metrics)
            .await?;
        hold_for_scoring(charge);
        Ok(entry)
    }

    /// Load a whole partition entry via `IVFPartitionKey` and return any
    /// uncached read reservation to the caller so direct scorers can hold the
    /// charge until scanning finishes.
    pub(super) async fn load_partition_with_reservation(
        &self,
        partition_id: usize,
        write_cache: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<(Arc<PartitionEntry<S, Q>>, Option<Reservation>)> {
        let cache_key = IVFPartitionKey::<S, Q>::new(partition_id);
        // Only perform a RAM-first eviction check when a pooled reservation has
        // not yet charged this partition (i.e. it was assumed warm at admission).
        if Self::needs_eviction_check(ADMITTED_WHOLE) {
            if let Some(entry) = self.index_cache.get_resident_with_key(&cache_key).await {
                metrics.record_index_cache_hit();
                return Ok((entry, None));
            }
            self.ensure_partition_charged(partition_id).await?;
        }
        let estimate = || self.estimate_partition_load(partition_id);
        if write_cache {
            let result = get_or_load(&self.index_cache, cache_key, metrics, estimate, || async {
                info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=partition_id);
                metrics.record_part_load();
                let entry = self
                    .load_partition_entry(partition_id, metrics.io_stats())
                    .await?;
                debug_assert!(
                    !entry.shares_resident_store(),
                    "partition {partition_id} would be cached with memory of a resident store"
                );
                Ok(entry)
            })
            .await;
            match &result {
                Ok((_, true)) => metrics.record_index_cache_hit(),
                _ => metrics.record_index_cache_miss(),
            }
            Ok(result?.0.into_parts())
        } else {
            if let Some(entry) = get_cached(&self.index_cache, &cache_key, metrics).await {
                metrics.record_index_cache_hit();
                return Ok((entry, None));
            }
            let reservation = reserve_index_load(metrics, estimate).await;
            if let Some(entry) = get_reserved(&self.index_cache, &cache_key, metrics).await {
                metrics.record_index_cache_hit();
                return Ok((entry, None));
            }
            metrics.record_index_cache_miss();
            info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=partition_id);
            metrics.record_part_load();
            let entry = self
                .load_partition_entry(partition_id, metrics.io_stats())
                .await?;
            Ok((Arc::new(entry), reservation))
        }
    }

    fn compact_row_id_batch(batch: RecordBatch) -> Result<RecordBatch> {
        // Arrow IPC slices report their backing allocation's capacity.
        // A row ID slice can keep the omitted vectors alive.
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::schema(format!("column {ROW_ID} not found")))?;
        let validity_bytes = row_ids.nulls().map_or(0, |nulls| nulls.len().div_ceil(8));
        let logical_bytes = row_ids.len() * size_of::<u64>() + validity_bytes;
        if row_ids.get_buffer_memory_size() > logical_bytes {
            return Ok(batch.shrink_to_fit()?);
        }
        Ok(batch)
    }

    fn project_partition_stream(
        store: &Q::Storage,
        with_vector: bool,
    ) -> Result<SendableRecordBatchStream> {
        let schema = if with_vector {
            store.schema().clone()
        } else {
            let schema = store.schema();
            Arc::new(schema.project(&[schema.index_of(ROW_ID)?])?)
        };
        let batches = if !with_vector
            && S::name() == HNSW::name()
            && Q::quantization_type() == QuantizationType::Rabit
        {
            // Export only row IDs. Serializing the vector store would repack
            // row-major RaBitQ graph signs just to discard them.
            let row_ids = UInt64Array::from(store.row_ids().copied().collect::<Vec<_>>());
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(row_ids)])?;
            vec![Ok(batch)]
        } else {
            store
                .to_batches()?
                .map(|batch| {
                    let batch = batch.project_by_schema(&schema)?;
                    if with_vector {
                        return Ok(batch);
                    }
                    Self::compact_row_id_batch(batch).map_err(Into::into)
                })
                .collect()
        };

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(batches),
        )))
    }

    /// A native flat partition read through its code-only entry, which is
    /// cached (admitted when `write_cache`) while the partition entry built
    /// from it, with the resident rows attached as `attach` says, is built
    /// again on every read and never cached; see
    /// [`IvfQuantizationStorage::load_partition_cached`].
    async fn load_code_only_partition(
        &self,
        partition_id: usize,
        write_cache: bool,
        attach: ResidentAttach,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<PartitionEntry<S, Q>>> {
        let io_stats = metrics.io_stats();
        let (codes, hit, reservation) = self
            .load_partition_codes(partition_id, write_cache, metrics)
            .await?;
        let storage = self
            .storage
            .partition_from_codes(partition_id, &codes, attach, io_stats.as_ref())
            .await?;
        if hit {
            metrics.record_index_cache_hit();
        } else {
            metrics.record_index_cache_miss();
            info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=partition_id);
            metrics.record_part_load();
        }
        // A flat sub-index holds no rows, so building it reads nothing.
        let index = self.load_sub_index(partition_id, io_stats).await?;
        let mut entry = PartitionEntry::new(index, storage);
        entry.cache_whole_partition = false;
        hold_for_scoring(reservation);
        Ok(Arc::new(entry))
    }

    /// The code-only entry of partition `partition_id`, whether the cache
    /// served it, and, if no cache keeps it, its read reservation for the
    /// caller to hold while it uses the codes; loaded under the query's read
    /// memory budget as [`get_or_load`] does, which it cannot use: the storage
    /// loads codes through its own cache.
    pub(super) async fn load_partition_codes(
        &self,
        partition_id: usize,
        write_cache: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<(
        Arc<lance_index::vector::bq::partition_codes::PartitionCodes>,
        bool,
        Option<Reservation>,
    )> {
        self.load_partition_codes_with_storage(&self.storage, partition_id, write_cache, metrics)
            .await
    }

    pub(super) async fn load_partition_codes_with_storage(
        &self,
        storage: &IvfQuantizationStorage<Q>,
        partition_id: usize,
        write_cache: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<(
        Arc<lance_index::vector::bq::partition_codes::PartitionCodes>,
        bool,
        Option<Reservation>,
    )> {
        let key = PartitionCodesKey {
            partition: partition_id,
        };
        let check_eviction = Self::needs_eviction_check(ADMITTED_WHOLE);
        if (metrics.read_budget().is_some() || check_eviction)
            && let Some(codes) = self.raw_cache.get_resident_with_key(&key).await
        {
            return Ok((codes, true, None));
        }
        if check_eviction {
            self.ensure_partition_charged(partition_id).await?;
        }
        let reservation =
            reserve_index_load(metrics, || storage.estimate_partition_codes(partition_id)).await;
        let (codes, hit) = storage
            .load_partition_codes_cached(
                partition_id,
                &self.raw_cache,
                write_cache,
                metrics.io_stats(),
            )
            .await?;
        Ok((
            codes,
            hit,
            unless_resident(&self.raw_cache, &key, reservation).await,
        ))
    }

    /// Load Plane 0 (sign plane) for `partition_id` through `self.raw_cache`,
    /// preserving `get_or_load`'s RAM-residency fast path, single-flight loader,
    /// and read-budget reservation semantics.
    ///
    /// Records `part_load` only when the single-flight loader actually executes,
    /// and returns any uncached read reservation for the caller to hold until
    /// scoring completes.
    pub(super) async fn load_sign_plane_with_reservation(
        &self,
        partition_id: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<(Arc<PlaneBatch>, Option<Reservation>)> {
        let key = self.storage.plane_key(partition_id, 0);
        if metrics.read_budget().is_some()
            && let Some(plane) = self.raw_cache.get_resident_with_key(&key).await
        {
            metrics.record_index_cache_hit();
            return Ok((plane, None));
        }
        let reservation =
            reserve_index_load(metrics, || self.storage.estimate_plane(partition_id, 0)).await;
        let io_stats = metrics.io_stats();
        let result = self
            .raw_cache
            .get_or_insert_with_key_hit(key, || async {
                info!(
                    target: TRACE_IO_EVENTS,
                    r#type = IO_TYPE_LOAD_VECTOR_PART,
                    index_type = "ivf",
                    part_id = partition_id
                );
                metrics.record_part_load();
                let batch = self
                    .storage
                    .read_plane_entry(partition_id, 0, io_stats.clone())
                    .await?;
                debug_assert!(
                    !shares_resident_store(&batch),
                    "plane 0 of partition {partition_id} would be cached with memory of a resident store"
                );
                Ok(PlaneBatch(batch))
            })
            .await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        let (plane, _) = result?;
        let peek_key = self.storage.plane_key(partition_id, 0);
        let reservation = unless_resident(&self.raw_cache, &peek_key, reservation).await;
        Ok((plane, reservation))
    }

    /// `reservation`, unless the cache keeps all of `planes` of partition
    /// `partition_id` in RAM; see [`unless_resident`].
    async fn unless_planes_resident(
        &self,
        partition_id: usize,
        planes: &[u8],
        reservation: Option<Reservation>,
    ) -> Option<Reservation> {
        let reservation = reservation?;
        (!self
            .planes_not_resident(partition_id, planes)
            .await
            .is_empty())
        .then_some(reservation)
    }

    /// The planes of `planes` of partition `partition_id` the cache does not
    /// keep in RAM.
    async fn planes_not_resident(&self, partition_id: usize, planes: &[u8]) -> Vec<u8> {
        let mut missing = Vec::with_capacity(planes.len());
        for &plane in planes {
            let key = self.storage.plane_key(partition_id, plane);
            if !is_resident(&self.raw_cache, &key).await {
                missing.push(plane);
            }
        }
        missing
    }

    /// Reserves the query's read memory budget for loading `planes` of
    /// partition `partition_id` through the plane cache, but for those in RAM.
    /// The cache loads them itself, so residency is only peeked at.
    async fn reserve_planes(
        &self,
        partition_id: usize,
        planes: &[u8],
        metrics: &dyn MetricsCollector,
    ) -> Option<Reservation> {
        metrics.read_budget()?;
        let missing = self.planes_not_resident(partition_id, planes).await;
        if missing.is_empty() {
            return None;
        }
        reserve_index_load(metrics, || async {
            let mut bytes = 0;
            for plane in missing {
                bytes += self.storage.estimate_plane(partition_id, plane).await?;
            }
            Ok(bytes)
        })
        .await
    }

    fn check_plane_partition_id(&self, partition_id: usize) -> Result<()> {
        if partition_id >= self.ivf.num_partitions() {
            return Err(Error::invalid_input(format!(
                "partition id {partition_id} is out of range of {} partitions",
                self.ivf.num_partitions()
            )));
        }
        Ok(())
    }

    async fn load_query_partition(
        &self,
        partition_id: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<PartitionEntry<S, Q>>> {
        if !self.uses_rabit_plane_cache() {
            return self.load_partition(partition_id, true, metrics).await;
        }
        self.check_plane_partition_id(partition_id)?;
        // Enforce strict global lock ordering (`PartitionSearchMemory` before
        // `ReadMemoryBudget`): pin any RAM-resident planes and charge any
        // eviction misses BEFORE acquiring a `read_budget` reservation so no
        // task can hold a read-budget overdraft while parked on the IVF
        // admission coordinator.
        let mut pre_pinned = Vec::with_capacity(RABIT_PARTITION_PLANES.len());
        let mut planes_to_load = Vec::with_capacity(RABIT_PARTITION_PLANES.len());
        if sequential_plane_loads()? || self.raw_cache.plane_admission_gated() {
            for &plane in &RABIT_PARTITION_PLANES {
                let pinned = self.pin_or_charge_plane_entry(partition_id, plane).await?;
                if pinned.is_none() {
                    planes_to_load.push(plane);
                }
                pre_pinned.push((plane, pinned));
            }
        } else {
            let results =
                futures::future::try_join_all(RABIT_PARTITION_PLANES.iter().copied().map(
                    |plane| async move {
                        let pinned = self.pin_or_charge_plane_entry(partition_id, plane).await?;
                        Ok::<_, Error>((plane, pinned))
                    },
                ))
                .await?;
            for (plane, pinned) in results {
                if pinned.is_none() {
                    planes_to_load.push(plane);
                }
                pre_pinned.push((plane, pinned));
            }
        }
        let reservation = if planes_to_load.is_empty() {
            None
        } else {
            self.reserve_planes(partition_id, &planes_to_load, metrics)
                .await
        };
        let mut entry = self
            .load_plane_partition_entry(partition_id, pre_pinned, metrics.io_stats())
            .await?;
        entry.cache_whole_partition = false;
        hold_for_scoring(
            self.unless_planes_resident(partition_id, &planes_to_load, reservation)
                .await,
        );
        Ok(Arc::new(entry))
    }

    /// A strategy's native plane cache must also serve prewarm and eager
    /// fallback; otherwise the scan would bypass already-warmed partitions.
    fn uses_rabit_plane_cache(&self) -> bool {
        self.rabit_scan
            .as_ref()
            .is_some_and(|scan| scan.cache_layout() == RabitCacheLayout::Planes)
    }

    /// The payload bytes of each partition, when the files attribute them;
    /// see [`VectorIndex::ivf_partition_payload_bytes`].
    fn payload_bytes(&self) -> Result<Option<&[u64]>> {
        if let Some(bytes) = self.partition_payload_bytes.get() {
            return Ok(bytes.as_deref());
        }
        let partitions = self.ivf.num_partitions();
        let index =
            partition_bytes::file_partition_bytes(self.reader.metadata(), &self.ivf, partitions)
                .map_err(|error| Error::index(format!("{INDEX_FILE_NAME}: {error}")))?;
        let storage = partition_bytes::file_partition_bytes(
            self.storage.reader().metadata(),
            self.storage.ivf(),
            partitions,
        )
        .map_err(|error| Error::index(format!("{INDEX_AUXILIARY_FILE_NAME}: {error}")))?;
        let (Some(mut index), Some(storage)) = (index, storage) else {
            return Ok(self.partition_payload_bytes.get_or_init(|| None).as_deref());
        };
        for (partition_id, (index, storage)) in index.iter_mut().zip(storage).enumerate() {
            *index = index.checked_add(storage).ok_or_else(|| {
                Error::index(format!(
                    "IVF partition {partition_id} payload bytes exceed u64"
                ))
            })?;
        }
        Ok(self
            .partition_payload_bytes
            .get_or_init(|| Some(index))
            .as_deref())
    }

    /// The bytes [`Self::load_partition_entry`] reads and decodes.
    async fn estimate_partition_load(&self, partition_id: usize) -> Result<u64> {
        let rows = |range: Range<usize>| [range.start as u64..range.end as u64];
        let mut bytes = 0;
        let sub_index_rows = self.ivf.row_range(partition_id);
        if !sub_index_rows.is_empty() {
            let estimate = self
                .reader
                .estimate_read(&rows(sub_index_rows), self.read_projection.clone())
                .await?;
            bytes += estimate.total_bytes();
        }
        let storage_rows = self.storage.ivf().row_range(partition_id);
        if !storage_rows.is_empty() {
            let estimate = self
                .storage
                .reader()
                .estimate_read(&rows(storage_rows), None)
                .await?;
            bytes += estimate.total_bytes();
        }
        Ok(bytes)
    }

    async fn load_partition_entry(
        &self,
        partition_id: usize,
        io_stats: Option<IoStats>,
    ) -> Result<PartitionEntry<S, Q>> {
        let storage = self
            .load_partition_storage(partition_id, io_stats.clone())
            .await?;
        let idx = match self
            .dropped_row_positions(partition_id, storage.len(), io_stats.as_ref())
            .await?
        {
            Some(new_ids) => {
                self.load_realigned_sub_index(partition_id, &new_ids, &storage, io_stats)
                    .await?
            }
            None => {
                if let Some(empty) = S::try_load_empty() {
                    empty
                } else {
                    let batch = self
                        .read_sub_index_batch(partition_id, self.read_projection.as_ref(), io_stats)
                        .await?;
                    S::load(batch)?
                }
            }
        };
        Ok(PartitionEntry::new(idx, storage))
    }

    /// The positions [`IvfSubIndex::remap_positions`] realigns a partition's
    /// sub-index with, or `None` when it needs no realignment: the sub-index
    /// does not address storage rows by position, or the loaded storage, of
    /// `storage_rows` rows, dropped none of the stored ones.
    ///
    /// Drops are detected against the stored row count rather than the
    /// sub-index's, since a graph may cover only a prefix of its storage. Only
    /// a row-ID remapping drops rows, so this reads the partition's row IDs
    /// again only while deferred compaction has deleted some of them.
    pub(crate) async fn dropped_row_positions(
        &self,
        partition_id: usize,
        storage_rows: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<Option<Vec<Option<u32>>>> {
        let Some(sub_index_rows) = S::positional_rows(&self.sub_index_metadata[partition_id])?
        else {
            return Ok(None);
        };
        let stored_rows = self.storage.partition_size(partition_id);
        if storage_rows == stored_rows {
            return Ok(None);
        }
        let mut new_ids = self
            .storage
            .partition_row_positions(partition_id, io_stats)
            .await?;
        let num_kept = new_ids.iter().flatten().count();
        if new_ids.len() != stored_rows || num_kept != storage_rows || sub_index_rows > stored_rows
        {
            return Err(Error::internal(format!(
                "partition {partition_id} of index {}: the sub-index addresses {sub_index_rows} of \
                 {stored_rows} stored rows and the loaded storage holds {storage_rows}, but the \
                 row-ID remapping keeps {num_kept} of {} rows",
                self.uuid,
                new_ids.len()
            )));
        }
        new_ids.truncate(sub_index_rows);
        Ok(Some(new_ids))
    }

    /// Load a partition's sub-index realigned with `storage`, which dropped
    /// rows. [`IvfSubIndex::remap_positions`] needs every column, so this
    /// bypasses the narrowed search projection.
    async fn load_realigned_sub_index(
        &self,
        partition_id: usize,
        new_ids: &[Option<u32>],
        storage: &Q::Storage,
        io_stats: Option<IoStats>,
    ) -> Result<S> {
        let batch = self
            .read_sub_index_batch(partition_id, None, io_stats)
            .await?;
        // Scoring rows pairwise needs storage staged from the centroid, as a
        // graph build does.
        let staged = match self.ivf.centroid(partition_id) {
            Some(centroid) => storage.clone().with_centroid(centroid.as_ref())?,
            None => storage.clone(),
        };
        S::load(S::remap_positions(batch, new_ids, &staged)?)
    }

    async fn full_partition_charge_bytes(&self, partition_id: usize) -> Result<(u64, bool)> {
        if let Some(bytes) = self
            .payload_bytes()?
            .and_then(|bytes| bytes.get(partition_id).copied())
        {
            return Ok((bytes, true));
        }
        Ok((self.estimate_partition_load(partition_id).await?, false))
    }

    async fn estimate_missing_planes_bytes(
        &self,
        partition_id: usize,
        missing: &[u8],
    ) -> Result<u64> {
        if missing.is_empty() {
            return Ok(0);
        }
        let (full_bytes, exact_payload) = self.full_partition_charge_bytes(partition_id).await?;
        if missing.len() == RABIT_PARTITION_PLANES.len()
            && RABIT_PARTITION_PLANES
                .iter()
                .all(|plane| missing.contains(plane))
        {
            return Ok(full_bytes);
        }
        let storage_rows = self.storage.ivf().row_range(partition_id);
        if storage_rows.is_empty() {
            return Ok(0);
        }
        let reader = self.storage.reader();
        let entry_columns = self.storage.entry_columns();
        let rows = [storage_rows.start as u64..storage_rows.end as u64];
        let mut partial = 0u64;
        for &plane in missing {
            let columns = plane_entry_columns(plane, entry_columns);
            if columns.is_empty() {
                continue;
            }
            let projection = lance_file::versions::reader_projection_from_column_names(
                reader.metadata().version(),
                self.storage.file_schema(),
                &columns,
            )?;
            let estimate = reader.estimate_read(&rows, Some(projection)).await?;
            let plane_bytes = if exact_payload {
                estimate.bytes
            } else {
                estimate.total_bytes()
            };
            partial = partial.saturating_add(plane_bytes);
        }
        Ok(partial.min(full_bytes))
    }

    pub(super) async fn ensure_plane_charged(&self, partition_id: usize, plane: u8) -> Result<()> {
        let Some(reservation) = partition_memory() else {
            return Ok(());
        };
        if !reservation.is_pooled() {
            return Ok(());
        }
        let mask = match plane {
            0 => ADMITTED_PLANE_0,
            1 => ADMITTED_PLANE_1,
            _ => ADMITTED_WHOLE,
        };
        if reservation.is_charged(mask) {
            return Ok(());
        }
        let extra = self
            .estimate_missing_planes_bytes(partition_id, &[plane])
            .await?;
        reservation
            .charge_eviction_miss_or_wait(usize::try_from(extra).unwrap_or(usize::MAX), mask)
            .await
            .map_err(Error::from)
    }

    pub(super) async fn ensure_partition_charged(&self, partition_id: usize) -> Result<()> {
        let Some(reservation) = partition_memory() else {
            return Ok(());
        };
        if !reservation.is_pooled() || reservation.is_charged(ADMITTED_WHOLE) {
            return Ok(());
        }
        let (extra, _) = self.full_partition_charge_bytes(partition_id).await?;
        reservation
            .charge_eviction_miss_or_wait(
                usize::try_from(extra).unwrap_or(usize::MAX),
                ADMITTED_WHOLE,
            )
            .await
            .map_err(Error::from)
    }

    pub(super) fn needs_eviction_check(mask: u8) -> bool {
        partition_memory().is_some_and(|r| r.is_pooled() && !r.is_charged(mask))
    }

    /// Prepares one RaBitQ plane before acquiring any `read_budget` reservation:
    /// pins and returns `Ok(Some(entry))` immediately on a RAM-resident hit, or
    /// charges any uncharged eviction miss so subsequent storage loads never
    /// park on `PartitionSearchMemory` while holding a `read_budget` overdraft.
    pub(super) async fn pin_or_charge_plane_entry(
        &self,
        partition_id: usize,
        plane: u8,
    ) -> Result<Option<Arc<PlaneBatch>>> {
        let mask = match plane {
            0 => ADMITTED_PLANE_0,
            1 => ADMITTED_PLANE_1,
            _ => ADMITTED_WHOLE,
        };
        if Self::needs_eviction_check(mask) {
            let key = self.storage.plane_key(partition_id, plane);
            if let Some(entry) = self.raw_cache.get_resident_with_key(&key).await {
                return Ok(Some(entry));
            }
            self.ensure_plane_charged(partition_id, plane).await?;
        }
        Ok(None)
    }

    async fn native_partition_load_plan(
        &self,
        partition_id: usize,
    ) -> Result<Option<PartitionLoadPlan>> {
        if partition_id >= self.ivf.num_partitions() {
            return Ok(None);
        }
        if self.uses_rabit_plane_cache() {
            let missing = self
                .planes_not_resident(partition_id, &RABIT_PARTITION_PLANES)
                .await;
            if missing.is_empty() {
                return Ok(Some(PartitionLoadPlan::resident()));
            }
            let mut mask = 0u8;
            for &plane in &missing {
                mask |= match plane {
                    0 => ADMITTED_PLANE_0,
                    1 => ADMITTED_PLANE_1,
                    _ => ADMITTED_WHOLE,
                };
            }
            let bytes = self
                .estimate_missing_planes_bytes(partition_id, &missing)
                .await?;
            return Ok(usize::try_from(bytes)
                .ok()
                .map(|b| PartitionLoadPlan::cold(b, mask)));
        }
        if self.caches_partition_codes() {
            let key = PartitionCodesKey {
                partition: partition_id,
            };
            if is_resident(&self.raw_cache, &key).await {
                return Ok(Some(PartitionLoadPlan::resident()));
            }
            let (bytes, _) = self.full_partition_charge_bytes(partition_id).await?;
            return Ok(usize::try_from(bytes)
                .ok()
                .map(|b| PartitionLoadPlan::cold(b, ADMITTED_WHOLE)));
        }
        if Q::quantization_type() == QuantizationType::Product {
            let key = PqPartitionKey::<S>::new(partition_id);
            if is_resident(&self.index_cache, &key).await {
                return Ok(Some(PartitionLoadPlan::resident()));
            }
        } else {
            let key = IVFPartitionKey::<S, Q>::new(partition_id);
            if is_resident(&self.index_cache, &key).await {
                return Ok(Some(PartitionLoadPlan::resident()));
            }
        }
        let (bytes, _) = self.full_partition_charge_bytes(partition_id).await?;
        Ok(usize::try_from(bytes)
            .ok()
            .map(|b| PartitionLoadPlan::cold(b, ADMITTED_WHOLE)))
    }

    async fn load_plane_partition_entry(
        &self,
        partition_id: usize,
        pre_pinned: Vec<(u8, Option<Arc<PlaneBatch>>)>,
        io_stats: Option<IoStats>,
    ) -> Result<PartitionEntry<S, Q>> {
        let index = self.load_sub_index(partition_id, io_stats.clone()).await?;
        let effective_io_stats = io_stats;
        let pinned_planes: Vec<(u8, Arc<PlaneBatch>)> =
            if sequential_plane_loads()? || self.raw_cache.plane_admission_gated() {
                let mut iter = pre_pinned.into_iter();
                let mut out = Vec::with_capacity(RABIT_PARTITION_PLANES.len());
                if let Some((first_plane, first_pinned)) = iter.next() {
                    let first_entry = match first_pinned {
                        Some(entry) => entry,
                        None => {
                            self.storage
                                .load_plane_entry(
                                    partition_id,
                                    first_plane,
                                    &self.raw_cache,
                                    effective_io_stats.clone(),
                                )
                                .await?
                        }
                    };
                    out.push((first_plane, first_entry));
                }
                let rest = futures::future::try_join_all(iter.map(|(plane, pinned)| {
                    let io = effective_io_stats.clone();
                    async move {
                        let entry = match pinned {
                            Some(entry) => entry,
                            None => {
                                self.storage
                                    .load_plane_entry(partition_id, plane, &self.raw_cache, io)
                                    .await?
                            }
                        };
                        Ok::<_, Error>((plane, entry))
                    }
                }))
                .await?;
                out.extend(rest);
                out
            } else {
                futures::future::try_join_all(pre_pinned.into_iter().map(|(plane, pinned)| {
                    let io = effective_io_stats.clone();
                    async move {
                        let entry = match pinned {
                            Some(entry) => entry,
                            None => {
                                self.storage
                                    .load_plane_entry(partition_id, plane, &self.raw_cache, io)
                                    .await?
                            }
                        };
                        Ok::<_, Error>((plane, entry))
                    }
                }))
                .await?
            };
        let plane_entries: Vec<Arc<PlaneBatch>> =
            pinned_planes.into_iter().map(|(_, entry)| entry).collect();
        let storage = self
            .storage
            .rabit_partition_from_planes(partition_id, &plane_entries, effective_io_stats.as_ref())
            .await?;
        Ok(PartitionEntry::new(index, storage))
    }

    async fn load_sub_index(&self, partition_id: usize, io_stats: Option<IoStats>) -> Result<S> {
        if let Some(empty) = S::try_load_empty() {
            return Ok(empty);
        }
        let batch = self
            .read_sub_index_batch(partition_id, self.read_projection.as_ref(), io_stats)
            .await?;
        S::load(batch)
    }

    /// Read the serialized sub-index of a partition, with its metadata attached.
    ///
    /// `projection` narrows the read to the columns search needs; `None` reads
    /// every column the writer emitted, which a caller rewriting the partition
    /// has to carry through. Bypasses the partition cache.
    pub(crate) async fn read_sub_index_batch(
        &self,
        partition_id: usize,
        projection: Option<&ReaderProjection>,
        io_stats: Option<IoStats>,
    ) -> Result<RecordBatch> {
        // `concat_batches` indexes the batches by this schema's field positions
        // without comparing the two, so the schema has to describe exactly what
        // was read: the full file schema over a projected read would index past
        // the last column.
        let schema = Arc::new(match projection {
            Some(projection) => projection.schema.as_ref().into(),
            None => self.reader.schema().as_ref().into(),
        });
        let batch = match self.reader.metadata().num_rows {
            0 => RecordBatch::new_empty(schema),
            _ => {
                let row_range = self.ivf.row_range(partition_id);
                if row_range.is_empty() {
                    RecordBatch::new_empty(schema)
                } else {
                    // When I/O is being measured, read through a cheap cloned
                    // reader with `io_stats` attached.
                    let reader = match &io_stats {
                        Some(io_stats) => {
                            Cow::Owned(self.reader.with_io_stats(io_stats.recorder()))
                        }
                        None => Cow::Borrowed(&self.reader),
                    };
                    let params = ReadBatchParams::Range(row_range);
                    let stream = match projection {
                        Some(projection) => {
                            reader
                                .read_stream_projected(
                                    params,
                                    u32::MAX,
                                    1,
                                    projection.clone(),
                                    FilterExpression::no_filter(),
                                )
                                .await?
                        }
                        None => {
                            reader
                                .read_stream(params, u32::MAX, 1, FilterExpression::no_filter())
                                .await?
                        }
                    };
                    let batches = stream.try_collect::<Vec<_>>().await?;
                    concat_batches(&schema, batches.iter())?
                }
            }
        };
        Ok(batch.add_metadata(
            S::metadata_key().to_owned(),
            self.sub_index_metadata[partition_id].clone(),
        )?)
    }

    async fn materialize_prewarm_partition(
        &self,
        partition_id: usize,
        batches: PartitionPrewarmBatches,
    ) -> Result<PartitionEntry<S, Q>>
    where
        Q::Metadata: 'static,
        Q::Storage: 'static,
    {
        let sub_index_metadata = self.sub_index_metadata[partition_id].clone();
        if batches.index.iter().all(|batch| batch.num_rows() == 0) {
            // IVF-Flat/RQ stores no per-partition sub-index rows. Keep this
            // trivial construction inline instead of dispatching one CPU task
            // per partition (hundreds of thousands on large indexes).
            let batch = compact_partition_batches(batches.index)?
                .add_metadata(S::metadata_key().to_owned(), sub_index_metadata)?;
            let index = S::load(batch)?;
            let storage = self
                .storage
                .materialize_partition_for_prewarm(batches.storage)
                .await?;
            return Ok(PartitionEntry::new(index, storage));
        }
        let index = spawn_cpu(move || {
            let batch = compact_partition_batches(batches.index)?
                .add_metadata(S::metadata_key().to_owned(), sub_index_metadata)?;
            S::load(batch)
        });
        let storage = self
            .storage
            .materialize_partition_for_prewarm(batches.storage);
        let (index, storage) = tokio::try_join!(index, storage)?;
        // The prewarm read uses the search projection, which a realignment
        // cannot use, so a partition that dropped rows reads its sub-index again.
        let index = match self
            .dropped_row_positions(partition_id, storage.len(), None)
            .await?
        {
            Some(new_ids) => {
                self.load_realigned_sub_index(partition_id, &new_ids, &storage, None)
                    .await?
            }
            None => index,
        };
        Ok(PartitionEntry::new(index, storage))
    }

    async fn prewarm_partition_window(&self, partitions: Range<usize>) -> Result<()>
    where
        Q::Metadata: 'static,
        Q::Storage: 'static,
    {
        if self.caches_partition_codes() {
            return self.prewarm_partition_codes_window(partitions).await;
        }
        let cache = PrewarmEntryCache {
            index: self,
            index_cache: self.index_cache.with_load_origin(CacheLoadOrigin::Warm),
        };
        let files = PrewarmFiles {
            index_reader: &self.reader,
            read_projection: self.read_projection.as_ref(),
            index_ivf: &self.ivf,
            storage_reader: self.storage.reader(),
            storage_ivf: self.storage.ivf(),
        };
        prewarm_partition_window(&cache, files, partitions).await
    }

    /// [`Self::prewarm_partition_window`] of an index that caches its
    /// partitions as code-only entries: one read of the window's code
    /// columns, cut into the entries of its partitions. The flat sub-index
    /// holds nothing to warm, and the index loaded the resident store when
    /// it opened.
    async fn prewarm_partition_codes_window(&self, partitions: Range<usize>) -> Result<()> {
        let raw_cache = self.raw_cache.with_load_origin(CacheLoadOrigin::Warm);
        let projection = self.storage.partition_codes_projection()?;
        let schema: arrow_schema::SchemaRef = Arc::new(projection.schema.as_ref().into());
        let mut partition_id = partitions.start;
        while partition_id < partitions.end {
            let cached = |partition| {
                let raw_cache = &raw_cache;
                async move {
                    let key = PartitionCodesKey { partition };
                    raw_cache.get_with_key(&key).await.is_some()
                }
            };
            if cached(partition_id).await {
                partition_id += 1;
                continue;
            }
            // Stop at a cached hole, as the whole-partition prewarm does.
            let mut run_end = partition_id + 1;
            while run_end < partitions.end && !cached(run_end).await {
                run_end += 1;
            }
            let run = partition_id..run_end;
            let batches = read_partition_window_batches(
                self.storage.reader(),
                Some(&projection),
                &schema,
                self.storage.ivf(),
                run.clone(),
                None,
            )
            .await?;
            if batches.len() != run.len() {
                return Err(Error::internal(format!(
                    "IVF prewarm run {run:?} produced {} partitions of codes",
                    batches.len()
                )));
            }
            for (partition, batches) in run.zip(batches) {
                let codes = self.storage.partition_codes_from_batches(batches)?;
                debug_assert!(
                    !shares_resident_store(&codes.0),
                    "prewarmed codes of partition {partition} hold memory of a resident store"
                );
                raw_cache
                    .get_or_insert_with_key(
                        PartitionCodesKey { partition },
                        || async move { Ok(codes) },
                    )
                    .await?;
            }
            partition_id = run_end;
        }
        Ok(())
    }

    /// [`Index::prewarm`] of an index that is not native: its partitions,
    /// in byte windows ([`IVF_PREWARM_WINDOW_SIZE_ENV`]) read with bounded
    /// parallelism.
    async fn prewarm_all_partitions(&self) -> Result<()> {
        prewarm_partitions(
            &|partitions| self.prewarm_partition_window(partitions).boxed(),
            &self.uuid,
            self.io_parallelism,
            PrewarmFileLayout {
                ivf: &self.ivf,
                encoded_bytes: self.reader.metadata().num_data_bytes,
                num_rows: self.reader.num_rows(),
            },
            PrewarmFileLayout {
                ivf: self.storage.ivf(),
                encoded_bytes: self.storage.reader().metadata().num_data_bytes,
                num_rows: self.storage.reader().num_rows(),
            },
        )
        .await
    }

    pub async fn load_partition_storage(
        &self,
        partition_id: usize,
        io_stats: Option<IoStats>,
    ) -> Result<Q::Storage> {
        self.storage.load_partition(partition_id, io_stats).await
    }

    pub(crate) fn storage(&self) -> &IvfQuantizationStorage<Q> {
        &self.storage
    }

    /// preprocess the query vector given the partition id.
    ///
    /// Internal API with no stability guarantees.
    #[instrument(level = "debug", skip(self))]
    pub fn preprocess_query(&self, partition_id: usize, query: &Query) -> Result<Query> {
        Self::preprocess_partition_query(
            self.use_query_residual,
            self.use_residual_scratch,
            partition_id,
            self.ivf.centroid(partition_id).as_ref(),
            query,
        )
    }

    /// Export the index state needed for reconstruction from a disk cache.
    pub(crate) fn to_state_entry(&self) -> IvfStateEntryBox {
        let (sub_index_type, quantization_type) = self.sub_index_type();
        IvfStateEntryBox::new(Arc::new(IvfIndexState::<Q> {
            index_file_path: self.index_path.clone(),
            uuid: self.uuid.to_string(),
            ivf: self.ivf.clone(),
            aux_ivf: self.storage.ivf().clone(),
            distance_type: self.distance_type,
            sub_index_metadata: self.sub_index_metadata.clone(),
            metadata: self.storage.metadata().clone(),
            sub_index_type,
            quantization_type,
            index_file_size: self.reader.metadata().file_size(),
            aux_file_size: self.storage.reader().metadata().file_size(),
            rq_search_cache: rabit_search_cache_cell(self.rq_search_cache.clone()),
            scratch_pool: self.scratch_pool.clone(),
            // The storage's own copy, when it retains one: building another
            // would widen the codebook and prepare its targets a second time.
            quantizer: self.storage.retained_quantizer().cloned(),
        }))
    }
    fn build_sub_index_statistics(&self) -> Result<serde_json::Value> {
        super::statistics::build_v2_sub_index_statistics(
            &self.sub_index_metadata,
            serde_json::to_value(self.storage.metadata())?,
            S::name(),
            Q::quantization_type(),
            self.distance_type,
        )
    }

    pub(super) fn write_statistics_json(&self, out: &mut Vec<u8>) -> Result<String> {
        let (sub_index_type, quantization_type) = self.sub_index_type();
        super::statistics::write_v2_statistics_json(
            super::statistics::V2IvfStatisticsInput {
                index_type: index_type_string(sub_index_type, quantization_type),
                uuid: self.uuid.to_string(),
                uri: self.uri.clone(),
                distance_type: self.distance_type,
                num_partitions: self.ivf.num_partitions(),
                sub_index_metadata: &self.sub_index_metadata,
                store_metadata: self.storage.metadata(),
                sub_index_name: S::name(),
                quantization_type: Q::quantization_type(),
                centroids: self.ivf.centroids.as_ref().unwrap(),
                loss: self.ivf.loss(),
            },
            |part_id| self.storage.partition_size(part_id) as u32,
            out,
        )
    }
}

#[async_trait]
impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> Index for IVFIndex<S, Q> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    async fn prewarm(&self) -> Result<()> {
        // Every IVF index loaded its resident store when it opened, and its
        // handle keeps it for the index's life, so prewarm has none to load.
        debug_assert!(
            !self.storage.resident_columns_enabled()
                || self.storage.resident_columns().loaded_bytes().is_some(),
            "IVF_RQ index {} prewarms with a resident store its open did not load",
            self.uuid
        );
        if self.uses_rabit_plane_cache() {
            let index_cache = self.raw_cache.with_load_origin(CacheLoadOrigin::Warm);
            self.storage.prewarm_planes(&index_cache).await?;
        } else {
            self.prewarm_all_partitions().await?;
        }
        Ok(())
    }

    fn supports_scoped_prewarm(&self) -> bool {
        true
    }

    async fn verify_prewarm_residency(&self) -> Result<()> {
        for partition in 0..self.ivf.num_partitions() {
            let resident = if self.uses_rabit_plane_cache() {
                self.raw_cache
                    .peek_resident_with_key(&self.storage.plane_key(partition, 0))
                    .await
                    && self
                        .raw_cache
                        .peek_resident_with_key(&self.storage.plane_key(partition, 1))
                        .await
            } else if Q::quantization_type() == QuantizationType::Product {
                self.index_cache
                    .peek_resident_with_key(&PqPartitionKey::<S>::new(partition))
                    .await
            } else if self.caches_partition_codes() {
                self.raw_cache
                    .peek_resident_with_key(&PartitionCodesKey { partition })
                    .await
            } else {
                self.index_cache
                    .peek_resident_with_key(&IVFPartitionKey::<S, Q>::new(partition))
                    .await
            };
            if !resident {
                let capacity = self.raw_cache.capacity_bytes().unwrap_or_default();
                return Err(Error::invalid_input(format!(
                    "IVF segment {} partition {partition} is no longer resident after prewarm (cache capacity {capacity} bytes)",
                    self.uuid
                )));
            }
        }
        Ok(())
    }

    fn index_type(&self) -> IndexType {
        let (sub, quant) = self.sub_index_type();
        super::compatibility::index_type_from_ivf_state(sub, quant)
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        let partitions_statistics = (0..self.ivf.num_partitions())
            .map(|part_id| IvfIndexPartitionStatistics {
                size: self.storage.partition_size(part_id) as u32,
            })
            .collect::<Vec<_>>();

        let centroid_vecs = maybe_centroids_for_stats(self.ivf.centroids.as_ref().unwrap())?;

        let (sub_index_type, quantization_type) = self.sub_index_type();
        let index_type = index_type_string(sub_index_type, quantization_type);
        let sub_index = self.build_sub_index_statistics()?;

        Ok(serde_json::to_value(IvfIndexStatistics {
            index_type,
            uuid: self.uuid.to_string(),
            uri: self.uri.clone(),
            metric_type: self.distance_type.to_string(),
            num_partitions: self.ivf.num_partitions(),
            sub_index,
            partitions: partitions_statistics,
            centroids: centroid_vecs,
            loss: self.ivf.loss(),
            index_file_version: IndexFileVersion::V3,
        })?)
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        unimplemented!(
            "this method is only needed for migrating older manifests, not for this new index"
        )
    }
}

#[async_trait]
impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> VectorIndex for IVFIndex<S, Q> {
    async fn prewarm_partitions(&self, partition_ids: &[usize]) -> Result<()> {
        if let Some(partition_id) = partition_ids
            .iter()
            .find(|&&id| id >= self.ivf.num_partitions())
        {
            return Err(Error::invalid_input(format!(
                "partition_id={partition_id} out of range 0..{}",
                self.ivf.num_partitions()
            )));
        }
        let mut selected = partition_ids.to_vec();
        selected.sort_unstable();
        selected.dedup();
        if self.uses_rabit_plane_cache() {
            let cache = self.raw_cache.with_load_origin(CacheLoadOrigin::Warm);
            return self
                .storage
                .prewarm_partition_planes(&cache, &selected)
                .await;
        }
        let parallelism =
            prewarm_parallelism(self.io_parallelism, get_num_compute_intensive_cpus());
        stream::iter(selected)
            .map(|partition_id| self.prewarm_partition_window(partition_id..partition_id + 1))
            .buffer_unordered(parallelism)
            .try_collect::<Vec<_>>()
            .await?;
        Ok(())
    }

    async fn search(
        &self,
        _query: &Query,
        _pre_filter: Arc<dyn PreFilter>,
        _metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        unimplemented!(
            "IVFIndex not currently used as sub-index and top-level indices do partition-aware search"
        )
    }

    fn find_partitions(&self, query: &Query) -> Result<(UInt32Array, Float32Array)> {
        let dt = if self.distance_type == DistanceType::Cosine {
            DistanceType::L2
        } else {
            self.distance_type
        };

        let max_nprobes = query.maximum_nprobes.unwrap_or(self.ivf.num_partitions());

        self.ivf.find_partitions(&query.key, max_nprobes, dt)
    }

    fn total_partitions(&self) -> usize {
        self.ivf.num_partitions()
    }

    #[instrument(level = "debug", skip(self, pre_filter, metrics))]
    async fn search_in_partition(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        self.search_loaded_partition(
            partition_id,
            query,
            pre_filter,
            metrics,
            self.load_query_partition(partition_id, metrics),
        )
        .await
    }

    async fn prepare_partition_rows(
        &self,
        partition_id: usize,
        queries: &[Query],
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<PreparedPartitionRows> {
        let _prepare_timer = IndexTimer::new(metrics, IndexTiming::PartitionPrepare);
        let part_entry = self.load_query_partition(partition_id, metrics).await?;
        {
            let _wait_timer = IndexTimer::new(metrics, IndexTiming::PrefilterWait);
            pre_filter.wait_for_ready().await?;
        }
        let pre_filter =
            Self::prefilter_for_partition(&self.index_cache, partition_id, &part_entry, pre_filter)
                .await?;
        let partition_centroid = self.ivf.centroid(partition_id);
        let queries = queries
            .iter()
            .map(|query| {
                let prepared = Self::preprocess_partition_query(
                    self.use_query_residual,
                    self.use_residual_scratch,
                    partition_id,
                    partition_centroid.as_ref(),
                    query,
                )?;
                Ok((prepared, query.key.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PreparedPartitionRows {
            size_bytes: part_entry.size_bytes(),
            handle: Box::new(PartitionRowsScan::<S, Q> {
                partition_id,
                part_entry,
                pre_filter,
                partition_centroid,
                queries,
                _in_flight: self.prepared_partitions.track(),
            }),
        })
    }

    fn score_prepared_partition_rows(
        &self,
        prepared: PreparedPartitionRows,
        metrics: &dyn MetricsCollector,
    ) -> Result<PartitionRowDistances> {
        let PartitionRowsScan {
            partition_id,
            part_entry,
            pre_filter,
            partition_centroid,
            queries,
            _in_flight,
        } = *prepared
            .handle
            .downcast::<PartitionRowsScan<S, Q>>()
            .map_err(|_| Error::internal("failed to downcast prepared partition rows"))?;
        if queries.is_empty() || pre_filter.selects_nothing() {
            return Ok(PartitionRowDistances {
                row_ids: Arc::from([]),
                distances: vec![Vec::new(); queries.len()],
            });
        }
        let _search_timer = IndexTimer::new(metrics, IndexTiming::Search);
        let storage = &part_entry.storage;
        let mask = (!pre_filter.is_empty()).then(|| pre_filter.mask());
        let rows = PartitionRows::new(storage.row_ids(), mask.as_deref());
        metrics.record_comparisons(rows.num_vectors() * queries.len());
        let rotated_partition_centroid =
            rotated_partition_centroid_slice(self.rq_search_cache.as_deref(), partition_id);
        let distances = self.scratch_pool.with_scratch(|scratch| {
            queries
                .into_iter()
                .map(|(query, original_key)| {
                    let raw_query_context = self.prepare_rq_raw_query_context(&original_key)?;
                    let residual = Self::query_context_for_scratch(
                        self.use_query_residual,
                        self.use_residual_scratch,
                        partition_id,
                        partition_centroid.as_ref(),
                        rotated_partition_centroid,
                        raw_query_context.as_deref(),
                    )?;
                    let dist_calc = storage.dist_calculator_with_scratch(
                        query.key,
                        query.dist_q_c,
                        residual,
                        &mut scratch.query_f32,
                        DistanceCalculatorOptions {
                            approx_mode: query.approx_mode,
                        },
                    );
                    // Score as a FLAT sub-index search does: every row in one
                    // batch when nothing is filtered, else row by row.
                    Ok(if mask.is_some() {
                        rows.min_per_row(|offset| dist_calc.distance(offset))
                    } else {
                        dist_calc.distance_all_with_scratch(
                            storage.len(),
                            &mut scratch.distances,
                            &mut scratch.u16,
                            &mut scratch.u8,
                            &mut scratch.u32,
                        );
                        rows.min_per_row(|offset| scratch.distances[offset as usize])
                    })
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(PartitionRowDistances {
            row_ids: rows.row_ids,
            distances,
        })
    }

    fn score_prepared_partition_rows_canonical(
        &self,
        prepared: PreparedPartitionRows,
        metrics: &dyn MetricsCollector,
    ) -> Result<PartitionRowDistances> {
        let PartitionRowsScan {
            partition_id,
            part_entry,
            pre_filter,
            partition_centroid,
            queries,
            _in_flight,
        } = *prepared
            .handle
            .downcast::<PartitionRowsScan<S, Q>>()
            .map_err(|_| Error::internal("failed to downcast prepared partition rows"))?;
        if queries.is_empty() || pre_filter.selects_nothing() {
            return Ok(PartitionRowDistances {
                row_ids: Arc::from([]),
                distances: vec![Vec::new(); queries.len()],
            });
        }
        let _search_timer = IndexTimer::new(metrics, IndexTiming::Search);
        let storage = &part_entry.storage;
        let mask = (!pre_filter.is_empty()).then(|| pre_filter.mask());
        let rows = PartitionRows::new(storage.row_ids(), mask.as_deref());
        metrics.record_comparisons(rows.num_vectors() * queries.len());

        // Path 1: IVF_FLAT — score directly with canonical non-FMA kernels (cross-ISA bit-identical;
        // Float64 vectors preserve f64 precision prior to the final f32 score cast).
        if let Some(vectors) = storage.canonical_flat_vectors() {
            let metric = storage.distance_type();
            let mut row_scratch = Vec::with_capacity(vectors.value_length() as usize);
            let mut distances = Vec::with_capacity(queries.len());
            for (_query, original_key) in queries {
                let per_row = if vectors.value_type() == arrow_schema::DataType::Float64 {
                    let query_f64 =
                        lance_index::vector::canonical::array_to_f64_vec(original_key.as_ref())?;
                    rows.min_per_row(|offset| {
                        lance_index::vector::canonical::canonical_score_fsl_row_f64(
                            metric,
                            &query_f64,
                            vectors,
                            offset as usize,
                        )
                        .ok()
                        .flatten()
                        .unwrap_or(f32::NAN)
                    })
                } else {
                    let query_f32 =
                        lance_index::vector::canonical::array_to_f32_vec(original_key.as_ref())?;
                    rows.min_per_row(|offset| {
                        lance_index::vector::canonical::canonical_score_fsl_row(
                            metric,
                            &query_f32,
                            vectors,
                            offset as usize,
                            &mut row_scratch,
                        )
                        .ok()
                        .flatten()
                        .unwrap_or(f32::NAN)
                    })
                };
                distances.push(per_row);
            }
            return Ok(PartitionRowDistances {
                row_ids: rows.row_ids,
                distances,
            });
        }

        // Path 2: IVF_RQ — isolate canonical rotated centroid & query context from native
        // `self.rq_search_cache` so native AVX-512/FMA rotations are never reused.
        if Q::quantization_type() == QuantizationType::Rabit {
            let rq_opt = match self.storage.quantizer()? {
                Quantizer::Rabit(rq) => Some(rq),
                _ => None,
            };
            let canonical_rotated_centroid: Option<Box<[f32]>> = if !self.use_query_residual
                && S::name() != HNSW::name()
                && let Some(rq) = rq_opt.as_ref()
                && let Some(centroids) = self.ivf.centroids.as_ref()
                && partition_id < centroids.len()
                && rq.validate_centroid_rotation(centroids).is_ok()
            {
                Some(rq.canonical_rotate_single_fsl_to_f32_validated(centroids, partition_id))
            } else {
                None
            };
            let rotated_centroid_slice = canonical_rotated_centroid.as_deref();
            let distances = self.scratch_pool.with_scratch(|scratch| {
                queries
                    .into_iter()
                    .map(|(query, original_key)| {
                        let raw_query_context = if !self.use_query_residual
                            && S::name() != HNSW::name()
                            && let Some(rq) = rq_opt.as_ref()
                            && rq.metadata_ref().query_estimator == RabitQueryEstimator::RawQuery
                        {
                            Some(Arc::new(
                                rq.metadata_ref()
                                    .prepare_canonical_raw_query_context(original_key.as_ref())?,
                            ))
                        } else {
                            None
                        };
                        let residual = Self::query_context_for_scratch(
                            self.use_query_residual,
                            self.use_residual_scratch,
                            partition_id,
                            partition_centroid.as_ref(),
                            rotated_centroid_slice,
                            raw_query_context.as_deref(),
                        )?;
                        let dist_calc = storage.dist_calculator_canonical_with_scratch(
                            query.key,
                            query.dist_q_c,
                            residual,
                            &mut scratch.query_f32,
                            DistanceCalculatorOptions {
                                approx_mode: query.approx_mode,
                            },
                        );
                        // Always score via per-row `distance(offset)` on the canonical path so
                        // SIMD/FastScan LUT batch paths are bypassed and scores stay bit-identical
                        // across x86-SSE/AVX2/AVX-512 and ARM64-NEON.
                        Ok(rows.min_per_row(|offset| dist_calc.distance(offset)))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            return Ok(PartitionRowDistances {
                row_ids: rows.row_ids,
                distances,
            });
        }

        // Path 3: IVF_PQ / IVF_SQ — canonical non-FMA distance table + deterministic scalar sum.
        let distances = self.scratch_pool.with_scratch(|scratch| {
            queries
                .into_iter()
                .map(|(query, _original_key)| {
                    let residual = Self::query_context_for_scratch(
                        self.use_query_residual,
                        self.use_residual_scratch,
                        partition_id,
                        partition_centroid.as_ref(),
                        None,
                        None,
                    )?;
                    let dist_calc = storage.dist_calculator_canonical_with_scratch(
                        query.key,
                        query.dist_q_c,
                        residual,
                        &mut scratch.query_f32,
                        DistanceCalculatorOptions {
                            approx_mode: query.approx_mode,
                        },
                    );
                    Ok(rows.min_per_row(|offset| dist_calc.distance(offset)))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(PartitionRowDistances {
            row_ids: rows.row_ids,
            distances,
        })
    }

    async fn search_in_partition_with_candidates(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        candidate_limit: usize,
    ) -> Result<PartitionSearchResult> {
        // Dispatch only the supported concrete types, keeping the scoring
        // machinery out of every other S × Q instantiation.
        if let Some(index) = (self as &dyn Any).downcast_ref::<RabitIndex>() {
            return index
                .search_quantized_partition_with_candidates(
                    partition_id,
                    query,
                    pre_filter,
                    metrics,
                    candidate_limit,
                )
                .await;
        }
        if let Some(index) =
            (self as &dyn Any).downcast_ref::<IVFIndex<FlatIndex, ScalarQuantizer>>()
        {
            return index
                .search_quantized_partition_with_candidates(
                    partition_id,
                    query,
                    pre_filter,
                    metrics,
                    candidate_limit,
                )
                .await;
        }
        if let Some(index) = (self as &dyn Any).downcast_ref::<IvfHnswSqIndex>() {
            return index
                .search_quantized_partition_with_candidates(
                    partition_id,
                    query,
                    pre_filter,
                    metrics,
                    candidate_limit,
                )
                .await;
        }
        Err(Error::not_supported(format!(
            "candidate-producing search is not supported for {}",
            self.index_type()
        )))
    }

    async fn score_partition_candidates(
        &self,
        partition_id: usize,
        query: &Query,
        offsets_in_partition: &[u32],
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        if let Some(index) = (self as &dyn Any).downcast_ref::<RabitIndex>() {
            return index
                .score_quantized_partition_candidates(
                    partition_id,
                    query,
                    offsets_in_partition,
                    metrics,
                )
                .await;
        }
        if let Some(index) =
            (self as &dyn Any).downcast_ref::<IVFIndex<FlatIndex, ScalarQuantizer>>()
        {
            return index
                .score_quantized_partition_candidates(
                    partition_id,
                    query,
                    offsets_in_partition,
                    metrics,
                )
                .await;
        }
        if let Some(index) = (self as &dyn Any).downcast_ref::<IvfHnswSqIndex>() {
            return index
                .score_quantized_partition_candidates(
                    partition_id,
                    query,
                    offsets_in_partition,
                    metrics,
                )
                .await;
        }
        Err(Error::not_supported(format!(
            "selected-candidate scoring is not supported for {}",
            self.index_type()
        )))
    }

    async fn prepare_partition_search(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<PreparedPartitionSearchHandle> {
        let raw_query_context = self.prepare_rq_raw_query_context(&query.key)?;
        Ok(Box::new(
            self.prepare_partition(
                partition_id,
                Arc::new(query.clone()),
                query.dist_q_c,
                pre_filter,
                metrics,
                raw_query_context,
                true,
                self.load_query_partition(partition_id, metrics),
            )
            .await?,
        ))
    }

    fn search_prepared_partition(
        &self,
        prepared: PreparedPartitionSearchHandle,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        let prepared = prepared
            .downcast::<PreparedPartitionSearch<S, Q>>()
            .map_err(|_| Error::internal("failed to downcast prepared partition search"))?;
        self.scratch_pool
            .with_scratch(|scratch| prepared.search(metrics, scratch))
    }

    fn supports_prepared_partition_search(&self) -> bool {
        true
    }

    fn auto_query_parallelism(&self, cpu_pool_size: usize) -> usize {
        if S::supports_global_topk_heap() {
            1
        } else {
            cpu_pool_size.max(1)
        }
    }

    fn preloads_partitions(&self) -> bool {
        Self::preloads_partitions(self)
    }

    async fn count_cold_partitions(&self, partition_ids: &[u32], stop_at: usize) -> usize {
        if stop_at == 0 || partition_ids.is_empty() {
            return 0;
        }
        let index_enabled = self.index_cache.is_enabled();
        let raw_enabled = self.raw_cache.is_enabled();
        if !index_enabled && !raw_enabled {
            return partition_ids.len().min(stop_at);
        }
        let mut cold = 0usize;
        let check_rabit_planes = raw_enabled && self.storage.supports_rabit_planes();
        for &part_id in partition_ids {
            let part_id = part_id as usize;
            // Check RaBitQ plane key FIRST on IVF-RQ indices so warm partitions hit on
            // the first read-only cache peek instead of missing two unused keys first.
            if check_rabit_planes
                && self
                    .raw_cache
                    .peek_tier_with_key(&self.storage.plane_key(part_id, 0))
                    .await
                    != CacheTier::Absent
            {
                continue;
            }
            if raw_enabled
                && self
                    .raw_cache
                    .peek_tier_with_key(&PartitionCodesKey { partition: part_id })
                    .await
                    != CacheTier::Absent
            {
                continue;
            }
            if index_enabled
                && self
                    .index_cache
                    .peek_tier_with_key(&IVFPartitionKey::<S, Q>::new(part_id))
                    .await
                    != CacheTier::Absent
            {
                continue;
            }
            cold += 1;
            if cold >= stop_at {
                break;
            }
        }
        cold
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_partitions(
        self: Arc<Self>,
        query: Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        start_idx: usize,
        end_idx: usize,
        pre_filter: Arc<dyn PreFilter>,
        control: Option<Arc<dyn PartitionSearchControl>>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<SendableRecordBatchStream> {
        #[cfg(test)]
        let has_test_observation = partition_search::test_observation::current().is_some();
        #[cfg(not(test))]
        let has_test_observation = false;
        let is_governed = search_memory().is_some();
        if !has_test_observation
            && !is_governed
            && control.is_none()
            && self.rabit_scan.is_none()
            && !self.preloads_partitions()
            && !self.uses_rabit_plane_cache()
            && !self.use_query_residual
            && self.storage.supports_rabit_planes()
            && (!self.caches_partition_codes()
                || self.storage.resident_columns().loaded_store().is_some())
        {
            let any_arc: Arc<dyn Any + Send + Sync> = self.clone();
            if let Ok(rabit_index) = any_arc.downcast::<RabitIndex>()
                && let Some(stream) = rabit_direct::search_rabit_direct(
                    rabit_index,
                    query.clone(),
                    partitions.clone(),
                    q_c_dists.clone(),
                    start_idx,
                    end_idx,
                    pre_filter.clone(),
                    metrics.clone(),
                )
                .await?
            {
                return Ok(stream);
            }
        }
        let native_rabit_scan = self.rabit_scan.clone().map(|strategy| NativeRabitScan {
            index: self.clone(),
            strategy,
        });
        // A search without early stopping can plan one read for the range.
        // Governed searches prepare only the partitions they have reserved.
        // Budgeted searches load each partition under its own reservation.
        let (source, preloaded_probes): (Arc<dyn PartitionSearchSource>, usize) = if !is_governed
            && metrics.read_budget().is_none()
            && control.is_none()
            && partitions.len() == q_c_dists.len()
            && start_idx <= end_idx
            && end_idx <= partitions.len()
            && self.preloads_partitions()
            && !(S::supports_global_topk_heap() && pre_filter.selects_nothing())
        {
            let partition_ids = (start_idx..end_idx).map(|idx| partitions.value(idx) as usize);
            let entries = self
                .preload_partitions(partition_ids, metrics.as_ref())
                .await?;
            let preloaded_probes = (start_idx..end_idx)
                .filter(|&idx| entries.contains_key(&(partitions.value(idx) as usize)))
                .count();
            (
                Arc::new(request_planning::PreloadedPartitions::new(self, entries)),
                preloaded_probes,
            )
        } else {
            (self, 0)
        };
        partition_search::search_partitions(
            source,
            S::supports_global_topk_heap(),
            native_rabit_scan,
            PartitionSearchRequest {
                query,
                partitions,
                q_c_dists,
                start_idx,
                end_idx,
                pre_filter,
                control,
                metrics,
                preloaded_probes,
            },
        )
        .await
    }

    fn supports_batch_partition_search(&self) -> bool {
        S::supports_global_topk_heap()
    }

    async fn search_partitions_batch(
        self: Arc<Self>,
        query: Query,
        partitions_per_query: Vec<Arc<UInt32Array>>,
        q_c_dists_per_query: Vec<Arc<Float32Array>>,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> Result<Vec<RecordBatch>> {
        if !S::supports_global_topk_heap() {
            return Err(Error::not_supported(
                "batch partition search requires a global top-k heap sub-index",
            ));
        }
        #[cfg(test)]
        let has_test_observation = partition_search::test_observation::current().is_some();
        #[cfg(not(test))]
        let has_test_observation = false;
        // Direct RaBitQ loads bypass per-partition admission.
        if !has_test_observation
            && search_memory().is_none()
            && self.rabit_scan.is_none()
            && !self.preloads_partitions()
            && !self.uses_rabit_plane_cache()
            && !self.use_query_residual
            && self.storage.supports_rabit_planes()
            && (!self.caches_partition_codes()
                || self.storage.resident_columns().loaded_store().is_some())
        {
            let any_arc: Arc<dyn Any + Send + Sync> = self.clone();
            if let Ok(rabit_index) = any_arc.downcast::<RabitIndex>()
                && let Some(batches) = rabit_direct::search_rabit_direct_batch(
                    rabit_index,
                    query.clone(),
                    partitions_per_query.clone(),
                    q_c_dists_per_query.clone(),
                    pre_filter.clone(),
                    metrics.clone(),
                )
                .await?
            {
                return Ok(batches);
            }
        }
        partition_search::search_partitions_batch(
            self,
            query,
            partitions_per_query,
            q_c_dists_per_query,
            pre_filter,
            metrics,
        )
        .await
    }

    fn is_loadable(&self) -> bool {
        false
    }

    fn use_residual(&self) -> bool {
        false
    }

    async fn load(
        &self,
        _reader: Arc<dyn Reader>,
        _offset: usize,
        _length: usize,
    ) -> Result<Box<dyn VectorIndex>> {
        Err(Error::index("Flat index does not support load".to_string()))
    }

    async fn partition_reader(
        &self,
        partition_id: usize,
        with_vector: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<SendableRecordBatchStream> {
        if !with_vector {
            let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
            self.validate_partition_id(partition_id)?;
            if Q::quantization_type() == QuantizationType::Product {
                let pq_schema =
                    Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                        ROW_ID,
                        DataType::UInt64,
                        false,
                    )]));
                let cache_key = PqPartitionKey::<S>::new(partition_id);
                let batch =
                    if let Some(entry) = self.index_cache.get_resident_with_key(&cache_key).await {
                        metrics.record_index_cache_hit();
                        let row_ids = entry.row_id_column()?;
                        let batch = RecordBatch::try_new(pq_schema.clone(), vec![row_ids])?;
                        Self::compact_row_id_batch(batch)?
                    } else {
                        let batch = self
                            .storage
                            .read_partition_row_ids(partition_id, metrics.io_stats().as_ref())
                            .await?;
                        let row_ids = batch
                            .column_by_name(ROW_ID)
                            .ok_or_else(|| Error::schema(format!("column {ROW_ID} not found")))?
                            .clone();
                        RecordBatch::try_new(pq_schema.clone(), vec![row_ids])?
                    };
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    pq_schema,
                    stream::iter([Ok(batch)]),
                )));
            }
            if !self.caches_partition_codes() {
                let cache_key = IVFPartitionKey::<S, Q>::new(partition_id);
                if let Some(partition) = self.index_cache.get_resident_with_key(&cache_key).await {
                    metrics.record_index_cache_hit();
                    return Self::project_partition_stream(&partition.storage, false);
                }
            }
            let batch = self
                .storage
                .read_partition_row_ids(partition_id, metrics.io_stats().as_ref())
                .await?;
            let schema = batch.schema();
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter([Ok(batch)]),
            )));
        }
        // The stream leaves the index: its caller may hold the batches after
        // the index, and its lease on the resident store, are gone, where a
        // view of the store would keep a whole store column alive, uncharged.
        let partition = self
            .load_partition_attached(partition_id, false, ResidentAttach::Copy, metrics)
            .await?;
        Self::project_partition_stream(&partition.storage, true)
    }

    fn supports_row_id_only_partition_reader(&self) -> bool {
        true
    }

    async fn partition_storage_batches(&self, partition_id: usize) -> Result<Vec<RecordBatch>> {
        let storage = self.load_partition_storage(partition_id, None).await?;
        Ok(storage.to_batches()?.collect())
    }

    fn supports_pairwise_vectors(&self) -> bool {
        true
    }

    async fn prepare_pairwise_partition(
        &self,
        partition_id: usize,
        batch_size: usize,
        memory_limit: usize,
        spill_store: &dyn lance_io::spill::SpillStore,
    ) -> Result<lance_index::vector::pairwise::PairwisePartition> {
        if partition_id >= self.ivf.num_partitions() {
            return Err(Error::invalid_input(format!(
                "partition_id={partition_id} out of range 0..{}",
                self.ivf.num_partitions()
            )));
        }
        let centroid = self.ivf.centroid(partition_id).ok_or_else(|| {
            Error::invalid_input(format!("partition_id={partition_id} has no centroid"))
        })?;
        self.storage
            .prepare_pairwise_partition(
                partition_id,
                batch_size,
                memory_limit,
                centroid,
                spill_store,
            )
            .await
    }

    async fn to_batch_stream(&self, _with_vector: bool) -> Result<SendableRecordBatchStream> {
        unimplemented!("this method is for only sub index");
    }

    fn num_rows(&self) -> u64 {
        self.storage.num_rows()
    }

    fn row_ids(&self) -> Box<dyn Iterator<Item = &'_ u64> + '_> {
        todo!("this method is for only IVF_HNSW_* index");
    }

    async fn remap(&mut self, _mapping: &RowAddrRemap) -> Result<()> {
        Err(Error::index(
            "Remapping IVF in this way not supported".to_string(),
        ))
    }

    async fn remap_streaming(&mut self, _translator: &RowAddrTranslator) -> Result<()> {
        // No mapping to materialize for an index that cannot be remapped.
        Err(Error::index(
            "Remapping IVF in this way not supported".to_string(),
        ))
    }

    fn ivf_model(&self) -> &IvfModel {
        &self.ivf
    }

    fn quantizer(&self) -> Quantizer {
        self.storage.quantizer().unwrap()
    }

    fn partition_size(&self, part_id: usize) -> usize {
        self.storage.partition_size(part_id)
    }

    fn ivf_partition_entry_counts(&self) -> Result<Option<Vec<u64>>> {
        let lengths = &self.storage.ivf().lengths;
        let partitions = self.ivf.num_partitions();
        if lengths.len() != partitions {
            return Err(Error::index(format!(
                "IVF model has {partitions} partitions but vector storage has {}",
                lengths.len()
            )));
        }
        Ok(Some(lengths.iter().copied().map(u64::from).collect()))
    }

    async fn ivf_partition_load_bytes(&self, partition_id: usize) -> Result<Option<u64>> {
        Ok(self
            .native_partition_load_plan(partition_id)
            .await?
            .and_then(|plan| plan.bytes.map(|b| b as u64)))
    }

    fn ivf_partition_payload_bytes(&self) -> Result<Option<Vec<u64>>> {
        Ok(self.payload_bytes()?.map(<[u64]>::to_vec))
    }

    async fn ivf_row_ids(&self) -> Result<Option<stream::BoxStream<'static, Result<UInt64Array>>>> {
        if self.storage.num_partitions() != self.ivf.num_partitions() {
            return Err(Error::index(format!(
                "IVF model has {} partitions but vector storage has {}",
                self.ivf.num_partitions(),
                self.storage.num_partitions()
            )));
        }
        self.storage.row_id_batches().await.map(Some)
    }

    /// the index type of this vector index.
    fn sub_index_type(&self) -> (SubIndexType, QuantizationType) {
        (S::name().try_into().unwrap(), Q::quantization_type())
    }

    fn metric_type(&self) -> DistanceType {
        self.distance_type
    }

    fn open_io_stats(&self) -> Option<ScanStats> {
        Some(self.open_io_stats)
    }
}

pub type IvfFlatIndex = IVFIndex<FlatIndex, FlatQuantizer>;
pub type IvfPq = IVFIndex<FlatIndex, ProductQuantizer>;
pub type IvfHnswSqIndex = IVFIndex<HNSW, ScalarQuantizer>;
pub type IvfHnswPqIndex = IVFIndex<HNSW, ProductQuantizer>;

// Only the concrete RQ and SQ dispatch above instantiates these methods.
#[async_trait]
pub(crate) trait SharedQuantizedPartition: Send + Sync {
    /// Score one query against this partition. Only unbounded IVF_RQ passes
    /// a Fast discovery budget. Every other case uses native flat top-k.
    async fn search(&self, query: &Query) -> Result<RecordBatch>;
}

/// Keep the partition's task or read reservations alive across all scorers.
struct HeldQuantizedPartition<'a> {
    partition: Box<dyn SharedQuantizedPartition + 'a>,
    holder: Arc<PartitionReservation>,
}

#[async_trait]
impl SharedQuantizedPartition for HeldQuantizedPartition<'_> {
    async fn search(&self, query: &Query) -> Result<RecordBatch> {
        // In scope, CPU work the search dispatches keeps the holder until it
        // finishes, even when this search is cancelled first.
        with_partition_memory(Some(self.holder.clone()), self.partition.search(query)).await
    }
}

/// Use the same holder for loading and scoring so uncached data keeps its
/// read charge when the task pool reserved no bytes.
pub(crate) async fn load_shared_quantized_partition<'a>(
    index: &'a dyn VectorIndex,
    partition_id: usize,
    pre_filter: Arc<dyn PreFilter>,
    metrics: &'a dyn MetricsCollector,
    candidate_limit: Option<usize>,
    reservation: Option<Arc<PartitionReservation>>,
) -> Result<Box<dyn SharedQuantizedPartition + 'a>> {
    let load =
        load_unheld_quantized_partition(index, partition_id, pre_filter, metrics, candidate_limit);
    let (partition, holder) = match reservation {
        Some(holder) => (
            with_partition_memory(Some(holder.clone()), load).await,
            holder,
        ),
        None => with_partition_holder(load).await,
    };
    Ok(Box::new(HeldQuantizedPartition {
        partition: partition?,
        holder,
    }))
}

async fn load_unheld_quantized_partition<'a>(
    index: &'a dyn VectorIndex,
    partition_id: usize,
    pre_filter: Arc<dyn PreFilter>,
    metrics: &'a dyn MetricsCollector,
    candidate_limit: Option<usize>,
) -> Result<Box<dyn SharedQuantizedPartition + 'a>> {
    if let Some(index) = index.as_any().downcast_ref::<RabitIndex>() {
        return index
            .load_quantized_batch_partition(partition_id, pre_filter, metrics, candidate_limit)
            .await;
    }
    if let Some(index) = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, ScalarQuantizer>>()
    {
        return index
            .load_quantized_batch_partition(partition_id, pre_filter, metrics, None)
            .await;
    }
    Err(Error::internal(format!(
        "shared quantized refinement requires flat IVF_RQ or IVF_SQ, got {}",
        index.index_type()
    )))
}

/// Pin all inputs for [`load_shared_quantized_partition`] or estimate the
/// load in bytes. Returns `None` for unsupported index types.
pub(crate) async fn quantized_partition_inputs(
    index: &dyn VectorIndex,
    partition: usize,
    is_reranking: bool,
) -> Result<Option<PartitionInputs>> {
    if let Some(index) = index.as_any().downcast_ref::<RabitIndex>() {
        index
            .quantized_batch_inputs(partition, is_reranking)
            .await
            .map(Some)
    } else if let Some(index) = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, ScalarQuantizer>>()
    {
        index
            .quantized_batch_inputs(partition, false)
            .await
            .map(Some)
    } else {
        Ok(None)
    }
}

/// Predict whether the shared quantized loader must fetch partition data.
pub(crate) async fn quantized_partition_cache_miss(
    index: &dyn VectorIndex,
    partition: usize,
    is_reranking: bool,
) -> bool {
    async fn cache_miss<Q: Quantization + 'static>(
        index: &IVFIndex<FlatIndex, Q>,
        partition: usize,
        is_reranking: bool,
    ) -> bool {
        // Fast-to-Accurate reranking uses load_partition, even for an index
        // whose native partition search uses separate sign and exact planes.
        if !is_reranking && index.uses_rabit_plane_cache() {
            for plane in [0, 1] {
                if index
                    .raw_cache
                    .peek_tier_with_key(&index.storage.plane_key(partition, plane))
                    .await
                    == CacheTier::Absent
                {
                    return true;
                }
            }
            false
        } else if index.caches_partition_codes() {
            index
                .raw_cache
                .peek_tier_with_key(&PartitionCodesKey { partition })
                .await
                == CacheTier::Absent
        } else {
            index
                .index_cache
                .peek_tier_with_key(&IVFPartitionKey::<FlatIndex, Q>::new(partition))
                .await
                == CacheTier::Absent
        }
    }

    if let Some(index) = index.as_any().downcast_ref::<RabitIndex>() {
        cache_miss(index, partition, is_reranking).await
    } else if let Some(index) = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, ScalarQuantizer>>()
    {
        cache_miss(index, partition, false).await
    } else {
        false
    }
}

struct QuantizedBatchPartition<'a, Q: Quantization + 'static> {
    index: &'a IVFIndex<FlatIndex, Q>,
    partition_id: usize,
    entry: Arc<PartitionEntry<FlatIndex, Q>>,
    pre_filter: Arc<dyn PreFilter>,
    metrics: &'a dyn MetricsCollector,
    candidate_limit: Option<usize>,
}

#[async_trait]
impl<Q: Quantization + 'static> SharedQuantizedPartition for QuantizedBatchPartition<'_, Q> {
    async fn search(&self, query: &Query) -> Result<RecordBatch> {
        let Some(candidate_limit) = self.candidate_limit else {
            return self
                .index
                .search_loaded_partition(
                    self.partition_id,
                    query,
                    self.pre_filter.clone(),
                    self.metrics,
                    std::future::ready(Ok(self.entry.clone())),
                )
                .await;
        };
        let mut coarse_query = query.clone();
        coarse_query.approx_mode = ApproxMode::Fast;
        let candidates = self
            .index
            .search_loaded_partition_with_candidates(
                self.partition_id,
                &coarse_query,
                self.pre_filter.clone(),
                self.metrics,
                candidate_limit,
                std::future::ready(Ok(self.entry.clone())),
            )
            .await?;
        let offsets = candidates
            .candidates
            .into_iter()
            .map(|candidate| candidate.offset_in_partition)
            .collect::<Vec<_>>();
        // Discovery already loaded the complete codes. Rescoring addresses
        // that same storage by this query's physical offsets.
        self.index
            .score_loaded_partition_candidates(
                self.partition_id,
                query,
                &offsets,
                self.metrics,
                std::future::ready(Ok(self.entry.clone())),
            )
            .await
    }
}

/// The cache entries a quantized batch search builds one partition from.
enum ResidentPartition<Q: Quantization + 'static> {
    Entry(Arc<PartitionEntry<FlatIndex, Q>>),
    Codes(Arc<PartitionCodes>),
    /// In [`RABIT_PARTITION_PLANES`] order.
    Planes(Vec<Arc<PlaneBatch>>),
}

impl<Q: Quantization + 'static> From<ResidentPartition<Q>> for PartitionInputs {
    fn from(resident: ResidentPartition<Q>) -> Self {
        Self::Resident(Arc::new(resident))
    }
}

/// Skip the counted lookup on a known miss. Only an acquired entry can
/// back a zero-byte admission.
async fn resident_entry<K>(cache: &WeakLanceCache, key: &K) -> Option<Arc<K::ValueType>>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    if !is_resident(cache, key).await {
        return None;
    }
    cache.get_resident_with_key(key).await
}

impl<Q: Quantization + 'static> IVFIndex<FlatIndex, Q> {
    /// Match the cache keys used by [`Self::load_quantized_batch_partition`].
    /// RaBitQ reranking bypasses the plane cache and uses codes or a whole entry.
    async fn quantized_batch_inputs(
        &self,
        partition_id: usize,
        is_reranking: bool,
    ) -> Result<PartitionInputs> {
        self.validate_partition_id(partition_id)?;
        if !is_reranking && self.uses_rabit_plane_cache() {
            let mut planes = Vec::with_capacity(RABIT_PARTITION_PLANES.len());
            for plane in RABIT_PARTITION_PLANES {
                let key = self.storage.plane_key(partition_id, plane);
                planes.extend(resident_entry(&self.raw_cache, &key).await);
            }
            if planes.len() == RABIT_PARTITION_PLANES.len() {
                return Ok(ResidentPartition::<Q>::Planes(planes).into());
            }
            // A partial hit pins neither plane for the load. Charge both in
            // case the cached plane is evicted before loading, and record both
            // plane masks so the subsequent non-reranking plane loader does
            // not charge either plane a second time.
            let mut bytes = 0;
            for plane in RABIT_PARTITION_PLANES {
                bytes += self.storage.estimate_plane(partition_id, plane).await?;
            }
            return Ok(PartitionInputs::Load {
                bytes,
                admitted_mask: ADMITTED_PLANE_0 | ADMITTED_PLANE_1,
            });
        }
        if self.caches_partition_codes() {
            let key = PartitionCodesKey {
                partition: partition_id,
            };
            if let Some(codes) = resident_entry(&self.raw_cache, &key).await {
                return Ok(ResidentPartition::<Q>::Codes(codes).into());
            }
            let bytes = self.storage.estimate_partition_codes(partition_id).await?;
            return Ok(PartitionInputs::Load {
                bytes,
                admitted_mask: ADMITTED_WHOLE,
            });
        }
        let key = IVFPartitionKey::<FlatIndex, Q>::new(partition_id);
        if let Some(entry) = resident_entry(&self.index_cache, &key).await {
            return Ok(ResidentPartition::Entry(entry).into());
        }
        let (bytes, _) = self.full_partition_charge_bytes(partition_id).await?;
        Ok(PartitionInputs::Load {
            bytes,
            admitted_mask: ADMITTED_WHOLE,
        })
    }

    async fn load_resident_partition(
        &self,
        partition_id: usize,
        resident: &ResidentPartition<Q>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<PartitionEntry<FlatIndex, Q>>> {
        let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
        let io_stats = metrics.io_stats();
        let storage = match resident {
            ResidentPartition::Entry(entry) => {
                metrics.record_index_cache_hit();
                return Ok(entry.clone());
            }
            ResidentPartition::Codes(codes) => {
                metrics.record_index_cache_hit();
                self.storage
                    .partition_from_codes(
                        partition_id,
                        codes,
                        self.resident_attach(),
                        io_stats.as_ref(),
                    )
                    .await?
            }
            ResidentPartition::Planes(planes) => {
                self.storage
                    .rabit_partition_from_planes(partition_id, planes, io_stats.as_ref())
                    .await?
            }
        };
        let index = self.load_sub_index(partition_id, io_stats).await?;
        let mut entry = PartitionEntry::new(index, storage);
        entry.cache_whole_partition = false;
        Ok(Arc::new(entry))
    }

    async fn load_quantized_batch_partition<'a>(
        &'a self,
        partition_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &'a dyn MetricsCollector,
        candidate_limit: Option<usize>,
    ) -> Result<Box<dyn SharedQuantizedPartition + 'a>> {
        let resident =
            partition_memory().and_then(|holder| holder.resident::<ResidentPartition<Q>>());
        let entry = if let Some(resident) = resident {
            self.load_resident_partition(partition_id, &resident, metrics)
                .await?
        } else if candidate_limit.is_some() {
            self.load_partition(partition_id, true, metrics).await?
        } else {
            self.load_query_partition(partition_id, metrics).await?
        };
        Ok(Box::new(QuantizedBatchPartition {
            index: self,
            partition_id,
            entry,
            pre_filter,
            metrics,
            candidate_limit,
        }))
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> IVFIndex<S, Q> {
    async fn search_loaded_partition(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        load: impl Future<Output = Result<Arc<PartitionEntry<S, Q>>>>,
    ) -> Result<RecordBatch> {
        let (part_entry, pre_filter) = {
            // Match split preparation without counting CPU queueing or search.
            let _prepare_timer = IndexTimer::new(metrics, IndexTiming::PartitionPrepare);
            let part_entry = load.await?;
            {
                let _wait_timer = IndexTimer::new(metrics, IndexTiming::PrefilterWait);
                pre_filter.wait_for_ready().await?;
            }
            let pre_filter = Self::prefilter_for_partition(
                &self.index_cache,
                partition_id,
                &part_entry,
                pre_filter,
            )
            .await?;
            (part_entry, pre_filter)
        };
        if pre_filter.selects_nothing() {
            return Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()));
        }

        let partition_centroid = self.ivf.centroid(partition_id);
        let rq_search_cache = self.rq_search_cache.clone();
        let raw_query_context = self.prepare_rq_raw_query_context(&query.key)?;
        let query = Self::preprocess_partition_query(
            self.use_query_residual,
            self.use_residual_scratch,
            partition_id,
            partition_centroid.as_ref(),
            query,
        )?;
        let scratch_pool = self.scratch_pool.clone();
        let use_query_residual = self.use_query_residual;
        let use_residual_scratch = self.use_residual_scratch;
        let queued = Instant::now();
        let reservation = partition_memory();
        let (batch, local_metrics) = spawn_cpu(move || {
            let _reservation = reservation;
            let part_entry = part_entry;
            let local_metrics = LocalMetricsCollector::default();
            local_metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
            let search_timer = IndexTimer::new(&local_metrics, IndexTiming::Search);
            let param = part_entry
                .index
                .partition_query_params(&query, &query.key, query.dist_q_c);
            let refine_factor = query.refine_factor.unwrap_or(1) as usize;
            let k = query.k * refine_factor;
            let rotated_partition_centroid =
                rotated_partition_centroid_slice(rq_search_cache.as_deref(), partition_id);
            let residual = Self::query_context_for_scratch(
                use_query_residual,
                use_residual_scratch,
                partition_id,
                partition_centroid.as_ref(),
                rotated_partition_centroid,
                raw_query_context.as_deref(),
            )?;
            let batch = scratch_pool.with_scratch(|scratch| {
                part_entry.index.search_with_scratch(
                    query.key,
                    k,
                    param,
                    &part_entry.storage,
                    pre_filter,
                    &local_metrics,
                    residual,
                    scratch,
                )
            })?;
            drop(search_timer);
            Result::Ok((batch, local_metrics))
        })
        .await?;

        local_metrics.dump_into(metrics);

        Ok(batch)
    }

    async fn search_quantized_partition_with_candidates(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        candidate_limit: usize,
    ) -> Result<PartitionSearchResult> {
        self.search_loaded_partition_with_candidates(
            partition_id,
            query,
            pre_filter,
            metrics,
            candidate_limit,
            self.load_partition(partition_id, true, metrics),
        )
        .await
    }

    async fn search_loaded_partition_with_candidates(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
        candidate_limit: usize,
        load: impl Future<Output = Result<Arc<PartitionEntry<S, Q>>>>,
    ) -> Result<PartitionSearchResult> {
        let partition_id_u32 = u32::try_from(partition_id).map_err(|_| {
            Error::invalid_input(format!(
                "partition id {partition_id} exceeds the candidate identity limit"
            ))
        })?;
        let part_entry = load.await?;
        pre_filter.wait_for_ready().await?;

        let partition_centroid = self.ivf.centroid(partition_id);
        let rq_search_cache = self.rq_search_cache.clone();
        let raw_query_context = self.prepare_rq_raw_query_context(&query.key)?;
        let query = Self::preprocess_partition_query(
            self.use_query_residual,
            self.use_residual_scratch,
            partition_id,
            partition_centroid.as_ref(),
            query,
        )?;
        if S::name() != HNSW::name() && pre_filter.selects_nothing() {
            return Ok(PartitionSearchResult {
                batch: RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()),
                candidates: Vec::new(),
            });
        }
        let scratch_pool = self.scratch_pool.clone();
        let use_query_residual = self.use_query_residual;
        let use_residual_scratch = self.use_residual_scratch;
        let reservation = partition_memory();
        let (result, local_metrics) = spawn_cpu(move || {
            let _reservation = reservation;
            let part_entry = part_entry;
            let local_metrics = LocalMetricsCollector::default();
            let rotated_partition_centroid =
                rotated_partition_centroid_slice(rq_search_cache.as_deref(), partition_id);
            let residual = Self::query_context_for_scratch(
                use_query_residual,
                use_residual_scratch,
                partition_id,
                partition_centroid.as_ref(),
                rotated_partition_centroid,
                raw_query_context.as_deref(),
            )?;
            let param = part_entry
                .index
                .partition_query_params(&query, &query.key, query.dist_q_c);
            let result = scratch_pool.with_scratch(|scratch| {
                part_entry.index.search_with_candidates_with_scratch(
                    query.key,
                    candidate_limit,
                    param,
                    &part_entry.storage,
                    pre_filter,
                    &local_metrics,
                    partition_id_u32,
                    residual,
                    scratch,
                )
            })?;
            Result::Ok((result, local_metrics))
        })
        .await?;

        local_metrics.dump_into(metrics);
        Ok(result)
    }

    async fn score_quantized_partition_candidates(
        &self,
        partition_id: usize,
        query: &Query,
        offsets_in_partition: &[u32],
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        self.score_loaded_partition_candidates(
            partition_id,
            query,
            offsets_in_partition,
            metrics,
            self.load_partition(partition_id, true, metrics),
        )
        .await
    }

    async fn score_loaded_partition_candidates(
        &self,
        partition_id: usize,
        query: &Query,
        offsets_in_partition: &[u32],
        metrics: &dyn MetricsCollector,
        load: impl Future<Output = Result<Arc<PartitionEntry<S, Q>>>>,
    ) -> Result<RecordBatch> {
        let mut query = query.clone();
        query.dist_q_c = self.query_centroid_distance(partition_id, &query)?;
        let part_entry = load.await?;
        let partition_centroid = self.ivf.centroid(partition_id);
        let rq_search_cache = self.rq_search_cache.clone();
        let raw_query_context = self.prepare_rq_raw_query_context(&query.key)?;
        let query = Self::preprocess_partition_query_owned(
            self.use_query_residual,
            self.use_residual_scratch,
            partition_id,
            partition_centroid.as_ref(),
            query,
        )?;
        let offsets_in_partition = offsets_in_partition.to_vec();
        let scratch_pool = self.scratch_pool.clone();
        let use_query_residual = self.use_query_residual;
        let use_residual_scratch = self.use_residual_scratch;
        let reservation = partition_memory();
        let (batch, local_metrics) = spawn_cpu(move || {
            let _reservation = reservation;
            let part_entry = part_entry;
            let local_metrics = LocalMetricsCollector::default();
            let partition_len = part_entry.storage.len();
            for &offset in &offsets_in_partition {
                if offset as usize >= partition_len {
                    return Err(Error::index(format!(
                        "partition offset {offset} is out of range for partition {partition_id} with {partition_len} rows"
                    )));
                }
            }

            let rotated_partition_centroid =
                rotated_partition_centroid_slice(rq_search_cache.as_deref(), partition_id);
            let residual = Self::query_context_for_scratch(
                use_query_residual,
                use_residual_scratch,
                partition_id,
                partition_centroid.as_ref(),
                rotated_partition_centroid,
                raw_query_context.as_deref(),
            )?;
            let batch = scratch_pool.with_scratch(|scratch| {
                let dist_calc = part_entry.storage.dist_calculator_with_scratch(
                    query.key,
                    query.dist_q_c,
                    residual,
                    &mut scratch.query_f32,
                    DistanceCalculatorOptions {
                        approx_mode: ApproxMode::Accurate,
                    },
                );
                let mut row_ids = Vec::with_capacity(offsets_in_partition.len());
                let mut distances = Vec::with_capacity(offsets_in_partition.len());
                for &offset in &offsets_in_partition {
                    row_ids.push(part_entry.storage.row_id(offset));
                    distances.push(dist_calc.distance(offset));
                }
                Result::Ok(RecordBatch::try_new(
                    VECTOR_RESULT_SCHEMA.clone(),
                    vec![
                        Arc::new(Float32Array::from(distances)),
                        Arc::new(UInt64Array::from(row_ids)),
                    ],
                )?)
            })?;
            local_metrics.record_comparisons(offsets_in_partition.len());
            Result::Ok((batch, local_metrics))
        })
        .await?;

        local_metrics.dump_into(metrics);
        Ok(batch)
    }
}

/// Prepared inputs for scoring one loaded `IVF_RQ` partition through the fused
/// Fast candidate discovery + Accurate rescoring pass.
struct LoadedQuantizedRqPartition {
    partition_id: usize,
    partition_id_u32: u32,
    part_entry: Arc<PartitionEntry<FlatIndex, RabitQuantizer>>,
    partition_centroid: Option<ArrayRef>,
    coarse_query: Query,
    score_query: Query,
    candidate_pre_filter: Arc<dyn PreFilter>,
}

impl RabitIndex {
    #[allow(clippy::too_many_arguments)]
    fn score_loaded_quantized_partition(
        loaded: LoadedQuantizedRqPartition,
        query_k: usize,
        lower_bound: f32,
        upper_bound: f32,
        candidate_limit: usize,
        seg_mask: Option<&RowAddrMask>,
        rq_search_cache: Option<&RabitSearchCache>,
        raw_query_context: Option<&RabitRawQueryContext>,
        use_query_residual: bool,
        use_residual_scratch: bool,
        scratch: &mut QueryScratch,
        local_metrics: &LocalMetricsCollector,
    ) -> Result<RecordBatch> {
        let LoadedQuantizedRqPartition {
            partition_id,
            partition_id_u32,
            part_entry,
            partition_centroid,
            coarse_query,
            score_query,
            candidate_pre_filter,
        } = loaded;

        let rotated_partition_centroid =
            rotated_partition_centroid_slice(rq_search_cache, partition_id);
        let residual = Self::query_context_for_scratch(
            use_query_residual,
            use_residual_scratch,
            partition_id,
            partition_centroid.as_ref(),
            rotated_partition_centroid,
            raw_query_context,
        )?;
        let coarse_param = part_entry.index.partition_query_params(
            &coarse_query,
            &coarse_query.key,
            coarse_query.dist_q_c,
        );
        let candidates = part_entry.index.search_with_candidates_with_scratch(
            coarse_query.key,
            candidate_limit,
            coarse_param,
            &part_entry.storage,
            candidate_pre_filter,
            local_metrics,
            partition_id_u32,
            residual,
            scratch,
        )?;

        if candidates.candidates.is_empty() {
            return Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()));
        }

        let partition_len = part_entry.storage.len();
        for candidate in &candidates.candidates {
            let offset = candidate.offset_in_partition;
            if offset as usize >= partition_len {
                return Err(Error::index(format!(
                    "partition offset {offset} is out of range for partition {partition_id} with {partition_len} rows"
                )));
            }
        }

        let dist_calc = part_entry.storage.dist_calculator_with_scratch(
            score_query.key,
            score_query.dist_q_c,
            residual,
            &mut scratch.query_f32,
            DistanceCalculatorOptions {
                approx_mode: ApproxMode::Accurate,
            },
        );
        let mut top_results = BinaryHeap::<(OrderedFloat, u64)>::with_capacity(query_k);
        for candidate in &candidates.candidates {
            let offset = candidate.offset_in_partition;
            let row_id = part_entry.storage.row_id(offset);
            if seg_mask.is_some_and(|mask| !mask.selected(row_id)) {
                continue;
            }
            let distance = dist_calc.distance(offset);
            if distance.is_nan() || distance < lower_bound || distance >= upper_bound {
                continue;
            }
            if query_k == 0 {
                continue;
            }
            let node = (OrderedFloat(distance), row_id);
            if top_results.len() < query_k {
                top_results.push(node);
            } else if top_results.peek().is_some_and(|farthest| farthest > &node) {
                top_results.pop();
                top_results.push(node);
            }
        }
        local_metrics.record_comparisons(candidates.candidates.len());

        let mut ordered = top_results.into_vec();
        ordered.sort_unstable();
        let mut distances = Vec::with_capacity(ordered.len());
        let mut row_ids = Vec::with_capacity(ordered.len());
        for (distance, row_id) in ordered {
            distances.push(distance.0);
            row_ids.push(row_id);
        }
        Ok(RecordBatch::try_new(
            VECTOR_RESULT_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(distances)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )?)
    }

    async fn load_quantized_partition(
        &self,
        partition_id: usize,
        query: &Query,
        candidate_pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<LoadedQuantizedRqPartition> {
        let partition_id_u32 = u32::try_from(partition_id).map_err(|_| {
            Error::invalid_input(format!(
                "partition id {partition_id} exceeds the candidate identity limit"
            ))
        })?;
        // Compute centroid distance locally for Accurate scoring so results are
        // bit-exact even if upstream centroid ranking ran on a different arch/kernel.
        let score_dist_q_c = self.query_centroid_distance(partition_id, query)?;
        let part_entry = self.load_partition(partition_id, true, metrics).await?;
        let partition_centroid = self.ivf.centroid(partition_id);

        let mut coarse_query = query.clone();
        coarse_query.refine_factor = None;
        coarse_query.approx_mode = ApproxMode::Fast;
        coarse_query.lower_bound = None;
        coarse_query.upper_bound = None;
        let coarse_query = Self::preprocess_partition_query(
            self.use_query_residual,
            self.use_residual_scratch,
            partition_id,
            partition_centroid.as_ref(),
            &coarse_query,
        )?;

        let mut score_query = query.clone();
        score_query.dist_q_c = score_dist_q_c;
        let score_query = Self::preprocess_partition_query_owned(
            self.use_query_residual,
            self.use_residual_scratch,
            partition_id,
            partition_centroid.as_ref(),
            score_query,
        )?;

        Ok(LoadedQuantizedRqPartition {
            partition_id,
            partition_id_u32,
            part_entry,
            partition_centroid,
            coarse_query,
            score_query,
            candidate_pre_filter,
        })
    }

    /// Fused single-load, single-`spawn_cpu` quantized refinement for one
    /// `IVF_RQ` partition.
    ///
    /// Runs Fast 1-bit candidate discovery (`candidate_limit`) and Accurate
    /// multi-bit rescoring against the exact same loaded (and FRI-remapped)
    /// partition, reusing the segment-scoped `PreparedRqQuantizedQuery`.
    /// Returns a compact, independently owned `VECTOR_RESULT_SCHEMA` batch of
    /// at most `query.k` rows sorted by `(distance ASC, row_id ASC)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn search_and_refine_quantized_partition(
        &self,
        partition_id: usize,
        query: &Query,
        raw_pre_filter: Arc<dyn PreFilter>,
        candidate_pre_filter: Arc<dyn PreFilter>,
        seg_mask: Option<Arc<RowAddrMask>>,
        metrics: &dyn MetricsCollector,
        candidate_limit: usize,
        prepared_query: &PreparedRqQuantizedQuery,
    ) -> Result<RecordBatch> {
        if partition_id >= self.ivf.num_partitions() {
            return Err(Error::index(format!(
                "partition id {partition_id} is out of range of {} partitions",
                self.ivf.num_partitions()
            )));
        }
        // Check raw segment prefilter readiness & emptiness BEFORE loading the
        // partition (and before RestrictedPreFilter hides `selects_nothing()`).
        raw_pre_filter.wait_for_ready().await?;
        if raw_pre_filter.selects_nothing()
            || seg_mask
                .as_deref()
                .is_some_and(|mask| mask.max_len() == Some(0))
        {
            return Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()));
        }

        let loaded = self
            .load_quantized_partition(partition_id, query, candidate_pre_filter, metrics)
            .await?;
        let raw_query_context = prepared_query.get_or_init(self, &query.key)?;
        let rq_search_cache = self.rq_search_cache.clone();
        let scratch_pool = self.scratch_pool.clone();
        let use_query_residual = self.use_query_residual;
        let use_residual_scratch = self.use_residual_scratch;
        let query_k = query.k;
        let lower_bound = query.lower_bound.unwrap_or(f32::MIN);
        let upper_bound = query.upper_bound.unwrap_or(f32::MAX);
        let reservation = partition_memory();

        let (batch, local_metrics) = spawn_cpu(move || {
            let _reservation = reservation;
            let local_metrics = LocalMetricsCollector::default();
            let batch = scratch_pool.with_scratch(|scratch| {
                Self::score_loaded_quantized_partition(
                    loaded,
                    query_k,
                    lower_bound,
                    upper_bound,
                    candidate_limit,
                    seg_mask.as_deref(),
                    rq_search_cache.as_deref(),
                    raw_query_context.as_deref(),
                    use_query_residual,
                    use_residual_scratch,
                    scratch,
                    &local_metrics,
                )
            })?;
            Result::Ok((batch, local_metrics))
        })
        .await?;

        local_metrics.dump_into(metrics);
        Ok(batch)
    }

    /// Chunked fused quantized refinement across a range of partitions when
    /// `QuantizedRefinementCache` is disabled and `query_parallelism <= 1`.
    ///
    /// Bounds pinned partition memory by [`GLOBAL_TOPK_CHUNK_BYTES`] and
    /// [`GLOBAL_TOPK_CHUNK_MAX_PARTITIONS`], amortizing `spawn_cpu` dispatches
    /// while streaming each partition's `<= query.k` batch to `on_batch` in
    /// partition order so the caller can update `state` and an `O(k)` heap
    /// immediately without retaining all partition batches in memory.
    /// Loader-aware partition admission sizing for `RabitIndex` across all three
    /// load modes (`Native`, `FastSigns`, and `QuantizedRerank`).
    pub(crate) async fn ivf_partition_load_plan(
        &self,
        partition_id: usize,
        mode: PartitionLoadMode,
    ) -> Result<Option<PartitionLoadPlan>> {
        if partition_id >= self.ivf.num_partitions() {
            return Ok(None);
        }
        match mode {
            PartitionLoadMode::Native => self.native_partition_load_plan(partition_id).await,
            PartitionLoadMode::FastSigns { shared_heap } => {
                if shared_heap
                    && self
                        .storage
                        .fast_sign_eager_extra_bytes(partition_id)
                        .is_none()
                {
                    return self.native_partition_load_plan(partition_id).await;
                }
                if !self.uses_rabit_plane_cache() {
                    return self.native_partition_load_plan(partition_id).await;
                }
                let key = self.storage.plane_key(partition_id, 0);
                if is_resident(&self.raw_cache, &key).await {
                    return Ok(Some(PartitionLoadPlan::resident()));
                }
                let bytes = self
                    .estimate_missing_planes_bytes(partition_id, &[0])
                    .await?;
                Ok(usize::try_from(bytes)
                    .ok()
                    .map(|b| PartitionLoadPlan::cold(b, ADMITTED_PLANE_0)))
            }
            PartitionLoadMode::QuantizedRerank => {
                // Quantized rerank always calls `load_partition` (never `PlaneKey`).
                if self.caches_partition_codes() {
                    let key = PartitionCodesKey {
                        partition: partition_id,
                    };
                    if is_resident(&self.raw_cache, &key).await {
                        return Ok(Some(PartitionLoadPlan::resident()));
                    }
                } else {
                    let key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(partition_id);
                    if is_resident(&self.index_cache, &key).await {
                        return Ok(Some(PartitionLoadPlan::resident()));
                    }
                }
                let (bytes, _) = self.full_partition_charge_bytes(partition_id).await?;
                Ok(usize::try_from(bytes)
                    .ok()
                    .map(|b| PartitionLoadPlan::cold(b, ADMITTED_WHOLE)))
            }
            PartitionLoadMode::Strategy => {
                // External `RabitScanStrategy` callers (such as lazy gather)
                // may read ex-code planes directly through storage after
                // `prepare_sign_partition`. Charge the whole partition upfront
                // covering both planes so plane 1 eviction before gather never
                // triggers an uncharged whole-plane reload.
                let (bytes, _) = self.full_partition_charge_bytes(partition_id).await?;
                Ok(usize::try_from(bytes).ok().map(|b| {
                    PartitionLoadPlan::cold(b, ADMITTED_WHOLE | ADMITTED_PLANE_0 | ADMITTED_PLANE_1)
                }))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn search_and_refine_quantized_partitions_chunked(
        &self,
        partitions: &UInt32Array,
        q_c_dists: &Float32Array,
        count: usize,
        query: &Query,
        raw_pre_filter: Arc<dyn PreFilter>,
        candidate_pre_filter: Arc<dyn PreFilter>,
        seg_mask: Option<Arc<RowAddrMask>>,
        metrics: &dyn MetricsCollector,
        candidate_limit: usize,
        prepared_query: &PreparedRqQuantizedQuery,
        mut on_batch: impl FnMut(RecordBatch),
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if partitions.len() != q_c_dists.len() {
            return Err(Error::invalid_input(format!(
                "partition count {} does not match centroid distance count {}",
                partitions.len(),
                q_c_dists.len()
            )));
        }
        for idx in 0..count {
            let part_id = partitions.value(idx) as usize;
            if part_id >= self.ivf.num_partitions() {
                return Err(Error::index(format!(
                    "partition id {part_id} is out of range of {} partitions",
                    self.ivf.num_partitions()
                )));
            }
        }
        raw_pre_filter.wait_for_ready().await?;
        if raw_pre_filter.selects_nothing()
            || seg_mask
                .as_deref()
                .is_some_and(|mask| mask.max_len() == Some(0))
        {
            return Ok(());
        }

        let raw_query_context = prepared_query.get_or_init(self, &query.key)?;
        let chunk_bytes_limit = *GLOBAL_TOPK_CHUNK_BYTES;
        let query_k = query.k;
        let lower_bound = query.lower_bound.unwrap_or(f32::MIN);
        let upper_bound = query.upper_bound.unwrap_or(f32::MAX);

        let memory = search_memory().map(|m| m.with_mode(PartitionLoadMode::QuantizedRerank));
        let mut idx = 0;
        let mut empty_chunk_retries = 0usize;
        while idx < count {
            let mut chunk = Vec::new();
            let mut chunk_bytes = 0usize;
            while idx < count
                && (chunk.is_empty()
                    || (chunk_bytes < chunk_bytes_limit
                        && chunk.len() < GLOBAL_TOPK_CHUNK_MAX_PARTITIONS))
            {
                let part_id = partitions.value(idx) as usize;
                let reservation = match &memory {
                    None => Some(PartitionReservation::unpooled()),
                    Some(memory) if chunk.is_empty() => {
                        Some(memory.reserve(part_id).await.map_err(Error::from)?)
                    }
                    Some(memory) => {
                        let Some(reservation) =
                            memory.try_reserve(part_id).await.map_err(Error::from)?
                        else {
                            break;
                        };
                        Some(reservation)
                    }
                };
                let mut part_query = query.clone();
                part_query.dist_q_c = q_c_dists.value(idx);
                let loaded = match with_partition_memory(
                    reservation.clone(),
                    self.load_quantized_partition(
                        part_id,
                        &part_query,
                        candidate_pre_filter.clone(),
                        metrics,
                    ),
                )
                .await
                {
                    Ok(loaded) => loaded,
                    Err(err)
                        if reservation
                            .as_deref()
                            .is_some_and(PartitionReservation::take_eviction_sibling_conflict) =>
                    {
                        drop(reservation);
                        if !chunk.is_empty() {
                            // Previously loaded partitions in `chunk` hold pool
                            // capacity. Finish and release the current chunk first,
                            // then retry `idx` with an empty chunk (`memory.reserve`).
                            break;
                        }
                        // Concurrent delta segments share the same search memory
                        // pool, so even the first partition in a chunk can hit a
                        // sibling conflict after eviction; retry with fresh
                        // blocking admission.
                        if empty_chunk_retries < 2 {
                            empty_chunk_retries += 1;
                            continue;
                        }
                        return Err(err);
                    }
                    Err(err) => return Err(err),
                };
                empty_chunk_retries = 0;
                chunk_bytes = chunk_bytes.saturating_add(loaded.part_entry.size_bytes());
                chunk.push((loaded, reservation));
                idx += 1;
            }

            let rq_search_cache = self.rq_search_cache.clone();
            let raw_query_context = raw_query_context.clone();
            let scratch_pool = self.scratch_pool.clone();
            let seg_mask = seg_mask.clone();
            let use_query_residual = self.use_query_residual;
            let use_residual_scratch = self.use_residual_scratch;

            let (batches, local_metrics) = spawn_cpu(move || {
                let local_metrics = LocalMetricsCollector::default();
                let mut out = Vec::with_capacity(chunk.len());
                scratch_pool.with_scratch(|scratch| -> Result<()> {
                    for (loaded, _reservation) in chunk {
                        let batch = Self::score_loaded_quantized_partition(
                            loaded,
                            query_k,
                            lower_bound,
                            upper_bound,
                            candidate_limit,
                            seg_mask.as_deref(),
                            rq_search_cache.as_deref(),
                            raw_query_context.as_deref(),
                            use_query_residual,
                            use_residual_scratch,
                            scratch,
                            &local_metrics,
                        )?;
                        out.push(batch);
                    }
                    Ok(())
                })?;
                Result::Ok((out, local_metrics))
            })
            .await?;

            local_metrics.dump_into(metrics);
            for batch in batches {
                on_batch(batch);
            }
        }

        Ok(())
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PreparedPartitionSearch<S, Q> {
    /// Runs `score` with this partition's residualized query key, candidate
    /// count and query params, or returns `None` when the prefilter selects
    /// nothing.
    fn score<R>(
        self,
        metrics: &dyn MetricsCollector,
        score: impl FnOnce(
            &PartitionEntry<S, Q>,
            ArrayRef,
            usize,
            S::QueryParams,
            Arc<dyn PreFilter>,
            Option<QueryResidual<'_>>,
        ) -> Result<R>,
    ) -> Result<Option<R>> {
        let _stage_timer = IndexTimer::new(metrics, IndexTiming::Search);
        if self.pre_filter.selects_nothing() {
            return Ok(None);
        }
        let rotated_partition_centroid =
            rotated_partition_centroid_slice(self.rq_search_cache.as_deref(), self.partition_id);
        let residual = IVFIndex::<S, Q>::query_context_for_scratch(
            self.use_query_residual,
            self.use_residual_scratch,
            self.partition_id,
            self.partition_centroid.as_ref(),
            rotated_partition_centroid,
            self.raw_query_context.as_deref(),
        )?;
        let query_key = IVFIndex::<S, Q>::preprocess_partition_query_key(
            self.use_query_residual,
            self.use_residual_scratch,
            self.partition_id,
            self.partition_centroid.as_ref(),
            self.query.key.clone(),
        )?;
        let param = self.part_entry.index.partition_query_params(
            self.query.as_ref(),
            &query_key,
            self.dist_q_c,
        );
        let k = self.query.k * self.query.refine_factor.unwrap_or(1) as usize;
        score(
            &self.part_entry,
            query_key,
            k,
            param,
            self.pre_filter.clone(),
            residual,
        )
        .map(Some)
    }

    /// Unboxed [`PreparedPartition::accumulate_topk`], for callers that
    /// score many partitions per query and would otherwise box each one.
    fn accumulate_into(
        self,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        self.score(metrics, |entry, key, k, param, pre_filter, residual| {
            entry.index.accumulate_topk_with_scratch(
                key,
                k,
                param,
                &entry.storage,
                pre_filter,
                heap,
                residual,
                scratch,
                metrics,
            )
        })?;
        Ok(())
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PreparedPartition
    for PreparedPartitionSearch<S, Q>
{
    fn size_bytes(&self) -> usize {
        self.scheduling_bytes
            .unwrap_or_else(|| self.part_entry.immutable_size_bytes())
    }

    #[cfg(test)]
    fn pinned_size_bytes(&self) -> usize {
        self.part_entry.size_bytes()
    }

    fn search(
        self: Box<Self>,
        metrics: &dyn MetricsCollector,
        scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        let batch = self.score(metrics, |entry, key, k, param, pre_filter, residual| {
            entry.index.search_with_scratch(
                key,
                k,
                param,
                &entry.storage,
                pre_filter,
                metrics,
                residual,
                scratch,
            )
        })?;
        Ok(batch.unwrap_or_else(|| RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone())))
    }

    fn accumulate_topk(
        self: Box<Self>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        (*self).accumulate_into(heap, scratch, metrics)
    }
}

/// A partition loaded once and scored against every query of a batch.
struct LoadedBatchPartition<S: IvfSubIndex + 'static, Q: Quantization + 'static> {
    index: Arc<IVFIndex<S, Q>>,
    partition_id: usize,
    part_entry: Arc<PartitionEntry<S, Q>>,
    pre_filter: Arc<dyn PreFilter>,
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> BatchPartition
    for LoadedBatchPartition<S, Q>
{
    fn accumulate_topk(
        &self,
        query: &Arc<Query>,
        dist_q_c: f32,
        raw_query_context: Option<&Arc<RabitRawQueryContext>>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        let prepared = self.index.prepared_search(
            self.partition_id,
            query.clone(),
            dist_q_c,
            self.pre_filter.clone(),
            raw_query_context.cloned(),
            self.part_entry.clone(),
        );
        prepared.accumulate_into(heap, scratch, metrics)
    }
}

struct EmptyPreparedPartition;

impl PreparedPartition for EmptyPreparedPartition {
    fn size_bytes(&self) -> usize {
        0
    }

    fn search(
        self: Box<Self>,
        _metrics: &dyn MetricsCollector,
        _scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
    }

    fn accumulate_topk(
        self: Box<Self>,
        _heap: &mut BinaryHeap<OrderedNode<u64>>,
        _scratch: &mut QueryScratch,
        _metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        Ok(())
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PartitionSearchSource for IVFIndex<S, Q> {
    fn prepare_scored_partition(
        self: Arc<Self>,
        partition_id: usize,
        query: Arc<Query>,
        dist_q_c: f32,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        raw_query_context: Option<Arc<RabitRawQueryContext>>,
        wait_for_prefilter: bool,
    ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
        async move {
            if !wait_for_prefilter
                && partition_id < self.ivf.num_partitions()
                && partition_id < self.storage.ivf().num_partitions()
                && self.ivf.partition_size(partition_id) == 0
                && self.storage.partition_size(partition_id) == 0
            {
                return Ok(Box::new(EmptyPreparedPartition) as Box<dyn PreparedPartition>);
            }
            let prepared = self
                .prepare_partition(
                    partition_id,
                    query,
                    dist_q_c,
                    pre_filter,
                    metrics.as_ref(),
                    raw_query_context,
                    wait_for_prefilter,
                    self.load_query_partition(partition_id, metrics.as_ref()),
                )
                .await?;
            Ok(Box::new(prepared) as Box<dyn PreparedPartition>)
        }
        .boxed()
    }

    fn load_batch_partition(
        self: Arc<Self>,
        partition_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
        async move {
            let part_entry = self
                .load_query_partition(partition_id, metrics.as_ref())
                .await?;
            let pre_filter = Self::prefilter_for_partition(
                &self.index_cache,
                partition_id,
                &part_entry,
                pre_filter,
            )
            .await?;
            Ok(Box::new(LoadedBatchPartition {
                index: self,
                partition_id,
                part_entry,
                pre_filter,
            }) as Box<dyn BatchPartition>)
        }
        .boxed()
    }

    fn validate_partition_ids(&self, partitions: &UInt32Array, range: Range<usize>) -> Result<()> {
        for idx in range {
            self.validate_query_partition_id(partitions.value(idx) as usize)?;
        }
        Ok(())
    }

    fn raw_query_context(&self, query: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
        self.prepare_rq_raw_query_context(query)
    }

    fn scratch_pool(&self) -> Arc<QueryScratchPool> {
        self.scratch_pool.clone()
    }
}

async fn reconstruct_typed<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    state: &IvfIndexState<Q>,
    storage: Arc<Storage>,
    file_metadata_cache: &LanceCache,
    index_cache: LanceCache,
    frag_reuse_index: Option<ResolvedRemapping>,
    mut context: IvfOpenContext,
) -> Result<Arc<dyn VectorIndex>> {
    let io_parallelism = storage.io_parallelism();
    let origin_latency =
        IVFIndex::<S, Q>::origin_latency_at_open(&storage, context.origin_latency_hint)?;
    let request_planner = request_planning::request_planner_at_open(
        io_parallelism,
        context.request_planner.as_ref(),
    )?;

    let index_path = Path::parse(&state.index_file_path)
        .map_err(|e| Error::io(format!("invalid index path: {e}")))?;

    // Derive aux path from the index path's parent directory.
    let mut parts: Vec<_> = index_path.parts().collect();
    parts.pop();
    let dir: Path = parts.into_iter().collect();
    let aux_path = dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
    let index_file = IndexFileKey::new(&state.uuid, &storage.store_prefix, aux_path.as_ref());
    let raw_cache = context.bind_file_cache::<Q>(&index_cache, &storage.store_prefix, &aux_path);

    let row_address_cache = WeakLanceCache::from(
        &index_cache
            .with_key_prefix(&storage.store_prefix)
            .with_key_prefix(aux_path.as_ref()),
    );

    // Readers carry a scheduler bound to an object store, so they cannot be
    // shared across dataset opens. Reuse only portable file metadata and bind
    // fresh readers to the object store supplied for this reconstruction.
    let scheduler_config = SchedulerConfig::max_bandwidth(&storage);
    let block_size = storage.block_size();
    let scheduler = ScanScheduler::new(storage, scheduler_config);
    let index_reader = open_reader_cached(
        &scheduler,
        &index_path,
        file_metadata_cache,
        state.index_file_size,
    )
    .await?;
    let aux_reader = open_reader_cached(
        &scheduler,
        &aux_path,
        file_metadata_cache,
        state.aux_file_size,
    )
    .await?;

    let quantizer = state.quantizer.clone();
    let make_storage = |legacy| {
        IvfQuantizationStorage::from_cached_with_remapper(
            aux_reader,
            state.aux_ivf.clone(),
            state.metadata.clone(),
            state.distance_type,
            legacy,
            quantizer,
        )
    };
    let storage = match frag_reuse_index {
        Some(ResolvedRemapping::V0 { remapper, .. }) => make_storage(Some(remapper)),
        Some(ResolvedRemapping::V1Translate { remapper, .. }) => {
            make_storage(None).with_row_id_remapping(remapper)
        }
        Some(ResolvedRemapping::V1Identity) | None => make_storage(None),
    };
    // Bind the store as an open does: the state holds none, so a state read
    // back from a persistent tier binds to the one the index cache holds or
    // the file's live indexes share, and any state pins nothing.
    let admission = if context.disable_resident_columns {
        ResidentColumnsSetting::Off
    } else {
        IVFIndex::<S, Q>::resident_columns_at_open(
            &storage,
            context.file_cache.as_ref(),
            context.resident_columns,
        )?
    };
    let io_stats = context.io_stats.clone();
    let rabit_scan = if S::name() != HNSW::name() && storage.supports_rabit_planes() {
        context
            .rabit_scan_factory
            .as_ref()
            .map(|factory| factory.create(&index_file, origin_latency))
            .transpose()?
    } else {
        None
    };
    let validate_quantizer_at_open = context.validate_quantizer_at_open;
    let resident = resident_layout::keep_resident::<S, Q>(
        admission,
        &storage,
        state.ivf.num_partitions(),
        origin_latency,
        rabit_scan.as_deref(),
        block_size,
    );
    let resident_columns =
        IVFIndex::<S, Q>::resident_store_at_open(resident, &index_file, context).await?;
    let storage = storage
        .with_row_address_cache(row_address_cache)
        .with_resident_columns(resident_columns)
        .with_resident_columns_enabled(resident)
        .with_entry_columns(IVFIndex::<S, Q>::entry_columns_at_open()?);
    // Load the store, unless a live index or the cache holds it, as an open
    // does. A reconstruction reports no open I/O, so the load's requests go
    // to the opening query's stats.
    storage.load_resident_store(io_stats.as_ref()).await?;
    let rq_search_cache = IVFIndex::<S, Q>::rq_search_cache_from_state(state, &storage)?;
    if validate_quantizer_at_open {
        let _ = storage.quantizer()?;
    }

    let parsed_uuid = Uuid::parse_str(&state.uuid)
        .map_err(|e| Error::index(format!("Invalid UUID in IvfIndexState: {e}")))?;
    let mut index = IVFIndex::<S, Q>::from_cached_state(
        to_local_path(&index_path),
        index_path.to_string(),
        parsed_uuid,
        state.ivf.clone(),
        index_reader,
        storage,
        state.sub_index_metadata.clone(),
        state.distance_type,
        index_cache,
        raw_cache,
        io_parallelism,
        rq_search_cache,
        state.scratch_pool.clone(),
        origin_latency,
    )?;
    index.rabit_scan = rabit_scan;
    index.request_planner = request_planner;
    Ok(Arc::new(index))
}

#[cfg(test)]
type CachePartitionRowsCpuHook = (
    usize,
    tokio::sync::oneshot::Sender<()>,
    std::sync::mpsc::Receiver<()>,
);

#[cfg(test)]
static CACHE_PARTITION_ROWS_CPU_HOOK: std::sync::Mutex<Option<CachePartitionRowsCpuHook>> =
    std::sync::Mutex::new(None);

#[cfg(test)]
pub(super) fn set_cache_partition_rows_cpu_hook(hook: Option<CachePartitionRowsCpuHook>) {
    *CACHE_PARTITION_ROWS_CPU_HOOK.lock().unwrap() = hook;
}

#[cfg(test)]
fn take_cache_partition_rows_cpu_hook(
    partition_id: usize,
) -> Option<(
    tokio::sync::oneshot::Sender<()>,
    std::sync::mpsc::Receiver<()>,
)> {
    let mut guard = CACHE_PARTITION_ROWS_CPU_HOOK.lock().unwrap();
    if guard
        .as_ref()
        .is_some_and(|(pid, _, _)| *pid == partition_id)
    {
        let (_, entered_tx, release_rx) = guard.take().unwrap();
        Some((entered_tx, release_rx))
    } else {
        None
    }
}

#[cfg(test)]
pub(crate) mod tests;
