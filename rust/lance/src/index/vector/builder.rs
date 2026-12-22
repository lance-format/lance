// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::scalar::RowAddrTranslator;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::{
    collections::{BTreeMap, HashMap},
    pin::Pin,
};

use arrow::array::{AsArray as _, PrimitiveBuilder, UInt64Builder};
use arrow::compute::sort_to_indices;
use arrow::datatypes::{self};
use arrow::datatypes::{Float16Type, Float64Type, UInt8Type, UInt64Type};
use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, FixedSizeListArray, PrimitiveArray,
    RecordBatch, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields};
use futures::{FutureExt, SinkExt, future::BoxFuture, stream, stream::BoxStream};
use futures::{
    Stream,
    prelude::stream::{StreamExt, TryStreamExt},
};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::ROW_ID;
use lance_core::datatypes::Schema;
use lance_core::utils::tempfile::TempStdDir;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, ROW_ID_FIELD, Result};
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
    QuantizationMetadata, QuantizationType, Quantizer, QuantizerBuildParams,
};
use lance_index::vector::quantizer::{QuantizerMetadata, QuantizerStorage};
use lance_index::vector::segment_ef::SegmentRows;
use lance_index::vector::shared::{SupportedIvfIndexType, write_unified_ivf_and_index_metadata};
use lance_index::vector::storage::STORAGE_METADATA_KEY;
use lance_index::vector::transform::Flatten;
use lance_index::vector::v3::shuffler::{
    DEFAULT_PARTITION_WINDOW_BYTES, EmptyReader, IvfShufflerReader, create_ivf_shuffler,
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
    MIN_PARTITION_SIZE_PERCENT, scalar::OldIndexDataFilter,
};
use lance_io::local::to_local_path;
use lance_io::stream::{BatchStream, RecordBatchStream};
use lance_io::{object_store::ObjectStore, stream::RecordBatchStreamAdapter};
use lance_linalg::distance::{DistanceType, Dot, L2, Normalize};
use lance_linalg::kernels::normalize_fsl;
use lance_table::format::IndexFile;
use log::info;
use object_store::path::Path;
use prost::Message;
use roaring::RoaringBitmap;
use tokio::sync::{OnceCell, OwnedSemaphorePermit, Semaphore};
use tracing::{Level, instrument, span};

use crate::Dataset;
use crate::dataset::ProjectionRequest;
use crate::dataset::index::dataset_format_version;
use crate::index::append::build_old_data_filter;
use crate::index::vector::bounded_partition_stream::{
    BoundedPartitionStream, Budgeted, OrderedPartitionResults, WeightedJob,
};
use crate::index::vector::coarse_quantizer::CoarseQuantizerFingerprint;
use crate::index::vector::utils::{
    estimate_multivector_vectors_per_row, infer_vector_dim, multivector_row_bytes,
};

use super::v2::IVFIndex;
use super::{
    has_unowned_fragment_rows,
    ivf::load_precomputed_partitions_if_available,
    partition_artifact::PartitionArtifactShuffleReader,
    remap_for_owned_fragments, resolve_shared_remap,
    utils::{self, get_vector_type},
};

// the number of partitions to evaluate for reassigning
const REASSIGN_RANGE: usize = 64;

/// Training vectors sampled per centroid when a partition is split.
const SPLIT_SAMPLE_RATE: usize = 256;
/// Upper bound on the number of partitions one oversized partition is split into
/// in a single optimize pass; anything still oversized waits for the next pass.
const MAX_SPLIT_WAYS: usize = 1024;
/// Decoded bytes of raw vectors a split or join re-reads from the dataset at a
/// time: rows are fetched and regrouped until a batch reaches this size, so
/// the working set does not depend on how many rows the adjustment touches or
/// how many vectors they hold. A single row larger than this is the one batch
/// that cannot be split further.
const RAW_VECTOR_FETCH_BYTES: usize = 32 * 1024 * 1024;
/// Fetches of `RAW_VECTOR_FETCH_BYTES` in flight while re-reading a
/// fixed-size vector column.
const RAW_VECTOR_FETCHES_IN_FLIGHT: usize = 2;
/// Single-row fetches in flight while re-reading a multivector column, whose
/// row sizes are unknown until read.
const MULTIVECTOR_FETCHES_IN_FLIGHT: usize = 4;
/// Vectors a join routes and quantizes at a time before handing them to the
/// shuffler, whatever the fetched rows expanded to.
const JOIN_VECTORS_PER_BATCH: usize = 1024;

/// Number of partitions the split partitions' rows now belong to.
fn new_partition_ids_len(split_partitions: &[(usize, Vec<usize>)]) -> usize {
    split_partitions.iter().map(|(_, ids)| ids.len()).sum()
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

#[derive(Debug, Clone, Copy)]
struct FreshPartitionBuildLimits {
    window_bytes: usize,
    decoded_budget_bytes: usize,
}

impl Default for FreshPartitionBuildLimits {
    fn default() -> Self {
        Self {
            window_bytes: DEFAULT_PARTITION_WINDOW_BYTES,
            decoded_budget_bytes: PARTITION_BUILD_BUDGET_BYTES,
        }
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
    let staged = || match index.ivf_model().centroid(partition_id) {
        Some(centroid) => storage.clone().with_centroid(centroid.as_ref()),
        None => Ok(storage.clone()),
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
    coverage: Option<Arc<SegmentCoverage>>,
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
    pub fn unfiltered(index: Arc<dyn VectorIndex>) -> Self {
        Self {
            index,
            coverage: None,
        }
    }

    /// An existing index that may only contribute rows still live in `effective_frags`.
    pub fn with_coverage(
        index: Arc<dyn VectorIndex>,
        dataset: Dataset,
        effective_frags: RoaringBitmap,
        deleted_frags: RoaringBitmap,
    ) -> Self {
        Self {
            index,
            coverage: Some(Arc::new(SegmentCoverage {
                dataset,
                effective_frags,
                deleted_frags,
                filter: OnceCell::new(),
            })),
        }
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
                    false,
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
    store: ObjectStore,
    column: String,
    index_dir: Path,
    distance_type: DistanceType,
    // build params, only needed for building new IVF, quantizer
    dataset: Option<Dataset>,
    shuffler: Option<Arc<dyn Shuffler>>,
    ivf_params: Option<IvfBuildParams>,
    quantizer_params: Option<Q::BuildParams>,
    sub_index_params: Option<S::BuildParams>,
    _temp_dir: TempStdDir, // store this for keeping the temp dir alive and clean up after build
    temp_dir: Path,

    // fields will be set during build
    ivf: Option<IvfModel>,
    quantizer: Option<Q>,
    shuffle_reader: Option<Arc<dyn ShuffleReader>>,
    // unindexed input stream attached by callers; consumed during `build`'s
    // shuffle stage so progress is reported. Wrapped in Mutex so the builder
    // remains `Sync` (the boxed dyn Stream is not Sync on its own).
    shuffle_data_input: Mutex<Option<BatchStream>>,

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
}

type BuildStream = Pin<Box<dyn Stream<Item = Result<Budgeted<PartitionBuildResult>>> + Send>>;

type FreshWindowBuildStream =
    Pin<Box<dyn Stream<Item = Result<(PartitionBuildResult, OwnedSemaphorePermit)>> + Send>>;

/// Builds one partition's storage and sub-index from its input rows, loss and
/// the existing graphs it may reuse, or `None` when there are no rows. This is
/// the only `S × Q`-specific step of partition building, so the scheduling
/// around it is compiled once.
type BuildPartitionFn = Arc<
    dyn Fn(usize, Vec<RecordBatch>, f64, Vec<OldPartitionGraph>) -> Result<Option<BuiltPartition>>
        + Send
        + Sync,
>;
/// Loads the existing HNSW graphs of a partition that a merge reuses.
type LoadPartitionGraphsFn = Arc<
    dyn Fn(usize, Arc<Vec<ExistingIndex>>) -> BoxFuture<'static, Result<Vec<OldPartitionGraph>>>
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

struct PartitionBuildResult {
    partition_id: usize,
    built: Option<BuiltPartition>,
}

/// A built partition, already converted to the batches `merge_partitions` writes.
struct BuiltPartition {
    /// `None` when the storage holds no rows.
    storage_batches: Option<Vec<RecordBatch>>,
    index_batch: RecordBatch,
    loss: f64,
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
        })
    }
}

/// The `S × Q`-specific facts `merge_partitions` needs to write the index files.
struct MergeLayout {
    quantization_type: QuantizationType,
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

#[derive(Debug)]
pub struct VectorIndexBuildSummary {
    pub indices_merged: usize,
    pub files: Vec<IndexFile>,
    pub(crate) coarse_quantizer_fingerprint: Option<CoarseQuantizerFingerprint>,
    /// Vectors the shuffle assigned to partitions. Null and non-finite vectors
    /// are not indexed and existing indices merged in are not shuffled, so
    /// neither is counted; a train-only build shuffles nothing and counts zero.
    pub num_vectors_shuffled: usize,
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
        let temp_dir = TempStdDir::default();
        let temp_dir_path = Path::from_filesystem_path(&temp_dir)?;
        let format_version = dataset_format_version(&dataset);
        Ok(Self {
            store: dataset.table_state.object_store.as_ref().clone(),
            column,
            index_dir,
            distance_type,
            dataset: Some(dataset),
            shuffler: Some(shuffler.into()),
            ivf_params,
            quantizer_params,
            sub_index_params: Some(sub_index_params),
            _temp_dir: temp_dir,
            temp_dir: temp_dir_path,
            // fields will be set during build
            ivf: None,
            quantizer: None,
            shuffle_reader: None,
            shuffle_data_input: Mutex::new(None),
            existing_indices: Vec::new(),
            frag_reuse_index,
            fragment_filter: None,
            optimize_options: None,
            target_partition_size: None,
            transpose_codes: true,
            format_version,
            progress: Arc::new(NoopIndexBuildProgress),
            merge_write_pipeline_depth: 0,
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
        let ivf_index = index
            .as_any()
            .downcast_ref::<IVFIndex<S, Q>>()
            .ok_or(Error::invalid_input("existing index is not IVF index"))?;

        let temp_dir = TempStdDir::default();
        let temp_dir_path = Path::from_filesystem_path(&temp_dir)?;
        let format_version = dataset_format_version(&dataset);
        Ok(Self {
            store: dataset.table_state.object_store.as_ref().clone(),
            column,
            index_dir,
            distance_type: ivf_index.metric_type(),
            dataset: Some(dataset),
            shuffler: None,
            ivf_params: None,
            quantizer_params: None,
            sub_index_params: None,
            _temp_dir: temp_dir,
            temp_dir: temp_dir_path,
            ivf: Some(ivf_index.ivf_model().clone()),
            quantizer: Some(ivf_index.quantizer().try_into()?),
            shuffle_reader: None,
            shuffle_data_input: Mutex::new(None),
            existing_indices: vec![ExistingIndex::unfiltered(index)],
            frag_reuse_index: None,
            fragment_filter: None,
            optimize_options: None,
            target_partition_size: None,
            transpose_codes: true,
            format_version,
            progress: Arc::new(NoopIndexBuildProgress),
            merge_write_pipeline_depth: 0,
        })
    }

    /// Build the index and return the files created by the writer.
    pub async fn build(&mut self) -> Result<VectorIndexBuildSummary> {
        let fresh_build = self.optimize_options.is_none() && self.existing_indices.is_empty();
        let progress = self.progress.clone();
        let max_iters = self.ivf_params.as_ref().map(|p| p.max_iters as u64);
        progress
            .stage_start("train_ivf", max_iters, "iterations")
            .await?;
        if self.ivf.is_none() {
            self.ivf = Some(self.train_ivf().boxed().await?);
        }
        let ivf = self.ivf.as_ref().expect("IVF model initialized above");
        progress.stage_complete("train_ivf").await?;

        progress.stage_start("train_quantizer", None, "").await?;
        if self.quantizer.is_none() {
            self.quantizer = Some(self.train_quantizer(ivf).await?);
        }
        let quantizer = self
            .quantizer
            .as_ref()
            .expect("quantizer initialized above");
        progress.stage_complete("train_quantizer").await?;

        let reader = match &self.shuffle_reader {
            Some(reader) => reader.clone(),
            None => {
                let reader = self.prepare_shuffle(ivf, quantizer).boxed().await?;
                self.shuffle_reader = Some(reader.clone());
                progress.stage_complete("shuffle").await?;
                reader
            }
        };

        // The shuffle's partition ids belong to this model, even if optimize later rebalances it.
        let num_partitions = ivf.num_partitions();
        let num_vectors_shuffled = (0..num_partitions).try_fold(0, |total, partition| {
            reader.partition_size(partition).map(|size| total + size)
        })?;
        progress
            .stage_start(
                "merge_partitions",
                Some(num_partitions as u64),
                "partitions",
            )
            .await?;
        let (indices_merged, stream) = if fresh_build {
            (0, self.build_fresh_partitions(ivf, quantizer, reader)?)
        } else {
            self.build_incremental_partitions(reader).boxed().await?
        };
        // An incremental build may have replaced the centroids while preparing partitions.
        let files = self.write_partitions(stream).await?;
        progress.stage_complete("merge_partitions").await?;
        Ok(VectorIndexBuildSummary {
            indices_merged,
            files,
            coarse_quantizer_fingerprint: self
                .ivf
                .as_ref()
                .and_then(|ivf| CoarseQuantizerFingerprint::from_model(ivf, self.distance_type)),
            num_vectors_shuffled,
        })
    }

    async fn prepare_shuffle(
        &self,
        ivf: &IvfModel,
        quantizer: &Q,
    ) -> Result<Arc<dyn ShuffleReader>> {
        if let Some(reader) = self
            .open_precomputed_partition_artifact(ivf, quantizer)
            .boxed()
            .await?
        {
            self.progress
                .stage_start("shuffle", Some(reader.num_rows() as u64), "rows")
                .await?;
            return Ok(Arc::new(reader));
        }
        let num_rows = self.num_rows_to_shuffle().await?;
        self.progress
            .stage_start("shuffle", num_rows, "rows")
            .await?;
        let input = self.shuffle_data_input.lock().unwrap().take();
        let data = match input {
            Some(data) => data,
            None => self.dataset_shuffle_input().boxed().await?,
        };
        self.shuffle_and_quantize(ivf, quantizer, data).await
    }

    #[instrument(name = "build_partitions", level = "debug", skip_all)]
    fn build_fresh_partitions(
        &self,
        ivf: &IvfModel,
        quantizer: &Q,
        reader: Arc<dyn ShuffleReader>,
    ) -> Result<BuildStream> {
        build_fresh_partitions_windowed(
            reader,
            ivf.num_partitions(),
            self.partition_builder(ivf, quantizer)?,
            FreshPartitionBuildLimits::default(),
        )
    }

    /// Remap through an in-memory mapping (the legacy entry point). The
    /// per-partition tasks are `'static`, so the map is shared through an
    /// owned translator (the same clone this method always made).
    pub async fn remap(&mut self, mapping: &RowAddrRemap) -> Result<Vec<IndexFile>> {
        self.remap_with(RowAddrTranslator::sync(mapping.clone()), None)
            .await
    }

    /// Remap through a translator whose payload may need reads, one
    /// partition's addresses at a time.
    pub async fn remap_streaming(&mut self, mapping: &RowAddrTranslator) -> Result<Vec<IndexFile>> {
        self.remap_with(mapping.clone(), None).await
    }

    pub(crate) async fn remap_with(
        &mut self,
        mapping: RowAddrTranslator,
        owned_fragments: Option<&RoaringBitmap>,
    ) -> Result<Vec<IndexFile>> {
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
                Result::Ok(Budgeted::untracked(PartitionBuildResult {
                    partition_id: part_id,
                    built: Some(BuiltPartition::new::<S, Q>(storage, index, 0.0)?),
                }))
            }
        });

        // `merge_partitions` is the bulk of this future; `remap_streaming`/`remap`
        // and the 11-arm v3 dispatch (`remap_index_file_v3`) each carry a copy
        // otherwise. The eager compaction remap polls that chain under Python's
        // `block_on` on the calling thread, which overflowed the Windows
        // main-thread stack in CI (dev-profile wheel, opt-level 0, where every
        // awaited future is also a separate stack temporary of its caller).
        let files = Box::pin(
            self.write_partitions(
                stream::iter(build_iter)
                    .buffered(get_num_compute_intensive_cpus())
                    .boxed(),
            ),
        )
        .await?;
        Ok(files)
    }

    pub fn with_ivf(&mut self, ivf: IvfModel) -> &mut Self {
        self.ivf = Some(ivf);
        self
    }

    pub fn with_quantizer(&mut self, quantizer: Q) -> &mut Self {
        self.quantizer = Some(quantizer);
        self
    }

    /// Read existing rows from `indices`, keeping every row they hold.
    pub fn with_existing_indices(&mut self, indices: Vec<Arc<dyn VectorIndex>>) -> &mut Self {
        self.existing_indices = indices.into_iter().map(ExistingIndex::unfiltered).collect();
        self
    }

    /// Read existing rows from `sources`, keeping only the rows each segment is still
    /// allowed to contribute. See [`ExistingIndex`].
    pub fn with_existing_index_sources(&mut self, sources: Vec<ExistingIndex>) -> &mut Self {
        self.existing_indices = sources;
        self
    }

    /// Set fragment filter for distributed indexing
    pub fn with_fragment_filter(&mut self, fragment_ids: Vec<u32>) -> &mut Self {
        self.fragment_filter = Some(Dataset::normalize_fragment_ids(&fragment_ids));
        self
    }

    pub fn with_optional_fragment_filter(&mut self, fragment_ids: Option<&[u32]>) -> &mut Self {
        if let Some(fragment_ids) = fragment_ids {
            self.fragment_filter = Some(Dataset::normalize_fragment_ids(fragment_ids));
        }
        self
    }

    /// Train the IVF model and quantizer but shuffle no rows, so `build()`
    /// writes an index that carries the model and nothing else.
    pub fn with_train_only(&mut self, train_only: bool) -> &mut Self {
        if train_only {
            self.shuffle_reader = Some(Arc::new(EmptyReader));
        }
        self
    }

    /// Control whether codes are transposed when building storage.
    /// This mainly affects intermediate PQ/RQ storage when building distributed indices.
    pub fn with_transpose(&mut self, transpose: bool) -> &mut Self {
        self.transpose_codes = transpose;
        self
    }

    /// Set progress callback for index building
    /// Rows per partition the index was created for. Split and join thresholds
    /// are derived from it; without it the index type's default is used.
    pub fn with_target_partition_size(
        &mut self,
        target_partition_size: Option<usize>,
    ) -> &mut Self {
        self.target_partition_size = target_partition_size;
        self
    }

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
    async fn train_ivf(&self) -> Result<IvfModel> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before loading or building IVF",
            ));
        };
        let dim = utils::get_vector_dim(dataset.schema(), &self.column)?;
        let ivf_params = self
            .ivf_params
            .as_ref()
            .ok_or(Error::invalid_input("IVF build params not set"))?;
        // The merge replaces the model's loss with the shuffle's.
        super::ivf::build_ivf_model_with_sample_loss(
            dataset,
            &self.column,
            dim,
            self.distance_type,
            ivf_params,
            self.fragment_filter.as_deref(),
            self.progress.clone(),
            super::ivf::SampleLoss::Skip,
        )
        .await
    }

    #[instrument(name = "load_or_build_quantizer", level = "debug", skip_all)]
    async fn train_quantizer(&self, ivf: &IvfModel) -> Result<Q> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before loading or building quantizer",
            ));
        };
        let sample_size_hint = match &self.quantizer_params {
            Some(params) => params.try_sample_size()?,
            None => 256 * 256, // here it must be retrain, let's just set sample size to the default value
        };

        let start = std::time::Instant::now();
        info!(
            "loading training data for quantizer. sample size: {}",
            sample_size_hint
        );
        let training_data = utils::maybe_sample_training_data(
            dataset,
            &self.column,
            sample_size_hint,
            self.fragment_filter.as_deref(),
        )
        .await?;
        info!(
            "Finished loading training data in {:02} seconds",
            start.elapsed().as_secs_f32()
        );

        // If metric type is cosine, normalize the training data, and after this point,
        // treat the metric type as L2.
        let training_data = if self.distance_type == DistanceType::Cosine {
            lance_linalg::kernels::normalize_fsl_owned(training_data)?
        } else {
            training_data
        };

        // we filtered out nulls when sampling, but we still need to filter out NaNs and INFs here
        let training_data = utils::filter_finite_training_data(training_data)?;

        let training_data = if Q::use_residual(self.distance_type) {
            let ivf_transformer = lance_index::vector::ivf::new_ivf_transformer(
                ivf.centroids.clone().ok_or_else(|| {
                    Error::invalid_input("missing IVF centroids for residual training")
                })?,
                DistanceType::L2,
                vec![],
            );
            span!(Level::INFO, "compute residual for PQ training")
                .in_scope(|| ivf_transformer.compute_residual(&training_data))?
        } else {
            training_data
        };

        info!("Start to train quantizer");
        let start = std::time::Instant::now();
        let quantizer_params = self
            .quantizer_params
            .as_ref()
            .ok_or(Error::invalid_input("quantizer build params not set"))?;
        let quantizer = Q::build(&training_data, DistanceType::L2, quantizer_params)?;
        info!(
            "Trained quantizer in {:02} seconds",
            start.elapsed().as_secs_f32()
        );
        Ok(quantizer)
    }

    async fn open_precomputed_partition_artifact(
        &self,
        ivf: &IvfModel,
        quantizer: &Q,
    ) -> Result<Option<PartitionArtifactShuffleReader>> {
        let Some(params) = &self.ivf_params else {
            return Ok(None);
        };
        let Some(uri) = params.precomputed_partition_artifact_uri.as_deref() else {
            return Ok(None);
        };
        let dataset = self.dataset.as_ref().ok_or_else(|| {
            Error::internal("dataset must be set before opening a partition artifact")
        })?;
        if self.shuffle_data_input.lock().unwrap().is_some() {
            return Err(Error::invalid_input(
                "precomputed_partition_artifact_uri cannot be combined with an input stream",
            ));
        }
        // Use the quantizer's physical code width, including packed 4-bit codes.
        let code_field = quantizer.field();
        let code_width = match code_field.data_type() {
            DataType::FixedSizeList(_, width)
                if Q::quantization_type() == QuantizationType::Product && *width > 0 =>
            {
                *width
            }
            _ => {
                return Err(Error::invalid_input(
                    "precomputed_partition_artifact_uri requires product quantization with a positive code width",
                ));
            }
        };
        let reader = PartitionArtifactShuffleReader::try_open(
            dataset.session().store_registry(),
            uri,
            params.storage_options.as_ref(),
            ivf.num_partitions(),
            code_width,
        )
        .await?;
        // A fixed-size list contributes at most one vector per live row. A
        // multivector list can contribute more, and either can omit invalid vectors.
        let (vector_type, _) = get_vector_type(dataset.schema(), &self.column)?;
        if matches!(vector_type, DataType::FixedSizeList(_, _)) {
            let live_rows = dataset.count_rows(None).await?;
            if reader.num_rows() > live_rows {
                return Err(Error::invalid_input(format!(
                    "partition artifact has {} encoded vectors for column '{}', exceeding the {live_rows} live rows in dataset version {}",
                    reader.num_rows(),
                    self.column,
                    dataset.version().version
                )));
            }
        }
        Ok(Some(reader))
    }

    async fn num_rows_to_shuffle(&self) -> Result<Option<u64>> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Ok(None);
        };
        match &self.fragment_filter {
            Some(fragment_ids) => Ok(Some(
                dataset
                    .count_rows_in_existing_fragments(fragment_ids)
                    .await? as u64,
            )),
            None => Ok(Some(dataset.count_rows(None).await? as u64)),
        }
    }

    async fn dataset_shuffle_input(&self) -> Result<BatchStream> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input("dataset not set before shuffling"));
        };

        let stream = match self
            .ivf_params
            .as_ref()
            .and_then(|p| p.precomputed_shuffle_buffers.as_ref())
        {
            Some((uri, _)) => {
                let uri = to_local_path(uri);
                // the uri points to data directory,
                // so need to trim the "data" suffix for reading the dataset
                let uri = uri.trim_end_matches("data");
                log::info!("shuffle with precomputed shuffle buffers from {}", uri);
                let ds = Dataset::open(uri).await?;
                ds.scan().try_into_stream().await?
            }
            _ => {
                log::info!("shuffle column {} over dataset", self.column);
                let mut builder = dataset.scan();
                builder
                    .batch_readahead(get_num_compute_intensive_cpus())
                    .project(&[self.column.as_str()])?
                    .with_row_id();

                // Apply fragment filter for distributed indexing
                if let Some(fragment_ids) = &self.fragment_filter {
                    log::info!(
                        "applying fragment filter for distributed indexing: {:?}",
                        fragment_ids
                    );
                    builder.with_fragments(
                        dataset.get_existing_fragment_metadata_from_ids(fragment_ids),
                    );
                }

                let (vector_type, _) = get_vector_type(dataset.schema(), &self.column)?;
                let is_multivector = matches!(vector_type, datatypes::DataType::List(_));
                if is_multivector {
                    // A scan batch stays near RAW_VECTOR_FETCH_BYTES however many
                    // vectors a row holds, and a row over that is sliced, so the
                    // read-ahead and each transform are bounded in bytes.
                    let num_rows = self.num_rows_to_shuffle().await?.unwrap_or(0) as usize;
                    let vectors_per_row = Box::pin(estimate_multivector_vectors_per_row(
                        dataset,
                        &self.column,
                        num_rows,
                        self.fragment_filter.as_deref(),
                    ))
                    .await?;
                    let field = dataset.schema().field(&self.column).ok_or_else(|| {
                        Error::invalid_input(format!("column {} not found", self.column))
                    })?;
                    let vector_bytes = multivector_row_bytes(&field.data_type(), 1)?;
                    let (batch_size, readahead) = multivector_scan_shape(
                        vectors_per_row.saturating_mul(vector_bytes),
                        get_num_compute_intensive_cpus(),
                    );
                    builder.batch_size(batch_size).batch_readahead(readahead);
                    let max_vectors = (RAW_VECTOR_FETCH_BYTES / vector_bytes).max(1);
                    let column = self.column.clone();
                    let slices = builder
                        .try_into_stream()
                        .await?
                        .map(move |batch| {
                            split_multivector_rows(&batch?, &column, max_vectors)
                                .map(|slices| stream::iter(slices.into_iter().map(Ok)))
                        })
                        .try_flatten();
                    return Ok(slices.boxed());
                }
                builder.try_into_stream().await?
            }
        };

        if let Some((row_id_idx, _)) = stream.schema().column_with_name("row_id") {
            // When using precomputed shuffle buffers we can't use the column name _rowid
            // since it is reserved.  So we tolerate `row_id` as well here (and rename it
            // to _rowid to match the non-precomputed path)
            Ok(rename_row_id(stream, row_id_idx).boxed())
        } else {
            Ok(stream.boxed())
        }
    }

    /// Attach an unindexed input stream. The shuffle is deferred until
    /// `build()` so progress reporting wraps the actual shuffle work.
    /// Data must have schema | ROW_ID | vector_column |.
    ///
    /// Passing `None` records "no unindexed data" by installing an empty
    /// shuffle reader directly, so `build()` won't fall back to re-scanning
    /// the dataset.
    pub fn shuffle_data_input(
        &mut self,
        data: Option<impl RecordBatchStream + Unpin + 'static>,
    ) -> &mut Self {
        match data {
            Some(d) => {
                *self.shuffle_data_input.lock().unwrap() = Some(d.boxed());
            }
            None => {
                self.shuffle_reader = Some(Arc::new(EmptyReader));
            }
        }
        self
    }

    // shuffle the unindexed data and existing indices
    // data must be with schema | ROW_ID | vector_column |
    // the shuffled data will be with schema | ROW_ID | PART_ID | code_column |
    pub async fn shuffle_data(
        &mut self,
        data: Option<impl Stream<Item = Result<RecordBatch>> + Unpin + Send + 'static>,
    ) -> Result<&mut Self> {
        let Some(ivf) = self.ivf.as_ref() else {
            return Err(Error::invalid_input("IVF not set before shuffle data"));
        };

        let Some(data) = data else {
            // If we don't specify the shuffle reader, it's going to re-read the
            // dataset and duplicate the data.
            self.shuffle_reader = Some(Arc::new(EmptyReader));

            return Ok(self);
        };

        let Some(quantizer) = self.quantizer.as_ref() else {
            return Err(Error::invalid_input(
                "quantizer not set before shuffle data",
            ));
        };
        self.shuffle_reader = Some(
            self.shuffle_and_quantize(ivf, quantizer, data.boxed())
                .await?,
        );
        Ok(self)
    }

    async fn shuffle_and_quantize(
        &self,
        ivf: &IvfModel,
        quantizer: &Q,
        data: BatchStream,
    ) -> Result<Arc<dyn ShuffleReader>> {
        let Some(shuffler) = self.shuffler.as_ref() else {
            return Err(Error::invalid_input("shuffler not set before shuffle data"));
        };

        let code_column = quantizer.column();

        let transformer = Arc::new(
            lance_index::vector::ivf::new_ivf_transformer_with_quantizer(
                ivf.centroids.clone().unwrap(),
                self.distance_type,
                &self.column,
                quantizer.clone().into(),
                None,
            )?,
        );

        let shuffle_reader = shuffle_transformed(
            data,
            transformer,
            code_column,
            self.ivf_params.as_ref(),
            shuffler.as_ref(),
        )
        .await?;
        Ok(match shuffle_reader {
            Some(reader) => reader.into(),
            None => {
                log::info!("no data to shuffle");
                Arc::new(IvfShufflerReader::new(
                    Arc::new(self.store.clone()),
                    self.temp_dir.clone(),
                    vec![0; ivf.num_partitions()],
                    0.0,
                ))
            }
        })
    }

    #[instrument(name = "build_partitions", level = "debug", skip_all)]
    async fn build_incremental_partitions(
        &mut self,
        reader: Arc<dyn ShuffleReader>,
    ) -> Result<(usize, BuildStream)> {
        let Some(ivf) = self.ivf.as_ref() else {
            return Err(Error::invalid_input(
                "IVF not set before building partitions",
            ));
        };
        // Without partition adjustment, honor the requested merge window. An unset
        // count appends a delta; an explicit count still merges the selected segments.
        let num_indices_to_merge = self
            .optimize_options
            .as_ref()
            .and_then(|opt| opt.num_indices_to_merge);
        let no_partition_adjustment = || {
            let is_retrain = self
                .optimize_options
                .as_ref()
                .map(|opt| opt.retrain)
                .unwrap_or(false);
            let num_to_merge = match is_retrain {
                true => self.existing_indices.len(), // retrain, merge all indices
                false => num_indices_to_merge.unwrap_or(0),
            };

            let indices_to_merge = self.existing_indices
                [self.existing_indices.len().saturating_sub(num_to_merge)..]
                .to_vec();

            (ivf.num_partitions(), Arc::new(indices_to_merge), None)
        };

        let enable_partition_rebalancing = self
            .optimize_options
            .as_ref()
            .is_some_and(|options| options.enable_partition_rebalancing);
        let (num_partitions, merge_indices, partition_adjustment) = if (num_indices_to_merge
            .is_some()
            && !enable_partition_rebalancing)
            || self.optimize_options.is_none()
        {
            no_partition_adjustment()
        } else {
            let target_partition_size = self.effective_target_partition_size()?;
            let PartitionAdjustmentPlan {
                splits,
                joins,
                partition_sizes,
            } = PartitionAdjuster::check_partition_adjustment(
                ivf,
                reader.as_ref(),
                &self.existing_indices,
                target_partition_size,
            )?;
            let split_result = if splits.is_empty() {
                None
            } else {
                log::info!(
                    "split partitions {:?} (target partition size {}), will merge all {} delta indices",
                    splits,
                    target_partition_size,
                    self.existing_indices.len()
                );
                self.partition_adjuster()
                    .split_partitions_streaming(&splits, ivf)
                    .boxed()
                    .await?
            };
            if let Some(split_result) = split_result {
                let Some(ivf) = self.ivf.as_mut() else {
                    return Err(Error::invalid_input(
                        "IVF not set before building partitions",
                    ));
                };
                ivf.centroids = Some(split_result.new_centroids);
                (
                    ivf.num_partitions(),
                    Arc::new(self.existing_indices.clone()),
                    Some(PartitionAdjustment::Split {
                        affected_partitions: split_result.affected_partitions,
                        reindexed_row_ids: split_result.reindexed_row_ids,
                        split_shuffle_reader: split_result.shuffle_reader,
                    }),
                )
            } else if !joins.is_empty() {
                log::info!(
                    "join partitions {:?} (target partition size {}), will merge all {} delta indices",
                    joins,
                    target_partition_size,
                    self.existing_indices.len()
                );
                let results = self
                    .partition_adjuster()
                    .join_partitions(
                        &joins,
                        ivf,
                        &partition_sizes,
                        MAX_PARTITION_SIZE_FACTOR * target_partition_size,
                    )
                    .boxed()
                    .await?;
                let Some(ivf) = self.ivf.as_mut() else {
                    return Err(Error::invalid_input(
                        "IVF model not set before joining partitions",
                    ));
                };
                ivf.centroids = Some(results.new_centroids);
                (
                    results.kept_partitions.len(),
                    Arc::new(self.existing_indices.clone()),
                    Some(PartitionAdjustment::Join {
                        kept_partitions: results.kept_partitions,
                        reindexed_row_ids: results.reindexed_row_ids,
                        join_shuffle_reader: results.join_shuffle_reader,
                    }),
                )
            } else {
                no_partition_adjustment()
            }
        };
        let indices_merged = merge_indices.len();
        log::info!(
            "merge {}/{} delta indices",
            indices_merged,
            self.existing_indices.len()
        );

        let ivf = self
            .ivf
            .as_ref()
            .ok_or_else(|| Error::invalid_input("IVF model missing after partition adjustment"))?;
        let quantizer = self
            .quantizer
            .as_ref()
            .ok_or_else(|| Error::invalid_input("quantizer not set before building partition"))?;
        let build_partition = self.partition_builder(ivf, quantizer)?;
        // Splits, joins and explicit merges reuse each partition's existing
        // HNSW graphs instead of rebuilding it. A retrain moves every centroid,
        // so old graphs would hold unrelated rows. RQ graph builds score rows
        // staged from the partition centroid, which the graph merge does not
        // stage.
        let is_retrain = self
            .optimize_options
            .as_ref()
            .is_some_and(|options| options.retrain);
        let reuse_graphs = S::name() == HNSW::name()
            && Q::quantization_type() != QuantizationType::Rabit
            && !is_retrain
            && !merge_indices.is_empty();
        let load_partition_graphs = reuse_graphs.then(|| {
            Arc::new(|partition, indices: Arc<Vec<ExistingIndex>>| {
                async move { Self::load_partition_graphs(partition, indices.as_ref()).await }
                    .boxed()
            }) as LoadPartitionGraphsFn
        });
        let stream = build_merged_partitions(
            reader,
            num_partitions,
            merge_indices,
            partition_adjustment,
            build_partition,
            load_partition_graphs,
        );
        Ok((indices_merged, stream))
    }

    fn partition_builder(&self, ivf: &IvfModel, quantizer: &Q) -> Result<BuildPartitionFn> {
        let params = self.sub_index_params.clone().ok_or_else(|| {
            Error::invalid_input("sub index params not set before building partition")
        })?;
        // Only graph builds score rows pairwise, which RQ stages from the centroid.
        let centroids = if S::name() == HNSW::name() {
            ivf.centroids.clone()
        } else {
            None
        };
        Ok(Self::build_partition_fn(
            self.distance_type,
            quantizer.clone(),
            params,
            self.column.clone(),
            self.frag_reuse_index.clone(),
            centroids,
        ))
    }

    fn build_partition_fn(
        distance_type: DistanceType,
        quantizer: Q,
        sub_index_params: S::BuildParams,
        column: String,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
        centroids: Option<FixedSizeListArray>,
    ) -> BuildPartitionFn {
        Arc::new(move |partition_id, batches, loss, old_graphs| {
            let num_rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
            if num_rows == 0 {
                return Ok(None);
            }
            let (storage, sub_index) = if old_graphs.is_empty() {
                Self::build_index(
                    distance_type,
                    quantizer.clone(),
                    sub_index_params.clone(),
                    batches,
                    column.clone(),
                    frag_reuse_index.clone(),
                    centroids.as_ref().map(|c| c.value(partition_id)),
                )?
            } else {
                Self::merge_partition_graphs(
                    distance_type,
                    quantizer.clone(),
                    sub_index_params.clone(),
                    batches,
                    column.clone(),
                    frag_reuse_index.clone(),
                    old_graphs,
                )?
            };
            BuiltPartition::new::<S, Q>(storage, sub_index, loss).map(Some)
        })
    }

    #[instrument(name = "build_index", level = "debug", skip_all)]
    #[allow(clippy::too_many_arguments)]
    fn build_index(
        distance_type: DistanceType,
        quantizer: Q,
        sub_index_params: S::BuildParams,
        batches: Vec<RecordBatch>,
        column: String,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
        centroid: Option<ArrayRef>,
    ) -> Result<(Q::Storage, S)> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(CompactFragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        let storage =
            StorageBuilder::new_with_remapper(column, distance_type, quantizer, frag_reuse_index)?
                .build(batches)?;
        // Only the graph build reads the rows a centroid stages.
        let sub_index = match centroid {
            Some(centroid) => S::index_vectors(
                &storage.clone().with_centroid(centroid.as_ref())?,
                sub_index_params,
            )?,
            None => S::index_vectors(&storage, sub_index_params)?,
        };

        Ok((storage, sub_index))
    }

    /// The HNSW graph of partition `part_id` in each of `existing_indices` that
    /// holds rows of it, with the row id of each graph node.
    async fn load_partition_graphs(
        part_id: usize,
        existing_indices: &[ExistingIndex],
    ) -> Result<Vec<OldPartitionGraph>> {
        let mut graphs = Vec::new();
        for source in existing_indices {
            let existing_index = source
                .index
                .as_any()
                .downcast_ref::<IVFIndex<S, Q>>()
                .ok_or(Error::invalid_input("existing index is not IVF index"))?;
            if part_id >= existing_index.ivf_model().num_partitions()
                || existing_index.ivf_model().partition_size(part_id) == 0
            {
                continue;
            }
            // Resolved before the partition loads, as in `take_partition_batches`.
            let old_data_filter = source.old_data_filter().await?;
            let storage = existing_index.load_partition_storage(part_id, None).await?;
            let storage_row_ids = UInt64Array::from_iter_values(storage.row_ids().copied());
            // A stable-row-id update keeps the row id but supersedes the vector,
            // so the filter's rows must not claim the current copy's position.
            let owned = old_data_filter.map(|filter| filter.filter_row_ids(&storage_row_ids));
            let row_id_at = |position: usize| {
                owned
                    .as_ref()
                    .is_none_or(|owned| owned.value(position))
                    .then(|| storage_row_ids.value(position))
            };
            // Deferred compaction drops deleted rows while the storage loads,
            // but graph nodes keep addressing the stored rows by position.
            let row_ids = match existing_index
                .dropped_row_positions(part_id, storage.len(), None)
                .await?
            {
                Some(positions) => positions
                    .iter()
                    .map(|position| position.and_then(|position| row_id_at(position as usize)))
                    .collect(),
                None => (0..storage_row_ids.len()).map(row_id_at).collect(),
            };
            graphs.push(OldPartitionGraph {
                row_ids,
                graph: existing_index
                    .read_sub_index_batch(part_id, None, None)
                    .await?,
            });
        }
        Ok(graphs)
    }

    /// Build a partition holding the rows of `batches` from its `old_graphs`.
    ///
    /// Old graph nodes whose rows are not in `batches`, because a split moved
    /// them away or their segment may no longer contribute them, count as
    /// deleted, and rows of `batches` in no old graph are indexed as one more
    /// delta graph. [`choose_merge_strategy_for_rows`] then either rebuilds the partition
    /// from scratch or repairs the deleted nodes out of the largest old graph and
    /// batch inserts the live rows of the others into it.
    ///
    /// Row ids of `batches` and `old_graphs` are translated through
    /// `frag_reuse_index` first, as [`Self::build_index`] does, so a row it
    /// drops counts as deleted.
    fn merge_partition_graphs(
        distance_type: DistanceType,
        quantizer: Q,
        sub_index_params: S::BuildParams,
        batches: Vec<RecordBatch>,
        column: String,
        frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
        old_graphs: Vec<OldPartitionGraph>,
    ) -> Result<(Q::Storage, S)> {
        let rebuild = |batches| {
            Self::build_index(
                distance_type,
                quantizer.clone(),
                sub_index_params.clone(),
                batches,
                column.clone(),
                frag_reuse_index.clone(),
                None,
            )
        };
        let remapper = frag_reuse_index
            .clone()
            .map(|index| Arc::new(CompactFragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        let mut rows = arrow::compute::concat_batches(batches[0].schema_ref(), &batches)?;
        if let Some(remapper) = &remapper {
            let row_id_idx = rows.schema().index_of(ROW_ID)?;
            rows = remapper.remap_row_ids_record_batch(rows, row_id_idx)?;
            if rows.num_rows() == 0 {
                return rebuild(batches);
            }
        }
        let storage_builder = StorageBuilder::new_with_remapper(
            column.clone(),
            distance_type,
            quantizer.clone(),
            None,
        )?;
        let storage_of = |positions: &[u32]| {
            let positions = UInt32Array::from(positions.to_vec());
            storage_builder.build(vec![arrow::compute::take_record_batch(&rows, &positions)?])
        };

        let row_positions: HashMap<u64, u32> = rows[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .enumerate()
            .map(|(position, row_id)| (*row_id, position as u32))
            .collect();
        if row_positions.len() != rows.num_rows() {
            log::warn!("Rebuilding a partition whose rows repeat a row id");
            return rebuild(batches);
        }

        let mut graphs = Vec::with_capacity(old_graphs.len() + 1);
        for old in &old_graphs {
            let graph = HNSW::load(old.graph.clone())?;
            if graph.len() != old.row_ids.len() {
                log::warn!(
                    "Rebuilding a partition whose old graph has {} nodes for {} rows",
                    graph.len(),
                    old.row_ids.len()
                );
                return rebuild(batches);
            }
            graphs.push(graph);
        }
        let old_row_ids: Vec<Vec<Option<u64>>> = old_graphs
            .iter()
            .map(|old| match &remapper {
                Some(remapper) => old
                    .row_ids
                    .iter()
                    .map(|row_id| row_id.and_then(|id| remapper.remap_row_id(id)))
                    .collect(),
                None => old.row_ids.clone(),
            })
            .collect();

        // Node `i` of graph `g` holds row `positions[g][i]` of `rows`; deleted
        // nodes keep a placeholder so node ids stay aligned.
        let mut claimed = vec![false; rows.num_rows()];
        let mut positions: Vec<Vec<u32>> = Vec::with_capacity(old_graphs.len() + 1);
        let mut deleted = Vec::with_capacity(old_graphs.len() + 1);
        for graph_positions in claim_old_nodes(&old_row_ids, &row_positions) {
            let mut graph_deleted = RoaringBitmap::new();
            let graph_positions = graph_positions
                .into_iter()
                .enumerate()
                .map(|(node, position)| match position {
                    Some(position) => {
                        claimed[position as usize] = true;
                        position
                    }
                    None => {
                        graph_deleted.insert(node as u32);
                        u32::MAX
                    }
                })
                .collect();
            positions.push(graph_positions);
            deleted.push(graph_deleted);
        }
        let new_positions: Vec<u32> = (0..rows.num_rows() as u32)
            .filter(|position| !claimed[*position as usize])
            .collect();

        // The old graph with the most live rows is the base.
        let live = |g: usize| graphs[g].len() - deleted[g].len() as usize;
        let base = (0..old_graphs.len())
            .max_by_key(|g| live(*g))
            .expect("old_graphs is not empty");
        // The strategy depends only on row counts, so a rebuild is chosen
        // before the new rows are indexed as a graph it would discard.
        let mut delta_rows = SegmentRows {
            rows: new_positions.len(),
            dead_rows: 0,
        };
        for g in (0..old_graphs.len()).filter(|g| *g != base) {
            delta_rows.rows += graphs[g].len();
            delta_rows.dead_rows += deleted[g].len() as usize;
        }
        let base_rows = SegmentRows {
            rows: graphs[base].len(),
            dead_rows: deleted[base].len() as usize,
        };
        let strategy = choose_merge_strategy_for_rows(base_rows, delta_rows, &mut rand::rng());
        if strategy == DeltaMergeStrategy::Rebuild {
            return rebuild(batches);
        }

        if !new_positions.is_empty() {
            let new_graph = S::index_vectors(&storage_of(&new_positions)?, sub_index_params)?;
            graphs.push(HNSW::load(new_graph.to_batch()?)?);
            positions.push(new_positions);
            deleted.push(RoaringBitmap::new());
        }
        graphs.swap(0, base);
        positions.swap(0, base);
        deleted.swap(0, base);

        let partition: Vec<PartitionGraph<'_>> = graphs
            .iter()
            .zip(&deleted)
            .map(|(graph, deleted)| PartitionGraph { graph, deleted })
            .collect();

        // A batched insert keeps the base's deleted nodes, but these rows are
        // gone from the partition, so they are repaired out first.
        let (repaired, base_positions) = if strategy == DeltaMergeStrategy::BatchedInsert
            && !deleted[0].is_empty()
        {
            let mut kept = Vec::with_capacity(positions[0].len());
            let new_ids: Vec<Option<u32>> = positions[0]
                .iter()
                .enumerate()
                .map(|(node, position)| {
                    (!deleted[0].contains(node as u32)).then(|| {
                        kept.push(*position);
                        (kept.len() - 1) as u32
                    })
                })
                .collect();
            let graph = remap_graph_repair(&old_graphs[base].graph, &new_ids, &storage_of(&kept)?)?;
            (Some(HNSW::load(graph)?), kept)
        } else {
            (None, std::mem::take(&mut positions[0]))
        };
        let no_deleted = RoaringBitmap::new();
        let base = match &repaired {
            Some(graph) => PartitionGraph {
                graph,
                deleted: &no_deleted,
            },
            None => partition[0],
        };
        positions[0] = base_positions;

        let merged = merge_deltas_with(strategy, &base, &partition[1..], |rows| {
            let rows: Vec<u32> = rows
                .iter()
                .map(|row| positions[row.graph][row.row as usize])
                .collect();
            storage_of(&rows)
        })?;
        Ok((merged.storage, S::load(merged.graph.to_batch()?)?))
    }

    async fn write_partitions(&self, build_stream: BuildStream) -> Result<Vec<IndexFile>> {
        let ivf = self
            .ivf
            .as_ref()
            .ok_or_else(|| Error::invalid_input("IVF not set before merge partitions"))?;
        let quantizer = self
            .quantizer
            .as_ref()
            .ok_or_else(|| Error::invalid_input("quantizer not set before merge partitions"))?;
        let layout = self.merge_layout(quantizer)?;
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
                .as_deref()
                .map(ShuffleReader::total_loss),
            write_pipeline_depth: self.merge_write_pipeline_depth,
        };
        merge_partitions(ivf, target, layout, build_stream).await
    }

    fn merge_layout(&self, quantizer: &Q) -> Result<MergeLayout> {
        let quantization_type = Q::quantization_type();
        let mut storage_fields = vec![ROW_ID_FIELD.clone(), quantizer.field()];
        storage_fields.extend(quantizer.extra_fields());
        let transposed = match quantization_type {
            QuantizationType::Product | QuantizationType::Rabit => self.transpose_codes,
            _ => false,
        };
        // For now, each partition's metadata is just the quantizer,
        // it's all the same for now, so we just take the first one
        let mut metadata = quantizer.metadata(Some(QuantizationMetadata {
            codebook_position: Some(0),
            codebook: None,
            transposed,
        }));
        let extra_buffer = metadata.extra_metadata()?;
        Ok(MergeLayout {
            quantization_type,
            storage_fields,
            index_schema: S::schema().as_ref().try_into()?,
            sub_index_metadata_key: S::metadata_key(),
            empty_partition_metadata: S::empty_partition_metadata(self.sub_index_params.as_ref())
                .unwrap_or_default(),
            index_type: index_type_string(S::name().try_into()?, quantization_type),
            quantizer_metadata: QuantizerMetadataWriter {
                extra_buffer,
                serialize: Box::new(move |buffer_index| {
                    if let Some(idx) = buffer_index {
                        metadata.set_buffer_index(idx);
                    }
                    Ok(serde_json::to_string(&metadata)?)
                }),
            },
        })
    }

    /// Rows per partition that split and join thresholds are derived from: the
    /// value the index was created with when known, else the type default.
    fn effective_target_partition_size(&self) -> Result<usize> {
        if let Some(size) = self.target_partition_size {
            return Ok(size);
        }
        let index_type = IndexType::try_from(
            index_type_string(S::name().try_into()?, Q::quantization_type()).as_str(),
        )?;
        Ok(index_type.target_partition_size())
    }

    fn partition_adjuster(&self) -> PartitionAdjuster<'_> {
        PartitionAdjuster {
            store: &self.store,
            column: self.column.clone(),
            temp_dir: &self.temp_dir,
            distance_type: self.distance_type,
            dataset: self.dataset.as_ref(),
            quantizer: self.quantizer.clone().map(Into::into),
            shuffle_reader: self.shuffle_reader.as_ref(),
            existing_indices: &self.existing_indices,
            format_version: self.format_version,
        }
    }
}

/// Builds every partition of an optimize pass: rows come from the merged
/// segments and the shuffle, adjusted for a split or join.
fn build_merged_partitions(
    reader: Arc<dyn ShuffleReader>,
    num_partitions: usize,
    merge_indices: Arc<Vec<ExistingIndex>>,
    partition_adjustment: Option<PartitionAdjustment>,
    build_partition: BuildPartitionFn,
    load_partition_graphs: Option<LoadPartitionGraphsFn>,
) -> BuildStream {
    let partition_adjustment = Arc::new(partition_adjustment);
    let build_iter = (0..num_partitions).map(move |partition| {
        let output_partition_id = partition;
        let reader = reader.clone();
        let indices = merge_indices.clone();
        let build_partition = build_partition.clone();
        let load_partition_graphs = load_partition_graphs.clone();
        let partition_adjustment = partition_adjustment.clone();
        async move {
            let (is_affected, split_reindexed_row_ids, split_reader) =
                match partition_adjustment.as_ref() {
                    Some(PartitionAdjustment::Split {
                        affected_partitions,
                        reindexed_row_ids,
                        split_shuffle_reader,
                    }) => (
                        affected_partitions.contains(&partition),
                        Some(reindexed_row_ids.clone()),
                        Some(split_shuffle_reader.clone()),
                    ),
                    _ => (false, None, None),
                };
            let partition = match partition_adjustment.as_ref() {
                Some(PartitionAdjustment::Join {
                    kept_partitions, ..
                }) => kept_partitions[partition],
                _ => partition,
            };

            // For affected partitions, the split shuffle reader has
            // all data (existing + new), re-assigned with updated
            // centroids. For other partitions, read from existing
            // indices + original shuffle reader as normal.
            let (mut batches, mut loss) = if is_affected {
                take_partition_batches(
                    partition,
                    &[],
                    Some(split_reader.as_ref().unwrap().as_ref()),
                )
                .await?
            } else {
                take_partition_batches(partition, indices.as_ref(), Some(reader.as_ref())).await?
            };

            // For unaffected partitions during a split, vectors from
            // affected partitions may have been reassigned here. The split
            // reshuffles whole logical rows, so the old entries of those rows
            // leave this partition first.
            if !is_affected && let Some(sr) = split_reader.as_ref() {
                if let Some(reindexed_row_ids) = split_reindexed_row_ids.as_deref() {
                    drop_row_ids(&mut batches, reindexed_row_ids)?;
                }
                let (extra, extra_loss) =
                    take_partition_batches(partition, &[], Some(sr.as_ref())).await?;
                batches.extend(extra);
                loss += extra_loss;
            }
            // A join reindexes whole logical rows: their old entries
            // leave every partition, and their new ones come from the
            // join shuffler.
            if let Some(PartitionAdjustment::Join {
                reindexed_row_ids,
                join_shuffle_reader,
                ..
            }) = partition_adjustment.as_ref()
            {
                drop_row_ids(&mut batches, reindexed_row_ids)?;
                let (extra, extra_loss) =
                    take_partition_batches(partition, &[], Some(join_shuffle_reader.as_ref()))
                        .await?;
                batches.extend(extra);
                loss += extra_loss;
            }

            let mut old_graphs = match load_partition_graphs {
                Some(load) => load(partition, indices).await?,
                None => Vec::new(),
            };
            // A split or join reassigns every vector of a reindexed row, so an
            // old node keeping that row id may now stand for another
            // subvector of the row; those rows are indexed again.
            let join_reindexed_row_ids = match partition_adjustment.as_ref() {
                Some(PartitionAdjustment::Join {
                    reindexed_row_ids, ..
                }) => Some(reindexed_row_ids.as_ref()),
                _ => None,
            };
            for reindexed_row_ids in split_reindexed_row_ids
                .as_deref()
                .into_iter()
                .chain(join_reindexed_row_ids)
                .filter(|row_ids| !row_ids.is_empty())
            {
                for graph in &mut old_graphs {
                    for row_id in &mut graph.row_ids {
                        if row_id.is_some_and(|id| reindexed_row_ids.contains(&id)) {
                            *row_id = None;
                        }
                    }
                }
            }

            spawn_cpu(move || {
                Ok(Budgeted::untracked(PartitionBuildResult {
                    partition_id: output_partition_id,
                    built: build_partition(output_partition_id, batches, loss, old_graphs)?,
                }))
            })
            .await
        }
    });
    stream::iter(build_iter)
        .buffered(get_num_compute_intensive_cpus())
        .boxed()
}

/// Drops the entries of `row_ids` from every batch.
fn drop_row_ids(batches: &mut [RecordBatch], row_ids: &HashSet<u64>) -> Result<()> {
    if row_ids.is_empty() {
        return Ok(());
    }
    for batch in batches.iter_mut() {
        let batch_row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        let mask = BooleanArray::from_iter(
            batch_row_ids
                .iter()
                .map(|row_id| row_id.map(|row_id| !row_ids.contains(&row_id))),
        );
        *batch = arrow::compute::filter_record_batch(batch, &mask)?;
    }
    Ok(())
}

fn build_fresh_partitions_windowed(
    reader: Arc<dyn ShuffleReader>,
    num_partitions: usize,
    build_partition: BuildPartitionFn,
    limits: FreshPartitionBuildLimits,
) -> Result<BuildStream> {
    let concurrency = get_num_compute_intensive_cpus().max(1);
    let max_entries = concurrency.saturating_mul(PARTITION_BUILD_ENTRIES_PER_WORKER);
    let cpu_permits = Arc::new(Semaphore::new(concurrency));
    let jobs = stream::try_unfold(0usize, move |next_partition_id| {
        let reader = reader.clone();
        let build_partition = build_partition.clone();
        let cpu_permits = cpu_permits.clone();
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
            let window_entry_limit = partition_window_entry_limit(
                &planned_range,
                num_partitions,
                max_entries,
                concurrency,
            );
            let job = WeightedJob::with_permit(
                plan.estimated_decoded_bytes,
                move |mut admission| async move {
                    let mut window = reader
                        .read_partition_window(
                            planned_range.start,
                            limits.window_bytes,
                        )
                        .await?;
                    if window.partition_range != planned_range
                        || window.partitions.len() != planned_range.len()
                    {
                        return Err(Error::internal(format!(
                            "shuffle reader returned partition window {:?} with {} entries after planning {:?}",
                            window.partition_range,
                            window.partitions.len(),
                            planned_range
                        )));
                    }
                    for (expected_partition_id, partition) in
                        planned_range.clone().zip(&window.partitions)
                    {
                        if partition.partition_id != expected_partition_id {
                            return Err(Error::internal(format!(
                                "shuffle reader window {:?} returned partition id {} at position {}",
                                planned_range,
                                partition.partition_id,
                                expected_partition_id - planned_range.start
                            )));
                        }
                    }

                    let count_stream_bytes = window.materialized_decoded_bytes.is_none();
                    let mut decoded_bytes =
                        window.materialized_decoded_bytes.unwrap_or_default();
                    let mut inputs = Vec::with_capacity(window.partitions.len());
                    for mut partition in window.partitions.drain(..) {
                        let mut batches = Vec::new();
                        let mut loss = 0.0;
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

                    // Multiple windows each own a small FIFO entry budget so a
                    // later window cannot consume every slot needed for the
                    // oldest window to make ordered progress. If the whole
                    // shuffle fits in one window, that window owns the complete
                    // entry budget and can use the full CPU concurrency.
                    let entry_permits = Arc::new(Semaphore::new(window_entry_limit));
                    let builds = admit_partition_inputs(inputs, entry_permits)
                        .map_ok(move |(input, entry_permit)| {
                            let build_partition = build_partition.clone();
                            let cpu_permits = cpu_permits.clone();
                            async move {
                                let partition_id = input.partition_id;
                                let loss = input.loss;
                                let _cpu_permit =
                                    cpu_permits.acquire_owned().await.map_err(|_| {
                                        Error::internal(
                                            "partition build CPU semaphore was closed",
                                        )
                                    })?;
                                let built =
                                    spawn_cpu(move || build_partition(partition_id, input.batches, loss, Vec::new()))
                                .await?;
                                Ok::<_, Error>((
                                    PartitionBuildResult {
                                        partition_id,
                                        built,
                                    },
                                    entry_permit,
                                ))
                            }
                        })
                        .try_buffer_unordered(concurrency)
                        .boxed();
                    Ok::<(FreshWindowBuildStream, _), Error>((builds, admission))
                },
            );
            Ok(Some((job, next_partition_id)))
        }
    })
    .boxed();

    let windows = BoundedPartitionStream::try_new(
        jobs,
        concurrency,
        limits.decoded_budget_bytes,
        // One admission entry per outstanding window. Together with each
        // window's entry limit above, this bounds partition results by
        // `max_entries` even after an inner stream has finished.
        concurrency,
    )?;
    Ok(windows
        .map_ok(|window| {
            let Budgeted {
                value: builds,
                permit,
                entry_permit,
            } = window;
            debug_assert!(entry_permit.is_none());
            builds.map_ok(move |(value, entry_permit)| Budgeted {
                value,
                permit: permit.clone(),
                entry_permit: Some(entry_permit),
            })
        })
        .try_flatten_unordered(Some(concurrency))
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
    store: &'a ObjectStore,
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
    } = target;
    let MergeLayout {
        quantization_type,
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

    let writer_options = FileWriterOptions::default();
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
    let mut partition_index_metadata = Vec::with_capacity(ivf.num_partitions());

    let num_partitions = ivf.num_partitions();
    let mut ordered_results = OrderedPartitionResults::new(num_partitions);
    let mut total_loss = 0.0;
    log::info!("merging {} partitions", num_partitions);
    while let Some(result) = build_stream.try_next().await? {
        let partition_id = result.value.partition_id;
        ordered_results.push(partition_id, result)?;

        while let Some((partition_id, result)) = ordered_results.pop_next() {
            let Budgeted {
                value: PartitionBuildResult { built: part, .. },
                permit: _permit,
                entry_permit: _entry_permit,
            } = result;
            let completed_partitions = partition_id + 1;
            progress
                .stage_progress("merge_partitions", completed_partitions as u64)
                .await?;
            let Some(BuiltPartition {
                storage_batches,
                index_batch,
                loss,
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
            ROW_ID_FIELD.as_ref().clone(),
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

    let storage_summary = storage_writer.finish().await?;
    let index_summary = index_writer.finish().await?;

    log::info!("merging {} partitions done", ivf.num_partitions());

    Ok(vec![
        IndexFile {
            path: INDEX_AUXILIARY_FILE_NAME.to_string(),
            size_bytes: storage_summary.size_bytes,
            file_metadata_size_bytes: None,
        },
        IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: index_summary.size_bytes,
            file_metadata_size_bytes: None,
        },
    ])
}

fn rename_row_id(
    stream: impl RecordBatchStream + Unpin + 'static,
    row_id_idx: usize,
) -> impl RecordBatchStream + Unpin + 'static {
    let new_schema = Arc::new(arrow_schema::Schema::new(
        stream
            .schema()
            .fields
            .iter()
            .enumerate()
            .map(|(field_idx, field)| {
                if field_idx == row_id_idx {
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
async fn shuffle_transformed(
    data: BoxStream<'static, Result<RecordBatch>>,
    transformer: Arc<IvfTransformer>,
    code_column: &'static str,
    ivf_params: Option<&IvfBuildParams>,
    shuffler: &dyn Shuffler,
) -> Result<Option<Box<dyn ShuffleReader>>> {
    let precomputed_partitions = if let Some(params) = ivf_params {
        load_precomputed_partitions_if_available(params)
            .await?
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let partition_map = Arc::new(precomputed_partitions);
    let mut transformed_stream = Box::pin(
        data.map(move |batch| {
            let partition_map = partition_map.clone();
            let ivf_transformer = transformer.clone();
            lance_core::utils::tokio::spawn(async move {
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
            })
        })
        .buffered(get_num_compute_intensive_cpus())
        .map(|x| x.map_err(|e| Error::internal(format!("shuffle transform task failed: {e}")))?)
        .peekable(),
    );

    let batch = transformed_stream.as_mut().peek_mut().await;
    let schema = match batch {
        Some(Ok(b)) => b.schema(),
        Some(Err(e)) => return Err(std::mem::replace(e, Error::Stop)),
        None => return Ok(None),
    };

    shuffler
        .shuffle(Box::new(RecordBatchStreamAdapter::new(
            schema,
            transformed_stream,
        )))
        .await
        .map(Some)
}

/// What the split and join passes read from an [`IvfIndexBuilder`], with the
/// quantizer type erased. These passes only route and re-quantize rows, so
/// keeping them off the builder compiles them once instead of once per
/// sub-index and quantizer combination.
struct PartitionAdjuster<'a> {
    store: &'a ObjectStore,
    column: String,
    temp_dir: &'a Path,
    distance_type: DistanceType,
    dataset: Option<&'a Dataset>,
    quantizer: Option<Quantizer>,
    shuffle_reader: Option<&'a Arc<dyn ShuffleReader>>,
    existing_indices: &'a [ExistingIndex],
    format_version: ConcreteFileVersion,
}

impl PartitionAdjuster<'_> {
    // take raw vectors from the dataset
    //
    // returns batches of schema | row_id | vector |
    async fn take_vectors(
        dataset: &Dataset,
        column: &str,
        store: &ObjectStore,
        row_ids: &[u64],
    ) -> Result<Vec<RecordBatch>> {
        Self::take_vectors_stream(
            dataset,
            column,
            row_ids,
            store.block_size(),
            store.io_parallelism(),
        )
        .await?
        .try_collect()
        .await
    }

    /// The raw vectors of `row_ids` in chunks of `rows_per_chunk` rows with up
    /// to `prefetch` chunks in flight, each batch with schema | row_id | vector |.
    async fn take_vectors_stream(
        dataset: &Dataset,
        column: &str,
        row_ids: &[u64],
        rows_per_chunk: usize,
        prefetch: usize,
    ) -> Result<impl Stream<Item = Result<RecordBatch>> + Send + 'static> {
        let projection = Arc::new(dataset.schema().project(&[column])?);
        let row_ids = dataset.filter_deleted_ids(row_ids).await?;
        let dataset = dataset.clone();
        Ok(fetch_in_chunks(
            &row_ids,
            rows_per_chunk,
            prefetch,
            move |chunk| {
                let dataset = dataset.clone();
                let projection = projection.clone();
                async move {
                    dataset
                        .take_rows(&chunk, ProjectionRequest::Schema(projection))
                        .await
                }
            },
        ))
    }

    /// A chunk of raw vectors flattened to one row id per vector (a multivector
    /// row contributes every one of its vectors).
    fn flatten_raw_vectors(
        &self,
        batch: &RecordBatch,
    ) -> Result<(UInt64Array, FixedSizeListArray)> {
        let batch = Flatten::new(&self.column).transform(batch)?;
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().clone();
        let vectors = batch
            .column_by_qualified_name(&self.column)
            .ok_or(Error::invalid_input(format!(
                "vector column {} not found in batch {}",
                self.column,
                batch.schema()
            )))?
            .as_fixed_size_list()
            .clone();
        Ok((row_ids, vectors))
    }

    /// Decide which partitions to split and which to join away, from the
    /// partition sizes summed over the new rows and every existing segment.
    /// See [`plan_partition_adjustment`] for the rules.
    fn check_partition_adjustment(
        ivf: &IvfModel,
        reader: &dyn ShuffleReader,
        existing_indices: &[ExistingIndex],
        target_partition_size: usize,
    ) -> Result<PartitionAdjustmentPlan> {
        let mut partition_sizes = Vec::with_capacity(ivf.num_partitions());
        for partition in 0..ivf.num_partitions() {
            let mut num_rows = reader.partition_size(partition)?;
            for source in existing_indices.iter() {
                num_rows += source.index.partition_size(partition);
            }
            partition_sizes.push(num_rows);
        }
        let (splits, joins) = plan_partition_adjustment(&partition_sizes, target_partition_size);
        Ok(PartitionAdjustmentPlan {
            splits,
            joins,
            partition_sizes,
        })
    }

    /// Split oversized partitions using a streaming approach.
    ///
    /// 1. Train new centroids by sampling vectors (low memory).
    /// 2. Compute the set of affected partitions (split targets + their neighbors).
    /// 3. Stream raw vectors for affected partitions through the IVF+quantizer
    ///    transform pipeline, writing to temp files via a shuffler.
    ///
    /// Returns `None` when no partition could be split (none had live rows), so
    /// the caller does not pay for a merge that changes nothing.
    async fn split_partitions_streaming(
        &self,
        splits: &[PartitionSplit],
        ivf: &IvfModel,
    ) -> Result<Option<SplitResult>> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before split partition",
            ));
        };

        let (_, element_type) = get_vector_type(dataset.schema(), &self.column)?;
        let (new_centroids, split_partitions) = match element_type {
            DataType::Float16 => {
                self.compute_split_centroids::<Float16Type>(splits, ivf)
                    .await?
            }
            DataType::Float32 => {
                self.compute_split_centroids::<Float32Type>(splits, ivf)
                    .await?
            }
            DataType::Float64 => {
                self.compute_split_centroids::<Float64Type>(splits, ivf)
                    .await?
            }
            DataType::UInt8 => {
                self.compute_split_centroids::<UInt8Type>(splits, ivf)
                    .await?
            }
            dt => {
                return Err(Error::invalid_input(format!(
                    "vectors must be float16, float32, float64 or uint8, but got {:?}",
                    dt
                )));
            }
        };

        if split_partitions.is_empty() {
            return Ok(None);
        }

        // Affected partitions: every partition that received a new centroid plus
        // the `REASSIGN_RANGE` neighbors of each split partition's old centroid,
        // whose rows may now be nearer to a new centroid.
        let mut affected_partitions = HashSet::new();
        let mut neighbors = 0usize;
        for (part_idx, new_partitions) in &split_partitions {
            affected_partitions.extend(new_partitions.iter().copied());
            let c0 = ivf.centroid(*part_idx).ok_or(Error::invalid_input(format!(
                "centroid not found for partition {part_idx}",
            )))?;
            let (neighbor_ids, _) = select_reassign_candidates_impl(
                self.distance_type,
                ivf,
                *part_idx,
                &c0,
                &HashSet::new(),
            )?;
            for id in neighbor_ids.values() {
                if affected_partitions.insert(*id as usize) {
                    neighbors += 1;
                }
            }
        }
        log::info!(
            "split {} partitions into {} partitions; {} neighbor partitions reassigned, {} total affected partitions",
            split_partitions.len(),
            new_partition_ids_len(&split_partitions),
            neighbors,
            affected_partitions.len(),
        );

        // Stream raw vectors for affected partitions through the IVF+quantizer
        // transform, writing to temp files via a second shuffler.
        let (reindexed_row_ids, split_shuffle_reader) = self
            .reshuffle_partitions(&affected_partitions, &new_centroids)
            .await?;

        Ok(Some(SplitResult {
            new_centroids,
            affected_partitions,
            reindexed_row_ids,
            shuffle_reader: split_shuffle_reader.into(),
        }))
    }

    /// Train new centroids for partitions that need splitting.
    ///
    /// Returns the full updated centroids array and, for every partition that was
    /// actually split (partitions without live rows are skipped), the ids of the
    /// partitions its rows now belong to: the original id followed by the appended
    /// ones.
    async fn compute_split_centroids<T: ArrowPrimitiveType>(
        &self,
        splits: &[PartitionSplit],
        ivf: &IvfModel,
    ) -> Result<(FixedSizeListArray, Vec<(usize, Vec<usize>)>)>
    where
        T::Native: Dot + L2 + Normalize,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let centroids = ivf.centroids_array().unwrap();

        // Train split centroids in parallel (low memory: only samples).
        let trained_centroids = stream::iter(splits.iter().copied())
            .map(|split| async move { self.train_split_centroids::<T>(split, ivf).await })
            .buffered(get_num_compute_intensive_cpus())
            .try_collect::<Vec<_>>()
            .await?;

        let mut applied = Vec::new();
        let mut split_partitions = Vec::new();
        let mut next_partition = centroids.len();
        for (split, trained) in splits.iter().zip(trained_centroids) {
            let Some(trained) = trained else {
                continue;
            };
            let appended = next_partition..next_partition + trained.len() - 1;
            next_partition = appended.end;
            let mut partitions = vec![split.partition];
            partitions.extend(appended);
            split_partitions.push((split.partition, partitions));
            applied.push((split.partition, trained));
        }

        if applied.is_empty() {
            return Ok((centroids.clone(), vec![]));
        }

        let new_centroids = apply_centroid_splits(centroids, &applied)?;
        Ok((new_centroids, split_partitions))
    }

    /// Stream raw vectors for the given partitions through the IVF+quantizer
    /// transform, writing to temp files. Returns the rows whose old entries
    /// must leave the unaffected partitions, and a ShuffleReader for the
    /// results.
    async fn reshuffle_partitions(
        &self,
        affected_partitions: &HashSet<usize>,
        new_centroids: &FixedSizeListArray,
    ) -> Result<(Arc<HashSet<u64>>, Box<dyn ShuffleReader>)> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input("dataset not set before reshuffle"));
        };

        // Collect all row IDs for affected partitions, dedup, sort.
        let mut all_row_ids = Vec::new();
        for &part_idx in affected_partitions {
            let mut row_ids = self.partition_row_ids(part_idx).await?;
            all_row_ids.append(&mut row_ids);
        }
        all_row_ids.sort();
        all_row_ids.dedup();
        // Every vector of a reshuffled row is reassigned, and only a
        // multivector row can also have vectors in unaffected partitions.
        let multivector = is_multivector_column(dataset.schema(), &self.column)?;
        let reindexed_row_ids = Arc::new(if multivector {
            all_row_ids.iter().copied().collect()
        } else {
            HashSet::new()
        });

        let (transformer, vector_field) = self.assign_transformer(new_centroids)?;
        let transformer = Arc::new(transformer);
        let (rows_per_fetch, prefetch) = raw_vector_fetch_shape(
            multivector,
            new_centroids.value_length() as usize,
            &vector_field,
            self.store.block_size(),
        );
        let fetched = Self::take_vectors_stream(
            dataset,
            &self.column,
            &all_row_ids,
            rows_per_fetch,
            prefetch,
        )
        .await?;

        // A split can touch most of the index, so the raw vectors are read in
        // batches of `RAW_VECTOR_FETCH_BYTES`, and each batch is sliced across
        // the transform workers instead of admitting one whole batch per
        // worker. The rows held at once are then bounded by the fetch budget,
        // not by the number of affected rows or CPUs.
        let column = self.column.clone();
        let num_workers = get_num_compute_intensive_cpus().max(1);
        let slices = regroup_by_bytes(Box::pin(fetched), RAW_VECTOR_FETCH_BYTES)
            .map(move |batch| -> Result<_> {
                // For multivector, flatten
                let batch = Flatten::new(&column).transform(&batch?)?;
                Ok(stream::iter(
                    slice_evenly(batch, num_workers).map(Ok::<_, Error>),
                ))
            })
            .try_flatten();
        let mut transformed_stream = Box::pin(
            slices
                .map(move |slice| {
                    let transformer = transformer.clone();
                    async move { spawn_cpu(move || transformer.transform(&slice?)).await }
                })
                .buffered(num_workers)
                .peekable(),
        );

        // Peek transformed stream to get schema (includes PART_ID + PQ codes)
        let schema = match transformed_stream.as_mut().peek_mut().await {
            Some(Ok(b)) => b.schema(),
            Some(Err(e)) => return Err(std::mem::replace(e, Error::Stop)),
            None => {
                log::info!("no vectors to reshuffle");
                let empty_reader: Box<dyn ShuffleReader> = Box::new(IvfShufflerReader::new(
                    Arc::new(self.store.clone()),
                    self.temp_dir.clone().join("split_shuffle"),
                    vec![0; new_centroids.len()],
                    0.0,
                ));
                return Ok((Arc::new(HashSet::new()), empty_reader));
            }
        };

        let transformed_stream =
            Box::new(RecordBatchStreamAdapter::new(schema, transformed_stream));

        let split_shuffle_dir = self.temp_dir.clone().join("split_shuffle");
        let shuffler = create_ivf_shuffler(
            split_shuffle_dir,
            new_centroids.len(),
            self.format_version,
            None,
        );
        let shuffle_reader = shuffler.shuffle(transformed_stream).await?;
        Ok((reindexed_row_ids, shuffle_reader))
    }

    /// Sample raw vectors from a partition for kmeans training.
    ///
    /// Samples row IDs first, then only loads `sample_size` vectors from disk.
    async fn sample_partition_raw_vectors(
        &self,
        part_idx: usize,
        sample_size: usize,
    ) -> Result<Option<FixedSizeListArray>> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before sample partition",
            ));
        };

        let mut row_ids = self.partition_row_ids(part_idx).await?;
        if !row_ids.is_sorted() {
            row_ids.sort();
        }
        row_ids.dedup();

        if row_ids.is_empty() {
            return Ok(None);
        }

        // Sample row ids before loading any vectors.
        if row_ids.len() > sample_size {
            let step = row_ids.len() / sample_size;
            row_ids = row_ids
                .iter()
                .copied()
                .step_by(step.max(1))
                .take(sample_size)
                .collect();
        }

        let batches = Self::take_vectors(dataset, &self.column, self.store, &row_ids).await?;
        if batches.is_empty() {
            return Ok(None);
        }
        let batch = arrow::compute::concat_batches(&batches[0].schema(), batches.iter())?;
        let batch = Flatten::new(&self.column).transform(&batch)?;
        let vectors = batch
            .column_by_qualified_name(&self.column)
            .ok_or(Error::invalid_input(format!(
                "vector column {} not found in batch",
                self.column,
            )))?
            .as_fixed_size_list()
            .clone();
        Ok(Some(vectors))
    }

    /// Train the centroids that split one partition `split.ways` ways. Only a
    /// sample of `SPLIT_SAMPLE_RATE` vectors per centroid is read, so this is
    /// cheap enough to run in parallel.
    ///
    /// Returns `None` when the partition has no live rows, and fewer centroids
    /// than requested when it has fewer distinct rows than that.
    async fn train_split_centroids<T: ArrowPrimitiveType>(
        &self,
        split: PartitionSplit,
        ivf: &IvfModel,
    ) -> Result<Option<Vec<ArrayRef>>>
    where
        T::Native: Dot + L2 + Normalize,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let Some(vectors) = self
            .sample_partition_raw_vectors(split.partition, SPLIT_SAMPLE_RATE * split.ways)
            .await?
        else {
            return Ok(None);
        };
        let ways = split.ways.min(vectors.len());
        if ways < 2 {
            return Ok(None);
        }

        let dimension = infer_vector_dim(vectors.data_type())?;
        let (normalized_dist_type, normalized_vectors) = match self.distance_type {
            DistanceType::Cosine => {
                let vectors = normalize_fsl(&vectors)?;
                (DistanceType::L2, vectors)
            }
            _ => (self.distance_type, vectors),
        };
        // Seeded per partition so a rerun trains the same split.
        let params =
            KMeansParams::new(None, 50, 1, normalized_dist_type).with_seed(split.partition as u64);
        let values = normalized_vectors.values().as_primitive::<T>();
        let kmeans = match lance_index::vector::kmeans::train_kmeans::<T>(
            values,
            params.clone(),
            dimension,
            ways,
            SPLIT_SAMPLE_RATE,
        ) {
            Ok(kmeans) => kmeans,
            Err(err) => {
                // Above 256 ways the trainer goes hierarchical, which refuses a
                // sample with fewer distinct rows than pieces rather than return
                // fewer centroids. Flat k-means leaves the surplus centroids
                // empty instead, and those are dropped below, so the partition
                // still splits as far as its distinct rows allow.
                log::info!(
                    "retrying the {ways}-way split of partition {} with flat k-means: {err}",
                    split.partition
                );
                lance_index::vector::kmeans::train_kmeans::<T>(
                    values,
                    params.with_hierarchical_k(1),
                    dimension,
                    ways,
                    SPLIT_SAMPLE_RATE,
                )?
            }
        };

        // The split partition's rows are reassigned among every centroid, so a
        // new centroid only fills a partition if some sampled row is nearer to
        // it than to its siblings and to the old centroids around the partition
        // (the `REASSIGN_RANGE` nearest, the only ones its rows can reach). The
        // others would produce empty partitions: near-duplicate rows collapse
        // onto one centroid, and rows that k-means saw but a neighbor already
        // holds stay there. Keep the centroids that win rows, and leave the
        // partition alone when fewer than two do: it cannot be split by
        // clustering. Same assignment routine as the IVF transformer that
        // places the rows, and an exact tie goes to the old centroid, so the
        // check never keeps a centroid the transformer would leave empty.
        let trained_centroids =
            FixedSizeListArray::try_new_from_values(kmeans.centroids.clone(), dimension as i32)?;
        let (membership, new_dists) = lance_index::vector::kmeans::compute_partitions_arrow_array(
            &trained_centroids,
            &normalized_vectors,
            normalized_dist_type,
        )?;
        let c0 = ivf
            .centroid(split.partition)
            .ok_or(Error::invalid_input("original centroid not found"))?;
        let (_, neighbor_centroids) =
            self.select_reassign_candidates(ivf, split.partition, &c0, &HashSet::new())?;
        let (_, old_dists) = lance_index::vector::kmeans::compute_partitions_arrow_array(
            &neighbor_centroids,
            &normalized_vectors,
            normalized_dist_type,
        )?;
        let mut attracts_rows = vec![false; ways];
        for ((cluster, new_dist), old_dist) in membership.into_iter().zip(new_dists).zip(old_dists)
        {
            let (Some(cluster), Some(new_dist)) = (cluster, new_dist) else {
                continue;
            };
            if old_dist.is_none_or(|old_dist| new_dist < old_dist) {
                attracts_rows[cluster as usize] = true;
            }
        }
        let centroids: Vec<ArrayRef> = (0..ways)
            .filter(|&i| attracts_rows[i])
            .map(|i| kmeans.centroids.slice(i * dimension, dimension))
            .collect();
        if centroids.len() < 2 {
            log::warn!(
                "partition {} is oversized but its sampled rows are too alike to split; leaving it as is",
                split.partition
            );
            return Ok(None);
        }
        Ok(Some(centroids))
    }

    /// Join undersized partitions away in one pass. Every logical row with an
    /// entry in a joined partition is reindexed once: its old entries leave
    /// every partition through `reindexed_row_ids`, and all of its vectors are
    /// placed anew in their nearest surviving partition with room below
    /// `split_threshold`, the `REASSIGN_RANGE` nearest neighbors of the old
    /// centroid first. Room is counted on the survivors' sizes after those
    /// entries are gone, so the bound holds wherever a multivector row's
    /// vectors were. The reindexed rows are quantized for their chosen
    /// partition (old numbering) and streamed to `join_shuffle_reader` chunk by
    /// chunk, so memory does not grow with the number of joined partitions or
    /// with the vectors a reindexed row has elsewhere.
    async fn join_partitions(
        &self,
        partitions: &[usize],
        ivf: &IvfModel,
        partition_sizes: &[usize],
        split_threshold: usize,
    ) -> Result<JoinResult> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before joining partitions",
            ));
        };

        // The rows to reindex, each under the first joined partition holding it.
        let mut reindexed_row_ids = HashSet::new();
        let mut rows_per_partition = Vec::with_capacity(partitions.len());
        for &partition in partitions {
            let mut row_ids = self.partition_row_ids(partition).await?;
            row_ids.sort_unstable();
            row_ids.dedup();
            row_ids.retain(|row_id| reindexed_row_ids.insert(*row_id));
            rows_per_partition.push(row_ids);
        }
        let reindexed_row_ids = Arc::new(reindexed_row_ids);

        let removed: HashSet<usize> = partitions.iter().copied().collect();
        let kept_partitions: Vec<usize> = (0..ivf.num_partitions())
            .filter(|partition| !removed.contains(partition))
            .collect();
        let centroids = ivf
            .centroids_array()
            .ok_or_else(|| Error::invalid_input("IVF model has no centroids"))?;
        let kept_ids = UInt32Array::from_iter_values(
            kept_partitions.iter().map(|&partition| partition as u32),
        );
        let new_centroids = arrow::compute::take(centroids, &kept_ids, None)?
            .as_fixed_size_list()
            .clone();

        // Rows each survivor can still take below the split threshold once the
        // reindexed rows' entries are gone. Only a multivector row has entries
        // outside the joined partitions, so only then are the survivors read.
        let multivector = is_multivector_column(dataset.schema(), &self.column)?;
        let mut room = vec![0usize; ivf.num_partitions()];
        for &partition in &kept_partitions {
            let mut load = partition_sizes[partition];
            if multivector {
                load -= self
                    .partition_row_ids(partition)
                    .await?
                    .iter()
                    .filter(|row_id| reindexed_row_ids.contains(row_id))
                    .count();
            }
            room[partition] = split_threshold.saturating_sub(load);
        }

        let (_, element_type) = get_vector_type(dataset.schema(), &self.column)?;
        let join_shuffle_reader = match element_type {
            DataType::Float16 => {
                self.join_partitions_impl::<Float16Type>(
                    partitions,
                    &rows_per_partition,
                    ivf,
                    &removed,
                    &mut room,
                    multivector,
                )
                .await?
            }
            DataType::Float32 => {
                self.join_partitions_impl::<Float32Type>(
                    partitions,
                    &rows_per_partition,
                    ivf,
                    &removed,
                    &mut room,
                    multivector,
                )
                .await?
            }
            DataType::Float64 => {
                self.join_partitions_impl::<Float64Type>(
                    partitions,
                    &rows_per_partition,
                    ivf,
                    &removed,
                    &mut room,
                    multivector,
                )
                .await?
            }
            DataType::UInt8 => {
                self.join_partitions_impl::<UInt8Type>(
                    partitions,
                    &rows_per_partition,
                    ivf,
                    &removed,
                    &mut room,
                    multivector,
                )
                .await?
            }
            dt => {
                return Err(Error::invalid_input(format!(
                    "vectors must be float16, float32, float64 or uint8, but got {:?}",
                    dt
                )));
            }
        };
        Ok(JoinResult {
            new_centroids,
            kept_partitions,
            reindexed_row_ids,
            join_shuffle_reader,
        })
    }

    /// Route and quantize the rows of each joined partition chunk by chunk,
    /// writing them through a shuffler keyed by old partition id. A single
    /// vector row is routed within its partition's window; every vector of a
    /// multivector row gets its own, since it may lie far from the joined
    /// partition the row was found under.
    async fn join_partitions_impl<T: ArrowPrimitiveType>(
        &self,
        partitions: &[usize],
        rows_per_partition: &[Vec<u64>],
        ivf: &IvfModel,
        removed: &HashSet<usize>,
        room: &mut [usize],
        multivector: bool,
    ) -> Result<Arc<dyn ShuffleReader>>
    where
        T::Native: Dot + L2 + Normalize,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before joining partitions",
            ));
        };
        let old_centroids = ivf
            .centroids_array()
            .ok_or_else(|| Error::invalid_input("IVF model has no centroids"))?;
        let (transformer, vector_field) = self.assign_transformer(old_centroids)?;

        let num_partitions = ivf.num_partitions();
        let shuffle_dir = self.temp_dir.clone().join("join_shuffle");
        let shuffler = create_ivf_shuffler(
            shuffle_dir.clone(),
            num_partitions,
            self.format_version,
            None,
        );
        let store = Arc::new(self.store.clone());
        let (mut sender, mut receiver) = futures::channel::mpsc::channel::<RecordBatch>(2);
        let shuffle = async move {
            let Some(first) = receiver.next().await else {
                let empty: Box<dyn ShuffleReader> = Box::new(IvfShufflerReader::new(
                    store,
                    shuffle_dir,
                    vec![0; num_partitions],
                    0.0,
                ));
                return Ok(empty);
            };
            let schema = first.schema();
            let batches = stream::iter(std::iter::once(Ok(first))).chain(receiver.map(Ok));
            shuffler
                .shuffle(Box::new(RecordBatchStreamAdapter::new(schema, batches)))
                .await
        };
        let (rows_per_fetch, prefetch) = raw_vector_fetch_shape(
            multivector,
            ivf.dimension(),
            &vector_field,
            self.store.block_size(),
        );
        let route = async move {
            for (&part_idx, row_ids) in partitions.iter().zip(rows_per_partition) {
                if row_ids.is_empty() {
                    continue;
                }
                let c0 = ivf
                    .centroid(part_idx)
                    .ok_or(Error::invalid_input("original centroid not found"))?;
                let partition_window =
                    self.select_reassign_candidates(ivf, part_idx, &c0, removed)?;
                let mut overflowed = 0usize;
                let fetched = Self::take_vectors_stream(
                    dataset,
                    &self.column,
                    row_ids,
                    rows_per_fetch,
                    prefetch,
                )
                .await?;
                let mut chunks = Box::pin(regroup_by_bytes(fetched, RAW_VECTOR_FETCH_BYTES));
                while let Some(chunk) = chunks.try_next().await? {
                    let (row_ids, vectors) = self.flatten_raw_vectors(&chunk)?;
                    for start in (0..row_ids.len()).step_by(JOIN_VECTORS_PER_BATCH) {
                        let end = (start + JOIN_VECTORS_PER_BATCH).min(row_ids.len());
                        let mut assign_ops: BTreeMap<u32, Vec<AssignOp>> = BTreeMap::new();
                        for i in start..end {
                            let vector = vectors.value(i);
                            let vector_window;
                            let (window_ids, window_centroids) = if multivector {
                                vector_window =
                                    window_for_vector(self.distance_type, ivf, &vector, removed)?;
                                &vector_window
                            } else {
                                &partition_window
                            };
                            let (target, had_room) = choose_join_destination(
                                self.distance_type,
                                vector.as_primitive::<T>(),
                                window_ids,
                                window_centroids,
                                ivf,
                                removed,
                                room,
                            )?;
                            if had_room {
                                room[target as usize] -= 1;
                            } else {
                                overflowed += 1;
                            }
                            assign_ops
                                .entry(target)
                                .or_default()
                                .push(AssignOp::Add((row_ids.value(i), vector)));
                        }
                        for (target, ops) in assign_ops {
                            let batch = Self::build_assign_batch::<T>(
                                &transformer,
                                &vector_field,
                                target,
                                &ops,
                            )?;
                            sender.send(batch).await.map_err(|_| {
                                Error::internal("the join shuffler stopped taking batches")
                            })?;
                        }
                    }
                }
                if overflowed > 0 {
                    log::warn!(
                        "{overflowed} rows of joined partition {part_idx} found no partition below the split threshold and went to the nearest full one"
                    );
                }
            }
            drop(sender);
            Ok(())
        };
        let (reader, ()) = futures::try_join!(shuffle, route)?;
        Ok(reader.into())
    }

    /// The IVF + quantizer transform that turns reassigned rows into index rows
    /// of `centroids`, with the vector field its input batches use.
    fn assign_transformer(
        &self,
        centroids: &FixedSizeListArray,
    ) -> Result<(IvfTransformer, Field)> {
        let Some(dataset) = self.dataset.as_ref() else {
            return Err(Error::invalid_input(
                "dataset not set before building assign batch",
            ));
        };
        let Some(quantizer) = self.quantizer.clone() else {
            return Err(Error::invalid_input(
                "quantizer not set before building assign batch",
            ));
        };

        let Some(vector_field) =
            dataset
                .schema()
                .field(&self.column)
                .map(|f| match f.data_type() {
                    DataType::List(inner) | DataType::LargeList(inner) => {
                        Field::new(self.column.as_str(), inner.data_type().clone(), true)
                    }
                    _ => f.into(),
                })
        else {
            return Err(Error::invalid_input(
                "vector field not found in dataset schema",
            ));
        };

        let transformer = lance_index::vector::ivf::new_ivf_transformer_with_quantizer(
            centroids.clone(),
            self.distance_type,
            vector_field.name().as_str(),
            quantizer,
            None,
        )?;
        Ok((transformer, vector_field))
    }

    /// Quantize `ops`, all bound for partition `part_id` of the transformer's
    /// centroids, into one index batch.
    fn build_assign_batch<T: ArrowPrimitiveType>(
        transformer: &IvfTransformer,
        vector_field: &Field,
        part_id: u32,
        ops: &[AssignOp],
    ) -> Result<RecordBatch> {
        let dimension = infer_vector_dim(vector_field.data_type())?;
        let num_rows = ops.len();

        // build the input batch with schema | row_id | vector | part_id |
        let mut row_ids_builder = UInt64Builder::with_capacity(num_rows);
        let mut vector_builder = PrimitiveBuilder::<T>::with_capacity(num_rows * dimension);
        for AssignOp::Add((row_id, vector)) in ops {
            row_ids_builder.append_value(*row_id);
            vector_builder.append_array(vector.as_primitive::<T>());
        }
        let row_ids = row_ids_builder.finish();
        let vector =
            FixedSizeListArray::try_new_from_values(vector_builder.finish(), dimension as i32)?;
        let part_ids = UInt32Array::from(vec![part_id; num_rows]);
        let schema = arrow_schema::Schema::new(vec![
            ROW_ID_FIELD.clone(),
            vector_field.clone(),
            PART_ID_FIELD.clone(),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(row_ids), Arc::new(vector), Arc::new(part_ids)],
        )?;
        transformer.transform(&batch)
    }

    async fn partition_row_ids(&self, part_idx: usize) -> Result<Vec<u64>> {
        // existing part: read from the existing indices
        let mut row_ids = Vec::new();
        for source in self.existing_indices.iter() {
            let index = &source.index;
            if part_idx >= index.ivf_model().num_partitions() {
                // there was a bug that may cause delta indices have different number of partitions,
                // it's safe to skip loading the extra partition, and split/join the existing partitions,
                // split/join would merge all delta indices into one so it would fix the issue
                // see https://github.com/lance-format/lance/issues/5312
                log::warn!(
                    "partition index is {} but the number of partitions is {}, skip loading it",
                    part_idx,
                    index.ivf_model().num_partitions()
                );
                continue;
            }
            let mut reader = index
                .partition_reader(part_idx, false, &NoOpMetricsCollector)
                .await?;
            let old_data_filter = source.old_data_filter().await?;
            while let Some(batch) = reader.try_next().await? {
                let batch_row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
                match old_data_filter {
                    // Rows the segment may no longer contribute must not be reassigned
                    // to a partition; their live copy comes from another source.
                    Some(filter) => row_ids.extend(
                        batch_row_ids
                            .values()
                            .iter()
                            .zip(filter.filter_row_ids(batch_row_ids).values().iter())
                            .filter_map(|(row_id, keep)| keep.then_some(row_id)),
                    ),
                    None => row_ids.extend(batch_row_ids.values()),
                }
            }
        }

        // incremental part: read from the shuffler reader
        if let Some(reader) = self.shuffle_reader.as_ref() {
            // TODO: don't read vectors here, just read row ids
            if let Some(mut reader) = reader.read_partition(part_idx).await? {
                while let Some(batch) = reader.try_next().await? {
                    row_ids.extend(batch[ROW_ID].as_primitive::<UInt64Type>().values());
                }
            }
        }
        Ok(row_ids)
    }

    // returns the closest REASSIGN_RANGE partitions (indices and centroids) from c0
    fn select_reassign_candidates(
        &self,
        ivf: &IvfModel,
        part_idx: usize,
        c0: &ArrayRef,
        excluded: &HashSet<usize>,
    ) -> Result<(UInt32Array, FixedSizeListArray)> {
        select_reassign_candidates_impl(self.distance_type, ivf, part_idx, c0, excluded)
    }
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

/// Regroup `batches` so that each yielded batch holds up to `budget` bytes of
/// decoded rows; a single batch larger than that passes through alone. This
/// bounds the working set of a consumer that expands every row it holds.
fn regroup_by_bytes<S>(batches: S, budget: usize) -> impl Stream<Item = Result<RecordBatch>>
where
    S: Stream<Item = Result<RecordBatch>> + Unpin,
{
    stream::try_unfold(
        (batches, Vec::<RecordBatch>::new(), 0usize),
        move |(mut batches, mut pending, mut pending_bytes)| async move {
            loop {
                let Some(batch) = batches.try_next().await? else {
                    if pending.is_empty() {
                        return Ok(None);
                    }
                    let grouped = arrow::compute::concat_batches(&pending[0].schema(), &pending)?;
                    return Ok(Some((grouped, (batches, Vec::new(), 0))));
                };
                let bytes = batch.get_array_memory_size();
                if !pending.is_empty() && pending_bytes + bytes > budget {
                    let grouped = arrow::compute::concat_batches(&pending[0].schema(), &pending)?;
                    return Ok(Some((grouped, (batches, vec![batch], bytes))));
                }
                pending.push(batch);
                pending_bytes += bytes;
            }
        },
    )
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
/// multivector row does not, so those are fetched one at a time and regrouped
/// by measured size.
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

/// What one optimize pass does to the partitions, from the sizes it saw.
struct PartitionAdjustmentPlan {
    splits: Vec<PartitionSplit>,
    joins: Vec<usize>,
    partition_sizes: Vec<usize>,
}

struct JoinResult {
    new_centroids: FixedSizeListArray,
    /// Old ids of the partitions that survive, in output order.
    kept_partitions: Vec<usize>,
    /// Logical rows the join reindexed; their old entries leave every partition.
    reindexed_row_ids: Arc<HashSet<u64>>,
    /// The reindexed rows, quantized, keyed by old partition id.
    join_shuffle_reader: Arc<dyn ShuffleReader>,
}

struct SplitResult {
    new_centroids: FixedSizeListArray,
    affected_partitions: HashSet<usize>,
    /// For a multivector column, every row found in the affected partitions;
    /// their entries leave the unaffected partitions. Empty otherwise.
    reindexed_row_ids: Arc<HashSet<u64>>,
    shuffle_reader: Arc<dyn ShuffleReader>,
}

#[derive(Debug, Clone)]
enum AssignOp {
    Add((u64, ArrayRef)),
}

enum PartitionAdjustment {
    /// Split partitions. Carries the set of all affected partitions (split
    /// targets, the partitions appended for them and their neighbors) and a
    /// shuffle reader with re-quantized data. Every entry of a row in
    /// `reindexed_row_ids` is dropped from the unaffected partitions before
    /// the reader's entries are added.
    Split {
        affected_partitions: HashSet<usize>,
        reindexed_row_ids: Arc<HashSet<u64>>,
        split_shuffle_reader: Arc<dyn ShuffleReader>,
    },
    /// Join partitions away; `kept_partitions[i]` is the old id of output
    /// partition `i`. Every entry of a row in `reindexed_row_ids` is dropped
    /// from the existing partitions, and the rows' new entries come from
    /// `join_shuffle_reader`, keyed by old partition id.
    Join {
        kept_partitions: Vec<usize>,
        reindexed_row_ids: Arc<HashSet<u64>>,
        join_shuffle_reader: Arc<dyn ShuffleReader>,
    },
}

impl std::fmt::Debug for PartitionAdjustment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Split {
                affected_partitions,
                reindexed_row_ids,
                ..
            } => f
                .debug_struct("Split")
                .field("affected_partitions", affected_partitions)
                .field("reindexed_rows", &reindexed_row_ids.len())
                .finish(),
            Self::Join {
                kept_partitions,
                reindexed_row_ids,
                ..
            } => f
                .debug_struct("Join")
                .field("kept_partitions", &kept_partitions.len())
                .field("reindexed_rows", &reindexed_row_ids.len())
                .finish(),
        }
    }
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
    use arrow_array::{Array, Float32Array, NullArray};
    use lance_core::utils::tokio::{limit_compute_concurrency, with_compute_concurrency};
    use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
    use lance_index::vector::v3::shuffler::{
        ShufflePartition, ShufflePartitionWindow, ShufflePartitionWindowPlan,
    };
    use tokio::sync::Notify;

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
                builder.shuffle_data_input(Some(RecordBatchStreamAdapter::new(
                    rows.schema(),
                    stream::iter([Ok(rows.slice(3, 1))]),
                )));
                [vec![], vec![row_ids.value(3)], vec![]]
            }
            FreshInput::NoRows => {
                builder
                    .shuffle_data_input(None::<crate::dataset::scanner::DatasetRecordBatchStream>);
                Default::default()
            }
            FreshInput::TrainOnly => {
                builder.with_train_only(true);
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
                assert!(
                    !dataset
                        .table_state
                        .object_store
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
            dataset.table_state.object_store.clone(),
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
        assert_eq!(
            summary.coarse_quantizer_fingerprint,
            Some(
                CoarseQuantizerFingerprint::from_model(index.ivf_model(), DistanceType::L2)
                    .unwrap()
            )
        );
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
        assert_eq!(
            summary.coarse_quantizer_fingerprint,
            Some(
                CoarseQuantizerFingerprint::from_model(
                    builder.ivf.as_ref().unwrap(),
                    DistanceType::L2,
                )
                .unwrap()
            )
        );
        Ok(())
    }

    struct SingleBatchReader {
        batch: RecordBatch,
        partition_id: usize,
    }

    #[async_trait::async_trait]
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

    struct WindowedBatchReader {
        batches: Vec<RecordBatch>,
        windows_read: Arc<AtomicUsize>,
        first_window_gate: Option<Arc<Notify>>,
    }

    #[async_trait::async_trait]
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
                if let Some(gate) = &self.first_window_gate {
                    gate.notified().await;
                } else {
                    tokio::time::timeout(std::time::Duration::from_secs(1), async {
                        while self.windows_read.load(Ordering::Relaxed) < 2 {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .map_err(|_| Error::internal("second partition window was not admitted"))?;
                }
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
        let reader = Arc::new(WindowedBatchReader {
            batches: (0..num_partitions).map(flat_partition_batch).collect(),
            windows_read: windows_read.clone(),
            first_window_gate: None,
        });
        let mut build_stream = build_fresh_partitions_windowed(
            reader,
            num_partitions,
            IvfIndexBuilder::<FlatIndex, FlatQuantizer>::build_partition_fn(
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
            },
        )
        .unwrap();

        let mut ordered_results = OrderedPartitionResults::new(num_partitions);
        let mut merged_partition_ids = Vec::with_capacity(num_partitions);
        while let Some(result) = build_stream.try_next().await.unwrap() {
            ordered_results
                .push(result.value.partition_id, result)
                .unwrap();
            while let Some((partition_id, result)) = ordered_results.pop_next() {
                assert!(result.value.built.is_some());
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
            first_window_gate: Some(first_window_gate.clone()),
        });
        let build_partition = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::build_partition_fn(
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
                },
            )
            .unwrap();

            // The byte budget admits every window. Only the compute-stage limit
            // prevents another read while the first window is pending.
            assert!(futures::poll!(build_stream.try_next()).is_pending());
            assert_eq!(windows_read.load(Ordering::Relaxed), 1);
            assert!(futures::poll!(build_stream.try_next()).is_pending());
            assert_eq!(windows_read.load(Ordering::Relaxed), 1);
            first_window_gate.notify_one();

            let mut built_partition_ids = Vec::with_capacity(num_partitions);
            while let Some(result) = build_stream.try_next().await.unwrap() {
                let built = result.value.built.as_ref().unwrap();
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
    // Nothing changed: the old graph is reused as is.
    #[case::unchanged(0..500, 0..500)]
    // Most old rows moved out: rebuilt.
    #[case::mostly_moved(400..600, 0..500)]
    // No old row survives: rebuilt from the new rows alone.
    #[case::no_old_row_left(500..600, 0..500)]
    fn test_merge_partition_graphs(
        #[case] final_rows: std::ops::Range<u64>,
        #[case] old_rows: std::ops::Range<u64>,
    ) {
        use lance_index::vector::hnsw::builder::HnswBuildParams;

        type Builder = IvfIndexBuilder<HNSW, FlatQuantizer>;
        let all = random_vectors(0, 600, 0.0, 7);
        let params = HnswBuildParams::default().num_edges(12).ef_construction(40);
        let build = |rows: std::ops::Range<u64>| {
            Builder::build_index(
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
        let old_graphs = vec![OldPartitionGraph {
            row_ids: old_storage.row_ids().copied().map(Some).collect(),
            graph: old_graph.to_batch().unwrap(),
        }];

        let (storage, graph) = Builder::merge_partition_graphs(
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

    /// Multivector rows start with subvector A in partition 0 and B in the
    /// partition that splits. The split reshuffles those rows, so A leaves
    /// partition 0 and B enters it under the same row id. Partition 0 is not
    /// affected by the split, and each old row id has one node there, so only
    /// dropping the reindexed rows' old nodes keeps A's edges off B. Every
    /// split sample lands on a bulk row, so the new centroids come from the
    /// bulk rows and the exchange happens.
    #[tokio::test]
    async fn optimize_split_reindexes_exchanged_multivector_subvectors() {
        const EXCHANGED: usize = 300;
        const BULK_PER_AXIS: usize = 1150;
        const ROWS: usize = EXCHANGED + 5 * BULK_PER_AXIS;
        const TARGET: usize = 1500;
        const STEP: usize = 3;
        use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
        use crate::index::{DatasetIndexExt, vector::VectorIndexParams};
        use lance_index::vector::hnsw::builder::{HnswBuildParams, HnswQueryParams};
        use rand::{Rng, SeedableRng};
        fn vector(x: f32, axis: Option<usize>) -> [f32; 8] {
            let mut v = [0.0; 8];
            v[0] = x;
            v[7] = 100.0;
            if let Some(axis) = axis {
                v[axis] = 10.0;
            }
            v
        }
        fn batch(rows: &[Vec<[f32; 8]>]) -> RecordBatch {
            let values: Vec<f32> = rows.iter().flatten().flatten().copied().collect();
            let vectors =
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), 8).unwrap();
            let list = arrow_array::ListArray::new(
                Arc::new(Field::new("item", vectors.data_type().clone(), true)),
                arrow::buffer::OffsetBuffer::from_lengths(rows.iter().map(|row| row.len())),
                Arc::new(vectors),
                None,
            );
            let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "vec",
                list.data_type().clone(),
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(list)]).unwrap()
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut rows = Vec::new();
        for _ in 0..EXCHANGED {
            let mut a = vector(4.5, Some(1));
            let mut b = vector(6.0, None);
            for d in 0..6 {
                a[d] += rng.random_range(-0.4..0.4);
                b[d] += rng.random_range(-0.4..0.4);
            }
            rows.push(vec![a, b]);
        }
        for axis in 1..=5 {
            for _ in 0..BULK_PER_AXIS {
                rows.push(vec![vector(10.0, Some(axis))]);
            }
        }
        let mut exchange = rows
            .drain(..EXCHANGED)
            .collect::<std::collections::VecDeque<_>>();
        let mut bulk = rows.into_iter();
        let mut rows = Vec::with_capacity(ROWS);
        for position in 0..ROWS {
            // The split samples every 4th row id of the partition.
            if position % 4 != 0 && !exchange.is_empty() {
                rows.push(exchange.pop_front().unwrap());
            } else {
                rows.push(bulk.next().unwrap());
            }
        }
        let initial = batch(&rows);
        let reader =
            arrow_array::RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema());
        let mut dataset = crate::Dataset::write(reader, "memory://", None)
            .await
            .unwrap();
        let mut centers = vec![vector(0.0, None)];
        for i in 0..64 {
            let mut c = vector(10.0, None);
            c[6] = 9.0;
            c[5] = i as f32 * 0.001;
            centers.push(c);
        }
        centers.insert(2, vector(10.0, None));
        let values: Vec<f32> = centers.iter().flatten().copied().collect();
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 8).unwrap();
        let centroids = normalize_fsl(&centroids).unwrap();
        let mut ivf = IvfBuildParams::try_with_centroids(66, Arc::new(centroids)).unwrap();
        ivf.target_partition_size = Some(TARGET);
        let params = HnswBuildParams::default().num_edges(12).ef_construction(40);
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".into()),
                &VectorIndexParams::ivf_hnsw(DistanceType::Cosine, ivf, params.clone()),
                false,
            )
            .await
            .unwrap();
        let old = open_single_segment(&dataset).await;
        assert_eq!(old.partition_size(0), EXCHANGED);
        let append = batch(
            &(0..EXCHANGED)
                .map(|i| vec![vector(10.0, Some(1 + i % 5))])
                .collect::<Vec<_>>(),
        );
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
        assert!(optimized.ivf_model().num_partitions() > 66);
        let optimized = optimized
            .as_any()
            .downcast_ref::<IVFIndex<HNSW, FlatQuantizer>>()
            .unwrap();
        let storage = optimized.load_partition_storage(0, None).await.unwrap();
        assert_eq!(
            storage.len(),
            EXCHANGED,
            "partition 0 should receive B in place of A; new centroids {:?}",
            (0..optimized.ivf_model().num_partitions())
                .filter(|p| *p == 2 || *p >= 66)
                .map(|p| optimized.ivf_model().centroid(p).unwrap())
                .collect::<Vec<_>>()
        );
        assert!(
            storage
                .vector(0)
                .as_primitive::<Float32Type>()
                .value(1)
                .abs()
                < 0.01
        );
        let graph =
            HNSW::load(optimized.read_sub_index_batch(0, None, None).await.unwrap()).unwrap();
        let rebuilt = HNSW::index_vectors(&storage, params).unwrap();
        let query_params = HnswQueryParams {
            ef: 10,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let count = |graph: &HNSW| {
            (0..storage.len())
                .step_by(STEP)
                .filter(|id| {
                    let query = storage.vector(*id as u32);
                    let (nearest, _) = graph
                        .search_basic(query, 1, &query_params, None, &storage)
                        .unwrap();
                    storage.row_id(nearest[0].id) == storage.row_id(*id as u32)
                })
                .count()
        };
        let queries = storage.len().div_ceil(STEP);
        let hits = count(&graph);
        let rebuilt_hits = count(&rebuilt);
        assert!(
            hits * 10 >= queries * 8,
            "self-recall {hits}/{queries}, rebuilt {rebuilt_hits}/{queries}"
        );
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
        // Partition 2 holds 100 rows, under the 125-row join threshold.
        let dataset = hnsw_dataset(
            uri,
            &[(0, 1200, 0.0), (1200, 600, 100.0), (1800, 100, -100.0)],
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
            existing.push(ExistingIndex::unfiltered(index));
        }
        // Partition 0 holds ids 0..1000 and the delta's 1600..1800; one node in
        // five lost its row.
        let graphs = IvfIndexBuilder::<HNSW, FlatQuantizer>::load_partition_graphs(0, &existing)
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
        // 385 single-vector rows at C0 plus five rows holding one vector at C0
        // and one at CF leave partition 0 just under the split threshold of
        // 400; every other partition gets 30 rows, over the join floor of 25.
        const C0_SINGLE_ROWS: usize = 385;
        const MULTIVECTOR_ROWS: usize = 5;
        const OTHER_PARTITION_ROWS: usize = 30;
        const APPENDED_ROWS: usize = 20;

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

    #[tokio::test]
    async fn regroup_by_bytes_bounds_each_batch_to_the_budget() {
        let one_row = |value: f32| {
            let vectors =
                FixedSizeListArray::try_new_from_values(Float32Array::from(vec![value; 4]), 4)
                    .unwrap();
            let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "vec",
                vectors.data_type().clone(),
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(vectors)]).unwrap()
        };
        let rows: Vec<RecordBatch> = (0..5).map(|i| one_row(i as f32)).collect();
        let row_bytes = rows[0].get_array_memory_size();
        // Two rows fit the budget, a third would not.
        let grouped: Vec<RecordBatch> = regroup_by_bytes(
            stream::iter(rows.clone().into_iter().map(Ok)),
            2 * row_bytes,
        )
        .try_collect()
        .await
        .unwrap();
        assert_eq!(
            grouped.iter().map(|b| b.num_rows()).collect::<Vec<_>>(),
            vec![2, 2, 1]
        );
        // A single row over the budget still comes through, on its own.
        let grouped: Vec<RecordBatch> =
            regroup_by_bytes(stream::iter(rows.into_iter().map(Ok)), row_bytes / 2)
                .try_collect()
                .await
                .unwrap();
        assert_eq!(grouped.len(), 5);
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
        let store = ObjectStore::local();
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
        };
        let stream: BuildStream = stream::iter(0..num_partitions)
            .map(move |partition_id| async move {
                spawn_cpu(move || -> Result<_> {
                    let start = std::time::Instant::now();
                    while start.elapsed() < std::time::Duration::from_millis(build_ms) {
                        std::hint::spin_loop();
                    }
                    Ok(Budgeted::untracked(PartitionBuildResult {
                        partition_id,
                        built: Some(synthetic_partition(partition_id, rows, code_width)),
                    }))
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
}
