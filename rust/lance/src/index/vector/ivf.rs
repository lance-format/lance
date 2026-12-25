// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! IVF - Inverted File index.

use super::builder::pipeline::{
    BuildInput, BuildOptions, VectorInput, build_ivf_index, prepare_ivf_model, refresh_merge_input,
};
use super::details::target_partition_size_from_details;
use super::{
    LogicalIvfView, VectorIndexParams, build_vector_index, derive_hnsw_params,
    pq::{PQIndex, build_pq_model},
    utils::{
        copy_valid_fsl_rows, field_path_is_nullable, filter_finite_training_data,
        get_column_from_batch, maybe_sample_ivf_training_data, sample_unseen_training_data,
    },
};
use super::{
    builder::{ExistingIndex, IvfIndexBuilder, index_type_string},
    utils::PartitionLoadLock,
};
use crate::dataset::index::dataset_format_version;
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::open_index_file;
use crate::index::vector::utils::{get_vector_dim, get_vector_type};
use crate::{
    dataset::Dataset,
    index::{
        prefilter::PreFilter,
        vector::ivf::io::{write_pq_partition_payload, write_pq_partitions},
    },
};
use crate::{dataset::builder::DatasetBuilder, index::vector::IndexFileVersion};
use arrow::array::ArrayData;
use arrow::compute::concat_batches;
use arrow::datatypes::UInt8Type;
use arrow_arith::numeric::sub;
use arrow_array::Float32Array;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, PrimitiveArray, RecordBatch, UInt32Array,
    cast::AsArray,
    types::{ArrowPrimitiveType, Float16Type, Float32Type, Float64Type},
};
use arrow_buffer::MutableBuffer;
use arrow_schema::DataType;
use datafusion::execution::SendableRecordBatchStream;
use futures::TryFutureExt;
use futures::{
    Stream, TryStreamExt,
    stream::{self, StreamExt},
};
use lance_arrow::*;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{
    Error, Result,
    cache::{CacheKeySchema, KeyBuilder, LanceCache, UnsizedCacheKey, WeakLanceCache},
    utils::tracing::{IO_TYPE_LOAD_VECTOR_PART, TRACE_IO_EVENTS},
};
use lance_derive::async_trait;
use lance_encoding::decoder::FilterExpression;
use lance_file::{
    format::MAGIC,
    reader::{FileReader as V2Reader, FileReaderOptions as V2ReaderOptions},
    versions as file_versions,
    writer::{FileWriter as V2Writer, FileWriterOptions as V2WriterOptions},
};
use lance_index::metrics::MetricsCollector;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::prefilter::NoFilter;
use lance_index::scalar::RowAddrTranslator;
use lance_index::vector::DISTANCE_TYPE_KEY;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::storage::{
    RABIT_METADATA_KEY, RabitQuantizationMetadata, RabitQuantizationStorage,
};
use lance_index::vector::flat::index::{FlatBinQuantizer, FlatIndex, FlatMetadata, FlatQuantizer};
use lance_index::vector::flat::storage::{FLAT_COLUMN, FlatBinStorage, FlatFloatStorage};
use lance_index::vector::hnsw::HnswMetadata;
use lance_index::vector::hnsw::builder::HNSW_METADATA_KEY;
use lance_index::vector::ivf::storage::IVF_METADATA_KEY;
use lance_index::vector::ivf::storage::IvfModel;
use lance_index::vector::kmeans::{KMeans, KMeansParams};
use lance_index::vector::pq::storage::{
    PQ_METADATA_KEY, ProductQuantizationMetadata, ProductQuantizationStorage, transpose,
};
use lance_index::vector::quantizer::{QuantizationType, QuantizerMetadata as _};
use lance_index::vector::storage::{STORAGE_METADATA_KEY, VectorStore};
use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
use lance_index::vector::v3::subindex::{IvfSubIndex, SubIndexType};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, Index, IndexMetadata,
    IndexType,
    optimize::OptimizeOptions,
    pb,
    vector::{
        Query, VectorIndex,
        hnsw::{HNSW, HNSWIndex, builder::HnswBuildParams},
        ivf::{
            IvfBuildParams,
            builder::load_precomputed_partitions,
            shuffler::shuffle_dataset,
            storage::{IVF_VECTOR_NORM_STATS_KEY, VectorNormStats, reconcile_vector_norm_stats},
        },
        pq::{PQBuildParams, ProductQuantizer},
        quantizer::{Quantization, Quantizer, QuantizerStorage},
        sq::{
            ScalarQuantizer,
            storage::{SQ_METADATA_KEY, ScalarQuantizationMetadata, ScalarQuantizationStorage},
        },
    },
};
#[cfg(test)]
use lance_index::{MAX_PARTITION_SIZE_FACTOR, MIN_PARTITION_SIZE_PERCENT};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::utils::CachedFileSize;
use lance_io::{
    ReadBatchParams,
    local::to_local_path,
    storage::Storage,
    stream::RecordBatchStream,
    traits::{Reader, WriteExt, Writer},
};
use lance_linalg::distance::l2::F32L2Kernel;
use lance_linalg::distance::{DistanceType, Dot, L2, MetricType};
use lance_linalg::{distance::Normalize, kernels::normalize_fsl_owned};
use lance_select::RowAddrTreeMap;
use lance_table::format::{IndexFile, IndexMetadata as TableIndexMetadata};
use log::{info, warn};
use num_traits::{AsPrimitive, Float, FromPrimitive};
use prost::Message;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use roaring::{RoaringBitmap, RoaringTreemap};
use std::{
    any::Any,
    collections::{HashMap, HashSet},
    future::Future,
    ops::Range,
    pin::Pin,
    sync::{Arc, OnceLock},
};
use tokio::sync::{Mutex, mpsc};
use tracing::instrument;
use uuid::Uuid;

pub mod builder;
pub(crate) mod compaction_model;
pub(crate) mod compatibility;
mod coreset_algo;
pub(crate) mod descriptor;
pub mod io;
mod partition_serde;
mod retention;
pub(crate) use retention::{
    PlanningModelByteBudget, QuantizerFingerprint, SteadyStateRebalanceAccumulator,
    VectorQuerySummary, VectorSegmentModelRef, quantizer_dimension,
    validate_vector_query_summary_against_first, vector_models_match,
    vector_models_share_merge_model,
};
pub(crate) mod search_memory;
mod shape;
pub(crate) use shape::{
    VectorSegmentPlanningInfo, inspect_vector_segment_planning_model,
    inspect_vector_segment_query_summary,
};
pub(crate) mod statistics;
pub(crate) use statistics::maybe_centroids_for_stats;
pub use statistics::{
    IvfIndexPartitionStatistics, IvfIndexStatistics, LANCE_INCLUDE_VECTOR_CENTROIDS_ENV,
};
mod streaming_hamming;
pub mod v2;

pub(crate) use compaction_model::{CompactionModelSnapshot, CompactionQuantizer};
pub use compatibility::VectorQueryContract;
pub(crate) use compatibility::{PrevalidatedVectorContracts, validate_committed_vector_segments};
use coreset_algo::{FloatCoresetAlgorithm, HammingCoresetAlgorithm, StreamingCoresetAlgorithm};

// Cache wrapper for vector index trait objects
// Cache key for IVF partitions in the legacy IVF index
#[derive(Debug, Clone)]
pub struct LegacyIVFPartitionKey {
    pub partition_id: usize,
}

impl LegacyIVFPartitionKey {
    pub fn new(partition_id: usize) -> Self {
        Self { partition_id }
    }
}

impl UnsizedCacheKey for LegacyIVFPartitionKey {
    type ValueType = dyn VectorIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("ivf-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "LegacyIVFPartition"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.legacy-ivf-partition-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id as u64);
    }
}

/// IVF Index.
/// WARNING: Internal API with no stability guarantees.
pub struct IVFIndex {
    uuid: Uuid,

    /// Ivf model
    pub ivf: IvfModel,

    reader: Arc<dyn Reader>,

    /// Index in each partition.
    sub_index: Arc<dyn VectorIndex>,

    partition_locks: PartitionLoadLock,

    pub metric_type: MetricType,

    index_cache: WeakLanceCache,
    partition_rows: Vec<OnceLock<Arc<RowAddrTreeMap>>>,
}

impl IVFIndex {
    /// Legacy HNSW stores graph offsets in the main IVF model and vector
    /// lengths in the auxiliary storage. Keep graph offsets for traversal.
    fn auxiliary_vector_partition_lengths(&self) -> Option<&[u32]> {
        let sub_index = self.sub_index.as_any();
        if let Some(index) = sub_index.downcast_ref::<HNSWIndex<ScalarQuantizer>>() {
            Some(index.vector_partition_lengths())
        } else {
            sub_index
                .downcast_ref::<HNSWIndex<ProductQuantizer>>()
                .map(HNSWIndex::vector_partition_lengths)
        }
    }
}

impl DeepSizeOf for IVFIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // `Uuid` is a fixed 16-byte struct with no heap children, so contributes 0.
        self.reader.deep_size_of_children(context)
            + self.sub_index.deep_size_of_children(context)
            + self
                .partition_rows
                .iter()
                .filter_map(OnceLock::get)
                .map(|rows| rows.deep_size_of_children(context))
                .sum::<usize>()
    }
}

impl IVFIndex {
    /// Create a new IVF index.
    pub(crate) fn try_new(
        uuid: Uuid,
        ivf: IvfModel,
        reader: Arc<dyn Reader>,
        sub_index: Arc<dyn VectorIndex>,
        metric_type: MetricType,
        index_cache: LanceCache,
    ) -> Result<Self> {
        if !sub_index.is_loadable() {
            return Err(Error::index(format!(
                "IVF sub index must be loadable, got: {:?}",
                sub_index
            )));
        }

        let num_partitions = ivf.num_partitions();
        Ok(Self {
            uuid,
            ivf,
            reader,
            sub_index,
            metric_type,
            partition_locks: PartitionLoadLock::new(num_partitions),
            index_cache: WeakLanceCache::from(&index_cache),
            partition_rows: (0..num_partitions).map(|_| OnceLock::new()).collect(),
        })
    }

    fn cache_partition_rows(
        &self,
        partition_id: usize,
        partition: &dyn VectorIndex,
    ) -> Result<Arc<RowAddrTreeMap>> {
        let rows = self.partition_rows.get(partition_id).ok_or_else(|| {
            Error::index(format!(
                "partition id {partition_id} is out of range of {} partitions",
                self.ivf.num_partitions()
            ))
        })?;
        Ok(rows
            .get_or_init(|| Arc::new(partition.row_ids().collect()))
            .clone())
    }

    fn prefilter_for_partition(
        &self,
        partition_id: usize,
        partition: &dyn VectorIndex,
        pre_filter: Arc<dyn PreFilter>,
    ) -> Result<Arc<dyn PreFilter>> {
        if pre_filter.is_empty() {
            return Ok(Arc::new(NoFilter));
        }
        if !pre_filter.needs_partition_row_ids() {
            return Ok(pre_filter);
        }
        let rows = self.cache_partition_rows(partition_id, partition)?;
        if pre_filter.is_empty_for(rows.as_ref()) {
            Ok(Arc::new(NoFilter))
        } else {
            Ok(pre_filter)
        }
    }

    /// Load one partition of the IVF sub-index.
    ///
    /// Internal API with no stability guarantees.
    ///
    /// Parameters
    /// ----------
    ///  - partition_id: partition ID.
    #[instrument(level = "debug", skip(self, metrics))]
    pub async fn load_partition(
        &self,
        partition_id: usize,
        write_cache: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn VectorIndex>> {
        let cache_key = LegacyIVFPartitionKey::new(partition_id);
        let part_index = if let Some(part_idx) =
            self.index_cache.get_unsized_with_key(&cache_key).await
        {
            part_idx
        } else {
            metrics.record_part_load();
            tracing::info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=cache_key.key().as_ref());

            let mtx = self.partition_locks.get_partition_mutex(partition_id);
            let _guard = mtx.lock().await;
            // check the cache again, as the partition may have been loaded by another
            // thread that held the lock on loading the partition
            if let Some(part_idx) = self.index_cache.get_unsized_with_key(&cache_key).await {
                part_idx
            } else {
                if partition_id >= self.ivf.num_partitions() {
                    return Err(Error::index(format!(
                        "partition id {} is out of range of {} partitions",
                        partition_id,
                        self.ivf.num_partitions()
                    )));
                }

                let range = self.ivf.row_range(partition_id);
                let idx = self
                    .sub_index
                    .load_partition(
                        self.reader.clone(),
                        range.start,
                        range.end - range.start,
                        partition_id,
                    )
                    .await?;
                let idx: Arc<dyn VectorIndex> = idx.into();
                if write_cache {
                    self.index_cache
                        .insert_unsized_with_key(&cache_key, idx.clone())
                        .await;
                }
                idx
            }
        };
        Ok(part_index)
    }

    /// preprocess the query vector given the partition id.
    ///
    /// Internal API with no stability guarantees.
    pub fn preprocess_query(&self, partition_id: usize, query: &Query) -> Result<Query> {
        if self.sub_index.use_residual() {
            let partition_centroids = self.ivf.centroids.as_ref().unwrap().value(partition_id);
            let residual_key = sub(&query.key, &partition_centroids)?;
            let mut part_query = query.clone();
            part_query.key = residual_key;
            Ok(part_query)
        } else {
            Ok(query.clone())
        }
    }
}

impl std::fmt::Debug for IVFIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ivf({}) -> {:?}", self.metric_type, self.sub_index)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SegmentRebalanceCandidate {
    pub(super) segment_id: Uuid,
    pub(super) score: usize,
    pub(super) created_at_ms: i64,
}

pub(super) fn candidate_is_better(
    candidate: SegmentRebalanceCandidate,
    current_best: Option<SegmentRebalanceCandidate>,
) -> bool {
    match current_best {
        None => true,
        Some(current_best) => {
            candidate.score > current_best.score
                || (candidate.score == current_best.score
                    && (candidate.created_at_ms, candidate.segment_id.as_bytes())
                        < (
                            current_best.created_at_ms,
                            current_best.segment_id.as_bytes(),
                        ))
        }
    }
}

pub(crate) fn index_type_for_segmented_optimize(index: &dyn VectorIndex) -> Result<IndexType> {
    let (sub_index_type, quantization_type) = index.sub_index_type();
    IndexType::try_from(index_type_string(sub_index_type, quantization_type).as_str())
}

/// What a steady-state optimize (no new rows) should do to a logical IVF index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SteadyStateRebalance {
    /// Rewrite this one segment alone: it holds oversized partitions.
    Segment(Uuid),
    /// Merge every segment: some partitions are undersized across the whole
    /// logical index, which only a merge can repair.
    MergeAll,
}

/// Pick the steady-state rebalance for a logical IVF index.
///
/// Splits are decided per segment, since an oversized partition lives in one
/// segment's file. Joins are decided on the partition sizes summed over all
/// segments: a delta segment's partitions are small on their own but normal
/// once merged with the base segment, so joining them per segment would
/// collapse every delta into a handful of partitions. That merge needs the
/// segments to share one model, so segments with different centroids (whose
/// partition ids do not even correspond) are never joined.
#[cfg(test)]
pub(crate) fn select_steady_state_rebalance(
    logical_index: &LogicalIvfView<'_>,
    compatibility: VectorSegmentCompatibility,
) -> Result<Option<SteadyStateRebalance>> {
    let mut best_split = None;
    let mut summed_sizes: Vec<usize> = Vec::new();
    let mut join_threshold = None;

    for (metadata, index) in logical_index.segments() {
        // The legacy writer keeps the partitions it is given, so rebalancing a
        // legacy segment would rewrite the same file on every optimize.
        // An index with a legacy segment never joins either: its segments do
        // not share a storage format, or all are legacy and leave no join
        // threshold.
        if index.as_any().is::<IVFIndex>() {
            continue;
        }
        let index_type = index_type_for_segmented_optimize(index.as_ref())?;
        let target_partition_size = metadata
            .index_details
            .as_deref()
            .and_then(target_partition_size_from_details)
            .unwrap_or_else(|| index_type.target_partition_size());
        let split_threshold = MAX_PARTITION_SIZE_FACTOR * target_partition_size;
        // The builder derives its thresholds from the first segment's target.
        join_threshold.get_or_insert(MIN_PARTITION_SIZE_PERCENT * target_partition_size / 100);
        let num_partitions = index.ivf_model().num_partitions();
        if num_partitions == 0 {
            continue;
        }
        if summed_sizes.len() < num_partitions {
            summed_sizes.resize(num_partitions, 0);
        }

        let mut split_partition_count = 0usize;
        for (partition_id, summed_size) in summed_sizes.iter_mut().enumerate().take(num_partitions)
        {
            let partition_size = index.partition_size(partition_id);
            *summed_size += partition_size;
            if partition_size > split_threshold {
                split_partition_count += 1;
            }
        }

        let created_at_ms = metadata
            .created_at
            .map(|dt| dt.timestamp_millis())
            .unwrap_or(i64::MIN);

        let split_candidate = (split_partition_count > 0).then_some(SegmentRebalanceCandidate {
            segment_id: metadata.uuid,
            score: split_partition_count,
            created_at_ms,
        });
        if let Some(candidate) = split_candidate
            && candidate_is_better(candidate, best_split)
        {
            best_split = Some(candidate);
        }
    }

    if let Some(candidate) = best_split {
        return Ok(Some(SteadyStateRebalance::Segment(candidate.segment_id)));
    }
    if compatibility != VectorSegmentCompatibility::SharedModel {
        return Ok(None);
    }
    let Some(join_threshold) = join_threshold else {
        return Ok(None);
    };
    let has_join_candidate =
        summed_sizes.len() > 1 && summed_sizes.iter().any(|&size| size < join_threshold);
    Ok(has_join_candidate.then_some(SteadyStateRebalance::MergeAll))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VectorSegmentCompatibility {
    SharedModel,
    QueryCompatibleModelsDiffer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorModelMismatch {
    StorageFormat,
    IvfCentroids,
    QuantizerMetadata,
}

pub(super) fn vector_index_dimension(index: &dyn VectorIndex) -> usize {
    let ivf_dimension = index.ivf_model().dimension();
    if ivf_dimension != 0 {
        return ivf_dimension;
    }

    quantizer_dimension(&index.quantizer())
}

pub(crate) fn validate_vector_query_compatibility(
    indices: &[Arc<dyn VectorIndex>],
    operation: &str,
) -> Result<()> {
    let Some(first) = indices.first() else {
        return Ok(());
    };
    let reference = compatibility::VectorQueryCompatibility::from_index(first.as_ref());
    for (idx, index) in indices.iter().enumerate().skip(1) {
        let actual = compatibility::VectorQueryCompatibility::from_index(index.as_ref());
        reference.validate_segment(idx, &actual, operation)?;
    }

    Ok(())
}

fn vector_model_mismatch(indices: &[Arc<dyn VectorIndex>]) -> Option<VectorModelMismatch> {
    let first = indices.first()?;
    let first_centroids = first.ivf_model().centroids_array();
    let first_quantizer = first.quantizer();

    for index in indices.iter().skip(1) {
        if first.as_any().type_id() != index.as_any().type_id() {
            return Some(VectorModelMismatch::StorageFormat);
        }
        match (first_centroids, index.ivf_model().centroids_array()) {
            (Some(expected), Some(actual)) if expected.to_data() != actual.to_data() => {
                return Some(VectorModelMismatch::IvfCentroids);
            }
            (Some(_), None) | (None, Some(_)) => {
                return Some(VectorModelMismatch::IvfCentroids);
            }
            _ => {}
        }

        if !shared_quantizer_model(&first_quantizer, &index.quantizer()) {
            return Some(VectorModelMismatch::QuantizerMetadata);
        }
    }

    None
}

#[cfg(test)]
fn vector_segments_share_merge_model(
    left: (&TableIndexMetadata, &Arc<dyn VectorIndex>),
    right: (&TableIndexMetadata, &Arc<dyn VectorIndex>),
) -> bool {
    if left.0.index_version != right.0.index_version {
        return false;
    }

    let indices = [left.1.clone(), right.1.clone()];
    validate_vector_query_compatibility(&indices, "merging vector index segments").is_ok()
        && vector_model_mismatch(&indices).is_none()
}

/// How many of the newest segments share the newest segment's model: the
/// segments a rebalancing append sums partition sizes over and merges when a
/// partition needs adjustment. Zero when the newest segment is in the legacy
/// format, whose writer keeps the partitions it is given.
#[cfg(test)]
pub(crate) fn trailing_shared_model_segments(logical_index: &LogicalIvfView<'_>) -> usize {
    let segments = logical_index.segments().collect::<Vec<_>>();
    let Some(&newest) = segments.last() else {
        return 0;
    };
    if newest.1.as_any().is::<IVFIndex>() {
        return 0;
    }
    segments
        .iter()
        .rev()
        .take_while(|&&segment| vector_segments_share_merge_model(newest, segment))
        .count()
}

/// Partition a logical vector index into groups that remain acceptable to the
/// distributed merger after compaction remaps their row addresses.
#[cfg(test)]
pub(crate) fn compaction_vector_segment_merge_groups(
    logical_index: &LogicalIvfView<'_>,
) -> Vec<Vec<Uuid>> {
    let can_merge_after_remap = |index: &dyn VectorIndex| {
        // Legacy readers have no v2 model inspection. HNSW remapping preserves
        // graphs, whereas merging would rebuild them. PQ/RQ remaps write query
        // layouts that the row-major distributed merger cannot consume.
        !index.as_any().is::<IVFIndex>()
            && matches!(
                index.sub_index_type(),
                (
                    SubIndexType::Flat,
                    QuantizationType::Flat | QuantizationType::Scalar
                )
            )
    };
    let segments = logical_index.segments().collect::<Vec<_>>();
    let mut groups = Vec::<Vec<usize>>::new();

    for segment_idx in 0..segments.len() {
        if !can_merge_after_remap(segments[segment_idx].1.as_ref()) {
            groups.push(vec![segment_idx]);
            continue;
        }
        if let Some(group) = groups.iter_mut().find(|group| {
            can_merge_after_remap(segments[group[0]].1.as_ref())
                && vector_segments_share_merge_model(segments[group[0]], segments[segment_idx])
        }) {
            group.push(segment_idx);
        } else {
            groups.push(vec![segment_idx]);
        }
    }

    groups
        .into_iter()
        .map(|group| {
            group
                .into_iter()
                .map(|segment_idx| segments[segment_idx].0.uuid)
                .collect()
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn vector_segment_compatibility(
    logical_index: &LogicalIvfView<'_>,
    operation: &str,
) -> Result<VectorSegmentCompatibility> {
    let indices = logical_index.indices().cloned().collect::<Vec<_>>();
    validate_vector_query_compatibility(&indices, operation)?;

    Ok(if vector_model_mismatch(&indices).is_none() {
        VectorSegmentCompatibility::SharedModel
    } else {
        VectorSegmentCompatibility::QueryCompatibleModelsDiffer
    })
}

pub(super) fn validate_shared_vector_model(
    indices: &[Arc<dyn VectorIndex>],
    operation: &str,
) -> Result<()> {
    validate_vector_query_compatibility(indices, operation)?;
    match vector_model_mismatch(indices) {
        Some(VectorModelMismatch::StorageFormat) => Err(Error::index(format!(
            "{operation}: vector index segments do not share a storage format"
        ))),
        Some(VectorModelMismatch::IvfCentroids) => Err(Error::index(format!(
            "{operation}: vector index segments do not share IVF centroids"
        ))),
        Some(VectorModelMismatch::QuantizerMetadata) => Err(Error::index(format!(
            "{operation}: vector index segments do not share quantizer metadata"
        ))),
        None => Ok(()),
    }
}

pub(super) fn shared_quantizer_model(left: &Quantizer, right: &Quantizer) -> bool {
    match (left, right) {
        (Quantizer::Flat(left), Quantizer::Flat(right)) => {
            left.metadata(None).dim == right.metadata(None).dim
        }
        (Quantizer::FlatBin(left), Quantizer::FlatBin(right)) => {
            left.metadata(None).dim == right.metadata(None).dim
        }
        (Quantizer::Product(left), Quantizer::Product(right)) => {
            left.num_sub_vectors == right.num_sub_vectors
                && left.num_bits == right.num_bits
                && left.dimension == right.dimension
                && left.distance_type == right.distance_type
                && left.codebook.to_data() == right.codebook.to_data()
        }
        (Quantizer::Scalar(left), Quantizer::Scalar(right)) => {
            left.metadata(None) == right.metadata(None)
        }
        (Quantizer::Rabit(left), Quantizer::Rabit(right)) => {
            let left = left.metadata(None);
            let right = right.metadata(None);
            left.rotation_type == right.rotation_type
                && left.code_dim == right.code_dim
                && left.num_bits == right.num_bits
                && left.packed == right.packed
                && left.query_estimator == right.query_estimator
                && left.fast_rotation_signs == right.fast_rotation_signs
                && match (&left.rotate_mat, &right.rotate_mat) {
                    (Some(left), Some(right)) => left.to_data() == right.to_data(),
                    (None, None) => true,
                    _ => false,
                }
        }
        _ => false,
    }
}

/// Pair every segment with the coverage that decides which of its rows this optimize
/// pass may still copy into the new index.
///
/// A segment that predates fragment bitmaps has unknown coverage, so it keeps every
/// row it holds. Turning coverage into a filter is deferred to the first partition
/// that actually reads the segment, because under stable row ids it costs a row-id
/// sequence load per covered fragment and most passes only append a delta.
fn existing_index_sources(
    dataset: &Dataset,
    logical_index: &LogicalIvfView<'_>,
) -> Vec<ExistingIndex> {
    logical_index
        .segments()
        .map(|(metadata, index)| {
            let (Some(effective), Some(deleted)) = (
                metadata.effective_fragment_bitmap(&dataset.table_state.fragment_bitmap),
                metadata.deleted_fragment_bitmap(&dataset.table_state.fragment_bitmap),
            ) else {
                return ExistingIndex::unfiltered(index.clone(), metadata.results_are_row_addrs());
            };
            ExistingIndex::from_dataset(
                index.clone(),
                dataset.clone(),
                effective,
                deleted,
                metadata.results_are_row_addrs(),
            )
        })
        .collect()
}

/// One maintenance write, including the snapshot used by an overlay refresh.
pub(crate) struct VectorIndexOptimizeResult {
    pub uuid: Uuid,
    pub indices_merged: usize,
    pub files: Vec<IndexFile>,
    /// Present only when all merged coverage was refreshed from the snapshot.
    pub refreshed_at: Option<u64>,
}

/// Current input values and the fragments whose coverage they will add.
pub(crate) struct VectorIndexInput<S> {
    pub data: S,
    pub fragments: RoaringBitmap,
}

// TODO: move to `lance-index` crate.
/// Optimize vector sources while retaining the builder's append and rebalance policy.
pub(crate) async fn optimize_vector_indices(
    dataset: Dataset,
    unindexed: Option<VectorIndexInput<impl RecordBatchStream + Unpin + 'static>>,
    vector_column: &str,
    logical_index: &LogicalIvfView<'_>,
    options: &OptimizeOptions,
) -> Result<VectorIndexOptimizeResult> {
    let existing_indices = logical_index.indices().cloned().collect::<Vec<_>>();
    // Sanity check the indices
    if existing_indices.is_empty() {
        return Err(Error::index(
            "optimizing vector index: no existing index found".to_string(),
        ));
    }
    validate_shared_vector_model(&existing_indices, "optimizing vector index")?;

    // try cast to v1 IVFIndex,
    // fallback to v2 IVFIndex if it's not v1 IVFIndex
    if !existing_indices[0].as_any().is::<IVFIndex>() {
        let sources = existing_index_sources(&dataset, logical_index);
        let target_partition_size = logical_index
            .segments()
            .next()
            .and_then(|(metadata, _)| metadata.index_details.as_deref())
            .and_then(target_partition_size_from_details);
        let source_metadata = if dataset
            .manifest
            .fragments
            .iter()
            .any(|fragment| !fragment.overlays.is_empty())
        {
            logical_index
                .segments()
                .map(|(metadata, _)| metadata.clone())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        return optimize_vector_indices_v2(
            &dataset,
            unindexed,
            vector_column,
            &sources,
            &source_metadata,
            options,
            target_partition_size,
        )
        .await;
    }

    let first_idx = existing_indices[0]
        .as_any()
        .downcast_ref::<IVFIndex>()
        .ok_or(Error::index(
            "optimizing vector index: the first index isn't IVF".to_string(),
        ))?;
    // Only the legacy IVF_PQ writer exists. Reject every other legacy
    // sub-index before creating any output file.
    if !first_idx.sub_index.as_any().is::<PQIndex>() {
        let (sub_index_type, quantization_type) = first_idx.sub_index.sub_index_type();
        // Retraining a released 0.11 HNSW_SQ segment fails while it scans the
        // vector column: without index details, the planner mistakes the legacy
        // vector index for a scalar one and looks for page_lookup.lance.
        let rebuild = if matches!(
            (sub_index_type, quantization_type),
            (SubIndexType::Hnsw, QuantizationType::Scalar)
        ) {
            "drop it with drop_index and rebuild it from the data with create_index"
        } else {
            "set retrain to rebuild it in the current format"
        };
        return Err(Error::not_supported(format!(
            "optimizing vector index: a legacy-format {} index cannot be optimized \
             incrementally; {rebuild}",
            index_type_string(sub_index_type, quantization_type)
        )));
    }
    // Refuse to merge a segment search cannot read, before any output file.
    let num_to_merge = options.num_indices_to_merge.unwrap_or(1);
    for index in existing_indices.iter().rev().take(num_to_merge) {
        check_legacy_segment_readable(index.as_ref())?;
    }
    // The legacy writers keep every posting of the segments they merge. With
    // stable row ids an updated row keeps its id in its new fragment, so its
    // old entry would stay in the index next to the new one.
    if dataset.manifest.uses_stable_row_ids() && options.num_indices_to_merge != Some(0) {
        return Err(Error::not_supported(
            "optimizing vector index: a legacy-format vector index cannot merge segments on a \
             table with stable row ids; set num_indices_to_merge to 0 to append a segment, or \
             set retrain to rebuild the index in the current format"
                .to_string(),
        ));
    }

    let new_uuid = Uuid::new_v4();
    let storage = dataset.table_state.storage.as_ref();
    let index_file = dataset
        .indices_dir()
        .join(new_uuid.to_string())
        .join(INDEX_FILE_NAME);
    let writer = storage.create(&index_file).await?;

    let pq_index = first_idx
        .sub_index
        .as_any()
        .downcast_ref::<PQIndex>()
        .ok_or_else(|| {
            Error::internal(
                "optimizing vector index: the legacy sub index was checked above".to_string(),
            )
        })?;
    let (merged, file) = optimize_ivf_pq_indices(
        first_idx,
        pq_index,
        vector_column,
        unindexed.map(|input| input.data),
        &existing_indices,
        options,
        writer,
        dataset.version().version,
    )
    .await?;

    // never change the index version,
    // because we won't update the legacy vector index format
    Ok(VectorIndexOptimizeResult {
        uuid: new_uuid,
        indices_merged: merged,
        files: vec![file],
        refreshed_at: None,
    })
}

#[allow(clippy::too_many_arguments)]
async fn optimize_partitions<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    dataset: &Dataset,
    column: &str,
    index_dir: Path,
    distance_type: DistanceType,
    shuffler: Option<Box<dyn lance_index::vector::v3::shuffler::Shuffler>>,
    sub_index_params: S::BuildParams,
    frag_reuse_index: Option<Arc<lance_index::frag_reuse::CompactFragReuseIndex>>,
    options: &OptimizeOptions,
    target_partition_size: Option<usize>,
    ivf: IvfModel,
    quantizer: Q,
    mut existing_sources: Vec<ExistingIndex>,
    source_metadata: &[TableIndexMetadata],
    unindexed: Option<VectorIndexInput<impl RecordBatchStream + Unpin + 'static>>,
) -> Result<(super::builder::VectorIndexBuildSummary, bool)> {
    let (vectors, new_coverage) = match unindexed {
        Some(input) => (VectorInput::Stream(input.data.boxed()), input.fragments),
        None => (VectorInput::Empty, RoaringBitmap::new()),
    };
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
    let build_options = BuildOptions::<S, Q> {
        progress: options.progress.clone(),
        optimize_options: Some(options.clone()),
        target_partition_size,
        address_domain,
        ..BuildOptions::new(
            dataset.clone(),
            column.to_owned(),
            index_dir,
            distance_type,
            shuffler,
            None,
            None,
            sub_index_params,
            frag_reuse_index,
        )
    };
    let mut input = BuildInput {
        update: None,
        ivf: Some(ivf.clone()),
        quantizer: Some(quantizer),
        vectors,
    };
    prepare_ivf_model(&build_options, &mut input, &existing_sources).await?;
    let merged_count = input
        .update
        .as_ref()
        .ok_or_else(|| Error::internal("IVF update result missing"))?
        .num_indices_to_merge(Some(options), existing_sources.len());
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
        let coverage = merged_metadata
            .iter()
            .filter_map(|metadata| {
                metadata.effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
            })
            .fold(RoaringBitmap::new(), |coverage, fragments| {
                coverage | fragments
            });
        let output_coverage = &coverage | &new_coverage;
        if super::merge::needs_overlay_refresh(dataset, merged_metadata, &output_coverage) {
            // Refresh only sources the normal policy actually merges. Resolve
            // partitions again from current values: an overlay can move a row
            // between kept and removed partitions of the first join plan.
            refresh_merge_input(&build_options, &mut input, &coverage).await?;
            existing_sources.clear();
            input.ivf = Some(ivf);
            input.update = None;
            refreshed = true;
        }
    }
    let mut summary = build_ivf_index(&build_options, &mut input, existing_sources).await?;
    summary.indices_merged = merged_count;
    Ok((summary, refreshed))
}

pub(crate) async fn optimize_vector_indices_v2(
    dataset: &Dataset,
    unindexed: Option<VectorIndexInput<impl RecordBatchStream + Unpin + 'static>>,
    vector_column: &str,
    existing_indices: &[ExistingIndex],
    source_metadata: &[TableIndexMetadata],
    options: &OptimizeOptions,
    target_partition_size: Option<usize>,
) -> Result<VectorIndexOptimizeResult> {
    // Sanity check the indices
    if existing_indices.is_empty() {
        return Err(Error::index(
            "optimizing vector index: no existing index found".to_string(),
        ));
    }
    let existing_indices = existing_indices.to_vec();

    let new_uuid = Uuid::new_v4();
    let index_dir = dataset.indices_dir().join(new_uuid.to_string());
    let reference_index = &existing_indices[0].index;
    let ivf_model = reference_index.ivf_model();
    let quantizer = reference_index.quantizer();
    let distance_type = reference_index.metric_type();
    let num_partitions = ivf_model.num_partitions();
    let index_type = reference_index.sub_index_type();
    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;

    let format_version = dataset_format_version(dataset);

    let shuffler = if super::builder::pipeline::uses_fixed_partitions(options) {
        Some(create_owned_ivf_shuffler(
            num_partitions,
            format_version,
            None,
        )?)
    } else {
        None
    };

    let (_, element_type) = get_vector_type(dataset.schema(), vector_column)?;
    let (summary, refreshed) = match index_type {
        // IVF_FLAT
        (SubIndexType::Flat, QuantizationType::Flat) => {
            if element_type == DataType::UInt8 {
                optimize_partitions::<FlatIndex, FlatBinQuantizer>(
                    dataset,
                    vector_column,
                    index_dir,
                    distance_type,
                    shuffler,
                    (),
                    frag_reuse_index,
                    options,
                    target_partition_size,
                    ivf_model.clone(),
                    quantizer.try_into()?,
                    existing_indices,
                    source_metadata,
                    unindexed,
                )
                .await?
            } else {
                optimize_partitions::<FlatIndex, FlatQuantizer>(
                    dataset,
                    vector_column,
                    index_dir,
                    distance_type,
                    shuffler,
                    (),
                    frag_reuse_index,
                    options,
                    target_partition_size,
                    ivf_model.clone(),
                    quantizer.try_into()?,
                    existing_indices,
                    source_metadata,
                    unindexed,
                )
                .await?
            }
        }
        // IVF_FLAT (binary vectors)
        (SubIndexType::Flat, QuantizationType::FlatBin) => {
            optimize_partitions::<FlatIndex, FlatBinQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                (),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        // IVF_PQ
        (SubIndexType::Flat, QuantizationType::Product) => {
            optimize_partitions::<FlatIndex, ProductQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                (),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        // IVF_SQ
        (SubIndexType::Flat, QuantizationType::Scalar) => {
            optimize_partitions::<FlatIndex, ScalarQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                (),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        (SubIndexType::Flat, QuantizationType::Rabit) => {
            optimize_partitions::<FlatIndex, RabitQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                (),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        // IVF_HNSW_FLAT
        (SubIndexType::Hnsw, QuantizationType::Flat) => {
            if element_type == DataType::UInt8 {
                optimize_partitions::<HNSW, FlatBinQuantizer>(
                    dataset,
                    vector_column,
                    index_dir,
                    distance_type,
                    shuffler,
                    derive_hnsw_params(reference_index.as_ref()),
                    frag_reuse_index,
                    options,
                    target_partition_size,
                    ivf_model.clone(),
                    quantizer.try_into()?,
                    existing_indices,
                    source_metadata,
                    unindexed,
                )
                .await?
            } else {
                optimize_partitions::<HNSW, FlatQuantizer>(
                    dataset,
                    vector_column,
                    index_dir,
                    distance_type,
                    shuffler,
                    derive_hnsw_params(reference_index.as_ref()),
                    frag_reuse_index,
                    options,
                    target_partition_size,
                    ivf_model.clone(),
                    quantizer.try_into()?,
                    existing_indices,
                    source_metadata,
                    unindexed,
                )
                .await?
            }
        }
        // IVF_HNSW_FLAT (binary vectors)
        (SubIndexType::Hnsw, QuantizationType::FlatBin) => {
            optimize_partitions::<HNSW, FlatBinQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                derive_hnsw_params(reference_index.as_ref()),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        // IVF_HNSW_SQ
        (SubIndexType::Hnsw, QuantizationType::Scalar) => {
            optimize_partitions::<HNSW, ScalarQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                derive_hnsw_params(reference_index.as_ref()),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        // IVF_HNSW_PQ
        (SubIndexType::Hnsw, QuantizationType::Product) => {
            optimize_partitions::<HNSW, ProductQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                derive_hnsw_params(reference_index.as_ref()),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
        // IVF_HNSW_RQ
        (SubIndexType::Hnsw, QuantizationType::Rabit) => {
            optimize_partitions::<HNSW, RabitQuantizer>(
                dataset,
                vector_column,
                index_dir,
                distance_type,
                shuffler,
                derive_hnsw_params(reference_index.as_ref()),
                frag_reuse_index,
                options,
                target_partition_size,
                ivf_model.clone(),
                quantizer.try_into()?,
                existing_indices,
                source_metadata,
                unindexed,
            )
            .await?
        }
    };

    Ok(VectorIndexOptimizeResult {
        uuid: new_uuid,
        indices_merged: summary.indices_merged,
        files: summary.files,
        refreshed_at: refreshed.then_some(dataset.version_id()),
    })
}

/// Fails for a legacy IVF_PQ segment whose 4-bit codes search cannot read,
/// see [`PQIndex::check_codes_readable`].
pub(crate) fn check_legacy_segment_readable(index: &dyn VectorIndex) -> Result<()> {
    let Some(segment) = index.as_any().downcast_ref::<IVFIndex>() else {
        return Ok(());
    };
    let Some(pq) = segment.sub_index.as_any().downcast_ref::<PQIndex>() else {
        return Ok(());
    };
    pq.check_codes_readable().map_err(|err| match err {
        Error::NotSupported { source, .. } => Error::not_supported(format!(
            "optimizing vector index segment {}: {source}",
            segment.uuid
        )),
        other => other,
    })
}

#[allow(clippy::too_many_arguments)]
async fn optimize_ivf_pq_indices(
    first_idx: &IVFIndex,
    pq_index: &PQIndex,
    vector_column: &str,
    unindexed: Option<impl RecordBatchStream + Unpin + 'static>,
    existing_indices: &[Arc<dyn VectorIndex>],
    options: &OptimizeOptions,
    mut writer: Box<dyn Writer>,
    dataset_version: u64,
) -> Result<(usize, IndexFile)> {
    let metric_type = first_idx.metric_type;
    let dim = first_idx.ivf.dimension();

    // TODO: merge `lance::vector::ivf::IVF` and `lance-index::vector::ivf::Ivf`` implementations.
    let ivf = lance_index::vector::ivf::IvfTransformer::with_pq(
        first_idx.ivf.centroids.clone().unwrap(),
        metric_type,
        vector_column,
        pq_index.pq.clone(),
        None,
    );

    // Shuffled un-indexed data with partition.
    let shuffled = match unindexed {
        Some(unindexed) => Some(
            shuffle_dataset(
                unindexed,
                ivf.into(),
                None,
                first_idx.ivf.num_partitions() as u32,
                10000,
                2,
                None,
            )
            .await?,
        ),
        None => None,
    };

    let mut ivf_mut = IvfModel::new(first_idx.ivf.centroids.clone().unwrap(), first_idx.ivf.loss);

    let start_pos = existing_indices
        .len()
        .saturating_sub(options.num_indices_to_merge.unwrap_or(1));

    let indices_to_merge = existing_indices[start_pos..]
        .iter()
        .map(|idx| {
            idx.as_any().downcast_ref::<IVFIndex>().ok_or(Error::index(
                "optimizing vector index: it is not a IVF index".to_string(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    write_pq_partitions(
        writer.as_mut(),
        &mut ivf_mut,
        shuffled,
        Some(&indices_to_merge),
    )
    .await?;
    let metadata = IvfPQIndexMetadata {
        name: format!("_{}_idx", vector_column),
        column: vector_column.to_string(),
        dimension: dim as u32,
        dataset_version,
        metric_type,
        ivf: ivf_mut,
        pq: pq_index.pq.clone(),
        transforms: vec![],
    };

    let metadata = pb::Index::try_from(&metadata)?;
    let pos = writer.write_protobuf(&metadata).await?;
    // TODO: for now the IVF_PQ index file format hasn't been updated, so keep the old version,
    // change it to latest version value after refactoring the IVF_PQ
    writer.write_magics(pos, 0, 1, MAGIC).await?;
    let size_bytes = writer.tell().await? as u64;
    Writer::shutdown(writer.as_mut()).await?;

    Ok((
        existing_indices.len() - start_pos,
        IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes,
            file_metadata_size_bytes: None,
        },
    ))
}

impl IVFIndex {
    pub(super) fn write_statistics_json(&self, out: &mut Vec<u8>) -> Result<String> {
        let centroids_arr = self.ivf.centroids.as_ref().unwrap();
        let include_centroids = statistics::include_vector_centroids_in_stats();
        if include_centroids {
            statistics::validate_centroids_for_stats(centroids_arr)?;
        }
        let index_type = self.index_type().to_string();
        let sub_index = self.sub_index.statistics()?;
        statistics::write_ivf_statistics_json(
            index_type.clone(),
            self.uuid.to_string(),
            to_local_path(self.reader.path()),
            self.metric_type.to_string(),
            self.ivf.num_partitions(),
            sub_index,
            |part_id| self.ivf.partition_size(part_id) as u32,
            include_centroids.then_some(centroids_arr),
            self.ivf.loss(),
            IndexFileVersion::Legacy,
            out,
        )?;
        Ok(index_type)
    }
}

#[async_trait]
impl Index for IVFIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn index_type(&self) -> IndexType {
        if self.sub_index.as_any().downcast_ref::<PQIndex>().is_some() {
            IndexType::IvfPq
        } else if self
            .sub_index
            .as_any()
            .downcast_ref::<HNSWIndex<ScalarQuantizer>>()
            .is_some()
        {
            IndexType::IvfHnswSq
        } else if self
            .sub_index
            .as_any()
            .downcast_ref::<HNSWIndex<ProductQuantizer>>()
            .is_some()
        {
            IndexType::IvfHnswPq
        } else {
            IndexType::Vector
        }
    }

    async fn prewarm(&self) -> Result<()> {
        futures::stream::iter(0..self.ivf.num_partitions())
            .map(Ok)
            .try_for_each_concurrent(Some(self.reader.io_parallelism()), |part_id| {
                self.load_partition(part_id, true, &NoOpMetricsCollector)
                    .map_ok(|_| ())
            })
            .await
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        let partitions_statistics = (0..self.ivf.num_partitions())
            .map(|part_id| IvfIndexPartitionStatistics {
                size: self.ivf.partition_size(part_id) as u32,
            })
            .collect::<Vec<_>>();

        let centroid_vecs = maybe_centroids_for_stats(self.ivf.centroids.as_ref().unwrap())?;

        Ok(serde_json::to_value(IvfIndexStatistics {
            index_type: self.index_type().to_string(),
            uuid: self.uuid.to_string(),
            uri: to_local_path(self.reader.path()),
            metric_type: self.metric_type.to_string(),
            num_partitions: self.ivf.num_partitions(),
            sub_index: self.sub_index.statistics()?,
            partitions: partitions_statistics,
            centroids: centroid_vecs,
            loss: self.ivf.loss(),
            index_file_version: IndexFileVersion::Legacy,
        })?)
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let mut frag_ids = RoaringBitmap::default();
        let part_ids = 0..self.ivf.num_partitions();
        for part_id in part_ids {
            let part = self
                .load_partition(part_id, false, &NoOpMetricsCollector)
                .await?;
            frag_ids |= part.calculate_included_frags().await?;
        }
        Ok(frag_ids)
    }
}

#[async_trait]
impl VectorIndex for IVFIndex {
    #[instrument(level = "debug", skip_all, name = "IVFIndex::search")]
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

    /// find the IVF partitions ids given the query vector.
    ///
    /// Internal API with no stability guarantees.
    ///
    /// Assumes the query vector is normalized if the metric type is cosine.
    fn find_partitions(&self, query: &Query) -> Result<(UInt32Array, Float32Array)> {
        let mt = if self.metric_type == MetricType::Cosine {
            MetricType::L2
        } else {
            self.metric_type
        };

        let max_nprobes = query.maximum_nprobes.unwrap_or(self.ivf.num_partitions());

        self.ivf.find_partitions(&query.key, max_nprobes, mt)
    }

    async fn search_in_partition(
        &self,
        partition_id: usize,
        query: &Query,
        pre_filter: Arc<dyn PreFilter>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        let part_index = self.load_partition(partition_id, true, metrics).await?;
        pre_filter.wait_for_ready().await?;
        let pre_filter =
            self.prefilter_for_partition(partition_id, part_index.as_ref(), pre_filter)?;

        let query = self.preprocess_query(partition_id, query)?;
        let batch = part_index.search(&query, pre_filter, metrics).await?;
        Ok(batch)
    }

    fn total_partitions(&self) -> usize {
        self.ivf.num_partitions()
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
        let partition = self.load_partition(partition_id, false, metrics).await?;
        partition.to_batch_stream(with_vector).await
    }

    async fn to_batch_stream(&self, _with_vector: bool) -> Result<SendableRecordBatchStream> {
        unimplemented!("this method is for only sub index")
    }

    fn num_rows(&self) -> u64 {
        self.ivf.num_rows()
    }

    fn row_ids(&self) -> Box<dyn Iterator<Item = &u64>> {
        todo!("this method is for only IVF_HNSW_* index");
    }

    async fn remap(&mut self, _mapping: &RowAddrRemap) -> Result<()> {
        // This will be needed if we want to clean up IVF to allow more than just
        // one layer (e.g. IVF -> IVF -> PQ).  We need to pass on the call to
        // remap to the lower layers.

        // Currently, remapping for IVF is implemented in remap_index_file which
        // mirrors some of the other IVF routines like build_ivf_pq_index
        Err(Error::index(
            "Remapping IVF in this way not supported".to_string(),
        ))
    }

    async fn remap_streaming(&mut self, _translator: &RowAddrTranslator) -> Result<()> {
        // No mapping to materialize: see `remap`.
        Err(Error::index(
            "Remapping IVF in this way not supported".to_string(),
        ))
    }

    fn ivf_model(&self) -> &IvfModel {
        &self.ivf
    }

    fn quantizer(&self) -> Quantizer {
        // A legacy index keeps its quantizer on the sub-index. The shared-model
        // check in `optimize_vector_indices` reads it before the v1/v2 dispatch.
        self.sub_index.quantizer()
    }

    fn partition_size(&self, part_id: usize) -> usize {
        self.ivf.partition_size(part_id)
    }

    fn ivf_partition_entry_counts(&self) -> Result<Option<Vec<u64>>> {
        let lengths = self
            .auxiliary_vector_partition_lengths()
            .unwrap_or(&self.ivf.lengths);
        let partitions = self.ivf.num_partitions();
        if lengths.len() != partitions {
            return Err(Error::index(format!(
                "IVF model has {partitions} partitions but vector storage has {}",
                lengths.len()
            )));
        }
        Ok(Some(lengths.iter().copied().map(u64::from).collect()))
    }

    /// the index type of this vector index.
    fn sub_index_type(&self) -> (SubIndexType, QuantizationType) {
        self.sub_index.sub_index_type()
    }

    fn metric_type(&self) -> MetricType {
        self.metric_type
    }
}

/// Ivf PQ index metadata.
///
/// It contains the on-disk data for a IVF PQ index.
#[derive(Debug)]
pub struct IvfPQIndexMetadata {
    /// Index name
    name: String,

    /// The column to build the index for.
    column: String,

    /// Vector dimension.
    dimension: u32,

    /// The version of dataset where this index was built.
    dataset_version: u64,

    /// Metric to compute distance
    pub(crate) metric_type: MetricType,

    /// IVF model
    pub(crate) ivf: IvfModel,

    /// Product Quantizer
    pub(crate) pq: ProductQuantizer,

    /// Transforms to be applied before search.
    transforms: Vec<pb::Transform>,
}

impl IvfPQIndexMetadata {
    /// Create a new IvfPQIndexMetadata object
    pub fn new(
        name: String,
        column: String,
        dataset_version: u64,
        metric_type: MetricType,
        ivf: IvfModel,
        pq: ProductQuantizer,
        transforms: Vec<pb::Transform>,
    ) -> Self {
        let dimension = ivf.dimension() as u32;
        Self {
            name,
            column,
            dimension,
            dataset_version,
            metric_type,
            ivf,
            pq,
            transforms,
        }
    }
}

/// Convert a IvfPQIndex to protobuf payload
impl TryFrom<&IvfPQIndexMetadata> for pb::Index {
    type Error = Error;

    fn try_from(idx: &IvfPQIndexMetadata) -> Result<Self> {
        let mut stages: Vec<pb::VectorIndexStage> = idx
            .transforms
            .iter()
            .map(|tf| {
                Ok(pb::VectorIndexStage {
                    stage: Some(pb::vector_index_stage::Stage::Transform(tf.clone())),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        stages.extend_from_slice(&[
            pb::VectorIndexStage {
                stage: Some(pb::vector_index_stage::Stage::Ivf(pb::Ivf::try_from(
                    &idx.ivf,
                )?)),
            },
            pb::VectorIndexStage {
                stage: Some(pb::vector_index_stage::Stage::Pq(pb::Pq::try_from(
                    &idx.pq,
                )?)),
            },
        ]);

        Ok(Self {
            name: idx.name.clone(),
            columns: vec![idx.column.clone()],
            dataset_version: idx.dataset_version,
            index_type: pb::IndexType::Vector.into(),
            implementation: Some(pb::index::Implementation::VectorIndex(pb::VectorIndex {
                spec_version: 1,
                dimension: idx.dimension,
                stages,
                metric_type: match idx.metric_type {
                    MetricType::L2 => pb::VectorMetricType::L2.into(),
                    MetricType::Cosine => pb::VectorMetricType::Cosine.into(),
                    MetricType::Dot => pb::VectorMetricType::Dot.into(),
                    MetricType::Hamming => pb::VectorMetricType::Hamming.into(),
                },
            })),
        })
    }
}

fn sanity_check_ivf_params(ivf: &IvfBuildParams) -> Result<()> {
    if ivf.precomputed_partitions_file.is_some() && ivf.centroids.is_none() {
        return Err(Error::index(
            "precomputed_partitions_file requires centroids to be set".to_string(),
        ));
    }

    if ivf.precomputed_shuffle_buffers.is_some() && ivf.centroids.is_none() {
        return Err(Error::index(
            "precomputed_shuffle_buffers requires centroids to be set".to_string(),
        ));
    }

    if ivf.precomputed_shuffle_buffers.is_some() && ivf.precomputed_partitions_file.is_some() {
        return Err(Error::index(
            "precomputed_shuffle_buffers and precomputed_partitions_file are mutually exclusive"
                .to_string(),
        ));
    }

    Ok(())
}

fn sanity_check_params(ivf: &IvfBuildParams, pq: &PQBuildParams) -> Result<()> {
    sanity_check_ivf_params(ivf)?;
    if ivf.precomputed_shuffle_buffers.is_some() && pq.codebook.is_none() {
        return Err(Error::index(
            "precomputed_shuffle_buffers requires codebooks to be set".to_string(),
        ));
    }

    Ok(())
}

/// Build IVF model from the dataset.
///
/// Parameters
/// ----------
/// - *dataset*: Dataset instance
/// - *column*: vector column.
/// - *dim*: vector dimension.
/// - *metric_type*: distance metric type.
/// - *params*: IVF build parameters.
///
/// Returns
/// -------
/// - IVF model.
///
/// Visibility: pub(super) for testing
pub async fn build_ivf_model(
    dataset: &Dataset,
    column: &str,
    dim: usize,
    metric_type: MetricType,
    params: &IvfBuildParams,
    fragment_ids: Option<&[u32]>,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<IvfModel> {
    lance_index::resources::admission::check_unscoped_index_build("IVF training")?;
    build_ivf_model_with_options(
        dataset,
        column,
        dim,
        metric_type,
        params,
        fragment_ids,
        progress,
        IvfTraining::Standalone,
    )
    .await
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum IvfTraining {
    /// A caller training a standalone model needs its loss over the sample.
    Standalone,
    /// The index shuffle measures loss over every row. Training can skip
    /// that extra pass and use the build's pairwise f32 L2 reduction.
    IndexBuild(F32L2Kernel),
}

impl IvfTraining {
    fn f32_l2(self) -> F32L2Kernel {
        match self {
            Self::Standalone => F32L2Kernel::Standard,
            Self::IndexBuild(kernel) => kernel,
        }
    }
}

/// [`build_ivf_model`] that measures the training loss only when
/// the caller requests it. Streaming training always reports its loss.
#[allow(clippy::too_many_arguments)]
#[instrument(level = "debug", skip_all, name = "build_ivf_model")]
pub(crate) async fn build_ivf_model_with_options(
    dataset: &Dataset,
    column: &str,
    dim: usize,
    metric_type: MetricType,
    params: &IvfBuildParams,
    fragment_ids: Option<&[u32]>,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
    training: IvfTraining,
) -> Result<IvfModel> {
    // Checked before supplied centroids skip training, so the request is
    // rejected either way.
    params
        .kmeans_algorithm
        .validate_metric(metric_type, "IVF")?;
    let num_partitions = params.num_partitions.unwrap();
    let centroids = params.centroids.clone();
    if let (Some(centroids), false) = (centroids.as_deref(), params.retrain) {
        info!("Pre-computed IVF centroids is provided, skip IVF training");
        if centroids.values().len() != num_partitions * dim {
            return Err(Error::index(format!(
                "IVF centroids length mismatch: {} != {}",
                centroids.len(),
                num_partitions * dim,
            )));
        }
        return Ok(IvfModel::new(centroids.clone(), None));
    }
    let sample_size_hint = num_partitions * params.sample_rate;

    if let Some(streaming_sample_rate) = params.streaming_sample_rate {
        if streaming_sample_rate == 0 {
            return Err(Error::invalid_input(
                "streaming_sample_rate must be greater than 0".to_string(),
            ));
        }
        if let Some(streaming_coreset_rate) = params.streaming_coreset_rate {
            if streaming_coreset_rate == 0 {
                return Err(Error::invalid_input(
                    "streaming_coreset_rate must be greater than 0".to_string(),
                ));
            }
            if streaming_coreset_rate > params.sample_rate {
                return Err(Error::invalid_input(format!(
                    "streaming_coreset_rate ({streaming_coreset_rate}) must be less than or equal to sample_rate ({})",
                    params.sample_rate
                )));
            }
        }
        if streaming_sample_rate < params.sample_rate {
            info!(
                "Start streaming IVF training. Total sample size: {}, per-step sample size: {}",
                sample_size_hint,
                num_partitions * streaming_sample_rate
            );
            let start = std::time::Instant::now();
            let ivf = train_streaming_ivf_model(
                dataset,
                column,
                dim,
                metric_type,
                params,
                fragment_ids,
                progress,
                training.f32_l2(),
            )
            .await?;
            info!(
                "Trained streaming IVF model in {:02} seconds",
                start.elapsed().as_secs_f32()
            );
            return Ok(ivf);
        }
    }

    let start = std::time::Instant::now();
    info!(
        "Loading training data for IVF. Sample size: {}",
        sample_size_hint
    );
    let training_data =
        maybe_sample_ivf_training_data(dataset, column, sample_size_hint, fragment_ids).await?;
    info!(
        "Finished loading training data in {:02} seconds",
        start.elapsed().as_secs_f32()
    );
    train_ivf_model_from_sample_with_options(training_data, metric_type, params, progress, training)
        .await
}

/// Train an in-memory IVF model from caller-supplied vector samples.
///
/// This uses the same preprocessing, k-means, loss calculation, and progress
/// reporting as [`build_ivf_model`], without reading or sampling a dataset.
/// Cosine vectors are normalized before training with L2. Null vectors, vectors
/// with null components, and non-finite vectors are excluded from training.
/// The caller is responsible for providing a representative sample in random
/// order, especially for hierarchical k-means, which trains on sample prefixes.
/// The trainer may use a subset according to `params.sample_rate`.
///
/// `params.num_partitions` must be set and positive. At least that many valid
/// vectors must remain after preprocessing. Streaming training is unsupported;
/// use [`build_ivf_model`] when `streaming_sample_rate < sample_rate`.
/// Provided centroids are initial seeds and require `params.retrain = true`.
///
/// ```
/// # use arrow_array::{FixedSizeListArray, Float32Array};
/// # use lance_arrow::FixedSizeListArrayExt;
/// # use lance_index::vector::ivf::IvfBuildParams;
/// # use lance_linalg::distance::MetricType;
/// # async fn example() -> lance::Result<()> {
/// let samples = FixedSizeListArray::try_new_from_values(
///     Float32Array::from(vec![0.0, 0.0, 0.1, 0.1, 10.0, 10.0, 10.1, 10.1]),
///     2,
/// )?;
/// let model = lance::index::vector::ivf::train_ivf_model_from_sample(
///     samples,
///     MetricType::L2,
///     &IvfBuildParams::new(2),
///     lance_index::progress::noop_progress(),
/// ).await?;
/// assert_eq!(model.num_partitions(), 2);
/// # Ok(())
/// # }
/// ```
pub async fn train_ivf_model_from_sample(
    training_data: FixedSizeListArray,
    metric_type: MetricType,
    params: &IvfBuildParams,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<IvfModel> {
    lance_index::resources::admission::check_unscoped_index_build("IVF sample training")?;
    train_ivf_model_from_sample_with_options(
        training_data,
        metric_type,
        params,
        progress,
        IvfTraining::Standalone,
    )
    .await
}

async fn train_ivf_model_from_sample_with_options(
    training_data: FixedSizeListArray,
    metric_type: MetricType,
    params: &IvfBuildParams,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
    training: IvfTraining,
) -> Result<IvfModel> {
    let num_partitions = params.num_partitions.filter(|&k| k > 0).ok_or_else(|| {
        Error::invalid_input(format!(
            "num_partitions must be set and positive when training from samples, got {:?}",
            params.num_partitions
        ))
    })?;
    if training_data.value_length() <= 0 {
        return Err(Error::invalid_input(format!(
            "Training vector dimension must be positive, got {}",
            training_data.value_length()
        )));
    }
    if params.sample_rate == 0 || params.max_iters == 0 || params.max_iters > u32::MAX as usize {
        return Err(Error::invalid_input(format!(
            "sample_rate must be positive and max_iters must be in 1..={}, got sample_rate={} and max_iters={}",
            u32::MAX,
            params.sample_rate,
            params.max_iters
        )));
    }
    num_partitions.checked_mul(params.sample_rate).ok_or_else(|| {
        Error::invalid_input(format!(
            "Training sample count overflows usize: num_partitions={num_partitions}, sample_rate={}",
            params.sample_rate
        ))
    })?;
    if params
        .streaming_sample_rate
        .is_some_and(|rate| rate < params.sample_rate)
    {
        return Err(Error::invalid_input(
            "Training from a supplied sample cannot use streaming_sample_rate < sample_rate"
                .to_string(),
        ));
    }
    if !matches!(
        (training_data.value_type(), metric_type),
        (
            DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::Int8,
            MetricType::L2 | MetricType::Cosine | MetricType::Dot
        ) | (DataType::UInt8, MetricType::Hamming)
    ) {
        return Err(Error::invalid_input(format!(
            "Unsupported training sample type {} with metric {}",
            training_data.value_type(),
            metric_type
        )));
    }
    params
        .kmeans_algorithm
        .validate_metric(metric_type, "IVF")?;
    if let Some(centroids) = &params.centroids {
        if !params.retrain {
            return Err(Error::invalid_input(
                "Training from samples with supplied centroids requires retrain=true".to_string(),
            ));
        }
        if centroids.len() != num_partitions
            || centroids.value_length() != training_data.value_length()
        {
            return Err(Error::invalid_input(format!(
                "Initial centroid shape must be {}x{}, got {}x{}",
                num_partitions,
                training_data.value_length(),
                centroids.len(),
                centroids.value_length()
            )));
        }
        let centroid_type = match training_data.value_type() {
            DataType::Int8 => DataType::Float32,
            data_type => data_type,
        };
        if centroids.value_type() != centroid_type
            || filter_finite_training_data(centroids.as_ref().clone())?.len() != num_partitions
        {
            return Err(Error::invalid_input(format!(
                "Initial centroids must contain {num_partitions} finite, non-null {centroid_type} vectors"
            )));
        }
    }
    if params.sample_rate >= 1024 && training_data.value_type() == DataType::Float16 {
        warn!(
            "Large sample_rate ({} >= 1024) for float16 vectors is possible to result in all zeros cluster centroid",
            params.sample_rate
        );
    }

    // If metric type is cosine, normalize the training data, and after this point,
    // treat the metric type as L2.
    let (training_data, mt) = if metric_type == MetricType::Cosine {
        let training_data = normalize_fsl_owned(training_data)?;
        (training_data, MetricType::L2)
    } else {
        (training_data, metric_type)
    };

    // Normalization can produce non-finite values, so filter after preprocessing.
    let training_data = filter_finite_training_data(training_data)?;

    info!("Start to train IVF model");
    let start = std::time::Instant::now();
    let ivf = train_ivf_model(
        params.centroids.clone(),
        &training_data,
        mt,
        params,
        progress,
        training,
    )
    .await?;
    info!(
        "Trained IVF model in {:02} seconds",
        start.elapsed().as_secs_f32()
    );
    Ok(ivf)
}

async fn build_ivf_model_and_pq(
    dataset: &Dataset,
    column: &str,
    metric_type: MetricType,
    ivf_params: &IvfBuildParams,
    pq_params: &PQBuildParams,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<(IvfModel, ProductQuantizer)> {
    sanity_check_params(ivf_params, pq_params)?;

    // `num_partitions` should be set before building the IVF model,
    // we use 32 as the default to avoid panicking, 32 is the default value
    // before we make `num_partitions` optional.
    let num_partitions = ivf_params.num_partitions.unwrap_or(32);
    info!(
        "Building vector index: IVF{},PQ{}, metric={}",
        num_partitions, pq_params.num_sub_vectors, metric_type,
    );

    // sanity check
    get_vector_type(dataset.schema(), column)?;
    let dim = get_vector_dim(dataset.schema(), column)?;

    let ivf_model = build_ivf_model(
        dataset,
        column,
        dim,
        metric_type,
        ivf_params,
        None,
        progress,
    )
    .await?;

    let ivf_residual = if matches!(metric_type, MetricType::Cosine | MetricType::L2) {
        Some(&ivf_model)
    } else {
        None
    };

    let pq = build_pq_model(dataset, column, dim, metric_type, pq_params, ivf_residual).await?;

    Ok((ivf_model, pq))
}

async fn scan_index_field_stream(
    dataset: &Dataset,
    column: &str,
) -> Result<impl RecordBatchStream + Unpin + 'static> {
    let mut scanner = dataset.scan();
    scanner.project(&[column])?;
    scanner.with_row_id();
    scanner.try_into_stream().await
}

pub async fn load_precomputed_partitions_if_available(
    ivf_params: &IvfBuildParams,
) -> Result<Option<HashMap<u64, u32>>> {
    match &ivf_params.precomputed_partitions_file {
        Some(file) => {
            info!("Loading precomputed partitions from file: {}", file);
            let mut builder = DatasetBuilder::from_uri(file);
            if let Some(storage_options) = &ivf_params.storage_options {
                builder = builder.with_storage_options(storage_options.clone());
            }
            let ds = builder.load().await?;
            let stream = ds.scan().try_into_stream().await?;
            Ok(Some(
                load_precomputed_partitions(stream, ds.count_rows(None).await?).await?,
            ))
        }
        None => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn build_ivf_pq_index(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    uuid: Uuid,
    metric_type: MetricType,
    ivf_params: &IvfBuildParams,
    pq_params: &PQBuildParams,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<Vec<IndexFile>> {
    lance_index::resources::admission::check_unscoped_index_build("IVF PQ build")?;
    let (ivf_model, pq) = build_ivf_model_and_pq(
        dataset,
        column,
        metric_type,
        ivf_params,
        pq_params,
        progress,
    )
    .await?;
    let stream = scan_index_field_stream(dataset, column).await?;
    let precomputed_partitions = load_precomputed_partitions_if_available(ivf_params).await?;

    let file = write_ivf_pq_file(
        dataset.table_state.storage.as_ref(),
        dataset.indices_dir(),
        column,
        index_name,
        uuid,
        dataset.version().version,
        ivf_model,
        pq,
        metric_type,
        stream,
        precomputed_partitions,
        ivf_params.shuffle_partition_batches,
        ivf_params.shuffle_partition_concurrency,
        ivf_params.precomputed_shuffle_buffers.clone(),
    )
    .await?;
    Ok(vec![file])
}

/// Build an `IVF_HNSW_PQ` index under `uuid` without committing it.
///
/// This writes the current index format, not the v1 `(0, 2)` files this function
/// used to produce.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::index::DatasetIndexExt;
/// # use lance::index::vector::VectorIndexParams;
/// # use lance_index::IndexType;
/// # use lance_index::vector::{hnsw::builder::HnswBuildParams, ivf::IvfBuildParams, pq::PQBuildParams};
/// # use lance_linalg::distance::MetricType;
/// # async fn replacement(dataset: &mut Dataset) -> Result<()> {
/// let params = VectorIndexParams::with_ivf_hnsw_pq_params(
///     MetricType::L2,
///     IvfBuildParams::new(16),
///     HnswBuildParams::default(),
///     PQBuildParams::new(8, 8),
/// );
/// dataset
///     .create_index(&["vector"], IndexType::Vector, None, &params, false)
///     .await?;
/// # Ok(())
/// # }
/// ```
#[deprecated(
    since = "17.0.0",
    note = "Use `create_index` with `VectorIndexParams::with_ivf_hnsw_pq_params` instead"
)]
#[allow(clippy::too_many_arguments)]
pub async fn build_ivf_hnsw_pq_index(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    uuid: Uuid,
    metric_type: MetricType,
    ivf_params: &IvfBuildParams,
    hnsw_params: &HnswBuildParams,
    pq_params: &PQBuildParams,
) -> Result<()> {
    lance_index::resources::admission::check_unscoped_index_build("IVF HNSW PQ build")?;
    let params = VectorIndexParams::with_ivf_hnsw_pq_params(
        metric_type,
        ivf_params.clone(),
        hnsw_params.clone(),
        pq_params.clone(),
    );
    build_vector_index(
        dataset,
        column,
        index_name,
        uuid,
        &params,
        None,
        lance_index::progress::noop_progress(),
    )
    .await?;
    Ok(())
}

struct RemapPageTask {
    offset: usize,
    length: u32,
    page: Option<Box<dyn VectorIndex>>,
}

impl RemapPageTask {
    fn new(offset: usize, length: u32) -> Self {
        Self {
            offset,
            length,
            page: None,
        }
    }
}

impl RemapPageTask {
    async fn load_and_remap(
        mut self,
        reader: Arc<dyn Reader>,
        index: &IVFIndex,
        mapping: Arc<RowAddrTranslator>,
    ) -> Result<Self> {
        let mut page = index
            .sub_index
            .load(reader, self.offset, self.length as usize)
            .await?;
        page.remap_streaming(&mapping).await?;
        self.page = Some(page);
        Ok(self)
    }

    async fn write(self, writer: &mut dyn Writer, ivf: &mut IvfModel) -> Result<()> {
        let page = self.page.as_ref().expect("Load was not called");
        let page: &PQIndex = page
            .as_any()
            .downcast_ref()
            .expect("Generic index writing not supported yet");
        ivf.offsets.push(writer.tell().await?);
        ivf.lengths
            .push(page.row_ids.as_ref().unwrap().len() as u32);
        let original_pq = transpose(
            page.code.as_ref().unwrap(),
            page.code_bytes_per_vector(),
            page.row_ids.as_ref().unwrap().len(),
        );
        write_pq_partition_payload(
            writer,
            &[&original_pq],
            &[page.row_ids.as_ref().unwrap().as_ref()],
        )
        .await?;
        Ok(())
    }
}

fn generate_remap_tasks(offsets: &[usize], lengths: &[u32]) -> Result<Vec<RemapPageTask>> {
    let mut tasks: Vec<RemapPageTask> = Vec::with_capacity(offsets.len() * 2 + 1);

    for (offset, length) in offsets.iter().zip(lengths.iter()) {
        tasks.push(RemapPageTask::new(*offset, *length));
    }

    Ok(tasks)
}

/// Runs one specialized builder's remap on the heap.
///
/// The eager compaction remap runs under Python's `block_on` on the calling
/// thread, and in CI (dev-profile wheel, opt-level 0) it overflowed the
/// Windows main-thread stack. `remap_index_file_v3` dispatches over an 11-arm
/// match whose arms each await a different monomorphization of
/// `IvfIndexBuilder::remap_with`; without the box the outer future embeds
/// every specialized builder future, and at opt-level 0 each arm's future is
/// also materialized as a separate stack temporary while it is polled. Boxing
/// per arm, in the concrete `Pin<Box<impl Future>>` form (a `dyn Future`
/// trait object would put a `dyn Send` obligation in front of the solver, see
/// `DatasetIndexRemapper::remap_indices`), leaves one pointer per arm
/// on the caller's stack. The builder moves into the heap future too, so the
/// dispatching future does not hold a builder across the await either.
fn remap_boxed<'a, S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    mut builder: IvfIndexBuilder<S, Q>,
    mapping: &'a RowAddrTranslator,
    owned_fragments: Option<&'a RoaringBitmap>,
    shared_budget: Option<Arc<super::bounded_partition_stream::SharedDecodedBudget>>,
) -> Pin<Box<impl Future<Output = Result<Vec<IndexFile>>> + Send + 'a>> {
    Box::pin(async move {
        builder
            .remap_with_budget(mapping.clone(), owned_fragments, shared_budget)
            .await
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn remap_index_file_v3_with_budget(
    dataset: &Dataset,
    new_uuid: &Uuid,
    index: Arc<dyn VectorIndex>,
    mapping: &RowAddrTranslator,
    column: String,
    owned_fragments: Option<&RoaringBitmap>,
    shared_budget: Option<Arc<super::bounded_partition_stream::SharedDecodedBudget>>,
) -> Result<Vec<IndexFile>> {
    let dataset = dataset.clone();
    let index_dir = dataset.indices_dir().join(new_uuid.to_string());
    let (_, element_type) = get_vector_type(dataset.schema(), &column)?;
    match index.sub_index_type() {
        (SubIndexType::Flat, QuantizationType::Flat) => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                remap_boxed(
                    IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                        dataset, column, index_dir, index,
                    )?,
                    mapping,
                    owned_fragments,
                    shared_budget,
                )
                .await
            }
            DataType::UInt8 => {
                remap_boxed(
                    IvfIndexBuilder::<FlatIndex, FlatBinQuantizer>::new_remapper(
                        dataset, column, index_dir, index,
                    )?,
                    mapping,
                    owned_fragments,
                    shared_budget,
                )
                .await
            }
            _ => Err(Error::index(format!(
                "the field type {} is not supported for FLAT index",
                element_type
            ))),
        },
        (SubIndexType::Flat, QuantizationType::Product) => {
            let mut builder = IvfIndexBuilder::<FlatIndex, ProductQuantizer>::new_remapper(
                dataset, column, index_dir, index,
            )?;
            // Only sources of a staging merge name their fragments. That merge
            // reads codes row by row and transposes the merged partitions itself.
            builder.with_transpose(owned_fragments.is_none());
            remap_boxed(builder, mapping, owned_fragments, shared_budget).await
        }
        (SubIndexType::Flat, QuantizationType::Scalar) => {
            remap_boxed(
                IvfIndexBuilder::<FlatIndex, ScalarQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
        (SubIndexType::Flat, QuantizationType::FlatBin) => {
            remap_boxed(
                IvfIndexBuilder::<FlatIndex, FlatBinQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
        (SubIndexType::Flat, QuantizationType::Rabit) => {
            remap_boxed(
                IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
        (SubIndexType::Hnsw, QuantizationType::Flat) => {
            remap_boxed(
                IvfIndexBuilder::<HNSW, FlatQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
        (SubIndexType::Hnsw, QuantizationType::FlatBin) => {
            remap_boxed(
                IvfIndexBuilder::<HNSW, FlatBinQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
        (SubIndexType::Hnsw, QuantizationType::Product) => {
            remap_boxed(
                IvfIndexBuilder::<HNSW, ProductQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }

        (SubIndexType::Hnsw, QuantizationType::Scalar) => {
            remap_boxed(
                IvfIndexBuilder::<HNSW, ScalarQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
        (SubIndexType::Hnsw, QuantizationType::Rabit) => {
            remap_boxed(
                IvfIndexBuilder::<HNSW, RabitQuantizer>::new_remapper(
                    dataset, column, index_dir, index,
                )?,
                mapping,
                owned_fragments,
                shared_budget,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn remap_index_file(
    dataset: &Dataset,
    old_uuid: &Uuid,
    new_uuid: &Uuid,
    old_version: u64,
    index: &IVFIndex,
    mapping: &RowAddrTranslator,
    name: String,
    column: String,
    transforms: Vec<pb::Transform>,
) -> Result<IndexFile> {
    let storage = dataset.table_state.storage.as_ref();
    let old_path = dataset
        .indices_dir()
        .join(old_uuid.to_string())
        .join(INDEX_FILE_NAME);
    let new_path = dataset
        .indices_dir()
        .join(new_uuid.to_string())
        .join(INDEX_FILE_NAME);

    let file_sizes = dataset
        .load_index(old_uuid)
        .await?
        .map(|index| index.file_size_map())
        .unwrap_or_default();
    let reader: Arc<dyn Reader> = open_index_file(storage, &old_path, INDEX_FILE_NAME, &file_sizes)
        .await?
        .into();
    let mut writer = storage.create(&new_path).await?;

    let tasks = generate_remap_tasks(&index.ivf.offsets, &index.ivf.lengths)?;
    let mapping = Arc::new(mapping.clone());

    let mut task_stream = stream::iter(tasks)
        .map(|task| task.load_and_remap(reader.clone(), index, mapping.clone()))
        .buffered(storage.io_parallelism());

    let mut ivf = IvfModel {
        centroids: index.ivf.centroids.clone(),
        offsets: Vec::with_capacity(index.ivf.offsets.len()),
        lengths: Vec::with_capacity(index.ivf.lengths.len()),
        loss: index.ivf.loss,
    };
    while let Some(write_task) = task_stream.try_next().await? {
        write_task.write(writer.as_mut(), &mut ivf).await?;
    }

    let pq_sub_index = index
        .sub_index
        .as_any()
        .downcast_ref::<PQIndex>()
        .ok_or_else(|| Error::not_supported_source("Remapping a non-pq sub-index".into()))?;

    let metadata = IvfPQIndexMetadata {
        name,
        column,
        dimension: index.ivf.dimension() as u32,
        dataset_version: old_version,
        ivf,
        metric_type: index.metric_type,
        pq: pq_sub_index.pq.clone(),
        transforms,
    };

    let metadata = pb::Index::try_from(&metadata)?;
    let pos = writer.write_protobuf(&metadata).await?;
    // TODO: for now the IVF_PQ index file format hasn't been updated, so keep the old version,
    // change it to latest version value after refactoring the IVF_PQ
    writer.write_magics(pos, 0, 1, MAGIC).await?;
    let size_bytes = writer.tell().await? as u64;
    Writer::shutdown(writer.as_mut()).await?;

    Ok(IndexFile {
        path: INDEX_FILE_NAME.to_string(),
        size_bytes,
        file_metadata_size_bytes: None,
    })
}

/// Write the index to the index file.
///
#[allow(clippy::too_many_arguments)]
async fn write_ivf_pq_file(
    storage: &Storage,
    index_dir: Path,
    column: &str,
    index_name: &str,
    uuid: Uuid,
    dataset_version: u64,
    mut ivf: IvfModel,
    pq: ProductQuantizer,
    metric_type: MetricType,
    stream: impl RecordBatchStream + Unpin + 'static,
    precomputed_partitions: Option<HashMap<u64, u32>>,
    shuffle_partition_batches: usize,
    shuffle_partition_concurrency: usize,
    precomputed_shuffle_buffers: Option<(Path, Vec<String>)>,
) -> Result<IndexFile> {
    let path = index_dir
        .clone()
        .join(uuid.to_string())
        .join(INDEX_FILE_NAME);
    let mut writer = storage.create(&path).await?;

    let start = std::time::Instant::now();
    let num_partitions = ivf.num_partitions() as u32;
    builder::build_partitions(
        writer.as_mut(),
        stream,
        column,
        &mut ivf,
        pq.clone(),
        metric_type,
        0..num_partitions,
        precomputed_partitions,
        shuffle_partition_batches,
        shuffle_partition_concurrency,
        precomputed_shuffle_buffers,
    )
    .await?;
    info!("Built IVF partitions: {}s", start.elapsed().as_secs_f32());

    let metadata = IvfPQIndexMetadata {
        name: index_name.to_string(),
        column: column.to_string(),
        dimension: pq.dimension as u32,
        dataset_version,
        metric_type,
        ivf,
        pq,
        transforms: vec![],
    };

    let metadata = pb::Index::try_from(&metadata)?;
    let pos = writer.write_protobuf(&metadata).await?;
    // TODO: for now the IVF_PQ index file format hasn't been updated, so keep the old version,
    // change it to latest version value after refactoring the IVF_PQ
    writer.write_magics(pos, 0, 1, MAGIC).await?;
    let size_bytes = writer.tell().await? as u64;
    Writer::shutdown(writer.as_mut()).await?;

    Ok(IndexFile {
        path: INDEX_FILE_NAME.to_string(),
        size_bytes,
        file_metadata_size_bytes: None,
    })
}

/// Assemble an IVF-PQ index file from precomputed partitions and codes.
///
/// Returns [`Error::NotSupported`] when a process-wide index build policy is
/// installed, before opening the destination or polling the input streams.
pub async fn write_ivf_pq_file_from_existing_index(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    index_id: Uuid,
    mut ivf: IvfModel,
    pq: ProductQuantizer,
    streams: Vec<impl Stream<Item = Result<RecordBatch>>>,
) -> Result<()> {
    lance_index::resources::admission::check_unscoped_index_build("IVF PQ shuffled write")?;
    super::reject_hamming_metric(IndexType::IvfPq, pq.distance_type)?;

    let obj_store = dataset.table_state.storage.as_ref();
    let path = dataset
        .indices_dir()
        .join(index_id.to_string())
        .join("index.idx");
    let mut writer = obj_store.create(&path).await?;
    write_pq_partitions(writer.as_mut(), &mut ivf, Some(streams), None).await?;

    let metadata = IvfPQIndexMetadata::new(
        index_name.to_string(),
        column.to_string(),
        dataset.version().version,
        pq.distance_type,
        ivf,
        pq,
        vec![],
    );

    let metadata = pb::Index::try_from(&metadata)?;
    let pos = writer.write_protobuf(&metadata).await?;
    writer.write_magics(pos, 0, 1, MAGIC).await?;
    Writer::shutdown(writer.as_mut()).await?;

    Ok(())
}

/// Merge one caller-defined group of source segments into a single segment.
/// `coverage_withdrawn` says the caller withdrew unproven fragments from an
/// input's coverage, whose rows the merge must then drop.
pub(crate) async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<TableIndexMetadata>,
    coverage_withdrawn: bool,
) -> Result<TableIndexMetadata> {
    // A lone distributed RQ shard still stores row-major codes. Pack it into a
    // new segment the commit can record, as a merge of several shards would.
    let merge_lone_segment = match segments.as_slice() {
        [segment] => is_row_major_rq_shard(dataset, segment).await?,
        _ => false,
    };
    // The remapper reads the shard through the query opener, which translates
    // addresses through fragment reuse, and writes row addresses; the merger
    // keeps the shard's own identities. So pack with the remapper only on a
    // table with neither fragment reuse nor stable row ids.
    if merge_lone_segment
        && !dataset.manifest.uses_stable_row_ids()
        && crate::index::loading::find_frag_reuse_index_meta(dataset)
            .await?
            .is_none()
    {
        let segment = segments.into_iter().next().unwrap();
        return pack_row_major_rq_shard(dataset, segment, coverage_withdrawn).await;
    }
    let mut row_filters = Vec::with_capacity(segments.len());
    let no_deleted_fragments = RoaringBitmap::new();
    for segment in &segments {
        let owned_fragments = segment.fragment_bitmap.as_ref().ok_or_else(|| {
            Error::index(format!(
                "Segment '{}' is missing fragment coverage",
                segment.uuid
            ))
        })?;
        row_filters.push(
            crate::index::append::build_old_data_filter(
                dataset,
                owned_fragments,
                &no_deleted_fragments,
                false,
            )
            .await?
            .ok_or_else(|| {
                Error::internal("Vector segment ownership filter is missing".to_string())
            })?,
        );
    }
    merge_segments_inner(
        dataset.table_state.storage.as_ref(),
        &dataset.indices_dir(),
        segments,
        None,
        Some(row_filters),
        lance_index::progress::noop_progress(),
        merge_lone_segment,
    )
    .await
}

/// Merge a caller-defined group whose sources may live under different base
/// directories, as a shallow clone's imported segments do.
pub(crate) async fn merge_segments_with_dirs(
    dataset: &Dataset,
    segments: Vec<TableIndexMetadata>,
    source_dirs: Option<&[Path]>,
) -> Result<TableIndexMetadata> {
    let merge_lone_segment = match segments.as_slice() {
        [segment] => is_row_major_rq_shard(dataset, segment).await?,
        _ => false,
    };
    if merge_lone_segment
        && !dataset.manifest.uses_stable_row_ids()
        && crate::index::loading::find_frag_reuse_index_meta(dataset)
            .await?
            .is_none()
    {
        let segment = segments.into_iter().next().unwrap();
        return pack_row_major_rq_shard(dataset, segment, false).await;
    }
    let row_filters = crate::index::merge::vector_merge_row_filters(dataset, &segments).await?;
    merge_segments_inner(
        dataset.table_state.storage.as_ref(),
        &dataset.indices_dir(),
        segments,
        source_dirs,
        row_filters,
        lance_index::progress::noop_progress(),
        merge_lone_segment,
    )
    .await
}

/// Merge staging segments whose remap already removed rows not owned by each
/// source segment.
pub(crate) async fn merge_remapped_segments(
    dataset: &Dataset,
    segments: Vec<TableIndexMetadata>,
) -> Result<TableIndexMetadata> {
    merge_segments_inner(
        dataset.table_state.storage.as_ref(),
        &dataset.indices_dir(),
        segments,
        None,
        None,
        lance_index::progress::noop_progress(),
        false,
    )
    .await
}

/// Merge one caller-defined group of source segments into a single segment and
/// report progress through the provided callback.
#[cfg(test)]
pub(crate) async fn merge_segments_with_progress(
    storage: &Storage,
    indices_dir: &Path,
    segments: Vec<TableIndexMetadata>,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<TableIndexMetadata> {
    let row_filters = segments
        .iter()
        .map(|segment| {
            let to_keep = segment.fragment_bitmap.clone().ok_or_else(|| {
                Error::index(format!(
                    "Segment '{}' is missing fragment coverage",
                    segment.uuid
                ))
            })?;
            Ok(lance_index::scalar::OldIndexDataFilter::Fragments {
                to_keep,
                to_remove: RoaringBitmap::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    merge_segments_inner(
        storage,
        indices_dir,
        segments,
        None,
        Some(row_filters),
        progress,
        false,
    )
    .await
}

async fn merge_segments_inner(
    storage: &Storage,
    indices_dir: &Path,
    segments: Vec<TableIndexMetadata>,
    source_dirs: Option<&[Path]>,
    row_filters: Option<Vec<lance_index::scalar::OldIndexDataFilter>>,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
    merge_lone_segment: bool,
) -> Result<TableIndexMetadata> {
    if segments.is_empty() {
        return Err(Error::index("No segment metadata was provided".to_string()));
    }
    if let Some(aliased) = segments
        .iter()
        .find(|segment| !segment.local_fragment_aliases.is_empty())
    {
        return Err(Error::not_supported(format!(
            "Vector index segment '{}' carries local_fragment_aliases, which IVF merge does not support yet",
            aliased.uuid
        )));
    }
    if segments.len() == 1 && !merge_lone_segment {
        return Ok(segments.into_iter().next().unwrap());
    }

    let mut merged_segment = segments[0].clone();
    let mut fragment_bitmap = RoaringBitmap::new();
    for segment in &segments {
        let source_fragment_bitmap = segment.fragment_bitmap.as_ref().ok_or_else(|| {
            Error::index(format!(
                "Segment '{}' is missing fragment coverage",
                segment.uuid
            ))
        })?;
        fragment_bitmap |= source_fragment_bitmap.clone();
    }
    let mut index_details = crate::index::vector::details::vector_index_details_default();
    for segment in &segments {
        if let Some(details) = segment.index_details.as_deref() {
            let details = details.clone();
            if !details.value.is_empty() {
                index_details = details;
                break;
            }
        }
    }

    let index_version = infer_source_index_version(&segments)?;
    // The result contract carries the oldest source version, because that is
    // the snapshot the merged rows were last known to be complete at. A
    // partial round can finish out of order, so the first source is not
    // necessarily the oldest.
    let oldest_source_version = segments
        .iter()
        .map(|segment| segment.dataset_version)
        .min()
        .unwrap_or(merged_segment.dataset_version);
    let segment_uuid = Uuid::new_v4();
    let final_dir = indices_dir.clone().join(segment_uuid.to_string());
    let files = merge_segments_to_dir(
        storage,
        indices_dir,
        &final_dir,
        &segments,
        source_dirs,
        row_filters.as_deref(),
        None,
        progress,
    )
    .await?;
    merged_segment = TableIndexMetadata {
        uuid: segment_uuid,
        fragment_bitmap: Some(fragment_bitmap),
        index_details: Some(Arc::new(index_details)),
        index_version,
        created_at: Some(chrono::Utc::now()),
        base_id: None,
        files: Some(files),
        clustering_id: None,
        metadata: Default::default(),
        dataset_version: oldest_source_version,
        ..merged_segment
    };
    Ok(merged_segment)
}

/// Whether `segment` is an IVF_RQ shard still holding row-major codes. HNSW
/// variants are left out: a lone HNSW shard keeps its graph as built.
async fn is_row_major_rq_shard(dataset: &Dataset, segment: &TableIndexMetadata) -> Result<bool> {
    use lance_index::pb::vector_index_details::Compression;

    let is_ivf_rq = match segment.index_details.as_deref() {
        Some(details) => super::details::decode_vector_details(details)
            .ok()
            .flatten()
            .is_some_and(|details| {
                details.hnsw_index_config.is_none()
                    && matches!(details.compression, Some(Compression::Rq(_)))
            }),
        None => false,
    };
    // A segment in another base is not this dataset's to rewrite.
    if !is_ivf_rq || segment.base_id.is_some() {
        return Ok(false);
    }
    let Some(auxiliary_file) = segment
        .files
        .iter()
        .flatten()
        .find(|file| file.path == INDEX_AUXILIARY_FILE_NAME)
    else {
        return Ok(false);
    };
    let aux_path = dataset
        .indices_dir()
        .join(segment.uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    lance_index::vector::distributed::index_merger::rq_shard_stores_row_major_codes(
        &dataset.table_state.storage,
        &aux_path,
        auxiliary_file.size_bytes,
    )
    .await
}

/// Packs a lone row-major RQ shard with the remapper that rewrites committed
/// segments, so it gets their layout. If coverage was withdrawn, rows outside
/// the remaining coverage are dropped.
async fn pack_row_major_rq_shard(
    dataset: &Dataset,
    mut segment: TableIndexMetadata,
    coverage_withdrawn: bool,
) -> Result<TableIndexMetadata> {
    let field_id = *segment
        .fields
        .first()
        .ok_or_else(|| Error::index(format!("Segment '{}' is missing field ids", segment.uuid)))?;
    let column = dataset.schema().field_path(field_id)?;
    let index = dataset
        .open_vector_index_from_metadata(&column, &segment, &NoOpMetricsCollector)
        .await?;
    let keep_fragments = segment
        .fragment_bitmap
        .as_ref()
        .filter(|_| coverage_withdrawn);
    let uuid = Uuid::new_v4();
    let identity = RowAddrTranslator::sync(RowAddrRemap::empty());
    let files = remap_index_file_v3_with_budget(
        dataset,
        &uuid,
        index,
        &identity,
        column,
        keep_fragments,
        None,
    )
    .await?;
    segment.uuid = uuid;
    segment.files = Some(files);
    segment.created_at = Some(chrono::Utc::now());
    Ok(segment)
}

/// Merge the selected input segments into `final_dir`.
///
/// The caller defines the source segment group explicitly. This helper reads
/// those input segments directly from `indices/<segment_uuid>/` and writes the
/// merged auxiliary/index files into `final_dir`.
#[allow(clippy::too_many_arguments)]
async fn merge_segments_to_dir(
    storage: &Storage,
    indices_dir: &Path,
    final_dir: &Path,
    segments: &[TableIndexMetadata],
    source_dirs: Option<&[Path]>,
    row_filters: Option<&[lance_index::scalar::OldIndexDataFilter]>,
    _requested_index_type: Option<IndexType>,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<Vec<IndexFile>> {
    reset_final_segment_dir(storage, final_dir).await?;

    debug_assert!(!segments.is_empty(), "merge helper needs a source segment");

    // `source_dirs` already point at each segment directory; the fallback
    // derives that from the shared index root.
    let source_dir_for = |index: usize, segment: &TableIndexMetadata| {
        source_dirs.map_or_else(
            || indices_dir.clone().join(segment.uuid.to_string()),
            |dirs| dirs[index].clone(),
        )
    };
    let aux_paths = segments
        .iter()
        .enumerate()
        .map(|(index, segment)| source_dir_for(index, segment).join(INDEX_AUXILIARY_FILE_NAME))
        .collect::<Vec<_>>();
    let source_index_paths = segments
        .iter()
        .enumerate()
        .map(|(index, segment)| source_dir_for(index, segment).join(INDEX_FILE_NAME))
        .collect::<Vec<_>>();
    let auxiliary_file = if let Some(row_filters) = row_filters {
        lance_index::vector::distributed::index_merger::merge_partial_vector_auxiliary_files_with_row_filters(
            storage,
            &aux_paths,
            final_dir,
            row_filters,
            progress.clone(),
        )
        .await?
    } else {
        lance_index::vector::distributed::index_merger::merge_partial_vector_auxiliary_files(
            storage,
            &aux_paths,
            final_dir,
            progress.clone(),
        )
        .await?
    };
    let index_file = write_root_vector_index_from_auxiliary(
        storage,
        final_dir,
        None,
        &source_index_paths,
        progress.clone(),
    )
    .await?;

    Ok(vec![auxiliary_file, index_file])
}

fn infer_source_index_version(group: &[TableIndexMetadata]) -> Result<i32> {
    debug_assert!(!group.is_empty());
    let first = group[0].index_version;
    if group.iter().any(|segment| segment.index_version != first) {
        return Err(Error::index(
            "Distributed vector segments must all have the same index version".to_string(),
        ));
    }
    Ok(first)
}

/// Best-effort reset of one target directory before rewriting it.
async fn reset_final_segment_dir(storage: &Storage, final_dir: &Path) -> Result<()> {
    match storage.remove_dir_all(final_dir.clone()).await {
        Ok(()) => {}
        Err(lance_io::storage::Error::NotFound { .. }) => {}
        Err(err) => return Err(err.into()),
    }
    Ok(())
}

pub(crate) async fn write_root_vector_index_from_auxiliary(
    storage: &Storage,
    index_dir: &Path,
    requested_index_type: Option<IndexType>,
    centroid_source_index_paths: &[Path],
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<IndexFile> {
    let aux_path = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
    let scheduler = ScanScheduler::new(
        Arc::new(storage.clone()),
        SchedulerConfig::max_bandwidth(storage),
    );
    let fh = scheduler
        .open_file(&aux_path, &CachedFileSize::unknown())
        .await?;
    let aux_reader = V2Reader::try_open(
        fh,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        V2ReaderOptions::default(),
    )
    .await?;

    let meta = aux_reader.metadata();
    // Inherit file format version from the unified auxiliary (which inherited it from shards)
    let format_version = meta.version();
    let ivf_buf_idx: u32 = meta
        .file_schema
        .metadata
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index("IVF meta missing in unified auxiliary".to_string()))?
        .parse()
        .map_err(|_| Error::index("IVF index parse error".to_string()))?;

    let raw_ivf_bytes = aux_reader.read_global_buffer(ivf_buf_idx).await?;
    let mut pb_ivf: lance_index::pb::Ivf = Message::decode(raw_ivf_bytes.clone())?;

    // If the unified IVF metadata does not contain centroids, try to source them
    // from one of the shard index files that fed this merge.
    if pb_ivf.centroids_tensor.is_none() {
        for partial_index_path in centroid_source_index_paths {
            if !storage.exists(partial_index_path).await? {
                continue;
            }
            let fh = scheduler
                .open_file(partial_index_path, &CachedFileSize::unknown())
                .await?;
            let partial_reader = V2Reader::try_open(
                fh,
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                V2ReaderOptions::default(),
            )
            .await?;
            let partial_meta = partial_reader.metadata();
            if let Some(ivf_idx_str) = partial_meta.file_schema.metadata.get(IVF_METADATA_KEY)
                && let Ok(ivf_idx) = ivf_idx_str.parse::<u32>()
            {
                let partial_ivf_bytes = partial_reader.read_global_buffer(ivf_idx).await?;
                let partial_pb_ivf: lance_index::pb::Ivf = Message::decode(partial_ivf_bytes)?;
                if partial_pb_ivf.centroids_tensor.is_some() {
                    pb_ivf.centroids_tensor = partial_pb_ivf.centroids_tensor;
                    break;
                }
            }
        }
    }

    let ivf_model: IvfModel = IvfModel::try_from(pb_ivf.clone())?;
    let nlist = ivf_model.num_partitions();
    let ivf_bytes = pb_ivf.encode_to_vec().into();

    // Determine index metadata JSON from auxiliary or requested index type.
    let mut idx_meta: IndexMetadata =
        if let Some(idx_json) = meta.file_schema.metadata.get(INDEX_METADATA_SCHEMA_KEY) {
            serde_json::from_str(idx_json)?
        } else {
            let dt = meta
                .file_schema
                .metadata
                .get(DISTANCE_TYPE_KEY)
                .cloned()
                .unwrap_or_else(|| "l2".to_string());
            let index_type = requested_index_type.ok_or_else(|| {
                Error::index(
                    "Index type must be provided when auxiliary metadata is missing index metadata"
                        .to_string(),
                )
            })?;
            IndexMetadata {
                index_type: index_type.to_string(),
                distance_type: dt,
            }
        };
    if let Some(source_hnsw_index_metadata) =
        read_hnsw_index_metadata_from_sources(storage, &scheduler, centroid_source_index_paths)
            .await?
    {
        if idx_meta.index_type.starts_with("IVF_HNSW")
            && !index_metadata_eq(&idx_meta, &source_hnsw_index_metadata)
        {
            return Err(Error::invalid_input(format!(
                "HNSW index metadata mismatch while merging index segments: expected {:?}, got {:?}",
                idx_meta, source_hnsw_index_metadata
            )));
        }
        idx_meta = source_hnsw_index_metadata;
    }

    // Write root index.idx via V2 writer so downstream opens through v2 path.
    let index_path = index_dir.clone().join(INDEX_FILE_NAME);
    let obj_writer = storage.create(&index_path).await?;
    progress
        .stage_start("write_root_index", Some(1), "files")
        .await?;

    // Schema for HNSW sub-index: include neighbors/dist fields; empty batch is fine.
    let arrow_schema = HNSW::schema();
    let schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref())?;
    let mut v2_writer = file_versions::create_writer(
        format_version,
        obj_writer,
        schema,
        V2WriterOptions::default(),
    )?;

    // For HNSW variants, attach per-partition metadata list; for FLAT-based
    // variants, attach minimal placeholder metadata.
    let is_hnsw = idx_meta.index_type.starts_with("IVF_HNSW");
    let is_flat_based = matches!(
        idx_meta.index_type.as_str(),
        "IVF_FLAT" | "IVF_PQ" | "IVF_SQ" | "IVF_RQ"
    );

    if is_hnsw {
        let hnsw_params =
            read_hnsw_build_params_from_sources(storage, &scheduler, centroid_source_index_paths)
                .await?;
        write_hnsw_root_index_from_auxiliary(
            &mut v2_writer,
            &aux_reader,
            &ivf_model,
            &hnsw_params,
            &idx_meta,
            progress.clone(),
        )
        .await?;
    } else {
        // Attach precise index metadata (type + distance).
        let index_meta_json = serde_json::to_string(&idx_meta)?;
        v2_writer.add_schema_metadata(INDEX_METADATA_SCHEMA_KEY, &index_meta_json);

        // Add IVF protobuf as a global buffer and reference via IVF_METADATA_KEY.
        let pos = v2_writer.add_global_buffer(ivf_bytes).await?;
        v2_writer.add_schema_metadata(IVF_METADATA_KEY, pos.to_string());

        if is_flat_based {
            let meta_vec: Vec<String> = (0..nlist).map(|_| "{}".to_string()).collect();
            let meta_vec_json = serde_json::to_string(&meta_vec)?;
            v2_writer.add_schema_metadata("lance:flat", meta_vec_json);
        }

        let empty_batch = RecordBatch::new_empty(arrow_schema);
        v2_writer.write_batch(&empty_batch).await?;
    }

    // Propagate vector norm stats onto the synthesized root `index.idx` (both
    // HNSW and flat-based variants) ONLY when `auxiliary.idx` carries valid
    // stats AND every source shard `index.idx` verifies matching bounds/moments.
    if idx_meta.distance_type.eq_ignore_ascii_case("dot")
        && let Some(aux_stats) = VectorNormStats::try_parse_metadata(&meta.file_schema.metadata)
        && verify_root_norm_stats_against_sources(
            storage,
            &scheduler,
            centroid_source_index_paths,
            &aux_stats,
            ivf_model.num_rows(),
        )
        .await?
    {
        v2_writer.add_schema_metadata(IVF_VECTOR_NORM_STATS_KEY, aux_stats.to_metadata_json()?);
    }

    let result = v2_writer.finish_with_metadata_size().await?;
    progress.stage_progress("write_root_index", 1).await?;
    progress.stage_complete("write_root_index").await?;

    Ok(IndexFile {
        path: INDEX_FILE_NAME.to_string(),
        size_bytes: result.summary().size_bytes,
        file_metadata_size_bytes: Some(result.metadata_size_bytes()),
    })
}

async fn verify_root_norm_stats_against_sources(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    source_index_paths: &[Path],
    aux_stats: &VectorNormStats,
    final_rows: u64,
) -> Result<bool> {
    if source_index_paths.is_empty() || final_rows == 0 {
        return Ok(false);
    }
    let mut source_stats: Vec<Option<VectorNormStats>> =
        Vec::with_capacity(source_index_paths.len());
    for partial_index_path in source_index_paths {
        let partial_aux_path = partial_index_path
            .parent()
            .unwrap_or_default()
            .join(INDEX_AUXILIARY_FILE_NAME);
        if !storage.exists(&partial_aux_path).await? {
            return Ok(false);
        }
        let aux_fh = scheduler
            .open_file(&partial_aux_path, &CachedFileSize::unknown())
            .await?;
        let partial_aux_reader = V2Reader::try_open(
            aux_fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?;
        let Some(aux_ivf_idx) = partial_aux_reader
            .metadata()
            .file_schema
            .metadata
            .get(IVF_METADATA_KEY)
        else {
            return Ok(false);
        };
        let aux_ivf_idx: u32 = aux_ivf_idx
            .parse()
            .map_err(|_| Error::index("IVF index parse error".to_string()))?;
        let aux_ivf_bytes = partial_aux_reader.read_global_buffer(aux_ivf_idx).await?;
        let aux_pb_ivf: lance_index::pb::Ivf = Message::decode(aux_ivf_bytes)?;
        let shard_rows: u64 = aux_pb_ivf.lengths.iter().map(|&l| u64::from(l)).sum();
        if shard_rows == 0 {
            continue;
        }
        if !storage.exists(partial_index_path).await? {
            return Ok(false);
        }
        let fh = scheduler
            .open_file(partial_index_path, &CachedFileSize::unknown())
            .await?;
        let partial_reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?;
        let idx_stats =
            VectorNormStats::try_parse_metadata(&partial_reader.metadata().file_schema.metadata);
        let partial_aux_stats = VectorNormStats::try_parse_metadata(
            &partial_aux_reader.metadata().file_schema.metadata,
        );
        let verified = match (idx_stats, partial_aux_stats) {
            (Some(s_idx), Some(s_aux))
                if s_idx.approx_eq(&s_aux) && s_idx.count.is_none_or(|c| c == shard_rows) =>
            {
                Some(s_idx)
            }
            _ => None,
        };
        source_stats.push(verified);
    }
    let Some(expected) =
        reconcile_vector_norm_stats(&source_stats, final_rows, aux_stats.count.is_some())
    else {
        return Ok(false);
    };
    Ok(expected.approx_eq(aux_stats))
}

async fn read_hnsw_index_metadata_from_sources(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    source_index_paths: &[Path],
) -> Result<Option<IndexMetadata>> {
    let mut index_metadata: Option<IndexMetadata> = None;

    for source_index_path in source_index_paths {
        if !storage.exists(source_index_path).await? {
            continue;
        }

        let fh = scheduler
            .open_file(source_index_path, &CachedFileSize::unknown())
            .await?;
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?;
        let Some(metadata_json) = reader
            .metadata()
            .file_schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
        else {
            continue;
        };
        let metadata: IndexMetadata = serde_json::from_str(metadata_json)?;
        if !metadata.index_type.starts_with("IVF_HNSW") {
            continue;
        }

        if let Some(index_metadata) = index_metadata.as_ref() {
            if !index_metadata_eq(index_metadata, &metadata) {
                return Err(Error::invalid_input(format!(
                    "HNSW index metadata mismatch while merging index segments: \
                     expected {:?}, got {:?} in {}",
                    index_metadata, metadata, source_index_path
                )));
            }
        } else {
            index_metadata = Some(metadata);
        }
    }

    Ok(index_metadata)
}

fn index_metadata_eq(left: &IndexMetadata, right: &IndexMetadata) -> bool {
    left.index_type == right.index_type && left.distance_type == right.distance_type
}

async fn read_hnsw_build_params_from_sources(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    source_index_paths: &[Path],
) -> Result<HnswBuildParams> {
    let mut build_params: Option<HnswBuildParams> = None;

    for source_index_path in source_index_paths {
        if !storage.exists(source_index_path).await? {
            continue;
        }

        let fh = scheduler
            .open_file(source_index_path, &CachedFileSize::unknown())
            .await?;
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await?;
        let Some(metadata_json) = reader
            .metadata()
            .file_schema
            .metadata
            .get(HNSW_METADATA_KEY)
        else {
            continue;
        };
        let partition_metadata: Vec<String> = serde_json::from_str(metadata_json)?;
        for metadata in partition_metadata {
            if metadata.is_empty() {
                continue;
            }
            let metadata: HnswMetadata = serde_json::from_str(&metadata)?;
            if let Some(build_params) = build_params.as_ref() {
                if !hnsw_build_params_eq(build_params, &metadata.params) {
                    return Err(Error::invalid_input(format!(
                        "HNSW build parameters mismatch while merging index segments: \
                         expected {:?}, got {:?} in {}",
                        build_params, metadata.params, source_index_path
                    )));
                }
            } else {
                build_params = Some(metadata.params);
            }
        }
    }

    Ok(build_params.unwrap_or_default())
}

fn hnsw_build_params_eq(left: &HnswBuildParams, right: &HnswBuildParams) -> bool {
    left.max_level == right.max_level
        && left.m == right.m
        && left.ef_construction == right.ef_construction
        && left.prefetch_distance == right.prefetch_distance
}

async fn write_hnsw_root_index_from_auxiliary(
    writer: &mut V2Writer,
    aux_reader: &V2Reader,
    aux_ivf: &IvfModel,
    hnsw_params: &HnswBuildParams,
    index_metadata: &IndexMetadata,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
) -> Result<()> {
    let mut index_ivf = if let Some(centroids) = aux_ivf.centroids.clone() {
        IvfModel::new(centroids, aux_ivf.loss)
    } else {
        IvfModel::empty()
    };
    let distance_type = DistanceType::try_from(index_metadata.distance_type.as_str())?;
    let mut partition_index_metadata = Vec::with_capacity(aux_ivf.num_partitions());
    // Read once: a dense rotation is a large global buffer.
    let rq_metadata = match index_metadata.index_type.as_str() {
        "IVF_HNSW_RQ" => Some(read_rq_storage_metadata(aux_reader).await?),
        _ => None,
    };

    progress
        .stage_start(
            "rebuild_hnsw_graph",
            Some(aux_ivf.num_partitions() as u64),
            "partitions",
        )
        .await?;

    for partition_id in 0..aux_ivf.num_partitions() {
        let row_range = aux_ivf.row_range(partition_id);
        if row_range.is_empty() {
            index_ivf.add_partition(0);
            partition_index_metadata.push(String::new());
            progress
                .stage_progress("rebuild_hnsw_graph", partition_id as u64 + 1)
                .await?;
            continue;
        }

        let batch = read_v2_partition_batch(aux_reader, row_range).await?;
        let hnsw = build_hnsw_from_storage_batch(
            &index_metadata.index_type,
            batch,
            aux_reader,
            distance_type,
            hnsw_params,
            rq_metadata.as_ref().zip(aux_ivf.centroid(partition_id)),
        )
        .await?;
        let index_batch = hnsw.to_batch()?;

        writer.write_batch(&index_batch).await?;
        index_ivf.add_partition(index_batch.num_rows() as u32);
        partition_index_metadata.push(serde_json::to_string(&hnsw.metadata())?);
        progress
            .stage_progress("rebuild_hnsw_graph", partition_id as u64 + 1)
            .await?;
    }

    progress.stage_complete("rebuild_hnsw_graph").await?;

    write_hnsw_index_metadata(writer, &index_ivf, distance_type, index_metadata).await?;
    writer.add_schema_metadata(
        HNSW_METADATA_KEY,
        serde_json::to_string(&partition_index_metadata)?,
    );

    Ok(())
}

async fn read_v2_partition_batch(reader: &V2Reader, range: Range<usize>) -> Result<RecordBatch> {
    let schema = Arc::new(reader.schema().as_ref().into());
    let stream = reader
        .read_stream(
            ReadBatchParams::Range(range),
            u32::MAX,
            4,
            FilterExpression::no_filter(),
        )
        .await?;
    let batches = stream.try_collect::<Vec<_>>().await?;
    if batches.is_empty() {
        Ok(RecordBatch::new_empty(schema))
    } else {
        Ok(concat_batches(&schema, batches.iter())?)
    }
}

async fn build_hnsw_from_storage_batch(
    index_type: &str,
    batch: RecordBatch,
    aux_reader: &V2Reader,
    distance_type: DistanceType,
    hnsw_params: &HnswBuildParams,
    rq: Option<(&RabitQuantizationMetadata, ArrayRef)>,
) -> Result<HNSW> {
    match index_type {
        "IVF_HNSW_FLAT" => {
            let metadata = read_storage_metadata::<FlatMetadata>(aux_reader, "")?;
            let vector_type = batch
                .column_by_name(FLAT_COLUMN)
                .ok_or_else(|| {
                    Error::index(format!(
                        "{FLAT_COLUMN} column missing from HNSW_FLAT storage"
                    ))
                })?
                .as_fixed_size_list()
                .value_type();
            if vector_type == DataType::UInt8 && distance_type == DistanceType::Hamming {
                let storage =
                    FlatBinStorage::try_from_batch(batch, &metadata, distance_type, None)?;
                HNSW::index_vectors(&storage, hnsw_params.clone())
            } else {
                let storage =
                    FlatFloatStorage::try_from_batch(batch, &metadata, distance_type, None)?
                        .with_f32_l2(F32L2Kernel::FourAccumulators);
                HNSW::index_vectors(&storage, hnsw_params.clone())
            }
        }
        "IVF_HNSW_PQ" => {
            let metadata = read_pq_storage_metadata(aux_reader).await?;
            let storage =
                ProductQuantizationStorage::try_from_batch(batch, &metadata, distance_type, None)?;
            HNSW::index_vectors(&storage, hnsw_params.clone())
        }
        "IVF_HNSW_SQ" => {
            let metadata =
                read_storage_metadata::<ScalarQuantizationMetadata>(aux_reader, SQ_METADATA_KEY)?;
            let storage =
                ScalarQuantizationStorage::try_from_batch(batch, &metadata, distance_type, None)?;
            HNSW::index_vectors(&storage, hnsw_params.clone())
        }
        "IVF_HNSW_RQ" => {
            let (metadata, centroid) = rq
                .ok_or_else(|| Error::index("IVF_HNSW_RQ graph rebuild needs the IVF centroids"))?;
            let storage =
                RabitQuantizationStorage::try_from_batch(batch, metadata, distance_type, None)?
                    .with_centroid(centroid.as_ref())?;
            HNSW::index_vectors(&storage, hnsw_params.clone())
        }
        other => Err(Error::index(format!(
            "Cannot rebuild HNSW graph for unsupported index type {other}"
        ))),
    }
}

async fn write_hnsw_index_metadata(
    writer: &mut V2Writer,
    ivf: &IvfModel,
    distance_type: DistanceType,
    index_metadata: &IndexMetadata,
) -> Result<()> {
    let pb_ivf: lance_index::pb::Ivf = ivf.try_into()?;
    let pos = writer
        .add_global_buffer(pb_ivf.encode_to_vec().into())
        .await?;
    writer.add_schema_metadata(IVF_METADATA_KEY, pos.to_string());
    writer.add_schema_metadata(
        INDEX_METADATA_SCHEMA_KEY,
        serde_json::to_string(&IndexMetadata {
            index_type: index_metadata.index_type.clone(),
            distance_type: distance_type.to_string(),
        })?,
    );
    Ok(())
}

async fn read_pq_storage_metadata(reader: &V2Reader) -> Result<ProductQuantizationMetadata> {
    let mut metadata =
        read_storage_metadata::<ProductQuantizationMetadata>(reader, PQ_METADATA_KEY)?;
    if metadata.codebook.is_none() {
        let tensor_bytes = reader
            .read_global_buffer(metadata.codebook_position as u32)
            .await?;
        let codebook_tensor: lance_index::pb::Tensor = Message::decode(tensor_bytes)?;
        metadata.codebook = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
    }
    Ok(metadata)
}

/// An `IVF_HNSW_RQ` auxiliary file's RQ metadata, with the dense rotation loaded.
async fn read_rq_storage_metadata(reader: &V2Reader) -> Result<RabitQuantizationMetadata> {
    let mut metadata =
        read_storage_metadata::<RabitQuantizationMetadata>(reader, RABIT_METADATA_KEY)?;
    // A dense rotation lives in a global buffer, not in the JSON.
    if metadata.rotate_mat.is_none()
        && let Some(position) = metadata.buffer_index()
    {
        metadata.parse_buffer(reader.read_global_buffer(position).await?)?;
    }
    Ok(metadata)
}

fn read_storage_metadata<T>(reader: &V2Reader, storage_metadata_key: &str) -> Result<T>
where
    T: serde::de::DeserializeOwned,
{
    if !storage_metadata_key.is_empty()
        && let Some(metadata) = reader
            .metadata()
            .file_schema
            .metadata
            .get(storage_metadata_key)
    {
        return Ok(serde_json::from_str(metadata)?);
    }

    let storage_metadata = reader
        .metadata()
        .file_schema
        .metadata
        .get(STORAGE_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{STORAGE_METADATA_KEY} missing from storage file")))?;
    let metadata_entries: Vec<String> = serde_json::from_str(storage_metadata)?;
    let metadata = metadata_entries.first().ok_or_else(|| {
        Error::index(format!(
            "{STORAGE_METADATA_KEY} did not contain any storage metadata entries"
        ))
    })?;
    Ok(serde_json::from_str(metadata)?)
}

async fn do_train_ivf_model<T: ArrowPrimitiveType>(
    centroids: Option<Arc<FixedSizeListArray>>,
    data: &PrimitiveArray<T>,
    dimension: usize,
    metric_type: MetricType,
    params: &IvfBuildParams,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
    training: IvfTraining,
) -> Result<IvfModel>
where
    <T as ArrowPrimitiveType>::Native: Dot + L2 + Normalize,
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    const REDOS: usize = 1;
    let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<u64>();
    let progress_worker = {
        let progress = progress.clone();
        lance_core::utils::tokio::spawn(async move {
            while let Some(iter) = progress_rx.recv().await {
                progress.stage_progress("train_ivf", iter).await?;
            }
            Result::Ok(())
        })
    };

    let on_progress: Arc<dyn Fn(u32, u32) + Send + Sync> = {
        let progress_tx = progress_tx.clone();
        let cumulative_iters = std::sync::atomic::AtomicU64::new(0);
        Arc::new(move |_iter: u32, _max_iters: u32| {
            // Track cumulative iterations across all kmeans runs in this stage
            // (flat and hierarchical both invoke the callback per-iteration).
            let total = cumulative_iters.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            // Non-blocking send from sync kmeans loop into async progress worker.
            let _ = progress_tx.send(total);
        })
    };
    let kmeans_params = KMeansParams::new(centroids, params.max_iters as u32, REDOS, metric_type)
        .with_balance_factor(1.0)
        .with_hierarchical_node_algorithm(params.kmeans_algorithm.clone())
        .with_on_progress(on_progress);
    let data = data.clone();
    let num_partitions = params.num_partitions.unwrap_or(32);
    let sample_rate = params.sample_rate;
    let training_span = tracing::info_span!("train IVF kmeans");
    let model = spawn_cpu(move || {
        training_span.in_scope(|| {
            let kmeans = lance_index::vector::kmeans::train_kmeans_with_l2::<T>(
                &data,
                kmeans_params,
                dimension,
                num_partitions,
                sample_rate,
                training.f32_l2(),
            )?;
            let loss = match training {
                IvfTraining::Standalone => {
                    let training_data = FixedSizeListArray::try_new_from_values(
                        Arc::new(data) as ArrayRef,
                        dimension as i32,
                    )?;
                    Some(kmeans.compute_loss(&training_data)?)
                }
                IvfTraining::IndexBuild(_) => None,
            };
            Ok(IvfModel::new(
                FixedSizeListArray::try_new_from_values(kmeans.centroids, dimension as i32)?,
                loss,
            ))
        })
    })
    .await;
    drop(progress_tx);
    progress_worker.await??;
    model
}

/// Given `drawn_offsets`, the chunk takes only rows absent from that set and
/// stops drawing once the set holds the paired number of offsets.
async fn sample_ivf_training_chunk(
    dataset: &Dataset,
    column: &str,
    sample_size_hint: usize,
    metric_type: MetricType,
    fragment_ids: Option<&[u32]>,
    drawn_offsets: Option<(&Arc<Mutex<RoaringTreemap>>, usize)>,
) -> Result<(FixedSizeListArray, MetricType)> {
    let training_data = match drawn_offsets {
        Some((drawn_offsets, max_drawn)) => {
            sample_unseen_training_data(
                dataset,
                column,
                sample_size_hint,
                fragment_ids,
                drawn_offsets.clone(),
                max_drawn,
            )
            .await?
        }
        None => {
            maybe_sample_ivf_training_data(dataset, column, sample_size_hint, fragment_ids).await?
        }
    };
    let (training_data, mt) = if metric_type == MetricType::Cosine {
        let training_data = normalize_fsl_owned(training_data)?;
        (training_data, MetricType::L2)
    } else {
        (training_data, metric_type)
    };
    Ok((filter_finite_training_data(training_data)?, mt))
}

#[derive(Debug, Clone)]
struct FixedIvfTrainingRanges {
    ranges: Vec<Range<u64>>,
    num_rows: usize,
}

impl FixedIvfTrainingRanges {
    fn new(ranges: Vec<Range<u64>>) -> Self {
        let num_rows = ranges.iter().map(range_len).sum();
        Self { ranges, num_rows }
    }

    fn num_rows(&self) -> usize {
        self.num_rows
    }

    fn chunk(&self, row_offset: usize, row_count: usize) -> Vec<Range<u64>> {
        if row_count == 0 || row_offset >= self.num_rows {
            return Vec::new();
        }

        let mut remaining_skip = row_offset;
        let mut remaining_take = row_count.min(self.num_rows - row_offset);
        let mut chunk = Vec::new();
        for range in &self.ranges {
            let range_len = range_len(range);
            if remaining_skip >= range_len {
                remaining_skip -= range_len;
                continue;
            }

            let start = range.start + remaining_skip as u64;
            let available = range_len - remaining_skip;
            let take = available.min(remaining_take);
            chunk.push(start..start + take as u64);
            remaining_take -= take;
            remaining_skip = 0;
            if remaining_take == 0 {
                break;
            }
        }
        chunk
    }
}

fn range_len(range: &Range<u64>) -> usize {
    (range.end - range.start) as usize
}

const DEFAULT_STREAMING_IVF_TAKE_RANGE_ROWS: usize = 8192;
const DEFAULT_STREAMING_IVF_PREFETCH_DEPTH: usize = 1;
const DEFAULT_STREAMING_IVF_PROGRESS_INTERVAL: u64 = 128;
const STREAMING_IVF_PREFETCH_DEPTH_ENV: &str = "LANCE_STREAMING_IVF_PREFETCH_DEPTH";
const STREAMING_IVF_TAKE_RANGE_ROWS_ENV: &str = "LANCE_STREAMING_IVF_TAKE_RANGE_ROWS";
const STREAMING_IVF_PROGRESS_INTERVAL_ENV: &str = "LANCE_STREAMING_IVF_PROGRESS_INTERVAL";

fn streaming_ivf_prefetch_depth() -> usize {
    std::env::var(STREAMING_IVF_PREFETCH_DEPTH_ENV)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|depth| *depth > 0)
        .unwrap_or(DEFAULT_STREAMING_IVF_PREFETCH_DEPTH)
}

fn streaming_ivf_take_range_rows(byte_width: usize) -> usize {
    std::env::var(STREAMING_IVF_TAKE_RANGE_ROWS_ENV)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|rows| *rows > 0)
        .unwrap_or_else(|| match super::builder::constrained_vector_batch_bytes() {
            Some(batch_bytes) => {
                (batch_bytes / byte_width.max(1)).clamp(1, DEFAULT_STREAMING_IVF_TAKE_RANGE_ROWS)
            }
            None => DEFAULT_STREAMING_IVF_TAKE_RANGE_ROWS,
        })
}

fn streaming_ivf_progress_interval() -> u64 {
    std::env::var(STREAMING_IVF_PROGRESS_INTERVAL_ENV)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|interval| *interval > 0)
        .unwrap_or(DEFAULT_STREAMING_IVF_PROGRESS_INTERVAL)
}

fn should_report_streaming_ivf_progress(total: u64, interval: u64) -> bool {
    total == 1 || total.is_multiple_of(interval.max(1))
}

fn split_ranges_by_row_count(ranges: &[Range<u64>], max_rows: usize) -> Vec<Range<u64>> {
    let max_rows = max_rows.max(1) as u64;
    let mut split = Vec::new();
    for range in ranges {
        let mut start = range.start;
        while start < range.end {
            let end = (start + max_rows).min(range.end);
            split.push(start..end);
            start = end;
        }
    }
    split
}

fn generate_fixed_training_ranges(
    num_rows: usize,
    sample_size: usize,
    block_size: usize,
    byte_width: usize,
) -> FixedIvfTrainingRanges {
    let sample_size = num_rows.min(sample_size);
    if sample_size == 0 {
        return FixedIvfTrainingRanges::new(Vec::new());
    }
    if sample_size >= num_rows {
        return FixedIvfTrainingRanges::new(vec![0..num_rows as u64]);
    }

    let rows_per_range = 1.max(block_size / byte_width);
    let num_bins = num_rows.div_ceil(rows_per_range);
    let mut rng = SmallRng::seed_from_u64(0x1a6c_e5eed);

    let bins = if sample_size * 5 >= num_rows {
        let mut bins = (0..num_bins).collect::<Vec<_>>();
        for i in 0..num_bins {
            let j = rng.random_range(i..num_bins);
            bins.swap(i, j);
        }
        bins
    } else {
        let mut bins = Vec::with_capacity(sample_size.div_ceil(rows_per_range).saturating_add(1));
        let mut seen = HashSet::with_capacity(bins.capacity());
        while bins.len() * rows_per_range < sample_size {
            let bin = rng.random_range(0..num_bins);
            if seen.insert(bin) {
                bins.push(bin);
            }
        }
        bins
    };

    let mut remaining = sample_size;
    let mut ranges = Vec::new();
    for bin in bins {
        if remaining == 0 {
            break;
        }
        let bin_start = bin * rows_per_range;
        let bin_end = ((bin + 1) * rows_per_range).min(num_rows);
        let bin_len = bin_end - bin_start;
        if bin_len == 0 {
            continue;
        }

        let take = bin_len.min(remaining);
        let offset = if take < bin_len {
            rng.random_range(0..=bin_len - take)
        } else {
            0
        };
        let start = bin_start + offset;
        ranges.push(start as u64..(start + take) as u64);
        remaining -= take;
    }

    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.is_empty() {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && last.end >= range.start
        {
            last.end = last.end.max(range.end);
            continue;
        }
        merged.push(range);
    }
    FixedIvfTrainingRanges::new(merged)
}

fn default_streaming_coreset_rate(total_sample_rate: usize, streaming_sample_rate: usize) -> usize {
    total_sample_rate.min(streaming_sample_rate).min(64)
}

fn streaming_coreset_rate(
    total_sample_rate: usize,
    streaming_sample_rate: usize,
    configured_coreset_rate: Option<usize>,
) -> usize {
    configured_coreset_rate
        .unwrap_or_else(|| default_streaming_coreset_rate(total_sample_rate, streaming_sample_rate))
        .min(total_sample_rate)
        .max(1)
}

fn streaming_local_coreset_k(
    num_partitions: usize,
    step_sample_size: usize,
    coreset_rate: usize,
    total_steps: usize,
    decoupled_coreset_budget: bool,
) -> usize {
    if !decoupled_coreset_budget {
        return num_partitions.min(step_sample_size);
    }
    num_partitions
        .saturating_mul(coreset_rate)
        .div_ceil(total_steps.max(1))
        .max(num_partitions)
        .min(step_sample_size)
}

fn streaming_ivf_supports_input(element_type: &DataType, metric_type: MetricType) -> bool {
    matches!(
        (element_type, metric_type),
        (
            DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::Int8,
            MetricType::L2 | MetricType::Cosine | MetricType::Dot
        ) | (DataType::UInt8, MetricType::Hamming)
    )
}

/// Cheap pre-check before counting dataset rows: returns true when the nominal
/// IVF training sample (`num_partitions * sample_rate`) exceeds the automatic
/// streaming memory budget (`memory_limit / 8`).
pub(super) fn needs_auto_streaming_ivf_check(
    params: &IvfBuildParams,
    dim: usize,
    element_type: &DataType,
    metric_type: MetricType,
    is_fsl: bool,
    memory_limit: Option<u64>,
) -> bool {
    if params.streaming_sample_rate.is_some()
        || params.centroids.is_some()
        || !matches!(
            params.kmeans_algorithm,
            lance_index::vector::kmeans::KMeansAlgorithm::Lloyd
        )
        || !is_fsl
        || params.sample_rate <= 1
        || !streaming_ivf_supports_input(element_type, metric_type)
    {
        return false;
    }
    let Some(num_partitions) = params.num_partitions.filter(|&k| k > 0) else {
        return false;
    };
    let Some(limit) = memory_limit.filter(|&l| l > 0) else {
        return false;
    };
    let Some(elem_width) = element_type.primitive_width() else {
        return false;
    };
    let vec_byte_width = (dim as u128).saturating_mul(elem_width as u128);
    if vec_byte_width == 0 {
        return false;
    }
    let ivf_sample_budget = (limit / 8) as u128;
    let nominal_bytes = (num_partitions as u128)
        .saturating_mul(params.sample_rate as u128)
        .saturating_mul(vec_byte_width);
    nominal_bytes > ivf_sample_budget
}

/// Derive streaming IVF parameters automatically for fresh CPU IVF_PQ builds
/// when the effective sample exceeds `memory_limit / 8`.
pub(super) fn auto_streaming_ivf_params(
    params: &IvfBuildParams,
    dataset_rows: usize,
    dim: usize,
    element_type: &DataType,
    metric_type: MetricType,
    is_fsl: bool,
    memory_limit: Option<u64>,
) -> Option<IvfBuildParams> {
    if !needs_auto_streaming_ivf_check(params, dim, element_type, metric_type, is_fsl, memory_limit)
    {
        return None;
    }
    let num_partitions = params.num_partitions?;
    let limit = memory_limit?;
    let elem_width = element_type.primitive_width()?;
    let vec_byte_width = (dim as u128).saturating_mul(elem_width as u128);
    let ivf_sample_budget = (limit / 8) as u128;
    let effective_rows = (num_partitions as u128)
        .saturating_mul(params.sample_rate as u128)
        .min(dataset_rows as u128);
    if effective_rows.saturating_mul(vec_byte_width) <= ivf_sample_budget {
        return None;
    }

    let centroid_set_bytes = (num_partitions as u128)
        .saturating_mul(vec_byte_width)
        .max(1);
    let step_budget = (ivf_sample_budget / 3).max(vec_byte_width);
    let max_streaming_rate = params.sample_rate.saturating_sub(1).max(1);
    let auto_rate = usize::try_from(step_budget / centroid_set_bytes)
        .unwrap_or(usize::MAX)
        .clamp(1, max_streaming_rate);
    let auto_coreset_rate = params.streaming_coreset_rate.or_else(|| {
        let default_coreset = default_streaming_coreset_rate(params.sample_rate, auto_rate);
        Some(
            usize::try_from(step_budget / centroid_set_bytes)
                .unwrap_or(usize::MAX)
                .clamp(1, default_coreset),
        )
    });

    let mut adjusted = params.clone();
    adjusted.streaming_sample_rate = Some(auto_rate);
    adjusted.streaming_coreset_rate = auto_coreset_rate;
    Some(adjusted)
}

fn fsl_values_to_fixed_array(
    vector_type: &DataType,
    values_buf: MutableBuffer,
    rows: usize,
) -> Result<FixedSizeListArray> {
    let DataType::FixedSizeList(field, dimension) = vector_type else {
        return Err(Error::invalid_input(format!(
            "expected FixedSizeList vector type, got {}",
            vector_type
        )));
    };
    let value_len = rows * *dimension as usize;
    let values = arrow_array::make_array(
        ArrayData::builder(field.data_type().clone())
            .len(value_len)
            .add_buffer(values_buf.into())
            .build()?,
    );
    Ok(FixedSizeListArray::try_new(
        field.clone(),
        *dimension,
        values,
        None,
    )?)
}

struct FixedIvfTrainingSampler<'a> {
    dataset: &'a Dataset,
    column: &'a str,
    vector_type: DataType,
    projection: Arc<lance_core::datatypes::Schema>,
    byte_width: usize,
}

impl<'a> FixedIvfTrainingSampler<'a> {
    fn try_new(dataset: &'a Dataset, column: &'a str) -> Result<Option<Self>> {
        let vector_field = dataset.schema().field(column).ok_or(Error::index(format!(
            "Sample training data: column {} does not exist in schema",
            column
        )))?;
        if field_path_is_nullable(dataset.schema(), column)
            || !matches!(vector_field.data_type(), DataType::FixedSizeList(_, _))
        {
            return Ok(None);
        }
        Ok(Some(Self {
            dataset,
            column,
            vector_type: vector_field.data_type(),
            projection: Arc::new(dataset.schema().project(&[column])?),
            byte_width: vector_field
                .data_type()
                .byte_width_opt()
                .unwrap_or(4 * 1024),
        }))
    }

    async fn sample_ranges(
        &self,
        ranges: &[Range<u64>],
        metric_type: MetricType,
    ) -> Result<(FixedSizeListArray, MetricType)> {
        let rows = ranges.iter().map(range_len).sum::<usize>();
        let mut values_buf = MutableBuffer::with_capacity(rows * self.byte_width);
        let mut total_rows = 0;

        let read_ranges =
            split_ranges_by_row_count(ranges, streaming_ivf_take_range_rows(self.byte_width));
        let range_stream = stream::iter(read_ranges.into_iter().map(Ok));
        let batch_readahead = streaming_ivf_prefetch_depth();
        let mut batch_stream = self.dataset.take_scan(
            Box::pin(range_stream),
            self.projection.clone(),
            batch_readahead,
        );
        while let Some(batch) = batch_stream.try_next().await? {
            let array = get_column_from_batch(&batch, self.column)?;
            copy_valid_fsl_rows(
                &mut values_buf,
                &mut total_rows,
                &array,
                self.byte_width,
                usize::MAX,
            )?;
        }

        values_buf.truncate(total_rows * self.byte_width);
        let training_data = fsl_values_to_fixed_array(&self.vector_type, values_buf, total_rows)?;
        let (training_data, mt) = if metric_type == MetricType::Cosine {
            let training_data = normalize_fsl_owned(training_data)?;
            (training_data, MetricType::L2)
        } else {
            (training_data, metric_type)
        };
        Ok((filter_finite_training_data(training_data)?, mt))
    }
}

type KMeansProgressCallback = Arc<dyn Fn(u32, u32) + Send + Sync>;

trait StreamingKMeansArrowType:
    ArrowPrimitiveType<Native: Float + FromPrimitive + AsPrimitive<f64> + std::ops::AddAssign> + Sized
{
    fn from_values(values: Vec<Self::Native>) -> PrimitiveArray<Self>;
}

impl StreamingKMeansArrowType for Float32Type {
    fn from_values(values: Vec<Self::Native>) -> PrimitiveArray<Self> {
        PrimitiveArray::from(values)
    }
}

impl StreamingKMeansArrowType for Float64Type {
    fn from_values(values: Vec<Self::Native>) -> PrimitiveArray<Self> {
        PrimitiveArray::from(values)
    }
}

fn cast_weight<T: StreamingKMeansArrowType>(
    weight: f64,
    context: impl std::fmt::Display,
) -> Result<T::Native> {
    T::Native::from_f64(weight).ok_or_else(|| {
        Error::invalid_input(format!(
            "streaming kmeans cannot convert {context} weight {weight} to {}",
            T::DATA_TYPE
        ))
    })
}

fn streaming_kmeans_values<T: StreamingKMeansArrowType>(
    data: &FixedSizeListArray,
) -> Result<&[T::Native]> {
    if data.value_type() != T::DATA_TYPE {
        return Err(Error::invalid_input(format!(
            "streaming coreset kmeans expected {} values, got {}",
            T::DATA_TYPE,
            data.value_type()
        )));
    }
    Ok(data.values().as_primitive::<T>().values())
}

fn streaming_kmeans_fsl_from_values<T: StreamingKMeansArrowType>(
    values: Vec<T::Native>,
    dimension: usize,
) -> Result<FixedSizeListArray> {
    Ok(FixedSizeListArray::try_new_from_values(
        T::from_values(values),
        dimension as i32,
    )?)
}

fn prepare_streaming_coreset_sample<T: StreamingKMeansArrowType>(
    training_data: FixedSizeListArray,
) -> Result<FixedSizeListArray> {
    if training_data.value_type() == T::DATA_TYPE {
        return Ok(training_data);
    }

    let actual_type = training_data.value_type();
    let prepared = match (&T::DATA_TYPE, &actual_type) {
        (DataType::Float32, DataType::Float16 | DataType::Int8) => {
            let (field, dimension, values, nulls) = training_data.into_parts();
            let values = arrow::compute::cast(&values, &DataType::Float32)?;
            let field = Arc::new(field.as_ref().clone().with_data_type(DataType::Float32));
            FixedSizeListArray::try_new(field, dimension, values, nulls)?
        }
        _ => {
            return Err(Error::invalid_input(format!(
                "streaming coreset kmeans expected {} input values, got {}",
                T::DATA_TYPE,
                actual_type
            )));
        }
    };

    Ok(prepared)
}

struct StreamingCoresetTrainingRequest<'a> {
    dataset: &'a Dataset,
    column: &'a str,
    dimension: usize,
    metric_type: MetricType,
    params: &'a IvfBuildParams,
    fragment_ids: Option<&'a [u32]>,
    progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
}

/// Metric-specific behavior for streaming coreset training.
///
/// Cosine input is normalized by the sampler and therefore uses the L2 policy.
#[async_trait]
trait StreamingKMeansMetricPolicy: Send + Sync {
    fn f32_l2(&self) -> F32L2Kernel {
        F32L2Kernel::Standard
    }

    fn metric_type(&self) -> MetricType;

    async fn train_coreset_ivf_model(
        &self,
        request: StreamingCoresetTrainingRequest<'_>,
    ) -> Result<IvfModel>;

    fn validate_sample_metric(&self, metric_type: MetricType) -> Result<()> {
        if metric_type == self.metric_type() {
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "streaming sampler returned metric {}, expected {}",
                metric_type,
                self.metric_type()
            )))
        }
    }

    fn disable_local_hierarchical(&self) -> bool {
        false
    }

    fn local_coreset_k(
        &self,
        num_partitions: usize,
        num_rows: usize,
        coreset_rate: usize,
        total_steps: usize,
        has_decoupled_budget: bool,
    ) -> usize {
        streaming_local_coreset_k(
            num_partitions,
            num_rows,
            coreset_rate,
            total_steps,
            has_decoupled_budget,
        )
    }

    fn has_converged(&self, previous_loss: f64, loss: f64) -> bool {
        if loss == 0.0 {
            previous_loss == 0.0
        } else {
            (previous_loss - loss).abs() < 1e-4 * loss.abs()
        }
    }
}

/// Operations specific to floating-point coreset summaries.
trait StreamingFloatKMeansMetricPolicy<T: StreamingKMeansArrowType>:
    StreamingKMeansMetricPolicy
{
    fn local_summary_loss(&self, distance: f32) -> f64;

    fn merge_residual(&self, vector: &[T::Native], centroid: &[T::Native]) -> f64;

    fn split_priority(
        &self,
        data_values: &[T::Native],
        weights: &[f64],
        indices: &[usize],
        centroid: &[T::Native],
        dimension: usize,
        loss: f64,
    ) -> f64;

    fn initialize_centroids(
        &self,
        data_values: &[T::Native],
        dimension: usize,
        k: usize,
        n: usize,
        weights: &[f64],
    ) -> Vec<T::Native> {
        initialize_weighted_centroids::<T>(data_values, dimension, k, n, weights)
    }
}

struct L2MetricPolicy(F32L2Kernel);

#[async_trait]
impl StreamingKMeansMetricPolicy for L2MetricPolicy {
    fn f32_l2(&self) -> F32L2Kernel {
        self.0
    }

    fn metric_type(&self) -> MetricType {
        DistanceType::L2
    }

    async fn train_coreset_ivf_model(
        &self,
        request: StreamingCoresetTrainingRequest<'_>,
    ) -> Result<IvfModel> {
        train_streaming_float_coreset_ivf_model(request, self).await
    }
}

impl<T: StreamingKMeansArrowType> StreamingFloatKMeansMetricPolicy<T> for L2MetricPolicy {
    fn local_summary_loss(&self, distance: f32) -> f64 {
        distance as f64
    }

    fn merge_residual(&self, vector: &[T::Native], centroid: &[T::Native]) -> f64 {
        squared_l2(vector, centroid)
    }

    fn split_priority(
        &self,
        _data_values: &[T::Native],
        _weights: &[f64],
        _indices: &[usize],
        _centroid: &[T::Native],
        _dimension: usize,
        loss: f64,
    ) -> f64 {
        loss
    }
}

struct DotMetricPolicy;

#[async_trait]
impl StreamingKMeansMetricPolicy for DotMetricPolicy {
    fn metric_type(&self) -> MetricType {
        DistanceType::Dot
    }

    async fn train_coreset_ivf_model(
        &self,
        request: StreamingCoresetTrainingRequest<'_>,
    ) -> Result<IvfModel> {
        train_streaming_float_coreset_ivf_model(request, self).await
    }

    fn disable_local_hierarchical(&self) -> bool {
        true
    }

    fn local_coreset_k(
        &self,
        num_partitions: usize,
        num_rows: usize,
        coreset_rate: usize,
        total_steps: usize,
        has_decoupled_budget: bool,
    ) -> usize {
        let local_k = streaming_local_coreset_k(
            num_partitions,
            num_rows,
            coreset_rate,
            total_steps,
            has_decoupled_budget,
        );
        // Dot summaries merge without residual loss, so distribute the final
        // representative count across chunks. This also keeps flat local
        // k-means below the number of rows.
        local_k
            .min(num_partitions.div_ceil(total_steps.max(1)))
            .min(num_rows.saturating_sub(1))
    }
}

impl<T: StreamingKMeansArrowType> StreamingFloatKMeansMetricPolicy<T> for DotMetricPolicy {
    fn local_summary_loss(&self, _distance: f32) -> f64 {
        0.0
    }

    fn merge_residual(&self, _vector: &[T::Native], _centroid: &[T::Native]) -> f64 {
        0.0
    }

    fn split_priority(
        &self,
        data_values: &[T::Native],
        weights: &[f64],
        indices: &[usize],
        centroid: &[T::Native],
        dimension: usize,
        _loss: f64,
    ) -> f64 {
        indices
            .iter()
            .map(|&idx| {
                let vector = &data_values[idx * dimension..(idx + 1) * dimension];
                weights[idx] * squared_l2(vector, centroid)
            })
            .sum()
    }
}

struct HammingMetricPolicy;

#[async_trait]
impl StreamingKMeansMetricPolicy for HammingMetricPolicy {
    fn metric_type(&self) -> MetricType {
        DistanceType::Hamming
    }

    async fn train_coreset_ivf_model(
        &self,
        request: StreamingCoresetTrainingRequest<'_>,
    ) -> Result<IvfModel> {
        train_streaming_coreset_ivf_model_with_algorithm(request, &HammingCoresetAlgorithm).await
    }
}

static L2_METRIC_POLICY: L2MetricPolicy = L2MetricPolicy(F32L2Kernel::Standard);
static HNSW_L2_METRIC_POLICY: L2MetricPolicy = L2MetricPolicy(F32L2Kernel::FourAccumulators);
static DOT_METRIC_POLICY: DotMetricPolicy = DotMetricPolicy;
static HAMMING_METRIC_POLICY: HammingMetricPolicy = HammingMetricPolicy;

fn streaming_kmeans_metric_policy(
    metric_type: MetricType,
    f32_l2: F32L2Kernel,
) -> Result<&'static dyn StreamingKMeansMetricPolicy> {
    match metric_type {
        DistanceType::L2 if f32_l2 == F32L2Kernel::FourAccumulators => Ok(&HNSW_L2_METRIC_POLICY),
        DistanceType::L2 | DistanceType::Cosine => Ok(&L2_METRIC_POLICY),
        DistanceType::Dot => Ok(&DOT_METRIC_POLICY),
        DistanceType::Hamming => Ok(&HAMMING_METRIC_POLICY),
    }
}

fn squared_l2<N: AsPrimitive<f64>>(left: &[N], right: &[N]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| {
            let diff = left.as_() - right.as_();
            diff * diff
        })
        .sum()
}

fn validate_finite_kmeans_distance(
    distance: f32,
    row_idx: usize,
    metric_type: MetricType,
    operation: &str,
) -> Result<()> {
    if distance.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid_input(format!(
            "{operation} produced a nonfinite distance at row {row_idx} \
            for metric {metric_type}. Input vector magnitudes may exceed \
            the numeric range used during streaming k-means training. \
            Consider uniformly scaling the vectors to smaller magnitudes."
        )))
    }
}

struct KMeansStepOptions {
    f32_l2: F32L2Kernel,
    dimension: usize,
    metric_type: MetricType,
    num_partitions: usize,
    sample_rate: usize,
    max_iters: usize,
    disable_hierarchical: bool,
    on_progress: KMeansProgressCallback,
}

fn train_ivf_kmeans_step<T: ArrowPrimitiveType>(
    centroids: Option<Arc<FixedSizeListArray>>,
    data: &PrimitiveArray<T>,
    options: &KMeansStepOptions,
) -> Result<KMeans>
where
    <T as ArrowPrimitiveType>::Native: Dot + L2 + Normalize,
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    let has_centroids = centroids.is_some();
    let mut kmeans_params =
        KMeansParams::new(centroids, options.max_iters as u32, 1, options.metric_type)
            .with_balance_factor(1.0)
            .with_on_progress(options.on_progress.clone());
    if has_centroids || options.disable_hierarchical {
        // Incremental refinement already has the full centroid set. Streaming
        // metric policy can also require flat local training.
        kmeans_params = kmeans_params.with_hierarchical_k(1);
    }
    lance_index::vector::kmeans::train_kmeans_with_l2::<T>(
        data,
        kmeans_params,
        options.dimension,
        options.num_partitions,
        options.sample_rate,
        options.f32_l2,
    )
}

fn train_ivf_kmeans_step_arrow_array_no_loss(
    centroids: Option<Arc<FixedSizeListArray>>,
    data: &FixedSizeListArray,
    options: KMeansStepOptions,
) -> Result<KMeans> {
    let values = data.values();
    let kmeans = match (values.data_type(), options.metric_type) {
        (DataType::Float16, _) => train_ivf_kmeans_step::<Float16Type>(
            centroids,
            values.as_primitive::<Float16Type>(),
            &options,
        )?,
        (DataType::Float32, _) => train_ivf_kmeans_step::<Float32Type>(
            centroids,
            values.as_primitive::<Float32Type>(),
            &options,
        )?,
        (DataType::Float64, _) => train_ivf_kmeans_step::<Float64Type>(
            centroids,
            values.as_primitive::<Float64Type>(),
            &options,
        )?,
        (DataType::Int8, DistanceType::L2)
        | (DataType::Int8, DistanceType::Dot)
        | (DataType::Int8, DistanceType::Cosine) => {
            let data = data.convert_to_floating_point()?;
            train_ivf_kmeans_step::<Float32Type>(
                centroids,
                data.values().as_primitive::<Float32Type>(),
                &options,
            )?
        }
        (DataType::UInt8, DistanceType::Hamming) => train_ivf_kmeans_step::<UInt8Type>(
            centroids,
            values.as_primitive::<UInt8Type>(),
            &options,
        )?,
        _ => Err(Error::index(format!(
            "KMeans: can not train data type {} with distance type: {}",
            values.data_type(),
            options.metric_type
        )))?,
    };
    Ok(kmeans)
}

fn accumulate_refine_assignments<T: StreamingKMeansArrowType>(
    data: &FixedSizeListArray,
    centroids: &FixedSizeListArray,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    cluster_sums: &mut [T::Native],
    cluster_weights: &mut [f64],
) -> Result<f64> {
    let dimension = data.value_length() as usize;
    let kmeans = KMeans::with_centroids(
        centroids.values().clone(),
        dimension,
        metric_policy.metric_type(),
        f64::MAX,
    );
    let (membership, distances) =
        kmeans.compute_membership_and_distances_with_l2(data, metric_policy.f32_l2())?;
    let data_values = streaming_kmeans_values::<T>(data)?;
    let mut loss = 0.0;

    for row_idx in 0..data.len() {
        let (Some(cluster_id), Some(distance)) = (membership[row_idx], distances[row_idx]) else {
            continue;
        };
        validate_finite_kmeans_distance(
            distance,
            row_idx,
            metric_policy.metric_type(),
            "streaming kmeans refinement",
        )?;
        let cluster_id = cluster_id as usize;
        cluster_weights[cluster_id] += 1.0;
        loss += distance as f64;
        let vector = &data_values[row_idx * dimension..(row_idx + 1) * dimension];
        let sum = &mut cluster_sums[cluster_id * dimension..(cluster_id + 1) * dimension];
        for (sum, value) in sum.iter_mut().zip(vector) {
            *sum += *value;
        }
    }

    Ok(loss)
}

fn update_refined_centroids<T: StreamingKMeansArrowType>(
    centroids: &FixedSizeListArray,
    cluster_sums: &[T::Native],
    cluster_weights: &[f64],
) -> Result<FixedSizeListArray> {
    let dimension = centroids.value_length() as usize;
    let mut next = streaming_kmeans_values::<T>(centroids)?.to_vec();
    for cluster_id in 0..centroids.len() {
        let weight = cluster_weights[cluster_id];
        if weight <= 0.0 {
            continue;
        }
        let centroid = &mut next[cluster_id * dimension..(cluster_id + 1) * dimension];
        let sum = &cluster_sums[cluster_id * dimension..(cluster_id + 1) * dimension];
        let weight = cast_weight::<T>(weight, format_args!("refinement cluster {cluster_id}"))?;
        for (value, sum) in centroid.iter_mut().zip(sum) {
            *value = *sum / weight;
        }
    }
    streaming_kmeans_fsl_from_values::<T>(next, dimension)
}

async fn refine_streaming_kmeans_with_sampler<T: StreamingKMeansArrowType>(
    sampler: &FixedIvfTrainingSampler<'_>,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    streaming_sample_size: usize,
    sample_ranges: &FixedIvfTrainingRanges,
    initial_centroids: &FixedSizeListArray,
    passes: usize,
    on_progress: Arc<dyn Fn(u32, u32) + Send + Sync>,
) -> Result<FixedSizeListArray> {
    let metric_type = metric_policy.metric_type();
    let dimension = initial_centroids.value_length() as usize;
    let mut centroids = initial_centroids.clone();
    for pass in 1..=passes {
        let mut cluster_sums = vec![T::Native::default(); centroids.len() * dimension];
        let mut cluster_weights = vec![0.0_f64; centroids.len()];
        let mut loss = 0.0;
        let mut row_offset = 0;
        while row_offset < sample_ranges.num_rows() {
            let ranges = sample_ranges.chunk(row_offset, streaming_sample_size.max(1));
            row_offset += ranges.iter().map(range_len).sum::<usize>();
            let (training_data, mt) = sampler.sample_ranges(&ranges, metric_type).await?;
            metric_policy.validate_sample_metric(mt)?;
            let training_data = prepare_streaming_coreset_sample::<T>(training_data)?;
            loss += accumulate_refine_assignments::<T>(
                &training_data,
                &centroids,
                metric_policy,
                &mut cluster_sums,
                &mut cluster_weights,
            )?;
        }
        centroids = update_refined_centroids::<T>(&centroids, &cluster_sums, &cluster_weights)?;
        on_progress(pass as u32, passes as u32);
        info!(
            "Streaming IVF raw-vector refinement pass {} / {} assigned {} vectors; pre-update loss={}",
            pass,
            passes,
            cluster_weights.iter().sum::<f64>() as usize,
            loss
        );
    }
    Ok(centroids)
}

#[allow(clippy::too_many_arguments)]
async fn refine_streaming_kmeans_with_resampling<T: StreamingKMeansArrowType>(
    dataset: &Dataset,
    column: &str,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    total_sample_rate: usize,
    streaming_sample_rate: usize,
    num_partitions: usize,
    initial_centroids: &FixedSizeListArray,
    fragment_ids: Option<&[u32]>,
    passes: usize,
    on_progress: Arc<dyn Fn(u32, u32) + Send + Sync>,
) -> Result<FixedSizeListArray> {
    let metric_type = metric_policy.metric_type();
    let dimension = initial_centroids.value_length() as usize;
    let mut centroids = initial_centroids.clone();
    for pass in 1..=passes {
        let mut cluster_sums = vec![T::Native::default(); centroids.len() * dimension];
        let mut cluster_weights = vec![0.0_f64; centroids.len()];
        let mut remaining_sample_rate = total_sample_rate;
        let mut loss = 0.0;
        while remaining_sample_rate > 0 {
            let step_sample_rate = remaining_sample_rate.min(streaming_sample_rate);
            let step_sample_size = num_partitions * step_sample_rate;
            let (training_data, mt) = sample_ivf_training_chunk(
                dataset,
                column,
                step_sample_size,
                metric_type,
                fragment_ids,
                None,
            )
            .await?;
            metric_policy.validate_sample_metric(mt)?;
            let training_data = prepare_streaming_coreset_sample::<T>(training_data)?;
            loss += accumulate_refine_assignments::<T>(
                &training_data,
                &centroids,
                metric_policy,
                &mut cluster_sums,
                &mut cluster_weights,
            )?;
            remaining_sample_rate -= step_sample_rate;
        }
        centroids = update_refined_centroids::<T>(&centroids, &cluster_sums, &cluster_weights)?;
        on_progress(pass as u32, passes as u32);
        info!(
            "Streaming IVF resampled raw-vector refinement pass {} / {} assigned {} vectors; pre-update loss={}",
            pass,
            passes,
            cluster_weights.iter().sum::<f64>() as usize,
            loss
        );
    }
    Ok(centroids)
}

async fn refine_streaming_hamming_kmodes_with_sampler(
    sampler: &FixedIvfTrainingSampler<'_>,
    streaming_sample_size: usize,
    sample_ranges: &FixedIvfTrainingRanges,
    initial_centroids: &FixedSizeListArray,
    passes: usize,
    on_progress: KMeansProgressCallback,
) -> Result<FixedSizeListArray> {
    let dimension = initial_centroids.value_length() as usize;
    let mut centroids = initial_centroids.clone();
    for pass in 1..=passes {
        let mut accumulator =
            streaming_hamming::HammingAccumulator::try_new(centroids.len(), dimension)?;
        let mut loss = 0.0;
        let mut row_offset = 0;
        while row_offset < sample_ranges.num_rows() {
            let ranges = sample_ranges.chunk(row_offset, streaming_sample_size.max(1));
            row_offset += ranges.iter().map(range_len).sum::<usize>();
            let (training_data, metric_type) = sampler
                .sample_ranges(&ranges, DistanceType::Hamming)
                .await?;
            HAMMING_METRIC_POLICY.validate_sample_metric(metric_type)?;
            loss += streaming_hamming::accumulate_raw_assignments(
                &training_data,
                &centroids,
                &mut accumulator,
            )?;
        }
        centroids = streaming_hamming::update_raw_centroids(&centroids, &accumulator)?;
        on_progress(pass as u32, passes as u32);
        info!(
            "Streaming IVF Hamming refinement pass {} / {} assigned {} vectors; pre-update loss={}",
            pass,
            passes,
            accumulator.total_count()?,
            loss
        );
    }
    Ok(centroids)
}

#[allow(clippy::too_many_arguments)]
async fn refine_streaming_hamming_kmodes_with_resampling(
    dataset: &Dataset,
    column: &str,
    total_sample_rate: usize,
    streaming_sample_rate: usize,
    num_partitions: usize,
    initial_centroids: &FixedSizeListArray,
    fragment_ids: Option<&[u32]>,
    passes: usize,
    on_progress: KMeansProgressCallback,
) -> Result<FixedSizeListArray> {
    let dimension = initial_centroids.value_length() as usize;
    let mut centroids = initial_centroids.clone();
    for pass in 1..=passes {
        let mut accumulator =
            streaming_hamming::HammingAccumulator::try_new(centroids.len(), dimension)?;
        let mut remaining_sample_rate = total_sample_rate;
        let mut loss = 0.0;
        while remaining_sample_rate > 0 {
            let step_sample_rate = remaining_sample_rate.min(streaming_sample_rate);
            let step_sample_size = num_partitions * step_sample_rate;
            let (training_data, metric_type) = sample_ivf_training_chunk(
                dataset,
                column,
                step_sample_size,
                DistanceType::Hamming,
                fragment_ids,
                None,
            )
            .await?;
            HAMMING_METRIC_POLICY.validate_sample_metric(metric_type)?;
            loss += streaming_hamming::accumulate_raw_assignments(
                &training_data,
                &centroids,
                &mut accumulator,
            )?;
            remaining_sample_rate -= step_sample_rate;
        }
        centroids = streaming_hamming::update_raw_centroids(&centroids, &accumulator)?;
        on_progress(pass as u32, passes as u32);
        info!(
            "Streaming IVF resampled Hamming refinement pass {} / {} assigned {} vectors; pre-update loss={}",
            pass,
            passes,
            accumulator.total_count()?,
            loss
        );
    }
    Ok(centroids)
}

struct WeightedCoreset<T: StreamingKMeansArrowType> {
    values: Vec<T::Native>,
    weights: Vec<f64>,
    losses: Vec<f64>,
}

impl<T: StreamingKMeansArrowType> WeightedCoreset<T> {
    fn new(dimension: usize, capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity * dimension),
            weights: Vec::with_capacity(capacity),
            losses: Vec::with_capacity(capacity),
        }
    }

    fn len(&self) -> usize {
        self.weights.len()
    }

    fn push(&mut self, centroid: &[T::Native], weight: f64, loss: f64) {
        if weight <= 0.0 {
            return;
        }
        self.values.extend_from_slice(centroid);
        self.weights.push(weight);
        self.losses.push(loss);
    }

    fn append(&mut self, other: Self) {
        self.values.extend(other.values);
        self.weights.extend(other.weights);
        self.losses.extend(other.losses);
    }

    fn into_fsl_parts(self, dimension: usize) -> Result<(FixedSizeListArray, Vec<f64>, Vec<f64>)> {
        Ok((
            streaming_kmeans_fsl_from_values::<T>(self.values, dimension)?,
            self.weights,
            self.losses,
        ))
    }

    fn reduce_to_budget(
        &mut self,
        dimension: usize,
        budget: usize,
        metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    ) -> Result<()> {
        if self.len() <= budget {
            return Ok(());
        }
        let total_weight = self.weights.iter().sum::<f64>();
        if total_weight <= 0.0 {
            *self = Self::new(dimension, budget);
            return Ok(());
        }

        let mut weighted_sums = vec![0.0_f64; dimension];
        let mut weighted_square_sums = vec![0.0_f64; dimension];
        for (row_idx, vector) in self.values.chunks_exact(dimension).enumerate() {
            let weight = self.weights[row_idx];
            for dim in 0..dimension {
                let value: f64 = vector[dim].as_();
                weighted_sums[dim] += weight * value;
                weighted_square_sums[dim] += weight * value * value;
            }
        }
        let split_dim = (0..dimension)
            .max_by(|left, right| {
                let left_mean = weighted_sums[*left] / total_weight;
                let right_mean = weighted_sums[*right] / total_weight;
                let left_var = weighted_square_sums[*left] / total_weight - left_mean * left_mean;
                let right_var =
                    weighted_square_sums[*right] / total_weight - right_mean * right_mean;
                left_var
                    .partial_cmp(&right_var)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);

        let mut indices = (0..self.len()).collect::<Vec<_>>();
        indices.sort_unstable_by(|left, right| {
            self.values[left * dimension + split_dim]
                .partial_cmp(&self.values[right * dimension + split_dim])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.cmp(right))
        });

        let mut reduced = Self::new(dimension, budget);
        for group_idx in 0..budget {
            let group_start = group_idx * indices.len() / budget;
            let group_end = (group_idx + 1) * indices.len() / budget;
            if group_start == group_end {
                continue;
            }
            let mut weight_sum = 0.0;
            let centroid_start = reduced.values.len();
            reduced
                .values
                .resize(centroid_start + dimension, T::Native::default());
            {
                let centroid = &mut reduced.values[centroid_start..centroid_start + dimension];
                for &idx in &indices[group_start..group_end] {
                    let weight = self.weights[idx];
                    weight_sum += weight;
                    let weight = cast_weight::<T>(weight, format_args!("coreset row {idx}"))?;
                    let vector = &self.values[idx * dimension..(idx + 1) * dimension];
                    for (sum, value) in centroid.iter_mut().zip(vector) {
                        *sum += *value * weight;
                    }
                }
            }
            if weight_sum <= 0.0 {
                reduced.values.truncate(centroid_start);
                continue;
            }
            let weight = cast_weight::<T>(weight_sum, format_args!("coreset group {group_idx}"))?;
            {
                let centroid = &mut reduced.values[centroid_start..centroid_start + dimension];
                for value in centroid {
                    *value = *value / weight;
                }
            }
            if reduced.values[centroid_start..centroid_start + dimension]
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err(Error::invalid_input(format!(
                    "streaming coreset reduction produced nonfinite centroid for metric {}",
                    metric_policy.metric_type()
                )));
            }

            let mut loss = 0.0;
            let centroid = &reduced.values[centroid_start..centroid_start + dimension];
            for &idx in &indices[group_start..group_end] {
                let vector = &self.values[idx * dimension..(idx + 1) * dimension];
                let merge_residual = metric_policy.merge_residual(vector, centroid);
                loss += self.losses[idx] + self.weights[idx] * merge_residual;
            }
            reduced.weights.push(weight_sum);
            reduced.losses.push(loss);
        }
        *self = reduced;
        Ok(())
    }
}

#[derive(Debug)]
struct WeightedKMeansResult<T: StreamingKMeansArrowType> {
    centroids: Vec<T::Native>,
    membership: Vec<Option<u32>>,
    cluster_weights: Vec<f64>,
    cluster_losses: Vec<f64>,
    loss: f64,
}

fn initialize_weighted_centroids<T: StreamingKMeansArrowType>(
    data_values: &[T::Native],
    dimension: usize,
    k: usize,
    n: usize,
    weights: &[f64],
) -> Vec<T::Native> {
    let mut rng = SmallRng::seed_from_u64(0x1f17_5eed);
    let mut centroids = Vec::with_capacity(k * dimension);
    let mut selected = vec![false; n];
    let total_weight = weights.iter().copied().sum::<f64>();
    let first = if total_weight > 0.0 {
        let mut threshold = rng.random::<f64>() * total_weight;
        let mut row_idx = 0;
        for (idx, weight) in weights.iter().enumerate() {
            threshold -= *weight;
            if threshold <= 0.0 {
                row_idx = idx;
                break;
            }
        }
        row_idx
    } else {
        0
    };
    selected[first] = true;
    centroids.extend_from_slice(&data_values[first * dimension..(first + 1) * dimension]);

    let mut min_distances = vec![f64::MAX; n];
    while centroids.len() / dimension < k {
        let last_centroid = &centroids[centroids.len() - dimension..centroids.len()];
        for row_idx in 0..n {
            if selected[row_idx] {
                min_distances[row_idx] = 0.0;
                continue;
            }
            let vector = &data_values[row_idx * dimension..(row_idx + 1) * dimension];
            let distance = squared_l2(vector, last_centroid);
            min_distances[row_idx] = min_distances[row_idx].min(distance);
        }

        let weighted_distance_sum = min_distances
            .iter()
            .zip(weights)
            .map(|(distance, weight)| distance * weight)
            .sum::<f64>();
        let next = if weighted_distance_sum > 0.0 {
            let mut threshold = rng.random::<f64>() * weighted_distance_sum;
            let mut row_idx = None;
            for idx in 0..n {
                if selected[idx] {
                    continue;
                }
                threshold -= min_distances[idx] * weights[idx];
                if threshold <= 0.0 {
                    row_idx = Some(idx);
                    break;
                }
            }
            row_idx
        } else {
            None
        }
        .or_else(|| (0..n).find(|idx| !selected[*idx]));

        let Some(next) = next else {
            break;
        };
        selected[next] = true;
        centroids.extend_from_slice(&data_values[next * dimension..(next + 1) * dimension]);
    }

    while centroids.len() / dimension < k {
        let row_idx = (centroids.len() / dimension) * n / k;
        centroids.extend_from_slice(&data_values[row_idx * dimension..(row_idx + 1) * dimension]);
    }
    centroids
}

fn assign_weighted_points<T: StreamingKMeansArrowType>(
    data: &FixedSizeListArray,
    weights: &[f64],
    base_losses: &[f64],
    centroid_values: &[T::Native],
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
) -> Result<WeightedKMeansResult<T>> {
    let dimension = data.value_length() as usize;
    let k = centroid_values.len() / dimension;
    let centroids = Arc::new(T::from_values(centroid_values.to_vec())) as ArrayRef;
    let kmeans =
        KMeans::with_centroids(centroids, dimension, metric_policy.metric_type(), f64::MAX);
    let (membership, distances) =
        kmeans.compute_membership_and_distances_with_l2(data, metric_policy.f32_l2())?;
    let data_values = streaming_kmeans_values::<T>(data)?;
    let mut centroid_sums = vec![T::Native::default(); k * dimension];
    let mut cluster_weights = vec![0.0; k];
    let mut cluster_losses = vec![0.0; k];

    for row_idx in 0..data.len() {
        let Some(cluster_id) = membership[row_idx] else {
            continue;
        };
        let Some(distance) = distances[row_idx] else {
            continue;
        };
        validate_finite_kmeans_distance(
            distance,
            row_idx,
            metric_policy.metric_type(),
            "weighted kmeans",
        )?;
        let cluster_id = cluster_id as usize;
        let weight = weights[row_idx];
        cluster_weights[cluster_id] += weight;
        cluster_losses[cluster_id] += base_losses[row_idx] + weight * distance as f64;
        let vector = &data_values[row_idx * dimension..(row_idx + 1) * dimension];
        let centroid_sum = &mut centroid_sums[cluster_id * dimension..(cluster_id + 1) * dimension];
        let weight = cast_weight::<T>(weight, format_args!("weighted row {row_idx}"))?;
        for (sum, value) in centroid_sum.iter_mut().zip(vector) {
            *sum += *value * weight;
        }
    }

    let mut next_centroids = vec![T::Native::default(); k * dimension];
    for cluster_id in 0..k {
        let next_centroid =
            &mut next_centroids[cluster_id * dimension..(cluster_id + 1) * dimension];
        let weight = cluster_weights[cluster_id];
        if weight > 0.0 {
            let centroid_sum = &centroid_sums[cluster_id * dimension..(cluster_id + 1) * dimension];
            let weight = cast_weight::<T>(weight, format_args!("weighted cluster {cluster_id}"))?;
            for (value, sum) in next_centroid.iter_mut().zip(centroid_sum) {
                *value = *sum / weight;
            }
        } else {
            next_centroid.copy_from_slice(
                &centroid_values[cluster_id * dimension..(cluster_id + 1) * dimension],
            );
        }
    }
    if next_centroids.iter().any(|value| !value.is_finite()) {
        return Err(Error::invalid_input(format!(
            "weighted kmeans produced nonfinite centroid for metric {}",
            metric_policy.metric_type()
        )));
    }

    let loss = cluster_losses.iter().sum();
    Ok(WeightedKMeansResult {
        centroids: next_centroids,
        membership,
        cluster_weights,
        cluster_losses,
        loss,
    })
}

fn train_weighted_kmeans<T: StreamingKMeansArrowType>(
    data: &FixedSizeListArray,
    weights: &[f64],
    base_losses: &[f64],
    k: usize,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    max_iters: usize,
    on_progress: Arc<dyn Fn(u32, u32) + Send + Sync>,
) -> Result<WeightedKMeansResult<T>> {
    if data.len() < k {
        return Err(Error::invalid_input(format!(
            "weighted kmeans requires at least {k} coreset rows, got {}",
            data.len()
        )));
    }
    if weights.len() != data.len() || base_losses.len() != data.len() {
        return Err(Error::invalid_input(format!(
            "weighted kmeans input lengths do not match: data={}, weights={}, losses={}",
            data.len(),
            weights.len(),
            base_losses.len()
        )));
    }

    let dimension = data.value_length() as usize;
    let data_values = streaming_kmeans_values::<T>(data)?;
    let mut centroids =
        metric_policy.initialize_centroids(data_values, dimension, k, data.len(), weights);
    let mut previous_loss = f64::MAX;
    let max_iters = max_iters.max(1);
    for iter in 1..=max_iters {
        on_progress(iter as u32, max_iters as u32);
        let mut result =
            assign_weighted_points::<T>(data, weights, base_losses, &centroids, metric_policy)?;
        let converged = metric_policy.has_converged(previous_loss, result.loss);
        previous_loss = result.loss;
        if converged || iter == max_iters {
            return Ok(result);
        }
        centroids = std::mem::take(&mut result.centroids);
    }
    unreachable!("weighted kmeans runs at least one iteration")
}

fn refine_weighted_kmeans<T: StreamingKMeansArrowType>(
    data: &FixedSizeListArray,
    weights: &[f64],
    base_losses: &[f64],
    initial_centroids: &FixedSizeListArray,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    max_iters: usize,
    on_progress: Arc<dyn Fn(u32, u32) + Send + Sync>,
) -> Result<WeightedKMeansResult<T>> {
    let mut centroids = streaming_kmeans_values::<T>(initial_centroids)?.to_vec();
    let mut previous_loss = f64::MAX;
    let max_iters = max_iters.max(1);
    for iter in 1..=max_iters {
        on_progress(iter as u32, max_iters as u32);
        let mut result =
            assign_weighted_points::<T>(data, weights, base_losses, &centroids, metric_policy)?;
        let converged = metric_policy.has_converged(previous_loss, result.loss);
        previous_loss = result.loss;
        if converged || iter == max_iters {
            return Ok(result);
        }
        centroids = std::mem::take(&mut result.centroids);
    }
    unreachable!("weighted kmeans refinement runs at least one iteration")
}

fn append_local_coreset<T: StreamingKMeansArrowType>(
    coreset: &mut WeightedCoreset<T>,
    data: &FixedSizeListArray,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    local_k: usize,
    max_iters: usize,
    on_progress: Arc<dyn Fn(u32, u32) + Send + Sync>,
) -> Result<()> {
    let dimension = data.value_length() as usize;
    // Dot keeps local k below the row count, which leaves a single row with zero
    let local_k = local_k.max(1);
    // Rows that fit the local budget are their own summaries: k-means cannot do
    // better, and its hierarchical form fails on a repeated row when asked for
    // one cluster per row.
    if data.len() <= local_k {
        for row in streaming_kmeans_values::<T>(data)?.chunks_exact(dimension) {
            coreset.push(row, 1.0, 0.0);
        }
        return Ok(());
    }
    let sample_rate = data.len().div_ceil(local_k).max(1);
    let kmeans = train_ivf_kmeans_step_arrow_array_no_loss(
        None,
        data,
        KMeansStepOptions {
            f32_l2: metric_policy.f32_l2(),
            dimension,
            metric_type: metric_policy.metric_type(),
            num_partitions: local_k,
            sample_rate,
            max_iters,
            disable_hierarchical: metric_policy.disable_local_hierarchical(),
            on_progress,
        },
    )?;
    let centroids = FixedSizeListArray::try_new_from_values(kmeans.centroids, dimension as i32)?;
    if streaming_kmeans_values::<T>(&centroids)?
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(Error::invalid_input(format!(
            "local streaming kmeans produced nonfinite centroid for metric {}",
            metric_policy.metric_type()
        )));
    }
    let kmeans = KMeans::with_centroids(
        centroids.values().clone(),
        dimension,
        metric_policy.metric_type(),
        f64::MAX,
    );
    let (membership, distances) =
        kmeans.compute_membership_and_distances_with_l2(data, metric_policy.f32_l2())?;
    let mut weights = vec![0.0; centroids.len()];
    let mut losses = vec![0.0; centroids.len()];
    for (row_idx, (member, distance)) in membership.into_iter().zip(distances).enumerate() {
        let (Some(member), Some(distance)) = (member, distance) else {
            continue;
        };
        validate_finite_kmeans_distance(
            distance,
            row_idx,
            metric_policy.metric_type(),
            "local streaming kmeans",
        )?;
        weights[member as usize] += 1.0;
        losses[member as usize] += metric_policy.local_summary_loss(distance);
    }

    let centroid_values = streaming_kmeans_values::<T>(&centroids)?;
    for centroid_idx in 0..centroids.len() {
        coreset.push(
            &centroid_values[centroid_idx * dimension..(centroid_idx + 1) * dimension],
            weights[centroid_idx],
            losses[centroid_idx],
        );
    }
    Ok(())
}

struct WeightedCluster<T: StreamingKMeansArrowType> {
    id: usize,
    indices: Vec<usize>,
    centroid: Vec<T::Native>,
    weight: f64,
    split_priority: f64,
    finalized: bool,
}

impl<T: StreamingKMeansArrowType> Clone for WeightedCluster<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            indices: self.indices.clone(),
            centroid: self.centroid.clone(),
            weight: self.weight,
            split_priority: self.split_priority,
            finalized: self.finalized,
        }
    }
}

impl<T: StreamingKMeansArrowType> Eq for WeightedCluster<T> {}

impl<T: StreamingKMeansArrowType> PartialEq for WeightedCluster<T> {
    fn eq(&self, other: &Self) -> bool {
        self.finalized == other.finalized
            && self.split_priority == other.split_priority
            && self.weight == other.weight
    }
}

impl<T: StreamingKMeansArrowType> Ord for WeightedCluster<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self.finalized, other.finalized) {
            (false, true) => std::cmp::Ordering::Greater,
            (true, false) => std::cmp::Ordering::Less,
            _ => self
                .split_priority
                .partial_cmp(&other.split_priority)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    self.weight
                        .partial_cmp(&other.weight)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }),
        }
    }
}

impl<T: StreamingKMeansArrowType> PartialOrd for WeightedCluster<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct WeightedHierarchicalKMeansParams<'a, T: StreamingKMeansArrowType> {
    dimension: usize,
    target_k: usize,
    metric_policy: &'a dyn StreamingFloatKMeansMetricPolicy<T>,
    max_iters: usize,
    on_progress: Arc<dyn Fn(u32, u32) + Send + Sync>,
}

fn weighted_subset<T: StreamingKMeansArrowType>(
    data_values: &[T::Native],
    weights: &[f64],
    losses: &[f64],
    indices: &[usize],
    dimension: usize,
) -> Result<(FixedSizeListArray, Vec<f64>, Vec<f64>)> {
    let mut values = Vec::with_capacity(indices.len() * dimension);
    let mut subset_weights = Vec::with_capacity(indices.len());
    let mut subset_losses = Vec::with_capacity(indices.len());
    for &idx in indices {
        values.extend_from_slice(&data_values[idx * dimension..(idx + 1) * dimension]);
        subset_weights.push(weights[idx]);
        subset_losses.push(losses[idx]);
    }
    Ok((
        streaming_kmeans_fsl_from_values::<T>(values, dimension)?,
        subset_weights,
        subset_losses,
    ))
}

/// Splits `cluster` in two by L2 around the row farthest from its centroid and
/// the row farthest from that one, or returns `None` when all its rows are
/// identical. Each seed row is nearest to itself, so both halves are non-empty
/// whenever the rows differ.
fn bisect_weighted_cluster<T: StreamingKMeansArrowType>(
    cluster: &WeightedCluster<T>,
    data_values: &[T::Native],
    weights: &[f64],
    losses: &[f64],
    dimension: usize,
    metric_policy: &dyn StreamingFloatKMeansMetricPolicy<T>,
    next_cluster_id: &mut usize,
) -> Result<Option<[WeightedCluster<T>; 2]>> {
    let row = |idx: usize| &data_values[idx * dimension..(idx + 1) * dimension];
    let farthest_from = |anchor: &[T::Native]| {
        cluster
            .indices
            .iter()
            .copied()
            .max_by(|&a, &b| squared_l2(row(a), anchor).total_cmp(&squared_l2(row(b), anchor)))
    };
    let Some(first) = farthest_from(&cluster.centroid) else {
        return Ok(None);
    };
    let Some(second) = farthest_from(row(first)) else {
        return Ok(None);
    };
    if squared_l2(row(first), row(second)) == 0.0 {
        return Ok(None);
    }
    let (near_first, near_second): (Vec<usize>, Vec<usize>) = cluster
        .indices
        .iter()
        .partition(|&&idx| squared_l2(row(idx), row(first)) <= squared_l2(row(idx), row(second)));
    let mut make_half = |indices: Vec<usize>| -> Result<WeightedCluster<T>> {
        let weight = indices.iter().map(|&idx| weights[idx]).sum::<f64>();
        let mut centroid = vec![T::Native::default(); dimension];
        for &idx in &indices {
            let row_weight = cast_weight::<T>(weights[idx], format_args!("bisected row {idx}"))?;
            for (sum, value) in centroid.iter_mut().zip(row(idx)) {
                *sum += *value * row_weight;
            }
        }
        if weight > 0.0 {
            let weight = cast_weight::<T>(weight, "bisected cluster")?;
            centroid
                .iter_mut()
                .for_each(|value| *value = *value / weight);
        } else {
            centroid.copy_from_slice(row(indices[0]));
        }
        let loss = indices
            .iter()
            .map(|&idx| losses[idx] + weights[idx] * squared_l2(row(idx), &centroid))
            .sum();
        let split_priority = metric_policy.split_priority(
            data_values,
            weights,
            &indices,
            &centroid,
            dimension,
            loss,
        );
        let id = *next_cluster_id;
        *next_cluster_id += 1;
        Ok(WeightedCluster {
            id,
            indices,
            centroid,
            weight,
            split_priority,
            finalized: true,
        })
    };
    let first = make_half(near_first)?;
    let second = make_half(near_second)?;
    Ok(Some([first, second]))
}

fn train_weighted_hierarchical_kmeans<T: StreamingKMeansArrowType>(
    data: &FixedSizeListArray,
    weights: &[f64],
    losses: &[f64],
    params: &WeightedHierarchicalKMeansParams<'_, T>,
) -> Result<FixedSizeListArray> {
    if data.len() == 0 {
        return Err(Error::index("empty weighted coreset"));
    }
    if weights.len() != data.len() || losses.len() != data.len() {
        return Err(Error::invalid_input(format!(
            "weighted hierarchical kmeans input lengths do not match: data={}, weights={}, losses={}",
            data.len(),
            weights.len(),
            losses.len()
        )));
    }

    let dimension = params.dimension;
    let target_k = params.target_k;
    let metric_policy = params.metric_policy;
    let max_iters = params.max_iters;
    let initial_k = 16_usize.min(target_k).min(data.len()).max(1);
    let initial = train_weighted_kmeans::<T>(
        data,
        weights,
        losses,
        initial_k,
        metric_policy,
        max_iters,
        params.on_progress.clone(),
    )?;

    let centroids = initial.centroids;
    let data_values = streaming_kmeans_values::<T>(data)?;
    let mut heap = std::collections::BinaryHeap::<WeightedCluster<T>>::new();
    let mut next_cluster_id = 0;
    for cluster_id in 0..initial_k {
        let mut indices = Vec::new();
        for (row_idx, member) in initial.membership.iter().enumerate() {
            if member.is_some_and(|member| member as usize == cluster_id) {
                indices.push(row_idx);
            }
        }
        if !indices.is_empty() {
            let centroid = centroids[cluster_id * dimension..(cluster_id + 1) * dimension].to_vec();
            let split_priority = metric_policy.split_priority(
                data_values,
                weights,
                &indices,
                &centroid,
                dimension,
                initial.cluster_losses[cluster_id],
            );
            heap.push(WeightedCluster {
                id: next_cluster_id,
                indices,
                centroid,
                weight: initial.cluster_weights[cluster_id],
                split_priority,
                finalized: false,
            });
            next_cluster_id += 1;
        }
    }

    while heap.len() < target_k {
        let mut cluster = heap
            .pop()
            .ok_or_else(|| Error::index("No weighted cluster can be further split"))?;
        if cluster.finalized {
            heap.push(cluster);
            break;
        }
        if cluster.indices.len() <= 1 {
            // A singleton can retain a large coreset loss while other clusters
            // still have multiple summaries to split.
            cluster.finalized = true;
            heap.push(cluster);
            continue;
        }

        let remaining_k = target_k - heap.len();
        let cluster_k = if cluster.indices.len() <= 16 {
            2.min(remaining_k).min(cluster.indices.len())
        } else {
            (cluster.indices.len() / 16).min(remaining_k).clamp(2, 16)
        };
        let (sub_data, sub_weights, sub_losses) =
            weighted_subset::<T>(data_values, weights, losses, &cluster.indices, dimension)?;
        let split = train_weighted_kmeans::<T>(
            &sub_data,
            &sub_weights,
            &sub_losses,
            cluster_k,
            metric_policy,
            max_iters.min(20),
            params.on_progress.clone(),
        )?;

        let mut assignments = vec![Vec::new(); cluster_k];
        let mut first_member = None;
        let mut all_same = true;
        for (local_idx, member) in split.membership.iter().enumerate() {
            let Some(member) = member else {
                continue;
            };
            if first_member.is_some_and(|first| first != *member) {
                all_same = false;
            } else if first_member.is_none() {
                first_member = Some(*member);
            }
            assignments[*member as usize].push(cluster.indices[local_idx]);
        }
        if all_same {
            cluster.finalized = true;
            heap.push(cluster);
            continue;
        }

        for (child_id, child_indices) in assignments.into_iter().enumerate() {
            if child_indices.is_empty() {
                continue;
            }
            let centroid =
                split.centroids[child_id * dimension..(child_id + 1) * dimension].to_vec();
            let split_priority = metric_policy.split_priority(
                data_values,
                weights,
                &child_indices,
                &centroid,
                dimension,
                split.cluster_losses[child_id],
            );
            heap.push(WeightedCluster {
                id: next_cluster_id,
                indices: child_indices,
                centroid,
                weight: split.cluster_weights[child_id],
                split_priority,
                finalized: false,
            });
            next_cluster_id += 1;
        }
    }

    // The split loop can stop with multi-row clusters left: a k-means split can
    // leave every row on one side even when the rows differ, which happens
    // under Dot, and a singleton at the top of the heap ends the loop. Bisect
    // the remaining multi-row clusters by L2 until `target_k` is reached, so
    // the count falls short only when the coreset holds fewer distinct rows.
    let mut clusters = heap.into_vec();
    let mut unsplittable = Vec::new();
    while clusters.len() + unsplittable.len() < target_k {
        let Some(position) = (0..clusters.len())
            .filter(|&position| clusters[position].indices.len() > 1)
            .max_by(|&a, &b| clusters[a].cmp(&clusters[b]))
        else {
            break;
        };
        let cluster = clusters.swap_remove(position);
        match bisect_weighted_cluster(
            &cluster,
            data_values,
            weights,
            losses,
            dimension,
            metric_policy,
            &mut next_cluster_id,
        )? {
            Some(halves) => clusters.extend(halves),
            None => unsplittable.push(cluster),
        }
    }
    clusters.append(&mut unsplittable);
    clusters.sort_by_key(|cluster| cluster.id);
    if clusters.len() < target_k {
        // Padding the count with clones of the heaviest cluster left partitions
        // whose centroid ties exactly with the original, which assignment keeps,
        // so they started empty. Reject instead, like the flat hierarchical
        // trainer: after the bisection above, the coreset has fewer distinct
        // rows than `target_k`.
        if data.len() < target_k {
            // Not the data's fault: the coreset summarizing the training sample
            // is smaller than the partition count, as Dot's can be when its only
            // chunk samples exactly `num_partitions` rows.
            return Err(Error::invalid_input(format!(
                "Cannot create {target_k} IVF partitions from {} weighted coreset rows: the \
                 coreset summarizing the training sample is smaller than the partition \
                 count. Increase sample_rate or reduce num_partitions.",
                data.len()
            )));
        }
        return Err(Error::invalid_input(format!(
            "Cannot create {target_k} IVF partitions: weighted k-means could only form {} \
             non-empty clusters from {} weighted coreset rows, and the rest could not be \
             split further. Reduce num_partitions to <= {} or provide more diverse data.",
            clusters.len(),
            data.len(),
            clusters.len()
        )));
    }
    // The split loop stops at `target_k`, and every `cluster_k` it takes is
    // bounded by what is left, so the count lands exactly on `target_k`.
    debug_assert_eq!(
        clusters.len(),
        target_k,
        "weighted kmeans formed {} clusters for target_k {target_k}",
        clusters.len()
    );

    let mut values = Vec::with_capacity(target_k * dimension);
    for cluster in clusters {
        values.extend_from_slice(&cluster.centroid);
    }
    streaming_kmeans_fsl_from_values::<T>(values, dimension)
}

async fn finish_streaming_ivf_training<T>(
    training_result: Result<T>,
    progress_tx: mpsc::UnboundedSender<u64>,
    on_progress: KMeansProgressCallback,
    progress_worker: lance_core::utils::tokio::JoinHandle<Result<()>>,
    trainer_name: &str,
) -> Result<T> {
    drop(progress_tx);
    drop(on_progress);
    let progress_result = match progress_worker.await {
        Ok(result) => result,
        Err(err) => Err(err.into()),
    };

    match training_result {
        Ok(value) => {
            progress_result?;
            Ok(value)
        }
        Err(training_error) => {
            if let Err(progress_error) = progress_result {
                warn!(
                    "{trainer_name} failed while its progress worker also failed: {progress_error}"
                );
            }
            Err(training_error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn train_streaming_coreset_ivf_model(
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    metric_type: MetricType,
    params: &IvfBuildParams,
    fragment_ids: Option<&[u32]>,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
    f32_l2: F32L2Kernel,
) -> Result<IvfModel> {
    streaming_kmeans_metric_policy(metric_type, f32_l2)?
        .train_coreset_ivf_model(StreamingCoresetTrainingRequest {
            dataset,
            column,
            dimension,
            metric_type,
            params,
            fragment_ids,
            progress,
        })
        .await
}

async fn train_streaming_float_coreset_ivf_model<P>(
    request: StreamingCoresetTrainingRequest<'_>,
    metric_policy: &P,
) -> Result<IvfModel>
where
    P: StreamingFloatKMeansMetricPolicy<Float32Type>
        + StreamingFloatKMeansMetricPolicy<Float64Type>,
{
    let (_, element_type) = get_vector_type(request.dataset.schema(), request.column)?;
    match element_type {
        DataType::Float64 => {
            train_streaming_coreset_ivf_model_with_algorithm(
                request,
                &FloatCoresetAlgorithm::<Float64Type>::new(metric_policy),
            )
            .await
        }
        DataType::Float16 | DataType::Float32 | DataType::Int8 => {
            train_streaming_coreset_ivf_model_with_algorithm(
                request,
                &FloatCoresetAlgorithm::<Float32Type>::new(metric_policy),
            )
            .await
        }
        _ => Err(Error::invalid_input(format!(
            "streaming coreset IVF does not support {} vector values with metric {}",
            element_type, request.metric_type
        ))),
    }
}

async fn train_streaming_coreset_ivf_model_with_algorithm<A: StreamingCoresetAlgorithm>(
    request: StreamingCoresetTrainingRequest<'_>,
    algorithm: &A,
) -> Result<IvfModel> {
    let StreamingCoresetTrainingRequest {
        dataset,
        column,
        dimension,
        metric_type,
        params,
        fragment_ids,
        progress,
    } = request;
    let metric_policy = algorithm.metric_policy();
    let num_partitions = params.num_partitions.unwrap_or(32);
    let streaming_sample_rate = params.streaming_sample_rate.unwrap();
    let total_sample_rate = params.sample_rate;
    let mut remaining_sample_rate = total_sample_rate;
    let mut max_training_vectors = 0;
    let mut total_training_vectors = 0;
    let fixed_sampler = if fragment_ids.is_none() {
        FixedIvfTrainingSampler::try_new(dataset, column)?
    } else {
        None
    };
    let selection_rows = match fragment_ids {
        Some(fragment_ids) => dataset.count_rows_in_fragments(fragment_ids).await?,
        None => dataset.count_rows(None).await?,
    };
    let requested_rows = num_partitions * total_sample_rate;
    let fixed_sample_ranges = fixed_sampler.as_ref().map(|sampler| {
        generate_fixed_training_ranges(
            selection_rows,
            selection_rows.min(requested_rows),
            dataset.table_state.storage.as_ref().block_size(),
            sampler.byte_width,
        )
    });
    // A row sampled by two steps can end up as two identical summaries, which
    // the final k-means cannot split, so resampled steps skip drawn rows.
    // Multivector columns, whose rows hold many vectors, keep independent draws.
    let drawn_offsets = (fixed_sampler.is_none()
        && matches!(
            get_vector_type(dataset.schema(), column)?.0,
            DataType::FixedSizeList(_, _)
        ))
    .then(|| Arc::new(Mutex::new(RoaringTreemap::new())));
    let independent_steps = fixed_sampler.is_none() && drawn_offsets.is_none();
    let mut sample_offset = 0;
    let mut requested_read = 0;

    let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<u64>();
    let progress_worker = {
        let progress = progress.clone();
        lance_core::utils::tokio::spawn(async move {
            while let Some(iter) = progress_rx.recv().await {
                progress.stage_progress("train_ivf", iter).await?;
            }
            Result::Ok(())
        })
    };

    let on_progress: Arc<dyn Fn(u32, u32) + Send + Sync> = {
        let progress_tx = progress_tx.clone();
        let cumulative_iters = std::sync::atomic::AtomicU64::new(0);
        let progress_interval = streaming_ivf_progress_interval();
        Arc::new(move |_iter: u32, _max_iters: u32| {
            let total = cumulative_iters.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if should_report_streaming_ivf_progress(total, progress_interval) {
                let _ = progress_tx.send(total);
            }
        })
    };

    let training_result = async {
        let coreset_rate = streaming_coreset_rate(
            total_sample_rate,
            streaming_sample_rate,
            params.streaming_coreset_rate,
        );
        let coreset_budget = num_partitions
            .saturating_mul(coreset_rate)
            .max(num_partitions);
        let total_steps = total_sample_rate.div_ceil(streaming_sample_rate);
        let has_decoupled_budget = params.streaming_coreset_rate.is_some();
        let initial_capacity = coreset_budget.min(num_partitions.saturating_mul(16));
        let mut coreset = algorithm.new_coreset(dimension, initial_capacity);
        let not_enough_vectors = |sampled: usize| {
            Error::index(format!(
                "Not enough training vectors for streaming coreset IVF with metric {}. Requires at least {} rows but sampled {} rows",
                metric_type, num_partitions, sampled
            ))
        };
        let mut step = 0;
        while remaining_sample_rate > 0 {
            let step_sample_rate = remaining_sample_rate.min(streaming_sample_rate);
            remaining_sample_rate -= step_sample_rate;
            let step_sample_size = num_partitions * step_sample_rate;
            requested_read += step_sample_size;
            step += 1;
            info!(
                "Streaming coreset IVF training for metric {}: step {}, sample_rate={}, sample_size={}",
                metric_type, step, step_sample_rate, step_sample_size
            );

            let (training_data, sampled_metric) = if let (Some(sample_ranges), Some(sampler)) =
                (&fixed_sample_ranges, &fixed_sampler)
            {
                // Each step reads its share of the planned rows, so a selection
                // smaller than the requested sample still reaches every step.
                let chunk_end = (requested_read as u128 * sample_ranges.num_rows() as u128
                    / requested_rows as u128) as usize;
                let ranges = sample_ranges.chunk(sample_offset, chunk_end - sample_offset);
                sample_offset += ranges.iter().map(range_len).sum::<usize>();
                sampler.sample_ranges(&ranges, metric_type).await?
            } else {
                // Each step draws at most its share of the selection, nulls
                // included, so nulls cannot leave the later steps short of rows.
                let max_drawn = (requested_read as u128 * selection_rows as u128
                    / requested_rows as u128) as usize;
                sample_ivf_training_chunk(
                    dataset,
                    column,
                    step_sample_size,
                    metric_type,
                    fragment_ids,
                    drawn_offsets
                        .as_ref()
                        .map(|drawn_offsets| (drawn_offsets, max_drawn)),
                )
                .await?
            };
            let training_data = algorithm.prepare_sample(training_data, sampled_metric)?;
            // Independent draws can repeat rows, so each must cover the partitions
            if independent_steps && training_data.len() < num_partitions {
                return Err(not_enough_vectors(training_data.len()));
            }

            max_training_vectors = max_training_vectors.max(training_data.len());
            total_training_vectors += training_data.len();
            let local_k = metric_policy.local_coreset_k(
                num_partitions,
                training_data.len(),
                coreset_rate,
                total_steps,
                has_decoupled_budget,
            );
            // Per-step null density is not known in advance. Retain enough summaries
            // to reach the partition target before returning to the normal local budget.
            let partition_floor =
                num_partitions.saturating_sub(algorithm.coreset_len(&coreset));
            let local_k = local_k.max(partition_floor).min(training_data.len());
            let mut chunk_coreset = algorithm.new_coreset(dimension, local_k);
            algorithm.append_local_coreset(
                &mut chunk_coreset,
                &training_data,
                local_k,
                params.max_iters,
                on_progress.clone(),
            )?;
            algorithm.append_coreset(&mut coreset, chunk_coreset)?;
            algorithm.reduce_coreset(&mut coreset, dimension, coreset_budget)?;
            info!(
                "Streaming coreset IVF step {} compressed {} vectors into {} summaries for metric {}",
                step,
                total_training_vectors,
                algorithm.coreset_len(&coreset),
                metric_type
            );
        }
        // A short selection or dense nulls can leave a step fewer rows than
        // partitions, or none, so only the sample as a whole must cover them.
        if total_training_vectors < num_partitions {
            return Err(not_enough_vectors(total_training_vectors));
        }

        let coreset_len = algorithm.coreset_len(&coreset);
        let mut centroids = algorithm.train_centroids(
            coreset,
            dimension,
            num_partitions,
            params.max_iters,
            on_progress.clone(),
        )?;
        if params.streaming_refine_passes > 0 {
            info!(
                "Running {} streaming raw-vector refinement pass(es) for metric {}",
                params.streaming_refine_passes, metric_type
            );
            centroids =
                if let (Some(sample_ranges), Some(sampler)) = (&fixed_sample_ranges, &fixed_sampler)
                {
                    algorithm
                        .refine_with_sampler(
                            sampler,
                            num_partitions * streaming_sample_rate,
                            sample_ranges,
                            &centroids,
                            params.streaming_refine_passes,
                            on_progress.clone(),
                        )
                        .await?
                } else {
                    algorithm
                        .refine_with_resampling(
                            dataset,
                            column,
                            total_sample_rate,
                            streaming_sample_rate,
                            num_partitions,
                            &centroids,
                            fragment_ids,
                            params.streaming_refine_passes,
                            on_progress.clone(),
                        )
                        .await?
                };
        }

        // Float16 samples are widened for coreset training, but residuals and
        // query preprocessing require centroids in the vector column's type.
        if get_vector_type(dataset.schema(), column)?.1 == DataType::Float16 {
            let values = arrow::compute::cast(centroids.values(), &DataType::Float16)?;
            centroids = FixedSizeListArray::try_new_from_values(values, dimension as i32)?;
        }

        Ok((IvfModel::new(centroids, None), coreset_len))
    }
    .await;

    let (ivf_model, coreset_len) = finish_streaming_ivf_training(
        training_result,
        progress_tx,
        on_progress,
        progress_worker,
        "Streaming coreset IVF training",
    )
    .await?;

    info!(
        "Streaming coreset IVF for metric {} sampled {} vectors total; max in-memory training vectors per step: {}; coreset summaries: {}",
        metric_type, total_training_vectors, max_training_vectors, coreset_len
    );

    Ok(ivf_model)
}

#[allow(clippy::too_many_arguments)]
async fn train_streaming_ivf_model(
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    metric_type: MetricType,
    params: &IvfBuildParams,
    fragment_ids: Option<&[u32]>,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
    f32_l2: F32L2Kernel,
) -> Result<IvfModel> {
    let num_partitions = params.num_partitions.unwrap_or(32);
    if num_partitions > 256 {
        return train_streaming_coreset_ivf_model(
            dataset,
            column,
            dimension,
            metric_type,
            params,
            fragment_ids,
            progress,
            f32_l2,
        )
        .await;
    }
    let streaming_sample_rate = params.streaming_sample_rate.unwrap();
    let total_sample_rate = params.sample_rate;
    let mut remaining_sample_rate = total_sample_rate;
    let mut centroids = params.centroids.clone();
    let mut max_training_vectors = 0;
    let mut total_training_vectors = 0;
    let selection_rows = match fragment_ids {
        Some(fragment_ids) => dataset.count_rows_in_fragments(fragment_ids).await?,
        None => dataset.count_rows(None).await?,
    };
    let requested_rows = num_partitions.saturating_mul(total_sample_rate).max(1);
    let drawn_offsets = matches!(
        get_vector_type(dataset.schema(), column)?.0,
        DataType::FixedSizeList(_, _)
    )
    .then(|| Arc::new(Mutex::new(RoaringTreemap::new())));

    let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<u64>();
    let progress_worker = {
        let progress = progress.clone();
        lance_core::utils::tokio::spawn(async move {
            while let Some(iter) = progress_rx.recv().await {
                progress.stage_progress("train_ivf", iter).await?;
            }
            Result::Ok(())
        })
    };

    let on_progress: Arc<dyn Fn(u32, u32) + Send + Sync> = {
        let progress_tx = progress_tx.clone();
        let cumulative_iters = std::sync::atomic::AtomicU64::new(0);
        Arc::new(move |_iter: u32, _max_iters: u32| {
            let total = cumulative_iters.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let _ = progress_tx.send(total);
        })
    };

    let training_result = async {
        let mut step = 0;
        let mut requested_read = 0usize;
        let mut has_trained = false;
        let mut pending_initial: Vec<FixedSizeListArray> = Vec::new();
        let mut pending_initial_rows = 0usize;
        while remaining_sample_rate > 0 {
            // Divide remaining rate evenly across the remaining steps so a small
            // remainder cannot starve the final step down to 1 row per centroid.
            let remaining_steps = remaining_sample_rate.div_ceil(streaming_sample_rate);
            let step_sample_rate = remaining_sample_rate.div_ceil(remaining_steps);
            let step_sample_size = num_partitions * step_sample_rate;
            remaining_sample_rate -= step_sample_rate;
            requested_read = requested_read.saturating_add(step_sample_size);
            step += 1;
            info!(
                "Streaming IVF training: step {}, sample_rate={}, sample_size={}",
                step, step_sample_rate, step_sample_size
            );

            let max_drawn = (requested_read as u128 * selection_rows as u128
                / requested_rows as u128) as usize;
            let (training_data, mt) = sample_ivf_training_chunk(
                dataset,
                column,
                step_sample_size,
                metric_type,
                fragment_ids,
                drawn_offsets
                    .as_ref()
                    .map(|drawn_offsets| (drawn_offsets, max_drawn)),
            )
            .await?;

            total_training_vectors += training_data.len();

            let (training_data, effective_step_rate) = if !has_trained {
                if pending_initial_rows + training_data.len() < num_partitions {
                    if !training_data.is_empty() {
                        pending_initial_rows += training_data.len();
                        pending_initial.push(training_data);
                    }
                    continue;
                }
                let combined = if pending_initial.is_empty() {
                    training_data
                } else {
                    pending_initial.push(training_data);
                    let refs: Vec<&dyn Array> =
                        pending_initial.iter().map(|a| a as &dyn Array).collect();
                    let merged = arrow::compute::concat(&refs)?
                        .as_fixed_size_list()
                        .clone();
                    pending_initial.clear();
                    pending_initial_rows = 0;
                    merged
                };
                let rate = combined.len().div_ceil(num_partitions).max(1);
                (combined, rate)
            } else if training_data.len() < num_partitions {
                warn!(
                    "Streaming IVF training step {} sampled {} valid rows (< {} partitions); keeping existing centroids and continuing",
                    step,
                    training_data.len(),
                    num_partitions
                );
                continue;
            } else {
                (training_data, step_sample_rate)
            };

            max_training_vectors = max_training_vectors.max(training_data.len());
            if params.sample_rate >= 1024 && training_data.value_type() == DataType::Float16 {
                warn!(
                    "Large sample_rate ({} >= 1024) for float16 vectors is possible to result in all zeros cluster centroid",
                    params.sample_rate
                );
            }

            let kmeans = train_ivf_kmeans_step_arrow_array_no_loss(
                centroids.clone(),
                &training_data,
                KMeansStepOptions {
                    f32_l2,
                    dimension: training_data.value_length() as usize,
                    metric_type: mt,
                    num_partitions,
                    sample_rate: effective_step_rate,
                    max_iters: params.max_iters,
                    disable_hierarchical: false,
                    on_progress: on_progress.clone(),
                },
            )?;
            let trained_centroids = Arc::new(FixedSizeListArray::try_new_from_values(
                kmeans.centroids,
                dimension as i32,
            )?);
            centroids = Some(trained_centroids);
            has_trained = true;
        }

        if !has_trained {
            return Err(Error::index(format!(
                "Not enough training vectors for streaming IVF. Requires at least {} rows but sampled {} rows",
                num_partitions, total_training_vectors
            )));
        }
        let centroids = centroids.ok_or_else(|| Error::index("No IVF centroids trained"))?;
        Ok(IvfModel::new((*centroids).clone(), None))
    }
    .await;

    let ivf_model = finish_streaming_ivf_training(
        training_result,
        progress_tx,
        on_progress,
        progress_worker,
        "Streaming IVF training",
    )
    .await?;

    info!(
        "Streaming IVF training sampled {} vectors total; max in-memory training vectors per step: {}",
        total_training_vectors, max_training_vectors
    );

    Ok(ivf_model)
}

/// Train IVF partitions using kmeans.
async fn train_ivf_model(
    centroids: Option<Arc<FixedSizeListArray>>,
    data: &FixedSizeListArray,
    distance_type: DistanceType,
    params: &IvfBuildParams,
    progress: std::sync::Arc<dyn lance_index::progress::IndexBuildProgress>,
    training: IvfTraining,
) -> Result<IvfModel> {
    assert!(
        distance_type != DistanceType::Cosine,
        "Cosine metric should be done by normalized L2 distance",
    );
    let values = data.values();
    let dim = data.value_length() as usize;
    match (values.data_type(), distance_type) {
        (DataType::Float16, _) => {
            do_train_ivf_model::<Float16Type>(
                centroids,
                values.as_primitive::<Float16Type>(),
                dim,
                distance_type,
                params,
                progress.clone(),
                training,
            )
            .await
        }
        (DataType::Float32, _) => {
            do_train_ivf_model::<Float32Type>(
                centroids,
                values.as_primitive::<Float32Type>(),
                dim,
                distance_type,
                params,
                progress.clone(),
                training,
            )
            .await
        }
        (DataType::Float64, _) => {
            do_train_ivf_model::<Float64Type>(
                centroids,
                values.as_primitive::<Float64Type>(),
                dim,
                distance_type,
                params,
                progress.clone(),
                training,
            )
            .await
        }
        (DataType::Int8, DistanceType::L2)
        | (DataType::Int8, DistanceType::Dot)
        | (DataType::Int8, DistanceType::Cosine) => {
            do_train_ivf_model::<Float32Type>(
                centroids,
                data.convert_to_floating_point()?
                    .values()
                    .as_primitive::<Float32Type>(),
                dim,
                distance_type,
                params,
                progress.clone(),
                training,
            )
            .await
        }
        (DataType::UInt8, DistanceType::Hamming) => {
            do_train_ivf_model::<UInt8Type>(
                centroids,
                values.as_primitive::<UInt8Type>(),
                dim,
                distance_type,
                params,
                progress.clone(),
                training,
            )
            .await
        }
        _ => Err(Error::index(format!(
            "Unsupported data type {} with distance type {}",
            values.data_type(),
            distance_type
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_index::vector::kmeans::KMeansAlgorithm;

    use std::collections::HashSet;
    use std::f32::consts::TAU;
    use std::iter::repeat_n;
    use std::ops::Range;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use arrow_array::types::UInt64Type;
    use arrow_array::{
        FixedSizeListArray, Float16Array, Float32Array, Float64Array, Int8Array, RecordBatch,
        RecordBatchIterator, RecordBatchReader, UInt16Array, UInt64Array, make_array,
    };
    use arrow_buffer::{BooleanBuffer, NullBuffer};
    use arrow_schema::{DataType, Field, Schema};
    use half::f16;
    use itertools::Itertools;
    use lance_core::ROW_ID;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{ArrayGeneratorExt, BatchCount, Dimension, RowCount, array, gen_batch};
    use lance_index::VECTOR_INDEX_VERSION;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::progress::noop_progress;
    use lance_index::scalar::OldIndexDataFilter;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_linalg::distance::l2_distance_batch_into;
    use lance_testing::datagen::{
        generate_random_array, generate_random_array_with_range, generate_random_array_with_seed,
        generate_scaled_random_array, sample_without_replacement,
    };
    use rand::{rng, seq::SliceRandom};
    use rstest::rstest;
    use tokio::sync::Notify;

    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use crate::index::prefilter::DatasetPreFilter;
    use crate::index::vector::IndexFileVersion;
    use crate::index::vector::StageParams;
    use crate::index::vector::details::{vector_index_details, vector_index_details_default};
    use crate::index::{DatasetIndexExt, IndexSegment, loading::DatasetIndexInternalExt};
    use crate::utils::test::{copy_test_data_to_tmp, rerun_in_child_process};

    mod int8_rebalance;
    mod optimize;
    mod streaming_bounds;

    const DIM: usize = 32;

    #[derive(Debug)]
    struct BlockingFailingProgress {
        is_first_call: AtomicBool,
        is_callback_active: Arc<AtomicBool>,
        callback_started: Arc<Notify>,
        release_callback: Arc<Notify>,
    }

    #[lance_derive::async_trait]
    impl lance_index::progress::IndexBuildProgress for BlockingFailingProgress {
        async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
            Ok(())
        }

        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            if self.is_first_call.swap(false, Ordering::SeqCst) {
                self.is_callback_active.store(true, Ordering::SeqCst);
                self.callback_started.notify_one();
                self.release_callback.notified().await;
                self.is_callback_active.store(false, Ordering::SeqCst);
                return Err(Error::io("injected progress failure"));
            }
            Ok(())
        }

        async fn stage_complete(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_shared_quantizer_model_compares_skipped_payloads() {
        let codebook = |offset| {
            let values = Float32Array::from_iter_values((0..32).map(|v| v as f32 + offset));
            FixedSizeListArray::try_new_from_values(values, 2).unwrap()
        };
        let pq1 = Quantizer::Product(ProductQuantizer::new(
            1,
            4,
            2,
            codebook(0.0),
            DistanceType::L2,
        ));
        let pq2 = Quantizer::Product(ProductQuantizer::new(
            1,
            4,
            2,
            codebook(100.0),
            DistanceType::L2,
        ));
        assert!(!shared_quantizer_model(&pq1, &pq2));

        let rq1 = Quantizer::Rabit(RabitQuantizer::new_with_rotation::<Float32Type>(
            1,
            8,
            lance_index::vector::bq::RQRotationType::Matrix,
        ));
        let rq2 = Quantizer::Rabit(RabitQuantizer::new_with_rotation::<Float32Type>(
            1,
            8,
            lance_index::vector::bq::RQRotationType::Matrix,
        ));
        assert!(!shared_quantizer_model(&rq1, &rq2));
    }

    async fn compute_test_ivf_loss(dataset: &Dataset, column: &str, ivf: &IvfModel) -> f64 {
        let centroids = ivf
            .centroids_array()
            .expect("test IVF model should include centroids");
        let mut scanner = dataset.scan();
        scanner.project(&[column]).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let data = batch
            .column_by_name(column)
            .expect("test vector column should exist")
            .as_fixed_size_list()
            .clone();
        let kmeans = KMeans::with_centroids(
            centroids.values().clone(),
            centroids.value_length() as usize,
            DistanceType::L2,
            f64::MAX,
        );
        kmeans.compute_loss(&data).unwrap()
    }

    // Verifies LANCE_INCLUDE_VECTOR_CENTROIDS env var is honored by
    // maybe_centroids_for_stats: unset or truthy values include the centroids
    // (unset also logs a one-time warning), and falsy values omit them.
    #[rstest]
    #[case::unset(None, true)]
    #[case::one(Some("1"), true)]
    #[case::true_lowercase(Some("true"), true)]
    #[case::true_uppercase(Some("TRUE"), true)]
    #[case::on(Some("on"), true)]
    #[case::yes(Some("yes"), true)]
    #[case::y(Some("y"), true)]
    #[case::zero(Some("0"), false)]
    #[case::false_lowercase(Some("false"), false)]
    #[case::false_uppercase(Some("FALSE"), false)]
    #[case::no(Some("no"), false)]
    #[case::off(Some("off"), false)]
    fn test_maybe_centroids_for_stats_env_var(#[case] value: Option<&str>, #[case] included: bool) {
        if rerun_in_child_process(&[(LANCE_INCLUDE_VECTOR_CENTROIDS_ENV, value)]) {
            return;
        }
        let centroids = Float32Array::from(vec![1.0_f32, 2.0, 3.0, 4.0]);
        let centroids = FixedSizeListArray::try_new_from_values(centroids, 2).unwrap();
        let expected = included.then(|| vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        assert_eq!(maybe_centroids_for_stats(&centroids).unwrap(), expected);
    }

    // Verifies that when centroids are omitted, the serialized stats JSON does
    // not contain the `centroids` field at all (instead of an explicit null),
    // since downstream code distinguishes missing from null.
    #[test]
    fn test_stats_centroids_omitted_when_disabled() {
        let stats = IvfIndexStatistics {
            index_type: "IVF_PQ".to_string(),
            uuid: "uuid".to_string(),
            uri: "uri".to_string(),
            metric_type: "l2".to_string(),
            num_partitions: 0,
            sub_index: serde_json::Value::Null,
            partitions: vec![],
            centroids: None,
            loss: None,
            index_file_version: IndexFileVersion::V3,
        };
        let json = serde_json::to_value(&stats).unwrap();
        assert!(json.get("centroids").is_none());
    }

    /// This goal of this function is to generate data that behaves in a very deterministic way so that
    /// we can evaluate the correctness of an IVF_PQ implementation.  Currently it is restricted to the
    /// L2 distance metric.
    ///
    /// First, we generate a set of centroids.  These are generated randomly but we ensure that is
    /// sufficient distance between each of the centroids.
    ///
    /// Then, we generate 256 vectors per centroid.  Each vector is generated by making a line by
    /// adding / subtracting [1,1,1...,1] (with the centroid in the middle)
    ///
    /// The trained result should have our generated centroids (without these centroids actually being
    /// a part of the input data) and the PQ codes for every data point should be identical and, given
    /// any three data points a, b, and c that are in the same centroid then the distance between a and
    /// b should be different than the distance between a and c.
    struct WellKnownIvfPqData {
        dim: u32,
        num_centroids: u32,
        centroids: Option<Float32Array>,
        vectors: Option<Float32Array>,
    }

    impl WellKnownIvfPqData {
        // Right now we are assuming 8-bit codes
        const VALS_PER_CODE: u32 = 256;
        const COLUMN: &'static str = "vector";

        fn new(dim: u32, num_centroids: u32) -> Self {
            Self {
                dim,
                num_centroids,
                centroids: None,
                vectors: None,
            }
        }

        fn generate_centroids(dim: u32, num_centroids: u32) -> Float32Array {
            const MAX_ATTEMPTS: u32 = 10;
            let distance_needed = (dim as f32).sqrt() * Self::VALS_PER_CODE as f32 * 2_f32;
            let mut attempts_remaining = MAX_ATTEMPTS;
            let num_values = dim * num_centroids;
            while attempts_remaining > 0 {
                // Use some biggish numbers to ensure we get the distance we want but make them positive
                // and not too big for easier debugging.
                let centroids: Float32Array =
                    generate_scaled_random_array(num_values as usize, 0_f32, 1000_f32);
                let mut broken = false;
                for (index, centroid) in centroids.values().chunks_exact(dim as usize).enumerate() {
                    let offset = (index + 1) * dim as usize;
                    let length = centroids.len() - offset;
                    if length == 0 {
                        // This will be true for the last item since we ignore comparison with self
                        continue;
                    }
                    let mut distances = vec![0.0; length / dim as usize];
                    l2_distance_batch_into(
                        centroid,
                        &centroids.values()[offset..offset + length],
                        dim as usize,
                        &mut distances,
                    );
                    let min_distance = distances.into_iter().min_by(|a, b| a.total_cmp(b)).unwrap();
                    // In theory we could just replace this one vector but, out of laziness, we just retry all of them
                    if min_distance < distance_needed {
                        broken = true;
                        break;
                    }
                }
                if !broken {
                    return centroids;
                }
                attempts_remaining -= 1;
            }
            panic!(
                "Unable to generate centroids with sufficient distance after {} attempts",
                MAX_ATTEMPTS
            );
        }

        fn get_centroids(&mut self) -> &Float32Array {
            let dim = self.dim;
            let num_centroids = self.num_centroids;
            self.centroids
                .get_or_insert_with(|| Self::generate_centroids(dim, num_centroids))
        }

        fn get_centroids_as_list_arr(&mut self) -> Arc<FixedSizeListArray> {
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    self.get_centroids().clone(),
                    self.dim as i32,
                )
                .unwrap(),
            )
        }

        fn generate_vectors(
            dim: u32,
            num_centroids: u32,
            centroids: &Float32Array,
        ) -> Float32Array {
            let dim = dim as usize;
            let mut vectors: Vec<f32> =
                vec![0_f32; Self::VALS_PER_CODE as usize * dim * num_centroids as usize];
            for (centroid, dst_batch) in centroids
                .values()
                .chunks_exact(dim)
                .zip(vectors.chunks_exact_mut(dim * Self::VALS_PER_CODE as usize))
            {
                for (offset, dst) in (-128..0).chain(1..129).zip(dst_batch.chunks_exact_mut(dim)) {
                    for (cent_val, dst_val) in centroid.iter().zip(dst) {
                        *dst_val = *cent_val + offset as f32;
                    }
                }
            }
            Float32Array::from(vectors)
        }

        fn get_vectors(&mut self) -> &Float32Array {
            let dim = self.dim;
            let num_centroids = self.num_centroids;
            let centroids = self.get_centroids().clone();
            self.vectors
                .get_or_insert_with(|| Self::generate_vectors(dim, num_centroids, &centroids))
        }

        fn get_vector(&mut self, idx: u32) -> Float32Array {
            let dim = self.dim as usize;
            let vectors = self.get_vectors();
            let start = idx as usize * dim;
            vectors.slice(start, dim)
        }

        fn generate_batches(&mut self) -> impl RecordBatchReader + Send + 'static {
            let dim = self.dim as usize;
            let vectors_array = self.get_vectors();

            let schema = Arc::new(Schema::new(vec![Field::new(
                Self::COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            )]));
            let array = Arc::new(
                FixedSizeListArray::try_new_from_values(vectors_array.clone(), dim as i32).unwrap(),
            );
            let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
            RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema)
        }

        async fn generate_dataset(&mut self, test_uri: &str) -> Result<Dataset> {
            let batches = self.generate_batches();
            Dataset::write(batches, test_uri, None).await
        }

        async fn check_index<F: Fn(u64) -> Option<u64>>(
            &mut self,
            index: &IVFIndex,
            prefilter: Arc<dyn PreFilter>,
            ids_to_test: &[u64],
            row_id_map: F,
        ) {
            const ROWS_TO_TEST: u32 = 500;
            let num_vectors = ids_to_test.len() as u32 / self.dim;
            let num_tests = ROWS_TO_TEST.min(num_vectors);
            let row_ids_to_test = sample_without_replacement(ids_to_test, num_tests);
            for row_id in row_ids_to_test {
                let row = self.get_vector(row_id as u32);
                let query = Query {
                    column: Self::COLUMN.to_string(),
                    key: Arc::new(row),
                    k: 5,
                    lower_bound: None,
                    upper_bound: None,
                    minimum_nprobes: 1,
                    maximum_nprobes: None,
                    search_effort: 0.5,
                    ef: None,
                    refine_factor: None,
                    metric_type: Some(MetricType::L2),
                    use_index: true,
                    query_parallelism: lance_index::vector::DEFAULT_QUERY_PARALLELISM,
                    dist_q_c: 0.0,
                    approx_mode: Default::default(),
                    segment_ef: Default::default(),
                    rq_graph_scoring: Default::default(),
                };
                let (partitions, _) = index.find_partitions(&query).unwrap();
                let nearest_partition_id = partitions.value(0) as usize;
                let search_result = index
                    .search_in_partition(
                        nearest_partition_id,
                        &query,
                        prefilter.clone(),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();

                let found_ids = search_result.column(1);
                let found_ids = found_ids.as_any().downcast_ref::<UInt64Array>().unwrap();
                let expected_id = row_id_map(row_id);

                match expected_id {
                    // Original id was deleted, results can be anything, just make sure they don't
                    // include the original id
                    None => assert!(!found_ids.iter().any(|f_id| f_id.unwrap() == row_id)),
                    // Original id remains or was remapped, make sure expected id in results
                    Some(expected_id) => {
                        assert!(found_ids.iter().any(|f_id| f_id.unwrap() == expected_id))
                    }
                };
                // The invalid row id should never show up in results
                assert!(
                    !found_ids
                        .iter()
                        .any(|f_id| f_id.unwrap() == RowAddress::TOMBSTONE_ROW)
                );
            }
        }
    }

    async fn generate_test_dataset(
        test_uri: &str,
        range: Range<f32>,
    ) -> (Dataset, Arc<FixedSizeListArray>) {
        generate_test_dataset_with_rows(test_uri, range, 1000).await
    }

    async fn generate_test_dataset_with_rows(
        test_uri: &str,
        range: Range<f32>,
        num_rows: usize,
    ) -> (Dataset, Arc<FixedSizeListArray>) {
        let vectors = generate_random_array_with_range::<Float32Type>(num_rows * DIM, range);
        let metadata: HashMap<String, String> = vec![("test".to_string(), "ivf_pq".to_string())]
            .into_iter()
            .collect();

        let schema = Arc::new(
            Schema::new(vec![Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                true,
            )])
            .with_metadata(metadata),
        );
        let array = Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap());
        let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();

        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let dataset = Dataset::write(batches, test_uri, None).await.unwrap();
        (dataset, array)
    }

    #[tokio::test]
    async fn test_create_ivf_rejects_zero_target_partition_size() {
        assert_zero_target_rejected(IvfBuildParams::with_target_partition_size(0)).await;
    }

    #[tokio::test]
    async fn test_create_ivf_rejects_zero_target_with_num_partitions() {
        assert_zero_target_rejected(IvfBuildParams {
            target_partition_size: Some(0),
            ..IvfBuildParams::new(20)
        })
        .await;
    }

    #[tokio::test]
    async fn test_create_ivf_rejects_zero_target_with_centroids() {
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![0.0; 2 * DIM]),
                DIM as i32,
            )
            .unwrap(),
        );
        assert_zero_target_rejected(IvfBuildParams {
            target_partition_size: Some(0),
            centroids: Some(centroids),
            ..Default::default()
        })
        .await;
    }

    async fn assert_zero_target_rejected(ivf_params: IvfBuildParams) {
        let test_dir = TempStrDir::default();
        let (mut dataset, _) = generate_test_dataset(test_dir.as_str(), 0.0..1.0).await;
        let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf_params);
        let err = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string()
                .contains("target_partition_size must be greater than zero"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_create_ivf_pq_with_centroids() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (mut dataset, vector_array) = generate_test_dataset(test_uri, 0.0..1.0).await;

        let centroids = generate_random_array(2 * DIM);
        let ivf_centroids = FixedSizeListArray::try_new_from_values(centroids, DIM as i32).unwrap();
        let ivf_params = IvfBuildParams::try_with_centroids(2, Arc::new(ivf_centroids)).unwrap();

        let codebook = Arc::new(generate_random_array(256 * DIM));
        let pq_params = PQBuildParams::with_codebook(4, 8, codebook);

        let params = VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf_params, pq_params);

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let sample_query = vector_array.value(10);
        let query = sample_query.as_primitive::<Float32Type>();
        let results = dataset
            .scan()
            .nearest("vector", query, 5)
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(1, results.len());
        assert_eq!(5, results[0].num_rows());
    }

    /// A precomputed partitions file is user data. Its ids index the centroids
    /// in the transform, so IVF_PQ's residual step and IVF_RQ's distance to the
    /// chosen centroid reach a bad id before the shuffler's own range check
    /// (`v3/shuffler.rs`) can run.
    #[rstest]
    #[case::ivf_pq(IndexType::IvfPq)]
    #[case::ivf_rq(IndexType::IvfRq)]
    #[tokio::test]
    async fn test_create_index_rejects_out_of_range_precomputed_partition(
        #[case] index_type: IndexType,
    ) {
        let test_dir = TempStrDir::default();
        let test_uri = format!("{}/ds", test_dir.as_str());
        let partitions_uri = format!("{}/parts", test_dir.as_str());

        let (mut dataset, _) = generate_test_dataset(&test_uri, 0.0..1.0).await;
        let num_rows = dataset.count_rows(None).await.unwrap() as u64;

        // Partition 7 does not exist in a 2-partition index.
        let parts_schema = Arc::new(Schema::new(vec![
            Field::new("row_id", DataType::UInt64, false),
            Field::new("partition", DataType::UInt32, false),
        ]));
        let parts_batch = RecordBatch::try_new(
            parts_schema.clone(),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..num_rows)),
                Arc::new(UInt32Array::from_iter_values(
                    (0..num_rows).map(|i| if i == 3 { 7 } else { 0 }),
                )),
            ],
        )
        .unwrap();
        let parts_reader =
            RecordBatchIterator::new(vec![parts_batch].into_iter().map(Ok), parts_schema);
        Dataset::write(parts_reader, &partitions_uri, None)
            .await
            .unwrap();

        let centroids = generate_random_array(2 * DIM);
        let ivf_centroids = FixedSizeListArray::try_new_from_values(centroids, DIM as i32).unwrap();
        let mut ivf_params =
            IvfBuildParams::try_with_centroids(2, Arc::new(ivf_centroids)).unwrap();
        ivf_params.precomputed_partitions_file = Some(partitions_uri);
        let params = match index_type {
            IndexType::IvfPq => {
                let pq_params =
                    PQBuildParams::with_codebook(4, 8, Arc::new(generate_random_array(256 * DIM)));
                VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf_params, pq_params)
            }
            IndexType::IvfRq => VectorIndexParams::with_ivf_rq_params(
                MetricType::L2,
                ivf_params,
                RQBuildParams::default(),
            ),
            _ => unreachable!("not a case of this test"),
        };

        let error = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .expect_err("an out-of-range precomputed partition must be rejected");
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains("partition id 7") && message.contains("out of range for 2"),
            "the error must name the id and the partition count: {message}"
        );
    }

    fn partition_ids(mut ids: Vec<u64>, num_parts: u32) -> Vec<Vec<u64>> {
        if num_parts > ids.len() as u32 {
            panic!("Not enough ids to break into {num_parts} parts");
        }
        let mut rng = rng();
        ids.shuffle(&mut rng);

        let values_per_part = ids.len() / num_parts as usize;
        let parts_with_one_extra = ids.len() % num_parts as usize;

        let mut parts = Vec::with_capacity(num_parts as usize);
        let mut offset = 0;
        for part_size in (0..num_parts).map(|part_idx| {
            if part_idx < parts_with_one_extra as u32 {
                values_per_part + 1
            } else {
                values_per_part
            }
        }) {
            parts.push(Vec::from_iter(
                ids[offset..(offset + part_size)].iter().copied(),
            ));
            offset += part_size;
        }

        parts
    }

    const BIG_OFFSET: u64 = 10000;

    fn build_mapping(
        row_ids_to_modify: &[u64],
        row_ids_to_remove: &[u64],
        max_id: u64,
    ) -> HashMap<u64, Option<u64>> {
        // Some big number we can add to row ids so they are remapped but don't intersect with anything
        if max_id > BIG_OFFSET {
            panic!("This logic will only work if the max row id is less than BIG_OFFSET");
        }
        row_ids_to_modify
            .iter()
            .copied()
            .map(|val| (val, Some(val + BIG_OFFSET)))
            .chain(row_ids_to_remove.iter().copied().map(|val| (val, None)))
            .collect()
    }

    #[tokio::test]
    async fn remap_ivf_pq_index() {
        // Use small numbers to keep runtime down
        const DIM: u32 = 8;
        const CENTROIDS: u32 = 2;
        const NUM_SUBVECTORS: u32 = 4;
        const NUM_BITS: u32 = 8;
        const INDEX_NAME: &str = "my_index";

        // In this test we create a sample dataset with reliable data, train an IVF PQ index
        // remap the rows, and then verify that we can still search the index and will get
        // back the remapped row ids.

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let mut test_data = WellKnownIvfPqData::new(DIM, CENTROIDS);

        let dataset = Arc::new(test_data.generate_dataset(test_uri).await.unwrap());
        let ivf_params = IvfBuildParams::try_with_centroids(
            CENTROIDS as usize,
            test_data.get_centroids_as_list_arr(),
        )
        .unwrap();
        let pq_params = PQBuildParams::new(NUM_SUBVECTORS as usize, NUM_BITS as usize);

        let uuid = Uuid::new_v4();

        build_ivf_pq_index(
            &dataset,
            WellKnownIvfPqData::COLUMN,
            INDEX_NAME,
            uuid,
            MetricType::L2,
            &ivf_params,
            &pq_params,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap();

        // After building the index file, we need to register the index metadata
        // so that the dataset can find it when we try to open it
        let field = dataset.schema().field(WellKnownIvfPqData::COLUMN).unwrap();
        let index_meta = lance_table::format::IndexMetadata {
            uuid,
            dataset_version: dataset.version().version,
            fields: vec![field.id],
            covering_fields: vec![],
            name: INDEX_NAME.to_string(),
            fragment_bitmap: Some(dataset.table_state.fragment_bitmap.as_ref().clone()),
            index_details: Some(Arc::new(vector_index_details_default())),
            index_version: VECTOR_INDEX_VERSION as i32,
            created_at: Some(chrono::Utc::now()),
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        // We need to commit this index to the dataset so that it can be found
        use crate::dataset::transaction::{Operation, Transaction};
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::CreateIndex {
                new_indices: vec![index_meta.clone()],
                removed_indices: vec![],
            },
            None,
        );

        // Apply the transaction to register the index
        // Since dataset is Arc<Dataset>, we need to create a mutable reference
        let mut dataset_mut = (*dataset).clone();
        dataset_mut
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let index = dataset_mut
            .open_vector_index(WellKnownIvfPqData::COLUMN, &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        let ivf_index = index.as_any().downcast_ref::<IVFIndex>().unwrap();

        let index_meta = lance_table::format::IndexMetadata {
            uuid,
            dataset_version: 0,
            fields: Vec::new(),
            covering_fields: vec![],
            name: INDEX_NAME.to_string(),
            fragment_bitmap: None,
            index_details: Some(Arc::new(vector_index_details_default())),
            index_version: VECTOR_INDEX_VERSION as i32,
            created_at: None, // Test index, not setting timestamp
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        let prefilter = Arc::new(DatasetPreFilter::new(dataset.clone(), &[index_meta], None));

        let is_not_remapped = Some;
        let is_remapped = |row_id| Some(row_id + BIG_OFFSET);
        let is_removed = |_| None;
        let max_id = test_data.get_vectors().len() as u64 / test_data.dim as u64;
        let row_ids = Vec::from_iter(0..max_id);

        // Sanity check to make sure the index we built is behaving correctly.  Any
        // input row, when used as a query, should be found in the results list with
        // the same id
        test_data
            .check_index(ivf_index, prefilter.clone(), &row_ids, is_not_remapped)
            .await;

        // When remapping we change the id of 1/3 of the rows, we remove another 1/3,
        // and we keep 1/3 as they are
        let partitioned_row_ids = partition_ids(row_ids, 3);
        let row_ids_to_modify = &partitioned_row_ids[0];
        let row_ids_to_remove = &partitioned_row_ids[1];
        let row_ids_to_remain = &partitioned_row_ids[2];

        let mapping = build_mapping(row_ids_to_modify, row_ids_to_remove, max_id);

        let new_uuid = Uuid::new_v4();

        remap_index_file(
            &dataset_mut,
            &uuid,
            &new_uuid,
            dataset_mut.version().version,
            ivf_index,
            &RowAddrTranslator::sync(RowAddrRemap::direct(mapping)),
            INDEX_NAME.to_string(),
            WellKnownIvfPqData::COLUMN.to_string(),
            vec![],
        )
        .await
        .unwrap();

        // After remapping the index file, we need to register the new index metadata
        // so that the dataset can find it when we try to open it
        let field = dataset_mut
            .schema()
            .field(WellKnownIvfPqData::COLUMN)
            .unwrap();
        let new_index_meta = lance_table::format::IndexMetadata {
            uuid: new_uuid,
            dataset_version: dataset_mut.version().version,
            fields: vec![field.id],
            covering_fields: vec![],
            name: format!("{}_remapped", INDEX_NAME),
            fragment_bitmap: Some(dataset_mut.table_state.fragment_bitmap.as_ref().clone()),
            index_details: Some(Arc::new(vector_index_details_default())),
            index_version: VECTOR_INDEX_VERSION as i32,
            created_at: Some(chrono::Utc::now()),
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };

        // We need to commit this new index to the dataset so it can be found
        let transaction = Transaction::new(
            dataset_mut.version().version,
            Operation::CreateIndex {
                new_indices: vec![new_index_meta],
                removed_indices: vec![],
            },
            None,
        );

        // Apply the transaction to register the new index
        dataset_mut
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let remapped = dataset_mut
            .open_vector_index(WellKnownIvfPqData::COLUMN, &new_uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ivf_remapped = remapped.as_any().downcast_ref::<IVFIndex>().unwrap();

        // If the ids were remapped then make sure the new row id is in the results
        test_data
            .check_index(
                ivf_remapped,
                prefilter.clone(),
                row_ids_to_modify,
                is_remapped,
            )
            .await;
        // If the ids were removed then make sure the old row id isn't in the results
        test_data
            .check_index(
                ivf_remapped,
                prefilter.clone(),
                row_ids_to_remove,
                is_removed,
            )
            .await;
        // If the ids were not remapped then make sure they still return the old id
        test_data
            .check_index(
                ivf_remapped,
                prefilter.clone(),
                row_ids_to_remain,
                is_not_remapped,
            )
            .await;
    }

    struct TestPqParams {
        num_sub_vectors: usize,
        num_bits: usize,
    }

    impl TestPqParams {
        fn small() -> Self {
            Self {
                num_sub_vectors: 2,
                num_bits: 8,
            }
        }
    }

    fn fast_ivf_params(num_partitions: usize) -> IvfBuildParams {
        IvfBuildParams {
            num_partitions: Some(num_partitions),
            max_iters: 2,
            sample_rate: 2,
            ..Default::default()
        }
    }

    fn fast_pq_params(num_sub_vectors: usize, num_bits: usize) -> PQBuildParams {
        PQBuildParams {
            num_sub_vectors,
            num_bits,
            max_iters: 2,
            sample_rate: 2,
            ..Default::default()
        }
    }

    fn fast_hnsw_params() -> HnswBuildParams {
        HnswBuildParams::default()
            .max_level(3)
            .num_edges(8)
            .ef_construction(32)
    }

    // Clippy doesn't like that all start with Ivf but we might have some in the future
    // that _don't_ start with Ivf so I feel it is meaningful to keep the prefix
    #[allow(clippy::enum_variant_names)]
    enum TestIndexType {
        IvfPq { pq: TestPqParams },
        IvfHnswPq { pq: TestPqParams, num_edges: usize },
        IvfHnswSq { num_edges: usize },
        IvfFlat,
    }

    struct CreateIndexCase {
        metric_type: MetricType,
        num_partitions: usize,
        dimension: usize,
        index_type: TestIndexType,
    }

    // We test L2 and Dot, because L2 PQ uses residuals while Dot doesn't,
    // so they have slightly different code paths.
    #[tokio::test]
    #[rstest]
    #[case::ivf_pq_l2(CreateIndexCase {
        metric_type: MetricType::L2,
        num_partitions: 2,
        dimension: 16,
        index_type: TestIndexType::IvfPq { pq: TestPqParams::small() },
    })]
    #[case::ivf_pq_dot(CreateIndexCase {
        metric_type: MetricType::Dot,
        num_partitions: 2,
        dimension: 16,
        index_type: TestIndexType::IvfPq { pq: TestPqParams::small() },
    })]
    #[case::ivf_flat(CreateIndexCase { num_partitions: 1, metric_type: MetricType::Dot, dimension: 16, index_type: TestIndexType::IvfFlat })]
    #[case::ivf_hnsw_pq(CreateIndexCase {
        num_partitions: 2,
        metric_type: MetricType::Dot,
        dimension: 16,
        index_type: TestIndexType::IvfHnswPq { pq: TestPqParams::small(), num_edges: 4 },
    })]
    #[case::ivf_hnsw_sq(CreateIndexCase {
        metric_type: MetricType::Dot,
        num_partitions: 2,
        dimension: 16,
        index_type: TestIndexType::IvfHnswSq { num_edges: 4 },
    })]
    async fn test_create_index_nulls(
        #[case] test_case: CreateIndexCase,
        #[values(IndexFileVersion::Legacy, IndexFileVersion::V3)] index_version: IndexFileVersion,
    ) {
        // Most vector search algorithms are approximate, so they may not return all results.
        // IvfFlat is exact under this test's parameters.
        let is_approximate = !matches!(&test_case.index_type, TestIndexType::IvfFlat);
        let mut index_params = match test_case.index_type {
            TestIndexType::IvfPq { pq } => VectorIndexParams::with_ivf_pq_params(
                test_case.metric_type,
                fast_ivf_params(test_case.num_partitions),
                fast_pq_params(pq.num_sub_vectors, pq.num_bits),
            ),
            TestIndexType::IvfHnswPq { pq, num_edges } => {
                VectorIndexParams::with_ivf_hnsw_pq_params(
                    test_case.metric_type,
                    fast_ivf_params(test_case.num_partitions),
                    fast_hnsw_params().num_edges(num_edges),
                    fast_pq_params(pq.num_sub_vectors, pq.num_bits),
                )
            }
            TestIndexType::IvfFlat => VectorIndexParams::with_ivf_flat_params(
                test_case.metric_type,
                fast_ivf_params(test_case.num_partitions),
            ),
            TestIndexType::IvfHnswSq { num_edges } => VectorIndexParams::with_ivf_hnsw_sq_params(
                test_case.metric_type,
                fast_ivf_params(test_case.num_partitions),
                fast_hnsw_params().num_edges(num_edges),
                SQBuildParams::default(),
            ),
        };
        index_params.version(index_version);

        let nrows = 512_usize;
        let data = gen_batch()
            .col(
                "vec",
                array::rand_vec::<Float32Type>(Dimension::from(test_case.dimension as u32)),
            )
            .into_batch_rows(RowCount::from(nrows as u64))
            .unwrap();

        // Make every other row null
        let null_buffer = (0..nrows).map(|i| i % 2 == 0).collect::<BooleanBuffer>();
        let null_buffer = NullBuffer::new(null_buffer);
        let vectors = data["vec"]
            .clone()
            .to_data()
            .into_builder()
            .nulls(Some(null_buffer))
            .build()
            .unwrap();
        let vectors = make_array(vectors);
        let num_non_null = vectors.len() - vectors.logical_null_count();
        let data = RecordBatch::try_new(data.schema(), vec![vectors]).unwrap();

        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![data])
            .await
            .unwrap();

        // Create index
        dataset
            .create_index(&["vec"], IndexType::Vector, None, &index_params, false)
            .await
            .unwrap();

        let query = vec![0.0; test_case.dimension]
            .into_iter()
            .collect::<Float32Array>();
        let results = dataset
            .scan()
            .nearest("vec", &query, nrows)
            .unwrap()
            .ef(nrows)
            .minimum_nprobes(2)
            .try_into_batch()
            .await
            .unwrap();
        // Use a relaxed assertion for approximate indexes.
        if is_approximate {
            let recall = results.num_rows() as f32 / num_non_null as f32;
            assert!(
                recall >= 0.5,
                "Recall {} below threshold {} ({}/{})",
                recall,
                0.5,
                results.num_rows(),
                num_non_null,
            );
        } else {
            assert_eq!(results.num_rows(), num_non_null);
        }
        assert_eq!(results["vec"].logical_null_count(), 0);
    }

    #[tokio::test]
    async fn test_index_lifecycle_nulls() {
        // Generate random data with nulls
        let nrows = 2_000;
        let dims = 32;
        let data = gen_batch()
            .col(
                "vec",
                array::rand_vec::<Float32Type>(Dimension::from(dims as u32)).with_random_nulls(0.5),
            )
            .into_batch_rows(RowCount::from(nrows))
            .unwrap();
        let num_non_null = data["vec"].len() - data["vec"].logical_null_count();

        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![data])
            .await
            .unwrap();

        // Create index
        let index_params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            PQBuildParams::new(2, 8),
        );
        dataset
            .create_index(&["vec"], IndexType::Vector, None, &index_params, false)
            .await
            .unwrap();

        // Check that the index is working
        async fn check_index(dataset: &Dataset, num_non_null: usize, dims: usize) {
            let query = vec![0.0; dims].into_iter().collect::<Float32Array>();
            let results = dataset
                .scan()
                .nearest("vec", &query, 2_000)
                .unwrap()
                .minimum_nprobes(2)
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(results.num_rows(), num_non_null);
        }
        check_index(&dataset, num_non_null, dims).await;

        // Append more data
        let data = gen_batch()
            .col(
                "vec",
                array::rand_vec::<Float32Type>(Dimension::from(dims as u32)).with_random_nulls(0.5),
            )
            .into_batch_rows(RowCount::from(500))
            .unwrap();
        let num_non_null = data["vec"].len() - data["vec"].logical_null_count() + num_non_null;
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        check_index(&dataset, num_non_null, dims).await;

        // Optimize the index
        dataset.optimize_indices(&Default::default()).await.unwrap();
        check_index(&dataset, num_non_null, dims).await;
    }

    #[tokio::test]
    async fn test_create_ivf_pq_cosine() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (mut dataset, vector_array) = generate_test_dataset(test_uri, 0.0..1.0).await;

        let centroids = generate_random_array(2 * DIM);
        let ivf_centroids = FixedSizeListArray::try_new_from_values(centroids, DIM as i32).unwrap();
        let ivf_params = IvfBuildParams::try_with_centroids(2, Arc::new(ivf_centroids)).unwrap();

        let pq_params = PQBuildParams::new(4, 8);

        let params =
            VectorIndexParams::with_ivf_pq_params(MetricType::Cosine, ivf_params, pq_params);

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let sample_query = vector_array.value(10);
        let query = sample_query.as_primitive::<Float32Type>();
        let results = dataset
            .scan()
            .nearest("vector", query, 5)
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(1, results.len());
        assert_eq!(5, results[0].num_rows());
        for batch in results.iter() {
            let dist = &batch["_distance"];
            dist.as_primitive::<Float32Type>()
                .values()
                .iter()
                .for_each(|v| {
                    assert!(
                        (0.0..2.0).contains(v),
                        "Expect cosine value in range [0.0, 2.0], got: {}",
                        v
                    )
                });
        }
    }

    #[rstest]
    #[case::l2(MetricType::L2, [4.5f32, 6.0])]
    #[case::cosine(MetricType::Cosine, [0.6f32, 0.8])]
    #[tokio::test]
    async fn train_ivf_from_sample_preprocesses_invalid_vectors(
        #[case] metric: MetricType,
        #[case] expected: [f32; 2],
    ) {
        let values = Float32Array::from(vec![
            Some(3.0),
            Some(4.0),
            Some(6.0),
            Some(8.0),
            Some(f32::NAN),
            Some(1.0),
            Some(f32::INFINITY),
            Some(1.0),
            None,
            Some(1.0),
            Some(100.0),
            Some(100.0),
        ]);
        let sample = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            2,
            Arc::new(values),
            Some(NullBuffer::from(vec![true, true, true, true, true, false])),
        );
        let model =
            train_ivf_model_from_sample(sample, metric, &IvfBuildParams::new(1), noop_progress())
                .await
                .unwrap();
        let centroids = model.centroids.as_ref().unwrap();
        assert_eq!(centroids.len(), 1);
        for (&actual, expected) in centroids
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .zip(expected)
        {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[rstest]
    #[case::empty(Vec::<Option<f32>>::new())]
    #[case::all_null(vec![None, None])]
    #[case::all_invalid(vec![Some(f32::NAN), Some(1.0)])]
    #[tokio::test]
    async fn train_ivf_from_sample_rejects_insufficient_valid_vectors(
        #[case] values: Vec<Option<f32>>,
    ) {
        let sample =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2).unwrap();
        let error = train_ivf_model_from_sample(
            sample,
            MetricType::L2,
            &IvfBuildParams::new(1),
            noop_progress(),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::Unprocessable { .. }));
        assert!(
            error
                .to_string()
                .contains("cannot train 1 centroids with 0 vectors")
        );
    }

    #[rstest]
    #[case::missing_partitions(IvfBuildParams::default(), "num_partitions")]
    #[case::zero_partitions(IvfBuildParams::new(0), "num_partitions")]
    #[case::zero_sample_rate(IvfBuildParams { sample_rate: 0, ..IvfBuildParams::new(1) }, "sample_rate")]
    #[case::zero_iterations(IvfBuildParams { max_iters: 0, ..IvfBuildParams::new(1) }, "max_iters")]
    #[case::streaming(IvfBuildParams { streaming_sample_rate: Some(1), ..IvfBuildParams::new(1) }, "streaming_sample_rate")]
    #[case::overflow(IvfBuildParams { sample_rate: usize::MAX, ..IvfBuildParams::new(2) }, "overflows")]
    #[tokio::test]
    async fn train_ivf_from_sample_rejects_invalid_parameters(
        #[case] params: IvfBuildParams,
        #[case] message: &str,
    ) {
        let sample = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, 3.0, 4.0]),
            2,
        )
        .unwrap();
        let error = train_ivf_model_from_sample(sample, MetricType::L2, &params, noop_progress())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[tokio::test]
    async fn train_ivf_from_sample_defaults_to_lloyd_and_rejects_emeans_for_dot() {
        let sample = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, 3.0, 4.0]),
            2,
        )
        .unwrap();
        let lloyd = IvfBuildParams::new(1);
        train_ivf_model_from_sample(sample.clone(), MetricType::Dot, &lloyd, noop_progress())
            .await
            .unwrap();
        let params = IvfBuildParams {
            kmeans_algorithm: KMeansAlgorithm::EMeans(Default::default()),
            ..lloyd
        };
        let error = train_ivf_model_from_sample(sample, MetricType::Dot, &params, noop_progress())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("e-means supports only the l2 and cosine metrics, got dot"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn train_ivf_from_sample_retrains_initial_centroids() {
        let sample = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![3.0, 4.0, 5.0, 6.0]),
            2,
        )
        .unwrap();
        let mut params =
            IvfBuildParams::try_with_centroids(1, Arc::new(sample.slice(0, 1))).unwrap();
        let error =
            train_ivf_model_from_sample(sample.clone(), MetricType::L2, &params, noop_progress())
                .await
                .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("retrain=true"));
        params.retrain = true;
        let model = train_ivf_model_from_sample(sample, MetricType::L2, &params, noop_progress())
            .await
            .unwrap();
        assert_eq!(
            model
                .centroids
                .as_ref()
                .unwrap()
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .as_ref(),
            &[4.0, 5.0]
        );
    }

    #[rstest]
    #[case::lloyd(KMeansAlgorithm::Lloyd)]
    #[case::emeans(KMeansAlgorithm::EMeans(Default::default()))]
    #[tokio::test]
    async fn train_ivf_from_sample_retrains_many_initial_centroids(
        #[case] kmeans_algorithm: KMeansAlgorithm,
    ) {
        // Above 256 partitions, training without seeds would build a hierarchy;
        // supplied seeds must still get exactly one Lloyd update.
        const NUM_PARTITIONS: usize = 257;
        let seeds = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..NUM_PARTITIONS)
                    .flat_map(|i| [10.0 * i as f32, 0.0])
                    .collect::<Vec<_>>(),
            ),
            2,
        )
        .unwrap();
        let sample = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..NUM_PARTITIONS)
                    .flat_map(|i| {
                        let x = 10.0 * i as f32;
                        [x - 1.0, 2.0, x + 3.0, 2.0]
                    })
                    .collect::<Vec<_>>(),
            ),
            2,
        )
        .unwrap();
        let mut params =
            IvfBuildParams::try_with_centroids(NUM_PARTITIONS, Arc::new(seeds)).unwrap();
        params.retrain = true;
        params.max_iters = 1;
        params.kmeans_algorithm = kmeans_algorithm;
        let model = train_ivf_model_from_sample(sample, MetricType::L2, &params, noop_progress())
            .await
            .unwrap();
        let expected = (0..NUM_PARTITIONS)
            .flat_map(|i| [10.0 * i as f32 + 1.0, 2.0])
            .collect::<Vec<_>>();
        assert_eq!(
            model
                .centroids
                .as_ref()
                .unwrap()
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .as_ref(),
            expected.as_slice()
        );
    }

    #[tokio::test]
    async fn train_ivf_from_sample_builds_searchable_index() {
        let sample = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..64)
                    .flat_map(|i| [i as f32, (i as f32) * 0.5])
                    .collect::<Vec<_>>(),
            ),
            2,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(UInt32Array::from((0..64).collect::<Vec<u32>>())) as ArrayRef,
            ),
            ("vector", Arc::new(sample.clone()) as ArrayRef),
        ])
        .unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let query = Float32Array::from(vec![17.25, 8.5]);
        let expected = dataset
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let model = train_ivf_model_from_sample(
            sample,
            MetricType::L2,
            &IvfBuildParams::new(2),
            noop_progress(),
        )
        .await
        .unwrap();
        let ivf =
            IvfBuildParams::try_with_centroids(2, Arc::new(model.centroids.unwrap())).unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None,
                &VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf),
                false,
            )
            .await
            .unwrap();
        let found = dataset
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .minimum_nprobes(2)
            .try_into_batch()
            .await
            .unwrap();
        let expected_ids = expected["id"]
            .as_primitive::<arrow_array::types::UInt32Type>()
            .values();
        let found_ids = found["id"]
            .as_primitive::<arrow_array::types::UInt32Type>()
            .values();
        let recall = expected_ids
            .iter()
            .filter(|id| found_ids.contains(id))
            .count() as f64
            / 10.0;
        assert_eq!(recall, 1.0);
    }

    #[tokio::test]
    async fn test_build_ivf_model_l2() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (dataset, _) = generate_test_dataset(test_uri, 1000.0..1100.0).await;

        let ivf_params = IvfBuildParams::new(2);
        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            DIM,
            MetricType::L2,
            &ivf_params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap();
        assert_eq!(2, ivf_model.centroids.as_ref().unwrap().len());
        assert_eq!(32, ivf_model.centroids.as_ref().unwrap().value_length());
        assert_eq!(2, ivf_model.num_partitions());
        assert!(ivf_model.loss().is_some_and(|loss| loss > 0.0));

        // All centroids values should be in the range [1000, 1100]
        ivf_model
            .centroids
            .unwrap()
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .for_each(|v| {
                assert!((1000.0..1100.0).contains(v));
            });

        // An index build skips the sample loss its shuffle replaces.
        let without_loss = build_ivf_model_with_options(
            &dataset,
            "vector",
            DIM,
            MetricType::L2,
            &ivf_params,
            None,
            lance_index::progress::noop_progress(),
            IvfTraining::IndexBuild(F32L2Kernel::Standard),
        )
        .await
        .unwrap();
        assert_eq!(2, without_loss.num_partitions());
        assert!(without_loss.loss().is_none());
    }

    #[tokio::test]
    async fn test_build_ivf_model_cosine() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (dataset, _) = generate_test_dataset(test_uri, 1000.0..1100.0).await;

        let ivf_params = IvfBuildParams::new(2);
        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            DIM,
            MetricType::Cosine,
            &ivf_params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap();
        assert_eq!(2, ivf_model.centroids.as_ref().unwrap().len());
        assert_eq!(32, ivf_model.centroids.as_ref().unwrap().value_length());
        assert_eq!(2, ivf_model.num_partitions());

        // All centroids values should be in the range [1000, 1100]
        ivf_model
            .centroids
            .unwrap()
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .for_each(|v| {
                assert!(
                    (-1.0..1.0).contains(v),
                    "Expect cosine value in range [-1.0, 1.0], got: {}",
                    v
                );
            });
    }

    #[tokio::test]
    async fn test_create_ivf_pq_dot() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (mut dataset, vector_array) = generate_test_dataset(test_uri, 0.0..1.0).await;

        let centroids = generate_random_array(2 * DIM);
        let ivf_centroids = FixedSizeListArray::try_new_from_values(centroids, DIM as i32).unwrap();
        let ivf_params = IvfBuildParams::try_with_centroids(2, Arc::new(ivf_centroids)).unwrap();

        let codebook = Arc::new(generate_random_array(256 * DIM));
        let pq_params = PQBuildParams::with_codebook(4, 8, codebook);

        let params = VectorIndexParams::with_ivf_pq_params(MetricType::Dot, ivf_params, pq_params);

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let sample_query = vector_array.value(10);
        let query = sample_query.as_primitive::<Float32Type>();
        let results = dataset
            .scan()
            .nearest("vector", query, 5)
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(1, results.len());
        assert_eq!(5, results[0].num_rows());

        for batch in results.iter() {
            let dist = &batch["_distance"];
            dist.as_primitive::<Float32Type>()
                .values()
                .iter()
                .for_each(|v| {
                    assert!(
                        (-2.0 * DIM as f32..0.0).contains(v),
                        "Expect dot product value in range [-2.0 * DIM, 0.0], got: {}",
                        v
                    )
                });
        }
    }

    #[tokio::test]
    async fn test_build_ivf_model_streaming_training() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(512), BatchCount::from(2));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let mut params = IvfBuildParams::new(8);
        params.sample_rate = 16;
        params.streaming_sample_rate = Some(4);
        params.streaming_refine_passes = 1;
        params.max_iters = 2;

        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            32,
            MetricType::L2,
            &params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap();

        assert_eq!(ivf_model.num_partitions(), 8);
        assert_eq!(ivf_model.dimension(), 32);
        assert!(ivf_model.loss().is_none());
        assert!(
            compute_test_ivf_loss(&dataset, "vector", &ivf_model)
                .await
                .is_finite()
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_ivf_error_joins_progress_worker() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>((DIM as u32).into()),
            )
            .into_reader_rows(RowCount::from(128), BatchCount::from(2));
        let dataset = Arc::new(Dataset::write(reader, &uri, None).await.unwrap());

        let mut params = IvfBuildParams::new(2);
        params.sample_rate = 8;
        params.streaming_sample_rate = Some(4);
        params.max_iters = 2;

        let is_callback_active = Arc::new(AtomicBool::new(false));
        let callback_started = Arc::new(Notify::new());
        let release_callback = Arc::new(Notify::new());
        let progress = Arc::new(BlockingFailingProgress {
            is_first_call: AtomicBool::new(true),
            is_callback_active: is_callback_active.clone(),
            callback_started: callback_started.clone(),
            release_callback: release_callback.clone(),
        });
        let mut trainer = tokio::spawn({
            let dataset = dataset.clone();
            async move {
                train_streaming_ivf_model(
                    dataset.as_ref(),
                    "vector",
                    DIM - 1,
                    MetricType::L2,
                    &params,
                    None,
                    progress,
                    F32L2Kernel::Standard,
                )
                .await
            }
        });

        tokio::time::timeout(Duration::from_secs(5), callback_started.notified())
            .await
            .expect("streaming IVF did not report progress");
        assert!(
            is_callback_active.load(Ordering::SeqCst),
            "progress callback should still be active"
        );

        let returned_while_callback_active =
            tokio::time::timeout(Duration::from_millis(100), &mut trainer).await;
        release_callback.notify_one();
        assert!(
            returned_while_callback_active.is_err(),
            "streaming IVF returned while its progress callback was still active"
        );

        let error = tokio::time::timeout(Duration::from_secs(5), trainer)
            .await
            .expect("streaming IVF did not return after the callback was released")
            .expect("streaming IVF trainer task panicked")
            .expect_err("the mismatched dimension should fail training");
        assert!(
            matches!(error, Error::Arrow { .. }),
            "expected the primary centroid conversion error, got: {error}"
        );
        assert!(
            error
                .to_string()
                .contains("Incorrect length of values buffer for FixedSizeListArray"),
            "unexpected training error: {error}"
        );
        assert!(
            !is_callback_active.load(Ordering::SeqCst),
            "progress callback remained active after streaming IVF returned"
        );
    }

    /// Padding the partition count with clones of the heaviest cluster left
    /// partitions that started empty; reject like the flat hierarchical
    /// trainer. A coreset smaller than the partition count and a coreset whose
    /// rows are identical both reach the shortfall, and each gets its own
    /// advice.
    #[rstest::rstest]
    #[case::fewer_rows_than_partitions(6, 16, "Increase sample_rate")]
    #[case::enough_rows_all_identical(32, 16, "provide more diverse data")]
    #[test]
    fn test_weighted_hierarchical_rejects_padding_with_duplicates(
        #[case] num_points: usize,
        #[case] target_k: usize,
        #[case] advice: &str,
    ) {
        let dimension = 8;
        // Every row identical in the second case, a ramp in the first: either
        // way the trainer cannot reach `target_k` non-empty clusters.
        let values: Vec<f32> = if num_points < target_k {
            (0..num_points * dimension)
                .map(|i| i as f32 * 0.01)
                .collect()
        } else {
            vec![0.5; num_points * dimension]
        };
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(values, dimension).unwrap();
        let params = WeightedHierarchicalKMeansParams {
            dimension,
            target_k,
            metric_policy: &L2_METRIC_POLICY,
            max_iters: 2,
            on_progress: Arc::new(|_, _| {}),
        };
        let err = train_weighted_hierarchical_kmeans::<Float32Type>(
            &data,
            &vec![1.0; num_points],
            &vec![0.1; num_points],
            &params,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("Cannot create {target_k} IVF partitions")),
            "got: {msg}"
        );
        // The row count belongs in the message: it is the coreset size, not
        // the dataset's, so a reader can tell the two shortfalls apart.
        assert!(
            msg.contains(&format!("{num_points} weighted coreset rows")),
            "got: {msg}"
        );
        assert!(msg.contains(advice), "got: {msg}");
    }

    /// Under Dot, positive 1-D rows all go to the largest centroid, so every
    /// k-means split leaves its rows on one side. The rows are distinct, so the
    /// trainer must still reach `target_k` distinct centroids rather than
    /// reject the request, for f32 and f64 centroids alike.
    fn bisects_clusters_kmeans_cannot_split<T: StreamingKMeansArrowType>() {
        let num_points = 8;
        let target_k = 4;
        let values = (1..=num_points)
            .map(|i| T::Native::from_f64(i as f64).unwrap())
            .collect::<Vec<_>>();
        let data = streaming_kmeans_fsl_from_values::<T>(values, 1).unwrap();
        let params = WeightedHierarchicalKMeansParams {
            dimension: 1,
            target_k,
            metric_policy: &DOT_METRIC_POLICY,
            max_iters: 5,
            on_progress: Arc::new(|_, _| {}),
        };

        let centroids = train_weighted_hierarchical_kmeans::<T>(
            &data,
            &vec![1.0; num_points],
            &vec![0.0; num_points],
            &params,
        )
        .unwrap();
        let mut values = centroids
            .values()
            .as_primitive::<T>()
            .values()
            .iter()
            .map(|value| value.as_())
            .collect::<Vec<f64>>();
        values.sort_by(f64::total_cmp);
        values.dedup();
        assert_eq!(values.len(), target_k, "centroids: {values:?}");
    }

    #[rstest::rstest]
    #[case::f32(bisects_clusters_kmeans_cannot_split::<Float32Type> as fn())]
    #[case::f64(bisects_clusters_kmeans_cannot_split::<Float64Type> as fn())]
    fn test_weighted_hierarchical_bisects_clusters_kmeans_cannot_split(#[case] check: fn()) {
        check();
    }

    #[tokio::test]
    async fn test_build_ivf_model_streaming_dot_coreset_training() {
        const DIMENSION: usize = 4;
        const NUM_PARTITIONS: usize = 257;

        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIMENSION as i32,
            ),
            false,
        )]));
        let values = Float32Array::from_iter_values((0..1_024).flat_map(|row| {
            let angle = TAU * row as f32 / 1_024.0;
            [
                angle.cos(),
                angle.sin(),
                (3.0 * angle).cos(),
                (3.0 * angle).sin(),
            ]
        }));
        let vectors = FixedSizeListArray::try_new_from_values(values, DIMENSION as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let mut params = IvfBuildParams::new(NUM_PARTITIONS);
        params.sample_rate = 2;
        params.streaming_sample_rate = Some(1);
        params.max_iters = 1;

        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            DIMENSION,
            MetricType::Dot,
            &params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap();

        assert_eq!(ivf_model.num_partitions(), NUM_PARTITIONS);
        assert_eq!(ivf_model.dimension(), DIMENSION);
        assert!(
            ivf_model
                .centroids
                .unwrap()
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|value| value.is_finite())
        );
    }

    /// Regression test for a hang in the streaming *coreset* trainer
    /// (`train_streaming_coreset_ivf_model`, taken when `num_partitions > 256`).
    ///
    /// That function spawns a `progress_worker` task that loops on
    /// `progress_rx.recv()` and only terminates once every clone of the mpsc
    /// sender is dropped. The `on_progress` closure owns a sender clone, and
    /// `WeightedHierarchicalKMeansParams` used to retain an `on_progress` clone
    /// that outlived the `progress_worker.await` at the end of the function.
    /// With a live sender remaining, `recv()` never returned `None`, the worker
    /// never finished, and the trainer hung forever after all compute was done.
    ///
    /// The build is wrapped in a timeout so the regression fails fast rather
    /// than hanging the test process indefinitely.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_ivf_training_terminates() {
        use lance_index::progress::IndexBuildProgress;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::Duration;

        #[derive(Debug, Default)]
        struct CountingProgress {
            progress_calls: AtomicU64,
        }

        #[lance_derive::async_trait]
        impl IndexBuildProgress for CountingProgress {
            async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
                Ok(())
            }
            async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
                self.progress_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            async fn stage_complete(&self, _: &str) -> Result<()> {
                Ok(())
            }
        }

        const SMALL_DIM: usize = 8;

        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>((SMALL_DIM as u32).into()),
            )
            .into_reader_rows(RowCount::from(2048), BatchCount::from(4));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        // > 256 partitions routes through `train_streaming_coreset_ivf_model`.
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 8;
        params.streaming_sample_rate = Some(4);
        params.streaming_refine_passes = 1;
        params.max_iters = 2;

        let progress = Arc::new(CountingProgress::default());

        let ivf_model = tokio::time::timeout(
            Duration::from_secs(120),
            build_ivf_model(
                &dataset,
                "vector",
                SMALL_DIM,
                MetricType::L2,
                &params,
                None,
                progress.clone(),
            ),
        )
        .await
        .expect(
            "streaming coreset IVF training hung: progress worker never terminated after training",
        )
        .unwrap();

        assert_eq!(ivf_model.num_partitions(), 257);
        assert_eq!(ivf_model.dimension(), SMALL_DIM);
        assert_eq!(
            ivf_model.centroids.as_ref().unwrap().value_type(),
            DataType::Float32
        );
        // The progress worker must have processed reports and then joined
        // cleanly (proven by `build_ivf_model` returning at all).
        assert!(
            progress.progress_calls.load(Ordering::Relaxed) > 0,
            "expected the progress worker to receive at least one report"
        );
    }

    /// f16 and f64 columns used to survive the streaming trainer's dtype
    /// normalization unchanged (`convert_to_floating_point` only converts
    /// integer types) and then hit the unconditional Float32 downcast in the
    /// coreset path, panicking the build instead of training.
    ///
    /// The two cases also take different routes into the trainer: a
    /// non-nullable column gets the fixed-range sampler, a nullable one the
    /// resampling path, and each has its own normalization site.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_ivf_training_float16() {
        let values = generate_random_array_with_seed::<Float16Type>(2048 * 8, [22; 32]);
        streaming_coreset_training_completes(values, 8, false).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_ivf_training_float64_nullable() {
        let values = generate_random_array_with_seed::<Float64Type>(2048 * 8, [22; 32]);
        streaming_coreset_training_completes(values, 8, true).await;
    }

    async fn streaming_coreset_training_completes<T: arrow_array::Array + 'static>(
        values: T,
        dimension: usize,
        nullable: bool,
    ) {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let expected_type = values.data_type().clone();
        let fsl = FixedSizeListArray::try_new_from_values(values, dimension as i32).unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            nullable,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 8;
        params.streaming_sample_rate = Some(4);
        params.streaming_refine_passes = 1;
        params.max_iters = 2;

        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            dimension,
            MetricType::L2,
            &params,
            None,
            noop_progress(),
        )
        .await
        .unwrap();
        assert_eq!(ivf_model.num_partitions(), 257);
        assert_eq!(ivf_model.dimension(), dimension);
        let centroids = ivf_model.centroids_array().expect("trained model");
        assert_eq!(centroids.value_type(), expected_type);
        let centroid_values = arrow::compute::cast(centroids.values(), &DataType::Float64).unwrap();
        let centroid_values = centroid_values.as_primitive::<Float64Type>();
        // The generator draws from [0, 1), and a centroid is a weighted mean of
        // training rows, so anything outside that range means the cast produced
        // the wrong values rather than the wrong type.
        assert!(
            centroid_values
                .values()
                .iter()
                .all(|v| (0.0..=1.0).contains(v)),
            "centroid outside the training range: {:?}",
            centroid_values
                .values()
                .iter()
                .find(|v| !(0.0..=1.0).contains(*v)),
        );
    }

    /// Read the f32 values of a training chunk row by row.
    fn f32_rows(array: &FixedSizeListArray) -> Vec<Vec<f32>> {
        let dimension = array.value_length() as usize;
        let values = array.values().as_primitive::<Float32Type>().values();
        values
            .chunks(dimension)
            .map(|row| row.to_vec())
            .collect::<Vec<_>>()
    }

    /// `prepare_streaming_coreset_sample` is the only place the streaming trainers
    /// normalize dtypes, so it has to keep the values, the row boundaries and
    /// the nulls intact for every type it accepts, and reject the rest with an
    /// error rather than let a downstream downcast panic.
    #[test]
    fn test_prepare_streaming_coreset_sample_converts_supported_types() {
        let expected = vec![vec![1.0f32, 2.0], vec![3.0, 4.0]];

        let f32_input = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0f32, 2.0, 3.0, 4.0]),
            2,
        )
        .unwrap();
        let out = prepare_streaming_coreset_sample::<Float32Type>(f32_input).unwrap();
        assert_eq!(f32_rows(&out), expected, "Float32 must pass through");

        let f16_input = FixedSizeListArray::try_new_from_values(
            Float16Array::from(vec![
                f16::from_f32(1.0),
                f16::from_f32(2.0),
                f16::from_f32(3.0),
                f16::from_f32(4.0),
            ]),
            2,
        )
        .unwrap();
        let out = prepare_streaming_coreset_sample::<Float32Type>(f16_input).unwrap();
        assert_eq!(f32_rows(&out), expected, "Float16 must widen exactly");
        assert_eq!(out.value_type(), DataType::Float32);

        let f64_input = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![1.0f64, 2.0, 3.0, 4.0]),
            2,
        )
        .unwrap();
        let out = prepare_streaming_coreset_sample::<Float64Type>(f64_input).unwrap();
        assert_eq!(
            streaming_kmeans_values::<Float64Type>(&out).unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );

        let i8_input =
            FixedSizeListArray::try_new_from_values(Int8Array::from(vec![1i8, 2, 3, 4]), 2)
                .unwrap();
        let out = prepare_streaming_coreset_sample::<Float32Type>(i8_input).unwrap();
        assert_eq!(f32_rows(&out), expected, "Int8 must convert");
    }

    /// The samplers hand over sliced chunks, so the cast has to follow the
    /// slice rather than the whole underlying buffer.
    #[test]
    fn test_prepare_streaming_coreset_sample_follows_a_slice() {
        let input = FixedSizeListArray::try_new_from_values(
            Float16Array::from_iter_values(
                [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0]
                    .into_iter()
                    .map(f16::from_f32),
            ),
            2,
        )
        .unwrap();
        let out = prepare_streaming_coreset_sample::<Float32Type>(input.slice(1, 2)).unwrap();
        assert_eq!(
            f32_rows(&out),
            vec![vec![20.0f32, 21.0], vec![30.0, 31.0]],
            "a sliced chunk must map to the rows it points at"
        );
    }

    #[test]
    fn test_prepare_streaming_coreset_sample_keeps_nulls() {
        let values = Float16Array::from(vec![
            f16::from_f32(1.0),
            f16::from_f32(2.0),
            f16::ZERO,
            f16::ZERO,
            f16::from_f32(3.0),
            f16::from_f32(4.0),
        ]);
        let field = Arc::new(Field::new("item", DataType::Float16, false));
        let nulls = NullBuffer::from(vec![true, false, true]);
        let input = FixedSizeListArray::try_new(field, 2, Arc::new(values), Some(nulls)).unwrap();
        let out = prepare_streaming_coreset_sample::<Float32Type>(input).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out.null_count(), 1, "the null row must survive the cast");
        assert!(out.is_null(1), "the null must stay on the same row");
    }

    #[test]
    fn test_prepare_streaming_coreset_sample_preserves_large_f64_values() {
        let values = Float64Array::from(vec![1.0, 2.0, 1e39, 4.0, 0.0, 0.0, 5.0, 6.0]);
        let field = Arc::new(Field::new("item", DataType::Float64, false));
        let nulls = NullBuffer::from(vec![true, true, false, true]);
        let input = FixedSizeListArray::try_new(field, 2, Arc::new(values), Some(nulls)).unwrap();
        let out = prepare_streaming_coreset_sample::<Float64Type>(input).unwrap();
        assert_eq!(
            streaming_kmeans_values::<Float64Type>(&out).unwrap(),
            &[1.0, 2.0, 1e39, 4.0, 0.0, 0.0, 5.0, 6.0]
        );
        assert_eq!(out.len(), 4);
        assert_eq!(out.null_count(), 1);
        assert!(out.is_null(2));
    }

    #[test]
    fn test_prepare_streaming_coreset_sample_rejects_unsupported_types() {
        let input =
            FixedSizeListArray::try_new_from_values(UInt16Array::from(vec![1u16, 2, 3, 4]), 2)
                .unwrap();
        let error = prepare_streaming_coreset_sample::<Float32Type>(input).unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        assert!(
            error.to_string().contains("UInt16"),
            "the error must name the rejected type: {error}"
        );
    }

    #[rstest]
    #[case::without_raw_refinement(0)]
    #[case::with_raw_refinement(1)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_hamming_coreset_ivf_training(#[case] refine_passes: usize) {
        const DIMENSION: usize = 2;
        const NUM_PARTITIONS: usize = 257;

        let test_dir = TempStrDir::default();
        let uri = format!("{}/hamming", test_dir.as_str());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                DIMENSION as i32,
            ),
            false,
        )]));
        let values = arrow_array::UInt8Array::from(
            (0..600_u16).flat_map(u16::to_le_bytes).collect::<Vec<_>>(),
        );
        let vectors = FixedSizeListArray::try_new_from_values(values, DIMENSION as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let mut params = IvfBuildParams::new(NUM_PARTITIONS);
        params.sample_rate = 2;
        params.streaming_sample_rate = Some(1);
        params.streaming_refine_passes = refine_passes;
        params.max_iters = 2;

        let fragment_ids = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        for selected_fragments in [None, Some(fragment_ids.as_slice())] {
            let model = build_ivf_model(
                &dataset,
                "vector",
                DIMENSION,
                MetricType::Hamming,
                &params,
                selected_fragments,
                lance_index::progress::noop_progress(),
            )
            .await
            .unwrap();

            let centroids = model.centroids.unwrap();
            assert_eq!(centroids.len(), NUM_PARTITIONS);
            assert_eq!(centroids.value_length(), DIMENSION as i32);
            assert_eq!(centroids.value_type(), DataType::UInt8);
            let values = centroids.values().as_primitive::<UInt8Type>().values();
            assert_eq!(
                values
                    .as_chunks::<DIMENSION>()
                    .0
                    .iter()
                    .collect::<HashSet<_>>()
                    .len(),
                NUM_PARTITIONS
            );
        }
    }

    #[rstest]
    #[case::fixed_l2_no_refine(MetricType::L2, 0, false)]
    #[case::fixed_cosine_refine(MetricType::Cosine, 1, false)]
    #[case::fixed_dot_refine(MetricType::Dot, 1, false)]
    #[case::fragment_dot_refine(MetricType::Dot, 1, true)]
    #[case::fragment_l2_refine(MetricType::L2, 1, true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_f64_centroids(
        #[case] metric_type: MetricType,
        #[case] refine_passes: usize,
        #[case] use_fragment_ids: bool,
    ) {
        use std::time::Duration;

        const SMALL_DIM: usize = 8;

        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float64Type>((SMALL_DIM as u32).into()),
            )
            .into_reader_rows(RowCount::from(1536), BatchCount::from(3));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();
        let fragment_ids = use_fragment_ids.then(|| {
            dataset
                .get_fragments()
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<Vec<_>>()
        });

        // > 256 partitions selects streaming coreset training.
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 4;
        params.streaming_sample_rate = Some(2);
        params.streaming_refine_passes = refine_passes;
        params.max_iters = 1;

        let ivf_model = tokio::time::timeout(
            Duration::from_secs(120),
            build_ivf_model(
                &dataset,
                "vector",
                SMALL_DIM,
                metric_type,
                &params,
                fragment_ids.as_deref(),
                lance_index::progress::noop_progress(),
            ),
        )
        .await
        .expect("streaming coreset f64 training timed out")
        .unwrap();

        assert_eq!(ivf_model.num_partitions(), 257);
        assert_eq!(ivf_model.dimension(), SMALL_DIM);
        let centroids = ivf_model.centroids.as_ref().unwrap();
        assert_eq!(centroids.value_type(), DataType::Float64);
        let centroid_values = centroids.values().as_primitive::<Float64Type>().values();
        assert!(centroid_values.iter().all(|value| value.is_finite()));
        assert!(
            centroid_values
                .iter()
                .any(|value| *value != *value as f32 as f64),
            "expected at least one f64 centroid coordinate to retain precision beyond f32"
        );
    }

    // 257 partitions at sample rate 8 request 2,056 vectors, more than any case
    // holds; a nullable column leaves every other vector null, and the first
    // step of the NaN case reads only vectors the sampler drops as non-finite
    #[rstest]
    #[case::fixed_dot_small_remainder(MetricType::Dot, false, 0, 1_050, None, 4)]
    #[case::fixed_steps_below_partition_count(MetricType::Dot, false, 0, 600, None, 2)]
    #[case::fixed_dot_empty_first_step(MetricType::Dot, false, 262, 1_050, None, 2)]
    #[case::fixed_l2_empty_first_step(MetricType::L2, false, 262, 1_050, None, 2)]
    #[case::nullable_l2_steps_below_partition_count(MetricType::L2, true, 0, 600, None, 4)]
    #[case::nullable_dot_small_remainder(MetricType::Dot, true, 0, 1_050, None, 4)]
    #[case::nullable_dot_boundary(MetricType::Dot, true, 0, 520, None, 2)]
    #[case::nullable_dot_fragments(MetricType::Dot, true, 0, 4_000, Some(vec![0, 1, 3]), 2)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_trains_on_fewer_rows_than_sample(
        #[case] metric_type: MetricType,
        #[case] nullable: bool,
        #[case] nan_rows: usize,
        #[case] num_rows: usize,
        #[case] fragment_ids: Option<Vec<u32>>,
        #[case] streaming_sample_rate: usize,
    ) {
        let test_dir = TempStrDir::default();
        let mut values = generate_random_array_with_seed::<Float32Type>(num_rows * 8, [7; 32])
            .values()
            .to_vec();
        values[..nan_rows * 8].fill(f32::NAN);
        let nulls = nullable.then(|| NullBuffer::from_iter((0..num_rows).map(|row| row % 2 == 0)));
        let vectors = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            8,
            Arc::new(PrimitiveArray::<Float32Type>::from(values)),
            nulls,
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            vectors.data_type().clone(),
            nullable,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &format!("{}/rows", test_dir.as_str()),
            Some(WriteParams {
                max_rows_per_file: 1_000,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 8;
        params.streaming_sample_rate = Some(streaming_sample_rate);
        params.max_iters = 1;

        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            8,
            metric_type,
            &params,
            fragment_ids.as_deref(),
            noop_progress(),
        )
        .await
        .unwrap();
        assert_eq!(ivf_model.num_partitions(), 257);
    }

    #[rstest]
    #[case::l2(MetricType::L2)]
    #[case::cosine(MetricType::Cosine)]
    #[tokio::test]
    async fn test_streaming_coreset_f64_index_roundtrip(#[case] metric_type: MetricType) {
        const NUM_PARTITIONS: usize = 257;
        const EXPECTED_ROW: usize = 321;
        const K: usize = 5;

        let test_dir = TempStrDir::default();
        let batch = gen_batch()
            .with_seed(42.into())
            .col("id", array::step::<UInt64Type>())
            .col("vector", array::rand_vec::<Float64Type>(4.into()))
            .into_batch_rows(600.into())
            .unwrap();
        let query = batch["vector"].as_fixed_size_list().value(EXPECTED_ROW);
        let mut dataset = InsertBuilder::new(test_dir.as_str())
            .with_params(&WriteParams {
                max_rows_per_file: 300,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        // Both settings are needed to select streaming coreset training.
        let mut ivf_params = IvfBuildParams::new(NUM_PARTITIONS);
        ivf_params.sample_rate = 2;
        ivf_params.streaming_sample_rate = Some(1);
        ivf_params.max_iters = 1;
        let params = VectorIndexParams::with_ivf_flat_params(metric_type, ivf_params);
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();
        drop(dataset);

        let dataset = Dataset::open(test_dir.as_str()).await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        let index = dataset
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let model = index.ivf_model();
        assert_eq!(model.num_partitions(), NUM_PARTITIONS);
        let centroids = model.centroids.as_ref().unwrap();
        assert_eq!(centroids.value_type(), DataType::Float64);
        assert!(
            centroids
                .values()
                .as_primitive::<Float64Type>()
                .values()
                .iter()
                .any(|value| *value != *value as f32 as f64)
        );

        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", query.as_ref(), K)
            .unwrap()
            .distance_metric(metric_type)
            .minimum_nprobes(16);
        let plan = scanner.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvfPartition"), "{plan}");
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), K);
        let ids = result["id"].as_primitive::<UInt64Type>().values();
        assert_eq!(ids[0], EXPECTED_ROW as u64);

        let ground_truth = dataset
            .scan()
            .nearest("vector", query.as_ref(), K)
            .unwrap()
            .distance_metric(metric_type)
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let expected_ids = ground_truth["id"].as_primitive::<UInt64Type>().values();
        let recall = ids.iter().filter(|id| expected_ids.contains(id)).count() as f32 / K as f32;
        assert!(recall >= 0.5, "recall: {recall}, row ids: {ids:?}");
    }

    #[rstest]
    #[case::float16_streaming_fixed(DataType::Float16, false, Some(1), 1, "rq")]
    #[case::float16_streaming_nullable(DataType::Float16, true, Some(1), 1, "rq")]
    #[case::float16_streaming_without_refinement(DataType::Float16, false, Some(1), 0, "rq")]
    #[case::float32_streaming(DataType::Float32, false, Some(1), 1, "rq")]
    #[case::float16_in_memory(DataType::Float16, false, None, 0, "rq")]
    // Flat and SQ fail partition assignment, PQ fails residuals, without
    // Float16 centroids from streaming coreset training.
    #[case::float16_streaming_flat(DataType::Float16, false, Some(1), 1, "flat")]
    #[case::float16_streaming_pq(DataType::Float16, false, Some(1), 1, "pq")]
    #[case::float16_streaming_sq(DataType::Float16, false, Some(1), 1, "sq")]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_ivf_build_and_search_float_types(
        #[case] value_type: DataType,
        #[case] is_nullable: bool,
        #[case] streaming_sample_rate: Option<usize>,
        #[case] refine_passes: usize,
        #[case] index: &str,
    ) {
        const NUM_ROWS: usize = 600;
        const NUM_PARTITIONS: usize = 257;
        const DIMENSION: usize = 32;
        const EXPECTED_ROW: usize = 17;
        const K: usize = 5;

        let test_dir = TempStrDir::default();
        let batch = gen_batch()
            .with_seed(42.into())
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>((DIMENSION as u32).into()),
            )
            .into_batch_rows((NUM_ROWS as u64).into())
            .unwrap();
        let vectors = batch["vector"].as_fixed_size_list();
        let values = arrow::compute::cast(vectors.values(), &value_type).unwrap();
        let vectors = FixedSizeListArray::try_new_from_values(values, DIMENSION as i32).unwrap();
        let query = vectors.value(EXPECTED_ROW);
        let batch = batch
            .replace_column_schema_by_name("vector", vectors.data_type().clone(), Arc::new(vectors))
            .unwrap();
        let schema = Arc::new(Schema::new(vec![
            batch.schema().field(0).clone(),
            batch.schema().field(1).clone().with_nullable(is_nullable),
        ]));
        let batch = RecordBatch::try_new(schema, batch.columns().to_vec()).unwrap();
        let mut dataset = InsertBuilder::new(test_dir.as_str())
            .with_params(&WriteParams {
                max_rows_per_file: NUM_ROWS / 2,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let mut ivf_params = IvfBuildParams::new(NUM_PARTITIONS);
        ivf_params.sample_rate = 2;
        ivf_params.streaming_sample_rate = streaming_sample_rate;
        ivf_params.streaming_refine_passes = refine_passes;
        ivf_params.max_iters = 1;
        let params = match index {
            "rq" => VectorIndexParams::with_ivf_rq_params(
                MetricType::Cosine,
                ivf_params,
                RQBuildParams::new(1),
            ),
            "flat" => VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf_params),
            "pq" => VectorIndexParams::with_ivf_pq_params(
                MetricType::Cosine,
                ivf_params,
                PQBuildParams::new(4, 8),
            ),
            "sq" => VectorIndexParams::with_ivf_sq_params(
                MetricType::Cosine,
                ivf_params,
                SQBuildParams::default(),
            ),
            _ => unreachable!(),
        };
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();
        drop(dataset);

        let dataset = Dataset::open(test_dir.as_str()).await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        let index = dataset
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let model = index.ivf_model();
        assert_eq!(model.num_partitions(), NUM_PARTITIONS);
        assert_eq!(model.centroids_array().unwrap().value_type(), value_type);

        let mut scanner = dataset.scan();
        // Probe and rerank the full fixture to isolate type correctness from
        // partition training and random one-bit quantization quality.
        scanner
            .nearest("vector", query.as_ref(), K)
            .unwrap()
            .distance_metric(MetricType::Cosine)
            .minimum_nprobes(NUM_PARTITIONS)
            .refine(NUM_ROWS.div_ceil(K) as u32);
        let plan = scanner.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvfPartition"), "{plan}");
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), K);
        let ids = result["id"].as_primitive::<UInt64Type>().values();
        assert_eq!(ids[0], EXPECTED_ROW as u64);
        assert!(
            result["_distance"]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|distance| distance.is_finite())
        );

        let ground_truth = dataset
            .scan()
            .nearest("vector", query.as_ref(), K)
            .unwrap()
            .distance_metric(MetricType::Cosine)
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let expected_ids = ground_truth["id"].as_primitive::<UInt64Type>().values();
        let recall = ids.iter().filter(|id| expected_ids.contains(id)).count() as f32 / K as f32;
        assert!(recall >= 0.5, "recall: {recall}, row ids: {ids:?}");
    }

    #[test]
    fn test_fixed_training_ranges_are_sorted_and_bounded() {
        let ranges = generate_fixed_training_ranges(10_000, 1_234, 1_024, 16);
        assert_eq!(ranges.num_rows(), 1_234);
        assert!(ranges.ranges.iter().all(|range| {
            range.start < range.end && range.end <= 10_000 && range_len(range) <= 1_234
        }));
        assert!(
            ranges
                .ranges
                .windows(2)
                .all(|pair| pair[0].end < pair[1].start)
        );

        let all_rows = generate_fixed_training_ranges(128, 256, 1_024, 16);
        assert_eq!(all_rows.ranges, vec![0..128]);
        assert_eq!(all_rows.num_rows(), 128);
    }

    #[test]
    fn test_fixed_training_ranges_chunk_splits_ranges() {
        let ranges = FixedIvfTrainingRanges::new(vec![10..20, 30..45]);
        assert_eq!(ranges.num_rows(), 25);
        assert_eq!(ranges.chunk(0, 5), vec![10..15]);
        assert_eq!(ranges.chunk(5, 12), vec![15..20, 30..37]);
        assert_eq!(ranges.chunk(20, 10), vec![40..45]);
        assert!(ranges.chunk(25, 10).is_empty());
    }

    #[test]
    fn test_split_ranges_by_row_count() {
        assert_eq!(
            split_ranges_by_row_count(&[10..25, 30..33], 8),
            vec![10..18, 18..25, 30..33]
        );
        assert_eq!(
            split_ranges_by_row_count(&[5..8], 0),
            vec![5..6, 6..7, 7..8]
        );
        assert!(split_ranges_by_row_count(&[], 8).is_empty());
    }

    #[test]
    fn test_streaming_ivf_progress_throttle() {
        assert!(should_report_streaming_ivf_progress(1, 64));
        assert!(!should_report_streaming_ivf_progress(63, 64));
        assert!(should_report_streaming_ivf_progress(64, 64));
        assert!(should_report_streaming_ivf_progress(128, 64));
        assert!(should_report_streaming_ivf_progress(2, 0));
    }

    #[test]
    fn test_streaming_coreset_default_rate_is_bounded_by_stream_rate() {
        assert_eq!(default_streaming_coreset_rate(256, 1), 1);
        assert_eq!(default_streaming_coreset_rate(256, 16), 16);
        assert_eq!(default_streaming_coreset_rate(256, 128), 64);
        assert_eq!(default_streaming_coreset_rate(8, 128), 8);
        assert_eq!(streaming_coreset_rate(256, 128, Some(16)), 16);
        assert_eq!(
            streaming_local_coreset_k(1024, 1024 * 128, 16, 2, true),
            1024 * 8
        );
        assert_eq!(
            streaming_local_coreset_k(1024, 1024 * 128, 16, 2, false),
            1024
        );
    }

    #[test]
    fn test_streaming_metric_policy_maps_cosine_and_sizes_local_coresets() {
        assert_eq!(
            streaming_kmeans_metric_policy(DistanceType::Cosine, F32L2Kernel::Standard)
                .unwrap()
                .metric_type(),
            DistanceType::L2
        );
        assert_eq!(
            streaming_kmeans_metric_policy(DistanceType::Hamming, F32L2Kernel::Standard)
                .unwrap()
                .metric_type(),
            DistanceType::Hamming
        );
        assert_eq!(
            L2_METRIC_POLICY.local_coreset_k(1024, 1024 * 128, 16, 2, true),
            1024 * 8
        );
        assert_eq!(
            DOT_METRIC_POLICY.local_coreset_k(1024, 1024 * 128, 16, 2, true),
            512
        );
        assert!(!L2_METRIC_POLICY.disable_local_hierarchical());
        assert!(DOT_METRIC_POLICY.disable_local_hierarchical());
    }

    fn assert_weighted_coreset_reduction<T: StreamingKMeansArrowType>() {
        let mut coreset = WeightedCoreset::<T>::new(1, 4);
        for value in [0.0, 100.0, 1.0, 101.0] {
            coreset.push(&[T::Native::from_f64(value).unwrap()], 1.0, 0.0);
        }

        coreset.reduce_to_budget(1, 2, &L2_METRIC_POLICY).unwrap();

        assert_eq!(coreset.len(), 2);
        assert!((coreset.values[0].as_() - 0.5).abs() < 1e-6);
        assert!((coreset.values[1].as_() - 100.5).abs() < 1e-6);

        let (data, weights, losses) = coreset.into_fsl_parts(1).unwrap();
        assert_eq!(data.value_type(), T::DATA_TYPE);
        assert_eq!(weights, vec![2.0, 2.0]);
        assert!((losses.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        let values = streaming_kmeans_values::<T>(&data).unwrap();
        let (subset, subset_weights, subset_losses) =
            weighted_subset::<T>(values, &weights, &losses, &[1, 0], 1).unwrap();
        assert_eq!(subset.value_type(), T::DATA_TYPE);
        assert_eq!(subset_weights, vec![2.0, 2.0]);
        assert_eq!(subset_losses, vec![losses[1], losses[0]]);
        assert_eq!(
            streaming_kmeans_values::<T>(&subset)
                .unwrap()
                .iter()
                .map(|value| value.as_())
                .collect::<Vec<_>>(),
            vec![100.5, 0.5]
        );
    }

    #[test]
    fn test_weighted_coreset_reduction_groups_nearby_centroids() {
        assert_weighted_coreset_reduction::<Float32Type>();
        assert_weighted_coreset_reduction::<Float64Type>();
    }

    #[test]
    fn test_dot_coreset_reduction_has_zero_merge_residual() {
        let mut coreset = WeightedCoreset::<Float32Type>::new(1, 2);
        coreset.push(&[2.0], 2.0, 0.0);
        coreset.push(&[4.0], 1.0, 0.0);

        coreset.reduce_to_budget(1, 1, &DOT_METRIC_POLICY).unwrap();

        assert_eq!(coreset.len(), 1);
        assert!((coreset.values[0] - 8.0 / 3.0).abs() < 1e-6);
        assert_eq!(coreset.weights, vec![3.0]);
        assert_eq!(coreset.losses, vec![0.0]);
    }

    // One cluster for each of 300 rows over 150 distinct vectors, and a single
    // row under Dot, whose local k is zero
    #[rstest]
    #[case::repeated_rows(300, 150, 300, &L2_METRIC_POLICY)]
    #[case::single_dot_row(1, 1, 0, &DOT_METRIC_POLICY)]
    fn test_local_coreset_keeps_rows_that_fit_its_budget(
        #[case] num_rows: usize,
        #[case] distinct_rows: usize,
        #[case] local_k: usize,
        #[case] metric_policy: &dyn StreamingFloatKMeansMetricPolicy<Float32Type>,
    ) {
        let values = (0..num_rows)
            .flat_map(|row| [(row % distinct_rows) as f32, 0.0])
            .collect::<Vec<_>>();
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(values.clone(), 2).unwrap();
        let mut coreset = WeightedCoreset::<Float32Type>::new(2, num_rows);

        append_local_coreset(
            &mut coreset,
            &data,
            metric_policy,
            local_k,
            1,
            Arc::new(|_, _| {}),
        )
        .unwrap();

        assert_eq!(coreset.values, values);
        assert_eq!(coreset.weights, vec![1.0; num_rows]);
        assert_eq!(coreset.losses, vec![0.0; num_rows]);
    }

    #[test]
    fn test_weighted_dot_summary_preserves_assignment_loss() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![2.0, 4.0], 1).unwrap();
        let weights = vec![2.0, 1.0];
        let losses = vec![0.0, 0.0];

        let result = assign_weighted_points::<Float32Type>(
            &data,
            &weights,
            &losses,
            &[3.0],
            &DOT_METRIC_POLICY,
        )
        .unwrap();

        let raw_loss = 2.0 * (1.0 - 2.0 * 3.0) + (1.0 - 4.0 * 3.0);
        assert!((result.loss - raw_loss).abs() < 1e-6);
        assert!((result.centroids[0] - 8.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_weighted_convergence_scale_is_sign_independent() {
        let metric_policy = &DOT_METRIC_POLICY;
        assert!(metric_policy.has_converged(-10.0, -10.0005));
        assert!(metric_policy.has_converged(10.0, 10.0005));
        assert!(!metric_policy.has_converged(-10.0, -10.01));
        assert!(!metric_policy.has_converged(10.0, 10.01));
        assert!(metric_policy.has_converged(0.0, 0.0));
        assert!(!metric_policy.has_converged(1.0, 0.0));
    }

    #[test]
    fn test_streaming_dot_training_dispatches_supported_types() {
        let f16_data = FixedSizeListArray::try_new_from_values(
            Float16Array::from_iter_values([1.0, 2.0, -1.0, -2.0].into_iter().map(f16::from_f32)),
            1,
        )
        .unwrap();
        let f32_data =
            streaming_kmeans_fsl_from_values::<Float32Type>(vec![1.0, 2.0, -1.0, -2.0], 1).unwrap();
        let f64_data = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![1.0, 2.0, -1.0, -2.0]),
            1,
        )
        .unwrap();
        let int8_data =
            FixedSizeListArray::try_new_from_values(Int8Array::from(vec![1, 2, -1, -2]), 1)
                .unwrap();

        for data in [&f16_data, &f32_data, &f64_data, &int8_data] {
            let model = train_ivf_kmeans_step_arrow_array_no_loss(
                None,
                data,
                KMeansStepOptions {
                    f32_l2: F32L2Kernel::Standard,
                    dimension: 1,
                    metric_type: DistanceType::Dot,
                    num_partitions: 2,
                    sample_rate: 2,
                    max_iters: 1,
                    disable_hierarchical: true,
                    on_progress: Arc::new(|_, _| {}),
                },
            )
            .unwrap();
            assert_eq!(model.centroids.len(), 2);
        }
    }

    #[test]
    fn test_dot_raw_refinement_uses_dot_assignments() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![2.0, -2.0], 1).unwrap();
        let centroids =
            streaming_kmeans_fsl_from_values::<Float32Type>(vec![1.0, -1.0], 1).unwrap();
        let mut cluster_sums = vec![0.0; 2];
        let mut cluster_weights = vec![0.0; 2];

        let loss = accumulate_refine_assignments::<Float32Type>(
            &data,
            &centroids,
            &DOT_METRIC_POLICY,
            &mut cluster_sums,
            &mut cluster_weights,
        )
        .unwrap();

        assert_eq!(cluster_sums, vec![2.0, -2.0]);
        assert_eq!(cluster_weights, vec![1.0, 1.0]);
        assert_eq!(loss, -2.0);
    }

    #[test]
    fn test_weighted_dot_rejects_nonfinite_distance() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![f32::MAX], 1).unwrap();
        let error = assign_weighted_points::<Float32Type>(
            &data,
            &[1.0],
            &[0.0],
            &[f32::MAX],
            &DOT_METRIC_POLICY,
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("nonfinite distance"));
        assert!(error.to_string().contains(&DistanceType::Dot.to_string()));
    }

    #[test]
    fn test_dot_split_priority_is_nonnegative_dispersion() {
        let data = vec![1.0, 3.0];
        let priority =
            <DotMetricPolicy as StreamingFloatKMeansMetricPolicy<Float32Type>>::split_priority(
                &DOT_METRIC_POLICY,
                &data,
                &[1.0, 1.0],
                &[0, 1],
                &[2.0],
                1,
                -100.0,
            );

        assert_eq!(priority, 2.0);
    }

    #[test]
    fn test_squared_l2_accumulates_in_f64() {
        let distance = squared_l2(&[f32::MAX, f32::MAX], &[0.0, 0.0]);

        assert!(distance.is_finite());
        assert!(distance > f64::from(f32::MAX));
    }

    #[test]
    fn test_weighted_assignment_ignores_zero_weight_rows() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![0.0, 10.0], 1).unwrap();
        let result = assign_weighted_points::<Float32Type>(
            &data,
            &[1.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 10.0],
            &L2_METRIC_POLICY,
        )
        .unwrap();
        assert_eq!(result.cluster_weights, vec![1.0, 0.0]);
        assert_eq!(result.centroids, vec![0.0, 10.0]);
        assert_eq!(result.loss, 0.0);
    }

    #[test]
    fn test_weighted_hierarchical_rejects_empty_and_mismatched_inputs() {
        let progress = Arc::new(|_: u32, _: u32| {});
        let params = WeightedHierarchicalKMeansParams {
            dimension: 1,
            target_k: 2,
            metric_policy: &L2_METRIC_POLICY,
            max_iters: 1,
            on_progress: progress,
        };
        let empty = streaming_kmeans_fsl_from_values::<Float32Type>(Vec::new(), 1).unwrap();
        assert!(
            train_weighted_hierarchical_kmeans::<Float32Type>(&empty, &[], &[], &params).is_err()
        );
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![0.0, 1.0], 1).unwrap();
        let error =
            train_weighted_hierarchical_kmeans::<Float32Type>(&data, &[1.0], &[0.0, 0.0], &params)
                .unwrap_err();
        assert!(error.to_string().contains("input lengths do not match"));
    }

    #[rstest]
    #[case::zero_loss(17, 0.0)]
    #[case::lossy_coreset(32, 1_000.0)]
    #[case::exhausted_splits(33, 1_000.0)]
    fn test_weighted_hierarchical_splits_until_target_k(
        #[case] target_k: usize,
        #[case] base_loss: f64,
    ) {
        let values = (0..16)
            .flat_map(|value| [value as f32, value as f32 + 0.1])
            .collect::<Vec<_>>();
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(values, 1).unwrap();
        // A singleton summary can retain a large loss from the raw vectors it
        // represents, even though that summary cannot be split any further.
        let mut losses = vec![0.0; data.len()];
        losses[0] = base_loss;
        let progress = Arc::new(|_: u32, _: u32| {});
        let params = WeightedHierarchicalKMeansParams {
            dimension: 1,
            target_k,
            metric_policy: &L2_METRIC_POLICY,
            max_iters: 3,
            on_progress: progress,
        };
        let result = train_weighted_hierarchical_kmeans::<Float32Type>(
            &data,
            &vec![1.0; 32],
            &losses,
            &params,
        );
        if target_k > data.len() {
            let Err(error) = result else {
                panic!(
                    "a coreset of {} rows cannot serve {target_k} partitions",
                    data.len()
                );
            };
            assert!(
                error
                    .to_string()
                    .contains("smaller than the partition count"),
                "unexpected error: {error}"
            );
            return;
        }
        let result = result.unwrap();
        assert_eq!(result.len(), target_k);
        let values = result.values().as_primitive::<Float32Type>().values();
        let mut sorted = values.to_vec();
        sorted.sort_by(|left, right| left.total_cmp(right));
        let distinct_centroids = 1 + sorted
            .windows(2)
            .filter(|pair| (pair[0] - pair[1]).abs() > 0.001)
            .count();
        assert_eq!(distinct_centroids, target_k.min(data.len()));
    }

    #[test]
    fn test_weighted_update_all_points_single_cluster_and_duplicates() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![3.0, 3.0, 3.0], 1).unwrap();
        let result = assign_weighted_points::<Float32Type>(
            &data,
            &[1.0, 2.0, 3.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 10.0],
            &L2_METRIC_POLICY,
        )
        .unwrap();
        assert_eq!(result.cluster_weights, vec![6.0, 0.0]);
        assert_eq!(result.centroids, vec![3.0, 10.0]);
        assert_eq!(result.membership, vec![Some(0), Some(0), Some(0)]);
    }

    #[test]
    fn test_weighted_update_tie_breaks_to_first_centroid() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![0.0], 1).unwrap();
        let result = assign_weighted_points::<Float32Type>(
            &data,
            &[1.0],
            &[0.0],
            &[-1.0, 1.0],
            &L2_METRIC_POLICY,
        )
        .unwrap();
        assert_eq!(result.membership, vec![Some(0)]);
        assert_eq!(result.cluster_weights, vec![1.0, 0.0]);
    }

    #[test]
    fn test_streaming_partition_boundary_and_sample_rate_helpers() {
        assert_eq!(streaming_local_coreset_k(256, 256, 16, 1, false), 256);
        assert_eq!(streaming_local_coreset_k(257, 257, 16, 1, false), 257);
        assert_eq!(streaming_coreset_rate(256, 1, None), 1);
        assert_eq!(streaming_coreset_rate(256, 256, None), 64);
        assert_eq!(streaming_coreset_rate(256, 256, Some(16)), 16);
        assert_eq!(streaming_coreset_rate(1, 256, None), 1);
    }

    #[tokio::test]
    async fn test_streaming_coreset_rejects_insufficient_sample() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/insufficient", test_dir.as_str());
        let reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("vector", array::rand_vec::<Float32Type>(2.into()))
            .into_reader_rows(RowCount::from(8), BatchCount::from(1));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 1;
        params.streaming_sample_rate = Some(1);
        params.max_iters = 1;
        let error = build_ivf_model(
            &dataset,
            "vector",
            2,
            MetricType::L2,
            &params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("cannot train 257 centroids"),
            "{error}"
        );
    }

    // Disjoint steps only need 257 vectors between them, which an all-null
    // column lacks; multivector steps draw independently, so each of them
    // must hold 257 on its own
    #[rstest]
    #[case::all_null(false, "sampled 0 rows")]
    #[case::multivector(true, "sampled 200 rows")]
    #[tokio::test]
    async fn test_streaming_coreset_rejects_too_few_vectors(
        #[case] multivector: bool,
        #[case] sampled: &str,
    ) {
        let test_dir = TempStrDir::default();
        let values = generate_random_array_with_seed::<Float32Type>(200 * 8, [3; 32]);
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let column: ArrayRef = if multivector {
            let vectors = FixedSizeListArray::try_new(item, 8, Arc::new(values), None).unwrap();
            Arc::new(arrow_array::ListArray::new(
                Arc::new(Field::new("item", vectors.data_type().clone(), true)),
                arrow_buffer::OffsetBuffer::from_lengths(repeat_n(2, 100)),
                Arc::new(vectors),
                None,
            ))
        } else {
            let nulls = Some(NullBuffer::new_null(200));
            Arc::new(FixedSizeListArray::try_new(item, 8, Arc::new(values), nulls).unwrap())
        };
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            column.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &format!("{}/few", test_dir.as_str()),
            None,
        )
        .await
        .unwrap();
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 8;
        params.streaming_sample_rate = Some(2);
        params.max_iters = 1;

        let error = build_ivf_model(
            &dataset,
            "vector",
            8,
            MetricType::Dot,
            &params,
            None,
            noop_progress(),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(error.contains("Not enough training vectors"), "{error}");
        assert!(error.contains(sampled), "{error}");
    }

    #[rstest]
    #[case::fixed_no_refine(false, 0)]
    #[case::fixed_refine(false, 1)]
    #[case::fragments_no_refine(true, 0)]
    #[case::fragments_refine(true, 1)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_fixed_and_fragment_refinement(
        #[case] use_fragments: bool,
        #[case] refine_passes: usize,
    ) {
        const DIMENSION: usize = 1;
        const NUM_PARTITIONS: usize = 257;
        let test_dir = TempStrDir::default();
        let uri = format!("{}/streaming", test_dir.as_str());
        let reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>((DIMENSION as u32).into()),
            )
            .into_reader_rows(RowCount::from(1024), BatchCount::from(2));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();
        let fragment_ids = use_fragments.then(|| {
            dataset
                .get_fragments()
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<Vec<_>>()
        });
        let mut params = IvfBuildParams::new(NUM_PARTITIONS);
        params.sample_rate = 4;
        params.streaming_sample_rate = Some(2);
        params.streaming_refine_passes = refine_passes;
        params.max_iters = 1;
        let model = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            build_ivf_model(
                &dataset,
                "vector",
                DIMENSION,
                MetricType::L2,
                &params,
                fragment_ids.as_deref(),
                lance_index::progress::noop_progress(),
            ),
        )
        .await
        .expect("streaming refinement timed out")
        .unwrap();
        assert_eq!(model.num_partitions(), NUM_PARTITIONS);
        assert_eq!(model.dimension(), DIMENSION);
        let centroids = model.centroids.unwrap();
        assert_eq!(centroids.len(), NUM_PARTITIONS);
        assert!(
            centroids
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|value| value.is_finite())
        );
    }

    #[tokio::test]
    async fn test_streaming_coreset_dimension_one_and_empty_dataset_errors() {
        let test_dir = TempStrDir::default();
        let empty_uri = format!("{}/empty", test_dir.as_str());
        let empty_reader = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("vector", array::rand_vec::<Float32Type>(1.into()))
            .into_reader_rows(RowCount::from(0), BatchCount::from(1));
        let empty = Dataset::write(empty_reader, &empty_uri, None)
            .await
            .unwrap();
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 1;
        params.streaming_sample_rate = Some(1);
        let error = build_ivf_model(
            &empty,
            "vector",
            1,
            MetricType::L2,
            &params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap_err();
        assert!(!error.to_string().is_empty());
    }

    #[test]
    fn test_dot_assignment_accepts_negative_distances() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![2.0, -2.0], 1).unwrap();
        let result = assign_weighted_points::<Float32Type>(
            &data,
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[1.0, -1.0],
            &DOT_METRIC_POLICY,
        )
        .unwrap();
        assert_eq!(result.membership, vec![Some(0), Some(1)]);
        assert!(result.loss < 0.0);
        assert_eq!(result.centroids, vec![2.0, -2.0]);
    }

    #[test]
    fn test_dot_refinement_preserves_empty_centroid() {
        let data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![2.0, 2.0], 1).unwrap();
        let initial =
            streaming_kmeans_fsl_from_values::<Float32Type>(vec![10.0, -10.0], 1).unwrap();
        let result = refine_weighted_kmeans::<Float32Type>(
            &data,
            &[1.0, 1.0],
            &[0.0, 0.0],
            &initial,
            &DOT_METRIC_POLICY,
            1,
            Arc::new(|_, _| {}),
        )
        .unwrap();
        assert_eq!(result.centroids, vec![2.0, -10.0]);
        assert_eq!(result.cluster_weights, vec![2.0, 0.0]);
    }

    #[test]
    fn test_weighted_kmeanspp_initialization_selects_distant_centroids() {
        let values = vec![0.0, 0.1, 100.0, 101.0];
        let weights = vec![1.0; 4];
        let centroids = initialize_weighted_centroids::<Float32Type>(&values, 1, 2, 4, &weights);

        assert_eq!(centroids.len(), 2);
        assert!(
            (centroids[0] - centroids[1]).abs() > 10.0,
            "weighted kmeans++ should seed distant coreset regions, got {:?}",
            centroids
        );
    }

    #[test]
    fn test_prepare_streaming_coreset_sample_selects_working_type() {
        let f16_data = FixedSizeListArray::try_new_from_values(
            Float16Array::from_iter_values([1.25, -2.5].into_iter().map(f16::from_f32)),
            1,
        )
        .unwrap();
        let prepared_f16 = prepare_streaming_coreset_sample::<Float32Type>(f16_data).unwrap();
        assert_eq!(prepared_f16.value_type(), DataType::Float32);
        assert_eq!(
            prepared_f16.values().as_primitive::<Float32Type>().values(),
            &[1.25, -2.5]
        );

        let int8_data =
            FixedSizeListArray::try_new_from_values(Int8Array::from(vec![1, -2]), 1).unwrap();
        let prepared_int8 = prepare_streaming_coreset_sample::<Float32Type>(int8_data).unwrap();
        assert_eq!(prepared_int8.value_type(), DataType::Float32);
        assert_eq!(
            prepared_int8
                .values()
                .as_primitive::<Float32Type>()
                .values(),
            &[1.0, -2.0]
        );

        let f64_data =
            streaming_kmeans_fsl_from_values::<Float64Type>(vec![1.0 + f64::EPSILON, 2.0], 1)
                .unwrap();
        let prepared_f64 = prepare_streaming_coreset_sample::<Float64Type>(f64_data).unwrap();
        assert_eq!(prepared_f64.value_type(), DataType::Float64);
        assert_eq!(
            prepared_f64.values().as_primitive::<Float64Type>().values()[0],
            1.0 + f64::EPSILON
        );

        let f32_data = streaming_kmeans_fsl_from_values::<Float32Type>(vec![1.0], 1).unwrap();
        let prepared_f32 =
            prepare_streaming_coreset_sample::<Float32Type>(f32_data.clone()).unwrap();
        assert_eq!(prepared_f32.value_type(), DataType::Float32);
        assert_eq!(
            prepared_f32.values().as_primitive::<Float32Type>().values(),
            &[1.0]
        );

        let error = prepare_streaming_coreset_sample::<Float64Type>(f32_data).unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("expected Float64 input values, got Float32"),
            "{error}"
        );
    }

    fn assert_weighted_assignment_preserves_empty_centroid<T: StreamingKMeansArrowType>() {
        let data = streaming_kmeans_fsl_from_values::<T>(
            vec![
                T::Native::from_f64(0.0).unwrap(),
                T::Native::from_f64(10.0).unwrap(),
            ],
            1,
        )
        .unwrap();
        let centroids = vec![
            T::Native::from_f64(0.0).unwrap(),
            T::Native::from_f64(10.0).unwrap(),
            T::Native::from_f64(20.0).unwrap(),
        ];
        let result = assign_weighted_points::<T>(
            &data,
            &[1.0, 1.0],
            &[0.0, 0.0],
            &centroids,
            &L2_METRIC_POLICY,
        )
        .unwrap();

        assert_eq!(result.cluster_weights, vec![1.0, 1.0, 0.0]);
        assert_eq!(result.centroids[2].as_(), 20.0);
    }

    #[test]
    fn test_weighted_assignment_preserves_empty_centroid_for_both_types() {
        assert_weighted_assignment_preserves_empty_centroid::<Float32Type>();
        assert_weighted_assignment_preserves_empty_centroid::<Float64Type>();
    }

    #[test]
    fn test_weighted_f64_centroids_retain_precision() {
        const BASE: f64 = 16_777_216.0;
        const EXPECTED_MEAN: f64 = 16_777_217.0;

        let data =
            streaming_kmeans_fsl_from_values::<Float64Type>(vec![BASE, BASE + 2.0], 1).unwrap();
        let assigned = assign_weighted_points::<Float64Type>(
            &data,
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[BASE],
            &L2_METRIC_POLICY,
        )
        .unwrap();
        assert_eq!(assigned.centroids, vec![EXPECTED_MEAN]);
        assert_ne!(assigned.centroids[0] as f32 as f64, EXPECTED_MEAN);

        let mut coreset = WeightedCoreset::<Float64Type>::new(1, 2);
        coreset.push(&[BASE], 1.0, 0.0);
        coreset.push(&[BASE + 2.0], 1.0, 0.0);
        coreset.reduce_to_budget(1, 1, &L2_METRIC_POLICY).unwrap();
        assert_eq!(coreset.values, vec![EXPECTED_MEAN]);
        assert_eq!(coreset.weights, vec![2.0]);
        assert_eq!(coreset.losses, vec![2.0]);
    }

    #[test]
    fn test_weighted_f64_coreset_preserves_extreme_magnitudes() {
        let subnormal = f64::MIN_POSITIVE;
        let mut tiny = WeightedCoreset::<Float64Type>::new(1, 2);
        tiny.push(&[subnormal], 1.0, 0.0);
        tiny.push(&[subnormal * 2.0], 1.0, 0.0);
        tiny.reduce_to_budget(1, 1, &L2_METRIC_POLICY).unwrap();
        assert_eq!(tiny.values, vec![subnormal * 1.5]);
        assert_ne!(tiny.values[0], tiny.values[0] as f32 as f64);

        let large = 1.0e100_f64;
        let delta = 2.0e84_f64;
        let mut huge = WeightedCoreset::<Float64Type>::new(1, 2);
        huge.push(&[large], 1.0, 0.0);
        huge.push(&[large + delta], 1.0, 0.0);
        huge.reduce_to_budget(1, 1, &L2_METRIC_POLICY).unwrap();
        assert!(huge.values[0].is_finite());
        assert!(huge.losses[0].is_finite());
        assert_ne!(huge.values[0], huge.values[0] as f32 as f64);
    }

    #[tokio::test]
    async fn test_fixed_cosine_sampler_preserves_f64_normalization() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/cosine-f64", test_dir.as_str());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 2),
            false,
        )]));
        let vectors = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![3.0, 4.0, 5.0, 12.0]),
            2,
        )
        .unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        let sampler = FixedIvfTrainingSampler::try_new(&dataset, "vector")
            .unwrap()
            .unwrap();
        let (sample, metric) = sampler
            .sample_ranges(&[0..2], MetricType::Cosine)
            .await
            .unwrap();
        assert_eq!(metric, MetricType::L2);
        assert_eq!(sample.value_type(), DataType::Float64);
        let values = sample.values().as_primitive::<Float64Type>().values();
        for vector in values.as_chunks::<2>().0 {
            assert!((vector.iter().map(|value| value * value).sum::<f64>() - 1.0).abs() < 1e-14);
        }
        assert!((values[0] - 0.6).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn test_f64_refinement_sources_retain_exact_mean() {
        const BASE: f64 = 16_777_216.0;
        const EXPECTED_MEAN: f64 = 16_777_216.5;
        let test_dir = TempStrDir::default();
        let uri = format!("{}/refine-f64", test_dir.as_str());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 1),
            false,
        )]));
        let vectors =
            FixedSizeListArray::try_new_from_values(Float64Array::from(vec![BASE, BASE + 1.0]), 1)
                .unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        let initial = streaming_kmeans_fsl_from_values::<Float64Type>(vec![BASE], 1).unwrap();
        let sampler = FixedIvfTrainingSampler::try_new(&dataset, "vector")
            .unwrap()
            .unwrap();
        let ranges = FixedIvfTrainingRanges::new(vec![0..2]);
        let fixed = refine_streaming_kmeans_with_sampler::<Float64Type>(
            &sampler,
            &L2_METRIC_POLICY,
            2,
            &ranges,
            &initial,
            1,
            Arc::new(|_, _| {}),
        )
        .await
        .unwrap();
        let fragment_ids = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        let resampled = refine_streaming_kmeans_with_resampling::<Float64Type>(
            &dataset,
            "vector",
            &L2_METRIC_POLICY,
            2,
            2,
            1,
            &initial,
            Some(&fragment_ids),
            1,
            Arc::new(|_, _| {}),
        )
        .await
        .unwrap();
        for refined in [fixed, resampled] {
            assert_eq!(refined.value_type(), DataType::Float64);
            let value = refined.values().as_primitive::<Float64Type>().value(0);
            assert_eq!(value, EXPECTED_MEAN);
            assert_ne!(value, value as f32 as f64);
        }
    }

    #[rstest]
    #[case::f16("f16", DataType::Float16)]
    #[case::f32("f32", DataType::Float32)]
    #[case::f64("f64", DataType::Float64)]
    #[case::int8("int8", DataType::Float32)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_streaming_coreset_output_type_contract(
        #[case] input_type: &str,
        #[case] expected_output: DataType,
    ) {
        const DIMENSION: usize = 2;
        const ROWS: usize = 600;
        let value_count = ROWS * DIMENSION;
        let (value_type, values): (DataType, ArrayRef) = match input_type {
            "f16" => (
                DataType::Float16,
                Arc::new(Float16Array::from_iter_values(
                    (0..value_count).map(|value| f16::from_f32(value as f32 / 100.0)),
                )),
            ),
            "f32" => (
                DataType::Float32,
                Arc::new(Float32Array::from_iter_values(
                    (0..value_count).map(|value| value as f32 / 100.0),
                )),
            ),
            "f64" => (
                DataType::Float64,
                Arc::new(Float64Array::from_iter_values(
                    (0..value_count).map(|value| value as f64 / 100.0 + f64::EPSILON),
                )),
            ),
            "int8" => (
                DataType::Int8,
                Arc::new(Int8Array::from_iter_values((0..ROWS).flat_map(|row| {
                    [(row & 0xff) as u8 as i8, (row >> 8) as u8 as i8]
                }))),
            ),
            _ => unreachable!(),
        };
        let test_dir = TempStrDir::default();
        let uri = format!("{}/type-{input_type}", test_dir.as_str());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", value_type, true)),
                DIMENSION as i32,
            ),
            false,
        )]));
        let vectors = FixedSizeListArray::try_new_from_values(values, DIMENSION as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        let mut params = IvfBuildParams::new(257);
        params.sample_rate = 2;
        params.streaming_sample_rate = Some(1);
        params.max_iters = 1;
        let model = build_ivf_model(
            &dataset,
            "vector",
            DIMENSION,
            MetricType::L2,
            &params,
            None,
            lance_index::progress::noop_progress(),
        )
        .await
        .unwrap();
        assert_eq!(model.centroids.unwrap().value_type(), expected_output);
    }

    #[tokio::test]
    async fn test_create_ivf_pq_f16() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        const DIM: usize = 32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float16, true)),
                DIM as i32,
            ),
            true,
        )]));

        let arr = generate_random_array_with_seed::<Float16Type>(1000 * DIM, [22; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            PQBuildParams::new(4, 8),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let results = dataset
            .scan()
            .nearest(
                "vector",
                &Float32Array::from_iter_values(repeat_n(0.5, DIM)),
                5,
            )
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].num_rows(), 5);
        let batch = &results[0];
        assert_eq!(
            batch.schema(),
            Arc::new(Schema::new(vec![
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float16, true)),
                        DIM as i32,
                    ),
                    true,
                ),
                Field::new("_distance", DataType::Float32, true)
            ]))
        );
    }

    #[tokio::test]
    async fn test_create_ivf_pq_f16_with_codebook() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        const DIM: usize = 32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float16, true)),
                DIM as i32,
            ),
            true,
        )]));

        let arr = generate_random_array_with_seed::<Float16Type>(1000 * DIM, [22; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let codebook = Arc::new(generate_random_array_with_seed::<Float16Type>(
            256 * DIM,
            [22; 32],
        ));
        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            PQBuildParams::with_codebook(4, 8, codebook),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let results = dataset
            .scan()
            .nearest(
                "vector",
                &Float32Array::from_iter_values(repeat_n(0.5, DIM)),
                5,
            )
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].num_rows(), 5);
        let batch = &results[0];
        assert_eq!(
            batch.schema(),
            Arc::new(Schema::new(vec![
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float16, true)),
                        DIM as i32,
                    ),
                    true,
                ),
                Field::new("_distance", DataType::Float32, true)
            ]))
        );
    }

    /// A codebook whose sub-vector width disagrees with the column used to be
    /// accepted: the PQ transform derives the width from the column, so an
    /// oversized codebook had its sub-vector boundaries read at the wrong
    /// offsets and produced a searchable but wrong index, with no error.
    ///
    /// The two index file versions reach the codebook through different
    /// writers, so both are covered.
    #[rstest]
    #[case::v3(IndexFileVersion::V3)]
    #[case::legacy(IndexFileVersion::Legacy)]
    #[tokio::test]
    async fn test_create_ivf_pq_rejects_mismatched_codebook(#[case] version: IndexFileVersion) {
        const DIM: usize = 32;
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        )]));
        let arr = generate_random_array_with_seed::<Float32Type>(1000 * DIM, [22; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        // Twice the required 256 * DIM. Divisible by the column dimension, so
        // nothing downstream complains on its own.
        let codebook = Arc::new(generate_random_array_with_seed::<Float32Type>(
            256 * DIM * 2,
            [22; 32],
        ));
        let mut params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            fast_ivf_params(2),
            PQBuildParams::with_codebook(4, 8, codebook),
        );
        params.version = version;
        let error = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .expect_err("a codebook that does not match the column must be rejected");
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains(&(256 * DIM * 2).to_string())
                && message.contains(&(256 * DIM).to_string()),
            "the error must give the supplied and the required size: {message}"
        );
    }

    /// The codebook length matches, but its values are f32 while the column is
    /// f16. Every create path used to accept it and panic on the first batch
    /// when quantization read the codebook as f16.
    #[rstest]
    #[case::v3(IndexFileVersion::V3)]
    #[case::legacy(IndexFileVersion::Legacy)]
    #[tokio::test]
    async fn test_create_ivf_pq_rejects_codebook_of_another_value_type(
        #[case] version: IndexFileVersion,
    ) {
        const DIM: usize = 32;
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float16, true)),
                DIM as i32,
            ),
            true,
        )]));
        let arr = generate_random_array_with_seed::<Float16Type>(1000 * DIM, [22; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let codebook = Arc::new(generate_random_array_with_seed::<Float32Type>(
            256 * DIM,
            [22; 32],
        ));
        let mut params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            fast_ivf_params(2),
            PQBuildParams::with_codebook(4, 8, codebook),
        );
        params.version = version;
        let error = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .expect_err("a codebook of another value type must be rejected");
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        assert!(
            error.to_string().contains(
                "PQ codebook value type Float32 does not match the vector value type Float16"
            ),
            "{error}"
        );
    }

    #[rstest]
    #[case::unit_scale(1.0)]
    #[case::large_values(1000.0)]
    #[tokio::test]
    async fn test_create_ivf_flat_f16(#[case] magnitude: f32) {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        const DIM: usize = 32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float16, true)),
                DIM as i32,
            ),
            true,
        )]));

        let arr = generate_random_array_with_seed::<Float16Type>(1024 * DIM, [22; 32]);
        let arr = Float16Array::from_iter_values(
            arr.values()
                .iter()
                .map(|v| f16::from_f32(v.to_f32() * magnitude)),
        );
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(
            batches,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 512,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let mut ivf_params = IvfBuildParams::new(2);
        ivf_params.max_iters = 2;
        let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf_params);
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        let index = dataset
            .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let centroids = index.ivf_model().centroids.as_ref().unwrap();
        assert!(
            centroids
                .values()
                .as_primitive::<Float16Type>()
                .values()
                .iter()
                .all(|v| v.is_finite() && v.to_f32() > 0.0 && v.to_f32() <= magnitude)
        );

        let query = Float16Array::from_iter_values(repeat_n(f16::from_f32(0.5 * magnitude), DIM));
        let results = dataset
            .scan()
            .with_row_id()
            .nearest("vector", &query, 5)
            .unwrap()
            .minimum_nprobes(2)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 5);
        assert!(
            results["_distance"]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|v| v.is_finite())
        );
        let ground_truth = dataset
            .scan()
            .with_row_id()
            .nearest("vector", &query, 5)
            .unwrap()
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let ids = results[ROW_ID].as_primitive::<UInt64Type>().values();
        let expected_ids = ground_truth[ROW_ID].as_primitive::<UInt64Type>().values();
        let recall = ids.iter().filter(|id| expected_ids.contains(id)).count() as f32 / 5.0;
        assert!(recall >= 0.5, "recall: {recall}");
        let schema = results.schema();
        let field = schema.field(0);
        let DataType::FixedSizeList(item, _) = field.data_type() else {
            panic!("vector column should remain fixed size list");
        };
        assert_eq!(item.data_type(), &DataType::Float16);
    }

    #[tokio::test]
    async fn test_create_ivf_hnsw_flat_f16() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        const DIM: usize = 32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float16, true)),
                DIM as i32,
            ),
            true,
        )]));

        let arr = generate_random_array_with_seed::<Float16Type>(1000 * DIM, [22; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let params = VectorIndexParams::ivf_hnsw(
            MetricType::L2,
            IvfBuildParams::new(2),
            HnswBuildParams::default(),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let query = Float16Array::from_iter_values(repeat_n(f16::from_f32(0.5), DIM));
        let results = dataset
            .scan()
            .nearest("vector", &query, 5)
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].num_rows(), 5);
        let schema = results[0].schema();
        let field = schema.field(0);
        let DataType::FixedSizeList(item, _) = field.data_type() else {
            panic!("vector column should remain fixed size list");
        };
        assert_eq!(item.data_type(), &DataType::Float16);
    }

    #[tokio::test]
    async fn test_create_ivf_pq_with_invalid_num_sub_vectors() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        const DIM: usize = 32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        )]));

        let arr = generate_random_array_with_seed::<Float32Type>(1000 * DIM, [22; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(arr, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(256),
            PQBuildParams::new(6, 8),
        );
        let res = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await;
        match &res {
            Err(Error::InvalidInput { source, .. }) => {
                assert!(
                    source
                        .to_string()
                        .contains("num_sub_vectors must divide vector dimension"),
                    "{:?}",
                    res
                );
            }
            _ => panic!("Expected InvalidInput error: {:?}", res),
        }
    }

    fn ground_truth(
        fsl: &FixedSizeListArray,
        query: &[f32],
        k: usize,
        distance_type: DistanceType,
    ) -> Vec<(f32, u32)> {
        let dim = fsl.value_length() as usize;
        let mut dists = fsl
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .chunks(dim)
            .enumerate()
            .map(|(i, vec)| {
                let dist = distance_type.try_func().unwrap()(query, vec);
                (dist, i as u32)
            })
            .collect_vec();
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        dists.truncate(k);
        dists
    }

    #[rstest]
    #[tokio::test]
    async fn test_create_ivf_hnsw_pq(#[values(false, true)] deprecated_builder: bool) {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let nlist = 2;
        let (mut dataset, vector_array) =
            generate_test_dataset_with_rows(test_uri, 0.0..1.0, 512).await;

        // The live build samples IVF training rows and initializes both k-means
        // models from OS entropy, so this fixture's recall is a random variable
        // whose tail crosses the assertion. Train both models here from fixed
        // rows with the production trainers, then build the index with them.
        // Partitioning, PQ encoding, HNSW construction and search are unchanged.
        let flat = vector_array.values().as_primitive::<Float32Type>();
        let mut train_ivf_params = fast_ivf_params(nlist);
        let training_rows = nlist * train_ivf_params.sample_rate;
        let training_sample =
            FixedSizeListArray::try_new_from_values(flat.slice(0, training_rows * DIM), DIM as i32)
                .unwrap();
        train_ivf_params.centroids = Some(Arc::new(
            FixedSizeListArray::try_new_from_values(flat.slice(0, nlist * DIM), DIM as i32)
                .unwrap(),
        ));
        train_ivf_params.retrain = true;
        let ivf_model = train_ivf_model_from_sample(
            training_sample,
            MetricType::L2,
            &train_ivf_params,
            noop_progress(),
        )
        .await
        .unwrap();
        let ivf_centroids = Arc::new(ivf_model.centroids.unwrap());

        let transformer = lance_index::vector::ivf::new_ivf_transformer(
            ivf_centroids.as_ref().clone(),
            DistanceType::L2,
            vec![],
        );
        let residuals = transformer.compute_residual(&vector_array).unwrap();
        let initial_codebook = FixedSizeListArray::try_new_from_values(
            residuals
                .values()
                .as_primitive::<Float32Type>()
                .slice(0, 256 * DIM),
            DIM as i32,
        )
        .unwrap();
        let mut train_pq_params = fast_pq_params(4, 8);
        train_pq_params.codebook = Some(Arc::new(initial_codebook));
        let trained_pq = train_pq_params.build(&residuals, DistanceType::L2).unwrap();

        let mut ivf_params = fast_ivf_params(nlist);
        ivf_params.centroids = Some(ivf_centroids);
        let mut pq_params = fast_pq_params(4, 8);
        pq_params.codebook = Some(Arc::new(
            trained_pq
                .codebook
                .values()
                .as_primitive::<Float32Type>()
                .clone(),
        ));
        let hnsw_params = fast_hnsw_params();
        let params = VectorIndexParams::with_ivf_hnsw_pq_params(
            MetricType::L2,
            ivf_params,
            hnsw_params,
            pq_params,
        );

        if deprecated_builder {
            let [
                StageParams::Ivf(ivf),
                StageParams::Hnsw(hnsw),
                StageParams::PQ(pq),
            ] = params.stages.as_slice()
            else {
                unreachable!("IVF_HNSW_PQ params have three stages")
            };
            let uuid = Uuid::new_v4();
            #[allow(deprecated)]
            build_ivf_hnsw_pq_index(
                &dataset,
                "vector",
                "vector_idx",
                uuid,
                MetricType::L2,
                ivf,
                hnsw,
                pq,
            )
            .await
            .unwrap();
            let segment = IndexSegment::new(
                uuid,
                dataset.table_state.fragment_bitmap.as_ref().clone(),
                [dataset.schema().field("vector").unwrap().id],
                Arc::new(vector_index_details(&params, None)),
                crate::index::vector::vector_index_version_for(
                    &dataset,
                    params.index_type(),
                    &params,
                ) as i32,
                dataset.version().version,
                [],
            );
            dataset
                .commit_existing_index_segments("vector_idx", "vector", vec![segment])
                .await
                .unwrap();
        } else {
            dataset
                .create_index(&["vector"], IndexType::Vector, None, &params, false)
                .await
                .unwrap();
        }

        let query = vector_array.value(0);
        let query = query.as_primitive::<Float32Type>();
        let k = 20;
        let results = dataset
            .scan()
            .with_row_id()
            .nearest("vector", query, k)
            .unwrap()
            .minimum_nprobes(nlist)
            .ef(64)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(k, results.num_rows());

        let row_ids = results
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap() as u32)
            .collect::<Vec<_>>();
        let dists = results
            .column_by_name("_distance")
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .values()
            .to_vec();

        let results = dists.into_iter().zip(row_ids.into_iter()).collect_vec();
        let gt = ground_truth(&vector_array, query.values(), k, DistanceType::L2);

        let results_set = results.iter().map(|r| r.1).collect::<HashSet<_>>();
        let gt_set = gt.iter().map(|r| r.1).collect::<HashSet<_>>();
        assert_eq!(results_set.len(), k, "search returned duplicate row ids");
        assert!(
            results.iter().all(|(distance, _)| distance.is_finite()),
            "search returned a non-finite distance: {results:?}"
        );
        assert!(
            results.windows(2).all(|pair| pair[0].0 <= pair[1].0),
            "search distances are not sorted: {results:?}"
        );

        let recall = results_set.intersection(&gt_set).count() as f32 / k as f32;
        assert!(
            recall >= 0.5,
            "recall: {}\n results: {:?}\n\ngt: {:?}",
            recall,
            results,
            gt,
        );
    }

    #[tokio::test]
    async fn test_create_ivf_hnsw_with_empty_partition() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        // the generate_test_dataset function generates a dataset with 1000 vectors,
        // so 1001 partitions will have at least one empty partition
        let nlist = 1001;
        let (mut dataset, vector_array) = generate_test_dataset(test_uri, 0.0..1.0).await;

        let centroids = generate_random_array(nlist * DIM);
        let ivf_centroids = FixedSizeListArray::try_new_from_values(centroids, DIM as i32).unwrap();
        let ivf_params =
            IvfBuildParams::try_with_centroids(nlist, Arc::new(ivf_centroids)).unwrap();

        let distance_type = DistanceType::L2;
        let sq_params = SQBuildParams::default();
        let hnsw_params = HnswBuildParams::default();
        let params = VectorIndexParams::with_ivf_hnsw_sq_params(
            distance_type,
            ivf_params,
            hnsw_params,
            sq_params,
        );

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        let query = vector_array.value(0);
        let query = query.as_primitive::<Float32Type>();
        let k = 100;
        let results = dataset
            .scan()
            .with_row_id()
            .nearest("vector", query, k)
            .unwrap()
            .minimum_nprobes(nlist)
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(1, results.len());
        assert_eq!(k, results[0].num_rows());

        let row_ids = results[0]
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap() as u32)
            .collect::<Vec<_>>();
        let dists = results[0]
            .column_by_name("_distance")
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .values()
            .to_vec();

        let results = dists.into_iter().zip(row_ids.into_iter()).collect_vec();
        let gt = ground_truth(&vector_array, query.values(), k, distance_type);

        let results_set = results.iter().map(|r| r.1).collect::<HashSet<_>>();
        let gt_set = gt.iter().map(|r| r.1).collect::<HashSet<_>>();

        let recall = results_set.intersection(&gt_set).count() as f32 / k as f32;
        assert!(
            recall >= 0.9,
            "recall: {}\n results: {:?}\n\ngt: {:?}",
            recall,
            results,
            gt,
        );
    }

    #[tokio::test]
    async fn test_check_cosine_normalization() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        const DIM: usize = 32;

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        )]));

        let arr = generate_random_array_with_range::<Float32Type>(1000 * DIM, 1000.0..1001.0);
        let fsl = FixedSizeListArray::try_new_from_values(arr.clone(), DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let params = VectorIndexParams::ivf_pq(2, 8, 4, MetricType::Cosine, 50);
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let idx = dataset
            .open_generic_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ivf_idx = idx.as_any().downcast_ref::<v2::IvfPq>().unwrap();

        assert!(
            ivf_idx
                .ivf_model()
                .centroids
                .as_ref()
                .unwrap()
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|v| (0.0..=1.0).contains(v))
        );

        // PQ code is on residual space
        let pq_store = ivf_idx.load_partition_storage(0, None).await.unwrap();
        pq_store
            .codebook()
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .for_each(|v| assert!((-1.0..=1.0).contains(v), "Got {}", v));

        let dataset = Dataset::open(test_uri).await.unwrap();

        let mut correct_times = 0;
        for query_id in 0..10 {
            let query = &arr.slice(query_id * DIM, DIM);
            let results = dataset
                .scan()
                .with_row_id()
                .nearest("vector", query, 1)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(results.num_rows(), 1);
            let row_id = results
                .column_by_name("_rowid")
                .unwrap()
                .as_primitive::<UInt64Type>()
                .value(0);
            if row_id == (query_id as u64) {
                correct_times += 1;
            }
        }

        assert!(correct_times >= 9, "correct: {}", correct_times);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_build_ivf_model_progress_callback() {
        use lance_index::progress::IndexBuildProgress;
        use tokio::sync::Mutex;

        #[derive(Debug)]
        struct RecordingProgress {
            calls: Arc<Mutex<Vec<(String, u64)>>>,
        }

        #[lance_derive::async_trait]
        impl IndexBuildProgress for RecordingProgress {
            async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
                Ok(())
            }
            async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()> {
                self.calls.lock().await.push((stage.to_string(), completed));
                Ok(())
            }
            async fn stage_complete(&self, _: &str) -> Result<()> {
                Ok(())
            }
        }

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (dataset, _) = generate_test_dataset(test_uri, 1000.0..1100.0).await;

        let ivf_params = IvfBuildParams::new(2);
        let calls: Arc<Mutex<Vec<(String, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        let progress: Arc<dyn IndexBuildProgress> = Arc::new(RecordingProgress {
            calls: calls.clone(),
        });

        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            DIM,
            MetricType::L2,
            &ivf_params,
            None,
            progress,
        )
        .await
        .unwrap();
        assert_eq!(2, ivf_model.num_partitions());

        // Let spawned progress tasks complete.
        tokio::task::yield_now().await;

        let recorded = calls.lock().await;
        assert!(
            !recorded.is_empty(),
            "Expected progress callbacks to be called"
        );
        // All calls should be for train_ivf stage
        for (stage, _) in recorded.iter() {
            assert_eq!(stage, "train_ivf");
        }
        // Completed values should be monotonically increasing
        for window in recorded.windows(2) {
            assert!(
                window[1].1 >= window[0].1,
                "Expected monotonically increasing progress: {} >= {}",
                window[1].1,
                window[0].1,
            );
        }
    }

    #[tokio::test]
    async fn test_prewarm_ivf_legacy() {
        use lance_io::assert_io_eq;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let dim = DIM as i32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        )]));
        let vectors = generate_random_array(512 * DIM);
        let fsl = FixedSizeListArray::try_new_from_values(vectors, dim).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let nlist = 4;
        let params = VectorIndexParams::with_ivf_pq_params(
            DistanceType::L2,
            IvfBuildParams::new(nlist),
            PQBuildParams::default(),
        )
        .version(IndexFileVersion::Legacy)
        .clone();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("my_idx".to_owned()),
                &params,
                true,
            )
            .await
            .unwrap();

        // Reset IO stats after index creation
        dataset.table_state.storage.as_ref().io_stats_incremental();

        // Prewarm should perform IO to load all partitions into cache
        dataset.prewarm_index("my_idx").await.unwrap();
        let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert!(
            stats.read_iops > 0,
            "prewarm should have read from disk, but read_iops was 0"
        );

        // Can query index without IO
        let q = Float32Array::from_iter_values(repeat_n(0.0, DIM));
        dataset
            .scan()
            .nearest("vector", &q, 10)
            .unwrap()
            .project(&["_rowid"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert_io_eq!(
            stats,
            read_iops,
            0,
            "query should not perform IO after prewarm"
        );

        // Second prewarm should not need IO (already cached)
        dataset.prewarm_index("my_idx").await.unwrap();
        let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert_io_eq!(stats, read_iops, 0, "second prewarm should not perform IO");
    }

    /// Count this process's descriptors for index files under `prefix`.
    ///
    /// Deleted files still match: their `/proc` link keeps the old path with a
    /// ` (deleted)` suffix.
    #[cfg(target_os = "linux")]
    fn count_open_index_fds(prefix: &str) -> usize {
        std::fs::read_dir("/proc/self/fd")
            .expect("read /proc/self/fd")
            .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
            .filter(|target| {
                let target = target.to_string_lossy();
                target.starts_with(prefix) && target.contains("_indices")
            })
            .count()
    }

    /// A cached legacy index must not keep a descriptor open for the file it
    /// was loaded from. Creating indexes in a loop mints a new UUID each time;
    /// before the fix the session index cache pinned one descriptor per UUID,
    /// which is what let descriptor counts grow with every optimize/rewrite.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn test_legacy_index_cache_does_not_pin_file_descriptors() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let dim = DIM as i32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        )]));
        let vectors = generate_random_array(512 * DIM);
        let fsl = FixedSizeListArray::try_new_from_values(vectors, dim).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let params = VectorIndexParams::with_ivf_pq_params(
            DistanceType::L2,
            IvfBuildParams::new(4),
            PQBuildParams::default(),
        )
        .version(IndexFileVersion::Legacy)
        .clone();
        let query = Float32Array::from_iter_values(repeat_n(0.0, DIM));

        for round in 0..4 {
            dataset
                .create_index(
                    &["vector"],
                    IndexType::Vector,
                    Some("my_idx".to_owned()),
                    &params,
                    true,
                )
                .await
                .unwrap();

            // Querying opens the index, which caches it for the session.
            dataset
                .scan()
                .nearest("vector", &query, 10)
                .unwrap()
                .project(&["_rowid"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();

            let open_fds = count_open_index_fds(test_dir.as_str());
            assert_eq!(
                open_fds, 0,
                "round {round}: cached legacy index pinned {open_fds} descriptors"
            );
        }
    }

    #[tokio::test]
    async fn test_prewarm_ivf_legacy_multiple_deltas() {
        use lance_io::assert_io_eq;

        let test_dir = copy_test_data_to_tmp("v0.21.0/bad_index_fragment_bitmap").unwrap();
        let test_uri = test_dir.path_str();
        let test_uri = &test_uri;

        // Trigger migration to repair legacy corrupt fragment bitmaps.
        let mut dataset = Dataset::open(test_uri).await.unwrap();
        dataset.index_statistics("vector_idx").await.unwrap();
        dataset.checkout_latest().await.unwrap();

        // Reopen dataset to avoid carrying index state in-memory from migration.
        let dataset = Dataset::open(test_uri).await.unwrap();
        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(indices.len(), 2, "expected two index deltas for vector_idx");
        let unique_uuids: HashSet<_> = indices.iter().map(|meta| meta.uuid).collect();
        assert_eq!(unique_uuids.len(), 2, "expected two unique index UUIDs");

        let sample_batch = dataset
            .scan()
            .limit(Some(1), None)
            .unwrap()
            .project(&["vector"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let q = sample_batch["vector"]
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap()
            .value(0)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .clone();

        // Reset IO stats after migration and sampling.
        dataset.table_state.storage.as_ref().io_stats_incremental();

        // Prewarm should perform IO to load all index deltas into cache.
        dataset.prewarm_index("vector_idx").await.unwrap();
        let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert!(
            stats.read_iops > 0,
            "prewarm should have read from disk, but read_iops was 0"
        );

        // Query should not perform index IO after prewarm of all deltas.
        dataset
            .scan()
            .nearest("vector", &q, 10)
            .unwrap()
            .project(&["_rowid"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert_io_eq!(
            stats,
            read_iops,
            0,
            "query should not perform IO after prewarm"
        );

        // Second prewarm should not need IO (already cached).
        dataset.prewarm_index("vector_idx").await.unwrap();
        let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert_io_eq!(stats, read_iops, 0, "second prewarm should not perform IO");
    }
}
