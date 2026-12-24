// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact physical vector segment descriptors and bounded exact model
//! comparisons for maintenance planning (`optimize`, `consolidate`, and sibling
//! maintenance planners).
//!
//! Planning needs per-segment format, metric, dimension, row/partition counts,
//! build parameters, and exact IVF/quantizer model equality — NOT live
//! `Arc<dyn VectorIndex>` handles or `IVF_RQ` resident column stores. Keeping
//! only compact descriptors in memory bounds planning RSS to O(1) index handles
//! while preserving 100% exact equality and full opener structural validation.

use std::any::TypeId;
use std::ops::Range;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{Array, FixedSizeListArray};
use arrow_schema::{DataType, Field};
use bytes::Bytes;
use lance_core::{Error, Result};
use lance_file::reader::{BufferDescriptor, CachedFileMetadata, FOOTER_LEN, FileReader};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, IndexType,
    MAX_PARTITION_SIZE_FACTOR, MIN_PARTITION_SIZE_PERCENT,
    metrics::NoOpMetricsCollector,
    pb,
    vector::{
        DISTANCE_TYPE_KEY, VectorIndex,
        bq::{
            RQBuildParams, RQRotationType,
            builder::RabitQuantizer,
            storage::{RabitQuantizationMetadata, RabitQueryEstimator},
        },
        flat::index::{FlatBinQuantizer, FlatIndex, FlatMetadata, FlatQuantizer},
        hnsw::{HNSW, builder::HnswBuildParams},
        ivf::{
            IvfBuildParams,
            storage::{IVF_METADATA_KEY, IvfModel},
        },
        pq::{PQBuildParams, ProductQuantizer, storage::ProductQuantizationMetadata},
        quantizer::{Quantization, QuantizationType, Quantizer, QuantizerMetadata},
        sq::{ScalarQuantizer, builder::SQBuildParams, storage::ScalarQuantizationMetadata},
        storage::STORAGE_METADATA_KEY,
        v3::subindex::{IvfSubIndex, SubIndexType},
        vamana::{Vamana, VamanaBuildParams, VamanaMetadata},
    },
};
use lance_io::storage::Path;
use lance_io::{
    scheduler::{FileScheduler, ScanScheduler, SchedulerConfig},
    storage::Storage,
    utils::CachedFileSize,
};
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata as TableIndexMetadata;
use prost::Message;
use uuid::Uuid;

use super::{
    IVFIndex as LegacyIvfIndex, SegmentRebalanceCandidate, SteadyStateRebalance,
    VectorSegmentCompatibility, candidate_is_better, check_legacy_segment_readable,
    index_type_string,
    shape::{IvfHeaderProbe, read_ivf_header_probe},
    shared_quantizer_model,
    v2::{FileMetadataCacheKey, IvfStateEntryBox},
};
use crate::{
    Dataset,
    index::{
        frag_reuse::{self, OpenPurpose, SegmentRemappingPlan},
        loading::{IvfIndexStateCacheKey, LegacyVectorIndexCacheKey, resolve_index_column},
        vector::{
            StageParams, VectorIndexParams, check_vector_identity_domain,
            details::{target_partition_size_from_details, vector_params_from_details},
            utils::get_vector_type,
        },
    },
};

const TIER1_TAIL_READ_BYTES: usize = 64 * 1024;
const MAX_METADATA_PROBE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_QUANTIZER_PROBE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CENTROID_CHUNK_BYTES: u64 = 8 * 1024 * 1024;

#[cfg(test)]
static DESCRIPTOR_FULL_OPENS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static DESCRIPTOR_LIVE_INDICES: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static DESCRIPTOR_MAX_LIVE_INDICES: AtomicUsize = AtomicUsize::new(0);

/// Reset diagnostic counters for bounded descriptor probing.
#[cfg(test)]
pub fn reset_descriptor_probe_stats() {
    DESCRIPTOR_FULL_OPENS.store(0, Ordering::SeqCst);
    DESCRIPTOR_LIVE_INDICES.store(0, Ordering::SeqCst);
    DESCRIPTOR_MAX_LIVE_INDICES.store(0, Ordering::SeqCst);
}

/// Number of Tier-2 full segment opens executed by the descriptor layer.
#[cfg(test)]
pub fn descriptor_full_opens() -> usize {
    DESCRIPTOR_FULL_OPENS.load(Ordering::SeqCst)
}

/// Peak simultaneous live `VectorIndex` handles opened by Tier-2 fallback.
#[cfg(test)]
pub fn descriptor_max_live_indices() -> usize {
    DESCRIPTOR_MAX_LIVE_INDICES.load(Ordering::SeqCst)
}

struct LiveIndexGuard;

impl LiveIndexGuard {
    fn enter() -> Self {
        #[cfg(test)]
        {
            DESCRIPTOR_FULL_OPENS.fetch_add(1, Ordering::SeqCst);
            let live = DESCRIPTOR_LIVE_INDICES.fetch_add(1, Ordering::SeqCst) + 1;
            DESCRIPTOR_MAX_LIVE_INDICES.fetch_max(live, Ordering::SeqCst);
        }
        Self
    }
}

impl Drop for LiveIndexGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        DESCRIPTOR_LIVE_INDICES.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone)]
pub enum VectorStorageFormat {
    LegacyV1,
    V2 {
        sub_index: SubIndexType,
        quantization: QuantizationType,
    },
    Other(TypeId),
}

impl PartialEq for VectorStorageFormat {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::LegacyV1, Self::LegacyV1) => true,
            (
                Self::V2 {
                    sub_index: l_sub,
                    quantization: l_q,
                },
                Self::V2 {
                    sub_index: r_sub,
                    quantization: r_q,
                },
            ) => std::mem::discriminant(l_sub) == std::mem::discriminant(r_sub) && l_q == r_q,
            (Self::Other(l), Self::Other(r)) => l == r,
            _ => false,
        }
    }
}

impl Eq for VectorStorageFormat {}

#[derive(Debug, Clone)]
pub struct FileRangeLocator {
    pub(crate) path: Path,
    pub(crate) range: Range<u64>,
    pub(crate) known_file_size: Option<u64>,
    pub(crate) base_id: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum QuantizerBufferSource {
    GlobalBuffer(FileRangeLocator),
    /// Descriptor came from Tier-0 state cache or a legacy inline-schema PQ
    /// codebook (`pq_in_schema`) without retaining the payload in memory;
    /// re-read on demand from resident RAM state or `auxiliary.idx`.
    DeferredFromAux,
}

#[derive(Debug, Clone)]
pub enum NormalizedQuantizerSummary {
    Flat {
        dim: usize,
    },
    FlatBin {
        dim: usize,
    },
    Scalar(ScalarQuantizationMetadata),
    Product {
        num_sub_vectors: usize,
        num_bits: u32,
        dimension: usize,
        /// Matches `ProductQuantizer::from_metadata` (`Cosine -> L2`).
        distance_type: DistanceType,
        codebook_source: QuantizerBufferSource,
    },
    Rabit {
        rotation_type: RQRotationType,
        /// Effective `code_dim` after `parse_buffer` legacy Matrix backfill.
        code_dim: u32,
        num_bits: u8,
        query_estimator: RabitQueryEstimator,
        fast_rotation_signs: Option<Vec<u8>>,
        has_rotate_mat: bool,
        rotate_mat_source: Option<QuantizerBufferSource>,
    },
}

impl NormalizedQuantizerSummary {
    fn quantizer_dim(&self) -> usize {
        match self {
            Self::Flat { dim } | Self::FlatBin { dim } => *dim,
            Self::Scalar(meta) => meta.dim,
            Self::Product { dimension, .. } => *dimension,
            Self::Rabit { code_dim, .. } => *code_dim as usize,
        }
    }

    #[cfg(test)]
    fn estimated_heap_bytes(&self) -> usize {
        match self {
            Self::Flat { .. } | Self::FlatBin { .. } | Self::Scalar(_) => 0,
            Self::Product {
                codebook_source, ..
            } => match codebook_source {
                QuantizerBufferSource::GlobalBuffer(loc) => loc.path.as_ref().len(),
                QuantizerBufferSource::DeferredFromAux => 0,
            },
            Self::Rabit {
                fast_rotation_signs,
                rotate_mat_source,
                ..
            } => {
                fast_rotation_signs
                    .as_ref()
                    .map(|v| v.capacity())
                    .unwrap_or(0)
                    + match rotate_mat_source {
                        Some(QuantizerBufferSource::GlobalBuffer(loc)) => loc.path.as_ref().len(),
                        _ => 0,
                    }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct StateCacheLocator {
    pub(crate) uuid: Uuid,
    pub(crate) store_prefix: String,
    pub(crate) index_file: String,
    pub(crate) index_name: String,
}

#[derive(Debug, Clone)]
pub struct SegmentFileContext {
    pub(crate) column: String,
    pub(crate) metadata: TableIndexMetadata,
    pub(crate) index_path: Path,
    pub(crate) aux_path: Path,
    pub(crate) index_known_size: Option<u64>,
    pub(crate) aux_known_size: Option<u64>,
}

/// Compact physical metadata for one vector index segment.
///
/// Retains NO live `VectorIndex`, `FileReader`, `ResidentColumnStore`,
/// centroids tensor, PQ codebook, or RQ rotation matrix.
#[derive(Debug, Clone)]
pub struct PhysicalVectorSegmentDescriptor {
    pub(crate) storage_format: VectorStorageFormat,
    pub(crate) metric_type: DistanceType,
    pub(crate) sub_index_type: SubIndexType,
    pub(crate) quantization_type: QuantizationType,
    pub(crate) num_partitions: usize,
    pub(crate) ivf_dimension: usize,
    pub(crate) effective_dimension: usize,
    pub(crate) num_rows: u64,
    pub(crate) partition_lengths: Vec<u32>,
    pub(crate) has_centroids: bool,
    pub(crate) centroid_value_type: Option<DataType>,
    pub(crate) centroids_locator: Option<FileRangeLocator>,
    pub(crate) quantizer_summary: NormalizedQuantizerSummary,
    pub(crate) hnsw_params: Option<HnswBuildParams>,
    vamana_params: Option<VamanaBuildParams>,
    pub(crate) legacy_unreadable_error: Option<String>,
    pub(crate) state_cache_locator: Option<StateCacheLocator>,
    pub(crate) file_context: SegmentFileContext,
    pub(crate) force_tier2_compare: bool,
}

impl PhysicalVectorSegmentDescriptor {
    pub(crate) fn is_legacy(&self) -> bool {
        matches!(self.storage_format, VectorStorageFormat::LegacyV1)
    }

    pub(crate) fn partition_size(&self, partition_id: usize) -> usize {
        self.partition_lengths
            .get(partition_id)
            .copied()
            .unwrap_or(0) as usize
    }

    pub(crate) fn index_type(&self) -> IndexType {
        match (self.sub_index_type, self.quantization_type) {
            (SubIndexType::Flat, QuantizationType::Flat | QuantizationType::FlatBin) => {
                IndexType::IvfFlat
            }
            (SubIndexType::Flat, QuantizationType::Product) => IndexType::IvfPq,
            (SubIndexType::Flat, QuantizationType::Scalar) => IndexType::IvfSq,
            (SubIndexType::Flat, QuantizationType::Rabit) => IndexType::IvfRq,
            (SubIndexType::Hnsw, QuantizationType::Flat | QuantizationType::FlatBin) => {
                IndexType::IvfHnswFlat
            }
            (SubIndexType::Hnsw, QuantizationType::Product) => IndexType::IvfHnswPq,
            (SubIndexType::Hnsw, QuantizationType::Scalar) => IndexType::IvfHnswSq,
            (SubIndexType::Hnsw, QuantizationType::Rabit) => IndexType::IvfHnswRq,
            (SubIndexType::Vamana, q) => super::super::vamana::index_type(q),
        }
    }

    pub(crate) fn check_legacy_readable(&self) -> Result<()> {
        if let Some(msg) = &self.legacy_unreadable_error {
            return Err(Error::not_supported(msg.clone()));
        }
        Ok(())
    }

    /// Approximate heap memory retained by this descriptor (for OOM evidence
    /// reporting; scales with `partition_lengths.len() * 4` bytes).
    #[cfg(test)]
    pub(crate) fn estimated_heap_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.partition_lengths.capacity() * std::mem::size_of::<u32>()
            + self.quantizer_summary.estimated_heap_bytes()
            + self.file_context.column.capacity()
            + self.file_context.index_path.as_ref().len()
            + self.file_context.aux_path.as_ref().len()
            + self
                .state_cache_locator
                .as_ref()
                .map(|s| {
                    s.store_prefix.capacity() + s.index_file.capacity() + s.index_name.capacity()
                })
                .unwrap_or(0)
            + self
                .legacy_unreadable_error
                .as_ref()
                .map(|s| s.capacity())
                .unwrap_or(0)
    }
}

fn vamana_params_from_metadata(
    kind: SubIndexType,
    entries: &[String],
) -> Result<Option<VamanaBuildParams>> {
    if !matches!(kind, SubIndexType::Vamana) {
        return Ok(None);
    }
    entries
        .iter()
        .find(|raw| !raw.is_empty())
        .map(|raw| Ok(serde_json::from_str::<VamanaMetadata>(raw)?.params))
        .transpose()
}

fn hnsw_params_from_sub_index_metadata(sub_index_metadata: &[String]) -> HnswBuildParams {
    let default_params = HnswBuildParams {
        max_level: 4,
        m: 20,
        ef_construction: 100,
        prefetch_distance: None,
    };
    let Some(raw) = sub_index_metadata.iter().find(|m| !m.is_empty()) else {
        return default_params;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
        return default_params;
    };
    let Some(params) = value.get("params") else {
        return default_params;
    };
    let max_level = params
        .get("max_level")
        .and_then(|v| v.as_u64())
        .map(|v| v as u16)
        .unwrap_or(4);
    let m = params
        .get("m")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(20);
    let ef_construction = params
        .get("ef_construction")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(100);
    let prefetch_distance = params
        .get("prefetch_distance")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    HnswBuildParams {
        max_level,
        m,
        ef_construction,
        prefetch_distance,
    }
}

fn normalized_quantizer_summary_from_quantizer(
    quantizer: &Quantizer,
    buffer_source: Option<QuantizerBufferSource>,
) -> NormalizedQuantizerSummary {
    match quantizer {
        Quantizer::Flat(q) => NormalizedQuantizerSummary::Flat {
            dim: q.metadata(None).dim,
        },
        Quantizer::FlatBin(q) => NormalizedQuantizerSummary::FlatBin {
            dim: q.metadata(None).dim,
        },
        Quantizer::Scalar(q) => NormalizedQuantizerSummary::Scalar(q.metadata(None)),
        Quantizer::Product(q) => NormalizedQuantizerSummary::Product {
            num_sub_vectors: q.num_sub_vectors,
            num_bits: q.num_bits,
            dimension: q.dimension,
            distance_type: q.distance_type,
            codebook_source: buffer_source.unwrap_or(QuantizerBufferSource::DeferredFromAux),
        },
        Quantizer::Rabit(q) => {
            let meta = q.metadata(None);
            let has_rotate_mat = meta.rotate_mat.is_some();
            NormalizedQuantizerSummary::Rabit {
                rotation_type: meta.rotation_type,
                code_dim: meta.rotated_dim() as u32,
                num_bits: meta.num_bits,
                query_estimator: meta.query_estimator,
                fast_rotation_signs: meta.fast_rotation_signs,
                has_rotate_mat,
                rotate_mat_source: if has_rotate_mat {
                    Some(buffer_source.unwrap_or(QuantizerBufferSource::DeferredFromAux))
                } else {
                    None
                },
            }
        }
    }
}

fn parse_v2_index_types(
    index_type: &str,
    element_type: &DataType,
    field_type: &DataType,
) -> Result<(SubIndexType, QuantizationType)> {
    match index_type {
        "IVF_FLAT" => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                Ok((SubIndexType::Flat, QuantizationType::Flat))
            }
            DataType::UInt8 => Ok((SubIndexType::Flat, QuantizationType::FlatBin)),
            _ => Err(Error::index(format!(
                "the field type {} is not supported for FLAT index",
                field_type
            ))),
        },
        "IVF_PQ" => Ok((SubIndexType::Flat, QuantizationType::Product)),
        "IVF_SQ" => Ok((SubIndexType::Flat, QuantizationType::Scalar)),
        "IVF_RQ" => Ok((SubIndexType::Flat, QuantizationType::Rabit)),
        "IVF_HNSW_FLAT" => match element_type {
            DataType::UInt8 => Ok((SubIndexType::Hnsw, QuantizationType::FlatBin)),
            _ => Ok((SubIndexType::Hnsw, QuantizationType::Flat)),
        },
        "IVF_HNSW_PQ" => Ok((SubIndexType::Hnsw, QuantizationType::Product)),
        "IVF_HNSW_SQ" => Ok((SubIndexType::Hnsw, QuantizationType::Scalar)),
        "IVF_HNSW_RQ" => Ok((SubIndexType::Hnsw, QuantizationType::Rabit)),
        "IVF_VAMANA_FLAT" => Ok((SubIndexType::Vamana, QuantizationType::Flat)),
        "IVF_VAMANA_SQ" => Ok((SubIndexType::Vamana, QuantizationType::Scalar)),
        "IVF_VAMANA_PQ" => Ok((SubIndexType::Vamana, QuantizationType::Product)),
        other => Err(Error::index(format!("Unsupported index type: {}", other))),
    }
}

async fn peek_state_resident(
    dataset: &Dataset,
    locator: &StateCacheLocator,
) -> Option<Arc<IvfStateEntryBox>> {
    let owner = lance_core::cache::CacheEntryOwner {
        collection: dataset.index_cache.index_collection(&locator.index_name),
        segment: lance_core::cache::InternalCacheKey::from_bytes(*locator.uuid.as_bytes()),
        version: dataset.version_id(),
    };
    let state_cache = dataset.index_cache.with_index_owner(owner);
    let state_key = state_cache.prepare_key(IvfIndexStateCacheKey::new(
        &locator.uuid,
        &locator.store_prefix,
        &locator.index_file,
    ));
    state_cache.get_resident_with_key(&state_key).await
}

async fn peek_file_metadata_without_promotion(
    dataset: &Dataset,
    path: &Path,
) -> Option<Arc<CachedFileMetadata>> {
    dataset
        .table_state
        .metadata_cache
        .with_key_prefix(path.as_ref())
        .get_without_promotion_with_key(&FileMetadataCacheKey)
        .await
}

async fn open_bounded_scheduler_file(
    scheduler: &Arc<ScanScheduler>,
    path: &Path,
    known_size: Option<u64>,
) -> Result<FileScheduler> {
    let cached_size = known_size
        .map(CachedFileSize::new)
        .unwrap_or_else(CachedFileSize::unknown);
    let file_scheduler = scheduler.open_file(path, &cached_size).await?;
    let read_size = match known_size {
        Some(size) if size >= FOOTER_LEN as u64 => {
            (size as usize).clamp(FOOTER_LEN, TIER1_TAIL_READ_BYTES)
        }
        None => TIER1_TAIL_READ_BYTES,
        Some(_) => FOOTER_LEN,
    };
    file_scheduler.with_metadata_read_size(read_size)
}

async fn read_global_buffer_bounded(
    meta: &CachedFileMetadata,
    file: &FileScheduler,
    pos: usize,
) -> Result<(BufferDescriptor, Bytes)> {
    let desc = meta
        .file_buffers
        .get(pos)
        .copied()
        .ok_or_else(|| Error::index(format!("Invalid global buffer index {pos}")))?;
    if let Some(retained) = meta.retained_global_buffers.get(&(pos as u32)) {
        return Ok((desc, retained.clone()));
    }
    let end = desc
        .position
        .checked_add(desc.size)
        .ok_or_else(|| Error::index("Global buffer range overflow"))?;
    let bytes = file.submit_single(desc.position..end, 0).await?;
    Ok((desc, bytes))
}

fn descriptor_from_loaded_index(
    index: &dyn VectorIndex,
    file_context: SegmentFileContext,
    state_cache_locator: Option<StateCacheLocator>,
    force_tier2_compare: bool,
) -> Result<PhysicalVectorSegmentDescriptor> {
    let is_legacy = index.as_any().is::<LegacyIvfIndex>();
    let (sub_index_type, quantization_type) = index.sub_index_type();
    let storage_format = if is_legacy {
        VectorStorageFormat::LegacyV1
    } else if matches!(
        index.as_any().type_id(),
        id if id == TypeId::of::<super::v2::IVFIndex<FlatIndex, FlatQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<FlatIndex, FlatBinQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<FlatIndex, ProductQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<FlatIndex, ScalarQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<FlatIndex, RabitQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<HNSW, FlatQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<HNSW, FlatBinQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<HNSW, ProductQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<HNSW, ScalarQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<HNSW, RabitQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<Vamana, FlatQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<Vamana, ScalarQuantizer>>()
            || id == TypeId::of::<super::v2::IVFIndex<Vamana, ProductQuantizer>>()
    ) {
        VectorStorageFormat::V2 {
            sub_index: sub_index_type,
            quantization: quantization_type,
        }
    } else {
        VectorStorageFormat::Other(index.as_any().type_id())
    };

    let ivf = index.ivf_model();
    let num_partitions = ivf.num_partitions();
    let ivf_dimension = ivf.dimension();
    let (has_centroids, centroid_value_type) = match ivf.centroids_array() {
        Some(c) => (true, Some(c.value_type())),
        None => (false, None),
    };
    let quantizer = index.quantizer();
    let quantizer_summary = normalized_quantizer_summary_from_quantizer(&quantizer, None);
    let effective_dimension = if ivf_dimension != 0 {
        ivf_dimension
    } else {
        quantizer_summary.quantizer_dim()
    };
    let partition_lengths = (0..num_partitions)
        .map(|part_id| index.partition_size(part_id) as u32)
        .collect();
    let hnsw_params = matches!(sub_index_type, SubIndexType::Hnsw)
        .then(|| crate::index::vector::derive_hnsw_params(index));
    let legacy_unreadable_error = match check_legacy_segment_readable(index) {
        Ok(()) => None,
        Err(Error::NotSupported { source, .. }) => Some(source.to_string()),
        Err(err) => return Err(err),
    };

    Ok(PhysicalVectorSegmentDescriptor {
        storage_format,
        metric_type: index.metric_type(),
        sub_index_type,
        quantization_type,
        num_partitions,
        ivf_dimension,
        effective_dimension,
        num_rows: index.num_rows(),
        partition_lengths,
        has_centroids,
        centroid_value_type,
        centroids_locator: None,
        quantizer_summary,
        hnsw_params,
        vamana_params: matches!(sub_index_type, SubIndexType::Vamana)
            .then(|| super::super::vamana::derive_params(index))
            .transpose()?,
        legacy_unreadable_error,
        state_cache_locator,
        file_context,
        force_tier2_compare: force_tier2_compare || is_legacy,
    })
}

#[allow(clippy::too_many_arguments)]
async fn validate_and_extract_quantizer(
    quantization_type: QuantizationType,
    sub_index_type: SubIndexType,
    aux_meta: &CachedFileMetadata,
    aux_file_scheduler: &FileScheduler,
    aux_path: &Path,
    aux_known_size: Option<u64>,
    base_id: Option<u32>,
    aux_distance_type: DistanceType,
    ivf_probe: &IvfHeaderProbe,
    aux_ivf_buf_size: u64,
) -> Result<Option<NormalizedQuantizerSummary>> {
    let mut metadata_strs: Vec<String> = serde_json::from_str(
        aux_meta
            .file_schema
            .metadata
            .get(STORAGE_METADATA_KEY)
            .ok_or_else(|| Error::index(format!("{} not found", STORAGE_METADATA_KEY)))?
            .as_str(),
    )?;
    let metadata_str = metadata_strs
        .pop()
        .ok_or_else(|| Error::index("metadata is empty".to_string()))?;

    let read_optional_quant_buf = |buf_pos: Option<usize>| async move {
        let Some(pos) = buf_pos else {
            return Ok::<_, Error>(Some(None));
        };
        let desc = aux_meta
            .file_buffers
            .get(pos)
            .copied()
            .ok_or_else(|| Error::index(format!("Invalid quantizer buffer index {pos}")))?;
        if aux_ivf_buf_size.saturating_add(desc.size) > MAX_QUANTIZER_PROBE_BYTES {
            return Ok(None);
        }
        let (desc, bytes) = read_global_buffer_bounded(aux_meta, aux_file_scheduler, pos).await?;
        let end = desc
            .position
            .checked_add(desc.size)
            .ok_or_else(|| Error::index("Quantizer buffer range overflow"))?;
        let locator = FileRangeLocator {
            path: aux_path.clone(),
            range: desc.position..end,
            known_file_size: aux_known_size,
            base_id,
        };
        Ok(Some(Some((locator, bytes))))
    };

    match quantization_type {
        QuantizationType::Flat => {
            let meta: FlatMetadata = serde_json::from_str(&metadata_str)?;
            let quantizer = FlatQuantizer::from_metadata(&meta, aux_distance_type)?;
            Ok(Some(normalized_quantizer_summary_from_quantizer(
                &quantizer, None,
            )))
        }
        QuantizationType::FlatBin => {
            let meta: FlatMetadata = serde_json::from_str(&metadata_str)?;
            let quantizer = FlatBinQuantizer::from_metadata(&meta, aux_distance_type)?;
            Ok(Some(normalized_quantizer_summary_from_quantizer(
                &quantizer, None,
            )))
        }
        QuantizationType::Scalar => {
            let meta: ScalarQuantizationMetadata = serde_json::from_str(&metadata_str)?;
            let quantizer = ScalarQuantizer::from_metadata(&meta, aux_distance_type)?;
            Ok(Some(normalized_quantizer_summary_from_quantizer(
                &quantizer, None,
            )))
        }
        QuantizationType::Product => {
            let mut meta: ProductQuantizationMetadata = serde_json::from_str(&metadata_str)?;
            let Some(maybe_buf) =
                read_optional_quant_buf(meta.buffer_index().map(|p| p as usize)).await?
            else {
                return Ok(None);
            };
            let source = match maybe_buf {
                Some((locator, bytes)) => {
                    meta.parse_buffer(bytes)?;
                    QuantizerBufferSource::GlobalBuffer(locator)
                }
                // Do not retain legacy `pq_in_schema` inline codebook bytes in
                // the descriptor; re-read from `auxiliary.idx` only if compared.
                None => QuantizerBufferSource::DeferredFromAux,
            };
            let quantizer = ProductQuantizer::from_metadata(&meta, aux_distance_type)?;
            // Immediately drop `meta` and `quantizer` (and decoded codebook).
            let summary = normalized_quantizer_summary_from_quantizer(&quantizer, Some(source));
            Ok(Some(summary))
        }
        QuantizationType::Rabit => {
            let mut meta: RabitQuantizationMetadata = serde_json::from_str(&metadata_str)?;
            let Some(maybe_buf) =
                read_optional_quant_buf(meta.buffer_index().map(|p| p as usize)).await?
            else {
                return Ok(None);
            };
            let source = match maybe_buf {
                Some((locator, bytes)) => {
                    meta.parse_buffer(bytes)?;
                    Some(QuantizerBufferSource::GlobalBuffer(locator))
                }
                None => None,
            };
            let quantizer = RabitQuantizer::from_metadata(&meta, aux_distance_type)?;
            // Preserve `IVFIndex::build_rq_search_cache` validation (`v2.rs:2097-2117`)
            // without reading any centroid payload bytes.
            if matches!(sub_index_type, SubIndexType::Flat)
                && let Quantizer::Rabit(rq) = &quantizer
                && rq.metadata_ref().query_estimator == RabitQueryEstimator::RawQuery
            {
                if !ivf_probe.has_centroids {
                    return Err(Error::index("IVF_RQ raw-query search requires centroids"));
                }
                let centroid_dtype = ivf_probe
                    .centroid_value_type
                    .clone()
                    .ok_or_else(|| Error::index("IVF_RQ raw-query search requires centroids"))?;
                let empty_centroids = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", centroid_dtype.clone(), true)),
                    ivf_probe.dimension as i32,
                    arrow_array::new_empty_array(&centroid_dtype),
                    None,
                )?;
                rq.validate_centroid_rotation(&empty_centroids)?;
            }
            let summary = normalized_quantizer_summary_from_quantizer(&quantizer, source);
            Ok(Some(summary))
        }
    }
}

/// Probe a compact physical descriptor for a single vector segment without
/// retaining a live `VectorIndex`, loading `IVF_RQ` resident columns, or
/// admitting/promoting cache entries in RAM.
///
/// Three-tier strategy:
/// - **Tier-0**: Resident-only cache peek (`get_resident_with_key`) on
///   `IvfIndexStateCacheKey` (and `LegacyVectorIndexCacheKey`), plus physical
///   scheduler-open validation & `FileMetadataCacheKey` peek for `index.idx`
///   and `auxiliary.idx` (zero persistent disk state deserialization, zero RAM
///   admission/promotion).
/// - **Tier-1**: Bounded header + structural validation (`64 KiB` tail, `8 MiB`
///   metadata cap, `16 MiB` aux-IVF + quantizer cap, zero centroid reads, zero
///   full open).
/// - **Tier-2**: Single-segment cache-isolated fallback (`max_live <= 1`,
///   `disable_resident_columns = true`, `validate_quantizer_at_open = true`),
///   dropped immediately after extracting the descriptor.
pub async fn probe_vector_segment_descriptor(
    dataset: &Dataset,
    column: &str,
    index_meta: &TableIndexMetadata,
    staged: Option<&SegmentRemappingPlan>,
    purpose: OpenPurpose,
) -> Result<PhysicalVectorSegmentDescriptor> {
    if !index_meta.local_fragment_aliases.is_empty() {
        return Err(Error::not_supported(format!(
            "Vector segment {} stores provisional fragment ids",
            index_meta.uuid
        )));
    }

    // Preserve FRI maintenance/query validation without admitting into `index_cache`.
    let resolved = dataset
        .index_cache
        .without_admission(frag_reuse::open_row_id_remapping_with_plan(
            dataset,
            index_meta,
            staged,
            purpose,
            &NoOpMetricsCollector,
        ))
        .await?;
    let frag_reuse_uuid = frag_reuse::fri_cache_id(&resolved).copied();

    let storage = dataset.storage_for_index(index_meta).await?;
    let index_dir = dataset.indice_files_dir(index_meta)?;
    let uuid = &index_meta.uuid;
    let index_path = index_dir
        .clone()
        .join(uuid.to_string())
        .join(INDEX_FILE_NAME);
    let aux_path = index_dir
        .clone()
        .join(uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);

    let file_sizes = index_meta.file_size_map();
    let file_metadata_sizes = index_meta.file_metadata_size_map();
    let index_known_size = file_sizes.get(INDEX_FILE_NAME).copied();
    let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();

    let state_cache_locator = StateCacheLocator {
        uuid: *uuid,
        store_prefix: storage.store_prefix.clone(),
        index_file: index_path.as_ref().to_string(),
        index_name: index_meta.name.clone(),
    };
    let mut file_context = SegmentFileContext {
        column: column.to_string(),
        metadata: index_meta.clone(),
        index_path: index_path.clone(),
        aux_path: aux_path.clone(),
        index_known_size,
        aux_known_size,
    };

    // --- Tier-0: Resident-only cache peek (zero disk decode / zero RAM admission) ---
    // Only reuse RAM-resident `IvfIndexState` entries (`get_resident_with_key`).
    // Persistent-only disk entries cannot be size-bounded before decoding (e.g.,
    // small centroids in `index.idx` paired with a 64 MiB 4096-d Matrix-rotation
    // IVF_RQ buffer in `auxiliary.idx`), so persistent-only states fall through
    // to bounded Tier-1 file probing.
    if let Some(entry) = peek_state_resident(dataset, &state_cache_locator).await {
        let state = entry.state.as_ref();
        // Match `reconstruct_typed` (`v2.rs:5998-6010`): prefer the resident
        // state's recorded file sizes so released v3.0.0 segments lacking
        // `IndexMetadata.files` still open schedulers with zero S3 HEAD calls.
        let state_index_size = Some(state.index_file_size())
            .filter(|&sz| sz > 0)
            .or(index_known_size);
        let state_aux_size = Some(state.aux_file_size())
            .filter(|&sz| sz > 0)
            .or(aux_known_size);
        file_context.index_known_size = state_index_size;
        file_context.aux_known_size = state_aux_size;

        // Preserve exact `open_reader_cached` (`v2.rs:1673-1675`) physical
        // openability semantics in original `reconstruct_typed` order
        // (`index.idx` first, then `auxiliary.idx`): always open the file
        // scheduler even on a `FileMetadataCacheKey` hit (reaching `File::open`
        // for local files > 4 KiB while staying zero-I/O for known-size object
        // store handles), without admitting or promoting into RAM caches.
        let scheduler =
            ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
        let index_file =
            open_bounded_scheduler_file(&scheduler, &index_path, state_index_size).await?;
        if peek_file_metadata_without_promotion(dataset, &index_path)
            .await
            .is_none()
        {
            let _ = FileReader::read_all_metadata(&index_file).await?;
        }
        let aux_file = open_bounded_scheduler_file(&scheduler, &aux_path, state_aux_size).await?;
        let aux_meta = match peek_file_metadata_without_promotion(dataset, &aux_path).await {
            Some(meta) => meta,
            None => Arc::new(FileReader::read_all_metadata(&aux_file).await?),
        };
        check_vector_identity_domain(&aux_meta.file_schema, index_meta)?;
        let quantizer = state.quantizer_from_state()?;
        let quantizer_summary = normalized_quantizer_summary_from_quantizer(&quantizer, None);
        let ivf = state.ivf();
        let num_partitions = ivf.num_partitions();
        let ivf_dimension = ivf.dimension();
        let (has_centroids, centroid_value_type) = match ivf.centroids_array() {
            Some(c) => (true, Some(c.value_type())),
            None => (false, None),
        };
        let effective_dimension = if ivf_dimension != 0 {
            ivf_dimension
        } else {
            quantizer_summary.quantizer_dim()
        };
        let sub_index_type = state.sub_index_type();
        let quantization_type = state.quantization_type();
        let hnsw_params = matches!(sub_index_type, SubIndexType::Hnsw)
            .then(|| hnsw_params_from_sub_index_metadata(state.sub_index_metadata()));
        let descriptor = PhysicalVectorSegmentDescriptor {
            storage_format: VectorStorageFormat::V2 {
                sub_index: sub_index_type,
                quantization: quantization_type,
            },
            metric_type: state.distance_type(),
            sub_index_type,
            quantization_type,
            num_partitions,
            ivf_dimension,
            effective_dimension,
            num_rows: aux_meta.num_rows,
            partition_lengths: state.aux_ivf().lengths.clone(),
            has_centroids,
            centroid_value_type,
            centroids_locator: None,
            quantizer_summary,
            hnsw_params,
            vamana_params: vamana_params_from_metadata(sub_index_type, state.sub_index_metadata())?,
            legacy_unreadable_error: None,
            state_cache_locator: Some(state_cache_locator),
            file_context,
            force_tier2_compare: false,
        };
        // Drop temporary `entry`, `aux_meta`, and `quantizer` immediately.
        drop(quantizer);
        drop(aux_meta);
        drop(entry);
        return Ok(descriptor);
    }

    let legacy_key = LegacyVectorIndexCacheKey::new(uuid, frag_reuse_uuid.as_ref());
    if let Some(cached_legacy) = dataset.index_cache.get_resident_with_key(&legacy_key).await {
        let desc =
            descriptor_from_loaded_index(cached_legacy.0.as_ref(), file_context, None, true)?;
        drop(cached_legacy);
        return Ok(desc);
    }

    // --- Tier-1: Bounded v2 header + structural validation (zero full open) ---
    let metadata_hint_oversize = file_metadata_sizes
        .get(INDEX_FILE_NAME)
        .is_some_and(|&sz| sz > MAX_METADATA_PROBE_BYTES)
        || file_metadata_sizes
            .get(INDEX_AUXILIARY_FILE_NAME)
            .is_some_and(|&sz| sz > MAX_METADATA_PROBE_BYTES);

    let index_too_short_for_v2 = index_known_size.is_some_and(|s| s < FOOTER_LEN as u64);

    if !metadata_hint_oversize
        && !index_too_short_for_v2
        && let Some(descriptor) = try_probe_tier1_v2(
            dataset,
            &storage,
            column,
            index_meta,
            &index_path,
            &aux_path,
            index_known_size,
            aux_known_size,
            state_cache_locator.clone(),
            file_context.clone(),
        )
        .await?
    {
        return Ok(descriptor);
    }

    // --- Tier-2: Single-segment cache-isolated fallback (`max_live <= 1`) ---
    let _guard = LiveIndexGuard::enter();
    let index = dataset
        .open_vector_index_from_metadata_for_inspection(column, index_meta, staged, purpose)
        .await?;
    let descriptor = descriptor_from_loaded_index(
        index.as_ref(),
        file_context,
        Some(state_cache_locator),
        true,
    )?;
    drop(index);
    Ok(descriptor)
}

#[allow(clippy::too_many_arguments)]
async fn try_probe_tier1_v2(
    dataset: &Dataset,
    storage: &Arc<Storage>,
    column: &str,
    index_meta: &TableIndexMetadata,
    index_path: &Path,
    aux_path: &Path,
    index_known_size: Option<u64>,
    aux_known_size: Option<u64>,
    state_cache_locator: StateCacheLocator,
    file_context: SegmentFileContext,
) -> Result<Option<PhysicalVectorSegmentDescriptor>> {
    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(storage));
    let index_file_scheduler =
        open_bounded_scheduler_file(&scheduler, index_path, index_known_size).await?;

    let index_file_meta = match peek_file_metadata_without_promotion(dataset, index_path).await {
        Some(meta) => meta,
        None => match FileReader::read_all_metadata(&index_file_scheduler).await {
            Ok(meta) => Arc::new(meta),
            // Legacy v0.0/v0.1/v0.2 files (including `< 40 B` v0.1 files that
            // surface as `CorruptFile` in the v2 footer reader) fall back to
            // Tier-2 for exact legacy dispatch.
            Err(Error::VersionConflict {
                major_version: 0,
                minor_version: 0..=2,
                ..
            })
            | Err(Error::CorruptFile { .. }) => return Ok(None),
            Err(err) => return Err(err),
        },
    };

    let raw_index_metadata = index_file_meta
        .file_schema
        .metadata
        .get(INDEX_METADATA_SCHEMA_KEY)
        .ok_or_else(|| Error::index("Index Metadata not found".to_owned()))?;
    let file_index_meta: lance_index::IndexMetadata = serde_json::from_str(raw_index_metadata)?;

    let (field_path, field) = resolve_index_column(dataset.schema(), index_meta, column)?;
    let (_, element_type) = get_vector_type(dataset.schema(), &field_path)?;
    let (sub_index_type, quantization_type) = parse_v2_index_types(
        file_index_meta.index_type.as_str(),
        &element_type,
        &field.data_type(),
    )?;
    let distance_type = DistanceType::try_from(file_index_meta.distance_type.as_str())?;

    // Validate sub-index metadata JSON and HNSW column projection (`v2.rs:2013-2023`).
    let sub_index_meta_key = match sub_index_type {
        SubIndexType::Flat => FlatIndex::metadata_key(),
        SubIndexType::Hnsw => HNSW::metadata_key(),
        SubIndexType::Vamana => Vamana::metadata_key(),
    };
    let sub_index_metadata_raw = index_file_meta
        .file_schema
        .metadata
        .get(sub_index_meta_key)
        .ok_or_else(|| Error::index(format!("{} not found", sub_index_meta_key)))?;
    let sub_index_metadata: Vec<String> = serde_json::from_str(sub_index_metadata_raw)?;
    let hnsw_params = match sub_index_type {
        SubIndexType::Vamana => None,
        SubIndexType::Hnsw => {
            if let Some(cols) = HNSW::read_columns() {
                lance_file::versions::reader_projection_from_column_names(
                    index_file_meta.version,
                    &index_file_meta.file_schema,
                    cols,
                )?;
            }
            Some(hnsw_params_from_sub_index_metadata(&sub_index_metadata))
        }
        SubIndexType::Flat => {
            if let Some(cols) = FlatIndex::read_columns() {
                lance_file::versions::reader_projection_from_column_names(
                    index_file_meta.version,
                    &index_file_meta.file_schema,
                    cols,
                )?;
            }
            None
        }
    };

    // Probe IVF header without reading `centroids_tensor.data`.
    let ivf_pos: usize = index_file_meta
        .file_schema
        .metadata
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{} not found", IVF_METADATA_KEY)))?
        .parse()
        .map_err(|e| Error::index(format!("Failed to decode IVF position: {}", e)))?;
    let ivf_buf = index_file_meta
        .file_buffers
        .get(ivf_pos)
        .copied()
        .ok_or_else(|| Error::index(format!("Invalid {IVF_METADATA_KEY} buffer reference")))?;
    let Some(ivf_probe) =
        read_ivf_header_probe(&index_file_scheduler, &ivf_buf, MAX_METADATA_PROBE_BYTES).await?
    else {
        return Ok(None);
    };

    // Now open and validate `auxiliary.idx` header + `aux_ivf` + quantizer.
    let aux_file_scheduler =
        open_bounded_scheduler_file(&scheduler, aux_path, aux_known_size).await?;
    let aux_file_meta = match peek_file_metadata_without_promotion(dataset, aux_path).await {
        Some(meta) => meta,
        None => Arc::new(FileReader::read_all_metadata(&aux_file_scheduler).await?),
    };
    check_vector_identity_domain(&aux_file_meta.file_schema, index_meta)?;

    let aux_distance_type = DistanceType::try_from(
        aux_file_meta
            .file_schema
            .metadata
            .get(DISTANCE_TYPE_KEY)
            .ok_or_else(|| Error::index(format!("{} not found", DISTANCE_TYPE_KEY)))?
            .as_str(),
    )?;
    let aux_ivf_pos: usize = aux_file_meta
        .file_schema
        .metadata
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{} not found", IVF_METADATA_KEY)))?
        .parse()
        .map_err(|e| Error::index(format!("Failed to decode IVF metadata: {}", e)))?;
    let aux_ivf_buf_desc = aux_file_meta
        .file_buffers
        .get(aux_ivf_pos)
        .copied()
        .ok_or_else(|| Error::index(format!("Invalid {IVF_METADATA_KEY} buffer reference")))?;
    if aux_ivf_buf_desc.size > MAX_QUANTIZER_PROBE_BYTES {
        return Ok(None);
    }
    let (_, aux_ivf_bytes) =
        read_global_buffer_bounded(&aux_file_meta, &aux_file_scheduler, aux_ivf_pos).await?;
    let aux_ivf = IvfModel::try_from(pb::Ivf::decode(aux_ivf_bytes)?)?;

    let Some(quantizer_summary) = validate_and_extract_quantizer(
        quantization_type,
        sub_index_type,
        &aux_file_meta,
        &aux_file_scheduler,
        aux_path,
        aux_known_size,
        index_meta.base_id,
        aux_distance_type,
        &ivf_probe,
        aux_ivf_buf_desc.size,
    )
    .await?
    else {
        return Ok(None);
    };

    let effective_dimension = if ivf_probe.dimension != 0 {
        ivf_probe.dimension
    } else {
        quantizer_summary.quantizer_dim()
    };
    let centroids_locator = ivf_probe
        .centroids_data_range
        .map(|range| FileRangeLocator {
            path: index_path.clone(),
            range,
            known_file_size: index_known_size,
            base_id: index_meta.base_id,
        });

    Ok(Some(PhysicalVectorSegmentDescriptor {
        storage_format: VectorStorageFormat::V2 {
            sub_index: sub_index_type,
            quantization: quantization_type,
        },
        metric_type: distance_type,
        sub_index_type,
        quantization_type,
        num_partitions: ivf_probe.num_partitions,
        ivf_dimension: ivf_probe.dimension,
        effective_dimension,
        num_rows: aux_file_meta.num_rows,
        partition_lengths: aux_ivf.lengths,
        has_centroids: ivf_probe.has_centroids,
        centroid_value_type: ivf_probe.centroid_value_type,
        centroids_locator,
        quantizer_summary,
        hnsw_params,
        vamana_params: vamana_params_from_metadata(sub_index_type, &sub_index_metadata)?,
        legacy_unreadable_error: None,
        state_cache_locator: Some(state_cache_locator),
        file_context,
        force_tier2_compare: false,
    }))
}

/// Validate query-time compatibility across descriptors, preserving exact
/// precedence and error messages of `ivf::validate_vector_query_compatibility`.
pub fn validate_descriptors_query_compatibility(
    descriptors: &[&PhysicalVectorSegmentDescriptor],
    operation: &str,
) -> Result<()> {
    let Some(first) = descriptors.first() else {
        return Ok(());
    };

    let first_metric = first.metric_type;
    let first_dimension = first.effective_dimension;
    let first_index_type = (first.sub_index_type, first.quantization_type);
    let first_quantizer_type = first.quantization_type;

    for (idx, desc) in descriptors.iter().enumerate().skip(1) {
        if desc.metric_type != first_metric {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has metric {:?}, expected {:?}",
                desc.metric_type, first_metric
            )));
        }
        if desc.effective_dimension != first_dimension {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has dimension {}, expected {first_dimension}",
                desc.effective_dimension
            )));
        }
        let index_type = (desc.sub_index_type, desc.quantization_type);
        if std::mem::discriminant(&index_type.0) != std::mem::discriminant(&first_index_type.0)
            || index_type.1 != first_index_type.1
        {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has type {:?}, expected {:?}",
                index_type, first_index_type
            )));
        }
        if desc.quantization_type != first_quantizer_type {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has quantizer {:?}, expected {:?}",
                desc.quantization_type, first_quantizer_type
            )));
        }
    }

    Ok(())
}

async fn resolve_centroids_locator_on_demand(
    dataset: &Dataset,
    desc: &PhysicalVectorSegmentDescriptor,
) -> Result<Option<FileRangeLocator>> {
    if let Some(loc) = &desc.centroids_locator {
        return Ok(Some(loc.clone()));
    }
    let storage = dataset
        .storage_for_index(&desc.file_context.metadata)
        .await?;
    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let file_scheduler = open_bounded_scheduler_file(
        &scheduler,
        &desc.file_context.index_path,
        desc.file_context.index_known_size,
    )
    .await?;
    let index_meta =
        match peek_file_metadata_without_promotion(dataset, &desc.file_context.index_path).await {
            Some(meta) => meta,
            None => Arc::new(FileReader::read_all_metadata(&file_scheduler).await?),
        };
    let ivf_pos: usize = index_meta
        .file_schema
        .metadata
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{} not found", IVF_METADATA_KEY)))?
        .parse()
        .map_err(|e| Error::index(format!("Failed to decode IVF position: {}", e)))?;
    let ivf_buf = index_meta
        .file_buffers
        .get(ivf_pos)
        .copied()
        .ok_or_else(|| Error::index(format!("Invalid {IVF_METADATA_KEY} buffer reference")))?;
    let Some(probe) =
        read_ivf_header_probe(&file_scheduler, &ivf_buf, MAX_METADATA_PROBE_BYTES).await?
    else {
        return Ok(None);
    };
    Ok(probe.centroids_data_range.map(|range| FileRangeLocator {
        path: desc.file_context.index_path.clone(),
        range,
        known_file_size: desc.file_context.index_known_size,
        base_id: desc.file_context.metadata.base_id,
    }))
}

async fn compare_file_ranges_chunked(
    dataset: &Dataset,
    left_meta: &TableIndexMetadata,
    left: &FileRangeLocator,
    right_meta: &TableIndexMetadata,
    right: &FileRangeLocator,
) -> Result<bool> {
    let total_len = left.range.end.saturating_sub(left.range.start);
    if total_len != right.range.end.saturating_sub(right.range.start) {
        return Ok(false);
    }
    if total_len == 0 {
        return Ok(true);
    }
    if left.base_id == right.base_id && left.path == right.path && left.range == right.range {
        return Ok(true);
    }

    let left_store = dataset.storage_for_index(left_meta).await?;
    let right_store = dataset.storage_for_index(right_meta).await?;
    let left_sched = ScanScheduler::new(
        left_store.clone(),
        SchedulerConfig::max_bandwidth(&left_store),
    );
    let right_sched = if Arc::ptr_eq(&left_store, &right_store) {
        left_sched.clone()
    } else {
        ScanScheduler::new(
            right_store.clone(),
            SchedulerConfig::max_bandwidth(&right_store),
        )
    };
    let left_file = left_sched
        .open_file(
            &left.path,
            &left
                .known_file_size
                .map(CachedFileSize::new)
                .unwrap_or_else(CachedFileSize::unknown),
        )
        .await?;
    let right_file = right_sched
        .open_file(
            &right.path,
            &right
                .known_file_size
                .map(CachedFileSize::new)
                .unwrap_or_else(CachedFileSize::unknown),
        )
        .await?;

    let mut offset = 0u64;
    while offset < total_len {
        let chunk = (total_len - offset).min(MAX_CENTROID_CHUNK_BYTES);
        let l_start = left.range.start + offset;
        let r_start = right.range.start + offset;
        let (l_bytes, r_bytes) = futures::try_join!(
            left_file.submit_single(l_start..l_start + chunk, 0),
            right_file.submit_single(r_start..r_start + chunk, 0),
        )?;
        if l_bytes != r_bytes {
            return Ok(false);
        }
        offset += chunk;
    }
    Ok(true)
}

async fn load_tensor_from_source(
    dataset: &Dataset,
    desc: &PhysicalVectorSegmentDescriptor,
    source: &QuantizerBufferSource,
) -> Result<FixedSizeListArray> {
    match source {
        QuantizerBufferSource::GlobalBuffer(loc) => {
            let store = dataset
                .storage_for_index(&desc.file_context.metadata)
                .await?;
            let scheduler =
                ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let file = scheduler
                .open_file(
                    &loc.path,
                    &loc.known_file_size
                        .map(CachedFileSize::new)
                        .unwrap_or_else(CachedFileSize::unknown),
                )
                .await?;
            let bytes = file.submit_single(loc.range.clone(), 0).await?;
            let tensor = pb::Tensor::decode(bytes)?;
            FixedSizeListArray::try_from(&tensor)
        }
        QuantizerBufferSource::DeferredFromAux => {
            // Only peek RAM-resident state here; never deserialize a persistent
            // `IvfIndexState` (and its full centroid tensor) just to extract a
            // small PQ codebook or RQ rotation matrix.
            if let Some(locator) = &desc.state_cache_locator
                && let Some(entry) = peek_state_resident(dataset, locator).await
            {
                let quantizer = entry.state.quantizer_from_state()?;
                drop(entry);
                return match quantizer {
                    Quantizer::Product(pq) => Ok(pq.codebook),
                    Quantizer::Rabit(rq) => rq
                        .metadata(None)
                        .rotate_mat
                        .ok_or_else(|| Error::index("Missing rotate_mat in cached RabitQ state")),
                    _ => Err(Error::index("Unexpected quantizer type for tensor load")),
                };
            }
            // Otherwise read `auxiliary.idx` schema + quantizer global buffer directly.
            let store = dataset
                .storage_for_index(&desc.file_context.metadata)
                .await?;
            let scheduler =
                ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let aux_file = open_bounded_scheduler_file(
                &scheduler,
                &desc.file_context.aux_path,
                desc.file_context.aux_known_size,
            )
            .await?;
            let aux_meta =
                match peek_file_metadata_without_promotion(dataset, &desc.file_context.aux_path)
                    .await
                {
                    Some(meta) => meta,
                    None => Arc::new(FileReader::read_all_metadata(&aux_file).await?),
                };
            let mut metadata_strs: Vec<String> = serde_json::from_str(
                aux_meta
                    .file_schema
                    .metadata
                    .get(STORAGE_METADATA_KEY)
                    .ok_or_else(|| Error::index(format!("{} not found", STORAGE_METADATA_KEY)))?
                    .as_str(),
            )?;
            let metadata_str = metadata_strs
                .pop()
                .ok_or_else(|| Error::index("metadata is empty".to_string()))?;
            match desc.quantization_type {
                QuantizationType::Product => {
                    let mut meta: ProductQuantizationMetadata =
                        serde_json::from_str(&metadata_str)?;
                    if let Some(pos) = meta.buffer_index() {
                        let (_, bytes) =
                            read_global_buffer_bounded(&aux_meta, &aux_file, pos as usize).await?;
                        meta.parse_buffer(bytes)?;
                    }
                    let Quantizer::Product(pq) =
                        ProductQuantizer::from_metadata(&meta, desc.metric_type)?
                    else {
                        unreachable!()
                    };
                    Ok(pq.codebook)
                }
                QuantizationType::Rabit => {
                    let mut meta: RabitQuantizationMetadata = serde_json::from_str(&metadata_str)?;
                    if let Some(pos) = meta.buffer_index() {
                        let (_, bytes) =
                            read_global_buffer_bounded(&aux_meta, &aux_file, pos as usize).await?;
                        meta.parse_buffer(bytes)?;
                    }
                    meta.rotate_mat
                        .ok_or_else(|| Error::index("Missing rotate_mat in auxiliary.idx"))
                }
                _ => Err(Error::index("Unexpected quantizer type for tensor load")),
            }
        }
    }
}

async fn descriptors_share_quantizer(
    dataset: &Dataset,
    left: &PhysicalVectorSegmentDescriptor,
    right: &PhysicalVectorSegmentDescriptor,
) -> Result<bool> {
    match (&left.quantizer_summary, &right.quantizer_summary) {
        (
            NormalizedQuantizerSummary::Flat { dim: l },
            NormalizedQuantizerSummary::Flat { dim: r },
        )
        | (
            NormalizedQuantizerSummary::FlatBin { dim: l },
            NormalizedQuantizerSummary::FlatBin { dim: r },
        ) => Ok(l == r),
        (NormalizedQuantizerSummary::Scalar(l), NormalizedQuantizerSummary::Scalar(r)) => {
            Ok(l == r)
        }
        (
            NormalizedQuantizerSummary::Product {
                num_sub_vectors: l_sub,
                num_bits: l_bits,
                dimension: l_dim,
                distance_type: l_dist,
                codebook_source: l_src,
            },
            NormalizedQuantizerSummary::Product {
                num_sub_vectors: r_sub,
                num_bits: r_bits,
                dimension: r_dim,
                distance_type: r_dist,
                codebook_source: r_src,
            },
        ) => {
            if l_sub != r_sub || l_bits != r_bits || l_dim != r_dim || l_dist != r_dist {
                return Ok(false);
            }
            // Fast resident-only warm comparison; never deserialize persistent
            // `IvfIndexState` entries (which decode full centroid tensors) just
            // to compare PQ codebooks.
            if let (Some(l_loc), Some(r_loc)) =
                (&left.state_cache_locator, &right.state_cache_locator)
                && let (Some(l_entry), Some(r_entry)) = (
                    peek_state_resident(dataset, l_loc).await,
                    peek_state_resident(dataset, r_loc).await,
                )
            {
                let l_q = l_entry.state.quantizer_from_state()?;
                let r_q = r_entry.state.quantizer_from_state()?;
                let eq = shared_quantizer_model(&l_q, &r_q);
                drop(l_q);
                drop(r_q);
                drop(l_entry);
                drop(r_entry);
                return Ok(eq);
            }
            let (l_cb, r_cb) = futures::try_join!(
                load_tensor_from_source(dataset, left, l_src),
                load_tensor_from_source(dataset, right, r_src),
            )?;
            let eq = l_cb.to_data() == r_cb.to_data();
            drop(l_cb);
            drop(r_cb);
            Ok(eq)
        }
        (
            NormalizedQuantizerSummary::Rabit {
                rotation_type: l_rot,
                code_dim: l_dim,
                num_bits: l_bits,
                query_estimator: l_est,
                fast_rotation_signs: l_signs,
                has_rotate_mat: l_has_mat,
                rotate_mat_source: l_src,
            },
            NormalizedQuantizerSummary::Rabit {
                rotation_type: r_rot,
                code_dim: r_dim,
                num_bits: r_bits,
                query_estimator: r_est,
                fast_rotation_signs: r_signs,
                has_rotate_mat: r_has_mat,
                rotate_mat_source: r_src,
            },
        ) => {
            if l_rot != r_rot
                || l_dim != r_dim
                || l_bits != r_bits
                || l_est != r_est
                || l_signs != r_signs
                || l_has_mat != r_has_mat
            {
                return Ok(false);
            }
            if !*l_has_mat {
                return Ok(true);
            }
            // Fast resident-only warm comparison; never deserialize persistent
            // `IvfIndexState` entries (which decode full centroid tensors) just
            // to compare RQ rotation matrices.
            if let (Some(l_loc), Some(r_loc)) =
                (&left.state_cache_locator, &right.state_cache_locator)
                && let (Some(l_entry), Some(r_entry)) = (
                    peek_state_resident(dataset, l_loc).await,
                    peek_state_resident(dataset, r_loc).await,
                )
            {
                let l_q = l_entry.state.quantizer_from_state()?;
                let r_q = r_entry.state.quantizer_from_state()?;
                let eq = shared_quantizer_model(&l_q, &r_q);
                drop(l_q);
                drop(r_q);
                drop(l_entry);
                drop(r_entry);
                return Ok(eq);
            }
            let (Some(l_src), Some(r_src)) = (l_src, r_src) else {
                return Ok(false);
            };
            let (l_mat, r_mat) = futures::try_join!(
                load_tensor_from_source(dataset, left, l_src),
                load_tensor_from_source(dataset, right, r_src),
            )?;
            let eq = l_mat.to_data() == r_mat.to_data();
            drop(l_mat);
            drop(r_mat);
            Ok(eq)
        }
        _ => Ok(false),
    }
}

async fn descriptors_share_centroids(
    dataset: &Dataset,
    left: &PhysicalVectorSegmentDescriptor,
    right: &PhysicalVectorSegmentDescriptor,
) -> Result<bool> {
    if left.has_centroids != right.has_centroids {
        return Ok(false);
    }
    if !left.has_centroids {
        return Ok(true);
    }
    if left.num_partitions != right.num_partitions
        || left.ivf_dimension != right.ivf_dimension
        || left.centroid_value_type != right.centroid_value_type
    {
        return Ok(false);
    }

    // Warm resident-only comparison via `IvfIndexStateCacheKey`. Never
    // deserialize persistent-only disk states (whose decoded auxiliary quantizer
    // buffer can vastly exceed centroid size); fall through to bounded <= 8 MiB
    // chunked file comparison instead.
    if !left.force_tier2_compare
        && !right.force_tier2_compare
        && let (Some(l_loc), Some(r_loc)) = (&left.state_cache_locator, &right.state_cache_locator)
        && let (Some(l_entry), Some(r_entry)) = (
            peek_state_resident(dataset, l_loc).await,
            peek_state_resident(dataset, r_loc).await,
        )
    {
        let eq = match (
            l_entry.state.ivf().centroids_array(),
            r_entry.state.ivf().centroids_array(),
        ) {
            (Some(l_c), Some(r_c)) => l_c.to_data() == r_c.to_data(),
            (None, None) => true,
            _ => false,
        };
        drop(l_entry);
        drop(r_entry);
        return Ok(eq);
    }

    // Canonical v2 chunked byte-for-byte comparison over ONLY `centroids_tensor.data`.
    if !left.force_tier2_compare && !right.force_tier2_compare {
        let l_range = resolve_centroids_locator_on_demand(dataset, left).await?;
        let r_range = resolve_centroids_locator_on_demand(dataset, right).await?;
        if let (Some(l_range), Some(r_range)) = (l_range, r_range) {
            return compare_file_ranges_chunked(
                dataset,
                &left.file_context.metadata,
                &l_range,
                &right.file_context.metadata,
                &r_range,
            )
            .await;
        }
    }

    // Bounded Tier-2 fallback for legacy / non-canonical / deprecated centroids.
    let _g1 = LiveIndexGuard::enter();
    let l_idx = dataset
        .open_vector_index_from_metadata_for_inspection(
            &left.file_context.column,
            &left.file_context.metadata,
            None,
            OpenPurpose::Maintenance,
        )
        .await?;
    let l_centroids = l_idx.ivf_model().centroids_array().cloned();
    drop(l_idx);
    drop(_g1);

    let _g2 = LiveIndexGuard::enter();
    let r_idx = dataset
        .open_vector_index_from_metadata_for_inspection(
            &right.file_context.column,
            &right.file_context.metadata,
            None,
            OpenPurpose::Maintenance,
        )
        .await?;
    let r_centroids = r_idx.ivf_model().centroids_array().cloned();
    drop(r_idx);
    drop(_g2);

    Ok(match (l_centroids, r_centroids) {
        (Some(l), Some(r)) => l.to_data() == r.to_data(),
        (None, None) => true,
        _ => false,
    })
}

async fn descriptors_have_matching_model(
    dataset: &Dataset,
    descriptors: &[&PhysicalVectorSegmentDescriptor],
) -> Result<bool> {
    let Some(first) = descriptors.first() else {
        return Ok(true);
    };
    for desc in descriptors.iter().skip(1) {
        if first.storage_format != desc.storage_format {
            return Ok(false);
        }
        // Check cheap scalar/quantizer metadata before reading any centroid bytes.
        if first.has_centroids != desc.has_centroids
            || first.num_partitions != desc.num_partitions
            || first.ivf_dimension != desc.ivf_dimension
            || first.centroid_value_type != desc.centroid_value_type
        {
            return Ok(false);
        }
        if !descriptors_share_quantizer(dataset, first, desc).await? {
            return Ok(false);
        }
        if !descriptors_share_centroids(dataset, first, desc).await? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Exact descriptor-backed equivalent of `ivf::vector_segment_compatibility`.
pub async fn check_vector_descriptors_compatibility(
    dataset: &Dataset,
    descriptors: &[&PhysicalVectorSegmentDescriptor],
    operation: &str,
) -> Result<VectorSegmentCompatibility> {
    validate_descriptors_query_compatibility(descriptors, operation)?;
    if descriptors_have_matching_model(dataset, descriptors).await? {
        Ok(VectorSegmentCompatibility::SharedModel)
    } else {
        Ok(VectorSegmentCompatibility::QueryCompatibleModelsDiffer)
    }
}

/// Descriptor-backed equivalent of `ivf::select_steady_state_rebalance`.
///
/// Always runs query-compatibility validation first across all live segments,
/// then evaluates partition split/join thresholds from compact `partition_lengths`
/// and only compares centroid/quantizer buffers when a join candidate exists.
pub async fn select_steady_state_rebalance_from_descriptors(
    dataset: &Dataset,
    pairs: &[(&TableIndexMetadata, &PhysicalVectorSegmentDescriptor)],
    operation: &str,
) -> Result<Option<SteadyStateRebalance>> {
    let descriptors: Vec<&PhysicalVectorSegmentDescriptor> =
        pairs.iter().map(|(_, desc)| *desc).collect();
    validate_descriptors_query_compatibility(&descriptors, operation)?;

    let mut best_split = None;
    let mut summed_sizes: Vec<usize> = Vec::new();
    let mut join_threshold = None;

    for (metadata, desc) in pairs {
        if desc.is_legacy() {
            continue;
        }
        let index_type = IndexType::try_from(
            index_type_string(desc.sub_index_type, desc.quantization_type).as_str(),
        )?;
        let target_partition_size = metadata
            .index_details
            .as_deref()
            .and_then(target_partition_size_from_details)
            .unwrap_or_else(|| index_type.target_partition_size());
        let split_threshold = MAX_PARTITION_SIZE_FACTOR * target_partition_size;
        join_threshold.get_or_insert(MIN_PARTITION_SIZE_PERCENT * target_partition_size / 100);
        let num_partitions = desc.num_partitions;
        if num_partitions == 0 {
            continue;
        }
        if summed_sizes.len() < num_partitions {
            summed_sizes.resize(num_partitions, 0);
        }

        let mut split_partition_count = 0usize;
        for (partition_id, summed_size) in summed_sizes.iter_mut().enumerate().take(num_partitions)
        {
            let partition_size = desc.partition_size(partition_id);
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
    let Some(join_threshold) = join_threshold else {
        return Ok(None);
    };
    let has_join_candidate =
        summed_sizes.len() > 1 && summed_sizes.iter().any(|&size| size < join_threshold);
    if !has_join_candidate {
        return Ok(None);
    }
    if descriptors_have_matching_model(dataset, &descriptors).await? {
        Ok(Some(SteadyStateRebalance::MergeAll))
    } else {
        Ok(None)
    }
}

/// Descriptor-backed equivalent of `vector::fresh_vector_segment_params`.
pub fn fresh_vector_segment_params_from_descriptor(
    metadata: &TableIndexMetadata,
    desc: &PhysicalVectorSegmentDescriptor,
) -> Result<VectorIndexParams> {
    if let Some(params) = metadata
        .index_details
        .as_deref()
        .and_then(vector_params_from_details)
        && params.metric_type == desc.metric_type
        && params.index_type() == desc.index_type()
    {
        return Ok(params);
    }

    let ivf_params = IvfBuildParams {
        num_partitions: Some(desc.num_partitions),
        target_partition_size: None,
        max_iters: 50,
        centroids: None,
        #[allow(deprecated)]
        retrain: false,
        sample_rate: 256,
        streaming_sample_rate: None,
        streaming_coreset_rate: None,
        streaming_refine_passes: 0,
        kmeans_algorithm: Default::default(),
        precomputed_partitions_file: None,
        precomputed_shuffle_buffers: None,
        precomputed_partition_artifact_uri: None,
        shuffle_partition_batches: 1024 * 10,
        shuffle_partition_concurrency: 2,
        storage_options: None,
        merge_write_pipeline_depth: 0,
    };

    let metric_type = desc.metric_type;
    let hnsw_params = || {
        desc.hnsw_params.clone().unwrap_or(HnswBuildParams {
            max_level: 4,
            m: 20,
            ef_construction: 100,
            prefetch_distance: None,
        })
    };

    let pq_params = || match &desc.quantizer_summary {
        NormalizedQuantizerSummary::Product {
            num_sub_vectors,
            num_bits,
            ..
        } => Ok(PQBuildParams {
            num_sub_vectors: *num_sub_vectors,
            num_bits: *num_bits as usize,
            max_iters: 50,
            kmeans_redos: 1,
            kmeans_algorithm: Default::default(),
            codebook: None,
            sample_rate: 256,
        }),
        _ => Err(Error::index(
            "Expected Product quantizer summary".to_string(),
        )),
    };

    let sq_params = || match &desc.quantizer_summary {
        NormalizedQuantizerSummary::Scalar(meta) => Ok(SQBuildParams {
            num_bits: meta.num_bits,
            ..Default::default()
        }),
        _ => Err(Error::index(
            "Expected Scalar quantizer summary".to_string(),
        )),
    };

    let rq_params = || match &desc.quantizer_summary {
        NormalizedQuantizerSummary::Rabit {
            num_bits,
            rotation_type,
            ..
        } => Ok(RQBuildParams {
            num_bits: *num_bits,
            rotation_type: *rotation_type,
            rotation: None,
        }),
        _ => Err(Error::index("Expected Rabit quantizer summary".to_string())),
    };

    Ok(match (desc.sub_index_type, desc.quantization_type) {
        (SubIndexType::Vamana, q) => {
            let params = super::super::vamana::details::recorded_params(metadata)
                .or_else(|| desc.vamana_params.clone())
                .unwrap_or_default();
            match q {
                QuantizationType::Flat => {
                    VectorIndexParams::ivf_vamana(metric_type, ivf_params, params)
                }
                QuantizationType::Product => VectorIndexParams::with_ivf_vamana_pq_params(
                    metric_type,
                    ivf_params,
                    params,
                    pq_params()?,
                ),
                QuantizationType::Scalar => VectorIndexParams::with_ivf_vamana_sq_params(
                    metric_type,
                    ivf_params,
                    params,
                    sq_params()?,
                ),
                _ => {
                    return Err(Error::not_supported(format!(
                        "IVF_VAMANA does not support {q} codes"
                    )));
                }
            }
        }
        (SubIndexType::Flat, QuantizationType::Flat | QuantizationType::FlatBin) => {
            VectorIndexParams::with_ivf_flat_params(metric_type, ivf_params)
        }
        (SubIndexType::Flat, QuantizationType::Product) => {
            VectorIndexParams::with_ivf_pq_params(metric_type, ivf_params, pq_params()?)
        }
        (SubIndexType::Flat, QuantizationType::Scalar) => {
            VectorIndexParams::with_ivf_sq_params(metric_type, ivf_params, sq_params()?)
        }
        (SubIndexType::Flat, QuantizationType::Rabit) => {
            VectorIndexParams::with_ivf_rq_params(metric_type, ivf_params, rq_params()?)
        }
        (SubIndexType::Hnsw, QuantizationType::Flat | QuantizationType::FlatBin) => {
            VectorIndexParams::ivf_hnsw(metric_type, ivf_params, hnsw_params())
        }
        (SubIndexType::Hnsw, QuantizationType::Product) => {
            VectorIndexParams::with_ivf_hnsw_pq_params(
                metric_type,
                ivf_params,
                hnsw_params(),
                pq_params()?,
            )
        }
        (SubIndexType::Hnsw, QuantizationType::Scalar) => {
            VectorIndexParams::with_ivf_hnsw_sq_params(
                metric_type,
                ivf_params,
                hnsw_params(),
                sq_params()?,
            )
        }
        (SubIndexType::Hnsw, QuantizationType::Rabit) => {
            VectorIndexParams::with_ivf_hnsw_rq_params(
                metric_type,
                ivf_params,
                hnsw_params(),
                rq_params()?,
            )
        }
    })
}

async fn load_raw_rabit_metadata(
    dataset: &Dataset,
    desc: &PhysicalVectorSegmentDescriptor,
) -> Result<RabitQuantizationMetadata> {
    if let Some(locator) = &desc.state_cache_locator
        && let Some(entry) = peek_state_resident(dataset, locator).await
        && let Some(meta) = entry.state.raw_rabit_metadata()
    {
        drop(entry);
        return Ok(meta);
    }

    if !desc.force_tier2_compare {
        let store = dataset
            .storage_for_index(&desc.file_context.metadata)
            .await?;
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let aux_file = open_bounded_scheduler_file(
            &scheduler,
            &desc.file_context.aux_path,
            desc.file_context.aux_known_size,
        )
        .await?;
        let aux_meta = match peek_file_metadata_without_promotion(
            dataset,
            &desc.file_context.aux_path,
        )
        .await
        {
            Some(meta) => meta,
            None => Arc::new(FileReader::read_all_metadata(&aux_file).await?),
        };
        let mut metadata_strs: Vec<String> = serde_json::from_str(
            aux_meta
                .file_schema
                .metadata
                .get(STORAGE_METADATA_KEY)
                .ok_or_else(|| Error::index(format!("{} not found", STORAGE_METADATA_KEY)))?
                .as_str(),
        )?;
        let metadata_str = metadata_strs
            .pop()
            .ok_or_else(|| Error::index("metadata is empty".to_string()))?;
        let mut meta: RabitQuantizationMetadata = serde_json::from_str(&metadata_str)?;
        if let Some(pos) = meta.buffer_index() {
            let (_, bytes) = read_global_buffer_bounded(&aux_meta, &aux_file, pos as usize).await?;
            meta.parse_buffer(bytes)?;
        }
        return Ok(meta);
    }

    let _guard = LiveIndexGuard::enter();
    let index = dataset
        .open_vector_index_from_metadata_for_inspection(
            &desc.file_context.column,
            &desc.file_context.metadata,
            None,
            OpenPurpose::Maintenance,
        )
        .await?;
    let quantizer: RabitQuantizer = index.quantizer().try_into()?;
    let meta = quantizer.metadata_ref().clone();
    drop(index);
    Ok(meta)
}

/// Descriptor-backed equivalent of `consolidate::selection_params`.
///
/// Loads original `RabitQuantizationMetadata` (including original `packed` and
/// `rotate_mat`) lazily for ONLY the single `newest` segment right before
/// `train_model_segment`.
pub async fn selection_params_from_descriptor(
    dataset: &Dataset,
    newest: &TableIndexMetadata,
    desc: &PhysicalVectorSegmentDescriptor,
) -> Result<VectorIndexParams> {
    let mut params = fresh_vector_segment_params_from_descriptor(newest, desc)?;
    for stage in &mut params.stages {
        match stage {
            StageParams::Ivf(ivf) => {
                ivf.num_partitions = None;
                ivf.centroids = None;
            }
            StageParams::RQ(rq) => {
                rq.rotation = Some(load_raw_rabit_metadata(dataset, desc).await?);
            }
            _ => {}
        }
    }
    Ok(params)
}

/// Exact merge-model equality between two segment descriptors (reusable by
/// sibling planners such as H1/H5).
#[allow(dead_code)]
pub async fn descriptors_share_merge_model(
    dataset: &Dataset,
    left: (&TableIndexMetadata, &PhysicalVectorSegmentDescriptor),
    right: (&TableIndexMetadata, &PhysicalVectorSegmentDescriptor),
) -> Result<bool> {
    if left.0.index_version != right.0.index_version {
        return Ok(false);
    }
    let pair = [left.1, right.1];
    if validate_descriptors_query_compatibility(&pair, "merging vector index segments").is_err() {
        return Ok(false);
    }
    descriptors_have_matching_model(dataset, &pair).await
}

/// Descriptor-backed equivalent of `ivf::trailing_shared_model_segments`.
#[allow(dead_code)]
pub async fn trailing_shared_model_segments_from_descriptors(
    dataset: &Dataset,
    pairs: &[(&TableIndexMetadata, &PhysicalVectorSegmentDescriptor)],
) -> Result<usize> {
    let Some(&newest) = pairs.last() else {
        return Ok(0);
    };
    if newest.1.is_legacy() {
        return Ok(0);
    }
    let mut count = 0usize;
    for &segment in pairs.iter().rev() {
        if descriptors_share_merge_model(dataset, newest, segment).await? {
            count += 1;
        } else {
            break;
        }
    }
    Ok(count)
}

/// Fast-reject BLAKE3 pre-filter digest over ONLY `centroids_tensor.data`.
///
/// **Never** use this hash alone to conclude equality: callers MUST follow any
/// hash match with exact streaming comparison via
/// `check_vector_descriptors_compatibility` / `descriptors_share_merge_model`.
#[allow(dead_code)]
pub async fn descriptor_centroids_prefilter_hash(
    dataset: &Dataset,
    desc: &PhysicalVectorSegmentDescriptor,
) -> Result<Option<[u8; 32]>> {
    if !desc.has_centroids || desc.force_tier2_compare {
        return Ok(None);
    }
    let Some(loc) = resolve_centroids_locator_on_demand(dataset, desc).await? else {
        return Ok(None);
    };
    let store = dataset
        .storage_for_index(&desc.file_context.metadata)
        .await?;
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let file = scheduler
        .open_file(
            &loc.path,
            &loc.known_file_size
                .map(CachedFileSize::new)
                .unwrap_or_else(CachedFileSize::unknown),
        )
        .await?;
    let mut hasher = blake3::Hasher::new();
    let total_len = loc.range.end.saturating_sub(loc.range.start);
    let mut offset = 0u64;
    while offset < total_len {
        let chunk = (total_len - offset).min(MAX_CENTROID_CHUNK_BYTES);
        let start = loc.range.start + offset;
        let bytes = file.submit_single(start..start + chunk, 0).await?;
        hasher.update(&bytes);
        offset += chunk;
    }
    Ok(Some(*hasher.finalize().as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    use arrow_array::{
        Float32Array, RecordBatch, RecordBatchIterator, UInt8Array, types::Float32Type,
    };
    use arrow_schema::Schema as ArrowSchema;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::cache::{CacheBackend, CacheCodec, CacheEntry, CacheLoader, InternalCacheKey};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_derive::async_trait;
    use lance_file::writer::FileWriterOptions;
    use lance_index::{IndexType, optimize::OptimizeOptions, vector::sq::builder::SQBuildParams};
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::generate_random_array_with_seed;

    use crate::dataset::{WriteMode, WriteParams, builder::DatasetBuilder};
    use crate::index::{
        DatasetIndexExt, DatasetIndexInternalExt,
        optimize::plan_optimize_indices,
        vector::{
            fresh_vector_segment_params,
            ivf::{select_steady_state_rebalance, vector_segment_compatibility},
        },
    };
    use crate::session::{CacheSpec, Session};

    async fn make_f32_dataset(dir: &str, rows: usize, dim: usize, seed: [u8; 32]) -> Dataset {
        let values = generate_random_array_with_seed::<Float32Type>(rows * dim, seed);
        let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(
            reader,
            dir,
            Some(WriteParams {
                max_rows_per_file: rows,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn append_f32(dataset: &mut Dataset, rows: usize, dim: usize, seed: [u8; 32]) {
        let values = generate_random_array_with_seed::<Float32Type>(rows * dim, seed);
        let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        dataset
            .append(
                reader,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: rows,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }

    fn make_u8_values(count: usize, seed: [u8; 32]) -> UInt8Array {
        let mut x = u64::from_le_bytes(seed[0..8].try_into().unwrap()).wrapping_add(1);
        let mut vals = Vec::with_capacity(count);
        for _ in 0..count {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            vals.push(((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) & 0xff) as u8);
        }
        UInt8Array::from(vals)
    }

    async fn make_u8_dataset(dir: &str, rows: usize, dim: usize, seed: [u8; 32]) -> Dataset {
        let values = make_u8_values(rows * dim, seed);
        let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(
            reader,
            dir,
            Some(WriteParams {
                max_rows_per_file: rows,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn append_u8(dataset: &mut Dataset, rows: usize, dim: usize, seed: [u8; 32]) {
        let values = make_u8_values(rows * dim, seed);
        let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        dataset
            .append(
                reader,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: rows,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }

    /// Custom tiered `CacheBackend` that tracks promoting `get`, non-promoting
    /// `get_without_promotion`, `get_resident`, and RAM `insert` calls.
    #[derive(Debug, Default)]
    struct PersistentTrackingBackend {
        ram: Mutex<HashMap<InternalCacheKey, CacheEntry>>,
        disk: Mutex<HashMap<InternalCacheKey, Vec<u8>>>,
        ram_inserts: AtomicUsize,
        promoting_gets: AtomicUsize,
        disk_promoting_gets: AtomicUsize,
        disk_deserializations: AtomicUsize,
        non_promoting_gets: AtomicUsize,
        resident_gets: AtomicUsize,
    }

    impl PersistentTrackingBackend {
        fn move_ram_to_disk_with_codec(&self, codec: CacheCodec) -> usize {
            let mut ram = self.ram.lock().unwrap();
            let mut disk = self.disk.lock().unwrap();
            let mut moved = 0;
            let keys: Vec<InternalCacheKey> = ram.keys().copied().collect();
            for key in keys {
                if let Some(entry) = ram.get(&key)
                    && entry.downcast_ref::<IvfStateEntryBox>().is_some()
                {
                    let mut bytes = Vec::new();
                    if codec.serialize(entry, &mut bytes).is_ok() {
                        disk.insert(key, bytes);
                        ram.remove(&key);
                        moved += 1;
                    }
                }
            }
            moved
        }

        fn reset_counters(&self) {
            self.ram_inserts.store(0, Ordering::SeqCst);
            self.promoting_gets.store(0, Ordering::SeqCst);
            self.disk_promoting_gets.store(0, Ordering::SeqCst);
            self.disk_deserializations.store(0, Ordering::SeqCst);
            self.non_promoting_gets.store(0, Ordering::SeqCst);
            self.resident_gets.store(0, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl CacheBackend for PersistentTrackingBackend {
        fn supports_non_promoting_reads(&self) -> bool {
            true
        }

        async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
            self.resident_gets.fetch_add(1, Ordering::SeqCst);
            self.ram.lock().unwrap().get(key).cloned()
        }

        async fn get_without_promotion(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            self.non_promoting_gets.fetch_add(1, Ordering::SeqCst);
            if let Some(entry) = self.ram.lock().unwrap().get(key).cloned() {
                return Some(entry);
            }
            let bytes = self.disk.lock().unwrap().get(key).cloned()?;
            let codec = codec?;
            self.disk_deserializations.fetch_add(1, Ordering::SeqCst);
            codec.deserialize(&Bytes::from(bytes)).hit()
        }

        async fn get(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            self.promoting_gets.fetch_add(1, Ordering::SeqCst);
            if let Some(entry) = self.ram.lock().unwrap().get(key).cloned() {
                return Some(entry);
            }
            let bytes = self.disk.lock().unwrap().get(key).cloned()?;
            self.disk_promoting_gets.fetch_add(1, Ordering::SeqCst);
            self.disk_deserializations.fetch_add(1, Ordering::SeqCst);
            let codec = codec?;
            let entry = codec.deserialize(&Bytes::from(bytes)).hit()?;
            // Mirrors Sophon's tiered backend: promoting `get` inserts into RAM.
            self.ram_inserts.fetch_add(1, Ordering::SeqCst);
            self.ram.lock().unwrap().insert(*key, entry.clone());
            Some(entry)
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            _size_bytes: usize,
            _codec: Option<CacheCodec>,
        ) {
            self.ram_inserts.fetch_add(1, Ordering::SeqCst);
            self.ram.lock().unwrap().insert(*key, entry);
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: CacheLoader<'a>,
            codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            if let Some(entry) = self.get(key, codec).await {
                return Ok((entry, true));
            }
            let (entry, size) = loader.await?;
            self.insert(key, entry.clone(), size, codec).await;
            Ok((entry, false))
        }

        async fn clear(&self) {
            self.ram.lock().unwrap().clear();
            self.disk.lock().unwrap().clear();
        }

        async fn num_entries(&self) -> usize {
            self.ram.lock().unwrap().len()
        }

        async fn size_bytes(&self) -> usize {
            self.ram.lock().unwrap().len() * 64
        }

        fn capacity_bytes(&self) -> Option<usize> {
            Some(64 * 1024 * 1024)
        }
    }

    #[tokio::test]
    async fn test_descriptor_parity_and_zero_full_opens_across_all_v2_types() {
        let cases: Vec<(&str, bool, VectorIndexParams)> = vec![
            (
                "ivf_flat_f32",
                false,
                VectorIndexParams::ivf_flat(4, MetricType::L2),
            ),
            (
                "ivf_flat_u8",
                true,
                VectorIndexParams::ivf_flat(4, MetricType::Hamming),
            ),
            (
                "ivf_pq",
                false,
                VectorIndexParams::ivf_pq(4, 8, 4, MetricType::Cosine, 2),
            ),
            (
                "ivf_sq",
                false,
                VectorIndexParams::with_ivf_sq_params(
                    MetricType::L2,
                    IvfBuildParams::new(4),
                    SQBuildParams::default(),
                ),
            ),
            (
                "ivf_rq_fast",
                false,
                VectorIndexParams::with_ivf_rq_params(
                    MetricType::L2,
                    IvfBuildParams::new(4),
                    RQBuildParams {
                        num_bits: 4,
                        rotation_type: RQRotationType::Fast,
                        rotation: None,
                    },
                ),
            ),
            (
                "ivf_rq_matrix",
                false,
                VectorIndexParams::with_ivf_rq_params(
                    MetricType::Dot,
                    IvfBuildParams::new(4),
                    RQBuildParams {
                        num_bits: 1,
                        rotation_type: RQRotationType::Matrix,
                        rotation: None,
                    },
                ),
            ),
            (
                "ivf_hnsw_flat_f32",
                false,
                VectorIndexParams::ivf_hnsw(
                    MetricType::L2,
                    IvfBuildParams::new(4),
                    HnswBuildParams::default(),
                ),
            ),
            (
                "ivf_hnsw_flat_u8",
                true,
                VectorIndexParams::ivf_hnsw(
                    MetricType::Hamming,
                    IvfBuildParams::new(4),
                    HnswBuildParams::default(),
                ),
            ),
            (
                "ivf_hnsw_pq",
                false,
                VectorIndexParams::with_ivf_hnsw_pq_params(
                    MetricType::Cosine,
                    IvfBuildParams::new(4),
                    HnswBuildParams::default(),
                    PQBuildParams::new(4, 8),
                ),
            ),
            (
                "ivf_hnsw_sq",
                false,
                VectorIndexParams::with_ivf_hnsw_sq_params(
                    MetricType::L2,
                    IvfBuildParams::new(4),
                    HnswBuildParams::default(),
                    SQBuildParams::default(),
                ),
            ),
            (
                "ivf_hnsw_rq",
                false,
                VectorIndexParams::with_ivf_hnsw_rq_params(
                    MetricType::L2,
                    IvfBuildParams::new(4),
                    HnswBuildParams::default(),
                    RQBuildParams::default(),
                ),
            ),
        ];

        for (label, is_u8, params) in cases {
            let dir = TempStrDir::default();
            let dim = 32;
            let mut ds = if is_u8 {
                make_u8_dataset(&dir, 300, dim, [1; 32]).await
            } else {
                make_f32_dataset(&dir, 300, dim, [1; 32]).await
            };
            ds.create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
            if is_u8 {
                append_u8(&mut ds, 150, dim, [2; 32]).await;
            } else {
                append_f32(&mut ds, 150, dim, [2; 32]).await;
            }
            ds.optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();

            // Reopen with a completely cold, 0-capacity cache to exercise Tier-1.
            let cold_session = Arc::new(Session::new(0, 0, Default::default()));
            let cold_ds = DatasetBuilder::from_uri(&dir)
                .with_session(cold_session)
                .load()
                .await
                .unwrap();

            reset_descriptor_probe_stats();
            let probed = cold_ds
                .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
                .await
                .unwrap_or_else(|e| panic!("probe failed for {label}: {e}"));
            assert_eq!(
                descriptor_full_opens(),
                0,
                "expected 0 Tier-2 full opens for {label}"
            );
            assert_eq!(
                descriptor_max_live_indices(),
                0,
                "expected 0 live indices for {label}"
            );

            let desc_refs: Vec<&PhysicalVectorSegmentDescriptor> =
                probed.iter().map(|(_, d)| d).collect();
            let pair_refs: Vec<(&TableIndexMetadata, &PhysicalVectorSegmentDescriptor)> =
                probed.iter().map(|(m, d)| (m, d)).collect();
            let desc_compat = check_vector_descriptors_compatibility(&cold_ds, &desc_refs, "test")
                .await
                .unwrap();
            let desc_rebalance =
                select_steady_state_rebalance_from_descriptors(&cold_ds, &pair_refs, "test")
                    .await
                    .unwrap();
            assert_eq!(
                descriptor_full_opens(),
                0,
                "expected 0 Tier-2 opens during comparison for {label}"
            );

            // Compare against full maintenance open oracle.
            let logical = cold_ds
                .open_logical_vector_index_for_maintenance("vector", "vec_idx")
                .await
                .unwrap();
            let view = logical.as_ivf().unwrap();
            let oracle_compat = vector_segment_compatibility(&view, "test").unwrap();
            let oracle_rebalance = select_steady_state_rebalance(&view, oracle_compat).unwrap();

            assert_eq!(desc_compat, oracle_compat, "compat mismatch for {label}");
            assert_eq!(
                desc_rebalance, oracle_rebalance,
                "rebalance mismatch for {label}"
            );
            assert_eq!(probed.len(), logical.iter().count());
            for ((meta, desc), (o_meta, o_idx)) in probed.iter().zip(logical.iter()) {
                assert_eq!(meta.uuid, o_meta.uuid, "{label}");
                assert_eq!(desc.metric_type, o_idx.metric_type(), "{label}");
                assert_eq!(
                    (
                        std::mem::discriminant(&desc.sub_index_type),
                        desc.quantization_type,
                    ),
                    (
                        std::mem::discriminant(&o_idx.sub_index_type().0),
                        o_idx.sub_index_type().1,
                    ),
                    "{label}"
                );
                assert_eq!(desc.num_rows, o_idx.num_rows(), "{label}");
                assert_eq!(
                    desc.num_partitions,
                    o_idx.ivf_model().num_partitions(),
                    "{label}"
                );
                for p in 0..desc.num_partitions {
                    assert_eq!(
                        desc.partition_size(p),
                        o_idx.partition_size(p),
                        "partition {p} size mismatch for {label}"
                    );
                }
                // Check fresh_vector_segment_params parity both with & without index_details.
                let mut no_details = meta.clone();
                no_details.index_details = None;
                let d_params =
                    fresh_vector_segment_params_from_descriptor(&no_details, desc).unwrap();
                let o_params = fresh_vector_segment_params(&no_details, o_idx.as_ref()).unwrap();
                assert_eq!(d_params.metric_type, o_params.metric_type, "{label}");
                assert_eq!(d_params.index_type(), o_params.index_type(), "{label}");
            }
        }
    }

    #[tokio::test]
    async fn test_persistent_cache_zero_ram_promotion_and_partial_hit() {
        let dir = TempStrDir::default();
        let dim = 32;
        let mut ds = make_f32_dataset(&dir, 300, dim, [7; 32]).await;
        let params = VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            IvfBuildParams::new(4),
            RQBuildParams {
                num_bits: 4,
                rotation_type: RQRotationType::Fast,
                rotation: None,
            },
        );
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        append_f32(&mut ds, 150, dim, [8; 32]).await;
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let index_backend = Arc::new(PersistentTrackingBackend::default());
        let meta_backend = Arc::new(PersistentTrackingBackend::default());
        let session = Arc::new(Session::with_cache_backends(
            CacheSpec::Backend(index_backend.clone()),
            CacheSpec::Backend(meta_backend.clone()),
            Default::default(),
        ));
        let warm_ds = DatasetBuilder::from_uri(&dir)
            .with_session(session.clone())
            .load()
            .await
            .unwrap();

        // Populate caches via normal query-style open.
        let logical = warm_ds
            .open_logical_vector_index_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        drop(logical);

        // Move IvfStateEntryBox entries from RAM to persistent disk tier so they are
        // persistent-only (NOT resident in RAM), while keeping a sentinel query entry in RAM.
        let codec = CacheCodec::from_impl::<IvfStateEntryBox>();
        let moved = index_backend.move_ram_to_disk_with_codec(codec);
        assert!(
            moved >= 2,
            "expected >= 2 IvfIndexState entries moved to disk, got {moved}"
        );

        let sentinel_key = InternalCacheKey::from_bytes([0x42u8; 16]);
        index_backend
            .ram
            .lock()
            .unwrap()
            .insert(sentinel_key, Arc::new(42u64) as CacheEntry);

        // Case A: Persistent-only IvfIndexState + RESIDENT FileMetadataCacheKey.
        let ram_len_before = index_backend.ram.lock().unwrap().len();
        index_backend.reset_counters();
        meta_backend.reset_counters();
        reset_descriptor_probe_stats();
        let probed_a = warm_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        let desc_refs_a: Vec<&PhysicalVectorSegmentDescriptor> =
            probed_a.iter().map(|(_, d)| d).collect();
        let compat_a = check_vector_descriptors_compatibility(&warm_ds, &desc_refs_a, "test")
            .await
            .unwrap();
        assert_eq!(compat_a, VectorSegmentCompatibility::SharedModel);
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(
            index_backend.disk_promoting_gets.load(Ordering::SeqCst),
            0,
            "descriptor probe/compare must never promote persistent IvfIndexState via get()"
        );
        assert_eq!(
            index_backend.ram_inserts.load(Ordering::SeqCst),
            0,
            "descriptor probe/compare must admit/promote 0 entries into index RAM cache"
        );
        assert_eq!(
            index_backend.ram.lock().unwrap().len(),
            ram_len_before,
            "index RAM cache entry count must remain unchanged"
        );
        assert_eq!(
            meta_backend.ram_inserts.load(Ordering::SeqCst),
            0,
            "descriptor probe/compare must admit/promote 0 entries into metadata RAM cache"
        );
        assert!(
            index_backend.resident_gets.load(Ordering::SeqCst) >= 2,
            "expected resident-only peeks against index_cache without persistent disk decode"
        );
        assert_eq!(
            index_backend.disk_deserializations.load(Ordering::SeqCst),
            0,
            "persistent-only IvfIndexState must never be deserialized from disk"
        );
        assert!(
            index_backend
                .ram
                .lock()
                .unwrap()
                .contains_key(&sentinel_key),
            "sentinel query entry must remain resident"
        );

        // Case B: Persistent-only IvfIndexState + MISSING FileMetadataCacheKey
        // (`FileMetadataCacheKey` has no persistence codec).
        meta_backend.clear().await;
        index_backend.reset_counters();
        meta_backend.reset_counters();
        reset_descriptor_probe_stats();
        let probed_b = warm_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        let desc_refs_b: Vec<&PhysicalVectorSegmentDescriptor> =
            probed_b.iter().map(|(_, d)| d).collect();
        let compat_b = check_vector_descriptors_compatibility(&warm_ds, &desc_refs_b, "test")
            .await
            .unwrap();
        assert_eq!(compat_b, VectorSegmentCompatibility::SharedModel);
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(index_backend.disk_promoting_gets.load(Ordering::SeqCst), 0);
        assert_eq!(index_backend.ram_inserts.load(Ordering::SeqCst), 0);
        assert_eq!(index_backend.ram.lock().unwrap().len(), ram_len_before);
        assert_eq!(meta_backend.ram_inserts.load(Ordering::SeqCst), 0);
        assert!(
            index_backend
                .ram
                .lock()
                .unwrap()
                .contains_key(&sentinel_key)
        );

        // Case C: Tier-2 inspection fallback must ALSO cause 0 RAM promotions/admissions.
        index_backend.reset_counters();
        meta_backend.reset_counters();
        let seg_meta = &probed_b[0].0;
        let idx = warm_ds
            .open_vector_index_from_metadata_for_inspection(
                "vector",
                seg_meta,
                None,
                OpenPurpose::Maintenance,
            )
            .await
            .unwrap();
        drop(idx);
        assert_eq!(
            index_backend.disk_promoting_gets.load(Ordering::SeqCst),
            0,
            "Tier-2 inspection must never promote persistent IvfIndexState via get()"
        );
        assert_eq!(
            index_backend.ram_inserts.load(Ordering::SeqCst),
            0,
            "Tier-2 inspection must never admit into index cache"
        );
        assert_eq!(index_backend.ram.lock().unwrap().len(), ram_len_before);
        assert_eq!(
            meta_backend.ram_inserts.load(Ordering::SeqCst),
            0,
            "Tier-2 inspection must never admit into metadata cache"
        );
    }

    #[tokio::test]
    async fn test_exact_centroid_and_quantizer_equality_anti_collision() {
        // 1) Verify +0.0/-0.0 and NaN parity between Arrow ArrayData::eq and raw bytes.
        let make_fsl = |vals: Vec<f32>| {
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 2).unwrap()
        };
        let pos_zero = make_fsl(vec![0.0f32, 1.0]);
        let neg_zero = make_fsl(vec![-0.0f32, 1.0]);
        let nan_a = make_fsl(vec![f32::NAN, 1.0]);
        let nan_b = make_fsl(vec![f32::NAN, 1.0]);
        let pos_bytes: Vec<u8> = [0.0f32, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let neg_bytes: Vec<u8> = [-0.0f32, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let nan_a_bytes: Vec<u8> = [f32::NAN, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let nan_b_bytes: Vec<u8> = [f32::NAN, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        assert_eq!(
            pos_zero.to_data() == neg_zero.to_data(),
            pos_bytes == neg_bytes
        );
        assert_eq!(
            nan_a.to_data() == nan_b.to_data(),
            nan_a_bytes == nan_b_bytes
        );

        // 2) Verify multi-chunk (> 8 MiB) exact comparison detects a 1-byte flip in chunk 2.
        let dir = TempStrDir::default();
        let mut ds = make_f32_dataset(&dir, 64, 16, [11; 32]).await;
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
        )
        .await
        .unwrap();
        let segs = ds.load_indices().await.unwrap();
        let seg_meta = &segs[0];
        let store = ds.storage_for_index(seg_meta).await.unwrap();
        let chunk_test_len = (MAX_CENTROID_CHUNK_BYTES as usize) + 4096;
        let payload_a = vec![0x5Au8; chunk_test_len];
        let mut payload_b = payload_a.clone();
        let p_a = ds.table_state.base.clone().join("_test_chunk_a.bin");
        let p_b = ds.table_state.base.clone().join("_test_chunk_b.bin");
        store.put(&p_a, &payload_a).await.unwrap();
        store.put(&p_b, &payload_b).await.unwrap();

        let loc_a = FileRangeLocator {
            path: p_a.clone(),
            range: 0..chunk_test_len as u64,
            known_file_size: Some(chunk_test_len as u64),
            base_id: None,
        };
        let loc_b = FileRangeLocator {
            path: p_b.clone(),
            range: 0..chunk_test_len as u64,
            known_file_size: Some(chunk_test_len as u64),
            base_id: None,
        };
        assert!(
            compare_file_ranges_chunked(&ds, seg_meta, &loc_a, seg_meta, &loc_b)
                .await
                .unwrap()
        );
        // Flip 1 bit in chunk 2 (past 8 MiB boundary).
        payload_b[chunk_test_len - 1] ^= 0x01;
        store.put(&p_b, &payload_b).await.unwrap();
        assert!(
            !compare_file_ranges_chunked(&ds, seg_meta, &loc_a, seg_meta, &loc_b)
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_packed_vs_unpacked_rq_same_model_and_selection_params_rotation() {
        let dir = TempStrDir::default();
        let dim = 32;
        let mut ds = make_f32_dataset(&dir, 300, dim, [21; 32]).await;
        let params = VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            IvfBuildParams::new(4),
            RQBuildParams {
                num_bits: 4,
                rotation_type: RQRotationType::Fast,
                rotation: None,
            },
        );
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        append_f32(&mut ds, 150, dim, [22; 32]).await;
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let cold_session = Arc::new(Session::new(0, 0, Default::default()));
        let cold_ds = DatasetBuilder::from_uri(&dir)
            .with_session(cold_session)
            .load()
            .await
            .unwrap();

        let probed = cold_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        assert_eq!(probed.len(), 2);

        // Verify `selection_params_from_descriptor` preserves the exact original RQ rotation
        // (including `packed` and `fast_rotation_signs`).
        let (newest_meta, newest_desc) = probed.last().unwrap();
        let sel_params = selection_params_from_descriptor(&cold_ds, newest_meta, newest_desc)
            .await
            .unwrap();
        let logical = cold_ds
            .open_logical_vector_index_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        let (_, newest_idx) = logical.iter().last().unwrap();
        let oracle_rq: RabitQuantizer = newest_idx.quantizer().try_into().unwrap();
        let mut found_rq = false;
        for stage in &sel_params.stages {
            if let StageParams::RQ(rq) = stage {
                found_rq = true;
                let rot = rq
                    .rotation
                    .as_ref()
                    .expect("selection_params must preserve RQ rotation");
                assert_eq!(rot.packed, oracle_rq.metadata_ref().packed);
                assert_eq!(rot.rotation_type, oracle_rq.metadata_ref().rotation_type);
                assert_eq!(
                    rot.fast_rotation_signs,
                    oracle_rq.metadata_ref().fast_rotation_signs
                );
                assert_eq!(rot.code_dim, oracle_rq.metadata_ref().code_dim);
            }
        }
        assert!(found_rq, "expected StageParams::RQ in selection_params");

        // Verify that NormalizedQuantizerSummary::Rabit ignores `packed` difference
        // (matching `RabitQuantizer::metadata(None)` which sets `packed = false`).
        let mut unpacked_meta = oracle_rq.metadata_ref().clone();
        unpacked_meta.packed = false;
        let mut packed_meta = oracle_rq.metadata_ref().clone();
        packed_meta.packed = true;
        let q_unpacked = RabitQuantizer::from_metadata(&unpacked_meta, MetricType::L2).unwrap();
        let q_packed = RabitQuantizer::from_metadata(&packed_meta, MetricType::L2).unwrap();
        assert!(shared_quantizer_model(&q_unpacked, &q_packed));
        let s_unpacked = normalized_quantizer_summary_from_quantizer(&q_unpacked, None);
        let s_packed = normalized_quantizer_summary_from_quantizer(&q_packed, None);
        let mut d0 = probed[0].1.clone();
        let mut d1 = probed[1].1.clone();
        d0.quantizer_summary = s_unpacked;
        d1.quantizer_summary = s_packed;
        assert!(
            descriptors_share_quantizer(&cold_ds, &d0, &d1)
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_dormant_segment_corrupt_error_surfaces_in_planning() {
        let dir = TempStrDir::default();
        // Use 128d * 16 partitions = 8 KiB centroids so `index.idx` exceeds
        // the 4 KiB native local direct-read threshold (`lance-io/src/local.rs`).
        let dim = 128;
        let make_batch = |start_id: i32, rows: usize, seed: [u8; 32]| {
            let ids = arrow_array::Int32Array::from_iter_values(start_id..start_id + rows as i32);
            let values = generate_random_array_with_seed::<Float32Type>(rows * dim, seed);
            let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("vector", fsl.data_type().clone(), false),
            ]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap();
            RecordBatchIterator::new(vec![Ok(batch)], schema)
        };

        let mut ds = Dataset::write(
            make_batch(0, 200, [31; 32]),
            &dir,
            Some(WriteParams {
                max_rows_per_file: 200,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::ivf_flat(16, MetricType::L2),
            true,
        )
        .await
        .unwrap();
        ds.append(
            make_batch(200, 200, [32; 32]),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 200,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        // Delete every row of fragment 0 so fragment 0 is dropped, then keep
        // segment 0 registered alongside live segment 1 so segment 0 is
        // genuinely classified as dormant by `partition_dormant_vector_segments`.
        let segs_before = ds.load_indices().await.unwrap();
        assert_eq!(segs_before.len(), 2);
        let seg0 = segs_before[0].clone();
        ds.delete("id < 200").await.unwrap();
        assert!(
            !ds.get_fragments().iter().any(|f| f.id() == 0),
            "fragment 0 must be deleted so segment 0 is genuinely dormant"
        );
        let tx = lance_table::transaction::Transaction::new(
            ds.manifest.version,
            lance_table::transaction::Operation::CreateIndex {
                new_indices: vec![seg0.clone()],
                removed_indices: vec![],
            },
            None,
        );
        let ds = crate::dataset::CommitBuilder::new(Arc::new(ds))
            .execute(tx)
            .await
            .unwrap();
        let segs = ds.load_indices().await.unwrap();
        assert_eq!(segs.len(), 2);
        let seg_refs: Vec<&TableIndexMetadata> = segs.iter().collect();
        let (live_segs, dormant_segs) =
            crate::index::append::partition_dormant_vector_segments(&ds, &seg_refs, None);
        assert_eq!(live_segs.len(), 1);
        assert_eq!(dormant_segs.len(), 1);
        assert_eq!(dormant_segs[0].uuid, seg0.uuid);

        // Warm BOTH `IvfIndexState` (RAM) and `FileMetadataCacheKey` (RAM),
        // then delete dormant segment 0's `> 4 KiB` `index.idx` (leaving
        // `auxiliary.idx` intact).
        let index_backend = Arc::new(PersistentTrackingBackend::default());
        let meta_backend = Arc::new(PersistentTrackingBackend::default());
        let warm_session = Arc::new(Session::with_cache_backends(
            CacheSpec::Backend(index_backend.clone()),
            CacheSpec::Backend(meta_backend.clone()),
            Default::default(),
        ));
        let warm_ds = DatasetBuilder::from_uri(&dir)
            .with_session(warm_session)
            .load()
            .await
            .unwrap();
        let logical = warm_ds
            .open_logical_vector_index_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        drop(logical);

        let store = warm_ds.storage_for_index(&seg0).await.unwrap();
        let index_path = warm_ds
            .indice_files_dir(&seg0)
            .unwrap()
            .join(seg0.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let index_size = store.size(&index_path).await.unwrap();
        assert!(
            index_size > 4096,
            "dormant index.idx must exceed 4 KiB local open threshold (got {index_size}B)"
        );
        store.delete(&index_path).await.unwrap();

        // 1a) Both caches WARM (do NOT clear `meta_backend`): Tier-0 must still
        //     invoke `scheduler.open_file` -> `File::open` and fail immediately,
        //     matching `open_reader_cached` (`v2.rs:1673-1675`).
        index_backend.reset_counters();
        meta_backend.reset_counters();
        let warm_both_err = warm_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await;
        assert!(
            warm_both_err.is_err(),
            "warm Tier-0 hit with cached file metadata must still fail when local >4 KiB index.idx is missing"
        );
        assert_eq!(index_backend.disk_promoting_gets.load(Ordering::SeqCst), 0);
        assert_eq!(index_backend.ram_inserts.load(Ordering::SeqCst), 0);
        assert_eq!(meta_backend.ram_inserts.load(Ordering::SeqCst), 0);

        // 1b) Persistent-only `IvfIndexState` + evicted `FileMetadataCacheKey`:
        //     must also fail immediately with 0 disk deserializations & 0 RAM writes.
        let moved =
            index_backend.move_ram_to_disk_with_codec(CacheCodec::from_impl::<IvfStateEntryBox>());
        assert!(moved >= 2);
        meta_backend.clear().await;
        index_backend.reset_counters();
        meta_backend.reset_counters();
        let persistent_probe_err = warm_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await;
        assert!(
            persistent_probe_err.is_err(),
            "persistent-only state with evicted file metadata must fail when index.idx is missing on dormant segment"
        );
        assert_eq!(
            index_backend.disk_deserializations.load(Ordering::SeqCst),
            0
        );
        assert_eq!(index_backend.disk_promoting_gets.load(Ordering::SeqCst), 0);
        assert_eq!(index_backend.ram_inserts.load(Ordering::SeqCst), 0);
        assert_eq!(meta_backend.ram_inserts.load(Ordering::SeqCst), 0);

        // 2) Cold cache planning (both unsplit & split) must also fail on dormant segment 0.
        let cold_session = Arc::new(Session::new(0, 0, Default::default()));
        let cold_ds = DatasetBuilder::from_uri(&dir)
            .with_session(cold_session)
            .load()
            .await
            .unwrap();

        let unsplit_err = plan_optimize_indices(&cold_ds, &OptimizeOptions::default()).await;
        assert!(
            unsplit_err.is_err(),
            "unsplit planning must surface missing index.idx on genuinely dormant segment"
        );
        let split_err = plan_optimize_indices(
            &cold_ds,
            &OptimizeOptions::append().max_rows_per_segment(Some(100)),
        )
        .await;
        assert!(
            split_err.is_err(),
            "split planning must surface missing index.idx on genuinely dormant segment"
        );
    }

    #[tokio::test]
    async fn test_structural_validation_rejects_corrupt_rq_and_hnsw() {
        // 1) IVF_RQ RawQuery with corrupted fast_rotation_signs in auxiliary.idx must fail probe.
        let dir = TempStrDir::default();
        let dim = 32;
        let mut ds = make_f32_dataset(&dir, 200, dim, [41; 32]).await;
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::with_ivf_rq_params(
                MetricType::L2,
                IvfBuildParams::new(2),
                RQBuildParams {
                    num_bits: 4,
                    rotation_type: RQRotationType::Fast,
                    rotation: None,
                },
            ),
            true,
        )
        .await
        .unwrap();

        let seg = ds.load_indices().await.unwrap()[0].clone();
        let store = ds.storage_for_index(&seg).await.unwrap();
        let aux_path = ds
            .indice_files_dir(&seg)
            .unwrap()
            .join(seg.uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        // Overwrite `auxiliary.idx` with a valid Lance v2 file whose STORAGE_METADATA_KEY has
        // invalid `fast_rotation_signs` (missing signs for Fast rotation).
        let mut bad_meta = HashMap::new();
        bad_meta.insert(DISTANCE_TYPE_KEY.to_string(), "l2".to_string());
        bad_meta.insert(IVF_METADATA_KEY.to_string(), "1".to_string());
        let bad_rq = RabitQuantizationMetadata {
            rotate_mat: None,
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Fast,
            code_dim: 32,
            num_bits: 4,
            packed: true,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        bad_meta.insert(
            STORAGE_METADATA_KEY.to_string(),
            serde_json::to_string(&vec![serde_json::to_string(&bad_rq).unwrap()]).unwrap(),
        );
        let arrow_schema = Arc::new(
            ArrowSchema::new(vec![Field::new("_rowid", DataType::UInt64, true)])
                .with_metadata(bad_meta),
        );
        let lance_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
        let writer_out = store.create(&aux_path).await.unwrap();
        let mut writer = lance_file::versions::v2_0::create_writer(
            writer_out,
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        let ivf_bytes = pb::Ivf {
            offsets: vec![0, 0],
            lengths: vec![0, 0],
            ..Default::default()
        }
        .encode_to_vec();
        writer
            .add_global_buffer(Bytes::from(ivf_bytes))
            .await
            .unwrap();
        writer.finish().await.unwrap();

        let cold_session = Arc::new(Session::new(0, 0, Default::default()));
        let cold_ds = DatasetBuilder::from_uri(&dir)
            .with_session(cold_session)
            .load()
            .await
            .unwrap();
        let mut seg_no_files = seg.clone();
        seg_no_files.files = None;
        reset_descriptor_probe_stats();
        let err = probe_vector_segment_descriptor(
            &cold_ds,
            "vector",
            &seg_no_files,
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .expect_err("probe must reject IVF_RQ RawQuery missing fast_rotation_signs");
        assert_eq!(descriptor_full_opens(), 0);
        assert!(
            err.to_string().contains("fast_rotation_signs"),
            "unexpected error: {err}"
        );

        // 2) HNSW index.idx missing required HNSW columns must fail projection validation.
        let dir2 = TempStrDir::default();
        let mut ds2 = make_f32_dataset(&dir2, 200, dim, [42; 32]).await;
        ds2.create_index(
            &["vector"],
            IndexType::Vector,
            Some("hnsw_idx".to_string()),
            &VectorIndexParams::ivf_hnsw(
                MetricType::L2,
                IvfBuildParams::new(2),
                HnswBuildParams::default(),
            ),
            true,
        )
        .await
        .unwrap();
        let seg2 = ds2.load_indices().await.unwrap()[0].clone();
        let store2 = ds2.storage_for_index(&seg2).await.unwrap();
        let idx_path2 = ds2
            .indice_files_dir(&seg2)
            .unwrap()
            .join(seg2.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let mut bad_idx_meta = HashMap::new();
        bad_idx_meta.insert(
            INDEX_METADATA_SCHEMA_KEY.to_string(),
            serde_json::to_string(&lance_index::IndexMetadata {
                index_type: "IVF_HNSW_FLAT".to_string(),
                distance_type: "l2".to_string(),
            })
            .unwrap(),
        );
        bad_idx_meta.insert(IVF_METADATA_KEY.to_string(), "1".to_string());
        bad_idx_meta.insert(
            HNSW::metadata_key().to_string(),
            serde_json::to_string(&vec![String::new(), String::new()]).unwrap(),
        );
        // Deliberately omit HNSW required columns (`__neighbors`, `__vector_id`, etc.).
        let bad_idx_schema = Arc::new(
            ArrowSchema::new(vec![Field::new("unrelated_col", DataType::UInt64, true)])
                .with_metadata(bad_idx_meta),
        );
        let lance_idx_schema =
            lance_core::datatypes::Schema::try_from(bad_idx_schema.as_ref()).unwrap();
        let writer_out2 = store2.create(&idx_path2).await.unwrap();
        let mut writer2 = lance_file::versions::v2_0::create_writer(
            writer_out2,
            lance_idx_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        let ivf_bytes2 = pb::Ivf {
            offsets: vec![0, 0],
            lengths: vec![0, 0],
            ..Default::default()
        }
        .encode_to_vec();
        writer2
            .add_global_buffer(Bytes::from(ivf_bytes2))
            .await
            .unwrap();
        writer2.finish().await.unwrap();

        let cold_session2 = Arc::new(Session::new(0, 0, Default::default()));
        let cold_ds2 = DatasetBuilder::from_uri(&dir2)
            .with_session(cold_session2)
            .load()
            .await
            .unwrap();
        let mut seg2_no_files = seg2.clone();
        seg2_no_files.files = None;
        reset_descriptor_probe_stats();
        let err2 = probe_vector_segment_descriptor(
            &cold_ds2,
            "vector",
            &seg2_no_files,
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .expect_err("probe must reject HNSW index.idx missing required columns");
        assert_eq!(descriptor_full_opens(), 0);
        assert!(
            !err2.to_string().contains("failed to fill whole buffer"),
            "unexpected IO error instead of HNSW schema projection error: {err2}"
        );
    }

    #[tokio::test]
    async fn test_three_planning_sites_zero_full_opens() {
        let dir = TempStrDir::default();
        let dim = 32;
        let mut ds = make_f32_dataset(&dir, 300, dim, [51; 32]).await;
        let params = VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            IvfBuildParams::new(4),
            RQBuildParams {
                num_bits: 4,
                rotation_type: RQRotationType::Fast,
                rotation: None,
            },
        );
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        for i in 0..4u8 {
            append_f32(&mut ds, 150, dim, [52 + i; 32]).await;
            ds.optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        // Add one more unindexed fragment for split append planning.
        let mut ds_with_unindexed = ds.clone();
        append_f32(&mut ds_with_unindexed, 150, dim, [99; 32]).await;

        // 1) Unsplit steady-state planning (`unsplit_index_needs_rewrite`).
        let cold1 = DatasetBuilder::from_uri(&dir)
            .with_version(ds.manifest.version)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap();
        reset_descriptor_probe_stats();
        let _unsplit = plan_optimize_indices(&cold1, &OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(descriptor_max_live_indices(), 0);

        // 2) Split planning (`plan_split_vector_index`) with absorb + retrain.
        let cold2 = DatasetBuilder::from_uri(&dir)
            .with_version(ds_with_unindexed.manifest.version)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap();
        reset_descriptor_probe_stats();
        let _split = plan_optimize_indices(
            &cold2,
            &OptimizeOptions::merge(2).max_rows_per_segment(Some(200)),
        )
        .await
        .unwrap();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(descriptor_max_live_indices(), 0);

        // 3) Consolidation planning (`consolidate::plan_selection`) — Budgeted + Explicit.
        reset_descriptor_probe_stats();
        let _consolidate = plan_optimize_indices(&cold1, &OptimizeOptions::consolidate(10_000))
            .await
            .unwrap();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(descriptor_max_live_indices(), 0);

        let seg_uuids: Vec<Uuid> = cold1
            .load_indices()
            .await
            .unwrap()
            .iter()
            .map(|s| s.uuid)
            .collect();
        reset_descriptor_probe_stats();
        let _explicit = plan_optimize_indices(
            &cold1,
            &OptimizeOptions::consolidate_selected("vec_idx", seg_uuids),
        )
        .await
        .unwrap();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(descriptor_max_live_indices(), 0);
    }

    #[tokio::test]
    async fn test_descriptor_exact_equality_1ulp_and_different_offsets() {
        let dir = TempStrDir::default();
        let dim = 32;
        let mut ds = make_f32_dataset(&dir, 300, dim, [61; 32]).await;
        let params = VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            IvfBuildParams::new(4),
            RQBuildParams {
                num_bits: 4,
                rotation_type: RQRotationType::Fast,
                rotation: None,
            },
        );
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        // Segment 1 has a different row count so its IVF partition offsets/lengths differ
        // from Segment 0 while sharing the exact same centroids and quantizer.
        append_f32(&mut ds, 123, dim, [62; 32]).await;
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let cold_ds = DatasetBuilder::from_uri(&dir)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap();

        reset_descriptor_probe_stats();
        let probed = cold_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        assert_eq!(probed.len(), 2);
        assert_ne!(
            probed[0].1.partition_lengths, probed[1].1.partition_lengths,
            "segments should have different partition lengths/offsets"
        );
        let desc_refs: Vec<&PhysicalVectorSegmentDescriptor> =
            probed.iter().map(|(_, d)| d).collect();
        assert_eq!(
            check_vector_descriptors_compatibility(&cold_ds, &desc_refs, "test")
                .await
                .unwrap(),
            VectorSegmentCompatibility::SharedModel
        );
        assert_eq!(descriptor_full_opens(), 0);

        // Verify a 1-ULP difference in centroid payload is detected by exact range comparison.
        let seg0 = &probed[0].0;
        let loc0 = probed[0]
            .1
            .centroids_locator
            .as_ref()
            .expect("v2 segment should have centroids_locator");
        let store = cold_ds.storage_for_index(seg0).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let idx_file = scheduler
            .open_file(
                &loc0.path,
                &loc0
                    .known_file_size
                    .map(CachedFileSize::new)
                    .unwrap_or_else(CachedFileSize::unknown),
            )
            .await
            .unwrap();
        let orig = idx_file
            .submit_single(loc0.range.clone(), 0)
            .await
            .unwrap()
            .to_vec();
        assert!(orig.len() >= 4);
        let mut flipped = orig.clone();
        // Flip the least-significant bit of the last float32 (1 ULP change).
        let last = flipped.len() - 4;
        let val = f32::from_le_bytes(flipped[last..last + 4].try_into().unwrap());
        let next = f32::from_bits(val.to_bits() ^ 1);
        flipped[last..last + 4].copy_from_slice(&next.to_le_bytes());

        let mut_path = cold_ds
            .table_state
            .base
            .clone()
            .join("_test_centroids_1ulp.bin");
        store.put(&mut_path, &flipped).await.unwrap();
        let mut d1_mut = probed[1].1.clone();
        d1_mut.centroids_locator = Some(FileRangeLocator {
            path: mut_path,
            range: 0..flipped.len() as u64,
            known_file_size: Some(flipped.len() as u64),
            base_id: None,
        });
        assert_eq!(
            check_vector_descriptors_compatibility(&cold_ds, &[&probed[0].1, &d1_mut], "test")
                .await
                .unwrap(),
            VectorSegmentCompatibility::QueryCompatibleModelsDiffer
        );
    }

    #[tokio::test]
    async fn test_legacy_pq_inline_codebook_and_rq_zero_code_dim() {
        let dir = TempStrDir::default();
        let dim = 16;
        let mut ds = make_f32_dataset(&dir, 300, dim, [71; 32]).await;
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("pq_idx".to_string()),
            &VectorIndexParams::ivf_pq(4, 8, 4, MetricType::Cosine, 2),
            true,
        )
        .await
        .unwrap();
        let cold_ds = DatasetBuilder::from_uri(&dir)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap();
        let probed = cold_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "pq_idx")
            .await
            .unwrap();
        let (meta, desc) = &probed[0];

        // Rewrite a second segment's `auxiliary.idx` to authentic legacy
        // `pq_in_schema` format (`codebook_position = 0`, inline `codebook_tensor`
        // inside `STORAGE_METADATA_KEY`) and verify:
        // 1) Tier-1 probe retains 0 bytes of codebook payload (`DeferredFromAux`).
        // 2) `descriptors_share_quantizer` compares inline-schema vs global-buffer
        //    codebooks identically with 0 Tier-2 opens.
        let logical = cold_ds
            .open_logical_vector_index_for_maintenance("vector", "pq_idx")
            .await
            .unwrap();
        let (_, idx) = logical.iter().next().unwrap();
        let Quantizer::Product(pq) = idx.quantizer() else {
            panic!("expected PQ quantizer");
        };
        let inline_bytes = pb::Tensor::try_from(&pq.codebook).unwrap().encode_to_vec();
        assert!(inline_bytes.len() > 16 * 1024);

        let dir_inline = TempStrDir::default();
        let mut ds_inline = make_f32_dataset(&dir_inline, 300, dim, [72; 32]).await;
        ds_inline
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("pq_idx".to_string()),
                &VectorIndexParams::ivf_pq(4, 8, 4, MetricType::Cosine, 2),
                true,
            )
            .await
            .unwrap();
        let inline_seg = ds_inline.load_indices().await.unwrap()[0].clone();
        let inline_store = ds_inline.storage_for_index(&inline_seg).await.unwrap();
        let inline_aux_path = ds_inline
            .indice_files_dir(&inline_seg)
            .unwrap()
            .join(inline_seg.uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let inline_pq_meta = ProductQuantizationMetadata {
            codebook_position: 0,
            nbits: pq.num_bits,
            num_sub_vectors: pq.num_sub_vectors,
            dimension: pq.dimension,
            codebook: None,
            codebook_tensor: inline_bytes.clone(),
            transposed: true,
        };
        let mut aux_kv = HashMap::new();
        aux_kv.insert(DISTANCE_TYPE_KEY.to_string(), "cosine".to_string());
        aux_kv.insert(IVF_METADATA_KEY.to_string(), "1".to_string());
        aux_kv.insert(
            STORAGE_METADATA_KEY.to_string(),
            serde_json::to_string(&vec![serde_json::to_string(&inline_pq_meta).unwrap()]).unwrap(),
        );
        let aux_schema = lance_core::datatypes::Schema::try_from(
            &ArrowSchema::new(vec![Field::new("_rowid", DataType::UInt64, true)])
                .with_metadata(aux_kv),
        )
        .unwrap();
        let aux_out = inline_store.create(&inline_aux_path).await.unwrap();
        let mut aux_writer = lance_file::versions::v2_0::create_writer(
            aux_out,
            aux_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        let ivf_buf = pb::Ivf {
            offsets: vec![0, 0, 0, 0],
            lengths: vec![0, 0, 0, 0],
            ..Default::default()
        }
        .encode_to_vec();
        aux_writer
            .add_global_buffer(Bytes::from(ivf_buf))
            .await
            .unwrap();
        aux_writer.finish().await.unwrap();

        let cold_inline_ds = DatasetBuilder::from_uri(&dir_inline)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap();
        let mut inline_seg_no_files = inline_seg.clone();
        inline_seg_no_files.files = None;
        reset_descriptor_probe_stats();
        let inline_desc = probe_vector_segment_descriptor(
            &cold_inline_ds,
            "vector",
            &inline_seg_no_files,
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
        assert_eq!(descriptor_full_opens(), 0);
        assert!(
            matches!(
                inline_desc.quantizer_summary,
                NormalizedQuantizerSummary::Product {
                    codebook_source: QuantizerBufferSource::DeferredFromAux,
                    ..
                }
            ),
            "pq_in_schema descriptor must defer codebook reads instead of retaining inline bytes"
        );
        assert!(
            inline_desc.estimated_heap_bytes() < 4096,
            "pq_in_schema descriptor must not retain {}B inline codebook (got {}B)",
            inline_bytes.len(),
            inline_desc.estimated_heap_bytes()
        );
        assert!(
            descriptors_share_quantizer(&cold_inline_ds, &inline_desc, &inline_desc)
                .await
                .unwrap(),
            "pq_in_schema deferred codebook comparison must succeed"
        );
        assert!(
            desc.estimated_heap_bytes() < 4096,
            "unexpected descriptor heap footprint: {} bytes for seg {}",
            desc.estimated_heap_bytes(),
            meta.uuid
        );

        // Verify legacy RQ Matrix `code_dim == 0` backfills cleanly via `parse_buffer`
        // (matching `descriptor.rs` Tier-1) to match explicit `code_dim`.
        let rot_mat = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0f32; dim * dim]),
            dim as i32,
        )
        .unwrap();
        let rot_bytes = Bytes::from(pb::Tensor::try_from(&rot_mat).unwrap().encode_to_vec());
        let mut legacy_rq_meta = RabitQuantizationMetadata {
            rotate_mat: None,
            rotate_mat_position: Some(1),
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: 0,
            num_bits: 1,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        legacy_rq_meta.parse_buffer(rot_bytes).unwrap();
        assert_eq!(legacy_rq_meta.code_dim, dim as u32);
        let modern_rq_meta = RabitQuantizationMetadata {
            rotate_mat: Some(rot_mat),
            rotate_mat_position: Some(1),
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: dim as u32,
            num_bits: 1,
            packed: true,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let q_legacy = RabitQuantizer::from_metadata(&legacy_rq_meta, MetricType::L2).unwrap();
        let q_modern = RabitQuantizer::from_metadata(&modern_rq_meta, MetricType::L2).unwrap();
        assert!(shared_quantizer_model(&q_legacy, &q_modern));
        let s_legacy = normalized_quantizer_summary_from_quantizer(&q_legacy, None);
        let s_modern = normalized_quantizer_summary_from_quantizer(&q_modern, None);
        assert_eq!(s_legacy.quantizer_dim(), dim);
        assert_eq!(s_modern.quantizer_dim(), dim);
    }

    #[tokio::test]
    async fn test_consolidate_budget_breaks_and_descriptor_heap_footprint() {
        let dir = TempStrDir::default();
        let dim = 32;
        let mut ds = make_f32_dataset(&dir, 200, dim, [81; 32]).await;
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::with_ivf_rq_params(
                MetricType::L2,
                IvfBuildParams::new(16),
                RQBuildParams {
                    num_bits: 4,
                    rotation_type: RQRotationType::Fast,
                    rotation: None,
                },
            ),
            true,
        )
        .await
        .unwrap();
        for i in 0..5u8 {
            append_f32(&mut ds, 200, dim, [82 + i; 32]).await;
            ds.optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }

        let cold_ds = DatasetBuilder::from_uri(&dir)
            .with_session(Arc::new(Session::new(0, 0, Default::default())))
            .load()
            .await
            .unwrap();
        let probed = cold_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        let total_desc_bytes: usize = probed.iter().map(|(_, d)| d.estimated_heap_bytes()).sum();
        assert!(
            total_desc_bytes < 16 * 1024,
            "6 descriptors should take < 16 KiB total, got {total_desc_bytes}B"
        );

        // Tight budget (only enough for 2 newest segments = 400 rows).
        reset_descriptor_probe_stats();
        let plan = plan_optimize_indices(&cold_ds, &OptimizeOptions::consolidate(450))
            .await
            .unwrap();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(descriptor_max_live_indices(), 0);
        assert_eq!(plan.merges.len(), 1);
    }

    #[tokio::test]
    async fn test_persistent_large_state_skips_disk_deserialization_during_compare() {
        // Verify that persistent-only `IvfIndexState` entries are NEVER
        // deserialized from disk during either Tier-0 probing or centroid /
        // quantizer comparison — even when `index.idx` and centroids are tiny
        // (`<= 8 MiB`) while `auxiliary.idx` holds a large Matrix-rotation
        // IVF_RQ rotation matrix (e.g., 4096-d -> 64 MiB in production; tested
        // here with 256d * 4 partitions = 4 KiB centroids vs 256 KiB matrix).
        let dir = TempStrDir::default();
        let dim = 256;
        let num_partitions = 4;
        let mut ds = make_f32_dataset(&dir, 300, dim, [91; 32]).await;
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("rq_mat_idx".to_string()),
            &VectorIndexParams::with_ivf_rq_params(
                MetricType::L2,
                IvfBuildParams::new(num_partitions),
                RQBuildParams {
                    num_bits: 1,
                    rotation_type: RQRotationType::Matrix,
                    rotation: None,
                },
            ),
            true,
        )
        .await
        .unwrap();
        append_f32(&mut ds, 300, dim, [92; 32]).await;
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let index_backend = Arc::new(PersistentTrackingBackend::default());
        let meta_backend = Arc::new(PersistentTrackingBackend::default());
        let session = Arc::new(Session::with_cache_backends(
            CacheSpec::Backend(index_backend.clone()),
            CacheSpec::Backend(meta_backend.clone()),
            Default::default(),
        ));
        let warm_ds = DatasetBuilder::from_uri(&dir)
            .with_session(session)
            .load()
            .await
            .unwrap();
        let logical = warm_ds
            .open_logical_vector_index_for_maintenance("vector", "rq_mat_idx")
            .await
            .unwrap();
        drop(logical);
        let moved =
            index_backend.move_ram_to_disk_with_codec(CacheCodec::from_impl::<IvfStateEntryBox>());
        assert!(moved >= 2);

        // Confirm `index.idx` is tiny (well under `MAX_CENTROID_CHUNK_BYTES`)
        // while `auxiliary.idx` carries the much larger dim*dim rotation matrix,
        // and keep `IndexMetadata.files` intact.
        let segs = warm_ds.load_indices().await.unwrap();
        assert_eq!(segs.len(), 2);
        let seg0_files = segs[0].file_size_map();
        let idx_sz = *seg0_files.get(INDEX_FILE_NAME).unwrap();
        let aux_sz = *seg0_files.get(INDEX_AUXILIARY_FILE_NAME).unwrap();
        assert!(
            idx_sz < MAX_CENTROID_CHUNK_BYTES && aux_sz > idx_sz * 10,
            "expected tiny index.idx ({idx_sz}B) paired with much larger matrix-RQ auxiliary.idx ({aux_sz}B)"
        );

        // Probe & compare with persistent-only `IvfIndexState` (both with warm
        // metadata and evicted metadata): ZERO persistent state deserializations!
        for clear_meta in [false, true] {
            if clear_meta {
                meta_backend.clear().await;
            }
            index_backend.reset_counters();
            meta_backend.reset_counters();
            reset_descriptor_probe_stats();
            let probed = warm_ds
                .probe_logical_vector_descriptors_for_maintenance("vector", "rq_mat_idx")
                .await
                .unwrap();
            assert_eq!(probed.len(), 2);
            let refs: Vec<&PhysicalVectorSegmentDescriptor> =
                probed.iter().map(|(_, d)| d).collect();
            let compat = check_vector_descriptors_compatibility(&warm_ds, &refs, "test")
                .await
                .unwrap();
            assert_eq!(compat, VectorSegmentCompatibility::SharedModel);
            assert_eq!(descriptor_full_opens(), 0);
            assert_eq!(
                index_backend.disk_deserializations.load(Ordering::SeqCst),
                0,
                "small centroids + large matrix-RQ auxiliary persistent state must NEVER deserialize IvfIndexState from disk (clear_meta={clear_meta})"
            );
            assert_eq!(index_backend.disk_promoting_gets.load(Ordering::SeqCst), 0);
            assert_eq!(index_backend.ram_inserts.load(Ordering::SeqCst), 0);
            assert_eq!(meta_backend.ram_inserts.load(Ordering::SeqCst), 0);
        }
    }

    #[tokio::test]
    async fn test_warm_tier0_missing_manifest_file_sizes_zero_heads() {
        // Released v3.0.0 vector indices can omit `IndexMetadata.files`.
        // Verify that on a non-local object store (`memory://`, which routes
        // unknown file sizes through `scheduler.rs` -> `storage.size()` /
        // HEAD), warm Tier-0 probing and planning reuse `state.index_file_size()`
        // and `state.aux_file_size()` and issue ZERO HEAD/GET I/O requests.
        let uri = format!("memory://h2_warm_zero_heads_{}", Uuid::new_v4());
        let dim = 32;
        // Both indexed segments must fit in one 200-row output segment.
        let mut ds = make_f32_dataset(&uri, 100, dim, [101; 32]).await;
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::with_ivf_rq_params(
                MetricType::L2,
                IvfBuildParams::new(4),
                RQBuildParams {
                    num_bits: 4,
                    rotation_type: RQRotationType::Fast,
                    rotation: None,
                },
            ),
            true,
        )
        .await
        .unwrap();
        append_f32(&mut ds, 100, dim, [102; 32]).await;
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        // Clear `IndexMetadata.files` on all segments in a persisted manifest
        // to emulate released v3.0.0 manifests lacking file size hints.
        let old_indices: Vec<TableIndexMetadata> = ds.load_indices().await.unwrap().to_vec();
        assert_eq!(old_indices.len(), 2);
        let new_indices: Vec<TableIndexMetadata> = old_indices
            .into_iter()
            .map(|mut seg| {
                seg.files = None;
                seg
            })
            .collect();
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut ds, new_indices).await;
        let warm_ds = ds;

        // Warm both `IvfIndexStateCacheKey` and `FileMetadataCacheKey` in RAM
        // on the committed `memory://` dataset (whose manifest omits `files`).
        let logical = warm_ds
            .open_logical_vector_index_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        drop(logical);
        let segs = warm_ds.load_indices().await.unwrap();
        assert_eq!(segs.len(), 2);
        assert!(
            segs.iter()
                .all(|s| s.files.is_none() && s.file_size_map().is_empty()),
            "segments must lack manifest file sizes"
        );

        // Check split planning first so earlier probes cannot hide its I/O.
        let _ = warm_ds.io_stats_incremental();
        reset_descriptor_probe_stats();
        let split = plan_optimize_indices(
            &warm_ds,
            &OptimizeOptions::merge(2).max_rows_per_segment(Some(200)),
        )
        .await
        .unwrap();
        assert!(split.tasks.is_empty());
        assert_eq!(split.merges.len(), 1);
        let absorbed = &split.merges[0].old_segments;
        assert_eq!(absorbed.len(), 2);
        for segment in segs.iter() {
            assert!(absorbed.iter().any(|s| s.uuid == segment.uuid));
        }
        let split_stats = warm_ds.io_stats_incremental();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(split_stats.read_iops, 0, "split planning: {split_stats:?}");
        assert_eq!(split_stats.read_bytes, 0, "split planning: {split_stats:?}");

        let probed = warm_ds
            .probe_logical_vector_descriptors_for_maintenance("vector", "vec_idx")
            .await
            .unwrap();
        assert_eq!(probed.len(), 2);
        let refs: Vec<&PhysicalVectorSegmentDescriptor> = probed.iter().map(|(_, d)| d).collect();
        assert_eq!(
            check_vector_descriptors_compatibility(&warm_ds, &refs, "test")
                .await
                .unwrap(),
            VectorSegmentCompatibility::SharedModel
        );
        let _unsplit = plan_optimize_indices(&warm_ds, &OptimizeOptions::default())
            .await
            .unwrap();
        let _append = plan_optimize_indices(&warm_ds, &OptimizeOptions::append())
            .await
            .unwrap();
        let _consolidate = plan_optimize_indices(&warm_ds, &OptimizeOptions::consolidate(10_000))
            .await
            .unwrap();

        let stats = warm_ds.io_stats_incremental();
        assert_eq!(descriptor_full_opens(), 0);
        assert_eq!(
            stats.read_iops, 0,
            "warm Tier-0 with missing manifest file sizes must issue 0 HEAD/GET IOPS, got {stats:?}"
        );
        assert_eq!(
            stats.read_bytes, 0,
            "warm Tier-0 with missing manifest file sizes must read 0 bytes, got {stats:?}"
        );
    }
}
