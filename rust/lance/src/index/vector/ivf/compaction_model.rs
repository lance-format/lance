// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Memory-bounded vector segment model inspection and exact merge-group
//! discovery for compaction planning and index remapping.

use std::collections::HashMap;
use std::future::Future;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, FixedSizeListArray};
use arrow_schema::DataType;
use lance_core::cache::LanceCache;
use lance_core::{Error, Result};
use lance_file::reader::{
    BufferDescriptor, FOOTER_LEN, FileReader as V2Reader, FileReaderOptions as V2ReaderOptions,
};
use lance_file::versions::OpenedFileReader;
use lance_index::vector::DISTANCE_TYPE_KEY;
use lance_index::vector::flat::index::{FlatIndex, FlatMetadata};
use lance_index::vector::hnsw::HNSW;
use lance_index::vector::ivf::storage::{IVF_METADATA_KEY, IvfModel};
use lance_index::vector::pq::storage::ProductQuantizationMetadata;
use lance_index::vector::quantizer::QuantizerMetadata;
use lance_index::vector::sq::storage::ScalarQuantizationMetadata;
use lance_index::vector::storage::STORAGE_METADATA_KEY;
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, IndexMetadata, pb,
};
use lance_io::scheduler::{FileScheduler, ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata as TableIndexMetadata;
use prost::Message;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use uuid::Uuid;

use crate::Dataset;
use crate::index::loading::{IvfIndexStateCacheKey, resolve_index_column};
use crate::index::vector::utils::get_vector_type;

/// Byte budget (in KiB) for in-flight compaction centroid payload reads across
/// concurrent segment inspections.
pub const COMPACTION_MODEL_BUDGET_KIB: usize = 48 * 1024;
/// Upper bound on concurrent segment inspections during compaction merge-group
/// discovery.
pub const COMPACTION_MODEL_MAX_CONCURRENCY: usize = 16;
const COMPACTION_SMALL_INDEX_MAX_BYTES: u64 = 16 * 1024 * 1024;
const COMPACTION_HEADER_READ_BYTES: usize = 8 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum CompactionQuantizer {
    Flat {
        dim: usize,
    },
    Scalar(ScalarQuantizationMetadata),
    /// The codebook is kept as part of a digest, because many segments are
    /// inspected at once. The merge compares the codebooks themselves again.
    Product {
        dim: usize,
        digest: [u8; 32],
    },
}

impl CompactionQuantizer {
    /// `None` if the metadata has no codebook, so nothing shows whether two
    /// segments share it.
    pub(super) fn product(metadata: &ProductQuantizationMetadata) -> Option<Self> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&metadata.nbits.to_le_bytes());
        hasher.update(&(metadata.num_sub_vectors as u64).to_le_bytes());
        hasher.update(&hash_fixed_size_list(metadata.codebook.as_ref()?));
        Some(Self::Product {
            dim: metadata.dimension,
            digest: hasher.finalize().into(),
        })
    }

    fn dim(&self) -> usize {
        match self {
            Self::Flat { dim } | Self::Product { dim, .. } => *dim,
            Self::Scalar(meta) => meta.dim,
        }
    }

    fn key(&self) -> Option<CompactionQuantizerKey> {
        match self {
            Self::Flat { dim } => Some(CompactionQuantizerKey::Flat { dim: *dim }),
            Self::Scalar(meta) => Some(CompactionQuantizerKey::Scalar {
                dim: meta.dim,
                num_bits: meta.num_bits,
                bounds_start_bits: canonical_f64_bits(meta.bounds.start)?,
                bounds_end_bits: canonical_f64_bits(meta.bounds.end)?,
            }),
            Self::Product { dim, digest } => Some(CompactionQuantizerKey::Product {
                dim: *dim,
                digest: *digest,
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CompactionQuantizerKey {
    Flat {
        dim: usize,
    },
    Scalar {
        dim: usize,
        num_bits: u16,
        bounds_start_bits: u64,
        bounds_end_bits: u64,
    },
    Product {
        dim: usize,
        digest: [u8; 32],
    },
}

fn canonical_f64_bits(value: f64) -> Option<u64> {
    if value.is_nan() {
        None
    } else if value == 0.0 {
        Some(0.0_f64.to_bits())
    } else {
        Some(value.to_bits())
    }
}

#[derive(Debug, Clone)]
pub struct CompactionModelSnapshot {
    pub distance_type: DistanceType,
    pub ivf_dimension: usize,
    pub centroids: Option<FixedSizeListArray>,
    pub quantizer: CompactionQuantizer,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CompactionModelKey {
    index_version: i32,
    distance_type_key: u8,
    dimension: usize,
    quantizer: CompactionQuantizerKey,
    centroids_digest: Option<[u8; 32]>,
}

fn distance_type_key(distance_type: DistanceType) -> u8 {
    match distance_type {
        DistanceType::L2 => 0,
        DistanceType::Cosine => 1,
        DistanceType::Dot => 2,
        DistanceType::Hamming => 3,
    }
}

#[derive(Debug, Clone)]
pub struct CompactionVectorModel {
    index_version: i32,
    distance_type: DistanceType,
    dimension: usize,
    quantizer: CompactionQuantizer,
    centroids: Option<FixedSizeListArray>,
    centroids_digest: Option<[u8; 32]>,
}

impl CompactionVectorModel {
    fn from_snapshot(index_version: i32, snapshot: CompactionModelSnapshot) -> Self {
        let dimension = if snapshot.ivf_dimension != 0 {
            snapshot.ivf_dimension
        } else {
            snapshot.quantizer.dim()
        };
        Self {
            index_version,
            distance_type: snapshot.distance_type,
            dimension,
            quantizer: snapshot.quantizer,
            centroids: snapshot.centroids,
            // Computed lazily only when a segment misses the `active_rep` fast path.
            centroids_digest: None,
        }
    }

    fn key(&mut self) -> Option<CompactionModelKey> {
        let quantizer = self.quantizer.key()?;
        let centroids_digest = if let Some(centroids) = self.centroids.as_ref() {
            Some(
                *self
                    .centroids_digest
                    .get_or_insert_with(|| hash_fixed_size_list(centroids)),
            )
        } else {
            None
        };
        Some(CompactionModelKey {
            index_version: self.index_version,
            distance_type_key: distance_type_key(self.distance_type),
            dimension: self.dimension,
            quantizer,
            centroids_digest,
        })
    }

    fn metadata_matches(&self, other: &CompactionGroupMeta) -> bool {
        self.index_version == other.index_version
            && self.distance_type == other.distance_type
            && self.dimension == other.dimension
            && self.quantizer == other.quantizer
            && self.centroids.is_some() == other.has_centroids
    }
}

fn hash_fixed_size_list(vectors: &FixedSizeListArray) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let list_size = vectors.value_length() as usize;
    hasher.update(&(vectors.len() as u64).to_le_bytes());
    hasher.update(&(vectors.value_length() as i64).to_le_bytes());
    hasher.update(&(vectors.null_count() as u64).to_le_bytes());

    if let DataType::FixedSizeList(field, _) = vectors.data_type() {
        hasher.update(&(field.name().len() as u64).to_le_bytes());
        hasher.update(field.name().as_bytes());
        hasher.update(&[u8::from(field.is_nullable())]);
        let dt_str = format!("{:?}", field.data_type());
        hasher.update(&(dt_str.len() as u64).to_le_bytes());
        hasher.update(dt_str.as_bytes());
        if !field.metadata().is_empty() {
            let mut entries: Vec<_> = field.metadata().iter().collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            hasher.update(&(entries.len() as u64).to_le_bytes());
            for (k, v) in entries {
                hasher.update(&(k.len() as u64).to_le_bytes());
                hasher.update(k.as_bytes());
                hasher.update(&(v.len() as u64).to_le_bytes());
                hasher.update(v.as_bytes());
            }
        } else {
            hasher.update(&0u64.to_le_bytes());
        }
    }

    let slice_start = vectors.offset() * list_size;
    let slice_len = vectors.len() * list_size;
    let sliced_values = vectors.values().slice(slice_start, slice_len);
    let sliced_data = sliced_values.to_data();
    let byte_width = sliced_data.data_type().primitive_width();

    if vectors.null_count() == 0
        && sliced_values.null_count() == 0
        && let Some(width) = byte_width
    {
        let byte_start = sliced_data.offset() * width;
        let byte_end = (sliced_data.offset() + slice_len) * width;
        hasher.update(&sliced_data.buffers()[0].as_slice()[byte_start..byte_end]);
    } else if let Some(width) = byte_width {
        let raw = sliced_data.buffers()[0].as_slice();
        for row in 0..vectors.len() {
            let valid = vectors.is_valid(row);
            hasher.update(&[u8::from(valid)]);
            if valid {
                for j in 0..list_size {
                    let rel_idx = row * list_size + j;
                    let elem_valid = sliced_values.is_valid(rel_idx);
                    hasher.update(&[u8::from(elem_valid)]);
                    if elem_valid {
                        let abs_idx = sliced_data.offset() + rel_idx;
                        let start = abs_idx * width;
                        hasher.update(&raw[start..start + width]);
                    }
                }
            }
        }
    } else {
        // Sound sentinel for non-primitive children; exact ArrayData::eq still
        // decides equality on every digest match.
        hasher.update(&[0u8]);
    }

    *hasher.finalize().as_bytes()
}

fn centroids_array_eq(
    left: Option<&FixedSizeListArray>,
    right: Option<&FixedSizeListArray>,
) -> bool {
    match (left, right) {
        (Some(l), Some(r)) => l.to_data() == r.to_data(),
        (None, None) => true,
        _ => false,
    }
}

#[derive(Debug, Clone)]
pub struct RepCentroidsLocation {
    index_file: Path,
    known_size: Option<u64>,
    ivf_range: Range<u64>,
}

pub enum InspectedCompactionSegment {
    Mergeable(CompactionVectorModel),
    Unmergeable,
}

pub struct InspectedCompactionItem {
    pub segment: InspectedCompactionSegment,
    pub ivf_location: Option<RepCentroidsLocation>,
    _permit: Option<OwnedSemaphorePermit>,
}

impl InspectedCompactionItem {
    fn unmergeable() -> Self {
        Self {
            segment: InspectedCompactionSegment::Unmergeable,
            ivf_location: None,
            _permit: None,
        }
    }

    pub fn into_parts(
        self,
    ) -> (
        InspectedCompactionSegment,
        Option<RepCentroidsLocation>,
        Option<OwnedSemaphorePermit>,
    ) {
        (self.segment, self.ivf_location, self._permit)
    }
}

fn permits_for_bytes(bytes: u64, budget_kib: usize) -> u32 {
    bytes.div_ceil(1024).clamp(1, budget_kib.max(1) as u64) as u32
}

enum ExpectedAuxQuantizer {
    Flat,
    Scalar,
    Product,
    Unmergeable,
}

struct ParsedIndexHeader {
    distance_type: DistanceType,
    ivf_pos: u32,
    ivf_range: Range<u64>,
    expected_quantizer: ExpectedAuxQuantizer,
}

fn parse_index_header(
    dataset: &Dataset,
    column: &str,
    index_meta: &TableIndexMetadata,
    index_schema: &lance_core::datatypes::Schema,
    index_buffers: &[BufferDescriptor],
) -> Result<ParsedIndexHeader> {
    let index_metadata: IndexMetadata = serde_json::from_str(
        index_schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .ok_or_else(|| Error::index("Index Metadata not found".to_owned()))?,
    )?;
    let (field_path, field) = resolve_index_column(dataset.schema(), index_meta, column)?;
    let (_, element_type) = get_vector_type(dataset.schema(), &field_path)?;

    let distance_type = DistanceType::try_from(index_metadata.distance_type.as_str())?;
    let ivf_pos: u32 = index_schema
        .metadata
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{} not found", IVF_METADATA_KEY)))?
        .parse()
        .map_err(|e| Error::index(format!("Failed to decode IVF position: {}", e)))?;
    let ivf_buffer = if ivf_pos > 0 {
        index_buffers.get(ivf_pos as usize)
    } else {
        None
    }
    .ok_or_else(|| {
        Error::index(format!(
            "Invalid IVF global buffer index {} (file has {} global buffers)",
            ivf_pos,
            index_buffers.len()
        ))
    })?;
    let ivf_end = ivf_buffer
        .position
        .checked_add(ivf_buffer.size)
        .ok_or_else(|| Error::index("IVF global buffer range overflow".to_owned()))?;

    let validate_sub_meta = |key: &str| -> Result<()> {
        let sub_meta = index_schema
            .metadata
            .get(key)
            .ok_or_else(|| Error::index(format!("{} not found", key)))?;
        let _: Vec<String> = serde_json::from_str(sub_meta)?;
        Ok(())
    };

    let expected_quantizer = match index_metadata.index_type.as_str() {
        "IVF_FLAT" => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                validate_sub_meta(FlatIndex::metadata_key())?;
                ExpectedAuxQuantizer::Flat
            }
            DataType::UInt8 => {
                validate_sub_meta(FlatIndex::metadata_key())?;
                ExpectedAuxQuantizer::Unmergeable
            }
            _ => {
                return Err(Error::index(format!(
                    "the field type {} is not supported for FLAT index",
                    field.data_type()
                )));
            }
        },
        "IVF_SQ" => {
            validate_sub_meta(FlatIndex::metadata_key())?;
            ExpectedAuxQuantizer::Scalar
        }
        "IVF_PQ" => {
            validate_sub_meta(FlatIndex::metadata_key())?;
            ExpectedAuxQuantizer::Product
        }
        "IVF_RQ" => {
            validate_sub_meta(FlatIndex::metadata_key())?;
            ExpectedAuxQuantizer::Unmergeable
        }
        "IVF_HNSW_FLAT" | "IVF_HNSW_SQ" | "IVF_HNSW_PQ" | "IVF_HNSW_RQ" => {
            validate_sub_meta(HNSW::metadata_key())?;
            ExpectedAuxQuantizer::Unmergeable
        }
        _ => {
            return Err(Error::index(format!(
                "Unsupported index type: {}",
                index_metadata.index_type
            )));
        }
    };

    Ok(ParsedIndexHeader {
        distance_type,
        ivf_pos,
        ivf_range: ivf_buffer.position..ivf_end,
        expected_quantizer,
    })
}

/// The header of an auxiliary file, and the file to read more of it.
struct AuxHeader {
    schema: lance_core::datatypes::Schema,
    buffers: Vec<BufferDescriptor>,
    file: FileScheduler,
}

async fn read_quantizer(
    aux: &AuxHeader,
    index_meta: &TableIndexMetadata,
    expected: ExpectedAuxQuantizer,
) -> Result<Option<CompactionQuantizer>> {
    let AuxHeader {
        schema: aux_schema,
        buffers: aux_buffers,
        file: aux_file,
    } = aux;
    crate::index::vector::check_vector_identity_domain(aux_schema, index_meta)?;

    let _aux_distance_type = DistanceType::try_from(
        aux_schema
            .metadata
            .get(DISTANCE_TYPE_KEY)
            .ok_or_else(|| Error::index(format!("{} not found", DISTANCE_TYPE_KEY)))?
            .as_str(),
    )?;

    let aux_ivf_pos: usize = aux_schema
        .metadata
        .get(IVF_METADATA_KEY)
        .ok_or_else(|| Error::index(format!("{} not found", IVF_METADATA_KEY)))?
        .parse()
        .map_err(|e| Error::index(format!("Failed to decode IVF metadata: {}", e)))?;
    if aux_ivf_pos == 0 || aux_buffers.get(aux_ivf_pos).is_none() {
        return Err(Error::index(format!(
            "Invalid auxiliary IVF global buffer index {} (file has {} global buffers)",
            aux_ivf_pos,
            aux_buffers.len()
        )));
    }

    let mut metadata_strs: Vec<String> = serde_json::from_str(
        aux_schema
            .metadata
            .get(STORAGE_METADATA_KEY)
            .ok_or_else(|| Error::index(format!("{} not found", STORAGE_METADATA_KEY)))?
            .as_str(),
    )?;
    let metadata_str = metadata_strs
        .pop()
        .ok_or_else(|| Error::index("metadata is empty".to_string()))?;

    match expected {
        ExpectedAuxQuantizer::Flat => {
            let metadata: FlatMetadata = serde_json::from_str(&metadata_str)?;
            Ok(Some(CompactionQuantizer::Flat { dim: metadata.dim }))
        }
        ExpectedAuxQuantizer::Scalar => {
            let metadata: ScalarQuantizationMetadata = serde_json::from_str(&metadata_str)?;
            Ok(Some(CompactionQuantizer::Scalar(metadata)))
        }
        ExpectedAuxQuantizer::Product => {
            let mut metadata: ProductQuantizationMetadata = serde_json::from_str(&metadata_str)?;
            let Some(codebook) = metadata
                .buffer_index()
                .and_then(|index| aux_buffers.get(index as usize))
            else {
                return Ok(None);
            };
            let codebook_end = codebook
                .position
                .checked_add(codebook.size)
                .ok_or_else(|| Error::index("PQ codebook range overflow".to_owned()))?;
            // Only the digest outlives this function, so no more codebooks are in
            // memory than segments are inspected at once.
            metadata.parse_buffer(
                aux_file
                    .submit_single(codebook.position..codebook_end, 0)
                    .await?,
            )?;
            Ok(CompactionQuantizer::product(&metadata))
        }
        ExpectedAuxQuantizer::Unmergeable => Ok(None),
    }
}

async fn read_aux_header(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    aux_file: &Path,
    aux_known_size: Option<u64>,
) -> Result<AuxHeader> {
    let reader = storage.open_range_reader(aux_file, aux_known_size).await?;
    let file = scheduler
        .open_reader(reader.into())
        .with_metadata_read_size(COMPACTION_HEADER_READ_BYTES)?;
    let (schema, buffers) = V2Reader::read_schema_and_global_buffers(&file).await?;
    Ok(AuxHeader {
        schema,
        buffers,
        file,
    })
}

fn scheduler_for_index_store(
    dataset: &Dataset,
    storage: &Arc<Storage>,
    default_scheduler: &Arc<ScanScheduler>,
) -> Arc<ScanScheduler> {
    if Arc::ptr_eq(storage, &dataset.table_state.storage) {
        Arc::clone(default_scheduler)
    } else {
        ScanScheduler::new(Arc::clone(storage), SchedulerConfig::max_bandwidth(storage))
    }
}

/// Inspect the merge-model metadata and IVF centroids of one vector index
/// segment without constructing a live `VectorIndex` handle or admitting
/// anything into `Session.index_cache`.
pub async fn inspect_compaction_vector_segment(
    dataset: &Dataset,
    column: &str,
    index_meta: &TableIndexMetadata,
    default_scheduler: &Arc<ScanScheduler>,
    payload_budget: &Arc<Semaphore>,
    budget_kib: usize,
) -> Result<InspectedCompactionItem> {
    if !index_meta.local_fragment_aliases.is_empty() {
        return Err(Error::not_supported(format!(
            "Vector segment {} stores provisional fragment ids",
            index_meta.uuid
        )));
    }

    let uuid = &index_meta.uuid;
    let storage = dataset.storage_for_index(index_meta).await?;
    let index_dir = dataset.indice_files_dir(index_meta)?;
    let index_file = index_dir
        .clone()
        .join(uuid.to_string())
        .join(INDEX_FILE_NAME);

    // RAM-only warm lookup: never reads or promotes from disk-backed cache tiers.
    let state_key = IvfIndexStateCacheKey::new(uuid, &storage.store_prefix, index_file.as_ref());
    if let Some(entry) = dataset.index_cache.get_resident_with_key(&state_key).await {
        return Ok(InspectedCompactionItem {
            segment: match entry.state.compaction_model_snapshot() {
                Some(snapshot) => InspectedCompactionSegment::Mergeable(
                    CompactionVectorModel::from_snapshot(index_meta.index_version, snapshot),
                ),
                None => InspectedCompactionSegment::Unmergeable,
            },
            ivf_location: None,
            _permit: None,
        });
    }

    let scheduler = scheduler_for_index_store(dataset, &storage, default_scheduler);
    let file_sizes = index_meta.file_size_map();
    let index_known_size = file_sizes.get(INDEX_FILE_NAME).copied();
    let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let aux_file = index_dir
        .join(uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);

    // Fast 1-GET path for modern `index.idx` files whose known size fits within
    // the small-file read threshold: pull footer + schema + centroids in a single range read.
    if let Some(index_size) = index_known_size
        && (FOOTER_LEN as u64..=COMPACTION_SMALL_INDEX_MAX_BYTES).contains(&index_size)
    {
        let permit = Arc::clone(payload_budget)
            .acquire_many_owned(permits_for_bytes(index_size, budget_kib))
            .await
            .map_err(|_| Error::internal("compaction model budget semaphore closed".to_owned()))?;

        let io_buffer_size = SchedulerConfig::max_bandwidth(&storage).io_buffer_size_bytes;
        let target = if io_buffer_size > 0 {
            index_size.min(io_buffer_size)
        } else {
            index_size
        };
        let meta_read_size = usize::try_from(target)
            .unwrap_or(usize::MAX)
            .max(FOOTER_LEN);

        let open_index = async {
            let reader = storage
                .open_range_reader(&index_file, Some(index_size))
                .await?;
            let index_scheduler = scheduler
                .open_reader(reader.into())
                .with_metadata_read_size(meta_read_size)?;
            V2Reader::try_open_for_dispatch(
                index_scheduler,
                None,
                Default::default(),
                &LanceCache::no_cache(),
                V2ReaderOptions::default(),
            )
            .await
        };

        let (index_res, aux_res) = if aux_known_size.is_some() {
            let (idx, aux) = tokio::join!(
                open_index,
                read_aux_header(&storage, &scheduler, &aux_file, aux_known_size)
            );
            (idx, Some(aux))
        } else {
            (open_index.await, None)
        };

        match index_res? {
            OpenedFileReader::V1 {
                major_version: 0,
                minor_version: 0..=2,
            } => {
                drop(aux_res);
                drop(permit);
                return Ok(InspectedCompactionItem::unmergeable());
            }
            OpenedFileReader::V1 { .. } => {
                return Err(Error::index(
                    "unsupported index version (maybe need to upgrade your lance version)"
                        .to_owned(),
                ));
            }
            OpenedFileReader::Current(index_reader) => {
                let parsed = parse_index_header(
                    dataset,
                    column,
                    index_meta,
                    index_reader.schema(),
                    &index_reader.metadata().file_buffers,
                )?;
                let aux = match aux_res {
                    Some(res) => res?,
                    None => {
                        read_aux_header(&storage, &scheduler, &aux_file, aux_known_size).await?
                    }
                };
                let Some(quantizer) =
                    read_quantizer(&aux, index_meta, parsed.expected_quantizer).await?
                else {
                    drop(index_reader);
                    drop(permit);
                    return Ok(InspectedCompactionItem::unmergeable());
                };

                let ivf_bytes = index_reader.read_global_buffer(parsed.ivf_pos).await?;
                drop(index_reader);
                let ivf = IvfModel::try_from(pb::Ivf::decode(ivf_bytes)?)?;
                let snapshot = CompactionModelSnapshot {
                    distance_type: parsed.distance_type,
                    ivf_dimension: ivf.dimension(),
                    centroids: ivf.centroids_array().cloned(),
                    quantizer,
                };
                return Ok(InspectedCompactionItem {
                    segment: InspectedCompactionSegment::Mergeable(
                        CompactionVectorModel::from_snapshot(index_meta.index_version, snapshot),
                    ),
                    ivf_location: Some(RepCentroidsLocation {
                        index_file,
                        known_size: Some(index_size),
                        ivf_range: parsed.ivf_range,
                    }),
                    _permit: Some(permit),
                });
            }
        }
    }

    // Two-step range-bounded path for large (> 16 MiB), unknown-size, or short
    // (< FOOTER_LEN) `index.idx` files: inspect header/GBO first, then reserve
    // exact IVF buffer bytes only for mergeable segments.
    let index_reader = storage
        .open_range_reader(&index_file, index_known_size)
        .await?;
    let index_scheduler = scheduler
        .open_reader(index_reader.into())
        .with_metadata_read_size(COMPACTION_HEADER_READ_BYTES)?;

    let (index_res, aux_res) =
        if aux_known_size.is_some() && index_known_size.is_none_or(|s| s >= FOOTER_LEN as u64) {
            let (idx, aux) = tokio::join!(
                V2Reader::read_schema_and_global_buffers(&index_scheduler),
                read_aux_header(&storage, &scheduler, &aux_file, aux_known_size)
            );
            (idx, Some(aux))
        } else {
            (
                V2Reader::read_schema_and_global_buffers(&index_scheduler).await,
                None,
            )
        };

    let (index_schema, index_buffers) = match index_res {
        Ok(ok) => ok,
        Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        }) => {
            drop(aux_res);
            return Ok(InspectedCompactionItem::unmergeable());
        }
        Err(err) => return Err(err),
    };

    let parsed = parse_index_header(dataset, column, index_meta, &index_schema, &index_buffers)?;
    let aux = match aux_res {
        Some(res) => res?,
        None => read_aux_header(&storage, &scheduler, &aux_file, aux_known_size).await?,
    };
    let Some(quantizer) = read_quantizer(&aux, index_meta, parsed.expected_quantizer).await? else {
        return Ok(InspectedCompactionItem::unmergeable());
    };

    let ivf_len = parsed.ivf_range.end.saturating_sub(parsed.ivf_range.start);
    let permit = Arc::clone(payload_budget)
        .acquire_many_owned(permits_for_bytes(ivf_len, budget_kib))
        .await
        .map_err(|_| Error::internal("compaction model budget semaphore closed".to_owned()))?;
    let ivf_bytes = index_scheduler
        .submit_single(parsed.ivf_range.clone(), 0)
        .await?;
    let ivf = IvfModel::try_from(pb::Ivf::decode(ivf_bytes)?)?;
    let snapshot = CompactionModelSnapshot {
        distance_type: parsed.distance_type,
        ivf_dimension: ivf.dimension(),
        centroids: ivf.centroids_array().cloned(),
        quantizer,
    };
    Ok(InspectedCompactionItem {
        segment: InspectedCompactionSegment::Mergeable(CompactionVectorModel::from_snapshot(
            index_meta.index_version,
            snapshot,
        )),
        ivf_location: Some(RepCentroidsLocation {
            index_file,
            known_size: index_known_size,
            ivf_range: parsed.ivf_range,
        }),
        _permit: Some(permit),
    })
}

/// Re-read only a group representative's IVF centroids during interleaved exact
/// verification. Called sequentially by the grouper consumer while the current
/// item's permit may already hold the full input semaphore budget; therefore
/// this function MUST NOT acquire `payload_budget`.
pub async fn read_compaction_centroids_only(
    dataset: &Dataset,
    rep_meta: &TableIndexMetadata,
    rep_location: Option<&RepCentroidsLocation>,
    default_scheduler: &Arc<ScanScheduler>,
) -> Result<Option<FixedSizeListArray>> {
    let uuid = &rep_meta.uuid;
    let storage = dataset.storage_for_index(rep_meta).await?;
    let index_file = match rep_location {
        Some(loc) => loc.index_file.clone(),
        None => dataset
            .indice_files_dir(rep_meta)?
            .join(uuid.to_string())
            .join(INDEX_FILE_NAME),
    };

    // Prefer RAM-resident state if still present (zero I/O, zero disk promotion).
    let state_key = IvfIndexStateCacheKey::new(uuid, &storage.store_prefix, index_file.as_ref());
    if let Some(entry) = dataset.index_cache.get_resident_with_key(&state_key).await {
        return Ok(entry
            .state
            .compaction_model_snapshot()
            .and_then(|snapshot| snapshot.centroids));
    }

    let scheduler = scheduler_for_index_store(dataset, &storage, default_scheduler);
    let ivf_bytes = if let Some(loc) = rep_location {
        let reader = storage
            .open_range_reader(&loc.index_file, loc.known_size)
            .await?;
        let file_scheduler = scheduler.open_reader(reader.into());
        file_scheduler
            .submit_single(loc.ivf_range.clone(), 0)
            .await?
    } else {
        let known_size = rep_meta.file_size_map().get(INDEX_FILE_NAME).copied();
        let reader = storage.open_range_reader(&index_file, known_size).await?;
        let file_scheduler = scheduler
            .open_reader(reader.into())
            .with_metadata_read_size(COMPACTION_HEADER_READ_BYTES)?;
        let (index_schema, index_buffers) =
            V2Reader::read_schema_and_global_buffers(&file_scheduler).await?;
        let ivf_pos: usize = index_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .ok_or_else(|| Error::index(format!("{} not found", IVF_METADATA_KEY)))?
            .parse()
            .map_err(|e| Error::index(format!("Failed to decode IVF position: {}", e)))?;
        let ivf_buffer = if ivf_pos > 0 {
            index_buffers.get(ivf_pos)
        } else {
            None
        }
        .ok_or_else(|| {
            Error::index(format!(
                "Invalid IVF global buffer index {} (file has {} global buffers)",
                ivf_pos,
                index_buffers.len()
            ))
        })?;
        let ivf_end = ivf_buffer
            .position
            .checked_add(ivf_buffer.size)
            .ok_or_else(|| Error::index("IVF global buffer range overflow".to_owned()))?;
        file_scheduler
            .submit_single(ivf_buffer.position..ivf_end, 0)
            .await?
    };

    let ivf = IvfModel::try_from(pb::Ivf::decode(ivf_bytes)?)?;
    Ok(ivf.centroids_array().cloned())
}

struct CompactionGroupMeta {
    index_version: i32,
    distance_type: DistanceType,
    dimension: usize,
    quantizer: CompactionQuantizer,
    has_centroids: bool,
}

impl CompactionGroupMeta {
    fn key_with_digest(&self, centroids_digest: Option<[u8; 32]>) -> Option<CompactionModelKey> {
        Some(CompactionModelKey {
            index_version: self.index_version,
            distance_type_key: distance_type_key(self.distance_type),
            dimension: self.dimension,
            quantizer: self.quantizer.key()?,
            centroids_digest,
        })
    }
}

struct CompactionGroup<R> {
    members: Vec<(usize, Uuid)>,
    meta: Option<CompactionGroupMeta>,
    rep: Option<R>,
    indexed_in_map: bool,
}

struct ActiveRepresentative {
    group_id: usize,
    centroids: Option<FixedSizeListArray>,
    precomputed_digest: Option<[u8; 32]>,
}

/// Incremental exact merge-model grouper that keeps at most one representative
/// centroid array resident at a time while preserving exact `ArrayData::eq`
/// verification and deterministic output ordering.
pub struct CompactionMergeGrouper<R> {
    groups: Vec<CompactionGroup<R>>,
    groups_by_key: HashMap<CompactionModelKey, Vec<usize>>,
    active_rep: Option<ActiveRepresentative>,
    has_mergeable_group: bool,
    had_reload_failure: bool,
}

impl<R: Clone> CompactionMergeGrouper<R> {
    pub fn new() -> Self {
        Self {
            groups: Vec::new(),
            groups_by_key: HashMap::new(),
            active_rep: None,
            has_mergeable_group: false,
            had_reload_failure: false,
        }
    }

    pub fn had_reload_failure(&self) -> bool {
        self.had_reload_failure
    }

    fn ensure_active_rep_indexed(&mut self) {
        let Some(active) = self.active_rep.as_mut() else {
            return;
        };
        let group_id = active.group_id;
        if self.groups[group_id].indexed_in_map {
            return;
        }
        let digest = if let Some(centroids) = active.centroids.as_ref() {
            Some(
                *active
                    .precomputed_digest
                    .get_or_insert_with(|| hash_fixed_size_list(centroids)),
            )
        } else {
            None
        };
        if let Some(key) = self.groups[group_id]
            .meta
            .as_ref()
            .and_then(|meta| meta.key_with_digest(digest))
        {
            self.groups_by_key.entry(key).or_default().push(group_id);
        }
        self.groups[group_id].indexed_in_map = true;
    }

    pub async fn push<F, Fut>(
        &mut self,
        orig_idx: usize,
        segment_id: Uuid,
        segment: InspectedCompactionSegment,
        rep: R,
        mut reload_rep: F,
    ) where
        F: FnMut(R) -> Fut,
        Fut: Future<Output = Result<Option<FixedSizeListArray>>>,
    {
        let mut model = match segment {
            InspectedCompactionSegment::Unmergeable => {
                self.groups.push(CompactionGroup {
                    members: vec![(orig_idx, segment_id)],
                    meta: None,
                    rep: None,
                    indexed_in_map: false,
                });
                return;
            }
            InspectedCompactionSegment::Mergeable(model) => model,
        };

        if model.quantizer.key().is_none() {
            // Non-matchable model (e.g. NaN scalar quantization bounds).
            self.groups.push(CompactionGroup {
                members: vec![(orig_idx, segment_id)],
                meta: None,
                rep: None,
                indexed_in_map: false,
            });
            return;
        }

        // Common fast path (K = 1 or consecutive segments of the same group):
        // compare directly against the resident `active_rep` without paying for
        // a BLAKE3 hash over the centroids.
        let active_group_id = match self.active_rep.as_ref() {
            Some(active) => {
                let meta_matches = self.groups[active.group_id]
                    .meta
                    .as_ref()
                    .is_some_and(|meta| model.metadata_matches(meta));
                if meta_matches
                    && centroids_array_eq(active.centroids.as_ref(), model.centroids.as_ref())
                {
                    self.groups[active.group_id]
                        .members
                        .push((orig_idx, segment_id));
                    return;
                }
                Some(active.group_id)
            }
            None if !self.has_mergeable_group => {
                // First mergeable segment: defer BLAKE3 indexing until a second
                // distinct model arrives.
                let new_group_id = self.groups.len();
                let has_centroids = model.centroids.is_some();
                self.groups.push(CompactionGroup {
                    members: vec![(orig_idx, segment_id)],
                    meta: Some(CompactionGroupMeta {
                        index_version: model.index_version,
                        distance_type: model.distance_type,
                        dimension: model.dimension,
                        quantizer: model.quantizer,
                        has_centroids,
                    }),
                    rep: Some(rep),
                    indexed_in_map: false,
                });
                self.active_rep = Some(ActiveRepresentative {
                    group_id: new_group_id,
                    centroids: model.centroids,
                    precomputed_digest: model.centroids_digest,
                });
                self.has_mergeable_group = true;
                return;
            }
            None => None,
        };

        // Distinct from `active_rep`: lazily index the prior active group into
        // `groups_by_key` before looking up or creating a new group.
        self.ensure_active_rep_indexed();

        let Some(key) = model.key() else {
            self.groups.push(CompactionGroup {
                members: vec![(orig_idx, segment_id)],
                meta: None,
                rep: None,
                indexed_in_map: false,
            });
            return;
        };

        let candidates = self.groups_by_key.get(&key).cloned().unwrap_or_default();
        for group_id in candidates {
            if active_group_id == Some(group_id) {
                // Already compared against `active_rep` above and did not match.
                continue;
            }
            let group_meta_matches = self.groups[group_id]
                .meta
                .as_ref()
                .is_some_and(|meta| model.metadata_matches(meta));
            if !group_meta_matches {
                continue;
            }

            if model.centroids.is_none() {
                self.groups[group_id].members.push((orig_idx, segment_id));
                return;
            }

            // Release the previous representative before re-reading a
            // different group's representative so at most one stays resident.
            self.active_rep = None;
            let Some(group_rep) = self.groups[group_id].rep.clone() else {
                continue;
            };
            let matched = match reload_rep(group_rep).await {
                Ok(rep_centroids) => {
                    let eq = centroids_array_eq(rep_centroids.as_ref(), model.centroids.as_ref());
                    self.active_rep = Some(ActiveRepresentative {
                        group_id,
                        centroids: rep_centroids,
                        precomputed_digest: key.centroids_digest,
                    });
                    eq
                }
                // Fail closed on representative re-read failure: never merge
                // without exact centroid verification.
                Err(_) => {
                    self.had_reload_failure = true;
                    false
                }
            };

            if matched {
                self.groups[group_id].members.push((orig_idx, segment_id));
                return;
            }
        }

        let new_group_id = self.groups.len();
        let has_centroids = model.centroids.is_some();
        self.groups.push(CompactionGroup {
            members: vec![(orig_idx, segment_id)],
            meta: Some(CompactionGroupMeta {
                index_version: model.index_version,
                distance_type: model.distance_type,
                dimension: model.dimension,
                quantizer: model.quantizer,
                has_centroids,
            }),
            rep: Some(rep),
            indexed_in_map: true,
        });
        // Replace active representative so consecutive segments of the same
        // group compare in memory with zero re-reads.
        self.active_rep = None;
        self.active_rep = Some(ActiveRepresentative {
            group_id: new_group_id,
            centroids: model.centroids,
            precomputed_digest: model.centroids_digest,
        });
        self.groups_by_key
            .entry(key)
            .or_default()
            .push(new_group_id);
    }

    pub fn finish(self) -> Vec<Vec<Uuid>> {
        let mut sorted_groups: Vec<Vec<(usize, Uuid)>> = self
            .groups
            .into_iter()
            .filter_map(|mut group| {
                if group.members.is_empty() {
                    return None;
                }
                group.members.sort_unstable_by_key(|(idx, _)| *idx);
                Some(group.members)
            })
            .collect();
        sorted_groups.sort_unstable_by_key(|members| members[0].0);
        sorted_groups
            .into_iter()
            .map(|members| members.into_iter().map(|(_, id)| id).collect())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float32Array;
    use lance_arrow::FixedSizeListArrayExt;

    fn make_f32_centroids(values: &[f32], dim: i32) -> FixedSizeListArray {
        FixedSizeListArray::try_new_from_values(Float32Array::from(values.to_vec()), dim).unwrap()
    }

    #[tokio::test]
    async fn test_compaction_merge_grouper_hash_collision_splits_by_exact_array_data() {
        let c1 = make_f32_centroids(&[1.0, 2.0, 3.0, 4.0], 2);
        let c2 = make_f32_centroids(&[5.0, 6.0, 7.0, 8.0], 2);
        let c1_clone = make_f32_centroids(&[1.0, 2.0, 3.0, 4.0], 2);
        let forced_digest = Some([0x42; 32]);

        let mut m0 = CompactionVectorModel::from_snapshot(
            1,
            CompactionModelSnapshot {
                distance_type: DistanceType::L2,
                ivf_dimension: 2,
                centroids: Some(c1.clone()),
                quantizer: CompactionQuantizer::Flat { dim: 2 },
            },
        );
        m0.centroids_digest = forced_digest;

        let mut m1 = CompactionVectorModel::from_snapshot(
            1,
            CompactionModelSnapshot {
                distance_type: DistanceType::L2,
                ivf_dimension: 2,
                centroids: Some(c2.clone()),
                quantizer: CompactionQuantizer::Flat { dim: 2 },
            },
        );
        m1.centroids_digest = forced_digest;

        let mut m2 = CompactionVectorModel::from_snapshot(
            1,
            CompactionModelSnapshot {
                distance_type: DistanceType::L2,
                ivf_dimension: 2,
                centroids: Some(c1_clone),
                quantizer: CompactionQuantizer::Flat { dim: 2 },
            },
        );
        m2.centroids_digest = forced_digest;

        let id0 = Uuid::new_v4();
        let id1 = Uuid::new_v4();
        let id2 = Uuid::new_v4();
        let reps = HashMap::from([(id0, c1), (id1, c2)]);

        let mut grouper = CompactionMergeGrouper::<Uuid>::new();
        for (orig_idx, id, model) in [(0, id0, m0), (1, id1, m1), (2, id2, m2)] {
            grouper
                .push(
                    orig_idx,
                    id,
                    InspectedCompactionSegment::Mergeable(model),
                    id,
                    |rep_id| {
                        let c = reps.get(&rep_id).cloned();
                        async move { Ok(c) }
                    },
                )
                .await;
        }

        let groups = grouper.finish();
        assert_eq!(groups, vec![vec![id0, id2], vec![id1]]);
    }

    #[tokio::test]
    async fn test_compaction_merge_grouper_rep_reload_error_fails_closed() {
        let ca = make_f32_centroids(&[1.0, 0.0, 0.0, 1.0], 2);
        let cb = make_f32_centroids(&[9.0, 9.0, 8.0, 8.0], 2);

        let make_model = |c: FixedSizeListArray| {
            CompactionVectorModel::from_snapshot(
                1,
                CompactionModelSnapshot {
                    distance_type: DistanceType::L2,
                    ivf_dimension: 2,
                    centroids: Some(c),
                    quantizer: CompactionQuantizer::Flat { dim: 2 },
                },
            )
        };

        let id_a0 = Uuid::new_v4();
        let id_b0 = Uuid::new_v4();
        let id_a1 = Uuid::new_v4();

        let mut grouper = CompactionMergeGrouper::<Uuid>::new();
        grouper
            .push(
                0,
                id_a0,
                InspectedCompactionSegment::Mergeable(make_model(ca.clone())),
                id_a0,
                |_| async { Ok(None) },
            )
            .await;
        // Evicts active_rep (group A) by introducing group B.
        grouper
            .push(
                1,
                id_b0,
                InspectedCompactionSegment::Mergeable(make_model(cb)),
                id_b0,
                |_| async { Ok(None) },
            )
            .await;
        // Interleaved A triggers representative re-read; simulate I/O error -> fail closed.
        grouper
            .push(
                2,
                id_a1,
                InspectedCompactionSegment::Mergeable(make_model(ca)),
                id_a1,
                |_| async { Err(Error::io("injected representative read failure".to_owned())) },
            )
            .await;

        let groups = grouper.finish();
        assert_eq!(groups, vec![vec![id_a0], vec![id_b0], vec![id_a1]]);
    }

    #[tokio::test]
    async fn test_compaction_merge_grouper_scalar_nan_and_signed_zero_bounds() {
        let centroids = make_f32_centroids(&[1.0, 2.0, 3.0, 4.0], 2);
        let make_sq = |start: f64, end: f64| {
            CompactionVectorModel::from_snapshot(
                1,
                CompactionModelSnapshot {
                    distance_type: DistanceType::L2,
                    ivf_dimension: 2,
                    centroids: Some(centroids.clone()),
                    quantizer: CompactionQuantizer::Scalar(ScalarQuantizationMetadata {
                        dim: 2,
                        num_bits: 8,
                        bounds: start..end,
                    }),
                },
            )
        };

        let id_neg_zero = Uuid::new_v4();
        let id_pos_zero = Uuid::new_v4();
        let id_nan_0 = Uuid::new_v4();
        let id_nan_1 = Uuid::new_v4();
        let id_diff = Uuid::new_v4();

        let mut grouper = CompactionMergeGrouper::<()>::new();
        for (idx, id, model) in [
            (0, id_neg_zero, make_sq(-0.0, 1.0)),
            (1, id_pos_zero, make_sq(0.0, 1.0)),
            (2, id_nan_0, make_sq(f64::NAN, 1.0)),
            (3, id_nan_1, make_sq(f64::NAN, 1.0)),
            (4, id_diff, make_sq(0.0, 2.0)),
        ] {
            let c = centroids.clone();
            grouper
                .push(
                    idx,
                    id,
                    InspectedCompactionSegment::Mergeable(model),
                    (),
                    move |_| {
                        let c = c.clone();
                        async move { Ok(Some(c)) }
                    },
                )
                .await;
        }

        let groups = grouper.finish();
        assert_eq!(
            groups,
            vec![
                vec![id_neg_zero, id_pos_zero],
                vec![id_nan_0],
                vec![id_nan_1],
                vec![id_diff],
            ]
        );
    }

    #[test]
    fn test_compaction_merge_grouper_sliced_centroids_digest_consistency() {
        // Parent values array has a null OUTSIDE the sliced range [2..6).
        let values = Arc::new(Float32Array::from(vec![
            None,
            Some(99.0),
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(4.0),
            None,
            Some(-1.0),
        ]));
        let field = Arc::new(arrow_schema::Field::new("item", DataType::Float32, true));
        let full = FixedSizeListArray::new(field.clone(), 2, values, None);
        let sliced = full.slice(1, 2);

        let unsliced_values = Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0, 4.0]));
        let unsliced = FixedSizeListArray::new(field, 2, unsliced_values, None);

        assert_eq!(sliced.to_data(), unsliced.to_data());
        assert_eq!(
            hash_fixed_size_list(&sliced),
            hash_fixed_size_list(&unsliced)
        );
    }
}
