// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::TypeId;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::DataType;
use bytes::Bytes;
use lance_arrow::DataTypeExt;
use lance_core::{Error, Result, cache::CacheKey};
use lance_file::reader::{BufferDescriptor, FileReader};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, IndexMetadata,
    IndexType,
    metrics::NoOpMetricsCollector,
    pb,
    vector::{
        DISTANCE_TYPE_KEY,
        bq::builder::RabitQuantizer,
        flat::index::{FlatBinQuantizer, FlatIndex, FlatQuantizer},
        hnsw::HNSW,
        ivf::storage::{IVF_METADATA_KEY, IvfModel},
        pq::ProductQuantizer,
        quantizer::{
            Quantization, QuantizationType, Quantizer, QuantizerMetadata, QuantizerStorage,
        },
        sq::ScalarQuantizer,
        storage::STORAGE_METADATA_KEY,
        v3::subindex::SubIndexType,
    },
};
use lance_io::{
    scheduler::{FileScheduler, ScanScheduler, SchedulerConfig},
    storage::Storage,
    utils::CachedFileSize,
};
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata as TableIndexMetadata;
use prost::{
    Message,
    encoding::{DecodeContext, WireType, decode_key, decode_varint},
};
use uuid::Uuid;

use super::{
    PlanningModelByteBudget, QuantizerFingerprint, VectorQuerySummary, VectorSegmentModelRef,
    compatibility::{BoundedFileProbe, VectorQueryContract, open_bounded_range_file},
    v2,
};
use crate::{
    Dataset,
    index::{
        DatasetIndexExt, DatasetIndexInternalExt,
        loading::{IvfIndexStateCacheKey, LegacyVectorIndexCacheKey},
        vector::{check_vector_identity_domain, utils::get_vector_type},
    },
};

struct IvfShapeKey;

impl CacheKey for IvfShapeKey {
    type ValueType = Option<(usize, usize)>;

    fn key(&self) -> Cow<'_, str> {
        "ivf_shape".into()
    }

    fn type_name() -> &'static str {
        "IvfPartitionShape"
    }
}

impl Dataset {
    /// Returns the partition count and the centroid dimension of one query-visible
    /// vector index segment. The dimension is in the index's coordinate space.
    /// A model without centroids reports its partition count and a zero dimension.
    ///
    /// Current built-in IVF indices need only their index file. Other layouts
    /// obtain the shape from the query opener, including registered extensions.
    pub async fn ivf_partition_shape(&self, uuid: &Uuid) -> Result<(usize, usize)> {
        let indices = self.load_indices().await?;
        let segment = indices
            .iter()
            .find(|index| index.uuid == *uuid)
            .ok_or_else(|| Error::index_not_found(format!("uuid={uuid}")))?;
        let store = self.storage_for_index(segment).await?;
        let path = self
            .indice_files_dir(segment)?
            .join(uuid.to_string())
            .join(INDEX_FILE_NAME);
        let cache = self
            .table_state
            .metadata_cache
            .file_metadata_cache(&path)
            .with_key_prefix(&store.store_prefix);
        let shape = cache
            .get_or_insert_with_key(IvfShapeKey, || async {
                let size = segment
                    .files
                    .iter()
                    .flatten()
                    .find(|file| file.path == INDEX_FILE_NAME)
                    .map(|file| CachedFileSize::new(file.size_bytes))
                    .unwrap_or_else(CachedFileSize::unknown);
                let scheduler =
                    ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
                let file = scheduler
                    .open_file(&path, &size)
                    .await?
                    .with_metadata_read_size(4096)?;
                let (schema, buffers) =
                    match FileReader::read_schema_and_global_buffers(&file).await {
                        Ok(result) => result,
                        Err(Error::VersionConflict {
                            major_version: 0,
                            minor_version: 0..=2,
                            ..
                        }) => return Ok(None),
                        Err(err) => return Err(err),
                    };
                let raw = schema
                    .metadata
                    .get(INDEX_METADATA_SCHEMA_KEY)
                    .ok_or_else(|| {
                        Error::index(format!("Missing {INDEX_METADATA_SCHEMA_KEY} in {path}"))
                    })?;
                let metadata: IndexMetadata = serde_json::from_str(raw)?;
                if VectorQueryContract::from_file_metadata(&metadata).is_err() {
                    return Ok(None);
                }
                let ivf_buffer = schema
                    .metadata
                    .get(IVF_METADATA_KEY)
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&p| p > 0)
                    .and_then(|p| buffers.get(p))
                    .ok_or_else(|| {
                        Error::index(format!(
                            "Invalid {IVF_METADATA_KEY} buffer reference in {path}"
                        ))
                    })?;
                read_shape(&file, ivf_buffer).await.map(Some)
            })
            .await?;
        if let Some(shape) = *shape {
            return Ok(shape);
        }
        let field = segment
            .fields
            .first()
            .ok_or_else(|| Error::index(format!("Segment {uuid} has no indexed field")))?;
        let column = self.schema().field_path(*field)?;
        let index = self
            .open_vector_index_from_metadata(&column, segment, &NoOpMetricsCollector)
            .await?;
        Ok((
            index.ivf_model().num_partitions(),
            index.ivf_model().dimension(),
        ))
    }
}

/// Maximum prefix bytes that [`probe_ivf_header_shape`] may read or allocate
/// when skipping packed partition offset/length arrays before the centroid
/// tensor header. Any larger declaration returns `Ok(None)` so callers fall
/// back sequentially rather than allocating concurrently.
pub(super) const MAX_HEADER_PROBE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct IvfHeaderShape {
    pub(super) partitions: usize,
    pub(super) dimension: usize,
    pub(super) centroid_value_type: DataType,
}

// A current writer puts the two packed partition arrays first, followed by
// the Tensor and an optional fixed64 loss. Other protobuf field orders and
// representations are valid and go through the normal IVF decoder.
#[derive(Debug, Clone)]
pub(super) struct IvfHeaderProbe {
    pub(super) num_partitions: usize,
    pub(super) dimension: usize,
    pub(super) has_centroids: bool,
    pub(super) centroid_value_type: Option<DataType>,
    /// File byte range of ONLY `centroids_tensor.data` when the IVF global buffer
    /// uses the canonical v2 tensor layout.
    pub(super) centroids_data_range: Option<Range<u64>>,
}

enum Probe {
    Header(IvfHeaderProbe),
    NeedPrefix(usize),
    UnsupportedDataType(i32),
}

fn probe_header(prefix: &[u8], loss_tail: &[u8], len: usize, buffer_start: u64) -> Option<Probe> {
    let mut input = prefix;
    for tag in [2, 3] {
        let mut field = input;
        if decode_key(&mut field).ok()? != (tag, WireType::LengthDelimited) {
            continue;
        }
        let size = usize::try_from(decode_varint(&mut field).ok()?).ok()?;
        let end = (prefix.len() - field.len()).checked_add(size)?;
        // A canonical Tensor header (two uint32 dimensions and length prefixes)
        // fits in 64 bytes. Grow to the declared end of this array in one read.
        let needed = end.checked_add(64)?.min(len);
        if needed > prefix.len() {
            return Some(Probe::NeedPrefix(needed));
        }
        input = prefix.get(end..)?;
    }
    let arrays = &prefix[..prefix.len() - input.len()];
    if decode_key(&mut input).ok()? != (4, WireType::LengthDelimited) {
        return None;
    }
    let tensor_len = usize::try_from(decode_varint(&mut input).ok()?).ok()?;
    let tensor_end = (prefix.len() - input.len()).checked_add(tensor_len)?;
    match len.checked_sub(tensor_end)? {
        0 => {}
        // Verify that no second tensor can override or merge the first one.
        9 if loss_tail.first() == Some(&0x29) => {}
        _ => return None,
    }

    let mut tensor = pb::Tensor::default();
    // Canonical proto3 field order is `[1, 2, 3]` (`data_type`, `shape`, `data`),
    // or `[2, 3]` when default `data_type == 0` (`Bfloat16`) is omitted on the wire.
    // Any other field order or trailing fields after `data` fall back to the full decoder.
    let (first_tag, first_wire) = decode_key(&mut input).ok()?;
    match first_tag {
        1 => {
            tensor
                .merge_field(1, first_wire, &mut input, DecodeContext::default())
                .ok()?;
            let (second_tag, second_wire) = decode_key(&mut input).ok()?;
            if second_tag != 2 {
                return None;
            }
            tensor
                .merge_field(2, second_wire, &mut input, DecodeContext::default())
                .ok()?;
        }
        2 => {
            tensor
                .merge_field(2, first_wire, &mut input, DecodeContext::default())
                .ok()?;
        }
        _ => return None,
    }
    if decode_key(&mut input).ok()? != (3, WireType::LengthDelimited) {
        return None;
    }
    let data_len = usize::try_from(decode_varint(&mut input).ok()?).ok()?;
    let data_offset = prefix.len() - input.len();
    if data_offset.checked_add(data_len)? != tensor_end {
        return None;
    }
    // Validate partition-array wire syntax before rejecting unsupported dtypes so
    // corrupt IVF prefixes still route through the full protobuf decoder.
    let arrays_proto = pb::Ivf::decode(arrays).ok()?;
    let dtype = match pb::tensor::DataType::try_from(tensor.data_type) {
        Ok(dt) if dt != pb::tensor::DataType::Bfloat16 => dt,
        _ => return Some(Probe::UnsupportedDataType(tensor.data_type)),
    };
    let &[partitions, dimension] = tensor.shape.as_slice() else {
        return None;
    };
    let dimension = i32::try_from(dimension).ok()? as usize;
    let partitions = partitions as usize;
    if dimension == 0 {
        return None;
    }
    let centroid_value_type = DataType::from(dtype);
    let expected = partitions
        .checked_mul(dimension)?
        .checked_mul(centroid_value_type.byte_width())?;
    if expected != data_len {
        return None;
    }
    // Decode and validate the partition arrays exactly as the model reader does.
    IvfModel::try_from(arrays_proto).ok()?;
    let data_start = buffer_start.checked_add(data_offset as u64)?;
    let data_end = data_start.checked_add(data_len as u64)?;
    Some(Probe::Header(IvfHeaderProbe {
        num_partitions: partitions,
        dimension,
        has_centroids: true,
        centroid_value_type: Some(centroid_value_type),
        centroids_data_range: Some(data_start..data_end),
    }))
}

/// Probe the IVF global buffer header without reading `centroids_tensor.data`.
///
/// Returns `Ok(Some(probe))` for canonical v2 tensor layouts and centroid-free
/// IVF buffers within `max_fallback_bytes`, or `Ok(None)` when the buffer uses
/// deprecated repeated-float centroids, non-canonical protobuf layout with
/// centroids, or oversized header arrays (signaling the caller to use a bounded
/// single-segment fallback opener).
pub(super) async fn read_ivf_header_probe(
    file: &FileScheduler,
    buffer: &BufferDescriptor,
    max_fallback_bytes: u64,
) -> Result<Option<IvfHeaderProbe>> {
    let len = usize::try_from(buffer.size)
        .map_err(|_| Error::index("IVF buffer exceeds address space"))?;
    if len == 0 {
        return Ok(Some(IvfHeaderProbe {
            num_partitions: 0,
            dimension: 0,
            has_centroids: false,
            centroid_value_type: None,
            centroids_data_range: None,
        }));
    }
    let start = buffer.position;
    let end = start
        .checked_add(buffer.size)
        .ok_or_else(|| Error::index("IVF buffer range overflow"))?;
    let initial = len.min(4096);
    let (mut prefix, tail) = if len <= initial + 9 {
        let bytes = file.submit_single(start..end, 0).await?;
        let tail = bytes.slice(len.saturating_sub(9)..);
        (bytes, tail)
    } else {
        futures::try_join!(
            file.submit_single(start..start + initial as u64, 0),
            file.submit_single(end - 9..end, 0)
        )?
    };
    loop {
        match probe_header(&prefix, &tail, len, start) {
            Some(Probe::Header(header)) => return Ok(Some(header)),
            Some(Probe::UnsupportedDataType(raw)) => {
                return Err(Error::index(format!(
                    "Unsupported IVF centroid data type {raw}"
                )));
            }
            Some(Probe::NeedPrefix(size)) if size < len && size <= MAX_HEADER_PROBE_BYTES => {
                let rest = file
                    .submit_single(start + prefix.len() as u64..start + size as u64, 0)
                    .await?;
                let mut extended = Vec::with_capacity(size);
                extended.extend_from_slice(&prefix);
                extended.extend_from_slice(&rest);
                prefix = Bytes::from(extended);
            }
            _ => break,
        }
    }

    if buffer.size > max_fallback_bytes {
        return Ok(None);
    }

    let bytes = if prefix.len() == len {
        prefix
    } else {
        file.submit_single(start..end, 0).await?
    };
    let proto = pb::Ivf::decode(bytes)?;
    if let Some(tensor) = &proto.centroids_tensor
        && !pb::tensor::DataType::try_from(tensor.data_type)
            .is_ok_and(|t| t != pb::tensor::DataType::Bfloat16)
    {
        return Err(Error::index(format!(
            "Unsupported IVF centroid data type {}",
            tensor.data_type
        )));
    }
    let model = IvfModel::try_from(proto)?;
    if model.centroids.is_some() {
        // Non-canonical layout or deprecated repeated-float centroids: let the
        // caller fall back to bounded single-segment open for exact parity.
        return Ok(None);
    }
    Ok(Some(IvfHeaderProbe {
        num_partitions: model.num_partitions(),
        dimension: model.dimension(),
        has_centroids: false,
        centroid_value_type: None,
        centroids_data_range: None,
    }))
}

/// Strictly header-only IVF centroid shape probe.
///
/// Reads only the bounded prefix (up to [`MAX_HEADER_PROBE_BYTES`]) and 9-byte
/// tail of the IVF global buffer and NEVER falls back to downloading the full
/// centroid buffer. Returns `Ok(None)` for empty/centroid-less IVF messages,
/// deprecated v1 float centroids, `Bfloat16`, alternate protobuf layouts,
/// malformed headers, or prefix declarations exceeding [`MAX_HEADER_PROBE_BYTES`].
pub(super) async fn probe_ivf_header_shape(
    file: &FileScheduler,
    buffer: &BufferDescriptor,
) -> Result<Option<IvfHeaderShape>> {
    probe_ivf_header_shape_with_limit(file, buffer, Some(MAX_HEADER_PROBE_BYTES)).await
}

async fn probe_ivf_header_shape_with_limit(
    file: &FileScheduler,
    buffer: &BufferDescriptor,
    max_prefix_bytes: Option<usize>,
) -> Result<Option<IvfHeaderShape>> {
    // GBO bounds (including overflow) have been checked against the file.
    let len = usize::try_from(buffer.size)
        .map_err(|_| Error::index("IVF buffer exceeds address space"))?;
    if len == 0 {
        return Ok(None);
    }
    let start = buffer.position;
    let end = start + buffer.size;
    let initial = len.min(4096);
    let (mut prefix, tail) = if len <= initial + 9 {
        let bytes = file.submit_single(start..end, 0).await?;
        let tail = bytes.slice(len.saturating_sub(9)..);
        (bytes, tail)
    } else {
        // Keep the tail and header reads concurrent without coalescing the
        // intervening centroid values on stores with a large block size.
        futures::try_join!(
            file.submit_single(start..start + initial as u64, 0),
            file.submit_single(end - 9..end, 0)
        )?
    };
    loop {
        match probe_header(&prefix, &tail, len, start) {
            Some(Probe::Header(header)) => {
                return Ok(header
                    .centroid_value_type
                    .map(|centroid_value_type| IvfHeaderShape {
                        partitions: header.num_partitions,
                        dimension: header.dimension,
                        centroid_value_type,
                    }));
            }
            Some(Probe::NeedPrefix(size))
                if max_prefix_bytes.is_none_or(|limit| size <= limit) && size < len =>
            {
                let rest = file
                    .submit_single(start + prefix.len() as u64..start + size as u64, 0)
                    .await?;
                let mut extended = Vec::with_capacity(size);
                extended.extend_from_slice(&prefix);
                extended.extend_from_slice(&rest);
                prefix = Bytes::from(extended);
            }
            _ => return Ok(None),
        }
    }
}

async fn read_shape(file: &FileScheduler, buffer: &BufferDescriptor) -> Result<(usize, usize)> {
    // GBO bounds (including overflow) have been checked against the file.
    let len = usize::try_from(buffer.size)
        .map_err(|_| Error::index("IVF buffer exceeds address space"))?;
    if len == 0 {
        // An empty IVF message encodes an empty partition table.
        return Ok((0, 0));
    }
    if let Some(shape) = probe_ivf_header_shape_with_limit(file, buffer, None).await? {
        return Ok((shape.partitions, shape.dimension));
    }

    // No centroids, deprecated float arrays, oversized prefix, or an alternate
    // protobuf encoding. The existing model reader owns their semantics and validation.
    let start = buffer.position;
    let end = start + buffer.size;
    let bytes = file.submit_single(start..end, 0).await?;
    let proto = pb::Ivf::decode(bytes)?;
    if let Some(tensor) = &proto.centroids_tensor
        && !pb::tensor::DataType::try_from(tensor.data_type)
            .is_ok_and(|t| t != pb::tensor::DataType::Bfloat16)
    {
        return Err(Error::index(format!(
            "Unsupported IVF centroid data type {}",
            tensor.data_type
        )));
    }
    let model = IvfModel::try_from(proto)?;
    Ok((model.num_partitions(), model.dimension()))
}

/// Initial tail bytes fetched by bounded range readers in `shape.rs` when
/// only file schema metadata is needed (e.g., `auxiliary.idx` identity-domain
/// checks).
const SHAPE_SCHEMA_ONLY_TAIL_READ_BYTES: u64 = 4096;

/// Maximum initial tail bytes fetched by bounded range readers in `shape.rs`
/// when model/IVF global buffers will also be read. Matches the default cloud
/// object-store `block_size` (64 KiB) so small model files (`<= 64 KiB`, such
/// as modern `IVF_PQ` `auxiliary.idx` with external codebooks) are served in a
/// single physical GET via `TailCachedRangeReader` (matching `SmallReader`),
/// while large `StorageParams::block_size` overrides (e.g. 16 MiB) remain
/// strictly bounded to `<= 64 KiB`.
const SHAPE_MAX_MODEL_TAIL_READ_BYTES: u64 = 64 * 1024;

fn bounded_model_tail_read_bytes(store: &Storage) -> u64 {
    (store.block_size() as u64).clamp(
        SHAPE_SCHEMA_ONLY_TAIL_READ_BYTES,
        SHAPE_MAX_MODEL_TAIL_READ_BYTES,
    )
}

async fn validate_cached_or_read_aux_identity_domain(
    dataset: &Dataset,
    store: &Arc<Storage>,
    aux_path: &lance_io::storage::Path,
    segment: &TableIndexMetadata,
    model_budget: Option<&Arc<PlanningModelByteBudget>>,
) -> Result<bool> {
    if let Some(cached_meta) = dataset
        .table_state
        .metadata_cache
        .with_key_prefix(aux_path.as_ref())
        .get_resident_with_key(&v2::FileMetadataCacheKey)
        .await
    {
        check_vector_identity_domain(cached_meta.file_schema.as_ref(), segment)?;
        return Ok(true);
    }
    let file_sizes = segment.file_size_map();
    let file_metadata_sizes = segment.file_metadata_size_map();
    let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let aux_meta_hint = file_metadata_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(store));
    let BoundedFileProbe::Ready {
        scheduler: aux_file,
        metadata_bytes,
        needs_expanded_read,
        ..
    } = open_bounded_range_file(
        store,
        &scheduler,
        aux_path,
        aux_known_size,
        aux_meta_hint,
        SHAPE_SCHEMA_ONLY_TAIL_READ_BYTES,
    )
    .await?
    else {
        return Ok(false);
    };
    let schema_guard = match (needs_expanded_read, model_budget) {
        (true, Some(budget)) => Some(budget.acquire(metadata_bytes.saturating_mul(2)).await),
        _ => None,
    };
    let aux_schema = FileReader::read_schema(&aux_file).await?;
    let res = check_vector_identity_domain(&aux_schema, segment);
    drop((aux_schema, schema_guard));
    res?;
    Ok(true)
}

/// Strictly header-only inspection of one vector segment's query-compatibility
/// summary (metric, dimension, sub-index type, quantizer type) without decoding
/// centroids, loading partitions, loading `IVF_RQ` resident columns, or
/// admitting cache entries.
///
/// Uses `open_range_reader` + `TailCachedRangeReader` (bypassing whole-object
/// `SmallReader` even under large `StorageParams::block_size`) and bounds
/// expanded metadata/schema reads under `model_budget` before allocating them.
///
/// When `check_aux_domain` is true, concurrently reads `auxiliary.idx`'s schema
/// using a bounded 4 KiB initial tail read and enforces
/// [`check_vector_identity_domain`] for current-format segments.
///
/// Returns `Ok(None)` for legacy v0.0..=0.2 files, `< 40 B` legacy v0.1 files,
/// oversized/displaced metadata headers, index extensions, unsupported column
/// element types, non-canonical IVF protobuf layouts, or zero-dimension /
/// centroid-less IVF buffers so the caller routes those segments through the
/// single-segment non-admitting fallback.
pub async fn inspect_vector_segment_query_summary(
    dataset: &Dataset,
    field_path: &str,
    segment: &TableIndexMetadata,
    check_aux_domain: bool,
    model_budget: Option<&Arc<PlanningModelByteBudget>>,
    frag_reuse_uuid: Option<&Uuid>,
) -> Result<Option<VectorQuerySummary>> {
    let (_, element_type) = get_vector_type(dataset.schema(), field_path)?;
    let store = dataset.storage_for_index(segment).await?;
    let index_dir = dataset.indice_files_dir(segment)?;
    let uuid_str = segment.uuid.to_string();
    let index_path = index_dir
        .clone()
        .join(uuid_str.as_str())
        .join(INDEX_FILE_NAME);
    let aux_path = index_dir
        .join(uuid_str.as_str())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let state_key =
        IvfIndexStateCacheKey::new(&segment.uuid, &store.store_prefix, index_path.as_ref());
    // Use RAM-resident lookup only so persistent/tiered caches never deserialize
    // full IVF tensors into memory during unselected planning shortcuts.
    if let Some(entry) = dataset.index_cache.get_resident_with_key(&state_key).await {
        let summary = entry.state.query_summary()?;
        drop(entry);
        if check_aux_domain
            && !validate_cached_or_read_aux_identity_domain(
                dataset,
                &store,
                &aux_path,
                segment,
                model_budget,
            )
            .await?
        {
            return Ok(None);
        }
        return Ok((summary.dimension != 0).then_some(summary));
    }
    if dataset
        .index_cache
        .peek_resident_with_key(&LegacyVectorIndexCacheKey::new(
            &segment.uuid,
            frag_reuse_uuid,
        ))
        .await
    {
        return Ok(None);
    }
    let file_sizes = segment.file_size_map();
    let file_metadata_sizes = segment.file_metadata_size_map();
    let index_known_size = file_sizes.get(INDEX_FILE_NAME).copied();
    let index_meta_hint = file_metadata_sizes.get(INDEX_FILE_NAME).copied();
    let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let aux_meta_hint = file_metadata_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));

    let index_tail_bytes = bounded_model_tail_read_bytes(&store);
    let (index_probe_res, aux_probe_res) = if check_aux_domain {
        let (idx_probe, aux_probe) = tokio::join!(
            open_bounded_range_file(
                &store,
                &scheduler,
                &index_path,
                index_known_size,
                index_meta_hint,
                index_tail_bytes,
            ),
            open_bounded_range_file(
                &store,
                &scheduler,
                &aux_path,
                aux_known_size,
                aux_meta_hint,
                SHAPE_SCHEMA_ONLY_TAIL_READ_BYTES,
            ),
        );
        (idx_probe, Some(aux_probe))
    } else {
        (
            open_bounded_range_file(
                &store,
                &scheduler,
                &index_path,
                index_known_size,
                index_meta_hint,
                index_tail_bytes,
            )
            .await,
            None,
        )
    };

    let (index_file, index_meta_bytes, index_needs_expanded) = match index_probe_res {
        Ok(BoundedFileProbe::Ready {
            scheduler,
            metadata_bytes,
            needs_expanded_read,
            ..
        }) => (scheduler, metadata_bytes, needs_expanded_read),
        Ok(BoundedFileProbe::NeedsFullOpen)
        | Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        })
        | Err(Error::CorruptFile { .. }) => {
            drop(aux_probe_res);
            return Ok(None);
        }
        Err(err) => {
            drop(aux_probe_res);
            return Err(err);
        }
    };

    let (aux_ready, deferred_aux_err) = match aux_probe_res {
        None => (None, None),
        Some(Ok(BoundedFileProbe::Ready {
            scheduler,
            metadata_bytes,
            needs_expanded_read,
            ..
        })) => (Some((scheduler, metadata_bytes, needs_expanded_read)), None),
        Some(Ok(BoundedFileProbe::NeedsFullOpen)) => return Ok(None),
        Some(Err(err)) => (None, Some(err)),
    };

    let expanded_schema_bytes = (if index_needs_expanded {
        index_meta_bytes
    } else {
        0
    })
    .saturating_add(match &aux_ready {
        Some((_, aux_meta_bytes, true)) => *aux_meta_bytes,
        _ => 0,
    });
    let schema_guard = match (expanded_schema_bytes > 0, model_budget) {
        (true, Some(budget)) => Some(
            budget
                .acquire(expanded_schema_bytes.saturating_mul(2))
                .await,
        ),
        _ => None,
    };

    let (index_res, aux_res) = match &aux_ready {
        Some((aux_file, _, _)) => {
            let (idx_res, aux_res) = tokio::join!(
                FileReader::read_schema_and_global_buffers(&index_file),
                FileReader::read_schema(aux_file),
            );
            (idx_res, Some(aux_res))
        }
        None => (
            FileReader::read_schema_and_global_buffers(&index_file).await,
            None,
        ),
    };

    let (schema, buffers) = match index_res {
        Ok(result) => result,
        Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        })
        | Err(Error::CorruptFile { .. }) => {
            // Legacy v0.0..=0.2 or < 40 B v0.1 files: discard any concurrent
            // auxiliary read and let the single-segment fallback opener handle
            // legacy dispatch and error semantics.
            drop((aux_res, schema_guard));
            return Ok(None);
        }
        Err(err) => {
            drop((aux_res, schema_guard));
            return Err(err);
        }
    };

    let Some(raw) = schema.metadata.get(INDEX_METADATA_SCHEMA_KEY) else {
        return Ok(None);
    };
    let file_metadata: IndexMetadata = serde_json::from_str(raw)?;
    let Ok(contract) = VectorQueryContract::from_file_metadata(&file_metadata) else {
        return Ok(None);
    };
    let sub_index_type = match contract.index_type() {
        IndexType::IvfFlat => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                (SubIndexType::Flat, QuantizationType::Flat)
            }
            DataType::UInt8 => (SubIndexType::Flat, QuantizationType::FlatBin),
            _ => return Ok(None),
        },
        IndexType::IvfPq => (SubIndexType::Flat, QuantizationType::Product),
        IndexType::IvfSq => (SubIndexType::Flat, QuantizationType::Scalar),
        IndexType::IvfRq => (SubIndexType::Flat, QuantizationType::Rabit),
        IndexType::IvfHnswFlat => match element_type {
            DataType::UInt8 => (SubIndexType::Hnsw, QuantizationType::FlatBin),
            _ => (SubIndexType::Hnsw, QuantizationType::Flat),
        },
        IndexType::IvfHnswPq => (SubIndexType::Hnsw, QuantizationType::Product),
        IndexType::IvfHnswSq => (SubIndexType::Hnsw, QuantizationType::Scalar),
        IndexType::IvfHnswRq => (SubIndexType::Hnsw, QuantizationType::Rabit),
        _ => return Ok(None),
    };

    let Some(ivf_buffer) = schema
        .metadata
        .get(IVF_METADATA_KEY)
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&p| p > 0)
        .and_then(|p| buffers.get(p))
        .map(|b| BufferDescriptor {
            position: b.position,
            size: b.size,
        })
    else {
        return Ok(None);
    };

    if let Some(err) = deferred_aux_err {
        return Err(err);
    }
    if let Some(aux_res) = aux_res {
        let aux_schema = aux_res?;
        check_vector_identity_domain(&aux_schema, segment)?;
        drop(aux_schema);
    }
    drop((schema, buffers, schema_guard));

    let Some(shape) = probe_ivf_header_shape(&index_file, &ivf_buffer).await? else {
        return Ok(None);
    };
    let dimension = shape.dimension;

    Ok(Some(VectorQuerySummary {
        metric: contract.metric(),
        dimension,
        sub_index_type,
        quantization_type: sub_index_type.1,
    }))
}

/// Exact planning metadata for a single modern v2 vector segment obtained from
/// `index.idx` and `auxiliary.idx` file headers + IVF/quantizer global buffers
/// alone, without loading row-level data pages or resident columns or admitting
/// entries to `index_cache`.
pub struct VectorSegmentPlanningInfo {
    pub model: VectorSegmentModelRef,
    pub num_partitions: usize,
    pub partition_lengths: Vec<u32>,
}

struct PreparedQuantizer<M> {
    metadata: M,
    buffer: Option<BufferDescriptor>,
}

fn prepare_quantizer_from_aux<Q: Quantization>(
    aux_schema: &lance_core::datatypes::Schema,
    aux_buffers: &[BufferDescriptor],
) -> Option<PreparedQuantizer<<Q::Storage as QuantizerStorage>::Metadata>>
where
    <Q::Storage as QuantizerStorage>::Metadata: serde::de::DeserializeOwned + QuantizerMetadata,
{
    let raw = aux_schema.metadata.get(STORAGE_METADATA_KEY)?;
    let mut metadata_strs = serde_json::from_str::<Vec<String>>(raw).ok()?;
    let metadata_str = metadata_strs.pop()?;
    let metadata: <Q::Storage as QuantizerStorage>::Metadata =
        serde_json::from_str(&metadata_str).ok()?;
    let buffer = match metadata.buffer_index() {
        Some(pos) => {
            let desc = aux_buffers.get(pos as usize)?;
            Some(BufferDescriptor {
                position: desc.position,
                size: desc.size,
            })
        }
        None => None,
    };
    Some(PreparedQuantizer { metadata, buffer })
}

async fn finish_quantizer_from_aux<Q: Quantization>(
    mut prepared: PreparedQuantizer<<Q::Storage as QuantizerStorage>::Metadata>,
    aux_file: &FileScheduler,
    distance_type: DistanceType,
) -> Result<Quantizer>
where
    <Q::Storage as QuantizerStorage>::Metadata: QuantizerMetadata,
{
    if let Some(buf) = prepared.buffer.take() {
        let bytes = aux_file
            .submit_single(buf.position..buf.position + buf.size, 0)
            .await?;
        prepared.metadata.parse_buffer(bytes)?;
    }
    Q::from_metadata(&prepared.metadata, distance_type)
}

enum PreparedQuantizerSpec {
    Flat(
        PreparedQuantizer<<<FlatQuantizer as Quantization>::Storage as QuantizerStorage>::Metadata>,
    ),
    FlatBin(
        PreparedQuantizer<
            <<FlatBinQuantizer as Quantization>::Storage as QuantizerStorage>::Metadata,
        >,
    ),
    Product(
        PreparedQuantizer<
            <<ProductQuantizer as Quantization>::Storage as QuantizerStorage>::Metadata,
        >,
    ),
    Scalar(
        PreparedQuantizer<
            <<ScalarQuantizer as Quantization>::Storage as QuantizerStorage>::Metadata,
        >,
    ),
    Rabit(
        PreparedQuantizer<
            <<RabitQuantizer as Quantization>::Storage as QuantizerStorage>::Metadata,
        >,
    ),
}

impl PreparedQuantizerSpec {
    fn prepare(
        qtype: QuantizationType,
        aux_schema: &lance_core::datatypes::Schema,
        aux_buffers: &[BufferDescriptor],
    ) -> Option<Self> {
        match qtype {
            QuantizationType::Flat => {
                prepare_quantizer_from_aux::<FlatQuantizer>(aux_schema, aux_buffers).map(Self::Flat)
            }
            QuantizationType::FlatBin => {
                prepare_quantizer_from_aux::<FlatBinQuantizer>(aux_schema, aux_buffers)
                    .map(Self::FlatBin)
            }
            QuantizationType::Product => {
                prepare_quantizer_from_aux::<ProductQuantizer>(aux_schema, aux_buffers)
                    .map(Self::Product)
            }
            QuantizationType::Scalar => {
                prepare_quantizer_from_aux::<ScalarQuantizer>(aux_schema, aux_buffers)
                    .map(Self::Scalar)
            }
            QuantizationType::Rabit => {
                prepare_quantizer_from_aux::<RabitQuantizer>(aux_schema, aux_buffers)
                    .map(Self::Rabit)
            }
        }
    }

    fn has_global_buffer(&self) -> bool {
        match self {
            Self::Flat(p) => p.buffer.is_some(),
            Self::FlatBin(p) => p.buffer.is_some(),
            Self::Product(p) => p.buffer.is_some(),
            Self::Scalar(p) => p.buffer.is_some(),
            Self::Rabit(p) => p.buffer.is_some(),
        }
    }

    fn buffer_size(&self) -> u64 {
        match self {
            Self::Flat(p) => p.buffer.as_ref().map_or(0, |b| b.size),
            Self::FlatBin(p) => p.buffer.as_ref().map_or(0, |b| b.size),
            Self::Product(p) => p.buffer.as_ref().map_or(0, |b| b.size),
            Self::Scalar(p) => p.buffer.as_ref().map_or(0, |b| b.size),
            Self::Rabit(p) => p.buffer.as_ref().map_or(0, |b| b.size),
        }
    }

    async fn load(
        self,
        aux_file: &FileScheduler,
        distance_type: DistanceType,
    ) -> Result<Quantizer> {
        match self {
            Self::Flat(p) => {
                finish_quantizer_from_aux::<FlatQuantizer>(p, aux_file, distance_type).await
            }
            Self::FlatBin(p) => {
                finish_quantizer_from_aux::<FlatBinQuantizer>(p, aux_file, distance_type).await
            }
            Self::Product(p) => {
                finish_quantizer_from_aux::<ProductQuantizer>(p, aux_file, distance_type).await
            }
            Self::Scalar(p) => {
                finish_quantizer_from_aux::<ScalarQuantizer>(p, aux_file, distance_type).await
            }
            Self::Rabit(p) => {
                finish_quantizer_from_aux::<RabitQuantizer>(p, aux_file, distance_type).await
            }
        }
    }
}

enum QuantizerPhase {
    Inline(QuantizerFingerprint),
    External(PreparedQuantizerSpec),
}

/// Inspect exact physical model fingerprint and partition counts of a modern v2
/// built-in vector segment without loading resident columns, retaining centroid
/// tensors, or admitting `index_cache` entries.
///
/// Uses `open_range_reader` + `TailCachedRangeReader` (bypassing whole-object
/// `SmallReader` even under large `StorageParams::block_size`). Initial
/// `<= min(store.block_size(), 64 KiB)` tail probes serve small model files in
/// a single physical GET at caller `io_concurrency`, while expanded schema
/// reads / legacy inline quantizer parsing (`pq_in_schema`) and IVF /
/// quantizer global-buffer downloads are gated by non-nested phases of
/// `model_budget` (provably deadlock-free) and immediately hashed into a
/// fixed-size [`VectorSegmentModelRef`] before releasing the budget guard and
/// yielding to the caller's reorder buffer.
///
/// Returns `Ok(None)` for legacy v0.x files, oversized/displaced metadata
/// headers, custom extensions, or malformed headers so the caller can fall back
/// to a bounded single-segment open with `index_cache.without_admission(...)`.
pub async fn inspect_vector_segment_planning_model(
    dataset: &Dataset,
    column: &str,
    segment: &TableIndexMetadata,
    model_budget: &Arc<PlanningModelByteBudget>,
    frag_reuse_uuid: Option<&Uuid>,
) -> Result<Option<VectorSegmentPlanningInfo>> {
    let Ok((_, element_type)) = get_vector_type(dataset.schema(), column) else {
        return Ok(None);
    };
    let store = dataset.storage_for_index(segment).await?;
    let seg_dir = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string());
    let index_path = seg_dir.clone().join(INDEX_FILE_NAME);
    let aux_path = seg_dir.join(INDEX_AUXILIARY_FILE_NAME);
    let state_key =
        IvfIndexStateCacheKey::new(&segment.uuid, &store.store_prefix, index_path.as_ref());
    // Use RAM-resident lookup only so persistent/tiered caches never deserialize
    // full IVF tensors outside `PlanningModelByteBudget` across auxiliary I/O.
    if let Some(entry) = dataset.index_cache.get_resident_with_key(&state_key).await {
        let info = entry.state.planning_info(segment.index_version)?;
        drop(entry);
        if !validate_cached_or_read_aux_identity_domain(
            dataset,
            &store,
            &aux_path,
            segment,
            Some(model_budget),
        )
        .await?
        {
            return Ok(None);
        }
        return Ok(Some(info));
    }
    if dataset
        .index_cache
        .peek_resident_with_key(&LegacyVectorIndexCacheKey::new(
            &segment.uuid,
            frag_reuse_uuid,
        ))
        .await
    {
        return Ok(None);
    }
    let file_sizes = segment.file_size_map();
    let file_metadata_sizes = segment.file_metadata_size_map();
    let index_known_size = file_sizes.get(INDEX_FILE_NAME).copied();
    let index_meta_hint = file_metadata_sizes.get(INDEX_FILE_NAME).copied();
    let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let aux_meta_hint = file_metadata_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));

    let model_tail_bytes = bounded_model_tail_read_bytes(&store);
    let (index_probe_res, aux_probe_res) = tokio::join!(
        open_bounded_range_file(
            &store,
            &scheduler,
            &index_path,
            index_known_size,
            index_meta_hint,
            model_tail_bytes,
        ),
        open_bounded_range_file(
            &store,
            &scheduler,
            &aux_path,
            aux_known_size,
            aux_meta_hint,
            model_tail_bytes,
        ),
    );

    let (index_file, index_meta_bytes, index_needs_expanded) = match index_probe_res {
        Ok(BoundedFileProbe::Ready {
            scheduler,
            metadata_bytes,
            needs_expanded_read,
            ..
        }) => (scheduler, metadata_bytes, needs_expanded_read),
        Ok(BoundedFileProbe::NeedsFullOpen)
        | Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        })
        | Err(Error::CorruptFile { .. }) => {
            drop(aux_probe_res);
            return Ok(None);
        }
        Err(err) => {
            drop(aux_probe_res);
            return Err(err);
        }
    };

    let (aux_ready, deferred_aux_err) = match aux_probe_res {
        Ok(BoundedFileProbe::Ready {
            scheduler,
            metadata_bytes,
            needs_expanded_read,
            ..
        }) => (Some((scheduler, metadata_bytes, needs_expanded_read)), None),
        Ok(BoundedFileProbe::NeedsFullOpen) => return Ok(None),
        Err(err) => (None, Some(err)),
    };

    // Phase 1: Bound expanded schema reads and legacy inline quantizer parsing
    // (`pq_in_schema`) under `model_budget`, fingerprinting inline quantizers
    // and releasing `schema_guard` BEFORE Phase 2 acquires `budget_guard`
    // (non-nested guards -> deadlock-free).
    let (
        aux_file,
        contract,
        sub_index_type,
        type_id,
        index_ivf_buf,
        aux_ivf_buf,
        aux_distance_type,
        quantizer_phase,
    ) = {
        let expanded_schema_bytes = (if index_needs_expanded {
            index_meta_bytes
        } else {
            0
        })
        .saturating_add(match &aux_ready {
            Some((_, aux_meta_bytes, true)) => *aux_meta_bytes,
            _ => 0,
        });
        let schema_guard = if expanded_schema_bytes > 0 {
            Some(
                model_budget
                    .acquire(expanded_schema_bytes.saturating_mul(3))
                    .await,
            )
        } else {
            None
        };

        let (index_res, aux_res) = match &aux_ready {
            Some((aux_file, _, _)) => {
                let (idx_res, aux_res) = tokio::join!(
                    FileReader::read_schema_and_global_buffers(&index_file),
                    FileReader::read_schema_and_global_buffers(aux_file),
                );
                (idx_res, Some(aux_res))
            }
            None => (
                FileReader::read_schema_and_global_buffers(&index_file).await,
                None,
            ),
        };

        let (index_schema, index_buffers) = match index_res {
            Ok(result) => result,
            Err(Error::VersionConflict {
                major_version: 0,
                minor_version: 0..=2,
                ..
            })
            | Err(Error::CorruptFile { .. }) => {
                drop((aux_res, schema_guard));
                return Ok(None);
            }
            Err(err) => {
                drop((aux_res, schema_guard));
                return Err(err);
            }
        };

        let Some(raw) = index_schema.metadata.get(INDEX_METADATA_SCHEMA_KEY) else {
            return Ok(None);
        };
        let file_metadata: IndexMetadata = serde_json::from_str(raw)?;
        let Ok(contract) = VectorQueryContract::from_file_metadata(&file_metadata) else {
            return Ok(None);
        };
        let sub_index_type = match contract.index_type() {
            IndexType::IvfFlat => match element_type {
                DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                    (SubIndexType::Flat, QuantizationType::Flat)
                }
                DataType::UInt8 => (SubIndexType::Flat, QuantizationType::FlatBin),
                _ => return Ok(None),
            },
            IndexType::IvfPq => (SubIndexType::Flat, QuantizationType::Product),
            IndexType::IvfSq => (SubIndexType::Flat, QuantizationType::Scalar),
            IndexType::IvfRq => (SubIndexType::Flat, QuantizationType::Rabit),
            IndexType::IvfHnswFlat => match element_type {
                DataType::UInt8 => (SubIndexType::Hnsw, QuantizationType::FlatBin),
                _ => (SubIndexType::Hnsw, QuantizationType::Flat),
            },
            IndexType::IvfHnswPq => (SubIndexType::Hnsw, QuantizationType::Product),
            IndexType::IvfHnswSq => (SubIndexType::Hnsw, QuantizationType::Scalar),
            IndexType::IvfHnswRq => (SubIndexType::Hnsw, QuantizationType::Rabit),
            IndexType::IvfVamanaFlat => (SubIndexType::Vamana, QuantizationType::Flat),
            IndexType::IvfVamanaSq => (SubIndexType::Vamana, QuantizationType::Scalar),
            IndexType::IvfVamanaPq => (SubIndexType::Vamana, QuantizationType::Product),
            _ => return Ok(None),
        };
        let type_id = match sub_index_type {
            (SubIndexType::Vamana, QuantizationType::Flat) => {
                TypeId::of::<v2::IVFIndex<lance_index::vector::vamana::Vamana, FlatQuantizer>>()
            }
            (SubIndexType::Vamana, QuantizationType::Scalar) => {
                TypeId::of::<v2::IVFIndex<lance_index::vector::vamana::Vamana, ScalarQuantizer>>()
            }
            (SubIndexType::Vamana, QuantizationType::Product) => {
                TypeId::of::<v2::IVFIndex<lance_index::vector::vamana::Vamana, ProductQuantizer>>()
            }
            (SubIndexType::Vamana, _) => return Ok(None),
            (SubIndexType::Flat, QuantizationType::Flat) => {
                TypeId::of::<v2::IVFIndex<FlatIndex, FlatQuantizer>>()
            }
            (SubIndexType::Flat, QuantizationType::FlatBin) => {
                TypeId::of::<v2::IVFIndex<FlatIndex, FlatBinQuantizer>>()
            }
            (SubIndexType::Flat, QuantizationType::Product) => {
                TypeId::of::<v2::IVFIndex<FlatIndex, ProductQuantizer>>()
            }
            (SubIndexType::Flat, QuantizationType::Scalar) => {
                TypeId::of::<v2::IVFIndex<FlatIndex, ScalarQuantizer>>()
            }
            (SubIndexType::Flat, QuantizationType::Rabit) => {
                TypeId::of::<v2::IVFIndex<FlatIndex, RabitQuantizer>>()
            }
            (SubIndexType::Hnsw, QuantizationType::Flat) => {
                TypeId::of::<v2::IVFIndex<HNSW, FlatQuantizer>>()
            }
            (SubIndexType::Hnsw, QuantizationType::FlatBin) => {
                TypeId::of::<v2::IVFIndex<HNSW, FlatBinQuantizer>>()
            }
            (SubIndexType::Hnsw, QuantizationType::Product) => {
                TypeId::of::<v2::IVFIndex<HNSW, ProductQuantizer>>()
            }
            (SubIndexType::Hnsw, QuantizationType::Scalar) => {
                TypeId::of::<v2::IVFIndex<HNSW, ScalarQuantizer>>()
            }
            (SubIndexType::Hnsw, QuantizationType::Rabit) => {
                TypeId::of::<v2::IVFIndex<HNSW, RabitQuantizer>>()
            }
        };

        if let Some(err) = deferred_aux_err {
            return Err(err);
        }
        let (aux_file, _, _) = aux_ready.expect("aux_ready present when deferred_aux_err is None");
        let (aux_schema, aux_buffers) = aux_res.expect("aux_res present with aux_ready")?;
        check_vector_identity_domain(&aux_schema, segment)?;

        let Some(index_ivf_buf) = index_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&p| p > 0)
            .and_then(|p| index_buffers.get(p))
            .map(|b| BufferDescriptor {
                position: b.position,
                size: b.size,
            })
        else {
            return Ok(None);
        };
        let Some(aux_ivf_buf) = aux_schema
            .metadata
            .get(IVF_METADATA_KEY)
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&p| p > 0)
            .and_then(|p| aux_buffers.get(p))
            .map(|b| BufferDescriptor {
                position: b.position,
                size: b.size,
            })
        else {
            return Ok(None);
        };
        let Some(aux_distance_str) = aux_schema.metadata.get(DISTANCE_TYPE_KEY) else {
            return Ok(None);
        };
        let Ok(aux_distance_type) = DistanceType::try_from(aux_distance_str.as_str()) else {
            return Ok(None);
        };

        let Some(prepared_quantizer) =
            PreparedQuantizerSpec::prepare(sub_index_type.1, &aux_schema, &aux_buffers)
        else {
            return Ok(None);
        };

        let quantizer_phase = if prepared_quantizer.has_global_buffer() {
            QuantizerPhase::External(prepared_quantizer)
        } else {
            // Inline quantizer (including legacy `pq_in_schema` codebooks):
            // construct, fingerprint, and drop while `schema_guard` is held so
            // zero inline tensor bytes survive unbudgeted into Phase 2.
            let quantizer = prepared_quantizer
                .load(&aux_file, aux_distance_type)
                .await?;
            let fp = QuantizerFingerprint::of(&quantizer);
            drop(quantizer);
            QuantizerPhase::Inline(fp)
        };

        drop((
            index_schema,
            index_buffers,
            aux_schema,
            aux_buffers,
            schema_guard,
        ));
        (
            aux_file,
            contract,
            sub_index_type,
            type_id,
            index_ivf_buf,
            aux_ivf_buf,
            aux_distance_type,
            quantizer_phase,
        )
    };

    // Phase 2: Account for raw protobuf/quantizer global buffers and decoded
    // Arrow/model representations coexisting transiently until fingerprinted
    // and dropped.
    let quantizer_buf_bytes = match &quantizer_phase {
        QuantizerPhase::Inline(_) => 0,
        QuantizerPhase::External(spec) => spec.buffer_size(),
    };
    let estimated_model_bytes = index_ivf_buf
        .size
        .saturating_add(aux_ivf_buf.size)
        .saturating_add(quantizer_buf_bytes)
        .saturating_mul(2);
    let budget_guard = model_budget.acquire(estimated_model_bytes).await;

    let (index_ivf_bytes, aux_ivf_bytes, quantizer_fp) = match quantizer_phase {
        QuantizerPhase::Inline(fp) => {
            let (idx_bytes, aux_bytes) = tokio::try_join!(
                index_file.submit_single(
                    index_ivf_buf.position..index_ivf_buf.position + index_ivf_buf.size,
                    0
                ),
                aux_file.submit_single(
                    aux_ivf_buf.position..aux_ivf_buf.position + aux_ivf_buf.size,
                    0
                ),
            )?;
            (idx_bytes, aux_bytes, fp)
        }
        QuantizerPhase::External(prepared_quantizer) => {
            let (idx_bytes, aux_bytes, quantizer) = tokio::try_join!(
                index_file.submit_single(
                    index_ivf_buf.position..index_ivf_buf.position + index_ivf_buf.size,
                    0
                ),
                aux_file.submit_single(
                    aux_ivf_buf.position..aux_ivf_buf.position + aux_ivf_buf.size,
                    0
                ),
                prepared_quantizer.load(&aux_file, aux_distance_type),
            )?;
            let fp = QuantizerFingerprint::of(&quantizer);
            drop(quantizer);
            (idx_bytes, aux_bytes, fp)
        }
    };

    let ivf = IvfModel::try_from(pb::Ivf::decode(index_ivf_bytes)?)?;
    let aux_ivf = IvfModel::try_from(pb::Ivf::decode(aux_ivf_bytes)?)?;
    let num_partitions = ivf.num_partitions();
    let dimension = {
        let ivf_dim = ivf.dimension();
        if ivf_dim != 0 {
            ivf_dim
        } else {
            quantizer_fp.dimension
        }
    };
    let query = VectorQuerySummary {
        metric: contract.metric(),
        dimension,
        sub_index_type,
        quantization_type: quantizer_fp.quantization_type,
    };
    let model = VectorSegmentModelRef::from_quantizer_fingerprint(
        type_id,
        segment.index_version,
        false,
        query,
        ivf.centroids_array(),
        quantizer_fp,
    );
    let partition_lengths = aux_ivf.lengths;
    drop((ivf, budget_guard));
    Ok(Some(VectorSegmentPlanningInfo {
        model,
        num_partitions,
        partition_lengths,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_io::storage::Path;
    use lance_io::{scheduler::IoStats, storage::Storage};
    use rstest::rstest;
    use std::sync::Arc;

    async fn shape_from_bytes(bytes: &[u8]) -> (Result<(usize, usize)>, u64) {
        let store = Arc::new(Storage::memory());
        let path = Path::from("shape.idx");
        // A global buffer is not necessarily at offset zero or at EOF.
        let mut file_bytes = vec![42; 17];
        file_bytes.extend_from_slice(bytes);
        file_bytes.extend_from_slice(&[42; 11]);
        store.put(&path, &file_bytes).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let io = IoStats::new();
        let file = scheduler
            .open_file(&path, &CachedFileSize::new(file_bytes.len() as u64))
            .await
            .unwrap()
            .with_io_stats(io.recorder());
        let shape = read_shape(
            &file,
            &BufferDescriptor {
                position: 17,
                size: bytes.len() as u64,
            },
        )
        .await;
        (shape, io.snapshot().bytes_read)
    }

    #[rstest]
    #[case::small_metadata(64, None)]
    #[case::long_partition_arrays(8192, Some(0.5))]
    #[tokio::test]
    async fn ivf_partition_shape_reads_headers(
        #[case] partitions: usize,
        #[case] loss: Option<f64>,
    ) {
        let dimension = 64;
        let proto = pb::Ivf {
            offsets: (0..partitions as u64).collect(),
            lengths: vec![1; partitions],
            centroids_tensor: Some(pb::Tensor {
                data_type: pb::tensor::DataType::Float32 as i32,
                shape: vec![partitions as u32, dimension as u32],
                data: vec![0; partitions * dimension * 4],
            }),
            loss,
            ..Default::default()
        };
        let (actual, bytes_read) = shape_from_bytes(&proto.encode_to_vec()).await;
        assert_eq!(actual.unwrap(), (partitions, dimension));
        assert!(
            bytes_read < (partitions * 3 + 8192) as u64,
            "read {bytes_read} bytes"
        );
    }

    #[tokio::test]
    async fn ivf_partition_shape_preserves_other_protobuf_layouts_and_errors() {
        assert_eq!(shape_from_bytes(&[]).await.0.unwrap(), (0, 0));
        let partitions = pb::Ivf {
            lengths: vec![1, 2, 3],
            ..Default::default()
        };
        let (shape, _) = shape_from_bytes(&partitions.encode_to_vec()).await;
        assert_eq!(shape.unwrap(), (3, 0));

        let flat = pb::Ivf {
            centroids: vec![0.0; 12],
            ..partitions.clone()
        };
        let (shape, _) = shape_from_bytes(&flat.encode_to_vec()).await;
        assert_eq!(shape.unwrap(), (3, 4));

        let tensor = pb::Tensor {
            data_type: pb::tensor::DataType::Uint8 as i32,
            shape: vec![3, 4],
            data: vec![0; 12],
        };
        let mut reordered = pb::Ivf {
            centroids_tensor: Some(tensor.clone()),
            ..Default::default()
        }
        .encode_to_vec();
        reordered.extend(partitions.encode_to_vec());
        let (shape, _) = shape_from_bytes(&reordered).await;
        assert_eq!(shape.unwrap(), (3, 4));

        let mut corrupt = pb::Ivf {
            centroids_tensor: Some(tensor),
            ..partitions
        };
        corrupt.offsets = vec![0, 1];
        assert!(shape_from_bytes(&corrupt.encode_to_vec()).await.0.is_err());
        corrupt.offsets.clear();
        corrupt.centroids_tensor.as_mut().unwrap().data.pop();
        assert!(shape_from_bytes(&corrupt.encode_to_vec()).await.0.is_err());
        let mut truncated = corrupt.encode_to_vec();
        truncated.pop();
        assert!(shape_from_bytes(&truncated).await.0.is_err());
    }

    #[tokio::test]
    async fn probe_ivf_header_shape_rejects_oversized_prefix_without_reading_payload() {
        // Construct a protobuf whose field 2 (packed offsets, wire type 2 = 0x12)
        // declares a payload larger than MAX_HEADER_PROBE_BYTES inside a huge
        // buffer, ensuring `probe_ivf_header_shape` returns Ok(None) after only
        // the initial bounded prefix + 9-byte tail reads.
        let declared_prefix = MAX_HEADER_PROBE_BYTES + 1024;
        let mut fake_buf = Vec::with_capacity(declared_prefix + 4096);
        // Tag 2, wire type LengthDelimited (0x12), followed by varint length.
        fake_buf.push((2 << 3) | 2);
        prost::encoding::encode_varint(declared_prefix as u64, &mut fake_buf);
        fake_buf.resize(declared_prefix + 4096, 0);

        let store = Arc::new(Storage::memory());
        let path = Path::from("oversized_prefix.idx");
        store.put(&path, &fake_buf).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let io = IoStats::new();
        let file = scheduler
            .open_file(&path, &CachedFileSize::new(fake_buf.len() as u64))
            .await
            .unwrap()
            .with_io_stats(io.recorder());
        let result = probe_ivf_header_shape(
            &file,
            &BufferDescriptor {
                position: 0,
                size: fake_buf.len() as u64,
            },
        )
        .await
        .unwrap();
        assert_eq!(result, None);
        let bytes_read = io.snapshot().bytes_read;
        assert!(
            bytes_read <= 4096 + 9,
            "expected bounded header+tail read <= 4105 bytes, read {bytes_read}"
        );
    }

    #[tokio::test]
    async fn probe_ivf_header_shape_returns_none_for_zero_dim_bfloat16_and_reordered() {
        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));

        let probe_bytes = |name: &'static str, bytes: Vec<u8>| {
            let store = store.clone();
            let scheduler = scheduler.clone();
            async move {
                let path = Path::from(name);
                store.put(&path, &bytes).await.unwrap();
                let file = scheduler
                    .open_file(&path, &CachedFileSize::new(bytes.len() as u64))
                    .await
                    .unwrap();
                probe_ivf_header_shape(
                    &file,
                    &BufferDescriptor {
                        position: 0,
                        size: bytes.len() as u64,
                    },
                )
                .await
                .unwrap()
            }
        };

        // Centroid-less (dimension == 0)
        let no_centroids = pb::Ivf {
            offsets: vec![0, 1],
            lengths: vec![1, 1],
            ..Default::default()
        };
        assert_eq!(
            probe_bytes("no_centroids.idx", no_centroids.encode_to_vec()).await,
            None
        );

        // Bfloat16 tensor
        let bf16 = pb::Ivf {
            offsets: vec![0],
            lengths: vec![1],
            centroids_tensor: Some(pb::Tensor {
                data_type: pb::tensor::DataType::Bfloat16 as i32,
                shape: vec![1, 4],
                data: vec![0; 8],
            }),
            ..Default::default()
        };
        assert_eq!(probe_bytes("bf16.idx", bf16.encode_to_vec()).await, None);

        // Valid Float32 tensor
        let valid = pb::Ivf {
            offsets: vec![0, 2],
            lengths: vec![2, 3],
            centroids_tensor: Some(pb::Tensor {
                data_type: pb::tensor::DataType::Float32 as i32,
                shape: vec![2, 8],
                data: vec![0; 2 * 8 * 4],
            }),
            ..Default::default()
        };
        assert_eq!(
            probe_bytes("valid.idx", valid.encode_to_vec()).await,
            Some(IvfHeaderShape {
                partitions: 2,
                dimension: 8,
                centroid_value_type: DataType::Float32,
            })
        );
    }

    #[tokio::test]
    async fn ivf_header_probe_rejects_oversized_unsupported_tensor_types() {
        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        // > 8 MiB centroid tensor payload so any fallback path would exceed `max_fallback_bytes`.
        let oversized_len = 8 * 1024 * 1024 + 4096;
        for (label, raw_dtype) in [
            ("bfloat16", pb::tensor::DataType::Bfloat16 as i32),
            ("unknown_enum", 999),
        ] {
            let proto = pb::Ivf {
                offsets: vec![0, 1],
                lengths: vec![1, 1],
                centroids_tensor: Some(pb::Tensor {
                    data_type: raw_dtype,
                    shape: vec![2, (oversized_len / 4) as u32],
                    data: vec![0u8; oversized_len],
                }),
                ..Default::default()
            };
            let bytes = proto.encode_to_vec();
            let path = Path::from(format!("oversized_{label}"));
            store.put(&path, &bytes).await.unwrap();
            let file = scheduler
                .open_file(&path, &CachedFileSize::new(bytes.len() as u64))
                .await
                .unwrap();
            let err = read_ivf_header_probe(
                &file,
                &BufferDescriptor {
                    position: 0,
                    size: bytes.len() as u64,
                },
                8 * 1024 * 1024,
            )
            .await
            .expect_err("oversized unsupported tensor dtype must fail explicitly without fallback");
            assert!(
                err.to_string()
                    .contains("Unsupported IVF centroid data type"),
                "unexpected error for {label}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn ivf_header_probe_routes_noncanonical_tensor_field_orders_to_fallback() {
        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));

        // Valid 1x1 FLOAT32 IVF protobufs with noncanonical Tensor field orders:
        // - `[shape, data, data_type]` (tag 1 trailing after tag 3)
        // - `[shape, data_type, data]` (tag 2 before tag 1)
        const SHAPE_DATA_DTYPE: &[u8] =
            b"\x12\x01\x00\x1a\x01\x01\x22\x0c\x12\x02\x01\x01\x1a\x04\x00\x00\x80\x3f\x08\x02";
        const SHAPE_DTYPE_DATA: &[u8] =
            b"\x12\x01\x00\x1a\x01\x01\x22\x0c\x12\x02\x01\x01\x08\x02\x1a\x04\x00\x00\x80\x3f";

        for (label, bytes) in [
            ("shape_data_dtype", SHAPE_DATA_DTYPE),
            ("shape_dtype_data", SHAPE_DTYPE_DATA),
        ] {
            let path = Path::from(format!("noncanonical_{label}"));
            store.put(&path, bytes).await.unwrap();
            let file = scheduler
                .open_file(&path, &CachedFileSize::new(bytes.len() as u64))
                .await
                .unwrap();
            let buf = BufferDescriptor {
                position: 0,
                size: bytes.len() as u64,
            };

            // Header-only probe and Tier-1 probe must route to fallback (Ok(None)),
            // never misclassifying omitted leading tag 1 as Bfloat16.
            assert_eq!(
                probe_ivf_header_shape(&file, &buf).await.unwrap(),
                None,
                "probe_ivf_header_shape should fall back for {label}"
            );
            assert!(
                read_ivf_header_probe(&file, &buf, 8 * 1024 * 1024)
                    .await
                    .unwrap()
                    .is_none(),
                "read_ivf_header_probe (small) should fall back for {label}"
            );
            assert!(
                read_ivf_header_probe(&file, &buf, 8)
                    .await
                    .unwrap()
                    .is_none(),
                "read_ivf_header_probe (over max_fallback_bytes) should fall back for {label}"
            );

            // Full decoder fallback must decode the 1x1 FLOAT32 centroid cleanly.
            let (shape, _) = shape_from_bytes(bytes).await;
            assert_eq!(shape.unwrap(), (1, 1), "read_shape mismatch for {label}");
        }
    }
}
