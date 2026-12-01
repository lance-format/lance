// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index merging mechanisms for distributed vector index building

use crate::progress::IndexBuildProgress;
use crate::vector::shared::partition_merger::{
    SupportedIvfIndexType, write_unified_ivf_and_index_metadata,
};
use arrow::{compute::concat_batches, datatypes::Float32Type};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch};
use futures::StreamExt as _;
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::{Error, ROW_ID, ROW_ID_FIELD, Result};
use std::ops::Range;
use std::sync::Arc;

use crate::IndexMetadata as IndexMetaSchema;
use crate::pb;
use crate::scalar::OldIndexDataFilter;
use crate::vector::bq::storage::{
    RABIT_CODE_COLUMN, RABIT_METADATA_KEY, RabitQuantizationMetadata, RabitQueryEstimator,
    pack_codes, rabit_binary_code_field, rabit_ex_code_field,
};
use crate::vector::bq::transform::{
    ADD_FACTORS_FIELD, ERROR_FACTORS_FIELD, EX_ADD_FACTORS_FIELD, EX_SCALE_FACTORS_FIELD,
    SCALE_FACTORS_FIELD,
};
use crate::vector::bq::validate_rq_num_bits;
use crate::vector::flat::index::FlatMetadata;
use crate::vector::ivf::storage::{IVF_METADATA_KEY, IvfModel as IvfStorageModel};
use crate::vector::pca::PCA_METADATA_KEY;
use crate::vector::pq::storage::{PQ_METADATA_KEY, ProductQuantizationMetadata, transpose};
use crate::vector::quantizer::QuantizerMetadata;
use crate::vector::sq::storage::{SQ_METADATA_KEY, ScalarQuantizationMetadata};
use crate::vector::storage::STORAGE_METADATA_KEY;
use crate::vector::{DISTANCE_TYPE_KEY, PQ_CODE_COLUMN, SQ_CODE_COLUMN};
use crate::{INDEX_AUXILIARY_FILE_NAME, INDEX_METADATA_SCHEMA_KEY};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::reader::{FileReader as V2Reader, FileReaderOptions as V2ReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions;
use lance_file::writer::{FileWriter as V2Writer, FileWriter, FileWriterOptions};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::DistanceType;
use prost::Message;
use std::future::Future;
use std::pin::Pin;
use std::sync::LazyLock;

const DEFAULT_PARTITION_WINDOW_SIZE: usize = 512;
const PARTITION_WINDOW_SIZE_ENV: &str = "LANCE_IVF_PQ_MERGE_PARTITION_WINDOW_SIZE";
const DEFAULT_PARTITION_PREFETCH_WINDOW_COUNT: usize = 2;
const PARTITION_PREFETCH_WINDOW_COUNT_ENV: &str =
    "LANCE_IVF_PQ_MERGE_PARTITION_PREFETCH_WINDOW_COUNT";
static PARTITION_WINDOW_SIZE: LazyLock<usize> = LazyLock::new(|| {
    std::env::var(PARTITION_WINDOW_SIZE_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_PARTITION_WINDOW_SIZE)
});
static PARTITION_PREFETCH_WINDOW_COUNT: LazyLock<usize> = LazyLock::new(|| {
    std::env::var(PARTITION_PREFETCH_WINDOW_COUNT_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_PARTITION_PREFETCH_WINDOW_COUNT)
});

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
    object_store: &lance_io::object_store::ObjectStore,
    sched: &Arc<ScanScheduler>,
    idx_path: &object_store::path::Path,
) -> Result<Option<V2Reader>> {
    if !object_store.exists(idx_path).await? {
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

/// Create and initialize a unified writer for FLAT storage.
pub async fn init_writer_for_flat(
    object_store: &lance_io::object_store::ObjectStore,
    aux_out: &object_store::path::Path,
    d0: usize,
    item_type: &DataType,
    dt: DistanceType,
    format_version: ConcreteFileVersion,
) -> Result<FileWriter> {
    let arrow_schema = ArrowSchema::new(vec![
        (*ROW_ID_FIELD).clone(),
        Field::new(
            crate::vector::flat::storage::FLAT_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", item_type.clone(), true)),
                d0 as i32,
            ),
            true,
        ),
    ]);
    let writer = object_store.create(aux_out).await?;
    let mut w = versions::create_writer(
        format_version,
        writer,
        LanceSchema::try_from(&arrow_schema)?,
        FileWriterOptions::default(),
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
    object_store: &lance_io::object_store::ObjectStore,
    aux_out: &object_store::path::Path,
    dt: DistanceType,
    pm: &ProductQuantizationMetadata,
    format_version: ConcreteFileVersion,
) -> Result<FileWriter> {
    let num_bytes = if pm.nbits == 4 {
        pm.num_sub_vectors / 2
    } else {
        pm.num_sub_vectors
    };
    let arrow_schema = ArrowSchema::new(vec![
        (*ROW_ID_FIELD).clone(),
        Field::new(
            PQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                num_bytes as i32,
            ),
            true,
        ),
    ]);
    let writer = object_store.create(aux_out).await?;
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
    object_store: &lance_io::object_store::ObjectStore,
    aux_out: &object_store::path::Path,
    dt: DistanceType,
    sq_meta: &ScalarQuantizationMetadata,
    format_version: ConcreteFileVersion,
) -> Result<FileWriter> {
    let d0 = sq_meta.dim;
    let arrow_schema = ArrowSchema::new(vec![
        (*ROW_ID_FIELD).clone(),
        Field::new(
            SQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                d0 as i32,
            ),
            true,
        ),
    ]);
    let writer = object_store.create(aux_out).await?;
    let mut w = versions::create_writer(
        format_version,
        writer,
        LanceSchema::try_from(&arrow_schema)?,
        FileWriterOptions::default(),
    )?;
    let meta_json = serde_json::to_string(sq_meta)?;
    init_writer_for_storage(&mut w, dt, &meta_json, SQ_METADATA_KEY)?;
    Ok(w)
}

/// Create and initialize a unified writer for RQ storage.
pub async fn init_writer_for_rq(
    object_store: &lance_io::object_store::ObjectStore,
    aux_out: &object_store::path::Path,
    dt: DistanceType,
    rq_meta: &RabitQuantizationMetadata,
    format_version: ConcreteFileVersion,
) -> Result<FileWriter> {
    let mut fields = vec![
        (*ROW_ID_FIELD).clone(),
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
    let arrow_schema = ArrowSchema::new(fields);
    let writer = object_store.create(aux_out).await?;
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

/// Stream and write a range of rows from reader into writer.
///
/// The caller is responsible for ensuring that `range` corresponds to a
/// contiguous row interval for a single IVF partition.
pub async fn write_partition_rows(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
) -> Result<()> {
    let mut stream = reader
        .read_stream(
            lance_io::ReadBatchParams::Range(range),
            MERGE_READ_BATCH_ROWS,
            4,
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await?;
    use futures::StreamExt as _;
    while let Some(rb) = stream.next().await {
        let rb = rb?;
        w.write_batch(&rb).await?;
    }
    Ok(())
}

/// Stream a partition range, retain its owned rows, and return the number written.
async fn write_filtered_partition_rows(
    reader: &V2Reader,
    w: &mut FileWriter,
    range: Range<usize>,
    row_filter: &OldIndexDataFilter,
) -> Result<usize> {
    let mut stream = reader
        .read_stream(
            lance_io::ReadBatchParams::Range(range),
            MERGE_READ_BATCH_ROWS,
            4,
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await?;
    let mut written_rows = 0usize;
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
    Ok(written_rows)
}

/// Transpose the PQ code column for a batch and write it to the unified writer.
///
/// This helper assumes `batch` contains a contiguous range of rows for a single
/// IVF partition.
async fn write_partition_rows_pq_transposed(
    w: &mut FileWriter,
    mut batch: RecordBatch,
) -> Result<()> {
    let num_rows = batch.num_rows();
    if num_rows == 0 {
        return Ok(());
    }

    let pq_col = batch.column_by_name(PQ_CODE_COLUMN).ok_or_else(|| {
        Error::index(format!(
            "PQ column {} missing in auxiliary shard",
            PQ_CODE_COLUMN
        ))
    })?;
    let pq_fsl = pq_col.as_fixed_size_list_opt().ok_or_else(|| {
        Error::index(format!(
            "PQ column {} is not a FixedSizeList in auxiliary shard, got {}",
            PQ_CODE_COLUMN,
            pq_col.data_type(),
        ))
    })?;
    let num_bytes = pq_fsl.value_length() as usize;
    let values = pq_fsl.values().as_primitive::<UInt8Type>();
    let transposed_codes = transpose(values, num_rows, num_bytes);
    let transposed_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
        transposed_codes,
        num_bytes as i32,
    )?);
    batch = batch.replace_column_by_name(PQ_CODE_COLUMN, transposed_fsl)?;

    // Write in reasonably sized chunks to avoid huge batches.
    let batch_size: usize = 10_240;
    for offset in (0..num_rows).step_by(batch_size) {
        let len = std::cmp::min(batch_size, num_rows - offset);
        let slice = batch.slice(offset, len);
        w.write_batch(&slice).await?;
    }
    Ok(())
}

/// Pack the RQ code column for a batch and write it to the unified writer.
///
/// This helper assumes `batch` contains a contiguous range of rows for a single
/// IVF partition and that the shard batch stores row-major RQ codes.
async fn write_partition_rows_rq_packed(w: &mut FileWriter, mut batch: RecordBatch) -> Result<()> {
    let num_rows = batch.num_rows();
    if num_rows == 0 {
        return Ok(());
    }

    let rq_col = batch.column_by_name(RABIT_CODE_COLUMN).ok_or_else(|| {
        Error::index(format!(
            "RQ column {} missing in auxiliary shard",
            RABIT_CODE_COLUMN
        ))
    })?;
    let rq_fsl = rq_col.as_fixed_size_list_opt().ok_or_else(|| {
        Error::index(format!(
            "RQ column {} is not a FixedSizeList in auxiliary shard, got {}",
            RABIT_CODE_COLUMN,
            rq_col.data_type(),
        ))
    })?;
    let packed_codes = pack_codes(rq_fsl);
    batch = batch.replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(packed_codes))?;

    let batch_size: usize = 10_240;
    for offset in (0..num_rows).step_by(batch_size) {
        let len = std::cmp::min(batch_size, num_rows - offset);
        let slice = batch.slice(offset, len);
        w.write_batch(&slice).await?;
    }
    Ok(())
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
}

#[derive(Debug)]
struct ShardWindowReadJob {
    reader: Arc<V2Reader>,
    window_lengths: Vec<u32>,
    window_total_rows: usize,
    start_offset: usize,
    end_offset: usize,
    row_filter: Option<Arc<OldIndexDataFilter>>,
}

#[derive(Debug)]
struct PartitionWindowBatches {
    window_start: usize,
    per_partition_batches: Vec<Vec<RecordBatch>>,
}

type PartitionWindowFuture = Pin<Box<dyn Future<Output = Result<PartitionWindowBatches>> + Send>>;

struct ShardMergeReader {
    shard_infos: Arc<Vec<ShardInfo>>,
    nlist: usize,
    partition_window_size: usize,
    prefetch_window_count: usize,
    next_window_start: usize,
    in_flight_windows: futures::stream::FuturesOrdered<PartitionWindowFuture>,
    current_window: Option<PartitionWindowBatches>,
    current_partition_offset: usize,
}

impl ShardMergeReader {
    fn new(
        shard_infos: Vec<ShardInfo>,
        nlist: usize,
        partition_window_size: usize,
        prefetch_window_count: usize,
    ) -> Self {
        let mut this = Self {
            shard_infos: Arc::new(shard_infos),
            nlist,
            partition_window_size: partition_window_size.max(1),
            prefetch_window_count: prefetch_window_count.max(1),
            next_window_start: 0,
            in_flight_windows: futures::stream::FuturesOrdered::new(),
            current_window: None,
            current_partition_offset: 0,
        };
        this.fill_prefetch();
        this
    }

    fn fill_prefetch(&mut self) {
        while self.in_flight_windows.len() < self.prefetch_window_count
            && self.next_window_start < self.nlist
        {
            let window_start = self.next_window_start;
            let window_end = std::cmp::min(window_start + self.partition_window_size, self.nlist);
            self.next_window_start = window_end;

            let shard_infos = Arc::clone(&self.shard_infos);
            let nlist = self.nlist;
            let fut: PartitionWindowFuture = Box::pin(async move {
                read_partition_window(shard_infos, nlist, window_start, window_end).await
            });
            self.in_flight_windows.push_back(fut);
        }
    }

    async fn next_partition(&mut self) -> Result<Option<(usize, Vec<RecordBatch>)>> {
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
                    return Ok(Some((partition_id, batches)));
                }
                self.current_window = None;
                self.current_partition_offset = 0;
                continue;
            }

            self.fill_prefetch();
            match self.in_flight_windows.next().await {
                Some(window) => {
                    self.current_window = Some(window?);
                    self.current_partition_offset = 0;
                }
                None => return Ok(None),
            }
        }
    }
}

async fn read_partition_window(
    shard_infos: Arc<Vec<ShardInfo>>,
    nlist: usize,
    window_start: usize,
    window_end: usize,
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
            }
        })
        .collect();

    let shard_parallelism = shard_jobs.len().max(1);
    let mut shard_results_stream = futures::stream::iter(shard_jobs.into_iter().enumerate().map(
        |(shard_idx, shard_job)| async move {
            let per_partition_batches =
                read_shard_window_partitions(shard_job, window_start, window_end, window_len)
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
) -> Result<Vec<Vec<RecordBatch>>> {
    let mut per_partition_batches: Vec<Vec<RecordBatch>> = vec![Vec::new(); window_len];
    if shard_job.window_total_rows == 0 {
        return Ok(per_partition_batches);
    }

    let mut stream = shard_job
        .reader
        .read_stream(
            lance_io::ReadBatchParams::Range(shard_job.start_offset..shard_job.end_offset),
            u32::MAX,
            4,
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
            let mut partition_batch = rb.slice(consumed, to_take);
            if let Some(row_filter) = shard_job.row_filter.as_deref() {
                partition_batch = filter_batch_to_owned_rows(&partition_batch, row_filter)?;
            }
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

    Ok(per_partition_batches)
}

fn filter_batch_to_owned_rows(
    batch: &RecordBatch,
    row_filter: &OldIndexDataFilter,
) -> Result<RecordBatch> {
    let row_ids = batch
        .column_by_name(ROW_ID)
        .ok_or_else(|| Error::index(format!("Column {ROW_ID} missing in auxiliary shard")))?
        .as_primitive_opt::<UInt64Type>()
        .ok_or_else(|| Error::index(format!("Column {ROW_ID} is not UInt64 in auxiliary shard")))?;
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
    object_store: &lance_io::object_store::ObjectStore,
    aux_paths: &[object_store::path::Path],
    target_dir: &object_store::path::Path,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<lance_table::format::IndexFile> {
    merge_vector_auxiliary_files(object_store, aux_paths, target_dir, None, None, progress).await
}

/// Merge auxiliary files while retaining only rows owned by each source segment.
pub async fn merge_partial_vector_auxiliary_files_with_row_filters(
    object_store: &lance_io::object_store::ObjectStore,
    aux_paths: &[object_store::path::Path],
    target_dir: &object_store::path::Path,
    row_filters: &[OldIndexDataFilter],
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<lance_table::format::IndexFile> {
    merge_vector_auxiliary_files(
        object_store,
        aux_paths,
        target_dir,
        Some(row_filters),
        None,
        progress,
    )
    .await
}

/// Check the declarations of the whole group before an output writer can open.
fn padded_rq_declarations(
    segments: &[lance_table::format::IndexMetadata],
) -> Result<Option<Vec<pb::VectorIndexDetails>>> {
    let Some(first) = segments.first() else {
        return Ok(None);
    };
    if segments
        .iter()
        .any(|segment| segment.index_version != first.index_version)
    {
        return Err(Error::index(
            "Cannot merge vector shards with different index versions",
        ));
    }
    let version = first.index_version;
    if version < crate::vector::bq::PADDED_RQ_INDEX_VERSION as i32 {
        if segments
            .iter()
            .any(lance_table::format::IndexMetadata::has_unversioned_rabit_padding)
        {
            return Err(Error::index(
                "RQ shard zero-padding requires index version 4",
            ));
        }
        return Ok(None);
    }
    if version != crate::vector::bq::PADDED_RQ_INDEX_VERSION as i32 {
        return Err(Error::index(format!(
            "Unsupported vector shard version {version}"
        )));
    }
    let mut declarations = Vec::with_capacity(segments.len());
    for segment in segments {
        let declaration = segment
            .index_details
            .as_deref()
            .and_then(crate::vector::bq::decode_padded_rq_details)
            .ok_or_else(|| {
                Error::index(format!(
                    "Cannot merge v4 vector shard {} without a padded RQ declaration",
                    segment.uuid
                ))
            })?;
        declarations.push(declaration);
    }
    Ok(Some(declarations))
}

/// Merge auxiliary files and verify any supplied segment declarations against each physical shard.
pub async fn merge_vector_auxiliary_files(
    object_store: &lance_io::object_store::ObjectStore,
    aux_paths: &[object_store::path::Path],
    target_dir: &object_store::path::Path,
    row_filters: Option<&[OldIndexDataFilter]>,
    segments: Option<&[lance_table::format::IndexMetadata]>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<lance_table::format::IndexFile> {
    if let Some(filters) = row_filters
        && aux_paths.len() != filters.len()
    {
        return Err(Error::invalid_input(format!(
            "Expected one row filter per auxiliary file, got {} files and {} filters",
            aux_paths.len(),
            filters.len()
        )));
    }
    if segments.is_some_and(|segments| segments.len() != aux_paths.len()) {
        return Err(Error::invalid_input(
            "Expected one index declaration per auxiliary shard",
        ));
    }
    if aux_paths.is_empty() {
        return Err(Error::index(
            "No partial auxiliary files were selected for merge".to_string(),
        ));
    }

    let padded_declarations = padded_rq_declarations(segments.unwrap_or_default())?;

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
        Arc::new(object_store.clone()),
        SchedulerConfig::max_bandwidth(object_store),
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

    // Iterate over each shard auxiliary file and merge its metadata and collect lengths
    for (idx, aux) in aux_paths.iter().enumerate() {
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
        let idx_path = aux
            .parent()
            .unwrap_or_default()
            .join(crate::INDEX_FILE_NAME);
        let mut idx_reader: Option<V2Reader> = None;
        let mut idx_reader_checked = false;

        // Inherit format version from the first shard file
        if format_version.is_none() {
            format_version = Some(meta.version());
        }

        // Read distance type
        let dt = meta
            .file_schema
            .metadata
            .get(DISTANCE_TYPE_KEY)
            .ok_or_else(|| Error::index(format!("Missing {} in shard", DISTANCE_TYPE_KEY)))?;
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
                idx_reader = open_sibling_index_reader(object_store, &sched, &idx_path).await?;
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

        // Read IVF lengths from global buffer
        let pb_ivf = try_read_ivf_proto(&reader)
            .await?
            .ok_or_else(|| Error::index("IVF meta missing".to_string()))?;
        let lengths = pb_ivf.lengths.clone();
        let nlist = lengths.len();

        let mut current_centroids = ivf_centroids_from_proto(&pb_ivf)?;
        let is_rq = matches!(
            detected_index_type,
            Some(SupportedIvfIndexType::IvfRq | SupportedIvfIndexType::IvfHnswRq)
        );
        if !idx_reader_checked && (is_rq || current_centroids.is_none()) {
            idx_reader = open_sibling_index_reader(object_store, &sched, &idx_path).await?;
        }
        let padded = padded_declarations.as_ref().map(|decls| &decls[idx]);
        if let Some(declared) = padded {
            let root = idx_reader
                .as_ref()
                .and_then(|reader| reader.schema().metadata.get(INDEX_METADATA_SCHEMA_KEY))
                .ok_or_else(|| {
                    Error::index("Padded RQ shard is missing its physical index metadata")
                })?;
            let root: IndexMetaSchema = serde_json::from_str(root)?;
            let kind = if declared.hnsw_index_config.is_some() {
                SupportedIvfIndexType::IvfHnswRq
            } else {
                SupportedIvfIndexType::IvfRq
            };
            let metric = DistanceType::try_from(root.distance_type.as_str())?;
            if detected_index_type != Some(kind)
                || root.index_type != kind.as_str()
                || metric != dt
                || !matches!(
                    metric,
                    DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
                )
                || pb::VectorMetricType::from(metric) as i32 != declared.metric_type
            {
                return Err(Error::index(
                    "Padded RQ declaration differs from the shard index type or metric",
                ));
            }
        }
        if let Some(root) = idx_reader.as_ref() {
            // Rewriting index.idx would discard its projection matrix and mean.
            if is_rq && root.schema().metadata.contains_key(PCA_METADATA_KEY) {
                return Err(Error::not_supported(format!(
                    "Distributed RQ merge does not support PCA in source shard {idx} ({idx_path})"
                )));
            }
            if padded.is_some() {
                let ivf = try_read_ivf_proto(root)
                    .await?
                    .ok_or_else(|| Error::index("Padded RQ shard has no IVF model"))?;
                let root_centroids = ivf_centroids_from_proto(&ivf)?
                    .ok_or_else(|| Error::index("Padded RQ shard has no IVF centroids"))?;
                if let Some(aux_centroids) = current_centroids.as_ref() {
                    ensure_fixed_size_list_compatible(
                        "RQ root and auxiliary centroids",
                        &root_centroids,
                        aux_centroids,
                    )?;
                }
                current_centroids = Some(root_centroids);
            } else if current_centroids.is_none()
                && let Some(index_ivf) = try_read_ivf_proto(root).await?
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
                    let w =
                        init_writer_for_sq(object_store, &aux_out, dt, &sq_meta_parsed, fv).await?;
                    v2w_opt = Some(w);
                }
            }
            SupportedIvfIndexType::IvfRq | SupportedIvfIndexType::IvfHnswRq => {
                let rq_json = if let Some(rq_json) = reader
                    .metadata()
                    .file_schema
                    .metadata
                    .get(RABIT_METADATA_KEY)
                {
                    rq_json.clone()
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
                        if let Ok(_rq_meta) =
                            serde_json::from_str::<RabitQuantizationMetadata>(first_meta)
                        {
                            first_meta.clone()
                        } else {
                            return Err(Error::index(
                                "RQ metadata missing in storage metadata".to_string(),
                            ));
                        }
                    } else {
                        return Err(Error::index(
                            "RQ metadata missing in storage metadata".to_string(),
                        ));
                    }
                } else {
                    return Err(Error::index("RQ metadata missing".to_string()));
                };
                let mut rq_meta_parsed: RabitQuantizationMetadata = serde_json::from_str(&rq_json)
                    .map_err(|e| Error::index(format!("RQ metadata parse error: {}", e)))?;
                if rq_meta_parsed.rotation_type == crate::vector::bq::RQRotationType::Matrix
                    && rq_meta_parsed.rotate_mat.is_none()
                    && let Some(buf_idx) = rq_meta_parsed.buffer_index()
                {
                    let rotate_mat_bytes = reader.read_global_buffer(buf_idx).await?;
                    rq_meta_parsed.parse_buffer(rotate_mat_bytes)?;
                }
                validate_rq_num_bits(rq_meta_parsed.num_bits)?;
                if rq_meta_parsed.packed {
                    return Err(Error::index(format!(
                        "Distributed RQ merge: source shard {idx} stores packed RQ codes; expected row-major distributed shard"
                    )));
                }

                rq_meta_parsed.validate_dimensions()?;
                let rotated_dim = rq_meta_parsed.rotated_dim();
                if let Some(input_dim) = dim
                    && input_dim.next_multiple_of(8) != rotated_dim
                {
                    return Err(Error::index(format!(
                        "RQ rotation width {rotated_dim} does not match IVF centroid width {input_dim}"
                    )));
                }
                if segments.is_some() && dim.is_none_or(|d| (d != rotated_dim) != padded.is_some())
                {
                    return Err(Error::index(
                        "RQ shard padding declaration does not match its IVF centroid width",
                    ));
                }
                if let Some(declared) = padded {
                    let params = crate::vector::bq::RQBuildParams::with_rotation_type(
                        rq_meta_parsed.num_bits,
                        rq_meta_parsed.rotation_type,
                    );
                    let mut physical = pb::vector_index_details::RabitQuantization::from(&params);
                    physical.zero_pad = true;
                    if declared.compression
                        != Some(pb::vector_index_details::Compression::Rq(physical))
                    {
                        return Err(Error::index(
                            "Padded RQ declaration differs from the shard bit width or rotation",
                        ));
                    }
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
                } else {
                    rq_meta = Some(rq_meta_parsed);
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
                if pm.transposed {
                    return Err(Error::index(format!(
                        "Distributed PQ merge: source shard {idx} stores transposed PQ codes; expected row-major distributed shard"
                    )));
                }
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
                    let w =
                        init_writer_for_pq(object_store, &aux_out, dt, &pm_for_unified, fv).await?;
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
                    let w = init_writer_for_flat(object_store, &aux_out, d0, &item_type, dt, fv)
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
                    let w = init_writer_for_flat(object_store, &aux_out, d0, &item_type, dt, fv)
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
                if pm.transposed {
                    return Err(Error::index(format!(
                        "Distributed PQ merge: source shard {idx} stores transposed PQ codes; expected row-major distributed shard"
                    )));
                }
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
                    let w =
                        init_writer_for_pq(object_store, &aux_out, dt, &pm_for_unified, fv).await?;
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
                    let w =
                        init_writer_for_sq(object_store, &aux_out, dt, &sq_meta_parsed, fv).await?;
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
        });
        progress
            .stage_progress("read_shard_metadata", idx as u64 + 1)
            .await?;
    }
    progress.stage_complete("read_shard_metadata").await?;

    // Write rows grouped by partition across all shards to ensure contiguous ranges per partition

    // Check every shard's geometry and pre-transform before creating RQ output.
    if let Some(rq) = &rq_meta {
        let dt = distance_type.ok_or_else(|| Error::index("Missing RQ distance type"))?;
        let fv = format_version.unwrap_or(ConcreteFileVersion::V2_0);
        v2w_opt = Some(init_writer_for_rq(object_store, &aux_out, dt, rq, fv).await?);
    }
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
            // so that the unified file stores column-major PQ codes.
            let partition_window_size = *PARTITION_WINDOW_SIZE;
            let prefetch_window_count = *PARTITION_PREFETCH_WINDOW_COUNT;
            let mut shard_merge_reader = ShardMergeReader::new(
                shard_infos,
                nlist,
                partition_window_size,
                prefetch_window_count,
            );

            while let Some((pid, batches)) = shard_merge_reader.next_partition().await? {
                let partition_len = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
                if partition_len == 0 {
                    continue;
                }

                let schema = batches[0].schema();
                let partition_batch = concat_batches(&schema, batches.iter())?;
                if let Some(w) = v2w_opt.as_mut() {
                    write_partition_rows_pq_transposed(w, partition_batch).await?;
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
            let partition_window_size = *PARTITION_WINDOW_SIZE;
            let prefetch_window_count = *PARTITION_PREFETCH_WINDOW_COUNT;
            let mut shard_merge_reader = ShardMergeReader::new(
                shard_infos,
                nlist,
                partition_window_size,
                prefetch_window_count,
            );

            while let Some((pid, batches)) = shard_merge_reader.next_partition().await? {
                let partition_len = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
                if partition_len == 0 {
                    continue;
                }

                // Shards written by older lance versions carry sequential ex
                // codes; normalize every batch to the blocked layout before
                // concatenation so mixed-version shards merge correctly
                // (concat_batches combines columns by position and would
                // otherwise mix the two layouts silently).
                let batches = match rq_meta.as_ref() {
                    Some(meta) if meta.num_bits > 1 => batches
                        .into_iter()
                        .map(|batch| {
                            crate::vector::bq::storage::load_blocked_ex_codes(
                                batch,
                                meta.rotated_dim(),
                                meta.num_bits,
                            )
                            .map(|(batch, _)| batch)
                        })
                        .collect::<Result<Vec<_>>>()?,
                    _ => batches,
                };
                let schema = batches[0].schema();
                let partition_batch = concat_batches(&schema, batches.iter())?;
                if let Some(w) = v2w_opt.as_mut() {
                    write_partition_rows_rq_packed(w, partition_batch).await?;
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
            // FLAT, SQ, and their HNSW variants do not need whole-partition
            // transforms. Stream one shard partition at a time so filtering
            // never materializes a multi-partition window in memory.
            for (pid, merged_length) in merged_lengths.iter_mut().enumerate() {
                let mut partition_len = 0usize;
                for shard in &shard_infos {
                    let source_len = shard.lengths[pid] as usize;
                    if source_len == 0 {
                        continue;
                    }
                    let offset = shard.partition_offsets[pid];
                    let writer = v2w_opt.as_mut().ok_or_else(|| {
                        Error::index("Failed to initialize unified writer".to_string())
                    })?;
                    let written = if let Some(row_filter) = shard.row_filter.as_deref() {
                        write_filtered_partition_rows(
                            shard.reader.as_ref(),
                            writer,
                            offset..offset + source_len,
                            row_filter,
                        )
                        .await?
                    } else {
                        write_partition_rows(
                            shard.reader.as_ref(),
                            writer,
                            offset..offset + source_len,
                        )
                        .await?;
                        source_len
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
        let summary = w.finish().await?;
        progress.stage_progress("write_auxiliary_index", 1).await?;
        progress.stage_complete("write_auxiliary_index").await?;
        Ok(lance_table::format::IndexFile {
            path: INDEX_AUXILIARY_FILE_NAME.to_string(),
            size_bytes: summary.size_bytes,
            file_metadata_size_bytes: None,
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
    use lance_io::object_store::ObjectStore;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;
    use lance_linalg::distance::DistanceType;
    use object_store::path::Path;
    use prost::Message;

    use crate::vector::bq::RQRotationType;
    use crate::vector::bq::storage::{RABIT_BLOCKED_EX_CODE_COLUMN, RabitQueryEstimator};
    use crate::vector::bq::transform::{EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN};
    use crate::vector::pca::{PcaModel, PcaParams, encode_pca_model};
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

    async fn write_flat_partial_aux(
        store: &ObjectStore,
        aux_path: &Path,
        dim: i32,
        lengths: &[u32],
        base_row_id: u64,
        distance_type: DistanceType,
        file_version: ConcreteFileVersion,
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

        // IVF metadata: only lengths are needed by the merger.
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
        store: &ObjectStore,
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

    #[tokio::test]
    async fn test_merge_ivf_flat_success_basic() {
        let object_store = ObjectStore::memory();
        let index_dir = Path::from("index/uuid");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths0 = vec![2_u32, 1_u32];
        let lengths1 = vec![1_u32, 2_u32];
        let dim = 2_i32;

        write_flat_partial_aux(
            &object_store,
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
            &object_store,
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
            &object_store,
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
        assert!(object_store.exists(&aux_out).await.unwrap());

        // Use ScanScheduler to obtain a FileScheduler (required by V2Reader::try_open)
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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

    #[tokio::test]
    async fn test_merge_ivf_flat_filters_each_source_by_ownership() {
        let object_store = ObjectStore::memory();
        let index_dir = Path::from("index/uuid");
        let aux0 = index_dir
            .clone()
            .join("stale")
            .join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = index_dir
            .clone()
            .join("fresh")
            .join(INDEX_AUXILIARY_FILE_NAME);
        let lengths = vec![2_u32, 1_u32];

        write_flat_partial_aux(
            &object_store,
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
            &object_store,
            &aux1,
            2,
            &lengths,
            100,
            DistanceType::L2,
            ConcreteFileVersion::V2_1,
        )
        .await
        .unwrap();

        merge_partial_vector_auxiliary_files_with_row_filters(
            &object_store,
            &[aux0, aux1],
            &index_dir,
            &[
                OldIndexDataFilter::Fragments {
                    to_keep: roaring::RoaringBitmap::new(),
                    to_remove: roaring::RoaringBitmap::new(),
                },
                OldIndexDataFilter::RowIds(lance_select::RowAddrTreeMap::from_iter(100_u64..103)),
            ],
            Arc::new(RecordingProgress::default()),
        )
        .await
        .unwrap();

        let aux_out = index_dir.join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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

        let mut total_rows = 0;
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
        assert_eq!(total_rows, 3, "stale source rows must not be copied");
    }

    /// A partition longer than one read batch is streamed in several batches;
    /// the filter and the per-partition counts must hold across them.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_merge_streams_partitions_longer_than_a_read_batch(
        #[values(false, true)] filtered: bool,
    ) {
        let object_store = ObjectStore::memory();
        let index_dir = Path::from("index/uuid");
        let aux = index_dir
            .clone()
            .join("shard")
            .join(INDEX_AUXILIARY_FILE_NAME);
        let batch_rows = MERGE_READ_BATCH_ROWS;
        let lengths = vec![batch_rows * 2 + 7, 3, batch_rows + 1];
        let total = write_flat_partial_aux(
            &object_store,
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
                &object_store,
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
                &object_store,
                std::slice::from_ref(&aux),
                &index_dir,
                Arc::new(RecordingProgress::default()),
            )
            .await
            .unwrap();
        }

        let aux_out = index_dir.join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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
        let store = ObjectStore::memory();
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
        let object_store = ObjectStore::memory();
        let index_dir = Path::from("index/uuid");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths = vec![2_u32, 2_u32];
        let dim = 2_i32;

        write_flat_partial_aux(
            &object_store,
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
            &object_store,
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
            &object_store,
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
        let object_store = ObjectStore::memory();
        let index_dir = Path::from("index/float64_uuid");

        let partial0 = index_dir.clone().join("partial_0");
        let partial1 = index_dir.clone().join("partial_1");
        let aux0 = partial0.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let aux1 = partial1.clone().join(INDEX_AUXILIARY_FILE_NAME);

        let lengths = vec![2_u32, 2_u32];
        let dim = 3_i32;

        write_flat_partial_aux_f64(&object_store, &aux0, dim, &lengths, 0, DistanceType::L2)
            .await
            .unwrap();
        write_flat_partial_aux_f64(&object_store, &aux1, dim, &lengths, 100, DistanceType::L2)
            .await
            .unwrap();

        merge_partial_vector_auxiliary_files(
            &object_store,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            Arc::new(RecordingProgress::default()),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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
        store: &ObjectStore,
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
        store: &ObjectStore,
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
        let object_store = ObjectStore::memory();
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
            &object_store,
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
            &object_store,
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
            &object_store,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        // 3) Unified auxiliary file exists.
        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        assert!(object_store.exists(&aux_out).await.unwrap());

        // Open merged auxiliary file.
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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

    #[tokio::test]
    async fn test_merge_ivf_pq_rejects_transposed_source_shard() {
        let object_store = ObjectStore::memory();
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
            &object_store,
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

        let res = merge_partial_vector_auxiliary_files(
            &object_store,
            std::slice::from_ref(&aux0),
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await;
        match res {
            Err(Error::Index { message, .. }) => {
                assert!(
                    message.contains("source shard 0"),
                    "unexpected message: {}",
                    message
                );
                assert!(
                    message.contains("transposed PQ codes"),
                    "unexpected message: {}",
                    message
                );
            }
            other => panic!(
                "expected Error::Index for transposed PQ source shard, got {:?}",
                other
            ),
        }
    }

    #[rstest::rstest]
    #[case::missing_marker(
        false,
        1,
        false,
        DistanceType::L2,
        false,
        Some("without a padded RQ declaration")
    )]
    #[case::wrong_bits(true, 3, false, DistanceType::L2, false, Some("bit width or rotation"))]
    #[case::wrong_rotation(true, 1, true, DistanceType::L2, false, Some("bit width or rotation"))]
    #[case::wrong_metric(true, 1, false, DistanceType::Dot, false, Some("index type or metric"))]
    #[case::wrong_subindex(true, 1, false, DistanceType::L2, true, Some("index type or metric"))]
    #[case::valid(true, 1, false, DistanceType::L2, false, None)]
    #[tokio::test]
    async fn test_merge_padded_rq_manifest(
        #[case] zero_pad: bool,
        #[case] bits: u32,
        #[case] matrix: bool,
        #[case] metric: DistanceType,
        #[case] hnsw: bool,
        #[case] expected_error: Option<&str>,
    ) {
        let store = ObjectStore::memory();
        let input = Path::from("source");
        let aux = input.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let target = Path::from("output");
        let physical = RabitQuantizationMetadata {
            rotation_type: RQRotationType::Fast,
            fast_rotation_signs: Some(vec![0xaa; 5]),
            code_dim: 40,
            num_bits: 1,
            packed: false,
            rotate_mat: None,
            rotate_mat_position: None,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        write_rq_partial_aux(&store, &aux, &physical, &[2], 0, DistanceType::L2)
            .await
            .unwrap();
        let mut root = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store
                .create(&input.join(crate::INDEX_FILE_NAME))
                .await
                .unwrap(),
            LanceSchema::try_from(&ArrowSchema::new(vec![(*ROW_ID_FIELD).clone()])).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let centroid =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 33]), 33).unwrap();
        let mut model = IvfStorageModel::new(centroid, None);
        model.add_partition(2);
        write_unified_ivf_and_index_metadata(
            &mut root,
            &model,
            DistanceType::L2,
            SupportedIvfIndexType::IvfRq,
        )
        .await
        .unwrap();
        root.finish().await.unwrap();

        let details = pb::VectorIndexDetails {
            metric_type: pb::VectorMetricType::from(metric) as i32,
            compression: Some(pb::vector_index_details::Compression::Rq(
                pb::vector_index_details::RabitQuantization {
                    zero_pad,
                    num_bits: bits,
                    rotation_type: if matrix {
                        pb::vector_index_details::rabit_quantization::RotationType::Matrix
                    } else {
                        pb::vector_index_details::rabit_quantization::RotationType::Fast
                    } as i32,
                },
            )),
            hnsw_index_config: hnsw.then(Default::default),
            ..Default::default()
        };
        let segment =
            lance_table::format::IndexMetadata::try_from(lance_table::format::pb::IndexMetadata {
                uuid: Some((&uuid::Uuid::new_v4()).into()),
                fields: vec![0],
                name: "vectors".into(),
                index_version: Some(4),
                index_details: Some(prost_types::Any::from_msg(&details).unwrap()),
                ..Default::default()
            })
            .unwrap();
        let result = merge_vector_auxiliary_files(
            &store,
            &[aux],
            &target,
            None,
            Some(&[segment]),
            crate::progress::noop_progress(),
        )
        .await;
        let output = target.join(INDEX_AUXILIARY_FILE_NAME);
        if let Some(expected) = expected_error {
            let error = result.unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
            assert!(!store.exists(&output).await.unwrap());
        } else {
            result.unwrap();
            assert!(store.exists(&output).await.unwrap());
        }
    }

    #[rstest::rstest]
    #[case::ordinary(false)]
    #[case::later_shard_uses_pca(true)]
    #[tokio::test]
    async fn test_merge_ivf_rq(#[case] pca_on_second_shard: bool) {
        let object_store = ObjectStore::memory();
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

        write_rq_partial_aux(
            &object_store,
            &aux0,
            &rq_meta,
            &lengths0,
            0,
            DistanceType::L2,
        )
        .await
        .unwrap();
        write_rq_partial_aux(
            &object_store,
            &aux1,
            &rq_meta,
            &lengths1,
            1_000,
            DistanceType::L2,
        )
        .await
        .unwrap();

        if pca_on_second_shard {
            let path = partial1.join(crate::INDEX_FILE_NAME);
            let mut writer = versions::create_writer(
                ConcreteFileVersion::V2_1,
                object_store.create(&path).await.unwrap(),
                LanceSchema::try_from(&ArrowSchema::new(vec![(*ROW_ID_FIELD).clone()])).unwrap(),
                V2WriterOptions::default(),
            )
            .unwrap();
            let training = FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values((0..34 * 17).map(|i| ((i * 31 % 97) as f32).sin())),
                17,
            )
            .unwrap();
            let pca = PcaModel::train(&training, &PcaParams::new(16)).unwrap();
            let pos = writer
                .add_global_buffer(Bytes::from(encode_pca_model(&pca).unwrap()))
                .await
                .unwrap();
            writer.add_schema_metadata(PCA_METADATA_KEY, pos.to_string());
            writer.finish().await.unwrap();
        }

        let result = merge_partial_vector_auxiliary_files(
            &object_store,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await;
        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        if pca_on_second_shard {
            let err = result.expect_err("a merge must not discard the PCA model");
            assert!(matches!(err, Error::NotSupported { .. }));
            assert!(err.to_string().contains("PCA in source shard 1"), "{err}");
            assert!(!object_store.exists(&aux_out).await.unwrap());
            return;
        }
        result.unwrap();
        assert!(object_store.exists(&aux_out).await.unwrap());

        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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
    async fn test_merge_ivf_rq_rejects_packed_source_shard() {
        let object_store = ObjectStore::memory();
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

        write_rq_partial_aux(
            &object_store,
            &aux0,
            &rq_meta,
            &lengths,
            0,
            DistanceType::L2,
        )
        .await
        .unwrap();

        let res = merge_partial_vector_auxiliary_files(
            &object_store,
            std::slice::from_ref(&aux0),
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await;
        match res {
            Err(Error::Index { message, .. }) => {
                assert!(
                    message.contains("source shard 0"),
                    "unexpected message: {}",
                    message
                );
                assert!(
                    message.contains("packed RQ codes"),
                    "unexpected message: {}",
                    message
                );
            }
            other => panic!(
                "expected Error::Index for packed RQ source shard, got {:?}",
                other
            ),
        }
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
        let object_store = ObjectStore::memory();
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
                &object_store,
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
            &object_store,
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
        let object_store = ObjectStore::memory();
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

        write_rq_partial_aux(
            &object_store,
            &aux0,
            &rq_meta,
            &lengths0,
            0,
            DistanceType::L2,
        )
        .await
        .unwrap();
        write_rq_partial_aux(
            &object_store,
            &aux1,
            &rq_meta,
            &lengths1,
            1_000,
            DistanceType::L2,
        )
        .await
        .unwrap();

        merge_partial_vector_auxiliary_files(
            &object_store,
            &[aux0.clone(), aux1.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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
        let object_store = ObjectStore::memory();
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
            &object_store,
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
            &object_store,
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
            &object_store,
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
        let object_store = ObjectStore::memory();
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
            &object_store,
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
            &object_store,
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
            &object_store,
            &[aux_a.clone(), aux_b.clone()],
            &index_dir,
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();

        let aux_out = index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        assert!(object_store.exists(&aux_out).await.unwrap());

        // Open merged auxiliary file and verify that the per-partition write
        // order follows the lexicographic parent-dir tiebreaker: rows from
        // `partial_1_10` (row ids starting at 0) should precede rows from
        // `partial_1_10b` (row ids starting at 1_000) for the first partition.
        let sched = ScanScheduler::new(
            Arc::new(object_store.clone()),
            SchedulerConfig::max_bandwidth(&object_store),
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
}
