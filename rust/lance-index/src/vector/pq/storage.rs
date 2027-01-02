// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Product Quantization storage
//!
//! Used as storage backend for Graph based algorithms.

use lance_core::utils::row_addr_remap::RowAddrRemap;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use std::arch::aarch64::*;
use std::{
    cmp::min,
    collections::BinaryHeap,
    sync::{Arc, OnceLock},
};

use arrow::datatypes::{self, UInt8Type};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, PrimitiveArray};
use arrow_array::{
    FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array,
    cast::AsArray,
    types::{Float32Type, UInt64Type},
};
use arrow_schema::{DataType, SchemaRef};
use bytes::{Bytes, BytesMut};
use half::{bf16, f16};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, ROW_ID, Result};
use lance_derive::async_trait;
use lance_file::versions::v1::{
    reader::FileReader as V1FileReader, writer::FileWriter as V1FileWriter,
};
use lance_io::storage::Path;
use lance_io::{storage::Storage, utils::read_message};
use lance_linalg::distance::{
    Cosine, DistanceType, Dot, L2, dot::DotPrepared, dot_distance_batch_into, l2::L2Prepared,
    l2_distance_batch_into, norm_l2::norm_l2,
};
use lance_linalg::simd::dist_table::{
    PreparedPq4Rows, filter_4bit_dist_table_transposed, sum_4bit_dist_table_transposed,
};
use lance_select::RowAddrMask;
use lance_table::utils::LanceIteratorExtension;
use lance_table::{format::SelfDescribingFileReader, io::manifest::ManifestDescribing};
use prost::Message;
use serde::{Deserialize, Serialize};

use super::ProductQuantizer;
use super::distance::{
    bounded_4bit_scores, build_distance_table_dot, build_distance_table_dot_canonical,
    build_distance_table_dot_prepared, build_distance_table_l2, build_distance_table_l2_canonical,
    build_distance_table_l2_prepared, compute_pq_distance_4bit_row, compute_pq_distance_8bit_rows,
    compute_pq_distance_into, quantize_4bit_distance_table,
};
use crate::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
use crate::scalar::RowIdRemapper;
use crate::vector::graph::{OrderedFloat, OrderedNode};
use crate::{
    INDEX_METADATA_SCHEMA_KEY, IndexMetadata, pb,
    vector::{
        PQ_CODE_COLUMN,
        pq::transform::PQTransformer,
        quantizer::{Quantizer, QuantizerMetadata, QuantizerStorage},
        storage::{
            DistCalculator, DistanceCalculatorOptions, QueryResidual, VectorStore,
            accumulate_distances_into_heap,
        },
        transform::Transformer,
    },
};

pub const PQ_METADATA_KEY: &str = "lance:pq";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProductQuantizationMetadata {
    pub codebook_position: usize,
    /// Releases before 0.25 wrote this key as `num_bits`.
    #[serde(alias = "num_bits")]
    pub nbits: u32,
    pub num_sub_vectors: usize,
    pub dimension: usize,

    #[serde(skip)]
    pub codebook: Option<FixedSizeListArray>,

    /// The codebook as an encoded `pb::Tensor`. v3 writers from 0.12 and v1
    /// writers from 0.14 filled it until 0.30; later ones leave it empty.
    pub codebook_tensor: Vec<u8>,
    /// Releases before 0.19.2 did not write this key; their codes are not
    /// transposed.
    #[serde(default)]
    pub transposed: bool,
}

impl DeepSizeOf for ProductQuantizationMetadata {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.codebook
            .as_ref()
            .map(|codebook| (codebook as &dyn arrow_array::Array).deep_size_of_children(context))
            .unwrap_or(0)
    }
}

impl PartialEq for ProductQuantizationMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.num_sub_vectors == other.num_sub_vectors
            && self.nbits == other.nbits
            && self.dimension == other.dimension
            && self.codebook == other.codebook
    }
}

#[async_trait]
impl QuantizerMetadata for ProductQuantizationMetadata {
    fn is_transposed(&self) -> bool {
        self.transposed
    }

    fn buffer_index(&self) -> Option<u32> {
        if self.codebook_position > 0 {
            // the global buffer index starts from 1
            Some(self.codebook_position as u32)
        } else {
            None
        }
    }

    fn set_buffer_index(&mut self, index: u32) {
        self.codebook_position = index as usize;
    }

    fn parse_buffer(&mut self, bytes: Bytes) -> Result<()> {
        debug_assert!(!bytes.is_empty());
        debug_assert!(self.codebook.is_none());
        let codebook_tensor: pb::Tensor = pb::Tensor::decode(bytes)?;
        self.codebook = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
        Ok(())
    }

    fn extra_metadata(&self) -> Result<Option<Bytes>> {
        if let Some(codebook) = &self.codebook {
            let codebook_tensor: pb::Tensor = pb::Tensor::try_from(codebook)?;
            let mut bytes = BytesMut::new();
            codebook_tensor.encode(&mut bytes)?;
            Ok(Some(bytes.freeze()))
        } else if !self.codebook_tensor.is_empty() {
            // Legacy format: codebook is stored inline in the metadata JSON.
            // Return it as-is; it's already a protobuf-encoded Tensor that
            // parse_buffer() can handle.
            Ok(Some(Bytes::from(self.codebook_tensor.clone())))
        } else {
            Ok(None)
        }
    }

    async fn load(reader: &V1FileReader) -> Result<Self> {
        let metadata = reader
            .schema()
            .metadata
            .get(PQ_METADATA_KEY)
            .ok_or(Error::index(format!(
                "Reading PQ storage: metadata key {} not found",
                PQ_METADATA_KEY
            )))?;
        let value: serde_json::Value = serde_json::from_str(metadata)
            .map_err(|_| Error::index(format!("Failed to parse PQ metadata: {}", metadata)))?;
        // Legacy IVF_HNSW_PQ files written before 0.25 name the bit width
        // `num_bits`. This reader does not support them: it subtracts the
        // partition centroid from Dot queries, which those writers did not,
        // and compaction cannot remap them.
        if value.get("nbits").is_none() && value.get("num_bits").is_some() {
            return Err(Error::not_supported(format!(
                "IVF_HNSW_PQ index file {} was written before Lance 0.25 (its {} metadata \
                 has `num_bits`, not `nbits`) and is no longer supported; rebuild the index",
                reader.object_reader.path(),
                PQ_METADATA_KEY
            )));
        }
        let mut metadata: Self = serde_json::from_value(value)
            .map_err(|_| Error::index(format!("Failed to parse PQ metadata: {}", metadata)))?;

        debug_assert!(metadata.codebook.is_none());
        // Holds for the (0,2) files that 0.17 and later releases write: their
        // `create_index` no longer writes this layout, and the current legacy
        // writer leaves `codebook_tensor` empty.
        debug_assert!(metadata.codebook_tensor.is_empty());

        let codebook_tensor: pb::Tensor =
            read_message(reader.object_reader.as_ref(), metadata.codebook_position).await?;
        metadata.codebook = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
        Ok(metadata)
    }
}

/// Product Quantization Storage
///
/// It stores PQ code, as well as the row ID to the original vectors.
///
/// It is possible to store additional metadata to accelerate filtering later.
#[derive(Clone, Debug)]
pub struct ProductQuantizationStorage {
    metadata: ProductQuantizationMetadata,
    distance_type: DistanceType,
    batch: RecordBatch,

    // For easy access
    pq_code: Arc<UInt8Array>,
    row_ids: Arc<UInt64Array>,
    pairwise_distance_table: Arc<OnceLock<Vec<f32>>>,
    // Current-format IVF loaders install targets shared with the retained
    // index-level quantizer. Legacy construction keeps them empty.
    l2_targets: Option<Arc<Vec<L2Prepared>>>,
    dot_targets: Option<Arc<Vec<DotPrepared>>>,
}

impl DeepSizeOf for ProductQuantizationStorage {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.batch.deep_size_of_children(context)
            + self
                .metadata
                .codebook
                .as_ref()
                .map(|codebook| {
                    (codebook as &dyn arrow_array::Array).deep_size_of_children(context)
                })
                .unwrap_or(0)
            + self
                .pairwise_distance_table
                .get()
                .map(|table| table.deep_size_of_children(context))
                .unwrap_or(0)
            + self.l2_targets.deep_size_of_children(context)
            + self.dot_targets.deep_size_of_children(context)
    }
}

impl PartialEq for ProductQuantizationStorage {
    fn eq(&self, other: &Self) -> bool {
        self.distance_type == other.distance_type
            && self.metadata.eq(&other.metadata)
            && self.batch.columns().eq(other.batch.columns())
    }
}

impl ProductQuantizationStorage {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        codebook: FixedSizeListArray,
        batch: RecordBatch,
        num_bits: u32,
        num_sub_vectors: usize,
        dimension: usize,
        distance_type: DistanceType,
        transposed: bool,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::new_with_remapper(
            codebook,
            batch,
            num_bits,
            num_sub_vectors,
            dimension,
            distance_type,
            transposed,
            frag_reuse_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_remapper(
        codebook: FixedSizeListArray,
        mut batch: RecordBatch,
        num_bits: u32,
        num_sub_vectors: usize,
        dimension: usize,
        distance_type: DistanceType,
        transposed: bool,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        if batch.num_columns() != 2 {
            log::warn!(
                "PQ storage should have 2 columns, but got {} columns: {}",
                batch.num_columns(),
                batch.schema(),
            );
            batch = batch.project(&[
                batch.schema().index_of(ROW_ID)?,
                batch.schema().index_of(PQ_CODE_COLUMN)?,
            ])?;
        }

        let Some(row_ids) = batch.column_by_name(ROW_ID) else {
            return Err(Error::index(
                "Row ID column not found from PQ storage".to_string(),
            ));
        };
        let mut row_ids: Arc<UInt64Array> = row_ids
            .as_primitive_opt::<UInt64Type>()
            .ok_or(Error::index(
                "Row ID column is not of type UInt64".to_string(),
            ))?
            .clone()
            .into();

        if !transposed {
            let num_sub_vectors_in_byte = if num_bits == 4 {
                num_sub_vectors / 2
            } else {
                num_sub_vectors
            };
            let pq_col = batch[PQ_CODE_COLUMN].as_fixed_size_list();
            let transposed_code = transpose(
                pq_col.values().as_primitive::<UInt8Type>(),
                row_ids.len(),
                num_sub_vectors_in_byte,
            );
            let pq_code_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
                transposed_code,
                num_sub_vectors_in_byte as i32,
            )?);
            batch = batch.replace_column_by_name(PQ_CODE_COLUMN, pq_code_fsl)?;
        }

        let mut pq_code: Arc<UInt8Array> = batch[PQ_CODE_COLUMN]
            .as_fixed_size_list()
            .values()
            .as_primitive()
            .clone()
            .into();

        if let Some(frag_reuse_index_ref) = frag_reuse_index.as_ref() {
            let transposed_codes = pq_code.values();
            let has_nulls = row_ids.null_count() > 0;
            let mut new_row_ids = Vec::with_capacity(row_ids.len());
            let mut new_codes = Vec::with_capacity(row_ids.len() * num_sub_vectors);

            let row_ids_values = row_ids.values();
            for (i, row_id) in row_ids_values.iter().enumerate() {
                if has_nulls && row_ids.is_null(i) {
                    continue;
                }
                if let Some(mapped_value) = frag_reuse_index_ref.remap_row_id(*row_id) {
                    new_row_ids.push(mapped_value);
                    new_codes.extend(get_pq_code(
                        transposed_codes,
                        num_bits,
                        num_sub_vectors,
                        i as u32,
                    ));
                }
            }

            let new_row_ids = Arc::new(UInt64Array::from(new_row_ids));
            let new_codes = UInt8Array::from(new_codes);
            batch = if new_row_ids.is_empty() {
                RecordBatch::new_empty(batch.schema())
            } else {
                let num_bytes_in_code = new_codes.len() / new_row_ids.len();
                let new_transposed_codes =
                    transpose(&new_codes, new_row_ids.len(), num_bytes_in_code);
                let codes_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
                    new_transposed_codes,
                    num_bytes_in_code as i32,
                )?);
                RecordBatch::try_new(batch.schema(), vec![new_row_ids, codes_fsl])?
            };
            pq_code = batch[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .clone()
                .into();
            // Refresh the stored row ids from the remapped batch. Without this
            // the storage keeps the pre-remap (compacted-away) addresses while
            // its codes are remapped, so search returns stale row ids and the
            // take fails with "fragment ... does not exist".
            row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().clone().into();
        }

        let distance_type = match distance_type {
            DistanceType::Cosine => DistanceType::L2,
            _ => distance_type,
        };
        let metadata = ProductQuantizationMetadata {
            codebook_position: 0,
            nbits: num_bits,
            num_sub_vectors,
            dimension,
            codebook: Some(codebook),
            codebook_tensor: Vec::new(), // empty for v1 format
            transposed: true,
        };
        Ok(Self {
            metadata,
            distance_type,
            batch,
            pq_code,
            row_ids,
            pairwise_distance_table: Arc::new(OnceLock::new()),
            l2_targets: None,
            dot_targets: None,
        })
    }

    fn with_prepared_targets(mut self, quantizer: &ProductQuantizer) -> Self {
        // The quantizer's L2 transform targets cover PQ4 as well; partition-search
        // sharing stays limited to PQ8, whose table build is the measurable cost.
        if matches!(
            quantizer.codebook.value_type(),
            DataType::Float32 | DataType::Float16
        ) && quantizer.num_bits == 8
        {
            self.l2_targets = quantizer.l2_targets.clone();
            self.dot_targets = quantizer.dot_targets.clone();
        }
        self
    }

    pub fn batch(&self) -> &RecordBatch {
        &self.batch
    }

    /// Build a PQ storage from ProductQuantizer and a RecordBatch.
    ///
    /// Parameters
    /// ----------
    /// quantizer: ProductQuantizer
    ///    The quantizer used to transform the vectors.
    /// batch: RecordBatch
    ///   The batch of vectors to be transformed.
    /// vector_col: &str
    ///   The name of the column containing the vectors.
    pub async fn build(
        quantizer: ProductQuantizer,
        batch: &RecordBatch,
        vector_col: &str,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let codebook = quantizer.codebook.clone();
        let num_bits = quantizer.num_bits;
        let dimension = quantizer.dimension;
        let num_sub_vectors = quantizer.num_sub_vectors;
        let metric_type = quantizer.distance_type;
        let transform = PQTransformer::new(quantizer, vector_col, PQ_CODE_COLUMN);
        let batch = transform.transform(batch)?;
        Self::new(
            codebook,
            batch,
            num_bits,
            num_sub_vectors,
            dimension,
            metric_type,
            false,
            frag_reuse_index,
        )
    }

    pub fn codebook(&self) -> &FixedSizeListArray {
        self.metadata.codebook.as_ref().unwrap()
    }

    /// Load full PQ storage from disk.
    ///
    /// Parameters
    /// ----------
    /// storage: &Storage
    ///   The object store to load the storage from.
    /// path: &Path
    ///  The path to the storage.
    ///
    /// Returns
    /// --------
    /// Self
    ///
    /// Currently it loads everything in memory.
    /// TODO: support lazy loading later.
    pub async fn load(
        storage: &Storage,
        path: &Path,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let reader = V1FileReader::try_new_self_described(storage, path, None).await?;
        let schema = reader.schema();

        let metadata_str = schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .ok_or(Error::index(format!(
                "Reading PQ storage: index key {} not found",
                INDEX_METADATA_SCHEMA_KEY
            )))?;
        let index_metadata: IndexMetadata = serde_json::from_str(metadata_str).map_err(|_| {
            Error::index(format!("Failed to parse index metadata: {}", metadata_str))
        })?;
        let distance_type: DistanceType =
            DistanceType::try_from(index_metadata.distance_type.as_str())?;

        let metadata = ProductQuantizationMetadata::load(&reader).await?;
        Self::load_partition(
            &reader,
            0..reader.len(),
            distance_type,
            &metadata,
            frag_reuse_index,
        )
        .await
    }

    pub fn schema(&self) -> SchemaRef {
        self.batch.schema()
    }

    pub fn get_row_ids(&self, ids: &[u32]) -> Vec<u64> {
        ids.iter()
            .map(|&id| self.row_ids.value(id as usize))
            .collect()
    }

    fn pairwise_distance_table(&self) -> &[f32] {
        self.pairwise_distance_table
            .get_or_init(|| {
                let codebook = self.metadata.codebook.as_ref().unwrap();
                match codebook.value_type() {
                    DataType::Float16 => build_pairwise_distance_table(
                        codebook
                            .values()
                            .as_primitive::<datatypes::Float16Type>()
                            .values(),
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        self.metadata.dimension,
                        self.distance_type,
                    ),
                    DataType::Float32 => build_pairwise_distance_table(
                        codebook
                            .values()
                            .as_primitive::<datatypes::Float32Type>()
                            .values(),
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        self.metadata.dimension,
                        self.distance_type,
                    ),
                    DataType::Float64 => build_pairwise_distance_table(
                        codebook
                            .values()
                            .as_primitive::<datatypes::Float64Type>()
                            .values(),
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        self.metadata.dimension,
                        self.distance_type,
                    ),
                    _ => unimplemented!("Unsupported data type: {:?}", codebook.value_type()),
                }
            })
            .as_slice()
    }

    /// Write the PQ storage as a Lance partition to disk,
    /// and returns the number of rows written.
    ///
    pub async fn write_partition(
        &self,
        writer: &mut V1FileWriter<ManifestDescribing>,
    ) -> Result<usize> {
        let batch_size: usize = 10240; // TODO: make it configurable
        for offset in (0..self.batch.num_rows()).step_by(batch_size) {
            let length = min(batch_size, self.batch.num_rows() - offset);
            let slice = self.batch.slice(offset, length);
            writer.write(&[slice]).await?;
        }
        Ok(self.batch.num_rows())
    }
}

pub fn transpose<T: ArrowPrimitiveType>(
    original: &PrimitiveArray<T>,
    num_rows: usize,
    num_columns: usize,
) -> PrimitiveArray<T>
where
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    if original.is_empty() {
        return original.clone();
    }

    let values = original.values().as_ref();

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::any::TypeId::of::<T::Native>() == std::any::TypeId::of::<u8>()
        && num_columns != 0
        && num_rows.checked_mul(num_columns) == Some(values.len())
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `TypeId` equality guarantees `T::Native` is literally `u8`.
        let src_bytes =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len()) };
        let mut dst_bytes = vec![0u8; values.len()];
        // SAFETY: `is_aarch64_feature_detected!("neon")` confirmed NEON support above,
        // and `num_rows.checked_mul(num_columns) == Some(values.len())` guarantees exact shape.
        unsafe {
            transpose_u8_neon(src_bytes, &mut dst_bytes, num_rows, num_columns);
        }
        let mut dst_bytes = std::mem::ManuallyDrop::new(dst_bytes);
        // SAFETY: `dst_bytes` was allocated as `Vec<u8>` and `T::Native` is literally `u8`.
        let dst = unsafe {
            Vec::from_raw_parts(
                dst_bytes.as_mut_ptr().cast::<T::Native>(),
                dst_bytes.len(),
                dst_bytes.capacity(),
            )
        };
        return dst.into();
    }

    transpose_scalar(values, num_rows, num_columns).into()
}

/// Transpose `num_rows x num_columns` byte matrix `src` directly into `dst`
/// (`num_columns x num_rows`) without allocating a temporary output buffer.
pub(crate) fn transpose_u8_into(src: &[u8], dst: &mut [u8], num_rows: usize, num_columns: usize) {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() || num_rows == 0 || num_columns == 0 {
        return;
    }
    debug_assert_eq!(num_rows.checked_mul(num_columns), Some(src.len()));

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if num_rows.checked_mul(num_columns) == Some(src.len())
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `is_aarch64_feature_detected!("neon")` confirmed NEON support,
        // and `src.len() == dst.len() == num_rows * num_columns`.
        unsafe {
            transpose_u8_neon(src, dst, num_rows, num_columns);
        }
        return;
    }

    transpose_scalar_into(src, dst, num_rows, num_columns);
}

fn transpose_scalar_into<T: Copy>(src: &[T], dst: &mut [T], num_rows: usize, num_columns: usize) {
    for (vec_idx, codes) in src.chunks_exact(num_columns).enumerate() {
        for (sub_vec_idx, &code) in codes.iter().enumerate() {
            dst[sub_vec_idx * num_rows + vec_idx] = code;
        }
    }
}

fn transpose_scalar<T: Copy + Default>(src: &[T], num_rows: usize, num_columns: usize) -> Vec<T> {
    let mut dst = vec![T::default(); src.len()];
    transpose_scalar_into(src, &mut dst, num_rows, num_columns);
    dst
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn transpose_16x16_u8_neon(
    src: *const u8,
    dst: *mut u8,
    num_rows: usize,
    num_columns: usize,
    row_start: usize,
    col_start: usize,
) {
    // SAFETY: Caller guarantees the 16x16 tile is in bounds for both `src` and `dst`,
    // and runs under `#[target_feature(enable = "neon")]`.
    unsafe {
        let mut r: [uint8x16_t; 16] =
            std::array::from_fn(|i| vld1q_u8(src.add((row_start + i) * num_columns + col_start)));

        // Stage 1: 8-bit transpose within 2x2 blocks.
        for k in 0..8 {
            let a = r[2 * k];
            let b = r[2 * k + 1];
            r[2 * k] = vtrn1q_u8(a, b);
            r[2 * k + 1] = vtrn2q_u8(a, b);
        }

        // Stage 2: 16-bit transpose within 4x4 blocks.
        for k in 0..4 {
            for m in 0..2 {
                let i = 4 * k + m;
                let a = vreinterpretq_u16_u8(r[i]);
                let b = vreinterpretq_u16_u8(r[i + 2]);
                r[i] = vreinterpretq_u8_u16(vtrn1q_u16(a, b));
                r[i + 2] = vreinterpretq_u8_u16(vtrn2q_u16(a, b));
            }
        }

        // Stage 3: 32-bit transpose within 8x8 blocks.
        for k in 0..2 {
            for m in 0..4 {
                let i = 8 * k + m;
                let a = vreinterpretq_u32_u8(r[i]);
                let b = vreinterpretq_u32_u8(r[i + 4]);
                r[i] = vreinterpretq_u8_u32(vtrn1q_u32(a, b));
                r[i + 4] = vreinterpretq_u8_u32(vtrn2q_u32(a, b));
            }
        }

        // Stage 4: 64-bit transpose across the two 8x8 halves.
        for m in 0..8 {
            let a = vreinterpretq_u64_u8(r[m]);
            let b = vreinterpretq_u64_u8(r[m + 8]);
            r[m] = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
            r[m + 8] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
        }

        for (c, &col_vec) in r.iter().enumerate() {
            vst1q_u8(dst.add((col_start + c) * num_rows + row_start), col_vec);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn transpose_u8_neon(src: &[u8], dst: &mut [u8], num_rows: usize, num_columns: usize) {
    debug_assert_eq!(src.len(), num_rows * num_columns);
    debug_assert_eq!(dst.len(), num_rows * num_columns);

    let full_rows = num_rows & !15;
    let full_cols = num_columns & !15;

    for row_start in (0..full_rows).step_by(16) {
        for col_start in (0..full_cols).step_by(16) {
            // SAFETY: `row_start + 16 <= num_rows` and `col_start + 16 <= num_columns`.
            unsafe {
                transpose_16x16_u8_neon(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    num_rows,
                    num_columns,
                    row_start,
                    col_start,
                );
            }
        }
        for row in row_start..row_start + 16 {
            let src_row = &src[row * num_columns + full_cols..row * num_columns + num_columns];
            for (offset, &val) in src_row.iter().enumerate() {
                dst[(full_cols + offset) * num_rows + row] = val;
            }
        }
    }

    for row in full_rows..num_rows {
        let src_row = &src[row * num_columns..(row + 1) * num_columns];
        for (col, &val) in src_row.iter().enumerate() {
            dst[col * num_rows + row] = val;
        }
    }
}

#[async_trait]
impl QuantizerStorage for ProductQuantizationStorage {
    type Metadata = ProductQuantizationMetadata;

    fn try_from_batch(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self>
    where
        Self: Sized,
    {
        let distance_type = match distance_type {
            DistanceType::Cosine => DistanceType::L2,
            _ => distance_type,
        };

        // now it supports only Float32Type
        let codebook = match &metadata.codebook {
            Some(codebook) => codebook.clone(),
            None => {
                // legacy format would contains codebook tensor but not codebook
                debug_assert!(!metadata.codebook_tensor.is_empty());
                let codebook_tensor = pb::Tensor::decode(metadata.codebook_tensor.as_slice())?;
                FixedSizeListArray::try_from(&codebook_tensor)?
            }
        };

        Self::new(
            codebook,
            batch,
            metadata.nbits,
            metadata.num_sub_vectors,
            metadata.dimension,
            distance_type,
            metadata.transposed,
            frag_reuse_index,
        )
    }

    fn try_from_batch_with_remapper(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let distance_type = match distance_type {
            DistanceType::Cosine => DistanceType::L2,
            _ => distance_type,
        };
        let codebook = match &metadata.codebook {
            Some(codebook) => codebook.clone(),
            None => {
                debug_assert!(!metadata.codebook_tensor.is_empty());
                let codebook_tensor = pb::Tensor::decode(metadata.codebook_tensor.as_slice())?;
                FixedSizeListArray::try_from(&codebook_tensor)?
            }
        };
        Self::new_with_remapper(
            codebook,
            batch,
            metadata.nbits,
            metadata.num_sub_vectors,
            metadata.dimension,
            distance_type,
            metadata.transposed,
            frag_reuse_index,
        )
    }

    fn try_from_batch_with_quantizer(
        batch: RecordBatch,
        quantizer: &Quantizer,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let Quantizer::Product(quantizer) = quantizer else {
            return Err(Error::internal(
                "product quantization storage received a non-product quantizer".to_string(),
            ));
        };
        Ok(
            Self::try_from_batch_with_remapper(batch, metadata, distance_type, frag_reuse_index)?
                .with_prepared_targets(quantizer),
        )
    }

    fn metadata(&self) -> &Self::Metadata {
        &self.metadata
    }

    // we can't use the default implementation of remap,
    // because PQ Storage transposed the PQ codes
    fn remap(&self, mapping: &RowAddrRemap) -> Result<Self> {
        let transposed_codes = self.pq_code.values();
        let has_nulls = self.row_ids.null_count() > 0;
        let mut new_row_ids = Vec::with_capacity(self.len());
        let mut new_codes = Vec::with_capacity(self.len() * self.metadata.num_sub_vectors);

        let row_ids = self.row_ids.values();
        for (i, row_id) in row_ids.iter().enumerate() {
            if has_nulls && self.row_ids.is_null(i) {
                continue;
            }
            match mapping.get(*row_id) {
                Some(Some(new_id)) => {
                    new_row_ids.push(new_id);
                    new_codes.extend(get_pq_code(
                        transposed_codes,
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        i as u32,
                    ));
                }
                Some(None) => {}
                None => {
                    new_row_ids.push(*row_id);
                    new_codes.extend(get_pq_code(
                        transposed_codes,
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        i as u32,
                    ));
                }
            }
        }

        let new_row_ids = Arc::new(UInt64Array::from(new_row_ids));
        let new_codes = UInt8Array::from(new_codes);
        let batch = if new_row_ids.is_empty() {
            RecordBatch::new_empty(self.schema())
        } else {
            let num_bytes_in_code = new_codes.len() / new_row_ids.len();
            let new_transposed_codes = transpose(&new_codes, new_row_ids.len(), num_bytes_in_code);
            let codes_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
                new_transposed_codes,
                num_bytes_in_code as i32,
            )?);
            RecordBatch::try_new(self.schema(), vec![new_row_ids.clone(), codes_fsl])?
        };
        let transposed_codes = batch[PQ_CODE_COLUMN]
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt8Type>()
            .clone();

        Ok(Self {
            metadata: self.metadata.clone(),
            distance_type: self.distance_type,
            batch,
            pq_code: Arc::new(transposed_codes),
            row_ids: new_row_ids,
            pairwise_distance_table: self.pairwise_distance_table.clone(),
            l2_targets: self.l2_targets.clone(),
            dot_targets: self.dot_targets.clone(),
        })
    }

    /// Load a partition of PQ storage from disk.
    ///
    /// Parameters
    /// ----------
    /// - *reader: &V1FileReader
    async fn load_partition(
        reader: &V1FileReader,
        range: std::ops::Range<usize>,
        distance_type: DistanceType,
        metadata: &Self::Metadata,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        // Hard coded to float32 for now
        let codebook = metadata
            .codebook
            .as_ref()
            .ok_or(Error::index(
                "Codebook not found in PQ metadata".to_string(),
            ))?
            .values()
            .as_primitive::<Float32Type>()
            .clone();

        let codebook =
            FixedSizeListArray::try_new_from_values(codebook, metadata.dimension as i32)?;

        let schema = reader.schema();
        let batch = reader.read_range(range, schema).await?;

        Self::new(
            codebook,
            batch,
            metadata.nbits,
            metadata.num_sub_vectors,
            metadata.dimension,
            distance_type,
            metadata.transposed,
            frag_reuse_index,
        )
    }
}

impl VectorStore for ProductQuantizationStorage {
    type DistanceCalculator<'a> = PQDistCalculator;

    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch>> {
        Ok(std::iter::once(self.batch.clone()))
    }

    fn append_batch(&self, _batch: RecordBatch, _vector_column: &str) -> Result<Self> {
        unimplemented!()
    }

    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn len(&self) -> usize {
        self.batch.num_rows()
    }

    fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    fn row_id(&self, id: u32) -> u64 {
        self.row_ids.values()[id as usize]
    }

    fn row_ids(&self) -> impl Iterator<Item = &u64> {
        self.row_ids.values().iter()
    }

    fn row_ids_slice(&self) -> Option<&[u64]> {
        Some(self.row_ids.values().as_ref())
    }

    fn dist_calculator(&self, query: ArrayRef, _dist_q_c: f32) -> Self::DistanceCalculator<'_> {
        let codebook = self.metadata.codebook.as_ref().unwrap();
        match codebook.value_type() {
            DataType::Float16 => {
                let query = query.as_primitive::<datatypes::Float16Type>().values();
                match (self.distance_type, &self.l2_targets) {
                    // The targets were widened from this codebook once; widening the
                    // query the same way skips the generic f16 table kernel.
                    (DistanceType::L2, Some(targets)) => {
                        let query: Vec<f32> = query.iter().map(|v| v.to_f32()).collect();
                        PQDistCalculator::new_l2_prepared(
                            targets,
                            self.metadata.nbits,
                            self.metadata.num_sub_vectors,
                            self.pq_code.clone(),
                            &query,
                        )
                    }
                    _ => PQDistCalculator::new(
                        codebook
                            .values()
                            .as_primitive::<datatypes::Float16Type>()
                            .values(),
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        self.pq_code.clone(),
                        query,
                        self.distance_type,
                    ),
                }
            }
            DataType::Float32 => {
                let codebook = codebook
                    .values()
                    .as_primitive::<datatypes::Float32Type>()
                    .values();
                let query = query.as_primitive::<datatypes::Float32Type>().values();
                match self.distance_type {
                    DistanceType::L2 => match &self.l2_targets {
                        Some(targets) => PQDistCalculator::new_l2_prepared(
                            targets,
                            self.metadata.nbits,
                            self.metadata.num_sub_vectors,
                            self.pq_code.clone(),
                            query,
                        ),
                        None => PQDistCalculator::new(
                            codebook,
                            self.metadata.nbits,
                            self.metadata.num_sub_vectors,
                            self.pq_code.clone(),
                            query,
                            self.distance_type,
                        ),
                    },
                    DistanceType::Dot => match &self.dot_targets {
                        Some(targets) => PQDistCalculator::new_dot_prepared(
                            targets,
                            self.metadata.nbits,
                            self.metadata.num_sub_vectors,
                            self.pq_code.clone(),
                            query,
                        ),
                        None => PQDistCalculator::new(
                            codebook,
                            self.metadata.nbits,
                            self.metadata.num_sub_vectors,
                            self.pq_code.clone(),
                            query,
                            self.distance_type,
                        ),
                    },
                    _ => PQDistCalculator::new(
                        codebook,
                        self.metadata.nbits,
                        self.metadata.num_sub_vectors,
                        self.pq_code.clone(),
                        query,
                        self.distance_type,
                    ),
                }
            }
            DataType::Float64 => PQDistCalculator::new(
                codebook
                    .values()
                    .as_primitive::<datatypes::Float64Type>()
                    .values(),
                self.metadata.nbits,
                self.metadata.num_sub_vectors,
                self.pq_code.clone(),
                query.as_primitive::<datatypes::Float64Type>().values(),
                self.distance_type,
            ),
            _ => unimplemented!("Unsupported data type: {:?}", codebook.value_type()),
        }
    }

    fn dist_calculator_canonical_with_scratch<'a>(
        &'a self,
        query: ArrayRef,
        _dist_q_c: f32,
        _residual: Option<QueryResidual<'a>>,
        _f32_scratch: &'a mut Vec<f32>,
        _options: DistanceCalculatorOptions,
    ) -> Self::DistanceCalculator<'a> {
        let codebook = self.metadata.codebook.as_ref().unwrap();
        let codebook_f32 = crate::vector::canonical::array_to_f32_vec(codebook.values().as_ref())
            .expect("PQ codebook must be a float array");
        let query_f32 = crate::vector::canonical::array_to_f32_vec(query.as_ref())
            .expect("PQ query must be a float array");
        PQDistCalculator::new_canonical(
            &codebook_f32,
            self.metadata.nbits,
            self.metadata.num_sub_vectors,
            self.pq_code.clone(),
            &query_f32,
            self.distance_type,
        )
    }

    fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
        let codes = get_pq_code(
            self.pq_code.values(),
            self.metadata.nbits,
            self.metadata.num_sub_vectors,
            id,
        );
        PQDistCalculator::new_from_codes(
            self.pairwise_distance_table(),
            self.metadata.nbits,
            self.metadata.num_sub_vectors,
            self.pq_code.clone(),
            codes,
            self.distance_type,
        )
    }

    fn dist_between(&self, u: u32, v: u32) -> f32 {
        // this is a fast way to compute distance between two vectors in the same storage.
        // it doesn't construct the distance table.
        let pq_codes = self.pq_code.values();
        let u_codes = get_pq_code(
            pq_codes,
            self.metadata.nbits,
            self.metadata.num_sub_vectors,
            u,
        );
        let v_codes = get_pq_code(
            pq_codes,
            self.metadata.nbits,
            self.metadata.num_sub_vectors,
            v,
        );
        pq_code_distance(
            self.pairwise_distance_table(),
            self.metadata.nbits,
            self.metadata.num_sub_vectors,
            u_codes,
            v_codes,
            self.distance_type,
        )
    }

    fn prefers_candidate(&self, candidate: &OrderedNode, selected: &[OrderedNode]) -> bool {
        selected
            .iter()
            .all(|other| candidate.dist < OrderedFloat(self.dist_between(candidate.id, other.id)))
    }
}

/// Distance calculator backed by PQ code.
pub struct PQDistCalculator {
    distance_table: Vec<f32>,
    pq_code: Arc<UInt8Array>,
    num_sub_vectors: usize,
    num_bits: u32,
    distance_type: DistanceType,
}

impl PQDistCalculator {
    fn prepare_pq4_rows(&self) -> PreparedPq4Rows<'_> {
        let code_len = self.distance_table.len() / 32;
        let code = self.pq_code.values();
        PreparedPq4Rows::new(code.len() / code_len, code_len, code, &self.distance_table)
    }

    fn new_l2_prepared(
        targets: &[L2Prepared],
        num_bits: u32,
        num_sub_vectors: usize,
        pq_code: Arc<UInt8Array>,
        query: &[f32],
    ) -> Self {
        Self {
            distance_table: build_distance_table_l2_prepared(targets, query),
            pq_code,
            num_sub_vectors,
            num_bits,
            distance_type: DistanceType::L2,
        }
    }

    fn new_dot_prepared(
        targets: &[DotPrepared],
        num_bits: u32,
        num_sub_vectors: usize,
        pq_code: Arc<UInt8Array>,
        query: &[f32],
    ) -> Self {
        Self {
            distance_table: build_distance_table_dot_prepared(targets, query),
            pq_code,
            num_sub_vectors,
            num_bits,
            distance_type: DistanceType::Dot,
        }
    }

    fn new<T: L2 + Dot>(
        codebook: &[T],
        num_bits: u32,
        num_sub_vectors: usize,
        pq_code: Arc<UInt8Array>,
        query: &[T],
        distance_type: DistanceType,
    ) -> Self {
        let distance_table = match distance_type {
            DistanceType::L2 | DistanceType::Cosine => {
                build_distance_table_l2(codebook, num_bits, num_sub_vectors, query)
            }
            DistanceType::Dot => {
                build_distance_table_dot(codebook, num_bits, num_sub_vectors, query)
            }
            _ => unimplemented!("DistanceType is not supported: {:?}", distance_type),
        };
        Self {
            distance_table,
            num_sub_vectors,
            pq_code,
            num_bits,
            distance_type,
        }
    }

    fn new_canonical(
        codebook: &[f32],
        num_bits: u32,
        num_sub_vectors: usize,
        pq_code: Arc<UInt8Array>,
        query: &[f32],
        distance_type: DistanceType,
    ) -> Self {
        let distance_table = match distance_type {
            DistanceType::L2 | DistanceType::Cosine => {
                build_distance_table_l2_canonical(codebook, num_bits, num_sub_vectors, query)
            }
            DistanceType::Dot => {
                build_distance_table_dot_canonical(codebook, num_bits, num_sub_vectors, query)
            }
            _ => unimplemented!("DistanceType is not supported: {:?}", distance_type),
        };
        Self {
            distance_table,
            num_sub_vectors,
            pq_code,
            num_bits,
            distance_type,
        }
    }

    fn new_from_codes(
        pairwise_distance_table: &[f32],
        num_bits: u32,
        num_sub_vectors: usize,
        pq_code: Arc<UInt8Array>,
        query_codes: impl Iterator<Item = u8>,
        distance_type: DistanceType,
    ) -> Self {
        let distance_table = distance_table_from_codes(
            pairwise_distance_table,
            num_bits,
            num_sub_vectors,
            query_codes,
        );
        Self {
            distance_table,
            num_sub_vectors,
            pq_code,
            num_bits,
            distance_type,
        }
    }

    fn get_pq_code(&self, id: u32) -> impl Iterator<Item = usize> + '_ {
        get_pq_code(
            self.pq_code.values(),
            self.num_bits,
            self.num_sub_vectors,
            id,
        )
        .map(|v| v as usize)
    }
    fn compute_distances_into(&self, dists: &mut Vec<f32>) {
        match self.distance_type {
            DistanceType::L2 | DistanceType::Dot => {}
            DistanceType::Cosine => {
                // it seems we implemented cosine distance at some version,
                // but from now on, we should use normalized L2 distance.
                debug_assert!(
                    false,
                    "cosine distance should be converted to normalized L2 distance"
                );
            }
            _ => unimplemented!("distance type is not supported: {:?}", self.distance_type),
        }
        compute_pq_distance_into(
            &self.distance_table,
            self.num_bits,
            self.num_sub_vectors,
            self.pq_code.values(),
            dists,
        );
        match self.distance_type {
            DistanceType::L2 => {}
            DistanceType::Cosine => {
                // L2 over normalized vectors:  ||x - y|| = x^2 + y^2 - 2 * xy = 1 + 1 - 2 * xy = 2 * (1 - xy)
                // Cosine distance: 1 - |xy| / (||x|| * ||y||) = 1 - xy / (x^2 * y^2) = 1 - xy / (1 * 1) = 1 - xy
                // Therefore, Cosine = L2 / 2
                for v in dists.iter_mut() {
                    *v /= 2.0;
                }
            }
            DistanceType::Dot => {
                let diff = self.num_sub_vectors as f32 - 1.0;
                for v in dists.iter_mut() {
                    *v -= diff;
                }
            }
            _ => unreachable!(),
        }
    }
}

impl DistCalculator for PQDistCalculator {
    fn distance(&self, id: u32) -> f32 {
        let dist = if self.num_bits == 4 {
            compute_pq_distance_4bit_row(&self.distance_table, self.pq_code.values(), id as usize)
        } else {
            let num_centroids = 2_usize.pow(self.num_bits);
            self.get_pq_code(id)
                .enumerate()
                .map(|(i, c)| self.distance_table[i * num_centroids + c])
                .sum()
        };

        if self.distance_type == DistanceType::Dot {
            dist - (self.num_sub_vectors as f32 - 1.0)
        } else {
            dist
        }
    }

    fn has_exact_topk_scan(&self) -> bool {
        self.num_bits == 4
            && matches!(self.distance_type, DistanceType::L2 | DistanceType::Dot)
            && bounded_4bit_scores(&self.distance_table)
    }

    fn distance_all_with_scratch(
        &self,
        _k_hint: usize,
        dists: &mut Vec<f32>,
        _u16_scratch: &mut Vec<u16>,
        _u8_scratch: &mut Vec<u8>,
        _u32_scratch: &mut Vec<u32>,
    ) {
        self.compute_distances_into(dists);
    }

    fn distance_all(&self, _k_hint: usize) -> Vec<f32> {
        let mut dists = Vec::new();
        self.compute_distances_into(&mut dists);
        dists
    }

    fn try_visit_selected_distances(
        &self,
        offsets: &[u32],
        scratch: &mut Vec<f32>,
        mut visit: impl FnMut(u32, f32),
    ) -> bool {
        let code = self.pq_code.values();
        let correction = if self.distance_type == DistanceType::Dot {
            self.num_sub_vectors as f32 - 1.0
        } else {
            0.0
        };
        // Four-bit dense and selected kernels use identical accumulation order.
        // Only go dense when the full scan costs at most 25% more scores.
        if self.num_bits == 4
            && !offsets.is_empty()
            && code.len() / (self.num_sub_vectors / 2) <= offsets.len() + offsets.len() / 4
        {
            compute_pq_distance_into(&self.distance_table, 4, self.num_sub_vectors, code, scratch);
            for &id in offsets {
                visit(id, scratch[id as usize] - correction);
            }
            return true;
        }
        let mut pq4_rows = None;
        for ids in offsets.chunks(256) {
            scratch.resize(ids.len(), 0.0);
            if self.num_bits == 4 {
                pq4_rows
                    .get_or_insert_with(|| self.prepare_pq4_rows())
                    .sum_rows(ids, scratch);
            } else {
                compute_pq_distance_8bit_rows(
                    &self.distance_table,
                    self.num_sub_vectors,
                    code,
                    ids,
                    scratch,
                );
            }
            for (&id, &distance) in ids.iter().zip(scratch.iter()) {
                visit(id, distance - correction);
            }
        }
        true
    }

    /// Scores the accepted rows with the selected-rows kernels instead of a
    /// `distance` call per row, which a prefiltered partition scan otherwise
    /// spends most of its time in.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_filtered_topk_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_ids: impl Iterator<Item = (u32, u64)>,
        accept_row: impl Fn(u64) -> bool,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        _quantized_dists: &mut Vec<u16>,
        _quantized_table: &mut Vec<u8>,
        candidates: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }
        // Rows go through in fixed chunks: the kernels stay batched while the
        // ids and row ids of a chunk fit the scratch and the stack.
        const CHUNK: usize = 256;
        let mut chunk_row_ids = [0u64; CHUNK];
        let mut rows = row_ids.filter(|(_, row_id)| accept_row(*row_id)).peekable();
        let mut pq4_rows = None;
        while rows.peek().is_some() {
            candidates.clear();
            for (id, row_id) in rows.by_ref().take(CHUNK) {
                chunk_row_ids[candidates.len()] = row_id;
                candidates.push(id);
            }
            dists.resize(candidates.len(), 0.0);
            if self.num_bits == 4 {
                pq4_rows
                    .get_or_insert_with(|| self.prepare_pq4_rows())
                    .sum_rows(candidates, dists);
            } else {
                compute_pq_distance_8bit_rows(
                    &self.distance_table,
                    self.num_sub_vectors,
                    self.pq_code.values(),
                    candidates,
                    dists,
                );
            }
            if self.distance_type == DistanceType::Dot {
                let diff = self.num_sub_vectors as f32 - 1.0;
                dists.iter_mut().for_each(|dist| *dist -= diff);
            }
            accumulate_distances_into_heap(
                k,
                lower_bound,
                upper_bound,
                |i| chunk_row_ids[i as usize],
                None,
                res,
                dists,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_topk_with_mask(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_id: impl Fn(u32) -> u64,
        mask: Option<&RowAddrMask>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_table: &mut Vec<u8>,
        candidates: &mut Vec<u32>,
    ) {
        // `OrderedFloat` ranks a positive NaN above every score, so such a
        // lower bound admits no row.
        if k == 0 || lower_bound.is_some_and(|bound| bound.is_nan() && bound.is_sign_positive()) {
            return;
        }
        let code_len = self.num_sub_vectors / 2;
        let table = (self.num_bits == 4
            && matches!(self.distance_type, DistanceType::L2 | DistanceType::Dot)
            // When every row fits in the heap, every row is scored anyway.
            && self.pq_code.len() / code_len > k.saturating_sub(res.len()))
        .then(|| quantize_4bit_distance_table(&self.distance_table, quantized_table))
        .flatten();
        let Some(table) = table else {
            self.distance_all_with_scratch(k, dists, quantized_dists, quantized_table, candidates);
            accumulate_distances_into_heap(k, lower_bound, upper_bound, row_id, mask, res, dists);
            return;
        };

        // A row whose quantized sum is `q` scores within a bounded error of `q`
        // steps above an offset. Rows whose sums exceed `cutoff` cannot score
        // below the current k-th best, so only the others are scored exactly;
        // the heap sees the same distances as a per-row scan.
        let score_diff = if self.distance_type == DistanceType::Dot {
            self.num_sub_vectors as f32 - 1.0
        } else {
            0.0
        };
        let lower_bound = OrderedFloat(lower_bound.unwrap_or(f32::MIN));
        let upper_bound = OrderedFloat(upper_bound.unwrap_or(f32::MAX));
        let mut threshold = upper_bound;
        if res.len() >= k
            && let Some(node) = res.peek()
        {
            threshold = threshold.min(node.dist);
        }
        let Some(mut cutoff) = table.sum_cutoff(threshold.0, score_diff) else {
            return;
        };

        let num_rows = self.pq_code.len() / code_len;
        let stored_all_sums = if res.len() >= k && lower_bound <= OrderedFloat(f32::MIN) {
            // A full heap already bounds the k-th best distance, so the kernel
            // reports only the rows within `cutoff`, and only their sums are
            // stored, at their rows, for the sort and the rescoring below; the
            // other rows' entries are never read. The cutoff stays fixed during
            // the scan and only the rescoring lowers it.
            //
            // A heap inherited from a farther partition can be loose enough to
            // admit most rows, which costs more to push and sort than storing
            // every sum and narrowing them by the k-th sum bound. Once more
            // rows than the budget are admitted, the scan switches to that:
            // the rows already passed over are marked above any cutoff and
            // every later row's sum is stored.
            let budget = fused_candidate_budget(num_rows, k);
            if quantized_dists.len() < num_rows {
                quantized_dists.resize(num_rows, 0);
            }
            candidates.clear();
            let mut store_all = false;
            filter_4bit_dist_table_transposed(
                num_rows,
                code_len,
                self.pq_code.values(),
                quantized_table,
                cutoff,
                |start, mut mask, sums| {
                    if store_all {
                        if mask == u64::MAX {
                            quantized_dists[start..start + sums.len()].copy_from_slice(sums);
                        } else {
                            while mask != 0 {
                                let i = mask.trailing_zeros() as usize;
                                quantized_dists[start + i] = sums[i];
                                mask &= mask - 1;
                            }
                        }
                        return u16::MAX;
                    }
                    while mask != 0 {
                        let i = mask.trailing_zeros() as usize;
                        quantized_dists[start + i] = sums[i];
                        candidates.push((start + i) as u32);
                        mask &= mask - 1;
                    }
                    if candidates.len() <= budget {
                        return cutoff;
                    }
                    store_all = true;
                    // Candidates hold every admitted row so far, ascending, so
                    // the rows between them are the ones passed over.
                    let mut next_row = 0;
                    for &row in candidates.iter() {
                        quantized_dists[next_row..row as usize].fill(u16::MAX);
                        next_row = row as usize + 1;
                    }
                    let passed = (start + sums.len()).min(num_rows);
                    quantized_dists[next_row..passed].fill(u16::MAX);
                    u16::MAX
                },
            );
            store_all
        } else {
            // Before the heap is full only the upper bound limits the cutoff,
            // so a filter would report most rows. Storing every sum instead
            // lets the k-th sum bound below narrow the candidates first. A
            // search with a lower bound takes this path as well.
            quantized_dists.resize(num_rows, 0);
            sum_4bit_dist_table_transposed(
                num_rows,
                code_len,
                self.pq_code.values(),
                quantized_table,
                quantized_dists,
            );
            true
        };
        if stored_all_sums {
            // Without a lower bound, k rows with small sums bound the k-th best
            // distance of this partition before any row is scored. A row marked
            // `u16::MAX` only raises its block's minimum, so the bound holds.
            if lower_bound <= OrderedFloat(f32::MIN)
                && let Some(sum) = kth_smallest_sum_bound(
                    &quantized_dists[..num_rows],
                    k,
                    candidates,
                    mask,
                    &row_id,
                )
            {
                threshold = threshold.min(OrderedFloat(table.kth_bound_distance(sum, score_diff)));
                let Some(sum) = table.sum_cutoff(threshold.0, score_diff) else {
                    return;
                };
                cutoff = cutoff.min(sum);
            }
            candidates.clear();
            collect_sums_at_most(&quantized_dists[..num_rows], cutoff, candidates);
        }

        // Score candidates from the smallest sum up, so the heap settles on its
        // final rows early and the remaining candidates can be cut off at once.
        let candidates = sort_ids_by_sum(candidates, quantized_dists);
        // Candidates are scored a chunk at a time so their add chains overlap,
        // then fed to the heap one by one in the same order as before. A chunk
        // may score up to `RESCORE_CHUNK - 1` rows past the cut-off; those
        // distances are dropped unused.
        const RESCORE_CHUNK: usize = 16;
        let dot_offset =
            (self.distance_type == DistanceType::Dot).then_some(self.num_sub_vectors as f32 - 1.0);
        let mut pq4_rows = self.prepare_pq4_rows();
        'rescore: for chunk in candidates.chunks(RESCORE_CHUNK) {
            if quantized_dists[chunk[0] as usize] > cutoff {
                break;
            }
            dists.resize(chunk.len(), 0.0);
            pq4_rows.sum_rows(chunk, dists);
            if let Some(dot_offset) = dot_offset {
                // The same post-op as `distance()`.
                dists.iter_mut().for_each(|dist| *dist -= dot_offset);
            }
            for (&id, &dist) in chunk.iter().zip(dists.iter()) {
                if quantized_dists[id as usize] > cutoff {
                    break 'rescore;
                }
                let dist = OrderedFloat(dist);
                if dist < lower_bound || dist >= upper_bound {
                    continue;
                }
                if res.len() >= k && res.peek().is_some_and(|top| top.dist <= dist) {
                    continue;
                }
                let row_id = row_id(id);
                if mask.is_some_and(|mask| !mask.selected(row_id)) {
                    continue;
                }
                if res.len() < k {
                    res.push(OrderedNode::new(row_id, dist));
                } else if let Some(mut top) = res.peek_mut() {
                    *top = OrderedNode::new(row_id, dist);
                }
                if res.len() >= k
                    && let Some(node) = res.peek()
                {
                    match table.sum_cutoff(node.dist.0, score_diff) {
                        Some(sum) => cutoff = cutoff.min(sum),
                        None => break 'rescore,
                    }
                }
            }
        }
    }
}

/// Append the ids of the rows whose sum is at most `cutoff`, in ascending
/// order.
///
/// Comparing a fixed-size block of sums into a bitmask vectorizes, where a
/// per-row branch would mispredict on a sparse selection.
fn collect_sums_at_most(sums: &[u16], cutoff: u16, ids: &mut Vec<u32>) {
    const BLOCK: usize = 64;
    let mask = |block: &[u16]| {
        block.iter().enumerate().fold(0u64, |mask, (i, &sum)| {
            mask | (u64::from(sum <= cutoff) << i)
        })
    };
    let (blocks, tail) = sums.as_chunks::<BLOCK>();
    let masks = blocks
        .iter()
        .map(|block| mask(block))
        .chain(std::iter::once(mask(tail)));
    for (block_idx, mut mask) in masks.enumerate() {
        let start = (block_idx * BLOCK) as u32;
        while mask != 0 {
            ids.push(start + mask.trailing_zeros());
            mask &= mask - 1;
        }
    }
}

/// Sort `ids` by their sums and return the sorted ids, which may be stored
/// past the input in `ids`.
///
/// Candidate sums usually span a narrow window, where a counting sort replaces
/// `n log n` indirect comparisons with a few linear passes.
fn sort_ids_by_sum<'a>(ids: &'a mut Vec<u32>, sums: &[u16]) -> &'a [u32] {
    /// Sum range always sorted by counting. Its 16 KiB of u32 buckets stay in
    /// L1 and cost about as much as a small comparison sort, and it covers the
    /// whole sum span of 16 sub-vectors (`16 * 255` units). Wider ranges use
    /// counting only up to twice the candidate count, which keeps the sort
    /// linear in the candidates.
    const MIN_COUNTING_RANGE: usize = 4096;
    let num_ids = ids.len();
    let Some((min_sum, max_sum)) =
        ids.iter()
            .map(|&id| sums[id as usize])
            .fold(None, |range, sum| {
                let (min, max) = range.unwrap_or((sum, sum));
                Some((min.min(sum), max.max(sum)))
            })
    else {
        return ids;
    };
    let range = usize::from(max_sum - min_sum) + 1;
    if range > MIN_COUNTING_RANGE.max(2 * num_ids) {
        ids.sort_unstable_by_key(|&id| sums[id as usize]);
        return ids;
    }

    ids.resize(2 * num_ids + range, 0);
    let (unsorted, rest) = ids.split_at_mut(num_ids);
    let (starts, sorted) = rest.split_at_mut(range);
    for &id in unsorted.iter() {
        starts[usize::from(sums[id as usize] - min_sum)] += 1;
    }
    let mut start = 0;
    for count in starts.iter_mut() {
        (*count, start) = (start, start + *count);
    }
    for &id in unsorted.iter() {
        let start = &mut starts[usize::from(sums[id as usize] - min_sum)];
        sorted[*start as usize] = id;
        *start += 1;
    }
    sorted
}

/// How many rows the fused filter of a full-heap scan may admit before it
/// switches to storing every sum.
///
/// The store path's extra passes cost well under a nanosecond per row, while
/// each admitted row costs a few to push and sort, more when a wide sum range
/// sends the sort to comparisons. Switching is not free either: the rows after
/// the switch are stored through the filter's callback, which is slower than
/// the plain store kernel. On the x86 `pq4_topk_prefilled` bench, a heap
/// admitting all 1024 rows (m=96, k=100) ran the fused path at 0.55x the store
/// path and 0.92x with this budget, while budgets of `num_rows / 32` and
/// `num_rows / 64` switched more often and lowered the bench's geomean against
/// the store path from 1.03x to 1.01x and 1.00x.
///
/// A heap that admits a few percent of a large partition stays within the
/// budget yet can cost more than the store path, whose k-th sum bound comes
/// from the partition's own rows: with m=64, rows=16384, k=10 and a heap at
/// twice the k-th distance, the filter admits about 1000 rows where that bound
/// keeps about 90, and the scan runs at 0.87x the store path. No budget fixes
/// this case alone. Checking the budget against the rows passed so far
/// (`k + passed_rows / 8` after each batch) never switched here and matched
/// this budget within noise, `passed_rows / 16` still did not switch, and
/// `passed_rows / 32` raised the case to 0.93x but slowed k=100 heaps at 1.2
/// and 2.0 times the k-th distance to 0.85x-0.88x and the geomean to 1.03x.
fn fused_candidate_budget(num_rows: usize, k: usize) -> usize {
    k + num_rows / 8
}

/// An upper bound of the k-th smallest value in `sums`, or `None` if there are
/// fewer than `k` sums. Each of about `4 * k` contiguous blocks contributes its
/// minimum, a distinct row, so the k-th smallest block minimum is reached by at
/// least `k` rows while costing only a vectorizable pass and a small selection.
fn kth_smallest_sum_bound(
    sums: &[u16],
    k: usize,
    block_mins: &mut Vec<u32>,
    mask: Option<&RowAddrMask>,
    row_id: &impl Fn(u32) -> u64,
) -> Option<u16> {
    if k == 0 || sums.len() < k {
        return None;
    }
    let block_len = (sums.len() / (4 * k)).max(1);
    block_mins.clear();
    for (i, block) in sums.chunks(block_len).enumerate() {
        let min = block.iter().copied().min()?;
        // Each minimum needs a live witness. Skipping a block with a
        // deleted minimum only loosens this optional initial bound.
        if let Some(mask) = mask {
            let first = block.iter().position(|&sum| sum == min)?;
            if !mask.selected(row_id((i * block_len + first) as u32)) {
                continue;
            }
        }
        block_mins.push(u32::from(min));
    }
    if block_mins.len() < k {
        return None;
    }
    let (_, kth, _) = block_mins.select_nth_unstable(k - 1);
    Some(*kth as u16)
}

type PairwiseL2SubvectorFn = unsafe fn(u64, &[f32], &mut [f32]);

lance_core::dispatch! {
    static PAIRWISE_SUBVECTOR_L2_F32: Dispatch<PairwiseL2SubvectorFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[
                PAIRWISE_SUBVECTOR_L2_F32_AVX512,
                PAIRWISE_SUBVECTOR_L2_F32_AVX_FMA,
                PAIRWISE_SUBVECTOR_L2_F32_PORTABLE,
            ]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            &[PAIRWISE_SUBVECTOR_L2_F32_PORTABLE]
        }
    };
}

#[inline(always)]
fn fma_or_mul_add<const FMA: bool>(a: f32, b: f32, acc: f32) -> f32 {
    if FMA { a.mul_add(b, acc) } else { acc + a * b }
}

/// Mirror the strict upper triangle of a `num_centroids x num_centroids`
/// sub-vector table into its lower triangle in `16x16` blocks so power-of-two
/// strides (e.g. 256 * 4 B = 1 KiB) do not thrash L1 cache sets.
fn mirror_upper_triangle_tiled(sub_table: &mut [f32], num_centroids: usize) {
    const BLOCK: usize = 16;
    for bi in (0..num_centroids).step_by(BLOCK) {
        let i_end = (bi + BLOCK).min(num_centroids);
        for i in bi..i_end {
            let row_i = i * num_centroids;
            for j in (i + 1)..i_end {
                sub_table[j * num_centroids + i] = sub_table[row_i + j];
            }
        }
        for bj in (bi + BLOCK..num_centroids).step_by(BLOCK) {
            let j_end = (bj + BLOCK).min(num_centroids);
            for j in bj..j_end {
                let dst_row = j * num_centroids;
                for i in bi..i_end {
                    sub_table[dst_row + i] = sub_table[i * num_centroids + j];
                }
            }
        }
    }
}

#[inline(always)]
fn fill_pairwise_l2_f32<const FMA: bool>(
    transposed: &[f32],
    num_centroids: usize,
    sub_table: &mut [f32],
) {
    for i in 0..num_centroids {
        let out = &mut sub_table[i * num_centroids..(i + 1) * num_centroids];
        let mut j = i & !15;
        while j + 16 <= num_centroids {
            let mut acc = [0.0_f32; 16];
            for dim_row in transposed.chunks_exact(num_centroids) {
                let q = dim_row[i];
                let targets: &[f32; 16] = dim_row[j..j + 16].try_into().unwrap();
                for k in 0..16 {
                    let diff = q - targets[k];
                    acc[k] = fma_or_mul_add::<FMA>(diff, diff, acc[k]);
                }
            }
            out[j..j + 16].copy_from_slice(&acc);
            j += 16;
        }
        for jj in j.max(i)..num_centroids {
            let mut acc = 0.0_f32;
            for dim_row in transposed.chunks_exact(num_centroids) {
                let diff = dim_row[i] - dim_row[jj];
                acc = fma_or_mul_add::<FMA>(diff, diff, acc);
            }
            out[jj] = acc;
        }
    }
}

#[inline(always)]
fn fill_pairwise_l2_subvector_f32_impl<const FMA: bool>(
    num_centroids: u64,
    transposed: &[f32],
    sub_table: &mut [f32],
) {
    let num_centroids = num_centroids as usize;
    assert!(num_centroids > 0);
    assert!(transposed.len().is_multiple_of(num_centroids));
    assert_eq!(sub_table.len(), num_centroids * num_centroids);
    fill_pairwise_l2_f32::<FMA>(transposed, num_centroids, sub_table);
    mirror_upper_triangle_tiled(sub_table, num_centroids);
}

#[cfg(target_arch = "x86_64")]
lance_core::target_kernel! {
    #[target_features("avx512f", "fma")]
    #[candidate(PAIRWISE_SUBVECTOR_L2_F32_AVX512: PairwiseL2SubvectorFn)]
    fn fill_pairwise_l2_subvector_f32_avx512(
        num_centroids: u64,
        transposed: &[f32],
        sub_table: &mut [f32],
    ) {
        fill_pairwise_l2_subvector_f32_impl::<true>(num_centroids, transposed, sub_table);
    }
}

#[cfg(target_arch = "x86_64")]
lance_core::target_kernel! {
    #[target_features("avx", "fma")]
    #[candidate(PAIRWISE_SUBVECTOR_L2_F32_AVX_FMA: PairwiseL2SubvectorFn)]
    fn fill_pairwise_l2_subvector_f32_avx_fma(
        num_centroids: u64,
        transposed: &[f32],
        sub_table: &mut [f32],
    ) {
        fill_pairwise_l2_subvector_f32_impl::<true>(num_centroids, transposed, sub_table);
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(PAIRWISE_SUBVECTOR_L2_F32_PORTABLE: PairwiseL2SubvectorFn)]
    fn fill_pairwise_l2_subvector_f32_portable(
        num_centroids: u64,
        transposed: &[f32],
        sub_table: &mut [f32],
    ) {
        const PORTABLE_FMA: bool = cfg!(target_arch = "aarch64");
        fill_pairwise_l2_subvector_f32_impl::<PORTABLE_FMA>(num_centroids, transposed, sub_table);
    }
}

/// Fill the pairwise `Dot` or `Cosine` sub-vector table using `T::dot_pair_batch_into`
/// over the upper triangle so per-vector reduction order and orthogonal cancellation
/// match `T::dot` bit-for-bit across all element types and SIMD tiers.
fn fill_pairwise_dot_or_cosine<T: Cosine>(
    centroids: &[T],
    num_centroids: usize,
    sub_vector_width: usize,
    distance_type: DistanceType,
    norms: &[f32],
    sub_table: &mut [f32],
) {
    assert_eq!(centroids.len(), num_centroids * sub_vector_width);
    assert_eq!(sub_table.len(), num_centroids * num_centroids);
    if distance_type == DistanceType::Cosine {
        assert_eq!(norms.len(), num_centroids);
    }

    for i in 0..num_centroids {
        let query_offset = i * sub_vector_width;
        let query = &centroids[query_offset..query_offset + sub_vector_width];
        let targets = &centroids[query_offset..];
        let row = &mut sub_table[i * num_centroids + i..(i + 1) * num_centroids];
        T::dot_pair_batch_into(query, targets, sub_vector_width, row);
        match distance_type {
            DistanceType::Dot => {
                for dist in row.iter_mut() {
                    *dist = 1.0 - *dist;
                }
            }
            DistanceType::Cosine => {
                let norm_i = norms[i];
                for (dist, &norm_j) in row.iter_mut().zip(&norms[i..]) {
                    *dist = 1.0 - *dist / (norm_i * norm_j);
                }
            }
            other => unimplemented!("Unsupported distance type for pairwise table: {other}"),
        }
    }
    mirror_upper_triangle_tiled(sub_table, num_centroids);
}

#[derive(Default)]
pub(crate) struct F32PairwiseScratch {
    /// Holds transposed SoA `f32` centroids for `L2`.
    transposed: Vec<f32>,
    norms: Vec<f32>,
}

pub(crate) trait PairwiseDistanceElement: L2 + Cosine + Dot {
    type Scratch: Default;

    fn fill_subvector_pairwise_table(
        centroids: &[Self],
        num_centroids: usize,
        sub_vector_width: usize,
        distance_type: DistanceType,
        scratch: &mut Self::Scratch,
        sub_table: &mut [f32],
    );
}

fn fill_subvector_norms<T: Cosine>(
    centroids: &[T],
    num_centroids: usize,
    sub_vector_width: usize,
    norms: &mut Vec<f32>,
) {
    norms.resize(num_centroids, 0.0);
    for (norm, centroid) in norms
        .iter_mut()
        .zip(centroids.chunks_exact(sub_vector_width))
    {
        *norm = norm_l2(centroid);
    }
}

fn fill_subvector_pairwise_l2_via_f32<T: Copy>(
    centroids: &[T],
    num_centroids: usize,
    sub_vector_width: usize,
    transposed: &mut Vec<f32>,
    sub_table: &mut [f32],
    to_f32: impl Fn(T) -> f32,
) {
    transposed.resize(num_centroids * sub_vector_width, 0.0);
    for (c, centroid) in centroids.chunks_exact(sub_vector_width).enumerate() {
        for (d, &val) in centroid.iter().enumerate() {
            transposed[d * num_centroids + c] = to_f32(val);
        }
    }
    PAIRWISE_SUBVECTOR_L2_F32
        .get()
        .call(num_centroids as u64, transposed, sub_table);
}

fn fill_subvector_pairwise_native_dot<T: Cosine + Copy>(
    centroids: &[T],
    num_centroids: usize,
    sub_vector_width: usize,
    distance_type: DistanceType,
    scratch: &mut F32PairwiseScratch,
    sub_table: &mut [f32],
    to_f32: impl Fn(T) -> f32,
) {
    match distance_type {
        DistanceType::L2 => fill_subvector_pairwise_l2_via_f32(
            centroids,
            num_centroids,
            sub_vector_width,
            &mut scratch.transposed,
            sub_table,
            to_f32,
        ),
        DistanceType::Dot => fill_pairwise_dot_or_cosine(
            centroids,
            num_centroids,
            sub_vector_width,
            distance_type,
            &[],
            sub_table,
        ),
        DistanceType::Cosine => {
            fill_subvector_norms(
                centroids,
                num_centroids,
                sub_vector_width,
                &mut scratch.norms,
            );
            fill_pairwise_dot_or_cosine(
                centroids,
                num_centroids,
                sub_vector_width,
                distance_type,
                &scratch.norms,
                sub_table,
            );
        }
        other => unimplemented!("Unsupported distance type for pairwise table: {other}"),
    }
}

macro_rules! impl_pairwise_native_dot {
    ($ty:ty, $to_f32:expr) => {
        impl PairwiseDistanceElement for $ty {
            type Scratch = F32PairwiseScratch;

            fn fill_subvector_pairwise_table(
                centroids: &[Self],
                num_centroids: usize,
                sub_vector_width: usize,
                distance_type: DistanceType,
                scratch: &mut Self::Scratch,
                sub_table: &mut [f32],
            ) {
                fill_subvector_pairwise_native_dot(
                    centroids,
                    num_centroids,
                    sub_vector_width,
                    distance_type,
                    scratch,
                    sub_table,
                    $to_f32,
                );
            }
        }
    };
}

impl_pairwise_native_dot!(f32, |v| v);
impl_pairwise_native_dot!(f16, f16::to_f32);
impl_pairwise_native_dot!(bf16, bf16::to_f32);

impl PairwiseDistanceElement for f64 {
    type Scratch = Vec<f32>;

    fn fill_subvector_pairwise_table(
        centroids: &[Self],
        num_centroids: usize,
        sub_vector_width: usize,
        distance_type: DistanceType,
        norms: &mut Self::Scratch,
        sub_table: &mut [f32],
    ) {
        if distance_type == DistanceType::Cosine {
            fill_subvector_norms(centroids, num_centroids, sub_vector_width, norms);
        }

        for i in 0..num_centroids {
            let query_offset = i * sub_vector_width;
            let query = &centroids[query_offset..query_offset + sub_vector_width];
            let targets = &centroids[query_offset..];
            let row = &mut sub_table[i * num_centroids + i..(i + 1) * num_centroids];
            match distance_type {
                DistanceType::L2 => {
                    l2_distance_batch_into(query, targets, sub_vector_width, row);
                }
                DistanceType::Dot => {
                    dot_distance_batch_into(query, targets, sub_vector_width, row);
                }
                DistanceType::Cosine => {
                    Self::dot_batch_into(query, targets, sub_vector_width, row);
                    let norm_i = norms[i];
                    for (dist, &norm_j) in row.iter_mut().zip(&norms[i..]) {
                        *dist = 1.0 - *dist / (norm_i * norm_j);
                    }
                }
                other => unimplemented!("Unsupported distance type for pairwise table: {other}"),
            }
        }
        mirror_upper_triangle_tiled(sub_table, num_centroids);
    }
}

pub(crate) fn build_pairwise_distance_table<T: PairwiseDistanceElement>(
    codebook: &[T],
    num_bits: u32,
    num_sub_vectors: usize,
    dimension: usize,
    distance_type: DistanceType,
) -> Vec<f32> {
    if !matches!(
        distance_type,
        DistanceType::L2 | DistanceType::Dot | DistanceType::Cosine
    ) {
        unimplemented!("Unsupported distance type for pairwise table: {distance_type}");
    }

    let num_centroids = 2_usize.pow(num_bits);
    let sub_vector_width = dimension / num_sub_vectors;
    let table_stride = num_centroids * num_centroids;
    let total_entries = num_sub_vectors * table_stride;

    if sub_vector_width == 0 {
        let fill = match distance_type {
            DistanceType::L2 => 0.0,
            DistanceType::Dot => 1.0,
            DistanceType::Cosine => f32::NAN,
            _ => unreachable!(),
        };
        return vec![fill; total_entries];
    }

    let mut result = vec![0.0_f32; total_entries];
    let mut scratch = T::Scratch::default();
    for (sub_vector_idx, sub_table) in result.chunks_exact_mut(table_stride).enumerate() {
        let sub_vector_offset = sub_vector_idx * num_centroids * sub_vector_width;
        let centroids =
            &codebook[sub_vector_offset..sub_vector_offset + num_centroids * sub_vector_width];
        T::fill_subvector_pairwise_table(
            centroids,
            num_centroids,
            sub_vector_width,
            distance_type,
            &mut scratch,
            sub_table,
        );
    }
    result
}

fn distance_table_from_codes(
    pairwise_distance_table: &[f32],
    num_bits: u32,
    num_sub_vectors: usize,
    query_codes: impl Iterator<Item = u8>,
) -> Vec<f32> {
    let num_centroids = 2_usize.pow(num_bits);
    let mut distance_table = Vec::with_capacity(num_sub_vectors * num_centroids);
    if num_bits == 4 {
        for (byte_idx, query_code) in query_codes.enumerate() {
            let current_idx = (query_code & 0x0F) as usize;
            let current_sub_vector_idx = 2 * byte_idx;
            extend_pairwise_distance_row(
                &mut distance_table,
                pairwise_distance_table,
                num_centroids,
                current_sub_vector_idx,
                current_idx,
            );

            let next_idx = (query_code >> 4) as usize;
            let next_sub_vector_idx = current_sub_vector_idx + 1;
            extend_pairwise_distance_row(
                &mut distance_table,
                pairwise_distance_table,
                num_centroids,
                next_sub_vector_idx,
                next_idx,
            );
        }
    } else {
        for (sub_vector_idx, query_code) in query_codes.enumerate() {
            extend_pairwise_distance_row(
                &mut distance_table,
                pairwise_distance_table,
                num_centroids,
                sub_vector_idx,
                query_code as usize,
            );
        }
    }
    distance_table
}

fn extend_pairwise_distance_row(
    distance_table: &mut Vec<f32>,
    pairwise_distance_table: &[f32],
    num_centroids: usize,
    sub_vector_idx: usize,
    query_centroid_idx: usize,
) {
    let start = (sub_vector_idx * num_centroids + query_centroid_idx) * num_centroids;
    distance_table.extend_from_slice(&pairwise_distance_table[start..start + num_centroids]);
}

fn pq_code_distance(
    pairwise_distance_table: &[f32],
    num_bits: u32,
    num_sub_vectors: usize,
    lhs_codes: impl Iterator<Item = u8>,
    rhs_codes: impl Iterator<Item = u8>,
    distance_type: DistanceType,
) -> f32 {
    let num_centroids = 2_usize.pow(num_bits);
    let dist = if num_bits == 4 {
        lhs_codes
            .zip(rhs_codes)
            .enumerate()
            .map(|(byte_idx, (lhs, rhs))| {
                let current_sub_vector_idx = 2 * byte_idx;
                pairwise_distance(
                    pairwise_distance_table,
                    num_centroids,
                    current_sub_vector_idx,
                    (lhs & 0x0F) as usize,
                    (rhs & 0x0F) as usize,
                ) + pairwise_distance(
                    pairwise_distance_table,
                    num_centroids,
                    current_sub_vector_idx + 1,
                    (lhs >> 4) as usize,
                    (rhs >> 4) as usize,
                )
            })
            .sum()
    } else {
        lhs_codes
            .zip(rhs_codes)
            .enumerate()
            .map(|(sub_vector_idx, (lhs, rhs))| {
                pairwise_distance(
                    pairwise_distance_table,
                    num_centroids,
                    sub_vector_idx,
                    lhs as usize,
                    rhs as usize,
                )
            })
            .sum()
    };

    if distance_type == DistanceType::Dot {
        dist - (num_sub_vectors as f32 - 1.0)
    } else {
        dist
    }
}

fn pairwise_distance(
    pairwise_distance_table: &[f32],
    num_centroids: usize,
    sub_vector_idx: usize,
    query_centroid_idx: usize,
    centroid_idx: usize,
) -> f32 {
    pairwise_distance_table
        [(sub_vector_idx * num_centroids + query_centroid_idx) * num_centroids + centroid_idx]
}

fn get_pq_code(
    pq_code: &[u8],
    num_bits: u32,
    num_sub_vectors: usize,
    id: u32,
) -> impl Iterator<Item = u8> + '_ {
    let num_bytes = if num_bits == 4 {
        num_sub_vectors / 2
    } else {
        num_sub_vectors
    };

    let num_vectors = pq_code.len() / num_bytes;
    pq_code
        .iter()
        .skip(id as usize)
        .step_by(num_vectors)
        .copied()
        .exact_size(num_bytes)
}

#[cfg(test)]
fn get_centroids<T: Clone>(
    codebook: &[T],
    num_bits: u32,
    num_sub_vectors: usize,
    dimension: usize,
    codes: impl Iterator<Item = u8>,
) -> Vec<T> {
    // codebook[i][j] is the j-th centroid of the i-th sub-vector.
    // the codebook is stored as a flat array, codebook[i * num_centroids + j] = codebook[i][j]

    if num_bits == 4 {
        return get_centroids_4bit(codebook, num_sub_vectors, dimension, codes);
    }

    let num_centroids: usize = 2_usize.pow(8);
    let sub_vector_width = dimension / num_sub_vectors;
    let mut centroids = Vec::with_capacity(dimension);
    for (sub_vec_idx, centroid_idx) in codes.enumerate() {
        let centroid_idx = centroid_idx as usize;
        let centroid = &codebook[sub_vec_idx * num_centroids * sub_vector_width
            + centroid_idx * sub_vector_width
            ..sub_vec_idx * num_centroids * sub_vector_width
                + (centroid_idx + 1) * sub_vector_width];
        centroids.extend_from_slice(centroid);
    }
    centroids
}

#[cfg(test)]
fn get_centroids_4bit<T: Clone>(
    codebook: &[T],
    num_sub_vectors: usize,
    dimension: usize,
    codes: impl Iterator<Item = u8>,
) -> Vec<T> {
    let num_centroids: usize = 16;
    let sub_vector_width = dimension / num_sub_vectors;
    let mut centroids = Vec::with_capacity(dimension);
    for (sub_vec_idx, centroid_idx) in codes.into_iter().enumerate() {
        let current_idx = (centroid_idx & 0x0F) as usize;
        let offset = 2 * sub_vec_idx * num_centroids * sub_vector_width;
        let current_centroid = &codebook[offset + current_idx * sub_vector_width
            ..offset + (current_idx + 1) * sub_vector_width];
        centroids.extend_from_slice(current_centroid);

        let next_idx = (centroid_idx >> 4) as usize;
        let offset = (2 * sub_vec_idx + 1) * num_centroids * sub_vector_width;
        let next_centroid = &codebook
            [offset + next_idx * sub_vector_width..offset + (next_idx + 1) * sub_vector_width];
        centroids.extend_from_slice(next_centroid);
    }
    centroids
}

#[cfg(test)]
mod tests {
    use crate::vector::{
        DISTANCE_TYPE_KEY,
        ivf::storage::IVF_METADATA_KEY,
        quantizer::{Quantization, Quantizer},
        storage::{IvfQuantizationStorage, QueryScratch, STORAGE_METADATA_KEY, StorageBuilder},
    };

    use super::*;

    use approx::assert_relative_eq;
    use arrow_array::{Float16Array, Float32Array, UInt32Array};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::ROW_ID_FIELD;
    use lance_core::cache::LanceCache;
    use lance_encoding::decoder::DecoderPlugins;
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_file::versions::v2_1;
    use lance_file::writer::FileWriterOptions;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use rstest::rstest;

    const DIM: usize = 32;
    const TOTAL: usize = 512;
    const NUM_SUB_VECTORS: usize = 16;

    /// The JSON shapes v3 writers produced before 0.25 parse, and the current
    /// shape still serializes as `nbits`, which every release since 0.25 requires.
    #[rstest]
    #[case::before_0_19_2("num_bits", vec![1, 2, 3], None)]
    #[case::before_0_25("num_bits", vec![1, 2, 3], Some(true))]
    #[case::current("nbits", vec![], Some(true))]
    fn test_pq_metadata_compatibility(
        #[case] bits_key: &str,
        #[case] codebook_tensor: Vec<u8>,
        #[case] transposed: Option<bool>,
    ) {
        let mut json = serde_json::json!({
            "codebook_position": 123,
            bits_key: 8,
            "num_sub_vectors": 2,
            "dimension": 8,
            "codebook_tensor": codebook_tensor,
        });
        if let Some(transposed) = transposed {
            json["transposed"] = serde_json::json!(transposed);
        }

        let metadata: ProductQuantizationMetadata = serde_json::from_value(json).unwrap();
        assert_eq!(metadata.codebook_position, 123);
        assert_eq!(metadata.nbits, 8);
        assert_eq!(metadata.num_sub_vectors, 2);
        assert_eq!(metadata.dimension, 8);
        assert!(metadata.codebook.is_none());
        assert_eq!(metadata.codebook_tensor, codebook_tensor);
        assert_eq!(metadata.transposed, transposed.unwrap_or_default());

        let serialized = serde_json::to_value(&metadata).unwrap();
        assert_eq!(serialized["nbits"], 8);
        assert!(serialized.get("num_bits").is_none());
    }

    async fn create_pq_storage() -> ProductQuantizationStorage {
        create_pq_storage_with_distance(DistanceType::Dot).await
    }

    async fn create_pq_storage_with_distance(
        distance_type: DistanceType,
    ) -> ProductQuantizationStorage {
        let codebook = Float32Array::from_iter_values((0..256 * DIM).map(|_| rand::random()));
        let codebook = FixedSizeListArray::try_new_from_values(codebook, DIM as i32).unwrap();
        let pq = ProductQuantizer::new(NUM_SUB_VECTORS, 8, DIM, codebook, distance_type);

        let schema = ArrowSchema::new(vec![
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Field::new_list_field(DataType::Float32, true).into(),
                    DIM as i32,
                ),
                true,
            ),
            ROW_ID_FIELD.clone(),
        ]);
        let vectors = Float32Array::from_iter_values((0..TOTAL * DIM).map(|_| rand::random()));
        let row_ids = UInt64Array::from_iter_values((0..TOTAL).map(|v| v as u64));
        let fsl = FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap();
        let batch =
            RecordBatch::try_new(schema.into(), vec![Arc::new(fsl), Arc::new(row_ids)]).unwrap();

        StorageBuilder::new("vec".to_owned(), pq.distance_type, pq, None)
            .unwrap()
            .build(vec![batch])
            .unwrap()
    }

    async fn create_pq_storage_with_extra_column() -> ProductQuantizationStorage {
        let codebook = Float32Array::from_iter_values((0..256 * DIM).map(|_| rand::random()));
        let codebook = FixedSizeListArray::try_new_from_values(codebook, DIM as i32).unwrap();
        let pq = ProductQuantizer::new(NUM_SUB_VECTORS, 8, DIM, codebook, DistanceType::Dot);

        let schema = ArrowSchema::new(vec![
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Field::new_list_field(DataType::Float32, true).into(),
                    DIM as i32,
                ),
                true,
            ),
            ROW_ID_FIELD.clone(),
            Field::new("extra", DataType::UInt32, true),
        ]);
        let vectors = Float32Array::from_iter_values((0..TOTAL * DIM).map(|_| rand::random()));
        let row_ids = UInt64Array::from_iter_values((0..TOTAL).map(|v| v as u64));
        let extra_column = UInt32Array::from_iter_values((0..TOTAL).map(|v| v as u32));
        let fsl = FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap();
        let batch = RecordBatch::try_new(
            schema.into(),
            vec![Arc::new(fsl), Arc::new(row_ids), Arc::new(extra_column)],
        )
        .unwrap();

        StorageBuilder::new("vec".to_owned(), pq.distance_type, pq, None)
            .unwrap()
            .build(vec![batch])
            .unwrap()
    }

    async fn write_partitioned_pq_file(storage: &ProductQuantizationStorage) -> FileReader {
        let store = Storage::memory();
        let path = Path::from("partitioned-pq.lance");
        let schema =
            lance_core::datatypes::Schema::try_from(storage.batch.schema().as_ref()).unwrap();
        let object_writer = store.create(&path).await.unwrap();
        let mut writer =
            v2_1::create_writer(object_writer, schema, FileWriterOptions::default()).unwrap();

        let mut metadata = storage.metadata.clone();
        let codebook_tensor: pb::Tensor =
            pb::Tensor::try_from(metadata.codebook.as_ref().unwrap()).unwrap();
        let codebook_position = writer
            .add_global_buffer(Bytes::from(codebook_tensor.encode_to_vec()))
            .await
            .unwrap();
        metadata.codebook_position = codebook_position as usize;

        writer.add_schema_metadata(DISTANCE_TYPE_KEY, storage.distance_type.to_string());
        let metadata_json = serde_json::to_string(&metadata).unwrap();
        writer.add_schema_metadata(
            STORAGE_METADATA_KEY,
            serde_json::to_string(&vec![metadata_json]).unwrap(),
        );

        let partition_rows = (TOTAL / 2) as u32;
        let ivf = pb::Ivf {
            lengths: vec![partition_rows; 2],
            offsets: vec![0, u64::from(partition_rows)],
            ..Default::default()
        };
        let ivf_position = writer
            .add_global_buffer(Bytes::from(ivf.encode_to_vec()))
            .await
            .unwrap();
        writer.add_schema_metadata(IVF_METADATA_KEY, ivf_position.to_string());
        writer.write_batch(&storage.batch).await.unwrap();
        writer.finish().await.unwrap();

        let scheduler = ScanScheduler::new(
            Arc::new(store.clone()),
            SchedulerConfig::max_bandwidth(&store),
        );
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn test_build_pq_storage() {
        let storage = create_pq_storage().await;
        assert_eq!(storage.len(), TOTAL);
        assert_eq!(storage.metadata.num_sub_vectors, NUM_SUB_VECTORS);
        assert_eq!(
            storage.metadata.codebook.as_ref().unwrap().values().len(),
            256 * DIM
        );
        assert_eq!(storage.pq_code.len(), TOTAL * NUM_SUB_VECTORS);
        assert_eq!(storage.row_ids.len(), TOTAL);
    }

    fn create_4bit_pq_storage(
        rows: usize,
        distance_type: DistanceType,
    ) -> ProductQuantizationStorage {
        let mut rng = StdRng::seed_from_u64(rows as u64);
        let codebook = Float32Array::from_iter_values((0..16 * DIM).map(|_| rng.random()));
        let codebook = FixedSizeListArray::try_new_from_values(codebook, DIM as i32).unwrap();
        let pq = ProductQuantizer::new(NUM_SUB_VECTORS, 4, DIM, codebook, distance_type);
        let schema = ArrowSchema::new(vec![
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Field::new_list_field(DataType::Float32, true).into(),
                    DIM as i32,
                ),
                true,
            ),
            ROW_ID_FIELD.clone(),
        ]);
        let vectors = Float32Array::from_iter_values((0..rows * DIM).map(|_| rng.random()));
        let fsl = FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap();
        let row_ids = UInt64Array::from_iter_values(0..rows as u64);
        let batch =
            RecordBatch::try_new(schema.into(), vec![Arc::new(fsl), Arc::new(row_ids)]).unwrap();
        StorageBuilder::new("vec".to_owned(), distance_type, pq, None)
            .unwrap()
            .build(vec![batch])
            .unwrap()
    }

    /// The filtered scan must rank exactly the accepted rows, with the same
    /// distances as `distance()`, for both code widths and distance types,
    /// from an empty heap or one holding another partition's rows.
    #[rstest]
    #[tokio::test]
    async fn test_filtered_accumulate_topk_matches_per_row(
        #[values(4, 8)] num_bits: usize,
        #[values(DistanceType::L2, DistanceType::Dot)] distance_type: DistanceType,
        #[values(false, true)] prefilled: bool,
    ) {
        let rows = TOTAL;
        let k = 10;
        let storage = if num_bits == 4 {
            create_4bit_pq_storage(rows, distance_type)
        } else {
            create_pq_storage_with_distance(distance_type).await
        };
        let query: ArrayRef = Arc::new(Float32Array::from_iter_values(
            (0..DIM).map(|v| v as f32 / DIM as f32),
        ));
        let calc = storage.dist_calculator(query, 0.0);
        // Two rows in three: more than one 256-row chunk out of TOTAL rows.
        let accept = |row_id: u64| !row_id.is_multiple_of(3);
        let mut expected = BinaryHeap::with_capacity(k);
        let mut actual = BinaryHeap::with_capacity(k);
        if prefilled {
            for row in 0..5u64 {
                let node = OrderedNode::new(1 << 40 | row, OrderedFloat(2.0 + row as f32));
                expected.push(node.clone());
                actual.push(node);
            }
        }
        for id in 0..rows as u32 {
            let row_id = storage.row_id(id);
            if !accept(row_id) {
                continue;
            }
            let dist = OrderedFloat(calc.distance(id));
            if expected.len() < k {
                expected.push(OrderedNode::new(row_id, dist));
            } else if expected.peek().is_some_and(|worst| worst.dist > dist) {
                expected.pop();
                expected.push(OrderedNode::new(row_id, dist));
            }
        }
        // Both highly selective offsets and a nearly complete partition must
        // agree with the individual score, including the partial final block.
        for modulus in [2, 13] {
            let ids: Vec<_> = (0..rows as u32).filter(|id| id % modulus != 0).collect();
            let mut actual = Vec::new();
            assert!(
                calc.try_visit_selected_distances(&ids, &mut Vec::new(), |id, score| {
                    actual.push((id, score.to_bits()));
                })
            );
            assert_eq!(
                actual,
                ids.iter()
                    .map(|&id| (id, calc.distance(id).to_bits()))
                    .collect::<Vec<_>>()
            );
        }
        let mut scratch = QueryScratch::new();
        calc.accumulate_filtered_topk_with_scratch(
            k,
            None,
            None,
            (0..rows as u32).map(|id| (id, storage.row_id(id))),
            accept,
            &mut actual,
            &mut scratch.distances,
            &mut scratch.u16,
            &mut scratch.u8,
            &mut scratch.u32,
        );
        let key = |heap: BinaryHeap<OrderedNode<u64>>| {
            let mut nodes = heap.into_sorted_vec();
            nodes.sort_by_key(|node| (node.dist.0.to_bits(), node.id));
            nodes
                .into_iter()
                .map(|node| (node.id, node.dist.0.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(key(actual), key(expected));
    }

    #[test]
    fn test_pq4_deleted_rows_cannot_set_initial_cutoff() {
        let storage = create_4bit_pq_storage(1024, DistanceType::L2);
        let query: ArrayRef = Arc::new(Float32Array::from_iter_values(
            (0..DIM).map(|i| i as f32 / DIM as f32),
        ));
        let calc = storage.dist_calculator(query, 0.0);
        let mut by_distance: Vec<_> = (0..storage.len() as u32)
            .map(|id| (OrderedFloat(calc.distance(id)), storage.row_id(id)))
            .collect();
        by_distance.sort_by_key(|&(distance, _)| distance);
        let k = 10;
        let (blocked, live) = by_distance.split_at(by_distance.len() - k);
        let mask = RowAddrMask::from_block(blocked.iter().map(|&(_, row_id)| row_id).collect());
        let mut actual = BinaryHeap::new();
        calc.accumulate_topk_with_mask(
            k,
            None,
            None,
            |id| storage.row_id(id),
            Some(&mask),
            &mut actual,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
        // Even the farthest k must be returned if every closer row was deleted.
        let mut actual: Vec<_> = actual
            .into_iter()
            .map(|node| (node.id, node.dist.0.to_bits()))
            .collect();
        let mut expected: Vec<_> = live
            .iter()
            .map(|&(dist, id)| (id, dist.0.to_bits()))
            .collect();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }

    /// The 4-bit bulk scan must select the same top-k, with the same
    /// distances, as scoring every row with `distance()`, from an empty heap or
    /// one already holding another partition's rows, with or without bounds.
    #[rstest]
    fn test_4bit_accumulate_topk_matches_per_row(
        #[values(DistanceType::L2, DistanceType::Dot)] distance_type: DistanceType,
        #[values((5, 10), (1000, 10), (5000, 100))] rows_and_k: (usize, usize),
        #[values(false, true)] prefilled: bool,
        #[values(false, true)] bounded: bool,
    ) {
        let (rows, k) = rows_and_k;
        let storage = create_4bit_pq_storage(rows, distance_type);
        let mut rng = StdRng::seed_from_u64(7);
        let query: ArrayRef = Arc::new(Float32Array::from_iter_values(
            (0..DIM).map(|_| rng.random::<f32>()),
        ));
        let calc = storage.dist_calculator(query, 0.0);
        let exact = (0..rows as u32)
            .map(|id| calc.distance(id))
            .collect::<Vec<_>>();
        let mut sorted = exact.clone();
        sorted.sort_by(f32::total_cmp);
        let (lower_bound, upper_bound) = if bounded {
            (Some(sorted[rows / 5]), Some(sorted[rows * 4 / 5]))
        } else {
            (None, None)
        };
        let mut heap = BinaryHeap::new();
        if prefilled {
            for (i, dist) in sorted.iter().step_by(3).take(k).enumerate() {
                heap.push(OrderedNode::new(u64::MAX - i as u64, OrderedFloat(*dist)));
            }
        }
        let row_id = |id: u32| id as u64 + 1_000_000;
        let mut expected = heap.clone();
        accumulate_distances_into_heap(
            k,
            lower_bound,
            upper_bound,
            row_id,
            None,
            &mut expected,
            &exact,
        );

        let mut actual = heap;
        calc.accumulate_topk_with_scratch(
            k,
            lower_bound,
            upper_bound,
            row_id,
            &mut actual,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
        // Rows tied at the k-th distance may be kept in either order, so
        // compare the selected distances and check each row's own distance.
        let dists = |heap: &BinaryHeap<OrderedNode<u64>>| {
            let mut dists = heap
                .iter()
                .map(|node| node.dist.0.to_bits())
                .collect::<Vec<_>>();
            dists.sort_unstable();
            dists
        };
        assert_eq!(dists(&actual), dists(&expected));
        for node in &actual {
            // Prefilled nodes carry ids far above every row's.
            if let Some(id) = node
                .id
                .checked_sub(1_000_000)
                .filter(|&id| id < rows as u64)
            {
                assert_eq!(node.dist.0.to_bits(), exact[id as usize].to_bits());
            }
        }
    }

    #[rstest]
    #[case::l2(DistanceType::L2)]
    #[case::dot(DistanceType::Dot)]
    #[tokio::test]
    async fn test_distance_all(#[case] distance_type: DistanceType) {
        let storage = create_pq_storage_with_distance(distance_type).await;
        assert!(storage.l2_targets.is_none());
        assert!(storage.dot_targets.is_none());
        let query = Arc::new(Float32Array::from_iter_values((0..DIM).map(|v| v as f32)));
        let dist_calc = storage.dist_calculator(query, 0.0);
        let expected = (0..storage.len())
            .map(|id| dist_calc.distance(id as u32))
            .collect::<Vec<_>>();
        let distances = dist_calc.distance_all(100);
        assert_eq!(distances, expected);
    }

    /// An f16 PQ8 codebook shares the quantizer's prepared L2 targets and
    /// scores through them within rounding of the generic f16 kernel.
    #[test]
    fn test_f16_pq8_uses_prepared_l2_targets() {
        let mut rng = StdRng::seed_from_u64(16);
        let codebook = Float16Array::from_iter_values(
            (0..256 * DIM).map(|_| half::f16::from_f32(rng.random())),
        );
        let codebook = FixedSizeListArray::try_new_from_values(codebook, DIM as i32).unwrap();
        let pq = ProductQuantizer::new(NUM_SUB_VECTORS, 8, DIM, codebook, DistanceType::L2);
        assert!(pq.l2_targets.is_some());
        let schema = ArrowSchema::new(vec![
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Field::new_list_field(DataType::Float16, true).into(),
                    DIM as i32,
                ),
                true,
            ),
            ROW_ID_FIELD.clone(),
        ]);
        let vectors = Float16Array::from_iter_values(
            (0..TOTAL * DIM).map(|_| half::f16::from_f32(rng.random())),
        );
        let fsl = FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap();
        let row_ids = UInt64Array::from_iter_values(0..TOTAL as u64);
        let batch =
            RecordBatch::try_new(schema.into(), vec![Arc::new(fsl), Arc::new(row_ids)]).unwrap();
        // The builder never attaches targets; partition loads do.
        let generic = StorageBuilder::new("vec".to_owned(), DistanceType::L2, pq, None)
            .unwrap()
            .build(vec![batch])
            .unwrap();
        assert!(generic.l2_targets.is_none());
        let quantizer =
            ProductQuantizer::from_metadata(generic.metadata(), DistanceType::L2).unwrap();
        let prepared = ProductQuantizationStorage::try_from_batch_with_quantizer(
            generic.batch.clone(),
            &quantizer,
            generic.metadata(),
            DistanceType::L2,
            None,
        )
        .unwrap();
        assert!(prepared.l2_targets.is_some());
        let query: ArrayRef = Arc::new(Float16Array::from_iter_values(
            (0..DIM).map(|_| half::f16::from_f32(rng.random())),
        ));
        let prepared = prepared
            .dist_calculator(query.clone(), 0.0)
            .distance_all(TOTAL);
        let generic = generic.dist_calculator(query, 0.0).distance_all(TOTAL);
        assert_eq!(prepared.len(), TOTAL);
        for (prepared, generic) in prepared.iter().zip(&generic) {
            assert_relative_eq!(prepared, generic, max_relative = 1e-3);
        }
    }

    #[test]
    fn test_partition_search_prepared_targets_are_f32_pq8_only() {
        let source = create_4bit_pq_storage(TOTAL, DistanceType::L2);
        let Quantizer::Product(quantizer) =
            ProductQuantizer::from_metadata(source.metadata(), DistanceType::L2).unwrap()
        else {
            unreachable!();
        };
        assert!(quantizer.l2_targets.is_some());

        let storage = ProductQuantizationStorage::try_from_batch_with_quantizer(
            source.batch.clone(),
            &Quantizer::Product(quantizer),
            source.metadata(),
            DistanceType::L2,
            None,
        )
        .unwrap();
        assert!(storage.l2_targets.is_none());
    }

    #[rstest]
    #[case::l2(DistanceType::L2)]
    #[case::dot(DistanceType::Dot)]
    #[tokio::test]
    async fn test_partition_storages_share_prepared_targets(#[case] distance_type: DistanceType) {
        let source = create_pq_storage_with_distance(distance_type).await;
        let quantizer = ProductQuantizer::from_metadata(source.metadata(), distance_type).unwrap();
        let first = ProductQuantizationStorage::try_from_batch_with_quantizer(
            source.batch.clone(),
            &quantizer,
            source.metadata(),
            distance_type,
            None,
        )
        .unwrap();
        let second = ProductQuantizationStorage::try_from_batch_with_quantizer(
            source.batch.clone(),
            &quantizer,
            source.metadata(),
            distance_type,
            None,
        )
        .unwrap();

        match distance_type {
            DistanceType::L2 => {
                let first_targets = first.l2_targets.as_ref().unwrap();
                assert_eq!(first_targets.len(), NUM_SUB_VECTORS);
                assert!(Arc::ptr_eq(
                    first_targets,
                    second.l2_targets.as_ref().unwrap()
                ));
            }
            DistanceType::Dot => {
                let first_targets = first.dot_targets.as_ref().unwrap();
                assert_eq!(first_targets.len(), NUM_SUB_VECTORS);
                assert!(Arc::ptr_eq(
                    first_targets,
                    second.dot_targets.as_ref().unwrap()
                ));
            }
            _ => unreachable!(),
        }

        let query = Arc::new(Float32Array::from_iter_values((0..DIM).map(|v| v as f32)));
        let prepared_table = first.dist_calculator(query.clone(), 0.0).distance_table;
        let generic_table = source.dist_calculator(query.clone(), 0.0).distance_table;
        assert_eq!(prepared_table.len(), generic_table.len());
        for (actual, expected) in prepared_table.iter().zip(&generic_table) {
            assert_relative_eq!(actual, expected, epsilon = 1e-5, max_relative = 1e-5);
        }
        let calculator = first.dist_calculator(query, 0.0);
        let expected = (0..first.len())
            .map(|id| calculator.distance(id as u32))
            .collect::<Vec<_>>();
        assert_eq!(calculator.distance_all(100), expected);
    }

    /// Both partition-loading paths must carry the retained index-level
    /// quantizer, so all loaded and prewarmed partitions share its prepared
    /// targets instead of building one copy per partition.
    #[rstest]
    #[case::l2(DistanceType::L2)]
    #[case::dot(DistanceType::Dot)]
    #[tokio::test]
    async fn test_load_and_prewarm_partitions_share_prepared_targets(
        #[case] distance_type: DistanceType,
    ) {
        let source = create_pq_storage_with_distance(distance_type).await;
        let reader = write_partitioned_pq_file(&source).await;
        let loader = IvfQuantizationStorage::<ProductQuantizer>::try_new(reader, None)
            .await
            .unwrap();

        let first = loader.load_partition(0, None).await.unwrap();
        let second = loader.load_partition(1, None).await.unwrap();
        let first_batch = loader.read_partition_batch(0, None).await.unwrap();
        let second_batch = loader.read_partition_batch(1, None).await.unwrap();
        let prewarmed_first = loader
            .materialize_partition_for_prewarm(vec![first_batch])
            .await
            .unwrap();
        let prewarmed_second = loader
            .materialize_partition_for_prewarm(vec![second_batch])
            .await
            .unwrap();

        let Quantizer::Product(index_quantizer) = loader.quantizer().unwrap() else {
            unreachable!();
        };
        match distance_type {
            DistanceType::L2 => {
                let index_targets = index_quantizer.l2_targets.as_ref().unwrap();
                assert!(Arc::ptr_eq(
                    index_targets,
                    first.l2_targets.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    index_targets,
                    second.l2_targets.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    index_targets,
                    prewarmed_first.l2_targets.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    index_targets,
                    prewarmed_second.l2_targets.as_ref().unwrap()
                ));
            }
            DistanceType::Dot => {
                let index_targets = index_quantizer.dot_targets.as_ref().unwrap();
                assert!(Arc::ptr_eq(
                    index_targets,
                    first.dot_targets.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    index_targets,
                    second.dot_targets.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    index_targets,
                    prewarmed_first.dot_targets.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    index_targets,
                    prewarmed_second.dot_targets.as_ref().unwrap()
                ));
            }
            _ => unreachable!(),
        }

        let query = Arc::new(Float32Array::from_iter_values((0..DIM).map(|v| v as f32)));
        let loaded_distances = first.dist_calculator(query.clone(), 0.0).distance_all(100);
        let prewarmed_distances = prewarmed_first
            .dist_calculator(query, 0.0)
            .distance_all(100);
        assert_eq!(loaded_distances, prewarmed_distances);
    }

    #[tokio::test]
    async fn test_dist_between() {
        let mut rng = rand::rng();
        let storage = create_pq_storage().await;
        let u = rng.random_range(0..storage.len() as u32);
        let v = rng.random_range(0..storage.len() as u32);
        let dist1 = storage.dist_between(u, v);
        let dist2 = storage.dist_between(v, u);
        assert_eq!(dist1, dist2);
    }

    #[tokio::test]
    async fn test_dist_calculator_from_id_matches_reconstructed_distance() {
        let mut rng = rand::rng();
        let storage = create_pq_storage().await;
        let u = rng.random_range(0..storage.len() as u32);
        let v = rng.random_range(0..storage.len() as u32);
        let codebook = storage
            .metadata
            .codebook
            .as_ref()
            .unwrap()
            .values()
            .as_primitive::<datatypes::Float32Type>();
        let pq_codes = storage.pq_code.values();
        let qu = get_centroids(
            codebook.values(),
            storage.metadata.nbits,
            storage.metadata.num_sub_vectors,
            storage.metadata.dimension,
            get_pq_code(
                pq_codes,
                storage.metadata.nbits,
                storage.metadata.num_sub_vectors,
                u,
            ),
        );
        let qv = get_centroids(
            codebook.values(),
            storage.metadata.nbits,
            storage.metadata.num_sub_vectors,
            storage.metadata.dimension,
            get_pq_code(
                pq_codes,
                storage.metadata.nbits,
                storage.metadata.num_sub_vectors,
                v,
            ),
        );
        let expected = storage.distance_type.try_func().unwrap()(&qu, &qv);
        let dist_calc = storage.dist_calculator_from_id(u);
        assert!((dist_calc.distance(v) - expected).abs() < 1e-4);
        assert!((storage.dist_between(u, v) - expected).abs() < 1e-4);
    }

    // The first half of the rows is rewritten in order into frag 1; the second
    // half is deleted. remap must behave the same in either RowAddrRemap mode.
    fn pq_remap_compact() -> RowAddrRemap {
        use lance_core::utils::row_addr_remap::GroupInput;
        use roaring::RoaringTreemap;
        RowAddrRemap::compact([GroupInput {
            rewritten_old_row_addrs: RoaringTreemap::from_iter((0..TOTAL / 2).map(|i| i as u64)),
            old_frag_ids: vec![0],
            new_frags: vec![(1, (TOTAL / 2) as u32)],
        }])
        .unwrap()
    }

    fn pq_remap_explicit() -> RowAddrRemap {
        RowAddrRemap::direct(
            (0..TOTAL / 2)
                .map(|i| (i as u64, Some((1u64 << 32) | i as u64)))
                .chain((TOTAL / 2..TOTAL).map(|i| (i as u64, None)))
                .collect(),
        )
    }

    #[tokio::test]
    async fn test_async_remap_preserves_transposed_codes() {
        #[derive(Debug)]
        struct Mapping(RowAddrRemap);
        #[lance_derive::async_trait]
        impl lance_index_core::remapping::BatchRowIdRemapper for Mapping {
            async fn remap_row_ids(&self, ids: &[u64]) -> Result<Vec<Option<u64>>> {
                Ok(ids
                    .iter()
                    .map(|id| self.0.get(*id).unwrap_or(Some(*id)))
                    .collect())
            }
        }
        let storage = create_pq_storage().await;
        let mapping = pq_remap_compact();
        let expected = storage.remap(&mapping).unwrap();
        let remapping = Mapping(mapping);
        let row_id_idx = storage.batch.schema().index_of(ROW_ID).unwrap();
        let (batch, remapper) = lance_index_core::remapping::remap_row_ids_preserving_layout_async(
            &remapping,
            storage.batch.clone(),
            row_id_idx,
        )
        .await
        .unwrap();
        assert_eq!(
            batch.column_by_name(PQ_CODE_COLUMN),
            storage.batch.column_by_name(PQ_CODE_COLUMN)
        );
        let mut metadata = storage.metadata.clone();
        metadata.transposed = true;
        let actual = ProductQuantizationStorage::try_from_batch_with_remapper(
            batch,
            &metadata,
            storage.distance_type,
            Some(remapper),
        )
        .unwrap();
        assert_eq!(actual.row_ids, expected.row_ids);
        assert_eq!(actual.pq_code, expected.pq_code);
    }

    #[rstest]
    #[case(pq_remap_compact())]
    #[case(pq_remap_explicit())]
    #[tokio::test]
    async fn test_remap_with_extra_column(#[case] remap: RowAddrRemap) {
        let storage = create_pq_storage_with_extra_column().await;
        let new_storage = storage.remap(&remap).unwrap();
        assert_eq!(new_storage.len(), TOTAL / 2);
        assert_eq!(new_storage.row_ids.len(), TOTAL / 2);
        for (i, row_id) in new_storage.row_ids().enumerate() {
            // Rewritten row i lands at offset i of frag 1.
            assert_eq!(*row_id, (1u64 << 32) | i as u64);
        }
        assert_eq!(new_storage.batch.num_columns(), 2);
        assert!(new_storage.batch.column_by_name(ROW_ID).is_some());
        assert!(new_storage.batch.column_by_name(PQ_CODE_COLUMN).is_some());
    }

    #[rstest]
    #[case::pq8(8, 16)]
    #[case::pq4(4, 16)]
    fn test_dot_distance_all_with_scratch_reuses_buffer_and_matches_distance_all(
        #[case] num_bits: u32,
        #[case] num_sub_vectors: usize,
    ) {
        let num_centroids = 1usize << num_bits;
        let distance_table: Vec<f32> = (0..num_sub_vectors * num_centroids)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.03125)
            .collect();
        let bytes_per_row = if num_bits == 4 {
            num_sub_vectors / 2
        } else {
            num_sub_vectors
        };

        let make_calc = |num_rows: usize| {
            let codes: Vec<u8> = (0..num_rows * bytes_per_row)
                .map(|i| ((i * 73 + 19) & 0xff) as u8)
                .collect();
            PQDistCalculator {
                distance_table: distance_table.clone(),
                pq_code: Arc::new(UInt8Array::from(codes)),
                num_sub_vectors,
                num_bits,
                distance_type: DistanceType::Dot,
            }
        };

        let mut dists = Vec::with_capacity(512);
        dists.resize(512, f32::NAN);
        let initial_ptr = dists.as_ptr();
        let initial_cap = dists.capacity();
        let mut u16_scratch = Vec::new();
        let mut u8_scratch = Vec::new();
        let mut u32_scratch = Vec::new();

        for num_rows in [257usize, 33, 0, 512] {
            let calc = make_calc(num_rows);
            let expected_per_row: Vec<u32> = (0..num_rows)
                .map(|id| calc.distance(id as u32).to_bits())
                .collect();
            let expected_all: Vec<u32> = calc
                .distance_all(10)
                .into_iter()
                .map(f32::to_bits)
                .collect();
            calc.distance_all_with_scratch(
                10,
                &mut dists,
                &mut u16_scratch,
                &mut u8_scratch,
                &mut u32_scratch,
            );
            assert_eq!(dists.as_ptr(), initial_ptr);
            assert_eq!(dists.capacity(), initial_cap);
            let actual: Vec<u32> = dists.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual, expected_per_row);
            assert_eq!(actual, expected_all);
        }
    }

    fn build_pairwise_reference<T: L2 + Cosine + Dot>(
        codebook: &[T],
        num_bits: u32,
        num_sub_vectors: usize,
        dimension: usize,
        distance_type: DistanceType,
    ) -> Vec<f32> {
        let num_centroids = 2_usize.pow(num_bits);
        let sub_vector_width = dimension / num_sub_vectors;
        let distance_fn = distance_type.try_func().unwrap();
        let mut expected = Vec::with_capacity(num_sub_vectors * num_centroids * num_centroids);
        for sub_vector_idx in 0..num_sub_vectors {
            let sub_vector_offset = sub_vector_idx * num_centroids * sub_vector_width;
            let centroids =
                &codebook[sub_vector_offset..sub_vector_offset + num_centroids * sub_vector_width];
            for i in 0..num_centroids {
                let q = &centroids[i * sub_vector_width..(i + 1) * sub_vector_width];
                for j in 0..num_centroids {
                    let c = &centroids[j * sub_vector_width..(j + 1) * sub_vector_width];
                    expected.push(distance_fn(q, c));
                }
            }
        }
        expected
    }

    fn assert_pairwise_table_matches_ref<T: PairwiseDistanceElement>(
        codebook: &[T],
        num_bits: u32,
        num_sub_vectors: usize,
        dimension: usize,
        distance_type: DistanceType,
        tol: f32,
    ) {
        let actual = build_pairwise_distance_table(
            codebook,
            num_bits,
            num_sub_vectors,
            dimension,
            distance_type,
        );
        let expected = build_pairwise_reference(
            codebook,
            num_bits,
            num_sub_vectors,
            dimension,
            distance_type,
        );
        assert_eq!(actual.len(), expected.len());
        let num_centroids = 2_usize.pow(num_bits);
        let stride = num_centroids * num_centroids;
        for s in 0..num_sub_vectors {
            let sub = &actual[s * stride..(s + 1) * stride];
            let exp = &expected[s * stride..(s + 1) * stride];
            for i in 0..num_centroids {
                for j in 0..num_centroids {
                    let a = sub[i * num_centroids + j];
                    let sym = sub[j * num_centroids + i];
                    assert_eq!(
                        a.to_bits(),
                        sym.to_bits(),
                        "table[{s}][{i}][{j}]={a} != table[{s}][{j}][{i}]={sym}"
                    );
                    let e = exp[i * num_centroids + j];
                    if e.is_nan() {
                        assert!(a.is_nan(), "expected NaN at [{s}][{i}][{j}], got {a}");
                    } else if e.is_infinite() {
                        assert_eq!(a, e, "expected {e} at [{s}][{i}][{j}], got {a}");
                    } else {
                        assert_relative_eq!(a, e, epsilon = tol, max_relative = tol);
                    }
                }
            }
        }
    }

    #[test]
    fn test_build_pairwise_distance_table_matches_scalar_reference() {
        let mut rng = StdRng::from_seed([7; 32]);
        for (num_bits, num_sub_vectors, sub_width) in [
            (3u32, 3usize, 1usize),
            (3, 2, 7),
            (4, 4, 3),
            (4, 3, 16),
            (8, 2, 5),
            (8, 2, 16),
        ] {
            let dimension = num_sub_vectors * sub_width;
            let num_centroids = 2_usize.pow(num_bits);
            let cb_f32: Vec<f32> = (0..num_centroids * dimension)
                .map(|_| rng.random_range(-2.0_f32..2.0_f32))
                .collect();
            let cb_f16: Vec<f16> = cb_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let cb_bf16: Vec<bf16> = cb_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let cb_f64: Vec<f64> = cb_f32.iter().map(|&v| v as f64).collect();

            for dt in [DistanceType::L2, DistanceType::Dot, DistanceType::Cosine] {
                assert_pairwise_table_matches_ref(
                    &cb_f32,
                    num_bits,
                    num_sub_vectors,
                    dimension,
                    dt,
                    1e-5,
                );
                assert_pairwise_table_matches_ref(
                    &cb_f16,
                    num_bits,
                    num_sub_vectors,
                    dimension,
                    dt,
                    1e-5,
                );
                assert_pairwise_table_matches_ref(
                    &cb_bf16,
                    num_bits,
                    num_sub_vectors,
                    dimension,
                    dt,
                    1e-5,
                );
                assert_pairwise_table_matches_ref(
                    &cb_f64,
                    num_bits,
                    num_sub_vectors,
                    dimension,
                    dt,
                    1e-5,
                );
            }
        }
    }

    #[test]
    fn test_build_pairwise_distance_table_edge_cases() {
        // Zero vector, negative values, +Inf, -Inf, and NaN centroids.
        let num_bits = 4u32;
        let num_centroids = 16usize;
        let num_sub_vectors = 2usize;
        let sub_width = 5usize;
        let dimension = num_sub_vectors * sub_width;

        let mut cb_f32 = vec![0.0_f32; num_centroids * dimension];
        for s in 0..num_sub_vectors {
            let base = s * num_centroids * sub_width;
            // Centroid 0 stays all-zero.
            for c in 1..num_centroids {
                for d in 0..sub_width {
                    cb_f32[base + c * sub_width + d] = ((c as f32) - 7.5) * 0.25 + (d as f32) * 0.1;
                }
            }
            cb_f32[base + 3 * sub_width] = f32::INFINITY;
            cb_f32[base + 7 * sub_width + 2] = f32::NEG_INFINITY;
            cb_f32[base + 11 * sub_width + 4] = f32::NAN;
        }
        let cb_f16: Vec<f16> = cb_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let cb_f64: Vec<f64> = cb_f32.iter().map(|&v| v as f64).collect();

        for dt in [DistanceType::L2, DistanceType::Dot, DistanceType::Cosine] {
            assert_pairwise_table_matches_ref(
                &cb_f32,
                num_bits,
                num_sub_vectors,
                dimension,
                dt,
                1e-5,
            );
            assert_pairwise_table_matches_ref(
                &cb_f16,
                num_bits,
                num_sub_vectors,
                dimension,
                dt,
                1e-5,
            );
            assert_pairwise_table_matches_ref(
                &cb_f64,
                num_bits,
                num_sub_vectors,
                dimension,
                dt,
                1e-5,
            );
        }

        // Zero sub_vector_width preserves the legacy fill values.
        assert_eq!(
            build_pairwise_distance_table::<f32>(&[], 2, 2, 0, DistanceType::L2),
            vec![0.0; 2 * 16]
        );
        assert_eq!(
            build_pairwise_distance_table::<f32>(&[], 2, 2, 0, DistanceType::Dot),
            vec![1.0; 2 * 16]
        );
        let cosine_empty = build_pairwise_distance_table::<f32>(&[], 2, 2, 0, DistanceType::Cosine);
        assert_eq!(cosine_empty.len(), 2 * 16);
        assert!(cosine_empty.iter().all(|v| v.is_nan()));
    }

    #[test]
    #[should_panic(expected = "Unsupported distance type for pairwise table")]
    fn test_build_pairwise_distance_table_rejects_hamming() {
        let _ = build_pairwise_distance_table::<f32>(&[], 4, 1, 16, DistanceType::Hamming);
    }

    #[test]
    fn test_pairwise_f32_dispatch_candidates_match() {
        let mut rng = StdRng::from_seed([19; 32]);
        for (num_centroids, sub_width) in [(8usize, 5usize), (16, 8), (20, 7), (64, 16)] {
            let centroids: Vec<f32> = (0..num_centroids * sub_width)
                .map(|_| rng.random_range(-1.5_f32..1.5_f32))
                .collect();
            let mut transposed = vec![0.0_f32; num_centroids * sub_width];
            for c in 0..num_centroids {
                for d in 0..sub_width {
                    transposed[d * num_centroids + c] = centroids[c * sub_width + d];
                }
            }

            let distance_fn = DistanceType::L2.try_func().unwrap();
            let mut expected = vec![0.0_f32; num_centroids * num_centroids];
            for i in 0..num_centroids {
                let q = &centroids[i * sub_width..(i + 1) * sub_width];
                for j in 0..num_centroids {
                    let c = &centroids[j * sub_width..(j + 1) * sub_width];
                    expected[i * num_centroids + j] = distance_fn(q, c);
                }
            }
            for candidate in PAIRWISE_SUBVECTOR_L2_F32.candidates() {
                let Some(kernel) = candidate.kernel() else {
                    continue;
                };
                let mut actual = vec![f32::NAN; num_centroids * num_centroids];
                kernel.call(num_centroids as u64, &transposed, &mut actual);
                for i in 0..num_centroids {
                    for j in 0..num_centroids {
                        let a = actual[i * num_centroids + j];
                        let sym = actual[j * num_centroids + i];
                        assert_eq!(a.to_bits(), sym.to_bits());
                        assert_relative_eq!(
                            a,
                            expected[i * num_centroids + j],
                            epsilon = 1e-5,
                            max_relative = 1e-5
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_build_pairwise_distance_table_dot_orthogonal_cancellation() {
        use lance_linalg::distance::dot_distance;

        // Test both FMA-residual pairs ([4097, 4097] vs [-4097, 4097]) and
        // summation-order cancellation pairs ([8192, 1, 8192, 1] vs
        // [8192, -1, -8192, 1], and extreme dynamic range [1e10, 1, 1e10, 1]).
        // Every pair must match `dot_distance` bit-for-bit on the active host.
        let cases: &[(&[f32], &[f32], bool)] = &[
            (&[4097.0, 4097.0], &[-4097.0, 4097.0], true),
            (
                &[8192.0, 1.0, 8192.0, 1.0],
                &[8192.0, -1.0, -8192.0, 1.0],
                false,
            ),
            (&[1e10, 1.0, 1e10, 1.0], &[1e10, -1.0, -1e10, 1.0], false),
        ];

        for (num_bits, sub_width) in [(8u32, 16usize), (4, 16), (3, 16), (3, 5)] {
            let num_centroids = 2_usize.pow(num_bits);
            for &(x_prefix, y_prefix, always_zero_dot) in cases {
                let mut codebook = vec![0.0_f32; num_centroids * sub_width];
                codebook[..x_prefix.len()].copy_from_slice(x_prefix);
                codebook[sub_width..sub_width + y_prefix.len()].copy_from_slice(y_prefix);

                let x = &codebook[..sub_width];
                let y = &codebook[sub_width..2 * sub_width];
                let expected_dot_dist = dot_distance(x, y);
                if always_zero_dot {
                    assert_eq!(expected_dot_dist, 1.0);
                }

                let dot_table = build_pairwise_distance_table(
                    &codebook,
                    num_bits,
                    1,
                    sub_width,
                    DistanceType::Dot,
                );
                assert_eq!(dot_table[1].to_bits(), expected_dot_dist.to_bits());
                assert_eq!(
                    dot_table[num_centroids].to_bits(),
                    expected_dot_dist.to_bits()
                );

                let cosine_table = build_pairwise_distance_table(
                    &codebook,
                    num_bits,
                    1,
                    sub_width,
                    DistanceType::Cosine,
                );
                let expected_cos_dist = 1.0 - f32::dot(x, y) / (norm_l2(x) * norm_l2(y));
                assert_eq!(cosine_table[1].to_bits(), expected_cos_dist.to_bits());
                assert_eq!(
                    cosine_table[num_centroids].to_bits(),
                    expected_cos_dist.to_bits()
                );
            }
        }

        // Verify Cosine normalization is invariant to centroid ordering (`[x, y, y, x]`):
        // both normal inputs (`[3, 4]` vs `[12, 5]`) and subnormal-norm `f64` inputs
        // (`[2^-150, 0]` vs `[2, 4]`) must produce bit-identical results at `[0, 1]` and `[3, 2]`.
        let mut cos_f32 = vec![0.0_f32; 16 * 2];
        cos_f32[0..2].copy_from_slice(&[3.0, 4.0]);
        cos_f32[2..4].copy_from_slice(&[12.0, 5.0]);
        cos_f32[4..6].copy_from_slice(&[12.0, 5.0]);
        cos_f32[6..8].copy_from_slice(&[3.0, 4.0]);
        let cos_f32_table = build_pairwise_distance_table(&cos_f32, 4, 1, 2, DistanceType::Cosine);
        assert_eq!(
            cos_f32_table[1].to_bits(),
            cos_f32_table[3 * 16 + 2].to_bits()
        );

        let mut cos_f64 = vec![0.0_f64; 16 * 2];
        let tiny = 2.0_f64.powi(-150);
        cos_f64[0..2].copy_from_slice(&[tiny, 0.0]);
        cos_f64[2..4].copy_from_slice(&[2.0, 4.0]);
        cos_f64[4..6].copy_from_slice(&[2.0, 4.0]);
        cos_f64[6..8].copy_from_slice(&[tiny, 0.0]);
        let cos_f64_table = build_pairwise_distance_table(&cos_f64, 4, 1, 2, DistanceType::Cosine);
        assert_eq!(
            cos_f64_table[1].to_bits(),
            cos_f64_table[3 * 16 + 2].to_bits()
        );

        // Verify native f16 and bf16 Dot parity against `dot_distance::<T>` directly,
        // including width=24 positions (0, 2, 16, 17) where native `f16::dot` reduces
        // the first 16 and last 8 elements separately on x86 AVX2+FMA+F16C.
        let num_bits = 8u32;
        let num_centroids = 256usize;
        for (sub_width, pairs) in [
            (
                16usize,
                &[
                    (0usize, 8192.0f32, 8192.0f32),
                    (1, 1.0, -1.0),
                    (2, 8192.0, -8192.0),
                    (3, 1.0, 1.0),
                ][..],
            ),
            (
                24usize,
                &[
                    (0, 8192.0, 8192.0),
                    (2, 8192.0, -8192.0),
                    (16, 1.0, -1.0),
                    (17, 1.0, 1.0),
                ][..],
            ),
        ] {
            let mut cb_f16 = vec![f16::from_f32(0.0); num_centroids * sub_width];
            let mut cb_bf16 = vec![bf16::from_f32(0.0); num_centroids * sub_width];
            for &(pos, a, b) in pairs {
                cb_f16[pos] = f16::from_f32(a);
                cb_f16[sub_width + pos] = f16::from_f32(b);
                cb_bf16[pos] = bf16::from_f32(a);
                cb_bf16[sub_width + pos] = bf16::from_f32(b);
            }

            let expected_f16 =
                dot_distance(&cb_f16[..sub_width], &cb_f16[sub_width..2 * sub_width]);
            let f16_table =
                build_pairwise_distance_table(&cb_f16, num_bits, 1, sub_width, DistanceType::Dot);
            assert_eq!(f16_table[1].to_bits(), expected_f16.to_bits());
            assert_eq!(f16_table[num_centroids].to_bits(), expected_f16.to_bits());

            let expected_bf16 =
                dot_distance(&cb_bf16[..sub_width], &cb_bf16[sub_width..2 * sub_width]);
            let bf16_table =
                build_pairwise_distance_table(&cb_bf16, num_bits, 1, sub_width, DistanceType::Dot);
            assert_eq!(bf16_table[1].to_bits(), expected_bf16.to_bits());
            assert_eq!(bf16_table[num_centroids].to_bits(), expected_bf16.to_bits());
        }
    }

    #[test]
    fn test_build_pairwise_distance_table_dot_bit_exact_with_pair_kernel() {
        let mut rng = StdRng::from_seed([19; 32]);
        for (num_bits, num_sub_vectors, sub_width) in
            [(3u32, 2usize, 5usize), (4, 2, 16), (8, 1, 24)]
        {
            let dimension = num_sub_vectors * sub_width;
            let num_centroids = 2_usize.pow(num_bits);
            let cb_f32: Vec<f32> = (0..num_centroids * dimension)
                .map(|_| rng.random_range(-5.0_f32..5.0_f32))
                .collect();
            let cb_f16: Vec<f16> = cb_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let cb_bf16: Vec<bf16> = cb_f32.iter().map(|&v| bf16::from_f32(v)).collect();

            for (actual, expected) in [
                (
                    build_pairwise_distance_table(
                        &cb_f32,
                        num_bits,
                        num_sub_vectors,
                        dimension,
                        DistanceType::Dot,
                    ),
                    build_pairwise_reference(
                        &cb_f32,
                        num_bits,
                        num_sub_vectors,
                        dimension,
                        DistanceType::Dot,
                    ),
                ),
                (
                    build_pairwise_distance_table(
                        &cb_f16,
                        num_bits,
                        num_sub_vectors,
                        dimension,
                        DistanceType::Dot,
                    ),
                    build_pairwise_reference(
                        &cb_f16,
                        num_bits,
                        num_sub_vectors,
                        dimension,
                        DistanceType::Dot,
                    ),
                ),
                (
                    build_pairwise_distance_table(
                        &cb_bf16,
                        num_bits,
                        num_sub_vectors,
                        dimension,
                        DistanceType::Dot,
                    ),
                    build_pairwise_reference(
                        &cb_bf16,
                        num_bits,
                        num_sub_vectors,
                        dimension,
                        DistanceType::Dot,
                    ),
                ),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (idx, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "bit mismatch at index {idx}: actual={a} expected={e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_transpose_oracle_and_boundaries() {
        let rows_list = [0, 1, 15, 16, 17, 31, 32, 33, 100];
        let cols_list = [0, 1, 7, 8, 15, 16, 17, 24, 32, 33, 64];

        for &num_rows in &rows_list {
            for &num_cols in &cols_list {
                let len = num_rows * num_cols;
                let data_u8: Vec<u8> = (0..len)
                    .map(|i: usize| {
                        (i.wrapping_mul(37)
                            ^ (i >> 8).wrapping_mul(131)
                            ^ (i >> 16).wrapping_mul(17))
                        .wrapping_add(13) as u8
                    })
                    .collect();
                let arr_u8 = UInt8Array::from(data_u8.clone());
                if len == 0 {
                    assert!(transpose(&arr_u8, num_rows, num_cols).is_empty());
                    continue;
                }
                let expected_u8 = transpose_scalar(&data_u8, num_rows, num_cols);
                assert_eq!(
                    transpose(&arr_u8, num_rows, num_cols).values().as_ref(),
                    expected_u8.as_slice(),
                    "u8 mismatch for {num_rows}x{num_cols}"
                );

                let data_u16: Vec<u16> = (0..len).map(|i| (i * 131 + 7) as u16).collect();
                let expected_u16 = transpose_scalar(&data_u16, num_rows, num_cols);
                let arr_u16 = arrow_array::UInt16Array::from(data_u16);
                assert_eq!(
                    transpose(&arr_u16, num_rows, num_cols).values().as_ref(),
                    expected_u16.as_slice(),
                    "u16 mismatch for {num_rows}x{num_cols}"
                );

                let data_u32: Vec<u32> = (0..len)
                    .map(|i| (i as u32).wrapping_mul(2654435761))
                    .collect();
                let expected_u32 = transpose_scalar(&data_u32, num_rows, num_cols);
                let arr_u32 = arrow_array::UInt32Array::from(data_u32);
                assert_eq!(
                    transpose(&arr_u32, num_rows, num_cols).values().as_ref(),
                    expected_u32.as_slice(),
                    "u32 mismatch for {num_rows}x{num_cols}"
                );

                let data_f32: Vec<f32> = (0..len).map(|i| i as f32 * 0.25 - 10.0).collect();
                let expected_f32 = transpose_scalar(&data_f32, num_rows, num_cols);
                let arr_f32 = arrow_array::Float32Array::from(data_f32);
                assert_eq!(
                    transpose(&arr_f32, num_rows, num_cols).values().as_ref(),
                    expected_f32.as_slice(),
                    "f32 mismatch for {num_rows}x{num_cols}"
                );
            }
        }
    }

    #[test]
    fn test_transpose_non_exact_len_matches_scalar() {
        let data: Vec<u8> = (1..=10).collect();
        let arr = UInt8Array::from(data.clone());
        let expected = transpose_scalar(&data, 3, 3);
        let actual = transpose(&arr, 3, 3);
        assert_eq!(actual.values().as_ref(), expected.as_slice());
    }

    #[test]
    #[should_panic]
    fn test_transpose_zero_columns_non_empty_panics() {
        let arr = UInt8Array::from(vec![1u8, 2, 3]);
        let _ = transpose(&arr, 3, 0);
    }
}
