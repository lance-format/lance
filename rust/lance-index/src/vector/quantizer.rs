// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use core::fmt;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use std::fmt::Debug;
use std::str::FromStr;
use std::sync::Arc;

use arrow::{array::AsArray, compute::concat_batches, datatypes::UInt64Type};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::Field;
use bytes::Bytes;
use lance_arrow::RecordBatchExt;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, ROW_ID, Result};
use lance_derive::async_trait;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_io::traits::Reader;
use lance_linalg::distance::DistanceType;
use lance_table::format::SelfDescribingFileReader;
use serde::{Deserialize, Serialize};

use super::flat::index::{FlatBinQuantizer, FlatQuantizer};
use super::pq::ProductQuantizer;
use super::{ivf::storage::IvfModel, sq::ScalarQuantizer, storage::VectorStore};
use crate::frag_reuse::FragReuseIndex;
use crate::scalar::RowIdRemapper;
use crate::vector::bq::builder::RabitQuantizer;
use crate::{INDEX_METADATA_SCHEMA_KEY, IndexMetadata};

pub trait Quantization:
    Send
    + Sync
    + Clone
    + Debug
    + DeepSizeOf
    + Into<Quantizer>
    + TryFrom<Quantizer, Error = lance_core::Error>
{
    type BuildParams: QuantizerBuildParams + Send + Sync;
    type Metadata: QuantizerMetadata + Send + Sync;
    type Storage: QuantizerStorage<Metadata = Self::Metadata> + Debug;

    fn build(
        data: &dyn Array,
        distance_type: DistanceType,
        params: &Self::BuildParams,
    ) -> Result<Self>;

    /// Prepare a quantizer build before dispatching its CPU work.
    ///
    /// This method may acquire locks or perform I/O and should run on a blocking
    /// executor. The returned closure must only perform CPU work: implementations
    /// whose [`Self::build`] does blocking setup must override this method.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance_index::vector::{pq::{PQBuildParams, ProductQuantizer}, quantizer::Quantization};
    ///
    /// let build = ProductQuantizer::prepare_build(Arc::new(PQBuildParams::new(2, 4)))?;
    /// // Move `build` and the training data into a CPU job after preparation.
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn prepare_build(
        params: Arc<Self::BuildParams>,
    ) -> Result<impl FnOnce(&dyn Array, DistanceType) -> Result<Self> + Send + 'static>
    where
        Self: 'static,
        Self::BuildParams: 'static,
    {
        Ok(move |data: &dyn Array, distance_type| Self::build(data, distance_type, &params))
    }

    /// Load a supplied artifact using the indexed column's shape and original distance metric.
    /// The empty array has the type expected after preprocessing. By default artifacts
    /// are built with the L2 metric used for IVF quantizer training.
    fn build_precomputed(
        data: &dyn Array,
        _input_distance_type: DistanceType,
        params: &Self::BuildParams,
    ) -> Result<Self> {
        Self::build(data, DistanceType::L2, params)
    }

    fn retrain(&mut self, data: &dyn Array) -> Result<()>;
    fn code_dim(&self) -> usize;
    fn column(&self) -> &'static str;
    fn use_residual(_: DistanceType) -> bool {
        false
    }
    fn quantize(&self, vectors: &dyn Array) -> Result<ArrayRef>;
    fn metadata_key() -> &'static str;
    fn quantization_type() -> QuantizationType;
    fn metadata(&self, _: Option<QuantizationMetadata>) -> Self::Metadata;
    fn from_metadata(metadata: &Self::Metadata, distance_type: DistanceType) -> Result<Quantizer>;
    /// Whether current-format IVF storage should retain one quantizer and pass
    /// it to each loaded partition.
    fn retain_quantizer_for_partition_storage() -> bool {
        false
    }
    fn field(&self) -> Field;
    fn extra_fields(&self) -> Vec<Field> {
        vec![]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationType {
    Flat,
    FlatBin,
    Product,
    Scalar,
    Rabit,
}

impl FromStr for QuantizationType {
    type Err = Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "FLAT" => Ok(Self::Flat),
            "FLATBIN" => Ok(Self::FlatBin),
            "PQ" => Ok(Self::Product),
            "SQ" => Ok(Self::Scalar),
            // `Display` writes "RQ"; "RABIT" is accepted for headers written
            // before this variant round-tripped.
            "RQ" | "RABIT" => Ok(Self::Rabit),
            _ => Err(Error::index(format!("Unknown quantization type: {}", s))),
        }
    }
}

impl std::fmt::Display for QuantizationType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Flat => write!(f, "FLAT"),
            Self::FlatBin => write!(f, "FLATBIN"),
            Self::Product => write!(f, "PQ"),
            Self::Scalar => write!(f, "SQ"),
            Self::Rabit => write!(f, "RQ"),
        }
    }
}

pub trait QuantizerBuildParams: Send + Sync {
    /// Returns the number of rows to sample when training the quantizer.
    fn sample_size(&self) -> usize;

    /// Returns the number of rows to sample, rejecting parameters whose sample size
    /// cannot be represented by [`usize`].
    ///
    /// Implementations with fallible sample-size calculations should override this
    /// method. The default preserves the behavior of existing implementations.
    ///
    /// # Examples
    ///
    /// ```
    /// use lance_index::vector::pq::PQBuildParams;
    /// use lance_index::vector::quantizer::QuantizerBuildParams;
    ///
    /// let params = PQBuildParams::new(16, 8);
    /// assert_eq!(params.try_sample_size()?, 65_536);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    fn try_sample_size(&self) -> Result<usize> {
        Ok(self.sample_size())
    }

    fn use_residual(_: DistanceType) -> bool {
        false
    }

    /// Whether these params already carry a precomputed quantizer artifact
    /// (e.g. a PQ codebook trained elsewhere). When true, callers building a
    /// quantizer can call [`Quantization::build_precomputed`] without sampling data.
    fn is_precomputed(&self) -> bool {
        false
    }
}

impl QuantizerBuildParams for () {
    fn sample_size(&self) -> usize {
        0
    }
}

/// Quantization Method.
///
/// <section class="warning">
/// Internal use only. End-user does not use this directly.
/// </section>
#[derive(Debug, Clone, DeepSizeOf)]
pub enum Quantizer {
    Flat(FlatQuantizer),
    FlatBin(FlatBinQuantizer),
    Product(ProductQuantizer),
    Scalar(ScalarQuantizer),
    Rabit(RabitQuantizer),
}

impl Quantizer {
    pub fn code_dim(&self) -> usize {
        match self {
            Self::Flat(fq) => fq.code_dim(),
            Self::FlatBin(fq) => fq.code_dim(),
            Self::Product(pq) => pq.code_dim(),
            Self::Scalar(sq) => sq.code_dim(),
            Self::Rabit(rq) => rq.code_dim(),
        }
    }

    pub fn column(&self) -> &'static str {
        match self {
            Self::Flat(fq) => fq.column(),
            Self::FlatBin(fq) => fq.column(),
            Self::Product(pq) => pq.column(),
            Self::Scalar(sq) => sq.column(),
            Self::Rabit(rq) => rq.column(),
        }
    }

    pub fn metadata_key(&self) -> &'static str {
        match self {
            Self::Flat(_) => FlatQuantizer::metadata_key(),
            Self::FlatBin(_) => FlatBinQuantizer::metadata_key(),
            Self::Product(_) => ProductQuantizer::metadata_key(),
            Self::Scalar(_) => ScalarQuantizer::metadata_key(),
            Self::Rabit(_) => RabitQuantizer::metadata_key(),
        }
    }

    pub fn quantization_type(&self) -> QuantizationType {
        match self {
            Self::Flat(_) => QuantizationType::Flat,
            Self::FlatBin(_) => QuantizationType::FlatBin,
            Self::Product(_) => QuantizationType::Product,
            Self::Scalar(_) => QuantizationType::Scalar,
            Self::Rabit(_) => QuantizationType::Rabit,
        }
    }

    pub fn metadata(&self, args: Option<QuantizationMetadata>) -> Result<serde_json::Value> {
        let metadata = match self {
            Self::Flat(fq) => serde_json::to_value(fq.metadata(args))?,
            Self::FlatBin(fq) => serde_json::to_value(fq.metadata(args))?,
            Self::Product(pq) => serde_json::to_value(pq.metadata(args))?,
            Self::Scalar(sq) => serde_json::to_value(sq.metadata(args))?,
            Self::Rabit(rq) => serde_json::to_value(rq.metadata(args))?,
        };
        Ok(metadata)
    }
}

impl From<ProductQuantizer> for Quantizer {
    fn from(pq: ProductQuantizer) -> Self {
        Self::Product(pq)
    }
}

impl From<ScalarQuantizer> for Quantizer {
    fn from(sq: ScalarQuantizer) -> Self {
        Self::Scalar(sq)
    }
}

#[derive(Debug, Clone, Default)]
pub struct QuantizationMetadata {
    // For PQ
    pub codebook_position: Option<usize>,
    pub codebook: Option<FixedSizeListArray>,
    pub transposed: bool,
}

#[async_trait]
pub trait QuantizerMetadata:
    fmt::Debug + Clone + Sized + DeepSizeOf + for<'a> Deserialize<'a> + Serialize
{
    /// Whether code bytes are laid out column-major across a whole partition.
    fn is_transposed(&self) -> bool {
        false
    }

    // the extra metadata index in global buffer
    fn buffer_index(&self) -> Option<u32> {
        None
    }

    fn set_buffer_index(&mut self, _: u32) {
        // do nothing
    }

    // parse the extra metadata bytes from global buffer,
    // and set the metadata fields
    fn parse_buffer(&mut self, _bytes: Bytes) -> Result<()> {
        Ok(())
    }

    // the metadata that should be stored in global buffer
    fn extra_metadata(&self) -> Result<Option<Bytes>> {
        Ok(None)
    }

    async fn load(reader: &V1FileReader) -> Result<Self>;
}

#[lance_derive::async_trait]
pub trait QuantizerStorage: Clone + Sized + DeepSizeOf + VectorStore {
    type Metadata: QuantizerMetadata;

    /// Create a [QuantizerStorage] from a [RecordBatch].
    /// The batch should consist of row IDs and quantized vector.
    fn try_from_batch(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self>;

    /// Internal entry point for compact FRI loading without changing the
    /// existing concrete-type API.
    #[doc(hidden)]
    fn try_from_batch_with_remapper(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        if frag_reuse_index.is_some() {
            return Err(Error::not_supported(
                "this quantization storage does not support a generic row-id remapper".to_string(),
            ));
        }
        Self::try_from_batch(batch, metadata, distance_type, None)
    }

    /// Prepare sign bounds without reading native RaBitQ ex columns.
    /// Other quantizers do not provide this partial-storage capability.
    fn try_from_sign_plane_for_full(
        _batch: RecordBatch,
        _metadata: &Self::Metadata,
        _distance_type: DistanceType,
    ) -> Result<Self> {
        Err(Error::not_supported(
            "sign-only preparation requires current native RaBitQ storage".to_string(),
        ))
    }

    /// Internal entry point for loaders that retain the index-level quantizer.
    /// Implementations can share query-time state derived from the quantizer
    /// across all partition storage instances.
    #[doc(hidden)]
    fn try_from_batch_with_quantizer(
        batch: RecordBatch,
        quantizer: &Quantizer,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let _ = quantizer;
        Self::try_from_batch_with_remapper(batch, metadata, distance_type, frag_reuse_index)
    }

    fn metadata(&self) -> &Self::Metadata;

    fn remap(&self, mapping: &RowAddrRemap) -> Result<Self> {
        let batches = self
            .to_batches()?
            .map(|b| {
                let mut indices = Vec::with_capacity(b.num_rows());
                let mut new_row_ids = Vec::with_capacity(b.num_rows());

                let row_ids = b.column(0).as_primitive::<UInt64Type>();
                let has_nulls = row_ids.null_count() > 0;
                for (i, &row_id) in row_ids.values().iter().enumerate() {
                    if has_nulls && row_ids.is_null(i) {
                        continue;
                    }
                    match mapping.get(row_id) {
                        Some(Some(new_id)) => {
                            indices.push(i as u32);
                            new_row_ids.push(new_id);
                        }
                        Some(None) => {}
                        None => {
                            indices.push(i as u32);
                            new_row_ids.push(row_id);
                        }
                    }
                }

                let new_row_ids = UInt64Array::from(new_row_ids);
                let b = if indices.len() == b.num_rows() {
                    b.replace_column_by_name(ROW_ID, Arc::new(new_row_ids))?
                } else {
                    let indices = UInt32Array::from(indices);
                    b.take(&indices)?
                        .replace_column_by_name(ROW_ID, Arc::new(new_row_ids))?
                };
                Ok(b)
            })
            .collect::<Result<Vec<_>>>()?;

        let batch = concat_batches(self.schema(), batches.iter())?;
        Self::try_from_batch(batch, self.metadata(), self.distance_type(), None)
    }

    async fn load_partition(
        reader: &V1FileReader,
        range: std::ops::Range<usize>,
        distance_type: DistanceType,
        metadata: &Self::Metadata,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self>;
}

/// Loader to load partitioned [VectorStore] from disk.
pub struct IvfQuantizationStorage<Q: Quantization> {
    reader: V1FileReader,

    distance_type: DistanceType,
    quantizer: Quantizer,
    metadata: Q::Metadata,

    ivf: IvfModel,
}

impl<Q: Quantization> DeepSizeOf for IvfQuantizationStorage<Q> {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.reader.deep_size_of_children(context)
            + self.quantizer.deep_size_of_children(context)
            + self.metadata.deep_size_of_children(context)
            + self.ivf.deep_size_of_children(context)
    }
}

impl<Q: Quantization> Clone for IvfQuantizationStorage<Q> {
    fn clone(&self) -> Self {
        Self {
            reader: self.reader.clone(),
            distance_type: self.distance_type,
            quantizer: self.quantizer.clone(),
            metadata: self.metadata.clone(),
            ivf: self.ivf.clone(),
        }
    }
}

impl<Q: Quantization> IvfQuantizationStorage<Q> {
    /// Open a Loader.
    ///
    ///
    pub async fn open(reader: Arc<dyn Reader>) -> Result<Self> {
        let reader = V1FileReader::try_new_self_described_from_reader(reader, None).await?;
        let schema = reader.schema();

        let metadata_str = schema
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .ok_or(Error::index(format!(
                "Reading quantization storage: index key {} not found",
                INDEX_METADATA_SCHEMA_KEY
            )))?;
        let index_metadata: IndexMetadata = serde_json::from_str(metadata_str).map_err(|_| {
            Error::index(format!("Failed to parse index metadata: {}", metadata_str))
        })?;
        let distance_type = DistanceType::try_from(index_metadata.distance_type.as_str())?;

        let ivf_data = IvfModel::load(&reader).await?;

        let metadata = Q::Metadata::load(&reader).await?;
        let quantizer = Q::from_metadata(&metadata, distance_type)?;
        Ok(Self {
            reader,
            distance_type,
            quantizer,
            metadata,
            ivf: ivf_data,
        })
    }

    pub fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    pub fn quantizer(&self) -> &Quantizer {
        &self.quantizer
    }

    pub fn metadata(&self) -> &Q::Metadata {
        &self.metadata
    }

    /// Get the number of partitions in the storage.
    pub fn num_partitions(&self) -> usize {
        self.ivf.num_partitions()
    }

    /// Stored vector counts in partition-ID order.
    pub fn partition_lengths(&self) -> &[u32] {
        &self.ivf.lengths
    }

    /// Load one partition of vector storage.
    ///
    /// # Parameters
    /// - `part_id`, partition id
    ///
    ///
    pub async fn load_partition(&self, part_id: usize) -> Result<Q::Storage> {
        let range = self.ivf.row_range(part_id);
        Q::Storage::load_partition(
            &self.reader,
            range,
            self.distance_type,
            &self.metadata,
            None,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// `IvfIndexState` persists the quantization type with `Display` and reads
    /// it back with `FromStr`, so the two must agree for every variant.
    #[rstest]
    #[case::flat(QuantizationType::Flat)]
    #[case::flat_bin(QuantizationType::FlatBin)]
    #[case::product(QuantizationType::Product)]
    #[case::scalar(QuantizationType::Scalar)]
    #[case::rabit(QuantizationType::Rabit)]
    fn test_display_from_str_round_trip(#[case] quantization_type: QuantizationType) {
        let encoded = quantization_type.to_string();
        assert_eq!(
            encoded.parse::<QuantizationType>().unwrap(),
            quantization_type,
            "{encoded} did not round-trip"
        );
    }

    #[test]
    fn test_from_str_accepts_legacy_rabit_spelling() {
        assert_eq!(
            "RABIT".parse::<QuantizationType>().unwrap(),
            QuantizationType::Rabit
        );
    }

    #[test]
    fn test_only_product_quantizer_is_retained_for_partition_storage() {
        assert!(ProductQuantizer::retain_quantizer_for_partition_storage());
        assert!(!ScalarQuantizer::retain_quantizer_for_partition_storage());
        assert!(!RabitQuantizer::retain_quantizer_for_partition_storage());
        assert!(!FlatQuantizer::retain_quantizer_for_partition_storage());
        assert!(!FlatBinQuantizer::retain_quantizer_for_partition_storage());
    }
}
