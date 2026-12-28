// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{borrow::Cow, sync::Arc};

use super::index::FlatMetadata;
use crate::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
use crate::scalar::RowIdRemapper;
use crate::vector::quantizer::QuantizerStorage;
use crate::vector::storage::{DistCalculator, VectorStore, visit_selected_vectors};
use crate::vector::utils::do_prefetch;
use arrow::array::AsArray;
use arrow::compute::concat_batches;
use arrow::datatypes::{Float16Type, Float64Type, UInt8Type};
use arrow_array::ArrowPrimitiveType;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, UInt64Array,
    types::{Float32Type, UInt64Type},
};
use arrow_schema::{DataType, SchemaRef};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, ROW_ID, Result};
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_linalg::distance::hamming::{hamming, hamming_distance_batch_into};
use lance_linalg::distance::l2::F32L2Kernel;
use lance_linalg::distance::{Cosine, DistanceType, Dot, L2, Normalize, norm_l2_fsl};

pub const FLAT_COLUMN: &str = "flat";

/// Per-vector L2 norms cached for Cosine distance, so `cosine_with_norms` can
/// skip recomputing each stored vector's norm per comparison. `None` for other
/// metrics and for value types without a norm kernel.
fn cosine_norms_cache(
    vectors: &FixedSizeListArray,
    distance_type: DistanceType,
) -> Option<Arc<Float32Array>> {
    if distance_type != DistanceType::Cosine {
        return None;
    }
    norm_l2_fsl(vectors).ok().map(Arc::new)
}

fn zeroed_primitive_values<T: ArrowPrimitiveType>(values: &dyn Array) -> ArrayRef {
    let values = values.as_primitive::<T>();
    Arc::new(arrow_array::PrimitiveArray::<T>::from_iter_values(
        values.iter().map(Option::unwrap_or_default),
    ))
}

pub(super) fn zeroed_flat_vectors(vectors: &FixedSizeListArray) -> Option<FixedSizeListArray> {
    let values = vectors.values();
    if values.null_count() == 0 {
        return None;
    }
    let DataType::FixedSizeList(item_field, _) = vectors.data_type() else {
        return None;
    };
    let zeroed_values = match vectors.value_type() {
        DataType::Float16 => zeroed_primitive_values::<Float16Type>(values.as_ref()),
        DataType::Float32 => zeroed_primitive_values::<Float32Type>(values.as_ref()),
        DataType::Float64 => zeroed_primitive_values::<Float64Type>(values.as_ref()),
        DataType::UInt8 => zeroed_primitive_values::<UInt8Type>(values.as_ref()),
        _ => return None,
    };
    Some(FixedSizeListArray::new(
        item_field.clone(),
        vectors.value_length(),
        zeroed_values,
        vectors.nulls().cloned(),
    ))
}

/// All data are stored in memory
#[derive(Debug, Clone)]
pub struct FlatFloatStorage {
    metadata: FlatMetadata,
    batch: RecordBatch,
    distance_type: DistanceType,

    f32_l2: F32L2Kernel,

    // helper fields
    pub(super) row_ids: Arc<UInt64Array>,
    vectors: Arc<FixedSizeListArray>,
    /// Null-free vectors with null elements replaced by zero when
    /// `vectors.values()` contains nulls. Matches `norm_l2_fsl` zero-fill.
    dense_vectors: Option<Arc<FixedSizeListArray>>,
    /// Per-vector L2 norms for Cosine. `None` for other metrics.
    norms: Option<Arc<Float32Array>>,
}

impl DeepSizeOf for FlatFloatStorage {
    fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
        let mut size = self.batch.get_array_memory_size();
        if let Some(dense_vectors) = &self.dense_vectors {
            size += dense_vectors.get_array_memory_size();
        }
        if let Some(norms) = &self.norms {
            size += norms.get_array_memory_size();
        }
        size
    }
}

#[lance_derive::async_trait]
impl QuantizerStorage for FlatFloatStorage {
    type Metadata = FlatMetadata;

    fn try_from_batch(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::try_from_batch_with_remapper(batch, metadata, distance_type, frag_reuse_index)
    }

    fn try_from_batch_with_remapper(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let batch = if let Some(frag_reuse_index_ref) = frag_reuse_index.as_ref() {
            frag_reuse_index_ref.remap_row_ids_record_batch(batch, 0)?
        } else {
            batch
        };

        let row_ids = Arc::new(
            batch
                .column_by_name(ROW_ID)
                .ok_or(Error::schema(format!("column {} not found", ROW_ID)))?
                .as_primitive::<UInt64Type>()
                .clone(),
        );
        let vectors = Arc::new(
            batch
                .column_by_name(FLAT_COLUMN)
                .ok_or(Error::schema("column flat not found".to_string()))?
                .as_fixed_size_list()
                .clone(),
        );
        let dense_vectors = zeroed_flat_vectors(&vectors).map(Arc::new);
        let norms = cosine_norms_cache(&vectors, distance_type);
        Ok(Self {
            metadata: metadata.clone(),
            batch,
            distance_type,
            f32_l2: F32L2Kernel::Standard,
            row_ids,
            vectors,
            dense_vectors,
            norms,
        })
    }

    fn metadata(&self) -> &Self::Metadata {
        &self.metadata
    }

    async fn load_partition(
        _: &V1FileReader,
        _: std::ops::Range<usize>,
        _: DistanceType,
        _: &Self::Metadata,
        _: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        unimplemented!("Flat will be used in new index builder which doesn't require this")
    }
}

impl FlatFloatStorage {
    // used for only testing
    pub fn new(vectors: FixedSizeListArray, distance_type: DistanceType) -> Self {
        let row_ids = Arc::new(UInt64Array::from_iter_values(0..vectors.len() as u64));
        let vectors = Arc::new(vectors);

        let batch = RecordBatch::try_from_iter_with_nullable(vec![
            (ROW_ID, row_ids.clone() as ArrayRef, true),
            (FLAT_COLUMN, vectors.clone() as ArrayRef, true),
        ])
        .unwrap();

        let dense_vectors = zeroed_flat_vectors(&vectors).map(Arc::new);
        let norms = cosine_norms_cache(&vectors, distance_type);
        Self {
            metadata: FlatMetadata {
                dim: vectors.value_length() as usize,
            },
            batch,
            distance_type,
            f32_l2: F32L2Kernel::Standard,
            row_ids,
            vectors,
            dense_vectors,
            norms,
        }
    }

    fn scoring_vectors(&self) -> &FixedSizeListArray {
        self.dense_vectors
            .as_deref()
            .unwrap_or(self.vectors.as_ref())
    }

    fn calc_values(&self) -> &dyn Array {
        self.scoring_vectors().values().as_ref()
    }

    pub fn vector(&self, id: u32) -> ArrayRef {
        self.vectors.value(id as usize)
    }
}

impl VectorStore for FlatFloatStorage {
    type DistanceCalculator<'a> = FlatFloatDistanceCalc<'a>;

    fn canonical_flat_vectors(&self) -> Option<&FixedSizeListArray> {
        Some(self.scoring_vectors())
    }

    fn with_f32_l2(mut self, kernel: F32L2Kernel) -> Self {
        if self.distance_type == DistanceType::L2 {
            self.f32_l2 = kernel;
        }
        self
    }

    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch>> {
        Ok([self.batch.clone()].into_iter())
    }

    fn append_batch(&self, batch: RecordBatch, _vector_column: &str) -> Result<Self> {
        // TODO: use chunked storage
        let new_batch = concat_batches(&batch.schema(), vec![&self.batch, &batch])?;
        let mut storage = self.clone();
        storage.row_ids = Arc::new(
            new_batch
                .column_by_name(ROW_ID)
                .ok_or(Error::schema(format!("column {} not found", ROW_ID)))?
                .as_primitive::<UInt64Type>()
                .clone(),
        );
        storage.vectors = Arc::new(
            new_batch
                .column_by_name(FLAT_COLUMN)
                .ok_or(Error::schema("column flat not found".to_string()))?
                .as_fixed_size_list()
                .clone(),
        );
        storage.dense_vectors = zeroed_flat_vectors(&storage.vectors).map(Arc::new);
        storage.norms = cosine_norms_cache(&storage.vectors, storage.distance_type);
        storage.batch = new_batch;
        Ok(storage)
    }

    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn len(&self) -> usize {
        self.vectors.len()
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
        let norms = self.norms.as_ref().map(|n| n.values().as_ref());
        Self::DistanceCalculator::new(
            self.calc_values(),
            self.vectors.value_length() as usize,
            query,
            self.distance_type,
            norms,
        )
        .with_f32_l2(self.f32_l2)
    }

    fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
        let norms = self.norms.as_ref().map(|n| n.values().as_ref());
        Self::DistanceCalculator::new_from_id(
            self.calc_values(),
            self.vectors.value_length() as usize,
            id,
            self.distance_type,
            norms,
        )
        .with_f32_l2(self.f32_l2)
    }
}

/// All data are stored in memory
#[derive(Debug, Clone)]
pub struct FlatBinStorage {
    metadata: FlatMetadata,
    batch: RecordBatch,
    distance_type: DistanceType,

    // helper fields
    pub(super) row_ids: Arc<UInt64Array>,
    vectors: Arc<FixedSizeListArray>,
    /// Null-free vectors with null elements replaced by zero when
    /// `vectors.values()` contains nulls.
    dense_vectors: Option<Arc<FixedSizeListArray>>,
}

impl DeepSizeOf for FlatBinStorage {
    fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
        let mut size = self.batch.get_array_memory_size();
        if let Some(dense_vectors) = &self.dense_vectors {
            size += dense_vectors.get_array_memory_size();
        }
        size
    }
}

#[lance_derive::async_trait]
impl QuantizerStorage for FlatBinStorage {
    type Metadata = FlatMetadata;

    fn try_from_batch(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let frag_reuse_index = frag_reuse_index
            .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::try_from_batch_with_remapper(batch, metadata, distance_type, frag_reuse_index)
    }

    fn try_from_batch_with_remapper(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let batch = if let Some(frag_reuse_index_ref) = frag_reuse_index.as_ref() {
            frag_reuse_index_ref.remap_row_ids_record_batch(batch, 0)?
        } else {
            batch
        };

        let row_ids = Arc::new(
            batch
                .column_by_name(ROW_ID)
                .ok_or(Error::schema(format!("column {} not found", ROW_ID)))?
                .as_primitive::<UInt64Type>()
                .clone(),
        );
        let vectors = Arc::new(
            batch
                .column_by_name(FLAT_COLUMN)
                .ok_or(Error::schema("column flat not found".to_string()))?
                .as_fixed_size_list()
                .clone(),
        );
        let dense_vectors = zeroed_flat_vectors(&vectors).map(Arc::new);
        Ok(Self {
            metadata: metadata.clone(),
            batch,
            distance_type,
            row_ids,
            vectors,
            dense_vectors,
        })
    }

    fn metadata(&self) -> &Self::Metadata {
        &self.metadata
    }

    async fn load_partition(
        _: &V1FileReader,
        _: std::ops::Range<usize>,
        _: DistanceType,
        _: &Self::Metadata,
        _: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        unimplemented!("Flat will be used in new index builder which doesn't require this")
    }
}

impl FlatBinStorage {
    // used for only testing
    pub fn new(vectors: FixedSizeListArray, distance_type: DistanceType) -> Self {
        let row_ids = Arc::new(UInt64Array::from_iter_values(0..vectors.len() as u64));
        let vectors = Arc::new(vectors);

        let batch = RecordBatch::try_from_iter_with_nullable(vec![
            (ROW_ID, row_ids.clone() as ArrayRef, true),
            (FLAT_COLUMN, vectors.clone() as ArrayRef, true),
        ])
        .unwrap();

        let dense_vectors = zeroed_flat_vectors(&vectors).map(Arc::new);
        Self {
            metadata: FlatMetadata {
                dim: vectors.value_length() as usize,
            },
            batch,
            distance_type,
            row_ids,
            vectors,
            dense_vectors,
        }
    }

    fn calc_values(&self) -> &dyn Array {
        self.dense_vectors
            .as_deref()
            .unwrap_or(self.vectors.as_ref())
            .values()
            .as_ref()
    }

    pub fn vector(&self, id: u32) -> ArrayRef {
        self.vectors.value(id as usize)
    }
}

impl VectorStore for FlatBinStorage {
    type DistanceCalculator<'a> = FlatDistanceCal<'a, UInt8Type>;

    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch>> {
        Ok([self.batch.clone()].into_iter())
    }

    fn append_batch(&self, batch: RecordBatch, _vector_column: &str) -> Result<Self> {
        // TODO: use chunked storage
        let new_batch = concat_batches(&batch.schema(), vec![&self.batch, &batch])?;
        let mut storage = self.clone();
        storage.row_ids = Arc::new(
            new_batch
                .column_by_name(ROW_ID)
                .ok_or(Error::schema(format!("column {} not found", ROW_ID)))?
                .as_primitive::<UInt64Type>()
                .clone(),
        );
        storage.vectors = Arc::new(
            new_batch
                .column_by_name(FLAT_COLUMN)
                .ok_or(Error::schema("column flat not found".to_string()))?
                .as_fixed_size_list()
                .clone(),
        );
        storage.dense_vectors = zeroed_flat_vectors(&storage.vectors).map(Arc::new);
        storage.batch = new_batch;
        Ok(storage)
    }

    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn len(&self) -> usize {
        self.vectors.len()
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
        Self::DistanceCalculator::new_binary(
            self.calc_values(),
            self.vectors.value_length() as usize,
            query,
            self.distance_type,
        )
    }

    fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
        Self::DistanceCalculator::new_binary_from_id(
            self.calc_values(),
            self.vectors.value_length() as usize,
            id,
            self.distance_type,
        )
    }
}

type FlatBatchKernel<T> = fn(&[T], &[T], usize, &mut [f32]);

fn flat_batch_kernel<T: L2 + Cosine + Dot>(metric: DistanceType) -> FlatBatchKernel<T> {
    match metric {
        DistanceType::L2 => T::l2_pair_batch_into,
        DistanceType::Dot => |query, values, dim, out| {
            T::dot_pair_batch_into(query, values, dim, out);
            for distance in out {
                *distance = 1.0 - *distance;
            }
        },
        DistanceType::Cosine => |query, values, dim, out| {
            for (distance, row) in out.iter_mut().zip(values.chunks_exact(dim)) {
                *distance = T::cosine(query, row);
            }
        },
        DistanceType::Hamming => unreachable!("Hamming uses a binary calculator"),
    }
}

pub struct FlatDistanceCal<'a, T: ArrowPrimitiveType> {
    vectors: &'a [T::Native],
    query: Cow<'a, [T::Native]>,
    dimension: usize,
    query_norm: Option<f32>,
    vector_norms: Option<&'a [f32]>,
    #[allow(clippy::type_complexity)]
    distance_fn: fn(&[T::Native], &[T::Native]) -> f32,
    batch_kernel: FlatBatchKernel<T::Native>,
}

impl<'a, T> FlatDistanceCal<'a, T>
where
    T: ArrowPrimitiveType,
    T::Native: L2 + Cosine + Dot,
{
    #[allow(deprecated)] // The DistCalculator interface is infallible.
    fn new(
        values: &'a dyn Array,
        dimension: usize,
        query: ArrayRef,
        distance_type: DistanceType,
        vector_norms: Option<&'a [f32]>,
    ) -> Self {
        debug_assert!(
            vector_norms.is_none_or(|norms| norms.len() * dimension == values.len()),
            "expected one cached norm per vector"
        );
        // Gained significant performance improvement by using strong typed primitive slice.
        let flat_array = values.as_primitive::<T>();
        let query: Cow<'a, [T::Native]> = Cow::Owned(query.as_primitive::<T>().values().to_vec());
        // Only cache the query norm alongside the stored norms.
        let query_norm = (distance_type == DistanceType::Cosine && vector_norms.is_some())
            .then(|| T::Native::norm_l2(query.as_ref()));
        Self {
            vectors: flat_array.values(),
            query,
            dimension,
            query_norm,
            vector_norms,
            distance_fn: distance_type.func(),
            batch_kernel: flat_batch_kernel(distance_type),
        }
    }

    #[allow(deprecated)] // The DistCalculator interface is infallible.
    fn new_from_id(
        values: &'a dyn Array,
        dimension: usize,
        id: u32,
        distance_type: DistanceType,
        vector_norms: Option<&'a [f32]>,
    ) -> Self {
        debug_assert!(
            vector_norms.is_none_or(|norms| norms.len() * dimension == values.len()),
            "expected one cached norm per vector"
        );
        let flat_array = values.as_primitive::<T>();
        let vectors = flat_array.values();
        let id = id as usize;
        let query: Cow<'a, [T::Native]> =
            Cow::Borrowed(&vectors[dimension * id..dimension * (id + 1)]);
        // The query is stored vector `id`, so reuse its cached norm.
        let query_norm = match (distance_type, vector_norms) {
            (DistanceType::Cosine, Some(norms)) => Some(norms[id]),
            _ => None,
        };
        Self {
            vectors,
            query,
            dimension,
            query_norm,
            vector_norms,
            distance_fn: distance_type.func(),
            batch_kernel: flat_batch_kernel(distance_type),
        }
    }
}

impl<'a> FlatDistanceCal<'a, UInt8Type> {
    fn new_binary(
        values: &'a dyn Array,
        dimension: usize,
        query: ArrayRef,
        _distance_type: DistanceType,
    ) -> Self {
        // Gained significant performance improvement by using strong typed primitive slice.
        // TODO: to support other data types other than `f32`, make FlatDistanceCal a generic struct.
        let flat_array = values.as_primitive::<UInt8Type>();
        Self {
            vectors: flat_array.values(),
            query: Cow::Owned(query.as_primitive::<UInt8Type>().values().to_vec()),
            dimension,
            query_norm: None,
            vector_norms: None,
            distance_fn: hamming,
            batch_kernel: hamming_distance_batch_into,
        }
    }

    fn new_binary_from_id(
        values: &'a dyn Array,
        dimension: usize,
        id: u32,
        _distance_type: DistanceType,
    ) -> Self {
        let flat_array = values.as_primitive::<UInt8Type>();
        let vectors = flat_array.values();
        let id = id as usize;
        Self {
            vectors,
            query: Cow::Borrowed(&vectors[dimension * id..dimension * (id + 1)]),
            dimension,
            query_norm: None,
            vector_norms: None,
            distance_fn: hamming,
            batch_kernel: hamming_distance_batch_into,
        }
    }
}

impl<T: ArrowPrimitiveType> FlatDistanceCal<'_, T> {
    #[inline]
    fn get_vector(&self, id: u32) -> &[T::Native] {
        &self.vectors[self.dimension * id as usize..self.dimension * (id + 1) as usize]
    }
}

impl<T: ArrowPrimitiveType> DistCalculator for FlatDistanceCal<'_, T>
where
    T::Native: Cosine,
{
    #[inline]
    fn distance(&self, id: u32) -> f32 {
        let query = self.query.as_ref();
        let vector = self.get_vector(id);
        match (self.query_norm, self.vector_norms) {
            (Some(x_norm), Some(norms)) => {
                T::Native::cosine_with_norms(query, x_norm, norms[id as usize], vector)
            }
            _ => (self.distance_fn)(query, vector),
        }
    }

    fn try_visit_selected_distances(
        &self,
        offsets: &[u32],
        _scratch: &mut Vec<f32>,
        mut visit: impl FnMut(u32, f32),
    ) -> bool {
        if let (Some(query_norm), Some(norms)) = (self.query_norm, self.vector_norms) {
            for &id in offsets {
                visit(
                    id,
                    T::Native::cosine_with_norms(
                        &self.query,
                        query_norm,
                        norms[id as usize],
                        self.get_vector(id),
                    ),
                );
            }
            return true;
        }
        visit_selected_vectors(
            self.vectors,
            self.dimension,
            0,
            offsets,
            |values, scores| (self.batch_kernel)(&self.query, values, self.dimension, scores),
            visit,
        );
        true
    }

    fn distance_all(&self, _k_hint: usize) -> Vec<f32> {
        let query = self.query.as_ref();
        let mut scores = vec![0.0; self.vectors.len() / self.dimension];
        match (self.query_norm, self.vector_norms) {
            (Some(x_norm), Some(norms)) => {
                T::Native::cosine_with_norms_batch_into(
                    query,
                    x_norm,
                    self.vectors,
                    norms,
                    self.dimension,
                    &mut scores,
                );
            }
            _ => {
                (self.batch_kernel)(query, self.vectors, self.dimension, &mut scores);
            }
        }
        scores
    }

    #[inline]
    fn prefetch(&self, id: u32) {
        let vector = self.get_vector(id);
        do_prefetch(vector)
    }
}

pub enum FlatFloatDistanceCalc<'a> {
    Float16(FlatDistanceCal<'a, Float16Type>),
    Float32(FlatDistanceCal<'a, Float32Type>),
    Float64(FlatDistanceCal<'a, Float64Type>),
}

impl<'a> FlatFloatDistanceCalc<'a> {
    fn with_f32_l2(mut self, kernel: F32L2Kernel) -> Self {
        if kernel == F32L2Kernel::FourAccumulators
            && let Self::Float32(calc) = &mut self
        {
            calc.distance_fn = kernel.pair();
            calc.batch_kernel = kernel.pair_batch();
        }
        self
    }

    fn new(
        values: &'a dyn Array,
        dimension: usize,
        query: ArrayRef,
        distance_type: DistanceType,
        vector_norms: Option<&'a [f32]>,
    ) -> Self {
        match values.data_type() {
            DataType::Float16 => Self::Float16(FlatDistanceCal::<Float16Type>::new(
                values,
                dimension,
                query,
                distance_type,
                vector_norms,
            )),
            DataType::Float32 => Self::Float32(FlatDistanceCal::<Float32Type>::new(
                values,
                dimension,
                query,
                distance_type,
                vector_norms,
            )),
            DataType::Float64 => Self::Float64(FlatDistanceCal::<Float64Type>::new(
                values,
                dimension,
                query,
                distance_type,
                vector_norms,
            )),
            dt => panic!("flat float storage does not support data type {dt}"),
        }
    }

    fn new_from_id(
        values: &'a dyn Array,
        dimension: usize,
        id: u32,
        distance_type: DistanceType,
        vector_norms: Option<&'a [f32]>,
    ) -> Self {
        match values.data_type() {
            DataType::Float16 => Self::Float16(FlatDistanceCal::<Float16Type>::new_from_id(
                values,
                dimension,
                id,
                distance_type,
                vector_norms,
            )),
            DataType::Float32 => Self::Float32(FlatDistanceCal::<Float32Type>::new_from_id(
                values,
                dimension,
                id,
                distance_type,
                vector_norms,
            )),
            DataType::Float64 => Self::Float64(FlatDistanceCal::<Float64Type>::new_from_id(
                values,
                dimension,
                id,
                distance_type,
                vector_norms,
            )),
            dt => panic!("flat float storage does not support data type {dt}"),
        }
    }
}

impl DistCalculator for FlatFloatDistanceCalc<'_> {
    fn distance(&self, id: u32) -> f32 {
        match self {
            Self::Float16(calc) => calc.distance(id),
            Self::Float32(calc) => calc.distance(id),
            Self::Float64(calc) => calc.distance(id),
        }
    }

    fn distance_all(&self, k_hint: usize) -> Vec<f32> {
        match self {
            Self::Float16(calc) => calc.distance_all(k_hint),
            Self::Float32(calc) => calc.distance_all(k_hint),
            Self::Float64(calc) => calc.distance_all(k_hint),
        }
    }

    fn try_visit_selected_distances(
        &self,
        offsets: &[u32],
        scratch: &mut Vec<f32>,
        visit: impl FnMut(u32, f32),
    ) -> bool {
        match self {
            Self::Float16(calc) => calc.try_visit_selected_distances(offsets, scratch, visit),
            Self::Float32(calc) => calc.try_visit_selected_distances(offsets, scratch, visit),
            Self::Float64(calc) => calc.try_visit_selected_distances(offsets, scratch, visit),
        }
    }

    fn prefetch(&self, id: u32) {
        match self {
            Self::Float16(calc) => calc.prefetch(id),
            Self::Float32(calc) => calc.prefetch(id),
            Self::Float64(calc) => calc.prefetch(id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{Float16Array, Float32Array, Float64Array};
    use half::f16;
    use lance_arrow::FixedSizeListArrayExt;
    use rstest::rstest;

    #[test]
    fn hnsw_build_store_keeps_search_reduction_separate() {
        let x = [0.0; 128];
        let mut y = [1.0; 128];
        y[0] = 4096.0;
        let values = Float32Array::from_iter_values(x.into_iter().chain(y));
        let vectors = FixedSizeListArray::try_new_from_values(values, 128).unwrap();
        let search = FlatFloatStorage::new(vectors, DistanceType::L2);
        let build = search.clone().with_f32_l2(F32L2Kernel::FourAccumulators);
        let batch = build.to_batches().unwrap().next().unwrap();
        let loaded =
            FlatFloatStorage::try_from_batch(batch, build.metadata(), DistanceType::L2, None)
                .unwrap();
        for (store, kernel) in [
            (&build, F32L2Kernel::FourAccumulators),
            (&search, F32L2Kernel::Standard),
            (&loaded, F32L2Kernel::Standard),
        ] {
            let expected = kernel.pair()(&x, &y).to_bits();
            let calc = store.dist_calculator_from_id(0);
            assert_eq!(calc.distance(1).to_bits(), expected);
            let query = store.dist_calculator(Arc::new(Float32Array::from(x.to_vec())), 0.0);
            let mut scores = Vec::new();
            assert!(
                query.try_visit_selected_distances(&[1, 0, 1], &mut Vec::new(), |_, score| scores
                    .push(score.to_bits()))
            );
            assert_eq!(scores, [expected, 0, expected]);
        }
    }

    #[rstest]
    fn selected_distances_match_pairs(
        #[values(DistanceType::L2, DistanceType::Dot, DistanceType::Cosine)] metric: DistanceType,
    ) {
        const DIM: usize = 19;
        let values =
            Float32Array::from_iter_values((0..300 * DIM).map(|i| (i as f32 * 0.73).cos()));
        let vectors = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();
        let storage = FlatFloatStorage::new(vectors, metric);
        let query = Arc::new(Float32Array::from_iter_values(
            (0..DIM).map(|i| (i as f32 * 0.37).sin()),
        ));
        let calc = storage.dist_calculator(query, 0.0);
        let mut ids: Vec<_> = (0..160).filter(|id| id % 9 != 0).collect();
        ids.extend((160..300).rev().step_by(3));
        let expected: Vec<_> = ids
            .iter()
            .map(|&id| (id, calc.distance(id).to_bits()))
            .collect();
        let mut actual = Vec::new();
        assert!(
            calc.try_visit_selected_distances(&ids, &mut Vec::new(), |id, distance| actual
                .push((id, distance.to_bits())))
        );
        assert_eq!(actual, expected);
    }

    fn make_f16_storage() -> FlatFloatStorage {
        let values = Float16Array::from(vec![
            f16::from_f32(1.0),
            f16::from_f32(2.0),
            f16::from_f32(4.0),
            f16::from_f32(6.0),
        ]);
        let vectors = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        FlatFloatStorage::new(vectors, DistanceType::L2)
    }

    fn make_f64_storage() -> FlatFloatStorage {
        let values = Float64Array::from(vec![1.0, 2.0, 4.0, 6.0]);
        let vectors = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        FlatFloatStorage::new(vectors, DistanceType::L2)
    }

    #[test]
    fn test_flat_float_storage_distance_f16() {
        let storage = make_f16_storage();
        let query: ArrayRef = Arc::new(Float16Array::from(vec![
            f16::from_f32(1.0),
            f16::from_f32(2.0),
        ]));

        let calc = storage.dist_calculator(query, 0.0);
        let distances = calc.distance_all(2);

        assert_eq!(distances.len(), 2);
        assert_eq!(distances[0], 0.0);
        assert!((distances[1] - 25.0).abs() < 1e-4);
    }

    #[test]
    fn test_flat_float_storage_distance_f64() {
        let storage = make_f64_storage();
        let query: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0]));

        let calc = storage.dist_calculator(query, 0.0);
        let distances = calc.distance_all(2);

        assert_eq!(distances.len(), 2);
        assert_eq!(distances[0], 0.0);
        assert!((distances[1] - 25.0).abs() < 1e-6);
    }

    fn make_flat_test_batch(vectors: FixedSizeListArray, first_row_id: u64) -> RecordBatch {
        let num_rows = vectors.len() as u64;
        RecordBatch::try_from_iter(vec![
            (
                ROW_ID,
                Arc::new(UInt64Array::from_iter_values(
                    first_row_id..first_row_id + num_rows,
                )) as ArrayRef,
            ),
            (FLAT_COLUMN, Arc::new(vectors) as ArrayRef),
        ])
        .unwrap()
    }

    /// Assert that the cached-norm Cosine path agrees with the uncached
    /// `Cosine::cosine` reference for both `distance` and `distance_all`.
    fn assert_cosine_matches_uncached<T>(vectors: FixedSizeListArray, query: ArrayRef)
    where
        T: ArrowPrimitiveType,
        T::Native: L2 + Cosine + Dot,
    {
        let dim = vectors.value_length() as usize;
        let values = vectors.values().as_primitive::<T>().values().to_vec();
        let query_values = query.as_primitive::<T>().values().to_vec();

        let storage = FlatFloatStorage::new(vectors, DistanceType::Cosine);
        let calc = storage.dist_calculator(query, 0.0);
        let all = calc.distance_all(storage.len());
        assert_eq!(all.len(), storage.len());

        for (id, vector) in values.chunks_exact(dim).enumerate() {
            let expected = T::Native::cosine(&query_values, vector);
            assert!(
                (all[id] - expected).abs() < 1e-5,
                "distance_all[{id}]: {} vs uncached {expected}",
                all[id]
            );
            assert!(
                (calc.distance(id as u32) - expected).abs() < 1e-5,
                "distance({id}): {} vs uncached {expected}",
                calc.distance(id as u32)
            );
        }
    }

    #[test]
    fn test_cosine_cached_norms_match_uncached_cosine() {
        // Caching the stored vectors' norms must not change the distances that
        // `Cosine::cosine` would compute inline, for any supported value type.
        let f32_vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            4,
        )
        .unwrap();
        assert_cosine_matches_uncached::<Float32Type>(
            f32_vectors,
            Arc::new(Float32Array::from(vec![0.5, 0.5, 0.5, 0.5])),
        );

        let f16_values: Vec<f16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
            .iter()
            .map(|&v| f16::from_f32(v))
            .collect();
        let f16_vectors =
            FixedSizeListArray::try_new_from_values(Float16Array::from(f16_values), 4).unwrap();
        assert_cosine_matches_uncached::<Float16Type>(
            f16_vectors,
            Arc::new(Float16Array::from(vec![f16::from_f32(0.5); 4])),
        );

        let f64_vectors = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            4,
        )
        .unwrap();
        assert_cosine_matches_uncached::<Float64Type>(
            f64_vectors,
            Arc::new(Float64Array::from(vec![0.5, 0.5, 0.5, 0.5])),
        );
    }

    #[rstest]
    #[case::l2(DistanceType::L2, false)]
    #[case::dot(DistanceType::Dot, false)]
    #[case::cosine(DistanceType::Cosine, true)]
    fn test_norms_cached_only_for_cosine(
        #[case] distance_type: DistanceType,
        #[case] expect_norms: bool,
    ) {
        let values = Float32Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let vectors = FixedSizeListArray::try_new_from_values(values, 4).unwrap();
        let batch = make_flat_test_batch(vectors.clone(), 0);
        let metadata = FlatMetadata { dim: 4 };

        let loaded =
            FlatFloatStorage::try_from_batch(batch, &metadata, distance_type, None).unwrap();
        assert_eq!(loaded.distance_type(), distance_type);
        assert_eq!(loaded.norms.is_some(), expect_norms);

        // `new` is on the build path (see `HnswBuilder::build`) and must agree.
        let built = FlatFloatStorage::new(vectors, distance_type);
        assert_eq!(built.norms.is_some(), expect_norms);
    }

    #[test]
    fn test_append_batch_recomputes_norms() {
        // A stale norms cache would silently truncate `distance_all` via `zip`,
        // so appending must extend it to cover the new rows.
        let head = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, 3.0, 4.0]),
            4,
        )
        .unwrap();
        let storage = FlatFloatStorage::new(head, DistanceType::Cosine);
        assert_eq!(storage.norms.as_ref().unwrap().len(), 1);

        let tail = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
            4,
        )
        .unwrap();
        let appended = storage
            .append_batch(make_flat_test_batch(tail, 1), FLAT_COLUMN)
            .unwrap();

        assert_eq!(appended.len(), 3);
        let norms = appended.norms.as_ref().expect("norms kept after append");
        assert_eq!(norms.len(), 3);
        for (id, expected) in [
            (0, 30.0f32.sqrt()),
            (1, 174.0f32.sqrt()),
            (2, 446.0f32.sqrt()),
        ] {
            assert!(
                (norms.value(id) - expected).abs() < 1e-4,
                "norms[{id}]: {} vs {expected}",
                norms.value(id)
            );
        }

        let query: ArrayRef = Arc::new(Float32Array::from(vec![0.5, 0.5, 0.5, 0.5]));
        assert_eq!(
            appended.dist_calculator(query, 0.0).distance_all(3).len(),
            3
        );
    }

    #[test]
    fn test_dist_calculator_from_id_reuses_cached_norms() {
        // HNSW builds graphs through `dist_calculator_from_id`; the query is a
        // stored vector, so its norm comes from the cache instead of `norm_l2`.
        let values = Float32Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let vectors = FixedSizeListArray::try_new_from_values(values, 4).unwrap();
        let storage = FlatFloatStorage::new(vectors, DistanceType::Cosine);

        let calc = storage.dist_calculator_from_id(1);
        // Self-distance of a vector against itself is ~0 under cosine.
        assert!(calc.distance(1).abs() < 1e-6, "got {}", calc.distance(1));

        let expected = f32::cosine(&[5.0, 6.0, 7.0, 8.0], &[1.0, 2.0, 3.0, 4.0]);
        assert!(
            (calc.distance(0) - expected).abs() < 1e-6,
            "{} vs {expected}",
            calc.distance(0)
        );
    }

    #[test]
    fn normalized_f16_cosine_keeps_self_match_at_zero_lower_bound() {
        let values = Float16Array::from(vec![
            f16::from_f32(7.0),
            f16::from_f32(47.0),
            f16::from_f32(13.0),
        ]);
        let raw = FixedSizeListArray::try_new_from_values(values, 3).unwrap();
        let normalized = lance_linalg::kernels::normalize_fsl(&raw).unwrap();
        let query = normalized.value(0);
        let batch = make_flat_test_batch(normalized, 0);
        let storage = FlatFloatStorage::try_from_batch(
            batch,
            &FlatMetadata { dim: 3 },
            DistanceType::Cosine,
            None,
        )
        .unwrap();

        let distance = storage.dist_calculator(query, 0.0).distance(0);
        assert!(
            distance >= 0.0,
            "lower_bound=0 would drop self-match: {distance}"
        );
    }

    #[test]
    fn test_deep_size_accounts_for_cached_norms() {
        let values = Float32Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let vectors = FixedSizeListArray::try_new_from_values(values, 4).unwrap();

        let cosine = FlatFloatStorage::new(vectors.clone(), DistanceType::Cosine);
        let l2 = FlatFloatStorage::new(vectors, DistanceType::L2);
        assert!(
            cosine.deep_size_of() > l2.deep_size_of(),
            "cosine storage must report the cached norms: {} vs {}",
            cosine.deep_size_of(),
            l2.deep_size_of()
        );
    }

    fn float_child_null_vectors(dtype: &DataType, masked_value: f64) -> FixedSizeListArray {
        let nulls = Some(arrow::buffer::NullBuffer::from(vec![
            true, true, true, false,
        ]));
        let values: ArrayRef = match dtype {
            DataType::Float16 => Arc::new(Float16Array::new(
                vec![
                    f16::from_f32(0.0),
                    f16::from_f32(1.0),
                    f16::from_f32(1.0),
                    f16::from_f64(masked_value),
                ]
                .into(),
                nulls,
            )),
            DataType::Float32 => Arc::new(Float32Array::new(
                vec![0.0_f32, 1.0, 1.0, masked_value as f32].into(),
                nulls,
            )),
            DataType::Float64 => Arc::new(Float64Array::new(
                vec![0.0_f64, 1.0, 1.0, masked_value].into(),
                nulls,
            )),
            other => panic!("unexpected dtype {other}"),
        };
        FixedSizeListArray::try_new_from_values(values, 2).unwrap()
    }

    fn check_cosine_pair(storage: &FlatFloatStorage, query: ArrayRef) {
        let eps = 1e-5;
        let from0 = storage.dist_calculator_from_id(0).distance(1);
        let from1 = storage.dist_calculator_from_id(1).distance(0);
        let calc = storage.dist_calculator(query, 0.0);
        let single = calc.distance(1);
        let all = calc.distance_all(2);
        let mut visited = Vec::new();
        assert!(
            calc.try_visit_selected_distances(&[0, 1], &mut Vec::new(), |id, d| {
                visited.push((id, d));
            })
        );
        for (label, got) in [
            ("from_id(0)->1", from0),
            ("from_id(1)->0", from1),
            ("query->1", single),
            ("distance_all[1]", all[1]),
            ("visit[1]", visited[1].1),
        ] {
            assert!((got - 1.0).abs() < eps, "{label}: expected 1.0, got {got}");
        }
        let persisted = storage.to_batches().unwrap().next().unwrap();
        let persisted_fsl = persisted
            .column_by_name(FLAT_COLUMN)
            .unwrap()
            .as_fixed_size_list();
        assert_eq!(persisted_fsl.values().null_count(), 1);

        let canonical_fsl = storage.canonical_flat_vectors().unwrap();
        let canonical_dist = if canonical_fsl.value_type() == DataType::Float64 {
            crate::vector::canonical::canonical_score_fsl_row_f64(
                lance_linalg::distance::MetricType::Cosine,
                &[0.0, 1.0],
                canonical_fsl,
                1,
            )
            .unwrap()
            .unwrap()
        } else {
            crate::vector::canonical::canonical_score_fsl_row(
                lance_linalg::distance::MetricType::Cosine,
                &[0.0, 1.0],
                canonical_fsl,
                1,
                &mut Vec::new(),
            )
            .unwrap()
            .unwrap()
        };
        assert!(
            (canonical_dist - 1.0).abs() < eps,
            "canonical_flat_vectors cosine: expected 1.0, got {canonical_dist}"
        );
    }

    #[rstest]
    #[case::f16(DataType::Float16)]
    #[case::f32(DataType::Float32)]
    #[case::f64(DataType::Float64)]
    fn flat_float_storage_cosine_with_child_nulls_matches_zero_filled_norms(
        #[case] dtype: DataType,
    ) {
        let vectors = float_child_null_vectors(&dtype, 2.0);
        let query = vectors.value(0);
        let built = FlatFloatStorage::new(vectors.clone(), DistanceType::Cosine);
        check_cosine_pair(&built, query.clone());

        let loaded = FlatFloatStorage::try_from_batch(
            make_flat_test_batch(vectors.clone(), 0),
            &FlatMetadata { dim: 2 },
            DistanceType::Cosine,
            None,
        )
        .unwrap();
        check_cosine_pair(&loaded, query.clone());

        let head = FlatFloatStorage::new(vectors.slice(0, 1), DistanceType::Cosine);
        let appended = head
            .append_batch(make_flat_test_batch(vectors.slice(1, 1), 1), FLAT_COLUMN)
            .unwrap();
        check_cosine_pair(&appended, query.clone());

        let l2_store =
            FlatFloatStorage::new(float_child_null_vectors(&dtype, -50.0), DistanceType::L2);
        let l2_calc = l2_store.dist_calculator(query.clone(), 0.0);
        assert!((l2_store.dist_calculator_from_id(0).distance(1) - 2.0).abs() < 1e-4);
        assert!((l2_calc.distance(1) - 2.0).abs() < 1e-4);
        assert!((l2_calc.distance_all(2)[1] - 2.0).abs() < 1e-4);
        let mut l2_visited = Vec::new();
        assert!(
            l2_calc.try_visit_selected_distances(&[0, 1], &mut Vec::new(), |id, d| {
                l2_visited.push((id, d));
            })
        );
        assert!((l2_visited[1].1 - 2.0).abs() < 1e-4);

        let dot_store = FlatFloatStorage::new(vectors, DistanceType::Dot);
        let dot_calc = dot_store.dist_calculator(query, 0.0);
        assert!((dot_store.dist_calculator_from_id(0).distance(1) - 1.0).abs() < 1e-5);
        assert!((dot_calc.distance(1) - 1.0).abs() < 1e-5);
        assert!((dot_calc.distance_all(2)[1] - 1.0).abs() < 1e-5);
        let mut dot_visited = Vec::new();
        assert!(
            dot_calc.try_visit_selected_distances(&[0, 1], &mut Vec::new(), |id, d| {
                dot_visited.push((id, d));
            })
        );
        assert!((dot_visited[1].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn flat_bin_storage_hamming_with_child_nulls() {
        let values = arrow_array::UInt8Array::new(
            vec![1_u8, 0, 1, 0xFF].into(),
            Some(arrow::buffer::NullBuffer::from(vec![
                true, true, true, false,
            ])),
        );
        let vectors = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let query = vectors.value(0);

        let built = FlatBinStorage::new(vectors.clone(), DistanceType::Hamming);
        let loaded = FlatBinStorage::try_from_batch(
            make_flat_test_batch(vectors.clone(), 0),
            &FlatMetadata { dim: 2 },
            DistanceType::Hamming,
            None,
        )
        .unwrap();
        let head = FlatBinStorage::new(vectors.slice(0, 1), DistanceType::Hamming);
        let appended = head
            .append_batch(make_flat_test_batch(vectors.slice(1, 1), 1), FLAT_COLUMN)
            .unwrap();

        for store in [&built, &loaded, &appended] {
            let calc = store.dist_calculator(query.clone(), 0.0);
            assert_eq!(store.dist_calculator_from_id(0).distance(1), 0.0);
            assert_eq!(calc.distance(1), 0.0);
            assert_eq!(calc.distance_all(2), vec![0.0, 0.0]);
            let mut visited = Vec::new();
            assert!(
                calc.try_visit_selected_distances(&[0, 1], &mut Vec::new(), |id, d| {
                    visited.push((id, d));
                })
            );
            assert_eq!(visited, vec![(0, 0.0), (1, 0.0)]);
            let persisted = store.to_batches().unwrap().next().unwrap();
            let persisted_fsl = persisted
                .column_by_name(FLAT_COLUMN)
                .unwrap()
                .as_fixed_size_list();
            assert_eq!(persisted_fsl.values().null_count(), 1);
        }
    }

    #[test]
    fn flat_storage_sliced_odd_offset_child_nulls() {
        // dim = 3, slice(1, 2) starts at non-byte-aligned bit offset 3.
        // Sliced rows are [3.0, null(NaN), 4.0] and [3.0, 4.0, null(Inf)].
        let values = Float32Array::new(
            vec![
                99.0_f32,
                99.0,
                99.0,
                3.0,
                f32::NAN,
                4.0,
                3.0,
                4.0,
                f32::INFINITY,
            ]
            .into(),
            Some(arrow::buffer::NullBuffer::from(vec![
                true, true, true, true, false, true, true, true, false,
            ])),
        );
        let vectors = FixedSizeListArray::try_new_from_values(values, 3)
            .unwrap()
            .slice(1, 2);
        let query: ArrayRef = Arc::new(Float32Array::from(vec![3.0_f32, 0.0, 4.0]));

        let cosine = FlatFloatStorage::new(vectors.clone(), DistanceType::Cosine);
        assert!((cosine.dist_calculator_from_id(0).distance(1) - 0.64).abs() < 1e-5);
        assert!((cosine.dist_calculator(query.clone(), 0.0).distance(1) - 0.64).abs() < 1e-5);
        let canonical = crate::vector::canonical::canonical_score_fsl_row(
            lance_linalg::distance::MetricType::Cosine,
            &[3.0, 0.0, 4.0],
            cosine.canonical_flat_vectors().unwrap(),
            1,
            &mut Vec::new(),
        )
        .unwrap()
        .unwrap();
        assert!((canonical - 0.64).abs() < 1e-5);

        let l2 = FlatFloatStorage::new(vectors.clone(), DistanceType::L2);
        assert!((l2.dist_calculator(query.clone(), 0.0).distance(1) - 32.0).abs() < 1e-4);

        let dot = FlatFloatStorage::new(vectors, DistanceType::Dot);
        assert!((dot.dist_calculator(query, 0.0).distance(1) + 8.0).abs() < 1e-5);

        let bin_values = arrow_array::UInt8Array::new(
            vec![99_u8, 99, 99, 1, 0xFF, 0, 1, 0, 0xFF].into(),
            Some(arrow::buffer::NullBuffer::from(vec![
                true, true, true, true, false, true, true, true, false,
            ])),
        );
        let bin_vectors = FixedSizeListArray::try_new_from_values(bin_values, 3)
            .unwrap()
            .slice(1, 2);
        let bin_store = FlatBinStorage::new(bin_vectors, DistanceType::Hamming);
        assert_eq!(bin_store.dist_calculator_from_id(0).distance(1), 0.0);
    }

    #[test]
    fn test_flat_cosine_distance_all_matches_scalar_with_norms() {
        let dim = 24usize;
        let rows = 7usize;
        let data: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.23).sin()) * 2.0)
            .collect();
        let query_f32: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.41).cos()) * 1.5).collect();

        // f32 (exact bit parity with distance(id))
        let vecs_f32 =
            FixedSizeListArray::try_new_from_values(Float32Array::from(data.clone()), dim as i32)
                .unwrap();
        let store_f32 = FlatFloatStorage::new(vecs_f32, DistanceType::Cosine);
        let calc_f32 =
            store_f32.dist_calculator(Arc::new(Float32Array::from(query_f32.clone())), 0.0);
        let got_f32 = calc_f32.distance_all(rows);
        for id in 0..rows as u32 {
            assert_eq!(
                got_f32[id as usize].to_bits(),
                calc_f32.distance(id).to_bits()
            );
        }

        // f16
        let data_f16: Vec<half::f16> = data.iter().copied().map(half::f16::from_f32).collect();
        let query_f16: Vec<half::f16> =
            query_f32.iter().copied().map(half::f16::from_f32).collect();
        let vecs_f16 = FixedSizeListArray::try_new_from_values(
            arrow_array::Float16Array::from(data_f16),
            dim as i32,
        )
        .unwrap();
        let store_f16 = FlatFloatStorage::new(vecs_f16, DistanceType::Cosine);
        let calc_f16 =
            store_f16.dist_calculator(Arc::new(arrow_array::Float16Array::from(query_f16)), 0.0);
        let got_f16 = calc_f16.distance_all(rows);
        for id in 0..rows as u32 {
            let want = calc_f16.distance(id);
            assert!((got_f16[id as usize] - want).abs() < 1e-4);
        }

        // f64
        let data_f64: Vec<f64> = data.iter().copied().map(f64::from).collect();
        let query_f64: Vec<f64> = query_f32.iter().copied().map(f64::from).collect();
        let vecs_f64 = FixedSizeListArray::try_new_from_values(
            arrow_array::Float64Array::from(data_f64),
            dim as i32,
        )
        .unwrap();
        let store_f64 = FlatFloatStorage::new(vecs_f64, DistanceType::Cosine);
        let calc_f64 =
            store_f64.dist_calculator(Arc::new(arrow_array::Float64Array::from(query_f64)), 0.0);
        let got_f64 = calc_f64.distance_all(rows);
        for id in 0..rows as u32 {
            let want = calc_f64.distance(id);
            assert!((got_f64[id as usize] - want).abs() < 1e-6);
        }
    }
}
