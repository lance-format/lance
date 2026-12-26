// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Product Quantizer Builder
//!

use std::sync::Arc;

use crate::vector::kmeans::KMeansAlgorithm;
use crate::vector::kmeans::emeans::{EMeansParams, train_emeans};
use crate::vector::quantizer::QuantizerBuildParams;
use arrow::array::PrimitiveBuilder;
use arrow::compute::cast;
use arrow_array::types::{Float16Type, Float64Type};
use arrow_array::{Array, ArrayRef, cast::AsArray, types::Float32Type};
use arrow_array::{ArrowNumericType, FixedSizeListArray, PrimitiveArray};
use arrow_schema::DataType;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;
use lance_linalg::distance::{Dot, L2, Normalize};
use rayon::prelude::*;

use super::ProductQuantizer;
use super::utils::{divide_to_subvectors, extract_subvector};
use super::validate_supplied_codebook;
use crate::vector::kmeans::{KMeansParams, train_kmeans};

/// Training rows per code below which L2 codebooks train with Lloyd instead
/// of e-means.
const EMEANS_MIN_ROWS_PER_CODE: usize = 16;

/// Admission and memory discovery must finish before entering the CPU pool.
pub(super) struct PQTrainingContext {
    is_memory_constrained: bool,
}

impl PQTrainingContext {
    pub(super) fn new() -> Result<Self> {
        let _span = tracing::info_span!("prepare PQ training").entered();
        crate::resources::admission::check_unscoped_index_build("PQ training")?;
        Ok(Self {
            is_memory_constrained: lance_core::memory::constrained_cgroup_limit_bytes(
                lance_core::memory::cgroup_memory_limit_bytes(),
            )
            .is_some(),
        })
    }
}

/// Parameters for building product quantizer.
#[derive(Debug, Clone)]
pub struct PQBuildParams {
    /// Number of sub-vectors to build PQ code
    pub num_sub_vectors: usize,

    /// The number of bits to present one PQ centroid.
    pub num_bits: usize,

    /// The max number of iterations for kmeans training. Only Lloyd uses it;
    /// e-means ignores it, see [`Self::kmeans_algorithm`].
    pub max_iters: usize,

    /// Run kmeans `REDOS` times and take the best result. Only Lloyd uses it;
    /// e-means ignores it. Default to 1.
    pub kmeans_redos: usize,

    /// The clustering that trains each sub-vector codebook. Defaults to
    /// [`KMeansAlgorithm::Lloyd`], bounded by [`Self::max_iters`] with
    /// [`Self::kmeans_redos`] restarts.
    ///
    /// [`KMeansAlgorithm::EMeans`] must be selected explicitly and supports
    /// only the L2 and cosine metrics. An index build with another metric
    /// rejects it, although that build trains PQ with L2. It trains for
    /// [`EMeansParams::epochs`] and ignores [`Self::max_iters`] and
    /// [`Self::kmeans_redos`]. Each sub-vector is seeded from
    /// [`EMeansParams::seed`] (0 when unset) plus its index, so a rebuild
    /// trains the same codebook. A supplied [`Self::codebook`] is refined with
    /// Lloyd, and samples with fewer than 16 rows per code train with Lloyd,
    /// which keeps every distinct row of a small sample as an exact code.
    pub kmeans_algorithm: KMeansAlgorithm,

    /// User provided codebook.
    pub codebook: Option<ArrayRef>,

    /// Sample rate to train PQ codebook.
    pub sample_rate: usize,
}

impl From<&PQBuildParams> for crate::pb::vector_index_details::ProductQuantization {
    fn from(params: &PQBuildParams) -> Self {
        Self {
            num_bits: params.num_bits as u32,
            num_sub_vectors: params.num_sub_vectors as u32,
        }
    }
}

impl Default for PQBuildParams {
    fn default() -> Self {
        Self {
            num_sub_vectors: 16,
            num_bits: 8,
            max_iters: 50,
            kmeans_redos: 1,
            kmeans_algorithm: KMeansAlgorithm::Lloyd,
            codebook: None,
            sample_rate: 256,
        }
    }
}

impl QuantizerBuildParams for PQBuildParams {
    fn sample_size(&self) -> usize {
        self.training_sample_size()
            .expect("PQ training sample size must fit in usize")
    }

    fn try_sample_size(&self) -> Result<usize> {
        self.training_sample_size()
    }

    fn use_residual(distance_type: DistanceType) -> bool {
        matches!(distance_type, DistanceType::L2 | DistanceType::Cosine)
    }

    fn is_precomputed(&self) -> bool {
        self.codebook.is_some()
    }
}

impl PQBuildParams {
    pub fn new(num_sub_vectors: usize, num_bits: usize) -> Self {
        Self {
            num_sub_vectors,
            num_bits,
            ..Default::default()
        }
    }

    pub fn with_codebook(num_sub_vectors: usize, num_bits: usize, codebook: ArrayRef) -> Self {
        Self {
            num_sub_vectors,
            num_bits,
            codebook: Some(codebook),
            ..Default::default()
        }
    }

    /// Validate PQ k-means training parameters used by the default Lloyd trainer.
    pub fn validate_kmeans_params(&self) -> Result<()> {
        if self.max_iters == 0 || self.max_iters > u32::MAX as usize {
            return Err(Error::invalid_input(format!(
                "PQ max_iters must be in 1..={}, got {}",
                u32::MAX,
                self.max_iters
            )));
        }
        if self.kmeans_redos == 0 {
            return Err(Error::invalid_input(
                "PQ kmeans_redos must be greater than 0, got 0".to_string(),
            ));
        }
        Ok(())
    }

    /// Validate PQ training parameters used when training a codebook from sampled rows.
    pub fn validate_training_params(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(Error::invalid_input(
                "PQ sample_rate must be greater than zero",
            ));
        }
        self.try_sample_size()?;
        if matches!(self.kmeans_algorithm, KMeansAlgorithm::Lloyd) {
            self.validate_kmeans_params()?;
        }
        Ok(())
    }

    /// Validate PQ build parameters against the target vector column dimension.
    pub fn validate_for_index(&self, dimension: usize) -> Result<()> {
        if self.codebook.is_none() {
            self.validate_training_params()?;
        }
        if !matches!(self.num_bits, 4 | 8) {
            return Err(Error::invalid_input(format!(
                "ProductQuantization: num_bits {} not supported, expected 4 or 8",
                self.num_bits
            )));
        }
        if self.num_sub_vectors == 0 {
            return Err(Error::invalid_input(
                "num_sub_vectors must be positive, got 0".to_string(),
            ));
        }
        if !dimension.is_multiple_of(self.num_sub_vectors) {
            return Err(Error::invalid_input(format!(
                "num_sub_vectors must divide vector dimension {dimension}, but got {}",
                self.num_sub_vectors
            )));
        }
        if self.num_bits == 4 && !self.num_sub_vectors.is_multiple_of(2) {
            return Err(Error::invalid_input(format!(
                "PQ: num_sub_vectors must be divisible by 2 for num_bits=4, but got {}",
                self.num_sub_vectors
            )));
        }
        if let Some(codebook) = self.codebook.as_ref() {
            let codebook_len = if let Some(fsl) = codebook.as_fixed_size_list_opt() {
                fsl.values().len()
            } else {
                codebook.len()
            };
            validate_supplied_codebook(
                codebook_len,
                dimension,
                self.num_sub_vectors,
                self.num_bits,
            )?;
        }
        Ok(())
    }

    fn num_centroids(&self) -> Result<usize> {
        u32::try_from(self.num_bits)
            .ok()
            .and_then(|num_bits| 1_usize.checked_shl(num_bits))
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "PQ centroid count overflows: num_bits={}, usize_bits={}",
                    self.num_bits,
                    usize::BITS
                ))
            })
    }

    fn training_sample_size(&self) -> Result<usize> {
        let num_centroids = self.num_centroids()?;
        self.sample_rate.checked_mul(num_centroids).ok_or_else(|| {
            Error::invalid_input(format!(
                "PQ training sample size overflows: sample_rate={}, num_centroids={num_centroids}",
                self.sample_rate
            ))
        })
    }

    fn build_from_fsl<T: ArrowNumericType>(
        &self,
        data: &FixedSizeListArray,
        distance_type: DistanceType,
        context: &PQTrainingContext,
    ) -> Result<ProductQuantizer>
    where
        T::Native: Dot + L2 + Normalize,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        assert_ne!(
            distance_type,
            DistanceType::Cosine,
            "PQ code does not support cosine"
        );

        let num_centroids = self.num_centroids()?;
        self.kmeans_algorithm.validate_metric(distance_type, "PQ")?;
        let emeans_params = match &self.kmeans_algorithm {
            KMeansAlgorithm::Lloyd => None,
            KMeansAlgorithm::EMeans(params) => Some(params),
        };
        let max_training_rows = self.try_sample_size()?;
        let training_rows = data.len().min(max_training_rows);
        let dimension = data.value_length() as usize;
        if self.num_sub_vectors == 0 {
            return Err(Error::invalid_input(
                "num_sub_vectors must be positive, got 0".to_string(),
            ));
        }
        if !dimension.is_multiple_of(self.num_sub_vectors) {
            return Err(Error::invalid_input(format!(
                "num_sub_vectors must divide vector dimension {}, but got {}",
                dimension, self.num_sub_vectors
            )));
        }
        let sub_vector_dimension = dimension / self.num_sub_vectors;

        let train_subvector = |sub_vec_idx: usize, sub_vec: PrimitiveArray<T>| {
            // Samples too small for mini-batches train with Lloyd: there
            // it is cheap, and with few rows per code it keeps every
            // distinct row as an exact code.
            if let Some(emeans_params) = emeans_params.filter(|_| {
                self.codebook.is_none() && training_rows >= EMEANS_MIN_ROWS_PER_CODE * num_centroids
            }) {
                let sub_vec =
                    FixedSizeListArray::try_new_from_values(sub_vec, sub_vector_dimension as i32)?;
                let params = EMeansParams {
                    seed: Some(
                        emeans_params
                            .seed
                            .unwrap_or(0)
                            .wrapping_add(sub_vec_idx as u64),
                    ),
                    ..emeans_params.clone()
                };
                return train_emeans(&sub_vec, num_centroids, &params)
                    .map(|kmeans| kmeans.centroids);
            }
            let params = KMeansParams::new(
                self.codebook.as_ref().map(|cb| {
                    let sub_vec_centroids = FixedSizeListArray::try_new_from_values(
                        cb.as_fixed_size_list().values().as_primitive::<T>().slice(
                            sub_vec_idx * num_centroids * sub_vector_dimension,
                            num_centroids * sub_vector_dimension,
                        ),
                        sub_vector_dimension as i32,
                    )
                    .unwrap();
                    Arc::new(sub_vec_centroids)
                }),
                self.max_iters as u32,
                self.kmeans_redos,
                distance_type,
            );
            train_kmeans::<T>(
                &sub_vec,
                params,
                sub_vector_dimension,
                num_centroids,
                self.sample_rate,
            )
            .map(|kmeans| kmeans.centroids)
        };

        // Under constrained cgroups (< 2 GiB), extract and train one sub-vector
        // at a time so we never hold a second full-width copy of `data` or run
        // `num_sub_vectors` k-means scratch buffers simultaneously; inner k-means
        // still parallelizes across Rayon workers.
        let d = if context.is_memory_constrained {
            (0..self.num_sub_vectors)
                .map(|sub_vec_idx| {
                    let sub_vec = extract_subvector::<T>(
                        data,
                        self.num_sub_vectors,
                        sub_vec_idx,
                        training_rows,
                    )?;
                    train_subvector(sub_vec_idx, sub_vec)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let sub_vectors = divide_to_subvectors::<T>(data, self.num_sub_vectors, training_rows)?;
            // One independent k-means per sub-vector, run side by side.
            sub_vectors
                .into_par_iter()
                .enumerate()
                .map(|(sub_vec_idx, sub_vec)| train_subvector(sub_vec_idx, sub_vec))
                .collect::<Result<Vec<_>>>()?
        };
        let mut codebook_builder = PrimitiveBuilder::<T>::with_capacity(num_centroids * dimension);
        for centroid in d.iter() {
            let c = centroid
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .expect("failed to downcast to PrimitiveArray");
            codebook_builder.append_slice(c.values());
        }

        let pd_centroids = codebook_builder.finish();

        Ok(ProductQuantizer::new(
            self.num_sub_vectors,
            self.num_bits as u32,
            dimension,
            FixedSizeListArray::try_new_from_values(pd_centroids, dimension as i32)?,
            distance_type,
        ))
    }

    /// f16 k-means is scalar and accumulates in half precision: train on a
    /// widened copy of the training rows and store the codebook narrowed back.
    fn build_from_f16(
        &self,
        fsl: &FixedSizeListArray,
        distance_type: DistanceType,
        context: &PQTrainingContext,
    ) -> Result<ProductQuantizer> {
        let f32_list = DataType::FixedSizeList(
            Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
            fsl.value_length(),
        );
        let params = Self {
            codebook: self
                .codebook
                .as_ref()
                .map(|codebook| cast(codebook, &f32_list))
                .transpose()?,
            ..self.clone()
        };
        // The same leading rows `build_from_fsl` trains on (see
        // `divide_to_subvectors`), so only the rows that are used get widened.
        let training_rows = fsl.len().min(self.try_sample_size()?);
        let training = cast(&fsl.slice(0, training_rows), &f32_list)?;
        let pq = params.build_from_fsl::<Float32Type>(
            training.as_fixed_size_list(),
            distance_type,
            context,
        )?;
        let codebook = cast(pq.codebook.values(), &DataType::Float16)?;
        let codebook = FixedSizeListArray::try_new_from_values(
            codebook.as_primitive::<Float16Type>().clone(),
            pq.codebook.value_length(),
        )?;
        Ok(ProductQuantizer::new(
            pq.num_sub_vectors,
            pq.num_bits,
            pq.dimension,
            codebook,
            pq.distance_type,
        ))
    }

    /// Build a [ProductQuantizer] from the given data.
    ///
    /// Each sub-vector codebook is trained with [`Self::kmeans_algorithm`].
    ///
    /// If the [`DistanceType`] is [`DistanceType::Cosine`], the input data will be normalized.
    ///
    /// Returns [`Error::NotSupported`] under a process-wide index build policy.
    /// A supplied codebook seeds training and is subject to the same admission check.
    pub fn build(&self, data: &dyn Array, distance_type: DistanceType) -> Result<ProductQuantizer> {
        self.build_prepared(data, distance_type, PQTrainingContext::new()?)
    }

    pub(super) fn build_prepared(
        &self,
        data: &dyn Array,
        distance_type: DistanceType,
        context: PQTrainingContext,
    ) -> Result<ProductQuantizer> {
        assert_eq!(data.null_count(), 0);
        let fsl = data.as_fixed_size_list_opt().ok_or(Error::index(format!(
            "PQ builder: input is not a FixedSizeList: {}",
            data.data_type()
        )))?;

        if let Some(codebook) = self.codebook.as_ref() {
            // build_from_fsl slices this buffer with offsets derived from the
            // column dimension, so a size that disagrees with the column reads
            // the sub-vector boundaries at the wrong offsets or slices out of
            // bounds.
            let codebook = codebook.as_fixed_size_list_opt().ok_or_else(|| {
                Error::invalid_input(format!(
                    "PQ builder: codebook is not a FixedSizeList: {}",
                    codebook.data_type()
                ))
            })?;
            validate_supplied_codebook(
                codebook.values().len(),
                fsl.value_length() as usize,
                self.num_sub_vectors,
                self.num_bits,
            )?;
        }

        let num_centroids = self.num_centroids()?;
        if data.len() < num_centroids {
            return Err(Error::unprocessable(format!(
                "Not enough rows to train PQ. Requires {num_centroids} rows but only {} available",
                data.len()
            )));
        }

        // TODO: support bf16 later.
        match fsl.value_type() {
            DataType::Float16 => self.build_from_f16(fsl, distance_type, &context),
            DataType::Float32 => self.build_from_fsl::<Float32Type>(fsl, distance_type, &context),
            DataType::Float64 => self.build_from_fsl::<Float64Type>(fsl, distance_type, &context),
            _ => Err(Error::index(format!(
                "PQ builder: unsupported data type: {}",
                fsl.value_type()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float32Array;
    use lance_linalg::distance::l2::l2;
    use rand::prelude::*;

    #[rstest::rstest]
    #[case::parallel(false)]
    #[case::memory_constrained(true)]
    fn test_build_samples_before_materializing_subvectors(#[case] is_memory_constrained: bool) {
        const N: usize = 4096;
        const DIM: usize = 8;
        const NUM_SUB_VECTORS: usize = 2;
        const NUM_BITS: usize = 2;
        const K: usize = 1 << NUM_BITS;
        const SUB_DIM: usize = DIM / NUM_SUB_VECTORS;

        // The 256 * K sample cap is smaller than N. Initial centroids make
        // training deterministic so the optimized and reference paths can be
        // compared exactly.
        let values = Float32Array::from_iter((0..N).flat_map(|row| {
            let cluster = row % K;
            (0..DIM).map(move |col| (cluster * 1000 + col) as f32 + row as f32 * 1e-4)
        }));
        let fsl = FixedSizeListArray::try_new_from_values(values.clone(), DIM as i32).unwrap();

        let init_values: Vec<f32> = (0..NUM_SUB_VECTORS * K)
            .flat_map(|i| (0..SUB_DIM).map(move |col| (i % K * 1000 + col) as f32))
            .collect();
        let init_codebook: ArrayRef = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(init_values.clone()),
                DIM as i32,
            )
            .unwrap(),
        );

        let pq = PQBuildParams::with_codebook(NUM_SUB_VECTORS, NUM_BITS, init_codebook)
            .build_prepared(
                &fsl,
                DistanceType::L2,
                PQTrainingContext {
                    is_memory_constrained,
                },
            )
            .unwrap();

        let mut expected = Vec::with_capacity(K * DIM);
        for sub_idx in 0..NUM_SUB_VECTORS {
            let mut sub_values = Vec::with_capacity(N * SUB_DIM);
            for row in values.values().chunks(DIM) {
                sub_values.extend_from_slice(&row[sub_idx * SUB_DIM..(sub_idx + 1) * SUB_DIM]);
            }
            let sub_init = FixedSizeListArray::try_new_from_values(
                Float32Array::from(
                    init_values[sub_idx * K * SUB_DIM..(sub_idx + 1) * K * SUB_DIM].to_vec(),
                ),
                SUB_DIM as i32,
            )
            .unwrap();
            let params = KMeansParams::new(Some(Arc::new(sub_init)), 50, 1, DistanceType::L2);
            let kmeans = train_kmeans::<Float32Type>(
                &Float32Array::from(sub_values),
                params,
                SUB_DIM,
                K,
                256,
            )
            .unwrap();
            expected.extend_from_slice(kmeans.centroids.as_primitive::<Float32Type>().values());
        }

        assert_eq!(
            pq.codebook.values().as_primitive::<Float32Type>().values(),
            expected.as_slice()
        );
    }

    /// L2 codebooks trained from scratch with e-means quantize about as well
    /// as the default Lloyd training. This checks the PQ wiring; the training
    /// quality itself is tested in `emeans`, so a small codebook suffices.
    #[rstest::rstest]
    #[case::few_rows_per_code(256)]
    #[case::many_rows_per_code(1_024)]
    fn test_build_trains_l2_codebook_with_emeans_close_to_lloyd(#[case] num_rows: usize) {
        const DIM: usize = 32;
        const NUM_SUB_VECTORS: usize = 4;
        const NUM_BITS: usize = 4;
        const K: usize = 1 << NUM_BITS;
        const SUB_DIM: usize = DIM / NUM_SUB_VECTORS;

        let mut rng = SmallRng::seed_from_u64(7);
        let centers: Vec<f32> = (0..64 * DIM)
            .map(|_| rng.random_range(-10.0..10.0))
            .collect();
        let values = Float32Array::from_iter((0..num_rows).flat_map(|row| {
            let center = &centers[(row % 64) * DIM..][..DIM];
            center
                .iter()
                .map(|c| c + rng.random_range(-1.0..1.0))
                .collect::<Vec<_>>()
        }));
        let fsl = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();

        let distortion = |codebook: &[f32]| -> f64 {
            fsl.values()
                .as_primitive::<Float32Type>()
                .values()
                .as_chunks::<DIM>()
                .0
                .iter()
                .map(|row| {
                    (0..NUM_SUB_VECTORS)
                        .map(|s| {
                            let sub = &row[s * SUB_DIM..][..SUB_DIM];
                            codebook[s * K * SUB_DIM..][..K * SUB_DIM]
                                .as_chunks::<SUB_DIM>()
                                .0
                                .iter()
                                .map(|c| l2(sub, c) as f64)
                                .fold(f64::INFINITY, f64::min)
                        })
                        .sum::<f64>()
                })
                .sum()
        };

        let emeans = PQBuildParams {
            kmeans_algorithm: KMeansAlgorithm::EMeans(EMeansParams::default()),
            ..PQBuildParams::new(NUM_SUB_VECTORS, NUM_BITS)
        }
        .build(&fsl, DistanceType::L2)
        .unwrap();
        // The default Lloyd training: 50 iterations per sub-vector from a
        // random start.
        let lloyd: Vec<f32> = (0..NUM_SUB_VECTORS)
            .flat_map(|s| {
                let sub_values: Vec<f32> = fsl
                    .values()
                    .as_primitive::<Float32Type>()
                    .values()
                    .as_chunks::<DIM>()
                    .0
                    .iter()
                    .flat_map(|row| row[s * SUB_DIM..][..SUB_DIM].to_vec())
                    .collect();
                let params = KMeansParams::new(None, 50, 1, DistanceType::L2).with_seed(s as u64);
                train_kmeans::<Float32Type>(
                    &Float32Array::from(sub_values),
                    params,
                    SUB_DIM,
                    K,
                    256,
                )
                .unwrap()
                .centroids
                .as_primitive::<Float32Type>()
                .values()
                .to_vec()
            })
            .collect();

        let codebook = |pq: &ProductQuantizer| {
            pq.codebook
                .values()
                .as_primitive::<Float32Type>()
                .values()
                .to_vec()
        };
        let (emeans, lloyd) = (distortion(&codebook(&emeans)), distortion(&lloyd));
        assert!(
            emeans <= lloyd * 1.02,
            "e-means distortion {emeans} exceeds Lloyd distortion {lloyd} by more than 2%"
        );
    }

    /// An f16 column is trained on a widened copy and gets an f16 codebook back:
    /// the same values as training on the f32 copy and narrowing the result.
    #[rstest::rstest]
    #[case::parallel(false)]
    #[case::memory_constrained(true)]
    fn test_build_f16_trains_widened_and_narrows_codebook(#[case] is_memory_constrained: bool) {
        const N: usize = 1024;
        const DIM: usize = 8;
        const NUM_SUB_VECTORS: usize = 2;
        const NUM_BITS: usize = 2;
        const K: usize = 1 << NUM_BITS;
        const SUB_DIM: usize = DIM / NUM_SUB_VECTORS;

        let values = Float32Array::from_iter((0..N).flat_map(|row| {
            let cluster = row % K;
            (0..DIM).map(move |col| (cluster * 100 + col) as f32 + (row % 7) as f32 * 0.25)
        }));
        let f16_values = cast(&values, &DataType::Float16).unwrap();
        let f16_data = FixedSizeListArray::try_new_from_values(
            f16_values.as_primitive::<Float16Type>().clone(),
            DIM as i32,
        )
        .unwrap();
        let widened = cast(&f16_values, &DataType::Float32).unwrap();
        let f32_data = FixedSizeListArray::try_new_from_values(
            widened.as_primitive::<Float32Type>().clone(),
            DIM as i32,
        )
        .unwrap();

        let init_values: Vec<f32> = (0..NUM_SUB_VECTORS * K)
            .flat_map(|i| (0..SUB_DIM).map(move |col| (i % K * 100 + col) as f32))
            .collect();
        let init_f32: ArrayRef = Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(init_values), DIM as i32)
                .unwrap(),
        );
        let init_f16 = cast(
            &init_f32,
            &DataType::FixedSizeList(
                Arc::new(arrow_schema::Field::new("item", DataType::Float16, true)),
                DIM as i32,
            ),
        )
        .unwrap();

        let pq_f16 = PQBuildParams::with_codebook(NUM_SUB_VECTORS, NUM_BITS, init_f16)
            .build_prepared(
                &f16_data,
                DistanceType::L2,
                PQTrainingContext {
                    is_memory_constrained,
                },
            )
            .unwrap();
        let pq_f32 = PQBuildParams::with_codebook(NUM_SUB_VECTORS, NUM_BITS, init_f32)
            .build(&f32_data, DistanceType::L2)
            .unwrap();

        assert_eq!(pq_f16.codebook.value_type(), DataType::Float16);
        let narrowed = cast(pq_f32.codebook.values(), &DataType::Float16).unwrap();
        assert_eq!(
            pq_f16
                .codebook
                .values()
                .as_primitive::<Float16Type>()
                .values(),
            narrowed.as_primitive::<Float16Type>().values()
        );
    }

    #[test]
    fn test_try_sample_size_rejects_overflow() {
        let mut params = PQBuildParams::new(2, 2);
        params.sample_rate = usize::MAX;

        let error = params.try_sample_size().unwrap_err();
        let expected = format!(
            "PQ training sample size overflows: sample_rate={}, num_centroids=4",
            usize::MAX
        );
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(&expected), "{error}");
    }

    #[test]
    fn test_try_sample_size_rejects_centroid_count_overflow() {
        let params = PQBuildParams::new(2, usize::BITS as usize);

        let error = params.try_sample_size().unwrap_err();
        let expected = format!(
            "PQ centroid count overflows: num_bits={}, usize_bits={}",
            usize::BITS,
            usize::BITS
        );
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(&expected), "{error}");
    }

    #[test]
    fn test_build_rejects_sample_size_overflow() {
        let values = Float32Array::from_iter((0..4 * 8).map(|v| v as f32));
        let fsl = FixedSizeListArray::try_new_from_values(values, 8).unwrap();
        let mut params = PQBuildParams::new(2, 2);
        params.sample_rate = usize::MAX;

        let error = params.build(&fsl, DistanceType::L2).unwrap_err();
        let expected = format!(
            "PQ training sample size overflows: sample_rate={}, num_centroids=4",
            usize::MAX
        );
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(&expected), "{error}");
    }

    /// A sample with fewer rows per code than e-means needs trains with Lloyd,
    /// even when e-means is selected. With one row per code, Lloyd keeps every
    /// row as an exact code, so a row's PQ distance to itself stays zero.
    #[rstest::rstest]
    #[case::lloyd(KMeansAlgorithm::Lloyd)]
    #[case::emeans(KMeansAlgorithm::EMeans(EMeansParams::default()))]
    fn test_build_keeps_small_samples_exact(#[case] kmeans_algorithm: KMeansAlgorithm) {
        const DIM: usize = 32;
        const NUM_SUB_VECTORS: usize = 4;
        const SUB_DIM: usize = DIM / NUM_SUB_VECTORS;
        let mut rng = SmallRng::seed_from_u64(5);
        let values = Float32Array::from_iter((0..256 * DIM).map(|_| rng.random_range(-1.0..1.0)));
        let fsl = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();

        let pq = PQBuildParams {
            kmeans_algorithm,
            ..PQBuildParams::new(NUM_SUB_VECTORS, 8)
        }
        .build(&fsl, DistanceType::L2)
        .unwrap();
        let codebook = pq.codebook.values().as_primitive::<Float32Type>().values();
        for (row, vector) in fsl
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .as_chunks::<DIM>()
            .0
            .iter()
            .enumerate()
        {
            for s in 0..NUM_SUB_VECTORS {
                let sub = &vector[s * SUB_DIM..][..SUB_DIM];
                let nearest = codebook[s * 256 * SUB_DIM..][..256 * SUB_DIM]
                    .as_chunks::<SUB_DIM>()
                    .0
                    .iter()
                    .map(|code| l2(sub, code))
                    .fold(f32::INFINITY, f32::min);
                assert!(nearest < 1e-9, "row {row}, sub-vector {s}: {nearest}");
            }
        }
    }

    #[test]
    fn test_build_defaults_to_lloyd_and_rejects_emeans_for_dot() {
        let fsl = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter((0..256 * 8).map(|i| i as f32)),
            8,
        )
        .unwrap();
        let lloyd = PQBuildParams::new(2, 8);
        assert!(lloyd.build(&fsl, DistanceType::Dot).is_ok());
        let error = PQBuildParams {
            kmeans_algorithm: KMeansAlgorithm::EMeans(EMeansParams::default()),
            ..lloyd
        }
        .build(&fsl, DistanceType::Dot)
        .unwrap_err();
        assert!(
            error.to_string().contains(
                "PQ kmeans_algorithm e-means supports only the l2 and cosine metrics, got dot"
            ),
            "{error}"
        );
    }

    /// A supplied codebook is sliced with offsets derived from the column, so a
    /// size that disagrees with the column used to pass through here: oversized
    /// read the sub-vector boundaries at the wrong offsets and trained a garbage
    /// quantizer, undersized sliced out of bounds and panicked.
    #[test]
    fn test_build_rejects_mismatched_codebook() {
        const DIM: usize = 8;
        const NUM_SUB_VECTORS: usize = 2;
        const NUM_BITS: usize = 2;
        const K: usize = 1 << NUM_BITS;

        let values = Float32Array::from_iter((0..64 * DIM).map(|v| v as f32));
        let fsl = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();
        let codebook = |num_centroids: usize| -> ArrayRef {
            let values = Float32Array::from_iter((0..num_centroids * DIM).map(|v| v as f32));
            Arc::new(FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap())
        };

        PQBuildParams::with_codebook(NUM_SUB_VECTORS, NUM_BITS, codebook(K))
            .build(&fsl, DistanceType::L2)
            .expect("a codebook sized for the column must still be accepted");

        for supplied in [K * 2, K / 2] {
            let error = PQBuildParams::with_codebook(NUM_SUB_VECTORS, NUM_BITS, codebook(supplied))
                .build(&fsl, DistanceType::L2)
                .unwrap_err();
            assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error.to_string().contains(&(supplied * DIM).to_string())
                    && error.to_string().contains(&(K * DIM).to_string()),
                "the error must give the supplied and the required size: {error}"
            );
        }
    }

    #[test]
    fn test_pq_build_rejects_zero_sub_vectors() {
        let fsl = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter((0..32 * 8).map(|i| i as f32)),
            8,
        )
        .unwrap();
        let error = PQBuildParams::new(0, 4)
            .build(&fsl, DistanceType::L2)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    }
}
