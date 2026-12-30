// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Product Quantization
//!

use std::sync::Arc;

use arrow::datatypes::{self, ArrowPrimitiveType};
use arrow_array::{Array, FixedSizeListArray, UInt8Array, cast::AsArray};
use arrow_array::{ArrayRef, Float32Array, PrimitiveArray};
use arrow_schema::{DataType, Field};
use distance::build_distance_table_dot;
use lance_arrow::*;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result, assume_eq};
use lance_linalg::distance::{DistanceType, Dot, L2, dot::DotPrepared, l2::L2Prepared};
use num_traits::{Float, ToPrimitive};
use prost::Message;
use storage::{PQ_METADATA_KEY, ProductQuantizationMetadata, ProductQuantizationStorage};
use tracing::instrument;

pub mod builder;
pub mod distance;
pub(crate) mod pairwise;
mod scan;
pub mod storage;
pub mod transform;
pub(crate) mod utils;

use self::distance::{
    build_distance_table_l2, build_distance_table_l2_prepared, compute_pq_distance,
    prepare_dot_targets, prepare_l2_targets,
};
pub use self::utils::num_centroids;
use super::quantizer::{
    Quantization, QuantizationMetadata, QuantizationType, Quantizer, QuantizerBuildParams,
};
use super::{PQ_CODE_COLUMN, pb};
use crate::vector::kmeans::compute_partition;
pub use builder::PQBuildParams;
use utils::get_sub_vector_centroids;

#[derive(Debug, Clone)]
pub struct ProductQuantizer {
    pub num_sub_vectors: usize,
    pub num_bits: u32,
    pub dimension: usize,
    pub codebook: FixedSizeListArray,
    pub distance_type: DistanceType,
    /// Pre-transposed L2 targets per sub-vector for fast L2 batch computation.
    /// Populated for f32 and f16 codebooks with 4- or 8-bit codes (Cosine is
    /// converted to L2 before construction). Wrapped in Arc so the index and
    /// its cached partitions share one copy.
    l2_targets: Option<Arc<Vec<L2Prepared>>>,
    /// Pre-transposed targets for fast f32 PQ8 Dot computation. Wrapped in Arc
    /// so the index and its cached partitions share one copy.
    dot_targets: Option<Arc<Vec<DotPrepared>>>,
}

impl DeepSizeOf for ProductQuantizer {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        (&self.codebook as &dyn Array).deep_size_of_children(context)
            + self.num_sub_vectors.deep_size_of_children(context)
            + self.num_bits.deep_size_of_children(context)
            + self.dimension.deep_size_of_children(context)
            + self.distance_type.deep_size_of_children(context)
            // Arc accounting de-duplicates targets shared by loaded partitions.
            + self.l2_targets.deep_size_of_children(context)
            + self.dot_targets.deep_size_of_children(context)
    }
}

impl ProductQuantizer {
    /// Build per-sub-vector L2Prepared from an f32/f16 codebook.
    fn prepare_l2_targets_from_codebook(
        codebook: &FixedSizeListArray,
        num_sub_vectors: usize,
        num_bits: u32,
        dimension: usize,
    ) -> Option<Vec<L2Prepared>> {
        let widened: Vec<f32>;
        let values: &[f32] = match codebook.value_type() {
            DataType::Float32 => codebook
                .values()
                .as_primitive::<datatypes::Float32Type>()
                .values(),
            DataType::Float16 => {
                widened = codebook
                    .values()
                    .as_primitive::<datatypes::Float16Type>()
                    .values()
                    .iter()
                    .map(|&v| half::f16::to_f32(v))
                    .collect();
                &widened
            }
            _ => return None,
        };
        Some(prepare_l2_targets(
            values,
            num_bits,
            num_sub_vectors,
            dimension,
        ))
    }

    /// Build per-sub-vector L2Prepared from the codebook if applicable.
    fn build_l2_targets(
        codebook: &FixedSizeListArray,
        distance_type: DistanceType,
        num_sub_vectors: usize,
        num_bits: u32,
        dimension: usize,
    ) -> Option<Arc<Vec<L2Prepared>>> {
        if distance_type != DistanceType::L2 {
            return None;
        }
        Self::prepare_l2_targets_from_codebook(codebook, num_sub_vectors, num_bits, dimension)
            .map(Arc::new)
    }

    /// Build f32 PQ8 Dot targets that can be shared across partition searches.
    fn build_dot_targets(
        codebook: &FixedSizeListArray,
        num_bits: u32,
        distance_type: DistanceType,
        num_sub_vectors: usize,
        dimension: usize,
    ) -> Option<Arc<Vec<DotPrepared>>> {
        if codebook.value_type() != DataType::Float32
            || num_bits != 8
            || distance_type != DistanceType::Dot
        {
            return None;
        }
        Some(Arc::new(prepare_dot_targets(
            codebook
                .values()
                .as_primitive::<datatypes::Float32Type>()
                .values(),
            num_bits,
            num_sub_vectors,
            dimension,
        )))
    }

    pub fn new(
        num_sub_vectors: usize,
        num_bits: u32,
        dimension: usize,
        codebook: FixedSizeListArray,
        distance_type: DistanceType,
    ) -> Self {
        let l2_targets = Self::build_l2_targets(
            &codebook,
            distance_type,
            num_sub_vectors,
            num_bits,
            dimension,
        );
        let dot_targets = Self::build_dot_targets(
            &codebook,
            num_bits,
            distance_type,
            num_sub_vectors,
            dimension,
        );
        Self {
            num_bits,
            num_sub_vectors,
            dimension,
            codebook,
            distance_type,
            l2_targets,
            dot_targets,
        }
    }

    pub fn from_proto(proto: &pb::Pq, distance_type: DistanceType) -> Result<Self> {
        let distance_type = match distance_type {
            DistanceType::Cosine => DistanceType::L2,
            _ => distance_type,
        };
        let codebook = match proto.codebook_tensor.as_ref() {
            Some(tensor) => FixedSizeListArray::try_from(tensor)?,
            None => FixedSizeListArray::try_new_from_values(
                Float32Array::from(proto.codebook.clone()),
                proto.dimension as i32,
            )?,
        };
        Ok(Self::new(
            proto.num_sub_vectors as usize,
            proto.num_bits,
            proto.dimension as usize,
            codebook,
            distance_type,
        ))
    }

    #[instrument(name = "ProductQuantizer::transform", level = "debug", skip_all)]
    fn transform<T: ArrowPrimitiveType>(&self, vectors: &dyn Array) -> Result<ArrayRef>
    where
        T::Native: Float + L2 + Dot,
    {
        match self.num_bits {
            4 => self.transform_impl::<4, T>(vectors),
            8 => self.transform_impl::<8, T>(vectors),
            _ => Err(Error::index(format!(
                "ProductQuantization: num_bits {} not supported",
                self.num_bits
            ))),
        }
    }

    /// Assign PQ codes using pre-transposed L2 targets with vector tiling to
    /// improve cache locality across sub-vector codebooks and bound f16
    /// widening scratch memory to a single tile.
    fn assign_l2_prepared_tiled<const NUM_BITS: u32, T: ArrowPrimitiveType>(
        targets: &[L2Prepared],
        flat: &[T::Native],
        num_vectors: usize,
        num_sub_vectors: usize,
        dim: usize,
    ) -> Vec<u8>
    where
        T::Native: ToPrimitive,
    {
        const VEC_TILE: usize = 256;
        let sub_dim = dim / num_sub_vectors;
        let num_centroids = 2_usize.pow(NUM_BITS);
        let bytes_per_vector = num_sub_vectors / (8 / NUM_BITS as usize);
        let mut values = vec![0u8; num_vectors * bytes_per_vector];
        let mut dist_buf = vec![0.0f32; num_centroids];
        let mut tile_f32 = if T::DATA_TYPE == DataType::Float32 {
            Vec::new()
        } else {
            vec![0.0f32; VEC_TILE.min(num_vectors) * dim]
        };
        for v_start in (0..num_vectors).step_by(VEC_TILE) {
            let v_end = (v_start + VEC_TILE).min(num_vectors);
            let tile_len = v_end - v_start;
            let raw_tile = &flat[v_start * dim..v_end * dim];
            let tile_slice: &[f32] = if T::DATA_TYPE == DataType::Float32 {
                // SAFETY: T::Native is f32 when T::DATA_TYPE is Float32.
                unsafe {
                    std::slice::from_raw_parts(raw_tile.as_ptr() as *const f32, raw_tile.len())
                }
            } else {
                let dst = &mut tile_f32[..raw_tile.len()];
                for (out_v, in_v) in dst.iter_mut().zip(raw_tile.iter()) {
                    *out_v = in_v.to_f32().unwrap_or(f32::NAN);
                }
                dst
            };
            if NUM_BITS == 4 {
                for pair_idx in 0..bytes_per_vector {
                    let s0 = pair_idx * 2;
                    let lo_target = &targets[s0];
                    let hi_target = &targets[s0 + 1];
                    let off0 = s0 * sub_dim;
                    let off1 = off0 + sub_dim;
                    for local_idx in 0..tile_len {
                        let row = &tile_slice[local_idx * dim..];
                        let lo = lo_target
                            .nearest_into(&row[off0..][..sub_dim], &mut dist_buf)
                            .unwrap_or(0) as u8;
                        let hi = hi_target
                            .nearest_into(&row[off1..][..sub_dim], &mut dist_buf)
                            .unwrap_or(0) as u8;
                        values[(v_start + local_idx) * bytes_per_vector + pair_idx] =
                            (hi << 4) | lo;
                    }
                }
            } else {
                for (sub_idx, target) in targets.iter().enumerate() {
                    let s_off = sub_idx * sub_dim;
                    for local_idx in 0..tile_len {
                        let sv = &tile_slice[local_idx * dim + s_off..][..sub_dim];
                        values[(v_start + local_idx) * bytes_per_vector + sub_idx] =
                            target.nearest_into(sv, &mut dist_buf).unwrap_or(0) as u8;
                    }
                }
            }
        }
        values
    }

    fn transform_impl<const NUM_BITS: u32, T: ArrowPrimitiveType>(
        &self,
        vectors: &dyn Array,
    ) -> Result<ArrayRef>
    where
        T::Native: Float + L2 + Dot,
    {
        let fsl = vectors
            .as_fixed_size_list_opt()
            .ok_or(Error::index(format!(
                "Expect to be a FixedSizeList<float> vector array, got: {:?} array",
                vectors.data_type()
            )))?;
        let num_sub_vectors = self.num_sub_vectors;
        let dim = self.dimension;
        if NUM_BITS == 4 && !num_sub_vectors.is_multiple_of(2) {
            return Err(Error::index(format!(
                "PQ: num_sub_vectors must be divisible by 2 for num_bits=4, but got {}",
                num_sub_vectors,
            )));
        }
        if fsl.value_length() as usize != dim {
            return Err(Error::index(format!(
                "PQ: expected vector dimension {}, got {}",
                dim,
                fsl.value_length(),
            )));
        }
        let num_sub_vectors_in_byte = if NUM_BITS == 4 {
            num_sub_vectors / 2
        } else {
            num_sub_vectors
        };

        let values = if fsl.is_empty() {
            Vec::new()
        } else {
            let codebook = self.codebook.values().as_primitive::<T>();
            let flatten_data = fsl.values().as_primitive::<T>();
            let sub_dim = dim / num_sub_vectors;
            let num_centroids = 2_usize.pow(NUM_BITS);
            let bytes_per_vector = num_sub_vectors_in_byte;
            let total_code_length = fsl.len() * bytes_per_vector;

            // Build temporary L2Prepared targets for sufficiently large f32/f16
            // batches when `self.l2_targets` is absent (Dot / manual Cosine) so we
            // get the fast SIMD path without storing duplicate targets in storage.
            let min_temp_prepare_batch = if NUM_BITS == 8 { 8 } else { 256 };
            let temp_targets = if self.l2_targets.is_none()
                && matches!(T::DATA_TYPE, DataType::Float32 | DataType::Float16)
                && fsl.len() >= min_temp_prepare_batch
            {
                Self::prepare_l2_targets_from_codebook(
                    &self.codebook,
                    num_sub_vectors,
                    NUM_BITS,
                    dim,
                )
            } else {
                None
            };
            let prepared_targets = self
                .l2_targets
                .as_deref()
                .map(Vec::as_slice)
                .or(temp_targets.as_deref());

            if let Some(targets) = prepared_targets {
                Self::assign_l2_prepared_tiled::<NUM_BITS, T>(
                    targets,
                    flatten_data.values(),
                    fsl.len(),
                    num_sub_vectors,
                    dim,
                )
            } else {
                let mut values = vec![0u8; total_code_length];
                let mut distances = vec![0.0; num_centroids];
                for (vec_idx, vector) in flatten_data.values().chunks_exact(dim).enumerate() {
                    let out = &mut values[vec_idx * bytes_per_vector..][..bytes_per_vector];
                    // Codes go to the nearest codeword by L2 for every metric, as
                    // the index build assigns them. The metric only decides how
                    // search scores the codes, so a quantizer reopened from a Dot
                    // index, as optimize does, must still encode new rows by L2.
                    if NUM_BITS == 4 {
                        for (pair_idx, pair) in vector.chunks_exact(sub_dim * 2).enumerate() {
                            let lo_centroids = get_sub_vector_centroids::<NUM_BITS, _>(
                                codebook.values(),
                                dim,
                                num_sub_vectors,
                                pair_idx * 2,
                            );
                            let hi_centroids = get_sub_vector_centroids::<NUM_BITS, _>(
                                codebook.values(),
                                dim,
                                num_sub_vectors,
                                pair_idx * 2 + 1,
                            );
                            assume_eq!(lo_centroids.len(), num_centroids * sub_dim);
                            assume_eq!(hi_centroids.len(), num_centroids * sub_dim);
                            let lo = compute_partition(
                                lo_centroids,
                                &pair[..sub_dim],
                                DistanceType::L2,
                                &mut distances,
                            )
                            .unwrap_or(0) as u8;
                            let hi = compute_partition(
                                hi_centroids,
                                &pair[sub_dim..],
                                DistanceType::L2,
                                &mut distances,
                            )
                            .unwrap_or(0) as u8;
                            out[pair_idx] = (hi << 4) | lo;
                        }
                    } else {
                        for (sub_idx, sub_vector) in vector.chunks_exact(sub_dim).enumerate() {
                            let centroids = get_sub_vector_centroids::<NUM_BITS, _>(
                                codebook.values(),
                                dim,
                                num_sub_vectors,
                                sub_idx,
                            );
                            assume_eq!(centroids.len(), num_centroids * sub_dim);
                            out[sub_idx] = compute_partition(
                                centroids,
                                sub_vector,
                                DistanceType::L2,
                                &mut distances,
                            )
                            .unwrap_or(0) as u8;
                        }
                    }
                }
                values
            }
        };

        debug_assert_eq!(values.len(), fsl.len() * num_sub_vectors_in_byte);
        Ok(Arc::new(FixedSizeListArray::try_new_from_values(
            UInt8Array::from(values),
            num_sub_vectors_in_byte as i32,
        )?))
    }

    // the code must be transposed
    pub fn compute_distances(&self, query: &dyn Array, code: &UInt8Array) -> Result<Float32Array> {
        if code.is_empty() {
            return Ok(Float32Array::from(Vec::<f32>::new()));
        }

        match self.distance_type {
            DistanceType::L2 => self.l2_distances(query, code),
            DistanceType::Cosine => {
                // it seems we implemented cosine distance at some version,
                // but from now on, we should use normalized L2 distance.
                debug_assert!(
                    false,
                    "cosine distance should be converted to normalized L2 distance"
                );
                // L2 over normalized vectors:  ||x - y|| = x^2 + y^2 - 2 * xy = 1 + 1 - 2 * xy = 2 * (1 - xy)
                // Cosine distance: 1 - |xy| / (||x|| * ||y||) = 1 - xy / (x^2 * y^2) = 1 - xy / (1 * 1) = 1 - xy
                // Therefore, Cosine = L2 / 2
                let l2_dists = self.l2_distances(query, code)?;
                Ok(l2_dists.values().iter().map(|v| *v / 2.0).collect())
            }
            DistanceType::Dot => self.dot_distances(query, code),
            _ => panic!(
                "ProductQuantization: distance type {} not supported",
                self.distance_type
            ),
        }
    }

    /// Pre-compute L2 distance from the query to all code.
    ///
    /// It returns the squared L2 distance.
    fn l2_distances(&self, key: &dyn Array, code: &UInt8Array) -> Result<Float32Array> {
        let distance_table = self.build_l2_distance_table(key)?;
        Ok(self.compute_l2_distance(&distance_table, code.values()))
    }

    /// Parameters
    /// ----------
    ///  - query: the query vector, with shape (dimension, )
    ///  - code: the PQ code in one partition.
    ///
    fn dot_distances(&self, key: &dyn Array, code: &UInt8Array) -> Result<Float32Array> {
        match key.data_type() {
            DataType::Float16 => {
                self.dot_distances_impl::<datatypes::Float16Type>(key.as_primitive(), code)
            }
            DataType::Float32 => {
                if let Some(targets) = self.dot_targets.as_deref() {
                    let query = key.as_primitive::<datatypes::Float32Type>().values();
                    let distance_table =
                        distance::build_distance_table_dot_prepared(targets, query);
                    Ok(self.compute_dot_distance(&distance_table, code))
                } else {
                    self.dot_distances_impl::<datatypes::Float32Type>(key.as_primitive(), code)
                }
            }
            DataType::Float64 => {
                self.dot_distances_impl::<datatypes::Float64Type>(key.as_primitive(), code)
            }
            _ => Err(Error::index(format!(
                "unsupported data type: {}",
                key.data_type()
            ))),
        }
    }

    fn dot_distances_impl<T: ArrowPrimitiveType>(
        &self,
        key: &PrimitiveArray<T>,
        code: &UInt8Array,
    ) -> Result<Float32Array>
    where
        T::Native: Dot,
    {
        let distance_table = build_distance_table_dot(
            self.codebook.values().as_primitive::<T>().values(),
            self.num_bits,
            self.num_sub_vectors,
            key.values(),
        );

        Ok(self.compute_dot_distance(&distance_table, code))
    }

    fn compute_dot_distance(&self, distance_table: &[f32], code: &UInt8Array) -> Float32Array {
        let mut distances = compute_pq_distance(
            distance_table,
            self.num_bits,
            self.num_sub_vectors,
            code.values(),
        );

        let diff = self.num_sub_vectors as f32 - 1.0;
        for d in &mut distances {
            *d -= diff;
        }
        distances.into()
    }

    fn build_l2_distance_table(&self, key: &dyn Array) -> Result<Vec<f32>> {
        match key.data_type() {
            DataType::Float16 => {
                Ok(self.build_l2_distance_table_impl::<datatypes::Float16Type>(key.as_primitive()))
            }
            DataType::Float32 => {
                if let Some(targets) = &self.l2_targets {
                    let query = key.as_primitive::<datatypes::Float32Type>().values();
                    Ok(build_distance_table_l2_prepared(targets, query))
                } else {
                    Ok(self
                        .build_l2_distance_table_impl::<datatypes::Float32Type>(key.as_primitive()))
                }
            }
            DataType::Float64 => {
                Ok(self.build_l2_distance_table_impl::<datatypes::Float64Type>(key.as_primitive()))
            }
            _ => Err(Error::index(format!(
                "unsupported data type: {}",
                key.data_type()
            ))),
        }
    }

    fn build_l2_distance_table_impl<T: ArrowPrimitiveType>(
        &self,
        key: &PrimitiveArray<T>,
    ) -> Vec<f32>
    where
        T::Native: L2,
    {
        build_distance_table_l2(
            self.codebook.values().as_primitive::<T>().values(),
            self.num_bits,
            self.num_sub_vectors,
            key.values(),
        )
    }

    /// Compute L2 distance from the query to all code.
    ///
    /// Type parameters
    /// ---------------
    /// - C: the tile size of code-book to run at once.
    /// - V: the tile size of PQ code to run at once.
    ///
    /// Parameters
    /// ----------
    /// - distance_table: the pre-computed L2 distance table.
    ///   It is a flatten array of [num_sub_vectors, num_centroids] f32.
    /// - code: the PQ code to be used to compute the distances.
    ///
    /// Returns
    /// -------
    ///  The squared L2 distance.
    #[inline]
    fn compute_l2_distance(&self, distance_table: &[f32], code: &[u8]) -> Float32Array {
        Float32Array::from(compute_pq_distance(
            distance_table,
            self.num_bits,
            self.num_sub_vectors,
            code,
        ))
    }

    /// Get the centroids for one sub-vector.
    ///
    /// Returns a flatten `num_centroids * sub_vector_width` f32 array.
    pub fn centroids<T: ArrowPrimitiveType>(&self, sub_vector_idx: usize) -> &[T::Native] {
        match self.num_bits {
            4 => get_sub_vector_centroids::<4, _>(
                self.codebook.values().as_primitive::<T>().values(),
                self.dimension,
                self.num_sub_vectors,
                sub_vector_idx,
            ),
            8 => get_sub_vector_centroids::<8, _>(
                self.codebook.values().as_primitive::<T>().values(),
                self.dimension,
                self.num_sub_vectors,
                sub_vector_idx,
            ),
            _ => panic!(
                "ProductQuantization: num_bits {} not supported",
                self.num_bits
            ),
        }
    }
}

/// Reject a caller-supplied codebook whose size disagrees with the column.
///
/// The codebook buffer is sliced by column-derived arithmetic downstream
/// (`get_sub_vector_centroids` computes the sub-vector width as
/// `dimension / num_sub_vectors`), so a wrong size is not a local error: an
/// oversized codebook has its sub-vector boundaries read at the wrong offsets
/// and trains a garbage index without complaining, and an undersized one slices
/// out of bounds and panics.
pub fn validate_supplied_codebook(
    codebook_len: usize,
    dimension: usize,
    num_sub_vectors: usize,
    num_bits: usize,
) -> Result<()> {
    if num_sub_vectors == 0 || dimension == 0 || !dimension.is_multiple_of(num_sub_vectors) {
        return Err(Error::invalid_input(format!(
            "PQ codebook requires a nonzero vector dimension divisible by num_sub_vectors, \
             got dimension {dimension} and num_sub_vectors {num_sub_vectors}"
        )));
    }
    let num_centroids = u32::try_from(num_bits)
        .ok()
        .filter(|num_bits| *num_bits > 0)
        .and_then(|num_bits| 1usize.checked_shl(num_bits));
    let expected = num_centroids.and_then(|num_centroids| num_centroids.checked_mul(dimension));
    let (Some(num_centroids), Some(expected)) = (num_centroids, expected) else {
        return Err(Error::invalid_input(format!(
            "PQ codebook size is not representable: num_bits {num_bits}, dimension {dimension}"
        )));
    };
    if codebook_len != expected {
        return Err(Error::invalid_input(format!(
            "PQ codebook has {codebook_len} values, but the vector column requires {expected} \
             ({num_centroids} centroids x dimension {dimension} for num_bits {num_bits})"
        )));
    }
    Ok(())
}

/// Check that a user-supplied PQ codebook has the value type of the vectors it
/// will quantize. Quantization reads both as the vector type, so a mismatch
/// would panic on the first batch instead of failing here.
pub fn validate_codebook_value_type(
    codebook_type: &DataType,
    vector_type: &DataType,
) -> Result<()> {
    // Non-float columns are quantized as f32 residuals, so only a float
    // column's own type is a contract here.
    if vector_type.is_floating() && codebook_type != vector_type {
        return Err(Error::invalid_input(format!(
            "PQ codebook value type {codebook_type} does not match the vector value type \
             {vector_type}"
        )));
    }
    Ok(())
}

impl Quantization for ProductQuantizer {
    type BuildParams = PQBuildParams;
    type Metadata = ProductQuantizationMetadata;
    type Storage = ProductQuantizationStorage;

    fn prepare_build(
        params: Arc<Self::BuildParams>,
    ) -> Result<impl FnOnce(&dyn Array, DistanceType) -> Result<Self> + Send + 'static> {
        // Supplied codebooks skip training and its admission check, as in `build`.
        let context = params
            .codebook
            .is_none()
            .then(builder::PQTrainingContext::new)
            .transpose()?;
        Ok(move |data: &dyn Array, distance_type| match context {
            Some(context) => params.build_prepared(data, distance_type, context),
            None => Self::build(data, distance_type, &params),
        })
    }

    fn build(
        data: &dyn Array,
        distance_type: DistanceType,
        params: &Self::BuildParams,
    ) -> Result<Self> {
        let Some(codebook) = params.codebook.as_ref() else {
            return params.build(data, distance_type);
        };
        assert_eq!(data.null_count(), 0);
        let fsl = data.as_fixed_size_list_opt().ok_or(Error::index(format!(
            "PQ builder: input is not a FixedSizeList: {}",
            data.data_type()
        )))?;

        let dimension = fsl.value_length() as usize;
        validate_codebook_value_type(codebook.data_type(), &fsl.value_type())?;
        validate_supplied_codebook(
            codebook.len(),
            dimension,
            params.num_sub_vectors,
            params.num_bits,
        )?;
        Ok(Self::new(
            params.num_sub_vectors,
            params.num_bits as u32,
            dimension,
            FixedSizeListArray::try_new_from_values(codebook.clone(), fsl.value_length())?,
            distance_type,
        ))
    }

    fn retrain(&mut self, data: &dyn Array) -> Result<()> {
        let params = PQBuildParams::with_codebook(
            self.num_sub_vectors,
            self.num_bits as usize,
            Arc::new(self.codebook.clone()),
        );

        let replacement = params.build(data, self.distance_type)?;
        *self = replacement;
        Ok(())
    }

    fn code_dim(&self) -> usize {
        self.num_sub_vectors
    }

    fn column(&self) -> &'static str {
        PQ_CODE_COLUMN
    }

    fn use_residual(distance_type: DistanceType) -> bool {
        PQBuildParams::use_residual(distance_type)
    }

    fn quantize(&self, vectors: &dyn Array) -> Result<ArrayRef> {
        let fsl = vectors
            .as_fixed_size_list_opt()
            .ok_or(Error::index(format!(
                "Expect to be a FixedSizeList<float> vector array, got: {:?} array",
                vectors.data_type()
            )))?;

        match fsl.value_type() {
            DataType::Float16 => self.transform::<datatypes::Float16Type>(vectors),
            DataType::Float32 => self.transform::<datatypes::Float32Type>(vectors),
            DataType::Float64 => self.transform::<datatypes::Float64Type>(vectors),
            _ => Err(Error::index(format!(
                "unsupported data type: {}",
                fsl.value_type()
            ))),
        }
    }

    fn metadata_key() -> &'static str {
        PQ_METADATA_KEY
    }

    fn quantization_type() -> QuantizationType {
        QuantizationType::Product
    }

    fn metadata(&self, args: Option<QuantizationMetadata>) -> Self::Metadata {
        let codebook_position = match &args {
            Some(args) => args.codebook_position,
            None => Some(0),
        };

        let codebook_position = codebook_position.expect("codebook position should be set");
        ProductQuantizationMetadata {
            codebook_position,
            nbits: self.num_bits,
            num_sub_vectors: self.num_sub_vectors,
            dimension: self.dimension,
            codebook: Some(self.codebook.clone()),
            codebook_tensor: Vec::new(),
            transposed: args.map(|args| args.transposed).unwrap_or_default(),
        }
    }

    fn from_metadata(metadata: &Self::Metadata, distance_type: DistanceType) -> Result<Quantizer> {
        let distance_type = match distance_type {
            DistanceType::Cosine => DistanceType::L2,
            _ => distance_type,
        };
        let codebook = match metadata.codebook.as_ref() {
            Some(fsl) => fsl.clone(),
            None => {
                let tensor = pb::Tensor::decode(metadata.codebook_tensor.as_ref())?;
                FixedSizeListArray::try_from(&tensor)?
            }
        };
        Ok(Quantizer::Product(Self::new(
            metadata.num_sub_vectors,
            metadata.nbits,
            metadata.dimension,
            codebook,
            distance_type,
        )))
    }

    fn retain_quantizer_for_partition_storage() -> bool {
        true
    }

    fn field(&self) -> Field {
        let num_bytes_per_sub_vector = self.num_sub_vectors * self.num_bits as usize / 8;
        Field::new(
            PQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                num_bytes_per_sub_vector as i32,
            ),
            true,
        )
    }
}

impl TryFrom<&ProductQuantizer> for pb::Pq {
    type Error = Error;

    fn try_from(pq: &ProductQuantizer) -> Result<Self> {
        let tensor = pb::Tensor::try_from(&pq.codebook)?;
        Ok(Self {
            num_bits: pq.num_bits,
            num_sub_vectors: pq.num_sub_vectors as u32,
            dimension: pq.dimension as u32,
            codebook: vec![],
            codebook_tensor: Some(tensor),
        })
    }
}

impl TryFrom<Quantizer> for ProductQuantizer {
    type Error = Error;
    fn try_from(value: Quantizer) -> Result<Self> {
        match value {
            Quantizer::Product(pq) => Ok(pq),
            _ => Err(Error::index("Expect to be a ProductQuantizer".to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::iter::repeat_n;

    use approx::assert_relative_eq;
    use arrow::datatypes::UInt8Type;
    use arrow_array::Float16Array;
    use half::f16;
    use lance_linalg::distance::{l2, l2_distance_batch_into};
    use lance_linalg::kernels::argmin;
    use lance_testing::datagen::generate_random_array;
    use num_traits::Zero;
    use storage::transpose;

    #[test]
    fn test_f16_pq_to_protobuf() {
        let pq = ProductQuantizer::new(
            4,
            8,
            16,
            FixedSizeListArray::try_new_from_values(
                Float16Array::from_iter_values(repeat_n(f16::zero(), 256 * 16)),
                16,
            )
            .unwrap(),
            DistanceType::L2,
        );
        let proto: pb::Pq = pb::Pq::try_from(&pq).unwrap();
        assert_eq!(proto.num_bits, 8);
        assert_eq!(proto.num_sub_vectors, 4);
        assert_eq!(proto.dimension, 16);
        assert!(proto.codebook.is_empty());
        assert!(proto.codebook_tensor.is_some());

        let tensor = proto.codebook_tensor.as_ref().unwrap();
        assert_eq!(tensor.data_type, pb::tensor::DataType::Float16 as i32);
        assert_eq!(tensor.shape, vec![256, 16]);
    }

    #[test]
    fn test_l2_distance() {
        const DIM: usize = 512;
        const TOTAL: usize = 66; // 64 + 2 to make sure reminder is handled correctly.
        let codebook = generate_random_array(256 * DIM);
        let pq = ProductQuantizer::new(
            16,
            8,
            DIM,
            FixedSizeListArray::try_new_from_values(codebook, DIM as i32).unwrap(),
            DistanceType::L2,
        );
        let pq_code = UInt8Array::from_iter_values((0..16 * TOTAL).map(|v| v as u8));
        let query = generate_random_array(DIM);

        let transposed_pq_codes = transpose(&pq_code, TOTAL, 16);
        let dists = pq.compute_distances(&query, &transposed_pq_codes).unwrap();

        let sub_vec_len = DIM / 16;
        let expected = pq_code
            .values()
            .chunks(16)
            .map(|code| {
                code.iter()
                    .enumerate()
                    .map(|(sub_idx, c)| {
                        let subvec_centroids = pq.centroids::<datatypes::Float32Type>(sub_idx);
                        let subvec =
                            &query.values()[sub_idx * sub_vec_len..(sub_idx + 1) * sub_vec_len];
                        l2(
                            subvec,
                            &subvec_centroids
                                [*c as usize * sub_vec_len..(*c as usize + 1) * sub_vec_len],
                        )
                    })
                    .sum::<f32>()
            })
            .collect::<Vec<_>>();
        dists
            .values()
            .iter()
            .zip(expected.iter())
            .for_each(|(v, e)| {
                assert_relative_eq!(*v, *e, epsilon = 1e-4);
            });
    }

    #[test]
    fn test_four_bit_pq_keeps_prepared_transform_targets() {
        const DIM: usize = 128;
        const NUM_BITS: u32 = 4;
        const NUM_SUB_VECTORS: usize = 16;
        let codebook = FixedSizeListArray::try_new_from_values(
            generate_random_array((1 << NUM_BITS) * DIM),
            DIM as i32,
        )
        .unwrap();

        let l2 = ProductQuantizer::new(
            NUM_SUB_VECTORS,
            NUM_BITS,
            DIM,
            codebook.clone(),
            DistanceType::L2,
        );
        assert_eq!(
            l2.l2_targets.as_ref().unwrap().len(),
            NUM_SUB_VECTORS,
            "PQ4 transform should keep main's prepared L2 path"
        );

        let dot =
            ProductQuantizer::new(NUM_SUB_VECTORS, NUM_BITS, DIM, codebook, DistanceType::Dot);
        assert!(dot.dot_targets.is_none());
    }

    #[test]
    fn test_distance_with_legacy_truncated_dimension() {
        const DIM: usize = 64;
        const NUM_SUB_VECTORS: usize = 14;
        const NUM_BITS: u32 = 8;
        const NUM_CENTROIDS: usize = 1 << NUM_BITS;
        const SUB_VECTOR_DIM: usize = DIM / NUM_SUB_VECTORS;
        const PERSISTED_DIM: usize = NUM_SUB_VECTORS * SUB_VECTOR_DIM;

        // Older writers silently omitted the tail when the dimension was not
        // divisible by the number of sub-vectors. Preserve searches over those
        // indexes even though current writers reject this configuration.
        let indexed_vector = (1..=DIM).map(|value| value as f32).collect::<Vec<_>>();
        let mut codebook = Vec::with_capacity(NUM_SUB_VECTORS * NUM_CENTROIDS * SUB_VECTOR_DIM);
        for sub_vector in indexed_vector[..PERSISTED_DIM]
            .as_chunks::<SUB_VECTOR_DIM>()
            .0
        {
            for _ in 0..NUM_CENTROIDS {
                codebook.extend_from_slice(sub_vector);
            }
        }
        let query = indexed_vector
            .iter()
            .enumerate()
            .map(|(idx, value)| value + if idx < PERSISTED_DIM { 1.0 } else { 1_000.0 })
            .collect::<Vec<_>>();
        let code = UInt8Array::from(vec![0; NUM_SUB_VECTORS]);

        let prepared_l2 = ProductQuantizer::new(
            NUM_SUB_VECTORS,
            NUM_BITS,
            DIM,
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(codebook.clone()),
                DIM as i32,
            )
            .unwrap(),
            DistanceType::L2,
        );
        assert!(prepared_l2.l2_targets.is_some());
        let distances = prepared_l2
            .compute_distances(&Float32Array::from(query.clone()), &code)
            .unwrap();
        assert_relative_eq!(distances.value(0), PERSISTED_DIM as f32, epsilon = 1e-4);

        let generic_l2 = ProductQuantizer::new(
            NUM_SUB_VECTORS,
            NUM_BITS,
            DIM,
            FixedSizeListArray::try_new_from_values(
                PrimitiveArray::<datatypes::Float64Type>::from(
                    codebook
                        .iter()
                        .map(|value| *value as f64)
                        .collect::<Vec<_>>(),
                ),
                DIM as i32,
            )
            .unwrap(),
            DistanceType::L2,
        );
        assert!(generic_l2.l2_targets.is_none());
        let distances = generic_l2
            .compute_distances(
                &PrimitiveArray::<datatypes::Float64Type>::from(
                    query.iter().map(|value| *value as f64).collect::<Vec<_>>(),
                ),
                &code,
            )
            .unwrap();
        assert_relative_eq!(distances.value(0), PERSISTED_DIM as f32, epsilon = 1e-4);

        let dot = ProductQuantizer::new(
            NUM_SUB_VECTORS,
            NUM_BITS,
            DIM,
            FixedSizeListArray::try_new_from_values(Float32Array::from(codebook), DIM as i32)
                .unwrap(),
            DistanceType::Dot,
        );
        assert!(dot.dot_targets.is_some());
        let expected_dot_distance = 1.0
            - indexed_vector[..PERSISTED_DIM]
                .iter()
                .zip(&query[..PERSISTED_DIM])
                .map(|(left, right)| left * right)
                .sum::<f32>();
        let distances = dot
            .compute_distances(&Float32Array::from(query), &code)
            .unwrap();
        assert_relative_eq!(distances.value(0), expected_dot_distance, epsilon = 1e-4);
    }

    #[test]
    fn test_pq_transform() {
        const DIM: usize = 16;
        const TOTAL: usize = 64;
        let codebook = generate_random_array(DIM * 256);
        let pq = ProductQuantizer::new(
            4,
            8,
            DIM,
            FixedSizeListArray::try_new_from_values(codebook, DIM as i32).unwrap(),
            DistanceType::L2,
        );

        let vectors = generate_random_array(DIM * TOTAL);
        let fsl = FixedSizeListArray::try_new_from_values(vectors.clone(), DIM as i32).unwrap();
        let pq_code = pq.quantize(&fsl).unwrap();

        let mut expected = Vec::with_capacity(TOTAL * 4);
        vectors
            .values()
            .as_chunks::<DIM>()
            .0
            .iter()
            .for_each(|vec| {
                vec.as_chunks::<{ DIM / 4 }>()
                    .0
                    .iter()
                    .enumerate()
                    .for_each(|(sub_idx, sub_vec)| {
                        let centroids = pq.centroids::<datatypes::Float32Type>(sub_idx);
                        let mut dists = vec![0.0; centroids.len() / (DIM / 4)];
                        l2_distance_batch_into(sub_vec, centroids, DIM / 4, &mut dists);
                        let code = argmin(dists.iter().copied()).unwrap() as u8;
                        expected.push(code);
                    });
            });

        assert_eq!(pq_code.len(), TOTAL);
        assert_eq!(
            &expected,
            pq_code
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values()
        );
    }

    #[test]
    fn test_quantize_dot_assigns_nearest_codeword() {
        // A Dot index is built with codes from an L2 quantizer, and optimize
        // reopens it with the Dot metric to encode new rows. Both must pick
        // the same codes, or rows encoded later score against other codewords.
        const DIM: usize = 16;
        const TOTAL: usize = 64;
        for num_bits in [4u32, 8] {
            let codebook = generate_random_array(DIM * 2usize.pow(num_bits));
            let vectors = generate_random_array(DIM * TOTAL);
            let fsl = |values: &Float32Array| {
                FixedSizeListArray::try_new_from_values(values.clone(), DIM as i32).unwrap()
            };
            let codes = |distance_type| {
                let pq = ProductQuantizer::new(4, num_bits, DIM, fsl(&codebook), distance_type);
                pq.quantize(&fsl(&vectors)).unwrap()
            };
            assert_eq!(
                codes(DistanceType::Dot).as_ref(),
                codes(DistanceType::L2).as_ref(),
                "{num_bits}-bit Dot codes differ from the nearest codewords"
            );
        }
    }

    /// f16 vectors are encoded through the widened fast path and must get the
    /// codes of the same values encoded as f32 against the same (widened) codebook.
    #[test]
    fn test_quantize_f16_matches_widened_f32() {
        const DIM: usize = 16;
        const TOTAL: usize = 64;
        let codebook_f16 =
            arrow::compute::cast(&generate_random_array(DIM * 256), &DataType::Float16).unwrap();
        let codebook_f32 = arrow::compute::cast(&codebook_f16, &DataType::Float32).unwrap();
        let vectors_f16 =
            arrow::compute::cast(&generate_random_array(DIM * TOTAL), &DataType::Float16).unwrap();
        let vectors_f32 = arrow::compute::cast(&vectors_f16, &DataType::Float32).unwrap();
        let fsl = |values: &ArrayRef| {
            FixedSizeListArray::try_new_from_values(values.clone(), DIM as i32).unwrap()
        };

        let pq_f16 = ProductQuantizer::new(4, 8, DIM, fsl(&codebook_f16), DistanceType::L2);
        let pq_f32 = ProductQuantizer::new(4, 8, DIM, fsl(&codebook_f32), DistanceType::L2);
        assert!(
            pq_f16.l2_targets.is_some(),
            "an f16 codebook must get widened L2 targets"
        );

        let codes_f16 = pq_f16.quantize(&fsl(&vectors_f16)).unwrap();
        let codes_f32 = pq_f32.quantize(&fsl(&vectors_f32)).unwrap();
        assert_eq!(codes_f16.len(), TOTAL);
        assert_eq!(
            codes_f16
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values(),
            codes_f32
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>()
                .values()
        );
    }

    #[test]
    fn test_build_rejects_codebook_value_type_mismatch() {
        use arrow_array::Float16Array;
        const DIM: usize = 8;

        // An f16 column with an f32 flat codebook: the length check passes
        // and the quantizer builds, but every later `as_primitive::<T>` panics
        // (or trains on garbage), so the mismatch must be rejected at the boundary.
        let values = Float16Array::from_iter((0..64 * DIM).map(|v| half::f16::from_f32(v as f32)));
        let fsl = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();
        let codebook =
            Arc::new(Float32Array::from_iter((0..256 * DIM).map(|v| v as f32))) as ArrayRef;

        let params = PQBuildParams::with_codebook(8, 8, codebook);
        let error =
            <ProductQuantizer as Quantization>::build(&fsl, DistanceType::L2, &params).unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("codebook"),
            "the error must name the codebook: {error}"
        );
    }

    /// A caller-supplied codebook is sliced by column-derived arithmetic, so a
    /// size that disagrees with the column has to be rejected here: oversized
    /// would read the sub-vector boundaries at the wrong offsets and train a
    /// garbage index, undersized would slice out of bounds and panic.
    #[test]
    fn test_validate_supplied_codebook() {
        const DIM: usize = 128;
        const NUM_SUB_VECTORS: usize = 8;
        let expected = 256 * DIM;

        validate_supplied_codebook(expected, DIM, NUM_SUB_VECTORS, 8).unwrap();
        validate_supplied_codebook(16 * DIM, DIM, NUM_SUB_VECTORS, 4).unwrap();

        let error = validate_supplied_codebook(expected * 2, DIM, NUM_SUB_VECTORS, 8).unwrap_err();
        assert!(
            matches!(error, Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains(&(expected * 2).to_string())
                && message.contains(&expected.to_string()),
            "the error must give both the supplied and the required size: {message}"
        );

        let error = validate_supplied_codebook(expected / 2, DIM, NUM_SUB_VECTORS, 8).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));

        let error = validate_supplied_codebook(expected, DIM, 5, 8).unwrap_err();
        assert!(
            error.to_string().contains("divisible by num_sub_vectors"),
            "a dimension that does not divide by num_sub_vectors must say so: {error}"
        );

        let error = validate_supplied_codebook(DIM, DIM, NUM_SUB_VECTORS, 0).unwrap_err();
        assert!(
            error.to_string().contains("not representable"),
            "num_bits 0 must be rejected rather than accepting one centroid: {error}"
        );

        let error = validate_supplied_codebook(expected, DIM, NUM_SUB_VECTORS, 1024).unwrap_err();
        assert!(
            error.to_string().contains("not representable"),
            "an absurd num_bits must be reported rather than wrapping: {error}"
        );
    }

    #[test]
    fn test_quantize_deterministic_fastpath_thresholds_and_f64() {
        use arrow_array::Float64Array;

        const DIM: usize = 8;
        const NUM_SUB_VECTORS: usize = 2;
        const SUB_DIM: usize = DIM / NUM_SUB_VECTORS;
        // Distinct well-separated codewords per sub-vector so expected codes are
        // analytically fixed across SIMD tiers and asymmetric for PQ4 nibble order.
        const TARGET_PAIR: [(u8, u8); 2] = [(1, 2), (3, 1)]; // PQ4 bytes: 0x21, 0x13

        for num_bits in [4u32, 8] {
            let num_centroids = 2usize.pow(num_bits);
            let mut cb = vec![100.0f32; NUM_SUB_VECTORS * num_centroids * SUB_DIM];
            for s in 0..NUM_SUB_VECTORS {
                let base = s * num_centroids * SUB_DIM;
                for c in 0..num_centroids {
                    cb[base + c * SUB_DIM] = (c as f32) * 10.0;
                    cb[base + c * SUB_DIM + 1..base + (c + 1) * SUB_DIM].fill(0.0);
                }
            }
            let cb_f32 = Arc::new(Float32Array::from(cb)) as ArrayRef;
            let cb_f16 = arrow::compute::cast(&cb_f32, &DataType::Float16).unwrap();

            let total_vecs = 270usize;
            let mut vecs = Vec::with_capacity(total_vecs * DIM);
            for i in 0..total_vecs {
                let (c0, c1) = TARGET_PAIR[i % TARGET_PAIR.len()];
                vecs.extend_from_slice(&[
                    (c0 as f32) * 10.0 + 0.5,
                    0.0,
                    0.0,
                    0.0,
                    (c1 as f32) * 10.0 - 0.5,
                    0.0,
                    0.0,
                    0.0,
                ]);
            }
            let vecs_f32 = Arc::new(Float32Array::from(vecs)) as ArrayRef;
            let vecs_f16 = arrow::compute::cast(&vecs_f32, &DataType::Float16).unwrap();

            let batch_sizes: &[usize] = if num_bits == 8 {
                &[0, 1, 7, 8, 261]
            } else {
                &[0, 1, 255, 256, 261]
            };
            let check_codes = |codes: &ArrayRef, start: usize, n: usize, label: &str| {
                let fsl = codes.as_fixed_size_list();
                assert_eq!(fsl.len(), n, "{label}");
                let bytes = fsl.values().as_primitive::<UInt8Type>().values();
                for i in 0..n {
                    let (c0, c1) = TARGET_PAIR[(start + i) % TARGET_PAIR.len()];
                    if num_bits == 4 {
                        assert_eq!(bytes[i], (c1 << 4) | c0, "{label} i={i}");
                    } else {
                        assert_eq!(bytes[i * 2], c0, "{label} i={i} s=0");
                        assert_eq!(bytes[i * 2 + 1], c1, "{label} i={i} s=1");
                    }
                }
            };

            for (cb_arr, vec_arr, dtype) in
                [(&cb_f32, &vecs_f32, "f32"), (&cb_f16, &vecs_f16, "f16")]
            {
                let cb_fsl =
                    FixedSizeListArray::try_new_from_values(cb_arr.clone(), DIM as i32).unwrap();
                let vec_fsl =
                    FixedSizeListArray::try_new_from_values(vec_arr.clone(), DIM as i32).unwrap();
                for dt in [DistanceType::L2, DistanceType::Dot, DistanceType::Cosine] {
                    let pq =
                        ProductQuantizer::new(NUM_SUB_VECTORS, num_bits, DIM, cb_fsl.clone(), dt);
                    assert_eq!(pq.l2_targets.is_some(), dt == DistanceType::L2);
                    for &n in batch_sizes {
                        let codes = pq.quantize(&vec_fsl.slice(0, n)).unwrap();
                        check_codes(&codes, 0, n, &format!("{dt} PQ{num_bits} {dtype} n={n}"));
                    }
                    // Non-zero slice offset crossing VEC_TILE=256.
                    let sliced = pq.quantize(&vec_fsl.slice(5, 261)).unwrap();
                    check_codes(
                        &sliced,
                        5,
                        261,
                        &format!("{dt} PQ{num_bits} {dtype} sliced"),
                    );
                    assert_eq!(pq.l2_targets.is_some(), dt == DistanceType::L2);
                }
            }

            // f64 with values > f32::MAX (1e100) must not narrow to f32, above threshold too.
            const BIG: f64 = 1.0e100;
            let mut cb64 = vec![0.0f64; NUM_SUB_VECTORS * num_centroids * SUB_DIM];
            for s in 0..NUM_SUB_VECTORS {
                let base = s * num_centroids * SUB_DIM;
                for c in 0..num_centroids {
                    cb64[base + c * SUB_DIM..base + (c + 1) * SUB_DIM].copy_from_slice(&[
                        BIG,
                        0.0,
                        8192.0,
                        (c as f64) * 10.0,
                    ]);
                }
            }
            let cb64_fsl =
                FixedSizeListArray::try_new_from_values(Float64Array::from(cb64), DIM as i32)
                    .unwrap();
            let mut vecs64 = Vec::with_capacity(261 * DIM);
            for i in 0..261 {
                let (c0, c1) = TARGET_PAIR[i % TARGET_PAIR.len()];
                vecs64.extend_from_slice(&[
                    BIG,
                    0.0,
                    8192.0,
                    (c0 as f64) * 10.0,
                    BIG,
                    0.0,
                    8192.0,
                    (c1 as f64) * 10.0,
                ]);
            }
            let vecs64_fsl =
                FixedSizeListArray::try_new_from_values(Float64Array::from(vecs64), DIM as i32)
                    .unwrap();
            for dt in [DistanceType::L2, DistanceType::Dot] {
                let pq =
                    ProductQuantizer::new(NUM_SUB_VECTORS, num_bits, DIM, cb64_fsl.clone(), dt);
                assert!(pq.l2_targets.is_none());
                let codes = pq.quantize(&vecs64_fsl).unwrap();
                check_codes(&codes, 0, 261, &format!("{dt} PQ{num_bits} f64"));
            }
        }
    }

    #[test]
    fn test_quantize_edge_cases() {
        const DIM: usize = 8;
        const NUM_SUB_VECTORS: usize = 2;
        const SUB_DIM: usize = DIM / NUM_SUB_VECTORS;

        // 1. Odd num_sub_vectors for PQ4 still errors, including on empty batch.
        let odd_cb =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; 16 * 12]), 12)
                .unwrap();
        let odd_pq = ProductQuantizer::new(3, 4, 12, odd_cb, DistanceType::Dot);
        let odd_empty =
            FixedSizeListArray::try_new_from_values(Float32Array::from(Vec::<f32>::new()), 12)
                .unwrap();
        assert!(odd_pq.quantize(&odd_empty).is_err());

        // 2. Mismatched input vector width must error on empty, slow, and fast paths.
        let cb8 = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; 256 * DIM]),
            DIM as i32,
        )
        .unwrap();
        let pq_dot = ProductQuantizer::new(NUM_SUB_VECTORS, 8, DIM, cb8, DistanceType::Dot);
        for n in [0usize, 7, 8] {
            let bad =
                FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0f32; n * 4]), 4)
                    .unwrap();
            let err = pq_dot.quantize(&bad).unwrap_err();
            assert!(
                err.to_string()
                    .contains("expected vector dimension 8, got 4"),
                "unexpected error for n={n}: {err}"
            );
        }

        // 3. NaN, +Inf, partial-dim NaN (query & codebook), and equidistant ties.
        for num_bits in [4u32, 8] {
            let num_centroids = 2usize.pow(num_bits);
            let mut cb = vec![100.0f32; NUM_SUB_VECTORS * num_centroids * SUB_DIM];
            for s in 0..NUM_SUB_VECTORS {
                let base = s * num_centroids * SUB_DIM;
                cb[base + 2 * SUB_DIM] = 2.0;
                cb[base + 2 * SUB_DIM + 1..base + 3 * SUB_DIM].fill(0.0);
                cb[base + 5 * SUB_DIM] = -2.0;
                cb[base + 5 * SUB_DIM + 1..base + 6 * SUB_DIM].fill(0.0);
                cb[base + 3 * SUB_DIM] = f32::NAN;
                cb[base + 7 * SUB_DIM] = 10.0;
                cb[base + 7 * SUB_DIM + 1..base + 8 * SUB_DIM].fill(0.0);
            }
            let cb_fsl =
                FixedSizeListArray::try_new_from_values(Float32Array::from(cb), DIM as i32)
                    .unwrap();
            let patterns: [[f32; DIM]; 5] = [
                [f32::NAN; DIM],                                    // all NaN -> 0
                [f32::INFINITY; DIM],                               // all +Inf -> 0
                [f32::NAN, 0.0, 0.0, 0.0, f32::NAN, 0.0, 0.0, 0.0], // partial NaN -> 0
                [0.0; DIM],                                         // tie (2 vs 5) -> 2
                [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0],         // skips NaN cw 3 -> 7
            ];
            let expected_codes = [0u8, 0, 0, 2, 7];

            for n in [1usize, 260] {
                let mut flat = Vec::with_capacity(n * DIM);
                for i in 0..n {
                    flat.extend_from_slice(&patterns[i % patterns.len()]);
                }
                let fsl =
                    FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32)
                        .unwrap();

                for dt in [DistanceType::L2, DistanceType::Dot] {
                    let pq =
                        ProductQuantizer::new(NUM_SUB_VECTORS, num_bits, DIM, cb_fsl.clone(), dt);
                    let codes = pq.quantize(&fsl).unwrap();
                    let bytes = codes
                        .as_fixed_size_list()
                        .values()
                        .as_primitive::<UInt8Type>()
                        .values();
                    for i in 0..n {
                        let exp = expected_codes[i % expected_codes.len()];
                        if num_bits == 4 {
                            assert_eq!(bytes[i], (exp << 4) | exp, "PQ4 {dt} n={n} i={i}");
                        } else {
                            assert_eq!(bytes[i * 2], exp, "PQ8 {dt} n={n} i={i} s=0");
                            assert_eq!(bytes[i * 2 + 1], exp, "PQ8 {dt} n={n} i={i} s=1");
                        }
                    }
                }
            }
        }
    }
}
