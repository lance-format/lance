// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

use arrow::array::ArrayData;
use arrow_array::{Array, FixedSizeListArray};
use arrow_schema::DataType;
use lance_core::{Error, Result};
use lance_index::{
    IndexType, MAX_PARTITION_SIZE_FACTOR, MIN_PARTITION_SIZE_PERCENT,
    vector::{
        VectorIndex,
        flat::index::FlatQuantizer,
        quantizer::{Quantization, QuantizationType, Quantizer},
        v3::subindex::SubIndexType,
    },
};
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata as TableIndexMetadata;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use uuid::Uuid;

use super::{
    IVFIndex, SegmentRebalanceCandidate, SteadyStateRebalance, SteadyStateRebalancePlan,
    VectorSegmentCompatibility, candidate_is_better, index_type_for_segmented_optimize,
    target_partition_size_from_details, vector_index_dimension,
};

/// Default upper bound on concurrent in-flight model bytes (raw protobuf /
/// quantizer buffers + decoded centroids) during parallel segment planning.
///
/// Header/schema reads remain bounded only by `io_concurrency`, while heavy
/// model payloads (for example, 4,096 × 1,024 Float32 centroids = 16 MiB per
/// segment) acquire byte-weighted permits so concurrent tasks never accumulate
/// `io_concurrency × model_bytes` in RAM. An individual segment larger than the
/// budget acquires all permits and runs alone (no deadlock).
pub const DEFAULT_PLANNING_MODEL_BYTE_BUDGET: u64 = 16 * 1024 * 1024;
const PLANNING_BUDGET_UNIT_BYTES: u64 = 64 * 1024;

/// Byte-weighted concurrency limiter bounding transient model-buffer memory
/// during parallel segment planning independently of header I/O concurrency.
#[derive(Debug)]
pub struct PlanningModelByteBudget {
    semaphore: Arc<Semaphore>,
    total_permits: u32,
    #[cfg(test)]
    in_flight_bytes: AtomicU64,
    #[cfg(test)]
    peak_in_flight_bytes: AtomicU64,
}

pub struct PlanningModelByteGuard {
    _permit: OwnedSemaphorePermit,
    #[cfg(test)]
    budget: Arc<PlanningModelByteBudget>,
    #[cfg(test)]
    accounted_bytes: u64,
}

#[cfg(test)]
impl Drop for PlanningModelByteGuard {
    fn drop(&mut self) {
        self.budget
            .in_flight_bytes
            .fetch_sub(self.accounted_bytes, Ordering::SeqCst);
    }
}

impl Default for PlanningModelByteBudget {
    fn default() -> Self {
        Self::new(DEFAULT_PLANNING_MODEL_BYTE_BUDGET)
    }
}

impl PlanningModelByteBudget {
    pub fn new(budget_bytes: u64) -> Self {
        let total_permits = budget_bytes
            .div_ceil(PLANNING_BUDGET_UNIT_BYTES)
            .clamp(1, u32::MAX as u64) as u32;
        Self {
            semaphore: Arc::new(Semaphore::new(total_permits as usize)),
            total_permits,
            #[cfg(test)]
            in_flight_bytes: AtomicU64::new(0),
            #[cfg(test)]
            peak_in_flight_bytes: AtomicU64::new(0),
        }
    }

    pub fn permits_for_bytes(&self, estimated_bytes: u64) -> u32 {
        estimated_bytes
            .div_ceil(PLANNING_BUDGET_UNIT_BYTES)
            .clamp(1, self.total_permits as u64) as u32
    }

    pub async fn acquire(self: &Arc<Self>, estimated_bytes: u64) -> PlanningModelByteGuard {
        let permits = self.permits_for_bytes(estimated_bytes);
        let permit = self
            .semaphore
            .clone()
            .acquire_many_owned(permits)
            .await
            .expect("planning model byte budget semaphore is never closed");
        #[cfg(test)]
        {
            let prev = self
                .in_flight_bytes
                .fetch_add(estimated_bytes, Ordering::SeqCst);
            let curr = prev.saturating_add(estimated_bytes);
            self.peak_in_flight_bytes.fetch_max(curr, Ordering::SeqCst);
        }
        PlanningModelByteGuard {
            _permit: permit,
            #[cfg(test)]
            budget: self.clone(),
            #[cfg(test)]
            accounted_bytes: estimated_bytes,
        }
    }

    #[cfg(test)]
    pub fn peak_in_flight_bytes(&self) -> u64 {
        self.peak_in_flight_bytes.load(Ordering::SeqCst)
    }
}

/// Streaming accumulator equivalent to `select_steady_state_rebalance`,
/// allowing maintenance planning to fold one opened segment at a time without
/// retaining every segment handle simultaneously.
#[derive(Debug, Default)]
pub struct SteadyStateRebalanceAccumulator {
    split_candidates: Vec<SegmentRebalanceCandidate>,
    summed_sizes: Vec<usize>,
    split_threshold: Option<usize>,
    join_threshold: Option<usize>,
}

impl SteadyStateRebalanceAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(
        &mut self,
        metadata: &TableIndexMetadata,
        index: &dyn VectorIndex,
    ) -> Result<()> {
        // The legacy writer keeps the partitions it is given, so rebalancing a
        // legacy segment would rewrite the same file on every optimize.
        // An index with a legacy segment never joins either: its segments do
        // not share a storage format, or all are legacy and leave no join
        // threshold.
        if index.as_any().is::<IVFIndex>() {
            return Ok(());
        }
        let index_type = index_type_for_segmented_optimize(index)?;
        let num_partitions = index.ivf_model().num_partitions();
        let partition_lengths: Vec<u32> = (0..num_partitions)
            .map(|pid| index.partition_size(pid) as u32)
            .collect();
        self.observe_parts(metadata, index_type, num_partitions, &partition_lengths);
        Ok(())
    }

    pub fn observe_parts(
        &mut self,
        metadata: &TableIndexMetadata,
        index_type: IndexType,
        num_partitions: usize,
        partition_lengths: &[u32],
    ) {
        let target_partition_size = metadata
            .index_details
            .as_deref()
            .and_then(target_partition_size_from_details)
            .unwrap_or_else(|| index_type.target_partition_size());
        let split_threshold = MAX_PARTITION_SIZE_FACTOR * target_partition_size;
        // The builder derives its thresholds from the first segment's target.
        self.split_threshold.get_or_insert(split_threshold);
        self.join_threshold
            .get_or_insert(MIN_PARTITION_SIZE_PERCENT * target_partition_size / 100);
        if num_partitions == 0 {
            return;
        }
        if self.summed_sizes.len() < num_partitions {
            self.summed_sizes.resize(num_partitions, 0);
        }

        let mut split_partition_count = 0usize;
        for (partition_id, summed_size) in self
            .summed_sizes
            .iter_mut()
            .enumerate()
            .take(num_partitions)
        {
            let partition_size = partition_lengths.get(partition_id).copied().unwrap_or(0) as usize;
            *summed_size += partition_size;
            if partition_size > split_threshold {
                split_partition_count += 1;
            }
        }

        let created_at_ms = metadata
            .created_at
            .map(|dt| dt.timestamp_millis())
            .unwrap_or(i64::MIN);

        if split_partition_count > 0 {
            self.split_candidates.push(SegmentRebalanceCandidate {
                segment_id: metadata.uuid,
                score: split_partition_count,
                created_at_ms,
            });
        }
    }

    /// Whether combined partition sizes across segments warrant a shared-model
    /// full merge (either a combined split `summed_size > split_threshold` or
    /// an undersized join `summed_size < join_threshold`).
    pub(crate) fn needs_shared_model_merge(&self) -> bool {
        let has_combined_split = self
            .split_threshold
            .is_some_and(|st| self.summed_sizes.iter().any(|&size| size > st));
        let has_join = self.join_threshold.is_some_and(|jt| {
            self.summed_sizes.len() > 1 && self.summed_sizes.iter().any(|&size| size < jt)
        });
        has_combined_split || has_join
    }

    pub(crate) fn finish_plan(
        mut self,
        compatibility: VectorSegmentCompatibility,
    ) -> Option<SteadyStateRebalancePlan> {
        let merge_all_fallback = compatibility == VectorSegmentCompatibility::SharedModel
            && self.needs_shared_model_merge();
        // Order candidates deterministically using the exact `candidate_is_better`
        // preference (highest split score, then newest created_at, then UUID).
        self.split_candidates.sort_by(|a, b| {
            if candidate_is_better(*a, Some(*b)) {
                std::cmp::Ordering::Less
            } else if candidate_is_better(*b, Some(*a)) {
                std::cmp::Ordering::Greater
            } else {
                a.segment_id.cmp(&b.segment_id)
            }
        });
        let segment_candidates: Vec<Uuid> = self
            .split_candidates
            .into_iter()
            .map(|candidate| candidate.segment_id)
            .collect();
        if segment_candidates.is_empty() && !merge_all_fallback {
            None
        } else {
            Some(SteadyStateRebalancePlan {
                segment_candidates,
                merge_all_fallback,
            })
        }
    }

    pub fn finish(self, compatibility: VectorSegmentCompatibility) -> Option<SteadyStateRebalance> {
        self.finish_plan(compatibility)
            .and_then(|plan| plan.primary())
    }
}

pub fn quantizer_dimension(quantizer: &Quantizer) -> usize {
    use lance_index::vector::quantizer::Quantization;
    match quantizer {
        Quantizer::Flat(quantizer) => {
            <FlatQuantizer as Quantization>::metadata(quantizer, None).dim
        }
        Quantizer::FlatBin(quantizer) => quantizer.metadata(None).dim,
        Quantizer::Product(quantizer) => quantizer.dimension,
        Quantizer::Scalar(quantizer) => quantizer.metadata(None).dim,
        Quantizer::Rabit(quantizer) => quantizer.metadata(None).rotated_dim(),
    }
}

/// Query-compatibility summary for a single vector index segment, holding no
/// file handles, centroids, or resident columns.
#[derive(Debug, Clone, Copy)]
pub struct VectorQuerySummary {
    pub metric: DistanceType,
    pub dimension: usize,
    pub sub_index_type: (SubIndexType, QuantizationType),
    pub quantization_type: QuantizationType,
}

impl VectorQuerySummary {
    pub fn of_index(index: &dyn VectorIndex) -> Self {
        Self {
            metric: index.metric_type(),
            dimension: vector_index_dimension(index),
            sub_index_type: index.sub_index_type(),
            quantization_type: index.quantizer().quantization_type(),
        }
    }

    pub fn index_type(&self) -> IndexType {
        match self.sub_index_type {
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
        }
    }
}

pub fn validate_vector_query_summary_against_first(
    first: &VectorQuerySummary,
    idx: usize,
    current: &VectorQuerySummary,
    operation: &str,
) -> Result<()> {
    if current.metric != first.metric {
        return Err(Error::index(format!(
            "{operation}: vector index segment {idx} has metric {:?}, expected {:?}",
            current.metric, first.metric
        )));
    }
    if current.dimension != first.dimension {
        return Err(Error::index(format!(
            "{operation}: vector index segment {idx} has dimension {}, expected {}",
            current.dimension, first.dimension
        )));
    }
    if std::mem::discriminant(&current.sub_index_type.0)
        != std::mem::discriminant(&first.sub_index_type.0)
        || current.sub_index_type.1 != first.sub_index_type.1
    {
        return Err(Error::index(format!(
            "{operation}: vector index segment {idx} has type {:?}, expected {:?}",
            current.sub_index_type, first.sub_index_type
        )));
    }
    if current.quantization_type != first.quantization_type {
        return Err(Error::index(format!(
            "{operation}: vector index segment {idx} has quantizer {:?}, expected {:?}",
            current.quantization_type, first.quantization_type
        )));
    }
    Ok(())
}

fn hash_array_data(hasher: &mut blake3::Hasher, data: &ArrayData) {
    let type_repr = format!("{:?}", data.data_type());
    hasher.update(&(type_repr.len() as u64).to_le_bytes());
    hasher.update(type_repr.as_bytes());
    hasher.update(&(data.len() as u64).to_le_bytes());
    hasher.update(&(data.null_count() as u64).to_le_bytes());

    let has_nulls = data.null_count() > 0;
    if has_nulls {
        for idx in 0..data.len() {
            hasher.update(&[u8::from(data.is_valid(idx))]);
        }
    }

    match data.data_type() {
        DataType::FixedSizeList(_, list_size) => {
            let list_size = usize::try_from(*list_size).unwrap_or(0);
            hasher.update(&(list_size as u64).to_le_bytes());
            let child = &data.child_data()[0];
            if !has_nulls {
                let slice = child.slice(data.offset() * list_size, data.len() * list_size);
                hash_array_data(hasher, &slice);
            } else {
                for idx in 0..data.len() {
                    if data.is_valid(idx) {
                        let slice = child.slice((data.offset() + idx) * list_size, list_size);
                        hash_array_data(hasher, &slice);
                    }
                }
            }
        }
        dt if dt.primitive_width().is_some() => {
            let width = dt.primitive_width().unwrap();
            let raw = data.buffers()[0].as_slice();
            if !has_nulls {
                let start = data.offset() * width;
                let end = start + data.len() * width;
                hasher.update(&raw[start..end]);
            } else {
                for idx in 0..data.len() {
                    if data.is_valid(idx) {
                        let start = (data.offset() + idx) * width;
                        hasher.update(&raw[start..start + width]);
                    }
                }
            }
        }
        _ => {
            let debug_repr = format!("{data:?}");
            hasher.update(&(debug_repr.len() as u64).to_le_bytes());
            hasher.update(debug_repr.as_bytes());
        }
    }
}

fn fingerprint_centroids(centroids: Option<&FixedSizeListArray>) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    match centroids {
        Some(arr) => {
            hasher.update(&[1u8]);
            hash_array_data(&mut hasher, &arr.to_data());
        }
        None => {
            hasher.update(&[0u8]);
        }
    }
    *hasher.finalize().as_bytes()
}

fn fingerprint_quantizer(quantizer: &Quantizer) -> ([u8; 32], Option<Range<f64>>) {
    let mut hasher = blake3::Hasher::new();
    let mut sq_bounds = None;
    match quantizer {
        Quantizer::Flat(q) => {
            hasher.update(&[0u8]);
            hasher.update(
                &(<FlatQuantizer as Quantization>::metadata(q, None).dim as u64).to_le_bytes(),
            );
        }
        Quantizer::FlatBin(q) => {
            hasher.update(&[1u8]);
            hasher.update(&(q.metadata(None).dim as u64).to_le_bytes());
        }
        Quantizer::Product(q) => {
            hasher.update(&[2u8]);
            hasher.update(&(q.num_sub_vectors as u64).to_le_bytes());
            hasher.update(&(q.num_bits as u64).to_le_bytes());
            hasher.update(&(q.dimension as u64).to_le_bytes());
            let dt = format!("{:?}", q.distance_type);
            hasher.update(&(dt.len() as u64).to_le_bytes());
            hasher.update(dt.as_bytes());
            hash_array_data(&mut hasher, &q.codebook.to_data());
        }
        Quantizer::Scalar(q) => {
            let meta = q.metadata(None);
            hasher.update(&[3u8]);
            hasher.update(&(meta.dim as u64).to_le_bytes());
            hasher.update(&(meta.num_bits as u64).to_le_bytes());
            sq_bounds = Some(meta.bounds);
        }
        Quantizer::Rabit(q) => {
            let meta = q.metadata(None);
            hasher.update(&[4u8]);
            let rot = format!("{:?}", meta.rotation_type);
            hasher.update(&(rot.len() as u64).to_le_bytes());
            hasher.update(rot.as_bytes());
            hasher.update(&(meta.code_dim as u64).to_le_bytes());
            hasher.update(&[meta.num_bits, u8::from(meta.packed)]);
            let est = format!("{:?}", meta.query_estimator);
            hasher.update(&(est.len() as u64).to_le_bytes());
            hasher.update(est.as_bytes());
            match &meta.fast_rotation_signs {
                Some(signs) => {
                    hasher.update(&[1u8]);
                    hasher.update(&(signs.len() as u64).to_le_bytes());
                    hasher.update(signs);
                }
                None => {
                    hasher.update(&[0u8]);
                }
            }
            match &meta.rotate_mat {
                Some(mat) => {
                    hasher.update(&[1u8]);
                    hash_array_data(&mut hasher, &mat.to_data());
                }
                None => {
                    hasher.update(&[0u8]);
                }
            }
        }
    }

    (*hasher.finalize().as_bytes(), sq_bounds)
}

fn combine_model_fingerprints(centroids_fp: [u8; 32], quantizer_fp: [u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&centroids_fp);
    hasher.update(&quantizer_fp);
    *hasher.finalize().as_bytes()
}

/// Compact fingerprint of a decoded [`Quantizer`] so inline-schema quantizers
/// (for example legacy `pq_in_schema`) can be fingerprinted and dropped while
/// still under the schema budget guard, before acquiring the IVF buffer guard.
#[derive(Debug, Clone)]
pub struct QuantizerFingerprint {
    fingerprint: [u8; 32],
    sq_bounds: Option<Range<f64>>,
    pub dimension: usize,
    pub quantization_type: QuantizationType,
}

impl QuantizerFingerprint {
    pub fn of(quantizer: &Quantizer) -> Self {
        let (fingerprint, sq_bounds) = fingerprint_quantizer(quantizer);
        Self {
            fingerprint,
            sq_bounds,
            dimension: quantizer_dimension(quantizer),
            quantization_type: quantizer.quantization_type(),
        }
    }
}

/// Fixed-size physical model fingerprint of one vector segment for incremental
/// model comparison without retaining open `VectorIndex` handles, file readers,
/// resident columns, or centroid/quantizer tensors in memory.
#[derive(Debug, Clone)]
pub struct VectorSegmentModelRef {
    type_id: std::any::TypeId,
    index_version: i32,
    pub is_legacy: bool,
    pub query: VectorQuerySummary,
    model_fingerprint: [u8; 32],
    sq_bounds: Option<Range<f64>>,
}

impl VectorSegmentModelRef {
    pub fn of_index(metadata: &TableIndexMetadata, index: &dyn VectorIndex) -> Self {
        let quantizer = index.quantizer();
        Self::from_parts(
            index.as_any().type_id(),
            metadata.index_version,
            index.as_any().is::<IVFIndex>(),
            VectorQuerySummary::of_index(index),
            index.ivf_model().centroids_array(),
            &quantizer,
        )
    }

    pub fn from_quantizer_fingerprint(
        type_id: std::any::TypeId,
        index_version: i32,
        is_legacy: bool,
        query: VectorQuerySummary,
        centroids: Option<&FixedSizeListArray>,
        quantizer_fp: QuantizerFingerprint,
    ) -> Self {
        let centroids_fp = fingerprint_centroids(centroids);
        let model_fingerprint = combine_model_fingerprints(centroids_fp, quantizer_fp.fingerprint);
        Self {
            type_id,
            index_version,
            is_legacy,
            query,
            model_fingerprint,
            sq_bounds: quantizer_fp.sq_bounds,
        }
    }

    pub fn from_parts(
        type_id: std::any::TypeId,
        index_version: i32,
        is_legacy: bool,
        query: VectorQuerySummary,
        centroids: Option<&FixedSizeListArray>,
        quantizer: &Quantizer,
    ) -> Self {
        Self::from_quantizer_fingerprint(
            type_id,
            index_version,
            is_legacy,
            query,
            centroids,
            QuantizerFingerprint::of(quantizer),
        )
    }
}

pub fn vector_models_match(left: &VectorSegmentModelRef, right: &VectorSegmentModelRef) -> bool {
    left.type_id == right.type_id
        && left.model_fingerprint == right.model_fingerprint
        && left.sq_bounds == right.sq_bounds
}

pub fn vector_models_share_merge_model(
    left: &VectorSegmentModelRef,
    right: &VectorSegmentModelRef,
) -> bool {
    if left.index_version != right.index_version {
        return false;
    }
    validate_vector_query_summary_against_first(
        &left.query,
        1,
        &right.query,
        "merging vector index segments",
    )
    .is_ok()
        && vector_models_match(left, right)
}
