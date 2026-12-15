// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-segment vector L2 norm statistics persisted in IVF index metadata.
//!
//! Stores conservative `[min_norm, max_norm]` bounds and, whenever lossless row
//! preservation is reconciled against the final written storage row count, exact
//! Chan/Welford distribution moments (`count`, `mean_norm`, `m2_norm`, `cv_norm`).
//! Used to certify near-unit-norm `DistanceType::Dot` segments for adaptive
//! probe alignment without altering manifest feature flags or file layouts.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type, UInt32Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch, UInt32Array};
use arrow_schema::DataType;
use lance_core::Result;
use lance_linalg::distance::DistanceType;
use log::debug;
use serde::{Deserialize, Serialize};

use crate::vector::PART_ID_COLUMN;
use crate::vector::ivf::storage::IvfModel;
use crate::vector::transform::Transformer;

/// Arrow/Lance schema metadata key storing serialized [`VectorNormStats`].
pub const IVF_VECTOR_NORM_STATS_KEY: &str = "lance:ivf:vector_norm_stats";

/// Current schema version of [`VectorNormStats`].
pub const VECTOR_NORM_STATS_VERSION: u32 = 1;

/// Tolerance around unit L2 norm (`1.0 ± UNIT_NORM_TOLERANCE`) used to certify
/// unit-norm `Dot` segments and centroids (accommodates `Float16` rounding).
pub const UNIT_NORM_TOLERANCE: f64 = 1e-3;

/// Per-segment L2 norm bounds and optional exact distribution moments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorNormStats {
    pub version: u32,
    /// Conservative lower bound on L2 norm across all vectors in this segment.
    /// Exact on fresh build or proven-lossless merge; sound subset bound after
    /// any row exclusion/remap.
    pub min_norm: f64,
    /// Conservative upper bound on L2 norm across all vectors in this segment.
    /// Exact on fresh build or proven-lossless merge; sound subset bound after
    /// any row exclusion/remap.
    pub max_norm: f64,
    /// Exact number of vectors observed (present only when lossless preservation
    /// is reconciled against the final written storage row count).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u64>,
    /// Exact population mean L2 norm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_norm: Option<f64>,
    /// Chan/Welford sum of squared deviations from `mean_norm` for lossless O(1) merge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m2_norm: Option<f64>,
    /// Population coefficient of variation `sqrt(m2_norm / count) / mean_norm`
    /// (`0.0` when `mean_norm == 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cv_norm: Option<f64>,
}

impl VectorNormStats {
    /// Construct a bounds-only instance (exact moments cleared).
    pub fn from_bounds_only(min_norm: f64, max_norm: f64) -> Option<Self> {
        let stats = Self {
            version: VECTOR_NORM_STATS_VERSION,
            min_norm,
            max_norm,
            count: None,
            mean_norm: None,
            m2_norm: None,
            cv_norm: None,
        };
        stats.is_valid().then_some(stats)
    }

    /// Construct from exact Chan/Welford accumulators.
    pub fn from_exact(
        min_norm: f64,
        max_norm: f64,
        count: u64,
        mean_norm: f64,
        m2_norm: f64,
    ) -> Option<Self> {
        if count == 0 {
            return None;
        }
        let m2_clamped = if m2_norm < 0.0 && m2_norm > -1e-12 {
            0.0
        } else {
            m2_norm
        };
        if !m2_clamped.is_finite() || m2_clamped < 0.0 {
            return None;
        }
        let std_norm = (m2_clamped / count as f64).sqrt();
        let cv_norm = if mean_norm > 0.0 {
            std_norm / mean_norm
        } else {
            0.0
        };
        let stats = Self {
            version: VECTOR_NORM_STATS_VERSION,
            min_norm,
            max_norm,
            count: Some(count),
            mean_norm: Some(mean_norm),
            m2_norm: Some(m2_clamped),
            cv_norm: Some(cv_norm),
        };
        stats.is_valid().then_some(stats)
    }

    /// Return a copy with exact moments cleared, preserving sound `[min_norm, max_norm]`.
    pub fn without_exact_moments(&self) -> Self {
        Self {
            version: self.version,
            min_norm: self.min_norm,
            max_norm: self.max_norm,
            count: None,
            mean_norm: None,
            m2_norm: None,
            cv_norm: None,
        }
    }

    /// Validate all structural and numerical invariants.
    pub fn is_valid(&self) -> bool {
        if self.version != VECTOR_NORM_STATS_VERSION {
            return false;
        }
        if !self.min_norm.is_finite()
            || !self.max_norm.is_finite()
            || self.min_norm < 0.0
            || self.min_norm > self.max_norm
        {
            return false;
        }
        match (self.count, self.mean_norm, self.m2_norm, self.cv_norm) {
            (None, None, None, None) => true,
            (Some(count), Some(mean), Some(m2), Some(cv)) => {
                count > 0
                    && mean.is_finite()
                    && mean >= 0.0
                    && m2.is_finite()
                    && m2 >= 0.0
                    && cv.is_finite()
                    && cv >= 0.0
            }
            _ => false,
        }
    }

    /// Whether every vector in this segment is certified within `1.0 ± UNIT_NORM_TOLERANCE`.
    pub fn is_unit_norm(&self) -> bool {
        self.is_valid()
            && self.min_norm >= 1.0 - UNIT_NORM_TOLERANCE
            && self.max_norm <= 1.0 + UNIT_NORM_TOLERANCE
    }

    /// Compare two [`VectorNormStats`] allowing tiny `f64` rounding differences
    /// (`<= 1e-12` absolute or relative) from JSON decimal round-trips or
    /// parallel Chan/Welford shard merge order, while requiring exact `version`
    /// and `count` equality.
    pub fn approx_eq(&self, other: &Self) -> bool {
        fn close(a: f64, b: f64) -> bool {
            if a == b {
                return true;
            }
            if !a.is_finite() || !b.is_finite() {
                return false;
            }
            let diff = (a - b).abs();
            let scale = a.abs().max(b.abs()).max(1.0);
            diff <= 1e-12 * scale
        }
        fn opt_close(a: Option<f64>, b: Option<f64>) -> bool {
            match (a, b) {
                (None, None) => true,
                (Some(x), Some(y)) => close(x, y),
                _ => false,
            }
        }
        self.version == other.version
            && self.count == other.count
            && close(self.min_norm, other.min_norm)
            && close(self.max_norm, other.max_norm)
            && opt_close(self.mean_norm, other.mean_norm)
            && opt_close(self.m2_norm, other.m2_norm)
            && opt_close(self.cv_norm, other.cv_norm)
    }

    /// Serialize to compact JSON for Arrow/Lance schema metadata.
    pub fn to_metadata_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Fail-closed parser for Arrow/Lance schema metadata.
    ///
    /// Returns `None` (never an error) when the key is missing, malformed,
    /// has an unknown version, or fails validation.
    pub fn try_parse_metadata(metadata: &HashMap<String, String>) -> Option<Self> {
        let raw = metadata.get(IVF_VECTOR_NORM_STATS_KEY)?;
        match serde_json::from_str::<Self>(raw) {
            Ok(stats) if stats.is_valid() => Some(stats),
            Ok(stats) => {
                debug!(
                    "Ignoring invalid {} metadata: {:?}",
                    IVF_VECTOR_NORM_STATS_KEY, stats
                );
                None
            }
            Err(err) => {
                debug!(
                    "Ignoring malformed {} metadata: {}",
                    IVF_VECTOR_NORM_STATS_KEY, err
                );
                None
            }
        }
    }
}

/// Reconcile zero or more source [`VectorNormStats`] against the actual final
/// row count written to auxiliary storage.
///
/// - Returns `None` if `final_rows == 0`, `inputs` is empty, or ANY non-empty
///   input is `None` (missing/unproven stats) or invalid.
/// - Preserves sound `[min_norm, max_norm]` subset bounds whenever all inputs
///   are valid.
/// - Preserves exact Chan/Welford moments (`count`, `mean_norm`, `m2_norm`,
///   `cv_norm`) ONLY when `allow_exact_moments` is `true`, every input carries
///   exact moments, and `sum(input.count) == final_rows`.
pub fn reconcile_vector_norm_stats(
    inputs: &[Option<VectorNormStats>],
    final_rows: u64,
    allow_exact_moments: bool,
) -> Option<VectorNormStats> {
    if final_rows == 0 || inputs.is_empty() {
        return None;
    }

    let mut min_norm = f64::INFINITY;
    let mut max_norm = f64::NEG_INFINITY;
    let mut exact_ok = allow_exact_moments;
    let mut merged_count: u64 = 0;
    let mut merged_mean: f64 = 0.0;
    let mut merged_m2: f64 = 0.0;

    for entry in inputs {
        let stats = entry.as_ref()?;
        if !stats.is_valid() {
            return None;
        }
        min_norm = min_norm.min(stats.min_norm);
        max_norm = max_norm.max(stats.max_norm);

        if exact_ok {
            if let (Some(n_b), Some(mean_b), Some(m2_b)) =
                (stats.count, stats.mean_norm, stats.m2_norm)
            {
                if merged_count == 0 {
                    merged_count = n_b;
                    merged_mean = mean_b;
                    merged_m2 = m2_b;
                } else if let Some(total) = merged_count.checked_add(n_b) {
                    let n_a_f = merged_count as f64;
                    let n_b_f = n_b as f64;
                    let total_f = total as f64;
                    let delta = mean_b - merged_mean;
                    merged_mean += delta * (n_b_f / total_f);
                    merged_m2 += m2_b + delta * delta * (n_a_f * n_b_f / total_f);
                    merged_count = total;
                } else {
                    exact_ok = false;
                }
            } else {
                exact_ok = false;
            }
        }
    }

    if exact_ok && merged_count == final_rows {
        VectorNormStats::from_exact(min_norm, max_norm, merged_count, merged_mean, merged_m2)
    } else {
        VectorNormStats::from_bounds_only(min_norm, max_norm)
    }
}

/// Verify that every centroid in `centroids` is non-null, finite, float-typed
/// (`Float16`, `Float32`, or `Float64`), and has L2 norm within `1.0 ± UNIT_NORM_TOLERANCE`.
pub fn are_centroids_unit_norm(centroids: Option<&FixedSizeListArray>) -> bool {
    let Some(centroids) = centroids else {
        return false;
    };
    if centroids.is_empty() || centroids.null_count() > 0 {
        return false;
    }
    let dim = centroids.value_length() as usize;
    if dim == 0 {
        return false;
    }
    let start = centroids.offset() * dim;
    let total = centroids.len() * dim;
    let values = centroids.values();
    match values.data_type() {
        DataType::Float32 => {
            let slice = &values.as_primitive::<Float32Type>().values()[start..start + total];
            slice.chunks_exact(dim).all(|chunk| {
                let norm_sq: f64 = chunk
                    .iter()
                    .map(|&v| {
                        let vf = f64::from(v);
                        vf * vf
                    })
                    .sum();
                let norm = norm_sq.sqrt();
                norm.is_finite() && (norm - 1.0).abs() <= UNIT_NORM_TOLERANCE
            })
        }
        DataType::Float16 => {
            let slice = &values.as_primitive::<Float16Type>().values()[start..start + total];
            slice.chunks_exact(dim).all(|chunk| {
                let norm_sq: f64 = chunk
                    .iter()
                    .map(|&v| {
                        let vf = f64::from(v.to_f32());
                        vf * vf
                    })
                    .sum();
                let norm = norm_sq.sqrt();
                norm.is_finite() && (norm - 1.0).abs() <= UNIT_NORM_TOLERANCE
            })
        }
        DataType::Float64 => {
            let slice = &values.as_primitive::<Float64Type>().values()[start..start + total];
            slice.chunks_exact(dim).all(|chunk| {
                let norm_sq: f64 = chunk.iter().map(|&v| v * v).sum();
                let norm = norm_sq.sqrt();
                norm.is_finite() && (norm - 1.0).abs() <= UNIT_NORM_TOLERANCE
            })
        }
        _ => false,
    }
}

/// Shared unit-norm `Dot` certification predicate used by both cold open
/// (`IVFIndex::try_new`) and cached reconstruction (`IVFIndex::from_cached_state`).
pub fn certify_unit_norm_dot(
    distance_type: DistanceType,
    ivf: &IvfModel,
    stats: Option<&VectorNormStats>,
) -> bool {
    distance_type == DistanceType::Dot
        && stats.is_some_and(VectorNormStats::is_unit_norm)
        && are_centroids_unit_norm(ivf.centroids.as_ref())
}

#[derive(Debug, Default)]
struct AccumulatorInner {
    unknown: bool,
    count: u64,
    min_norm: f64,
    max_norm: f64,
    mean_norm: f64,
    m2_norm: f64,
}

/// Thread-safe parallel Chan/Welford + min/max L2 norm accumulator for IVF builds.
#[derive(Debug, Default)]
pub struct NormStatsAccumulator {
    inner: Mutex<AccumulatorInner>,
}

impl NormStatsAccumulator {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(AccumulatorInner {
                unknown: false,
                count: 0,
                min_norm: f64::INFINITY,
                max_norm: f64::NEG_INFINITY,
                mean_norm: 0.0,
                m2_norm: 0.0,
            }),
        }
    }

    /// Poison the accumulator so [`Self::finish`] returns `None` (fail-closed).
    pub fn mark_unknown(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.unknown = true;
        }
    }

    /// Observe all non-null vectors in a `FixedSizeListArray`.
    ///
    /// When `part_ids` is provided, rows with a null partition assignment are
    /// skipped so the accumulated count matches the partitioned rows emitted by
    /// `PartitionTransformer`.
    ///
    /// Computes batch-local min/max/Welford moments outside the mutex and merges
    /// under a single lock acquisition per batch. Poisons the accumulator on
    /// unsupported value types, inner null elements, or any non-finite vector norm.
    pub fn observe_fixed_size_list(&self, fsl: &FixedSizeListArray) {
        self.observe_fixed_size_list_with_part_ids(fsl, None);
    }

    pub fn observe_fixed_size_list_with_part_ids(
        &self,
        fsl: &FixedSizeListArray,
        part_ids: Option<&UInt32Array>,
    ) {
        if fsl.is_empty() {
            return;
        }
        if let Some(part_ids) = part_ids
            && part_ids.len() != fsl.len()
        {
            self.mark_unknown();
            return;
        }
        let dim = fsl.value_length() as usize;
        if dim == 0 {
            self.mark_unknown();
            return;
        }

        let mut local_count: u64 = 0;
        let mut local_min = f64::INFINITY;
        let mut local_max = f64::NEG_INFINITY;
        let mut local_mean: f64 = 0.0;
        let mut local_m2: f64 = 0.0;

        let mut push_norm = |norm: f64| -> bool {
            if !norm.is_finite() {
                return false;
            }
            local_count += 1;
            local_min = local_min.min(norm);
            local_max = local_max.max(norm);
            let delta = norm - local_mean;
            local_mean += delta / local_count as f64;
            let delta2 = norm - local_mean;
            local_m2 += delta * delta2;
            true
        };

        let values = fsl.values();
        let has_inner_nulls = values.null_count() > 0;
        let base = fsl.offset() * dim;
        let ok = match values.data_type() {
            DataType::Float32 => {
                let raw = values.as_primitive::<Float32Type>().values();
                let mut all_ok = true;
                for row in 0..fsl.len() {
                    if fsl.is_null(row) || part_ids.is_some_and(|ids| ids.is_null(row)) {
                        continue;
                    }
                    let start = base + row * dim;
                    if has_inner_nulls && (start..start + dim).any(|idx| values.is_null(idx)) {
                        all_ok = false;
                        break;
                    }
                    let norm_sq: f64 = raw[start..start + dim]
                        .iter()
                        .map(|&v| {
                            let vf = f64::from(v);
                            vf * vf
                        })
                        .sum();
                    if !push_norm(norm_sq.sqrt()) {
                        all_ok = false;
                        break;
                    }
                }
                all_ok
            }
            DataType::Float16 => {
                let raw = values.as_primitive::<Float16Type>().values();
                let mut all_ok = true;
                for row in 0..fsl.len() {
                    if fsl.is_null(row) || part_ids.is_some_and(|ids| ids.is_null(row)) {
                        continue;
                    }
                    let start = base + row * dim;
                    if has_inner_nulls && (start..start + dim).any(|idx| values.is_null(idx)) {
                        all_ok = false;
                        break;
                    }
                    let norm_sq: f64 = raw[start..start + dim]
                        .iter()
                        .map(|&v| {
                            let vf = f64::from(v.to_f32());
                            vf * vf
                        })
                        .sum();
                    if !push_norm(norm_sq.sqrt()) {
                        all_ok = false;
                        break;
                    }
                }
                all_ok
            }
            DataType::Float64 => {
                let raw = values.as_primitive::<Float64Type>().values();
                let mut all_ok = true;
                for row in 0..fsl.len() {
                    if fsl.is_null(row) || part_ids.is_some_and(|ids| ids.is_null(row)) {
                        continue;
                    }
                    let start = base + row * dim;
                    if has_inner_nulls && (start..start + dim).any(|idx| values.is_null(idx)) {
                        all_ok = false;
                        break;
                    }
                    let norm_sq: f64 = raw[start..start + dim].iter().map(|&v| v * v).sum();
                    if !push_norm(norm_sq.sqrt()) {
                        all_ok = false;
                        break;
                    }
                }
                all_ok
            }
            _ => false,
        };

        if !ok {
            self.mark_unknown();
            return;
        }
        if local_count == 0 {
            return;
        }

        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if guard.unknown {
            return;
        }
        if guard.count == 0 {
            guard.count = local_count;
            guard.min_norm = local_min;
            guard.max_norm = local_max;
            guard.mean_norm = local_mean;
            guard.m2_norm = local_m2;
        } else if let Some(total) = guard.count.checked_add(local_count) {
            let n_a = guard.count as f64;
            let n_b = local_count as f64;
            let total_f = total as f64;
            let delta = local_mean - guard.mean_norm;
            guard.mean_norm += delta * (n_b / total_f);
            guard.m2_norm += local_m2 + delta * delta * (n_a * n_b / total_f);
            guard.min_norm = guard.min_norm.min(local_min);
            guard.max_norm = guard.max_norm.max(local_max);
            guard.count = total;
        } else {
            guard.unknown = true;
        }
    }

    /// Finalize accumulated stats, returning `None` if poisoned or empty.
    pub fn finish(&self) -> Option<VectorNormStats> {
        let guard = self.inner.lock().ok()?;
        if guard.unknown || guard.count == 0 {
            return None;
        }
        VectorNormStats::from_exact(
            guard.min_norm,
            guard.max_norm,
            guard.count,
            guard.mean_norm,
            guard.m2_norm,
        )
    }
}

/// Pass-through IVF transform stage that observes L2 norms of finite, in-range
/// raw vectors right before quantization.
#[derive(Debug)]
pub struct VectorNormStatsObserver {
    column: String,
    accumulator: Arc<NormStatsAccumulator>,
}

impl VectorNormStatsObserver {
    pub fn new(column: impl Into<String>, accumulator: Arc<NormStatsAccumulator>) -> Self {
        Self {
            column: column.into(),
            accumulator,
        }
    }
}

impl Transformer for VectorNormStatsObserver {
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let part_ids = batch
            .column_by_name(PART_ID_COLUMN)
            .and_then(|col| col.as_primitive_opt::<UInt32Type>());
        match batch
            .column_by_name(&self.column)
            .and_then(|col| col.as_fixed_size_list_opt())
        {
            Some(fsl) => self
                .accumulator
                .observe_fixed_size_list_with_part_ids(fsl, part_ids),
            None => self.accumulator.mark_unknown(),
        }
        Ok(batch.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Float16Array, Float32Array, Float64Array, UInt8Array};
    use half::f16;
    use lance_arrow::FixedSizeListArrayExt;

    #[test]
    fn test_welford_parallel_merge_exact() {
        let a = NormStatsAccumulator::new();
        let b = NormStatsAccumulator::new();
        // Batch A: norms 1.0, 2.0, 3.0
        let arr_a = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0]),
            2,
        )
        .unwrap();
        // Batch B: norms 4.0, 5.0
        let arr_b = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![4.0, 0.0, 5.0, 0.0]),
            2,
        )
        .unwrap();
        a.observe_fixed_size_list(&arr_a);
        b.observe_fixed_size_list(&arr_b);

        let sa = a.finish().unwrap();
        let sb = b.finish().unwrap();
        let merged = reconcile_vector_norm_stats(&[Some(sa), Some(sb)], 5, true).unwrap();
        assert_eq!(merged.min_norm, 1.0);
        assert_eq!(merged.max_norm, 5.0);
        assert_eq!(merged.count, Some(5));
        assert!((merged.mean_norm.unwrap() - 3.0).abs() < 1e-12);
        // Pop variance of {1,2,3,4,5} = 2.0 => M2 = 10.0, std = sqrt(2), cv = sqrt(2)/3
        assert!((merged.m2_norm.unwrap() - 10.0).abs() < 1e-12);
        assert!((merged.cv_norm.unwrap() - (2.0_f64.sqrt() / 3.0)).abs() < 1e-12);
        assert!(!merged.is_unit_norm());

        // Row count mismatch clears exact moments but keeps sound [min, max]
        let dropped = reconcile_vector_norm_stats(
            &[a.finish(), b.finish()],
            4, // 1 row dropped!
            true,
        )
        .unwrap();
        assert_eq!(dropped.min_norm, 1.0);
        assert_eq!(dropped.max_norm, 5.0);
        assert_eq!(dropped.count, None);
        assert_eq!(dropped.mean_norm, None);
        assert_eq!(dropped.m2_norm, None);
        assert_eq!(dropped.cv_norm, None);

        // Missing source fails closed
        assert!(reconcile_vector_norm_stats(&[a.finish(), None], 5, true).is_none());
        // Empty output omits metadata
        assert!(reconcile_vector_norm_stats(&[a.finish()], 0, true).is_none());
    }

    #[test]
    fn test_unit_norm_float16_float32_float64_and_invalid() {
        let acc16 = NormStatsAccumulator::new();
        let v = f16::from_f32(std::f32::consts::FRAC_1_SQRT_2);
        let arr16 =
            FixedSizeListArray::try_new_from_values(Float16Array::from(vec![v, v]), 2).unwrap();
        acc16.observe_fixed_size_list(&arr16);
        let s16 = acc16.finish().unwrap();
        assert!(s16.is_unit_norm());

        let acc64 = NormStatsAccumulator::new();
        let arr64 =
            FixedSizeListArray::try_new_from_values(Float64Array::from(vec![0.6, 0.8]), 2).unwrap();
        acc64.observe_fixed_size_list(&arr64);
        assert!(acc64.finish().unwrap().is_unit_norm());

        // Unsupported dtype fails closed
        let acc_u8 = NormStatsAccumulator::new();
        let arr_u8 =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![1u8, 0u8]), 2).unwrap();
        acc_u8.observe_fixed_size_list(&arr_u8);
        assert!(acc_u8.finish().is_none());

        // Non-finite fails closed
        let acc_nan = NormStatsAccumulator::new();
        let arr_nan = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, f32::NAN, 0.0]),
            2,
        )
        .unwrap();
        acc_nan.observe_fixed_size_list(&arr_nan);
        assert!(acc_nan.finish().is_none());
    }

    #[test]
    fn test_metadata_roundtrip_and_fail_closed_parsing() {
        let s = VectorNormStats::from_exact(0.9995, 1.0005, 10, 1.0, 1e-6).unwrap();
        let json = s.to_metadata_json().unwrap();
        let mut map = HashMap::new();
        map.insert(IVF_VECTOR_NORM_STATS_KEY.to_string(), json);
        assert!(
            VectorNormStats::try_parse_metadata(&map)
                .unwrap()
                .approx_eq(&s)
        );
        // Order-independence and 1-ULP tolerance in approx_eq while rejecting real mismatches
        let shifted = VectorNormStats::from_exact(0.9995, 1.0005, 10, 1.0, 1e-6 + 1e-18).unwrap();
        assert!(s.approx_eq(&shifted));
        let wrong_count = VectorNormStats::from_exact(0.9995, 1.0005, 11, 1.0, 1e-6).unwrap();
        assert!(!s.approx_eq(&wrong_count));
        let wrong_bound = VectorNormStats::from_exact(0.9995, 1.01, 10, 1.0, 1e-6).unwrap();
        assert!(!s.approx_eq(&wrong_bound));

        // Bad version, malformed JSON, inverted bounds, partial exact fields -> None
        for bad in [
            r#"{"version":2,"min_norm":1.0,"max_norm":1.0}"#,
            r#"{"version":1,"min_norm":1.1,"max_norm":0.9}"#,
            r#"{"version":1,"min_norm":-0.1,"max_norm":1.0}"#,
            r#"{"version":1,"min_norm":1.0,"max_norm":1.0,"count":5}"#,
            r#"not-json"#,
        ] {
            let mut m = HashMap::new();
            m.insert(IVF_VECTOR_NORM_STATS_KEY.to_string(), bad.to_string());
            assert!(VectorNormStats::try_parse_metadata(&m).is_none(), "{bad}");
        }
    }

    #[test]
    fn test_centroid_unit_norm_check() {
        let unit = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 0.6, 0.8]),
            2,
        )
        .unwrap();
        assert!(are_centroids_unit_norm(Some(&unit)));

        let non_unit =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.8, 1.6]), 2).unwrap();
        assert!(!are_centroids_unit_norm(Some(&non_unit)));
        assert!(!are_centroids_unit_norm(None));
    }
}
