// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::cpu::Kernel;
use lance_core::utils::parse::str_is_truthy;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use std::borrow::Cow;
use std::collections::{BinaryHeap, HashMap};
use std::ops::{Add, Range, Sub};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

use arrow::array::AsArray;
use arrow::buffer::{MutableBuffer, ScalarBuffer};
use arrow::datatypes::{Float16Type, Float32Type, Float64Type, UInt8Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, UInt8Array, UInt32Array,
    UInt64Array, make_array,
};
use arrow_schema::{DataType, Field, SchemaRef};
use bytes::{Bytes, BytesMut};
use itertools::{Itertools, izip};
use lance_arrow::{ArrowFloatType, FixedSizeListArrayExt, FloatArray, RecordBatchExt};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ID, Result};
use lance_derive::async_trait;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_linalg::distance::{DistanceType, Dot, dot};
use lance_linalg::simd::{
    self,
    dist_table::{BATCH_SIZE, PERM0, PERM0_INVERSE},
};
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "loongarch64"
))]
use lance_linalg::simd::{SIMD, f32::f32x16};
use lance_select::RowAddrMask;
use lance_table::utils::LanceIteratorExtension;
use num_traits::AsPrimitive;
use prost::Message;
use serde::{Deserialize, Serialize};

use crate::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
use crate::pb;
use crate::scalar::RowIdRemapper;
use crate::vector::ApproxMode;
use crate::vector::bq::builder::RabitQuantizer;
use crate::vector::bq::dist_table_quant::{
    DistTableDequant, quantize_dist_table_into, quantize_dist_table_u16_into,
};
use crate::vector::bq::ex_dot::{
    EX_DOT_BLOCK_DIMS, ExDotKernelFn, blocked_ex_code_bytes, ex_dot_kernel, ex_dot_scalar_kernel,
    pad_query_into, padded_query_len, repack_sequential_row, sequential_matches_blocked,
};
use crate::vector::bq::pairwise::{RQKernel, RQPairScorer};
use crate::vector::bq::prune::{
    PRUNE_LANES, ScaledLowerBoundTerms, dequant_u16_to_f32, dequant_u32_to_f32,
    scaled_prune_mask_kernel,
};
use crate::vector::bq::rotation::{
    apply_fast_rotation, apply_fast_rotation_in_place, fast_rotation_signs_len,
};
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
use crate::vector::bq::sign_unpack::{SIGN_BYTES_512, unpack_512_blocks};
use crate::vector::bq::transform::{
    ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN,
    SCALE_FACTORS_COLUMN,
};
use crate::vector::bq::walk::OneBitWalk;
use crate::vector::bq::{
    RQRotationType, rabit_binary_code_bytes, rabit_ex_bits, rabit_ex_code_bytes,
    validate_rq_num_bits,
};
use crate::vector::graph::{OrderedFloat, OrderedNode};
use crate::vector::pairwise::{PairKernel, PairScorer};
use crate::vector::pq::storage::transpose_u8_into;
use crate::vector::quantizer::{Quantization, QuantizerMetadata, QuantizerStorage};
use crate::vector::storage::{
    DistCalculator, DistanceCalculatorOptions, QueryResidual, RabitRawQueryContext, VectorStore,
};
use crate::vector::utils::do_prefetch;

mod scan;
pub use scan::{ExRows, SignStage, StagePruneCounts, SurvivorRow, select_full_survivors};

pub const RABIT_METADATA_KEY: &str = "lance:rabit";
pub const RABIT_CODE_COLUMN: &str = "_rabit_codes";
/// Legacy ex-code column: sequential LSB-first bit stream per row. Read-only;
/// rows are repacked into the blocked layout at load time.
pub const RABIT_EX_CODE_COLUMN: &str = "__ex_codes";
/// Ex-code column in the blocked layout consumed by the ex-dot kernels (see
/// `ex_dot` module docs). Indexes written with this column cannot be read by
/// older versions, which fail with a missing-column error instead of
/// misinterpreting the bytes.
pub const RABIT_BLOCKED_EX_CODE_COLUMN: &str = "__blocked_ex_codes";
pub const SEGMENT_LENGTH: usize = 4;
pub const SEGMENT_NUM_CODES: usize = 1 << SEGMENT_LENGTH;
const RABIT_PRUNE_STATS_ENV: &str = "LANCE_RQ_PRUNE_STATS";
const RABIT_PRUNE_STATS_INTERVAL_ENV: &str = "LANCE_RQ_PRUNE_STATS_INTERVAL";
const DEFAULT_RABIT_PRUNE_STATS_INTERVAL: u64 = 1024;

#[derive(Default)]
struct RabitPruneStats {
    calls: AtomicU64,
    candidates: AtomicU64,
    pruned_upper_bound: AtomicU64,
    pruned_heap: AtomicU64,
    exact: AtomicU64,
    exact_rejected: AtomicU64,
}

#[derive(Default)]
struct RabitPruneBypassStats {
    calls: AtomicU64,
}

static RABIT_PRUNE_STATS: OnceLock<RabitPruneStats> = OnceLock::new();
static RABIT_PRUNE_BYPASS_STATS: OnceLock<RabitPruneBypassStats> = OnceLock::new();
static RABIT_PRUNE_STATS_ENABLED: OnceLock<bool> = OnceLock::new();
static RABIT_PRUNE_STATS_INTERVAL: OnceLock<u64> = OnceLock::new();

fn rabit_prune_stats_enabled() -> bool {
    *RABIT_PRUNE_STATS_ENABLED.get_or_init(|| match std::env::var(RABIT_PRUNE_STATS_ENV) {
        Ok(value) => str_is_truthy(value.trim()),
        Err(_) => false,
    })
}

fn rabit_prune_stats_interval() -> u64 {
    *RABIT_PRUNE_STATS_INTERVAL.get_or_init(|| {
        std::env::var(RABIT_PRUNE_STATS_INTERVAL_ENV)
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|interval| *interval > 0)
            .unwrap_or(DEFAULT_RABIT_PRUNE_STATS_INTERVAL)
    })
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn emit_rabit_prune_stats(message: &str) {
    log::warn!(
        target: "lance_index::vector::bq::prune_stats",
        "{}",
        message
    );
}

/// Per-scan tallies of the raw-query lower-bound gating, reported through
/// `record_rabit_prune_stats`. Every candidate row lands in exactly one of
/// `pruned_upper_bound`, `pruned_heap` or `exact`; `exact_rejected` counts
/// the exactly scored rows that fell outside the query's distance range.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RabitPruneCounters {
    pub candidates: usize,
    pub pruned_upper_bound: usize,
    pub pruned_heap: usize,
    pub exact: usize,
    pub exact_rejected: usize,
}

/// Cumulative raw-query prune counters since process start. They advance only
/// while `LANCE_RQ_PRUNE_STATS` is enabled (reported by `enabled`), so callers
/// compare two snapshots instead of reading absolute values.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RabitPruneStatsSnapshot {
    pub enabled: bool,
    /// Gated partition scans that reported counters.
    pub calls: u64,
    pub candidates: u64,
    pub pruned_upper_bound: u64,
    pub pruned_heap: u64,
    pub exact: u64,
    pub exact_rejected: u64,
    /// Partition scans that could not gate on the lower bound (Fast mode,
    /// residual estimator, or no error factors) and scored every row.
    pub bypass_calls: u64,
}

/// Read the process-wide prune counters without resetting them.
pub fn rabit_prune_stats_snapshot() -> RabitPruneStatsSnapshot {
    let mut snapshot = RabitPruneStatsSnapshot {
        enabled: rabit_prune_stats_enabled(),
        ..Default::default()
    };
    if let Some(stats) = RABIT_PRUNE_STATS.get() {
        snapshot.calls = stats.calls.load(Ordering::Relaxed);
        snapshot.candidates = stats.candidates.load(Ordering::Relaxed);
        snapshot.pruned_upper_bound = stats.pruned_upper_bound.load(Ordering::Relaxed);
        snapshot.pruned_heap = stats.pruned_heap.load(Ordering::Relaxed);
        snapshot.exact = stats.exact.load(Ordering::Relaxed);
        snapshot.exact_rejected = stats.exact_rejected.load(Ordering::Relaxed);
    }
    if let Some(stats) = RABIT_PRUNE_BYPASS_STATS.get() {
        snapshot.bypass_calls = stats.calls.load(Ordering::Relaxed);
    }
    snapshot
}

// Tests compare per-partition counters of two scan paths without enabling the
// process-wide, env-gated statistics that concurrent tests would share.
#[cfg(test)]
thread_local! {
    static CAPTURED_PRUNE_COUNTERS: std::cell::RefCell<Vec<RabitPruneCounters>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Drain the per-scan counters reported on this thread, in report order.
#[cfg(test)]
pub(crate) fn take_captured_prune_counters() -> Vec<RabitPruneCounters> {
    CAPTURED_PRUNE_COUNTERS.with(|captured| std::mem::take(&mut *captured.borrow_mut()))
}

fn record_rabit_prune_stats(counters: &RabitPruneCounters) {
    #[cfg(test)]
    CAPTURED_PRUNE_COUNTERS.with(|captured| captured.borrow_mut().push(*counters));
    if !rabit_prune_stats_enabled() {
        return;
    }
    let RabitPruneCounters {
        candidates,
        pruned_upper_bound,
        pruned_heap,
        exact,
        exact_rejected,
    } = *counters;

    let stats = RABIT_PRUNE_STATS.get_or_init(RabitPruneStats::default);
    let calls = stats.calls.fetch_add(1, Ordering::Relaxed) + 1;
    let candidates = stats
        .candidates
        .fetch_add(candidates as u64, Ordering::Relaxed)
        + candidates as u64;
    let pruned_upper_bound = stats
        .pruned_upper_bound
        .fetch_add(pruned_upper_bound as u64, Ordering::Relaxed)
        + pruned_upper_bound as u64;
    let pruned_heap = stats
        .pruned_heap
        .fetch_add(pruned_heap as u64, Ordering::Relaxed)
        + pruned_heap as u64;
    let exact = stats.exact.fetch_add(exact as u64, Ordering::Relaxed) + exact as u64;
    let exact_rejected = stats
        .exact_rejected
        .fetch_add(exact_rejected as u64, Ordering::Relaxed)
        + exact_rejected as u64;
    let interval = rabit_prune_stats_interval();
    if calls.is_multiple_of(interval) {
        let pruned = pruned_upper_bound + pruned_heap;
        emit_rabit_prune_stats(&format!(
            "ivf_rq_prune_stats calls={} candidates={} pruned={} pruned_upper_bound={} pruned_heap={} prune_ratio={:.6} exact={} exact_ratio={:.6} exact_rejected={} exact_reject_ratio={:.6}",
            calls,
            candidates,
            pruned,
            pruned_upper_bound,
            pruned_heap,
            ratio(pruned, candidates),
            exact,
            ratio(exact, candidates),
            exact_rejected,
            ratio(exact_rejected, exact),
        ));
    }
}

fn record_rabit_prune_bypass(reason: &'static str) {
    if !rabit_prune_stats_enabled() {
        return;
    }

    let stats = RABIT_PRUNE_BYPASS_STATS.get_or_init(RabitPruneBypassStats::default);
    let calls = stats.calls.fetch_add(1, Ordering::Relaxed) + 1;
    if calls.is_multiple_of(rabit_prune_stats_interval()) {
        emit_rabit_prune_stats(&format!(
            "ivf_rq_prune_stats_bypass calls={} reason={}",
            calls, reason
        ));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RabitQueryEstimator {
    ResidualQuery,
    RawQuery,
}

pub fn rabit_binary_code_field(rotated_dim: usize) -> Field {
    Field::new(
        RABIT_CODE_COLUMN,
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            rabit_binary_code_bytes(rotated_dim) as i32,
        ),
        true,
    )
}

pub fn rabit_ex_code_field(rotated_dim: usize, num_bits: u8) -> Result<Option<Field>> {
    let ex_bits = rabit_ex_bits(num_bits)?;
    if ex_bits == 0 {
        return Ok(None);
    }
    Ok(Some(Field::new(
        RABIT_BLOCKED_EX_CODE_COLUMN,
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            blocked_ex_code_bytes(rotated_dim, ex_bits) as i32,
        ),
        true,
    )))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RabitQuantizationMetadata {
    // this rotate matrix is large, and lance index would store all metadata in schema metadata,
    // which is in JSON format, so we skip it in serialization and deserialization, and store it
    // in the global buffer, which is a binary format (protobuf for now) for efficiency.
    #[serde(skip)]
    pub rotate_mat: Option<FixedSizeListArray>,
    #[serde(default)]
    pub rotate_mat_position: Option<u32>,
    #[serde(default)]
    pub fast_rotation_signs: Option<Vec<u8>>,
    #[serde(default = "default_rotation_type_compat")]
    pub rotation_type: RQRotationType,
    #[serde(default)]
    pub code_dim: u32,
    pub num_bits: u8,
    pub packed: bool,
    #[serde(default = "default_query_estimator_compat")]
    pub query_estimator: RabitQueryEstimator,
}

impl RabitQuantizationMetadata {
    pub fn rotated_dim(&self) -> usize {
        if self.code_dim > 0 {
            self.code_dim as usize
        } else {
            self.rotate_mat
                .as_ref()
                .map(|rotate_mat| rotate_mat.len())
                .unwrap_or(0)
        }
    }

    pub fn binary_code_bytes(&self) -> usize {
        rabit_binary_code_bytes(self.rotated_dim())
    }

    /// Validate the quantization settings and rotation payload for a new index build.
    pub fn validate_for_build(&self) -> Result<()> {
        validate_rq_num_bits(self.num_bits)?;
        if self.query_estimator == RabitQueryEstimator::ResidualQuery && self.num_bits != 1 {
            return Err(Error::invalid_input(format!(
                "RQ model query_estimator=residual_query requires num_bits=1, got {}",
                self.num_bits
            )));
        }
        let dim = self.rotated_dim();
        match self.rotation_type {
            RQRotationType::Fast => {
                let signs = self.fast_rotation_signs.as_ref().ok_or_else(|| {
                    Error::invalid_input(
                        "rabitq_model fast rotation is missing fast_rotation_signs".to_string(),
                    )
                })?;
                let expected_len = fast_rotation_signs_len(dim);
                if signs.len() != expected_len {
                    return Err(Error::invalid_input(format!(
                        "rabitq_model fast_rotation_signs length={} does not match expected length={} for dimension={}",
                        signs.len(),
                        expected_len,
                        dim
                    )));
                }
            }
            RQRotationType::Matrix => {
                let rotate_mat = self.rotate_mat.as_ref().ok_or_else(|| {
                    Error::invalid_input(
                        "rabitq_model matrix rotation is missing rotate_mat".to_string(),
                    )
                })?;
                if rotate_mat.len() != dim || rotate_mat.value_length() != dim as i32 {
                    return Err(Error::invalid_input(format!(
                        "rabitq_model matrix rotation shape=({}, {}) does not match vector dimension={}",
                        rotate_mat.len(),
                        rotate_mat.value_length(),
                        dim
                    )));
                }
            }
        }
        Ok(())
    }
}

fn default_rotation_type_compat() -> RQRotationType {
    // Older metadata does not have this field and always used dense matrices.
    RQRotationType::Matrix
}

fn default_query_estimator_compat() -> RabitQueryEstimator {
    // Released IVF_RQ indexes predate this marker and used residual queries.
    RabitQueryEstimator::ResidualQuery
}

impl RabitQuantizationMetadata {
    fn code_dim(&self) -> usize {
        self.rotated_dim()
    }

    fn rotate_vector_with_residual_into(
        &self,
        vector: &dyn Array,
        residual_centroid: Option<&dyn Array>,
        output: &mut [f32],
    ) {
        debug_assert_eq!(output.len(), self.code_dim());
        match self.rotation_type {
            RQRotationType::Matrix => {
                let rotate_mat = self
                    .rotate_mat
                    .as_ref()
                    .expect("RabitQ dense rotation metadata not loaded");

                match rotate_mat.value_type() {
                    DataType::Float16 => {
                        RabitQuantizationStorage::rotate_query_vector_dense_into::<Float16Type>(
                            rotate_mat,
                            vector,
                            residual_centroid,
                            output,
                        )
                    }
                    DataType::Float32 => {
                        RabitQuantizationStorage::rotate_query_vector_dense_into::<Float32Type>(
                            rotate_mat,
                            vector,
                            residual_centroid,
                            output,
                        )
                    }
                    DataType::Float64 => {
                        RabitQuantizationStorage::rotate_query_vector_dense_into::<Float64Type>(
                            rotate_mat,
                            vector,
                            residual_centroid,
                            output,
                        )
                    }
                    dt => unimplemented!("RabitQ does not support data type: {}", dt),
                }
            }
            RQRotationType::Fast => {
                let signs = self
                    .fast_rotation_signs
                    .as_ref()
                    .expect("RabitQ fast rotation metadata not loaded");
                match vector.data_type() {
                    DataType::Float16 => RabitQuantizationStorage::rotate_query_vector_fast_into::<
                        Float16Type,
                    >(
                        signs, vector, residual_centroid, output
                    ),
                    DataType::Float32 => {
                        RabitQuantizationStorage::rotate_query_vector_fast_f32_into(
                            signs,
                            vector,
                            residual_centroid,
                            output,
                        )
                    }
                    DataType::Float64 => RabitQuantizationStorage::rotate_query_vector_fast_into::<
                        Float64Type,
                    >(
                        signs, vector, residual_centroid, output
                    ),
                    dt => unimplemented!("RabitQ does not support data type: {}", dt),
                }
            }
        }
    }

    pub fn prepare_raw_query_context(&self, query: &dyn Array) -> Result<RabitRawQueryContext> {
        validate_rq_num_bits(self.num_bits)?;
        let code_dim = self.code_dim();
        let ex_bits = rabit_ex_bits(self.num_bits)?;
        let dist_table_len = code_dim * 4;

        let mut rotated_query = vec![0.0; code_dim];
        self.rotate_vector_with_residual_into(query, None, &mut rotated_query);

        let mut dist_table = vec![0.0; dist_table_len];
        build_dist_table_direct_into::<Float32Type>(&rotated_query, &mut dist_table);

        // The kernels consume the rotated query directly; a zero-padded copy
        // is only needed when the rotated dim is not block-aligned.
        let mut ex_query = Vec::new();
        if ex_bits > 0 && !code_dim.is_multiple_of(EX_DOT_BLOCK_DIMS) {
            ex_query.resize(padded_query_len(code_dim), 0.0);
            pad_query_into(&rotated_query, &mut ex_query);
        }

        let sum_q = rotated_query.iter().copied().sum();
        Ok(RabitRawQueryContext::new(
            code_dim,
            ex_bits,
            rotated_query,
            dist_table,
            ex_query,
            sum_q,
        ))
    }

    /// Zero-Arrow fast path for constructing a [`RabitRawQueryContext`] directly
    /// from a borrowed `&[f32]` query slice when using `RQRotationType::Fast`.
    ///
    /// Returns [`Error::invalid_input`] if `self.rotation_type != RQRotationType::Fast`.
    #[doc(hidden)]
    pub fn prepare_raw_query_context_from_slice(
        &self,
        query: &[f32],
    ) -> Result<RabitRawQueryContext> {
        if self.rotation_type != RQRotationType::Fast {
            return Err(Error::invalid_input(
                "prepare_raw_query_context_from_slice requires RQRotationType::Fast",
            ));
        }
        validate_rq_num_bits(self.num_bits)?;
        let code_dim = self.code_dim();
        let ex_bits = rabit_ex_bits(self.num_bits)?;
        let signs = self
            .fast_rotation_signs
            .as_ref()
            .ok_or_else(|| Error::invalid_input("RabitQ fast rotation metadata not loaded"))?;

        let mut rotated_query = vec![0.0; code_dim];
        apply_fast_rotation(query, &mut rotated_query, signs);

        let mut dist_table = vec![0.0; code_dim * 4];
        build_dist_table_direct_into::<Float32Type>(&rotated_query, &mut dist_table);

        let mut ex_query = Vec::new();
        if ex_bits > 0 && !code_dim.is_multiple_of(EX_DOT_BLOCK_DIMS) {
            ex_query.resize(padded_query_len(code_dim), 0.0);
            pad_query_into(&rotated_query, &mut ex_query);
        }

        let sum_q = rotated_query.iter().copied().sum();
        Ok(RabitRawQueryContext::new(
            code_dim,
            ex_bits,
            rotated_query,
            dist_table,
            ex_query,
            sum_q,
        ))
    }

    /// Canonical cross-ISA (`CanonicalF32x8NoFma`) raw query context preparation
    /// isolated from native SIMD/FMA dense matrix dot routines.
    pub fn prepare_canonical_raw_query_context(
        &self,
        query: &dyn Array,
    ) -> Result<RabitRawQueryContext> {
        if self.rotation_type == RQRotationType::Fast {
            return self.prepare_raw_query_context(query);
        }
        validate_rq_num_bits(self.num_bits)?;
        let code_dim = self.code_dim();
        let ex_bits = rabit_ex_bits(self.num_bits)?;
        let dist_table_len = code_dim * 4;

        let query_f32 = crate::vector::canonical::array_to_f32_vec(query)?;
        let rotate_mat = self
            .rotate_mat
            .as_ref()
            .expect("RabitQ dense rotation metadata not loaded");
        let dim = query_f32.len();
        let mut mat_row = Vec::with_capacity(rotate_mat.value_length() as usize);
        let mut rotated_query = vec![0.0_f32; code_dim];
        for (r, dst) in rotated_query.iter_mut().enumerate() {
            crate::vector::canonical::fsl_row_to_f32_buf(rotate_mat, r, &mut mat_row)?;
            *dst = crate::vector::canonical::canonical_dot_f32_x8_no_fma(
                &mat_row[..dim],
                &query_f32[..dim],
            );
        }

        let mut dist_table = vec![0.0; dist_table_len];
        build_dist_table_direct_into::<Float32Type>(&rotated_query, &mut dist_table);

        let mut ex_query = Vec::new();
        if ex_bits > 0 && !code_dim.is_multiple_of(EX_DOT_BLOCK_DIMS) {
            ex_query.resize(padded_query_len(code_dim), 0.0);
            pad_query_into(&rotated_query, &mut ex_query);
        }

        let sum_q = rotated_query.iter().copied().sum();
        Ok(RabitRawQueryContext::new(
            code_dim,
            ex_bits,
            rotated_query,
            dist_table,
            ex_query,
            sum_q,
        ))
    }
}

impl DeepSizeOf for RabitQuantizationMetadata {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.rotate_mat
            .as_ref()
            .map(|inv_p| (inv_p as &dyn arrow_array::Array).deep_size_of_children(context))
            .unwrap_or(0)
            + self
                .fast_rotation_signs
                .as_ref()
                .map(|signs| signs.len())
                .unwrap_or(0)
    }
}

#[async_trait]
impl QuantizerMetadata for RabitQuantizationMetadata {
    fn buffer_index(&self) -> Option<u32> {
        match self.rotation_type {
            RQRotationType::Matrix => self.rotate_mat_position,
            RQRotationType::Fast => None,
        }
    }

    fn set_buffer_index(&mut self, index: u32) {
        self.rotate_mat_position = Some(index);
    }

    fn parse_buffer(&mut self, bytes: Bytes) -> Result<()> {
        if self.rotation_type != RQRotationType::Matrix {
            return Ok(());
        }
        debug_assert!(!bytes.is_empty());
        let codebook_tensor: pb::Tensor = pb::Tensor::decode(bytes)?;
        self.rotate_mat = Some(FixedSizeListArray::try_from(&codebook_tensor)?);
        if self.code_dim == 0 {
            self.code_dim = self
                .rotate_mat
                .as_ref()
                .map(|rotate_mat| rotate_mat.len() as u32)
                .unwrap_or(0);
        }
        Ok(())
    }

    fn extra_metadata(&self) -> Result<Option<Bytes>> {
        match self.rotation_type {
            RQRotationType::Matrix => {
                if let Some(inv_p) = &self.rotate_mat {
                    let inv_p_tensor = pb::Tensor::try_from(inv_p)?;
                    let mut bytes = BytesMut::new();
                    inv_p_tensor.encode(&mut bytes)?;
                    Ok(Some(bytes.freeze()))
                } else {
                    Ok(None)
                }
            }
            RQRotationType::Fast => Ok(None),
        }
    }

    async fn load(reader: &V1FileReader) -> Result<Self> {
        let metadata_str = reader
            .schema()
            .metadata
            .get(RABIT_METADATA_KEY)
            .ok_or(Error::index(format!(
                "Reading Rabit metadata: metadata key {} not found",
                RABIT_METADATA_KEY
            )))?;
        serde_json::from_str(metadata_str)
            .map_err(|_| Error::index(format!("Failed to parse index metadata: {}", metadata_str)))
    }
}

#[derive(Debug, Clone)]
pub struct RabitQuantizationStorage {
    metadata: RabitQuantizationMetadata,
    batch: RecordBatch,
    distance_type: DistanceType,

    // helper fields
    row_ids: UInt64Array,
    /// A directly constructed sign view can retain deleted slots. The Fast
    /// loader clears this after checking its translated partition layout.
    pub(in crate::vector) sign_rows_may_have_tombstones: bool,
    codes: FixedSizeListArray,
    add_factors: Float32Array,
    scale_factors: Float32Array,
    error_factors: Option<Float32Array>,
    // ex codes in the blocked kernel layout; always aliases the batch column
    // (legacy sequential batches are normalized at load, replacing the
    // sequential column with the repacked one, so rewrites emit the blocked
    // format).
    ex_codes: Option<FixedSizeListArray>,
    packed_ex_codes: Option<FixedSizeListArray>,
    ex_add_factors: Option<Float32Array>,
    ex_scale_factors: Option<Float32Array>,
    /// The 1-bit walk signs, with each row padded to a word boundary. On
    /// little-endian hosts, whole-word rows also back the batch's sign column.
    walk_signs: Option<ScalarBuffer<u64>>,
    /// Rows staged by [`VectorStore::with_centroid`] for the [`RQPairScorer`].
    pairs: Option<Arc<(RQPairScorer, RecordBatch)>>,
}

impl DeepSizeOf for RabitQuantizationStorage {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.metadata.deep_size_of_children(context)
            + self.batch.deep_size_of_children(context)
            + self
                .packed_ex_codes
                .as_ref()
                .map(|codes| (codes as &dyn Array).deep_size_of_children(context))
                .unwrap_or_default()
            + self
                .walk_signs
                .as_ref()
                .map_or(0, |signs| signs.deep_size_of_children(context))
            + self
                .pairs
                .as_ref()
                .map_or(0, |pairs| pairs.1.deep_size_of_children(context))
    }
}

impl RabitQuantizationStorage {
    fn code_dim(&self) -> usize {
        self.metadata.code_dim()
    }

    fn has_row_major_codes(&self) -> bool {
        self.walk_signs.is_some() && can_share_walk_signs(&self.codes)
    }

    fn residual_query_factor(&self, dist_q_c: f32) -> f32 {
        match self.distance_type {
            DistanceType::L2 | DistanceType::Cosine => dist_q_c,
            DistanceType::Dot => dist_q_c - 1.0,
            _ => unimplemented!(
                "RabitQ does not support distance type: {}",
                self.distance_type
            ),
        }
    }

    fn raw_query_factors(
        &self,
        dist_q_c: f32,
        rotated_query: &[f32],
        rotated_centroid: Option<&[f32]>,
    ) -> RabitQueryFactors {
        let gated = self.metadata.num_bits > 1 && self.error_factors.is_some();
        compute_raw_query_factors_impl(
            self.distance_type,
            gated,
            dist_q_c,
            rotated_query,
            rotated_centroid,
            false,
        )
    }

    fn raw_query_factors_canonical(
        &self,
        dist_q_c: f32,
        rotated_query: &[f32],
        rotated_centroid: Option<&[f32]>,
    ) -> RabitQueryFactors {
        let gated = self.metadata.num_bits > 1 && self.error_factors.is_some();
        compute_raw_query_factors_impl(
            self.distance_type,
            gated,
            dist_q_c,
            rotated_query,
            rotated_centroid,
            true,
        )
    }

    fn rotate_query_vector_canonical_into(
        &self,
        code_dim: usize,
        qr: &dyn Array,
        residual_centroid: Option<&dyn Array>,
        output: &mut [f32],
    ) {
        let mut input_f32 = crate::vector::canonical::array_to_f32_vec(qr)
            .expect("RabitQ query must be a float array");
        if let Some(centroid) = residual_centroid {
            let centroid_f32 = crate::vector::canonical::array_to_f32_vec(centroid)
                .expect("RabitQ centroid must be a float array");
            for (q, c) in input_f32.iter_mut().zip(centroid_f32.iter()) {
                *q -= *c;
            }
        }
        match self.metadata.rotation_type {
            RQRotationType::Matrix => {
                let rotate_mat = self
                    .metadata
                    .rotate_mat
                    .as_ref()
                    .expect("RabitQ dense rotation metadata not loaded");
                let dim = input_f32.len();
                let mut mat_row = Vec::with_capacity(rotate_mat.value_length() as usize);
                for (r, dst) in output.iter_mut().take(code_dim).enumerate() {
                    crate::vector::canonical::fsl_row_to_f32_buf(rotate_mat, r, &mut mat_row)
                        .expect("RabitQ rotation matrix must be float");
                    *dst = crate::vector::canonical::canonical_dot_f32_x8_no_fma(
                        &mat_row[..dim],
                        &input_f32[..dim],
                    );
                }
            }
            RQRotationType::Fast => {
                let signs = self
                    .metadata
                    .fast_rotation_signs
                    .as_ref()
                    .expect("RabitQ fast rotation metadata not loaded");
                let copy_len = input_f32.len().min(code_dim);
                output[..copy_len].copy_from_slice(&input_f32[..copy_len]);
                if copy_len < code_dim {
                    output[copy_len..code_dim].fill(0.0);
                }
                apply_fast_rotation_in_place(&mut output[..code_dim], signs);
            }
        }
    }

    fn distance_calculator_from_parts<'a>(
        &'a self,
        parts: RabitDistCalculatorParts<'a>,
    ) -> RabitDistCalculator<'a> {
        let RabitDistCalculatorParts {
            dim,
            dist_table,
            ex_query,
            sum_q,
            query_factors,
            approx_mode,
            raw_query,
        } = parts;
        let ex_code_len = self
            .ex_codes
            .as_ref()
            .map(|codes| codes.value_length() as usize)
            .unwrap_or_default();
        let ex_codes = self
            .ex_codes
            .as_ref()
            .map(|codes| codes.values().as_primitive::<UInt8Type>().values().as_ref());
        let packed_ex_codes = self
            .packed_ex_codes
            .as_ref()
            .map(|codes| codes.values().as_primitive::<UInt8Type>().values().as_ref());
        let mut calculator = RabitDistCalculator::new(
            dim,
            self.metadata.num_bits,
            self.metadata.query_estimator,
            dist_table,
            ex_query,
            sum_q,
            self.codes.values().as_primitive::<UInt8Type>().values(),
            ex_codes,
            ex_code_len,
            self.add_factors.values(),
            self.scale_factors.values(),
            self.error_factors
                .as_ref()
                .map(|factors| factors.values().as_ref()),
            self.ex_add_factors
                .as_ref()
                .map(|factors| factors.values().as_ref()),
            self.ex_scale_factors
                .as_ref()
                .map(|factors| factors.values().as_ref()),
            packed_ex_codes,
            query_factors.add,
            query_factors.error,
            approx_mode,
        );
        calculator.add_factor_scale = query_factors.add_scale;
        calculator.add_factor_offset = query_factors.add_offset;
        calculator.has_row_major_codes = self.has_row_major_codes();
        if self.sign_rows_may_have_tombstones {
            calculator.sign_row_ids = Some(self.row_ids.values());
        }
        calculator.with_raw_query_context(raw_query)
    }

    fn rotate_query_vector(&self, code_dim: usize, qr: &dyn Array) -> Vec<f32> {
        let mut output = vec![0.0f32; code_dim];
        self.rotate_query_vector_into(code_dim, qr, None, &mut output);
        output
    }

    fn rotate_query_vector_into(
        &self,
        code_dim: usize,
        qr: &dyn Array,
        residual_centroid: Option<&dyn Array>,
        output: &mut [f32],
    ) {
        debug_assert_eq!(output.len(), code_dim);
        self.metadata
            .rotate_vector_with_residual_into(qr, residual_centroid, output);
    }

    fn rotate_query_vector_dense_into<T: ArrowFloatType>(
        rotate_mat: &FixedSizeListArray,
        qr: &dyn Array,
        residual_centroid: Option<&dyn Array>,
        output: &mut [f32],
    ) where
        T::Native: AsPrimitive<f32> + Dot + Sub<Output = T::Native>,
    {
        let d = qr.len();
        let code_dim = rotate_mat.len();
        debug_assert_eq!(output.len(), code_dim);
        let rotate_mat = rotate_mat
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice();

        let qr = qr
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice();

        if let Some(residual_centroid) = residual_centroid {
            let residual_centroid = residual_centroid
                .as_any()
                .downcast_ref::<T::ArrayType>()
                .unwrap()
                .as_slice();
            debug_assert_eq!(residual_centroid.len(), d);
            for (chunk, out) in rotate_mat.chunks_exact(code_dim).zip(output.iter_mut()) {
                let mut sum = 0.0;
                for idx in 0..d {
                    let residual = qr[idx] - residual_centroid[idx];
                    sum += chunk[idx].as_() * residual.as_();
                }
                *out = sum;
            }
        } else {
            rotate_mat
                .chunks_exact(code_dim)
                .zip(output.iter_mut())
                .for_each(|(chunk, out)| {
                    *out = lance_linalg::distance::dot(&chunk[..d], qr);
                });
        }
    }

    fn rotate_query_vector_fast_into<T: ArrowFloatType>(
        signs: &[u8],
        qr: &dyn Array,
        residual_centroid: Option<&dyn Array>,
        output: &mut [f32],
    ) where
        T::Native: AsPrimitive<f32> + Sub<Output = T::Native>,
    {
        let qr = qr
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .unwrap()
            .as_slice();

        if let Some(residual_centroid) = residual_centroid {
            let residual_centroid = residual_centroid
                .as_any()
                .downcast_ref::<T::ArrayType>()
                .unwrap()
                .as_slice();
            let input_len = qr.len().min(output.len());
            debug_assert!(residual_centroid.len() >= input_len);
            for idx in 0..input_len {
                output[idx] = (qr[idx] - residual_centroid[idx]).as_();
            }
            if input_len < output.len() {
                output[input_len..].fill(0.0);
            }
            apply_fast_rotation_in_place(output, signs);
        } else {
            apply_fast_rotation(qr, output, signs);
        }
    }

    fn rotate_query_vector_fast_f32_into(
        signs: &[u8],
        qr: &dyn Array,
        residual_centroid: Option<&dyn Array>,
        output: &mut [f32],
    ) {
        let qr = qr.as_any().downcast_ref::<Float32Array>().unwrap().values();

        if let Some(residual_centroid) = residual_centroid {
            let residual_centroid = residual_centroid
                .as_any()
                .downcast_ref::<Float32Array>()
                .unwrap()
                .values();
            copy_subtract_f32(qr, residual_centroid, output);
            apply_fast_rotation_in_place(output, signs);
        } else {
            apply_fast_rotation(qr, output, signs);
        }
    }
}

#[inline]
fn copy_subtract_f32(lhs: &[f32], rhs: &[f32], output: &mut [f32]) {
    let input_len = lhs.len().min(output.len());
    debug_assert!(rhs.len() >= input_len);

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "loongarch64"
    ))]
    let simd_len = input_len / f32x16::LANES * f32x16::LANES;
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "loongarch64"
    )))]
    let simd_len = 0;

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "loongarch64"
    ))]
    for idx in (0..simd_len).step_by(f32x16::LANES) {
        let lhs = f32x16::from(&lhs[idx..]);
        let rhs = f32x16::from(&rhs[idx..]);
        let result = lhs - rhs;
        // SAFETY: simd_len rounds down the shared input/output bound to whole
        // f32x16 vectors, so this store stays within the exclusive output slice.
        unsafe {
            result.store_unaligned(output.as_mut_ptr().add(idx));
        }
    }

    for idx in simd_len..input_len {
        output[idx] = lhs[idx] - rhs[idx];
    }
    if input_len < output.len() {
        output[input_len..].fill(0.0);
    }
}

/// Physical offset of the first live row whose compacted live index is `>= live_simd`
/// (`live_count - live_count % BATCH_SIZE`). Matches the eager FRI reader's
/// SIMD/scalar boundary without unpacking or repacking codes.
#[inline]
fn live_simd_cutoff(row_ids: &[u64], n: usize, simd_len: usize, has_tombstones: bool) -> usize {
    if !has_tombstones {
        return simd_len;
    }
    let live_count = row_ids
        .iter()
        .take(n)
        .filter(|&&id| id != RowAddress::TOMBSTONE_ROW)
        .count();
    if live_count == n {
        return simd_len;
    }
    let live_simd = live_count - (live_count % BATCH_SIZE);
    if live_simd == 0 {
        return 0;
    }
    let mut seen = 0usize;
    for (offset, &rid) in row_ids.iter().take(n).enumerate() {
        if rid != RowAddress::TOMBSTONE_ROW {
            if seen == live_simd {
                return offset;
            }
            seen += 1;
        }
    }
    n
}

#[inline]
fn normal_quantized_ip(
    codes: &[u8],
    id: usize,
    n: usize,
    code_len: usize,
    dist_table: &[u8],
    range: f32,
    sum_min: f32,
) -> f32 {
    let sum: u32 = get_rq_code(codes, id, n, code_len)
        .enumerate()
        .map(|(byte, code)| {
            u32::from(dist_table[byte * 32 + usize::from(code & 15)])
                + u32::from(dist_table[byte * 32 + 16 + usize::from(code >> 4)])
        })
        .sum();
    (sum as f32) * range + sum_min
}

/// Encode a non-NaN `f32` into a `u32` whose unsigned ordering matches `f32`
/// ordering, enabling lock-free `AtomicU32::fetch_min` for shared top-k bounds
/// across parallel scoring shards (including negative Dot/Cosine distances).
#[inline]
pub fn f32_to_ordered_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Inverse of [`f32_to_ordered_u32`].
#[inline]
pub fn ordered_u32_to_f32(bits: u32) -> f32 {
    let raw = if bits & 0x8000_0000 != 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    };
    f32::from_bits(raw)
}

#[inline]
fn compute_raw_query_factors(
    distance_type: DistanceType,
    gated: bool,
    dist_q_c: f32,
    rotated_query: &[f32],
    rotated_centroid: Option<&[f32]>,
) -> RabitQueryFactors {
    compute_raw_query_factors_impl(
        distance_type,
        gated,
        dist_q_c,
        rotated_query,
        rotated_centroid,
        false,
    )
}

fn compute_raw_query_factors_impl(
    distance_type: DistanceType,
    gated: bool,
    dist_q_c: f32,
    rotated_query: &[f32],
    rotated_centroid: Option<&[f32]>,
    canonical: bool,
) -> RabitQueryFactors {
    match distance_type {
        DistanceType::L2 | DistanceType::Cosine => RabitQueryFactors {
            add_scale: 1.0,
            add_offset: 0.0,
            add: if distance_type == DistanceType::Cosine {
                dist_q_c - 1.0
            } else {
                dist_q_c
            },
            error: if gated { dist_q_c.max(0.0).sqrt() } else { 0.0 },
        },
        DistanceType::Dot => {
            let (ip, alpha) = rotated_centroid.map_or((1.0 - dist_q_c, 0.0), |c| {
                let (ip, norm_square) = if canonical {
                    (
                        crate::vector::canonical::canonical_dot_f32_x8_no_fma(rotated_query, c),
                        crate::vector::canonical::canonical_dot_f32_x8_no_fma(c, c),
                    )
                } else {
                    (dot(rotated_query, c), dot(c, c))
                };
                let alpha = ip / norm_square;
                (ip, if alpha.is_finite() { alpha } else { 0.0 })
            });
            RabitQueryFactors {
                add_scale: alpha,
                add_offset: 1.0,
                add: 1.0 - ip,
                error: if gated {
                    let norm_square: f64 = if let Some(c) = rotated_centroid {
                        let (query_blocks, query_tail) = rotated_query.as_chunks::<8>();
                        let (centroid_blocks, centroid_tail) = c.as_chunks::<8>();
                        let mut sums = [0.0f64; 8];
                        for (query, centroid) in query_blocks.iter().zip(centroid_blocks) {
                            for lane in 0..8 {
                                let residual =
                                    query[lane] as f64 - alpha as f64 * centroid[lane] as f64;
                                sums[lane] += residual * residual;
                            }
                        }
                        let tail: f64 = query_tail
                            .iter()
                            .zip(centroid_tail)
                            .map(|(&q, &c)| (q as f64 - alpha as f64 * c as f64).powi(2))
                            .sum();
                        sums.into_iter().sum::<f64>() + tail
                    } else {
                        rotated_query.iter().map(|&q| (q as f64).powi(2)).sum()
                    };
                    let norm = norm_square.sqrt();
                    let rounded = norm as f32;
                    if (rounded as f64) < norm {
                        rounded.next_up()
                    } else {
                        rounded
                    }
                } else {
                    0.0
                },
            }
        }
        _ => unimplemented!("RabitQ does not support distance type: {}", distance_type),
    }
}

struct RabitQueryFactors {
    add_scale: f32,
    add_offset: f32,
    add: f32,
    error: f32,
}

/// A stored row, scored against its partition by the [`RQPairScorer`] kernel.
struct PairAnchor<'a> {
    kernel: RQKernel<'a>,
    row: usize,
}

struct RabitDistCalculatorParts<'a> {
    dim: usize,
    dist_table: Cow<'a, [f32]>,
    ex_query: Cow<'a, [f32]>,
    sum_q: f32,
    query_factors: RabitQueryFactors,
    approx_mode: ApproxMode,
    /// Set when `dist_table` is borrowed from a per-query raw-query context,
    /// which also memoizes the FastScan LUT quantized from it.
    raw_query: Option<&'a RabitRawQueryContext>,
}

/// Loop-invariant inputs of the raw-query multi-bit top-k scans: the row
/// count, the resolved ex-code state for exact reranking, and the query
/// bounds.
struct RawQueryTopkContext<'a> {
    n: usize,
    k: usize,
    ex_bits: u8,
    ex_codes: &'a [u8],
    ex_add_factors: &'a [f32],
    ex_scale_factors: &'a [f32],
    query_lower_bound: f32,
    query_upper_bound: f32,
}

/// Consume selected offsets in storage order, returning one eligibility word
/// for the current group. A full contiguous group only needs its last offset
/// checked because the caller proved the offsets strictly increasing.
fn take_eligible_lanes(offsets: &mut &[u32], group: usize) -> u16 {
    let end = (group + 1) * PRUNE_LANES;
    if offsets
        .get(PRUNE_LANES - 1)
        .is_some_and(|&id| (id as usize) < end)
    {
        *offsets = &offsets[PRUNE_LANES..];
        return u16::MAX;
    }
    let mut lanes = 0;
    while let Some((&id, rest)) = offsets.split_first() {
        if id as usize >= end {
            break;
        }
        lanes |= 1 << (id as usize % PRUNE_LANES);
        *offsets = rest;
    }
    lanes
}

/// Pick the query slice the ex-dot kernels consume: the rotated query itself
/// when the dim is block-aligned, otherwise a zero-padded copy.
fn kernel_query<'a>(rotated_query: &'a [f32], padded: &'a [f32]) -> &'a [f32] {
    if rotated_query.len().is_multiple_of(EX_DOT_BLOCK_DIMS) {
        rotated_query
    } else {
        padded
    }
}

pub struct RabitDistCalculator<'a> {
    dim: usize,
    num_bits: u8,
    query_estimator: RabitQueryEstimator,
    // n * d / 8 binary-code bytes, in row-major order when shared with the walk
    codes: &'a [u8],
    has_row_major_codes: bool,
    // per-row ex codes in the blocked kernel layout
    ex_codes: Option<&'a [u8]>,
    // bytes per ex-code row; legacy rows for layout-compatible widths may be
    // shorter than the blocked size, which the kernels treat as zero padding
    ex_code_len: usize,
    // this is a flattened 2D array of size d/4 * 16,
    // we split the query codes into d/4 chunks, each chunk is with 4 elements,
    // then dist_table[i][j] is the distance between the i-th query code and the code j
    dist_table: Cow<'a, [f32]>,
    // the rotated query, zero-padded to a 64-dim multiple when needed; also
    // the source for the FastScan ex LUT on the legacy bypass path
    ex_query: Cow<'a, [f32]>,
    ex_dot: Option<Kernel<ExDotKernelFn>>,
    add_factors: &'a [f32],
    scale_factors: &'a [f32],
    error_factors: Option<&'a [f32]>,
    ex_add_factors: Option<&'a [f32]>,
    ex_scale_factors: Option<&'a [f32]>,
    packed_ex_codes: Option<&'a [u8]>,
    query_factor: f32,
    query_error: f32,
    add_factor_scale: f32,
    add_factor_offset: f32,
    approx_mode: ApproxMode,
    /// Per-query context that owns `dist_table` and memoizes its FastScan LUT.
    raw_query: Option<&'a RabitRawQueryContext>,

    // A sign-only view keeps FRI tombstones in physical positions. Their
    // removal by the eager reader changes which live rows use scalar tails.
    sign_row_ids: Option<&'a [u64]>,
    sum_q: f32,
    sqrt_d: f32,
    /// Set by `dist_calculator_from_id`: distances between two codes.
    pair: Option<PairAnchor<'a>>,
    /// Set by `graph_dist_calculator`: the 1-bit walk, whose scores `rerank` replaces.
    walk: Option<OneBitWalk<'a>>,
}

impl<'a> RabitDistCalculator<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        num_bits: u8,
        query_estimator: RabitQueryEstimator,
        dist_table: Cow<'a, [f32]>,
        ex_query: Cow<'a, [f32]>,
        sum_q: f32,
        codes: &'a [u8],
        ex_codes: Option<&'a [u8]>,
        ex_code_len: usize,
        add_factors: &'a [f32],
        scale_factors: &'a [f32],
        error_factors: Option<&'a [f32]>,
        ex_add_factors: Option<&'a [f32]>,
        ex_scale_factors: Option<&'a [f32]>,
        packed_ex_codes: Option<&'a [u8]>,
        query_factor: f32,
        query_error: f32,
        approx_mode: ApproxMode,
    ) -> Self {
        let ex_dot = (num_bits > 1).then(|| ex_dot_kernel(num_bits - 1));
        Self {
            dim,
            num_bits,
            query_estimator,
            codes,
            has_row_major_codes: false,
            ex_codes,
            ex_code_len,
            dist_table,
            ex_query,
            ex_dot,
            add_factors,
            scale_factors,
            error_factors,
            ex_add_factors,
            ex_scale_factors,
            packed_ex_codes,
            query_factor,
            query_error,
            approx_mode,
            add_factor_scale: 1.0,
            add_factor_offset: 0.0,
            raw_query: None,
            sign_row_ids: None,
            sqrt_d: (dim as f32 * num_bits as f32).sqrt(),
            sum_q,
            pair: None,
            walk: None,
        }
    }

    /// Attach the per-query context that `dist_table` was borrowed from, so the
    /// FastScan LUT is quantized once per query instead of once per partition.
    pub fn with_raw_query_context(mut self, raw_query: Option<&'a RabitRawQueryContext>) -> Self {
        self.raw_query = raw_query;
        self
    }

    /// Switch multi-bit ex-code scoring to the portable non-FMA scalar kernel
    /// for cross-ISA bit-identical pagination (`CanonicalF32x8NoFma`).
    pub fn with_canonical_scalar(mut self) -> Self {
        self.ex_dot = (self.num_bits > 1).then(|| ex_dot_scalar_kernel(self.num_bits - 1));
        self
    }

    /// Construct a zero-copy calculator directly from borrowed code-only and
    /// resident-store slices, bypassing `RecordBatch`, `StoreRows`, and
    /// `RabitQuantizationMetadata` cloning on warm hits.
    #[allow(clippy::too_many_arguments)]
    pub fn from_native_raw_query(
        metadata: &'a RabitQuantizationMetadata,
        distance_type: DistanceType,
        raw_query: &'a RabitRawQueryContext,
        dist_q_c: f32,
        rotated_centroid: Option<&'a [f32]>,
        codes: &'a [u8],
        ex_codes: Option<&'a [u8]>,
        ex_code_len: usize,
        add_factors: &'a [f32],
        scale_factors: &'a [f32],
        error_factors: Option<&'a [f32]>,
        ex_add_factors: Option<&'a [f32]>,
        ex_scale_factors: Option<&'a [f32]>,
        approx_mode: ApproxMode,
    ) -> Self {
        let distance_type = match (metadata.query_estimator, distance_type) {
            (RabitQueryEstimator::RawQuery, DistanceType::Cosine) => DistanceType::L2,
            _ => distance_type,
        };
        let gated = metadata.num_bits > 1 && error_factors.is_some();
        let query_factors = compute_raw_query_factors(
            distance_type,
            gated,
            dist_q_c,
            &raw_query.rotated_query,
            rotated_centroid,
        );
        let ex_query = Cow::Borrowed(kernel_query(&raw_query.rotated_query, &raw_query.ex_query));
        let mut calc = Self::new(
            raw_query.code_dim,
            metadata.num_bits,
            metadata.query_estimator,
            Cow::Borrowed(raw_query.dist_table()),
            ex_query,
            raw_query.sum_q,
            codes,
            ex_codes,
            ex_code_len,
            add_factors,
            scale_factors,
            error_factors,
            ex_add_factors,
            ex_scale_factors,
            None,
            query_factors.add,
            query_factors.error,
            approx_mode,
        );
        calc.add_factor_scale = query_factors.add_scale;
        calc.add_factor_offset = query_factors.add_offset;
        calc.with_raw_query_context(Some(raw_query))
    }

    /// Score a `BATCH_SIZE`-aligned sub-range `[row_range.start, row_range.end)`
    /// of a native packed raw-query partition directly into `res`, optionally
    /// sharing the global `k`-th distance threshold across parallel shards via
    /// `shared_max_dist` (encoded with [`f32_to_ordered_u32`]).
    ///
    /// Supports `ApproxMode::Normal`, `ApproxMode::Fast`, and
    /// `ApproxMode::Accurate`, optional `RowAddrMask` prefiltering, and in-place
    /// FRI tombstone skipping (`has_tombstones`).
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_topk_range_with_scratch(
        &self,
        row_range: Range<usize>,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_ids: &[u64],
        mask: Option<&RowAddrMask>,
        has_tombstones: bool,
        shared_max_dist: Option<&AtomicU32>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        quantized_dists_table: &mut Vec<u8>,
    ) {
        let code_len = rabit_binary_code_bytes(self.dim);
        let n = self.codes.len() / code_len;
        let range_start = row_range.start.min(n);
        let range_end = row_range.end.min(n);
        if k == 0 || range_start >= range_end {
            return;
        }
        debug_assert_eq!(range_start % BATCH_SIZE, 0);
        debug_assert!(range_end == n || range_end.is_multiple_of(BATCH_SIZE));

        let simd_len = n - (n % BATCH_SIZE);
        let simd_end = range_end.min(simd_len);
        let simd_cutoff = live_simd_cutoff(row_ids, n, simd_len, has_tombstones);
        let query_lower = lower_bound.unwrap_or(f32::MIN);
        let query_upper = upper_bound.unwrap_or(f32::MAX);

        let resolve_row_id = |id: usize| -> Option<u64> {
            let rid = row_ids[id];
            if has_tombstones && rid == RowAddress::TOMBSTONE_ROW {
                return None;
            }
            Some(rid)
        };

        let load_shared_bound = || -> Option<f32> {
            let shared = shared_max_dist?;
            let val = ordered_u32_to_f32(shared.load(Ordering::Relaxed));
            val.is_finite().then_some(val)
        };
        let publish_shared_bound = |d: f32| {
            if let Some(shared) = shared_max_dist
                && d.is_finite()
            {
                shared.fetch_min(f32_to_ordered_u32(d), Ordering::Relaxed);
            }
        };

        // Fast mode: binary sign-only scoring in 256-row L1 tiles without
        // touching ex-codes at all.
        if self.approx_mode == ApproxMode::Fast || self.num_bits <= 1 {
            let memo = self.raw_query.map(|rq| rq.normal_lut());
            let (dist_table, num_tables, dequant) = match memo {
                Some(lut) => (lut.table.as_slice(), lut.num_tables, lut.dequant),
                None => {
                    let dequant = quantize_dist_table_into(&self.dist_table, quantized_dists_table);
                    (
                        quantized_dists_table.as_slice(),
                        quantized_dists_table.len() / SEGMENT_NUM_CODES,
                        dequant,
                    )
                }
            };
            let affine = match dequant {
                DistTableDequant::Affine { qmin, qmax } => {
                    Some(((qmax - qmin) / 255.0, num_tables as f32 * qmin))
                }
                DistTableDequant::Exact => None,
            };
            let is_wide = code_len > simd::dist_table::SAFE_U16_CODE_LEN;
            let mut max_dist = res.peek().map(|node| node.dist);
            let mut shared_bound = load_shared_bound().map(OrderedFloat);
            let mut push_fast =
                |id: usize, binary_ip: f32, shared_bound: &mut Option<OrderedFloat>| {
                    let is_heap_full = res.len() >= k;
                    if !is_heap_full && shared_bound.is_none() {
                        // No distance threshold yet: check row validity/mask before
                        // loading add_factors/scale_factors so 0-hit partitions and
                        // large-k scans that never fill the heap pay no extra work.
                        let Some(rid) = resolve_row_id(id) else {
                            return;
                        };
                        if mask.is_some_and(|m| !m.selected(rid)) {
                            return;
                        }
                        let dist = self.raw_query_binary_distance(id, binary_ip);
                        if dist < query_lower || dist >= query_upper {
                            return;
                        }
                        res.push(OrderedNode::new(rid, OrderedFloat(dist)));
                        if res.len() < k {
                            return;
                        }
                        max_dist = res.peek().map(|node| node.dist);
                        if shared_max_dist.is_some()
                            && let Some(md) = max_dist
                            && md.0.is_finite()
                        {
                            publish_shared_bound(md.0);
                            *shared_bound = Some(md);
                        }
                        return;
                    }
                    let dist = self.raw_query_binary_distance(id, binary_ip);
                    if dist < query_lower || dist >= query_upper {
                        return;
                    }
                    let dist = OrderedFloat(dist);
                    if is_heap_full && !max_dist.is_some_and(|md| md > dist) {
                        return;
                    }
                    if shared_bound.is_some_and(|sb| dist > sb) {
                        return;
                    }
                    let Some(rid) = resolve_row_id(id) else {
                        return;
                    };
                    if mask.is_some_and(|m| !m.selected(rid)) {
                        return;
                    }
                    if !is_heap_full {
                        res.push(OrderedNode::new(rid, dist));
                        if res.len() < k {
                            return;
                        }
                    } else if let Some(mut top) = res.peek_mut() {
                        top.id = rid;
                        top.dist = dist;
                    }
                    max_dist = res.peek().map(|node| node.dist);
                    if shared_max_dist.is_some()
                        && let Some(md) = max_dist
                        && md.0.is_finite()
                        && shared_bound.is_none_or(|sb| md < sb)
                    {
                        publish_shared_bound(md.0);
                        *shared_bound = Some(md);
                    }
                };
            if let Some((range, sum_min)) = affine {
                const TILE_ROWS: usize = 256;
                let mut tile_u16 = [std::mem::MaybeUninit::<u16>::uninit(); TILE_ROWS];
                let mut tile_u32 = [std::mem::MaybeUninit::<u32>::uninit(); TILE_ROWS];
                let mut tile_start = range_start;
                while tile_start < simd_end {
                    shared_bound = load_shared_bound().map(OrderedFloat);
                    let tile_len = (simd_end - tile_start).min(TILE_ROWS);
                    let tile_codes =
                        &self.codes[tile_start * code_len..(tile_start + tile_len) * code_len];
                    if is_wide {
                        simd::dist_table::sum_4bit_dist_table_u32_uninit(
                            tile_len,
                            code_len,
                            tile_codes,
                            dist_table,
                            &mut tile_u32[..tile_len],
                        );
                        // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                        // elements. MaybeUninit has the element's layout and alignment;
                        // the stack buffer remains live and is not mutated while borrowed.
                        let q_slice = unsafe {
                            std::slice::from_raw_parts(tile_u32.as_ptr().cast::<u32>(), tile_len)
                        };
                        for (off, &q) in q_slice.iter().enumerate() {
                            let id = tile_start + off;
                            let bip = if id < simd_cutoff {
                                (q as f32) * range + sum_min
                            } else {
                                self.binary_ip(id, code_len)
                            };
                            push_fast(id, bip, &mut shared_bound);
                        }
                    } else {
                        simd::dist_table::sum_4bit_dist_table_uninit(
                            tile_len,
                            code_len,
                            tile_codes,
                            dist_table,
                            &mut tile_u16[..tile_len],
                        );
                        // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                        // elements. MaybeUninit has the element's layout and alignment;
                        // the stack buffer remains live and is not mutated while borrowed.
                        let q_slice = unsafe {
                            std::slice::from_raw_parts(tile_u16.as_ptr().cast::<u16>(), tile_len)
                        };
                        for (off, &q) in q_slice.iter().enumerate() {
                            let id = tile_start + off;
                            let bip = if id < simd_cutoff {
                                (q as f32) * range + sum_min
                            } else {
                                self.binary_ip(id, code_len)
                            };
                            push_fast(id, bip, &mut shared_bound);
                        }
                    }
                    tile_start += tile_len;
                }
                shared_bound = load_shared_bound().map(OrderedFloat);
                for id in simd_end..range_end {
                    let bip = if id < simd_cutoff {
                        normal_quantized_ip(self.codes, id, n, code_len, dist_table, range, sum_min)
                    } else {
                        self.binary_ip(id, code_len)
                    };
                    push_fast(id, bip, &mut shared_bound);
                }
            } else {
                for id in range_start..range_end {
                    if (id - range_start) & 255 == 0 {
                        shared_bound = load_shared_bound().map(OrderedFloat);
                    }
                    push_fast(id, self.binary_ip(id, code_len), &mut shared_bound);
                }
            }
            return;
        }

        // Multi-bit Normal or Accurate mode with lower-bound pruning.
        let ctx = self.raw_query_topk_parameters(k, lower_bound, upper_bound, n);
        let scale_factors = &self.scale_factors[..n];
        let add_factors = &self.add_factors[..n];
        let error_factors = &self
            .error_factors
            .expect("raw-query lower-bound gating requires error factors")[..n];
        let lower_bound_of = |id: usize, binary_ip: f32| {
            self.raw_query_binary_distance(id, binary_ip) - error_factors[id] * self.query_error
        };
        let terms = ScaledLowerBoundTerms {
            half_sum_q: 0.5 * self.sum_q,
            add_factor_scale: self.add_factor_scale,
            add_factor_offset: self.add_factor_offset,
            query_factor: self.query_factor,
            query_error: self.query_error,
        };
        let prune_masks = scaled_prune_mask_kernel();
        let mut max_dist = res.peek().map(|node| node.dist);
        let mut counters = RabitPruneCounters::default();

        // Sparse filtered fast path for Normal mode when prefilter selects a
        // small subset of rows in `row_range` (avoids full FastScan over dead rows).
        if self.approx_mode == ApproxMode::Normal
            && let Some(mask) = mask
            && let Some(raw_query) = self.raw_query
            && let DistTableDequant::Affine { qmin, qmax } = raw_query.normal_lut().dequant
        {
            let range_len = range_end - range_start;
            let mut selected_ids = Vec::new();
            let mut sparse_ok = true;
            let sparse_limit = (range_len / 16).max(16);
            for id in range_start..range_end {
                let Some(rid) = resolve_row_id(id) else {
                    continue;
                };
                if mask.selected(rid) {
                    if selected_ids.len() >= sparse_limit {
                        sparse_ok = false;
                        break;
                    }
                    selected_ids.push((id, rid));
                }
            }
            if sparse_ok {
                let lut = raw_query.normal_lut();
                let range = (qmax - qmin) / 255.0;
                let sum_min = lut.num_tables as f32 * qmin;
                for &(id, rid) in &selected_ids {
                    counters.candidates += 1;
                    let binary_ip = if id < simd_cutoff {
                        if id < simd_len {
                            let q_sum = compute_single_rq_quantized_ip(
                                self.codes, id, code_len, &lut.table,
                            );
                            (q_sum as f32) * range + sum_min
                        } else {
                            normal_quantized_ip(
                                self.codes, id, n, code_len, &lut.table, range, sum_min,
                            )
                        }
                    } else {
                        self.binary_ip(id, code_len)
                    };
                    let lb = lower_bound_of(id, binary_ip);
                    if let Some(sb) = load_shared_bound()
                        && lb >= sb
                    {
                        counters.pruned_heap += 1;
                        continue;
                    }
                    let prev_max = max_dist;
                    self.accumulate_raw_query_multi_bit_row(
                        &ctx,
                        id,
                        || Some(rid),
                        binary_ip,
                        lb,
                        res,
                        &mut max_dist,
                        &mut counters,
                    );
                    if res.len() >= k
                        && max_dist != prev_max
                        && let Some(md) = max_dist
                    {
                        publish_shared_bound(md.0);
                    }
                }
                record_rabit_prune_stats(&counters);
                return;
            }
        }

        // Resolve FastScan LUT for Normal vs Accurate mode.
        let is_accurate = self.approx_mode == ApproxMode::Accurate;
        let (dist_table, range, sum_min, is_exact_lut) = if is_accurate {
            if let Some(rq) = self.raw_query {
                let lut = rq.accurate_lut();
                match lut.dequant {
                    DistTableDequant::Affine { qmin, qmax } => (
                        lut.table.as_slice(),
                        (qmax - qmin) / u16::MAX as f32,
                        lut.num_tables as f32 * qmin,
                        false,
                    ),
                    DistTableDequant::Exact => (&[][..], 0.0, 0.0, true),
                }
            } else {
                (&[][..], 0.0, 0.0, true)
            }
        } else if let Some(rq) = self.raw_query {
            let lut = rq.normal_lut();
            match lut.dequant {
                DistTableDequant::Affine { qmin, qmax } => (
                    lut.table.as_slice(),
                    (qmax - qmin) / 255.0,
                    lut.num_tables as f32 * qmin,
                    false,
                ),
                DistTableDequant::Exact => (&[][..], 0.0, 0.0, true),
            }
        } else {
            let dequant = quantize_dist_table_into(&self.dist_table, quantized_dists_table);
            match dequant {
                DistTableDequant::Affine { qmin, qmax } => (
                    quantized_dists_table.as_slice(),
                    (qmax - qmin) / 255.0,
                    (quantized_dists_table.len() / SEGMENT_NUM_CODES) as f32 * qmin,
                    false,
                ),
                DistTableDequant::Exact => (&[][..], 0.0, 0.0, true),
            }
        };

        let compute_eligible = |global_off: usize, count: usize| -> u16 {
            if mask.is_none() && !has_tombstones {
                return if count == PRUNE_LANES {
                    u16::MAX
                } else {
                    ((1u32 << count) - 1) as u16
                };
            }
            let mut bits = 0u16;
            for lane in 0..count {
                let rid = row_ids[global_off + lane];
                if has_tombstones && rid == RowAddress::TOMBSTONE_ROW {
                    continue;
                }
                if mask.is_some_and(|m| !m.selected(rid)) {
                    continue;
                }
                bits |= 1u16 << lane;
            }
            bits
        };

        let is_wide = code_len > simd::dist_table::SAFE_U16_CODE_LEN;
        const TILE_ROWS: usize = 256;
        let mut tile_u16 = [std::mem::MaybeUninit::<u16>::uninit(); TILE_ROWS];
        let mut tile_u32 = [std::mem::MaybeUninit::<u32>::uninit(); TILE_ROWS];
        let mut tile_f32 = [0.0f32; TILE_ROWS];

        let mut tile_start = range_start;
        while tile_start < simd_end {
            let tile_len = (simd_end - tile_start).min(TILE_ROWS);
            let tile_codes = &self.codes[tile_start * code_len..(tile_start + tile_len) * code_len];
            if is_exact_lut {
                for (off, dst) in tile_f32.iter_mut().enumerate().take(tile_len) {
                    *dst = self.binary_ip(tile_start + off, code_len);
                }
            } else if is_accurate {
                simd::dist_table::sum_4bit_hacc_dist_table_uninit(
                    tile_len,
                    code_len,
                    tile_codes,
                    dist_table,
                    &mut tile_u32[..tile_len],
                );
                // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                // elements. MaybeUninit has the element's layout and alignment;
                // the stack buffer remains live and is not mutated while borrowed.
                let q_slice = unsafe {
                    std::slice::from_raw_parts(tile_u32.as_ptr().cast::<u32>(), tile_len)
                };
                dequant_u32_to_f32(q_slice, range, sum_min, &mut tile_f32[..tile_len]);
            } else if is_wide {
                simd::dist_table::sum_4bit_dist_table_u32_uninit(
                    tile_len,
                    code_len,
                    tile_codes,
                    dist_table,
                    &mut tile_u32[..tile_len],
                );
                // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                // elements. MaybeUninit has the element's layout and alignment;
                // the stack buffer remains live and is not mutated while borrowed.
                let q_slice = unsafe {
                    std::slice::from_raw_parts(tile_u32.as_ptr().cast::<u32>(), tile_len)
                };
                dequant_u32_to_f32(q_slice, range, sum_min, &mut tile_f32[..tile_len]);
            } else {
                simd::dist_table::sum_4bit_dist_table_uninit(
                    tile_len,
                    code_len,
                    tile_codes,
                    dist_table,
                    &mut tile_u16[..tile_len],
                );
                // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                // elements. MaybeUninit has the element's layout and alignment;
                // the stack buffer remains live and is not mutated while borrowed.
                let q_slice = unsafe {
                    std::slice::from_raw_parts(tile_u16.as_ptr().cast::<u16>(), tile_len)
                };
                dequant_u16_to_f32(q_slice, range, sum_min, &mut tile_f32[..tile_len]);
            }
            if !is_exact_lut && tile_start + tile_len > simd_cutoff {
                let adj_start = simd_cutoff.saturating_sub(tile_start);
                for (off, dst) in tile_f32
                    .iter_mut()
                    .enumerate()
                    .take(tile_len)
                    .skip(adj_start)
                {
                    let id = tile_start + off;
                    if !has_tombstones || row_ids[id] != RowAddress::TOMBSTONE_ROW {
                        *dst = self.binary_ip(id, code_len);
                    }
                }
            }

            let mut shared_bound = load_shared_bound();
            let groups_in_tile = tile_len / PRUNE_LANES;
            for local_group in 0..groups_in_tile {
                let local_off = local_group * PRUNE_LANES;
                let global_off = tile_start + local_off;
                let eligible = compute_eligible(global_off, PRUNE_LANES);
                if eligible == 0 {
                    continue;
                }
                counters.candidates += eligible.count_ones() as usize;
                let local_threshold = (res.len() >= ctx.k)
                    .then(|| max_dist.map(|d| d.0))
                    .flatten();
                let heap_threshold = match (local_threshold, shared_bound) {
                    (Some(l), Some(s)) => Some(l.min(s)),
                    (Some(l), None) => Some(l),
                    (None, Some(s)) => Some(s),
                    (None, None) => None,
                };
                let dist16: &[f32; PRUNE_LANES] = tile_f32[local_off..local_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let scale16: &[f32; PRUNE_LANES] = scale_factors
                    [global_off..global_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let add16: &[f32; PRUNE_LANES] = add_factors[global_off..global_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let error16: &[f32; PRUNE_LANES] = error_factors
                    [global_off..global_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let (pruned_upper_bound, pruned_heap) = prune_masks.call(
                    dist16,
                    scale16,
                    add16,
                    error16,
                    &terms,
                    ctx.query_upper_bound,
                    heap_threshold,
                );
                let (pruned_upper_bound, pruned_heap) = if eligible == u16::MAX {
                    (pruned_upper_bound, pruned_heap)
                } else {
                    (eligible & pruned_upper_bound, eligible & pruned_heap)
                };
                counters.pruned_upper_bound += pruned_upper_bound.count_ones() as usize;
                counters.pruned_heap += pruned_heap.count_ones() as usize;
                let mut survivors = eligible & !(pruned_upper_bound | pruned_heap);
                while survivors != 0 {
                    let lane = survivors.trailing_zeros() as usize;
                    survivors &= survivors - 1;
                    let id = global_off + lane;
                    if survivors != 0 {
                        let next_id = global_off + survivors.trailing_zeros() as usize;
                        let start = next_id * self.ex_code_len;
                        let end = (start + self.ex_code_len.min(256)).min(ctx.ex_codes.len());
                        if start < end {
                            do_prefetch(&ctx.ex_codes[start..end]);
                        }
                    }
                    let binary_ip = tile_f32[local_off + lane];
                    let lb = lower_bound_of(id, binary_ip);
                    if let Some(sb) = shared_bound
                        && lb >= sb
                    {
                        counters.pruned_heap += 1;
                        continue;
                    }
                    let prev_max = max_dist;
                    self.accumulate_raw_query_multi_bit_row(
                        &ctx,
                        id,
                        || Some(row_ids[id]),
                        binary_ip,
                        lb,
                        res,
                        &mut max_dist,
                        &mut counters,
                    );
                    if res.len() >= k
                        && max_dist != prev_max
                        && let Some(md) = max_dist
                    {
                        publish_shared_bound(md.0);
                        shared_bound = Some(shared_bound.map_or(md.0, |s| s.min(md.0)));
                    }
                }
            }
            tile_start += tile_len;
        }

        // Remainder `simd_end..range_end` (`< BATCH_SIZE = 32` rows at end of partition).
        let mut shared_bound = load_shared_bound();
        for id in simd_end..range_end {
            let Some(rid) = resolve_row_id(id) else {
                continue;
            };
            if mask.is_some_and(|m| !m.selected(rid)) {
                continue;
            }
            counters.candidates += 1;
            let binary_ip = if !is_exact_lut && id < simd_cutoff {
                if is_accurate {
                    let sum = hacc_rq_ip(get_rq_code(self.codes, id, n, code_len), dist_table);
                    (sum as f32) * range + sum_min
                } else {
                    normal_quantized_ip(self.codes, id, n, code_len, dist_table, range, sum_min)
                }
            } else {
                self.binary_ip(id, code_len)
            };
            let lb = lower_bound_of(id, binary_ip);
            if let Some(sb) = shared_bound
                && lb >= sb
            {
                counters.pruned_heap += 1;
                continue;
            }
            let prev_max = max_dist;
            self.accumulate_raw_query_multi_bit_row(
                &ctx,
                id,
                || Some(rid),
                binary_ip,
                lb,
                res,
                &mut max_dist,
                &mut counters,
            );
            if res.len() >= k
                && max_dist != prev_max
                && let Some(md) = max_dist
            {
                publish_shared_bound(md.0);
                shared_bound = Some(shared_bound.map_or(md.0, |s| s.min(md.0)));
            }
        }
        record_rabit_prune_stats(&counters);
    }

    /// `sum_d query[d] * ex_code[d]` for the candidate's packed ex codes.
    #[inline]
    fn ex_code_dot(&self, ex_codes: &[u8], id: usize) -> f32 {
        let ex_dot = self
            .ex_dot
            .expect("raw-query multi-bit RQ requires an ex-dot kernel");
        ex_dot.call(
            self.ex_query.as_ref(),
            &ex_codes[id * self.ex_code_len..(id + 1) * self.ex_code_len],
        )
    }

    /// Fill `dists[0..n]` with exact per-row binary distances computed
    /// directly from the f32 dist table — the fallback when the quantized
    /// reconstruction scale would be non-finite ([`DistTableDequant::Exact`]).
    fn fill_exact_binary_distances(&self, n: usize, code_len: usize, dists: &mut Vec<f32>) {
        dists.clear();
        dists.reserve(n);
        dists.spare_capacity_mut()[..n]
            .iter_mut()
            .enumerate()
            .for_each(|(id, dist)| {
                dist.write(self.binary_ip(id, code_len));
            });
        // SAFETY: reserve(n) provides capacity after clear(), and the loop
        // initializes every slot in 0..n before the vector exposes them.
        unsafe { dists.set_len(n) };
    }

    fn binary_distances_with_scratch(
        &self,
        n: usize,
        code_len: usize,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) -> usize {
        if self.approx_mode == ApproxMode::Accurate {
            return self.binary_distances_hacc_with_scratch(
                n,
                code_len,
                dists,
                quantized_dists,
                quantized_dists_table,
                hacc_quantized_dists,
            );
        }

        // The raw-query estimator's dist table is centroid-independent, so its
        // LUT is memoized on the query context; otherwise quantize into the
        // caller's scratch.
        let memo = self.raw_query.map(|raw_query| raw_query.normal_lut());
        let (dist_table, num_tables, dequant) = match memo {
            Some(lut) => (lut.table.as_slice(), lut.num_tables, lut.dequant),
            None => {
                let dequant = quantize_dist_table_into(&self.dist_table, quantized_dists_table);
                (
                    quantized_dists_table.as_slice(),
                    quantized_dists_table.len() / SEGMENT_NUM_CODES,
                    dequant,
                )
            }
        };
        let (qmin, qmax) = match dequant {
            DistTableDequant::Affine { qmin, qmax } => (qmin, qmax),
            DistTableDequant::Exact => {
                // The affine reconstruction would be non-finite; compute every
                // binary distance exactly and report no SIMD rows so the
                // ex-rerank caller takes the per-row path for all of them.
                self.fill_exact_binary_distances(n, code_len, dists);
                return 0;
            }
        };
        let remainder = n % BATCH_SIZE;
        let simd_len = n - remainder;
        // Past `SAFE_U16_CODE_LEN` a full-range LUT overflows the `u16`
        // accumulator; the wide sum is what the narrow one would have produced.
        let is_wide = code_len > simd::dist_table::SAFE_U16_CODE_LEN || self.has_row_major_codes;
        if self.has_row_major_codes {
            hacc_quantized_dists.clear();
            hacc_quantized_dists.extend(
                self.codes
                    .chunks_exact(code_len)
                    .take(simd_len)
                    .map(|row| row_major_rq_ip::<_, u32>(row, dist_table)),
            );
        } else if is_wide {
            hacc_quantized_dists.clear();
            hacc_quantized_dists.reserve(simd_len);
            simd::dist_table::sum_4bit_dist_table_u32_uninit(
                simd_len,
                code_len,
                self.codes,
                dist_table,
                &mut hacc_quantized_dists.spare_capacity_mut()[..simd_len],
            );
            // SAFETY: the kernel initialized every SIMD output slot.
            unsafe { hacc_quantized_dists.set_len(simd_len) };
        } else {
            quantized_dists.clear();
            quantized_dists.reserve(simd_len);
            simd::dist_table::sum_4bit_dist_table_uninit(
                simd_len,
                code_len,
                self.codes,
                dist_table,
                &mut quantized_dists.spare_capacity_mut()[..simd_len],
            );
            // SAFETY: the kernel initialized every SIMD output slot.
            unsafe { quantized_dists.set_len(simd_len) };
        }

        let range = (qmax - qmin) / 255.0;
        let sum_min = num_tables as f32 * qmin;
        dists.clear();
        dists.reserve(n);
        let uninit_dists = &mut dists.spare_capacity_mut()[..n];
        if is_wide {
            uninit_dists[..simd_len]
                .iter_mut()
                .zip(hacc_quantized_dists.iter())
                .for_each(|(dist, q_dist)| {
                    dist.write((*q_dist as f32) * range + sum_min);
                });
        } else {
            uninit_dists[..simd_len]
                .iter_mut()
                .zip(quantized_dists.iter())
                .for_each(|(dist, q_dist)| {
                    dist.write((*q_dist as f32) * range + sum_min);
                });
        }

        uninit_dists[simd_len..]
            .iter_mut()
            .enumerate()
            .for_each(|(id, dist)| {
                dist.write(self.binary_ip(simd_len + id, code_len));
            });
        // SAFETY: reserve(n) provides capacity after clear(). The quantized
        // vector has simd_len initialized entries, so the zip fills that prefix;
        // the remainder loop initializes every slot in simd_len..n.
        unsafe { dists.set_len(n) };
        self.adjust_remapped_binary_tail(n, code_len, dists, |id| {
            let sum: u32 = if self.has_row_major_codes {
                row_major_rq_ip(self.row_major_code(id, code_len), dist_table)
            } else {
                get_rq_code(self.codes, id, n, code_len)
                    .enumerate()
                    .map(|(byte, code)| {
                        u32::from(dist_table[byte * 32 + usize::from(code & 15)])
                            + u32::from(dist_table[byte * 32 + 16 + usize::from(code >> 4)])
                    })
                    .sum()
            };
            sum as f32 * range + sum_min
        });
        simd_len
    }

    fn binary_distances_hacc_with_scratch(
        &self,
        n: usize,
        code_len: usize,
        dists: &mut Vec<f32>,
        quantized_dist_table: &mut Vec<u16>,
        hacc_dist_table: &mut Vec<u8>,
        quantized_dists: &mut Vec<u32>,
    ) -> usize {
        // See binary_distances_with_scratch: the raw-query LUT is per-query.
        let memo = self.raw_query.map(|raw_query| raw_query.accurate_lut());
        let (dequant, num_tables) = match memo {
            Some(lut) => (lut.dequant, lut.num_tables),
            None => {
                let dequant = quantize_dist_table_u16_into(&self.dist_table, quantized_dist_table);
                simd::dist_table::transfer_4bit_dist_table_u16(
                    quantized_dist_table,
                    hacc_dist_table,
                );
                (dequant, quantized_dist_table.len() / SEGMENT_NUM_CODES)
            }
        };
        let (qmin, qmax) = match dequant {
            DistTableDequant::Affine { qmin, qmax } => (qmin, qmax),
            DistTableDequant::Exact => {
                // Non-finite affine scale falls back to exact per-row distances.
                self.fill_exact_binary_distances(n, code_len, dists);
                return 0;
            }
        };
        let hacc_dist_table = match memo {
            Some(lut) => lut.table.as_slice(),
            None => hacc_dist_table.as_slice(),
        };
        let remainder = n % BATCH_SIZE;
        let simd_len = n - remainder;
        quantized_dists.clear();
        if self.has_row_major_codes {
            quantized_dists.extend(
                self.codes
                    .chunks_exact(code_len)
                    .take(simd_len)
                    .map(|row| hacc_rq_ip(row.iter().copied(), hacc_dist_table)),
            );
        } else {
            quantized_dists.reserve(simd_len);
            simd::dist_table::sum_4bit_hacc_dist_table_uninit(
                simd_len,
                code_len,
                self.codes,
                hacc_dist_table,
                &mut quantized_dists.spare_capacity_mut()[..simd_len],
            );
            // SAFETY: the high-accuracy kernel initialized every SIMD output slot.
            unsafe { quantized_dists.set_len(simd_len) };
        }

        let range = (qmax - qmin) / u16::MAX as f32;
        let sum_min = num_tables as f32 * qmin;
        dists.clear();
        dists.reserve(n);
        let uninit_dists = &mut dists.spare_capacity_mut()[..n];
        uninit_dists[..simd_len]
            .iter_mut()
            .zip(quantized_dists.iter())
            .for_each(|(dist, q_dist)| {
                dist.write((*q_dist as f32) * range + sum_min);
            });

        uninit_dists[simd_len..]
            .iter_mut()
            .enumerate()
            .for_each(|(id, dist)| {
                dist.write(self.binary_ip(simd_len + id, code_len));
            });
        // SAFETY: reserve(n) provides capacity after clear(). The quantized
        // vector has simd_len initialized entries, so the zip fills that prefix;
        // the remainder loop initializes every slot in simd_len..n.
        unsafe { dists.set_len(n) };
        self.adjust_remapped_binary_tail(n, code_len, dists, |id| {
            let sum = if self.has_row_major_codes {
                hacc_rq_ip(
                    self.row_major_code(id, code_len).iter().copied(),
                    hacc_dist_table,
                )
            } else {
                hacc_rq_ip(get_rq_code(self.codes, id, n, code_len), hacc_dist_table)
            };
            sum as f32 * range + sum_min
        });
        simd_len
    }

    /// Match the eager reader's SIMD/scalar boundary after it removes FRI
    /// tombstones, while leaving every code at its original physical offset.
    /// Only rows crossing that boundary need recomputing (at most two tails).
    fn adjust_remapped_binary_tail(
        &self,
        n: usize,
        code_len: usize,
        dists: &mut [f32],
        quantized: impl Fn(usize) -> f32,
    ) {
        let Some(row_ids) = self.sign_row_ids else {
            return;
        };
        let live_count = row_ids
            .iter()
            .filter(|&&id| id != RowAddress::TOMBSTONE_ROW)
            .count();
        if live_count == n {
            return;
        }
        let original_simd = n - n % BATCH_SIZE;
        let live_simd = live_count - live_count % BATCH_SIZE;
        let mut live_position = 0;
        for (offset, &row_id) in row_ids.iter().enumerate() {
            if row_id == RowAddress::TOMBSTONE_ROW {
                continue;
            }
            if (offset < original_simd) != (live_position < live_simd) {
                dists[offset] = if live_position < live_simd {
                    quantized(offset)
                } else {
                    self.binary_ip(offset, code_len)
                };
            }
            live_position += 1;
        }
    }

    #[inline]
    fn binary_distance_factor_params(&self) -> (f32, f32) {
        match self.query_estimator {
            RabitQueryEstimator::ResidualQuery => (2.0 / self.sqrt_d, -self.sum_q / self.sqrt_d),
            RabitQueryEstimator::RawQuery => (1.0, -0.5 * self.sum_q),
        }
    }

    fn one_bit_distances_with_scratch(
        &self,
        n: usize,
        code_len: usize,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) {
        self.binary_distances_with_scratch(
            n,
            code_len,
            dists,
            quantized_dists,
            quantized_dists_table,
            hacc_quantized_dists,
        );
        let (binary_distance_multiplier, binary_distance_offset) =
            self.binary_distance_factor_params();
        dists.iter_mut().enumerate().for_each(|(id, dist)| {
            let binary_dist = *dist;
            *dist = (binary_dist * binary_distance_multiplier + binary_distance_offset)
                * self.scale_factors[id]
                + self.add_factor_scale * (self.add_factors[id] - self.add_factor_offset)
                + self.query_factor;
        });
    }

    fn apply_raw_query_multi_bit_distances(
        &self,
        simd_len: usize,
        dists: &mut [f32],
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
    ) {
        let ex_bits = self.num_bits - 1;
        let ex_codes = self
            .ex_codes
            .expect("raw-query multi-bit RQ requires ex codes");
        let ex_add_factors = self
            .ex_add_factors
            .expect("raw-query multi-bit RQ requires ex add factors");
        let ex_scale_factors = self
            .ex_scale_factors
            .expect("raw-query multi-bit RQ requires ex scale factors");
        let code_scale = (1u32 << ex_bits) as f32;
        let code_bias = -(code_scale - 0.5);

        // Each code byte contributes two lookups. Past this limit, even a
        // LUT capped at one overflows u16; use the exact ex-dot kernels instead.
        let fastscan_len = if simd_len > 0
            && supports_ex_fastscan(ex_bits)
            && self.ex_code_len <= u16::MAX as usize / 2
        {
            self.packed_ex_codes
                .map(|packed_ex_codes| {
                    let fastscan_len = simd_len;
                    let fastscan_code_len = self.ex_code_len;
                    let (qmin, qmax, quantization_max) = quantize_ex_fastscan_dist_table_into(
                        ex_bits,
                        self.ex_code_len,
                        self.ex_query.as_ref(),
                        quantized_dists_table,
                    );
                    quantized_dists.clear();
                    quantized_dists.reserve(fastscan_len);
                    simd::dist_table::sum_4bit_dist_table_uninit(
                        fastscan_len,
                        fastscan_code_len,
                        packed_ex_codes,
                        quantized_dists_table,
                        &mut quantized_dists.spare_capacity_mut()[..fastscan_len],
                    );
                    // SAFETY: the distance-table kernel initialized every
                    // fast-scan slot.
                    unsafe { quantized_dists.set_len(fastscan_len) };

                    let range = (qmax - qmin) / quantization_max;
                    let num_tables = quantized_dists_table.len() / SEGMENT_NUM_CODES;
                    let sum_min = num_tables as f32 * qmin;
                    dists
                        .iter_mut()
                        .take(fastscan_len)
                        .zip(quantized_dists.iter())
                        .enumerate()
                        .for_each(|(id, (dist, q_ex_dist))| {
                            let ex_dist = (*q_ex_dist as f32) * range + sum_min;
                            let full_dot = code_scale * *dist + ex_dist + code_bias * self.sum_q;
                            *dist = full_dot * ex_scale_factors[id]
                                + self.add_factor_scale
                                    * (ex_add_factors[id] - self.add_factor_offset)
                                + self.query_factor;
                        });
                    fastscan_len
                })
                .unwrap_or_default()
        } else {
            0
        };

        dists
            .iter_mut()
            .enumerate()
            .skip(fastscan_len)
            .for_each(|(id, dist)| {
                let ex_dist = self.ex_code_dot(ex_codes, id);
                let full_dot = code_scale * *dist + ex_dist + code_bias * self.sum_q;
                *dist = full_dot * ex_scale_factors[id]
                    + self.add_factor_scale * (ex_add_factors[id] - self.add_factor_offset)
                    + self.query_factor;
            });
    }

    #[inline]
    fn raw_query_binary_distance(&self, id: usize, binary_ip: f32) -> f32 {
        (binary_ip - 0.5 * self.sum_q) * self.scale_factors[id]
            + self.add_factor_scale * (self.add_factors[id] - self.add_factor_offset)
            + self.query_factor
    }

    #[inline]
    pub(crate) fn raw_query_lower_bound(&self, id: usize, binary_ip: f32) -> Option<f32> {
        let error_factors = self.error_factors?;
        Some(self.raw_query_binary_distance(id, binary_ip) - error_factors[id] * self.query_error)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn raw_query_multi_bit_exact_distance(
        &self,
        id: usize,
        binary_ip: f32,
        ex_bits: u8,
        ex_codes: &[u8],
        ex_add_factors: &[f32],
        ex_scale_factors: &[f32],
    ) -> f32 {
        let ex_dist = self.ex_code_dot(ex_codes, id);
        let code_bias = -((1u32 << ex_bits) as f32 - 0.5);
        let full_dot = (1u32 << ex_bits) as f32 * binary_ip + ex_dist + code_bias * self.sum_q;
        full_dot * ex_scale_factors[id]
            + self.add_factor_scale * (ex_add_factors[id] - self.add_factor_offset)
            + self.query_factor
    }

    /// Compute the binary inner products into `dists` and resolve the inputs
    /// shared by the raw-query multi-bit top-k scans. Returns `None` when the
    /// partition has no rows.
    #[allow(clippy::too_many_arguments)]
    fn raw_query_multi_bit_topk_context(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) -> Option<RawQueryTopkContext<'_>> {
        let code_len = rabit_binary_code_bytes(self.dim);
        let n = self.codes.len() / code_len;
        if n == 0 {
            dists.clear();
            quantized_dists.clear();
            hacc_quantized_dists.clear();
            return None;
        }

        self.binary_distances_with_scratch(
            n,
            code_len,
            dists,
            quantized_dists,
            quantized_dists_table,
            hacc_quantized_dists,
        );

        Some(self.raw_query_topk_parameters(k, lower_bound, upper_bound, n))
    }

    fn raw_query_topk_parameters(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        n: usize,
    ) -> RawQueryTopkContext<'_> {
        RawQueryTopkContext {
            n,
            k,
            ex_bits: self.num_bits - 1,
            ex_codes: self
                .ex_codes
                .expect("raw-query multi-bit RQ requires ex codes"),
            ex_add_factors: self
                .ex_add_factors
                .expect("raw-query multi-bit RQ requires ex add factors"),
            ex_scale_factors: self
                .ex_scale_factors
                .expect("raw-query multi-bit RQ requires ex scale factors"),
            query_lower_bound: lower_bound.unwrap_or(f32::MIN),
            query_upper_bound: upper_bound.unwrap_or(f32::MAX),
        }
    }

    /// Process one candidate row given its lower bound: the bound checks,
    /// the exact rerank, and the heap update shared by the sparse scan and
    /// the dense scan's surviving lanes and tail.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn accumulate_raw_query_multi_bit_row(
        &self,
        ctx: &RawQueryTopkContext<'_>,
        id: usize,
        row_id: impl FnOnce() -> Option<u64>,
        binary_ip: f32,
        raw_lower_bound: f32,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        max_dist: &mut Option<OrderedFloat>,
        counters: &mut RabitPruneCounters,
    ) {
        if raw_lower_bound >= ctx.query_upper_bound {
            counters.pruned_upper_bound += 1;
            return;
        }
        if res.len() >= ctx.k && max_dist.is_some_and(|max_dist| raw_lower_bound >= max_dist.0) {
            counters.pruned_heap += 1;
            return;
        }

        let Some(row_id) = row_id() else {
            return;
        };
        counters.exact += 1;
        let dist = self.raw_query_multi_bit_exact_distance(
            id,
            binary_ip,
            ctx.ex_bits,
            ctx.ex_codes,
            ctx.ex_add_factors,
            ctx.ex_scale_factors,
        );
        if dist < ctx.query_lower_bound || dist >= ctx.query_upper_bound {
            counters.exact_rejected += 1;
            return;
        }
        let dist = OrderedFloat(dist);
        if res.len() < ctx.k {
            res.push(OrderedNode::new(row_id, dist));
            if res.len() == ctx.k {
                *max_dist = res.peek().map(|node| node.dist);
            }
        } else if max_dist.is_some_and(|max_dist| max_dist > dist) {
            {
                let mut top = res.peek_mut().unwrap();
                top.id = row_id;
                top.dist = dist;
            }
            *max_dist = res.peek().map(|node| node.dist);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_raw_query_multi_bit_topk_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        row_ids: impl Iterator<Item = (usize, u64)>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) {
        let code_len = rabit_binary_code_bytes(self.dim);
        let n = self.codes.len() / code_len;
        let sparse = (n > 0
            && self.approx_mode == ApproxMode::Normal
            && self.sign_row_ids.is_none()
            && row_ids.size_hint().1.is_some_and(|count| count <= n / 16))
        .then(|| self.raw_query.map(|query| query.normal_lut()))
        .flatten()
        .and_then(|lut| match lut.dequant {
            DistTableDequant::Affine { qmin, qmax } => Some((
                lut.table.as_slice(),
                (qmax - qmin) / 255.0,
                lut.num_tables as f32 * qmin,
            )),
            DistTableDequant::Exact => None,
        });
        let ctx = if sparse.is_some() {
            dists.clear();
            quantized_dists.clear();
            hacc_quantized_dists.clear();
            self.raw_query_topk_parameters(k, lower_bound, upper_bound, n)
        } else {
            let Some(ctx) = self.raw_query_multi_bit_topk_context(
                k,
                lower_bound,
                upper_bound,
                dists,
                quantized_dists,
                quantized_dists_table,
                hacc_quantized_dists,
            ) else {
                return;
            };
            ctx
        };
        let mut max_dist = res.peek().map(|node| node.dist);
        let mut counters = RabitPruneCounters::default();

        for (id, row_id) in row_ids {
            if id >= ctx.n {
                continue;
            }
            let binary_ip = if let Some((table, range, sum_min)) = sparse {
                if id < n - n % BATCH_SIZE {
                    let sum = compute_single_rq_quantized_ip(self.codes, id, code_len, table);
                    sum as f32 * range + sum_min
                } else {
                    compute_single_rq_distance(self.codes, id, n, code_len, &self.dist_table)
                }
            } else {
                dists[id]
            };
            counters.candidates += 1;
            let Some(raw_lower_bound) = self.raw_query_lower_bound(id, binary_ip) else {
                continue;
            };
            self.accumulate_raw_query_multi_bit_row(
                &ctx,
                id,
                || Some(row_id),
                binary_ip,
                raw_lower_bound,
                res,
                &mut max_dist,
                &mut counters,
            );
        }
        record_rabit_prune_stats(&counters);
    }

    /// Top-k scan over all rows `0..n` in order: classify [`PRUNE_LANES`]
    /// rows at a time with the SIMD lower-bound kernel and run the scalar
    /// rerank only for the surviving lanes.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_raw_query_multi_bit_topk_dense_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        mut eligible_lanes: impl FnMut(usize) -> u16,
        row_id: impl Fn(u32) -> Option<u64>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) {
        let code_len = rabit_binary_code_bytes(self.dim);
        let n = self.codes.len() / code_len;

        // L1-tiled fused path for packed Normal-mode scans without tombstones:
        // processes 256 rows (8 FastScan batches) at a time in stack-resident
        // buffers so quantized sums and binary IPs never spill out of L1D, and
        // tightens `heap_threshold` tile-by-tile.
        if n > 0
            && self.approx_mode == ApproxMode::Normal
            && !self.has_row_major_codes
            && self.sign_row_ids.is_none()
        {
            let memo = self.raw_query.map(|raw_query| raw_query.normal_lut());
            let (dist_table, num_tables, dequant) = match memo {
                Some(lut) => (lut.table.as_slice(), lut.num_tables, lut.dequant),
                None => {
                    let dequant = quantize_dist_table_into(&self.dist_table, quantized_dists_table);
                    (
                        quantized_dists_table.as_slice(),
                        quantized_dists_table.len() / SEGMENT_NUM_CODES,
                        dequant,
                    )
                }
            };
            if let DistTableDequant::Affine { qmin, qmax } = dequant {
                self.accumulate_raw_query_multi_bit_topk_tiled(
                    n,
                    code_len,
                    k,
                    lower_bound,
                    upper_bound,
                    dist_table,
                    num_tables,
                    qmin,
                    qmax,
                    eligible_lanes,
                    row_id,
                    res,
                );
                return;
            }
        }

        let Some(ctx) = self.raw_query_multi_bit_topk_context(
            k,
            lower_bound,
            upper_bound,
            dists,
            quantized_dists,
            quantized_dists_table,
            hacc_quantized_dists,
        ) else {
            return;
        };
        let dists = dists.as_slice();
        debug_assert_eq!(dists.len(), ctx.n);
        let scale_factors = &self.scale_factors[..ctx.n];
        let add_factors = &self.add_factors[..ctx.n];
        let error_factors = &self
            .error_factors
            .expect("raw-query lower-bound gating requires error factors")[..ctx.n];
        // Same expression as `raw_query_lower_bound` with `error_factors`
        // already resolved; the masks below match it bit for bit.
        let lower_bound_of = |id: usize, binary_ip: f32| {
            self.raw_query_binary_distance(id, binary_ip) - error_factors[id] * self.query_error
        };
        let terms = ScaledLowerBoundTerms {
            half_sum_q: 0.5 * self.sum_q,
            add_factor_scale: self.add_factor_scale,
            add_factor_offset: self.add_factor_offset,
            query_factor: self.query_factor,
            query_error: self.query_error,
        };
        let prune_masks = scaled_prune_mask_kernel();
        let mut max_dist = res.peek().map(|node| node.dist);
        let mut counters = RabitPruneCounters::default();

        let (dist_groups, dist_tail) = dists.as_chunks::<PRUNE_LANES>();
        let (scale_groups, _) = scale_factors.as_chunks::<PRUNE_LANES>();
        let (add_groups, _) = add_factors.as_chunks::<PRUNE_LANES>();
        let (error_groups, _) = error_factors.as_chunks::<PRUNE_LANES>();
        for (group, (dist16, scale16, add16, error16)) in
            izip!(dist_groups, scale_groups, add_groups, error_groups).enumerate()
        {
            let eligible = eligible_lanes(group);
            if eligible == 0 {
                continue;
            }
            counters.candidates += eligible.count_ones() as usize;
            // The heap threshold only ever tightens, so this group-start
            // snapshot can only over-select survivors (which the per-row
            // processing below re-checks against live values), never prune a
            // row the scalar scan would have kept.
            let heap_threshold = (res.len() >= ctx.k)
                .then(|| max_dist.map(|max_dist| max_dist.0))
                .flatten();
            let (pruned_upper_bound, pruned_heap) = prune_masks.call(
                dist16,
                scale16,
                add16,
                error16,
                &terms,
                ctx.query_upper_bound,
                heap_threshold,
            );
            let (pruned_upper_bound, pruned_heap) = if eligible == u16::MAX {
                (pruned_upper_bound, pruned_heap)
            } else {
                (eligible & pruned_upper_bound, eligible & pruned_heap)
            };
            counters.pruned_upper_bound += pruned_upper_bound.count_ones() as usize;
            counters.pruned_heap += pruned_heap.count_ones() as usize;
            let mut survivors = eligible & !(pruned_upper_bound | pruned_heap);
            while survivors != 0 {
                let lane = survivors.trailing_zeros() as usize;
                survivors &= survivors - 1;
                let id = group * PRUNE_LANES + lane;
                if survivors != 0 {
                    let next_id = group * PRUNE_LANES + survivors.trailing_zeros() as usize;
                    let start = next_id * self.ex_code_len;
                    let end = (start + self.ex_code_len.min(256)).min(ctx.ex_codes.len());
                    if start < end {
                        do_prefetch(&ctx.ex_codes[start..end]);
                    }
                }
                let binary_ip = dists[id];
                self.accumulate_raw_query_multi_bit_row(
                    &ctx,
                    id,
                    || row_id(id as u32),
                    binary_ip,
                    lower_bound_of(id, binary_ip),
                    res,
                    &mut max_dist,
                    &mut counters,
                );
            }
        }

        let tail_start = ctx.n - dist_tail.len();
        let tail_lanes = eligible_lanes(dist_groups.len());
        for (offset, binary_ip) in dist_tail.iter().copied().enumerate() {
            if tail_lanes & (1 << offset) == 0 {
                continue;
            }
            let id = tail_start + offset;
            counters.candidates += 1;
            self.accumulate_raw_query_multi_bit_row(
                &ctx,
                id,
                || row_id(id as u32),
                binary_ip,
                lower_bound_of(id, binary_ip),
                res,
                &mut max_dist,
                &mut counters,
            );
        }
        record_rabit_prune_stats(&counters);
    }

    /// Fused L1-tiled FastScan + dequant + SIMD lower-bound pruning + survivor
    /// ex-code rerank with software prefetching. Keeps intermediate sums and
    /// binary IPs in stack-resident 256-row tiles (2 KiB) instead of writing
    /// full-partition `quantized_dists` and `dists` buffers to RAM.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_raw_query_multi_bit_topk_tiled(
        &self,
        n: usize,
        code_len: usize,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        dist_table: &[u8],
        num_tables: usize,
        qmin: f32,
        qmax: f32,
        mut eligible_lanes: impl FnMut(usize) -> u16,
        row_id: impl Fn(u32) -> Option<u64>,
        res: &mut BinaryHeap<OrderedNode<u64>>,
    ) {
        const TILE_ROWS: usize = 256; // 8 * BATCH_SIZE, 16 * PRUNE_LANES
        let ctx = self.raw_query_topk_parameters(k, lower_bound, upper_bound, n);
        let scale_factors = &self.scale_factors[..n];
        let add_factors = &self.add_factors[..n];
        let error_factors = &self
            .error_factors
            .expect("raw-query lower-bound gating requires error factors")[..n];
        let lower_bound_of = |id: usize, binary_ip: f32| {
            self.raw_query_binary_distance(id, binary_ip) - error_factors[id] * self.query_error
        };
        let terms = ScaledLowerBoundTerms {
            half_sum_q: 0.5 * self.sum_q,
            add_factor_scale: self.add_factor_scale,
            add_factor_offset: self.add_factor_offset,
            query_factor: self.query_factor,
            query_error: self.query_error,
        };
        let prune_masks = scaled_prune_mask_kernel();
        let mut max_dist = res.peek().map(|node| node.dist);
        let mut counters = RabitPruneCounters::default();

        let simd_len = n - (n % BATCH_SIZE);
        let is_wide = code_len > simd::dist_table::SAFE_U16_CODE_LEN;
        let range = (qmax - qmin) / 255.0;
        let sum_min = num_tables as f32 * qmin;

        let mut tile_u16 = [std::mem::MaybeUninit::<u16>::uninit(); TILE_ROWS];
        let mut tile_u32 = [std::mem::MaybeUninit::<u32>::uninit(); TILE_ROWS];
        let mut tile_f32 = [0.0f32; TILE_ROWS];

        let mut tile_start = 0;
        while tile_start < simd_len {
            let tile_len = (simd_len - tile_start).min(TILE_ROWS);
            let tile_codes = &self.codes[tile_start * code_len..(tile_start + tile_len) * code_len];
            if is_wide {
                simd::dist_table::sum_4bit_dist_table_u32_uninit(
                    tile_len,
                    code_len,
                    tile_codes,
                    dist_table,
                    &mut tile_u32[..tile_len],
                );
                // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                // elements. MaybeUninit has the element's layout and alignment;
                // the stack buffer remains live and is not mutated while borrowed.
                let q_slice = unsafe {
                    std::slice::from_raw_parts(tile_u32.as_ptr().cast::<u32>(), tile_len)
                };
                for (dst, &q) in tile_f32[..tile_len].iter_mut().zip(q_slice.iter()) {
                    *dst = (q as f32) * range + sum_min;
                }
            } else {
                simd::dist_table::sum_4bit_dist_table_uninit(
                    tile_len,
                    code_len,
                    tile_codes,
                    dist_table,
                    &mut tile_u16[..tile_len],
                );
                // SAFETY: the preceding sum_*_uninit call initializes all tile_len
                // elements. MaybeUninit has the element's layout and alignment;
                // the stack buffer remains live and is not mutated while borrowed.
                let q_slice = unsafe {
                    std::slice::from_raw_parts(tile_u16.as_ptr().cast::<u16>(), tile_len)
                };
                for (dst, &q) in tile_f32[..tile_len].iter_mut().zip(q_slice.iter()) {
                    *dst = (q as f32) * range + sum_min;
                }
            }

            let base_group = tile_start / PRUNE_LANES;
            let groups_in_tile = tile_len / PRUNE_LANES;
            for local_group in 0..groups_in_tile {
                let group = base_group + local_group;
                let eligible = eligible_lanes(group);
                if eligible == 0 {
                    continue;
                }
                counters.candidates += eligible.count_ones() as usize;
                let heap_threshold = (res.len() >= ctx.k)
                    .then(|| max_dist.map(|max_dist| max_dist.0))
                    .flatten();
                let local_off = local_group * PRUNE_LANES;
                let global_off = tile_start + local_off;
                let dist16: &[f32; PRUNE_LANES] = tile_f32[local_off..local_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let scale16: &[f32; PRUNE_LANES] = scale_factors
                    [global_off..global_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let add16: &[f32; PRUNE_LANES] = add_factors[global_off..global_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let error16: &[f32; PRUNE_LANES] = error_factors
                    [global_off..global_off + PRUNE_LANES]
                    .try_into()
                    .unwrap();
                let (pruned_upper_bound, pruned_heap) = prune_masks.call(
                    dist16,
                    scale16,
                    add16,
                    error16,
                    &terms,
                    ctx.query_upper_bound,
                    heap_threshold,
                );
                let (pruned_upper_bound, pruned_heap) = if eligible == u16::MAX {
                    (pruned_upper_bound, pruned_heap)
                } else {
                    (eligible & pruned_upper_bound, eligible & pruned_heap)
                };
                counters.pruned_upper_bound += pruned_upper_bound.count_ones() as usize;
                counters.pruned_heap += pruned_heap.count_ones() as usize;
                let mut survivors = eligible & !(pruned_upper_bound | pruned_heap);
                while survivors != 0 {
                    let lane = survivors.trailing_zeros() as usize;
                    survivors &= survivors - 1;
                    let id = global_off + lane;
                    if survivors != 0 {
                        let next_id = global_off + survivors.trailing_zeros() as usize;
                        let start = next_id * self.ex_code_len;
                        let end = (start + self.ex_code_len.min(256)).min(ctx.ex_codes.len());
                        if start < end {
                            do_prefetch(&ctx.ex_codes[start..end]);
                        }
                    }
                    let binary_ip = tile_f32[local_off + lane];
                    self.accumulate_raw_query_multi_bit_row(
                        &ctx,
                        id,
                        || row_id(id as u32),
                        binary_ip,
                        lower_bound_of(id, binary_ip),
                        res,
                        &mut max_dist,
                        &mut counters,
                    );
                }
            }
            tile_start += tile_len;
        }

        // Exact scalar remainder `simd_len..n` (`< BATCH_SIZE = 32` rows),
        // preserving the exact `PRUNE_LANES` group + tail split of the untiled path.
        let mut id = simd_len;
        while id + PRUNE_LANES <= n {
            let group = id / PRUNE_LANES;
            let eligible = eligible_lanes(group);
            if eligible != 0 {
                let mut dist16 = [0.0f32; PRUNE_LANES];
                for (lane, dst) in dist16.iter_mut().enumerate() {
                    *dst = self.binary_ip(id + lane, code_len);
                }
                counters.candidates += eligible.count_ones() as usize;
                let heap_threshold = (res.len() >= ctx.k)
                    .then(|| max_dist.map(|max_dist| max_dist.0))
                    .flatten();
                let scale16: &[f32; PRUNE_LANES] =
                    scale_factors[id..id + PRUNE_LANES].try_into().unwrap();
                let add16: &[f32; PRUNE_LANES] =
                    add_factors[id..id + PRUNE_LANES].try_into().unwrap();
                let error16: &[f32; PRUNE_LANES] =
                    error_factors[id..id + PRUNE_LANES].try_into().unwrap();
                let (pruned_upper_bound, pruned_heap) = prune_masks.call(
                    &dist16,
                    scale16,
                    add16,
                    error16,
                    &terms,
                    ctx.query_upper_bound,
                    heap_threshold,
                );
                let (pruned_upper_bound, pruned_heap) = if eligible == u16::MAX {
                    (pruned_upper_bound, pruned_heap)
                } else {
                    (eligible & pruned_upper_bound, eligible & pruned_heap)
                };
                counters.pruned_upper_bound += pruned_upper_bound.count_ones() as usize;
                counters.pruned_heap += pruned_heap.count_ones() as usize;
                let mut survivors = eligible & !(pruned_upper_bound | pruned_heap);
                while survivors != 0 {
                    let lane = survivors.trailing_zeros() as usize;
                    survivors &= survivors - 1;
                    let row = id + lane;
                    let binary_ip = dist16[lane];
                    self.accumulate_raw_query_multi_bit_row(
                        &ctx,
                        row,
                        || row_id(row as u32),
                        binary_ip,
                        lower_bound_of(row, binary_ip),
                        res,
                        &mut max_dist,
                        &mut counters,
                    );
                }
            }
            id += PRUNE_LANES;
        }
        if id < n {
            let tail_lanes = eligible_lanes(id / PRUNE_LANES);
            for offset in 0..(n - id) {
                if tail_lanes & (1 << offset) == 0 {
                    continue;
                }
                let row = id + offset;
                let binary_ip = self.binary_ip(row, code_len);
                counters.candidates += 1;
                self.accumulate_raw_query_multi_bit_row(
                    &ctx,
                    row,
                    || row_id(row as u32),
                    binary_ip,
                    lower_bound_of(row, binary_ip),
                    res,
                    &mut max_dist,
                    &mut counters,
                );
            }
        }
        record_rabit_prune_stats(&counters);
    }

    fn raw_query_lower_bound_gating_disabled_reason(&self) -> Option<&'static str> {
        if self.approx_mode == ApproxMode::Fast {
            Some("approx_mode_fast")
        } else if self.query_estimator != RabitQueryEstimator::RawQuery {
            Some("residual_query_estimator")
        } else if self.num_bits <= 1 {
            Some("num_bits_le_one")
        } else if self.error_factors.is_none() {
            Some("missing_error_factors")
        } else {
            None
        }
    }
}

#[inline]
fn lowbit(x: usize) -> usize {
    1 << x.trailing_zeros()
}

#[inline]
pub fn build_dist_table_direct<T: ArrowFloatType>(qc: &[T::Native]) -> Vec<f32>
where
    T::Native: AsPrimitive<f32>,
{
    // every 4 bits (SEGMENT_LENGTH) is a segment, and we need to compute the distance between the segment and all the codes
    // so there are dim/4 segments, and the number of codes is 16 (2^{SEGMENT_LENGTH}),
    // so we have dim/4 * 16 = dim * 4 elements in the dist_table
    let mut dist_table = vec![0.0; qc.len() * 4];
    build_dist_table_direct_into::<T>(qc, &mut dist_table);
    dist_table
}

fn build_dist_table_direct_into<T: ArrowFloatType>(qc: &[T::Native], dist_table: &mut [f32])
where
    T::Native: AsPrimitive<f32>,
{
    debug_assert_eq!(dist_table.len(), qc.len() * 4);
    qc.as_chunks::<SEGMENT_LENGTH>()
        .0
        .iter()
        .zip(dist_table.as_chunks_mut::<SEGMENT_NUM_CODES>().0)
        .for_each(|(sub_vec, dist_table)| {
            dist_table[0] = 0.0;
            build_dist_table_for_subvec::<T>(sub_vec, dist_table);
        });
}

#[inline(always)]
fn build_dist_table_for_subvec<T: ArrowFloatType>(sub_vec: &[T::Native], dist_table: &mut [f32])
where
    T::Native: AsPrimitive<f32>,
{
    // skip 0 because it's always 0
    (1..SEGMENT_NUM_CODES).for_each(|j| {
        // this is a little bit tricky,
        // j represents a subset of 4 bits, that if the i-th bit of `j` is 1,
        // then we need to add the distance of the i-th dim of the segment.
        // but we don't need to check all bits of `j`,
        // because `j` = `j - lowbit(j)` + `lowbit(j)`,
        // where `j-lowbit(j)` is less than `j`,
        // which means dist_table[j-lowbit(j)] is already computed,
        // and we can use it to compute dist_table[j]
        // for example, if j = 0b1010, then j - lowbit(j) = 0b1000,
        // and dist_table[0b1000] is already computed,
        // so dist_table[0b1010] = dist_table[0b1000] + sub_vec[LOWBIT_IDX[0b1010]];
        // where lowbit(0b1010) = 0b10, LOWBIT_IDX[0b1010] = LOWBIT_IDX[0b10] = 1.
        dist_table[j] = dist_table[j - lowbit(j)] + sub_vec[LOWBIT_IDX[j]].as_();
    })
}

/// Build the u8 FastScan LUT for the ex codes directly from the rotated
/// query (`ex_query`, natural dim order, padding dims zero): the underlying
/// per-dim table is the pure multiplication `q[d] * code`, so no intermediate
/// `dim * 2^ex_bits` table is materialized.
fn quantize_ex_fastscan_dist_table_into(
    ex_bits: u8,
    ex_code_len: usize,
    ex_query: &[f32],
    quantized_dist_table: &mut Vec<u8>,
) -> (f32, f32, f32) {
    debug_assert!(supports_ex_fastscan(ex_bits));

    // One split table per code nibble of the row.
    let num_split_tables = ex_code_len * 2;
    let quantization_max = (u16::MAX as usize / num_split_tables)
        .min(u8::MAX as usize)
        .max(1) as f32;

    let mut qmin = f32::INFINITY;
    let mut qmax = f32::NEG_INFINITY;
    for table_idx in 0..num_split_tables {
        for code in 0..SEGMENT_NUM_CODES {
            let value = ex_fastscan_dist_table_value(ex_query, ex_bits, table_idx, code);
            qmin = qmin.min(value);
            qmax = qmax.max(value);
        }
    }

    quantized_dist_table.clear();
    quantized_dist_table.reserve(num_split_tables * SEGMENT_NUM_CODES);
    if qmin == qmax {
        quantized_dist_table.resize(num_split_tables * SEGMENT_NUM_CODES, 0);
        return (qmin, qmax, quantization_max);
    }

    let factor = quantization_max / (qmax - qmin);
    for table_idx in 0..num_split_tables {
        for code in 0..SEGMENT_NUM_CODES {
            let value = ex_fastscan_dist_table_value(ex_query, ex_bits, table_idx, code);
            quantized_dist_table.push(((value - qmin) * factor).round() as u8);
        }
    }

    (qmin, qmax, quantization_max)
}

#[inline]
fn supports_ex_fastscan(ex_bits: u8) -> bool {
    matches!(ex_bits, 2 | 4 | 8)
}

/// The FastScan LUT value for one nibble of a blocked-layout code byte:
/// `table_idx / 2` is the byte position within a row and `table_idx % 2`
/// selects its low/high nibble (see the `ex_dot` module docs for the
/// byte-to-dim mapping per width). Dims beyond the query length (block
/// padding) contribute zero.
#[inline]
fn ex_fastscan_dist_table_value(
    ex_query: &[f32],
    ex_bits: u8,
    table_idx: usize,
    code: usize,
) -> f32 {
    let query = |dim_idx: usize| ex_query.get(dim_idx).copied().unwrap_or(0.0);
    let byte_idx = table_idx / 2;
    let high_nibble = table_idx % 2 == 1;
    match ex_bits {
        2 => {
            // byte 16g+b = dims {64g+b, +16, +32, +48} at bit pairs; the low
            // nibble covers the first two dims, the high nibble the last two.
            let dim_idx = 64 * (byte_idx / 16) + byte_idx % 16 + 32 * usize::from(high_nibble);
            let low = (code & 0b11) as f32;
            let high = ((code >> 2) & 0b11) as f32;
            query(dim_idx) * low + query(dim_idx + 16) * high
        }
        4 => {
            // byte 32g+8j+b = dim 64g+16j+b (low nibble) | dim +8 (high).
            let in_block = byte_idx % 32;
            let dim_idx = 64 * (byte_idx / 32)
                + 16 * (in_block / 8)
                + in_block % 8
                + 8 * usize::from(high_nibble);
            query(dim_idx) * code as f32
        }
        8 => {
            // byte = dim identity; the high nibble carries code bits 4..8.
            let code = if high_nibble {
                code << SEGMENT_LENGTH
            } else {
                code
            };
            query(byte_idx) * code as f32
        }
        _ => unreachable!("unsupported RabitQ ex_bits={ex_bits} for FastScan"),
    }
}

/// Transpose ex codes for the FastScan bulk path. That path is only reachable
/// when lower-bound gating is disabled, i.e. for legacy indexes without error
/// factors; gated indexes rerank per candidate with the ex-dot kernels and
/// never touch this copy, so skip the transpose (and its resident memory).
fn maybe_pack_ex_codes(
    ex_codes: Option<&FixedSizeListArray>,
    ex_bits: u8,
    error_factors: Option<&Float32Array>,
) -> Option<FixedSizeListArray> {
    let ex_codes = ex_codes?;
    if error_factors.is_some() {
        return None;
    }
    match ex_bits {
        2 | 4 | 8 => Some(pack_codes(ex_codes)),
        _ => None,
    }
}

/// Bring legacy sequential ex codes into the blocked kernel layout: rows are
/// repacked, except for the widths whose layouts agree byte-for-byte (then
/// the column is used as stored).
fn blocked_ex_codes_from_sequential(
    seq_codes: &FixedSizeListArray,
    dim: usize,
    ex_bits: u8,
) -> Result<FixedSizeListArray> {
    if sequential_matches_blocked(ex_bits)
        && seq_codes.value_length() as usize == blocked_ex_code_bytes(dim, ex_bits)
    {
        return Ok(seq_codes.clone());
    }
    let seq_code_len = seq_codes.value_length() as usize;
    let seq_values = seq_codes.values().as_primitive::<UInt8Type>().values();
    let blocked_code_len = blocked_ex_code_bytes(dim, ex_bits);
    let mut blocked_values = vec![0u8; seq_codes.len() * blocked_code_len];
    for (seq_row, blocked_row) in seq_values
        .chunks_exact(seq_code_len)
        .zip(blocked_values.chunks_exact_mut(blocked_code_len))
    {
        repack_sequential_row(seq_row, dim, ex_bits, blocked_row);
    }
    Ok(FixedSizeListArray::try_new_from_values(
        UInt8Array::from(blocked_values),
        blocked_code_len as i32,
    )?)
}

/// Load the ex-code column of an index batch into the blocked kernel layout,
/// accepting both the blocked format and the legacy sequential format. Legacy
/// batches are normalized in place (the sequential column is replaced by the
/// blocked one), so rewrites — remap, optimize merges — always emit the
pub(crate) fn validate_rq_rotated_dim(rotated_dim: usize) -> Result<()> {
    if !rotated_dim.is_multiple_of(8) {
        return Err(Error::invalid_input(format!(
            "RabitQ vector dimension must be divisible by 8, got {rotated_dim}. \
             Rebuild the index."
        )));
    }
    Ok(())
}

/// blocked format and legacy indexes upgrade on their next rewrite.
pub(crate) fn load_blocked_ex_codes(
    batch: RecordBatch,
    rotated_dim: usize,
    num_bits: u8,
) -> Result<(RecordBatch, FixedSizeListArray)> {
    let ex_bits = rabit_ex_bits(num_bits)?;
    if let Some(column) = batch.column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN) {
        let codes = column.as_fixed_size_list().clone();
        let expected_bytes = blocked_ex_code_bytes(rotated_dim, ex_bits);
        if codes.value_length() as usize != expected_bytes {
            return Err(Error::invalid_input(format!(
                "RabitQ ex-code byte width mismatch: column {} has {} bytes, metadata rotated_dim={} ex_bits={} requires {} bytes",
                RABIT_BLOCKED_EX_CODE_COLUMN,
                codes.value_length(),
                rotated_dim,
                ex_bits,
                expected_bytes
            )));
        }
        return Ok((batch, codes));
    }
    let column = batch.column_by_name(RABIT_EX_CODE_COLUMN).ok_or_else(|| {
        Error::invalid_input(format!(
            "RabitQ num_bits={} requires {} column",
            num_bits, RABIT_BLOCKED_EX_CODE_COLUMN
        ))
    })?;
    let codes = column.as_fixed_size_list().clone();
    let expected_bytes = rabit_ex_code_bytes(rotated_dim, ex_bits)?;
    if codes.value_length() as usize != expected_bytes {
        return Err(Error::invalid_input(format!(
            "RabitQ ex-code byte width mismatch: column {} has {} bytes, metadata rotated_dim={} ex_bits={} requires {} bytes",
            RABIT_EX_CODE_COLUMN,
            codes.value_length(),
            rotated_dim,
            ex_bits,
            expected_bytes
        )));
    }
    let blocked = blocked_ex_codes_from_sequential(&codes, rotated_dim, ex_bits)?;
    let ex_code_field = rabit_ex_code_field(rotated_dim, num_bits)?
        .expect("multi-bit RabitQ always has an ex-code field");
    let batch = batch
        .drop_column(RABIT_EX_CODE_COLUMN)?
        .try_with_column(ex_code_field, Arc::new(blocked.clone()))?;
    Ok((batch, blocked))
}

impl RabitDistCalculator<'_> {
    #[inline]
    fn row_major_code(&self, id: usize, code_len: usize) -> &[u8] {
        &self.codes[id * code_len..(id + 1) * code_len]
    }

    #[inline]
    fn binary_ip(&self, id: usize, code_len: usize) -> f32 {
        if self.has_row_major_codes {
            row_major_rq_ip(self.row_major_code(id, code_len), &self.dist_table)
        } else {
            let num_vectors = self.codes.len() / code_len;
            compute_single_rq_distance(self.codes, id, num_vectors, code_len, &self.dist_table)
        }
    }

    /// The score of `id` from its full codes, as [`VectorStore::rerank`] assigns.
    #[inline(always)]
    fn code_distance(&self, id: u32) -> f32 {
        let id = id as usize;
        let code_len = rabit_binary_code_bytes(self.dim);
        let dist = self.binary_ip(id, code_len);

        match self.query_estimator {
            RabitQueryEstimator::ResidualQuery => {
                // distance between quantized residual vector and residual query vector
                let dist_vq_qr = (2.0 * dist - self.sum_q) / self.sqrt_d;
                dist_vq_qr * self.scale_factors[id] + self.add_factors[id] + self.query_factor
            }
            RabitQueryEstimator::RawQuery => {
                let ex_bits = self.num_bits - 1;
                if ex_bits == 0 || self.approx_mode == ApproxMode::Fast {
                    return self.raw_query_binary_distance(id, dist);
                }

                let ex_codes = self
                    .ex_codes
                    .expect("raw-query multi-bit RQ requires ex codes");
                let ex_add_factors = self
                    .ex_add_factors
                    .expect("raw-query multi-bit RQ requires ex add factors");
                let ex_scale_factors = self
                    .ex_scale_factors
                    .expect("raw-query multi-bit RQ requires ex scale factors");
                self.raw_query_multi_bit_exact_distance(
                    id,
                    dist,
                    ex_bits,
                    ex_codes,
                    ex_add_factors,
                    ex_scale_factors,
                )
            }
        }
    }
}

impl DistCalculator for RabitDistCalculator<'_> {
    #[inline(always)]
    fn distance(&self, id: u32) -> f32 {
        if let Some(pair) = &self.pair {
            let (id, mut dist) = (id as usize, [0.0]);
            pair.kernel.distances(pair.row, id..id + 1, &mut dist);
            return dist[0];
        }
        if let Some(walk) = &self.walk {
            let id = id as usize;
            return self.raw_query_binary_distance(id, walk.ip(id));
        }
        self.code_distance(id)
    }

    fn in_range(&self, id: u32, dist: f32, lower: f32, upper: f32) -> bool {
        let Some(walk) = &self.walk else {
            return dist >= lower && dist < upper;
        };
        // The walk score lies within the walk query's error plus twice RaBitQ's
        // 1-bit bound (w.h.p.) of the reranked score.
        let error = self.error_factors.map_or(f32::INFINITY, |error_factors| {
            let row = id as usize;
            2.0 * error_factors[row] * self.query_error
                + self.scale_factors[row].abs() * walk.ip_error_bound()
        });
        if dist + error < lower || dist - error >= upper {
            return false;
        }
        if dist - error >= lower && dist + error < upper {
            return true;
        }
        let reranked = self.code_distance(id);
        reranked >= lower && reranked < upper
    }

    #[inline(always)]
    fn distance_all(&self, _: usize) -> Vec<f32> {
        let mut dists = Vec::new();
        let mut quantized_dists = Vec::new();
        let mut quantized_dists_table = Vec::new();
        let mut hacc_quantized_dists = Vec::new();
        self.distance_all_with_scratch(
            0,
            &mut dists,
            &mut quantized_dists,
            &mut quantized_dists_table,
            &mut hacc_quantized_dists,
        );
        dists
    }

    #[inline(always)]
    fn distance_all_with_scratch(
        &self,
        _: usize,
        dists: &mut Vec<f32>,
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) {
        let code_len = rabit_binary_code_bytes(self.dim);
        let n = self.codes.len() / code_len;
        if n == 0 {
            dists.clear();
            quantized_dists.clear();
            return;
        }

        if self.query_estimator == RabitQueryEstimator::ResidualQuery
            || self.num_bits == 1
            || self.approx_mode == ApproxMode::Fast
        {
            self.one_bit_distances_with_scratch(
                n,
                code_len,
                dists,
                quantized_dists,
                quantized_dists_table,
                hacc_quantized_dists,
            );
            return;
        }

        let simd_len = self.binary_distances_with_scratch(
            n,
            code_len,
            dists,
            quantized_dists,
            quantized_dists_table,
            hacc_quantized_dists,
        );

        self.apply_raw_query_multi_bit_distances(
            simd_len,
            dists,
            quantized_dists,
            quantized_dists_table,
        );
    }

    #[inline(always)]
    fn prefetch(&self, id: u32) {
        if self.pair.is_some() {
            return;
        }
        let id = id as usize;
        if let Some(walk) = &self.walk {
            // The walk reads the sign words and the add/scale columns.
            walk.prefetch(id);
            do_prefetch(&self.add_factors[id..id + 1]);
            do_prefetch(&self.scale_factors[id..id + 1]);
        } else if let Some(ex) = self.ex_codes
            && self.ex_code_len > 0
        {
            // `rerank` rescores with the ex codes.
            let off = id * self.ex_code_len;
            do_prefetch(&ex[off..off + self.ex_code_len]);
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
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }
        let eligible_row = |id| {
            let address = row_id(id);
            mask.is_none_or(|mask| mask.selected(address))
                .then_some(address)
        };
        if let Some(reason) = self.raw_query_lower_bound_gating_disabled_reason() {
            record_rabit_prune_bypass(reason);
            self.distance_all_with_scratch(
                k,
                dists,
                quantized_dists,
                quantized_dists_table,
                hacc_quantized_dists,
            );
            accumulate_distances_into_heap(k, lower_bound, upper_bound, eligible_row, res, dists);
            return;
        }

        self.accumulate_raw_query_multi_bit_topk_dense_with_scratch(
            k,
            lower_bound,
            upper_bound,
            |_| u16::MAX,
            eligible_row,
            res,
            dists,
            quantized_dists,
            quantized_dists_table,
            hacc_quantized_dists,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_selected_topk_with_scratch(
        &self,
        k: usize,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
        offsets: &[u32],
        row_id: impl Fn(u32) -> u64,
        res: &mut BinaryHeap<OrderedNode<u64>>,
        dists: &mut Vec<f32>,
        u16_scratch: &mut Vec<u16>,
        u8_scratch: &mut Vec<u8>,
        u32_scratch: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }
        let n = self.codes.len() / rabit_binary_code_bytes(self.dim);
        let bypass = self.raw_query_lower_bound_gating_disabled_reason();
        if offsets.is_empty() {
            if let Some(reason) = bypass {
                record_rabit_prune_bypass(reason);
            } else if n != 0 {
                record_rabit_prune_stats(&RabitPruneCounters::default());
            }
            return;
        }
        if bypass.is_none()
            && offsets.len() > n / PRUNE_LANES
            && offsets.last().is_some_and(|&last| (last as usize) < n)
            && offsets.is_sorted_by(|a, b| a < b)
        {
            // These unique offsets are the exact visibility result in this
            // partition, including deletions and ownership. Equal cardinality
            // proves all-pass without a second lookup of the partition IDs.
            if offsets.len() == n {
                self.accumulate_topk_with_scratch(
                    k,
                    lower_bound,
                    upper_bound,
                    row_id,
                    res,
                    dists,
                    u16_scratch,
                    u8_scratch,
                    u32_scratch,
                );
                return;
            }
            // At the same selectivity, clustered matches can fill SIMD groups
            // while scattered matches leave only one or two lanes per group.
            let occupied_groups = 1 + offsets
                .windows(2)
                .filter(|pair| pair[0] / PRUNE_LANES as u32 != pair[1] / PRUNE_LANES as u32)
                .count();
            if offsets.len() / occupied_groups >= 4 {
                let mut remaining = offsets;
                self.accumulate_raw_query_multi_bit_topk_dense_with_scratch(
                    k,
                    lower_bound,
                    upper_bound,
                    |group| take_eligible_lanes(&mut remaining, group),
                    |offset| Some(row_id(offset)),
                    res,
                    dists,
                    u16_scratch,
                    u8_scratch,
                    u32_scratch,
                );
                return;
            }
        }
        self.accumulate_filtered_topk_with_scratch(
            k,
            lower_bound,
            upper_bound,
            offsets.iter().map(|&offset| (offset, row_id(offset))),
            |_| true,
            res,
            dists,
            u16_scratch,
            u8_scratch,
            u32_scratch,
        );
    }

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
        quantized_dists: &mut Vec<u16>,
        quantized_dists_table: &mut Vec<u8>,
        hacc_quantized_dists: &mut Vec<u32>,
    ) {
        if k == 0 {
            return;
        }
        if let Some(reason) = self.raw_query_lower_bound_gating_disabled_reason() {
            record_rabit_prune_bypass(reason);
            self.distance_all_with_scratch(
                k,
                dists,
                quantized_dists,
                quantized_dists_table,
                hacc_quantized_dists,
            );
            accumulate_filtered_distances_into_heap(
                k,
                lower_bound,
                upper_bound,
                row_ids,
                accept_row,
                res,
                dists,
            );
            return;
        }

        self.accumulate_raw_query_multi_bit_topk_with_scratch(
            k,
            lower_bound,
            upper_bound,
            row_ids
                .filter(|(_, row_id)| accept_row(*row_id))
                .map(|(id, row_id)| (id as usize, row_id)),
            res,
            dists,
            quantized_dists,
            quantized_dists_table,
            hacc_quantized_dists,
        );
    }
}

fn accumulate_distances_into_heap(
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    row_id: impl Fn(u32) -> Option<u64>,
    res: &mut BinaryHeap<OrderedNode<u64>>,
    dists: &[f32],
) {
    let lower_bound = lower_bound.unwrap_or(f32::MIN).into();
    let upper_bound = upper_bound.unwrap_or(f32::MAX).into();
    let mut max_dist = res.peek().map(|node| node.dist);
    for (id, dist) in dists.iter().copied().enumerate() {
        let dist = OrderedFloat(dist);
        if dist < lower_bound || dist >= upper_bound {
            continue;
        }
        if res.len() < k {
            let Some(row_id) = row_id(id as u32) else {
                continue;
            };
            res.push(OrderedNode::new(row_id, dist));
            if res.len() == k {
                max_dist = res.peek().map(|node| node.dist);
            }
        } else if max_dist.is_some_and(|max_dist| max_dist > dist) {
            let Some(row_id) = row_id(id as u32) else {
                continue;
            };
            {
                let mut top = res.peek_mut().unwrap();
                top.id = row_id;
                top.dist = dist;
            }
            max_dist = res.peek().map(|node| node.dist);
        }
    }
}

fn accumulate_filtered_distances_into_heap(
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    row_ids: impl Iterator<Item = (u32, u64)>,
    accept_row: impl Fn(u64) -> bool,
    res: &mut BinaryHeap<OrderedNode<u64>>,
    dists: &[f32],
) {
    let lower_bound = lower_bound.unwrap_or(f32::MIN).into();
    let upper_bound = upper_bound.unwrap_or(f32::MAX).into();
    let mut max_dist = res.peek().map(|node| node.dist);
    for (id, row_id) in row_ids {
        if !accept_row(row_id) {
            continue;
        }
        let Some(dist) = dists.get(id as usize).copied() else {
            continue;
        };
        let dist = OrderedFloat(dist);
        if dist < lower_bound || dist >= upper_bound {
            continue;
        }
        if res.len() < k {
            res.push(OrderedNode::new(row_id, dist));
            if res.len() == k {
                max_dist = res.peek().map(|node| node.dist);
            }
        } else if max_dist.is_some_and(|max_dist| max_dist > dist) {
            {
                let mut top = res.peek_mut().unwrap();
                top.id = row_id;
                top.dist = dist;
            }
            max_dist = res.peek().map(|node| node.dist);
        }
    }
}

impl VectorStore for RabitQuantizationStorage {
    type DistanceCalculator<'a> = RabitDistCalculator<'a>;

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch> + Send> {
        // On disk and in the partition cache codec, the sign column uses
        // FastScan's packed layout.
        let batch = if self.has_row_major_codes() {
            let (field, size, _, nulls) = self.codes.clone().into_parts();
            let packed = FixedSizeListArray::try_new(
                field,
                size,
                Arc::new(pack_code_values(&self.codes)),
                nulls,
            )?;
            self.batch
                .replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(packed))?
        } else {
            self.batch.clone()
        };
        Ok(std::iter::once(batch))
    }

    fn append_batch(&self, _batch: RecordBatch, _vector_column: &str) -> Result<Self> {
        unimplemented!("RabitQ does not support append_batch")
    }

    fn len(&self) -> usize {
        self.batch.num_rows()
    }

    fn row_id(&self, id: u32) -> u64 {
        self.row_ids.value(id as usize)
    }

    fn row_ids(&self) -> impl Iterator<Item = &u64> {
        self.row_ids.values().iter()
    }

    fn row_ids_slice(&self) -> Option<&[u64]> {
        Some(self.row_ids.values().as_ref())
    }

    fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    // qr = (q-c)
    #[inline(never)]
    fn dist_calculator(&self, qr: Arc<dyn Array>, dist_q_c: f32) -> Self::DistanceCalculator<'_> {
        let code_dim = self.code_dim();
        let rotated_qr = self.rotate_query_vector(code_dim, &qr);
        let dist_table = build_dist_table_direct::<Float32Type>(&rotated_qr);
        let query_factors = match self.metadata.query_estimator {
            RabitQueryEstimator::ResidualQuery => RabitQueryFactors {
                add_scale: 1.0,
                add_offset: 0.0,
                add: self.residual_query_factor(dist_q_c),
                error: 0.0,
            },
            RabitQueryEstimator::RawQuery => self.raw_query_factors(dist_q_c, &rotated_qr, None),
        };
        let sum_q = rotated_qr.iter().copied().sum();
        // The kernels read the rotated query directly; only unaligned dims
        // need a zero-padded copy.
        let ex_query = if code_dim.is_multiple_of(EX_DOT_BLOCK_DIMS) {
            rotated_qr
        } else {
            let mut padded = vec![0.0; padded_query_len(code_dim)];
            pad_query_into(&rotated_qr, &mut padded);
            padded
        };

        self.distance_calculator_from_parts(RabitDistCalculatorParts {
            dim: code_dim,
            dist_table: Cow::Owned(dist_table),
            ex_query: Cow::Owned(ex_query),
            sum_q,
            query_factors,
            approx_mode: ApproxMode::Normal,
            raw_query: None,
        })
    }

    // qr = (q-c)
    #[inline(never)]
    fn dist_calculator_with_scratch<'a>(
        &'a self,
        qr: Arc<dyn Array>,
        dist_q_c: f32,
        residual: Option<QueryResidual<'a>>,
        f32_scratch: &'a mut Vec<f32>,
        options: DistanceCalculatorOptions,
    ) -> Self::DistanceCalculator<'a> {
        let code_dim = self.code_dim();
        if let (
            RabitQueryEstimator::RawQuery,
            Some(QueryResidual::RabitRawQuery {
                rotated_centroid,
                query: Some(raw_query),
            }),
        ) = (self.metadata.query_estimator, residual)
        {
            debug_assert_eq!(raw_query.code_dim, code_dim);
            debug_assert_eq!(raw_query.ex_bits, self.metadata.num_bits - 1);
            let query_factors =
                self.raw_query_factors(dist_q_c, &raw_query.rotated_query, rotated_centroid);
            return self.distance_calculator_from_parts(RabitDistCalculatorParts {
                dim: code_dim,
                dist_table: Cow::Borrowed(raw_query.dist_table()),
                ex_query: Cow::Borrowed(kernel_query(
                    &raw_query.rotated_query,
                    &raw_query.ex_query,
                )),
                sum_q: raw_query.sum_q,
                query_factors,
                approx_mode: options.approx_mode,
                raw_query: Some(raw_query),
            });
        }

        let dist_table_len = code_dim * 4;
        let ex_bits = self.metadata.num_bits - 1;
        // The kernels read the rotated query in place; a zero-padded copy is
        // only needed when the rotated dim is not block-aligned.
        let ex_query_table_len = if ex_bits == 0 || code_dim.is_multiple_of(EX_DOT_BLOCK_DIMS) {
            0
        } else {
            padded_query_len(code_dim)
        };
        f32_scratch.resize(code_dim + dist_table_len + ex_query_table_len, 0.0);

        let query_factors;
        let sum_q = {
            let (rotated_qr, remaining) = f32_scratch.split_at_mut(code_dim);
            let (dist_table, ex_query) = remaining.split_at_mut(dist_table_len);
            match residual {
                Some(QueryResidual::Centroid(residual_centroid)) => {
                    self.rotate_query_vector_into(
                        code_dim,
                        &qr,
                        Some(residual_centroid),
                        rotated_qr,
                    );
                }
                Some(QueryResidual::RabitRawQuery { .. }) | None => {
                    self.rotate_query_vector_into(code_dim, &qr, None, rotated_qr);
                }
            }
            query_factors = match (self.metadata.query_estimator, residual) {
                (RabitQueryEstimator::ResidualQuery, _) => RabitQueryFactors {
                    add_scale: 1.0,
                    add_offset: 0.0,
                    add: self.residual_query_factor(dist_q_c),
                    error: 0.0,
                },
                (
                    RabitQueryEstimator::RawQuery,
                    Some(QueryResidual::RabitRawQuery {
                        rotated_centroid, ..
                    }),
                ) => self.raw_query_factors(dist_q_c, rotated_qr, rotated_centroid),
                (RabitQueryEstimator::RawQuery, _) => {
                    self.raw_query_factors(dist_q_c, rotated_qr, None)
                }
            };
            build_dist_table_direct_into::<Float32Type>(rotated_qr, dist_table);
            if ex_query_table_len > 0 {
                pad_query_into(rotated_qr, ex_query);
            }
            rotated_qr.iter().copied().sum()
        };

        let ex_query_start = code_dim + dist_table_len;
        self.distance_calculator_from_parts(RabitDistCalculatorParts {
            dim: code_dim,
            dist_table: Cow::Borrowed(&f32_scratch[code_dim..ex_query_start]),
            ex_query: Cow::Borrowed(kernel_query(
                &f32_scratch[..code_dim],
                &f32_scratch[ex_query_start..ex_query_start + ex_query_table_len],
            )),
            sum_q,
            query_factors,
            approx_mode: options.approx_mode,
            raw_query: None,
        })
    }

    #[inline(never)]
    fn dist_calculator_canonical_with_scratch<'a>(
        &'a self,
        qr: Arc<dyn Array>,
        dist_q_c: f32,
        residual: Option<QueryResidual<'a>>,
        f32_scratch: &'a mut Vec<f32>,
        options: DistanceCalculatorOptions,
    ) -> Self::DistanceCalculator<'a> {
        let code_dim = self.code_dim();
        if let (
            RabitQueryEstimator::RawQuery,
            Some(QueryResidual::RabitRawQuery {
                rotated_centroid,
                query: Some(raw_query),
            }),
        ) = (self.metadata.query_estimator, residual)
        {
            debug_assert_eq!(raw_query.code_dim, code_dim);
            debug_assert_eq!(raw_query.ex_bits, self.metadata.num_bits - 1);
            let query_factors = self.raw_query_factors_canonical(
                dist_q_c,
                &raw_query.rotated_query,
                rotated_centroid,
            );
            return self
                .distance_calculator_from_parts(RabitDistCalculatorParts {
                    dim: code_dim,
                    dist_table: Cow::Borrowed(raw_query.dist_table()),
                    ex_query: Cow::Borrowed(kernel_query(
                        &raw_query.rotated_query,
                        &raw_query.ex_query,
                    )),
                    sum_q: raw_query.sum_q,
                    query_factors,
                    approx_mode: options.approx_mode,
                    raw_query: Some(raw_query),
                })
                .with_canonical_scalar();
        }

        let dist_table_len = code_dim * 4;
        let ex_bits = self.metadata.num_bits - 1;
        let ex_query_table_len = if ex_bits == 0 || code_dim.is_multiple_of(EX_DOT_BLOCK_DIMS) {
            0
        } else {
            padded_query_len(code_dim)
        };
        f32_scratch.resize(code_dim + dist_table_len + ex_query_table_len, 0.0);

        let query_factors;
        let sum_q = {
            let (rotated_qr, remaining) = f32_scratch.split_at_mut(code_dim);
            let (dist_table, ex_query) = remaining.split_at_mut(dist_table_len);
            match residual {
                Some(QueryResidual::Centroid(residual_centroid)) => {
                    self.rotate_query_vector_canonical_into(
                        code_dim,
                        &qr,
                        Some(residual_centroid),
                        rotated_qr,
                    );
                }
                Some(QueryResidual::RabitRawQuery { .. }) | None => {
                    self.rotate_query_vector_canonical_into(code_dim, &qr, None, rotated_qr);
                }
            }
            query_factors = match (self.metadata.query_estimator, residual) {
                (RabitQueryEstimator::ResidualQuery, _) => RabitQueryFactors {
                    add_scale: 1.0,
                    add_offset: 0.0,
                    add: self.residual_query_factor(dist_q_c),
                    error: 0.0,
                },
                (
                    RabitQueryEstimator::RawQuery,
                    Some(QueryResidual::RabitRawQuery {
                        rotated_centroid, ..
                    }),
                ) => self.raw_query_factors_canonical(dist_q_c, rotated_qr, rotated_centroid),
                (RabitQueryEstimator::RawQuery, _) => {
                    self.raw_query_factors_canonical(dist_q_c, rotated_qr, None)
                }
            };
            build_dist_table_direct_into::<Float32Type>(rotated_qr, dist_table);
            if ex_query_table_len > 0 {
                pad_query_into(rotated_qr, ex_query);
            }
            rotated_qr.iter().copied().sum()
        };

        let ex_query_start = code_dim + dist_table_len;
        self.distance_calculator_from_parts(RabitDistCalculatorParts {
            dim: code_dim,
            dist_table: Cow::Borrowed(&f32_scratch[code_dim..ex_query_start]),
            ex_query: Cow::Borrowed(kernel_query(
                &f32_scratch[..code_dim],
                &f32_scratch[ex_query_start..ex_query_start + ex_query_table_len],
            )),
            sum_q,
            query_factors,
            approx_mode: options.approx_mode,
            raw_query: None,
        })
        .with_canonical_scalar()
    }

    fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
        let (scorer, rows) = self
            .pairs
            .as_deref()
            .expect("graph builds stage their rows with VectorStore::with_centroid");
        let kernel = scorer
            .kernel(rows, rows)
            .expect("staged rows bind to their own scorer");
        let mut calc = self.distance_calculator_from_parts(RabitDistCalculatorParts {
            dim: self.code_dim(),
            dist_table: Cow::Owned(Vec::new()),
            ex_query: Cow::Owned(Vec::new()),
            sum_q: 0.0,
            query_factors: RabitQueryFactors {
                add_scale: 1.0,
                add_offset: 0.0,
                add: 0.0,
                error: 0.0,
            },
            approx_mode: ApproxMode::Normal,
            raw_query: None,
        });
        calc.pair = Some(PairAnchor {
            kernel,
            row: id as usize,
        });
        calc
    }

    fn graph_dist_calculator(
        &self,
        query: ArrayRef,
        dist_q_c: f32,
    ) -> Self::DistanceCalculator<'_> {
        let mut calc = self.dist_calculator(query, dist_q_c);
        if let Some(signs) = &self.walk_signs {
            calc.walk = Some(OneBitWalk::new(signs, &calc.ex_query[..calc.dim]));
        }
        calc
    }

    fn for_graph_search(mut self) -> Self {
        // The walk wraps its inner products with the raw-query factors.
        if self.metadata.query_estimator == RabitQueryEstimator::RawQuery
            && self.walk_signs.is_none()
        {
            let code_len = self.codes.value_length() as usize;
            let row_stride = code_len.next_multiple_of(size_of::<u64>());
            let mut signs = MutableBuffer::from_len_zeroed(self.codes.len() * row_stride);
            unpack_code_bytes(&self.codes, row_stride, &mut signs);
            #[cfg(target_endian = "big")]
            for word in signs.typed_data_mut::<u64>() {
                *word = u64::from_le(*word);
            }

            let signs = ScalarBuffer::<u64>::from(signs);
            if can_share_walk_signs(&self.codes) {
                let codes = UInt8Array::new(ScalarBuffer::from(signs.inner().clone()), None);
                let (field, size, _, nulls) = self.codes.into_parts();
                self.codes = FixedSizeListArray::try_new(field, size, Arc::new(codes), nulls)
                    .expect("unpacked signs preserve the code column type and length");
                self.batch = self
                    .batch
                    .replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(self.codes.clone()))
                    .expect("the unpacked sign column matches the original schema");
            }
            self.walk_signs = Some(signs);
        }
        self
    }

    fn rerank(&self, query: ArrayRef, dist_q_c: f32, results: &mut [OrderedNode]) -> bool {
        if self.walk_signs.is_none() {
            return false;
        }
        // Rescore the walk's candidates with the full query and codes.
        let calc = self.dist_calculator(query, dist_q_c);
        for i in 0..results.len() {
            if let Some(next) = results.get(i + 1) {
                calc.prefetch(next.id);
            }
            results[i].dist = OrderedFloat(calc.distance(results[i].id));
        }
        results.sort_unstable_by_key(|node| node.dist);
        true
    }

    fn with_centroid(mut self, centroid: &dyn Array) -> Result<Self> {
        let mut metadata = self.metadata.clone();
        metadata.packed = !self.has_row_major_codes();
        let rq: RabitQuantizer =
            RabitQuantizer::from_metadata(&metadata, self.distance_type)?.try_into()?;
        let scorer = RQPairScorer::new(&rq, make_array(centroid.to_data()), self.distance_type)?;
        let rows = RecordBatch::try_from_iter(
            scorer
                .stage(&self.batch, 0..self.len())?
                .into_iter()
                .map(|(field, column)| (field.name().clone(), column)),
        )?;
        self.pairs = Some(Arc::new((scorer, rows)));
        Ok(self)
    }
}

const LOWBIT_IDX: [usize; 16] = {
    let mut array = [0; 16];
    let mut i = 1;
    while i < 16 {
        array[i] = i.trailing_zeros() as usize;
        i += 1;
    }
    array
};

fn get_column(
    quantization_code: &[u8],
    code_len: usize,
    row: usize,
    col_idx: usize,
    codes: &mut [u8; 32],
) {
    for (i, code) in codes.iter_mut().enumerate() {
        let vec_idx = row + i;
        *code = quantization_code[vec_idx * code_len + col_idx];
    }
}

pub fn pack_codes(codes: &FixedSizeListArray) -> FixedSizeListArray {
    FixedSizeListArray::try_new_from_values(pack_code_values(codes), codes.value_length()).unwrap()
}

fn pack_code_values(codes: &FixedSizeListArray) -> UInt8Array {
    let code_len = codes.value_length() as usize;

    // round up num of vectors to multiple of batch size (32)
    let num_blocks = codes.len() / BATCH_SIZE;
    let num_packed_vectors = num_blocks * BATCH_SIZE;

    // calculate total size for packed blocks
    // we pack each 32 vectors into a block, each block contains 2 codes (1byte) of each vector
    // so every 32 vectors would produce code_len blocks
    // the low 16 bytes of each block is the codes for the low 4 bits of each vector
    // the high 16 bytes of each block is the codes for the high 4 bits of each vector
    let mut blocks = vec![0u8; codes.values().len()];

    let codes_values = codes
        .slice(0, num_packed_vectors)
        .values()
        .as_primitive::<UInt8Type>()
        .clone();
    let codes_values = codes_values.values();

    // Pack codes batch by batch
    // Each batch contains codes for 32 vectors
    let mut col = [0u8; 32];
    let mut col_0 = [0u8; 32]; // lower 4 bits
    let mut col_1 = [0u8; 32]; // higher 4 bits
    for row in (0..num_packed_vectors).step_by(BATCH_SIZE) {
        // Get quantization codes for each column for each batch
        // i.e., we get the codes for 8 dims of 32 vectors and reorganize the data layout
        // based on the shuffle SIMD instruction used during querying
        for i in 0..code_len {
            get_column(codes_values, code_len, row, i, &mut col);

            for j in 0..32 {
                col_0[j] = col[j] & 0xF;
                col_1[j] = col[j] >> 4;
            }

            let block_offset = (row / BATCH_SIZE) * code_len * BATCH_SIZE + i * BATCH_SIZE;
            for j in 0..16 {
                // The lower 4 bits represent vector 0 to 15
                // The upper 4 bits represent vector 16 to 31
                let val0 = col_0[PERM0[j]] | (col_0[PERM0[j] + 16] << 4);
                let val1 = col_1[PERM0[j]] | (col_1[PERM0[j] + 16] << 4);
                blocks[block_offset + j] = val0;
                blocks[block_offset + j + 16] = val1;
            }
        }
    }

    // For the leftover `< 32` tail rows, transpose directly into `blocks[offset..]`
    // so packing never allocates a duplicate scratch buffer alongside `blocks`.
    let tail_rows = codes.len() - num_packed_vectors;
    if tail_rows > 0 {
        let offset = num_packed_vectors * code_len;
        let tail_src = &codes.values().as_primitive::<UInt8Type>().values()[offset..];
        transpose_u8_into(tail_src, &mut blocks[offset..], tail_rows, code_len);
    }

    assert_eq!(blocks.len(), codes.values().len());
    UInt8Array::from(blocks)
}

// Inverse of pack_codes
pub fn unpack_codes(codes: &FixedSizeListArray) -> FixedSizeListArray {
    let code_len = codes.value_length();
    let mut unpacked = vec![0u8; codes.values().len()];
    unpack_code_bytes(codes, code_len as usize, &mut unpacked);

    FixedSizeListArray::try_new_from_values(UInt8Array::from(unpacked), code_len).unwrap()
}

fn can_share_walk_signs(codes: &FixedSizeListArray) -> bool {
    // The packed column's child validity is in FastScan order.
    cfg!(target_endian = "little")
        && (codes.value_length() as usize).is_multiple_of(size_of::<u64>())
        && codes.values().null_count() == 0
}

/// Decode FastScan's packed signs directly into the caller's row-major buffer.
/// Rows may include zero padding for a native word view.
fn unpack_code_bytes(codes: &FixedSizeListArray, row_stride: usize, unpacked: &mut [u8]) {
    let code_len = codes.value_length() as usize;
    let num_vectors = codes.len();
    let num_packed_vectors = num_vectors / BATCH_SIZE * BATCH_SIZE;
    let codes_values = codes.values().as_primitive::<UInt8Type>().values();
    let (packed, tail) = codes_values.split_at(num_packed_vectors * code_len);
    let (rows, tail_rows) = unpacked.split_at_mut(num_packed_vectors * row_stride);

    unpack_code_blocks(packed, code_len, row_stride, rows);

    // Transpose the column-major remainder back to row-major order.
    let remainder = num_vectors - num_packed_vectors;
    for row in 0..remainder {
        for col in 0..code_len {
            tail_rows[row * row_stride + col] = tail[col * remainder + row];
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn use_unpack_512_neon(code_len: usize, row_stride: usize) -> bool {
    code_len == SIGN_BYTES_512
        && row_stride == SIGN_BYTES_512
        && std::arch::is_aarch64_feature_detected!("neon")
}

pub(super) fn unpack_code_blocks(
    packed: &[u8],
    code_len: usize,
    row_stride: usize,
    unpacked: &mut [u8],
) {
    if packed.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if code_len == SIGN_BYTES_512
        && row_stride == SIGN_BYTES_512
        && is_x86_feature_detected!("avx2")
    {
        // SAFETY: the gate verifies AVX2, and the caller split both slices
        // after the same number of full batches.
        unsafe { unpack_512_blocks(packed, unpacked) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if use_unpack_512_neon(code_len, row_stride) {
        // SAFETY: the gate verifies NEON, and the caller split both slices
        // after the same number of full batches.
        unsafe { unpack_512_blocks(packed, unpacked) };
        return;
    }
    unpack_code_blocks_scalar(packed, code_len, row_stride, unpacked);
}

pub(super) fn unpack_code_blocks_scalar(
    packed: &[u8],
    code_len: usize,
    row_stride: usize,
    unpacked: &mut [u8],
) {
    for batch_idx in 0..packed.len() / (code_len * BATCH_SIZE) {
        let block_start = batch_idx * code_len * BATCH_SIZE;

        for i in 0..code_len {
            let block_offset = block_start + i * BATCH_SIZE;
            let block = &packed[block_offset..block_offset + BATCH_SIZE];

            // Reverse the permutation
            for j in 0..16 {
                let val0 = block[j];
                let val1 = block[j + 16];

                let low_0 = val0 & 0xF;
                let high_0 = val0 >> 4;
                let low_1 = val1 & 0xF;
                let high_1 = val1 >> 4;

                let vec_idx_0 = batch_idx * BATCH_SIZE + PERM0[j];
                let vec_idx_1 = batch_idx * BATCH_SIZE + PERM0[j] + 16;

                unpacked[vec_idx_0 * row_stride + i] = low_0 | (low_1 << 4);
                unpacked[vec_idx_1 * row_stride + i] = high_0 | (high_1 << 4);
            }
        }
    }
}

/// Build a row-id remapping for the rows present in this partition from a
/// fragment-reuse index, mirroring the PQ storage frag-reuse path.
///
/// Returns `None` when there is nothing to do (no fragment-reuse index, or the
/// index leaves every present row id unchanged), so callers keep the zero-cost
/// no-op path. Otherwise, returns a `HashMap` mapping every affected old row id
/// to `Some(new_id)` for surviving rows or `None` for rows whose covering
/// fragment was compacted away, suitable for `RabitQuantizationStorage::remap`.
fn build_frag_reuse_mapping(
    fri: Option<&dyn RowIdRemapper>,
    row_ids: &UInt64Array,
) -> Option<HashMap<u64, Option<u64>>> {
    let fri = fri?;
    let has_nulls = row_ids.null_count() > 0;
    let mut mapping: HashMap<u64, Option<u64>> = HashMap::new();
    for (idx, &row_id) in row_ids.values().iter().enumerate() {
        if has_nulls && row_ids.is_null(idx) {
            continue;
        }
        match fri.remap_row_id(row_id) {
            Some(new_id) if new_id == row_id => {}
            mapped => {
                mapping.insert(row_id, mapped);
            }
        }
    }
    if mapping.is_empty() && !has_nulls {
        None
    } else {
        Some(mapping)
    }
}

#[async_trait]
impl QuantizerStorage for RabitQuantizationStorage {
    type Metadata = RabitQuantizationMetadata;

    fn try_from_sign_plane_for_full(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
    ) -> Result<Self> {
        Self::try_from_sign_plane_for_full(batch, metadata, distance_type)
    }

    fn try_from_batch(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        fri: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let fri = fri.map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
        Self::try_from_batch_with_remapper(batch, metadata, distance_type, fri)
    }

    fn try_from_batch_with_remapper(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        fri: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let distance_type = match (metadata.query_estimator, distance_type) {
            (RabitQueryEstimator::RawQuery, DistanceType::Cosine) => DistanceType::L2,
            _ => distance_type,
        };
        validate_rq_num_bits(metadata.num_bits)?;
        // The FastScan LUT is `4 * rotated_dim` bytes while the kernels index it
        // as `BATCH_SIZE * rotated_dim.div_ceil(8)`, so the two agree only when
        // the dimension is a multiple of 8. `RabitQuantizer::build` has rejected
        // a non-multiple since #6024, but an index written before that still
        // loads here, and the AVX-512, AVX2 and NEON kernels read the LUT
        // through unchecked raw pointers. Only the scalar fallback panics.
        //
        // This has to go through `rotated_dim()`, not `metadata.code_dim`:
        // `code_dim` was added by #6024 itself, so it deserializes to 0 for the
        // very indices this rejects, and `rotated_dim()` recovers the real
        // dimension from the rotation matrix that `parse_buffer` backfills.
        let rotated_dim = metadata.rotated_dim();
        validate_rq_rotated_dim(rotated_dim)?;
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().clone();
        let codes = batch[RABIT_CODE_COLUMN].as_fixed_size_list().clone();
        // `rotated_dim() == 0` means the metadata never recorded a code
        // dimension, so the width check below could only ever report that the
        // column needs 0 bytes. Reject up front with the real cause.
        if metadata.rotated_dim() == 0 {
            return Err(Error::corrupt_file_named(
                "rabitq metadata",
                format!(
                    "no code dimension: code_dim is 0 and the rotation matrix is not loaded \
                     (rotation_type={:?}, rotate_mat_position={:?})",
                    metadata.rotation_type, metadata.rotate_mat_position
                ),
            ));
        }
        let expected_code_bytes = metadata.binary_code_bytes();
        if codes.value_length() as usize != expected_code_bytes {
            return Err(Error::invalid_input(format!(
                "RabitQ code byte width mismatch: column {} has {} bytes, metadata rotated_dim={} requires {} bytes",
                RABIT_CODE_COLUMN,
                codes.value_length(),
                metadata.rotated_dim(),
                expected_code_bytes
            )));
        }
        let add_factors = batch[ADD_FACTORS_COLUMN]
            .as_primitive::<Float32Type>()
            .clone();
        let scale_factors = batch[SCALE_FACTORS_COLUMN]
            .as_primitive::<Float32Type>()
            .clone();
        let error_factors = batch
            .column_by_name(ERROR_FACTORS_COLUMN)
            .map(|factors| factors.as_primitive::<Float32Type>().clone());
        let ex_bits = rabit_ex_bits(metadata.num_bits)?;
        let mut batch = batch;
        let mut ex_codes = None;
        let mut ex_add_factors = None;
        let mut ex_scale_factors = None;
        if ex_bits != 0 {
            let (normalized_batch, codes) =
                load_blocked_ex_codes(batch, metadata.rotated_dim(), metadata.num_bits)?;
            batch = normalized_batch;
            ex_codes = Some(codes);
            ex_add_factors = Some(
                batch
                    .column_by_name(EX_ADD_FACTORS_COLUMN)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "RabitQ num_bits={} requires {} column",
                            metadata.num_bits, EX_ADD_FACTORS_COLUMN
                        ))
                    })?
                    .as_primitive::<Float32Type>()
                    .clone(),
            );
            ex_scale_factors = Some(
                batch
                    .column_by_name(EX_SCALE_FACTORS_COLUMN)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "RabitQ num_bits={} requires {} column",
                            metadata.num_bits, EX_SCALE_FACTORS_COLUMN
                        ))
                    })?
                    .as_primitive::<Float32Type>()
                    .clone(),
            );
        } else if metadata.query_estimator == RabitQueryEstimator::RawQuery {
            if batch.column_by_name(EX_ADD_FACTORS_COLUMN).is_some()
                || batch.column_by_name(EX_SCALE_FACTORS_COLUMN).is_some()
                || batch.column_by_name(RABIT_EX_CODE_COLUMN).is_some()
                || batch.column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN).is_some()
            {
                return Err(Error::invalid_input(
                    "RabitQ num_bits=1 raw-query indexes must not contain ex-code columns"
                        .to_string(),
                ));
            }
        } else if batch.column_by_name(RABIT_EX_CODE_COLUMN).is_some()
            || batch.column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN).is_some()
        {
            return Err(Error::invalid_input(format!(
                "RabitQ num_bits={} does not support ex-code columns",
                metadata.num_bits
            )));
        }

        let (batch, codes) = if !metadata.packed {
            let codes = pack_codes(&codes);
            let batch = batch.replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(codes))?;
            let codes = batch[RABIT_CODE_COLUMN].as_fixed_size_list().clone();
            (batch, codes)
        } else {
            (batch, codes)
        };

        let mut metadata = metadata.clone();
        metadata.packed = true;
        let packed_ex_codes =
            maybe_pack_ex_codes(ex_codes.as_ref(), ex_bits, error_factors.as_ref());

        let storage = Self {
            metadata,
            batch,
            distance_type,
            row_ids,
            codes,
            add_factors,
            scale_factors,
            error_factors,
            ex_codes,
            packed_ex_codes,
            ex_add_factors,
            ex_scale_factors,
            sign_rows_may_have_tombstones: false,
            walk_signs: None,
            pairs: None,
        };

        match build_frag_reuse_mapping(fri.as_deref(), &storage.row_ids) {
            Some(mapping) => storage.remap(&RowAddrRemap::direct(mapping)),
            None => Ok(storage),
        }
    }

    fn metadata(&self) -> &Self::Metadata {
        &self.metadata
    }

    async fn load_partition(
        reader: &V1FileReader,
        range: std::ops::Range<usize>,
        distance_type: DistanceType,
        metadata: &Self::Metadata,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        let schema = reader.schema();
        let batch = reader.read_range(range, schema).await?;
        Self::try_from_batch(batch, metadata, distance_type, frag_reuse_index)
    }

    fn remap(&self, mapping: &RowAddrRemap) -> Result<Self> {
        let num_vectors = self.codes.len();
        let num_code_bytes = self.codes.value_length() as usize;
        let codes = self.codes.values().as_primitive::<UInt8Type>().values();
        let mut indices = Vec::with_capacity(num_vectors);
        let mut new_row_ids = Vec::with_capacity(num_vectors);
        let mut new_codes = Vec::with_capacity(codes.len());

        let has_row_major_codes = self.has_row_major_codes();
        let has_nulls = self.row_ids.null_count() > 0;
        for (i, &row_id) in self.row_ids.values().iter().enumerate() {
            if has_nulls && self.row_ids.is_null(i) {
                continue;
            }
            let Some(new_id) = mapping.get(row_id).unwrap_or(Some(row_id)) else {
                continue;
            };
            indices.push(i as u32);
            new_row_ids.push(new_id);
            if has_row_major_codes {
                new_codes.extend_from_slice(&codes[i * num_code_bytes..(i + 1) * num_code_bytes]);
            } else {
                new_codes.extend(get_rq_code(codes, i, num_vectors, num_code_bytes));
            }
        }

        let new_row_ids = UInt64Array::from(new_row_ids);
        let new_codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(new_codes),
            num_code_bytes as i32,
        )?;
        let batch = if new_row_ids.is_empty() {
            RecordBatch::new_empty(self.schema().clone())
        } else {
            let codes = Arc::new(pack_codes(&new_codes));
            self.batch
                .take(&UInt32Array::from(indices))?
                .replace_column_by_name(ROW_ID, Arc::new(new_row_ids.clone()))?
                .replace_column_by_name(RABIT_CODE_COLUMN, codes)?
        };
        let codes = batch[RABIT_CODE_COLUMN].as_fixed_size_list().clone();
        let add_factors = batch[ADD_FACTORS_COLUMN]
            .as_primitive::<Float32Type>()
            .clone();
        let scale_factors = batch[SCALE_FACTORS_COLUMN]
            .as_primitive::<Float32Type>()
            .clone();
        let error_factors = batch
            .column_by_name(ERROR_FACTORS_COLUMN)
            .map(|factors| factors.as_primitive::<Float32Type>().clone());
        let ex_bits = rabit_ex_bits(self.metadata.num_bits)?;
        let (batch, ex_codes) = if ex_bits == 0 {
            (batch, None)
        } else {
            // `self.batch` is already normalized at load, so this is a
            // zero-copy column lookup.
            let (batch, codes) =
                load_blocked_ex_codes(batch, self.metadata.rotated_dim(), self.metadata.num_bits)?;
            (batch, Some(codes))
        };
        let packed_ex_codes =
            maybe_pack_ex_codes(ex_codes.as_ref(), ex_bits, error_factors.as_ref());
        let ex_add_factors = batch
            .column_by_name(EX_ADD_FACTORS_COLUMN)
            .map(|factors| factors.as_primitive::<Float32Type>().clone());
        let ex_scale_factors = batch
            .column_by_name(EX_SCALE_FACTORS_COLUMN)
            .map(|factors| factors.as_primitive::<Float32Type>().clone());

        Ok(Self {
            metadata: self.metadata.clone(),
            distance_type: self.distance_type,
            batch,
            codes,
            add_factors,
            scale_factors,
            error_factors,
            ex_codes,
            packed_ex_codes,
            ex_add_factors,
            ex_scale_factors,
            row_ids: new_row_ids,
            sign_rows_may_have_tombstones: false,
            walk_signs: None,
            pairs: None,
        })
    }
}

/// Sum one sign row through either the floating-point or quantized LUT.
#[inline]
fn row_major_rq_ip<T: Copy, Sum: Add<Output = Sum> + Default + From<T>>(
    row: &[u8],
    dist_table: &[T],
) -> Sum {
    let tables = dist_table.as_chunks::<{ 2 * SEGMENT_NUM_CODES }>().0;
    row.iter()
        .zip(tables)
        .fold(Sum::default(), |sum, (&signs, table)| {
            // Keep the two nibble lookups paired to match packed f32 reranking.
            let low = Sum::from(table[(signs & 0xF) as usize]);
            let high = Sum::from(table[SEGMENT_NUM_CODES + (signs >> 4) as usize]);
            sum + (low + high)
        })
}

/// Sum one sign row using the transferred Accurate LUT, with low and high
/// bytes of the two nibble tables stored separately.
#[inline]
fn hacc_rq_ip(row: impl Iterator<Item = u8>, dist_table: &[u8]) -> u32 {
    let tables = dist_table.as_chunks::<{ 4 * SEGMENT_NUM_CODES }>().0;
    row.zip(tables)
        .map(|(code, table)| {
            let low = usize::from(code & 15);
            let high = SEGMENT_NUM_CODES + usize::from(code >> 4);
            let lookup = |offset| {
                u32::from(u16::from_le_bytes([
                    table[offset],
                    table[offset + 2 * SEGMENT_NUM_CODES],
                ]))
            };
            lookup(low) + lookup(high)
        })
        .sum()
}

/// Compute the raw distance for a single vector without allocating.
///
/// Zero-allocation quantized LUT inner product for a single row in the packed
/// FastScan region (`id < n - n % BATCH_SIZE`), avoiding the `Vec<u8>`
/// allocation in [`get_rq_code`].
#[inline]
fn compute_single_rq_quantized_ip(
    codes: &[u8],
    id: usize,
    num_code_bytes: usize,
    table: &[u8],
) -> u32 {
    let batch_start = (id / BATCH_SIZE) * BATCH_SIZE * num_code_bytes;
    let batch_codes = &codes[batch_start..batch_start + BATCH_SIZE * num_code_bytes];
    let id_in_batch = id % BATCH_SIZE;
    let idx = PERM0_INVERSE[id_in_batch % 16];
    let is_lower = id_in_batch < 16;

    let mut sum = 0u32;
    for (byte, block) in batch_codes.as_chunks::<BATCH_SIZE>().0.iter().enumerate() {
        let code_byte = if is_lower {
            (block[idx] & 0xF) | (block[idx + 16] << 4)
        } else {
            (block[idx] >> 4) | (block[idx + 16] & 0xF0)
        };
        let base = byte * 32;
        sum += u32::from(table[base + usize::from(code_byte & 0x0F)])
            + u32::from(table[base + 16 + usize::from(code_byte >> 4)]);
    }
    sum
}

/// Fuses code extraction from the packed layout with distance accumulation
/// in a single pass, avoiding the intermediate `Vec` allocation that
/// `get_rq_code` + iterator would require.
#[inline]
fn compute_single_rq_distance(
    codes: &[u8],
    id: usize,
    num_vectors: usize,
    num_code_bytes: usize,
    dist_table: &[f32],
) -> f32 {
    let remainder = num_vectors % BATCH_SIZE;
    let dist_table_pairs = dist_table.as_chunks::<{ SEGMENT_NUM_CODES * 2 }>().0;

    if id < num_vectors - remainder {
        let batch_codes = &codes[id / BATCH_SIZE * BATCH_SIZE * num_code_bytes
            ..(id / BATCH_SIZE + 1) * BATCH_SIZE * num_code_bytes];

        let id_in_batch = id % BATCH_SIZE;
        let idx = PERM0_INVERSE[id_in_batch % 16];
        let blocks = batch_codes.as_chunks::<BATCH_SIZE>().0;

        // Hoist `is_lower` and decode both nibbles directly without packing
        // and unpacking a byte, preserving exact left-to-right f32 addition order.
        let mut dist = 0.0f32;
        if id_in_batch < 16 {
            for (block, dt_pair) in blocks.iter().zip(dist_table_pairs.iter()) {
                let current_code = (block[idx] & 0x0F) as usize;
                let next_code = (block[idx + 16] & 0x0F) as usize;
                dist += dt_pair[current_code] + dt_pair[SEGMENT_NUM_CODES + next_code];
            }
        } else {
            for (block, dt_pair) in blocks.iter().zip(dist_table_pairs.iter()) {
                let current_code = (block[idx] >> 4) as usize;
                let next_code = (block[idx + 16] >> 4) as usize;
                dist += dt_pair[current_code] + dt_pair[SEGMENT_NUM_CODES + next_code];
            }
        }
        dist
    } else {
        let offset_id = id - (num_vectors - remainder);
        let remainder_codes = &codes[(num_vectors - remainder) * num_code_bytes..];

        let mut dist = 0.0f32;
        for (&code_byte, dt_pair) in remainder_codes
            .iter()
            .skip(offset_id)
            .step_by(remainder)
            .zip(dist_table_pairs.iter())
        {
            let current_code = (code_byte & 0x0F) as usize;
            let next_code = (code_byte >> 4) as usize;
            dist += dt_pair[current_code] + dt_pair[SEGMENT_NUM_CODES + next_code];
        }
        dist
    }
}

#[inline]
fn get_rq_code(
    codes: &[u8],
    id: usize,
    num_vectors: usize,
    num_code_bytes: usize,
) -> impl Iterator<Item = u8> + '_ {
    let remainder = num_vectors % BATCH_SIZE;

    if id < num_vectors - remainder {
        // the codes are packed
        let codes = &codes[id / BATCH_SIZE * BATCH_SIZE * num_code_bytes
            ..(id / BATCH_SIZE + 1) * BATCH_SIZE * num_code_bytes];

        let id_in_batch = id % BATCH_SIZE;
        if id_in_batch < 16 {
            let idx = PERM0_INVERSE[id_in_batch];
            codes
                .as_chunks::<BATCH_SIZE>()
                .0
                .iter()
                .map(|block| (block[idx] & 0xF) | (block[idx + 16] << 4))
                .exact_size(num_code_bytes)
                .collect_vec()
                .into_iter()
        } else {
            let idx = PERM0_INVERSE[id_in_batch - 16];
            codes
                .as_chunks::<BATCH_SIZE>()
                .0
                .iter()
                .map(|block| (block[idx] >> 4) | (block[idx + 16] & 0xF0))
                .exact_size(num_code_bytes)
                .collect_vec()
                .into_iter()
        }
    } else {
        let id = id - (num_vectors - remainder);
        let codes = &codes[(num_vectors - remainder) * num_code_bytes..];
        codes
            .iter()
            .skip(id)
            .step_by(remainder)
            .copied()
            .exact_size(num_code_bytes)
            .collect_vec()
            .into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use std::collections::{BinaryHeap, HashMap};

    use arrow_array::{ArrayRef, Float32Array, Float64Array, UInt64Array};
    use lance_core::{ROW_ID, ROW_ID_FIELD};
    use lance_linalg::distance::DistanceType;
    use lance_select::RowAddrTreeMap;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::{NoFilter, PreFilter};
    use crate::vector::bq::transform::RQTransformer;
    use crate::vector::bq::{RQRotationType, builder::RabitQuantizer};
    use crate::vector::hnsw::HNSW;
    use crate::vector::hnsw::builder::{HnswBuildParams, HnswQueryParams};
    use crate::vector::quantizer::{Quantization, Quantizer, QuantizerStorage};
    use crate::vector::storage::QueryScratch;
    use crate::vector::transform::Transformer;
    use crate::vector::v3::subindex::IvfSubIndex;
    use crate::vector::{CENTROID_DIST_COLUMN, DIST_COL, PART_ID_COLUMN, RqGraphScoring};

    fn build_dist_table_not_optimized<T: ArrowFloatType>(
        sub_vec: &[T::Native],
        dist_table: &mut [f32],
    ) where
        T::Native: AsPrimitive<f32>,
    {
        for (j, dist) in dist_table.iter_mut().enumerate().take(SEGMENT_NUM_CODES) {
            for (k, v) in sub_vec.iter().enumerate().take(SEGMENT_LENGTH) {
                if j & (1 << k) != 0 {
                    *dist += v.as_();
                }
            }
        }
    }

    #[test]
    fn test_build_dist_table_not_optimized() {
        let sub_vec = vec![1.0, 2.0, 3.0, 4.0];
        let mut expected = vec![0.0; SEGMENT_NUM_CODES];
        build_dist_table_not_optimized::<Float32Type>(&sub_vec, &mut expected);
        let mut dist_table = vec![0.0; SEGMENT_NUM_CODES];
        build_dist_table_for_subvec::<Float32Type>(&sub_vec, &mut dist_table);
        assert_eq!(dist_table, expected);
    }

    #[test]
    fn test_dist_calculator_with_scratch_matches_owned_and_reuses_buffer() {
        let code_dim = 64;
        let original_codes = make_test_codes(50, code_dim);
        let metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let query = Arc::new(Float32Array::from_iter_values(
            (0..code_dim).map(|idx| idx as f32 / code_dim as f32),
        )) as ArrayRef;

        let expected = storage.dist_calculator(query.clone(), 0.25).distance_all(0);
        let expected_scratch_len = code_dim as usize + code_dim as usize * 4;
        let mut scratch = Vec::with_capacity(expected_scratch_len);
        let initial_ptr = scratch.as_ptr();
        {
            let calc = storage.dist_calculator_with_scratch(
                query.clone(),
                0.25,
                None,
                &mut scratch,
                DistanceCalculatorOptions::default(),
            );
            assert_eq!(calc.distance_all(0), expected);
        }
        assert_eq!(scratch.len(), expected_scratch_len);
        assert_eq!(scratch.as_ptr(), initial_ptr);

        scratch.fill(f32::NAN);
        {
            let calc = storage.dist_calculator_with_scratch(
                query,
                0.25,
                None,
                &mut scratch,
                DistanceCalculatorOptions::default(),
            );
            assert_eq!(calc.distance_all(0), expected);
        }
        assert_eq!(scratch.as_ptr(), initial_ptr);
    }

    #[test]
    fn test_dist_calculator_with_scratch_applies_residual_centroid_without_residual_array() {
        let code_dim = 64usize;
        let original_codes = make_test_codes(50, code_dim as i32);
        let mut metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        metadata.query_estimator = RabitQueryEstimator::ResidualQuery;
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let query_values = (0..code_dim)
            .map(|idx| idx as f32 / code_dim as f32)
            .collect::<Vec<_>>();
        let centroid_values = (0..code_dim)
            .map(|idx| (idx % 7) as f32 / code_dim as f32)
            .collect::<Vec<_>>();
        let residual_values = query_values
            .iter()
            .zip(centroid_values.iter())
            .map(|(query, centroid)| query - centroid)
            .collect::<Vec<_>>();
        let query = Arc::new(Float32Array::from(query_values)) as ArrayRef;
        let centroid = Arc::new(Float32Array::from(centroid_values)) as ArrayRef;
        let residual = Arc::new(Float32Array::from(residual_values)) as ArrayRef;

        let expected = storage.dist_calculator(residual, 0.25).distance_all(0);
        let mut scratch = Vec::new();
        let calc = storage.dist_calculator_with_scratch(
            query.clone(),
            0.25,
            Some(QueryResidual::Centroid(centroid.as_ref())),
            &mut scratch,
            DistanceCalculatorOptions::default(),
        );

        assert_eq!(calc.distance_all(0), expected);
    }

    #[test]
    fn test_dist_calculator_with_scratch_applies_float64_residual_before_f32_cast() {
        let code_dim = 64usize;
        let original_codes = make_test_codes(50, code_dim as i32);
        let mut metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        metadata.query_estimator = RabitQueryEstimator::ResidualQuery;
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let query_values = (0..code_dim)
            .map(|idx| 1.0 + idx as f64 * 1.0e-9)
            .collect::<Vec<_>>();
        let centroid_values = vec![1.0; code_dim];
        let residual_values = query_values
            .iter()
            .zip(centroid_values.iter())
            .map(|(query, centroid)| query - centroid)
            .collect::<Vec<_>>();
        let query = Arc::new(Float64Array::from(query_values)) as ArrayRef;
        let centroid = Arc::new(Float64Array::from(centroid_values)) as ArrayRef;
        let residual = Arc::new(Float64Array::from(residual_values)) as ArrayRef;

        let expected = storage.dist_calculator(residual, 0.25).distance_all(0);
        let mut scratch = Vec::new();
        let calc = storage.dist_calculator_with_scratch(
            query,
            0.25,
            Some(QueryResidual::Centroid(centroid.as_ref())),
            &mut scratch,
            DistanceCalculatorOptions::default(),
        );

        assert_eq!(calc.distance_all(0), expected);
    }

    #[rstest]
    #[case::small(8)]
    #[case::dim_512(64)]
    fn test_pack_unpack_codes(#[case] code_len: i32) {
        let mut rng = SmallRng::seed_from_u64(19);
        // Test with multiple batch sizes to cover both packed and transposed sections
        for num_vectors in [0, 10, 31, 32, 33, 50, 64, 100] {
            let codes_data: Vec<u8> = (0..num_vectors * code_len).map(|_| rng.random()).collect();
            let original_codes =
                FixedSizeListArray::try_new_from_values(UInt8Array::from(codes_data), code_len)
                    .unwrap();

            // Pack and then unpack
            let packed = pack_codes(&original_codes);
            let unpacked = unpack_codes(&packed);

            // Verify they match
            assert_eq!(original_codes.len(), unpacked.len());
            assert_eq!(original_codes.value_length(), unpacked.value_length());

            let original_values = original_codes.values().as_primitive::<UInt8Type>().values();
            let unpacked_values = unpacked.values().as_primitive::<UInt8Type>().values();

            assert_eq!(
                original_values, unpacked_values,
                "Mismatch for num_vectors={}",
                num_vectors
            );

            let code_len = code_len as usize;
            let packed_len = num_vectors as usize / BATCH_SIZE * BATCH_SIZE * code_len;
            let packed_values = packed.values().as_primitive::<UInt8Type>().values();
            let mut scalar = vec![0; packed_len];
            unpack_code_blocks_scalar(
                &packed_values[..packed_len],
                code_len,
                code_len,
                &mut scalar,
            );
            assert_eq!(&unpacked_values[..packed_len], scalar);
        }
    }

    #[test]
    fn test_rabit_split_code_fields() {
        let bin_field = rabit_binary_code_field(128);
        let DataType::FixedSizeList(_, bin_code_bytes) = bin_field.data_type() else {
            panic!("binary code field should be FixedSizeList");
        };
        assert_eq!(*bin_code_bytes, 16);

        assert!(rabit_ex_code_field(128, 1).unwrap().is_none());
        let ex_field = rabit_ex_code_field(128, 9).unwrap().unwrap();
        assert_eq!(ex_field.name(), RABIT_BLOCKED_EX_CODE_COLUMN);
        let DataType::FixedSizeList(_, ex_code_bytes) = ex_field.data_type() else {
            panic!("ex-code field should be FixedSizeList");
        };
        assert_eq!(*ex_code_bytes, 128);
    }

    fn make_test_codes(num_vectors: usize, code_dim: i32) -> FixedSizeListArray {
        let quantizer =
            RabitQuantizer::new_with_rotation::<Float32Type>(1, code_dim, RQRotationType::Fast);
        let values = Float32Array::from_iter_values(
            (0..num_vectors * code_dim as usize).map(|idx| idx as f32 / code_dim as f32),
        );
        let vectors = FixedSizeListArray::try_new_from_values(values, code_dim).unwrap();
        quantizer
            .quantize(&vectors)
            .unwrap()
            .as_fixed_size_list()
            .clone()
    }

    #[rstest]
    #[case::empty(512, 0, 1)]
    #[case::tail_only(512, 7, 1)]
    #[case::full_and_tail(512, 67, 5)]
    #[case::partial_word(200, 67, 1)]
    fn test_graph_sign_storage_preserves_packed_scores(
        #[case] dim: usize,
        #[case] rows: usize,
        #[case] num_bits: u8,
    ) {
        let sign_codes = make_test_codes(rows, dim as i32);
        let batch = if num_bits == 1 {
            make_test_batch(sign_codes.clone())
        } else {
            make_test_batch_with_ex(sign_codes.clone(), make_test_ex_codes(rows, dim, num_bits))
        };
        let mut metadata = make_test_metadata(dim);
        metadata.num_bits = num_bits;
        let packed =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        let serialized = packed.to_batches().unwrap().next().unwrap();
        let graph = RabitQuantizationStorage::try_from_batch(
            serialized.clone(),
            packed.metadata(),
            DistanceType::L2,
            None,
        )
        .unwrap()
        .for_graph_search()
        .for_graph_search();

        let words = graph.walk_signs.as_ref().unwrap();
        let code_len = dim / 8;
        assert_eq!(words.len(), rows * code_len.div_ceil(8));
        let original = sign_codes.values().as_primitive::<UInt8Type>().values();
        for (decoded, expected) in words
            .chunks_exact(code_len.div_ceil(8))
            .zip(original.chunks_exact(code_len))
        {
            let decoded: Vec<u8> = decoded.iter().flat_map(|word| word.to_le_bytes()).collect();
            assert_eq!(&decoded[..code_len], expected);
            assert!(decoded[code_len..].iter().all(|byte| *byte == 0));
        }
        if can_share_walk_signs(&packed.codes) {
            let signs = graph.codes.values().as_primitive::<UInt8Type>().values();
            assert_eq!(words.inner().as_ptr(), signs.as_ptr());
            assert_eq!(graph.deep_size_of(), packed.deep_size_of());
        }
        assert_eq!(graph.to_batches().unwrap().next().unwrap(), serialized);

        let (query, dist_q_c) = residual_query_array(dim);
        let raw_query = metadata.prepare_raw_query_context(query.as_ref()).unwrap();
        let prepared = QueryResidual::RabitRawQuery {
            rotated_centroid: None,
            query: Some(&raw_query),
        };
        for residual in [None, Some(prepared)] {
            for mode in [ApproxMode::Normal, ApproxMode::Fast, ApproxMode::Accurate] {
                let mut before_scratch = Vec::new();
                let mut after_scratch = Vec::new();
                let options = DistanceCalculatorOptions { approx_mode: mode };
                let before = packed.dist_calculator_with_scratch(
                    query.clone(),
                    dist_q_c,
                    residual,
                    &mut before_scratch,
                    options,
                );
                let after = graph.dist_calculator_with_scratch(
                    query.clone(),
                    dist_q_c,
                    residual,
                    &mut after_scratch,
                    options,
                );
                for row in 0..rows as u32 {
                    assert_eq!(
                        after.distance(row).to_bits(),
                        before.distance(row).to_bits()
                    );
                }
                assert!(
                    after
                        .distance_all(0)
                        .iter()
                        .map(|d| d.to_bits())
                        .eq(before.distance_all(0).iter().map(|d| d.to_bits()))
                );
            }
        }

        let mapping = RowAddrRemap::direct(HashMap::from([
            (0, None),
            (rows.saturating_sub(1) as u64, Some(900)),
        ]));
        let remapped = |store: &RabitQuantizationStorage| {
            store
                .remap(&mapping)
                .unwrap()
                .to_batches()
                .unwrap()
                .next()
                .unwrap()
        };
        assert_eq!(remapped(&packed), remapped(&graph));
    }

    #[test]
    fn test_graph_sign_storage_preserves_packed_child_nulls() {
        let dim = 512;
        let codes = pack_codes(&make_test_codes(35, dim));
        let (field, size, child, nulls) = codes.into_parts();
        let values = child.as_primitive::<UInt8Type>().values().clone();
        let validity = (0..values.len()).map(|i| i != 17).collect::<Vec<_>>();
        let child = UInt8Array::new(values, Some(arrow::buffer::NullBuffer::from(validity)));
        let codes = FixedSizeListArray::try_new(field, size, Arc::new(child), nulls).unwrap();
        let input = make_test_batch(codes);
        let mut metadata = make_test_metadata(dim as usize);
        metadata.packed = true;
        let graph = RabitQuantizationStorage::try_from_batch(
            input.clone(),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap()
        .for_graph_search();

        assert!(graph.walk_signs.is_some());
        assert!(!graph.has_row_major_codes());
        assert_eq!(graph.to_batches().unwrap().next().unwrap(), input);
        assert!(graph.codes.values().is_null(17));
    }

    fn make_test_metadata(code_dim: usize) -> RabitQuantizationMetadata {
        RabitQuantizer::new_with_rotation::<Float32Type>(1, code_dim as i32, RQRotationType::Fast)
            .metadata(None)
    }

    #[rstest]
    #[case::unchanged(35, vec![])]
    #[case::tail_to_simd(35, vec![1, 2, 3])]
    #[case::simd_to_tail(64, vec![1])]
    #[case::last_row_to_simd(33, vec![1])]
    #[case::remove_tail(33, vec![32])]
    #[case::all_deleted(33, (0..33).collect())]
    fn test_remapped_sign_bounds_preserve_eager_tail_precision(
        #[case] rows: usize,
        #[case] deleted: Vec<usize>,
        #[values(64, 4096)] dim: usize,
        #[values(ApproxMode::Normal, ApproxMode::Accurate)] mode: ApproxMode,
    ) {
        let mut metadata = make_test_metadata(dim);
        metadata.num_bits = 7;
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(
                (0..rows * dim / 8)
                    .map(|i| (i * 37 + 11) as u8)
                    .collect::<Vec<_>>(),
            ),
            (dim / 8) as i32,
        )
        .unwrap();
        let full = RabitQuantizationStorage::try_from_batch(
            make_test_batch_with_ex(codes, make_test_ex_codes(rows, dim, 7)),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let eager = full
            .remap(&RowAddrRemap::direct(
                deleted.iter().map(|&i| (i as u64, None)).collect(),
            ))
            .unwrap();
        let row_ids = UInt64Array::from(
            (0..rows)
                .map(|i| {
                    if deleted.contains(&i) {
                        RowAddress::TOMBSTONE_ROW
                    } else {
                        i as u64
                    }
                })
                .collect::<Vec<_>>(),
        );
        let columns = crate::vector::bq::planes::plane_columns(0)
            .iter()
            .map(|name| full.batch.schema().index_of(name).unwrap())
            .collect::<Vec<_>>();
        let sign = RabitQuantizationStorage::try_from_sign_plane_for_full(
            full.batch
                .project(&columns)
                .unwrap()
                .replace_column_by_name(ROW_ID, Arc::new(row_ids))
                .unwrap(),
            full.metadata(),
            DistanceType::L2,
        )
        .unwrap();
        assert_eq!(sign.len(), rows);
        assert_eq!(
            sign.codes
                .values()
                .as_primitive::<UInt8Type>()
                .values()
                .as_ptr(),
            full.codes
                .values()
                .as_primitive::<UInt8Type>()
                .values()
                .as_ptr()
        );

        let query: ArrayRef = Arc::new(Float32Array::from(
            (0..dim)
                .map(|i| (i % 17) as f32 * 0.013 - 0.1)
                .collect::<Vec<_>>(),
        ));
        let raw = metadata.prepare_raw_query_context(query.as_ref()).unwrap();
        let prepare = |storage: &RabitQuantizationStorage, scalar| {
            let mut scratch = Vec::new();
            let calc = storage.dist_calculator_with_scratch(
                query.clone(),
                0.0,
                Some(QueryResidual::RabitRawQuery {
                    rotated_centroid: None,
                    query: Some(&raw),
                }),
                &mut scratch,
                DistanceCalculatorOptions { approx_mode: mode },
            );
            let mut stage = SignStage::default();
            if scalar {
                calc.filtered_partition_sign_stage_with_scratch(
                    &mut stage,
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                )
            } else {
                calc.full_sign_stage_with_scratch(
                    &mut stage,
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                )
            }
            .unwrap();
            let mut scalar = SignStage::default();
            calc.filtered_partition_sign_stage_with_scratch(
                &mut scalar,
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            )
            .unwrap();
            for pattern in 0..4 {
                let accept = (0..storage.len())
                    .map(|row| match pattern {
                        0 => false,
                        1 => true,
                        2 => {
                            row % 3 == 1 && storage.row_id(row as u32) != RowAddress::TOMBSTONE_ROW
                        }
                        _ => row + 1 == storage.len(),
                    })
                    .collect::<Vec<_>>();
                let mut masked = SignStage::default();
                calc.filtered_partition_sign_stage_for_mask(&mut masked, &accept)
                    .unwrap();
                for (row, &accepted) in accept.iter().enumerate() {
                    if accepted {
                        assert_eq!(
                            masked.binary_ips[row].to_bits(),
                            scalar.binary_ips[row].to_bits()
                        );
                        assert_eq!(
                            masked.lower_bounds[row].to_bits(),
                            scalar.lower_bounds[row].to_bits()
                        );
                    } else {
                        assert_eq!(masked.binary_ips[row], 0.0);
                        assert_eq!(masked.lower_bounds[row], f32::INFINITY);
                    }
                }
                let before_ips = masked.binary_ips.clone();
                let before_bounds = masked.lower_bounds.clone();
                assert_eq!(
                    calc.filtered_partition_sign_stage_for_mask(
                        &mut masked,
                        &vec![true; storage.len() + 1]
                    ),
                    Err("mask_length")
                );
                assert_eq!(masked.binary_ips, before_ips);
                assert_eq!(masked.lower_bounds, before_bounds);
            }
            stage
        };
        let graph = sign.clone().for_graph_search();
        assert!(!sign.has_row_major_codes());
        assert_eq!(
            graph.has_row_major_codes(),
            can_share_walk_signs(&sign.codes)
        );
        for scalar in [false, true] {
            let actual = prepare(&sign, scalar);
            let graph_stage = prepare(&graph, scalar);
            let expected = prepare(&eager, scalar);
            for (position, &original_offset) in eager.row_ids.values().iter().enumerate() {
                let offset = original_offset as usize;
                assert_eq!(
                    actual.binary_ips[offset].to_bits(),
                    expected.binary_ips[position].to_bits(),
                    "row {original_offset}"
                );
                assert_eq!(
                    actual.lower_bounds[offset].to_bits(),
                    expected.lower_bounds[position].to_bits(),
                    "row {original_offset}"
                );
                assert_eq!(
                    graph_stage.binary_ips[offset].to_bits(),
                    actual.binary_ips[offset].to_bits(),
                    "row {original_offset}"
                );
                assert_eq!(
                    graph_stage.lower_bounds[offset].to_bits(),
                    actual.lower_bounds[offset].to_bits(),
                    "row {original_offset}"
                );
            }
        }
    }

    /// Indices written before #6024 could carry a `code_dim` that is not a
    /// multiple of 8. The FastScan LUT is sized `4 * code_dim` while the kernels
    /// index it as `BATCH_SIZE * code_dim.div_ceil(8)`, so loading one made the
    /// kernels read past the LUT through raw pointers.
    #[test]
    fn test_try_from_batch_rejects_dim_not_multiple_of_eight() {
        let code_dim = 12usize;
        let metadata = make_test_metadata(code_dim);
        assert_eq!(metadata.code_dim as usize, code_dim);
        let code_bytes = metadata.binary_code_bytes();
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(vec![0u8; 2 * code_bytes]),
            code_bytes as i32,
        )
        .unwrap();
        let batch = make_test_batch(codes);

        let err =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .expect_err("a dimension that is not a multiple of 8 must be rejected");
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected variant: {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains("divisible by 8") && message.contains("12"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn test_rabit_metadata_defaults_old_indexes_to_residual_query() {
        let metadata: RabitQuantizationMetadata = serde_json::from_str(
            r#"{"rotate_mat_position":0,"rotation_type":"matrix","code_dim":64,"num_bits":1,"packed":true}"#,
        )
        .unwrap();
        assert_eq!(metadata.query_estimator, RabitQueryEstimator::ResidualQuery);
    }

    #[test]
    fn test_new_rabit_metadata_uses_raw_query_estimator() {
        let metadata = make_test_metadata(64);
        assert_eq!(metadata.query_estimator, RabitQueryEstimator::RawQuery);
    }

    #[test]
    fn test_degenerate_metadata_rejects_any_code_width() {
        // Metadata with no code dimension (code_dim absent, so 0, and the
        // rotation matrix not loaded) made the code-width check below it
        // compare against 0, which the check read as "nothing to compare" and
        // skipped, so a code column of any width loaded.
        let metadata: RabitQuantizationMetadata =
            serde_json::from_str(r#"{"num_bits":1,"packed":true}"#).unwrap();
        assert_eq!(metadata.rotated_dim(), 0);

        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0u8; 16]), 8).unwrap();
        let batch = make_test_batch(codes);
        let err =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .expect_err("metadata without a code dimension must be rejected");
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "expected CorruptFile, got {err:?}"
        );
        assert!(err.to_string().contains("no code dimension"), "got: {err}");
    }

    /// Metadata written before #6024 carries no `code_dim` and depends on the
    /// rotation matrix for the dimension, so the rejection above must not fire
    /// once `parse_buffer` has installed it.
    #[test]
    fn test_metadata_without_code_dim_loads_from_the_rotation_matrix() {
        const DIM: usize = 64;
        let mut metadata: RabitQuantizationMetadata =
            serde_json::from_str(r#"{"num_bits":1,"packed":true}"#).unwrap();
        metadata.rotate_mat = Some(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![0.0; DIM * DIM]),
                DIM as i32,
            )
            .unwrap(),
        );
        assert_eq!(metadata.rotated_dim(), DIM);

        let code_bytes = metadata.binary_code_bytes();
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(vec![0u8; 2 * code_bytes]),
            code_bytes as i32,
        )
        .unwrap();
        let batch = make_test_batch(codes);
        RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
            .expect("a code dimension recovered from the rotation matrix must still load");
    }

    fn make_test_batch(codes: FixedSizeListArray) -> RecordBatch {
        let num_rows = codes.len();
        RecordBatch::try_from_iter(vec![
            (
                ROW_ID,
                Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)) as ArrayRef,
            ),
            (RABIT_CODE_COLUMN, Arc::new(codes) as ArrayRef),
            (
                ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32),
                )) as ArrayRef,
            ),
            (
                SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32 + 0.5),
                )) as ArrayRef,
            ),
            (
                ERROR_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32 + 0.25),
                )) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    fn make_test_ex_codes(num_vectors: usize, code_dim: usize, num_bits: u8) -> FixedSizeListArray {
        let ex_bits = rabit_ex_bits(num_bits).unwrap();
        let ex_code_bytes = rabit_ex_code_bytes(code_dim, ex_bits).unwrap();
        let values = (0..num_vectors * ex_code_bytes)
            .map(|idx| (idx % 251) as u8)
            .collect::<Vec<_>>();
        FixedSizeListArray::try_new_from_values(UInt8Array::from(values), ex_code_bytes as i32)
            .unwrap()
    }

    fn make_test_batch_with_ex(
        codes: FixedSizeListArray,
        ex_codes: FixedSizeListArray,
    ) -> RecordBatch {
        let num_rows = codes.len();
        RecordBatch::try_from_iter(vec![
            (
                ROW_ID,
                Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)) as ArrayRef,
            ),
            (RABIT_CODE_COLUMN, Arc::new(codes) as ArrayRef),
            (
                ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32),
                )) as ArrayRef,
            ),
            (
                SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32 + 0.5),
                )) as ArrayRef,
            ),
            (
                ERROR_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32 + 0.25),
                )) as ArrayRef,
            ),
            (RABIT_EX_CODE_COLUMN, Arc::new(ex_codes) as ArrayRef),
            (
                EX_ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32 + 10.5),
                )) as ArrayRef,
            ),
            (
                EX_SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from_iter_values(
                    (0..num_rows).map(|v| v as f32 + 1.5),
                )) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    fn assert_codes_eq(actual: &FixedSizeListArray, expected: &FixedSizeListArray) {
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.value_length(), expected.value_length());
        assert_eq!(
            actual.values().as_primitive::<UInt8Type>().values(),
            expected.values().as_primitive::<UInt8Type>().values()
        );
    }

    #[test]
    fn test_raw_query_multi_bit_distance_uses_ex_factors() {
        let code_dim = 8usize;
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits: 2,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0xff, 0xff]), 1).unwrap();
        let ex_codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0x00, 0xff]), 1).unwrap();
        let batch = RecordBatch::try_from_iter(vec![
            (ROW_ID, Arc::new(UInt64Array::from(vec![0, 1])) as ArrayRef),
            (RABIT_CODE_COLUMN, Arc::new(codes) as ArrayRef),
            (
                ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![0.0, 0.0])) as ArrayRef,
            ),
            (
                SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![0.0, 0.0])) as ArrayRef,
            ),
            (RABIT_EX_CODE_COLUMN, Arc::new(ex_codes) as ArrayRef),
            (
                EX_ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![100.0, 10.0])) as ArrayRef,
            ),
            (
                EX_SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![1.0, 1.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let calc = storage.dist_calculator(query, 0.0);

        assert_eq!(calc.distance(0), 104.0);
        assert_eq!(calc.distance(1), 22.0);
        let mut distances = Vec::new();
        let mut u16_scratch = Vec::new();
        let mut u8_scratch = Vec::new();
        let mut u32_scratch = Vec::new();
        calc.distance_all_with_scratch(
            0,
            &mut distances,
            &mut u16_scratch,
            &mut u8_scratch,
            &mut u32_scratch,
        );
        assert_eq!(distances, vec![104.0, 22.0]);
    }

    /// Exercise the ex-dot kernel through the storage API for every ex width,
    /// including the widths without FastScan support ({1, 3, 5, 6, 7}), and a
    /// dim that is not a multiple of the 64-dim kernel group.
    ///
    /// The dim must be a multiple of 8: the binary distance stage consumes
    /// two 4-dim segments per code byte and ignores trailing dims otherwise.
    #[test]
    fn test_raw_query_multi_bit_distance_matches_reference_for_all_ex_widths() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};

        // 72 exercises the kernels' padded-tail path; 1536 is a production
        // embedding dim exercising the full-group path. Both the blocked
        // format and the legacy sequential format must produce the same
        // distances.
        for (code_dim, num_rows) in [(72usize, 33usize), (1536, 33)] {
            for num_bits in 2..=9u8 {
                for legacy_format in [false, true] {
                    let ex_bits = num_bits - 1;
                    let mut rng = SmallRng::seed_from_u64(num_bits as u64);

                    let sign_bits = (0..num_rows * code_dim)
                        .map(|_| rng.random_bool(0.5))
                        .collect::<Vec<_>>();
                    let max_code = ((1u16 << ex_bits) - 1) as u8;
                    let ex_values = (0..num_rows * code_dim)
                        .map(|_| rng.random_range(0..=max_code))
                        .collect::<Vec<_>>();

                    let code_len = rabit_binary_code_bytes(code_dim);
                    let mut code_bytes = vec![0u8; num_rows * code_len];
                    for (row, bits) in sign_bits.chunks_exact(code_dim).enumerate() {
                        for (dim, &bit) in bits.iter().enumerate() {
                            code_bytes[row * code_len + dim / 8] |= (bit as u8) << (dim % 8);
                        }
                    }
                    let (ex_code_column, ex_code_len, ex_code_bytes) = if legacy_format {
                        let ex_code_len = rabit_ex_code_bytes(code_dim, ex_bits).unwrap();
                        let mut ex_code_bytes = vec![0u8; num_rows * ex_code_len];
                        for (row, values) in ex_values.chunks_exact(code_dim).enumerate() {
                            for (dim, &value) in values.iter().enumerate() {
                                let bit_offset = dim * ex_bits as usize;
                                let bits = (value as u16) << (bit_offset % 8);
                                ex_code_bytes[row * ex_code_len + bit_offset / 8] |= bits as u8;
                                if bits >> 8 != 0 {
                                    ex_code_bytes[row * ex_code_len + bit_offset / 8 + 1] |=
                                        (bits >> 8) as u8;
                                }
                            }
                        }
                        (RABIT_EX_CODE_COLUMN, ex_code_len, ex_code_bytes)
                    } else {
                        let ex_code_len = blocked_ex_code_bytes(code_dim, ex_bits);
                        let mut ex_code_bytes = vec![0u8; num_rows * ex_code_len];
                        for (row, values) in ex_code_bytes
                            .chunks_exact_mut(ex_code_len)
                            .zip(ex_values.chunks_exact(code_dim))
                        {
                            crate::vector::bq::ex_dot::pack_blocked_row(values, ex_bits, row);
                        }
                        (RABIT_BLOCKED_EX_CODE_COLUMN, ex_code_len, ex_code_bytes)
                    };

                    let identity = Float32Array::from_iter_values((0..code_dim).flat_map(|row| {
                        (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })
                    }));
                    let rotate_mat =
                        FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
                    let metadata = RabitQuantizationMetadata {
                        rotate_mat: Some(rotate_mat),
                        rotate_mat_position: None,
                        fast_rotation_signs: None,
                        rotation_type: RQRotationType::Matrix,
                        code_dim: code_dim as u32,
                        num_bits,
                        packed: false,
                        query_estimator: RabitQueryEstimator::RawQuery,
                    };
                    let codes = FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(code_bytes),
                        code_len as i32,
                    )
                    .unwrap();
                    let ex_codes = FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(ex_code_bytes),
                        ex_code_len as i32,
                    )
                    .unwrap();
                    let ex_add_factors = (0..num_rows)
                        .map(|_| rng.random_range(-1.0f32..1.0))
                        .collect::<Vec<_>>();
                    let ex_scale_factors = (0..num_rows)
                        .map(|_| rng.random_range(0.1f32..1.0))
                        .collect::<Vec<_>>();
                    let batch = RecordBatch::try_from_iter(vec![
                        (
                            ROW_ID,
                            Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)) as ArrayRef,
                        ),
                        (RABIT_CODE_COLUMN, Arc::new(codes) as ArrayRef),
                        (
                            ADD_FACTORS_COLUMN,
                            Arc::new(Float32Array::from(vec![0.0; num_rows])) as ArrayRef,
                        ),
                        (
                            SCALE_FACTORS_COLUMN,
                            Arc::new(Float32Array::from(vec![0.0; num_rows])) as ArrayRef,
                        ),
                        (ex_code_column, Arc::new(ex_codes) as ArrayRef),
                        (
                            EX_ADD_FACTORS_COLUMN,
                            Arc::new(Float32Array::from(ex_add_factors.clone())) as ArrayRef,
                        ),
                        (
                            EX_SCALE_FACTORS_COLUMN,
                            Arc::new(Float32Array::from(ex_scale_factors.clone())) as ArrayRef,
                        ),
                    ])
                    .unwrap();
                    let storage = RabitQuantizationStorage::try_from_batch(
                        batch,
                        &metadata,
                        DistanceType::L2,
                        None,
                    )
                    .unwrap();

                    let query = (0..code_dim)
                        .map(|_| rng.random_range(-1.0f32..1.0))
                        .collect::<Vec<_>>();
                    let sum_q = query.iter().sum::<f32>();
                    let calc = storage.dist_calculator(
                        Arc::new(Float32Array::from(query.clone())) as ArrayRef,
                        0.0,
                    );

                    let code_scale = (1u32 << ex_bits) as f32;
                    let code_bias = -(code_scale - 0.5);
                    let expected = (0..num_rows)
                        .map(|row| {
                            let binary_ip = (0..code_dim)
                                .map(|dim| {
                                    query[dim] * sign_bits[row * code_dim + dim] as u8 as f32
                                })
                                .sum::<f32>();
                            let ex_dist = (0..code_dim)
                                .map(|dim| query[dim] * ex_values[row * code_dim + dim] as f32)
                                .sum::<f32>();
                            let full_dot = code_scale * binary_ip + ex_dist + code_bias * sum_q;
                            full_dot * ex_scale_factors[row] + ex_add_factors[row]
                        })
                        .collect::<Vec<_>>();

                    for (row, &want) in expected.iter().enumerate() {
                        let got = calc.distance(row as u32);
                        assert!(
                            (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "num_bits={num_bits} row={row}: {got} != {want}"
                        );
                    }

                    let mut distances = Vec::new();
                    let mut u16_scratch = Vec::new();
                    let mut u8_scratch = Vec::new();
                    let mut u32_scratch = Vec::new();
                    calc.distance_all_with_scratch(
                        0,
                        &mut distances,
                        &mut u16_scratch,
                        &mut u8_scratch,
                        &mut u32_scratch,
                    );
                    assert_eq!(distances.len(), num_rows);
                    // The bulk path quantizes the binary LUT to u8, and that error is
                    // amplified by 2^ex_bits in the multi-bit estimate, so the value
                    // assertions need a quantization-aware bound. The FastScan ex
                    // widths additionally quantize the ex LUT and are covered by
                    // `test_raw_query_multi_bit_distance_all_uses_fastscan_for_split_ex_codes`.
                    if !matches!(ex_bits, 2 | 4 | 8) {
                        // Worst-case |error| of one u8-quantized binary LUT lookup is
                        // (table range) / 255 / 2, accumulated over one lookup per
                        // 8-dim pair of segments.
                        let num_tables = code_dim.div_ceil(4);
                        let mut table_min = f32::INFINITY;
                        let mut table_max = f32::NEG_INFINITY;
                        for segment in query.chunks(4) {
                            for subset in 0..16usize {
                                let value = segment
                                    .iter()
                                    .enumerate()
                                    .filter(|(idx, _)| subset & (1 << idx) != 0)
                                    .map(|(_, q)| *q)
                                    .sum::<f32>();
                                table_min = table_min.min(value);
                                table_max = table_max.max(value);
                            }
                        }
                        let binary_bound =
                            code_scale * num_tables as f32 * (table_max - table_min) / 255.0 / 2.0
                                * ex_scale_factors.iter().fold(0.0f32, |max, &s| max.max(s));
                        for (row, (&got, &want)) in
                            distances.iter().zip(expected.iter()).enumerate()
                        {
                            assert!(
                                (got - want).abs() <= binary_bound + 1e-3,
                                "num_bits={num_bits} row={row} (distance_all): {got} != {want} (bound {binary_bound})"
                            );
                        }
                        // Rows past the SIMD batch use the exact binary path, so the
                        // final remainder row must match the per-candidate distance.
                        let remainder_row = num_rows - 1;
                        let got = distances[remainder_row];
                        let want = calc.distance(remainder_row as u32);
                        assert!(
                            (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "num_bits={num_bits} remainder row (distance_all): {got} != {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_fast_approx_mode_uses_one_bit_scores_for_multi_bit_raw_query() {
        let code_dim = 8usize;
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits: 2,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0xff, 0xff]), 1).unwrap();
        let ex_codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0x00, 0xff]), 1).unwrap();
        let batch = make_test_batch_with_ex(codes, ex_codes)
            .replace_column_by_name(
                SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![0.0, 0.0])),
            )
            .unwrap();
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let normal = storage.dist_calculator(query.clone(), 0.0).distance_all(0);

        let mut f32_scratch = Vec::new();
        let calc = storage.dist_calculator_with_scratch(
            query,
            0.0,
            None,
            &mut f32_scratch,
            DistanceCalculatorOptions {
                approx_mode: ApproxMode::Fast,
            },
        );
        let mut distances = Vec::new();
        let mut u16_scratch = Vec::new();
        let mut u8_scratch = Vec::new();
        let mut u32_scratch = Vec::new();
        calc.distance_all_with_scratch(
            0,
            &mut distances,
            &mut u16_scratch,
            &mut u8_scratch,
            &mut u32_scratch,
        );

        let expected_fast = (0..2)
            .map(|id| calc.distance(id as u32))
            .collect::<Vec<_>>();
        assert_ne!(normal, distances);
        assert_eq!(distances, expected_fast);
        assert_eq!(
            calc.raw_query_lower_bound_gating_disabled_reason(),
            Some("approx_mode_fast")
        );
        let mut stage = SignStage {
            binary_ips: vec![7.0],
            lower_bounds: vec![8.0],
        };
        assert_eq!(
            calc.filtered_partition_sign_stage_for_mask(&mut stage, &[true, false]),
            Err("approx_mode_fast")
        );
        assert_eq!(stage.binary_ips, vec![7.0]);
        assert_eq!(stage.lower_bounds, vec![8.0]);
    }

    #[test]
    fn test_accurate_approx_mode_reduces_binary_lut_quantization_error() {
        let code_dim = 64usize;
        let num_rows = BATCH_SIZE;
        let original_codes = make_test_codes(num_rows, code_dim as i32);
        let metadata = make_test_metadata(code_dim);
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let query = Arc::new(Float32Array::from_iter_values(
            (0..code_dim).map(|idx| (idx as f32 * 0.137).sin() + idx as f32 * 0.003),
        )) as ArrayRef;
        let exact_calc = storage.dist_calculator(query.clone(), 0.0);
        let exact = (0..num_rows)
            .map(|id| exact_calc.distance(id as u32))
            .collect::<Vec<_>>();

        let normal = {
            let mut f32_scratch = Vec::new();
            let calc = storage.dist_calculator_with_scratch(
                query.clone(),
                0.0,
                None,
                &mut f32_scratch,
                DistanceCalculatorOptions::default(),
            );
            let mut distances = Vec::new();
            let mut u16_scratch = Vec::new();
            let mut u8_scratch = Vec::new();
            let mut u32_scratch = Vec::new();
            calc.distance_all_with_scratch(
                0,
                &mut distances,
                &mut u16_scratch,
                &mut u8_scratch,
                &mut u32_scratch,
            );
            distances
        };

        let (accurate, hacc_table_len, hacc_packed_table_len, hacc_accum_len) = {
            let mut f32_scratch = Vec::new();
            let calc = storage.dist_calculator_with_scratch(
                query,
                0.0,
                None,
                &mut f32_scratch,
                DistanceCalculatorOptions {
                    approx_mode: ApproxMode::Accurate,
                },
            );
            let mut distances = Vec::new();
            let mut u16_scratch = Vec::new();
            let mut u8_scratch = Vec::new();
            let mut u32_scratch = Vec::new();
            calc.distance_all_with_scratch(
                0,
                &mut distances,
                &mut u16_scratch,
                &mut u8_scratch,
                &mut u32_scratch,
            );
            (
                distances,
                u16_scratch.len(),
                u8_scratch.len(),
                u32_scratch.len(),
            )
        };

        let normal_error = normal
            .iter()
            .zip(exact.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .sum::<f32>();
        let accurate_error = accurate
            .iter()
            .zip(exact.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .sum::<f32>();

        assert!(normal_error > 0.0);
        assert!(
            accurate_error < normal_error,
            "accurate_error={accurate_error}, normal_error={normal_error}"
        );
        assert_eq!(hacc_table_len, code_dim * 4);
        assert_eq!(hacc_packed_table_len, code_dim * 8);
        assert_eq!(hacc_accum_len, num_rows);
    }

    fn assert_raw_query_multi_bit_distance_all_uses_fastscan(
        num_bits: u8,
        legacy_format: bool,
        with_error_factors: bool,
    ) {
        // Not a multiple of 64, so the padded-tail LUT entries are exercised;
        // a multiple of 8 as the binary stage requires.
        let code_dim = 72usize;
        let num_rows = BATCH_SIZE + 1;
        let ex_bits = rabit_ex_bits(num_bits).unwrap();
        let max_code = ((1u16 << ex_bits) - 1) as u8;
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let code_len = rabit_binary_code_bytes(code_dim);
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values((0..num_rows * code_len).map(|idx| (idx * 13) as u8)),
            code_len as i32,
        )
        .unwrap();
        let ex_values = (0..num_rows * code_dim)
            .map(|idx| ((idx * 37) % (max_code as usize + 1)) as u8)
            .collect::<Vec<_>>();
        let (ex_code_column, ex_code_len, ex_code_bytes) = if legacy_format {
            let ex_code_len = rabit_ex_code_bytes(code_dim, ex_bits).unwrap();
            let mut ex_code_bytes = vec![0u8; num_rows * ex_code_len];
            for (row, values) in ex_values.chunks_exact(code_dim).enumerate() {
                for (dim, &value) in values.iter().enumerate() {
                    let bit_offset = dim * ex_bits as usize;
                    let bits = (value as u16) << (bit_offset % 8);
                    ex_code_bytes[row * ex_code_len + bit_offset / 8] |= bits as u8;
                    if bits >> 8 != 0 {
                        ex_code_bytes[row * ex_code_len + bit_offset / 8 + 1] |= (bits >> 8) as u8;
                    }
                }
            }
            (RABIT_EX_CODE_COLUMN, ex_code_len, ex_code_bytes)
        } else {
            let ex_code_len = blocked_ex_code_bytes(code_dim, ex_bits);
            let mut ex_code_bytes = vec![0u8; num_rows * ex_code_len];
            for (row, values) in ex_code_bytes
                .chunks_exact_mut(ex_code_len)
                .zip(ex_values.chunks_exact(code_dim))
            {
                crate::vector::bq::ex_dot::pack_blocked_row(values, ex_bits, row);
            }
            (RABIT_BLOCKED_EX_CODE_COLUMN, ex_code_len, ex_code_bytes)
        };
        let ex_codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(ex_code_bytes),
            ex_code_len as i32,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter(vec![
            (
                ROW_ID,
                Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)) as ArrayRef,
            ),
            (RABIT_CODE_COLUMN, Arc::new(codes) as ArrayRef),
            (
                ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![0.0; num_rows])) as ArrayRef,
            ),
            (
                SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![1.0; num_rows])) as ArrayRef,
            ),
            (ex_code_column, Arc::new(ex_codes) as ArrayRef),
            (
                EX_ADD_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![0.0; num_rows])) as ArrayRef,
            ),
            (
                EX_SCALE_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![1.0; num_rows])) as ArrayRef,
            ),
        ])
        .unwrap();
        let batch = if with_error_factors {
            batch
                .try_with_column(
                    crate::vector::bq::transform::ERROR_FACTORS_FIELD.clone(),
                    Arc::new(Float32Array::from(vec![1000.0; num_rows])) as ArrayRef,
                )
                .unwrap()
        } else {
            batch
        };
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        // The FastScan transpose only exists for indexes that can reach the
        // bulk bypass path (no error factors); gated indexes fall through to
        // the exact per-row kernels in `distance_all`.
        assert_eq!(storage.packed_ex_codes.is_some(), !with_error_factors);

        // A per-dim varying query so that any dim-mapping error in the
        // FastScan LUT shows up as a value mismatch.
        let query_values = (0..code_dim)
            .map(|dim| (dim % 11) as f32 * 0.3 - 1.5)
            .collect::<Vec<_>>();
        let query = Arc::new(Float32Array::from(query_values.clone())) as ArrayRef;
        let calc = storage.dist_calculator(query, 0.0);
        let mut distances = Vec::new();
        let mut u16_scratch = Vec::new();
        let mut u8_scratch = Vec::new();
        let mut u32_scratch = Vec::new();
        calc.distance_all_with_scratch(
            0,
            &mut distances,
            &mut u16_scratch,
            &mut u8_scratch,
            &mut u32_scratch,
        );

        assert_eq!(distances.len(), num_rows);
        assert_eq!(u16_scratch.len(), BATCH_SIZE);
        let loaded_ex_code_len = storage.ex_codes.as_ref().unwrap().value_length() as usize;
        if with_error_factors {
            // The gated path never builds the ex LUT; the scratch holds the
            // binary LUT only.
            assert_eq!(u8_scratch.len(), code_dim * 4);
        } else {
            assert_eq!(u8_scratch.len(), loaded_ex_code_len * 2 * SEGMENT_NUM_CODES);
        }

        // The fastscan estimate differs from the exact path only by the u8
        // quantization of the binary LUT (amplified by 2^ex_bits) and of the
        // ex LUT, so bound the comparison by those quantization errors.
        let mut table_min = f32::INFINITY;
        let mut table_max = f32::NEG_INFINITY;
        for segment in query_values.chunks(4) {
            for subset in 0..SEGMENT_NUM_CODES {
                let value = segment
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| subset & (1 << idx) != 0)
                    .map(|(_, q)| *q)
                    .sum::<f32>();
                table_min = table_min.min(value);
                table_max = table_max.max(value);
            }
        }
        let code_scale = (1u32 << ex_bits) as f32;
        let binary_bound =
            code_scale * code_dim.div_ceil(4) as f32 * (table_max - table_min) / 510.0;
        let mut padded_query = vec![0.0f32; crate::vector::bq::ex_dot::padded_query_len(code_dim)];
        crate::vector::bq::ex_dot::pad_query_into(&query_values, &mut padded_query);
        let mut quantized_table = Vec::new();
        let (ex_qmin, ex_qmax, ex_qcap) = quantize_ex_fastscan_dist_table_into(
            ex_bits,
            loaded_ex_code_len,
            &padded_query,
            &mut quantized_table,
        );
        // Without the FastScan transpose the ex stage is exact, so only the
        // binary LUT quantization remains.
        let ex_bound = if with_error_factors {
            0.0
        } else {
            (loaded_ex_code_len * 2) as f32 * (ex_qmax - ex_qmin) / ex_qcap / 2.0
        };
        let bound = (binary_bound + ex_bound) * 1.5 + 1e-3;
        for (id, distance) in distances.iter().take(BATCH_SIZE).enumerate() {
            let exact = calc.distance(id as u32);
            assert!(
                (*distance - exact).abs() <= bound,
                "distance_all fastscan mismatch for id {id} (num_bits={num_bits} legacy={legacy_format}): actual={distance}, exact={exact}, bound={bound}"
            );
        }
        assert_eq!(distances[BATCH_SIZE], calc.distance(BATCH_SIZE as u32));
    }

    #[test]
    fn test_raw_query_multi_bit_distance_all_uses_fastscan_for_split_ex_codes() {
        for num_bits in [3, 5, 9] {
            for legacy_format in [false, true] {
                assert_raw_query_multi_bit_distance_all_uses_fastscan(
                    num_bits,
                    legacy_format,
                    false,
                );
            }
            // Gated indexes (with error factors) skip the FastScan artifacts
            // and score the bulk path with the exact kernels.
            assert_raw_query_multi_bit_distance_all_uses_fastscan(num_bits, false, true);
        }
    }

    #[rstest]
    #[case::two_ex_bits_before_overflow(3, 131_008)]
    #[case::two_ex_bits_overflow(3, 131_072)]
    #[case::four_ex_bits_before_overflow(5, 65_472)]
    #[case::four_ex_bits_overflow(5, 65_536)]
    #[case::eight_ex_bits_before_overflow(9, 65_472)]
    #[case::eight_ex_bits_overflow(9, 65_536)]
    fn test_raw_query_multi_bit_fastscan_preserves_high_dim_distances(
        #[case] num_bits: u8,
        #[case] dim: usize,
        #[values(ApproxMode::Normal, ApproxMode::Accurate)] approx_mode: ApproxMode,
    ) {
        let rows = BATCH_SIZE + 1;
        let ex_bits = num_bits - 1;
        let ex_code_len = blocked_ex_code_bytes(dim, ex_bits);
        // With an all-ones query these codes select only LUT endpoints, so
        // quantization is exact. For eight ex bits, leave the low nibble zero.
        let max_code = if ex_bits == 8 {
            0xf0
        } else {
            ((1u16 << ex_bits) - 1) as u8
        };
        let mut ex_codes = vec![0; rows * ex_code_len];
        let mut ex_values = vec![max_code; dim];
        crate::vector::bq::ex_dot::pack_blocked_row(
            &ex_values,
            ex_bits,
            &mut ex_codes[..ex_code_len],
        );
        ex_values[dim / 2..].fill(0);
        crate::vector::bq::ex_dot::pack_blocked_row(
            &ex_values,
            ex_bits,
            &mut ex_codes[ex_code_len..2 * ex_code_len],
        );
        let ex_codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(ex_codes), ex_code_len as i32)
                .unwrap();
        let packed_ex_codes = pack_codes(&ex_codes);
        let query = vec![1.0; dim];
        let mut dist_table = vec![0.0; dim * 4];
        build_dist_table_direct_into::<Float32Type>(&query, &mut dist_table);
        let codes = vec![0; rows * rabit_binary_code_bytes(dim)];
        let add_factors = vec![0.0; rows];
        let scale_factors = vec![1.0; rows];
        let ex_scale_factors = vec![-1.0; rows];
        let calc = RabitDistCalculator::new(
            dim,
            num_bits,
            RabitQueryEstimator::RawQuery,
            Cow::Borrowed(&dist_table),
            Cow::Borrowed(&query),
            dim as f32,
            &codes,
            Some(ex_codes.values().as_primitive::<UInt8Type>().values()),
            ex_code_len,
            &add_factors,
            &scale_factors,
            None,
            Some(&add_factors),
            Some(&ex_scale_factors),
            Some(
                packed_ex_codes
                    .values()
                    .as_primitive::<UInt8Type>()
                    .values(),
            ),
            0.0,
            0.0,
            approx_mode,
        );

        let distances = calc.distance_all(0);
        assert_eq!(distances.len(), rows);
        let code_bias = (1u32 << ex_bits) as f32 - 0.5;
        for (id, &distance) in distances.iter().enumerate() {
            let ex_dot = match id {
                0 => max_code as f32 * dim as f32,
                1 => max_code as f32 * (dim / 2) as f32,
                _ => 0.0,
            };
            let expected = code_bias * dim as f32 - ex_dot;
            assert_eq!(calc.distance(id as u32), expected);
            assert_eq!(
                distance, expected,
                "num_bits={num_bits}, dim={dim}, row={id}: FastScan differs from the exact score"
            );
        }
    }

    /// A dist table whose `num_tables`-scaled reconstruction overflows `f32`
    /// must fall back to exact distances rather than the affine dequant's
    /// `0 * inf = NaN`. Covers both the u8 (Normal) and u16 (Accurate) LUT
    /// paths end-to-end through `distance_all`, asserting the result is
    /// NaN-free and bit-identical to the always-exact per-row computation.
    #[rstest]
    fn test_degenerate_dist_table_falls_back_to_exact_distances(
        #[values(ApproxMode::Normal, ApproxMode::Accurate)] approx_mode: ApproxMode,
    ) {
        let code_dim = 8usize;
        let num_rows = BATCH_SIZE + 5;
        let num_bits = 3;
        let ex_bits = rabit_ex_bits(num_bits).unwrap();
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values((0..num_rows).map(|idx| (idx * 19) as u8)),
            rabit_binary_code_bytes(code_dim) as i32,
        )
        .unwrap();
        let ex_codes = make_test_ex_codes(num_rows, code_dim, num_bits);
        let batch = make_test_batch_with_ex(codes, ex_codes);
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;

        let mut calc = storage.dist_calculator(query, 4.0);
        calc.approx_mode = approx_mode;
        // num_tables = (code_dim * 4) / SEGMENT_NUM_CODES = 2; the extrema sum
        // (qmax - qmin = 4e38) overflows when scaled by num_tables, so the
        // quantizer returns `Exact`. Per-row sums stay finite (each row reads
        // one entry per segment), so the exact path is well-defined.
        let mut degenerate = vec![0.0f32; code_dim * 4];
        degenerate[0] = -2e38;
        degenerate[1] = 2e38;
        calc.dist_table = Cow::Owned(degenerate);

        let code_len = rabit_binary_code_bytes(code_dim);
        let ex_codes = calc.ex_codes.unwrap();
        let ex_add_factors = calc.ex_add_factors.unwrap();
        let ex_scale_factors = calc.ex_scale_factors.unwrap();
        let expected = (0..num_rows)
            .map(|id| {
                let binary_ip = compute_single_rq_distance(
                    calc.codes,
                    id,
                    num_rows,
                    code_len,
                    &calc.dist_table,
                );
                calc.raw_query_multi_bit_exact_distance(
                    id,
                    binary_ip,
                    ex_bits,
                    ex_codes,
                    ex_add_factors,
                    ex_scale_factors,
                )
            })
            .collect::<Vec<_>>();

        let actual = calc.distance_all(0);
        assert_eq!(actual.len(), num_rows);
        for id in 0..num_rows {
            assert!(
                !actual[id].is_nan(),
                "approx_mode={approx_mode:?} id={id}: degenerate table produced NaN"
            );
            assert_eq!(
                actual[id].to_bits(),
                expected[id].to_bits(),
                "approx_mode={approx_mode:?} id={id}: distance_all must match the exact path"
            );
        }
    }

    #[test]
    fn test_raw_query_multi_bit_accumulate_topk_uses_lower_bound_gating() {
        let code_dim = 8usize;
        let num_rows = BATCH_SIZE + 9;
        let num_bits = 3;
        let ex_bits = rabit_ex_bits(num_bits).unwrap();
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values((0..num_rows).map(|idx| (idx * 19) as u8)),
            1,
        )
        .unwrap();
        let ex_code_len = rabit_ex_code_bytes(code_dim, ex_bits).unwrap();
        let ex_codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values(
                (0..num_rows * ex_code_len).map(|idx| (idx * 29 % 251) as u8),
            ),
            ex_code_len as i32,
        )
        .unwrap();
        let batch = make_test_batch_with_ex(codes, ex_codes)
            .replace_column_by_name(
                ERROR_FACTORS_COLUMN,
                Arc::new(Float32Array::from(vec![1000.0; num_rows])),
            )
            .unwrap();
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let calc = storage.dist_calculator(query, 4.0);
        assert!(
            calc.raw_query_lower_bound_gating_disabled_reason()
                .is_none()
        );

        let k = 5;
        let mut binary_ips = Vec::new();
        let mut binary_u16_scratch = Vec::new();
        let mut binary_u8_scratch = Vec::new();
        let mut binary_u32_scratch = Vec::new();
        calc.binary_distances_with_scratch(
            num_rows,
            rabit_binary_code_bytes(code_dim),
            &mut binary_ips,
            &mut binary_u16_scratch,
            &mut binary_u8_scratch,
            &mut binary_u32_scratch,
        );
        let ex_codes = calc.ex_codes.unwrap();
        let ex_add_factors = calc.ex_add_factors.unwrap();
        let ex_scale_factors = calc.ex_scale_factors.unwrap();
        let mut expected = binary_ips
            .iter()
            .copied()
            .enumerate()
            .map(|(id, binary_ip)| {
                (
                    id,
                    calc.raw_query_multi_bit_exact_distance(
                        id,
                        binary_ip,
                        ex_bits,
                        ex_codes,
                        ex_add_factors,
                        ex_scale_factors,
                    ),
                )
            })
            .collect::<Vec<_>>();
        expected.sort_by(|left, right| left.1.total_cmp(&right.1));
        expected.truncate(k);
        let mut expected = expected
            .into_iter()
            .map(|(id, dist)| (id as u64, dist))
            .collect::<Vec<_>>();
        expected.sort_by_key(|left| left.0);

        let mut heap = BinaryHeap::with_capacity(k);
        let mut distances = Vec::new();
        let mut u16_scratch = Vec::new();
        let mut u8_scratch = Vec::new();
        let mut u32_scratch = Vec::new();
        calc.accumulate_topk_with_scratch(
            k,
            None,
            None,
            |id| id as u64,
            &mut heap,
            &mut distances,
            &mut u16_scratch,
            &mut u8_scratch,
            &mut u32_scratch,
        );
        let mut actual = heap
            .into_iter()
            .map(|node| (node.id, node.dist.0))
            .collect::<Vec<_>>();
        actual.sort_by_key(|left| left.0);

        assert_eq!(actual.len(), expected.len());
        for ((actual_id, actual_dist), (expected_id, expected_dist)) in
            actual.into_iter().zip(expected)
        {
            assert_eq!(actual_id, expected_id);
            assert!(
                (actual_dist - expected_dist).abs() < 1e-5,
                "actual={actual_dist}, expected={expected_dist}"
            );
        }
    }

    /// Inputs crafted so the top-k scan outcomes are fully determined by the
    /// factor columns: with zero scale factors, a zero query factor, and a
    /// query error of one, the lower bound is
    /// `add_factors[id] - error_factors[id]`, and with zero ex scale factors
    /// the exact distance is `ex_add_factors[id]`, regardless of the random
    /// codes and query.
    struct CraftedTopkData {
        codes: Vec<u8>,
        ex_codes: Vec<u8>,
        dist_table: Vec<f32>,
        ex_query: Vec<f32>,
        scale_factors: Vec<f32>,
        add_factors: Vec<f32>,
        error_factors: Vec<f32>,
        ex_scale_factors: Vec<f32>,
        ex_add_factors: Vec<f32>,
    }

    const CRAFTED_TOPK_DIM: usize = 64;
    const CRAFTED_TOPK_NUM_BITS: u8 = 5;

    impl CraftedTopkData {
        fn new(
            exact_dists: &[f32],
            lower_bound_margins: &[f32],
            error_factors: Vec<f32>,
            rng: &mut SmallRng,
        ) -> Self {
            let n = exact_dists.len();
            let code_len = rabit_binary_code_bytes(CRAFTED_TOPK_DIM);
            let ex_code_len = blocked_ex_code_bytes(CRAFTED_TOPK_DIM, CRAFTED_TOPK_NUM_BITS - 1);
            let add_factors = izip!(exact_dists, lower_bound_margins, &error_factors)
                .map(|(dist, margin, error)| dist - margin + error)
                .collect();
            Self {
                codes: (0..n * code_len).map(|_| rng.random()).collect(),
                ex_codes: (0..n * ex_code_len).map(|_| rng.random()).collect(),
                dist_table: (0..CRAFTED_TOPK_DIM * 4)
                    .map(|_| rng.random_range(-1.0f32..1.0))
                    .collect(),
                ex_query: (0..CRAFTED_TOPK_DIM)
                    .map(|_| rng.random_range(-1.0f32..1.0))
                    .collect(),
                scale_factors: vec![0.0; n],
                add_factors,
                error_factors,
                ex_scale_factors: vec![0.0; n],
                ex_add_factors: exact_dists.to_vec(),
            }
        }

        fn calculator(&self, approx_mode: ApproxMode) -> RabitDistCalculator<'_> {
            RabitDistCalculator::new(
                CRAFTED_TOPK_DIM,
                CRAFTED_TOPK_NUM_BITS,
                RabitQueryEstimator::RawQuery,
                Cow::Borrowed(self.dist_table.as_slice()),
                Cow::Borrowed(self.ex_query.as_slice()),
                0.7,
                &self.codes,
                Some(&self.ex_codes),
                blocked_ex_code_bytes(CRAFTED_TOPK_DIM, CRAFTED_TOPK_NUM_BITS - 1),
                &self.add_factors,
                &self.scale_factors,
                Some(&self.error_factors),
                Some(&self.ex_add_factors),
                Some(&self.ex_scale_factors),
                None,
                0.0,
                1.0,
                approx_mode,
            )
        }
    }

    fn canonical_heap_rows(heap: BinaryHeap<OrderedNode<u64>>) -> Vec<(u32, u64)> {
        let mut rows = heap
            .into_iter()
            .map(|node| (node.dist.0.to_bits(), node.id))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    }

    #[rstest]
    fn test_filtered_sparse_binary_ips_match_bulk(
        #[values(ApproxMode::Normal, ApproxMode::Accurate)] approx_mode: ApproxMode,
        #[values(false, true)] sign_planes: bool,
    ) {
        for n in [0usize, 17, 33, 65, 129] {
            let mut rng = SmallRng::seed_from_u64(771 + n as u64);
            let exact = (0..n)
                .map(|_| rng.random_range(0.0..20.0))
                .collect::<Vec<_>>();
            let mut data = CraftedTopkData::new(&exact, &vec![1.0; n], vec![0.7; n], &mut rng);
            data.scale_factors.fill(0.3);
            data.ex_scale_factors.fill(0.2);
            let raw = RabitRawQueryContext::new(
                CRAFTED_TOPK_DIM,
                CRAFTED_TOPK_NUM_BITS - 1,
                data.ex_query.clone(),
                data.dist_table.clone(),
                Vec::new(),
                0.7,
            );
            let row_ids = (0..n as u64).collect::<Vec<_>>();
            let mut calc = data.calculator(approx_mode);
            calc.raw_query = Some(&raw);
            calc.sign_row_ids = sign_planes.then_some(row_ids.as_slice());
            let selections = if n == 0 {
                vec![Vec::new()]
            } else {
                vec![
                    vec![],
                    vec![0],
                    vec![n - 1],
                    vec![0, n / 2, n - 1],
                    vec![0, 0, n - 1],
                    vec![n + 1, 0],
                    (0..n).step_by(3).collect(),
                ]
            };
            for selected in selections {
                for k in [1, 3] {
                    for (lower, upper) in [(None, None), (Some(-1.0), Some(100.0))] {
                        let mut sparse_heap = BinaryHeap::new();
                        let mut bulk_heap = BinaryHeap::new();
                        let mut dists = vec![123.0];
                        let mut u16_scratch = Vec::new();
                        let mut u8_scratch = Vec::new();
                        let mut u32_scratch = Vec::new();
                        for pass in 0..2u64 {
                            calc.accumulate_filtered_topk_with_scratch(
                                k,
                                lower,
                                upper,
                                selected
                                    .iter()
                                    .map(|&id| (id as u32, id as u64 + pass * 1000)),
                                |_| true,
                                &mut sparse_heap,
                                &mut dists,
                                &mut u16_scratch,
                                &mut u8_scratch,
                                &mut u32_scratch,
                            );
                            if n > 0
                                && approx_mode == ApproxMode::Normal
                                && !sign_planes
                                && selected.len() <= n / 16
                            {
                                assert!(dists.is_empty());
                            } else {
                                assert_eq!(dists.len(), n);
                            }
                            let mut iter = selected.iter();
                            let unknown_length = std::iter::from_fn(|| {
                                iter.next().map(|&id| (id as u32, id as u64 + pass * 1000))
                            });
                            calc.accumulate_filtered_topk_with_scratch(
                                k,
                                lower,
                                upper,
                                unknown_length,
                                |_| true,
                                &mut bulk_heap,
                                &mut dists,
                                &mut u16_scratch,
                                &mut u8_scratch,
                                &mut u32_scratch,
                            );
                            assert_eq!(dists.len(), n);
                        }
                        assert_eq!(
                            canonical_heap_rows(sparse_heap),
                            canonical_heap_rows(bulk_heap),
                            "n={n} selected={selected:?} k={k} mode={approx_mode:?} planes={sign_planes}"
                        );
                    }
                }
            }
        }
    }

    #[rstest]
    fn test_selected_topk_matches_scalar(
        #[values(ApproxMode::Normal, ApproxMode::Accurate)] mode: ApproxMode,
    ) {
        const ROWS: usize = 117;
        let mut rng = SmallRng::seed_from_u64(962);
        let distances = (0..ROWS)
            .map(|i| ((i * 17) % 23) as f32)
            .collect::<Vec<_>>();
        let mut data = CraftedTopkData::new(&distances, &[0.0; ROWS], vec![0.0; ROWS], &mut rng);
        // NaN bounds must fall through to exact scoring on either side of a
        // SIMD boundary. NaN exact scores keep the scalar heap's ordering.
        data.add_factors[15] = f32::NAN;
        data.add_factors[16] = f32::NAN;
        data.ex_add_factors[17] = f32::NAN;
        let calc = data.calculator(mode);
        // Offsets, including those of reused/deleted rows, are in storage
        // order. Returned IDs can be non-monotonic and above the u32 range.
        let row_id = |offset: u32| u64::from(offset.reverse_bits()) + (1 << 36);
        let all = (0..ROWS as u32).collect::<Vec<_>>();
        let mut duplicate = all.clone();
        duplicate[1] = 0;
        let mut reordered = all.clone();
        reordered.swap(0, 1);
        for selected in [
            vec![],
            (0..ROWS as u32).step_by(16).collect(),
            (0..ROWS as u32).step_by(6).collect(),
            // Alternating mixed, full, empty and mixed groups plus a partial tail.
            all.iter()
                .copied()
                .filter(|i| match (i / 16) % 4 {
                    0 => i % 3 != 0,
                    1 => true,
                    2 => false,
                    _ => i % 2 == 0,
                })
                .collect(),
            duplicate,
            reordered,
            all,
        ] {
            for k in [1, 7, ROWS + 1] {
                for (lower, upper) in [(None, None), (Some(2.0), Some(16.0))] {
                    let seed = BinaryHeap::from([OrderedNode::new(99, OrderedFloat(13.0))]);
                    let mut scalar = seed.clone();
                    let mut actual = seed;
                    let mut scratch = QueryScratch::new();
                    take_captured_prune_counters();
                    calc.accumulate_filtered_topk_with_scratch(
                        k,
                        lower,
                        upper,
                        selected.iter().map(|&id| (id, row_id(id))),
                        |_| true,
                        &mut scalar,
                        &mut scratch.distances,
                        &mut scratch.u16,
                        &mut scratch.u8,
                        &mut scratch.u32,
                    );
                    let scalar_counters = take_captured_prune_counters();
                    calc.accumulate_selected_topk_with_scratch(
                        k,
                        lower,
                        upper,
                        &selected,
                        row_id,
                        &mut actual,
                        &mut scratch.distances,
                        &mut scratch.u16,
                        &mut scratch.u8,
                        &mut scratch.u32,
                    );
                    assert_eq!(canonical_heap_rows(actual), canonical_heap_rows(scalar));
                    let counters = take_captured_prune_counters();
                    assert_eq!(counters, scalar_counters);
                    assert_eq!(counters[0].candidates, selected.len());
                }
            }
        }
    }

    /// The dense (SIMD-pruned) scan must reproduce the sparse scalar scan
    /// exactly: identical heap contents including row ids, and the k smallest
    /// in-bounds exact distances overall.
    #[rstest]
    fn test_raw_query_multi_bit_topk_dense_matches_sparse(
        #[values(ApproxMode::Normal, ApproxMode::Accurate)] approx_mode: ApproxMode,
        #[values("descending", "ascending", "random", "duplicates", "duplicate_ties")]
        ordering: &str,
    ) {
        for n in [1usize, 15, 16, 17, 100, 4109] {
            let mut rng = SmallRng::seed_from_u64(n as u64 * 31 + ordering.len() as u64);
            let exact_dists: Vec<f32> = match ordering {
                // Improving rows force constant heap updates.
                "descending" => (0..n).map(|id| (n - id) as f32).collect(),
                // Worsening rows force mass pruning, the common regime.
                "ascending" => (0..n).map(|id| id as f32).collect(),
                "random" => (0..n).map(|_| rng.random_range(0.0..n as f32)).collect(),
                "duplicates" => (0..n).map(|id| (id % 7) as f32).collect(),
                // Lower bound equals the distance, so heap-threshold and
                // upper-bound comparisons hit exact `>=` ties.
                "duplicate_ties" => (0..n).map(|id| (id % 5) as f32).collect(),
                _ => unreachable!(),
            };
            let (margins, error_factors) = if ordering == "duplicate_ties" {
                (vec![0.0; n], vec![0.0; n])
            } else if ordering == "random" {
                (
                    (0..n).map(|_| rng.random_range(0.0f32..2.0)).collect(),
                    (0..n).map(|_| rng.random_range(0.0f32..1.0)).collect(),
                )
            } else {
                (
                    vec![1.0; n],
                    (0..n).map(|_| rng.random_range(0.0f32..1.0)).collect(),
                )
            };
            let data = CraftedTopkData::new(&exact_dists, &margins, error_factors, &mut rng);
            let calc = data.calculator(approx_mode);
            assert!(
                calc.raw_query_lower_bound_gating_disabled_reason()
                    .is_none()
            );

            let max_dist = exact_dists.iter().fold(0.0f32, |acc, dist| acc.max(*dist));
            for k in [1usize, 10, n + 7] {
                for bounds in [(None, None), (Some(max_dist * 0.25), Some(max_dist * 0.7))] {
                    let (lower_bound, upper_bound) = bounds;
                    let mut dense_heap = BinaryHeap::new();
                    let mut sparse_heap = BinaryHeap::new();
                    let mut dists = Vec::new();
                    let mut u16_scratch = Vec::new();
                    let mut u8_scratch = Vec::new();
                    let mut u32_scratch = Vec::new();
                    // Two passes sharing the heap, as IVF partition probing
                    // does: the second pass starts with a full, tight heap.
                    for pass in 0..2u64 {
                        let offset = pass * n as u64;
                        calc.accumulate_topk_with_scratch(
                            k,
                            lower_bound,
                            upper_bound,
                            |id| id as u64 + offset,
                            &mut dense_heap,
                            &mut dists,
                            &mut u16_scratch,
                            &mut u8_scratch,
                            &mut u32_scratch,
                        );
                        calc.accumulate_filtered_topk_with_scratch(
                            k,
                            lower_bound,
                            upper_bound,
                            (0..n as u32).map(|id| (id, id as u64 + offset)),
                            |_| true,
                            &mut sparse_heap,
                            &mut dists,
                            &mut u16_scratch,
                            &mut u8_scratch,
                            &mut u32_scratch,
                        );
                    }
                    let dense = canonical_heap_rows(dense_heap);
                    let sparse = canonical_heap_rows(sparse_heap);
                    assert_eq!(
                        dense, sparse,
                        "ordering={ordering} n={n} k={k} bounds={bounds:?} mode={approx_mode:?}"
                    );

                    // The distance multiset must be the k smallest in-bounds
                    // distances over both passes. Row ids are not compared:
                    // evictions among tied maxima depend on heap layout.
                    let query_lower_bound = lower_bound.unwrap_or(f32::MIN);
                    let query_upper_bound = upper_bound.unwrap_or(f32::MAX);
                    let mut expected = (0..2 * n)
                        .map(|row| exact_dists[row % n])
                        .filter(|dist| *dist >= query_lower_bound && *dist < query_upper_bound)
                        .map(|dist| dist.to_bits())
                        .collect::<Vec<_>>();
                    expected.sort_unstable();
                    expected.truncate(k);
                    let actual = dense.iter().map(|(dist, _)| *dist).collect::<Vec<_>>();
                    assert_eq!(
                        actual, expected,
                        "ordering={ordering} n={n} k={k} bounds={bounds:?} mode={approx_mode:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_raw_query_one_bit_distance_uses_binary_factors_without_ex_columns() {
        let code_dim = 8usize;
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits: 1,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0xff, 0x00]), 1).unwrap();
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let calc = storage.dist_calculator(query, 3.0);

        assert_eq!(calc.distance_all(0), vec![5.0, -2.0]);
    }

    #[test]
    fn test_raw_query_context_matches_fallback_and_only_updates_partition_factor() {
        let code_dim = 8usize;
        let identity = Float32Array::from_iter_values(
            (0..code_dim)
                .flat_map(|row| (0..code_dim).map(move |col| if row == col { 1.0 } else { 0.0 })),
        );
        let rotate_mat =
            FixedSizeListArray::try_new_from_values(identity, code_dim as i32).unwrap();
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(rotate_mat),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: code_dim as u32,
            num_bits: 2,
            packed: false,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0xff, 0xff]), 1).unwrap();
        let ex_codes =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0x00, 0xff]), 1).unwrap();
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch_with_ex(codes, ex_codes),
            &metadata,
            DistanceType::Dot,
            None,
        )
        .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let rotated_centroid = vec![0.25; code_dim];
        let raw_query = metadata.prepare_raw_query_context(query.as_ref()).unwrap();

        for approx_mode in [ApproxMode::Normal, ApproxMode::Accurate] {
            let mut fallback_scratch = Vec::new();
            let expected = storage
                .dist_calculator_with_scratch(
                    query.clone(),
                    123.0,
                    Some(QueryResidual::RabitRawQuery {
                        rotated_centroid: Some(&rotated_centroid),
                        query: None,
                    }),
                    &mut fallback_scratch,
                    DistanceCalculatorOptions { approx_mode },
                )
                .distance_all(0);

            let mut prepared_scratch = Vec::new();
            let actual = storage
                .dist_calculator_with_scratch(
                    query.clone(),
                    456.0,
                    Some(QueryResidual::RabitRawQuery {
                        rotated_centroid: Some(&rotated_centroid),
                        query: Some(&raw_query),
                    }),
                    &mut prepared_scratch,
                    DistanceCalculatorOptions { approx_mode },
                )
                .distance_all(0);

            assert_eq!(actual, expected);
            assert!(prepared_scratch.is_empty());
        }
    }

    #[rstest]
    fn test_dot_query_projection_scales_scores_and_pruning(
        #[values(1, 5, 9)] num_bits: u8,
        #[values(ApproxMode::Fast, ApproxMode::Normal, ApproxMode::Accurate)]
        approx_mode: ApproxMode,
        #[values(-0.25, 0.0, 0.25)] centroid_value: f32,
    ) {
        const DIM: usize = 64;
        const ROWS: usize = 35; // Both SIMD batches and scalar tails.
        let mut metadata = make_test_metadata(DIM);
        metadata.num_bits = num_bits;
        let codes = make_test_codes(ROWS, DIM as i32);
        let batch = if num_bits == 1 {
            make_test_batch(codes)
        } else {
            make_test_batch_with_ex(codes, make_test_ex_codes(ROWS, DIM, num_bits))
        };
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::Dot, None)
                .unwrap();
        let centroid = vec![centroid_value; DIM];
        let query = (0..DIM)
            .map(|i| (i % 7) as f32 / 8.0 - 0.125)
            .collect::<Vec<_>>();
        let mut reference_distances = Vec::new();
        let mut reference_ids = Vec::new();
        let mut reference_scalar = Vec::new();
        for scale in [1.0, 0.125, 8.0] {
            let scaled = query.iter().map(|q| q * scale).collect::<Vec<_>>();
            // A supplied rotated centroid is authoritative; the distance argument
            // is deliberately unrelated, as in the prepared-query entry point.
            let factors = storage.raw_query_factors(123.0, &scaled, Some(&centroid));
            let expected_alpha = if centroid_value == 0.0 {
                0.0
            } else {
                scaled.iter().sum::<f32>() / (DIM as f32 * centroid_value)
            };
            assert!((factors.add_scale - expected_alpha).abs() < 1e-5);
            if num_bits > 1 {
                let expected_error = scaled
                    .iter()
                    .zip(&centroid)
                    .map(|(q, c)| (q - expected_alpha * c).powi(2))
                    .sum::<f32>()
                    .sqrt();
                assert!((factors.error - expected_error).abs() < 1e-4);
            }
            let calc = storage.distance_calculator_from_parts(RabitDistCalculatorParts {
                dim: DIM,
                dist_table: Cow::Owned(build_dist_table_direct::<Float32Type>(&scaled)),
                ex_query: Cow::Borrowed(&scaled),
                sum_q: scaled.iter().sum(),
                query_factors: factors,
                approx_mode,
                raw_query: None,
            });
            let distances = calc.distance_all(ROWS);
            let mut heap = BinaryHeap::new();
            calc.accumulate_topk_with_scratch(
                10,
                None,
                None,
                |id| id as u64,
                &mut heap,
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            let mut ids = heap.into_iter().map(|node| node.id).collect::<Vec<_>>();
            ids.sort_unstable();
            if scale == 1.0 {
                reference_scalar = (0..ROWS)
                    .map(|id| calc.distance(id as u32))
                    .collect::<Vec<_>>();
                reference_distances = distances;
                reference_ids = ids;
            } else {
                assert_eq!(ids, reference_ids);
                for (id, (&actual, &reference)) in
                    distances.iter().zip(&reference_distances).enumerate()
                {
                    let expected = 1.0 + scale * (reference - 1.0);
                    assert!(
                        (actual - expected).abs() <= 2e-4 * expected.abs().max(1.0),
                        "row={id}, scale={scale}, actual={actual}, expected={expected}"
                    );
                    let scalar = calc.distance(id as u32);
                    let expected_scalar = 1.0 + scale * (reference_scalar[id] - 1.0);
                    assert!(
                        (scalar - expected_scalar).abs() <= 2e-4 * expected_scalar.abs().max(1.0)
                    );
                }
            }
        }
        let zero = vec![0.0; DIM];
        let factors = storage.raw_query_factors(1.0, &zero, Some(&centroid));
        assert_eq!(factors.add_scale, 0.0);
        assert_eq!(factors.add, 1.0);
        assert_eq!(factors.error, 0.0);
        // Without a centroid, the uncorrected residual estimator must still use
        // ||q|| for its bound, not the dot distance to the centroid.
        let factors = storage.raw_query_factors(-100.0, &query, None);
        assert_eq!(factors.add_scale, 0.0);
        if num_bits > 1 {
            assert!((factors.error - dot(&query, &query).sqrt()).abs() < 1e-5);
        }
    }

    #[rstest]
    fn test_dot_projection_preserves_zero_residual_distance(
        #[values(1, 5, 9)] num_bits: u8,
        #[values(ApproxMode::Fast, ApproxMode::Normal, ApproxMode::Accurate)]
        approx_mode: ApproxMode,
        #[values(-1e-8, 1e-8)] centroid_value: f32,
    ) {
        const DIM: usize = 64;
        const ROWS: usize = 35;
        let mut metadata = make_test_metadata(DIM);
        metadata.num_bits = num_bits;
        let codes = make_test_codes(ROWS, DIM as i32);
        let batch = if num_bits == 1 {
            make_test_batch(codes)
        } else {
            make_test_batch_with_ex(codes, make_test_ex_codes(ROWS, DIM, num_bits))
        };
        let mut storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::Dot, None)
                .unwrap();
        // A vector equal to its centroid has a zero residual, regardless of codes.
        storage.add_factors = Float32Array::from(vec![1.0; ROWS]);
        storage.scale_factors = Float32Array::from(vec![0.0; ROWS]);
        storage.error_factors = Some(Float32Array::from(vec![0.0; ROWS]));
        if num_bits > 1 {
            storage.ex_add_factors = Some(Float32Array::from(vec![1.0; ROWS]));
            storage.ex_scale_factors = Some(Float32Array::from(vec![0.0; ROWS]));
        }
        let query = vec![1.0; DIM];
        let centroid = vec![centroid_value; DIM];
        let expected = 1.0 - dot(&query, &centroid);
        let calc = storage.distance_calculator_from_parts(RabitDistCalculatorParts {
            dim: DIM,
            dist_table: Cow::Owned(build_dist_table_direct::<Float32Type>(&query)),
            ex_query: Cow::Borrowed(&query),
            sum_q: query.iter().sum(),
            query_factors: storage.raw_query_factors(expected, &query, Some(&centroid)),
            approx_mode,
            raw_query: None,
        });
        for (id, distance) in calc.distance_all(ROWS).into_iter().enumerate() {
            assert_eq!(distance, expected, "bulk row={id}");
            assert_eq!(calc.distance(id as u32), expected, "scalar row={id}");
        }
        let mut heap = BinaryHeap::new();
        calc.accumulate_topk_with_scratch(
            ROWS,
            None,
            Some(0.5),
            |id| id as u64,
            &mut heap,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
        assert!(heap.is_empty(), "all distances exceed the upper bound");
    }

    #[rstest]
    #[case::near_parallel(1e-5)]
    #[case::parallel(0.0)]
    fn test_dot_projection_residual_bound_near_parallel(#[case] perturbation: f32) {
        const DIM: usize = 64;
        let mut metadata = make_test_metadata(DIM);
        metadata.num_bits = 5;
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch_with_ex(
                make_test_codes(1, DIM as i32),
                make_test_ex_codes(1, DIM, 5),
            ),
            &metadata,
            DistanceType::Dot,
            None,
        )
        .unwrap();
        let centroid = vec![0.125; DIM];
        let query = (0..DIM)
            .map(|i| {
                0.125
                    + if i % 2 == 0 {
                        perturbation
                    } else {
                        -perturbation
                    }
            })
            .collect::<Vec<_>>();
        let factors = storage.raw_query_factors(1.0, &query, Some(&centroid));
        let residual_norm = query
            .iter()
            .zip(&centroid)
            .map(|(&q, &c)| (q as f64 - factors.add_scale as f64 * c as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(factors.error as f64 >= residual_norm);
        assert!((factors.error as f64 - residual_norm).abs() < 1e-10);
        let calc = storage.distance_calculator_from_parts(RabitDistCalculatorParts {
            dim: DIM,
            dist_table: Cow::Owned(build_dist_table_direct::<Float32Type>(&query)),
            ex_query: Cow::Borrowed(&query),
            sum_q: query.iter().sum(),
            query_factors: factors,
            approx_mode: ApproxMode::Normal,
            raw_query: None,
        });
        // The bound must retain the margin even when the two squared energies
        // round to the same f32 value. A heap threshold inside it must not prune.
        let binary_ip = 0.5 * calc.sum_q;
        let binary_distance = calc.raw_query_binary_distance(0, binary_ip);
        let bound = calc.raw_query_lower_bound(0, binary_ip).unwrap();
        let margin = calc.error_factors.unwrap()[0] as f64 * residual_norm;
        if perturbation > 0.0 {
            let threshold = (binary_distance as f64 - margin * 0.5) as f32;
            assert!(bound < threshold);
            let masks = scaled_prune_mask_kernel().call(
                &[binary_ip; PRUNE_LANES],
                &[calc.scale_factors[0]; PRUNE_LANES],
                &[calc.add_factors[0]; PRUNE_LANES],
                &[calc.error_factors.unwrap()[0]; PRUNE_LANES],
                &ScaledLowerBoundTerms {
                    half_sum_q: 0.5 * calc.sum_q,
                    add_factor_scale: calc.add_factor_scale,
                    add_factor_offset: calc.add_factor_offset,
                    query_factor: calc.query_factor,
                    query_error: calc.query_error,
                },
                f32::INFINITY,
                Some(threshold),
            );
            assert_eq!(masks, (0, 0), "the residual margin must keep every lane");
        } else {
            assert_eq!(bound, binary_distance);
        }
    }

    #[rstest]
    #[case::projected(Some(0.25))]
    #[case::zero_centroid(Some(0.0))]
    #[case::tiny_centroid(Some(1e-20))]
    #[case::missing_centroid(None)]
    fn test_dot_query_projection_handles_overflowed_squared_norm(
        #[case] centroid_value: Option<f32>,
    ) {
        const DIM: usize = 64;
        let mut metadata = make_test_metadata(DIM);
        metadata.num_bits = 5;
        let batch = make_test_batch_with_ex(
            make_test_codes(2, DIM as i32),
            make_test_ex_codes(2, DIM, 5),
        );
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::Dot, None)
                .unwrap();
        let query = (0..DIM).map(|i| (i % 7) as f32 * 1e20).collect::<Vec<_>>();
        let centroid = centroid_value.map(|v| vec![v; DIM]);
        let factors = storage.raw_query_factors(1.0, &query, centroid.as_deref());
        assert!(factors.add_scale.is_finite());
        assert!(factors.add.is_finite());
        assert!(factors.error.is_finite() && factors.error > 0.0);
        let expected = query
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let c = centroid.as_ref().map_or(0.0, |c| c[i] as f64);
                (q as f64 - factors.add_scale as f64 * c).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        assert!((factors.error as f64 / expected - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_try_from_batch_canonicalizes_rq_codes_to_packed_layout() {
        let original_codes = make_test_codes(50, 64);
        let metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        assert!(!metadata.packed);

        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes.clone()),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();

        assert!(storage.metadata().packed);
        let stored_batch = storage.to_batches().unwrap().next().unwrap();
        let stored_codes = stored_batch[RABIT_CODE_COLUMN].as_fixed_size_list();
        let expected_codes = pack_codes(&original_codes);
        assert_codes_eq(stored_codes, &expected_codes);
    }

    #[test]
    fn test_try_from_batch_uses_l2_for_cosine() {
        let original_codes = make_test_codes(50, 64);
        let metadata = make_test_metadata(original_codes.value_length() as usize * 8);

        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes),
            &metadata,
            DistanceType::Cosine,
            None,
        )
        .unwrap();

        assert_eq!(storage.distance_type(), DistanceType::L2);
    }

    #[test]
    fn test_residual_query_cosine_uses_l2_query_factor() {
        let original_codes = make_test_codes(50, 64);
        let mut metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        metadata.query_estimator = RabitQueryEstimator::ResidualQuery;
        let batch = make_test_batch(original_codes);

        let cosine_storage = RabitQuantizationStorage::try_from_batch(
            batch.clone(),
            &metadata,
            DistanceType::Cosine,
            None,
        )
        .unwrap();
        let l2_storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();

        assert_eq!(cosine_storage.distance_type(), DistanceType::Cosine);

        let query = Arc::new(Float32Array::from(vec![0.125; 64])) as ArrayRef;
        let dist_q_c = 0.25;
        let cosine_distances = cosine_storage
            .dist_calculator(query.clone(), dist_q_c)
            .distance_all(0);
        let l2_distances = l2_storage.dist_calculator(query, dist_q_c).distance_all(0);

        assert_eq!(cosine_distances, l2_distances);
    }

    #[test]
    fn test_try_from_batch_requires_ex_columns_for_multi_bit_rq() {
        let original_codes = make_test_codes(50, 64);
        let mut metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        metadata.num_bits = 2;

        let err = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("requires __blocked_ex_codes column"),
            "{}",
            err
        );
    }

    #[test]
    fn test_try_from_batch_requires_ex_add_factors_for_multi_bit_rq() {
        let original_codes = make_test_codes(50, 64);
        let code_dim = original_codes.value_length() as usize * 8;
        let ex_codes = make_test_ex_codes(original_codes.len(), code_dim, 9);
        let mut metadata = make_test_metadata(code_dim);
        metadata.num_bits = 9;
        let batch = make_test_batch_with_ex(original_codes, ex_codes)
            .drop_column(EX_ADD_FACTORS_COLUMN)
            .unwrap();

        let err =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap_err();
        assert!(
            err.to_string().contains("requires __add_factors_ex column"),
            "{}",
            err
        );
    }

    #[test]
    fn test_try_from_batch_accepts_multi_bit_rq_split_codes() {
        let original_codes = make_test_codes(50, 64);
        let code_dim = original_codes.value_length() as usize * 8;
        let ex_codes = make_test_ex_codes(original_codes.len(), code_dim, 9);
        let mut metadata = make_test_metadata(code_dim);
        metadata.num_bits = 9;

        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch_with_ex(original_codes, ex_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();

        assert!(storage.metadata().packed);
        // Legacy batches are normalized to the blocked column at load.
        let stored_batch = storage.to_batches().unwrap().next().unwrap();
        assert!(stored_batch.column_by_name(RABIT_EX_CODE_COLUMN).is_none());
        assert_eq!(
            stored_batch[RABIT_BLOCKED_EX_CODE_COLUMN]
                .as_fixed_size_list()
                .value_length(),
            64
        );
        assert!(stored_batch.column_by_name(ERROR_FACTORS_COLUMN).is_some());
    }

    #[test]
    fn test_try_from_batch_accepts_missing_error_factors_for_compatibility() {
        let original_codes = make_test_codes(50, 64);
        let code_dim = original_codes.value_length() as usize * 8;
        let ex_codes = make_test_ex_codes(original_codes.len(), code_dim, 9);
        let mut metadata = make_test_metadata(code_dim);
        metadata.num_bits = 9;
        let batch = make_test_batch_with_ex(original_codes, ex_codes)
            .drop_column(ERROR_FACTORS_COLUMN)
            .unwrap();

        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, DistanceType::L2, None)
                .unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let calc = storage.dist_calculator(query, 4.0);

        assert!(storage.error_factors.is_none());
        assert_eq!(
            calc.raw_query_lower_bound_gating_disabled_reason(),
            Some("missing_error_factors")
        );
    }

    #[test]
    fn test_storage_builder_accepts_missing_error_factors_for_compatibility() {
        let original_codes = make_test_codes(50, 64);
        let code_dim = original_codes.value_length() as usize * 8;
        let ex_codes = make_test_ex_codes(original_codes.len(), code_dim, 9);
        let mut metadata = make_test_metadata(code_dim);
        metadata.num_bits = 9;
        let batch_with_error = make_test_batch_with_ex(original_codes.clone(), ex_codes.clone());
        let batch_without_error = make_test_batch_with_ex(original_codes, ex_codes)
            .drop_column(ERROR_FACTORS_COLUMN)
            .unwrap();

        let crate::vector::quantizer::Quantizer::Rabit(quantizer) =
            RabitQuantizer::from_metadata(&metadata, DistanceType::L2).unwrap()
        else {
            unreachable!("RabitMetadata must construct Quantizer::Rabit");
        };
        let builder = crate::vector::storage::StorageBuilder::new(
            "vector".to_string(),
            DistanceType::L2,
            quantizer,
            None,
        )
        .unwrap();

        // Single batch without `__error_factors` must succeed with pruning disabled.
        let storage = builder.build(vec![batch_without_error.clone()]).unwrap();
        let query = Arc::new(Float32Array::from(vec![1.0; code_dim])) as ArrayRef;
        let calc = storage.dist_calculator(query.clone(), 4.0);
        assert!(storage.error_factors.is_none());
        assert_eq!(
            calc.raw_query_lower_bound_gating_disabled_reason(),
            Some("missing_error_factors")
        );

        // Mixed batches (one with, one without `__error_factors`) must also succeed
        // without fabricating error bounds for rows that lacked them.
        let mixed = builder
            .build(vec![batch_with_error, batch_without_error])
            .unwrap();
        let mixed_calc = mixed.dist_calculator(query, 4.0);
        assert!(mixed.error_factors.is_none());
        assert_eq!(
            mixed_calc.raw_query_lower_bound_gating_disabled_reason(),
            Some("missing_error_factors")
        );
    }

    #[test]
    fn test_remap_preserves_packed_rq_storage_layout() {
        let original_codes = make_test_codes(50, 64);
        let metadata = make_test_metadata(original_codes.value_length() as usize * 8);
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(original_codes.clone()),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();

        let mut mapping = HashMap::new();
        mapping.insert(1, Some(101));
        mapping.insert(3, None);
        mapping.insert(4, Some(104));

        let remapped = storage.remap(&RowAddrRemap::direct(mapping)).unwrap();
        assert!(remapped.metadata().packed);

        let remapped_batch = remapped.to_batches().unwrap().next().unwrap();
        let remapped_row_ids = remapped_batch[ROW_ID].as_primitive::<UInt64Type>().values();
        let expected_row_ids = UInt64Array::from_iter_values(
            [0, 101, 2, 104]
                .into_iter()
                .chain(5..original_codes.len() as u64),
        );
        assert_eq!(remapped_row_ids, expected_row_ids.values());

        let remapped_codes = remapped_batch[RABIT_CODE_COLUMN].as_fixed_size_list();
        let repacked = pack_codes(&unpack_codes(remapped_codes));
        assert_codes_eq(remapped_codes, &repacked);
    }

    #[test]
    fn test_remap_preserves_multi_bit_rq_split_columns() {
        // num_bits=9 keeps sequential ex codes; num_bits 4/6/8 (ex_bits
        // 3/5/7) also exercise the bit-plane repack rebuild in `remap`.
        for num_bits in [4, 6, 8, 9u8] {
            test_remap_preserves_multi_bit_rq_split_columns_impl(num_bits);
        }
    }

    fn test_remap_preserves_multi_bit_rq_split_columns_impl(num_bits: u8) {
        let original_codes = make_test_codes(50, 64);
        let code_dim = original_codes.value_length() as usize * 8;
        let ex_codes = make_test_ex_codes(original_codes.len(), code_dim, num_bits);
        let mut metadata = make_test_metadata(code_dim);
        metadata.num_bits = num_bits;
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch_with_ex(original_codes.clone(), ex_codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();

        let mut mapping = HashMap::new();
        mapping.insert(1, Some(101));
        mapping.insert(3, None);
        mapping.insert(4, Some(104));

        let remapped = storage.remap(&RowAddrRemap::direct(mapping)).unwrap();
        let remapped_batch = remapped.to_batches().unwrap().next().unwrap();
        let remapped_row_ids = remapped_batch[ROW_ID].as_primitive::<UInt64Type>().values();
        let expected_row_ids = UInt64Array::from_iter_values(
            [0, 101, 2, 104]
                .into_iter()
                .chain(5..original_codes.len() as u64),
        );
        assert_eq!(remapped_row_ids, expected_row_ids.values());

        // Legacy batches are normalized to the blocked format at load, so the
        // remapped batch carries the blocked column.
        let ex_code_len = blocked_ex_code_bytes(code_dim, rabit_ex_bits(num_bits).unwrap());
        assert_eq!(
            remapped_batch[RABIT_BLOCKED_EX_CODE_COLUMN]
                .as_fixed_size_list()
                .value_length(),
            ex_code_len as i32
        );
        assert_eq!(
            &remapped_batch[EX_ADD_FACTORS_COLUMN]
                .as_primitive::<Float32Type>()
                .values()[..5],
            &[10.5, 11.5, 12.5, 14.5, 15.5]
        );
        assert_eq!(
            &remapped_batch[EX_SCALE_FACTORS_COLUMN]
                .as_primitive::<Float32Type>()
                .values()[..5],
            &[1.5, 2.5, 3.5, 5.5, 6.5]
        );
        assert_eq!(
            &remapped_batch[ERROR_FACTORS_COLUMN]
                .as_primitive::<Float32Type>()
                .values()[..5],
            &[0.25, 1.25, 2.25, 4.25, 5.25]
        );

        // The remapped storage must hold the same kernel-layout ex codes as a
        // storage freshly loaded from the remapped batch.
        let reloaded = RabitQuantizationStorage::try_from_batch(
            remapped_batch,
            &remapped.metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        assert_eq!(remapped.ex_codes, reloaded.ex_codes);
        assert_eq!(
            remapped.ex_codes.as_ref().unwrap().value_length() as usize,
            blocked_ex_code_bytes(code_dim, rabit_ex_bits(num_bits).unwrap())
        );
    }

    /// Past 128 code bytes (rotated dim above 1024) a row's binary sum no
    /// longer fits a `u16`, and the ranking collapses.
    /// See https://github.com/lance-format/lance/issues/7157.
    #[rstest]
    #[case::narrow(1024, false, false)]
    #[case::wide_ragged_chunk(1536, true, false)]
    #[case::wide_overflowing(4096, true, true)]
    fn test_binary_distances_match_exact_at_high_dim(
        #[case] code_dim: usize,
        #[case] expect_wide: bool,
        #[case] expect_u16_overflow: bool,
    ) {
        let num_rows = 64;
        let code_len = rabit_binary_code_bytes(code_dim);
        // Not `make_test_codes`: its per-row ramp is nearly parallel to the
        // all-ones vector, leaving every row sharing over 80% of its bits.
        let mut rng = SmallRng::seed_from_u64(7157);
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values((0..num_rows * code_len).map(|_| rng.random::<u8>())),
            code_len as i32,
        )
        .unwrap();
        let metadata = make_test_metadata(code_dim);
        let storage = RabitQuantizationStorage::try_from_batch(
            make_test_batch(codes),
            &metadata,
            DistanceType::L2,
            None,
        )
        .unwrap();
        let query = Arc::new(Float32Array::from_iter_values(
            (0..code_dim).map(|idx| ((idx % 17) as f32 - 8.0) / 8.0),
        )) as ArrayRef;
        let calc = storage.dist_calculator(query, 4.0);

        let mut binary_ips = Vec::new();
        let mut u16_scratch = Vec::new();
        let mut u8_scratch = Vec::new();
        let mut u32_scratch = Vec::new();
        let simd_len = calc.binary_distances_with_scratch(
            num_rows,
            code_len,
            &mut binary_ips,
            &mut u16_scratch,
            &mut u8_scratch,
            &mut u32_scratch,
        );
        assert_eq!(simd_len, num_rows, "every row should take the kernel path");

        let sums: Vec<u32> = if expect_wide {
            assert_eq!(u32_scratch.len(), num_rows, "dim {code_dim} should be wide");
            u32_scratch.clone()
        } else {
            assert_eq!(
                u16_scratch.len(),
                num_rows,
                "dim {code_dim} should stay narrow"
            );
            u16_scratch.iter().map(|sum| *sum as u32).collect()
        };

        let wide_table: Vec<u16> = u8_scratch.iter().map(|entry| *entry as u16).collect();
        let mut expected_sums = vec![0u32; num_rows];
        lance_linalg::simd::dist_table::sum_4bit_dist_table_u16_scalar(
            code_len,
            &calc.codes[..num_rows * code_len],
            &wide_table,
            &mut expected_sums,
        );
        assert_eq!(
            sums, expected_sums,
            "dim {code_dim}: quantized sums diverge"
        );

        // Or the case quietly stops exercising the overflow it was written for.
        let widest = expected_sums.iter().copied().max().unwrap_or(0);
        assert_eq!(
            widest > u16::MAX as u32,
            expect_u16_overflow,
            "dim {code_dim}: widest sum {widest} against the u16 ceiling"
        );

        // Half a step of rounding on each of `2 * code_len` terms.
        let qmin = calc
            .dist_table
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let qmax = calc
            .dist_table
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let quantization_bound = code_len as f32 * (qmax - qmin) / 255.0;
        assert!(quantization_bound > 0.0, "the test query must vary the LUT");

        for (id, binary_ip) in binary_ips.iter().enumerate() {
            let exact =
                compute_single_rq_distance(calc.codes, id, num_rows, code_len, &calc.dist_table);
            let error = (binary_ip - exact).abs();
            assert!(
                error <= quantization_bound + 1e-4 * exact.abs(),
                "row {id} at dim {code_dim}: binary ip {binary_ip} vs exact {exact}, \
                 error {error} over the {quantization_bound} quantization bound",
            );
        }
    }

    /// An `IVF_HNSW_RQ` partition of `num_rows` 64-dim rows around a nonzero
    /// centroid, staged for a graph build and a graph search.
    fn hnsw_partition(bits: u8, metric: DistanceType, rows: usize) -> RabitQuantizationStorage {
        let dim = 64;
        let residuals: Vec<f32> = (0..rows * dim)
            .map(|i| {
                (((i / dim * 7 + i % dim * 3) % 11) as f32 - 5.0) * 0.05 * (1 + i / dim % 4) as f32
            })
            .collect();
        let norms: Vec<f32> = residuals
            .chunks(dim)
            .map(|row| row.iter().map(|v| v * v).sum())
            .collect();
        let residuals =
            FixedSizeListArray::try_new_from_values(Float32Array::from(residuals), dim as i32)
                .unwrap();
        let rq = RabitQuantizer::new_with_rotation::<Float32Type>(
            bits,
            dim as i32,
            RQRotationType::Fast,
        );
        let centroid = Float32Array::from(vec![0.25; dim]);
        let centroids =
            FixedSizeListArray::try_new_from_values(centroid.clone(), dim as i32).unwrap();
        let batch = RecordBatch::try_from_iter(vec![
            ("vector", Arc::new(residuals) as ArrayRef),
            (
                PART_ID_COLUMN,
                Arc::new(UInt32Array::from(vec![0u32; rows])) as ArrayRef,
            ),
            (
                CENTROID_DIST_COLUMN,
                Arc::new(Float32Array::from(norms)) as ArrayRef,
            ),
        ])
        .unwrap();
        let row_ids = Arc::new(UInt64Array::from_iter_values(0..rows as u64)) as ArrayRef;
        let batch = RQTransformer::new(rq.clone(), metric, centroids, "vector")
            .unwrap()
            .transform(&batch)
            .unwrap()
            .try_with_column(lance_core::ROW_ID_FIELD.clone(), row_ids)
            .unwrap();
        RabitQuantizationStorage::try_from_batch(batch, &rq.metadata(None), metric, None)
            .unwrap()
            .with_centroid(&centroid)
            .unwrap()
            .for_graph_search()
    }

    fn residual_query_array(dim: usize) -> (ArrayRef, f32) {
        let values: Vec<f32> = (0..dim).map(|d| ((d % 5) as f32 - 2.0) * 0.2).collect();
        let dist_q_c = values.iter().map(|value| value * value).sum();
        (Arc::new(Float32Array::from(values)) as ArrayRef, dist_q_c)
    }

    struct AllowedRowsPreFilter {
        mask: Arc<lance_select::RowAddrMask>,
    }

    #[lance_derive::async_trait]
    impl crate::prefilter::PreFilter for AllowedRowsPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }

        fn is_empty(&self) -> bool {
            false
        }

        fn mask(&self) -> Arc<lance_select::RowAddrMask> {
            self.mask.clone()
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            self.mask.selected_indices(row_ids)
        }
    }

    /// A multi-bit search scores visited nodes with the full multi-bit
    /// estimator and a reranking search with the 1-bit walk.
    #[test]
    fn test_rq_graph_scoring_selects_search_calculator() {
        let num_rows = 32;
        let storage = hnsw_partition(5, DistanceType::L2, num_rows as usize);
        let (query, dist_q_c) = residual_query_array(storage.code_dim());
        let full = storage.dist_calculator(query.clone(), dist_q_c);
        let walk = storage.graph_dist_calculator(query.clone(), dist_q_c);
        let params = |rq_graph_scoring| HnswQueryParams {
            ef: num_rows as usize,
            lower_bound: None,
            upper_bound: None,
            dist_q_c,
            use_acorn: false,
            rq_graph_scoring,
        };
        let multi_bit = params(RqGraphScoring::MultiBit).dist_calculator(&storage, query.clone());
        let one_bit = params(RqGraphScoring::OneBitRerank).dist_calculator(&storage, query);
        for id in 0..num_rows {
            assert_eq!(multi_bit.distance(id), full.distance(id), "row {id}");
            assert_eq!(one_bit.distance(id), walk.distance(id), "row {id}");
        }
        assert!((0..num_rows).any(|id| full.distance(id) != walk.distance(id)));
    }

    #[derive(Clone, Copy)]
    enum RangeSearchPath {
        Graph,
        SparseMask,
        Acorn,
    }

    /// HNSW range bounds judge the reranked score, not the walk score, on the
    /// graph search, the sparse-mask flat scan and the ACORN search, and the
    /// full multi-bit score when the search never walks. 32 rows
    /// put a one-row mask below HNSW's 10% flat-scan threshold.
    #[rstest]
    #[case::graph_drops_reranked_out(RangeSearchPath::Graph, false)]
    #[case::graph_keeps_reranked_in(RangeSearchPath::Graph, true)]
    #[case::sparse_mask_drops_reranked_out(RangeSearchPath::SparseMask, false)]
    #[case::sparse_mask_keeps_reranked_in(RangeSearchPath::SparseMask, true)]
    #[case::acorn_drops_reranked_out(RangeSearchPath::Acorn, false)]
    #[case::acorn_keeps_reranked_in(RangeSearchPath::Acorn, true)]
    fn test_hnsw_range_bounds_apply_to_reranked_distance(
        #[case] path: RangeSearchPath,
        #[case] reranked_in_range: bool,
        #[values(1, 5)] num_bits: u8,
        #[values(RqGraphScoring::MultiBit, RqGraphScoring::OneBitRerank)]
        rq_graph_scoring: RqGraphScoring,
    ) {
        let num_rows = 32u64;
        let storage = hnsw_partition(num_bits, DistanceType::L2, num_rows as usize);
        let hnsw = HNSW::index_vectors(&storage, HnswBuildParams::default()).unwrap();
        let (query, dist_q_c) = residual_query_array(storage.code_dim());
        let walk = storage.graph_dist_calculator(query.clone(), dist_q_c);
        let full = storage.dist_calculator(query.clone(), dist_q_c);
        // The row whose walk score lies farthest from its reranked score.
        let (target, walk_dist, exact_dist) = (0..num_rows as u32)
            .map(|id| (id as u64, walk.distance(id), full.distance(id)))
            .max_by(|a, b| (a.1 - a.2).abs().total_cmp(&(b.1 - b.2).abs()))
            .unwrap();
        assert!((walk_dist - exact_dist).abs() > 1e-3);
        // A bound between the two scores, close to the walk score so that it
        // stays within the target's walk score error for any rotation.
        let bound = Some(walk_dist + (exact_dist - walk_dist) / 4.0);
        let (lower, upper) = if (exact_dist < walk_dist) != reranked_in_range {
            (bound, None)
        } else {
            (None, bound)
        };
        let allowed = |rows: Vec<u64>| -> Arc<dyn PreFilter> {
            let rows = lance_select::RowAddrTreeMap::from_iter(rows);
            let mask = Arc::new(lance_select::RowAddrMask::from_allowed(rows));
            Arc::new(AllowedRowsPreFilter { mask })
        };
        let prefilter = match path {
            RangeSearchPath::Graph => Arc::new(NoFilter) as Arc<dyn PreFilter>,
            RangeSearchPath::SparseMask => allowed(vec![target]),
            RangeSearchPath::Acorn => allowed(
                (0..num_rows)
                    .filter(|&row| row != (target + 1) % num_rows)
                    .collect(),
            ),
        };
        let params = HnswQueryParams {
            ef: num_rows as usize,
            lower_bound: lower,
            upper_bound: upper,
            dist_q_c,
            use_acorn: matches!(path, RangeSearchPath::Acorn),
            rq_graph_scoring,
        };
        let batch = hnsw
            .search(
                query,
                num_rows as usize,
                params,
                &storage,
                prefilter,
                &NoOpMetricsCollector,
            )
            .unwrap();
        let dists = batch[DIST_COL].as_primitive::<Float32Type>().values();
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
        let context =
            format!("target={target} walk={walk_dist} exact={exact_dist} {row_ids:?} {dists:?}");
        let (lower, upper) = (lower.unwrap_or(f32::MIN), upper.unwrap_or(f32::MAX));
        assert!(
            dists.iter().all(|&dist| dist >= lower && dist < upper),
            "{context}"
        );
        assert_eq!(row_ids.contains(&target), reranked_in_range, "{context}");
    }

    #[test]
    fn test_f32_ordered_u32_roundtrip_and_monotonicity() {
        let samples = [
            f32::NEG_INFINITY,
            -1e20,
            -1.0,
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            1.0,
            1e20,
            f32::INFINITY,
        ];
        let mut prev = None;
        for &v in &samples {
            let enc = f32_to_ordered_u32(v);
            let dec = ordered_u32_to_f32(enc);
            assert_eq!(dec.to_bits(), v.to_bits(), "roundtrip failed for {v}");
            if let Some(p) = prev {
                assert!(enc > p, "ordering failed for {v}");
            }
            prev = Some(enc);
        }
    }

    #[test]
    fn test_compute_single_rq_distance_matches_reference_bit_for_bit() {
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        fn reference_compute_single_rq_distance(
            codes: &[u8],
            id: usize,
            num_vectors: usize,
            num_code_bytes: usize,
            dist_table: &[f32],
        ) -> f32 {
            let remainder = num_vectors % BATCH_SIZE;
            let mut dist_table_iter = dist_table
                .as_chunks::<SEGMENT_NUM_CODES>()
                .0
                .iter()
                .tuples();

            if id < num_vectors - remainder {
                let batch_codes = &codes[id / BATCH_SIZE * BATCH_SIZE * num_code_bytes
                    ..(id / BATCH_SIZE + 1) * BATCH_SIZE * num_code_bytes];
                let id_in_batch = id % BATCH_SIZE;
                let idx = PERM0_INVERSE[id_in_batch % 16];
                let is_lower = id_in_batch < 16;

                let mut dist = 0.0f32;
                for block in batch_codes.as_chunks::<BATCH_SIZE>().0 {
                    let code_byte = if is_lower {
                        (block[idx] & 0xF) | (block[idx + 16] << 4)
                    } else {
                        (block[idx] >> 4) | (block[idx + 16] & 0xF0)
                    };
                    if let Some((current_dt, next_dt)) = dist_table_iter.next() {
                        let current_code = (code_byte & 0x0F) as usize;
                        let next_code = (code_byte >> 4) as usize;
                        dist += current_dt[current_code] + next_dt[next_code];
                    }
                }
                dist
            } else {
                let offset_id = id - (num_vectors - remainder);
                let remainder_codes = &codes[(num_vectors - remainder) * num_code_bytes..];

                let mut dist = 0.0f32;
                for &code_byte in remainder_codes.iter().skip(offset_id).step_by(remainder) {
                    if let Some((current_dt, next_dt)) = dist_table_iter.next() {
                        let current_code = (code_byte & 0x0F) as usize;
                        let next_code = (code_byte >> 4) as usize;
                        dist += current_dt[current_code] + next_dt[next_code];
                    }
                }
                dist
            }
        }

        let mut rng = SmallRng::seed_from_u64(0x5eed_1234);
        for &(num_vectors, num_code_bytes) in &[(64, 16), (77, 32), (33, 128), (19, 8)] {
            let codes: Vec<u8> = (0..num_vectors * num_code_bytes)
                .map(|_| rng.random::<u8>())
                .collect();
            let dist_table: Vec<f32> = (0..num_code_bytes * 2 * SEGMENT_NUM_CODES)
                .map(|_| rng.random_range(-3.0f32..3.0f32))
                .collect();
            for id in 0..num_vectors {
                let expected = reference_compute_single_rq_distance(
                    &codes,
                    id,
                    num_vectors,
                    num_code_bytes,
                    &dist_table,
                );
                let actual = compute_single_rq_distance(
                    &codes,
                    id,
                    num_vectors,
                    num_code_bytes,
                    &dist_table,
                );
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "mismatch for num_vectors={num_vectors} num_code_bytes={num_code_bytes} id={id}"
                );
            }
        }
    }

    /// High-dimensional (`dim > 1024`) raw-query multi-bit top-k scans must
    /// widen FastScan accumulation past `SAFE_U16_CODE_LEN` on both the direct
    /// range scan (`accumulate_topk_range_with_scratch`, Fast L1570 / Normal
    /// L1834) and the dense tiled scan (`accumulate_topk_with_scratch`, Fast
    /// `distance_all_with_scratch` / Normal L2720).
    #[rstest]
    fn test_raw_query_topk_range_and_dense_high_dim_no_u16_overflow(
        #[values(1024, 1536, 3072)] dim: usize,
        #[values(5, 8)] num_bits: u8,
        #[values(ApproxMode::Fast, ApproxMode::Normal)] approx_mode: ApproxMode,
    ) {
        let n = 2 * BATCH_SIZE + 1;
        let k = 8usize;
        let simd_len = n - (n % BATCH_SIZE);
        let code_len = rabit_binary_code_bytes(dim);
        let ex_bits = rabit_ex_bits(num_bits).unwrap();
        let ex_code_len = blocked_ex_code_bytes(dim, ex_bits);

        let query = vec![1.0f32; dim];
        let sum_q = dim as f32;
        let dist_table = build_dist_table_direct::<Float32Type>(&query);

        // Craft row bit densities so that:
        // - Row 64 (the scalar tail) has all bits set and ranks #1.
        // - Rows 0..10 have high density: safe at dim=1024 (<= 65_280), but
        //   strictly > u16::MAX at dim=1536/3072 while wrapping mod 65536 into
        //   small values (< rows 10..64). Any regression back to u16 would drop
        //   rows 0..7 out of top-k.
        // - Rows 10..64 stay strictly below u16::MAX across all dims.
        let mut raw_codes = vec![0u8; n * code_len];
        for row in 0..n {
            let ones_bytes = if row == n - 1 {
                code_len
            } else if row < 10 {
                match code_len {
                    128 => 127 - row,
                    192 => 150 - row,
                    384 => 270 - row,
                    _ => unreachable!("unexpected code_len={code_len}"),
                }
            } else {
                110usize.saturating_sub(row - 10)
            };
            let row_slice = &mut raw_codes[row * code_len..(row + 1) * code_len];
            row_slice[..ones_bytes].fill(0xff);
        }
        let codes_fsl =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(raw_codes), code_len as i32)
                .unwrap();
        let packed_codes_fsl = pack_codes(&codes_fsl);
        let packed_codes = packed_codes_fsl
            .values()
            .as_primitive::<UInt8Type>()
            .values();

        // Non-zero negative scale/ex_scale factors (realistic L2/Dot sign) and
        // deterministic non-zero ex-codes with a valid tight lower bound:
        // exact_dist == binary_dist + 2.0, lower_bound == binary_dist - 1.0.
        let scale_factors = vec![-1.0f32; n];
        let ex_scale = -1.0f32 / (1u32 << ex_bits) as f32;
        let ex_scale_factors = vec![ex_scale; n];
        let add_factors = vec![dim as f32; n];
        let error_factors = vec![1.0f32; n];
        let mut ex_codes = vec![0u8; n * ex_code_len];
        let mut ex_add_factors = Vec::with_capacity(n);
        let ex_scale_inv = 1.0f32 / (1u32 << ex_bits) as f32;
        for row in 0..n {
            let ex_val = ((row % 3) + 1) as u8;
            let ex_values = vec![ex_val; dim];
            crate::vector::bq::ex_dot::pack_blocked_row(
                &ex_values,
                ex_bits,
                &mut ex_codes[row * ex_code_len..(row + 1) * ex_code_len],
            );
            let ex_dot = (ex_val as f32) * (dim as f32);
            ex_add_factors
                .push((0.5 + 0.5 * ex_scale_inv) * (dim as f32) + ex_dot * ex_scale_inv + 2.0);
        }

        let calc = RabitDistCalculator::new(
            dim,
            num_bits,
            RabitQueryEstimator::RawQuery,
            Cow::Borrowed(&dist_table),
            Cow::Borrowed(&query),
            sum_q,
            packed_codes,
            Some(&ex_codes),
            ex_code_len,
            &add_factors,
            &scale_factors,
            Some(&error_factors),
            Some(&ex_add_factors),
            Some(&ex_scale_factors),
            None,
            0.0,
            1.0,
            approx_mode,
        );

        // Independently quantize the LUT and verify exact u32 vs wrapped u16 sums.
        let mut quantized_table = Vec::new();
        let dequant = quantize_dist_table_into(&dist_table, &mut quantized_table);
        let (range, sum_min) = match dequant {
            DistTableDequant::Affine { qmin, qmax } => {
                let num_tables = quantized_table.len() / SEGMENT_NUM_CODES;
                ((qmax - qmin) / 255.0, num_tables as f32 * qmin)
            }
            DistTableDequant::Exact => {
                panic!("expected affine LUT quantization for dim={dim}")
            }
        };
        let quantized_table_u16: Vec<u16> = quantized_table.iter().map(|&v| v as u16).collect();
        let mut exact_q_u32 = vec![0u32; simd_len];
        simd::dist_table::sum_4bit_dist_table_u16_scalar(
            code_len,
            &packed_codes[..simd_len * code_len],
            &quantized_table_u16,
            &mut exact_q_u32,
        );
        if dim > 1024 {
            assert!(
                exact_q_u32.iter().any(|&q| q < u16::MAX as u32),
                "dim={dim}: fixture must include non-overflowing rows"
            );
            assert!(
                exact_q_u32.iter().any(|&q| q > u16::MAX as u32),
                "dim={dim}: fixture must include rows exceeding u16::MAX"
            );
        } else {
            assert!(
                exact_q_u32.iter().all(|&q| q <= 65_280),
                "dim=1024 control must stay within SAFE_U16_CODE_LEN bound"
            );
        }

        let score_rows = |wrap_u16: bool| -> Vec<(u64, f32)> {
            let mut rows = (0..n)
                .map(|id| {
                    let binary_ip = if id < simd_len {
                        let q = if wrap_u16 {
                            (exact_q_u32[id] as u16) as f32
                        } else {
                            exact_q_u32[id] as f32
                        };
                        q * range + sum_min
                    } else {
                        calc.binary_ip(id, code_len)
                    };
                    let dist = match approx_mode {
                        ApproxMode::Fast => calc.raw_query_binary_distance(id, binary_ip),
                        ApproxMode::Normal => calc.raw_query_multi_bit_exact_distance(
                            id,
                            binary_ip,
                            ex_bits,
                            &ex_codes,
                            &ex_add_factors,
                            &ex_scale_factors,
                        ),
                        ApproxMode::Accurate => unreachable!(),
                    };
                    (id as u64, dist)
                })
                .collect::<Vec<_>>();
            rows.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            rows.truncate(k);
            rows.sort_by_key(|&(id, _)| id);
            rows
        };

        let expected = score_rows(false);
        if dim > 1024 {
            let wrapped_u16_topk = score_rows(true);
            let expected_ids: Vec<u64> = expected.iter().map(|&(id, _)| id).collect();
            let wrapped_ids: Vec<u64> = wrapped_u16_topk.iter().map(|&(id, _)| id).collect();
            assert_ne!(
                expected_ids, wrapped_ids,
                "dim={dim} num_bits={num_bits} mode={approx_mode:?}: u16 wrap must perturb top-k"
            );
        }

        let row_ids: Vec<u64> = (0..n as u64).collect();
        let assert_heap_matches = |label: &str, heap: BinaryHeap<OrderedNode<u64>>| {
            let mut actual = heap
                .into_iter()
                .map(|node| (node.id, node.dist.0))
                .collect::<Vec<_>>();
            actual.sort_by_key(|&(id, _)| id);
            assert_eq!(
                actual.len(),
                expected.len(),
                "{label} len mismatch (dim={dim}, num_bits={num_bits}, mode={approx_mode:?})"
            );
            for ((actual_id, actual_dist), &(expected_id, expected_dist)) in
                actual.into_iter().zip(&expected)
            {
                assert_eq!(
                    actual_id, expected_id,
                    "{label} id mismatch (dim={dim}, num_bits={num_bits}, mode={approx_mode:?})"
                );
                let tol = 1e-4 * expected_dist.abs().max(1.0);
                assert!(
                    (actual_dist - expected_dist).abs() <= tol,
                    "{label} dist mismatch at id={actual_id}: actual={actual_dist}, expected={expected_dist}"
                );
            }
        };

        // 1. Direct range scan (`accumulate_topk_range_with_scratch`: Fast L1570, Normal L1834).
        let mut range_heap = BinaryHeap::with_capacity(k);
        let mut range_u8_scratch = Vec::new();
        calc.accumulate_topk_range_with_scratch(
            0..n,
            k,
            None,
            None,
            &row_ids,
            None,
            false,
            None,
            &mut range_heap,
            &mut range_u8_scratch,
        );
        assert_heap_matches("range", range_heap);

        // 2. Dense scan (`accumulate_topk_with_scratch`: Fast `distance_all_with_scratch`, Normal L2720).
        let mut dense_heap = BinaryHeap::with_capacity(k);
        let mut dense_dists = Vec::new();
        let mut dense_u16 = Vec::new();
        let mut dense_u8 = Vec::new();
        let mut dense_u32 = Vec::new();
        calc.accumulate_topk_with_scratch(
            k,
            None,
            None,
            |id| row_ids[id as usize],
            &mut dense_heap,
            &mut dense_dists,
            &mut dense_u16,
            &mut dense_u8,
            &mut dense_u32,
        );
        assert_heap_matches("dense", dense_heap);
    }

    #[rstest]
    #[case::one_bit_normal(1, ApproxMode::Normal)]
    #[case::four_bit_fast(4, ApproxMode::Fast)]
    fn test_accumulate_topk_range_push_fast_with_mask_tombstones_and_shared_bound(
        #[case] num_bits: u8,
        #[case] approx_mode: ApproxMode,
    ) {
        const DIM: usize = 64;
        const ROWS: usize = 650; // spans multiple 256-row tiles + non-multiple-of-32 tail
        const K: usize = 8;

        let identity = Float32Array::from_iter_values(
            (0..DIM * DIM).map(|i| if i / DIM == i % DIM { 1.0 } else { 0.0 }),
        );
        let metadata = RabitQuantizationMetadata {
            rotate_mat: Some(
                FixedSizeListArray::try_new_from_values(identity, DIM as i32).unwrap(),
            ),
            rotate_mat_position: None,
            fast_rotation_signs: None,
            rotation_type: RQRotationType::Matrix,
            code_dim: DIM as u32,
            num_bits,
            packed: true,
            query_estimator: RabitQueryEstimator::RawQuery,
        };
        let metric = DistanceType::L2;
        let Quantizer::Rabit(rq) = RabitQuantizer::from_metadata(&metadata, metric).unwrap() else {
            unreachable!()
        };
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; DIM]), DIM as i32)
                .unwrap();

        let query_vec: Vec<f32> = (0..DIM)
            .map(|d| ((d * 13) % 29) as f32 / 14.0 - 1.0)
            .collect();
        let mut values = Vec::with_capacity(ROWS * DIM);
        let mut row_ids = Vec::with_capacity(ROWS);
        for r in 0..ROWS {
            // Place tombstones at rows 5 and ROWS - 2 with exact query vectors (near-zero distance)
            // so SIMD tiles (before simd_cutoff) and tail rows both encounter tombstones, and any
            // bug letting tombstones enter the heap or tighten shared_max_dist fails immediately.
            let is_tombstone = r == 5 || r == ROWS - 2;
            row_ids.push(if is_tombstone {
                RowAddress::TOMBSTONE_ROW
            } else {
                u64::from(RowAddress::new_from_parts((r % 32) as u32, (r / 32) as u32))
            });
            for (d, &qv) in query_vec.iter().enumerate() {
                if is_tombstone {
                    values.push(qv);
                } else {
                    values.push(((r * 37 + d * 17) % 101) as f32 / 50.0 - 1.0);
                }
            }
        }
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                .unwrap();
        let batch = RecordBatch::try_from_iter([
            ("vector", Arc::new(vectors) as ArrayRef),
            (
                PART_ID_COLUMN,
                Arc::new(UInt32Array::from(vec![0; ROWS])) as ArrayRef,
            ),
            (
                CENTROID_DIST_COLUMN,
                Arc::new(Float32Array::from(vec![0.5; ROWS])) as ArrayRef,
            ),
            (
                ROW_ID_FIELD.name().as_str(),
                Arc::new(UInt64Array::from(row_ids.clone())) as ArrayRef,
            ),
        ])
        .unwrap();
        let batch = RQTransformer::new(rq, metric, centroids, "vector")
            .unwrap()
            .transform(&batch)
            .unwrap();
        let storage =
            RabitQuantizationStorage::try_from_batch(batch, &metadata, metric, None).unwrap();
        let query = Arc::new(Float32Array::from(query_vec)) as ArrayRef;
        let raw_ctx = metadata.prepare_raw_query_context(query.as_ref()).unwrap();
        let mut query_f32 = Vec::new();
        let calc = storage
            .dist_calculator_with_scratch(
                query.clone(),
                0.5,
                None,
                &mut query_f32,
                DistanceCalculatorOptions { approx_mode },
            )
            .with_raw_query_context(Some(&raw_ctx));

        let mut u8_scratch = Vec::new();
        // Collect every live row's exact (row_id, dist) from the unmasked tombstone-aware path
        // so reference distances match the same SIMD/tail scoring kernel bit-for-bit.
        let mut all_live_heap = BinaryHeap::new();
        calc.accumulate_topk_range_with_scratch(
            0..ROWS,
            ROWS,
            None,
            None,
            &row_ids,
            None,
            true,
            None,
            &mut all_live_heap,
            &mut u8_scratch,
        );
        assert_eq!(all_live_heap.len(), ROWS - 2);
        let all_live: Vec<(u64, u32)> = all_live_heap
            .into_iter()
            .map(|n| (n.id, n.dist.0.to_bits()))
            .collect();
        let sort_hits = |hits: &mut Vec<(u64, u32)>| {
            hits.sort_by(|a, b| {
                f32::from_bits(a.1)
                    .total_cmp(&f32::from_bits(b.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
        };

        // 1. k == 0 early return must leave heap and shared bound untouched.
        let shared_k0 = AtomicU32::new(f32_to_ordered_u32(f32::INFINITY));
        let mut heap_k0 = BinaryHeap::new();
        calc.accumulate_topk_range_with_scratch(
            0..ROWS,
            0,
            None,
            None,
            &row_ids,
            None,
            true,
            Some(&shared_k0),
            &mut heap_k0,
            &mut u8_scratch,
        );
        assert!(heap_k0.is_empty());
        assert_eq!(
            shared_k0.load(Ordering::Relaxed),
            f32_to_ordered_u32(f32::INFINITY)
        );

        // 2. Compare against exact reference across 0%, 5%, and 50% selectivities + range bounds.
        let masks: Vec<(&str, RowAddrMask)> = vec![
            ("empty", RowAddrMask::from_allowed(RowAddrTreeMap::new())),
            (
                "5pct",
                RowAddrMask::from_allowed(
                    row_ids
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &rid)| {
                            (rid != RowAddress::TOMBSTONE_ROW && i % 20 == 1).then_some(rid)
                        })
                        .collect(),
                ),
            ),
            (
                "50pct",
                RowAddrMask::from_allowed(
                    row_ids
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &rid)| {
                            (rid != RowAddress::TOMBSTONE_ROW && i % 2 == 1).then_some(rid)
                        })
                        .collect(),
                ),
            ),
        ];

        for (label, mask) in &masks {
            let mut valid_all: Vec<(u64, u32)> = all_live
                .iter()
                .copied()
                .filter(|&(rid, _)| mask.selected(rid))
                .collect();
            sort_hits(&mut valid_all);

            let range_bounds = if valid_all.len() > 4 {
                let lo = f32::from_bits(valid_all[1].1);
                let hi = f32::from_bits(valid_all[valid_all.len().min(K + 3) - 1].1);
                (Some(lo), Some(hi))
            } else {
                (None, None)
            };

            for (lower_bound, upper_bound) in [(None, None), range_bounds] {
                let shared = AtomicU32::new(f32_to_ordered_u32(f32::INFINITY));
                let mut heap = BinaryHeap::new();
                calc.accumulate_topk_range_with_scratch(
                    0..ROWS,
                    K,
                    lower_bound,
                    upper_bound,
                    &row_ids,
                    Some(mask),
                    true,
                    Some(&shared),
                    &mut heap,
                    &mut u8_scratch,
                );

                let mut expected: Vec<(u64, u32)> = valid_all
                    .iter()
                    .copied()
                    .filter(|&(_, bits)| {
                        let d = f32::from_bits(bits);
                        lower_bound.is_none_or(|lo| d >= lo) && upper_bound.is_none_or(|hi| d < hi)
                    })
                    .collect();
                expected.truncate(K);

                let mut actual: Vec<(u64, u32)> = heap
                    .into_iter()
                    .map(|n| (n.id, n.dist.0.to_bits()))
                    .collect();
                sort_hits(&mut actual);
                assert_eq!(
                    actual, expected,
                    "mismatch for {label} bounds=({lower_bound:?}, {upper_bound:?})"
                );

                // Empty mask must never let tombstones or masked-out rows tighten shared_max_dist.
                if expected.len() < K {
                    assert_eq!(
                        shared.load(Ordering::Relaxed),
                        f32_to_ordered_u32(f32::INFINITY),
                        "partial heap must not publish shared_max_dist for {label}"
                    );
                } else {
                    assert_eq!(
                        ordered_u32_to_f32(shared.load(Ordering::Relaxed)).to_bits(),
                        expected[K - 1].1,
                        "shared_max_dist must equal k-th valid distance for {label}"
                    );
                }
            }
        }

        // 3. Tight shared_max_dist bound prunes dist > sb while preserving dist == sb ties.
        let mask_50 = &masks[2].1;
        let mut valid_50: Vec<(u64, u32)> = all_live
            .iter()
            .copied()
            .filter(|&(rid, _)| mask_50.selected(rid))
            .collect();
        sort_hits(&mut valid_50);
        let tight_sb = f32::from_bits(valid_50[3].1);
        let shared_tight = AtomicU32::new(f32_to_ordered_u32(tight_sb));
        let mut heap_tight = BinaryHeap::new();
        calc.accumulate_topk_range_with_scratch(
            0..ROWS,
            K,
            None,
            None,
            &row_ids,
            Some(mask_50),
            true,
            Some(&shared_tight),
            &mut heap_tight,
            &mut u8_scratch,
        );
        let expected_le_sb: Vec<(u64, u32)> = valid_50
            .iter()
            .copied()
            .filter(|&(_, bits)| f32::from_bits(bits).total_cmp(&tight_sb).is_le())
            .take(K)
            .collect();
        let mut actual_tight: Vec<(u64, u32)> = heap_tight
            .into_iter()
            .map(|n| (n.id, n.dist.0.to_bits()))
            .collect();
        sort_hits(&mut actual_tight);
        assert_eq!(actual_tight, expected_le_sb);
        // Must not have overwritten tighter bound with anything looser.
        assert!(ordered_u32_to_f32(shared_tight.load(Ordering::Relaxed)) <= tight_sb);
    }
}
