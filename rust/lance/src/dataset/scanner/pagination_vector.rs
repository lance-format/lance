// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Stateless two-epoch progressive distance-frontier execution for continuous
//! vector search pagination (`CursorState::VectorFrontier`).
//!
//! Design invariants:
//! - Global centroid axis built from per-segment `maximum_nprobes` eligible prefixes
//!   ordered by `(f32_to_total_order_u32(centroid_dist), segment_ordinal, partition_id)`.
//! - Deterministic `frontier_v1` checkpoint expansion decoupled from
//!   `AutoProbePolicy::from_env` and pinned into `query_fp`.
//! - Streaming `O(step_need)` global merge heap with `MAX_IN_FLIGHT_PARTITIONS <= 8`
//!   bounded concurrency (each prepared partition is dropped immediately after updating
//!   the heap).
//! - Page-size-independent `Banded Exact Rescore` (`W_band in [512, 1024]`) for
//!   quantized indices (`IVF_RQ` / `IVF_PQ` / `IVF_SQ`) with `refine_factor`, plus
//!   complete stateless band recovery (`band_start_emitted`) and cross-band
//!   `max_page_bytes` enforcement.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float16Array, Float32Array, Float64Array, RecordBatch,
};
use arrow_schema::{DataType, SchemaRef};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use lance_core::{
    Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, ROW_OFFSET,
    Result,
};
use lance_datafusion::exec::{LanceExecutionOptions, execute_plan_with_context};
use lance_index::IndexType;
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::prefilter::PreFilter;
use lance_index::vector::canonical::{
    array_to_f32_vec, array_to_f64_vec, canonical_distance_f32_x8_no_fma,
    canonical_norm_sq_f32_x8_no_fma, canonical_norm_sq_f64_x8_no_fma, canonical_score_fsl_row,
    canonical_score_fsl_row_f64, f32_to_total_order_u32, fsl_row_to_f32_buf,
    total_order_u32_to_f32,
};
use lance_index::vector::{DIST_COL, Query, VectorIndex};
use lance_linalg::distance::MetricType;
use lance_select::{MaskDomain, RowAddrMask};
use lance_table::format::{Fragment, IndexMetadata};
use lance_table_runtime::rowids::resolve::{RowIdLookup, resolve_take_row_ids};
use roaring::RoaringBitmap;

use crate::dataset::SnapshotIdentity;
use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::details::rq_ignores_lower_bound;
use crate::index::vector::utils::{
    default_distance_type_for, get_vector_type, has_zero_norm, validate_distance_type_for,
};
use crate::index::visibility::IndexVisibility;
use crate::io::exec::utils::{IndexMetrics, source_mask_in_domain};
use crate::io::exec::{
    AddRowOffsetExec, FilterPlan as ExprFilterPlan, LanceFilterExec, Planner, RowAddrMaskFilterExec,
};

use super::Scanner;
use super::metadata::{CountSource, MetadataExecutionError, QueryResult};
use super::pagination::{
    CursorState, MAX_VECTOR_EXHAUSTED_BITSET_BYTES, PageRequest, PageTokenV1, PaginationError,
    VECTOR_COMPUTE_PROFILE_CANONICAL_F32_X8_NO_FMA, VECTOR_FRONTIER_POLICY_VERSION,
    VectorFrontierCursor, VectorPaginationMode, base64url_decode, base64url_encode,
    encode_page_token,
};
use super::pagination_exec::{encode_len_bytes, pagination_err};
use super::source::ScanOptions;

/// Strict partition I/O concurrency bound to cap in-flight partition memory.
const MAX_IN_FLIGHT_PARTITIONS: usize = 8;

/// Base band width multiplier for `Banded Exact Rescore`.
const BASE_BAND_UNIT: u32 = 64;

/// Minimum band width floor for `Banded Exact Rescore` (`r >= 1` on quantized indices).
const MIN_BAND_ROWS: u32 = 512;

/// Maximum band width ceiling for `Banded Exact Rescore` (independent of `page_size`).
const MAX_BAND_ROWS: u32 = 1024;

/// First non-zero logical-rank expansion checkpoint (`CHECKPOINTS = [0, 256, 512, 1024, ...]`).
const FIRST_EXPANSION_CHECKPOINT: u64 = 256;

/// Packed bitset tracking exhausted partitions within
/// `[active_start .. min(active_end, active_start + 4096))`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ExhaustedBitset {
    bytes: Vec<u8>,
}

impl ExhaustedBitset {
    fn from_b64(encoded: &str) -> std::result::Result<Self, MetadataExecutionError> {
        let bytes = base64url_decode(encoded).map_err(pagination_err)?;
        if bytes.len() > MAX_VECTOR_EXHAUSTED_BITSET_BYTES {
            return Err(pagination_err(PaginationError::InvalidPageToken {
                message: format!(
                    "vector_frontier exhausted_b64 decoded length ({}) exceeds cap ({MAX_VECTOR_EXHAUSTED_BITSET_BYTES})",
                    bytes.len()
                ),
            }));
        }
        Ok(Self { bytes })
    }

    fn to_b64(&self) -> String {
        let mut trimmed_len = self.bytes.len();
        while trimmed_len > 0 && self.bytes[trimmed_len - 1] == 0 {
            trimmed_len -= 1;
        }
        base64url_encode(&self.bytes[..trimmed_len])
    }

    fn clear(&mut self) {
        self.bytes.clear();
    }

    fn is_exhausted(&self, rel_idx: usize) -> bool {
        let byte_idx = rel_idx / 8;
        let bit_idx = rel_idx % 8;
        self.bytes
            .get(byte_idx)
            .is_some_and(|b| (b & (1u8 << bit_idx)) != 0)
    }

    fn mark_exhausted(&mut self, rel_idx: usize) {
        let byte_idx = rel_idx / 8;
        if byte_idx >= MAX_VECTOR_EXHAUSTED_BITSET_BYTES {
            // Optimization bitset is hard-capped at 4,096 bits; partitions beyond
            // that window simply remain unmarked (conservative & always safe).
            return;
        }
        if byte_idx >= self.bytes.len() {
            self.bytes.resize(byte_idx + 1, 0);
        }
        self.bytes[byte_idx] |= 1u8 << (rel_idx % 8);
    }

    fn shift_left(&mut self, shift: usize) {
        if shift == 0 || self.bytes.is_empty() {
            return;
        }
        let max_bits = self.bytes.len() * 8;
        if shift >= max_bits {
            self.bytes.clear();
            return;
        }
        let mut shifted = Self::default();
        for old_bit in shift..max_bits {
            if self.is_exhausted(old_bit) {
                shifted.mark_exhausted(old_bit - shift);
            }
        }
        *self = shifted;
    }
}

/// One scored candidate row ordered by ascending `(score_key, row_id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScoredRow {
    score_key: u32,
    row_id: u64,
}

impl ScoredRow {
    #[inline]
    fn key(self) -> (u32, u64) {
        (self.score_key, self.row_id)
    }

    #[inline]
    fn distance(self) -> f32 {
        total_order_u32_to_f32(self.score_key)
    }
}

impl Ord for ScoredRow {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score_key
            .cmp(&other.score_key)
            .then_with(|| self.row_id.cmp(&other.row_id))
    }
}

impl PartialOrd for ScoredRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Resolve a top-level or nested struct vector column (e.g. `"data.embedding"`)
/// from `batch`, propagating any parent struct null mask onto the returned
/// [`FixedSizeListArray`] (matching `index::vector::builder::input::raw_vector_batch`).
fn extract_vector_fsl_column(batch: &RecordBatch, column: &str) -> Result<ArrayRef> {
    let schema = batch.schema();
    let array = if let Some((idx, _)) = schema.column_with_name(column) {
        batch.column(idx).clone()
    } else {
        let path = lance_core::datatypes::parse_field_path(column)?;
        let (root, nested) = path
            .split_first()
            .ok_or_else(|| Error::invalid_input("empty vector field path"))?;
        let (idx, _) = schema
            .column_with_name(root)
            .ok_or_else(|| Error::internal(format!("missing vector column '{column}'")))?;
        let mut current = batch.column(idx).clone();
        let mut validity: Option<arrow_buffer::NullBuffer> = None;
        for name in nested {
            let parent = current.as_struct_opt().ok_or_else(|| {
                Error::internal(format!("non-struct parent for vector column '{column}'"))
            })?;
            validity = arrow_buffer::NullBuffer::union(validity.as_ref(), parent.nulls());
            let field_idx = parent
                .fields()
                .iter()
                .position(|f| f.name() == name)
                .ok_or_else(|| {
                    Error::internal(format!("missing vector field '{name}' in '{column}'"))
                })?;
            current = parent.column(field_idx).clone();
        }
        if validity.is_some() {
            let nulls = arrow_buffer::NullBuffer::union(validity.as_ref(), current.nulls());
            current =
                arrow_array::make_array(current.to_data().into_builder().nulls(nulls).build()?);
        }
        current
    };
    if array
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .is_none()
    {
        return Err(Error::internal(format!(
            "vector column '{column}' is not FixedSizeListArray"
        )));
    }
    Ok(array)
}

/// Push `candidate` into a bounded max-heap keeping the smallest `limit` rows
/// in strict deterministic total order `(score_key ASC, row_id ASC)`.
#[inline]
fn push_bounded_topk(heap: &mut BinaryHeap<ScoredRow>, candidate: ScoredRow, limit: usize) {
    if limit == 0 {
        return;
    }
    if heap.len() < limit {
        heap.push(candidate);
    } else if let Some(&worst) = heap.peek()
        && candidate < worst
    {
        heap.pop();
        heap.push(candidate);
    }
}

#[derive(Clone)]
struct ResolvedSegment {
    metadata: IndexMetadata,
    index: Arc<dyn VectorIndex>,
    index_type: IndexType,
    /// Per-segment distance multiplier aligning quantized Cosine L2 scores (`0.5`)
    /// with exact Cosine distance (`1.0` for `IVF_FLAT` and non-Cosine metrics).
    score_scale: f32,
}

#[derive(Clone, Copy, Debug)]
struct GlobalPartition {
    seg_ord: usize,
    part_id: u32,
    centroid_dist: f32,
    centroid_dist_key: u32,
}

/// Fully resolved deterministic plan for a paginated `VectorFrontier` query.
pub(super) struct ResolvedVectorFrontier {
    query: Query,
    /// Query forwarded to IVF index partitions (L2-normalized for `MetricType::Cosine`).
    index_query: Query,
    query_f32: Vec<f32>,
    query_f64: Vec<f64>,
    metric: MetricType,
    mode: VectorPaginationMode,
    band_width: Option<u32>,
    segments: Vec<ResolvedSegment>,
    explicit_index_segments: bool,
    global_partitions: Vec<GlobalPartition>,
    /// Number of leading entries in `global_partitions` reserved for the per-segment
    /// `minimum_nprobes` floor (`sum_s min(minimum_nprobes, eligible_in_segment)`).
    min_floor_total: u32,
    fallback_fragments: Vec<Fragment>,
    stale_rows: IndexVisibility,
    has_flat_branch: bool,
    ann_score_scale: f32,
    native_distance_scale: f32,
}

impl ResolvedVectorFrontier {
    pub(super) fn encode_canonical_fingerprint(&self) -> Vec<u8> {
        let mut out = Vec::new();
        encode_len_bytes(&mut out, VECTOR_FRONTIER_POLICY_VERSION.as_bytes());
        out.push(VECTOR_COMPUTE_PROFILE_CANONICAL_F32_X8_NO_FMA);
        out.push(self.mode.as_wire_u8());
        encode_len_bytes(&mut out, self.query.column.as_bytes());
        encode_len_bytes(
            &mut out,
            format!("{:?}", self.query.key.data_type()).as_bytes(),
        );
        // Hash exact raw query bytes before f32 conversion so distinct Float64 queries
        // that round to identical Float32 values never share a fingerprint.
        match self.query.key.data_type() {
            DataType::Float16 => {
                let arr = self
                    .query
                    .key
                    .as_any()
                    .downcast_ref::<Float16Array>()
                    .expect("validated Float16 query key");
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for i in 0..arr.len() {
                    out.extend_from_slice(&arr.value(i).to_bits().to_le_bytes());
                }
            }
            DataType::Float32 => {
                let arr = self
                    .query
                    .key
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .expect("validated Float32 query key");
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for i in 0..arr.len() {
                    out.extend_from_slice(&arr.value(i).to_bits().to_le_bytes());
                }
            }
            DataType::Float64 => {
                let arr = self
                    .query
                    .key
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("validated Float64 query key");
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for i in 0..arr.len() {
                    out.extend_from_slice(&arr.value(i).to_bits().to_le_bytes());
                }
            }
            _ => {
                out.extend_from_slice(&(self.query_f32.len() as u64).to_le_bytes());
                for &v in &self.query_f32 {
                    out.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
        }
        encode_len_bytes(&mut out, format!("{:?}", self.metric).as_bytes());
        out.push(match self.query.approx_mode {
            lance_index::vector::ApproxMode::Fast => 1,
            lance_index::vector::ApproxMode::Normal => 2,
            lance_index::vector::ApproxMode::Accurate => 3,
        });
        encode_len_bytes(
            &mut out,
            format!("{:?}", self.query.rq_graph_scoring).as_bytes(),
        );
        match self.query.lower_bound {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            None => out.push(0),
        }
        match self.query.upper_bound {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            None => out.push(0),
        }
        match self.query.refine_factor {
            Some(r) => {
                out.push(1);
                out.extend_from_slice(&r.to_le_bytes());
            }
            None => out.push(0),
        }
        match self.band_width {
            Some(w) => {
                out.push(1);
                out.extend_from_slice(&w.to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(u8::from(self.query.use_index));
        out.extend_from_slice(&(self.query.minimum_nprobes as u64).to_le_bytes());
        match self.query.maximum_nprobes {
            Some(m) => {
                out.push(1);
                out.extend_from_slice(&(m as u64).to_le_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&self.query.search_effort.to_bits().to_le_bytes());
        out.extend_from_slice(&FIRST_EXPANSION_CHECKPOINT.to_le_bytes());
        out.extend_from_slice(&self.ann_score_scale.to_bits().to_le_bytes());
        out.extend_from_slice(&self.native_distance_scale.to_bits().to_le_bytes());
        out.extend_from_slice(&(self.segments.len() as u64).to_le_bytes());
        for seg in &self.segments {
            out.extend_from_slice(seg.metadata.uuid.as_bytes());
        }
        out.push(u8::from(self.explicit_index_segments));
        out.push(u8::from(self.has_flat_branch));
        let mut fallback_ids: Vec<u64> = self.fallback_fragments.iter().map(|f| f.id).collect();
        fallback_ids.sort_unstable();
        out.extend_from_slice(&(fallback_ids.len() as u64).to_le_bytes());
        for fid in fallback_ids {
            out.extend_from_slice(&fid.to_le_bytes());
        }
        out.push(u8::from(!self.stale_rows.is_empty()));
        out
    }

    /// A zero vector has no cosine distance to any row, so every page is empty.
    pub(super) fn is_cosine_zero_query(&self) -> bool {
        self.metric == MetricType::Cosine && has_zero_norm(self.query.key.as_ref())
    }

    fn n_eligible(&self) -> u32 {
        self.global_partitions.len() as u32
    }

    fn target_probes_at_checkpoint(&self, checkpoint: u64) -> u32 {
        let n_eligible = self.n_eligible();
        if n_eligible == 0 {
            return 0;
        }
        let num_segments = self.segments.len().max(1) as u64;
        // Fixed `nprobes` (minimum_nprobes == maximum_nprobes) or maximum `search_effort`
        // (`>= 1.0`, per `Scanner::maximum_nprobes` public contract): probe all per-segment
        // eligible partitions immediately from checkpoint 0.
        if self.query.maximum_nprobes == Some(self.query.minimum_nprobes)
            || self.query.search_effort >= 1.0
        {
            return n_eligible;
        }
        // Measured `F-conservative` ladder per segment (Steward-approved baseline,
        // decoupled from ambient `AutoProbePolicy::from_env`).
        let base_per_seg: u64 = match checkpoint {
            0..=256 => 20,
            257..=512 => 24,
            513..=1024 => 32,
            1025..=2048 => 40,
            2049..=4096 => 56,
            4097..=8192 => 80,
            8193..=16384 => 112,
            cp => 112u64.saturating_mul(cp / 16384),
        };
        let effort_millis =
            ((0.5_f64 + self.query.search_effort.clamp(0.0, 1.0)) * 1000.0).round() as u64;
        let scaled_per_seg = (base_per_seg.saturating_mul(effort_millis) / 1000).max(1);
        let floor_total = self.min_floor_total as u64;
        let target = scaled_per_seg.saturating_mul(num_segments).max(floor_total);
        u32::try_from(target).unwrap_or(u32::MAX).min(n_eligible)
    }

    fn expand_on_underfill(&self, current_active_end: u32) -> u32 {
        let n_eligible = self.n_eligible();
        if current_active_end >= n_eligible {
            return n_eligible;
        }
        let num_segments = self.segments.len().max(1) as u64;
        let min_step = (self.query.minimum_nprobes.max(20) as u64).saturating_mul(num_segments);
        let step = min_step.max((current_active_end / 2) as u64).max(1);
        let next = (current_active_end as u64).saturating_add(step);
        u32::try_from(next).unwrap_or(u32::MAX).min(n_eligible)
    }
}

#[inline]
fn is_checkpoint(emitted: u64) -> bool {
    emitted == 0 || (emitted >= FIRST_EXPANSION_CHECKPOINT && emitted.is_power_of_two())
}

#[inline]
fn next_checkpoint(emitted: u64) -> u64 {
    if emitted < FIRST_EXPANSION_CHECKPOINT {
        FIRST_EXPANSION_CHECKPOINT
    } else {
        emitted
            .checked_add(1)
            .and_then(u64::checked_next_power_of_two)
            .unwrap_or(u64::MAX)
    }
}

/// Mutable internal state of the two-epoch `VectorFrontier` state machine.
#[derive(Clone, Debug)]
struct FrontierState {
    mode: VectorPaginationMode,
    active_start: u32,
    active_end: u32,
    /// `None` before any row has been emitted (allows negative distances on Page 1).
    main_key: Option<(u32, u64)>,
    /// `Some((catchup_start, catchup_cursor))` while draining newly admitted Epoch `B`.
    catchup: Option<(u32, Option<(u32, u64)>)>,
    flat_exhausted: bool,
    exhausted: ExhaustedBitset,
    frontier_emitted: u64,
}

impl FrontierState {
    fn initial(mode: VectorPaginationMode, has_flat_branch: bool) -> Self {
        Self {
            mode,
            active_start: 0,
            active_end: 0,
            main_key: None,
            catchup: None,
            flat_exhausted: !has_flat_branch,
            exhausted: ExhaustedBitset::default(),
            frontier_emitted: 0,
        }
    }

    fn from_cursor(
        cursor: &VectorFrontierCursor,
    ) -> std::result::Result<Self, MetadataExecutionError> {
        let mode = VectorPaginationMode::from_wire_u8(cursor.mode).ok_or_else(|| {
            pagination_err(PaginationError::InvalidPageToken {
                message: format!("unsupported vector_frontier mode {}", cursor.mode),
            })
        })?;
        let frontier_emitted = cursor.frontier_emitted;
        let main_key = if frontier_emitted == 0 {
            None
        } else {
            Some((cursor.main_score_key, cursor.main_row_id))
        };
        let catchup = cursor.catchup_start.map(|cs| {
            let ck = cursor.catchup_score_key.zip(cursor.catchup_row_id);
            (cs, ck)
        });
        Ok(Self {
            mode,
            active_start: cursor.active_start,
            active_end: cursor.active_end,
            main_key,
            catchup,
            flat_exhausted: cursor.flat_exhausted,
            exhausted: ExhaustedBitset::from_b64(&cursor.exhausted_b64)?,
            frontier_emitted,
        })
    }

    fn to_cursor(&self, band_state: Option<(u64, u32, u32, u64)>) -> VectorFrontierCursor {
        let (main_score_key, main_row_id) = self.main_key.unwrap_or((0, 0));
        let (catchup_start, catchup_score_key, catchup_row_id) = match self.catchup {
            Some((cs, Some((ck, cr)))) => (Some(cs), Some(ck), Some(cr)),
            Some((cs, None)) => (Some(cs), None, None),
            None => (None, None, None),
        };
        let (band_start_emitted, band_size, band_last_exact_key, band_last_exact_row_id) =
            match band_state {
                Some((bse, bs, bk, br)) => (Some(bse), Some(bs), Some(bk), Some(br)),
                None => (None, None, None, None),
            };
        VectorFrontierCursor {
            compute_profile: VECTOR_COMPUTE_PROFILE_CANONICAL_F32_X8_NO_FMA,
            mode: self.mode.as_wire_u8(),
            active_start: self.active_start,
            active_end: self.active_end,
            main_score_key,
            main_row_id,
            catchup_start,
            catchup_score_key,
            catchup_row_id,
            flat_exhausted: self.flat_exhausted,
            frontier_emitted: self.frontier_emitted,
            band_start_emitted,
            band_size,
            band_last_exact_key,
            band_last_exact_row_id,
            exhausted_b64: self.exhausted.to_b64(),
            prefetch_chunk_id: None,
            prefetch_offset: None,
        }
    }

    fn advance_active_start_while_exhausted(&mut self) {
        let limit = match self.catchup {
            Some((cs, _)) => cs,
            None => self.active_end,
        };
        let mut shift = 0usize;
        while self.active_start + (shift as u32) < limit && self.exhausted.is_exhausted(shift) {
            shift += 1;
        }
        if shift > 0 {
            self.active_start += shift as u32;
            self.exhausted.shift_left(shift);
        }
    }

    fn is_proven_eof(&self, n_eligible: u32) -> bool {
        self.active_start >= n_eligible && self.flat_exhausted && self.catchup.is_none()
    }
}

/// Execution context for scanning partitions & flat fallback branch during one page.
struct FrontierScanContext<'a> {
    scanner: &'a Scanner,
    base_scanner: &'a Scanner,
    resolved: &'a ResolvedVectorFrontier,
    filter_plan: &'a ExprFilterPlan,
    segment_prefilters: Vec<Arc<dyn PreFilter>>,
    index_metrics: Arc<dyn MetricsCollector>,
    options: LanceExecutionOptions,
    context: Arc<TaskContext>,
    apply_distance_bounds: bool,
    /// The caller's lower bound, unless [`rq_ignores_lower_bound`].
    lower_bound: Option<f32>,
}

impl<'a> FrontierScanContext<'a> {
    fn passes_distance_bounds(&self, dist: f32) -> bool {
        if !dist.is_finite() {
            return false;
        }
        if !self.apply_distance_bounds {
            return true;
        }
        if let Some(lb) = self.lower_bound
            && dist < lb
        {
            return false;
        }
        if let Some(ub) = self.resolved.query.upper_bound
            && dist >= ub
        {
            return false;
        }
        true
    }

    /// Stream partitions in `part_range` with bounded concurrency `<= 8` directly
    /// into a single `O(limit)` deterministic global merge heap, dropping each
    /// prepared partition immediately after folding its rows.
    #[allow(clippy::too_many_arguments)]
    async fn scan_range_streaming(
        &self,
        part_range: Range<u32>,
        after: Option<(u32, u64)>,
        limit: usize,
        include_flat: bool,
        state_active_start: u32,
        exhausted: &mut ExhaustedBitset,
        flat_exhausted: &mut bool,
    ) -> Result<Vec<ScoredRow>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut heap: BinaryHeap<ScoredRow> = BinaryHeap::with_capacity(limit.min(1024));

        // 1. Collect non-exhausted partitions in `part_range`.
        let mut active_g: Vec<u32> = Vec::new();
        for g in part_range {
            let rel = (g - state_active_start) as usize;
            if !exhausted.is_exhausted(rel) {
                active_g.push(g);
            }
        }

        // 2. Bounded-concurrency partition stream (`MAX_IN_FLIGHT_PARTITIONS <= 8`),
        //    integrating partition loads with session `ReadMemoryBudget` via `index_metrics`.
        let index_query = &self.resolved.index_query;
        let mut part_stream = stream::iter(active_g.into_iter().map(|g| {
            let gp = self.resolved.global_partitions[g as usize];
            let seg = self.resolved.segments[gp.seg_ord].clone();
            let pre_filter = self.segment_prefilters[gp.seg_ord].clone();
            let metrics = self.index_metrics.clone();
            let mut part_query = index_query.clone();
            part_query.dist_q_c = gp.centroid_dist;
            let seg_score_scale = seg.score_scale;
            async move {
                let (prepared_res, holder) =
                    crate::index::vector::ivf::search_memory::with_partition_holder(
                        seg.index.prepare_partition_rows(
                            gp.part_id as usize,
                            &[part_query],
                            pre_filter,
                            metrics.as_ref(),
                        ),
                    )
                    .await;
                let prepared = prepared_res?;
                let scored = tokio::task::spawn_blocking(move || {
                    let _holder = holder;
                    seg.index
                        .score_prepared_partition_rows_canonical(prepared, metrics.as_ref())
                })
                .await
                .map_err(|e| Error::internal(format!("partition scoring task failed: {e}")))??;
                Ok::<(u32, f32, lance_index::vector::PartitionRowDistances), Error>((
                    g,
                    seg_score_scale,
                    scored,
                ))
            }
        }))
        .buffer_unordered(MAX_IN_FLIGHT_PARTITIONS);

        while let Some(item) = part_stream.next().await {
            let (g, seg_score_scale, scored) = item?;
            let mut had_any_after = false;
            if let Some(dists) = scored.distances.first() {
                for (&row_id, &raw_dist) in scored.row_ids.iter().zip(dists.iter()) {
                    let dist = if seg_score_scale == 1.0 {
                        raw_dist
                    } else {
                        raw_dist * seg_score_scale
                    };
                    if !self.passes_distance_bounds(dist) {
                        continue;
                    }
                    let score_key = f32_to_total_order_u32(dist);
                    if after.is_some_and(|a| (score_key, row_id) <= a) {
                        continue;
                    }
                    had_any_after = true;
                    push_bounded_topk(&mut heap, ScoredRow { score_key, row_id }, limit);
                }
            }
            // `scored` drops here immediately!
            if !had_any_after {
                exhausted.mark_exhausted((g - state_active_start) as usize);
            }
        }

        // 3. Stream unindexed fallback + overlay-stale flat branch `F` (when live).
        if include_flat && !*flat_exhausted {
            let had_any_flat = self
                .scan_flat_branch_into_heap(after, limit, &mut heap)
                .await?;
            if !had_any_flat {
                *flat_exhausted = true;
            }
        }

        Ok(heap.into_sorted_vec())
    }

    async fn scan_flat_branch_into_heap(
        &self,
        after: Option<(u32, u64)>,
        limit: usize,
        heap: &mut BinaryHeap<ScoredRow>,
    ) -> Result<bool> {
        let mut had_any = false;
        let query_col = &self.resolved.query.column;

        // 3a. Unindexed / fallback fragments (already resolved for explicit segment scope
        //     and fragment restrictions in `resolve_vector_frontier`).
        if !self.resolved.fallback_fragments.is_empty() {
            let plan = self
                .build_flat_vector_scan_plan(
                    Arc::new(self.resolved.fallback_fragments.clone()),
                    None,
                )
                .await?;
            if self
                .score_plan_into_heap(plan, query_col, after, limit, heap)
                .await?
            {
                had_any = true;
            }
        }

        // 3b. Overlay-stale rows inside indexed segments (re-scored from current data).
        if !self.resolved.stale_rows.is_empty() {
            let physical_map = self.resolved.stale_rows.physical_rows();
            let stale_frags: Vec<Fragment> = self
                .scanner
                .dataset
                .fragments()
                .iter()
                .filter(|f| physical_map.contains_key(&(f.id as u32)))
                .cloned()
                .collect();
            if !stale_frags.is_empty() {
                let allow_mask =
                    RowAddrMask::from_allowed(self.resolved.stale_rows.physical_selection());
                let plan = self
                    .build_flat_vector_scan_plan(Arc::new(stale_frags), Some(Arc::new(allow_mask)))
                    .await?;
                if self
                    .score_plan_into_heap(plan, query_col, after, limit, heap)
                    .await?
                {
                    had_any = true;
                }
            }
        }

        Ok(had_any)
    }

    async fn build_flat_vector_scan_plan(
        &self,
        fragments: Arc<Vec<Fragment>>,
        allow_mask: Option<Arc<RowAddrMask>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let query_col = &self.resolved.query.column;
        let mut columns = vec![query_col.clone()];
        let mut need_row_addr = allow_mask.is_some();
        let mut need_row_offset = false;
        let mut need_last_updated = false;
        let mut need_created_at = false;
        if let Some(expr) = &self.filter_plan.full_expr {
            for col_name in Planner::column_names_in_expr(expr) {
                match col_name.as_str() {
                    ROW_ID => {}
                    ROW_ADDR => need_row_addr = true,
                    ROW_OFFSET => {
                        need_row_addr = true;
                        need_row_offset = true;
                    }
                    ROW_LAST_UPDATED_AT_VERSION => need_last_updated = true,
                    ROW_CREATED_AT_VERSION => need_created_at = true,
                    _ => {
                        if !columns.iter().any(|c| c == &col_name) {
                            columns.push(col_name);
                        }
                    }
                }
            }
        }
        let proj = Arc::new(self.scanner.dataset.schema().project(&columns)?);
        let mut plan: Arc<dyn ExecutionPlan> = self.base_scanner.scan_fragments(
            ScanOptions {
                with_row_id: true,
                with_row_address: need_row_addr,
                with_row_last_updated_at_version: need_last_updated,
                with_row_created_at_version: need_created_at,
                ordered: false,
                ..Default::default()
            },
            proj,
            fragments,
            None,
        );
        if let Some(mask) = allow_mask {
            plan = Arc::new(RowAddrMaskFilterExec::new_by_row_addr(plan, mask));
        }
        if need_row_offset {
            plan = Arc::new(AddRowOffsetExec::try_new(plan, self.scanner.dataset.clone()).await?);
        }
        if let Some(expr) = &self.filter_plan.full_expr {
            plan = Arc::new(LanceFilterExec::try_new(expr.clone(), plan)?);
        }
        Ok(plan)
    }

    async fn score_plan_into_heap(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        vector_col: &str,
        after: Option<(u32, u64)>,
        limit: usize,
        heap: &mut BinaryHeap<ScoredRow>,
    ) -> Result<bool> {
        let mut stream =
            execute_plan_with_context(plan, self.options.clone(), self.context.clone())?;
        let mut scratch = Vec::with_capacity(self.resolved.query_f32.len());
        let mut had_any = false;
        while let Some(batch) = stream.try_next().await? {
            if batch.num_rows() == 0 {
                continue;
            }
            let row_ids = batch
                .column_by_name(ROW_ID)
                .ok_or_else(|| Error::internal("flat vector scan missing _rowid".to_owned()))?
                .as_primitive::<UInt64Type>();
            let vec_array = extract_vector_fsl_column(&batch, vector_col)?;
            let vec_col = vec_array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .expect("validated by extract_vector_fsl_column");
            let is_f64 = vec_col.value_type() == DataType::Float64;
            for row in 0..batch.num_rows() {
                let Some(dist) = (if is_f64 {
                    canonical_score_fsl_row_f64(
                        self.resolved.metric,
                        &self.resolved.query_f64,
                        vec_col,
                        row,
                    )?
                } else {
                    canonical_score_fsl_row(
                        self.resolved.metric,
                        &self.resolved.query_f32,
                        vec_col,
                        row,
                        &mut scratch,
                    )?
                }) else {
                    continue;
                };
                if !self.passes_distance_bounds(dist) {
                    continue;
                }
                let score_key = f32_to_total_order_u32(dist);
                let row_id = row_ids.value(row);
                if after.is_some_and(|a| (score_key, row_id) <= a) {
                    continue;
                }
                had_any = true;
                push_bounded_topk(heap, ScoredRow { score_key, row_id }, limit);
            }
        }
        Ok(had_any)
    }

    /// Execute the deterministic two-epoch `advance_frontier(state, target_rows)` state machine.
    ///
    /// Returns `(rows, has_more_proven_or_unprobed)`. On exact-multiple fill, performs
    /// the bounded `step_need + 1` lookahead over already-active partitions ONLY without
    /// advancing `state` past the returned `rows`.
    async fn advance_frontier(
        &self,
        state: &mut FrontierState,
        target_rows: usize,
    ) -> Result<(Vec<ScoredRow>, bool)> {
        let n_eligible = self.resolved.n_eligible();
        let mut out: Vec<ScoredRow> = Vec::with_capacity(target_rows.min(1024));
        let mut last_step_had_more = false;

        while out.len() < target_rows {
            let need = target_rows - out.len();
            if state.catchup.is_none() {
                // Evaluate expansion ONLY at fixed deterministic checkpoints (0, 256, 512, 1024, ...)
                if is_checkpoint(state.frontier_emitted) && state.active_end < n_eligible {
                    let target_end = self
                        .resolved
                        .target_probes_at_checkpoint(state.frontier_emitted);
                    if target_end > state.active_end {
                        if state.active_end > 0
                            && state.mode == VectorPaginationMode::ProgressiveRelaxed
                        {
                            state.catchup = Some((state.active_end, None));
                        }
                        state.active_end = target_end;
                        continue;
                    }
                }

                if state.is_proven_eof(n_eligible) {
                    return Ok((out, false));
                }

                let cp_next = next_checkpoint(state.frontier_emitted);
                let step_need = need.min(
                    usize::try_from(cp_next.saturating_sub(state.frontier_emitted))
                        .unwrap_or(usize::MAX)
                        .max(1),
                );
                // Always request `step_need + 1` over the already-active partitions so
                // exact-multiple exhaustion transitions apply identically at internal
                // checkpoints and page-ending boundaries (preserving page-size invariance).
                let probe_limit = step_need.saturating_add(1);

                let active_start = state.active_start;
                let active_end = state.active_end;
                let mut batch = self
                    .scan_range_streaming(
                        active_start..active_end,
                        state.main_key,
                        probe_limit,
                        true,
                        active_start,
                        &mut state.exhausted,
                        &mut state.flat_exhausted,
                    )
                    .await?;

                let saw_extra = batch.len() > step_need;
                if saw_extra {
                    batch.truncate(step_need);
                }

                let got = batch.len();
                if let Some(&last) = batch.last() {
                    state.main_key = Some(last.key());
                }
                state.frontier_emitted = state.frontier_emitted.saturating_add(got as u64);
                out.extend(batch);
                state.advance_active_start_while_exhausted();

                if got < step_need {
                    // Entire [0..active_end) ∪ F has 0 remaining rows > main_key.
                    state.active_start = state.active_end;
                    state.exhausted.clear();
                    state.flat_exhausted = true;
                    if state.active_end >= n_eligible {
                        return Ok((out, false));
                    }
                    let new_end = self.resolved.expand_on_underfill(state.active_end);
                    // Active set [0..active_end) is completely drained, so the newly admitted
                    // range starts fresh with `catchup = None` unless Mode 2 needs to scan
                    // rows `< main_key`! In Mode 2, `active_start == active_end` means A is
                    // empty while B = [old_end..new_end) must be scanned from `None` (including
                    // rows `< main_key`) so zero rows in B are skipped!
                    if state.mode == VectorPaginationMode::ProgressiveRelaxed
                        && state.main_key.is_some()
                    {
                        state.catchup = Some((state.active_end, None));
                    }
                    state.active_end = new_end;
                } else if saw_extra {
                    last_step_had_more = true;
                } else {
                    // Exact multiple filled `step_need` with 0 extra rows in [0..active_end) ∪ F!
                    state.active_start = state.active_end;
                    state.exhausted.clear();
                    state.flat_exhausted = true;
                    if state.active_end >= n_eligible {
                        return Ok((out, false));
                    }
                    last_step_had_more = true;
                }
            } else {
                // Catch-Up State:
                //   A = [active_start..catchup_start) ∪ F_live (> main_key)
                //   B = [catchup_start..active_end) (> catchup_key)
                // HARD RULE: Never admit C while catchup is Some.
                let (catchup_start, catchup_key) = state.catchup.expect("checked Some");
                let cp_next = next_checkpoint(state.frontier_emitted);
                let step_need = need.min(
                    usize::try_from(cp_next.saturating_sub(state.frontier_emitted))
                        .unwrap_or(usize::MAX)
                        .max(1),
                );
                let probe_limit = step_need.saturating_add(1);

                let active_start = state.active_start;
                let active_end = state.active_end;
                let batch_a = self
                    .scan_range_streaming(
                        active_start..catchup_start,
                        state.main_key,
                        probe_limit,
                        true,
                        active_start,
                        &mut state.exhausted,
                        &mut state.flat_exhausted,
                    )
                    .await?;
                let mut dummy_flat = true;
                let batch_b = self
                    .scan_range_streaming(
                        catchup_start..active_end,
                        catchup_key,
                        probe_limit,
                        false,
                        active_start,
                        &mut state.exhausted,
                        &mut dummy_flat,
                    )
                    .await?;

                let mut merged = merge_sorted_topk(&batch_a, &batch_b, probe_limit);
                let saw_extra = merged.len() > step_need;
                if saw_extra {
                    merged.truncate(step_need);
                }

                let got = merged.len();
                state.frontier_emitted = state.frontier_emitted.saturating_add(got as u64);

                if got < step_need {
                    // Both A and B returned ALL remaining rows -> coalesce to drained unified state.
                    if let Some(&last) = merged.last() {
                        state.main_key = Some(match state.main_key {
                            Some(prev) => prev.max(last.key()),
                            None => last.key(),
                        });
                    }
                    out.extend(merged);
                    state.active_start = state.active_end;
                    state.exhausted.clear();
                    state.flat_exhausted = true;
                    state.catchup = None;
                    if state.active_end >= n_eligible {
                        return Ok((out, false));
                    }
                    let new_end = self.resolved.expand_on_underfill(state.active_end);
                    if state.mode == VectorPaginationMode::ProgressiveRelaxed
                        && state.main_key.is_some()
                    {
                        state.catchup = Some((state.active_end, None));
                    }
                    state.active_end = new_end;
                } else {
                    let c_out = merged.last().expect("got == step_need > 0").key();
                    out.extend(merged);
                    match state.main_key {
                        Some(c_main) if c_out < c_main => {
                            state.catchup = Some((catchup_start, Some(c_out)));
                        }
                        _ => {
                            state.main_key = Some(c_out);
                            state.catchup = None;
                        }
                    }
                    state.advance_active_start_while_exhausted();

                    if saw_extra {
                        last_step_had_more = true;
                    } else {
                        // Exact multiple drained BOTH A and B! Apply unconditionally at
                        // internal and page-ending checkpoints so page-size invariance holds.
                        state.active_start = state.active_end;
                        state.exhausted.clear();
                        state.flat_exhausted = true;
                        state.catchup = None;
                        if state.active_end >= n_eligible {
                            return Ok((out, false));
                        }
                        last_step_had_more = true;
                    }
                }
            }
        }

        Ok((out, last_step_had_more))
    }

    /// Rescore a candidate band (`<= 1,024` rows) using `Dataset::take_rows` on
    /// ONLY the vector column and `CanonicalF32x8NoFma`, applying `[lower_bound, upper_bound)`.
    async fn exact_rescore_band(&self, candidates: &[ScoredRow]) -> Result<Vec<ScoredRow>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let row_ids: Vec<u64> = candidates.iter().map(|r| r.row_id).collect();
        let vec_col_name = &self.resolved.query.column;
        let projection = self
            .scanner
            .dataset
            .schema()
            .project(&[vec_col_name.as_str()])?;
        let batch = self.scanner.dataset.take_rows(&row_ids, projection).await?;
        if batch.num_rows() != row_ids.len() {
            return Err(Error::internal(format!(
                "band exact rescore take_rows returned {} rows for {} ids",
                batch.num_rows(),
                row_ids.len()
            )));
        }
        let vec_array = extract_vector_fsl_column(&batch, vec_col_name)?;
        let vec_col = vec_array
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .expect("validated by extract_vector_fsl_column");

        let mut rescored = Vec::with_capacity(row_ids.len());
        let mut scratch = Vec::with_capacity(self.resolved.query_f32.len());
        let is_f64 = vec_col.value_type() == DataType::Float64;
        for (idx, &row_id) in row_ids.iter().enumerate() {
            let Some(dist) = (if is_f64 {
                canonical_score_fsl_row_f64(
                    self.resolved.metric,
                    &self.resolved.query_f64,
                    vec_col,
                    idx,
                )?
            } else {
                canonical_score_fsl_row(
                    self.resolved.metric,
                    &self.resolved.query_f32,
                    vec_col,
                    idx,
                    &mut scratch,
                )?
            }) else {
                continue;
            };
            if let Some(lb) = self.resolved.query.lower_bound
                && dist < lb
            {
                continue;
            }
            if let Some(ub) = self.resolved.query.upper_bound
                && dist >= ub
            {
                continue;
            }
            rescored.push(ScoredRow {
                score_key: f32_to_total_order_u32(dist),
                row_id,
            });
        }
        rescored.sort_unstable();
        Ok(rescored)
    }
}

fn merge_sorted_topk(a: &[ScoredRow], b: &[ScoredRow], limit: usize) -> Vec<ScoredRow> {
    let mut out = Vec::with_capacity(limit.min(a.len() + b.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while out.len() < limit && (i < a.len() || j < b.len()) {
        match (a.get(i), b.get(j)) {
            (Some(&ra), Some(&rb)) => {
                if ra <= rb {
                    out.push(ra);
                    i += 1;
                } else {
                    out.push(rb);
                    j += 1;
                }
            }
            (Some(&ra), None) => {
                out.push(ra);
                i += 1;
            }
            (None, Some(&rb)) => {
                out.push(rb);
                j += 1;
            }
            (None, None) => break,
        }
    }
    out
}

fn is_supported_v1_index_type(ty: IndexType) -> bool {
    matches!(
        ty,
        IndexType::IvfFlat | IndexType::IvfRq | IndexType::IvfPq | IndexType::IvfSq
    )
}

fn is_quantized_index_type(ty: IndexType) -> bool {
    matches!(ty, IndexType::IvfRq | IndexType::IvfPq | IndexType::IvfSq)
}

fn band_width_for_refine(refine_factor: Option<u32>, is_quantized: bool) -> Option<u32> {
    if !is_quantized {
        return None;
    }
    let r = refine_factor?;
    Some(
        BASE_BAND_UNIT
            .checked_mul(r)
            .unwrap_or(MAX_BAND_ROWS)
            .clamp(MIN_BAND_ROWS, MAX_BAND_ROWS),
    )
}

impl Scanner {
    /// Resolve vector index segments, canonical centroid axis, ordering mode, and
    /// band width for a `VectorFrontier` paginated query.
    pub(super) async fn resolve_vector_frontier_query(
        &self,
        q: &Query,
        page_req: &PageRequest,
    ) -> std::result::Result<ResolvedVectorFrontier, MetadataExecutionError> {
        if matches!(q.refine_factor, Some(0)) {
            return Err(Error::invalid_input("Refine factor cannot be zero".to_owned()).into());
        }

        let (vector_type, element_type) = get_vector_type(self.dataset.schema(), &q.column)?;
        if !matches!(vector_type, DataType::FixedSizeList(_, _)) {
            return Err(pagination_err(PaginationError::Unsupported {
                reason: format!(
                    "vector search cursor pagination requires FixedSizeList vectors, got {vector_type:?}"
                ),
            }));
        }
        if !matches!(
            element_type,
            DataType::Float16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(pagination_err(PaginationError::Unsupported {
                reason: format!(
                    "vector search cursor pagination requires Float16/Float32/Float64 vectors, got {element_type:?}"
                ),
            }));
        }

        let query_f64 = array_to_f64_vec(q.key.as_ref())?;
        if query_f64.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid_input(
                "vector search query contains NaN or infinite values".to_owned(),
            )
            .into());
        }
        let query_f32 = array_to_f32_vec(q.key.as_ref())?;
        if element_type != DataType::Float64 && query_f32.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid_input(
                "vector search query contains NaN or infinite values".to_owned(),
            )
            .into());
        }

        let indices = if q.use_index {
            self.dataset.load_indices().await?
        } else {
            Arc::new(Vec::new())
        };
        let named_index = if q.use_index {
            self.named_vector_index().await?
        } else {
            None
        };
        let requested_fragments = self
            .fragments
            .as_ref()
            .map(|fragments| RoaringBitmap::from_iter(fragments.iter().map(|f| f.id as u32)));
        let selection = if q.use_index {
            crate::index::vector::resolve_vector_selection(
                &self.dataset,
                &q.column,
                q.metric_type,
                named_index,
                self.index_segments.as_deref(),
                requested_fragments.as_ref(),
                crate::index::vector::UnknownCoveragePolicy::Exclude,
                crate::index::vector::SegmentSelectionContext::Scanner,
                &indices,
            )
            .await?
        } else {
            crate::index::vector::ResolvedVectorSelection {
                index_name: None,
                chosen_metric: None,
                chosen_segments: Vec::new(),
                relevant_segments: Vec::new(),
                relevant_metric: None,
                saw_candidate: false,
            }
        };

        let chosen_index_metric = selection.chosen_metric;
        let index_and_segments = if let (Some(index_name), Some(index_metric)) =
            (selection.index_name, selection.relevant_metric)
        {
            let index_segments = selection.relevant_segments;
            if self.index_segments.is_some() {
                Some((index_name, index_segments, index_metric))
            } else {
                let index_frags = self.get_indexed_frags(&index_segments);
                if !index_segments.is_empty() && !index_frags.is_empty() {
                    Some((index_name, index_segments, index_metric))
                } else {
                    None
                }
            }
        } else {
            None
        };

        let metric = match (&index_and_segments, q.metric_type, chosen_index_metric) {
            (Some((_, _, index_metric)), _, _) => *index_metric,
            (None, Some(m), _) => m,
            (None, None, Some(m)) => m,
            (None, None, None) => default_distance_type_for(&element_type),
        };
        validate_distance_type_for(metric, &element_type)?;
        if !matches!(
            metric,
            MetricType::L2 | MetricType::Cosine | MetricType::Dot
        ) {
            return Err(pagination_err(PaginationError::Unsupported {
                reason: format!(
                    "vector search cursor pagination supports L2, Cosine, and Dot metrics, got {metric:?}"
                ),
            }));
        }

        let mode = page_req.vector_ordering_mode.unwrap_or_default();
        let mut resolved_query = q.clone();
        resolved_query.metric_type = Some(metric);

        // For `MetricType::Cosine`, Lance's IVF index stores unit-normalized centroids
        // and scores partitions via squared L2 on the unit-normalized query vector.
        let (index_query_f32, index_query_f64, index_query) = if metric == MetricType::Cosine {
            let norm32 = canonical_norm_sq_f32_x8_no_fma(&query_f32).sqrt();
            let norm_f32: Vec<f32> = if norm32 > 0.0_f32 {
                query_f32.iter().map(|&v| v / norm32).collect()
            } else {
                query_f32.clone()
            };
            let norm64 = canonical_norm_sq_f64_x8_no_fma(&query_f64).sqrt();
            let norm_f64: Vec<f64> = if norm64 > 0.0_f64 {
                query_f64.iter().map(|&v| v / norm64).collect()
            } else {
                query_f64.clone()
            };
            let norm_arr: ArrayRef = match q.key.data_type() {
                DataType::Float16 => Arc::new(Float16Array::from_iter_values(
                    norm_f32
                        .iter()
                        .map(|&v| <arrow_array::types::Float16Type as arrow_array::ArrowPrimitiveType>::Native::from_f32(v)),
                )),
                DataType::Float32 => Arc::new(Float32Array::from(norm_f32.clone())),
                DataType::Float64 => Arc::new(Float64Array::from(norm_f64.clone())),
                _ => q.key.clone(),
            };
            let mut iq = resolved_query.clone();
            iq.key = norm_arr;
            (norm_f32, norm_f64, iq)
        } else {
            (query_f32.clone(), query_f64.clone(), resolved_query.clone())
        };
        let centroid_metric = if metric == MetricType::Cosine {
            MetricType::L2
        } else {
            metric
        };

        let mut resolved_segments: Vec<ResolvedSegment> = Vec::new();
        let mut global_partitions: Vec<GlobalPartition> = Vec::new();
        let mut min_floor_total: u32 = 0;
        let mut fallback_fragments: Vec<Fragment> = Vec::new();
        let mut stale_rows =
            IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new());
        let mut ann_score_scale = 1.0_f32;
        let mut native_distance_scale = 1.0_f32;

        if let Some((index_name, mut index_segments, _)) = index_and_segments {
            // Deterministic segment ordering by UUID bytes.
            index_segments.sort_by_key(|seg| seg.uuid.into_bytes());
            let non_def_segments: Vec<IndexMetadata> = index_segments
                .into_iter()
                .filter(|seg| !is_definition_only_segment(seg))
                .collect();

            if !non_def_segments.is_empty() {
                fallback_fragments = self
                    .fragments_missing_from_index_segments(&index_name, &non_def_segments)
                    .await?;
                stale_rows = self.overlay_stale_vector_rows(&non_def_segments)?;
                (native_distance_scale, ann_score_scale) = self
                    .indexed_distance_scales(&resolved_query, &non_def_segments)
                    .await?;

                let mut tier0_floor_partitions: Vec<GlobalPartition> = Vec::new();
                let mut tier1_rest_partitions: Vec<GlobalPartition> = Vec::new();

                for seg_meta in non_def_segments {
                    let index = self
                        .dataset
                        .open_vector_index(q.column.as_str(), &seg_meta.uuid, &NoOpMetricsCollector)
                        .await?;
                    let index_type = index.index_type();
                    if !is_supported_v1_index_type(index_type) {
                        return Err(pagination_err(PaginationError::Unsupported {
                            reason: format!(
                                "vector search cursor pagination does not support index type {index_type:?} in v1 (supported: IVF_FLAT, IVF_RQ, IVF_PQ, IVF_SQ, or unindexed flat KNN)"
                            ),
                        }));
                    }
                    // Cursors, ranking and hydration here are keyed by row id,
                    // so a segment that reports row addresses would page the
                    // wrong rows. Address-domain vector segments only exist
                    // behind an experimental opt-in for now.
                    if seg_meta.results_are_row_addrs() {
                        return Err(pagination_err(PaginationError::Unsupported {
                            reason: format!(
                                "vector search cursor pagination does not support row-address-domain index segment {}",
                                seg_meta.uuid
                            ),
                        }));
                    }
                    let centroids = index.ivf_model().centroids_array().ok_or_else(|| {
                        pagination_err(PaginationError::Unsupported {
                            reason: "vector search cursor pagination requires IVF v2 centroids"
                                .to_owned(),
                        })
                    })?;
                    let num_parts = centroids.len();
                    let seg_ord = resolved_segments.len();

                    // Score every centroid of this segment with canonical non-FMA kernels
                    // (preserving f64 precision on Float64 centroids) and apply per-segment
                    // `maximum_nprobes` eligibility BEFORE global merge.
                    let mut seg_parts: Vec<GlobalPartition> = Vec::with_capacity(num_parts);
                    let mut centroid_buf = Vec::with_capacity(index_query_f32.len());
                    let centroids_are_f64 = centroids.value_type() == DataType::Float64;
                    for part_id in 0..num_parts {
                        if centroids.is_null(part_id) {
                            continue;
                        }
                        let dist = if centroids_are_f64 {
                            let Some(d) = canonical_score_fsl_row_f64(
                                centroid_metric,
                                &index_query_f64,
                                centroids,
                                part_id,
                            )?
                            else {
                                continue;
                            };
                            d
                        } else {
                            fsl_row_to_f32_buf(centroids, part_id, &mut centroid_buf)?;
                            let d = canonical_distance_f32_x8_no_fma(
                                centroid_metric,
                                &index_query_f32,
                                &centroid_buf,
                            )?;
                            if !d.is_finite() {
                                continue;
                            }
                            d
                        };
                        seg_parts.push(GlobalPartition {
                            seg_ord,
                            part_id: part_id as u32,
                            centroid_dist: dist,
                            centroid_dist_key: f32_to_total_order_u32(dist),
                        });
                    }
                    seg_parts.sort_unstable_by(|a, b| {
                        a.centroid_dist_key
                            .cmp(&b.centroid_dist_key)
                            .then_with(|| a.part_id.cmp(&b.part_id))
                    });
                    if let Some(max_np) = resolved_query.maximum_nprobes {
                        seg_parts.truncate(max_np);
                    }
                    // Reserve each segment's `min(minimum_nprobes, eligible)` nearest centroids
                    // in Tier 0 so Page 1 always probes every segment's minimum floor even when
                    // one segment dominates the globally nearest centroids.
                    let seg_min = resolved_query.minimum_nprobes.min(seg_parts.len());
                    let rest = seg_parts.split_off(seg_min);
                    tier0_floor_partitions.extend(seg_parts);
                    tier1_rest_partitions.extend(rest);
                    let score_scale =
                        if metric == MetricType::Cosine && is_quantized_index_type(index_type) {
                            0.5_f32
                        } else {
                            1.0_f32
                        };
                    resolved_segments.push(ResolvedSegment {
                        metadata: seg_meta,
                        index,
                        index_type,
                        score_scale,
                    });
                }

                // Merge Tier 0 (per-segment minimum floor) followed by Tier 1 (remaining
                // eligible centroids) onto ONE global deterministic axis. For single-segment
                // tables, every Tier 0 centroid is <= every Tier 1 centroid so this order is
                // identical to a single sorted centroid list.
                tier0_floor_partitions.sort_unstable_by(|a, b| {
                    a.centroid_dist_key
                        .cmp(&b.centroid_dist_key)
                        .then_with(|| a.seg_ord.cmp(&b.seg_ord))
                        .then_with(|| a.part_id.cmp(&b.part_id))
                });
                tier1_rest_partitions.sort_unstable_by(|a, b| {
                    a.centroid_dist_key
                        .cmp(&b.centroid_dist_key)
                        .then_with(|| a.seg_ord.cmp(&b.seg_ord))
                        .then_with(|| a.part_id.cmp(&b.part_id))
                });
                min_floor_total = u32::try_from(tier0_floor_partitions.len()).unwrap_or(u32::MAX);
                global_partitions = tier0_floor_partitions;
                global_partitions.extend(tier1_rest_partitions);
            } else if let Some(target_frags) = &self.fragments {
                fallback_fragments = target_frags.clone();
            } else if self.index_segments.is_none() {
                // Automatic selection with only definition-only segment(s) falls back to flat scan;
                // explicit `with_index_segments` preserves its empty scope (0 rows).
                fallback_fragments = self.dataset.fragments().as_ref().clone();
            }
        } else {
            fallback_fragments = self
                .fragments
                .clone()
                .unwrap_or_else(|| self.dataset.fragments().as_ref().clone());
        }

        let is_quantized = resolved_segments
            .iter()
            .any(|seg| is_quantized_index_type(seg.index_type));
        let band_width = band_width_for_refine(resolved_query.refine_factor, is_quantized);
        if band_width.is_some() && mode == VectorPaginationMode::StrictDistanceOrder {
            return Err(pagination_err(PaginationError::Unsupported {
                reason: "strict_distance_order cannot be combined with refine_factor on quantized vector indices; use progressive_relaxed_order or omit refine_factor".to_owned(),
            }));
        }

        let has_flat_branch = !fallback_fragments.is_empty() || !stale_rows.is_empty();

        Ok(ResolvedVectorFrontier {
            query: resolved_query,
            index_query,
            query_f32,
            query_f64,
            metric,
            mode,
            band_width,
            segments: resolved_segments,
            explicit_index_segments: self.index_segments.is_some(),
            global_partitions,
            min_floor_total,
            fallback_fragments,
            stale_rows,
            has_flat_branch,
            ann_score_scale,
            native_distance_scale,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn execute_vector_frontier_page(
        &self,
        base_scanner: &Self,
        resolved: ResolvedVectorFrontier,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        resume: Option<VectorFrontierCursor>,
        snapshot_version: u64,
        snapshot_id: &SnapshotIdentity,
        query_fp: String,
        counter: Option<CountSource>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<QueryResult, MetadataExecutionError> {
        // 1. Validate incoming cursor bounds against resolved `N_eligible` and `band_width`.
        let n_eligible = resolved.n_eligible();
        if let Some(ref cur) = resume {
            if cur.active_end > n_eligible {
                return Err(pagination_err(PaginationError::InvalidPageToken {
                    message: format!(
                        "vector_frontier active_end ({}) exceeds eligible partition count ({n_eligible})",
                        cur.active_end
                    ),
                }));
            }
            if resolved.band_width.is_none() && cur.band_size.is_some() {
                return Err(pagination_err(PaginationError::QueryMismatch {
                    message: "page_token carries banded rescore state for a non-banded query"
                        .to_owned(),
                }));
            }
            if let (Some(expected_w), Some(tok_w)) = (resolved.band_width, cur.band_size)
                && tok_w != expected_w
            {
                return Err(pagination_err(PaginationError::QueryMismatch {
                    message: format!(
                        "page_token band_size ({tok_w}) does not match query band width ({expected_w})"
                    ),
                }));
            }
        }

        // 2. Plan scalar filter once via Lance's internal `prefilter_source` +
        //    `source_mask_in_domain` (direct `ScalarIndexExec` fast path, no 100k row-ID scan).
        let filter_plan = base_scanner
            .create_filter_plan(base_scanner.use_scalar_index, None, None)
            .await?;
        if filter_plan.post_materialization_expr().is_some() {
            return Err(Error::invalid_input(
                "Post-materialization _rowoffset predicates cannot be combined with vector search"
                    .to_owned(),
            )
            .into());
        }

        let metrics_set = ExecutionPlanMetricsSet::new();
        let mut segment_prefilters: Vec<Arc<dyn PreFilter>> =
            Vec::with_capacity(resolved.segments.len());
        if !resolved.segments.is_empty() {
            let all_indexed_frags: RoaringBitmap = resolved
                .segments
                .iter()
                .filter_map(|s| s.metadata.fragment_bitmap.as_ref())
                .fold(RoaringBitmap::new(), |acc, bm| acc | bm);
            let prefilter_src = base_scanner
                .prefilter_source(
                    &filter_plan.expr_filter_plan,
                    all_indexed_frags,
                    MaskDomain::RowId,
                )
                .await?;
            // Every accepted segment is in the row-id domain.
            let shared_filter_mask: Option<Arc<RowAddrMask>> = match source_mask_in_domain(
                context.clone(),
                0,
                &prefilter_src,
                &metrics_set,
                self.dataset.clone(),
                MaskDomain::RowId,
            )? {
                Some(fut) => Some(fut.await?),
                None => None,
            };
            let overlay_block = resolved.stale_rows.block_mask().await?;

            for seg in &resolved.segments {
                let filter_fut = shared_filter_mask
                    .as_ref()
                    .map(|m| futures::future::ready(Ok(m.clone())).boxed());
                let mut pf = DatasetPreFilter::new_with_filter_future(
                    self.dataset.clone(),
                    std::slice::from_ref(&seg.metadata),
                    filter_fut,
                    // Every accepted segment is in the row-id domain.
                    false,
                );
                if let Some(ref block) = overlay_block {
                    pf = pf.with_overlay_block(block.clone());
                }
                segment_prefilters.push(Arc::new(pf));
            }
        }

        let index_metrics: Arc<dyn MetricsCollector> = Arc::new(
            IndexMetrics::new(&metrics_set, 0).with_read_budget(&self.dataset.session, &context),
        );

        // 3. Dispatch Native vs Banded Exact Rescore execution.
        let scan_ctx = FrontierScanContext {
            scanner: self,
            base_scanner,
            resolved: &resolved,
            filter_plan: &filter_plan.expr_filter_plan,
            segment_prefilters,
            index_metrics,
            options: options.clone(),
            context: context.clone(),
            apply_distance_bounds: resolved.band_width.is_none(),
            lower_bound: resolved.query.lower_bound.filter(|_| {
                !rq_ignores_lower_bound(
                    resolved.metric,
                    resolved.query.lower_bound,
                    resolved.segments.iter().map(|segment| segment.index_type),
                )
            }),
        };

        let (batches, out_schema, next_token) = if let Some(w_band) = resolved.band_width {
            self.execute_vector_frontier_banded(
                &scan_ctx,
                w_band,
                page_req,
                page_limit,
                emitted_before,
                resume.as_ref(),
                snapshot_version,
                snapshot_id,
                query_fp,
                options,
                context,
            )
            .await?
        } else {
            self.execute_vector_frontier_native(
                &scan_ctx,
                page_req,
                page_limit,
                emitted_before,
                resume.as_ref(),
                snapshot_version,
                snapshot_id,
                query_fp,
                options,
                context,
            )
            .await?
        };

        Ok(self.build_paginated_query_result(batches, out_schema, counter, next_token))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_vector_frontier_native(
        &self,
        scan_ctx: &FrontierScanContext<'_>,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        resume: Option<&VectorFrontierCursor>,
        snapshot_version: u64,
        snapshot_id: &SnapshotIdentity,
        query_fp: String,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<(Vec<RecordBatch>, SchemaRef, Option<String>), MetadataExecutionError>
    {
        let mut state = match resume {
            Some(cur) => FrontierState::from_cursor(cur)?,
            None => {
                FrontierState::initial(scan_ctx.resolved.mode, scan_ctx.resolved.has_flat_branch)
            }
        };

        // Keep pre-step state in case `max_page_bytes` truncates early inside this page.
        let mut page_batches: Vec<RecordBatch> = Vec::new();
        let mut page_delivered_rows: usize = 0;
        let mut page_cumulative_bytes: usize = 0;
        let mut out_schema: Option<SchemaRef> = None;

        // If `max_page_bytes` is set, hydrate in bounded chunks (<= 256 rows) so
        // wide payloads (`page_size = 10,000 × 32 KiB`) never materialize the whole page
        // before stopping at the byte budget!
        let max_chunk_rows: usize = if page_req.max_page_bytes.is_some() {
            256
        } else {
            page_limit
        };

        let mut truncated_by_bytes = false;
        let mut frontier_has_more = false;
        let mut last_committed_state = state.clone();

        while page_delivered_rows < page_limit {
            let chunk_need = (page_limit - page_delivered_rows).min(max_chunk_rows);
            let pre_chunk_state = state.clone();
            let (candidates, step_has_more) =
                scan_ctx.advance_frontier(&mut state, chunk_need).await?;
            frontier_has_more = step_has_more;

            if candidates.is_empty() {
                last_committed_state = state.clone();
                break;
            }

            let (chunk_batches, chunk_delivered, new_bytes, chunk_truncated, schema) = self
                .hydrate_scored_vector_rows(
                    scan_ctx.base_scanner,
                    &candidates,
                    page_req.max_page_bytes,
                    page_delivered_rows > 0,
                    page_cumulative_bytes,
                    options.clone(),
                    context.clone(),
                )
                .await?;
            out_schema = Some(schema);
            page_cumulative_bytes = new_bytes;

            if chunk_delivered == 0 {
                // `max_page_bytes` rejected row 0 of this subsequent chunk: roll state back
                // cleanly to `pre_chunk_state` (already committed at last delivered row).
                last_committed_state = pre_chunk_state;
                truncated_by_bytes = true;
                break;
            }

            page_batches.extend(chunk_batches);
            page_delivered_rows += chunk_delivered;

            if chunk_delivered < candidates.len() || chunk_truncated {
                // Byte cap truncated mid-chunk: deterministically replay `advance_frontier`
                // from `pre_chunk_state` for exact `chunk_delivered` rows so the committed
                // cursor lands strictly at the last actually delivered row!
                let mut exact_state = pre_chunk_state;
                let (replayed, _) = scan_ctx
                    .advance_frontier(&mut exact_state, chunk_delivered)
                    .await?;
                debug_assert_eq!(replayed.len(), chunk_delivered);
                last_committed_state = exact_state;
                truncated_by_bytes = true;
                break;
            }

            last_committed_state = state.clone();
            if !frontier_has_more {
                break;
            }
        }

        let schema = match out_schema {
            Some(s) => s,
            None => self.paginated_output_schema(scan_ctx.base_scanner).await?,
        };

        let new_emitted = emitted_before.saturating_add(page_delivered_rows as u64);
        let reached_max_results = page_req
            .max_results
            .is_some_and(|cap| new_emitted >= cap as u64);
        let has_more = !reached_max_results
            && page_delivered_rows > 0
            && (truncated_by_bytes || frontier_has_more);

        let next_token = if has_more {
            let tok = PageTokenV1::new(
                snapshot_version,
                snapshot_id,
                query_fp,
                new_emitted,
                CursorState::VectorFrontier(Box::new(last_committed_state.to_cursor(None))),
            );
            Some(encode_page_token(&tok).map_err(pagination_err)?)
        } else {
            None
        };

        Ok((page_batches, schema, next_token))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_vector_frontier_banded(
        &self,
        scan_ctx: &FrontierScanContext<'_>,
        w_band: u32,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        resume: Option<&VectorFrontierCursor>,
        snapshot_version: u64,
        snapshot_id: &SnapshotIdentity,
        query_fp: String,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<(Vec<RecordBatch>, SchemaRef, Option<String>), MetadataExecutionError>
    {
        let mut page_batches: Vec<RecordBatch> = Vec::new();
        let mut page_delivered_rows: usize = 0;
        let mut page_cumulative_bytes: usize = 0;
        let mut out_schema: Option<SchemaRef> = None;

        // Track current band-start state & optional resume exact cursor within the band.
        let (mut band_start_state, mut pending_band_resume): (FrontierState, Option<(u32, u64)>) =
            match resume {
                Some(cur) if cur.band_start_emitted.is_some() => {
                    let st = FrontierState::from_cursor(cur)?;
                    let exact_after = (
                        cur.band_last_exact_key.expect("validated"),
                        cur.band_last_exact_row_id.expect("validated"),
                    );
                    (st, Some(exact_after))
                }
                Some(cur) => {
                    let st = FrontierState::from_cursor(cur)?;
                    (st, None)
                }
                None => (
                    FrontierState::initial(
                        scan_ctx.resolved.mode,
                        scan_ctx.resolved.has_flat_branch,
                    ),
                    None,
                ),
            };

        let mut committed_cursor: Option<VectorFrontierCursor> = None;
        let mut has_more_after_page = false;

        while page_delivered_rows < page_limit {
            let band_start_emitted = band_start_state.frontier_emitted;
            let mut band_end_state = band_start_state.clone();
            let (raw_band, band_has_more) = scan_ctx
                .advance_frontier(&mut band_end_state, w_band as usize)
                .await?;

            if raw_band.is_empty() {
                has_more_after_page = false;
                break;
            }

            let rescored = scan_ctx.exact_rescore_band(&raw_band).await?;
            let remaining_in_band: Vec<ScoredRow> = match pending_band_resume.take() {
                Some(after_exact) => rescored
                    .into_iter()
                    .filter(|r| r.key() > after_exact)
                    .collect(),
                None => rescored,
            };

            if remaining_in_band.is_empty() {
                // Entire band filtered out by distance_range or already drained: advance cleanly.
                band_start_state = band_end_state;
                if !band_has_more {
                    has_more_after_page = false;
                    break;
                }
                continue;
            }

            let need = page_limit - page_delivered_rows;
            let slice_len = need.min(remaining_in_band.len());
            let to_hydrate = &remaining_in_band[..slice_len];

            let (band_batches, delivered_from_band, new_bytes, truncated_by_bytes, schema) = self
                .hydrate_scored_vector_rows(
                    scan_ctx.base_scanner,
                    to_hydrate,
                    page_req.max_page_bytes,
                    page_delivered_rows > 0,
                    page_cumulative_bytes,
                    options.clone(),
                    context.clone(),
                )
                .await?;
            out_schema = Some(schema);
            page_cumulative_bytes = new_bytes;

            if delivered_from_band == 0 {
                // Cross-band `max_page_bytes` guard: row #0 of this new band exceeded the
                // remaining page byte budget after earlier band(s) already delivered rows!
                // Commit `band_start_state` (the previous band's drained end state, `band_* = None`)
                // so the next page begins cleanly at row #0 of this band.
                committed_cursor = Some(band_start_state.to_cursor(None));
                has_more_after_page = true;
                break;
            }

            page_batches.extend(band_batches);
            page_delivered_rows += delivered_from_band;

            if delivered_from_band < remaining_in_band.len() {
                // Band has un-emitted exact rows remaining (either filled `page_limit` or
                // hit `max_page_bytes`). Commit `band_start_state` + `band_last_exact`!
                let last_row = remaining_in_band[delivered_from_band - 1];
                committed_cursor = Some(band_start_state.to_cursor(Some((
                    band_start_emitted,
                    w_band,
                    last_row.score_key,
                    last_row.row_id,
                ))));
                has_more_after_page = true;
                break;
            }

            // Band drained completely (`delivered_from_band == remaining_in_band.len()`).
            band_start_state = band_end_state;
            if truncated_by_bytes || page_delivered_rows >= page_limit || !band_has_more {
                has_more_after_page = band_has_more;
                if has_more_after_page {
                    committed_cursor = Some(band_start_state.to_cursor(None));
                }
                break;
            }
        }

        let schema = match out_schema {
            Some(s) => s,
            None => self.paginated_output_schema(scan_ctx.base_scanner).await?,
        };

        let new_emitted = emitted_before.saturating_add(page_delivered_rows as u64);
        let reached_max_results = page_req
            .max_results
            .is_some_and(|cap| new_emitted >= cap as u64);

        let next_token = if !reached_max_results
            && page_delivered_rows > 0
            && has_more_after_page
            && let Some(cursor) = committed_cursor
        {
            let tok = PageTokenV1::new(
                snapshot_version,
                snapshot_id,
                query_fp,
                new_emitted,
                CursorState::VectorFrontier(Box::new(cursor)),
            );
            Some(encode_page_token(&tok).map_err(pagination_err)?)
        } else {
            None
        };

        Ok((page_batches, schema, next_token))
    }

    /// Resolve `_rowid -> _rowaddr` via batched `resolve_take_row_ids` (supporting both
    /// stable row IDs and physical addresses without `RowIdsExec`) and hydrate projected
    /// columns carrying `_distance`, honoring `max_page_bytes` across band boundaries.
    #[allow(clippy::too_many_arguments)]
    async fn hydrate_scored_vector_rows(
        &self,
        base_scanner: &Self,
        rows: &[ScoredRow],
        max_page_bytes: Option<usize>,
        page_already_has_rows: bool,
        initial_used_bytes: usize,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<(Vec<RecordBatch>, usize, usize, bool, SchemaRef)> {
        if rows.is_empty() {
            let schema = self.paginated_output_schema(base_scanner).await?;
            return Ok((Vec::new(), 0, initial_used_bytes, false, schema));
        }

        let row_ids: Vec<u64> = rows.iter().map(|r| r.row_id).collect();
        let distances: Vec<f32> = rows.iter().map(|r| r.distance()).collect();

        let view = self.dataset.table_view();
        let resolved = resolve_take_row_ids(view, &row_ids, true, RowIdLookup::Fragments).await?;
        let addrs: Vec<u64> = if let Some(resolved) = resolved {
            let mut out = Vec::with_capacity(row_ids.len());
            for (idx, addr_opt) in resolved.into_iter().enumerate() {
                let addr = addr_opt.ok_or_else(|| {
                    Error::internal(format!(
                        "vector pagination row_id {} missing from snapshot during hydration",
                        row_ids[idx]
                    ))
                })?;
                out.push(u64::from(addr));
            }
            out
        } else {
            row_ids
        };

        let (deliverable_addrs, row_known_bytes, truncated_by_blob_plan, incremental_hydration) =
            self.inspect_blob_page_plan_with_budget(
                &addrs,
                Some((DIST_COL, &distances)),
                max_page_bytes,
                page_already_has_rows,
                initial_used_bytes,
                options.clone(),
                context.clone(),
            )
            .await?;

        if deliverable_addrs.is_empty() {
            let schema = self.paginated_output_schema(base_scanner).await?;
            return Ok((
                Vec::new(),
                0,
                initial_used_bytes,
                truncated_by_blob_plan,
                schema,
            ));
        }

        let deliverable_dists = &distances[..deliverable_addrs.len()];
        let (batches, delivered_rows, new_bytes, truncated_during_stream, out_schema) = self
            .hydrate_ordered_addrs_with_budget(
                base_scanner,
                &deliverable_addrs,
                Some((DIST_COL, deliverable_dists)),
                &row_known_bytes,
                max_page_bytes,
                page_already_has_rows,
                initial_used_bytes,
                incremental_hydration,
                options,
                context,
            )
            .await?;

        Ok((
            batches,
            delivered_rows,
            new_bytes,
            truncated_by_blob_plan || truncated_during_stream,
            out_schema,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{
        Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
        StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::scalar::ScalarIndexParams;
    use lance_index::vector::DIST_COL;
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_linalg::distance::MetricType;
    use tempfile::tempdir;

    use crate::Dataset;
    use crate::dataset::WriteParams;
    use crate::dataset::scanner::{
        MetadataExecutionError, MetadataRequest, PageRequest, PaginationError, TrackTotalHits,
        VectorPaginationMode, decode_page_token,
    };
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;

    fn make_vector_batch(
        start_id: i32,
        num_rows: usize,
        dim: usize,
        payload_len: usize,
        tie_every: Option<usize>,
    ) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tenant", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let mut ids = Vec::with_capacity(num_rows);
        let mut tenants = Vec::with_capacity(num_rows);
        let mut vecs = Vec::with_capacity(num_rows * dim);
        let mut payloads = Vec::with_capacity(num_rows);
        let payload_str = "x".repeat(payload_len);

        for i in 0..num_rows {
            let id = start_id + i as i32;
            ids.push(id);
            tenants.push(id % 4);
            let effective = match tie_every {
                Some(t) if t > 0 => (i / t) * t,
                _ => i,
            };
            let base = (effective as f32) * 0.01;
            for d in 0..dim {
                let angle = ((effective * 31 + d * 17) % 360) as f32 * 0.017453292;
                vecs.push(base + angle.sin() * 0.5 + (d as f32) * 0.001);
            }
            payloads.push(payload_str.as_str());
        }

        let values = Arc::new(Float32Array::from(vecs));
        let vec_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                values,
                None,
            )
            .unwrap(),
        );
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(tenants)),
                vec_arr,
                Arc::new(StringArray::from(payloads)),
            ],
        )
        .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    async fn drain_vector_pages(
        dataset: &Dataset,
        query: &Float32Array,
        page_sizes: &[usize],
        filter: Option<&str>,
        refine_factor: Option<u32>,
        mode: VectorPaginationMode,
        max_results: Option<usize>,
        max_page_bytes: Option<usize>,
        use_index: bool,
        max_nprobes: Option<usize>,
    ) -> (Vec<(i32, f32)>, usize, Vec<usize>) {
        let mut out = Vec::new();
        let mut token: Option<String> = None;
        let mut pages = 0usize;
        let mut page_bytes_vec = Vec::new();

        loop {
            let ps = page_sizes[pages % page_sizes.len()];
            let mut req =
                PageRequest::new(NonZeroUsize::new(ps).unwrap()).with_vector_ordering_mode(mode);
            if let Some(ref tok) = token {
                req = req.with_page_token(tok);
            }
            if let Some(cap) = max_results {
                req = req.with_max_results(cap);
            }
            if let Some(mb) = max_page_bytes {
                req = req.with_max_page_bytes(mb);
            }

            let mut scanner = dataset.scan();
            scanner.nearest("vec", query, 10).unwrap();
            scanner.use_index(use_index);
            if let Some(rf) = refine_factor {
                scanner.refine(rf);
            }
            if let Some(mnp) = max_nprobes {
                scanner.maximum_nprobes(mnp);
            }
            if let Some(f) = filter {
                scanner.filter(f).unwrap();
                scanner.prefilter(true);
            }
            scanner.paginate(req);

            let res = scanner
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            let handle = res.metadata_handle();
            let batches: Vec<RecordBatch> = res.try_collect().await.unwrap();
            let meta = handle.metadata().unwrap();

            let mut this_page_rows = 0usize;
            let mut this_page_bytes = 0usize;
            for b in &batches {
                let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                let dists = b
                    .column_by_name(DIST_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>();
                for r in 0..b.num_rows() {
                    out.push((ids.value(r), dists.value(r)));
                    this_page_rows += 1;
                }
                this_page_bytes += b.get_array_memory_size();
            }
            pages += 1;
            page_bytes_vec.push(this_page_bytes);
            if let Some(mb) = max_page_bytes
                && this_page_rows > 1
            {
                // Verify ALL projected columns stay strictly within `max_page_bytes`
                // using the exact page accounting contract (`approx_row_bytes`).
                let page_projected_bytes: usize = batches
                    .iter()
                    .map(|b| {
                        (0..b.num_rows())
                            .map(|r| {
                                crate::dataset::scanner::pagination_exec::approx_row_bytes(b, r)
                            })
                            .sum::<usize>()
                    })
                    .sum();
                assert!(
                    page_projected_bytes <= mb,
                    "page {pages} delivered {this_page_rows} rows with {page_projected_bytes} projected bytes > max_page_bytes {mb}"
                );
            }

            if let Some(ref next) = meta.next_page_token {
                // Verify token decodes cleanly and stays well under cap.
                assert!(next.len() <= 4096);
                let decoded = decode_page_token(next).unwrap().unwrap();
                assert_eq!(decoded.emitted as usize, out.len());
                token = Some(next.clone());
            } else {
                break;
            }
            assert!(pages <= 2000, "pagination loop failed to reach EOF");
        }
        (out, pages, page_bytes_vec)
    }

    fn init_test_clock() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
            1_700_000_000,
        ));
    }

    #[tokio::test]
    async fn flat_and_ivf_flat_zero_skip_page_size_invariance_and_ties() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 16;
        let batch = make_vector_batch(0, 300, dim, 32, Some(3));
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut ds = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let query = Float32Array::from(vec![0.1_f32; dim]);

        // 1. Unindexed Flat KNN: exact full-set equality across variable page sizes & ties.
        let (flat_a, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[17],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            false,
            None,
        )
        .await;
        let (flat_b, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[7, 19, 3, 25],
            None,
            None,
            VectorPaginationMode::StrictDistanceOrder,
            None,
            None,
            false,
            None,
        )
        .await;
        assert_eq!(flat_a.len(), 300);
        assert_eq!(flat_a, flat_b);
        let unique: HashSet<i32> = flat_a.iter().map(|(id, _)| *id).collect();
        assert_eq!(unique.len(), 300);
        // Verify non-decreasing distance order and deterministic `_rowid ASC` tie-break.
        for w in flat_a.windows(2) {
            assert!(w[0].1 <= w[1].1);
            if w[0].1 == w[1].1 {
                assert!(w[0].0 < w[1].0);
            }
        }

        // 2. Build IVF_FLAT (12 partitions) + BTree scalar index on `tenant`.
        let params = VectorIndexParams::ivf_flat(12, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        ds.create_index(
            &["tenant"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

        // Append 40 unindexed rows to exercise mixed indexed + flat fallback!
        let extra = make_vector_batch(300, 40, dim, 32, None);
        let extra_schema = extra.schema();
        ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(extra)], extra_schema),
            uri,
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Mode 2 drains ALL 340 rows with 0 skips, 0 dups, 100% page-size invariant.
        let (m2_fixed, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[13],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (m2_var, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[7, 19, 3, 25],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(m2_fixed.len(), 340);
        assert_eq!(m2_fixed, m2_var);
        let uniq2: HashSet<i32> = m2_fixed.iter().map(|(id, _)| *id).collect();
        assert_eq!(uniq2.len(), 340);

        // Filtered prefilter (`tenant = 0`, 25% = 85 rows): 0 skips, 0 dups.
        let (flt_a, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[11],
            Some("tenant = 0"),
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (flt_b, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[3, 17, 5],
            Some("tenant = 0"),
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(flt_a.len(), 85);
        assert_eq!(flt_a, flt_b);
        assert!(flt_a.iter().all(|(id, _)| id % 4 == 0));

        // Empty prefilter returns 0 rows + next_page_token = None.
        let (empty_rows, empty_pages, _) = drain_vector_pages(
            &ds,
            &query,
            &[10],
            Some("tenant = 999"),
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert!(empty_rows.is_empty());
        assert_eq!(empty_pages, 1);

        // Exact-multiple EOF sentinel (`active_end == N_eligible`, 340 rows / page_size=170 -> 2 pages, NO trailing empty page).
        let (exact_rows, exact_pages, _) = drain_vector_pages(
            &ds,
            &query,
            &[170],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(exact_rows.len(), 340);
        assert_eq!(exact_pages, 2);

        // `max_results` early stop.
        let (capped, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[15],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            Some(42),
            None,
            true,
            None,
        )
        .await;
        assert_eq!(capped.len(), 42);
        assert_eq!(capped, m2_fixed[..42]);

        // Mode 1 guarantees strict non-decreasing distance order.
        let (m1, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[13],
            None,
            None,
            VectorPaginationMode::StrictDistanceOrder,
            None,
            None,
            true,
            None,
        )
        .await;
        for w in m1.windows(2) {
            assert!(w[0].1 <= w[1].1);
        }
    }

    #[tokio::test]
    async fn ivf_rq_banded_exact_rescore_and_cross_band_max_page_bytes_guard() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 32;
        // 1,100 rows > 2 bands (`W_band = 512`), each payload = 512 B.
        let batch = make_vector_batch(0, 1100, dim, 512, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = VectorIndexParams::ivf_rq(8, 5, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let query = Float32Array::from(vec![0.25_f32; dim]);

        // 1. Page-size invariance across Banded Exact Rescore (`W_band = 512`):
        //    `page_size = 600` spans Band 0 (512) + Band 1 (88) in ONE page!
        let (banded_small, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[50],
            None,
            Some(8),
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (banded_multi, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[600, 137, 29],
            None,
            Some(8),
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(banded_small.len(), 1100);
        assert_eq!(banded_small, banded_multi);
        let uniq: HashSet<i32> = banded_small.iter().map(|(id, _)| *id).collect();
        assert_eq!(uniq.len(), 1100);

        // 2. Steward Constraint 2 hard regression test:
        //    `page_size = 600` crosses the 512-row band boundary, while `max_page_bytes`
        //    MUST NEVER admit a row from Band 1 that pushes total bytes over the cap!
        //    The cap fits 64 rows (~656 B each), and 64 divides `W_band = 512`, so every
        //    band's last page is full when the next band's first row is tried.
        let (byte_capped, byte_pages, _) = drain_vector_pages(
            &ds,
            &query,
            &[600],
            None,
            Some(8),
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            Some(42_240),
            true,
            None,
        )
        .await;
        assert_eq!(byte_pages, 1100_usize.div_ceil(64));
        assert_eq!(byte_capped, banded_small);

        // 3. Mode 1 (`StrictDistanceOrder`) with quantized `refine_factor` MUST be rejected.
        let mut scanner = ds.scan();
        scanner.nearest("vec", &query, 10).unwrap();
        scanner.refine(8);
        scanner.paginate(
            PageRequest::new(NonZeroUsize::new(10).unwrap())
                .with_vector_ordering_mode(VectorPaginationMode::StrictDistanceOrder),
        );
        let err = scanner
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .err()
            .expect("Mode 1 + quantized refine must be rejected");
        assert!(matches!(
            err,
            MetadataExecutionError::Pagination(PaginationError::Unsupported { .. })
        ));
    }

    #[tokio::test]
    async fn closed_world_rejections_and_query_mismatch_and_hnsw_unsupported() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 16;
        let batch = make_vector_batch(0, 128, dim, 16, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();

        let query1 = Float32Array::from(vec![0.1_f32; dim]);
        let query2 = Float32Array::from(vec![0.9_f32; dim]);

        // 1. Postfilter with a filter is rejected.
        let mut s = ds.scan();
        s.nearest("vec", &query1, 10).unwrap();
        s.filter("tenant = 0").unwrap();
        s.prefilter(false);
        s.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        assert!(matches!(
            s.try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // 2. `total_hits` is rejected for vector search.
        let mut s = ds.scan();
        s.nearest("vec", &query1, 10).unwrap();
        s.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        assert!(matches!(
            s.try_into_stream_with_metadata(
                MetadataRequest::new().track_total_hits(TrackTotalHits::Exact)
            )
            .await,
            Err(MetadataExecutionError::UnsupportedMetadata(_))
        ));

        // 3. Query vector change between pages triggers `QueryMismatch`.
        let mut s1 = ds.scan();
        s1.nearest("vec", &query1, 10).unwrap();
        s1.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        let res1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h1 = res1.metadata_handle();
        let _: Vec<RecordBatch> = res1.try_collect().await.unwrap();
        let tok1 = h1.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s2 = ds.scan();
        s2.nearest("vec", &query2, 10).unwrap();
        s2.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()).with_page_token(&tok1));
        assert!(matches!(
            s2.try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // 4. `IVF_HNSW_SQ` is cleanly rejected in v1 with `PaginationError::Unsupported`.
        let hnsw_params = VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            HnswBuildParams::default(),
            lance_index::vector::sq::builder::SQBuildParams::default(),
        );
        ds.create_index(&["vec"], IndexType::Vector, None, &hnsw_params, true)
            .await
            .unwrap();
        let mut s_hnsw = ds.scan();
        s_hnsw.nearest("vec", &query1, 10).unwrap();
        s_hnsw.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        assert!(matches!(
            s_hnsw
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn row_addr_domain_segments_are_rejected(#[values(false, true)] row_addr_domain: bool) {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 16;
        let batch = make_vector_batch(0, 128, dim, 16, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        if row_addr_domain {
            ds.update_config([(
                crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                "true",
            )])
            .await
            .unwrap();
        }
        let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let query = Float32Array::from(vec![0.1_f32; dim]);
        let mut s = ds.scan();
        s.nearest("vec", &query, 10).unwrap();
        s.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        let res = s
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await;
        if row_addr_domain {
            assert!(matches!(
                res,
                Err(MetadataExecutionError::Pagination(
                    PaginationError::Unsupported { .. }
                ))
            ));
        } else {
            let rows: usize = res
                .unwrap()
                .try_collect::<Vec<RecordBatch>>()
                .await
                .unwrap()
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(rows, 10);
        }
    }

    #[tokio::test]
    async fn deletions_distance_range_dot_negative_distances_and_unprobed_exact_multiple() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 16;
        let batch = make_vector_batch(0, 260, dim, 16, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Delete 20 rows (leaving 240 live rows).
        ds.delete("id >= 100 AND id < 120").await.unwrap();

        // Build IVF_FLAT with 24 partitions (> initial 20 probes -> exercises `active_end < N_eligible`!).
        let params = VectorIndexParams::ivf_flat(24, MetricType::Dot);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // Large positive query vector yields negative Dot distances (`1.0 - dot < 0.0`) on Page 1.
        let query = Float32Array::from(vec![2.0_f32; dim]);
        let (rows_dot, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[19],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(rows_dot.len(), 240);
        assert!(
            rows_dot.iter().any(|(_, d)| *d < 0.0),
            "Dot metric should exercise negative distances on Page 1"
        );
        assert!(
            rows_dot.iter().all(|(id, _)| *id < 100 || *id >= 120),
            "deleted rows must never appear"
        );

        // Verify exact `distance_range` filtering (`lower_bound <= dist < upper_bound`).
        let mut out_range = Vec::new();
        let mut tok: Option<String> = None;
        let lb = rows_dot[20].1;
        let ub = rows_dot[60].1;
        loop {
            let mut req = PageRequest::new(NonZeroUsize::new(7).unwrap());
            if let Some(ref t) = tok {
                req = req.with_page_token(t);
            }
            let mut s = ds.scan();
            s.nearest("vec", &query, 10).unwrap();
            s.distance_range(Some(lb), Some(ub));
            s.paginate(req);
            let res = s
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            let h = res.metadata_handle();
            let batches: Vec<RecordBatch> = res.try_collect().await.unwrap();
            for b in &batches {
                let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                let dists = b
                    .column_by_name(DIST_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>();
                for r in 0..b.num_rows() {
                    let d = dists.value(r);
                    assert!(d >= lb && d < ub);
                    out_range.push((ids.value(r), d));
                }
            }
            tok = h.metadata().unwrap().next_page_token.clone();
            if tok.is_none() {
                break;
            }
        }
        let expected_in_range: HashSet<i32> = rows_dot
            .iter()
            .filter(|(_, d)| *d >= lb && *d < ub)
            .map(|(id, _)| *id)
            .collect();
        let actual_in_range: HashSet<i32> = out_range.iter().map(|(id, _)| *id).collect();
        assert_eq!(actual_in_range, expected_in_range);
    }

    #[tokio::test]
    async fn multi_segment_per_segment_maximum_nprobes_eligibility() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 16;

        // Fragment 0: vectors around 0.0; Fragment 1: vectors around 10.0.
        let b0 = make_vector_batch(0, 128, dim, 8, None);
        let schema = b0.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
            uri,
            None,
        )
        .await
        .unwrap();

        let params = VectorIndexParams::ivf_flat(4, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        // Append second fragment and create a second index segment (incremental optimize).
        let b1 = make_vector_batch(1000, 128, dim, 8, None);
        ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b1)], schema),
            uri,
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();

        // With `maximum_nprobes = 1`, per-segment eligibility ensures BOTH segments
        // contribute 1 partition (neither segment is starved by UUID ordering!).
        let query = Float32Array::from(vec![0.1_f32; dim]);
        let (rows, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[15],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            Some(1),
        )
        .await;
        let has_seg0 = rows.iter().any(|(id, _)| *id < 1000);
        let has_seg1 = rows.iter().any(|(id, _)| *id >= 1000);
        assert!(
            has_seg0 && has_seg1,
            "both segments must contribute when maximum_nprobes=1"
        );
    }

    #[tokio::test]
    async fn cosine_ivf_rq_normalization_and_scale_parity() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 32;
        let batch = make_vector_batch(0, 300, dim, 16, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = VectorIndexParams::ivf_rq(8, 5, MetricType::Cosine);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // Unnormalized query vector (norm != 1.0) MUST still produce valid Cosine distances in [0, 2].
        let query = Float32Array::from(vec![3.5_f32; dim]);
        let (rows_native, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[23],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(rows_native.len(), 300);
        for &(_, d) in &rows_native {
            assert!(
                (-0.05..=2.05).contains(&d),
                "Cosine IVF_RQ native distance {d} out of expected [0, 2] range"
            );
        }

        let (rows_banded, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[23],
            None,
            Some(8),
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(rows_banded.len(), 300);
        for &(_, d) in &rows_banded {
            assert!(
                (-1e-4..=2.0001).contains(&d),
                "Cosine IVF_RQ banded exact distance {d} out of [0, 2] range"
            );
        }
    }

    #[tokio::test]
    async fn cosine_pages_leave_out_zero_vectors() {
        use lance_arrow::FixedSizeListArrayExt;

        init_test_clock();
        let batch = make_vector_batch(0, 64, 16, 0, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let params = VectorIndexParams::with_ivf_sq_params(
            MetricType::Cosine,
            IvfBuildParams::new(1),
            Default::default(),
        );
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        // One stored zero vector, outside the index.
        let row = make_vector_batch(64, 1, 16, 0, None);
        let schema = row.schema();
        let mut columns = row.columns().to_vec();
        columns[2] = Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 16]), 16).unwrap(),
        );
        let row = RecordBatch::try_new(schema.clone(), columns).unwrap();
        ds.append(RecordBatchIterator::new(vec![Ok(row)], schema), None)
            .await
            .unwrap();
        for (value, num_rows) in [(0.0, 0), (1.0, 64)] {
            let query = Float32Array::from(vec![value; 16]);
            // Native index distances, exact distances of index candidates, and a flat scan.
            for (refine_factor, use_index) in [(None, true), (Some(2), true), (None, false)] {
                let mut scanner = ds.scan();
                scanner
                    .nearest("vec", &query, 5)
                    .unwrap()
                    .distance_metric(MetricType::Cosine)
                    .use_index(use_index)
                    .paginate(PageRequest::new(NonZeroUsize::new(100).unwrap()));
                if let Some(factor) = refine_factor {
                    scanner.refine(factor);
                }
                let page = scanner
                    .try_into_stream_with_metadata(MetadataRequest::new())
                    .await
                    .unwrap();
                let handle = page.metadata_handle();
                let batches: Vec<RecordBatch> = page.try_collect().await.unwrap();
                let rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
                assert_eq!(rows, num_rows, "refine={refine_factor:?} index={use_index}");
                assert!(handle.metadata().unwrap().next_page_token.is_none());
            }
        }
    }

    #[tokio::test]
    async fn banded_distance_range_preserves_raw_frontier_rank_across_drained_bands() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 32;
        // 1,200 rows across 40 partitions -> exercises multiple 512-row bands AND expansion checkpoints.
        let batch = make_vector_batch(0, 1200, dim, 8, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();
        let params = VectorIndexParams::ivf_rq(40, 5, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let query = Float32Array::from(vec![0.0_f32; dim]);
        // First collect all banded distances to pick a `distance_range` that drops ~half of Band 0!
        let (all_banded, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[256],
            None,
            Some(4),
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let mut sorted_d: Vec<f32> = all_banded[..512].iter().map(|&(_, d)| d).collect();
        sorted_d.sort_by(f32::total_cmp);
        let lb = sorted_d[256];
        let ub = f32::MAX;

        let drain_with_range = |page_size: usize| {
            let ds = ds.clone();
            let query = query.clone();
            async move {
                let mut out = Vec::new();
                let mut tok: Option<String> = None;
                loop {
                    let mut req = PageRequest::new(std::num::NonZeroUsize::new(page_size).unwrap())
                        .with_vector_ordering_mode(VectorPaginationMode::ProgressiveRelaxed);
                    if let Some(ref t) = tok {
                        req = req.with_page_token(t.clone());
                    }
                    let mut scanner = ds.scan();
                    scanner
                        .nearest("vec", &query, 10)
                        .unwrap()
                        .refine(4)
                        .distance_range(Some(lb), Some(ub))
                        .paginate(req);
                    let res = scanner
                        .try_into_stream_with_metadata(MetadataRequest::new())
                        .await
                        .unwrap();
                    let h = res.metadata_handle();
                    let batches: Vec<RecordBatch> = res.try_collect().await.unwrap();
                    for b in &batches {
                        let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                        let dists = b
                            .column_by_name(DIST_COL)
                            .unwrap()
                            .as_primitive::<Float32Type>();
                        for r in 0..b.num_rows() {
                            out.push((ids.value(r), dists.value(r).to_bits()));
                        }
                    }
                    tok = h.metadata().unwrap().next_page_token.clone();
                    if tok.is_none() {
                        break;
                    }
                }
                out
            }
        };

        // Comparing a page size that lands cleanly on a drained-band survivor count (256)
        // against prime (13) and cross-band (600) must produce bit-identical sequences!
        let seq_13 = drain_with_range(13).await;
        let seq_256 = drain_with_range(256).await;
        let seq_600 = drain_with_range(600).await;
        assert!(!seq_13.is_empty());
        assert_eq!(seq_13, seq_256, "drained-band resume shifted frontier rank");
        assert_eq!(seq_13, seq_600, "cross-band resume shifted frontier rank");
    }

    #[tokio::test]
    async fn ivf_pq_and_ivf_sq_canonical_pagination_and_fingerprint_binding() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri_pq = dir.path().join("pq");
        let uri_sq = dir.path().join("sq");
        let uri_rq = dir.path().join("rq");
        let dim = 32;
        let batch = make_vector_batch(0, 320, dim, 16, None);
        let schema = batch.schema();

        // 1. IVF_PQ pagination page-size invariance.
        let mut ds_pq = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            uri_pq.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let pq_params = VectorIndexParams::ivf_pq(8, 8, 4, MetricType::L2, 10);
        ds_pq
            .create_index(&["vec"], IndexType::Vector, None, &pq_params, true)
            .await
            .unwrap();
        let query = Float32Array::from(vec![0.25_f32; dim]);
        let (pq_17, _, _) = drain_vector_pages(
            &ds_pq,
            &query,
            &[17],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (pq_64, _, _) = drain_vector_pages(
            &ds_pq,
            &query,
            &[64],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(pq_17.len(), 320);
        assert_eq!(pq_17, pq_64);

        // 2. IVF_SQ pagination page-size invariance.
        let mut ds_sq = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            uri_sq.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let sq_params = VectorIndexParams::with_ivf_sq_params(
            MetricType::L2,
            IvfBuildParams::new(8),
            lance_index::vector::sq::builder::SQBuildParams::default(),
        );
        ds_sq
            .create_index(&["vec"], IndexType::Vector, None, &sq_params, true)
            .await
            .unwrap();
        let (sq_19, _, _) = drain_vector_pages(
            &ds_sq,
            &query,
            &[19],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (sq_80, _, _) = drain_vector_pages(
            &ds_sq,
            &query,
            &[80],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(sq_19.len(), 320);
        assert_eq!(sq_19, sq_80);

        // 3. `approx_mode` change AND distinct `Float64` query bits MUST fail with QueryMismatch.
        let mut ds_rq = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri_rq.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let rq_params = VectorIndexParams::ivf_rq(8, 5, MetricType::L2);
        ds_rq
            .create_index(&["vec"], IndexType::Vector, None, &rq_params, true)
            .await
            .unwrap();

        let mut s1 = ds_rq.scan();
        s1.nearest("vec", &query, 10)
            .unwrap()
            .approx_mode(lance_index::vector::ApproxMode::Normal)
            .paginate(PageRequest::new(std::num::NonZeroUsize::new(10).unwrap()));
        let r1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h1 = r1.metadata_handle();
        let _: Vec<RecordBatch> = r1.try_collect().await.unwrap();
        let tok1 = h1.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s2 = ds_rq.scan();
        s2.nearest("vec", &query, 10)
            .unwrap()
            .approx_mode(lance_index::vector::ApproxMode::Fast)
            .paginate(
                PageRequest::new(std::num::NonZeroUsize::new(10).unwrap()).with_page_token(tok1),
            );
        let Err(err) = s2
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!("expected QueryMismatch when approx_mode changes")
        };
        assert!(matches!(
            err,
            MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
        ));

        // Distinct Float64 values that round to the exact same f32 bit pattern on a Float64 column.
        let uri_f64 = dir.path().join("f64");
        let f64_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float64, true)),
                    dim as i32,
                ),
                false,
            ),
        ]));
        let f64_vals: Vec<f64> = (0..(20 * dim)).map(|i| (i as f64) * 0.01).collect();
        let f64_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float64, true)),
                dim as i32,
                Arc::new(arrow_array::Float64Array::from(f64_vals)),
                None,
            )
            .unwrap(),
        );
        let f64_batch = RecordBatch::try_new(
            f64_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20)), f64_arr],
        )
        .unwrap();
        let ds_f64 = Dataset::write(
            RecordBatchIterator::new(vec![Ok(f64_batch)], f64_schema),
            uri_f64.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();

        let q64_a = arrow_array::Float64Array::from(vec![1.0_f64; dim]);
        let q64_b = arrow_array::Float64Array::from(vec![1.0_f64 + 1e-12_f64; dim]);
        assert_eq!(
            (1.0_f64 as f32).to_bits(),
            ((1.0_f64 + 1e-12_f64) as f32).to_bits()
        );
        let mut s3 = ds_f64.scan();
        s3.nearest("vec", &q64_a, 10)
            .unwrap()
            .paginate(PageRequest::new(std::num::NonZeroUsize::new(5).unwrap()));
        let r3 = s3
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h3 = r3.metadata_handle();
        let _: Vec<RecordBatch> = r3.try_collect().await.unwrap();
        let tok3 = h3.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s4 = ds_f64.scan();
        s4.nearest("vec", &q64_b, 10).unwrap().paginate(
            PageRequest::new(std::num::NonZeroUsize::new(5).unwrap()).with_page_token(tok3),
        );
        let Err(err64) = s4
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!("expected QueryMismatch when Float64 query changes in lower bits")
        };
        assert!(matches!(
            err64,
            MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn search_effort_one_probes_all_eligible_partitions_on_page_one() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 16;
        // 480 rows across 48 partitions (> 30 default scaled probes at checkpoint 0).
        let batch = make_vector_batch(0, 480, dim, 8, None);
        let schema = batch.schema();
        let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();
        let params = VectorIndexParams::ivf_flat(48, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let query = Float32Array::from(vec![0.1_f32; dim]);
        let mut scanner = ds.scan();
        scanner
            .nearest("vec", &query, 10)
            .unwrap()
            .search_effort(1.0)
            .unwrap()
            .paginate(
                PageRequest::new(std::num::NonZeroUsize::new(20).unwrap())
                    .with_vector_ordering_mode(VectorPaginationMode::StrictDistanceOrder),
            );
        let res = scanner
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h = res.metadata_handle();
        let _: Vec<RecordBatch> = res.try_collect().await.unwrap();
        let tok = h.metadata().unwrap().next_page_token.clone().unwrap();
        let decoded = decode_page_token(&tok).unwrap().unwrap();
        match decoded.cursor {
            crate::dataset::scanner::CursorState::VectorFrontier(cur) => {
                assert_eq!(
                    cur.active_end, 48,
                    "search_effort(1.0) must include all 48 eligible partitions on Page 1"
                );
            }
            other => panic!("expected VectorFrontier cursor, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn stable_row_id_overlay_replay_delivers_updated_rows_without_skips() {
        use crate::dataset::WriteDestination;
        use crate::dataset::transaction::{DataOverlayGroup, Operation};
        use arrow_array::ArrayRef;
        use lance_file::writer::FileWriterOptions;
        use lance_io::utils::CachedFileSize;
        use lance_table::format::DataFile;
        use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
        use roaring::RoaringBitmap;

        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim = 8;
        let query_vec = vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let far_vec = vec![0.0_f32, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));
        let mut flat_vecs = Vec::with_capacity(64 * dim);
        for id in 0..64i32 {
            if id == 35 {
                flat_vecs.extend_from_slice(&query_vec);
            } else {
                flat_vecs.push(0.0);
                flat_vecs.push((id + 1) as f32);
                flat_vecs.extend(std::iter::repeat_n(0.0_f32, dim - 2));
            }
        }
        let vec_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                Arc::new(Float32Array::from(flat_vecs)),
                None,
            )
            .unwrap(),
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..64)), vec_arr],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: 32,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // Commit overlay on fragment 1 (offsets 3 -> id=35 moved to `far`, offset 8 -> id=40 moved to `query`).
        let read_version = ds.version().version;
        let overlay_schema = ds.schema().project_by_ids(&[1], true);
        let filename = "vec_overlay.lance".to_owned();
        let path = ds
            .table_state
            .base
            .clone()
            .join("data")
            .join(filename.as_str());
        let obj_writer = ds.table_state.storage.create(&path).await.unwrap();
        let file_version = ds.manifest.data_storage_format.lance_file_format();
        let mut writer = lance_file::versions::create_writer(
            file_version,
            obj_writer,
            overlay_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        let mut ov_vals = Vec::with_capacity(2 * dim);
        ov_vals.extend_from_slice(&far_vec);
        ov_vals.extend_from_slice(&query_vec);
        let ov_col: ArrayRef = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                Arc::new(Float32Array::from(ov_vals)),
                None,
            )
            .unwrap(),
        );
        writer.write_column(0, ov_col).await.unwrap();
        let summary = writer.finish().await.unwrap();
        let mut data_file = DataFile::new_unstarted(filename, file_version);
        data_file.fields = writer
            .field_id_to_column_indices()
            .iter()
            .map(|(fid, _)| *fid as i32)
            .collect::<Vec<_>>()
            .into();
        data_file.column_indices = writer
            .field_id_to_column_indices()
            .iter()
            .map(|(_, cidx)| *cidx as i32)
            .collect::<Vec<_>>()
            .into();
        data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
        let overlay = DataOverlayFile {
            data_file,
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([3, 8])),
            committed_version: 0,
        };
        let ds = Dataset::commit(
            WriteDestination::Dataset(Arc::new(ds)),
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 1,
                    overlays: vec![overlay],
                }],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();

        let query = Float32Array::from(query_vec);
        let drain_ids = |page_size: usize| {
            let ds = ds.clone();
            let query = query.clone();
            async move {
                let mut out = Vec::new();
                let mut tok: Option<String> = None;
                loop {
                    let mut req = PageRequest::new(std::num::NonZeroUsize::new(page_size).unwrap());
                    if let Some(ref t) = tok {
                        req = req.with_page_token(t.clone());
                    }
                    let mut s = ds.scan();
                    s.nearest("vec", &query, 10).unwrap().paginate(req);
                    let r = s
                        .try_into_stream_with_metadata(MetadataRequest::new())
                        .await
                        .unwrap();
                    let h = r.metadata_handle();
                    let batches: Vec<RecordBatch> = r.try_collect().await.unwrap();
                    for b in &batches {
                        let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                        let dists = b
                            .column_by_name(DIST_COL)
                            .unwrap()
                            .as_primitive::<Float32Type>();
                        for i in 0..b.num_rows() {
                            out.push((ids.value(i), dists.value(i)));
                        }
                    }
                    tok = h.metadata().unwrap().next_page_token.clone();
                    if tok.is_none() {
                        break;
                    }
                }
                out
            }
        };

        let seq_7 = drain_ids(7).await;
        let seq_64 = drain_ids(64).await;
        assert_eq!(
            seq_7.len(),
            64,
            "stable-ID overlay replay must not drop rows"
        );
        assert_eq!(seq_7, seq_64);
        assert_eq!(seq_7[0].0, 40, "overlay row id=40 must rank first");
        assert!(seq_7[0].1 < 1e-6);
        assert_eq!(
            seq_7.last().unwrap().0,
            35,
            "overlay row id=35 moved to `far` must rank last"
        );
    }

    #[tokio::test]
    async fn exact_catchup_exhaustion_preserves_page_size_invariance() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dim: usize = 2;

        // Build 44 well-separated 2D clusters with exact row counts:
        // - 20 nearest clusters (centroid x = 1..=20): 25 rows × 16 + 28 rows × 4 = 512 rows,
        //   all placed at radius ~30 around their centroid so distance to query (0, 0) is ~900.
        // - 4 next clusters (centroid x = 21..=24): 128 rows × 4 = 512 rows, distance ~576.
        // - 8 next clusters (centroid x = 25..=32): 16 rows × 8 = 128 rows, distance ~625.
        // - 12 outer clusters (centroid x = 33..=44): 16 rows × 12 = 192 rows, distance ~324.
        // Using 2D points clustered tightly around 44 distinct centroids on the x-axis ensures
        // partitions 0..20 drain at exact checkpoint 512, partitions 20..24 drain at exact
        // catch-up checkpoint 1024, and page_size=1024 vs 1025 MUST match bit-for-bit!
        let mut ids = Vec::new();
        let mut vecs = Vec::new();
        let mut next_id = 0i32;

        // 44 distinct centroids placed on well-separated rays in 2D:
        // - 20 nearest clusters (centroid r = 360, radial spread [340..380], total = 512 rows):
        //   centroid_dist ≈ 129,600, tail row distance up to 380² = 144,400 (`c_main`).
        // - 4 catch-up clusters (centroid r = 370, tight spread, total = 512 rows):
        //   centroid_dist ≈ 136,900 (> 129,600), max row distance ≈ 136,900 < `c_main`!
        //   Drains catch-up at exact emitted=1024 while `c_out < c_main`.
        // - 20 outer clusters (centroid r = 420..500, total = 320 rows).
        for c in 0..20 {
            let count = if c < 16 { 25 } else { 28 }; // 16*25 + 4*28 = 512
            let angle = (c as f32) * (std::f32::consts::TAU / 20.0);
            for k in 0..count {
                ids.push(next_id);
                next_id += 1;
                let frac = (k as f32) / ((count - 1) as f32) - 0.5; // [-0.5, +0.5]
                let r = 360.0 + frac * 40.0; // [340.0, 380.0], mean = 360.0
                vecs.push(r * angle.cos());
                vecs.push(r * angle.sin());
            }
        }
        for c in 0..4 {
            let angle = (c as f32) * (std::f32::consts::TAU / 4.0) + 0.15;
            for k in 0..128 {
                ids.push(next_id);
                next_id += 1;
                let r = 370.0 + (k as f32) * 1e-3;
                vecs.push(r * angle.cos());
                vecs.push(r * angle.sin());
            }
        }
        for c in 0..20 {
            let angle = (c as f32) * (std::f32::consts::TAU / 20.0) + 0.08;
            let r_base = if c < 8 { 460.0 } else { 520.0 };
            for k in 0..16 {
                ids.push(next_id);
                next_id += 1;
                let r = r_base + (k as f32) * 1e-2;
                vecs.push(r * angle.cos());
                vecs.push(r * angle.sin());
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tenant", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let n = ids.len();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(vec![0i32; n])),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        dim as i32,
                        Arc::new(Float32Array::from(vecs)),
                        None,
                    )
                    .unwrap(),
                ),
                Arc::new(StringArray::from(vec!["p"; n])),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();
        let params = VectorIndexParams::ivf_flat(44, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let query = Float32Array::from(vec![0.0_f32, 0.0_f32]);
        let (seq_1024, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[1024],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (seq_1025, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[1025],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (seq_512, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[512],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (seq_513, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[513],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        let (seq_13, _, _) = drain_vector_pages(
            &ds,
            &query,
            &[13],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;

        assert_eq!(seq_1024.len(), n);
        assert_eq!(seq_1024, seq_1025);
        assert_eq!(seq_1024, seq_512);
        assert_eq!(seq_1024, seq_513);
        assert_eq!(seq_1024, seq_13);
    }

    #[tokio::test]
    async fn explicit_index_segments_scope_mismatch_and_flat_system_column_predicates() {
        init_test_clock();
        let dir = tempdir().unwrap();
        let uri_seg = dir.path().join("seg_scope");
        let uri_sys = dir.path().join("sys_cols");
        let dim = 16;

        // 1. Explicit segment scope vs automatic selection with an appended unindexed fragment.
        let b0 = make_vector_batch(0, 128, dim, 8, None);
        let schema = b0.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
            uri_seg.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let params = VectorIndexParams::ivf_flat(4, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let seg_uuid = ds.load_indices().await.unwrap()[0].uuid;

        // Append an unindexed fragment.
        let b1 = make_vector_batch(1000, 32, dim, 8, None);
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b1)], schema.clone()),
            uri_seg.to_str().unwrap(),
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let query = Float32Array::from(vec![0.1_f32; dim]);
        let mut s_auto = ds.scan();
        s_auto
            .nearest("vec", &query, 10)
            .unwrap()
            .paginate(PageRequest::new(std::num::NonZeroUsize::new(10).unwrap()));
        let r_auto = s_auto
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h_auto = r_auto.metadata_handle();
        let _: Vec<RecordBatch> = r_auto.try_collect().await.unwrap();
        let tok_auto = h_auto.metadata().unwrap().next_page_token.clone().unwrap();

        let mut s_explicit = ds.scan();
        s_explicit
            .nearest("vec", &query, 10)
            .unwrap()
            .with_index_segments(vec![seg_uuid])
            .unwrap()
            .paginate(
                PageRequest::new(std::num::NonZeroUsize::new(10).unwrap())
                    .with_page_token(tok_auto),
            );
        let Err(err_scope) = s_explicit
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!(
                "switching between automatic and explicit segment selection must fail with QueryMismatch"
            )
        };
        assert!(matches!(
            err_scope,
            MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
        ));

        // 2. Flat fallback with system-column prefilter predicates (`_rowaddr`, `_rowid`, `_row_created_at_version`).
        let b_flat = make_vector_batch(0, 30, dim, 8, None);
        let ds_flat = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b_flat)], schema),
            uri_sys.to_str().unwrap(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        for (pred, expected_rows) in [
            ("_rowaddr > 0", 29usize),
            ("_rowid >= 5", 25usize),
            ("_row_created_at_version >= 1", 30usize),
            ("_row_last_updated_at_version >= 1", 30usize),
        ] {
            let (rows, _, _) = drain_vector_pages(
                &ds_flat,
                &query,
                &[7],
                Some(pred),
                None,
                VectorPaginationMode::StrictDistanceOrder,
                None,
                None,
                false,
                None,
            )
            .await;
            assert_eq!(
                rows.len(),
                expected_rows,
                "flat fallback filter `{pred}` returned wrong row count"
            );
        }
    }

    #[tokio::test]
    async fn explicit_definition_only_segment_empty_scope_and_nested_vector_columns() {
        use arrow_array::StructArray;
        use arrow_buffer::NullBuffer;

        init_test_clock();
        let dir = tempdir().unwrap();
        let uri_def = dir.path().join("def_only");
        let uri_nested = dir.path().join("nested_vec");
        let dim = 16;

        // 1. Untrained 8-bit IVF_PQ on 100 rows creates a definition-only segment.
        //    Explicitly selecting that segment MUST return 0 rows (not full-table rows!).
        let b_small = make_vector_batch(0, 100, dim, 8, None);
        let schema_small = b_small.schema();
        let mut ds_def = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b_small)], schema_small),
            uri_def.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let pq_untrained = VectorIndexParams::ivf_pq(2, 8, 4, MetricType::L2, 10);
        ds_def
            .create_index(&["vec"], IndexType::Vector, None, &pq_untrained, true)
            .await
            .unwrap();
        let def_uuid = ds_def.load_indices().await.unwrap()[0].uuid;

        let query = Float32Array::from(vec![0.1_f32; dim]);
        let mut s_explicit = ds_def.scan();
        s_explicit
            .nearest("vec", &query, 10)
            .unwrap()
            .with_index_segments(vec![def_uuid])
            .unwrap()
            .paginate(PageRequest::new(std::num::NonZeroUsize::new(10).unwrap()));
        let r_explicit = s_explicit
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h_explicit = r_explicit.metadata_handle();
        let explicit_batches: Vec<RecordBatch> = r_explicit.try_collect().await.unwrap();
        let explicit_rows: usize = explicit_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(
            explicit_rows, 0,
            "explicitly selecting a definition-only segment must return 0 rows"
        );
        assert!(h_explicit.metadata().unwrap().next_page_token.is_none());

        // Automatic selection (no `with_index_segments`) still falls back to all 100 rows.
        let (auto_rows, _, _) = drain_vector_pages(
            &ds_def,
            &query,
            &[25],
            None,
            None,
            VectorPaginationMode::ProgressiveRelaxed,
            None,
            None,
            true,
            None,
        )
        .await;
        assert_eq!(auto_rows.len(), 100);

        // 2. Nested struct vector column `data.embedding` with parent struct NULLs:
        //    both `use_index(false)` flat scoring AND `IVF_PQ + refine(2)` banded exact rescore
        //    must resolve `data.embedding` and drop parent-null rows cleanly.
        let num_rows = 320usize;
        let emb_field = Arc::new(Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ));
        let struct_field = Arc::new(Field::new(
            "data",
            DataType::Struct(vec![emb_field.clone()].into()),
            true,
        ));
        let nested_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            (*struct_field).clone(),
        ]));
        let mut flat_vals = Vec::with_capacity(num_rows * dim);
        let mut parent_valid = Vec::with_capacity(num_rows);
        let mut expected_non_null = 0usize;
        for i in 0..num_rows {
            // Every 10th row has parent `data = NULL` (even though underlying child array has finite floats!).
            let is_valid = i % 10 != 0;
            parent_valid.push(is_valid);
            if is_valid {
                expected_non_null += 1;
            }
            for d in 0..dim {
                flat_vals.push((i as f32) * 0.01 + (d as f32) * 0.001);
            }
        }
        let emb_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                Arc::new(Float32Array::from(flat_vals)),
                None,
            )
            .unwrap(),
        );
        let struct_arr = Arc::new(StructArray::new(
            vec![emb_field].into(),
            vec![emb_arr],
            Some(NullBuffer::from(parent_valid)),
        ));
        let nested_batch = RecordBatch::try_new(
            nested_schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
                struct_arr,
            ],
        )
        .unwrap();
        let mut ds_nested = Dataset::write(
            RecordBatchIterator::new(vec![Ok(nested_batch)], nested_schema),
            uri_nested.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let pq_nested = VectorIndexParams::ivf_pq(4, 8, 4, MetricType::L2, 10);
        ds_nested
            .create_index(
                &["data.embedding"],
                IndexType::Vector,
                None,
                &pq_nested,
                true,
            )
            .await
            .unwrap();

        let drain_nested = |use_index: bool, refine: Option<u32>, page_size: usize| {
            let ds = ds_nested.clone();
            let query = query.clone();
            async move {
                let mut out = Vec::new();
                let mut tok: Option<String> = None;
                loop {
                    let mut req = PageRequest::new(std::num::NonZeroUsize::new(page_size).unwrap());
                    if let Some(ref t) = tok {
                        req = req.with_page_token(t.clone());
                    }
                    let mut s = ds.scan();
                    s.nearest("data.embedding", &query, 10)
                        .unwrap()
                        .use_index(use_index);
                    if let Some(rf) = refine {
                        s.refine(rf);
                    }
                    s.paginate(req);
                    let r = s
                        .try_into_stream_with_metadata(MetadataRequest::new())
                        .await
                        .unwrap();
                    let h = r.metadata_handle();
                    let batches: Vec<RecordBatch> = r.try_collect().await.unwrap();
                    for b in &batches {
                        let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                        let dists = b
                            .column_by_name(DIST_COL)
                            .unwrap()
                            .as_primitive::<Float32Type>();
                        for i in 0..b.num_rows() {
                            out.push((ids.value(i), dists.value(i)));
                        }
                    }
                    tok = h.metadata().unwrap().next_page_token.clone();
                    if tok.is_none() {
                        break;
                    }
                }
                out
            }
        };

        // Flat scan on nested vector column must skip all parent-null rows (`id % 10 == 0`).
        let flat_7 = drain_nested(false, None, 7).await;
        let flat_50 = drain_nested(false, None, 50).await;
        assert_eq!(flat_7.len(), expected_non_null);
        assert_eq!(flat_7, flat_50);
        assert!(flat_7.iter().all(|(id, _)| *id % 10 != 0));

        // Indexed IVF_PQ + Banded Exact Rescore (`refine(2)`) on nested vector column.
        let refined_11 = drain_nested(true, Some(2), 11).await;
        let refined_64 = drain_nested(true, Some(2), 64).await;
        assert_eq!(refined_11.len(), expected_non_null);
        assert_eq!(refined_11, refined_64);
        assert!(refined_11.iter().all(|(id, _)| *id % 10 != 0));
    }

    #[tokio::test]
    async fn vector_pagination_float64_large_offset_precision_flat_and_ivf_flat() {
        use arrow_array::Float64Array;
        use lance_arrow::FixedSizeListArrayExt;

        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir
            .path()
            .join("f64_precision")
            .to_string_lossy()
            .to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 1),
                false,
            ),
        ]));
        // Row 0: 100_000_000.0 (dist 0.0), Row 1: 100_000_001.0 (dist 1.0),
        // Row 2: 100_000_002.0 (dist 4.0). All three round to the exact same f32!
        let vals = Float64Array::from(vec![
            100_000_000.0_f64,
            100_000_001.0_f64,
            100_000_002.0_f64,
        ]);
        let vec_col = FixedSizeListArray::try_new_from_values(vals, 1).unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(vec_col)],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();

        let query = Float64Array::from(vec![100_000_000.0_f64]);

        // 1. Flat unindexed pagination with distance_range [0.5, 1.5) must return ONLY row 1 (dist 1.0).
        let mut s = ds.scan();
        s.nearest("vec", &query, 10)
            .unwrap()
            .distance_range(Some(0.5), Some(1.5))
            .use_index(false);
        s.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        let r = s
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h = r.metadata_handle();
        let batches: Vec<RecordBatch> = r.try_collect().await.unwrap();
        let flat_rows: Vec<(i32, f32)> = batches
            .iter()
            .flat_map(|b| {
                let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                let dists = b
                    .column_by_name(DIST_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>();
                (0..b.num_rows()).map(move |i| (ids.value(i), dists.value(i)))
            })
            .collect();
        assert_eq!(flat_rows, vec![(1, 1.0_f32)]);
        assert!(h.metadata().unwrap().next_page_token.is_none());

        // 2. Indexed IVF_FLAT on Float64 must also preserve exact f64 subtraction precision.
        let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
        ds.create_index(&["vec"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let mut s_idx = ds.scan();
        s_idx
            .nearest("vec", &query, 10)
            .unwrap()
            .distance_range(Some(0.5), Some(1.5));
        s_idx.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        let r_idx = s_idx
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h_idx = r_idx.metadata_handle();
        let batches_idx: Vec<RecordBatch> = r_idx.try_collect().await.unwrap();
        let idx_rows: Vec<(i32, f32)> = batches_idx
            .iter()
            .flat_map(|b| {
                let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                let dists = b
                    .column_by_name(DIST_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>();
                (0..b.num_rows()).map(move |i| (ids.value(i), dists.value(i)))
            })
            .collect();
        assert_eq!(idx_rows, vec![(1, 1.0_f32)]);
        assert!(h_idx.metadata().unwrap().next_page_token.is_none());

        // 3. Float64 Cosine self-match on [1.0, 5.0] with distance_range [0.0, 1.0) must not
        // drop the exact match due to negative rounding error (-2.22e-16).
        let cos_uri = dir
            .path()
            .join("f64_cosine_self_match")
            .to_string_lossy()
            .to_string();
        let cos_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 2),
                false,
            ),
        ]));
        let cos_vals = Float64Array::from(vec![1.0_f64, 5.0_f64, -1.0_f64, -5.0_f64]);
        let cos_vec_col = FixedSizeListArray::try_new_from_values(cos_vals, 2).unwrap();
        let cos_batch = RecordBatch::try_new(
            cos_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(cos_vec_col),
            ],
        )
        .unwrap();
        let cos_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(cos_batch)], cos_schema),
            &cos_uri,
            None,
        )
        .await
        .unwrap();
        let cos_query = Float64Array::from(vec![1.0_f64, 5.0_f64]);
        let mut s_cos = cos_ds.scan();
        s_cos
            .nearest("vec", &cos_query, 10)
            .unwrap()
            .distance_metric(MetricType::Cosine)
            .distance_range(Some(0.0), Some(1.0))
            .use_index(false);
        s_cos.paginate(PageRequest::new(NonZeroUsize::new(10).unwrap()));
        let r_cos = s_cos
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let batches_cos: Vec<RecordBatch> = r_cos.try_collect().await.unwrap();
        let cos_rows: Vec<(i32, f32)> = batches_cos
            .iter()
            .flat_map(|b| {
                let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                let dists = b
                    .column_by_name(DIST_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>();
                (0..b.num_rows()).map(move |i| (ids.value(i), dists.value(i)))
            })
            .collect();
        assert_eq!(cos_rows, vec![(0, 0.0_f32)]);
    }

    #[tokio::test]
    async fn vector_pagination_multisegment_progressive_honors_per_segment_minimum_nprobes_page_one()
     {
        use crate::dataset::WriteMode;
        use lance_arrow::FixedSizeListArrayExt;

        init_test_clock();
        let dir = tempdir().unwrap();
        let uri = dir
            .path()
            .join("multiseg_min_nprobes")
            .to_string_lossy()
            .to_string();
        let dim = 2usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
        ]));

        // Segment A: 50 distinct clusters at x in [10.0, 59.0] (50 partitions, 200 rows).
        // Every centroid in Segment A has squared L2 distance in [100, 3481] to query [0.0, 0.0],
        // so all 40 globally nearest centroids fall in Segment A.
        let mut ids_a = Vec::new();
        let mut vals_a = Vec::new();
        let mut id = 0i32;
        for c in 0..50 {
            let cx = 10.0_f32 + c as f32;
            for j in 0..4 {
                ids_a.push(id);
                id += 1;
                vals_a.push(cx + (j as f32) * 0.01);
                vals_a.push(0.0_f32);
            }
        }
        let batch_a = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids_a)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(vals_a), dim as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch_a)], schema.clone()),
            &uri,
            None,
        )
        .await
        .unwrap();
        let frag_a = ds.fragments()[0].id as u32;

        // Segment B (appended separate index segment): 1 partition whose centroid sits far
        // from [0, 0] (~x = 1000.0, dist ~ 1_000_000 >> all 50 Segment A centroids!),
        // PLUS one exact match row `id = 9999` at [0.0, 0.0] (dist = 0.0 << every Segment A row!).
        let mut ids_b = Vec::new();
        let mut vals_b = Vec::new();
        ids_b.push(9999);
        vals_b.push(0.0_f32);
        vals_b.push(0.0_f32);
        for j in 0..50 {
            ids_b.push(10_000 + j);
            vals_b.push(1000.0_f32 + (j as f32) * 0.01);
            vals_b.push(0.0_f32);
        }
        let batch_b = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids_b)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(Float32Array::from(vals_b), dim as i32)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch_b)], schema),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let frag_b = ds.fragments()[1].id as u32;

        let params_a =
            VectorIndexParams::with_ivf_flat_params(MetricType::L2, IvfBuildParams::new(50));
        let seg_a =
            crate::index::CreateIndexBuilder::new(&mut ds, &["vec"], IndexType::Vector, &params_a)
                .name("vec_idx".into())
                .fragments(vec![frag_a])
                .execute_uncommitted()
                .await
                .unwrap();
        let params_b =
            VectorIndexParams::with_ivf_flat_params(MetricType::L2, IvfBuildParams::new(1));
        let seg_b =
            crate::index::CreateIndexBuilder::new(&mut ds, &["vec"], IndexType::Vector, &params_b)
                .name("vec_idx".into())
                .fragments(vec![frag_b])
                .execute_uncommitted()
                .await
                .unwrap();
        ds.commit_existing_index_segments("vec_idx", "vec", vec![seg_a, seg_b])
            .await
            .unwrap();
        let segs = ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(segs.len(), 2, "expected two distinct IVF segments");

        // Progressive mode with minimum_nprobes(1), no maximum, search_effort(0.5):
        // Even with max_results = page_size = 1, Page 1 MUST probe Segment B's nearest
        // centroid and return exact match id=9999!
        let query = Float32Array::from(vec![0.0_f32, 0.0_f32]);
        for (page_size, max_results) in [(1usize, Some(1usize)), (5usize, None)] {
            let mut s = ds.scan();
            s.nearest("vec", &query, 10)
                .unwrap()
                .minimum_nprobes(1)
                .search_effort(0.5)
                .unwrap();
            let mut req = PageRequest::new(NonZeroUsize::new(page_size).unwrap())
                .with_vector_ordering_mode(VectorPaginationMode::ProgressiveRelaxed);
            if let Some(cap) = max_results {
                req = req.with_max_results(cap);
            }
            s.paginate(req);
            let r = s
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            let h = r.metadata_handle();
            let batches: Vec<RecordBatch> = r.try_collect().await.unwrap();
            let page1_ids: Vec<i32> = batches
                .iter()
                .flat_map(|b| {
                    let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                    (0..b.num_rows()).map(move |i| ids.value(i))
                })
                .collect();
            assert_eq!(page1_ids.len(), page_size);
            assert_eq!(
                page1_ids[0], 9999,
                "Segment B's exact match must be returned on Page 1 via per-segment minimum_nprobes(1)"
            );
            if max_results == Some(1) {
                assert!(h.metadata().unwrap().next_page_token.is_none());
            }
        }
    }

    #[tokio::test]
    async fn test_vector_pagination_with_vector_index_name() {
        init_test_clock();
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![
                1.9_f32, 0.2, 0.0, 0.0, // id 0: closest by L2
                10.0, 0.0, 0.0, 0.0, // id 1: closest by Cosine (angle 0)
                0.0, 5.0, 0.0, 0.0, // id 2
                0.0, 0.0, 5.0, 0.0, // id 3
            ]),
            4,
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vec", vectors.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let dir = tempdir().unwrap();
        let uri = dir.path().to_str().unwrap().to_owned();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        let ivf = IvfBuildParams::new(1);
        ds.create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx_l2".into()),
            &VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf.clone()),
            false,
        )
        .await
        .unwrap();
        ds.create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx_cos".into()),
            &VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf),
            false,
        )
        .await
        .unwrap();

        let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);
        let mut s = ds.scan();
        s.project(&["id"]).unwrap();
        s.nearest("vec", &query, 4)
            .unwrap()
            .nprobes(1)
            .with_vector_index_name("idx_cos")
            .unwrap();
        s.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let r = s
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h = r.metadata_handle();
        let batches: Vec<RecordBatch> = r.try_collect().await.unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                let col = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                (0..b.num_rows()).map(move |i| col.value(i))
            })
            .collect();
        assert_eq!(
            ids[0], 1,
            "expected Cosine neighbor id=1 first, got {ids:?}"
        );
        let token = h
            .metadata()
            .unwrap()
            .next_page_token
            .clone()
            .expect("expected continuation token");

        // Continuing with the same named index succeeds and returns the remaining rows.
        let mut s2 = ds.scan();
        s2.project(&["id"]).unwrap();
        s2.nearest("vec", &query, 4)
            .unwrap()
            .nprobes(1)
            .with_vector_index_name("idx_cos")
            .unwrap();
        s2.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_page_token(token.clone()));
        let page2: Vec<RecordBatch> = s2
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let page2_rows: usize = page2.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(page2_rows, 2);

        // Reusing the token against a different vector index name fails fingerprint validation.
        let mut s_mismatch = ds.scan();
        s_mismatch.project(&["id"]).unwrap();
        s_mismatch
            .nearest("vec", &query, 4)
            .unwrap()
            .nprobes(1)
            .with_vector_index_name("idx_l2")
            .unwrap();
        s_mismatch.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_page_token(token));
        let Err(err) = s_mismatch
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!("expected cursor fingerprint mismatch")
        };
        assert!(
            matches!(
                err,
                MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
            ),
            "{err:?}"
        );

        // Even when naming the default first index (`idx_l2`), continuing without
        // `with_vector_index_name` fails fingerprint validation.
        let mut s_default_named = ds.scan();
        s_default_named.project(&["id"]).unwrap();
        s_default_named
            .nearest("vec", &query, 4)
            .unwrap()
            .nprobes(1)
            .with_vector_index_name("idx_l2")
            .unwrap();
        s_default_named.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let r_l2 = s_default_named
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let h_l2 = r_l2.metadata_handle();
        let _: Vec<RecordBatch> = r_l2.try_collect().await.unwrap();
        let l2_token = h_l2
            .metadata()
            .unwrap()
            .next_page_token
            .clone()
            .expect("expected continuation token for idx_l2");

        let mut s_unnamed = ds.scan();
        s_unnamed.project(&["id"]).unwrap();
        s_unnamed.nearest("vec", &query, 4).unwrap().nprobes(1);
        s_unnamed
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_page_token(l2_token));
        let Err(err) = s_unnamed
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!("expected cursor fingerprint mismatch between named and unnamed scans")
        };
        assert!(
            matches!(
                err,
                MetadataExecutionError::Pagination(PaginationError::QueryMismatch { .. })
            ),
            "{err:?}"
        );

        // Paginated scans reject use_index(false) and missing index names with with_vector_index_name.
        let mut s_no_index = ds.scan();
        s_no_index
            .nearest("vec", &query, 4)
            .unwrap()
            .use_index(false)
            .with_vector_index_name("idx_cos")
            .unwrap();
        s_no_index.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let Err(err) = s_no_index
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!("expected use_index=false error on paginated scan")
        };
        assert!(
            matches!(
                &err,
                MetadataExecutionError::Execution(crate::Error::InvalidInput { .. })
            ) && err.to_string().contains("use_index=false"),
            "{err:?}"
        );

        let mut s_missing = ds.scan();
        s_missing
            .nearest("vec", &query, 4)
            .unwrap()
            .with_vector_index_name("missing_idx")
            .unwrap();
        s_missing.paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
        let Err(err) = s_missing
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
        else {
            panic!("expected missing index error on paginated scan")
        };
        assert!(
            matches!(
                &err,
                MetadataExecutionError::Execution(crate::Error::InvalidInput { .. })
            ) && err.to_string().contains("missing_idx"),
            "{err:?}"
        );
    }
}
