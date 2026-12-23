// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cost-based high-selectivity direct exact take (`O6A`) for prefiltered IVF ANN.
//!
//! When an exact prefilter leaves very few surviving rows whose physical row
//! addresses are sufficiently clustered (relative to the guaranteed cold Wave-1
//! IVF partition reads), reading the surviving vectors directly and computing
//! exact distances avoids an IVF partition GET storm while delivering 100% exact
//! recall.

use std::collections::BinaryHeap;
use std::sync::Arc;

use arrow::datatypes::{ArrowPrimitiveType, Float16Type, Float32Type, Float64Type, UInt64Type};
use arrow_array::cast::AsArray;
use arrow_array::{Array, Float32Array, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::DataType;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use lance_arrow::RecordBatchExt;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::IndexType;
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::vector::flat::compute_distance;
use lance_index::vector::graph::OrderedFloat;
use lance_index::vector::{DIST_COL, Query, VectorIndex};
use lance_linalg::distance::DistanceType;
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;
use num_traits::Float;
use uuid::Uuid;

use super::{AnnIndexMetrics, KNN_INDEX_SCHEMA, check_segment_contract};
use crate::Dataset;
use crate::dataset::{ProjectionRequest, TakeBuilder};
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::details::vector_index_distance_scales;
use crate::index::vector::ivf::VectorQueryContract;
use crate::index::vector::utils::infer_vector_element_type;

pub(super) const DIRECT_TAKE_ROWS_METRIC: &str = "direct_take_rows";

/// Hard upper bound on surviving rows eligible for direct take (bounds take memory and CPU).
pub(super) const MAX_DIRECT_TAKE_ROWS: usize = 4_096;

/// Hard upper bound on total vector payload bytes read by direct take (`4 MiB`).
/// Keeps direct-take memory and S3 transfer tightly bounded (up to 1,024 1024-dim f32
/// vectors) so partially warm mid-sized filters (`M = 2000`, `8 MiB`) never regress
/// against parallel IVF partition reads.
pub(super) const MAX_DIRECT_TAKE_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound on distinct data fragments touched by surviving rows (`F_surv`).
/// Beyond 4 fragments, cold fragment metadata GETs (`6 * F_surv + R >= 35`) cannot
/// cleanly beat Wave-1 IVF by the `2.0x` safety margin; rejecting on the 5th fragment
/// entry via [`mask_has_bounded_fragments`] before any cardinality scan (`max_len()` /
/// `allow.len()`) ensures scattered filters perform zero per-segment `AutoProbePolicy`
/// or cache residency work.
pub(super) const MAX_DIRECT_TAKE_FRAGMENTS: usize = 4;

/// Matches `lance-io`'s `CLOUD_BURST_COALESCE_MAX_SPAN` (`1 MiB`) so the cost model
/// never over-estimates range coalescing on cloud object storage.
const SCHEDULER_MAX_COALESCE_SPAN_BYTES: u64 = 1024 * 1024;

/// Cold Lance v2 fragment open/footer/column/page-table metadata GETs per touched
/// fragment, calibrated against real 10M S3 Standard & S3 Express telemetry
/// (`actual_take_gets == 6 * F_surv + R_coalesced` within ±1 GET across M=50..2000).
const METADATA_GETS_PER_FRAGMENT: usize = 6;

/// Default `Scanner::nearest` search effort; explicit non-default caller values bypass O6A.
const DEFAULT_SEARCH_EFFORT: f64 = 0.5;

/// Cost model constants for comparing direct exact take against guaranteed Wave-1 IVF work.
///
/// Expressed in cold object-store GET equivalents (1.0 == 1 cold GET).
#[derive(Debug, Clone, Copy)]
pub(super) struct DirectTakeCostConfig {
    /// Multiplicative safety margin requiring direct take to beat IVF cleanly.
    pub safety_margin: f64,
    /// Transfer bytes equivalent to 1 cold object-store GET (e.g. 2 MiB on S3).
    pub bytes_per_get_equiv: f64,
    /// Per-row CPU scoring overhead of direct take in GET equivalents.
    pub cpu_cost_per_take_row: f64,
    /// Cost of one already-cached (RAM-resident) IVF partition probe in GET equivalents.
    /// Kept small so warm-IVF / cold-data queries NEVER regress to cold S3 data takes.
    pub warm_probe_get_equiv: f64,
    /// Per-row CPU cost of scanning a cached IVF partition in GET equivalents.
    pub warm_ivf_row_equiv: f64,
}

impl DirectTakeCostConfig {
    /// Conservative calibrated defaults (updated & frozen from Stage-0 10M real-S3 sweep).
    pub(super) const DEFAULT: Self = Self {
        safety_margin: 2.0,
        bytes_per_get_equiv: 2.0 * 1024.0 * 1024.0,
        cpu_cost_per_take_row: 0.0005,
        warm_probe_get_equiv: 0.004,
        warm_ivf_row_equiv: 0.000_002,
    };

    /// Return `true` iff direct exact take is strictly cheaper than guaranteed Wave-1 IVF work
    /// by at least `self.safety_margin`.
    pub(super) fn should_direct_take(
        &self,
        surviving_rows: usize,
        take_io: &TakeIoEstimate,
        ivf_work: &IvfGuaranteedWork,
    ) -> bool {
        if surviving_rows == 0
            || take_io.distinct_fragments > MAX_DIRECT_TAKE_FRAGMENTS
            || ivf_work.total_min_probes == 0
        {
            return false;
        }
        // When zero Wave-1 IVF partitions are provably cold (warm RAM cache, resident store,
        // or deferred/tiered cache), never risk cold object-store data GETs from direct take.
        if ivf_work.cold_min_probes == 0 {
            return false;
        }
        let take_cost = take_io.take_cold_gets as f64
            + (take_io.take_bytes as f64 / self.bytes_per_get_equiv)
            + (surviving_rows as f64 * self.cpu_cost_per_take_row);
        let ivf_cold_cost = ivf_work.cold_min_probes as f64
            + (ivf_work.cold_ivf_bytes as f64 / self.bytes_per_get_equiv);
        let ivf_warm_cost = ivf_work.warm_min_probes as f64 * self.warm_probe_get_equiv
            + (ivf_work.warm_ivf_rows as f64 * self.warm_ivf_row_equiv);
        let ivf_guaranteed_cost = ivf_cold_cost + ivf_warm_cost;

        take_cost * self.safety_margin < ivf_guaranteed_cost
    }

    /// Return `true` iff, after Wave 1 fell short of `k`, exact full-mask direct take
    /// beats the expected remaining cold late-wave IVF work by `self.safety_margin`.
    pub(super) fn should_direct_take_after_wave1(
        &self,
        surviving_rows: usize,
        take_io: &TakeIoEstimate,
        expected_remaining_cold_probes: usize,
        expected_remaining_cold_bytes: u64,
    ) -> bool {
        if surviving_rows == 0
            || surviving_rows > MAX_DIRECT_TAKE_ROWS
            || take_io.take_bytes > MAX_DIRECT_TAKE_BYTES
            || take_io.distinct_fragments > MAX_DIRECT_TAKE_FRAGMENTS
            || expected_remaining_cold_probes == 0
        {
            return false;
        }
        let take_cost = take_io.take_cold_gets as f64
            + (take_io.take_bytes as f64 / self.bytes_per_get_equiv)
            + (surviving_rows as f64 * self.cpu_cost_per_take_row);
        let ivf_cold_cost = expected_remaining_cold_probes as f64
            + (expected_remaining_cold_bytes as f64 / self.bytes_per_get_equiv);
        take_cost * self.safety_margin < ivf_cold_cost
    }
}

/// Scheduler-aware I/O geometry estimate for taking the surviving rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TakeIoEstimate {
    /// Number of distinct data fragments touched by surviving rows (`F_surv`).
    pub distinct_fragments: usize,
    /// Number of coalesced data ranges under the scheduler's `block_size` & `1 MiB` span cap.
    pub coalesced_ranges: usize,
    /// Total estimated cold object-store GETs (`coalesced_ranges + distinct_fragments` for metadata).
    pub take_cold_gets: usize,
    /// Raw vector bytes to read (`m * vector_byte_width`).
    pub take_bytes: usize,
}

/// Guaranteed Wave-1 IVF work across all active segments (computed after `AutoProbePolicy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct IvfGuaranteedWork {
    pub total_min_probes: usize,
    pub cold_min_probes: usize,
    pub warm_min_probes: usize,
    pub cold_ivf_bytes: u64,
    pub warm_ivf_rows: usize,
}

/// Check O(1) plan-level preconditions BEFORE `AutoProbePolicy::apply` mutates `query`.
///
/// Returns `Some(vector_byte_width)` when the query is eligible for O6A evaluation,
/// or `None` to take the unmodified IVF pipeline with zero overhead.
pub(super) fn plan_eligible_vector_byte_width(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    query: &Query,
    quantized_refine_factor: Option<u32>,
    external_mask: Option<&Arc<RowAddrMask>>,
    pre_filter: &DatasetPreFilter,
) -> Option<usize> {
    if query.k == 0 || query.refine_factor == Some(0) {
        return None;
    }
    // `quantized_refine` promises index-only scoring and quantized distance-range semantics.
    if quantized_refine_factor.is_some() {
        return None;
    }
    // Preserve every explicit caller override (fixed nprobes, minimum/maximum bounds,
    // non-default search_effort, or HNSW ef).
    if query.minimum_nprobes != 1
        || query.maximum_nprobes.is_some()
        || (query.search_effort - DEFAULT_SEARCH_EFFORT).abs() > f64::EPSILON
        || query.ef.is_some()
    {
        return None;
    }
    if external_mask.is_some() {
        return None;
    }
    if pre_filter.is_empty() || pre_filter.deletions_only() {
        return None;
    }
    if indices.is_empty() || !indices.iter().all(|idx| idx.fragment_bitmap.is_some()) {
        return None;
    }
    // Tagged fragment reuse allows multiple index segments to contribute disjoint rows
    // into the same destination fragment (`with_index_segments([A])` without `with_fragments`
    // must exclude unselected contributors). Decline O6A whenever the table uses tagged FRI
    // (and `ANNIvfSubIndexExec` also declines on any active `FRAG_REUSE_INDEX_NAME` entry).
    if dataset
        .manifest()
        .feature_set()
        .contains(lance_table::feature_flags::Feature::FragmentReuseIndex)
    {
        return None;
    }
    // Restrict O6A to adaptive IVF_RQ segments. Adaptive `IVF_FLAT`/`IVF_PQ`/`IVF_SQ`
    // share the `ANNIvfBatch` planner for batch queries, which requires bit-for-bit
    // single-query == batch parity; adaptive `IVF_RQ` always uses the per-query
    // `ANNIvfSubIndexExec` path (see `Scanner::can_use_batch_ivf`).
    if !indices.iter().all(|segment| {
        segment.index_details.as_ref().is_some_and(|details| {
            let name = crate::index::vector::details::derive_vector_index_type(details);
            matches!(IndexType::try_from(name.as_str()), Ok(IndexType::IvfRq))
        })
    }) {
        return None;
    }
    // Restrict strictly to top-level single-vector `FixedSizeList` columns
    // (excludes nested dotted paths like `data.embedding` and multivector `List`).
    if query.column.contains('.') {
        return None;
    }
    let field = dataset
        .schema()
        .fields
        .iter()
        .find(|f| f.name == query.column)?;
    let DataType::FixedSizeList(_, dim) = field.data_type() else {
        return None;
    };
    if dim <= 0 {
        return None;
    }
    let elem_type = infer_vector_element_type(&field.data_type()).ok()?;
    let elem_width = elem_type.primitive_width()?;
    (dim as usize).checked_mul(elem_width)
}

/// Fast bounded-fragment pre-check executed BEFORE any cardinality scan
/// (`RowAddrMask::max_len()` / `RowAddrTreeMap::len()`).
///
/// Inspects at most `MAX_DIRECT_TAKE_FRAGMENTS + 1` (5) `BTreeMap` entries in
/// `mask.allow_list()`, immediately rejecting block-lists, `RowAddrSelection::Full`,
/// empty masks, and scattered masks spanning more than 4 fragments.
pub(super) fn mask_has_bounded_fragments(mask: &RowAddrMask) -> bool {
    let Some(allow) = mask.allow_list() else {
        return false;
    };
    let mut count = 0usize;
    for (_, sel) in allow.iter() {
        if matches!(sel, lance_select::RowAddrSelection::Full) {
            return false;
        }
        count += 1;
        if count > MAX_DIRECT_TAKE_FRAGMENTS {
            return false;
        }
    }
    count > 0
}

/// Estimate physical take I/O geometry (`F_surv`, `R_coalesced`, `take_cold_gets`, `take_bytes`)
/// from an exact `RowAddrMask` using the scheduler's actual coalescing rules.
pub(super) fn estimate_take_io(
    dataset: &Dataset,
    mask: &RowAddrMask,
    surviving_rows: usize,
    vector_byte_width: usize,
) -> Option<TakeIoEstimate> {
    if !mask_has_bounded_fragments(mask) {
        return None;
    }
    let take_bytes = surviving_rows.checked_mul(vector_byte_width)?;
    if dataset.manifest().uses_stable_row_ids() {
        // Without reading `RowIdIndex` from storage, physical clustering is unknown;
        // conservatively assume completely scattered across fragments so SRID queries
        // never regress (and reject immediately when `surviving_rows > MAX_DIRECT_TAKE_FRAGMENTS`).
        if surviving_rows > MAX_DIRECT_TAKE_FRAGMENTS {
            return None;
        }
        return Some(TakeIoEstimate {
            distinct_fragments: surviving_rows,
            coalesced_ranges: surviving_rows,
            take_cold_gets: surviving_rows.saturating_mul(METADATA_GETS_PER_FRAGMENT + 1),
            take_bytes,
        });
    }
    let allow = mask.allow_list()?;
    let block_size_bytes = (dataset.table_state.object_store.block_size().max(4096)) as u64;
    let row_bytes = (vector_byte_width.max(1)) as u64;

    let mut distinct_fragments = 0usize;
    let mut coalesced_ranges = 0usize;
    let mut current_frag: Option<u32> = None;
    let mut span_start_row: u64 = 0;
    let mut prev_end_row: u64 = 0;

    for (frag_id, range) in allow.iter_runs() {
        let run_start = u64::from(*range.start());
        let run_end_excl = u64::from(*range.end()).saturating_add(1);
        if current_frag != Some(frag_id) {
            distinct_fragments += 1;
            if distinct_fragments > MAX_DIRECT_TAKE_FRAGMENTS {
                return None;
            }
            coalesced_ranges += 1;
            current_frag = Some(frag_id);
            span_start_row = run_start;
            prev_end_row = run_end_excl;
            continue;
        }
        let gap_bytes = run_start
            .saturating_sub(prev_end_row)
            .saturating_mul(row_bytes);
        let merged_span_bytes = run_end_excl
            .saturating_sub(span_start_row)
            .saturating_mul(row_bytes);
        if gap_bytes <= block_size_bytes && merged_span_bytes <= SCHEDULER_MAX_COALESCE_SPAN_BYTES {
            prev_end_row = run_end_excl;
        } else {
            coalesced_ranges += 1;
            span_start_row = run_start;
            prev_end_row = run_end_excl;
        }
    }

    if coalesced_ranges == 0 {
        return None;
    }

    Some(TakeIoEstimate {
        distinct_fragments,
        coalesced_ranges,
        take_cold_gets: coalesced_ranges
            .saturating_add(distinct_fragments.saturating_mul(METADATA_GETS_PER_FRAGMENT)),
        take_bytes,
    })
}

fn is_all_finite_primitive<T: ArrowPrimitiveType>(arr: &dyn Array) -> bool
where
    T::Native: Float,
{
    let prim = arr.as_primitive::<T>();
    prim.null_count() == 0 && prim.values().iter().all(|v| v.is_finite())
}

/// Drop any row whose vector is outer-null, has any inner null child element, or
/// contains a non-finite float (`NaN` / `Inf`), matching `KeepFiniteVectors` bit-for-bit.
fn keep_finite_vectors(batch: &RecordBatch, column: &str) -> DataFusionResult<RecordBatch> {
    let col = batch.column_by_name(column).ok_or_else(|| {
        DataFusionError::Internal(format!("direct take missing vector column '{column}'"))
    })?;
    let data = col.as_fixed_size_list_opt().ok_or_else(|| {
        DataFusionError::Internal(format!(
            "direct take expected FixedSizeListArray for '{column}', got {:?}",
            col.data_type()
        ))
    })?;
    let all_finite = data.null_count() == 0
        && match data.value_type() {
            DataType::Float16 => is_all_finite_primitive::<Float16Type>(data.values().as_ref()),
            DataType::Float32 => is_all_finite_primitive::<Float32Type>(data.values().as_ref()),
            DataType::Float64 => is_all_finite_primitive::<Float64Type>(data.values().as_ref()),
            DataType::UInt8 | DataType::Int8 => data.values().null_count() == 0,
            _ => false,
        };
    if all_finite {
        return Ok(batch.clone());
    }
    let mut valid = Vec::with_capacity(batch.num_rows());
    for (idx, elem) in data.iter().enumerate() {
        let Some(elem) = elem else {
            continue;
        };
        let is_valid = match elem.data_type() {
            DataType::Float16 => is_all_finite_primitive::<Float16Type>(elem.as_ref()),
            DataType::Float32 => is_all_finite_primitive::<Float32Type>(elem.as_ref()),
            DataType::Float64 => is_all_finite_primitive::<Float64Type>(elem.as_ref()),
            DataType::UInt8 | DataType::Int8 => elem.null_count() == 0,
            _ => false,
        };
        if is_valid {
            valid.push(idx as u32);
        }
    }
    if valid.len() < batch.num_rows() {
        let indices = UInt32Array::from(valid);
        batch
            .take(&indices)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    } else {
        Ok(batch.clone())
    }
}

/// Attempt to reserve memory for a direct exact take in DataFusion's `MemoryPool`
/// before committing to direct take. Returning `None` lets callers cleanly fall back
/// to partition-by-partition IVF search without aborting the query under tight pools.
pub(super) fn try_reserve_direct_take_memory(
    memory_pool: &Arc<dyn MemoryPool>,
    take_bytes: usize,
) -> Option<MemoryReservation> {
    let reservation = MemoryConsumer::new("ANNDirectTake").register(memory_pool);
    reservation.try_grow(take_bytes).ok()?;
    Some(reservation)
}

/// Execute exact direct take + distance scoring for all rows in `mask`, returning
/// one `KNN_INDEX_SCHEMA` batch with distances on the index's native scale.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_direct_take(
    dataset: Arc<Dataset>,
    indices: &[IndexMetadata],
    opened_segments: &[(Uuid, Arc<dyn VectorIndex>)],
    query: &Query,
    mask: &RowAddrMask,
    metrics: &AnnIndexMetrics,
    reservation: MemoryReservation,
    address_domain: bool,
) -> DataFusionResult<RecordBatch> {
    // Verify all opened segments share one VectorQueryContract and resolve metric + scale.
    let mut contract: Option<(Uuid, VectorQueryContract)> = None;
    let mut opened_types: Vec<IndexType> = Vec::with_capacity(opened_segments.len());
    let mut resolved_metric: Option<DistanceType> = None;
    for (uuid, index) in opened_segments {
        let seg_contract = VectorQueryContract::of_index(index.as_ref());
        check_segment_contract(&mut contract, *uuid, seg_contract)
            .map_err(DataFusionError::from)?;
        opened_types.push(index.index_type());
        resolved_metric = Some(index.metric_type());
    }
    let metric_type = query.metric_type.or(resolved_metric).ok_or_else(|| {
        DataFusionError::Execution("direct take: missing metric type".to_string())
    })?;

    let (native_distance_scale, _) =
        vector_index_distance_scales(metric_type, opened_types.iter().copied(), indices);

    let Some(addrs) = mask.iter_addrs() else {
        return Err(DataFusionError::Internal(
            "direct take requires an explicit allow-list prefilter mask".to_string(),
        ));
    };
    // The mask is built in the domain the index's segments store, so these are
    // row addresses for an address-domain index and row ids otherwise. They are
    // read, and reported, in that same domain: the caller translates this
    // branch's hits once, as it does the IVF arms beside it.
    let identifiers: Vec<u64> = addrs.map(u64::from).collect();
    if identifiers.is_empty() {
        return Ok(RecordBatch::new_empty(KNN_INDEX_SCHEMA.clone()));
    }

    // Keep the caller's upfront DataFusion memory reservation live until scoring completes.
    let _reservation = reservation;

    let identity = if address_domain { ROW_ADDR } else { ROW_ID };

    let io_stats = metrics
        .index_metrics
        .io_stats()
        .map(|stats| stats.recorder());

    metrics.direct_take_rows.add(identifiers.len());

    let taken = if address_domain {
        let projection = Arc::new(
            ProjectionRequest::try_from_columns([query.column.as_str()], dataset.schema())
                .map_err(DataFusionError::from)?
                .into_projection_plan(dataset.clone())
                .map_err(DataFusionError::from)?,
        );
        TakeBuilder::try_new_from_addresses(dataset.clone(), identifiers.clone(), projection)
            .map_err(DataFusionError::from)?
            .with_row_address(true)
            .execute_with_io_stats(io_stats)
            .await
            .map_err(DataFusionError::from)?
    } else {
        let projection =
            ProjectionRequest::try_from_columns([query.column.as_str(), ROW_ID], dataset.schema())
                .map_err(DataFusionError::from)?;
        dataset
            .take_builder(&identifiers, projection)
            .map_err(DataFusionError::from)?
            .execute_with_io_stats(io_stats)
            .await
            .map_err(DataFusionError::from)?
    };

    if taken.num_rows() == 0 {
        return Ok(RecordBatch::new_empty(KNN_INDEX_SCHEMA.clone()));
    }

    // Match index-build vector validity bit-for-bit: drop outer nulls AND inner child nulls /
    // non-finite float values (NaN / Inf).
    let filtered = keep_finite_vectors(&taken, &query.column)?;

    if filtered.num_rows() == 0 {
        return Ok(RecordBatch::new_empty(KNN_INDEX_SCHEMA.clone()));
    }

    let scored = compute_distance(query.key.clone(), metric_type, &query.column, filtered)
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

    let dist_col = scored
        .column_by_name(DIST_COL)
        .ok_or_else(|| DataFusionError::Internal("direct take missing _distance".to_string()))?
        .as_primitive::<Float32Type>();
    let row_id_col = scored
        .column_by_name(identity)
        .ok_or_else(|| DataFusionError::Internal(format!("direct take missing {identity}")))?
        .as_primitive::<UInt64Type>();

    let k_target = query
        .k
        .saturating_mul(query.refine_factor.unwrap_or(1) as usize);
    let mut heap: BinaryHeap<(OrderedFloat, u64)> =
        BinaryHeap::with_capacity(k_target.min(scored.num_rows()));

    for i in 0..scored.num_rows() {
        if !dist_col.is_valid(i) || !row_id_col.is_valid(i) {
            continue;
        }
        let raw_dist = dist_col.value(i);
        if !raw_dist.is_finite() {
            continue;
        }
        let scaled_dist = raw_dist * native_distance_scale;
        if !scaled_dist.is_finite() {
            continue;
        }
        if query
            .lower_bound
            .is_some_and(|lb| lb.is_nan() || scaled_dist < lb)
            || query
                .upper_bound
                .is_some_and(|ub| ub.is_nan() || scaled_dist >= ub)
        {
            continue;
        }
        let row_id = row_id_col.value(i);
        let entry = (OrderedFloat(scaled_dist), row_id);
        if heap.len() < k_target {
            heap.push(entry);
        } else if let Some(&worst) = heap.peek()
            && entry < worst
        {
            heap.pop();
            heap.push(entry);
        }
    }

    let mut ordered = heap.into_vec();
    ordered.sort_unstable();

    let mut distances = Vec::with_capacity(ordered.len());
    let mut out_row_ids = Vec::with_capacity(ordered.len());
    for (dist, row_id) in ordered {
        distances.push(dist.0);
        out_row_ids.push(row_id);
    }

    let batch = RecordBatch::try_new(
        KNN_INDEX_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(distances)),
            Arc::new(UInt64Array::from(out_row_ids)),
        ],
    )
    .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
    metrics.baseline_metrics.record_output(batch.num_rows());
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_model_selects_clustered_cold_and_rejects_scattered_or_warm() {
        let cfg = DirectTakeCostConfig::DEFAULT;

        // Clustered M=500 in 1 fragment (2 MB, 2 ranges + 6*1 frag = 8 GETs) vs 42 cold IVF GETs.
        let clustered = TakeIoEstimate {
            distinct_fragments: 1,
            coalesced_ranges: 2,
            take_cold_gets: 8,
            take_bytes: 500 * 4096,
        };
        let cold_ivf = IvfGuaranteedWork {
            total_min_probes: 42,
            cold_min_probes: 42,
            warm_min_probes: 0,
            cold_ivf_bytes: 42 * 500_000,
            warm_ivf_rows: 0,
        };
        assert!(cfg.should_direct_take(500, &clustered, &cold_ivf));

        // Scattered M=500 across 100 fragments (1100 GETs) vs 42 cold IVF GETs -> MUST decline.
        let scattered = TakeIoEstimate {
            distinct_fragments: 100,
            coalesced_ranges: 500,
            take_cold_gets: 1100,
            take_bytes: 500 * 4096,
        };
        assert!(!cfg.should_direct_take(500, &scattered, &cold_ivf));

        // Warm-IVF / Cold-Data (0 cold probes, 42 warm probes) -> MUST decline even for clustered M=50.
        let warm_ivf = IvfGuaranteedWork {
            total_min_probes: 42,
            cold_min_probes: 0,
            warm_min_probes: 42,
            cold_ivf_bytes: 0,
            warm_ivf_rows: 100_000,
        };
        let tiny_clustered = TakeIoEstimate {
            distinct_fragments: 1,
            coalesced_ranges: 1,
            take_cold_gets: 7,
            take_bytes: 50 * 4096,
        };
        assert!(!cfg.should_direct_take(50, &tiny_clustered, &warm_ivf));

        // Mixed 50% residency (21 cold, 21 warm): clustered M=500 fires, scattered M=500 declines.
        let mixed_ivf = IvfGuaranteedWork {
            total_min_probes: 42,
            cold_min_probes: 21,
            warm_min_probes: 21,
            cold_ivf_bytes: 21 * 500_000,
            warm_ivf_rows: 50_000,
        };
        assert!(cfg.should_direct_take(500, &clustered, &mixed_ivf));
        assert!(!cfg.should_direct_take(500, &scattered, &mixed_ivf));
    }
}
