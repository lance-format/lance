// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Zero-copy, intra-partition parallel direct search for native `IVF_RQ`
//! (`IVFIndex<FlatIndex, RabitQuantizer>`) when small columns live in the
//! resident store and codes are cached as code-only entries or sign planes.

use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt8Type, UInt64Type};
use arrow_array::{Float32Array, RecordBatch, UInt32Array};
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, ROW_ID, Result};
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::prefilter::PreFilter;
use lance_index::vector::bq::partition_codes::{PartitionCodes, PartitionCodesKey};
use lance_index::vector::bq::planes::PlaneBatch;
use lance_index::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RabitDistCalculator, f32_to_ordered_u32,
};
use lance_index::vector::bq::transform::{
    ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN,
    SCALE_FACTORS_COLUMN,
};
use lance_index::vector::graph::{OrderedFloat, OrderedNode};
use lance_index::vector::storage::{
    ExIndex, GatherPlan, GatheredRabitEx, PlaneSource, RabitRawQueryContext, ResidentColumnStore,
    ResidentColumns, TranslatedRowAddresses,
};
use lance_index::vector::{ApproxMode, Query, VECTOR_RESULT_SCHEMA};
use lance_linalg::simd::dist_table::BATCH_SIZE;
use lance_select::RowAddrMask;
use tracing::info;

use super::rabit_scan::RabitIndex;
use super::{
    GLOBAL_TOPK_CHUNK_BYTES, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS, IO_TYPE_LOAD_VECTOR_PART,
    TRACE_IO_EVENTS, global_heap_to_batch, merge_topk_heaps, rotated_partition_centroid_slice,
};

/// Row count below which scoring runs inline on the current task rather than
/// paying Rayon/CPU-pool dispatch overhead.
const DIRECT_INLINE_ROWS: usize = 4096;

/// Minimum rows per parallel scoring shard (aligned to `BATCH_SIZE = 32`).
const MIN_SHARD_ROWS: usize = 2048;

/// Number of concurrent direct RaBitQ searches currently in flight.
/// Used to adapt per-query intra-partition fan-out so single queries can use
/// all available cores while high-concurrency workloads avoid oversubscribing
/// the CPU pool.
static ACTIVE_DIRECT_SEARCHES: AtomicUsize = AtomicUsize::new(0);

struct ActiveSearchGuard {
    active: usize,
}

impl ActiveSearchGuard {
    fn enter() -> Self {
        let active = ACTIVE_DIRECT_SEARCHES.fetch_add(1, Ordering::Relaxed) + 1;
        Self { active }
    }

    fn effective_tasks(&self, max_scoring_tasks: usize) -> usize {
        if max_scoring_tasks <= 1 {
            return 1;
        }
        (max_scoring_tasks / self.active.max(1)).max(1)
    }
}

impl Drop for ActiveSearchGuard {
    fn drop(&mut self) {
        ACTIVE_DIRECT_SEARCHES.fetch_sub(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// Per-thread scratch buffer for quantized FastScan LUTs, avoiding mutex
    /// contention on `QueryScratchPool` across parallel scoring threads.
    static TL_U8_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_tl_u8_scratch<R>(f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
    TL_U8_SCRATCH.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            f(&mut buf)
        } else {
            let mut fallback = Vec::new();
            f(&mut fallback)
        }
    })
}

enum CodeSource {
    Partition(Arc<PartitionCodes>),
    SignPlane(Arc<PlaneBatch>),
}

impl CodeSource {
    fn batch(&self) -> &RecordBatch {
        match self {
            Self::Partition(codes) => &codes.0,
            Self::SignPlane(plane) => &plane.0,
        }
    }
}

struct LoadedDirectPart {
    partition_id: usize,
    dist_q_c: f32,
    row_range: Range<usize>,
    codes: CodeSource,
    translated_row_ids: Option<Arc<TranslatedRowAddresses>>,
}

struct ResidentSlices<'a> {
    row_ids: &'a [u64],
    add_factors: &'a [f32],
    scale_factors: &'a [f32],
    error_factors: Option<&'a [f32]>,
    ex_add_factors: Option<&'a [f32]>,
    ex_scale_factors: Option<&'a [f32]>,
}

fn resident_slices<'a>(
    store: &'a ResidentColumnStore,
    row_range: Range<usize>,
    translated: Option<&'a TranslatedRowAddresses>,
) -> Result<ResidentSlices<'a>> {
    let row_ids: &'a [u64] = match translated {
        Some(t) => t.0.values().as_ref(),
        None => {
            let arr = store
                .column_values(ROW_ID)
                .ok_or_else(|| Error::internal("resident store missing _rowid"))?
                .as_primitive::<UInt64Type>();
            &arr.values()[row_range.clone()]
        }
    };
    let f32_slice = |name: &str| -> Result<&'a [f32]> {
        let arr = store
            .column_values(name)
            .ok_or_else(|| Error::internal(format!("resident store missing {name}")))?
            .as_primitive::<Float32Type>();
        Ok(&arr.values()[row_range.clone()])
    };
    let opt_f32_slice = |name: &str| -> Option<&'a [f32]> {
        store
            .column_values(name)
            .map(|col| &col.as_primitive::<Float32Type>().values()[row_range.clone()])
    };
    Ok(ResidentSlices {
        row_ids,
        add_factors: f32_slice(ADD_FACTORS_COLUMN)?,
        scale_factors: f32_slice(SCALE_FACTORS_COLUMN)?,
        error_factors: opt_f32_slice(ERROR_FACTORS_COLUMN),
        ex_add_factors: opt_f32_slice(EX_ADD_FACTORS_COLUMN),
        ex_scale_factors: opt_f32_slice(EX_SCALE_FACTORS_COLUMN),
    })
}

fn code_slices<'a>(
    batch: &'a RecordBatch,
    need_ex: bool,
) -> Result<(&'a [u8], Option<&'a [u8]>, usize)> {
    let sign_fsl = batch
        .column_by_name(RABIT_CODE_COLUMN)
        .ok_or_else(|| Error::internal("partition codes missing sign codes"))?
        .as_fixed_size_list();
    let sign_bytes = sign_fsl.values().as_primitive::<UInt8Type>().values();
    if !need_ex {
        return Ok((sign_bytes, None, 0));
    }
    let ex_fsl = batch
        .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
        .ok_or_else(|| Error::internal("partition codes missing blocked ex codes"))?
        .as_fixed_size_list();
    let ex_code_len = ex_fsl.value_length() as usize;
    let ex_bytes = ex_fsl.values().as_primitive::<UInt8Type>().values();
    Ok((sign_bytes, Some(ex_bytes), ex_code_len))
}

fn make_calculator<'a>(
    index: &'a RabitIndex,
    raw_query: &'a RabitRawQueryContext,
    part: &'a LoadedDirectPart,
    resident: &'a ResidentColumnStore,
    approx_mode: ApproxMode,
    need_ex: bool,
) -> Result<(RabitDistCalculator<'a>, &'a [u64], bool)> {
    let slices = resident_slices(
        resident,
        part.row_range.clone(),
        part.translated_row_ids.as_deref(),
    )?;
    let (sign_bytes, ex_bytes, ex_code_len) = code_slices(part.codes.batch(), need_ex)?;
    let rotated_centroid =
        rotated_partition_centroid_slice(index.rq_search_cache.as_deref(), part.partition_id);
    let calc = RabitDistCalculator::from_native_raw_query(
        index.storage.metadata(),
        index.distance_type,
        raw_query,
        part.dist_q_c,
        rotated_centroid,
        sign_bytes,
        ex_bytes,
        ex_code_len,
        slices.add_factors,
        slices.scale_factors,
        slices.error_factors,
        slices.ex_add_factors,
        slices.ex_scale_factors,
        approx_mode,
    );
    Ok((calc, slices.row_ids, part.translated_row_ids.is_some()))
}

/// Synchronous warm-hit lookup for a single partition, avoiding async future
/// allocation and `FuturesOrdered` overhead when codes (and FRI row IDs) are
/// already resident in the in-memory cache.
fn try_load_direct_part_immediate(
    index: &RabitIndex,
    partition_id: usize,
    dist_q_c: f32,
    sign_only: bool,
    metrics: &dyn MetricsCollector,
) -> Option<LoadedDirectPart> {
    let translated_row_ids = if index.storage.is_remapped() {
        Some(
            index
                .storage
                .try_get_translated_row_ids_immediate(partition_id)?,
        )
    } else {
        None
    };

    let key = PartitionCodesKey {
        partition: partition_id,
    };
    let codes = if let Some(full_codes) = index.raw_cache.try_get_immediate_with_key(&key) {
        metrics.record_index_cache_hit();
        CodeSource::Partition(full_codes)
    } else if sign_only {
        let plane_key = index.storage.plane_key(partition_id, 0);
        let plane = index.raw_cache.try_get_immediate_with_key(&plane_key)?;
        metrics.record_index_cache_hit();
        CodeSource::SignPlane(plane)
    } else {
        return None;
    };

    Some(LoadedDirectPart {
        partition_id,
        dist_q_c,
        row_range: index.storage.partition_row_range(partition_id),
        codes,
        translated_row_ids,
    })
}

async fn load_direct_part(
    index: &RabitIndex,
    partition_id: usize,
    dist_q_c: f32,
    sign_only: bool,
    resident: &ResidentColumnStore,
    metrics: &dyn MetricsCollector,
) -> Result<LoadedDirectPart> {
    let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
    let row_range = index.storage.partition_row_range(partition_id);
    let io_stats = metrics.io_stats();

    let codes = if sign_only {
        let key = PartitionCodesKey {
            partition: partition_id,
        };
        if let Some(full_codes) = index.raw_cache.get_with_key(&key).await {
            metrics.record_index_cache_hit();
            CodeSource::Partition(full_codes)
        } else {
            let plane_key = index.storage.plane_key(partition_id, 0);
            let was_cached = index.raw_cache.peek_resident_with_key(&plane_key).await;
            let plane = index
                .storage
                .load_plane_entry(partition_id, 0, &index.raw_cache, io_stats)
                .await?;
            if was_cached {
                metrics.record_index_cache_hit();
            } else {
                metrics.record_index_cache_miss();
                info!(
                    target: TRACE_IO_EVENTS,
                    r#type = IO_TYPE_LOAD_VECTOR_PART,
                    index_type = "ivf",
                    part_id = partition_id
                );
                metrics.record_part_load();
            }
            CodeSource::SignPlane(plane)
        }
    } else {
        let (full_codes, hit) = index
            .storage
            .load_partition_codes_cached(partition_id, &index.raw_cache, true, io_stats)
            .await?;
        if hit {
            metrics.record_index_cache_hit();
        } else {
            metrics.record_index_cache_miss();
            info!(
                target: TRACE_IO_EVENTS,
                r#type = IO_TYPE_LOAD_VECTOR_PART,
                index_type = "ivf",
                part_id = partition_id
            );
            metrics.record_part_load();
        }
        CodeSource::Partition(full_codes)
    };

    let translated_row_ids = if index.storage.is_remapped() {
        let raw_row_ids = resident
            .column_values(ROW_ID)
            .ok_or_else(|| Error::internal("resident store missing _rowid"))?
            .as_primitive::<UInt64Type>();
        index
            .storage
            .load_translated_row_ids(partition_id, &raw_row_ids.values()[row_range.clone()])
            .await?
    } else {
        None
    };

    Ok(LoadedDirectPart {
        partition_id,
        dist_q_c,
        row_range,
        codes,
        translated_row_ids,
    })
}

/// Constrained-cache two-stage search: caches only sign plane 0 (5x smaller
/// than full partition codes) and gathers ex-codes lazily in ascending
/// lower-bound batches, stopping as soon as `lower_bound >= heap_kth_exact`.
#[allow(clippy::too_many_arguments)]
async fn search_rabit_constrained_two_stage(
    index: Arc<RabitIndex>,
    query: Query,
    raw_query: Arc<RabitRawQueryContext>,
    non_empty: Vec<(usize, f32)>,
    heap_capacity: usize,
    max_scoring_tasks: usize,
    mask: Option<Arc<RowAddrMask>>,
    resident_handle: ResidentColumns,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<BinaryHeap<OrderedNode<u64>>> {
    let mut heap = BinaryHeap::<OrderedNode<u64>>::with_capacity(heap_capacity);
    let query_lower = query.lower_bound.unwrap_or(f32::MIN);
    let query_upper = query.upper_bound.unwrap_or(f32::MAX);
    let gather_plan = GatherPlan {
        planes: [PlaneSource::Sparse, PlaneSource::Sparse],
        origin_whole: [false, false],
    };

    for (partition_id, dist_q_c) in non_empty {
        let resident = resident_handle
            .loaded_store()
            .ok_or_else(|| Error::internal("resident store unloaded during direct search"))?;
        let part = Arc::new(
            if let Some(hit) = try_load_direct_part_immediate(
                &index,
                partition_id,
                dist_q_c,
                true,
                metrics.as_ref(),
            ) {
                hit
            } else {
                load_direct_part(
                    &index,
                    partition_id,
                    dist_q_c,
                    true,
                    resident,
                    metrics.as_ref(),
                )
                .await?
            },
        );
        let n = part.row_range.len();
        if n == 0 {
            continue;
        }
        metrics.record_comparisons(n);

        // Stage 1: sign-only scan with current exact heap threshold.
        let threshold = (heap.len() >= heap_capacity)
            .then(|| heap.peek().map(|w| w.dist.0))
            .flatten();
        let mut survivors: Vec<(f32, f32, u32, u64)> =
            if n <= DIRECT_INLINE_ROWS || max_scoring_tasks == 1 {
                let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
                let mut out = Vec::new();
                with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                    let (calc, row_ids, has_tombstones) = make_calculator(
                        &index,
                        &raw_query,
                        &part,
                        resident,
                        ApproxMode::Normal,
                        false,
                    )?;
                    calc.collect_sign_survivors_range(
                        0..n,
                        query.upper_bound,
                        threshold,
                        row_ids,
                        mask.as_deref(),
                        has_tombstones,
                        u8_scratch,
                        &mut out,
                    );
                    Ok(())
                })?;
                out
            } else {
                let shard_rows = (n / max_scoring_tasks)
                    .max(MIN_SHARD_ROWS)
                    .div_ceil(BATCH_SIZE)
                    * BATCH_SIZE;
                let mut tasks = Vec::new();
                let mut start = 0;
                while start < n {
                    let end = (start + shard_rows).min(n);
                    let idx_clone = index.clone();
                    let rq_clone = raw_query.clone();
                    let part_clone = part.clone();
                    let res_clone = resident_handle.clone();
                    let mask_clone = mask.clone();
                    let upper = query.upper_bound;
                    let metrics_clone = metrics.clone();
                    let queued = Instant::now();
                    tasks.push(spawn_cpu(move || -> Result<Vec<(f32, f32, u32, u64)>> {
                        metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                        let _search_timer =
                            IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
                        let store = res_clone.loaded_store().ok_or_else(|| {
                            Error::internal("resident store unloaded during sign stage")
                        })?;
                        let mut out = Vec::new();
                        with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                            let (calc, row_ids, has_tombstones) = make_calculator(
                                &idx_clone,
                                &rq_clone,
                                &part_clone,
                                store,
                                ApproxMode::Normal,
                                false,
                            )?;
                            calc.collect_sign_survivors_range(
                                start..end,
                                upper,
                                threshold,
                                row_ids,
                                mask_clone.as_deref(),
                                has_tombstones,
                                u8_scratch,
                                &mut out,
                            );
                            Ok(())
                        })?;
                        Ok(out)
                    }));
                    start = end;
                }
                let shard_results = futures::future::try_join_all(tasks).await?;
                let total: usize = shard_results.iter().map(Vec::len).sum();
                let mut combined = Vec::with_capacity(total);
                for mut s in shard_results {
                    combined.append(&mut s);
                }
                combined
            };

        if survivors.is_empty() {
            continue;
        }
        // Sort survivors by lower_bound ascending so we score best candidates
        // first and stop gathering ex-codes as soon as lower_bound >= heap_kth.
        survivors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

        let mut cursor = 0usize;
        while cursor < survivors.len() {
            if heap.len() >= heap_capacity
                && heap.peek().is_some_and(|w| survivors[cursor].0 >= w.dist.0)
            {
                break;
            }
            let batch_size = if heap.len() < heap_capacity {
                (heap_capacity * 2).max(32)
            } else {
                256
            };
            let end = (cursor + batch_size).min(survivors.len());
            let mut batch_rows: Vec<(u32, f32, f32, u64)> = survivors[cursor..end]
                .iter()
                .map(|&(lb, bip, local_id, rid)| (local_id, lb, bip, rid))
                .collect();
            cursor = end;

            // `gather_rabit_ex_rows` requires strictly ascending local offsets.
            batch_rows.sort_unstable_by_key(|x| x.0);
            let offsets: Vec<u32> = batch_rows.iter().map(|x| x.0).collect();

            let gathered = index
                .storage
                .gather_rabit_ex_rows(
                    partition_id,
                    &offsets,
                    gather_plan,
                    None,
                    &index.raw_cache,
                    metrics.io_stats(),
                )
                .await?;
            let GatheredRabitEx::Native {
                batch: ex_batch,
                index: ex_index,
                ..
            } = gathered;

            let ex_fsl = ex_batch
                .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                .ok_or_else(|| Error::internal("gathered ex batch missing blocked ex codes"))?
                .as_fixed_size_list();
            let row_bytes = ex_fsl.value_length() as usize;
            let ex_bytes = ex_fsl.values().as_primitive::<UInt8Type>().values();

            let (calc, _, _) = make_calculator(
                &index,
                &raw_query,
                &part,
                resident,
                ApproxMode::Normal,
                false,
            )?;

            for (compact_idx, &(local_id, lb, binary_ip, rid)) in batch_rows.iter().enumerate() {
                if heap.len() >= heap_capacity && heap.peek().is_some_and(|w| lb >= w.dist.0) {
                    continue;
                }
                let ex_pos = match ex_index {
                    ExIndex::Compact => compact_idx,
                    ExIndex::Identity => local_id as usize,
                };
                let ex_row = &ex_bytes[ex_pos * row_bytes..(ex_pos + 1) * row_bytes];
                let exact_dist =
                    calc.exact_distance_with_ex_code(local_id as usize, binary_ip, ex_row);
                if exact_dist < query_lower || exact_dist >= query_upper {
                    continue;
                }
                let dist = OrderedFloat(exact_dist);
                if heap.len() < heap_capacity {
                    heap.push(OrderedNode::new(rid, dist));
                } else if heap.peek().is_some_and(|worst| worst.dist > dist) {
                    if let Some(mut top) = heap.peek_mut() {
                        top.id = rid;
                        top.dist = dist;
                    }
                }
            }
        }
    }

    Ok(heap)
}

/// Direct zero-copy search for native `IVF_RQ` (`IVFIndex<FlatIndex, RabitQuantizer>`).
/// Returns `Ok(None)` when the request requires fallback to the generic pipeline
/// (e.g., `pre_filter.needs_partition_row_ids()`).
#[allow(clippy::too_many_arguments)]
pub(super) async fn search_rabit_direct(
    index: Arc<RabitIndex>,
    query: Query,
    partitions: Arc<UInt32Array>,
    q_c_dists: Arc<Float32Array>,
    start_idx: usize,
    end_idx: usize,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<Option<SendableRecordBatchStream>> {
    if partitions.len() != q_c_dists.len() {
        return Err(Error::invalid_input(format!(
            "partition count {} does not match centroid distance count {}",
            partitions.len(),
            q_c_dists.len()
        )));
    }
    if start_idx > end_idx || end_idx > partitions.len() {
        return Err(Error::invalid_input(format!(
            "invalid partition search range [{start_idx}, {end_idx}) for {} partitions",
            partitions.len()
        )));
    }

    let factor = query.refine_factor.unwrap_or(1);
    if factor == 0 {
        return Err(Error::invalid_input(
            "refine_factor must be positive, got 0",
        ));
    }
    let heap_capacity = query.k.checked_mul(factor as usize).ok_or_else(|| {
        Error::invalid_input(format!(
            "RaBitQ candidate count overflow: k={}, refine_factor={factor}",
            query.k
        ))
    })?;

    if heap_capacity == 0 {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream::once(async move { Ok(empty) }),
        ))));
    }

    {
        let _wait_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::PrefilterWait);
        pre_filter.wait_for_ready().await?;
    }
    if pre_filter.selects_nothing() {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream::once(async move { Ok(empty) }),
        ))));
    }
    if pre_filter.needs_partition_row_ids() {
        return Ok(None);
    }

    let Some(raw_query) = index.prepare_rq_raw_query_context(&query.key)? else {
        return Ok(None);
    };
    let resident_handle = index.storage.resident_columns().clone();
    if resident_handle.loaded_store().is_none() {
        return Ok(None);
    }

    // Filter out empty partitions up front (avoids per-partition stream/box overhead).
    let mut non_empty = Vec::with_capacity(end_idx - start_idx);
    for idx in start_idx..end_idx {
        let part_id = partitions.value(idx) as usize;
        if index.storage.partition_size(part_id) > 0 {
            non_empty.push((part_id, q_c_dists.value(idx)));
        }
    }
    if non_empty.is_empty() {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream::once(async move { Ok(empty) }),
        ))));
    }

    let _active_guard = ActiveSearchGuard::enter();
    let mask: Option<Arc<RowAddrMask>> = (!pre_filter.is_empty()).then(|| pre_filter.mask());
    let max_scoring_tasks = match query.query_parallelism {
        1 => 1,
        n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
        _ => _active_guard.effective_tasks(get_num_compute_intensive_cpus().max(1)),
    };

    // Detect constrained cache where full partition codes cannot fit in cache,
    // so Normal mode should cache only sign planes and gather ex-codes lazily.
    let estimated_aux_bytes = index.storage.reader().metadata().num_data_bytes as usize;
    let cache_constrained = query.approx_mode == ApproxMode::Normal
        && index.storage.supports_candidate_reads()
        && index
            .raw_cache
            .capacity_bytes()
            .is_some_and(|cap| cap > 0 && estimated_aux_bytes > cap);

    let heap = if cache_constrained {
        search_rabit_constrained_two_stage(
            index.clone(),
            query.clone(),
            raw_query,
            non_empty,
            heap_capacity,
            max_scoring_tasks,
            mask,
            resident_handle,
            metrics.clone(),
        )
        .await?
    } else {
        let sign_only = query.approx_mode == ApproxMode::Fast;
        let need_ex = !sign_only;
        let approx_mode = query.approx_mode;

        // Fast synchronous cache probe: if all probed partitions are already
        // resident in memory, skip `GLOBAL_TOPK_CHUNK_BYTES` barriers and
        // `FuturesOrdered` async scheduling completely.
        let mut cached_slots: Vec<Option<LoadedDirectPart>> = Vec::with_capacity(non_empty.len());
        let mut all_cached = true;
        for &(part_id, dist_q_c) in &non_empty {
            let hit = try_load_direct_part_immediate(
                &index,
                part_id,
                dist_q_c,
                sign_only,
                metrics.as_ref(),
            );
            if hit.is_none() {
                all_cached = false;
            }
            cached_slots.push(hit);
        }

        let mut heap = BinaryHeap::<OrderedNode<u64>>::with_capacity(heap_capacity);
        if all_cached {
            let loaded_parts: Vec<LoadedDirectPart> = cached_slots.into_iter().flatten().collect();
            heap = score_direct_parts(
                &index,
                &raw_query,
                loaded_parts,
                heap,
                heap_capacity,
                query.lower_bound,
                query.upper_bound,
                approx_mode,
                need_ex,
                max_scoring_tasks,
                &mask,
                &resident_handle,
                &metrics,
            )
            .await?;
        } else {
            let meta = index.storage.metadata();
            let bytes_per_row = meta.binary_code_bytes()
                + if need_ex {
                    lance_index::vector::bq::ex_dot::blocked_ex_code_bytes(
                        meta.rotated_dim(),
                        meta.num_bits.saturating_sub(1),
                    )
                } else {
                    0
                };
            let chunk_bytes = *GLOBAL_TOPK_CHUNK_BYTES;
            let prepare_parallelism = get_num_compute_intensive_cpus().max(1);

            let mut cursor = 0usize;
            while cursor < non_empty.len() {
                let mut chunk_end = cursor;
                let mut acc_bytes = 0usize;
                while chunk_end < non_empty.len()
                    && (chunk_end - cursor) < GLOBAL_TOPK_CHUNK_MAX_PARTITIONS
                    && (chunk_end == cursor || acc_bytes < chunk_bytes)
                {
                    let part_rows = index.storage.partition_size(non_empty[chunk_end].0);
                    acc_bytes = acc_bytes.saturating_add(part_rows.saturating_mul(bytes_per_row));
                    chunk_end += 1;
                }
                let slice_len = chunk_end - cursor;
                let mut miss_positions = Vec::new();
                for offset in 0..slice_len {
                    if cached_slots[cursor + offset].is_none() {
                        miss_positions.push((offset, non_empty[cursor + offset]));
                    }
                }
                if miss_positions.len() <= 4 {
                    let resident = resident_handle
                        .loaded_store()
                        .ok_or_else(|| Error::internal("resident store unloaded"))?;
                    for (offset, (part_id, dist_q_c)) in miss_positions {
                        let loaded = load_direct_part(
                            &index,
                            part_id,
                            dist_q_c,
                            sign_only,
                            resident,
                            metrics.as_ref(),
                        )
                        .await?;
                        cached_slots[cursor + offset] = Some(loaded);
                    }
                } else {
                    let fetched = stream::iter(miss_positions.into_iter())
                        .map(|(offset, (part_id, dist_q_c))| {
                            let idx = index.clone();
                            let res = resident_handle.clone();
                            let met = metrics.clone();
                            async move {
                                let store = res
                                    .loaded_store()
                                    .ok_or_else(|| Error::internal("resident store unloaded"))?;
                                let loaded = load_direct_part(
                                    &idx,
                                    part_id,
                                    dist_q_c,
                                    sign_only,
                                    store,
                                    met.as_ref(),
                                )
                                .await?;
                                Ok::<_, Error>((offset, loaded))
                            }
                        })
                        .buffered(prepare_parallelism)
                        .collect::<Vec<_>>()
                        .await;
                    for item in fetched {
                        let (offset, loaded) = item?;
                        cached_slots[cursor + offset] = Some(loaded);
                    }
                }

                let mut loaded_parts = Vec::with_capacity(slice_len);
                for slot in &mut cached_slots[cursor..chunk_end] {
                    if let Some(part) = slot.take() {
                        loaded_parts.push(part);
                    }
                }
                cursor = chunk_end;

                heap = score_direct_parts(
                    &index,
                    &raw_query,
                    loaded_parts,
                    heap,
                    heap_capacity,
                    query.lower_bound,
                    query.upper_bound,
                    approx_mode,
                    need_ex,
                    max_scoring_tasks,
                    &mask,
                    &resident_handle,
                    &metrics,
                )
                .await?;
            }
        }
        heap
    };

    let batch = global_heap_to_batch(heap, metrics.as_ref())?;
    Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
        VECTOR_RESULT_SCHEMA.clone(),
        stream::once(async move { Ok(batch) }),
    ))))
}

#[allow(clippy::too_many_arguments)]
async fn score_direct_parts(
    index: &Arc<RabitIndex>,
    raw_query: &Arc<RabitRawQueryContext>,
    loaded_parts: Vec<LoadedDirectPart>,
    mut heap: BinaryHeap<OrderedNode<u64>>,
    heap_capacity: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    approx_mode: ApproxMode,
    need_ex: bool,
    max_scoring_tasks: usize,
    mask: &Option<Arc<RowAddrMask>>,
    resident_handle: &ResidentColumns,
    metrics: &Arc<dyn MetricsCollector>,
) -> Result<BinaryHeap<OrderedNode<u64>>> {
    let total_rows: usize = loaded_parts.iter().map(|p| p.row_range.len()).sum();
    metrics.record_comparisons(total_rows);
    if total_rows == 0 {
        return Ok(heap);
    }

    if total_rows <= DIRECT_INLINE_ROWS || max_scoring_tasks == 1 {
        let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
        let resident = resident_handle
            .loaded_store()
            .ok_or_else(|| Error::internal("resident store unloaded"))?;
        with_tl_u8_scratch(|u8_scratch| -> Result<()> {
            for part in &loaded_parts {
                let n = part.row_range.len();
                let (calc, row_ids, has_tombstones) =
                    make_calculator(index, raw_query, part, resident, approx_mode, need_ex)?;
                calc.accumulate_topk_range_with_scratch(
                    0..n,
                    heap_capacity,
                    lower_bound,
                    upper_bound,
                    row_ids,
                    mask.as_deref(),
                    has_tombstones,
                    None,
                    &mut heap,
                    u8_scratch,
                );
            }
            Ok(())
        })?;
        return Ok(heap);
    }

    // Split both across and within large/skewed partitions along
    // `BATCH_SIZE = 32` boundaries and share the global `k`-th
    // exact bound atomically across all shards.
    let target_rows = (total_rows / max_scoring_tasks)
        .max(MIN_SHARD_ROWS)
        .div_ceil(BATCH_SIZE)
        * BATCH_SIZE;
    let mut shards: Vec<(usize, Range<usize>)> = Vec::new();
    for (part_idx, part) in loaded_parts.iter().enumerate() {
        let n = part.row_range.len();
        if n <= target_rows {
            shards.push((part_idx, 0..n));
        } else {
            let mut s = 0;
            while s < n {
                let e = (s + target_rows).min(n);
                shards.push((part_idx, s..e));
                s = e;
            }
        }
    }
    let task_count = shards.len().min(max_scoring_tasks);
    let mut task_groups: Vec<Vec<(usize, Range<usize>)>> = vec![Vec::new(); task_count];
    let mut task_rows = vec![0usize; task_count];
    shards.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()));
    for shard in shards {
        let lightest = task_rows
            .iter()
            .enumerate()
            .min_by_key(|&(_, &rows)| rows)
            .map(|(i, _)| i)
            .unwrap_or(0);
        task_rows[lightest] += shard.1.len();
        task_groups[lightest].push(shard);
    }
    task_groups.retain(|g| !g.is_empty());

    #[cfg(test)]
    if task_groups.len() > 1 {
        super::PARALLEL_SCORING_CHUNKS.fetch_add(1, Ordering::Relaxed);
    }

    let init_bound = if heap.len() >= heap_capacity {
        heap.peek().map_or(f32::INFINITY, |n| n.dist.0)
    } else {
        f32::INFINITY
    };
    let shared_bound = Arc::new(AtomicU32::new(f32_to_ordered_u32(init_bound)));
    let loaded_parts = Arc::new(loaded_parts);
    let mut first_heap = Some(heap);
    let tasks: Vec<_> = task_groups
        .into_iter()
        .map(|group| {
            let idx_clone = index.clone();
            let rq_clone = raw_query.clone();
            let parts_clone = loaded_parts.clone();
            let res_clone = resident_handle.clone();
            let mask_clone = mask.clone();
            let bound_clone = shared_bound.clone();
            let metrics_clone = metrics.clone();
            let mut local_heap = first_heap
                .take()
                .unwrap_or_else(|| BinaryHeap::with_capacity(heap_capacity));
            let queued = Instant::now();
            spawn_cpu(move || -> Result<BinaryHeap<OrderedNode<u64>>> {
                metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                let _search_timer = IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
                let store = res_clone.loaded_store().ok_or_else(|| {
                    Error::internal("resident store unloaded during parallel search")
                })?;
                with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                    for (part_idx, row_range) in group {
                        let part = &parts_clone[part_idx];
                        let (calc, row_ids, has_tombstones) = make_calculator(
                            &idx_clone,
                            &rq_clone,
                            part,
                            store,
                            approx_mode,
                            need_ex,
                        )?;
                        calc.accumulate_topk_range_with_scratch(
                            row_range,
                            heap_capacity,
                            lower_bound,
                            upper_bound,
                            row_ids,
                            mask_clone.as_deref(),
                            has_tombstones,
                            Some(bound_clone.as_ref()),
                            &mut local_heap,
                            u8_scratch,
                        );
                    }
                    Ok(())
                })?;
                Ok(local_heap)
            })
        })
        .collect();
    let heaps = futures::future::try_join_all(tasks).await?;
    Ok(merge_topk_heaps(heaps, heap_capacity))
}

/// Direct zero-copy batch search for native `IVF_RQ`.
///
/// Deduplicates probed partitions across all queries in the batch, loads each
/// distinct partition once, and scores queries in parallel with thread-local
/// scratch buffers (zero `StoreRows`, `RecordBatch`, or metadata cloning).
pub(super) async fn search_rabit_direct_batch(
    index: Arc<RabitIndex>,
    query: Query,
    partitions_per_query: Vec<Arc<UInt32Array>>,
    q_c_dists_per_query: Vec<Arc<Float32Array>>,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<Option<Vec<RecordBatch>>> {
    let query_count = partitions_per_query.len();
    if q_c_dists_per_query.len() != query_count {
        return Err(Error::invalid_input(format!(
            "batch partition search: {query_count} query partition lists but {} distance lists",
            q_c_dists_per_query.len()
        )));
    }
    if query_count == 0 {
        return Ok(Some(Vec::new()));
    }
    if !query.key.len().is_multiple_of(query_count) {
        return Err(Error::invalid_input(format!(
            "batch partition search: query key length {} is not divisible by query count {query_count}",
            query.key.len()
        )));
    }
    let factor = query.refine_factor.unwrap_or(1);
    if factor == 0 {
        return Err(Error::invalid_input(
            "refine_factor must be positive, got 0",
        ));
    }
    let heap_capacity = query.k.checked_mul(factor as usize).ok_or_else(|| {
        Error::invalid_input(format!(
            "RaBitQ candidate count overflow: k={}, refine_factor={factor}",
            query.k
        ))
    })?;

    for query_index in 0..query_count {
        if partitions_per_query[query_index].len() != q_c_dists_per_query[query_index].len() {
            return Err(Error::invalid_input(format!(
                "batch partition search: query {query_index} has {} partitions but {} distances",
                partitions_per_query[query_index].len(),
                q_c_dists_per_query[query_index].len()
            )));
        }
    }

    if heap_capacity == 0 {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(vec![empty; query_count]));
    }

    {
        let _wait_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::PrefilterWait);
        pre_filter.wait_for_ready().await?;
    }
    if pre_filter.selects_nothing() {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(vec![empty; query_count]));
    }
    if pre_filter.needs_partition_row_ids() {
        return Ok(None);
    }

    let resident_handle = index.storage.resident_columns().clone();
    if resident_handle.loaded_store().is_none() {
        return Ok(None);
    }

    // Fall back to the chunked batch reader if the cache cannot hold the index.
    let estimated_aux_bytes = index.storage.reader().metadata().num_data_bytes as usize;
    if query.approx_mode == ApproxMode::Normal
        && index.storage.supports_candidate_reads()
        && index
            .raw_cache
            .capacity_bytes()
            .is_some_and(|cap| cap > 0 && estimated_aux_bytes > cap)
    {
        return Ok(None);
    }

    let dim = query.key.len() / query_count;
    let mut raw_queries = Vec::with_capacity(query_count);
    for query_index in 0..query_count {
        let slice = query.key.slice(query_index * dim, dim);
        let Some(rq) = index.prepare_rq_raw_query_context(&slice)? else {
            return Ok(None);
        };
        raw_queries.push(rq);
    }
    let raw_queries = Arc::new(raw_queries);

    // Collect distinct non-empty partitions probed across the batch.
    let mut unique_parts: HashSet<usize> = HashSet::new();
    let mut per_query_probes: Vec<Vec<(usize, f32)>> = Vec::with_capacity(query_count);
    let mut total_comparisons = 0usize;
    for (parts, dists) in partitions_per_query.iter().zip(q_c_dists_per_query.iter()) {
        let mut probes = Vec::with_capacity(parts.len());
        for (&p, &d) in parts.values().iter().zip(dists.values().iter()) {
            let pid = p as usize;
            let sz = index.storage.partition_size(pid);
            if sz > 0 {
                unique_parts.insert(pid);
                probes.push((pid, d));
                total_comparisons = total_comparisons.saturating_add(sz);
            }
        }
        per_query_probes.push(probes);
    }
    metrics.record_comparisons(total_comparisons);
    if unique_parts.is_empty() {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(vec![empty; query_count]));
    }

    let sign_only = query.approx_mode == ApproxMode::Fast;
    let need_ex = !sign_only;
    let approx_mode = query.approx_mode;

    // Load every unique partition once (synchronous fast path for warm hits).
    let mut loaded_map: HashMap<usize, LoadedDirectPart> =
        HashMap::with_capacity(unique_parts.len());
    let mut misses: Vec<usize> = Vec::new();
    for pid in unique_parts {
        if let Some(hit) =
            try_load_direct_part_immediate(&index, pid, 0.0, sign_only, metrics.as_ref())
        {
            loaded_map.insert(pid, hit);
        } else {
            misses.push(pid);
        }
    }
    if !misses.is_empty() {
        let prepare_parallelism = get_num_compute_intensive_cpus().max(1);
        let fetched = stream::iter(misses.into_iter())
            .map(|pid| {
                let idx = index.clone();
                let res = resident_handle.clone();
                let met = metrics.clone();
                async move {
                    let store = res
                        .loaded_store()
                        .ok_or_else(|| Error::internal("resident store unloaded"))?;
                    let part =
                        load_direct_part(&idx, pid, 0.0, sign_only, store, met.as_ref()).await?;
                    Ok::<_, Error>((pid, part))
                }
            })
            .buffered(prepare_parallelism)
            .collect::<Vec<_>>()
            .await;
        for item in fetched {
            let (pid, part) = item?;
            loaded_map.insert(pid, part);
        }
    }

    let _active_guard = ActiveSearchGuard::enter();
    let max_scoring_tasks = match query.query_parallelism {
        1 => 1,
        n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
        _ => _active_guard.effective_tasks(get_num_compute_intensive_cpus().max(1)),
    };
    let mask: Option<Arc<RowAddrMask>> = (!pre_filter.is_empty()).then(|| pre_filter.mask());
    let loaded_map = Arc::new(loaded_map);
    let per_query_probes = Arc::new(per_query_probes);
    let lower_bound = query.lower_bound;
    let upper_bound = query.upper_bound;

    let score_query_slice = move |idx: &RabitIndex,
                                  rqs: &[Arc<RabitRawQueryContext>],
                                  probes_all: &[Vec<(usize, f32)>],
                                  parts_map: &HashMap<usize, LoadedDirectPart>,
                                  store: &ResidentColumnStore,
                                  mask_ref: Option<&RowAddrMask>,
                                  q_range: Range<usize>,
                                  met: &dyn MetricsCollector|
          -> Result<Vec<RecordBatch>> {
        let mut out = Vec::with_capacity(q_range.len());
        with_tl_u8_scratch(|u8_scratch| -> Result<()> {
            for qi in q_range {
                let rq = &rqs[qi];
                let mut heap = BinaryHeap::<OrderedNode<u64>>::with_capacity(heap_capacity);
                for &(pid, dist_q_c) in &probes_all[qi] {
                    let part = parts_map.get(&pid).ok_or_else(|| {
                        Error::internal(format!("missing preloaded partition {pid}"))
                    })?;
                    let n = part.row_range.len();
                    let slices = resident_slices(
                        store,
                        part.row_range.clone(),
                        part.translated_row_ids.as_deref(),
                    )?;
                    let (sign_bytes, ex_bytes, ex_code_len) =
                        code_slices(part.codes.batch(), need_ex)?;
                    let rotated_centroid =
                        rotated_partition_centroid_slice(idx.rq_search_cache.as_deref(), pid);
                    let calc = RabitDistCalculator::from_native_raw_query(
                        idx.storage.metadata(),
                        idx.distance_type,
                        rq,
                        dist_q_c,
                        rotated_centroid,
                        sign_bytes,
                        ex_bytes,
                        ex_code_len,
                        slices.add_factors,
                        slices.scale_factors,
                        slices.error_factors,
                        slices.ex_add_factors,
                        slices.ex_scale_factors,
                        approx_mode,
                    );
                    calc.accumulate_topk_range_with_scratch(
                        0..n,
                        heap_capacity,
                        lower_bound,
                        upper_bound,
                        slices.row_ids,
                        mask_ref,
                        part.translated_row_ids.is_some(),
                        None,
                        &mut heap,
                        u8_scratch,
                    );
                }
                out.push(global_heap_to_batch(heap, met)?);
            }
            Ok(())
        })?;
        Ok(out)
    };

    let task_count = query_count.min(max_scoring_tasks);
    if task_count <= 1 || total_comparisons <= DIRECT_INLINE_ROWS {
        let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
        let store = resident_handle
            .loaded_store()
            .ok_or_else(|| Error::internal("resident store unloaded"))?;
        let batches = score_query_slice(
            &index,
            &raw_queries,
            &per_query_probes,
            &loaded_map,
            store,
            mask.as_deref(),
            0..query_count,
            metrics.as_ref(),
        )?;
        return Ok(Some(batches));
    }

    let queries_per_task = query_count.div_ceil(task_count);
    let mut tasks = Vec::with_capacity(task_count);
    let mut q_start = 0;
    while q_start < query_count {
        let q_end = (q_start + queries_per_task).min(query_count);
        let idx_clone = index.clone();
        let rqs_clone = raw_queries.clone();
        let probes_clone = per_query_probes.clone();
        let parts_clone = loaded_map.clone();
        let res_clone = resident_handle.clone();
        let mask_clone = mask.clone();
        let met_clone = metrics.clone();
        let queued = Instant::now();
        tasks.push(spawn_cpu(move || -> Result<Vec<RecordBatch>> {
            met_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
            let _search_timer = IndexTimer::new(met_clone.as_ref(), IndexTiming::Search);
            let store = res_clone
                .loaded_store()
                .ok_or_else(|| Error::internal("resident store unloaded during batch search"))?;
            score_query_slice(
                &idx_clone,
                &rqs_clone,
                &probes_clone,
                &parts_clone,
                store,
                mask_clone.as_deref(),
                q_start..q_end,
                met_clone.as_ref(),
            )
        }));
        q_start = q_end;
    }

    let chunks = futures::future::try_join_all(tasks).await?;
    let mut batches = Vec::with_capacity(query_count);
    for mut chunk in chunks {
        batches.append(&mut chunk);
    }
    Ok(Some(batches))
}
