// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Zero-copy, intra-partition parallel direct search for native `IVF_RQ`
//! (`IVFIndex<FlatIndex, RabitQuantizer>`), supporting both resident-column
//! (`EntryColumns::Codes`) and non-resident (`EntryColumns::All`) storage.

use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap};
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
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::partition_codes::{PartitionCodes, PartitionCodesKey};
use lance_index::vector::bq::planes::{EntryColumns, PlaneBatch};
use lance_index::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RabitDistCalculator, f32_to_ordered_u32,
};
use lance_index::vector::bq::transform::{
    ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN,
    SCALE_FACTORS_COLUMN,
};
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::graph::{OrderedFloat, OrderedNode};
use lance_index::vector::storage::{
    ExIndex, GatherPlan, GatheredRabitEx, OriginLatencyClass, PlaneSource, RabitRawQueryContext,
    ResidentColumnStore, ResidentColumns, TranslatedRowAddresses,
};
use lance_index::vector::{ApproxMode, Query, VECTOR_RESULT_SCHEMA};
use lance_linalg::simd::dist_table::BATCH_SIZE;
use lance_select::RowAddrMask;
use tracing::info;

use super::rabit_scan::RabitIndex;
use super::{
    GLOBAL_TOPK_CHUNK_BYTES, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS, IO_TYPE_LOAD_VECTOR_PART,
    IVFPartitionKey, PartitionEntry, TRACE_IO_EVENTS, global_heap_to_batch, merge_topk_heaps,
    rotated_partition_centroid_slice,
};

/// Row count below which scoring runs inline on the current task rather than
/// paying Rayon/CPU-pool dispatch overhead.
const DIRECT_INLINE_ROWS: usize = 4096;

/// Minimum rows per parallel scoring shard (aligned to `BATCH_SIZE = 32`).
const MIN_SHARD_ROWS: usize = 2048;

/// Minimum per-row blocked ex-code width required before switching a constrained
/// cache to two-stage `sign -> lazy ex` scanning (256 B/row = 512d at 4-bit ex).
/// For lower-dimensional vectors (e.g. 128d = 64 B/row), whole-partition
/// parallel loads are small enough that LRU partition caching outperforms serial
/// sparse ex-code gathers (and the 1-bit sign bound is wider at low `dim`).
const MIN_TWO_STAGE_EX_CODE_BYTES: usize = 256;

/// Number of concurrent direct RaBitQ searches currently in flight.
/// Used to adapt per-query intra-partition fan-out so single queries can use
/// all available cores while high-concurrency workloads avoid oversubscribing
/// the CPU pool.
static ACTIVE_DIRECT_SEARCHES: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static DIRECT_SINGLE_HITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static DIRECT_BATCH_HITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static CONSTRAINED_TWO_STAGE_HITS: AtomicUsize = AtomicUsize::new(0);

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
    FullPartition(Arc<PartitionEntry<FlatIndex, RabitQuantizer>>),
    SignPlane(Arc<PlaneBatch>),
}

impl CodeSource {
    fn batch(&self) -> &RecordBatch {
        match self {
            Self::Partition(codes) => &codes.0,
            Self::FullPartition(entry) => entry.storage.batch(),
            Self::SignPlane(plane) => &plane.0,
        }
    }

    fn has_full_ex_codes(&self) -> bool {
        matches!(self, Self::Partition(_) | Self::FullPartition(_))
            && self
                .batch()
                .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                .is_some()
    }
}

struct LoadedDirectPart {
    partition_id: usize,
    dist_q_c: f32,
    row_range: Range<usize>,
    codes: CodeSource,
    translated_row_ids: Option<Arc<TranslatedRowAddresses>>,
}

impl LoadedDirectPart {
    fn num_rows(&self) -> usize {
        self.codes.batch().num_rows()
    }

    fn has_tombstones(&self) -> bool {
        match &self.codes {
            CodeSource::FullPartition(entry) => entry.storage.sign_rows_may_have_tombstones(),
            CodeSource::Partition(_) | CodeSource::SignPlane(_) => {
                self.translated_row_ids.is_some()
            }
        }
    }
}

fn resolve_resident(handle: Option<&ResidentColumns>) -> Result<Option<&ResidentColumnStore>> {
    match handle {
        Some(h) => Ok(Some(h.loaded_store().ok_or_else(|| {
            Error::internal("resident store unloaded during direct search")
        })?)),
        None => Ok(None),
    }
}

struct SmallColSlices<'a> {
    row_ids: &'a [u64],
    add_factors: &'a [f32],
    scale_factors: &'a [f32],
    error_factors: Option<&'a [f32]>,
    ex_add_factors: Option<&'a [f32]>,
    ex_scale_factors: Option<&'a [f32]>,
}

fn batch_f32_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a [f32]> {
    Ok(batch
        .column_by_name(name)
        .ok_or_else(|| Error::internal(format!("partition batch missing {name}")))?
        .as_primitive::<Float32Type>()
        .values())
}

fn opt_batch_f32_col<'a>(batch: &'a RecordBatch, name: &str) -> Option<&'a [f32]> {
    batch
        .column_by_name(name)
        .map(|col| col.as_primitive::<Float32Type>().values().as_ref())
}

fn small_col_slices<'a>(
    resident: Option<&'a ResidentColumnStore>,
    part: &'a LoadedDirectPart,
) -> Result<SmallColSlices<'a>> {
    // A full cached partition entry (`EntryColumns::All`) already holds its
    // own normalized, FRI-remapped small columns directly inside its batch.
    if let CodeSource::FullPartition(entry) = &part.codes {
        let batch = entry.storage.batch();
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::internal("full partition batch missing _rowid"))?
            .as_primitive::<UInt64Type>()
            .values();
        return Ok(SmallColSlices {
            row_ids,
            add_factors: batch_f32_col(batch, ADD_FACTORS_COLUMN)?,
            scale_factors: batch_f32_col(batch, SCALE_FACTORS_COLUMN)?,
            error_factors: opt_batch_f32_col(batch, ERROR_FACTORS_COLUMN),
            ex_add_factors: opt_batch_f32_col(batch, EX_ADD_FACTORS_COLUMN),
            ex_scale_factors: opt_batch_f32_col(batch, EX_SCALE_FACTORS_COLUMN),
        });
    }

    if let Some(store) = resident {
        let row_range = part.row_range.clone();
        let row_ids: &'a [u64] = match part.translated_row_ids.as_deref() {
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
        return Ok(SmallColSlices {
            row_ids,
            add_factors: f32_slice(ADD_FACTORS_COLUMN)?,
            scale_factors: f32_slice(SCALE_FACTORS_COLUMN)?,
            error_factors: opt_f32_slice(ERROR_FACTORS_COLUMN),
            ex_add_factors: opt_f32_slice(EX_ADD_FACTORS_COLUMN),
            ex_scale_factors: opt_f32_slice(EX_SCALE_FACTORS_COLUMN),
        });
    }

    let batch = part.codes.batch();
    let row_ids: &'a [u64] = match part.translated_row_ids.as_deref() {
        Some(t) => t.0.values().as_ref(),
        None => batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::internal("plane batch missing _rowid"))?
            .as_primitive::<UInt64Type>()
            .values(),
    };
    Ok(SmallColSlices {
        row_ids,
        add_factors: batch_f32_col(batch, ADD_FACTORS_COLUMN)?,
        scale_factors: batch_f32_col(batch, SCALE_FACTORS_COLUMN)?,
        error_factors: opt_batch_f32_col(batch, ERROR_FACTORS_COLUMN),
        ex_add_factors: opt_batch_f32_col(batch, EX_ADD_FACTORS_COLUMN),
        ex_scale_factors: opt_batch_f32_col(batch, EX_SCALE_FACTORS_COLUMN),
    })
}

struct CodeSlices<'a> {
    sign: &'a [u8],
    ex: Option<&'a [u8]>,
    ex_code_len: usize,
}

fn code_slices(batch: &RecordBatch, need_ex: bool) -> Result<CodeSlices<'_>> {
    let sign_fsl = batch
        .column_by_name(RABIT_CODE_COLUMN)
        .ok_or_else(|| Error::internal("partition codes missing sign codes"))?
        .as_fixed_size_list();
    let sign_bytes = sign_fsl.values().as_primitive::<UInt8Type>().values();
    if !need_ex {
        return Ok(CodeSlices {
            sign: sign_bytes,
            ex: None,
            ex_code_len: 0,
        });
    }
    let ex_fsl = batch
        .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
        .ok_or_else(|| Error::internal("partition codes missing blocked ex codes"))?
        .as_fixed_size_list();
    let ex_code_len = ex_fsl.value_length() as usize;
    let ex_bytes = ex_fsl.values().as_primitive::<UInt8Type>().values();
    Ok(CodeSlices {
        sign: sign_bytes,
        ex: Some(ex_bytes),
        ex_code_len,
    })
}

fn make_calculator<'a>(
    index: &'a RabitIndex,
    raw_query: &'a RabitRawQueryContext,
    part: &'a LoadedDirectPart,
    resident: Option<&'a ResidentColumnStore>,
    approx_mode: ApproxMode,
    need_ex: bool,
) -> Result<(RabitDistCalculator<'a>, &'a [u64], bool)> {
    let slices = small_col_slices(resident, part)?;
    let codes = code_slices(part.codes.batch(), need_ex)?;
    let rotated_centroid =
        rotated_partition_centroid_slice(index.rq_search_cache.as_deref(), part.partition_id);
    let calc = RabitDistCalculator::from_native_raw_query(
        index.storage.metadata(),
        index.distance_type,
        raw_query,
        part.dist_q_c,
        rotated_centroid,
        codes.sign,
        codes.ex,
        codes.ex_code_len,
        slices.add_factors,
        slices.scale_factors,
        slices.error_factors,
        slices.ex_add_factors,
        slices.ex_scale_factors,
        approx_mode,
    );
    Ok((calc, slices.row_ids, part.has_tombstones()))
}

/// Synchronous warm-hit lookup for a single partition, avoiding async future
/// allocation and `FuturesOrdered` overhead when codes (and FRI row IDs) are
/// already resident in the in-memory cache.
fn try_load_direct_part_immediate(
    index: &RabitIndex,
    partition_id: usize,
    dist_q_c: f32,
    sign_only: bool,
    resident_enabled: bool,
    metrics: &dyn MetricsCollector,
) -> Option<LoadedDirectPart> {
    if !resident_enabled {
        let part_key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(partition_id);
        if let Some(entry) = index.index_cache.try_get_immediate_with_key(&part_key) {
            metrics.record_index_cache_hit();
            return Some(LoadedDirectPart {
                partition_id,
                dist_q_c,
                row_range: index.storage.partition_row_range(partition_id),
                codes: CodeSource::FullPartition(entry),
                translated_row_ids: None,
            });
        }
        if !sign_only {
            return None;
        }
        let translated_row_ids = if index.storage.is_remapped() {
            Some(
                index
                    .storage
                    .try_get_translated_row_ids_immediate(partition_id)?,
            )
        } else {
            None
        };
        let plane_key = index.storage.plane_key(partition_id, 0);
        let plane = index.raw_cache.try_get_immediate_with_key(&plane_key)?;
        metrics.record_index_cache_hit();
        return Some(LoadedDirectPart {
            partition_id,
            dist_q_c,
            row_range: index.storage.partition_row_range(partition_id),
            codes: CodeSource::SignPlane(plane),
            translated_row_ids,
        });
    }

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
    resident: Option<&ResidentColumnStore>,
    metrics: &dyn MetricsCollector,
) -> Result<LoadedDirectPart> {
    let row_range = index.storage.partition_row_range(partition_id);
    let io_stats = metrics.io_stats();

    if resident.is_none() {
        let part_key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(partition_id);
        if sign_only {
            let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
            if let Some(entry) = index.index_cache.get_with_key(&part_key).await {
                metrics.record_index_cache_hit();
                return Ok(LoadedDirectPart {
                    partition_id,
                    dist_q_c,
                    row_range,
                    codes: CodeSource::FullPartition(entry),
                    translated_row_ids: None,
                });
            }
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
            let translated_row_ids = if index.storage.is_remapped() {
                let raw_row_ids = plane
                    .0
                    .column_by_name(ROW_ID)
                    .ok_or_else(|| Error::internal("sign plane missing _rowid"))?
                    .as_primitive::<UInt64Type>();
                index
                    .storage
                    .load_translated_row_ids(partition_id, raw_row_ids.values())
                    .await?
            } else {
                None
            };
            return Ok(LoadedDirectPart {
                partition_id,
                dist_q_c,
                row_range,
                codes: CodeSource::SignPlane(plane),
                translated_row_ids,
            });
        }

        // Full partition load under `EntryColumns::All` reuses `IVFPartitionKey`
        // in `index.index_cache` and records its own PartitionLoad timing/metrics.
        let entry = index.load_partition(partition_id, true, metrics).await?;
        return Ok(LoadedDirectPart {
            partition_id,
            dist_q_c,
            row_range,
            codes: CodeSource::FullPartition(entry),
            translated_row_ids: None,
        });
    }

    let resident = resident.expect("checked Some above");
    let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);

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
///
/// When stage 1 already hit a full cached `PartitionCodes` entry, ex-codes are
/// read directly from local memory with zero extra I/O. Otherwise, plane 1
/// residence, survivor density, and `index.origin_latency()` pick between
/// resident, sparse, and whole-plane fetches.
#[allow(clippy::too_many_arguments)]
async fn search_rabit_constrained_two_stage(
    index: Arc<RabitIndex>,
    query: Query,
    raw_query: Arc<RabitRawQueryContext>,
    non_empty: Vec<(usize, f32)>,
    heap_capacity: usize,
    max_scoring_tasks: usize,
    mask: Option<Arc<RowAddrMask>>,
    resident_handle: Option<ResidentColumns>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<BinaryHeap<OrderedNode<u64>>> {
    let mut heap = BinaryHeap::<OrderedNode<u64>>::with_capacity(heap_capacity);
    let query_lower = query.lower_bound.unwrap_or(f32::MIN);
    let query_upper = query.upper_bound.unwrap_or(f32::MAX);
    let resident_enabled = resident_handle.is_some();

    for (partition_id, dist_q_c) in non_empty {
        let resident = resolve_resident(resident_handle.as_ref())?;
        let part = Arc::new(
            if let Some(hit) = try_load_direct_part_immediate(
                &index,
                partition_id,
                dist_q_c,
                true,
                resident_enabled,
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
        let n = part.num_rows();
        if n == 0 {
            continue;
        }
        metrics.record_comparisons(n);

        // Stage 1: sign-only scan with current exact heap threshold.
        let threshold = (heap.len() >= heap_capacity)
            .then(|| heap.peek().map(|w| w.dist.0))
            .flatten();
        let mut survivors: Vec<(f32, f32, u32, u64)> = if n <= DIRECT_INLINE_ROWS {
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
        } else if max_scoring_tasks == 1 {
            let idx_clone = index.clone();
            let rq_clone = raw_query.clone();
            let part_clone = part.clone();
            let res_clone = resident_handle.clone();
            let mask_clone = mask.clone();
            let upper = query.upper_bound;
            let metrics_clone = metrics.clone();
            let queued = Instant::now();
            spawn_cpu(move || -> Result<Vec<(f32, f32, u32, u64)>> {
                metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                let _search_timer = IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
                let store = resolve_resident(res_clone.as_ref())?;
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
                        0..n,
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
            })
            .await?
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
                    let store = resolve_resident(res_clone.as_ref())?;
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
        // Offload large survivor sorts to the CPU pool so the async executor is
        // never blocked on a large first partition.
        if survivors.len() > DIRECT_INLINE_ROWS {
            survivors = spawn_cpu(move || {
                survivors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
                Ok::<_, Error>(survivors)
            })
            .await?;
        } else {
            survivors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        }

        // Fast path: if Stage 1 already hit a full cached partition entry
        // (`PartitionCodes` or `FullPartition`), score survivors directly from
        // its in-memory ex-codes without issuing any origin or plane gather I/O.
        if part.codes.has_full_ex_codes() {
            if survivors.len() > DIRECT_INLINE_ROWS {
                let idx_clone = index.clone();
                let rq_clone = raw_query.clone();
                let part_clone = part.clone();
                let res_clone = resident_handle.clone();
                let metrics_clone = metrics.clone();
                let queued = Instant::now();
                heap = spawn_cpu(move || -> Result<BinaryHeap<OrderedNode<u64>>> {
                    metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                    let _search_timer =
                        IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
                    let store = resolve_resident(res_clone.as_ref())?;
                    let (calc, _, _) = make_calculator(
                        &idx_clone,
                        &rq_clone,
                        &part_clone,
                        store,
                        ApproxMode::Normal,
                        false,
                    )?;
                    let ex_fsl = part_clone
                        .codes
                        .batch()
                        .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                        .ok_or_else(|| Error::internal("partition missing blocked ex codes"))?
                        .as_fixed_size_list();
                    let row_bytes = ex_fsl.value_length() as usize;
                    let ex_bytes = ex_fsl.values().as_primitive::<UInt8Type>().values();
                    for &(lb, binary_ip, local_id, rid) in &survivors {
                        if heap.len() >= heap_capacity
                            && heap.peek().is_some_and(|w| lb >= w.dist.0)
                        {
                            break;
                        }
                        let ex_pos = local_id as usize;
                        let ex_row = &ex_bytes[ex_pos * row_bytes..(ex_pos + 1) * row_bytes];
                        let exact_dist =
                            calc.exact_distance_with_ex_code(ex_pos, binary_ip, ex_row);
                        if exact_dist < query_lower || exact_dist >= query_upper {
                            continue;
                        }
                        let dist = OrderedFloat(exact_dist);
                        if heap.len() < heap_capacity {
                            heap.push(OrderedNode::new(rid, dist));
                        } else if heap.peek().is_some_and(|worst| worst.dist > dist)
                            && let Some(mut top) = heap.peek_mut()
                        {
                            top.id = rid;
                            top.dist = dist;
                        }
                    }
                    Ok(heap)
                })
                .await?;
            } else {
                let (calc, _, _) = make_calculator(
                    &index,
                    &raw_query,
                    &part,
                    resident,
                    ApproxMode::Normal,
                    false,
                )?;
                let ex_fsl = part
                    .codes
                    .batch()
                    .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                    .ok_or_else(|| Error::internal("partition missing blocked ex codes"))?
                    .as_fixed_size_list();
                let row_bytes = ex_fsl.value_length() as usize;
                let ex_bytes = ex_fsl.values().as_primitive::<UInt8Type>().values();
                for &(lb, binary_ip, local_id, rid) in &survivors {
                    if heap.len() >= heap_capacity && heap.peek().is_some_and(|w| lb >= w.dist.0) {
                        break;
                    }
                    let ex_pos = local_id as usize;
                    let ex_row = &ex_bytes[ex_pos * row_bytes..(ex_pos + 1) * row_bytes];
                    let exact_dist = calc.exact_distance_with_ex_code(ex_pos, binary_ip, ex_row);
                    if exact_dist < query_lower || exact_dist >= query_upper {
                        continue;
                    }
                    let dist = OrderedFloat(exact_dist);
                    if heap.len() < heap_capacity {
                        heap.push(OrderedNode::new(rid, dist));
                    } else if heap.peek().is_some_and(|worst| worst.dist > dist)
                        && let Some(mut top) = heap.peek_mut()
                    {
                        top.id = rid;
                        top.dist = dist;
                    }
                }
            }
            continue;
        }

        let (calc, _, _) = make_calculator(
            &index,
            &raw_query,
            &part,
            resident,
            ApproxMode::Normal,
            false,
        )?;

        // Retain a whole-plane batch if a resident or whole-plane fetch returns
        // all ex rows for this partition so subsequent survivor batches do zero I/O.
        let mut cached_whole_ex: Option<RecordBatch> = None;
        let plane1_resident = index
            .raw_cache
            .peek_resident_with_key(&index.storage.plane_key(partition_id, 1))
            .await;

        let mut cursor = 0usize;
        while cursor < survivors.len() {
            if heap.len() >= heap_capacity
                && heap.peek().is_some_and(|w| survivors[cursor].0 >= w.dist.0)
            {
                break;
            }
            if let Some(whole_batch) = &cached_whole_ex {
                let ex_fsl = whole_batch
                    .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                    .ok_or_else(|| Error::internal("whole ex batch missing blocked ex codes"))?
                    .as_fixed_size_list();
                let row_bytes = ex_fsl.value_length() as usize;
                let ex_bytes = ex_fsl.values().as_primitive::<UInt8Type>().values();
                let batch_ex_factors = if resident.is_none() {
                    Some((
                        batch_f32_col(whole_batch, EX_ADD_FACTORS_COLUMN)?,
                        batch_f32_col(whole_batch, EX_SCALE_FACTORS_COLUMN)?,
                    ))
                } else {
                    None
                };
                for &(lb, binary_ip, local_id, rid) in &survivors[cursor..] {
                    if heap.len() >= heap_capacity && heap.peek().is_some_and(|w| lb >= w.dist.0) {
                        break;
                    }
                    let ex_pos = local_id as usize;
                    let ex_row = &ex_bytes[ex_pos * row_bytes..(ex_pos + 1) * row_bytes];
                    let exact_dist = if let Some((ex_add, ex_scale)) = batch_ex_factors {
                        calc.exact_distance_with_ex_code_and_factors(
                            binary_ip,
                            ex_row,
                            ex_add[ex_pos],
                            ex_scale[ex_pos],
                        )
                    } else {
                        calc.exact_distance_with_ex_code(ex_pos, binary_ip, ex_row)
                    };
                    if exact_dist < query_lower || exact_dist >= query_upper {
                        continue;
                    }
                    let dist = OrderedFloat(exact_dist);
                    if heap.len() < heap_capacity {
                        heap.push(OrderedNode::new(rid, dist));
                    } else if heap.peek().is_some_and(|worst| worst.dist > dist)
                        && let Some(mut top) = heap.peek_mut()
                    {
                        top.id = rid;
                        top.dist = dist;
                    }
                }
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

            let gather_plan = if plane1_resident {
                GatherPlan {
                    planes: [PlaneSource::Resident, PlaneSource::Resident],
                    origin_whole: [false, false],
                }
            } else {
                let origin_whole = match index.origin_latency() {
                    OriginLatencyClass::High => offsets.len() * 8 >= n || offsets.len() >= 128,
                    OriginLatencyClass::Low => offsets.len() * 4 >= n,
                };
                GatherPlan {
                    planes: [PlaneSource::Sparse, PlaneSource::Sparse],
                    origin_whole: [origin_whole, false],
                }
            };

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
            let batch_ex_factors = if resident.is_none() {
                Some((
                    batch_f32_col(&ex_batch, EX_ADD_FACTORS_COLUMN)?,
                    batch_f32_col(&ex_batch, EX_SCALE_FACTORS_COLUMN)?,
                ))
            } else {
                None
            };

            for (compact_idx, &(local_id, lb, binary_ip, rid)) in batch_rows.iter().enumerate() {
                if heap.len() >= heap_capacity && heap.peek().is_some_and(|w| lb >= w.dist.0) {
                    continue;
                }
                let ex_pos = match ex_index {
                    ExIndex::Compact => compact_idx,
                    ExIndex::Identity => local_id as usize,
                };
                let ex_row = &ex_bytes[ex_pos * row_bytes..(ex_pos + 1) * row_bytes];
                let exact_dist = if let Some((ex_add, ex_scale)) = batch_ex_factors {
                    calc.exact_distance_with_ex_code_and_factors(
                        binary_ip,
                        ex_row,
                        ex_add[ex_pos],
                        ex_scale[ex_pos],
                    )
                } else {
                    calc.exact_distance_with_ex_code(local_id as usize, binary_ip, ex_row)
                };
                if exact_dist < query_lower || exact_dist >= query_upper {
                    continue;
                }
                let dist = OrderedFloat(exact_dist);
                if heap.len() < heap_capacity {
                    heap.push(OrderedNode::new(rid, dist));
                } else if heap.peek().is_some_and(|worst| worst.dist > dist)
                    && let Some(mut top) = heap.peek_mut()
                {
                    top.id = rid;
                    top.dist = dist;
                }
            }
            if ex_index == ExIndex::Identity {
                cached_whole_ex = Some(ex_batch);
            }
        }
    }

    Ok(heap)
}

/// Direct zero-copy search for native `IVF_RQ` (`IVFIndex<FlatIndex, RabitQuantizer>`).
/// Returns `Ok(None)` when the request requires fallback to the generic pipeline
/// (e.g., custom non-mask-equivalent prefilter).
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
    if !pre_filter.is_empty() && !pre_filter.is_mask_equivalent() {
        return Ok(None);
    }

    let Some(raw_query) = index.prepare_rq_raw_query_context(&query.key)? else {
        return Ok(None);
    };
    let resident_handle = if index.storage.entry_columns() == EntryColumns::Codes {
        let handle = index.storage.resident_columns().clone();
        if handle.loaded_store().is_none() {
            return Ok(None);
        }
        Some(handle)
    } else {
        None
    };
    let resident_enabled = resident_handle.is_some();

    // Validate partition bounds and filter out empty partitions up front.
    let num_partitions = index.storage.ivf().num_partitions();
    let mut non_empty = Vec::with_capacity(end_idx - start_idx);
    for idx in start_idx..end_idx {
        let part_id = partitions.value(idx) as usize;
        if part_id >= num_partitions {
            return Err(Error::index(format!(
                "partition id {part_id} out of bounds for {num_partitions} partitions"
            )));
        }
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

    // Detect constrained cache where full partition codes cannot fit in cache
    // and per-row ex-codes are bulky enough that sign-plane caching + lazy
    // ex-code gathers beat parallel whole-partition loading.
    let meta = index.storage.metadata();
    let ex_code_bytes_per_row = lance_index::vector::bq::ex_dot::blocked_ex_code_bytes(
        meta.rotated_dim(),
        meta.num_bits.saturating_sub(1),
    );
    let estimated_aux_bytes = index.storage.reader().metadata().num_data_bytes as usize;
    let cache_constrained = query.approx_mode == ApproxMode::Normal
        && ex_code_bytes_per_row >= MIN_TWO_STAGE_EX_CODE_BYTES
        && index.storage.supports_candidate_reads()
        && index
            .raw_cache
            .capacity_bytes()
            .or_else(|| index.index_cache.capacity_bytes())
            .is_some_and(|cap| cap > 0 && estimated_aux_bytes > cap);

    let _active_guard = ActiveSearchGuard::enter();
    let mask: Option<Arc<RowAddrMask>> = (!pre_filter.is_empty()).then(|| pre_filter.mask());
    let max_scoring_tasks = match query.query_parallelism {
        1 => 1,
        n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
        _ => _active_guard.effective_tasks(get_num_compute_intensive_cpus().max(1)),
    };

    let heap = if cache_constrained {
        #[cfg(test)]
        CONSTRAINED_TWO_STAGE_HITS.fetch_add(1, Ordering::Relaxed);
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
                resident_enabled,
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
                resident_handle.as_ref(),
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
                }
                + if resident_enabled { 0 } else { 28 };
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
                if miss_positions.len() <= 1 {
                    let resident = resolve_resident(resident_handle.as_ref())?;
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
                    let fetched = stream::iter(miss_positions)
                        .map(|(offset, (part_id, dist_q_c))| {
                            let idx = index.clone();
                            let res = resident_handle.clone();
                            let met = metrics.clone();
                            async move {
                                let store = resolve_resident(res.as_ref())?;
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
                    resident_handle.as_ref(),
                    &metrics,
                )
                .await?;
            }
        }
        heap
    };

    #[cfg(test)]
    DIRECT_SINGLE_HITS.fetch_add(1, Ordering::Relaxed);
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
    resident_handle: Option<&ResidentColumns>,
    metrics: &Arc<dyn MetricsCollector>,
) -> Result<BinaryHeap<OrderedNode<u64>>> {
    let total_rows: usize = loaded_parts.iter().map(LoadedDirectPart::num_rows).sum();
    metrics.record_comparisons(total_rows);
    if total_rows == 0 {
        return Ok(heap);
    }

    if total_rows <= DIRECT_INLINE_ROWS {
        let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
        let resident = resolve_resident(resident_handle)?;
        with_tl_u8_scratch(|u8_scratch| -> Result<()> {
            for part in &loaded_parts {
                let n = part.num_rows();
                if n == 0 {
                    continue;
                }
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

    if max_scoring_tasks == 1 {
        let idx_clone = index.clone();
        let rq_clone = raw_query.clone();
        let res_clone = resident_handle.cloned();
        let mask_clone = mask.clone();
        let metrics_clone = metrics.clone();
        let queued = Instant::now();
        return spawn_cpu(move || -> Result<BinaryHeap<OrderedNode<u64>>> {
            metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
            let _search_timer = IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
            let resident = resolve_resident(res_clone.as_ref())?;
            with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                for part in &loaded_parts {
                    let n = part.num_rows();
                    if n == 0 {
                        continue;
                    }
                    let (calc, row_ids, has_tombstones) = make_calculator(
                        &idx_clone,
                        &rq_clone,
                        part,
                        resident,
                        approx_mode,
                        need_ex,
                    )?;
                    calc.accumulate_topk_range_with_scratch(
                        0..n,
                        heap_capacity,
                        lower_bound,
                        upper_bound,
                        row_ids,
                        mask_clone.as_deref(),
                        has_tombstones,
                        None,
                        &mut heap,
                        u8_scratch,
                    );
                }
                Ok(())
            })?;
            Ok(heap)
        })
        .await;
    }

    // Seed the global top-k bound from the first 256 rows of the closest
    // partition inline before fanning out across cores, so shards scanning
    // farther partitions immediately prune against a tight bound instead of
    // evaluating thousands of far-away ex-codes against `+inf`.
    let mut part0_start = 0usize;
    if heap.len() < heap_capacity
        && let Some(first_part) = loaded_parts.first()
    {
        let n0 = first_part.num_rows();
        let seed_rows = n0.min(256);
        let seed_end = if seed_rows == n0 {
            n0
        } else {
            seed_rows - (seed_rows % BATCH_SIZE)
        };
        if seed_end > 0 {
            let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
            let resident = resolve_resident(resident_handle)?;
            with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                let (calc, row_ids, has_tombstones) =
                    make_calculator(index, raw_query, first_part, resident, approx_mode, need_ex)?;
                calc.accumulate_topk_range_with_scratch(
                    0..seed_end,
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
                Ok(())
            })?;
            part0_start = seed_end;
        }
    }

    // Split both across and within large/skewed partitions along
    // `BATCH_SIZE = 32` boundaries and share the global `k`-th
    // exact bound atomically across all shards.
    let remaining_rows = total_rows.saturating_sub(part0_start);
    if remaining_rows == 0 {
        return Ok(heap);
    }
    let target_rows = (remaining_rows / max_scoring_tasks)
        .max(MIN_SHARD_ROWS)
        .div_ceil(BATCH_SIZE)
        * BATCH_SIZE;
    let mut shards: Vec<(usize, Range<usize>)> = Vec::new();
    for (part_idx, part) in loaded_parts.iter().enumerate() {
        let n = part.num_rows();
        let mut s = if part_idx == 0 { part0_start } else { 0 };
        if s >= n {
            continue;
        }
        if n - s <= target_rows {
            shards.push((part_idx, s..n));
        } else {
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
    shards.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.len()));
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
            let res_clone = resident_handle.cloned();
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
                let store = resolve_resident(res_clone.as_ref())?;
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
    if !pre_filter.is_empty() && !pre_filter.is_mask_equivalent() {
        return Ok(None);
    }

    let resident_handle = if index.storage.entry_columns() == EntryColumns::Codes {
        let handle = index.storage.resident_columns().clone();
        if handle.loaded_store().is_none() {
            return Ok(None);
        }
        Some(handle)
    } else {
        None
    };
    let resident_enabled = resident_handle.is_some();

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

    // Validate partition bounds and group distinct non-empty partitions deterministically.
    let num_partitions = index.storage.ivf().num_partitions();
    let mut part_assignments: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
    let mut total_comparisons = 0usize;
    for (qi, (parts, dists)) in partitions_per_query
        .iter()
        .zip(q_c_dists_per_query.iter())
        .enumerate()
    {
        for (&p, &d) in parts.values().iter().zip(dists.values().iter()) {
            let pid = p as usize;
            if pid >= num_partitions {
                return Err(Error::index(format!(
                    "partition id {pid} out of bounds for {num_partitions} partitions"
                )));
            }
            let sz = index.storage.partition_size(pid);
            if sz > 0 {
                part_assignments.entry(pid).or_default().push((qi, d));
                total_comparisons = total_comparisons.saturating_add(sz);
            }
        }
    }
    metrics.record_comparisons(total_comparisons);
    if part_assignments.is_empty() {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(vec![empty; query_count]));
    }

    let sign_only = query.approx_mode == ApproxMode::Fast;
    let need_ex = !sign_only;
    let approx_mode = query.approx_mode;

    // Sort distinct partitions by ID for deterministic chunking and tie-breaks,
    // and bound resident partition codes per chunk across all `ApproxMode`s.
    let mut sorted_assignments: Vec<(usize, Vec<(usize, f32)>)> =
        part_assignments.into_iter().collect();
    sorted_assignments.sort_unstable_by_key(|(pid, _)| *pid);

    let meta = index.storage.metadata();
    let row_bytes = (meta.binary_code_bytes()
        + if need_ex {
            lance_index::vector::bq::ex_dot::blocked_ex_code_bytes(
                meta.rotated_dim(),
                meta.num_bits.saturating_sub(1),
            )
        } else {
            0
        }
        + if resident_enabled { 0 } else { 28 })
    .max(1);
    let cache_budget = index
        .raw_cache
        .capacity_bytes()
        .or_else(|| index.index_cache.capacity_bytes())
        .filter(|&cap| cap > 0)
        .map(|cap| (cap / 2).max(4 * 1024 * 1024));
    let chunk_byte_budget = cache_budget
        .map(|b| b.min(*GLOBAL_TOPK_CHUNK_BYTES))
        .unwrap_or(*GLOBAL_TOPK_CHUNK_BYTES);

    let _active_guard = ActiveSearchGuard::enter();
    let max_scoring_tasks = match query.query_parallelism {
        1 => 1,
        n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
        _ => _active_guard.effective_tasks(get_num_compute_intensive_cpus().max(1)),
    };
    let mask: Option<Arc<RowAddrMask>> = (!pre_filter.is_empty()).then(|| pre_filter.mask());
    let lower_bound = query.lower_bound;
    let upper_bound = query.upper_bound;

    let mut heaps: Vec<BinaryHeap<OrderedNode<u64>>> = (0..query_count)
        .map(|_| BinaryHeap::with_capacity(heap_capacity))
        .collect();

    let mut cursor = 0usize;
    while cursor < sorted_assignments.len() {
        let mut chunk_bytes = 0usize;
        let mut chunk_end = cursor;
        while chunk_end < sorted_assignments.len() {
            let pid = sorted_assignments[chunk_end].0;
            let est = index.storage.partition_size(pid).saturating_mul(row_bytes);
            if chunk_end > cursor && chunk_bytes.saturating_add(est) > chunk_byte_budget {
                break;
            }
            chunk_bytes = chunk_bytes.saturating_add(est);
            chunk_end += 1;
        }

        let chunk_slice = &sorted_assignments[cursor..chunk_end];
        cursor = chunk_end;

        // Load only this chunk's distinct partitions (sync fast path for warm hits).
        let mut loaded_map: HashMap<usize, LoadedDirectPart> =
            HashMap::with_capacity(chunk_slice.len());
        let mut misses: Vec<usize> = Vec::new();
        for &(pid, _) in chunk_slice {
            if let Some(hit) = try_load_direct_part_immediate(
                &index,
                pid,
                0.0,
                sign_only,
                resident_enabled,
                metrics.as_ref(),
            ) {
                loaded_map.insert(pid, hit);
            } else {
                misses.push(pid);
            }
        }
        if !misses.is_empty() {
            let prepare_parallelism = get_num_compute_intensive_cpus().max(1);
            let fetched = stream::iter(misses)
                .map(|pid| {
                    let idx = index.clone();
                    let res = resident_handle.clone();
                    let met = metrics.clone();
                    async move {
                        let store = resolve_resident(res.as_ref())?;
                        let part = load_direct_part(&idx, pid, 0.0, sign_only, store, met.as_ref())
                            .await?;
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

        // Build per-query probe lists restricted to partitions in this chunk.
        let mut chunk_probes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); query_count];
        let mut chunk_comparisons = 0usize;
        for (pid, query_dists) in chunk_slice {
            let sz = loaded_map.get(pid).map_or(0, LoadedDirectPart::num_rows);
            for &(qi, dist_q_c) in query_dists {
                chunk_probes[qi].push((*pid, dist_q_c));
                chunk_comparisons = chunk_comparisons.saturating_add(sz);
            }
        }
        let loaded_map = Arc::new(loaded_map);
        let chunk_probes = Arc::new(chunk_probes);

        let score_query_heaps = move |idx: &RabitIndex,
                                      rqs: &[Arc<RabitRawQueryContext>],
                                      probes_all: &[Vec<(usize, f32)>],
                                      parts_map: &HashMap<usize, LoadedDirectPart>,
                                      store: Option<&ResidentColumnStore>,
                                      mask_ref: Option<&RowAddrMask>,
                                      q_start: usize,
                                      local_heaps: &mut [BinaryHeap<OrderedNode<u64>>]|
              -> Result<()> {
            with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                for (offset, heap) in local_heaps.iter_mut().enumerate() {
                    let qi = q_start + offset;
                    let probes = &probes_all[qi];
                    if probes.is_empty() {
                        continue;
                    }
                    let rq = &rqs[qi];
                    for &(pid, dist_q_c) in probes {
                        let part = parts_map.get(&pid).ok_or_else(|| {
                            Error::internal(format!("missing preloaded partition {pid}"))
                        })?;
                        let n = part.num_rows();
                        if n == 0 {
                            continue;
                        }
                        let slices = small_col_slices(store, part)?;
                        let codes = code_slices(part.codes.batch(), need_ex)?;
                        let rotated_centroid =
                            rotated_partition_centroid_slice(idx.rq_search_cache.as_deref(), pid);
                        let calc = RabitDistCalculator::from_native_raw_query(
                            idx.storage.metadata(),
                            idx.distance_type,
                            rq,
                            dist_q_c,
                            rotated_centroid,
                            codes.sign,
                            codes.ex,
                            codes.ex_code_len,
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
                            part.has_tombstones(),
                            None,
                            heap,
                            u8_scratch,
                        );
                    }
                }
                Ok(())
            })
        };

        if chunk_comparisons <= DIRECT_INLINE_ROWS {
            let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
            let store = resolve_resident(resident_handle.as_ref())?;
            score_query_heaps(
                &index,
                &raw_queries,
                &chunk_probes,
                &loaded_map,
                store,
                mask.as_deref(),
                0,
                &mut heaps,
            )?;
            continue;
        }

        let task_count = query_count.min(max_scoring_tasks).max(1);
        let queries_per_task = query_count.div_ceil(task_count);
        let mut tasks = Vec::with_capacity(task_count);
        let mut heap_iter = heaps.into_iter();
        let mut q_start = 0;
        while q_start < query_count {
            let q_end = (q_start + queries_per_task).min(query_count);
            let mut local_heaps: Vec<BinaryHeap<OrderedNode<u64>>> =
                heap_iter.by_ref().take(q_end - q_start).collect();
            let idx_clone = index.clone();
            let rqs_clone = raw_queries.clone();
            let probes_clone = chunk_probes.clone();
            let parts_clone = loaded_map.clone();
            let res_clone = resident_handle.clone();
            let mask_clone = mask.clone();
            let met_clone = metrics.clone();
            let queued = Instant::now();
            tasks.push(spawn_cpu(
                move || -> Result<Vec<BinaryHeap<OrderedNode<u64>>>> {
                    met_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                    let _search_timer = IndexTimer::new(met_clone.as_ref(), IndexTiming::Search);
                    let store = resolve_resident(res_clone.as_ref())?;
                    score_query_heaps(
                        &idx_clone,
                        &rqs_clone,
                        &probes_clone,
                        &parts_clone,
                        store,
                        mask_clone.as_deref(),
                        q_start,
                        &mut local_heaps,
                    )?;
                    Ok(local_heaps)
                },
            ));
            q_start = q_end;
        }

        let scored_chunks = futures::future::try_join_all(tasks).await?;
        heaps = Vec::with_capacity(query_count);
        for mut slice in scored_chunks {
            heaps.append(&mut slice);
        }
        // `loaded_map` drops here before the next chunk loads, bounding memory.
    }

    #[cfg(test)]
    DIRECT_BATCH_HITS.fetch_add(1, Ordering::Relaxed);
    let mut batches = Vec::with_capacity(query_count);
    for heap in heaps {
        batches.push(global_heap_to_batch(heap, metrics.as_ref())?);
    }
    Ok(Some(batches))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::Float32Type;
    use arrow_array::{ArrayRef, Float32Array};
    use async_trait::async_trait;
    use futures::TryStreamExt;
    use lance_datagen::{Dimension, array, gen_batch};
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::prefilter::NoFilter;
    use lance_index::vector::VectorIndex;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_linalg::distance::DistanceType;

    use crate::dataset::Dataset;
    use crate::index::vector::VectorIndexParams;
    use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    struct EvenOnlyCustomFilter;

    #[async_trait]
    impl PreFilter for EvenOnlyCustomFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }

        fn is_empty(&self) -> bool {
            false
        }

        fn mask(&self) -> Arc<RowAddrMask> {
            Arc::new(RowAddrMask::all_rows())
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            row_ids
                .enumerate()
                .filter_map(|(idx, &rid)| (rid % 2 == 0).then_some(idx as u64))
                .collect()
        }

        fn filter_row_offsets_into(&self, row_ids: &[u64], out: &mut Vec<u32>) {
            out.clear();
            out.extend(
                row_ids
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &rid)| (rid % 2 == 0).then_some(idx as u32)),
            );
        }
    }

    async fn build_rq_dataset() -> (Dataset, uuid::Uuid, Arc<dyn VectorIndex>) {
        build_rq_dataset_with_dim(32).await
    }

    async fn build_rq_dataset_with_dim(dim: usize) -> (Dataset, uuid::Uuid, Arc<dyn VectorIndex>) {
        let mut dataset = gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(dim as u32)),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
            .await
            .unwrap();
        let ivf = IvfBuildParams::new(4);
        let rq = RQBuildParams::new(5);
        let params = VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf, rq);
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".into()),
                &params,
                true,
            )
            .await
            .unwrap();
        let meta = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap();
        let vidx = dataset
            .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        (dataset, meta.uuid, vidx)
    }

    fn make_query(dim: usize, k: usize, approx_mode: ApproxMode, parallelism: i32) -> Query {
        let key: ArrayRef = Arc::new(Float32Array::from(vec![0.1f32; dim]));
        Query {
            column: "vector".to_string(),
            key,
            k,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 4,
            maximum_nprobes: Some(4),
            ef: None,
            refine_factor: None,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            dist_q_c: 0.0,
            query_parallelism: parallelism,
            approx_mode,
            search_effort: 0.5,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_falls_back_for_custom_non_mask_equivalent_prefilter() {
        let (_ds, _uuid, index) = build_rq_dataset().await;
        let query = make_query(32, 10, ApproxMode::Normal, 0);
        let (parts, dists) = index.find_partitions(&query).unwrap();
        let parts = Arc::new(parts);
        let dists = Arc::new(dists);
        let filter: Arc<dyn PreFilter> = Arc::new(EvenOnlyCustomFilter);
        let metrics: Arc<dyn MetricsCollector> = Arc::new(NoOpMetricsCollector);

        // Single search must fall back and honor the custom non-mask-equivalent filter.
        let batches: Vec<RecordBatch> = index
            .clone()
            .search_partitions(
                query.clone(),
                parts.clone(),
                dists.clone(),
                0,
                parts.len(),
                filter.clone(),
                None,
                metrics.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rids: Vec<u64> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name(ROW_ID)
                    .unwrap()
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert!(!rids.is_empty());
        assert!(
            rids.iter().all(|&rid| rid % 2 == 0),
            "custom filter should only keep even row IDs in single search, got {rids:?}"
        );

        // Batch search must also fall back and honor the custom filter.
        let batch_res = index
            .search_partitions_batch(query, vec![parts], vec![dists], filter, metrics)
            .await
            .unwrap();
        let batch_rids: Vec<u64> = batch_res[0]
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        assert!(!batch_rids.is_empty());
        assert!(
            batch_rids.iter().all(|&rid| rid % 2 == 0),
            "custom filter should only keep even row IDs in batch search, got {batch_rids:?}"
        );
    }

    #[tokio::test]
    async fn test_rabit_direct_rejects_out_of_bounds_partition_id() {
        let (_ds, _uuid, index) = build_rq_dataset().await;
        let query = make_query(32, 5, ApproxMode::Normal, 0);
        let oob_parts = Arc::new(UInt32Array::from(vec![999u32]));
        let oob_dists = Arc::new(Float32Array::from(vec![1.0f32]));
        let filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let metrics: Arc<dyn MetricsCollector> = Arc::new(NoOpMetricsCollector);

        let single_res = index
            .clone()
            .search_partitions(
                query.clone(),
                oob_parts.clone(),
                oob_dists.clone(),
                0,
                1,
                filter.clone(),
                None,
                metrics.clone(),
            )
            .await;
        let single_failed = match single_res {
            Err(_) => true,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.is_err(),
        };
        assert!(single_failed, "out-of-bounds partition id must error");

        let batch_res = index
            .search_partitions_batch(query, vec![oob_parts], vec![oob_dists], filter, metrics)
            .await;
        assert!(
            batch_res.is_err(),
            "out-of-bounds batch partition id must error"
        );
    }

    #[tokio::test]
    async fn test_rabit_direct_single_and_batch_modes_succeed() {
        let (_ds, _uuid, index) = build_rq_dataset().await;
        let filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let metrics: Arc<dyn MetricsCollector> = Arc::new(NoOpMetricsCollector);

        for mode in [ApproxMode::Fast, ApproxMode::Normal, ApproxMode::Accurate] {
            let query = make_query(32, 10, mode, 1);
            let (parts, dists) = index.find_partitions(&query).unwrap();
            let parts = Arc::new(parts);
            let dists = Arc::new(dists);

            let single_batches: Vec<RecordBatch> = index
                .clone()
                .search_partitions(
                    query.clone(),
                    parts.clone(),
                    dists.clone(),
                    0,
                    parts.len(),
                    filter.clone(),
                    None,
                    metrics.clone(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let single_rows: usize = single_batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(single_rows, 10);

            let mut batch_query = query.clone();
            batch_query.key = Arc::new(Float32Array::from(vec![0.1f32; 64]));
            let batch_res = index
                .clone()
                .search_partitions_batch(
                    batch_query,
                    vec![parts.clone(), parts.clone()],
                    vec![dists.clone(), dists.clone()],
                    filter.clone(),
                    metrics.clone(),
                )
                .await
                .unwrap();
            assert_eq!(batch_res.len(), 2);
            assert_eq!(batch_res[0].num_rows(), 10);
            assert_eq!(batch_res[1].num_rows(), 10);
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_constrained_two_stage_matches_normal_and_reuses_cached_ex() {
        let (ds, uuid, index) = build_rq_dataset_with_dim(512).await;
        let query = make_query(512, 10, ApproxMode::Normal, 1);
        let (parts, dists) = index.find_partitions(&query).unwrap();
        let parts = Arc::new(parts);
        let dists = Arc::new(dists);
        let filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let metrics: Arc<dyn MetricsCollector> = Arc::new(NoOpMetricsCollector);

        // Reference exact Normal results from full direct scoring.
        let ref_batches: Vec<RecordBatch> = index
            .clone()
            .search_partitions(
                query.clone(),
                parts.clone(),
                dists.clone(),
                0,
                parts.len(),
                filter.clone(),
                None,
                metrics.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ref_pairs: Vec<(u64, u32)> = ref_batches
            .iter()
            .flat_map(|b| {
                let rids = b
                    .column_by_name(ROW_ID)
                    .unwrap()
                    .as_primitive::<UInt64Type>()
                    .values();
                let dists = b
                    .column_by_name(lance_index::vector::DIST_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>()
                    .values();
                rids.iter()
                    .copied()
                    .zip(dists.iter().map(|d| d.to_bits()))
                    .collect::<Vec<_>>()
            })
            .collect();
        ref_pairs.sort_unstable();

        // Build a dataset whose `session.index_cache` (which backs `raw_cache`)
        // has capacity smaller than the auxiliary file bytes, actually triggering
        // `cache_constrained == true` and `search_rabit_constrained_two_stage`.
        // Verify BOTH resident-enabled and non-resident constrained two-stage paths.
        for setting in [
            crate::session::ResidentColumnsSetting::On,
            crate::session::ResidentColumnsSetting::Off,
        ] {
            let small_session = Arc::new(
                crate::session::Session::new(512, 1024 * 1024, Arc::default())
                    .with_index_resident_columns(setting),
            );
            let mut constrained_ds = ds.clone();
            constrained_ds.session = small_session.clone();
            constrained_ds.index_cache = Arc::new(small_session.index_cache.for_dataset(ds.uri()));
            let constrained_idx = constrained_ds
                .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let constrained_rq = constrained_idx
                .as_any()
                .downcast_ref::<RabitIndex>()
                .expect("expected native RabitIndex");
            assert_eq!(
                constrained_rq.resident_columns_enabled(),
                setting == crate::session::ResidentColumnsSetting::On
            );
            let aux_bytes = constrained_rq.storage.reader().metadata().num_data_bytes as usize;
            assert_eq!(constrained_rq.raw_cache.capacity_bytes(), Some(512));
            assert!(
                aux_bytes > 512,
                "test fixture aux bytes ({aux_bytes}) must exceed 512B cache capacity"
            );
            let before_two_stage = CONSTRAINED_TWO_STAGE_HITS.load(Ordering::Relaxed);
            let two_stage_batches: Vec<RecordBatch> = constrained_idx
                .search_partitions(
                    query.clone(),
                    parts.clone(),
                    dists.clone(),
                    0,
                    parts.len(),
                    filter.clone(),
                    None,
                    metrics.clone(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert!(
                CONSTRAINED_TWO_STAGE_HITS.load(Ordering::Relaxed) > before_two_stage,
                "constrained two-stage must stay on direct path without falling back (setting={setting:?})"
            );
            let mut two_stage_pairs: Vec<(u64, u32)> = two_stage_batches
                .iter()
                .flat_map(|b| {
                    let rids = b
                        .column_by_name(ROW_ID)
                        .unwrap()
                        .as_primitive::<UInt64Type>()
                        .values();
                    let dists = b
                        .column_by_name(lance_index::vector::DIST_COL)
                        .unwrap()
                        .as_primitive::<Float32Type>()
                        .values();
                    rids.iter()
                        .copied()
                        .zip(dists.iter().map(|d| d.to_bits()))
                        .collect::<Vec<_>>()
                })
                .collect();
            two_stage_pairs.sort_unstable();

            assert_eq!(two_stage_pairs, ref_pairs);
        }
    }

    /// Mask-equivalent filter mimicking `SegmentPreFilter` (`needs_partition_row_ids == true`
    /// and `is_mask_equivalent == true`).
    struct SegmentLikeMaskFilter {
        mask: Arc<RowAddrMask>,
    }

    #[async_trait::async_trait]
    impl PreFilter for SegmentLikeMaskFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }
        fn is_empty(&self) -> bool {
            false
        }
        fn needs_partition_row_ids(&self) -> bool {
            true
        }
        fn is_mask_equivalent(&self) -> bool {
            true
        }
        fn mask(&self) -> Arc<RowAddrMask> {
            self.mask.clone()
        }
        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            self.mask.selected_indices(row_ids)
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_nonresident_and_segment_prefilter_parity() {
        let (ds, uuid, resident_index) = build_rq_dataset().await;

        let nonresident_session = Arc::new(
            crate::session::Session::new(16 * 1024 * 1024, 1024 * 1024, Arc::default())
                .with_index_resident_columns(crate::session::ResidentColumnsSetting::Off),
        );
        let mut nr_ds = ds.clone();
        nr_ds.session = nonresident_session.clone();
        nr_ds.index_cache = Arc::new(nonresident_session.index_cache.for_dataset(ds.uri()));
        let nr_index = nr_ds
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        {
            let nr_rq = nr_index
                .as_any()
                .downcast_ref::<RabitIndex>()
                .expect("expected native RabitIndex");
            assert!(!nr_rq.resident_columns_enabled());
            assert_eq!(nr_rq.storage.entry_columns(), EntryColumns::All);
        }

        let metrics: Arc<dyn MetricsCollector> = Arc::new(NoOpMetricsCollector);
        let even_rows: lance_select::mask::RowAddrTreeMap =
            (0u64..256).filter(|r| r % 2 == 0).collect();
        let seg_filter: Arc<dyn PreFilter> = Arc::new(SegmentLikeMaskFilter {
            mask: Arc::new(RowAddrMask::from_allowed(even_rows)),
        });

        let extract_pairs = |batches: &[RecordBatch]| -> Vec<(u64, u32)> {
            let mut pairs: Vec<(u64, u32)> = batches
                .iter()
                .flat_map(|b| {
                    let rids = b
                        .column_by_name(ROW_ID)
                        .unwrap()
                        .as_primitive::<UInt64Type>()
                        .values();
                    let dists = b
                        .column_by_name(lance_index::vector::DIST_COL)
                        .unwrap()
                        .as_primitive::<Float32Type>()
                        .values();
                    rids.iter()
                        .copied()
                        .zip(dists.iter().map(|d| d.to_bits()))
                        .collect::<Vec<_>>()
                })
                .collect();
            pairs.sort_unstable();
            pairs
        };

        for mode in [ApproxMode::Fast, ApproxMode::Normal, ApproxMode::Accurate] {
            let query = make_query(32, 10, mode, 1);
            let (parts, dists) = resident_index.find_partitions(&query).unwrap();
            let parts = Arc::new(parts);
            let dists = Arc::new(dists);

            // Reference on resident index with SegmentLikeMaskFilter.
            let before_ref = DIRECT_SINGLE_HITS.load(Ordering::Relaxed);
            let ref_batches: Vec<RecordBatch> = resident_index
                .clone()
                .search_partitions(
                    query.clone(),
                    parts.clone(),
                    dists.clone(),
                    0,
                    parts.len(),
                    seg_filter.clone(),
                    None,
                    metrics.clone(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert!(
                DIRECT_SINGLE_HITS.load(Ordering::Relaxed) > before_ref,
                "SegmentLikeMaskFilter must stay on direct path for resident index"
            );
            let ref_pairs = extract_pairs(&ref_batches);
            assert_eq!(ref_pairs.len(), 10);
            assert!(ref_pairs.iter().all(|(rid, _)| rid % 2 == 0));

            // Non-resident single search MUST stay on direct path and match bit-for-bit.
            let before_nr_single = DIRECT_SINGLE_HITS.load(Ordering::Relaxed);
            let nr_batches: Vec<RecordBatch> = nr_index
                .clone()
                .search_partitions(
                    query.clone(),
                    parts.clone(),
                    dists.clone(),
                    0,
                    parts.len(),
                    seg_filter.clone(),
                    None,
                    metrics.clone(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert!(
                DIRECT_SINGLE_HITS.load(Ordering::Relaxed) > before_nr_single,
                "non-resident single search with SegmentLikeMaskFilter must use direct path"
            );
            assert_eq!(extract_pairs(&nr_batches), ref_pairs);

            // Non-resident batch search MUST stay on direct path and match bit-for-bit.
            let batch_key = Float32Array::from(vec![0.1f32; 64]);
            let mut batch_query = query.clone();
            batch_query.key = Arc::new(batch_key);
            let before_nr_batch = DIRECT_BATCH_HITS.load(Ordering::Relaxed);
            let nr_batch_res = nr_index
                .clone()
                .search_partitions_batch(
                    batch_query,
                    vec![parts.clone(), parts.clone()],
                    vec![dists.clone(), dists.clone()],
                    seg_filter.clone(),
                    metrics.clone(),
                )
                .await
                .unwrap();
            assert!(
                DIRECT_BATCH_HITS.load(Ordering::Relaxed) > before_nr_batch,
                "non-resident batch search with SegmentLikeMaskFilter must use direct path"
            );
            assert_eq!(nr_batch_res.len(), 2);
            assert_eq!(extract_pairs(&nr_batch_res[0..1]), ref_pairs);
            assert_eq!(extract_pairs(&nr_batch_res[1..2]), ref_pairs);
        }
    }
}
