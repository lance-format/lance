// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Zero-copy, intra-partition parallel direct search for native `IVF_RQ`
//! (`IVFIndex<FlatIndex, RabitQuantizer>`) when small columns live in the
//! resident store and codes are cached as code-only entries or sign planes.

use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt8Type, UInt64Type};
use arrow_array::{Array, Float32Array, RecordBatch, UInt32Array};
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, ROW_ID, Result};
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::prefilter::PreFilter;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::partition_codes::{PartitionCodes, PartitionCodesKey};
use lance_index::vector::bq::planes::PlaneBatch;
use lance_index::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RabitDistCalculator,
    RabitQuantizationMetadata, f32_to_ordered_u32,
};
use lance_index::vector::bq::transform::{
    ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN,
    SCALE_FACTORS_COLUMN,
};
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::graph::OrderedNode;
use lance_index::vector::storage::{
    DistanceCalculatorOptions, QueryResidual, RabitRawQueryContext, ResidentColumnStore,
    ResidentColumns, TranslatedRowAddresses, VectorStore,
};
use lance_index::vector::{ApproxMode, Query, VECTOR_RESULT_SCHEMA};
use lance_io::read_budget::Reservation;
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

/// Reserve space for small top-k searches and let larger heaps grow with hits.
const MAX_INITIAL_HEAP_CAPACITY: usize = 128;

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

/// Small-column bytes loaded per row inside a non-resident sign plane (`_rowid`
/// 8 B + `add/scale/error` factors 12 B).
const FULL_SIGN_PLANE_SMALL_COL_BYTES_PER_ROW: usize = 20;

/// Small-column bytes loaded per row inside a non-resident full partition
/// (`_rowid` 8 B + `add/scale/error` 12 B + `ex_add/ex_scale` 8 B).
const FULL_PARTITION_SMALL_COL_BYTES_PER_ROW: usize = 28;

fn estimated_loaded_row_bytes(
    meta: &RabitQuantizationMetadata,
    caches_partition_codes: bool,
    sign_only: bool,
) -> usize {
    let sign_bytes = meta.binary_code_bytes();
    let ex_bytes = if sign_only {
        0
    } else {
        lance_index::vector::bq::ex_dot::blocked_ex_code_bytes(
            meta.rotated_dim(),
            meta.num_bits.saturating_sub(1),
        )
    };
    let small_col_bytes = if caches_partition_codes {
        0
    } else if sign_only {
        FULL_SIGN_PLANE_SMALL_COL_BYTES_PER_ROW
    } else {
        FULL_PARTITION_SMALL_COL_BYTES_PER_ROW
    };
    sign_bytes
        .saturating_add(ex_bytes)
        .saturating_add(small_col_bytes)
        .max(1)
}

fn direct_chunk_byte_budget(index: &RabitIndex, sign_only: bool) -> usize {
    let active_cache = if index.caches_partition_codes() || sign_only {
        &index.raw_cache
    } else {
        &index.index_cache
    };
    let cache_budget = active_cache
        .capacity_bytes()
        .filter(|&cap| cap > 0)
        .map(|cap| (cap / 2).max(1));
    cache_budget
        .map(|b| b.min(*GLOBAL_TOPK_CHUNK_BYTES))
        .unwrap_or(*GLOBAL_TOPK_CHUNK_BYTES)
}

fn loaded_part_held_bytes(
    part: &LoadedDirectPart,
    meta: &RabitQuantizationMetadata,
    caches_partition_codes: bool,
) -> usize {
    let part_sign_only = matches!(
        part.codes,
        CodeSource::SignPlane(_) | CodeSource::FullSignPlane(_)
    );
    let row_bytes = estimated_loaded_row_bytes(meta, caches_partition_codes, part_sign_only);
    part.num_rows
        .max(part.row_range.len())
        .saturating_mul(row_bytes)
}

fn empty_query_array() -> Arc<dyn Array> {
    thread_local! {
        static EMPTY: Arc<dyn Array> = Arc::new(Float32Array::from(Vec::<f32>::new()));
    }
    EMPTY.with(Arc::clone)
}

enum CodeSource {
    /// Code-only entry backed by `ResidentColumnStore` (`caches_partition_codes() == true`).
    Partition(Arc<PartitionCodes>),
    /// Code-only sign plane backed by `ResidentColumnStore` (`caches_partition_codes() == true`, `Fast`).
    SignPlane(Arc<PlaneBatch>),
    /// Full partition entry cached in `index.index_cache` (`caches_partition_codes() == false`).
    /// FRI remapping and deleted-row compaction have already been applied.
    FullPartition(Arc<PartitionEntry<FlatIndex, RabitQuantizer>>),
    /// Full sign plane (Plane 0: `_rowid`, `_rabit_codes`, `add/scale/error_factors`) cached in
    /// `index.raw_cache` (`caches_partition_codes() == false`, `ApproxMode::Fast` cold miss).
    FullSignPlane(Arc<PlaneBatch>),
}

struct LoadedDirectPart {
    partition_id: usize,
    dist_q_c: f32,
    row_range: Range<usize>,
    num_rows: usize,
    codes: CodeSource,
    translated_row_ids: Option<Arc<TranslatedRowAddresses>>,
    /// The charge for entries no cache keeps, held until they are scanned.
    _read_reservation: Option<Reservation>,
    #[cfg(test)]
    _live_guard: Option<tests::LivePartGuard>,
}

impl LoadedDirectPart {
    #[allow(clippy::too_many_arguments)]
    fn new(
        index: &RabitIndex,
        partition_id: usize,
        dist_q_c: f32,
        row_range: Range<usize>,
        num_rows: usize,
        codes: CodeSource,
        translated_row_ids: Option<Arc<TranslatedRowAddresses>>,
        read_reservation: Option<Reservation>,
    ) -> Self {
        #[cfg(test)]
        let live_guard = {
            let part_sign_only = matches!(
                codes,
                CodeSource::SignPlane(_) | CodeSource::FullSignPlane(_)
            );
            let row_bytes = estimated_loaded_row_bytes(
                index.storage.metadata(),
                index.caches_partition_codes(),
                part_sign_only,
            );
            let held_bytes = num_rows.max(row_range.len()).saturating_mul(row_bytes);
            tests::LivePartGuard::enter(held_bytes)
        };
        #[cfg(not(test))]
        let _ = index;

        Self {
            partition_id,
            dist_q_c,
            row_range,
            num_rows,
            codes,
            translated_row_ids,
            _read_reservation: read_reservation,
            #[cfg(test)]
            _live_guard: live_guard,
        }
    }

    fn has_tombstones(&self) -> bool {
        match &self.codes {
            CodeSource::FullPartition(_) => false,
            CodeSource::Partition(_) | CodeSource::SignPlane(_) | CodeSource::FullSignPlane(_) => {
                self.translated_row_ids.is_some()
            }
        }
    }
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

fn batch_factor_slices<'a>(
    batch: &'a RecordBatch,
    translated: Option<&'a TranslatedRowAddresses>,
) -> Result<ResidentSlices<'a>> {
    let row_ids: &'a [u64] = match translated {
        Some(t) => t.0.values().as_ref(),
        None => batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::internal("partition batch missing _rowid"))?
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
    };
    let f32_slice = |name: &str| -> Result<&'a [f32]> {
        Ok(batch
            .column_by_name(name)
            .ok_or_else(|| Error::internal(format!("partition batch missing {name}")))?
            .as_primitive::<Float32Type>()
            .values()
            .as_ref())
    };
    let opt_f32_slice = |name: &str| -> Option<&'a [f32]> {
        batch
            .column_by_name(name)
            .map(|col| col.as_primitive::<Float32Type>().values().as_ref())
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

#[allow(clippy::too_many_arguments)]
fn make_calculator_with_dist<'a>(
    index: &'a RabitIndex,
    raw_query: &'a RabitRawQueryContext,
    part: &'a LoadedDirectPart,
    dist_q_c: f32,
    resident: Option<&'a ResidentColumnStore>,
    approx_mode: ApproxMode,
    need_ex: bool,
    f32_scratch: &'a mut Vec<f32>,
) -> Result<(RabitDistCalculator<'a>, &'a [u64], bool)> {
    let rotated_centroid =
        rotated_partition_centroid_slice(index.rq_search_cache.as_deref(), part.partition_id);
    if let CodeSource::FullPartition(entry) = &part.codes {
        let row_ids = entry
            .storage
            .row_ids_slice()
            .ok_or_else(|| Error::internal("full partition storage missing row_ids slice"))?;
        let calc = entry.storage.dist_calculator_with_scratch(
            empty_query_array(),
            dist_q_c,
            Some(QueryResidual::RabitRawQuery {
                rotated_centroid,
                query: Some(raw_query),
            }),
            f32_scratch,
            DistanceCalculatorOptions { approx_mode },
        );
        return Ok((calc, row_ids, false));
    }

    let (slices, batch) = match &part.codes {
        CodeSource::Partition(codes) => {
            let store = resident.ok_or_else(|| Error::internal("resident store unloaded"))?;
            (
                resident_slices(
                    store,
                    part.row_range.clone(),
                    part.translated_row_ids.as_deref(),
                )?,
                &codes.0,
            )
        }
        CodeSource::SignPlane(plane) => {
            let store = resident.ok_or_else(|| Error::internal("resident store unloaded"))?;
            (
                resident_slices(
                    store,
                    part.row_range.clone(),
                    part.translated_row_ids.as_deref(),
                )?,
                &plane.0,
            )
        }
        CodeSource::FullSignPlane(plane) => (
            batch_factor_slices(&plane.0, part.translated_row_ids.as_deref())?,
            &plane.0,
        ),
        CodeSource::FullPartition(_) => unreachable!(),
    };
    let codes = code_slices(batch, need_ex)?;
    let calc = RabitDistCalculator::from_native_raw_query(
        index.storage.metadata(),
        index.distance_type,
        raw_query,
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
    Ok((calc, slices.row_ids, part.has_tombstones()))
}

#[allow(clippy::too_many_arguments)]
fn make_calculator<'a>(
    index: &'a RabitIndex,
    raw_query: &'a RabitRawQueryContext,
    part: &'a LoadedDirectPart,
    resident: Option<&'a ResidentColumnStore>,
    approx_mode: ApproxMode,
    need_ex: bool,
    f32_scratch: &'a mut Vec<f32>,
) -> Result<(RabitDistCalculator<'a>, &'a [u64], bool)> {
    make_calculator_with_dist(
        index,
        raw_query,
        part,
        part.dist_q_c,
        resident,
        approx_mode,
        need_ex,
        f32_scratch,
    )
}

/// Synchronous warm-hit lookup for a single partition, avoiding async future
/// allocation and `FuturesOrdered` overhead when entries (and FRI row IDs) are
/// already resident in the in-memory cache.
///
/// The caller records `metrics.record_index_cache_hit()` once the returned
/// partition is accepted into the active scoring chunk.
fn try_load_direct_part_immediate(
    index: &RabitIndex,
    partition_id: usize,
    dist_q_c: f32,
    sign_only: bool,
    allow_full: bool,
) -> Option<LoadedDirectPart> {
    let row_range = index.storage.partition_row_range(partition_id);
    if index.caches_partition_codes() {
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
        let codes = if allow_full
            && let Some(full_codes) = index.raw_cache.try_get_immediate_with_key(&key)
        {
            CodeSource::Partition(full_codes)
        } else if sign_only {
            let plane_key = index.storage.plane_key(partition_id, 0);
            let plane = index.raw_cache.try_get_immediate_with_key(&plane_key)?;
            CodeSource::SignPlane(plane)
        } else {
            return None;
        };

        let num_rows = row_range.len();
        return Some(LoadedDirectPart::new(
            index,
            partition_id,
            dist_q_c,
            row_range,
            num_rows,
            codes,
            translated_row_ids,
            None,
        ));
    }

    if allow_full {
        let full_key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(partition_id);
        if let Some(entry) = index.index_cache.try_get_immediate_with_key(&full_key) {
            let num_rows = entry.storage.len();
            return Some(LoadedDirectPart::new(
                index,
                partition_id,
                dist_q_c,
                row_range,
                num_rows,
                CodeSource::FullPartition(entry),
                None,
                None,
            ));
        }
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
    let num_rows = plane.0.num_rows();
    Some(LoadedDirectPart::new(
        index,
        partition_id,
        dist_q_c,
        row_range,
        num_rows,
        CodeSource::FullSignPlane(plane),
        translated_row_ids,
        None,
    ))
}

/// Asynchronous RAM-only lookup for a full partition (`PartitionCodes` or
/// `IVFPartitionKey`). Used by `probe_chunk_part` on async cache backends
/// (such as `MokaCacheBackend`, where `try_get_immediate` returns `Deferred`)
/// so `Fast` mode accounts for the full entry's held bytes inside the chunk
/// builder rather than budgeting it as sign-only.
async fn try_load_resident_full_part(
    index: &RabitIndex,
    partition_id: usize,
    dist_q_c: f32,
    resident: Option<&ResidentColumnStore>,
) -> Result<Option<LoadedDirectPart>> {
    let row_range = index.storage.partition_row_range(partition_id);
    if index.caches_partition_codes() {
        let key = PartitionCodesKey {
            partition: partition_id,
        };
        let Some(full_codes) = index.raw_cache.get_resident_with_key(&key).await else {
            return Ok(None);
        };
        let resident = resident.ok_or_else(|| Error::internal("resident store unloaded"))?;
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
        let num_rows = row_range.len();
        return Ok(Some(LoadedDirectPart::new(
            index,
            partition_id,
            dist_q_c,
            row_range,
            num_rows,
            CodeSource::Partition(full_codes),
            translated_row_ids,
            None,
        )));
    }

    let full_key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(partition_id);
    let Some(entry) = index.index_cache.get_resident_with_key(&full_key).await else {
        return Ok(None);
    };
    let num_rows = entry.storage.len();
    Ok(Some(LoadedDirectPart::new(
        index,
        partition_id,
        dist_q_c,
        row_range,
        num_rows,
        CodeSource::FullPartition(entry),
        None,
        None,
    )))
}

enum ChunkProbe {
    Hit {
        part: LoadedDirectPart,
        held_bytes: usize,
    },
    Miss {
        est_bytes: usize,
    },
    ChunkFull,
}

#[allow(clippy::too_many_arguments)]
async fn probe_chunk_part(
    index: &RabitIndex,
    part_id: usize,
    dist_q_c: f32,
    sign_only: bool,
    resident: Option<&ResidentColumnStore>,
    chunk_non_empty: bool,
    acc_bytes: usize,
    chunk_bytes: usize,
    miss_row_bytes: usize,
    full_row_bytes: usize,
) -> Result<ChunkProbe> {
    let part_rows = index.storage.partition_size(part_id);
    let min_part_bytes = part_rows.saturating_mul(miss_row_bytes);
    if chunk_non_empty
        && (acc_bytes >= chunk_bytes || acc_bytes.saturating_add(min_part_bytes) > chunk_bytes)
    {
        return Ok(ChunkProbe::ChunkFull);
    }

    let full_part_bytes = part_rows.saturating_mul(full_row_bytes);
    let full_would_overflow =
        sign_only && chunk_non_empty && acc_bytes.saturating_add(full_part_bytes) > chunk_bytes;
    if full_would_overflow {
        // Peek residency without cloning an `Arc` so we never transiently pin
        // a full partition past `chunk_bytes` when `Fast` reuses warm full entries.
        let full_resident = if index.caches_partition_codes() {
            let key = PartitionCodesKey { partition: part_id };
            index.raw_cache.peek_resident_with_key(&key).await
        } else {
            let full_key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(part_id);
            index.index_cache.peek_resident_with_key(&full_key).await
        };
        if full_resident {
            return Ok(ChunkProbe::ChunkFull);
        }
    }

    let meta = index.storage.metadata();
    let caches_partition_codes = index.caches_partition_codes();
    if let Some(hit) =
        try_load_direct_part_immediate(index, part_id, dist_q_c, sign_only, !full_would_overflow)
    {
        let held_bytes = loaded_part_held_bytes(&hit, meta, caches_partition_codes);
        if chunk_non_empty && acc_bytes.saturating_add(held_bytes) > chunk_bytes {
            return Ok(ChunkProbe::ChunkFull);
        }
        return Ok(ChunkProbe::Hit {
            part: hit,
            held_bytes,
        });
    }

    if sign_only
        && !full_would_overflow
        && let Some(hit) = try_load_resident_full_part(index, part_id, dist_q_c, resident).await?
    {
        let held_bytes = loaded_part_held_bytes(&hit, meta, caches_partition_codes);
        if chunk_non_empty && acc_bytes.saturating_add(held_bytes) > chunk_bytes {
            return Ok(ChunkProbe::ChunkFull);
        }
        return Ok(ChunkProbe::Hit {
            part: hit,
            held_bytes,
        });
    }

    Ok(ChunkProbe::Miss {
        est_bytes: min_part_bytes,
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
    let _stage_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
    let row_range = index.storage.partition_row_range(partition_id);

    if index.caches_partition_codes() {
        let resident = resident.ok_or_else(|| Error::internal("resident store unloaded"))?;
        let (codes, reservation) = if sign_only {
            // `probe_chunk_part` already probed RAM-resident `PartitionCodes`
            // and accounted for their full held bytes; misses stay strictly on
            // Plane 0 so async loads never exceed sign-only chunk budgets.
            let (plane, reservation) = index
                .load_sign_plane_with_reservation(partition_id, metrics)
                .await?;
            (CodeSource::SignPlane(plane), reservation)
        } else {
            let (full_codes, hit, reservation) = index
                .load_partition_codes(partition_id, true, metrics)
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
            (CodeSource::Partition(full_codes), reservation)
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

        let num_rows = row_range.len();
        return Ok(LoadedDirectPart::new(
            index,
            partition_id,
            dist_q_c,
            row_range,
            num_rows,
            codes,
            translated_row_ids,
            reservation,
        ));
    }

    if sign_only {
        // `probe_chunk_part` already probed RAM-resident `FullPartition`
        // entries and accounted for their full held bytes; misses stay strictly
        // on Plane 0 so async loads never exceed sign-only chunk budgets or
        // deserialize spilled full entries from a local disk tier.
        let (plane, reservation) = index
            .load_sign_plane_with_reservation(partition_id, metrics)
            .await?;

        let translated_row_ids = if index.storage.is_remapped() {
            let raw_row_ids = plane
                .0
                .column_by_name(ROW_ID)
                .ok_or_else(|| Error::internal("sign plane batch missing _rowid"))?
                .as_primitive::<UInt64Type>();
            index
                .storage
                .load_translated_row_ids(partition_id, raw_row_ids.values().as_ref())
                .await?
        } else {
            None
        };
        let num_rows = plane.0.num_rows();
        return Ok(LoadedDirectPart::new(
            index,
            partition_id,
            dist_q_c,
            row_range,
            num_rows,
            CodeSource::FullSignPlane(plane),
            translated_row_ids,
            reservation,
        ));
    }

    let (entry, reservation) = index
        .load_partition_with_reservation(partition_id, true, metrics)
        .await?;
    let num_rows = entry.storage.len();
    Ok(LoadedDirectPart::new(
        index,
        partition_id,
        dist_q_c,
        row_range,
        num_rows,
        CodeSource::FullPartition(entry),
        None,
        reservation,
    ))
}

/// Direct zero-copy search for native `IVF_RQ` (`IVFIndex<FlatIndex, RabitQuantizer>`).
/// Returns `Ok(None)` when the request requires fallback to the generic pipeline
/// (e.g., custom non-mask-equivalent prefilter or constrained cache).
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
        let num_partitions = index.storage.ivf().num_partitions();
        for idx in start_idx..end_idx {
            let part_id = partitions.value(idx) as usize;
            if part_id >= num_partitions {
                return Err(Error::index(format!(
                    "partition id {part_id} out of range of {num_partitions} partitions"
                )));
            }
        }
        return Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream::empty(),
        ))));
    }
    // Partition row coverage is only needed to prove a partition can skip filtering.
    // The direct scorer can apply an equivalent mask without that proof.
    if !pre_filter.is_empty() && !pre_filter.is_mask_equivalent() {
        return Ok(None);
    }

    let Some(raw_query) = index.prepare_rq_raw_query_context(&query.key)? else {
        return Ok(None);
    };
    let resident_handle = index.storage.resident_columns().clone();
    if index.caches_partition_codes() && resident_handle.loaded_store().is_none() {
        return Ok(None);
    }

    // Validate partition bounds and filter out empty partitions up front.
    let num_partitions = index.storage.ivf().num_partitions();
    let mut non_empty = Vec::with_capacity(end_idx - start_idx);
    for idx in start_idx..end_idx {
        let part_id = partitions.value(idx) as usize;
        if part_id >= num_partitions {
            return Err(Error::index(format!(
                "partition id {part_id} out of range of {num_partitions} partitions"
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

    // Fall back to the generic streaming path when full partitions cannot fit in the
    // active cache (including cache-disabled `cap == 0`, where generic streaming overlaps
    // remote I/O with scoring instead of stalling on synchronous chunk fetch-then-score barriers).
    let estimated_aux_bytes = index.storage.reader().metadata().num_data_bytes as usize;
    let active_normal_cache = if index.caches_partition_codes() {
        &index.raw_cache
    } else {
        &index.index_cache
    };
    let cache_constrained = query.approx_mode == ApproxMode::Normal
        && index.storage.supports_candidate_reads()
        && active_normal_cache
            .capacity_bytes()
            .is_some_and(|cap| cap == 0 || estimated_aux_bytes > cap);
    if cache_constrained {
        return Ok(None);
    }

    #[cfg(test)]
    tests::record_direct_search();

    let _active_guard = ActiveSearchGuard::enter();
    let mask: Option<Arc<RowAddrMask>> = (!pre_filter.is_empty()).then(|| pre_filter.mask());
    let max_scoring_tasks = match query.query_parallelism {
        1 => 1,
        n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
        _ => _active_guard.effective_tasks(get_num_compute_intensive_cpus().max(1)),
    };

    let heap = {
        let sign_only = query.approx_mode == ApproxMode::Fast;
        let need_ex = !sign_only;
        let approx_mode = query.approx_mode;
        let meta = index.storage.metadata();
        let caches_partition_codes = index.caches_partition_codes();
        let miss_row_bytes = estimated_loaded_row_bytes(meta, caches_partition_codes, sign_only);
        let full_row_bytes = estimated_loaded_row_bytes(meta, caches_partition_codes, false);
        let chunk_bytes = direct_chunk_byte_budget(&index, sign_only);
        let prepare_parallelism = get_num_compute_intensive_cpus().max(1);

        let mut heap = BinaryHeap::<OrderedNode<u64>>::with_capacity(
            heap_capacity.min(MAX_INITIAL_HEAP_CAPACITY),
        );

        // Single-wave all-warm fast path: when the active cache has ample headroom
        // (`cap / 2 > chunk_bytes`) and every probed partition is already RAM-resident
        // within `cap / 2`, score all probes in one parallel wave (zero cold loads,
        // zero new memory, avoiding repeated `spawn_cpu` chunk barriers on high-dim warm queries).
        let active_cache = if caches_partition_codes || sign_only {
            &index.raw_cache
        } else {
            &index.index_cache
        };
        let all_warm_budget = active_cache
            .capacity_bytes()
            .filter(|&cap| cap > 0)
            .map(|cap| cap / 2)
            .filter(|&wb| wb > chunk_bytes);
        let mut scored_all_warm = false;
        if let Some(warm_budget) = all_warm_budget {
            let mut warm_parts = Vec::with_capacity(non_empty.len());
            let mut warm_bytes = 0usize;
            for &(part_id, dist_q_c) in &non_empty {
                let est_full = index
                    .storage
                    .partition_size(part_id)
                    .saturating_mul(full_row_bytes);
                let allow_full = warm_bytes.saturating_add(est_full) <= warm_budget;
                if !allow_full && !sign_only {
                    break;
                }
                let Some(hit) = try_load_direct_part_immediate(
                    &index, part_id, dist_q_c, sign_only, allow_full,
                ) else {
                    break;
                };
                let held_bytes = loaded_part_held_bytes(&hit, meta, caches_partition_codes);
                if warm_bytes.saturating_add(held_bytes) > warm_budget {
                    break;
                }
                warm_bytes = warm_bytes.saturating_add(held_bytes);
                warm_parts.push(hit);
            }
            if warm_parts.len() == non_empty.len() {
                for _ in 0..warm_parts.len() {
                    metrics.record_index_cache_hit();
                }
                heap = score_direct_parts(
                    &index,
                    &raw_query,
                    warm_parts,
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
                scored_all_warm = true;
            }
        }

        let mut cursor = if scored_all_warm { non_empty.len() } else { 0 };
        while cursor < non_empty.len() {
            // Probe RAM-resident hits within each chunk and drop all partition
            // `Arc`s after scoring that chunk so peak held memory stays strictly
            // bounded by `chunk_bytes` (or a single oversized partition).
            let mut chunk_slots: Vec<Option<LoadedDirectPart>> = Vec::new();
            let mut miss_positions: Vec<(usize, (usize, f32))> = Vec::new();
            let mut acc_bytes = 0usize;
            let resident = resident_handle.loaded_store();

            while cursor < non_empty.len() && chunk_slots.len() < GLOBAL_TOPK_CHUNK_MAX_PARTITIONS {
                let (part_id, dist_q_c) = non_empty[cursor];
                match probe_chunk_part(
                    &index,
                    part_id,
                    dist_q_c,
                    sign_only,
                    resident,
                    !chunk_slots.is_empty(),
                    acc_bytes,
                    chunk_bytes,
                    miss_row_bytes,
                    full_row_bytes,
                )
                .await?
                {
                    ChunkProbe::Hit { part, held_bytes } => {
                        metrics.record_index_cache_hit();
                        acc_bytes = acc_bytes.saturating_add(held_bytes);
                        chunk_slots.push(Some(part));
                    }
                    ChunkProbe::Miss { est_bytes } => {
                        let offset = chunk_slots.len();
                        acc_bytes = acc_bytes.saturating_add(est_bytes);
                        miss_positions.push((offset, (part_id, dist_q_c)));
                        chunk_slots.push(None);
                    }
                    ChunkProbe::ChunkFull => break,
                }
                cursor += 1;
            }

            if miss_positions.len() == 1 {
                let resident = resident_handle.loaded_store();
                let (offset, (part_id, dist_q_c)) = miss_positions[0];
                let loaded = load_direct_part(
                    &index,
                    part_id,
                    dist_q_c,
                    sign_only,
                    resident,
                    metrics.as_ref(),
                )
                .await?;
                chunk_slots[offset] = Some(loaded);
            } else if !miss_positions.is_empty() {
                let fetched = stream::iter(miss_positions)
                    .map(|(offset, (part_id, dist_q_c))| {
                        let idx = index.clone();
                        let res = resident_handle.clone();
                        let met = metrics.clone();
                        async move {
                            let loaded = load_direct_part(
                                &idx,
                                part_id,
                                dist_q_c,
                                sign_only,
                                res.loaded_store(),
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
                    chunk_slots[offset] = Some(loaded);
                }
            }

            let loaded_parts: Vec<LoadedDirectPart> = chunk_slots.into_iter().flatten().collect();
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
    let total_rows: usize = loaded_parts.iter().map(|p| p.num_rows).sum();
    metrics.record_comparisons(total_rows);
    if total_rows == 0 {
        return Ok(heap);
    }

    if total_rows <= DIRECT_INLINE_ROWS {
        let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
        let resident = resident_handle.loaded_store();
        with_tl_u8_scratch(|u8_scratch| -> Result<()> {
            let mut f32_scratch = Vec::new();
            for part in &loaded_parts {
                let n = part.num_rows;
                if n == 0 {
                    continue;
                }
                let (calc, row_ids, has_tombstones) = make_calculator(
                    index,
                    raw_query,
                    part,
                    resident,
                    approx_mode,
                    need_ex,
                    &mut f32_scratch,
                )?;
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
        let res_clone = resident_handle.clone();
        let mask_clone = mask.clone();
        let metrics_clone = metrics.clone();
        let queued = Instant::now();
        return spawn_cpu(move || -> Result<BinaryHeap<OrderedNode<u64>>> {
            metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
            let _search_timer = IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
            let resident = res_clone.loaded_store();
            with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                let mut f32_scratch = Vec::new();
                for part in &loaded_parts {
                    let n = part.num_rows;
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
                        &mut f32_scratch,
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
    // non-empty partition inline before fanning out across cores, so shards
    // scanning farther partitions immediately prune against a tight bound
    // instead of evaluating thousands of far-away ex-codes against `+inf`.
    let mut seed_part_idx = 0usize;
    let mut seed_end = 0usize;
    if heap.len() < heap_capacity
        && let Some((idx, first_part)) = loaded_parts
            .iter()
            .enumerate()
            .find(|(_, part)| part.num_rows > 0)
    {
        let n0 = first_part.num_rows;
        let seed_rows = n0.min(256);
        let end = if seed_rows == n0 {
            n0
        } else {
            seed_rows - (seed_rows % BATCH_SIZE)
        };
        if end > 0 {
            let _search_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::Search);
            let resident = resident_handle.loaded_store();
            with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                let mut f32_scratch = Vec::new();
                let (calc, row_ids, has_tombstones) = make_calculator(
                    index,
                    raw_query,
                    first_part,
                    resident,
                    approx_mode,
                    need_ex,
                    &mut f32_scratch,
                )?;
                calc.accumulate_topk_range_with_scratch(
                    0..end,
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
            seed_part_idx = idx;
            seed_end = end;
        }
    }

    // Split both across and within large/skewed partitions along
    // `BATCH_SIZE = 32` boundaries and share the global `k`-th
    // exact bound atomically across all shards.
    let remaining_rows = total_rows.saturating_sub(seed_end);
    if remaining_rows == 0 {
        return Ok(heap);
    }
    let target_rows = (remaining_rows / max_scoring_tasks)
        .max(MIN_SHARD_ROWS)
        .div_ceil(BATCH_SIZE)
        * BATCH_SIZE;
    let mut shards: Vec<(usize, Range<usize>)> = Vec::new();
    for (part_idx, part) in loaded_parts.iter().enumerate() {
        let n = part.num_rows;
        let mut s = if part_idx == seed_part_idx {
            seed_end
        } else {
            0
        };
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
        tests::record_parallel_scoring_chunk();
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
            let mut local_heap = first_heap.take().unwrap_or_else(|| {
                BinaryHeap::with_capacity(heap_capacity.min(MAX_INITIAL_HEAP_CAPACITY))
            });
            let queued = Instant::now();
            spawn_cpu(move || -> Result<BinaryHeap<OrderedNode<u64>>> {
                metrics_clone.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                let _search_timer = IndexTimer::new(metrics_clone.as_ref(), IndexTiming::Search);
                let store = res_clone.loaded_store();
                with_tl_u8_scratch(|u8_scratch| -> Result<()> {
                    let mut f32_scratch = Vec::new();
                    for (part_idx, row_range) in group {
                        let part = &parts_clone[part_idx];
                        if part.num_rows == 0 || row_range.is_empty() {
                            continue;
                        }
                        let (calc, row_ids, has_tombstones) = make_calculator(
                            &idx_clone,
                            &rq_clone,
                            part,
                            store,
                            approx_mode,
                            need_ex,
                            &mut f32_scratch,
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
        let num_partitions = index.storage.ivf().num_partitions();
        for parts in &partitions_per_query {
            for idx in 0..parts.len() {
                let part_id = parts.value(idx) as usize;
                if part_id >= num_partitions {
                    return Err(Error::index(format!(
                        "partition id {part_id} out of range of {num_partitions} partitions"
                    )));
                }
            }
        }
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(vec![empty; query_count]));
    }
    if !pre_filter.is_empty() && !pre_filter.is_mask_equivalent() {
        return Ok(None);
    }

    let resident_handle = index.storage.resident_columns().clone();
    if index.caches_partition_codes() && resident_handle.loaded_store().is_none() {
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

    // Validate partition bounds and group distinct non-empty partitions deterministically.
    let num_partitions = index.storage.ivf().num_partitions();
    let mut part_assignments: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
    for (qi, (parts, dists)) in partitions_per_query
        .iter()
        .zip(q_c_dists_per_query.iter())
        .enumerate()
    {
        for (&p, &d) in parts.values().iter().zip(dists.values().iter()) {
            let pid = p as usize;
            if pid >= num_partitions {
                return Err(Error::index(format!(
                    "partition id {pid} out of range of {num_partitions} partitions"
                )));
            }
            if index.storage.partition_size(pid) > 0 {
                part_assignments.entry(pid).or_default().push((qi, d));
            }
        }
    }
    if part_assignments.is_empty() {
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(Some(vec![empty; query_count]));
    }

    #[cfg(test)]
    tests::record_direct_search();

    let sign_only = query.approx_mode == ApproxMode::Fast;
    let need_ex = !sign_only;
    let approx_mode = query.approx_mode;

    // Sort distinct partitions by ID for deterministic chunking and tie-breaks,
    // and bound loaded partition memory per chunk across all `ApproxMode`s.
    let mut sorted_assignments: Vec<(usize, Vec<(usize, f32)>)> =
        part_assignments.into_iter().collect();
    sorted_assignments.sort_unstable_by_key(|(pid, _)| *pid);

    let meta = index.storage.metadata();
    let caches_partition_codes = index.caches_partition_codes();
    let row_bytes = estimated_loaded_row_bytes(meta, caches_partition_codes, sign_only);
    let full_row_bytes = estimated_loaded_row_bytes(meta, caches_partition_codes, false);
    let chunk_byte_budget = direct_chunk_byte_budget(&index, sign_only);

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
        .map(|_| BinaryHeap::with_capacity(heap_capacity.min(MAX_INITIAL_HEAP_CAPACITY)))
        .collect();

    let mut cursor = 0usize;
    while cursor < sorted_assignments.len() {
        // Probe RAM-resident hits while building each chunk and charge warm
        // full entries their actual full-entry held bytes even in `Fast` mode
        // (including on async cache backends such as `MokaCacheBackend`).
        let mut loaded_map: HashMap<usize, LoadedDirectPart> = HashMap::new();
        let mut misses: Vec<usize> = Vec::new();
        let mut chunk_bytes = 0usize;
        let mut chunk_end = cursor;
        let resident = resident_handle.loaded_store();
        while chunk_end < sorted_assignments.len()
            && (chunk_end - cursor) < GLOBAL_TOPK_CHUNK_MAX_PARTITIONS
        {
            let pid = sorted_assignments[chunk_end].0;
            match probe_chunk_part(
                &index,
                pid,
                0.0,
                sign_only,
                resident,
                chunk_end > cursor,
                chunk_bytes,
                chunk_byte_budget,
                row_bytes,
                full_row_bytes,
            )
            .await?
            {
                ChunkProbe::Hit { part, held_bytes } => {
                    metrics.record_index_cache_hit();
                    chunk_bytes = chunk_bytes.saturating_add(held_bytes);
                    loaded_map.insert(pid, part);
                }
                ChunkProbe::Miss { est_bytes } => {
                    chunk_bytes = chunk_bytes.saturating_add(est_bytes);
                    misses.push(pid);
                }
                ChunkProbe::ChunkFull => break,
            }
            chunk_end += 1;
        }

        let chunk_slice = &sorted_assignments[cursor..chunk_end];
        cursor = chunk_end;

        if !misses.is_empty() {
            let prepare_parallelism = get_num_compute_intensive_cpus().max(1);
            let fetched = stream::iter(misses)
                .map(|pid| {
                    let idx = index.clone();
                    let res = resident_handle.clone();
                    let met = metrics.clone();
                    async move {
                        let part = load_direct_part(
                            &idx,
                            pid,
                            0.0,
                            sign_only,
                            res.loaded_store(),
                            met.as_ref(),
                        )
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

        // Build per-query probe lists restricted to partitions in this chunk and
        // record actual loaded row comparisons (accurate under FRI deletions).
        let mut chunk_probes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); query_count];
        let mut chunk_comparisons = 0usize;
        for (pid, query_dists) in chunk_slice {
            let sz = loaded_map.get(pid).map_or(0, |part| part.num_rows);
            for &(qi, dist_q_c) in query_dists {
                chunk_probes[qi].push((*pid, dist_q_c));
                chunk_comparisons = chunk_comparisons.saturating_add(sz);
            }
        }
        metrics.record_comparisons(chunk_comparisons);
        if chunk_comparisons == 0 {
            continue;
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
                    let mut f32_scratch = Vec::new();
                    for &(pid, dist_q_c) in probes {
                        let part = parts_map.get(&pid).ok_or_else(|| {
                            Error::internal(format!("missing preloaded partition {pid}"))
                        })?;
                        let n = part.num_rows;
                        if n == 0 {
                            continue;
                        }
                        let (calc, row_ids, has_tombstones) = make_calculator_with_dist(
                            idx,
                            rq,
                            part,
                            dist_q_c,
                            store,
                            approx_mode,
                            need_ex,
                            &mut f32_scratch,
                        )?;
                        calc.accumulate_topk_range_with_scratch(
                            0..n,
                            heap_capacity,
                            lower_bound,
                            upper_bound,
                            row_ids,
                            mask_ref,
                            has_tombstones,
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
            score_query_heaps(
                &index,
                &raw_queries,
                &chunk_probes,
                &loaded_map,
                resident_handle.loaded_store(),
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
                    score_query_heaps(
                        &idx_clone,
                        &rqs_clone,
                        &probes_clone,
                        &parts_clone,
                        res_clone.loaded_store(),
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

    let mut batches = Vec::with_capacity(query_count);
    for heap in heaps {
        batches.push(global_heap_to_batch(heap, metrics.as_ref())?);
    }
    Ok(Some(batches))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashSet;

    use super::*;
    use arrow_array::types::Float32Type;
    use arrow_array::{ArrayRef, Float32Array};
    use futures::{FutureExt, TryStreamExt, future};
    use lance_core::ROW_ADDR;
    use lance_core::utils::address::RowAddress;
    use lance_datagen::{Dimension, Seed, array, gen_batch};
    use lance_derive::async_trait;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::prefilter::NoFilter;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::{DIST_COL, VectorIndex};
    use lance_linalg::distance::DistanceType;
    use lance_select::RowAddrTreeMap;

    use super::super::partition_search::test_observation::SearchTrace;
    use crate::dataset::{Dataset, WriteParams};
    use crate::index::prefilter::DatasetPreFilter;
    use crate::index::vector::{VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, VectorIndexParams};
    use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};
    use crate::io::exec::knn::{SegmentPreFilter, segment_ownership_mask};
    use crate::session::{ResidentColumnsSetting, Session};
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    tokio::task_local! {
        static DIRECT_SEARCHES: Cell<usize>;
        static PARALLEL_SCORING_CHUNKS_LOCAL: Cell<usize>;
        static LIVE_DIRECT_PARTS: Arc<LivePartTracker>;
    }

    #[derive(Default)]
    struct LivePartTracker {
        live_parts: AtomicUsize,
        peak_parts: AtomicUsize,
        live_bytes: AtomicUsize,
        peak_bytes: AtomicUsize,
    }

    impl LivePartTracker {
        fn live_parts(&self) -> usize {
            self.live_parts.load(Ordering::Relaxed)
        }

        fn peak_parts(&self) -> usize {
            self.peak_parts.load(Ordering::Relaxed)
        }

        fn live_bytes(&self) -> usize {
            self.live_bytes.load(Ordering::Relaxed)
        }

        fn peak_bytes(&self) -> usize {
            self.peak_bytes.load(Ordering::Relaxed)
        }
    }

    pub(super) struct LivePartGuard {
        tracker: Arc<LivePartTracker>,
        held_bytes: usize,
    }

    impl LivePartGuard {
        pub(super) fn enter(held_bytes: usize) -> Option<Self> {
            let tracker = LIVE_DIRECT_PARTS.try_with(Arc::clone).ok()?;
            let parts = tracker.live_parts.fetch_add(1, Ordering::Relaxed) + 1;
            tracker.peak_parts.fetch_max(parts, Ordering::Relaxed);
            let bytes = tracker
                .live_bytes
                .fetch_add(held_bytes, Ordering::Relaxed)
                .saturating_add(held_bytes);
            tracker.peak_bytes.fetch_max(bytes, Ordering::Relaxed);
            Some(Self {
                tracker,
                held_bytes,
            })
        }
    }

    impl Drop for LivePartGuard {
        fn drop(&mut self) {
            self.tracker.live_parts.fetch_sub(1, Ordering::Relaxed);
            self.tracker
                .live_bytes
                .fetch_sub(self.held_bytes, Ordering::Relaxed);
        }
    }

    async fn track_live_direct_parts<T>(
        search: impl Future<Output = T>,
    ) -> (T, Arc<LivePartTracker>) {
        let tracker = Arc::new(LivePartTracker::default());
        let out = LIVE_DIRECT_PARTS.scope(tracker.clone(), search).await;
        (out, tracker)
    }

    pub(super) fn record_direct_search() {
        let _ = DIRECT_SEARCHES.try_with(|count| count.set(count.get() + 1));
    }

    pub(super) fn record_parallel_scoring_chunk() {
        let _ = PARALLEL_SCORING_CHUNKS_LOCAL.try_with(|count| count.set(count.get() + 1));
    }

    async fn count_direct_searches<T>(search: impl Future<Output = T>) -> (T, usize) {
        DIRECT_SEARCHES
            .scope(Cell::new(0), async {
                let result = search.await;
                (result, DIRECT_SEARCHES.with(Cell::get))
            })
            .await
    }

    async fn count_parallel_scoring_chunks<T>(search: impl Future<Output = T>) -> (T, usize) {
        PARALLEL_SCORING_CHUNKS_LOCAL
            .scope(Cell::new(0), async {
                let result = search.await;
                (result, PARALLEL_SCORING_CHUNKS_LOCAL.with(Cell::get))
            })
            .await
    }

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
        let mut dataset = gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(32)),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(64),
                Some(WriteParams {
                    max_rows_per_file: 64,
                    session: Some(Arc::new(
                        Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
                    )),
                    ..Default::default()
                }),
            )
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

    fn ranked_hits(batches: &[RecordBatch]) -> Vec<(u64, u32)> {
        let mut hits: Vec<_> = batches
            .iter()
            .flat_map(|batch| {
                let ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
                let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
                ids.iter().copied().zip(distances.iter().copied())
            })
            .collect();
        hits.sort_unstable_by(|(lhs_id, lhs_dist), (rhs_id, rhs_dist)| {
            lhs_dist
                .total_cmp(rhs_dist)
                .then_with(|| lhs_id.cmp(rhs_id))
        });
        hits.into_iter()
            .map(|(id, dist)| (id, dist.to_bits()))
            .collect()
    }

    #[rstest::rstest]
    #[case::row_addresses(false, false, 256, 10)]
    #[case::stable_row_ids(true, false, 256, 10)]
    #[case::stable_row_addresses(true, true, 256, 10)]
    #[case::large_k(true, true, 4352, (isize::MAX as usize / size_of::<u64>()) + 1)]
    #[tokio::test]
    async fn test_rabit_direct_segment_prefilter(
        #[case] stable_row_ids: bool,
        #[case] use_row_addrs: bool,
        #[case] rows_per_fragment: u32,
        #[case] k: usize,
    ) {
        const DIM: usize = 32;
        let mut dataset = gen_batch()
            .with_seed(Seed::from(42))
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(rows_per_fragment),
                Some(WriteParams {
                    max_rows_per_file: rows_per_fragment as usize,
                    enable_stable_row_ids: stable_row_ids,
                    session: Some(Arc::new(
                        Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
                    )),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        if use_row_addrs {
            dataset
                .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
                .await
                .unwrap();
        }
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(1),
            RQBuildParams::new(5),
        );
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            segments.push(
                dataset
                    .create_index_builder(&["vector"], IndexType::Vector, &params)
                    .name("worker_idx".to_owned())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("vec_idx", "vector", segments)
            .await
            .unwrap();

        for (delete, scalar) in [(false, false), (true, false), (false, true)] {
            if delete {
                dataset
                    .delete(&format!("id % {rows_per_fragment} = 0"))
                    .await
                    .unwrap();
            }
            let dataset = Arc::new(dataset.clone());
            let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
            assert_eq!(segments.len(), 2);
            assert!(
                segments
                    .iter()
                    .all(|segment| segment.results_are_row_addrs() == use_row_addrs)
            );

            let mut scan = dataset.scan();
            scan.project(&["id"])
                .unwrap()
                .with_row_address()
                .with_row_id();
            if scalar {
                scan.filter("id % 2 = 0").unwrap();
            }
            let live = scan.try_into_batch().await.unwrap();
            let addresses = live[ROW_ADDR].as_primitive::<UInt64Type>().values();
            let id_column = if use_row_addrs { ROW_ADDR } else { ROW_ID };
            let ids = live[id_column].as_primitive::<UInt64Type>().values();
            let scalar_mask = scalar.then(|| {
                let allowed = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(ids.iter()));
                future::ready(Ok(Arc::new(allowed))).boxed()
            });
            let base = Arc::new(DatasetPreFilter::new_with_filter_future(
                dataset.clone(),
                &segments,
                scalar_mask,
                use_row_addrs,
            ));
            for segment in &segments {
                let ownership = segment_ownership_mask(&dataset, segment)
                    .await
                    .unwrap()
                    .unwrap();
                let filter = Arc::new(SegmentPreFilter::new(base.clone(), ownership));
                assert_eq!(filter.needs_partition_row_ids(), !scalar);
                let index = dataset
                    .open_vector_index_for_query("vector", &segment.uuid, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                let q1 = make_query(DIM, k, ApproxMode::Normal, 2);
                let mut q2 = q1.clone();
                q2.key = Arc::new(Float32Array::from(vec![0.2; DIM]));
                let (p1, d1) = index.find_partitions(&q1).unwrap();
                let (p2, d2) = index.find_partitions(&q2).unwrap();
                let mut batch_query = q1.clone();
                batch_query.key = Arc::new(Float32Array::from([[0.1; DIM], [0.2; DIM]].concat()));
                let (p1, d1, p2, d2) = (Arc::new(p1), Arc::new(d1), Arc::new(p2), Arc::new(d2));
                let run = || async {
                    let single = index
                        .clone()
                        .search_partitions(
                            q1.clone(),
                            p1.clone(),
                            d1.clone(),
                            0,
                            p1.len(),
                            filter.clone(),
                            None,
                            Arc::new(NoOpMetricsCollector),
                        )
                        .await
                        .unwrap()
                        .try_collect::<Vec<_>>()
                        .await
                        .unwrap();
                    let batch = index
                        .clone()
                        .search_partitions_batch(
                            batch_query.clone(),
                            vec![p1.clone(), p2.clone()],
                            vec![d1.clone(), d2.clone()],
                            filter.clone(),
                            Arc::new(NoOpMetricsCollector),
                        )
                        .await
                        .unwrap();
                    (single, batch)
                };
                let ((single, batch), direct_searches) = count_direct_searches(run()).await;
                assert_eq!(
                    direct_searches, 2,
                    "delete={delete}, scalar={scalar}, segment {}",
                    segment.uuid
                );
                // The task-local partition trace forces the generic search on the same index.
                let (generic_single, generic_batch) =
                    Arc::new(SearchTrace::default()).scope(run()).await;
                assert_eq!(batch.len(), 2);
                assert_eq!(generic_batch.len(), 2);
                let owned = segment.fragment_bitmap.as_ref().unwrap();
                let eligible: HashSet<_> = addresses
                    .iter()
                    .zip(ids.iter())
                    .filter_map(|(&addr, &id)| {
                        owned
                            .contains(RowAddress::from(addr).fragment_id())
                            .then_some(id)
                    })
                    .collect();
                let compare = |actual: &[(u64, u32)], expected: &[(u64, u32)]| {
                    assert_eq!(actual.len(), k.min(eligible.len()));
                    assert!(actual.iter().all(|(id, _)| eligible.contains(id)));
                    assert_eq!(actual, expected);
                };
                compare(&ranked_hits(&single), &ranked_hits(&generic_single));
                for (direct, generic) in batch.iter().zip(&generic_batch) {
                    compare(
                        &ranked_hits(std::slice::from_ref(direct)),
                        &ranked_hits(std::slice::from_ref(generic)),
                    );
                }
            }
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
        let (stream, direct_searches) = count_direct_searches(index.clone().search_partitions(
            query.clone(),
            parts.clone(),
            dists.clone(),
            0,
            parts.len(),
            filter.clone(),
            None,
            metrics.clone(),
        ))
        .await;
        assert_eq!(direct_searches, 0);
        let batches: Vec<RecordBatch> = stream.unwrap().try_collect().await.unwrap();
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
        let (batch_res, direct_searches) = count_direct_searches(index.search_partitions_batch(
            query,
            vec![parts],
            vec![dists],
            filter,
            metrics,
        ))
        .await;
        assert_eq!(direct_searches, 0);
        let batch_res = batch_res.unwrap();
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

    #[derive(Debug, Default)]
    struct BudgetSamples {
        before_reads: Vec<u64>,
        at_scoring_end: Vec<u64>,
    }

    #[derive(Debug)]
    struct DirectBudgetRecorder {
        budget: Arc<lance_io::read_budget::ReadMemoryBudget>,
        samples: std::sync::Mutex<BudgetSamples>,
    }

    impl lance_core::utils::io_stats::IoStatsRecorder for DirectBudgetRecorder {
        fn record_request(&self, _: &[Range<u64>]) {}

        fn records_read_lifecycle(&self) -> bool {
            true
        }

        fn record_read_started(&self, _: std::time::Duration) {
            let reserved = self.budget.reserved_bytes();
            self.samples.lock().unwrap().before_reads.push(reserved);
        }
    }

    #[derive(Default)]
    struct CountingMetrics {
        comparisons: AtomicUsize,
        cache_hits: AtomicUsize,
        cache_misses: AtomicUsize,
        parts_loaded: AtomicUsize,
        budget: Option<lance_io::read_budget::BudgetReader>,
        recorder: Option<Arc<DirectBudgetRecorder>>,
        io: Option<lance_io::scheduler::IoStats>,
    }

    impl MetricsCollector for CountingMetrics {
        fn record_parts_loaded(&self, num_parts: usize) {
            self.parts_loaded.fetch_add(num_parts, Ordering::Relaxed);
        }
        fn record_index_loads(&self, _: usize) {}
        fn record_comparisons(&self, num_comparisons: usize) {
            self.comparisons
                .fetch_add(num_comparisons, Ordering::Relaxed);
        }
        fn record_index_cache_hit(&self) {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
        }
        fn record_index_cache_miss(&self) {
            self.cache_misses.fetch_add(1, Ordering::Relaxed);
        }
        fn record_timing(&self, stage: IndexTiming, _: std::time::Duration) {
            if matches!(stage, IndexTiming::Search)
                && let Some(recorder) = &self.recorder
            {
                let reserved = recorder.budget.reserved_bytes();
                recorder
                    .samples
                    .lock()
                    .unwrap()
                    .at_scoring_end
                    .push(reserved);
            }
        }
        fn io_stats(&self) -> Option<lance_io::scheduler::IoStats> {
            self.io.clone()
        }
        fn read_budget(&self) -> Option<lance_io::read_budget::BudgetReader> {
            self.budget.as_ref().map(|b| b.sibling())
        }
    }

    fn auxiliary_column_reads(
        index: &RabitIndex,
        requests: &[lance_io::utils::tracking_store::IoRequestRecord],
        column: &str,
    ) -> Vec<(u64, u64)> {
        let reader = index.storage.reader();
        let metadata = reader.metadata();
        let projection = lance_file::versions::reader_projection_from_column_names(
            metadata.version,
            reader.schema(),
            &[column],
        )
        .unwrap();
        let mut reads = Vec::new();
        for column in projection.column_indices {
            for page in metadata.column_infos[column as usize].page_infos.iter() {
                for &(start, len) in page.buffer_offsets_and_sizes.iter() {
                    for request in requests.iter().filter(|request| {
                        request.path.filename() == Some(lance_index::INDEX_AUXILIARY_FILE_NAME)
                    }) {
                        let Some(range) = &request.range else {
                            assert!(!matches!(request.method, "get" | "get_opts"), "{request:?}");
                            continue;
                        };
                        let overlap = (start.max(range.start), (start + len).min(range.end));
                        if overlap.0 < overlap.1 {
                            reads.push(overlap);
                        }
                    }
                }
            }
        }
        reads.sort_unstable();
        reads
    }

    type SpilledFullEntries = HashMap<
        lance_core::cache::InternalCacheKey,
        (Option<lance_core::cache::CacheEntry>, Vec<u8>),
    >;

    /// Cache backend that spills full `IVFPartitionKey<FlatIndex, RabitQuantizer>`
    /// entries to local disk bytes while keeping all other keys in RAM, allowing
    /// tests to drop full entries from RAM (`CacheTier::Local`) and assert zero
    /// disk-tier deserialization during `ApproxMode::Fast`.
    #[derive(Debug)]
    struct DiskOnlyFullEntryBackend {
        memory: lance_core::cache::QuickCacheBackend,
        full_type_id: &'static str,
        full_entries: std::sync::Mutex<SpilledFullEntries>,
        disk_fetches: AtomicUsize,
    }

    impl DiskOnlyFullEntryBackend {
        fn new(capacity_bytes: usize) -> Self {
            let full_type_id =
                <IVFPartitionKey<FlatIndex, RabitQuantizer> as lance_core::cache::CacheKey>::codec(
                )
                .expect("IVFPartitionKey<FlatIndex, RabitQuantizer> must have a codec")
                .type_id();
            Self {
                memory: lance_core::cache::QuickCacheBackend::with_shard_policy(
                    capacity_bytes,
                    lance_core::cache::QuickCacheShardPolicy::Single,
                ),
                full_type_id,
                full_entries: std::sync::Mutex::new(HashMap::new()),
                disk_fetches: AtomicUsize::new(0),
            }
        }

        fn spill_all_full_entries_to_disk(&self) -> usize {
            let mut map = self.full_entries.lock().unwrap();
            let mut spilled = 0;
            for (mem, disk) in map.values_mut() {
                if mem.take().is_some() && !disk.is_empty() {
                    spilled += 1;
                }
            }
            spilled
        }

        fn disk_fetches(&self) -> usize {
            self.disk_fetches.load(Ordering::Relaxed)
        }
    }

    #[async_trait]
    impl lance_core::cache::CacheBackend for DiskOnlyFullEntryBackend {
        async fn get(
            &self,
            key: &lance_core::cache::InternalCacheKey,
            codec: Option<lance_core::cache::CacheCodec>,
        ) -> Option<lance_core::cache::CacheEntry> {
            if !codec.is_some_and(|c| c.type_id() == self.full_type_id) {
                return self.memory.get(key, codec).await;
            }
            let disk_bytes = {
                let map = self.full_entries.lock().unwrap();
                let (mem, disk) = map.get(key)?;
                if let Some(entry) = mem {
                    return Some(entry.clone());
                }
                disk.clone()
            };
            self.disk_fetches.fetch_add(1, Ordering::Relaxed);
            let decoded = codec?.deserialize(&bytes::Bytes::from(disk_bytes)).hit()?;
            self.full_entries
                .lock()
                .unwrap()
                .entry(*key)
                .and_modify(|(mem, _)| *mem = Some(decoded.clone()));
            Some(decoded)
        }

        async fn get_resident(
            &self,
            key: &lance_core::cache::InternalCacheKey,
        ) -> Option<lance_core::cache::CacheEntry> {
            if let Some((mem, _)) = self.full_entries.lock().unwrap().get(key) {
                return mem.clone();
            }
            self.memory.get_resident(key).await
        }

        async fn peek_resident(&self, key: &lance_core::cache::InternalCacheKey) -> bool {
            self.peek_tier(key).await == lance_core::cache::CacheTier::Resident
        }

        async fn peek_tier(
            &self,
            key: &lance_core::cache::InternalCacheKey,
        ) -> lance_core::cache::CacheTier {
            if let Some((mem, disk)) = self.full_entries.lock().unwrap().get(key) {
                return if mem.is_some() {
                    lance_core::cache::CacheTier::Resident
                } else if !disk.is_empty() {
                    lance_core::cache::CacheTier::Local
                } else {
                    lance_core::cache::CacheTier::Absent
                };
            }
            self.memory.peek_tier(key).await
        }

        async fn insert(
            &self,
            key: &lance_core::cache::InternalCacheKey,
            entry: lance_core::cache::CacheEntry,
            size_bytes: usize,
            codec: Option<lance_core::cache::CacheCodec>,
        ) {
            let Some(codec) = codec.filter(|c| c.type_id() == self.full_type_id) else {
                self.memory.insert(key, entry, size_bytes, codec).await;
                return;
            };
            let mut bytes = Vec::new();
            codec.serialize(&entry, &mut bytes).unwrap();
            self.full_entries
                .lock()
                .unwrap()
                .insert(*key, (Some(entry), bytes));
        }

        async fn get_or_insert<'a>(
            &self,
            key: &lance_core::cache::InternalCacheKey,
            loader: lance_core::cache::CacheLoader<'a>,
            codec: Option<lance_core::cache::CacheCodec>,
        ) -> Result<(lance_core::cache::CacheEntry, bool)> {
            if !codec.is_some_and(|c| c.type_id() == self.full_type_id) {
                return self.memory.get_or_insert(key, loader, codec).await;
            }
            if let Some(entry) = self.get(key, codec).await {
                return Ok((entry, true));
            }
            let (entry, size_bytes) = loader.await?;
            self.insert(key, entry.clone(), size_bytes, codec).await;
            Ok((entry, false))
        }

        fn capacity_bytes(&self) -> Option<usize> {
            self.memory.capacity_bytes()
        }

        async fn clear(&self) {
            self.full_entries.lock().unwrap().clear();
            self.memory.clear().await;
        }

        async fn num_entries(&self) -> usize {
            self.memory.num_entries().await + self.full_entries.lock().unwrap().len()
        }

        async fn size_bytes(&self) -> usize {
            self.memory.size_bytes().await
        }
    }

    struct MaskPreFilter(Arc<RowAddrMask>);

    #[async_trait]
    impl PreFilter for MaskPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }

        fn is_empty(&self) -> bool {
            false
        }

        fn mask(&self) -> Arc<RowAddrMask> {
            self.0.clone()
        }

        fn is_mask_equivalent(&self) -> bool {
            true
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            row_ids
                .enumerate()
                .filter_map(|(idx, &rid)| self.0.selected(rid).then_some(idx as u64))
                .collect()
        }

        fn filter_row_offsets_into(&self, row_ids: &[u64], out: &mut Vec<u32>) {
            out.clear();
            out.extend(
                row_ids
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &rid)| self.0.selected(rid).then_some(idx as u32)),
            );
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_non_resident_modes_parity_and_fri_deletions() {
        use crate::DatasetBuilder;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use lance_core::utils::tempfile::TempStrDir;

        const DIM: usize = 96;
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .with_seed(Seed::from(77))
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(64),
                Some(WriteParams {
                    max_rows_per_file: 64,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(4),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;

        let open_with_residency = |setting: ResidentColumnsSetting| {
            let uri = dir.as_str().to_string();
            async move {
                let session = Arc::new(Session::default().with_index_resident_columns(setting));
                let ds = DatasetBuilder::from_uri(&uri)
                    .with_session(session)
                    .load()
                    .await
                    .unwrap();
                let idx = ds
                    .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                (ds, idx)
            }
        };

        let check_parity = |idx_on: Arc<dyn VectorIndex>,
                            idx_off: Arc<dyn VectorIndex>,
                            filter: Arc<dyn PreFilter>,
                            expected_live_rows: usize| async move {
            let rabit_off = idx_off
                .as_any()
                .downcast_ref::<RabitIndex>()
                .expect("expected native RabitIndex");
            assert!(!rabit_off.caches_partition_codes());
            assert!(
                rabit_off
                    .storage
                    .resident_columns()
                    .loaded_store()
                    .is_none()
            );

            for mode in [ApproxMode::Normal, ApproxMode::Fast, ApproxMode::Accurate] {
                for parallelism in [1, 2] {
                    let q1 = make_query(DIM, 10, mode, parallelism);
                    let mut q2 = q1.clone();
                    q2.key = Arc::new(Float32Array::from(vec![0.25f32; DIM]));
                    let mut batch_q = q1.clone();
                    batch_q.key =
                        Arc::new(Float32Array::from([[0.1f32; DIM], [0.25f32; DIM]].concat()));
                    let (p1, d1) = idx_on.find_partitions(&q1).unwrap();
                    let (p2, d2) = idx_on.find_partitions(&q2).unwrap();
                    let (p1, d1, p2, d2) = (Arc::new(p1), Arc::new(d1), Arc::new(p2), Arc::new(d2));

                    let on_single: Vec<RecordBatch> = idx_on
                        .clone()
                        .search_partitions(
                            q1.clone(),
                            p1.clone(),
                            d1.clone(),
                            0,
                            p1.len(),
                            filter.clone(),
                            None,
                            Arc::new(NoOpMetricsCollector),
                        )
                        .await
                        .unwrap()
                        .try_collect()
                        .await
                        .unwrap();
                    let off_metrics = Arc::new(CountingMetrics::default());
                    let (off_single, direct_single) =
                        count_direct_searches(idx_off.clone().search_partitions(
                            q1.clone(),
                            p1.clone(),
                            d1.clone(),
                            0,
                            p1.len(),
                            filter.clone(),
                            None,
                            off_metrics.clone(),
                        ))
                        .await;
                    assert_eq!(direct_single, 1, "single {mode:?} p={parallelism}");
                    let off_single: Vec<RecordBatch> =
                        off_single.unwrap().try_collect().await.unwrap();
                    assert_eq!(
                        ranked_hits(&off_single),
                        ranked_hits(&on_single),
                        "single bit-exact parity failed for {mode:?} p={parallelism}"
                    );
                    if mode != ApproxMode::Fast {
                        assert_eq!(
                            off_metrics.comparisons.load(Ordering::Relaxed),
                            expected_live_rows
                        );
                    }

                    let on_batch = idx_on
                        .clone()
                        .search_partitions_batch(
                            batch_q.clone(),
                            vec![p1.clone(), p2.clone()],
                            vec![d1.clone(), d2.clone()],
                            filter.clone(),
                            Arc::new(NoOpMetricsCollector),
                        )
                        .await
                        .unwrap();
                    let batch_metrics = Arc::new(CountingMetrics::default());
                    let (off_batch, direct_batch) =
                        count_direct_searches(idx_off.clone().search_partitions_batch(
                            batch_q,
                            vec![p1, p2],
                            vec![d1, d2],
                            filter.clone(),
                            batch_metrics.clone(),
                        ))
                        .await;
                    assert_eq!(direct_batch, 1, "batch {mode:?} p={parallelism}");
                    let off_batch = off_batch.unwrap();
                    for (got, expected) in off_batch.iter().zip(&on_batch) {
                        assert_eq!(
                            ranked_hits(std::slice::from_ref(got)),
                            ranked_hits(std::slice::from_ref(expected)),
                            "batch bit-exact parity failed for {mode:?} p={parallelism}"
                        );
                    }
                    if mode != ApproxMode::Fast {
                        assert_eq!(
                            batch_metrics.comparisons.load(Ordering::Relaxed),
                            expected_live_rows * 2
                        );
                    }
                }
            }
        };

        // 1. Pre-FRI parity with NoFilter and masked prefilter.
        let (_ds_on, idx_on) = open_with_residency(ResidentColumnsSetting::On).await;
        let (_ds_off, idx_off) = open_with_residency(ResidentColumnsSetting::Off).await;
        check_parity(idx_on.clone(), idx_off.clone(), Arc::new(NoFilter), 256).await;

        let allowed = RowAddrTreeMap::from_iter((0u64..256).filter(|r| r % 3 == 0));
        let mask_filter: Arc<dyn PreFilter> =
            Arc::new(MaskPreFilter(Arc::new(RowAddrMask::from_allowed(allowed))));
        check_parity(idx_on, idx_off, mask_filter, 256).await;

        // 2. Delete ALL rows of partition 0 (whole-partition deletion -> batch.num_rows() == 0)
        //    plus half of partition 1 (partial deletion), then compact to activate FRI remapping.
        let (_ds_inspect, idx_inspect) = open_with_residency(ResidentColumnsSetting::Off).await;
        let rabit = idx_inspect.as_any().downcast_ref::<RabitIndex>().unwrap();
        let part0_entry = rabit
            .load_partition_with_reservation(0, false, &NoOpMetricsCollector)
            .await
            .unwrap()
            .0;
        let part1_entry = rabit
            .load_partition_with_reservation(1, false, &NoOpMetricsCollector)
            .await
            .unwrap()
            .0;
        let p0_addrs: Vec<u64> = part0_entry.storage.row_ids_slice().unwrap().to_vec();
        let p1_half_addrs: Vec<u64> = part1_entry
            .storage
            .row_ids_slice()
            .unwrap()
            .iter()
            .step_by(2)
            .copied()
            .collect();
        let mut to_delete = p0_addrs;
        to_delete.extend(p1_half_addrs);
        let delete_expr = to_delete
            .iter()
            .map(|a| format!("_rowaddr = {a}"))
            .collect::<Vec<_>>()
            .join(" OR ");
        dataset.delete(&delete_expr).await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live_rows = dataset.count_rows(None).await.unwrap();
        assert!(live_rows > 0 && live_rows < 256);

        let (_ds_on_fri, idx_on_fri) = open_with_residency(ResidentColumnsSetting::On).await;
        let (_ds_off_fri, idx_off_fri) = open_with_residency(ResidentColumnsSetting::Off).await;
        let rabit_off_fri = idx_off_fri.as_any().downcast_ref::<RabitIndex>().unwrap();
        assert!(rabit_off_fri.storage.is_remapped());
        check_parity(idx_on_fri, idx_off_fri, Arc::new(NoFilter), live_rows).await;
    }

    #[rstest::rstest]
    #[case::single_no_budget(false, false)]
    #[case::single_with_budget(false, true)]
    #[case::batch_no_budget(true, false)]
    #[case::batch_with_budget(true, true)]
    #[tokio::test]
    async fn test_rabit_direct_non_resident_fast_skips_disk_tier_full_entry_and_ex_io(
        #[case] is_batch: bool,
        #[case] with_budget: bool,
    ) {
        use crate::DatasetBuilder;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_io::read_budget::{QueryId, ReadMemoryBudget};

        const DIM: usize = 96;
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .with_seed(Seed::from(91))
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(128),
                Some(WriteParams {
                    max_rows_per_file: 128,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(4),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;

        // Reference Fast results with ResidentColumnsSetting::On.
        let ds_ref = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
            ))
            .load()
            .await
            .unwrap();
        let idx_ref = ds_ref
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Use the async object-store reader so `IoStatsRecorder::record_read_started`
        // and exact byte-range request tracking run on every read.
        let async_uri = format!("file-object-store://{}", dir.as_str());
        let backend = Arc::new(DiskOnlyFullEntryBackend::new(8 << 20));
        let budget = with_budget.then(|| Arc::new(ReadMemoryBudget::new(8 << 20)));
        let mut session =
            Session::with_index_cache_backend(backend.clone(), 4 << 20, Arc::default())
                .with_index_resident_columns(ResidentColumnsSetting::Off);
        if let Some(b) = &budget {
            session = session.with_read_memory_budget(b.clone());
        }
        let ds = DatasetBuilder::from_uri(&async_uri)
            .with_session(Arc::new(session))
            .load()
            .await
            .unwrap();
        let idx = ds
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let rabit = idx.as_any().downcast_ref::<RabitIndex>().unwrap();
        assert!(!rabit.caches_partition_codes());

        let normal_q = make_query(DIM, 10, ApproxMode::Normal, 1);
        let (parts, dists) = idx.find_partitions(&normal_q).unwrap();
        let (parts, dists) = (Arc::new(parts), Arc::new(dists));

        // 1. Run Normal to seed IVFPartitionKey entries and verify ex-code reads happen for Normal.
        let _ = ds.table_state.storage.io_stats_incremental();
        let _normal_batches: Vec<RecordBatch> = idx
            .clone()
            .search_partitions(
                normal_q,
                parts.clone(),
                dists.clone(),
                0,
                parts.len(),
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let normal_requests = ds.table_state.storage.io_stats_incremental().requests;
        assert!(
            !auxiliary_column_reads(rabit, &normal_requests, RABIT_BLOCKED_EX_CODE_COLUMN)
                .is_empty(),
            "Normal control must read ex-code column ranges"
        );

        // 2. Evict all full entries from RAM so they exist ONLY on the disk tier (`CacheTier::Local`).
        let spilled = backend.spill_all_full_entries_to_disk();
        assert!(spilled > 0);
        for pid in 0..4 {
            let key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(pid);
            assert_eq!(
                rabit.index_cache.peek_tier_with_key(&key).await,
                lance_core::cache::CacheTier::Local
            );
            assert!(!rabit.index_cache.peek_resident_with_key(&key).await);
        }

        // 3. Run ApproxMode::Fast (cold Plane 0 miss: single or batch, with or without read_budget).
        let fast_q = make_query(DIM, 10, ApproxMode::Fast, 1);
        if let Some(b) = &budget {
            b.reset_peak();
        }
        let recorder = budget.as_ref().map(|b| {
            Arc::new(DirectBudgetRecorder {
                budget: b.clone(),
                samples: std::sync::Mutex::default(),
            })
        });
        let io = recorder
            .as_ref()
            .map(|r| lance_io::scheduler::IoStats::with_recorder(r.clone()));
        let metrics = Arc::new(CountingMetrics {
            budget: budget.as_ref().map(|b| b.reader(QueryId::unique())),
            recorder: recorder.clone(),
            io,
            ..Default::default()
        });
        let _ = ds.table_state.storage.io_stats_incremental();
        if is_batch {
            let mut batch_q = fast_q.clone();
            batch_q.key = Arc::new(Float32Array::from([[0.1f32; DIM], [0.2f32; DIM]].concat()));
            let ref_res = idx_ref
                .clone()
                .search_partitions_batch(
                    batch_q.clone(),
                    vec![parts.clone(), parts.clone()],
                    vec![dists.clone(), dists.clone()],
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap();
            let (got, direct_calls) = count_direct_searches(idx.clone().search_partitions_batch(
                batch_q,
                vec![parts.clone(), parts.clone()],
                vec![dists.clone(), dists.clone()],
                Arc::new(NoFilter),
                metrics.clone(),
            ))
            .await;
            assert_eq!(direct_calls, 1);
            let got = got.unwrap();
            for (g, r) in got.iter().zip(&ref_res) {
                assert_eq!(
                    ranked_hits(std::slice::from_ref(g)),
                    ranked_hits(std::slice::from_ref(r))
                );
            }
        } else {
            let ref_res: Vec<RecordBatch> = idx_ref
                .clone()
                .search_partitions(
                    fast_q.clone(),
                    parts.clone(),
                    dists.clone(),
                    0,
                    parts.len(),
                    Arc::new(NoFilter),
                    None,
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let (got, direct_calls) = count_direct_searches(idx.clone().search_partitions(
                fast_q.clone(),
                parts.clone(),
                dists.clone(),
                0,
                parts.len(),
                Arc::new(NoFilter),
                None,
                metrics.clone(),
            ))
            .await;
            assert_eq!(direct_calls, 1);
            let got: Vec<RecordBatch> = got.unwrap().try_collect().await.unwrap();
            assert_eq!(ranked_hits(&got), ranked_hits(&ref_res));
        }

        let fast_requests = ds.table_state.storage.io_stats_incremental().requests;
        // Zero full-entry disk-tier deserializations!
        assert_eq!(
            backend.disk_fetches(),
            0,
            "Fast mode must never deserialize spilled FullPartition entries from disk"
        );
        // Exact column byte-range verification: sign codes read, ZERO ex-codes or ex-factors read.
        assert!(
            !auxiliary_column_reads(rabit, &fast_requests, RABIT_CODE_COLUMN).is_empty(),
            "Fast cold miss must read sign codes"
        );
        for ex_col in [
            RABIT_BLOCKED_EX_CODE_COLUMN,
            EX_ADD_FACTORS_COLUMN,
            EX_SCALE_FACTORS_COLUMN,
        ] {
            assert!(
                auxiliary_column_reads(rabit, &fast_requests, ex_col).is_empty(),
                "Fast mode must read zero byte ranges overlapping {ex_col}"
            );
        }
        // Exact cache/part-load metrics on cold miss across all 4 distinct partitions.
        assert_eq!(metrics.cache_hits.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.cache_misses.load(Ordering::Relaxed), 4);
        assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 4);
        if let Some(b) = &budget {
            let before_reads = recorder
                .as_ref()
                .unwrap()
                .samples
                .lock()
                .unwrap()
                .before_reads
                .clone();
            assert!(
                !before_reads.is_empty() && before_reads.iter().all(|&bytes| bytes > 0),
                "Plane 0 load must hold a read_budget reservation before storage I/O: {before_reads:?}"
            );
            assert!(
                b.stats().peak_reserved_bytes > 0,
                "peak_reserved_bytes must be > 0 during cold Plane 0 load"
            );
            assert_eq!(
                b.reserved_bytes(),
                0,
                "read_budget reservation must be released after Fast scoring completes"
            );
        }

        // 4. Repeat Fast on warmed Plane 0 entries: all 4 hit RAM, zero misses, zero loads, zero I/O.
        let warm_metrics = Arc::new(CountingMetrics {
            budget: budget.as_ref().map(|b| b.reader(QueryId::unique())),
            ..Default::default()
        });
        let _ = ds.table_state.storage.io_stats_incremental();
        let _warm: Vec<RecordBatch> = idx
            .clone()
            .search_partitions(
                fast_q,
                parts,
                dists,
                0,
                4,
                Arc::new(NoFilter),
                None,
                warm_metrics.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(warm_metrics.cache_hits.load(Ordering::Relaxed), 4);
        assert_eq!(warm_metrics.cache_misses.load(Ordering::Relaxed), 0);
        assert_eq!(warm_metrics.parts_loaded.load(Ordering::Relaxed), 0);
        assert_eq!(ds.table_state.storage.io_stats_incremental().read_bytes, 0);
        assert_eq!(backend.disk_fetches(), 0);
    }

    #[tokio::test]
    async fn test_rabit_direct_sign_plane_budget_held_during_scoring_and_single_flight() {
        use crate::DatasetBuilder;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_io::read_budget::{QueryId, ReadMemoryBudget};

        const DIM: usize = 96;
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .with_seed(Seed::from(103))
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(128),
                Some(WriteParams {
                    max_rows_per_file: 128,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(4),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;
        let async_uri = format!("file-object-store://{}", dir.as_str());

        // Part A: With cache disabled (`capacity == 0`), Plane 0 is not kept in RAM,
        // so the read_budget reservation must be acquired before I/O, remain held
        // throughout scoring (`at_scoring_end > 0`), and release to 0 once dropped.
        let budget = Arc::new(ReadMemoryBudget::new(8 << 20));
        let ds_uncached = DatasetBuilder::from_uri(&async_uri)
            .with_session(Arc::new(
                Session::new(0, 4 << 20, Arc::default())
                    .with_index_resident_columns(ResidentColumnsSetting::Off)
                    .with_read_memory_budget(budget.clone()),
            ))
            .load()
            .await
            .unwrap();
        let idx_uncached = ds_uncached
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let fast_q = make_query(DIM, 10, ApproxMode::Fast, 1);
        let (parts, dists) = idx_uncached.find_partitions(&fast_q).unwrap();
        let (parts, dists) = (Arc::new(parts), Arc::new(dists));

        for is_batch in [false, true] {
            budget.reset_peak();
            let recorder = Arc::new(DirectBudgetRecorder {
                budget: budget.clone(),
                samples: std::sync::Mutex::default(),
            });
            let io = lance_io::scheduler::IoStats::with_recorder(recorder.clone());
            let metrics = Arc::new(CountingMetrics {
                budget: Some(budget.reader(QueryId::unique())),
                recorder: Some(recorder.clone()),
                io: Some(io),
                ..Default::default()
            });
            if is_batch {
                let mut bq = fast_q.clone();
                bq.key = Arc::new(Float32Array::from([[0.1f32; DIM], [0.2f32; DIM]].concat()));
                let _ = idx_uncached
                    .clone()
                    .search_partitions_batch(
                        bq,
                        vec![parts.clone(), parts.clone()],
                        vec![dists.clone(), dists.clone()],
                        Arc::new(NoFilter),
                        metrics.clone(),
                    )
                    .await
                    .unwrap();
            } else {
                let _: Vec<RecordBatch> = idx_uncached
                    .clone()
                    .search_partitions(
                        fast_q.clone(),
                        parts.clone(),
                        dists.clone(),
                        0,
                        parts.len(),
                        Arc::new(NoFilter),
                        None,
                        metrics.clone(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
            }
            let samples = recorder.samples.lock().unwrap();
            assert!(
                !samples.before_reads.is_empty() && samples.before_reads.iter().all(|&b| b > 0),
                "is_batch={is_batch} read before reserving: {:?}",
                samples.before_reads
            );
            assert!(
                !samples.at_scoring_end.is_empty() && samples.at_scoring_end.iter().all(|&b| b > 0),
                "is_batch={is_batch} dropped uncached Plane 0 reservation before scoring finished: {:?}",
                samples.at_scoring_end
            );
            assert!(budget.stats().peak_reserved_bytes > 0);
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 4);
            assert_eq!(metrics.cache_misses.load(Ordering::Relaxed), 4);
            assert_eq!(metrics.cache_hits.load(Ordering::Relaxed), 0);
        }

        // Part B: Single-flight deduplication across concurrent cold Plane 0 queries
        // for BOTH non-resident (`Off`) and resident (`On`) sign-only branches:
        // `parts_loaded` must count actual loader executions once per partition.
        for setting in [ResidentColumnsSetting::Off, ResidentColumnsSetting::On] {
            let ds_conc = DatasetBuilder::from_uri(&async_uri)
                .with_session(Arc::new(
                    Session::default().with_index_resident_columns(setting),
                ))
                .load()
                .await
                .unwrap();
            let idx_conc = ds_conc
                .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let shared_metrics = Arc::new(CountingMetrics::default());
            let barrier = Arc::new(tokio::sync::Barrier::new(4));
            let futs = (0..4).map(|_| {
                let idx = idx_conc.clone();
                let q = fast_q.clone();
                let p = parts.clone();
                let d = dists.clone();
                let m = shared_metrics.clone();
                let b = barrier.clone();
                async move {
                    b.wait().await;
                    let _: Vec<RecordBatch> = idx
                        .search_partitions(q, p, d, 0, 4, Arc::new(NoFilter), None, m)
                        .await
                        .unwrap()
                        .try_collect()
                        .await
                        .unwrap();
                }
            });
            futures::future::join_all(futs).await;
            assert_eq!(
                shared_metrics.parts_loaded.load(Ordering::Relaxed),
                4,
                "setting={setting:?} must record part_load once per partition under concurrent cold Fast queries"
            );
            assert_eq!(
                shared_metrics.cache_misses.load(Ordering::Relaxed),
                4,
                "setting={setting:?} misses must match single-flight loads"
            );
            assert_eq!(
                shared_metrics.cache_hits.load(Ordering::Relaxed),
                12,
                "setting={setting:?} concurrent waiters must observe cache hits"
            );
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_non_resident_chunking_bounds_live_memory_under_eviction() {
        use crate::DatasetBuilder;
        use lance_core::utils::tempfile::TempStrDir;

        const DIM: usize = 96;
        const NLIST: usize = 16;
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .with_seed(Seed::from(131))
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(16),
                FragmentRowCount::from(128),
                Some(WriteParams {
                    max_rows_per_file: 128,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(NLIST),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;

        let ds_ref = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
            ))
            .load()
            .await
            .unwrap();
        let idx_ref = ds_ref
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Tight 32 KiB cache (`chunk_bytes = 16 KiB` = ~1–2 FullPartitions; total 16 FullPartitions ≈ 180+ KiB).
        // Loading early cold partitions evicts later cached partitions.
        let ds_tight = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::new(32 << 10, 4 << 20, Arc::default())
                    .with_index_resident_columns(ResidentColumnsSetting::Off),
            ))
            .load()
            .await
            .unwrap();
        let idx_tight = ds_tight
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let rabit_tight = idx_tight.as_any().downcast_ref::<RabitIndex>().unwrap();
        let full_row_bytes =
            estimated_loaded_row_bytes(rabit_tight.storage.metadata(), false, false);
        let all_full_bytes: usize = (0..NLIST)
            .map(|pid| rabit_tight.storage.partition_size(pid) * full_row_bytes)
            .sum();
        let max_single_full_part_bytes = (0..NLIST)
            .map(|pid| rabit_tight.storage.partition_size(pid) * full_row_bytes)
            .max()
            .unwrap();
        let acc_chunk_limit =
            direct_chunk_byte_budget(rabit_tight, false).max(max_single_full_part_bytes);
        let fast_chunk_limit =
            direct_chunk_byte_budget(rabit_tight, true).max(max_single_full_part_bytes);

        let all_parts = Arc::new(UInt32Array::from_iter_values(0u32..NLIST as u32));
        let all_dists = Arc::new(Float32Array::from(vec![1.0f32; NLIST]));
        let tail_parts = Arc::new(UInt32Array::from(vec![12u32, 13, 14, 15]));
        let tail_dists = Arc::new(Float32Array::from(vec![1.0f32; 4]));

        // 1. Warm tail partitions [12..15] as FullPartitions, then run single Accurate
        //    probing all 16 (cold [0..11] first -> evicts tail!). Peak live parts must
        //    stay bounded per chunk rather than pinning all warm partitions up front.
        let accurate_q = make_query(DIM, 10, ApproxMode::Accurate, 1);
        let _: Vec<RecordBatch> = idx_tight
            .clone()
            .search_partitions(
                accurate_q.clone(),
                tail_parts.clone(),
                tail_dists.clone(),
                0,
                4,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ref_acc: Vec<RecordBatch> = idx_ref
            .clone()
            .search_partitions(
                accurate_q.clone(),
                all_parts.clone(),
                all_dists.clone(),
                0,
                NLIST,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ((got_acc, direct_acc), acc_tracker) =
            track_live_direct_parts(count_direct_searches(idx_tight.clone().search_partitions(
                accurate_q.clone(),
                all_parts.clone(),
                all_dists.clone(),
                0,
                NLIST,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )))
            .await;
        assert_eq!(direct_acc, 1);
        let got_acc: Vec<RecordBatch> = got_acc.unwrap().try_collect().await.unwrap();
        assert_eq!(ranked_hits(&got_acc), ranked_hits(&ref_acc));
        assert_eq!(acc_tracker.live_parts(), 0);
        assert_eq!(acc_tracker.live_bytes(), 0);
        assert!(
            acc_tracker.peak_parts() <= 4,
            "Accurate single query pinned too many partitions at once: peak_parts={}",
            acc_tracker.peak_parts()
        );
        assert!(
            acc_tracker.peak_bytes() <= acc_chunk_limit,
            "Accurate single query peak_bytes={} exceeded chunk_limit={acc_chunk_limit} (all_full_bytes={all_full_bytes})",
            acc_tracker.peak_bytes()
        );

        // 2. Warm head partitions [0..3] as FullPartitions, then run single & batch Fast
        //    probing all 16: Fast reusing RAM FullPartitions must charge full-entry held
        //    bytes to the chunk budget so peak pinned parts/bytes stay bounded.
        let head_parts = Arc::new(UInt32Array::from(vec![0u32, 1, 2, 3]));
        let head_dists = Arc::new(Float32Array::from(vec![1.0f32; 4]));
        let _: Vec<RecordBatch> = idx_tight
            .clone()
            .search_partitions(
                accurate_q,
                head_parts,
                head_dists,
                0,
                4,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let fast_q = make_query(DIM, 10, ApproxMode::Fast, 1);
        let ref_fast: Vec<RecordBatch> = idx_ref
            .clone()
            .search_partitions(
                fast_q.clone(),
                all_parts.clone(),
                all_dists.clone(),
                0,
                NLIST,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ((got_fast, direct_fast), fast_tracker) =
            track_live_direct_parts(count_direct_searches(idx_tight.clone().search_partitions(
                fast_q.clone(),
                all_parts.clone(),
                all_dists.clone(),
                0,
                NLIST,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )))
            .await;
        assert_eq!(direct_fast, 1);
        let got_fast: Vec<RecordBatch> = got_fast.unwrap().try_collect().await.unwrap();
        assert_eq!(ranked_hits(&got_fast), ranked_hits(&ref_fast));
        assert_eq!(fast_tracker.live_parts(), 0);
        assert_eq!(fast_tracker.live_bytes(), 0);
        assert!(
            fast_tracker.peak_parts() < NLIST,
            "Fast single query pinned all partitions: peak_parts={}",
            fast_tracker.peak_parts()
        );
        assert!(
            fast_tracker.peak_bytes() <= fast_chunk_limit,
            "Fast single query peak_bytes={} exceeded chunk_limit={fast_chunk_limit} (all_full_bytes={all_full_bytes})",
            fast_tracker.peak_bytes()
        );

        let ((got_batch_fast, direct_batch_fast), batch_tracker) =
            track_live_direct_parts(count_direct_searches(idx_tight.search_partitions_batch(
                fast_q,
                vec![all_parts],
                vec![all_dists],
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )))
            .await;
        assert_eq!(direct_batch_fast, 1);
        assert_eq!(
            ranked_hits(&got_batch_fast.unwrap()),
            ranked_hits(&ref_fast)
        );
        assert_eq!(batch_tracker.live_parts(), 0);
        assert_eq!(batch_tracker.live_bytes(), 0);
        assert!(
            batch_tracker.peak_parts() < NLIST,
            "Fast batch query pinned all partitions: peak_parts={}",
            batch_tracker.peak_parts()
        );
        assert!(
            batch_tracker.peak_bytes() <= fast_chunk_limit,
            "Fast batch query peak_bytes={} exceeded chunk_limit={fast_chunk_limit} (all_full_bytes={all_full_bytes})",
            batch_tracker.peak_bytes()
        );
    }

    #[tokio::test]
    async fn test_rabit_direct_moka_async_cache_fast_respects_chunk_budget() {
        use crate::DatasetBuilder;
        use lance_core::cache::MokaCacheBackend;
        use lance_core::utils::tempfile::TempStrDir;

        const DIM: usize = 256;
        const NLIST: usize = 16;
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .with_seed(Seed::from(191))
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(1024),
                Some(WriteParams {
                    max_rows_per_file: 1024,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(NLIST),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;

        let all_parts = Arc::new(UInt32Array::from_iter_values(0u32..NLIST as u32));
        let all_dists = Arc::new(Float32Array::from(vec![1.0f32; NLIST]));
        let accurate_q = make_query(DIM, 10, ApproxMode::Accurate, 1);
        let fast_q = make_query(DIM, 10, ApproxMode::Fast, 1);

        let ds_ref = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
            ))
            .load()
            .await
            .unwrap();
        let idx_ref = ds_ref
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ref_fast: Vec<RecordBatch> = idx_ref
            .search_partitions(
                fast_q.clone(),
                all_parts.clone(),
                all_dists.clone(),
                0,
                NLIST,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Test both non-resident (`Off`, `FullPartition`) and resident (`On`, `PartitionCodes`)
        // on `MokaCacheBackend`, where `try_get_immediate` returns `Deferred` while async
        // `get_resident` hits RAM. Cache capacities hold all 16 warm full entries while
        // `chunk_bytes = cap / 2` sits strictly between `all_sign_bytes` and `all_full_bytes`.
        for (setting, cache_cap) in [
            (ResidentColumnsSetting::Off, 1_100 << 10),
            (ResidentColumnsSetting::On, 1_000 << 10),
        ] {
            let backend = Arc::new(MokaCacheBackend::with_capacity(cache_cap));
            let session = Session::with_index_cache_backend(backend, 4 << 20, Arc::default())
                .with_index_resident_columns(setting);
            let ds = DatasetBuilder::from_uri(dir.as_str())
                .with_session(Arc::new(session))
                .load()
                .await
                .unwrap();
            let idx = ds
                .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let rabit = idx.as_any().downcast_ref::<RabitIndex>().unwrap();
            let caches_codes = rabit.caches_partition_codes();
            assert_eq!(caches_codes, matches!(setting, ResidentColumnsSetting::On));

            let meta = rabit.storage.metadata();
            let sign_row_bytes = estimated_loaded_row_bytes(meta, caches_codes, true);
            let full_row_bytes = estimated_loaded_row_bytes(meta, caches_codes, false);
            let all_sign_bytes: usize = (0..NLIST)
                .map(|pid| rabit.storage.partition_size(pid) * sign_row_bytes)
                .sum();
            let all_full_bytes: usize = (0..NLIST)
                .map(|pid| rabit.storage.partition_size(pid) * full_row_bytes)
                .sum();
            let max_single_full_part_bytes = (0..NLIST)
                .map(|pid| rabit.storage.partition_size(pid) * full_row_bytes)
                .max()
                .unwrap();
            let chunk_bytes = direct_chunk_byte_budget(rabit, true);
            let chunk_limit = chunk_bytes.max(max_single_full_part_bytes);
            assert!(
                all_sign_bytes < chunk_bytes && chunk_bytes < all_full_bytes,
                "setting={setting:?} requires all_sign_bytes ({all_sign_bytes}) < chunk_bytes ({chunk_bytes}) < all_full_bytes ({all_full_bytes})"
            );

            // Warm all 16 partitions as full entries (`FullPartition` or `PartitionCodes`).
            let _: Vec<RecordBatch> = idx
                .clone()
                .search_partitions(
                    accurate_q.clone(),
                    all_parts.clone(),
                    all_dists.clone(),
                    0,
                    NLIST,
                    Arc::new(NoFilter),
                    None,
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();

            // Confirm `MokaCacheBackend` defers sync probes while async residency is true.
            for pid in 0..NLIST {
                if caches_codes {
                    let key = PartitionCodesKey { partition: pid };
                    assert!(rabit.raw_cache.try_get_immediate_with_key(&key).is_none());
                    assert!(
                        rabit.raw_cache.peek_resident_with_key(&key).await,
                        "expected warm PartitionCodes({pid}) in MokaCacheBackend"
                    );
                } else {
                    let key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(pid);
                    assert!(rabit.index_cache.try_get_immediate_with_key(&key).is_none());
                    assert!(
                        rabit.index_cache.peek_resident_with_key(&key).await,
                        "expected warm FullPartition({pid}) in MokaCacheBackend"
                    );
                }
            }

            // Single-query `Fast` must reuse warm full entries AND stay within `chunk_limit`.
            let single_metrics = Arc::new(CountingMetrics::default());
            let ((got_single, direct_single), single_tracker) =
                track_live_direct_parts(count_direct_searches(idx.clone().search_partitions(
                    fast_q.clone(),
                    all_parts.clone(),
                    all_dists.clone(),
                    0,
                    NLIST,
                    Arc::new(NoFilter),
                    None,
                    single_metrics.clone(),
                )))
                .await;
            assert_eq!(direct_single, 1);
            let got_single: Vec<RecordBatch> = got_single.unwrap().try_collect().await.unwrap();
            assert_eq!(ranked_hits(&got_single), ranked_hits(&ref_fast));
            assert_eq!(single_tracker.live_parts(), 0);
            assert_eq!(single_tracker.live_bytes(), 0);
            assert!(
                single_tracker.peak_parts() < NLIST,
                "Moka Fast single ({setting:?}) pinned all {NLIST} partitions: peak_parts={}",
                single_tracker.peak_parts()
            );
            assert!(
                single_tracker.peak_bytes() <= chunk_limit,
                "Moka Fast single ({setting:?}) peak_bytes={} exceeded chunk_limit={chunk_limit} (all_full_bytes={all_full_bytes})",
                single_tracker.peak_bytes()
            );
            assert_eq!(single_metrics.cache_hits.load(Ordering::Relaxed), NLIST);
            assert_eq!(single_metrics.cache_misses.load(Ordering::Relaxed), 0);
            assert_eq!(single_metrics.parts_loaded.load(Ordering::Relaxed), 0);

            // Batch `Fast` must likewise reuse warm full entries AND stay within `chunk_limit`.
            let batch_metrics = Arc::new(CountingMetrics::default());
            let ((got_batch, direct_batch), batch_tracker) =
                track_live_direct_parts(count_direct_searches(idx.search_partitions_batch(
                    fast_q.clone(),
                    vec![all_parts.clone()],
                    vec![all_dists.clone()],
                    Arc::new(NoFilter),
                    batch_metrics.clone(),
                )))
                .await;
            assert_eq!(direct_batch, 1);
            assert_eq!(ranked_hits(&got_batch.unwrap()), ranked_hits(&ref_fast));
            assert_eq!(batch_tracker.live_parts(), 0);
            assert_eq!(batch_tracker.live_bytes(), 0);
            assert!(
                batch_tracker.peak_parts() < NLIST,
                "Moka Fast batch ({setting:?}) pinned all {NLIST} partitions: peak_parts={}",
                batch_tracker.peak_parts()
            );
            assert!(
                batch_tracker.peak_bytes() <= chunk_limit,
                "Moka Fast batch ({setting:?}) peak_bytes={} exceeded chunk_limit={chunk_limit} (all_full_bytes={all_full_bytes})",
                batch_tracker.peak_bytes()
            );
            assert_eq!(batch_metrics.cache_hits.load(Ordering::Relaxed), NLIST);
            assert_eq!(batch_metrics.cache_misses.load(Ordering::Relaxed), 0);
            assert_eq!(batch_metrics.parts_loaded.load(Ordering::Relaxed), 0);
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_non_resident_parallel_scoring_and_cold_sign_plane_fri() {
        use crate::DatasetBuilder;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use lance_core::utils::tempfile::TempStrDir;

        const DIM: usize = 64;
        const NLIST: usize = 8;
        let dir = TempStrDir::default();
        // 6,144 rows across 4 fragments so > 4,096 live rows remain after deleting
        // partition 0 and half of partition 1, forcing parallel sharding (> DIRECT_INLINE_ROWS).
        let mut dataset = gen_batch()
            .with_seed(Seed::from(179))
            .col("id", array::step::<UInt64Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(1536),
                Some(WriteParams {
                    max_rows_per_file: 1536,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(NLIST),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;

        let ds_inspect = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::Off),
            ))
            .load()
            .await
            .unwrap();
        let idx_inspect = ds_inspect
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let rabit_inspect = idx_inspect.as_any().downcast_ref::<RabitIndex>().unwrap();
        let p0_entry = rabit_inspect
            .load_partition_with_reservation(0, false, &NoOpMetricsCollector)
            .await
            .unwrap()
            .0;
        let p1_entry = rabit_inspect
            .load_partition_with_reservation(1, false, &NoOpMetricsCollector)
            .await
            .unwrap()
            .0;
        let mut to_delete: Vec<u64> = p0_entry.storage.row_ids_slice().unwrap().to_vec();
        to_delete.extend(
            p1_entry
                .storage
                .row_ids_slice()
                .unwrap()
                .iter()
                .step_by(2)
                .copied(),
        );
        let delete_expr = to_delete
            .iter()
            .map(|a| format!("_rowaddr = {a}"))
            .collect::<Vec<_>>()
            .join(" OR ");
        dataset.delete(&delete_expr).await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live_rows = dataset.count_rows(None).await.unwrap();
        assert!(
            live_rows > DIRECT_INLINE_ROWS,
            "need > {DIRECT_INLINE_ROWS} live rows for parallel sharding, got {live_rows}"
        );

        let ds_on = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
            ))
            .load()
            .await
            .unwrap();
        let idx_on = ds_on
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Open a fresh COLD non-resident index and run ApproxMode::Fast FIRST
        // (before Normal/Accurate ever populate IVFPartitionKey) so cold FullSignPlane
        // FRI row-ID translation + parallel sharding are genuinely exercised.
        let ds_off = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::Off),
            ))
            .load()
            .await
            .unwrap();
        let idx_off = ds_off
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let rabit_off = idx_off.as_any().downcast_ref::<RabitIndex>().unwrap();
        assert!(rabit_off.storage.is_remapped());
        assert!(!rabit_off.caches_partition_codes());

        for mode in [ApproxMode::Fast, ApproxMode::Normal, ApproxMode::Accurate] {
            if mode == ApproxMode::Fast {
                for pid in 0..NLIST {
                    let full_key = IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(pid);
                    assert_eq!(
                        rabit_off.index_cache.peek_tier_with_key(&full_key).await,
                        lance_core::cache::CacheTier::Absent,
                        "Fast FRI test must start with cold IVFPartitionKey for partition {pid}"
                    );
                }
            }

            // 1. Parallel scoring (`query_parallelism = 2`, > 4,096 live rows -> PARALLEL_SCORING_CHUNKS).
            //    Run Fast first while IVFPartitionKey is still cold so cold FullSignPlane FRI runs.
            let mut q_par = make_query(DIM, 10, mode, 2);
            q_par.minimum_nprobes = NLIST;
            q_par.maximum_nprobes = Some(NLIST);
            // RaBitQ uses the query-to-centroid distance for both L2 scores and pruning bounds.
            let (all_parts, all_dists) = idx_on.find_partitions(&q_par).unwrap();
            assert_eq!(all_parts.len(), NLIST);
            let (all_parts, all_dists) = (Arc::new(all_parts), Arc::new(all_dists));
            let mut q_seq = q_par.clone();
            q_seq.query_parallelism = 1;
            let ref_par: Vec<RecordBatch> = idx_on
                .clone()
                .search_partitions(
                    q_par.clone(),
                    all_parts.clone(),
                    all_dists.clone(),
                    0,
                    NLIST,
                    Arc::new(NoFilter),
                    None,
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();

            let ((got_par, direct_par), parallel_chunks) = count_parallel_scoring_chunks(
                count_direct_searches(idx_off.clone().search_partitions(
                    q_par.clone(),
                    all_parts.clone(),
                    all_dists.clone(),
                    0,
                    NLIST,
                    Arc::new(NoFilter),
                    None,
                    Arc::new(NoOpMetricsCollector),
                )),
            )
            .await;
            assert_eq!(direct_par, 1, "parallel single {mode:?}");
            let got_par: Vec<RecordBatch> = got_par.unwrap().try_collect().await.unwrap();
            if get_num_compute_intensive_cpus() >= 2 {
                assert!(
                    parallel_chunks > 0,
                    "expected parallel scoring path (> {DIRECT_INLINE_ROWS} rows) for {mode:?}"
                );
            }
            let got_par_hits = ranked_hits(&got_par);
            let ref_par_hits = ranked_hits(&ref_par);
            if mode == ApproxMode::Fast {
                // Fast mode has no statistical lower-bound pruning, so parallel sharding
                // must be 100% bit-exact against ResidentColumnsSetting::On.
                assert_eq!(
                    got_par_hits, ref_par_hits,
                    "parallel FRI cold FullSignPlane single parity failed"
                );
            } else {
                // Multi-threaded Normal/Accurate tighten `shared_bound` concurrently across
                // shards (and `idx_off` compacts deleted partition 0 before seeding while
                // `idx_on` keeps tombstones). Score all `live_rows` sequentially with the
                // exact same `mode` (`k = live_rows` disables heap-threshold pruning) so
                // every returned hit is verified against bit-exact same-mode distance bits,
                // zero deleted rows, and high top-10 candidate membership coverage.
                let ref_all: Vec<RecordBatch> = idx_on
                    .clone()
                    .search_partitions(
                        Query {
                            k: live_rows,
                            ..q_seq.clone()
                        },
                        all_parts.clone(),
                        all_dists.clone(),
                        0,
                        NLIST,
                        Arc::new(NoFilter),
                        None,
                        Arc::new(NoOpMetricsCollector),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let ref_all_hits = ranked_hits(&ref_all);
                let ref_map: HashMap<u64, u32> = ref_all_hits.iter().copied().collect();
                let ref_top10: std::collections::HashSet<u64> =
                    ref_all_hits.iter().take(10).map(|&(rid, _)| rid).collect();
                assert_eq!(got_par_hits.len(), 10, "parallel single {mode:?}");
                for &(rid, bits) in &got_par_hits {
                    assert_eq!(
                        ref_map.get(&rid).copied(),
                        Some(bits),
                        "parallel FRI single {mode:?} returned unexpected row or distance bits for rid={rid}"
                    );
                }
                let overlap = got_par_hits
                    .iter()
                    .filter(|&&(rid, _)| ref_top10.contains(&rid))
                    .count();
                assert!(
                    overlap >= 8,
                    "parallel FRI single {mode:?} top-10 overlap too low: {overlap}/10"
                );
            }

            // 2. Sequential single (`query_parallelism = 1`) and batch (`query_parallelism = 2`)
            //    scan live rows in deterministic order with no cross-shard bound race: must be
            //    100% bit-exact across all modes.
            let ref_seq: Vec<RecordBatch> = idx_on
                .clone()
                .search_partitions(
                    q_seq.clone(),
                    all_parts.clone(),
                    all_dists.clone(),
                    0,
                    NLIST,
                    Arc::new(NoFilter),
                    None,
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let (got_seq, direct_seq) = count_direct_searches(idx_off.clone().search_partitions(
                q_seq,
                all_parts.clone(),
                all_dists.clone(),
                0,
                NLIST,
                Arc::new(NoFilter),
                None,
                Arc::new(NoOpMetricsCollector),
            ))
            .await;
            assert_eq!(direct_seq, 1, "seq single {mode:?}");
            let got_seq: Vec<RecordBatch> = got_seq.unwrap().try_collect().await.unwrap();
            assert_eq!(
                ranked_hits(&got_seq),
                ranked_hits(&ref_seq),
                "deterministic FRI single parity failed for {mode:?}"
            );

            let ref_batch = idx_on
                .clone()
                .search_partitions_batch(
                    q_par.clone(),
                    vec![all_parts.clone()],
                    vec![all_dists.clone()],
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap();
            let (got_batch, direct_batch) =
                count_direct_searches(idx_off.clone().search_partitions_batch(
                    q_par,
                    vec![all_parts.clone()],
                    vec![all_dists.clone()],
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                ))
                .await;
            assert_eq!(direct_batch, 1, "batch {mode:?}");
            assert_eq!(
                ranked_hits(&got_batch.unwrap()),
                ranked_hits(&ref_batch),
                "parallel FRI batch parity failed for {mode:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_rabit_direct_non_resident_constrained_and_disabled_cache() {
        use crate::DatasetBuilder;
        use lance_core::utils::tempfile::TempStrDir;

        const DIM: usize = 64;
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .with_seed(Seed::from(55))
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
            )
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(128),
                Some(WriteParams {
                    max_rows_per_file: 128,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(4),
            RQBuildParams::new(5),
        );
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
        let uuid = dataset
            .load_indices_by_name("vec_idx")
            .await
            .unwrap()
            .pop()
            .unwrap()
            .uuid;

        let ds_ref = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
            ))
            .load()
            .await
            .unwrap();
        let idx_ref = ds_ref
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // 1. Cache disabled (`index_cache_size == 0`) and constrained cache
        //    (`0 < cap < aux_bytes`): single Normal falls back (`direct == 0`) so
        //    generic streaming overlaps remote I/O with scoring, while Fast, Accurate,
        //    and batch stay in `rabit_direct` (`direct == 1`).
        let ds_disabled = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::new(0, 4 << 20, Arc::default())
                    .with_index_resident_columns(ResidentColumnsSetting::Off),
            ))
            .load()
            .await
            .unwrap();
        let idx_disabled = ds_disabled
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        let ds_constrained = DatasetBuilder::from_uri(dir.as_str())
            .with_session(Arc::new(
                Session::new(1024, 4 << 20, Arc::default())
                    .with_index_resident_columns(ResidentColumnsSetting::Off),
            ))
            .load()
            .await
            .unwrap();
        let idx_constrained = ds_constrained
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        for mode in [ApproxMode::Normal, ApproxMode::Fast, ApproxMode::Accurate] {
            let q = make_query(DIM, 10, mode, 1);
            let (parts, dists) = idx_ref.find_partitions(&q).unwrap();
            let (parts, dists) = (Arc::new(parts), Arc::new(dists));
            let ref_single: Vec<RecordBatch> = idx_ref
                .clone()
                .search_partitions(
                    q.clone(),
                    parts.clone(),
                    dists.clone(),
                    0,
                    parts.len(),
                    Arc::new(NoFilter),
                    None,
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let ref_batch = idx_ref
                .clone()
                .search_partitions_batch(
                    q.clone(),
                    vec![parts.clone()],
                    vec![dists.clone()],
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap();

            for (label, idx_test, expected_single_direct) in [
                (
                    "disabled",
                    idx_disabled.clone(),
                    usize::from(mode != ApproxMode::Normal),
                ),
                (
                    "constrained",
                    idx_constrained.clone(),
                    usize::from(mode != ApproxMode::Normal),
                ),
            ] {
                let (got_single, direct_single) =
                    count_direct_searches(idx_test.clone().search_partitions(
                        q.clone(),
                        parts.clone(),
                        dists.clone(),
                        0,
                        parts.len(),
                        Arc::new(NoFilter),
                        None,
                        Arc::new(NoOpMetricsCollector),
                    ))
                    .await;
                assert_eq!(
                    direct_single, expected_single_direct,
                    "{label} single {mode:?}"
                );
                let got_single: Vec<RecordBatch> = got_single.unwrap().try_collect().await.unwrap();
                assert_eq!(
                    ranked_hits(&got_single),
                    ranked_hits(&ref_single),
                    "{label} single parity {mode:?}"
                );

                let (got_batch, direct_batch) =
                    count_direct_searches(idx_test.search_partitions_batch(
                        q.clone(),
                        vec![parts.clone()],
                        vec![dists.clone()],
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                    ))
                    .await;
                assert_eq!(direct_batch, 1, "{label} batch {mode:?}");
                assert_eq!(
                    ranked_hits(&got_batch.unwrap()),
                    ranked_hits(&ref_batch),
                    "{label} batch parity {mode:?}"
                );
            }
        }
    }
}
