// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FM-Index for substring search (following the Infini-gram Mini paper)
//!
//! The FM-Index is a compressed full-text index based on the Burrows-Wheeler Transform (BWT).
//! It supports substring matching via backward search. Patterns containing spaces
//! return candidates that require source rechecking because indexing maps NUL to space.
//!
//! Architecture (matching the paper):
//!   - Huffman-shaped Wavelet Tree over BWT for entropy-compressed rank queries (~0.26N)
//!   - Sampled Suffix Array every D-th position for locate (~N/D × 8 bytes)
//!   - doc_start_positions for mapping text positions to documents (tiny)
//!   - No doc_array — documents are resolved via SA sampling + LF-mapping + binary search
//!
//! Total index size: ~0.44N (matching paper's claim)
//!
//! Storage layout (v10 - blocked, partitioned):
//!   - BWT wavelet tree bitvectors in blocks of BLOCK_WORDS (32KB each)
//!   - SA samples stored as packed binary blocks after wavelet blocks
//!   - Row IDs and doc_start_positions in metadata
//!   - File metadata: c_table, huffman_codes, tree topology

use lance_core::utils::row_addr_remap::RowAddrRemap;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io::Write;
use std::sync::{Arc, LazyLock, OnceLock};

use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_execution::SendableRecordBatchStream;
use futures::stream::FuturesOrdered;
use futures::{StreamExt, TryStreamExt};
use lance_core::cache::{
    CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
    KeyBuilder, LanceCache, WeakLanceCache,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::parse::str_is_truthy;
use lance_core::utils::tokio::{
    get_global_num_compute_intensive_cpus, limit_compute_concurrency, spawn_cpu,
};
use lance_core::{Error, ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_index_core::remapping::{
    BatchRowIdRemapper, RowAddrTranslator, RowAddrTranslatorRef, check_batch_remapping_entry,
    remap_row_ids_async,
};
use roaring::RoaringBitmap;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::metrics::MetricsCollector;
use crate::pb;
use crate::progress::{IndexBuildProgress, NoopIndexBuildProgress};
use crate::scalar::expression::{ContainsQuerySupport, ScalarQueryParser, TextQueryParser};
use crate::scalar::registry::{
    BasicTrainer, DefaultTrainingRequest, ScalarIndexLoad, ScalarIndexPlugin, TrainingCriteria,
    TrainingOrdering, TrainingRequest, VALUE_COLUMN_NAME,
};
use crate::scalar::{
    AnyQuery, BuiltinIndexType, CreatedIndex, IndexFile, IndexReader, IndexStore,
    OldIndexDataFilter, RowIdRemapper, ScalarIndex, ScalarIndexParams, SearchResult, TextQuery,
    UpdateCriteria,
};
use crate::{Index, IndexType};

/// Schema of one FM-index block batch.
static BLOCK_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("node_id", DataType::UInt32, false),
        Field::new("block_id", DataType::UInt32, false),
        Field::new("words", DataType::LargeBinary, false),
        Field::new("prefix_rank", DataType::UInt64, false),
        Field::new("bit_len", DataType::UInt64, false),
    ]))
});

const FMINDEX_INDEX_VERSION: u32 = 10;
const BLOCK_WORDS: usize = 4096;
const BLOCK_BYTES: usize = BLOCK_WORDS * size_of::<u64>();
const PARTITION_SIZE: usize = 10_000;
const DEFAULT_PARTITION_SIZE_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_PREWARM_CHUNK_TARGET_BYTES: usize = 2 * 1024 * 1024;
const FMINDEX_PARTITION_FINGERPRINT_KEY: &str = "partition_fingerprint";
const SENTINEL_BYTE: u8 = 0xFF;

/// Process-wide cap on transient FM-index working sets across all segments,
/// concurrent searches, and prewarm operations. Sized at 256 MiB so cold S3 Standard
/// queries sustain ~17 concurrent 3.5 MiB partitions (saturating object-store I/O without
/// cold-latency regression) while keeping transient working memory strictly bounded well
/// below tight 4 GiB / 8 GiB pod limits.
const FM_WORKING_SET_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const FM_BUDGET_UNIT_BYTES: usize = 256 * 1024;
/// Bound per-chunk LF locate frontier and resolved SA buffers (~128 KiB total).
const LOCATE_CHUNK_SIZE: usize = 4_096;
/// Bound per-chunk async `BatchRowIdRemapper` translation calls in FM-Index locate,
/// merge, remap, and fragment-coverage paths.
const FM_BATCH_REMAP_CHUNK_SIZE: usize = LOCATE_CHUNK_SIZE;
/// Conservative O(1) scratch reservation charged ONLY when `FmRemapper::Batch` is active.
/// Covers caller chunk buffers + `remap_row_ids_async` + `FragmentReuseIndex` +
/// uncached 32-block `StablePartition` row-map chunk decode (`<= 8.25 MiB`) + counters (`<= 9.05 MiB` total).
const FM_BATCH_REMAP_SCRATCH_BYTES: usize = 10 * 1024 * 1024;
/// Base scratch reservation for hot-path chunked locate (frontier + resolved SA + overhead).
const FM_HOT_SCRATCH_BASE_BYTES: usize = 192 * 1024;
/// Upper bound on wavelet blocks cached locally per resident locate invocation (128 × ~33 KiB ≈ 4.1 MiB;
/// covers an entire 10K-row partition's ~85 wavelet blocks with zero mid-locate evictions).
const FM_HOT_WAVELET_CACHE_MAX_BLOCKS: usize = 128;
/// Upper bound on SA sample blocks cached locally per resident locate invocation (16 × ~33 KiB ≈ 528 KiB).
const FM_HOT_SA_CACHE_MAX_BLOCKS: usize = 16;
/// Conservative per-block allocation size (`BLOCK_BYTES` words + rank superblocks + Arc overhead).
const FM_RANK_BLOCK_ALLOC_BYTES: usize = BLOCK_BYTES + 1024;
/// Conservative reservation for an open IndexReader, its hex-encoded file schema
/// metadata (~340 KiB for 10K-row partitions), and temporary doc-map decoding.
const FM_READER_METADATA_OVERHEAD_BYTES: usize = 1024 * 1024;
/// Hard cap on decoded blocks retained locally within a single PartitionReadSession.
/// Sized at 4 MiB so an entire 10K-row partition's wavelet tree (~85 blocks ≈ 2.7 MiB)
/// fits in `local_blocks` without mid-locate evictions or re-decoding.
const FM_MAX_LOCAL_DECODED_BYTES: usize = 4 * 1024 * 1024;
/// Maximum wavelet block rows fetched per `read_ranges` call (64 × 32 KiB = 2 MiB raw,
/// <= 4 MiB transient peak during `concat_batches`).
const FM_MAX_BATCH_READ_ROWS: usize = 64;
/// Maximum SA sample block rows fetched per `read_ranges` call (16 × 32 KiB = 512 KiB raw,
/// <= 1 MiB transient peak during `concat_batches`).
const FM_MAX_SA_BATCH_READ_ROWS: usize = 16;
/// Upper bounds for reading a cold partition's wavelet columns in a single range call.
const FM_SMALL_PARTITION_MAX_FILE_BYTES: u64 = 5 * 1024 * 1024;
const FM_SMALL_PARTITION_MAX_WAVELET_ROWS: usize = 256;
/// Selective-query threshold: partitions with `<= 64` matched occurrences always admit
/// their locate wavelet/SA/doc-map entries into `index_cache`. Above this threshold,
/// bulk-scan locate entries are admitted only when `index_cache` has `>= 2×` the
/// total FM index size so broad scans never evict headers/directories or double-cache
/// gigabytes alongside an object-store page cache on memory-constrained nodes.
const FM_SELECTIVE_LOCATE_CACHE_MAX_OCCURRENCES: usize = 64;
/// Minimum matched occurrences before offloading a fully-resident locate chunk to `spawn_cpu`.
const FM_SPAWN_CPU_MIN_OCCURRENCES: usize = 256;

fn contains_query_support(pattern: &str) -> ContainsQuerySupport {
    // Index construction replaces NUL with space. Space matches are therefore
    // a superset of source matches, while NUL matches cannot be recovered.
    if pattern.as_bytes().contains(&0) {
        ContainsQuerySupport::Unsupported
    } else if pattern.contains(' ') {
        ContainsQuerySupport::NeedsRecheck
    } else {
        ContainsQuerySupport::Exact
    }
}

/// SA sampling rate. Store every D-th SA row (`SA[0], SA[D], ...`).
/// LF locate walks until reaching a sampled SA row (expected D steps, bounded by `bwt_len`).
const SA_SAMPLE_RATE: usize = 32;

static LANCE_FMINDEX_NUM_WORKERS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or(
        "LANCE_FMINDEX_NUM_WORKERS",
        get_global_num_compute_intensive_cpus(),
        0,
    )
});
static LANCE_FMINDEX_PARTITION_ROWS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or("LANCE_FMINDEX_PARTITION_ROWS", PARTITION_SIZE, 0)
});
static LANCE_FMINDEX_PARTITION_BYTES: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or(
        "LANCE_FMINDEX_PARTITION_BYTES",
        DEFAULT_PARTITION_SIZE_BYTES,
        0,
    )
});
static LANCE_FMINDEX_WRITE_QUEUE_SIZE: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| {
        lance_core::utils::parse::parse_env_int_or("LANCE_FMINDEX_WRITE_QUEUE_SIZE", 1, 0)
    });
static LANCE_FMINDEX_RESUME_EXISTING_PARTITIONS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| {
        std::env::var("LANCE_FMINDEX_RESUME_EXISTING_PARTITIONS")
            .map(|value| str_is_truthy(&value))
            .unwrap_or(false)
    });
static LANCE_FMINDEX_PREWARM_CHUNK_BYTES: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| {
        lance_core::utils::parse::parse_env_int_or(
            "LANCE_FMINDEX_PREWARM_CHUNK_BYTES",
            DEFAULT_PREWARM_CHUNK_TARGET_BYTES,
            0,
        )
    });
static LANCE_FMINDEX_PREWARM_CHUNK_CONCURRENCY: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| {
        lance_core::utils::parse::parse_env_int_or("LANCE_FMINDEX_PREWARM_CHUNK_CONCURRENCY", 1, 0)
    });

static GLOBAL_FM_BUDGET: LazyLock<Arc<FMWorkingSetBudget>> =
    LazyLock::new(|| Arc::new(FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES)));

/// Process-wide byte-budget semaphore bounding transient FM-index working memory
/// across all segments, concurrent queries, and prewarm tasks.
#[derive(Debug)]
struct FMWorkingSetBudget {
    semaphore: Arc<Semaphore>,
    max_permits: u32,
    unit_bytes: usize,
    #[cfg(test)]
    max_local_decoded_bytes: usize,
    #[cfg(test)]
    live_bytes: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    peak_live_bytes: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    permits_in_use: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    peak_permits_in_use: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    hot_cpu_offloads: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    hot_wavelet_cache_lookups: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    local_block_clears: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    cpu_offload_barriers: Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
}

#[derive(Debug)]
struct BudgetPermit {
    _permit: OwnedSemaphorePermit,
    #[cfg(test)]
    budget: Arc<FMWorkingSetBudget>,
    #[cfg(test)]
    permits: usize,
}

#[cfg(test)]
impl Drop for BudgetPermit {
    fn drop(&mut self) {
        self.budget
            .permits_in_use
            .fetch_sub(self.permits, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
struct LiveBytesGuard {
    budget: Arc<FMWorkingSetBudget>,
    bytes: usize,
}

#[cfg(test)]
impl LiveBytesGuard {
    fn new(budget: Arc<FMWorkingSetBudget>, bytes: usize) -> Self {
        let now = budget
            .live_bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::SeqCst)
            + bytes;
        budget
            .peak_live_bytes
            .fetch_max(now, std::sync::atomic::Ordering::SeqCst);
        Self { budget, bytes }
    }
}

#[cfg(test)]
impl Drop for LiveBytesGuard {
    fn drop(&mut self) {
        self.budget
            .live_bytes
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::SeqCst);
    }
}

impl FMWorkingSetBudget {
    fn new(budget_bytes: usize) -> Self {
        let unit_bytes = FM_BUDGET_UNIT_BYTES;
        let max_permits = budget_bytes.div_ceil(unit_bytes).max(1) as u32;
        Self {
            semaphore: Arc::new(Semaphore::new(max_permits as usize)),
            max_permits,
            unit_bytes,
            #[cfg(test)]
            max_local_decoded_bytes: FM_MAX_LOCAL_DECODED_BYTES,
            #[cfg(test)]
            live_bytes: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            peak_live_bytes: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            permits_in_use: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            peak_permits_in_use: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            hot_cpu_offloads: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            hot_wavelet_cache_lookups: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            local_block_clears: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            cpu_offload_barriers: None,
        }
    }

    #[cfg(test)]
    fn with_max_local_decoded_bytes(mut self, max_local_decoded_bytes: usize) -> Self {
        self.max_local_decoded_bytes = max_local_decoded_bytes;
        self
    }

    #[cfg(test)]
    fn with_cpu_offload_barriers(
        mut self,
        entered: Arc<std::sync::Barrier>,
        release: Arc<std::sync::Barrier>,
    ) -> Self {
        self.cpu_offload_barriers = Some((entered, release));
        self
    }

    /// Converts a conservative byte reservation into semaphore permits.
    ///
    /// For partitions whose single-partition reservation fits within `FM_WORKING_SET_BUDGET_BYTES`
    /// (256 MiB), the semaphore enforces the aggregate cap across all concurrent search, prewarm,
    /// and cold-statistics opens. For an extreme oversized single partition whose metadata alone
    /// exceeds 256 MiB (e.g., an explicit `LANCE_FMINDEX_PARTITION_ROWS=5000000` override with
    /// 1-byte strings where the file schema and base projection hold ~305 MiB before doc-map
    /// decode), clamping to `max_permits` intentionally serializes that open to concurrency 1
    /// (blocking all other FM opens while it holds the full permit pool) so forward progress is
    /// guaranteed without deadlock or rejecting already-built v10 partitions.
    fn permits_for_bytes(&self, bytes: usize) -> u32 {
        let needed = bytes.div_ceil(self.unit_bytes).max(1);
        needed.min(self.max_permits as usize) as u32
    }

    /// Acquires an owned permit upfront (never hold-and-wait) covering `bytes`.
    async fn acquire(self: &Arc<Self>, bytes: usize) -> Result<Arc<BudgetPermit>> {
        let permits = self.permits_for_bytes(bytes);
        let permit = self
            .semaphore
            .clone()
            .acquire_many_owned(permits)
            .await
            .map_err(|_| Error::execution("FM-Index working-set semaphore closed".to_string()))?;
        #[cfg(test)]
        {
            let now = self
                .permits_in_use
                .fetch_add(permits as usize, std::sync::atomic::Ordering::SeqCst)
                + permits as usize;
            self.peak_permits_in_use
                .fetch_max(now, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(Arc::new(BudgetPermit {
            _permit: permit,
            #[cfg(test)]
            budget: Arc::clone(self),
            #[cfg(test)]
            permits: permits as usize,
        }))
    }

    fn hot_scratch_bytes(num_docs: usize) -> usize {
        FM_HOT_SCRATCH_BASE_BYTES.saturating_add(num_docs.div_ceil(8))
    }

    /// Conservative upfront reservation for a pure-resident hot locate invocation,
    /// covering scratch bitsets, the per-call wavelet/SA block pointer slots, and worst-case
    /// retained `Arc<RankBitVec>` / `Arc<FMSaBlock>` bytes if the shared cache concurrently
    /// evicts every locally pinned block while the locate runs.
    fn hot_resident_reservation_bytes(
        num_docs: usize,
        total_wavelet_rows: usize,
        sa_samples_len: usize,
        with_batch_remapper: bool,
    ) -> usize {
        let wavelet_slots = total_wavelet_rows.saturating_mul(size_of::<Option<Arc<RankBitVec>>>());
        let wavelet_blocks = total_wavelet_rows
            .min(FM_HOT_WAVELET_CACHE_MAX_BLOCKS)
            .saturating_mul(FM_RANK_BLOCK_ALLOC_BYTES);
        let sa_blocks = sa_samples_len
            .div_ceil(BLOCK_WORDS)
            .min(FM_HOT_SA_CACHE_MAX_BLOCKS)
            .saturating_mul(FM_RANK_BLOCK_ALLOC_BYTES);
        let batch_overhead = if with_batch_remapper {
            FM_BATCH_REMAP_SCRATCH_BYTES.saturating_add(num_docs.saturating_mul(size_of::<u64>()))
        } else {
            0
        };
        Self::hot_scratch_bytes(num_docs)
            .saturating_add(wavelet_slots)
            .saturating_add(wavelet_blocks)
            .saturating_add(sa_blocks)
            .saturating_add(batch_overhead)
    }

    fn metadata_and_doc_map_bytes(file_size_bytes: u64, num_docs_hint: usize) -> usize {
        // Schema metadata (including hex-encoded `row_ids` and `doc_start_positions`,
        // 32 bytes/doc) is stored uncompressed in the Lance footer, so `M <= file_size_bytes`.
        // `FileReader` retains 2 copies (`metadata.file_schema` + `base_projection.schema`);
        // `CurrentIndexReader::resolve_projection` constructs a metadata-free schema before
        // projection so neither transient construction nor cached plans clone metadata (0x M);
        // `FMPartitionDocMap::from_metadata` decodes hex directly into compact u64/u32 slices
        // without intermediate Vec<u8> buffers (<= 0.5 * M).
        // Total worst-case peak metadata + doc_map = 2.5 * M <= 2.5 * file_size_bytes.
        let base = FM_READER_METADATA_OVERHEAD_BYTES.saturating_add(512 * 1024);
        if file_size_bytes > 0 {
            let file_bytes = file_size_bytes as usize;
            file_bytes
                .saturating_mul(2)
                .saturating_add(file_bytes / 2)
                .max(base)
        } else {
            num_docs_hint.saturating_mul(80).max(base)
        }
    }

    /// Conservative reservation covering all simultaneously live buffers of a cold/partial-miss
    /// partition search (reader + hex metadata, raw batch + `concat_batches` transient,
    /// `local_blocks` cap, windowed SA sub-batch transient + retained decoded SA blocks,
    /// doc-map decode, and locate scratch).
    fn io_reservation_bytes(
        file_size_bytes: u64,
        num_docs_hint: usize,
        with_batch_remapper: bool,
    ) -> usize {
        let scratch = Self::hot_scratch_bytes(num_docs_hint);
        let meta_and_docmap = Self::metadata_and_doc_map_bytes(file_size_bytes, num_docs_hint);
        // SA lookups are strictly windowed to FM_MAX_SA_BATCH_READ_ROWS (16 blocks):
        // 2x transient read/concat + 1x retained decoded map = 1.5 MiB.
        let sa_bound = FM_MAX_SA_BATCH_READ_ROWS * BLOCK_BYTES * 3;
        let base_res =
            if file_size_bytes > 0 && file_size_bytes <= FM_SMALL_PARTITION_MAX_FILE_BYTES {
                let file_bytes = file_size_bytes as usize;
                // Phase 1 (single-shot read_range): reader_meta + raw + concat <= 2 * file_bytes + overhead.
                let read_phase = FM_READER_METADATA_OVERHEAD_BYTES
                    .saturating_add(file_bytes.saturating_mul(2))
                    .saturating_add(scratch);
                // Phase 2 (search + chunked locate): metadata + decoded doc_map + local_blocks cap
                // (or raw wavelet_batch if > cap, which is <= file_bytes) + windowed SA + scratch.
                let locate_phase = meta_and_docmap
                    .saturating_add(FM_MAX_LOCAL_DECODED_BYTES)
                    .saturating_add(sa_bound)
                    .saturating_add(scratch);
                read_phase.max(locate_phase)
            } else {
                // Chunked path for large partitions (including 250k-row partitions with ~8 MiB hex
                // metadata): no full-partition wavelet_batch; max read batch is FM_MAX_BATCH_READ_ROWS
                // (2 MiB raw -> 4 MiB transient), plus local_blocks cap + metadata/doc_map + SA + scratch.
                let batch_transient = FM_MAX_BATCH_READ_ROWS * BLOCK_BYTES * 2;
                meta_and_docmap
                    .saturating_add(batch_transient)
                    .saturating_add(FM_MAX_LOCAL_DECODED_BYTES)
                    .saturating_add(sa_bound)
                    .saturating_add(scratch)
            };
        if with_batch_remapper {
            base_res
                .saturating_add(FM_BATCH_REMAP_SCRATCH_BYTES)
                .saturating_add(num_docs_hint.saturating_mul(size_of::<u64>()))
        } else {
            base_res
        }
    }

    fn prewarm_reservation_bytes(file_size_bytes: u64) -> usize {
        let chunk_bytes = fmindex_prewarm_chunk_rows() * BLOCK_BYTES;
        Self::metadata_and_doc_map_bytes(file_size_bytes, 0)
            .saturating_add(chunk_bytes.saturating_mul(2))
    }

    /// Conservative reservation for partition rewrite maintenance paths (`merge_segments`
    /// and `remap_with`).
    ///
    /// Covers two non-overlapping phases (because `remap_partition` drops the translator
    /// map and original address buffer before calling `write_partition_addresses`):
    /// - Translation phase (when `with_translator` is true): 2x reader schema metadata +
    ///   stored & translated `u64` arrays (<= 0.5x) + worst-case `Batch` `RowAddrTranslatorRef`
    ///   deduped vectors & `HashMap` (~2x) = 4.5x `file_size_bytes` + metadata overhead.
    /// - Write phase (`write_partition_addresses`): 2x reader schema metadata + `addresses`
    ///   (<= 0.25x) + hex-encoded `row_ids` (<= 0.5x) + cloned output metadata (<= 1.0x)
    ///   + 64-row streaming read/write buffers (4 MiB) <= 4x `file_size_bytes` + 4 MiB.
    fn rewrite_reservation_bytes(
        file_size_bytes: u64,
        with_translator: bool,
        with_batch_remapper: bool,
    ) -> usize {
        const REWRITE_STREAM_BUFFER_BYTES: usize = 64 * BLOCK_BYTES * 2; // 4 MiB
        let base = FM_READER_METADATA_OVERHEAD_BYTES.saturating_add(REWRITE_STREAM_BUFFER_BYTES);
        let batch_overhead = if with_batch_remapper {
            FM_BATCH_REMAP_SCRATCH_BYTES
        } else {
            0
        };
        if file_size_bytes == 0 {
            return base.saturating_add(batch_overhead);
        }
        let file_bytes = file_size_bytes as usize;
        let write_phase = file_bytes
            .saturating_mul(4)
            .saturating_add(REWRITE_STREAM_BUFFER_BYTES)
            .max(base);
        let phase_peak = if with_translator {
            let translate_phase = file_bytes
                .saturating_mul(4)
                .saturating_add(file_bytes / 2)
                .saturating_add(FM_READER_METADATA_OVERHEAD_BYTES)
                .max(base);
            write_phase.max(translate_phase)
        } else {
            write_phase
        };
        phase_peak.saturating_add(batch_overhead)
    }
}

fn fmindex_partition_path(partition_id: u64) -> String {
    format!("part_{partition_id}_fm.lance")
}

fn fmindex_partition_id_from_path(path: &str) -> Option<u64> {
    path.strip_prefix("part_")
        .and_then(|r| r.strip_suffix("_fm.lance"))
        .and_then(|s| s.parse::<u64>().ok())
}

fn fmindex_num_workers() -> usize {
    (*LANCE_FMINDEX_NUM_WORKERS).max(1)
}

fn fmindex_partition_rows() -> usize {
    (*LANCE_FMINDEX_PARTITION_ROWS).max(1)
}

fn fmindex_partition_bytes() -> usize {
    (*LANCE_FMINDEX_PARTITION_BYTES).max(1)
}

fn fmindex_write_queue_size() -> usize {
    (*LANCE_FMINDEX_WRITE_QUEUE_SIZE).max(1)
}

fn fmindex_resume_existing_partitions() -> bool {
    *LANCE_FMINDEX_RESUME_EXISTING_PARTITIONS
}

fn fmindex_prewarm_chunk_bytes() -> usize {
    (*LANCE_FMINDEX_PREWARM_CHUNK_BYTES).clamp(BLOCK_BYTES, FM_MAX_BATCH_READ_ROWS * BLOCK_BYTES)
}

fn fmindex_prewarm_chunk_rows() -> usize {
    (fmindex_prewarm_chunk_bytes() / BLOCK_BYTES).clamp(1, FM_MAX_BATCH_READ_ROWS)
}

fn fmindex_prewarm_chunk_concurrency() -> usize {
    (*LANCE_FMINDEX_PREWARM_CHUNK_CONCURRENCY).max(1)
}

// ── Bitvector with O(1) rank ─────────────────────────────────────────────────

const SUPERBLOCK_BITS: usize = 512;
const WORDS_PER_SUPERBLOCK: usize = SUPERBLOCK_BITS / 64;

#[derive(Debug, Clone)]
struct RankBitVec {
    words: Vec<u64>,
    superblocks: Vec<u32>,
    len: usize,
}

impl RankBitVec {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            superblocks: Vec::new(),
            len,
        }
    }

    #[inline]
    fn set(&mut self, pos: usize) {
        self.words[pos / 64] |= 1u64 << (pos % 64);
    }

    fn build_rank_index(&mut self) {
        let num_sb = self.words.len().div_ceil(WORDS_PER_SUPERBLOCK) + 1;
        self.superblocks = Vec::with_capacity(num_sb);
        let mut cum = 0u32;
        for (i, chunk) in self.words.chunks(WORDS_PER_SUPERBLOCK).enumerate() {
            self.superblocks.push(if i == 0 { 0 } else { cum });
            for &w in chunk {
                cum += w.count_ones();
            }
        }
        self.superblocks.push(cum);
    }

    /// Number of set bits before `pos`, including the end position of a full block.
    #[inline]
    fn rank1(&self, pos: usize) -> usize {
        let word = pos / 64;
        let superblock = word / WORDS_PER_SUPERBLOCK;
        let mut count = self.superblocks[superblock] as usize;
        for w in &self.words[superblock * WORDS_PER_SUPERBLOCK..word] {
            count += w.count_ones() as usize;
        }
        let bits = pos % 64;
        if bits > 0 {
            count += (self.words[word] & ((1u64 << bits) - 1)).count_ones() as usize;
        }
        count
    }

    #[inline]
    fn get_bit(&self, pos: usize) -> bool {
        (self.words[pos / 64] >> (pos % 64)) & 1 != 0
    }

    fn decode_words(raw: &[u8]) -> Self {
        let words: Vec<u64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        let mut block = Self {
            words,
            superblocks: Vec::new(),
            len: raw.len() * 8,
        };
        block.build_rank_index();
        block
    }

    fn deep_size(&self) -> usize {
        self.words.capacity() * size_of::<u64>() + self.superblocks.capacity() * size_of::<u32>()
    }
}

impl DeepSizeOf for RankBitVec {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.deep_size()
    }
}

impl CacheCodecImpl for RankBitVec {
    const TYPE_ID: &'static str = "lance.scalar.FMWaveletBlock";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        let out = writer.raw_writer();
        out.write_all(&(self.len as u64).to_le_bytes())?;
        out.write_all(&(self.words.len() as u32).to_le_bytes())?;
        for &w in &self.words {
            out.write_all(&w.to_le_bytes())?;
        }
        Ok(())
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let body = reader.body();
        let mut cur = body.as_ref();
        let len = read_u64_le(&mut cur)? as usize;
        let word_count = read_u32_le(&mut cur)? as usize;
        let byte_len = word_count
            .checked_mul(size_of::<u64>())
            .ok_or_else(|| Error::internal("FM wavelet block word count overflow".to_string()))?;
        if cur.len() < byte_len {
            return Err(Error::internal(
                "truncated FM wavelet block cache entry".to_string(),
            ));
        }
        let mut words = Vec::with_capacity(word_count);
        for chunk in cur[..byte_len].as_chunks::<8>().0 {
            words.push(u64::from_le_bytes(*chunk));
        }
        let mut block = Self {
            words,
            superblocks: Vec::new(),
            len,
        };
        block.build_rank_index();
        Ok(block)
    }
}

fn read_u8_le(cur: &mut &[u8]) -> Result<u8> {
    let (&b, rest) = cur
        .split_first()
        .ok_or_else(|| Error::internal("truncated FM cache entry (u8)".to_string()))?;
    *cur = rest;
    Ok(b)
}

fn read_u32_le(cur: &mut &[u8]) -> Result<u32> {
    if cur.len() < 4 {
        return Err(Error::internal(
            "truncated FM cache entry (u32)".to_string(),
        ));
    }
    let (head, rest) = cur.split_at(4);
    *cur = rest;
    Ok(u32::from_le_bytes(head.try_into().unwrap()))
}

fn read_u64_le(cur: &mut &[u8]) -> Result<u64> {
    if cur.len() < 8 {
        return Err(Error::internal(
            "truncated FM cache entry (u64)".to_string(),
        ));
    }
    let (head, rest) = cur.split_at(8);
    *cur = rest;
    Ok(u64::from_le_bytes(head.try_into().unwrap()))
}

fn read_bytes_slice<'a>(cur: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    if cur.len() < len {
        return Err(Error::internal(
            "truncated FM cache entry (bytes)".to_string(),
        ));
    }
    let (head, rest) = cur.split_at(len);
    *cur = rest;
    Ok(head)
}

// ── Huffman-shaped Wavelet Tree ──────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
struct HuffmanCode {
    bits: u32,
    length: u8,
    node_path: Vec<usize>,
}

#[derive(Debug, Clone)]
enum WaveletChild {
    Node(usize),
    Leaf(u8),
}

#[derive(Debug, Clone)]
struct HuffmanWaveletTree {
    nodes: Vec<RankBitVec>,
    codes: [HuffmanCode; 256],
    children: Vec<(WaveletChild, WaveletChild)>,
    len: usize,
}

#[derive(Debug)]
enum HuffNode {
    Leaf(u8),
    Internal { left: Box<Self>, right: Box<Self> },
}

impl PartialEq for HuffNode {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for HuffNode {}
impl PartialOrd for HuffNode {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HuffNode {
    fn cmp(&self, _: &Self) -> std::cmp::Ordering {
        std::cmp::Ordering::Equal
    }
}

impl HuffNode {
    fn depth(&self) -> u32 {
        match self {
            Self::Leaf(_) => 0,
            Self::Internal { left, right } => 1 + left.depth().max(right.depth()),
        }
    }

    fn build(freq: &[u64; 256]) -> Box<Self> {
        let mut heap: BinaryHeap<(Reverse<u64>, Reverse<usize>, Box<Self>)> = BinaryHeap::new();
        let mut tie = 0;
        for (v, &f) in freq.iter().enumerate() {
            if f > 0 {
                heap.push((Reverse(f), Reverse(tie), Box::new(Self::Leaf(v as u8))));
                tie += 1;
            }
        }
        if heap.len() == 1 {
            let (f, _, node) = heap.pop().unwrap();
            heap.push((Reverse(0), Reverse(tie), Box::new(Self::Leaf(255))));
            tie += 1;
            heap.push((f, Reverse(tie), node));
            tie += 1;
        }
        while heap.len() > 1 {
            let (Reverse(f1), _, l) = heap.pop().unwrap();
            let (Reverse(f2), _, r) = heap.pop().unwrap();
            heap.push((
                Reverse(f1 + f2),
                Reverse(tie),
                Box::new(Self::Internal { left: l, right: r }),
            ));
            tie += 1;
        }
        heap.pop().unwrap().2
    }
}

impl HuffmanWaveletTree {
    fn build_codes(
        mut freq: [u64; 256],
    ) -> ([HuffmanCode; 256], Vec<(WaveletChild, WaveletChild)>) {
        let mut root = HuffNode::build(&freq);
        // Both partition metadata and cached headers store each code in a u32.
        // Rounding up preserves every symbol and converges to equal weights,
        // which need at most eight bits for the byte alphabet.
        while root.depth() > u32::BITS {
            freq = freq.map(|weight| weight.div_ceil(2));
            root = HuffNode::build(&freq);
        }

        let mut codes: [HuffmanCode; 256] = std::array::from_fn(|_| HuffmanCode::default());
        let mut node_count = 0;
        let mut children_map: Vec<(WaveletChild, WaveletChild)> = Vec::new();

        fn assign(
            node: &HuffNode,
            bits: u32,
            len: u8,
            path: &mut Vec<usize>,
            nid: &mut usize,
            codes: &mut [HuffmanCode; 256],
            cm: &mut Vec<(WaveletChild, WaveletChild)>,
        ) -> WaveletChild {
            match node {
                HuffNode::Leaf(b) => {
                    codes[*b as usize] = HuffmanCode {
                        bits,
                        length: len,
                        node_path: path.clone(),
                    };
                    WaveletChild::Leaf(*b)
                }
                HuffNode::Internal { left, right } => {
                    let my = *nid;
                    *nid += 1;
                    path.push(my);
                    cm.push((WaveletChild::Leaf(0), WaveletChild::Leaf(0)));
                    let lc = assign(left, bits << 1, len + 1, path, nid, codes, cm);
                    let rc = assign(right, (bits << 1) | 1, len + 1, path, nid, codes, cm);
                    cm[my] = (lc, rc);
                    path.pop();
                    WaveletChild::Node(my)
                }
            }
        }
        assign(
            &root,
            0,
            0,
            &mut Vec::new(),
            &mut node_count,
            &mut codes,
            &mut children_map,
        );

        (codes, children_map)
    }

    fn build(data: &[u8]) -> Self {
        let n = data.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                codes: std::array::from_fn(|_| HuffmanCode::default()),
                children: Vec::new(),
                len: 0,
            };
        }

        let mut freq = [0u64; 256];
        for &b in data {
            freq[b as usize] += 1;
        }
        let (codes, children_map) = Self::build_codes(freq);
        let node_count = children_map.len();
        let mut node_sizes = vec![0usize; node_count];
        for &b in data {
            for &nid in &codes[b as usize].node_path {
                node_sizes[nid] += 1;
            }
        }
        let mut nodes: Vec<RankBitVec> = node_sizes.iter().map(|&sz| RankBitVec::new(sz)).collect();
        let mut cursors = vec![0usize; node_count];
        for &b in data {
            let code = &codes[b as usize];
            for (level, &nid) in code.node_path.iter().enumerate() {
                if (code.bits >> (code.length - 1 - level as u8)) & 1 == 1 {
                    nodes[nid].set(cursors[nid]);
                }
                cursors[nid] += 1;
            }
        }
        for n in &mut nodes {
            n.build_rank_index();
        }
        Self {
            nodes,
            codes,
            children: children_map,
            len: n,
        }
    }

    fn deep_size(&self) -> usize {
        self.nodes.iter().map(|n| n.deep_size()).sum::<usize>()
            + self
                .codes
                .iter()
                .map(|c| c.node_path.len() * 8)
                .sum::<usize>()
            + self.children.len() * 24
    }
}

// ── Suffix Array ─────────────────────────────────────────────────────────────

fn build_suffix_array(text: &[u8]) -> Vec<usize> {
    let n = text.len();
    if n == 0 {
        return Vec::new();
    }
    if n > i32::MAX as usize {
        let mut sa = vec![0i64; n];
        assert_eq!(libsais_rs::libsais64(text, &mut sa, 0, None), 0);
        sa.iter().map(|&x| x as usize).collect()
    } else {
        let mut sa = vec![0i32; n];
        assert_eq!(libsais_rs::libsais(text, &mut sa, 0, None), 0);
        sa.iter().map(|&x| x as usize).collect()
    }
}

// ── Cacheable FM-Index State & Granular Partition Entries ────────────────────

const BLOCK_BITS: usize = BLOCK_WORDS * 64;

/// Compact byte-offset array for SA samples and `doc_start_positions`.
/// Stores `u32` (half the RAM) whenever `bwt_len <= u32::MAX`, falling back
/// to `u64` for partitions exceeding 4 GiB of text.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PartitionOffsets {
    U32(Box<[u32]>),
    U64(Box<[u64]>),
}

impl PartitionOffsets {
    fn from_u64_iter(bwt_len: usize, iter: impl ExactSizeIterator<Item = u64>) -> Self {
        if bwt_len <= u32::MAX as usize {
            Self::U32(
                iter.map(|v| v as u32)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            Self::U64(iter.collect::<Vec<_>>().into_boxed_slice())
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<usize> {
        match self {
            Self::U32(v) => v.get(idx).map(|&x| x as usize),
            Self::U64(v) => v.get(idx).map(|&x| x as usize),
        }
    }

    #[inline]
    fn binary_search(&self, target: usize) -> std::result::Result<usize, usize> {
        match self {
            Self::U32(v) => match u32::try_from(target) {
                Ok(t) => v.binary_search(&t),
                Err(_) => Err(v.len()),
            },
            Self::U64(v) => v.binary_search(&(target as u64)),
        }
    }

    fn deep_size(&self) -> usize {
        match self {
            Self::U32(v) => v.len() * size_of::<u32>(),
            Self::U64(v) => v.len() * size_of::<u64>(),
        }
    }

    fn serialize_into(&self, out: &mut dyn Write) -> Result<()> {
        match self {
            Self::U32(v) => {
                out.write_all(&[0u8])?;
                out.write_all(&(v.len() as u32).to_le_bytes())?;
                for &x in v.iter() {
                    out.write_all(&x.to_le_bytes())?;
                }
            }
            Self::U64(v) => {
                out.write_all(&[1u8])?;
                out.write_all(&(v.len() as u32).to_le_bytes())?;
                for &x in v.iter() {
                    out.write_all(&x.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    fn deserialize_from(cur: &mut &[u8]) -> Result<Self> {
        let tag = read_u8_le(cur)?;
        let len = read_u32_le(cur)? as usize;
        match tag {
            0 => {
                let bytes = read_bytes_slice(
                    cur,
                    len.checked_mul(4)
                        .ok_or_else(|| Error::internal("FM offsets len overflow".to_string()))?,
                )?;
                let vals: Vec<u32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                Ok(Self::U32(vals.into_boxed_slice()))
            }
            1 => {
                let bytes = read_bytes_slice(
                    cur,
                    len.checked_mul(8)
                        .ok_or_else(|| Error::internal("FM offsets len overflow".to_string()))?,
                )?;
                let vals: Vec<u64> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c))
                    .collect();
                Ok(Self::U64(vals.into_boxed_slice()))
            }
            _ => Err(Error::internal(format!(
                "invalid FM PartitionOffsets tag: {tag}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FMIndexPartitionMeta {
    id: u64,
    path: String,
    size_bytes: u64,
}

impl FMIndexPartitionMeta {
    fn deep_size(&self) -> usize {
        size_of::<Self>() + self.path.capacity()
    }
}

/// Store-independent cached partition manifest for an FM-Index segment.
#[derive(Debug, Clone)]
struct FMIndexState {
    partitions: Arc<[FMIndexPartitionMeta]>,
}

impl DeepSizeOf for FMIndexState {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.partitions
            .iter()
            .map(FMIndexPartitionMeta::deep_size)
            .sum()
    }
}

impl CacheCodecImpl for FMIndexState {
    const TYPE_ID: &'static str = "lance.scalar.FMIndexState";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        let out = writer.raw_writer();
        out.write_all(&(self.partitions.len() as u32).to_le_bytes())?;
        for p in self.partitions.iter() {
            out.write_all(&p.id.to_le_bytes())?;
            out.write_all(&p.size_bytes.to_le_bytes())?;
            let path_bytes = p.path.as_bytes();
            out.write_all(&(path_bytes.len() as u32).to_le_bytes())?;
            out.write_all(path_bytes)?;
        }
        Ok(())
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let body = reader.body();
        let mut cur = body.as_ref();
        let count = read_u32_le(&mut cur)? as usize;
        let mut partitions = Vec::with_capacity(count.min(cur.len() / 20));
        for _ in 0..count {
            let id = read_u64_le(&mut cur)?;
            let size_bytes = read_u64_le(&mut cur)?;
            let path_len = read_u32_le(&mut cur)? as usize;
            let path_bytes = read_bytes_slice(&mut cur, path_len)?;
            let path = std::str::from_utf8(path_bytes)
                .map_err(|e| Error::internal(format!("invalid UTF-8 in FMIndexState path: {e}")))?
                .to_string();
            partitions.push(FMIndexPartitionMeta {
                id,
                path,
                size_bytes,
            });
        }
        Ok(Self {
            partitions: Arc::from(partitions),
        })
    }
}

impl FMIndexState {
    fn from_index(index: &dyn ScalarIndex) -> Result<Self> {
        let fm = index
            .as_any()
            .downcast_ref::<FMIndexScalarIndex>()
            .ok_or_else(|| Error::internal("expected FMIndexScalarIndex".to_string()))?;
        Ok(Self {
            partitions: Arc::clone(&fm.partitions),
        })
    }

    fn reconstruct(
        &self,
        store: Arc<dyn IndexStore>,
        fri: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Arc<dyn ScalarIndex> {
        let io_parallelism = store.io_parallelism().max(1);
        let total_index_size_bytes: u64 = self.partitions.iter().map(|p| p.size_bytes).sum();
        Arc::new(FMIndexScalarIndex {
            store,
            partitions: Arc::clone(&self.partitions),
            total_index_size_bytes,
            fri: fri.map(FmRemapper::Legacy),
            io_parallelism,
            index_cache: WeakLanceCache::from(cache),
            budget: Arc::clone(&GLOBAL_FM_BUDGET),
            cached_totals: OnceLock::new(),
        })
    }
}

struct FMIndexStateKey;

impl CacheKey for FMIndexStateKey {
    type ValueType = FMIndexState;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("state")
    }

    fn type_name() -> &'static str {
        "FMIndexState"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<FMIndexState>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.fmindex-state-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }
}

/// Lightweight per-partition header decoded from Lance schema metadata (~14 KiB).
/// Intentionally excludes `row_ids`, `doc_start_positions`, `sa_samples`, and any `IndexReader`.
#[derive(Debug, Clone)]
struct FMPartitionHeader {
    num_bwt_nodes: usize,
    bwt_len: usize,
    num_docs: usize,
    total_wavelet_rows: usize,
    num_sa_blocks: usize,
    sa_samples_len: usize,
    c_table: Vec<usize>,
    huffman_codes: [HuffmanCode; 256],
    children: Vec<(WaveletChild, WaveletChild)>,
}

impl FMPartitionHeader {
    fn from_metadata(md: &HashMap<String, String>) -> Result<Self> {
        let row_addrs = md
            .get("row_ids")
            .ok_or_else(|| Error::invalid_input("FMIndex partition is missing row_ids"))?;
        let num_docs = row_addrs.len() / (2 * size_of::<u64>());
        let num_bwt_nodes = partition_metadata_usize(md, "num_bwt_nodes")?;
        let bwt_len = partition_metadata_usize(md, "bwt_len")?;
        let num_sa_blocks = partition_metadata_usize(md, "num_sa_blocks")?;
        let sa_samples_len = partition_metadata_usize(md, "sa_samples_len")?;
        let total_wavelet_rows = partition_metadata_usize(md, "total_wavelet_rows")?;

        let c_table = FMIndex::deserialize_c_table(&hex_decode(
            md.get("c_table")
                .ok_or_else(|| Error::invalid_input("missing c_table"))?,
        )?);
        if c_table.len() < 257 {
            return Err(Error::invalid_input(format!(
                "invalid FMIndex c_table length {}, expected at least 257",
                c_table.len()
            )));
        }
        let huffman_codes = FMIndex::huffman_codes_from_metadata(md)?;
        let children = FMIndex::deserialize_tree_topology(&hex_decode(
            md.get("tree_topology")
                .ok_or_else(|| Error::invalid_input("missing tree_topology"))?,
        )?);

        Ok(Self {
            num_bwt_nodes,
            bwt_len,
            num_docs,
            total_wavelet_rows,
            num_sa_blocks,
            sa_samples_len,
            c_table,
            huffman_codes,
            children,
        })
    }

    /// Returns `true` if every byte in `pattern` exists in this partition.
    #[inline]
    fn contains_all_pattern_bytes(&self, pattern: &[u8]) -> bool {
        pattern.iter().all(|&b| {
            let idx = b as usize;
            self.c_table[idx + 1] > self.c_table[idx] && self.huffman_codes[idx].length > 0
        })
    }
}

impl DeepSizeOf for FMPartitionHeader {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.c_table.capacity() * size_of::<usize>()
            + self
                .huffman_codes
                .iter()
                .map(|c| c.node_path.capacity() * size_of::<usize>())
                .sum::<usize>()
            + self.children.capacity() * size_of::<(WaveletChild, WaveletChild)>()
    }
}

impl CacheCodecImpl for FMPartitionHeader {
    const TYPE_ID: &'static str = "lance.scalar.FMPartitionHeader";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        let out = writer.raw_writer();
        out.write_all(&(self.num_bwt_nodes as u64).to_le_bytes())?;
        out.write_all(&(self.bwt_len as u64).to_le_bytes())?;
        out.write_all(&(self.num_docs as u64).to_le_bytes())?;
        out.write_all(&(self.total_wavelet_rows as u64).to_le_bytes())?;
        out.write_all(&(self.num_sa_blocks as u64).to_le_bytes())?;
        out.write_all(&(self.sa_samples_len as u64).to_le_bytes())?;

        out.write_all(&(self.c_table.len() as u32).to_le_bytes())?;
        for &v in &self.c_table {
            out.write_all(&(v as u64).to_le_bytes())?;
        }
        for code in &self.huffman_codes {
            out.write_all(&code.bits.to_le_bytes())?;
            out.write_all(&[code.length])?;
            out.write_all(&(code.node_path.len() as u16).to_le_bytes())?;
            for &nid in &code.node_path {
                out.write_all(&(nid as u32).to_le_bytes())?;
            }
        }
        out.write_all(&(self.children.len() as u32).to_le_bytes())?;
        for (left, right) in &self.children {
            for child in [left, right] {
                match child {
                    WaveletChild::Node(id) => {
                        out.write_all(&[0u8])?;
                        out.write_all(&(*id as u32).to_le_bytes())?;
                    }
                    WaveletChild::Leaf(b) => {
                        out.write_all(&[1u8])?;
                        out.write_all(&(*b as u32).to_le_bytes())?;
                    }
                }
            }
        }
        Ok(())
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let body = reader.body();
        let mut cur = body.as_ref();
        let num_bwt_nodes = read_u64_le(&mut cur)? as usize;
        let bwt_len = read_u64_le(&mut cur)? as usize;
        let num_docs = read_u64_le(&mut cur)? as usize;
        let total_wavelet_rows = read_u64_le(&mut cur)? as usize;
        let num_sa_blocks = read_u64_le(&mut cur)? as usize;
        let sa_samples_len = read_u64_le(&mut cur)? as usize;

        let c_len = read_u32_le(&mut cur)? as usize;
        if c_len < 257 {
            return Err(Error::internal(
                "invalid cached FMPartitionHeader c_table length".to_string(),
            ));
        }
        let mut c_table = Vec::with_capacity(c_len);
        for _ in 0..c_len {
            c_table.push(read_u64_le(&mut cur)? as usize);
        }

        let huffman_codes = FMIndex::deserialize_huffman_codes(&mut cur)?;

        let child_count = read_u32_le(&mut cur)? as usize;
        let mut children = Vec::with_capacity(child_count);
        for _ in 0..child_count {
            let read_child = |cur: &mut &[u8]| -> Result<WaveletChild> {
                let tag = read_u8_le(cur)?;
                let val = read_u32_le(cur)?;
                match tag {
                    0 => Ok(WaveletChild::Node(val as usize)),
                    1 => Ok(WaveletChild::Leaf(val as u8)),
                    _ => Err(Error::internal(format!(
                        "invalid cached WaveletChild tag {tag}"
                    ))),
                }
            };
            let left = read_child(&mut cur)?;
            let right = read_child(&mut cur)?;
            children.push((left, right));
        }

        Ok(Self {
            num_bwt_nodes,
            bwt_len,
            num_docs,
            total_wavelet_rows,
            num_sa_blocks,
            sa_samples_len,
            c_table,
            huffman_codes,
            children,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct FMPartitionHeaderKey {
    partition_id: u64,
}

impl CacheKey for FMPartitionHeaderKey {
    type ValueType = FMPartitionHeader;

    fn key(&self) -> Cow<'_, str> {
        format!("part-{}-header", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "FMPartitionHeader"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<FMPartitionHeader>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.fmindex-partition-header-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id);
    }
}

/// Compact per-node wavelet block directory (~5 KiB per 10K-row partition).
#[derive(Debug, Clone)]
struct FMPartitionDirectory {
    node_offsets: Box<[usize]>,
    node_block_counts: Box<[usize]>,
    node_bit_lens: Box<[usize]>,
    /// Cumulative prefix rank at the start of each wavelet block row, indexed by
    /// `node_offsets[nid] + block_idx`.
    prefix_ranks: Box<[u64]>,
}

impl FMPartitionDirectory {
    fn from_batch(meta: &RecordBatch, num_bwt_nodes: usize) -> Result<Self> {
        let nid_col = meta
            .column_by_name("node_id")
            .ok_or_else(|| Error::invalid_input("FMIndex batch missing node_id column"))?
            .as_any()
            .downcast_ref::<arrow_array::UInt32Array>()
            .ok_or_else(|| Error::invalid_input("expected UInt32 node_id column"))?;
        let pr_col = meta
            .column_by_name("prefix_rank")
            .ok_or_else(|| Error::invalid_input("FMIndex batch missing prefix_rank column"))?
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| Error::invalid_input("expected UInt64 prefix_rank column"))?;
        let bl_col = meta
            .column_by_name("bit_len")
            .ok_or_else(|| Error::invalid_input("FMIndex batch missing bit_len column"))?
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .ok_or_else(|| Error::invalid_input("expected UInt64 bit_len column"))?;

        let mut node_offsets = vec![0usize; num_bwt_nodes];
        let mut node_block_counts = vec![0usize; num_bwt_nodes];
        let mut node_bit_lens = vec![0usize; num_bwt_nodes];
        let mut prefix_ranks = vec![0u64; meta.num_rows()];

        for (row, prefix_rank) in prefix_ranks.iter_mut().enumerate().take(meta.num_rows()) {
            let nid = nid_col.value(row) as usize;
            if nid >= num_bwt_nodes {
                continue;
            }
            if node_block_counts[nid] == 0 {
                node_offsets[nid] = row;
            } else if row != node_offsets[nid] + node_block_counts[nid] {
                return Err(Error::index(format!(
                    "FM-Index wavelet node {nid} rows are not contiguous at row {row}"
                )));
            }
            node_block_counts[nid] += 1;
            node_bit_lens[nid] = bl_col.value(row) as usize;
            *prefix_rank = pr_col.value(row);
        }

        Ok(Self {
            node_offsets: node_offsets.into_boxed_slice(),
            node_block_counts: node_block_counts.into_boxed_slice(),
            node_bit_lens: node_bit_lens.into_boxed_slice(),
            prefix_ranks: prefix_ranks.into_boxed_slice(),
        })
    }

    #[inline]
    fn row_for_rank(&self, node_idx: usize, pos: usize) -> Result<Option<usize>> {
        let len = self.node_bit_lens[node_idx];
        if pos > len {
            return Err(Error::invalid_input(format!(
                "FM-Index rank position {pos} exceeds bitvector length {len}"
            )));
        }
        if pos == 0 {
            return Ok(None);
        }
        let num_blocks = self.node_block_counts[node_idx];
        let offset = self.node_offsets[node_idx];
        if pos == len && pos.is_multiple_of(BLOCK_BITS) {
            return Ok(num_blocks.checked_sub(1).map(|last| offset + last));
        }
        if pos.is_multiple_of(BLOCK_BITS) {
            return Ok(None);
        }
        let bi = pos / BLOCK_BITS;
        if bi >= num_blocks {
            return Err(Error::index(format!(
                "FM-Index block {bi} is out of range for {num_blocks} blocks"
            )));
        }
        Ok(Some(offset + bi))
    }

    #[inline]
    fn row_for_access(&self, node_idx: usize, pos: usize) -> Result<usize> {
        let bi = pos / BLOCK_BITS;
        let num_blocks = self.node_block_counts[node_idx];
        if bi >= num_blocks {
            return Err(Error::index(format!(
                "FM-Index block {bi} is out of range for {num_blocks} blocks"
            )));
        }
        Ok(self.node_offsets[node_idx] + bi)
    }

    #[inline]
    fn rank1_with_block(
        &self,
        node_idx: usize,
        pos: usize,
        block: Option<&RankBitVec>,
    ) -> Result<usize> {
        if pos == 0 {
            return Ok(0);
        }
        let offset = self.node_offsets[node_idx];
        let num_blocks = self.node_block_counts[node_idx];
        let bi = pos / BLOCK_BITS;
        let local = pos % BLOCK_BITS;
        if local == 0 {
            if bi < num_blocks {
                return Ok(self.prefix_ranks[offset + bi] as usize);
            }
            // The end of an exactly full final block has no next prefix entry.
            let prev = block.ok_or_else(|| {
                Error::internal("missing terminal FM-Index block for rank1".to_string())
            })?;
            return Ok(self.prefix_ranks[offset + bi - 1] as usize + prev.rank1(BLOCK_BITS));
        }
        let blk =
            block.ok_or_else(|| Error::internal("missing FM-Index block for rank1".to_string()))?;
        Ok(self.prefix_ranks[offset + bi] as usize + blk.rank1(local))
    }
}

impl DeepSizeOf for FMPartitionDirectory {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        (self.node_offsets.len() + self.node_block_counts.len() + self.node_bit_lens.len())
            * size_of::<usize>()
            + self.prefix_ranks.len() * size_of::<u64>()
    }
}

impl CacheCodecImpl for FMPartitionDirectory {
    const TYPE_ID: &'static str = "lance.scalar.FMPartitionDirectory";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        let out = writer.raw_writer();
        out.write_all(&(self.node_offsets.len() as u32).to_le_bytes())?;
        for &v in self.node_offsets.iter() {
            out.write_all(&(v as u64).to_le_bytes())?;
        }
        for &v in self.node_block_counts.iter() {
            out.write_all(&(v as u64).to_le_bytes())?;
        }
        for &v in self.node_bit_lens.iter() {
            out.write_all(&(v as u64).to_le_bytes())?;
        }
        out.write_all(&(self.prefix_ranks.len() as u32).to_le_bytes())?;
        for &v in self.prefix_ranks.iter() {
            out.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let body = reader.body();
        let mut cur = body.as_ref();
        let num_nodes = read_u32_le(&mut cur)? as usize;
        let mut node_offsets = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            node_offsets.push(read_u64_le(&mut cur)? as usize);
        }
        let mut node_block_counts = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            node_block_counts.push(read_u64_le(&mut cur)? as usize);
        }
        let mut node_bit_lens = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            node_bit_lens.push(read_u64_le(&mut cur)? as usize);
        }
        let num_ranks = read_u32_le(&mut cur)? as usize;
        let mut prefix_ranks = Vec::with_capacity(num_ranks);
        for _ in 0..num_ranks {
            prefix_ranks.push(read_u64_le(&mut cur)?);
        }
        Ok(Self {
            node_offsets: node_offsets.into_boxed_slice(),
            node_block_counts: node_block_counts.into_boxed_slice(),
            node_bit_lens: node_bit_lens.into_boxed_slice(),
            prefix_ranks: prefix_ranks.into_boxed_slice(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct FMPartitionDirectoryKey {
    partition_id: u64,
}

impl CacheKey for FMPartitionDirectoryKey {
    type ValueType = FMPartitionDirectory;

    fn key(&self) -> Cow<'_, str> {
        format!("part-{}-dir", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "FMPartitionDirectory"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<FMPartitionDirectory>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.fmindex-partition-dir-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id);
    }
}

#[derive(Debug, Clone, Copy)]
struct FMWaveletBlockKey {
    partition_id: u64,
    row: u32,
}

impl CacheKey for FMWaveletBlockKey {
    type ValueType = RankBitVec;

    fn key(&self) -> Cow<'_, str> {
        format!("part-{}-wb-{}", self.partition_id, self.row).into()
    }

    fn type_name() -> &'static str {
        "FMWaveletBlock"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<RankBitVec>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.fmindex-wavelet-block-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id);
        builder.write_u32(self.row);
    }
}

/// One packed SA sample block (up to `BLOCK_WORDS = 4096` entries; `<= 16 KiB` as `u32`).
#[derive(Debug, Clone)]
struct FMSaBlock {
    offsets: PartitionOffsets,
}

impl FMSaBlock {
    fn decode(raw: &[u8], bwt_len: usize) -> Self {
        let chunks = raw.as_chunks::<8>().0;
        let offsets =
            PartitionOffsets::from_u64_iter(bwt_len, chunks.iter().map(|c| u64::from_le_bytes(*c)));
        Self { offsets }
    }
}

impl DeepSizeOf for FMSaBlock {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.offsets.deep_size()
    }
}

impl CacheCodecImpl for FMSaBlock {
    const TYPE_ID: &'static str = "lance.scalar.FMSaBlock";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        self.offsets.serialize_into(writer.raw_writer())
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let body = reader.body();
        let mut cur = body.as_ref();
        Ok(Self {
            offsets: PartitionOffsets::deserialize_from(&mut cur)?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct FMSaBlockKey {
    partition_id: u64,
    block_idx: u32,
}

impl CacheKey for FMSaBlockKey {
    type ValueType = FMSaBlock;

    fn key(&self) -> Cow<'_, str> {
        format!("part-{}-sa-{}", self.partition_id, self.block_idx).into()
    }

    fn type_name() -> &'static str {
        "FMSaBlock"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<FMSaBlock>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.fmindex-sa-block-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id);
        builder.write_u32(self.block_idx);
    }
}

/// Raw (unremapped) document row addresses and start offsets for one partition.
/// `RowIdRemapper` (`fri`) is applied at locate time so cached entries remain immutable
/// and immune to remapper transitions.
#[derive(Debug, Clone)]
struct FMPartitionDocMap {
    raw_row_ids: Box<[u64]>,
    doc_start_positions: PartitionOffsets,
}

#[inline]
fn decode_hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(Error::invalid_input(format!("invalid hex byte: {b:#x}"))),
    }
}

#[inline]
fn decode_hex_u64_le_chunk(chunk: &[u8; 16]) -> Result<u64> {
    let mut bytes = [0u8; 8];
    for i in 0..8 {
        let hi = decode_hex_nibble(chunk[i * 2])?;
        let lo = decode_hex_nibble(chunk[i * 2 + 1])?;
        bytes[i] = (hi << 4) | lo;
    }
    Ok(u64::from_le_bytes(bytes))
}

/// Decodes little-endian `u64` values directly from a hex string without allocating
/// an intermediate `Vec<u8>` buffer.
fn decode_hex_u64_box(s: &str, truncated_err: &str) -> Result<Box<[u64]>> {
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::invalid_input("invalid hex length"));
    }
    if !bytes.len().is_multiple_of(16) {
        return Err(Error::invalid_input(truncated_err));
    }
    let (chunks, _) = bytes.as_chunks::<16>();
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        out.push(decode_hex_u64_le_chunk(chunk)?);
    }
    Ok(out.into_boxed_slice())
}

/// Decodes little-endian `u64` offsets directly from a hex string into `PartitionOffsets`
/// (`U32` or `U64`) without allocating an intermediate `Vec<u8>` buffer.
fn decode_hex_partition_offsets(s: &str, bwt_len: usize) -> Result<PartitionOffsets> {
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::invalid_input("invalid hex length"));
    }
    let (chunks, remainder) = bytes.as_chunks::<16>();
    for pair in remainder.as_chunks::<2>().0 {
        let _ = decode_hex_nibble(pair[0])?;
        let _ = decode_hex_nibble(pair[1])?;
    }
    if bwt_len <= u32::MAX as usize {
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            out.push(decode_hex_u64_le_chunk(chunk)? as u32);
        }
        Ok(PartitionOffsets::U32(out.into_boxed_slice()))
    } else {
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            out.push(decode_hex_u64_le_chunk(chunk)?);
        }
        Ok(PartitionOffsets::U64(out.into_boxed_slice()))
    }
}

impl FMPartitionDocMap {
    fn from_metadata(md: &HashMap<String, String>, bwt_len: usize) -> Result<Self> {
        let row_ids_hex = md
            .get("row_ids")
            .ok_or_else(|| Error::invalid_input("FMIndex partition is missing row_ids"))?;
        let raw_row_ids = decode_hex_u64_box(
            row_ids_hex,
            "FMIndex partition contains a truncated row address",
        )?;

        let doc_starts_hex = md
            .get("doc_start_positions")
            .ok_or_else(|| Error::invalid_input("missing doc_start_positions"))?;
        let doc_start_positions = decode_hex_partition_offsets(doc_starts_hex, bwt_len)?;

        Ok(Self {
            raw_row_ids,
            doc_start_positions,
        })
    }

    #[inline]
    fn doc_for_position(&self, text_pos: usize) -> usize {
        match self.doc_start_positions.binary_search(text_pos) {
            Ok(idx) => idx,
            Err(idx) => idx.saturating_sub(1),
        }
    }
}

impl DeepSizeOf for FMPartitionDocMap {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.raw_row_ids.len() * size_of::<u64>() + self.doc_start_positions.deep_size()
    }
}

impl CacheCodecImpl for FMPartitionDocMap {
    const TYPE_ID: &'static str = "lance.scalar.FMPartitionDocMap";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        let out = writer.raw_writer();
        out.write_all(&(self.raw_row_ids.len() as u32).to_le_bytes())?;
        for &id in self.raw_row_ids.iter() {
            out.write_all(&id.to_le_bytes())?;
        }
        self.doc_start_positions.serialize_into(out)
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        let body = reader.body();
        let mut cur = body.as_ref();
        let count = read_u32_le(&mut cur)? as usize;
        let bytes = read_bytes_slice(
            &mut cur,
            count
                .checked_mul(8)
                .ok_or_else(|| Error::internal("FM doc map row_ids overflow".to_string()))?,
        )?;
        let raw_row_ids: Box<[u64]> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let doc_start_positions = PartitionOffsets::deserialize_from(&mut cur)?;
        Ok(Self {
            raw_row_ids,
            doc_start_positions,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct FMPartitionDocMapKey {
    partition_id: u64,
}

impl CacheKey for FMPartitionDocMapKey {
    type ValueType = FMPartitionDocMap;

    fn key(&self) -> Cow<'_, str> {
        format!("part-{}-docmap", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "FMPartitionDocMap"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<FMPartitionDocMap>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.fmindex-doc-map-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id);
    }
}

// ── FM-Index (in-memory, build-time) ─────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct FMIndex {
    wavelet: HuffmanWaveletTree,
    row_ids: Vec<u64>,
    /// Sampled SA: sa_samples[i] = SA[i * SA_SAMPLE_RATE]. Size: N/D × 8 bytes.
    sa_samples: Vec<u64>,
    /// Starting byte offset of each document in the concatenated text.
    doc_start_positions: Vec<u64>,
    c_table: Vec<usize>,
    alphabet_size: usize,
}

impl DeepSizeOf for FMIndex {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.wavelet.deep_size()
            + self.row_ids.len() * 8
            + self.sa_samples.len() * 8
            + self.doc_start_positions.len() * 8
            + self.c_table.len() * std::mem::size_of::<usize>()
    }
}

impl FMIndex {
    fn build(texts: &[(u64, &[u8])]) -> Result<Self> {
        if texts.is_empty() {
            return Ok(Self {
                wavelet: HuffmanWaveletTree {
                    nodes: Vec::new(),
                    codes: std::array::from_fn(|_| HuffmanCode::default()),
                    children: Vec::new(),
                    len: 0,
                },
                row_ids: Vec::new(),
                sa_samples: Vec::new(),
                doc_start_positions: Vec::new(),
                c_table: vec![0; 257],
                alphabet_size: 256,
            });
        }

        let mut concat = Vec::new();
        let mut doc_row_ids = Vec::new();
        let mut doc_starts: Vec<u64> = Vec::new();
        for (row_id, text) in texts {
            doc_starts.push(concat.len() as u64);
            doc_row_ids.push(*row_id);
            concat.extend_from_slice(text);
            concat.push(SENTINEL_BYTE); // \xFF separator between documents
        }
        // Append unique terminator \x00 so SA-IS produces a proper suffix array
        // with a single-cycle LF-mapping permutation.
        concat.push(0x00);
        let n = concat.len();
        let sa = build_suffix_array(&concat);

        let bwt: Vec<u8> = sa
            .iter()
            .map(|&pos| {
                if pos == 0 {
                    concat[n - 1]
                } else {
                    concat[pos - 1]
                }
            })
            .collect();

        let mut counts = vec![0usize; 257];
        for &b in &concat {
            counts[b as usize + 1] += 1;
        }
        for i in 1..257 {
            counts[i] += counts[i - 1];
        }

        // Sampled SA: store every D-th entry
        let sa_samples: Vec<u64> = sa
            .iter()
            .step_by(SA_SAMPLE_RATE)
            .map(|&pos| pos as u64)
            .collect();

        let wavelet = HuffmanWaveletTree::build(&bwt);

        Ok(Self {
            wavelet,
            row_ids: doc_row_ids,
            sa_samples,
            doc_start_positions: doc_starts,
            c_table: counts,
            alphabet_size: 256,
        })
    }

    fn serialize_huffman_codes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        for code in &self.wavelet.codes {
            buf.extend_from_slice(&code.bits.to_le_bytes());
            buf.push(code.length);
            buf.extend_from_slice(&(code.node_path.len() as u16).to_le_bytes());
            for &nid in &code.node_path {
                buf.extend_from_slice(&(nid as u32).to_le_bytes());
            }
        }
        buf
    }

    fn huffman_codes_from_metadata(md: &HashMap<String, String>) -> Result<[HuffmanCode; 256]> {
        let bytes = hex_decode(
            md.get("huffman_codes")
                .ok_or_else(|| Error::invalid_input("missing huffman_codes"))?,
        )?;
        Self::deserialize_huffman_codes(&mut bytes.as_slice())
    }

    fn deserialize_huffman_codes(cur: &mut &[u8]) -> Result<[HuffmanCode; 256]> {
        let mut huffman_codes: [HuffmanCode; 256] = std::array::from_fn(|_| HuffmanCode::default());
        for code in &mut huffman_codes {
            let bits = read_u32_le(cur)?;
            let length = read_u8_le(cur)?;
            let plen_bytes = read_bytes_slice(cur, 2)?;
            let plen = u16::from_le_bytes(plen_bytes.try_into().unwrap()) as usize;
            if u32::from(length) > u32::BITS || plen != usize::from(length) {
                return Err(Error::invalid_input(format!(
                    "invalid FMIndex Huffman code length {length} with path length {plen}, expected matching lengths up to 32 bits. Rebuild the index"
                )));
            }
            let mut node_path = Vec::with_capacity(plen);
            for _ in 0..plen {
                node_path.push(read_u32_le(cur)? as usize);
            }
            *code = HuffmanCode {
                bits,
                length,
                node_path,
            };
        }
        Ok(huffman_codes)
    }

    fn serialize_tree_topology(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.wavelet.children.len() as u32).to_le_bytes());
        for (left, right) in &self.wavelet.children {
            for child in [left, right] {
                match child {
                    WaveletChild::Node(id) => {
                        buf.push(0);
                        buf.extend_from_slice(&(*id as u32).to_le_bytes());
                    }
                    WaveletChild::Leaf(b) => {
                        buf.push(1);
                        buf.extend_from_slice(&(*b as u32).to_le_bytes());
                    }
                }
            }
        }
        buf
    }

    fn deserialize_tree_topology(data: &[u8]) -> Vec<(WaveletChild, WaveletChild)> {
        let mut cur = 0;
        let count = u32::from_le_bytes(data[cur..cur + 4].try_into().unwrap()) as usize;
        cur += 4;
        let mut children = Vec::with_capacity(count);
        for _ in 0..count {
            let mut read_child = || {
                let t = data[cur];
                cur += 1;
                let v = u32::from_le_bytes(data[cur..cur + 4].try_into().unwrap());
                cur += 4;
                if t == 0 {
                    WaveletChild::Node(v as usize)
                } else {
                    WaveletChild::Leaf(v as u8)
                }
            };
            let l = read_child();
            let r = read_child();
            children.push((l, r));
        }
        children
    }

    fn serialize_c_table(&self) -> Vec<u8> {
        self.c_table
            .iter()
            .flat_map(|&v| (v as u64).to_le_bytes())
            .collect()
    }

    fn deserialize_c_table(data: &[u8]) -> Vec<usize> {
        data.as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c) as usize)
            .collect()
    }

    fn u64_to_bytes(data: &[u64]) -> Vec<u8> {
        data.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn build_wavelet_batch(&self) -> Result<RecordBatch> {
        use arrow_array::{LargeBinaryArray, UInt32Array, UInt64Array};
        let mut nid_b = Vec::new();
        let mut bid_b = Vec::new();
        let mut words_b: Vec<Vec<u8>> = Vec::new();
        let mut pr_b = Vec::new();
        let mut bl_b = Vec::new();

        for (i, node) in self.wavelet.nodes.iter().enumerate() {
            let mut pr: u64 = 0;
            if node.words.is_empty() {
                nid_b.push(i as u32);
                bid_b.push(0u32);
                words_b.push(Vec::new());
                pr_b.push(0u64);
                bl_b.push(node.len as u64);
            } else {
                for (bi, chunk) in node.words.chunks(BLOCK_WORDS).enumerate() {
                    nid_b.push(i as u32);
                    bid_b.push(bi as u32);
                    words_b.push(Self::u64_to_bytes(chunk));
                    pr_b.push(pr);
                    bl_b.push(node.len as u64);
                    pr += chunk.iter().map(|w| w.count_ones() as u64).sum::<u64>();
                }
            }
        }
        let refs: Vec<&[u8]> = words_b.iter().map(|v| v.as_slice()).collect();
        let schema = BLOCK_SCHEMA.clone();
        Ok(RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt32Array::from(nid_b)),
                Arc::new(UInt32Array::from(bid_b)),
                Arc::new(LargeBinaryArray::from(refs)),
                Arc::new(UInt64Array::from(pr_b)),
                Arc::new(UInt64Array::from(bl_b)),
            ],
        )?)
    }
}

// ── Streaming Partition Search & Cache-Backed FMIndexScalarIndex ─────────────

fn words_column(batch: &RecordBatch) -> Result<&arrow_array::LargeBinaryArray> {
    batch
        .column_by_name("words")
        .ok_or_else(|| Error::invalid_input("FMIndex batch missing words column"))?
        .as_any()
        .downcast_ref::<arrow_array::LargeBinaryArray>()
        .ok_or_else(|| Error::invalid_input("expected LargeBinary words column"))
}

fn merge_sorted_rows(rows: &[usize]) -> Vec<std::ops::Range<usize>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for r in sorted {
        if let Some(last) = ranges.last_mut()
            && last.end == r
        {
            last.end = r + 1;
        } else {
            ranges.push(r..r + 1);
        }
    }
    ranges
}

fn split_ranges_by_max_rows(
    ranges: &[std::ops::Range<usize>],
    max_rows: usize,
) -> Vec<Vec<std::ops::Range<usize>>> {
    let max_rows = max_rows.max(1);
    let mut chunks: Vec<Vec<std::ops::Range<usize>>> = Vec::new();
    let mut current: Vec<std::ops::Range<usize>> = Vec::new();
    let mut current_rows = 0usize;

    for range in ranges {
        let mut start = range.start;
        while start < range.end {
            if current_rows >= max_rows {
                chunks.push(std::mem::take(&mut current));
                current_rows = 0;
            }
            let take = (range.end - start).min(max_rows - current_rows);
            current.push(start..start + take);
            current_rows += take;
            start += take;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

struct SeenDocsBitset {
    words: Vec<u64>,
    matched: usize,
    num_docs: usize,
}

impl SeenDocsBitset {
    fn new(num_docs: usize) -> Self {
        Self {
            words: vec![0u64; num_docs.div_ceil(64)],
            matched: 0,
            num_docs,
        }
    }

    #[inline]
    fn insert(&mut self, doc_idx: usize) -> bool {
        let word = doc_idx / 64;
        let mask = 1u64 << (doc_idx % 64);
        if self.words[word] & mask != 0 {
            return false;
        }
        self.words[word] |= mask;
        self.matched += 1;
        true
    }

    #[inline]
    fn all_matched(&self) -> bool {
        self.matched >= self.num_docs
    }

    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
    }
}

#[derive(Clone)]
enum FmRemapper {
    Legacy(Arc<dyn RowIdRemapper>),
    Batch(Arc<dyn BatchRowIdRemapper>),
}

impl std::fmt::Debug for FmRemapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Legacy(_) => f.write_str("FmRemapper::Legacy(..)"),
            Self::Batch(_) => f.write_str("FmRemapper::Batch(..)"),
        }
    }
}

#[inline]
fn push_bounded_row_addr(result: &mut Vec<u64>, addr: u64, max_len: usize) {
    if result.len() == result.capacity() {
        let remaining = max_len.saturating_sub(result.len());
        if remaining > 0 {
            let grow = result.capacity().max(64).min(remaining);
            result.reserve_exact(grow);
        }
    }
    result.push(addr);
}

#[inline]
fn remap_row_addr(raw: u64, fri: Option<&dyn RowIdRemapper>) -> Option<u64> {
    if raw == RowAddress::TOMBSTONE_ROW {
        return None;
    }
    match fri {
        Some(fri) => fri
            .remap_row_id(raw)
            .filter(|&addr| addr != RowAddress::TOMBSTONE_ROW),
        None => Some(raw),
    }
}

/// Pure-resident asynchronous chunked locate + immediate per-chunk `BatchRowIdRemapper`
/// translation over cached entries. Returns `Ok(None)` immediately on any cache miss so
/// the caller can release `hot_permit` before entering `search_partition_io`.
#[allow(clippy::too_many_arguments)]
async fn try_locate_resident_batch(
    partition_id: u64,
    header: &FMPartitionHeader,
    directory: Option<&FMPartitionDirectory>,
    doc_map: &FMPartitionDocMap,
    index_cache: &WeakLanceCache,
    batch_remapper: &dyn BatchRowIdRemapper,
    lo: usize,
    hi: usize,
    #[cfg(test)] budget: &Arc<FMWorkingSetBudget>,
) -> Result<Option<Vec<u64>>> {
    let mut seen_docs = SeenDocsBitset::new(header.num_docs);
    let mut result = Vec::new();
    let chunk_cap = FM_BATCH_REMAP_CHUNK_SIZE.min(hi - lo).min(header.num_docs);
    let mut chunk_raw: Vec<u64> = Vec::with_capacity(chunk_cap);
    let mut sa_block_cache: HashMap<u32, Arc<FMSaBlock>> = HashMap::new();
    let total_wavelet_rows = directory.map_or(0, |d| d.prefix_ranks.len());
    let mut wavelet_block_cache: Vec<Option<Arc<RankBitVec>>> = vec![None; total_wavelet_rows];
    let mut cached_wavelet_blocks: usize = 0;
    #[cfg(test)]
    let _scratch_guard = LiveBytesGuard::new(
        Arc::clone(budget),
        seen_docs.allocated_bytes()
            + wavelet_block_cache.capacity() * size_of::<Option<Arc<RankBitVec>>>()
            + chunk_raw.capacity() * size_of::<u64>()
            + LOCATE_CHUNK_SIZE.min(hi - lo) * 2 * size_of::<(usize, usize)>(),
    );

    let mut chunk_start = lo;
    while chunk_start < hi && !seen_docs.all_matched() {
        if chunk_start > lo {
            tokio::task::yield_now().await;
        }
        let chunk_end = (chunk_start + LOCATE_CHUNK_SIZE).min(hi);
        chunk_raw.clear();
        for i in chunk_start..chunk_end {
            let mut pos = i;
            let mut steps = 0usize;
            let text_pos = loop {
                if pos.is_multiple_of(SA_SAMPLE_RATE)
                    && (pos / SA_SAMPLE_RATE) < header.sa_samples_len
                {
                    let sa_idx = pos / SA_SAMPLE_RATE;
                    let sa_block_idx = (sa_idx / BLOCK_WORDS) as u32;
                    let sa_block = if sa_block_cache.contains_key(&sa_block_idx) {
                        &sa_block_cache[&sa_block_idx]
                    } else {
                        let Some(b) = index_cache.try_get_immediate_with_key(&FMSaBlockKey {
                            partition_id,
                            block_idx: sa_block_idx,
                        }) else {
                            return Ok(None);
                        };
                        if sa_block_cache.len() >= FM_HOT_SA_CACHE_MAX_BLOCKS {
                            sa_block_cache.clear();
                        }
                        sa_block_cache.entry(sa_block_idx).or_insert(b)
                    };
                    let sample = sa_block.offsets.get(sa_idx % BLOCK_WORDS).ok_or_else(|| {
                        Error::index(format!("FM-Index SA sample index {sa_idx} out of bounds"))
                    })?;
                    break (sample + steps) % header.bwt_len;
                }
                if steps >= header.bwt_len {
                    log::warn!(
                        "FM-Index SA locate exceeded {} steps, possible index corruption",
                        header.bwt_len
                    );
                    break 0;
                }
                let Some(dir) = directory else {
                    return Ok(None);
                };
                if header.num_bwt_nodes == 0 {
                    break 0;
                }
                let mut node_idx = 0usize;
                let (c, rank) = loop {
                    let row = dir.row_for_access(node_idx, pos)?;
                    let block: &RankBitVec = if let Some(ref b) = wavelet_block_cache[row] {
                        b.as_ref()
                    } else {
                        #[cfg(test)]
                        budget
                            .hot_wavelet_cache_lookups
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let Some(b) = index_cache.try_get_immediate_with_key(&FMWaveletBlockKey {
                            partition_id,
                            row: row as u32,
                        }) else {
                            return Ok(None);
                        };
                        if cached_wavelet_blocks >= FM_HOT_WAVELET_CACHE_MAX_BLOCKS {
                            wavelet_block_cache.fill(None);
                            cached_wavelet_blocks = 0;
                        }
                        cached_wavelet_blocks += 1;
                        wavelet_block_cache[row] = Some(b);
                        wavelet_block_cache[row]
                            .as_deref()
                            .expect("wavelet block just inserted")
                    };
                    let local = pos % BLOCK_BITS;
                    let bit = block.get_bit(local);
                    let r1 = dir.prefix_ranks[row] as usize + block.rank1(local);
                    let (ref left, ref right) = header.children[node_idx];
                    if bit {
                        pos = r1;
                        match right {
                            WaveletChild::Leaf(b) => break (*b, pos),
                            WaveletChild::Node(next) => node_idx = *next,
                        }
                    } else {
                        pos -= r1;
                        match left {
                            WaveletChild::Leaf(b) => break (*b, pos),
                            WaveletChild::Node(next) => node_idx = *next,
                        }
                    }
                };
                pos = header.c_table[c as usize] + rank;
                steps += 1;
            };

            let doc_idx = doc_map.doc_for_position(text_pos);
            if doc_idx < header.num_docs && seen_docs.insert(doc_idx) {
                let raw = doc_map.raw_row_ids[doc_idx];
                if raw != RowAddress::TOMBSTONE_ROW {
                    chunk_raw.push(raw);
                }
                if seen_docs.all_matched() {
                    break;
                }
            }
        }
        if !chunk_raw.is_empty() {
            let mapped = remap_row_ids_async(batch_remapper, &chunk_raw).await?;
            for addr in mapped.into_iter().flatten() {
                if addr != RowAddress::TOMBSTONE_ROW {
                    push_bounded_row_addr(&mut result, addr, header.num_docs);
                }
            }
        }
        chunk_start = chunk_end;
    }

    Ok(Some(result))
}

/// Pure-resident synchronous backward search + chunked locate over cached entries.
/// Returns `Ok(None)` immediately on any cache miss so the caller can release the
/// hot-scratch permit before acquiring an I/O permit.
#[allow(clippy::too_many_arguments)]
fn try_locate_resident(
    partition_id: u64,
    header: &FMPartitionHeader,
    directory: Option<&FMPartitionDirectory>,
    doc_map: &FMPartitionDocMap,
    index_cache: &WeakLanceCache,
    fri: Option<&dyn RowIdRemapper>,
    lo: usize,
    hi: usize,
    #[cfg(test)] budget: &Arc<FMWorkingSetBudget>,
) -> Result<Option<Vec<u64>>> {
    let mut seen_docs = SeenDocsBitset::new(header.num_docs);
    let mut result = Vec::new();
    let mut sa_block_cache: HashMap<u32, Arc<FMSaBlock>> = HashMap::new();
    let total_wavelet_rows = directory.map_or(0, |d| d.prefix_ranks.len());
    let mut wavelet_block_cache: Vec<Option<Arc<RankBitVec>>> = vec![None; total_wavelet_rows];
    let mut cached_wavelet_blocks: usize = 0;
    #[cfg(test)]
    let _scratch_guard = LiveBytesGuard::new(
        Arc::clone(budget),
        seen_docs.allocated_bytes()
            + wavelet_block_cache.capacity() * size_of::<Option<Arc<RankBitVec>>>()
            + LOCATE_CHUNK_SIZE.min(hi - lo) * 2 * size_of::<(usize, usize)>(),
    );

    let mut chunk_start = lo;
    while chunk_start < hi && !seen_docs.all_matched() {
        let chunk_end = (chunk_start + LOCATE_CHUNK_SIZE).min(hi);
        for i in chunk_start..chunk_end {
            let mut pos = i;
            let mut steps = 0usize;
            let text_pos = loop {
                if pos.is_multiple_of(SA_SAMPLE_RATE)
                    && (pos / SA_SAMPLE_RATE) < header.sa_samples_len
                {
                    let sa_idx = pos / SA_SAMPLE_RATE;
                    let sa_block_idx = (sa_idx / BLOCK_WORDS) as u32;
                    let sa_block = if sa_block_cache.contains_key(&sa_block_idx) {
                        &sa_block_cache[&sa_block_idx]
                    } else {
                        let Some(b) = index_cache.try_get_immediate_with_key(&FMSaBlockKey {
                            partition_id,
                            block_idx: sa_block_idx,
                        }) else {
                            return Ok(None);
                        };
                        if sa_block_cache.len() >= FM_HOT_SA_CACHE_MAX_BLOCKS {
                            sa_block_cache.clear();
                        }
                        sa_block_cache.entry(sa_block_idx).or_insert(b)
                    };
                    let sample = sa_block.offsets.get(sa_idx % BLOCK_WORDS).ok_or_else(|| {
                        Error::index(format!("FM-Index SA sample index {sa_idx} out of bounds"))
                    })?;
                    break (sample + steps) % header.bwt_len;
                }
                if steps >= header.bwt_len {
                    log::warn!(
                        "FM-Index SA locate exceeded {} steps, possible index corruption",
                        header.bwt_len
                    );
                    break 0;
                }
                let Some(dir) = directory else {
                    return Ok(None);
                };
                if header.num_bwt_nodes == 0 {
                    break 0;
                }
                let mut node_idx = 0usize;
                let (c, rank) = loop {
                    let row = dir.row_for_access(node_idx, pos)?;
                    let block: &RankBitVec = if let Some(ref b) = wavelet_block_cache[row] {
                        b.as_ref()
                    } else {
                        #[cfg(test)]
                        budget
                            .hot_wavelet_cache_lookups
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let Some(b) = index_cache.try_get_immediate_with_key(&FMWaveletBlockKey {
                            partition_id,
                            row: row as u32,
                        }) else {
                            return Ok(None);
                        };
                        if cached_wavelet_blocks >= FM_HOT_WAVELET_CACHE_MAX_BLOCKS {
                            wavelet_block_cache.fill(None);
                            cached_wavelet_blocks = 0;
                        }
                        cached_wavelet_blocks += 1;
                        wavelet_block_cache[row] = Some(b);
                        wavelet_block_cache[row]
                            .as_deref()
                            .expect("wavelet block just inserted")
                    };
                    let local = pos % BLOCK_BITS;
                    let bit = block.get_bit(local);
                    let r1 = dir.prefix_ranks[row] as usize + block.rank1(local);
                    let (ref left, ref right) = header.children[node_idx];
                    if bit {
                        pos = r1;
                        match right {
                            WaveletChild::Leaf(b) => break (*b, pos),
                            WaveletChild::Node(next) => node_idx = *next,
                        }
                    } else {
                        pos -= r1;
                        match left {
                            WaveletChild::Leaf(b) => break (*b, pos),
                            WaveletChild::Node(next) => node_idx = *next,
                        }
                    }
                };
                pos = header.c_table[c as usize] + rank;
                steps += 1;
            };

            let doc_idx = doc_map.doc_for_position(text_pos);
            if doc_idx < header.num_docs && seen_docs.insert(doc_idx) {
                if let Some(addr) = remap_row_addr(doc_map.raw_row_ids[doc_idx], fri) {
                    result.push(addr);
                }
                if seen_docs.all_matched() {
                    break;
                }
            }
        }
        chunk_start = chunk_end;
    }

    Ok(Some(result))
}

/// Ephemeral per-partition I/O and decode session. Dropped immediately when the
/// partition finishes searching, releasing all buffers before its working-set permit.
struct PartitionReadSession<'a> {
    part: &'a FMIndexPartitionMeta,
    store: &'a dyn IndexStore,
    index_cache: &'a WeakLanceCache,
    metrics: &'a dyn MetricsCollector,
    reader: Option<Arc<dyn IndexReader>>,
    wavelet_batch: Option<RecordBatch>,
    local_blocks: HashMap<usize, Arc<RankBitVec>>,
    local_decoded_bytes: usize,
    #[cfg(test)]
    reader_guard: Option<LiveBytesGuard>,
    #[cfg(test)]
    wavelet_batch_guard: Option<LiveBytesGuard>,
    #[cfg(test)]
    local_blocks_guard: Option<LiveBytesGuard>,
    #[cfg(test)]
    budget: Arc<FMWorkingSetBudget>,
    // Declared last so Rust drops all session buffers and guards before releasing the permit.
    _permit: Arc<BudgetPermit>,
}

impl<'a> PartitionReadSession<'a> {
    fn new(
        part: &'a FMIndexPartitionMeta,
        store: &'a dyn IndexStore,
        index_cache: &'a WeakLanceCache,
        metrics: &'a dyn MetricsCollector,
        permit: Arc<BudgetPermit>,
        #[cfg(test)] budget: Arc<FMWorkingSetBudget>,
    ) -> Self {
        Self {
            part,
            store,
            index_cache,
            metrics,
            reader: None,
            wavelet_batch: None,
            local_blocks: HashMap::new(),
            local_decoded_bytes: 0,
            #[cfg(test)]
            reader_guard: None,
            #[cfg(test)]
            wavelet_batch_guard: None,
            #[cfg(test)]
            local_blocks_guard: None,
            #[cfg(test)]
            budget,
            _permit: permit,
        }
    }

    #[inline]
    fn max_local_decoded_bytes(&self) -> usize {
        #[cfg(test)]
        {
            self.budget.max_local_decoded_bytes
        }
        #[cfg(not(test))]
        {
            FM_MAX_LOCAL_DECODED_BYTES
        }
    }

    async fn ensure_reader(&mut self) -> Result<Arc<dyn IndexReader>> {
        if let Some(reader) = &self.reader {
            return Ok(Arc::clone(reader));
        }
        let reader = self.store.open_index_file(&self.part.path).await?;
        #[cfg(test)]
        {
            let md_bytes: usize = reader
                .schema()
                .metadata
                .iter()
                .map(|(k, v)| k.len() + v.len())
                .sum();
            // `FileReader` retains 2 copies (`metadata.file_schema` + `base_projection.schema`),
            // while projected plans strip metadata in `LanceIndexReader::resolve_projection`.
            self.reader_guard = Some(LiveBytesGuard::new(
                Arc::clone(&self.budget),
                md_bytes.saturating_mul(2).max(64 * 1024),
            ));
        }
        self.reader = Some(Arc::clone(&reader));
        Ok(reader)
    }

    async fn load_header(&mut self) -> Result<Arc<FMPartitionHeader>> {
        let key = FMPartitionHeaderKey {
            partition_id: self.part.id,
        };
        if self.index_cache.is_enabled() {
            if let Some(header) = self.index_cache.get_with_key(&key).await {
                self.metrics.record_index_cache_hit();
                return Ok(header);
            }
            self.metrics.record_index_cache_miss();
        }
        let reader = self.ensure_reader().await?;
        let header = Arc::new(FMPartitionHeader::from_metadata(&reader.schema().metadata)?);
        if self.index_cache.is_enabled() {
            self.index_cache
                .insert_with_key(&key, Arc::clone(&header))
                .await;
        }
        Ok(header)
    }

    async fn load_directory(
        &mut self,
        header: &FMPartitionHeader,
        allow_single_shot_wavelet: bool,
    ) -> Result<Arc<FMPartitionDirectory>> {
        let key = FMPartitionDirectoryKey {
            partition_id: self.part.id,
        };
        if self.index_cache.is_enabled() {
            if let Some(dir) = self.index_cache.get_with_key(&key).await {
                self.metrics.record_index_cache_hit();
                return Ok(dir);
            }
            self.metrics.record_index_cache_miss();
        }
        if header.total_wavelet_rows == 0 {
            let dir = Arc::new(FMPartitionDirectory {
                node_offsets: vec![0; header.num_bwt_nodes].into_boxed_slice(),
                node_block_counts: vec![0; header.num_bwt_nodes].into_boxed_slice(),
                node_bit_lens: vec![0; header.num_bwt_nodes].into_boxed_slice(),
                prefix_ranks: Box::new([]),
            });
            if self.index_cache.is_enabled() {
                self.index_cache
                    .insert_with_key(&key, Arc::clone(&dir))
                    .await;
            }
            return Ok(dir);
        }

        let reader = self.ensure_reader().await?;
        let single_shot = allow_single_shot_wavelet
            && self.part.size_bytes > 0
            && self.part.size_bytes <= FM_SMALL_PARTITION_MAX_FILE_BYTES
            && header.total_wavelet_rows <= FM_SMALL_PARTITION_MAX_WAVELET_ROWS;

        let batch = if single_shot {
            self.metrics.record_part_load();
            #[cfg(test)]
            let _read_guard = LiveBytesGuard::new(
                Arc::clone(&self.budget),
                (self.part.size_bytes as usize).saturating_mul(2),
            );
            reader
                .read_range(
                    0..header.total_wavelet_rows,
                    Some(&["node_id", "words", "prefix_rank", "bit_len"]),
                )
                .await?
        } else {
            self.metrics.record_part_load();
            reader
                .read_range(
                    0..header.total_wavelet_rows,
                    Some(&["node_id", "prefix_rank", "bit_len"]),
                )
                .await?
        };
        if batch.num_rows() != header.total_wavelet_rows {
            return Err(Error::index(format!(
                "expected {} FM-Index wavelet rows, got {}",
                header.total_wavelet_rows,
                batch.num_rows()
            )));
        }

        let dir = Arc::new(FMPartitionDirectory::from_batch(
            &batch,
            header.num_bwt_nodes,
        )?);
        if self.index_cache.is_enabled() {
            self.index_cache
                .insert_with_key(&key, Arc::clone(&dir))
                .await;
        }
        if single_shot {
            #[cfg(test)]
            {
                self.wavelet_batch_guard = Some(LiveBytesGuard::new(
                    Arc::clone(&self.budget),
                    batch.get_array_memory_size(),
                ));
            }
            self.wavelet_batch = Some(batch);
        }
        Ok(dir)
    }

    fn get_block_immediate(&self, row: usize) -> Option<Arc<RankBitVec>> {
        if let Some(block) = self.local_blocks.get(&row) {
            return Some(Arc::clone(block));
        }
        self.index_cache
            .try_get_immediate_with_key(&FMWaveletBlockKey {
                partition_id: self.part.id,
                row: row as u32,
            })
    }

    fn insert_local_block(&mut self, row: usize, block: Arc<RankBitVec>) {
        if self.local_blocks.contains_key(&row) {
            return;
        }
        let block_bytes = block.deep_size();
        if self.local_decoded_bytes.saturating_add(block_bytes) > self.max_local_decoded_bytes() {
            self.clear_local_blocks();
        }
        self.local_decoded_bytes = self.local_decoded_bytes.saturating_add(block_bytes);
        self.local_blocks.insert(row, block);
        #[cfg(test)]
        {
            self.local_blocks_guard = Some(LiveBytesGuard::new(
                Arc::clone(&self.budget),
                self.local_decoded_bytes,
            ));
        }
    }

    fn clear_local_blocks(&mut self) {
        #[cfg(test)]
        if !self.local_blocks.is_empty() {
            self.budget
                .local_block_clears
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        self.local_blocks.clear();
        self.local_decoded_bytes = 0;
        #[cfg(test)]
        {
            self.local_blocks_guard = None;
        }
    }

    fn drop_wavelet_buffers(&mut self) {
        self.clear_local_blocks();
        self.wavelet_batch = None;
        #[cfg(test)]
        {
            self.wavelet_batch_guard = None;
        }
    }

    async fn load_full_wavelet_words(&mut self, header: &FMPartitionHeader) -> Result<()> {
        if header.total_wavelet_rows == 0
            || self.part.size_bytes == 0
            || self.part.size_bytes > FM_SMALL_PARTITION_MAX_FILE_BYTES
            || header.total_wavelet_rows > FM_SMALL_PARTITION_MAX_WAVELET_ROWS
        {
            return Ok(());
        }
        let est_decoded = header.total_wavelet_rows.saturating_mul(BLOCK_BYTES + 2048);
        let max_local = self.max_local_decoded_bytes();
        if self.wavelet_batch.is_some() {
            if est_decoded <= max_local
                && let Some(batch) = self.wavelet_batch.take()
            {
                let col = words_column(&batch)?;
                for row in 0..col.len() {
                    if !self.local_blocks.contains_key(&row) {
                        let block = Arc::new(RankBitVec::decode_words(col.value(row)));
                        self.insert_local_block(row, block);
                    }
                }
                #[cfg(test)]
                {
                    self.wavelet_batch_guard = None;
                }
            }
            return Ok(());
        }
        let reader = self.ensure_reader().await?;
        self.metrics.record_part_load();
        #[cfg(test)]
        let _read_guard = LiveBytesGuard::new(
            Arc::clone(&self.budget),
            (self.part.size_bytes as usize).saturating_mul(2),
        );
        let batch = reader
            .read_range(0..header.total_wavelet_rows, Some(&["words"]))
            .await?;
        if batch.num_rows() != header.total_wavelet_rows {
            return Err(Error::index(format!(
                "expected {} FM-Index wavelet rows, got {}",
                header.total_wavelet_rows,
                batch.num_rows()
            )));
        }
        // Decode every row once into `local_blocks` if the whole partition fits within
        // `max_local_decoded_bytes()`, then drop the raw `RecordBatch` immediately so
        // bulk locates never double-buffer raw+decoded bytes or thrash `local_blocks`.
        if est_decoded <= max_local {
            let col = words_column(&batch)?;
            self.clear_local_blocks();
            for row in 0..col.len() {
                let block = Arc::new(RankBitVec::decode_words(col.value(row)));
                self.insert_local_block(row, block);
            }
            drop(batch);
        } else {
            #[cfg(test)]
            {
                self.wavelet_batch_guard = Some(LiveBytesGuard::new(
                    Arc::clone(&self.budget),
                    batch.get_array_memory_size(),
                ));
            }
            self.wavelet_batch = Some(batch);
        }
        Ok(())
    }

    /// Ensures a bounded wave of wavelet block rows is available locally (up to the
    /// `FM_MAX_LOCAL_DECODED_BYTES` cap per wave). Always issues sorted, disjoint,
    /// `<= FM_MAX_BATCH_READ_ROWS` sub-batches to `read_ranges`.
    async fn ensure_wavelet_blocks(&mut self, rows: &[usize], cache_blocks: bool) -> Result<()> {
        // Cap one wave so all blocks loaded in this call fit inside max_local_decoded_bytes()
        // without evicting one another before the caller reads them.
        let max_local = self.max_local_decoded_bytes();
        let max_wave_blocks = (max_local / (BLOCK_BYTES + 2048)).max(2);
        let mut dedup = rows.to_vec();
        dedup.sort_unstable();
        dedup.dedup();
        dedup.truncate(max_wave_blocks);

        // If adding this wave would exceed the local cap, clear old blocks first so none of
        // the newly requested rows are evicted mid-wave.
        let wave_est_bytes = dedup.len().saturating_mul(BLOCK_BYTES + 2048);
        if self.local_decoded_bytes.saturating_add(wave_est_bytes) > max_local {
            self.clear_local_blocks();
        }

        let mut still_missing = Vec::new();
        for &row in &dedup {
            if self.local_blocks.contains_key(&row) {
                continue;
            }
            let key = FMWaveletBlockKey {
                partition_id: self.part.id,
                row: row as u32,
            };
            if self.index_cache.is_enabled() {
                if let Some(block) = self.index_cache.get_with_key(&key).await {
                    self.metrics.record_index_cache_hit();
                    self.insert_local_block(row, block);
                    continue;
                }
                self.metrics.record_index_cache_miss();
            }
            if let Some(batch) = &self.wavelet_batch {
                let col = words_column(batch)?;
                if row >= col.len() {
                    return Err(Error::index(format!(
                        "FM-Index wavelet row {row} out of bounds for {} rows",
                        col.len()
                    )));
                }
                let block = Arc::new(RankBitVec::decode_words(col.value(row)));
                if cache_blocks && self.index_cache.is_enabled() {
                    self.index_cache
                        .insert_with_key(&key, Arc::clone(&block))
                        .await;
                }
                self.insert_local_block(row, block);
            } else {
                still_missing.push(row);
            }
        }

        if still_missing.is_empty() {
            return Ok(());
        }

        let reader = self.ensure_reader().await?;
        let merged = merge_sorted_rows(&still_missing);
        let chunks = split_ranges_by_max_rows(&merged, FM_MAX_BATCH_READ_ROWS);
        for chunk in chunks {
            self.metrics.record_part_load();
            let expected_rows: usize = chunk.iter().map(|r| r.len()).sum();
            #[cfg(test)]
            let _transient_guard = LiveBytesGuard::new(
                Arc::clone(&self.budget),
                expected_rows.saturating_mul(BLOCK_BYTES).saturating_mul(2),
            );
            let batch = reader.read_ranges(&chunk, Some(&["words"])).await?;
            if batch.num_rows() != expected_rows {
                return Err(Error::index(format!(
                    "expected {expected_rows} FM-Index wavelet rows, got {}",
                    batch.num_rows()
                )));
            }
            let col = words_column(&batch)?;
            let mut batch_row = 0usize;
            for range in &chunk {
                for abs_row in range.clone() {
                    let block = Arc::new(RankBitVec::decode_words(col.value(batch_row)));
                    batch_row += 1;
                    if cache_blocks && self.index_cache.is_enabled() {
                        let key = FMWaveletBlockKey {
                            partition_id: self.part.id,
                            row: abs_row as u32,
                        };
                        self.index_cache
                            .insert_with_key(&key, Arc::clone(&block))
                            .await;
                    }
                    self.insert_local_block(abs_row, block);
                }
            }
        }
        Ok(())
    }

    async fn load_sa_blocks(
        &mut self,
        header: &FMPartitionHeader,
        needed_block_indices: &[u32],
        cache_blocks: bool,
    ) -> Result<HashMap<u32, Arc<FMSaBlock>>> {
        let mut blocks = HashMap::with_capacity(needed_block_indices.len());
        let mut missing_rows = Vec::new();
        for &block_idx in needed_block_indices {
            if blocks.contains_key(&block_idx) {
                continue;
            }
            let key = FMSaBlockKey {
                partition_id: self.part.id,
                block_idx,
            };
            if self.index_cache.is_enabled() {
                if let Some(block) = self.index_cache.get_with_key(&key).await {
                    self.metrics.record_index_cache_hit();
                    blocks.insert(block_idx, block);
                    continue;
                }
                self.metrics.record_index_cache_miss();
            }
            missing_rows.push(header.total_wavelet_rows + block_idx as usize);
        }
        if missing_rows.is_empty() {
            return Ok(blocks);
        }

        let reader = self.ensure_reader().await?;
        let merged = merge_sorted_rows(&missing_rows);
        let chunks = split_ranges_by_max_rows(&merged, FM_MAX_SA_BATCH_READ_ROWS);
        for chunk in chunks {
            self.metrics.record_part_load();
            let expected_rows: usize = chunk.iter().map(|r| r.len()).sum();
            #[cfg(test)]
            let _transient_guard = LiveBytesGuard::new(
                Arc::clone(&self.budget),
                expected_rows.saturating_mul(BLOCK_BYTES).saturating_mul(2),
            );
            let batch = reader.read_ranges(&chunk, Some(&["words"])).await?;
            if batch.num_rows() != expected_rows {
                return Err(Error::index(format!(
                    "expected {expected_rows} FM-Index SA block rows, got {}",
                    batch.num_rows()
                )));
            }
            let col = words_column(&batch)?;
            let mut batch_row = 0usize;
            for range in &chunk {
                for abs_row in range.clone() {
                    let block_idx = (abs_row - header.total_wavelet_rows) as u32;
                    let block = Arc::new(FMSaBlock::decode(col.value(batch_row), header.bwt_len));
                    batch_row += 1;
                    if cache_blocks && self.index_cache.is_enabled() {
                        let key = FMSaBlockKey {
                            partition_id: self.part.id,
                            block_idx,
                        };
                        self.index_cache
                            .insert_with_key(&key, Arc::clone(&block))
                            .await;
                    }
                    blocks.insert(block_idx, block);
                }
            }
        }
        Ok(blocks)
    }

    async fn load_doc_map(
        &mut self,
        header: &FMPartitionHeader,
        cache_entry: bool,
    ) -> Result<Arc<FMPartitionDocMap>> {
        let key = FMPartitionDocMapKey {
            partition_id: self.part.id,
        };
        if self.index_cache.is_enabled() {
            if let Some(doc_map) = self.index_cache.get_with_key(&key).await {
                self.metrics.record_index_cache_hit();
                return Ok(doc_map);
            }
            self.metrics.record_index_cache_miss();
        }
        let reader = self.ensure_reader().await?;
        let doc_map = Arc::new(FMPartitionDocMap::from_metadata(
            &reader.schema().metadata,
            header.bwt_len,
        )?);
        if cache_entry && self.index_cache.is_enabled() {
            self.index_cache
                .insert_with_key(&key, Arc::clone(&doc_map))
                .await;
        }
        Ok(doc_map)
    }

    async fn backward_search(
        &mut self,
        header: &FMPartitionHeader,
        directory: &FMPartitionDirectory,
        pattern: &[u8],
        mut lo: usize,
        mut hi: usize,
    ) -> Result<(usize, usize)> {
        // The last byte of `pattern` was already resolved via `header.c_table`.
        for &b in pattern[..pattern.len() - 1].iter().rev() {
            let code = &header.huffman_codes[b as usize];
            if code.length == 0 {
                return Ok((0, 0));
            }
            let (mut l, mut h) = (lo, hi);
            for (level, &nid) in code.node_path.iter().enumerate() {
                let row_l = directory.row_for_rank(nid, l)?;
                let row_h = directory.row_for_rank(nid, h)?;
                // Retain any already-resident block Arcs across `ensure_wavelet_blocks` so
                // concurrent eviction or insertion into a constrained QuickCache cannot drop
                // a previously resident block before `rank1_with_block`.
                let mut blk_l = row_l.and_then(|r| self.get_block_immediate(r));
                let mut blk_h = if row_h == row_l {
                    blk_l.clone()
                } else {
                    row_h.and_then(|r| self.get_block_immediate(r))
                };
                let mut missing = [0usize; 2];
                let mut missing_len = 0usize;
                if let Some(r) = row_l
                    && blk_l.is_none()
                {
                    missing[missing_len] = r;
                    missing_len += 1;
                }
                if let Some(r) = row_h
                    && row_h != row_l
                    && blk_h.is_none()
                {
                    missing[missing_len] = r;
                    missing_len += 1;
                }
                if missing_len > 0 {
                    self.ensure_wavelet_blocks(&missing[..missing_len], true)
                        .await?;
                    if let Some(r) = row_l
                        && blk_l.is_none()
                    {
                        blk_l = self
                            .local_blocks
                            .get(&r)
                            .cloned()
                            .or_else(|| self.get_block_immediate(r));
                    }
                    if let Some(r) = row_h
                        && blk_h.is_none()
                    {
                        blk_h = if row_h == row_l {
                            blk_l.clone()
                        } else {
                            self.local_blocks
                                .get(&r)
                                .cloned()
                                .or_else(|| self.get_block_immediate(r))
                        };
                    }
                }
                let r1_l = directory.rank1_with_block(nid, l, blk_l.as_deref())?;
                let r1_h = directory.rank1_with_block(nid, h, blk_h.as_deref())?;
                if (code.bits >> (code.length - 1 - level as u8)) & 1 == 0 {
                    l -= r1_l;
                    h -= r1_h;
                } else {
                    l = r1_l;
                    h = r1_h;
                }
            }
            let c = header.c_table[b as usize];
            lo = c + l;
            hi = c + h;
            if lo >= hi {
                return Ok((0, 0));
            }
        }
        Ok((lo, hi))
    }

    async fn walk_lf_chunk(
        &mut self,
        header: &FMPartitionHeader,
        directory: &mut Option<Arc<FMPartitionDirectory>>,
        chunk_start: usize,
        chunk_end: usize,
        cache_blocks: bool,
    ) -> Result<(Vec<(usize, usize)>, Vec<usize>)> {
        #[derive(Clone, Copy)]
        struct LfWalker {
            steps: usize,
            node_idx: usize,
            node_pos: usize,
        }

        let mut active: Vec<LfWalker> = (chunk_start..chunk_end)
            .map(|pos| LfWalker {
                steps: 0,
                node_idx: 0,
                node_pos: pos,
            })
            .collect();
        let mut resolved_sa: Vec<(usize, usize)> = Vec::new();
        let mut fallback_text_positions: Vec<usize> = Vec::new();
        let mut paused: Vec<LfWalker> = Vec::new();
        let mut missing_rows: Vec<usize> = Vec::new();

        while !active.is_empty() {
            paused.clear();
            missing_rows.clear();

            for &walker in &active {
                let mut steps = walker.steps;
                let mut node_idx = walker.node_idx;
                let mut node_pos = walker.node_pos;
                loop {
                    // Only check SA sampling / step guard at the root of an LF step.
                    if node_idx == 0 {
                        if node_pos.is_multiple_of(SA_SAMPLE_RATE)
                            && (node_pos / SA_SAMPLE_RATE) < header.sa_samples_len
                        {
                            resolved_sa.push((node_pos / SA_SAMPLE_RATE, steps));
                            break;
                        }
                        if steps >= header.bwt_len {
                            log::warn!(
                                "FM-Index SA locate exceeded {} steps, possible index corruption",
                                header.bwt_len
                            );
                            fallback_text_positions.push(0);
                            break;
                        }
                        if header.num_bwt_nodes == 0 {
                            fallback_text_positions.push(0);
                            break;
                        }
                    }
                    let Some(dir) = directory.as_deref() else {
                        paused.push(LfWalker {
                            steps,
                            node_idx,
                            node_pos,
                        });
                        break;
                    };
                    // Resume Huffman wavelet descent directly at `(node_idx, node_pos)` so
                    // progress is strictly monotonic even when `index_cache` is disabled and
                    // `local_blocks` clears between waves.
                    let step_result = loop {
                        let row = dir.row_for_access(node_idx, node_pos)?;
                        let Some(block) = self.get_block_immediate(row) else {
                            missing_rows.push(row);
                            break None;
                        };
                        let local = node_pos % BLOCK_BITS;
                        let bit = block.get_bit(local);
                        let r1 = dir.prefix_ranks[row] as usize + block.rank1(local);
                        let (ref left, ref right) = header.children[node_idx];
                        if bit {
                            node_pos = r1;
                            match right {
                                WaveletChild::Leaf(b) => break Some((*b, node_pos)),
                                WaveletChild::Node(next) => node_idx = *next,
                            }
                        } else {
                            node_pos -= r1;
                            match left {
                                WaveletChild::Leaf(b) => break Some((*b, node_pos)),
                                WaveletChild::Node(next) => node_idx = *next,
                            }
                        }
                    };
                    match step_result {
                        Some((c, rank)) => {
                            node_pos = header.c_table[c as usize] + rank;
                            node_idx = 0;
                            steps += 1;
                        }
                        None => {
                            paused.push(LfWalker {
                                steps,
                                node_idx,
                                node_pos,
                            });
                            break;
                        }
                    }
                }
            }

            if paused.is_empty() {
                break;
            }
            if directory.is_none() {
                *directory = Some(self.load_directory(header, true).await?);
            } else if !missing_rows.is_empty() {
                self.ensure_wavelet_blocks(&missing_rows, cache_blocks)
                    .await?;
            }
            std::mem::swap(&mut active, &mut paused);
        }

        Ok((resolved_sa, fallback_text_positions))
    }

    async fn locate_range(
        &mut self,
        header: &FMPartitionHeader,
        mut directory: Option<Arc<FMPartitionDirectory>>,
        fri: Option<&FmRemapper>,
        lo: usize,
        hi: usize,
        cache_blocks: bool,
    ) -> Result<Vec<u64>> {
        let mut seen_docs = SeenDocsBitset::new(header.num_docs);
        let mut result = Vec::new();
        let mut pending_raw: Vec<u64> = Vec::new();
        let occurrences = hi - lo;
        let single_chunk = occurrences <= LOCATE_CHUNK_SIZE;
        let mut doc_map: Option<Arc<FMPartitionDocMap>> = None;

        // When a broad locate runs on a small partition whose directory was already cached
        // (so `load_directory` didn't do a single-shot read) and bulk locate blocks are not
        // admitted to `index_cache`, load `words` once in a single coalesced range read
        // (hitting Sophon's page cache on hot queries) instead of issuing many sub-batches.
        if !cache_blocks && occurrences > FM_SELECTIVE_LOCATE_CACHE_MAX_OCCURRENCES {
            self.load_full_wavelet_words(header).await?;
        }

        #[cfg(test)]
        let _scratch_guard = LiveBytesGuard::new(
            Arc::clone(&self.budget),
            seen_docs.allocated_bytes()
                + LOCATE_CHUNK_SIZE.min(occurrences) * 2 * size_of::<(usize, usize, usize)>(),
        );

        let mut chunk_start = lo;
        while chunk_start < hi && !seen_docs.all_matched() {
            if chunk_start > lo {
                // Yield cooperatively between locate chunks so high-frequency predicates
                // (e.g. single-byte scans) never starve Tokio worker threads and observe
                // client cancellation promptly.
                tokio::task::yield_now().await;
            }
            let chunk_end = (chunk_start + LOCATE_CHUNK_SIZE).min(hi);
            let (resolved_sa, fallback_positions) = self
                .walk_lf_chunk(header, &mut directory, chunk_start, chunk_end, cache_blocks)
                .await?;

            // Phase separation: when all matches fit in one chunk, release all wavelet
            // buffers before reading SA blocks and decoding the doc map.
            if single_chunk {
                self.drop_wavelet_buffers();
            }

            let dm = match &doc_map {
                Some(dm) => Arc::clone(dm),
                None => {
                    let loaded = self.load_doc_map(header, cache_blocks).await?;
                    doc_map = Some(Arc::clone(&loaded));
                    loaded
                }
            };
            #[cfg(test)]
            let _doc_map_guard = LiveBytesGuard::new(
                Arc::clone(&self.budget),
                if cache_blocks && self.index_cache.is_enabled() {
                    0
                } else {
                    dm.deep_size_of()
                },
            );

            for text_pos in fallback_positions {
                let doc_idx = dm.doc_for_position(text_pos);
                if doc_idx < header.num_docs && seen_docs.insert(doc_idx) {
                    let raw = dm.raw_row_ids[doc_idx];
                    match fri {
                        None => {
                            if let Some(addr) = remap_row_addr(raw, None) {
                                result.push(addr);
                            }
                        }
                        Some(FmRemapper::Legacy(legacy)) => {
                            if let Some(addr) = remap_row_addr(raw, Some(legacy.as_ref())) {
                                result.push(addr);
                            }
                        }
                        Some(FmRemapper::Batch(batch)) => {
                            if raw != RowAddress::TOMBSTONE_ROW {
                                if pending_raw.capacity() == 0 {
                                    pending_raw.reserve_exact(
                                        FM_BATCH_REMAP_CHUNK_SIZE.min(header.num_docs),
                                    );
                                }
                                pending_raw.push(raw);
                                if pending_raw.len() >= FM_BATCH_REMAP_CHUNK_SIZE {
                                    let mapped =
                                        remap_row_ids_async(batch.as_ref(), &pending_raw).await?;
                                    for addr in mapped.into_iter().flatten() {
                                        if addr != RowAddress::TOMBSTONE_ROW {
                                            push_bounded_row_addr(
                                                &mut result,
                                                addr,
                                                header.num_docs,
                                            );
                                        }
                                    }
                                    pending_raw.clear();
                                }
                            }
                        }
                    }
                    if seen_docs.all_matched() {
                        break;
                    }
                }
            }
            if seen_docs.all_matched() {
                break;
            }

            // Sort by SA index and process at most `FM_MAX_SA_BATCH_READ_ROWS` distinct SA
            // blocks per window so retained decoded SA blocks stay strictly bounded (<= 512 KiB)
            // even on large partitions with wide SA ranges.
            let mut resolved_sa = resolved_sa;
            resolved_sa.sort_unstable_by_key(|&(sa_idx, _)| sa_idx);
            let mut sa_cursor = 0usize;
            while sa_cursor < resolved_sa.len() && !seen_docs.all_matched() {
                let mut window_blocks: Vec<u32> = Vec::with_capacity(FM_MAX_SA_BATCH_READ_ROWS);
                let mut window_end = sa_cursor;
                while window_end < resolved_sa.len() {
                    let blk_idx = (resolved_sa[window_end].0 / BLOCK_WORDS) as u32;
                    if window_blocks.last() != Some(&blk_idx) {
                        if window_blocks.len() == FM_MAX_SA_BATCH_READ_ROWS {
                            break;
                        }
                        window_blocks.push(blk_idx);
                    }
                    window_end += 1;
                }
                let sa_blocks = self
                    .load_sa_blocks(header, &window_blocks, cache_blocks)
                    .await?;
                #[cfg(test)]
                let _sa_retained_guard = LiveBytesGuard::new(
                    Arc::clone(&self.budget),
                    sa_blocks.values().map(|b| b.deep_size_of()).sum(),
                );
                for &(sa_idx, steps) in &resolved_sa[sa_cursor..window_end] {
                    let sa_block_idx = (sa_idx / BLOCK_WORDS) as u32;
                    let sample = sa_blocks
                        .get(&sa_block_idx)
                        .and_then(|b| b.offsets.get(sa_idx % BLOCK_WORDS))
                        .ok_or_else(|| {
                            Error::index(format!("FM-Index SA sample index {sa_idx} out of bounds"))
                        })?;
                    let text_pos = (sample + steps) % header.bwt_len;
                    let doc_idx = dm.doc_for_position(text_pos);
                    if doc_idx < header.num_docs && seen_docs.insert(doc_idx) {
                        let raw = dm.raw_row_ids[doc_idx];
                        match fri {
                            None => {
                                if let Some(addr) = remap_row_addr(raw, None) {
                                    result.push(addr);
                                }
                            }
                            Some(FmRemapper::Legacy(legacy)) => {
                                if let Some(addr) = remap_row_addr(raw, Some(legacy.as_ref())) {
                                    result.push(addr);
                                }
                            }
                            Some(FmRemapper::Batch(batch)) => {
                                if raw != RowAddress::TOMBSTONE_ROW {
                                    if pending_raw.capacity() == 0 {
                                        pending_raw.reserve_exact(
                                            FM_BATCH_REMAP_CHUNK_SIZE.min(header.num_docs),
                                        );
                                    }
                                    pending_raw.push(raw);
                                    if pending_raw.len() >= FM_BATCH_REMAP_CHUNK_SIZE {
                                        let mapped =
                                            remap_row_ids_async(batch.as_ref(), &pending_raw)
                                                .await?;
                                        for addr in mapped.into_iter().flatten() {
                                            if addr != RowAddress::TOMBSTONE_ROW {
                                                push_bounded_row_addr(
                                                    &mut result,
                                                    addr,
                                                    header.num_docs,
                                                );
                                            }
                                        }
                                        pending_raw.clear();
                                    }
                                }
                            }
                        }
                        if seen_docs.all_matched() {
                            break;
                        }
                    }
                }
                sa_cursor = window_end;
            }

            chunk_start = chunk_end;
        }

        if let Some(FmRemapper::Batch(batch)) = fri
            && !pending_raw.is_empty()
        {
            let mapped = remap_row_ids_async(batch.as_ref(), &pending_raw).await?;
            for addr in mapped.into_iter().flatten() {
                if addr != RowAddress::TOMBSTONE_ROW {
                    push_bounded_row_addr(&mut result, addr, header.num_docs);
                }
            }
            pending_raw.clear();
        }

        Ok(result)
    }
}

// ── FMIndexScalarIndex ───────────────────────────────────────────────────────

#[derive(Debug)]
pub struct FMIndexScalarIndex {
    store: Arc<dyn IndexStore>,
    partitions: Arc<[FMIndexPartitionMeta]>,
    total_index_size_bytes: u64,
    fri: Option<FmRemapper>,
    io_parallelism: usize,
    index_cache: WeakLanceCache,
    budget: Arc<FMWorkingSetBudget>,
    /// Optional `(total_bwt_len, total_docs)` summary populated once all partition
    /// headers are observed (e.g. after `prewarm()` or synchronous cache hits), so
    /// direct `statistics()` stays non-blocking on both Moka and QuickCache backends.
    cached_totals: OnceLock<(usize, usize)>,
}

impl DeepSizeOf for FMIndexScalarIndex {
    fn deep_size_of_children(&self, _ctx: &mut lance_core::deepsize::Context) -> usize {
        self.partitions
            .iter()
            .map(FMIndexPartitionMeta::deep_size)
            .sum()
    }
}

fn partition_metadata_usize(metadata: &HashMap<String, String>, key: &str) -> Result<usize> {
    metadata
        .get(key)
        .ok_or_else(|| Error::invalid_input(format!("FMIndex partition is missing {key}")))?
        .parse()
        .map_err(|error| Error::invalid_input(format!("invalid FMIndex {key}: {error}")))
}

impl FMIndexScalarIndex {
    #[inline]
    fn has_batch_remapper(&self) -> bool {
        matches!(self.fri, Some(FmRemapper::Batch(_)))
    }

    async fn load(
        store: Arc<dyn IndexStore>,
        fri: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        Self::load_with_remapper_and_budget(
            store,
            fri.map(FmRemapper::Legacy),
            cache,
            Arc::clone(&GLOBAL_FM_BUDGET),
        )
        .await
    }

    async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        Self::load_with_remapper_and_budget(
            store,
            remapping.map(FmRemapper::Batch),
            cache,
            Arc::clone(&GLOBAL_FM_BUDGET),
        )
        .await
    }

    #[cfg(test)]
    async fn load_with_budget(
        store: Arc<dyn IndexStore>,
        fri: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        budget: Arc<FMWorkingSetBudget>,
    ) -> Result<Arc<Self>> {
        Self::load_with_remapper_and_budget(store, fri.map(FmRemapper::Legacy), cache, budget).await
    }

    async fn load_with_remapper_and_budget(
        store: Arc<dyn IndexStore>,
        fri: Option<FmRemapper>,
        cache: &LanceCache,
        budget: Arc<FMWorkingSetBudget>,
    ) -> Result<Arc<Self>> {
        let mut partitions = store
            .list_files_with_sizes()
            .await?
            .into_iter()
            .filter_map(|file| {
                fmindex_partition_id_from_path(&file.path).map(|id| FMIndexPartitionMeta {
                    id,
                    path: file.path,
                    size_bytes: file.size_bytes,
                })
            })
            .collect::<Vec<_>>();
        if partitions.is_empty() {
            return Err(Error::invalid_input("no FM-Index partition files found"));
        }
        partitions.sort_by_key(|p| p.id);
        let total_index_size_bytes: u64 = partitions.iter().map(|p| p.size_bytes).sum();
        let io_parallelism = store.io_parallelism().max(1);
        Ok(Arc::new(Self {
            store,
            partitions: Arc::from(partitions),
            total_index_size_bytes,
            fri,
            io_parallelism,
            index_cache: WeakLanceCache::from(cache),
            budget,
            cached_totals: OnceLock::new(),
        }))
    }

    async fn load_statistics_from_store(store: &dyn IndexStore) -> Result<serde_json::Value> {
        Self::load_statistics_from_store_with_budget(store, &GLOBAL_FM_BUDGET).await
    }

    async fn load_statistics_from_store_with_budget(
        store: &dyn IndexStore,
        budget: &Arc<FMWorkingSetBudget>,
    ) -> Result<serde_json::Value> {
        let mut partitions = store
            .list_files_with_sizes()
            .await?
            .into_iter()
            .filter_map(|file| {
                fmindex_partition_id_from_path(&file.path)
                    .map(|id| (id, file.path, file.size_bytes))
            })
            .collect::<Vec<_>>();
        if partitions.is_empty() {
            return Err(Error::invalid_input("no FM-Index partition files found"));
        }
        partitions.sort_by_key(|(id, _, _)| *id);
        let num_partitions = partitions.len();
        let total_size_bytes: u64 = partitions.iter().map(|(_, _, sz)| *sz).sum();
        let concurrency = store.io_parallelism().clamp(1, 16).min(num_partitions);

        let (total_bwt_len, total_docs) = futures::stream::iter(partitions)
            .map(|(_, path, size_bytes)| {
                let budget = Arc::clone(budget);
                async move {
                    // Declared first so `reader` (and its file schema metadata) drops before
                    // releasing the working-set permit.
                    let _permit = budget
                        .acquire(FMWorkingSetBudget::metadata_and_doc_map_bytes(
                            size_bytes, 0,
                        ))
                        .await?;
                    let reader = store.open_index_file(&path).await?;
                    let md = &reader.schema().metadata;
                    let row_addrs = md.get("row_ids").ok_or_else(|| {
                        Error::invalid_input(format!("FMIndex partition {path} is missing row_ids"))
                    })?;
                    let num_docs = row_addrs.len() / (2 * size_of::<u64>());
                    let bwt_len = partition_metadata_usize(md, "bwt_len")?;
                    Ok::<_, Error>((bwt_len, num_docs))
                }
            })
            .buffer_unordered(concurrency)
            .try_fold((0usize, 0usize), |(bwt_acc, doc_acc), (bwt, docs)| async move {
                Ok((bwt_acc + bwt, doc_acc + docs))
            })
            .await?;

        Ok(serde_json::json!({
            "type": "Fm",
            "num_partitions": num_partitions,
            "total_size_bytes": total_size_bytes,
            "total_bwt_len": total_bwt_len,
            "total_docs": total_docs,
        }))
    }

    async fn row_addresses(&self, reader: &dyn IndexReader) -> Result<Vec<u64>> {
        let encoded = reader
            .schema()
            .metadata
            .get("row_ids")
            .ok_or_else(|| Error::invalid_input("FMIndex partition is missing row_ids"))?;
        let mut addresses = decode_hex_u64_box(
            encoded,
            "FMIndex partition contains a truncated row address",
        )?
        .into_vec();
        match &self.fri {
            None => {}
            Some(FmRemapper::Legacy(fri)) => {
                for address in &mut addresses {
                    if *address != RowAddress::TOMBSTONE_ROW {
                        *address = fri
                            .remap_row_id(*address)
                            .filter(|&addr| addr != RowAddress::TOMBSTONE_ROW)
                            .unwrap_or(RowAddress::TOMBSTONE_ROW);
                    }
                }
            }
            Some(FmRemapper::Batch(batch)) => {
                let chunk_cap = FM_BATCH_REMAP_CHUNK_SIZE.min(addresses.len());
                let mut live_indices = Vec::with_capacity(chunk_cap);
                let mut live_addrs = Vec::with_capacity(chunk_cap);
                for chunk_start in (0..addresses.len()).step_by(FM_BATCH_REMAP_CHUNK_SIZE) {
                    let chunk_end = (chunk_start + FM_BATCH_REMAP_CHUNK_SIZE).min(addresses.len());
                    live_indices.clear();
                    live_addrs.clear();
                    for (offset, &address) in addresses[chunk_start..chunk_end].iter().enumerate() {
                        if address != RowAddress::TOMBSTONE_ROW {
                            live_indices.push(chunk_start + offset);
                            live_addrs.push(address);
                        }
                    }
                    if !live_addrs.is_empty() {
                        let mapped = remap_row_ids_async(batch.as_ref(), &live_addrs).await?;
                        for (slot, remapped) in live_indices.iter().zip(mapped) {
                            addresses[*slot] = remapped
                                .filter(|&addr| addr != RowAddress::TOMBSTONE_ROW)
                                .unwrap_or(RowAddress::TOMBSTONE_ROW);
                        }
                    }
                }
            }
        }
        Ok(addresses)
    }

    // The suffix array locates documents by slot. Keep the blocks and document
    // offsets intact, changing only the physical address for each slot.
    async fn write_partition_addresses(
        &self,
        source_path: &str,
        dest_path: &str,
        reader: Arc<dyn IndexReader>,
        addresses: &[u64],
        dest: &dyn IndexStore,
    ) -> Result<IndexFile> {
        let addresses = hex_encode(&FMIndex::u64_to_bytes(addresses));
        let metadata = &reader.schema().metadata;
        if metadata.get("row_ids") == Some(&addresses) {
            return self
                .store
                .copy_index_file_to(source_path, dest_path, dest)
                .await;
        }

        let mut metadata = metadata.clone();
        metadata.insert("row_ids".into(), addresses);
        // After a remap this partition no longer represents its training input.
        metadata.remove(FMINDEX_PARTITION_FINGERPRINT_KEY);
        let mut writer = dest.new_index_file(dest_path, BLOCK_SCHEMA.clone()).await?;
        // A row contains at most one 32 KiB block, so each batch has at most
        // 2 MiB of block payload.
        let mut batches = reader.read_record_batch_stream(64, 1).await?;
        while let Some(batch) = batches.try_next().await? {
            writer.write_record_batch(batch).await?;
        }
        writer.finish_with_metadata(metadata).await
    }

    /// Merge independent partitions, optionally adding newly indexed text.
    ///
    /// Filters apply to row addresses. Removed documents retain their positions
    /// as tombstones so suffix-array offsets still resolve to the same document.
    /// This never reads the original text for existing partitions. Progress
    /// reports the build of any new partitions, then counts the source
    /// partitions processed, including partitions dropped by a filter.
    ///
    /// ```no_run
    /// # use lance_index::progress::NoopIndexBuildProgress;
    /// # use lance_index::scalar::{fmindex::FMIndexScalarIndex, IndexStore};
    /// # async fn example(index: &FMIndexScalarIndex, dest: &dyn IndexStore) -> lance_core::Result<()> {
    /// FMIndexScalarIndex::merge_segments(&[index], None, dest, &[None], &NoopIndexBuildProgress).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn merge_segments(
        indices: &[&Self],
        new_data: Option<SendableRecordBatchStream>,
        dest: &dyn IndexStore,
        filters: &[Option<OldIndexDataFilter>],
        progress: &dyn IndexBuildProgress,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("FM index segment merge")?;
        if indices.len() != filters.len() {
            return Err(Error::invalid_input(format!(
                "FMIndex merge requires one filter per index: indices={}, filters={}",
                indices.len(),
                filters.len(),
            )));
        }
        // Train first: the stream writer allocates partition IDs starting at zero.
        let mut files = match new_data {
            Some(data) => write_partitioned_fmindex_stream(data, dest, progress).await?,
            None => Vec::new(),
        };
        let stage = "merge_fmindex_partitions";
        let total = indices
            .iter()
            .map(|index| index.partitions.len() as u64)
            .sum();
        progress
            .stage_start(stage, Some(total), "partitions")
            .await?;
        let mut completed = 0;
        let min_io_parallelism = indices
            .iter()
            .map(|index| index.io_parallelism)
            .min()
            .unwrap_or(1)
            .min(dest.io_parallelism())
            .max(1);
        let concurrency = (min_io_parallelism / 2).max(1).min((total as usize).max(1));
        let read_conc = concurrency;
        let write_conc = concurrency;
        let mut next_part_id = files.len() as u64;
        let mut idx_pos = 0usize;
        let mut part_pos = 0usize;
        let mut readers = FuturesOrdered::new();
        let mut writers = FuturesOrdered::new();

        loop {
            if writers.len() >= write_conc || (readers.is_empty() && !writers.is_empty()) {
                if let Some(write_res) = writers.next().await {
                    if let Some(file) = write_res? {
                        files.push(file);
                    }
                    completed += 1;
                    progress.stage_progress(stage, completed).await?;
                }
                continue;
            }

            while readers.len() < read_conc {
                let next_item = loop {
                    if idx_pos >= indices.len() {
                        break None;
                    }
                    let index = indices[idx_pos];
                    if part_pos < index.partitions.len() {
                        let partition = &index.partitions[part_pos];
                        let filter = filters[idx_pos].as_ref();
                        part_pos += 1;
                        break Some((index, filter, partition));
                    }
                    idx_pos += 1;
                    part_pos = 0;
                };
                let Some((index, filter, partition)) = next_item else {
                    break;
                };
                readers.push_back(async move {
                    let permit = index
                        .budget
                        .acquire(FMWorkingSetBudget::rewrite_reservation_bytes(
                            partition.size_bytes,
                            false,
                            index.has_batch_remapper(),
                        ))
                        .await?;
                    let reader = index.store.open_index_file(&partition.path).await?;
                    let row_addrs = index.row_addresses(reader.as_ref()).await?;
                    let row_addrs = if let Some(filter) = filter {
                        let addresses = arrow_array::UInt64Array::from(row_addrs);
                        let keep = filter.filter_row_ids(&addresses);
                        addresses
                            .values()
                            .iter()
                            .zip(keep.values().iter())
                            .map(|(&addr, keep)| {
                                if keep {
                                    addr
                                } else {
                                    RowAddress::TOMBSTONE_ROW
                                }
                            })
                            .collect()
                    } else {
                        row_addrs
                    };
                    Ok::<_, Error>((permit, index, partition.path.as_str(), reader, row_addrs))
                });
            }

            if readers.is_empty() && writers.is_empty() {
                break;
            }

            let reader_res = if writers.is_empty() {
                readers.next().await
            } else {
                tokio::select! {
                    Some(write_res) = writers.next() => {
                        if let Some(file) = write_res? {
                            files.push(file);
                        }
                        completed += 1;
                        progress.stage_progress(stage, completed).await?;
                        continue;
                    }
                    res = readers.next() => res,
                }
            };

            if let Some(res) = reader_res {
                match res {
                    Ok((permit, index, source_path, reader, row_addrs)) => {
                        let write_job = if row_addrs
                            .iter()
                            .any(|&address| address != RowAddress::TOMBSTONE_ROW)
                        {
                            let dest_path = fmindex_partition_path(next_part_id);
                            next_part_id += 1;
                            Some((permit, index, source_path, dest_path, reader, row_addrs))
                        } else {
                            drop(reader);
                            drop(permit);
                            None
                        };
                        writers.push_back(async move {
                            let Some((_permit, index, source_path, dest_path, reader, row_addrs)) =
                                write_job
                            else {
                                return Ok::<Option<IndexFile>, Error>(None);
                            };
                            index
                                .write_partition_addresses(
                                    source_path,
                                    &dest_path,
                                    reader,
                                    &row_addrs,
                                    dest,
                                )
                                .await
                                .map(Some)
                        });
                    }
                    Err(read_err) => {
                        while let Some(write_res) = writers.next().await {
                            if let Some(file) = write_res? {
                                files.push(file);
                            }
                            completed += 1;
                            progress.stage_progress(stage, completed).await?;
                        }
                        return Err(read_err);
                    }
                }
            }
        }
        if files.is_empty() {
            files.push(write_empty_fmindex_partition(dest).await?);
        }
        progress.stage_complete(stage).await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::FmIndexDetails {})?,
            index_version: FMINDEX_INDEX_VERSION,
            files,
        })
    }

    async fn remap_partition(
        &self,
        partition: &FMIndexPartitionMeta,
        translator: RowAddrTranslatorRef<'_>,
        dest: &dyn IndexStore,
    ) -> Result<Option<IndexFile>> {
        let _permit = self
            .budget
            .acquire(FMWorkingSetBudget::rewrite_reservation_bytes(
                partition.size_bytes,
                true,
                self.has_batch_remapper(),
            ))
            .await?;
        let tombstone = RowAddress::TOMBSTONE_ROW;
        let reader = self.store.open_index_file(&partition.path).await?;
        let stored = self.row_addresses(reader.as_ref()).await?;
        let mapping = translator
            .resolve(
                stored
                    .iter()
                    .copied()
                    .filter(|&address| address != tombstone),
            )
            .await?;
        let addresses = stored
            .iter()
            .map(|&address| {
                if address == tombstone {
                    tombstone
                } else {
                    mapping
                        .get(address)
                        .unwrap_or(Some(address))
                        .unwrap_or(tombstone)
                }
            })
            .collect::<Vec<_>>();
        // Release the per-partition translator map and original row-address buffer
        // before cloning metadata and buffering writes so translation and write peaks
        // do not overlap.
        drop(mapping);
        drop(stored);
        if addresses.iter().all(|&address| address == tombstone) {
            return Ok(None);
        }
        self.write_partition_addresses(&partition.path, &partition.path, reader, &addresses, dest)
            .await
            .map(Some)
    }

    async fn remap_with(
        &self,
        translator: RowAddrTranslatorRef<'_>,
        dest: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("FMIndex remap")?;
        let io_parallelism = self.io_parallelism.min(dest.io_parallelism()).max(1);
        let concurrency = (io_parallelism / 2)
            .max(1)
            .min(self.partitions.len().max(1));
        let mut files = Vec::with_capacity(self.partitions.len());
        let mut stream = futures::stream::iter(0..self.partitions.len())
            .map(|i| self.remap_partition(&self.partitions[i], translator, dest))
            .buffered(concurrency);
        while let Some(res) = stream.next().await {
            if let Some(file) = res? {
                files.push(file);
            }
        }
        if files.is_empty() {
            files.push(write_empty_fmindex_partition(dest).await?);
        }
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::FmIndexDetails {})?,
            index_version: FMINDEX_INDEX_VERSION,
            files,
        })
    }

    async fn load_partition_frags(
        &self,
        partition: &FMIndexPartitionMeta,
    ) -> Result<RoaringBitmap> {
        let reserve = FMWorkingSetBudget::metadata_and_doc_map_bytes(partition.size_bytes, 0)
            .saturating_add(if self.has_batch_remapper() {
                FM_BATCH_REMAP_SCRATCH_BYTES
            } else {
                0
            });
        let _permit = self.budget.acquire(reserve).await?;
        let reader = self.store.open_index_file(&partition.path).await?;
        let mut part_frags = RoaringBitmap::new();
        for address in self.row_addresses(reader.as_ref()).await? {
            if address != RowAddress::TOMBSTONE_ROW {
                part_frags.insert(RowAddress::from(address).fragment_id());
            }
        }
        Ok(part_frags)
    }

    fn partition_parallelism(&self) -> usize {
        self.io_parallelism.clamp(1, self.partitions.len().max(1))
    }

    async fn prewarm_partition(&self, part: &FMIndexPartitionMeta) -> Result<(usize, usize)> {
        // Declared first so Rust drops `reader`, `header`, and all transient guards before
        // releasing the working-set permit (reverse declaration order).
        let _permit = self
            .budget
            .acquire(FMWorkingSetBudget::prewarm_reservation_bytes(
                part.size_bytes,
            ))
            .await?;
        let reader = self.store.open_index_file(&part.path).await?;
        #[cfg(test)]
        let _reader_guard = LiveBytesGuard::new(
            Arc::clone(&self.budget),
            reader
                .schema()
                .metadata
                .iter()
                .map(|(k, v)| k.len() + v.len())
                .sum::<usize>()
                .saturating_mul(2)
                .max(64 * 1024),
        );
        let header = Arc::new(FMPartitionHeader::from_metadata(&reader.schema().metadata)?);
        self.index_cache
            .insert_with_key(
                &FMPartitionHeaderKey {
                    partition_id: part.id,
                },
                Arc::clone(&header),
            )
            .await;

        let doc_map = Arc::new(FMPartitionDocMap::from_metadata(
            &reader.schema().metadata,
            header.bwt_len,
        )?);
        self.index_cache
            .insert_with_key(
                &FMPartitionDocMapKey {
                    partition_id: part.id,
                },
                doc_map,
            )
            .await;

        if header.total_wavelet_rows > 0 {
            let dir_batch = reader
                .read_range(
                    0..header.total_wavelet_rows,
                    Some(&["node_id", "prefix_rank", "bit_len"]),
                )
                .await?;
            let dir = Arc::new(FMPartitionDirectory::from_batch(
                &dir_batch,
                header.num_bwt_nodes,
            )?);
            self.index_cache
                .insert_with_key(
                    &FMPartitionDirectoryKey {
                        partition_id: part.id,
                    },
                    dir,
                )
                .await;

            let chunk_rows = fmindex_prewarm_chunk_rows();
            let chunks: Vec<_> = (0..header.total_wavelet_rows)
                .step_by(chunk_rows)
                .map(|start| (start, (start + chunk_rows).min(header.total_wavelet_rows)))
                .collect();
            let chunk_concurrency = fmindex_prewarm_chunk_concurrency().min(1);
            futures::stream::iter(chunks)
                .map(|(start, end)| {
                    let reader = Arc::clone(&reader);
                    #[cfg(test)]
                    let budget = Arc::clone(&self.budget);
                    async move {
                        #[cfg(test)]
                        let _chunk_guard = LiveBytesGuard::new(
                            budget,
                            (end - start).saturating_mul(BLOCK_BYTES).saturating_mul(2),
                        );
                        let batch = reader.read_range(start..end, Some(&["words"])).await?;
                        Ok::<_, Error>((start, end, batch))
                    }
                })
                .buffer_unordered(chunk_concurrency)
                .try_for_each(|(start, end, batch)| async move {
                    if batch.num_rows() != end - start {
                        return Err(Error::index(format!(
                            "expected {} FM-Index block rows, got {}",
                            end - start,
                            batch.num_rows()
                        )));
                    }
                    let col = words_column(&batch)?;
                    for row in 0..batch.num_rows() {
                        let abs_row = start + row;
                        let key = FMWaveletBlockKey {
                            partition_id: part.id,
                            row: abs_row as u32,
                        };
                        if self.index_cache.try_get_immediate_with_key(&key).is_none() {
                            let block = Arc::new(RankBitVec::decode_words(col.value(row)));
                            self.index_cache.insert_with_key(&key, block).await;
                        }
                    }
                    Ok(())
                })
                .await?;
        }

        if header.num_sa_blocks > 0 {
            let chunk_rows = fmindex_prewarm_chunk_rows();
            for start in (0..header.num_sa_blocks).step_by(chunk_rows) {
                let end = (start + chunk_rows).min(header.num_sa_blocks);
                #[cfg(test)]
                let _chunk_guard = LiveBytesGuard::new(
                    Arc::clone(&self.budget),
                    (end - start).saturating_mul(BLOCK_BYTES).saturating_mul(2),
                );
                let batch = reader
                    .read_range(
                        header.total_wavelet_rows + start..header.total_wavelet_rows + end,
                        Some(&["words"]),
                    )
                    .await?;
                let col = words_column(&batch)?;
                for row in 0..batch.num_rows() {
                    let block_idx = (start + row) as u32;
                    let key = FMSaBlockKey {
                        partition_id: part.id,
                        block_idx,
                    };
                    if self.index_cache.try_get_immediate_with_key(&key).is_none() {
                        let block = Arc::new(FMSaBlock::decode(col.value(row), header.bwt_len));
                        self.index_cache.insert_with_key(&key, block).await;
                    }
                }
            }
        }

        let bwt_len = header.bwt_len;
        let num_docs = header.num_docs;
        Ok((bwt_len, num_docs))
    }

    async fn prewarm_partitions(&self) -> Result<()> {
        if !self.index_cache.is_enabled() {
            return Ok(());
        }
        let totals = futures::stream::iter(0..self.partitions.len())
            .map(|idx| async move { self.prewarm_partition(&self.partitions[idx]).await })
            .buffer_unordered(self.partition_parallelism())
            .try_fold((0usize, 0usize), |(bwt_acc, doc_acc), (bwt, docs)| async move {
                Ok((bwt_acc + bwt, doc_acc + docs))
            })
            .await?;
        let _ = self.cached_totals.set(totals);
        Ok(())
    }

    /// Fast path when every entry required to answer `pattern` on `part` is already
    /// resident in `index_cache`. Returns `Ok(None)` on any cache miss after releasing
    /// the hot-scratch permit so the caller can enter `search_partition_io` cleanly.
    async fn try_search_partition_resident(
        &self,
        part: &FMIndexPartitionMeta,
        pattern: &Arc<[u8]>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<Vec<u64>>> {
        let Some(header) = self
            .index_cache
            .try_get_immediate_with_key(&FMPartitionHeaderKey {
                partition_id: part.id,
            })
        else {
            return Ok(None);
        };
        if pattern.is_empty() || header.bwt_len == 0 || !header.contains_all_pattern_bytes(pattern)
        {
            metrics.record_index_cache_hit();
            return Ok(Some(Vec::new()));
        }

        let last_b = pattern[pattern.len() - 1] as usize;
        let mut lo = header.c_table[last_b];
        let mut hi = header.c_table[last_b + 1];
        if lo >= hi {
            metrics.record_index_cache_hit();
            return Ok(Some(Vec::new()));
        }

        let directory = self
            .index_cache
            .try_get_immediate_with_key(&FMPartitionDirectoryKey {
                partition_id: part.id,
            });
        if pattern.len() > 1 {
            let Some(dir) = directory.as_deref() else {
                return Ok(None);
            };
            for &b in pattern[..pattern.len() - 1].iter().rev() {
                let code = &header.huffman_codes[b as usize];
                if code.length == 0 {
                    metrics.record_index_cache_hit();
                    return Ok(Some(Vec::new()));
                }
                let (mut l, mut h) = (lo, hi);
                for (level, &nid) in code.node_path.iter().enumerate() {
                    let row_l = dir.row_for_rank(nid, l)?;
                    let row_h = dir.row_for_rank(nid, h)?;
                    let blk_l =
                        match row_l {
                            Some(r) => match self.index_cache.try_get_immediate_with_key(
                                &FMWaveletBlockKey {
                                    partition_id: part.id,
                                    row: r as u32,
                                },
                            ) {
                                Some(b) => Some(b),
                                None => return Ok(None),
                            },
                            None => None,
                        };
                    let blk_h =
                        match row_h {
                            Some(r) => match self.index_cache.try_get_immediate_with_key(
                                &FMWaveletBlockKey {
                                    partition_id: part.id,
                                    row: r as u32,
                                },
                            ) {
                                Some(b) => Some(b),
                                None => return Ok(None),
                            },
                            None => None,
                        };
                    let r1_l = dir.rank1_with_block(nid, l, blk_l.as_deref())?;
                    let r1_h = dir.rank1_with_block(nid, h, blk_h.as_deref())?;
                    if (code.bits >> (code.length - 1 - level as u8)) & 1 == 0 {
                        l -= r1_l;
                        h -= r1_h;
                    } else {
                        l = r1_l;
                        h = r1_h;
                    }
                }
                let c = header.c_table[b as usize];
                lo = c + l;
                hi = c + h;
                if lo >= hi {
                    metrics.record_index_cache_hit();
                    return Ok(Some(Vec::new()));
                }
            }
        }

        let Some(doc_map) = self
            .index_cache
            .try_get_immediate_with_key(&FMPartitionDocMapKey {
                partition_id: part.id,
            })
        else {
            return Ok(None);
        };

        let hot_permit = self
            .budget
            .acquire(FMWorkingSetBudget::hot_resident_reservation_bytes(
                header.num_docs,
                header.total_wavelet_rows,
                header.sa_samples_len,
                self.has_batch_remapper(),
            ))
            .await?;

        let located = match &self.fri {
            Some(FmRemapper::Batch(batch)) => {
                // Keep `hot_permit` alive across every locate chunk and async batch
                // translation call; Rust drops it automatically on completion, miss,
                // error, or cancellation.
                let res = try_locate_resident_batch(
                    part.id,
                    &header,
                    directory.as_deref(),
                    &doc_map,
                    &self.index_cache,
                    batch.as_ref(),
                    lo,
                    hi,
                    #[cfg(test)]
                    &self.budget,
                )
                .await?;
                drop(hot_permit);
                res
            }
            None | Some(FmRemapper::Legacy(_)) => {
                let legacy_fri = match &self.fri {
                    Some(FmRemapper::Legacy(fri)) => Some(Arc::clone(fri)),
                    _ => None,
                };
                if hi - lo >= FM_SPAWN_CPU_MIN_OCCURRENCES {
                    let partition_id = part.id;
                    let index_cache = self.index_cache.clone();
                    #[cfg(test)]
                    let budget = Arc::clone(&self.budget);
                    // Move `hot_permit` into the CPU task so cancellation cannot release the
                    // working-set reservation until the last buffer owner drops.
                    spawn_cpu(move || {
                        let _permit = hot_permit;
                        #[cfg(test)]
                        {
                            budget
                                .hot_cpu_offloads
                                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            if let Some((entered, release)) = &budget.cpu_offload_barriers {
                                entered.wait();
                                release.wait();
                            }
                        }
                        try_locate_resident(
                            partition_id,
                            &header,
                            directory.as_deref(),
                            &doc_map,
                            &index_cache,
                            legacy_fri.as_deref(),
                            lo,
                            hi,
                            #[cfg(test)]
                            &budget,
                        )
                    })
                    .await?
                } else {
                    let res = try_locate_resident(
                        part.id,
                        &header,
                        directory.as_deref(),
                        &doc_map,
                        &self.index_cache,
                        legacy_fri.as_deref(),
                        lo,
                        hi,
                        #[cfg(test)]
                        &self.budget,
                    )?;
                    drop(hot_permit);
                    res
                }
            }
        };

        if located.is_some() {
            metrics.record_index_cache_hit();
        }
        Ok(located)
    }

    /// Returns whether `locate_range` should admit newly loaded wavelet/SA/doc-map
    /// blocks for `occurrences` matches into `index_cache`.
    fn should_cache_locate_blocks(&self, occurrences: usize) -> bool {
        if !self.index_cache.is_enabled() {
            return false;
        }
        if occurrences <= FM_SELECTIVE_LOCATE_CACHE_MAX_OCCURRENCES {
            return true;
        }
        match self.index_cache.capacity_bytes() {
            Some(cap) => (self.total_index_size_bytes as usize).saturating_mul(2) <= cap,
            None => true,
        }
    }

    async fn search_partition_io(
        &self,
        part: &FMIndexPartitionMeta,
        pattern: &[u8],
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<u64>> {
        let num_docs_hint = (part.size_bytes as usize / 32).max(PARTITION_SIZE);
        let reserve = FMWorkingSetBudget::io_reservation_bytes(
            part.size_bytes,
            num_docs_hint,
            self.has_batch_remapper(),
        );
        let permit = self.budget.acquire(reserve).await?;
        let mut session = PartitionReadSession::new(
            part,
            self.store.as_ref(),
            &self.index_cache,
            metrics,
            permit,
            #[cfg(test)]
            Arc::clone(&self.budget),
        );

        let header = session.load_header().await?;
        if pattern.is_empty() || header.bwt_len == 0 || !header.contains_all_pattern_bytes(pattern)
        {
            return Ok(Vec::new());
        }

        let last_b = pattern[pattern.len() - 1] as usize;
        let mut lo = header.c_table[last_b];
        let mut hi = header.c_table[last_b + 1];
        if lo >= hi {
            return Ok(Vec::new());
        }

        let mut directory: Option<Arc<FMPartitionDirectory>> = None;
        if pattern.len() > 1 {
            let dir = session.load_directory(&header, true).await?;
            let (next_lo, next_hi) = session
                .backward_search(&header, &dir, pattern, lo, hi)
                .await?;
            lo = next_lo;
            hi = next_hi;
            if lo >= hi {
                return Ok(Vec::new());
            }
            directory = Some(dir);
        }

        let cache_locate_blocks = self.should_cache_locate_blocks(hi - lo);
        session
            .locate_range(
                &header,
                directory,
                self.fri.as_ref(),
                lo,
                hi,
                cache_locate_blocks,
            )
            .await
    }

    async fn search_partition(
        &self,
        part: &FMIndexPartitionMeta,
        pattern: &Arc<[u8]>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<u64>> {
        if let Some(hit) = self
            .try_search_partition_resident(part, pattern, metrics)
            .await?
        {
            return Ok(hit);
        }
        self.search_partition_io(part, pattern.as_ref(), metrics)
            .await
    }

    async fn search_string_contains(
        &self,
        pattern: &str,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        use lance_select::RowAddrTreeMap;

        let needs_recheck = match contains_query_support(pattern) {
            ContainsQuerySupport::Exact => false,
            ContainsQuerySupport::NeedsRecheck => true,
            ContainsQuerySupport::Unsupported => {
                return Err(Error::not_supported(
                    "FM-index cannot search patterns containing NUL bytes; evaluate the predicate against source data",
                ));
            }
        };
        let pattern: Arc<[u8]> = Arc::from(pattern.as_bytes());
        let tree = futures::stream::iter(0..self.partitions.len())
            .map(|idx| {
                let pattern = Arc::clone(&pattern);
                async move {
                    self.search_partition(&self.partitions[idx], &pattern, metrics)
                        .await
                }
            })
            .buffer_unordered(self.partition_parallelism())
            .try_fold(RowAddrTreeMap::new(), |mut tree, row_addrs| async move {
                for row_addr in row_addrs {
                    tree.insert(row_addr);
                }
                Result::Ok(tree)
            })
            .await?;

        let rows = lance_select::NullableRowAddrSet::new(tree, Default::default());
        Ok(if needs_recheck {
            SearchResult::AtMost(rows)
        } else {
            SearchResult::Exact(rows)
        })
    }
}

#[async_trait]
impl Index for FMIndexScalarIndex {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }
    async fn prewarm(&self) -> Result<()> {
        self.prewarm_partitions().await
    }
    fn statistics(&self) -> Result<serde_json::Value> {
        let total_size_bytes: u64 = self.partitions.iter().map(|p| p.size_bytes).sum();
        let totals = if let Some(&cached) = self.cached_totals.get() {
            Some(cached)
        } else {
            let mut total_bwt_len = 0usize;
            let mut total_docs = 0usize;
            let mut all_resident = true;
            for p in self.partitions.iter() {
                if let Some(header) = self
                    .index_cache
                    .try_get_immediate_with_key(&FMPartitionHeaderKey { partition_id: p.id })
                {
                    total_bwt_len += header.bwt_len;
                    total_docs += header.num_docs;
                } else {
                    all_resident = false;
                    break;
                }
            }
            if all_resident {
                let _ = self.cached_totals.set((total_bwt_len, total_docs));
                Some((total_bwt_len, total_docs))
            } else {
                None
            }
        };
        if let Some((total_bwt_len, total_docs)) = totals {
            Ok(serde_json::json!({
                "type": "Fm",
                "num_partitions": self.partitions.len(),
                "total_size_bytes": total_size_bytes,
                "total_bwt_len": total_bwt_len,
                "total_docs": total_docs,
            }))
        } else {
            Ok(serde_json::json!({
                "type": "Fm",
                "num_partitions": self.partitions.len(),
                "total_size_bytes": total_size_bytes,
            }))
        }
    }
    fn index_type(&self) -> IndexType {
        IndexType::Fm
    }
    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let concurrency = self.partition_parallelism();
        let mut frags = RoaringBitmap::new();
        let mut stream = futures::stream::iter(0..self.partitions.len())
            .map(|i| self.load_partition_frags(&self.partitions[i]))
            .buffered(concurrency);
        while let Some(part_frags) = stream.next().await {
            frags |= part_frags?;
        }
        Ok(frags)
    }
}

#[async_trait]
impl ScalarIndex for FMIndexScalarIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let tq = query
            .as_any()
            .downcast_ref::<TextQuery>()
            .ok_or_else(|| Error::invalid_input("Fm only supports TextQuery"))?;
        match tq {
            TextQuery::StringContains(pattern) => {
                self.search_string_contains(pattern, metrics).await
            }
            // Regex queries are routed only to the ngram index (the FM-index's
            // query parser advertises `supports_regex = false`), so this is
            // unreachable in practice; reject it explicitly rather than silently.
            TextQuery::Regex(_) => Err(Error::invalid_input(
                "FMIndex does not support regular expression queries",
            )),
        }
    }

    fn results_are_row_addresses(&self) -> bool {
        true
    }

    fn can_remap(&self) -> bool {
        true
    }

    async fn remap(&self, mapping: &RowAddrRemap, dest: &dyn IndexStore) -> Result<CreatedIndex> {
        self.remap_with(mapping.into(), dest).await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.as_ref(), dest).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("FM index update")?;
        Self::merge_segments(
            &[self],
            Some(new_data),
            dest,
            &[old_data_filter],
            &NoopIndexBuildProgress,
        )
        .await
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(TrainingCriteria::new(TrainingOrdering::None).with_row_addr())
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::Fm))
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

#[derive(Debug)]
struct FMIndexPartitionJob {
    partition_id: u64,
    texts: Vec<(u64, Vec<u8>)>,
}

#[derive(Debug, Clone, Copy)]
struct FMIndexPartitionConfig {
    num_workers: usize,
    max_rows: usize,
    max_bytes: usize,
    queue_size: usize,
    resume_existing: bool,
}

impl FMIndexPartitionConfig {
    fn from_env() -> Self {
        Self {
            num_workers: fmindex_num_workers(),
            max_rows: fmindex_partition_rows(),
            max_bytes: fmindex_partition_bytes(),
            queue_size: fmindex_write_queue_size(),
            resume_existing: fmindex_resume_existing_partitions(),
        }
    }

    fn normalized(self) -> Self {
        Self {
            num_workers: limit_compute_concurrency(self.num_workers.max(1)),
            max_rows: self.max_rows.max(1),
            max_bytes: self.max_bytes.max(1),
            queue_size: self.queue_size.max(1),
            resume_existing: self.resume_existing,
        }
    }
}

async fn write_partitioned_fmindex_stream(
    stream: SendableRecordBatchStream,
    store: &dyn IndexStore,
    progress: &dyn IndexBuildProgress,
) -> Result<Vec<IndexFile>> {
    let stage = "build_fmindex_partitions";
    progress.stage_start(stage, None, "rows").await?;
    let files = write_partitioned_fmindex_stream_with_config(
        stream,
        store,
        FMIndexPartitionConfig::from_env(),
    )
    .await?;
    progress.stage_complete(stage).await?;
    Ok(files)
}

async fn write_partitioned_fmindex_stream_with_config(
    mut stream: SendableRecordBatchStream,
    store: &dyn IndexStore,
    config: FMIndexPartitionConfig,
) -> Result<Vec<IndexFile>> {
    let config = config.normalized();
    log::info!(
        "building FMIndex with {} workers, partition rows {}, partition bytes {}",
        config.num_workers,
        config.max_rows,
        config.max_bytes
    );

    let (sender, receiver): (
        async_channel::Sender<FMIndexPartitionJob>,
        async_channel::Receiver<FMIndexPartitionJob>,
    ) = async_channel::bounded(config.queue_size);
    let store = store.clone_arc();
    let mut completed_files = if config.resume_existing {
        store
            .list_files_with_sizes()
            .await?
            .into_iter()
            .filter_map(|file| fmindex_partition_id_from_path(&file.path).map(|id| (id, file)))
            .collect::<HashMap<_, _>>()
    } else {
        HashMap::new()
    };
    if !completed_files.is_empty() {
        log::info!(
            "resuming FMIndex build with {} existing partition files",
            completed_files.len()
        );
    }
    let mut files = Vec::new();
    let mut worker_tasks = Vec::with_capacity(config.num_workers);
    for _ in 0..config.num_workers {
        let receiver = receiver.clone();
        let store = store.clone();
        worker_tasks.push(lance_core::utils::tokio::spawn(async move {
            let mut files = Vec::new();
            while let Ok(job) = receiver.recv().await {
                files.push(
                    write_fmindex_partition_owned(job.texts, store.clone(), job.partition_id)
                        .await?,
                );
            }
            Result::Ok(files)
        }));
    }
    drop(receiver);

    let producer_result = async {
        let mut partition = Vec::with_capacity(config.max_rows.min(PARTITION_SIZE));
        let mut partition_bytes = 0usize;
        let mut partition_id = 0;

        while let Some(batch) = stream.next().await {
            let batch = batch?;
            // Prefer _rowaddr (global row address) over _rowid to ensure stable,
            // globally unique identifiers across segments.
            let row_addrs: &arrow_array::UInt64Array = batch
                .column_by_name(ROW_ADDR)
                .or_else(|| batch.column_by_name("_rowid"))
                .and_then(|c| c.as_any().downcast_ref())
                .ok_or_else(|| {
                    Error::invalid_input("Fm training data must include _rowaddr or _rowid column")
                })?;
            // Use the named value column; fall back to column(0) for legacy streams
            let value_col = batch
                .column_by_name(VALUE_COLUMN_NAME)
                .unwrap_or_else(|| batch.column(0));
            for i in 0..batch.num_rows() {
                let rid = row_addrs.value(i);
                if let Some(bytes) = extract_sanitized_text_bytes(value_col.as_ref(), i)? {
                    partition_bytes = partition_bytes.saturating_add(bytes.len().saturating_add(1));
                    partition.push((rid, bytes));
                    if fmindex_partition_limit_reached(
                        partition.len(),
                        partition_bytes,
                        config.max_rows,
                        config.max_bytes,
                    ) {
                        finish_fmindex_partition(
                            &sender,
                            store.as_ref(),
                            &mut partition,
                            &mut partition_bytes,
                            partition_id,
                            config.max_rows,
                            &mut FMIndexPartitionResumeState {
                                completed_files: &mut completed_files,
                                output_files: &mut files,
                            },
                        )
                        .await?;
                        partition_id += 1;
                    }
                }
            }
        }

        if !partition.is_empty() {
            finish_fmindex_partition(
                &sender,
                store.as_ref(),
                &mut partition,
                &mut partition_bytes,
                partition_id,
                config.max_rows,
                &mut FMIndexPartitionResumeState {
                    completed_files: &mut completed_files,
                    output_files: &mut files,
                },
            )
            .await?;
        }

        Result::Ok(())
    }
    .await;
    drop(sender);

    let mut worker_error = None;
    for worker_task in worker_tasks {
        match worker_task.await {
            Ok(Ok(worker_files)) => files.extend(worker_files),
            Ok(Err(err)) => {
                if worker_error.is_none() {
                    worker_error = Some(err);
                }
            }
            Err(err) => {
                if worker_error.is_none() {
                    worker_error = Some(Error::execution(format!(
                        "FMIndex partition worker failed: {err}"
                    )));
                }
            }
        }
    }
    if let Some(err) = worker_error {
        return Err(err);
    }
    producer_result?;

    for (partition_id, file) in completed_files.drain() {
        log::info!(
            "deleting stale FMIndex partition {partition_id} from previous build: {}",
            file.path
        );
        store.delete_index_file(&file.path).await?;
    }
    if files.is_empty() {
        return Ok(vec![write_empty_fmindex_partition(store.as_ref()).await?]);
    }

    files.sort_unstable_by_key(|(partition_id, _)| *partition_id);
    let files = files.into_iter().map(|(_, file)| file).collect();

    Ok(files)
}

fn fmindex_partition_limit_reached(
    rows: usize,
    bytes: usize,
    max_rows: usize,
    max_bytes: usize,
) -> bool {
    // Byte limits are soft for a single oversized document because FMIndex
    // partitions cannot split a document without changing search semantics.
    rows >= max_rows || bytes >= max_bytes
}

struct FMIndexPartitionResumeState<'a> {
    completed_files: &'a mut HashMap<u64, IndexFile>,
    output_files: &'a mut Vec<(u64, IndexFile)>,
}

async fn finish_fmindex_partition(
    sender: &async_channel::Sender<FMIndexPartitionJob>,
    store: &dyn IndexStore,
    partition: &mut Vec<(u64, Vec<u8>)>,
    partition_bytes: &mut usize,
    partition_id: u64,
    max_rows: usize,
    resume_state: &mut FMIndexPartitionResumeState<'_>,
) -> Result<()> {
    let texts = std::mem::replace(partition, Vec::with_capacity(max_rows.min(PARTITION_SIZE)));
    *partition_bytes = 0;
    if let Some(file) = resume_state.completed_files.remove(&partition_id) {
        let fingerprint = fmindex_partition_fingerprint(&texts);
        if fmindex_partition_matches(store, &file, &fingerprint).await? {
            resume_state.output_files.push((partition_id, file));
            return Ok(());
        }
        log::info!(
            "rebuilding stale FMIndex partition {partition_id}: {}",
            file.path
        );
        store.delete_index_file(&file.path).await?;
    }
    sender
        .send(FMIndexPartitionJob {
            partition_id,
            texts,
        })
        .await
        .map_err(|err| {
            Error::execution(format!(
                "failed to schedule FMIndex partition {partition_id}: {err}"
            ))
        })
}

fn fmindex_partition_fingerprint(texts: &[(u64, Vec<u8>)]) -> String {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    fn update(hash: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *hash ^= *byte as u64;
            *hash = hash.wrapping_mul(FNV_PRIME);
        }
    }

    let mut hash = FNV_OFFSET;
    update(&mut hash, b"lance-fmindex-partition-v1");
    update(&mut hash, &(texts.len() as u64).to_le_bytes());
    for (row_id, bytes) in texts {
        update(&mut hash, &row_id.to_le_bytes());
        update(&mut hash, &(bytes.len() as u64).to_le_bytes());
        update(&mut hash, bytes);
    }
    format!("{hash:016x}")
}

async fn fmindex_partition_matches(
    store: &dyn IndexStore,
    file: &IndexFile,
    expected_fingerprint: &str,
) -> Result<bool> {
    let reader = store.open_index_file(&file.path).await?;
    let metadata = &reader.schema().metadata;
    Ok(metadata
        .get(FMINDEX_PARTITION_FINGERPRINT_KEY)
        .is_some_and(|fingerprint| fingerprint == expected_fingerprint)
        && FMIndex::huffman_codes_from_metadata(metadata).is_ok())
}

fn sanitize_text_bytes(bytes: &[u8]) -> Vec<u8> {
    bytes
        .iter()
        .map(|&b| {
            if b == SENTINEL_BYTE || b == 0x00 {
                b' '
            } else {
                b
            }
        })
        .collect()
}

fn extract_sanitized_text_bytes(
    array: &dyn arrow_array::Array,
    index: usize,
) -> Result<Option<Vec<u8>>> {
    if array.is_null(index) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8 => Ok(Some(sanitize_text_bytes(
            array
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .unwrap()
                .value(index)
                .as_bytes(),
        ))),
        DataType::LargeUtf8 => Ok(Some(sanitize_text_bytes(
            array
                .as_any()
                .downcast_ref::<arrow_array::LargeStringArray>()
                .unwrap()
                .value(index)
                .as_bytes(),
        ))),
        DataType::Binary => Ok(Some(sanitize_text_bytes(
            array
                .as_any()
                .downcast_ref::<arrow_array::BinaryArray>()
                .unwrap()
                .value(index),
        ))),
        DataType::LargeBinary => Ok(Some(sanitize_text_bytes(
            array
                .as_any()
                .downcast_ref::<arrow_array::LargeBinaryArray>()
                .unwrap()
                .value(index),
        ))),
        _ => Err(Error::invalid_input(format!(
            "Fm does not support data type: {:?}",
            array.data_type()
        ))),
    }
}

#[cfg(test)]
fn extract_text_bytes(array: &dyn arrow_array::Array, index: usize) -> Result<Option<Vec<u8>>> {
    if array.is_null(index) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8 => Ok(Some(
            array
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .unwrap()
                .value(index)
                .as_bytes()
                .to_vec(),
        )),
        DataType::LargeUtf8 => Ok(Some(
            array
                .as_any()
                .downcast_ref::<arrow_array::LargeStringArray>()
                .unwrap()
                .value(index)
                .as_bytes()
                .to_vec(),
        )),
        DataType::Binary => Ok(Some(
            array
                .as_any()
                .downcast_ref::<arrow_array::BinaryArray>()
                .unwrap()
                .value(index)
                .to_vec(),
        )),
        DataType::LargeBinary => Ok(Some(
            array
                .as_any()
                .downcast_ref::<arrow_array::LargeBinaryArray>()
                .unwrap()
                .value(index)
                .to_vec(),
        )),
        _ => Err(Error::invalid_input(format!(
            "Fm does not support data type: {:?}",
            array.data_type()
        ))),
    }
}

fn hex_encode(data: &[u8]) -> String {
    data.iter().map(|b| format!("{b:02x}")).collect()
}
fn hex_decode(s: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return Err(Error::invalid_input("invalid hex length"));
    }
    (0..s.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&s[i..i + 2], 16)
                .map_err(|e| Error::invalid_input(format!("invalid hex: {e}")))
        })
        .collect()
}

/// Write an FM-Index partition to storage.
///
/// Layout:
///   - Wavelet block rows (BWT nodes)
///   - SA sample blocks (packed u64 in LargeBinary)
///   - Metadata: c_table, huffman_codes, tree_topology, row_ids, doc_start_positions
async fn write_fmindex(
    fm: &FMIndex,
    store: &dyn IndexStore,
    filename: &str,
    partition_fingerprint: Option<&str>,
) -> Result<IndexFile> {
    let schema = BLOCK_SCHEMA.clone();

    let mut writer = store.new_index_file(filename, schema.clone()).await?;

    // 1. Wavelet blocks
    let wb = fm.build_wavelet_batch()?;
    let nw = wb.num_rows();
    writer.write_record_batch(wb).await?;

    // 2. SA samples packed as binary blocks
    let u64s_per_block = BLOCK_WORDS; // 4096 u64s per block = 32KB
    let mut sa_nid = Vec::new();
    let mut sa_bid = Vec::new();
    let mut sa_words: Vec<Vec<u8>> = Vec::new();
    let mut sa_pr = Vec::new();
    let mut sa_bl = Vec::new();
    for (bi, chunk) in fm.sa_samples.chunks(u64s_per_block).enumerate() {
        sa_nid.push(u32::MAX);
        sa_bid.push(bi as u32);
        sa_words.push(FMIndex::u64_to_bytes(chunk));
        sa_pr.push(0u64);
        sa_bl.push(fm.sa_samples.len() as u64);
    }
    let num_sa_blocks = sa_nid.len();
    if num_sa_blocks > 0 {
        let refs: Vec<&[u8]> = sa_words.iter().map(|v| v.as_slice()).collect();
        writer
            .write_record_batch(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(arrow_array::UInt32Array::from(sa_nid)),
                    Arc::new(arrow_array::UInt32Array::from(sa_bid)),
                    Arc::new(arrow_array::LargeBinaryArray::from(refs)),
                    Arc::new(arrow_array::UInt64Array::from(sa_pr)),
                    Arc::new(arrow_array::UInt64Array::from(sa_bl)),
                ],
            )?)
            .await?;
    }

    // Metadata
    let mut metadata = HashMap::new();
    metadata.insert("num_bwt_nodes".into(), fm.wavelet.nodes.len().to_string());
    metadata.insert("bwt_len".into(), fm.wavelet.len.to_string());
    metadata.insert("num_sa_blocks".into(), num_sa_blocks.to_string());
    metadata.insert("sa_samples_len".into(), fm.sa_samples.len().to_string());
    metadata.insert("total_wavelet_rows".into(), nw.to_string());
    metadata.insert("sa_sample_rate".into(), SA_SAMPLE_RATE.to_string());
    metadata.insert("alphabet_size".into(), fm.alphabet_size.to_string());
    if let Some(fingerprint) = partition_fingerprint {
        metadata.insert(
            FMINDEX_PARTITION_FINGERPRINT_KEY.into(),
            fingerprint.to_string(),
        );
    }
    metadata.insert("c_table".into(), hex_encode(&fm.serialize_c_table()));
    metadata.insert(
        "huffman_codes".into(),
        hex_encode(&fm.serialize_huffman_codes()),
    );
    metadata.insert(
        "tree_topology".into(),
        hex_encode(&fm.serialize_tree_topology()),
    );
    // row_ids in metadata (10K × 8 = 80KB per partition — small)
    let row_ids_bytes: Vec<u8> = fm.row_ids.iter().flat_map(|&v| v.to_le_bytes()).collect();
    metadata.insert("row_ids".into(), hex_encode(&row_ids_bytes));
    // doc_start_positions in metadata (10K × 8 = 80KB per partition — small)
    let doc_starts_bytes: Vec<u8> = fm
        .doc_start_positions
        .iter()
        .flat_map(|&v| v.to_le_bytes())
        .collect();
    metadata.insert("doc_start_positions".into(), hex_encode(&doc_starts_bytes));

    writer.finish_with_metadata(metadata).await
}

#[cfg(test)]
async fn write_partitioned_fmindex(
    texts: &[(u64, Vec<u8>)],
    store: &dyn IndexStore,
) -> Result<Vec<IndexFile>> {
    if texts.is_empty() {
        return Ok(vec![write_empty_fmindex_partition(store).await?]);
    }
    let mut files = Vec::new();
    for (pid, chunk) in texts.chunks(PARTITION_SIZE).enumerate() {
        files.push(write_fmindex_partition(chunk, store, pid as u64).await?);
    }
    Ok(files)
}

#[cfg(test)]
async fn write_fmindex_partition(
    texts: &[(u64, Vec<u8>)],
    store: &dyn IndexStore,
    partition_id: u64,
) -> Result<IndexFile> {
    let fingerprint = fmindex_partition_fingerprint(texts);
    let refs: Vec<(u64, &[u8])> = texts.iter().map(|(id, t)| (*id, t.as_slice())).collect();
    let fm = FMIndex::build(&refs)?;
    write_fmindex(
        &fm,
        store,
        &fmindex_partition_path(partition_id),
        Some(&fingerprint),
    )
    .await
}

async fn write_fmindex_partition_owned(
    texts: Vec<(u64, Vec<u8>)>,
    store: Arc<dyn IndexStore>,
    partition_id: u64,
) -> Result<(u64, IndexFile)> {
    let fingerprint = fmindex_partition_fingerprint(&texts);
    let fm = spawn_cpu(move || {
        let refs: Vec<(u64, &[u8])> = texts.iter().map(|(id, t)| (*id, t.as_slice())).collect();
        FMIndex::build(&refs)
    })
    .await?;
    let file = write_fmindex(
        &fm,
        store.as_ref(),
        &fmindex_partition_path(partition_id),
        Some(&fingerprint),
    )
    .await?;
    Ok((partition_id, file))
}

async fn write_empty_fmindex_partition(store: &dyn IndexStore) -> Result<IndexFile> {
    let fm = FMIndex::build(&[])?;
    let fingerprint = fmindex_partition_fingerprint(&[]);
    write_fmindex(&fm, store, &fmindex_partition_path(0), Some(&fingerprint)).await
}

// ── Plugin ───────────────────────────────────────────────────────────────────

#[derive(Debug, Default)]
pub struct FMIndexPlugin;

#[async_trait]
impl BasicTrainer for FMIndexPlugin {
    fn new_training_request(
        &self,
        _params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        match field.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {}
            _ => {
                return Err(Error::invalid_input(format!(
                    "FM-Index does not support {:?}",
                    field.data_type()
                )));
            }
        }
        Ok(Box::new(DefaultTrainingRequest::new(
            TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
        )))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        store: &dyn IndexStore,
        _req: Box<dyn TrainingRequest>,
        _fids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("fmindex trainer")?;
        let files = write_partitioned_fmindex_stream(data, store, progress.as_ref()).await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::FmIndexDetails {}).unwrap(),
            index_version: FMINDEX_INDEX_VERSION,
            files,
        })
    }
}

#[async_trait]
impl ScalarIndexPlugin for FMIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "Fm"
    }
    fn provides_exact_answer(&self) -> bool {
        // Patterns containing spaces can match NUL values normalized during indexing.
        false
    }
    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        FMINDEX_INDEX_VERSION
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(0)
    }

    fn supports_eager_remap(&self) -> bool {
        true
    }

    fn supports_merge(&self) -> bool {
        true
    }

    fn supports_staged_v0_translation(&self) -> bool {
        true
    }

    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    fn old_data_address_domain(&self, _reference_index: &dyn ScalarIndex) -> bool {
        true
    }
    fn new_query_parser(
        &self,
        index_name: String,
        _details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(
            TextQueryParser::new(
                index_name,
                self.name().to_string(),
                // needs_recheck: exactness is determined for each pattern below.
                false,
                // supports_regex: regex acceleration is only implemented for ngram.
                false,
                // min_contains_chars: the FM-index can match any non-empty needle.
                0,
            )
            .with_contains_query_support(contains_query_support),
        ))
    }
    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(state) = cache.get_with_key(&FMIndexStateKey).await else {
            return Ok(None);
        };
        Ok(Some(state.reconstruct(
            index_store,
            frag_reuse_index,
            cache,
        )))
    }

    async fn put_in_cache(
        &self,
        _index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        cache
            .insert_with_key(
                &FMIndexStateKey,
                Arc::new(FMIndexState::from_index(index.as_ref())?),
            )
            .await;
        Ok(())
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let state = cache
            .get_or_insert_with_key(FMIndexStateKey, || async {
                FMIndexState::from_index(load.await?.as_ref())
            })
            .await?;
        Ok(state.reconstruct(index_store, frag_reuse_index, cache))
    }

    async fn load_index(
        &self,
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
        _index_version: u32,
        fri: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let _ = details.to_msg::<pb::FmIndexDetails>().unwrap_or_default();
        Ok(FMIndexScalarIndex::load(store, fri, cache).await? as Arc<dyn ScalarIndex>)
    }

    async fn load_index_with_remapping(
        &self,
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
        _index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        if remapping.is_some() {
            check_batch_remapping_entry()?;
        }
        let _ = details.to_msg::<pb::FmIndexDetails>().unwrap_or_default();
        Ok(
            FMIndexScalarIndex::load_with_remapping(store, remapping, cache).await?
                as Arc<dyn ScalarIndex>,
        )
    }

    fn rebind_with_remapping(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        check_batch_remapping_entry()?;
        let fm = index
            .as_any()
            .downcast_ref::<FMIndexScalarIndex>()
            .ok_or_else(|| Error::internal("cached FM index has an unexpected type"))?;
        let io_parallelism = index_store.io_parallelism().max(1);
        Ok(Some(Arc::new(FMIndexScalarIndex {
            store: index_store,
            partitions: Arc::clone(&fm.partitions),
            total_index_size_bytes: fm.total_index_size_bytes,
            fri: remapping.map(FmRemapper::Batch),
            io_parallelism,
            index_cache: fm.index_cache.clone(),
            budget: Arc::clone(&fm.budget),
            cached_totals: OnceLock::new(),
        }) as Arc<dyn ScalarIndex>))
    }

    fn rebind_with_remapping_and_cache(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        check_batch_remapping_entry()?;
        let fm = index
            .as_any()
            .downcast_ref::<FMIndexScalarIndex>()
            .ok_or_else(|| Error::internal("cached FM index has an unexpected type"))?;
        let io_parallelism = index_store.io_parallelism().max(1);
        Ok(Some(Arc::new(FMIndexScalarIndex {
            store: index_store,
            partitions: Arc::clone(&fm.partitions),
            total_index_size_bytes: fm.total_index_size_bytes,
            fri: remapping.map(FmRemapper::Batch),
            io_parallelism,
            index_cache: WeakLanceCache::from(cache),
            budget: Arc::clone(&fm.budget),
            cached_totals: OnceLock::new(),
        }) as Arc<dyn ScalarIndex>))
    }
    async fn load_statistics(
        &self,
        store: Arc<dyn IndexStore>,
        _: &prost_types::Any,
    ) -> Result<Option<serde_json::Value>> {
        Ok(Some(
            FMIndexScalarIndex::load_statistics_from_store(store.as_ref()).await?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{BinaryArray, LargeBinaryArray, LargeStringArray, StringArray, UInt64Array};
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use lance_core::utils::tokio::with_compute_concurrency;
    use lance_core::{ROW_ADDR, cache::LanceCache};
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use std::{num::NonZeroUsize, sync::Arc};

    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::lookup_test_util::CompactedToFragmentOne;
    use crate::scalar::registry::BasicTrainer;

    #[derive(Debug, Clone)]
    struct FailNewFileStore {
        inner: Arc<dyn IndexStore>,
    }

    impl DeepSizeOf for FailNewFileStore {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for FailNewFileStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(self.clone())
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
            })
        }

        async fn new_index_file(
            &self,
            _name: &str,
            _schema: Arc<arrow_schema::Schema>,
        ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
            Err(Error::execution(
                "injected FMIndex write failure".to_string(),
            ))
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn crate::scalar::IndexReader>> {
            self.inner.open_index_file(name).await
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    async fn loaded_wavelet_blocks(index: &FMIndexScalarIndex) -> usize {
        let mut loaded = 0usize;
        for p in index.partitions.iter() {
            let Some(header) = index
                .index_cache
                .get_with_key(&FMPartitionHeaderKey { partition_id: p.id })
                .await
            else {
                continue;
            };
            for row in 0..header.total_wavelet_rows {
                if index
                    .index_cache
                    .get_with_key(&FMWaveletBlockKey {
                        partition_id: p.id,
                        row: row as u32,
                    })
                    .await
                    .is_some()
                {
                    loaded += 1;
                }
            }
        }
        loaded
    }

    async fn total_wavelet_blocks(index: &FMIndexScalarIndex) -> usize {
        let mut total = 0usize;
        for p in index.partitions.iter() {
            if let Some(header) = index
                .index_cache
                .get_with_key(&FMPartitionHeaderKey { partition_id: p.id })
                .await
            {
                total += header.total_wavelet_rows;
            }
        }
        total
    }

    #[test]
    fn test_index_size_ratio() {
        let docs: Vec<Vec<u8>> = (0..200)
            .map(|i| {
                format!(
                    "document {} with enough text to test size ratio properly end",
                    i
                )
                .into_bytes()
            })
            .collect();
        let texts: Vec<(u64, &[u8])> = docs
            .iter()
            .enumerate()
            .map(|(i, d)| (i as u64, d.as_slice()))
            .collect();
        let fm = FMIndex::build(&texts).unwrap();

        let text_size: usize = docs.iter().map(|d| d.len()).sum();
        let wavelet_size = fm.wavelet.deep_size();
        let sa_size = fm.sa_samples.len() * 8;
        let total = wavelet_size + sa_size;

        let ratio = total as f64 / text_size as f64;
        assert!(
            ratio < 1.5,
            "index should be much smaller than text, got ratio={ratio:.2}"
        );
    }

    #[test]
    fn test_fm_huffman_code_width() {
        // One ASCII document plus the terminator and separator gives F1..F34.
        // Use the histogram directly to avoid building a 14 MiB suffix array.
        let mut freq = [0u64; 256];
        freq[0] = 1;
        freq[SENTINEL_BYTE as usize] = 1;
        let (mut a, mut b) = (1, 1);
        for weight in &mut freq[65..97] {
            (a, b) = (b, a + b);
            *weight = b;
        }
        assert_eq!(HuffNode::build(&freq).depth(), 33);

        let (codes, children) = HuffmanWaveletTree::build_codes(freq);
        for (byte, code) in codes.iter().enumerate() {
            if freq[byte] == 0 {
                continue;
            }
            assert!(u32::from(code.length) <= u32::BITS);
            assert_eq!(code.node_path.len(), usize::from(code.length));
            let mut child = &WaveletChild::Node(0);
            for (&node, shift) in code.node_path.iter().zip((0..code.length).rev()) {
                assert!(matches!(child, WaveletChild::Node(id) if *id == node));
                let (left, right) = &children[node];
                child = if (code.bits >> shift) & 1 == 0 {
                    left
                } else {
                    right
                };
            }
            assert!(matches!(child, WaveletChild::Leaf(b) if *b as usize == byte));
        }
    }

    #[tokio::test]
    async fn test_reject_truncated_huffman_code() {
        let mut fm = FMIndex::build(&[(0, b"abc")]).unwrap();
        let code = &mut fm.wavelet.codes[0];
        code.length = 33;
        code.node_path.resize(33, 0);
        let tempdir = tempfile::tempdir().unwrap();
        let store = LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path()).unwrap(),
            Arc::new(LanceCache::no_cache()),
        );
        let file = write_fmindex(&fm, &store, &fmindex_partition_path(0), Some("same-input"))
            .await
            .unwrap();
        let reader = store.open_index_file(&file.path).await.unwrap();
        let err = FMPartitionHeader::from_metadata(&reader.schema().metadata).unwrap_err();
        assert!(err.to_string().contains("Huffman code length 33"));
        assert!(
            !fmindex_partition_matches(&store, &file, "same-input")
                .await
                .unwrap()
        );
    }

    #[test]
    fn test_serialization_roundtrip() {
        let texts: Vec<(u64, &[u8])> = vec![
            (10, b"alpha beta gamma"),
            (20, b"beta gamma delta"),
            (30, b"gamma delta epsilon"),
        ];
        let fm = FMIndex::build(&texts).unwrap();

        // Test huffman codes roundtrip
        let hc_bytes = fm.serialize_huffman_codes();
        let hc = FMIndex::deserialize_huffman_codes(&mut hc_bytes.as_slice()).unwrap();
        for (i, (loaded, original)) in hc.iter().zip(fm.wavelet.codes.iter()).enumerate() {
            assert_eq!(loaded.bits, original.bits, "bits mismatch at {i}");
            assert_eq!(loaded.length, original.length, "length mismatch at {i}");
            assert_eq!(loaded.node_path, original.node_path, "path mismatch at {i}");
        }

        // Test tree topology roundtrip
        let topo_bytes = fm.serialize_tree_topology();
        let topo = FMIndex::deserialize_tree_topology(&topo_bytes);
        assert_eq!(topo.len(), fm.wavelet.children.len());

        // Test c_table roundtrip
        let ct_bytes = fm.serialize_c_table();
        let ct = FMIndex::deserialize_c_table(&ct_bytes);
        assert_eq!(ct, fm.c_table);
    }

    #[test]
    fn test_hex_roundtrip() {
        let data = vec![0u8, 1, 127, 255, 42];
        let encoded = hex_encode(&data);
        let decoded = hex_decode(&encoded).unwrap();
        assert_eq!(data, decoded);
    }

    #[test]
    fn test_partition_limit_reached_by_rows_or_bytes() {
        assert!(fmindex_partition_limit_reached(10, 5, 10, 100));
        assert!(fmindex_partition_limit_reached(3, 100, 10, 100));
        assert!(!fmindex_partition_limit_reached(3, 99, 10, 100));
    }

    #[test]
    fn test_large_sa_sampling() {
        // Test with enough documents to have multiple SA sample points
        let docs: Vec<Vec<u8>> = (0..50)
            .map(|i| {
                format!(
                    "document number {} with lots of text to ensure we have enough bytes for multiple SA samples across the suffix array positions",
                    i
                )
                .into_bytes()
            })
            .collect();
        let texts: Vec<(u64, &[u8])> = docs
            .iter()
            .enumerate()
            .map(|(i, d)| (i as u64, d.as_slice()))
            .collect();
        let fm = FMIndex::build(&texts).unwrap();

        assert!(fm.sa_samples.len() > 1, "should have multiple SA samples");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_write_and_load_roundtrip() {
        let texts: Vec<(u64, &[u8])> = vec![
            (0, b"hello world foo bar"),
            (1, b"hello rust baz qux"),
            (2, b"goodbye world quux"),
        ];
        let fm = FMIndex::build(&texts).unwrap();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        // Write
        write_fmindex(&fm, store.as_ref(), &fmindex_partition_path(0), None)
            .await
            .unwrap();

        // Load
        let index = FMIndexScalarIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();

        // Verify search results match
        let SearchResult::Exact(r) = index
            .search(
                &TextQuery::StringContains("hello".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert!(r.selected(0));
        assert!(r.selected(1));
        assert!(!r.selected(2));

        let SearchResult::Exact(r) = index
            .search(
                &TextQuery::StringContains("world".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert!(r.selected(0));
        assert!(!r.selected(1));
        assert!(r.selected(2));

        let SearchResult::Exact(r) = index
            .search(
                &TextQuery::StringContains("xyz".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(r.len(), Some(0));
    }

    #[tokio::test]
    async fn test_merge_preserves_live_partition_positions() {
        #[derive(Debug, Default)]
        struct MergeProgress(std::sync::Mutex<Vec<(&'static str, u64)>>);

        #[async_trait]
        impl IndexBuildProgress for MergeProgress {
            async fn stage_start(&self, stage: &str, total: Option<u64>, unit: &str) -> Result<()> {
                assert_eq!(stage, "merge_fmindex_partitions");
                assert_eq!(unit, "partitions");
                self.0.lock().unwrap().push(("start", total.unwrap()));
                Ok(())
            }

            async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()> {
                assert_eq!(stage, "merge_fmindex_partitions");
                self.0.lock().unwrap().push(("progress", completed));
                Ok(())
            }

            async fn stage_complete(&self, stage: &str) -> Result<()> {
                assert_eq!(stage, "merge_fmindex_partitions");
                self.0.lock().unwrap().push(("complete", 0));
                Ok(())
            }
        }

        let tempdir = tempfile::tempdir().unwrap();
        let store = |name: &str| {
            Arc::new(LanceIndexStore::new(
                Arc::new(Storage::local()),
                Path::from_filesystem_path(tempdir.path())
                    .unwrap()
                    .join(name),
                Arc::new(LanceCache::no_cache()),
            ))
        };
        let first = store("first");
        let second = store("second");
        for (dest, texts) in [
            (
                &first,
                vec![
                    (0, b"alpha needle".as_slice()),
                    (1, b"beta needle".as_slice()),
                    (2, b"gamma needle".as_slice()),
                ],
            ),
            (&second, vec![(3, b"delta needle".as_slice())]),
        ] {
            write_fmindex(
                &FMIndex::build(&texts).unwrap(),
                dest.as_ref(),
                &fmindex_partition_path(0),
                None,
            )
            .await
            .unwrap();
        }
        write_fmindex(
            &FMIndex::build(&[(4, b"retired needle")]).unwrap(),
            first.as_ref(),
            &fmindex_partition_path(1),
            None,
        )
        .await
        .unwrap();
        let first = FMIndexScalarIndex::load(first, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let second = FMIndexScalarIndex::load(second, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let merged_store = store("merged");
        let filter = OldIndexDataFilter::RowIds([0, 2].into_iter().collect());
        let progress = MergeProgress::default();
        let created = FMIndexScalarIndex::merge_segments(
            &[&first, &second],
            None,
            merged_store.as_ref(),
            &[Some(filter), None],
            &progress,
        )
        .await
        .unwrap();
        assert_eq!(
            progress.0.into_inner().unwrap(),
            [
                ("start", 3),
                ("progress", 1),
                ("progress", 2),
                ("progress", 3),
                ("complete", 0)
            ]
        );
        assert_eq!(
            created
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            ["part_0_fm.lance", "part_1_fm.lance"],
            "the empty partition must be discarded and the live partitions renumbered"
        );
        assert_eq!(loaded_wavelet_blocks(&first).await, 0);
        assert_eq!(loaded_wavelet_blocks(&second).await, 0);
        let merged = FMIndexScalarIndex::load(merged_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        for (pattern, ids) in [("needle", vec![0, 2, 3]), ("beta", vec![])] {
            let result = merged
                .search(
                    &TextQuery::StringContains(pattern.into()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap();
            assert_eq!(
                result,
                SearchResult::exact(ids.into_iter().collect::<lance_select::RowAddrTreeMap>()),
                "pattern={pattern}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_partitioned_write_and_load() {
        let docs: Vec<Vec<u8>> = (0..30)
            .map(|i| format!("document {i} hello world test data").into_bytes())
            .collect();
        let texts: Vec<(u64, Vec<u8>)> = docs
            .into_iter()
            .enumerate()
            .map(|(i, d)| (i as u64, d))
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        write_partitioned_fmindex(&texts, store.as_ref())
            .await
            .unwrap();

        let index = FMIndexScalarIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();

        // Search across partitions
        let r = index
            .search(
                &TextQuery::StringContains("hello world".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::AtMost(set) => {
                assert_eq!(set.len(), Some(30));
            }
            _ => panic!("expected candidate result"),
        }

        let r = index
            .search(
                &TextQuery::StringContains("document 15".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::AtMost(set) => {
                assert_eq!(set.len(), Some(1));
            }
            _ => panic!("expected candidate result"),
        }

        let r = index
            .search(
                &TextQuery::StringContains("nonexistent".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::Exact(set) => {
                assert_eq!(set.len(), Some(0));
            }
            _ => panic!("expected exact result"),
        }
    }

    #[rstest::rstest]
    #[case::no_deletions(vec![])]
    #[case::middle_deleted(vec![1])]
    #[case::all_deleted(vec![0, 1, 2, 3])]
    #[tokio::test]
    async fn test_load_remaps_positional_row_addresses(
        #[case] deleted: Vec<u64>,
        #[values(false, true)] is_prewarmed: bool,
    ) {
        let tempdir = tempfile::tempdir().unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path()).unwrap(),
            Arc::new(LanceCache::no_cache()),
        ));
        let texts: Vec<(u64, &[u8])> = vec![
            (0, b"alpha needle"),
            (1, b"beta needle"),
            (2, b"gamma needle needle"),
            (3, b"delta needle"),
        ];
        for (id, texts) in texts.chunks(3).enumerate() {
            write_fmindex(
                &FMIndex::build(texts).unwrap(),
                store.as_ref(),
                &fmindex_partition_path(id as u64),
                None,
            )
            .await
            .unwrap();
        }
        let remapper = Arc::new(CompactedToFragmentOne {
            deleted: deleted.into_iter().collect(),
        });
        let index =
            FMIndexScalarIndex::load(store, Some(remapper.clone()), &LanceCache::no_cache())
                .await
                .unwrap();
        if is_prewarmed {
            index.prewarm().await.unwrap();
        }

        for pattern in ["needle", "alpha", "beta", "gamma", "delta", "absent"] {
            let expected: lance_select::RowAddrTreeMap = texts
                .iter()
                .filter(|(_, text)| text.windows(pattern.len()).any(|w| w == pattern.as_bytes()))
                .filter_map(|(row_id, _)| remapper.remap_row_id(*row_id))
                .collect();
            let result = index
                .search(
                    &TextQuery::StringContains(pattern.to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap();
            let SearchResult::Exact(rows) = result else {
                panic!("expected exact result");
            };
            assert_eq!(rows.selected_rows(), &expected, "{pattern}");
        }
        let expected_fragments: RoaringBitmap = if remapper.deleted.len() == texts.len() {
            RoaringBitmap::new()
        } else {
            [1].into_iter().collect()
        };
        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            expected_fragments
        );
    }

    #[tokio::test]
    async fn test_fmindex_remap_writes_physical_addresses() {
        let dir = tempfile::tempdir().unwrap();
        let root = Path::from_filesystem_path(dir.path()).unwrap();
        let storage = Arc::new(Storage::local());
        let make_store = |subdir| {
            LanceIndexStore::new(
                Arc::clone(&storage),
                root.clone().join(subdir),
                Arc::new(LanceCache::with_capacity(1024 * 1024)),
            )
        };
        let source = make_store("source");
        let dest = Arc::new(make_store("remapped"));
        let docs: [(u64, &[u8]); 5] = [
            (0, b"alpha"),
            (1, b"beta"),
            (2, b"gamma"),
            (3, b"delta"),
            (4, b"epsilon"),
        ];
        let mut file_sizes = HashMap::new();
        for (id, docs) in [&docs[..3], &docs[3..4], &docs[4..]]
            .into_iter()
            .enumerate()
        {
            let file = write_fmindex(
                &FMIndex::build(docs).unwrap(),
                &source,
                &fmindex_partition_path(id as u64),
                None,
            )
            .await
            .unwrap();
            file_sizes.insert(file.path, file.size_bytes);
        }
        // A cached footer lets us distinguish block reads from metadata reads.
        let source = Arc::new(source.with_file_sizes(file_sizes));
        for id in 0..3 {
            source
                .open_index_file(&fmindex_partition_path(id))
                .await
                .unwrap();
        }
        storage.io_stats_incremental();
        let fm = FMIndexScalarIndex::load(source, None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(storage.io_stats_incremental().read_bytes, 0);
        let alpha = u64::from(RowAddress::new_from_parts(10, 0));
        let gamma = u64::from(RowAddress::new_from_parts(10, 1));
        let mapping = RowAddrRemap::direct(HashMap::from([
            (0, Some(alpha)),
            (1, None),
            (2, Some(gamma)),
            (3, None),
        ]));
        let created = fm.remap(&mapping, dest.as_ref()).await.unwrap();
        assert_eq!(created.files.len(), 2);
        assert_eq!(loaded_wavelet_blocks(&fm).await, 0);
        let remapped = FMIndexScalarIndex::load(dest, None, &LanceCache::no_cache())
            .await
            .unwrap();
        for (pattern, address) in [
            ("alpha", Some(alpha)),
            ("beta", None),
            ("gamma", Some(gamma)),
            ("delta", None),
            ("epsilon", Some(4)),
        ] {
            let SearchResult::Exact(rows) = remapped
                .search(
                    &TextQuery::StringContains(pattern.into()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact result for {pattern}");
            };
            let expected: lance_select::RowAddrTreeMap = address.into_iter().collect();
            assert_eq!(rows.selected_rows(), &expected, "{pattern}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_public_prewarm_loads_lazy_blocks() {
        let docs: Vec<Vec<u8>> = (0..30)
            .map(|i| format!("document {i} hello world test data").into_bytes())
            .collect();
        let texts: Vec<(u64, Vec<u8>)> = docs
            .into_iter()
            .enumerate()
            .map(|(i, d)| (i as u64, d))
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let storage = Arc::new(Storage::local());
        let store = Arc::new(LanceIndexStore::new(
            Arc::clone(&storage),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        write_partitioned_fmindex(&texts, store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let index = FMIndexScalarIndex::load(store, None, &cache).await.unwrap();
        assert_eq!(loaded_wavelet_blocks(index.as_ref()).await, 0);

        index.prewarm().await.unwrap();
        let total_blocks = total_wavelet_blocks(index.as_ref()).await;
        assert!(total_blocks > 0);
        assert_eq!(loaded_wavelet_blocks(index.as_ref()).await, total_blocks);

        // Once prewarmed in cache, search must serve completely from RAM with 0 Storage reads.
        storage.io_stats_incremental();
        let r = index
            .search(
                &TextQuery::StringContains("hello world".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(storage.io_stats_incremental().read_bytes, 0);
        match r {
            SearchResult::AtMost(set) => {
                assert_eq!(set.len(), Some(30));
            }
            _ => panic!("expected candidate result"),
        }
        assert_eq!(loaded_wavelet_blocks(index.as_ref()).await, total_blocks);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_lazy_rank_terminal_block_boundary() {
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "words",
            DataType::LargeBinary,
            false,
        )]));
        let words = vec![0x5555_5555_5555_5555; BLOCK_WORDS];
        let bytes = FMIndex::u64_to_bytes(&words);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from(vec![bytes.as_slice()]))],
        )
        .unwrap();
        let mut writer = store.new_index_file("rank.lance", schema).await.unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();

        let reader = store.open_index_file("rank.lance").await.unwrap();
        let loaded = reader.read_range(0..1, Some(&["words"])).await.unwrap();
        let block = RankBitVec::decode_words(words_column(&loaded).unwrap().value(0));
        let directory = FMPartitionDirectory {
            node_offsets: Box::new([0]),
            node_block_counts: Box::new([1]),
            node_bit_lens: Box::new([BLOCK_BITS]),
            prefix_ranks: Box::new([0]),
        };

        assert_eq!(directory.row_for_rank(0, BLOCK_BITS).unwrap(), Some(0));
        for pos in [
            0,
            1,
            63,
            64,
            SUPERBLOCK_BITS - 1,
            SUPERBLOCK_BITS,
            SUPERBLOCK_BITS + 1,
            BLOCK_BITS - 1,
            BLOCK_BITS,
        ] {
            let needed = directory.row_for_rank(0, pos).unwrap();
            let blk = needed.map(|_| &block);
            let r1 = directory.rank1_with_block(0, pos, blk).unwrap();
            assert_eq!(r1, pos.div_ceil(2), "pos={pos}");
            assert_eq!(pos - r1, pos / 2, "pos={pos}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_contains_search_does_not_full_prewarm_partitions() {
        let docs: Vec<Vec<u8>> = (0..30)
            .map(|i| format!("document {i} hello world test data").into_bytes())
            .collect();
        let texts: Vec<(u64, Vec<u8>)> = docs
            .into_iter()
            .enumerate()
            .map(|(i, d)| (i as u64, d))
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        write_partitioned_fmindex(&texts, store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let index = FMIndexScalarIndex::load(store, None, &cache).await.unwrap();
        assert_eq!(loaded_wavelet_blocks(index.as_ref()).await, 0);

        let r = index
            .search(
                &TextQuery::StringContains("document 15".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::AtMost(set) => {
                assert_eq!(set.len(), Some(1));
            }
            _ => panic!("expected candidate result"),
        }

        // Only accessed blocks are cached — not the entire wavelet tree.
        let total = total_wavelet_blocks(index.as_ref()).await;
        let loaded = loaded_wavelet_blocks(index.as_ref()).await;
        assert!(total > 0);
        assert!(
            loaded < total,
            "search should cache only accessed blocks (loaded={loaded}, total={total})"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_plugin_train_and_load() {
        let docs = vec!["hello world", "hello rust", "goodbye world", "hello\0world"];
        let row_addrs: Vec<u64> = vec![0, 1, 2, 3];
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(
                crate::scalar::registry::VALUE_COLUMN_NAME,
                DataType::Utf8,
                false,
            ),
            arrow_schema::Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(docs)),
                Arc::new(UInt64Array::from(row_addrs)),
            ],
        )
        .unwrap();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let req = FMIndexPlugin
            .new_training_request("", &arrow_schema::Field::new("val", DataType::Utf8, false))
            .unwrap();
        let created = FMIndexPlugin
            .train_index(
                Box::pin(stream),
                store.as_ref(),
                req,
                None,
                Arc::new(crate::progress::NoopIndexBuildProgress),
            )
            .await
            .unwrap();

        let index = FMIndexPlugin
            .load_index(
                store,
                &created.index_details,
                0,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        assert!(!FMIndexPlugin.provides_exact_answer());
        for is_prewarmed in [false, true] {
            if is_prewarmed {
                index.prewarm().await.unwrap();
            }

            let result = index
                .search(
                    &TextQuery::StringContains("hello".to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap();
            let SearchResult::Exact(rows) = result else {
                panic!("expected exact result for a pattern without spaces");
            };
            assert_eq!(rows.len(), Some(3));

            let result = index
                .search(
                    &TextQuery::StringContains("hello world".to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap();
            let SearchResult::AtMost(rows) = result else {
                panic!("expected candidates for a pattern containing spaces");
            };
            assert_eq!(rows.len(), Some(2));
            assert!(rows.selected(0));
            assert!(rows.selected(3));
        }

        let error = index
            .search(
                &TextQuery::StringContains("hello\0world".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("patterns containing NUL bytes"));
    }

    #[rstest::rstest]
    #[case::default(None)]
    #[case::single_worker(Some(NonZeroUsize::new(1).unwrap()))]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_stream_train_splits_partition_by_bytes(
        #[case] concurrency: Option<NonZeroUsize>,
    ) {
        let docs = vec!["abcd", "efgh", "ijkl"];
        let row_addrs: Vec<u64> = vec![0, 1, 2];
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(
                crate::scalar::registry::VALUE_COLUMN_NAME,
                DataType::Utf8,
                false,
            ),
            arrow_schema::Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(docs)),
                Arc::new(UInt64Array::from(row_addrs)),
            ],
        )
        .unwrap();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = RecordBatchStreamAdapter::new(schema, stream::iter(vec![Ok(batch)]));
        let config = FMIndexPartitionConfig {
            num_workers: 2,
            max_rows: 100,
            max_bytes: 5,
            queue_size: 1,
            resume_existing: false,
        };
        let build = Box::pin(write_partitioned_fmindex_stream_with_config(
            Box::pin(stream),
            store.as_ref(),
            config,
        ));
        let files = if let Some(concurrency) = concurrency {
            with_compute_concurrency(concurrency, async {
                assert_eq!(config.normalized().num_workers, 1);
                build.await
            })
            .await
        } else {
            build.await
        }
        .unwrap();
        assert_eq!(config.normalized().num_workers, 2);

        assert_eq!(files.len(), 3);
        assert_eq!(files[0].path, fmindex_partition_path(0));
        assert_eq!(files[1].path, fmindex_partition_path(1));
        assert_eq!(files[2].path, fmindex_partition_path(2));

        let index = FMIndexScalarIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let r = index
            .search(
                &TextQuery::StringContains("efgh".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::Exact(set) => {
                assert_eq!(set.len(), Some(1));
            }
            _ => panic!("expected exact result"),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_stream_train_resumes_existing_partitions() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(
                crate::scalar::registry::VALUE_COLUMN_NAME,
                DataType::Utf8,
                false,
            ),
            arrow_schema::Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        let first_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["first partition"])),
                Arc::new(UInt64Array::from(vec![0])),
            ],
        )
        .unwrap();
        let first_stream =
            RecordBatchStreamAdapter::new(schema.clone(), stream::iter(vec![Ok(first_batch)]));
        let first_files = write_partitioned_fmindex_stream_with_config(
            Box::pin(first_stream),
            store.as_ref(),
            FMIndexPartitionConfig {
                num_workers: 1,
                max_rows: 1,
                max_bytes: 1024,
                queue_size: 1,
                resume_existing: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(first_files.len(), 1);
        assert_eq!(first_files[0].path, fmindex_partition_path(0));

        let resumed_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    "first partition",
                    "second partition",
                ])),
                Arc::new(UInt64Array::from(vec![0, 1])),
            ],
        )
        .unwrap();
        let resumed_stream =
            RecordBatchStreamAdapter::new(schema.clone(), stream::iter(vec![Ok(resumed_batch)]));
        let resumed_files = write_partitioned_fmindex_stream_with_config(
            Box::pin(resumed_stream),
            store.as_ref(),
            FMIndexPartitionConfig {
                num_workers: 1,
                max_rows: 1,
                max_bytes: 1024,
                queue_size: 1,
                resume_existing: true,
            },
        )
        .await
        .unwrap();

        let resumed_paths = resumed_files
            .iter()
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            resumed_paths,
            vec![fmindex_partition_path(0), fmindex_partition_path(1)]
        );

        let index = FMIndexScalarIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let r = index
            .search(
                &TextQuery::StringContains("partition".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::Exact(set) => {
                assert_eq!(set.len(), Some(2));
            }
            _ => panic!("expected exact result"),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_stream_train_rebuilds_stale_resume_partitions() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(
                crate::scalar::registry::VALUE_COLUMN_NAME,
                DataType::Utf8,
                false,
            ),
            arrow_schema::Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        let stale_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["stale zero", "stale one"])),
                Arc::new(UInt64Array::from(vec![0, 1])),
            ],
        )
        .unwrap();
        let stale_stream =
            RecordBatchStreamAdapter::new(schema.clone(), stream::iter(vec![Ok(stale_batch)]));
        write_partitioned_fmindex_stream_with_config(
            Box::pin(stale_stream),
            store.as_ref(),
            FMIndexPartitionConfig {
                num_workers: 1,
                max_rows: 1,
                max_bytes: 1024,
                queue_size: 1,
                resume_existing: false,
            },
        )
        .await
        .unwrap();

        let fresh_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["fresh zero"])),
                Arc::new(UInt64Array::from(vec![0])),
            ],
        )
        .unwrap();
        let fresh_stream =
            RecordBatchStreamAdapter::new(schema.clone(), stream::iter(vec![Ok(fresh_batch)]));
        let fresh_files = write_partitioned_fmindex_stream_with_config(
            Box::pin(fresh_stream),
            store.as_ref(),
            FMIndexPartitionConfig {
                num_workers: 1,
                max_rows: 10,
                max_bytes: 1024,
                queue_size: 1,
                resume_existing: true,
            },
        )
        .await
        .unwrap();

        assert_eq!(fresh_files.len(), 1);
        assert_eq!(fresh_files[0].path, fmindex_partition_path(0));
        let remaining_paths = store
            .list_files_with_sizes()
            .await
            .unwrap()
            .iter()
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        assert_eq!(remaining_paths, vec![fmindex_partition_path(0)]);

        let index = FMIndexScalarIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let r = index
            .search(
                &TextQuery::StringContains("fresh zero".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::AtMost(set) => assert_eq!(set.len(), Some(1)),
            _ => panic!("expected candidate result"),
        }

        let r = index
            .search(
                &TextQuery::StringContains("stale one".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::AtMost(set) => assert_eq!(set.len(), Some(0)),
            _ => panic!("expected candidate result"),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_stream_train_propagates_worker_write_error() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(
                crate::scalar::registry::VALUE_COLUMN_NAME,
                DataType::Utf8,
                false,
            ),
            arrow_schema::Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["hello"])),
                Arc::new(UInt64Array::from(vec![0])),
            ],
        )
        .unwrap();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let inner = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        )) as Arc<dyn IndexStore>;
        let store = FailNewFileStore { inner };

        let stream = RecordBatchStreamAdapter::new(schema, stream::iter(vec![Ok(batch)]));
        let err = write_partitioned_fmindex_stream_with_config(
            Box::pin(stream),
            &store,
            FMIndexPartitionConfig {
                num_workers: 1,
                max_rows: 1,
                max_bytes: 1024,
                queue_size: 1,
                resume_existing: false,
            },
        )
        .await
        .unwrap_err();

        assert!(format!("{err}").contains("injected FMIndex write failure"));
    }

    #[tokio::test]
    async fn test_fail_new_file_store_with_io_priority_preserves_failure() {
        // `with_io_priority` re-wraps in `FailNewFileStore`, so the reprioritized
        // store must keep injecting the `new_index_file` failure.
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let inner = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        )) as Arc<dyn IndexStore>;
        let store = FailNewFileStore { inner };

        let reprioritized = store.with_io_priority(7);

        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "x",
            DataType::UInt64,
            false,
        )]));
        let err = reprioritized
            .new_index_file("test", schema)
            .await
            .err()
            .expect("new_index_file should fail");
        assert!(format!("{err}").contains("injected FMIndex write failure"));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_plugin_train_streams_multiple_partitions() {
        fn training_batch(
            schema: Arc<arrow_schema::Schema>,
            start: usize,
            len: usize,
        ) -> RecordBatch {
            let docs = vec!["x"; len];
            let row_addrs: Vec<u64> = (start..start + len).map(|i| i as u64).collect();
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from(docs)),
                    Arc::new(UInt64Array::from(row_addrs)),
                ],
            )
            .unwrap()
        }

        let total_rows = PARTITION_SIZE + 5;
        let first_batch_rows = PARTITION_SIZE - 3;
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new(
                crate::scalar::registry::VALUE_COLUMN_NAME,
                DataType::Utf8,
                false,
            ),
            arrow_schema::Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batches = vec![
            Ok(training_batch(schema.clone(), 0, first_batch_rows)),
            Ok(training_batch(
                schema.clone(),
                first_batch_rows,
                total_rows - first_batch_rows,
            )),
        ];

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = RecordBatchStreamAdapter::new(schema, stream::iter(batches));
        let req = FMIndexPlugin
            .new_training_request("", &arrow_schema::Field::new("val", DataType::Utf8, false))
            .unwrap();
        let created = FMIndexPlugin
            .train_index(
                Box::pin(stream),
                store.as_ref(),
                req,
                None,
                Arc::new(crate::progress::NoopIndexBuildProgress),
            )
            .await
            .unwrap();

        assert_eq!(created.files.len(), 2);
        assert_eq!(created.files[0].path, fmindex_partition_path(0));
        assert_eq!(created.files[1].path, fmindex_partition_path(1));

        let index = FMIndexPlugin
            .load_index(
                store,
                &created.index_details,
                0,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let r = index
            .search(
                &TextQuery::StringContains("x".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match r {
            SearchResult::Exact(set) => {
                assert_eq!(set.len(), Some(total_rows as u64));
            }
            _ => panic!("expected exact result"),
        }
    }

    #[test]
    fn test_build_wavelet_batch() {
        let texts: Vec<(u64, &[u8])> = vec![(0, b"hello world"), (1, b"test data")];
        let fm = FMIndex::build(&texts).unwrap();
        let batch = fm.build_wavelet_batch().unwrap();
        assert!(batch.num_rows() > 0);
        assert_eq!(batch.num_columns(), 5);
    }

    #[test]
    fn test_extract_text_bytes_types() {
        let utf8 = StringArray::from(vec!["hello"]);
        assert_eq!(
            extract_text_bytes(&utf8, 0).unwrap(),
            Some(b"hello".to_vec())
        );

        let large_utf8 = LargeStringArray::from(vec!["world"]);
        assert_eq!(
            extract_text_bytes(&large_utf8, 0).unwrap(),
            Some(b"world".to_vec())
        );

        let binary = BinaryArray::from(vec![b"bytes" as &[u8]]);
        assert_eq!(
            extract_text_bytes(&binary, 0).unwrap(),
            Some(b"bytes".to_vec())
        );
        let binary_with_sentinels = BinaryArray::from(vec![b"a\xFFb\0c" as &[u8]]);
        assert_eq!(
            extract_sanitized_text_bytes(&binary_with_sentinels, 0).unwrap(),
            Some(b"a b c".to_vec())
        );

        let large_binary = LargeBinaryArray::from(vec![b"large" as &[u8]]);
        assert_eq!(
            extract_text_bytes(&large_binary, 0).unwrap(),
            Some(b"large".to_vec())
        );

        // Null handling
        let nullable = StringArray::from(vec![None::<&str>]);
        assert_eq!(extract_text_bytes(&nullable, 0).unwrap(), None);
    }

    #[test]
    fn test_fmindex_statistics() {
        // Independent OS-thread watchdog ensures synchronous `statistics()` on a
        // `CurrentThread` runtime with disabled caches cannot deadlock the ScanScheduler.
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let docs: Vec<Vec<u8>> = (0..10).map(|i| format!("doc {i}").into_bytes()).collect();
                let texts: Vec<(u64, Vec<u8>)> = docs
                    .into_iter()
                    .enumerate()
                    .map(|(i, d)| (i as u64, d))
                    .collect();

                let tempdir = tempfile::tempdir().unwrap();
                let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
                let store = Arc::new(LanceIndexStore::new(
                    Arc::new(Storage::local()),
                    index_dir,
                    Arc::new(LanceCache::no_cache()),
                ));

                write_partitioned_fmindex(&texts, store.as_ref())
                    .await
                    .unwrap();

                let details = prost_types::Any::from_msg(&pb::FmIndexDetails {}).unwrap();
                let async_stats = FMIndexPlugin
                    .load_statistics(Arc::clone(&store) as Arc<dyn IndexStore>, &details)
                    .await
                    .unwrap()
                    .expect("FMIndexPlugin::load_statistics must return Some");
                assert_eq!(async_stats["type"], "Fm");
                assert_eq!(async_stats["num_partitions"], 1);
                assert_eq!(async_stats["total_docs"], 10);
                assert!(async_stats["total_bwt_len"].as_u64().unwrap() > 0);

                // Direct cold synchronous `statistics()` must return without blocking/deadlocking.
                let cold_index = FMIndexScalarIndex::load(
                    Arc::clone(&store) as Arc<dyn IndexStore>,
                    None,
                    &LanceCache::no_cache(),
                )
                .await
                .unwrap();
                let cold_stats = cold_index.statistics().unwrap();
                assert_eq!(cold_stats["type"], "Fm");
                assert_eq!(cold_stats["num_partitions"], 1);
                assert!(cold_stats["total_size_bytes"].as_u64().unwrap() > 0);

                // Once headers are cached, synchronous `statistics()` also includes exact totals.
                let cache = LanceCache::with_capacity(64 * 1024 * 1024);
                let warm_index = FMIndexScalarIndex::load(store, None, &cache).await.unwrap();
                warm_index.prewarm().await.unwrap();
                let warm_stats = warm_index.statistics().unwrap();
                assert_eq!(warm_stats["type"], "Fm");
                assert_eq!(warm_stats["total_docs"], 10);
                assert!(warm_stats["total_bwt_len"].as_u64().unwrap() > 0);
            });
            let _ = tx.send(());
        });

        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("test_fmindex_statistics timed out (possible CurrentThread deadlock)");
        worker.join().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_locate_exceeds_sa_sample_rate_steps_regression() {
        // Gate 1 R1 #1 regression: searching "g" starts at SA row 18 and reaches
        // sampled SA row 32 after 38 LF steps (> SA_SAMPLE_RATE = 32).
        let texts: Vec<(u64, Vec<u8>)> = vec![
            (0, b"a".to_vec()),
            (1, b"the quick brown fox jumps over the lazy dog".to_vec()),
        ];

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&texts, store.as_ref())
            .await
            .unwrap();

        for use_cache in [false, true] {
            let cache = if use_cache {
                LanceCache::with_capacity(16 * 1024 * 1024)
            } else {
                LanceCache::no_cache()
            };
            let index =
                FMIndexScalarIndex::load(Arc::clone(&store) as Arc<dyn IndexStore>, None, &cache)
                    .await
                    .unwrap();
            for pass in 0..2 {
                if use_cache && pass == 1 {
                    index.prewarm().await.unwrap();
                }
                let SearchResult::Exact(rows) = index
                    .search(
                        &TextQuery::StringContains("g".to_string()),
                        &crate::metrics::NoOpMetricsCollector,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("expected exact result");
                };
                assert_eq!(rows.len(), Some(1), "use_cache={use_cache}, pass={pass}");
                assert!(rows.selected(1), "must locate doc 1 after 38 LF steps");
                assert!(!rows.selected(0));
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_store_rewrap_hits_shared_index_cache() {
        // ENT-5259 regression: Sophon PE wraps Storage per ExecutePlan request.
        // Re-opening via FMIndexPlugin with a distinct Arc<Storage> must reuse
        // the cached FMIndexState and partition entries with 0 Storage reads.
        let docs: Vec<(u64, Vec<u8>)> = (0..100)
            .map(|i| {
                (
                    i as u64,
                    format!("article {i} mentions Svalbard archipelago").into_bytes(),
                )
            })
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let writer_store = LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        write_partitioned_fmindex(&docs, &writer_store)
            .await
            .unwrap();

        let details = prost_types::Any::from_msg(&pb::FmIndexDetails {}).unwrap();
        for use_quick_cache in [false, true] {
            let index_cache = if use_quick_cache {
                LanceCache::with_backend(Arc::new(
                    lance_core::cache::QuickCacheBackend::with_capacity(64 * 1024 * 1024),
                ))
            } else {
                LanceCache::with_capacity(64 * 1024 * 1024)
            };

            let os1 = Arc::new(Storage::local());
            let store1: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
                Arc::clone(&os1),
                index_dir.clone(),
                Arc::new(LanceCache::no_cache()),
            ));
            let idx1 = FMIndexPlugin
                .get_or_insert_in_cache(
                    Arc::clone(&store1),
                    None,
                    &index_cache,
                    Box::pin(FMIndexPlugin.load_index(
                        Arc::clone(&store1),
                        &details,
                        FMINDEX_INDEX_VERSION,
                        None,
                        &index_cache,
                    )),
                )
                .await
                .unwrap();
            let SearchResult::Exact(r1) = idx1
                .search(
                    &TextQuery::StringContains("Svalbard".to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact result");
            };
            assert_eq!(r1.len(), Some(100));

            // Second request uses a brand-new Arc<Storage> (Arc::ptr_eq == false).
            let os2 = Arc::new(Storage::local());
            assert!(!Arc::ptr_eq(&os1, &os2));
            let store2: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
                Arc::clone(&os2),
                index_dir.clone(),
                Arc::new(LanceCache::no_cache()),
            ));
            os2.io_stats_incremental();
            let idx2 = FMIndexPlugin
                .get_or_insert_in_cache(
                    Arc::clone(&store2),
                    None,
                    &index_cache,
                    Box::pin(async { panic!("rewrapped Storage must hit FMIndexState cache") }),
                )
                .await
                .unwrap();
            let SearchResult::Exact(r2) = idx2
                .search(
                    &TextQuery::StringContains("Svalbard".to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact result");
            };
            assert_eq!(r2.len(), Some(100));
            let stats = os2.io_stats_incremental();
            assert_eq!(
                stats.read_iops, 0,
                "rewrapped hot search (quick_cache={use_quick_cache}) must perform 0 Storage reads, got {stats:?}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_absent_byte_and_lazy_sa_skip_unnecessary_reads() {
        let docs: Vec<(u64, Vec<u8>)> = (0..200)
            .map(|i| {
                (
                    i as u64,
                    format!("lowercase alpha beta gamma {i}").into_bytes(),
                )
            })
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let storage = Arc::new(Storage::local());
        let store = Arc::new(LanceIndexStore::new(
            Arc::clone(&storage),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let index = FMIndexScalarIndex::load(store, None, &cache).await.unwrap();

        // Pattern with 'Z' (absent from c_table) should short-circuit after loading header only:
        // no directory, no wavelet blocks, no SA blocks, no doc map cached.
        let SearchResult::Exact(r) = index
            .search(
                &TextQuery::StringContains("Zebra".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(r.len(), Some(0));
        assert!(
            cache
                .get_with_key(&FMPartitionHeaderKey { partition_id: 0 })
                .await
                .is_some()
        );
        assert!(
            cache
                .get_with_key(&FMPartitionDirectoryKey { partition_id: 0 })
                .await
                .is_none(),
            "absent-byte short-circuit must skip directory and wavelet reads"
        );
        assert!(
            cache
                .get_with_key(&FMSaBlockKey {
                    partition_id: 0,
                    block_idx: 0
                })
                .await
                .is_none()
        );

        // Pattern whose bytes all exist ("alpa") but does not occur must NOT load SA or doc map.
        let SearchResult::Exact(r) = index
            .search(
                &TextQuery::StringContains("alpa".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(r.len(), Some(0));
        assert!(
            cache
                .get_with_key(&FMPartitionDirectoryKey { partition_id: 0 })
                .await
                .is_some(),
            "existing-byte pattern must load directory for backward search"
        );
        assert!(
            cache
                .get_with_key(&FMSaBlockKey {
                    partition_id: 0,
                    block_idx: 0
                })
                .await
                .is_none(),
            "non-matching partition must not load SA sample blocks"
        );
        assert!(
            cache
                .get_with_key(&FMPartitionDocMapKey { partition_id: 0 })
                .await
                .is_none(),
            "non-matching partition must not decode doc map"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_high_frequency_single_byte_chunked_locate_parity() {
        // Generate > LOCATE_CHUNK_SIZE (4096) occurrences of 'e' across 300 docs to exercise
        // multi-chunk locate AND full-partition short-circuit.
        let docs: Vec<(u64, Vec<u8>)> = (0..300)
            .map(|i| {
                let text = if i % 10 == 0 {
                    format!("doc {i} without fifth glyph")
                } else {
                    format!("doc {i} {}", "eeeeeeeeeeeeeeeeeeee ".repeat(2))
                };
                (i as u64, text.into_bytes())
            })
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let expected: lance_select::RowAddrTreeMap = docs
            .iter()
            .filter(|(_, d)| d.contains(&b'e'))
            .map(|(id, _)| *id)
            .collect();
        assert_eq!(expected.row_addrs().unwrap().count(), 270);

        for cache in [
            LanceCache::no_cache(),
            LanceCache::with_capacity(64 * 1024 * 1024),
        ] {
            let index =
                FMIndexScalarIndex::load(Arc::clone(&store) as Arc<dyn IndexStore>, None, &cache)
                    .await
                    .unwrap();
            for _ in 0..2 {
                let SearchResult::Exact(rows) = index
                    .search(
                        &TextQuery::StringContains("e".to_string()),
                        &crate::metrics::NoOpMetricsCollector,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("expected exact result");
                };
                assert_eq!(rows.selected_rows(), &expected);
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_working_set_budget_multi_segment_concurrent_and_cancellation() {
        // Gate 2 Item #1 verification: enforce bounded live bytes + permit accounting across
        // multiple segments, concurrent searches, concurrent prewarm, high-frequency 1-byte
        // queries, and future cancellation.
        let tempdir = tempfile::tempdir().unwrap();
        let root = Path::from_filesystem_path(tempdir.path()).unwrap();
        let storage = Arc::new(Storage::local());

        let budget_bytes = 16 * 1024 * 1024;
        let budget = Arc::new(FMWorkingSetBudget::new(budget_bytes));
        let mut indices = Vec::new();
        for seg in 0..3u64 {
            let store = Arc::new(LanceIndexStore::new(
                Arc::clone(&storage),
                root.clone().join(format!("seg_{seg}")),
                Arc::new(LanceCache::no_cache()),
            ));
            let mut texts = Vec::new();
            for p in 0..3u64 {
                let part_texts: Vec<(u64, Vec<u8>)> = (0..120)
                    .map(|i| {
                        let id = seg * 10_000 + p * 1_000 + i;
                        (
                            id,
                            format!("segment {seg} part {p} doc {i} eeeeeeeeee needle_{seg}")
                                .into_bytes(),
                        )
                    })
                    .collect();
                write_fmindex_partition(&part_texts, store.as_ref(), p)
                    .await
                    .unwrap();
                texts.extend(part_texts);
            }
            let cache = LanceCache::with_capacity(4 * 1024 * 1024);
            let idx =
                FMIndexScalarIndex::load_with_budget(store, None, &cache, Arc::clone(&budget))
                    .await
                    .unwrap();
            indices.push((idx, cache, texts.len() as u64));
        }

        // Launch concurrent searches + prewarms across all 3 segments sharing one budget.
        let mut handles = Vec::new();
        for (seg_idx, (idx, _, total_docs)) in indices.iter().enumerate() {
            let idx_search = Arc::clone(idx);
            let expected_docs = *total_docs;
            handles.push(tokio::spawn(async move {
                for pat in ["e", "needle", "absent_zzz"] {
                    let SearchResult::Exact(rows) = idx_search
                        .search(
                            &TextQuery::StringContains(pat.to_string()),
                            &crate::metrics::NoOpMetricsCollector,
                        )
                        .await
                        .unwrap()
                    else {
                        panic!("expected exact result");
                    };
                    if pat == "e" || pat == "needle" {
                        assert_eq!(rows.len(), Some(expected_docs));
                    } else {
                        assert_eq!(rows.len(), Some(0));
                    }
                }
            }));
            let idx_prewarm = Arc::clone(idx);
            handles.push(tokio::spawn(async move {
                idx_prewarm.prewarm().await.unwrap();
            }));
            // Exercise cancellation safety by aborting an extra concurrent search task.
            let idx_cancel = Arc::clone(idx);
            let cancel_handle = tokio::spawn(async move {
                let _ = idx_cancel
                    .search(
                        &TextQuery::StringContains(format!("needle_{seg_idx}")),
                        &crate::metrics::NoOpMetricsCollector,
                    )
                    .await;
            });
            tokio::task::yield_now().await;
            cancel_handle.abort();
            let _ = cancel_handle.await;
        }

        for h in handles {
            h.await.unwrap();
        }
        // Allow any detached spawn_cpu task from aborted future to drop its Arc<BudgetPermit>.
        for _ in 0..1000 {
            if budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
                && budget.live_bytes.load(std::sync::atomic::Ordering::SeqCst) == 0
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let peak_live = budget
            .peak_live_bytes
            .load(std::sync::atomic::Ordering::SeqCst);
        let peak_permits = budget
            .peak_permits_in_use
            .load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            peak_live <= budget_bytes,
            "peak live bytes {peak_live} exceeded budget {budget_bytes}"
        );
        assert!(
            peak_permits <= budget.max_permits as usize,
            "peak permits {peak_permits} exceeded max {}",
            budget.max_permits
        );
        assert_eq!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "permits leaked after completion/cancellation"
        );
        assert_eq!(
            budget.live_bytes.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "live bytes leaked after completion/cancellation"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_fri_remapping_isolated_with_shared_raw_doc_map_cache() {
        let tempdir = tempfile::tempdir().unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path()).unwrap(),
            Arc::new(LanceCache::no_cache()),
        ));
        let texts: Vec<(u64, &[u8])> = vec![(0, b"alpha needle"), (1, b"beta needle")];
        write_fmindex(
            &FMIndex::build(&texts).unwrap(),
            store.as_ref(),
            &fmindex_partition_path(0),
            None,
        )
        .await
        .unwrap();

        let shared_cache = LanceCache::with_capacity(16 * 1024 * 1024);
        let remapper_a = Arc::new(CompactedToFragmentOne {
            deleted: [0].into_iter().collect(),
        });
        let remapper_b = Arc::new(CompactedToFragmentOne {
            deleted: [1].into_iter().collect(),
        });

        let idx_a = FMIndexScalarIndex::load(
            Arc::clone(&store) as Arc<dyn IndexStore>,
            Some(remapper_a.clone()),
            &shared_cache,
        )
        .await
        .unwrap();
        let idx_b = FMIndexScalarIndex::load(store, Some(remapper_b.clone()), &shared_cache)
            .await
            .unwrap();

        let SearchResult::Exact(rows_a) = idx_a
            .search(
                &TextQuery::StringContains("needle".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        let expected_a: lance_select::RowAddrTreeMap =
            remapper_a.remap_row_id(1).into_iter().collect();
        assert_eq!(rows_a.selected_rows(), &expected_a);

        let SearchResult::Exact(rows_b) = idx_b
            .search(
                &TextQuery::StringContains("needle".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        let expected_b: lance_select::RowAddrTreeMap =
            remapper_b.remap_row_id(0).into_iter().collect();
        assert_eq!(rows_b.selected_rows(), &expected_b);
    }

    #[test]
    fn test_fm_cache_codec_roundtrips() {
        fn roundtrip<T: CacheCodecImpl + 'static>(val: &T) -> T {
            let mut buf = Vec::new();
            let mut writer = CacheEntryWriter::new(&mut buf);
            val.serialize(&mut writer).unwrap();
            let bytes = bytes::Bytes::from(buf);
            let mut reader = CacheEntryReader::new(&bytes, 0, T::CURRENT_VERSION);
            T::deserialize(&mut reader).unwrap()
        }

        let state = FMIndexState {
            partitions: Arc::from(vec![
                FMIndexPartitionMeta {
                    id: 0,
                    path: "part_0_fm.lance".to_string(),
                    size_bytes: 12345,
                },
                FMIndexPartitionMeta {
                    id: 1,
                    path: "part_1_fm.lance".to_string(),
                    size_bytes: 67890,
                },
            ]),
        };
        let rt_state = roundtrip(&state);
        assert_eq!(rt_state.partitions.as_ref(), state.partitions.as_ref());

        let fm = FMIndex::build(&[(10, b"hello world"), (20, b"rust fmindex")]).unwrap();
        let header = FMPartitionHeader {
            num_bwt_nodes: fm.wavelet.nodes.len(),
            bwt_len: fm.wavelet.len,
            num_docs: fm.row_ids.len(),
            total_wavelet_rows: fm.wavelet.nodes.len(),
            num_sa_blocks: 1,
            sa_samples_len: fm.sa_samples.len(),
            c_table: fm.c_table,
            huffman_codes: fm.wavelet.codes,
            children: fm.wavelet.children,
        };
        let rt_header = roundtrip(&header);
        assert_eq!(rt_header.bwt_len, header.bwt_len);
        assert_eq!(rt_header.c_table, header.c_table);
        assert_eq!(rt_header.children.len(), header.children.len());

        let dir = FMPartitionDirectory {
            node_offsets: Box::new([0, 2]),
            node_block_counts: Box::new([2, 1]),
            node_bit_lens: Box::new([300_000, 128]),
            prefix_ranks: Box::new([0, 1024, 0]),
        };
        let rt_dir = roundtrip(&dir);
        assert_eq!(rt_dir.node_offsets, dir.node_offsets);
        assert_eq!(rt_dir.prefix_ranks, dir.prefix_ranks);

        let mut bv = RankBitVec::new(1000);
        bv.set(3);
        bv.set(513);
        bv.build_rank_index();
        let rt_bv = roundtrip(&bv);
        assert_eq!(rt_bv.len, bv.len);
        assert_eq!(rt_bv.rank1(600), bv.rank1(600));

        for offsets in [
            PartitionOffsets::U32(Box::new([0, 15, 42])),
            PartitionOffsets::U64(Box::new([0, u32::MAX as u64 + 7])),
        ] {
            let sa = FMSaBlock {
                offsets: offsets.clone(),
            };
            let rt_sa = roundtrip(&sa);
            assert_eq!(rt_sa.offsets, sa.offsets);

            let dm = FMPartitionDocMap {
                raw_row_ids: Box::new([10, 20, 30]),
                doc_start_positions: offsets,
            };
            let rt_dm = roundtrip(&dm);
            assert_eq!(rt_dm.raw_row_ids, dm.raw_row_ids);
            assert_eq!(rt_dm.doc_start_positions, dm.doc_start_positions);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_json_wrapped_fm_load_statistics() {
        use crate::registry::IndexPluginRegistry;
        use crate::scalar::json::JsonIndexPlugin;

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        let texts: Vec<(u64, Vec<u8>)> = (0..7)
            .map(|i| (i as u64, format!("json value {i}").into_bytes()))
            .collect();
        write_partitioned_fmindex(&texts, store.as_ref())
            .await
            .unwrap();

        let registry = IndexPluginRegistry::with_default_plugins();
        let json_plugin = JsonIndexPlugin::default();
        json_plugin.attach_registry(registry);
        let json_details = prost_types::Any::from_msg(&pb::JsonIndexDetails {
            path: "$.title".to_string(),
            target_details: Some(prost_types::Any::from_msg(&pb::FmIndexDetails {}).unwrap()),
            target_index_version: Some(FMINDEX_INDEX_VERSION),
            target_data_type: pb::JsonTargetDataType::Utf8 as i32,
        })
        .unwrap();

        let stats = json_plugin
            .load_statistics(store as Arc<dyn IndexStore>, &json_details)
            .await
            .unwrap()
            .expect("JsonIndexPlugin::load_statistics must forward to FMIndexPlugin");
        assert_eq!(stats["type"], "Fm");
        assert_eq!(stats["num_partitions"], 1);
        assert_eq!(stats["total_docs"], 7);
        assert!(stats["total_bwt_len"].as_u64().unwrap() > 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_no_cache_multi_wave_locate_no_livelock() {
        // Regression for 0/0 cache mode when a single partition exceeds `max_local_decoded_bytes`
        // during LF locate: forcing a tight 2-block local cap guarantees `clear_local_blocks()`
        // fires repeatedly across multiple waves, while resuming at `(node_idx, node_pos)` keeps
        // progress strictly monotonic without livelock.
        let mut docs = Vec::with_capacity(400);
        let alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ";
        for i in 0..400u64 {
            let mut s = format!("doc_{i:04}_Svalbard_");
            for j in 0..450 {
                let ch = alphabet.as_bytes()[(i as usize * 31 + j * 17) % alphabet.len()] as char;
                s.push(ch);
            }
            docs.push((i, s.into_bytes()));
        }

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let tight_local_cap = 2 * (BLOCK_BYTES + 2048);
        let budget = Arc::new(
            FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES)
                .with_max_local_decoded_bytes(tight_local_cap),
        );
        let index = FMIndexScalarIndex::load_with_budget(
            store,
            None,
            &LanceCache::no_cache(),
            Arc::clone(&budget),
        )
        .await
        .unwrap();
        let res = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            index.search(
                &TextQuery::StringContains("Svalbard".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            ),
        )
        .await
        .expect("0/0 no-cache multi-wave locate must complete without livelock")
        .unwrap();
        let SearchResult::Exact(rows) = res else {
            panic!("expected exact result");
        };
        assert_eq!(rows.len(), Some(400));
        let clears = budget
            .local_block_clears
            .load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            clears > 0,
            "expected multi-wave local_blocks eviction under 2-block cap, got 0 clears"
        );
        assert_eq!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(
            budget.live_bytes.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_backward_search_survives_constrained_quickcache_eviction() {
        // Regression for QuickCache eviction TOCTOU in `backward_search`: build a partition
        // whose root wavelet node spans >= 2 blocks (> 262,144 bits) so `row_l != row_h`
        // (block 0 vs block 1+), then run with a 1-block QuickCache where inserting `row_h`
        // evicts `row_l`. Retaining both block Arcs across `ensure_wavelet_blocks` prevents
        // spurious internal errors.
        let mut docs = Vec::with_capacity(600);
        let alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 ";
        for i in 0..600u64 {
            let mut s = format!("row_{i:04}_");
            if i == 17 || i == 420 {
                s.push_str("EvictionNeedle ");
            }
            for j in 0..500 {
                let ch = alphabet.as_bytes()[(i as usize * 13 + j * 29) % alphabet.len()] as char;
                s.push(ch);
            }
            docs.push((i, s.into_bytes()));
        }

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        // Constrain QuickCache so `header + directory + 1 wavelet block` fit, while inserting
        // a 2nd wavelet block deterministically evicts the 1st wavelet block.
        let reader = store
            .open_index_file(&fmindex_partition_path(0))
            .await
            .unwrap();
        let header = Arc::new(FMPartitionHeader::from_metadata(&reader.schema().metadata).unwrap());
        assert!(
            header.bwt_len > BLOCK_BITS,
            "expected multi-block BWT (> {BLOCK_BITS} bits), got {}",
            header.bwt_len
        );
        let dir_batch = reader
            .read_range(
                0..header.total_wavelet_rows,
                Some(&["node_id", "prefix_rank", "bit_len"]),
            )
            .await
            .unwrap();
        let dir =
            Arc::new(FMPartitionDirectory::from_batch(&dir_batch, header.num_bwt_nodes).unwrap());
        let row0_batch = reader.read_range(0..1, Some(&["words"])).await.unwrap();
        let row0_block = Arc::new(RankBitVec::decode_words(
            words_column(&row0_batch).unwrap().value(0),
        ));
        let row0_size = row0_block.deep_size();
        // Find a byte `b` whose `[c_table[b], c_table[b+1])` interval straddles the root
        // node's block boundary (`BLOCK_BITS`), guaranteeing `row_l == Some(0)` and `row_h == Some(1)`.
        let boundary_byte = (0..256usize)
            .find(|&b| header.c_table[b] < BLOCK_BITS && header.c_table[b + 1] > BLOCK_BITS)
            .expect("expected a byte range straddling BLOCK_BITS")
            as u8;
        let lo = header.c_table[boundary_byte as usize];
        let hi = header.c_table[boundary_byte as usize + 1];
        assert_eq!(dir.row_for_rank(0, lo).unwrap(), Some(0));
        assert_eq!(dir.row_for_rank(0, hi).unwrap(), Some(1));

        // Capacity fits only ~1 wavelet block (< 2 * row0_size), so inserting row 1 during
        // `backward_search` deterministically evicts pre-seeded row 0 from QuickCache.
        let tiny_quick_cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(row0_size + 4096),
        ));
        let row0_key = FMWaveletBlockKey {
            partition_id: 0,
            row: 0,
        };
        tiny_quick_cache
            .insert_with_key(&row0_key, Arc::clone(&row0_block))
            .await;
        assert!(
            tiny_quick_cache
                .try_get_immediate_with_key(&row0_key)
                .is_some(),
            "row 0 must be resident in QuickCache before backward_search"
        );

        // Directly invoke `PartitionReadSession::backward_search` on a 2-byte pattern ending
        // in `boundary_byte`: row 0 hits QuickCache, row 1 misses and evicts row 0 from
        // QuickCache, yet `backward_search` retains `blk_l` and succeeds without error.
        let weak_cache = WeakLanceCache::from(&tiny_quick_cache);
        let budget = Arc::new(FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES));
        let permit = budget
            .acquire(FMWorkingSetBudget::io_reservation_bytes(
                0,
                header.num_docs,
                false,
            ))
            .await
            .unwrap();
        let part_meta = FMIndexPartitionMeta {
            id: 0,
            path: fmindex_partition_path(0),
            size_bytes: 0,
        };
        let mut session = PartitionReadSession::new(
            &part_meta,
            store.as_ref(),
            &weak_cache,
            &crate::metrics::NoOpMetricsCollector,
            permit,
            Arc::clone(&budget),
        );
        let pat = [b'a', boundary_byte];
        let (res_lo, res_hi) = session
            .backward_search(&header, &dir, &pat, lo, hi)
            .await
            .expect("backward_search must survive QuickCache eviction of row_l");
        assert!(res_lo <= res_hi);
        assert!(
            tiny_quick_cache
                .try_get_immediate_with_key(&row0_key)
                .is_none(),
            "inserting row 1 into 1-block QuickCache must have evicted row 0"
        );
        drop(session);

        // Also verify full end-to-end searches under the constrained 1-block QuickCache.
        let index = FMIndexScalarIndex::load(store, None, &tiny_quick_cache)
            .await
            .unwrap();

        for query in ["EvictionNeedle", "row_0017", "row_0420", "absent_zzz"] {
            let SearchResult::Exact(rows) = index
                .search(
                    &TextQuery::StringContains(query.to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact result");
            };
            match query {
                "EvictionNeedle" => {
                    assert_eq!(rows.len(), Some(2));
                    assert!(rows.selected(17));
                    assert!(rows.selected(420));
                }
                "row_0017" => {
                    assert_eq!(rows.len(), Some(1));
                    assert!(rows.selected(17));
                }
                "row_0420" => {
                    assert_eq!(rows.len(), Some(1));
                    assert!(rows.selected(420));
                }
                _ => assert_eq!(rows.len(), Some(0)),
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_large_metadata_partition_respects_budget_reservation() {
        // 1. Verify with real projected reads through `LanceIndexReader` that projected
        //    `RecordBatch` / cached projection plans strip schema metadata (0 extra copies),
        //    leaving only `metadata.file_schema` + `base_projection.schema` (2x M) on the reader.
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        for p in 0..4u64 {
            let docs: Vec<(u64, Vec<u8>)> = (0..10_000u64)
                .map(|i| (p * 10_000 + i, format!("s{i}").into_bytes()))
                .collect();
            write_fmindex_partition(&docs, store.as_ref(), p)
                .await
                .unwrap();
        }

        let reader = store
            .open_index_file(&fmindex_partition_path(0))
            .await
            .unwrap();
        let md_bytes: usize = reader
            .schema()
            .metadata
            .iter()
            .map(|(k, v)| k.len() + v.len())
            .sum();
        assert!(
            md_bytes > 300_000,
            "expected >300 KB hex metadata for 10k docs, got {md_bytes}"
        );
        let header = FMPartitionHeader::from_metadata(&reader.schema().metadata).unwrap();
        let dir_batch = reader
            .read_range(
                0..header.total_wavelet_rows,
                Some(&["node_id", "prefix_rank", "bit_len"]),
            )
            .await
            .unwrap();
        let words_batch = reader.read_range(0..1, Some(&["words"])).await.unwrap();
        assert!(
            dir_batch.schema().metadata().is_empty(),
            "projected directory batch must not clone large schema metadata"
        );
        assert!(
            words_batch.schema().metadata().is_empty(),
            "projected words batch must not clone large schema metadata"
        );
        drop((dir_batch, words_batch, reader));

        // 2. Verify concurrent real searches + prewarms across 4 large-metadata partitions
        //    under a tight budget never exceed `budget_bytes` in tracked live bytes.
        let tight_budget_bytes = 24 * 1024 * 1024;
        let tight_budget = Arc::new(FMWorkingSetBudget::new(tight_budget_bytes));
        let cache = LanceCache::with_capacity(4 * 1024 * 1024);
        let index = FMIndexScalarIndex::load_with_budget(
            Arc::clone(&store) as Arc<dyn IndexStore>,
            None,
            &cache,
            Arc::clone(&tight_budget),
        )
        .await
        .unwrap();
        let SearchResult::Exact(rows) = index
            .search(
                &TextQuery::StringContains("s9999".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(rows.len(), Some(4));
        index.prewarm().await.unwrap();
        let peak_live = tight_budget
            .peak_live_bytes
            .load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            peak_live <= tight_budget_bytes,
            "peak live bytes {peak_live} exceeded tight budget {tight_budget_bytes}"
        );
        assert_eq!(
            tight_budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(
            tight_budget
                .live_bytes
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        // 3. Verify streaming `FMPartitionDocMap::from_metadata` parity and error handling
        //    (decodes directly into u64/u32 slices with zero intermediate `Vec<u8>` buffer).
        let reader_check = store
            .open_index_file(&fmindex_partition_path(0))
            .await
            .unwrap();
        let dm = FMPartitionDocMap::from_metadata(&reader_check.schema().metadata, header.bwt_len)
            .unwrap();
        assert_eq!(dm.raw_row_ids.len(), 10_000);
        assert_eq!(dm.raw_row_ids[0], 0);
        assert_eq!(dm.raw_row_ids[9_999], 9_999);
        assert!(decode_hex_u64_box("deadbeef", "truncated").is_err());
        assert!(decode_hex_u64_box("zzzzzzzzzzzzzzzz", "truncated").is_err());
        drop(reader_check);

        // 4. Verify large-metadata partitions stay strictly within FM_WORKING_SET_BUDGET_BYTES (256 MiB):
        //    - 250,000-row short-string partition (~8 MiB hex metadata, ~8.5 MiB file):
        //      peak metadata + doc_map = 2.5 * M = 20 MiB (0x transient projection clone,
        //      0x intermediate Vec<u8> doc-map decode).
        //    - 1,100,000-row 1-byte-string partition (~35.2 MiB hex metadata, ~36 MiB file):
        //      peak metadata + doc_map = 2.5 * 35.2 MiB = 88 MiB; max concurrent * peak <= 256 MiB.
        let budget = FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES);
        let file_250k_short: u64 = 8_500_000;
        let prewarm_res = FMWorkingSetBudget::prewarm_reservation_bytes(file_250k_short);
        let io_res = FMWorkingSetBudget::io_reservation_bytes(file_250k_short, 250_000, false);

        let prewarm_permits = budget.permits_for_bytes(prewarm_res);
        let max_concurrent_prewarm = budget.max_permits / prewarm_permits;
        assert!(
            max_concurrent_prewarm as usize * (24 * 1024 * 1024) <= FM_WORKING_SET_BUDGET_BYTES,
            "250k-row prewarm concurrency {max_concurrent_prewarm} * 24 MiB exceeds budget (res={prewarm_res})"
        );

        let io_permits = budget.permits_for_bytes(io_res);
        let max_concurrent_io = budget.max_permits / io_permits;
        assert!(
            max_concurrent_io as usize * (30 * 1024 * 1024) <= FM_WORKING_SET_BUDGET_BYTES,
            "250k-row IO concurrency {max_concurrent_io} * 30 MiB exceeds budget (res={io_res})"
        );

        let merge_rewrite_res =
            FMWorkingSetBudget::rewrite_reservation_bytes(file_250k_short, false, false);
        let remap_rewrite_res =
            FMWorkingSetBudget::rewrite_reservation_bytes(file_250k_short, true, false);
        let max_concurrent_merge =
            (budget.max_permits / budget.permits_for_bytes(merge_rewrite_res)) as usize;
        let max_concurrent_remap =
            (budget.max_permits / budget.permits_for_bytes(remap_rewrite_res)) as usize;
        assert!(
            merge_rewrite_res > FMWorkingSetBudget::metadata_and_doc_map_bytes(file_250k_short, 0),
            "rewrite reservation must exceed read-only metadata_and_doc_map_bytes"
        );
        assert!(
            max_concurrent_merge * (36 * 1024 * 1024) <= FM_WORKING_SET_BUDGET_BYTES,
            "250k-row merge rewrite concurrency {max_concurrent_merge} * 36 MiB exceeds budget (res={merge_rewrite_res})"
        );
        assert!(
            max_concurrent_remap * (38 * 1024 * 1024) <= FM_WORKING_SET_BUDGET_BYTES,
            "250k-row remap rewrite concurrency {max_concurrent_remap} * 38 MiB exceeds budget (res={remap_rewrite_res})"
        );

        let file_1m1_one_byte: u64 = 36_000_000;
        let io_res_1m1 =
            FMWorkingSetBudget::io_reservation_bytes(file_1m1_one_byte, 1_100_000, false);
        let prewarm_res_1m1 = FMWorkingSetBudget::prewarm_reservation_bytes(file_1m1_one_byte);
        let max_io_1m1 = (budget.max_permits / budget.permits_for_bytes(io_res_1m1)) as usize;
        let max_prewarm_1m1 =
            (budget.max_permits / budget.permits_for_bytes(prewarm_res_1m1)) as usize;
        let peak_1m1 = (file_1m1_one_byte as usize * 5 / 2) + 12 * 1024 * 1024;
        assert!(
            max_io_1m1 * peak_1m1 <= FM_WORKING_SET_BUDGET_BYTES,
            "1.1M-row 1-byte IO concurrency {max_io_1m1} * {peak_1m1} exceeds budget"
        );
        assert!(
            max_prewarm_1m1 * peak_1m1 <= FM_WORKING_SET_BUDGET_BYTES,
            "1.1M-row 1-byte prewarm concurrency {max_prewarm_1m1} * {peak_1m1} exceeds budget"
        );

        // 5. Verify oversized single-partition boundary (e.g., LANCE_FMINDEX_PARTITION_ROWS=5_000_000
        //    with 1-byte strings: ~160 MB hex metadata, ~170 MB file; single partition exceeds 256 MiB):
        //    clamping to `max_permits` serializes the open to concurrency 1 without deadlocking,
        //    holding the full permit pool so no concurrent FM open can overlap it.
        let budget = Arc::new(budget);
        let file_5m_one_byte: u64 = 170_000_000;
        let io_res_5m =
            FMWorkingSetBudget::io_reservation_bytes(file_5m_one_byte, 5_000_000, false);
        let prewarm_res_5m = FMWorkingSetBudget::prewarm_reservation_bytes(file_5m_one_byte);
        let stats_res_5m = FMWorkingSetBudget::metadata_and_doc_map_bytes(file_5m_one_byte, 0);
        assert!(io_res_5m > FM_WORKING_SET_BUDGET_BYTES);
        assert!(prewarm_res_5m > FM_WORKING_SET_BUDGET_BYTES);
        assert!(stats_res_5m > FM_WORKING_SET_BUDGET_BYTES);
        assert_eq!(budget.permits_for_bytes(io_res_5m), budget.max_permits);
        assert_eq!(budget.permits_for_bytes(prewarm_res_5m), budget.max_permits);
        assert_eq!(budget.permits_for_bytes(stats_res_5m), budget.max_permits);

        let oversized_permit = budget.acquire(io_res_5m).await.unwrap();
        assert_eq!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            budget.max_permits as usize,
            "oversized single partition must hold all permits to serialize execution"
        );
        let blocked_second = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            budget.acquire(FM_BUDGET_UNIT_BYTES),
        )
        .await;
        assert!(
            blocked_second.is_err(),
            "no concurrent FM open may proceed while an oversized partition holds all permits"
        );
        drop(oversized_permit);
        assert_eq!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        let next_permit = budget.acquire(FM_BUDGET_UNIT_BYTES).await.unwrap();
        drop(next_permit);
    }

    #[tokio::test]
    async fn test_cold_load_statistics_shares_working_set_budget() {
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        let docs: Vec<(u64, Vec<u8>)> = (0..128)
            .map(|i| (i as u64, format!("stats_doc_{i:04} payload").into_bytes()))
            .collect();
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let budget = Arc::new(FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES));
        // Hold all permits so cold statistics must wait instead of opening partitions outside the budget.
        let full_hold = budget.acquire(FM_WORKING_SET_BUDGET_BYTES).await.unwrap();
        let store_clone = Arc::clone(&store);
        let budget_clone = Arc::clone(&budget);
        let stats_task = tokio::spawn(async move {
            FMIndexScalarIndex::load_statistics_from_store_with_budget(
                store_clone.as_ref(),
                &budget_clone,
            )
            .await
        });

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            !stats_task.is_finished(),
            "cold statistics must block while all working-set budget permits are held"
        );
        drop(full_hold);

        let stats = stats_task.await.unwrap().unwrap();
        assert_eq!(stats["total_docs"].as_u64(), Some(128));
        assert!(stats["total_bwt_len"].as_u64().unwrap_or(0) > 0);
        assert!(
            budget
                .peak_permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
        );
        assert_eq!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "cold statistics must release all budget permits on completion"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_inflight_spawn_cpu_cancellation_releases_budget_permits() {
        // Deterministic proof that cancelling a hot search while `spawn_cpu` is actively
        // executing on a blocking worker thread keeps the `BudgetPermit` held until the
        // detached CPU closure finishes and drops its last buffer owner, then recovers to 0.
        let docs: Vec<(u64, Vec<u8>)> = (0..600)
            .map(|i| {
                (
                    i as u64,
                    format!("doc_{i:04} hot_cpu_needle extra_token_{}", i % 19).into_bytes(),
                )
            })
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let quick_cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(16 * 1024 * 1024),
        ));
        // Prewarm with a normal budget first so all entries are synchronously resident in QuickCache.
        let warm_idx = FMIndexScalarIndex::load(
            Arc::clone(&store) as Arc<dyn IndexStore>,
            None,
            &quick_cache,
        )
        .await
        .unwrap();
        warm_idx.prewarm().await.unwrap();

        // Now attach deterministic 2-stage barriers to the working-set budget.
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let budget = Arc::new(
            FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES)
                .with_cpu_offload_barriers(Arc::clone(&entered), Arc::clone(&release)),
        );
        let index =
            FMIndexScalarIndex::load_with_budget(store, None, &quick_cache, Arc::clone(&budget))
                .await
                .unwrap();

        // 600 occurrences >= FM_SPAWN_CPU_MIN_OCCURRENCES (256) with QuickCache warm ->
        // deterministically enters `spawn_cpu` holding `hot_permit`.
        let idx_clone = Arc::clone(&index);
        let handle = tokio::spawn(async move {
            let _ = idx_clone
                .search(
                    &TextQuery::StringContains("hot_cpu_needle".to_string()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await;
        });

        // Wait until the blocking `spawn_cpu` closure has entered and is holding `hot_permit`.
        tokio::task::spawn_blocking(move || entered.wait())
            .await
            .unwrap();
        assert_eq!(
            budget
                .hot_cpu_offloads
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "hot search must have entered spawn_cpu"
        );
        assert!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0,
            "hot_permit must remain held while spawn_cpu is in flight"
        );

        // Abort the outer async search task while `spawn_cpu` is mid-flight.
        handle.abort();
        let _ = handle.await;
        // Permit must STILL be held until the detached `spawn_cpu` closure drops it!
        assert!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0,
            "permit must not be released before detached spawn_cpu closure exits"
        );

        // Unblock the detached `spawn_cpu` closure and verify full permit + live-byte recovery.
        tokio::task::spawn_blocking(move || release.wait())
            .await
            .unwrap();
        for _ in 0..1000 {
            if budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
                && budget.live_bytes.load(std::sync::atomic::Ordering::SeqCst) == 0
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            budget
                .permits_in_use
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "permits leaked after in-flight spawn_cpu cancellation"
        );
        assert_eq!(
            budget.live_bytes.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "live bytes leaked after in-flight spawn_cpu cancellation"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_scan_resistant_locate_cache_admission() {
        // When total index size * 2 exceeds index_cache capacity, broad locate scans
        // (> FM_SELECTIVE_LOCATE_CACHE_MAX_OCCURRENCES) must keep headers/directories
        // resident without admitting bulk SA/doc-map entries that would evict them.
        let docs: Vec<(u64, Vec<u8>)> = (0..600)
            .map(|i| {
                (
                    i as u64,
                    format!(
                        "article {i:04} common_token_xyz {} {}",
                        if i == 42 {
                            "RareNeedle"
                        } else {
                            "filler_payload_text_0123456789"
                        },
                        "abcdefghij klmnopqrst uvwxyz0123456789 ".repeat(4),
                    )
                    .into_bytes(),
                )
            })
            .collect();

        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let files = store.list_files_with_sizes().await.unwrap();
        let part_size: u64 = files.iter().map(|f| f.size_bytes).sum();
        assert!(
            part_size > 32 * 1024,
            "expected partition > 32 KiB, got {part_size}"
        );
        // Set cache capacity to 1.5x index size (< 2x), large enough for headers + selective queries
        // but below the 2x bulk-locate admission threshold.
        let tight_cap = (part_size as usize) * 3 / 2;
        assert!(tight_cap < (part_size as usize) * 2);
        let cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(tight_cap),
        ));
        let index = FMIndexScalarIndex::load(store, None, &cache).await.unwrap();

        // Bulk scan (> 64 occurrences): must complete accurately without admitting bulk SA/doc-map.
        let SearchResult::Exact(bulk) = index
            .search(
                &TextQuery::StringContains("common_token_xyz".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(bulk.len(), Some(600));
        assert!(
            cache
                .get_with_key(&FMPartitionHeaderKey { partition_id: 0 })
                .await
                .is_some(),
            "header must stay cached"
        );
        assert!(
            cache
                .get_with_key(&FMPartitionDocMapKey { partition_id: 0 })
                .await
                .is_none(),
            "bulk scan must not admit doc_map into tight cache"
        );

        // Selective query (1 occurrence <= 64): must admit doc_map & SA block into cache.
        let SearchResult::Exact(selective) = index
            .search(
                &TextQuery::StringContains("RareNeedle".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(selective.len(), Some(1));
        assert!(selective.selected(42));
        assert!(
            cache
                .get_with_key(&FMPartitionDocMapKey { partition_id: 0 })
                .await
                .is_some(),
            "selective query must admit doc_map into cache"
        );
    }

    #[tokio::test]
    async fn test_hot_locate_caches_wavelet_blocks_locally_within_budget() {
        let tempdir = tempfile::tempdir().unwrap();
        let index_dir = Path::from_filesystem_path(tempdir.path()).unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            index_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        let docs: Vec<(u64, Vec<u8>)> = (0..600)
            .map(|i| {
                (
                    i as u64,
                    format!(
                        "doc-{i:04} United_States_Token historical archive entry number {i} with extra text"
                    )
                    .into_bytes(),
                )
            })
            .collect();
        write_partitioned_fmindex(&docs, store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(64 * 1024 * 1024),
        ));
        let budget = Arc::new(FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES));
        let index = FMIndexScalarIndex::load_with_budget(store, None, &cache, Arc::clone(&budget))
            .await
            .unwrap();
        index.prewarm().await.unwrap();

        let header = cache
            .get_with_key(&FMPartitionHeaderKey { partition_id: 0 })
            .await
            .expect("prewarmed header must be resident");

        // 600 occurrences × ~16 LF steps × ~7 wavelet bits ≈ ~67,000 block accesses,
        // but local per-call caching must hit `index_cache` at most `total_wavelet_rows` times.
        let SearchResult::Exact(matches) = index
            .search(
                &TextQuery::StringContains("United_States_Token".to_string()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(matches.len(), Some(600));
        let lookups = budget
            .hot_wavelet_cache_lookups
            .load(std::sync::atomic::Ordering::SeqCst);
        assert!(lookups > 0, "expected hot locate to probe wavelet blocks");
        assert!(
            lookups <= header.total_wavelet_rows,
            "local wavelet block cache must bound shared-cache lookups to <= {} rows, got {lookups}",
            header.total_wavelet_rows
        );

        // Verify hot resident reservation strictly bounds worst-case retained blocks across
        // concurrent searches even for oversized partitions exceeding FM_HOT_WAVELET_CACHE_MAX_BLOCKS.
        let res_85 = FMWorkingSetBudget::hot_resident_reservation_bytes(10_000, 85, 100_000, false);
        let res_4096 =
            FMWorkingSetBudget::hot_resident_reservation_bytes(250_000, 4_096, 1_000_000, false);
        let max_conc_85 = (budget.max_permits / budget.permits_for_bytes(res_85)) as usize;
        let max_conc_4096 = (budget.max_permits / budget.permits_for_bytes(res_4096)) as usize;
        assert!(max_conc_85 * res_85 <= FM_WORKING_SET_BUDGET_BYTES);
        assert!(max_conc_4096 * res_4096 <= FM_WORKING_SET_BUDGET_BYTES);
        assert!(
            max_conc_85 >= 64,
            "typical 85-block hot partitions must sustain >= 64x concurrency, got {max_conc_85}"
        );
    }

    #[derive(Debug, Default)]
    struct InFlightTracker {
        current: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
    }

    impl InFlightTracker {
        fn enter(&self) -> InFlightGuard<'_> {
            let now = self
                .current
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.peak
                .fetch_max(now, std::sync::atomic::Ordering::SeqCst);
            InFlightGuard { tracker: self }
        }

        fn reset(&self) {
            self.current.store(0, std::sync::atomic::Ordering::SeqCst);
            self.peak.store(0, std::sync::atomic::Ordering::SeqCst);
        }

        fn peak(&self) -> usize {
            self.peak.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    struct InFlightGuard<'a> {
        tracker: &'a InFlightTracker,
    }

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.tracker
                .current
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[derive(Debug, Clone)]
    struct InstrumentedMaintenanceStore {
        inner: Arc<dyn IndexStore>,
        io_parallelism: usize,
        tracker: Arc<InFlightTracker>,
        open_delay: std::time::Duration,
        write_delay: std::time::Duration,
        fail_open: Arc<HashMap<String, (std::time::Duration, String)>>,
        fail_write: Arc<HashMap<String, (std::time::Duration, String)>>,
    }

    impl InstrumentedMaintenanceStore {
        fn new(
            inner: Arc<dyn IndexStore>,
            io_parallelism: usize,
            tracker: Arc<InFlightTracker>,
        ) -> Self {
            Self {
                inner,
                io_parallelism,
                tracker,
                open_delay: std::time::Duration::ZERO,
                write_delay: std::time::Duration::ZERO,
                fail_open: Arc::new(HashMap::new()),
                fail_write: Arc::new(HashMap::new()),
            }
        }
    }

    impl DeepSizeOf for InstrumentedMaintenanceStore {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for InstrumentedMaintenanceStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(self.clone())
        }

        fn io_parallelism(&self) -> usize {
            self.io_parallelism
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                ..self.clone()
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                ..self.clone()
            })
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<arrow_schema::Schema>,
        ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
            let _guard = self.tracker.enter();
            if let Some((delay, msg)) = self.fail_write.get(name) {
                if !delay.is_zero() {
                    tokio::time::sleep(*delay).await;
                }
                return Err(Error::execution(msg.clone()));
            }
            if !self.write_delay.is_zero() {
                tokio::time::sleep(self.write_delay).await;
            }
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn crate::scalar::IndexReader>> {
            let _guard = self.tracker.enter();
            if let Some((delay, msg)) = self.fail_open.get(name) {
                if !delay.is_zero() {
                    tokio::time::sleep(*delay).await;
                }
                return Err(Error::execution(msg.clone()));
            }
            if !self.open_delay.is_zero() {
                tokio::time::sleep(self.open_delay).await;
            }
            self.inner.open_index_file(name).await
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            let _guard = self.tracker.enter();
            if !self.open_delay.is_zero() {
                tokio::time::sleep(self.open_delay).await;
            }
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn copy_index_file_to(
            &self,
            name: &str,
            dest_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            let _guard = self.tracker.enter();
            let dest_wrapped = dest_store.as_any().downcast_ref::<Self>();
            let delay = dest_wrapped
                .map(|d| d.write_delay)
                .unwrap_or(self.write_delay)
                .max(self.open_delay);
            if let Some((fail_delay, msg)) = dest_wrapped
                .and_then(|d| d.fail_write.get(dest_name))
                .or_else(|| self.fail_write.get(dest_name))
            {
                if !fail_delay.is_zero() {
                    tokio::time::sleep(*fail_delay).await;
                }
                return Err(Error::execution(msg.clone()));
            }
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let target: &dyn IndexStore =
                dest_wrapped.map(|d| d.inner.as_ref()).unwrap_or(dest_store);
            self.inner.copy_index_file_to(name, dest_name, target).await
        }

        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    fn offset_row_remap(num_parts: usize, offset: u64) -> RowAddrRemap {
        let map = (0..num_parts)
            .flat_map(|part_id| {
                let frag = (part_id as u32) + 1;
                [0u32, 1].into_iter().map(move |row| {
                    let addr = u64::from(RowAddress::new_from_parts(frag, row));
                    (addr, Some(addr + offset))
                })
            })
            .collect();
        RowAddrRemap::direct(map)
    }

    #[tokio::test]
    async fn test_fmindex_maintenance_concurrency_and_equivalence() {
        let tempdir = tempfile::tempdir().unwrap();
        let make_store = |name: &str| {
            Arc::new(LanceIndexStore::new(
                Arc::new(Storage::local()),
                Path::from_filesystem_path(tempdir.path())
                    .unwrap()
                    .join(name),
                Arc::new(LanceCache::no_cache()),
            ))
        };

        // 4 partitions with distinct fragment IDs and searchable tokens.
        let src_raw = make_store("src");
        let num_parts = 4usize;
        for part_id in 0..num_parts {
            let frag = (part_id as u32) + 1;
            let addr0 = u64::from(RowAddress::new_from_parts(frag, 0));
            let addr1 = u64::from(RowAddress::new_from_parts(frag, 1));
            let doc0 = format!("part{part_id}_alpha common");
            let doc1 = format!("part{part_id}_beta common");
            let fm = FMIndex::build(&[(addr0, doc0.as_bytes()), (addr1, doc1.as_bytes())]).unwrap();
            write_fmindex(
                &fm,
                src_raw.as_ref(),
                &fmindex_partition_path(part_id as u64),
                None,
            )
            .await
            .unwrap();
        }

        let delay = std::time::Duration::from_millis(12);

        // 1. calculate_included_frags: concurrency=1 vs concurrency=4
        let t_seq = Arc::new(InFlightTracker::default());
        let mut s_seq = InstrumentedMaintenanceStore::new(src_raw.clone(), 1, t_seq.clone());
        s_seq.open_delay = delay;
        let idx_seq = FMIndexScalarIndex::load(Arc::new(s_seq), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let frags_seq = idx_seq.calculate_included_frags().await.unwrap();
        assert_eq!(t_seq.peak(), 1);

        let t_par = Arc::new(InFlightTracker::default());
        let mut s_par = InstrumentedMaintenanceStore::new(src_raw.clone(), 4, t_par.clone());
        s_par.open_delay = delay;
        let idx_par = FMIndexScalarIndex::load(Arc::new(s_par), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let frags_par = idx_par.calculate_included_frags().await.unwrap();
        assert!(
            t_par.peak() > 1 && t_par.peak() <= 4,
            "expected calculate_included_frags peak in 2..=4, got {}",
            t_par.peak()
        );
        assert_eq!(frags_seq, frags_par);
        assert_eq!(frags_par.len(), num_parts as u64);

        // 2. remap_with: concurrency=1 vs concurrency=4 (remap shifts every address by 100)
        let remap_seq_raw = make_store("remap_seq");
        let remap_par_raw = make_store("remap_par");
        let remap = offset_row_remap(num_parts, 100);
        t_seq.reset();
        let mut dest_seq =
            InstrumentedMaintenanceStore::new(remap_seq_raw.clone(), 1, t_seq.clone());
        dest_seq.write_delay = delay;
        let created_remap_seq = idx_seq
            .remap_with(RowAddrTranslatorRef::Sync(&remap), &dest_seq)
            .await
            .unwrap();
        assert_eq!(t_seq.peak(), 1);

        t_par.reset();
        let mut dest_par =
            InstrumentedMaintenanceStore::new(remap_par_raw.clone(), 4, t_par.clone());
        dest_par.write_delay = delay;
        let created_remap_par = idx_par
            .remap_with(RowAddrTranslatorRef::Sync(&remap), &dest_par)
            .await
            .unwrap();
        assert!(
            t_par.peak() > 1 && t_par.peak() <= 2,
            "expected remap_with peak in 2..=2, got {}",
            t_par.peak()
        );
        assert_eq!(
            created_remap_seq
                .files
                .iter()
                .map(|f| (&f.path, f.size_bytes))
                .collect::<Vec<_>>(),
            created_remap_par
                .files
                .iter()
                .map(|f| (&f.path, f.size_bytes))
                .collect::<Vec<_>>(),
        );
        let remapped_idx = FMIndexScalarIndex::load(remap_par_raw, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let SearchResult::Exact(rows) = remapped_idx
            .search(
                &TextQuery::StringContains("common".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact result");
        };
        assert_eq!(rows.len(), Some((num_parts * 2) as u64));

        // 3. merge_segments: filter out partition 1 completely, verify contiguous renaming
        //    and bounded concurrency.
        let keep_ids: Vec<u64> = [0, 2, 3]
            .into_iter()
            .flat_map(|part_id| {
                let frag = (part_id as u32) + 1;
                [
                    u64::from(RowAddress::new_from_parts(frag, 0)),
                    u64::from(RowAddress::new_from_parts(frag, 1)),
                ]
            })
            .collect();
        let merge_seq_raw = make_store("merge_seq");
        let merge_par_raw = make_store("merge_par");
        let filter_seq = Some(OldIndexDataFilter::RowIds(
            keep_ids.iter().copied().collect(),
        ));
        let filter_par = Some(OldIndexDataFilter::RowIds(
            keep_ids.iter().copied().collect(),
        ));

        t_seq.reset();
        let mut mdest_seq =
            InstrumentedMaintenanceStore::new(merge_seq_raw.clone(), 1, t_seq.clone());
        mdest_seq.write_delay = delay;
        let created_merge_seq = FMIndexScalarIndex::merge_segments(
            &[&idx_seq],
            None,
            &mdest_seq,
            &[filter_seq],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert_eq!(t_seq.peak(), 1);

        t_par.reset();
        let mut mdest_par =
            InstrumentedMaintenanceStore::new(merge_par_raw.clone(), 4, t_par.clone());
        mdest_par.write_delay = delay;
        let created_merge_par = FMIndexScalarIndex::merge_segments(
            &[&idx_par],
            None,
            &mdest_par,
            &[filter_par],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert!(
            t_par.peak() > 1 && t_par.peak() <= 4,
            "expected merge_segments peak in 2..=4, got {}",
            t_par.peak()
        );
        let expected_paths = vec!["part_0_fm.lance", "part_1_fm.lance", "part_2_fm.lance"];
        assert_eq!(
            created_merge_seq
                .files
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            expected_paths
        );
        assert_eq!(
            created_merge_par
                .files
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            expected_paths
        );
        assert_eq!(
            created_merge_seq
                .files
                .iter()
                .map(|f| f.size_bytes)
                .collect::<Vec<_>>(),
            created_merge_par
                .files
                .iter()
                .map(|f| f.size_bytes)
                .collect::<Vec<_>>()
        );
        let merged_idx = FMIndexScalarIndex::load(merge_par_raw, None, &LanceCache::no_cache())
            .await
            .unwrap();
        for (pat, expected_len) in [("common", 6), ("part1_alpha", 0), ("part3_beta", 1)] {
            let SearchResult::Exact(rows) = merged_idx
                .search(
                    &TextQuery::StringContains(pat.into()),
                    &crate::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact result");
            };
            assert_eq!(rows.len(), Some(expected_len), "pattern={pat}");
        }

        // 4. Destination io_parallelism=1 caps remap_with concurrency even when source has 4.
        t_par.reset();
        let remap_capped_raw = make_store("remap_capped");
        let mut dest_capped = InstrumentedMaintenanceStore::new(remap_capped_raw, 1, t_par.clone());
        dest_capped.write_delay = delay;
        idx_par
            .remap_with(RowAddrTranslatorRef::Sync(&remap), &dest_capped)
            .await
            .unwrap();
        assert_eq!(t_par.peak(), 1);

        // 5. Mixed io_parallelism caps merge concurrency at min(indices.io_parallelism, dest).
        let t_mixed = Arc::new(InFlightTracker::default());
        let mut s_low = InstrumentedMaintenanceStore::new(src_raw.clone(), 1, t_mixed.clone());
        s_low.open_delay = delay;
        let idx_low = FMIndexScalarIndex::load(Arc::new(s_low), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let mut s_high = InstrumentedMaintenanceStore::new(src_raw.clone(), 8, t_mixed.clone());
        s_high.open_delay = delay;
        let idx_high = FMIndexScalarIndex::load(Arc::new(s_high), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let mdest_mixed_raw = make_store("merge_mixed");
        let mut mdest_mixed =
            InstrumentedMaintenanceStore::new(mdest_mixed_raw, 8, t_mixed.clone());
        mdest_mixed.write_delay = delay;
        FMIndexScalarIndex::merge_segments(
            &[&idx_low, &idx_high],
            None,
            &mdest_mixed,
            &[None, None],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        assert_eq!(t_mixed.peak(), 1);
    }

    #[tokio::test]
    async fn test_fmindex_maintenance_error_precedence() {
        let tempdir = tempfile::tempdir().unwrap();
        let make_store = |name: &str| {
            Arc::new(LanceIndexStore::new(
                Arc::new(Storage::local()),
                Path::from_filesystem_path(tempdir.path())
                    .unwrap()
                    .join(name),
                Arc::new(LanceCache::no_cache()),
            ))
        };
        let src_raw = make_store("src");
        for part_id in 0..4usize {
            let addr = u64::from(RowAddress::new_from_parts((part_id as u32) + 1, 0));
            let fm = FMIndex::build(&[(addr, b"needle")]).unwrap();
            write_fmindex(
                &fm,
                src_raw.as_ref(),
                &fmindex_partition_path(part_id as u64),
                None,
            )
            .await
            .unwrap();
        }

        // Later partition (part 2) fails immediately; earlier partition (part 1) fails slower.
        let mut fail_open = HashMap::new();
        fail_open.insert(
            "part_1_fm.lance".to_string(),
            (
                std::time::Duration::from_millis(40),
                "err_part_1".to_string(),
            ),
        );
        fail_open.insert(
            "part_2_fm.lance".to_string(),
            (std::time::Duration::ZERO, "err_part_2".to_string()),
        );
        let tracker = Arc::new(InFlightTracker::default());
        let mut src = InstrumentedMaintenanceStore::new(src_raw.clone(), 6, tracker.clone());
        src.fail_open = Arc::new(fail_open);
        let idx = FMIndexScalarIndex::load(Arc::new(src), None, &LanceCache::no_cache())
            .await
            .unwrap();

        let err = idx.calculate_included_frags().await.unwrap_err();
        assert!(err.to_string().contains("err_part_1"), "got: {err}");

        let dest_raw = make_store("dest");
        let remap = offset_row_remap(4, 10);
        let Err(err) = idx
            .remap_with(RowAddrTranslatorRef::Sync(&remap), dest_raw.as_ref())
            .await
        else {
            panic!("expected remap error");
        };
        assert!(err.to_string().contains("err_part_1"), "got: {err}");

        // For merge_segments: Stage 2 write on earlier partition (part 0) fails slower than
        // Stage 1 read on later partition (part 1). Earlier write error must win.
        let mut fail_open_merge = HashMap::new();
        fail_open_merge.insert(
            "part_1_fm.lance".to_string(),
            (std::time::Duration::ZERO, "read_err_part_1".to_string()),
        );
        let mut fail_write_merge = HashMap::new();
        fail_write_merge.insert(
            "part_0_fm.lance".to_string(),
            (
                std::time::Duration::from_millis(40),
                "write_err_part_0".to_string(),
            ),
        );
        let mut src_merge = InstrumentedMaintenanceStore::new(src_raw, 4, tracker.clone());
        src_merge.fail_open = Arc::new(fail_open_merge);
        let idx_merge =
            FMIndexScalarIndex::load(Arc::new(src_merge), None, &LanceCache::no_cache())
                .await
                .unwrap();
        let mut dest_merge = InstrumentedMaintenanceStore::new(dest_raw, 4, tracker);
        dest_merge.fail_write = Arc::new(fail_write_merge);
        let Err(err) = FMIndexScalarIndex::merge_segments(
            &[&idx_merge],
            None,
            &dest_merge,
            &[Some(OldIndexDataFilter::RowIds(
                [u64::from(RowAddress::new_from_parts(1, 0))]
                    .into_iter()
                    .collect(),
            ))],
            &NoopIndexBuildProgress,
        )
        .await
        else {
            panic!("expected merge error");
        };
        assert!(
            err.to_string().contains("write_err_part_0"),
            "expected earlier write error, got: {err}"
        );

        // Filtered-out partition 1 with failing stage_progress must not preempt
        // partition 0's delayed write error.
        #[derive(Debug)]
        struct FailProgress;
        #[async_trait]
        impl IndexBuildProgress for FailProgress {
            async fn stage_start(
                &self,
                _stage: &str,
                _total: Option<u64>,
                _unit: &str,
            ) -> Result<()> {
                Ok(())
            }
            async fn stage_progress(&self, _stage: &str, _completed: u64) -> Result<()> {
                Err(Error::execution("progress_err_part_1".to_string()))
            }
            async fn stage_complete(&self, _stage: &str) -> Result<()> {
                Ok(())
            }
        }
        let mut src_clean = InstrumentedMaintenanceStore::new(
            make_store("src_clean"),
            4,
            Arc::new(InFlightTracker::default()),
        );
        for part_id in 0..2usize {
            let addr = u64::from(RowAddress::new_from_parts((part_id as u32) + 1, 0));
            let fm = FMIndex::build(&[(addr, b"needle")]).unwrap();
            write_fmindex(
                &fm,
                src_clean.inner.as_ref(),
                &fmindex_partition_path(part_id as u64),
                None,
            )
            .await
            .unwrap();
        }
        src_clean.io_parallelism = 4;
        let idx_clean =
            FMIndexScalarIndex::load(Arc::new(src_clean), None, &LanceCache::no_cache())
                .await
                .unwrap();
        let Err(err) = FMIndexScalarIndex::merge_segments(
            &[&idx_clean],
            None,
            &dest_merge,
            &[Some(OldIndexDataFilter::RowIds(
                [u64::from(RowAddress::new_from_parts(1, 0))]
                    .into_iter()
                    .collect(),
            ))],
            &FailProgress,
        )
        .await
        else {
            panic!("expected merge error");
        };
        assert!(
            err.to_string().contains("write_err_part_0"),
            "expected earlier write error over progress error, got: {err}"
        );

        // Non-ASCII UTF-8 hex in row_ids must return Err instead of panicking.
        let mut bad_meta = HashMap::new();
        bad_meta.insert("row_ids".to_string(), "a\u{00e9}0".to_string());
        let bad_schema = Arc::new(arrow_schema::Schema::empty().with_metadata(bad_meta));
        let bad_reader = crate::scalar::lance_format::LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path())
                .unwrap()
                .join("bad_utf8"),
            Arc::new(LanceCache::no_cache()),
        );
        let mut writer = bad_reader
            .new_index_file(&fmindex_partition_path(0), bad_schema.clone())
            .await
            .unwrap();
        writer
            .finish_with_metadata(bad_schema.metadata().clone())
            .await
            .unwrap();
        let bad_idx = FMIndexScalarIndex::load(Arc::new(bad_reader), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert!(bad_idx.calculate_included_frags().await.is_err());
    }

    #[derive(Debug)]
    struct TestBatchRemapper {
        map: HashMap<u64, Option<u64>>,
        fail_with: Option<String>,
        wrong_len: bool,
        max_seen_chunk: std::sync::atomic::AtomicUsize,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl TestBatchRemapper {
        fn new(map: HashMap<u64, Option<u64>>) -> Self {
            Self {
                map,
                fail_with: None,
                wrong_len: false,
                max_seen_chunk: std::sync::atomic::AtomicUsize::new(0),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl BatchRowIdRemapper for TestBatchRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.max_seen_chunk
                .fetch_max(row_ids.len(), std::sync::atomic::Ordering::SeqCst);
            if let Some(msg) = &self.fail_with {
                return Err(Error::execution(msg.clone()));
            }
            if self.wrong_len {
                return Ok(Vec::new());
            }
            Ok(row_ids
                .iter()
                .map(|id| self.map.get(id).copied().unwrap_or(Some(*id)))
                .collect())
        }
    }

    #[tokio::test]
    async fn test_fmindex_batch_remapper_resident_io_early_exit_cache_and_maintenance() {
        use crate::scalar::LEGACY_TRAFFIC_ONLY;
        use crate::scalar::registry::ScalarIndexPlugin;
        use lance_select::RowAddrTreeMap;
        use std::sync::atomic::Ordering;

        assert!(FMIndexPlugin.supports_batch_row_id_remapping());

        let tempdir = tempfile::tempdir().unwrap();
        let make_store = |name: &str| {
            Arc::new(LanceIndexStore::new(
                Arc::new(Storage::local()),
                Path::from_filesystem_path(tempdir.path())
                    .unwrap()
                    .join(name),
                Arc::new(LanceCache::no_cache()),
            ))
        };

        // Build 1 partition with 500 docs where every doc has 10 'a' bytes
        // (5,000 occurrences > LOCATE_CHUNK_SIZE=4,096) so searching for "a"
        // crosses multiple locate chunks AND hits `seen_docs.all_matched()`
        // early exit before the end of the range.
        let src_store = make_store("src");
        let num_docs = 500usize;
        let docs: Vec<(u64, String)> = (0..num_docs)
            .map(|i| {
                let addr = u64::from(RowAddress::new_from_parts(1, i as u32));
                (addr, format!("aaaaaaaaaa doc_{i:04}"))
            })
            .collect();
        let doc_refs: Vec<(u64, &[u8])> = docs.iter().map(|(a, s)| (*a, s.as_bytes())).collect();
        let fm = FMIndex::build(&doc_refs).unwrap();
        write_fmindex(&fm, src_store.as_ref(), &fmindex_partition_path(0), None)
            .await
            .unwrap();

        let map_a: HashMap<u64, Option<u64>> = (0..num_docs)
            .map(|i| {
                let old = u64::from(RowAddress::new_from_parts(1, i as u32));
                let new = if i % 5 == 0 {
                    None
                } else {
                    Some(u64::from(RowAddress::new_from_parts(10, i as u32)))
                };
                (old, new)
            })
            .collect();
        let map_b: HashMap<u64, Option<u64>> = (0..num_docs)
            .map(|i| {
                let old = u64::from(RowAddress::new_from_parts(1, i as u32));
                let new = if i % 3 == 0 {
                    None
                } else {
                    Some(u64::from(RowAddress::new_from_parts(20, i as u32)))
                };
                (old, new)
            })
            .collect();
        let expected_a: RowAddrTreeMap = (0..num_docs)
            .filter(|i| i % 5 != 0)
            .map(|i| u64::from(RowAddress::new_from_parts(10, i as u32)))
            .collect();
        let expected_b: RowAddrTreeMap = (0..num_docs)
            .filter(|i| i % 3 != 0)
            .map(|i| u64::from(RowAddress::new_from_parts(20, i as u32)))
            .collect();

        let details = prost_types::Any::from_msg(&crate::pb::FmIndexDetails::default()).unwrap();
        let remapper_a = Arc::new(TestBatchRemapper::new(map_a));
        let remapper_b = Arc::new(TestBatchRemapper::new(map_b));

        // 1. IO path (no cache) with early `seen_docs.all_matched()` exit.
        let io_idx = FMIndexPlugin
            .load_index_with_remapping(
                src_store.clone(),
                &details,
                0,
                Some(remapper_a.clone() as Arc<dyn BatchRowIdRemapper>),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let SearchResult::Exact(got_io) = io_idx
            .search(
                &TextQuery::StringContains("a".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact IO search result");
        };
        assert_eq!(got_io.true_rows(), expected_a);
        assert!(remapper_a.calls.load(Ordering::SeqCst) > 0);
        assert!(
            remapper_a.max_seen_chunk.load(Ordering::SeqCst) <= FM_BATCH_REMAP_CHUNK_SIZE,
            "chunk exceeded FM_BATCH_REMAP_CHUNK_SIZE"
        );

        // 2. Resident path (QuickCache-backed so `try_search_partition_resident` runs) +
        //    shared raw doc-map cache isolation between two handles with different remappers.
        let shared_cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(64 << 20),
        ));
        let res_a = FMIndexPlugin
            .load_index_with_remapping(
                src_store.clone(),
                &details,
                0,
                Some(remapper_a.clone() as Arc<dyn BatchRowIdRemapper>),
                &shared_cache,
            )
            .await
            .unwrap();
        res_a.prewarm().await.unwrap();
        let SearchResult::Exact(got_res_a) = res_a
            .search(
                &TextQuery::StringContains("a".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact resident search result for A");
        };
        assert_eq!(got_res_a.true_rows(), expected_a);

        // Rebind to remapper_b reusing the same cache -> must NOT see remapper_a's output.
        let res_b = FMIndexPlugin
            .rebind_with_remapping_and_cache(
                res_a.as_ref(),
                src_store.clone(),
                Some(remapper_b.clone() as Arc<dyn BatchRowIdRemapper>),
                &shared_cache,
            )
            .unwrap()
            .unwrap();
        let SearchResult::Exact(got_res_b) = res_b
            .search(
                &TextQuery::StringContains("a".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact rebound search result for B");
        };
        assert_eq!(got_res_b.true_rows(), expected_b);

        // Rebind via `rebind_with_remapping` back to identity (None) -> raw addresses.
        let res_id = FMIndexPlugin
            .rebind_with_remapping(res_b.as_ref(), src_store.clone(), None)
            .unwrap()
            .unwrap();
        let SearchResult::Exact(got_id) = res_id
            .search(
                &TextQuery::StringContains("doc_0005".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact identity search result");
        };
        assert_eq!(
            got_id.true_rows(),
            RowAddrTreeMap::from_iter([u64::from(RowAddress::new_from_parts(1, 5))])
        );

        // LEGACY_TRAFFIC_ONLY guard rejects batch entry points.
        LEGACY_TRAFFIC_ONLY
            .scope((), async {
                assert!(
                    FMIndexPlugin
                        .load_index_with_remapping(
                            src_store.clone(),
                            &details,
                            0,
                            Some(remapper_a.clone() as Arc<dyn BatchRowIdRemapper>),
                            &LanceCache::no_cache(),
                        )
                        .await
                        .is_err()
                );
                assert!(
                    FMIndexPlugin
                        .rebind_with_remapping(
                            res_a.as_ref(),
                            src_store.clone(),
                            Some(remapper_b.clone() as Arc<dyn BatchRowIdRemapper>),
                        )
                        .is_err()
                );
            })
            .await;

        // 3. Maintenance paths on a batch-remapped index: merge_segments & remap_with.
        let fm_a = res_a.as_any().downcast_ref::<FMIndexScalarIndex>().unwrap();
        let merged_store = make_store("merged");
        FMIndexScalarIndex::merge_segments(
            &[fm_a],
            None,
            merged_store.as_ref(),
            &[None],
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let merged_idx = FMIndexScalarIndex::load(merged_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let SearchResult::Exact(got_merged) = merged_idx
            .search(
                &TextQuery::StringContains("a".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact merged search result");
        };
        assert_eq!(got_merged.true_rows(), expected_a);

        // remap_with composes on top of batch-remapped addresses (shift fragment 10 -> 30).
        let second_map: HashMap<u64, Option<u64>> = (0..num_docs)
            .filter(|i| i % 5 != 0)
            .map(|i| {
                let from = u64::from(RowAddress::new_from_parts(10, i as u32));
                let to = u64::from(RowAddress::new_from_parts(30, i as u32));
                (from, Some(to))
            })
            .collect();
        let remap = RowAddrRemap::direct(second_map);
        let remapped_store = make_store("remapped");
        fm_a.remap_with(RowAddrTranslatorRef::Sync(&remap), remapped_store.as_ref())
            .await
            .unwrap();
        let remapped_idx = FMIndexScalarIndex::load(remapped_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let SearchResult::Exact(got_remapped) = remapped_idx
            .search(
                &TextQuery::StringContains("a".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact remapped search result");
        };
        let expected_30: RowAddrTreeMap = (0..num_docs)
            .filter(|i| i % 5 != 0)
            .map(|i| u64::from(RowAddress::new_from_parts(30, i as u32)))
            .collect();
        assert_eq!(got_remapped.true_rows(), expected_30);

        // 4. Error propagation: remapper error and mismatched output length fail closed.
        let mut failing = TestBatchRemapper::new(HashMap::new());
        failing.fail_with = Some("injected batch remap failure".into());
        let fail_idx = FMIndexPlugin
            .load_index_with_remapping(
                src_store.clone(),
                &details,
                0,
                Some(Arc::new(failing)),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let err = fail_idx
            .search(
                &TextQuery::StringContains("doc_0001".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("injected batch remap failure"),
            "{err}"
        );

        let mut bad_len = TestBatchRemapper::new(HashMap::new());
        bad_len.wrong_len = true;
        let bad_len_idx = FMIndexPlugin
            .load_index_with_remapping(
                src_store,
                &details,
                0,
                Some(Arc::new(bad_len)),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let err = bad_len_idx
            .search(
                &TextQuery::StringContains("doc_0001".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("returned 0 results for 1 inputs"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_fmindex_batch_remapper_budget_capacities_and_cancellation() {
        use std::sync::atomic::Ordering;

        // 1. Semaphore-rounded FMWorkingSetBudget proof for BOTH 250K (8.5 MiB) and
        //    1.1M (36 MiB) partitions with `with_batch_remapper = true`, plus zero
        //    overhead when `with_batch_remapper = false`.
        let budget = FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES);
        let file_250k: u64 = 8_500_000;
        let file_1m1: u64 = 36_000_000;

        // Zero-overhead check on non-batch paths.
        let io_250k_no_batch = FMWorkingSetBudget::io_reservation_bytes(file_250k, 250_000, false);
        let io_250k_batch = FMWorkingSetBudget::io_reservation_bytes(file_250k, 250_000, true);
        assert_eq!(
            io_250k_batch - io_250k_no_batch,
            FM_BATCH_REMAP_SCRATCH_BYTES + 250_000 * size_of::<u64>()
        );
        let hot_250k_no_batch =
            FMWorkingSetBudget::hot_resident_reservation_bytes(250_000, 4_096, 1_000_000, false);
        let hot_250k_batch =
            FMWorkingSetBudget::hot_resident_reservation_bytes(250_000, 4_096, 1_000_000, true);
        assert_eq!(
            hot_250k_batch - hot_250k_no_batch,
            FM_BATCH_REMAP_SCRATCH_BYTES + 250_000 * size_of::<u64>()
        );

        // 250K-row partition: IO peak = 30 MiB base + 10 MiB batch scratch + 2 MiB result = 42 MiB.
        let max_io_250k = (budget.max_permits / budget.permits_for_bytes(io_250k_batch)) as usize;
        let peak_io_250k = 30 * 1024 * 1024 + FM_BATCH_REMAP_SCRATCH_BYTES + 250_000 * 8;
        assert!(
            max_io_250k * peak_io_250k <= FM_WORKING_SET_BUDGET_BYTES,
            "250k batch IO concurrency {max_io_250k} * {peak_io_250k} > 256 MiB (res={io_250k_batch})"
        );
        // 250K-row rewrite with batch remapper: merge (36 + 10 = 46 MiB) and remap (38 + 10 = 48 MiB).
        let merge_250k = FMWorkingSetBudget::rewrite_reservation_bytes(file_250k, false, true);
        let remap_250k = FMWorkingSetBudget::rewrite_reservation_bytes(file_250k, true, true);
        assert!(
            (budget.max_permits / budget.permits_for_bytes(merge_250k)) as usize
                * (36 * 1024 * 1024 + FM_BATCH_REMAP_SCRATCH_BYTES)
                <= FM_WORKING_SET_BUDGET_BYTES
        );
        assert!(
            (budget.max_permits / budget.permits_for_bytes(remap_250k)) as usize
                * (38 * 1024 * 1024 + FM_BATCH_REMAP_SCRATCH_BYTES)
                <= FM_WORKING_SET_BUDGET_BYTES
        );

        // 1.1M-row partition: IO peak = (2.5 * 36M + 12 MiB) + 10 MiB scratch + 8.8 MiB result.
        let io_1m1_batch = FMWorkingSetBudget::io_reservation_bytes(file_1m1, 1_100_000, true);
        let max_io_1m1 = (budget.max_permits / budget.permits_for_bytes(io_1m1_batch)) as usize;
        let peak_io_1m1 = (file_1m1 as usize * 5 / 2)
            + 12 * 1024 * 1024
            + FM_BATCH_REMAP_SCRATCH_BYTES
            + 1_100_000 * 8;
        assert!(
            max_io_1m1 * peak_io_1m1 <= FM_WORKING_SET_BUDGET_BYTES,
            "1.1M batch IO concurrency {max_io_1m1} * {peak_io_1m1} > 256 MiB (res={io_1m1_batch})"
        );
        let hot_1m1_batch = FMWorkingSetBudget::hot_resident_reservation_bytes(
            1_100_000, 1_100_000, 2_200_000, true,
        );
        let max_hot_1m1 = (budget.max_permits / budget.permits_for_bytes(hot_1m1_batch)) as usize;
        // Hot resident peak: seen_docs (~137.5 KiB) + result (8.8 MiB exact-capped) + 10 MiB scratch.
        let peak_hot_1m1 =
            (1_100_000 / 8) + 1_100_000 * 8 + FM_BATCH_REMAP_SCRATCH_BYTES + 1024 * 1024;
        assert!(
            max_hot_1m1 * peak_hot_1m1 <= FM_WORKING_SET_BUDGET_BYTES,
            "1.1M batch hot concurrency {max_hot_1m1} * {peak_hot_1m1} > 256 MiB (res={hot_1m1_batch})"
        );

        // 2. Bounded `result.capacity() <= header.num_docs` on high-match and high-delete resident
        //    workloads (including powers-of-two + 1 where naive Vec::push would 2x overallocate).
        let num_docs = 5_000usize;
        let mut high_match = Vec::new();
        for i in 0..num_docs {
            push_bounded_row_addr(&mut high_match, i as u64, num_docs);
        }
        assert_eq!(high_match.len(), num_docs);
        assert!(
            high_match.capacity() <= num_docs,
            "capacity {} exceeded num_docs {num_docs}",
            high_match.capacity()
        );

        let tempdir = tempfile::tempdir().unwrap();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            Path::from_filesystem_path(tempdir.path()).unwrap(),
            Arc::new(LanceCache::no_cache()),
        ));
        let docs: Vec<(u64, String)> = (0..num_docs)
            .map(|i| {
                (
                    u64::from(RowAddress::new_from_parts(1, i as u32)),
                    format!("xx_{i}"),
                )
            })
            .collect();
        let doc_refs: Vec<(u64, &[u8])> = docs.iter().map(|(a, s)| (*a, s.as_bytes())).collect();
        let fm = FMIndex::build(&doc_refs).unwrap();
        write_fmindex(&fm, store.as_ref(), &fmindex_partition_path(0), None)
            .await
            .unwrap();
        let cap_cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(64 << 20),
        ));
        let cap_budget = Arc::new(FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES));
        let cap_idx = FMIndexScalarIndex::load_with_remapper_and_budget(
            store.clone(),
            None,
            &cap_cache,
            Arc::clone(&cap_budget),
        )
        .await
        .unwrap();
        cap_idx.prewarm().await.unwrap();
        let weak_cap_cache = WeakLanceCache::from(&cap_cache);
        let header = weak_cap_cache
            .try_get_immediate_with_key(&FMPartitionHeaderKey { partition_id: 0 })
            .unwrap();
        let directory =
            weak_cap_cache.try_get_immediate_with_key(&FMPartitionDirectoryKey { partition_id: 0 });
        let doc_map = weak_cap_cache
            .try_get_immediate_with_key(&FMPartitionDocMapKey { partition_id: 0 })
            .unwrap();
        // Locate all occurrences of "xx_" (one per document).
        let (lo, hi) = (
            header.c_table[b'x' as usize],
            header.c_table[b'x' as usize + 1],
        );

        let remapper_keep_all = Arc::new(TestBatchRemapper::new(HashMap::new()));
        let out_all = try_locate_resident_batch(
            0,
            &header,
            directory.as_deref(),
            &doc_map,
            &weak_cap_cache,
            remapper_keep_all.as_ref(),
            lo,
            hi,
            &cap_budget,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(out_all.len(), num_docs);
        assert!(out_all.capacity() <= num_docs);
        assert!(
            remapper_keep_all.max_seen_chunk.load(Ordering::SeqCst) <= FM_BATCH_REMAP_CHUNK_SIZE
        );

        let delete_99_pct: HashMap<u64, Option<u64>> = (0..num_docs)
            .map(|i| {
                let addr = u64::from(RowAddress::new_from_parts(1, i as u32));
                (addr, (i % 100 == 0).then_some(addr))
            })
            .collect();
        let remapper_sparse = Arc::new(TestBatchRemapper::new(delete_99_pct));
        let out_sparse = try_locate_resident_batch(
            0,
            &header,
            directory.as_deref(),
            &doc_map,
            &weak_cap_cache,
            remapper_sparse.as_ref(),
            lo,
            hi,
            &cap_budget,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(out_sparse.len(), 50);
        assert!(out_sparse.capacity() <= num_docs);
        assert!(remapper_sparse.max_seen_chunk.load(Ordering::SeqCst) <= FM_BATCH_REMAP_CHUNK_SIZE);

        // 3. Mid-translation cancellation releases `hot_permit` promptly.
        #[derive(Debug)]
        struct PausingRemapper {
            entered: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        }
        #[async_trait]
        impl BatchRowIdRemapper for PausingRemapper {
            async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
                self.entered.notify_one();
                self.release.notified().await;
                Ok(row_ids.iter().copied().map(Some).collect())
            }
        }
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let test_budget = Arc::new(FMWorkingSetBudget::new(FM_WORKING_SET_BUDGET_BYTES));
        let cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::QuickCacheBackend::with_capacity(64 << 20),
        ));
        let idx = FMIndexScalarIndex::load_with_remapper_and_budget(
            store,
            Some(FmRemapper::Batch(Arc::new(PausingRemapper {
                entered: Arc::clone(&entered),
                release,
            }))),
            &cache,
            Arc::clone(&test_budget),
        )
        .await
        .unwrap();
        idx.prewarm().await.unwrap();
        assert_eq!(test_budget.permits_in_use.load(Ordering::SeqCst), 0);

        let search_handle = tokio::spawn(async move {
            idx.search(
                &TextQuery::StringContains("xx_".into()),
                &crate::metrics::NoOpMetricsCollector,
            )
            .await
        });
        entered.notified().await;
        assert!(
            test_budget.permits_in_use.load(Ordering::SeqCst) > 0,
            "hot_permit must be held while async translation is in flight"
        );
        search_handle.abort();
        let _ = search_handle.await;
        assert_eq!(
            test_budget.permits_in_use.load(Ordering::SeqCst),
            0,
            "cancelling search mid-translation must release hot_permit"
        );
    }
}
