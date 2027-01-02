// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{InvertedIndexParams, index::*};

mod memory;
pub(super) mod memory_pool;
#[cfg(test)]
mod memory_pool_tests;
#[cfg(test)]
mod memory_tests;
mod pipeline;
mod remap;
use crate::scalar::RowAddrTranslatorRef;
use crate::scalar::inverted::document_tokenizer::DocType;
use crate::scalar::inverted::json::JsonTextStream;
use crate::scalar::inverted::tokenizer::LEGACY_BLOCK_SIZE;
use crate::scalar::inverted::tokenizer::document_tokenizer::LanceTokenizer;
use crate::scalar::lance_format::{
    FtsDocumentColumns, LanceIndexStore, exclusive_effective_upload_reservation,
    exclusive_runtime_upload_cap, index_file_copy_memory_bound_bytes,
    index_file_copy_uses_native_local_copy, index_file_rewrite_may_expand_encoding,
    index_file_write_upload_bound_bytes, index_file_write_uses_growing_cloud_parts,
    index_file_write_uses_local_writer, index_store_enforces_runtime_upload_cap,
    index_store_with_upload_memory_cap, lance_file_framing_overhead_bytes,
    next_growing_cloud_upload_cap, opened_index_file_version,
    select_rewrite_upload_store_and_bound, select_unknown_size_upload_store_and_bound,
};
#[cfg(test)]
use crate::scalar::lance_format::{
    index_file_rewrite_upload_bound_bytes, index_file_write_unknown_size_upload_bound_bytes,
};
use crate::scalar::{CreatedIndex, IndexFile, IndexReader, IndexStore, OldIndexDataFilter};
use crate::vector::graph::OrderedFloat;
use crate::{pbold, progress::IndexBuildProgress, progress::noop_progress};
use arrow::array::AsArray;
use arrow::datatypes;
use arrow_array::{Array, BinaryArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::memory_pool::{MemoryLimit, MemoryPool};
use futures::{StreamExt, TryStreamExt};
use lance_arrow::iter_str_array;
use lance_arrow::json::JsonEncoding;
use lance_bitpacking::{BitPacker, BitPacker4x};
use lance_core::cache::LanceCache;
use lance_core::deepsize::DeepSizeOf;
use lance_core::error::LanceOptionExt;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tokio::{
    capture_compute_concurrency, get_global_num_compute_intensive_cpus,
    get_num_compute_intensive_cpus, spawn_cpu,
};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_index_core::remapping::RowAddrTranslator;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_select::RowSetOps;
pub(super) use memory::constrained_posting_read_chunk_target_bytes;
use memory::{
    FtsBuildMemoryInputs, FtsBuildMemoryPolicy, PartitionWriteOptions, bounded_write_store,
    resolve_num_workers_with_cgroup, validate_memory_limit,
};
use memory_pool::{
    AcquireError, DrainGuard, FtsMemoryBroker, FtsMemoryStats, IngestWorkerGuard, SegmentLease,
    vec_bulk_reserve_growth_bound_bytes, vec_growth_bound_bytes,
};
#[cfg(test)]
use remap::{
    REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES, StreamRemapKnobInputs, plan_stream_remap_knobs,
    remap_concurrency,
};
pub(super) use remap::{
    RemappedColumns, estimate_doc_write_batch_bytes, select_doc_write_store_and_upload_bound,
};
use remap::{
    document_columns, fixed_data_type_width, refresh_covering_documents,
    validate_remapped_docs_read_budget, write_remapped_docs,
};
use roaring::RoaringBitmap;
use smallvec::SmallVec;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::LazyLock;
use std::time::{Duration, Instant};
use std::{fmt::Debug, sync::atomic::AtomicU64};
use tokio::task::JoinSet;
use tracing::instrument;

// The legacy bitpacking block size. Position streams still use this block size;
// FTS posting blocks choose their physical bitpacker from the configured
// InvertedIndexParams::block_size.
pub const BLOCK_SIZE: usize = BitPacker4x::BLOCK_LEN;

// The default number of workers to use for FTS builds.
// By default this is roughly `num_cpus / 2`, but it can be overridden
// with `LANCE_FTS_NUM_SHARDS`.
pub static LANCE_FTS_NUM_SHARDS: LazyLock<usize> = LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or("LANCE_FTS_NUM_SHARDS", default_num_workers(), 0)
});
// The default per-worker memory limit in MiB for FTS builds.
pub static LANCE_FTS_PARTITION_SIZE: LazyLock<u64> = LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or("LANCE_FTS_PARTITION_SIZE", 2048, 0)
});
static LANCE_FTS_WRITE_QUEUE_SIZE: LazyLock<usize> = LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or("LANCE_FTS_WRITE_QUEUE_SIZE", 4, 0)
});
static LANCE_FTS_POSTING_BATCH_ROWS: LazyLock<usize> = LazyLock::new(|| {
    lance_core::utils::parse::parse_env_int_or("LANCE_FTS_POSTING_BATCH_ROWS", 4096, 0)
});
const MAX_RETAINED_TOKEN_IDS: usize = 8 * 1024;
// Bound the payload copied into each v3 write batch. A single posting can
// exceed this target; it remains indivisible in the current format.
const POSTING_BATCH_BYTES: usize = 8 * 1024 * 1024;

fn default_num_workers() -> usize {
    std::cmp::max(1, get_global_num_compute_intensive_cpus())
}

/// Resolve the indexing worker count, including environment defaults and the
/// available compute parallelism. Input scans can use this count to scale
/// decoding concurrency to the builder's consumer parallelism.
///
/// ```
/// use lance_index::scalar::inverted::{InvertedIndexParams, builder::resolve_num_workers};
///
/// let params = InvertedIndexParams::default().num_workers(1);
/// assert_eq!(resolve_num_workers(&params), 1);
/// ```
pub fn resolve_num_workers(params: &InvertedIndexParams) -> usize {
    let max_workers = get_num_compute_intensive_cpus().max(1);
    resolve_num_workers_with_cgroup(params, max_workers)
}

/// Compute pool-backed flush serialization headroom for constrained Linux
/// cgroups (`< 2 GiB`).
///
/// When `policy.single_doc_memory_limit_bytes` is `None` (default constrained
/// cgroup auto-sizing), `memory.rs` already halved the cgroup's `limit / 4`
/// worker budget (`total_pool_bytes = limit / 8`), leaving the other half
/// outside the pool for flush serialization working set. Adding extra headroom
/// inside that already-halved pool would double-reserve memory and cause
/// excessive partition flushes.
///
/// When an explicit memory cap (`memory_limit_mb` or `LANCE_FTS_PARTITION_SIZE`)
/// bypasses that `/ 2` division inside a constrained cgroup, reserve flush
/// working-set headroom directly inside DataFusion's `MemoryReservation` (no
/// private worker watermark), capped so fixed write buffers never consume more
/// than `pool_limit / 8` and any single document up to
/// `pool_limit / num_workers` still fits once sibling workers drain.
fn resolve_flush_headroom_policy(
    policy: &memory::FtsBuildMemoryPolicy,
    pool_limit: MemoryLimit,
    num_workers: usize,
) -> memory_pool::FlushHeadroomPolicy {
    if policy.constrained_cgroup_limit.is_none()
        || policy.single_doc_memory_limit_bytes.is_none()
        || num_workers <= 1
    {
        return memory_pool::FlushHeadroomPolicy::default();
    }
    let max_worker_multiplier = num_workers.saturating_sub(1).min(2);
    let fixed_bytes = match pool_limit {
        MemoryLimit::Finite(pool_limit) => {
            let per_worker_share = pool_limit / num_workers;
            let single_doc_with_headroom =
                per_worker_share.saturating_mul(1 + max_worker_multiplier);
            let slack = pool_limit.saturating_sub(single_doc_with_headroom);
            let fixed_cap = slack.min(pool_limit / 8);
            let fixed_raw = policy
                .write_buffer_bytes
                .unwrap_or(0)
                .saturating_add(policy.write_options.posting_batch_bytes as u64);
            usize::try_from(fixed_raw)
                .unwrap_or(usize::MAX)
                .min(fixed_cap)
        }
        _ => 0,
    };
    memory_pool::FlushHeadroomPolicy {
        fixed_bytes,
        max_worker_multiplier,
    }
}

/// Merge the workers' leftover tail builders into as few partitions as the
/// memory budget allows. Folding unconditionally would collapse every build
/// whose workers never hit the flush threshold into a single partition, which
/// destroys intra-query parallelism, so a partition only takes builders while
/// it stays under the same per-partition budget as the flush path.
///
/// Merging runs in rounds whose groups are merged concurrently. A round plans
/// its groups from the sum of the builders' memory sizes, which overestimates
/// the merged size: every worker keeps its own dictionary entry and posting
/// list builder for each token it saw, and merging deduplicates them. The next
/// round plans again from the merged sizes, until no two adjacent builders fit
/// together. Every two adjacent partitions then reach the budget, so the
/// partition count stays below 2 * merged_memory / memory_limit_bytes + 1
/// however many workers produced tails.
#[cfg(test)]
async fn merge_tail_partitions(
    tails: Vec<TailPartition>,
    memory_limit_bytes: u64,
) -> Result<Vec<InnerBuilder>> {
    let merged = merge_tail_partitions_with_parallelism(
        tails,
        memory_limit_bytes,
        get_num_compute_intensive_cpus().max(1),
    )
    .await?;
    Ok(merged.into_iter().map(|tail| tail.builder).collect())
}

async fn merge_tail_partitions_with_parallelism(
    mut tails: Vec<TailPartition>,
    memory_limit_bytes: u64,
    max_parallelism: usize,
) -> Result<Vec<TailPartition>> {
    let max_parallelism = max_parallelism.max(1);
    loop {
        let groups =
            spawn_cpu(move || Result::Ok(group_tail_builders(tails, memory_limit_bytes))).await?;
        let results: Vec<(Vec<TailPartition>, bool)> = futures::stream::iter(
            groups
                .into_iter()
                .map(|group| spawn_cpu(move || merge_tail_group(group))),
        )
        .buffered(max_parallelism)
        .try_collect()
        .await?;
        let mut any_merged = false;
        let mut next_tails = Vec::new();
        for (group_tails, merged_any) in results {
            any_merged |= merged_any;
            next_tails.extend(group_tails);
        }
        tails = next_tails;
        if !any_merged {
            return Ok(tails);
        }
    }
}

/// Split `tails` into consecutive groups whose summed memory sizes stay
/// under `memory_limit_bytes`.
fn group_tail_builders(
    tails: Vec<TailPartition>,
    memory_limit_bytes: u64,
) -> Vec<Vec<TailPartition>> {
    let mut groups: Vec<Vec<TailPartition>> = Vec::new();
    let mut group_memory_size = 0u64;
    let mut group_num_docs = 0usize;
    let mut empty_coordinate_tail: Option<TailPartition> = None;
    for tail in tails {
        if tail.builder.is_empty() {
            if tail.builder.docs.coordinate_rank() > 0 && empty_coordinate_tail.is_none() {
                empty_coordinate_tail = Some(tail);
            }
            continue;
        }
        let memory_size = tail.memory_size();
        let num_docs = tail.builder.docs.len();
        match groups.last_mut() {
            Some(group)
                if group_memory_size.saturating_add(memory_size) < memory_limit_bytes
                    && group_num_docs.saturating_add(num_docs) <= u32::MAX as usize =>
            {
                group.push(tail);
                group_memory_size += memory_size;
                group_num_docs += num_docs;
            }
            _ => {
                groups.push(vec![tail]);
                group_memory_size = memory_size;
                group_num_docs = num_docs;
            }
        }
    }
    if groups.is_empty()
        && let Some(tail) = empty_coordinate_tail
    {
        groups.push(vec![tail]);
    }
    groups
}

fn merge_tail_group(group: Vec<TailPartition>) -> Result<(Vec<TailPartition>, bool)> {
    let mut iter = group.into_iter();
    let mut current = iter
        .next()
        .ok_or_else(|| Error::internal("tail partition group is empty".to_owned()))?;
    let mut output = Vec::new();
    let mut merged_any = false;
    for mut next in iter {
        if let (Some(current_lease), Some(next_lease)) = (current.lease.as_mut(), next.lease.take())
        {
            let broker = current_lease.broker().clone();
            let mut merge_credit = broker.new_tail_lease();
            let mut scratch_lease = broker.new_tail_lease();

            // Fast tier for tails with incrementally tracked stats: probe a
            // sound O(1) conservative upper bound before paying an O(V)
            // token-dictionary admission scan. On ample memory this succeeds on
            // the first try with zero extra hash lookups; on tight pools it
            // silently falls back to the exact per-token scan.
            let mut admitted = false;
            if let (
                Some(cur_posting_bytes),
                Some(next_posting_bytes),
                Some(cur_entries),
                Some(next_entries),
                Some(cur_occurrences),
                Some(next_occurrences),
            ) = (
                current.posting_bytes,
                next.posting_bytes,
                current.total_posting_entries,
                next.total_posting_entries,
                current.total_token_occurrences,
                next.total_token_occurrences,
            ) {
                let (fast_retained, fast_scratch) =
                    current.builder.conservative_merge_admission_bytes(
                        &next.builder,
                        cur_posting_bytes,
                        next_posting_bytes,
                        cur_entries.saturating_add(next_entries),
                        cur_occurrences.saturating_add(next_occurrences),
                        next_occurrences,
                    );
                if merge_credit.try_grow_optimistic(fast_retained)
                    && scratch_lease.try_grow_optimistic(fast_scratch)
                {
                    admitted = true;
                } else {
                    scratch_lease.release_all();
                    merge_credit.release_all();
                }
            }

            if !admitted {
                let (retained_growth, transient_scratch) = current
                    .builder
                    .estimate_merge_admission_bytes(&next.builder)?;
                if merge_credit.try_grow(retained_growth).is_ok()
                    && scratch_lease.try_grow(transient_scratch).is_ok()
                {
                    admitted = true;
                }
            }

            if admitted {
                let posting_delta = current.builder.merge_from_with_size_delta(next.builder)?;
                drop(scratch_lease);
                current.posting_bytes = current
                    .posting_bytes
                    .map(|bytes| bytes.saturating_add_signed(posting_delta as isize));
                current.total_posting_entries = current
                    .total_posting_entries
                    .zip(next.total_posting_entries)
                    .map(|(a, b)| a.saturating_add(b));
                current.total_token_occurrences = current
                    .total_token_occurrences
                    .zip(next.total_token_occurrences)
                    .map(|(a, b)| a.saturating_add(b));
                let _ = current_lease.absorb(next_lease);
                let _ = current_lease.absorb(merge_credit);
                let actual_bytes = match current.posting_bytes {
                    Some(bytes) => current.builder.outer_memory_size() + bytes,
                    None => current.builder.memory_size() as usize,
                };
                current_lease.sync_down_to(actual_bytes);
                merged_any = true;
            } else {
                broker
                    .stats()
                    .merge_admission_denials
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(scratch_lease);
                drop(merge_credit);
                next.lease = Some(next_lease);
                output.push(current);
                current = next;
            }
        } else {
            let posting_delta = current.builder.merge_from_with_size_delta(next.builder)?;
            current.posting_bytes = current
                .posting_bytes
                .map(|bytes| bytes.saturating_add_signed(posting_delta as isize));
            current.total_posting_entries = current
                .total_posting_entries
                .zip(next.total_posting_entries)
                .map(|(a, b)| a.saturating_add(b));
            current.total_token_occurrences = current
                .total_token_occurrences
                .zip(next.total_token_occurrences)
                .map(|(a, b)| a.saturating_add(b));
            merged_any = true;
        }
    }
    output.push(current);
    Ok((output, merged_any))
}

#[derive(Debug)]
pub struct InvertedIndexBuilder {
    params: InvertedIndexParams,
    pub(crate) partitions: Vec<u64>,
    new_partitions: Vec<u64>,
    partition_ids: Arc<AtomicU64>,
    fragment_mask: Option<u64>,
    token_set_format: TokenSetFormat,
    format_version: InvertedListFormatVersion,
    posting_tail_codec: PostingTailCodec,
    src_store: Option<Arc<dyn IndexStore>>,
    progress: Arc<dyn IndexBuildProgress>,
    deleted_fragments: RoaringBitmap,
    memory: FtsBuildMemoryInputs,
    /// The column documents' identities are written under, derived from the
    /// `index_version` the build will be committed at (see
    /// [`Self::at_index_version`]). Defaults to the row-address domain every
    /// fresh build is committed in, so only a build that will be labelled a
    /// pre-migration version has to say so.
    identity_column: &'static str,
    /// Optional externally supplied per-build `MemoryPool`. When `None`, the
    /// build creates a `FairSpillPool` sized from the resolved build memory
    /// policy.
    memory_pool: Option<Arc<dyn MemoryPool>>,
    memory_stats: Arc<FtsMemoryStats>,
}

impl InvertedIndexBuilder {
    pub fn new(params: InvertedIndexParams) -> Self {
        Self::from_existing_index(
            params,
            None,
            Vec::new(),
            TokenSetFormat::default(),
            None,
            RoaringBitmap::new(),
        )
    }

    /// Build a complete segment with no fragment mask. Passing a mask causes
    /// build operations to fail because shared UUID builds have been retired.
    #[deprecated(note = "Use InvertedIndexBuilder::new for independent FTS segments")]
    pub fn new_with_fragment_mask(params: InvertedIndexParams, fragment_mask: Option<u64>) -> Self {
        Self::from_existing_index(
            params,
            None,
            Vec::new(),
            TokenSetFormat::default(),
            fragment_mask,
            RoaringBitmap::new(),
        )
    }

    /// Create a builder from existing complete segment partitions.
    ///
    /// Pass `None` for `fragment_mask`; shared UUID build masks are rejected
    /// before any build or remap writes are performed.
    pub fn from_existing_index(
        params: InvertedIndexParams,
        store: Option<Arc<dyn IndexStore>>,
        partitions: Vec<u64>,
        token_set_format: TokenSetFormat,
        fragment_mask: Option<u64>,
        deleted_fragments: RoaringBitmap,
    ) -> Self {
        let format_version = params.resolved_format_version();
        let memory = FtsBuildMemoryInputs::capture(&params);
        Self {
            params,
            partitions,
            new_partitions: Vec::new(),
            partition_ids: Arc::new(AtomicU64::new(0)),
            src_store: store,
            token_set_format,
            fragment_mask,
            format_version,
            posting_tail_codec: format_version.posting_tail_codec(),
            progress: noop_progress(),
            deleted_fragments,
            memory,
            identity_column: ROW_ADDR,
            memory_pool: None,
            memory_stats: Arc::new(FtsMemoryStats::default()),
        }
    }

    /// Like `memory_limit_mb`, at byte granularity, so tests can split a small
    /// corpus into several partitions.
    #[cfg(test)]
    pub(crate) fn with_memory_limit_bytes(mut self, memory_limit_bytes: u64) -> Self {
        self.memory.explicit_limit_bytes = Some(memory_limit_bytes);
        self
    }

    fn memory_policy(&self) -> FtsBuildMemoryPolicy {
        self.memory.policy(resolve_num_workers(&self.params))
    }

    #[allow(dead_code)]
    pub(crate) fn with_memory_pool(mut self, memory_pool: Arc<dyn MemoryPool>) -> Self {
        self.memory_pool = Some(memory_pool);
        self
    }

    #[cfg(test)]
    pub(crate) fn memory_stats(&self) -> memory_pool::FtsMemoryStatsSnapshot {
        self.memory_stats.snapshot()
    }

    /// Build a segment that will be committed at `index_version`, which decides
    /// the column documents' identities are written under.
    ///
    /// Taking the version rather than the column is what keeps the two from
    /// being chosen in different places and disagreeing -- see
    /// [`InvertedIndexPlugin::identity_column_for_version`](crate::scalar::inverted::InvertedIndexPlugin::identity_column_for_version).
    pub fn at_index_version(mut self, index_version: u32) -> Self {
        self.identity_column =
            crate::scalar::inverted::InvertedIndexPlugin::identity_column_for_version(
                index_version,
            );
        self
    }

    pub(crate) fn identity_column(&self) -> &'static str {
        self.identity_column
    }

    fn validate_build(&self) -> Result<()> {
        if let Some(mask) = self.fragment_mask {
            return Err(Error::invalid_input(format!(
                "FTS fragment_mask {mask} is no longer supported. Build independent segments."
            )));
        }
        validate_memory_limit(&self.params)?;
        validate_format_version_block_size(self.format_version, self.params.block_size)
    }

    pub fn with_posting_tail_codec(mut self, posting_tail_codec: PostingTailCodec) -> Self {
        self.format_version = InvertedListFormatVersion::from_posting_tail_codec_and_block_size(
            posting_tail_codec,
            self.params.block_size,
        )
        .expect("invalid posting tail codec for posting block size");
        self.posting_tail_codec = posting_tail_codec;
        self
    }

    pub fn with_format_version(mut self, format_version: InvertedListFormatVersion) -> Self {
        self.format_version = format_version;
        self.posting_tail_codec = format_version.posting_tail_codec();
        self
    }

    pub fn with_token_set_format(mut self, token_set_format: TokenSetFormat) -> Self {
        self.token_set_format = token_set_format;
        self
    }

    pub fn with_progress(mut self, progress: Arc<dyn IndexBuildProgress>) -> Self {
        self.progress = progress;
        self
    }

    pub(super) fn into_created_index(
        self,
        files: Vec<IndexFile>,
        index_version: u32,
    ) -> Result<CreatedIndex> {
        // The stored tokenizer parameters omit the posting format. Report the version
        // this builder wrote, including when it preserved a non-default source format.
        let params = self.params.format_version(self.format_version);
        let details = pbold::InvertedIndexDetails::try_from(&params)?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&details)?,
            index_version,
            files,
        })
    }

    pub async fn update(
        &mut self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<crate::scalar::OldIndexDataFilter>,
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("FTS builder")?;
        self.validate_build()?;
        let schema = new_data.schema();
        let doc_col = schema.field(0).name();

        // infer lance_tokenizer based on document type
        if self.params.lance_tokenizer.is_none() {
            let schema = new_data.schema();
            let field = schema.column_with_name(doc_col).expect_ok()?.1;
            let doc_type = DocType::try_from(field)?;
            self.params.lance_tokenizer = Some(doc_type.as_ref().to_string());
        }

        let new_data = document_input(new_data, doc_col)?;

        self.progress
            .stage_start("tokenize_docs", None, "rows")
            .await?;
        let files = self.update_index(new_data, dest_store).await?;

        if let Some(
            OldIndexDataFilter::Fragments { to_remove, .. }
            | OldIndexDataFilter::RowAddresses { to_remove, .. },
        ) = old_data_filter
        {
            self.deleted_fragments.extend(to_remove);
        }

        self.progress.stage_complete("tokenize_docs").await?;
        let options = if self.partitions.is_empty() {
            FinalizeOptions::copy_only()
        } else {
            FinalizeOptions::default()
        };
        self.write(dest_store, files, options).await
    }

    pub async fn update_from_segments(
        &mut self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_segments: &[Arc<InvertedIndex>],
        old_data_filters: &[Option<crate::scalar::OldIndexDataFilter>],
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("FTS builder")?;
        if old_data_filters.len() != old_segments.len() {
            return Err(Error::invalid_input(format!(
                "inverted merge: expected one old-data filter per source segment \
                 (segments={}, filters={})",
                old_segments.len(),
                old_data_filters.len()
            )));
        }
        let total = old_segments
            .iter()
            .map(|index| index.partitions.len() as u64)
            .sum();
        let all_segments_resident_bytes: usize = old_segments
            .iter()
            .flat_map(|seg| seg.partitions.iter())
            .map(|p| {
                p.tokens
                    .deep_size_of()
                    .saturating_add(p.inverted_list.deep_size_of())
            })
            .sum();
        let sources = futures::stream::iter(
            old_segments
                .iter()
                .cloned()
                .zip(old_data_filters.iter().cloned())
                .map(Ok),
        );
        self.update_from_source_stream_with_resident_bytes(
            new_data,
            dest_store,
            sources.boxed(),
            Some(total),
            all_segments_resident_bytes,
            0,
        )
        .await
    }

    #[cfg(test)]
    pub(super) async fn update_from_source_stream(
        &mut self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        sources: futures::stream::BoxStream<
            '_,
            Result<(Arc<InvertedIndex>, Option<OldIndexDataFilter>)>,
        >,
        total_partitions: Option<u64>,
    ) -> Result<Vec<IndexFile>> {
        self.update_from_source_stream_with_resident_bytes(
            new_data,
            dest_store,
            sources,
            total_partitions,
            0,
            0,
        )
        .await
    }

    pub(super) async fn update_from_source_stream_with_resident_bytes(
        &mut self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        sources: futures::stream::BoxStream<
            '_,
            Result<(Arc<InvertedIndex>, Option<OldIndexDataFilter>)>,
        >,
        total_partitions: Option<u64>,
        retained_segments_resident_bytes: usize,
        peeked_second_resident_bytes: usize,
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("FTS source update")?;
        self.validate_build()?;
        let schema = new_data.schema();
        let doc_col = schema.field(0).name();

        if self.params.lance_tokenizer.is_none() {
            let field = schema.column_with_name(doc_col).expect_ok()?.1;
            let doc_type = DocType::try_from(field)?;
            self.params.lance_tokenizer = Some(doc_type.as_ref().to_string());
        }

        let (mut files, packed_partitions) = Box::pin(self.merge_existing_segments(
            dest_store,
            sources,
            total_partitions,
            retained_segments_resident_bytes,
            peeked_second_resident_bytes,
        ))
        .await?;
        let post_merge_partitions = self.new_partitions.len();

        let new_data = document_input(new_data, doc_col)?;

        self.progress
            .stage_start("tokenize_docs", None, "rows")
            .await?;
        files.extend(self.update_index(new_data, dest_store).await?);
        self.progress.stage_complete("tokenize_docs").await?;

        // `merge_existing_segments` already packs source partitions up to the
        // decoded memory budget. When `new_data` adds no partitions, skip the
        // redundant second consolidation pass completely; when `new_data` does
        // add partitions, only consolidate new partitions plus any under-filled
        // merge tail instead of re-decoding already-packed merged partitions.
        let finalize_options = if self.new_partitions.len() == post_merge_partitions {
            FinalizeOptions::copy_only()
        } else {
            FinalizeOptions::default()
        };
        Box::pin(self.write_with_packed_partitions(
            dest_store,
            files,
            finalize_options,
            &packed_partitions,
        ))
        .await
    }

    async fn merge_existing_segments(
        &mut self,
        dest_store: &dyn IndexStore,
        mut sources: futures::stream::BoxStream<
            '_,
            Result<(Arc<InvertedIndex>, Option<OldIndexDataFilter>)>,
        >,
        total_partitions: Option<u64>,
        retained_segments_resident_bytes: usize,
        mut peeked_next_resident_bytes: usize,
    ) -> Result<(Vec<IndexFile>, BTreeSet<u64>)> {
        let policy = self.memory_policy();
        let total_budget_bytes = self
            .memory
            .finalize_budget_bytes(policy.worker_memory_limit_bytes);
        let (_, group_max_decoded_bytes) =
            consolidation_limits(policy.worker_memory_limit_bytes, total_budget_bytes);
        let memory_limit_bytes = if let Some(cgroup_limit) = policy.constrained_cgroup_limit {
            if self.memory.explicit_limit_bytes.is_none() {
                group_max_decoded_bytes
            } else {
                policy
                    .worker_memory_limit_bytes
                    .min((cgroup_limit / 16).max(1))
            }
        } else {
            policy.worker_memory_limit_bytes
        };
        let dest_store = bounded_write_store(dest_store, &policy)?;
        let read_chunk_target_bytes =
            constrained_posting_read_chunk_target_bytes(policy.constrained_cgroup_limit);
        let mut merged: Option<InnerBuilder> = None;
        let mut files = Vec::new();
        let mut packed_partitions = BTreeSet::new();
        self.progress
            .stage_start("merge_fts_partitions", total_partitions, "partitions")
            .await?;
        let mut processed = 0;
        let mut segment_idx = 0usize;
        while let Some((index, old_data_filter)) = sources.try_next().await? {
            let extra_peeked_resident_bytes = if segment_idx == 0 {
                std::mem::take(&mut peeked_next_resident_bytes)
            } else {
                0
            };
            segment_idx += 1;
            if old_data_filter.is_none() {
                self.deleted_fragments
                    .extend(index.deleted_fragments().iter());
            }
            let (partitions, index_exclusively_owned) = match Arc::try_unwrap(index) {
                Ok(owned) => match Arc::try_unwrap(owned.partitions) {
                    Ok(vec) => (vec, true),
                    Err(shared) => (shared.as_ref().clone(), false),
                },
                Err(shared) => (shared.partitions.as_ref().clone(), false),
            };
            let mut live_sibling_resident_bytes: usize = partitions
                .iter()
                .map(|p| {
                    p.tokens
                        .deep_size_of()
                        .saturating_add(p.inverted_list.deep_size_of())
                })
                .sum();
            for partition in partitions {
                let this_resident_bytes = partition
                    .tokens
                    .deep_size_of()
                    .saturating_add(partition.inverted_list.deep_size_of());
                let this_uniquely_owned =
                    index_exclusively_owned && Arc::strong_count(&partition) == 1;
                let other_live_resident_bytes = retained_segments_resident_bytes
                    .max(live_sibling_resident_bytes.saturating_add(extra_peeked_resident_bytes))
                    .saturating_sub(this_resident_bytes);
                let partition = Arc::unwrap_or_clone(partition);
                let estimated_incoming = estimate_partition_decoded_bytes(&partition);

                if estimated_incoming >= memory_limit_bytes && !partition.is_legacy() {
                    let mut reserved_output_id: Option<u64> = None;
                    let base_stream_budget_bytes = if self.memory.explicit_limit_bytes == Some(0) {
                        1 << 20
                    } else {
                        self.memory
                            .finalize_budget_bytes(policy.worker_memory_limit_bytes)
                    };
                    let stream_strict_limit = policy.constrained_cgroup_limit.is_some()
                        || self.memory.explicit_limit_bytes.is_some()
                        || self.memory.cgroup_limit.is_some();
                    let stream_budget_bytes =
                        base_stream_budget_bytes.saturating_sub(other_live_resident_bytes as u64);
                    let (stream_dest_store, applied_stream_write_buffer) = {
                        let explicit = self.memory.explicit_limit_bytes.map(|_| {
                            let limit = stream_budget_bytes.max(1);
                            (limit / 8).clamp(64 << 10, 8 << 20).min(limit)
                        });
                        let requested = match (policy.write_buffer_bytes, explicit) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        };
                        if let Some(bytes) = requested {
                            match dest_store.with_write_buffer_size(bytes.max(1)) {
                                Ok(bounded) => (bounded, Some(bytes.max(1))),
                                Err(Error::NotSupported { .. }) => (dest_store.clone(), None),
                                Err(err) => return Err(err),
                            }
                        } else {
                            (dest_store.clone(), None)
                        }
                    };
                    let format_matches = partition.format_version().ok()
                        == Some(self.format_version)
                        && partition.inverted_list.block_size() == self.params.block_size
                        && partition.token_set_format() == self.token_set_format
                        && partition.docs.identity_column() == self.identity_column;
                    if format_matches
                        && partition
                            .can_copy_unchanged(old_data_filter.as_ref())
                            .await?
                    {
                        if (policy.write_options.sequential_writes || stream_strict_limit)
                            && let Some(accumulated) = merged.take()
                        {
                            let flushed_id = self
                                .write_new_partition_with_options(
                                    dest_store.as_ref(),
                                    accumulated,
                                    policy.write_options,
                                    &mut files,
                                )
                                .await?;
                            packed_partitions.insert(flushed_id);
                        }
                        let old_id = partition.id();
                        let source_store = partition.store_arc();
                        let refresh_covering = document_columns(dest_store.as_ref()).is_some();
                        let mut refresh_doc_store = stream_dest_store.clone();
                        if stream_strict_limit {
                            let budget_usize =
                                usize::try_from(base_stream_budget_bytes).unwrap_or(usize::MAX);
                            let copy_live_resident =
                                other_live_resident_bytes.saturating_add(this_resident_bytes);
                            if copy_live_resident >= budget_usize {
                                return Err(Error::backpressure(format!(
                                    "FTS unchanged partition {old_id} copy resident state \
                                     ({copy_live_resident} bytes) exceeds strict memory budget \
                                     of {budget_usize} bytes"
                                )));
                            }
                            let need_copy_sizes = !index_file_copy_uses_native_local_copy(
                                source_store.as_ref(),
                                dest_store.as_ref(),
                            );
                            let file_sizes: HashMap<String, u64> =
                                if need_copy_sizes || refresh_covering {
                                    source_store
                                        .list_files_with_sizes()
                                        .await?
                                        .into_iter()
                                        .map(|f| (f.path, f.size_bytes))
                                        .collect()
                                } else {
                                    HashMap::new()
                                };
                            for suffix in PARTITION_FILE_SUFFIXES {
                                let src_path = partition_file_path(old_id, suffix);
                                if suffix == DOCS_FILE
                                    && let Some((doc_cols, cov_budget)) =
                                        document_columns(dest_store.as_ref())
                                {
                                    let reader = source_store.open_index_file(&src_path).await?;
                                    let mut projection =
                                        vec![partition.docs.identity_column(), NUM_TOKEN_COL];
                                    projection.extend(
                                        super::stored_document_coordinates(reader.schema())
                                            .iter()
                                            .map(|field| field.name.as_str()),
                                    );
                                    let scoring =
                                        Schema::from(&reader.schema().project(&projection)?);
                                    let base_schema = Schema::new(scoring.fields);
                                    let full_schema = doc_cols.schema(&base_schema);
                                    let batch_rows =
                                        memory::covering_batch_rows(&full_schema, cov_budget)
                                            .min(reader.num_rows());
                                    let (_, doc_row_bytes) =
                                        partition.docs.estimated_docset_load_bytes();
                                    let fixed_extra_row_bytes: Option<usize> = full_schema
                                        .fields
                                        .iter()
                                        .skip(base_schema.fields.len())
                                        .try_fold(0usize, |acc, field| {
                                            acc.checked_add(fixed_data_type_width(
                                                field.data_type(),
                                            )?)
                                        });
                                    let Some(extra) = fixed_extra_row_bytes else {
                                        return Err(Error::backpressure(format!(
                                            "FTS unchanged partition {old_id} covering refresh \
                                             contains variable-width dataset covering columns \
                                             whose gather size cannot be bounded under strict \
                                             memory budget of {budget_usize} bytes"
                                        )));
                                    };
                                    let refresh_batch_bytes = batch_rows.saturating_mul(
                                        doc_row_bytes.saturating_mul(2).saturating_add(extra),
                                    );
                                    let surviving_docs = reader.num_rows() as u64;
                                    let base_doc_bytes =
                                        file_sizes.get(&src_path).copied().unwrap_or(0).max(
                                            surviving_docs.saturating_mul(doc_row_bytes as u64),
                                        );
                                    let payload_bytes = base_doc_bytes.saturating_add(
                                        surviving_docs.saturating_mul(extra as u64),
                                    );
                                    let est_output_bytes = payload_bytes.saturating_add(
                                        lance_file_framing_overhead_bytes(
                                            payload_bytes,
                                            surviving_docs,
                                            full_schema.fields.len(),
                                        ),
                                    );
                                    let doc_upload = index_file_write_upload_bound_bytes(
                                        stream_dest_store.as_ref(),
                                        Some(est_output_bytes),
                                    );
                                    let doc_writer_retained = applied_stream_write_buffer
                                        .and_then(|b| usize::try_from(b).ok())
                                        .unwrap_or_else(|| {
                                            full_schema.fields.len().saturating_mul(8 << 20)
                                        });
                                    let refresh_non_upload = copy_live_resident
                                        .saturating_add(refresh_batch_bytes)
                                        .saturating_add(doc_writer_retained);
                                    let refresh_peak =
                                        refresh_non_upload.saturating_add(doc_upload);
                                    let Some(refresh_upload_cap) = exclusive_runtime_upload_cap(
                                        stream_dest_store.as_ref(),
                                        doc_upload,
                                        budget_usize.saturating_sub(refresh_non_upload),
                                    ) else {
                                        return Err(Error::backpressure(format!(
                                            "FTS unchanged partition {old_id} covering refresh \
                                             requires {refresh_peak} bytes \
                                             (resident={copy_live_resident}, batch={refresh_batch_bytes}, \
                                             writer={doc_writer_retained}, upload={doc_upload}), \
                                             exceeding strict memory budget of {budget_usize} bytes"
                                        )));
                                    };
                                    refresh_doc_store = index_store_with_upload_memory_cap(
                                        stream_dest_store.as_ref(),
                                        refresh_upload_cap,
                                    );
                                    continue;
                                }
                                let file_size = file_sizes.get(&src_path).copied().or_else(|| {
                                    (suffix == INVERT_LIST_FILE)
                                        .then(|| partition.inverted_list.file_size_bytes())
                                        .flatten()
                                });
                                let copy_bound = index_file_copy_memory_bound_bytes(
                                    source_store.as_ref(),
                                    dest_store.as_ref(),
                                    file_size,
                                );
                                let copy_peak = copy_live_resident.saturating_add(copy_bound);
                                if copy_peak > budget_usize {
                                    return Err(Error::backpressure(format!(
                                        "FTS unchanged partition {old_id} streaming copy of \
                                         {src_path} requires {copy_peak} bytes \
                                         (resident={copy_live_resident}, copy_bound={copy_bound}), \
                                         exceeding strict memory budget of {budget_usize} bytes"
                                    )));
                                }
                            }
                        }
                        let new_id = self
                            .partition_id_allocator()
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let mut copied_files = Vec::with_capacity(PARTITION_FILE_SUFFIXES.len());
                        let mut copy_not_supported = false;
                        for suffix in PARTITION_FILE_SUFFIXES {
                            // Unchanged postings can be copied. Covering values are
                            // gathered against the pinned merge snapshot.
                            if suffix == DOCS_FILE
                                && let Some(columns) = document_columns(stream_dest_store.as_ref())
                            {
                                let reader =
                                    source_store.open_index_file(&doc_file_path(old_id)).await?;
                                copied_files.push(
                                    refresh_covering_documents(
                                        reader.as_ref(),
                                        partition.docs.identity_column(),
                                        columns,
                                        refresh_doc_store.as_ref(),
                                        &doc_file_path(new_id),
                                    )
                                    .await?,
                                );
                                continue;
                            }
                            match source_store
                                .copy_index_file_to_with_observer(
                                    &partition_file_path(old_id, suffix),
                                    &partition_file_path(new_id, suffix),
                                    dest_store.as_ref(),
                                    self.progress.copy_observer(),
                                )
                                .await
                            {
                                Ok(file) => copied_files.push(file),
                                Err(Error::NotSupported { .. }) => {
                                    copy_not_supported = true;
                                    break;
                                }
                                Err(err) => return Err(err),
                            }
                        }
                        if !copy_not_supported {
                            drop(partition);
                            if this_uniquely_owned {
                                live_sibling_resident_bytes =
                                    live_sibling_resident_bytes.saturating_sub(this_resident_bytes);
                            }
                            files.extend(copied_files);
                            self.new_partitions.push(new_id);
                            packed_partitions.insert(new_id);
                            processed += 1;
                            self.progress
                                .stage_progress("merge_fts_partitions", processed)
                                .await?;
                            continue;
                        }
                        // Custom stores that only implement same-name `copy_index_file`
                        // return `NotSupported` for renamed copies; clean up any
                        // partial files and fall back to the bounded streaming rewrite.
                        if !copied_files.is_empty() {
                            let partial_paths = copied_files.into_iter().map(|f| f.path).collect();
                            delete_index_files_best_effort(&dest_store, partial_paths).await;
                        }
                        reserved_output_id = Some(new_id);
                    }

                    let can_stream_rewrite = partition.inverted_list.posting_tail_codec()
                        == self.format_version.posting_tail_codec()
                        && partition.inverted_list.block_size() == self.params.block_size
                        && partition.token_set_format() == self.token_set_format
                        && partition.docs.identity_column() == self.identity_column
                        && validate_format_version_block_size(
                            self.format_version,
                            self.params.block_size,
                        )
                        .is_ok();
                    if can_stream_rewrite {
                        if let Some(accumulated) = merged.take() {
                            let flushed_id = self
                                .write_new_partition_with_options(
                                    dest_store.as_ref(),
                                    accumulated,
                                    policy.write_options,
                                    &mut files,
                                )
                                .await?;
                            packed_partitions.insert(flushed_id);
                        }
                        let new_id = reserved_output_id.unwrap_or_else(|| {
                            self.partition_id_allocator()
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        });
                        if stream_strict_limit
                            && other_live_resident_bytes as u64 >= base_stream_budget_bytes
                        {
                            return Err(Error::backpressure(format!(
                                "FTS filtered rewrite sibling partition state ({other_live_resident_bytes} bytes) \
                                 exceeds strict memory budget of {base_stream_budget_bytes} bytes"
                            )));
                        }
                        if let Some(rewritten_files) = partition
                            .stream_filter_rewrite_to_with_budget(
                                stream_dest_store.as_ref(),
                                new_id,
                                &posting_file_path(new_id),
                                &token_file_path(new_id),
                                &doc_file_path(new_id),
                                self.format_version,
                                old_data_filter.as_ref(),
                                policy.write_options.posting_batch_bytes,
                                *LANCE_FTS_POSTING_BATCH_ROWS,
                                read_chunk_target_bytes,
                                Some(stream_budget_bytes),
                                applied_stream_write_buffer,
                                stream_strict_limit,
                            )
                            .await?
                        {
                            self.new_partitions.push(new_id);
                            packed_partitions.insert(new_id);
                            files.extend(rewritten_files);
                        }
                        if this_uniquely_owned {
                            live_sibling_resident_bytes =
                                live_sibling_resident_bytes.saturating_sub(this_resident_bytes);
                        }
                        processed += 1;
                        self.progress
                            .stage_progress("merge_fts_partitions", processed)
                            .await?;
                        continue;
                    }
                }

                // Flush accumulated state before decoding the incoming partition
                // whenever the estimated combined size or doc count would exceed
                // the budget, avoiding holding two full builders at once.
                if let Some(accumulated) = merged.as_ref() {
                    let would_exceed_estimated =
                        accumulated.memory_size().saturating_add(estimated_incoming)
                            >= memory_limit_bytes;
                    let would_exceed_docs =
                        accumulated.docs.len().saturating_add(partition.docs.len())
                            > u32::MAX as usize;
                    if would_exceed_estimated || would_exceed_docs {
                        let accumulated = merged.take().expect("checked Some above");
                        let flushed_id = self
                            .write_new_partition_with_options(
                                dest_store.as_ref(),
                                accumulated,
                                policy.write_options,
                                &mut files,
                            )
                            .await?;
                        packed_partitions.insert(flushed_id);
                    }
                }

                let mut partition_builder = partition
                    .into_builder_for_format(self.format_version)
                    .await?;
                if this_uniquely_owned {
                    live_sibling_resident_bytes =
                        live_sibling_resident_bytes.saturating_sub(this_resident_bytes);
                }
                if let Some(filter) = &old_data_filter {
                    partition_builder.filter_old_data(filter).await?;
                }
                if !partition_builder.is_empty() {
                    match merged.take() {
                        Some(mut accumulated) => {
                            let would_exceed_memory = accumulated
                                .memory_size()
                                .saturating_add(partition_builder.memory_size())
                                >= memory_limit_bytes;
                            let would_exceed_doc_ids = accumulated
                                .docs
                                .len()
                                .saturating_add(partition_builder.docs.len())
                                > u32::MAX as usize;
                            if would_exceed_memory || would_exceed_doc_ids {
                                merged = Some(partition_builder);
                                let flushed_id = self
                                    .write_new_partition_with_options(
                                        dest_store.as_ref(),
                                        accumulated,
                                        policy.write_options,
                                        &mut files,
                                    )
                                    .await?;
                                packed_partitions.insert(flushed_id);
                            } else if policy.write_options.sequential_writes {
                                // Under constrained cgroups, writes are serialized and
                                // builders are small (<= 16 MiB), so merging inline
                                // avoids bouncing builder allocations across extra
                                // rayon thread arenas.
                                accumulated.merge_from(partition_builder)?;
                                merged = Some(accumulated);
                            } else {
                                // `merge_from` remaps token ids into a unified
                                // dictionary and concatenates posting lists across
                                // builders holding up to LANCE_FTS_PARTITION_SIZE of
                                // state, so it runs for seconds at a time. Inline it
                                // would occupy a runtime worker for that whole span,
                                // starving the tasks driving in-flight uploads; the
                                // upload's whole-request timeout keeps running while
                                // its task waits to be polled. The builder is moved
                                // in and handed back so ownership survives the hop.
                                accumulated = spawn_cpu(move || {
                                    accumulated.merge_from(partition_builder)?;
                                    Result::Ok(accumulated)
                                })
                                .await?;
                                merged = Some(accumulated);
                            }
                        }
                        None => merged = Some(partition_builder),
                    }
                    if let Some(accumulated) = merged.as_ref()
                        && accumulated.memory_size() >= memory_limit_bytes
                    {
                        let accumulated = merged.take().expect("checked Some above");
                        let flushed_id = self
                            .write_new_partition_with_options(
                                dest_store.as_ref(),
                                accumulated,
                                policy.write_options,
                                &mut files,
                            )
                            .await?;
                        packed_partitions.insert(flushed_id);
                    }
                }
                processed += 1;
                self.progress
                    .stage_progress("merge_fts_partitions", processed)
                    .await?;
            }
        }

        if let Some(builder) = merged {
            let tail_is_packed = builder.memory_size() >= memory_limit_bytes;
            let tail_id = self
                .write_new_partition_with_options(
                    dest_store.as_ref(),
                    builder,
                    policy.write_options,
                    &mut files,
                )
                .await?;
            if tail_is_packed {
                packed_partitions.insert(tail_id);
            }
        }
        self.progress.stage_complete("merge_fts_partitions").await?;
        Ok((files, packed_partitions))
    }

    async fn write_new_partition_with_options(
        &mut self,
        dest_store: &dyn IndexStore,
        mut builder: InnerBuilder,
        write_options: PartitionWriteOptions,
        files: &mut Vec<IndexFile>,
    ) -> Result<u64> {
        let partition_id = self
            .partition_id_allocator()
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        builder.set_id(partition_id);
        let partition_files = builder
            .write_with_options(dest_store, write_options)
            .await?;
        self.new_partitions.push(partition_id);
        files.extend(partition_files);
        Ok(partition_id)
    }

    fn next_partition_id(&self) -> u64 {
        self.partitions
            .iter()
            .chain(self.new_partitions.iter())
            .map(|id| id + 1)
            .max()
            .unwrap_or(0)
    }

    fn partition_id_allocator(&self) -> Arc<AtomicU64> {
        // A cancelled pipeline can still be draining an accepted write. Retain
        // its reservations across retries, including retries on the ordinary
        // path, so those writes cannot overwrite a new build's partition files.
        self.partition_ids.fetch_max(
            self.next_partition_id(),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.partition_ids.clone()
    }

    #[instrument(level = "debug", skip_all)]
    async fn update_index(
        &mut self,
        stream: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
    ) -> Result<Vec<IndexFile>> {
        let num_workers = resolve_num_workers(&self.params);
        let total_budget = self.memory.total_worker_budget_bytes(num_workers)?;
        let config = pipeline::Config::from_env(total_budget, num_workers)?;
        self.update_index_with_pipeline(stream, dest_store, config)
            .await
    }

    #[instrument(level = "debug", skip_all)]
    async fn update_index_with_pipeline(
        &mut self,
        stream: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        pipeline_config: Option<pipeline::Config>,
    ) -> Result<Vec<IndexFile>> {
        let num_workers = resolve_num_workers(&self.params);
        let policy = self.memory.policy(num_workers);
        if let Some(config) = pipeline_config {
            let budget = (config.run_memory_limit_bytes / 4).max(1).min(
                policy
                    .covering_read_bytes
                    .unwrap_or(POSTING_BATCH_BYTES as u64),
            );
            let store = memory::with_covering_read_budget(dest_store.clone_arc(), Some(budget));
            let output = pipeline::build(self, stream, store.as_ref(), config).await?;
            self.new_partitions.extend(output.partitions);
            return Ok(output.files);
        }
        let tokenizer = self.params.build()?;
        let with_position = self.params.with_position;
        let is_external_pool = self.memory_pool.is_some();
        let total_pool_bytes: u64 = if let Some(limit) = self.memory.explicit_limit_bytes {
            limit
        } else {
            policy
                .worker_memory_limit_bytes
                .saturating_mul(num_workers as u64)
        };
        let pool: Arc<dyn MemoryPool> = self
            .memory_pool
            .clone()
            .unwrap_or_else(|| FtsMemoryBroker::default_pool(total_pool_bytes));
        let allow_soft_oversize =
            !is_external_pool && policy.single_doc_memory_limit_bytes.is_none();
        let tail_merge_target_bytes = match pool.memory_limit() {
            MemoryLimit::Finite(pool_limit) => policy
                .worker_memory_limit_bytes
                .min((pool_limit / num_workers.max(1)).max(1) as u64),
            _ => policy.worker_memory_limit_bytes,
        };
        let flush_headroom =
            resolve_flush_headroom_policy(&policy, pool.memory_limit(), num_workers);
        let broker = FtsMemoryBroker::new_with_flush_headroom(
            pool,
            num_workers,
            allow_soft_oversize,
            None,
            flush_headroom,
            self.memory_stats.clone(),
        );
        let flush_semaphore = policy
            .write_options
            .sequential_writes
            .then(|| Arc::new(tokio::sync::Semaphore::new(1)));
        let worker_config = IndexWorkerConfig {
            with_position,
            format_version: self.format_version,
            token_set_format: self.token_set_format,
            single_doc_memory_limit_bytes: policy.single_doc_memory_limit_bytes,
            write_options: policy.write_options,
            block_size: self.params.block_size,
            coordinate_rank: document_coordinate_rank(&stream.schema()),
            identity_column: self.identity_column,
            tokenizer_bounds: TokenizerExpansionBounds::from_params(&self.params),
        };
        let id_alloc = self.partition_id_allocator();
        let tokenized_count = Arc::new(AtomicU64::new(0));
        let (sender, receiver) = async_channel::bounded(num_workers);
        let dest_store = bounded_write_store(dest_store, &policy)?;
        let mut index_tasks = JoinSet::new();
        let stop = pipeline::Stop::default();
        for worker_idx in 0..num_workers {
            let worker_id = (worker_idx + 1) as u64;
            let tokenizer = tokenizer.clone();
            let receiver: async_channel::Receiver<RecordBatch> = receiver.clone();
            let dest_store = dest_store.clone();
            let id_alloc = id_alloc.clone();
            let progress = self.progress.clone();
            let tokenized_count = tokenized_count.clone();
            let stop = stop.clone();
            let flush_semaphore = flush_semaphore.clone();
            let broker = broker.clone();
            let ingest_guard = broker.new_ingest_guard();
            let mut drain_rx = broker.subscribe_drain();
            let mut ingesting_rx = broker.subscribe_ingesting();
            index_tasks.spawn(capture_compute_concurrency(async move {
                let result = async {
                    let mut worker = IndexWorker::new_with_broker(
                        worker_id,
                        tokenizer,
                        dest_store,
                        id_alloc,
                        worker_config,
                        broker.clone(),
                        stop.clone(),
                    )
                    .await?;
                    worker.flush_semaphore = flush_semaphore;
                    loop {
                        if broker.is_drain_active_for_other(worker_id) {
                            let _ = drain_rx.borrow_and_update();
                            worker.handle_sibling_drain().await?;
                            continue;
                        }
                        let batch = tokio::select! {
                            biased;
                            _ = stop.cancelled() => return Ok(WorkerOutput::default()),
                            changed = drain_rx.changed() => {
                                if changed.is_ok() && broker.is_drain_active_for_other(worker_id) {
                                    worker.handle_sibling_drain().await?;
                                }
                                continue;
                            }
                            batch = receiver.recv() => match batch {
                                Ok(batch) => batch,
                                Err(_) => break,
                            },
                        };
                        let num_rows = batch.num_rows();
                        worker.process_batch(batch).await?;
                        let tokenized_count = tokenized_count
                            .fetch_add(num_rows as u64, std::sync::atomic::Ordering::Relaxed)
                            + num_rows as u64;
                        tokio::select! {
                            biased;
                            _ = stop.cancelled() => return Ok(WorkerOutput::default()),
                            result = progress.stage_progress("tokenize_docs", tokenized_count) => result?,
                        }
                        // A ready async-channel receiver does not consume Tokio's cooperative budget.
                        tokio::task::yield_now().await;
                    }
                    worker
                        .finish_with_coordination(ingest_guard, &mut drain_rx, &mut ingesting_rx)
                        .await
                }
                .await;
                if result.is_err() {
                    stop.cancel();
                }
                result
            }));
        }

        let index_build = async {
            // Keep the channel lifetime tied to the worker tasks so senders observe
            // worker exits instead of blocking on an orphaned receiver handle.
            drop(receiver);

            let mut stream = Box::pin(stream);
            log::info!("indexing FTS with {} workers", num_workers);

            let mut last_num_rows = 0;
            let mut total_num_rows = 0;
            let start = std::time::Instant::now();
            loop {
                let next_batch = tokio::select! {
                    biased;
                    _ = stop.cancelled() => break,
                    batch = stream.try_next() => batch,
                };
                let batch = match next_batch {
                    Ok(Some(batch)) => batch,
                    Ok(None) => break,
                    Err(err) => {
                        drop(stream);
                        drop(sender);
                        stop.cancel();
                        // A failed build can reclaim its output once we return. Let
                        // pending writes finish instead of detaching their publication.
                        while index_tasks.join_next().await.is_some() {}
                        return Err(err.into());
                    }
                };
                let num_rows = batch.num_rows();

                // Split oversized input batches with zero-copy Arrow slicing so
                // single-batch streams fan out across all indexing workers
                // instead of starving `num_workers - 1` cores.
                const MAX_WORKER_BATCH_ROWS: usize = 4096;
                let mut channel_closed = false;
                if num_workers > 1 && num_rows > MAX_WORKER_BATCH_ROWS {
                    let mut offset = 0usize;
                    while offset < num_rows {
                        let len = (num_rows - offset).min(MAX_WORKER_BATCH_ROWS);
                        let slice = batch.slice(offset, len);
                        if sender.send(slice).await.is_err() {
                            channel_closed = true;
                            break;
                        }
                        offset += len;
                    }
                } else if sender.send(batch).await.is_err() {
                    channel_closed = true;
                }
                if channel_closed {
                    // this only happens if all workers have exited,
                    // so we don't return the send error here,
                    // avoiding hiding the real error from workers.
                    break;
                }

                total_num_rows += num_rows;
                if total_num_rows >= last_num_rows + 1_000_000 {
                    log::debug!(
                        "indexed {} documents, elapsed: {:?}, speed: {}rows/s",
                        total_num_rows,
                        start.elapsed(),
                        total_num_rows as f32 / start.elapsed().as_secs_f32()
                    );
                    last_num_rows = total_num_rows;
                }
            }
            // drop the sender to stop receivers
            drop(stream);
            drop(sender);
            log::info!("dispatching elapsed: {:?}", start.elapsed());

            // wait for the workers to finish
            let start = std::time::Instant::now();
            let mut tail_partitions = Vec::new();
            let mut files = Vec::new();
            let mut first_error = None;
            while let Some(index_task) = index_tasks.join_next().await {
                let output = match index_task {
                    Ok(Ok(output)) => output,
                    Ok(Err(err)) => {
                        stop.cancel();
                        first_error.get_or_insert(err);
                        continue;
                    }
                    Err(err) => {
                        stop.cancel();
                        first_error.get_or_insert(err.into());
                        continue;
                    }
                };
                self.new_partitions.extend(output.partitions);
                files.extend(output.files);
                if let Some(tail_partition) = output.tail_partition {
                    tail_partitions.push(tail_partition);
                }
            }
            if let Some(error) = first_error {
                return Err(error);
            }
            let tail_merge_parallelism = if policy.write_options.sequential_writes {
                1
            } else {
                get_num_compute_intensive_cpus().max(1)
            };
            let merged_tail_partitions = merge_tail_partitions_with_parallelism(
                tail_partitions,
                tail_merge_target_bytes,
                tail_merge_parallelism,
            )
            .await?;
            // Tail partitions hold most of the data when workers rarely hit the
            // flush threshold; writing them one at a time serializes the
            // posting-list compression of nearly the whole index behind a
            // single producer thread. Compress and write them concurrently
            // unless constrained-cgroup policy serializes partition writes.
            let write_options = policy.write_options;
            let tail_write_parallelism = if write_options.sequential_writes {
                1
            } else {
                get_num_compute_intensive_cpus().clamp(1, 16)
            };
            let mut tail_writes =
                futures::stream::iter(merged_tail_partitions.into_iter().map(|mut tail| {
                    let dest_store = dest_store.clone();
                    async move {
                        let partition_id = tail.builder.id();
                        let lease = tail.lease.map(Arc::new);
                        let files = tail
                            .builder
                            .write_with_options_and_lease(dest_store.as_ref(), write_options, lease)
                            .await?;
                        Result::Ok((partition_id, files))
                    }
                }))
                .buffer_unordered(tail_write_parallelism);
            while let Some(result) = tail_writes.next().await {
                match result {
                    Ok((partition_id, partition_files)) => {
                        self.new_partitions.push(partition_id);
                        files.extend(partition_files);
                    }
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
            if let Some(error) = first_error {
                return Err(error);
            }
            log::info!("wait workers indexing elapsed: {:?}", start.elapsed());
            Result::Ok(files)
        };

        index_build.await
    }

    async fn write_metadata(
        &self,
        dest_store: &dyn IndexStore,
        partitions: &[u64],
    ) -> Result<IndexFile> {
        validate_format_version_block_size(self.format_version, self.params.block_size)?;
        let mut serialized_deleted_fragments =
            Vec::with_capacity(self.deleted_fragments.serialized_size());
        self.deleted_fragments
            .serialize_into(&mut serialized_deleted_fragments)?;

        let mut metadata = HashMap::from_iter(vec![
            ("partitions".to_owned(), serde_json::to_string(&partitions)?),
            ("params".to_owned(), serde_json::to_string(&self.params)?),
            (
                TOKEN_SET_FORMAT_KEY.to_owned(),
                self.token_set_format.to_string(),
            ),
            (
                POSTING_TAIL_CODEC_KEY.to_owned(),
                self.posting_tail_codec.as_str().to_owned(),
            ),
            (
                FTS_FORMAT_VERSION_KEY.to_owned(),
                self.format_version.index_version().to_string(),
            ),
            (
                POSTING_BLOCK_SIZE_KEY.to_owned(),
                self.params.block_size.to_string(),
            ),
        ]);

        if self.params.with_position && self.format_version.uses_shared_position_stream() {
            metadata.insert(
                POSITIONS_LAYOUT_KEY.to_owned(),
                POSITIONS_LAYOUT_SHARED_STREAM_V2.to_owned(),
            );
            metadata.insert(
                POSITIONS_CODEC_KEY.to_owned(),
                self.format_version
                    .position_codec()
                    .expect("shared positions require a codec")
                    .as_str()
                    .to_owned(),
            );
        }

        let metadata_file_schema = Arc::new(Schema::new(vec![Field::new(
            DELETED_FRAGMENTS_COL,
            DataType::Binary,
            false,
        )]));
        let deleted_fragments_col = Arc::new(BinaryArray::from(vec![
            serialized_deleted_fragments.as_slice(),
        ])) as Arc<dyn Array>;
        let record_batch =
            RecordBatch::try_new(metadata_file_schema.clone(), vec![deleted_fragments_col])?;

        let mut writer = dest_store
            .new_index_file(METADATA_FILE, metadata_file_schema)
            .await?;
        writer.write_record_batch(record_batch).await?;
        writer.finish_with_metadata(metadata).await
    }

    async fn write_metadata_with_progress(
        &self,
        dest_store: &dyn IndexStore,
        partitions: &[u64],
    ) -> Result<Vec<IndexFile>> {
        self.progress
            .stage_start("write_metadata", Some(1), "files")
            .await?;
        let file = self.write_metadata(dest_store, partitions).await?;
        self.progress.stage_progress("write_metadata", 1).await?;
        self.progress.stage_complete("write_metadata").await?;
        Ok(vec![file])
    }

    async fn write(
        &self,
        dest_store: &dyn IndexStore,
        files: Vec<IndexFile>,
        options: FinalizeOptions,
    ) -> Result<Vec<IndexFile>> {
        let empty = BTreeSet::new();
        Box::pin(self.write_with_packed_partitions(dest_store, files, options, &empty)).await
    }

    async fn write_with_packed_partitions(
        &self,
        dest_store: &dyn IndexStore,
        mut files: Vec<IndexFile>,
        options: FinalizeOptions,
        packed_partitions: &BTreeSet<u64>,
    ) -> Result<Vec<IndexFile>> {
        let mut partitions = Vec::with_capacity(self.partitions.len() + self.new_partitions.len());
        partitions.extend_from_slice(&self.partitions);
        partitions.extend_from_slice(&self.new_partitions);
        partitions.sort_unstable();

        let obsolete = if options.consolidate_small_partitions {
            self.consolidate_updated_partitions(
                dest_store,
                &mut partitions,
                &mut files,
                packed_partitions,
            )
            .await?
        } else {
            self.progress
                .stage_start(
                    "copy_partitions",
                    Some(partitions.len() as u64),
                    "partitions",
                )
                .await?;
            let mut copied = 0;
            for part in &self.partitions {
                let source = self
                    .src_store
                    .as_ref()
                    .ok_or_else(|| Error::internal("existing partitions require a source store"))?;
                for suffix in PARTITION_FILE_SUFFIXES {
                    files.push(
                        source
                            .copy_index_file_to_with_observer(
                                &partition_file_path(*part, suffix),
                                &partition_file_path(*part, suffix),
                                dest_store,
                                self.progress.copy_observer(),
                            )
                            .await?,
                    );
                }
                copied += 1;
                self.progress
                    .stage_progress("copy_partitions", copied)
                    .await?;
            }
            for _ in &self.new_partitions {
                copied += 1;
                self.progress
                    .stage_progress("copy_partitions", copied)
                    .await?;
            }
            self.progress.stage_complete("copy_partitions").await?;
            Vec::new()
        };
        files.extend(
            self.write_metadata_with_progress(dest_store, &partitions)
                .await?,
        );
        delete_index_files_best_effort(&dest_store.clone_arc(), obsolete).await;
        Ok(files)
    }

    async fn consolidate_updated_partitions(
        &self,
        dest_store: &dyn IndexStore,
        partitions: &mut Vec<u64>,
        files: &mut Vec<IndexFile>,
        packed_partitions: &BTreeSet<u64>,
    ) -> Result<Vec<String>> {
        self.progress
            .stage_start("copy_partitions", None, "partitions")
            .await?;
        let mut copied = 0;
        let mut input_files = files.clone();
        let mut source_partitions = BTreeSet::new();
        for &id in &self.partitions {
            let source = self
                .src_store
                .as_ref()
                .ok_or_else(|| Error::internal("existing partitions require a source store"))?;
            let mut source_files = Vec::with_capacity(PARTITION_FILE_SUFFIXES.len());
            for suffix in PARTITION_FILE_SUFFIXES {
                let path = partition_file_path(id, suffix);
                let reader = source.open_index_file(&path).await?;
                let Some(size_bytes) = reader.file_size_bytes() else {
                    break;
                };
                source_files.push(IndexFile { path, size_bytes });
            }
            if source_files.len() == PARTITION_FILE_SUFFIXES.len() {
                // Read merge inputs in their original store. Copying them to
                // the destination first adds a full read/write pass on S3.
                source_partitions.insert(id);
                input_files.extend(source_files);
            } else {
                // Custom readers may not expose stored sizes. Preserve the
                // previous copy path to obtain exact sizes for planning.
                for suffix in PARTITION_FILE_SUFFIXES {
                    let path = partition_file_path(id, suffix);
                    let file = source
                        .copy_index_file_to_with_observer(
                            &path,
                            &path,
                            dest_store,
                            self.progress.copy_observer(),
                        )
                        .await?;
                    input_files.push(file.clone());
                    files.push(file);
                }
                copied += 1;
                self.progress
                    .stage_progress("copy_partitions", copied)
                    .await?;
            }
        }
        let policy = self.memory_policy();
        let memory_limit_bytes = policy.worker_memory_limit_bytes;
        let total_budget_bytes = self.memory.finalize_budget_bytes(memory_limit_bytes);
        let (candidate_max_stored_bytes, group_max_decoded_bytes) =
            consolidation_limits(memory_limit_bytes, total_budget_bytes);
        let candidate_ids: Vec<u64> = partitions
            .iter()
            .copied()
            .filter(|id| !packed_partitions.contains(id))
            .collect();
        let plan = plan_finalize(
            partition_file_sizes(&candidate_ids, &input_files)?,
            candidate_max_stored_bytes,
            group_max_decoded_bytes,
            partitions.iter().copied().max().unwrap_or(0),
        )?;
        for &id in &plan.retained {
            if source_partitions.contains(&id) {
                let source = self
                    .src_store
                    .as_ref()
                    .ok_or_else(|| Error::internal("existing partitions require a source store"))?;
                for suffix in PARTITION_FILE_SUFFIXES {
                    let path = partition_file_path(id, suffix);
                    files.push(
                        source
                            .copy_index_file_to_with_observer(
                                &path,
                                &path,
                                dest_store,
                                self.progress.copy_observer(),
                            )
                            .await?,
                    );
                }
                copied += 1;
                self.progress
                    .stage_progress("copy_partitions", copied)
                    .await?;
            }
        }
        self.progress.stage_complete("copy_partitions").await?;
        if plan.groups.is_empty() {
            return Ok(Vec::new());
        }

        *partitions = partitions
            .iter()
            .copied()
            .filter(|id| packed_partitions.contains(id))
            .chain(plan.retained)
            .collect();
        let total_files = plan
            .groups
            .iter()
            .map(|group| group.members.len())
            .sum::<usize>()
            * PARTITION_FILE_SUFFIXES.len();
        self.progress
            .stage_start("remap_partition_files", Some(total_files as u64), "files")
            .await?;
        let mut progress = FileProgress {
            completed: 0,
            progress: self.progress.clone(),
        };
        let budget = FinalizeBudget::new(total_budget_bytes);
        let mut obsolete = Vec::with_capacity(total_files);
        for group in plan.groups {
            for member in &group.members {
                // Never delete files in the immutable source index. Only
                // newly written or fallback-copied destination inputs expire.
                if !source_partitions.contains(&member.old_id) {
                    for suffix in PARTITION_FILE_SUFFIXES {
                        obsolete.push(partition_file_path(member.old_id, suffix));
                    }
                }
            }
            let destination = bounded_write_store(dest_store, &policy)?;
            let consolidate_memory_limit_bytes = if policy.constrained_cgroup_limit.is_some()
                && self.memory.explicit_limit_bytes.is_none()
            {
                group_max_decoded_bytes
            } else {
                memory_limit_bytes
            };
            let (ids, merged_files) = consolidate_group(
                destination.clone(),
                group,
                &budget,
                consolidate_memory_limit_bytes,
                self.token_set_format,
                self.format_version,
                policy.write_options,
                &mut progress,
                match &self.src_store {
                    Some(store) => ConsolidationSource::Incremental {
                        store,
                        partitions: &source_partitions,
                    },
                    None => ConsolidationSource::Stored(&destination),
                },
            )
            .await?;
            partitions.extend(ids);
            files.extend(merged_files);
        }
        partitions.sort_unstable();
        obsolete.sort_unstable();
        files.retain(|file| obsolete.binary_search(&file.path).is_err());
        self.progress
            .stage_complete("remap_partition_files")
            .await?;
        Ok(obsolete)
    }
}

impl Default for InvertedIndexBuilder {
    fn default() -> Self {
        let params = InvertedIndexParams::default();
        Self::new(params)
    }
}

// builder for single partition
#[derive(Debug)]
pub struct InnerBuilder {
    id: u64,
    with_position: bool,
    token_set_format: TokenSetFormat,
    format_version: InvertedListFormatVersion,
    posting_tail_codec: PostingTailCodec,
    block_size: usize,
    pub(super) tokens: TokenDictionary,
    pub(crate) posting_lists: Vec<PostingListBuilder>,
    pub(crate) docs: DocSet,
    /// The column the documents' identities are written under, which follows
    /// the `index_version` the build will be committed at. Defaults to
    /// [`ROW_ADDR`] like [`InvertedIndexBuilder`]; the build sets it through
    /// [`Self::with_identity_column`], and a partition reloaded for a rewrite
    /// keeps the name its own file carries.
    identity_column: &'static str,
    /// O(1) monotonic tracker of the largest single-document nested growth
    /// bound among posting lists in `self.posting_lists`, used to size
    /// fast-path prepayment without scanning all posting lists.
    max_posting_nested_growth_bytes: usize,
}

impl InnerBuilder {
    pub fn new(id: u64, with_position: bool, token_set_format: TokenSetFormat) -> Self {
        Self::new_with_format_version(
            id,
            with_position,
            token_set_format,
            current_fts_format_version(),
        )
    }

    pub fn new_with_format_version(
        id: u64,
        with_position: bool,
        token_set_format: TokenSetFormat,
        format_version: InvertedListFormatVersion,
    ) -> Self {
        Self::new_with_format_version_and_block_size(
            id,
            with_position,
            token_set_format,
            format_version,
            LEGACY_BLOCK_SIZE,
        )
    }

    pub fn new_with_block_size(
        id: u64,
        with_position: bool,
        token_set_format: TokenSetFormat,
        block_size: usize,
    ) -> Self {
        let format_version = default_fts_format_version_for_block_size(block_size)
            .expect("invalid posting list block size");
        Self::new_with_format_version_and_block_size(
            id,
            with_position,
            token_set_format,
            format_version,
            block_size,
        )
    }

    pub fn new_with_format_version_and_block_size(
        id: u64,
        with_position: bool,
        token_set_format: TokenSetFormat,
        format_version: InvertedListFormatVersion,
        block_size: usize,
    ) -> Self {
        validate_format_version_block_size(format_version, block_size)
            .expect("invalid FTS format version for posting block size");
        Self {
            id,
            with_position,
            token_set_format,
            format_version,
            posting_tail_codec: format_version.posting_tail_codec(),
            block_size,
            tokens: TokenDictionary::default(),
            posting_lists: Vec::new(),
            docs: DocSet::default(),
            identity_column: ROW_ADDR,
            max_posting_nested_growth_bytes: 0,
        }
    }

    /// Write the documents' identities under `identity_column` (see
    /// [`DocSet::to_batch`]). Must agree with the `index_version` the finished
    /// segment is committed with.
    pub fn with_identity_column(mut self, identity_column: &'static str) -> Self {
        self.identity_column = identity_column;
        self
    }

    pub fn new_with_posting_tail_codec(
        id: u64,
        with_position: bool,
        token_set_format: TokenSetFormat,
        posting_tail_codec: PostingTailCodec,
    ) -> Self {
        Self::new_with_posting_tail_codec_and_block_size(
            id,
            with_position,
            token_set_format,
            posting_tail_codec,
            LEGACY_BLOCK_SIZE,
        )
    }

    pub fn new_with_posting_tail_codec_and_block_size(
        id: u64,
        with_position: bool,
        token_set_format: TokenSetFormat,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
    ) -> Self {
        let format_version = InvertedListFormatVersion::from_posting_tail_codec_and_block_size(
            posting_tail_codec,
            block_size,
        )
        .expect("invalid posting tail codec for posting block size");
        let mut builder = Self::new_with_format_version_and_block_size(
            id,
            with_position,
            token_set_format,
            format_version,
            block_size,
        );
        builder.posting_tail_codec = posting_tail_codec;
        builder
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    fn set_id(&mut self, id: u64) {
        self.id = id;
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Set the token set for this builder.
    ///
    /// # Panics
    ///
    /// Panics if `tokens` does not map its tokens to distinct ids in
    /// `0..tokens.len()`, the ids the posting lists are indexed by.
    pub fn set_tokens(&mut self, tokens: TokenSet) {
        self.tokens = TokenDictionary::try_from_token_set(tokens)
            .expect("token set must map its tokens to dense ids");
    }

    /// Set the document set for this builder.
    pub fn set_docs(&mut self, docs: DocSet) {
        self.docs = docs;
    }

    /// Set the posting lists for this builder.
    pub fn set_posting_lists(&mut self, posting_lists: Vec<PostingListBuilder>) {
        self.max_posting_nested_growth_bytes = posting_lists
            .iter()
            .map(PostingListBuilder::max_single_doc_nested_growth_bound)
            .max()
            .unwrap_or(0);
        self.posting_lists = posting_lists;
    }

    /// Estimate `(retained_growth_bound, transient_scratch_bytes)` required
    /// before executing `self.merge_from(other)`.
    ///
    /// Covers outer containers (`docs`, `tokens`, `posting_lists`), EVERY
    /// token in `other.posting_lists` (both overlapping tokens AND newly
    /// introduced tokens whose shifted varint deltas may spill inline
    /// `SmallVec<[u8; 16]>` tails to heap or copy full-block storage while
    /// `other` remains live), plus `token_id_map`, all four simultaneously
    /// live `PostingMergeScratch` vectors (`4 * block_size * size_of::<u32>()`),
    /// and decoded position deltas (`merge_scratch_bytes()`).
    /// Sound O(1) conservative upper bound on `(retained_growth, transient_scratch)`
    /// for `self.merge_from(other)` (both positional and non-positional), avoiding
    /// an O(V) token-dictionary scan when the shared pool has ample headroom.
    fn conservative_merge_admission_bytes(
        &self,
        other: &Self,
        self_posting_bytes: usize,
        other_posting_bytes: usize,
        total_entries: usize,
        total_occurrences: usize,
        other_total_occurrences: usize,
    ) -> (usize, usize) {
        debug_assert_eq!(self.with_position, other.with_position);
        let v_other = other.posting_lists.len();
        let docs_growth = self.docs.append_growth_bound(other.docs.len());
        let tokens_growth = self
            .tokens
            .growth_bound_for_new_tokens(v_other, other.tokens.bytes_len());
        let posting_vec_growth = vec_bulk_reserve_growth_bound_bytes::<PostingListBuilder>(
            self.posting_lists.len(),
            self.posting_lists.capacity(),
            v_other,
        );
        let posting_growth = PostingListBuilder::conservative_merge_growth_bound(
            self.with_position,
            self.block_size,
            self_posting_bytes,
            other_posting_bytes,
            v_other,
            total_entries,
            total_occurrences,
        );
        let retained_growth = docs_growth
            .saturating_add(tokens_growth)
            .saturating_add(posting_vec_growth)
            .saturating_add(posting_growth);

        let transient_scratch = if v_other == 0 {
            0
        } else {
            let token_id_map_bytes = v_other.saturating_mul(std::mem::size_of::<u32>());
            let four_scratch_vecs_bytes = 4usize
                .saturating_mul(self.block_size)
                .saturating_mul(std::mem::size_of::<u32>());
            // For positional builds, every block's `merge_scratch_bytes` is
            // `(3 * block_positions + max_freq) * 4 + block_size * 8`, strictly
            // bounded by `16 * other_total_occurrences + block_size * 8`.
            let pos_scratch = if self.with_position {
                other_total_occurrences.saturating_mul(16)
            } else {
                0
            };
            let max_posting_scratch = self
                .block_size
                .saturating_mul(8)
                .saturating_add(pos_scratch);
            token_id_map_bytes
                .saturating_add(four_scratch_vecs_bytes)
                .saturating_add(max_posting_scratch)
        };
        (retained_growth, transient_scratch)
    }

    pub(super) fn estimate_merge_admission_bytes(&self, other: &Self) -> Result<(usize, usize)> {
        let doc_id_offset = self.docs.len() as u32;
        let mut new_tokens_count = 0usize;
        let mut new_tokens_bytes = 0usize;
        let mut posting_growth = 0usize;

        for (other_tid, token) in other.tokens.iter_bytes() {
            let other_pl = other.posting_lists.get(other_tid as usize);
            match self.tokens.get_bytes(token) {
                Some(existing_tid) => {
                    if let Some(other_pl) = other_pl
                        && !other_pl.is_empty()
                    {
                        let dest_pl = &self.posting_lists[existing_tid as usize];
                        posting_growth = posting_growth
                            .saturating_add(dest_pl.merge_growth_bound(other_pl, doc_id_offset));
                    }
                }
                None => {
                    new_tokens_count += 1;
                    new_tokens_bytes = new_tokens_bytes.saturating_add(token.len());
                    if let Some(other_pl) = other_pl
                        && !other_pl.is_empty()
                    {
                        posting_growth = posting_growth.saturating_add(
                            PostingListBuilder::merge_growth_bound_for_new_token(
                                other_pl,
                                doc_id_offset,
                            ),
                        );
                    }
                }
            }
        }

        let docs_growth = self.docs.append_growth_bound(other.docs.len());
        let tokens_growth = self
            .tokens
            .growth_bound_for_new_tokens(new_tokens_count, new_tokens_bytes);
        let posting_vec_growth = vec_bulk_reserve_growth_bound_bytes::<PostingListBuilder>(
            self.posting_lists.len(),
            self.posting_lists.capacity(),
            new_tokens_count,
        );
        let retained_growth = docs_growth
            .saturating_add(tokens_growth)
            .saturating_add(posting_vec_growth)
            .saturating_add(posting_growth);

        let transient_scratch = if other.posting_lists.is_empty() {
            0
        } else {
            let token_id_map_bytes = other
                .posting_lists
                .len()
                .saturating_mul(std::mem::size_of::<u32>());
            let four_scratch_vecs_bytes = 4usize
                .saturating_mul(self.block_size)
                .saturating_mul(std::mem::size_of::<u32>());
            let max_posting_scratch = other.posting_lists.iter().try_fold(0usize, |acc, pl| {
                pl.merge_scratch_bytes()
                    .map(|bytes| acc.max(usize::try_from(bytes).unwrap_or(usize::MAX)))
            })?;
            token_id_map_bytes
                .saturating_add(four_scratch_vecs_bytes)
                .saturating_add(max_posting_scratch)
        };

        Ok((retained_growth, transient_scratch))
    }

    /// Remap through an in-memory mapping (the legacy entry point).
    pub async fn remap(&mut self, mapping: &RowAddrRemap) -> Result<()> {
        self.remap_with(mapping.into()).await.map(|_| ())
    }

    /// Remap through a translator whose payload may need reads.
    pub async fn remap_streaming(&mut self, mapping: &RowAddrTranslator) -> Result<()> {
        self.remap_with(mapping.as_ref()).await.map(|_| ())
    }

    pub(crate) async fn remap_with(
        &mut self,
        mapping: RowAddrTranslatorRef<'_>,
    ) -> Result<Vec<u32>> {
        crate::resources::admission::check_unscoped_index_build("FTS remap")?;
        // One partition's documents are the unit of translation.
        let mapping = mapping.resolve(self.docs.row_ids().iter().copied()).await?;
        // for the docs, we need to remove the rows that are removed from the doc set,
        // and update the row ids of the rows that are updated
        let removed = self.docs.remap(&mapping);
        self.remove_docs_from_posting_lists(&removed);
        Ok(removed)
    }

    /// Drop the `removed` doc ids (already removed from the doc set) from the
    /// posting lists and tokens.
    fn remove_docs_from_posting_lists(&mut self, removed: &[u32]) {
        // for the posting lists, we need to remap the doc ids:
        // - if the a row is removed, we need to shift the doc ids of the following rows
        // - if a row is updated (assigned a new row id), we don't need to do anything with the posting lists
        let total_tokens = self.posting_lists.len();
        let mut token_id = 0;
        let mut removed_token_ids = Vec::new();
        let push_removed_token = |vec: &mut Vec<u32>, id: u32| {
            if vec.len() == vec.capacity() {
                let remaining = total_tokens.saturating_sub(vec.len()).max(1);
                let grow = vec.capacity().max(1024).min(remaining);
                vec.reserve_exact(grow);
            }
            vec.push(id);
        };
        self.posting_lists.retain_mut(|posting_list| {
            posting_list.remap(removed);
            let keep = !posting_list.is_empty();
            if !keep {
                push_removed_token(&mut removed_token_ids, token_id as u32);
            }
            token_id += 1;
            keep
        });

        // for the tokens, remap the token ids if any posting list is empty
        self.tokens.remap(&removed_token_ids);
    }

    async fn filter_old_data(&mut self, filter: &OldIndexDataFilter) -> Result<()> {
        let mut mapping = HashMap::new();
        for (row_id, _) in self.docs.iter() {
            let keep = match filter {
                OldIndexDataFilter::Fragments { to_keep, .. } => {
                    to_keep.contains((*row_id >> 32) as u32)
                }
                OldIndexDataFilter::RowIds(valid_row_ids) => valid_row_ids.contains(*row_id),
                OldIndexDataFilter::RowAddresses {
                    to_keep,
                    deleted_rows,
                    ..
                } => {
                    to_keep.contains(RowAddress::from(*row_id).fragment_id())
                        && !deleted_rows.contains(*row_id)
                }
            };
            if !keep {
                mapping.insert(*row_id, None);
            }
        }
        // Remapping rebuilds every posting list, which is wasted work when nothing is dropped.
        if mapping.is_empty() {
            return Ok(());
        }
        self.remap(&RowAddrRemap::direct(mapping)).await
    }

    pub fn merge_from(&mut self, other: Self) -> Result<()> {
        self.merge_from_with_size_delta(other).map(|_| ())
    }

    /// Merge `other` into `self` and return the exact signed delta in
    /// `sum(pl.size())` across the touched posting lists in `O(|other.posting_lists|)`
    /// time (never scanning untouched tokens in `self`).
    fn merge_from_with_size_delta(&mut self, other: Self) -> Result<i64> {
        let Self {
            id: _,
            with_position,
            token_set_format,
            format_version,
            posting_tail_codec,
            block_size,
            tokens,
            posting_lists,
            docs,
            identity_column,
            max_posting_nested_growth_bytes: _,
        } = other;

        // A merged partition writes one schema, and every partition in one
        // operation is built at a single `index_version`, so the two names
        // always agree. Checking rather than adopting one side is what stops a
        // mismatch from being silently resolved into a segment whose column
        // contradicts its version.
        if self.identity_column != identity_column {
            return Err(Error::index(format!(
                "cannot merge partitions with mismatched document identity columns: {} vs {}",
                self.identity_column, identity_column
            )));
        }

        if self.with_position != with_position {
            return Err(Error::index(format!(
                "cannot merge partitions with mismatched positions settings: {} vs {}",
                self.with_position, with_position
            )));
        }
        if self.token_set_format != token_set_format {
            return Err(Error::index(format!(
                "cannot merge partitions with mismatched token set formats: {:?} vs {:?}",
                self.token_set_format, token_set_format
            )));
        }
        if self.format_version != format_version {
            return Err(Error::index(format!(
                "cannot merge partitions with mismatched FTS format versions: {:?} vs {:?}",
                self.format_version, format_version
            )));
        }
        if self.posting_tail_codec != posting_tail_codec {
            return Err(Error::index(format!(
                "cannot merge partitions with mismatched posting tail codecs: {:?} vs {:?}",
                self.posting_tail_codec, posting_tail_codec
            )));
        }
        if self.block_size != block_size {
            return Err(Error::index(format!(
                "cannot merge partitions with mismatched FTS block sizes: {} vs {}",
                self.block_size, block_size
            )));
        }

        let mut token_id_map = vec![u32::MAX; posting_lists.len()];
        for (token_id, token) in tokens.iter_bytes() {
            token_id_map[token_id as usize] = self.tokens.get_or_add_bytes(token);
        }

        let doc_id_offset = self.docs.len() as u32;
        for doc_id in 0..docs.len() as u32 {
            let row_id = docs.row_id(doc_id);
            let num_tokens = docs.num_tokens(doc_id);
            let doc_index = docs.doc_index(doc_id);
            if doc_index.is_empty() {
                self.docs.append(row_id, num_tokens);
            } else {
                self.docs
                    .append_with_doc_index(row_id, num_tokens, &doc_index)?;
            }
        }
        self.posting_lists.resize_with(self.tokens.len(), || {
            PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                with_position,
                self.posting_tail_codec,
                self.block_size,
            )
        });

        let mut posting_bytes_delta: i64 = 0;
        let mut scratch = super::index::PostingMergeScratch::default();
        for (token_id, posting_list) in posting_lists.into_iter().enumerate() {
            if posting_list.is_empty() {
                continue;
            }
            let new_token_id = token_id_map[token_id];
            debug_assert_ne!(new_token_id, u32::MAX);
            let merged_posting = &mut self.posting_lists[new_token_id as usize];
            let old_size = merged_posting.size();
            merged_posting.append_from(posting_list, doc_id_offset, &mut scratch)?;
            let new_size = merged_posting.size();
            posting_bytes_delta += new_size as i64 - old_size as i64;
            let bound = merged_posting.max_single_doc_nested_growth_bound();
            if bound > self.max_posting_nested_growth_bytes {
                self.max_posting_nested_growth_bytes = bound;
            }
        }

        Ok(posting_bytes_delta)
    }

    /// O(1) outer container footprint (`tokens + docs + posting_lists Vec` capacity),
    /// excluding per-posting-list heap bytes.
    fn outer_memory_size(&self) -> usize {
        self.tokens.memory_size()
            + self.docs.memory_size()
            + self.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>()
    }

    fn memory_size(&self) -> u64 {
        let posting_lists_size: u64 = self
            .posting_lists
            .iter()
            .map(|posting| posting.size())
            .sum();
        self.outer_memory_size() as u64 + posting_lists_size
    }

    pub async fn write(&mut self, store: &dyn IndexStore) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("FTS partition write")?;
        self.write_with_options(store, PartitionWriteOptions::default())
            .await
    }

    async fn write_with_options(
        &mut self,
        store: &dyn IndexStore,
        write_options: PartitionWriteOptions,
    ) -> Result<Vec<IndexFile>> {
        self.write_with_options_and_lease(store, write_options, None)
            .await
    }

    async fn write_with_options_and_lease(
        &mut self,
        store: &dyn IndexStore,
        write_options: PartitionWriteOptions,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<Vec<IndexFile>> {
        let schema = inverted_list_schema_for_version_with_block_size(
            self.with_position,
            self.format_version,
            self.block_size,
        );
        Box::pin(self.write_with_schema_and_stores_and_lease(
            store,
            store,
            store,
            schema,
            write_options,
            None,
            None,
            lease,
        ))
        .await
    }

    async fn write_with_schema_and_options(
        &mut self,
        store: &dyn IndexStore,
        schema: SchemaRef,
        write_options: PartitionWriteOptions,
        carried: Option<RemappedColumns<'_>>,
        max_covering_row_bytes: Option<&mut u64>,
    ) -> Result<Vec<IndexFile>> {
        self.write_with_schema_and_stores_and_lease(
            store,
            store,
            store,
            schema,
            write_options,
            carried,
            max_covering_row_bytes,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_with_schema_and_stores(
        &mut self,
        posting_store: &dyn IndexStore,
        token_store: &dyn IndexStore,
        doc_store: &dyn IndexStore,
        schema: SchemaRef,
        write_options: PartitionWriteOptions,
        carried: Option<RemappedColumns<'_>>,
        max_covering_row_bytes: Option<&mut u64>,
    ) -> Result<Vec<IndexFile>> {
        self.write_with_schema_and_stores_and_lease(
            posting_store,
            token_store,
            doc_store,
            schema,
            write_options,
            carried,
            max_covering_row_bytes,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_with_schema_and_stores_and_lease(
        &mut self,
        posting_store: &dyn IndexStore,
        token_store: &dyn IndexStore,
        doc_store: &dyn IndexStore,
        schema: SchemaRef,
        write_options: PartitionWriteOptions,
        carried: Option<RemappedColumns<'_>>,
        max_covering_row_bytes: Option<&mut u64>,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<Vec<IndexFile>> {
        let id = self.id;
        let with_position = self.with_position;
        let format_version = self.format_version;
        let token_set_format = self.token_set_format;
        let identity_column = self.identity_column;
        let docs = Arc::new(std::mem::take(&mut self.docs));
        let posting_lists = std::mem::take(&mut self.posting_lists);
        let tokens = std::mem::take(&mut self.tokens);
        self.max_posting_nested_growth_bytes = 0;
        let posting_path = posting_file_path(id);
        let token_path = token_file_path(id);
        let doc_path = doc_file_path(id);
        if write_options.sequential_writes {
            // Pre-validate strict carried covering read budgets before
            // overwriting postings or tokens so a rejection never leaves a
            // same-store destination with mismatched files.
            if let Some(carried_ref) = carried.as_ref() {
                Box::pin(validate_remapped_docs_read_budget(
                    &docs,
                    identity_column,
                    carried_ref,
                ))
                .await?;
            }
            let posting_file = Self::write_posting_lists_inner(
                id,
                with_position,
                format_version,
                posting_lists,
                posting_store,
                docs.clone(),
                &posting_path,
                schema,
                write_options,
                lease.clone(),
            )
            .await?;
            let token_file = Self::write_tokens_inner(
                id,
                token_set_format,
                tokens,
                token_store,
                &token_path,
                lease.clone(),
            )
            .await?;
            let _doc_lease = lease;
            let doc_file = Self::write_docs_inner(
                id,
                identity_column,
                doc_store,
                &docs,
                &doc_path,
                carried,
                max_covering_row_bytes,
            )
            .await?;
            return Ok(vec![posting_file, token_file, doc_file]);
        }
        let postings = Self::write_posting_lists_inner(
            id,
            with_position,
            format_version,
            posting_lists,
            posting_store,
            docs.clone(),
            &posting_path,
            schema,
            write_options,
            lease.clone(),
        );
        let tokens = Self::write_tokens_inner(
            id,
            token_set_format,
            tokens,
            token_store,
            &token_path,
            lease.clone(),
        );
        let documents = async {
            let _doc_lease = lease;
            Self::write_docs_inner(
                id,
                identity_column,
                doc_store,
                &docs,
                &doc_path,
                carried,
                max_covering_row_bytes,
            )
            .await
        };
        // Keep sibling writes alive through a failure so the caller can safely
        // reclaim the directory after the build returns.
        let (postings, tokens, documents) = tokio::join!(postings, tokens, documents);
        Ok(vec![postings?, tokens?, documents?])
    }

    #[cfg(test)]
    async fn write_posting_lists(
        &mut self,
        store: &dyn IndexStore,
        docs: Arc<DocSet>,
        path: &str,
        schema: SchemaRef,
    ) -> Result<IndexFile> {
        let posting_lists = std::mem::take(&mut self.posting_lists);
        Self::write_posting_lists_inner(
            self.id,
            self.with_position,
            self.format_version,
            posting_lists,
            store,
            docs,
            path,
            schema,
            PartitionWriteOptions::default(),
            None,
        )
        .await
    }

    #[instrument(level = "debug", skip_all)]
    #[allow(clippy::too_many_arguments)]
    async fn write_posting_lists_inner(
        id: u64,
        with_position: bool,
        format_version: InvertedListFormatVersion,
        posting_lists: Vec<PostingListBuilder>,
        store: &dyn IndexStore,
        docs: Arc<DocSet>,
        path: &str,
        schema: SchemaRef,
        write_options: PartitionWriteOptions,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<IndexFile> {
        let mut writer = store.new_index_file(path, schema.clone()).await?;

        log::info!(
            "writing {} posting lists of partition {}, with position {}",
            posting_lists.len(),
            id,
            with_position
        );
        let docs_for_batches = docs.clone();
        let schema_for_batches = schema.clone();
        let batch_rows = *LANCE_FTS_POSTING_BATCH_ROWS;
        let posting_batch_bytes = write_options.posting_batch_bytes.max(1);
        let (tx, rx) = async_channel::bounded(write_options.write_queue_size.max(1));
        let producer_lease = lease.clone();
        // The producer builds posting-list batches on the CPU pool and hands them
        // to the writer through a bounded channel. Each batch is built inside its
        // own `spawn_cpu` call and dispatched with an async `send().await` instead
        // of a blocking send: when the channel is full the producer *yields* its
        // task rather than parking the pool thread it is running on. Parking would
        // deadlock on hosts whose CPU pool has a single thread: once the consumer
        // accumulates enough data to flush an encoded column, the flush also needs
        // that pool. The parked producer and the starved consumer would then wait
        // on each other forever.
        let producer = lance_core::utils::tokio::spawn(async move {
            let mut batch_builder = PostingListBatchBuilder::new(
                schema_for_batches,
                with_position,
                format_version,
                batch_rows,
            );
            let mut posting_lists = posting_lists.into_iter();
            let mut encode_elapsed = Duration::ZERO;
            loop {
                let docs_for_batches = docs_for_batches.clone();
                let cpu_lease = producer_lease.clone();
                let encode_started = Instant::now();
                // Build the next batch on the CPU pool. The builder, remaining
                // posting lists, and payload-owning lease clone are moved in so
                // pool reservation persists even if the outer future cancels.
                let (next_builder, next_posting_lists, batch) = spawn_cpu(move || {
                    let _cpu_lease = cpu_lease;
                    let mut batch_builder = batch_builder;
                    let mut posting_lists = posting_lists;
                    let mut batch = None;
                    for posting_list in posting_lists.by_ref() {
                        posting_list.append_to_batch_with_docs(
                            &docs_for_batches,
                            &mut batch_builder,
                            format_version,
                        )?;
                        if batch_builder.len() >= batch_rows
                            || (format_version.uses_shared_position_stream()
                                && batch_builder.payload_bytes() >= posting_batch_bytes)
                        {
                            batch = Some(batch_builder.finish()?);
                            break;
                        }
                    }
                    if batch.is_none() && !batch_builder.is_empty() {
                        batch = Some(batch_builder.finish()?);
                    }
                    Result::Ok((batch_builder, posting_lists, batch))
                })
                .await?;
                encode_elapsed += encode_started.elapsed();
                batch_builder = next_builder;
                posting_lists = next_posting_lists;

                let Some(batch) = batch else {
                    // No more batches: the posting lists are exhausted.
                    break;
                };
                if tx.send(batch).await.is_err() {
                    // The receiver is gone, which only happens when the writer
                    // failed; stop producing and let that error surface there.
                    break;
                }
            }
            drop(producer_lease);

            Result::Ok(encode_elapsed)
        });

        let mut write_elapsed = Duration::ZERO;
        while let Ok(batch) = rx.recv().await {
            let write_started = Instant::now();
            let result = writer.write_record_batch(batch).await;
            write_elapsed += write_started.elapsed();
            if let Err(err) = result {
                drop(rx);
                // Wait for producer to stop; preserve the write error as the primary failure.
                let _ = producer.await;
                return Err(err);
            }
        }
        drop(rx);
        let encode_elapsed = producer.await??;
        let finish_started = Instant::now();
        let file = writer.finish().await?;
        write_elapsed += finish_started.elapsed();
        drop(lease);

        // Splits the cost of a partition write into the two halves that are
        // otherwise indistinguishable from the outside, so a build that fails on
        // an upload timeout shows whether encoding or the upload dominated.
        log::info!(
            "wrote posting lists of partition {}: {:.1?} encoding, {:.1?} writing",
            id,
            encode_elapsed,
            write_elapsed
        );
        Ok(file)
    }

    #[instrument(level = "debug", skip_all)]
    async fn write_tokens_inner(
        id: u64,
        token_set_format: TokenSetFormat,
        tokens: TokenDictionary,
        store: &dyn IndexStore,
        path: &str,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<IndexFile> {
        log::info!("writing tokens of partition {}", id);
        // Sorting the tokens and building the FST takes seconds for a partition
        // with millions of tokens. Tail partitions are written concurrently from
        // one task, so doing it inline would serialize all of them.
        let cpu_lease = lease.clone();
        let batch = spawn_cpu(move || {
            let _cpu_lease = cpu_lease;
            tokens.to_batch(token_set_format)
        })
        .await?;
        let mut writer = store.new_index_file(path, batch.schema()).await?;
        writer.write_record_batch(batch).await?;
        let file = writer.finish().await?;
        drop(lease);
        Ok(file)
    }

    #[instrument(level = "debug", skip_all)]
    pub(super) async fn write_docs_inner(
        id: u64,
        identity_column: &'static str,
        store: &dyn IndexStore,
        docs: &DocSet,
        path: &str,
        carried: Option<RemappedColumns<'_>>,
        mut max_covering_row_bytes: Option<&mut u64>,
    ) -> Result<IndexFile> {
        const DOC_WRITE_WINDOW_ROWS: usize = 65_536;

        log::info!("writing docs of partition {}", id);
        if let Some(carried) = carried {
            return Box::pin(write_remapped_docs(
                store,
                path,
                docs,
                identity_column,
                carried,
            ))
            .await;
        }
        let base_schema = docs.batch_schema(identity_column);
        let columns = document_columns(store);
        let schema = columns
            .map(|(columns, _)| columns.schema(&base_schema))
            .unwrap_or_else(|| base_schema.clone());
        let mut writer = store.new_index_file(path, schema.clone()).await?;
        if let Some((columns, budget)) = columns {
            let batch_rows = memory::covering_batch_rows(&schema, budget);
            for offset in (0..docs.len()).step_by(batch_rows) {
                let end = (offset + batch_rows).min(docs.len());
                let slice = docs.to_batch_range(identity_column, offset..end)?;
                let enriched = columns.append(slice, schema.clone()).await?;
                if let Some(bound) = max_covering_row_bytes.as_deref_mut() {
                    *bound = (*bound).max(memory::max_covering_row_bytes(&enriched));
                }
                writer.write_record_batch(enriched).await?;
            }
        } else if docs.is_empty() {
            writer
                .write_record_batch(docs.to_batch_range(identity_column, 0..0)?)
                .await?;
        } else {
            for offset in (0..docs.len()).step_by(DOC_WRITE_WINDOW_ROWS) {
                let end = (offset + DOC_WRITE_WINDOW_ROWS).min(docs.len());
                let batch = docs.to_batch_range(identity_column, offset..end)?;
                writer.write_record_batch(batch).await?;
            }
        }
        writer
            .finish_with_metadata(HashMap::from([(
                super::documents::TOTAL_TOKENS_KEY.to_owned(),
                docs.total_tokens_num().to_string(),
            )]))
            .await
    }
}

/// Conservative upper bound on how many tokens and token bytes a known
/// tokenizer configuration can emit from a document of `input_bytes` length.
/// Used to pre-verify fast-path `credit_lease` headroom before mutating
/// `self.builder`. Unknown/expanding tokenizers return `None` and automatically
/// take the exact reserve-before-growth staging path.
#[derive(Debug, Clone, Copy)]
pub(super) struct TokenizerExpansionBounds {
    max_tokens_num: usize,
    max_tokens_den: usize,
    max_token_bytes_per_input_byte: usize,
    base_token_bytes_cushion: usize,
    raw_single_token: bool,
}

impl TokenizerExpansionBounds {
    pub(super) fn from_params(params: &InvertedIndexParams) -> Option<Self> {
        // Only plain text documents have input-byte-bounded lexical expansion.
        // JSON documents flatten nested paths via `flatten_json` and can emit
        // unbounded prefix tokens per document, so they MUST use exact staging.
        if !matches!(params.lance_tokenizer.as_deref(), None | Some("text")) {
            return None;
        }
        match params.base_tokenizer.as_str() {
            "simple" | "whitespace" => Some(Self {
                // Tokens are separated by at least 1 delimiter byte, so a
                // string of length L emits at most (L + 1) / 2 tokens.
                max_tokens_num: 1,
                max_tokens_den: 2,
                max_token_bytes_per_input_byte: 4,
                base_token_bytes_cushion: 32,
                raw_single_token: false,
            }),
            "raw" => Some(Self {
                max_tokens_num: 1,
                max_tokens_den: 1,
                max_token_bytes_per_input_byte: 4,
                base_token_bytes_cushion: 32,
                raw_single_token: true,
            }),
            "ngram" => {
                let min_len = params.min_ngram_length.max(1) as usize;
                let max_len = params.max_ngram_length.max(params.min_ngram_length).max(1) as usize;
                let span = max_len.saturating_sub(min_len).saturating_add(1);
                Some(Self {
                    max_tokens_num: span,
                    max_tokens_den: 1,
                    max_token_bytes_per_input_byte: span.saturating_mul(max_len).saturating_mul(4),
                    base_token_bytes_cushion: max_len.saturating_mul(4).saturating_add(32),
                    raw_single_token: false,
                })
            }
            _ => None,
        }
    }

    fn max_tokens(&self, input_bytes: usize) -> Option<usize> {
        if self.raw_single_token {
            // `RawTokenizer` always emits 1 token even for `""` (`input_bytes == 0`).
            return Some(1);
        }
        if input_bytes == 0 {
            return Some(0);
        }
        if self.max_tokens_den == 2 && self.max_tokens_num == 1 {
            return Some(input_bytes.saturating_add(1) / 2);
        }
        input_bytes
            .checked_mul(self.max_tokens_num)
            .map(|n| n.div_ceil(self.max_tokens_den))
    }

    fn max_token_bytes(&self, input_bytes: usize) -> Option<usize> {
        if input_bytes == 0 {
            return Some(if self.raw_single_token {
                self.base_token_bytes_cushion
            } else {
                0
            });
        }
        input_bytes
            .checked_mul(self.max_token_bytes_per_input_byte)
            .and_then(|n| n.checked_add(self.base_token_bytes_cushion))
    }
}

enum DocIndexOutcome {
    EmptyDocSkipped,
    Indexed {
        token_count: usize,
        posting_bytes: usize,
        posting_entries: usize,
        token_occurrences: usize,
        used_oversize: bool,
    },
}

enum DocIndexAbort {
    HardLimitExceeded {
        actual: u64,
        limit: u64,
    },
    Acquire {
        error: AcquireError,
        needed_delta: usize,
    },
    Fatal(Error),
}

struct IndexWorker {
    worker_id: u64,
    identity_column: &'static str,
    tokenizer: Box<dyn LanceTokenizer>,
    dest_store: Arc<dyn IndexStore>,
    id_alloc: Arc<AtomicU64>,
    builder: InnerBuilder,
    /// Incrementally maintained `sum(pl.size())` across `self.builder.posting_lists`
    /// so retained-size accounting after staged merges is O(tokens_in_doc), never O(V).
    builder_posting_bytes: usize,
    /// Incrementally maintained `sum(pl.len())` across `self.builder.posting_lists`
    /// so tail merges can prove a sound O(1) upper bound.
    builder_posting_entries: usize,
    /// Incrementally maintained total emitted token occurrences in `self.builder`
    /// so positional tail merges can bound `merge_scratch_bytes` in O(1).
    builder_token_occurrences: usize,
    broker: Arc<FtsMemoryBroker>,
    stop: pipeline::Stop,
    builder_lease: SegmentLease,
    credit_lease: SegmentLease,
    temp_lease: SegmentLease,
    partitions: Vec<u64>,
    files: Vec<IndexFile>,
    schema: SchemaRef,
    memory_size: u64,
    single_doc_memory_limit_bytes: Option<u64>,
    write_options: PartitionWriteOptions,
    flush_semaphore: Option<Arc<tokio::sync::Semaphore>>,
    total_doc_length: usize,
    token_set_format: TokenSetFormat,
    token_ids: Vec<u32>,
    last_token_count: usize,
    coordinate_rank: usize,
    tokenizer_bounds: Option<TokenizerExpansionBounds>,
    run_sender: Option<pipeline::RunSender>,
}

pub(super) struct TailPartition {
    pub(super) builder: InnerBuilder,
    lease: Option<SegmentLease>,
    posting_bytes: Option<usize>,
    total_posting_entries: Option<usize>,
    total_token_occurrences: Option<usize>,
}

impl TailPartition {
    fn new(builder: InnerBuilder, lease: Option<SegmentLease>) -> Self {
        Self {
            builder,
            lease,
            posting_bytes: None,
            total_posting_entries: None,
            total_token_occurrences: None,
        }
    }

    fn with_tracked_stats(
        builder: InnerBuilder,
        lease: Option<SegmentLease>,
        posting_bytes: usize,
        total_posting_entries: usize,
        total_token_occurrences: usize,
    ) -> Self {
        Self {
            builder,
            lease,
            posting_bytes: Some(posting_bytes),
            total_posting_entries: Some(total_posting_entries),
            total_token_occurrences: Some(total_token_occurrences),
        }
    }

    fn memory_size(&self) -> u64 {
        match self.posting_bytes {
            Some(bytes) => (self.builder.outer_memory_size() + bytes) as u64,
            None => self.builder.memory_size(),
        }
    }
}

#[derive(Default)]
struct WorkerOutput {
    partitions: Vec<u64>,
    files: Vec<IndexFile>,
    tail_partition: Option<TailPartition>,
}

enum DocumentSource<'a> {
    Text(&'a str),
    StringList(&'a dyn Array),
}

#[derive(Debug, Clone, Copy)]
struct IndexWorkerConfig {
    with_position: bool,
    format_version: InvertedListFormatVersion,
    token_set_format: TokenSetFormat,
    single_doc_memory_limit_bytes: Option<u64>,
    write_options: PartitionWriteOptions,
    block_size: usize,
    coordinate_rank: usize,
    identity_column: &'static str,
    tokenizer_bounds: Option<TokenizerExpansionBounds>,
}

impl IndexWorker {
    fn sync_tracked_memory_size(&mut self) {
        self.memory_size = (self.builder_lease.bytes() + self.temp_lease.bytes()) as u64;
    }

    fn temporary_memory_size(&self) -> u64 {
        (self.token_ids.capacity() * std::mem::size_of::<u32>()) as u64
    }

    fn trim_temporary_buffers(&mut self) {
        if self.token_ids.capacity() > MAX_RETAINED_TOKEN_IDS {
            self.token_ids = Vec::with_capacity(self.last_token_count.min(MAX_RETAINED_TOKEN_IDS));
        }
        self.temp_lease
            .sync_down_to(self.temporary_memory_size() as usize);
        self.sync_tracked_memory_size();
    }

    fn new_empty_builder(&self) -> InnerBuilder {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            self.id_alloc
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            self.has_position(),
            self.token_set_format,
            self.builder.format_version,
            self.builder.block_size,
        )
        .with_identity_column(self.identity_column);
        builder.docs = DocSet::with_coordinate_rank(self.coordinate_rank);
        builder
    }

    fn reset_empty_builder_and_leases(&mut self) {
        self.builder = self.new_empty_builder();
        self.builder_posting_bytes = 0;
        self.builder_posting_entries = 0;
        self.builder_token_occurrences = 0;
        self.builder_lease.release_all();
        self.credit_lease.release_all();
        self.token_ids = Vec::new();
        self.temp_lease.release_all();
        self.sync_tracked_memory_size();
    }

    #[cfg(test)]
    async fn new(
        tokenizer: Box<dyn LanceTokenizer>,
        dest_store: Arc<dyn IndexStore>,
        id_alloc: Arc<AtomicU64>,
        config: IndexWorkerConfig,
    ) -> Result<Self> {
        let pool = FtsMemoryBroker::default_pool(usize::MAX as u64);
        let broker = FtsMemoryBroker::new(
            pool,
            1,
            config.single_doc_memory_limit_bytes.is_none(),
            None,
            Arc::new(FtsMemoryStats::default()),
        );
        Self::new_with_broker(
            1,
            tokenizer,
            dest_store,
            id_alloc,
            config,
            broker,
            pipeline::Stop::default(),
        )
        .await
    }

    async fn new_with_broker(
        worker_id: u64,
        tokenizer: Box<dyn LanceTokenizer>,
        dest_store: Arc<dyn IndexStore>,
        id_alloc: Arc<AtomicU64>,
        config: IndexWorkerConfig,
        broker: Arc<FtsMemoryBroker>,
        stop: pipeline::Stop,
    ) -> Result<Self> {
        let schema = inverted_list_schema_for_version_with_block_size(
            config.with_position,
            config.format_version,
            config.block_size,
        );

        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            id_alloc.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config.with_position,
            config.token_set_format,
            config.format_version,
            config.block_size,
        )
        .with_identity_column(config.identity_column);
        builder.docs = DocSet::with_coordinate_rank(config.coordinate_rank);

        let builder_lease = broker.new_worker_lease(worker_id, broker.max_builder_bytes());
        let credit_lease = broker.new_worker_lease(worker_id, None);
        let temp_lease = broker.new_worker_lease(worker_id, None);

        Ok(Self {
            worker_id,
            identity_column: config.identity_column,
            tokenizer,
            dest_store,
            builder,
            builder_posting_bytes: 0,
            builder_posting_entries: 0,
            builder_token_occurrences: 0,
            broker,
            stop,
            builder_lease,
            credit_lease,
            temp_lease,
            partitions: Vec::new(),
            files: Vec::new(),
            id_alloc,
            schema,
            memory_size: 0,
            single_doc_memory_limit_bytes: config.single_doc_memory_limit_bytes,
            write_options: config.write_options,
            flush_semaphore: None,
            total_doc_length: 0,
            token_set_format: config.token_set_format,
            token_ids: Vec::new(),
            last_token_count: 0,
            coordinate_rank: config.coordinate_rank,
            tokenizer_bounds: config.tokenizer_bounds,
            run_sender: None,
        })
    }

    fn has_position(&self) -> bool {
        self.schema
            .column_with_name(COMPRESSED_POSITION_COL)
            .is_some()
            || self.schema.column_with_name(POSITION_COL).is_some()
    }

    async fn handle_sibling_drain(&mut self) -> Result<()> {
        if !self.builder.docs.is_empty() {
            self.flush().await?;
        }
        self.credit_lease.release_all();
        self.token_ids = Vec::new();
        self.temp_lease.release_all();
        self.sync_tracked_memory_size();
        self.broker
            .wait_until_drain_clears(self.worker_id, &self.stop)
            .await
    }

    fn ensure_credit(&mut self, needed: usize) -> std::result::Result<(), AcquireError> {
        if self.credit_lease.bytes() >= needed {
            return Ok(());
        }
        let deficit = needed - self.credit_lease.bytes();
        let preferred = deficit.max(self.broker.chunk_bytes());
        self.credit_lease.try_grow_chunked(deficit, preferred)?;
        Ok(())
    }

    #[inline]
    fn compute_fast_path_prepay_bytes(
        &self,
        input_bytes: usize,
        bounds: TokenizerExpansionBounds,
    ) -> Option<(usize, usize)> {
        let max_tokens = bounds.max_tokens(input_bytes)?;
        let max_token_bytes = bounds.max_token_bytes(input_bytes)?;

        // Standalone upper bound is only consulted when a hard
        // `single_doc_memory_limit_bytes` is configured.
        let standalone_upper = if self.single_doc_memory_limit_bytes.is_some() {
            let standalone_tokens =
                TokenDictionary::default().growth_bound_for_new_tokens(max_tokens, max_token_bytes);
            let standalone_pl_vec = vec_growth_bound_bytes::<PostingListBuilder>(0, 0, max_tokens);
            let standalone_docs =
                DocSet::with_coordinate_rank(self.coordinate_rank).append_growth_bound(1);
            let standalone_temp = vec_growth_bound_bytes::<u32>(0, 0, max_tokens);
            let per_token_standalone = if self.has_position() {
                192usize
            } else {
                64usize
            };
            let standalone_nested = max_tokens.checked_mul(per_token_standalone)?;
            standalone_tokens
                .checked_add(standalone_pl_vec)?
                .checked_add(standalone_docs)?
                .checked_add(standalone_temp)?
                .checked_add(standalone_nested)?
        } else {
            0
        };

        // Builder-relative prepay bound covering every outer & nested growth
        // on `self.builder` and `self.token_ids`.
        let temp_target = max_tokens.max(self.last_token_count);
        let temp_growth = vec_growth_bound_bytes::<u32>(0, self.token_ids.capacity(), temp_target);
        let tokens_growth = self
            .builder
            .tokens
            .growth_bound_for_new_tokens(max_tokens, max_token_bytes);
        let pl_vec_growth = vec_growth_bound_bytes::<PostingListBuilder>(
            self.builder.posting_lists.len(),
            self.builder.posting_lists.capacity(),
            max_tokens,
        );
        let docs_growth = self.builder.docs.append_growth_bound(1);
        let per_token_nested = if self.has_position() {
            self.builder.max_posting_nested_growth_bytes.max(640)
        } else {
            self.builder.max_posting_nested_growth_bytes.max(64)
        };
        let nested_growth = max_tokens.checked_mul(per_token_nested)?;
        let extra_pos_stream = if self.has_position() {
            vec_growth_bound_bytes::<u8>(0, 0, max_tokens.checked_mul(5)?)
        } else {
            0
        };
        let builder_prepay = tokens_growth
            .checked_add(pl_vec_growth)?
            .checked_add(docs_growth)?
            .checked_add(nested_growth)?
            .checked_add(extra_pos_stream)?;
        let total_prepay = builder_prepay.checked_add(temp_growth)?;
        Some((total_prepay, standalone_upper))
    }

    async fn process_batch(&mut self, batch: RecordBatch) -> Result<()> {
        let doc_col = batch.column(0);
        let row_id_col = batch[ROW_ADDR].as_primitive::<datatypes::UInt64Type>();
        let doc_index_columns = (0..self.coordinate_rank)
            .map(|rank| {
                let column_name = doc_index_storage_column(rank);
                batch
                    .column_by_name(&column_name)
                    .ok_or_else(|| {
                        Error::index(format!(
                            "FTS document input is missing coordinate column {column_name}"
                        ))
                    })
                    .map(|column| column.as_primitive::<datatypes::UInt32Type>())
            })
            .collect::<Result<Vec<_>>>()?;
        match doc_col.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                for (row_index, (doc, row_id)) in iter_str_array(doc_col.as_ref())
                    .zip(row_id_col.values().iter())
                    .enumerate()
                {
                    let doc = match doc {
                        Some(doc) => doc,
                        None if self.coordinate_rank > 0 => "",
                        None => continue,
                    };
                    let doc_index = doc_index_columns
                        .iter()
                        .map(|column| column.value(row_index))
                        .collect::<Vec<_>>();
                    self.process_document(*row_id, DocumentSource::Text(doc), &doc_index)
                        .await?;
                }
            }
            DataType::List(_) => {
                if self.coordinate_rank > 0 {
                    return Err(Error::index(
                        "ListElement FTS input must be expanded to string documents before indexing"
                            .to_string(),
                    ));
                }
                self.process_string_list_batch::<i32>(doc_col, row_id_col)
                    .await?;
            }
            DataType::LargeList(_) => {
                if self.coordinate_rank > 0 {
                    return Err(Error::index(
                        "ListElement FTS input must be expanded to string documents before indexing"
                            .to_string(),
                    ));
                }
                self.process_string_list_batch::<i64>(doc_col, row_id_col)
                    .await?;
            }
            data_type => {
                return Err(Error::index(format!(
                    "expected Utf8, LargeUtf8, Utf8View, or a List or LargeList of these types, got {data_type}"
                )));
            }
        }

        Ok(())
    }

    async fn process_string_list_batch<Offset: arrow::array::OffsetSizeTrait>(
        &mut self,
        doc_col: &Arc<dyn Array>,
        row_id_col: &arrow_array::PrimitiveArray<datatypes::UInt64Type>,
    ) -> Result<()> {
        let docs = doc_col.as_list::<Offset>();
        match docs.value_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {}
            data_type => {
                return Err(Error::index(format!(
                    "expected list items of type Utf8, LargeUtf8, or Utf8View, got {data_type}"
                )));
            }
        }

        for (doc, row_id) in docs.iter().zip(row_id_col.values().iter()) {
            let Some(doc) = doc else {
                continue;
            };

            self.process_document(*row_id, DocumentSource::StringList(doc.as_ref()), &[])
                .await?;
        }

        Ok(())
    }

    fn checked_token_position(row_id: u64, token_position: usize) -> Result<u32> {
        u32::try_from(token_position).map_err(|_| {
            Error::invalid_input(format!(
                "token position overflow for row_id={row_id}: token_position={token_position}"
            ))
        })
    }

    fn materialize_string_list(elements: &dyn Array) -> String {
        let mut doc = String::new();
        for element in iter_str_array(elements).flatten() {
            if !doc.is_empty() {
                doc.push(' ');
            }
            doc.push_str(element);
        }
        doc
    }

    fn single_doc_limit_error(row_id: u64, actual: u64, limit: u64) -> Error {
        Error::invalid_input(format!(
            "single document row_id={} exceeds worker memory limit: {} > {} bytes",
            row_id, actual, limit
        ))
    }

    /// Execute direct in-place indexing into `self.builder` using already
    /// prepaid bytes in `self.credit_lease` (zero mutexes, zero atomics, zero
    /// staging). Caller MUST have verified `self.credit_lease.bytes() >= prepay`
    /// and `self.builder_lease.can_accommodate(prepay)` before calling.
    fn index_doc_fast_path_from_credit(
        &mut self,
        row_id: u64,
        text: &str,
        doc_index: &[u32],
    ) -> Result<()> {
        let with_position = self.has_position();
        let discount_overlaps = self.tokenizer.discount_overlaps();
        let old_temp_bytes = self.temporary_memory_size() as usize;
        let old_token_bytes = self.builder.tokens.memory_size();
        let old_pl_overhead =
            self.builder.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>();
        let doc_id = self.builder.docs.len() as u32;
        let mut token_num: u32 = 0;
        let mut doc_token_occurrences: usize = 0;
        let mut posting_memory_delta = 0i64;
        let mut max_nested_bound = self.builder.max_posting_nested_growth_bytes;

        if self.token_ids.capacity() < self.last_token_count {
            self.token_ids
                .reserve(self.last_token_count - self.token_ids.capacity());
        }
        self.token_ids.clear();

        if with_position {
            let tokenizer = &mut self.tokenizer;
            let builder = &mut self.builder;
            let token_ids = &mut self.token_ids;
            let posting_tail_codec = builder.posting_tail_codec;
            let block_size = builder.block_size;
            let mut last_position = None;
            let mut loop_error: Option<Error> = None;

            tokenizer.for_each_doc_token(text, &mut |token| {
                let position = match Self::checked_token_position(row_id, token.position) {
                    Ok(position) => position,
                    Err(err) => {
                        loop_error = Some(err);
                        return false;
                    }
                };
                let token_id = builder.tokens.get_or_add(&token.text);
                if token_id as usize == builder.posting_lists.len() {
                    builder.posting_lists.push(
                        PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                            true,
                            posting_tail_codec,
                            block_size,
                        ),
                    );
                }
                let posting_list = &mut builder.posting_lists[token_id as usize];
                match posting_list.add_occurrence_fast_path(doc_id, position, &mut max_nested_bound)
                {
                    Ok((is_new_doc, delta)) => {
                        if is_new_doc {
                            token_ids.push(token_id);
                        }
                        posting_memory_delta += delta;
                        doc_token_occurrences += 1;
                    }
                    Err(err) => {
                        loop_error = Some(err);
                        return false;
                    }
                }
                if !discount_overlaps || last_position != Some(token.position) {
                    match token_num.checked_add(1) {
                        Some(next) => token_num = next,
                        None => {
                            loop_error = Some(Error::invalid_input(format!(
                                "document length overflow for row_id={row_id}"
                            )));
                            return false;
                        }
                    }
                }
                last_position = Some(token.position);
                true
            });
            if let Some(err) = loop_error {
                return Err(err);
            }
        } else {
            let tokenizer = &mut self.tokenizer;
            let builder = &mut self.builder;
            let token_ids = &mut self.token_ids;
            let mut last_position = None;
            let mut loop_error: Option<Error> = None;

            tokenizer.for_each_doc_token(text, &mut |token| {
                let token_id = builder.tokens.get_or_add(&token.text);
                token_ids.push(token_id);
                if !discount_overlaps || last_position != Some(token.position) {
                    match token_num.checked_add(1) {
                        Some(next) => token_num = next,
                        None => {
                            loop_error = Some(Error::invalid_input(format!(
                                "document length overflow for row_id={row_id}"
                            )));
                            return false;
                        }
                    }
                }
                last_position = Some(token.position);
                true
            });
            if let Some(err) = loop_error {
                return Err(err);
            }
        }

        let token_delta = self.builder.tokens.memory_size() as i64 - old_token_bytes as i64;
        if token_num == 0 && self.coordinate_rank == 0 {
            self.last_token_count = 0;
            let new_pl_overhead =
                self.builder.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>();
            let builder_delta = token_delta + (new_pl_overhead as i64 - old_pl_overhead as i64);
            self.apply_fast_path_lease_delta(builder_delta, old_temp_bytes);
            self.trim_temporary_buffers();
            return Ok(());
        }

        if !with_position {
            self.builder
                .posting_lists
                .resize_with(self.builder.tokens.len(), || {
                    PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                        false,
                        self.builder.posting_tail_codec,
                        self.builder.block_size,
                    )
                });
        }
        let new_pl_overhead =
            self.builder.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>();

        let old_doc_bytes = self.builder.docs.memory_size();
        let appended_doc_id = if doc_index.is_empty() {
            self.builder.docs.append(row_id, token_num)
        } else {
            self.builder
                .docs
                .append_with_doc_index(row_id, token_num, doc_index)?
        };
        debug_assert_eq!(appended_doc_id, doc_id);
        let doc_delta = self.builder.docs.memory_size() as i64 - old_doc_bytes as i64;
        self.total_doc_length += text.len();

        let mut doc_posting_entries = 0usize;
        if with_position {
            doc_posting_entries = self.token_ids.len();
            for &token_id in &self.token_ids {
                let posting_list = &mut self.builder.posting_lists[token_id as usize];
                posting_memory_delta +=
                    posting_list.finish_open_doc_with_size_delta(doc_id, &mut max_nested_bound)?;
            }
        } else if token_num > 0 {
            doc_token_occurrences = self.token_ids.len();
            self.token_ids.sort_unstable();
            let mut iter = self.token_ids.iter();
            let mut current = *iter.next().unwrap();
            let mut count = 1u32;
            for &token_id in iter {
                if token_id == current {
                    count += 1;
                    continue;
                }
                let posting_list = &mut self.builder.posting_lists[current as usize];
                posting_memory_delta +=
                    posting_list.add_count_with_size_delta(doc_id, count, &mut max_nested_bound);
                doc_posting_entries += 1;
                current = token_id;
                count = 1;
            }
            let posting_list = &mut self.builder.posting_lists[current as usize];
            posting_memory_delta +=
                posting_list.add_count_with_size_delta(doc_id, count, &mut max_nested_bound);
            doc_posting_entries += 1;
        }
        self.builder.max_posting_nested_growth_bytes = max_nested_bound;
        self.builder_posting_bytes = self
            .builder_posting_bytes
            .saturating_add_signed(posting_memory_delta as isize);
        self.builder_posting_entries = self
            .builder_posting_entries
            .saturating_add(doc_posting_entries);
        self.builder_token_occurrences = self
            .builder_token_occurrences
            .saturating_add(doc_token_occurrences);
        self.last_token_count = self.token_ids.len();

        let builder_delta = token_delta
            + (new_pl_overhead as i64 - old_pl_overhead as i64)
            + doc_delta
            + posting_memory_delta;
        self.apply_fast_path_lease_delta(builder_delta, old_temp_bytes);
        self.trim_temporary_buffers();
        let max_credit = self.broker.max_retained_credit_bytes();
        if self.credit_lease.bytes() > max_credit {
            self.credit_lease.shrink_to(max_credit);
        }
        Ok(())
    }

    fn apply_fast_path_lease_delta(&mut self, builder_delta: i64, old_temp_bytes: usize) {
        if builder_delta > 0 {
            let delta = builder_delta as usize;
            let _ = self
                .builder_lease
                .transfer_from(&mut self.credit_lease, delta);
        } else if builder_delta < 0 {
            let shrink = (-builder_delta) as usize;
            self.builder_lease
                .shrink_to(self.builder_lease.bytes().saturating_sub(shrink));
        }
        let new_temp_bytes = self.temporary_memory_size() as usize;
        if new_temp_bytes > old_temp_bytes {
            let _ = self
                .temp_lease
                .transfer_from(&mut self.credit_lease, new_temp_bytes - old_temp_bytes);
        } else if new_temp_bytes < old_temp_bytes {
            self.temp_lease.shrink_to(new_temp_bytes);
        }
        self.sync_tracked_memory_size();
    }

    /// Reserve BEFORE every outer and nested allocation while indexing a single
    /// document into a fresh empty `InnerBuilder`.
    #[allow(clippy::too_many_arguments)]
    fn index_doc_into_empty_builder_reserved(
        tokenizer: &mut Box<dyn LanceTokenizer>,
        builder: &mut InnerBuilder,
        builder_lease: &mut SegmentLease,
        token_ids: &mut Vec<u32>,
        temp_lease: &mut SegmentLease,
        row_id: u64,
        text: &str,
        doc_index: &[u32],
        coordinate_rank: usize,
        single_doc_memory_limit_bytes: Option<u64>,
        oversize_guard: Option<&DrainGuard>,
    ) -> std::result::Result<DocIndexOutcome, DocIndexAbort> {
        debug_assert!(builder.docs.is_empty());
        let with_position = builder.with_position;
        let discount_overlaps = tokenizer.discount_overlaps();
        let doc_id = 0u32;
        let mut builder_actual = builder.memory_size() as usize;
        let mut temp_actual = token_ids.capacity() * std::mem::size_of::<u32>();
        let mut used_oversize = false;

        let ensure_builder_headroom = |lease: &mut SegmentLease,
                                       builder_actual: usize,
                                       temp_actual: usize,
                                       needed_growth: usize,
                                       used_oversize: &mut bool|
         -> std::result::Result<(), DocIndexAbort> {
            let headroom = lease.bytes().saturating_sub(builder_actual);
            if needed_growth <= headroom {
                return Ok(());
            }
            let delta = needed_growth - headroom;
            if let Some(limit) = single_doc_memory_limit_bytes
                && limit == 0
                && needed_growth > 0
            {
                return Err(DocIndexAbort::HardLimitExceeded {
                    actual: (builder_actual + temp_actual + needed_growth) as u64,
                    limit,
                });
            }
            match lease.try_grow(delta) {
                Ok(()) => Ok(()),
                Err(AcquireError::Exhausted(err)) => {
                    if let Some(guard) = oversize_guard {
                        lease.grow_oversize(delta, guard);
                        *used_oversize = true;
                        Ok(())
                    } else {
                        Err(DocIndexAbort::Acquire {
                            error: AcquireError::Exhausted(err),
                            needed_delta: delta,
                        })
                    }
                }
                Err(other) => Err(DocIndexAbort::Acquire {
                    error: other,
                    needed_delta: delta,
                }),
            }
        };

        let ensure_temp_headroom = |lease: &mut SegmentLease,
                                    builder_actual: usize,
                                    temp_actual: usize,
                                    needed_growth: usize,
                                    used_oversize: &mut bool|
         -> std::result::Result<(), DocIndexAbort> {
            let headroom = lease.bytes().saturating_sub(temp_actual);
            if needed_growth <= headroom {
                return Ok(());
            }
            let delta = needed_growth - headroom;
            if let Some(limit) = single_doc_memory_limit_bytes
                && limit == 0
                && needed_growth > 0
            {
                return Err(DocIndexAbort::HardLimitExceeded {
                    actual: (builder_actual + temp_actual + needed_growth) as u64,
                    limit,
                });
            }
            match lease.try_grow(delta) {
                Ok(()) => Ok(()),
                Err(AcquireError::Exhausted(err)) => {
                    if let Some(guard) = oversize_guard {
                        lease.grow_oversize(delta, guard);
                        *used_oversize = true;
                        Ok(())
                    } else {
                        Err(DocIndexAbort::Acquire {
                            error: AcquireError::Exhausted(err),
                            needed_delta: delta,
                        })
                    }
                }
                Err(other) => Err(DocIndexAbort::Acquire {
                    error: other,
                    needed_delta: delta,
                }),
            }
        };

        let check_hard_limit =
            |builder_actual: usize, temp_actual: usize| -> std::result::Result<(), DocIndexAbort> {
                if let Some(limit) = single_doc_memory_limit_bytes {
                    let total = (builder_actual as u64).saturating_add(temp_actual as u64);
                    if total > limit {
                        return Err(DocIndexAbort::HardLimitExceeded {
                            actual: total,
                            limit,
                        });
                    }
                }
                Ok(())
            };

        token_ids.clear();
        let mut token_num: u32 = 0;
        let mut token_occurrences: usize = 0;
        let mut last_position = None;
        let mut abort: Option<DocIndexAbort> = None;
        let posting_tail_codec = builder.posting_tail_codec;
        let block_size = builder.block_size;

        if with_position {
            tokenizer.for_each_doc_token(text, &mut |token| {
                let position = match Self::checked_token_position(row_id, token.position) {
                    Ok(position) => position,
                    Err(err) => {
                        abort = Some(DocIndexAbort::Fatal(err));
                        return false;
                    }
                };
                let existing_tid = builder.tokens.get(&token.text);
                let token_id = match existing_tid {
                    Some(tid) => tid,
                    None => {
                        let tok_growth = builder
                            .tokens
                            .growth_bound_for_new_tokens(1, token.text.len());
                        let pl_growth = vec_growth_bound_bytes::<PostingListBuilder>(
                            builder.posting_lists.len(),
                            builder.posting_lists.capacity(),
                            1,
                        );
                        if let Err(err) = ensure_builder_headroom(
                            builder_lease,
                            builder_actual,
                            temp_actual,
                            tok_growth.saturating_add(pl_growth),
                            &mut used_oversize,
                        ) {
                            abort = Some(err);
                            return false;
                        }
                        let old_tok = builder.tokens.memory_size();
                        let old_pl = builder.posting_lists.capacity()
                            * std::mem::size_of::<PostingListBuilder>();
                        let tid = builder.tokens.get_or_add(&token.text);
                        builder.posting_lists.push(
                            PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                                true,
                                posting_tail_codec,
                                block_size,
                            ),
                        );
                        builder_actual = builder_actual
                            + (builder.tokens.memory_size() - old_tok)
                            + (builder.posting_lists.capacity()
                                * std::mem::size_of::<PostingListBuilder>()
                                - old_pl);
                        if let Err(err) = check_hard_limit(builder_actual, temp_actual) {
                            abort = Some(err);
                            return false;
                        }
                        tid
                    }
                };

                let occ_growth =
                    builder.posting_lists[token_id as usize].next_occurrence_growth_bound();
                if let Err(err) = ensure_builder_headroom(
                    builder_lease,
                    builder_actual,
                    temp_actual,
                    occ_growth,
                    &mut used_oversize,
                ) {
                    abort = Some(err);
                    return false;
                }
                let temp_growth =
                    vec_growth_bound_bytes::<u32>(token_ids.len(), token_ids.capacity(), 1);
                if let Err(err) = ensure_temp_headroom(
                    temp_lease,
                    builder_actual,
                    temp_actual,
                    temp_growth,
                    &mut used_oversize,
                ) {
                    abort = Some(err);
                    return false;
                }

                let posting_list = &mut builder.posting_lists[token_id as usize];
                match posting_list.add_occurrence_with_size_delta(doc_id, position) {
                    Ok((is_new_doc, delta)) => {
                        if is_new_doc {
                            token_ids.push(token_id);
                            temp_actual = token_ids.capacity() * std::mem::size_of::<u32>();
                        }
                        token_occurrences += 1;
                        if delta >= 0 {
                            builder_actual += delta as usize;
                        } else {
                            builder_actual = builder_actual.saturating_sub((-delta) as usize);
                        }
                        let bound = posting_list.max_single_doc_nested_growth_bound();
                        if bound > builder.max_posting_nested_growth_bytes {
                            builder.max_posting_nested_growth_bytes = bound;
                        }
                        if let Err(err) = check_hard_limit(builder_actual, temp_actual) {
                            abort = Some(err);
                            return false;
                        }
                    }
                    Err(err) => {
                        abort = Some(DocIndexAbort::Fatal(err));
                        return false;
                    }
                }
                if !discount_overlaps || last_position != Some(token.position) {
                    match token_num.checked_add(1) {
                        Some(next) => token_num = next,
                        None => {
                            abort = Some(DocIndexAbort::Fatal(Error::invalid_input(format!(
                                "document length overflow for row_id={row_id}"
                            ))));
                            return false;
                        }
                    }
                }
                last_position = Some(token.position);
                true
            });
        } else {
            tokenizer.for_each_doc_token(text, &mut |token| {
                let token_id = match builder.tokens.get(&token.text) {
                    Some(tid) => tid,
                    None => {
                        let tok_growth = builder
                            .tokens
                            .growth_bound_for_new_tokens(1, token.text.len());
                        if let Err(err) = ensure_builder_headroom(
                            builder_lease,
                            builder_actual,
                            temp_actual,
                            tok_growth,
                            &mut used_oversize,
                        ) {
                            abort = Some(err);
                            return false;
                        }
                        let old_tok = builder.tokens.memory_size();
                        let tid = builder.tokens.get_or_add(&token.text);
                        builder_actual += builder.tokens.memory_size() - old_tok;
                        if let Err(err) = check_hard_limit(builder_actual, temp_actual) {
                            abort = Some(err);
                            return false;
                        }
                        tid
                    }
                };
                let temp_growth =
                    vec_growth_bound_bytes::<u32>(token_ids.len(), token_ids.capacity(), 1);
                if let Err(err) = ensure_temp_headroom(
                    temp_lease,
                    builder_actual,
                    temp_actual,
                    temp_growth,
                    &mut used_oversize,
                ) {
                    abort = Some(err);
                    return false;
                }
                token_ids.push(token_id);
                token_occurrences += 1;
                temp_actual = token_ids.capacity() * std::mem::size_of::<u32>();
                if let Err(err) = check_hard_limit(builder_actual, temp_actual) {
                    abort = Some(err);
                    return false;
                }
                if !discount_overlaps || last_position != Some(token.position) {
                    match token_num.checked_add(1) {
                        Some(next) => token_num = next,
                        None => {
                            abort = Some(DocIndexAbort::Fatal(Error::invalid_input(format!(
                                "document length overflow for row_id={row_id}"
                            ))));
                            return false;
                        }
                    }
                }
                last_position = Some(token.position);
                true
            });
        }

        if let Some(err) = abort {
            return Err(err);
        }

        if token_num == 0 && coordinate_rank == 0 {
            return Ok(DocIndexOutcome::EmptyDocSkipped);
        }

        if !with_position {
            let needed_pl = builder
                .tokens
                .len()
                .saturating_sub(builder.posting_lists.len());
            let pl_growth = vec_bulk_reserve_growth_bound_bytes::<PostingListBuilder>(
                builder.posting_lists.len(),
                builder.posting_lists.capacity(),
                needed_pl,
            );
            ensure_builder_headroom(
                builder_lease,
                builder_actual,
                temp_actual,
                pl_growth,
                &mut used_oversize,
            )?;
            let old_pl =
                builder.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>();
            builder.posting_lists.resize_with(builder.tokens.len(), || {
                PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                    false,
                    posting_tail_codec,
                    block_size,
                )
            });
            builder_actual += builder.posting_lists.capacity()
                * std::mem::size_of::<PostingListBuilder>()
                - old_pl;
            check_hard_limit(builder_actual, temp_actual)?;
        }

        let docs_growth = builder.docs.append_growth_bound(1);
        ensure_builder_headroom(
            builder_lease,
            builder_actual,
            temp_actual,
            docs_growth,
            &mut used_oversize,
        )?;
        let old_doc_bytes = builder.docs.memory_size();
        let appended_doc_id = if doc_index.is_empty() {
            builder.docs.append(row_id, token_num)
        } else {
            builder
                .docs
                .append_with_doc_index(row_id, token_num, doc_index)
                .map_err(DocIndexAbort::Fatal)?
        };
        debug_assert_eq!(appended_doc_id, doc_id);
        builder_actual += builder.docs.memory_size() - old_doc_bytes;
        check_hard_limit(builder_actual, temp_actual)?;

        let mut posting_entries = 0usize;
        if with_position {
            posting_entries = token_ids.len();
            for &token_id in token_ids.iter() {
                let finish_growth =
                    builder.posting_lists[token_id as usize].next_doc_finish_growth_bound();
                ensure_builder_headroom(
                    builder_lease,
                    builder_actual,
                    temp_actual,
                    finish_growth,
                    &mut used_oversize,
                )?;
                let posting_list = &mut builder.posting_lists[token_id as usize];
                let old_size = posting_list.size() as usize;
                posting_list
                    .finish_open_doc(doc_id)
                    .map_err(DocIndexAbort::Fatal)?;
                let new_size = posting_list.size() as usize;
                if new_size >= old_size {
                    builder_actual += new_size - old_size;
                } else {
                    builder_actual = builder_actual.saturating_sub(old_size - new_size);
                }
                let bound = posting_list.max_single_doc_nested_growth_bound();
                if bound > builder.max_posting_nested_growth_bytes {
                    builder.max_posting_nested_growth_bytes = bound;
                }
                check_hard_limit(builder_actual, temp_actual)?;
            }
        } else if token_num > 0 {
            token_ids.sort_unstable();
            let mut iter = token_ids.iter();
            let mut current = *iter.next().unwrap();
            let mut count = 1u32;
            let add_posting = |tid: u32,
                               freq: u32,
                               builder: &mut InnerBuilder,
                               builder_lease: &mut SegmentLease,
                               builder_actual: &mut usize,
                               used_oversize: &mut bool|
             -> std::result::Result<(), DocIndexAbort> {
                let finish_growth =
                    builder.posting_lists[tid as usize].next_doc_finish_growth_bound();
                ensure_builder_headroom(
                    builder_lease,
                    *builder_actual,
                    temp_actual,
                    finish_growth,
                    used_oversize,
                )?;
                let posting_list = &mut builder.posting_lists[tid as usize];
                let old_size = posting_list.size() as usize;
                posting_list.add(doc_id, PositionRecorder::Count(freq));
                let new_size = posting_list.size() as usize;
                if new_size >= old_size {
                    *builder_actual += new_size - old_size;
                } else {
                    *builder_actual = builder_actual.saturating_sub(old_size - new_size);
                }
                let bound = posting_list.max_single_doc_nested_growth_bound();
                if bound > builder.max_posting_nested_growth_bytes {
                    builder.max_posting_nested_growth_bytes = bound;
                }
                check_hard_limit(*builder_actual, temp_actual)
            };
            for &token_id in iter {
                if token_id == current {
                    count += 1;
                    continue;
                }
                add_posting(
                    current,
                    count,
                    builder,
                    builder_lease,
                    &mut builder_actual,
                    &mut used_oversize,
                )?;
                posting_entries += 1;
                current = token_id;
                count = 1;
            }
            add_posting(
                current,
                count,
                builder,
                builder_lease,
                &mut builder_actual,
                &mut used_oversize,
            )?;
            posting_entries += 1;
        }

        let posting_bytes = builder_actual.saturating_sub(builder.outer_memory_size());
        builder_lease.sync_down_to(builder_actual);
        temp_lease.sync_down_to(temp_actual);
        Ok(DocIndexOutcome::Indexed {
            token_count: token_ids.len(),
            posting_bytes,
            posting_entries,
            token_occurrences,
            used_oversize,
        })
    }

    async fn process_document(
        &mut self,
        row_id: u64,
        document: DocumentSource<'_>,
        doc_index: &[u32],
    ) -> Result<()> {
        let materialized;
        let text: &str = match document {
            DocumentSource::Text(doc) => doc,
            DocumentSource::StringList(elements) => {
                materialized = Self::materialize_string_list(elements);
                &materialized
            }
        };

        loop {
            if self.stop.is_cancelled() {
                return Ok(());
            }
            if self.broker.is_drain_active_for_other(self.worker_id) {
                self.handle_sibling_drain().await?;
                continue;
            }

            if !self.builder.docs.is_empty() {
                // Fast path: pre-verify both cumulative cap and `credit_lease`
                // BEFORE mutating `self.builder`. Skip fast path if the doc
                // could approach `single_doc_memory_limit_bytes` so hard-limit
                // enforcement is strictly order- and dictionary-independent.
                if let Some(bounds) = self.tokenizer_bounds
                    && let Some((prepay_bytes, standalone_upper)) =
                        self.compute_fast_path_prepay_bytes(text.len(), bounds)
                {
                    let safe_from_hard_limit = self
                        .single_doc_memory_limit_bytes
                        .is_none_or(|limit| (standalone_upper as u64) <= limit && limit > 0);
                    if safe_from_hard_limit && self.builder_lease.can_accommodate(prepay_bytes) {
                        match self.ensure_credit(prepay_bytes) {
                            Ok(()) => {
                                self.index_doc_fast_path_from_credit(row_id, text, doc_index)?;
                                if self.builder.docs.len() as u32 == u32::MAX {
                                    self.flush().await?;
                                }
                                return Ok(());
                            }
                            Err(AcquireError::DrainActive) => {
                                self.handle_sibling_drain().await?;
                                continue;
                            }
                            Err(AcquireError::Exhausted(_)) | Err(AcquireError::CapExceeded) => {
                                // Fall through to isolated single-doc staging.
                            }
                        }
                    }
                }

                // Isolated single-document staging: release prepaid credit so
                // staging sees maximum pool headroom without touching `self.builder`.
                self.credit_lease.release_all();
                let mut staged_builder = self.new_empty_builder();
                let mut staged_lease = self
                    .broker
                    .new_worker_lease(self.worker_id, self.builder_lease.max_bytes());
                let mut staged_token_ids = Vec::new();
                let mut staged_temp_lease = self.broker.new_worker_lease(self.worker_id, None);
                match Self::index_doc_into_empty_builder_reserved(
                    &mut self.tokenizer,
                    &mut staged_builder,
                    &mut staged_lease,
                    &mut staged_token_ids,
                    &mut staged_temp_lease,
                    row_id,
                    text,
                    doc_index,
                    self.coordinate_rank,
                    self.single_doc_memory_limit_bytes,
                    None,
                ) {
                    Ok(DocIndexOutcome::EmptyDocSkipped) => {
                        drop(staged_token_ids);
                        drop(staged_temp_lease);
                        drop(staged_builder);
                        drop(staged_lease);
                        self.last_token_count = 0;
                        self.trim_temporary_buffers();
                        return Ok(());
                    }
                    Ok(DocIndexOutcome::Indexed {
                        token_count,
                        posting_bytes,
                        posting_entries,
                        token_occurrences,
                        ..
                    }) => {
                        drop(staged_token_ids);
                        drop(staged_temp_lease);
                        staged_lease
                            .sync_down_to(staged_builder.outer_memory_size() + posting_bytes);
                        self.total_doc_length += text.len();

                        let (retained_growth, transient_scratch) = self
                            .builder
                            .estimate_merge_admission_bytes(&staged_builder)?;
                        let can_fit_cap = self.builder.docs.len() < u32::MAX as usize
                            && self.builder_lease.can_accommodate(
                                staged_lease.bytes().saturating_add(retained_growth),
                            );
                        if can_fit_cap {
                            let mut merge_credit =
                                self.broker.new_worker_lease(self.worker_id, None);
                            let mut scratch_lease =
                                self.broker.new_worker_lease(self.worker_id, None);
                            if merge_credit.try_grow(retained_growth).is_ok()
                                && scratch_lease.try_grow(transient_scratch).is_ok()
                            {
                                let posting_delta =
                                    self.builder.merge_from_with_size_delta(staged_builder)?;
                                drop(scratch_lease);
                                self.builder_posting_bytes = self
                                    .builder_posting_bytes
                                    .saturating_add_signed(posting_delta as isize);
                                self.builder_posting_entries =
                                    self.builder_posting_entries.saturating_add(posting_entries);
                                self.builder_token_occurrences = self
                                    .builder_token_occurrences
                                    .saturating_add(token_occurrences);
                                let _ = self.builder_lease.absorb(staged_lease);
                                let _ = self.builder_lease.absorb(merge_credit);
                                self.builder_lease.sync_down_to(
                                    self.builder.outer_memory_size() + self.builder_posting_bytes,
                                );
                                self.last_token_count = token_count;
                                self.sync_tracked_memory_size();
                                if self.builder.docs.len() as u32 == u32::MAX {
                                    self.flush().await?;
                                }
                                return Ok(());
                            }
                            self.broker
                                .stats()
                                .merge_admission_denials
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            drop(scratch_lease);
                            drop(merge_credit);
                        }

                        // Merge admission or cumulative cap declined: flush
                        // `self.builder` and promote `(staged_builder, staged_lease)`
                        // directly with zero re-tokenization and zero overshoot.
                        self.flush().await?;
                        self.builder = staged_builder;
                        self.builder_posting_bytes = posting_bytes;
                        self.builder_posting_entries = posting_entries;
                        self.builder_token_occurrences = token_occurrences;
                        self.builder_lease = staged_lease;
                        self.last_token_count = token_count;
                        self.sync_tracked_memory_size();
                        if self.broker.is_drain_active_for_other(self.worker_id) {
                            self.handle_sibling_drain().await?;
                        }
                        return Ok(());
                    }
                    Err(DocIndexAbort::HardLimitExceeded { actual, limit }) => {
                        return Err(Self::single_doc_limit_error(row_id, actual, limit));
                    }
                    Err(DocIndexAbort::Fatal(err)) => {
                        return Err(err);
                    }
                    Err(DocIndexAbort::Acquire {
                        error: AcquireError::DrainActive,
                        ..
                    }) => {
                        drop(staged_token_ids);
                        drop(staged_temp_lease);
                        drop(staged_builder);
                        drop(staged_lease);
                        self.handle_sibling_drain().await?;
                        continue;
                    }
                    Err(DocIndexAbort::Acquire {
                        error: AcquireError::Exhausted(_) | AcquireError::CapExceeded,
                        ..
                    }) => {
                        drop(staged_token_ids);
                        drop(staged_temp_lease);
                        drop(staged_builder);
                        drop(staged_lease);
                        self.flush().await?;
                        continue;
                    }
                }
            }

            // Empty-builder path: reserve before every outer & nested growth.
            self.credit_lease.release_all();
            self.token_ids = Vec::new();
            self.temp_lease.release_all();
            self.sync_tracked_memory_size();

            match Self::index_doc_into_empty_builder_reserved(
                &mut self.tokenizer,
                &mut self.builder,
                &mut self.builder_lease,
                &mut self.token_ids,
                &mut self.temp_lease,
                row_id,
                text,
                doc_index,
                self.coordinate_rank,
                self.single_doc_memory_limit_bytes,
                None,
            ) {
                Ok(DocIndexOutcome::EmptyDocSkipped) => {
                    self.last_token_count = 0;
                    self.trim_temporary_buffers();
                    return Ok(());
                }
                Ok(DocIndexOutcome::Indexed {
                    token_count,
                    posting_bytes,
                    posting_entries,
                    token_occurrences,
                    ..
                }) => {
                    self.builder_posting_bytes = posting_bytes;
                    self.builder_posting_entries = posting_entries;
                    self.builder_token_occurrences = token_occurrences;
                    self.total_doc_length += text.len();
                    self.last_token_count = token_count;
                    self.trim_temporary_buffers();
                    return Ok(());
                }
                Err(DocIndexAbort::HardLimitExceeded { actual, limit }) => {
                    self.reset_empty_builder_and_leases();
                    return Err(Self::single_doc_limit_error(row_id, actual, limit));
                }
                Err(DocIndexAbort::Fatal(err)) => {
                    self.reset_empty_builder_and_leases();
                    return Err(err);
                }
                Err(DocIndexAbort::Acquire {
                    error: AcquireError::CapExceeded,
                    needed_delta,
                }) => {
                    let attempted = (self.builder_lease.bytes()
                        + self.temp_lease.bytes()
                        + needed_delta) as u64;
                    self.reset_empty_builder_and_leases();
                    if let Some(limit) = self.single_doc_memory_limit_bytes {
                        return Err(Self::single_doc_limit_error(row_id, attempted, limit));
                    }
                    return Err(AcquireError::CapExceeded.into_lance_error());
                }
                Err(DocIndexAbort::Acquire {
                    error: AcquireError::DrainActive,
                    ..
                }) => {
                    self.reset_empty_builder_and_leases();
                    self.broker
                        .wait_until_drain_clears(self.worker_id, &self.stop)
                        .await?;
                    continue;
                }
                Err(DocIndexAbort::Acquire {
                    error: AcquireError::Exhausted(df_err),
                    needed_delta,
                }) => {
                    let attempted_total = (self.builder_lease.bytes()
                        + self.temp_lease.bytes()
                        + needed_delta) as u64;
                    if let Some(limit) = self.single_doc_memory_limit_bytes
                        && limit == 0
                    {
                        self.reset_empty_builder_and_leases();
                        return Err(Self::single_doc_limit_error(row_id, attempted_total, limit));
                    }

                    // Release EVERY byte before acquiring `DrainGuard` to make
                    // self-wait or circular deadlock impossible.
                    self.reset_empty_builder_and_leases();
                    let drain_guard = self
                        .broker
                        .acquire_drain_guard(self.worker_id, &self.stop)
                        .await?;
                    let _ = drain_guard
                        .wait_for_capacity_or_quiescence(needed_delta, &self.stop)
                        .await?;

                    // Retry under `DrainGuard`: first allow partial sibling
                    // drain; if pass 0 started without quiescence and still
                    // hits exhaustion, always wait for full quiescence and run
                    // pass 1 (avoiding the race where a sibling finishes
                    // draining during pass 0).
                    let mut final_err = df_err;
                    for pass in 0..2 {
                        let started_quiesced = drain_guard.is_quiesced();
                        let oversize_opt = (started_quiesced && self.broker.allow_soft_oversize())
                            .then_some(&drain_guard);
                        match Self::index_doc_into_empty_builder_reserved(
                            &mut self.tokenizer,
                            &mut self.builder,
                            &mut self.builder_lease,
                            &mut self.token_ids,
                            &mut self.temp_lease,
                            row_id,
                            text,
                            doc_index,
                            self.coordinate_rank,
                            self.single_doc_memory_limit_bytes,
                            oversize_opt,
                        ) {
                            Ok(DocIndexOutcome::EmptyDocSkipped) => {
                                self.last_token_count = 0;
                                self.trim_temporary_buffers();
                                drop(drain_guard);
                                return Ok(());
                            }
                            Ok(DocIndexOutcome::Indexed {
                                token_count,
                                posting_bytes,
                                posting_entries,
                                token_occurrences,
                                used_oversize,
                            }) => {
                                self.builder_posting_bytes = posting_bytes;
                                self.builder_posting_entries = posting_entries;
                                self.builder_token_occurrences = token_occurrences;
                                self.total_doc_length += text.len();
                                self.last_token_count = token_count;
                                self.trim_temporary_buffers();
                                if used_oversize {
                                    // Flush and drop oversize reservation BEFORE
                                    // releasing `drain_guard` so siblings never
                                    // overlap with the oversized partition.
                                    self.token_ids = Vec::new();
                                    self.temp_lease.release_all();
                                    self.flush().await?;
                                }
                                drop(drain_guard);
                                return Ok(());
                            }
                            Err(DocIndexAbort::HardLimitExceeded { actual, limit }) => {
                                self.reset_empty_builder_and_leases();
                                drop(drain_guard);
                                return Err(Self::single_doc_limit_error(row_id, actual, limit));
                            }
                            Err(DocIndexAbort::Fatal(err)) => {
                                self.reset_empty_builder_and_leases();
                                drop(drain_guard);
                                return Err(err);
                            }
                            Err(DocIndexAbort::Acquire {
                                error: AcquireError::CapExceeded,
                                needed_delta: delta,
                            }) => {
                                let attempted = (self.builder_lease.bytes()
                                    + self.temp_lease.bytes()
                                    + delta) as u64;
                                self.reset_empty_builder_and_leases();
                                drop(drain_guard);
                                if let Some(limit) = self.single_doc_memory_limit_bytes {
                                    return Err(Self::single_doc_limit_error(
                                        row_id, attempted, limit,
                                    ));
                                }
                                return Err(AcquireError::CapExceeded.into_lance_error());
                            }
                            Err(DocIndexAbort::Acquire {
                                error: AcquireError::Exhausted(err),
                                needed_delta: delta,
                            }) => {
                                let attempted = (self.builder_lease.bytes()
                                    + self.temp_lease.bytes()
                                    + delta) as u64;
                                self.reset_empty_builder_and_leases();
                                if pass == 0 && !started_quiesced {
                                    drain_guard.wait_for_quiescence(&self.stop).await?;
                                    final_err = err;
                                    continue;
                                }
                                drop(drain_guard);
                                if let Some(limit) = self.single_doc_memory_limit_bytes
                                    && (limit == 0 || attempted > limit)
                                {
                                    return Err(Self::single_doc_limit_error(
                                        row_id, attempted, limit,
                                    ));
                                }
                                return Err(Error::from(err));
                            }
                            Err(DocIndexAbort::Acquire {
                                error: AcquireError::DrainActive,
                                ..
                            }) => {
                                unreachable!("DrainGuard holder cannot see DrainActive");
                            }
                        }
                    }
                    drop(drain_guard);
                    return Err(Error::from(final_err));
                }
            }
        }
    }

    #[instrument(level = "debug", skip_all)]
    async fn flush(&mut self) -> Result<()> {
        if self.builder.docs.is_empty() {
            return Ok(());
        }

        self.broker
            .stats()
            .reactive_flushes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        log::info!(
            "flushing posting lists, memory size: {} MiB",
            self.builder_lease.bytes() / (1024 * 1024)
        );
        let replacement = self.new_empty_builder();
        let builder = std::mem::replace(&mut self.builder, replacement);
        self.builder_posting_bytes = 0;
        self.builder_posting_entries = 0;
        self.builder_token_occurrences = 0;
        let replacement_lease = self
            .broker
            .new_worker_lease(self.worker_id, self.builder_lease.max_bytes());
        let flushed_lease = Arc::new(std::mem::replace(
            &mut self.builder_lease,
            replacement_lease,
        ));
        self.sync_tracked_memory_size();

        if let Some(sender) = &self.run_sender {
            return sender.send(builder, Some(flushed_lease)).await;
        }
        let written_partition_id = builder.id();
        let mut builder = builder;
        let _flush_permit = if let Some(semaphore) = &self.flush_semaphore {
            Some(
                semaphore
                    .clone()
                    .acquire_owned()
                    .await
                    .map_err(|_| Error::internal("FTS flush semaphore closed".to_owned()))?,
            )
        } else {
            None
        };
        let files = builder
            .write_with_options_and_lease(
                self.dest_store.as_ref(),
                self.write_options,
                Some(flushed_lease),
            )
            .await
            .map_err(|err| {
                Error::execution(format!(
                    "failed to write finalized partition {}: {err}",
                    written_partition_id
                ))
            })?;
        self.files.extend(files);
        self.partitions.push(written_partition_id);
        Ok(())
    }

    #[cfg(test)]
    async fn finish(mut self) -> Result<WorkerOutput> {
        self.credit_lease.release_all();
        self.token_ids = Vec::new();
        self.temp_lease.release_all();
        self.sync_tracked_memory_size();
        if let Some(sender) = self.run_sender {
            if !self.builder.docs.is_empty() || self.coordinate_rank > 0 {
                sender
                    .send(self.builder, Some(Arc::new(self.builder_lease)))
                    .await?;
            }
            return Ok(WorkerOutput {
                partitions: self.partitions,
                files: self.files,
                tail_partition: None,
            });
        }
        let tail_partition = if self.builder.docs.is_empty() && self.coordinate_rank == 0 {
            None
        } else {
            self.builder_lease.convert_to_tail();
            Some(TailPartition::with_tracked_stats(
                self.builder,
                Some(self.builder_lease),
                self.builder_posting_bytes,
                self.builder_posting_entries,
                self.builder_token_occurrences,
            ))
        };
        Ok(WorkerOutput {
            partitions: self.partitions,
            files: self.files,
            tail_partition,
        })
    }

    async fn finish_with_coordination(
        mut self,
        ingest_guard: IngestWorkerGuard,
        drain_rx: &mut tokio::sync::watch::Receiver<u64>,
        ingesting_rx: &mut tokio::sync::watch::Receiver<usize>,
    ) -> Result<WorkerOutput> {
        self.credit_lease.release_all();
        self.token_ids = Vec::new();
        self.temp_lease.release_all();
        self.sync_tracked_memory_size();
        ingest_guard.finish_ingesting();

        if let Some(sender) = self.run_sender {
            if !self.builder.docs.is_empty() || self.coordinate_rank > 0 {
                sender
                    .send(self.builder, Some(Arc::new(self.builder_lease)))
                    .await?;
            }
            return Ok(WorkerOutput {
                partitions: self.partitions,
                files: self.files,
                tail_partition: None,
            });
        }

        if self.builder.docs.is_empty() {
            let tail_partition = if self.coordinate_rank > 0 {
                self.builder_lease.convert_to_tail();
                Some(TailPartition::with_tracked_stats(
                    self.builder,
                    Some(self.builder_lease),
                    self.builder_posting_bytes,
                    self.builder_posting_entries,
                    self.builder_token_occurrences,
                ))
            } else {
                None
            };
            return Ok(WorkerOutput {
                partitions: self.partitions,
                files: self.files,
                tail_partition,
            });
        }

        // Park finished non-empty builders while sibling workers are still
        // ingesting so a drain can immediately reclaim finished-tail capacity
        // instead of stranding memory. On ample memory (no drain), all workers
        // return in-memory `TailPartition`s together with zero extra flushes.
        while *ingesting_rx.borrow_and_update() > 0 {
            if self.broker.is_drain_active_for_other(self.worker_id) {
                let _ = drain_rx.borrow_and_update();
                self.broker
                    .stats()
                    .reclaimed_finished_tails
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.flush().await?;
                return Ok(WorkerOutput {
                    partitions: self.partitions,
                    files: self.files,
                    tail_partition: None,
                });
            }
            tokio::select! {
                biased;
                _ = self.stop.cancelled() => return Ok(WorkerOutput::default()),
                _ = drain_rx.changed() => {}
                _ = ingesting_rx.changed() => {}
            }
        }

        self.builder_lease.convert_to_tail();
        Ok(WorkerOutput {
            partitions: self.partitions,
            files: self.files,
            tail_partition: Some(TailPartition::with_tracked_stats(
                self.builder,
                Some(self.builder_lease),
                self.builder_posting_bytes,
                self.builder_posting_entries,
                self.builder_token_occurrences,
            )),
        })
    }
}

#[derive(Debug, Clone)]
pub enum PositionRecorder {
    Position(SmallVec<[u32; 2]>),
    Count(u32),
}

impl PositionRecorder {
    pub fn len(&self) -> u32 {
        match self {
            Self::Position(positions) => positions.len() as u32,
            Self::Count(count) => *count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Position(positions) => positions.into_vec(),
            Self::Count(_) => vec![0],
        }
    }
}

#[derive(Debug, Eq, PartialEq, Clone, DeepSizeOf)]
pub struct ScoredDoc {
    pub row_id: u64,
    pub doc_index: Vec<u32>,
    pub score: OrderedFloat,
}

impl ScoredDoc {
    pub fn new(row_id: u64, score: f32) -> Self {
        Self {
            row_id,
            doc_index: Vec::new(),
            score: OrderedFloat(score),
        }
    }

    pub fn with_doc_index(row_id: u64, doc_index: Vec<u32>, score: f32) -> Self {
        Self {
            row_id,
            doc_index,
            score: OrderedFloat(score),
        }
    }
}

impl PartialOrd for ScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredDoc {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score.cmp(&other.score)
    }
}

pub fn legacy_inverted_list_schema(with_position: bool) -> SchemaRef {
    let mut fields = vec![
        arrow_schema::Field::new(ROW_ID, arrow_schema::DataType::UInt64, false),
        arrow_schema::Field::new(FREQUENCY_COL, arrow_schema::DataType::Float32, false),
    ];
    if with_position {
        fields.push(arrow_schema::Field::new(
            POSITION_COL,
            arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::Int32,
                true,
            ))),
            false,
        ));
    }
    Arc::new(arrow_schema::Schema::new(fields))
}

pub fn inverted_list_schema(with_position: bool) -> SchemaRef {
    inverted_list_schema_for_version(with_position, current_fts_format_version())
}

pub fn inverted_list_schema_for_version(
    with_position: bool,
    format_version: InvertedListFormatVersion,
) -> SchemaRef {
    inverted_list_schema_for_version_with_block_size(
        with_position,
        format_version,
        LEGACY_BLOCK_SIZE,
    )
}

pub fn inverted_list_schema_for_version_with_block_size(
    with_position: bool,
    format_version: InvertedListFormatVersion,
    block_size: usize,
) -> SchemaRef {
    inverted_list_schema_for_version_with_block_size_and_impacts(
        with_position,
        format_version,
        block_size,
        true,
    )
}

pub(crate) fn inverted_list_schema_for_version_with_block_size_and_impacts(
    with_position: bool,
    format_version: InvertedListFormatVersion,
    block_size: usize,
    with_impacts: bool,
) -> SchemaRef {
    validate_format_version_block_size(format_version, block_size)
        .expect("invalid FTS format version for posting block size");
    match format_version {
        InvertedListFormatVersion::V1 => {
            inverted_list_schema_v1(with_position, block_size, with_impacts)
        }
        InvertedListFormatVersion::V2 | InvertedListFormatVersion::V3 => {
            inverted_list_schema_with_tail_codec_and_position_codec(
                with_position,
                format_version,
                PostingTailCodec::VarintDelta,
                Some(PositionStreamCodec::PackedDelta),
                block_size,
                with_impacts,
            )
        }
    }
}

fn inverted_list_schema_v1(
    with_position: bool,
    block_size: usize,
    with_impacts: bool,
) -> SchemaRef {
    let mut fields = vec![
        arrow_schema::Field::new(
            POSTING_COL,
            datatypes::DataType::List(Arc::new(Field::new(
                "item",
                datatypes::DataType::LargeBinary,
                true,
            ))),
            false,
        ),
        arrow_schema::Field::new(MAX_SCORE_COL, datatypes::DataType::Float32, false),
        arrow_schema::Field::new(LENGTH_COL, datatypes::DataType::UInt32, false),
    ];
    if with_impacts {
        fields.push(arrow_schema::Field::new(
            IMPACT_COL,
            datatypes::DataType::List(Arc::new(Field::new(
                "item",
                datatypes::DataType::LargeBinary,
                true,
            ))),
            false,
        ));
    }
    if with_position {
        fields.push(arrow_schema::Field::new(
            POSITION_COL,
            arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                    "item",
                    arrow_schema::DataType::LargeBinary,
                    true,
                ))),
                true,
            ))),
            false,
        ));
    }
    Arc::new(arrow_schema::Schema::new_with_metadata(
        fields,
        HashMap::from([
            (POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string()),
            (
                FTS_FORMAT_VERSION_KEY.to_owned(),
                InvertedListFormatVersion::V1.index_version().to_string(),
            ),
        ]),
    ))
}

pub fn inverted_list_schema_with_tail_codec(
    with_position: bool,
    posting_tail_codec: PostingTailCodec,
) -> SchemaRef {
    let format_version = InvertedListFormatVersion::from_posting_tail_codec_and_block_size(
        posting_tail_codec,
        LEGACY_BLOCK_SIZE,
    )
    .expect("invalid posting tail codec for posting block size");
    inverted_list_schema_with_tail_codec_and_position_codec(
        with_position,
        format_version,
        posting_tail_codec,
        Some(PositionStreamCodec::PackedDelta),
        LEGACY_BLOCK_SIZE,
        false,
    )
}

fn inverted_list_schema_with_tail_codec_and_position_codec(
    with_position: bool,
    format_version: InvertedListFormatVersion,
    posting_tail_codec: PostingTailCodec,
    position_codec: Option<PositionStreamCodec>,
    block_size: usize,
    with_impacts: bool,
) -> SchemaRef {
    let mut fields = vec![
        // we compress the posting lists (including row ids and frequencies),
        // and store the compressed posting lists, so it's a large binary array
        arrow_schema::Field::new(
            POSTING_COL,
            datatypes::DataType::List(Arc::new(Field::new(
                "item",
                datatypes::DataType::LargeBinary,
                true,
            ))),
            false,
        ),
        arrow_schema::Field::new(MAX_SCORE_COL, datatypes::DataType::Float32, false),
        arrow_schema::Field::new(LENGTH_COL, datatypes::DataType::UInt32, false),
    ];
    if with_impacts {
        fields.push(arrow_schema::Field::new(
            IMPACT_COL,
            datatypes::DataType::List(Arc::new(Field::new(
                "item",
                datatypes::DataType::LargeBinary,
                true,
            ))),
            false,
        ));
    }
    if with_position {
        fields.push(arrow_schema::Field::new(
            COMPRESSED_POSITION_COL,
            arrow_schema::DataType::LargeBinary,
            false,
        ));
        fields.push(arrow_schema::Field::new(
            POSITION_BLOCK_OFFSET_COL,
            arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::UInt32,
                true,
            ))),
            false,
        ));
    }
    let mut metadata = HashMap::from([(
        POSTING_TAIL_CODEC_KEY.to_owned(),
        posting_tail_codec.as_str().to_owned(),
    )]);
    metadata.insert(
        FTS_FORMAT_VERSION_KEY.to_owned(),
        format_version.index_version().to_string(),
    );
    metadata.insert(POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string());
    if let Some(position_codec) = position_codec.filter(|_| with_position) {
        metadata.insert(
            POSITIONS_LAYOUT_KEY.to_owned(),
            POSITIONS_LAYOUT_SHARED_STREAM_V2.to_owned(),
        );
        metadata.insert(
            POSITIONS_CODEC_KEY.to_owned(),
            position_codec.as_str().to_owned(),
        );
    }
    Arc::new(arrow_schema::Schema::new_with_metadata(fields, metadata))
}

pub(crate) fn token_file_path(partition_id: u64) -> String {
    format!("part_{}_{}", partition_id, TOKENS_FILE)
}

pub(crate) fn posting_file_path(partition_id: u64) -> String {
    format!("part_{}_{}", partition_id, INVERT_LIST_FILE)
}

pub fn doc_file_path(partition_id: u64) -> String {
    format!("part_{}_{}", partition_id, DOCS_FILE)
}

const PARTITION_FILE_SUFFIXES: [&str; 3] = [TOKENS_FILE, INVERT_LIST_FILE, DOCS_FILE];

fn partition_file_path(partition_id: u64, suffix: &str) -> String {
    format!("part_{}_{}", partition_id, suffix)
}

/// Controls partition consolidation while completing an FTS segment.
#[derive(Debug, Clone)]
pub struct FinalizeOptions {
    /// Merge small partitions when extending or merging an existing segment.
    pub consolidate_small_partitions: bool,
}

impl Default for FinalizeOptions {
    fn default() -> Self {
        Self {
            consolidate_small_partitions: true,
        }
    }
}

impl FinalizeOptions {
    pub fn copy_only() -> Self {
        Self {
            consolidate_small_partitions: false,
        }
    }
}

/// Planning estimate of decoded builder bytes per stored byte, as a ratio of
/// `DECODED_PER_STORED_NUM / DECODED_PER_STORED_DEN`. Measured at 1.47-1.51
/// on two corpora (positions on, v3 format). Partitions estimated below the
/// effective target are candidates, including a larger partial partition
/// that can still take a small tail. Candidates are packed into groups under
/// that target; inputs at or above it are copied. Stored size only plans:
/// decoded size is checked against the worker limit again while merging,
/// and a group may produce multiple partitions. Decoding one input cannot be
/// interrupted, so this estimate does not establish a hard memory cap.
const DECODED_PER_STORED_NUM: u64 = 3;
const DECODED_PER_STORED_DEN: u64 = 2;
/// A merge group's working set is more than its decoded members: both inputs
/// stay alive while one is merged into the other, the posting lists are then
/// re-encoded in chunks with the upload buffers behind them, and the
/// allocator keeps slack on top. Measured at about 4x the decoded bytes for
/// groups of three 350 MiB partitions; this multiplies the group's
/// reservation in the shared memory budget.
const MERGE_WORKING_SET_NUM: u64 = 4;
const MERGE_WORKING_SET_DEN: u64 = 1;

fn estimated_decoded_bytes(stored_bytes: u64) -> u64 {
    stored_bytes.saturating_mul(DECODED_PER_STORED_NUM) / DECODED_PER_STORED_DEN
}

fn estimate_partition_decoded_bytes(partition: &InvertedPartition) -> u64 {
    let posting_bytes = estimated_decoded_bytes(partition.inverted_list.posting_data_size_bytes());
    let token_bytes = (partition.tokens.len() as u64).saturating_mul(64);
    let doc_bytes = (partition.docs.len() as u64).saturating_mul(16);
    posting_bytes
        .saturating_add(token_bytes)
        .saturating_add(doc_bytes)
}

fn estimated_merge_working_set_bytes(stored_bytes: u64) -> u64 {
    estimated_decoded_bytes(stored_bytes).saturating_mul(MERGE_WORKING_SET_NUM)
        / MERGE_WORKING_SET_DEN
}

/// Bounds for planning merge groups: the largest stored size a consolidation
/// candidate may have, and the largest estimated decoded size of one group.
/// A group is planned to the worker limit, but its working set must also fit
/// the whole build budget, which a build with fewer workers than the
/// working-set factor makes the tighter bound. The candidate ceiling follows
/// this effective target; candidates that cannot share a group are copied.
fn consolidation_limits(memory_limit_bytes: u64, total_budget_bytes: u64) -> (u64, u64) {
    let group_max_decoded_bytes =
        memory_limit_bytes.min(total_budget_bytes * MERGE_WORKING_SET_DEN / MERGE_WORKING_SET_NUM);
    let candidate_max_stored_bytes =
        group_max_decoded_bytes * DECODED_PER_STORED_DEN / DECODED_PER_STORED_NUM;
    (candidate_max_stored_bytes, group_max_decoded_bytes)
}

/// The memory budget is accounted in this granularity.
const BUDGET_UNIT_SHIFT: u32 = 20;

/// A partition as listed in the index directory.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StagedPartition {
    old_id: u64,
    stored_bytes: u64,
}

/// Partitions to decode and merge together, and the final ids reserved
/// for whatever they produce: one per member, since the decoded memory guard
/// may split the group back apart.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConsolidationGroup {
    members: Vec<StagedPartition>,
    reserved_ids: std::ops::Range<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FinalizePlan {
    retained: Vec<u64>,
    groups: Vec<ConsolidationGroup>,
}

fn plan_finalize(
    mut partitions: Vec<StagedPartition>,
    candidate_max_stored_bytes: u64,
    group_max_estimated_bytes: u64,
    max_partition_id: u64,
) -> Result<FinalizePlan> {
    partitions.sort_by_key(|partition| partition.old_id);
    partitions.dedup_by_key(|partition| partition.old_id);
    let (candidates, mut retained): (Vec<_>, Vec<_>) = partitions
        .into_iter()
        .partition(|partition| partition.stored_bytes < candidate_max_stored_bytes);

    let mut candidates = candidates;
    candidates.sort_by_key(|partition| (partition.stored_bytes, partition.old_id));
    let mut groups: Vec<Vec<StagedPartition>> = Vec::new();
    let mut group_estimated_bytes = 0u64;
    for partition in candidates {
        let estimated_bytes = estimated_decoded_bytes(partition.stored_bytes);
        match groups.last_mut() {
            Some(group)
                if group_estimated_bytes.saturating_add(estimated_bytes)
                    < group_max_estimated_bytes =>
            {
                group.push(partition);
                group_estimated_bytes += estimated_bytes;
            }
            _ => {
                groups.push(vec![partition]);
                group_estimated_bytes = estimated_bytes;
            }
        }
    }
    // A lone candidate gains nothing from decoding.
    let (groups, singles): (Vec<_>, Vec<_>) = groups.into_iter().partition(|group| group.len() > 1);
    retained.extend(singles.into_iter().flatten());
    retained.sort_by_key(|partition| partition.old_id);

    let retained = retained
        .into_iter()
        .map(|partition| partition.old_id)
        .collect();
    // Inputs already occupy their final paths. Reserve new ids beyond all of
    // them, including packed partitions excluded from the merge candidates.
    let mut next_id = max_partition_id.checked_add(1);
    let mut planned = Vec::with_capacity(groups.len());
    for members in groups {
        let overflow = || Error::index("FTS partition id overflow".to_owned());
        let start = next_id.ok_or_else(overflow)?;
        let end = start
            .checked_add(members.len() as u64)
            .ok_or_else(overflow)?;
        planned.push(ConsolidationGroup {
            members,
            reserved_ids: start..end,
        });
        next_id = Some(end);
    }
    Ok(FinalizePlan {
        retained,
        groups: planned,
    })
}

struct FileProgress {
    completed: u64,
    progress: Arc<dyn IndexBuildProgress>,
}

impl FileProgress {
    async fn advance(&mut self, files: u64) -> Result<()> {
        self.completed += files;
        self.progress
            .stage_progress("remap_partition_files", self.completed)
            .await
    }
}

/// Memory reservations shared by partition consolidation groups.
struct FinalizeBudget {
    bytes: Arc<tokio::sync::Semaphore>,
    total_units: u32,
}

impl FinalizeBudget {
    fn new(total_bytes: u64) -> Self {
        let total_units = Self::units_of(total_bytes, u32::MAX);
        Self {
            bytes: Arc::new(tokio::sync::Semaphore::new(total_units as usize)),
            total_units,
        }
    }

    fn units_of(bytes: u64, cap: u32) -> u32 {
        let units = (bytes + (1u64 << BUDGET_UNIT_SHIFT) - 1) >> BUDGET_UNIT_SHIFT;
        units.clamp(1, cap as u64) as u32
    }

    /// Reserve `bytes`, waiting for others to release. A request above the
    /// whole budget takes the whole budget rather than waiting forever; the
    /// planner keeps groups under the budget, so that is worth a warning.
    async fn reserve(&self, bytes: u64) -> Result<BudgetLease> {
        let units = Self::units_of(bytes, self.total_units);
        if units == self.total_units && bytes > (self.total_units as u64) << BUDGET_UNIT_SHIFT {
            tracing::warn!(
                requested_bytes = bytes,
                budget_bytes = (self.total_units as u64) << BUDGET_UNIT_SHIFT,
                "FTS finalize reservation exceeds the whole memory budget; proceeding with the budget"
            );
        }
        let permit = self
            .bytes
            .clone()
            .acquire_many_owned(units)
            .await
            .map_err(|_| Error::internal("finalize memory budget closed".to_owned()))?;
        Ok(BudgetLease {
            budget_bytes: self.bytes.clone(),
            total_units: self.total_units,
            permits: vec![permit],
            held_units: units,
        })
    }
}

struct BudgetLease {
    budget_bytes: Arc<tokio::sync::Semaphore>,
    total_units: u32,
    permits: Vec<tokio::sync::OwnedSemaphorePermit>,
    held_units: u32,
}

impl BudgetLease {
    /// Grow the reservation to cover `bytes` now known to be held. The lease
    /// never shrinks: a merge only accumulates until it writes. The memory is
    /// already resident when this is called, so waiting for permits would not
    /// bound anything and could deadlock leases waiting on each other; the
    /// lease takes what is free and otherwise records the overrun.
    fn grow_to(&mut self, bytes: u64) {
        let needed = FinalizeBudget::units_of(bytes, self.total_units);
        if needed <= self.held_units {
            return;
        }
        let extra = needed - self.held_units;
        match self.budget_bytes.clone().try_acquire_many_owned(extra) {
            Ok(permit) => {
                self.permits.push(permit);
                self.held_units = needed;
            }
            Err(_) => {
                tracing::warn!(
                    held_bytes = bytes,
                    reserved_units = self.held_units,
                    "FTS finalize merge group decoded past its planned memory reservation"
                );
            }
        }
    }
}

/// The shared UUID FTS finalizer has been retired. This method returns an error
/// directing callers to the independent segment workflow.
#[deprecated(note = "Build and commit independent FTS segments")]
pub async fn merge_index_files(
    _storage: &Storage,
    _index_dir: &Path,
    _store: Arc<dyn IndexStore>,
    _progress: Arc<dyn IndexBuildProgress>,
) -> Result<()> {
    Err(Error::invalid_input(
        "FTS shared UUID builds are no longer supported. Build and commit independent segments."
            .to_string(),
    ))
}

/// The shared UUID FTS finalizer has been retired. This method returns an error
/// directing callers to the independent segment workflow.
#[deprecated(note = "Build and commit independent FTS segments")]
pub async fn merge_index_files_with_options(
    _storage: &Storage,
    _index_dir: &Path,
    _store: Arc<dyn IndexStore>,
    _options: FinalizeOptions,
    _progress: Arc<dyn IndexBuildProgress>,
) -> Result<Vec<IndexFile>> {
    Err(Error::invalid_input(
        "FTS shared UUID builds are no longer supported. Build and commit independent segments."
            .to_string(),
    ))
}

/// Identify leftover intermediate files under an older index directory.
pub fn is_staged_path(path: &str) -> bool {
    path.starts_with("staging/")
}

/// Pair every partition id with the sizes of its three files.
fn partition_file_sizes(
    partition_ids: &[u64],
    index_files: &[IndexFile],
) -> Result<Vec<StagedPartition>> {
    let sizes: HashMap<&str, u64> = index_files
        .iter()
        .map(|file| (file.path.as_str(), file.size_bytes))
        .collect();
    let mut ids = partition_ids.to_vec();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter()
        .map(|old_id| {
            let mut stored_bytes = 0u64;
            for suffix in PARTITION_FILE_SUFFIXES {
                let path = partition_file_path(old_id, suffix);
                let size = *sizes.get(path.as_str()).ok_or_else(|| {
                    Error::invalid_input_source(
                        format!("partition file {path} is missing from the index directory").into(),
                    )
                })?;
                stored_bytes += size;
            }
            Ok(StagedPartition {
                old_id,
                stored_bytes,
            })
        })
        .collect()
}

enum ConsolidationSource<'a> {
    Stored(&'a Arc<dyn IndexStore>),
    Incremental {
        store: &'a Arc<dyn IndexStore>,
        partitions: &'a BTreeSet<u64>,
    },
}

/// Decode the group's partitions, merge them, and write the result to
/// the final layout under the group's reserved ids. The decoded memory guard
/// is the build's own: a merge that would reach the worker limit is written
/// out first, so a group may produce more than one partition.
#[allow(clippy::too_many_arguments)]
async fn consolidate_group(
    store: Arc<dyn IndexStore>,
    group: ConsolidationGroup,
    budget: &FinalizeBudget,
    memory_limit_bytes: u64,
    token_set_format: TokenSetFormat,
    format_version: InvertedListFormatVersion,
    write_options: PartitionWriteOptions,
    file_progress: &mut FileProgress,
    source: ConsolidationSource<'_>,
) -> Result<(Vec<u64>, Vec<IndexFile>)> {
    let estimated_bytes = group
        .members
        .iter()
        .map(|member| estimated_merge_working_set_bytes(member.stored_bytes))
        .sum::<u64>();
    let mut lease = budget.reserve(estimated_bytes).await?;

    let mut reserved_ids = group.reserved_ids.clone();
    let mut written_ids = Vec::new();
    let mut files = Vec::new();
    let mut accumulated: Option<InnerBuilder> = None;
    let mut empty_coordinate_builder: Option<InnerBuilder> = None;
    let mut observed_decoded_per_stored_num = DECODED_PER_STORED_NUM;
    let max_observed_decoded_per_stored_num = 64 * DECODED_PER_STORED_DEN;
    for member in &group.members {
        let projected_decoded_bytes = member
            .stored_bytes
            .saturating_mul(observed_decoded_per_stored_num)
            / DECODED_PER_STORED_DEN;
        if let Some(previous) = accumulated.as_ref()
            && previous
                .memory_size()
                .saturating_add(projected_decoded_bytes)
                >= memory_limit_bytes
        {
            let mut previous = accumulated.take().expect("checked Some above");
            let id = reserved_ids.next().ok_or_else(|| {
                Error::internal("consolidation group ran out of reserved ids".to_owned())
            })?;
            previous.set_id(id);
            files.extend(
                previous
                    .write_with_options(store.as_ref(), write_options)
                    .await?,
            );
            written_ids.push(id);
        }
        let source_store = match &source {
            ConsolidationSource::Stored(source) => *source,
            ConsolidationSource::Incremental {
                store: source_store,
                partitions,
            } => {
                if partitions.contains(&member.old_id) {
                    *source_store
                } else {
                    &store
                }
            }
        };
        let partition = InvertedPartition::load(
            source_store.clone(),
            member.old_id,
            None,
            &LanceCache::no_cache(),
            token_set_format,
        )
        .await?;
        let builder = partition.into_builder_for_format(format_version).await?;
        let decoded_bytes = builder.memory_size();
        if member.stored_bytes > 0 && !builder.is_empty() {
            let actual_ratio_num = decoded_bytes
                .saturating_mul(DECODED_PER_STORED_DEN)
                .div_ceil(member.stored_bytes);
            observed_decoded_per_stored_num = observed_decoded_per_stored_num
                .max(actual_ratio_num)
                .min(max_observed_decoded_per_stored_num);
        }
        tracing::info!(
            partition = member.old_id,
            stored_bytes = member.stored_bytes,
            decoded_bytes,
            num_docs = builder.docs.len(),
            "FTS finalize decoded a partition for consolidation"
        );
        // A decoded member's files are consumed as surely as a copied one's.
        file_progress
            .advance(PARTITION_FILE_SUFFIXES.len() as u64)
            .await?;
        if builder.is_empty() {
            // Only a partition's document schema records list-element
            // granularity, so a group without documents must still write one.
            if builder.docs.coordinate_rank() > 0 && empty_coordinate_builder.is_none() {
                empty_coordinate_builder = Some(builder);
            }
            continue;
        }
        let held = accumulated
            .as_ref()
            .map(|accumulated| accumulated.memory_size())
            .unwrap_or(0)
            .saturating_add(decoded_bytes);
        lease.grow_to(held.saturating_mul(MERGE_WORKING_SET_NUM) / MERGE_WORKING_SET_DEN);
        accumulated = Some(match accumulated.take() {
            Some(mut previous) => {
                let would_exceed_memory = held >= memory_limit_bytes;
                let would_exceed_doc_ids =
                    previous.docs.len().saturating_add(builder.docs.len()) > u32::MAX as usize;
                if would_exceed_memory || would_exceed_doc_ids {
                    let id = reserved_ids.next().ok_or_else(|| {
                        Error::internal("consolidation group ran out of reserved ids".to_owned())
                    })?;
                    previous.set_id(id);
                    files.extend(
                        previous
                            .write_with_options(store.as_ref(), write_options)
                            .await?,
                    );
                    written_ids.push(id);
                    builder
                } else if write_options.sequential_writes {
                    previous.merge_from(builder)?;
                    previous
                } else {
                    spawn_cpu(move || {
                        previous.merge_from(builder)?;
                        Result::Ok(previous)
                    })
                    .await?
                }
            }
            None => builder,
        });
        if let Some(current) = accumulated.as_ref()
            && current.memory_size() >= memory_limit_bytes
        {
            let mut current = accumulated.take().expect("checked Some above");
            let id = reserved_ids.next().ok_or_else(|| {
                Error::internal("consolidation group ran out of reserved ids".to_owned())
            })?;
            current.set_id(id);
            files.extend(
                current
                    .write_with_options(store.as_ref(), write_options)
                    .await?,
            );
            written_ids.push(id);
        }
    }
    if accumulated.is_none() && written_ids.is_empty() {
        accumulated = empty_coordinate_builder;
    }
    if let Some(mut builder) = accumulated {
        let id = reserved_ids.next().ok_or_else(|| {
            Error::internal("consolidation group ran out of reserved ids".to_owned())
        })?;
        builder.set_id(id);
        files.extend(
            builder
                .write_with_options(store.as_ref(), write_options)
                .await?,
        );
        written_ids.push(id);
    }
    Ok((written_ids, files))
}

/// Takes owned paths: an iterator built from borrowing closures would be
/// captured by this future and trip rustc's higher-ranked auto-trait check
/// in every caller.
async fn delete_index_files_best_effort(store: &Arc<dyn IndexStore>, paths: Vec<String>) {
    futures::stream::iter(paths.into_iter().map(|path| {
        let store = store.clone();
        async move {
            let _ = store.delete_index_file(&path).await;
        }
    }))
    .buffer_unordered(store.io_parallelism().max(1))
    .collect::<()>()
    .await;
}

/// Convert input stream into a stream of documents.
///
/// The input stream must be one of:
/// 1. Document in Utf8, LargeUtf8, or Utf8View format.
/// 2. Document in a List or LargeList of those string types.
/// 3. JSON document, as Lance JSONB or Arrow JSON text.
pub fn document_input(
    input: SendableRecordBatchStream,
    column: &str,
) -> Result<SendableRecordBatchStream> {
    let schema = input.schema();
    let field = schema.column_with_name(column).expect_ok()?.1;
    if JsonEncoding::of_field(field).is_some() {
        return Ok(Box::pin(JsonTextStream::try_new(
            input,
            column.to_string(),
        )?));
    }
    match field.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(input),
        DataType::List(field) | DataType::LargeList(field)
            if matches!(
                field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) =>
        {
            Ok(input)
        }
        _ => Err(Error::invalid_input_source(
            format!(
                "column {column} has type {}, expected Utf8, LargeUtf8, Utf8View, a list of these string types, or JSON",
                field.data_type()
            )
            .into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Index;
    use crate::metrics::NoOpMetricsCollector;
    use crate::progress::IndexBuildProgress;
    use crate::scalar::inverted::query::Operator;
    use crate::scalar::inverted::{DocumentGranularity, MemBM25Scorer, Scorer};
    use crate::scalar::{IndexFile, IndexReader, IndexWriter, ScalarIndex};
    use arrow_array::{RecordBatch, StringArray, UInt32Array, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream::{self, BoxStream};
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempDir;
    use lance_core::utils::tokio::{limit_compute_concurrency, with_compute_concurrency};
    use lance_derive::async_trait;
    use std::any::Any;
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::sync::Notify;

    fn make_doc_batch(doc: &str, row_id: u64) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let docs = Arc::new(StringArray::from(vec![Some(doc)]));
        let row_ids = Arc::new(UInt64Array::from(vec![row_id]));
        RecordBatch::try_new(schema, vec![docs, row_ids]).unwrap()
    }

    fn make_doc_batch_from_docs(docs: Vec<Option<&str>>) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let num_rows = docs.len();
        let docs = Arc::new(StringArray::from(docs));
        let row_ids = Arc::new(UInt64Array::from_iter_values(0..num_rows as u64));
        RecordBatch::try_new(schema, vec![docs, row_ids]).unwrap()
    }

    #[derive(Debug, Default, Clone)]
    struct CountingStore {
        write_count: Arc<AtomicUsize>,
        fault: Option<Arc<PipelineWriteFault>>,
    }

    impl CountingStore {
        fn new() -> Self {
            Self {
                write_count: Arc::new(AtomicUsize::new(0)),
                fault: None,
            }
        }

        fn write_count(&self) -> usize {
            self.write_count.load(Ordering::SeqCst)
        }
    }

    impl DeepSizeOf for CountingStore {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    #[derive(Debug, Clone)]
    struct NoRenameStore {
        inner: Arc<dyn IndexStore>,
        copy_count: Arc<AtomicUsize>,
    }

    impl NoRenameStore {
        fn new(inner: Arc<dyn IndexStore>) -> Self {
            Self {
                inner,
                copy_count: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn unwrap_dest_store(dest_store: &dyn IndexStore) -> &dyn IndexStore {
            dest_store
                .as_any()
                .downcast_ref::<Self>()
                .map(|store| store.inner.as_ref())
                .unwrap_or(dest_store)
        }
    }

    impl DeepSizeOf for NoRenameStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for NoRenameStore {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(self.clone())
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            self.inner.with_io_priority(io_priority)
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            self.inner.with_io_buffer_size(bytes)
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> Result<Box<dyn IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            self.inner.open_index_file(name).await
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.copy_count.fetch_add(1, Ordering::SeqCst);
            self.inner
                .copy_index_file(name, Self::unwrap_dest_store(dest_store))
                .await
        }

        async fn copy_index_file_to(
            &self,
            name: &str,
            new_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.copy_count.fetch_add(1, Ordering::SeqCst);
            self.inner
                .copy_index_file_to(name, new_name, Self::unwrap_dest_store(dest_store))
                .await
        }

        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            Err(Error::internal(format!(
                "merge_index_files should not rename partition file {name} to {new_name}"
            )))
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    #[derive(Debug)]
    struct FailMetadataStore {
        inner: Arc<dyn IndexStore>,
    }

    impl FailMetadataStore {
        fn new(inner: Arc<dyn IndexStore>) -> Self {
            Self { inner }
        }

        fn unwrap_dest_store(dest_store: &dyn IndexStore) -> &dyn IndexStore {
            dest_store
                .as_any()
                .downcast_ref::<Self>()
                .map(|store| store.inner.as_ref())
                .unwrap_or(dest_store)
        }
    }

    impl DeepSizeOf for FailMetadataStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for FailMetadataStore {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
            })
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            self.inner.with_io_priority(io_priority)
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            self.inner.with_io_buffer_size(bytes)
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> Result<Box<dyn IndexWriter>> {
            let writer = self.inner.new_index_file(name, schema).await?;
            if name == METADATA_FILE {
                Ok(Box::new(FailFinishWriter { inner: writer }))
            } else {
                Ok(writer)
            }
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            self.inner.open_index_file(name).await
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file(name, Self::unwrap_dest_store(dest_store))
                .await
        }

        async fn copy_index_file_to(
            &self,
            name: &str,
            new_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file_to(name, new_name, Self::unwrap_dest_store(dest_store))
                .await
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

    struct FailFinishWriter {
        inner: Box<dyn IndexWriter>,
    }

    #[async_trait]
    impl IndexWriter for FailFinishWriter {
        async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64> {
            self.inner.write_record_batch(batch).await
        }

        async fn add_global_buffer(&mut self, data: Bytes) -> Result<u32> {
            self.inner.add_global_buffer(data).await
        }

        async fn finish(&mut self) -> Result<IndexFile> {
            Err(Error::internal("injected metadata write failure"))
        }

        async fn finish_with_metadata(
            &mut self,
            _metadata: HashMap<String, String>,
        ) -> Result<IndexFile> {
            Err(Error::internal("injected metadata write failure"))
        }
    }

    #[derive(Debug)]
    struct CountingWriter {
        path: String,
        write_count: Arc<AtomicUsize>,
        fault: Option<Arc<PipelineWriteFault>>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum PipelineWriteFailure {
        Open,
        Batch,
        Finish,
        Pause,
        PauseAndFailSibling,
    }

    #[derive(Debug)]
    struct PipelineWriteFault {
        suffix: &'static str,
        failure: PipelineWriteFailure,
        started: Notify,
        sibling_failed: Notify,
        release: Notify,
        writers: AtomicUsize,
        metadata_opens: AtomicUsize,
        is_paused: AtomicBool,
        paused_path: std::sync::Mutex<Option<String>>,
    }

    impl PipelineWriteFault {
        fn new(suffix: &'static str, failure: PipelineWriteFailure) -> Self {
            Self {
                suffix,
                failure,
                started: Notify::new(),
                sibling_failed: Notify::new(),
                release: Notify::new(),
                writers: AtomicUsize::new(0),
                metadata_opens: AtomicUsize::new(0),
                is_paused: AtomicBool::new(false),
                paused_path: std::sync::Mutex::new(None),
            }
        }
    }

    impl Drop for CountingWriter {
        fn drop(&mut self) {
            if let Some(fault) = &self.fault {
                fault.writers.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    #[async_trait]
    impl IndexWriter for CountingWriter {
        async fn write_record_batch(&mut self, _batch: RecordBatch) -> Result<u64> {
            if let Some(fault) = &self.fault
                && self.path.ends_with(fault.suffix)
            {
                fault.started.notify_one();
                match fault.failure {
                    PipelineWriteFailure::Batch => {
                        return Err(Error::io("injected pipeline batch failure"));
                    }
                    PipelineWriteFailure::Pause | PipelineWriteFailure::PauseAndFailSibling
                        if !fault.is_paused.swap(true, Ordering::SeqCst) =>
                    {
                        *fault.paused_path.lock().unwrap() = Some(self.path.clone());
                        fault.release.notified().await;
                    }
                    _ => {}
                }
            }
            Ok(self.write_count.fetch_add(1, Ordering::SeqCst) as u64)
        }

        async fn add_global_buffer(&mut self, _data: Bytes) -> Result<u32> {
            // Mirror the real writer's 1-indexed return value.
            Ok(1)
        }

        async fn finish(&mut self) -> Result<IndexFile> {
            if self.fault.as_ref().is_some_and(|fault| {
                self.path.ends_with(fault.suffix) && fault.failure == PipelineWriteFailure::Finish
            }) {
                return Err(Error::io("injected pipeline finish failure"));
            }
            Ok(IndexFile {
                path: self.path.clone(),
                size_bytes: 0,
            })
        }

        async fn finish_with_metadata(
            &mut self,
            _metadata: HashMap<String, String>,
        ) -> Result<IndexFile> {
            self.finish().await
        }
    }

    #[async_trait]
    impl IndexStore for CountingStore {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(self.clone())
        }

        fn io_parallelism(&self) -> usize {
            1
        }

        fn with_io_priority(&self, _io_priority: u64) -> Arc<dyn IndexStore> {
            // No backing scheduler, so priority is meaningless here.
            self.clone_arc()
        }

        fn with_io_buffer_size(&self, _bytes: u64) -> Arc<dyn IndexStore> {
            // Write-only store: `open_index_file` is unsupported, so there is no read to bound.
            self.clone_arc()
        }

        async fn new_index_file(
            &self,
            name: &str,
            _schema: Arc<Schema>,
        ) -> Result<Box<dyn IndexWriter>> {
            if let Some(fault) = &self.fault {
                if name.ends_with(TOKENS_FILE)
                    && fault.failure == PipelineWriteFailure::PauseAndFailSibling
                {
                    fault.started.notified().await;
                    fault.sibling_failed.notify_one();
                    return Err(Error::io("injected sibling write failure"));
                }
                if name == METADATA_FILE {
                    fault.metadata_opens.fetch_add(1, Ordering::SeqCst);
                }
                if name.ends_with(fault.suffix) && fault.failure == PipelineWriteFailure::Open {
                    return Err(Error::io("injected pipeline open failure"));
                }
                fault.writers.fetch_add(1, Ordering::SeqCst);
            }
            Ok(Box::new(CountingWriter {
                path: name.to_string(),
                write_count: self.write_count.clone(),
                fault: self.fault.clone(),
            }))
        }

        async fn open_index_file(&self, _name: &str) -> Result<Arc<dyn IndexReader>> {
            Err(Error::not_supported(
                "CountingStore does not support reading",
            ))
        }

        async fn copy_index_file(
            &self,
            _name: &str,
            _dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            Err(Error::not_supported(
                "CountingStore does not support copying",
            ))
        }

        async fn rename_index_file(&self, _name: &str, _new_name: &str) -> Result<IndexFile> {
            Err(Error::not_supported(
                "CountingStore does not support renaming",
            ))
        }

        async fn delete_index_file(&self, _name: &str) -> Result<()> {
            Err(Error::not_supported(
                "CountingStore does not support deleting",
            ))
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn test_write_posting_lists_batches_multiple_rows() -> Result<()> {
        let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
        for doc_id in 0..3u64 {
            builder.docs.append(doc_id, 1);
        }

        for doc_id in 0..3u32 {
            let mut posting_list = PostingListBuilder::new(false);
            posting_list.add(doc_id, PositionRecorder::Count(1));
            builder.posting_lists.push(posting_list);
        }

        let store = CountingStore::new();
        let docs = Arc::new(std::mem::take(&mut builder.docs));
        let schema = inverted_list_schema_for_version_with_block_size(
            builder.with_position,
            builder.format_version,
            builder.block_size,
        );
        builder
            .write_posting_lists(&store, docs, &posting_file_path(0), schema)
            .await?;

        assert_eq!(store.write_count(), 1);
        Ok(())
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn test_shared_uuid_build_is_rejected_before_writing() {
        let store = CountingStore::new();
        let batch = make_doc_batch("searchable text", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let mut builder = InvertedIndexBuilder::new_with_fragment_mask(
            InvertedIndexParams::default(),
            Some(7 << 32),
        );
        let error = builder
            .update(Box::pin(stream), &store, None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("fragment_mask"), "{error}");
        assert_eq!(store.write_count(), 0);
    }

    #[tokio::test]
    async fn test_build_only_path_writes_partitions_as_is() -> Result<()> {
        let src_dir = TempDir::default();
        let dest_dir = TempDir::default();
        let src_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            src_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let dest_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dest_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let params = InvertedIndexParams::default();
        let tokenizer = params.build()?;
        let token_set_format = TokenSetFormat::default();
        let id_alloc = Arc::new(AtomicU64::new(0));

        let mut worker1 = IndexWorker::new(
            tokenizer.clone(),
            src_store.clone(),
            id_alloc.clone(),
            IndexWorkerConfig {
                with_position: params.with_position,
                format_version: InvertedListFormatVersion::V1,
                token_set_format,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: params.block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
            },
        )
        .await?;
        worker1
            .process_batch(make_doc_batch("hello world", 0))
            .await?;
        let output1 = worker1.finish().await?;
        let mut partitions = output1.partitions;
        if let Some(mut tail_partition) = output1.tail_partition {
            partitions.push(tail_partition.builder.id());
            tail_partition.builder.write(src_store.as_ref()).await?;
        }

        let mut worker2 = IndexWorker::new(
            tokenizer.clone(),
            src_store.clone(),
            id_alloc.clone(),
            IndexWorkerConfig {
                with_position: params.with_position,
                format_version: InvertedListFormatVersion::V1,
                token_set_format,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: params.block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(&params),
            },
        )
        .await?;
        worker2
            .process_batch(make_doc_batch("goodbye world", 1))
            .await?;
        let output2 = worker2.finish().await?;
        partitions.extend(output2.partitions);
        if let Some(mut tail_partition) = output2.tail_partition {
            partitions.push(tail_partition.builder.id());
            tail_partition.builder.write(src_store.as_ref()).await?;
        }
        partitions.sort_unstable();
        assert_eq!(partitions.len(), 2);
        assert_ne!(partitions[0], partitions[1]);

        let builder = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default(),
            Some(src_store.clone()),
            partitions.clone(),
            token_set_format,
            None,
            RoaringBitmap::new(),
        )
        .with_format_version(InvertedListFormatVersion::V1);
        builder
            .write(
                dest_store.as_ref(),
                Vec::new(),
                FinalizeOptions::copy_only(),
            )
            .await?;

        let metadata_reader = dest_store.open_index_file(METADATA_FILE).await?;
        let metadata = &metadata_reader.schema().metadata;
        let partitions_str = metadata
            .get("partitions")
            .expect("partitions missing from metadata");
        let written_partitions: Vec<u64> = serde_json::from_str(partitions_str).unwrap();
        assert_eq!(written_partitions, partitions);

        for id in &partitions {
            dest_store.open_index_file(&token_file_path(*id)).await?;
            dest_store.open_index_file(&posting_file_path(*id)).await?;
            dest_store.open_index_file(&doc_file_path(*id)).await?;
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_update_preserves_existing_posting_tail_codec() -> Result<()> {
        let src_dir = TempDir::default();
        let dest_dir = TempDir::default();
        let src_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            src_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let dest_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dest_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let posting_tail_codec = PostingTailCodec::Fixed32;
        let mut partition = InnerBuilder::new_with_posting_tail_codec(
            0,
            false,
            TokenSetFormat::default(),
            posting_tail_codec,
        );
        partition.tokens.get_or_add("hello");
        let mut posting_list =
            PostingListBuilder::new_with_posting_tail_codec(false, posting_tail_codec);
        posting_list.add(0, PositionRecorder::Count(1));
        partition.posting_lists.push(posting_list);
        partition.docs.append(100, 1);
        partition.write(src_store.as_ref()).await?;

        let metadata_writer = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default(),
            Some(src_store.clone()),
            vec![0],
            TokenSetFormat::default(),
            None,
            RoaringBitmap::new(),
        )
        .with_posting_tail_codec(posting_tail_codec);
        metadata_writer
            .write_metadata(src_store.as_ref(), &[0])
            .await?;

        let index = InvertedIndex::load(src_store, None, &LanceCache::no_cache()).await?;
        let derived_params = index.derive_index_params()?;
        let derived_params: InvertedIndexParams =
            serde_json::from_str(derived_params.params.as_deref().unwrap())?;
        assert_eq!(
            derived_params.format_version,
            Some(InvertedListFormatVersion::V1)
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let docs = Arc::new(StringArray::from(vec![Some("hello again")]));
        let row_ids = Arc::new(UInt64Array::from(vec![101u64]));
        let batch = RecordBatch::try_new(schema.clone(), vec![docs, row_ids])?;
        let stream = RecordBatchStreamAdapter::new(schema, stream::iter(vec![Ok(batch)]));
        index
            .update(Box::pin(stream), dest_store.as_ref(), None)
            .await?;

        let updated =
            InvertedIndex::load(dest_store.clone(), None, &LanceCache::no_cache()).await?;
        assert_eq!(updated.partitions.len(), 1);
        for partition in updated.partitions.iter() {
            assert_eq!(
                partition.inverted_list.posting_tail_codec(),
                posting_tail_codec
            );
        }

        let metadata = dest_store.open_index_file(METADATA_FILE).await?;
        assert_eq!(
            metadata.schema().metadata.get(POSTING_TAIL_CODEC_KEY),
            Some(&posting_tail_codec.as_str().to_owned())
        );

        Ok(())
    }

    #[test]
    fn test_with_posting_tail_codec_syncs_format_version() {
        let builder = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default(),
            None,
            Vec::new(),
            TokenSetFormat::default(),
            None,
            RoaringBitmap::new(),
        )
        .with_format_version(InvertedListFormatVersion::V2)
        .with_posting_tail_codec(PostingTailCodec::Fixed32);
        assert_eq!(builder.format_version, InvertedListFormatVersion::V1);
        assert_eq!(builder.posting_tail_codec, PostingTailCodec::Fixed32);

        let builder = builder.with_posting_tail_codec(PostingTailCodec::VarintDelta);
        assert_eq!(builder.format_version, InvertedListFormatVersion::V2);
        assert_eq!(builder.posting_tail_codec, PostingTailCodec::VarintDelta);
    }

    #[test]
    fn test_v3_128_reuses_v2_physical_layout() {
        for with_position in [false, true] {
            for with_impacts in [false, true] {
                let v2 = inverted_list_schema_for_version_with_block_size_and_impacts(
                    with_position,
                    InvertedListFormatVersion::V2,
                    LEGACY_BLOCK_SIZE,
                    with_impacts,
                );
                let v3 = inverted_list_schema_for_version_with_block_size_and_impacts(
                    with_position,
                    InvertedListFormatVersion::V3,
                    LEGACY_BLOCK_SIZE,
                    with_impacts,
                );

                assert_eq!(v2.fields(), v3.fields());
                let mut v2_metadata = v2.metadata.clone();
                let mut v3_metadata = v3.metadata.clone();
                assert_eq!(
                    v2_metadata.remove(FTS_FORMAT_VERSION_KEY).as_deref(),
                    Some("2")
                );
                assert_eq!(
                    v3_metadata.remove(FTS_FORMAT_VERSION_KEY).as_deref(),
                    Some("3")
                );
                assert_eq!(v2_metadata, v3_metadata);
            }
        }
    }

    #[tokio::test]
    async fn test_inverted_index_without_positions_tracks_frequency() -> Result<()> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let docs = Arc::new(StringArray::from(vec![Some("hello hello world")]));
        let row_ids = Arc::new(UInt64Array::from(vec![0u64]));
        let batch = RecordBatch::try_new(schema.clone(), vec![docs, row_ids])?;
        let stream = RecordBatchStreamAdapter::new(schema, stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let params =
            InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
                .with_position(false)
                .remove_stop_words(false)
                .stem(false)
                .max_token_length(None);

        let mut builder = InvertedIndexBuilder::new(params);
        builder.update(stream, store.as_ref(), None).await?;

        let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
        assert_eq!(index.partitions.len(), 1);
        let partition = &index.partitions[0];
        let token_id = partition.tokens.get("hello").unwrap();
        let posting = partition
            .inverted_list
            .posting_list(token_id, false, &NoOpMetricsCollector)
            .await?;

        let mut iter = posting.iter();
        let (doc_id, freq, positions) = iter.next().unwrap();
        assert_eq!(doc_id, 0);
        assert_eq!(freq, 2);
        assert!(positions.is_none());
        assert!(iter.next().is_none());

        Ok(())
    }

    #[rstest::rstest]
    #[case::single_worker(1)]
    #[case::multiple_workers(3)]
    #[tokio::test]
    async fn test_zero_token_string_documents_are_skipped_in_corpus_stats(
        #[case] workers: usize,
        #[values(false, true)] with_position: bool,
        #[values(128, 256)] block_size: usize,
    ) -> Result<()> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch = make_doc_batch_from_docs(vec![
            Some(""),
            Some("   "),
            Some("the"),
            Some("overlength"),
            None,
            Some("hello"),
        ]);
        let batches = (0..batch.num_rows())
            .map(|row| Ok(batch.slice(row, 1)))
            .collect::<Vec<_>>();
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(batches));
        let params =
            InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
                .with_position(with_position)
                .remove_stop_words(true)
                .stem(false)
                .max_token_length(Some(6))
                .block_size(block_size)?
                .num_workers(workers);

        let mut builder = InvertedIndexBuilder::new(params);
        builder
            .update(Box::pin(stream), store.as_ref(), None)
            .await?;

        let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
        let (total_tokens, num_docs, token_docs) = index
            .bm25_stats_for_terms(&["hello".to_string()], None)
            .await?;
        assert_eq!(total_tokens, 1);
        assert_eq!(num_docs, 1);
        assert_eq!(token_docs, vec![1]);

        let actual_scorer = MemBM25Scorer::new(
            total_tokens,
            num_docs,
            HashMap::from([("hello".to_string(), token_docs[0])]),
        );
        let expected_scorer = MemBM25Scorer::new(1, 1, HashMap::from([("hello".to_string(), 1)]));
        assert_eq!(
            actual_scorer.avg_doc_length(),
            expected_scorer.avg_doc_length()
        );
        assert_eq!(
            actual_scorer.query_weight("hello"),
            expected_scorer.query_weight("hello")
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_all_empty_string_documents_build_empty_index() -> Result<()> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch = make_doc_batch_from_docs(vec![Some(""), Some("   "), None]);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let params =
            InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
                .with_position(false)
                .remove_stop_words(false)
                .stem(false)
                .max_token_length(None)
                .num_workers(1);

        let mut builder = InvertedIndexBuilder::new(params);
        builder
            .update(Box::pin(stream), store.as_ref(), None)
            .await?;

        let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
        assert!(index.partitions.is_empty());
        let statistics = index.statistics()?;
        assert_eq!(statistics["num_tokens"], 0);
        assert_eq!(statistics["num_docs"], 0);

        Ok(())
    }

    #[tokio::test]
    async fn test_zero_token_coordinate_documents_are_preserved_in_corpus_stats() -> Result<()> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(doc_index_storage_column(0), DataType::UInt32, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![
                    None,
                    Some(""),
                    Some("   "),
                    Some("the"),
                    Some("overlength"),
                ])),
                Arc::new(UInt32Array::from(vec![0, 1, 2, 3, 4])),
                Arc::new(UInt64Array::from(vec![7, 7, 7, 7, 7])),
            ],
        )?;
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let params =
            InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
                .with_position(false)
                .remove_stop_words(true)
                .stem(false)
                .max_token_length(Some(6))
                .num_workers(1);

        let mut builder = InvertedIndexBuilder::new(params);
        builder
            .update(Box::pin(stream), store.as_ref(), None)
            .await?;

        let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
        let statistics = index.statistics()?;
        assert_eq!(statistics["num_tokens"], 0);
        assert_eq!(statistics["num_docs"], 5);

        Ok(())
    }

    #[tokio::test]
    async fn test_all_empty_string_documents_do_not_create_tail_partition() -> Result<()> {
        let tokenizer = InvertedIndexParams::default().build()?;
        let store = Arc::new(CountingStore::new());
        let id_alloc = Arc::new(AtomicU64::new(0));
        let mut worker = IndexWorker::new(
            tokenizer,
            store,
            id_alloc,
            IndexWorkerConfig {
                with_position: false,
                format_version: InvertedListFormatVersion::V1,
                token_set_format: TokenSetFormat::default(),
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(
                    &InvertedIndexParams::default(),
                ),
            },
        )
        .await?;

        worker
            .process_batch(make_doc_batch_from_docs(vec![Some(""), Some("   "), None]))
            .await?;
        let output = worker.finish().await?;

        assert!(output.partitions.is_empty());
        assert!(output.tail_partition.is_none());

        Ok(())
    }

    lance_testing::define_stage_event_progress!(RecordingProgress, IndexBuildProgress, Result<()>);

    #[derive(Debug, Default)]
    struct ComputeConcurrencyProgress {
        tokenized_batches: AtomicUsize,
    }

    #[async_trait]
    impl IndexBuildProgress for ComputeConcurrencyProgress {
        async fn stage_start(&self, _stage: &str, _total: Option<u64>, _unit: &str) -> Result<()> {
            Ok(())
        }

        async fn stage_progress(&self, stage: &str, _completed: u64) -> Result<()> {
            if stage == "tokenize_docs" {
                // This callback runs inside a JoinSet worker, not the caller's task.
                assert_eq!(limit_compute_concurrency(usize::MAX), 1);
                self.tokenized_batches.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }

        async fn stage_complete(&self, _stage: &str) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn test_builder_workers_inherit_compute_concurrency() -> Result<()> {
        let index_dir = TempDir::default();
        let store = LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        );
        let batch = make_doc_batch_from_docs(vec![Some("hello world"), None]);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter(vec![Ok(batch)]),
        ));
        let params = InvertedIndexParams::default().num_workers(8);
        let progress = Arc::new(ComputeConcurrencyProgress::default());
        let mut builder = InvertedIndexBuilder::new(params.clone()).with_progress(progress.clone());
        let default_workers = default_num_workers();
        with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
            assert_eq!(resolve_num_workers(&params), 1);
            assert_eq!(default_num_workers(), default_workers);
            builder.update(stream, &store, None).await
        })
        .await?;
        assert_eq!(progress.tokenized_batches.load(Ordering::Relaxed), 1);
        assert_eq!(limit_compute_concurrency(usize::MAX), usize::MAX);
        Ok(())
    }

    #[derive(Debug, Default)]
    struct FailingProgress;

    #[async_trait]
    impl IndexBuildProgress for FailingProgress {
        async fn stage_start(&self, _stage: &str, _total: Option<u64>, _unit: &str) -> Result<()> {
            Ok(())
        }

        async fn stage_progress(&self, _stage: &str, _completed: u64) -> Result<()> {
            Err(Error::io("injected progress failure"))
        }

        async fn stage_complete(&self, _stage: &str) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct LateCallbackDetectingProgress {
        calls: AtomicUsize,
        first_callback_started: Arc<Notify>,
        release_first_callback: Arc<Notify>,
        update_returned: Arc<AtomicBool>,
        callback_after_return: Arc<Notify>,
    }

    #[derive(Debug)]
    struct PanickingProgress {
        calls: AtomicUsize,
        wait_for_sibling: bool,
        sibling_started: Notify,
    }

    #[async_trait]
    impl IndexBuildProgress for PanickingProgress {
        async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
            Ok(())
        }

        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                if self.wait_for_sibling {
                    self.sibling_started.notified().await;
                }
                panic!("injected worker panic");
            }
            self.sibling_started.notify_one();
            futures::future::pending().await
        }

        async fn stage_complete(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl IndexBuildProgress for LateCallbackDetectingProgress {
        async fn stage_start(&self, _stage: &str, _total: Option<u64>, _unit: &str) -> Result<()> {
            Ok(())
        }

        async fn stage_progress(&self, _stage: &str, _completed: u64) -> Result<()> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if self.update_returned.load(Ordering::SeqCst) {
                self.callback_after_return.notify_one();
            }
            if call == 0 {
                self.first_callback_started.notify_one();
                self.release_first_callback.notified().await;
            }
            Ok(())
        }

        async fn stage_complete(&self, _stage: &str) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn test_builder_reports_progress_stages() -> Result<()> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch1 = make_doc_batch("hello world", 0);
        let batch2 = make_doc_batch("goodbye world", 1);
        let total_rows = 2u64;
        let stream = RecordBatchStreamAdapter::new(
            batch1.schema(),
            stream::iter(vec![Ok(batch1), Ok(batch2)]),
        );
        let stream = Box::pin(stream);

        let progress = Arc::new(RecordingProgress::default());
        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default())
            .with_progress(progress.clone());
        builder.update(stream, store.as_ref(), None).await?;

        let events = progress.recorded_events();
        let tags = events
            .iter()
            .map(|(kind, stage, _)| format!("{kind}:{stage}"))
            .collect::<Vec<_>>();
        let tokenize_progress = events
            .iter()
            .filter_map(|(kind, stage, completed)| {
                if kind == "progress" && stage == "tokenize_docs" {
                    Some(*completed)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();

        let tokenize_start = tags
            .iter()
            .position(|e| e == "start:tokenize_docs")
            .expect("missing tokenize_docs start");
        let tokenize_complete = tags
            .iter()
            .position(|e| e == "complete:tokenize_docs")
            .expect("missing tokenize_docs complete");
        let copy_start = tags
            .iter()
            .position(|e| e == "start:copy_partitions")
            .expect("missing copy_partitions start");
        let copy_complete = tags
            .iter()
            .position(|e| e == "complete:copy_partitions")
            .expect("missing copy_partitions complete");
        let metadata_start = tags
            .iter()
            .position(|e| e == "start:write_metadata")
            .expect("missing write_metadata start");
        let metadata_complete = tags
            .iter()
            .position(|e| e == "complete:write_metadata")
            .expect("missing write_metadata complete");

        assert!(tokenize_start < tokenize_complete);
        assert!(tokenize_complete < copy_start);
        assert!(copy_start < copy_complete);
        assert!(copy_complete < metadata_start);
        assert!(metadata_start < metadata_complete);

        assert!(
            tags.iter().any(|e| e == "progress:tokenize_docs"),
            "expected progress callback for tokenize_docs"
        );
        assert!(
            tokenize_progress.len() >= 2,
            "expected at least two progress callbacks for tokenize_docs, got {tokenize_progress:?}"
        );
        assert_eq!(
            tokenize_progress.iter().copied().max().unwrap_or_default(),
            total_rows,
            "expected tokenize_docs progress to reach all rows"
        );
        assert!(
            tags.iter().any(|e| e == "progress:copy_partitions"),
            "expected progress callback for copy_partitions"
        );
        assert!(
            tags.iter().any(|e| e == "progress:write_metadata"),
            "expected progress callback for write_metadata"
        );
        assert!(
            !tags.iter().any(|e| e == "start:merge_partitions"),
            "merge_partitions should not run in the build-only path"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_builder_default_path_skips_merge_stage() -> Result<()> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch = make_doc_batch("hello world", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let progress = Arc::new(RecordingProgress::default());
        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default())
            .with_progress(progress.clone());
        builder.update(stream, store.as_ref(), None).await?;

        let tags = progress
            .recorded_events()
            .iter()
            .map(|(kind, stage, _)| format!("{kind}:{stage}"))
            .collect::<Vec<_>>();

        assert!(
            tags.iter().any(|e| e == "start:copy_partitions"),
            "default path should copy finalized partitions"
        );
        assert!(
            !tags.iter().any(|e| e == "start:merge_partitions"),
            "default path should not run merge_partitions"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_worker_memory_limit_rejects_single_large_doc() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch = make_doc_batch("hello world", 42);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let mut builder =
            InvertedIndexBuilder::new(InvertedIndexParams::default().memory_limit_mb(0));
        let err = builder
            .update(stream, store.as_ref(), None)
            .await
            .expect_err("single doc should exceed zero worker memory limit");
        assert!(
            err.to_string().contains("row_id=42"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_worker_trims_position_temp_buffers() -> Result<()> {
        let tokenizer = InvertedIndexParams::default().with_position(true).build()?;
        let store = Arc::new(CountingStore::new());
        let id_alloc = Arc::new(AtomicU64::new(0));
        let mut worker = IndexWorker::new(
            tokenizer,
            store,
            id_alloc,
            IndexWorkerConfig {
                with_position: true,
                format_version: InvertedListFormatVersion::V1,
                token_set_format: TokenSetFormat::default(),
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(
                    &InvertedIndexParams::default(),
                ),
            },
        )
        .await?;

        let doc = (0..(MAX_RETAINED_TOKEN_IDS * 2))
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        worker.process_batch(make_doc_batch(&doc, 0)).await?;

        assert!(worker.token_ids.is_empty());
        assert!(worker.token_ids.capacity() <= MAX_RETAINED_TOKEN_IDS);
        assert!(worker.memory_size >= worker.temporary_memory_size());
        Ok(())
    }

    #[tokio::test]
    async fn test_worker_flush_keeps_position_temp_memory_bounded() -> Result<()> {
        let tokenizer = InvertedIndexParams::default().with_position(true).build()?;
        let store = Arc::new(CountingStore::new());
        let id_alloc = Arc::new(AtomicU64::new(0));
        let mut worker = IndexWorker::new(
            tokenizer,
            store,
            id_alloc,
            IndexWorkerConfig {
                with_position: true,
                format_version: InvertedListFormatVersion::V1,
                token_set_format: TokenSetFormat::default(),
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(
                    &InvertedIndexParams::default(),
                ),
            },
        )
        .await?;

        let doc = std::iter::repeat_n("common", 32_768)
            .collect::<Vec<_>>()
            .join(" ");
        let mut observed_post_flush_memory = Vec::new();
        for row_id in 0..8 {
            worker.process_batch(make_doc_batch(&doc, row_id)).await?;
            worker.flush().await?;
            observed_post_flush_memory.push(worker.memory_size);
        }

        let max_memory = *observed_post_flush_memory.iter().max().unwrap();
        let min_memory = *observed_post_flush_memory.iter().min().unwrap();
        assert!(
            max_memory <= min_memory.saturating_add(256 * 1024),
            "post-flush worker memory drifted upward: {observed_post_flush_memory:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_worker_flush_writes_partition_directly() -> Result<()> {
        let tokenizer = InvertedIndexParams::default().with_position(true).build()?;
        let store = Arc::new(CountingStore::new());
        let id_alloc = Arc::new(AtomicU64::new(0));
        let mut worker = IndexWorker::new(
            tokenizer,
            store.clone(),
            id_alloc,
            IndexWorkerConfig {
                with_position: true,
                format_version: InvertedListFormatVersion::V1,
                token_set_format: TokenSetFormat::default(),
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
                tokenizer_bounds: TokenizerExpansionBounds::from_params(
                    &InvertedIndexParams::default(),
                ),
            },
        )
        .await?;
        worker
            .process_batch(make_doc_batch("alpha beta gamma", 0))
            .await?;
        worker.flush().await?;
        assert!(store.write_count() > 0);
        Ok(())
    }

    #[test]
    fn test_worker_memory_limit_uses_default_when_unset() {
        let params = InvertedIndexParams::default();
        assert_eq!(
            FtsBuildMemoryInputs::capture(&params)
                .policy(8)
                .worker_memory_limit_bytes,
            *LANCE_FTS_PARTITION_SIZE << 20
        );
    }

    #[test]
    fn test_resolve_num_workers_uses_default_when_unset() {
        let expected = default_num_workers().clamp(1, get_num_compute_intensive_cpus().max(1));
        assert_eq!(
            resolve_num_workers(&InvertedIndexParams::default()),
            expected
        );
    }

    #[test]
    fn test_resolve_num_workers_clamps_requested_value() {
        let max_workers = get_num_compute_intensive_cpus().max(1);
        assert_eq!(
            resolve_num_workers(&InvertedIndexParams::default().num_workers(0)),
            1
        );
        assert_eq!(
            resolve_num_workers(&InvertedIndexParams::default().num_workers(max_workers + 10)),
            max_workers
        );
    }

    #[test]
    fn test_worker_memory_limit_splits_total_memory_limit() {
        let params = InvertedIndexParams::default().memory_limit_mb(4096);
        assert_eq!(
            FtsBuildMemoryInputs::capture(&params)
                .policy(16)
                .worker_memory_limit_bytes,
            256 << 20
        );
    }

    fn tail_with_docs(id: u64, num_docs: u64) -> TailPartition {
        let mut builder = InnerBuilder::new(id, false, TokenSetFormat::default());
        let token = builder.tokens.get_or_add(&format!("token{}", id));
        builder
            .posting_lists
            .resize_with(builder.tokens.len(), || PostingListBuilder::new(false));
        for row in 0..num_docs {
            let doc = builder.docs.append(row, 1);
            builder.posting_lists[token as usize].add(doc, PositionRecorder::Count(1));
        }
        TailPartition::new(builder, None)
    }

    #[rstest::rstest]
    #[case::posting_open(INVERT_LIST_FILE, PipelineWriteFailure::Open, false)]
    #[case::posting_batch(INVERT_LIST_FILE, PipelineWriteFailure::Batch, false)]
    #[case::posting_finish(INVERT_LIST_FILE, PipelineWriteFailure::Finish, false)]
    #[case::token_open(TOKENS_FILE, PipelineWriteFailure::Open, false)]
    #[case::token_batch(TOKENS_FILE, PipelineWriteFailure::Batch, false)]
    #[case::document_open(DOCS_FILE, PipelineWriteFailure::Open, false)]
    #[case::document_finish(DOCS_FILE, PipelineWriteFailure::Finish, false)]
    #[case::tail_posting_finish(INVERT_LIST_FILE, PipelineWriteFailure::Finish, true)]
    #[case::tail_document_finish(DOCS_FILE, PipelineWriteFailure::Finish, true)]
    #[tokio::test]
    async fn test_pipeline_write_failure_drains_workers(
        #[case] suffix: &'static str,
        #[case] failure: PipelineWriteFailure,
        #[case] tail_only: bool,
    ) -> Result<()> {
        let fault = Arc::new(PipelineWriteFault::new(suffix, failure));
        let store = CountingStore {
            fault: Some(fault.clone()),
            ..Default::default()
        };
        let batch = make_doc_batch_from_docs(vec![
            Some("alpha beta alpha");
            if tail_only { 4 } else { 128 }
        ]);
        let schema = batch.schema();
        // Full outputs fail while input never finishes; tail failures occur
        // only after every producer and merger has successfully joined.
        let batches: BoxStream<'static, datafusion_common::Result<RecordBatch>> = if tail_only {
            stream::iter([Ok(batch)]).boxed()
        } else {
            stream::repeat_with(move || Ok(batch.clone())).boxed()
        };
        let input = RecordBatchStreamAdapter::new(schema, batches);
        let params = consolidation_params().num_workers(2);
        let config = pipeline::Config::new(
            256 << 10,
            resolve_num_workers(&params),
            2,
            Some(16 << 10),
            Some(1 << 10),
            Some(1),
        )?;
        let mut builder =
            InvertedIndexBuilder::new(params).with_format_version(InvertedListFormatVersion::V3);
        let error = tokio::time::timeout(
            Duration::from_millis(500),
            builder.update_index_with_pipeline(
                document_input(Box::pin(input), "doc")?,
                &store,
                Some(config),
            ),
        )
        .await
        .expect("a failed merger must stop producers and dispatch")
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("injected pipeline"), "{error}");
        assert_eq!(fault.writers.load(Ordering::SeqCst), 0);
        assert_eq!(fault.metadata_opens.load(Ordering::SeqCst), 0);
        assert!(builder.new_partitions.is_empty());
        Ok(())
    }

    #[rstest::rstest]
    #[case::input_error(false, false)]
    #[case::caller_cancellation(true, false)]
    #[case::tail_cancellation(true, true)]
    #[tokio::test]
    async fn test_pipeline_shutdown_retains_inflight_write(
        #[case] cancel: bool,
        #[case] tail_only: bool,
    ) -> Result<()> {
        let fault = Arc::new(PipelineWriteFault::new(
            INVERT_LIST_FILE,
            PipelineWriteFailure::Pause,
        ));
        let store = CountingStore {
            fault: Some(fault.clone()),
            ..Default::default()
        };
        let batch = make_doc_batch_from_docs(vec![
            Some("alpha beta alpha");
            if tail_only { 4 } else { 1025 }
        ]);
        let schema = batch.schema();
        let input_fault = fault.clone();
        let input_failed = Arc::new(Notify::new());
        let input_failed_signal = input_failed.clone();
        let batches: BoxStream<'static, datafusion_common::Result<RecordBatch>> = if tail_only {
            stream::iter([Ok(batch)]).boxed()
        } else {
            stream::iter([Ok(batch)])
                .chain(stream::once(async move {
                    input_fault.started.notified().await;
                    if cancel {
                        futures::future::pending().await
                    } else {
                        input_failed_signal.notify_one();
                        Err(datafusion_common::DataFusionError::Execution(
                            "injected pipeline input failure".to_string(),
                        ))
                    }
                }))
                .boxed()
        };
        let input = RecordBatchStreamAdapter::new(schema, batches);
        let params = consolidation_params().num_workers(1);
        let config = pipeline::Config::new(128 << 10, 1, 1, None, Some(1 << 10), Some(1))?;
        let progress = Arc::new(RecordingProgress::default());
        let weak_progress = Arc::downgrade(&progress);
        let mut builder = InvertedIndexBuilder::new(params)
            .with_format_version(InvertedListFormatVersion::V3)
            .with_progress(progress.clone());
        let mut build = Box::pin(builder.update_index_with_pipeline(
            document_input(Box::pin(input), "doc")?,
            &store,
            Some(config),
        ));
        tokio::time::timeout(Duration::from_millis(500), async {
            while !fault.is_paused.load(Ordering::SeqCst) {
                tokio::select! {
                    result = &mut build => panic!("build returned before a write started: {result:?}"),
                    _ = tokio::task::yield_now() => {}
                }
            }
        })
        .await
        .expect("a flushed run must start a write");
        if !cancel {
            tokio::time::timeout(Duration::from_millis(500), input_failed.notified())
                .await
                .expect("source error must occur while the writer is paused");
            tokio::task::yield_now().await;
        }
        assert!(futures::poll!(&mut build).is_pending());
        if cancel {
            drop(build);
        } else {
            fault.release.notify_one();
            let error = tokio::time::timeout(Duration::from_millis(500), build)
                .await
                .expect("input error must drain the in-flight write")
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("injected pipeline input failure")
            );
            assert_eq!(fault.writers.load(Ordering::SeqCst), 0);
        }
        drop(builder);
        drop(progress);
        fault.release.notify_one();
        tokio::time::timeout(Duration::from_millis(500), async {
            while weak_progress.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled supervisor must release all worker/progress owners");
        assert_eq!(fault.writers.load(Ordering::SeqCst), 0);
        assert_eq!(fault.metadata_opens.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_failed_build_drains_sibling_write() -> Result<()> {
        let fault = Arc::new(PipelineWriteFault::new(
            INVERT_LIST_FILE,
            PipelineWriteFailure::PauseAndFailSibling,
        ));
        let store = CountingStore {
            fault: Some(fault.clone()),
            ..Default::default()
        };
        let batch = make_doc_batch_from_docs(vec![Some("alpha beta"), None]);
        let input = RecordBatchStreamAdapter::new(batch.schema(), stream::iter([Ok(batch)]));
        let mut builder = InvertedIndexBuilder::new(consolidation_params().num_workers(1))
            .with_format_version(InvertedListFormatVersion::V3);
        let mut build = Box::pin(builder.update_index_with_pipeline(
            document_input(Box::pin(input), "doc")?,
            &store,
            None,
        ));
        tokio::time::timeout(Duration::from_millis(500), async {
            tokio::select! {
                result = &mut build => panic!("build returned before the sibling write drained: {result:?}"),
                _ = fault.sibling_failed.notified() => {}
            }
        }).await.expect("a sibling write should fail while the posting write is paused");
        assert!(fault.is_paused.load(Ordering::SeqCst));
        assert!(futures::poll!(&mut build).is_pending());
        fault.release.notify_one();
        let error = tokio::time::timeout(Duration::from_millis(500), build)
            .await
            .expect("build should finish after its last write")
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error.to_string().contains("injected sibling write failure"),
            "{error}"
        );
        assert_eq!(fault.writers.load(Ordering::SeqCst), 0);
        assert_eq!(fault.metadata_opens.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_cancelled_build_does_not_reuse_partition_paths() -> Result<()> {
        let fault = Arc::new(PipelineWriteFault::new(
            INVERT_LIST_FILE,
            PipelineWriteFailure::Pause,
        ));
        let store = CountingStore {
            fault: Some(fault.clone()),
            ..Default::default()
        };
        let batch = make_doc_batch_from_docs(vec![Some("alpha beta alpha"); 1025]);
        let input = RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([Ok(batch)]).chain(stream::pending()),
        );
        let progress = Arc::new(RecordingProgress::default());
        let weak_progress = Arc::downgrade(&progress);
        let mut builder = InvertedIndexBuilder::new(consolidation_params().num_workers(1))
            .with_format_version(InvertedListFormatVersion::V3)
            .with_progress(progress.clone());
        let config = pipeline::Config::new(128 << 10, 1, 1, None, Some(1 << 10), Some(1))?;
        let mut build = Box::pin(builder.update_index_with_pipeline(
            document_input(Box::pin(input), "doc")?,
            &store,
            Some(config),
        ));
        tokio::time::timeout(Duration::from_millis(500), async {
            while fault.paused_path.lock().unwrap().is_none() {
                tokio::select! {
                    result = &mut build => panic!("build returned before a write started: {result:?}"),
                    _ = tokio::task::yield_now() => {}
                }
            }
        }).await.expect("first build must reach a write");
        let paused_path = fault.paused_path.lock().unwrap().clone().unwrap();
        drop(build);

        // Retry immediately on the same builder and destination, including a
        // switch back to the ordinary build path while cancellation drains.
        let batch = make_doc_batch("gamma delta", 0);
        let input = RecordBatchStreamAdapter::new(batch.schema(), stream::iter([Ok(batch)]));
        let files = tokio::time::timeout(
            Duration::from_millis(500),
            builder.update_index_with_pipeline(
                document_input(Box::pin(input), "doc")?,
                &store,
                None,
            ),
        )
        .await
        .expect("retry must finish while the cancelled write is paused")?;
        drop(builder);
        drop(progress);
        fault.release.notify_one();
        tokio::time::timeout(Duration::from_millis(500), async {
            while weak_progress.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled build must finish cleanup");
        assert!(
            files.iter().all(|file| file.path != paused_path),
            "retry reused an in-flight cancelled write: {paused_path}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_worker_failure_stops_pending_input() -> Result<()> {
        let directory = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            directory.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let batch = make_doc_batch("alpha beta", 0);
        let input = RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([Ok(batch)]).chain(stream::pending()),
        );
        let params = consolidation_params().num_workers(2);
        let config =
            pipeline::Config::new(128 << 10, resolve_num_workers(&params), 1, None, None, None)?;
        let mut builder = InvertedIndexBuilder::new(params)
            .with_format_version(InvertedListFormatVersion::V3)
            .with_progress(Arc::new(FailingProgress));
        let error = tokio::time::timeout(
            Duration::from_millis(500),
            builder.update_index_with_pipeline(
                document_input(Box::pin(input), "doc")?,
                store.as_ref(),
                Some(config),
            ),
        )
        .await
        .expect("a failed worker must stop a pending source")
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("injected progress failure"));
        assert!(store.list_files_with_sizes().await?.is_empty());
        Ok(())
    }

    #[rstest::rstest]
    #[case::single(1, 1)]
    #[case::two(2, 2)]
    #[case::many(16, 2)]
    fn test_pipeline_target_survives_memory_admission(
        #[case] requested: usize,
        #[case] expected_admitted: usize,
    ) -> Result<()> {
        let config = pipeline::Config::new(2 << 30, 8, requested, None, Some(16 << 20), None)?;
        // The ordinary eight-worker build uses a 256 MiB trigger. Asking for
        // more mergers must not reduce that output target to smaller pieces.
        assert_eq!(config.output_target_bytes, 256 << 20);
        assert_eq!(config.requested_merge_workers, requested);
        assert_eq!(config.merge_workers, expected_admitted);
        assert_eq!(config.queue_runs, expected_admitted);
        assert!(
            (8 + config.merge_workers) as u64 * config.max_run_bytes
                + config.queue_memory_bytes
                + config.merge_workers as u64 * config.merge_memory_limit_bytes
                <= 2 << 30
        );
        let error =
            pipeline::Config::new(2 << 30, 8, requested, Some(1 << 30), None, None).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceed total budget"));
        Ok(())
    }

    #[test]
    fn test_pipeline_parallel_budget_includes_both_outputs() -> Result<()> {
        let config = pipeline::Config::new(16 << 30, 16, 2, None, Some(64 << 20), None)?;
        assert_eq!(config.output_target_bytes, 1 << 30);
        assert_eq!(config.merge_workers, 2);
        assert_eq!(config.queue_runs, 2);
        assert_eq!(config.merge_memory_limit_bytes, 3 << 30);
        assert!(
            18 * config.max_run_bytes
                + config.queue_memory_bytes
                + 2 * config.merge_memory_limit_bytes
                <= 16 << 30
        );

        let large_target =
            pipeline::Config::new(16 << 30, 16, 2, Some(2 << 30), Some(64 << 20), None)?;
        assert_eq!(large_target.output_target_bytes, 2 << 30);
        assert_eq!(large_target.merge_workers, 2);
        assert_eq!(large_target.queue_runs, 2);
        assert_eq!(large_target.merge_memory_limit_bytes, 6 << 30);
        assert!(
            18 * large_target.max_run_bytes
                + large_target.queue_memory_bytes
                + 2 * large_target.merge_memory_limit_bytes
                <= 16 << 30
        );
        Ok(())
    }

    #[test]
    fn test_pipeline_queue_reservation_stays_in_total_budget() -> Result<()> {
        let config =
            pipeline::Config::new(4 << 30, 4, 1, Some(256 << 20), Some(16 << 20), Some(3))?;
        assert_eq!(config.queue_runs, 3);
        assert_eq!(config.max_run_bytes, 64 << 20);
        assert_eq!(config.queue_memory_bytes, 192 << 20);
        assert!(
            5 * config.max_run_bytes + config.queue_memory_bytes + config.merge_memory_limit_bytes
                <= 4 << 30
        );
        let error = pipeline::Config::new(4 << 30, 4, 1, None, None, Some(0)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("queue counts must be positive"));
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_queue_count_is_independent_of_consumers() -> Result<()> {
        let first = tail_with_docs(0, 4).builder;
        let maximum = 2 * first.memory_size().div_ceil(1024) * 1024;
        let config = pipeline::Config {
            requested_merge_workers: 1,
            merge_workers: 1,
            output_target_bytes: maximum,
            total_memory_bytes: 16 * maximum,
            final_target_bytes: None,
            queue_runs: 3,
            queue_memory_bytes: 3 * maximum,
            run_memory_limit_bytes: maximum / 2,
            max_run_bytes: maximum,
            merge_memory_limit_bytes: 4 * maximum,
        };
        let (sender, receiver) = pipeline::RunSender::new(config);
        sender.send(first, None).await?;
        for id in 1..3 {
            sender.send(tail_with_docs(id, 4).builder, None).await?;
        }
        let pending = sender.send(tail_with_docs(3, 4).builder, None);
        tokio::pin!(pending);
        assert!(futures::poll!(&mut pending).is_pending());
        drop(receiver.recv().await.unwrap());
        tokio::time::timeout(Duration::from_secs(1), pending)
            .await
            .expect("receiving one run must release a queue slot")?;
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_backpressure_unblocks_when_consumer_closes() -> Result<()> {
        let first = tail_with_docs(0, 4).builder;
        let maximum = first.memory_size().div_ceil(1024) * 1024;
        let config = pipeline::Config {
            requested_merge_workers: 1,
            merge_workers: 1,
            output_target_bytes: maximum,
            total_memory_bytes: 16 * maximum,
            final_target_bytes: None,
            queue_runs: 1,
            queue_memory_bytes: maximum,
            run_memory_limit_bytes: maximum / 2,
            max_run_bytes: maximum,
            merge_memory_limit_bytes: 4 * maximum,
        };
        let (sender, receiver) = pipeline::RunSender::new(config);
        sender.send(first, None).await?;
        let pending = sender.send(tail_with_docs(1, 4).builder, None);
        tokio::pin!(pending);
        assert!(futures::poll!(&mut pending).is_pending());
        receiver.close();
        let error = tokio::time::timeout(Duration::from_secs(1), pending)
            .await
            .expect("closing the consumer must wake a producer waiting for byte credit")
            .unwrap_err();
        assert!(matches!(error, Error::PrerequisiteFailed { .. }));
        assert!(error.to_string().contains("consumer closed"));
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_rejects_a_run_larger_than_queue_reservation() -> Result<()> {
        let config = pipeline::Config::new(128 << 10, 2, 1, None, None, None)?;
        let (sender, _receiver) = pipeline::RunSender::new(config);
        let builder = tail_with_docs(0, 4096).builder;
        assert!(builder.memory_size() > config.max_run_bytes);
        let error = sender.send(builder, None).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("exceeds its"));
        Ok(())
    }

    #[rstest::rstest]
    #[case::mixed(false, 1, None, 1025)]
    #[case::all_null(true, 1, None, 1025)]
    #[case::parallel(false, 2, None, 1025)]
    #[case::buffered(false, 1, Some(3), 1025)]
    #[case::empty(false, 1, None, 0)]
    #[case::short_wide(false, 4, None, 7)]
    #[tokio::test]
    async fn test_pipeline_matches_complete_build_with_nulls(
        #[case] all_null: bool,
        #[case] mergers: usize,
        #[case] queue_runs: Option<usize>,
        #[case] docs_per_fragment: u32,
    ) -> Result<()> {
        let mut batches = Vec::new();
        let mut expected_rows = Vec::new();
        for fragment in 0..3 {
            let docs = (0..docs_per_fragment)
                .map(|row| match (all_null, row % 4) {
                    (true, _) | (_, 0) => None,
                    (_, 1) => Some(""),
                    (_, 2) => Some("alpha beta"),
                    _ => Some("alpha beta alpha"),
                })
                .collect::<Vec<_>>();
            let rows = (0..docs_per_fragment)
                .map(|row| {
                    u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                        fragment, row,
                    ))
                })
                .collect::<Vec<_>>();
            expected_rows.extend(rows.iter().zip(&docs).filter_map(|(&row, doc)| {
                doc.is_some_and(|doc| doc.contains("alpha")).then_some(row)
            }));
            batches.push(arrow_array::record_batch!(
                ("doc", Utf8, docs),
                (ROW_ADDR, UInt64, rows)
            )?);
        }
        let reference_dir = TempDir::default();
        let pipeline_dir = TempDir::default();
        let storage = Arc::new(Storage::local());
        let reference_store = Arc::new(LanceIndexStore::new(
            storage.clone(),
            reference_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let pipeline_store = Arc::new(LanceIndexStore::new(
            storage,
            pipeline_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = batches[0].schema();
        let reference_stream = RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::iter(batches.iter().cloned().map(Ok).collect::<Vec<_>>()),
        );
        let mut reference = InvertedIndexBuilder::new(consolidation_params().num_workers(1))
            .with_format_version(InvertedListFormatVersion::V3);
        reference
            .update(Box::pin(reference_stream), reference_store.as_ref(), None)
            .await?;
        let params = consolidation_params().num_workers(2);
        let config = pipeline::Config::new(
            2 << 20,
            resolve_num_workers(&params),
            mergers,
            Some((256 << 10) / mergers as u64),
            Some(8 << 10),
            queue_runs,
        )?;
        assert_eq!(config.merge_workers, mergers);
        let input =
            RecordBatchStreamAdapter::new(schema, stream::iter(batches.into_iter().map(Ok)));
        let mut builder =
            InvertedIndexBuilder::new(params).with_format_version(InvertedListFormatVersion::V3);
        let files = builder
            .update_index_with_pipeline(
                document_input(Box::pin(input), "doc")?,
                pipeline_store.as_ref(),
                Some(config),
            )
            .await?;
        builder
            .write(pipeline_store.as_ref(), files, FinalizeOptions::default())
            .await?;
        let reference = InvertedIndex::load(reference_store, None, &LanceCache::no_cache()).await?;
        let actual = InvertedIndex::load(pipeline_store, None, &LanceCache::no_cache()).await?;
        if all_null || docs_per_fragment == 0 {
            assert_eq!(actual.partition_count(), 0);
        } else {
            assert_eq!(
                actual.partition_count(),
                1,
                "all small merger tails fit together"
            );
        }
        for phrase in [false, true] {
            let tokens = if phrase {
                vec!["alpha", "beta"]
            } else {
                vec!["alpha"]
            };
            let operator = crate::scalar::inverted::query::Operator::And;
            let expected = consolidation_search(&reference, &tokens, operator, phrase).await;
            let found = consolidation_search(&actual, &tokens, operator, phrase).await;
            let mut found_rows = found.iter().map(|hit| hit.0).collect::<Vec<_>>();
            found_rows.sort_unstable();
            assert_eq!(found_rows, expected_rows);
            assert_eq!(found.len(), expected.len());
            for ((row, score), (expected_row, expected_score)) in found.iter().zip(&expected) {
                assert_eq!(row, expected_row);
                assert!((score - expected_score).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case::producer(InvertedListFormatVersion::V3, "injected progress failure")]
    #[case::unsupported_format(InvertedListFormatVersion::V2, "requires v3")]
    #[tokio::test]
    async fn test_pipeline_failure_does_not_publish_metadata(
        #[case] format: InvertedListFormatVersion,
        #[case] expected_error: &str,
    ) -> Result<()> {
        let directory = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            directory.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let batch = make_doc_batch("alpha beta", 0);
        let input = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let params = consolidation_params().num_workers(2);
        let config =
            pipeline::Config::new(128 << 10, resolve_num_workers(&params), 2, None, None, None)?;
        let mut builder = InvertedIndexBuilder::new(params)
            .with_format_version(format)
            .with_progress(Arc::new(FailingProgress));
        let error = tokio::time::timeout(
            Duration::from_secs(1),
            builder.update_index_with_pipeline(
                document_input(Box::pin(input), "doc")?,
                store.as_ref(),
                Some(config),
            ),
        )
        .await
        .expect("pipeline failure must not leave background tasks waiting")
        .unwrap_err();
        if format == InvertedListFormatVersion::V3 {
            assert!(matches!(error, Error::IO { .. }), "{error}");
        } else {
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        }
        assert!(error.to_string().contains(expected_error), "{error}");
        assert!(
            !store
                .list_files_with_sizes()
                .await?
                .iter()
                .any(|file| file.path == METADATA_FILE)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_merge_all_tail_partitions_combines_under_budget() -> Result<()> {
        let merged = merge_tail_partitions(
            vec![
                tail_with_docs(0, 4),
                tail_with_docs(1, 4),
                tail_with_docs(2, 4),
            ],
            u64::MAX,
        )
        .await?;
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].id(), 0);
        assert_eq!(merged[0].docs.len(), 12);
        Ok(())
    }

    #[tokio::test]
    async fn test_merge_all_tail_partitions_splits_on_memory_budget() -> Result<()> {
        let tails = vec![
            tail_with_docs(0, 64),
            tail_with_docs(1, 64),
            tail_with_docs(2, 64),
            tail_with_docs(3, 64),
        ];
        let single = tails[0].builder.memory_size();
        // A budget below two builders' footprint must keep them separate.
        let merged = merge_tail_partitions(tails, single + 1).await?;
        assert_eq!(merged.len(), 4);
        assert!(merged.iter().all(|builder| builder.docs.len() == 64));

        // A budget that fits two builders pairs them up, and a merged pair
        // stays within it.
        let tails = (0..4).map(|id| tail_with_docs(id, 64)).collect();
        let merged = merge_tail_partitions(tails, 2 * single + 1).await?;
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().all(|builder| builder.docs.len() == 128));
        assert!(
            merged
                .iter()
                .all(|builder| builder.memory_size() <= 2 * single)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_merge_all_tail_partitions_returns_none_for_empty_input() -> Result<()> {
        assert!(
            merge_tail_partitions(Vec::new(), u64::MAX)
                .await?
                .is_empty()
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_merge_all_tail_partitions_plans_from_merged_sizes() -> Result<()> {
        // Workers that saw the same tokens each hold their own per-token
        // state, which merging deduplicates, so the tails' summed sizes
        // overestimate the merged partition.
        let tail_with_shared_tokens = |id: u64| {
            let mut builder = InnerBuilder::new(id, false, TokenSetFormat::default());
            for token in 0..1000 {
                builder.tokens.get_or_add(&format!("shared{token}"));
            }
            builder
                .posting_lists
                .resize_with(builder.tokens.len(), || PostingListBuilder::new(false));
            let doc = builder.docs.append(id, 1000);
            for posting_list in &mut builder.posting_lists {
                posting_list.add(doc, PositionRecorder::Count(1));
            }
            TailPartition::new(builder, None)
        };
        let tails = (0..4).map(tail_with_shared_tokens).collect::<Vec<_>>();
        let single = tails[0].builder.memory_size();
        let memory_limit_bytes = single * 5 / 2;

        // Summed sizes only admit pairs, but a merged pair is barely larger
        // than one tail, so the pairs fit together.
        let merged = merge_tail_partitions(tails, memory_limit_bytes).await?;
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].docs.len(), 4);
        assert!(merged[0].memory_size() < memory_limit_bytes);
        Ok(())
    }

    /// Build an inverted index over `batches` with an explicit worker/memory
    /// layout and return it loaded, so tests can compare query behavior
    /// across partition shapes of the same corpus.
    async fn build_fuzzy_corpus_index(
        batches: Vec<RecordBatch>,
        num_workers: usize,
        memory_limit_mb: u64,
    ) -> Result<(TempDir, Arc<InvertedIndex>)> {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = batches[0].schema();
        let stream =
            RecordBatchStreamAdapter::new(schema, stream::iter(batches.into_iter().map(Ok)));
        let params =
            InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
                .with_position(false)
                .remove_stop_words(false)
                .stem(false)
                .max_token_length(None)
                .num_workers(num_workers)
                .memory_limit_mb(memory_limit_mb);
        let mut builder = InvertedIndexBuilder::new(params);
        builder
            .update(Box::pin(stream), store.as_ref(), None)
            .await?;
        let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
        // The caller keeps the TempDir alive for as long as it queries the
        // loaded index.
        Ok((index_dir, index))
    }

    /// Regression test for tail-partition splitting vs fuzzy queries
    /// (https://github.com/lance-format/lance/pull/7601#pullrequestreview):
    /// splitting the leftover tails into budget-sized partitions must not
    /// change fuzzy results while `max_expansions` is not the binding
    /// constraint. Every doc carries one member of two dense fuzzy families
    /// plus unique filler tokens, so a small worker memory budget forces
    /// flushes and a tail split, while a fuzzy query matches every doc.
    #[tokio::test]
    async fn test_tail_partition_split_preserves_fuzzy_results() -> Result<()> {
        use std::collections::HashMap;

        use crate::prefilter::NoFilter;
        use crate::scalar::inverted::document_tokenizer::DocType;
        use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};

        const NUM_DOCS: usize = 4000;
        const DOCS_PER_BATCH: usize = 20;
        let alpha_variants = ["alpha", "alphb", "alphc", "alphd", "alphe"];
        let beta_variants = ["beta", "betb", "betc", "betd", "bete"];

        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batches = (0..NUM_DOCS / DOCS_PER_BATCH)
            .map(|batch_idx| {
                let mut docs = Vec::with_capacity(DOCS_PER_BATCH);
                let mut row_ids = Vec::with_capacity(DOCS_PER_BATCH);
                for row in 0..DOCS_PER_BATCH {
                    let i = batch_idx * DOCS_PER_BATCH + row;
                    // 8 unique filler tokens per doc grow the vocabulary so
                    // the corpus comfortably exceeds the small worker budget.
                    docs.push(format!(
                        "{} {} f{i}a f{i}b f{i}c f{i}d f{i}e f{i}f f{i}g f{i}h",
                        alpha_variants[i % alpha_variants.len()],
                        beta_variants[i % beta_variants.len()],
                    ));
                    row_ids.push(i as u64);
                }
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(StringArray::from(docs)),
                        Arc::new(UInt64Array::from(row_ids)),
                    ],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();

        // Reference shape: everything in one partition.
        let (_ref_dir, ref_index) = build_fuzzy_corpus_index(batches.clone(), 1, 1024).await?;
        assert_eq!(
            ref_index.partitions.len(),
            1,
            "reference build should stay in a single partition"
        );

        // Tail-heavy shape: a 1MB budget across 2 workers forces flushes and
        // splits the leftover tails by the same budget.
        let (_split_dir, split_index) = build_fuzzy_corpus_index(batches, 2, 1).await?;
        assert!(
            split_index.partitions.len() > 1,
            "small worker budget should produce multiple partitions, got {}",
            split_index.partitions.len()
        );

        async fn fuzzy_search(
            index: &InvertedIndex,
            tokens: &[&str],
            operator: Operator,
        ) -> HashMap<u64, f32> {
            let tokens = Arc::new(Tokens::new(
                tokens.iter().map(|t| t.to_string()).collect(),
                DocType::Text,
            ));
            // max_expansions=50 is far above the 10 family variants, so the
            // per-partition vs global cap distinction cannot bind here.
            let params = Arc::new(
                FtsSearchParams::new()
                    .with_limit(Some(NUM_DOCS))
                    .with_fuzziness(Some(1))
                    .with_max_expansions(50),
            );
            let (row_ids, scores) = index
                .bm25_search(
                    tokens,
                    params,
                    operator,
                    Arc::new(NoFilter),
                    Arc::new(NoOpMetricsCollector),
                    None,
                )
                .await
                .unwrap();
            row_ids.into_iter().zip(scores).collect()
        }

        for (tokens, operator) in [
            (vec!["alphx"], Operator::Or),
            (vec!["alphx", "betx"], Operator::Or),
            (vec!["alphx", "betx"], Operator::And),
        ] {
            let reference = fuzzy_search(&ref_index, &tokens, operator).await;
            let split = fuzzy_search(&split_index, &tokens, operator).await;
            assert_eq!(
                reference.len(),
                NUM_DOCS,
                "every doc carries a family variant, {tokens:?} {operator:?} should match all"
            );
            assert_eq!(
                reference, split,
                "fuzzy {operator:?} results must not depend on the tail partition shape for {tokens:?}"
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_merge_tail_partition_group_combines_tail_builders() -> Result<()> {
        let mut first = InnerBuilder::new(0, false, TokenSetFormat::default());
        let hello = first.tokens.get_or_add("hello");
        first
            .posting_lists
            .resize_with(first.tokens.len(), || PostingListBuilder::new(false));
        let first_doc = first.docs.append(10, 1);
        first.posting_lists[hello as usize].add(first_doc, PositionRecorder::Count(1));

        let mut second = InnerBuilder::new(1, false, TokenSetFormat::default());
        let world = second.tokens.get_or_add("world");
        second
            .posting_lists
            .resize_with(second.tokens.len(), || PostingListBuilder::new(false));
        let second_doc = second.docs.append(20, 2);
        second.posting_lists[world as usize].add(second_doc, PositionRecorder::Count(2));

        let merged = merge_tail_partitions(
            vec![
                TailPartition::new(first, None),
                TailPartition::new(second, None),
            ],
            u64::MAX,
        )
        .await?;
        assert_eq!(merged.len(), 1);
        let merged = &merged[0];

        assert_eq!(merged.id(), 0);
        assert_eq!(merged.docs.len(), 2);
        assert_eq!(merged.tokens.len(), 2);
        assert_eq!(merged.posting_lists.len(), 2);
        assert_eq!(
            merged.posting_lists[merged.tokens.get("hello").unwrap() as usize].len(),
            1
        );
        assert_eq!(
            merged.posting_lists[merged.tokens.get("world").unwrap() as usize].len(),
            1
        );
        Ok(())
    }

    #[test]
    fn test_merge_from_after_remap_does_not_panic() {
        // `first` is the merge accumulator. Give it three tokens, then remap away the
        // middle one, mirroring filter_old_data dropping a token whose postings emptied.
        let mut first = InnerBuilder::new(0, false, TokenSetFormat::default());
        for token in ["a", "b", "c"] {
            first.tokens.get_or_add(token);
        }
        first
            .posting_lists
            .resize_with(first.tokens.len(), || PostingListBuilder::new(false));
        let first_doc = first.docs.append(10, 1);
        first.posting_lists[0].add(first_doc, PositionRecorder::Count(1)); // "a"
        first.posting_lists[2].add(first_doc, PositionRecorder::Count(1)); // "c"

        // Remove token "b" (id 1) and compact its (empty) posting list to match.
        first.tokens.remap(&[1]);
        first.posting_lists.remove(1);
        assert_eq!(first.tokens.len(), first.posting_lists.len());
        assert_eq!(first.tokens.get("c"), Some(1));

        // `second` contributes a brand-new token absent from `first`; its id must
        // follow the compacted ids rather than index past posting_lists.
        let mut second = InnerBuilder::new(1, false, TokenSetFormat::default());
        let zeta = second.tokens.get_or_add("zeta");
        second
            .posting_lists
            .resize_with(second.tokens.len(), || PostingListBuilder::new(false));
        let second_doc = second.docs.append(20, 1);
        second.posting_lists[zeta as usize].add(second_doc, PositionRecorder::Count(1));

        first.merge_from(second).unwrap();

        assert_eq!(first.tokens.len(), 3);
        assert_eq!(first.posting_lists.len(), 3);
        let zeta_id = first.tokens.get("zeta").expect("zeta should be merged in");
        assert!((zeta_id as usize) < first.posting_lists.len());
    }

    // FST token file with a stale next_id (above the token count), as a pre-#7115 writer left.
    async fn write_stale_next_id_token_file(store: &dyn IndexStore, partition_id: u64) {
        let mut tokens = TokenSet::default();
        tokens.add("alpha".to_owned());
        tokens.add("gamma".to_owned());
        assert_eq!(tokens.len(), 2);
        tokens.next_id = 9;
        let batch = tokens.to_batch(TokenSetFormat::Fst).unwrap();
        let mut writer = store
            .new_index_file(&token_file_path(partition_id), batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();
    }

    // load_fst recomputes next_id from the token count rather than trusting the persisted value.
    #[tokio::test]
    async fn test_load_fst_recomputes_stale_next_id() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        write_stale_next_id_token_file(store.as_ref(), 0).await;
        let reader = store.open_index_file(&token_file_path(0)).await.unwrap();
        let tokens = TokenSet::load(reader, TokenSetFormat::Fst).await.unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens.next_id(), 2);
    }

    // A stale next_id loaded from disk must not leak an out-of-range token id into a merge.
    #[tokio::test]
    async fn test_merge_with_stale_next_id_token_file_does_not_panic() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        write_stale_next_id_token_file(store.as_ref(), 0).await;
        let reader = store.open_index_file(&token_file_path(0)).await.unwrap();
        let tokens = TokenSet::load(reader, TokenSetFormat::Fst).await.unwrap();

        let mut first = InnerBuilder::new(0, false, TokenSetFormat::Fst);
        first.set_tokens(tokens);
        first
            .posting_lists
            .resize_with(first.tokens.len(), || PostingListBuilder::new(false));
        let doc = first.docs.append(10, 1);
        first.posting_lists[0].add(doc, PositionRecorder::Count(1));
        first.posting_lists[1].add(doc, PositionRecorder::Count(1));

        let mut second = InnerBuilder::new(1, false, TokenSetFormat::Fst);
        let zeta = second.tokens.get_or_add("zeta");
        second
            .posting_lists
            .resize_with(second.tokens.len(), || PostingListBuilder::new(false));
        let second_doc = second.docs.append(20, 1);
        second.posting_lists[zeta as usize].add(second_doc, PositionRecorder::Count(1));

        first.merge_from(second).unwrap();
        assert_eq!(first.tokens.len(), 3);
        assert_eq!(first.posting_lists.len(), 3);
        let zeta_id = first.tokens.get("zeta").expect("zeta should be merged in");
        assert!((zeta_id as usize) < first.posting_lists.len());
    }

    #[tokio::test]
    async fn test_update_index_returns_worker_error_when_workers_exit_during_dispatch() {
        let num_batches = (*LANCE_FTS_NUM_SHARDS * 2 + 1) as u64;
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = make_doc_batch("hello world", 0).schema();
        let stream = RecordBatchStreamAdapter::new(
            schema,
            stream::iter((0..num_batches).map(|row_id| Ok(make_doc_batch("hello world", row_id)))),
        );
        let stream = Box::pin(stream);

        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default())
            .with_progress(Arc::new(FailingProgress));

        let result = tokio::time::timeout(
            Duration::from_secs(5),
            builder.update_index(stream, store.as_ref()),
        )
        .await
        .expect("update_index should not hang")
        .expect_err("worker failure should be returned");

        assert!(
            result.to_string().contains("injected progress failure"),
            "unexpected error: {result}"
        );
    }

    #[tokio::test]
    async fn test_update_index_joins_workers_before_returning_stream_error() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let first_callback_started = Arc::new(Notify::new());
        let release_first_callback = Arc::new(Notify::new());
        let update_returned = Arc::new(AtomicBool::new(false));
        let callback_after_return = Arc::new(Notify::new());
        let progress = Arc::new(LateCallbackDetectingProgress {
            calls: AtomicUsize::new(0),
            first_callback_started: first_callback_started.clone(),
            release_first_callback: release_first_callback.clone(),
            update_returned: update_returned.clone(),
            callback_after_return: callback_after_return.clone(),
        });

        let first_batch = make_doc_batch("hello world", 0);
        let second_batch = make_doc_batch("goodbye world", 1);
        let schema = first_batch.schema();
        let source = stream::iter(vec![Ok(first_batch), Ok(second_batch)]).chain(stream::once({
            let first_callback_started = first_callback_started.clone();
            async move {
                first_callback_started.notified().await;
                Err(datafusion_common::DataFusionError::Execution(
                    "injected stream failure".to_owned(),
                ))
            }
        }));
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, source));
        let params = InvertedIndexParams::default().num_workers(1);
        let mut builder = InvertedIndexBuilder::new(params).with_progress(progress);

        let result = tokio::time::timeout(
            Duration::from_secs(5),
            builder.update_index(stream, store.as_ref()),
        )
        .await
        .expect("update_index should not hang")
        .expect_err("stream failure should be returned");
        assert!(
            result.to_string().contains("injected stream failure"),
            "unexpected error: {result}"
        );

        update_returned.store(true, Ordering::SeqCst);
        release_first_callback.notify_one();
        assert!(
            tokio::time::timeout(Duration::from_millis(100), callback_after_return.notified())
                .await
                .is_err(),
            "detached worker invoked progress after update_index returned"
        );
    }

    // Backtrace formatting during the injected panic must not consume the deadlock timeout.
    #[tokio::test(start_paused = true)]
    async fn test_failed_build_stops_callbacks_after_worker_panic() -> Result<()> {
        let store = CountingStore::new();
        let batch = make_doc_batch("hello world", 0);
        let input = RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([Ok(batch.clone()), Ok(batch)]),
        );
        let params = consolidation_params().num_workers(2);
        let progress = Arc::new(PanickingProgress {
            calls: AtomicUsize::new(0),
            wait_for_sibling: resolve_num_workers(&params) > 1,
            sibling_started: Notify::new(),
        });
        let mut builder = InvertedIndexBuilder::new(params).with_progress(progress);
        let error = tokio::time::timeout(
            Duration::from_millis(500),
            builder.update_index_with_pipeline(
                document_input(Box::pin(input), "doc")?,
                &store,
                None,
            ),
        )
        .await
        .expect("a worker panic must stop pending progress callbacks")
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error.to_string().contains("injected worker panic"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_new_index_has_empty_deleted_fragments() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch = make_doc_batch("hello world", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
        builder.update(stream, store.as_ref(), None).await.unwrap();

        let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert!(
            index.deleted_fragments().is_empty(),
            "new index should have empty deleted fragments, got {:?}",
            index.deleted_fragments()
        );
    }

    #[tokio::test]
    async fn test_remap_preserves_deleted_fragments() {
        let src_dir = TempDir::default();
        let dest_dir = TempDir::default();
        let src_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            src_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let dest_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dest_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Build an initial index with some deleted fragments
        let batch = make_doc_batch("hello world", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let initial_deleted = RoaringBitmap::from_iter([5, 10, 42]);
        let mut builder = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default(),
            None,
            Vec::new(),
            TokenSetFormat::default(),
            None,
            initial_deleted.clone(),
        );
        builder
            .update(stream, src_store.as_ref(), None)
            .await
            .unwrap();

        // Load it back and confirm the invalidated fragments are set
        let index = InvertedIndex::load(src_store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(index.deleted_fragments(), &initial_deleted);

        // Remap the index via the ScalarIndex trait method
        use crate::scalar::ScalarIndex;
        let mapping = HashMap::from([(0u64, Some(50 << 32))]);
        index
            .remap(&RowAddrRemap::direct(mapping), dest_store.as_ref())
            .await
            .unwrap();

        // Reload from dest and verify deleted fragments are preserved
        let remapped_index = InvertedIndex::load(dest_store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(
            remapped_index.deleted_fragments(),
            &initial_deleted,
            "remap should preserve deleted fragments"
        );
    }

    #[tokio::test]
    async fn test_remap_copies_only_partitions_without_deletions() -> Result<()> {
        let objects = Arc::new(Storage::memory());
        let source = Arc::new(NoRenameStore::new(Arc::new(LanceIndexStore::new(
            objects.clone(),
            Path::from("source"),
            Arc::new(LanceCache::no_cache()),
        ))));
        let destination = Arc::new(LanceIndexStore::new(
            objects,
            Path::from("destination"),
            Arc::new(LanceCache::no_cache()),
        ));
        let params = InvertedIndexParams::default().block_size(256)?;
        let format = params.resolved_format_version();
        let block_size = params.posting_block_size();
        let partitions: &[(u64, &[(u64, &str)])] = &[
            (0, &[(10, "first"), (11, "second"), (12, "unchanged")]),
            (1, &[(20, "deleted"), (21, "survivor")]),
            (2, &[(30, "emptied")]),
        ];
        for &(id, rows) in partitions {
            let mut partition = InnerBuilder::new_with_format_version_and_block_size(
                id,
                false,
                TokenSetFormat::Fst,
                format,
                block_size,
            );
            for &(row, token) in rows {
                let doc_id = partition.docs.append(row, 1);
                partition.tokens.get_or_add(token);
                let mut posting = PostingListBuilder::new_with_block_size(false, block_size);
                posting.add(doc_id, PositionRecorder::Count(1));
                partition.posting_lists.push(posting);
            }
            partition.write(source.as_ref()).await?;
        }
        InvertedIndexBuilder::new(params)
            .write_metadata(source.as_ref(), &[0, 1, 2])
            .await?;
        let index = InvertedIndex::load(source.clone(), None, &LanceCache::no_cache()).await?;
        let mapping = RowAddrRemap::direct(
            [
                (10, Some(50)),
                (11, Some(40)),
                (20, None),
                (21, Some(41)),
                (30, None),
            ]
            .into(),
        );
        index.remap(&mapping, destination.as_ref()).await?;

        assert_eq!(
            source.copy_count.load(Ordering::SeqCst),
            2,
            "only the unchanged postings and tokens should be copied"
        );
        let remapped = InvertedIndex::load(destination, None, &LanceCache::no_cache()).await?;
        for (token, expected_row) in [
            ("first", Some(50)),
            ("second", Some(40)),
            ("unchanged", Some(12)),
            ("deleted", None),
            ("survivor", Some(41)),
            ("emptied", None),
        ] {
            let rows = consolidation_search(&remapped, &[token], Operator::Or, false)
                .await
                .into_iter()
                .map(|(row, _)| row)
                .collect::<Vec<_>>();
            assert_eq!(
                rows,
                expected_row.into_iter().collect::<Vec<_>>(),
                "{token}"
            );
        }
        Ok(())
    }

    /// Four positional partitions of 50 docs each, for remap tests.
    async fn write_remap_source() -> Result<(TempDir, Arc<LanceIndexStore>)> {
        let source_dir = TempDir::default();
        let source = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            source_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let params = InvertedIndexParams::default().with_position(true);
        let format = params.resolved_format_version();
        let block_size = params.posting_block_size();
        let partition_ids = [0, 1, 2, 3];
        for id in partition_ids {
            let mut partition = InnerBuilder::new_with_format_version_and_block_size(
                id,
                true,
                TokenSetFormat::Fst,
                format,
                block_size,
            );
            for token in 0..10 {
                partition.tokens.get_or_add(&format!("t{token}"));
                partition
                    .posting_lists
                    .push(PostingListBuilder::new_with_block_size(true, block_size));
            }
            for doc in 0..50u32 {
                let doc_id = partition.docs.append(id * 100 + doc as u64, 2);
                for (position, token) in [doc % 10, (doc * 7 + 1) % 10].into_iter().enumerate() {
                    partition.posting_lists[token as usize].add(
                        doc_id,
                        PositionRecorder::Position(SmallVec::from_slice(&[position as u32])),
                    );
                }
            }
            partition.write(source.as_ref()).await?;
        }
        InvertedIndexBuilder::new(params)
            .write_metadata(source.as_ref(), &partition_ids)
            .await?;
        Ok((source_dir, source))
    }

    #[tokio::test]
    async fn test_concurrent_remap_matches_sequential_remap() -> Result<()> {
        let (_source_dir, source) = write_remap_source().await?;
        let index = InvertedIndex::load(source, None, &LanceCache::no_cache()).await?;
        let mapping = RowAddrRemap::direct(
            (0..400u64)
                .map(|row| (row, (!row.is_multiple_of(5)).then_some(row + 1000)))
                .collect(),
        );

        let remap = |limit: Option<usize>| {
            let index = index.clone();
            let mapping = mapping.clone();
            async move {
                let dir = TempDir::default();
                let dest = LanceIndexStore::new(
                    Storage::local().into(),
                    dir.obj_path(),
                    Arc::new(LanceCache::no_cache()),
                );
                let remap = index.remap(&mapping, &dest);
                let created = match limit {
                    Some(limit) => {
                        with_compute_concurrency(NonZeroUsize::new(limit).unwrap(), remap).await
                    }
                    None => remap.await,
                }?;
                assert_eq!(
                    created.files.len(),
                    std::fs::read_dir(dir.std_path())?.count()
                );
                // Bytes differ even between two sequential remaps (schema metadata
                // is a hash map), so compare each file's schema and rows, in the
                // order the remap returned them.
                let mut files = Vec::new();
                for file in created.files {
                    let reader = dest.open_index_file(&file.path).await?;
                    let rows = reader.read_range(0..reader.num_rows(), None).await?;
                    files.push((file.path, reader.schema().clone(), rows));
                }
                let remapped =
                    InvertedIndex::load(Arc::new(dest), None, &LanceCache::no_cache()).await?;
                let mut hits = Vec::new();
                for (tokens, phrase) in [(&["t3"][..], false), (&["t1", "t8"][..], true)] {
                    hits.push(consolidation_search(&remapped, tokens, Operator::Or, phrase).await);
                }
                Result::Ok((files, hits))
            }
        };
        let (sequential_files, sequential_hits) = remap(Some(1)).await?;
        assert!(!sequential_hits[0].is_empty() && !sequential_hits[1].is_empty());
        for limit in [None, Some(4)] {
            let (files, hits) = remap(limit).await?;
            assert_eq!(files, sequential_files, "limit {limit:?}");
            assert_eq!(hits, sequential_hits, "limit {limit:?}");
        }
        Ok(())
    }

    /// A caller's compute limit caps the partitions rewritten at once without
    /// replacing the memory rules: a layout it cannot measure still remaps one
    /// at a time.
    #[tokio::test]
    async fn test_remap_concurrency_stays_within_the_callers_limit() -> Result<()> {
        let concurrency = |store: Arc<dyn IndexStore>, limit: usize| async move {
            let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
            let policy = builder.memory_policy();
            builder.partitions = vec![0, 1, 2, 3];
            with_compute_concurrency(
                NonZeroUsize::new(limit).unwrap(),
                builder.remap_concurrency(&store, &policy),
            )
            .await
        };
        let (_dir, source) = write_remap_source().await?;
        let expected = get_num_compute_intensive_cpus().min(2);
        assert_eq!(concurrency(source, 2).await, expected);
        let empty_dir = TempDir::default();
        let empty = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            empty_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        assert_eq!(concurrency(empty, 8).await, 1);
        Ok(())
    }

    #[test]
    fn test_remap_concurrency_fits_memory_budget() {
        assert_eq!(remap_concurrency(8, 1000, 100), 8);
        assert_eq!(remap_concurrency(8, 300, 100), 3);
        // A partition larger than the whole budget still runs, one at a time.
        assert_eq!(remap_concurrency(8, 50, 100), 1);
        assert_eq!(remap_concurrency(8, 1000, 0), 8);
    }

    #[tokio::test]
    async fn test_update_grows_deleted_fragments_from_old_data_filter() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Build an initial index with no deleted fragments
        let batch = make_doc_batch("hello world", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
        builder.update(stream, store.as_ref(), None).await.unwrap();

        // Load the index and update it with an old_data_filter that invalidates fragments
        let index = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert!(index.deleted_fragments().is_empty());

        let update_dir = TempDir::default();
        let update_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            update_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch2 = make_doc_batch("new document", 1 << 32 | 1);
        let stream2 =
            RecordBatchStreamAdapter::new(batch2.schema(), stream::iter(vec![Ok(batch2)]));
        let stream2 = Box::pin(stream2);

        let old_data_filter = Some(crate::scalar::OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([0]),
            to_remove: RoaringBitmap::from_iter([3, 7]),
        });

        // Use ScalarIndex::update trait method
        use crate::scalar::ScalarIndex;
        index
            .update(stream2, update_store.as_ref(), old_data_filter)
            .await
            .unwrap();

        let updated_index =
            InvertedIndex::load(update_store.clone(), None, &LanceCache::no_cache())
                .await
                .unwrap();
        assert_eq!(
            updated_index.deleted_fragments(),
            &RoaringBitmap::from_iter([3, 7]),
            "update should add deleted fragments from old_data_filter"
        );
    }

    #[tokio::test]
    async fn test_update_accumulates_deleted_fragments() {
        let dir1 = TempDir::default();
        let store1 = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir1.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Build initial index
        let batch = make_doc_batch("hello world", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
        builder.update(stream, store1.as_ref(), None).await.unwrap();

        // First update: delete fragments 3 and 7
        let index = InvertedIndex::load(store1.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();

        let dir2 = TempDir::default();
        let store2 = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir2.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch2 = make_doc_batch("second doc", 1 << 32 | 1);
        let stream2 =
            RecordBatchStreamAdapter::new(batch2.schema(), stream::iter(vec![Ok(batch2)]));
        let stream2 = Box::pin(stream2);

        use crate::scalar::ScalarIndex;
        index
            .update(
                stream2,
                store2.as_ref(),
                Some(crate::scalar::OldIndexDataFilter::Fragments {
                    to_keep: RoaringBitmap::from_iter([0]),
                    to_remove: RoaringBitmap::from_iter([3, 7]),
                }),
            )
            .await
            .unwrap();

        // Second update: invalidate additional fragments 12 and 15
        let index2 = InvertedIndex::load(store2.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(
            index2.deleted_fragments(),
            &RoaringBitmap::from_iter([3, 7])
        );

        let dir3 = TempDir::default();
        let store3 = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir3.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch3 = make_doc_batch("third doc", 2 << 32 | 2);
        let stream3 =
            RecordBatchStreamAdapter::new(batch3.schema(), stream::iter(vec![Ok(batch3)]));
        let stream3 = Box::pin(stream3);

        index2
            .update(
                stream3,
                store3.as_ref(),
                Some(crate::scalar::OldIndexDataFilter::Fragments {
                    to_keep: RoaringBitmap::from_iter([0, 1]),
                    to_remove: RoaringBitmap::from_iter([12, 15]),
                }),
            )
            .await
            .unwrap();

        let index3 = InvertedIndex::load(store3.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(
            index3.deleted_fragments(),
            &RoaringBitmap::from_iter([3, 7, 12, 15]),
            "deleted fragments should accumulate across updates"
        );
    }

    #[tokio::test]
    async fn test_update_with_rowid_filter_does_not_grow_deleted_fragments() {
        let index_dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch = make_doc_batch("hello world", 0);
        let stream = RecordBatchStreamAdapter::new(batch.schema(), stream::iter(vec![Ok(batch)]));
        let stream = Box::pin(stream);

        let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default());
        builder.update(stream, store.as_ref(), None).await.unwrap();

        let index = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();

        let update_dir = TempDir::default();
        let update_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            update_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));

        let batch2 = make_doc_batch("new doc", 1);
        let stream2 =
            RecordBatchStreamAdapter::new(batch2.schema(), stream::iter(vec![Ok(batch2)]));
        let stream2 = Box::pin(stream2);

        // Use RowIds filter instead of Fragments — should not affect deleted_fragments
        let mut valid_ids = lance_select::RowAddrTreeMap::new();
        valid_ids.insert(0);
        let old_data_filter = Some(crate::scalar::OldIndexDataFilter::RowIds(valid_ids));

        use crate::scalar::ScalarIndex;
        index
            .update(stream2, update_store.as_ref(), old_data_filter)
            .await
            .unwrap();

        let updated_index =
            InvertedIndex::load(update_store.clone(), None, &LanceCache::no_cache())
                .await
                .unwrap();
        assert!(
            updated_index.deleted_fragments().is_empty(),
            "RowIds filter should not add to deleted fragments"
        );
    }

    fn staged_for_plan(old_id: u64, stored_bytes: u64) -> StagedPartition {
        StagedPartition {
            old_id,
            stored_bytes,
        }
    }

    #[test]
    fn test_plan_finalize_retains_large_and_groups_small() {
        let partitions = vec![
            staged_for_plan(9, 1000),
            staged_for_plan(2, 10),
            staged_for_plan(5, 20),
            staged_for_plan(7, 30),
            staged_for_plan(3, 400),
        ];
        let plan = plan_finalize(partitions, 100, 200, 9).unwrap();
        assert_eq!(plan.retained, vec![3, 9]);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(
            plan.groups[0]
                .members
                .iter()
                .map(|member| member.old_id)
                .collect::<Vec<_>>(),
            vec![2, 5, 7]
        );
        assert_eq!(plan.groups[0].reserved_ids, 10..13);
    }

    #[test]
    fn test_plan_finalize_retains_lone_candidate() {
        // Both are candidates (estimated decoded 90 and 15), but together they
        // are estimated past the group limit, so each stays alone and is
        // copied instead of decoded.
        let plan = plan_finalize(
            vec![
                staged_for_plan(5, 60),
                staged_for_plan(2, 10),
                staged_for_plan(9, 1000),
            ],
            100,
            100,
            9,
        )
        .unwrap();
        assert!(plan.groups.is_empty());
        assert_eq!(plan.retained, vec![2, 5, 9]);
    }

    #[test]
    fn test_plan_finalize_without_candidates_preserves_ids() {
        let plan = plan_finalize(
            vec![
                staged_for_plan(5, 1),
                staged_for_plan(1, 1),
                staged_for_plan((17 << 32) | 2, 1),
            ],
            0,
            200,
            (17 << 32) | 2,
        )
        .unwrap();
        assert_eq!(plan.retained, vec![1, 5, (17 << 32) | 2]);
        assert!(plan.groups.is_empty());
    }

    #[test]
    fn test_plan_finalize_groups_reserve_disjoint_id_ranges() {
        // Estimated decoded sizes 60, 60, 63, 63: two fit under 130, three do not.
        let plan = plan_finalize(
            vec![
                staged_for_plan(1, 40),
                staged_for_plan(2, 40),
                staged_for_plan(3, 42),
                staged_for_plan(4, 42),
                staged_for_plan(9, 1000),
            ],
            100,
            130,
            12, // Packed partitions may already occupy ids above the candidates.
        )
        .unwrap();
        assert_eq!(plan.retained, vec![9]);
        let ids = plan
            .groups
            .iter()
            .map(|group| {
                (
                    group
                        .members
                        .iter()
                        .map(|member| member.old_id)
                        .collect::<Vec<_>>(),
                    group.reserved_ids.clone(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(ids, vec![(vec![1, 2], 13..15), (vec![3, 4], 15..17)]);
    }

    #[rstest::rstest]
    #[case::fill_below_target(900, vec![100, 400], vec![vec![0, 1]])]
    #[case::five_into_two(600, vec![120; 5], vec![vec![0, 1, 2], vec![3, 4]])]
    fn test_consolidation_groups_to_target(
        #[case] target: u64,
        #[case] sizes: Vec<u64>,
        #[case] expected_groups: Vec<Vec<u64>>,
    ) {
        let (ceiling, group_max) = consolidation_limits(target, 4 * target);
        let mut partitions = sizes
            .into_iter()
            .enumerate()
            .map(|(id, size)| staged_for_plan(id as u64, size))
            .collect::<Vec<_>>();
        // An input at the target and one above it must remain unchanged.
        let at_target = target * 2 / 3;
        partitions.push(staged_for_plan(100, at_target));
        partitions.push(staged_for_plan(101, at_target + 1));
        let plan = plan_finalize(partitions, ceiling, group_max, 101).unwrap();
        assert_eq!(plan.retained, vec![100, 101]);
        let groups = plan
            .groups
            .iter()
            .map(|group| group.members.iter().map(|member| member.old_id).collect())
            .collect::<Vec<Vec<u64>>>();
        assert_eq!(groups, expected_groups);
    }

    /// A build with fewer workers than the working-set factor makes the
    /// finalize budget the tighter bound on a merge group.
    #[test]
    fn test_consolidation_limits_keep_groups_within_budget() {
        let limit = 1u64 << 30;
        let two = vec![staged_for_plan(1, 340 << 20), staged_for_plan(2, 340 << 20)];

        // memory_limit_mb = 1024 with one worker: the budget is the limit, so a
        // group may only be planned to a quarter of it and both are copied.
        let (ceiling, group_max) = consolidation_limits(limit, limit);
        assert_eq!(group_max, limit / 4);
        assert!((340u64 << 20) >= ceiling);
        let plan = plan_finalize(two.clone(), ceiling, group_max, 2).unwrap();
        assert!(plan.groups.is_empty());
        assert_eq!(plan.retained, vec![1, 2]);

        // An 8 GiB budget leaves the worker limit as the bound: one group.
        let (ceiling, group_max) = consolidation_limits(limit, 8 * limit);
        assert_eq!(group_max, limit);
        let plan = plan_finalize(two, ceiling, group_max, 2).unwrap();
        assert_eq!(plan.groups.len(), 1);
        assert!(plan.retained.is_empty());
        let reserved = plan.groups[0]
            .members
            .iter()
            .map(|member| estimated_merge_working_set_bytes(member.stored_bytes))
            .sum::<u64>();
        assert!(
            reserved <= 8 * limit,
            "the group's working set fits the budget"
        );
    }

    #[test]
    fn test_finalize_budget_bytes_ignores_worker_count() {
        let limit = 1u64 << 30;
        let few = FtsBuildMemoryInputs::capture(&InvertedIndexParams::default().num_workers(2));
        let many = FtsBuildMemoryInputs::capture(&InvertedIndexParams::default().num_workers(64));
        assert_eq!(
            few.finalize_budget_bytes(limit),
            many.finalize_budget_bytes(limit)
        );
        assert_eq!(
            few.finalize_budget_bytes(limit),
            limit * (MERGE_WORKING_SET_NUM / MERGE_WORKING_SET_DEN + 1)
        );
        let explicit =
            FtsBuildMemoryInputs::capture(&InvertedIndexParams::default().memory_limit_mb(3));
        assert_eq!(explicit.finalize_budget_bytes(limit), 3 << 20);
    }

    #[tokio::test]
    async fn test_finalize_budget_reservation_is_capped_and_grows() -> Result<()> {
        let budget = FinalizeBudget::new(4 << 20);
        let lease = budget.reserve(1 << 30).await?;
        assert_eq!(lease.held_units, 4);
        assert_eq!(budget.bytes.available_permits(), 0);
        drop(lease);

        let mut lease = budget.reserve(1 << 20).await?;
        lease.grow_to(3 << 20);
        assert_eq!(lease.held_units, 3);
        assert_eq!(budget.bytes.available_permits(), 1);
        lease.grow_to(2 << 20);
        assert_eq!(lease.held_units, 3, "a lease never shrinks");
        let other = budget.reserve(1 << 20).await?;
        assert_eq!(budget.bytes.available_permits(), 0);
        // Growing past what is free must not block: the bytes are already held.
        lease.grow_to(4 << 20);
        assert_eq!(lease.held_units, 3, "an overrun is recorded, not reserved");
        drop(other);
        drop(lease);
        assert_eq!(budget.bytes.available_permits(), 4);
        Ok(())
    }

    fn consolidation_params() -> InvertedIndexParams {
        InvertedIndexParams::new("whitespace".to_string(), lance_tokenizer::Language::English)
            .with_position(true)
            .remove_stop_words(false)
            .stem(false)
            .max_token_length(None)
    }

    /// Corpus with independent row-address ranges for each fragment.
    fn consolidation_corpus(fragments: u32, docs_per_fragment: usize) -> Vec<(u64, RecordBatch)> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        (0..fragments)
            .map(|fragment| {
                let fragment_mask = (fragment as u64) << 32;
                let docs = (0..docs_per_fragment)
                    .map(|row| {
                        format!(
                            "shared{} common text f{fragment}r{row} unique{}",
                            row % 3,
                            fragment as usize * docs_per_fragment + row
                        )
                    })
                    .collect::<Vec<_>>();
                let row_ids = (0..docs_per_fragment as u64)
                    .map(|row| fragment_mask | row)
                    .collect::<Vec<_>>();
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(StringArray::from(docs)),
                        Arc::new(UInt64Array::from(row_ids)),
                    ],
                )
                .unwrap();
                (fragment_mask, batch)
            })
            .collect()
    }

    async fn write_consolidation_corpus(
        store: &Arc<LanceIndexStore>,
        corpus: &[(u64, RecordBatch)],
    ) -> Result<()> {
        for (fragment_mask, batch) in corpus {
            let stream = RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch.clone())]),
            );
            let mut builder = InvertedIndexBuilder::new(consolidation_params());
            builder
                .partition_ids
                .store(*fragment_mask, Ordering::Relaxed);
            builder
                .update_index(Box::pin(stream), store.as_ref())
                .await?;
        }
        Ok(())
    }

    async fn consolidation_search(
        index: &InvertedIndex,
        tokens: &[&str],
        operator: crate::scalar::inverted::query::Operator,
        phrase: bool,
    ) -> Vec<(u64, f32)> {
        use crate::prefilter::NoFilter;
        use crate::scalar::inverted::document_tokenizer::DocType;
        use crate::scalar::inverted::query::{FtsSearchParams, Tokens};

        let tokens = Arc::new(Tokens::new(
            tokens.iter().map(|t| t.to_string()).collect(),
            DocType::Text,
        ));
        let params = FtsSearchParams::new().with_limit(Some(10_000));
        let params = if phrase {
            params.with_phrase_slop(Some(0))
        } else {
            params
        };
        let (row_ids, scores) = index
            .bm25_search(
                tokens,
                Arc::new(params),
                operator,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        // Ties and float scores: order by score, then row id, and compare
        // scores bit for bit; both layouts score from the same statistics.
        let mut hits = row_ids.into_iter().zip(scores).collect::<Vec<_>>();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        hits
    }

    #[tokio::test]
    async fn test_update_without_documents_keeps_list_element_granularity() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc", DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
            Field::new(doc_index_storage_column(0), DataType::UInt32, false),
        ]));
        let real = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["common text"])),
                Arc::new(UInt64Array::from(vec![7u64])),
                Arc::new(UInt32Array::from(vec![1u32])),
            ],
        )?;
        let empty = RecordBatch::new_empty(schema.clone());
        let params = consolidation_params()
            .num_workers(1)
            .document_granularity(DocumentGranularity::ListElement);
        let root = TempDir::default();
        let storage = Arc::new(Storage::local());
        let mut previous: Option<Arc<InvertedIndex>> = None;
        for (step, batch) in [empty.clone(), empty, real].into_iter().enumerate() {
            let store = Arc::new(LanceIndexStore::new(
                storage.clone(),
                root.obj_path().join(step.to_string()),
                Arc::new(LanceCache::no_cache()),
            ));
            let input = Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                stream::iter(vec![Ok(batch)]),
            ));
            if let Some(index) = &previous {
                index.update(input, store.as_ref(), None).await?;
            } else {
                InvertedIndexBuilder::new(params.clone())
                    .update(input, store.as_ref(), None)
                    .await?;
            }
            let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
            assert_eq!(index.partition_count(), 1, "after update {step}");
            assert_eq!(
                index.params().get_document_granularity(),
                DocumentGranularity::ListElement,
                "after update {step}"
            );
            previous = Some(index);
        }
        let index = previous.unwrap();
        assert_eq!(index.partitions[0].docs.len(), 1);
        Ok(())
    }

    #[rstest::rstest]
    #[case::v2_update(InvertedListFormatVersion::V2, false)]
    #[case::v3_update(InvertedListFormatVersion::V3, false)]
    #[case::v2_merge(InvertedListFormatVersion::V2, true)]
    #[case::v3_merge(InvertedListFormatVersion::V3, true)]
    #[tokio::test]
    async fn test_incremental_single_rows_consolidate_small_partitions(
        #[case] format_version: InvertedListFormatVersion,
        #[case] merge_segment: bool,
    ) -> Result<()> {
        let params = consolidation_params()
            .num_workers(1)
            .format_version(format_version);
        let root = TempDir::default();
        let storage = Arc::new(Storage::local());
        let mut previous: Option<Arc<InvertedIndex>> = None;
        let mut previous_store: Option<Arc<NoRenameStore>> = None;
        let mut batches = Vec::new();
        for step in 0..8u32 {
            let text = match step {
                2 => None,
                4 => Some(""),
                _ => Some("common text"),
            };
            let batch = arrow_array::record_batch!(
                ("doc", Utf8, [text]),
                (
                    "_rowaddr",
                    UInt64,
                    [u64::from(RowAddress::new_from_parts(step, 0))]
                )
            )?;
            batches.push(batch.clone());
            let store = Arc::new(NoRenameStore::new(Arc::new(LanceIndexStore::new(
                storage.clone(),
                root.obj_path().join(step.to_string()),
                Arc::new(LanceCache::no_cache()),
            ))));
            if step == 1 && !merge_segment {
                // Retry after partition outputs exist but metadata publication
                // fails. The source must remain usable, and the retry below
                // must return exactly the final live files.
                let failed_input = Box::pin(RecordBatchStreamAdapter::new(
                    batch.schema(),
                    stream::iter(vec![Ok(batch.clone())]),
                ));
                let source = previous.as_ref().unwrap();
                let error = source
                    .update(failed_input, &FailMetadataStore::new(store.clone()), None)
                    .await
                    .err()
                    .expect("metadata publication should fail");
                assert!(matches!(error, Error::Internal { .. }));
                assert!(
                    error
                        .to_string()
                        .contains("injected metadata write failure")
                );
                assert_eq!(
                    consolidation_search(source, &["common"], Operator::Or, false)
                        .await
                        .len(),
                    1,
                );
            }
            let input = Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch)]),
            ));
            let files = if let Some(index) = &previous {
                if merge_segment {
                    InvertedIndex::merge_segments(
                        std::slice::from_ref(index),
                        input,
                        store.as_ref(),
                        &[None],
                        noop_progress(),
                    )
                    .await?
                    .files
                } else {
                    index.update(input, store.as_ref(), None).await?.files
                }
            } else {
                InvertedIndexBuilder::new(params.clone())
                    .update(input, store.as_ref(), None)
                    .await?
            };
            let index = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache()).await?;
            if let Some(source) = &previous_store {
                assert_eq!(
                    source.copy_count.load(Ordering::SeqCst),
                    if text.is_none_or(str::is_empty) { 3 } else { 0 },
                    "copy the lone retained partition for an empty append; read merge inputs directly at step {step}",
                );
            }
            assert_eq!(index.partition_count(), 1, "after append {step}");
            let posting = store
                .open_index_file(&posting_file_path(index.partitions[0].id()))
                .await?;
            assert_eq!(
                posting.schema().metadata.get(FTS_FORMAT_VERSION_KEY),
                Some(&format_version.index_version().to_string())
            );

            let expected_ids = (0..=step)
                .filter(|row| ![2, 4].contains(row))
                .map(|row| u64::from(RowAddress::new_from_parts(row, 0)))
                .collect::<Vec<_>>();
            let actual =
                consolidation_search(&index, &["common", "text"], Operator::And, true).await;
            assert_eq!(
                actual.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                expected_ids
            );
            let mut listed = store.list_files_with_sizes().await?;
            let mut returned = files;
            listed.sort_by(|a, b| a.path.cmp(&b.path));
            returned.sort_by(|a, b| a.path.cmp(&b.path));
            assert_eq!(
                listed, returned,
                "return only live files after append {step}"
            );
            previous = Some(index);
            previous_store = Some(store);
        }
        let reference_store = Arc::new(LanceIndexStore::new(
            storage,
            root.obj_path().join("reference"),
            Arc::new(LanceCache::no_cache()),
        ));
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batches[0].schema(),
            stream::iter(batches.into_iter().map(Ok)),
        ));
        InvertedIndexBuilder::new(params)
            .update(input, reference_store.as_ref(), None)
            .await?;
        let reference = InvertedIndex::load(reference_store, None, &LanceCache::no_cache()).await?;
        assert_eq!(
            consolidation_search(previous.as_ref().unwrap(), &["common"], Operator::Or, false)
                .await,
            consolidation_search(&reference, &["common"], Operator::Or, false).await,
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_incremental_consolidation_preserves_large_partition_files() -> Result<()> {
        let params = consolidation_params().num_workers(1).memory_limit_mb(1);
        let source_dir = TempDir::default();
        let dest_dir = TempDir::default();
        let source = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            source_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let dest = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dest_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        // Distinct, poorly compressible terms make the first partition exceed
        // the candidate byte ceiling without a large row-count fixture.
        let text = (0..16384u64)
            .map(|i| format!("{:016x}", i.wrapping_mul(0x9e3779b97f4a7c15)))
            .collect::<Vec<_>>()
            .join(" ");
        let mut builder = InvertedIndexBuilder::new(params.clone().memory_limit_mb(4));
        let mut original_files = Vec::new();
        for batch in [
            make_doc_batch(&text, 0),
            make_doc_batch("common text", RowAddress::new_from_parts(1, 0).into()),
        ] {
            let input = Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::iter(vec![Ok(batch)]),
            ));
            original_files.extend(builder.update_index(input, source.as_ref()).await?);
        }
        assert_eq!(builder.new_partitions, vec![0, 1]);
        builder.write_metadata(source.as_ref(), &[0, 1]).await?;
        let sizes = partition_file_sizes(&[0, 1], &original_files)?;
        let (ceiling, _) = consolidation_limits(1 << 20, 1 << 20);
        assert!(sizes[0].stored_bytes >= ceiling);
        assert!(sizes[1].stored_bytes < ceiling);

        let index = InvertedIndex::load(source.clone(), None, &LanceCache::no_cache()).await?;
        let batch = make_doc_batch("common text", RowAddress::new_from_parts(2, 0).into());
        let input = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter(vec![Ok(batch)]),
        ));
        // Build limits are runtime inputs, not persisted index parameters. An
        // existing large partition can predate this smaller maintenance budget.
        InvertedIndexBuilder::from_existing_index(
            params,
            Some(source.clone()),
            vec![0, 1],
            TokenSetFormat::default(),
            None,
            RoaringBitmap::new(),
        )
        .with_format_version(builder.format_version)
        .update(input, dest.as_ref(), None)
        .await?;
        let updated = InvertedIndex::load(dest.clone(), None, &LanceCache::no_cache()).await?;
        assert_eq!(
            updated.partition_count(),
            2,
            "merge the two small partitions only"
        );
        assert_eq!(
            consolidation_search(&updated, &["common", "text"], Operator::And, true)
                .await
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec![
                u64::from(RowAddress::new_from_parts(1, 0)),
                u64::from(RowAddress::new_from_parts(2, 0)),
            ],
        );
        for suffix in PARTITION_FILE_SUFFIXES {
            let path = partition_file_path(0, suffix);
            assert_eq!(
                std::fs::read(source_dir.std_path().join(&path))?,
                std::fs::read(dest_dir.std_path().join(&path))?,
                "large partition must be copied byte for byte: {path}",
            );
        }
        assert_eq!(index.partition_count(), 2);
        assert_eq!(
            consolidation_search(&index, &["common"], Operator::Or, false)
                .await
                .len(),
            1,
            "the old index remains readable and unchanged",
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_consolidate_group_splits_on_decoded_memory_guard() -> Result<()> {
        let corpus = consolidation_corpus(3, 5);
        let index_dir = TempDir::default();
        let storage = Arc::new(Storage::local());
        let store = Arc::new(LanceIndexStore::new(
            storage.clone(),
            index_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        write_consolidation_corpus(&store, &corpus).await?;
        let index_files = store.list_files_with_sizes().await?;
        let store_dyn: Arc<dyn IndexStore> = store.clone();
        let partition_ids = corpus.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        let members = partition_file_sizes(&partition_ids, &index_files)?;
        assert_eq!(members.len(), 3);
        let group = ConsolidationGroup {
            members,
            reserved_ids: 10..13,
        };
        let budget = FinalizeBudget::new(1 << 30);

        // A one-byte limit makes every accumulated builder exceed the guard,
        // so each member is written on its own inside the reserved range.
        let mut file_progress = FileProgress {
            completed: 0,
            progress: noop_progress(),
        };
        let (ids, files) = consolidate_group(
            store_dyn.clone(),
            group,
            &budget,
            1,
            TokenSetFormat::default(),
            consolidation_params().resolved_format_version(),
            PartitionWriteOptions::default(),
            &mut file_progress,
            ConsolidationSource::Stored(&store_dyn),
        )
        .await?;
        assert_eq!(ids, vec![10, 11, 12]);
        assert_eq!(files.len(), 3 * PARTITION_FILE_SUFFIXES.len());
        for id in ids {
            for suffix in PARTITION_FILE_SUFFIXES {
                store
                    .open_index_file(&partition_file_path(id, suffix))
                    .await?;
            }
        }
        assert_eq!(
            budget.bytes.available_permits() as u64,
            (1u64 << 30) >> BUDGET_UNIT_SHIFT,
            "the group releases its whole reservation"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_remap_strict_memory_limit_rejects_irreducible_partition_before_docset_load()
    -> Result<()> {
        use crate::scalar::{IndexReader, IndexWriter};
        use std::ops::Range;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingDocReader {
            inner: Arc<dyn IndexReader>,
            reads: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl IndexReader for CountingDocReader {
            async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                self.inner.read_record_batch(n, batch_size).await
            }
            async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
                self.inner.read_global_buffer(index).await
            }
            async fn read_range(
                &self,
                range: Range<usize>,
                projection: Option<&[&str]>,
            ) -> Result<RecordBatch> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                self.inner.read_range(range, projection).await
            }
            async fn num_batches(&self, batch_size: u64) -> u32 {
                self.inner.num_batches(batch_size).await
            }
            fn num_rows(&self) -> usize {
                self.inner.num_rows()
            }
            fn schema(&self) -> &lance_core::datatypes::Schema {
                self.inner.schema()
            }
        }

        #[derive(Debug, Clone)]
        struct DocReadCountingStore {
            inner: Arc<dyn IndexStore>,
            doc_reads: Arc<AtomicUsize>,
        }

        impl DeepSizeOf for DocReadCountingStore {
            fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
                self.inner.deep_size_of_children(context)
            }
        }

        #[async_trait]
        impl IndexStore for DocReadCountingStore {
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
                self.inner.with_io_priority(io_priority)
            }
            fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
                self.inner.with_io_buffer_size(bytes)
            }
            async fn new_index_file(
                &self,
                name: &str,
                schema: Arc<arrow_schema::Schema>,
            ) -> Result<Box<dyn IndexWriter>> {
                self.inner.new_index_file(name, schema).await
            }
            async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
                let reader = self.inner.open_index_file(name).await?;
                if name.ends_with("docs.lance") {
                    Ok(Arc::new(CountingDocReader {
                        inner: reader,
                        reads: self.doc_reads.clone(),
                    }))
                } else {
                    Ok(reader)
                }
            }
            async fn copy_index_file(
                &self,
                name: &str,
                dest_store: &dyn IndexStore,
            ) -> Result<IndexFile> {
                self.inner.copy_index_file(name, dest_store).await
            }
            async fn copy_index_file_to(
                &self,
                src_name: &str,
                dest_name: &str,
                dest_store: &dyn IndexStore,
            ) -> Result<IndexFile> {
                self.inner
                    .copy_index_file_to(src_name, dest_name, dest_store)
                    .await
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

        // Build a single modern partition with 100_000 docs:
        // doc_resident_bytes (1.2 MiB) + removed_docs_bytes (400 KiB) = 1.6 MiB > 1 MiB.
        let src_store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from("src_strict"),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        let mut inner = InnerBuilder::new_with_format_version_and_block_size(
            0,
            false,
            TokenSetFormat::Fst,
            InvertedListFormatVersion::V2,
            128,
        );
        inner.tokens.get_or_add("alpha");
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        for d in 0..100_000u32 {
            inner.docs.append(d as u64, 1);
            if d < 16 {
                pb.add(d, PositionRecorder::Count(1));
            }
        }
        inner.posting_lists = vec![pb];
        inner.write(src_store.as_ref()).await?;

        let mut builder = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default()
                .format_version(InvertedListFormatVersion::V2)
                .memory_limit_mb(1),
            None,
            vec![0],
            TokenSetFormat::Fst,
            None,
            RoaringBitmap::new(),
        );
        let doc_reads = Arc::new(AtomicUsize::new(0));
        let counting_src = Arc::new(DocReadCountingStore {
            inner: src_store,
            doc_reads: doc_reads.clone(),
        });
        let dest_store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from("dest_strict"),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));

        let err = builder
            .remap_with(
                (&RowAddrRemap::direct(HashMap::new())).into(),
                counting_src,
                dest_store.as_ref(),
                &[],
            )
            .await
            .expect_err(
                "irreducible partition exceeding strict 1 MiB limit must return an index error",
            );
        assert!(matches!(err, Error::Index { .. }), "got {err:?}");
        assert!(!err.is_backpressure());
        assert_eq!(
            doc_reads.load(Ordering::SeqCst),
            0,
            "strict budget check must reject BEFORE loading DocSet"
        );
        Ok(())
    }
}
