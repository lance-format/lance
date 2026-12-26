// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{InvertedIndexParams, index::*};

mod memory;
#[cfg(test)]
mod memory_tests;
mod pipeline;
use crate::scalar::RowAddrTranslatorRef;
use crate::scalar::inverted::document_tokenizer::DocType;
use crate::scalar::inverted::json::JsonTextStream;
use crate::scalar::inverted::tokenizer::LEGACY_BLOCK_SIZE;
use crate::scalar::inverted::tokenizer::document_tokenizer::LanceTokenizer;
use crate::scalar::lance_format::{
    FtsDocumentColumns, LanceIndexStore, index_file_copy_memory_bound_bytes,
    index_file_copy_uses_native_local_copy, index_file_rewrite_may_expand_encoding,
    index_file_rewrite_upload_bound_bytes, index_file_write_unknown_covering_upload_bound_bytes,
    index_file_write_upload_bound_bytes, index_file_write_uses_local_writer,
    opened_index_file_version,
};
use crate::scalar::{CreatedIndex, IndexFile, IndexReader, IndexStore, OldIndexDataFilter};
use crate::vector::graph::OrderedFloat;
use crate::{pbold, progress::IndexBuildProgress, progress::noop_progress};
use arrow::array::AsArray;
use arrow::datatypes;
use arrow_array::{Array, BinaryArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_execution::SendableRecordBatchStream;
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
#[cfg(test)]
use memory::FtsBuildMemoryPolicy;
pub(super) use memory::constrained_posting_read_chunk_target_bytes;
use memory::{
    PartitionWriteOptions, bounded_write_store, resolve_build_memory_policy,
    resolve_finalize_budget_bytes, resolve_num_workers_with_cgroup,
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
// Default read chunk target for streaming FTS remap (16 MiB vs 128 MiB prewarm):
// saturates S3 Standard GET throughput in a single coalesced request for normal
// partitions without over-reserving 256 MiB of read-window permits per partition.
const REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES: usize = 16 << 20;

#[derive(Debug, Clone, Copy)]
struct StreamRemapKnobInputs {
    can_stream: bool,
    exclusive_mode: bool,
    max_concurrency: usize,
    posting_rows: usize,
    known_posting_file_bytes: Option<usize>,
    stored_bytes: u64,
    doc_load_peak_bytes: usize,
    doc_resident_bytes: usize,
    removed_docs_bytes: usize,
    removed_tokens_bytes: usize,
    writer_retained_bytes: usize,
    post_stream_phase_bytes: usize,
    covering_bytes: usize,
    scratch_overhead_bytes: usize,
    base_chunk_bytes: usize,
    base_posting_batch_bytes: usize,
    base_write_queue_size: usize,
    base_posting_batch_rows: usize,
    available_budget_bytes: usize,
    partition_pool_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StreamRemapKnobPlan {
    target_chunk_bytes: usize,
    posting_batch_bytes: usize,
    write_queue_size: usize,
    max_chunk_tokens: usize,
    posting_batch_rows: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    read_window_bytes: usize,
    output_pipeline_bytes: usize,
    needed_bytes: usize,
}

fn plan_stream_remap_knobs(inputs: &StreamRemapKnobInputs) -> StreamRemapKnobPlan {
    // `plan_posting_chunks` sizes chunks at ~8 B/entry (typically ~2.5-3.5x
    // compressed `invert.lance` size), so bound by 4x stored posting size to
    // keep normal partitions in 1 coalesced read while avoiding multi-hundred-MiB
    // reservations for tiny files.
    let mut target_chunk_bytes = inputs
        .known_posting_file_bytes
        .map_or(inputs.base_chunk_bytes, |sz| {
            inputs
                .base_chunk_bytes
                .min(sz.saturating_mul(4).max(64 << 10))
        })
        .max(32 << 10);
    let mut posting_batch_bytes = inputs.base_posting_batch_bytes.max(1);
    if let Some(sz) = inputs.known_posting_file_bytes {
        posting_batch_bytes = posting_batch_bytes
            .min(sz.saturating_mul(2).max(512 << 10))
            .max(1);
    }
    let mut write_queue_size = if !inputs.exclusive_mode && inputs.max_concurrency > 1 {
        inputs.base_write_queue_size.clamp(1, 2)
    } else {
        inputs.base_write_queue_size.max(1)
    };
    if let Some(sz) = inputs.known_posting_file_bytes
        && sz <= posting_batch_bytes
    {
        write_queue_size = 1;
    }
    let mut max_chunk_tokens = POSTING_READ_MAX_CHUNK_TOKENS.min(inputs.posting_rows.max(256));
    let mut posting_batch_rows = inputs
        .base_posting_batch_rows
        .max(1)
        .min(inputs.posting_rows.max(64));

    let compute = |chunk_b: usize,
                   batch_b: usize,
                   q_sz: usize,
                   chunk_tok: usize,
                   batch_r: usize|
     -> (usize, usize, usize) {
        let chunk_tokens = inputs.posting_rows.min(chunk_tok);
        let chunk_token_overhead =
            chunk_tokens.saturating_mul(posting_remap::STREAM_CHUNK_PER_TOKEN_OVERHEAD_BYTES);
        // Stage 1 (`plan_posting_chunks`) bounds decoded posting payload to
        // `<= chunk_b`, and Stage 2 bounds materialized position payload to
        // `<= chunk_b`, independent of on-disk compression (including Lance
        // V2.2 constant / RLE encodings).
        let read_window = chunk_b
            .saturating_mul(2)
            .saturating_add(chunk_token_overhead)
            .saturating_add(posting_remap::chunk_planner_window_bytes(
                inputs.posting_rows,
                chunk_tok,
            ));
        // Every normal emitted `RecordBatch` is preflight-flushed before
        // exceeding `batch_b` payload bytes or `batch_r` rows, independent of
        // source file encoding. Charge 2x for Arrow 59.3.3 Vec retained
        // capacity across all `q_sz + 2` live batches (active builder, queued
        // channel batches, and active writer batch).
        let max_batch_footprint = batch_b
            .saturating_add(batch_r.saturating_mul(64))
            .saturating_mul(2);
        let pipeline = max_batch_footprint.saturating_mul(q_sz.saturating_add(2));
        let needed = if inputs.can_stream {
            let posting_reader_validation_peak =
                PostingListReader::validation_roster_peak_bytes(inputs.posting_rows);
            let stream_phase = read_window
                .saturating_add(pipeline)
                .saturating_add(inputs.writer_retained_bytes)
                .saturating_add(posting_reader_validation_peak)
                .saturating_add(inputs.scratch_overhead_bytes);
            inputs.doc_load_peak_bytes.max(
                inputs
                    .doc_resident_bytes
                    .saturating_add(inputs.removed_docs_bytes)
                    .saturating_add(inputs.removed_tokens_bytes)
                    .saturating_add(stream_phase.max(inputs.post_stream_phase_bytes))
                    .saturating_add(inputs.covering_bytes),
            )
        } else {
            usize::try_from(estimated_merge_working_set_bytes(inputs.stored_bytes))
                .unwrap_or(usize::MAX)
                .max(inputs.doc_load_peak_bytes)
                .saturating_add(inputs.writer_retained_bytes)
        };
        (read_window, pipeline, needed)
    };

    let (mut read_window_bytes, mut output_pipeline_bytes, mut needed_bytes) = compute(
        target_chunk_bytes,
        posting_batch_bytes,
        write_queue_size,
        max_chunk_tokens,
        posting_batch_rows,
    );

    // For concurrent multi-partition remaps, fit each partition within its
    // whole-MiB semaphore fair share of `partition_pool_bytes` (matching
    // `total_permits = partition_pool_bytes >> 20` and `needed_bytes.div_ceil(1 << 20)`)
    // while keeping `posting_batch_bytes >= 2 MiB` (`half_batch_bytes >= 1 MiB`)
    // so frequent multi-occurrence terms stay on the parallel `NormalBatched`
    // path instead of serializing behind `oversized_gate`. Step read chunks
    // down by 25% per iteration (down to an S3-friendly 4 MiB floor) so
    // partitions close to the permit boundary do not needlessly halve to 4 MiB.
    if inputs.can_stream && !inputs.exclusive_mode && inputs.max_concurrency > 1 {
        let total_permits =
            (inputs.partition_pool_bytes >> 20).clamp(1, tokio::sync::Semaphore::MAX_PERMITS);
        let fair_permits = total_permits / inputs.max_concurrency.max(1);
        let fair_share = if fair_permits > 0 {
            fair_permits.saturating_mul(1 << 20)
        } else {
            inputs.partition_pool_bytes / inputs.max_concurrency.max(1)
        };
        if needed_bytes > fair_share {
            write_queue_size = 1;
            (read_window_bytes, output_pipeline_bytes, needed_bytes) = compute(
                target_chunk_bytes,
                posting_batch_bytes,
                write_queue_size,
                max_chunk_tokens,
                posting_batch_rows,
            );
            while needed_bytes > fair_share
                && (posting_batch_bytes > (2 << 20) || posting_batch_rows > 4_096)
            {
                if posting_batch_bytes > (2 << 20) {
                    posting_batch_bytes = (posting_batch_bytes / 2).max(2 << 20);
                }
                if posting_batch_rows > 4_096 {
                    posting_batch_rows = (posting_batch_rows / 2).max(4_096);
                }
                (read_window_bytes, output_pipeline_bytes, needed_bytes) = compute(
                    target_chunk_bytes,
                    posting_batch_bytes,
                    write_queue_size,
                    max_chunk_tokens,
                    posting_batch_rows,
                );
            }
            while needed_bytes > fair_share && target_chunk_bytes > (4 << 20) {
                target_chunk_bytes = target_chunk_bytes
                    .saturating_sub(target_chunk_bytes / 4)
                    .max(4 << 20);
                (read_window_bytes, output_pipeline_bytes, needed_bytes) = compute(
                    target_chunk_bytes,
                    posting_batch_bytes,
                    write_queue_size,
                    max_chunk_tokens,
                    posting_batch_rows,
                );
            }
        }
    }

    // Deterministically shrink streaming knobs against the active pool
    // (`available_budget_bytes` when exclusive, `partition_pool_bytes` when concurrent).
    // Halve chunk byte/token and output batch byte/row knobs together so
    // high-cardinality partitions shrink `max_chunk_tokens` without needlessly
    // crushing `target_chunk_bytes` to 32 KiB first.
    let target_budget = if inputs.exclusive_mode {
        inputs.available_budget_bytes
    } else {
        inputs.partition_pool_bytes
    };
    if inputs.can_stream && needed_bytes > target_budget {
        write_queue_size = 1;
        (read_window_bytes, output_pipeline_bytes, needed_bytes) = compute(
            target_chunk_bytes,
            posting_batch_bytes,
            write_queue_size,
            max_chunk_tokens,
            posting_batch_rows,
        );
        while needed_bytes > target_budget
            && (target_chunk_bytes > (32 << 10)
                || posting_batch_bytes > (64 << 10)
                || max_chunk_tokens > 256
                || posting_batch_rows > 64)
        {
            if target_chunk_bytes > (32 << 10) {
                target_chunk_bytes = (target_chunk_bytes / 2).max(32 << 10);
            }
            if posting_batch_bytes > (64 << 10) {
                posting_batch_bytes = (posting_batch_bytes / 2).max(64 << 10);
            }
            if max_chunk_tokens > 256 {
                max_chunk_tokens = (max_chunk_tokens / 2).max(256);
            }
            if posting_batch_rows > 64 {
                posting_batch_rows = (posting_batch_rows / 2).max(64);
            }
            (read_window_bytes, output_pipeline_bytes, needed_bytes) = compute(
                target_chunk_bytes,
                posting_batch_bytes,
                write_queue_size,
                max_chunk_tokens,
                posting_batch_rows,
            );
        }
    }

    StreamRemapKnobPlan {
        target_chunk_bytes,
        posting_batch_bytes,
        write_queue_size,
        max_chunk_tokens,
        posting_batch_rows,
        read_window_bytes,
        output_pipeline_bytes,
        needed_bytes,
    }
}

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

fn resolve_worker_memory_limit_bytes(params: &InvertedIndexParams, num_workers: usize) -> u64 {
    resolve_build_memory_policy(params, num_workers).worker_memory_limit_bytes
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
    merge_tail_partitions_with_parallelism(
        tails,
        memory_limit_bytes,
        get_num_compute_intensive_cpus().max(1),
    )
    .await
}

async fn merge_tail_partitions_with_parallelism(
    tails: Vec<TailPartition>,
    memory_limit_bytes: u64,
    max_parallelism: usize,
) -> Result<Vec<InnerBuilder>> {
    let max_parallelism = max_parallelism.max(1);
    let mut builders = tails
        .into_iter()
        .map(|tail| tail.builder)
        .collect::<Vec<_>>();
    loop {
        let groups =
            spawn_cpu(move || Result::Ok(group_tail_builders(builders, memory_limit_bytes)))
                .await?;
        let merges_any = groups.iter().any(|group| group.len() > 1);
        builders = futures::stream::iter(
            groups
                .into_iter()
                .map(|group| spawn_cpu(move || merge_tail_group(group))),
        )
        .buffered(max_parallelism)
        .try_collect()
        .await?;
        if !merges_any {
            return Ok(builders);
        }
    }
}

/// Split `builders` into consecutive groups whose summed memory sizes stay
/// under `memory_limit_bytes`.
fn group_tail_builders(
    builders: Vec<InnerBuilder>,
    memory_limit_bytes: u64,
) -> Vec<Vec<InnerBuilder>> {
    let mut groups: Vec<Vec<InnerBuilder>> = Vec::new();
    let mut group_memory_size = 0u64;
    let mut group_num_docs = 0usize;
    let mut empty_coordinate_builder: Option<InnerBuilder> = None;
    for builder in builders {
        if builder.is_empty() {
            if builder.docs.coordinate_rank() > 0 && empty_coordinate_builder.is_none() {
                empty_coordinate_builder = Some(builder);
            }
            continue;
        }
        let memory_size = builder.memory_size();
        let num_docs = builder.docs.len();
        match groups.last_mut() {
            Some(group)
                if group_memory_size.saturating_add(memory_size) < memory_limit_bytes
                    && group_num_docs.saturating_add(num_docs) <= u32::MAX as usize =>
            {
                group.push(builder);
                group_memory_size += memory_size;
                group_num_docs += num_docs;
            }
            _ => {
                groups.push(vec![builder]);
                group_memory_size = memory_size;
                group_num_docs = num_docs;
            }
        }
    }
    if groups.is_empty()
        && let Some(builder) = empty_coordinate_builder
    {
        groups.push(vec![builder]);
    }
    groups
}

fn merge_tail_group(group: Vec<InnerBuilder>) -> Result<InnerBuilder> {
    let mut builders = group.into_iter();
    let mut merged = builders
        .next()
        .ok_or_else(|| Error::internal("tail partition group is empty".to_owned()))?;
    for builder in builders {
        merged.merge_from(builder)?;
    }
    Ok(merged)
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
    /// The column documents' identities are written under, derived from the
    /// `index_version` the build will be committed at (see
    /// [`Self::at_index_version`]). Defaults to the row-address domain every
    /// fresh build is committed in, so only a build that will be labelled a
    /// pre-migration version has to say so.
    identity_column: &'static str,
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
            identity_column: ROW_ADDR,
        }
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

        let (mut files, packed_partitions) = self
            .merge_existing_segments(
                dest_store,
                sources,
                total_partitions,
                retained_segments_resident_bytes,
                peeked_second_resident_bytes,
            )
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
        self.write_with_packed_partitions(dest_store, files, finalize_options, &packed_partitions)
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
        let num_workers = resolve_num_workers(&self.params);
        let policy = resolve_build_memory_policy(&self.params, num_workers);
        let total_budget_bytes =
            finalize_budget_bytes(&self.params, policy.worker_memory_limit_bytes);
        let (_, group_max_decoded_bytes) =
            consolidation_limits(policy.worker_memory_limit_bytes, total_budget_bytes);
        let memory_limit_bytes = if let Some(cgroup_limit) = policy.constrained_cgroup_limit {
            if self.params.memory_limit_mb.is_none() {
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
                    let base_stream_budget_bytes = if self.params.memory_limit_mb == Some(0) {
                        1 << 20
                    } else {
                        finalize_budget_bytes(&self.params, policy.worker_memory_limit_bytes)
                    };
                    let stream_strict_limit = policy.constrained_cgroup_limit.is_some()
                        || self.params.memory_limit_mb.is_some()
                        || lance_core::memory::cgroup_memory_limit_bytes().is_some();
                    let stream_budget_bytes =
                        base_stream_budget_bytes.saturating_sub(other_live_resident_bytes as u64);
                    let (stream_dest_store, applied_stream_write_buffer) = {
                        let explicit = self.params.memory_limit_mb.map(|_| {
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
                                    let doc_upload = index_file_write_upload_bound_bytes(
                                        stream_dest_store.as_ref(),
                                        Some(base_doc_bytes.saturating_add(
                                            surviving_docs.saturating_mul(extra as u64),
                                        )),
                                    );
                                    let doc_writer_retained = applied_stream_write_buffer
                                        .and_then(|b| usize::try_from(b).ok())
                                        .unwrap_or_else(|| {
                                            full_schema.fields.len().saturating_mul(8 << 20)
                                        });
                                    let refresh_peak = copy_live_resident
                                        .saturating_add(refresh_batch_bytes)
                                        .saturating_add(doc_writer_retained)
                                        .saturating_add(doc_upload);
                                    if refresh_peak > budget_usize {
                                        return Err(Error::backpressure(format!(
                                            "FTS unchanged partition {old_id} covering refresh \
                                             requires {refresh_peak} bytes \
                                             (resident={copy_live_resident}, batch={refresh_batch_bytes}, \
                                             writer={doc_writer_retained}, upload={doc_upload}), \
                                             exceeding strict memory budget of {budget_usize} bytes"
                                        )));
                                    }
                                    continue;
                                }
                                let file_size = file_sizes.get(&src_path).copied().or_else(|| {
                                    (suffix == INVERT_LIST_FILE)
                                        .then(|| partition.inverted_list.reader.file_size_bytes())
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
                                        stream_dest_store.as_ref(),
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
        let worker_limit = resolve_worker_memory_limit_bytes(&self.params, num_workers);
        let total_budget = self
            .params
            .memory_limit_mb
            .map(|mib| mib.checked_mul(1 << 20))
            .unwrap_or_else(|| worker_limit.checked_mul(num_workers as u64))
            .ok_or_else(|| {
                Error::invalid_input("FTS total worker memory budget overflow".to_string())
            })?;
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
        let policy = resolve_build_memory_policy(&self.params, num_workers);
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
        let worker_memory_limit_bytes = policy.worker_memory_limit_bytes;
        let flush_semaphore = policy
            .write_options
            .sequential_writes
            .then(|| Arc::new(tokio::sync::Semaphore::new(1)));
        let worker_config = IndexWorkerConfig {
            with_position,
            format_version: self.format_version,
            token_set_format: self.token_set_format,
            worker_memory_limit_bytes,
            single_doc_memory_limit_bytes: policy.single_doc_memory_limit_bytes,
            write_options: policy.write_options,
            block_size: self.params.block_size,
            coordinate_rank: document_coordinate_rank(&stream.schema()),
            identity_column: self.identity_column,
        };
        let id_alloc = self.partition_id_allocator();
        let tokenized_count = Arc::new(AtomicU64::new(0));
        let (sender, receiver) = async_channel::bounded(num_workers);
        let dest_store = bounded_write_store(dest_store, &policy)?;
        let mut index_tasks = JoinSet::new();
        let stop = pipeline::Stop::default();
        for _ in 0..num_workers {
            let tokenizer = tokenizer.clone();
            let receiver: async_channel::Receiver<RecordBatch> = receiver.clone();
            let dest_store = dest_store.clone();
            let id_alloc = id_alloc.clone();
            let progress = self.progress.clone();
            let tokenized_count = tokenized_count.clone();
            let stop = stop.clone();
            let flush_semaphore = flush_semaphore.clone();
            index_tasks.spawn(capture_compute_concurrency(async move {
                let result = async {
                    let mut worker =
                        IndexWorker::new(tokenizer, dest_store, id_alloc, worker_config).await?;
                    worker.flush_semaphore = flush_semaphore;
                    loop {
                        let batch = tokio::select! {
                            biased;
                            _ = stop.cancelled() => return Ok(WorkerOutput::default()),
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
                    worker.finish().await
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
                worker_memory_limit_bytes,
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
                futures::stream::iter(merged_tail_partitions.into_iter().map(|mut builder| {
                    let dest_store = dest_store.clone();
                    async move {
                        let partition_id = builder.id();
                        let files = builder
                            .write_with_options(dest_store.as_ref(), write_options)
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

    /// Remap through an in-memory mapping (the legacy entry point).
    pub async fn remap(
        &mut self,
        mapping: &RowAddrRemap,
        src_store: Arc<dyn IndexStore>,
        dest_store: &dyn IndexStore,
    ) -> Result<Vec<IndexFile>> {
        self.remap_with(mapping.into(), src_store, dest_store, &[])
            .await
    }

    /// Remap through a translator whose payload may need reads, one
    /// partition's documents at a time.
    pub async fn remap_streaming(
        &mut self,
        mapping: &RowAddrTranslator,
        src_store: Arc<dyn IndexStore>,
        dest_store: &dyn IndexStore,
    ) -> Result<Vec<IndexFile>> {
        self.remap_with(mapping.as_ref(), src_store, dest_store, &[])
            .await
    }

    pub(crate) async fn remap_with(
        &mut self,
        mapping: RowAddrTranslatorRef<'_>,
        src_store: Arc<dyn IndexStore>,
        dest_store: &dyn IndexStore,
        covered: &[i32],
    ) -> Result<Vec<IndexFile>> {
        self.remap_with_existing_tokens(mapping, src_store, dest_store, covered, &HashMap::new(), 0)
            .await
    }

    pub(crate) async fn remap_with_existing_tokens(
        &mut self,
        mapping: RowAddrTranslatorRef<'_>,
        src_store: Arc<dyn IndexStore>,
        dest_store: &dyn IndexStore,
        covered: &[i32],
        existing_tokens: &HashMap<u64, Arc<TokenSet>>,
        existing_partition_overhead_bytes: usize,
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("FTS remap")?;
        self.validate_build()?;
        let can_copy = !src_store.is_same_storage_binding(dest_store);
        let policy = resolve_build_memory_policy(&self.params, resolve_num_workers(&self.params));
        let covering_read_bytes = if covered.is_empty() && document_columns(dest_store).is_none() {
            None
        } else {
            policy.covering_read_bytes
        };
        let raw_budget_bytes = if self.params.memory_limit_mb == Some(0) {
            1 << 20
        } else {
            usize::try_from(finalize_budget_bytes(
                &self.params,
                policy.worker_memory_limit_bytes,
            ))
            .unwrap_or(usize::MAX)
        };
        let (write_store, applied_write_buffer_bytes) = {
            let explicit_write_buffer = self.params.memory_limit_mb.map(|mb| {
                let limit = (mb << 20).max(1 << 20);
                (limit / 8).clamp(64 << 10, 8 << 20).min(limit)
            });
            let multi_partition_write_buffer = (self.partitions.len() > 1).then(|| {
                let per_part = (raw_budget_bytes / self.partitions.len().saturating_mul(8).max(1))
                    .clamp(256 << 10, 8 << 20);
                u64::try_from(per_part).unwrap_or(8 << 20)
            });
            let requested_write_buffer = [
                policy.write_buffer_bytes,
                explicit_write_buffer,
                multi_partition_write_buffer,
            ]
            .into_iter()
            .flatten()
            .min();
            let mut applied = None;
            let store = if let Some(bytes) = requested_write_buffer {
                match dest_store.with_write_buffer_size(bytes.max(1)) {
                    Ok(bounded) => {
                        applied = usize::try_from(bytes.max(1)).ok();
                        bounded
                    }
                    Err(Error::NotSupported { .. }) => dest_store.clone_arc(),
                    Err(err) => return Err(err),
                }
            } else {
                dest_store.clone_arc()
            };
            let store = if covering_read_bytes.is_some() {
                let mut cover_policy = policy;
                cover_policy.write_buffer_bytes = None;
                bounded_write_store(store.as_ref(), &cover_policy)?
            } else {
                store
            };
            (store, applied)
        };
        let write_store = write_store.as_ref();
        let (token_set_format, segment_format, segment_block_size) = (
            self.token_set_format,
            self.format_version,
            self.params.block_size,
        );

        let resident_open_bytes: usize = existing_tokens
            .values()
            .map(|tokens| tokens.deep_size_of())
            .sum::<usize>()
            .saturating_add(existing_partition_overhead_bytes);
        let budget_after_tokens = raw_budget_bytes.saturating_sub(resident_open_bytes);
        let max_by_budget = (budget_after_tokens / (4 * 64 * 1024)).max(1);
        let max_concurrency = if policy.write_options.sequential_writes || !can_copy {
            1
        } else {
            get_num_compute_intensive_cpus()
                .min(self.partitions.len())
                .min(max_by_budget)
                .max(1)
        };
        let pre_open_overhead_bytes = max_concurrency.saturating_mul(64 * 1024);
        let parallel_available_budget_bytes =
            budget_after_tokens.saturating_sub(pre_open_overhead_bytes);
        let exclusive_available_budget_bytes = budget_after_tokens.saturating_sub(64 * 1024);
        let initial_exclusive = max_concurrency <= 1 || !can_copy;
        let available_budget_bytes = if initial_exclusive {
            exclusive_available_budget_bytes
        } else {
            parallel_available_budget_bytes
        };
        let oversized_headroom_bytes = if self.partitions.len() > 1
            && !initial_exclusive
            && available_budget_bytes >= (4 << 20)
        {
            (available_budget_bytes / 4).min(64 << 20)
        } else {
            0
        };
        let partition_pool_bytes = available_budget_bytes
            .saturating_sub(oversized_headroom_bytes)
            .max(1);
        let total_permits =
            (partition_pool_bytes >> 20).clamp(1, tokio::sync::Semaphore::MAX_PERMITS);
        let budget_semaphore = Arc::new(tokio::sync::Semaphore::new(total_permits));
        let oversized_gate = Arc::new(tokio::sync::Mutex::new(()));
        let cancel_siblings = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let strict_memory_limit = policy.constrained_cgroup_limit.is_some()
            || self.params.memory_limit_mb.is_some()
            || lance_core::memory::cgroup_memory_limit_bytes().is_some();
        // Keep token and document writes strictly sequential under constrained
        // (< 2 GiB) cgroups or explicit `memory_limit_mb` budgets; under ample
        // memory, overlap them to save a full object-store PUT RTT per partition.
        let serialize_token_and_doc_writes =
            policy.constrained_cgroup_limit.is_some() || self.params.memory_limit_mb.is_some();

        // Only list partition file sizes when coordinating multiple partitions;
        // single-partition segments (e.g. 180-segment tables) run exclusively
        // and avoid an extra S3 ListObjectsV2 round-trip per segment.
        let file_sizes: HashMap<String, u64> = if self.partitions.len() > 1 {
            src_store
                .list_files_with_sizes()
                .await
                .map(|files| files.into_iter().map(|f| (f.path, f.size_bytes)).collect())
                .unwrap_or_default()
        } else {
            HashMap::new()
        };

        enum PartitionRemapResult {
            Done(Vec<IndexFile>),
            NeedsExclusiveRetry,
        }

        let run_partition = |part_id: u64, exclusive_mode: bool| {
            let available_budget_bytes = if exclusive_mode {
                exclusive_available_budget_bytes
            } else {
                parallel_available_budget_bytes
            };
            let src_store = src_store.clone();
            let budget_semaphore = budget_semaphore.clone();
            let oversized_gate = oversized_gate.clone();
            let cancel_siblings = cancel_siblings.clone();
            let existing_token_set = existing_tokens.get(&part_id).cloned();
            let known_tokens_file_bytes = file_sizes
                .get(&token_file_path(part_id))
                .copied()
                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
            let known_posting_file_bytes = file_sizes
                .get(&posting_file_path(part_id))
                .copied()
                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
            let known_doc_file_bytes = file_sizes
                .get(&doc_file_path(part_id))
                .copied()
                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
            let known_stored_bytes: Option<u64> = (!file_sizes.is_empty()).then(|| {
                PARTITION_FILE_SUFFIXES
                    .iter()
                    .map(|suffix| {
                        file_sizes
                            .get(&partition_file_path(part_id, suffix))
                            .copied()
                            .unwrap_or(0)
                    })
                    .sum::<u64>()
            });

            async move {
                if cancel_siblings.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(Error::internal(
                        "FTS remap cancelled after sibling partition error".to_owned(),
                    ));
                }
                let doc_src = doc_file_path(part_id);
                let posting_src = posting_file_path(part_id);
                let token_src = token_file_path(part_id);

                let (doc_reader, posting_reader_raw) = tokio::try_join!(
                    src_store.open_index_file(&doc_src),
                    src_store.open_index_file(&posting_src),
                )?;
                // Snapshot metadata tied to `doc_reader` immediately so later
                // fallback `InvertedPartition::load` or same-store destination
                // writes cannot overwrite or evict the live `Weak` entry.
                let doc_cached_meta = crate::scalar::lance_format::opened_index_file_metadata(
                    src_store.as_ref(),
                    &doc_src,
                );

                let doc_rows = doc_reader.num_rows();
                let doc_identity_column =
                    super::documents::docs_identity_column_of(doc_reader.as_ref())?;
                let coord_rank = super::stored_document_coordinates(doc_reader.schema()).len();
                let posting_rows = posting_reader_raw.num_rows();
                let is_modern_posting = posting_reader_raw.schema().field(POSTING_COL).is_some();
                let is_legacy_positions = posting_reader_raw.schema().field(POSITION_COL).is_some();
                let part_with_position = posting_reader_raw
                    .schema()
                    .field(COMPRESSED_POSITION_COL)
                    .is_some()
                    || is_legacy_positions;

                let src_format_version = if is_modern_posting {
                    Some(parse_format_version_from_metadata(
                        &posting_reader_raw.schema().metadata,
                    )?)
                } else {
                    None
                };
                let (part_format_version, part_block_size) = if is_modern_posting {
                    let src_tail = parse_posting_tail_codec(&posting_reader_raw.schema().metadata)?;
                    let src_block =
                        parse_posting_block_size(&posting_reader_raw.schema().metadata)?;
                    let fmt = if src_tail == segment_format.posting_tail_codec()
                        && src_block == segment_block_size
                    {
                        segment_format
                    } else {
                        src_format_version.expect("modern posting reader has format version")
                    };
                    (fmt, src_block)
                } else {
                    (segment_format, segment_block_size)
                };
                // Re-encoding postings across FTS format versions or Lance
                // physical file format versions (e.g. V2.2 constant-encoded
                // columns rewritten into V2.0) can expand destination files
                // beyond their compressed source sizes.
                let posting_file_may_expand = index_file_rewrite_may_expand_encoding(
                    src_store.as_ref(),
                    &posting_src,
                    Some(posting_reader_raw.as_ref()),
                    write_store,
                );
                let posting_format_may_expand = (part_with_position
                    && src_format_version != Some(part_format_version))
                    || posting_file_may_expand;
                let doc_format_may_expand = index_file_rewrite_may_expand_encoding(
                    src_store.as_ref(),
                    &doc_src,
                    Some(doc_reader.as_ref()),
                    write_store,
                );
                let token_format_may_expand = |token_reader: Option<&dyn IndexReader>| {
                    index_file_rewrite_may_expand_encoding(
                        src_store.as_ref(),
                        &token_src,
                        token_reader,
                        write_store,
                    ) || (opened_index_file_version(src_store.as_ref(), &token_src).is_none()
                        && posting_file_may_expand)
                };

                let can_stream = can_copy
                    && is_modern_posting
                    && !is_legacy_positions
                    && (!part_with_position || part_format_version.uses_shared_position_stream());

                let mut known_posting_file_bytes = known_posting_file_bytes;
                let mut known_tokens_file_bytes = known_tokens_file_bytes;
                let mut known_doc_file_bytes = known_doc_file_bytes;
                let mut preopened_token_reader: Option<Arc<dyn IndexReader>> = None;
                let mut stored_bytes = if !can_stream {
                    match known_stored_bytes {
                        Some(bytes) if bytes > 0 => bytes,
                        _ => {
                            let (listed, list_err) = match src_store.list_files_with_sizes().await {
                                Ok(files) => {
                                    let by_path: HashMap<String, u64> =
                                        files.into_iter().map(|f| (f.path, f.size_bytes)).collect();
                                    known_posting_file_bytes =
                                        known_posting_file_bytes.or_else(|| {
                                            by_path
                                                .get(&posting_src)
                                                .copied()
                                                .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                                        });
                                    known_tokens_file_bytes =
                                        known_tokens_file_bytes.or_else(|| {
                                            by_path
                                                .get(&token_src)
                                                .copied()
                                                .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                                        });
                                    known_doc_file_bytes = known_doc_file_bytes.or_else(|| {
                                        by_path
                                            .get(&doc_src)
                                            .copied()
                                            .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                                    });
                                    let sum: u64 = PARTITION_FILE_SUFFIXES
                                        .iter()
                                        .map(|suffix| {
                                            by_path
                                                .get(&partition_file_path(part_id, suffix))
                                                .copied()
                                                .unwrap_or(0)
                                        })
                                        .sum();
                                    (Some(sum), None)
                                }
                                Err(err) => (None, Some(err)),
                            };
                            let p_sz = known_posting_file_bytes
                                .map(|b| b as u64)
                                .or_else(|| posting_reader_raw.file_size_bytes());
                            let d_sz = known_doc_file_bytes
                                .map(|b| b as u64)
                                .or_else(|| doc_reader.file_size_bytes());
                            let mut t_sz = known_tokens_file_bytes.map(|b| b as u64);
                            if listed.is_none()
                                && t_sz.is_none()
                                && existing_token_set.is_none()
                                && let Ok(reader) = src_store.open_index_file(&token_src).await
                            {
                                t_sz = reader.file_size_bytes();
                                if let Some(sz) = t_sz {
                                    known_tokens_file_bytes =
                                        Some(usize::try_from(sz).unwrap_or(usize::MAX));
                                }
                                preopened_token_reader = Some(reader);
                            }
                            let all_footer_sizes_known = p_sz.is_some()
                                && d_sz.is_some()
                                && (t_sz.is_some() || existing_token_set.is_some());
                            let footer_sum = p_sz
                                .unwrap_or(0)
                                .saturating_add(d_sz.unwrap_or(0))
                                .saturating_add(t_sz.unwrap_or(0));
                            match listed {
                                Some(bytes) if bytes > 0 => bytes.max(footer_sum),
                                _ if all_footer_sizes_known && footer_sum > 0 => footer_sum,
                                _ if strict_memory_limit => {
                                    if let Some(err) = list_err {
                                        return Err(err);
                                    }
                                    return Err(Error::backpressure(format!(
                                        "FTS remap legacy partition {part_id} file sizes \
                                         unavailable under strict memory budget of \
                                         {available_budget_bytes} bytes"
                                    )));
                                }
                                _ => footer_sum,
                            }
                        }
                    }
                } else {
                    known_stored_bytes.unwrap_or(0)
                };
                let mut tokens_file_bytes =
                    known_tokens_file_bytes.unwrap_or_else(|| posting_rows.saturating_mul(64));

                let target_posting_schema = inverted_list_schema_for_version_with_block_size(
                    part_with_position,
                    part_format_version,
                    part_block_size,
                );
                let physical_posting_cols = 4usize
                    + usize::from(target_posting_schema.field_with_name(IMPACT_COL).is_ok()) * 2
                    + usize::from(part_with_position) * 3;
                // Lance structural writer retains encoder buffers (`data_cache_bytes`,
                // defaulting to 8 MiB per physical column when uncapped, or an
                // aggregate `capped` budget when `with_write_buffer_size` succeeds).
                // `drain_writer(&tx)` frees ONLY queued RecordBatches
                // (`output_pipeline_bytes`), never `writer_retained_bytes`.
                let writer_retained_bytes = match applied_write_buffer_bytes {
                    Some(capped) => capped,
                    None => physical_posting_cols.saturating_mul(8 << 20),
                };
                let token_writer_retained_bytes = match applied_write_buffer_bytes {
                    Some(capped) => capped,
                    None => (2usize.saturating_mul(8 << 20))
                        .min(tokens_file_bytes.saturating_mul(4).max(1 << 20)),
                };
                let doc_row_bytes = 8usize + 4usize + 4usize.saturating_mul(coord_rank);
                let doc_resident_bytes = doc_rows.saturating_mul(doc_row_bytes);
                let doc_writer_retained_bytes = match applied_write_buffer_bytes {
                    Some(capped) => capped,
                    None => ((2usize.saturating_add(coord_rank)).saturating_mul(8 << 20))
                        .min(doc_resident_bytes.saturating_mul(2).max(1 << 20)),
                };

                // Exact static per-partition reservation (R5 Refinement 2: charges
                // 2x Arrow 59.3.3 retained capacity across ALL write_queue_size + 2
                // live batches, plus structural writer retained encoder buffers).
                let removed_docs_bytes = doc_rows.saturating_mul(4);
                // `DocSet::load_for_remap` streams `docs.lance` in 65_536-row chunks,
                // keeping transient Arrow decode buffers bounded to one chunk.
                // `remap_streaming_with_changed` runs after load completes and, for
                // `Batch` translators, holds up to two overlapping `Vec<Option<u64>>`
                // buffers of up to 65_536 rows (`remap_row_ids_async`).
                let doc_load_chunk_bytes = doc_rows.min(65_536).saturating_mul(doc_row_bytes);
                let translation_peak_bytes = match mapping {
                    RowAddrTranslatorRef::Sync(_) => 0usize,
                    _ => doc_rows
                        .min(65_536)
                        .saturating_mul(std::mem::size_of::<Option<u64>>().saturating_mul(2)),
                };
                let doc_load_peak_bytes = doc_resident_bytes
                    .saturating_add(doc_load_chunk_bytes.max(translation_peak_bytes))
                    .saturating_add(removed_docs_bytes);
                let removed_tokens_bytes = posting_rows.saturating_mul(4);
                let (
                    posting_reader_validation_peak_bytes,
                    posting_reader_validation_resident_bytes,
                ) = if can_stream {
                    PostingListReader::validation_roster_budget_bytes(posting_reader_raw.as_ref())
                } else {
                    (0, 0)
                };
                let fst_rebuild_workspace_bytes = if token_set_format == TokenSetFormat::Fst {
                    let (tok_count, est_tok_bytes) = existing_token_set
                        .as_ref()
                        .map(|t| (t.len(), t.total_token_bytes()))
                        .unwrap_or((posting_rows, tokens_file_bytes));
                    fst_builder_workspace_bytes(tok_count, est_tok_bytes)
                } else {
                    0
                };
                let mut token_phase_bytes = existing_token_set
                    .as_ref()
                    .map(|t| {
                        // `existing_token_set`'s resident `deep_size_of()` is
                        // already subtracted from `raw_budget_bytes` via
                        // `resident_open_bytes`; charge only the newly built
                        // remapped batch here to avoid double-counting.
                        t.estimated_remapped_batch_bytes(token_set_format)
                    })
                    .unwrap_or_else(|| tokens_file_bytes.saturating_mul(4))
                    .saturating_add(fst_rebuild_workspace_bytes)
                    .saturating_add(token_writer_retained_bytes);
                let doc_write_batch_bytes = if covered.is_empty() {
                    estimate_doc_write_batch_bytes_for_rows(
                        write_store,
                        doc_identity_column,
                        coord_rank,
                        doc_rows,
                        doc_row_bytes,
                        strict_memory_limit,
                    )
                } else {
                    doc_load_chunk_bytes
                };
                let doc_write_phase_bytes =
                    doc_write_batch_bytes.saturating_add(doc_writer_retained_bytes);
                let covering_bytes = covering_read_bytes.map_or(0, |b| b as usize);
                let scratch_overhead_bytes = (available_budget_bytes / 16).clamp(64 << 10, 2 << 20);

                let base_chunk_bytes =
                    usize::try_from(constrained_posting_read_chunk_target_bytes(
                        lance_core::memory::cgroup_memory_limit_bytes(),
                    ))
                    .unwrap_or(REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES)
                    .min(REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES);
                let (
                    initial_posting_upload_bound,
                    initial_token_upload_bound,
                    initial_doc_upload_bound,
                ) = if strict_memory_limit && !index_file_write_uses_local_writer(write_store) {
                    let p_sz = known_posting_file_bytes
                        .map(|b| b as u64)
                        .or_else(|| posting_reader_raw.file_size_bytes());
                    let t_sz = known_tokens_file_bytes.map(|b| b as u64);
                    let d_sz = known_doc_file_bytes
                        .map(|b| b as u64)
                        .or_else(|| doc_reader.file_size_bytes());
                    let p_up = index_file_rewrite_upload_bound_bytes(
                        src_store.as_ref(),
                        &posting_src,
                        Some(posting_reader_raw.as_ref()),
                        write_store,
                        p_sz,
                        posting_format_may_expand,
                    );
                    let t_up = index_file_rewrite_upload_bound_bytes(
                        src_store.as_ref(),
                        &token_src,
                        preopened_token_reader.as_deref(),
                        write_store,
                        t_sz.or_else(|| {
                            existing_token_set
                                .as_ref()
                                .map(|_| tokens_file_bytes as u64)
                        }),
                        token_format_may_expand(preopened_token_reader.as_deref()),
                    );
                    let d_up = estimate_doc_write_upload_bound_for_rows(
                        write_store,
                        doc_identity_column,
                        coord_rank,
                        doc_rows,
                        Some(doc_reader.schema()),
                        doc_row_bytes,
                        covered,
                        d_sz,
                        doc_format_may_expand,
                    );
                    (p_up, t_up, d_up)
                } else {
                    (0, 0, 0)
                };
                let initial_token_phase_bytes =
                    token_phase_bytes.saturating_add(initial_token_upload_bound);
                let initial_doc_write_phase_bytes =
                    doc_write_phase_bytes.saturating_add(initial_doc_upload_bound);
                let initial_post_stream_phase_bytes = if serialize_token_and_doc_writes {
                    initial_token_phase_bytes.max(initial_doc_write_phase_bytes)
                } else {
                    initial_token_phase_bytes.saturating_add(initial_doc_write_phase_bytes)
                };
                let StreamRemapKnobPlan {
                    mut target_chunk_bytes,
                    mut posting_batch_bytes,
                    mut write_queue_size,
                    mut max_chunk_tokens,
                    mut posting_batch_rows,
                    mut read_window_bytes,
                    mut output_pipeline_bytes,
                    mut needed_bytes,
                } = plan_stream_remap_knobs(&StreamRemapKnobInputs {
                    can_stream,
                    exclusive_mode,
                    max_concurrency,
                    posting_rows,
                    known_posting_file_bytes,
                    stored_bytes,
                    doc_load_peak_bytes,
                    doc_resident_bytes,
                    removed_docs_bytes,
                    removed_tokens_bytes,
                    writer_retained_bytes: writer_retained_bytes
                        .saturating_add(initial_posting_upload_bound),
                    post_stream_phase_bytes: initial_post_stream_phase_bytes,
                    covering_bytes,
                    scratch_overhead_bytes,
                    base_chunk_bytes,
                    base_posting_batch_bytes: policy.write_options.posting_batch_bytes,
                    base_write_queue_size: policy.write_options.write_queue_size,
                    base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                    available_budget_bytes,
                    partition_pool_bytes,
                });

                // Lightweight doc-only working set needed to check whether
                // Fast Path 1 (copy-only) or Fast Path 2 (all-deleted) applies
                // without charging a full token/posting rewrite upfront.
                let doc_check_bytes = doc_load_peak_bytes.saturating_add(scratch_overhead_bytes);

                // Pre-admission strict budget enforcement: on the common path
                // (`needed_bytes <= available_budget_bytes`) reserve the full
                // rewrite budget once before loading `DocSet`. Only when strict
                // enforcement would reject the full rewrite do we admit a
                // bounded doc-only check (`doc_check_bytes`) so zero-delete
                // copy-only or all-deleted partitions are never falsely rejected
                // with `Backpressure`.
                let mut reserved_full_rewrite = true;
                let reserve_bytes = if needed_bytes > available_budget_bytes {
                    if strict_memory_limit {
                        if doc_check_bytes > exclusive_available_budget_bytes {
                            return Err(Error::backpressure(format!(
                                "FTS remap partition {part_id} requires {needed_bytes} bytes \
                                 (doc_check={doc_check_bytes}, docs={doc_resident_bytes}, \
                                 writer_retained={writer_retained_bytes}), \
                                 exceeding strict memory budget of {exclusive_available_budget_bytes} bytes"
                            )));
                        }
                        if !exclusive_mode && doc_check_bytes > partition_pool_bytes {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        reserved_full_rewrite = false;
                        doc_check_bytes
                    } else if !exclusive_mode {
                        return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                    } else {
                        tracing::warn!(
                            partition_id = part_id,
                            needed_bytes,
                            available_budget_bytes,
                            "FTS remap partition working set exceeds unconstrained budget; running exclusively"
                        );
                        needed_bytes
                    }
                } else if !exclusive_mode && needed_bytes > partition_pool_bytes {
                    return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                } else {
                    needed_bytes
                };

                // Tier 1: Acquire budget_semaphore ONCE before DocSet load;
                // never acquire additional permits while holding permits.
                let _budget_permit = if exclusive_mode {
                    None
                } else {
                    let permits = reserve_bytes.div_ceil(1 << 20).clamp(1, total_permits);
                    Some(
                        budget_semaphore
                            .acquire_many(permits as u32)
                            .await
                            .map_err(|_| {
                                Error::internal("FTS remap budget semaphore closed".to_owned())
                            })?,
                    )
                };

                let mut docs = DocSet::load_for_remap(doc_reader.clone()).await?;
                let orig_num_docs = u32::try_from(docs.len()).map_err(|_| {
                    Error::index(format!(
                        "FTS partition {part_id} document count {} exceeds u32 range",
                        docs.len()
                    ))
                })?;
                let (removed, row_ids_changed) = docs.remap_streaming_with_changed(mapping).await?;

                // Fast Path 1: zero-delete copy (3-file when doc identities and
                // schemas are unchanged; 2-file + doc rewrite otherwise).
                if can_copy && removed.is_empty() {
                    let source_posting_schema = Schema::from(posting_reader_raw.schema());
                    if source_posting_schema == *target_posting_schema {
                        let token_reader = src_store.open_index_file(&token_src).await?;
                        if token_schema_matches_format(token_reader.as_ref(), token_set_format) {
                            let token_reader_size = token_reader.file_size_bytes();
                            drop(token_reader);
                            let posting_size_known = known_posting_file_bytes
                                .map(|b| b as u64)
                                .or_else(|| posting_reader_raw.file_size_bytes());
                            let token_size_known = known_tokens_file_bytes
                                .map(|b| b as u64)
                                .or(token_reader_size);
                            let doc_size_known = known_doc_file_bytes
                                .map(|b| b as u64)
                                .or_else(|| doc_reader.file_size_bytes());
                            if !row_ids_changed
                                && doc_schema_matches_for_copy(
                                    doc_reader.as_ref(),
                                    dest_store,
                                    &docs,
                                    covered,
                                )
                            {
                                // `docs` is no longer needed for a 3-file copy;
                                // drop it before checking/running file copies so
                                // doc memory does not overlap streaming buffers.
                                drop(docs);
                                if strict_memory_limit {
                                    let copy_bounds = if index_file_copy_uses_native_local_copy(
                                        src_store.as_ref(),
                                        dest_store,
                                    ) {
                                        [0usize; 3]
                                    } else {
                                        let (p_sz, t_sz, d_sz) = match (
                                            posting_size_known,
                                            token_size_known,
                                            doc_size_known,
                                        ) {
                                            (Some(p), Some(t), Some(d)) => {
                                                (Some(p), Some(t), Some(d))
                                            }
                                            _ => {
                                                let files =
                                                    src_store.list_files_with_sizes().await?;
                                                let sizes: HashMap<String, u64> = files
                                                    .into_iter()
                                                    .map(|f| (f.path, f.size_bytes))
                                                    .collect();
                                                (
                                                    posting_size_known.or_else(|| {
                                                        sizes.get(&posting_src).copied()
                                                    }),
                                                    token_size_known
                                                        .or_else(|| sizes.get(&token_src).copied()),
                                                    doc_size_known
                                                        .or_else(|| sizes.get(&doc_src).copied()),
                                                )
                                            }
                                        };
                                        [
                                            index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                p_sz,
                                            ),
                                            index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                t_sz,
                                            ),
                                            index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                d_sz,
                                            ),
                                        ]
                                    };
                                    let parallel_copy_peak = copy_bounds
                                        .into_iter()
                                        .fold(0usize, usize::saturating_add)
                                        .saturating_add(scratch_overhead_bytes);
                                    let allowed_parallel_bytes = if exclusive_mode {
                                        available_budget_bytes
                                    } else {
                                        reserve_bytes
                                    };
                                    if parallel_copy_peak > allowed_parallel_bytes {
                                        let sequential_copy_peak = copy_bounds
                                            .into_iter()
                                            .max()
                                            .unwrap_or(0)
                                            .saturating_add(scratch_overhead_bytes);
                                        if sequential_copy_peak > exclusive_available_budget_bytes {
                                            return Err(Error::backpressure(format!(
                                                "FTS remap partition {part_id} streaming file copy \
                                                 requires ~{sequential_copy_peak} bytes, exceeding \
                                                 strict memory budget of {exclusive_available_budget_bytes} \
                                                 bytes"
                                            )));
                                        }
                                        if !exclusive_mode && sequential_copy_peak > reserve_bytes {
                                            drop(_budget_permit);
                                            return Result::Ok(
                                                PartitionRemapResult::NeedsExclusiveRetry,
                                            );
                                        }
                                        let posting_file = src_store
                                            .copy_index_file_to(
                                                &posting_src,
                                                &posting_src,
                                                dest_store,
                                            )
                                            .await?;
                                        let token_file = src_store
                                            .copy_index_file_to(&token_src, &token_src, dest_store)
                                            .await?;
                                        let doc_file = src_store
                                            .copy_index_file_to(&doc_src, &doc_src, dest_store)
                                            .await?;
                                        return Result::Ok(PartitionRemapResult::Done(vec![
                                            posting_file,
                                            token_file,
                                            doc_file,
                                        ]));
                                    }
                                }
                                let (posting_file, token_file, doc_file) = tokio::try_join!(
                                    src_store.copy_index_file_to(
                                        &posting_src,
                                        &posting_src,
                                        dest_store
                                    ),
                                    src_store
                                        .copy_index_file_to(&token_src, &token_src, dest_store),
                                    src_store.copy_index_file_to(&doc_src, &doc_src, dest_store),
                                )?;
                                return Result::Ok(PartitionRemapResult::Done(vec![
                                    posting_file,
                                    token_file,
                                    doc_file,
                                ]));
                            } else {
                                let mut parallel_strict_covering_read_budget = None;
                                if strict_memory_limit {
                                    let need_copy_sizes = !index_file_copy_uses_native_local_copy(
                                        src_store.as_ref(),
                                        dest_store,
                                    );
                                    let need_doc_size =
                                        !index_file_write_uses_local_writer(write_store);
                                    let (p_sz, t_sz, d_sz) = if !need_copy_sizes && !need_doc_size {
                                        (None, None, None)
                                    } else {
                                        let missing_copy = need_copy_sizes
                                            && (posting_size_known.is_none()
                                                || token_size_known.is_none());
                                        let missing_doc = need_doc_size && doc_size_known.is_none();
                                        if missing_copy || missing_doc {
                                            let files = src_store.list_files_with_sizes().await?;
                                            let sizes: HashMap<String, u64> = files
                                                .into_iter()
                                                .map(|f| (f.path, f.size_bytes))
                                                .collect();
                                            (
                                                posting_size_known
                                                    .or_else(|| sizes.get(&posting_src).copied()),
                                                token_size_known
                                                    .or_else(|| sizes.get(&token_src).copied()),
                                                doc_size_known
                                                    .or_else(|| sizes.get(&doc_src).copied()),
                                            )
                                        } else {
                                            (posting_size_known, token_size_known, doc_size_known)
                                        }
                                    };
                                    let copy_bounds = if need_copy_sizes {
                                        [
                                            index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                p_sz,
                                            ),
                                            index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                t_sz,
                                            ),
                                        ]
                                    } else {
                                        [0usize; 2]
                                    };
                                    let doc_upload_bound = estimate_doc_write_upload_bound(
                                        write_store,
                                        &docs,
                                        Some(doc_reader.schema()),
                                        doc_row_bytes,
                                        covered,
                                        d_sz,
                                        doc_format_may_expand,
                                    );
                                    let doc_rewrite_with_upload_bytes = doc_load_peak_bytes
                                        .max(
                                            doc_resident_bytes
                                                .saturating_add(removed_docs_bytes)
                                                .saturating_add(doc_write_phase_bytes)
                                                .saturating_add(covering_bytes)
                                                .saturating_add(doc_upload_bound),
                                        )
                                        .saturating_add(scratch_overhead_bytes);
                                    let parallel_copy_peak = doc_rewrite_with_upload_bytes
                                        .saturating_add(copy_bounds[0])
                                        .saturating_add(copy_bounds[1]);
                                    let allowed_parallel_bytes = if exclusive_mode {
                                        available_budget_bytes
                                    } else {
                                        reserve_bytes
                                    };
                                    if !reserved_full_rewrite
                                        || parallel_copy_peak > allowed_parallel_bytes
                                    {
                                        let sequential_copy_peak = copy_bounds
                                            .into_iter()
                                            .max()
                                            .unwrap_or(0)
                                            .saturating_add(scratch_overhead_bytes);
                                        let combined_phase_peak =
                                            doc_rewrite_with_upload_bytes.max(sequential_copy_peak);
                                        if combined_phase_peak > exclusive_available_budget_bytes {
                                            return Err(Error::backpressure(format!(
                                                "FTS remap partition {part_id} copy+doc-rewrite \
                                                 requires {combined_phase_peak} bytes \
                                                 (doc_rewrite={doc_rewrite_with_upload_bytes}, \
                                                 doc_upload={doc_upload_bound}, \
                                                 copy_peak={sequential_copy_peak}), exceeding \
                                                 strict memory budget of {exclusive_available_budget_bytes} \
                                                 bytes"
                                            )));
                                        }
                                        if !exclusive_mode && combined_phase_peak > reserve_bytes {
                                            drop(docs);
                                            drop(_budget_permit);
                                            return Result::Ok(
                                                PartitionRemapResult::NeedsExclusiveRetry,
                                            );
                                        }
                                        let doc_phase_budget = if exclusive_mode {
                                            exclusive_available_budget_bytes
                                        } else {
                                            reserve_bytes
                                        };
                                        let strict_covering_read_budget =
                                            strict_memory_limit.then(|| {
                                                doc_phase_budget.saturating_sub(
                                                    docs.deep_size_of()
                                                        .saturating_add(doc_writer_retained_bytes)
                                                        .saturating_add(doc_upload_bound),
                                                )
                                            });
                                        // Run doc write first, drop `docs`, then
                                        // copy posting/token files sequentially so
                                        // doc and copy buffers never overlap.
                                        let carried =
                                            (!covered.is_empty()).then(|| RemappedColumns {
                                                reader: doc_reader.clone(),
                                                src_store: src_store.as_ref(),
                                                doc_path: &doc_src,
                                                cached_meta: doc_cached_meta.clone(),
                                                fields: covered,
                                                removed: &[],
                                                batch_bytes: covering_read_bytes,
                                                strict_read_budget_bytes:
                                                    strict_covering_read_budget,
                                            });
                                        let doc_file = match InnerBuilder::write_docs_inner(
                                            part_id,
                                            docs.identity_column(),
                                            write_store,
                                            &docs,
                                            &doc_src,
                                            carried,
                                            None,
                                        )
                                        .await
                                        {
                                            Ok(file) => file,
                                            Err(Error::Backpressure { .. })
                                                if !exclusive_mode
                                                    && reserve_bytes
                                                        < exclusive_available_budget_bytes =>
                                            {
                                                return Result::Ok(
                                                    PartitionRemapResult::NeedsExclusiveRetry,
                                                );
                                            }
                                            Err(err) => return Err(err),
                                        };
                                        drop(docs);
                                        let posting_file = src_store
                                            .copy_index_file_to(
                                                &posting_src,
                                                &posting_src,
                                                dest_store,
                                            )
                                            .await?;
                                        let token_file = src_store
                                            .copy_index_file_to(&token_src, &token_src, dest_store)
                                            .await?;
                                        return Result::Ok(PartitionRemapResult::Done(vec![
                                            posting_file,
                                            token_file,
                                            doc_file,
                                        ]));
                                    }
                                    parallel_strict_covering_read_budget = Some(
                                        allowed_parallel_bytes.saturating_sub(
                                            docs.deep_size_of()
                                                .saturating_add(doc_writer_retained_bytes)
                                                .saturating_add(doc_upload_bound)
                                                .saturating_add(copy_bounds[0])
                                                .saturating_add(copy_bounds[1]),
                                        ),
                                    );
                                }
                                let carried = (!covered.is_empty()).then(|| RemappedColumns {
                                    reader: doc_reader.clone(),
                                    src_store: src_store.as_ref(),
                                    doc_path: &doc_src,
                                    cached_meta: doc_cached_meta.clone(),
                                    fields: covered,
                                    removed: &[],
                                    batch_bytes: covering_read_bytes,
                                    strict_read_budget_bytes: parallel_strict_covering_read_budget,
                                });
                                let (posting_file, token_file, doc_file) = match tokio::try_join!(
                                    src_store.copy_index_file_to(
                                        &posting_src,
                                        &posting_src,
                                        dest_store
                                    ),
                                    src_store
                                        .copy_index_file_to(&token_src, &token_src, dest_store),
                                    InnerBuilder::write_docs_inner(
                                        part_id,
                                        docs.identity_column(),
                                        write_store,
                                        &docs,
                                        &doc_src,
                                        carried,
                                        None,
                                    ),
                                ) {
                                    Ok(files) => files,
                                    Err(Error::Backpressure { .. })
                                        if !exclusive_mode
                                            && reserve_bytes < exclusive_available_budget_bytes =>
                                    {
                                        return Result::Ok(
                                            PartitionRemapResult::NeedsExclusiveRetry,
                                        );
                                    }
                                    Err(err) => return Err(err),
                                };
                                return Result::Ok(PartitionRemapResult::Done(vec![
                                    posting_file,
                                    token_file,
                                    doc_file,
                                ]));
                            }
                        }
                    }
                }

                // Fast Path 2: all-deleted partition — emit valid empty files
                // without reading invert.lance or tokens.lance.
                if docs.is_empty() {
                    if !reserved_full_rewrite {
                        // Writing an empty docs.lance invokes neither carried
                        // covering reads nor `FtsDocumentColumns::append`, but
                        // each empty file write still needs writer + upload buffers.
                        let empty_writer_peak = writer_retained_bytes
                            .max(token_writer_retained_bytes)
                            .max(doc_writer_retained_bytes)
                            .saturating_add(index_file_write_upload_bound_bytes(
                                write_store,
                                Some(4096),
                            ));
                        let empty_doc_rewrite_bytes = doc_load_peak_bytes
                            .max(empty_writer_peak)
                            .saturating_add(scratch_overhead_bytes);
                        if empty_doc_rewrite_bytes > exclusive_available_budget_bytes {
                            return Err(Error::backpressure(format!(
                                "FTS remap partition {part_id} empty-partition write requires \
                                 {empty_doc_rewrite_bytes} bytes, exceeding strict memory budget \
                                 of {exclusive_available_budget_bytes} bytes"
                            )));
                        }
                        if !exclusive_mode && empty_doc_rewrite_bytes > reserve_bytes {
                            drop(docs);
                            drop(_budget_permit);
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                    }
                    drop(posting_reader_raw);
                    // Release retained empty-vector capacity before opening writers
                    // so all-deleted partitions do not hold pre-truncation buffers
                    // alongside `BufWriter` / encoder allocations.
                    docs.shrink_to_fit();
                    let mut removed = removed;
                    if covered.is_empty() {
                        removed.clear();
                        removed.shrink_to_fit();
                    }
                    let empty_posting_batch = RecordBatch::new_empty(target_posting_schema.clone());
                    let empty_token_batch = TokenSet::empty_batch(token_set_format)?;
                    let carried = (!covered.is_empty()).then(|| RemappedColumns {
                        reader: doc_reader.clone(),
                        src_store: src_store.as_ref(),
                        doc_path: &doc_src,
                        cached_meta: doc_cached_meta.clone(),
                        fields: covered,
                        removed: &removed,
                        batch_bytes: covering_read_bytes,
                        strict_read_budget_bytes: strict_memory_limit.then_some(0),
                    });
                    let write_empty_posting = async {
                        let mut w = write_store
                            .new_index_file(&posting_src, target_posting_schema.clone())
                            .await?;
                        w.write_record_batch(empty_posting_batch).await?;
                        w.finish().await
                    };
                    let write_empty_token = async {
                        let mut w = write_store
                            .new_index_file(&token_src, empty_token_batch.schema())
                            .await?;
                        w.write_record_batch(empty_token_batch).await?;
                        w.finish().await
                    };
                    let (posting_file, token_file, doc_file) =
                        if serialize_token_and_doc_writes || strict_memory_limit {
                            let posting_file = write_empty_posting.await?;
                            let token_file = write_empty_token.await?;
                            let doc_file = InnerBuilder::write_docs_inner(
                                part_id,
                                docs.identity_column(),
                                write_store,
                                &docs,
                                &doc_src,
                                carried,
                                None,
                            )
                            .await?;
                            (posting_file, token_file, doc_file)
                        } else {
                            tokio::try_join!(
                                write_empty_posting,
                                write_empty_token,
                                InnerBuilder::write_docs_inner(
                                    part_id,
                                    docs.identity_column(),
                                    write_store,
                                    &docs,
                                    &doc_src,
                                    carried,
                                    None,
                                ),
                            )?
                        };
                    return Result::Ok(PartitionRemapResult::Done(vec![
                        posting_file,
                        token_file,
                        doc_file,
                    ]));
                }

                // A full posting + token rewrite is genuinely required. If we
                // only admitted `doc_check_bytes` under `strict_memory_limit`,
                // refine single-partition fallback heuristics using actual file
                // sizes (lazily, falling back to file footers on GET-only stores
                // without LIST permission) before enforcing `Error::backpressure`.
                if !reserved_full_rewrite {
                    let need_upload_sizes =
                        strict_memory_limit && !index_file_write_uses_local_writer(write_store);
                    let by_path: HashMap<String, u64> =
                        if known_tokens_file_bytes.is_none() && existing_token_set.is_none() {
                            src_store
                                .list_files_with_sizes()
                                .await
                                .map(|files| {
                                    files.into_iter().map(|f| (f.path, f.size_bytes)).collect()
                                })
                                .unwrap_or_default()
                        } else {
                            HashMap::new()
                        };
                    let mut refined_tokens_opt = known_tokens_file_bytes.or_else(|| {
                        by_path
                            .get(&token_src)
                            .copied()
                            .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                    });
                    if refined_tokens_opt.is_none() && existing_token_set.is_none() {
                        if let Some(reader) = preopened_token_reader.as_ref() {
                            refined_tokens_opt = reader
                                .file_size_bytes()
                                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
                        } else {
                            let reader = src_store.open_index_file(&token_src).await?;
                            refined_tokens_opt = reader
                                .file_size_bytes()
                                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
                            preopened_token_reader = Some(reader);
                        }
                    }
                    let refined_posting_bytes = by_path
                        .get(&posting_src)
                        .copied()
                        .or_else(|| posting_reader_raw.file_size_bytes())
                        .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                        .or(known_posting_file_bytes);
                    let refined_doc_bytes = by_path
                        .get(&doc_src)
                        .copied()
                        .or_else(|| doc_reader.file_size_bytes())
                        .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                        .or(known_doc_file_bytes);
                    if refined_tokens_opt.is_some()
                        || refined_posting_bytes.is_some()
                        || refined_doc_bytes.is_some()
                    {
                        let refined_tokens_bytes = refined_tokens_opt.unwrap_or(tokens_file_bytes);
                        let refined_stored_bytes: u64 = if stored_bytes > 0 {
                            stored_bytes
                        } else if !by_path.is_empty() {
                            PARTITION_FILE_SUFFIXES
                                .iter()
                                .map(|suffix| {
                                    by_path
                                        .get(&partition_file_path(part_id, suffix))
                                        .copied()
                                        .unwrap_or(0)
                                })
                                .sum()
                        } else {
                            refined_posting_bytes
                                .unwrap_or(0)
                                .saturating_add(refined_doc_bytes.unwrap_or(0))
                                .saturating_add(refined_tokens_opt.unwrap_or(0))
                                as u64
                        };
                        let refined_token_writer_retained = match applied_write_buffer_bytes {
                            Some(capped) => capped,
                            None => (2usize.saturating_mul(8 << 20))
                                .min(refined_tokens_bytes.saturating_mul(4).max(1 << 20)),
                        };
                        let refined_fst_workspace = if token_set_format == TokenSetFormat::Fst {
                            let (tok_count, est_tok_bytes) = existing_token_set
                                .as_ref()
                                .map(|t| (t.len(), t.total_token_bytes()))
                                .unwrap_or((posting_rows, refined_tokens_bytes));
                            fst_builder_workspace_bytes(tok_count, est_tok_bytes)
                        } else {
                            0
                        };
                        let refined_token_phase = existing_token_set
                            .as_ref()
                            .map(|t| {
                                // `existing_token_set`'s resident `deep_size_of()` is
                                // already subtracted from `raw_budget_bytes` via
                                // `resident_open_bytes`; charge only the newly built
                                // remapped batch here to avoid double-counting.
                                t.estimated_remapped_batch_bytes(token_set_format)
                            })
                            .unwrap_or_else(|| refined_tokens_bytes.saturating_mul(4))
                            .saturating_add(refined_fst_workspace)
                            .saturating_add(refined_token_writer_retained);
                        let (refined_posting_upload, refined_token_upload, refined_doc_upload) =
                            if need_upload_sizes {
                                let p_up = index_file_rewrite_upload_bound_bytes(
                                    src_store.as_ref(),
                                    &posting_src,
                                    Some(posting_reader_raw.as_ref()),
                                    write_store,
                                    refined_posting_bytes.map(|b| b as u64),
                                    posting_format_may_expand,
                                );
                                let t_up = index_file_rewrite_upload_bound_bytes(
                                    src_store.as_ref(),
                                    &token_src,
                                    preopened_token_reader.as_deref(),
                                    write_store,
                                    refined_tokens_opt.map(|b| b as u64).or_else(|| {
                                        existing_token_set
                                            .as_ref()
                                            .map(|_| refined_tokens_bytes as u64)
                                    }),
                                    token_format_may_expand(preopened_token_reader.as_deref()),
                                );
                                let d_up = estimate_doc_write_upload_bound(
                                    write_store,
                                    &docs,
                                    Some(doc_reader.schema()),
                                    doc_row_bytes,
                                    covered,
                                    refined_doc_bytes.map(|b| b as u64),
                                    doc_format_may_expand,
                                );
                                (p_up, t_up, d_up)
                            } else {
                                (0, 0, 0)
                            };
                        let refined_token_phase_with_upload =
                            refined_token_phase.saturating_add(refined_token_upload);
                        let refined_doc_phase_with_upload =
                            doc_write_phase_bytes.saturating_add(refined_doc_upload);
                        let refined_post_stream = if serialize_token_and_doc_writes {
                            refined_token_phase_with_upload.max(refined_doc_phase_with_upload)
                        } else {
                            refined_token_phase_with_upload
                                .saturating_add(refined_doc_phase_with_upload)
                        };
                        known_posting_file_bytes = refined_posting_bytes;
                        if refined_tokens_opt.is_some() {
                            known_tokens_file_bytes = refined_tokens_opt;
                        }
                        known_doc_file_bytes = refined_doc_bytes;
                        tokens_file_bytes = refined_tokens_bytes;
                        stored_bytes = refined_stored_bytes;
                        token_phase_bytes = refined_token_phase;
                        let refined_plan = plan_stream_remap_knobs(&StreamRemapKnobInputs {
                            can_stream,
                            exclusive_mode,
                            max_concurrency,
                            posting_rows,
                            known_posting_file_bytes: refined_posting_bytes,
                            stored_bytes: refined_stored_bytes,
                            doc_load_peak_bytes,
                            doc_resident_bytes,
                            removed_docs_bytes,
                            removed_tokens_bytes,
                            writer_retained_bytes: writer_retained_bytes
                                .saturating_add(refined_posting_upload),
                            post_stream_phase_bytes: refined_post_stream,
                            covering_bytes,
                            scratch_overhead_bytes,
                            base_chunk_bytes,
                            base_posting_batch_bytes: policy.write_options.posting_batch_bytes,
                            base_write_queue_size: policy.write_options.write_queue_size,
                            base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                            available_budget_bytes,
                            partition_pool_bytes,
                        });
                        if refined_plan.needed_bytes <= exclusive_available_budget_bytes {
                            if exclusive_mode {
                                target_chunk_bytes = refined_plan.target_chunk_bytes;
                                posting_batch_bytes = refined_plan.posting_batch_bytes;
                                write_queue_size = refined_plan.write_queue_size;
                                max_chunk_tokens = refined_plan.max_chunk_tokens;
                                posting_batch_rows = refined_plan.posting_batch_rows;
                                read_window_bytes = refined_plan.read_window_bytes;
                                output_pipeline_bytes = refined_plan.output_pipeline_bytes;
                                reserved_full_rewrite = true;
                            } else {
                                drop(docs);
                                drop(_budget_permit);
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                        } else {
                            needed_bytes = refined_plan.needed_bytes;
                        }
                    }
                    if !reserved_full_rewrite {
                        drop(docs);
                        drop(_budget_permit);
                        if !exclusive_mode && needed_bytes <= exclusive_available_budget_bytes {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        return Err(Error::backpressure(format!(
                            "FTS remap partition {part_id} requires {needed_bytes} bytes \
                             (docs={doc_resident_bytes}, writer_retained={writer_retained_bytes}), \
                             exceeding strict memory budget of {exclusive_available_budget_bytes} bytes"
                        )));
                    }
                }

                // Enforce destination upload buffer bounds on partial-deletion
                // rewrites (`invert.lance`, `tokens.lance`, `docs.lance`) before
                // writing any destination file so strict budgets cannot be
                // bypassed by deleting a single document.
                let mut serialize_token_and_doc_writes = serialize_token_and_doc_writes;
                let mut posting_upload_bound = 0usize;
                let mut token_upload_bound = 0usize;
                let mut doc_upload_bound = 0usize;
                if strict_memory_limit {
                    let need_upload_sizes = !index_file_write_uses_local_writer(write_store);
                    let mut posting_size_known = known_posting_file_bytes
                        .map(|b| b as u64)
                        .or_else(|| posting_reader_raw.file_size_bytes());
                    let mut token_size_known = known_tokens_file_bytes.map(|b| b as u64);
                    let mut doc_size_known = known_doc_file_bytes
                        .map(|b| b as u64)
                        .or_else(|| doc_reader.file_size_bytes());

                    // Open the token file footer once up front when its size is
                    // unknown so both local and remote strict budgets charge the
                    // real dictionary size before starting Stage 1 or calling
                    // `TokenSet::load` (reused in Fast Path 3 with no extra GET).
                    if token_size_known.is_none()
                        && existing_token_set.is_none()
                        && preopened_token_reader.is_none()
                    {
                        let reader = src_store.open_index_file(&token_src).await?;
                        token_size_known = reader.file_size_bytes();
                        preopened_token_reader = Some(reader);
                    }

                    if need_upload_sizes
                        && (posting_size_known.is_none()
                            || (token_size_known.is_none() && existing_token_set.is_none())
                            || doc_size_known.is_none())
                    {
                        let files = src_store.list_files_with_sizes().await?;
                        let sizes: HashMap<String, u64> =
                            files.into_iter().map(|f| (f.path, f.size_bytes)).collect();
                        posting_size_known =
                            posting_size_known.or_else(|| sizes.get(&posting_src).copied());
                        token_size_known =
                            token_size_known.or_else(|| sizes.get(&token_src).copied());
                        doc_size_known = doc_size_known.or_else(|| sizes.get(&doc_src).copied());
                    }

                    if existing_token_set.is_none()
                        && let Some(actual_token_sz) = token_size_known
                    {
                        let actual_token_bytes =
                            usize::try_from(actual_token_sz).unwrap_or(usize::MAX);
                        let actual_token_writer_retained = match applied_write_buffer_bytes {
                            Some(capped) => capped,
                            None => (2usize.saturating_mul(8 << 20))
                                .min(actual_token_bytes.saturating_mul(4).max(1 << 20)),
                        };
                        let actual_fst_workspace = if token_set_format == TokenSetFormat::Fst {
                            fst_builder_workspace_bytes(posting_rows, actual_token_bytes)
                        } else {
                            0
                        };
                        tokens_file_bytes = actual_token_bytes;
                        token_phase_bytes = actual_token_bytes
                            .saturating_mul(4)
                            .saturating_add(actual_fst_workspace)
                            .saturating_add(actual_token_writer_retained);
                    }

                    // Use full source file sizes rather than proportional
                    // surviving-doc scaling: skewed deletions (e.g. deleting
                    // empty rows while wide covering payloads or long postings
                    // survive) can leave nearly the entire source size intact.
                    posting_upload_bound = index_file_rewrite_upload_bound_bytes(
                        src_store.as_ref(),
                        &posting_src,
                        Some(posting_reader_raw.as_ref()),
                        write_store,
                        posting_size_known,
                        posting_format_may_expand,
                    );
                    let est_token_output = token_size_known
                        .or_else(|| {
                            existing_token_set
                                .as_ref()
                                .map(|_| tokens_file_bytes as u64)
                        })
                        .or_else(|| (!need_upload_sizes).then_some(tokens_file_bytes as u64));
                    token_upload_bound = index_file_rewrite_upload_bound_bytes(
                        src_store.as_ref(),
                        &token_src,
                        preopened_token_reader.as_deref(),
                        write_store,
                        est_token_output,
                        token_format_may_expand(preopened_token_reader.as_deref()),
                    );
                    doc_upload_bound = estimate_doc_write_upload_bound(
                        write_store,
                        &docs,
                        Some(doc_reader.schema()),
                        doc_row_bytes,
                        covered,
                        doc_size_known,
                        doc_format_may_expand,
                    );

                    let token_phase_with_upload =
                        token_phase_bytes.saturating_add(token_upload_bound);
                    let doc_phase_with_upload =
                        doc_write_phase_bytes.saturating_add(doc_upload_bound);
                    let resident_common = doc_resident_bytes
                        .saturating_add(removed_docs_bytes)
                        .saturating_add(removed_tokens_bytes);
                    let stage1_with_upload = resident_common
                        .saturating_add(read_window_bytes)
                        .saturating_add(output_pipeline_bytes)
                        .saturating_add(writer_retained_bytes)
                        .saturating_add(posting_reader_validation_peak_bytes)
                        .saturating_add(posting_upload_bound)
                        .saturating_add(scratch_overhead_bytes)
                        .saturating_add(covering_bytes);
                    let stage2_parallel_with_upload = resident_common
                        .saturating_add(token_phase_with_upload)
                        .saturating_add(doc_phase_with_upload)
                        .saturating_add(covering_bytes)
                        .saturating_add(scratch_overhead_bytes);
                    let allowed_bytes = if exclusive_mode {
                        available_budget_bytes
                    } else {
                        reserve_bytes
                    };
                    if !serialize_token_and_doc_writes
                        && stage2_parallel_with_upload > allowed_bytes
                    {
                        serialize_token_and_doc_writes = true;
                    }
                    let post_stream_phase_with_upload = if serialize_token_and_doc_writes {
                        token_phase_with_upload.max(doc_phase_with_upload)
                    } else {
                        token_phase_with_upload.saturating_add(doc_phase_with_upload)
                    };
                    let stage2_with_upload = resident_common
                        .saturating_add(post_stream_phase_with_upload)
                        .saturating_add(covering_bytes)
                        .saturating_add(scratch_overhead_bytes);
                    let rewrite_upload_peak = stage1_with_upload.max(stage2_with_upload);
                    if rewrite_upload_peak > allowed_bytes {
                        let upload_plan = plan_stream_remap_knobs(&StreamRemapKnobInputs {
                            can_stream,
                            exclusive_mode,
                            max_concurrency,
                            posting_rows,
                            known_posting_file_bytes,
                            stored_bytes,
                            doc_load_peak_bytes,
                            doc_resident_bytes,
                            removed_docs_bytes,
                            removed_tokens_bytes,
                            writer_retained_bytes: writer_retained_bytes
                                .saturating_add(posting_upload_bound),
                            post_stream_phase_bytes: post_stream_phase_with_upload,
                            covering_bytes,
                            scratch_overhead_bytes,
                            base_chunk_bytes,
                            base_posting_batch_bytes: policy.write_options.posting_batch_bytes,
                            base_write_queue_size: policy.write_options.write_queue_size,
                            base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                            available_budget_bytes,
                            partition_pool_bytes,
                        });
                        let upload_needed_bytes = if can_stream {
                            upload_plan.needed_bytes
                        } else {
                            upload_plan.needed_bytes.max(stage2_with_upload)
                        };
                        if upload_needed_bytes > exclusive_available_budget_bytes {
                            drop(docs);
                            drop(_budget_permit);
                            return Err(Error::backpressure(format!(
                                "FTS remap partition {part_id} rewrite requires {upload_needed_bytes} bytes \
                                 (posting_upload={posting_upload_bound}, \
                                 token_upload={token_upload_bound}, \
                                 doc_upload={doc_upload_bound}), exceeding strict memory \
                                 budget of {exclusive_available_budget_bytes} bytes"
                            )));
                        }
                        if !exclusive_mode && upload_needed_bytes > reserve_bytes {
                            drop(docs);
                            drop(_budget_permit);
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        target_chunk_bytes = upload_plan.target_chunk_bytes;
                        posting_batch_bytes = upload_plan.posting_batch_bytes;
                        write_queue_size = upload_plan.write_queue_size;
                        max_chunk_tokens = upload_plan.max_chunk_tokens;
                        posting_batch_rows = upload_plan.posting_batch_rows;
                        output_pipeline_bytes = upload_plan.output_pipeline_bytes;
                    }
                }

                if strict_memory_limit && !covered.is_empty() {
                    let precheck_budget = if exclusive_mode {
                        exclusive_available_budget_bytes
                    } else {
                        reserve_bytes
                    };
                    let precheck_carried = RemappedColumns {
                        reader: doc_reader.clone(),
                        src_store: src_store.as_ref(),
                        doc_path: &doc_src,
                        cached_meta: doc_cached_meta.clone(),
                        fields: covered,
                        removed: &removed,
                        batch_bytes: covering_read_bytes,
                        strict_read_budget_bytes: Some(
                            precheck_budget.saturating_sub(
                                doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(doc_writer_retained_bytes)
                                    .saturating_add(doc_upload_bound),
                            ),
                        ),
                    };
                    match validate_remapped_docs_read_budget(
                        &docs,
                        docs.identity_column(),
                        &precheck_carried,
                    )
                    .await
                    {
                        Ok(()) => {}
                        Err(Error::Backpressure { .. })
                            if !exclusive_mode
                                && reserve_bytes < exclusive_available_budget_bytes =>
                        {
                            drop(docs);
                            drop(_budget_permit);
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        Err(err) => return Err(err),
                    }
                }

                // Fast Path 3: Modern streaming remap (no whole-partition
                // PostingListBuilder or TokenDictionary materialization).
                if can_stream {
                    // Overlap opening the token file footer (~2 KiB) with
                    // PostingListReader initialization to hide 1 S3 GET RTT per
                    // partition without loading token data before posting drop.
                    let no_cache = LanceCache::no_cache();
                    let (posting_list_reader, opened_token_reader) = tokio::try_join!(
                        PostingListReader::try_new(posting_reader_raw, &no_cache),
                        async {
                            if let Some(reader) = preopened_token_reader {
                                Result::Ok(Some(reader))
                            } else if existing_token_set.is_some() {
                                Result::Ok(None)
                            } else {
                                src_store.open_index_file(&token_src).await.map(Some)
                            }
                        }
                    )?;
                    let docs_arc = Arc::new(docs);
                    let removed_arc = Arc::new(removed);
                    // Subtract only fixed resident partition allocations here;
                    // `stream_remap_posting_file` deducts actual live Stage 1
                    // chunk + `RowPlan` memory at oversized admission time and
                    // retries with a smaller read chunk (`NeedsSmallerReadChunk`)
                    // before rejecting, keeping strict admission monotonic as
                    // memory budgets increase.
                    let exclusive_oversized_budget = exclusive_available_budget_bytes
                        .saturating_sub(
                            doc_resident_bytes
                                .saturating_add(removed_docs_bytes)
                                .saturating_add(removed_tokens_bytes)
                                .saturating_add(posting_reader_validation_resident_bytes)
                                .saturating_add(writer_retained_bytes)
                                .saturating_add(posting_upload_bound),
                        );
                    let mut cur_target_chunk_bytes = target_chunk_bytes;
                    let mut cur_max_chunk_tokens = max_chunk_tokens;
                    let stats = loop {
                        let stream_config = posting_remap::StreamRemapConfig {
                            format_version: part_format_version,
                            posting_batch_bytes,
                            posting_batch_rows,
                            write_queue_size,
                            target_chunk_bytes: cur_target_chunk_bytes,
                            max_chunk_tokens: cur_max_chunk_tokens,
                            oversized_gate: oversized_gate.clone(),
                            oversized_headroom_bytes,
                            own_pipeline_bytes: output_pipeline_bytes,
                            available_budget_bytes: exclusive_oversized_budget,
                            exclusive_mode,
                            strict_memory_limit,
                            #[cfg(test)]
                            on_oversized_entered: None,
                            #[cfg(test)]
                            on_batch_emitted: None,
                        };
                        match posting_remap::stream_remap_posting_file(
                            &posting_list_reader,
                            write_store,
                            &posting_src,
                            docs_arc.clone(),
                            orig_num_docs,
                            removed_arc.clone(),
                            stream_config,
                        )
                        .await?
                        {
                            posting_remap::StreamRemapOutcome::Completed(stats) => break stats,
                            posting_remap::StreamRemapOutcome::NeedsExclusiveRetry => {
                                drop(posting_list_reader);
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            posting_remap::StreamRemapOutcome::NeedsSmallerReadChunk => {
                                let next_chunk_bytes = if cur_target_chunk_bytes > (32 << 10) {
                                    (cur_target_chunk_bytes / 2).max(32 << 10)
                                } else {
                                    cur_target_chunk_bytes
                                };
                                let next_chunk_tokens = if cur_max_chunk_tokens > 256 {
                                    (cur_max_chunk_tokens / 2).max(256)
                                } else {
                                    cur_max_chunk_tokens
                                };
                                if next_chunk_bytes == cur_target_chunk_bytes
                                    && next_chunk_tokens == cur_max_chunk_tokens
                                {
                                    return Err(Error::backpressure(format!(
                                        "FTS remap partition {part_id} oversized token exceeds strict memory budget even at minimum read chunk"
                                    )));
                                }
                                cur_target_chunk_bytes = next_chunk_bytes;
                                cur_max_chunk_tokens = next_chunk_tokens;
                            }
                        }
                    };
                    // Drop posting reader before token phase (temporally disjoint).
                    drop(posting_list_reader);
                    tracing::debug!(
                        partition_id = part_id,
                        oversized_tokens = stats.oversized_tokens,
                        aligned_blocks_reused = stats.aligned_blocks_reused,
                        total_blocks_processed = stats.total_blocks_processed,
                        removed_tokens = stats.removed_token_ids.len(),
                        "completed streaming FTS partition remap"
                    );
                    let posting_file = stats
                        .posting_file
                        .expect("completed stream remap must return posting file");
                    let removed_token_ids = stats.removed_token_ids;

                    let removed_ids_live_bytes = removed_tokens_bytes.max(
                        removed_token_ids
                            .capacity()
                            .saturating_mul(std::mem::size_of::<u32>()),
                    );
                    let token_loaded_locally = existing_token_set.is_none();
                    let tokens_arc = match existing_token_set {
                        Some(tokens) => tokens,
                        None => {
                            let token_reader = match opened_token_reader {
                                Some(reader) => reader,
                                None => src_store.open_index_file(&token_src).await?,
                            };
                            if strict_memory_limit {
                                let token_uncompressed = crate::scalar::lance_format::opened_index_file_uncompressed_bound_bytes(
                                    src_store.as_ref(),
                                    &token_src,
                                );
                                let active_load_budget = if exclusive_mode {
                                    exclusive_available_budget_bytes
                                } else {
                                    reserve_bytes
                                };
                                let pre_load_fixed = doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(removed_ids_live_bytes)
                                    .saturating_add(token_writer_retained_bytes)
                                    .saturating_add(token_upload_bound)
                                    .saturating_add(scratch_overhead_bytes);
                                let allowed_for_dict =
                                    active_load_budget.saturating_sub(pre_load_fixed);
                                let has_reliable_size = token_reader.num_rows() == 0
                                    || matches!(token_uncompressed, Some(Some(_)))
                                    || (token_set_format == TokenSetFormat::Fst
                                        && token_reader.num_rows() == 1);
                                let dict_budget = DictionaryOpenBudget::new(allowed_for_dict);
                                match TokenSet::load_with_budget(
                                    token_reader,
                                    token_set_format,
                                    Some(&dict_budget),
                                    token_uncompressed,
                                )
                                .await
                                {
                                    Ok(tokens) => Arc::new(tokens),
                                    Err(Error::Backpressure { .. })
                                        if !exclusive_mode && has_reliable_size =>
                                    {
                                        return Result::Ok(
                                            PartitionRemapResult::NeedsExclusiveRetry,
                                        );
                                    }
                                    Err(err) => return Err(err),
                                }
                            } else {
                                Arc::new(TokenSet::load(token_reader, token_set_format).await?)
                            }
                        }
                    };
                    // `existing_token_set` is already subtracted from
                    // `raw_budget_bytes` via `resident_open_bytes`; only
                    // charge `tokens_arc.deep_size_of()` when loaded locally
                    // for this partition.
                    let additional_tokens_bytes = if token_loaded_locally {
                        tokens_arc.deep_size_of()
                    } else {
                        0
                    };
                    let rank_scratch_bytes = TokenSet::remapped_rank_scratch_bytes(
                        removed_token_ids.len(),
                        tokens_arc.len(),
                    );
                    let active_fst_workspace_bytes = if token_set_format == TokenSetFormat::Fst
                        && !removed_token_ids.is_empty()
                    {
                        fst_builder_workspace_bytes(
                            tokens_arc.len().saturating_sub(removed_token_ids.len()),
                            tokens_arc.total_token_bytes(),
                        )
                    } else {
                        0
                    };
                    if strict_memory_limit {
                        let actual_token_phase = additional_tokens_bytes
                            .saturating_add(rank_scratch_bytes)
                            .saturating_add(active_fst_workspace_bytes)
                            .saturating_add(
                                tokens_arc.estimated_remapped_batch_bytes(token_set_format),
                            )
                            .saturating_add(token_writer_retained_bytes)
                            .saturating_add(token_upload_bound);
                        let token_stage_peak = doc_resident_bytes
                            .saturating_add(removed_docs_bytes)
                            .saturating_add(removed_ids_live_bytes)
                            .saturating_add(actual_token_phase)
                            .saturating_add(scratch_overhead_bytes);
                        if token_stage_peak > exclusive_available_budget_bytes {
                            return Err(Error::backpressure(format!(
                                "FTS remap partition {part_id} token rewrite requires \
                                 {token_stage_peak} bytes (additional_tokens={additional_tokens_bytes}, \
                                 remapped_batch={}, upload={token_upload_bound}), exceeding \
                                 strict memory budget of {exclusive_available_budget_bytes} bytes",
                                tokens_arc.estimated_remapped_batch_bytes(token_set_format),
                            )));
                        }
                        if !exclusive_mode && token_stage_peak > reserve_bytes {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                    }
                    // Cap rebuild output to this worker's own reservation in
                    // parallel mode so concurrent workers cannot simultaneously
                    // consume the exclusive segment budget; oversized parallel
                    // rebuilds defer cleanly to exclusive retry.
                    let active_token_budget = if exclusive_mode {
                        exclusive_available_budget_bytes
                    } else {
                        reserve_bytes
                    };
                    let max_token_batch_bytes = if strict_memory_limit {
                        let build_fixed = doc_resident_bytes
                            .saturating_add(removed_docs_bytes)
                            .saturating_add(removed_ids_live_bytes)
                            .saturating_add(rank_scratch_bytes)
                            .saturating_add(active_fst_workspace_bytes)
                            .saturating_add(additional_tokens_bytes)
                            .saturating_add(scratch_overhead_bytes);
                        if build_fixed > active_token_budget {
                            if !exclusive_mode {
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            return Err(Error::backpressure(format!(
                                "FTS remap partition {part_id} token rebuild fixed working set \
                                 requires {build_fixed} bytes (additional_tokens={additional_tokens_bytes}, \
                                 rank_scratch={rank_scratch_bytes}), exceeding strict memory \
                                 budget of {exclusive_available_budget_bytes} bytes"
                            )));
                        }
                        Some(active_token_budget - build_fixed)
                    } else {
                        None
                    };
                    let token_batch = match spawn_cpu(move || {
                        tokens_arc.to_remapped_batch_with_budget(
                            &removed_token_ids,
                            token_set_format,
                            max_token_batch_bytes,
                        )
                    })
                    .await
                    {
                        Ok(batch) => batch,
                        Err(Error::Backpressure { .. }) if !exclusive_mode => {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        Err(err) => return Err(err),
                    };
                    let mut serialize_token_and_doc_writes = serialize_token_and_doc_writes;
                    let mut token_write_overlap_bytes = 0usize;
                    if strict_memory_limit {
                        let actual_batch_bytes = token_batch.get_array_memory_size();
                        let actual_token_upload_bound = index_file_write_upload_bound_bytes(
                            write_store,
                            Some((actual_batch_bytes as u64).saturating_add(4096)),
                        );
                        token_write_overlap_bytes = actual_batch_bytes
                            .saturating_add(token_writer_retained_bytes)
                            .saturating_add(actual_token_upload_bound);
                        let actual_write_peak = doc_resident_bytes
                            .saturating_add(removed_docs_bytes)
                            .saturating_add(token_write_overlap_bytes)
                            .saturating_add(scratch_overhead_bytes);
                        if actual_write_peak > exclusive_available_budget_bytes {
                            return Err(Error::backpressure(format!(
                                "FTS remap partition {part_id} rebuilt token write requires \
                                 {actual_write_peak} bytes (batch={actual_batch_bytes}, \
                                 upload={actual_token_upload_bound}), exceeding strict memory \
                                 budget of {exclusive_available_budget_bytes} bytes"
                            )));
                        }
                        if !exclusive_mode && actual_write_peak > reserve_bytes {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        // Rebuilt FST output can grow beyond source file size;
                        // serialize token and doc writes when overlapping them
                        // would exceed the active budget.
                        let overlap_peak = actual_write_peak
                            .saturating_add(doc_write_phase_bytes)
                            .saturating_add(covering_bytes)
                            .saturating_add(doc_upload_bound);
                        let active_limit = if exclusive_mode {
                            exclusive_available_budget_bytes
                        } else {
                            reserve_bytes
                        };
                        if overlap_peak > active_limit {
                            serialize_token_and_doc_writes = true;
                        }
                    }
                    let write_tokens = async {
                        let mut token_writer = write_store
                            .new_index_file(&token_src, token_batch.schema())
                            .await?;
                        token_writer.write_record_batch(token_batch).await?;
                        token_writer.finish().await
                    };
                    let stream_doc_phase_budget = if exclusive_mode {
                        exclusive_available_budget_bytes
                    } else {
                        reserve_bytes
                    };
                    let strict_stream_covering_read_budget = strict_memory_limit.then(|| {
                        let concurrent_tokens = if serialize_token_and_doc_writes {
                            0
                        } else {
                            token_write_overlap_bytes
                        };
                        stream_doc_phase_budget.saturating_sub(
                            doc_resident_bytes
                                .saturating_add(removed_docs_bytes)
                                .saturating_add(doc_writer_retained_bytes)
                                .saturating_add(doc_upload_bound)
                                .saturating_add(concurrent_tokens),
                        )
                    });
                    let carried = (!covered.is_empty()).then(|| RemappedColumns {
                        reader: doc_reader.clone(),
                        src_store: src_store.as_ref(),
                        doc_path: &doc_src,
                        cached_meta: doc_cached_meta.clone(),
                        fields: covered,
                        removed: removed_arc.as_slice(),
                        batch_bytes: covering_read_bytes,
                        strict_read_budget_bytes: strict_stream_covering_read_budget,
                    });
                    let (token_file, doc_file) = if serialize_token_and_doc_writes {
                        let token_file = write_tokens.await?;
                        let doc_file = match InnerBuilder::write_docs_inner(
                            part_id,
                            docs_arc.identity_column(),
                            write_store,
                            docs_arc.as_ref(),
                            &doc_src,
                            carried,
                            None,
                        )
                        .await
                        {
                            Ok(file) => file,
                            Err(Error::Backpressure { .. })
                                if !exclusive_mode
                                    && reserve_bytes < exclusive_available_budget_bytes =>
                            {
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            Err(err) => return Err(err),
                        };
                        (token_file, doc_file)
                    } else {
                        match tokio::try_join!(
                            write_tokens,
                            InnerBuilder::write_docs_inner(
                                part_id,
                                docs_arc.identity_column(),
                                write_store,
                                docs_arc.as_ref(),
                                &doc_src,
                                carried,
                                None,
                            ),
                        ) {
                            Ok(pair) => pair,
                            Err(Error::Backpressure { .. })
                                if !exclusive_mode
                                    && reserve_bytes < exclusive_available_budget_bytes =>
                            {
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            Err(err) => return Err(err),
                        }
                    };
                    return Result::Ok(PartitionRemapResult::Done(vec![
                        posting_file,
                        token_file,
                        doc_file,
                    ]));
                }

                // Fallback: legacy V1 or LegacyPerDoc positions.
                drop(docs);
                drop(removed);
                drop(posting_reader_raw);
                let fallback_active_budget = if exclusive_mode {
                    exclusive_available_budget_bytes
                } else {
                    reserve_bytes
                };
                let fallback_dict_budget =
                    strict_memory_limit.then(|| DictionaryOpenBudget::new(fallback_active_budget));
                let part = match InvertedPartition::load_with_dictionary_budget(
                    src_store.clone(),
                    part_id,
                    None,
                    &LanceCache::no_cache(),
                    token_set_format,
                    fallback_dict_budget.as_ref(),
                )
                .await
                {
                    Ok(part) => part,
                    Err(Error::Backpressure { .. })
                        if !exclusive_mode && reserve_bytes < exclusive_available_budget_bytes =>
                    {
                        return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                    }
                    Err(err) => return Err(err),
                };
                let format_version = part.remap_format(segment_format, segment_block_size)?;
                let mut builder = match part
                    .into_builder_for_format_with_budget(
                        format_version,
                        strict_memory_limit.then_some(fallback_active_budget),
                    )
                    .await
                {
                    Ok(builder) => builder,
                    Err(Error::Backpressure { .. })
                        if !exclusive_mode && reserve_bytes < exclusive_available_budget_bytes =>
                    {
                        return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                    }
                    Err(err) => return Err(err),
                };
                let (removed, _) = builder.docs.remap_streaming_with_changed(mapping).await?;
                if strict_memory_limit && !removed.is_empty() {
                    let tokens_bytes = builder.tokens.memory_size();
                    let posting_lists_vec_bytes = builder
                        .posting_lists
                        .capacity()
                        .saturating_mul(std::mem::size_of::<PostingListBuilder>());
                    let posting_lists_heap_bytes =
                        builder.posting_lists.iter().fold(0usize, |acc, pb| {
                            acc.saturating_add(usize::try_from(pb.size()).unwrap_or(usize::MAX))
                        });
                    let removed_cap_bytes = removed
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>());
                    let builder_live_bytes = tokens_bytes
                        .saturating_add(builder.docs.deep_size_of())
                        .saturating_add(posting_lists_vec_bytes)
                        .saturating_add(posting_lists_heap_bytes)
                        .saturating_add(removed_cap_bytes)
                        .saturating_add(builder.posting_lists.len().saturating_mul(4));
                    // `TokenDictionary::remap` rebuilds a second dictionary of
                    // surviving tokens while the original dictionary stays live.
                    let mut max_remap_peak = builder_live_bytes.saturating_add(tokens_bytes);
                    for pb in &builder.posting_lists {
                        let pb_size = usize::try_from(pb.size()).unwrap_or(usize::MAX);
                        let scratch =
                            usize::try_from(pb.merge_scratch_bytes()?).unwrap_or(usize::MAX);
                        max_remap_peak = max_remap_peak.max(
                            builder_live_bytes
                                .saturating_add(pb_size)
                                .saturating_add(scratch),
                        );
                    }
                    if max_remap_peak > fallback_active_budget {
                        if !exclusive_mode && reserve_bytes < exclusive_available_budget_bytes {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        return Err(Error::backpressure(format!(
                            "FTS legacy partition {part_id} posting remap requires \
                             {max_remap_peak} bytes (live={builder_live_bytes}), exceeding \
                             strict budget {fallback_active_budget} bytes"
                        )));
                    }
                }
                let (mut builder, mut removed) = spawn_cpu(move || {
                    builder.remove_docs_from_posting_lists(&removed);
                    Result::Ok((builder, removed))
                })
                .await?;
                if covered.is_empty() {
                    removed.clear();
                    removed.shrink_to_fit();
                }
                let retained_removed_bytes = removed
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>());
                let schema = inverted_list_schema_for_version_with_block_size(
                    builder.with_position,
                    builder.format_version,
                    builder.block_size,
                );
                let mut write_options = policy.write_options;
                if serialize_token_and_doc_writes || strict_memory_limit {
                    write_options.sequential_writes = true;
                }
                if strict_memory_limit {
                    write_options.posting_batch_bytes = posting_batch_bytes;
                    write_options.write_queue_size = write_queue_size;
                    let docs_bytes = builder.docs.deep_size_of();
                    let tokens_bytes = builder.tokens.memory_size();
                    let posting_lists_vec_bytes = builder
                        .posting_lists
                        .capacity()
                        .saturating_mul(std::mem::size_of::<PostingListBuilder>());
                    let mut post_remap_posting_heap = 0usize;
                    let mut max_single_pb_size = 0usize;
                    let mut max_pb_scratch = 0usize;
                    for pb in &builder.posting_lists {
                        let pb_size = usize::try_from(pb.size()).unwrap_or(usize::MAX);
                        post_remap_posting_heap = post_remap_posting_heap.saturating_add(pb_size);
                        max_single_pb_size = max_single_pb_size.max(pb_size);
                        let scratch =
                            usize::try_from(pb.merge_scratch_bytes()?).unwrap_or(usize::MAX);
                        max_pb_scratch = max_pb_scratch.max(scratch);
                    }
                    let posting_batch_bound =
                        if builder.format_version.uses_shared_position_stream() {
                            output_pipeline_bytes.max(
                                max_single_pb_size
                                    .saturating_mul(write_queue_size.saturating_add(2)),
                            )
                        } else {
                            post_remap_posting_heap.saturating_mul(2)
                        };
                    let phase1_postings = docs_bytes
                        .saturating_add(retained_removed_bytes)
                        .saturating_add(tokens_bytes)
                        .saturating_add(posting_lists_vec_bytes)
                        .saturating_add(post_remap_posting_heap)
                        .saturating_add(max_pb_scratch)
                        .saturating_add(posting_batch_bound)
                        .saturating_add(writer_retained_bytes)
                        .saturating_add(posting_upload_bound);
                    let dict_fst_workspace = if token_set_format == TokenSetFormat::Fst {
                        fst_builder_workspace_bytes(builder.tokens.len(), tokens_bytes)
                    } else {
                        0
                    };
                    let dict_write_phase = tokens_bytes
                        .saturating_add(dict_fst_workspace)
                        .saturating_add(token_writer_retained_bytes);
                    let phase2_tokens = docs_bytes
                        .saturating_add(retained_removed_bytes)
                        .saturating_add(tokens_bytes)
                        .saturating_add(token_phase_bytes.max(dict_write_phase))
                        .saturating_add(token_upload_bound);
                    let fallback_doc_batch = if covered.is_empty() {
                        estimate_doc_write_batch_bytes(write_store, &builder.docs, doc_row_bytes)
                    } else {
                        0
                    };
                    let phase3_docs = docs_bytes
                        .saturating_add(retained_removed_bytes)
                        .saturating_add(fallback_doc_batch)
                        .saturating_add(doc_writer_retained_bytes)
                        .saturating_add(doc_upload_bound);
                    let write_peak = phase1_postings.max(phase2_tokens).max(phase3_docs);
                    if write_peak > fallback_active_budget {
                        if !exclusive_mode && reserve_bytes < exclusive_available_budget_bytes {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        return Err(Error::backpressure(format!(
                            "FTS legacy partition {part_id} write requires {write_peak} bytes \
                             (postings={phase1_postings}, tokens={phase2_tokens}, \
                             docs={phase3_docs}), exceeding strict budget \
                             {fallback_active_budget} bytes"
                        )));
                    }
                }
                let carried = (!covered.is_empty()).then(|| RemappedColumns {
                    reader: doc_reader,
                    src_store: src_store.as_ref(),
                    doc_path: &doc_src,
                    cached_meta: doc_cached_meta,
                    fields: covered,
                    removed: &removed,
                    batch_bytes: covering_read_bytes,
                    strict_read_budget_bytes: strict_memory_limit.then(|| {
                        fallback_active_budget.saturating_sub(
                            builder
                                .docs
                                .deep_size_of()
                                .saturating_add(retained_removed_bytes)
                                .saturating_add(doc_writer_retained_bytes)
                                .saturating_add(doc_upload_bound),
                        )
                    }),
                });
                let files = match builder
                    .write_with_schema_and_options(
                        write_store,
                        schema,
                        write_options,
                        carried,
                        None,
                    )
                    .await
                {
                    Ok(files) => files,
                    Err(Error::Backpressure { .. })
                        if !exclusive_mode && reserve_bytes < exclusive_available_budget_bytes =>
                    {
                        return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                    }
                    Err(err) => return Err(err),
                };
                Result::Ok(PartitionRemapResult::Done(files))
            }
        };

        let mut completed: Vec<Option<Vec<IndexFile>>> = vec![None; self.partitions.len()];
        let mut deferred_exclusive: Vec<(usize, u64)> = Vec::new();

        {
            let mut stream =
                futures::stream::iter(self.partitions.iter().copied().enumerate().map(
                    |(idx, part_id)| {
                        let fut = run_partition(part_id, initial_exclusive);
                        async move { Result::Ok((idx, part_id, fut.await?)) }
                    },
                ))
                .buffer_unordered(max_concurrency);

            while let Some(res) = stream.next().await {
                match res {
                    Ok((idx, _, PartitionRemapResult::Done(part_files))) => {
                        completed[idx] = Some(part_files);
                    }
                    Ok((idx, part_id, PartitionRemapResult::NeedsExclusiveRetry)) => {
                        deferred_exclusive.push((idx, part_id));
                    }
                    Err(err) => {
                        cancel_siblings.store(true, std::sync::atomic::Ordering::Release);
                        budget_semaphore.close();
                        drop(stream);
                        return Err(err);
                    }
                }
            }
        }

        // Second pass: run any deferred oversized partitions sequentially with
        // 0 concurrent peers so 100% of available_budget_bytes is available
        // without nested semaphore acquisition or deadlock.
        for (idx, part_id) in deferred_exclusive {
            match run_partition(part_id, true).await? {
                PartitionRemapResult::Done(part_files) => {
                    completed[idx] = Some(part_files);
                }
                PartitionRemapResult::NeedsExclusiveRetry => {
                    return Err(Error::internal(format!(
                        "exclusive FTS remap retry for partition {part_id} requested another retry"
                    )));
                }
            }
        }

        let mut files = Vec::new();
        for part_files in completed {
            files.extend(part_files.expect("every partition must complete"));
        }
        files.push(self.write_metadata(dest_store, &self.partitions).await?);
        Ok(files)
    }

    /// Partitions to rewrite at once, within the compute limit (including a
    /// caller's `with_compute_concurrency`). Each in-flight rewrite holds a
    /// decoded partition with its translation map and write buffers, so the
    /// finalize memory budget limits how many run; a policy that writes
    /// sequentially keeps remap sequential. Sizing is best-effort: a layout it
    /// cannot measure remaps one at a time.
    #[cfg(test)]
    async fn remap_concurrency(
        &self,
        src_store: &Arc<dyn IndexStore>,
        policy: &FtsBuildMemoryPolicy,
    ) -> usize {
        if policy.write_options.sequential_writes {
            return 1;
        }
        let max_partitions = get_num_compute_intensive_cpus().min(self.partitions.len());
        if max_partitions <= 1 {
            return 1;
        }
        let sizes = src_store
            .list_files_with_sizes()
            .await
            .and_then(|files| partition_file_sizes(&self.partitions, &files));
        match sizes {
            Ok(sizes) => remap_concurrency(
                max_partitions,
                finalize_budget_bytes(&self.params, policy.worker_memory_limit_bytes),
                // Merging holds two inputs where a rewrite holds one, so its
                // measured working set bounds a rewrite conservatively.
                estimated_merge_working_set_bytes(
                    sizes
                        .iter()
                        .map(|partition| partition.stored_bytes)
                        .max()
                        .unwrap_or(0),
                ),
            ),
            Err(error) => {
                log::debug!("remapping one partition at a time: {error}");
                1
            }
        }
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
        self.write_with_packed_partitions(dest_store, files, options, &empty)
            .await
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
        let policy = resolve_build_memory_policy(&self.params, resolve_num_workers(&self.params));
        let memory_limit_bytes = policy.worker_memory_limit_bytes;
        let total_budget_bytes = finalize_budget_bytes(&self.params, memory_limit_bytes);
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
                && self.params.memory_limit_mb.is_none()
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
        self.posting_lists = posting_lists;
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
        for (token_id, token) in tokens.iter() {
            token_id_map[token_id as usize] = self.tokens.get_or_add(token);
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

        let mut scratch = super::index::PostingMergeScratch::default();
        for (token_id, posting_list) in posting_lists.into_iter().enumerate() {
            if posting_list.is_empty() {
                continue;
            }
            let new_token_id = token_id_map[token_id];
            debug_assert_ne!(new_token_id, u32::MAX);
            let merged_posting = &mut self.posting_lists[new_token_id as usize];
            merged_posting.append_from(posting_list, doc_id_offset, &mut scratch)?;
        }

        Ok(())
    }

    fn memory_size(&self) -> u64 {
        let posting_lists_overhead =
            self.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>();
        let posting_lists_size: u64 = self
            .posting_lists
            .iter()
            .map(|posting| posting.size())
            .sum();
        (self.tokens.memory_size() + self.docs.memory_size() + posting_lists_overhead) as u64
            + posting_lists_size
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
        let schema = inverted_list_schema_for_version_with_block_size(
            self.with_position,
            self.format_version,
            self.block_size,
        );
        self.write_with_schema_and_options(store, schema, write_options, None, None)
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
        let id = self.id;
        let with_position = self.with_position;
        let format_version = self.format_version;
        let token_set_format = self.token_set_format;
        let identity_column = self.identity_column;
        let docs = Arc::new(std::mem::take(&mut self.docs));
        let posting_lists = std::mem::take(&mut self.posting_lists);
        let tokens = std::mem::take(&mut self.tokens);
        let posting_path = posting_file_path(id);
        let token_path = token_file_path(id);
        let doc_path = doc_file_path(id);
        if write_options.sequential_writes {
            // Pre-validate strict carried covering read budgets before
            // overwriting postings or tokens so a rejection never leaves a
            // same-store destination with mismatched files.
            if let Some(carried_ref) = carried.as_ref() {
                validate_remapped_docs_read_budget(&docs, identity_column, carried_ref).await?;
            }
            let posting_file = Self::write_posting_lists_inner(
                id,
                with_position,
                format_version,
                posting_lists,
                store,
                docs.clone(),
                &posting_path,
                schema,
                write_options,
            )
            .await?;
            let token_file =
                Self::write_tokens_inner(id, token_set_format, tokens, store, &token_path).await?;
            let doc_file = Self::write_docs_inner(
                id,
                identity_column,
                store,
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
            store,
            docs.clone(),
            &posting_path,
            schema,
            write_options,
        );
        let tokens = Self::write_tokens_inner(id, token_set_format, tokens, store, &token_path);
        let documents = Self::write_docs_inner(
            id,
            identity_column,
            store,
            &docs,
            &doc_path,
            carried,
            max_covering_row_bytes,
        );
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
                let encode_started = Instant::now();
                // Build the next batch on the CPU pool. The builder and the
                // remaining posting lists are moved in and handed back so state
                // persists across batches.
                let (next_builder, next_posting_lists, batch) = spawn_cpu(move || {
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
    ) -> Result<IndexFile> {
        log::info!("writing tokens of partition {}", id);
        // Sorting the tokens and building the FST takes seconds for a partition
        // with millions of tokens. Tail partitions are written concurrently from
        // one task, so doing it inline would serialize all of them.
        let batch = spawn_cpu(move || tokens.to_batch(token_set_format)).await?;
        let mut writer = store.new_index_file(path, batch.schema()).await?;
        writer.write_record_batch(batch).await?;
        writer.finish().await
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
            return write_remapped_docs(store, path, docs, identity_column, carried).await;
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

fn estimate_carried_covering_upload_bound(
    write_store: &dyn IndexStore,
    doc_schema: &lance_core::datatypes::Schema,
    surviving_docs: u64,
    doc_row_bytes: usize,
    covered: &[i32],
    src_doc_file_bytes: Option<u64>,
) -> usize {
    let surviving_resident = surviving_docs.saturating_mul(doc_row_bytes as u64);
    let base_bytes = src_doc_file_bytes.unwrap_or(0).max(surviving_resident);
    let Some(carried) = super::covering_document_fields(doc_schema, covered) else {
        return index_file_write_upload_bound_bytes(write_store, Some(base_bytes));
    };
    let fixed_extra_row_bytes: Option<usize> = carried.values().try_fold(0usize, |acc, field| {
        acc.checked_add(fixed_data_type_width(&field.data_type())?)
    });
    match fixed_extra_row_bytes {
        Some(extra_per_row) => {
            let est_output = base_bytes.max(
                surviving_resident
                    .saturating_add(surviving_docs.saturating_mul(extra_per_row as u64)),
            );
            index_file_write_upload_bound_bytes(write_store, Some(est_output))
        }
        None => index_file_write_unknown_covering_upload_bound_bytes(write_store, base_bytes),
    }
}

fn estimate_doc_write_batch_bytes_for_rows(
    dest_store: &dyn IndexStore,
    identity_column: &str,
    coord_rank: usize,
    doc_rows: usize,
    doc_row_bytes: usize,
    fail_closed_on_variable_width: bool,
) -> usize {
    if doc_rows == 0 {
        return 0;
    }
    if let Some((doc_cols, budget)) = document_columns(dest_store) {
        let base_schema = DocSet::batch_schema_for(identity_column, coord_rank);
        let full_schema = doc_cols.schema(&base_schema);
        let batch_rows = memory::covering_batch_rows(&full_schema, budget).min(doc_rows);
        let fixed_extra_row_bytes: Option<usize> = full_schema
            .fields
            .iter()
            .skip(base_schema.fields.len())
            .try_fold(0usize, |acc, field| {
                acc.checked_add(fixed_data_type_width(field.data_type())?)
            });
        match fixed_extra_row_bytes {
            Some(extra_per_row) => batch_rows.saturating_mul(
                doc_row_bytes
                    .saturating_mul(2)
                    .saturating_add(extra_per_row),
            ),
            // Dataset covering gathers (`FtsDocumentColumns::append`) have no
            // per-row byte cap on variable-width columns; fail closed under
            // strict memory accounting.
            None if fail_closed_on_variable_width => usize::MAX,
            None => doc_rows.min(65_536).saturating_mul(doc_row_bytes),
        }
    } else {
        doc_rows.min(65_536).saturating_mul(doc_row_bytes)
    }
}

pub(super) fn estimate_doc_write_batch_bytes(
    dest_store: &dyn IndexStore,
    docs: &DocSet,
    doc_row_bytes: usize,
) -> usize {
    estimate_doc_write_batch_bytes_for_rows(
        dest_store,
        docs.identity_column(),
        docs.coord_rank(),
        docs.len(),
        doc_row_bytes,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_doc_write_upload_bound_for_rows(
    write_store: &dyn IndexStore,
    identity_column: &str,
    coord_rank: usize,
    surviving_docs_count: usize,
    doc_schema: Option<&lance_core::datatypes::Schema>,
    doc_row_bytes: usize,
    covered: &[i32],
    src_doc_file_bytes: Option<u64>,
    doc_format_may_expand: bool,
) -> usize {
    if doc_format_may_expand {
        return index_file_write_upload_bound_bytes(write_store, None);
    }
    let surviving_docs = surviving_docs_count as u64;
    let surviving_resident = surviving_docs_count.saturating_mul(doc_row_bytes) as u64;
    if covered.is_empty()
        && let Some((doc_cols, _)) = document_columns(write_store)
    {
        let base_schema = DocSet::batch_schema_for(identity_column, coord_rank);
        let full_schema = doc_cols.schema(&base_schema);
        let fixed_extra_row_bytes: Option<usize> = full_schema
            .fields
            .iter()
            .skip(base_schema.fields.len())
            .try_fold(0usize, |acc, field| {
                acc.checked_add(fixed_data_type_width(field.data_type())?)
            });
        let base_bytes = src_doc_file_bytes.unwrap_or(0).max(surviving_resident);
        match fixed_extra_row_bytes {
            Some(extra_per_row) => {
                let est_output =
                    base_bytes.saturating_add(surviving_docs.saturating_mul(extra_per_row as u64));
                index_file_write_upload_bound_bytes(write_store, Some(est_output))
            }
            None => index_file_write_unknown_covering_upload_bound_bytes(write_store, base_bytes),
        }
    } else if !covered.is_empty() {
        match doc_schema {
            Some(schema) => estimate_carried_covering_upload_bound(
                write_store,
                schema,
                surviving_docs,
                doc_row_bytes,
                covered,
                src_doc_file_bytes,
            ),
            None => index_file_write_unknown_covering_upload_bound_bytes(
                write_store,
                src_doc_file_bytes.unwrap_or(0).max(surviving_resident),
            ),
        }
    } else {
        let doc_output_size = Some(src_doc_file_bytes.unwrap_or(0).max(surviving_resident));
        index_file_write_upload_bound_bytes(write_store, doc_output_size)
    }
}

pub(super) fn estimate_doc_write_upload_bound(
    write_store: &dyn IndexStore,
    docs: &DocSet,
    doc_schema: Option<&lance_core::datatypes::Schema>,
    doc_row_bytes: usize,
    covered: &[i32],
    src_doc_file_bytes: Option<u64>,
    doc_format_may_expand: bool,
) -> usize {
    estimate_doc_write_upload_bound_for_rows(
        write_store,
        docs.identity_column(),
        docs.coord_rank(),
        docs.len(),
        doc_schema,
        doc_row_bytes,
        covered,
        src_doc_file_bytes,
        doc_format_may_expand,
    )
}

fn fixed_data_type_width(dt: &arrow_schema::DataType) -> Option<usize> {
    if let Some(width) = dt.primitive_width() {
        return Some(width);
    }
    match dt {
        arrow_schema::DataType::Null => Some(0),
        arrow_schema::DataType::Boolean => Some(1),
        arrow_schema::DataType::FixedSizeBinary(len) => usize::try_from(*len).ok(),
        arrow_schema::DataType::FixedSizeList(field, len) => {
            let elem = fixed_data_type_width(field.data_type())?;
            let count = usize::try_from(*len).ok()?;
            elem.checked_mul(count)
        }
        arrow_schema::DataType::Struct(fields) => fields.iter().try_fold(0usize, |acc, f| {
            acc.checked_add(fixed_data_type_width(f.data_type())?)
        }),
        _ => None,
    }
}

fn document_columns(store: &dyn IndexStore) -> Option<(&dyn FtsDocumentColumns, Option<u64>)> {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .and_then(|store| store.fts_document_columns())
}

/// The caller verified that every document keeps its original identity and ordinal.
async fn refresh_covering_documents(
    reader: &dyn crate::scalar::IndexReader,
    identity: &'static str,
    (columns, budget): (&dyn FtsDocumentColumns, Option<u64>),
    store: &dyn IndexStore,
    path: &str,
) -> Result<IndexFile> {
    let mut projection = vec![identity, NUM_TOKEN_COL];
    projection.extend(
        super::stored_document_coordinates(reader.schema())
            .iter()
            .map(|field| field.name.as_str()),
    );
    let scoring = Schema::from(&reader.schema().project(&projection)?);
    // Start with fresh metadata so a previous snapshot cannot be attributed to new values.
    let schema = columns.schema(&Schema::new(scoring.fields));
    let mut writer = store.new_index_file(path, schema.clone()).await?;
    let batch_rows = memory::covering_batch_rows(&schema, budget);
    for offset in (0..reader.num_rows()).step_by(batch_rows) {
        let end = (offset + batch_rows).min(reader.num_rows());
        let batch = reader.read_range(offset..end, Some(&projection)).await?;
        writer
            .write_record_batch(columns.append(batch, schema.clone()).await?)
            .await?;
    }
    // Token counts are unchanged. A source without the optional total still supports lazy stats.
    let total_key = super::documents::TOTAL_TOKENS_KEY;
    let metadata = reader
        .schema()
        .metadata
        .get(total_key)
        .map(|total| (total_key.to_owned(), total.clone()))
        .into_iter()
        .collect();
    writer.finish_with_metadata(metadata).await
}

/// Check whether an existing token file matches the target `TokenSetFormat`
/// schema so zero-delete partitions can copy `tokens.lance` verbatim.
fn token_schema_matches_format(
    reader: &dyn crate::scalar::IndexReader,
    format: TokenSetFormat,
) -> bool {
    let schema = reader.schema();
    match format {
        TokenSetFormat::Fst => {
            schema.field(TOKEN_FST_BYTES_COL).is_some()
                && schema.field(TOKEN_NEXT_ID_COL).is_some()
                && schema.field(TOKEN_TOTAL_LENGTH_COL).is_some()
        }
        TokenSetFormat::Arrow => {
            schema.field(TOKEN_COL).is_some() && schema.field(TOKEN_ID_COL).is_some()
        }
    }
}

/// Check whether an existing `docs.lance` file matches the target output doc
/// schema (identity column, list-element coordinates, covering fields, and
/// `total_tokens` metadata) so unchanged partitions can copy `docs.lance`
/// verbatim without reading or rewriting document rows.
fn doc_schema_matches_for_copy(
    reader: &dyn crate::scalar::IndexReader,
    dest_store: &dyn IndexStore,
    docs: &DocSet,
    covered: &[i32],
) -> bool {
    if document_columns(dest_store).is_some() {
        return false;
    }
    let schema = reader.schema();
    if !schema
        .metadata
        .contains_key(super::documents::TOTAL_TOKENS_KEY)
    {
        return false;
    }
    let expected_base_fields = 2 + docs.coordinate_rank();
    if covered.is_empty() {
        return schema.fields.len() == expected_base_fields
            && !schema.metadata.contains_key("covering_field_ids")
            && !schema.metadata.contains_key(super::COVERING_SOURCE);
    }
    let declared = super::covering_document_fields(schema, covered).unwrap_or_default();
    let present: Vec<String> = covered
        .iter()
        .filter(|id| declared.contains_key(id))
        .map(|id| id.to_string())
        .collect();
    if present.is_empty() {
        schema.fields.len() == expected_base_fields
            && !schema.metadata.contains_key("covering_field_ids")
    } else {
        schema.fields.len() == expected_base_fields + present.len()
            && schema
                .metadata
                .get("covering_field_ids")
                .map(|v| v.as_str())
                == Some(present.join(",").as_str())
    }
}

/// Partitions a remap may rewrite at once: up to `max_partitions`, while the
/// largest one's estimated working set fits the budget. At least one, so a
/// partition larger than the budget still makes progress.
#[cfg(test)]
fn remap_concurrency(
    max_partitions: usize,
    budget_bytes: u64,
    largest_working_set_bytes: u64,
) -> usize {
    let by_memory = budget_bytes / largest_working_set_bytes.max(1);
    max_partitions
        .min(usize::try_from(by_memory).unwrap_or(usize::MAX))
        .max(1)
}

pub(super) struct RemappedColumns<'a> {
    reader: Arc<dyn crate::scalar::IndexReader>,
    src_store: &'a dyn IndexStore,
    doc_path: &'a str,
    cached_meta: Option<std::sync::Weak<lance_file::reader::CachedFileMetadata>>,
    removed: &'a [u32],
    fields: &'a [i32],
    batch_bytes: Option<u64>,
    strict_read_budget_bytes: Option<usize>,
}

async fn validate_remapped_docs_read_budget(
    docs: &DocSet,
    identity_column: &'static str,
    carried: &RemappedColumns<'_>,
) -> Result<()> {
    let Some(strict_budget) = carried.strict_read_budget_bytes else {
        return Ok(());
    };
    if carried.reader.num_rows() != docs.len() + carried.removed.len() {
        return Err(Error::index(
            "FTS remap document and posting populations differ",
        ));
    }
    let cached_meta = carried.cached_meta.clone().or_else(|| {
        crate::scalar::lance_format::opened_index_file_metadata(carried.src_store, carried.doc_path)
    });
    let base_schema = docs.batch_schema(identity_column);
    let declared = super::covering_document_fields(carried.reader.schema(), carried.fields)
        .unwrap_or_default();
    let mut out_fields = base_schema.fields.to_vec();
    let mut variable_names = Vec::new();
    let mut fixed_width_row_bytes = 0usize;
    let mut has_covering = false;
    for id in carried.fields {
        if let Some(&field) = declared.get(id) {
            has_covering = true;
            let arrow_field = arrow_schema::Field::from(field);
            match fixed_data_type_width(arrow_field.data_type()) {
                Some(width) => {
                    fixed_width_row_bytes = fixed_width_row_bytes.saturating_add(width);
                }
                None => {
                    variable_names.push(field.name.as_str());
                }
            }
            out_fields.push(Arc::new(arrow_field));
        }
    }
    if !has_covering {
        return Ok(());
    }
    let schema = Arc::new(Schema::new_with_metadata(
        out_fields,
        base_schema.metadata.clone(),
    ));
    let base_row_bytes = 8usize
        .saturating_add(4usize)
        .saturating_add(docs.coord_rank().saturating_mul(4));
    let batch_rows = memory::covering_batch_rows(&schema, carried.batch_bytes);
    let mut output_offset = 0usize;
    let mut discarded = carried.removed.iter().copied().peekable();
    for start in (0..carried.reader.num_rows()).step_by(batch_rows) {
        let end = (start + batch_rows).min(carried.reader.num_rows());
        let mut count = 0usize;
        for ordinal in start..end {
            if discarded.next_if_eq(&(ordinal as u32)).is_none() {
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let fixed_read_bytes = (end - start).saturating_mul(fixed_width_row_bytes);
        let fixed_filter_bytes = if count < (end - start) {
            count.saturating_mul(fixed_width_row_bytes)
        } else {
            0
        };
        let min_known_bytes = count
            .saturating_mul(base_row_bytes)
            .saturating_add(fixed_read_bytes)
            .saturating_add(fixed_filter_bytes);
        if min_known_bytes > strict_budget {
            return Err(Error::backpressure(format!(
                "FTS carried covering batch rows {start}..{end} requires at least \
                 {min_known_bytes} bytes (fixed_read={fixed_read_bytes}, \
                 fixed_filter={fixed_filter_bytes}), exceeding strict memory budget \
                 {strict_budget} bytes"
            )));
        }
        // Compute exact Arrow base-batch memory size (including alignment and
        // `ArrayData` overhead) so pre-validation matches `write_remapped_docs`
        // byte-for-byte.
        let base_batch =
            docs.to_batch_range(identity_column, output_offset..output_offset + count)?;
        let base_batch_bytes = base_batch
            .columns()
            .iter()
            .map(|c| c.get_array_memory_size())
            .sum::<usize>();
        drop(base_batch);
        output_offset += count;
        let known_batch_bytes = base_batch_bytes
            .saturating_add(fixed_read_bytes)
            .saturating_add(fixed_filter_bytes);
        if known_batch_bytes > strict_budget {
            return Err(Error::backpressure(format!(
                "FTS carried covering batch rows {start}..{end} requires \
                 {known_batch_bytes} bytes (base={base_batch_bytes}, \
                 fixed_read={fixed_read_bytes}, fixed_filter={fixed_filter_bytes}), \
                 exceeding strict memory budget {strict_budget} bytes"
            )));
        }
        if !variable_names.is_empty() {
            let remaining = strict_budget.saturating_sub(known_batch_bytes);
            crate::scalar::lance_format::check_index_file_variable_read_budget(
                carried.src_store,
                carried.doc_path,
                carried.reader.as_ref(),
                &variable_names,
                start..end,
                remaining,
                count < (end - start),
                cached_meta.as_ref(),
            )
            .await?;
        }
    }
    Ok(())
}

/// The same removed ordinals that compact the postings compact their values.
/// Read in bounded source ranges, so gaps never cause a whole payload to load.
async fn write_remapped_docs(
    store: &dyn IndexStore,
    path: &str,
    docs: &DocSet,
    identity_column: &'static str,
    carried: RemappedColumns<'_>,
) -> Result<IndexFile> {
    if carried.reader.num_rows() != docs.len() + carried.removed.len() {
        return Err(Error::index(
            "FTS remap document and posting populations differ",
        ));
    }
    // Pre-validate strict covering budgets using the live `doc_reader`
    // metadata snapshot BEFORE `store.new_index_file` evicts any same-path
    // metadata entry or opens a destination writer on same-store remap.
    validate_remapped_docs_read_budget(docs, identity_column, &carried).await?;
    let RemappedColumns {
        reader,
        src_store,
        doc_path,
        cached_meta,
        removed,
        fields,
        batch_bytes,
        strict_read_budget_bytes,
    } = carried;
    let cached_meta = cached_meta
        .or_else(|| crate::scalar::lance_format::opened_index_file_metadata(src_store, doc_path));
    let total_tokens = docs.total_tokens_num();
    let base_schema = docs.batch_schema(identity_column);
    let declared = super::covering_document_fields(reader.schema(), fields).unwrap_or_default();
    let mut out_fields = base_schema.fields.to_vec();
    let mut present = Vec::new();
    let mut names = Vec::new();
    let mut variable_names = Vec::new();
    let mut fixed_width_row_bytes = 0usize;
    for id in fields {
        if let Some(&field) = declared.get(id) {
            let arrow_field = arrow_schema::Field::from(field);
            match fixed_data_type_width(arrow_field.data_type()) {
                Some(width) => {
                    fixed_width_row_bytes = fixed_width_row_bytes.saturating_add(width);
                }
                None => {
                    variable_names.push(field.name.as_str());
                }
            }
            out_fields.push(Arc::new(arrow_field));
            present.push(id.to_string());
            names.push(field.name.as_str());
        }
    }
    let mut metadata = base_schema.metadata.clone();
    if !present.is_empty() {
        metadata.insert("covering_field_ids".to_string(), present.join(","));
        if let Some(source) = reader.schema().metadata.get(super::COVERING_SOURCE) {
            metadata.insert(super::COVERING_SOURCE.into(), source.clone());
        }
    }
    let schema = Arc::new(Schema::new_with_metadata(out_fields, metadata));
    let mut writer = store.new_index_file(path, schema.clone()).await?;
    let mut output_offset = 0;
    let mut discarded = removed.iter().copied().peekable();
    let batch_rows = memory::covering_batch_rows(&schema, batch_bytes);
    for start in (0..reader.num_rows()).step_by(batch_rows) {
        let end = (start + batch_rows).min(reader.num_rows());
        let keep = arrow_array::BooleanArray::from_iter(
            (start..end).map(|ordinal| Some(discarded.next_if_eq(&(ordinal as u32)).is_none())),
        );
        let count = keep.true_count();
        if count == 0 {
            continue;
        }
        let mut columns = docs
            .to_batch_range(identity_column, output_offset..output_offset + count)?
            .columns()
            .to_vec();
        if !names.is_empty() {
            if let Some(strict_budget) = strict_read_budget_bytes {
                let base_batch_bytes = columns
                    .iter()
                    .map(|c| c.get_array_memory_size())
                    .sum::<usize>();
                let fixed_read_bytes = (end - start).saturating_mul(fixed_width_row_bytes);
                let fixed_filter_bytes = if count < keep.len() {
                    count.saturating_mul(fixed_width_row_bytes)
                } else {
                    0
                };
                let known_batch_bytes = base_batch_bytes
                    .saturating_add(fixed_read_bytes)
                    .saturating_add(fixed_filter_bytes);
                if known_batch_bytes > strict_budget {
                    return Err(Error::backpressure(format!(
                        "FTS carried covering batch rows {start}..{end} requires \
                         {known_batch_bytes} bytes (base={base_batch_bytes}, \
                         fixed_read={fixed_read_bytes}, fixed_filter={fixed_filter_bytes}), \
                         exceeding strict memory budget {strict_budget} bytes"
                    )));
                }
                if !variable_names.is_empty() {
                    let remaining = strict_budget.saturating_sub(known_batch_bytes);
                    crate::scalar::lance_format::check_index_file_variable_read_budget(
                        src_store,
                        doc_path,
                        reader.as_ref(),
                        &variable_names,
                        start..end,
                        remaining,
                        count < keep.len(),
                        cached_meta.as_ref(),
                    )
                    .await?;
                }
            }
            let values = reader.read_range(start..end, Some(&names)).await?;
            for name in &names {
                let value = values
                    .column_by_name(name)
                    .ok_or_else(|| Error::index("FTS remap lost a declared payload field"))?;
                columns.push(if count == keep.len() {
                    value.clone()
                } else {
                    arrow_select::filter::filter(value.as_ref(), &keep)?
                });
            }
        }
        writer
            .write_record_batch(RecordBatch::try_new(schema.clone(), columns)?)
            .await?;
        output_offset += count;
    }
    writer
        .finish_with_metadata(HashMap::from([(
            super::documents::TOTAL_TOKENS_KEY.to_owned(),
            total_tokens.to_string(),
        )]))
        .await
}

struct IndexWorker {
    identity_column: &'static str,
    tokenizer: Box<dyn LanceTokenizer>,
    dest_store: Arc<dyn IndexStore>,
    id_alloc: Arc<AtomicU64>,
    builder: InnerBuilder,
    partitions: Vec<u64>,
    files: Vec<IndexFile>,
    schema: SchemaRef,
    memory_size: u64,
    worker_memory_limit_bytes: u64,
    single_doc_memory_limit_bytes: Option<u64>,
    write_options: PartitionWriteOptions,
    flush_semaphore: Option<Arc<tokio::sync::Semaphore>>,
    total_doc_length: usize,
    token_set_format: TokenSetFormat,
    token_ids: Vec<u32>,
    last_token_count: usize,
    coordinate_rank: usize,
    run_sender: Option<pipeline::RunSender>,
}

struct TailPartition {
    builder: InnerBuilder,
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
    worker_memory_limit_bytes: u64,
    single_doc_memory_limit_bytes: Option<u64>,
    write_options: PartitionWriteOptions,
    block_size: usize,
    coordinate_rank: usize,
    identity_column: &'static str,
}

impl IndexWorker {
    fn posting_lists_overhead_size(&self) -> u64 {
        (self.builder.posting_lists.capacity() * std::mem::size_of::<PostingListBuilder>()) as u64
    }

    fn adjust_tracked_value(tracked: &mut u64, old: u64, new: u64) {
        if new >= old {
            *tracked += new - old;
        } else {
            *tracked -= old - new;
        }
    }

    fn adjust_tracked_memory_size(&mut self, old_memory_size: u64, new_memory_size: u64) {
        Self::adjust_tracked_value(&mut self.memory_size, old_memory_size, new_memory_size);
    }

    fn apply_delta(total: &mut u64, delta: i64) {
        if delta >= 0 {
            *total += delta as u64;
        } else {
            *total -= (-delta) as u64;
        }
    }

    fn temporary_memory_size(&self) -> u64 {
        (self.token_ids.capacity() * std::mem::size_of::<u32>()) as u64
    }

    fn trim_temporary_buffers(&mut self) {
        if self.token_ids.capacity() > MAX_RETAINED_TOKEN_IDS {
            self.token_ids = Vec::with_capacity(self.last_token_count.min(MAX_RETAINED_TOKEN_IDS));
        }
    }

    async fn new(
        tokenizer: Box<dyn LanceTokenizer>,
        dest_store: Arc<dyn IndexStore>,
        id_alloc: Arc<AtomicU64>,
        config: IndexWorkerConfig,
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

        Ok(Self {
            identity_column: config.identity_column,
            tokenizer,
            dest_store,
            builder,
            partitions: Vec::new(),
            files: Vec::new(),
            id_alloc,
            schema,
            memory_size: 0,
            worker_memory_limit_bytes: config.worker_memory_limit_bytes,
            single_doc_memory_limit_bytes: config.single_doc_memory_limit_bytes,
            write_options: config.write_options,
            flush_semaphore: None,
            total_doc_length: 0,
            token_set_format: config.token_set_format,
            token_ids: Vec::new(),
            last_token_count: 0,
            coordinate_rank: config.coordinate_rank,
            run_sender: None,
        })
    }

    fn has_position(&self) -> bool {
        self.schema
            .column_with_name(COMPRESSED_POSITION_COL)
            .is_some()
            || self.schema.column_with_name(POSITION_COL).is_some()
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

    async fn process_document(
        &mut self,
        row_id: u64,
        document: DocumentSource<'_>,
        doc_index: &[u32],
    ) -> Result<()> {
        let with_position = self.has_position();
        let discount_overlaps = self.tokenizer.discount_overlaps();
        let builder_was_empty = self.builder.docs.is_empty();
        let old_temporary_memory_size = self.temporary_memory_size();
        let old_token_memory_size = self.builder.tokens.memory_size() as u64;
        let doc_id = self.builder.docs.len() as u32;
        let mut token_num: u32 = 0;
        let mut doc_length_bytes = 0usize;
        let mut posting_memory_delta = 0i64;
        if with_position {
            {
                if self.token_ids.capacity() < self.last_token_count {
                    self.token_ids
                        .reserve(self.last_token_count - self.token_ids.capacity());
                }
                self.token_ids.clear();
                let tokenizer = &mut self.tokenizer;
                let builder = &mut self.builder;
                let token_ids = &mut self.token_ids;
                let memory_size = &mut self.memory_size;
                let posting_tail_codec = builder.posting_tail_codec;

                let block_size = builder.block_size;
                let mut process_text = |text: &str| -> Result<()> {
                    doc_length_bytes += text.len();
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
                            let old_posting_lists_overhead_size = (builder.posting_lists.capacity()
                                * std::mem::size_of::<PostingListBuilder>())
                                as u64;
                            builder.posting_lists.push(
                                PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                                    true,
                                    posting_tail_codec,
                                    block_size,
                                ),
                            );
                            let new_posting_lists_overhead_size = (builder.posting_lists.capacity()
                                * std::mem::size_of::<PostingListBuilder>())
                                as u64;
                            Self::adjust_tracked_value(
                                memory_size,
                                old_posting_lists_overhead_size,
                                new_posting_lists_overhead_size,
                            );
                        }
                        let posting_list = &mut builder.posting_lists[token_id as usize];
                        match posting_list.add_occurrence_with_size_delta(doc_id, position) {
                            Ok((is_new_doc, delta)) => {
                                if is_new_doc {
                                    token_ids.push(token_id);
                                }
                                posting_memory_delta += delta;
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
                    Ok(())
                };

                match document {
                    DocumentSource::Text(doc) => {
                        process_text(doc)?;
                    }
                    DocumentSource::StringList(elements) => {
                        let doc = Self::materialize_string_list(elements);
                        process_text(&doc)?;
                    }
                }
            }
        } else {
            {
                if self.token_ids.capacity() < self.last_token_count {
                    self.token_ids
                        .reserve(self.last_token_count - self.token_ids.capacity());
                }
                self.token_ids.clear();

                let tokenizer = &mut self.tokenizer;
                let builder = &mut self.builder;
                let token_ids = &mut self.token_ids;
                let mut process_text = |text: &str| -> Result<()> {
                    doc_length_bytes += text.len();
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
                    Ok(())
                };

                match document {
                    DocumentSource::Text(doc) => process_text(doc)?,
                    DocumentSource::StringList(elements) => {
                        let doc = Self::materialize_string_list(elements);
                        process_text(&doc)?;
                    }
                }
            }
        }
        self.adjust_tracked_memory_size(
            old_token_memory_size,
            self.builder.tokens.memory_size() as u64,
        );

        // Row indexes omit zero-token documents from corpus statistics.
        // ListElement indexes retain them so their physical coordinates remain
        // part of the document corpus even when they cannot match a term.
        if token_num == 0 && self.coordinate_rank == 0 {
            self.last_token_count = 0;
            self.trim_temporary_buffers();
            self.adjust_tracked_memory_size(
                old_temporary_memory_size,
                self.temporary_memory_size(),
            );
            return Ok(());
        }

        if !with_position {
            let old_posting_lists_overhead_size = self.posting_lists_overhead_size();
            self.builder
                .posting_lists
                .resize_with(self.builder.tokens.len(), || {
                    PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                        false,
                        self.builder.posting_tail_codec,
                        self.builder.block_size,
                    )
                });
            let new_posting_lists_overhead_size = self.posting_lists_overhead_size();
            Self::adjust_tracked_value(
                &mut self.memory_size,
                old_posting_lists_overhead_size,
                new_posting_lists_overhead_size,
            );
        }

        let old_doc_memory_size = self.builder.docs.memory_size() as u64;
        let appended_doc_id = if doc_index.is_empty() {
            self.builder.docs.append(row_id, token_num)
        } else {
            self.builder
                .docs
                .append_with_doc_index(row_id, token_num, doc_index)?
        };
        debug_assert_eq!(appended_doc_id, doc_id);
        self.adjust_tracked_memory_size(
            old_doc_memory_size,
            self.builder.docs.memory_size() as u64,
        );
        self.total_doc_length += doc_length_bytes;

        if with_position {
            for &token_id in &self.token_ids {
                let (old_posting_memory_size, new_posting_memory_size) = {
                    let posting_list = &mut self.builder.posting_lists[token_id as usize];
                    let old_posting_memory_size = posting_list.size();
                    posting_list.finish_open_doc(doc_id)?;
                    let new_posting_memory_size = posting_list.size();
                    (old_posting_memory_size, new_posting_memory_size)
                };
                posting_memory_delta +=
                    new_posting_memory_size as i64 - old_posting_memory_size as i64;
            }
            Self::apply_delta(&mut self.memory_size, posting_memory_delta);
        } else if token_num > 0 {
            self.token_ids.sort_unstable();
            let mut iter = self.token_ids.iter();
            let mut current = *iter.next().unwrap();
            let mut count = 1u32;
            for &token_id in iter {
                if token_id == current {
                    count += 1;
                    continue;
                }

                let (old_posting_memory_size, new_posting_memory_size) = {
                    let posting_list = &mut self.builder.posting_lists[current as usize];
                    let old_posting_memory_size = posting_list.size();
                    posting_list.add(doc_id, PositionRecorder::Count(count));
                    let new_posting_memory_size = posting_list.size();
                    (old_posting_memory_size, new_posting_memory_size)
                };
                posting_memory_delta +=
                    new_posting_memory_size as i64 - old_posting_memory_size as i64;

                current = token_id;
                count = 1;
            }
            let (old_posting_memory_size, new_posting_memory_size) = {
                let posting_list = &mut self.builder.posting_lists[current as usize];
                let old_posting_memory_size = posting_list.size();
                posting_list.add(doc_id, PositionRecorder::Count(count));
                let new_posting_memory_size = posting_list.size();
                (old_posting_memory_size, new_posting_memory_size)
            };
            posting_memory_delta += new_posting_memory_size as i64 - old_posting_memory_size as i64;
            Self::apply_delta(&mut self.memory_size, posting_memory_delta);
        }
        self.last_token_count = self.token_ids.len();
        self.trim_temporary_buffers();
        self.adjust_tracked_memory_size(old_temporary_memory_size, self.temporary_memory_size());

        if let Some(single_doc_limit) = self.single_doc_memory_limit_bytes
            && self.builder.docs.len() == 1
            && self.memory_size > single_doc_limit
        {
            return Err(Error::invalid_input(format!(
                "single document row_id={} exceeds worker memory limit: {} > {} bytes",
                row_id, self.memory_size, single_doc_limit
            )));
        }

        if self.builder.docs.len() as u32 == u32::MAX
            || (self.memory_size >= self.worker_memory_limit_bytes
                && (!builder_was_empty || self.single_doc_memory_limit_bytes.is_none()))
        {
            self.flush().await?;
        }

        Ok(())
    }

    #[instrument(level = "debug", skip_all)]
    async fn flush(&mut self) -> Result<()> {
        if self.builder.docs.is_empty() {
            return Ok(());
        }

        log::info!(
            "flushing posting lists, memory size: {} MiB",
            self.memory_size / (1024 * 1024)
        );
        self.memory_size = self.temporary_memory_size();
        let with_position = self.has_position();
        let format_version = self.builder.format_version;
        let block_size = self.builder.block_size;
        let mut replacement = InnerBuilder::new_with_format_version_and_block_size(
            self.id_alloc
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            with_position,
            self.token_set_format,
            format_version,
            block_size,
        )
        .with_identity_column(self.identity_column);
        replacement.docs = DocSet::with_coordinate_rank(self.coordinate_rank);
        let builder = std::mem::replace(&mut self.builder, replacement);
        if let Some(sender) = &self.run_sender {
            return sender.send(builder).await;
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
            .write_with_options(self.dest_store.as_ref(), self.write_options)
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

    async fn finish(self) -> Result<WorkerOutput> {
        if let Some(sender) = self.run_sender {
            if !self.builder.docs.is_empty() || self.coordinate_rank > 0 {
                sender.send(self.builder).await?;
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
            Some(TailPartition {
                builder: self.builder,
            })
        };
        Ok(WorkerOutput {
            partitions: self.partitions,
            files: self.files,
            tail_partition,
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

fn finalize_budget_bytes(params: &InvertedIndexParams, memory_limit_bytes: u64) -> u64 {
    resolve_finalize_budget_bytes(params, memory_limit_bytes)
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
    use crate::scalar::inverted::{MemBM25Scorer, Scorer};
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
                worker_memory_limit_bytes: u64::MAX,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: params.block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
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
                worker_memory_limit_bytes: u64::MAX,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: params.block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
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
                worker_memory_limit_bytes: u64::MAX,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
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
                worker_memory_limit_bytes: u64::MAX,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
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
                worker_memory_limit_bytes: u64::MAX,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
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
                worker_memory_limit_bytes: u64::MAX,
                single_doc_memory_limit_bytes: Some(u64::MAX),
                write_options: PartitionWriteOptions::default(),
                block_size: InvertedIndexParams::default().block_size,
                coordinate_rank: 0,
                identity_column: ROW_ID,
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
    fn test_resolve_worker_memory_limit_uses_default_when_unset() {
        let params = InvertedIndexParams::default();
        assert_eq!(
            resolve_worker_memory_limit_bytes(&params, 8),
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
    fn test_resolve_worker_memory_limit_splits_total_memory_limit() {
        let params = InvertedIndexParams::default().memory_limit_mb(4096);
        assert_eq!(resolve_worker_memory_limit_bytes(&params, 16), 256 << 20);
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
        TailPartition { builder }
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
        sender.send(first).await?;
        for id in 1..3 {
            sender.send(tail_with_docs(id, 4).builder).await?;
        }
        let pending = sender.send(tail_with_docs(3, 4).builder);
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
        sender.send(first).await?;
        let pending = sender.send(tail_with_docs(1, 4).builder);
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
        let error = sender.send(builder).await.unwrap_err();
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
            TailPartition { builder }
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
                TailPartition { builder: first },
                TailPartition { builder: second },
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
            let params = InvertedIndexParams::default();
            let policy = resolve_build_memory_policy(&params, resolve_num_workers(&params));
            let mut builder = InvertedIndexBuilder::new(params);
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
        let few = InvertedIndexParams::default().num_workers(2);
        let many = InvertedIndexParams::default().num_workers(64);
        assert_eq!(
            finalize_budget_bytes(&few, limit),
            finalize_budget_bytes(&many, limit)
        );
        assert_eq!(
            finalize_budget_bytes(&few, limit),
            limit * (MERGE_WORKING_SET_NUM / MERGE_WORKING_SET_DEN + 1)
        );
        let explicit = InvertedIndexParams::default().memory_limit_mb(3);
        assert_eq!(finalize_budget_bytes(&explicit, limit), 3 << 20);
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
                "irreducible partition exceeding strict 1 MiB limit must return Backpressure",
            );
        assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");
        assert_eq!(
            doc_reads.load(Ordering::SeqCst),
            0,
            "strict budget check must reject BEFORE loading DocSet"
        );
        Ok(())
    }
}
