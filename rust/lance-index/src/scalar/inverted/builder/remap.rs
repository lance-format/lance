// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::AtomicBool;

use lance_core::datatypes::FieldId;

use super::*;
use crate::scalar::inverted::remap_budget;
use crate::scalar::lance_format::{
    admitted_index_file_copy_memory_bound_bytes, copy_index_file_for_remap,
};

// Default read chunk target for streaming FTS remap (16 MiB vs 128 MiB prewarm):
// saturates S3 Standard GET throughput in a single coalesced request for normal
// partitions without over-reserving 256 MiB of read-window permits per partition.
pub(super) const REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES: usize = 16 << 20;
const REMAP_PREOPEN_BYTES_PER_PARTITION: usize = 64 << 10;
const REMAP_PERMIT_BYTES: usize = 1 << 20;

struct UnchangedCopyPlan {
    sizes: [u64; 3],
    permits: u32,
    previous_permits: usize,
    peak_bytes: usize,
}

impl UnchangedCopyPlan {
    fn try_new(
        sizes: [Option<u64>; 3],
        peak_bytes: usize,
        pool_bytes: usize,
        pool_permits: usize,
        previous_permits: usize,
    ) -> Option<Self> {
        let [Some(posting), Some(token), Some(doc)] = sizes else {
            return None;
        };
        let permits = peak_bytes.div_ceil(REMAP_PERMIT_BYTES);
        if peak_bytes > pool_bytes || permits > pool_permits {
            return None;
        }
        Some(Self {
            sizes: [posting, token, doc],
            permits: u32::try_from(permits).ok()?,
            previous_permits,
            peak_bytes,
        })
    }

    async fn copy(
        self,
        part_id: u64,
        source: &dyn IndexStore,
        destination: &dyn IndexStore,
        budget: &tokio::sync::Semaphore,
        cancel_siblings: &AtomicBool,
        pool_bytes: usize,
    ) -> Result<Vec<IndexFile>> {
        tracing::debug!(
            partition_id = part_id,
            copy_permits = self.permits,
            "reacquiring unchanged FTS partition copy budget"
        );
        let start = std::time::Instant::now();
        let _permit = budget
            .acquire_many(self.permits)
            .await
            .map_err(|_| Error::internal("FTS remap budget semaphore closed".to_owned()))?;
        if cancel_siblings.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::internal(
                "FTS remap cancelled after sibling partition error".to_owned(),
            ));
        }

        tracing::debug!(
            partition_id = part_id,
            parallel_copy_peak = self.peak_bytes,
            copy_phase = true,
            previous_permits = self.previous_permits,
            copy_permits = self.permits,
            pool_bytes,
            wait_us = start.elapsed().as_micros() as u64,
            exclusive_mode = false,
            "admitted parallel unchanged FTS partition copy"
        );
        let [posting_size, token_size, doc_size] = self.sizes;
        let posting_path = posting_file_path(part_id);
        let token_path = token_file_path(part_id);
        let doc_path = doc_file_path(part_id);
        let (posting_file, token_file, doc_file) = tokio::try_join!(
            copy_index_file_for_remap(source, &posting_path, destination, true, Some(posting_size)),
            copy_index_file_for_remap(source, &token_path, destination, true, Some(token_size)),
            copy_index_file_for_remap(source, &doc_path, destination, true, Some(doc_size)),
        )?;
        tracing::debug!(
            partition_id = part_id,
            row_ids_changed = false,
            "completed fast-path-1 unchanged FTS partition remap"
        );
        Ok(vec![posting_file, token_file, doc_file])
    }
}

#[cfg(test)]
mod copy_phase_tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RemapConcurrencyPlan {
    pub(super) max_concurrency: usize,
    pub(super) initial_exclusive: bool,
    pub(super) parallel_available_budget_bytes: usize,
    pub(super) exclusive_available_budget_bytes: usize,
    pub(super) oversized_headroom_bytes: usize,
    pub(super) partition_pool_bytes: usize,
    pub(super) total_permits: usize,
    pub(super) multi_partition_write_buffer_bytes: Option<u64>,
}

pub(super) fn plan_remap_concurrency_and_admission(
    can_copy: bool,
    sequential_writes: bool,
    constrained_cgroup_limit: Option<u64>,
    raw_budget_bytes: usize,
    resident_open_bytes: usize,
    partition_count: usize,
    compute_cpus: usize,
) -> RemapConcurrencyPlan {
    let budget_after_tokens = raw_budget_bytes.saturating_sub(resident_open_bytes);
    let exclusive_available_budget_bytes = budget_after_tokens.saturating_sub(64 * 1024);
    // Under constrained Linux cgroups (< 2 GiB), cap both concurrency and the
    // concurrent admission pool (`parallel_available_budget_bytes`,
    // `partition_pool_bytes`, `budget_semaphore`) using the actual constrained
    // cgroup share after resident allocations (`cgroup_limit / 4 -
    // resident_open_bytes`). Explicit overrides (`memory_limit_mb`,
    // `LANCE_FTS_PARTITION_SIZE`) above that share still run one partition at
    // a time via exclusive fallback, but can never admit multiple large
    // partitions concurrently past the cgroup limit.
    let concurrent_budget_after_tokens = if sequential_writes {
        constrained_cgroup_limit.map_or(budget_after_tokens, |limit| {
            let cgroup_share = usize::try_from(limit / 4).unwrap_or(usize::MAX);
            let cgroup_after_tokens = cgroup_share.saturating_sub(resident_open_bytes);
            budget_after_tokens.min(cgroup_after_tokens)
        })
    } else {
        budget_after_tokens
    };

    let max_concurrency = if !can_copy {
        1
    } else {
        let max_by_budget = (concurrent_budget_after_tokens / (4 * 64 * 1024)).max(1);
        let base_cap = compute_cpus.min(partition_count).min(max_by_budget).max(1);
        if sequential_writes {
            let constrained_cap = (concurrent_budget_after_tokens / (32 << 20)).clamp(1, 4);
            base_cap.min(constrained_cap)
        } else {
            base_cap
        }
    };

    let pre_open_overhead_bytes = max_concurrency.saturating_mul(REMAP_PREOPEN_BYTES_PER_PARTITION);
    let parallel_available_budget_bytes =
        concurrent_budget_after_tokens.saturating_sub(pre_open_overhead_bytes);
    let initial_exclusive = max_concurrency <= 1 || !can_copy;
    let initial_available_budget_bytes = if initial_exclusive {
        exclusive_available_budget_bytes
    } else {
        parallel_available_budget_bytes
    };
    let oversized_headroom_bytes =
        if partition_count > 1 && !initial_exclusive && initial_available_budget_bytes >= (4 << 20)
        {
            (initial_available_budget_bytes / 4).min(64 << 20)
        } else {
            0
        };
    let partition_pool_bytes = initial_available_budget_bytes
        .saturating_sub(oversized_headroom_bytes)
        .max(1);
    let total_permits = (partition_pool_bytes >> 20).clamp(1, tokio::sync::Semaphore::MAX_PERMITS);
    let multi_partition_write_buffer_bytes = (max_concurrency > 1).then(|| {
        let effective_raw = if sequential_writes {
            constrained_cgroup_limit.map_or(raw_budget_bytes, |limit| {
                raw_budget_bytes.min(usize::try_from(limit / 4).unwrap_or(usize::MAX))
            })
        } else {
            raw_budget_bytes
        };
        let per_part =
            (effective_raw / max_concurrency.saturating_mul(16).max(1)).clamp(256 << 10, 8 << 20);
        u64::try_from(per_part).unwrap_or(8 << 20)
    });

    RemapConcurrencyPlan {
        max_concurrency,
        initial_exclusive,
        parallel_available_budget_bytes,
        exclusive_available_budget_bytes,
        oversized_headroom_bytes,
        partition_pool_bytes,
        total_permits,
        multi_partition_write_buffer_bytes,
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct StreamRemapKnobInputs {
    pub(super) can_stream: bool,
    pub(super) exclusive_mode: bool,
    pub(super) max_concurrency: usize,
    pub(super) posting_rows: usize,
    pub(super) known_posting_file_bytes: Option<usize>,
    pub(super) stored_bytes: u64,
    pub(super) doc_load_peak_bytes: usize,
    pub(super) doc_resident_bytes: usize,
    pub(super) removed_docs_bytes: usize,
    pub(super) removed_tokens_bytes: usize,
    pub(super) writer_retained_bytes: usize,
    pub(super) post_stream_phase_bytes: usize,
    pub(super) covering_bytes: usize,
    pub(super) scratch_overhead_bytes: usize,
    pub(super) base_chunk_bytes: usize,
    pub(super) base_posting_batch_bytes: usize,
    pub(super) base_write_queue_size: usize,
    pub(super) base_posting_batch_rows: usize,
    pub(super) available_budget_bytes: usize,
    pub(super) partition_pool_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StreamRemapKnobPlan {
    pub(super) target_chunk_bytes: usize,
    pub(super) posting_batch_bytes: usize,
    pub(super) write_queue_size: usize,
    pub(super) max_chunk_tokens: usize,
    pub(super) posting_batch_rows: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) read_window_bytes: usize,
    pub(super) output_pipeline_bytes: usize,
    pub(super) needed_bytes: usize,
}

pub(super) fn plan_stream_remap_knobs(inputs: &StreamRemapKnobInputs) -> StreamRemapKnobPlan {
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
                    .saturating_add(
                        stream_phase.max(
                            inputs
                                .post_stream_phase_bytes
                                .saturating_add(inputs.covering_bytes),
                        ),
                    ),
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
            while needed_bytes > fair_share && target_chunk_bytes > (6 << 20) {
                target_chunk_bytes = target_chunk_bytes
                    .saturating_sub(target_chunk_bytes / 4)
                    .max(6 << 20);
                (read_window_bytes, output_pipeline_bytes, needed_bytes) = compute(
                    target_chunk_bytes,
                    posting_batch_bytes,
                    write_queue_size,
                    max_chunk_tokens,
                    posting_batch_rows,
                );
            }
            while needed_bytes > fair_share
                && (posting_batch_bytes > (1 << 20) || posting_batch_rows > 2_048)
            {
                if posting_batch_bytes > (1 << 20) {
                    posting_batch_bytes = (posting_batch_bytes / 2).max(1 << 20);
                }
                if posting_batch_rows > 2_048 {
                    posting_batch_rows = (posting_batch_rows / 2).max(2_048);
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

/// Plans streaming remap knobs with Stage 2 token+doc serialization fallback:
/// tries parallel Stage 2 (`token + doc`) when `serialize_token_and_doc_writes`
/// is `false`, and automatically falls back to sequential Stage 2
/// (`max(token, doc)`) whenever parallel Stage 2 exceeds `target_budget_bytes`
/// — independently of whether the destination store supports runtime upload-cap
/// escalation (so constrained local `LocalWriter` remaps serialize Stage 2
/// before rejecting with `Error::Backpressure`).
pub(super) fn plan_stream_remap_knobs_with_stage2_fallback(
    mut inputs: StreamRemapKnobInputs,
    token_phase_with_upload: usize,
    doc_phase_with_upload: usize,
    serialize_token_and_doc_writes: bool,
    target_budget_bytes: usize,
) -> (StreamRemapKnobPlan, bool) {
    let seq_post_stream = token_phase_with_upload.max(doc_phase_with_upload);
    inputs.post_stream_phase_bytes = if serialize_token_and_doc_writes {
        seq_post_stream
    } else {
        token_phase_with_upload.saturating_add(doc_phase_with_upload)
    };
    let plan = plan_stream_remap_knobs(&inputs);
    if serialize_token_and_doc_writes || plan.needed_bytes <= target_budget_bytes {
        return (plan, serialize_token_and_doc_writes);
    }
    inputs.post_stream_phase_bytes = seq_post_stream;
    let seq_plan = plan_stream_remap_knobs(&inputs);
    if seq_plan.needed_bytes <= target_budget_bytes || seq_plan.needed_bytes < plan.needed_bytes {
        (seq_plan, true)
    } else {
        (plan, false)
    }
}

impl InvertedIndexBuilder {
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
        covered: &[FieldId],
    ) -> Result<Vec<IndexFile>> {
        self.remap_with_existing_tokens(mapping, src_store, dest_store, covered, &HashMap::new(), 0)
            .await
    }

    pub(crate) async fn remap_with_existing_tokens(
        &mut self,
        mapping: RowAddrTranslatorRef<'_>,
        src_store: Arc<dyn IndexStore>,
        dest_store: &dyn IndexStore,
        covered: &[FieldId],
        existing_tokens: &HashMap<u64, Arc<TokenSet>>,
        existing_partition_overhead_bytes: usize,
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("FTS remap")?;
        // Keep the partition remap state out of every caller's future.
        let remap = Box::pin(self.remap_admitted(
            mapping,
            src_store,
            dest_store,
            covered,
            existing_tokens,
            existing_partition_overhead_bytes,
        ));
        remap_budget::with_dictionary_work(remap_budget::ACTIVE.scope(false, remap))
            .await
            .map_err(remap_budget::terminal)
    }

    async fn remap_admitted(
        &mut self,
        mapping: RowAddrTranslatorRef<'_>,
        src_store: Arc<dyn IndexStore>,
        dest_store: &dyn IndexStore,
        covered: &[FieldId],
        existing_tokens: &HashMap<u64, Arc<TokenSet>>,
        existing_partition_overhead_bytes: usize,
    ) -> Result<Vec<IndexFile>> {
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
        let strict_memory_limit = policy.constrained_cgroup_limit.is_some()
            || self.params.memory_limit_mb.is_some()
            || lance_core::memory::cgroup_memory_limit_bytes().is_some();
        let resident_open_bytes: usize = existing_tokens
            .values()
            .map(|tokens| tokens.deep_size_of())
            .sum::<usize>()
            .saturating_add(existing_partition_overhead_bytes);
        let concurrency_plan = plan_remap_concurrency_and_admission(
            can_copy,
            policy.write_options.sequential_writes,
            policy.constrained_cgroup_limit,
            raw_budget_bytes,
            resident_open_bytes,
            self.partitions.len(),
            get_num_compute_intensive_cpus(),
        );
        let max_concurrency = concurrency_plan.max_concurrency;
        let (write_store, applied_write_buffer_bytes) = {
            let explicit_write_buffer = self.params.memory_limit_mb.map(|mb| {
                let limit = (mb << 20).max(1 << 20);
                (limit / 8).clamp(64 << 10, 8 << 20).min(limit)
            });
            let multi_partition_write_buffer = concurrency_plan.multi_partition_write_buffer_bytes;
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

        let initial_exclusive = concurrency_plan.initial_exclusive;
        let parallel_available_budget_bytes = concurrency_plan.parallel_available_budget_bytes;
        let exclusive_available_budget_bytes = concurrency_plan.exclusive_available_budget_bytes;
        let oversized_headroom_bytes = concurrency_plan.oversized_headroom_bytes;
        let partition_pool_bytes = concurrency_plan.partition_pool_bytes;
        let total_permits = concurrency_plan.total_permits;
        let budget_semaphore = Arc::new(tokio::sync::Semaphore::new(total_permits));
        let oversized_gate = Arc::new(tokio::sync::Mutex::new(()));
        let cancel_siblings = Arc::new(std::sync::atomic::AtomicBool::new(false));
        // Serialize token and document writes upfront under explicit
        // `memory_limit_mb` budgets; under cgroup limits, dynamically serialize
        // whenever `stage2_parallel_with_upload > allowed_bytes` so partitions
        // that fit comfortably still overlap their object-store PUT RTTs.
        let serialize_token_and_doc_writes = self.params.memory_limit_mb.is_some();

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
            CopyAfterAdmission(UnchangedCopyPlan),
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

            // Keep partition state behind one pointer in both the buffered
            // first pass and the exclusive retry.
            Box::pin(async move {
                if cancel_siblings.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(Error::internal(
                        "FTS remap cancelled after sibling partition error".to_owned(),
                    ));
                }
                let doc_src = doc_file_path(part_id);
                let posting_src = posting_file_path(part_id);
                let token_src = token_file_path(part_id);
                let copy_file = |path, size| {
                    copy_index_file_for_remap(
                        src_store.as_ref(),
                        path,
                        dest_store,
                        strict_memory_limit,
                        size,
                    )
                };

                let (doc_reader, posting_reader_raw, mut preopened_token_reader) =
                    if existing_token_set.is_none() {
                        let (doc_res, post_res, tok_res) = tokio::join!(
                            src_store.open_index_file(&doc_src),
                            src_store.open_index_file(&posting_src),
                            src_store.open_index_file(&token_src),
                        );
                        (doc_res?, post_res?, tok_res.ok())
                    } else {
                        let (doc_reader, posting_reader_raw) = tokio::try_join!(
                            src_store.open_index_file(&doc_src),
                            src_store.open_index_file(&posting_src),
                        )?;
                        (doc_reader, posting_reader_raw, None)
                    };
                // Snapshot metadata tied to `doc_reader` immediately so later
                // fallback `InvertedPartition::load` or same-store destination
                // writes cannot overwrite or evict the live `Weak` entry.
                let doc_cached_meta = crate::scalar::lance_format::opened_index_file_metadata(
                    src_store.as_ref(),
                    &doc_src,
                );

                let doc_rows = doc_reader.num_rows();
                let doc_identity_column =
                    crate::scalar::inverted::documents::docs_identity_column_of(
                        doc_reader.as_ref(),
                    )?;
                let coord_rank =
                    crate::scalar::inverted::stored_document_coordinates(doc_reader.schema()).len();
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
                let mut known_tokens_file_bytes = known_tokens_file_bytes.or_else(|| {
                    preopened_token_reader
                        .as_ref()
                        .and_then(|r| r.file_size_bytes())
                        .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
                });
                let mut known_doc_file_bytes = known_doc_file_bytes;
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
                                    return Err(remap_budget::terminal_refusal(format!(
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
                let covering_bytes = if covered.is_empty() {
                    0
                } else {
                    covering_read_bytes.map_or(0, |b| b as usize)
                };
                let scratch_overhead_bytes = (available_budget_bytes / 16).clamp(64 << 10, 2 << 20);

                let base_chunk_bytes = REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES;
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
                    let (_, p_up) = select_rewrite_upload_store_and_bound(
                        src_store.as_ref(),
                        &posting_src,
                        Some(posting_reader_raw.as_ref()),
                        write_store,
                        p_sz,
                        posting_format_may_expand,
                    );
                    let (_, t_up) = select_rewrite_upload_store_and_bound(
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
                    let (_, d_up) = select_doc_write_store_and_upload_bound_for_rows(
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
                let (
                    StreamRemapKnobPlan {
                        mut target_chunk_bytes,
                        mut posting_batch_bytes,
                        mut write_queue_size,
                        mut max_chunk_tokens,
                        mut posting_batch_rows,
                        mut read_window_bytes,
                        mut output_pipeline_bytes,
                        mut needed_bytes,
                    },
                    mut serialize_token_and_doc_writes,
                ) = plan_stream_remap_knobs_with_stage2_fallback(
                    StreamRemapKnobInputs {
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
                        post_stream_phase_bytes: 0,
                        covering_bytes,
                        scratch_overhead_bytes,
                        base_chunk_bytes,
                        base_posting_batch_bytes: policy.write_options.posting_batch_bytes,
                        base_write_queue_size: policy.write_options.write_queue_size,
                        base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                        available_budget_bytes,
                        partition_pool_bytes,
                    },
                    initial_token_phase_bytes,
                    initial_doc_write_phase_bytes,
                    serialize_token_and_doc_writes,
                    available_budget_bytes,
                );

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
                            return Err(remap_budget::terminal_refusal(format!(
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

                // Reserve before loading the DocSet. Unchanged copies can
                // release this reservation before requesting a copy permit.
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
                        let token_reader = match preopened_token_reader.as_ref() {
                            Some(reader) => reader.clone(),
                            None => {
                                let reader = src_store.open_index_file(&token_src).await?;
                                preopened_token_reader = Some(reader.clone());
                                reader
                            }
                        };
                        if token_schema_matches_format(token_reader.as_ref(), token_set_format) {
                            let token_reader_size = token_reader.file_size_bytes();
                            drop(token_reader);
                            drop(preopened_token_reader.take());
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
                                let (mut p_sz, mut t_sz, mut d_sz) =
                                    (posting_size_known, token_size_known, doc_size_known);
                                if strict_memory_limit {
                                    let copy_bounds = if index_file_copy_uses_native_local_copy(
                                        src_store.as_ref(),
                                        dest_store,
                                    ) {
                                        [0usize; 3]
                                    } else {
                                        (p_sz, t_sz, d_sz) = match (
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
                                            admitted_index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                p_sz,
                                            ),
                                            admitted_index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                t_sz,
                                            ),
                                            admitted_index_file_copy_memory_bound_bytes(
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
                                        if !exclusive_mode
                                            && copy_bounds.iter().any(|&bound| bound != 0)
                                            && src_store.as_any().is::<LanceIndexStore>()
                                            && dest_store.as_any().is::<LanceIndexStore>()
                                            && let Some(copy) = UnchangedCopyPlan::try_new(
                                                [p_sz, t_sz, d_sz],
                                                parallel_copy_peak,
                                                partition_pool_bytes,
                                                total_permits,
                                                reserve_bytes
                                                    .div_ceil(REMAP_PERMIT_BYTES)
                                                    .clamp(1, total_permits),
                                            )
                                        {
                                            // Returning releases the old guard, readers and
                                            // metadata before the worker requests a new permit.
                                            return Ok(PartitionRemapResult::CopyAfterAdmission(
                                                copy,
                                            ));
                                        }
                                        let sequential_copy_peak = copy_bounds
                                            .into_iter()
                                            .max()
                                            .unwrap_or(0)
                                            .saturating_add(scratch_overhead_bytes);
                                        if sequential_copy_peak > exclusive_available_budget_bytes {
                                            return Err(remap_budget::terminal_refusal(format!(
                                                "FTS remap partition {part_id} streaming file copy \
                                                 requires ~{sequential_copy_peak} bytes, exceeding \
                                                 strict memory budget of {exclusive_available_budget_bytes} \
                                                 bytes"
                                            )));
                                        }
                                        if !exclusive_mode && sequential_copy_peak > reserve_bytes {
                                            tracing::debug!(
                                                partition_id = part_id,
                                                sequential_copy_peak,
                                                reserve_bytes,
                                                "deferred unchanged FTS partition copy for exclusive admission"
                                            );
                                            drop(_budget_permit);
                                            return Result::Ok(
                                                PartitionRemapResult::NeedsExclusiveRetry,
                                            );
                                        }
                                        tracing::debug!(
                                            partition_id = part_id,
                                            parallel_copy_peak,
                                            sequential_copy_peak,
                                            allowed_parallel_bytes,
                                            exclusive_mode,
                                            "admitted sequential unchanged FTS partition copy"
                                        );
                                        let posting_file = copy_file(&posting_src, p_sz).await?;
                                        let token_file = copy_file(&token_src, t_sz).await?;
                                        let doc_file = copy_file(&doc_src, d_sz).await?;
                                        tracing::debug!(
                                            partition_id = part_id,
                                            row_ids_changed = false,
                                            "completed fast-path-1 unchanged FTS partition remap"
                                        );
                                        return Result::Ok(PartitionRemapResult::Done(vec![
                                            posting_file,
                                            token_file,
                                            doc_file,
                                        ]));
                                    }
                                    tracing::debug!(
                                        partition_id = part_id,
                                        parallel_copy_peak,
                                        allowed_parallel_bytes,
                                        exclusive_mode,
                                        "admitted parallel unchanged FTS partition copy"
                                    );
                                }
                                let (posting_file, token_file, doc_file) = tokio::try_join!(
                                    copy_file(&posting_src, p_sz),
                                    copy_file(&token_src, t_sz),
                                    copy_file(&doc_src, d_sz),
                                )?;
                                tracing::debug!(
                                    partition_id = part_id,
                                    row_ids_changed = false,
                                    "completed fast-path-1 unchanged FTS partition remap"
                                );
                                return Result::Ok(PartitionRemapResult::Done(vec![
                                    posting_file,
                                    token_file,
                                    doc_file,
                                ]));
                            } else {
                                let mut parallel_strict_covering_read_budget = None;
                                let mut doc_only_write_store = write_store.clone_arc();
                                let mut fp1_doc_write_non_upload_bytes = 0usize;
                                let mut fp1_doc_upload_bound = 0usize;
                                let (mut p_sz, mut t_sz) = (posting_size_known, token_size_known);
                                if strict_memory_limit {
                                    let need_copy_sizes = !index_file_copy_uses_native_local_copy(
                                        src_store.as_ref(),
                                        dest_store,
                                    );
                                    let need_doc_size =
                                        !index_file_write_uses_local_writer(write_store);
                                    let (resolved_posting_size, resolved_token_size, d_sz) =
                                        if !need_copy_sizes && !need_doc_size {
                                            (None, None, None)
                                        } else {
                                            let missing_copy = need_copy_sizes
                                                && (posting_size_known.is_none()
                                                    || token_size_known.is_none());
                                            let missing_doc =
                                                need_doc_size && doc_size_known.is_none();
                                            if missing_copy || missing_doc {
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
                                            } else {
                                                (
                                                    posting_size_known,
                                                    token_size_known,
                                                    doc_size_known,
                                                )
                                            }
                                        };
                                    let copy_bounds = if need_copy_sizes {
                                        p_sz = resolved_posting_size;
                                        t_sz = resolved_token_size;
                                        [
                                            admitted_index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                p_sz,
                                            ),
                                            admitted_index_file_copy_memory_bound_bytes(
                                                src_store.as_ref(),
                                                dest_store,
                                                t_sz,
                                            ),
                                        ]
                                    } else {
                                        [0usize; 2]
                                    };
                                    let (_, doc_upload_bound) =
                                        select_doc_write_store_and_upload_bound(
                                            write_store,
                                            &docs,
                                            Some(doc_reader.schema()),
                                            doc_row_bytes,
                                            covered,
                                            d_sz,
                                            doc_format_may_expand,
                                        );
                                    let doc_write_non_upload_bytes = doc_resident_bytes
                                        .saturating_add(removed_docs_bytes)
                                        .saturating_add(doc_write_phase_bytes)
                                        .saturating_add(covering_bytes)
                                        .saturating_add(scratch_overhead_bytes);
                                    fp1_doc_write_non_upload_bytes = doc_write_non_upload_bytes;
                                    fp1_doc_upload_bound = doc_upload_bound;
                                    let doc_load_with_scratch_bytes =
                                        doc_load_peak_bytes.saturating_add(scratch_overhead_bytes);
                                    let doc_rewrite_with_upload_bytes = doc_load_with_scratch_bytes
                                        .max(
                                            doc_write_non_upload_bytes
                                                .saturating_add(doc_upload_bound),
                                        );
                                    let parallel_copy_peak = doc_rewrite_with_upload_bytes
                                        .saturating_add(copy_bounds[0])
                                        .saturating_add(copy_bounds[1]);
                                    let allowed_parallel_bytes = if exclusive_mode {
                                        available_budget_bytes
                                    } else {
                                        reserve_bytes
                                    };
                                    let mut run_sequential = !reserved_full_rewrite
                                        || parallel_copy_peak > allowed_parallel_bytes;
                                    let mut parallel_plan: Option<(usize, Option<usize>)> = None;
                                    if !run_sequential {
                                        let parallel_non_covering_fixed = docs
                                            .deep_size_of()
                                            .saturating_add(doc_writer_retained_bytes)
                                            .saturating_add(copy_bounds[0])
                                            .saturating_add(copy_bounds[1]);
                                        let parallel_probe =
                                            (!covered.is_empty()).then(|| RemappedColumns {
                                                reader: doc_reader.clone(),
                                                src_store: src_store.as_ref(),
                                                doc_path: &doc_src,
                                                cached_meta: doc_cached_meta.clone(),
                                                fields: covered,
                                                removed: &[],
                                                batch_bytes: covering_read_bytes,
                                                strict_read_budget_bytes: None,
                                            });
                                        match plan_strict_doc_upload_and_covering_budget(
                                            write_store,
                                            &docs,
                                            docs.identity_column(),
                                            allowed_parallel_bytes,
                                            parallel_non_covering_fixed,
                                            doc_write_non_upload_bytes
                                                .saturating_add(copy_bounds[0])
                                                .saturating_add(copy_bounds[1]),
                                            doc_upload_bound,
                                            exclusive_mode,
                                            strict_memory_limit,
                                            parallel_probe,
                                        )
                                        .await
                                        {
                                            Ok(plan) => parallel_plan = Some(plan),
                                            Err(err) if remap_budget::is_refusal(&err) => {
                                                run_sequential = true;
                                            }
                                            Err(err) => return Err(err),
                                        }
                                    }
                                    if run_sequential {
                                        let sequential_copy_peak = copy_bounds
                                            .into_iter()
                                            .max()
                                            .unwrap_or(0)
                                            .saturating_add(scratch_overhead_bytes);
                                        let combined_phase_peak =
                                            doc_rewrite_with_upload_bytes.max(sequential_copy_peak);
                                        if sequential_copy_peak > exclusive_available_budget_bytes
                                            || doc_load_with_scratch_bytes
                                                > exclusive_available_budget_bytes
                                            || exclusive_runtime_upload_cap(
                                                write_store,
                                                doc_upload_bound,
                                                exclusive_available_budget_bytes
                                                    .saturating_sub(doc_write_non_upload_bytes),
                                            )
                                            .is_none()
                                        {
                                            return Err(remap_budget::terminal_refusal(format!(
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
                                        let seq_non_covering_fixed = docs
                                            .deep_size_of()
                                            .saturating_add(doc_writer_retained_bytes);
                                        let seq_probe =
                                            (!covered.is_empty()).then(|| RemappedColumns {
                                                reader: doc_reader.clone(),
                                                src_store: src_store.as_ref(),
                                                doc_path: &doc_src,
                                                cached_meta: doc_cached_meta.clone(),
                                                fields: covered,
                                                removed: &[],
                                                batch_bytes: covering_read_bytes,
                                                strict_read_budget_bytes: None,
                                            });
                                        let (effective_doc_upload_cap, strict_covering_read_budget) =
                                            match plan_strict_doc_upload_and_covering_budget(
                                                write_store,
                                                &docs,
                                                docs.identity_column(),
                                                doc_phase_budget,
                                                seq_non_covering_fixed,
                                                doc_write_non_upload_bytes,
                                                doc_upload_bound,
                                                exclusive_mode,
                                                strict_memory_limit,
                                                seq_probe,
                                            )
                                            .await
                                            {
                                                Ok(plan) => plan,
                                                Err(err)
                                                    if remap_budget::is_refusal(&err)
                                                        && !exclusive_mode =>
                                                {
                                                    drop(docs);
                                                    drop(_budget_permit);
                                                    return Result::Ok(
                                                        PartitionRemapResult::NeedsExclusiveRetry,
                                                    );
                                                }
                                                Err(err) => return Err(err),
                                            };
                                        doc_only_write_store = index_store_with_upload_memory_cap(
                                            write_store,
                                            effective_doc_upload_cap,
                                        );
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
                                            doc_only_write_store.as_ref(),
                                            &docs,
                                            &doc_src,
                                            carried,
                                            None,
                                        )
                                        .await
                                        {
                                            Ok(file) => file,
                                            Err(err)
                                                if remap_budget::is_refusal(&err)
                                                    && !exclusive_mode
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
                                        let posting_file = copy_file(&posting_src, p_sz).await?;
                                        let token_file = copy_file(&token_src, t_sz).await?;
                                        tracing::debug!(
                                            partition_id = part_id,
                                            row_ids_changed,
                                            "completed fast-path-1 doc-only FTS partition remap"
                                        );
                                        return Result::Ok(PartitionRemapResult::Done(vec![
                                            posting_file,
                                            token_file,
                                            doc_file,
                                        ]));
                                    }
                                    let (
                                        effective_parallel_doc_upload_cap,
                                        planned_parallel_covering_budget,
                                    ) = parallel_plan.expect(
                                        "parallel fast-path-1 branch requires validated plan",
                                    );
                                    doc_only_write_store = index_store_with_upload_memory_cap(
                                        write_store,
                                        effective_parallel_doc_upload_cap,
                                    );
                                    parallel_strict_covering_read_budget =
                                        planned_parallel_covering_budget;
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
                                    copy_file(&posting_src, p_sz),
                                    copy_file(&token_src, t_sz),
                                    InnerBuilder::write_docs_inner(
                                        part_id,
                                        docs.identity_column(),
                                        doc_only_write_store.as_ref(),
                                        &docs,
                                        &doc_src,
                                        carried,
                                        None,
                                    ),
                                ) {
                                    Ok(files) => files,
                                    Err(err)
                                        if remap_budget::is_refusal(&err)
                                            && !exclusive_mode
                                            && reserve_bytes < exclusive_available_budget_bytes =>
                                    {
                                        return Result::Ok(
                                            PartitionRemapResult::NeedsExclusiveRetry,
                                        );
                                    }
                                    Err(err)
                                        if exclusive_mode
                                            && strict_memory_limit
                                            && remap_budget::is_upload_refusal(&err) =>
                                    {
                                        let seq_non_covering_fixed = docs
                                            .deep_size_of()
                                            .saturating_add(doc_writer_retained_bytes);
                                        let seq_probe =
                                            (!covered.is_empty()).then(|| RemappedColumns {
                                                reader: doc_reader.clone(),
                                                src_store: src_store.as_ref(),
                                                doc_path: &doc_src,
                                                cached_meta: doc_cached_meta.clone(),
                                                fields: covered,
                                                removed: &[],
                                                batch_bytes: covering_read_bytes,
                                                strict_read_budget_bytes: None,
                                            });
                                        let (effective_doc_upload_cap, strict_covering_read_budget) =
                                            plan_strict_doc_upload_and_covering_budget(
                                                write_store,
                                                &docs,
                                                docs.identity_column(),
                                                exclusive_available_budget_bytes,
                                                seq_non_covering_fixed,
                                                fp1_doc_write_non_upload_bytes,
                                                fp1_doc_upload_bound,
                                                true,
                                                strict_memory_limit,
                                                seq_probe,
                                            )
                                            .await?;
                                        let retry_doc_store = index_store_with_upload_memory_cap(
                                            write_store,
                                            effective_doc_upload_cap,
                                        );
                                        let retry_carried =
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
                                        let doc_file = InnerBuilder::write_docs_inner(
                                            part_id,
                                            docs.identity_column(),
                                            retry_doc_store.as_ref(),
                                            &docs,
                                            &doc_src,
                                            retry_carried,
                                            None,
                                        )
                                        .await?;
                                        drop(docs);
                                        let posting_file = copy_file(&posting_src, p_sz).await?;
                                        let token_file = copy_file(&token_src, t_sz).await?;
                                        (posting_file, token_file, doc_file)
                                    }
                                    Err(err) => return Err(err),
                                };
                                tracing::debug!(
                                    partition_id = part_id,
                                    row_ids_changed,
                                    "completed fast-path-1 doc-only FTS partition remap"
                                );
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
                            return Err(remap_budget::terminal_refusal(format!(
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
                    drop(preopened_token_reader);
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
                    tracing::debug!(
                        partition_id = part_id,
                        "completed fast-path-2 empty FTS partition remap"
                    );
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
                                let (_, p_up) = select_rewrite_upload_store_and_bound(
                                    src_store.as_ref(),
                                    &posting_src,
                                    Some(posting_reader_raw.as_ref()),
                                    write_store,
                                    refined_posting_bytes.map(|b| b as u64),
                                    posting_format_may_expand,
                                );
                                let (_, t_up) = select_rewrite_upload_store_and_bound(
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
                                let (_, d_up) = select_doc_write_store_and_upload_bound(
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
                        known_posting_file_bytes = refined_posting_bytes;
                        if refined_tokens_opt.is_some() {
                            known_tokens_file_bytes = refined_tokens_opt;
                        }
                        known_doc_file_bytes = refined_doc_bytes;
                        tokens_file_bytes = refined_tokens_bytes;
                        stored_bytes = refined_stored_bytes;
                        token_phase_bytes = refined_token_phase;
                        let (refined_plan, refined_serialized) =
                            plan_stream_remap_knobs_with_stage2_fallback(
                                StreamRemapKnobInputs {
                                    can_stream,
                                    exclusive_mode: true,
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
                                    post_stream_phase_bytes: 0,
                                    covering_bytes,
                                    scratch_overhead_bytes,
                                    base_chunk_bytes,
                                    base_posting_batch_bytes: policy
                                        .write_options
                                        .posting_batch_bytes,
                                    base_write_queue_size: policy.write_options.write_queue_size,
                                    base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                                    available_budget_bytes: exclusive_available_budget_bytes,
                                    partition_pool_bytes,
                                },
                                refined_token_phase_with_upload,
                                refined_doc_phase_with_upload,
                                serialize_token_and_doc_writes,
                                exclusive_available_budget_bytes,
                            );
                        if refined_plan.needed_bytes <= exclusive_available_budget_bytes {
                            if exclusive_mode {
                                target_chunk_bytes = refined_plan.target_chunk_bytes;
                                posting_batch_bytes = refined_plan.posting_batch_bytes;
                                write_queue_size = refined_plan.write_queue_size;
                                max_chunk_tokens = refined_plan.max_chunk_tokens;
                                posting_batch_rows = refined_plan.posting_batch_rows;
                                read_window_bytes = refined_plan.read_window_bytes;
                                output_pipeline_bytes = refined_plan.output_pipeline_bytes;
                                serialize_token_and_doc_writes = refined_serialized;
                                reserved_full_rewrite = true;
                            } else {
                                drop(docs);
                                drop(_budget_permit);
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                        } else if index_store_enforces_runtime_upload_cap(write_store)
                            && refined_posting_upload < usize::MAX
                            && refined_token_upload < usize::MAX
                            && refined_doc_upload < usize::MAX
                        {
                            let refined_common = doc_resident_bytes
                                .saturating_add(removed_docs_bytes)
                                .saturating_add(removed_tokens_bytes)
                                .saturating_add(covering_bytes)
                                .saturating_add(scratch_overhead_bytes);
                            let eff_token_up = exclusive_effective_upload_reservation(
                                write_store,
                                refined_token_upload,
                                exclusive_available_budget_bytes,
                                refined_common.saturating_add(refined_token_phase),
                            );
                            let eff_doc_up = exclusive_effective_upload_reservation(
                                write_store,
                                refined_doc_upload,
                                exclusive_available_budget_bytes,
                                refined_common.saturating_add(doc_write_phase_bytes),
                            );
                            let eff_post_stream = refined_token_phase
                                .saturating_add(eff_token_up)
                                .max(doc_write_phase_bytes.saturating_add(eff_doc_up));
                            let min_posting_upload = refined_posting_upload
                                .min(lance_io::object_writer::initial_upload_size().max(1));
                            let runtime_capped_plan =
                                plan_stream_remap_knobs(&StreamRemapKnobInputs {
                                    can_stream,
                                    exclusive_mode: true,
                                    max_concurrency,
                                    posting_rows,
                                    known_posting_file_bytes: refined_posting_bytes,
                                    stored_bytes: refined_stored_bytes,
                                    doc_load_peak_bytes,
                                    doc_resident_bytes,
                                    removed_docs_bytes,
                                    removed_tokens_bytes,
                                    writer_retained_bytes: writer_retained_bytes
                                        .saturating_add(min_posting_upload),
                                    post_stream_phase_bytes: eff_post_stream,
                                    covering_bytes,
                                    scratch_overhead_bytes,
                                    base_chunk_bytes,
                                    base_posting_batch_bytes: policy
                                        .write_options
                                        .posting_batch_bytes,
                                    base_write_queue_size: policy.write_options.write_queue_size,
                                    base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                                    available_budget_bytes: exclusive_available_budget_bytes,
                                    partition_pool_bytes,
                                });
                            if runtime_capped_plan.needed_bytes <= exclusive_available_budget_bytes
                            {
                                if exclusive_mode {
                                    target_chunk_bytes = runtime_capped_plan.target_chunk_bytes;
                                    posting_batch_bytes = runtime_capped_plan.posting_batch_bytes;
                                    write_queue_size = runtime_capped_plan.write_queue_size;
                                    max_chunk_tokens = runtime_capped_plan.max_chunk_tokens;
                                    posting_batch_rows = runtime_capped_plan.posting_batch_rows;
                                    read_window_bytes = runtime_capped_plan.read_window_bytes;
                                    output_pipeline_bytes =
                                        runtime_capped_plan.output_pipeline_bytes;
                                    serialize_token_and_doc_writes = true;
                                    reserved_full_rewrite = true;
                                } else {
                                    drop(docs);
                                    drop(_budget_permit);
                                    return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                                }
                            } else {
                                needed_bytes = refined_plan.needed_bytes;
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
                        return Err(remap_budget::terminal_refusal(format!(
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
                let mut posting_upload_bound = 0usize;
                let mut token_upload_bound = 0usize;
                let mut doc_upload_bound = 0usize;
                let mut posting_write_store = write_store.clone_arc();
                let mut token_write_store = write_store.clone_arc();
                let mut doc_write_store = write_store.clone_arc();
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
                    let (selected_posting_store, p_up) = select_rewrite_upload_store_and_bound(
                        src_store.as_ref(),
                        &posting_src,
                        Some(posting_reader_raw.as_ref()),
                        write_store,
                        posting_size_known,
                        posting_format_may_expand,
                    );
                    posting_write_store = selected_posting_store;
                    posting_upload_bound = p_up;
                    let est_token_output = token_size_known
                        .or_else(|| {
                            existing_token_set
                                .as_ref()
                                .map(|_| tokens_file_bytes as u64)
                        })
                        .or_else(|| (!need_upload_sizes).then_some(tokens_file_bytes as u64));
                    let (selected_token_store, t_up) = select_rewrite_upload_store_and_bound(
                        src_store.as_ref(),
                        &token_src,
                        preopened_token_reader.as_deref(),
                        write_store,
                        est_token_output,
                        token_format_may_expand(preopened_token_reader.as_deref()),
                    );
                    token_write_store = selected_token_store;
                    token_upload_bound = t_up;
                    let (selected_doc_store, d_up) = select_doc_write_store_and_upload_bound(
                        write_store,
                        &docs,
                        Some(doc_reader.schema()),
                        doc_row_bytes,
                        covered,
                        doc_size_known,
                        doc_format_may_expand,
                    );
                    doc_write_store = selected_doc_store;
                    doc_upload_bound = d_up;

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
                        .saturating_add(scratch_overhead_bytes);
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
                        let mut final_upload_plan = upload_plan;
                        let mut final_upload_needed_bytes = if can_stream {
                            upload_plan.needed_bytes
                        } else {
                            upload_plan.needed_bytes.max(stage2_with_upload)
                        };
                        if final_upload_needed_bytes > exclusive_available_budget_bytes
                            && index_store_enforces_runtime_upload_cap(write_store)
                            && posting_upload_bound < usize::MAX
                            && token_upload_bound < usize::MAX
                            && doc_upload_bound < usize::MAX
                        {
                            let stage2_common = resident_common
                                .saturating_add(covering_bytes)
                                .saturating_add(scratch_overhead_bytes);
                            let eff_token_up = exclusive_effective_upload_reservation(
                                write_store,
                                token_upload_bound,
                                exclusive_available_budget_bytes,
                                stage2_common.saturating_add(token_phase_bytes),
                            );
                            let eff_doc_up = exclusive_effective_upload_reservation(
                                write_store,
                                doc_upload_bound,
                                exclusive_available_budget_bytes,
                                stage2_common.saturating_add(doc_write_phase_bytes),
                            );
                            let eff_post_stream = token_phase_bytes
                                .saturating_add(eff_token_up)
                                .max(doc_write_phase_bytes.saturating_add(eff_doc_up));
                            let min_posting_upload = posting_upload_bound
                                .min(lance_io::object_writer::initial_upload_size().max(1));
                            let runtime_capped_plan =
                                plan_stream_remap_knobs(&StreamRemapKnobInputs {
                                    can_stream,
                                    exclusive_mode: true,
                                    max_concurrency,
                                    posting_rows,
                                    known_posting_file_bytes,
                                    stored_bytes,
                                    doc_load_peak_bytes,
                                    doc_resident_bytes,
                                    removed_docs_bytes,
                                    removed_tokens_bytes,
                                    writer_retained_bytes: writer_retained_bytes
                                        .saturating_add(posting_reader_validation_peak_bytes)
                                        .saturating_add(min_posting_upload),
                                    post_stream_phase_bytes: eff_post_stream,
                                    covering_bytes,
                                    scratch_overhead_bytes,
                                    base_chunk_bytes,
                                    base_posting_batch_bytes: policy
                                        .write_options
                                        .posting_batch_bytes,
                                    base_write_queue_size: policy.write_options.write_queue_size,
                                    base_posting_batch_rows: *LANCE_FTS_POSTING_BATCH_ROWS,
                                    available_budget_bytes: exclusive_available_budget_bytes,
                                    partition_pool_bytes,
                                });
                            let runtime_stage2_peak = stage2_common.saturating_add(eff_post_stream);
                            let runtime_needed = if can_stream {
                                runtime_capped_plan.needed_bytes
                            } else {
                                runtime_capped_plan.needed_bytes.max(runtime_stage2_peak)
                            };
                            if runtime_needed <= exclusive_available_budget_bytes {
                                if !exclusive_mode {
                                    drop(docs);
                                    drop(_budget_permit);
                                    return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                                }
                                serialize_token_and_doc_writes = true;
                                final_upload_plan = runtime_capped_plan;
                                final_upload_needed_bytes = runtime_needed;
                            }
                        }
                        if final_upload_needed_bytes > exclusive_available_budget_bytes {
                            drop(docs);
                            drop(_budget_permit);
                            return Err(remap_budget::terminal_refusal(format!(
                                "FTS remap partition {part_id} rewrite requires {final_upload_needed_bytes} bytes \
                                 (posting_upload={posting_upload_bound}, \
                                 token_upload={token_upload_bound}, \
                                 doc_upload={doc_upload_bound}), exceeding strict memory \
                                 budget of {exclusive_available_budget_bytes} bytes"
                            )));
                        }
                        if !exclusive_mode && final_upload_needed_bytes > reserve_bytes {
                            drop(docs);
                            drop(_budget_permit);
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        target_chunk_bytes = final_upload_plan.target_chunk_bytes;
                        posting_batch_bytes = final_upload_plan.posting_batch_bytes;
                        write_queue_size = final_upload_plan.write_queue_size;
                        max_chunk_tokens = final_upload_plan.max_chunk_tokens;
                        posting_batch_rows = final_upload_plan.posting_batch_rows;
                        read_window_bytes = final_upload_plan.read_window_bytes;
                        output_pipeline_bytes = final_upload_plan.output_pipeline_bytes;
                    }
                }

                if strict_memory_limit && !covered.is_empty() {
                    let precheck_budget = if exclusive_mode {
                        exclusive_available_budget_bytes
                    } else {
                        reserve_bytes
                    };
                    let precheck_fixed = doc_resident_bytes
                        .saturating_add(removed_docs_bytes)
                        .saturating_add(doc_writer_retained_bytes);
                    let precheck_read_budget = if exclusive_mode
                        && index_store_enforces_runtime_upload_cap(write_store)
                        && doc_upload_bound < usize::MAX
                    {
                        let min_upload = doc_upload_bound
                            .min(lance_io::object_writer::initial_upload_size().max(1));
                        precheck_budget.saturating_sub(precheck_fixed.saturating_add(min_upload))
                    } else {
                        precheck_budget
                            .saturating_sub(precheck_fixed.saturating_add(doc_upload_bound))
                    };
                    let precheck_carried = RemappedColumns {
                        reader: doc_reader.clone(),
                        src_store: src_store.as_ref(),
                        doc_path: &doc_src,
                        cached_meta: doc_cached_meta.clone(),
                        fields: covered,
                        removed: &removed,
                        batch_bytes: covering_read_bytes,
                        strict_read_budget_bytes: Some(precheck_read_budget),
                    };
                    match validate_remapped_docs_read_budget(
                        &docs,
                        docs.identity_column(),
                        &precheck_carried,
                    )
                    .await
                    {
                        Ok(_) => {}
                        Err(err) if remap_budget::is_refusal(&err) && !exclusive_mode => {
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
                    let stage1_growing_cloud = strict_memory_limit
                        && exclusive_mode
                        && index_file_write_uses_growing_cloud_parts(write_store);
                    let stage1_fixed_base = doc_resident_bytes
                        .saturating_add(removed_docs_bytes)
                        .saturating_add(removed_tokens_bytes)
                        .saturating_add(writer_retained_bytes)
                        .saturating_add(posting_reader_validation_peak_bytes)
                        .saturating_add(scratch_overhead_bytes);
                    let stage1_non_upload_base = stage1_fixed_base
                        .saturating_add(read_window_bytes)
                        .saturating_add(output_pipeline_bytes);
                    let mut max_stage1_upload_cap = if strict_memory_limit && exclusive_mode {
                        exclusive_runtime_upload_cap(
                            write_store,
                            posting_upload_bound,
                            exclusive_available_budget_bytes.saturating_sub(stage1_non_upload_base),
                        )
                        .unwrap_or(posting_upload_bound)
                    } else {
                        posting_upload_bound
                    };
                    let max_reclaimable_stage1_upload_cap = if stage1_growing_cloud {
                        exclusive_runtime_upload_cap(
                            write_store,
                            posting_upload_bound,
                            exclusive_available_budget_bytes.saturating_sub(stage1_fixed_base),
                        )
                        .unwrap_or(max_stage1_upload_cap)
                    } else {
                        max_stage1_upload_cap
                    };
                    let mut effective_posting_upload_cap =
                        if stage1_growing_cloud && posting_upload_bound > max_stage1_upload_cap {
                            posting_upload_bound
                                .min(lance_io::object_writer::initial_upload_size().max(1))
                                .min(max_stage1_upload_cap)
                        } else {
                            posting_upload_bound.min(max_stage1_upload_cap)
                        };
                    let mut cur_target_chunk_bytes = target_chunk_bytes;
                    let mut cur_max_chunk_tokens = max_chunk_tokens;
                    let stats = loop {
                        if strict_memory_limit {
                            posting_write_store = index_store_with_upload_memory_cap(
                                write_store,
                                effective_posting_upload_cap,
                            );
                        }
                        let exclusive_oversized_budget = exclusive_available_budget_bytes
                            .saturating_sub(
                                doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(removed_tokens_bytes)
                                    .saturating_add(posting_reader_validation_resident_bytes)
                                    .saturating_add(writer_retained_bytes)
                                    .saturating_add(effective_posting_upload_cap),
                            );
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
                        let outcome = match posting_remap::stream_remap_posting_file(
                            &posting_list_reader,
                            posting_write_store.as_ref(),
                            &posting_src,
                            docs_arc.clone(),
                            orig_num_docs,
                            removed_arc.clone(),
                            stream_config,
                        )
                        .await
                        {
                            Ok(outcome) => outcome,
                            Err(err)
                                if remap_budget::is_refusal(&err)
                                    && !exclusive_mode
                                    && reserve_bytes < exclusive_available_budget_bytes =>
                            {
                                drop(posting_list_reader);
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            Err(err)
                                if stage1_growing_cloud
                                    && remap_budget::is_upload_refusal(&err) =>
                            {
                                if let Some(next_cap) = next_growing_cloud_upload_cap(
                                    write_store,
                                    effective_posting_upload_cap,
                                    max_stage1_upload_cap,
                                ) {
                                    effective_posting_upload_cap = next_cap;
                                    continue;
                                }
                                // Reclaim Stage 1 read-window and output-pipeline
                                // buffers by replanning against the next higher
                                // upload tier before rejecting with Backpressure.
                                if let Some(candidate_cap) = next_growing_cloud_upload_cap(
                                    write_store,
                                    effective_posting_upload_cap,
                                    max_reclaimable_stage1_upload_cap,
                                ) {
                                    let replan = plan_stream_remap_knobs(&StreamRemapKnobInputs {
                                        can_stream,
                                        exclusive_mode: true,
                                        max_concurrency,
                                        posting_rows,
                                        known_posting_file_bytes,
                                        stored_bytes,
                                        doc_load_peak_bytes,
                                        doc_resident_bytes,
                                        removed_docs_bytes,
                                        removed_tokens_bytes,
                                        writer_retained_bytes: writer_retained_bytes
                                            .saturating_add(posting_reader_validation_peak_bytes)
                                            .saturating_add(candidate_cap),
                                        post_stream_phase_bytes: 0,
                                        covering_bytes: 0,
                                        scratch_overhead_bytes,
                                        base_chunk_bytes: cur_target_chunk_bytes,
                                        base_posting_batch_bytes: posting_batch_bytes,
                                        base_write_queue_size: write_queue_size,
                                        base_posting_batch_rows: posting_batch_rows,
                                        available_budget_bytes: exclusive_available_budget_bytes,
                                        partition_pool_bytes,
                                    });
                                    let replan_non_upload = stage1_fixed_base
                                        .saturating_add(replan.read_window_bytes)
                                        .saturating_add(replan.output_pipeline_bytes);
                                    let replan_max_upload_cap = exclusive_runtime_upload_cap(
                                        write_store,
                                        posting_upload_bound,
                                        exclusive_available_budget_bytes
                                            .saturating_sub(replan_non_upload),
                                    )
                                    .unwrap_or(0);
                                    let chosen_cap = if replan_non_upload
                                        .saturating_add(candidate_cap)
                                        <= exclusive_available_budget_bytes
                                        && candidate_cap <= replan_max_upload_cap
                                    {
                                        Some(candidate_cap)
                                    } else {
                                        next_growing_cloud_upload_cap(
                                            write_store,
                                            effective_posting_upload_cap,
                                            replan_max_upload_cap,
                                        )
                                    };
                                    if let Some(next_cap) = chosen_cap
                                        && replan_non_upload.saturating_add(next_cap)
                                            <= exclusive_available_budget_bytes
                                    {
                                        cur_target_chunk_bytes =
                                            replan.target_chunk_bytes.min(cur_target_chunk_bytes);
                                        cur_max_chunk_tokens =
                                            replan.max_chunk_tokens.min(cur_max_chunk_tokens);
                                        posting_batch_bytes = replan.posting_batch_bytes;
                                        posting_batch_rows = replan.posting_batch_rows;
                                        write_queue_size = replan.write_queue_size;
                                        output_pipeline_bytes = replan.output_pipeline_bytes;
                                        max_stage1_upload_cap = replan_max_upload_cap;
                                        effective_posting_upload_cap = next_cap;
                                        continue;
                                    }
                                }
                                return Err(err);
                            }
                            Err(err) => return Err(err),
                        };
                        match outcome {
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
                                    return Err(remap_budget::refusal(format!(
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
                                let pre_load_upload = if exclusive_mode
                                    && index_store_enforces_runtime_upload_cap(write_store)
                                    && token_upload_bound < usize::MAX
                                {
                                    token_upload_bound
                                        .min(lance_io::object_writer::initial_upload_size().max(1))
                                } else {
                                    token_upload_bound
                                };
                                let pre_load_fixed = doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(removed_ids_live_bytes)
                                    .saturating_add(token_writer_retained_bytes)
                                    .saturating_add(pre_load_upload)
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
                                    Err(err)
                                        if remap_budget::is_refusal(&err)
                                            && !exclusive_mode
                                            && has_reliable_size =>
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
                        let actual_token_phase_non_upload = additional_tokens_bytes
                            .saturating_add(rank_scratch_bytes)
                            .saturating_add(active_fst_workspace_bytes)
                            .saturating_add(
                                tokens_arc.estimated_remapped_batch_bytes(token_set_format),
                            )
                            .saturating_add(token_writer_retained_bytes);
                        let token_stage_non_upload = doc_resident_bytes
                            .saturating_add(removed_docs_bytes)
                            .saturating_add(removed_ids_live_bytes)
                            .saturating_add(actual_token_phase_non_upload)
                            .saturating_add(scratch_overhead_bytes);
                        let token_stage_peak =
                            token_stage_non_upload.saturating_add(token_upload_bound);
                        if exclusive_runtime_upload_cap(
                            write_store,
                            token_upload_bound,
                            exclusive_available_budget_bytes.saturating_sub(token_stage_non_upload),
                        )
                        .is_none()
                        {
                            return Err(remap_budget::terminal_refusal(format!(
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
                            return Err(remap_budget::refusal(format!(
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
                        remap_budget::ACTIVE.sync_scope(false, || {
                            tokens_arc.to_remapped_batch_with_budget(
                                &removed_token_ids,
                                token_set_format,
                                max_token_batch_bytes,
                            )
                        })
                    })
                    .await
                    {
                        Ok(batch) => batch,
                        Err(err) if remap_budget::is_refusal(&err) && !exclusive_mode => {
                            return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                        }
                        Err(err) => return Err(err),
                    };
                    let mut serialize_token_and_doc_writes = serialize_token_and_doc_writes;
                    let mut strict_stream_covering_read_budget: Option<usize> = None;
                    let mut exclusive_token_upload_cap_opt: Option<usize> = None;
                    if strict_memory_limit {
                        let actual_batch_bytes = token_batch.get_array_memory_size();
                        let framed_token_bytes = (actual_batch_bytes as u64).saturating_add(
                            lance_file_framing_overhead_bytes(
                                actual_batch_bytes as u64,
                                token_batch.num_rows() as u64,
                                token_batch.num_columns(),
                            ),
                        );
                        let actual_token_upload_bound = index_file_write_upload_bound_bytes(
                            write_store,
                            Some(framed_token_bytes),
                        );
                        let token_write_overlap_bytes = actual_batch_bytes
                            .saturating_add(token_writer_retained_bytes)
                            .saturating_add(actual_token_upload_bound);
                        let token_non_upload_peak = doc_resident_bytes
                            .saturating_add(removed_docs_bytes)
                            .saturating_add(actual_batch_bytes)
                            .saturating_add(token_writer_retained_bytes)
                            .saturating_add(scratch_overhead_bytes);
                        let actual_write_peak =
                            token_non_upload_peak.saturating_add(actual_token_upload_bound);
                        let Some(exclusive_token_cap) = exclusive_runtime_upload_cap(
                            write_store,
                            actual_token_upload_bound,
                            exclusive_available_budget_bytes.saturating_sub(token_non_upload_peak),
                        ) else {
                            return Err(remap_budget::terminal_refusal(format!(
                                "FTS remap partition {part_id} rebuilt token write requires \
                                 {actual_write_peak} bytes (batch={actual_batch_bytes}, \
                                 upload={actual_token_upload_bound}), exceeding strict memory \
                                 budget of {exclusive_available_budget_bytes} bytes"
                            )));
                        };
                        exclusive_token_upload_cap_opt = Some(exclusive_token_cap);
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
                        let stream_doc_phase_budget = if exclusive_mode {
                            exclusive_available_budget_bytes
                        } else {
                            reserve_bytes
                        };
                        if overlap_peak > stream_doc_phase_budget
                            || actual_write_peak > stream_doc_phase_budget
                        {
                            serialize_token_and_doc_writes = true;
                        }
                        let mut planned_stream_doc: Option<(usize, Option<usize>)> = None;
                        if !serialize_token_and_doc_writes {
                            let non_covering_fixed = doc_resident_bytes
                                .saturating_add(removed_docs_bytes)
                                .saturating_add(doc_writer_retained_bytes)
                                .saturating_add(token_write_overlap_bytes);
                            let non_covering_base = doc_resident_bytes
                                .saturating_add(removed_docs_bytes)
                                .saturating_add(doc_write_phase_bytes)
                                .saturating_add(covering_bytes)
                                .saturating_add(token_write_overlap_bytes)
                                .saturating_add(scratch_overhead_bytes);
                            let probe = (!covered.is_empty()).then(|| RemappedColumns {
                                reader: doc_reader.clone(),
                                src_store: src_store.as_ref(),
                                doc_path: &doc_src,
                                cached_meta: doc_cached_meta.clone(),
                                fields: covered,
                                removed: removed_arc.as_slice(),
                                batch_bytes: covering_read_bytes,
                                strict_read_budget_bytes: None,
                            });
                            match plan_strict_doc_upload_and_covering_budget(
                                write_store,
                                docs_arc.as_ref(),
                                docs_arc.identity_column(),
                                stream_doc_phase_budget,
                                non_covering_fixed,
                                non_covering_base,
                                doc_upload_bound,
                                exclusive_mode,
                                strict_memory_limit,
                                probe,
                            )
                            .await
                            {
                                Ok(plan) => planned_stream_doc = Some(plan),
                                Err(err) if remap_budget::is_refusal(&err) => {
                                    serialize_token_and_doc_writes = true;
                                }
                                Err(err) => return Err(err),
                            }
                        }
                        let (effective_stream_doc_upload_cap, planned_covering_budget) =
                            if let Some(plan) = planned_stream_doc {
                                plan
                            } else {
                                let non_covering_fixed = doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(doc_writer_retained_bytes);
                                let non_covering_base = doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(doc_write_phase_bytes)
                                    .saturating_add(covering_bytes)
                                    .saturating_add(scratch_overhead_bytes);
                                let probe = (!covered.is_empty()).then(|| RemappedColumns {
                                    reader: doc_reader.clone(),
                                    src_store: src_store.as_ref(),
                                    doc_path: &doc_src,
                                    cached_meta: doc_cached_meta.clone(),
                                    fields: covered,
                                    removed: removed_arc.as_slice(),
                                    batch_bytes: covering_read_bytes,
                                    strict_read_budget_bytes: None,
                                });
                                match plan_strict_doc_upload_and_covering_budget(
                                    write_store,
                                    docs_arc.as_ref(),
                                    docs_arc.identity_column(),
                                    stream_doc_phase_budget,
                                    non_covering_fixed,
                                    non_covering_base,
                                    doc_upload_bound,
                                    exclusive_mode,
                                    strict_memory_limit,
                                    probe,
                                )
                                .await
                                {
                                    Ok(plan) => plan,
                                    Err(err)
                                        if remap_budget::is_refusal(&err) && !exclusive_mode =>
                                    {
                                        return Result::Ok(
                                            PartitionRemapResult::NeedsExclusiveRetry,
                                        );
                                    }
                                    Err(err) => return Err(err),
                                }
                            };
                        strict_stream_covering_read_budget = planned_covering_budget;
                        doc_write_store = index_store_with_upload_memory_cap(
                            write_store,
                            effective_stream_doc_upload_cap,
                        );
                        let effective_token_upload_cap =
                            if exclusive_mode && serialize_token_and_doc_writes {
                                exclusive_token_cap
                            } else {
                                actual_token_upload_bound
                            };
                        token_write_store = index_store_with_upload_memory_cap(
                            write_store,
                            effective_token_upload_cap,
                        );
                    }
                    let token_batch_retry =
                        (exclusive_mode && strict_memory_limit && !serialize_token_and_doc_writes)
                            .then(|| token_batch.clone());
                    let write_tokens = async {
                        let mut token_writer = token_write_store
                            .new_index_file(&token_src, token_batch.schema())
                            .await?;
                        token_writer.write_record_batch(token_batch).await?;
                        token_writer.finish().await
                    };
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
                        let token_file = match write_tokens.await {
                            Ok(file) => file,
                            Err(err)
                                if remap_budget::is_refusal(&err)
                                    && !exclusive_mode
                                    && reserve_bytes < exclusive_available_budget_bytes =>
                            {
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            Err(err) => return Err(err),
                        };
                        let doc_file = match InnerBuilder::write_docs_inner(
                            part_id,
                            docs_arc.identity_column(),
                            doc_write_store.as_ref(),
                            docs_arc.as_ref(),
                            &doc_src,
                            carried,
                            None,
                        )
                        .await
                        {
                            Ok(file) => file,
                            Err(err)
                                if remap_budget::is_refusal(&err)
                                    && !exclusive_mode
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
                                doc_write_store.as_ref(),
                                docs_arc.as_ref(),
                                &doc_src,
                                carried,
                                None,
                            ),
                        ) {
                            Ok(pair) => pair,
                            Err(err)
                                if remap_budget::is_refusal(&err)
                                    && !exclusive_mode
                                    && reserve_bytes < exclusive_available_budget_bytes =>
                            {
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            Err(err)
                                if exclusive_mode
                                    && strict_memory_limit
                                    && remap_budget::is_upload_refusal(&err) =>
                            {
                                let retry_batch = token_batch_retry.expect(
                                    "exclusive strict parallel Stage 2 preserves token_batch for retry",
                                );
                                let retry_token_store = match exclusive_token_upload_cap_opt {
                                    Some(cap) => {
                                        index_store_with_upload_memory_cap(write_store, cap)
                                    }
                                    None => write_store.clone_arc(),
                                };
                                let mut token_writer = retry_token_store
                                    .new_index_file(&token_src, retry_batch.schema())
                                    .await?;
                                token_writer.write_record_batch(retry_batch).await?;
                                let token_file = token_writer.finish().await?;

                                let non_covering_fixed = doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(doc_writer_retained_bytes);
                                let non_covering_base = doc_resident_bytes
                                    .saturating_add(removed_docs_bytes)
                                    .saturating_add(doc_write_phase_bytes)
                                    .saturating_add(covering_bytes)
                                    .saturating_add(scratch_overhead_bytes);
                                let probe = (!covered.is_empty()).then(|| RemappedColumns {
                                    reader: doc_reader.clone(),
                                    src_store: src_store.as_ref(),
                                    doc_path: &doc_src,
                                    cached_meta: doc_cached_meta.clone(),
                                    fields: covered,
                                    removed: removed_arc.as_slice(),
                                    batch_bytes: covering_read_bytes,
                                    strict_read_budget_bytes: None,
                                });
                                let (retry_doc_cap, retry_covering_budget) =
                                    plan_strict_doc_upload_and_covering_budget(
                                        write_store,
                                        docs_arc.as_ref(),
                                        docs_arc.identity_column(),
                                        exclusive_available_budget_bytes,
                                        non_covering_fixed,
                                        non_covering_base,
                                        doc_upload_bound,
                                        true,
                                        strict_memory_limit,
                                        probe,
                                    )
                                    .await?;
                                let retry_doc_store =
                                    index_store_with_upload_memory_cap(write_store, retry_doc_cap);
                                let retry_carried =
                                    (!covered.is_empty()).then(|| RemappedColumns {
                                        reader: doc_reader.clone(),
                                        src_store: src_store.as_ref(),
                                        doc_path: &doc_src,
                                        cached_meta: doc_cached_meta.clone(),
                                        fields: covered,
                                        removed: removed_arc.as_slice(),
                                        batch_bytes: covering_read_bytes,
                                        strict_read_budget_bytes: retry_covering_budget,
                                    });
                                let doc_file = InnerBuilder::write_docs_inner(
                                    part_id,
                                    docs_arc.identity_column(),
                                    retry_doc_store.as_ref(),
                                    docs_arc.as_ref(),
                                    &doc_src,
                                    retry_carried,
                                    None,
                                )
                                .await?;
                                (token_file, doc_file)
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
                    Err(err)
                        if remap_budget::is_refusal(&err)
                            && !exclusive_mode
                            && reserve_bytes < exclusive_available_budget_bytes =>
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
                    Err(err)
                        if remap_budget::is_refusal(&err)
                            && !exclusive_mode
                            && reserve_bytes < exclusive_available_budget_bytes =>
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
                        return Err(remap_budget::terminal_refusal(format!(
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
                let mut fallback_posting_upload_cap = posting_upload_bound;
                let mut fallback_token_upload_cap = token_upload_bound;
                let mut fallback_doc_upload_cap = doc_upload_bound;
                let mut fallback_strict_covering_read_budget: Option<usize> = None;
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
                    if exclusive_mode {
                        let phase1_non_upload =
                            phase1_postings.saturating_sub(posting_upload_bound);
                        let phase2_non_upload = phase2_tokens.saturating_sub(token_upload_bound);
                        let Some(p_cap) = exclusive_runtime_upload_cap(
                            write_store,
                            posting_upload_bound,
                            fallback_active_budget.saturating_sub(phase1_non_upload),
                        ) else {
                            return Err(remap_budget::terminal_refusal(format!(
                                "FTS legacy partition {part_id} write requires {write_peak} bytes \
                                 (postings={phase1_postings}, tokens={phase2_tokens}, \
                                 docs={phase3_docs}), exceeding strict budget \
                                 {fallback_active_budget} bytes"
                            )));
                        };
                        let Some(t_cap) = exclusive_runtime_upload_cap(
                            write_store,
                            token_upload_bound,
                            fallback_active_budget.saturating_sub(phase2_non_upload),
                        ) else {
                            return Err(remap_budget::terminal_refusal(format!(
                                "FTS legacy partition {part_id} write requires {write_peak} bytes \
                                 (postings={phase1_postings}, tokens={phase2_tokens}, \
                                 docs={phase3_docs}), exceeding strict budget \
                                 {fallback_active_budget} bytes"
                            )));
                        };
                        fallback_posting_upload_cap = p_cap;
                        fallback_token_upload_cap = t_cap;
                    } else if write_peak > fallback_active_budget {
                        return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                    }
                    let fallback_doc_non_covering_fixed = docs_bytes
                        .saturating_add(retained_removed_bytes)
                        .saturating_add(doc_writer_retained_bytes);
                    let fallback_probe = (!covered.is_empty()).then(|| RemappedColumns {
                        reader: doc_reader.clone(),
                        src_store: src_store.as_ref(),
                        doc_path: &doc_src,
                        cached_meta: doc_cached_meta.clone(),
                        fields: covered,
                        removed: &removed,
                        batch_bytes: covering_read_bytes,
                        strict_read_budget_bytes: None,
                    });
                    let (planned_doc_cap, planned_covering_budget) =
                        match plan_strict_doc_upload_and_covering_budget(
                            write_store,
                            &builder.docs,
                            builder.identity_column,
                            fallback_active_budget,
                            fallback_doc_non_covering_fixed,
                            phase3_docs.saturating_sub(doc_upload_bound),
                            doc_upload_bound,
                            exclusive_mode,
                            strict_memory_limit,
                            fallback_probe,
                        )
                        .await
                        {
                            Ok(plan) => plan,
                            Err(err) if remap_budget::is_refusal(&err) && !exclusive_mode => {
                                return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                            }
                            Err(err) => return Err(err),
                        };
                    fallback_doc_upload_cap = planned_doc_cap;
                    fallback_strict_covering_read_budget = planned_covering_budget;
                }
                let fallback_posting_store = if strict_memory_limit {
                    index_store_with_upload_memory_cap(write_store, fallback_posting_upload_cap)
                } else {
                    write_store.clone_arc()
                };
                let fallback_token_store = if strict_memory_limit {
                    index_store_with_upload_memory_cap(write_store, fallback_token_upload_cap)
                } else {
                    write_store.clone_arc()
                };
                let fallback_doc_store = if strict_memory_limit {
                    index_store_with_upload_memory_cap(write_store, fallback_doc_upload_cap)
                } else {
                    write_store.clone_arc()
                };
                let carried = (!covered.is_empty()).then(|| RemappedColumns {
                    reader: doc_reader,
                    src_store: src_store.as_ref(),
                    doc_path: &doc_src,
                    cached_meta: doc_cached_meta,
                    fields: covered,
                    removed: &removed,
                    batch_bytes: covering_read_bytes,
                    strict_read_budget_bytes: fallback_strict_covering_read_budget,
                });
                let files = match builder
                    .write_with_schema_and_stores(
                        fallback_posting_store.as_ref(),
                        fallback_token_store.as_ref(),
                        fallback_doc_store.as_ref(),
                        schema,
                        write_options,
                        carried,
                        None,
                    )
                    .await
                {
                    Ok(files) => files,
                    Err(err)
                        if remap_budget::is_refusal(&err)
                            && !exclusive_mode
                            && reserve_bytes < exclusive_available_budget_bytes =>
                    {
                        return Result::Ok(PartitionRemapResult::NeedsExclusiveRetry);
                    }
                    Err(err) => return Err(err),
                };
                Result::Ok(PartitionRemapResult::Done(files))
            })
        };

        let mut completed: Vec<Option<Vec<IndexFile>>> = vec![None; self.partitions.len()];
        let mut deferred_exclusive: Vec<(usize, u64)> = Vec::new();

        {
            let mut stream =
                futures::stream::iter(self.partitions.iter().copied().enumerate().map(
                    |(idx, part_id)| {
                        let fut = run_partition(part_id, initial_exclusive);
                        let copy_source = src_store.as_ref();
                        let copy_budget = budget_semaphore.as_ref();
                        let copy_cancelled = cancel_siblings.as_ref();
                        let worker = async move {
                            // Await by value so the boxed partition future is
                            // freed before a queued copy begins waiting.
                            let planned = fut.await;
                            let files = match planned {
                                Ok(PartitionRemapResult::Done(files)) => Ok(Some(files)),
                                Ok(PartitionRemapResult::NeedsExclusiveRetry) => Ok(None),
                                Ok(PartitionRemapResult::CopyAfterAdmission(copy)) => copy
                                    .copy(
                                        part_id,
                                        copy_source,
                                        dest_store,
                                        copy_budget,
                                        copy_cancelled,
                                        partition_pool_bytes,
                                    )
                                    .await
                                    .map(Some),
                                Err(err) => Err(err),
                            };
                            let files = match files {
                                Err(err)
                                    if !initial_exclusive && remap_budget::is_refusal(&err) =>
                                {
                                    None
                                }
                                other => other?,
                            };
                            Result::Ok((idx, part_id, files))
                        };
                        // Leave room in the allowance for the buffered
                        // stream's task node as well as its inline future.
                        debug_assert!(
                            std::mem::size_of_val(&worker) <= REMAP_PREOPEN_BYTES_PER_PARTITION / 2,
                            "copy admission worker must fit the pre-open allowance"
                        );
                        worker
                    },
                ))
                .buffer_unordered(max_concurrency);

            while let Some(res) = stream.next().await {
                match res {
                    Ok((idx, _, Some(part_files))) => {
                        completed[idx] = Some(part_files);
                    }
                    Ok((idx, part_id, None)) => {
                        deferred_exclusive.push((idx, part_id));
                    }
                    Err(err) => {
                        cancel_siblings.store(true, std::sync::atomic::Ordering::Release);
                        budget_semaphore.close();
                        drop(stream);
                        remap_budget::drain_dictionary_work().await;
                        return Err(err);
                    }
                }
            }
        }

        // Second pass: run any deferred oversized partitions sequentially with
        // 0 concurrent peers so 100% of available_budget_bytes is available
        // without nested semaphore acquisition or deadlock.
        if !deferred_exclusive.is_empty() {
            remap_budget::drain_dictionary_work().await;
        }
        for (idx, part_id) in deferred_exclusive {
            let result = run_partition(part_id, true).await;
            if result.is_err() {
                remap_budget::drain_dictionary_work().await;
            }
            match result? {
                PartitionRemapResult::Done(part_files) => {
                    completed[idx] = Some(part_files);
                }
                PartitionRemapResult::NeedsExclusiveRetry
                | PartitionRemapResult::CopyAfterAdmission(_) => {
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
    pub(super) async fn remap_concurrency(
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
}

pub(super) fn estimate_doc_write_batch_bytes_for_rows(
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

pub(in crate::scalar::inverted) fn estimate_doc_write_batch_bytes(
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
fn estimate_fixed_doc_output_bytes(
    write_store: &dyn IndexStore,
    identity_column: &str,
    coord_rank: usize,
    surviving_docs_count: usize,
    doc_schema: Option<&lance_core::datatypes::Schema>,
    doc_row_bytes: usize,
    covered: &[FieldId],
    src_doc_file_bytes: Option<u64>,
) -> Option<u64> {
    let surviving_docs = surviving_docs_count as u64;
    let surviving_resident = surviving_docs_count.saturating_mul(doc_row_bytes) as u64;
    let base_bytes = src_doc_file_bytes.unwrap_or(0).max(surviving_resident);
    let base_cols = 2usize.saturating_add(usize::from(coord_rank > 0));
    let (payload_bytes, num_columns) = if covered.is_empty()
        && let Some((doc_cols, _)) = document_columns(write_store)
    {
        let base_schema = DocSet::batch_schema_for(identity_column, coord_rank);
        let full_schema = doc_cols.schema(&base_schema);
        let fixed_extra_row_bytes: usize = full_schema
            .fields
            .iter()
            .skip(base_schema.fields.len())
            .try_fold(0usize, |acc, field| {
                acc.checked_add(fixed_data_type_width(field.data_type())?)
            })?;
        (
            base_bytes.saturating_add(surviving_docs.saturating_mul(fixed_extra_row_bytes as u64)),
            full_schema.fields.len(),
        )
    } else if !covered.is_empty() {
        let schema = doc_schema?;
        let Some(carried) = crate::scalar::inverted::covering_document_fields(schema, covered)
        else {
            let framing = lance_file_framing_overhead_bytes(base_bytes, surviving_docs, base_cols);
            return Some(base_bytes.saturating_add(framing));
        };
        let fixed_extra_row_bytes: usize = carried.values().try_fold(0usize, |acc, field| {
            acc.checked_add(fixed_data_type_width(&field.data_type())?)
        })?;
        (
            base_bytes.max(
                surviving_resident
                    .saturating_add(surviving_docs.saturating_mul(fixed_extra_row_bytes as u64)),
            ),
            base_cols.saturating_add(carried.len()),
        )
    } else {
        (base_bytes, base_cols)
    };
    let framing = lance_file_framing_overhead_bytes(payload_bytes, surviving_docs, num_columns);
    Some(payload_bytes.saturating_add(framing))
}

/// Selects the destination store and exact upload memory bound for writing
/// `docs.lance`:
/// - Known fixed-width output (`!doc_format_may_expand` with fixed-width
///   covering columns): charges `index_file_write_upload_bound_bytes` including
///   physical Lance V2 framing overhead and wraps non-local `LanceIndexStore`s
///   with `index_store_with_upload_memory_cap` while preserving native growing
///   multipart parts (up to 2.5 TB).
/// - Unknown/expanding output (`doc_format_may_expand` or variable-width
///   covering): delegates to `select_unknown_size_upload_store_and_bound`
///   (growing parts + runtime cap on cloud stores, `256 KiB + 2 MiB` on local,
///   fail-closed `usize::MAX` on in-memory/opaque stores).
#[allow(clippy::too_many_arguments)]
pub(super) fn select_doc_write_store_and_upload_bound_for_rows(
    write_store: &dyn IndexStore,
    identity_column: &str,
    coord_rank: usize,
    surviving_docs_count: usize,
    doc_schema: Option<&lance_core::datatypes::Schema>,
    doc_row_bytes: usize,
    covered: &[FieldId],
    src_doc_file_bytes: Option<u64>,
    doc_format_may_expand: bool,
) -> (Arc<dyn IndexStore>, usize) {
    let fixed_output_bytes = estimate_fixed_doc_output_bytes(
        write_store,
        identity_column,
        coord_rank,
        surviving_docs_count,
        doc_schema,
        doc_row_bytes,
        covered,
        src_doc_file_bytes,
    );
    if !doc_format_may_expand && let Some(est_output) = fixed_output_bytes {
        let bound = index_file_write_upload_bound_bytes(write_store, Some(est_output));
        let store = if bound < usize::MAX {
            index_store_with_upload_memory_cap(write_store, bound)
        } else {
            write_store.clone_arc()
        };
        return (store, bound);
    }
    let surviving_resident = surviving_docs_count.saturating_mul(doc_row_bytes) as u64;
    let min_known_output = fixed_output_bytes
        .unwrap_or_else(|| src_doc_file_bytes.unwrap_or(0).max(surviving_resident));
    select_unknown_size_upload_store_and_bound(write_store, min_known_output)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::scalar::inverted) fn select_doc_write_store_and_upload_bound(
    write_store: &dyn IndexStore,
    docs: &DocSet,
    doc_schema: Option<&lance_core::datatypes::Schema>,
    doc_row_bytes: usize,
    covered: &[FieldId],
    src_doc_file_bytes: Option<u64>,
    doc_format_may_expand: bool,
) -> (Arc<dyn IndexStore>, usize) {
    select_doc_write_store_and_upload_bound_for_rows(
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

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_doc_write_upload_bound_for_rows(
    write_store: &dyn IndexStore,
    identity_column: &str,
    coord_rank: usize,
    surviving_docs_count: usize,
    doc_schema: Option<&lance_core::datatypes::Schema>,
    doc_row_bytes: usize,
    covered: &[FieldId],
    src_doc_file_bytes: Option<u64>,
    doc_format_may_expand: bool,
) -> usize {
    if doc_format_may_expand {
        return index_file_write_unknown_size_upload_bound_bytes(write_store);
    }
    match estimate_fixed_doc_output_bytes(
        write_store,
        identity_column,
        coord_rank,
        surviving_docs_count,
        doc_schema,
        doc_row_bytes,
        covered,
        src_doc_file_bytes,
    ) {
        Some(est_output) => index_file_write_upload_bound_bytes(write_store, Some(est_output)),
        None => index_file_write_unknown_size_upload_bound_bytes(write_store),
    }
}

pub(super) fn fixed_data_type_width(dt: &arrow_schema::DataType) -> Option<usize> {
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

pub(super) fn document_columns(
    store: &dyn IndexStore,
) -> Option<(&dyn FtsDocumentColumns, Option<u64>)> {
    store
        .as_any()
        .downcast_ref::<LanceIndexStore>()
        .and_then(|store| store.fts_document_columns())
}

/// The caller verified that every document keeps its original identity and ordinal.
pub(super) async fn refresh_covering_documents(
    reader: &dyn crate::scalar::IndexReader,
    identity: &'static str,
    (columns, budget): (&dyn FtsDocumentColumns, Option<u64>),
    store: &dyn IndexStore,
    path: &str,
) -> Result<IndexFile> {
    let mut projection = vec![identity, NUM_TOKEN_COL];
    projection.extend(
        crate::scalar::inverted::stored_document_coordinates(reader.schema())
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
    let total_key = crate::scalar::inverted::documents::TOTAL_TOKENS_KEY;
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
pub(super) fn token_schema_matches_format(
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
pub(super) fn doc_schema_matches_for_copy(
    reader: &dyn crate::scalar::IndexReader,
    dest_store: &dyn IndexStore,
    docs: &DocSet,
    covered: &[FieldId],
) -> bool {
    if document_columns(dest_store).is_some() {
        return false;
    }
    let schema = reader.schema();
    if !schema
        .metadata
        .contains_key(crate::scalar::inverted::documents::TOTAL_TOKENS_KEY)
    {
        return false;
    }
    let expected_base_fields = 2 + docs.coordinate_rank();
    if covered.is_empty() {
        return schema.fields.len() == expected_base_fields
            && !schema.metadata.contains_key("covering_field_ids")
            && !schema
                .metadata
                .contains_key(crate::scalar::inverted::COVERING_SOURCE);
    }
    let declared =
        crate::scalar::inverted::covering_document_fields(schema, covered).unwrap_or_default();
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
pub(super) fn remap_concurrency(
    max_partitions: usize,
    budget_bytes: u64,
    largest_working_set_bytes: u64,
) -> usize {
    let by_memory = budget_bytes / largest_working_set_bytes.max(1);
    max_partitions
        .min(usize::try_from(by_memory).unwrap_or(usize::MAX))
        .max(1)
}

pub(in crate::scalar::inverted) struct RemappedColumns<'a> {
    reader: Arc<dyn crate::scalar::IndexReader>,
    src_store: &'a dyn IndexStore,
    doc_path: &'a str,
    cached_meta: Option<std::sync::Weak<lance_file::reader::CachedFileMetadata>>,
    removed: &'a [u32],
    fields: &'a [FieldId],
    batch_bytes: Option<u64>,
    strict_read_budget_bytes: Option<usize>,
}

#[cfg(test)]
impl<'a> RemappedColumns<'a> {
    pub(super) fn new_for_test(
        reader: Arc<dyn crate::scalar::IndexReader>,
        src_store: &'a dyn IndexStore,
        doc_path: &'a str,
        fields: &'a [FieldId],
        removed: &'a [u32],
        batch_bytes: Option<u64>,
    ) -> Self {
        Self {
            reader,
            src_store,
            doc_path,
            cached_meta: None,
            removed,
            fields,
            batch_bytes,
            strict_read_budget_bytes: None,
        }
    }
}

/// Plans the disjoint `(effective_doc_upload_cap, strict_covering_read_budget)`
/// pair for a document write phase under strict memory accounting:
/// - When carried covering columns are present on a growing-part cloud store
///   in exclusive mode, first validates actual covering read demand against
///   the initial budget remaining after `doc_upload_bound`, then allocates only
///   the leftover disjoint headroom to `effective_doc_upload_cap`. This avoids
///   rejecting fittable covering rewrites via arbitrary fixed headroom splits
///   while guaranteeing `non_covering_fixed + upload_cap + covering_budget <= doc_phase_budget`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn plan_strict_doc_upload_and_covering_budget(
    write_store: &dyn IndexStore,
    docs: &DocSet,
    identity_column: &'static str,
    doc_phase_budget: usize,
    non_covering_fixed_bytes: usize,
    doc_stage_non_covering_base: usize,
    doc_upload_bound: usize,
    exclusive_mode: bool,
    strict_memory_limit: bool,
    probe_carried: Option<RemappedColumns<'_>>,
) -> Result<(usize, Option<usize>)> {
    if !strict_memory_limit {
        return Ok((doc_upload_bound, None));
    }
    let Some(mut carried) = probe_carried else {
        let min_required = doc_stage_non_covering_base.saturating_add(doc_upload_bound);
        if exclusive_mode {
            let Some(effective_doc_upload_cap) = exclusive_runtime_upload_cap(
                write_store,
                doc_upload_bound,
                doc_phase_budget.saturating_sub(doc_stage_non_covering_base),
            ) else {
                return Err(remap_budget::refusal(format!(
                    "FTS document write requires {min_required} bytes \
                     (base={doc_stage_non_covering_base}, upload={doc_upload_bound}), \
                     exceeding strict memory budget {doc_phase_budget} bytes"
                )));
            };
            return Ok((effective_doc_upload_cap, None));
        }
        if min_required > doc_phase_budget {
            return Err(remap_budget::refusal(format!(
                "FTS document write requires {min_required} bytes \
                 (base={doc_stage_non_covering_base}, upload={doc_upload_bound}), \
                 exceeding strict memory budget {doc_phase_budget} bytes"
            )));
        }
        return Ok((doc_upload_bound, None));
    };
    if exclusive_mode
        && index_store_enforces_runtime_upload_cap(write_store)
        && doc_upload_bound < usize::MAX
    {
        let min_upload =
            doc_upload_bound.min(lance_io::object_writer::initial_upload_size().max(1));
        let remaining = doc_phase_budget.saturating_sub(non_covering_fixed_bytes);
        if remaining < min_upload {
            return Err(remap_budget::refusal(format!(
                "FTS covering document write requires at least {} bytes \
                 (fixed={non_covering_fixed_bytes}, upload={doc_upload_bound}), \
                 exceeding strict memory budget {doc_phase_budget} bytes",
                non_covering_fixed_bytes.saturating_add(doc_upload_bound)
            )));
        }
        carried.strict_read_budget_bytes = Some(remaining.saturating_sub(min_upload));
        let peak_covering_read_bytes =
            validate_remapped_docs_read_budget(docs, identity_column, &carried).await?;
        let available_for_upload = doc_phase_budget
            .saturating_sub(non_covering_fixed_bytes.saturating_add(peak_covering_read_bytes));
        let Some(effective_doc_upload_cap) =
            exclusive_runtime_upload_cap(write_store, doc_upload_bound, available_for_upload)
        else {
            return Err(remap_budget::refusal(format!(
                "FTS covering document write requires at least {} bytes \
                 (fixed={non_covering_fixed_bytes}, covering={peak_covering_read_bytes}, \
                 upload={doc_upload_bound}), exceeding strict memory budget \
                 {doc_phase_budget} bytes",
                non_covering_fixed_bytes
                    .saturating_add(peak_covering_read_bytes)
                    .saturating_add(doc_upload_bound)
            )));
        };
        let strict_covering_read_budget = doc_phase_budget
            .saturating_sub(non_covering_fixed_bytes.saturating_add(effective_doc_upload_cap));
        return Ok((effective_doc_upload_cap, Some(strict_covering_read_budget)));
    }
    let min_fixed_with_upload = non_covering_fixed_bytes.saturating_add(doc_upload_bound);
    if min_fixed_with_upload > doc_phase_budget {
        return Err(remap_budget::refusal(format!(
            "FTS covering document write requires at least {min_fixed_with_upload} bytes \
             (fixed={non_covering_fixed_bytes}, upload={doc_upload_bound}), \
             exceeding strict memory budget {doc_phase_budget} bytes"
        )));
    }
    let initial_covering_budget = doc_phase_budget.saturating_sub(min_fixed_with_upload);
    Ok((doc_upload_bound, Some(initial_covering_budget)))
}

pub(super) async fn validate_remapped_docs_read_budget(
    docs: &DocSet,
    identity_column: &'static str,
    carried: &RemappedColumns<'_>,
) -> Result<usize> {
    let Some(strict_budget) = carried.strict_read_budget_bytes else {
        return Ok(0);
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
    let declared =
        crate::scalar::inverted::covering_document_fields(carried.reader.schema(), carried.fields)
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
        return Ok(0);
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
    let mut max_batch_peak = 0usize;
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
            return Err(remap_budget::refusal(format!(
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
            return Err(remap_budget::refusal(format!(
                "FTS carried covering batch rows {start}..{end} requires \
                 {known_batch_bytes} bytes (base={base_batch_bytes}, \
                 fixed_read={fixed_read_bytes}, fixed_filter={fixed_filter_bytes}), \
                 exceeding strict memory budget {strict_budget} bytes"
            )));
        }
        let var_bytes = if !variable_names.is_empty() {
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
            .await?
        } else {
            0
        };
        max_batch_peak = max_batch_peak.max(known_batch_bytes.saturating_add(var_bytes));
    }
    Ok(max_batch_peak)
}

/// The same removed ordinals that compact the postings compact their values.
/// Read in bounded source ranges, so gaps never cause a whole payload to load.
pub(super) async fn write_remapped_docs(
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
    let declared = crate::scalar::inverted::covering_document_fields(reader.schema(), fields)
        .unwrap_or_default();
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
        if let Some(source) = reader
            .schema()
            .metadata
            .get(crate::scalar::inverted::COVERING_SOURCE)
        {
            metadata.insert(
                crate::scalar::inverted::COVERING_SOURCE.into(),
                source.clone(),
            );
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
                    return Err(remap_budget::refusal(format!(
                        "FTS carried covering batch rows {start}..{end} requires \
                         {known_batch_bytes} bytes (base={base_batch_bytes}, \
                         fixed_read={fixed_read_bytes}, fixed_filter={fixed_filter_bytes}), \
                         exceeding strict memory budget {strict_budget} bytes"
                    )));
                }
                if !variable_names.is_empty() {
                    let remaining = strict_budget.saturating_sub(known_batch_bytes);
                    let _ = crate::scalar::lance_format::check_index_file_variable_read_budget(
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
            crate::scalar::inverted::documents::TOTAL_TOKENS_KEY.to_owned(),
            total_tokens.to_string(),
        )]))
        .await
}
