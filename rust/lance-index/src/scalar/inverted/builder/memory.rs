// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cgroup-aware memory budgets and write sizing for FTS builds and merges.

use std::sync::Arc;

use arrow_array::{RecordBatch, cast::AsArray};
use arrow_schema::{DataType, Schema};
use lance_arrow::DataTypeExt;
use lance_core::memory::{cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes};
use lance_core::{Error, Result};

use super::{
    InvertedIndexParams, LANCE_FTS_NUM_SHARDS, LANCE_FTS_PARTITION_SIZE,
    LANCE_FTS_WRITE_QUEUE_SIZE, MERGE_WORKING_SET_DEN, MERGE_WORKING_SET_NUM, POSTING_BATCH_BYTES,
};
use crate::scalar::IndexStore;
use crate::scalar::inverted::index::POSTING_READ_CHUNK_TARGET_BYTES;
use crate::scalar::lance_format::LanceIndexStore;

const MIN_CONSTRAINED_WORKER_SHARE_BYTES: u64 = 32 << 20;
const MAX_CONSTRAINED_DEFAULT_WORKERS: usize = 2;
const MIN_CONSTRAINED_WRITE_BUFFER_BYTES: u64 = 1 << 20;
const MAX_CONSTRAINED_WRITE_BUFFER_BYTES: u64 = 8 << 20;
const MIN_CONSTRAINED_POSTING_BATCH_BYTES: u64 = 512 << 10;
const MIN_CONSTRAINED_READ_CHUNK_BYTES: u64 = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionWriteOptions {
    pub(super) posting_batch_bytes: usize,
    pub(super) write_queue_size: usize,
    pub(super) sequential_writes: bool,
}

impl Default for PartitionWriteOptions {
    fn default() -> Self {
        Self {
            posting_batch_bytes: POSTING_BATCH_BYTES,
            write_queue_size: (*LANCE_FTS_WRITE_QUEUE_SIZE).max(1),
            sequential_writes: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FtsBuildMemoryPolicy {
    pub(super) worker_memory_limit_bytes: u64,
    /// Hard single-document rejection limit. `None` when the flush threshold was
    /// lowered automatically by constrained-cgroup sizing so valid documents above
    /// the soft flush target are accepted and immediately flushed regardless of
    /// whether they arrive first or after a smaller document.
    pub(super) single_doc_memory_limit_bytes: Option<u64>,
    pub(super) write_buffer_bytes: Option<u64>,
    pub(super) covering_read_bytes: Option<u64>,
    pub(super) write_options: PartitionWriteOptions,
    pub(super) constrained_cgroup_limit: Option<u64>,
}

fn env_var_present(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

pub(super) fn resolve_num_workers_for_limit(
    params: &InvertedIndexParams,
    max_workers: usize,
    env_num_shards: Option<usize>,
    default_num_shards: usize,
    cgroup_limit: Option<u64>,
) -> usize {
    let max_workers = max_workers.max(1);
    if let Some(requested) = params.num_workers {
        return requested.clamp(1, max_workers);
    }
    if let Some(env_workers) = env_num_shards {
        return env_workers.clamp(1, max_workers);
    }
    if let Some(limit) = constrained_cgroup_limit_bytes(cgroup_limit) {
        let total_budget = (limit / 4).max(1);
        let by_memory = (total_budget / MIN_CONSTRAINED_WORKER_SHARE_BYTES) as usize;
        return by_memory
            .clamp(1, MAX_CONSTRAINED_DEFAULT_WORKERS)
            .min(max_workers);
    }
    default_num_shards.clamp(1, max_workers)
}

/// Everything FTS memory sizing depends on besides the worker count, captured
/// once per builder so every stage of a build sizes itself from the same inputs.
/// The worker count stays a per-stage input because it follows the caller's
/// current compute-concurrency scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FtsBuildMemoryInputs {
    /// Total budget across workers from `memory_limit_mb`, held in bytes so
    /// tests can force multi-partition builds without MiB-sized corpora.
    pub(super) explicit_limit_bytes: Option<u64>,
    pub(super) env_partition_size_mib: Option<u64>,
    pub(super) default_partition_size_mib: u64,
    pub(super) env_write_queue_size: Option<usize>,
    pub(super) default_write_queue_size: usize,
    pub(super) cgroup_limit: Option<u64>,
}

impl FtsBuildMemoryInputs {
    pub(super) fn capture(params: &InvertedIndexParams) -> Self {
        Self {
            // Oversized limits are rejected by `validate_memory_limit` before a
            // build reads this.
            explicit_limit_bytes: params
                .memory_limit_mb
                .map(|mib| mib.saturating_mul(1 << 20)),
            env_partition_size_mib: env_var_present("LANCE_FTS_PARTITION_SIZE")
                .then(|| *LANCE_FTS_PARTITION_SIZE),
            default_partition_size_mib: *LANCE_FTS_PARTITION_SIZE,
            env_write_queue_size: env_var_present("LANCE_FTS_WRITE_QUEUE_SIZE")
                .then(|| *LANCE_FTS_WRITE_QUEUE_SIZE),
            default_write_queue_size: *LANCE_FTS_WRITE_QUEUE_SIZE,
            cgroup_limit: cgroup_memory_limit_bytes(),
        }
    }

    pub(super) fn policy(&self, num_workers: usize) -> FtsBuildMemoryPolicy {
        let num_workers = num_workers.max(1) as u64;
        let constrained = constrained_cgroup_limit_bytes(self.cgroup_limit);

        let (worker_memory_limit_bytes, single_doc_memory_limit_bytes) =
            if let Some(explicit_limit_bytes) = self.explicit_limit_bytes {
                let limit = explicit_limit_bytes / num_workers;
                (limit, Some(limit))
            } else if let Some(env_mib) = self.env_partition_size_mib {
                let limit = env_mib << 20;
                (limit, Some(limit))
            } else if let Some(limit) = constrained {
                let total_budget = (limit / 4).max(1);
                let worker_limit = (total_budget / (num_workers.saturating_mul(2))).max(1);
                (worker_limit, None)
            } else {
                let limit = self.default_partition_size_mib << 20;
                (limit, Some(limit))
            };

        let (write_buffer_bytes, write_options) = if let Some(limit) = constrained {
            let clamped_limit = limit.max(1);
            let write_buffer = (limit / 64)
                .clamp(
                    MIN_CONSTRAINED_WRITE_BUFFER_BYTES,
                    MAX_CONSTRAINED_WRITE_BUFFER_BYTES,
                )
                .min(clamped_limit);
            let posting_batch = (limit / 64)
                .clamp(
                    MIN_CONSTRAINED_POSTING_BATCH_BYTES,
                    POSTING_BATCH_BYTES as u64,
                )
                .min(clamped_limit) as usize;
            let write_queue = self.env_write_queue_size.unwrap_or(1).max(1);
            (
                Some(write_buffer),
                PartitionWriteOptions {
                    posting_batch_bytes: posting_batch.max(1),
                    write_queue_size: write_queue,
                    sequential_writes: true,
                },
            )
        } else {
            (
                None,
                PartitionWriteOptions {
                    posting_batch_bytes: POSTING_BATCH_BYTES,
                    write_queue_size: self
                        .env_write_queue_size
                        .unwrap_or(self.default_write_queue_size)
                        .max(1),
                    sequential_writes: false,
                },
            )
        };

        // Leave space for postings, the writer and simultaneous workers. An explicit
        // partition size can exceed the memory available to this process. Any finite
        // cgroup limit also bounds covering gathers so variable-width columns cannot
        // materialize an 8,192-row batch inside a strict cgroup.
        let covering_read_bytes = (self.explicit_limit_bytes.is_some()
            || self.env_partition_size_mib.is_some()
            || self.cgroup_limit.is_some())
        .then(|| {
            (worker_memory_limit_bytes / 4)
                .min(
                    self.cgroup_limit
                        .map_or(u64::MAX, |limit| limit / num_workers / 8),
                )
                .min(write_options.posting_batch_bytes as u64)
                .max(1)
        });
        FtsBuildMemoryPolicy {
            worker_memory_limit_bytes,
            covering_read_bytes,
            single_doc_memory_limit_bytes,
            write_buffer_bytes,
            write_options,
            constrained_cgroup_limit: constrained,
        }
    }

    /// The working-set budget for merging partitions at finalize.
    pub(super) fn finalize_budget_bytes(&self, worker_memory_limit_bytes: u64) -> u64 {
        if let Some(explicit_limit_bytes) = self.explicit_limit_bytes {
            return explicit_limit_bytes;
        }
        let default_budget = worker_memory_limit_bytes
            .saturating_mul(MERGE_WORKING_SET_NUM / MERGE_WORKING_SET_DEN + 1);
        if self.env_partition_size_mib.is_some() {
            return default_budget;
        }
        if let Some(limit) = constrained_cgroup_limit_bytes(self.cgroup_limit) {
            return (limit / 4).max(1);
        }
        if let Some(limit) = self.cgroup_limit {
            return default_budget.min((limit / 2).max(1));
        }
        default_budget
    }

    /// The memory all tokenizing workers may hold together.
    pub(super) fn total_worker_budget_bytes(&self, num_workers: usize) -> Result<u64> {
        self.explicit_limit_bytes
            .or_else(|| {
                self.policy(num_workers)
                    .worker_memory_limit_bytes
                    .checked_mul(num_workers as u64)
            })
            .ok_or_else(|| {
                Error::invalid_input("FTS total worker memory budget overflow".to_string())
            })
    }
}

pub(super) fn validate_memory_limit(params: &InvertedIndexParams) -> Result<()> {
    match params.memory_limit_mb {
        Some(mib) if mib.checked_mul(1 << 20).is_none() => Err(Error::invalid_input(format!(
            "FTS memory_limit_mb {mib} overflows a byte count"
        ))),
        _ => Ok(()),
    }
}

pub(super) fn resolve_num_workers_with_cgroup(
    params: &InvertedIndexParams,
    max_workers: usize,
) -> usize {
    let env_num_shards = env_var_present("LANCE_FTS_NUM_SHARDS").then(|| *LANCE_FTS_NUM_SHARDS);
    resolve_num_workers_for_limit(
        params,
        max_workers,
        env_num_shards,
        *LANCE_FTS_NUM_SHARDS,
        cgroup_memory_limit_bytes(),
    )
}

pub(in super::super) fn constrained_posting_read_chunk_target_bytes(
    cgroup_limit: Option<u64>,
) -> u64 {
    if let Some(limit) = constrained_cgroup_limit_bytes(cgroup_limit) {
        (limit / 64)
            .clamp(
                MIN_CONSTRAINED_READ_CHUNK_BYTES,
                POSTING_READ_CHUNK_TARGET_BYTES,
            )
            .min(limit.max(1))
    } else {
        POSTING_READ_CHUNK_TARGET_BYTES
    }
}

/// Bound a gather before it allocates the Arrow payload. With a constrained
/// budget, an unknown-width value can only be requested one row at a time.
pub(super) fn covering_batch_rows(schema: &Schema, budget: Option<u64>) -> usize {
    let width = covering_row_bytes(schema, |_| budget.is_none().then_some(8));
    covering_rows_for_width(width.unwrap_or(u64::MAX), budget)
}

// A sliced Arrow array may share a much larger buffer. Offset differences
// measure the actual values, including empty or null entries, without copying.
fn max_offset_bytes<T: Copy + Into<i64>>(offsets: &[T]) -> u64 {
    let max = offsets
        .windows(2)
        .map(|p| p[1].into() - p[0].into())
        .max()
        .unwrap_or(0);
    max as u64 + 2 * size_of::<T>() as u64
}

/// Sum per-column maxima from the decoded run. This bounds even a short
/// range containing an outlier, independently of encoding or compression.
pub(super) fn max_covering_row_bytes(batch: &RecordBatch) -> u64 {
    covering_row_bytes(batch.schema_ref(), |i| {
        let column = batch.column(i);
        Some(match column.data_type() {
            DataType::Utf8 => max_offset_bytes(column.as_string::<i32>().value_offsets()),
            DataType::LargeUtf8 => max_offset_bytes(column.as_string::<i64>().value_offsets()),
            DataType::Binary => max_offset_bytes(column.as_binary::<i32>().value_offsets()),
            DataType::LargeBinary => max_offset_bytes(column.as_binary::<i64>().value_offsets()),
            _ => return None,
        })
    })
    .unwrap_or(u64::MAX)
}

fn covering_row_bytes(
    schema: &Schema,
    variable_bytes: impl Fn(usize) -> Option<u64>,
) -> Option<u64> {
    let mut row_bytes = 0u64;
    for (i, field) in schema.fields.iter().enumerate() {
        let width = match field.data_type() {
            DataType::Boolean => 1,
            dt => dt
                .byte_width_opt()
                .map(|w| w as u64)
                .or_else(|| variable_bytes(i))?,
        };
        row_bytes = row_bytes
            .saturating_add(width)
            .saturating_add(u64::from(field.is_nullable()));
    }
    Some(row_bytes)
}

pub(super) fn covering_rows_for_width(row_bytes: u64, budget: Option<u64>) -> usize {
    let bytes = budget.unwrap_or(u64::MAX).min(POSTING_BATCH_BYTES as u64);
    (bytes / row_bytes.max(1)).clamp(1, 8192) as usize
}

pub(super) fn with_covering_read_budget(
    store: Arc<dyn IndexStore>,
    budget: Option<u64>,
) -> Arc<dyn IndexStore> {
    if let Some(bytes) = budget
        && let Some(lance) = store.as_any().downcast_ref::<LanceIndexStore>()
        && lance.fts_document_columns().is_some()
    {
        let mut bounded = lance.clone();
        bounded.fts_document_batch_bytes = Some(
            bounded
                .fts_document_batch_bytes
                .map_or(bytes, |current| current.min(bytes)),
        );
        return Arc::new(bounded);
    }
    store
}

pub(super) fn bounded_write_store(
    store: &dyn IndexStore,
    policy: &FtsBuildMemoryPolicy,
) -> Result<Arc<dyn IndexStore>> {
    let store = if let Some(bytes) = policy.write_buffer_bytes {
        match store.with_write_buffer_size(bytes.max(1)) {
            Ok(bounded) => bounded,
            Err(Error::NotSupported { .. }) => store.clone_arc(),
            Err(err) => return Err(err),
        }
    } else {
        store.clone_arc()
    };
    Ok(with_covering_read_budget(store, policy.covering_read_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_num_workers_for_limit_precedence() {
        let default = InvertedIndexParams::default();
        assert_eq!(
            resolve_num_workers_for_limit(&default, 16, None, 16, None),
            16
        );
        assert_eq!(
            resolve_num_workers_for_limit(&default, 16, None, 16, Some(4 << 30)),
            16
        );
        // 256 MiB -> total_budget = 64 MiB -> 2 workers
        assert_eq!(
            resolve_num_workers_for_limit(&default, 16, None, 16, Some(256 << 20)),
            2
        );
        // 128 MiB -> total_budget = 32 MiB -> 1 worker
        assert_eq!(
            resolve_num_workers_for_limit(&default, 16, None, 16, Some(128 << 20)),
            1
        );
        // Explicit env var overrides constrained cgroup
        assert_eq!(
            resolve_num_workers_for_limit(&default, 16, Some(6), 16, Some(256 << 20)),
            6
        );
        // Explicit param overrides both env and cgroup
        let explicit = InvertedIndexParams::default().num_workers(5);
        assert_eq!(
            resolve_num_workers_for_limit(&explicit, 16, Some(6), 16, Some(256 << 20)),
            5
        );
    }

    fn memory_inputs(
        explicit_limit_bytes: Option<u64>,
        env_partition_size_mib: Option<u64>,
        env_write_queue_size: Option<usize>,
        cgroup_limit: Option<u64>,
    ) -> FtsBuildMemoryInputs {
        FtsBuildMemoryInputs {
            explicit_limit_bytes,
            env_partition_size_mib,
            default_partition_size_mib: 2048,
            env_write_queue_size,
            default_write_queue_size: 4,
            cgroup_limit,
        }
    }

    #[test]
    fn test_build_memory_policy_precedence() {
        // Uncapped host preserves 2048 MiB default and hard single-doc limit.
        let uncapped = memory_inputs(None, None, None, None).policy(16);
        assert_eq!(uncapped.worker_memory_limit_bytes, 2048 << 20);
        assert_eq!(uncapped.single_doc_memory_limit_bytes, Some(2048 << 20));
        assert_eq!(uncapped.write_buffer_bytes, None);
        assert_eq!(uncapped.covering_read_bytes, None);
        assert!(!uncapped.write_options.sequential_writes);
        assert_eq!(uncapped.write_options.write_queue_size, 4);

        // 256 MiB cgroup with 2 workers: 64 MiB total / (2 * 2) = 16 MiB soft flush target,
        // no hard single-doc rejection, 4 MiB write buffer/batch, queue=1, sequential writes.
        let constrained = memory_inputs(None, None, None, Some(256 << 20)).policy(2);
        assert_eq!(constrained.worker_memory_limit_bytes, 16 << 20);
        assert_eq!(constrained.single_doc_memory_limit_bytes, None);
        assert_eq!(constrained.write_buffer_bytes, Some(4 << 20));
        assert_eq!(constrained.covering_read_bytes, Some(4 << 20));
        assert_eq!(constrained.write_options.posting_batch_bytes, 4 << 20);
        assert_eq!(constrained.write_options.write_queue_size, 1);
        assert!(constrained.write_options.sequential_writes);

        // An explicit limit preserves caller's hard single-doc limit even in 256 MiB cgroup.
        let policy = memory_inputs(Some(64 << 20), None, None, Some(256 << 20)).policy(2);
        assert_eq!(policy.worker_memory_limit_bytes, 32 << 20);
        assert_eq!(policy.single_doc_memory_limit_bytes, Some(32 << 20));

        let crowded = memory_inputs(Some(4096 << 20), None, None, Some(256 << 20)).policy(128);
        assert_eq!(crowded.covering_read_bytes, Some(256 << 10));

        // Explicit env LANCE_FTS_PARTITION_SIZE and LANCE_FTS_WRITE_QUEUE_SIZE take precedence.
        let env_override = memory_inputs(None, Some(128), Some(3), Some(256 << 20)).policy(2);
        assert_eq!(env_override.worker_memory_limit_bytes, 128 << 20);
        assert_eq!(env_override.single_doc_memory_limit_bytes, Some(128 << 20));
        assert_eq!(env_override.write_options.write_queue_size, 3);

        // Any finite cgroup (>= 2 GiB) still bounds covering reads so variable-width
        // covering columns cannot materialize 8,192 rows unboundedly.
        let cgroup_2gib = memory_inputs(None, None, None, Some(2 << 30)).policy(16);
        assert_eq!(cgroup_2gib.covering_read_bytes, Some(8 << 20));
    }

    #[test]
    fn test_build_memory_explicit_limit_is_byte_granular() {
        let params = InvertedIndexParams::default().memory_limit_mb(3);
        assert_eq!(
            FtsBuildMemoryInputs::capture(&params).explicit_limit_bytes,
            Some(3 << 20)
        );

        let sub_mib = memory_inputs(Some(512 << 10), None, None, None);
        let policy = sub_mib.policy(2);
        assert_eq!(policy.worker_memory_limit_bytes, 256 << 10);
        assert_eq!(policy.single_doc_memory_limit_bytes, Some(256 << 10));
        assert_eq!(policy.covering_read_bytes, Some(64 << 10));
        assert_eq!(sub_mib.finalize_budget_bytes(256 << 10), 512 << 10);
        assert_eq!(sub_mib.total_worker_budget_bytes(2).unwrap(), 512 << 10);

        assert!(validate_memory_limit(&params).is_ok());
        let err = validate_memory_limit(&InvertedIndexParams::default().memory_limit_mb(u64::MAX))
            .unwrap_err();
        assert!(err.to_string().contains("memory_limit_mb"), "{err}");
    }

    #[test]
    fn test_total_worker_budget_without_explicit_limit() {
        assert_eq!(
            memory_inputs(None, Some(64), None, None)
                .total_worker_budget_bytes(4)
                .unwrap(),
            256 << 20
        );
        let err = memory_inputs(None, Some(u64::MAX >> 20), None, None)
            .total_worker_budget_bytes(4)
            .unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");
    }

    #[test]
    fn test_finalize_budget_bytes_precedence() {
        let worker_limit = 2048 << 20;
        // Uncapped keeps 5 * worker_limit = 10 GiB.
        assert_eq!(
            memory_inputs(None, None, None, None).finalize_budget_bytes(worker_limit),
            5 * worker_limit
        );
        // 256 GiB host keeps 10 GiB.
        assert_eq!(
            memory_inputs(None, None, None, Some(256 << 30)).finalize_budget_bytes(worker_limit),
            5 * worker_limit
        );
        // 4 GiB pod caps finalize budget to limit / 2 = 2 GiB (instead of 10 GiB).
        assert_eq!(
            memory_inputs(None, None, None, Some(4 << 30)).finalize_budget_bytes(worker_limit),
            2 << 30
        );
        // 256 MiB cgroup caps finalize budget to limit / 4 = 64 MiB.
        assert_eq!(
            memory_inputs(None, None, None, Some(256 << 20)).finalize_budget_bytes(16 << 20),
            64 << 20
        );
        // An explicit limit takes precedence.
        assert_eq!(
            memory_inputs(Some(96 << 20), None, None, Some(256 << 20))
                .finalize_budget_bytes(16 << 20),
            96 << 20
        );
    }

    #[test]
    fn test_covering_batch_rows() {
        use arrow_schema::Field;

        let wide = Field::new("wide", DataType::FixedSizeBinary(65536), true);
        let schema = Schema::new(vec![wide.clone(), wide.clone()]);
        // Both payload columns and their validity bits share the byte target.
        assert_eq!(covering_batch_rows(&schema, Some(4 << 20)), 31);
        assert_eq!(covering_batch_rows(&schema, Some(1024)), 1);
        let mixed = Schema::new(vec![wide, Field::new("text", DataType::Utf8, true)]);
        assert_eq!(covering_batch_rows(&mixed, Some(4 << 20)), 1);
        assert!(covering_batch_rows(&mixed, None) <= 128);
        let narrow = Schema::new(vec![Field::new("flag", DataType::Boolean, false)]);
        assert_eq!(covering_batch_rows(&narrow, None), 8192);
    }

    #[test]
    fn test_constrained_posting_read_chunk_target_bytes() {
        assert_eq!(
            constrained_posting_read_chunk_target_bytes(None),
            POSTING_READ_CHUNK_TARGET_BYTES
        );
        assert_eq!(
            constrained_posting_read_chunk_target_bytes(Some(4 << 30)),
            POSTING_READ_CHUNK_TARGET_BYTES
        );
        assert_eq!(
            constrained_posting_read_chunk_target_bytes(Some(256 << 20)),
            4 << 20
        );
    }
}
