// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded in-memory shuffle reader with seamless RAM-to-disk spill fallback.
//!
//! Avoids local temporary scratch I/O and unnecessary multi-window re-reads
//! whenever a window's quantized output fits comfortably inside the build's
//! shared `MemoryPool` budget. Under tight memory limits (`<= 4 GiB`), the
//! in-memory budget is `0` so tight-RAM cgroup builds stay strictly on the
//! bounded disk-spill path.

use std::sync::Arc;

use arrow_array::{Array, RecordBatch, cast::AsArray, types::UInt32Type};
use arrow_schema::SchemaRef;
use datafusion::execution::memory_pool::{MemoryLimit, MemoryPool};
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::{RecordBatchExt, interleave_batches};
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_index::vector::v3::shuffler::memory::{MemoryPoolBroker, MemoryPoolLease};
use lance_index::vector::v3::shuffler::{
    ShufflePartition, ShufflePartitionWindow, ShufflePartitionWindowPlan, ShuffleReader,
};
use lance_index::vector::{LOSS_METADATA_KEY, PART_ID_COLUMN};
use lance_io::spill::SpillStore;
use lance_io::stream::{BatchStream, RecordBatchStream, RecordBatchStreamAdapter};

use super::super::CONSTRAINED_HEAP_TRIM_LIMIT_BYTES;
use super::super::input::OperationSpillScope;
use super::{EmptyReader, shuffle_window_stream};

/// Upper bound on total RAM (input + partitioned peak) reserved by a single
/// window's in-memory shuffle on ample-memory hosts.
const MAX_IN_MEMORY_SHUFFLE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum rows per materialized partition batch emitted by
/// [`InMemoryShuffleReader`] so downstream merge tasks process bounded chunks.
const IN_MEMORY_PARTITION_CHUNK_ROWS: usize = 8192;

#[cfg(test)]
tokio::task_local! {
    /// Forces `in_memory_shuffle_budget_bytes` to `0` inside disk-spill /
    /// `DiskCapExceeded` halving unit tests that specifically exercise
    /// `TwoFileShuffler` on small fixtures.
    pub(super) static FORCE_DISK_SHUFFLE: bool;
}

/// Compute the maximum RAM budget available for in-memory window shuffling.
///
/// Always returns `0` under constrained memory limits (`<= 4 GiB`) so tight
/// cgroup builds never pin cross-partition shuffle buffers in RAM.
pub(super) fn in_memory_shuffle_budget_bytes(
    pool: &dyn MemoryPool,
    memory_limit: Option<u64>,
    decoded_budget_bytes: usize,
) -> usize {
    #[cfg(test)]
    if FORCE_DISK_SHUFFLE.try_with(|&v| v).unwrap_or(false) {
        return 0;
    }
    if memory_limit.is_some_and(|limit| limit <= CONSTRAINED_HEAP_TRIM_LIMIT_BYTES) {
        return 0;
    }
    let pool_budget = match pool.memory_limit() {
        MemoryLimit::Finite(limit) => limit.saturating_sub(pool.reserved()) / 4,
        MemoryLimit::Infinite | MemoryLimit::Unknown => usize::MAX,
    };
    pool_budget
        .min(decoded_budget_bytes / 2)
        .min(MAX_IN_MEMORY_SHUFFLE_BYTES)
}

/// Maximum buffered input bytes allowed before partitioning in memory so peak
/// `accumulated + partitioned` stays within `in_memory_budget_bytes`.
pub(super) fn in_memory_shuffle_input_cap_bytes(in_memory_budget_bytes: usize) -> usize {
    in_memory_budget_bytes / 2
}

/// In-memory [`ShuffleReader`] holding pre-partitioned quantized batches under
/// an active [`MemoryPoolLease`] until the reader is dropped.
struct InMemoryShuffleReader {
    schema: SchemaRef,
    partitions: Arc<[Vec<RecordBatch>]>,
    partition_counts: Vec<usize>,
    partition_decoded_bytes: Vec<usize>,
    total_loss: f64,
    _lease: MemoryPoolLease,
}

impl InMemoryShuffleReader {
    fn plan_end(&self, start_partition_id: usize, max_decoded_bytes: usize) -> usize {
        let k = self.partitions.len();
        let mut end = (start_partition_id + 1).min(k);
        let mut total = self.partition_decoded_bytes[start_partition_id];
        while end < k {
            let next = total.saturating_add(self.partition_decoded_bytes[end]);
            if next > max_decoded_bytes {
                break;
            }
            total = next;
            end += 1;
        }
        end
    }
}

#[lance_derive::async_trait]
impl ShuffleReader for InMemoryShuffleReader {
    async fn read_partition(
        &self,
        partition_id: usize,
    ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
        if partition_id >= self.partitions.len() || self.partition_counts[partition_id] == 0 {
            return Ok(None);
        }
        let batches = self.partitions[partition_id].clone();
        Ok(Some(Box::new(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream::iter(batches.into_iter().map(Ok)),
        ))))
    }

    fn plan_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindowPlan> {
        if max_decoded_bytes == 0 {
            return Err(Error::invalid_input(
                "max_decoded_bytes must be greater than 0",
            ));
        }
        if start_partition_id >= self.partitions.len() {
            return Err(Error::invalid_input(format!(
                "start_partition_id={} is out of range [0, {})",
                start_partition_id,
                self.partitions.len()
            )));
        }
        let end = self.plan_end(start_partition_id, max_decoded_bytes);
        let estimated_decoded_bytes = self.partition_decoded_bytes[start_partition_id..end]
            .iter()
            .copied()
            .fold(0usize, usize::saturating_add);
        Ok(ShufflePartitionWindowPlan {
            partition_range: start_partition_id..end,
            estimated_decoded_bytes,
        })
    }

    async fn read_partition_window(
        &self,
        start_partition_id: usize,
        max_decoded_bytes: usize,
    ) -> Result<ShufflePartitionWindow> {
        let plan = self.plan_partition_window(start_partition_id, max_decoded_bytes)?;
        let mut partitions = Vec::with_capacity(plan.partition_range.len());
        let mut materialized_bytes = 0usize;
        for partition_id in plan.partition_range.clone() {
            let data = if self.partition_counts[partition_id] == 0 {
                None
            } else {
                materialized_bytes =
                    materialized_bytes.saturating_add(self.partition_decoded_bytes[partition_id]);
                let batches = self.partitions[partition_id].clone();
                Some(Box::new(RecordBatchStreamAdapter::new(
                    Arc::clone(&self.schema),
                    stream::iter(batches.into_iter().map(Ok)),
                ))
                    as Box<dyn RecordBatchStream + Unpin + 'static>)
            };
            partitions.push(ShufflePartition { partition_id, data });
        }
        Ok(ShufflePartitionWindow {
            partition_range: plan.partition_range,
            partitions,
            materialized_decoded_bytes: Some(materialized_bytes),
        })
    }

    fn partition_size(&self, partition_id: usize) -> Result<usize> {
        self.partition_counts
            .get(partition_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "partition_id={} is out of range [0, {})",
                    partition_id,
                    self.partition_counts.len()
                ))
            })
    }

    fn total_loss(&self) -> Option<f64> {
        Some(self.total_loss)
    }
}

struct PartitionedInMemoryBatches {
    schema: SchemaRef,
    partitions: Vec<Vec<RecordBatch>>,
    partition_counts: Vec<usize>,
    partition_decoded_bytes: Vec<usize>,
    total_decoded_bytes: usize,
}

fn strip_part_id_and_loss(batch: RecordBatch) -> Result<RecordBatch> {
    let dropped = batch.drop_column(PART_ID_COLUMN)?;
    let schema = dropped.schema();
    if !schema.metadata().contains_key(LOSS_METADATA_KEY) {
        return Ok(dropped);
    }
    let mut metadata = schema.metadata().clone();
    metadata.remove(LOSS_METADATA_KEY);
    let clean_schema = Arc::new(arrow_schema::Schema::new_with_metadata(
        schema.fields().clone(),
        metadata,
    ));
    Ok(RecordBatch::try_new(
        clean_schema,
        dropped.columns().to_vec(),
    )?)
}

fn partition_batches_in_memory(
    batches: Vec<RecordBatch>,
    window_len: usize,
) -> Result<PartitionedInMemoryBatches> {
    let mut part_indices: Vec<Vec<(usize, usize)>> = vec![Vec::new(); window_len];
    let mut stripped_batches = Vec::with_capacity(batches.len());

    for (batch_idx, batch) in batches.into_iter().enumerate() {
        let parts = batch
            .column_by_name(PART_ID_COLUMN)
            .ok_or_else(|| Error::internal("in-memory shuffle batch missing PART_ID_COLUMN"))?
            .as_primitive::<UInt32Type>();
        for row_idx in 0..batch.num_rows() {
            if !parts.is_valid(row_idx) {
                continue;
            }
            let p = parts.value(row_idx) as usize;
            if p >= window_len {
                return Err(Error::invalid_input(format!(
                    "partition id {p} out of range [0, {window_len})"
                )));
            }
            part_indices[p].push((batch_idx, row_idx));
        }
        stripped_batches.push(strip_part_id_and_loss(batch)?);
    }
    let schema: SchemaRef = stripped_batches[0].schema();

    let mut partitions = Vec::with_capacity(window_len);
    let mut partition_counts = Vec::with_capacity(window_len);
    let mut partition_decoded_bytes = Vec::with_capacity(window_len);
    let mut total_decoded_bytes = 0usize;

    for indices in part_indices {
        if indices.is_empty() {
            partitions.push(Vec::new());
            partition_counts.push(0);
            partition_decoded_bytes.push(0);
            continue;
        }
        let mut part_batches = Vec::new();
        let mut part_bytes = 0usize;
        for chunk in indices.chunks(IN_MEMORY_PARTITION_CHUNK_ROWS) {
            let out = interleave_batches(&stripped_batches, chunk)?;
            part_bytes = part_bytes.saturating_add(out.get_array_memory_size());
            part_batches.push(out);
        }
        partition_counts.push(indices.len());
        partition_decoded_bytes.push(part_bytes);
        total_decoded_bytes = total_decoded_bytes.saturating_add(part_bytes);
        partitions.push(part_batches);
    }

    Ok(PartitionedInMemoryBatches {
        schema,
        partitions,
        partition_counts,
        partition_decoded_bytes,
        total_decoded_bytes,
    })
}

/// Shuffle `quantized_stream` in memory when it fits inside
/// `in_memory_budget_bytes` (reserved via `memory_pool`), seamlessly spilling
/// already-buffered batches plus the remaining stream into `TwoFileShuffler`
/// on `op_scope` if the budget or pool is exceeded mid-stream.
pub(super) async fn shuffle_window_in_memory_or_spill(
    mut quantized_stream: BatchStream,
    window_len: usize,
    format_version: ConcreteFileVersion,
    op_scope: Option<&OperationSpillScope>,
    fallback_spill_store: Option<Arc<dyn SpillStore>>,
    memory_pool: Arc<dyn MemoryPool>,
    in_memory_budget_bytes: usize,
) -> Result<Arc<dyn ShuffleReader>> {
    let input_cap = in_memory_shuffle_input_cap_bytes(in_memory_budget_bytes);
    if input_cap == 0 || window_len == 0 {
        return shuffle_window_stream(
            quantized_stream,
            window_len,
            format_version,
            op_scope,
            fallback_spill_store,
            memory_pool,
        )
        .await;
    }

    let broker = MemoryPoolBroker::new(Arc::clone(&memory_pool), "InMemoryWindowShuffler");
    let mut lease = broker.empty_lease();
    let mut accumulated: Vec<RecordBatch> = Vec::new();
    let mut buffered_bytes = 0usize;
    let mut total_loss = 0.0f64;

    while let Some(batch) = quantized_stream.try_next().await? {
        if batch.num_rows() == 0 {
            continue;
        }
        let batch_bytes = batch.get_array_memory_size();
        let next_bytes = buffered_bytes.saturating_add(batch_bytes);
        if next_bytes > input_cap || lease.try_grow(batch_bytes).is_err() {
            // Seamlessly spill already-buffered batches + this batch + remaining
            // stream into `TwoFileShuffler`, releasing the in-memory lease as
            // each buffered batch is handed off so `TwoFileShuffler` is never
            // double-charged against `memory_pool`.
            let prefix = stream::unfold(
                (accumulated.into_iter(), Some(batch), lease),
                |(mut iter, mut overflow, mut lease)| async move {
                    if let Some(b) = iter.next() {
                        let sz = b.get_array_memory_size();
                        let new_total = lease.total_bytes().saturating_sub(sz);
                        lease.reconcile(new_total);
                        return Some((Ok::<RecordBatch, Error>(b), (iter, overflow, lease)));
                    }
                    if let Some(b) = overflow.take() {
                        lease.free();
                        return Some((Ok(b), (iter, None, lease)));
                    }
                    lease.free();
                    None
                },
            );
            let combined: BatchStream = prefix.chain(quantized_stream).boxed();
            return shuffle_window_stream(
                combined,
                window_len,
                format_version,
                op_scope,
                fallback_spill_store,
                memory_pool,
            )
            .await;
        }
        total_loss += batch
            .metadata()
            .get(LOSS_METADATA_KEY)
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        buffered_bytes = next_bytes;
        accumulated.push(batch);
    }

    if accumulated.is_empty() {
        return Ok(Arc::new(EmptyReader));
    }

    // Reserve the complete transient working set (`output_batches +
    // part_indices (16 B/row on 64-bit) + partition Vec table`) inside
    // `memory_pool` BEFORE spawning CPU work. If the full working set exceeds
    // `in_memory_budget_bytes` or `memory_pool`, seamlessly spill `accumulated`
    // to disk. Move `lease` INTO `spawn_cpu` so cancelling the async future
    // never releases pool reservations before the detached CPU task drops its
    // buffers (matching `TwoFileShuffler`'s CPU-lifetime pattern).
    let total_rows: usize = accumulated.iter().map(RecordBatch::num_rows).sum();
    let index_bytes = total_rows.saturating_mul(std::mem::size_of::<(usize, usize)>());
    let table_bytes = window_len.saturating_mul(std::mem::size_of::<Vec<(usize, usize)>>());
    let transient_extra = buffered_bytes
        .saturating_add(index_bytes)
        .saturating_add(table_bytes);
    let peak_working_set = buffered_bytes.saturating_add(transient_extra);
    if peak_working_set > in_memory_budget_bytes || lease.try_grow(transient_extra).is_err() {
        let prefix = stream::unfold(
            (accumulated.into_iter(), lease),
            |(mut iter, mut lease)| async move {
                if let Some(b) = iter.next() {
                    let sz = b.get_array_memory_size();
                    let new_total = lease.total_bytes().saturating_sub(sz);
                    lease.reconcile(new_total);
                    return Some((Ok::<RecordBatch, Error>(b), (iter, lease)));
                }
                lease.free();
                None
            },
        );
        return shuffle_window_stream(
            prefix.boxed(),
            window_len,
            format_version,
            op_scope,
            fallback_spill_store,
            memory_pool,
        )
        .await;
    }

    let (partitioned, mut lease) = spawn_cpu(move || {
        let cpu_lease = lease;
        let partitioned = partition_batches_in_memory(accumulated, window_len)?;
        Ok::<_, Error>((partitioned, cpu_lease))
    })
    .await?;
    lease.reconcile(partitioned.total_decoded_bytes);

    Ok(Arc::new(InMemoryShuffleReader {
        schema: partitioned.schema,
        partitions: partitioned.partitions.into(),
        partition_counts: partitioned.partition_counts,
        partition_decoded_bytes: partitioned.partition_decoded_bytes,
        total_loss,
        _lease: lease,
    }))
}
