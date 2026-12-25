// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Driver-owned sorting, with bounded run handles and sequential merging.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{SchemaRef, SortOptions};
use futures::{
    StreamExt,
    stream::{self, BoxStream},
};
use lance_core::{Error, Result, utils::tokio::MemoryOwned};
use lance_encoding::utils::batch::ResourceBatchStream;

use super::{
    BatchSpill, BatchSpillReader, BatchSpillWriter, batch_backing_bytes, merge_batch_spills,
    retention_capacity,
};
use crate::resources::IndexBuildResources;

const MAX_BATCHES: usize = 32;
// Each level represents twice as many input runs. This bounds retained handles
// independently of dataset size; logical row counts already use UInt64.
const RUN_LEVELS: usize = 64;

enum Output {
    Memory(ResourceBatchStream),
    Spill(BatchSpillReader),
}

/// Globally sort accounted flat batches under one operation's memory/disk pool.
///
/// The source must account its decoding, schema, queues, and entire retained
/// backing allocations. This adapter copies small chunks, retains an in-memory
/// run while its estimated consolidation workspace fits, and merges scratch
/// runs sequentially with at most two frame cursors. Output batches contain at
/// most `output_rows` rows; byte pressure may flush earlier. Input batch order
/// among equal keys is unspecified. Arrow's ordering applies to all keys.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::RecordBatch;
/// # use arrow_schema::{SchemaRef, SortOptions};
/// # use futures::stream::BoxStream;
/// # use lance_core::{Result, utils::tokio::MemoryOwned};
/// # use lance_index::{resources::IndexBuildResources, scalar::sort::ResourceSortStream};
/// # async fn example(source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
/// # schema: Arc<MemoryOwned<SchemaRef>>, resources: Arc<IndexBuildResources>) -> Result<()> {
/// let mut sorted = ResourceSortStream::try_new(source, schema, resources,
///     "value", SortOptions::default(), 1024)?;
/// while let Some(batch) = sorted.next_batch().await? {
///     assert!(batch.value().num_rows() <= 1024);
/// }
/// # Ok(())
/// # }
/// ```
pub struct ResourceSortStream {
    source: Option<ResourceBatchStream>,
    batches: Vec<MemoryOwned<RecordBatch>>,
    runs: [Option<Arc<BatchSpill>>; RUN_LEVELS],
    output: Option<Output>,
    schema: Arc<MemoryOwned<SchemaRef>>,
    resources: Arc<IndexBuildResources>,
    column: String,
    options: SortOptions,
    output_rows: usize,
    byte_target: usize,
    retention_target: usize,
    spill_count: u64,
    is_initialized: bool,
    is_failed: bool,
    _control: Box<dyn Send + Sync>,
}

impl ResourceSortStream {
    /// Validate settings and admit driver state before retaining the source.
    /// The row target must be positive and fit UInt32 sort indices.
    pub fn try_new(
        source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
        schema: Arc<MemoryOwned<SchemaRef>>,
        resources: Arc<IndexBuildResources>,
        column: &str,
        options: SortOptions,
        output_rows: usize,
    ) -> Result<Self> {
        if output_rows == 0 || u32::try_from(output_rows).is_err() {
            return Err(Error::invalid_input(format!(
                "sort output_rows={output_rows} must be positive and fit UInt32",
            )));
        }
        schema.value().index_of(column)?;
        let pool = resources.scratch_memory_pool();
        let bytes = column
            .len()
            .checked_add(32768)
            .and_then(|bytes| {
                schema
                    .value()
                    .fields()
                    .len()
                    .checked_mul(1024)
                    .and_then(|columns| columns.checked_add(4096))
                    .and_then(|batch| batch.checked_mul(MAX_BATCHES))
                    .and_then(|batches| bytes.checked_add(batches))
            })
            .ok_or_else(|| Error::invalid_input("sort driver metadata size overflow"))?;
        let control = pool.reserve("external sort driver", bytes)?;
        // Keep defaults finite even when only disk is limited. This is a
        // retention policy, not an additional admission pool or memory promise.
        let (capacity, use_spilling) = retention_capacity(&resources)?;
        let byte_target = (capacity / 256).max(1);
        let chunk_rows = output_rows.min((capacity / 32768).max(1));
        let source = ResourceBatchStream::try_new(source, schema.clone(), pool, chunk_rows)?
            .with_byte_target(byte_target)?;
        Ok(Self {
            source: Some(source),
            batches: Vec::with_capacity(MAX_BATCHES),
            runs: std::array::from_fn(|_| None),
            output: None,
            schema,
            resources,
            column: column.to_owned(),
            options,
            output_rows,
            byte_target,
            retention_target: if use_spilling {
                // This threshold is already the full consolidation workspace,
                // including the 16x copy/sort allowance. Dividing it by eight
                // again creates tiny runs and repeatedly rewrites the input.
                capacity / 2
            } else {
                usize::MAX
            },
            spill_count: 0,
            is_initialized: false,
            is_failed: false,
            _control: control,
        })
    }

    /// Number of initial scratch runs written, excluding intermediate merges.
    pub fn spill_count(&self) -> u64 {
        self.spill_count
    }

    fn consolidation_workspace(&self) -> Result<usize> {
        let mut rows = 0_usize;
        let mut backing = 0_usize;
        for batch in &self.batches {
            rows = rows
                .checked_add(batch.value().num_rows())
                .ok_or_else(|| Error::invalid_input("sort retained row count overflow"))?;
            backing = backing
                .checked_add(batch_backing_bytes(batch.value())?)
                .ok_or_else(|| Error::invalid_input("sort retained backing size overflow"))?;
        }
        backing
            .checked_mul(16)
            .and_then(|bytes| {
                rows.checked_mul(256)
                    .and_then(|indices| bytes.checked_add(indices))
            })
            .and_then(|bytes| {
                self.schema
                    .value()
                    .fields()
                    .len()
                    .checked_mul(32768)
                    .and_then(|columns| bytes.checked_add(columns))
            })
            .and_then(|bytes| bytes.checked_add(131072))
            .ok_or_else(|| Error::invalid_input("sort consolidation workspace overflow"))
    }

    async fn consolidate(&mut self) -> Result<MemoryOwned<RecordBatch>> {
        let rows = self.batches.iter().try_fold(0_usize, |rows, batch| {
            rows.checked_add(batch.value().num_rows())
                .ok_or_else(|| Error::invalid_input("sort consolidation row count overflow"))
        })?;
        u32::try_from(rows).map_err(|_| {
            Error::invalid_input(format!(
                "sort consolidation rows={rows} exceeds UInt32 indices",
            ))
        })?;
        let batches = std::mem::replace(&mut self.batches, Vec::with_capacity(MAX_BATCHES));
        let source = stream::iter(batches.into_iter().map(Ok)).boxed();
        let pool = self.resources.scratch_memory_pool();
        let mut joined =
            ResourceBatchStream::try_new(source, self.schema.clone(), pool.clone(), rows)?;
        let batch = joined
            .next_batch()
            .await?
            .ok_or_else(|| Error::internal("sort consolidation lost nonempty input"))?;
        drop(joined);
        super::batch::sort_with_resources(
            batch,
            self.schema.clone(),
            &self.resources,
            &self.column,
            self.options,
        )?
        .await
    }

    async fn spill_retained(&mut self) -> Result<()> {
        if self.batches.is_empty() {
            return Ok(());
        }
        let sorted = self.consolidate().await?;
        let pool = self.resources.scratch_memory_pool();
        let mut frames = ResourceBatchStream::try_new(
            stream::once(async { Ok(sorted) }).boxed(),
            self.schema.clone(),
            pool,
            self.output_rows,
        )?
        .with_byte_target(self.byte_target)?;
        let mut writer =
            BatchSpillWriter::try_new(self.schema.clone(), self.resources.clone()).await?;
        while let Some(frame) = frames.next_batch().await? {
            writer.append(frame).await?;
        }
        drop(frames);
        let mut run = Arc::new(writer.finish().await?);
        self.spill_count = self
            .spill_count
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("sort initial spill count overflow"))?;
        for slot in &mut self.runs {
            if let Some(previous) = slot.take() {
                run = Arc::new(
                    merge_batch_spills(previous, run, &self.column, self.options, self.output_rows)
                        .await?,
                );
            } else {
                *slot = Some(run);
                return Ok(());
            }
        }
        Err(Error::invalid_input(
            "sort run count exceeds UInt64 merge levels",
        ))
    }

    async fn initialize(&mut self) -> Result<()> {
        loop {
            let batch = self
                .source
                .as_mut()
                .ok_or_else(|| Error::internal("sort source missing before initialization"))?
                .next_batch()
                .await?;
            let Some(batch) = batch else {
                break;
            };
            self.batches.push(batch);
            let workspace = self.consolidation_workspace()?;
            let capacity = retention_capacity(&self.resources)?.0;
            // Other stages retain their own reservations. Leave additional
            // headroom for source progress instead of spending their share.
            let available = if self.retention_target == usize::MAX {
                usize::MAX
            } else {
                capacity
                    .saturating_sub(self.resources.memory_pool().reserved())
                    .saturating_sub(capacity / 8)
            };
            if workspace > self.retention_target || workspace > available {
                self.spill_retained().await?;
            } else if self.batches.len() == MAX_BATCHES {
                let sorted = self.consolidate().await?;
                self.batches.push(sorted);
            }
        }
        self.source = None;
        if self.spill_count == 0 {
            if !self.batches.is_empty() {
                let sorted = self.consolidate().await?;
                self.output = Some(Output::Memory(
                    ResourceBatchStream::try_new(
                        stream::once(async { Ok(sorted) }).boxed(),
                        self.schema.clone(),
                        self.resources.scratch_memory_pool(),
                        self.output_rows,
                    )?
                    .with_byte_target(self.byte_target)?,
                ));
            }
        } else {
            self.spill_retained().await?;
            let mut final_run = None;
            for slot in &mut self.runs {
                if let Some(run) = slot.take() {
                    final_run = Some(if let Some(previous) = final_run {
                        Arc::new(
                            merge_batch_spills(
                                previous,
                                run,
                                &self.column,
                                self.options,
                                self.output_rows,
                            )
                            .await?,
                        )
                    } else {
                        run
                    });
                }
            }
            if let Some(run) = final_run {
                self.output = Some(Output::Spill(run.reader().await?));
            }
        }
        self.is_initialized = true;
        Ok(())
    }

    /// Return globally ordered batches. Failure or cancellation poisons this
    /// stream; dropping it releases pending inputs, scratch, and reservations.
    /// Already dispatched CPU/I/O tasks retain their owners until completion.
    pub async fn next_batch(&mut self) -> Result<Option<MemoryOwned<RecordBatch>>> {
        if self.is_failed {
            return Err(Error::invalid_input(
                "external sort cannot resume after failure or cancellation",
            ));
        }
        self.is_failed = true;
        if !self.is_initialized {
            self.initialize().await?;
        }
        let output = match &mut self.output {
            Some(Output::Memory(stream)) => stream.next_batch().await?,
            Some(Output::Spill(reader)) => reader.next_batch().await?,
            None => None,
        };
        if output.is_none() {
            self.output = None;
        }
        self.is_failed = false;
        Ok(output)
    }
}
