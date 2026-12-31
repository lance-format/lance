// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Accounted intermediate batches for scalar external sorting.
//!
//! Finite scalar builds use DataFusion batch-sort kernels inside an owned-batch
//! merge sort with the operation's DataFusion memory pool. Native sort spill
//! files cannot currently
//! retain the operation's resource owners or enforce its pre-write disk quota.
//! Disposable IPC runs provide those contracts without changing stored indices.
//! Unrestricted training keeps the existing DataFusion execution path.

use arrow_array::RecordBatch;
use lance_core::{Error, Result};
use lance_datafusion_exec::exec::LanceExecutionOptions;

use crate::resources::IndexBuildResources;

mod batch;
mod merge;
mod spill;
mod stream;
pub use merge::merge_batch_spills;
pub use spill::{BatchSpill, BatchSpillReader, BatchSpillWriter};
pub use stream::ResourceSortStream;

fn batch_backing_bytes(batch: &RecordBatch) -> Result<usize> {
    batch.columns().iter().try_fold(0_usize, |bytes, array| {
        bytes
            .checked_add(array.get_array_memory_size())
            .ok_or_else(|| Error::invalid_input("sort batch backing size overflow"))
    })
}

fn resident_batch_bytes(batch: &RecordBatch) -> Result<usize> {
    let backing = batch_backing_bytes(batch)?;
    batch
        .num_columns()
        .checked_mul(1024)
        .and_then(|bytes| bytes.checked_add(4096))
        .and_then(|metadata| backing.checked_add(metadata))
        .ok_or_else(|| Error::invalid_input("sort resident batch size overflow"))
}

fn retention_capacity(resources: &IndexBuildResources) -> Result<(usize, bool)> {
    if let Some(limit) = resources.scratch_memory_pool().memory_limit_bytes() {
        return Ok((limit, true));
    }
    let options = LanceExecutionOptions {
        use_spilling: true,
        ..Default::default()
    };
    let capacity = usize::try_from(options.mem_pool_size())
        .map_err(|_| Error::invalid_input("sort environment memory size does not fit usize"))?;
    if capacity == 0 {
        return Err(Error::invalid_input(
            "sort environment memory size=0 must be positive",
        ));
    }
    Ok((capacity, options.use_spilling()))
}
