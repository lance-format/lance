// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use futures::{FutureExt, future::BoxFuture};
use lance_core::{
    Error, Result,
    utils::{memory::MemoryReserver, tokio::cpu_task_with_resources},
};

use crate::resources::{DataFusionMemoryReserver, flat_batch_allowance, retain_batch_backing};

pub(super) struct StrictBatchResources {
    pub(super) pool: Arc<DataFusionMemoryReserver>,
    pub(super) directory: Option<Box<dyn Send + Sync>>,
    pub(super) concat: Option<BoxFuture<'static, Result<RecordBatch>>>,
    pub(super) _stream_control: Box<dyn Send + Sync>,
}

impl StrictBatchResources {
    pub(super) fn start_concat(
        &mut self,
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        directory: Option<Box<dyn Send + Sync>>,
        num_rows: usize,
    ) -> Result<Option<RecordBatch>> {
        let backing = flat_batch_allowance(&schema, num_rows)?;
        // concat_batches collects batch references and a column's array
        // references. The primitive builders allocate values and validity once.
        let temporary = batches
            .len()
            .checked_mul(4 * size_of::<usize>())
            .and_then(|n| n.checked_add(256))
            .ok_or_else(|| Error::invalid_input("strict batch concat workspace overflow"))?;
        let lease = self
            .pool
            .reserve_backing("strict batch concat backing", backing)?;
        // Small copies stay on the caller; dispatch larger ones to the CPU pool.
        if backing < 128 * 1024 {
            let workspace = self
                .pool
                .reserve("strict batch concat workspace", temporary)?;
            let batch = arrow::compute::concat_batches(&schema, &batches)?;
            drop((batches, directory, workspace));
            return retain_batch_backing(lease, batch).map(Some);
        }

        let lease = Arc::new(lease);
        let inputs = Arc::new((batches, directory));
        let owners = Arc::new((inputs.clone(), lease.clone()));
        let task = cpu_task_with_resources(
            self.pool.clone(),
            "strict batch concat",
            temporary,
            owners,
            move || Ok(arrow::compute::concat_batches(&schema, &inputs.0)?),
        )?;
        self.concat = Some(
            async move {
                let (batch, workspace) = task.await?.into_parts();
                drop(workspace);
                let lease = Arc::into_inner(lease).ok_or_else(|| {
                    Error::internal("completed concat still has backing reservation owners")
                })?;
                retain_batch_backing(lease, batch)
            }
            .boxed(),
        );
        Ok(None)
    }
}
