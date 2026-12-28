// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compile-time checks for MemWAL futures used by downstream crates.
//!
//! This integration-test crate uses rustc's default `recursion_limit` of 128.
//! The `Send` checks mirror the nested point-lookup calls from #8416 and the
//! Python executor's calls to initialize MemWAL and open a shard writer.

use std::future::Future;
use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::scalar::ScalarValue;
use lance::dataset::mem_wal::scanner::{LsmPointLookupPlanner, LsmScanner};
use lance::dataset::mem_wal::{DatasetMemWalExt, WriterOptions};
use lance::{Dataset, Result};
use uuid::Uuid;

fn require_send<F: Future + Send>(future: F) -> F
where
    F::Output: Send,
{
    future
}

async fn lookup_one(
    planner: &LsmPointLookupPlanner,
    keys: &[ScalarValue],
) -> Result<Option<RecordBatch>> {
    planner.lookup(keys, None).await
}

async fn lookup_batch(
    planner: &LsmPointLookupPlanner,
    keys: &[ScalarValue],
) -> Result<RecordBatch> {
    planner.lookup_many(keys, None).await
}

async fn lookup_plan(
    planner: &LsmPointLookupPlanner,
    keys: &[ScalarValue],
) -> Result<Arc<dyn ExecutionPlan>> {
    planner.plan_point_lookup(keys, None).await
}

async fn scan_plan(scanner: &LsmScanner) -> Result<Arc<dyn ExecutionPlan>> {
    scanner.create_plan().await
}

async fn service_layer(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) -> Result<()> {
    lookup_one(planner, keys).await?;
    lookup_batch(planner, keys).await?;
    lookup_plan(planner, keys).await?;
    scan_plan(scanner).await?;
    Ok(())
}

async fn handler_layer(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) -> Result<()> {
    service_layer(planner, scanner, keys).await
}

async fn middleware_layer(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) -> Result<()> {
    handler_layer(planner, scanner, keys).await
}

async fn request_layer(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) -> Result<()> {
    middleware_layer(planner, scanner, keys).await
}

async fn api_layer(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) -> Result<()> {
    request_layer(planner, scanner, keys).await
}

async fn app_layer(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) -> Result<()> {
    api_layer(planner, scanner, keys).await
}

// The Send proof at this call is the test: it walks every wrapper layer of
// the six frames above plus the scanner's own nesting. Never executed.
#[allow(dead_code)]
fn downstream_futures_fit_default_recursion_limit(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
) {
    std::mem::drop(require_send(app_layer(planner, scanner, keys)));
}

#[allow(dead_code)]
fn writer_futures_fit_default_recursion_limit(
    dataset: Arc<Dataset>,
    shard_id: Uuid,
    options: WriterOptions,
) {
    let mut initial_dataset = Arc::clone(&dataset);
    let defaults = options.clone().with_builtin_defaults();
    std::mem::drop(require_send(async move {
        Arc::make_mut(&mut initial_dataset)
            .initialize_mem_wal()
            .writer_defaults(defaults)
            .execute()
            .await?;
        Ok::<_, lance::Error>(initial_dataset)
    }));
    std::mem::drop(require_send(async move {
        dataset
            .mem_wal_writer_builder(shard_id)
            .with_options(options)
            .open()
            .await
    }));
}
