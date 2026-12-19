// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compile-time checks for downstream users of MemWAL futures.
//!
//! This integration-test crate deliberately keeps rustc's default
//! `recursion_limit` of 128. The `Send` checks below reproduce the nested
//! scanner calls from #8416 and the way Python opens a shard writer.

use std::future::Future;
use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::scalar::ScalarValue;
use lance::dataset::mem_wal::scanner::{LsmPointLookupPlanner, LsmScanner};
use lance::{Dataset, Result};
use uuid::Uuid;

fn require_send<F: Future + Send>(future: F) -> F {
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

// Type checking these calls is the test. The futures never run.
#[allow(dead_code)]
fn downstream_futures_fit_default_recursion_limit(
    planner: &LsmPointLookupPlanner,
    scanner: &LsmScanner,
    keys: &[ScalarValue],
    dataset: Arc<Dataset>,
    shard_id: Uuid,
) {
    std::mem::drop(require_send(app_layer(planner, scanner, keys)));

    // Python's executor requires this async block to be Send. With DynamoDB
    // enabled, replay can reach the AWS SDK through a memtable flush.
    std::mem::drop(require_send(async move {
        dataset.mem_wal_writer_builder(shard_id).open().await
    }));
}
