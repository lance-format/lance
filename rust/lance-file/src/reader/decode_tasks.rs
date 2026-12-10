// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::{StreamExt, stream::BoxStream};
use lance_arrow::RecordBatchExt;
use lance_core::Result;
use lance_encoding::decoder::{DecodeResources, FilterExpression, ReadBatchTask};
use lance_io::ReadBatchParams;

use super::{CachedProjectionPlan, DecodeEngine, params_to_requested_rows};

impl DecodeEngine {
    pub(super) async fn read_plan_tasks(
        &self,
        plan: &CachedProjectionPlan,
        params: ReadBatchParams,
        batch_size: u32,
        filter: FilterExpression,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        self.read_plan_tasks_with_resources(plan, params, batch_size, filter, None)
            .await
    }

    pub(super) async fn read_plan_tasks_with_resources(
        &self,
        plan: &CachedProjectionPlan,
        params: ReadBatchParams,
        batch_size: u32,
        filter: FilterExpression,
        resources: Option<DecodeResources>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        let tasks = if let Some(scheduler) = &plan.scheduler {
            let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
            let filter = if matches!(params, ReadBatchParams::Indices(_)) {
                FilterExpression::no_filter()
            } else {
                filter
            };
            scheduler
                .schedule_and_decode(
                    requested_rows,
                    filter,
                    batch_size,
                    self.options.batch_size_bytes,
                    self.scheduler.clone(),
                    resources,
                )
                .await?
        } else {
            self.read_prepared_tasks(
                params,
                batch_size,
                plan.prepared.clone(),
                plan.read_len,
                filter,
                resources,
            )
            .await?
        };
        let Some(output) = plan.output_schema.clone() else {
            return Ok(tasks);
        };
        Ok(tasks
            .map(move |task| {
                let output = output.clone();
                ReadBatchTask {
                    num_rows: task.num_rows,
                    task: Box::pin(async move { Ok(task.task.await?.project_by_schema(&output)?) }),
                }
            })
            .boxed())
    }
}
