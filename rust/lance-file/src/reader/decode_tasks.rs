// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::stream::BoxStream;
use lance_core::Result;
use lance_encoding::decoder::{DecodeResources, FilterExpression, ReadBatchTask};
use lance_io::ReadBatchParams;

use super::{
    CachedProjectionPlan, DecodeEngine, StreamMode, error_context, params_to_requested_rows,
    with_file_context,
};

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
        let requested_rows = params_to_requested_rows(&params, plan.read_len)?;
        let filter = if matches!(params, ReadBatchParams::Indices(_)) {
            FilterExpression::no_filter()
        } else {
            filter
        };
        self.consume_admitted_flat_read(&requested_rows, filter.is_noop(), StreamMode::Default)?;
        let tasks = if let Some(scheduler) = &plan.scheduler {
            scheduler
                .schedule_and_decode_with_resources(
                    requested_rows,
                    filter,
                    batch_size,
                    self.options.batch_size_bytes,
                    self.scheduler.clone(),
                    resources,
                )
                .await
        } else {
            self.read_prepared_tasks(
                params,
                batch_size,
                plan.prepared.clone(),
                plan.read_len,
                filter,
                resources,
            )
            .await
        }
        .map_err(|e| with_file_context(&self.path, e))?;
        Ok(error_context::map_tasks(tasks, plan, self.path.clone()))
    }
}
