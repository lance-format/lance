// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Predicate evaluation for filtered reads.

use super::*;
use lance_core::utils::tokio::spawn_cpu;

impl FilteredReadStream {
    pub(super) fn wrap_with_filter(
        batch_fut: MaterializedReadBatchFut,
        filter: Option<Arc<dyn PhysicalExpr>>,
        output_schema: SchemaRef,
    ) -> Result<MaterializedReadBatchFut> {
        if let Some(filter) = filter {
            Ok(batch_fut
                .then(move |batch| {
                    let filter = filter.clone();
                    let output_schema = output_schema.clone();
                    async move {
                        let batch = batch?;
                        if batch.batch().num_rows() <= INLINE_FILTER_MAX_ROWS {
                            return Self::apply_filter(batch, filter, output_schema);
                        }
                        spawn_cpu(move || Self::apply_filter(batch, filter, output_schema)).await
                    }
                })
                .boxed())
        } else {
            Ok(batch_fut)
        }
    }

    fn apply_filter(
        batch: MaterializedBlobBatch,
        filter: Arc<dyn PhysicalExpr>,
        output_schema: SchemaRef,
    ) -> Result<MaterializedBlobBatch> {
        let filtered = datafusion_physical_plan::filter::batch_filter(batch.batch(), &filter)
            .map_err(|e| {
                Error::execution(format!("Error applying filter expression to batch: {e}"))
            })?;
        // Drop any fields loaded purely for the purpose of applying the filter
        Ok(batch.with_batch(filtered.project_by_schema(output_schema.as_ref())?))
    }
}
