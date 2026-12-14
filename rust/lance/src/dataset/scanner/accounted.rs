// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use datafusion::physical_plan::{ExecutionPlan, projection::ProjectionExec};
use datafusion_physical_expr::expressions::Column;
use lance_datafusion::resources::flat_batch_allowance;

use crate::io::exec::filtered_read::FilteredReadExec;
use crate::{Error, Result};

use super::{Scanner, validate_batch_size};

pub(super) struct AccountedScan {
    batch_size: u32,
}

impl Scanner {
    pub(super) fn accounted_scan(&self) -> Result<Option<AccountedScan>> {
        if !self.strict_batch_memory_accounting {
            return Ok(None);
        }
        if self.pagination.is_some() {
            return Err(Error::not_supported(
                "cursor pagination does not support strict batch memory accounting",
            ));
        }
        if !self.strict_batch_size || self.dataset.session.read_budget().is_none() {
            return Err(Error::invalid_input(
                "strict batch memory accounting requires strict_batch_size and a session read memory budget",
            ));
        }
        let store = &self.dataset.table_state.object_store;
        let fragments = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments().as_slice());
        if store.scheme() != "file"
            || !store.range_readers_may_pin_local_files()
            || self.filter.expr_filter.is_some()
            || self.filter.query_filter.is_some()
            || self.nearest.is_some()
            || self.full_text_query.is_some()
            || self.minhash_query.is_some()
            || self.aggregate.is_some()
            || self.ordering.is_some()
            || self.external_row_mask.is_some()
            || self.physical_row_addr_prefilter.is_some()
            || self.include_deleted_rows
            || fragments.iter().any(|fragment| {
                fragment.deletion_file.is_some()
                    || !fragment.overlays.is_empty()
                    || fragment.files.iter().any(|file| {
                        file.base_id.is_some()
                            || (file.file_major_version, file.file_minor_version) != (2, 2)
                    })
            })
        {
            return Err(Error::not_supported(
                "strict batch memory accounting requires a plain native local Lance 2.2 scan",
            ));
        }

        let schema = self.projection_plan.physical_projection.to_arrow_schema();
        flat_batch_allowance(&schema, 0)?;
        if self
            .calculate_final_projection(&schema)?
            .iter()
            .any(|(expr, _)| expr.downcast_ref::<Column>().is_none())
        {
            return Err(Error::not_supported(
                "strict batch memory accounting requires a column projection over a local scan",
            ));
        }
        Ok(Some(AccountedScan {
            batch_size: validate_batch_size(self.get_batch_size())?,
        }))
    }
}

impl AccountedScan {
    pub(super) fn mark_read(&self, plan: &dyn ExecutionPlan) -> Result<Arc<dyn ExecutionPlan>> {
        let read = plan.downcast_ref::<FilteredReadExec>().ok_or_else(|| {
            Error::not_supported(
                "strict batch memory accounting requires a column projection over a local scan",
            )
        })?;
        Ok(Arc::new(read.with_accounted_batches(self.batch_size)?))
    }
}

/// A column projection preserves input allocations. Other replacement nodes
/// may allocate new data or return batches without the scan's backing owner.
pub(super) fn supplies_accounted_batches(mut plan: &dyn ExecutionPlan) -> bool {
    while let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        if projection
            .expr()
            .iter()
            .any(|expr| expr.expr.downcast_ref::<Column>().is_none())
        {
            return false;
        }
        plan = projection.input().as_ref();
    }
    plan.downcast_ref::<FilteredReadExec>()
        .is_some_and(FilteredReadExec::supplies_accounted_batches)
}
