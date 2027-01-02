// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact counts for unbounded, single-column indexed text searches.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::DataType;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::projection::ProjectionExec;
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::scalar::inverted::query::FtsQuery;
use lance_table::format::IndexMetadata;

use super::fts_metadata::positive_leaves;
use super::{AggregateExpr, Scanner};
use crate::Result;
use crate::index::loading::load_all_indices;
use crate::io::exec::PreFilterSource;
use crate::io::exec::fts::{CompoundQueryExec, FtsCountExec, MatchQueryExec};
use lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME;

impl Scanner {
    pub(super) async fn create_count_plan(&self) -> Result<Arc<dyn ExecutionPlan>> {
        let mut scanner = self.clone();
        scanner.aggregate(AggregateExpr::builder().count_star().build())?;
        // Preserve aggregate validation, including pagination and invalid queries.
        let plan = scanner.create_plan().await?;
        if let Some(count) = scanner.indexed_fts_count(&plan).await? {
            return Ok(Arc::new(count));
        }
        Ok(plan)
    }

    async fn indexed_fts_count(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<Option<FtsCountExec>> {
        let Some(fts) = &self.full_text_query else {
            return Ok(None);
        };
        if fts.limit.is_some()
            || fts.wand_factor.is_some()
            || self.minimum_should_match.is_some()
            || !self.filter.is_none()
            || self.fragments.is_some()
            || self.external_row_mask.is_some()
            || self.include_deleted_rows
            || self.fts_index_selection.is_some()
            || self.flat_fts_params.is_some()
            || self.scan_stats_callback.is_some()
            || self.dataset.manifest.uses_stable_row_ids()
            || self.dataset.session.read_budget().is_some()
            || self.physical_row_addr_prefilter.is_some()
            || self.pagination.is_some()
            || self.nearest.is_some()
            || self.minhash_query.is_some()
            || self.ordering.is_some()
        {
            return Ok(None);
        }
        let Ok(leaves) = positive_leaves(&fts.query) else {
            return Ok(None);
        };
        let Some(column) = leaves[0].column.as_deref() else {
            return Ok(None);
        };
        // Check the input tree too. Normalization can remove Boolean wrappers.
        if matches!(&fts.query, FtsQuery::Boolean(b) if b.should.iter().any(|q| !matches!(q, FtsQuery::Match(_))))
            || leaves.iter().any(|leaf| {
                leaf.column.as_deref() != Some(column)
                    || leaf.boost != 1.0
                    || leaf
                        .document_granularity
                        .is_some_and(|g| g != DocumentGranularity::Row)
            })
            || !self.dataset.schema().fields.iter().any(|f| {
                f.name == column && matches!(f.data_type(), DataType::Utf8 | DataType::LargeUtf8)
            })
        {
            return Ok(None);
        }
        let segments = match indexed_segments(plan) {
            Some(CountSegments::AllCommitted) => {
                let Some(segments) = self.fts_segments(column, DocumentGranularity::Row).await?
                else {
                    return Ok(None);
                };
                segments
            }
            Some(CountSegments::Resolved(segments)) => segments.to_vec(),
            None => return Ok(None),
        };
        let [segment] = segments.as_slice() else {
            return Ok(None);
        };
        if load_all_indices(&self.dataset)
            .await?
            .iter()
            .any(|index| index.name == MEM_WAL_INDEX_NAME)
        {
            return Ok(None);
        }
        let Some(covered) = &segment.fragment_bitmap else {
            return Ok(None);
        };
        // In particular, fast_search can omit appended fragments. Only admit
        // snapshots where the index and the scanner have exactly the same scope.
        let fragments = self.dataset.load_all_fragments().await?;
        if self.dataset.manifest.writer_version.is_none() || covered.len() != fragments.len() as u64
        {
            return Ok(None);
        }
        let mut physical_rows = HashMap::with_capacity(fragments.len());
        for f in fragments.iter() {
            let Some(rows) = f.physical_rows else {
                return Ok(None);
            };
            if !covered.contains(f.id as u32) || f.deletion_file.is_some() || !f.overlays.is_empty()
            {
                return Ok(None);
            }
            physical_rows.insert(f.id as u32, rows);
        }
        Ok(Some(FtsCountExec::new(
            self.dataset.clone(),
            segments,
            column.to_owned(),
            leaves.into_iter().cloned().collect(),
            physical_rows,
            plan.clone(),
        )))
    }
}

enum CountSegments<'a> {
    AllCommitted,
    Resolved(&'a [IndexMetadata]),
}

// Only the scanner's own COUNT(*) over a bare indexed source can be answered
// this way. In particular a hybrid plan may also need to evaluate residual rows.
fn indexed_segments(plan: &Arc<dyn ExecutionPlan>) -> Option<CountSegments<'_>> {
    let agg = plan.downcast_ref::<AggregateExec>()?;
    if agg.mode() != &AggregateMode::Single {
        return None;
    }
    let mut input = agg.input();
    loop {
        if let Some(projection) = input.downcast_ref::<ProjectionExec>() {
            input = projection.input();
        } else if let Some(coalesce) = input.downcast_ref::<CoalescePartitionsExec>() {
            if coalesce.fetch().is_some() {
                return None;
            }
            input = coalesce.input();
        } else {
            break;
        }
    }
    if let Some(m) = input.downcast_ref::<MatchQueryExec>() {
        if !(m.params().limit.is_none()
            && matches!(m.prefilter_source(), PreFilterSource::None)
            && m.overlay_block().is_none()
            && m.external_mask().is_none()
            && m.base_scorer().is_none()
            && m.prepared_query().is_none()
            && !m.has_shared_scorer()
            && m.segment_partition_scopes().is_none()
            && m.index_name().is_none())
        {
            return None;
        }
        // Default Match plans defer selection. An unresolved explicit UUID
        // list (even an empty one) must never widen to all committed segments.
        return match m.preset_segments() {
            Some(segments) => Some(CountSegments::Resolved(segments)),
            None if m.explicit_segment_uuids().is_none() => Some(CountSegments::AllCommitted),
            None => None,
        };
    }
    let c = input.downcast_ref::<CompoundQueryExec>()?;
    (c.params().limit.is_none()
        && matches!(c.prefilter_source(), PreFilterSource::None)
        && c.external_mask().is_none()
        && c.base_scorer().is_none()
        && c.prepared_match().is_none()
        && c.prepared_leaves().is_none()
        && c.segment_partition_scopes().is_none())
    .then_some(CountSegments::Resolved(c.preset_segments()?))
}
