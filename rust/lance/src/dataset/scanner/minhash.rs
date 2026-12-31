// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MinHash similarity-search source planning.
//!
//! Indexed hits and uncovered fragments are combined without duplicating rows
//! or exposing deleted rows. The selected plan must retain the scanner's limit,
//! offset, filter, and row-identity contracts. Integration coverage lives in the
//! `dataset_scanner_*` test modules.

use std::sync::Arc;

use arrow_schema::SortOptions;
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{ExecutionPlan, expressions};
use datafusion_physical_expr::Partitioning;
use datafusion_physical_plan::empty::EmptyExec;
use lance_core::ROW_ID;
use lance_core::datatypes::OnMissing;
use lance_index::IndexCriteria;
use lance_index::scalar::minhash_lsh::{MinHashLshIndexParams, MinHashQuery};
use lance_index::vector::DIST_COL;
use lance_select::MaskDomain;
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use crate::index::DatasetIndexExt;
use crate::index::frag_reuse::resolve_query_segment_coverages;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::segment::validate_segment_params_compatible;
use crate::index::visibility::IndexVisibility;
use crate::io::exec::knn::knn_empty_result_schema;
use crate::io::exec::{
    FilterPlan as ExprFilterPlan, FlatMinHashExec, LanceFilterExec, MinHashSearchExec, Planner,
    RowAddrMaskFilterExec,
};
use crate::{Error, Result};

use super::{FilterPlan, PlannedFilteredScan, Scanner};

/// Which identity column [`Scanner::plan_uncovered_rows_scan`] projects, and
/// so which domain the rows it reads are ranked and merged in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UncoveredRowIdentity {
    /// `_rowid`, for a branch whose index hits are translated to row ids
    /// before they meet these rows.
    RowId,
    /// `_rowaddr`, for a branch that ranks on the identifier its postings
    /// store and leaves translation to the take above the plan.
    RowAddr,
}

impl Scanner {
    /// The source plan of a scan whose `nearest` is a MinHash search.
    ///
    /// With prefiltering the search node applies the whole filter before
    /// ranking, so `filter_plan` is left with nothing to refine; otherwise the
    /// search ranks unfiltered rows and the filter is kept as a refine step
    /// over the ranked output. Deleted rows cannot be included: a deleted row
    /// has no current text to rank.
    pub(super) async fn minhash_search_source(
        &self,
        filter_plan: &mut FilterPlan,
        query: &MinHashQuery,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!("source is a minhash search");
        if self.include_deleted_rows {
            return Err(Error::invalid_input_source(
                "Cannot include deleted rows in a MinHash search".into(),
            ));
        }

        if self.prefilter {
            let source = self.minhash(&filter_plan.expr_filter_plan, query).await?;
            // The search node applies the filter before ranking; nothing is left to refine
            filter_plan.disable_refine();
            Ok(source)
        } else {
            // Postfiltering runs the filter in memory on the ranked rows
            filter_plan.make_refine_only();
            self.minhash(&ExprFilterPlan::default(), query).await
        }
    }

    /// Create an execution plan for a MinHash similarity search over every
    /// segment of the column's MinHash LSH index.
    async fn minhash(
        &self,
        filter_plan: &ExprFilterPlan,
        query: &MinHashQuery,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Some(limit) = self.limit else {
            return Err(Error::invalid_input(
                "MinHash search requires a limit (the number of most similar rows to return)"
                    .to_string(),
            ));
        };
        // Offset rows are skipped by the limit node, so the search must produce them too
        let search_limit = limit
            .checked_add(self.offset.unwrap_or(0))
            .and_then(|search_limit| usize::try_from(search_limit).ok())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "MinHash search limit {limit} plus offset {:?} is out of range",
                    self.offset
                ))
            })?;

        let target_fragments = self.load_target_fragments().await?;
        let target_fragments: &[Fragment] = &target_fragments;

        let (segments, params, unindexed_fragments) = if let Some(index) = self
            .dataset
            .load_scalar_index(
                IndexCriteria::default()
                    .for_column(&query.column)
                    .supports_minhash(),
            )
            .await?
        {
            let segments = self
                .dataset
                .load_indices_with_verified_legacy_json_coverage(&index.name)
                .await?;
            if segments.is_empty()
                || segments
                    .iter()
                    .any(|segment| segment.index_details.is_none())
            {
                return Err(Error::invalid_input(format!(
                    "MinHash LSH index {} on column {} has a segment with no index details",
                    index.name, query.column
                )));
            }
            validate_segment_params_compatible(&[], &segments)?;
            let details = segments[0].index_details.as_deref().ok_or_else(|| {
                Error::invalid_input(format!(
                    "MinHash LSH index {} on column {} has no segment with index details",
                    index.name, query.column
                ))
            })?;
            let params = MinHashLshIndexParams::from_details_any(details)?;
            if target_fragments.is_empty() {
                return Ok(Arc::new(EmptyExec::new(knn_empty_result_schema(false))));
            }
            let unindexed_fragments =
                self.retain_target_fragments(self.dataset.unindexed_fragments(&index.name).await?);
            (segments, params, unindexed_fragments)
        } else {
            // Tagged column replacement withdraws coverage while preserving
            // hashing parameters so flat searches over the live rows keep working
            // without advertising or opening withdrawn signatures.
            let criteria = IndexCriteria::default()
                .for_column(&query.column)
                .supports_minhash();
            let stored = crate::index::loading::load_all_indices(&self.dataset).await?;
            let hide_incompatible =
                crate::index::frag_reuse_with_stable_row_ids::has_frag_reuse_with_stable_row_ids(
                    &self.dataset.manifest,
                    &stored,
                );
            let mut matched_index_name = None;
            for index in crate::index::scalar::minhash_lsh::withdrawn_minhash_definitions(
                &self.dataset.manifest,
                &stored,
            ) {
                let Some(field) = index
                    .keyed_field()
                    .and_then(|id| self.dataset.schema().field_by_id(id))
                else {
                    continue;
                };
                if crate::index::scalar::index_matches_criteria(
                    index,
                    &criteria,
                    &[field],
                    true,
                    self.dataset.schema(),
                )? {
                    matched_index_name = Some(index.name.clone());
                    break;
                }
            }
            let Some(index_name) = matched_index_name else {
                return Err(Error::invalid_input(format!(
                    "No MinHash LSH index found for column {}; create a \"minhashlsh\" scalar index on the column before running a MinHash search",
                    query.column
                )));
            };
            let matching_segments: Vec<IndexMetadata> = stored
                .iter()
                .filter(|segment| segment.name == index_name)
                .cloned()
                .collect();
            for segment in &matching_segments {
                let is_valid_withdrawn_sibling = crate::index::segment::index_is_usable(segment)
                    && (!hide_incompatible
                        || !crate::index::frag_reuse_with_stable_row_ids::is_hidden_by_frag_reuse(
                            segment,
                        ))
                    && crate::index::segment::segment_has_minhashlsh_details(segment)
                    && segment.index_details.is_some()
                    && segment
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(RoaringBitmap::is_empty);
                if !is_valid_withdrawn_sibling {
                    return Err(Error::invalid_input(format!(
                        "MinHash LSH index {} on column {} has an incompatible or excluded sibling segment ({}); rebuild the index before running a MinHash search",
                        index_name, query.column, segment.uuid
                    )));
                }
            }
            validate_segment_params_compatible(&[], &matching_segments)?;
            let details = matching_segments[0]
                .index_details
                .as_deref()
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "MinHash LSH index {} on column {} has no segment with index details",
                        index_name, query.column
                    ))
                })?;
            let params = MinHashLshIndexParams::from_details_any(details)?;
            if target_fragments.is_empty() {
                return Ok(Arc::new(EmptyExec::new(knn_empty_result_schema(false))));
            }
            (Vec::new(), params, target_fragments.to_vec())
        };
        let all_unindexed = unindexed_fragments.len() == target_fragments.len();

        // Rows whose value was replaced by a data overlay newer than the index
        // have stale signatures: the index branch blocks them and the flat
        // branch re-scores them from their current value.
        let stale_rows = IndexVisibility::from_scalar_segments(
            self.dataset.clone(),
            &segments,
            target_fragments,
        )
        .await?;

        let indexed_plan = if all_unindexed {
            None
        } else {
            let overlay_block = stale_rows.block_mask().await?;
            let indexed_frags = self.get_indexed_frags(&segments).await?;
            let prefilter_source = self
                .prefilter_source(filter_plan, indexed_frags, MaskDomain::RowId)
                .await?;
            let segments: Vec<_> = self
                .prune_minhash_segments(segments)
                .await
                .into_iter()
                .filter(|segment| {
                    !segment
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(roaring::RoaringBitmap::is_empty)
                })
                .collect();
            if segments.is_empty() {
                None
            } else {
                Some(Arc::new(MinHashSearchExec::new(
                    self.dataset.clone(),
                    query.clone(),
                    search_limit,
                    segments,
                    prefilter_source,
                    overlay_block,
                    self.external_row_mask.clone(),
                )) as Arc<dyn ExecutionPlan>)
            }
        };
        // fast_search trades the unindexed rows for the index-only cost
        let flat_plan =
            if !self.fast_search && (!unindexed_fragments.is_empty() || !stale_rows.is_empty()) {
                Some(
                    self.plan_flat_minhash(
                        unindexed_fragments,
                        stale_rows,
                        query,
                        &params,
                        search_limit,
                        filter_plan,
                    )
                    .await?,
                )
            } else {
                None
            };

        let plan = match (indexed_plan, flat_plan) {
            (Some(indexed_plan), Some(flat_plan)) => {
                UnionExec::try_new(vec![indexed_plan, flat_plan])?
            }
            // Each branch already emits its top-k in distance order
            (Some(indexed_plan), None) => return Ok(indexed_plan),
            (None, Some(flat_plan)) => return Ok(flat_plan),
            (None, None) => {
                return Ok(Arc::new(EmptyExec::new(knn_empty_result_schema(false))));
            }
        };
        let plan = Arc::new(RepartitionExec::try_new(
            plan,
            Partitioning::RoundRobinBatch(1),
        )?);
        let schema = plan.schema();
        let sort_exprs = [
            PhysicalSortExpr {
                expr: expressions::col(DIST_COL, schema.as_ref())?,
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            },
            PhysicalSortExpr {
                expr: expressions::col(ROW_ID, schema.as_ref())?,
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            },
        ];
        Ok(Arc::new(
            SortExec::new(sort_exprs.into(), plan).with_fetch(Some(search_limit)),
        ))
    }

    /// Avoid opening segments that cannot contain hits in an explicit scan scope.
    /// The prefilter and overlay/flat plans still use the original segment set.
    async fn prune_minhash_segments(&self, segments: Vec<IndexMetadata>) -> Vec<IndexMetadata> {
        let Some(fragments) = &self.fragments else {
            return segments;
        };
        if segments.len() < 2 {
            return segments;
        }
        let target: RoaringBitmap = fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        let Ok(live) = self.dataset.load_fragment_bitmap().await else {
            return segments;
        };
        if target == *live || validate_segment_params_compatible(&[], &segments).is_err() {
            // Keep the full set so the execution node still reports mismatched parameters.
            return segments;
        }

        let refs = segments.iter().collect::<Vec<_>>();
        match resolve_query_segment_coverages(&self.dataset, &refs).await {
            Ok(coverages)
                if coverages
                    .iter()
                    .any(|coverage| !coverage.is_disjoint(&target)) =>
            {
                segments
                    .into_iter()
                    .zip(coverages)
                    .filter_map(|(segment, coverage)| {
                        (!coverage.is_disjoint(&target)).then_some(segment)
                    })
                    .collect()
            }
            // Do not interpret missing or unverifiable coverage as an empty segment.
            _ => segments,
        }
    }

    /// One plan over the rows an index does not cover: whole unindexed
    /// fragments (filtered while reading) and stale rows of a data overlay
    /// (taken by address, then filtered), projected to `identity` plus
    /// `columns` and the filter's columns.
    ///
    /// `identity` is the column the caller's index branch identifies hits by,
    /// so that the flat and indexed sides of one search can be unioned and
    /// ranked against each other: MinHash translates its index hits to row ids
    /// and so wants [`UncoveredRowIdentity::RowId`], while FTS keeps its whole
    /// path in the row-address domain and wants
    /// [`UncoveredRowIdentity::RowAddr`].
    pub(super) async fn plan_uncovered_rows_scan(
        &self,
        fragments: Vec<Fragment>,
        stale_rows: IndexVisibility,
        mut columns: Vec<String>,
        filter_plan: &ExprFilterPlan,
        identity: UncoveredRowIdentity,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let filter_expr = if stale_rows.is_empty() {
            filter_plan.refine_expr.as_ref()
        } else {
            filter_plan.full_expr.as_ref()
        };
        if let Some(filter_expr) = filter_expr {
            columns.extend(Planner::column_names_in_expr(filter_expr));
        }
        let scan_projection = match identity {
            UncoveredRowIdentity::RowId => self.dataset.empty_projection().with_row_id(),
            UncoveredRowIdentity::RowAddr => self.dataset.empty_projection().with_row_addr(),
        }
        .union_columns(&columns, OnMissing::Error)?;

        let mut inputs = Vec::with_capacity(2);
        if !fragments.is_empty() {
            // A prefilter read applies the whole filter plan, refine included
            let PlannedFilteredScan { plan, .. } = self
                .filtered_read(
                    filter_plan,
                    scan_projection.clone(),
                    /*make_deletions_null=*/ false,
                    Some(Arc::new(fragments)),
                    None,
                    /*is_prefilter=*/ true,
                    None,
                )
                .await?;
            inputs.push(plan);
        }
        if !stale_rows.is_empty() {
            // A take by address applies no filter, so the whole plan runs here
            let mut plan = self
                .row_addrs_take(stale_rows.physical_selection(), scan_projection)
                .await?;
            if let Some(filter) = filter_plan.full_expr.as_ref() {
                let planner = Planner::new(plan.schema());
                let filter = planner.optimize_expr(filter.clone())?;
                plan = Arc::new(LanceFilterExec::try_new(filter, plan)?);
            }
            inputs.push(plan);
        }
        match inputs.len() {
            0 => Err(Error::internal(
                "an uncovered-rows scan requires unindexed fragments or stale rows",
            )),
            1 => inputs
                .pop()
                .ok_or_else(|| Error::internal("uncovered-rows scan input vanished")),
            _ => Ok(UnionExec::try_new(inputs)?),
        }
    }

    /// The flat branch of a MinHash search: rows the index does not cover
    /// (`fragments` indexed by no segment, and `stale_rows` whose text a data
    /// overlay replaced after the index was built) are read with the filter
    /// and the external row mask applied, signed with the index `params` on
    /// the fly, kept when they share a band with the query, and ranked to
    /// `limit` hits. The caller merges them with the index hits;
    /// `fast_search` skips this branch.
    async fn plan_flat_minhash(
        &self,
        fragments: Vec<Fragment>,
        stale_rows: IndexVisibility,
        query: &MinHashQuery,
        params: &MinHashLshIndexParams,
        limit: usize,
        filter_plan: &ExprFilterPlan,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan = self
            .plan_uncovered_rows_scan(
                fragments,
                stale_rows,
                vec![query.column.clone()],
                filter_plan,
                UncoveredRowIdentity::RowId,
            )
            .await?;
        let mut plan = self.ensure_column_alias(plan, &query.column)?;
        // Unindexed rows never reach the index-side prefilter, so the external
        // mask is applied here, before the flat search keeps its top `limit`
        // rows: a masked row must not take one of those slots.
        if let Some(mask) = self.external_row_mask.clone() {
            plan = Arc::new(RowAddrMaskFilterExec::new(plan, mask));
        }
        Ok(Arc::new(FlatMinHashExec::new(
            plan,
            query.clone(),
            params.clone(),
            limit,
        )))
    }
}
