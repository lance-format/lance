// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical row sources used after scan planning.
//!
//! This module implements filtered reads, index-backed take inputs, scalar-index
//! scans, overlays, stale-row exclusion, and distributed take plans. Every path
//! must preserve physical/logical row identity, deletion masks, and visibility
//! rules before returning a source plan. Tests live below and in
//! `dataset/tests/dataset_scanner_rows.rs` and
//! `dataset/tests/dataset_scanner_read.rs`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::DataType;
use datafusion::catalog::Session;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::ExecutionPlan;
#[allow(deprecated)]
use datafusion::physical_plan::coalesce_batches::CoalesceBatchesExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::scalar::ScalarValue;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_arrow::FieldExt;
use lance_core::datatypes::{BLOB_V2_DESC_TYPE, OnMissing, Projection};
use lance_core::error::LanceOptionExt;
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID, ROW_OFFSET};
use lance_datafusion::exec::RecordBatchExec;
use lance_datafusion::expr::safe_coerce_scalar;
use lance_index::scalar::expression::ScalarIndexExpr;
use lance_select::result::IndexExprResultWireFormat;
use lance_select::{IndexExprResult, MaskDomain, RowAddrMask, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use crate::dataset::rowids::{
    DomainMask, translate_mask_to_domain, translate_row_id_treemap_to_row_addrs,
};
use crate::dataset::{row_offsets_to_row_addresses, versions};
use crate::datatypes::Schema;
use crate::index::visibility::IndexVisibility;
use crate::io::exec::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode,
};
use crate::io::exec::scalar_index::{MaterializeIndexExec, ScalarIndexExec};
use crate::io::exec::{
    AddRowAddrExec, AddRowIdExec, FilterPlan as ExprFilterPlan, FragmentIdColumn, LanceFilterExec,
    LancePushdownScanExec, LanceScanConfig, LanceScanExec, Planner, RowAddrMaskFilterExec,
    ScanConfig, TakeExec, project,
};
use crate::{Error, Result};

use super::ordered::MAX_NON_COVERING_ORDERED_SCAN_LIMIT;
use super::{
    LEGACY_DEFAULT_FRAGMENT_READAHEAD, MaterializationStyle, PlannedFilteredScan,
    ScalarIndexPolicy, Scanner, default_io_buffer_size, validate_batch_size,
};

/// Keep small appends quiet while flagging large scans hidden behind an index lookup.
const UNINDEXED_ROWS_WARN_THRESHOLD: u64 = 1_000_000;

// Carried descriptors and payloads share field identities but cannot satisfy each other's layout.
fn blob_layout_differs(expected: &arrow_schema::Field, current: &arrow_schema::Field) -> bool {
    let is_blob_v2 = |field: &arrow_schema::Field| {
        field.is_blob_v2() || (field.is_blob() && field.data_type() == &*BLOB_V2_DESC_TYPE)
    };
    if is_blob_v2(expected) || is_blob_v2(current) {
        return matches!(expected.data_type(), DataType::LargeBinary)
            != matches!(current.data_type(), DataType::LargeBinary);
    }
    match (expected.data_type(), current.data_type()) {
        (DataType::Struct(expected), DataType::Struct(current)) => expected.iter().any(|field| {
            current
                .find(field.name())
                .is_some_and(|(_, current)| blob_layout_differs(field, current))
        }),
        (
            DataType::List(expected)
            | DataType::LargeList(expected)
            | DataType::FixedSizeList(expected, _)
            | DataType::Map(expected, _),
            DataType::List(current)
            | DataType::LargeList(current)
            | DataType::FixedSizeList(current, _)
            | DataType::Map(current, _),
        ) => blob_layout_differs(expected, current),
        _ => false,
    }
}

/// Represents a user-requested take operation
#[derive(Debug, Clone)]
pub enum TakeOperation {
    /// Take rows by row id
    RowIds(Vec<u64>),
    /// Take rows by row address
    RowAddrs(Vec<u64>),
    /// Take rows by row offset
    ///
    /// The row offset is the offset of the row in the dataset.  This can
    /// be converted to row addresses using the fragment sizes.
    RowOffsets(Vec<u64>),
}

impl TakeOperation {
    fn extract_u64_list(list: &[Expr]) -> Option<Vec<u64>> {
        let mut u64s = Vec::with_capacity(list.len());
        for expr in list {
            if let Expr::Literal(lit, _) = expr {
                if let Some(ScalarValue::UInt64(Some(val))) =
                    safe_coerce_scalar(lit, &DataType::UInt64)
                {
                    u64s.push(val);
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        Some(u64s)
    }

    fn merge(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::RowIds(mut left), Self::RowIds(right)) => {
                left.extend(right);
                Some(Self::RowIds(left))
            }
            (Self::RowAddrs(mut left), Self::RowAddrs(right)) => {
                left.extend(right);
                Some(Self::RowAddrs(left))
            }
            (Self::RowOffsets(mut left), Self::RowOffsets(right)) => {
                left.extend(right);
                Some(Self::RowOffsets(left))
            }
            _ => None,
        }
    }

    /// Attempts to create a take operation from an expression.  This will succeed if the expression
    /// has one of the following forms:
    ///  - `_rowid = 10`
    ///  - `_rowid = 10 OR _rowid = 20 OR _rowid = 30`
    ///  - `_rowid IN (10, 20, 30)`
    ///  - `_rowaddr = 10`
    ///  - `_rowaddr = 10 OR _rowaddr = 20 OR _rowaddr = 30`
    ///  - `_rowaddr IN (10, 20, 30)`
    ///  - `_rowoffset = 10`
    ///  - `_rowoffset = 10 OR _rowoffset = 20 OR _rowoffset = 30`
    ///  - `_rowoffset IN (10, 20, 30)`
    ///
    /// The _rowid / _rowaddr / _rowoffset determine if we are taking by row id, address, or offset.
    ///
    /// If a take expression is combined with some other filter via an AND then the remainder will be
    /// returned as well.  For example, `_rowid = 10` will return (take_op, None) and
    /// `_rowid = 10 AND x > 70` will return (take_op, Some(x > 70)).
    pub(in crate::dataset) fn try_from_expr(expr: &Expr) -> Option<(Self, Option<Expr>)> {
        if let Expr::BinaryExpr(binary) = expr {
            match binary.op {
                datafusion_expr::Operator::And => {
                    let left_take = Self::try_from_expr(&binary.left);
                    let right_take = Self::try_from_expr(&binary.right);
                    match (left_take, right_take) {
                        (Some(_), Some(_)) => {
                            // This is something like...
                            //
                            // _rowid = 10 AND _rowid = 20
                            //
                            // ...which is kind of nonsensical.  Better to just return None.
                            return None;
                        }
                        (Some((left_op, left_rem)), None) => {
                            let remainder = match left_rem {
                                // If there is a remainder on the left side we combine it.  This _should_
                                // be something like converting (_rowid = 10 AND x > 70) AND y > 80
                                // to (_rowid = 10) AND (x > 70 AND y > 80) which should be valid
                                Some(expr) => Expr::and(expr, binary.right.as_ref().clone()),
                                None => binary.right.as_ref().clone(),
                            };
                            return Some((left_op, Some(remainder)));
                        }
                        (None, Some((right_op, right_rem))) => {
                            let remainder = match right_rem {
                                Some(expr) => Expr::and(expr, binary.left.as_ref().clone()),
                                None => binary.left.as_ref().clone(),
                            };
                            return Some((right_op, Some(remainder)));
                        }
                        (None, None) => {
                            return None;
                        }
                    }
                }
                datafusion_expr::Operator::Eq => {
                    // Check for _rowid = literal
                    if let (Expr::Column(col), Expr::Literal(lit, _)) =
                        (binary.left.as_ref(), binary.right.as_ref())
                        && let Some(ScalarValue::UInt64(Some(val))) =
                            safe_coerce_scalar(lit, &DataType::UInt64)
                    {
                        if col.name == ROW_ID {
                            return Some((Self::RowIds(vec![val]), None));
                        } else if col.name == ROW_ADDR {
                            return Some((Self::RowAddrs(vec![val]), None));
                        } else if col.name == ROW_OFFSET {
                            return Some((Self::RowOffsets(vec![val]), None));
                        }
                    }
                }
                datafusion_expr::Operator::Or => {
                    let left_take = Self::try_from_expr(&binary.left);
                    let right_take = Self::try_from_expr(&binary.right);
                    if let (Some(left), Some(right)) = (left_take, right_take) {
                        if left.1.is_some() || right.1.is_some() {
                            // This would be something like...
                            //
                            // (_rowid = 10 AND x > 70) OR _rowid = 20
                            //
                            // I don't think it's correct to convert this into a take operation
                            // which would give us (_rowid = 10 OR _rowid = 20) AND x > 70
                            return None;
                        }
                        return left.0.merge(right.0).map(|op| (op, None));
                    }
                }
                _ => {}
            }
        } else if let Expr::InList(in_expr) = expr
            // A negated InList (`_rowid NOT IN (...)`) is the complement of
            // the listed ids, not a take of them. Small lists are expanded
            // into `!=` conjunctions by the expression simplifier before they
            // get here, but larger ones arrive as `negated: true`.
            && !in_expr.negated
            && let Expr::Column(col) = in_expr.expr.as_ref()
            && let Some(u64s) = Self::extract_u64_list(&in_expr.list)
        {
            if col.name == ROW_ID {
                return Some((Self::RowIds(u64s), None));
            } else if col.name == ROW_ADDR {
                return Some((Self::RowAddrs(u64s), None));
            } else if col.name == ROW_OFFSET {
                return Some((Self::RowOffsets(u64s), None));
            }
        }
        None
    }
}

/// Output columns and batch ordering for a [`Scanner`] scan plan.
///
/// System columns are appended after the projected data columns by
/// [`LanceScanExec`], so they are not part of the projection schema.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ScanOptions {
    /// Append the `_rowid` column.
    pub(super) with_row_id: bool,
    /// Append the `_rowaddr` column.
    pub(super) with_row_address: bool,
    /// Append the `_row_last_updated_at_version` column.
    pub(super) with_row_last_updated_at_version: bool,
    /// Append the `_row_created_at_version` column.
    pub(super) with_row_created_at_version: bool,
    /// Keep deleted rows with null row identity instead of filtering them out.
    ///
    /// Setting this uses the validity of the `_rowid` column as a selection
    /// vector. Read more in [`crate::io::FileReader`].
    pub(super) with_make_deletions_null: bool,
    /// Emit batches in fragment order.
    ///
    /// [`Scanner::scan`] resolves this from the scanner's query state; direct
    /// callers of [`Scanner::scan_fragments`] set it explicitly.
    pub(super) ordered: bool,
}

impl Scanner {
    // Helper function for filtered_read
    //
    // Do not call this directly, use filtered_read instead
    //
    // First return value is the plan, second is whether the limit was pushed down
    pub(in crate::dataset) async fn legacy_filtered_read(
        &self,
        filter_plan: &ExprFilterPlan,
        projection: Projection,
        make_deletions_null: bool,
        fragments: Option<Arc<Vec<Fragment>>>,
        scan_range: Option<Range<u64>>,
        is_prefilter: bool,
    ) -> Result<PlannedFilteredScan> {
        let fragments = fragments.unwrap_or(self.dataset.fragments().clone());
        let mut filter_pushed_down = false;

        let plan: Arc<dyn ExecutionPlan> = if filter_plan.has_index_query() {
            if self.include_deleted_rows {
                return Err(Error::invalid_input_source(
                    "Cannot include deleted rows in a scalar indexed scan".into(),
                ));
            }
            self.scalar_indexed_scan(projection, filter_plan, fragments)
                .await
        } else if !is_prefilter
            && filter_plan.has_refine()
            && self.batch_size.is_none()
            && self.use_stats
            && !self.filter_references_version_columns(filter_plan)
        {
            filter_pushed_down = true;
            self.pushdown_scan(false, filter_plan)
        } else {
            let ordered = if self.ordering.is_some() || self.nearest.is_some() {
                // If we are sorting the results there is no need to scan in order
                false
            } else if projection.with_row_last_updated_at_version
                || projection.with_row_created_at_version
            {
                // Version columns require ordered scanning because version metadata
                // is indexed by position within each fragment
                true
            } else {
                self.ordered
            };

            let projection = if let Some(refine_expr) = filter_plan.refine_expr.as_ref() {
                if is_prefilter {
                    let refine_cols = Planner::column_names_in_expr(refine_expr);
                    projection.union_columns(refine_cols, OnMissing::Error)?
                } else {
                    projection
                }
            } else {
                projection
            };

            // Can't push down limit for legacy scan if there is a refine step
            let scan_range = if filter_plan.has_refine() {
                None
            } else {
                scan_range
            };

            let scan = self.scan_fragments(
                ScanOptions {
                    with_row_id: projection.with_row_id,
                    // Either the caller's own projection (an FTS flat scan asks
                    // for `_rowaddr` so its rows rank against index hits) or the
                    // scan's output projection can call for the address.
                    with_row_address: projection.with_row_addr
                        || self.projection_plan.physical_projection.with_row_addr,
                    with_row_last_updated_at_version: self
                        .projection_plan
                        .physical_projection
                        .with_row_last_updated_at_version,
                    with_row_created_at_version: self
                        .projection_plan
                        .physical_projection
                        .with_row_created_at_version,
                    with_make_deletions_null: make_deletions_null,
                    ordered,
                },
                Arc::new(projection.to_bare_schema()),
                fragments,
                scan_range,
            );

            if filter_plan.has_refine() && is_prefilter {
                Ok(Arc::new(LanceFilterExec::try_new(
                    filter_plan.refine_expr.clone().unwrap(),
                    scan,
                )?) as Arc<dyn ExecutionPlan>)
            } else {
                Ok(scan)
            }
        }?;
        Ok(PlannedFilteredScan {
            plan,
            limit_pushed_down: false,
            filter_pushed_down,
        })
    }

    pub(super) fn index_expr_result_format(&self) -> IndexExprResultWireFormat {
        if self.relational_algebra_version > 2 {
            IndexExprResultWireFormat::TwoMask
        } else {
            // Version 2 adds the domain tag without changing the interval encoding.
            IndexExprResultWireFormat::ThreeVariant
        }
    }

    // A plain-scan external row mask is fed as the FilteredReadExec row source so
    // only masked rows are read, with any SQL filter applied as a refine on top.
    // Vector and full-text searches apply the mask via their own prefilter paths
    // (KNN external_mask / FTS build_prefilter / MinHash search node and its
    // flat branch), so this plain-scan source is scoped to scans that are none
    // of them. FTS and MinHash in particular have nearest.is_none(), so excluding
    // them here keeps their prefilter's own filtered read unmasked.
    pub(super) fn use_external_mask(&self) -> bool {
        self.nearest.is_none()
            && self.full_text_query.is_none()
            && self.minhash_query.is_none()
            && self.external_row_mask.is_some()
    }

    // The filter plan actually handed to the filtered read. With an external mask
    // active the mask is the row source, so any SQL filter is demoted to a refine
    // on top of it; otherwise the plan is used as-is. Projection and scan-range
    // planning must be done against this, not the raw filter_plan, so refine
    // columns are retained and limit/offset is not pushed down before masking.
    fn effective_filter_plan(&self, filter_plan: &ExprFilterPlan) -> ExprFilterPlan {
        if self.use_external_mask() {
            match filter_plan.full_expr.clone() {
                Some(expr) => ExprFilterPlan::new_refine_only(expr),
                None => ExprFilterPlan::default(),
            }
        } else {
            filter_plan.clone()
        }
    }

    // Read options carrying the scanner's batch size, readahead and I/O settings.
    fn read_options(&self, projection: Projection) -> Result<FilteredReadOptions> {
        // Bound the decode fan-out by `batch_readahead`.
        let mut read_options = FilteredReadOptions::new(projection).with_threading_mode(
            FilteredReadThreadingMode::OnePartitionMultipleThreads(self.batch_readahead),
        );

        if let Some(batch_size) = self.batch_size {
            read_options = read_options.with_batch_size(validate_batch_size(batch_size)?);
        }

        if let Some(file_reader_options) = self.resolved_file_reader_options() {
            read_options = read_options.with_file_reader_options(file_reader_options);
        }

        let list_structure = self.list_structure_modes()?;
        if !list_structure.is_empty() {
            read_options
                .file_reader_options
                .get_or_insert_default()
                .decoder_config
                .list_structure = Arc::new(list_structure);
        }

        if let Some(fragment_readahead) = self.fragment_readahead {
            read_options = read_options.with_fragment_readahead(fragment_readahead);
        }

        if let Some(io_buffer_size_bytes) = self.io_buffer_size {
            read_options = read_options.with_io_buffer_size(io_buffer_size_bytes);
        }

        if let Some(materialization_readahead_bytes) = self.materialization_readahead_bytes {
            read_options =
                read_options.with_materialization_readahead_bytes(materialization_readahead_bytes);
        }

        read_options.use_scalar_index = self.use_scalar_index;
        if !self.ignored_scalar_index_names.is_empty() {
            read_options.ignored_scalar_index_names =
                Arc::new(self.ignored_scalar_index_names.clone());
        }

        Ok(read_options)
    }

    // Helper function for filtered_read
    //
    // Do not call this directly, use filtered_read instead
    pub(in crate::dataset) async fn new_filtered_read(
        &self,
        filter_plan: &ExprFilterPlan,
        projection: Projection,
        make_deletions_null: bool,
        fragments: Option<Arc<Vec<Fragment>>>,
        scan_range: Option<Range<u64>>,
        session: Option<&dyn Session>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Kept for the overlay stale-Take path below, which re-evaluates blocked stale rows.
        let user_projection = projection.clone();
        let use_external_mask = self.use_external_mask();
        let effective_filter = self.effective_filter_plan(filter_plan);

        let mut read_options = self
            .read_options(projection)?
            .with_filter_plan(effective_filter);

        if let Some(rows) = &self.physical_row_addr_prefilter {
            read_options = read_options.with_physical_row_addr_prefilter(rows.clone());
        }

        if let Some(fragments) = fragments {
            read_options = read_options.with_fragments(fragments);
        }

        if let Some(scan_range) = scan_range {
            read_options = read_options.with_scan_range_before_filter(scan_range)?;
        }

        if make_deletions_null {
            read_options = read_options.with_deleted_rows()?;
            read_options.fragment_id_column = self
                .fragment_id_column
                .as_deref()
                .map(FragmentIdColumn::new);
        }

        if self.fast_search && filter_plan.has_index_query() {
            read_options = read_options.with_only_indexed_fragments();
        }

        if let Some(session) = session {
            read_options = read_options.with_physical_filters(session)?;
        }

        // Mask data overlay files: a row with an overlay committed after an index it relies on
        // touched an indexed field can no longer be trusted to that index. Block just those rows
        // from the index result (their fragments stay indexed, so non-stale rows keep the index)
        // and re-evaluate them on a targeted take path below — O(stale_rows), not O(fragment).
        let mut overlay_stale_rows =
            IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new());
        // An external mask is already the row source and reads current values.
        // It has no stale index entries to exclude or replay outside that mask.
        if !use_external_mask && let Some(index_query) = filter_plan.index_query.as_ref() {
            let candidate_frags = read_options
                .fragments
                .clone()
                .unwrap_or_else(|| self.dataset.fragments().clone());
            overlay_stale_rows = self
                .overlay_stale_index_rows(index_query, candidate_frags.as_slice())
                .await?;
            if self.scalar_index_policy == ScalarIndexPolicy::RequireFull
                && !overlay_stale_rows.is_empty()
            {
                return Err(Error::invalid_input(
                    "scalar_index_policy=require_full cannot replay stale index rows after an overlay",
                ));
            }
            // This feeds `FilteredReadExec`'s `EvaluatedIndex::without_rows`, which
            // ANDs it with a `ScalarIndexExec`-produced `IndexExprResult` — always
            // address-domain on the wire — so the block must be address-domain too.
            if let Some(block) = overlay_stale_rows.block_mask_by_address() {
                read_options = read_options.with_overlay_block(block);
            }
        }

        let result_format = self.index_expr_result_format();
        let index_input = if use_external_mask {
            // The mask is the only row source. Let mask_as_take_input resolve it
            // once, just as it does for a take restricted to specific addresses.
            Some(self.mask_as_take_input(RowAddrMask::all_rows()).await?)
        } else if let Some(index_query) = filter_plan.index_query.clone() {
            // A split can restrict the read through physical slices alone. Scope
            // the index and its coverage to the same fragments as the read.
            let fragments_in_scope = read_options.selected_fragments(&self.dataset);
            let fragment_scope = self
                .covered_fragments_in_scope(&index_query, &fragments_in_scope)
                .await?;
            if self.scalar_index_policy == ScalarIndexPolicy::RequireFull
                && fragment_scope.len() != fragments_in_scope.len() as u64
            {
                return Err(Error::invalid_input(format!(
                    "scalar_index_policy=require_full: scalar indices cover {} of {} fragments in the scan",
                    fragment_scope.len(),
                    fragments_in_scope.len()
                )));
            }
            // Manifest counts cover whole selected fragments, even for partial
            // slices, and need no extra I/O. Unknown counts (legacy manifests,
            // unknown deletion sizes) leave the whole figure unreported.
            let mut indexed_rows = Some(0u64);
            let mut scan_rows = Some(0u64);
            for fragment in fragments_in_scope.iter() {
                let rows = fragment.num_rows().map(|num_rows| num_rows as u64);
                scan_rows = rows.and_then(|rows| scan_rows.map(|total| total + rows));
                if fragment_scope.contains(fragment.id as u32) {
                    indexed_rows = rows.and_then(|rows| indexed_rows.map(|total| total + rows));
                }
            }
            let mut exec = ScalarIndexExec::new(self.dataset.clone(), index_query, result_format)
                .with_fragment_scope(fragment_scope.clone());
            if let Some((indexed_rows, scan_rows)) = indexed_rows.zip(scan_rows) {
                let unindexed_rows = scan_rows - indexed_rows;
                if !self.fast_search && unindexed_rows >= UNINDEXED_ROWS_WARN_THRESHOLD {
                    log::warn!(
                        "{unindexed_rows} rows are outside scalar index coverage for this scan \
                         ({indexed_rows} of {scan_rows} rows indexed). Consider running \
                         optimize_indices to cover newly appended data."
                    );
                }
                exec = exec.with_row_coverage(indexed_rows, scan_rows);
            }
            if let Some(segment_uuids) = self
                .scalar_index_selection
                .as_ref()
                .and_then(|selection| selection.segment_uuids.clone())
            {
                exec = exec.with_segment_uuids(segment_uuids);
            }
            if self.scalar_index_policy != ScalarIndexPolicy::RequireFull
                && !read_options.only_indexed_fragments
                && read_options.overlay_block.is_none()
                && read_options.full_filter.is_some()
            {
                let mut projected_cols = crate::io::exec::filtered_read::projected_column_names(
                    &read_options.projection,
                );
                if let Some(full_filter) = &read_options.full_filter {
                    projected_cols.extend(crate::io::exec::filtered_read::filter_read_columns(
                        full_filter,
                        &read_options.projection,
                    ));
                }
                let scope_bitmap: RoaringBitmap = fragments_in_scope
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect();
                let has_after_filter_limit = read_options.scan_range_after_filter.is_some()
                    || self.limit.is_some_and(|limit| limit < i64::MAX);
                let gate = crate::io::exec::scalar_index::ScalarIndexCostGate::for_dataset(
                    &self.dataset,
                    &projected_cols,
                    Some(&scope_bitmap),
                    Some(&fragment_scope),
                    false,
                    has_after_filter_limit,
                    1,
                    false,
                    false,
                );
                exec = exec.with_cost_gate(Some(gate));
                read_options.scalar_index_cost_gated = true;
            }
            Some(Arc::new(exec) as Arc<dyn ExecutionPlan>)
        } else {
            None
        };

        let fragment_id_column = read_options.fragment_id_column.clone();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(FilteredReadExec::try_new(
            self.dataset.clone(),
            read_options,
            index_input,
        )?);

        if overlay_stale_rows.is_empty() {
            return Ok(plan);
        }

        // Stale-Take path: take the stale rows' current (overlay-merged) values and re-apply the
        // full filter, then union with the indexed read. These rows were blocked from the index
        // result above, so this is the only path that can surface them.
        let filter = filter_plan.full_expr.as_ref().expect_ok()?;
        let filter_cols = Planner::column_names_in_expr(filter);
        let take_projection = user_projection.union_columns(filter_cols, OnMissing::Error)?;

        // Replay in physical coordinates, which visibility already resolved.
        // Taking by stable ID would serialize the selection and translate it
        // back to addresses before reading the same current values.
        let mut physical_rows = overlay_stale_rows.physical_selection();
        if let Some(selection) = &self.physical_row_addr_prefilter {
            physical_rows &= selection.as_ref();
        }
        // The external mask is keyed in the dataset's logical row-id space, so
        // the take carries a `_rowid` to filter on -- unless the caller
        // identifies its rows by address (an FTS branch ranks on the identifier
        // its postings store), in which case the mask is translated instead and
        // both branches of the union keep the one identity column.
        let masks_by_row_addr = take_projection.with_row_addr && !take_projection.with_row_id;
        let take_projection = if self.external_row_mask.is_some() && !masks_by_row_addr {
            take_projection.with_row_id()
        } else {
            take_projection
        };
        let mut stale_options = FilteredReadOptions::new(take_projection)
            .with_physical_row_addr_prefilter(Arc::new(physical_rows));
        stale_options.fragment_id_column = fragment_id_column;
        if let Some(fragments) = &self.fragments {
            stale_options = stale_options.with_fragments(Arc::new(fragments.clone()));
        }
        let mut stale_node: Arc<dyn ExecutionPlan> = Arc::new(FilteredReadExec::try_new(
            self.dataset.clone(),
            stale_options,
            None,
        )?);
        if let Some(mask) = &self.external_row_mask {
            stale_node = if masks_by_row_addr {
                let mask = DomainMask::row_ids(mask.clone())
                    .into_domain(&self.dataset, MaskDomain::RowAddress)
                    .await?;
                Arc::new(RowAddrMaskFilterExec::new_by_row_addr(stale_node, mask))
            } else {
                Arc::new(RowAddrMaskFilterExec::new(stale_node, mask.clone()))
            };
        }
        let planner = Planner::new(stale_node.schema());
        let optimized_filter = planner.optimize_expr(filter.clone())?;
        let filtered = Arc::new(match session {
            Some(session) => {
                LanceFilterExec::try_new_with_session(optimized_filter, stale_node, session)?
            }
            None => LanceFilterExec::try_new(optimized_filter, stale_node)?,
        });
        let stale_path: Arc<dyn ExecutionPlan> =
            Arc::new(project(filtered, plan.schema().as_ref())?);

        let unioned = UnionExec::try_new(vec![plan, stale_path])?;
        Ok(Arc::new(RepartitionExec::try_new(
            unioned,
            datafusion::physical_plan::Partitioning::RoundRobinBatch(1),
        )?))
    }

    // Helper function for filtered read
    //
    // Delegates to legacy or new filtered read based on dataset storage version
    #[allow(clippy::too_many_arguments)]
    pub(super) fn filtered_read<'a>(
        &'a self,
        filter_plan: &'a ExprFilterPlan,
        projection: Projection,
        make_deletions_null: bool,
        fragments: Option<Arc<Vec<Fragment>>>,
        scan_range: Option<Range<u64>>,
        is_prefilter: bool,
        session: Option<&'a dyn Session>,
    ) -> BoxFuture<'a, Result<PlannedFilteredScan>> {
        // The plain-scan mask path lives in new_filtered_read; legacy_filtered_read
        // has no equivalent, so a masked plain scan there would silently drop the
        // mask and return every row. Fail loudly instead. Vector and full-text
        // searches apply the mask via their own prefilter paths (ANN prefilter /
        // FTS build_prefilter) plus the RowAddrMaskFilterExec flat wrap, so they
        // are unaffected -- use_external_mask() is false for them.
        let is_legacy = self
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format()
            == lance_file::version::ConcreteFileVersion::V1;
        if is_legacy && (self.use_external_mask() || self.physical_row_addr_prefilter.is_some()) {
            return std::future::ready(Err(Error::not_supported(
                "row prefilters are not supported for plain scans on \
                 legacy-storage datasets",
            )))
            .boxed();
        }
        versions::filtered_read(
            self.dataset
                .manifest()
                .data_storage_format
                .lance_file_format(),
            self,
            filter_plan,
            projection,
            make_deletions_null,
            fragments,
            scan_range,
            is_prefilter,
            session,
        )
        .boxed()
    }

    // Convert genuine stable row ids into a take input using fragment lookups.
    // The ids themselves are not a valid `FilteredReadExec` index input, since that
    // node consumes row-address domain exclusively (see `mask_as_take_input`).
    async fn row_ids_as_take_input(
        &self,
        row_ids: RowAddrTreeMap,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let addrs = translate_row_id_treemap_to_row_addrs(&self.dataset, &row_ids).await?;
        self.mask_as_take_input(RowAddrMask::from_allowed(addrs))
            .await
    }

    // Wrap a row-address mask as a replayable literal index input for FilteredReadExec, so a
    // plain scan reads only the rows the mask selects.
    //
    // Every take-shaped row source funnels through here: plain takes, the
    // _rowid/_rowaddr predicate shortcut, and the overlay stale-row replay under
    // both scan and ANN. Intersecting the caller's mask once at this boundary is
    // what keeps the invariant on all of them; applying it per branch is how
    // branches get missed. The external mask uses the dataset's _rowid space,
    // which can differ from the physical addresses used by take inputs.
    async fn mask_as_take_input(&self, mask: RowAddrMask) -> Result<Arc<dyn ExecutionPlan>> {
        let mask = if let Some(external) = self.external_row_mask.as_deref() {
            let external =
                translate_mask_to_domain(&self.dataset, external, MaskDomain::RowAddress).await?;
            mask.intersect(external)
        } else {
            mask
        };
        let index_result = IndexExprResult::exact(mask);
        let fragments_covered = self.dataset.fragment_bitmap().as_ref().clone();
        let format = self.index_expr_result_format();
        let batch = index_result.serialize(&fragments_covered, format)?;
        // An index result is one control frame. Preserve both rows even when
        // the caller requests one-row data batches.
        Ok(Arc::new(RecordBatchExec::new(batch)))
    }

    // Row addresses need no conversion: `FilteredReadExec`'s index input is
    // address-domain natively (see `mask_as_take_input`).
    async fn row_addrs_as_take_input(&self, row_addrs: Vec<u64>) -> Result<Arc<dyn ExecutionPlan>> {
        self.mask_as_take_input(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
            row_addrs,
        )))
        .await
    }

    // The columns the source read must produce. If we have an aggregate, we only need the
    // columns referenced by the aggregate, not all the columns from the projection plan.
    pub(super) fn source_projection(&self) -> Result<Projection> {
        let Some(agg) = &self.aggregate else {
            let mut projection = self.projection_plan.physical_projection.clone();
            if let Some(ordering) = &self.ordering {
                let (sorting, content) = self.ordering_projections(ordering)?;
                // Keep row identity until descriptors have been replaced by bytes,
                // including hidden content sort keys on an unfiltered scan.
                let requires_payload_take = self.dataset.schema().fields_pre_order().any(|field| {
                    field.is_blob_v2()
                        && (projection.field_ids.contains(&field.id)
                            || content.field_ids.contains(&field.id))
                        && !projection.blob_handling.returns_description(field)
                        && sorting.blob_handling.returns_description(field)
                });
                projection.with_row_addr |= requires_payload_take;
                projection.blob_handling = sorting.blob_handling;
            }
            return Ok(projection);
        };
        let required_columns = agg.required_columns();
        if required_columns.is_empty() {
            // COUNT(*) or similar - no columns needed
            Ok(self.dataset.empty_projection())
        } else {
            // Aggregate needs specific columns
            self.dataset
                .empty_projection()
                .union_columns(&required_columns, OnMissing::Error)
        }
    }

    pub(super) async fn take_source(
        &self,
        take_op: TakeOperation,
        filter_plan: &ExprFilterPlan,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Read projected blobs as descriptors when the residual predicate needs them.
        // The final take loads their bytes for rows that passed the predicate.
        let filter_projection = self
            .dataset
            .empty_projection()
            .union_columns(filter_plan.refine_columns(), OnMissing::Ignore)?;
        let mut projection =
            self.with_filter_blob_descriptors(self.source_projection()?, &filter_projection);
        // Later stages take filter, aggregate and ordering columns by row address, and
        // an empty projection still needs an output column. The address is synthesized.
        projection.with_row_addr = true;

        let input = match take_op {
            TakeOperation::RowIds(ids) => {
                self.row_ids_as_take_input(RowAddrTreeMap::from_iter(ids))
                    .await
            }
            TakeOperation::RowAddrs(addrs) => self.row_addrs_as_take_input(addrs).await,
            TakeOperation::RowOffsets(offsets) => {
                let mut addrs =
                    row_offsets_to_row_addresses(&self.dataset.get_fragments(), &offsets).await?;
                addrs.retain(|addr| *addr != RowAddress::TOMBSTONE_ROW);
                self.row_addrs_as_take_input(addrs).await
            }
        }?;

        let mut filtered_read_options = self.read_options(projection)?;
        if let Some(fragment) = self.fragments.as_ref() {
            filtered_read_options =
                filtered_read_options.with_fragments(Arc::new(fragment.clone()));
        }
        if let Some(rows) = &self.physical_row_addr_prefilter {
            filtered_read_options =
                filtered_read_options.with_physical_row_addr_prefilter(rows.clone());
        }

        Ok(Arc::new(FilteredReadExec::try_new(
            self.dataset.clone(),
            filtered_read_options,
            Some(input),
        )?))
    }

    pub(super) async fn filtered_read_source(
        &self,
        filter_plan: &mut ExprFilterPlan,
        mut effective_projection: Projection,
        has_deferred_filter: bool,
        session: Option<&dyn Session>,
    ) -> Result<PlannedFilteredScan> {
        log::trace!("source is a filtered read");

        // A single-stage read may omit row identifiers, so it must also load
        // unprojected sort columns instead of relying on a later take.
        if let Some(ordering) = &self.ordering {
            effective_projection = effective_projection.union_columns(
                ordering.iter().map(|col| &col.column_name),
                OnMissing::Error,
            )?;
        }

        // Plan against the effective filter: with an external mask the SQL filter
        // becomes a refine, so its columns must be retained even when the original
        // plan resolved to an exact scalar-index query (has_refine() == false).
        let effective_filter = self.effective_filter_plan(filter_plan);
        let mut projection = if effective_filter.has_refine() {
            // If the filter plan has two steps (a scalar indexed portion and a refine portion) then
            // it makes sense to grab cheap columns during the first step to avoid taking them for
            // the second step. When a V2 caller already requests `_rowaddr`, that physical key
            // suffices for any follow-up take and avoids eagerly loading stable `_rowid` sequences
            // for fragments that match no rows.
            let eager = self.calc_eager_projection(&effective_filter, &effective_projection)?;
            if eager.with_row_addr && self.dataset.supports_physical_row_selection() {
                eager
            } else {
                eager.with_row_id()
            }
        } else if let Some(ordering) = &self.ordering
            && let Some(limit) = self.limit
            && !self.include_deleted_rows
            && self
                .dataset
                .manifest()
                .data_storage_format
                .lance_file_format()
                != lance_file::version::ConcreteFileVersion::V1
            && !self.top_k_keeps_every_row(limit)
            && !self.top_k_exceeds_take_threshold(limit)
        {
            // A top-k keeps only `limit` rows, so the take after the limit can fetch the
            // columns this read leaves out. Deleted rows have no row id to take by, legacy
            // files keep their one-pass read, and so does a limit that keeps every row. By
            // default a limit above the ordered path's take threshold also reads in one pass,
            // since taking that many rows one by one is slower than the sequential read. The
            // sort keys stay in the read whatever their width: deferring one would take it
            // for every row before the sort.
            let eager = self
                .calc_eager_projection(&effective_filter, &effective_projection)?
                .union_columns(
                    ordering.iter().map(|col| &col.column_name),
                    OnMissing::Error,
                )?;
            self.defer_columns(eager, effective_projection)?
        } else if self.ordering.is_none() // ordered scans keep the top-k rules above
            && self.scans_uncovered_fragments(&effective_filter).await?
        {
            // The uncovered fragments are filtered after reading, so take the columns the
            // materialization style defers for the matching rows only.
            let mut eager = self.calc_eager_projection(&effective_filter, &effective_projection)?;
            eager.with_row_addr = true;
            let mut projection = self.defer_columns(eager, effective_projection.clone())?;
            if projection.field_ids != effective_projection.field_ids {
                // Take by physical address even when `_rowid` is requested: a stable
                // `_rowid` key would load every selected fragment's row-id sequence.
                // The take adds `_rowid` back.
                projection.with_row_id = false;
            }
            projection
        } else {
            // If the filter plan only has one step then we just do a filtered read of all the
            // columns that the user asked for.
            effective_projection
        };

        if has_deferred_filter {
            projection.with_row_addr = true;
        }

        if projection.is_empty() {
            // If the user is not requesting any columns then we will scan the row address which
            // is cheap
            projection.with_row_addr = true;
        }

        // An external mask is applied as the row source inside new_filtered_read, so
        // limit/offset must not be pushed down as a pre-mask range (that would limit
        // rows before masking). Leaving scan_range None keeps limit_pushed_down false
        // so the limit is applied by a node above the masked source instead.
        let scan_range_plan = if filter_plan.is_empty()
            && !has_deferred_filter
            && !self.use_external_mask()
            && self.physical_row_addr_prefilter.is_none()
        {
            log::trace!("pushing scan_range into filtered_read");
            self.plan_scan_range(filter_plan).await?
        } else {
            None
        };
        let (fragments, scan_range) = match scan_range_plan {
            Some(plan) => (plan.fragments, Some(plan.range)),
            None => (self.fragments.clone().map(Arc::new), None),
        };

        self.filtered_read(
            filter_plan,
            projection,
            self.include_deleted_rows,
            fragments,
            scan_range,
            /*is_prefilter= */ false,
            session,
        )
        .await
    }

    /// Whether a top-k keeps every row of the scanned fragments, decided as
    /// `TopKLateMaterialization` does: the sort then drops nothing and a take
    /// would re-read every row. Unknown row counts keep the narrowed read.
    fn top_k_keeps_every_row(&self, limit: i64) -> bool {
        let fetch = self.offset.unwrap_or(0).saturating_add(limit);
        self.fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments())
            .iter()
            .map(|fragment| fragment.num_rows().or(fragment.physical_rows))
            .sum::<Option<usize>>()
            .is_some_and(|rows| usize::try_from(fetch).is_ok_and(|fetch| fetch >= rows))
    }

    /// Whether a top-k limit is above the take threshold of non-covering ordered reads,
    /// which keeps a large limit on the sequential read under the default style.
    fn top_k_exceeds_take_threshold(&self, limit: i64) -> bool {
        matches!(self.materialization_style, MaterializationStyle::Heuristic)
            && usize::try_from(limit).is_ok_and(|limit| limit > MAX_NON_COVERING_ORDERED_SCAN_LIMIT)
    }

    /// The fragments of `fragments_in_scope` that every index of `index_query` covers.
    async fn covered_fragments_in_scope(
        &self,
        index_query: &ScalarIndexExpr,
        fragments_in_scope: &[Fragment],
    ) -> Result<RoaringBitmap> {
        let targets = fragments_in_scope
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect::<RoaringBitmap>();
        Ok(
            ScalarIndexExec::fragments_covered_by_index_query(index_query, self.dataset.as_ref())
                .await?
                & targets,
        )
    }

    /// The projection of a read that leaves the columns outside `eager` to a later take,
    /// or `full` when that would leave nothing out.
    fn defer_columns(&self, eager: Projection, full: Projection) -> Result<Projection> {
        // Compare as the take does: a blob's descriptor children can differ in field ids
        // while the read already returns everything the take would fetch.
        let deferred = full
            .clone()
            .subtract_arrow_schema(&eager.to_arrow_schema(), OnMissing::Ignore)?;
        Ok(if deferred.is_empty() {
            full
        } else if eager.with_row_addr && self.dataset.supports_physical_row_selection() {
            eager
        } else {
            eager.with_row_id()
        })
    }

    /// Whether an index query's scan includes fragments the index does not cover, scoped
    /// to the fragments the read selects. `fast_search` never reads them, deleted rows
    /// have no identity to take by, and legacy files cannot take by physical address.
    async fn scans_uncovered_fragments(&self, filter_plan: &ExprFilterPlan) -> Result<bool> {
        let Some(index_query) = filter_plan.index_query.as_ref() else {
            return Ok(false);
        };
        if self.fast_search
            || self.include_deleted_rows
            || filter_plan.full_expr.is_none()
            || !self.dataset.supports_physical_row_selection()
        {
            return Ok(false);
        }
        let mut scope = FilteredReadOptions::new(self.dataset.empty_projection());
        if let Some(fragments) = &self.fragments {
            scope = scope.with_fragments(Arc::new(fragments.clone()));
        }
        if let Some(rows) = &self.physical_row_addr_prefilter {
            scope = scope.with_physical_row_addr_prefilter(rows.clone());
        }
        let fragments_in_scope = scope.selected_fragments(&self.dataset);
        let covered = self
            .covered_fragments_in_scope(index_query, &fragments_in_scope)
            .await?;
        Ok(covered.len() < fragments_in_scope.len() as u64)
    }

    /// Conservatively union stale rows across the scalar expression's selected leaves.
    /// The full predicate is replayed, so exclusions also survive expression negation.
    pub(super) async fn overlay_stale_index_rows<'a>(
        &self,
        index_expr: &ScalarIndexExpr,
        fragments: impl IntoIterator<Item = &'a Fragment> + Clone,
    ) -> Result<IndexVisibility> {
        if !self.dataset.manifest.uses_stable_row_ids()
            && fragments
                .clone()
                .into_iter()
                .all(|fragment| fragment.overlays.is_empty())
        {
            return Ok(IndexVisibility::from_physical_rows(
                self.dataset.clone(),
                HashMap::new(),
            ));
        }
        let mut searches = Vec::new();
        let mut stack = vec![index_expr];
        while let Some(expr) = stack.pop() {
            match expr {
                ScalarIndexExpr::Not(inner) => stack.push(inner),
                ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
                    stack.push(lhs);
                    stack.push(rhs);
                }
                ScalarIndexExpr::Query(search) => {
                    searches.push((search.column.as_str(), search.index_name.as_str()))
                }
            }
        }
        IndexVisibility::for_scalar_indices(
            self.dataset.clone(),
            &searches,
            fragments,
            self.scalar_index_selection
                .as_ref()
                .and_then(|selection| selection.segment_uuids.as_deref()),
        )
        .await
    }

    /// Resolve stale vector entries within the requested fragment scope.
    pub(super) fn overlay_stale_vector_rows(
        &self,
        segments: &[IndexMetadata],
    ) -> Result<IndexVisibility> {
        let fragments = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        IndexVisibility::from_segments(self.dataset.clone(), segments, fragments)
    }

    /// Read a result-domain row-address selection against current values and
    /// the same fragment and physical-row restrictions as the indexed branch.
    pub(super) async fn row_addrs_take(
        &self,
        rows: RowAddrTreeMap,
        projection: Projection,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let index_input = self
            .mask_as_take_input(RowAddrMask::from_allowed(rows))
            .await?;
        let mut read_options = FilteredReadOptions::new(projection);
        if let Some(fragments) = self.fragments.as_ref() {
            read_options = read_options.with_fragments(Arc::new(fragments.clone()));
        }
        if let Some(rows) = &self.physical_row_addr_prefilter {
            read_options = read_options.with_physical_row_addr_prefilter(rows.clone());
        }
        Ok(Arc::new(FilteredReadExec::try_new(
            self.dataset.clone(),
            read_options,
            Some(index_input),
        )?))
    }

    // First perform a lookup in a scalar index for ids and then perform a take on the
    // target fragments with those ids
    async fn scalar_indexed_scan(
        &self,
        projection: Projection,
        filter_plan: &ExprFilterPlan,
        fragments: Arc<Vec<Fragment>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!("scalar indexed scan");
        // One or more scalar indices cover this data and there is a filter which is
        // compatible with the indices.  Use that filter to perform a take instead of
        // a full scan.

        // If this unwrap fails we have a bug because we shouldn't be using this function unless we've already
        // checked that there is an index query
        let index_expr = filter_plan.index_query.as_ref().unwrap();

        let needs_recheck = index_expr.needs_recheck();

        // The caller may ask for `_rowaddr` to identify rows for a later step even when
        // the scan's own output does not carry it.
        let with_row_addr =
            projection.with_row_addr || self.projection_plan.physical_projection.with_row_addr;

        // Figure out which fragments are covered by ALL indices, and which rows within
        // covered fragments are stale due to data overlay files.
        let (relevant_frags, missing_frags, stale_rows) = self
            .partition_frags_by_coverage(index_expr, fragments)
            .await?;

        // Build the MaterializeIndexExec, blocking stale row addresses so the index never
        // emits them. Stale rows are re-scored separately via a targeted take below.
        let mut mat_exec = MaterializeIndexExec::new(
            self.dataset.clone(),
            index_expr.clone(),
            Arc::new(relevant_frags),
        );
        if let Some(segment_uuids) = self
            .scalar_index_selection
            .as_ref()
            .and_then(|selection| selection.segment_uuids.clone())
        {
            mat_exec = mat_exec.with_segment_uuids(segment_uuids);
        }
        let mat_exec = match stale_rows.block_mask().await? {
            Some(block) => mat_exec.with_overlay_block(block),
            None => mat_exec,
        };
        let mut plan: Arc<dyn ExecutionPlan> = Arc::new(mat_exec);

        let refine_expr = filter_plan.refine_expr.as_ref();

        // A recheck must evaluate the user's filter. Reconstructing it from the
        // index expression via `to_expr` is not equivalent for every query: an
        // `IS NULL` leaf carries no literal type, so its accessor cannot be
        // rebuilt exactly. The planner already owns the original filter, and a
        // recheck means the index result is only a candidate set.
        let recheck_filter = if needs_recheck {
            Some(filter_plan.full_expr.as_ref().expect_ok()?.clone())
        } else {
            None
        };

        // If all we want is the row ids then we can skip the take.  However, if there is a refine
        // or a recheck then we still need to do a take because we need filter columns.
        let needs_take =
            needs_recheck || projection.has_data_fields() || filter_plan.refine_expr.is_some();
        if needs_take {
            let mut take_projection = projection.clone();
            if let Some(recheck_filter) = recheck_filter.as_ref() {
                let filter_cols = Planner::column_names_in_expr(recheck_filter);
                take_projection = take_projection.union_columns(filter_cols, OnMissing::Error)?;
            }
            if let Some(refine_expr) = refine_expr {
                let refine_cols = Planner::column_names_in_expr(refine_expr);
                take_projection = take_projection.union_columns(refine_cols, OnMissing::Error)?;
            }
            // `TakeExec` cannot add an identity column; `AddRowAddrExec` adds it below.
            take_projection.with_row_addr = false;
            log::trace!("need to take additional columns for scalar_indexed_scan");
            plan = self.take(plan, take_projection)?;
        }

        let post_take_filter = match (needs_recheck, refine_expr) {
            (false, None) => None,
            (true, _) => recheck_filter,
            (false, Some(refine_expr)) => Some(refine_expr.clone()),
        };

        if let Some(post_take_filter) = post_take_filter {
            let planner = Planner::new(plan.schema());
            let optimized_filter = planner.optimize_expr(post_take_filter)?;

            log::trace!("applying post-take filter to indexed scan");
            plan = Arc::new(LanceFilterExec::try_new(optimized_filter, plan)?);
        }

        if with_row_addr {
            plan = Arc::new(AddRowAddrExec::try_new(plan, self.dataset.clone(), 0)?);
        }

        // Both the missing-fragments path (full scan) and the stale-rows path (targeted take)
        // need the user's projection extended with any filter columns. Compute it once.
        let fallback_projection: Option<Projection> =
            if !missing_frags.is_empty() || !stale_rows.is_empty() {
                let filter = filter_plan.full_expr.as_ref().expect_ok()?;
                let filter_cols = Planner::column_names_in_expr(filter);
                Some(
                    projection
                        .clone()
                        .union_columns(filter_cols, OnMissing::Error)?,
                )
            } else {
                None
            };

        let new_data_path: Option<Arc<dyn ExecutionPlan>> = if !missing_frags.is_empty() {
            log::trace!(
                "scalar_indexed_scan will need full scan of {} missing fragments",
                missing_frags.len()
            );

            // If there is new data then we need this:
            //
            // MaterializeIndexExec(old_frags) -> Take -> Union
            // Scan(new_frags) -> Filter -> Project    -|
            //
            // The project is to drop any columns we had to include
            // in the full scan merely for the sake of fulfilling the
            // filter.
            //
            // If there were no extra columns then we still need the project
            // because Materialize -> Take puts the row id at the left and
            // Scan puts the row id at the right
            let scan_projection = fallback_projection.clone().expect_ok()?;
            let filter = filter_plan.full_expr.as_ref().expect_ok()?;
            let scan_schema = Arc::new(scan_projection.to_bare_schema());
            let scan_arrow_schema = Arc::new(scan_schema.as_ref().into());
            let planner = Planner::new(scan_arrow_schema);
            let optimized_filter = planner.optimize_expr(filter.clone())?;

            let new_data_scan = self.scan_fragments(
                ScanOptions {
                    with_row_id: true,
                    with_row_address: with_row_addr,
                    with_row_last_updated_at_version: self
                        .projection_plan
                        .physical_projection
                        .with_row_last_updated_at_version,
                    with_row_created_at_version: self
                        .projection_plan
                        .physical_projection
                        .with_row_created_at_version,
                    with_make_deletions_null: false,
                    ordered: false,
                },
                scan_schema,
                missing_frags.into(),
                // No pushdown of limit/offset when doing scalar indexed scan
                None,
            );
            let filtered = Arc::new(LanceFilterExec::try_new(optimized_filter, new_data_scan)?);
            Some(Arc::new(project(filtered, plan.schema().as_ref())?))
        } else {
            log::trace!("scalar_indexed_scan will not need full scan of any missing fragments");
            None
        };

        // Stale-Take path: re-evaluate only the stale row addresses against the full filter
        // (row-level optimization). These rows were blocked from the index result above;
        // here we take their current (overlay-merged) values and re-apply the predicate.
        // The schema matches `plan` via `project(…, plan.schema())`.
        let stale_take_path: Option<Arc<dyn ExecutionPlan>> = if stale_rows.is_empty() {
            None
        } else {
            let filter = filter_plan.full_expr.as_ref().expect_ok()?;
            let take_projection = fallback_projection.expect_ok()?;

            let stale_node = self
                .row_addrs_take(stale_rows.physical_selection(), take_projection)
                .await?;

            let planner = Planner::new(stale_node.schema());
            let optimized_filter = planner.optimize_expr(filter.clone())?;
            let filtered = Arc::new(LanceFilterExec::try_new(optimized_filter, stale_node)?);
            Some(Arc::new(project(filtered, plan.schema().as_ref())?))
        };

        let extra_paths: Vec<Arc<dyn ExecutionPlan>> = [new_data_path, stale_take_path]
            .into_iter()
            .flatten()
            .collect();
        if extra_paths.is_empty() {
            Ok(plan)
        } else {
            let all_paths = std::iter::once(plan).chain(extra_paths).collect();
            let unioned = UnionExec::try_new(all_paths)?;
            Ok(Arc::new(RepartitionExec::try_new(
                unioned,
                datafusion::physical_plan::Partitioning::RoundRobinBatch(1),
            )?))
        }
    }

    fn get_io_buffer_size(&self) -> u64 {
        self.io_buffer_size.unwrap_or_else(default_io_buffer_size)
    }

    /// Create an Execution plan with a scan node
    pub(crate) fn scan(
        &self,
        range: Option<Range<u64>>,
        projection: Arc<Schema>,
    ) -> Arc<dyn ExecutionPlan> {
        let fragments = if let Some(fragment) = self.fragments.as_ref() {
            Arc::new(fragment.clone())
        } else {
            self.dataset.fragments().clone()
        };
        let ordered = if self.ordering.is_some() || self.nearest.is_some() {
            // If we are sorting the results there is no need to scan in order
            false
        } else {
            self.ordered
        };
        self.scan_fragments(
            ScanOptions {
                ordered,
                ..Default::default()
            },
            projection,
            fragments,
            range,
        )
    }

    pub(super) fn scan_fragments(
        &self,
        options: ScanOptions,
        projection: Arc<Schema>,
        fragments: Arc<Vec<Fragment>>,
        range: Option<Range<u64>>,
    ) -> Arc<dyn ExecutionPlan> {
        log::trace!("scan_fragments covered {} fragments", fragments.len());
        let config = LanceScanConfig {
            batch_size: self.get_batch_size(),
            batch_readahead: self.batch_readahead,
            fragment_readahead: self.fragment_readahead,
            io_buffer_size: self.get_io_buffer_size(),
            materialization_readahead_bytes: self.materialization_readahead_bytes,
            with_row_id: options.with_row_id,
            with_row_address: options.with_row_address,
            with_row_last_updated_at_version: options.with_row_last_updated_at_version,
            with_row_created_at_version: options.with_row_created_at_version,
            with_make_deletions_null: options.with_make_deletions_null,
            ordered_output: options.ordered,
            file_reader_options: self.resolved_file_reader_options(),
            parallelism_cap: None,
        };
        let fragment_id_column = if options.with_make_deletions_null {
            self.fragment_id_column
                .as_deref()
                .map(FragmentIdColumn::new)
        } else {
            None
        };
        Arc::new(LanceScanExec::new_with_fragment_id(
            self.dataset.clone(),
            fragments,
            range,
            projection,
            config,
            fragment_id_column,
        ))
    }

    fn pushdown_scan(
        &self,
        make_deletions_null: bool,
        filter_plan: &ExprFilterPlan,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        log::trace!("pushdown_scan");

        let config = ScanConfig {
            batch_readahead: self.batch_readahead,
            fragment_readahead: self
                .fragment_readahead
                .unwrap_or(LEGACY_DEFAULT_FRAGMENT_READAHEAD),
            with_row_id: self.projection_plan.physical_projection.with_row_id,
            with_row_address: self.projection_plan.physical_projection.with_row_addr,
            make_deletions_null,
            ordered_output: self.ordered,
            file_reader_options: self.resolved_file_reader_options(),
        };

        let fragments = if let Some(fragment) = self.fragments.as_ref() {
            Arc::new(fragment.clone())
        } else {
            self.dataset.fragments().clone()
        };

        Ok(Arc::new(LancePushdownScanExec::try_new(
            self.dataset.clone(),
            fragments,
            Arc::new(self.projection_plan.physical_projection.to_bare_schema()),
            filter_plan.refine_expr.clone().unwrap(),
            config,
        )?))
    }

    /// Take row indices produced by input plan from the dataset (with projection)
    ///
    /// Planned as a [`FilteredReadExec`] row-stream read; legacy (v1) storage
    /// keeps using [`TakeExec`].
    #[allow(deprecated)]
    pub(in crate::dataset) fn take(
        &self,
        input: Arc<dyn ExecutionPlan>,
        output_projection: Projection,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if output_projection.is_empty() {
            return Ok(input);
        }
        let output_schema = output_projection.to_arrow_schema();
        let input_schema = input.schema();
        let carried_fields = input_schema
            .fields()
            .iter()
            .filter(|field| {
                !output_schema
                    .field_with_name(field.name())
                    .is_ok_and(|expected| blob_layout_differs(expected, field))
            })
            .cloned()
            .collect::<Vec<_>>();
        let input = if carried_fields.len() != input_schema.fields().len() {
            // Remove the old representation so the row-stream read fetches the requested one.
            let carried_schema = arrow_schema::Schema::new_with_metadata(
                carried_fields,
                input_schema.metadata().clone(),
            );
            Arc::new(project(input, &carried_schema)?) as Arc<dyn ExecutionPlan>
        } else {
            input
        };
        // A plan that identifies its rows physically (an FTS node ranks and
        // pages on the row address its postings store) still owes the caller a
        // `_rowid` when one was projected. The take itself reads by address and
        // the row id is derived from it afterwards, so the identifier the plan
        // ranks on stays out of the read, the row id costs one lookup per output
        // row, and `TakeExec` -- which cannot insert an identity column -- never
        // has to.
        let input_schema = input.schema();
        let derive_row_id = output_projection.with_row_id
            && input_schema.column_with_name(ROW_ID).is_none()
            && input_schema.column_with_name(ROW_ADDR).is_some();
        let mut take_projection = output_projection;
        if derive_row_id {
            take_projection.with_row_id = false;
        }
        let fields_to_take = take_projection
            .clone()
            .subtract_arrow_schema(input_schema.as_ref(), OnMissing::Ignore)?;
        let taken = if fields_to_take.is_empty() {
            // No new columns needed
            input
        } else {
            versions::take(
                self.dataset
                    .manifest()
                    .data_storage_format
                    .lance_file_format(),
                self,
                input,
                take_projection,
            )?
        };
        if derive_row_id {
            return Ok(Arc::new(AddRowIdExec::try_new(
                taken,
                self.dataset.clone(),
                /*rowid_pos=*/ 0,
            )?));
        }
        Ok(taken)
    }

    pub(in crate::dataset) fn take_current(
        &self,
        input: Arc<dyn ExecutionPlan>,
        output_projection: Projection,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input_schema = input.schema();
        let has_row_id = input_schema.column_with_name(ROW_ID).is_some();
        let has_row_addr = input_schema.column_with_name(ROW_ADDR).is_some();
        if has_row_id || has_row_addr {
            // Pass the full (un-subtracted) target so a rebuild against a
            // different child re-derives what to fetch, and preserve carried
            // identity columns (downstream nodes may key off them; the final
            // ProjectionExec trims for free)
            let mut projection = output_projection;
            projection.with_row_id |= has_row_id;
            projection.with_row_addr |= has_row_addr;
            let mut read_options = self.read_options(projection)?;
            if self.include_deleted_rows {
                // Forwarded so the row-stream read rejects it: deleted rows
                // carry a null row id, which the take would silently drop
                read_options = read_options.with_deleted_rows()?;
            }
            if let Some(fragments) = &self.fragments {
                read_options = read_options.with_fragments(Arc::new(fragments.clone()));
            }
            return Ok(Arc::new(FilteredReadExec::try_new(
                self.dataset.clone(),
                read_options,
                Some(input),
            )?));
        }

        self.take_legacy(input, output_projection)
    }

    #[allow(deprecated)]
    pub(in crate::dataset) fn take_legacy(
        &self,
        input: Arc<dyn ExecutionPlan>,
        output_projection: Projection,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let coalesced = Arc::new(CoalesceBatchesExec::new(
            input.clone(),
            self.get_batch_size(),
        ));
        if let Some(take_plan) = TakeExec::try_new_with_batch_size(
            self.dataset.clone(),
            coalesced,
            output_projection,
            self.resolved_file_reader_options()
                .and_then(|o| o.batch_size_bytes),
        )? {
            Ok(Arc::new(take_plan))
        } else {
            // No new columns needed
            Ok(input)
        }
    }

    /// Global offset-limit of the result of the input plan
    pub(super) fn limit_node(&self, plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        if self.limit == Some(0) {
            // A zero fetch pushed into a sort would make DataFusion's TopK panic.
            return Arc::new(EmptyExec::new(plan.schema()));
        }
        Arc::new(GlobalLimitExec::new(
            plan,
            *self.offset.as_ref().unwrap_or(&0) as usize,
            self.limit.map(|l| l as usize),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::logical_expr::{col, lit};

    // Unit-level companion to the NOT IN case in
    // test_filter_to_take_with_stable_row_ids: exercises the lowering directly,
    // independent of the expression simplifier's InList expansion threshold
    // (which the end-to-end test depends on to keep the list unexpanded).
    #[test]
    fn take_operation_rejects_negated_in_list() {
        // All three virtual columns share the one InList arm, so the guard has
        // to hold for each of them.
        for column in [ROW_ID, ROW_ADDR, ROW_OFFSET] {
            let positive = col(column).in_list(vec![lit(0u64), lit(1u64)], false);
            let lowered = TakeOperation::try_from_expr(&positive);
            let ids = match lowered {
                Some((TakeOperation::RowIds(ids), None))
                | Some((TakeOperation::RowAddrs(ids), None))
                | Some((TakeOperation::RowOffsets(ids), None)) => ids,
                other => panic!("{column} IN (0, 1) must lower into a take, got {other:?}"),
            };
            assert_eq!(ids, vec![0, 1], "wrong ids lowered for {column}");

            let negated = col(column).in_list(vec![lit(0u64), lit(1u64)], true);
            assert!(
                TakeOperation::try_from_expr(&negated).is_none(),
                "a negated InList on {column} is the complement of the listed ids \
                 and must not lower into a take of them"
            );
        }
    }
}
