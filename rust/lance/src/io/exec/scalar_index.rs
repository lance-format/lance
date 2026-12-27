// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use super::utils::{IndexMetrics, InstrumentedRecordBatchStreamAdapter};
use crate::{
    Dataset,
    dataset::{
        fragment::FileFragment,
        rowids::{
            load_row_id_sequences, translate_mask_to_domain, translate_row_id_mask_to_row_addrs,
        },
    },
    index::{
        prefilter::DatasetPreFilter,
        scalar_logical::{
            LogicalScalarIndex, OpenedScalarIndexCache, open_named_scalar_index,
            open_scalar_index_segments_with_physical_rows, scalar_index_fragment_bitmap,
        },
    },
};
use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array, cast::AsArray, types::UInt64Type};
use arrow_schema::{DataType, Schema, SchemaRef};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::{
    execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        execution_plan::{Boundedness, EmissionType},
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
    scalar::ScalarValue,
};
use datafusion_physical_expr::EquivalenceProperties;
use futures::{
    FutureExt, StreamExt, TryFutureExt, TryStreamExt, future::BoxFuture, stream::BoxStream,
};
use lance_arrow::memory::RetainedBatchMemory;
use lance_core::utils::tokio::{
    capture_compute_concurrency, get_num_compute_intensive_cpus, limit_compute_concurrency,
};
use lance_core::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, ROW_ID_FIELD, Result,
    deepsize::DeepSizeOf,
    memory::{cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes},
    utils::{address::RowAddress, deletion::DeletionVector},
};
use lance_datafusion::{
    chunker::break_stream,
    signed_zero::zero_encodings,
    utils::{
        ExecutionPlanMetricsSetExt, SCALAR_INDEX_MAX_ALLOWED_METRIC,
        SCALAR_INDEX_MAX_BLOCKED_METRIC, SCALAR_INDEX_MIN_ALLOWED_METRIC,
        SCALAR_INDEX_MIN_BLOCKED_METRIC, SCALAR_INDEX_SEARCH_TIME_METRIC,
        SCALAR_INDEX_SER_TIME_METRIC,
    },
};
use lance_derive::async_trait;
use lance_index::{
    Index, IndexType,
    metrics::MetricsCollector,
    scalar::{
        AnyQuery, CreatedIndex, IndexStore, InternalScalarIndexCostEstimate, OldIndexDataFilter,
        SargableQuery, ScalarIndex, ScalarIndexParams, SearchOptions, SearchResult, UpdateCriteria,
        estimate_scalar_index_search_cost,
        expression::{ScalarIndexExpr, ScalarIndexLoader, ScalarIndexSearch},
    },
};
use lance_select::{
    IndexExprResult, MaskDomain, NullableIndexExprResult, NullableRowAddrSet, RowAddrMask,
    RowAddrSelection, RowAddrTreeMap, RowSetOps, result::IndexExprResultWireFormat,
};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use tracing::{debug_span, instrument};

/// Flushes accumulated per-query `IoStats` into `IndexMetrics` gauges when an
/// async scalar-index execution future or stream finishes, errors, or is dropped.
struct FlushIoGuard<'a>(&'a IndexMetrics);

impl Drop for FlushIoGuard<'_> {
    fn drop(&mut self) {
        self.0.flush_io();
    }
}

struct OwnedFlushIoGuard(Arc<IndexMetrics>);

impl Drop for OwnedFlushIoGuard {
    fn drop(&mut self) {
        self.0.flush_io();
    }
}

#[async_trait]
impl ScalarIndexLoader for Dataset {
    async fn load_index(
        &self,
        column: &str,
        index_name: &str,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>> {
        open_named_scalar_index(self, column, index_name, metrics).await
    }

    async fn row_id_result_to_row_addrs(
        &self,
        result: NullableIndexExprResult,
    ) -> Result<NullableIndexExprResult> {
        // Addresses and row ids only diverge under stable row ids; otherwise the
        // id is the address and there is nothing to translate.
        if !self.manifest.uses_stable_row_ids() {
            return Ok(result.with_domain(MaskDomain::RowAddress));
        }

        result
            .try_map(|mask| translate_row_id_mask_to_row_addrs(self, mask))
            .await
            .map(|r| r.with_domain(MaskDomain::RowAddress))
    }
}

fn restrict_treemap_to_fragments(rows: &mut RowAddrTreeMap, fragments: &RoaringBitmap) {
    let covered = rows
        .iter()
        .map(|(fragment, _)| *fragment)
        .filter(|fragment| fragments.contains(*fragment))
        .collect::<Vec<_>>();
    rows.retain_fragments(covered);
}

fn restrict_search_result_to_fragments(
    result: SearchResult,
    fragments: &RoaringBitmap,
) -> SearchResult {
    let restrict = |set: NullableRowAddrSet| {
        if set.selected_rows().is_empty() && set.null_rows().is_empty() {
            return set;
        }
        let (mut selected, mut nulls) = set.into_parts();
        restrict_treemap_to_fragments(&mut selected, fragments);
        restrict_treemap_to_fragments(&mut nulls, fragments);
        NullableRowAddrSet::new(selected, nulls)
    };
    match result {
        SearchResult::Exact(set) => SearchResult::Exact(restrict(set)),
        SearchResult::AtMost(set) => SearchResult::AtMost(restrict(set)),
        SearchResult::AtLeast(set) => SearchResult::AtLeast(restrict(set)),
    }
}

/// Query-time wrapper that restricts physical-address [`SearchResult`] hits to
/// a scan's `fragment_scope` while preserving the inner index's native row domain.
#[derive(Debug)]
struct FragmentScopedScalarIndex {
    inner: Arc<dyn ScalarIndex>,
    fragments: RoaringBitmap,
    /// Full physical row count across all fragments covered by the underlying
    /// segment(s) prior to fragment restriction.
    segment_physical_rows: u64,
}

impl DeepSizeOf for FragmentScopedScalarIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context) + self.fragments.serialized_size()
    }
}

#[async_trait]
impl Index for FragmentScopedScalarIndex {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        self.inner.statistics()
    }

    async fn prewarm(&self) -> Result<()> {
        self.inner.prewarm().await
    }

    fn index_type(&self) -> IndexType {
        self.inner.index_type()
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        self.inner.calculate_included_frags().await
    }
}

#[async_trait]
impl ScalarIndex for FragmentScopedScalarIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search_with_options(query, SearchOptions::default(), metrics)
            .await
    }

    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let result = self
            .inner
            .search_with_options(query, options, metrics)
            .await?;
        Ok(restrict_search_result_to_fragments(result, &self.fragments))
    }

    fn results_are_row_addresses(&self) -> bool {
        self.inner.results_are_row_addresses()
    }

    async fn remap(
        &self,
        _mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
        _dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        Err(Error::not_supported(
            "FragmentScopedScalarIndex is a query-time wrapper and does not support remap",
        ))
    }

    async fn update(
        &self,
        _new_data: datafusion::physical_plan::SendableRecordBatchStream,
        _dest_store: &dyn IndexStore,
        _old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        Err(Error::not_supported(
            "FragmentScopedScalarIndex is a query-time wrapper and does not support update",
        ))
    }

    fn update_criteria(&self) -> UpdateCriteria {
        self.inner.update_criteria()
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        self.inner.derive_index_params()
    }
}

pub(crate) struct ScopedScalarIndexLoader<'a> {
    dataset: &'a Dataset,
    fragments: Option<&'a RoaringBitmap>,
    segment_uuids: Option<&'a HashSet<uuid::Uuid>>,
    leaf_fragments: Option<&'a RoaringBitmap>,
    opened_cache: Option<&'a OpenedScalarIndexCache>,
}

impl<'a> ScopedScalarIndexLoader<'a> {
    pub(crate) async fn for_expr(
        expr: &ScalarIndexExpr,
        dataset: &'a Dataset,
        fragments: Option<&'a RoaringBitmap>,
        segment_uuids: Option<&'a HashSet<uuid::Uuid>>,
    ) -> Result<Self> {
        Self::for_expr_with_cache(expr, dataset, fragments, segment_uuids, None).await
    }

    pub(crate) async fn for_expr_with_cache(
        expr: &ScalarIndexExpr,
        dataset: &'a Dataset,
        fragments: Option<&'a RoaringBitmap>,
        segment_uuids: Option<&'a HashSet<uuid::Uuid>>,
        opened_cache: Option<&'a OpenedScalarIndexCache>,
    ) -> Result<Self> {
        let live = dataset.load_fragment_bitmap().await?;
        let leaf_fragments =
            fragments.filter(|scope| *scope != live.as_ref() && !Self::contains_negation(expr));
        Ok(Self {
            dataset,
            fragments,
            segment_uuids,
            leaf_fragments,
            opened_cache,
        })
    }

    // NOT can turn leaf hits into exclusions outside the fragment scope.
    // Sibling leaves can also affect those exclusions, e.g. (NOT a) OR b.
    fn contains_negation(expr: &ScalarIndexExpr) -> bool {
        let mut pending = vec![expr];
        while let Some(node) = pending.pop() {
            match node {
                ScalarIndexExpr::Not(_) => return true,
                ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
                    pending.push(lhs);
                    pending.push(rhs);
                }
                ScalarIndexExpr::Query(_) => {}
            }
        }
        false
    }
}

#[async_trait]
impl ScalarIndexLoader for ScopedScalarIndexLoader<'_> {
    async fn load_index(
        &self,
        column: &str,
        index_name: &str,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let (index, segment_physical_rows) = open_scalar_index_segments_with_physical_rows(
            self.dataset,
            column,
            index_name,
            self.fragments,
            self.segment_uuids,
            metrics,
            self.opened_cache,
        )
        .await?;
        // Without stable row IDs, native row IDs can be scoped as addresses.
        if let Some(fragments) = self.leaf_fragments
            && (index.results_are_row_addresses() || !self.dataset.manifest.uses_stable_row_ids())
        {
            return Ok(Arc::new(FragmentScopedScalarIndex {
                inner: index,
                fragments: fragments.clone(),
                segment_physical_rows,
            }));
        }
        Ok(index)
    }

    async fn row_id_result_to_row_addrs(
        &self,
        result: NullableIndexExprResult,
    ) -> Result<NullableIndexExprResult> {
        self.dataset.row_id_result_to_row_addrs(result).await
    }
}

/// Finalize an [`IndexExprResult`] to row-address domain, converting via the
/// dataset's fragment lookups if it is currently row-id domain (e.g. a lone
/// Inverted/NGram/MinHashLSH predicate, or a legacy pre-migration BTree/Bitmap
/// segment, with no address-domain sibling to force conversion during `And`/
/// `Or` combination — see `ScalarIndexExpr::evaluate_with_options`). A no-op
/// when already row-address domain, which is the common case.
pub(crate) async fn finalize_to_row_addrs(
    dataset: &Dataset,
    result: IndexExprResult,
) -> Result<IndexExprResult> {
    if result.domain == MaskDomain::RowAddress {
        return Ok(result);
    }
    result
        .try_map(|mask| async move {
            translate_mask_to_domain(dataset, &mask, MaskDomain::RowAddress).await
        })
        .await
        .map(|r| r.with_domain(MaskDomain::RowAddress))
}

/// Finalize an [`IndexExprResult`] to row-id domain, converting via the
/// dataset's per-fragment row-id sequences if it is currently row-address
/// domain. A no-op when already row-id domain (including every
/// non-stable-row-id dataset, where address and id coincide).
///
/// This loads the touched fragments' row-id sequences for [`MaterializeIndexExec`],
/// whose take-by-id contract genuinely needs row ids, and for
/// [`super::prefilter_union::PrefilterUnionExec`], whose `missing` branch is
/// pinned to row-id domain (see that module); the fast path to
/// [`super::filtered_read::FilteredReadExec`] never calls this.
pub(crate) async fn finalize_to_row_ids(
    dataset: &Dataset,
    result: IndexExprResult,
) -> Result<IndexExprResult> {
    if result.domain == MaskDomain::RowId || !dataset.manifest.uses_stable_row_ids() {
        return Ok(result.with_domain(MaskDomain::RowId));
    }
    result
        .try_map(
            |mask| async move { translate_mask_to_domain(dataset, &mask, MaskDomain::RowId).await },
        )
        .await
        .map(|r| r.with_domain(MaskDomain::RowId))
}

/// Bound a physical-address upper bound to the fragments its query covered,
/// for use as a prefilter. A shared scalar index segment can list addresses
/// outside its query coverage; those allow-list entries are dropped.
/// Keep all exclusions: removing a block-list entry would admit that row.
pub(crate) fn prefilter_upper_in_coverage(
    mut upper: RowAddrMask,
    fragments_covered: &RoaringBitmap,
) -> RowAddrMask {
    if let RowAddrMask::AllowList(set) = &mut upper {
        set.retain_fragments(fragments_covered.iter());
    }
    upper
}

/// Recursively attach an execution-scoped [`OpenedScalarIndexCache`] to any
/// [`ScalarIndexExec`] descendant bound to the same pinned `dataset` snapshot.
pub(crate) fn attach_shared_opened_indices(
    plan: &Arc<dyn ExecutionPlan>,
    dataset: &Arc<Dataset>,
    cache: &OpenedScalarIndexCache,
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(scalar_exec) = plan.downcast_ref::<ScalarIndexExec>() {
        if Arc::ptr_eq(scalar_exec.dataset(), dataset) {
            return Ok(Arc::new(
                scalar_exec.with_shared_opened_indices(cache.clone()),
            ));
        }
        return Ok(plan.clone());
    }
    let children = plan.children();
    if children.is_empty() {
        return Ok(plan.clone());
    }
    let mut changed = false;
    let mut new_children = Vec::with_capacity(children.len());
    for child in children {
        let updated = attach_shared_opened_indices(child, dataset, cache)?;
        if !Arc::ptr_eq(&updated, child) {
            changed = true;
        }
        new_children.push(updated);
    }
    if changed {
        Ok(datafusion::physical_plan::replace_children_if_necessary(
            plan.clone(),
            new_children,
        )?)
    } else {
        Ok(plan.clone())
    }
}

/// Internal cross-crate cost and working-set admission gate for scalar index execution.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ScalarIndexCostGate {
    pub for_count_only: bool,
    pub has_after_filter_limit: bool,
    pub atomic_subtree: bool,
    pub under_not: bool,
    pub scope_rows: u64,
    pub scope_fragments: u64,
    pub scope_deletion_runs: u64,
    pub uncovered_deletion_runs: u64,
    pub max_frag_deletion_runs: u64,
    pub estimated_scan_bytes: u64,
    pub working_set_cap_bytes: u64,
}

/// Outcome of pruning a [`ScalarIndexExpr`] against a [`ScalarIndexCostGate`].
#[doc(hidden)]
#[derive(Debug, Clone)]
pub enum ScalarIndexPruneOutcome {
    KeepAll,
    Pruned {
        expr: ScalarIndexExpr,
        downgraded_to_at_most: bool,
    },
    DropAll,
}

const MIN_CGROUP_WORKING_SET_CAP_BYTES: u64 = 8 << 20;
const MAX_CGROUP_WORKING_SET_CAP_BYTES: u64 = 64 << 20;
const MIN_DIVIDED_WORKING_SET_CAP_BYTES: u64 = 1 << 20;
// Sized to cover <= 4 standard BTree/Bitmap pages (including a single ~300 KiB MiniBlock
// Bitmap lookup page on small high-cardinality tables) so point lookups and tiny indexes are
// never wrongly declined while remaining strictly bounded by `working_set_cap_bytes` above.
const TINY_INDEX_MAX_PAYLOAD_BYTES: u64 = 512 * 1024;
const TINY_INDEX_MAX_PEAK_BYTES: u64 = 1536 * 1024;
const TINY_INDEX_MAX_PAGES: usize = 4;
const POSTING_MERGE_OVERHEAD_BYTES: u64 = 4096;
/// Maximum number of runs held per active window when `FilteredReadExec`
/// streams a positive `AllowList` via `physical_selection` /
/// `PhysicalReadWindows` (matching `physical_windows::WINDOW_ROWS`).
const STREAMING_ALLOW_LIST_WINDOW_RUNS: u64 = 64 * 1024;

pub(super) fn default_working_set_cap_bytes(concurrent_leaf_divisor: u32) -> u64 {
    let base_cap = match constrained_cgroup_limit_bytes(cgroup_memory_limit_bytes()) {
        Some(limit) => (limit / 8).clamp(
            MIN_CGROUP_WORKING_SET_CAP_BYTES,
            MAX_CGROUP_WORKING_SET_CAP_BYTES,
        ),
        None => MAX_CGROUP_WORKING_SET_CAP_BYTES,
    };
    (base_cap / u64::from(concurrent_leaf_divisor.max(1))).max(MIN_DIVIDED_WORKING_SET_CAP_BYTES)
}

fn fragment_deletion_runs(frag: &Fragment, with_deleted_rows: bool) -> u64 {
    if with_deleted_rows {
        return 1;
    }
    match &frag.deletion_file {
        None => 1,
        Some(df) => {
            let phys = frag.physical_rows.unwrap_or(0) as u64;
            let deleted = df
                .num_deleted_rows
                .map(|n| n as u64)
                .unwrap_or_else(|| phys.max(1));
            1u64.saturating_add(deleted)
        }
    }
}

fn estimate_data_type_width(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Null => 1,
        DataType::Boolean => 1,
        DataType::FixedSizeBinary(len) => (*len).max(1) as u64,
        DataType::FixedSizeList(field, len) => {
            let elem = estimate_data_type_width(field.data_type());
            (*len).max(1) as u64 * elem
        }
        DataType::Struct(fields) => fields
            .iter()
            .map(|f| estimate_data_type_width(f.data_type()))
            .fold(0u64, u64::saturating_add)
            .max(1),
        DataType::Dictionary(key_type, _) => key_type.primitive_width().unwrap_or(4) as u64,
        other => other.primitive_width().map(|w| w as u64).unwrap_or(32),
    }
}

fn estimate_projected_row_bytes(dataset: &Dataset, projected_columns: &[String]) -> u64 {
    let schema = dataset.schema();
    let mut seen = HashSet::with_capacity(projected_columns.len());
    let mut total = 0u64;
    for col in projected_columns {
        if !seen.insert(col.as_str()) {
            continue;
        }
        if col == ROW_ID || col == ROW_ADDR {
            if dataset.manifest.uses_stable_row_ids() {
                total = total.saturating_add(8);
            }
            continue;
        }
        if let Some(field) = schema.field(col) {
            total = total.saturating_add(estimate_data_type_width(&field.data_type()));
        } else {
            total = total.saturating_add(16);
        }
    }
    total.max(4)
}

impl ScalarIndexCostGate {
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn for_dataset(
        dataset: &Dataset,
        projected_columns: &[String],
        scope_fragments: Option<&RoaringBitmap>,
        covered_fragments: Option<&RoaringBitmap>,
        for_count_only: bool,
        has_after_filter_limit: bool,
        concurrent_leaf_divisor: u32,
        atomic_subtree: bool,
        under_not: bool,
    ) -> Self {
        let mut scope_rows = 0u64;
        let mut scope_frags = 0u64;
        let mut scope_deletion_runs = 0u64;
        let mut uncovered_deletion_runs = 0u64;
        let mut max_frag_deletion_runs = 0u64;

        for frag in dataset.fragments().iter() {
            let frag_id = frag.id as u32;
            if scope_fragments.is_some_and(|scope| !scope.contains(frag_id)) {
                continue;
            }
            scope_frags = scope_frags.saturating_add(1);
            let phys = frag.physical_rows.unwrap_or(0) as u64;
            let live = frag.num_rows().map(|n| n as u64).unwrap_or(phys);
            scope_rows = scope_rows.saturating_add(live);
            let del_runs = fragment_deletion_runs(frag, false);
            scope_deletion_runs = scope_deletion_runs.saturating_add(del_runs);
            max_frag_deletion_runs = max_frag_deletion_runs.max(del_runs);
            if covered_fragments.is_some_and(|cov| !cov.contains(frag_id)) {
                uncovered_deletion_runs = uncovered_deletion_runs.saturating_add(del_runs);
            }
        }

        let bytes_per_row = estimate_projected_row_bytes(dataset, projected_columns);
        let estimated_scan_bytes = scope_rows.saturating_mul(bytes_per_row);
        let working_set_cap_bytes = default_working_set_cap_bytes(concurrent_leaf_divisor);

        Self {
            for_count_only,
            has_after_filter_limit,
            atomic_subtree,
            under_not,
            scope_rows,
            scope_fragments: scope_frags,
            scope_deletion_runs,
            uncovered_deletion_runs,
            max_frag_deletion_runs,
            estimated_scan_bytes,
            working_set_cap_bytes,
        }
    }
}

/// Count disjoint contiguous runs in `bitmap`, exiting early once `runs > max_runs`.
fn bounded_bitmap_runs(bitmap: &RoaringBitmap, max_runs: u64) -> u64 {
    let len = bitmap.len();
    if len == 0 {
        return 0;
    }
    if let (Some(first), Some(last)) = (bitmap.min(), bitmap.max())
        && u64::from(last) - u64::from(first) + 1 == len
    {
        return 1;
    }
    let mut runs = 0u64;
    let mut iter = bitmap.iter();
    while iter.next_range().is_some() {
        runs += 1;
        if runs > max_runs {
            return runs;
        }
    }
    runs
}

/// Bound the disjoint range count produced by intersecting `bm` with a
/// fragment's live rows after subtracting `frag_del_runs - 1` deletion splits.
fn post_deletion_bitmap_runs(
    bm: &RoaringBitmap,
    phys: u64,
    frag_del_runs: u64,
    total_so_far: u64,
    cap_runs: u64,
) -> u64 {
    let bm_len = if phys > 0 {
        bm.len().min(phys)
    } else {
        bm.len()
    };
    if bm_len == 0 {
        return 0;
    }
    let del_splits = frag_del_runs.saturating_sub(1);
    if total_so_far.saturating_add(bm_len) <= cap_runs {
        bm_len
    } else {
        let remaining = cap_runs.saturating_sub(total_so_far);
        let min_del_split_runs = del_splits.saturating_add(1).min(bm_len);
        if min_del_split_runs > remaining {
            min_del_split_runs
        } else {
            let runs = bounded_bitmap_runs(bm, remaining.saturating_sub(del_splits));
            runs.saturating_add(del_splits).min(bm_len)
        }
    }
}

/// Defense-in-depth realized range-budget check over `(upper, applicable_fragments,
/// physical_row_addr_prefilter)` before `FilteredReadStream::plan_scan` opens any
/// deletion vector or expands any `Vec<Range<u64>>`.
#[allow(clippy::too_many_arguments)]
pub(super) fn realized_mask_exceeds_working_set_cap(
    scoped_fragments: &[Fragment],
    applicable_fragments: &RoaringBitmap,
    upper: &RowAddrMask,
    physical_row_addr_prefilter: Option<&RowAddrTreeMap>,
    only_indexed_fragments: bool,
    has_after_filter_limit: bool,
    with_deleted_rows: bool,
    working_set_cap_bytes: u64,
) -> bool {
    let range_bytes_per_run: u64 = if has_after_filter_limit { 80 } else { 64 };
    let cap_runs = working_set_cap_bytes / range_bytes_per_run;

    let mut uncovered_runs = 0u64;
    let mut covered_runs = 0u64;
    let mut max_frag_scratch_runs = 0u64;

    for frag in scoped_fragments {
        let frag_id = frag.id as u32;
        let prefilter_bitmap = match physical_row_addr_prefilter {
            None => None,
            Some(prefilter) => match prefilter.get(&frag_id) {
                None => continue,
                Some(RowAddrSelection::Full) => None,
                Some(RowAddrSelection::Partial(pbm)) if pbm.is_empty() => continue,
                Some(RowAddrSelection::Partial(pbm)) => Some(pbm),
            },
        };
        let phys = frag.physical_rows.unwrap_or(0) as u64;
        let frag_del_runs = fragment_deletion_runs(frag, with_deleted_rows);
        let total_so_far = uncovered_runs.saturating_add(covered_runs);

        if !applicable_fragments.contains(frag_id) {
            if only_indexed_fragments {
                continue;
            }
            if let Some(pbm) = prefilter_bitmap {
                let runs =
                    post_deletion_bitmap_runs(pbm, phys, frag_del_runs, total_so_far, cap_runs);
                uncovered_runs = uncovered_runs.saturating_add(runs);
            } else {
                uncovered_runs = uncovered_runs.saturating_add(frag_del_runs);
            }
        } else {
            match upper {
                RowAddrMask::AllowList(rows) => match rows.get(&frag_id) {
                    None => {}
                    Some(RowAddrSelection::Full) => {
                        if let Some(pbm) = prefilter_bitmap {
                            let runs = post_deletion_bitmap_runs(
                                pbm,
                                phys,
                                frag_del_runs,
                                total_so_far,
                                cap_runs,
                            );
                            covered_runs = covered_runs.saturating_add(runs);
                        } else {
                            covered_runs = covered_runs.saturating_add(frag_del_runs);
                            max_frag_scratch_runs = max_frag_scratch_runs.max(frag_del_runs);
                        }
                    }
                    Some(RowAddrSelection::Partial(bm)) if !bm.is_empty() => {
                        if let Some(pbm) = prefilter_bitmap {
                            let intersected = bm & pbm;
                            let runs = post_deletion_bitmap_runs(
                                &intersected,
                                phys,
                                frag_del_runs,
                                total_so_far,
                                cap_runs,
                            );
                            covered_runs = covered_runs.saturating_add(runs);
                        } else {
                            max_frag_scratch_runs = max_frag_scratch_runs.max(frag_del_runs);
                            let runs = post_deletion_bitmap_runs(
                                bm,
                                phys,
                                frag_del_runs,
                                total_so_far,
                                cap_runs,
                            );
                            covered_runs = covered_runs.saturating_add(runs);
                        }
                    }
                    Some(RowAddrSelection::Partial(_)) => {}
                },
                RowAddrMask::BlockList(blocked) => match blocked.get(&frag_id) {
                    Some(RowAddrSelection::Full) => {}
                    None => {
                        if let Some(pbm) = prefilter_bitmap {
                            let runs = post_deletion_bitmap_runs(
                                pbm,
                                phys,
                                frag_del_runs,
                                total_so_far,
                                cap_runs,
                            );
                            covered_runs = covered_runs.saturating_add(runs);
                        } else {
                            covered_runs = covered_runs.saturating_add(frag_del_runs);
                        }
                    }
                    Some(RowAddrSelection::Partial(bm)) => {
                        if let Some(pbm) = prefilter_bitmap {
                            let mut live_pbm = pbm.clone();
                            live_pbm -= bm;
                            let runs = post_deletion_bitmap_runs(
                                &live_pbm,
                                phys,
                                frag_del_runs,
                                total_so_far,
                                cap_runs,
                            );
                            covered_runs = covered_runs.saturating_add(runs);
                        } else {
                            let bm_len = bm.len();
                            let extra = if total_so_far
                                .saturating_add(frag_del_runs)
                                .saturating_add(bm_len)
                                <= cap_runs
                            {
                                bm_len
                            } else {
                                let remaining = cap_runs
                                    .saturating_sub(total_so_far.saturating_add(frag_del_runs));
                                bounded_bitmap_runs(bm, remaining)
                            };
                            let frag_runs = frag_del_runs.saturating_add(extra).min(phys.max(1));
                            covered_runs = covered_runs.saturating_add(frag_runs);
                        }
                    }
                },
            }
        }

        let base_bytes = uncovered_runs
            .saturating_add(covered_runs)
            .saturating_mul(range_bytes_per_run);
        if base_bytes > working_set_cap_bytes {
            return true;
        }
        if let Some(pbm) = prefilter_bitmap {
            // `FilteredReadStream::plan_scan` materializes `to_read` for `pbm`
            // (16 B per run) before intersecting with `upper`.
            let rem_scratch_runs = (working_set_cap_bytes - base_bytes) / 16;
            if pbm.len() > rem_scratch_runs {
                let pbm_runs =
                    post_deletion_bitmap_runs(pbm, phys, frag_del_runs, 0, rem_scratch_runs);
                max_frag_scratch_runs = max_frag_scratch_runs.max(pbm_runs);
            }
        }
        let scratch_bytes = max_frag_scratch_runs.saturating_mul(16);
        if base_bytes.saturating_add(scratch_bytes) > working_set_cap_bytes {
            return true;
        }
    }

    false
}

async fn estimate_loaded_index_search_cost(
    index: &Arc<dyn ScalarIndex>,
    query: &dyn AnyQuery,
    options: SearchOptions,
    fallback_segment_rows: u64,
) -> Result<Option<InternalScalarIndexCostEstimate>> {
    // Unwrap FragmentScopedScalarIndex while keeping all pre-restriction
    // estimates sized to the full physical segment (restriction happens post-search).
    let (inner, segment_rows) = match index.as_any().downcast_ref::<FragmentScopedScalarIndex>() {
        Some(scoped) => (&scoped.inner, scoped.segment_physical_rows),
        None => (index, fallback_segment_rows),
    };
    if let Some(logical) = inner.as_any().downcast_ref::<LogicalScalarIndex>() {
        return logical.estimate_search_cost(query, options).await;
    }
    let as_index = inner.clone().as_index();
    estimate_scalar_index_search_cost(as_index.as_ref(), query, options, segment_rows).await
}

struct NodeCostDecision {
    outcome: ScalarIndexPruneOutcome,
    peak_bytes: u64,
    effective_cost_bytes: u64,
    /// True only when this node produces a selective positive `AllowList` upper bound
    /// whose output-range expansion is already budgeted in `peak_bytes`. Negated
    /// (`Not` / `BlockList`), unestimated, and broad (`selectivity >= 0.5`) nodes
    /// MUST set this to `false` so enclosing positive `And` nodes never retain broad
    /// leaves without an actual selective positive output bound.
    bounds_positive_output: bool,
    /// When a positive `!needs_recheck` leaf was declined standalone, carries
    /// `(search_peak_bytes, index_effective_cost_bytes)` so an enclosing positive
    /// `And` that already admitted a selective positive conjunct (bounding output
    /// rows and paying `range_bytes` in `cum_peak`) can retain compact leaves that
    /// avoid costly per-fragment data-column rechecks within `working_set_cap_bytes`.
    declined_and_leaf: Option<(u64, u64)>,
}

struct AndCandidate {
    idx: usize,
    expr: ScalarIndexExpr,
    peak_bytes: u64,
    effective_cost_bytes: u64,
    downgraded: bool,
    bounds_positive_output: bool,
}

fn flatten_and<'a>(expr: &'a ScalarIndexExpr, out: &mut Vec<&'a ScalarIndexExpr>) {
    match expr {
        ScalarIndexExpr::And(lhs, rhs) => {
            flatten_and(lhs, out);
            flatten_and(rhs, out);
        }
        other => out.push(other),
    }
}

fn eval_leaf_cost(
    est: &InternalScalarIndexCostEstimate,
    gate: &ScalarIndexCostGate,
    track_nulls: bool,
    under_not: bool,
) -> Option<(u64, u64)> {
    let range_bytes_per_run: u64 = if gate.for_count_only {
        0
    } else if gate.has_after_filter_limit {
        80
    } else {
        64
    };
    let is_negated = under_not || gate.under_not;
    let range_bytes = if is_negated {
        let block_runs = gate
            .scope_deletion_runs
            .saturating_add(est.estimated_true_rows)
            .saturating_add(est.estimated_unknown_rows)
            .min(gate.scope_rows.max(gate.scope_fragments));
        block_runs.saturating_mul(range_bytes_per_run)
    } else {
        let raw_allow_runs = est
            .estimated_true_rows
            .saturating_add(if track_nulls {
                est.estimated_unknown_rows
            } else {
                0
            })
            .min(gate.scope_rows)
            .saturating_add(gate.uncovered_deletion_runs);
        let streams_allow_list = !gate.for_count_only && !gate.has_after_filter_limit;
        let allow_runs = if streams_allow_list {
            raw_allow_runs.min(STREAMING_ALLOW_LIST_WINDOW_RUNS)
        } else {
            raw_allow_runs
        };
        let scratch = if gate.for_count_only {
            0
        } else if streams_allow_list {
            gate.max_frag_deletion_runs
                .min(STREAMING_ALLOW_LIST_WINDOW_RUNS)
                .saturating_mul(16)
        } else {
            gate.max_frag_deletion_runs.saturating_mul(16)
        };
        allow_runs
            .saturating_mul(range_bytes_per_run)
            .saturating_add(scratch)
    };
    let peak_bytes = est.search_peak_bytes.saturating_add(range_bytes);

    // Zero-match bypass (with deletion-run guard for uncovered and negated cases).
    if est.read_pages == 0
        && est.index_payload_bytes == 0
        && est.search_peak_bytes == 0
        && est.estimated_true_rows == 0
        && est.estimated_unknown_rows == 0
    {
        let uncovered_runs = if !gate.for_count_only && !gate.has_after_filter_limit {
            gate.uncovered_deletion_runs
                .min(STREAMING_ALLOW_LIST_WINDOW_RUNS)
        } else {
            gate.uncovered_deletion_runs
        };
        let uncovered_ok =
            uncovered_runs.saturating_mul(range_bytes_per_run) <= gate.working_set_cap_bytes;
        let negated_ok = !is_negated
            || gate.scope_deletion_runs.saturating_mul(range_bytes_per_run)
                <= gate.working_set_cap_bytes;
        return if uncovered_ok && negated_ok {
            Some((peak_bytes, 0))
        } else {
            None
        };
    }

    // Hard working-set cap.
    if peak_bytes > gate.working_set_cap_bytes {
        return None;
    }

    let index_effective_cost_bytes = est.index_payload_bytes.saturating_mul(2).saturating_add(
        (est.postings_to_merge as u64).saturating_mul(POSTING_MERGE_OVERHEAD_BYTES),
    );

    // Tiny-index guard (point-lookup & unit-test safety, zero OOM risk; strictly
    // subordinate to `working_set_cap_bytes` checked above).
    if est.index_payload_bytes <= TINY_INDEX_MAX_PAYLOAD_BYTES
        && peak_bytes <= TINY_INDEX_MAX_PEAK_BYTES
        && est.read_pages <= TINY_INDEX_MAX_PAGES
    {
        return Some((peak_bytes, index_effective_cost_bytes));
    }

    // Byte-cost inequality.
    let effective_selectivity = if is_negated {
        1.0 - est.selectivity.clamp(0.0, 1.0)
    } else {
        est.selectivity.clamp(0.0, 1.0)
    };
    let scan_savings_bytes: u64 = if gate.for_count_only {
        gate.estimated_scan_bytes
    } else {
        ((1.0 - effective_selectivity) * gate.estimated_scan_bytes as f64) as u64
    };
    if index_effective_cost_bytes < scan_savings_bytes {
        Some((peak_bytes, index_effective_cost_bytes))
    } else {
        None
    }
}

fn prune_node<'a>(
    expr: &'a ScalarIndexExpr,
    loader: &'a dyn ScalarIndexLoader,
    gate: &'a ScalarIndexCostGate,
    metrics: &'a dyn MetricsCollector,
    track_nulls: bool,
    under_not: bool,
    must_be_exact: bool,
) -> BoxFuture<'a, Result<NodeCostDecision>> {
    async move {
        match expr {
            ScalarIndexExpr::Query(search) => {
                let index = loader
                    .load_index(&search.column, &search.index_name, metrics)
                    .await?;
                let options = SearchOptions::default().with_track_nulls(track_nulls);
                let Some(est) = estimate_loaded_index_search_cost(
                    &index,
                    search.query.as_ref(),
                    options,
                    gate.scope_rows,
                )
                .await?
                else {
                    return Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::KeepAll,
                        peak_bytes: 0,
                        effective_cost_bytes: 0,
                        bounds_positive_output: false,
                        declined_and_leaf: None,
                    });
                };
                match eval_leaf_cost(&est, gate, track_nulls, under_not) {
                    Some((peak_bytes, effective_cost_bytes)) => Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::KeepAll,
                        peak_bytes,
                        effective_cost_bytes,
                        bounds_positive_output: !(under_not || gate.under_not)
                            && est.selectivity < 0.5,
                        declined_and_leaf: None,
                    }),
                    None => {
                        let declined_and_leaf =
                            (!search.needs_recheck && !(under_not || gate.under_not)).then(|| {
                                let eff_cost =
                                    est.index_payload_bytes.saturating_mul(2).saturating_add(
                                        (est.postings_to_merge as u64)
                                            .saturating_mul(POSTING_MERGE_OVERHEAD_BYTES),
                                    );
                                (est.search_peak_bytes, eff_cost)
                            });
                        Ok(NodeCostDecision {
                            outcome: ScalarIndexPruneOutcome::DropAll,
                            peak_bytes: 0,
                            effective_cost_bytes: u64::MAX,
                            bounds_positive_output: false,
                            declined_and_leaf,
                        })
                    }
                }
            }
            ScalarIndexExpr::Not(inner) => {
                let decision = prune_node(inner, loader, gate, metrics, true, true, true).await?;
                match decision.outcome {
                    ScalarIndexPruneOutcome::KeepAll
                        if decision.peak_bytes <= gate.working_set_cap_bytes =>
                    {
                        // A `Not` node produces a `BlockList` complement, never a
                        // selective positive `AllowList` upper bound.
                        Ok(NodeCostDecision {
                            bounds_positive_output: false,
                            declined_and_leaf: None,
                            ..decision
                        })
                    }
                    _ => Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::DropAll,
                        peak_bytes: 0,
                        effective_cost_bytes: u64::MAX,
                        bounds_positive_output: false,
                        declined_and_leaf: None,
                    }),
                }
            }
            ScalarIndexExpr::Or(lhs, rhs) => {
                let (lhs_dec, rhs_dec) = futures::try_join!(
                    prune_node(lhs, loader, gate, metrics, track_nulls, under_not, true),
                    prune_node(rhs, loader, gate, metrics, track_nulls, under_not, true),
                )?;
                let combined_peak = lhs_dec.peak_bytes.saturating_add(rhs_dec.peak_bytes);
                if matches!(lhs_dec.outcome, ScalarIndexPruneOutcome::KeepAll)
                    && matches!(rhs_dec.outcome, ScalarIndexPruneOutcome::KeepAll)
                    && combined_peak <= gate.working_set_cap_bytes
                {
                    Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::KeepAll,
                        peak_bytes: combined_peak,
                        effective_cost_bytes: lhs_dec
                            .effective_cost_bytes
                            .saturating_add(rhs_dec.effective_cost_bytes),
                        bounds_positive_output: lhs_dec.bounds_positive_output
                            && rhs_dec.bounds_positive_output,
                        declined_and_leaf: None,
                    })
                } else {
                    Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::DropAll,
                        peak_bytes: 0,
                        effective_cost_bytes: u64::MAX,
                        bounds_positive_output: false,
                        declined_and_leaf: None,
                    })
                }
            }
            ScalarIndexExpr::And(_, _) => {
                let mut conjuncts = Vec::new();
                flatten_and(expr, &mut conjuncts);
                let atomic = gate.atomic_subtree || must_be_exact;
                let is_negated = under_not || gate.under_not;

                let evaluated = futures::future::try_join_all(conjuncts.iter().enumerate().map(
                    |(idx, &conj)| async move {
                        let dec =
                            prune_node(conj, loader, gate, metrics, track_nulls, under_not, atomic)
                                .await?;
                        Ok::<_, Error>((idx, conj, dec))
                    },
                ))
                .await?;
                if atomic
                    && evaluated.iter().any(|(_, _, dec)| {
                        !matches!(dec.outcome, ScalarIndexPruneOutcome::KeepAll)
                            && (is_negated || dec.declined_and_leaf.is_none())
                    })
                {
                    return Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::DropAll,
                        peak_bytes: 0,
                        effective_cost_bytes: u64::MAX,
                        bounds_positive_output: false,
                        declined_and_leaf: None,
                    });
                }

                let mut candidates: Vec<AndCandidate> = Vec::new();
                let mut recheck_candidates: Vec<(usize, &ScalarIndexExpr, u64, u64)> = Vec::new();
                let mut any_dropped = false;
                for (idx, conj, dec) in evaluated {
                    match dec.outcome {
                        ScalarIndexPruneOutcome::KeepAll => {
                            candidates.push(AndCandidate {
                                idx,
                                expr: conj.clone(),
                                peak_bytes: dec.peak_bytes,
                                effective_cost_bytes: dec.effective_cost_bytes,
                                downgraded: false,
                                bounds_positive_output: dec.bounds_positive_output,
                            });
                        }
                        ScalarIndexPruneOutcome::Pruned {
                            expr: pruned,
                            downgraded_to_at_most,
                        } => {
                            if downgraded_to_at_most {
                                any_dropped = true;
                            }
                            candidates.push(AndCandidate {
                                idx,
                                expr: pruned,
                                peak_bytes: dec.peak_bytes,
                                effective_cost_bytes: dec.effective_cost_bytes,
                                downgraded: downgraded_to_at_most,
                                bounds_positive_output: dec.bounds_positive_output,
                            });
                        }
                        ScalarIndexPruneOutcome::DropAll => {
                            if !is_negated
                                && let Some((search_peak, eff_cost)) = dec.declined_and_leaf
                            {
                                recheck_candidates.push((idx, conj, search_peak, eff_cost));
                            } else {
                                any_dropped = true;
                            }
                        }
                    }
                }

                candidates.sort_by_key(|c| (c.effective_cost_bytes, c.peak_bytes, c.idx));
                let mut admitted: Vec<AndCandidate> = Vec::new();
                let mut cum_peak = 0u64;
                let mut cum_cost = 0u64;
                for item in candidates {
                    if cum_peak.saturating_add(item.peak_bytes) <= gate.working_set_cap_bytes {
                        cum_peak = cum_peak.saturating_add(item.peak_bytes);
                        cum_cost = cum_cost.saturating_add(item.effective_cost_bytes);
                        admitted.push(item);
                    } else {
                        any_dropped = true;
                    }
                }

                // In a positive `And` that already admitted at least one selective
                // positive `AllowList` conjunct (whose range expansion is already
                // budgeted in `cum_peak` and upper-bounds the intersected output
                // rows — explicitly excluding `Not`/`BlockList` and unestimated
                // conjuncts), retain compact declined leaves (e.g. a small broad
                // Bitmap) whose incremental `search_peak_bytes` fits inside
                // `working_set_cap_bytes` and whose index read cost is cheaper than
                // rechecking the column from data files.
                if !is_negated && admitted.iter().any(|c| c.bounds_positive_output) {
                    let col_recheck_bytes = gate
                        .scope_rows
                        .saturating_mul(2)
                        .min(gate.estimated_scan_bytes);
                    recheck_candidates.sort_by_key(|(idx, _, search_peak, eff_cost)| {
                        (*eff_cost, *search_peak, *idx)
                    });
                    for (idx, conj, search_peak, eff_cost) in recheck_candidates {
                        if eff_cost < col_recheck_bytes
                            && cum_peak.saturating_add(search_peak) <= gate.working_set_cap_bytes
                        {
                            cum_peak = cum_peak.saturating_add(search_peak);
                            cum_cost = cum_cost.saturating_add(eff_cost);
                            admitted.push(AndCandidate {
                                idx,
                                expr: conj.clone(),
                                peak_bytes: search_peak,
                                effective_cost_bytes: eff_cost,
                                downgraded: false,
                                bounds_positive_output: false,
                            });
                        } else {
                            any_dropped = true;
                        }
                    }
                } else if !recheck_candidates.is_empty() {
                    any_dropped = true;
                }

                if admitted.is_empty() {
                    return Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::DropAll,
                        peak_bytes: 0,
                        effective_cost_bytes: u64::MAX,
                        bounds_positive_output: false,
                        declined_and_leaf: None,
                    });
                }
                let has_positive_bound =
                    !is_negated && admitted.iter().any(|c| c.bounds_positive_output);
                let all_kept_exact = !any_dropped
                    && admitted.len() == conjuncts.len()
                    && admitted.iter().all(|c| !c.downgraded);
                if atomic {
                    return if all_kept_exact {
                        Ok(NodeCostDecision {
                            outcome: ScalarIndexPruneOutcome::KeepAll,
                            peak_bytes: cum_peak,
                            effective_cost_bytes: cum_cost,
                            bounds_positive_output: has_positive_bound,
                            declined_and_leaf: None,
                        })
                    } else {
                        Ok(NodeCostDecision {
                            outcome: ScalarIndexPruneOutcome::DropAll,
                            peak_bytes: 0,
                            effective_cost_bytes: u64::MAX,
                            bounds_positive_output: false,
                            declined_and_leaf: None,
                        })
                    };
                }
                if all_kept_exact {
                    return Ok(NodeCostDecision {
                        outcome: ScalarIndexPruneOutcome::KeepAll,
                        peak_bytes: cum_peak,
                        effective_cost_bytes: cum_cost,
                        bounds_positive_output: has_positive_bound,
                        declined_and_leaf: None,
                    });
                }

                // Restore original conjunct order.
                admitted.sort_by_key(|c| c.idx);
                let mut iter = admitted.into_iter().map(|c| c.expr);
                let first = iter.next().expect("admitted is non-empty");
                let rebuilt = iter.fold(first, |acc, rhs| {
                    ScalarIndexExpr::And(Box::new(acc), Box::new(rhs))
                });
                Ok(NodeCostDecision {
                    outcome: ScalarIndexPruneOutcome::Pruned {
                        expr: rebuilt,
                        downgraded_to_at_most: true,
                    },
                    peak_bytes: cum_peak,
                    effective_cost_bytes: cum_cost,
                    bounds_positive_output: has_positive_bound,
                    declined_and_leaf: None,
                })
            }
        }
    }
    .boxed()
}

async fn prune_scalar_index_expr_by_cost_with_null_tracking(
    expr: &ScalarIndexExpr,
    loader: &dyn ScalarIndexLoader,
    gate: &ScalarIndexCostGate,
    metrics: &dyn MetricsCollector,
    track_nulls: bool,
) -> Result<ScalarIndexPruneOutcome> {
    let decision = prune_node(
        expr,
        loader,
        gate,
        metrics,
        track_nulls || gate.under_not,
        gate.under_not,
        gate.atomic_subtree,
    )
    .await?;
    Ok(decision.outcome)
}

/// Evaluate and prune a [`ScalarIndexExpr`] against a [`ScalarIndexCostGate`]
/// using zero-payload index metadata before reading bulk index pages/postings.
///
/// Cross-crate callers (such as nullable SQL 3VL scalar-index executors that
/// run `evaluate_nullable`) always track NULLs on every leaf, so this public
/// entry point enables null-tracking budgets by default; `ScalarIndexExec`
/// inside `lance` calls the private helper with `track_nulls = false` unless
/// executing under `Not`.
#[doc(hidden)]
pub async fn prune_scalar_index_expr_by_cost(
    expr: &ScalarIndexExpr,
    loader: &dyn ScalarIndexLoader,
    gate: &ScalarIndexCostGate,
    metrics: &dyn MetricsCollector,
) -> Result<ScalarIndexPruneOutcome> {
    prune_scalar_index_expr_by_cost_with_null_tracking(expr, loader, gate, metrics, true).await
}

/// An execution node that performs a scalar index search
///
/// This does not actually scan any data.  We only look through the index to determine
/// the rows that match the query.  The output of this node is a row-address mask
/// (serialized into a record batch), finalized to that domain internally before
/// serializing.
///
/// If the actual IDs are needed then use MaterializeIndexExec instead
#[derive(Debug)]
pub struct ScalarIndexExec {
    dataset: Arc<Dataset>,
    expr: ScalarIndexExpr,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    result_format: IndexExprResultWireFormat,
    fragment_scope: Option<Arc<RoaringBitmap>>,
    segment_uuids: Option<Arc<HashSet<uuid::Uuid>>>,
    /// Row-level index coverage over the scan scope, as
    /// `(indexed_rows, scan_rows)`. `None` when the planner did not supply
    /// coverage (e.g. an exec constructed directly in a test).
    row_coverage: Option<(u64, u64)>,
    /// Execution-scoped cache of already-opened scalar index segments shared
    /// with parent fragment pruning so cold scans avoid redundant segment reads.
    shared_opened_indices: Option<OpenedScalarIndexCache>,
    /// Optional cost/working-set admission gate.
    cost_gate: Option<ScalarIndexCostGate>,
}

impl DisplayAs for ScalarIndexExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "ScalarIndexQuery: query={}", self.expr)?;
                if let Some((indexed, total)) = self.row_coverage {
                    write!(f, ", indexed_rows={indexed}/{total}")?;
                }
                Ok(())
            }
            DisplayFormatType::TreeRender => {
                write!(f, "ScalarIndexQuery\nquery={}", self.expr)?;
                if let Some((indexed, total)) = self.row_coverage {
                    write!(f, "\nindexed_rows={indexed}/{total}")?;
                }
                Ok(())
            }
        }
    }
}

impl ScalarIndexExec {
    pub fn new(
        dataset: Arc<Dataset>,
        expr: ScalarIndexExpr,
        result_format: IndexExprResultWireFormat,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(result_format.schema().clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            dataset,
            expr: expr.optimize(),
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            result_format,
            fragment_scope: None,
            segment_uuids: None,
            row_coverage: None,
            shared_opened_indices: None,
            cost_gate: None,
        }
    }

    #[doc(hidden)]
    pub fn with_cost_gate(&self, gate: Option<ScalarIndexCostGate>) -> Self {
        Self {
            dataset: self.dataset.clone(),
            expr: self.expr.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
            result_format: self.result_format,
            fragment_scope: self.fragment_scope.clone(),
            segment_uuids: self.segment_uuids.clone(),
            row_coverage: self.row_coverage,
            shared_opened_indices: self.shared_opened_indices.clone(),
            cost_gate: gate,
        }
    }

    #[doc(hidden)]
    pub fn cost_gate(&self) -> Option<&ScalarIndexCostGate> {
        self.cost_gate.as_ref()
    }

    pub(crate) fn with_shared_opened_indices(&self, cache: OpenedScalarIndexCache) -> Self {
        Self {
            dataset: self.dataset.clone(),
            expr: self.expr.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
            result_format: self.result_format,
            fragment_scope: self.fragment_scope.clone(),
            segment_uuids: self.segment_uuids.clone(),
            row_coverage: self.row_coverage,
            shared_opened_indices: Some(cache),
            cost_gate: self.cost_gate.clone(),
        }
    }

    /// Restrict which physical scalar index segments are loaded.
    ///
    /// For expressions without negation, physical-address leaf hits are also
    /// bounded to `fragments`. Expressions with negation preserve hits from
    /// shared segments so block lists retain their exclusions. Native stable
    /// row IDs can also name rows in other fragments. The consumer applies the
    /// exact fragment scope, deletion mask, and any data-level recheck.
    /// Codecs can inspect this setting with [`Self::fragment_scope`].
    ///
    /// ```
    /// # use lance::io::exec::scalar_index::ScalarIndexExec;
    /// # fn scoped(exec: ScalarIndexExec) {
    /// let exec = exec.with_fragment_scope([1].into_iter().collect());
    /// assert!(exec.fragment_scope().unwrap().contains(1));
    /// # }
    /// ```
    pub fn with_fragment_scope(mut self, fragments: RoaringBitmap) -> Self {
        self.fragment_scope = Some(Arc::new(fragments));
        self
    }

    /// Report row-level index coverage in `explain_plan`.
    ///
    /// `indexed_rows` is the number of live rows in fragments the index can
    /// answer for; `scan_rows` is the number of live rows in the scan scope.
    /// Both come from manifest row counts at plan time, so no extra I/O is
    /// needed and no format change is involved.
    ///
    /// ```
    /// # use lance::io::exec::scalar_index::ScalarIndexExec;
    /// # fn covered(exec: ScalarIndexExec) {
    /// let exec = exec.with_row_coverage(64, 10064);
    /// assert_eq!(exec.row_coverage(), Some((64, 10064)));
    /// # }
    /// ```
    pub fn with_row_coverage(mut self, indexed_rows: u64, scan_rows: u64) -> Self {
        self.row_coverage = Some((indexed_rows, scan_rows));
        self
    }

    /// Restrict index loading to these physical scalar index segments.
    /// Codecs can inspect this setting with [`Self::segment_uuids`].
    ///
    /// ```
    /// # use std::{collections::HashSet, sync::Arc};
    /// # use lance::io::exec::scalar_index::ScalarIndexExec;
    /// # use uuid::Uuid;
    /// # fn selected(exec: ScalarIndexExec, uuid: Uuid) {
    /// let exec = exec.with_segment_uuids(Arc::new(HashSet::from([uuid])));
    /// assert!(exec.segment_uuids().unwrap().contains(&uuid));
    /// # }
    /// ```
    pub fn with_segment_uuids(mut self, segment_uuids: Arc<HashSet<uuid::Uuid>>) -> Self {
        self.segment_uuids = Some(segment_uuids);
        self
    }

    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// The parsed scalar-index expression this node will evaluate.
    pub fn expr(&self) -> &ScalarIndexExpr {
        &self.expr
    }

    /// Return the wire format used when serializing this exec's
    /// [`IndexExprResult`] output.
    pub fn result_format(&self) -> IndexExprResultWireFormat {
        self.result_format
    }

    /// Fragment scope used for index loading and reported coverage. `None`
    /// searches every selected segment. See [`Self::with_fragment_scope`] for
    /// how the scope affects leaf results.
    pub fn fragment_scope(&self) -> Option<&RoaringBitmap> {
        self.fragment_scope.as_deref()
    }

    /// Index coverage reported in `explain_plan`, as
    /// `(indexed_rows, scan_rows)`.
    pub fn row_coverage(&self) -> Option<(u64, u64)> {
        self.row_coverage
    }

    /// Explicit scalar segment selection to preserve across a codec round trip.
    /// `None` searches all committed segments whose coverage intersects the scope.
    /// See [`Self::with_segment_uuids`] for an example.
    pub fn segment_uuids(&self) -> Option<&Arc<HashSet<uuid::Uuid>>> {
        self.segment_uuids.as_ref()
    }

    pub(crate) fn unique_index_searches(index_expr: &ScalarIndexExpr) -> Vec<&ScalarIndexSearch> {
        let mut stack = vec![index_expr];
        let mut seen = HashSet::new();
        let mut indices = Vec::new();
        while let Some(node) = stack.pop() {
            match node {
                ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
                    // Push rhs first so lhs is visited first.
                    stack.push(rhs);
                    stack.push(lhs);
                }
                ScalarIndexExpr::Not(inner) => stack.push(inner),
                ScalarIndexExpr::Query(search_key) => {
                    let key = (search_key.column.as_str(), search_key.index_name.as_str());
                    if seen.insert(key) {
                        indices.push(search_key);
                    }
                }
            }
        }
        indices
    }

    #[cfg(test)]
    pub(crate) fn prefilter_mask_future(
        &self,
        context: &Arc<datafusion::execution::TaskContext>,
    ) -> BoxFuture<'static, Result<RowAddrMask>> {
        let fut = self.prefilter_mask_with_exactness_future(context);
        async move { fut.await.map(|(mask, _)| mask) }.boxed()
    }

    /// Evaluate the upper bound consumed by a selection-vector prefilter, in the
    /// row-address domain this node's results are in, also returning whether
    /// the resolved mask is an exact candidate set (not an upper-bound
    /// overestimate).
    ///
    /// This is only used when the physical prefilter input is this node itself.
    /// Wrapped or data-rechecked inputs must still execute their complete stream.
    pub(crate) fn prefilter_mask_with_exactness_future(
        &self,
        context: &Arc<datafusion::execution::TaskContext>,
    ) -> BoxFuture<'static, Result<(RowAddrMask, bool)>> {
        let expr = self.expr.clone();
        let dataset = self.dataset.clone();
        let plan_metrics = self.metrics.clone();
        let fragment_scope = self.fragment_scope.clone();
        let segment_uuids = self.segment_uuids.clone();
        let shared_opened_indices = self.shared_opened_indices.clone();
        let cost_gate = self.cost_gate.clone();
        let metrics =
            IndexMetrics::new(&plan_metrics, 0).with_read_budget(&dataset.session, context);
        async move {
            let _flush_io = FlushIoGuard(&metrics);
            let (effective_expr, downgraded, mask, domain, is_exact) = {
                let search_time = plan_metrics.new_time(SCALAR_INDEX_SEARCH_TIME_METRIC, 0);
                let _timer = search_time.timer();
                if fragment_scope
                    .as_deref()
                    .is_some_and(RoaringBitmap::is_empty)
                {
                    (
                        expr,
                        false,
                        RowAddrMask::allow_nothing(),
                        MaskDomain::RowAddress,
                        true,
                    )
                } else {
                    let Some((effective_expr, downgraded, eval_loader)) =
                        Self::admit_expr_with_cost_gate(
                            expr,
                            dataset.as_ref(),
                            fragment_scope.as_deref(),
                            segment_uuids.as_deref(),
                            shared_opened_indices.as_ref(),
                            cost_gate.as_ref(),
                            &metrics,
                        )
                        .await?
                    else {
                        let declined = RowAddrMask::all_rows();
                        record_bound(
                            &declined,
                            SCALAR_INDEX_MAX_ALLOWED_METRIC,
                            SCALAR_INDEX_MAX_BLOCKED_METRIC,
                            &plan_metrics,
                        );
                        return Ok((declined, false));
                    };
                    let (mask, domain, is_exact) = if let Some(loader) = eval_loader {
                        effective_expr
                            .evaluate_prefilter_with_exactness(&loader, &metrics)
                            .await?
                    } else {
                        effective_expr
                            .evaluate_prefilter_with_exactness(dataset.as_ref(), &metrics)
                            .await?
                    };
                    (effective_expr, downgraded, mask, domain, is_exact)
                }
            };
            // Match ScalarIndexExec's wire contract even if the leaf index uses
            // stable row IDs: the coverage bitmap is in physical fragments.
            let mask = if domain == MaskDomain::RowId {
                translate_mask_to_domain(dataset.as_ref(), &mask, MaskDomain::RowAddress).await?
            } else {
                mask
            };
            // This consumer only owns the candidate bound. Record that bound,
            // rather than inventing a lower-bound count or rebuilding it for metrics.
            record_bound(
                &mask,
                SCALAR_INDEX_MAX_ALLOWED_METRIC,
                SCALAR_INDEX_MAX_BLOCKED_METRIC,
                &plan_metrics,
            );
            let covered =
                Self::result_coverage(&effective_expr, dataset.as_ref(), fragment_scope.as_deref())
                    .await?;
            Ok((
                prefilter_upper_in_coverage(mask, &covered),
                is_exact && !downgraded,
            ))
        }
        .boxed()
    }

    pub async fn fragments_covered_by_index_query(
        index_expr: &ScalarIndexExpr,
        dataset: &Dataset,
    ) -> Result<RoaringBitmap> {
        let indices = Self::unique_index_searches(index_expr);
        let mut covered: Option<RoaringBitmap> = None;
        for search in indices {
            let (column, index_name) = (search.column.as_str(), search.index_name.as_str());
            let bitmap = scalar_index_fragment_bitmap(dataset, column, index_name)
                .await?
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Index not found even though it must have been found earlier: {}",
                        index_name
                    ))
                })?;
            covered = Some(match covered {
                None => bitmap,
                Some(acc) => acc & bitmap,
            });
        }
        covered
            .ok_or_else(|| Error::internal("ScalarIndexExpr must contain at least one Query leaf"))
    }

    async fn result_coverage(
        expr: &ScalarIndexExpr,
        dataset: &Dataset,
        fragment_scope: Option<&RoaringBitmap>,
    ) -> Result<RoaringBitmap> {
        let mut covered = Self::fragments_covered_by_index_query(expr, dataset).await?;
        if let Some(fragment_scope) = fragment_scope {
            covered &= fragment_scope;
        }
        Ok(covered)
    }

    /// Shared cost-gate admission and scoped-loader setup used by both
    /// `evaluate_prefilter` and `do_execute`. Returns `Ok(None)` when the cost
    /// gate declines the full expression (`DropAll`).
    async fn admit_expr_with_cost_gate<'a>(
        expr: ScalarIndexExpr,
        dataset: &'a Dataset,
        fragment_scope: Option<&'a RoaringBitmap>,
        segment_uuids: Option<&'a HashSet<uuid::Uuid>>,
        shared_opened_indices: Option<&'a OpenedScalarIndexCache>,
        cost_gate: Option<&ScalarIndexCostGate>,
        metrics: &IndexMetrics,
    ) -> Result<Option<(ScalarIndexExpr, bool, Option<ScopedScalarIndexLoader<'a>>)>> {
        let use_scoped =
            fragment_scope.is_some() || segment_uuids.is_some() || shared_opened_indices.is_some();
        let (effective_expr, downgraded) = if let Some(gate) = cost_gate {
            let outcome = if use_scoped {
                let loader = ScopedScalarIndexLoader::for_expr_with_cache(
                    &expr,
                    dataset,
                    fragment_scope,
                    segment_uuids,
                    shared_opened_indices,
                )
                .await?;
                prune_scalar_index_expr_by_cost_with_null_tracking(
                    &expr, &loader, gate, metrics, false,
                )
                .await?
            } else {
                prune_scalar_index_expr_by_cost_with_null_tracking(
                    &expr, dataset, gate, metrics, false,
                )
                .await?
            };
            match outcome {
                ScalarIndexPruneOutcome::KeepAll => (expr, false),
                ScalarIndexPruneOutcome::Pruned {
                    expr: pruned,
                    downgraded_to_at_most,
                } => (pruned, downgraded_to_at_most),
                ScalarIndexPruneOutcome::DropAll => return Ok(None),
            }
        } else {
            (expr, false)
        };
        let eval_loader = if use_scoped {
            Some(
                ScopedScalarIndexLoader::for_expr_with_cache(
                    &effective_expr,
                    dataset,
                    fragment_scope,
                    segment_uuids,
                    shared_opened_indices,
                )
                .await?,
            )
        } else {
            None
        };
        Ok(Some((effective_expr, downgraded, eval_loader)))
    }

    #[allow(clippy::too_many_arguments)]
    async fn do_execute(
        expr: ScalarIndexExpr,
        dataset: Arc<Dataset>,
        plan_metrics: ExecutionPlanMetricsSet,
        metrics: IndexMetrics,
        result_format: IndexExprResultWireFormat,
        fragment_scope: Option<Arc<RoaringBitmap>>,
        segment_uuids: Option<Arc<HashSet<uuid::Uuid>>>,
        shared_opened_indices: Option<OpenedScalarIndexCache>,
        cost_gate: Option<ScalarIndexCostGate>,
    ) -> Result<RecordBatch> {
        let _flush_io = FlushIoGuard(&metrics);
        let (effective_expr, query_result) = {
            let search_time = plan_metrics.new_time(SCALAR_INDEX_SEARCH_TIME_METRIC, 0);
            let _timer = search_time.timer();
            if fragment_scope
                .as_deref()
                .is_some_and(RoaringBitmap::is_empty)
            {
                (expr, IndexExprResult::exact(RowAddrMask::allow_nothing()))
            } else {
                let Some((effective_expr, downgraded, eval_loader)) =
                    Self::admit_expr_with_cost_gate(
                        expr,
                        dataset.as_ref(),
                        fragment_scope.as_deref(),
                        segment_uuids.as_deref(),
                        shared_opened_indices.as_ref(),
                        cost_gate.as_ref(),
                        &metrics,
                    )
                    .await?
                else {
                    let declined = IndexExprResult::at_most(RowAddrMask::all_rows());
                    Self::record_match_bounds(&declined, &plan_metrics);
                    let empty_coverage = RoaringBitmap::new();
                    let ser_time = plan_metrics.new_time(SCALAR_INDEX_SER_TIME_METRIC, 0);
                    let _timer = ser_time.timer();
                    return declined.serialize(&empty_coverage, result_format);
                };
                let mut query_result = if let Some(loader) = eval_loader {
                    effective_expr.evaluate(&loader, &metrics).await?
                } else {
                    effective_expr.evaluate(dataset.as_ref(), &metrics).await?
                };
                if downgraded {
                    let domain = query_result.domain;
                    query_result = IndexExprResult::at_most(query_result.upper).with_domain(domain);
                }
                (effective_expr, query_result)
            }
        };
        // Finalize once at the plan boundary so address-only subtrees
        // never need a row ID lookup.
        let query_result = finalize_to_row_addrs(dataset.as_ref(), query_result).await?;
        Self::record_match_bounds(&query_result, &plan_metrics);
        let fragments_covered_by_result =
            Self::result_coverage(&effective_expr, dataset.as_ref(), fragment_scope.as_deref())
                .await?;
        {
            let ser_time = plan_metrics.new_time(SCALAR_INDEX_SER_TIME_METRIC, 0);
            let _timer = ser_time.timer();
            query_result.serialize(&fragments_covered_by_result, result_format)
        }
    }

    /// Record how many rows each bound of the index result covers
    ///
    /// The node serializes the result into a two-row batch regardless of how
    /// selective the query was, so `output_rows` is always 2.  These metrics
    /// describe the two bounds instead: `min_*` sizes the lower bound (rows
    /// guaranteed to match) and `max_*` the upper bound (rows that may match).
    ///
    /// Each bound is a mask that either allows or blocks the rows it names, and
    /// the metric is suffixed to match, so exactly two of the four are
    /// reported.  A block list is not converted into a number of matching rows
    /// because that needs the count of rows the scan will actually consider,
    /// which is more than this node can know; deletions are only one of the
    /// things that take rows out of a scan.
    fn record_match_bounds(result: &IndexExprResult, plan_metrics: &ExecutionPlanMetricsSet) {
        record_bound(
            &result.lower,
            SCALAR_INDEX_MIN_ALLOWED_METRIC,
            SCALAR_INDEX_MIN_BLOCKED_METRIC,
            plan_metrics,
        );
        record_bound(
            &result.upper,
            SCALAR_INDEX_MAX_ALLOWED_METRIC,
            SCALAR_INDEX_MAX_BLOCKED_METRIC,
            plan_metrics,
        );
    }
}

impl ExecutionPlan for ScalarIndexExec {
    fn name(&self) -> &str {
        "ScalarIndexExec"
    }

    fn schema(&self) -> SchemaRef {
        self.result_format.schema().clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            Err(datafusion::error::DataFusionError::Internal(
                "ScalarIndexExec does not have children".to_string(),
            ))
        } else {
            Ok(self)
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        let batch_fut = Self::do_execute(
            self.expr.clone(),
            self.dataset.clone(),
            self.metrics.clone(),
            IndexMetrics::new(&self.metrics, 0).with_read_budget(&self.dataset.session, &context),
            self.result_format,
            self.fragment_scope.clone(),
            self.segment_uuids.clone(),
            self.shared_opened_indices.clone(),
            self.cost_gate.clone(),
        );
        let stream = futures::stream::iter(vec![batch_fut])
            .then(|batch_fut| batch_fut.map_err(|err| err.into()))
            .boxed()
            as BoxStream<'static, datafusion::common::Result<RecordBatch>>;
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            self.result_format.schema().clone(),
            stream,
            partition,
            &self.metrics,
        )))
    }

    fn partition_statistics(
        &self,
        _partition: Option<usize>,
    ) -> datafusion::error::Result<Arc<datafusion::physical_plan::Statistics>> {
        Ok(Arc::new(datafusion::physical_plan::Statistics {
            num_rows: datafusion::common::stats::Precision::Exact(2),
            ..datafusion::physical_plan::Statistics::new_unknown(self.result_format.schema())
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

/// Record the size of one bound under the metric matching how it selects rows
///
/// A mask that selects whole fragments does not know how many rows it names, in
/// which case nothing is recorded rather than a guess.
fn record_bound(
    mask: &RowAddrMask,
    allowed_metric: &'static str,
    blocked_metric: &'static str,
    plan_metrics: &ExecutionPlanMetricsSet,
) {
    let (metric, rows) = match mask {
        RowAddrMask::AllowList(allowed) => (allowed_metric, allowed.len()),
        RowAddrMask::BlockList(blocked) => (blocked_metric, blocked.len()),
    };
    if let Some(rows) = rows {
        plan_metrics.new_count(metric, 0).add(rows as usize);
    }
}

pub static INDEX_LOOKUP_SCHEMA: LazyLock<SchemaRef> =
    LazyLock::new(|| Arc::new(Schema::new(vec![ROW_ID_FIELD.clone()])));

static INDEX_LOOKUP_ROW_ADDR_SCHEMA: LazyLock<SchemaRef> =
    LazyLock::new(|| Arc::new(Schema::new(vec![ROW_ADDR_FIELD.clone()])));

/// A single scalar-index lookup used by [`MapIndexExec`].
///
/// `column` identifies a column whose values will be probed against the
/// index named `index_name`. Multiple lookups are intersected with logical
/// AND semantics inside `MapIndexExec`.
#[derive(Debug, Clone)]
pub struct IndexLookup {
    pub column: String,
    pub index_name: String,
}

const MAP_INDEX_CANDIDATES_MEMORY_CONSUMER: &str = "MapIndexExecCandidates";

/// Per-address allowance for cooperative pool accounting of the retained map.
/// This conservatively bounds its approximate [`DeepSizeOf`] growth, but is not
/// an allocator-level peak-memory bound. The reservation is shrunk to the
/// measured retained-map size after each input batch.
const ROW_ADDR_INSERT_RESERVATION_BYTES: usize = 256;

#[derive(Debug)]
pub(super) struct DistinctRowAddrs {
    emitted: RowAddrTreeMap,
    reservation: MemoryReservation,
}

impl DistinctRowAddrs {
    pub(super) fn new(reservation: MemoryReservation) -> Self {
        Self {
            emitted: RowAddrTreeMap::new(),
            reservation,
        }
    }

    pub(super) fn retain_unseen(
        &mut self,
        row_addrs: &UInt64Array,
    ) -> datafusion::error::Result<UInt64Array> {
        let initial_reservation_size = self.reservation.size();
        // The first batch also has to account for the empty map's inline size,
        // which is not part of the initially empty reservation.
        let retained_size = initial_reservation_size.max(std::mem::size_of::<RowAddrTreeMap>());
        let unaccounted_candidates = row_addrs
            .values()
            .iter()
            .filter(|row_addr| !self.emitted.contains(**row_addr))
            .count();
        let provisional_size = unaccounted_candidates
            .checked_mul(ROW_ADDR_INSERT_RESERVATION_BYTES)
            .and_then(|additional| retained_size.checked_add(additional))
            .ok_or_else(|| {
                datafusion::error::DataFusionError::ResourcesExhausted(format!(
                    "Candidate memory reservation overflowed for {MAP_INDEX_CANDIDATES_MEMORY_CONSUMER}"
                ))
            })?;
        self.reservation.try_resize(provisional_size)?;

        // Allocate output storage only after the complete retained-state
        // reservation succeeds.
        let mut unseen = Vec::with_capacity(unaccounted_candidates);
        for row_addr in row_addrs.values() {
            if self.emitted.insert(*row_addr) {
                unseen.push(*row_addr);
            }
        }

        let measured_size = self.emitted.deep_size_of();
        if measured_size > provisional_size {
            self.rollback_batch(&unseen, initial_reservation_size);
            return Err(datafusion::error::DataFusionError::ResourcesExhausted(
                format!(
                    "MapIndexExecCandidates batch exceeded its {ROW_ADDR_INSERT_RESERVATION_BYTES}-byte per-candidate reservation"
                ),
            ));
        }
        self.reservation.resize(measured_size);
        Ok(UInt64Array::from(unseen))
    }

    fn rollback_batch(&mut self, unseen: &[u64], reservation_size: usize) {
        for row_addr in unseen {
            let is_removed = self.emitted.remove(*row_addr);
            debug_assert!(
                is_removed,
                "a newly inserted MapIndexExec candidate must be removable"
            );
        }
        self.reservation.resize(reservation_size);
    }
}

impl IndexLookup {
    pub fn new(column: impl Into<String>, index_name: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            index_name: index_name.into(),
        }
    }
}

type FragmentFilterEntry = (u64, Option<Arc<DeletionVector>>);

#[derive(Debug)]
struct AddressFilterState {
    dataset: Arc<Dataset>,
    fragment_bitmap: RoaringBitmap,
    /// Live manifest fragments keyed by fragment_id (last descriptor wins).
    live_fragments: HashMap<u32, Fragment>,
    /// Lazily loaded `(trusted_physical_rows, deletion_vector)` per touched
    /// fragment, reused across batches within one `MapIndexExec` stream.
    fragment_cache: tokio::sync::Mutex<HashMap<u32, FragmentFilterEntry>>,
    overlay_block: Option<RowAddrMask>,
}

impl AddressFilterState {
    async fn new(
        dataset: Arc<Dataset>,
        fragment_bitmap: RoaringBitmap,
        overlay_block: Option<RowAddrMask>,
    ) -> Result<Self> {
        let live_fragments = dataset
            .load_all_fragments()
            .await?
            .iter()
            .map(|frag| (frag.id as u32, frag.clone()))
            .collect();
        Ok(Self {
            dataset,
            fragment_bitmap,
            live_fragments,
            fragment_cache: tokio::sync::Mutex::new(HashMap::new()),
            overlay_block,
        })
    }

    async fn load_fragments(
        &self,
        fragment_ids: &[u32],
    ) -> Result<HashMap<u32, FragmentFilterEntry>> {
        let mut resolved = HashMap::with_capacity(fragment_ids.len());
        let mut missing = Vec::new();
        {
            let cache = self.fragment_cache.lock().await;
            for &frag_id in fragment_ids {
                if let Some(entry) = cache.get(&frag_id) {
                    resolved.insert(frag_id, entry.clone());
                } else if self.live_fragments.contains_key(&frag_id) {
                    missing.push(frag_id);
                }
            }
        }
        if missing.is_empty() {
            return Ok(resolved);
        }
        let has_writer_version = self.dataset.manifest.writer_version.is_some();
        let io_parallelism = self.dataset.table_state.storage.io_parallelism();
        let loaded: Vec<(u32, u64, Option<Arc<DeletionVector>>)> = futures::stream::iter(missing)
            .map(|frag_id| {
                let dataset = self.dataset.clone();
                let frag = self.live_fragments[&frag_id].clone();
                async move {
                    let file_fragment = FileFragment::new(dataset, frag.clone());
                    let physical_rows = match (has_writer_version, frag.physical_rows) {
                        (true, Some(n)) => n as u64,
                        _ => file_fragment.physical_rows().await? as u64,
                    };
                    let deletion_vector = if frag.deletion_file.is_some() {
                        file_fragment.get_deletion_vector().await?
                    } else {
                        None
                    };
                    Ok::<_, Error>((frag_id, physical_rows, deletion_vector))
                }
            })
            .buffer_unordered(io_parallelism)
            .try_collect()
            .await?;

        let mut cache = self.fragment_cache.lock().await;
        for (frag_id, physical_rows, deletion_vector) in loaded {
            let entry = (physical_rows, deletion_vector);
            cache.insert(frag_id, entry.clone());
            resolved.insert(frag_id, entry);
        }
        Ok(resolved)
    }

    fn subtract_deletion_vector(offsets: &mut RoaringBitmap, dv: &DeletionVector) {
        match dv {
            DeletionVector::NoDeletions => {}
            DeletionVector::Bitmap(bm) => {
                *offsets -= bm;
            }
            DeletionVector::Set(set) => {
                if (offsets.len() as usize) <= set.len() {
                    let to_remove: Vec<u32> =
                        offsets.iter().filter(|off| set.contains(off)).collect();
                    for off in to_remove {
                        offsets.remove(off);
                    }
                } else {
                    for &off in set {
                        offsets.remove(off);
                    }
                }
            }
        }
    }

    fn validate_offsets_in_bounds(
        frag_id: u32,
        offsets: &RoaringBitmap,
        physical_rows: u64,
    ) -> Result<()> {
        if let Some(max_off) = offsets.max()
            && u64::from(max_off) >= physical_rows
        {
            let first_oob = u32::try_from(physical_rows)
                .ok()
                .and_then(|start| offsets.range(start..).next())
                .unwrap_or(max_off);
            return Err(Error::internal(format!(
                "fragment_id={frag_id} index hit physical_offset={first_oob} \
                 exceeds physical_rows={physical_rows}"
            )));
        }
        Ok(())
    }

    fn apply_overlay_to_fragment(&self, frag_id: u32, offsets: &mut RoaringBitmap) {
        let Some(overlay) = self.overlay_block.as_ref() else {
            return;
        };
        match overlay {
            RowAddrMask::BlockList(blocked) => match blocked.get(&frag_id) {
                Some(RowAddrSelection::Full) => offsets.clear(),
                Some(RowAddrSelection::Partial(bm)) => *offsets -= bm,
                None => {}
            },
            RowAddrMask::AllowList(allowed) => match allowed.get(&frag_id) {
                Some(RowAddrSelection::Full) => {}
                Some(RowAddrSelection::Partial(bm)) => *offsets &= bm,
                None => offsets.clear(),
            },
        }
    }

    async fn filter_mask(&self, mask: RowAddrMask) -> Result<RowAddrTreeMap> {
        let can_fast_path = match &mask {
            RowAddrMask::AllowList(rows) => !rows.iter().any(|(frag_id, sel)| {
                self.fragment_bitmap.contains(*frag_id)
                    && self.live_fragments.contains_key(frag_id)
                    && matches!(sel, RowAddrSelection::Full)
            }),
            RowAddrMask::BlockList(_) => false,
        };

        if can_fast_path {
            let RowAddrMask::AllowList(mut rows) = mask else {
                unreachable!("fast path checked AllowList above")
            };
            let kept: Vec<u32> = rows
                .iter()
                .map(|(&frag_id, _)| frag_id)
                .filter(|frag_id| {
                    self.fragment_bitmap.contains(*frag_id)
                        && self.live_fragments.contains_key(frag_id)
                })
                .collect();
            rows.retain_fragments(kept);
            if let Some(overlay) = self.overlay_block.as_ref() {
                rows.mask(overlay);
            }
            let touched: Vec<u32> = rows.iter().map(|(&frag_id, _)| frag_id).collect();
            if touched.is_empty() {
                return Ok(RowAddrTreeMap::new());
            }
            let states = self.load_fragments(&touched).await?;
            let mut filtered = RowAddrTreeMap::new();
            for (&frag_id, sel) in rows.iter() {
                let Some((physical_rows, dv)) = states.get(&frag_id) else {
                    continue;
                };
                let RowAddrSelection::Partial(offsets) = sel else {
                    unreachable!("fast path verified no Full entries remain")
                };
                let mut surviving = offsets.clone();
                if let Some(dv) = dv.as_deref() {
                    Self::subtract_deletion_vector(&mut surviving, dv);
                }
                Self::validate_offsets_in_bounds(frag_id, &surviving, *physical_rows)?;
                if !surviving.is_empty() {
                    filtered.insert_bitmap(frag_id, surviving);
                }
            }
            return Ok(filtered);
        }

        // Self-contained fallback for `BlockList` or `AllowList` with `Full`
        // entries: expand over covered live fragments using trusted physical
        // row bounds so the output is always a finite enumerable `AllowList`.
        let covered_live: Vec<u32> = self
            .fragment_bitmap
            .iter()
            .filter(|frag_id| self.live_fragments.contains_key(frag_id))
            .collect();
        if covered_live.is_empty() {
            return Ok(RowAddrTreeMap::new());
        }
        let states = self.load_fragments(&covered_live).await?;
        let mut filtered = RowAddrTreeMap::new();
        for frag_id in covered_live {
            let Some((physical_rows, dv)) = states.get(&frag_id) else {
                continue;
            };
            let physical_end = u32::try_from(*physical_rows).map_err(|_| {
                Error::internal(format!(
                    "fragment_id={frag_id} physical_rows={physical_rows} exceeds u32::MAX"
                ))
            })?;
            let mut offsets = match &mask {
                RowAddrMask::AllowList(allow) => match allow.get(&frag_id) {
                    None => continue,
                    Some(RowAddrSelection::Full) => {
                        let mut bm = RoaringBitmap::new();
                        bm.insert_range(0..physical_end);
                        bm
                    }
                    Some(RowAddrSelection::Partial(p)) => p.clone(),
                },
                RowAddrMask::BlockList(block) => match block.get(&frag_id) {
                    Some(RowAddrSelection::Full) => continue,
                    None => {
                        let mut bm = RoaringBitmap::new();
                        bm.insert_range(0..physical_end);
                        bm
                    }
                    Some(RowAddrSelection::Partial(b)) => {
                        let mut bm = RoaringBitmap::new();
                        bm.insert_range(0..physical_end);
                        bm -= b;
                        bm
                    }
                },
            };
            self.apply_overlay_to_fragment(frag_id, &mut offsets);
            if let Some(dv) = dv.as_deref() {
                Self::subtract_deletion_vector(&mut offsets, dv);
            }
            if matches!(&mask, RowAddrMask::AllowList(allow) if matches!(allow.get(&frag_id), Some(RowAddrSelection::Partial(_))))
            {
                Self::validate_offsets_in_bounds(frag_id, &offsets, *physical_rows)?;
            }
            if !offsets.is_empty() {
                filtered.insert_bitmap(frag_id, offsets);
            }
        }
        Ok(filtered)
    }
}

#[derive(Clone)]
enum MapIndexFilterState {
    RowId {
        deletion_mask: Option<Arc<RowAddrMask>>,
        overlay_block: Option<RowAddrMask>,
    },
    RowAddress(Arc<AddressFilterState>),
}

/// An execution node that translates index values into row addresses
///
/// This can be combined with TakeExec to perform an "indexed take".
///
/// Multiple `(column, index_name)` lookups can be supplied: the operator
/// expects one input column per lookup (in matching order) and emits the
/// row addresses that could match on every column. The result is an upper
/// bound, not an exact set — the probes are evaluated one key at a time,
/// most-selective first, and stop as soon as the candidate set is no larger
/// than the input batch, so a caller must still filter on the full key.
/// This lets a composite-key join trim the candidate row set before the
/// downstream take without paying for a probe that prunes nothing. A row
/// address reached by more than one input batch is emitted only once.
#[derive(Debug)]
pub struct MapIndexExec {
    dataset: Arc<Dataset>,
    lookups: Vec<IndexLookup>,
    input: Arc<dyn ExecutionPlan>,
    output_domain: MaskDomain,
    overlay_block: Option<RowAddrMask>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    probe_concurrency: usize,
}

impl DisplayAs for MapIndexExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "IndexedLookup")?;
                if self.lookups.len() > 1 {
                    let cols = self
                        .lookups
                        .iter()
                        .map(|l| l.column.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    write!(f, " [{cols}]")?;
                }
                Ok(())
            }
        }
    }
}

impl MapIndexExec {
    /// Convenience constructor for the common single-column case.
    pub fn new(
        dataset: Arc<Dataset>,
        column_name: String,
        index_name: String,
        input: Arc<dyn ExecutionPlan>,
    ) -> Self {
        Self::new_multi(
            dataset,
            vec![IndexLookup::new(column_name, index_name)],
            input,
        )
    }

    fn output_schema(domain: MaskDomain) -> SchemaRef {
        match domain {
            MaskDomain::RowId => INDEX_LOOKUP_SCHEMA.clone(),
            MaskDomain::RowAddress => INDEX_LOOKUP_ROW_ADDR_SCHEMA.clone(),
        }
    }

    /// Build a `MapIndexExec` that probes one or more scalar indices and emits
    /// an upper bound on the row addresses matching every one of them (see the
    /// type docs). `lookups` must be non-empty and `input` must produce one
    /// column per lookup, in the same order.
    pub fn new_multi(
        dataset: Arc<Dataset>,
        lookups: Vec<IndexLookup>,
        input: Arc<dyn ExecutionPlan>,
    ) -> Self {
        debug_assert!(
            !lookups.is_empty(),
            "MapIndexExec requires at least one index lookup"
        );
        let output_domain = MaskDomain::RowId;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Self::output_schema(output_domain)),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            dataset,
            lookups,
            input,
            output_domain,
            overlay_block: None,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            probe_concurrency: limit_compute_concurrency(get_num_compute_intensive_cpus()).min(8),
        }
    }

    /// Override probe concurrency for same-process performance comparisons.
    #[cfg(any(test, feature = "update-join-bench"))]
    pub fn with_probe_concurrency(mut self, concurrency: usize) -> Result<Self> {
        if concurrency == 0 {
            return Err(Error::invalid_input(
                "probe_concurrency must be greater than zero",
            ));
        }
        self.probe_concurrency = concurrency;
        Ok(self)
    }

    /// Emit physical `_rowaddr` values directly instead of translating to
    /// `_rowid`, avoiding row-id round trips when feeding `FilteredReadExec`.
    pub(crate) fn with_row_addr_output(mut self) -> Self {
        self.output_domain = MaskDomain::RowAddress;
        self.properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Self::output_schema(self.output_domain)),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        self
    }

    /// Block overlay-stale rows in this node's output domain.
    pub(crate) fn with_overlay_block(mut self, block: RowAddrMask) -> Self {
        self.overlay_block = Some(block);
        self
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_stream(
        input: datafusion::physical_plan::SendableRecordBatchStream,
        partition: usize,
        dataset: Arc<Dataset>,
        lookups: Vec<IndexLookup>,
        output_domain: MaskDomain,
        overlay_block: Option<RowAddrMask>,
        index_metrics: Arc<IndexMetrics>,
        metrics_set: ExecutionPlanMetricsSet,
        candidate_reservation: MemoryReservation,
        probe_reservation: Arc<MemoryReservation>,
        result_reservation: Arc<tokio::sync::Mutex<MemoryReservation>>,
        extra_result_bytes: usize,
        probe_concurrency: usize,
        input_budget_bytes: usize,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        // A row can be found by the composite probe only if it lives in a
        // fragment covered by *every* index in `lookups`; restrict the
        // deletion mask to that intersection so we only filter deletes we
        // could actually see.
        //
        // This loop must keep covering every lookup even though `map_batch`
        // may skip some probes. A skipped probe leaves candidates from
        // fragments that its index does not cover, and the restricted mask is
        // the only thing that then blocks them. Those fragments are read
        // separately by the unindexed-fragment scan in
        // `create_indexed_scan_joined_stream`, so letting candidates through
        // would feed the same target row into the join twice, which the
        // default `SourceDedupeBehavior::Fail` reports as an error.
        let mut fragment_bitmap: Option<RoaringBitmap> = None;
        for lookup in &lookups {
            let bm = scalar_index_fragment_bitmap(&dataset, &lookup.column, &lookup.index_name)
                .await?
                .ok_or_else(|| {
                    datafusion::error::DataFusionError::Internal(format!(
                        "IndexedLookupExec: index '{}' on column '{}' disappeared after planning",
                        lookup.index_name, lookup.column,
                    ))
                })?;
            fragment_bitmap = Some(match fragment_bitmap {
                None => bm,
                Some(acc) => acc & bm,
            });
        }
        let fragment_bitmap = fragment_bitmap.expect("MapIndexExec built with no lookups");
        let output_schema = Self::output_schema(output_domain);
        let filter_state = match output_domain {
            MaskDomain::RowId => {
                let deletion_mask_fut = DatasetPreFilter::create_restricted_deletion_mask(
                    dataset.clone(),
                    fragment_bitmap,
                    /*address_domain=*/ false,
                );
                let deletion_mask = if let Some(fut) = deletion_mask_fut {
                    Some(fut.await?)
                } else {
                    None
                };
                MapIndexFilterState::RowId {
                    deletion_mask,
                    overlay_block,
                }
            }
            MaskDomain::RowAddress => MapIndexFilterState::RowAddress(Arc::new(
                AddressFilterState::new(dataset.clone(), fragment_bitmap, overlay_block).await?,
            )),
        };

        let baseline = BaselineMetrics::new(&metrics_set, partition);
        let elapsed_compute = baseline.elapsed_compute().clone();
        let map_output_schema = output_schema.clone();
        let flush_guard = OwnedFlushIoGuard(index_metrics.clone());
        let pending = futures::stream::FuturesOrdered::<
            BoxFuture<'static, datafusion::error::Result<(RecordBatch, usize)>>,
        >::new();
        let stream = futures::stream::try_unfold(
            (input, pending, None, false, 0usize),
            move |(mut input, mut pending, mut deferred, mut exhausted, mut retained_bytes)| {
                let lookups = lookups.clone();
                let dataset = dataset.clone();
                let filter_state = filter_state.clone();
                let output_schema = map_output_schema.clone();
                let metrics = index_metrics.clone();
                let elapsed_compute = elapsed_compute.clone();
                let probe_reservation = Arc::clone(&probe_reservation);
                let result_reservation = Arc::clone(&result_reservation);
                async move {
                    let mut concurrency = probe_concurrency;
                    if pending.is_empty() && !exhausted {
                        // A previous window released its unused result slots before
                        // deduplication. Reacquire them only if the pool still permits
                        // another parallel window; otherwise run the next probe alone.
                        let reservation = result_reservation.lock().await;
                        if reservation
                            .try_resize(extra_result_bytes.saturating_mul(concurrency - 1))
                            .is_err()
                        {
                            reservation.free();
                            concurrency = 1;
                        }
                    }
                    let mut has_unbudgeted_probe = false;
                    let result = loop {
                        while pending.len() < concurrency && !exhausted && !has_unbudgeted_probe {
                            let batch = if let Some(batch) = deferred.take() {
                                batch
                            } else {
                                // A delayed upstream batch must not prevent already
                                // queued probes from making progress.
                                let next = if pending.is_empty() {
                                    input.next().await
                                } else if let Some(next) = input.next().now_or_never() {
                                    next
                                } else {
                                    break;
                                };
                                if let Some(batch) = next {
                                    match batch {
                                        Ok(batch) => batch,
                                        Err(error) => {
                                            // Preserve the input position of an error behind
                                            // all probes that were admitted before it.
                                            pending.push_back(
                                                futures::future::ready(Err(error)).boxed(),
                                            );
                                            exhausted = true;
                                            break;
                                        }
                                    }
                                } else {
                                    exhausted = true;
                                    break;
                                }
                            };
                            // Source buffers and key-building workspace can be much larger
                            // than the target's result set. Count full backing allocations,
                            // including a small slice that retains a large source batch.
                            let bytes = Self::probe_input_bytes(&batch);
                            let input_reservation = probe_reservation.new_empty();
                            let admitted = concurrency > 1
                                && bytes <= input_budget_bytes.saturating_sub(retained_bytes)
                                && input_reservation.try_grow(bytes).is_ok();
                            if !admitted && !pending.is_empty() {
                                // Hold at most one uncharged input, as the serial path does.
                                // Drain earlier probes before running this batch alone.
                                deferred = Some(batch);
                                break;
                            }
                            if !admitted {
                                result_reservation.lock().await.free();
                            }
                            let charged_bytes = if admitted { bytes } else { 0 };
                            retained_bytes += charged_bytes;
                            let (lookups, dataset, filter_state, output_schema, metrics) = (
                                lookups.clone(),
                                dataset.clone(),
                                filter_state.clone(),
                                output_schema.clone(),
                                metrics.clone(),
                            );
                            let reservation = probe_reservation.clone();
                            let result_reservation = result_reservation.clone();
                            let timer = elapsed_compute.clone();
                            pending.push_back(
                                async move {
                                    // Preserve the existing per-probe timing boundary.
                                    let _t = timer.timer();
                                    let work = async move {
                                        let _reservation = reservation;
                                        let _result_reservation = result_reservation;
                                        let _input_reservation = input_reservation;
                                        let result = Self::map_batch(
                                            lookups,
                                            dataset,
                                            output_domain,
                                            filter_state,
                                            output_schema,
                                            batch,
                                            metrics.clone(),
                                        )
                                        .await;
                                        metrics.flush_io();
                                        result
                                    };
                                    let output = if admitted {
                                        SpawnedTask::spawn(capture_compute_concurrency(work))
                                            .await
                                            .map_err(|error| {
                                                datafusion::error::DataFusionError::Execution(
                                                    format!("Index probe task failed: {error}"),
                                                )
                                            })??
                                    } else {
                                        work.await?
                                    };
                                    Ok((output, charged_bytes))
                                }
                                .boxed(),
                            );
                            if !admitted {
                                has_unbudgeted_probe = true;
                                break;
                            }
                        }
                        if pending.len() < concurrency
                            && !exhausted
                            && deferred.is_none()
                            && !has_unbudgeted_probe
                        {
                            // Refill when upstream wakes while an earlier probe is still
                            // running, without delaying results when upstream is idle.
                            match futures::future::select(input.next(), pending.try_next()).await {
                                futures::future::Either::Left((Some(Ok(batch)), _)) => {
                                    deferred = Some(batch);
                                    continue;
                                }
                                futures::future::Either::Left((Some(Err(error)), _)) => {
                                    pending.push_back(futures::future::ready(Err(error)).boxed());
                                    exhausted = true;
                                    continue;
                                }
                                futures::future::Either::Left((None, _)) => {
                                    exhausted = true;
                                    continue;
                                }
                                futures::future::Either::Right((result, _)) => break result?,
                            }
                        }
                        break pending.try_next().await?;
                    };
                    let Some(result) = result else {
                        return Ok(None);
                    };
                    retained_bytes -= result.1;
                    if exhausted || pending.is_empty() {
                        // The emitted batch uses the serial result allowance. Only
                        // probes still queued behind it need additional result slots.
                        // Release the rest before the candidate map grows below.
                        result_reservation
                            .lock()
                            .await
                            .resize(extra_result_bytes.saturating_mul(pending.len()));
                    }
                    Ok(Some((
                        result.0,
                        (input, pending, deferred, exhausted, retained_bytes),
                    )))
                }
            },
        );
        let mut distinct_row_addrs = DistinctRowAddrs::new(candidate_reservation);
        let dedup_schema = output_schema.clone();
        let stream = stream.and_then(move |batch| {
            // Each batch's index result is already a set. Retain first
            // occurrences here to make the complete candidate stream a set too.
            let row_addrs = batch.column(0).as_primitive::<UInt64Type>();
            let result = distinct_row_addrs
                .retain_unseen(row_addrs)
                .and_then(|unseen| {
                    RecordBatch::try_new(dedup_schema.clone(), vec![Arc::new(unseen)])
                        .map_err(datafusion::error::DataFusionError::from)
                });
            futures::future::ready(result)
        });
        let stream = stream.map(move |batch| {
            let _flush_guard = &flush_guard;
            let poll = baseline.record_poll(std::task::Poll::Ready(Some(batch)));
            match poll {
                std::task::Poll::Ready(Some(b)) => b,
                _ => unreachable!("record_poll preserves Ready(Some) input"),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            stream,
        )))
    }

    fn probe_input_bytes(batch: &RecordBatch) -> usize {
        // Primitive ScalarValues are inline. Allow space for two float-zero
        // encodings, hash table capacity, scalar vectors, and take indices.
        let workspace_per_value = std::mem::size_of::<ScalarValue>()
            .saturating_mul(4)
            .saturating_add(2 * std::mem::size_of::<u64>());
        let workspace = batch
            .num_rows()
            .saturating_mul(batch.num_columns())
            .saturating_mul(workspace_per_value);
        let mut retained = RetainedBatchMemory::default();
        retained.record_batch(batch);
        retained.total().saturating_add(workspace)
    }

    /// The values of one input column, deduped when `dedupe` is set.
    ///
    /// Deduping earns its keep once there is more than one key: the distinct
    /// count doubles as the probe-ordering signal in [`Self::map_batch`], and a
    /// repeated value only adds an `IsIn` entry that re-selects index pages
    /// already selected. With a single key there is nothing to order, so
    /// hashing every value would be pure overhead on the most common path.
    ///
    /// One NULL survives dedupe on purpose: an index reads a NULL in the list
    /// as "also match null rows", which is a flag rather than a count.
    ///
    /// A float zero is looked up under both encodings. The index compares keys
    /// by encoding, but the hash join downstream matches `-0.0` and `+0.0` per
    /// IEEE 754, so probing one encoding would miss rows the join would match.
    fn key_values(column: &ArrayRef, dedupe: bool) -> datafusion::error::Result<ArrayRef> {
        if column.is_empty() {
            return Ok(Arc::clone(column));
        }
        if !column.data_type().is_floating() {
            if !dedupe {
                return Ok(Arc::clone(column));
            }
            let mut seen = HashSet::with_capacity(column.len());
            let mut rows = Vec::with_capacity(column.len());
            for row in 0..column.len() {
                if seen.insert(ScalarValue::try_from_array(column, row)?) {
                    rows.push(row as u64);
                }
            }
            if rows.len() == column.len() {
                return Ok(Arc::clone(column));
            }
            // Taking rows preserves dictionary keys even when the row count exceeds
            // the dictionary key type's range.
            return Ok(arrow::compute::take(
                column,
                &UInt64Array::from(rows),
                None,
            )?);
        }
        let mut values = Vec::with_capacity(column.len());
        let mut seen = HashSet::with_capacity(if dedupe { column.len() } else { 0 });
        let mut push = |value: ScalarValue| {
            if !dedupe || seen.insert(value.clone()) {
                values.push(value);
            }
        };
        for row in 0..column.len() {
            let value = ScalarValue::try_from_array(column, row)?;
            if let Some((negative, positive)) = zero_encodings(&value) {
                push(negative);
                push(positive);
            } else {
                push(value);
            }
        }
        ScalarValue::iter_to_array(values)
    }

    /// Build the `IsIn` query for one join key against its matching index.
    fn build_key_query(lookup: &IndexLookup, values: ArrayRef) -> ScalarIndexExpr {
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: lookup.column.clone(),
            index_name: lookup.index_name.clone(),
            // Internal IndexedLookup-style query — type is unknown at this layer
            index_type: String::new(),
            query: Arc::new(SargableQuery::IsIn(values)),
            needs_recheck: false,
            fragment_bitmap: None,
        })
    }

    async fn map_batch(
        lookups: Vec<IndexLookup>,
        dataset: Arc<Dataset>,
        output_domain: MaskDomain,
        filter_state: MapIndexFilterState,
        output_schema: SchemaRef,
        batch: RecordBatch,
        metrics: Arc<IndexMetrics>,
    ) -> datafusion::error::Result<RecordBatch> {
        // The operator's contract is one input column per lookup, in order (see
        // `new_multi`). Check it here rather than letting `batch.column` panic
        // deep inside a DataFusion stream, and check it before the probe loop:
        // the loop can skip the offending lookup, which would turn a broken
        // plan into a failure that depends on the data.
        if lookups.len() != batch.num_columns() {
            return Err(datafusion::error::DataFusionError::Internal(format!(
                "MapIndexExec has {} lookups but its input produced {} columns",
                lookups.len(),
                batch.num_columns()
            )));
        }

        // Probe the keys one at a time and intersect, rather than evaluating an
        // AND of every probe at once. A join key whose values repeat across the
        // target (a bucket or status column) matches most of the table, so its
        // probe materializes a candidate set the size of the dataset while
        // pruning almost nothing: on a 10M-row table, probing a 1024-distinct
        // key asked for 2.4 GB of candidates.
        // With one key there is nothing to order and nothing a second probe
        // could intersect away, so that path stays exactly as it was.
        let several_keys = lookups.len() > 1;
        let mut probes = Vec::with_capacity(lookups.len());
        for (lookup, column) in lookups.iter().zip(batch.columns()) {
            probes.push((lookup, Self::key_values(column, several_keys)?));
        }

        // Probe the most selective key first. The key with the most distinct
        // source values partitions the target most finely, so its probe is the
        // one most likely to leave a candidate set small enough to skip the
        // rest. Following the caller's `on` order instead would run the
        // expensive probe first, because the natural way to write a composite
        // key is coarse-to-fine (`["tenant_id", "row_id"]`). The distinct count
        // is a source-side proxy for target-side selectivity, and it only knows
        // how many values a probe will look up, not how many target rows each
        // of them matches. A skewed batch — many distinct values that each
        // match many rows, sitting next to few values that each match few —
        // can therefore be ordered worse than the caller wrote it. The floor is
        // the old behaviour's probe set — run sequentially, see below — because
        // the break only ever removes probes.
        if several_keys {
            // Stable, so keys with equally distinct values keep `on` order.
            probes.sort_by_key(|(_, values)| std::cmp::Reverse(values.len()));
        }

        // Stop once the candidate set is no larger than the source batch. A
        // further probe could still remove false positives, but what is left to
        // remove is bounded by the source batch, so it cannot save more work
        // downstream than the probe itself costs. That bound is the point: per
        // batch the emitted set is either the full intersection or at most
        // `batch.num_rows()` rows, which is also what keeps the cross-batch
        // candidate set in `DistinctRowAddrs` bounded.
        //
        // Skipping a probe only leaves extra candidates, never drops a match:
        // the downstream hash join filters on the full composite key (see
        // `create_indexed_scan_joined_stream`), the same reason an unindexed
        // `on` column is allowed to prune nothing. Extra candidates stay inside
        // the index-covered fragments because the restricted deletion mask
        // applied below is built from *every* lookup's fragment bitmap.
        //
        // The probes run in sequence where the old `ScalarIndexExpr::And` ran
        // them concurrently. That is the price of being able to stop, and it
        // shows up only when no probe is skipped and the index cache is cold.
        let source_rows = batch.num_rows() as u64;
        // `all_rows()` is the identity for `intersect`, so the first probe
        // needs no special case.
        let mut row_addr_mask = RowAddrMask::all_rows();
        for (lookup, values) in probes {
            if row_addr_mask
                .max_len()
                .is_some_and(|len| len <= source_rows)
            {
                break;
            }
            let query = Self::build_key_query(lookup, values);
            let query_result = query.evaluate(dataset.as_ref(), metrics.as_ref()).await?;
            // Finalize to this node's output domain: `_rowaddr` stays in the
            // index's native physical domain (zero-cost for BTree v1+), while
            // legacy `_rowid` mode converts for `TakeExec`.
            let query_result = match output_domain {
                MaskDomain::RowId => finalize_to_row_ids(&dataset, query_result).await?,
                MaskDomain::RowAddress => finalize_to_row_addrs(&dataset, query_result).await?,
            };
            if !query_result.is_exact() {
                todo!("Support for non-exact query results as input for merge_insert")
            }
            row_addr_mask = row_addr_mask.intersect(query_result.upper);
        }

        let allow_list: UInt64Array = match filter_state {
            MapIndexFilterState::RowId {
                deletion_mask,
                overlay_block,
            } => {
                if let Some(deletion_mask) = deletion_mask.as_ref() {
                    // The deletion mask is shared by every batch of the stream, so apply
                    // it to an allow-list probe in place instead of copying it per batch.
                    // Other probes keep the by-value intersection.
                    row_addr_mask = match row_addr_mask {
                        RowAddrMask::AllowList(mut rows) => {
                            rows.mask(deletion_mask);
                            RowAddrMask::AllowList(rows)
                        }
                        probe => probe & deletion_mask.as_ref().clone(),
                    };
                }
                if let Some(overlay_block) = overlay_block.as_ref() {
                    row_addr_mask = match row_addr_mask {
                        RowAddrMask::AllowList(mut rows) => {
                            rows.mask(overlay_block);
                            RowAddrMask::AllowList(rows)
                        }
                        probe => probe & overlay_block.clone(),
                    };
                }
                let row_id_iter = row_addr_mask.iter_addrs().ok_or(
                    datafusion::error::DataFusionError::Internal(
                        "IndexedLookupExec: Cannot iterate over row addresses (BlockList or contains full fragments)".to_string(),
                    ),
                )?;
                row_id_iter.map(u64::from).collect()
            }
            MapIndexFilterState::RowAddress(state) => {
                let filtered = state.filter_mask(row_addr_mask).await?;
                let row_addr_iter = filtered.row_addrs().ok_or(
                    datafusion::error::DataFusionError::Internal(
                        "IndexedLookupExec: filtered row-address map unexpectedly contained a full fragment".to_string(),
                    ),
                )?;
                row_addr_iter.map(u64::from).collect()
            }
        };
        Ok(RecordBatch::try_new(
            output_schema,
            vec![Arc::new(allow_list)],
        )?)
    }
}

impl ExecutionPlan for MapIndexExec {
    fn name(&self) -> &str {
        "MapIndexExec"
    }

    fn schema(&self) -> SchemaRef {
        Self::output_schema(self.output_domain)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            Err(datafusion::error::DataFusionError::Internal(
                "MapIndexExec requires exactly one child".to_string(),
            ))
        } else {
            let mut exec = Self::new_multi(
                self.dataset.clone(),
                self.lookups.clone(),
                children.into_iter().next().unwrap(),
            );
            exec.probe_concurrency = self.probe_concurrency;
            if self.output_domain == MaskDomain::RowAddress {
                exec = exec.with_row_addr_output();
            }
            if let Some(block) = self.overlay_block.clone() {
                exec = exec.with_overlay_block(block);
            }
            Ok(Arc::new(exec))
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        // Cross-batch deduplication retains every emitted candidate until the
        // stream ends, so this state is not covered by per-batch reservations.
        let candidate_reservation = MemoryConsumer::new(MAP_INDEX_CANDIDATES_MEMORY_CONSUMER)
            .register(context.memory_pool());
        let probe_reservation =
            MemoryConsumer::new("MapIndexExecProbes").register(context.memory_pool());
        // Each result is a set of target addresses, so its maximum size is the
        // physical row count. Budget the extra result arrays and bitmap workspace,
        // including results buffered behind an earlier batch, before spawning.
        // Unknown row counts or insufficient memory retain the serial path.
        let rows = self
            .dataset
            .fragments()
            .iter()
            .try_fold(0usize, |rows, fragment| {
                rows.checked_add(fragment.physical_rows?)
            });
        let pool = context.memory_pool();
        let available = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => limit.saturating_sub(pool.reserved()),
            MemoryLimit::Infinite => 512 * 1024 * 1024,
            _ => 0,
        };
        let extra_result_bytes = rows
            .and_then(|rows| rows.checked_mul(32))
            .unwrap_or(usize::MAX)
            .max(1);
        // Keep source-admission headroom instead of consuming the entire probe
        // budget with output reservations and accidentally disabling all workers.
        let input_budget_floor = (available / 64).min(1024 * 1024);
        // Variable-width keys can retain large source buffers while results wait
        // behind an earlier probe. Keep their original one-batch-at-a-time path.
        let requested = if self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format()
            != lance_file::version::ConcreteFileVersion::V1
            && self
                .input
                .schema()
                .fields()
                .iter()
                .all(|field| field.data_type().is_primitive())
        {
            limit_compute_concurrency(self.probe_concurrency)
                .min((available / 4).saturating_sub(input_budget_floor) / extra_result_bytes + 1)
        } else {
            1
        };
        let probe_concurrency = if requested > 1
            && probe_reservation
                .try_grow(extra_result_bytes.saturating_mul(requested - 1))
                .is_ok()
        {
            requested
        } else {
            1
        };
        MetricBuilder::new(&self.metrics)
            .gauge("probe_concurrency", partition)
            .set(probe_concurrency);
        let mut metrics = IndexMetrics::new(&self.metrics, partition)
            .with_read_budget(&self.dataset.session, &context);
        if let Some(scope) = context
            .session_config()
            .get_extension::<crate::dataset::write::merge_insert::analysis::AnalysisScope>(
        ) {
            metrics = metrics.with_segment_tracking(scope.segments.clone());
        }
        let input = self.input.execute(partition, context)?;
        let output_schema = Self::output_schema(self.output_domain);
        let input_reservation = Arc::new(probe_reservation.new_empty());
        let result_reservation = Arc::new(tokio::sync::Mutex::new(probe_reservation));
        let stream_fut = Self::build_stream(
            input,
            partition,
            self.dataset.clone(),
            self.lookups.clone(),
            self.output_domain,
            self.overlay_block.clone(),
            Arc::new(metrics),
            self.metrics.clone(),
            candidate_reservation,
            input_reservation,
            result_reservation,
            extra_result_bytes,
            probe_concurrency,
            (available / 4)
                .saturating_sub(extra_result_bytes.saturating_mul(probe_concurrency - 1)),
        );
        let stream = futures::stream::once(stream_fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            stream,
        )))
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

pub static MATERIALIZE_INDEX_SCHEMA: LazyLock<SchemaRef> =
    LazyLock::new(|| Arc::new(Schema::new(vec![ROW_ID_FIELD.clone()])));

/// An execution node that performs a scalar index search and materializes the mask into row ids
///
/// First, the index is searched to determine the mask that should be applied.  Then, we take the
/// list of fragments, iterate through all possible row ids, and materialize the row ids that satisfy
/// the mask.  The output of this node is a list of row ids suitable for use in a take operation.
#[derive(Debug)]
pub struct MaterializeIndexExec {
    dataset: Arc<Dataset>,
    expr: ScalarIndexExpr,
    fragments: Arc<Vec<Fragment>>,
    /// Physical segments to open. `None` loads the whole logical index.
    segment_uuids: Option<Arc<HashSet<uuid::Uuid>>>,
    /// Row addresses blocked from the index result due to data overlay files committed after the
    /// index was built. ANDead into the candidate mask before row ID materialisation so that stale
    /// index entries never reach downstream operators.
    overlay_block: Option<RowAddrMask>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl DisplayAs for MaterializeIndexExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "MaterializeIndex: query={}", self.expr)
            }
            DisplayFormatType::TreeRender => {
                write!(f, "MaterializeIndex\nquery={}", self.expr)
            }
        }
    }
}

struct FragIdIter<'a> {
    src: &'a [Fragment],
    frag_idx: usize,
    idx_in_frag: usize,
}

impl<'a> FragIdIter<'a> {
    fn new(src: &'a [Fragment]) -> Self {
        Self {
            src,
            frag_idx: 0,
            idx_in_frag: 0,
        }
    }
}

impl Iterator for FragIdIter<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        while self.frag_idx < self.src.len() {
            let frag = &self.src[self.frag_idx];
            if self.idx_in_frag
                < frag
                    .physical_rows
                    .expect("Fragment doesn't have physical rows recorded")
            {
                let next_id =
                    RowAddress::new_from_parts(frag.id as u32, self.idx_in_frag as u32).into();
                self.idx_in_frag += 1;
                return Some(next_id);
            }
            self.frag_idx += 1;
            self.idx_in_frag = 0;
        }
        None
    }
}

impl MaterializeIndexExec {
    pub fn new(
        dataset: Arc<Dataset>,
        expr: ScalarIndexExpr,
        fragments: Arc<Vec<Fragment>>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(MATERIALIZE_INDEX_SCHEMA.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            dataset,
            expr,
            fragments,
            segment_uuids: None,
            overlay_block: None,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Restrict index loading to these physical scalar index segments.
    pub(crate) fn with_segment_uuids(mut self, segment_uuids: Arc<HashSet<uuid::Uuid>>) -> Self {
        self.segment_uuids = Some(segment_uuids);
        self
    }

    /// Block specific row addresses (see the `overlay_block` field) from the index result.
    pub fn with_overlay_block(mut self, block: RowAddrMask) -> Self {
        self.overlay_block = Some(block);
        self
    }

    #[instrument(name = "materialize_scalar_index", skip_all, level = "debug")]
    async fn do_execute(
        expr: ScalarIndexExpr,
        dataset: Arc<Dataset>,
        fragments: Arc<Vec<Fragment>>,
        segment_uuids: Option<Arc<HashSet<uuid::Uuid>>>,
        overlay_block: Option<RowAddrMask>,
        metrics: Arc<IndexMetrics>,
    ) -> Result<RecordBatch> {
        let _flush_io = FlushIoGuard(metrics.as_ref());
        // Legacy storage materializes index hits here. UUID selection has to be applied at load
        // time; evaluating against the dataset opens every segment of the logical index.
        let loader = ScopedScalarIndexLoader::for_expr(
            &expr,
            dataset.as_ref(),
            None,
            segment_uuids.as_deref(),
        )
        .await?;
        let needs_recheck = expr.needs_recheck();
        // This node's contract is a list of row ids (`row_ids_for_mask` below
        // treats the combined mask's values as such), matching `prefilter`'s
        // domain (`DatasetPreFilter::create_deletion_mask` already produces a
        // row-id-domain mask for a stable-row-id dataset). Finalize here,
        // before combining, rather than inside `evaluate` — a subtree that's
        // already row-id domain (e.g. built on legacy/FTS leaves only) never
        // pays a conversion.
        let expr_result = async {
            let result = expr.evaluate(&loader, metrics.as_ref()).await?;
            finalize_to_row_ids(&dataset, result).await
        };
        let span = debug_span!("create_prefilter");
        let prefilter = span.in_scope(|| {
            let fragment_bitmap =
                RoaringBitmap::from_iter(fragments.iter().map(|frag| frag.id as u32));
            // The user-requested `fragments` is guaranteed to be stricter than the index's fragment
            // bitmap.  This node only runs on indexed fragments and any fragments that were deleted
            // when the index was trained will still be deleted when the index is queried.
            DatasetPreFilter::create_deletion_mask(dataset.clone(), fragment_bitmap)
        });
        // MaterializeIndexExec emits a deterministic set of row ids. The
        // `upper` mask of the interval is the candidate set (the answer is
        // a subset of `upper`). For `Exact` results this is the exact
        // answer; for `AtMost` and Refined results it's a superset that
        // gets pruned downstream by `LanceFilterExec` (the full filter
        // runs on the materialized batches via the scan plan, so any
        // non-matching candidates in `upper` are dropped before they
        // reach the user). `AtLeast` carries an unbounded upper, so the
        // candidate set is the whole row space, which is only usable when
        // every row is rechecked.
        let take_upper = |result: IndexExprResult| -> Result<RowAddrMask> {
            if result.is_at_least() && !result.is_exact() && !needs_recheck {
                todo!("Support AtLeast in MaterializeIndexExec")
            }
            Ok(result.upper)
        };
        let mut mask = if let Some(prefilter) = prefilter {
            let (expr_result, prefilter) = futures::try_join!(expr_result, prefilter)?;
            take_upper(expr_result)? & (*prefilter).clone()
        } else {
            take_upper(expr_result.await?)?
        };
        if let Some(block) = overlay_block {
            mask = mask & block;
        }
        let ids = row_ids_for_mask(mask, &dataset, &fragments).await?;
        let ids = UInt64Array::from(ids);
        Ok(RecordBatch::try_new(
            MATERIALIZE_INDEX_SCHEMA.clone(),
            vec![Arc::new(ids)],
        )?)
    }
}

#[instrument(name = "make_row_ids", skip(mask, dataset, fragments))]
async fn row_ids_for_mask(
    mask: RowAddrMask,
    dataset: &Dataset,
    fragments: &[Fragment],
) -> Result<Vec<u64>> {
    match mask {
        RowAddrMask::BlockList(block_list) if block_list.is_empty() => {
            // Matches all row ids in the given fragments.
            if dataset.manifest.uses_stable_row_ids() {
                let sequences = load_row_id_sequences(dataset, fragments)
                    .map_ok(|(_frag_id, sequence)| sequence)
                    .try_collect::<Vec<_>>()
                    .await?;

                let capacity = sequences.iter().map(|seq| seq.len() as usize).sum();
                let mut row_ids = Vec::with_capacity(capacity);
                for sequence in sequences {
                    row_ids.extend(sequence.iter());
                }
                Ok(row_ids)
            } else {
                Ok(FragIdIter::new(fragments).collect::<Vec<_>>())
            }
        }
        RowAddrMask::AllowList(mut allow_list) => {
            retain_fragments(&mut allow_list, fragments, dataset).await?;

            if let Some(allow_list_iter) = allow_list.row_addrs() {
                Ok(allow_list_iter.map(u64::from).collect::<Vec<_>>())
            } else {
                // We shouldn't hit this branch if the row ids are stable.
                debug_assert!(!dataset.manifest.uses_stable_row_ids());
                Ok(FragIdIter::new(fragments)
                    .filter(|row_id| allow_list.contains(*row_id))
                    .collect())
            }
        }
        RowAddrMask::BlockList(block_list) => {
            if dataset.manifest.uses_stable_row_ids() {
                let sequences = load_row_id_sequences(dataset, fragments)
                    .map_ok(|(_frag_id, sequence)| sequence)
                    .try_collect::<Vec<_>>()
                    .await?;

                let capacity: usize = sequences.iter().map(|seq| seq.len() as usize).sum();
                // The block list comes from the whole index, so it can name more
                // rows than `fragments` holds when the scan covers a subset.
                let capacity = capacity
                    .saturating_sub(block_list.len().expect("unknown block list len") as usize);
                let mut row_ids = Vec::with_capacity(capacity);
                for sequence in sequences {
                    row_ids.extend(
                        sequence
                            .iter()
                            .filter(|row_id| !block_list.contains(*row_id)),
                    );
                }
                Ok(row_ids)
            } else {
                Ok(FragIdIter::new(fragments)
                    .filter(|row_id| !block_list.contains(*row_id))
                    .collect())
            }
        }
    }
}

async fn retain_fragments(
    allow_list: &mut RowAddrTreeMap,
    fragments: &[Fragment],
    dataset: &Dataset,
) -> Result<()> {
    if dataset.manifest.uses_stable_row_ids() {
        let fragment_ids = load_row_id_sequences(dataset, fragments)
            .map_ok(|(_frag_id, sequence)| RowAddrTreeMap::from(sequence.as_ref()))
            .try_fold(RowAddrTreeMap::new(), |mut acc, tree| async {
                acc |= tree;
                Ok(acc)
            })
            .await?;
        *allow_list &= &fragment_ids;
    } else {
        // Assume row ids are addresses, so we can filter out fragments by their ids.
        allow_list.retain_fragments(fragments.iter().map(|frag| frag.id as u32));
    }
    Ok(())
}

impl ExecutionPlan for MaterializeIndexExec {
    fn name(&self) -> &str {
        "MaterializeIndexExec"
    }

    fn schema(&self) -> SchemaRef {
        MATERIALIZE_INDEX_SCHEMA.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            Err(datafusion::error::DataFusionError::Internal(
                "MaterializeIndexExec does not have children".to_string(),
            ))
        } else {
            Ok(self)
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        let metrics = Arc::new(
            IndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.dataset.session, &context),
        );
        let batch_fut = Self::do_execute(
            self.expr.clone(),
            self.dataset.clone(),
            self.fragments.clone(),
            self.segment_uuids.clone(),
            self.overlay_block.clone(),
            metrics,
        );
        let stream = futures::stream::iter(vec![batch_fut])
            .then(|batch_fut| batch_fut.map_err(|err| err.into()))
            .boxed()
            as BoxStream<'static, datafusion::common::Result<RecordBatch>>;
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            MATERIALIZE_INDEX_SCHEMA.clone(),
            stream,
        ));
        let stream = break_stream(stream, context.session_config().batch_size());
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            MATERIALIZE_INDEX_SCHEMA.clone(),
            stream.map_err(|err| err.into()),
            partition,
            &self.metrics,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use std::{collections::HashSet, ops::Bound, sync::Arc};

    use crate::index::DatasetIndexExt;
    use arrow::datatypes::{Float64Type, Int32Type, UInt64Type};
    use arrow::record_batch::RecordBatchIterator;
    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, UInt64Array, cast::AsArray, record_batch,
    };
    use arrow_schema::Schema;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::{
        error::DataFusionError,
        execution::{
            TaskContext,
            memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool},
        },
        physical_plan::ExecutionPlan,
        prelude::SessionConfig,
        scalar::ScalarValue,
    };
    use futures::{StreamExt, TryStreamExt};
    use lance_core::{
        ROW_ID,
        deepsize::DeepSizeOf,
        utils::{address::RowAddress, tempfile::TempStrDir},
    };
    use lance_datafusion::exec::OneShotExec;
    use lance_datafusion::utils::{
        INDICES_LOADED_METRIC, MetricsExt, SCALAR_INDEX_EVALUATIONS_METRIC,
        SCALAR_INDEX_MAX_ALLOWED_METRIC, SCALAR_INDEX_MAX_BLOCKED_METRIC,
        SCALAR_INDEX_MIN_ALLOWED_METRIC, SCALAR_INDEX_MIN_BLOCKED_METRIC,
    };
    use lance_datagen::gen_batch;
    use lance_index::{
        IndexType,
        metrics::NoOpMetricsCollector,
        scalar::{
            BuiltinIndexType, SargableQuery, ScalarIndexParams, SearchResult,
            expression::{ScalarIndexExpr, ScalarIndexLoader, ScalarIndexSearch},
            zonemap::ZoneMapIndexBuilderParams,
        },
    };
    use lance_select::{
        IndexExprResult, MaskDomain, NullableIndexExprResult, NullableRowAddrMask,
        NullableRowAddrSet, RowAddrMask, RowAddrTreeMap, RowSetOps,
        result::IndexExprResultWireFormat,
    };
    use roaring::RoaringBitmap;
    use rstest::rstest;

    use crate::{
        Dataset,
        dataset::{
            WriteParams,
            optimize::{CompactionOptions, compact_files},
        },
        io::exec::scalar_index::MaterializeIndexExec,
        utils::test::{
            DatagenExt, FragmentCount, FragmentRowCount, NoContextTestFixture,
            copy_test_data_to_tmp,
        },
    };

    use super::{
        DistinctRowAddrs, MAP_INDEX_CANDIDATES_MEMORY_CONSUMER, MapIndexExec,
        ROW_ADDR_INSERT_RESERVATION_BYTES, ScalarIndexExec, ScopedScalarIndexLoader,
    };

    struct TestFixture {
        dataset: Arc<Dataset>,
        _tmp_dir_guard: TempStrDir,
    }

    async fn test_fixture() -> TestFixture {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset(
                test_uri,
                FragmentCount::from(10),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &["ordered"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        TestFixture {
            dataset: Arc::new(dataset),
            _tmp_dir_guard: test_dir,
        }
    }

    #[test]
    fn key_values_probes_both_zero_encodings() {
        fn bits(values: &[f64]) -> Vec<u64> {
            values.iter().map(|v| v.to_bits()).collect()
        }

        let floats: ArrayRef = Arc::new(arrow_array::Float64Array::from(vec![
            1.0,
            0.0,
            1.0,
            f64::NAN,
        ]));

        // A zero row yields both encodings, so without dedupe there are more
        // values than rows. The values only build an `IsIn` set, so nothing
        // depends on them lining up with input rows.
        let values = MapIndexExec::key_values(&floats, false).unwrap();
        assert_eq!(
            bits(values.as_primitive::<Float64Type>().values()),
            bits(&[1.0, -0.0, 0.0, 1.0, f64::NAN])
        );

        let deduped = MapIndexExec::key_values(&floats, true).unwrap();
        assert_eq!(
            bits(deduped.as_primitive::<Float64Type>().values()),
            bits(&[1.0, -0.0, 0.0, f64::NAN])
        );

        // Integer zero has a single encoding and is not expanded.
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![Some(0), None, Some(0), None]));
        let unchanged = MapIndexExec::key_values(&ints, false).unwrap();
        assert!(Arc::ptr_eq(&unchanged, &ints));
        let deduped = MapIndexExec::key_values(&ints, true).unwrap();
        assert_eq!(
            deduped.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(0), None])
        );

        let empty = floats.slice(1, 0);
        assert!(Arc::ptr_eq(
            &MapIndexExec::key_values(&empty, true).unwrap(),
            &empty
        ));
    }

    #[test]
    fn key_values_preserves_full_dictionary_with_null() {
        use arrow_array::{DictionaryArray, Int8Array, StringArray, types::Int8Type};

        let keys = Int8Array::from_iter(
            std::iter::once(None)
                .chain((0..=i8::MAX).map(Some))
                .chain([Some(0)]),
        );
        let dictionary = StringArray::from_iter_values((0..=i8::MAX).map(|key| key.to_string()));
        let column: ArrayRef =
            Arc::new(DictionaryArray::<Int8Type>::new(keys, Arc::new(dictionary)));
        let distinct = MapIndexExec::key_values(&column, true).unwrap();
        assert_eq!(distinct.as_ref(), column.slice(0, 129).as_ref());
    }

    #[test]
    fn test_map_index_candidates_accept_empty_first_batch() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let reservation = MemoryConsumer::new(MAP_INDEX_CANDIDATES_MEMORY_CONSUMER).register(&pool);
        let mut candidates = DistinctRowAddrs::new(reservation);

        let empty = candidates
            .retain_unseen(&UInt64Array::from(Vec::<u64>::new()))
            .unwrap();
        assert!(empty.is_empty());
        assert_eq!(pool.reserved(), RowAddrTreeMap::new().deep_size_of());
    }

    #[test]
    fn test_map_index_candidates_respect_memory_pool() {
        let mut first_candidate = RowAddrTreeMap::new();
        first_candidate.insert(1);
        let first_candidate_size = first_candidate.deep_size_of();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(
            ROW_ADDR_INSERT_RESERVATION_BYTES + first_candidate_size,
        ));
        let reservation = MemoryConsumer::new(MAP_INDEX_CANDIDATES_MEMORY_CONSUMER).register(&pool);
        let mut candidates = DistinctRowAddrs::new(reservation);

        let first = candidates
            .retain_unseen(&UInt64Array::from(vec![1]))
            .unwrap();
        assert_eq!(first.values(), &[1]);
        assert_eq!(pool.reserved(), first_candidate_size);

        let second = candidates
            .retain_unseen(&UInt64Array::from(vec![2]))
            .unwrap();
        assert_eq!(second.values(), &[2]);
        let retained_size = pool.reserved();
        assert!(retained_size > first_candidate_size);

        let error = candidates
            .retain_unseen(&UInt64Array::from(vec![3]))
            .unwrap_err();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(
            error
                .to_string()
                .contains(MAP_INDEX_CANDIDATES_MEMORY_CONSUMER)
        );
        assert!(candidates.emitted.contains(1));
        assert!(candidates.emitted.contains(2));
        assert!(!candidates.emitted.contains(3));
        assert_eq!(pool.reserved(), retained_size);

        let duplicate = candidates
            .retain_unseen(&UInt64Array::from(vec![1, 2]))
            .unwrap();
        assert!(duplicate.values().is_empty());

        drop(candidates);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_materialize_index_exec() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        let query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::UInt64(Some(47))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let fragments = dataset.fragments().clone();

        let plan = MaterializeIndexExec::new(dataset, query, fragments);

        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();

        let batches = stream.try_collect::<Vec<_>>().await.unwrap();

        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 47);

        let context =
            TaskContext::default().with_session_config(SessionConfig::default().with_batch_size(5));
        let stream = plan.execute(0, Arc::new(context)).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();

        assert_eq!(batches.len(), 10);
        assert_eq!(batches[0].num_rows(), 5);
    }

    #[tokio::test]
    async fn test_translate_addr_treemap_to_stable_row_ids() {
        let test_dir = TempStrDir::default();
        let batch = RecordBatch::try_from_iter(vec![(
            "id",
            Arc::new(Int32Array::from((0..10).collect::<Vec<_>>())) as ArrayRef,
        )])
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 5,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, test_dir.as_str(), Some(write_params))
            .await
            .unwrap();
        let fragment_id = dataset.get_fragments()[1].id() as u32;

        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_fragment(fragment_id);
        let translated =
            crate::dataset::rowids::translate_addr_treemap_to_row_ids(&dataset, &full_fragment)
                .await
                .unwrap();
        let row_ids = translated
            .get_fragment_bitmap(0)
            .unwrap()
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(row_ids, vec![5, 6, 7, 8, 9]);

        let mut partial_fragment = RowAddrTreeMap::new();
        partial_fragment.insert(RowAddress::new_from_parts(fragment_id, 1).into());
        partial_fragment.insert(RowAddress::new_from_parts(fragment_id, 3).into());
        let translated =
            crate::dataset::rowids::translate_addr_treemap_to_row_ids(&dataset, &partial_fragment)
                .await
                .unwrap();
        let row_ids = translated
            .get_fragment_bitmap(0)
            .unwrap()
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(row_ids, vec![6, 8]);

        // The opposite direction: row-id -> row-address, via
        // `Dataset::row_id_result_to_row_addrs` using fragment lookups.
        // Round-trips the ids just obtained above
        // ([6, 8], at offsets 1 and 3 of `fragment_id`) back to their
        // addresses.
        let addr_1 = u64::from(RowAddress::new_from_parts(fragment_id, 1));
        let addr_3 = u64::from(RowAddress::new_from_parts(fragment_id, 3));

        let id_mask = NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter([6, 8]),
            RowAddrTreeMap::from_iter([8]),
        ));
        let exact = dataset
            .row_id_result_to_row_addrs(
                NullableIndexExprResult::exact(id_mask.clone()).with_domain(MaskDomain::RowId),
            )
            .await
            .unwrap();
        assert_eq!(exact.domain, MaskDomain::RowAddress);
        assert!(exact.is_exact());
        assert!(exact.lower.selected(addr_1));
        assert!(!exact.lower.selected(addr_3));
        let NullableRowAddrMask::AllowList(set) = &exact.lower else {
            unreachable!()
        };
        assert!(set.null_rows().contains(addr_3));

        let interval = dataset
            .row_id_result_to_row_addrs(
                NullableIndexExprResult::at_most(id_mask).with_domain(MaskDomain::RowId),
            )
            .await
            .unwrap();
        assert_eq!(interval.domain, MaskDomain::RowAddress);
        assert!(!interval.is_exact());
        assert!(!interval.lower.selected(addr_1));
        assert!(interval.upper.selected(addr_1));

        // Unlike the address -> id direction, a BlockList converts cleanly:
        // only the listed ids need a lookup, not the full id universe.
        let block_mask = NullableRowAddrMask::BlockList(NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter([6]),
            RowAddrTreeMap::new(),
        ));
        let blocked = dataset
            .row_id_result_to_row_addrs(
                NullableIndexExprResult::exact(block_mask).with_domain(MaskDomain::RowId),
            )
            .await
            .unwrap();
        let NullableRowAddrMask::BlockList(set) = &blocked.lower else {
            unreachable!()
        };
        assert!(set.selected_rows().contains(addr_1));

        // `ScopedScalarIndexLoader` just delegates for this direction — no
        // fragment pre-scoping, since a row id has no reliable fragment
        // component and resolution must find its current fragment.
        let scope = [0].into_iter().collect();
        let loader = ScopedScalarIndexLoader {
            dataset: &dataset,
            fragments: Some(&scope),
            segment_uuids: None,
            leaf_fragments: Some(&scope),
            opened_cache: None,
        };
        let id_mask = NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter([6]),
            RowAddrTreeMap::new(),
        ));
        let scoped = loader
            .row_id_result_to_row_addrs(
                NullableIndexExprResult::exact(id_mask).with_domain(MaskDomain::RowId),
            )
            .await
            .unwrap();
        assert!(scoped.is_exact());
        assert!(scoped.lower.selected(addr_1));

        dataset.delete("id = 7").await.unwrap();
        let all_offsets = (0..5)
            .map(|offset| u64::from(RowAddress::new_from_parts(fragment_id, offset)))
            .collect::<RowAddrTreeMap>();
        for selection in [&full_fragment, &all_offsets] {
            let live_ids =
                crate::dataset::rowids::translate_addr_treemap_to_row_ids(&dataset, selection)
                    .await
                    .unwrap();
            assert_eq!(live_ids, [5, 6, 8, 9].into_iter().collect());
        }
    }

    #[rstest]
    #[case::deleted(false)]
    #[case::compacted(true)]
    #[tokio::test]
    async fn nullable_prefilter_preserves_sql_semantics(#[case] compact: bool) {
        let zone: Vec<Option<i32>> = (0..24).map(|id| (id % 6 >= 3).then_some(id / 6)).collect();
        let batch = record_batch!(
            ("id", Int32, (0..24).collect::<Vec<_>>()),
            ("zone", Int32, zone.clone())
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 6,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("id IN (1, 9)").await.unwrap();
        if compact {
            compact_files(&mut dataset, CompactionOptions::default(), None)
                .await
                .unwrap();
            assert_eq!(dataset.fragments().len(), 1);
        }
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::to_value(ZoneMapIndexBuilderParams::new(3)).unwrap());
        dataset
            .create_index(&["zone"], IndexType::ZoneMap, None, &params, true)
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        type Predicate = fn(i32, Option<i32>) -> bool;
        let cases: &[(&str, Predicate)] = &[
            ("zone IS NULL", |_, value| value.is_none()),
            ("zone IS NOT NULL", |_, value| value.is_some()),
            ("zone = 1", |_, value| value == Some(1)),
            ("zone = 99", |_, value| value == Some(99)),
            ("zone >= 0 OR zone IS NULL", |_, _| true),
            (
                "(zone IS NULL AND id >= 8) OR (zone > 1 AND id < 20)",
                |id, value| {
                    (value.is_none() && id >= 8) || (value.is_some_and(|v| v > 1) && id < 20)
                },
            ),
            ("NOT (zone = 1 OR id < 4)", |id, value| {
                value.is_some_and(|v| v != 1) && id >= 4
            }),
        ];
        for (filter, predicate) in cases {
            let expected: Vec<i32> = (0..24)
                .filter(|id| ![1, 9].contains(id) && predicate(*id, zone[*id as usize]))
                .collect();
            let mut scanner = dataset.scan();
            scanner.project(&["id"]).unwrap().filter(filter).unwrap();
            let plan = scanner.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{filter}: {plan}");
            let batch = scanner.try_into_batch().await.unwrap();
            let mut actual = batch["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .to_vec();
            actual.sort_unstable();
            assert_eq!(actual, expected, "{filter}, compact={compact}");
        }
    }

    #[rstest]
    #[case::point("value = 9", vec![Some(9)])]
    #[case::deleted("value = 10", vec![])]
    #[case::nulls("value IS NULL", vec![None, None])]
    #[case::exclusion("value != 9", (1..8).chain(11..16).map(Some).collect())]
    #[tokio::test]
    async fn legacy_btree_translation_uses_fragment_lookups(
        #[case] filter: &str,
        #[case] expected: Vec<Option<i32>>,
        #[values(true, false)] has_etag: bool,
    ) {
        let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
        let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
        dataset.delete("value = 10").await.unwrap();
        // A fresh session keeps maintenance above from warming the translation cache.
        let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
        assert!(dataset.table_state.manifest_location.e_tag.is_some());
        if !has_etag {
            dataset.table_state.manifest_location.e_tag = None;
        }
        assert_eq!(dataset.fragments().len(), 2);
        let index =
            ScalarIndexLoader::load_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                .await
                .unwrap();
        assert!(!index.results_are_row_addresses());

        let mut scanner = dataset.scan();
        scanner.project(&["value"]).unwrap().filter(filter).unwrap();
        let plan = scanner.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{filter}: {plan}");
        let batch = scanner.try_into_batch().await.unwrap();
        let mut actual = batch["value"]
            .as_primitive::<Int32Type>()
            .iter()
            .collect::<Vec<_>>();
        actual.sort_unstable();
        assert_eq!(actual, expected, "{filter}");

        let (cache, e_tag) = dataset
            .table_state
            .row_visibility_cache(&dataset.manifest, &dataset.index_cache);
        assert!(
            cache
                .get_with_key(&crate::session::index_caches::RowIdIndexKey {
                    version: dataset.manifest.version,
                    with_deletions: true,
                    e_tag,
                })
                .await
                .is_none(),
            "{filter}: translating legacy index matches must not build the whole-table row id index"
        );
    }

    #[tokio::test]
    async fn nullable_prefilter_combines_address_and_row_id_indices() {
        let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
        let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::to_value(ZoneMapIndexBuilderParams::new(1)).unwrap());
        dataset
            .create_index(
                &["value"],
                IndexType::ZoneMap,
                Some("value_zonemap".into()),
                &params,
                true,
            )
            .await
            .unwrap();
        let old =
            ScalarIndexLoader::load_index(&dataset, "value", "value_idx", &NoOpMetricsCollector)
                .await
                .unwrap();
        let current = ScalarIndexLoader::load_index(
            &dataset,
            "value",
            "value_zonemap",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(!old.results_are_row_addresses());
        assert!(current.results_are_row_addresses());
        let query = |name: &str, index_type: &str, query: SargableQuery| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "value".into(),
                index_name: name.into(),
                index_type: index_type.into(),
                query: Arc::new(query),
                needs_recheck: false,
                fragment_bitmap: None,
            })
        };
        let range = query(
            "value_idx",
            "BTree",
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(9))),
                Bound::Excluded(ScalarValue::Int32(Some(12))),
            ),
        );
        let nulls = query("value_zonemap", "ZoneMap", SargableQuery::IsNull());
        let expression = ScalarIndexExpr::Or(Box::new(range), Box::new(nulls));
        let result = expression
            .evaluate_nullable(&dataset, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(result.is_exact());
        // The row-id-domain BTree leaf gets converted to row-address domain to
        // combine with the address-domain ZoneMap leaf (never the reverse, see
        // `reconcile_domains`), so the combined result is address-domain —
        // translate the expected stable ids to their current addresses to check it.
        assert_eq!(result.domain, MaskDomain::RowAddress);
        let addrs =
            crate::dataset::rowids::row_ids_to_row_addrs(&dataset, &(0..16).collect::<Vec<_>>())
                .await
                .unwrap();
        let addrs = addrs
            .into_iter()
            .map(|addr| addr.expect("id should resolve to a live address"))
            .collect::<Vec<_>>();
        for (id, addr) in (0..16).zip(&addrs) {
            assert_eq!(
                result.lower.selected(*addr),
                [0, 8, 9, 10, 11].contains(&id)
            );
            assert_eq!(
                result.upper.selected(*addr),
                [0, 8, 9, 10, 11].contains(&id)
            );
        }
        // The typed boundary hands a prefilter consumer the same physical
        // mask; the consumer translates it only if its index stores row ids.
        let plan = ScalarIndexExec::new(
            Arc::new(dataset),
            expression,
            IndexExprResultWireFormat::TwoMask,
        );
        assert_eq!(
            plan.prefilter_mask_future(&Arc::new(datafusion::execution::TaskContext::default()))
                .await
                .unwrap(),
            RowAddrMask::from_allowed(
                [0, 8, 9, 10, 11]
                    .into_iter()
                    .map(|id: usize| addrs[id])
                    .collect()
            ),
        );
    }

    /// `ScalarIndexExec::schema()` (and the stream it emits) must advertise
    /// the same schema the batch actually carries — otherwise downstream
    /// consumers that trust `ExecutionPlan::schema()` will see a different
    /// shape than they receive.
    ///
    /// The schema depends on the `IndexExprResultWireFormat` passed to `ScalarIndexExec::new`.
    #[tokio::test]
    async fn test_scalar_index_exec_advertises_correct_schema() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        let query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::UInt64(Some(47))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let verify = async |plan: ScalarIndexExec, schema: Arc<Schema>| {
            assert_eq!(plan.schema(), schema);
            assert_eq!(
                StatisticsContext::new()
                    .compute(&plan, &StatisticsArgs::new())
                    .unwrap()
                    .column_statistics
                    .len(),
                schema.fields().len(),
            );

            let typed = plan
                .prefilter_mask_future(&Arc::new(datafusion::execution::TaskContext::default()))
                .await
                .unwrap();
            let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            assert_eq!(stream.schema(), schema);
            let batches = stream.try_collect::<Vec<_>>().await.unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].schema(), schema);
            let (decoded, fragments) = IndexExprResult::deserialize(&batches[0]).unwrap();
            let streamed = super::prefilter_upper_in_coverage(decoded.upper, &fragments);
            assert_eq!(typed, streamed);
        };

        let plan = ScalarIndexExec::new(
            dataset.clone(),
            query.clone(),
            IndexExprResultWireFormat::ThreeVariant,
        );
        let schema = IndexExprResultWireFormat::ThreeVariant.schema().clone();

        verify(plan, schema).await;

        let plan = ScalarIndexExec::new(
            dataset.clone(),
            query.clone(),
            IndexExprResultWireFormat::TwoMask,
        );
        let schema = IndexExprResultWireFormat::TwoMask.schema().clone();

        verify(plan, schema).await;

        let segment_uuids: Arc<HashSet<_>> = Arc::new(
            dataset
                .load_indices_by_name("ordered_idx")
                .await
                .unwrap()
                .into_iter()
                .map(|segment| segment.uuid)
                .collect(),
        );
        let plan = ScalarIndexExec::new(
            dataset.clone(),
            query.clone(),
            IndexExprResultWireFormat::TwoMask,
        )
        .with_segment_uuids(segment_uuids.clone());
        verify(plan, IndexExprResultWireFormat::TwoMask.schema().clone()).await;

        let plan = ScalarIndexExec::new(
            dataset.clone(),
            query.clone(),
            IndexExprResultWireFormat::TwoMask,
        )
        .with_fragment_scope(RoaringBitmap::from_iter([0]))
        .with_segment_uuids(segment_uuids);
        verify(plan, IndexExprResultWireFormat::TwoMask.schema().clone()).await;

        let plan = ScalarIndexExec::new(
            dataset.clone(),
            query.clone(),
            IndexExprResultWireFormat::TwoMask,
        )
        .with_fragment_scope(RoaringBitmap::new());
        verify(plan, IndexExprResultWireFormat::TwoMask.schema().clone()).await;

        // Selecting no index segments must fail in both paths, not silently
        // fall back to an unrestricted scalar index search.
        let plan = ScalarIndexExec::new(dataset, query, IndexExprResultWireFormat::TwoMask)
            .with_segment_uuids(Arc::new(HashSet::new()));
        let typed_error = plan
            .prefilter_mask_future(&Arc::new(datafusion::execution::TaskContext::default()))
            .await
            .unwrap_err();
        assert!(matches!(typed_error, lance_core::Error::Internal { .. }));
        assert!(typed_error.to_string().contains("no usable index"));
        let wire_error = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(wire_error.to_string().contains("no usable index"));
    }

    /// The node always emits a two-row batch, so `output_rows` says nothing
    /// about selectivity.  The `min_` / `max_` metrics size the two bounds of
    /// the result instead, under the name matching how each bound selects rows.
    #[tokio::test]
    async fn test_scalar_index_exec_reports_match_bounds() {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;

        // 100 rows, of which 47 match
        let less_than_47 = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::UInt64(Some(47))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let run = async |expr: ScalarIndexExpr| {
            let plan =
                ScalarIndexExec::new(dataset.clone(), expr, IndexExprResultWireFormat::default());
            let batches = plan
                .execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            // The output batch shape is fixed no matter how many rows matched
            assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
            let metrics = plan.metrics().unwrap();
            let bound = |name| metrics.find_count(name).map(|count| count.value());
            [
                bound(SCALAR_INDEX_MIN_ALLOWED_METRIC),
                bound(SCALAR_INDEX_MIN_BLOCKED_METRIC),
                bound(SCALAR_INDEX_MAX_ALLOWED_METRIC),
                bound(SCALAR_INDEX_MAX_BLOCKED_METRIC),
            ]
        };

        // An exact result allows the matching rows at both bounds
        let bounds = run(less_than_47.clone()).await;
        assert_eq!(bounds, [Some(47), None, Some(47), None]);

        // Negating it turns both bounds into block lists of the same rows
        let bounds = run(ScalarIndexExpr::Not(Box::new(less_than_47.clone()))).await;
        assert_eq!(bounds, [None, Some(47), None, Some(47)]);

        // A typed prefilter consumes only the upper bound. Keep its count,
        // without claiming a lower bound or a serialized output it never built.
        let typed = ScalarIndexExec::new(dataset, less_than_47, IndexExprResultWireFormat::TwoMask);
        typed
            .prefilter_mask_future(&Arc::new(datafusion::execution::TaskContext::default()))
            .await
            .unwrap();
        let metrics = typed.metrics().unwrap();
        assert_eq!(
            metrics
                .find_count(SCALAR_INDEX_MAX_ALLOWED_METRIC)
                .unwrap()
                .value(),
            47,
        );
        assert!(
            metrics
                .find_count(SCALAR_INDEX_MIN_ALLOWED_METRIC)
                .is_none()
        );
        assert!(
            metrics
                .find_count(SCALAR_INDEX_MIN_BLOCKED_METRIC)
                .is_none()
        );
        assert!(!metrics.iter_times().any(|(name, _)| {
            name.as_ref() == lance_datafusion::utils::SCALAR_INDEX_SER_TIME_METRIC
        }));
    }

    /// A cache-served search counts although it loads no index, while an empty
    /// fragment scope is answered without a search.
    #[rstest]
    #[case::unscoped(None, 1)]
    #[case::scoped(Some(RoaringBitmap::from_iter([3_u32])), 1)]
    #[case::empty_scope(Some(RoaringBitmap::new()), 0)]
    #[tokio::test]
    async fn test_scalar_index_exec_counts_evaluations_apart_from_loads(
        #[case] scope: Option<RoaringBitmap>,
        #[case] expected_evaluations: usize,
    ) {
        let TestFixture {
            dataset,
            _tmp_dir_guard,
        } = test_fixture().await;
        let expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::UInt64(Some(35)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let run = async || {
            let mut plan = ScalarIndexExec::new(
                dataset.clone(),
                expr.clone(),
                IndexExprResultWireFormat::default(),
            );
            if let Some(scope) = scope.clone() {
                plan = plan.with_fragment_scope(scope);
            }
            plan.execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let metrics = plan.metrics().unwrap();
            let count = |name| metrics.find_count(name).map(|count| count.value());
            (
                count(SCALAR_INDEX_EVALUATIONS_METRIC),
                count(INDICES_LOADED_METRIC),
            )
        };

        let evaluations = (expected_evaluations > 0).then_some(expected_evaluations);
        let (cold_evaluations, cold_loads) = run().await;
        let (warm_evaluations, warm_loads) = run().await;
        assert_eq!(cold_evaluations, evaluations);
        assert_eq!(cold_loads, Some(expected_evaluations));
        assert_eq!(warm_evaluations, evaluations);
        assert_eq!(warm_loads, Some(0));
    }

    /// Every batch of the stream applies the shared deletion mask: deleted
    /// keys in any batch produce no candidates.
    #[rstest::rstest]
    #[case::serial(1)]
    #[case::parallel(4)]
    #[tokio::test]
    async fn test_map_index_exec_drops_deleted_rows_in_every_batch(#[case] concurrency: usize) {
        let mut dataset = gen_batch()
            .col("key", lance_datagen::array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(50))
            .await
            .unwrap();
        dataset
            .create_index(
                &["key"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset.delete("key % 2 = 0").await.unwrap();

        let expected = dataset
            .scan()
            .filter("key IN (1, 3, 51, 53)")
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let mut expected = expected[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        expected.sort_unstable();
        let batches = [
            vec![0_u64, 1, 2, 3],
            vec![50, 51, 52, 53],
            vec![1, 3, 51, 53],
        ]
        .map(|keys| Ok(record_batch!(("key", UInt64, keys)).unwrap()));
        let schema = batches[0].as_ref().unwrap().schema();
        let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches),
        ))));
        let plan = MapIndexExec::new(
            Arc::new(dataset),
            "key".to_string(),
            "key_idx".to_string(),
            input,
        )
        .with_probe_concurrency(concurrency)
        .unwrap();
        let batches = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut row_ids = batches
            .iter()
            .flat_map(|batch| batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec())
            .collect::<Vec<_>>();
        row_ids.sort_unstable();
        assert_eq!(row_ids, expected);
        let metrics = plan.metrics().unwrap();
        assert_eq!(
            metrics
                .find_count(SCALAR_INDEX_EVALUATIONS_METRIC)
                .unwrap()
                .value(),
            3
        );
        assert_eq!(
            metrics
                .sum_by_name("probe_concurrency")
                .map(|value| value.as_usize()),
            Some(concurrency)
        );
    }

    #[rstest::rstest]
    #[case::serial_tight_pool(1, 30_000)]
    #[case::parallel_tight_pool(4, 30_000)]
    #[case::serial_larger_pool(1, 40_000)]
    #[case::parallel_larger_pool(4, 40_000)]
    #[tokio::test]
    async fn test_map_index_single_batch_releases_unused_result_slots(
        #[case] concurrency: usize,
        #[case] bytes: usize,
    ) {
        let mut dataset = gen_batch()
            .col("key", lance_datagen::array::fill::<UInt64Type>(1))
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();
        dataset
            .create_index(
                &["key"],
                IndexType::BTree,
                Some("key_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let batch = record_batch!(("key", UInt64, [1_u64])).unwrap();
        let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ))));
        let plan = MapIndexExec::new(Arc::new(dataset), "key".into(), "key_idx".into(), input)
            .with_probe_concurrency(concurrency)
            .unwrap();
        let pool = Arc::new(GreedyMemoryPool::new(bytes));
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build()
            .unwrap();
        let context = datafusion::execution::context::SessionContext::new_with_config_rt(
            SessionConfig::new(),
            Arc::new(runtime),
        );
        let mut output = plan.execute(0, context.task_ctx()).unwrap();
        let batch = output.try_next().await.unwrap().unwrap();
        assert_eq!(batch.num_rows(), 100);
        assert_eq!(
            batch[ROW_ID].as_primitive::<UInt64Type>().values(),
            &(0_u64..100).collect::<Vec<_>>()
        );
        // Check before dropping or exhausting the output stream: the candidate
        // map remains live, but no future probe needs the unused result slots.
        let retained_candidates = RowAddrTreeMap::from_iter(0_u64..100).deep_size_of();
        assert_eq!(pool.reserved(), retained_candidates);
        assert!(output.try_next().await.unwrap().is_none());
        drop(output);
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::parallel(4 * 1024 * 1024, 4)]
    #[case::tight_pool(1024, 1)]
    #[tokio::test]
    async fn test_map_index_probe_budget_released_on_drop(
        #[case] bytes: usize,
        #[case] expected: usize,
    ) {
        let dataset = gen_batch()
            .col("key", lance_datagen::array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();
        let batch = record_batch!(("key", UInt64, [1_u64])).unwrap();
        let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ))));
        let plan = MapIndexExec::new(Arc::new(dataset), "key".into(), "key_idx".into(), input)
            .with_probe_concurrency(4)
            .unwrap();
        let pool = Arc::new(GreedyMemoryPool::new(bytes));
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build()
            .unwrap();
        let context = datafusion::execution::context::SessionContext::new_with_config_rt(
            SessionConfig::new(),
            Arc::new(runtime),
        );
        let output = plan.execute(0, context.task_ctx()).unwrap();
        assert_eq!(
            plan.metrics()
                .unwrap()
                .sum_by_name("probe_concurrency")
                .unwrap()
                .as_usize(),
            expected
        );
        assert!(pool.reserved() <= bytes / 4);
        drop(output);
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::compact(0, false, false, 4)]
    #[case::retained_large_buffer(4, false, false, 1)]
    #[case::oversized_then_compact(1, false, false, 1)]
    #[case::delayed_input(0, true, false, 1)]
    #[case::upstream_error(0, false, true, 1)]
    #[tokio::test]
    async fn test_map_index_bounds_input_read_ahead(
        #[case] retained_large_batches: usize,
        #[case] delay_input: bool,
        #[case] fail_input: bool,
        #[case] expected_read_ahead: usize,
    ) {
        let mut dataset = gen_batch()
            .col("key", lance_datagen::array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();
        dataset
            .create_index(
                &["key"],
                IndexType::BTree,
                Some("key_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let source = record_batch!(("key", UInt64, (0_u64..16_384).collect::<Vec<_>>())).unwrap();
        let batches = (0..4)
            .map(|key| {
                if key < retained_large_batches {
                    source.slice(key, 1)
                } else {
                    record_batch!(("key", UInt64, [key as u64])).unwrap()
                }
            })
            .collect::<Vec<_>>();
        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = reads.clone();
        let batches = futures::stream::iter(batches).map(move |batch| {
            observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(batch)
        });
        let batches = if delay_input {
            batches.take(1).chain(futures::stream::pending()).boxed()
        } else if fail_input {
            batches
                .take(1)
                .chain(futures::stream::iter([Err(
                    datafusion::error::DataFusionError::Execution("injected input error".into()),
                )]))
                .boxed()
        } else {
            batches.boxed()
        };
        let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            source.schema(),
            batches,
        ))));
        let plan = MapIndexExec::new(Arc::new(dataset), "key".into(), "key_idx".into(), input)
            .with_probe_concurrency(4)
            .unwrap();
        let pool = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build()
            .unwrap();
        let context = datafusion::execution::context::SessionContext::new_with_config_rt(
            SessionConfig::new(),
            Arc::new(runtime),
        );
        let mut output = plan.execute(0, context.task_ctx()).unwrap();
        let first = tokio::time::timeout(std::time::Duration::from_millis(500), output.try_next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            reads.load(std::sync::atomic::Ordering::SeqCst),
            expected_read_ahead
        );
        let mut ids = first[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
        if delay_input {
            assert_eq!(ids, [0]);
        } else if fail_input {
            assert_eq!(ids, [0]);
            let error = output.try_next().await.unwrap_err();
            assert!(matches!(
                error,
                datafusion::error::DataFusionError::Execution(_)
            ));
            assert!(error.to_string().contains("injected input error"));
        } else {
            while let Some(batch) = output.try_next().await.unwrap() {
                ids.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
            }
            assert_eq!(ids, [0, 1, 2, 3]);
        }
        drop(output);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_map_index_applies_execution_compute_limit() {
        let dataset = gen_batch()
            .col("key", lance_datagen::array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();
        let batch = record_batch!(("key", UInt64, [1_u64])).unwrap();
        let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ))));
        let plan = MapIndexExec::new(Arc::new(dataset), "key".into(), "key_idx".into(), input)
            .with_probe_concurrency(4)
            .unwrap();
        lance_core::utils::tokio::with_compute_concurrency(
            std::num::NonZeroUsize::new(1).unwrap(),
            async {
                let output = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
                assert_eq!(
                    plan.metrics()
                        .unwrap()
                        .sum_by_name("probe_concurrency")
                        .unwrap()
                        .as_usize(),
                    1
                );
                drop(output);
            },
        )
        .await;
    }

    #[test]
    fn no_context_scalar_index() {
        // These tests ensure we can create nodes and call execute without a tokio Runtime
        // being active.  This is a requirement for proper implementation of a Datafusion foreign
        // table provider.
        let fixture = NoContextTestFixture::new();
        let arc_dasaset = Arc::new(fixture.dataset);

        let query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::UInt64(Some(47))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        // These plans aren't even valid but it appears we defer all work (even validation) until
        // read time.
        let plan = ScalarIndexExec::new(
            arc_dasaset.clone(),
            query.clone(),
            IndexExprResultWireFormat::default(),
        );
        plan.execute(0, Arc::new(TaskContext::default())).unwrap();

        let plan = MapIndexExec::new(
            arc_dasaset.clone(),
            "ordered".to_string(),
            "ordered_idx".to_string(),
            Arc::new(plan),
        );
        plan.execute(0, Arc::new(TaskContext::default())).unwrap();

        let plan =
            MaterializeIndexExec::new(arc_dasaset.clone(), query, arc_dasaset.fragments().clone());
        plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    }

    fn btree_eq_expr(column: &str, index_name: &str, value: ScalarValue) -> ScalarIndexExpr {
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: column.to_string(),
            index_name: index_name.to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Equals(value)),
            needs_recheck: false,
            fragment_bitmap: None,
        })
    }

    fn assert_treemap_only_contains_target_rows(map: &RowAddrTreeMap, target_rows: &[u64]) {
        for addr in map.row_addrs().unwrap() {
            let row = u64::from(addr);
            assert!(
                target_rows.contains(&row),
                "unexpected out-of-scope row {row} (expected subset of {target_rows:?})"
            );
        }
    }

    #[rstest]
    #[case::physical_row_addr(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_scoped_loader_restricts_shared_index_to_fragment_scope(
        #[case] enable_stable_row_ids: bool,
    ) {
        let batch = record_batch!(
            ("id", Int32, (0..12).collect::<Vec<_>>()),
            (
                "col",
                Utf8,
                vec![
                    // Fragment 0
                    Some("other_only"),
                    Some("shared"),
                    None,
                    Some("other_extra"),
                    // Fragment 1 (target fragment)
                    Some("target_only"),
                    Some("shared"),
                    None,
                    Some("keep"),
                    // Fragment 2
                    Some("other_only"),
                    None,
                    Some("shared"),
                    Some("keep"),
                ]
            ),
            (
                "other",
                Int32,
                vec![
                    // Fragment 0
                    Some(1),
                    Some(2),
                    Some(1),
                    None,
                    // Fragment 1 (target fragment)
                    Some(1),
                    Some(2),
                    Some(1),
                    None,
                    // Fragment 2
                    Some(1),
                    Some(2),
                    Some(1),
                    None,
                ]
            ),
            (
                "zm",
                Int32,
                vec![
                    // Fragment 0
                    Some(10),
                    Some(10),
                    None,
                    Some(10),
                    // Fragment 1 (target fragment)
                    Some(20),
                    Some(20),
                    None,
                    Some(25),
                    // Fragment 2
                    Some(30),
                    Some(30),
                    None,
                    Some(30),
                ]
            )
        )
        .unwrap();

        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 3);

        dataset
            .create_index(
                &["col"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["other"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let zm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::to_value(ZoneMapIndexBuilderParams::new(4)).unwrap());
        dataset
            .create_index(&["zm"], IndexType::ZoneMap, None, &zm_params, true)
            .await
            .unwrap();

        for idx_name in ["col_idx", "other_idx", "zm_idx"] {
            let indices = dataset.load_indices_by_name(idx_name).await.unwrap();
            assert_eq!(indices.len(), 1);
            assert_eq!(
                indices[0].fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([0u32, 1, 2])
            );
        }

        let target_frag = dataset.fragments()[1].clone();
        let target_frag_id = target_frag.id as u32;
        assert_eq!(target_frag_id, 1);
        let scope = RoaringBitmap::from_iter([target_frag_id]);
        let target_row =
            |offset: u32| u64::from(RowAddress::new_from_parts(target_frag_id, offset));
        let target_rows = [target_row(0), target_row(1), target_row(2), target_row(3)];

        let zm_eq = |val: i32| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "zm".to_string(),
                index_name: "zm_idx".to_string(),
                index_type: "ZoneMap".to_string(),
                query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(val)))),
                needs_recheck: true,
                fragment_bitmap: None,
            })
        };
        let full_scope_loader = ScopedScalarIndexLoader::for_expr(
            &zm_eq(20),
            &dataset,
            Some(dataset.fragment_bitmap().as_ref()),
            None,
        )
        .await
        .unwrap();
        let full_loaded = full_scope_loader
            .load_index("zm", "zm_idx", &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            full_loaded
                .as_any()
                .downcast_ref::<super::FragmentScopedScalarIndex>()
                .is_none()
        );

        // Exercise a loader configured to clip leaf masks to the target fragment.
        let loader = ScopedScalarIndexLoader::for_expr(&zm_eq(20), &dataset, Some(&scope), None)
            .await
            .unwrap();
        let scoped_loaded = loader
            .load_index("zm", "zm_idx", &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            scoped_loaded
                .as_any()
                .downcast_ref::<super::FragmentScopedScalarIndex>()
                .is_some()
        );

        // ZoneMap always emits physical row addresses regardless of `enable_stable_row_ids`.
        // Verify address-domain leaves collapse out-of-fragment hits on BOTH modes.
        let col_eq =
            |val: &str| btree_eq_expr("col", "col_idx", ScalarValue::Utf8(Some(val.to_string())));
        let other_eq =
            |val: i32| btree_eq_expr("other", "other_idx", ScalarValue::Int32(Some(val)));

        let zm_out_of_scope_and =
            ScalarIndexExpr::And(Box::new(zm_eq(30)), Box::new(col_eq("shared")));
        let res = zm_out_of_scope_and
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(!res.is_exact());
        assert!(res.is_at_most());
        assert_eq!(res.upper, RowAddrMask::allow_nothing());

        // ZoneMap does not populate `null_rows()` on value predicates (`zm = 30`), while
        // Fragment 1 has `zm = NULL` at `target_row(2)`: out-of-scope `AtMost` must stay
        // non-exact so `Not(zm = 30)` never falsely claims all rows are exact matches.
        let not_zm_out_of_scope = ScalarIndexExpr::Not(Box::new(zm_eq(30)));
        let not_zm_res = not_zm_out_of_scope
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(!not_zm_res.is_exact());

        let zm_is_null = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "zm".to_string(),
            index_name: "zm_idx".to_string(),
            index_type: "ZoneMap".to_string(),
            query: Arc::new(SargableQuery::IsNull()),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let zm_is_not_null = ScalarIndexExpr::Not(Box::new(zm_is_null));
        let res = zm_is_not_null
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(res.is_exact());
        assert_eq!(res.domain, MaskDomain::RowAddress);
        assert_eq!(
            res.lower,
            RowAddrMask::from_block(RowAddrTreeMap::from_iter([target_row(2)]))
        );

        let zm_pos_or = ScalarIndexExpr::Or(Box::new(zm_eq(20)), Box::new(zm_eq(30)));
        let res = zm_pos_or
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(res.domain, MaskDomain::RowAddress);
        assert_eq!(
            res.upper,
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(target_rows))
        );

        // Directly verify `restrict_search_result_to_fragments` restricts both `selected` and
        // `nulls`, preserving Kleene 3VL under `!` and retaining `AtMost` / `AtLeast` bounds.
        let mixed_selected = RowAddrTreeMap::from_iter([
            u64::from(RowAddress::new_from_parts(0, 1)),
            u64::from(RowAddress::new_from_parts(1, 0)),
            u64::from(RowAddress::new_from_parts(2, 3)),
        ]);
        let mixed_nulls = RowAddrTreeMap::from_iter([
            u64::from(RowAddress::new_from_parts(0, 2)),
            u64::from(RowAddress::new_from_parts(1, 2)),
            u64::from(RowAddress::new_from_parts(2, 1)),
        ]);
        let SearchResult::Exact(restricted_set) = super::restrict_search_result_to_fragments(
            SearchResult::Exact(NullableRowAddrSet::new(
                mixed_selected.clone(),
                mixed_nulls.clone(),
            )),
            &scope,
        ) else {
            panic!("expected Exact search result");
        };
        let restricted =
            NullableIndexExprResult::exact(NullableRowAddrMask::AllowList(restricted_set));
        assert!(restricted.is_exact());
        assert_eq!(
            restricted.lower,
            NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter([target_row(0)]),
                RowAddrTreeMap::from_iter([target_row(2)]),
            ))
        );
        let negated = !restricted;
        let NullableRowAddrMask::BlockList(neg_set) = &negated.lower else {
            panic!("expected BlockList, got {:?}", negated.lower);
        };
        assert_eq!(
            neg_set.null_rows(),
            &RowAddrTreeMap::from_iter([target_row(2)])
        );
        assert_treemap_only_contains_target_rows(neg_set.selected_rows(), &target_rows);
        assert!(!negated.lower.selected(target_row(0)));
        assert!(negated.lower.selected(target_row(1)));
        assert!(!negated.lower.selected(target_row(2)));
        assert!(negated.lower.selected(target_row(3)));

        let other_frag_addrs = RowAddrTreeMap::from_iter([
            u64::from(RowAddress::new_from_parts(0, 0)),
            u64::from(RowAddress::new_from_parts(2, 1)),
        ]);
        let restricted_at_most = super::restrict_search_result_to_fragments(
            SearchResult::AtMost(NullableRowAddrSet::new(
                other_frag_addrs,
                RowAddrTreeMap::new(),
            )),
            &scope,
        );
        assert!(matches!(
            restricted_at_most,
            SearchResult::AtMost(set) if set.selected_rows().is_empty() && set.null_rows().is_empty()
        ));

        let SearchResult::AtLeast(at_least_set) = super::restrict_search_result_to_fragments(
            SearchResult::AtLeast(NullableRowAddrSet::new(mixed_selected, mixed_nulls)),
            &scope,
        ) else {
            panic!("expected AtLeast search result");
        };
        let neg_at_least =
            !NullableIndexExprResult::at_least(NullableRowAddrMask::AllowList(at_least_set));
        assert!(!neg_at_least.is_exact());
        assert_eq!(neg_at_least.lower, NullableRowAddrMask::allow_nothing());
        assert!(!neg_at_least.upper.selected(target_row(0)));
        assert!(neg_at_least.upper.selected(target_row(1)));
        assert!(neg_at_least.upper.selected(target_row(3)));

        // On non-stable datasets BTree uses native row-ID domain (v0, where row IDs are physical
        // addresses), and on stable-row-ID datasets it uses native row-address domain (v1).
        // Verify BOTH modes bound physical-address hits to `scope` while preserving native domain!
        let expected_btree_domain = if enable_stable_row_ids {
            MaskDomain::RowAddress
        } else {
            MaskDomain::RowId
        };

        let pos_and = ScalarIndexExpr::And(Box::new(col_eq("shared")), Box::new(other_eq(2)));
        let res = pos_and
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(res.is_exact());
        assert_eq!(res.domain, expected_btree_domain);
        assert_eq!(
            res.lower,
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([target_row(1)]))
        );

        let out_of_scope_and =
            ScalarIndexExpr::And(Box::new(col_eq("other_only")), Box::new(other_eq(1)));
        let res = out_of_scope_and
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(res.is_exact());
        assert_eq!(res.domain, expected_btree_domain);
        assert_eq!(res.lower, RowAddrMask::allow_nothing());

        let pos_or = ScalarIndexExpr::Or(
            Box::new(col_eq("target_only")),
            Box::new(col_eq("other_only")),
        );
        let res = pos_or
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(res.is_exact());
        assert_eq!(res.domain, expected_btree_domain);
        assert_eq!(
            res.lower,
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([target_row(0)]))
        );

        let not_other = ScalarIndexExpr::Not(Box::new(col_eq("other_only")));
        let nullable_not_other = not_other
            .evaluate_nullable(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(nullable_not_other.is_exact());
        assert_eq!(nullable_not_other.domain, expected_btree_domain);
        let NullableRowAddrMask::BlockList(set) = &nullable_not_other.lower else {
            panic!("expected BlockList, got {:?}", nullable_not_other.lower);
        };
        assert_eq!(set.null_rows(), &RowAddrTreeMap::from_iter([target_row(2)]));
        assert_treemap_only_contains_target_rows(set.selected_rows(), &target_rows);
        assert!(nullable_not_other.lower.selected(target_row(0)));
        assert!(nullable_not_other.lower.selected(target_row(1)));
        assert!(!nullable_not_other.lower.selected(target_row(2)));
        assert!(nullable_not_other.lower.selected(target_row(3)));

        let dropped_not_other = not_other
            .evaluate(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(dropped_not_other.is_exact());
        assert_eq!(dropped_not_other.domain, expected_btree_domain);
        assert_eq!(
            dropped_not_other.lower,
            RowAddrMask::from_block(RowAddrTreeMap::from_iter([target_row(2)]))
        );

        let not_target = ScalarIndexExpr::Not(Box::new(col_eq("target_only")));
        let nullable_not_target = not_target
            .evaluate_nullable(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(nullable_not_target.is_exact());
        assert_eq!(nullable_not_target.domain, expected_btree_domain);
        let NullableRowAddrMask::BlockList(set) = &nullable_not_target.lower else {
            panic!("expected BlockList, got {:?}", nullable_not_target.lower);
        };
        assert_eq!(set.null_rows(), &RowAddrTreeMap::from_iter([target_row(2)]));
        assert_treemap_only_contains_target_rows(set.selected_rows(), &target_rows);
        assert!(!nullable_not_target.lower.selected(target_row(0)));
        assert!(nullable_not_target.lower.selected(target_row(1)));
        assert!(!nullable_not_target.lower.selected(target_row(2)));
        assert!(nullable_not_target.lower.selected(target_row(3)));

        let compound_not = ScalarIndexExpr::Not(Box::new(ScalarIndexExpr::And(
            Box::new(col_eq("target_only")),
            Box::new(other_eq(1)),
        )));
        let nullable_compound = compound_not
            .evaluate_nullable(&loader, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(nullable_compound.is_exact());
        assert_eq!(nullable_compound.domain, expected_btree_domain);
        let NullableRowAddrMask::BlockList(set) = &nullable_compound.lower else {
            panic!("expected BlockList, got {:?}", nullable_compound.lower);
        };
        assert_eq!(set.null_rows(), &RowAddrTreeMap::from_iter([target_row(2)]));
        assert_treemap_only_contains_target_rows(set.selected_rows(), &target_rows);
        assert!(!nullable_compound.lower.selected(target_row(0)));
        assert!(nullable_compound.lower.selected(target_row(1)));
        assert!(!nullable_compound.lower.selected(target_row(2)));
        assert!(nullable_compound.lower.selected(target_row(3)));

        // ScalarIndexExec with_fragment_scope restricts address-domain ZoneMap output on BOTH modes.
        let exec = ScalarIndexExec::new(
            Arc::new(dataset.clone()),
            ScalarIndexExpr::Or(
                Box::new(ScalarIndexExpr::And(
                    Box::new(zm_eq(20)),
                    Box::new(zm_eq(20)),
                )),
                Box::new(zm_eq(30)),
            ),
            IndexExprResultWireFormat::TwoMask,
        )
        .with_fragment_scope(scope.clone());
        let exec_batches = exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let (exec_result, covered_frags) = IndexExprResult::deserialize(&exec_batches[0]).unwrap();
        assert_eq!(covered_frags, scope);
        assert_eq!(
            exec_result.upper,
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(target_rows))
        );

        // End-to-end fragment-scoped scan verifying SQL 3VL results on both BTree and ZoneMap.
        let scan_cases: &[(&str, &[i32])] = &[
            ("col = 'shared' AND other = 2", &[5]),
            ("col = 'other_only' AND other = 1", &[]),
            ("col = 'target_only' OR col = 'other_only'", &[4]),
            ("NOT (col = 'other_only')", &[4, 5, 7]),
            ("NOT (col = 'target_only')", &[5, 7]),
            ("NOT (col = 'other_only') AND other = 1", &[4]),
            ("NOT (col = 'target_only' AND other = 1)", &[5, 7]),
            ("zm = 20 AND other = 1", &[4]),
            ("zm = 30 AND other = 1", &[]),
            ("zm = 20 OR zm = 30", &[4, 5]),
            ("zm IS NULL", &[6]),
            ("zm IS NOT NULL", &[4, 5, 7]),
        ];
        for (filter, expected_ids) in scan_cases {
            let mut scanner = dataset.scan();
            scanner
                .with_fragments(vec![target_frag.clone()])
                .project(&["id"])
                .unwrap()
                .filter(filter)
                .unwrap();
            let plan = scanner.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{filter}: {plan}");
            let batch = scanner.try_into_batch().await.unwrap();
            let mut actual = batch["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .to_vec();
            actual.sort_unstable();
            assert_eq!(
                actual, *expected_ids,
                "filter={filter}, enable_stable_row_ids={enable_stable_row_ids}"
            );
        }
    }

    #[tokio::test]
    async fn test_fragments_covered_by_index_query_deduplicates_repeated_leaves() {
        let batch = record_batch!(
            ("a", Int32, (0..12).collect::<Vec<_>>()),
            ("b", Int32, (0..12).collect::<Vec<_>>()),
            ("c", Int32, (0..12).collect::<Vec<_>>())
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 3);

        let params = ScalarIndexParams::default();
        dataset
            .create_index_builder(&["a"], IndexType::BTree, &params)
            .fragments(vec![0, 1])
            .await
            .unwrap();
        dataset
            .create_index_builder(&["b"], IndexType::BTree, &params)
            .fragments(vec![1, 2])
            .await
            .unwrap();
        dataset
            .create_index(&["c"], IndexType::BTree, None, &params, true)
            .await
            .unwrap();

        let make_branch = |i: i32| {
            let a = btree_eq_expr("a", "a_idx", ScalarValue::Int32(Some(i)));
            let b = btree_eq_expr("b", "b_idx", ScalarValue::Int32(Some(i)));
            let c = btree_eq_expr("c", "c_idx", ScalarValue::Int32(Some(i)));
            ScalarIndexExpr::And(
                Box::new(a),
                Box::new(ScalarIndexExpr::Or(
                    Box::new(ScalarIndexExpr::Not(Box::new(b))),
                    Box::new(c),
                )),
            )
        };

        let mut expr = make_branch(0);
        for i in 1..256 {
            expr = ScalarIndexExpr::Or(Box::new(expr), Box::new(make_branch(i)));
        }

        // 256 branches * 3 leaves = 768 leaves, deduplicated to 3 unique keys in first-seen order.
        assert_eq!(
            ScalarIndexExec::unique_index_searches(&expr)
                .into_iter()
                .map(|search| (search.column.as_str(), search.index_name.as_str()))
                .collect::<Vec<_>>(),
            vec![("a", "a_idx"), ("b", "b_idx"), ("c", "c_idx")]
        );
        let covered = ScalarIndexExec::fragments_covered_by_index_query(&expr, &dataset)
            .await
            .unwrap();
        assert_eq!(covered, RoaringBitmap::from_iter([1u32]));

        // Missing index must still report an error even after repeated valid leaves.
        let missing = ScalarIndexExpr::And(
            Box::new(expr),
            Box::new(btree_eq_expr(
                "a",
                "missing_idx",
                ScalarValue::Int32(Some(0)),
            )),
        );
        let err = ScalarIndexExec::fragments_covered_by_index_query(&missing, &dataset)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("missing_idx"), "{err}");
    }

    #[tokio::test]
    async fn map_index_address_filter_handles_full_blocklist_and_oob_fail_closed() {
        use crate::dataset::WriteParams;

        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_dataset_with_params(
                tmp.as_str(),
                FragmentCount::from(3),
                FragmentRowCount::from(4),
                Some(WriteParams {
                    max_rows_per_file: 4,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset.delete("id IN (1, 5)").await.unwrap();
        let dataset = Arc::new(dataset);
        // Only fragments 0 and 1 are covered; fragment 2 is unindexed.
        let fragment_bitmap: RoaringBitmap = [0u32, 1].into_iter().collect();
        let mut overlay = RowAddrTreeMap::new();
        overlay.insert(u64::from(RowAddress::new_from_parts(0, 2)));
        let state = super::AddressFilterState::new(
            dataset.clone(),
            fragment_bitmap,
            Some(RowAddrMask::from_block(overlay)),
        )
        .await
        .unwrap();

        // 1. AllowList with `Full` entry (fragment 0) + `Partial` (fragment 1)
        // + out-of-scope fragment 2 + retired fragment 99.
        let mut allow = RowAddrTreeMap::new();
        allow.insert_fragment(0);
        allow.insert(u64::from(RowAddress::new_from_parts(1, 0)));
        allow.insert(u64::from(RowAddress::new_from_parts(1, 1))); // deleted
        allow.insert(u64::from(RowAddress::new_from_parts(2, 0))); // unindexed
        allow.insert(u64::from(RowAddress::new_from_parts(99, 0))); // retired
        let filtered = state
            .filter_mask(RowAddrMask::AllowList(allow))
            .await
            .unwrap();
        let got: Vec<u64> = filtered.row_addrs().unwrap().map(u64::from).collect();
        assert_eq!(
            got,
            vec![
                u64::from(RowAddress::new_from_parts(0, 0)),
                // (0, 1) deleted, (0, 2) overlay-blocked
                u64::from(RowAddress::new_from_parts(0, 3)),
                u64::from(RowAddress::new_from_parts(1, 0)),
            ]
        );

        // 2. BlockList fallback: block (0, 3) and full fragment 1.
        let mut block = RowAddrTreeMap::new();
        block.insert(u64::from(RowAddress::new_from_parts(0, 3)));
        block.insert_fragment(1);
        let filtered_block = state
            .filter_mask(RowAddrMask::BlockList(block))
            .await
            .unwrap();
        let got_block: Vec<u64> = filtered_block.row_addrs().unwrap().map(u64::from).collect();
        assert_eq!(got_block, vec![u64::from(RowAddress::new_from_parts(0, 0))]);

        // 3. Fail-closed OOB hit on a covered live fragment must return Err
        // (both in the fast Partial path and in the Full fallback path).
        let mut oob_fast = RowAddrTreeMap::new();
        oob_fast.insert(u64::from(RowAddress::new_from_parts(0, 99)));
        let err = state
            .filter_mask(RowAddrMask::AllowList(oob_fast))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("physical_offset=99"),
            "expected fail-closed OOB error, got: {err}"
        );

        let mut oob_fallback = RowAddrTreeMap::new();
        oob_fallback.insert_fragment(0);
        oob_fallback.insert(u64::from(RowAddress::new_from_parts(1, 77)));
        let err = state
            .filter_mask(RowAddrMask::AllowList(oob_fallback))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("physical_offset=77"),
            "expected fail-closed OOB error in fallback path, got: {err}"
        );

        // 4. `with_new_children` preserves RowAddress output schema and overlay block.
        let dummy = Arc::new(lance_datafusion::exec::OneShotExec::from_batch(
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![arrow_schema::Field::new(
                    "id",
                    arrow_schema::DataType::Int32,
                    false,
                )])),
                vec![Arc::new(arrow_array::Int32Array::from(vec![0]))],
            )
            .unwrap(),
        ));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            MapIndexExec::new(dataset, "id".into(), "id_idx".into(), dummy.clone())
                .with_row_addr_output(),
        );
        assert_eq!(plan.schema().field(0).name(), lance_core::ROW_ADDR);
        let rebuilt = plan
            .replace_children(
                vec![dummy],
                datafusion::physical_plan::ReplaceChildrenOptions::new(
                    datafusion::physical_plan::ChildrenPropertiesMode::Recompute,
                ),
            )
            .unwrap();
        assert_eq!(rebuilt.schema().field(0).name(), lance_core::ROW_ADDR);
    }

    fn metric_usize(plan: &dyn ExecutionPlan, name: &str) -> usize {
        plan.metrics()
            .and_then(|m| m.sum_by_name(name))
            .map(|v| v.as_usize())
            .unwrap_or(0)
    }

    fn parse_analyze_plan_metric<'a>(
        analyzed: &'a str,
        node_substring: &str,
        metric_name: &str,
    ) -> &'a str {
        let line = analyzed
            .lines()
            .find(|line| line.contains(node_substring))
            .unwrap_or_else(|| {
                panic!("missing {node_substring} line in analyze_plan:\n{analyzed}")
            });
        let prefix = format!("{metric_name}=");
        let rest = line
            .split(&prefix)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {metric_name}= on line: {line}"));
        rest.split([',', ']']).next().unwrap().trim()
    }

    #[tokio::test]
    async fn test_scalar_index_exec_analyze_plan_reports_cold_vs_warm_io_metrics() {
        use crate::dataset::builder::DatasetBuilder;
        use crate::session::Session;
        use lance_datafusion::utils::{
            BYTES_READ_METRIC, INDEX_CACHE_HITS_METRIC, INDEX_CACHE_MISSES_METRIC, IOPS_METRIC,
            REQUESTS_METRIC,
        };

        let test_dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(10),
                FragmentRowCount::from(1000),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["ordered"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        // Reopen with a fresh cache so the first query is strictly cold and the
        // second identical query is fully cache-resident.
        let session = Arc::new(Session::new(
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            Default::default(),
        ));
        let reopened = Arc::new(
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(session)
                .load()
                .await
                .unwrap(),
        );

        let cold_plan = reopened
            .scan()
            .filter("ordered >= 100 AND ordered < 5000")
            .unwrap()
            .analyze_plan()
            .await
            .unwrap();
        assert_ne!(
            parse_analyze_plan_metric(&cold_plan, "ScalarIndexQuery", "bytes_read"),
            "0",
            "cold BTree ScalarIndexQuery must report non-zero bytes_read:\n{cold_plan}"
        );
        assert_ne!(
            parse_analyze_plan_metric(&cold_plan, "ScalarIndexQuery", "iops"),
            "0",
            "cold BTree ScalarIndexQuery must report non-zero iops:\n{cold_plan}"
        );
        assert_ne!(
            parse_analyze_plan_metric(&cold_plan, "ScalarIndexQuery", "requests"),
            "0",
            "cold BTree ScalarIndexQuery must report non-zero requests:\n{cold_plan}"
        );

        let warm_plan = reopened
            .scan()
            .filter("ordered >= 100 AND ordered < 5000")
            .unwrap()
            .analyze_plan()
            .await
            .unwrap();
        assert_eq!(
            parse_analyze_plan_metric(&warm_plan, "ScalarIndexQuery", "bytes_read"),
            "0",
            "warm cache-resident BTree ScalarIndexQuery must report 0 bytes_read:\n{warm_plan}"
        );
        assert_eq!(
            parse_analyze_plan_metric(&warm_plan, "ScalarIndexQuery", "iops"),
            "0",
            "warm cache-resident BTree ScalarIndexQuery must report 0 iops:\n{warm_plan}"
        );
        assert_eq!(
            parse_analyze_plan_metric(&warm_plan, "ScalarIndexQuery", "requests"),
            "0",
            "warm cache-resident BTree ScalarIndexQuery must report 0 requests:\n{warm_plan}"
        );

        // Also assert direct ScalarIndexExec metric counters on a fresh cold session.
        let fresh_session = Arc::new(Session::new(
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            Default::default(),
        ));
        let fresh_ds = Arc::new(
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(fresh_session)
                .load()
                .await
                .unwrap(),
        );
        let expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::UInt64(Some(100))),
                Bound::Excluded(ScalarValue::UInt64(Some(5000))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let cold_exec = ScalarIndexExec::new(
            fresh_ds.clone(),
            expr.clone(),
            IndexExprResultWireFormat::TwoMask,
        );
        let _ = cold_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(metric_usize(&cold_exec, BYTES_READ_METRIC) > 0);
        assert!(metric_usize(&cold_exec, IOPS_METRIC) > 0);
        assert!(metric_usize(&cold_exec, REQUESTS_METRIC) > 0);
        assert!(metric_usize(&cold_exec, INDEX_CACHE_MISSES_METRIC) > 0);

        let warm_exec = ScalarIndexExec::new(fresh_ds, expr, IndexExprResultWireFormat::TwoMask);
        let _ = warm_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(metric_usize(&warm_exec, BYTES_READ_METRIC), 0);
        assert_eq!(metric_usize(&warm_exec, IOPS_METRIC), 0);
        assert_eq!(metric_usize(&warm_exec, REQUESTS_METRIC), 0);
        assert!(metric_usize(&warm_exec, INDEX_CACHE_HITS_METRIC) > 0);
    }

    #[tokio::test]
    async fn test_materialize_map_and_bitmap_scalar_index_cold_vs_warm_io_metrics() {
        use crate::dataset::builder::DatasetBuilder;
        use crate::session::Session;
        use lance_datafusion::utils::{BYTES_READ_METRIC, IOPS_METRIC, REQUESTS_METRIC};

        let test_dir = TempStrDir::default();
        let categories: Vec<i32> = (0..1000).map(|i| i % 8).collect();
        let ordered: Vec<u64> = (0..1000).collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("ordered", Arc::new(UInt64Array::from(ordered)) as ArrayRef),
            (
                "category",
                Arc::new(Int32Array::from(categories)) as ArrayRef,
            ),
        ])
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            test_dir.as_str(),
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["ordered"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["category"],
                IndexType::Bitmap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                true,
            )
            .await
            .unwrap();

        // 1. MaterializeIndexExec cold vs warm on BTree
        let mat_ds = Arc::new(
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    64 * 1024 * 1024,
                    Default::default(),
                )))
                .load()
                .await
                .unwrap(),
        );
        let btree_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::UInt64(Some(10))),
                Bound::Excluded(ScalarValue::UInt64(Some(200))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let mat_cold = MaterializeIndexExec::new(
            mat_ds.clone(),
            btree_expr.clone(),
            mat_ds.fragments().clone(),
        );
        let batches = mat_cold
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 190);
        assert!(metric_usize(&mat_cold, BYTES_READ_METRIC) > 0);
        assert!(metric_usize(&mat_cold, IOPS_METRIC) > 0);
        assert!(metric_usize(&mat_cold, REQUESTS_METRIC) > 0);

        let mat_warm =
            MaterializeIndexExec::new(mat_ds.clone(), btree_expr, mat_ds.fragments().clone());
        let _ = mat_warm
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(metric_usize(&mat_warm, BYTES_READ_METRIC), 0);
        assert_eq!(metric_usize(&mat_warm, IOPS_METRIC), 0);
        assert_eq!(metric_usize(&mat_warm, REQUESTS_METRIC), 0);

        // 2. Sibling scalar index (Bitmap) cold vs warm on ScalarIndexExec
        let bmp_ds = Arc::new(
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    64 * 1024 * 1024,
                    Default::default(),
                )))
                .load()
                .await
                .unwrap(),
        );
        let bmp_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "category".to_string(),
            index_name: "category_idx".to_string(),
            index_type: "Bitmap".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(3)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let bmp_cold = ScalarIndexExec::new(
            bmp_ds.clone(),
            bmp_expr.clone(),
            IndexExprResultWireFormat::TwoMask,
        );
        let _ = bmp_cold
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(metric_usize(&bmp_cold, BYTES_READ_METRIC) > 0);
        assert!(metric_usize(&bmp_cold, IOPS_METRIC) > 0);
        assert!(metric_usize(&bmp_cold, REQUESTS_METRIC) > 0);

        let bmp_warm = ScalarIndexExec::new(bmp_ds, bmp_expr, IndexExprResultWireFormat::TwoMask);
        let _ = bmp_warm
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(metric_usize(&bmp_warm, BYTES_READ_METRIC), 0);
        assert_eq!(metric_usize(&bmp_warm, IOPS_METRIC), 0);
        assert_eq!(metric_usize(&bmp_warm, REQUESTS_METRIC), 0);

        // 3. MapIndexExec cold vs warm (exercises lazy stream FlushIoGuard)
        let map_ds = Arc::new(
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    64 * 1024 * 1024,
                    Default::default(),
                )))
                .load()
                .await
                .unwrap(),
        );
        let probe_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![arrow_schema::Field::new(
                "ordered",
                arrow_schema::DataType::UInt64,
                false,
            )])),
            vec![Arc::new(UInt64Array::from(vec![5u64, 50, 500]))],
        )
        .unwrap();
        let map_cold = MapIndexExec::new(
            map_ds.clone(),
            "ordered".into(),
            "ordered_idx".into(),
            Arc::new(OneShotExec::from_batch(probe_batch.clone())),
        );
        let _ = map_cold
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(metric_usize(&map_cold, BYTES_READ_METRIC) > 0);
        assert!(metric_usize(&map_cold, IOPS_METRIC) > 0);
        assert!(metric_usize(&map_cold, REQUESTS_METRIC) > 0);

        let map_warm = MapIndexExec::new(
            map_ds,
            "ordered".into(),
            "ordered_idx".into(),
            Arc::new(OneShotExec::from_batch(probe_batch)),
        );
        let _ = map_warm
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(metric_usize(&map_warm, BYTES_READ_METRIC), 0);
        assert_eq!(metric_usize(&map_warm, IOPS_METRIC), 0);
        assert_eq!(metric_usize(&map_warm, REQUESTS_METRIC), 0);
    }

    #[tokio::test]
    async fn test_scalar_index_exec_concurrent_btree_io_isolation() {
        use crate::dataset::builder::DatasetBuilder;
        use crate::session::Session;
        use lance_datafusion::utils::{BYTES_READ_METRIC, IOPS_METRIC};

        let test_dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(10),
                FragmentRowCount::from(2000),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["ordered"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        let shared_ds = Arc::new(
            DatasetBuilder::from_uri(test_dir.as_str())
                .with_session(Arc::new(Session::new(
                    64 * 1024 * 1024,
                    64 * 1024 * 1024,
                    Default::default(),
                )))
                .load()
                .await
                .unwrap(),
        );

        let make_exec = |lo: u64, hi: u64| {
            ScalarIndexExec::new(
                shared_ds.clone(),
                ScalarIndexExpr::Query(ScalarIndexSearch {
                    column: "ordered".to_string(),
                    index_name: "ordered_idx".to_string(),
                    index_type: "BTree".to_string(),
                    query: Arc::new(SargableQuery::Range(
                        Bound::Included(ScalarValue::UInt64(Some(lo))),
                        Bound::Excluded(ScalarValue::UInt64(Some(hi))),
                    )),
                    needs_recheck: false,
                    fragment_bitmap: None,
                }),
                IndexExprResultWireFormat::TwoMask,
            )
        };

        let exec_a = make_exec(0, 100);
        let exec_b = make_exec(19_000, 19_100);
        let (res_a, res_b) = tokio::join!(
            async {
                exec_a
                    .execute(0, Arc::new(TaskContext::default()))
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap()
            },
            async {
                exec_b
                    .execute(0, Arc::new(TaskContext::default()))
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap()
            },
        );
        assert_eq!(res_a.len(), 1);
        assert_eq!(res_b.len(), 1);
        let bytes_a_before = metric_usize(&exec_a, BYTES_READ_METRIC);
        let bytes_b_before = metric_usize(&exec_b, BYTES_READ_METRIC);
        let iops_a_before = metric_usize(&exec_a, IOPS_METRIC);
        let iops_b_before = metric_usize(&exec_b, IOPS_METRIC);
        assert!(bytes_a_before > 0 && bytes_b_before > 0);
        assert!(iops_a_before > 0 && iops_b_before > 0);

        // A third query on a disjoint cold page reuses the cached page reader.
        // Its I/O must attribute strictly to exec_c and never leak into exec_a/exec_b.
        let exec_c = make_exec(9_000, 9_100);
        let _ = exec_c
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(metric_usize(&exec_c, BYTES_READ_METRIC) > 0);
        assert!(metric_usize(&exec_c, IOPS_METRIC) > 0);
        assert_eq!(metric_usize(&exec_a, BYTES_READ_METRIC), bytes_a_before);
        assert_eq!(metric_usize(&exec_b, BYTES_READ_METRIC), bytes_b_before);
        assert_eq!(metric_usize(&exec_a, IOPS_METRIC), iops_a_before);
        assert_eq!(metric_usize(&exec_b, IOPS_METRIC), iops_b_before);
    }

    #[tokio::test]
    async fn test_scalar_index_cost_gate_broad_selective_compound_and_not() {
        use super::{ScalarIndexCostGate, ScalarIndexPruneOutcome};
        use crate::index::DatasetIndexExt;
        use arrow_array::{FixedSizeBinaryArray, Int32Array};
        use lance_index::IndexType;
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::ScalarIndexParams;
        use lance_index::scalar::expression::ScalarIndexSearch;
        use std::ops::Bound;

        // 25_000 rows (7 BTree pages > TINY_INDEX_MAX_PAGES=4, >1.7 MiB peak)
        // with an indexed BTree column `broad` (0..25_000), indexed Bitmap column
        // `tag` (0..1000, so `tag = 5` is 0.1% selective), and a 512 B payload column so
        // wide projections (~13 MB) diverge sharply from narrow projections (100 KB).
        let num_rows = 25_000i32;
        let payload_bytes = vec![7u8; (num_rows as usize) * 512];
        let payload = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            (0..num_rows as usize).map(|i| Some(&payload_bytes[i * 512..(i + 1) * 512])),
            512,
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![
            arrow_schema::Field::new("broad", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new("tag", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new(
                "payload",
                arrow_schema::DataType::FixedSizeBinary(512),
                false,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_rows)),
                Arc::new(Int32Array::from_iter_values(
                    (0..num_rows).map(|i| i % 1000),
                )),
                Arc::new(payload),
            ],
        )
        .unwrap();
        let tmp = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            tmp.as_str(),
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["broad"],
                IndexType::Scalar,
                Some("broad_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["tag"],
                IndexType::Bitmap,
                Some("tag_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let metrics = NoOpMetricsCollector;

        let broad_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "broad".into(),
            index_name: "broad_idx".into(),
            index_type: "BTREE".into(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(0))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let tag_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "tag".into(),
            index_name: "tag_idx".into(),
            index_type: "BITMAP".into(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(5)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        // 1. Broad predicate on narrow projection (`broad` only) must be declined by cost gate.
        let narrow_gate = ScalarIndexCostGate::for_dataset(
            &dataset,
            &["broad".to_string()],
            None,
            None,
            false,
            false,
            1,
            false,
            false,
        );
        let outcome_broad = super::prune_scalar_index_expr_by_cost(
            &broad_expr,
            dataset.as_ref(),
            &narrow_gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(outcome_broad, ScalarIndexPruneOutcome::DropAll),
            "95% broad predicate on narrow scan must decline, got: {outcome_broad:?}"
        );

        // Executing ScalarIndexExec with the narrow gate emits the exact declined sentinel.
        let exec = ScalarIndexExec::new(
            dataset.clone(),
            broad_expr.clone(),
            IndexExprResultWireFormat::ThreeVariant,
        )
        .with_cost_gate(Some(narrow_gate.clone()));
        let batches: Vec<RecordBatch> = exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let (decoded, frags) = IndexExprResult::deserialize(&batches[0]).unwrap();
        assert!(!decoded.is_exact());
        assert_eq!(decoded.upper, RowAddrMask::all_rows());
        assert!(frags.is_empty());

        // 2. Selective predicate (`tag = 5`, 0.1%) with wide payload projection is KEPT.
        let wide_gate = ScalarIndexCostGate::for_dataset(
            &dataset,
            &[
                "tag".to_string(),
                "broad".to_string(),
                "payload".to_string(),
            ],
            None,
            None,
            false,
            false,
            1,
            false,
            false,
        );
        let outcome_sel = super::prune_scalar_index_expr_by_cost(
            &tag_expr,
            dataset.as_ref(),
            &wide_gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(outcome_sel, ScalarIndexPruneOutcome::KeepAll),
            "0.1% selective predicate on 4 KiB payload must keep index, got: {outcome_sel:?}"
        );

        // 3. Compound `AND(broad >= 100, tag = 5)` on wide projection prunes ONLY the broad leaf
        //    and keeps the selective `tag = 5` leaf with `downgraded_to_at_most = true`.
        let and_expr =
            ScalarIndexExpr::And(Box::new(broad_expr.clone()), Box::new(tag_expr.clone()));
        let outcome_and = super::prune_scalar_index_expr_by_cost(
            &and_expr,
            dataset.as_ref(),
            &wide_gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                outcome_and,
                ScalarIndexPruneOutcome::Pruned {
                    expr: ScalarIndexExpr::Query(ref q),
                    downgraded_to_at_most: true,
                } if q.column == "tag"
            ),
            "compound AND should prune broad leaf and retain selective tag leaf, got: {outcome_and:?}"
        );

        // 4. `NOT(broad >= 50)`: count-only gate on wide projection keeps index; narrow SELECT declines!
        let not_expr = ScalarIndexExpr::Not(Box::new(broad_expr.clone()));
        let count_gate = ScalarIndexCostGate::for_dataset(
            &dataset,
            &["broad".to_string(), "payload".to_string()],
            None,
            None,
            true,
            false,
            1,
            false,
            false,
        );
        let outcome_not_count = super::prune_scalar_index_expr_by_cost(
            &not_expr,
            dataset.as_ref(),
            &count_gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(outcome_not_count, ScalarIndexPruneOutcome::KeepAll),
            "COUNT(*) NOT(broad>=50) must keep index, got: {outcome_not_count:?}"
        );

        let outcome_not_select = super::prune_scalar_index_expr_by_cost(
            &not_expr,
            dataset.as_ref(),
            &narrow_gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(outcome_not_select, ScalarIndexPruneOutcome::DropAll),
            "SELECT NOT(broad>=50) on narrow projection must decline, got: {outcome_not_select:?}"
        );
    }

    #[tokio::test]
    async fn test_fragment_scoped_btree_uses_segment_wide_physical_search_peak() {
        use super::{ScalarIndexCostGate, ScalarIndexPruneOutcome, ScopedScalarIndexLoader};
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::ScalarIndexParams;
        use lance_index::scalar::expression::ScalarIndexSearch;
        use std::ops::Bound;

        // 10 fragments x 4_096 rows = 40_960 rows in ONE single-segment BTree index.
        // Scoped PE owns only 1 fragment (4_096 rows), yet `BTreeIndex::search`
        // materializes all 10 pages (~40_960 rows * 10 B = ~409_600 B) before restriction.
        let tmp = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(10),
                FragmentRowCount::from(4_096),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        let expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "id".into(),
            index_name: "id_idx".into(),
            index_type: "BTREE".into(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(0))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let single_frag: RoaringBitmap = [0u32].into_iter().collect();
        let loader = ScopedScalarIndexLoader::for_expr(&expr, &dataset, Some(&single_frag), None)
            .await
            .unwrap();
        let mut gate = ScalarIndexCostGate::for_dataset(
            &dataset,
            &["id".to_string()],
            Some(&single_frag),
            Some(&single_frag),
            false,
            false,
            1,
            false,
            false,
        );
        // Set cap above single-fragment search peak (~41 KB + range) yet below
        // full-segment physical search peak (~409 KB).
        gate.working_set_cap_bytes = 200_000;
        let _ = dataset.io_stats_incremental();
        let outcome =
            super::prune_scalar_index_expr_by_cost(&expr, &loader, &gate, &NoOpMetricsCollector)
                .await
                .unwrap();
        let prune_io = dataset.io_stats_incremental();
        assert!(
            matches!(outcome, ScalarIndexPruneOutcome::DropAll),
            "fragment-scoped BTree must charge full-segment physical search_peak_bytes, got: {outcome:?}"
        );
        // Opening + cost estimation must read only metadata/lookup, NEVER stream BTree payload pages.
        let loaded = loader
            .load_index("id", "id_idx", &NoOpMetricsCollector)
            .await
            .unwrap();
        let _ = dataset.io_stats_incremental();
        let _ = loaded.calculate_included_frags().await.unwrap();
        let full_payload_io = dataset.io_stats_incremental();
        assert!(
            prune_io.read_bytes < full_payload_io.read_bytes / 4,
            "scoped BTree cost gate must not stream payload pages: prune_io={prune_io:?}, full_payload_io={full_payload_io:?}"
        );

        // Once the segment is already resident in the execution-scoped cache, re-evaluating
        // the cost gate must perform zero storage I/O.
        let cache = super::OpenedScalarIndexCache::default();
        let cached_loader = ScopedScalarIndexLoader::for_expr_with_cache(
            &expr,
            &dataset,
            Some(&single_frag),
            None,
            Some(&cache),
        )
        .await
        .unwrap();
        let _ = cached_loader
            .load_index("id", "id_idx", &NoOpMetricsCollector)
            .await
            .unwrap();
        let _ = dataset.io_stats_incremental();
        let cached_outcome = super::prune_scalar_index_expr_by_cost(
            &expr,
            &cached_loader,
            &gate,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let cached_io = dataset.io_stats_incremental();
        assert!(matches!(cached_outcome, ScalarIndexPruneOutcome::DropAll));
        assert_eq!(
            (cached_io.read_iops, cached_io.read_bytes),
            (0, 0),
            "cached scoped BTree cost gate must perform zero payload reads: {cached_io:?}"
        );
    }

    #[tokio::test]
    async fn test_scalar_index_cost_gate_compound_and_retains_compact_broad_bitmap() {
        use super::{ScalarIndexCostGate, ScalarIndexPruneOutcome};
        use crate::index::DatasetIndexExt;
        use arrow_array::Int32Array;
        use lance_index::IndexType;
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::ScalarIndexParams;
        use lance_index::scalar::expression::ScalarIndexSearch;

        // 100_000 rows: `zipf_tag` is 80% `0` (compact Bitmap posting, ~12 KB payload,
        // ~24 KB search_peak << working_set_cap, yet standalone range_bytes = 80k * 64 =
        // 5.12 MB > 1.5 MiB tiny guard and > 400 KB narrow scan); `uniform_tag` is 0.1% `7`.
        let num_rows = 100_000i32;
        let schema = Arc::new(Schema::new(vec![
            arrow_schema::Field::new("zipf_tag", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new("uniform_tag", arrow_schema::DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(
                    (0..num_rows).map(|i| if i % 10 < 8 { 0 } else { (i % 10) - 7 }),
                )),
                Arc::new(Int32Array::from_iter_values(
                    (0..num_rows).map(|i| i % 1000),
                )),
            ],
        )
        .unwrap();
        let tmp = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            tmp.as_str(),
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["zipf_tag"],
                IndexType::Bitmap,
                Some("zipf_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["uniform_tag"],
                IndexType::Bitmap,
                Some("uniform_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let metrics = NoOpMetricsCollector;

        let zipf_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "zipf_tag".into(),
            index_name: "zipf_idx".into(),
            index_type: "BITMAP".into(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(0)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let uniform_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "uniform_tag".into(),
            index_name: "uniform_idx".into(),
            index_type: "BITMAP".into(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(7)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let mut gate = ScalarIndexCostGate::for_dataset(
            &dataset,
            &["zipf_tag".to_string(), "uniform_tag".to_string()],
            None,
            None,
            false,
            false,
            1,
            false,
            false,
        );
        // Cap at 2 MiB: standalone `zipf_tag = 0` (~5.12 MiB range_bytes) exceeds cap
        // and declines, while `AND(zipf_tag = 0, uniform_tag = 7)` intersects the small
        // ~12 KB RoaringBitmap inside ScalarIndexExec (total peak ~30 KiB << 2 MiB)
        // and keeps both leaves to avoid rechecking `zipf_tag` from data files.
        gate.working_set_cap_bytes = 2 << 20;

        let standalone =
            super::prune_scalar_index_expr_by_cost(&zipf_expr, dataset.as_ref(), &gate, &metrics)
                .await
                .unwrap();
        assert!(
            matches!(standalone, ScalarIndexPruneOutcome::DropAll),
            "standalone 80% zipf Bitmap must still decline when range expansion exceeds cap, got: {standalone:?}"
        );

        let and_expr =
            ScalarIndexExpr::And(Box::new(zipf_expr.clone()), Box::new(uniform_expr.clone()));
        let compound =
            super::prune_scalar_index_expr_by_cost(&and_expr, dataset.as_ref(), &gate, &metrics)
                .await
                .unwrap();
        assert!(
            matches!(compound, ScalarIndexPruneOutcome::KeepAll),
            "positive AND with selective conjunct must retain compact broad Bitmap leaf to avoid data recheck, got: {compound:?}"
        );

        // Under an ultra-tight cap that fits `uniform_tag = 7` alone but cannot also hold
        // `zipf_tag = 0`'s incremental `search_peak_bytes`, the hard working-set cap still
        // drops `zipf_tag = 0` and keeps only `uniform_tag = 7`.
        let uniform_dec = super::prune_node(
            &uniform_expr,
            dataset.as_ref(),
            &gate,
            &metrics,
            false,
            false,
            false,
        )
        .await
        .unwrap();
        let zipf_dec = super::prune_node(
            &zipf_expr,
            dataset.as_ref(),
            &gate,
            &metrics,
            false,
            false,
            false,
        )
        .await
        .unwrap();
        let (zipf_search_peak, _) = zipf_dec
            .declined_and_leaf
            .expect("declined compact zipf Bitmap must expose its search_peak_bytes");
        assert!(
            zipf_search_peak > 0,
            "zipf Bitmap search_peak_bytes must be non-zero"
        );
        let mut ultra_tight = gate.clone();
        ultra_tight.working_set_cap_bytes = uniform_dec
            .peak_bytes
            .saturating_add(zipf_search_peak)
            .saturating_sub(1);
        let capped = super::prune_scalar_index_expr_by_cost(
            &and_expr,
            dataset.as_ref(),
            &ultra_tight,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                capped,
                ScalarIndexPruneOutcome::Pruned {
                    expr: ScalarIndexExpr::Query(ref q),
                    downgraded_to_at_most: true,
                } if q.column == "uniform_tag"
            ),
            "hard working_set_cap_bytes must still drop compact leaf when search_peak exceeds cap, got: {capped:?}"
        );

        // Regression guard (Step 2B r2 Finding #2):
        // A negated conjunct (`NOT(uniform_tag = 999_999)`) produces a `BlockList`
        // matching all rows and MUST NOT be treated as a selective positive output
        // bound that retains a declined broad leaf (`zipf_tag = 0`).
        let absent_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "uniform_tag".into(),
            index_name: "uniform_idx".into(),
            index_type: "BITMAP".into(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(999_999)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let not_absent_expr = ScalarIndexExpr::Not(Box::new(absent_expr));
        let not_and_broad = ScalarIndexExpr::And(
            Box::new(not_absent_expr.clone()),
            Box::new(zipf_expr.clone()),
        );
        let pruned_not_and = super::prune_scalar_index_expr_by_cost(
            &not_and_broad,
            dataset.as_ref(),
            &gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                pruned_not_and,
                ScalarIndexPruneOutcome::Pruned {
                    expr: ScalarIndexExpr::Not(_),
                    downgraded_to_at_most: true,
                }
            ),
            "NOT(absent) AND broad_bitmap must NOT retain broad_bitmap, got: {pruned_not_and:?}"
        );

        // Under `atomic_subtree = true`, `NOT(absent) AND broad_bitmap` must decline
        // completely rather than partially retaining `broad_bitmap`.
        let mut atomic_gate = gate.clone();
        atomic_gate.atomic_subtree = true;
        let atomic_not_and = super::prune_scalar_index_expr_by_cost(
            &not_and_broad,
            dataset.as_ref(),
            &atomic_gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(atomic_not_and, ScalarIndexPruneOutcome::DropAll),
            "atomic NOT(absent) AND broad_bitmap must DropAll, got: {atomic_not_and:?}"
        );

        // An `OR(NOT(absent), selective)` also produces a `BlockList` and MUST NOT
        // trigger broad-leaf retention in an enclosing `AND`.
        let or_with_not =
            ScalarIndexExpr::Or(Box::new(not_absent_expr), Box::new(uniform_expr.clone()));
        let or_and_broad = ScalarIndexExpr::And(Box::new(or_with_not), Box::new(zipf_expr.clone()));
        let pruned_or_and = super::prune_scalar_index_expr_by_cost(
            &or_and_broad,
            dataset.as_ref(),
            &gate,
            &metrics,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                pruned_or_and,
                ScalarIndexPruneOutcome::Pruned {
                    expr: ScalarIndexExpr::Or(_, _),
                    downgraded_to_at_most: true,
                }
            ),
            "OR(NOT(absent), selective) AND broad_bitmap must NOT retain broad_bitmap, got: {pruned_or_and:?}"
        );
    }

    #[tokio::test]
    async fn test_scalar_index_cost_gate_track_nulls_budgets_absent_equality_without_not() {
        use super::{ScalarIndexCostGate, ScalarIndexPruneOutcome};
        use crate::index::DatasetIndexExt;
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::{SargableQuery, ScalarIndexParams};

        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, true)]));
        let values: Vec<Option<i32>> = (0..40_000)
            .map(|i| if i < 30_000 { None } else { Some(i % 10) })
            .collect();
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(values))]).unwrap();
        let tmp = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            tmp.as_str(),
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["v"],
                IndexType::BTree,
                Some("v_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        let absent_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "v".into(),
            index_name: "v_idx".into(),
            index_type: "BTREE".into(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(999)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let mut gate = ScalarIndexCostGate::for_dataset(
            &dataset,
            &["v".to_string()],
            None,
            None,
            false,
            false,
            1,
            false,
            false,
        );
        gate.working_set_cap_bytes = 64 * 1024;

        // Without `track_nulls` (ScalarIndexExec path), absent equality bypasses NULL pages
        // and stays KeepAll.
        let non_nullable = super::prune_scalar_index_expr_by_cost_with_null_tracking(
            &absent_expr,
            dataset.as_ref(),
            &gate,
            &NoOpMetricsCollector,
            false,
        )
        .await
        .unwrap();
        assert!(
            matches!(non_nullable, ScalarIndexPruneOutcome::KeepAll),
            "non-nullable absent equality should keep zero-match bypass, got: {non_nullable:?}"
        );

        // With `track_nulls = true` (cross-crate `prune_scalar_index_expr_by_cost` used by
        // NullableScalarIndexExec), NULL pages are budgeted and exceed the 64 KiB cap -> DropAll.
        let nullable = super::prune_scalar_index_expr_by_cost(
            &absent_expr,
            dataset.as_ref(),
            &gate,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(
            matches!(nullable, ScalarIndexPruneOutcome::DropAll),
            "track_nulls=true absent equality on NULL-heavy BTree must DropAll, got: {nullable:?}"
        );
    }

    #[test]
    fn test_eval_leaf_cost_streaming_allow_list_bounds_range_memory() {
        use super::ScalarIndexCostGate;
        use lance_index::scalar::InternalScalarIndexCostEstimate;
        // Simulates a compact 1.92 MiB 80%-selectivity Bitmap over 20M rows:
        // without `has_after_filter_limit`, `FilteredReadExec` streams the AllowList
        // via `physical_selection` / `PhysicalReadWindows`, so range memory is bounded
        // to `STREAMING_ALLOW_LIST_WINDOW_RUNS` (4 MiB) instead of 16M * 64 = 1 GiB.
        let est = InternalScalarIndexCostEstimate {
            read_pages: 1,
            total_pages: 1,
            postings_to_merge: 1,
            index_payload_bytes: 1_920_000,
            search_peak_bytes: 3_840_000,
            estimated_true_rows: 16_000_000,
            estimated_unknown_rows: 0,
            selectivity: 0.80,
        };
        let gate = ScalarIndexCostGate {
            for_count_only: false,
            has_after_filter_limit: false,
            atomic_subtree: false,
            under_not: false,
            scope_rows: 20_000_000,
            scope_fragments: 170,
            scope_deletion_runs: 170,
            uncovered_deletion_runs: 0,
            max_frag_deletion_runs: 1,
            estimated_scan_bytes: 20_000_000 * 40,
            working_set_cap_bytes: 64 << 20,
        };
        let admitted = super::eval_leaf_cost(&est, &gate, false, false);
        assert!(
            admitted.is_some(),
            "compact 80% Bitmap must be admitted when streaming AllowList without after-filter limit"
        );

        // With `has_after_filter_limit = true`, `plan_scan` expands ranges for limit
        // pushdown, so the 16M-run range budget exceeds 64 MiB and still declines.
        let mut limit_gate = gate.clone();
        limit_gate.has_after_filter_limit = true;
        assert!(
            super::eval_leaf_cost(&est, &limit_gate, false, false).is_none(),
            "with has_after_filter_limit=true, unstreamed AllowList must still decline"
        );

        // A heavy BTree whose `search_peak_bytes` itself exceeds 64 MiB must STILL decline.
        let heavy_btree = InternalScalarIndexCostEstimate {
            read_pages: 64,
            total_pages: 128,
            postings_to_merge: 64,
            index_payload_bytes: 80_000_000,
            search_peak_bytes: 160_000_000,
            estimated_true_rows: 10_000_000,
            estimated_unknown_rows: 0,
            selectivity: 0.50,
        };
        assert!(
            super::eval_leaf_cost(&heavy_btree, &gate, false, false).is_none(),
            "heavy BTree exceeding working_set_cap_bytes must still decline"
        );
    }

    #[test]
    fn test_realized_mask_exceeds_cap_accounts_for_cumulative_deletion_splits() {
        use lance_table::format::{DeletionFile, DeletionFileType, Fragment};

        // 16 indexed fragments of 1,048,576 rows each; dense contiguous bitmap matching
        // [0..524_288) per fragment; 262,144 scattered deletions per fragment under a
        // 16 MiB working-set cap (128 MiB cgroup). Post-deletion intersection produces
        // up to 4,194,304 disjoint live ranges across fragments (~128 MiB in two maps).
        let cap_bytes = 16u64 << 20;
        let mut frags_with_dels = Vec::with_capacity(16);
        let mut frags_no_dels = Vec::with_capacity(16);
        let mut applicable = RoaringBitmap::new();
        let mut allowed = RowAddrTreeMap::new();
        let half_frag: RoaringBitmap = (0u32..524_288).collect();
        for fid in 0u32..16 {
            applicable.insert(fid);
            allowed.insert_bitmap(fid, half_frag.clone());
            let mut f_del = Fragment::new(u64::from(fid));
            f_del.physical_rows = Some(1_048_576);
            f_del.deletion_file = Some(DeletionFile {
                read_version: 1,
                id: u64::from(fid),
                file_type: DeletionFileType::Array,
                num_deleted_rows: Some(262_144),
                base_id: None,
                path: None,
                inline: None,
            });
            frags_with_dels.push(f_del);

            let mut f_clean = Fragment::new(u64::from(fid));
            f_clean.physical_rows = Some(1_048_576);
            frags_no_dels.push(f_clean);
        }
        let mask = RowAddrMask::from_allowed(allowed);
        assert!(
            super::realized_mask_exceeds_working_set_cap(
                &frags_with_dels,
                &applicable,
                &mask,
                None,
                false,
                false,
                false,
                cap_bytes,
            ),
            "dense AllowList split by cumulative deletions must exceed 16 MiB cap and trigger streaming"
        );
        assert!(
            !super::realized_mask_exceeds_working_set_cap(
                &frags_no_dels,
                &applicable,
                &mask,
                None,
                false,
                false,
                false,
                cap_bytes,
            ),
            "dense AllowList with zero deletions has only 16 contiguous runs and must stay under cap"
        );

        // Fragmented physical_row_addr_prefilter (alternating rows across 8 x 2M
        // contiguous bitmap matches = 8,388,608 split runs) must also exceed a
        // 64 MiB cap so plan_scan cannot materialize unbounded range maps.
        let mut prefilter_frags = Vec::new();
        let mut prefilter_applicable = RoaringBitmap::new();
        let mut prefilter_allowed = RowAddrTreeMap::new();
        let mut alternating_prefilter = RowAddrTreeMap::new();
        for fid in 0..8u32 {
            prefilter_applicable.insert(fid);
            let mut bm = RoaringBitmap::new();
            bm.insert_range(0..2_097_152);
            prefilter_allowed.insert_bitmap(fid, bm);
            let pbm: RoaringBitmap = (0..2_097_152u32).step_by(2).collect();
            alternating_prefilter.insert_bitmap(fid, pbm);
            let mut f = Fragment::new(u64::from(fid));
            f.physical_rows = Some(2_097_152);
            prefilter_frags.push(f);
        }
        let prefilter_mask = RowAddrMask::from_allowed(prefilter_allowed);
        assert!(
            super::realized_mask_exceeds_working_set_cap(
                &prefilter_frags,
                &prefilter_applicable,
                &prefilter_mask,
                Some(&alternating_prefilter),
                false,
                false,
                false,
                64 * 1024 * 1024,
            ),
            "contiguous AllowList intersected with alternating physical prefilter must exceed 64 MiB cap"
        );
    }
}
