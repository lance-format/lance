// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Execute-time half of the count-from-mask category of aggregate pushdown.
//!
//! [`CountFromMaskExec`] computes a `COUNT(*)`-style aggregate's partial
//! state directly from index/manifest metadata, without scanning column
//! data. Conceptually:
//!
//! ```text
//! result = | fragments_allow ∩ optional_prefilter_mask − deletion_mask |
//! ```
//!
//! Its output schema matches what `AggregateExec(AggregateMode::Partial)`
//! would produce for the same `COUNT` aggregates, so a downstream
//! `AggregateExec(Final)` can combine the result unchanged.
//!
//! This is one of four categories of aggregate acceleration we plan to
//! support; the others (mask-to-answer, zone-aware, dimension-keyed) each
//! need additional plumbing — see the corresponding design issue.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, cast::AsArray, types::Int64Type};
use arrow_schema::{Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    Partitioning, PlanProperties, ReplaceChildrenOptions,
    execution_plan::{Boundedness, EmissionType},
    metrics::{ExecutionPlanMetricsSet, MetricsSet},
};
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::aggregate::AggregateFunctionExpr;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result, utils::deletion::DeletionVector};
use lance_datafusion::exec::OneShotExec;
use lance_select::{
    IndexExprResult, RowAddrMask, RowAddrSelection, result::IndexExprResultWireFormat,
};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use tracing::instrument;

use super::filtered_read::FilteredReadExec;
use super::scalar_index::{
    default_working_set_cap_bytes, finalize_to_row_addrs, realized_mask_exceeds_working_set_cap,
};
use super::utils::InstrumentedRecordBatchStreamAdapter;
use crate::Dataset;
use crate::dataset::fragment::FileFragment;

/// An execution node that computes a `COUNT(*)`-style aggregate from an
/// optional row-address mask supplied by an upstream scalar-index search,
/// combined with the dataset's deletion mask and an optional restriction to
/// a fragment subset.
///
/// The node returns one record batch with one row whose columns are the
/// partial-state representation of each `COUNT` in `aggregate_funcs` — i.e.
/// the same shape an `AggregateExec(Partial)` would emit.
#[derive(Debug)]
pub struct CountFromMaskExec {
    dataset: Arc<Dataset>,
    /// One per output column. Used only for `state_fields()` to build the
    /// output schema; the actual count is computed identically for all of
    /// them since every entry is a non-distinct `COUNT(<literal>)`.
    aggregate_funcs: Vec<Arc<AggregateFunctionExpr>>,
    /// Optional [`super::scalar_index::ScalarIndexExec`] producing the row-
    /// address mask to count.
    prefilter_input: Option<Arc<dyn ExecutionPlan>>,
    /// Restrict the count to this fragment subset. `None` means "every
    /// fragment in the dataset." The optimizer rule uses this to scope the
    /// pushdown branch of a partial-coverage split plan to the indexed
    /// fragments only — the uncovered fragments are handled by a parallel
    /// scan branch.
    restrict_to_fragments: Option<RoaringBitmap>,
    /// Dormant fallback scan plan (not in `children()`) executed only if the
    /// prefilter returns a non-exact mask (e.g. declined by the cost gate).
    fallback_scan: Option<Arc<dyn ExecutionPlan>>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl DisplayAs for CountFromMaskExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "CountFromMask")
            }
            DisplayFormatType::TreeRender => write!(f, "CountFromMask"),
        }
    }
}

impl CountFromMaskExec {
    /// Build a new node.
    ///
    /// `aggregate_funcs` must be a non-empty set of non-distinct `COUNT`
    /// aggregates (the optimizer rule guarantees this). `prefilter_input`,
    /// if present, must produce a single batch in the scalar-index result
    /// schema; that mask is intersected with the dataset's covered
    /// fragments and the active deletion mask.
    pub fn try_new(
        dataset: Arc<Dataset>,
        aggregate_funcs: Vec<Arc<AggregateFunctionExpr>>,
        prefilter_input: Option<Arc<dyn ExecutionPlan>>,
    ) -> Result<Self> {
        Self::try_new_restricted(dataset, aggregate_funcs, prefilter_input, None)
    }

    /// Like [`Self::try_new`] but scopes the count to a fragment subset
    /// rather than the whole dataset. The optimizer rule uses this for the
    /// pushdown branch of a partial-coverage split plan, so the count only
    /// covers the fragments the prefilter's index can answer for.
    pub fn try_new_restricted(
        dataset: Arc<Dataset>,
        aggregate_funcs: Vec<Arc<AggregateFunctionExpr>>,
        prefilter_input: Option<Arc<dyn ExecutionPlan>>,
        restrict_to_fragments: Option<RoaringBitmap>,
    ) -> Result<Self> {
        if aggregate_funcs.is_empty() {
            return Err(Error::invalid_input(
                "CountFromMaskExec requires at least one aggregate".to_string(),
            ));
        }

        let state_fields = aggregate_funcs
            .iter()
            .map(|agg| agg.state_fields())
            .collect::<datafusion::error::Result<Vec<_>>>()
            .map_err(|e| Error::invalid_input(e.to_string()))?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let state_fields_owned: Vec<arrow_schema::Field> =
            state_fields.iter().map(|f| f.as_ref().clone()).collect();
        let schema: SchemaRef = Arc::new(Schema::new(state_fields_owned));

        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));

        Ok(Self {
            dataset,
            aggregate_funcs,
            prefilter_input,
            restrict_to_fragments,
            fallback_scan: None,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    #[doc(hidden)]
    pub fn fallback_scan(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        self.fallback_scan.as_ref()
    }

    #[doc(hidden)]
    pub fn with_replaced_fallback_scan(
        &self,
        fallback_scan: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        if fallback_scan.schema().fields().len() != self.schema.fields().len() {
            return Err(Error::invalid_input(format!(
                "CountFromMaskExec fallback scan column count mismatch: expected {}, got {}",
                self.schema.fields().len(),
                fallback_scan.schema().fields().len()
            )));
        }
        Ok(Self {
            dataset: self.dataset.clone(),
            aggregate_funcs: self.aggregate_funcs.clone(),
            prefilter_input: self.prefilter_input.clone(),
            restrict_to_fragments: self.restrict_to_fragments.clone(),
            fallback_scan: Some(fallback_scan),
            schema: self.schema.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
        })
    }

    /// Drain the prefilter and return its raw [`IndexExprResult`] and covered fragments.
    async fn load_prefilter(
        prefilter_input: Arc<dyn ExecutionPlan>,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<(IndexExprResult, RoaringBitmap)> {
        let mut stream = prefilter_input.execute(0, context).map_err(Error::from)?;
        let batch = stream
            .try_next()
            .await
            .map_err(Error::from)?
            .ok_or_else(|| {
                Error::internal(
                    "CountFromMaskExec: prefilter input produced no batches".to_string(),
                )
            })?;
        // Drain any remaining batches so the upstream sees a clean shutdown.
        while stream.try_next().await.map_err(Error::from)?.is_some() {}

        IndexExprResult::deserialize(&batch)
    }

    async fn execute_fallback_scan(
        dataset: &Dataset,
        fallback: Arc<dyn ExecutionPlan>,
        result: IndexExprResult,
        applicable_fragments: RoaringBitmap,
        aggregate_funcs_len: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
        schema: SchemaRef,
    ) -> Result<RecordBatch> {
        // When the fallback is a local `AggregateExec(Partial) -> FilteredReadExec`
        // and we received a partial `AtMost` mask within the realized range budget,
        // narrow the local read using that `AtMost` mask; otherwise execute the
        // plain unindexed fallback scan directly.
        let plan_to_run = if !applicable_fragments.is_empty()
            && let Some(agg) = fallback.downcast_ref::<AggregateExec>()
            && agg.children().len() == 1
            && let Some(fr) = agg.children()[0].downcast_ref::<FilteredReadExec>()
            && fr.index_input().is_none()
            && fr.row_stream_input().is_none()
        {
            let finalized = finalize_to_row_addrs(dataset, result).await?;
            let scoped_frags = fr.options().load_selected_fragments(dataset).await?;
            let exceeds = realized_mask_exceeds_working_set_cap(
                scoped_frags.as_ref(),
                &applicable_fragments,
                &finalized.upper,
                fr.options().physical_row_addr_prefilter.as_deref(),
                fr.options().only_indexed_fragments,
                fr.options().scan_range_after_filter.is_some(),
                fr.options().with_deleted_rows,
                default_working_set_cap_bytes(1),
            );
            if !exceeds {
                let batch = finalized
                    .serialize(&applicable_fragments, IndexExprResultWireFormat::default())?;
                let one_shot: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(batch));
                let narrowed_fr: Arc<dyn ExecutionPlan> = Arc::new(FilteredReadExec::try_new(
                    fr.dataset().clone(),
                    fr.options().clone(),
                    Some(one_shot),
                )?);
                fallback
                    .clone()
                    .replace_children(
                        vec![narrowed_fr],
                        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                    )
                    .map_err(Error::from)?
            } else {
                fallback
            }
        } else {
            fallback
        };

        let num_partitions = plan_to_run.output_partitioning().partition_count().max(1);
        let mut totals = vec![0i64; aggregate_funcs_len];
        for partition in 0..num_partitions {
            let mut stream = plan_to_run
                .execute(partition, context.clone())
                .map_err(Error::from)?;
            while let Some(batch) = stream.try_next().await.map_err(Error::from)? {
                for (col_idx, total) in totals.iter_mut().enumerate() {
                    let arr = batch.column(col_idx).as_primitive::<Int64Type>();
                    for row in 0..arr.len() {
                        if !arr.is_null(row) {
                            *total += arr.value(row);
                        }
                    }
                }
            }
        }

        let arrays: Vec<Arc<dyn Array>> = totals
            .into_iter()
            .map(|c| Arc::new(Int64Array::from(vec![c])) as Arc<dyn Array>)
            .collect();
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    /// Count the rows selected by `mask`, looking up `Full`-marker fragments
    /// in the manifest so we never need to materialize a
    /// `RoaringBitmap::full()`.
    #[cfg(test)]
    fn count_from_mask(mask: &RowAddrMask, dataset: &Dataset) -> Result<i64> {
        let allow = mask.allow_list().ok_or_else(|| {
            Error::internal("CountFromMaskExec: combined mask is not an AllowList".to_string())
        })?;
        let frag_map: HashMap<u32, &Fragment> = dataset
            .fragments()
            .iter()
            .map(|f| (f.id as u32, f))
            .collect();
        let mut count = 0i64;
        for (frag_id, sel) in allow.iter() {
            match sel {
                RowAddrSelection::Full => {
                    // The fragment is in the allow list with no deletions
                    // touching it — its row count is the physical row count.
                    let frag = frag_map.get(frag_id).ok_or_else(|| {
                        Error::internal(format!(
                            "CountFromMaskExec: fragment {} not found in manifest",
                            frag_id
                        ))
                    })?;
                    let n = frag.physical_rows.ok_or_else(|| {
                        Error::internal(format!(
                            "CountFromMaskExec: physical_rows missing for fragment {}",
                            frag_id
                        ))
                    })?;
                    count += n as i64;
                }
                RowAddrSelection::Partial(bitmap) => {
                    count += bitmap.len() as i64;
                }
            }
        }
        Ok(count)
    }

    fn count_in_bounds(offsets: &RoaringBitmap, physical: u64) -> u64 {
        if physical == 0 || offsets.is_empty() {
            return 0;
        }
        if offsets.max().is_some_and(|max| u64::from(max) < physical) {
            return offsets.len();
        }
        match u32::try_from(physical) {
            Ok(end) => offsets.range_cardinality(..end),
            Err(_) => offsets.len(),
        }
    }

    fn count_dv_in_bounds(dv: &DeletionVector, physical: u64) -> u64 {
        match dv {
            DeletionVector::NoDeletions => 0,
            DeletionVector::Bitmap(bm) => Self::count_in_bounds(bm, physical),
            DeletionVector::Set(set) => {
                if physical > u64::from(u32::MAX) {
                    set.len() as u64
                } else {
                    set.iter().filter(|&&off| u64::from(off) < physical).count() as u64
                }
            }
        }
    }

    fn count_live_in_selection(
        offsets: &RoaringBitmap,
        physical: u64,
        dv: Option<&DeletionVector>,
    ) -> u64 {
        let valid = Self::count_in_bounds(offsets, physical);
        if valid == 0 {
            return 0;
        }
        match dv {
            None | Some(DeletionVector::NoDeletions) => valid,
            Some(DeletionVector::Bitmap(bm)) => {
                if offsets.max().is_some_and(|max| u64::from(max) < physical) {
                    valid - offsets.intersection_len(bm)
                } else if let Ok(end) = u32::try_from(physical) {
                    let mut clipped = offsets.clone();
                    clipped.remove_range(end..);
                    clipped.len() - clipped.intersection_len(bm)
                } else {
                    valid - offsets.intersection_len(bm)
                }
            }
            Some(DeletionVector::Set(set)) => {
                if (offsets.len() as usize) <= set.len() {
                    offsets
                        .iter()
                        .take_while(|&off| u64::from(off) < physical)
                        .filter(|off| !set.contains(off))
                        .count() as u64
                } else {
                    let deleted_in_sel = set
                        .iter()
                        .filter(|&&off| u64::from(off) < physical && offsets.contains(off))
                        .count() as u64;
                    valid - deleted_in_sel
                }
            }
        }
    }

    /// Live (non-deleted) row count of the covered fragments, from fragment
    /// metadata. Used for an unfiltered stable-row-id count.
    async fn count_live_rows(dataset: &Dataset, fragments_covered: &RoaringBitmap) -> Result<i64> {
        let frags = dataset
            .load_file_fragments()
            .await?
            .into_iter()
            .filter(|f| fragments_covered.contains(f.id() as u32));
        let counts = stream::iter(frags)
            .map(|f| async move { f.count_rows(None).await })
            .buffer_unordered(dataset.table_state.storage.as_ref().io_parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        Ok(counts.iter().sum::<usize>() as i64)
    }

    async fn count_fragment_live_rows(
        dataset: Arc<Dataset>,
        frag: Fragment,
        physical: u64,
        safe_metadata: bool,
    ) -> Result<u64> {
        let Some(deletion_file) = frag.deletion_file.as_ref() else {
            return Ok(physical);
        };
        if safe_metadata && let Some(deleted) = deletion_file.num_deleted_rows {
            return physical.checked_sub(deleted as u64).ok_or_else(|| {
                Error::internal(format!(
                    "fragment {} has more deleted rows than physical rows",
                    frag.id
                ))
            });
        }
        let dv = FileFragment::new(dataset, frag)
            .get_deletion_vector()
            .await?;
        let deleted = dv
            .as_deref()
            .map_or(0, |dv| Self::count_dv_in_bounds(dv, physical));
        Ok(physical - deleted)
    }

    #[instrument(name = "count_from_mask", skip_all, level = "debug")]
    async fn do_execute(
        dataset: Arc<Dataset>,
        aggregate_funcs_len: usize,
        prefilter_input: Option<Arc<dyn ExecutionPlan>>,
        restrict_to_fragments: Option<RoaringBitmap>,
        fallback_scan: Option<Arc<dyn ExecutionPlan>>,
        context: Arc<datafusion::execution::context::TaskContext>,
        schema: SchemaRef,
    ) -> Result<RecordBatch> {
        let prefilter = match prefilter_input {
            None => None,
            Some(input) => {
                let (result, applicable_fragments) =
                    Self::load_prefilter(input, context.clone()).await?;
                if !result.is_exact() {
                    if let Some(fallback) = fallback_scan {
                        return Self::execute_fallback_scan(
                            &dataset,
                            fallback,
                            result,
                            applicable_fragments,
                            aggregate_funcs_len,
                            context,
                            schema,
                        )
                        .await;
                    }
                    return Err(Error::invalid_input(
                        "CountFromMaskExec requires an exact mask",
                    ));
                }
                Some(finalize_to_row_addrs(&dataset, result).await?.lower)
            }
        };

        let count = Self::count_rows(dataset, prefilter, restrict_to_fragments).await?;
        // Every aggregate is the same non-distinct COUNT shape — emit the
        // count once per output column.
        let arrays: Vec<Arc<dyn Array>> = (0..aggregate_funcs_len)
            .map(|_| Arc::new(Int64Array::from(vec![count])) as Arc<dyn Array>)
            .collect();
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    async fn count_rows(
        dataset: Arc<Dataset>,
        prefilter: Option<RowAddrMask>,
        restrict_to_fragments: Option<RoaringBitmap>,
    ) -> Result<i64> {
        let (metadata_count, fragments_covered, has_unique_fragment_ids) = {
            let dataset_fragments = dataset.load_fragment_bitmap().await?;
            let has_unique_fragment_ids =
                dataset_fragments.len() == dataset.count_fragments() as u64;
            // ScalarIndexExec serializes physical addresses in both row-id modes.
            // A block list also selects fragments absent from the map.
            if let Some(RowAddrMask::AllowList(rows)) = &prefilter {
                // Historic manifests may contain duplicate physical IDs. Their count
                // intersection chooses the last descriptor while find_fragment can
                // choose the first. Keep the existing reader for these manifests.
                let safe_metadata =
                    dataset.manifest.writer_version.is_some() && has_unique_fragment_ids;
                let ids: Vec<u64> = rows.iter().map(|(&id, _)| u64::from(id)).collect();
                let fragments = dataset.load_fragments(&ids).await?;
                let mut metadata_count = 0;
                let mut remaining = RoaringBitmap::new();
                for ((&id, selection), fragment) in rows.iter().zip(fragments) {
                    if restrict_to_fragments
                        .as_ref()
                        .is_some_and(|scope| !scope.contains(id))
                        || matches!(selection, RowAddrSelection::Partial(offsets) if offsets.is_empty())
                    {
                        continue;
                    }
                    let Some(fragment) = fragment else {
                        continue;
                    };
                    // Old manifests can have untrusted physical lengths. Retain the existing
                    // intersection when either the physical length or live count is unknown.
                    if safe_metadata
                        && let Some(n) = fragment.physical_rows
                        && (matches!(selection, RowAddrSelection::Full)
                            || matches!(selection, RowAddrSelection::Partial(offsets)
                                if n == 0 || u32::try_from(n - 1).is_ok_and(|last| offsets.contains_range(0..=last))))
                    {
                        let deleted = fragment
                            .deletion_file
                            .as_ref()
                            .map_or(Some(0), |d| d.num_deleted_rows);
                        if let Some(deleted) = deleted {
                            let live = n.checked_sub(deleted).ok_or_else(|| {
                                Error::internal(format!(
                                    "fragment {id} has more deleted rows than physical rows"
                                ))
                            })?;
                            metadata_count += live as i64;
                            continue;
                        }
                    }
                    remaining.insert(id);
                }
                if remaining.is_empty() {
                    return Ok(metadata_count);
                }
                (metadata_count, remaining, has_unique_fragment_ids)
            } else {
                (
                    0,
                    match restrict_to_fragments {
                        Some(restrict) => dataset_fragments.as_ref() & &restrict,
                        None => dataset_fragments.into_owned(),
                    },
                    has_unique_fragment_ids,
                )
            }
        };
        let remaining = Self::count_in_fragments(
            dataset,
            prefilter,
            fragments_covered,
            has_unique_fragment_ids,
        )
        .await?;
        Ok(metadata_count + remaining)
    }

    async fn count_in_fragments(
        dataset: Arc<Dataset>,
        prefilter: Option<RowAddrMask>,
        fragments_covered: RoaringBitmap,
        has_unique_fragment_ids: bool,
    ) -> Result<i64> {
        // Unfiltered stable-row-id counts keep the existing metadata path;
        // non-SRID unfiltered counts deduplicate historic duplicate fragment
        // IDs by keeping the last descriptor (matching `frag_map` below).
        if prefilter.is_none() && dataset.manifest.uses_stable_row_ids() {
            return Self::count_live_rows(&dataset, &fragments_covered).await;
        }

        // `prefilter` (a `ScalarIndexExec`-produced mask) is always in physical
        // row-address domain in both SRID and non-SRID modes. Live physical
        // slots are in 1-to-1 bijection with live rows, so counting directly in
        // physical address space avoids loading `RowIdSequence`s or building a
        // full-table bitmap universe.
        let fragments = dataset.load_all_fragments().await?;
        let frag_map: HashMap<u32, &Fragment> =
            fragments.iter().map(|f| (f.id as u32, f)).collect();
        let safe_metadata = dataset.manifest.writer_version.is_some() && has_unique_fragment_ids;
        let io_parallelism = dataset.table_state.storage.as_ref().io_parallelism();

        let mut work = Vec::with_capacity(fragments_covered.len() as usize);
        for frag_id in fragments_covered.iter() {
            let frag = frag_map.get(&frag_id).ok_or_else(|| {
                Error::internal(format!(
                    "CountFromMaskExec: fragment {} not in manifest",
                    frag_id
                ))
            })?;
            let physical = frag.physical_rows.ok_or_else(|| {
                Error::internal(format!(
                    "CountFromMaskExec: physical_rows missing for fragment {}",
                    frag_id
                ))
            })? as u64;
            work.push((frag_id, (*frag).clone(), physical));
        }

        let prefilter = prefilter.map(Arc::new);
        let counts: Vec<u64> = stream::iter(work)
            .map(|(frag_id, frag, physical)| {
                let dataset = dataset.clone();
                let prefilter = prefilter.clone();
                async move {
                    match prefilter.as_deref() {
                        None => {
                            Self::count_fragment_live_rows(dataset, frag, physical, safe_metadata)
                                .await
                        }
                        Some(RowAddrMask::AllowList(rows)) => match rows.get(&frag_id) {
                            None => Ok(0),
                            Some(RowAddrSelection::Full) => {
                                Self::count_fragment_live_rows(
                                    dataset,
                                    frag,
                                    physical,
                                    safe_metadata,
                                )
                                .await
                            }
                            Some(RowAddrSelection::Partial(offsets)) => {
                                if offsets.is_empty() {
                                    return Ok(0);
                                }
                                if frag.deletion_file.is_none() {
                                    return Ok(Self::count_in_bounds(offsets, physical));
                                }
                                let dv = FileFragment::new(dataset, frag)
                                    .get_deletion_vector()
                                    .await?;
                                Ok(Self::count_live_in_selection(
                                    offsets,
                                    physical,
                                    dv.as_deref(),
                                ))
                            }
                        },
                        Some(RowAddrMask::BlockList(blocked)) => match blocked.get(&frag_id) {
                            Some(RowAddrSelection::Full) => Ok(0),
                            None => {
                                Self::count_fragment_live_rows(
                                    dataset,
                                    frag,
                                    physical,
                                    safe_metadata,
                                )
                                .await
                            }
                            Some(RowAddrSelection::Partial(b_offsets)) => {
                                if frag.deletion_file.is_none() {
                                    return Ok(
                                        physical - Self::count_in_bounds(b_offsets, physical)
                                    );
                                }
                                let dv = FileFragment::new(dataset, frag)
                                    .get_deletion_vector()
                                    .await?;
                                let deleted = dv
                                    .as_deref()
                                    .map_or(0, |dv| Self::count_dv_in_bounds(dv, physical));
                                let live = physical - deleted;
                                let blocked_live = Self::count_live_in_selection(
                                    b_offsets,
                                    physical,
                                    dv.as_deref(),
                                );
                                Ok(live - blocked_live)
                            }
                        },
                    }
                }
            })
            .buffer_unordered(io_parallelism)
            .try_collect()
            .await?;

        Ok(counts.into_iter().sum::<u64>() as i64)
    }
}

impl ExecutionPlan for CountFromMaskExec {
    fn name(&self) -> &str {
        "CountFromMaskExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        match &self.prefilter_input {
            Some(input) => vec![input],
            None => vec![],
        }
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        apply_expression_roots(
            self.aggregate_funcs
                .iter()
                .flat_map(|aggregate_func| aggregate_func.expressions()),
            f,
        )
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        let prefilter_input = match children.len() {
            0 => None,
            1 => Some(children.into_iter().next().unwrap()),
            n => {
                return Err(datafusion::error::DataFusionError::Internal(format!(
                    "CountFromMaskExec accepts 0 or 1 children, got {}",
                    n
                )));
            }
        };
        Ok(Arc::new(Self {
            dataset: self.dataset.clone(),
            aggregate_funcs: self.aggregate_funcs.clone(),
            prefilter_input,
            restrict_to_fragments: self.restrict_to_fragments.clone(),
            fallback_scan: self.fallback_scan.clone(),
            schema: self.schema.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> datafusion::error::Result<datafusion::physical_plan::SendableRecordBatchStream> {
        let schema = self.schema.clone();
        let batch_fut = Self::do_execute(
            self.dataset.clone(),
            self.aggregate_funcs.len(),
            self.prefilter_input.clone(),
            self.restrict_to_fragments.clone(),
            self.fallback_scan.clone(),
            context,
            schema.clone(),
        );
        let stream = futures::stream::iter(vec![batch_fut])
            .then(|fut| async move { fut.await.map_err(|err| err.into()) })
            .boxed();
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            schema,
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
            num_rows: datafusion::common::stats::Precision::Exact(1),
            ..datafusion::physical_plan::Statistics::new_unknown(&self.schema)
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

#[cfg(test)]
mod tests {
    use std::{ops::Bound, sync::Arc};

    use arrow::datatypes::{Int64Type, UInt64Type};
    use datafusion::common::DFSchema;
    use datafusion::execution::TaskContext;
    use datafusion::functions_aggregate;
    use datafusion::logical_expr::lit;
    use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion::physical_expr::execution_props::ExecutionProps;
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::scalar::ScalarValue;
    use futures::TryStreamExt;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::exec::OneShotExec;
    use lance_datagen::gen_batch;
    use lance_index::IndexType;
    use lance_index::scalar::{
        SargableQuery, ScalarIndexParams,
        expression::{ScalarIndexExpr, ScalarIndexSearch},
    };
    use lance_select::result::IndexExprResultWireFormat;
    use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap};

    use super::*;
    use crate::Dataset;
    use crate::index::DatasetIndexExt;
    use crate::io::exec::scalar_index::ScalarIndexExec;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use datafusion_physical_expr::aggregate::LoweredAggregateBuilder;

    /// Build an `AggregateFunctionExpr` matching `COUNT(*)`.
    fn count_star_expr(input_schema: &SchemaRef) -> Arc<AggregateFunctionExpr> {
        let expr = functions_aggregate::count::count(lit(1));
        let df_schema = DFSchema::try_from(input_schema.as_ref().clone()).unwrap();
        LoweredAggregateBuilder::new(
            &expr,
            &df_schema,
            input_schema.as_ref(),
            &ExecutionProps::default(),
            &PhysicalPlanningContext::default(),
        )
        .with_name(expr.schema_name().to_string())
        .with_human_display(expr.human_display().to_string())
        .build()
        .unwrap()
        .aggregate
    }

    struct Fixture {
        dataset: Arc<Dataset>,
        _tmp: TempStrDir,
    }

    /// 4 fragments × 10 rows, ascending `ordered` column with a BTree index.
    async fn make_fixture() -> Fixture {
        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(4),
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
        Fixture {
            dataset: Arc::new(dataset),
            _tmp: tmp,
        }
    }

    fn input_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![arrow_schema::Field::new(
            "ordered",
            arrow_schema::DataType::UInt64,
            false,
        )]))
    }

    async fn run(plan: CountFromMaskExec) -> i64 {
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::PrimitiveArray<Int64Type>>()
            .expect("count partial state should be Int64")
            .value(0)
    }

    #[tokio::test]
    async fn try_new_rejects_empty_aggregate_funcs() {
        let fixture = make_fixture().await;
        let err = CountFromMaskExec::try_new(fixture.dataset, vec![], None).unwrap_err();
        assert!(err.to_string().contains("at least one aggregate"), "{err}");
    }

    #[tokio::test]
    async fn count_from_mask_mixes_full_and_partial() {
        // Synthesize an AllowList containing one Full-marker fragment and
        // one Partial bitmap; verify the Full fragment falls back to
        // physical_rows from the manifest and Partial falls back to
        // bitmap.len().
        let fixture = make_fixture().await;
        let mut tm = RowAddrTreeMap::new();
        // Fragment 0: full (10 physical rows).
        tm.insert_fragment(0);
        // Fragment 1: partial with explicit row addrs.
        let row_addr_for = |frag_id: u32, offset: u32| ((frag_id as u64) << 32) | offset as u64;
        tm.insert(row_addr_for(1, 0));
        tm.insert(row_addr_for(1, 1));
        tm.insert(row_addr_for(1, 2));

        let mask = RowAddrMask::AllowList(tm);
        let count = CountFromMaskExec::count_from_mask(&mask, fixture.dataset.as_ref()).unwrap();
        assert_eq!(count, 10 + 3);
    }

    #[tokio::test]
    async fn execute_count_no_prefilter() {
        let fixture = make_fixture().await;
        let schema = input_schema();
        let plan = CountFromMaskExec::try_new(
            fixture.dataset.clone(),
            vec![count_star_expr(&schema)],
            None,
        )
        .unwrap();
        let count = run(plan).await;
        assert_eq!(count, 40); // 4 fragments × 10 rows
    }

    #[tokio::test]
    async fn execute_count_with_allow_list_prefilter() {
        let fixture = make_fixture().await;
        let schema = input_schema();

        // `ordered < 25` matches 25 rows across the four fragments.
        let prefilter_expr = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::UInt64(Some(25))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let prefilter: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
            fixture.dataset.clone(),
            prefilter_expr,
            IndexExprResultWireFormat::default(),
        ));

        let plan = CountFromMaskExec::try_new(
            fixture.dataset.clone(),
            vec![count_star_expr(&schema)],
            Some(prefilter),
        )
        .unwrap();
        let count = run(plan).await;
        assert_eq!(count, 25);
    }

    #[tokio::test]
    async fn execute_count_with_block_list_prefilter() {
        let fixture = make_fixture().await;
        let schema = input_schema();

        // NOT(ordered < 25) is a block list of those 25 rows — 40 − 25 = 15.
        let prefilter_expr =
            ScalarIndexExpr::Not(Box::new(ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "ordered".to_string(),
                index_name: "ordered_idx".to_string(),
                index_type: "BTree".to_string(),
                query: Arc::new(SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::UInt64(Some(25))),
                )),
                needs_recheck: false,
                fragment_bitmap: None,
            })));
        let prefilter: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
            fixture.dataset.clone(),
            prefilter_expr,
            IndexExprResultWireFormat::default(),
        ));

        let plan = CountFromMaskExec::try_new(
            fixture.dataset.clone(),
            vec![count_star_expr(&schema)],
            Some(prefilter),
        )
        .unwrap();
        let count = run(plan).await;
        assert_eq!(count, 15);
    }

    #[tokio::test]
    async fn execute_count_respects_deletions() {
        let fixture = make_fixture().await;
        let mut dataset = (*fixture.dataset).clone();
        // Delete the first ten rows of the dataset (which live in fragment 0).
        dataset.delete("ordered < 10").await.unwrap();
        let dataset = Arc::new(dataset);

        let schema = input_schema();
        let plan =
            CountFromMaskExec::try_new(dataset, vec![count_star_expr(&schema)], None).unwrap();
        let count = run(plan).await;
        assert_eq!(count, 30);
    }

    #[tokio::test]
    async fn count_stable_addresses_after_rewrite() {
        use crate::dataset::{
            WriteParams,
            optimize::{CompactionOptions, compact_files},
        };

        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset_with_params(
                tmp.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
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
        dataset.delete("ordered IN (0, 10, 20, 30)").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 128,
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        let physical_id = dataset.fragments()[0].id as u32;
        assert!(physical_id >= 4);
        dataset.delete("ordered IN (3, 23)").await.unwrap();
        let dataset = Arc::new(dataset);
        // Physical fragment 0 no longer owns any rows. The BTree predates compaction.
        for (bound, scope, expected) in [(7, Some(physical_id), 5), (7, Some(0), 0), (40, None, 34)]
        {
            let query = ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "ordered".into(),
                index_name: "ordered_idx".into(),
                index_type: "BTree".into(),
                query: Arc::new(SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::UInt64(Some(bound))),
                )),
                needs_recheck: false,
                fragment_bitmap: None,
            });
            let input =
                ScalarIndexExec::new(dataset.clone(), query, IndexExprResultWireFormat::default());
            let plan = CountFromMaskExec::try_new_restricted(
                dataset.clone(),
                vec![count_star_expr(&input_schema())],
                Some(Arc::new(input)),
                scope.map(|id| [id].into_iter().collect()),
            )
            .unwrap();
            assert_eq!(run(plan).await, expected);
        }

        // An ID mask from another worker still names the original rows.
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1, 3, 24]));
        let batch = IndexExprResult::exact(mask)
            .with_domain(MaskDomain::RowId)
            .serialize(
                &[physical_id].into_iter().collect(),
                IndexExprResultWireFormat::TwoMask,
            )
            .unwrap();
        let plan = CountFromMaskExec::try_new(
            dataset,
            vec![count_star_expr(&input_schema())],
            Some(Arc::new(OneShotExec::from_batch(batch))),
        )
        .unwrap();
        assert_eq!(run(plan).await, 2); // Row 3 was deleted after compaction.
    }

    #[tokio::test]
    async fn count_rejects_an_inexact_mask() {
        let fixture = make_fixture().await;
        let batch = IndexExprResult::at_most(RowAddrMask::all_rows())
            .serialize(
                &[0].into_iter().collect(),
                IndexExprResultWireFormat::ThreeVariant,
            )
            .unwrap();

        let plan = CountFromMaskExec::try_new(
            fixture.dataset.clone(),
            vec![count_star_expr(&input_schema())],
            Some(Arc::new(OneShotExec::from_batch(batch))),
        )
        .unwrap();
        let error = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();

        assert!(
            error.to_string().contains("requires an exact mask"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn count_from_mask_declined_executes_fallback_scan() {
        let fixture = make_fixture().await;
        let batch = IndexExprResult::at_most(RowAddrMask::all_rows())
            .serialize(
                &[0].into_iter().collect(),
                IndexExprResultWireFormat::ThreeVariant,
            )
            .unwrap();

        let fallback_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![arrow_schema::Field::new(
                "count(Int64(1))",
                arrow_schema::DataType::Int64,
                false,
            )])),
            vec![Arc::new(arrow_array::Int64Array::from(vec![42i64]))],
        )
        .unwrap();
        let fallback_plan: Arc<dyn ExecutionPlan> =
            Arc::new(OneShotExec::from_batch(fallback_batch));

        let plan = CountFromMaskExec::try_new(
            fixture.dataset.clone(),
            vec![count_star_expr(&input_schema())],
            Some(Arc::new(OneShotExec::from_batch(batch))),
        )
        .unwrap()
        .with_replaced_fallback_scan(fallback_plan)
        .unwrap();

        let got = run(plan).await;
        assert_eq!(got, 42);
    }

    #[tokio::test]
    async fn count_selected_fragment_deletion_errors() {
        let fixture = make_fixture().await;
        let mut dataset = (*fixture.dataset).clone();
        dataset.delete("ordered IN (3, 13, 23, 33)").await.unwrap();
        let root = std::path::Path::new(fixture._tmp.as_str());
        for file in std::fs::read_dir(root.join("_deletions")).unwrap() {
            std::fs::remove_file(file.unwrap().path()).unwrap();
        }
        let cold = Arc::new(Dataset::open(fixture._tmp.as_str()).await.unwrap());
        let mut rows = RowAddrTreeMap::new();
        rows.insert_bitmap(0, [1, 3].into_iter().collect());
        let result =
            CountFromMaskExec::count_rows(cold, Some(RowAddrMask::from_allowed(rows)), None).await;
        assert!(
            result.is_err(),
            "must propagate the missing selected deletion object"
        );
    }

    #[tokio::test]
    async fn count_legacy_duplicate_and_unknown_metadata() {
        let fixture = make_fixture().await;
        let mut dataset = (*fixture.dataset).clone();
        let mut all_first = RowAddrTreeMap::new();
        all_first.insert_fragment(0);
        let rows = Some(RowAddrMask::from_allowed(all_first));

        // The historic address intersection resolves duplicate IDs using the
        // last descriptor. Use different lengths so a lookup of the first fails.
        let mut duplicate = dataset.clone();
        let manifest = Arc::make_mut(&mut duplicate.manifest);
        let fragments = Arc::make_mut(&mut manifest.fragments);
        let mut last = fragments[0].clone();
        last.physical_rows = Some(4);
        fragments.push(last);
        assert_eq!(
            CountFromMaskExec::count_rows(Arc::new(duplicate.clone()), rows.clone(), None)
                .await
                .unwrap(),
            4
        );
        // Unfiltered non-SRID count on duplicate fragment IDs keeps the same
        // last-descriptor-wins semantics instead of summing both descriptors.
        assert_eq!(
            CountFromMaskExec::count_rows(
                Arc::new(duplicate),
                None,
                Some([0u32].into_iter().collect()),
            )
            .await
            .unwrap(),
            4
        );

        // No stored deletion count: even a Full input needs the actual vector.
        dataset.delete("ordered = 3").await.unwrap();
        let manifest = Arc::make_mut(&mut dataset.manifest);
        Arc::make_mut(&mut manifest.fragments)[0]
            .deletion_file
            .as_mut()
            .unwrap()
            .num_deleted_rows = None;
        assert_eq!(
            CountFromMaskExec::count_rows(Arc::new(dataset), rows, None)
                .await
                .unwrap(),
            9
        );
    }

    #[rstest::rstest]
    #[case::address_all(false, false)]
    #[case::address_restricted(false, true)]
    #[case::stable_all(true, false)]
    #[case::stable_restricted(true, true)]
    #[tokio::test]
    async fn filtered_count_reads_only_selected_deletion_files(
        #[case] stable: bool,
        #[case] restricted: bool,
    ) {
        use crate::dataset::{ReadParams, WriteParams, builder::DatasetBuilder};
        use datafusion::datasource::memory::MemorySourceConfig;
        use lance_io::{storage::StorageParams, utils::tracking_store::IOTracker};

        let tmp = TempStrDir::default();
        let path = tmp.as_str();
        let prefix = if path.starts_with('/') { "" } else { "/" };
        let uri = format!("file-object-store://{prefix}{path}");
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset_with_params(
                &uri,
                FragmentCount::from(4),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: stable,
                    ..Default::default()
                }),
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
        dataset.delete("ordered IN (3, 13, 23, 33)").await.unwrap();
        assert_eq!(
            dataset
                .fragments()
                .iter()
                .filter(|f| f.deletion_file.is_some())
                .count(),
            4
        );

        // Freeze the actual BTree miss, then reopen the dataset to measure only reads by the count.
        let format = IndexExprResultWireFormat::default();
        let scalar = ScalarIndexExec::new(
            Arc::new(dataset),
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "ordered".into(),
                index_name: "ordered_idx".into(),
                index_type: "BTree".into(),
                query: Arc::new(SargableQuery::Equals(ScalarValue::UInt64(Some(100)))),
                needs_recheck: false,
                fragment_bitmap: None,
            }),
            format,
        );
        let mut batches: Vec<_> = scalar
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        let miss = batches.pop().unwrap();
        let (exact, covered) = IndexExprResult::deserialize(&miss).unwrap();
        assert!(exact.is_exact());
        assert_eq!(exact.lower.max_len(), Some(0));

        let address = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
        // One live row outside the restriction, and one deleted + one live row inside.
        let sparse = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            address(0, 1),
            address(1, 3),
            address(2, 4),
        ]));
        let serialize = |mask| {
            IndexExprResult::exact(mask)
                .serialize(&covered, format)
                .unwrap()
        };
        let io = Arc::new(IOTracker::default());
        let cold = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_read_params(ReadParams {
                    store_params: Some(StorageParams {
                        backend_wrappers: vec![io.clone()],
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let scope = restricted.then(|| [1, 2].into_iter().collect::<RoaringBitmap>());
        for (input, expected, expected_deletion_reads) in [
            (miss, 0, Some(0)),
            (
                serialize(sparse),
                if restricted { 1 } else { 2 },
                Some(if restricted { 2 } else { 3 }),
            ),
            (
                serialize(RowAddrMask::all_rows()),
                if restricted { 18 } else { 36 },
                None,
            ),
        ] {
            let prefilter =
                MemorySourceConfig::try_new_exec(&[vec![input]], format.schema().clone(), None)
                    .unwrap();
            let count = count_star_expr(&input_schema());
            let plan = CountFromMaskExec::try_new_restricted(
                cold.clone(),
                vec![count.clone(), count],
                Some(prefilter),
                scope.clone(),
            )
            .unwrap();
            io.incremental_stats();
            let output: Vec<_> = plan
                .execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            // The miss leaves deletion files cold for the following sparse count.
            if let Some(selected_fragments) = expected_deletion_reads {
                let reads = io
                    .incremental_stats()
                    .requests
                    .into_iter()
                    .filter(|r| r.path.as_ref().contains("/_deletions/"))
                    .count();
                assert_eq!(reads, selected_fragments);
            }
            assert_eq!(output.len(), 1);
            let batch = &output[0];
            assert_eq!(batch.schema(), plan.schema());
            assert_eq!((batch.num_rows(), batch.num_columns()), (1, 2));
            for column in batch.columns() {
                assert_eq!(
                    column.as_any().downcast_ref::<Int64Array>().unwrap(),
                    &Int64Array::from(vec![expected])
                );
            }
        }
    }

    #[tokio::test]
    async fn exact_empty_count_propagates_late_prefilter_error() {
        use datafusion::error::DataFusionError;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        let fixture = make_fixture().await;
        let format = IndexExprResultWireFormat::default();
        let batch = IndexExprResult::exact(RowAddrMask::allow_nothing())
            .serialize(&RoaringBitmap::new(), format)
            .unwrap();
        let input = OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([
                Ok(batch),
                Err(DataFusionError::Execution(
                    "late scalar input failure".into(),
                )),
            ]),
        )));
        let plan = CountFromMaskExec::try_new(
            fixture.dataset,
            vec![count_star_expr(&input_schema())],
            Some(Arc::new(input)),
        )
        .unwrap();
        let err = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("late scalar input failure"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn count_srid_skips_spilled_row_id_sequences() {
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use crate::dataset::rowids::{
            INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
        };
        use crate::dataset::{ReadParams, WriteParams, builder::DatasetBuilder};
        use lance_io::{storage::StorageParams, utils::tracking_store::IOTracker};
        use lance_table::format::RowIdMeta;

        let tmp = TempStrDir::default();
        let path = tmp.as_str();
        let prefix = if path.starts_with('/') { "" } else { "/" };
        let uri = format!("file-object-store://{prefix}{path}");
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset_with_params(
                &uri,
                FragmentCount::from(4),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset
            .update_config([
                (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await
            .unwrap();
        dataset.delete("ordered IN (1, 11, 21, 31)").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 18,
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            dataset
                .fragments()
                .iter()
                .all(|f| matches!(f.row_id_meta, Some(RowIdMeta::Column))),
            "all compacted fragments must spill row lineage to data files"
        );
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
        dataset.delete("ordered IN (5, 25)").await.unwrap();

        let io = Arc::new(IOTracker::default());
        let cold = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_read_params(ReadParams {
                    store_params: Some(StorageParams {
                        backend_wrappers: vec![io.clone()],
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let format = IndexExprResultWireFormat::default();

        // Both AllowList (`ordered < 20`) and BlockList (`NOT(ordered < 20)`)
        // must count live physical slots without reading any `/data/` file
        // holding spilled row-id sequences.
        for (negate, expected) in [(false, 17i64), (true, 17i64)] {
            let leaf = ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "ordered".into(),
                index_name: "ordered_idx".into(),
                index_type: "BTree".into(),
                query: Arc::new(SargableQuery::Range(
                    Bound::Unbounded,
                    Bound::Excluded(ScalarValue::UInt64(Some(20))),
                )),
                needs_recheck: false,
                fragment_bitmap: None,
            });
            let expr = if negate {
                ScalarIndexExpr::Not(Box::new(leaf))
            } else {
                leaf
            };
            let prefilter: Arc<dyn ExecutionPlan> =
                Arc::new(ScalarIndexExec::new(cold.clone(), expr, format));
            let plan = CountFromMaskExec::try_new(
                cold.clone(),
                vec![count_star_expr(&input_schema())],
                Some(prefilter),
            )
            .unwrap();
            io.incremental_stats();
            let count = run(plan).await;
            assert_eq!(count, expected, "negate={negate}");
            let data_reads: Vec<_> = io
                .incremental_stats()
                .requests
                .into_iter()
                .filter(|r| r.path.as_ref().contains("/data/"))
                .collect();
            assert!(
                data_reads.is_empty(),
                "SRID CountFromMaskExec must not read spilled row-id data files (negate={negate}): {data_reads:?}"
            );
        }
    }
}
