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

use arrow_array::{Array, BinaryArray, Int64Array, RecordBatch};
use arrow_schema::{Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    execution_plan::{Boundedness, EmissionType},
    metrics::{ExecutionPlanMetricsSet, MetricsSet},
};
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::aggregate::AggregateFunctionExpr;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use tracing::instrument;

use super::utils::InstrumentedRecordBatchStreamAdapter;
use crate::Dataset;
use crate::dataset::rowids::{load_row_id_sequences, translate_addr_treemap_to_row_ids};
use crate::index::prefilter::DatasetPreFilter;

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
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Drain `prefilter_input` (a [`super::scalar_index::ScalarIndexExec`])
    /// to produce the row-address mask it serialized.
    async fn load_prefilter(
        prefilter_input: Arc<dyn ExecutionPlan>,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<RowAddrMask> {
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

        let result_col = batch
            .column(0)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| {
                Error::internal(format!(
                    "CountFromMaskExec: prefilter result column has type {:?}, expected Binary",
                    batch.column(0).data_type()
                ))
            })?;
        RowAddrMask::from_arrow(result_col)
    }

    /// Fold the prefilter, fragment allow list, and deletion mask into a
    /// single `AllowList`-shaped [`RowAddrMask`] suitable for counting.
    fn combine_masks(
        fragments_allow: RowAddrTreeMap,
        prefilter: Option<RowAddrMask>,
        deletion_mask: Option<Arc<RowAddrMask>>,
    ) -> RowAddrMask {
        let base = RowAddrMask::AllowList(fragments_allow);
        let after_prefilter = match prefilter {
            None => base,
            Some(prefilter) => base & prefilter,
        };
        match deletion_mask {
            None => after_prefilter,
            Some(deletion_mask) => after_prefilter & (*deletion_mask).clone(),
        }
    }

    /// Count the rows selected by `mask`, looking up `Full`-marker fragments
    /// in the manifest so we never need to materialize a
    /// `RoaringBitmap::full()`.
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

    /// Row-address-space fragments-allow list: concrete `[0..physical_rows)`
    /// ranges per covered fragment.
    ///
    /// Concrete ranges, not `Full` markers: subtracting a `BlockList` from a
    /// `Full` entry materializes a `RoaringBitmap::full()` (2^32) per fragment,
    /// which is slow and throws off `len()`.
    fn address_fragments_allow(
        dataset: &Dataset,
        fragments_covered: &RoaringBitmap,
    ) -> Result<RowAddrTreeMap> {
        let frag_map: HashMap<u32, &Fragment> = dataset
            .fragments()
            .iter()
            .map(|f| (f.id as u32, f))
            .collect();
        let mut fragments_allow = RowAddrTreeMap::new();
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
            })?;
            let mut bitmap = RoaringBitmap::new();
            bitmap.insert_range(0u32..(physical as u32));
            fragments_allow.insert_bitmap(frag_id, bitmap);
        }
        Ok(fragments_allow)
    }

    /// Live (non-deleted) row count of the covered fragments, from fragment
    /// metadata. Used for an unfiltered count: no prefilter to intersect, so no
    /// need to build the stable-id universe.
    async fn count_live_rows(dataset: &Dataset, fragments_covered: &RoaringBitmap) -> Result<i64> {
        let frags = dataset
            .get_fragments()
            .into_iter()
            .filter(|f| fragments_covered.contains(f.id() as u32));
        let counts = stream::iter(frags)
            .map(|f| async move { f.count_rows(None).await })
            .buffer_unordered(dataset.table_state.object_store.as_ref().io_parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        Ok(counts.iter().sum::<usize>() as i64)
    }

    /// Count universe in stable-id space: live stable row ids whose current home
    /// is in `fragments_covered`. Staying in stable-id space lets it intersect
    /// the index prefilter directly; deletions are already folded in, so the
    /// caller passes no separate deletion mask.
    async fn stable_id_universe(
        dataset: &Arc<Dataset>,
        fragments_covered: RoaringBitmap,
    ) -> Result<RowAddrTreeMap> {
        // create_restricted_deletion_mask gives a live-id allow list restricted
        // to `fragments_covered`. It returns None only with no deletions and full
        // coverage — then the universe is every stable id, loaded below.
        if let Some(fut) = DatasetPreFilter::create_restricted_deletion_mask(
            dataset.clone(),
            fragments_covered.clone(),
        ) {
            let mask = fut.await?;
            return mask.allow_list().cloned().ok_or_else(|| {
                Error::internal(
                    "CountFromMaskExec: stable-row-id deletion mask must be an AllowList"
                        .to_string(),
                )
            });
        }
        Self::load_stable_id_universe(dataset, &fragments_covered).await
    }

    /// Every stable row id in the covered fragments, from their row-id sequences
    /// (metadata, not column data). Only used with no deletions and full coverage.
    async fn load_stable_id_universe(
        dataset: &Dataset,
        fragments_covered: &RoaringBitmap,
    ) -> Result<RowAddrTreeMap> {
        let frags: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|f| fragments_covered.contains(f.id as u32))
            .cloned()
            .collect();
        let mut sequences = load_row_id_sequences(dataset, &frags);
        let mut universe = RowAddrTreeMap::new();
        while let Some((_frag_id, sequence)) = sequences.try_next().await? {
            universe |= RowAddrTreeMap::from(sequence.as_ref());
        }
        Ok(universe)
    }

    #[instrument(name = "count_from_mask", skip_all, level = "debug")]
    async fn do_execute(
        dataset: Arc<Dataset>,
        aggregate_funcs_len: usize,
        prefilter_input: Option<Arc<dyn ExecutionPlan>>,
        restrict_to_fragments: Option<RoaringBitmap>,
        context: Arc<datafusion::execution::context::TaskContext>,
        schema: SchemaRef,
    ) -> Result<RecordBatch> {
        let prefilter = match prefilter_input {
            None => None,
            Some(input) => Some(Self::load_prefilter(input, context.clone()).await?),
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
        // ScalarIndexExec serializes physical addresses in both row-id modes.
        // A block list also selects fragments absent from the map.
        let (metadata_count, fragments_covered) = if let Some(RowAddrMask::AllowList(rows)) =
            &prefilter
        {
            // Historic manifests may contain duplicate physical IDs. Their count
            // intersection chooses the last descriptor while find_fragment can
            // choose the first. Keep the existing reader for these manifests.
            let safe_metadata = dataset.manifest.writer_version.is_some()
                && dataset.fragment_bitmap().len() == dataset.fragments().len() as u64;
            let mut metadata_count = 0;
            let mut remaining = RoaringBitmap::new();
            for (&id, selection) in rows.iter() {
                if restrict_to_fragments
                    .as_ref()
                    .is_some_and(|scope| !scope.contains(id))
                    || matches!(selection, RowAddrSelection::Partial(offsets) if offsets.is_empty())
                {
                    continue;
                }
                let Some(fragment) = dataset.find_fragment(u64::from(id)) else {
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
            (metadata_count, remaining)
        } else {
            let dataset_fragments = dataset.fragment_bitmap().as_ref();
            (
                0,
                match restrict_to_fragments {
                    Some(restrict) => dataset_fragments & &restrict,
                    None => dataset_fragments.clone(),
                },
            )
        };
        let remaining = Self::count_in_fragments(dataset, prefilter, fragments_covered).await?;
        Ok(metadata_count + remaining)
    }

    async fn count_in_fragments(
        dataset: Arc<Dataset>,
        prefilter: Option<RowAddrMask>,
        fragments_covered: RoaringBitmap,
    ) -> Result<i64> {
        // Under stable row ids the deletion mask and `stable_id_universe` are in
        // stable-id space, but `prefilter` (a `ScalarIndexExec`-produced mask) is
        // always row-address domain on the wire, so it needs converting first.
        if dataset.manifest.uses_stable_row_ids() {
            match prefilter {
                // No prefilter: just the live row count, from metadata.
                None => Self::count_live_rows(&dataset, &fragments_covered).await,
                Some(prefilter) => {
                    // Restrict to the covered fragments' physical addresses before
                    // the reverse (address -> id) conversion, which is a per-fragment
                    // row-id-sequence/deletion-vector load: converting addresses
                    // outside `fragments_covered` would do real I/O whose result
                    // the combine step below discards anyway (scoping to `universe`,
                    // which is already restricted to the same fragments).
                    let fragments_allow =
                        Self::address_fragments_allow(&dataset, &fragments_covered)?;
                    let prefilter = match prefilter {
                        RowAddrMask::AllowList(set) => RowAddrMask::AllowList(
                            translate_addr_treemap_to_row_ids(&dataset, &(set & fragments_allow))
                                .await?,
                        ),
                        RowAddrMask::BlockList(set) => RowAddrMask::BlockList(
                            translate_addr_treemap_to_row_ids(&dataset, &(set & fragments_allow))
                                .await?,
                        ),
                    };
                    let universe = Self::stable_id_universe(&dataset, fragments_covered).await?;
                    let combined = Self::combine_masks(universe, Some(prefilter), None);
                    Self::count_from_mask(&combined, dataset.as_ref())
                }
            }
        } else {
            let fragments_allow = Self::address_fragments_allow(&dataset, &fragments_covered)?;
            // Load the deletion mask for the covered fragments.
            let deletion_mask =
                match DatasetPreFilter::create_deletion_mask(dataset.clone(), fragments_covered) {
                    Some(fut) => Some(fut.await?),
                    None => None,
                };
            let combined = Self::combine_masks(fragments_allow, prefilter, deletion_mask);
            Self::count_from_mask(&combined, dataset.as_ref())
        }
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
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::gen_batch;
    use lance_index::IndexType;
    use lance_index::scalar::{
        SargableQuery, ScalarIndexParams,
        expression::{ScalarIndexExpr, ScalarIndexSearch},
    };
    use lance_select::result::IndexExprResultWireFormat;
    use lance_select::{RowAddrMask, RowAddrTreeMap};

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
            CountFromMaskExec::count_rows(Arc::new(duplicate), rows.clone(), None)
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

    // An external driver supplies a historical file snapshot and captures the
    // underlying HTTP ranges independently of the scanner. Run once per cold query.
    #[tokio::test]
    #[ignore = "requires the pinned 128-fragment historical fixture"]
    async fn historical_filtered_count() {
        use crate::dataset::builder::DatasetBuilder;
        let uri = std::env::var("LANCE_COUNT_DIAGNOSTIC_URI").unwrap();
        let bound: i64 = std::env::var("LANCE_COUNT_DIAGNOSTIC_BOUND")
            .unwrap()
            .parse()
            .unwrap();
        let dataset = DatasetBuilder::from_uri(&uri)
            .with_version(3)
            .load()
            .await
            .unwrap();
        assert_eq!(dataset.fragments().len(), 128);
        assert!(
            dataset
                .fragments()
                .iter()
                .all(|f| f.deletion_file.is_some())
        );
        let count = dataset
            .count_rows(Some(format!("id < {bound}")))
            .await
            .unwrap();
        let expected = (0..8192i64).filter(|id| *id < bound && id % 7 != 3).count();
        assert_eq!(count, expected);
        eprintln!("OBSERVED_COUNT bound={bound} count={count}");
    }

    #[rstest::rstest]
    #[case::address_all(false, false)]
    #[case::address_restricted(false, true)]
    #[case::stable_all(true, false)]
    #[case::stable_restricted(true, true)]
    #[tokio::test]
    async fn exact_empty_count_skips_deletion_reads(
        #[case] stable: bool,
        #[case] restricted: bool,
    ) {
        use crate::dataset::{ReadParams, WriteParams, builder::DatasetBuilder};
        use datafusion::datasource::memory::MemorySourceConfig;
        use lance_io::{object_store::ObjectStoreParams, utils::tracking_store::IOTracker};
        use lance_select::IndexExprResult;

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

        let address = |fragment: u64, offset: u64| (fragment << 32) | offset;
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
                    store_options: Some(ObjectStoreParams {
                        object_store_wrapper: Some(io.clone()),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let scope = restricted.then(|| [1, 2].into_iter().collect::<RoaringBitmap>());
        let mut miss_reads = None;
        for (input, expected) in [
            (miss, 0),
            (
                serialize(RowAddrMask::all_rows()),
                if restricted { 18 } else { 36 },
            ),
            (serialize(sparse), if restricted { 1 } else { 2 }),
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
            if expected == 0 {
                miss_reads = Some(
                    io.incremental_stats()
                        .requests
                        .into_iter()
                        .filter(|r| r.path.as_ref().contains("/_deletions/"))
                        .count(),
                );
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
        assert_eq!(
            miss_reads.unwrap(),
            0,
            "deletion reads for the validated empty mask"
        );
    }

    #[tokio::test]
    async fn exact_empty_count_propagates_late_prefilter_error() {
        use datafusion::error::DataFusionError;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use lance_datafusion::exec::OneShotExec;
        use lance_select::IndexExprResult;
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
}
