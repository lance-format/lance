// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical optimizer rule that rewrites a `COUNT(*)`-style aggregate into
//! [`CountFromMaskExec`], answering the count from index metadata and the
//! deletion mask without scanning column data.
//!
//! This is the "count-from-mask" category of aggregate pushdown — one of
//! four planned. The other categories (mask-to-answer, zone-aware,
//! dimension-keyed) will each need their own rule and exec; the surrounding
//! infrastructure (the `fragment_bitmap` plumbed on each `ScalarIndexSearch`,
//! the `IndexInformationProvider::fragment_bitmap` lookup) is general
//! enough to be reused.
//!
//! Two rewritten shapes are emitted depending on index coverage and whether
//! the scan is limited to indexed fragments.
//!
//! **Full coverage** (index ⊇ targeted fragments, or no filter at all):
//!
//! ```text
//! AggregateExec(Final, aggs=[count(...)], group_by=[])
//!   └── CountFromMaskExec { prefilter_input = index_input }
//! ```
//!
//! **Partial coverage without fast search** (index misses some targeted
//! fragments — typically appended fragments):
//!
//! ```text
//! AggregateExec(Final, aggs=[count(...)], group_by=[])
//!   └── UnionExec
//!         ├── CountFromMaskExec(restrict_to_fragments = indexed)
//!         └── AggregateExec(Partial)
//!               └── FilteredReadExec(fragments = unindexed, full_filter = …)
//! ```
//!
//! For partially covered filters, fast searches omit the scan branch and
//! restrict [`CountFromMaskExec`] to targeted fragments covered by the index.
//!
//! [`CountFromMaskExec`] emits partial-state, so the outer
//! `AggregateExec(Final)` performs the final combine in either shape.
//!
//! If the prefilter is not a [`ScalarIndexExec`] or any index leaf lacks a
//! `fragment_bitmap`, the rule leaves the existing read plan in place.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::config::ConfigOptions;
use datafusion::error::Result as DFResult;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties,
    aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
    coalesce_partitions::CoalescePartitionsExec,
    projection::ProjectionExec,
    union::UnionExec,
};
use datafusion_physical_expr::aggregate::AggregateFunctionExpr;
use datafusion_physical_expr::expressions::{Column, Literal};
use lance_index::scalar::expression::ScalarIndexExpr;
use log::warn;
use roaring::RoaringBitmap;

use super::count_from_mask::CountFromMaskExec;
use super::filtered_read::{
    FilteredReadExec, FilteredReadOptions, filter_read_columns, projected_column_names,
};
use super::scalar_index::{ScalarIndexCostGate, ScalarIndexExec};

/// Physical optimizer rule that rewrites a `COUNT(*)`-style aggregate into
/// [`CountFromMaskExec`], adding a scan branch when the index has partial
/// coverage of the targeted fragments and fast search is disabled.
///
/// Only fires when the shape is verifiably safe; everything outside that
/// envelope (GROUP BY, residual filters, scan ranges, etc.) is left alone
/// for the normal scan path.
#[derive(Debug)]
pub struct CountPushdown;

impl PhysicalOptimizerRule for CountPushdown {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_down(|plan| {
                let Some(agg) = plan.downcast_ref::<AggregateExec>() else {
                    return Ok(Transformed::no(plan));
                };
                if let Some(rewritten) = try_rewrite(agg)? {
                    return Ok(Transformed::yes(rewritten));
                }
                Ok(Transformed::no(plan))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "count_pushdown"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn try_rewrite(agg: &AggregateExec) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
    // We can accelerate Single (Lance scanner shape) and Partial (the shape
    // DataFusion's SQL planner emits at the leaf of an aggregate pipeline);
    // both produce results we know how to compute from the index. We will
    // never accelerate Final or FinalPartitioned — those combine an existing
    // partial stream, and the value of this rule is replacing the work that
    // produces the partial stream.
    let mode = match agg.mode() {
        AggregateMode::Single => AggregateMode::Single,
        AggregateMode::Partial => AggregateMode::Partial,
        _ => return Ok(None),
    };
    if !agg.group_expr().is_empty() {
        return Ok(None);
    }
    if agg.aggr_expr().is_empty() {
        return Ok(None);
    }

    // Every aggregate must be a `COUNT(<literal>)` shape (i.e. COUNT(*) /
    // COUNT(1) / etc.) with no per-aggregate `FILTER (WHERE ...)`. This rule
    // is scoped to the count-from-mask category only; other aggregate
    // categories (mask-to-answer, zone-aware, dimension-keyed) will need
    // their own rules with their own gates.
    for (af, filter) in agg.aggr_expr().iter().zip(agg.filter_expr().iter()) {
        if !is_count_star(af) {
            return Ok(None);
        }
        if filter.is_some() {
            return Ok(None);
        }
    }

    // The input must be a FilteredReadExec we can prove is safe to skip.
    // DataFusion's SQL planner inserts a few row-preserving wrappers above
    // the leaf — a `RepartitionExec` for parallelism, an empty
    // `ProjectionExec` once the count expression has been resolved to need
    // no columns, and `CoalesceBatchesExec` here and there. Walk through
    // those to reach the FilteredReadExec.
    let Some(filtered_read) = strip_row_preserving_wrappers(agg.children()[0]) else {
        return Ok(None);
    };

    let options = filtered_read.options();
    // The index mask still contains entries invalidated by overlays. Replacing
    // this read would bypass its stale-entry exclusion.
    if options.overlay_block.is_some() {
        return Ok(None);
    }
    // We don't currently support count pushdown when the row selector
    // is a row stream.
    if filtered_read.row_stream_input().is_some() {
        return Ok(None);
    }
    // A refine filter is a residual the index couldn't fully evaluate — it
    // needs column data to apply, which we can't.
    if options.refine_filter.is_some() {
        return Ok(None);
    }
    // A full_filter without an index_input means the filter is evaluated by
    // scanning every row; not pushdownable.
    if options.full_filter.is_some() && filtered_read.index_input().is_none() {
        return Ok(None);
    }
    // LIMIT/OFFSET would change the count.
    if options.scan_range_before_filter.is_some() || options.scan_range_after_filter.is_some() {
        return Ok(None);
    }
    // A physical row selection is already represented in FilteredReadExec's planned ranges.
    // CountFromMaskExec only understands fragment scope, deletion masks, and scalar-index masks,
    // so replacing the read would count rows outside the selected fragment-local ranges.
    if options.physical_row_addr_prefilter.is_some() {
        return Ok(None);
    }
    // We rely on the deletion mask being applied; with_deleted_rows changes
    // that contract. Surfacing as a warning because it shouldn't normally
    // pair with an aggregate plan — if we see it, the planner produced a
    // shape we could in principle accelerate but currently can't.
    if options.with_deleted_rows {
        warn!(
            "count_pushdown: skipped because the FilteredReadExec was built \
             with with_deleted_rows; the count will be computed via a full \
             scan."
        );
        return Ok(None);
    }
    let dataset = filtered_read.dataset().clone();
    let view = dataset.table_view();
    let dataset_fragments = view.current_fragment_bitmap();
    let fragment_scope = if let Some(fragments) = options.fragments.as_ref() {
        // Legacy manifests with duplicate fragment IDs can resolve differently
        // between TableView::find_fragments and CountFromMaskExec; keep scoped
        // reads on the original scan path.
        if dataset_fragments.len() != dataset.fragments().len() as u64 {
            return Ok(None);
        }
        let mut fragment_scope = RoaringBitmap::new();
        let mut ids = Vec::with_capacity(fragments.len());
        for fragment in fragments.iter() {
            let Ok(fragment_id) = u32::try_from(fragment.id) else {
                return Ok(None);
            };
            if !fragment_scope.insert(fragment_id) {
                // A bitmap cannot preserve duplicate fragments, and CountFromMaskExec
                // resolves fragment IDs against the current manifest instead of using
                // the descriptors supplied to FilteredReadExec.
                return Ok(None);
            }
            ids.push(fragment_id);
        }
        let descriptors_are_current = view
            .find_fragments(&ids)
            .zip(fragments.iter())
            .all(|(resolved, fragment)| resolved == Some(fragment));
        if !descriptors_are_current {
            return Ok(None);
        }
        Some(fragment_scope)
    } else {
        None
    };
    let target_fragments = fragment_scope
        .clone()
        .unwrap_or_else(|| dataset_fragments.into_owned());
    let prefilter_input = filtered_read.index_input().cloned();

    // If there is a prefilter, inspect its ScalarIndexExpr leaves:
    //   - An inexact leaf needs a scan to recheck the predicate before counting.
    //   - Compute the index's fragment coverage from leaf `fragment_bitmap`s.
    //     `None` means at least one leaf has no bitmap and we can't reason
    //     about coverage synchronously — refuse to fire.
    let index_coverage = match &prefilter_input {
        None => None,
        Some(input) => {
            // Only ScalarIndexExec exposes the expression and fragment coverage
            // this rule requires to prove that counting from the mask is safe.
            let Some(scalar_exec) = input.downcast_ref::<ScalarIndexExec>() else {
                return Ok(None);
            };
            if scalar_exec.expr().needs_recheck() {
                return Ok(None);
            }
            let Some(coverage) = collect_coverage(scalar_exec.expr()) else {
                return Ok(None);
            };
            Some(coverage)
        }
    };

    let aggr_exprs: Vec<Arc<AggregateFunctionExpr>> = agg.aggr_expr().to_vec();

    type CountPrefilterAndFallback = (
        Option<Arc<dyn ExecutionPlan>>,
        Option<Arc<dyn ExecutionPlan>>,
    );
    let build_count_prefilter_and_fallback =
        |covered: &RoaringBitmap| -> DFResult<CountPrefilterAndFallback> {
            let Some(input) = &prefilter_input else {
                return Ok((None, None));
            };
            let Some(scalar_exec) = input.downcast_ref::<ScalarIndexExec>() else {
                return Ok((Some(input.clone()), None));
            };
            if options.only_indexed_fragments
                || options.overlay_block.is_some()
                || scalar_exec.cost_gate().is_none()
            {
                return Ok((Some(input.clone()), None));
            }
            let mut scan_cols = options
                .full_filter
                .as_ref()
                .map(|f| filter_read_columns(f, &options.projection))
                .unwrap_or_default();
            if scan_cols.is_empty() {
                scan_cols = projected_column_names(&options.projection);
            }
            let count_gate = ScalarIndexCostGate::for_dataset(
                &dataset,
                &scan_cols,
                Some(covered),
                Some(covered),
                true,
                false,
                1,
                false,
                false,
            );
            let gated_prefilter: Arc<dyn ExecutionPlan> =
                Arc::new(scalar_exec.with_cost_gate(Some(count_gate)));
            let fallback_scan =
                build_scan_branch(filtered_read, options, covered, aggr_exprs.clone())?;
            Ok((Some(gated_prefilter), Some(fallback_scan)))
        };

    // Decide on the plan shape. Three cases:
    //
    // 1. No prefilter (no filter at all): single pushdown branch over every
    //    targeted fragment. Always safe.
    // 2. Prefilter + index covers every targeted fragment: single pushdown
    //    branch, prefilter feeds in directly.
    // 3. Prefilter + index covers a strict subset of the target: pushdown over
    //    indexed fragments, plus a scan over unindexed fragments unless fast
    //    search excludes them.
    let (partial_stream, partial_state_schema): (Arc<dyn ExecutionPlan>, _) = match index_coverage {
        None => {
            // No prefilter at all (verified above): nothing to restrict.
            let exec = CountFromMaskExec::try_new_restricted(
                dataset,
                aggr_exprs.clone(),
                prefilter_input,
                fragment_scope,
            )?;
            let schema = exec.schema();
            (Arc::new(exec), schema)
        }
        Some(coverage) if (&target_fragments - &coverage).is_empty() => {
            // Prefilter exists and the index covers every targeted fragment —
            // safe to push the whole count down.
            let (gated_prefilter, fallback_scan) =
                build_count_prefilter_and_fallback(&target_fragments)?;
            let mut exec = CountFromMaskExec::try_new_restricted(
                dataset,
                aggr_exprs.clone(),
                gated_prefilter,
                fragment_scope,
            )?;
            if let Some(fallback) = fallback_scan {
                exec = exec.with_replaced_fallback_scan(fallback)?;
            }
            let schema = exec.schema();
            (Arc::new(exec), schema)
        }
        Some(coverage) => {
            // Restrict the pushdown to targeted indexed fragments. Add a scan
            // for the remainder below unless fast search excludes them.
            let covered = &target_fragments & &coverage;
            if covered.is_empty() {
                return Ok(None);
            }
            let (gated_prefilter, fallback_scan) = build_count_prefilter_and_fallback(&covered)?;
            let mut pushdown_exec = CountFromMaskExec::try_new_restricted(
                dataset,
                aggr_exprs.clone(),
                gated_prefilter,
                Some(covered),
            )?;
            if let Some(fallback) = fallback_scan {
                pushdown_exec = pushdown_exec.with_replaced_fallback_scan(fallback)?;
            }
            let partial_state_schema = pushdown_exec.schema();
            let pushdown_branch: Arc<dyn ExecutionPlan> = Arc::new(pushdown_exec);
            // A fast search skips the fragments the index does not cover.
            if options.only_indexed_fragments {
                (pushdown_branch, partial_state_schema)
            } else {
                let uncovered = &target_fragments - &coverage;
                let scan_branch =
                    build_scan_branch(filtered_read, options, &uncovered, aggr_exprs.clone())?;
                let union: Arc<dyn ExecutionPlan> =
                    UnionExec::try_new(vec![pushdown_branch, scan_branch])?;
                (union, partial_state_schema)
            }
        }
    };

    match mode {
        AggregateMode::Partial => {
            // Caller's parent is already an AggregateExec(Final) that knows
            // how to consume multi-partition partial state — substitute our
            // partial stream and we're done.
            Ok(Some(partial_stream))
        }
        AggregateMode::Single => {
            // The original AggregateExec(Single) produced final output in one
            // step; our exec emits partial state, so add a Final on top to
            // recover the original output schema. Final expects a single
            // partition of partial-state rows, so coalesce when we have a
            // union producing multiple partitions.
            let final_input: Arc<dyn ExecutionPlan> =
                if partial_stream.output_partitioning().partition_count() > 1 {
                    Arc::new(CoalescePartitionsExec::new(partial_stream))
                } else {
                    partial_stream
                };
            // `AggregateExec::try_new` requires one
            // `Option<Arc<dyn PhysicalExpr>>` per aggregate expression for
            // the optional per-aggregate `FILTER (WHERE ...)` clause. We
            // rejected any aggregate carrying a filter back at the gate, so
            // every slot is `None` here.
            let filters: Vec<Option<Arc<dyn datafusion::physical_expr::PhysicalExpr>>> =
                (0..aggr_exprs.len()).map(|_| None).collect();
            let final_agg = AggregateExec::try_new(
                AggregateMode::Final,
                PhysicalGroupBy::default(),
                aggr_exprs,
                filters,
                final_input,
                partial_state_schema,
            )?;
            Ok(Some(Arc::new(final_agg)))
        }
        _ => unreachable!("mode was checked at the top of try_rewrite"),
    }
}

/// Build the scan branch of a partial-coverage split: a `FilteredReadExec`
/// restricted to the uncovered fragments (no `index_input`, the original
/// `full_filter` applied per row) wrapped in `AggregateExec(Partial)` so its
/// partial state can be unioned with the pushdown branch.
fn build_scan_branch(
    filtered_read: &FilteredReadExec,
    options: &FilteredReadOptions,
    uncovered: &RoaringBitmap,
    aggr_exprs: Vec<Arc<AggregateFunctionExpr>>,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    let dataset = filtered_read.dataset().clone();
    let uncovered_fragments: Vec<_> = dataset
        .fragments()
        .iter()
        .filter(|f| uncovered.contains(f.id as u32))
        .cloned()
        .collect();
    let mut scan_options = options.clone();
    scan_options.fragments = Some(Arc::new(uncovered_fragments));
    let scan = FilteredReadExec::try_new(dataset, scan_options, None)?;
    let scan: Arc<dyn ExecutionPlan> = Arc::new(scan);
    let scan_schema = scan.schema();
    // Per-aggregate `FILTER (WHERE ...)` placeholders — see the matching
    // comment in `try_rewrite`; we've already rejected any aggregate that
    // carried a filter, so every slot is `None`.
    let filters: Vec<Option<Arc<dyn datafusion::physical_expr::PhysicalExpr>>> =
        (0..aggr_exprs.len()).map(|_| None).collect();
    let partial = AggregateExec::try_new(
        AggregateMode::Partial,
        PhysicalGroupBy::default(),
        aggr_exprs,
        filters,
        scan,
        scan_schema,
    )?;
    Ok(Arc::new(partial))
}

/// Walk through row-preserving wrappers between an `AggregateExec` and the
/// leaf, and return the underlying `FilteredReadExec` if one is reached.
///
/// A wrapper qualifies by reporting [`CardinalityEffect::Equal`] with no fetch:
/// DataFusion's `RepartitionExec` and `CoalesceBatchesExec`, or a custom node a
/// `TableProvider` wraps around the scan. `CoalescePartitionsExec` and
/// `CoalesceBatchesExec` report `Equal` even when a fetch caps their rows,
/// hence the fetch check. Projections must also be identity-or-empty, so no
/// expression is skipped.
fn strip_row_preserving_wrappers(plan: &Arc<dyn ExecutionPlan>) -> Option<&FilteredReadExec> {
    let mut current: &dyn ExecutionPlan = plan.as_ref();
    loop {
        if let Some(filtered_read) = current.downcast_ref::<FilteredReadExec>() {
            return Some(filtered_read);
        }
        if let Some(proj) = current.downcast_ref::<ProjectionExec>() {
            // Empty projections qualify: DataFusion uses one when a `COUNT(*)`'s
            // argument no longer needs any columns.
            let input_schema = proj.input().schema();
            let identity = proj.expr().iter().all(|projection_expr| {
                projection_expr
                    .expr
                    .downcast_ref::<Column>()
                    .is_some_and(|c| c.name() == input_schema.field(c.index()).name())
            });
            if !identity {
                return None;
            }
        }
        if current.fetch().is_some()
            || !matches!(current.cardinality_effect(), CardinalityEffect::Equal)
        {
            return None;
        }
        let [input] = current.children()[..] else {
            return None;
        };
        current = input.as_ref();
    }
}

/// Walk a `ScalarIndexExpr` and intersect the per-leaf `fragment_bitmap`.
///
/// Returns `None` if any leaf is missing a bitmap (coverage unknown). All
/// three combinators (`And`, `Or`, `Not`) reduce to "every leaf must cover the
/// fragment for us to give a definitive answer about it" — i.e. intersection.
fn collect_coverage(expr: &ScalarIndexExpr) -> Option<RoaringBitmap> {
    match expr {
        ScalarIndexExpr::Not(inner) => collect_coverage(inner),
        ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
            let l = collect_coverage(lhs)?;
            let r = collect_coverage(rhs)?;
            Some(l & r)
        }
        ScalarIndexExpr::Query(search) => search.fragment_bitmap.clone(),
    }
}

/// Returns `true` if `af` is `COUNT(<literal>)` with no DISTINCT.
fn is_count_star(af: &Arc<AggregateFunctionExpr>) -> bool {
    if af.fun().name() != "count" {
        return false;
    }
    if af.is_distinct() {
        return false;
    }
    let args = af.expressions();
    if args.len() != 1 {
        return false;
    }
    let Some(lit) = args[0].downcast_ref::<Literal>() else {
        return false;
    };
    // `COUNT(NULL)` would always return 0; rule it out so we don't accidentally
    // produce a wrong answer if the planner ever lets it through.
    !lit.value().is_null()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{Int64Type, UInt64Type};
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::{ExecutionPlan, displayable};
    use futures::TryStreamExt;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::gen_batch;
    use lance_index::IndexType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::scanner::AggregateExpr;
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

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

    fn plan_contains_pushdown(plan: &Arc<dyn ExecutionPlan>) -> bool {
        let mut found = false;
        plan.apply(|node| {
            if node.is::<CountFromMaskExec>() {
                found = true;
                Ok(TreeNodeRecursion::Stop)
            } else {
                Ok(TreeNodeRecursion::Continue)
            }
        })
        .unwrap();
        found
    }

    fn plan_contains_union(plan: &Arc<dyn ExecutionPlan>) -> bool {
        let mut found = false;
        plan.apply(|node| {
            if node.is::<UnionExec>() {
                found = true;
                Ok(TreeNodeRecursion::Stop)
            } else {
                Ok(TreeNodeRecursion::Continue)
            }
        })
        .unwrap();
        found
    }

    async fn run_count(
        scanner: &mut crate::dataset::scanner::Scanner,
    ) -> (Arc<dyn ExecutionPlan>, i64) {
        scanner
            .aggregate(AggregateExpr::builder().count_star().build())
            .unwrap();
        let plan = scanner.create_plan().await.unwrap();
        let stream = datafusion::physical_plan::execute_stream(
            plan.clone(),
            Arc::new(datafusion::execution::TaskContext::default()),
        )
        .unwrap();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        assert_eq!(
            batches.len(),
            1,
            "count plan emitted {} batches",
            batches.len()
        );
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::PrimitiveArray<Int64Type>>()
            .expect("count column should be Int64")
            .value(0);
        (plan, count)
    }

    #[tokio::test]
    async fn rule_fires_on_unfiltered_count_star() {
        let fixture = make_fixture().await;
        let mut scanner = fixture.dataset.scan();
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 40);
        assert!(
            plan_contains_pushdown(&plan),
            "expected CountFromMaskExec in plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_contains_union(&plan),
            "no union expected for unfiltered count, got: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_fires_when_filter_fully_indexed() {
        let fixture = make_fixture().await;
        let mut scanner = fixture.dataset.scan();
        scanner.filter("ordered < 25").unwrap();
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 25);
        assert!(
            plan_contains_pushdown(&plan),
            "expected CountFromMaskExec in plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_contains_union(&plan),
            "no union expected when index covers every fragment, got: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_skips_overlay_block() {
        let fixture = make_fixture().await;
        let mut scanner = fixture.dataset.scan();
        scanner.filter("ordered < 25").unwrap();
        let (plan, _) = run_count(&mut scanner).await;
        let aggregate = plan.downcast_ref::<AggregateExec>().unwrap();
        let mut index_input = None;
        plan.apply(|node| {
            if node.is::<ScalarIndexExec>() {
                index_input = Some(node.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        assert!(index_input.is_some());

        // Value 12 is a hit in fragment 1. The read must exclude it even when
        // an aggregate is placed directly above it without a replay union.
        let options = FilteredReadOptions::basic_full_read(&fixture.dataset).with_overlay_block(
            RowAddrMask::from_block(RowAddrTreeMap::from_iter([u64::from(
                RowAddress::new_from_parts(1, 2),
            )])),
        );
        let read: Arc<dyn ExecutionPlan> = Arc::new(
            FilteredReadExec::try_new(fixture.dataset.clone(), options, index_input).unwrap(),
        );
        let aggregate = AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::default(),
            aggregate.aggr_expr().to_vec(),
            vec![None],
            read.clone(),
            read.schema(),
        )
        .unwrap();
        assert!(try_rewrite(&aggregate).unwrap().is_none());
        let batches = datafusion::physical_plan::collect(
            Arc::new(aggregate),
            Arc::new(datafusion::execution::TaskContext::default()),
        )
        .await
        .unwrap();
        assert_eq!(
            batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap()
                .value(0),
            24
        );
    }

    #[tokio::test]
    async fn rule_fires_when_filter_is_scoped_to_fragment() {
        let fixture = make_fixture().await;
        let mut scanner = fixture.dataset.get_fragments()[1].scan();
        scanner.empty_project().unwrap().with_row_id();
        scanner.filter("ordered < 25").unwrap();

        let (plan, count) = run_count(&mut scanner).await;

        assert_eq!(count, 10);
        assert!(
            plan_contains_pushdown(&plan),
            "expected CountFromMaskExec for a fragment-scoped count: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_contains_union(&plan),
            "no union expected when the index covers the requested fragment, got: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_fires_for_out_of_order_fragments() {
        let fixture = make_fixture().await;
        let fragments = fixture.dataset.fragments();
        let mut scanner = fixture.dataset.scan();
        scanner.with_fragments(vec![fragments[2].clone(), fragments[0].clone()]);
        scanner.filter("ordered < 25").unwrap();

        let scanned_rows = scanner.try_into_batch().await.unwrap().num_rows();
        assert_eq!(scanned_rows, 15);
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, scanned_rows as i64);
        assert!(
            plan_contains_pushdown(&plan),
            "expected CountFromMaskExec for fragments [2, 0]: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn count_matches_scan_for_stale_fragment_descriptor() {
        let fixture = make_fixture().await;
        let mut dataset = fixture.dataset.as_ref().clone();
        let stale_fragment = dataset.fragments()[0].clone();
        dataset.delete("ordered = 0").await.unwrap();
        let dataset = Arc::new(dataset);

        let mut scan = dataset.scan();
        scan.with_fragments(vec![stale_fragment.clone()]);
        scan.filter("ordered < 10").unwrap();
        let scanned_rows = scan.try_into_batch().await.unwrap().num_rows() as i64;

        let mut count_scan = dataset.scan();
        count_scan.with_fragments(vec![stale_fragment]);
        count_scan.filter("ordered < 10").unwrap();
        let (plan, count) = run_count(&mut count_scan).await;

        assert_eq!(count, scanned_rows);
        assert!(
            !plan_contains_pushdown(&plan),
            "a stale fragment descriptor must retain the original scan plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn partial_coverage_count_matches_scan_with_stale_fragments_after_delete() {
        use crate::dataset::WriteParams;
        let fixture = make_fixture().await;
        let extra = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(10),
                lance_datagen::BatchCount::from(1),
            );
        let mut dataset = Dataset::write(
            extra,
            fixture.dataset.uri(),
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let old_frags: Vec<_> = dataset
            .get_fragments()
            .into_iter()
            .map(|f| f.metadata().clone())
            .collect();
        dataset.delete("ordered = 0 OR ordered = 15").await.unwrap();
        let dataset = Arc::new(dataset);

        let mut scan = dataset.scan();
        scan.with_fragments(old_frags.clone());
        scan.filter("ordered < 100").unwrap();
        let scanned_rows = scan.try_into_batch().await.unwrap().num_rows() as i64;

        let mut count_scan = dataset.scan();
        count_scan.with_fragments(old_frags);
        count_scan.filter("ordered < 100").unwrap();
        let (plan, count) = run_count(&mut count_scan).await;

        assert_eq!(count, scanned_rows);
        assert!(
            !plan_contains_pushdown(&plan),
            "stale fragments after delete must not fire count pushdown: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn count_sees_appended_fragment_after_manifest_replacement() {
        use crate::dataset::WriteParams;
        let fixture = make_fixture().await;
        let mut old_ds = fixture.dataset.as_ref().clone();

        let extra = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(10),
                lance_datagen::BatchCount::from(1),
            );
        let new_ds = Dataset::write(
            extra,
            fixture.dataset.uri(),
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Replacing the pub manifest field directly leaves table_state.fragment_bitmap stale.
        old_ds.manifest = new_ds.manifest.clone();
        let old_ds = Arc::new(old_ds);

        let mut scan = old_ds.scan();
        scan.filter("ordered < 100").unwrap();
        let scanned_rows = scan.try_into_batch().await.unwrap().num_rows() as i64;
        assert_eq!(scanned_rows, 50);

        let mut count_scan = old_ds.scan();
        count_scan.filter("ordered < 100").unwrap();
        let (_plan, count) = run_count(&mut count_scan).await;
        assert_eq!(count, scanned_rows);
    }

    #[tokio::test]
    async fn scoped_count_sees_appended_fragment_after_manifest_replacement() {
        use crate::dataset::WriteParams;
        let fixture = make_fixture().await;
        let mut old_ds = fixture.dataset.as_ref().clone();

        let extra = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(3),
                lance_datagen::BatchCount::from(1),
            );
        let new_ds = Dataset::write(
            extra,
            fixture.dataset.uri(),
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Replacing the pub manifest field directly leaves table_state.fragment_bitmap stale.
        old_ds.manifest = new_ds.manifest.clone();

        let fragment = old_ds.fragments().last().unwrap().clone();
        let mut scanner = old_ds.scan();
        scanner.with_fragments(vec![fragment]);
        let scanned_rows = scanner.try_into_batch().await.unwrap().num_rows();
        assert_eq!(scanned_rows, 3);

        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(
            count,
            scanned_rows as i64,
            "scoped count after manifest replacement: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn scoped_count_falls_back_for_legacy_duplicate_fragment_ids() {
        use crate::dataset::WriteParams;
        let fixture = make_fixture().await;
        let extra = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(3),
                lance_datagen::BatchCount::from(1),
            );
        let mut dataset = Dataset::write(
            extra,
            fixture.dataset.uri(),
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let fragments = dataset.fragments().clone();
        let mut duplicate = fragments[4].clone();
        duplicate.id = fragments[0].id;
        let manifest = Arc::make_mut(&mut dataset.manifest);
        manifest.writer_version = None;
        manifest.fragments = Arc::new(vec![
            fragments[1].clone(),
            fragments[0].clone(),
            duplicate,
            fragments[2].clone(),
            fragments[3].clone(),
        ]);
        let table = dataset
            .table_view()
            .with_manifest_view(dataset.manifest.clone());
        let dataset = Dataset::from_table(table, dataset.session.clone());
        assert_eq!(dataset.fragment_bitmap().len(), 4);

        let mut scanner = dataset.scan();
        scanner.with_fragments(vec![fragments[0].clone()]);
        let scanned_rows = scanner.try_into_batch().await.unwrap().num_rows();
        assert_eq!(scanned_rows, 10);

        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, scanned_rows as i64);
        assert!(
            !plan_contains_pushdown(&plan),
            "duplicate-ID manifest must stay on scan path: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_emits_split_plan_for_partial_index_coverage() {
        // Appending a fifth fragment leaves it unindexed: normal counts must
        // scan it, while fast searches must exclude it.
        use crate::dataset::WriteParams;
        let fixture = make_fixture().await;
        let extra = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(10),
                lance_datagen::BatchCount::from(1),
            );
        let dataset = Dataset::write(
            extra,
            fixture.dataset.uri(),
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let dataset = Arc::new(dataset);

        let mut scanner = dataset.scan();
        scanner.filter("ordered < 100").unwrap();
        let (plan, count) = run_count(&mut scanner).await;
        // 5 fragments × 10 rows, all match `< 100`.
        assert_eq!(count, 50);
        assert!(
            plan_contains_pushdown(&plan),
            "expected pushdown branch in split plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_contains_union(&plan),
            "expected UnionExec for partial-coverage split, got: {}",
            displayable(plan.as_ref()).indent(true)
        );

        let fragments = dataset.fragments();
        let mut indexed_fragment_scanner = dataset.scan();
        indexed_fragment_scanner
            .with_fragments(vec![fragments[1].clone()])
            .filter("ordered < 100")
            .unwrap();
        let (plan, count) = run_count(&mut indexed_fragment_scanner).await;
        assert_eq!(count, 10);
        assert!(
            plan_contains_pushdown(&plan),
            "expected pushdown when the index covers the requested fragment: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_contains_union(&plan),
            "unindexed fragments outside the requested scope must not add a scan branch: {}",
            displayable(plan.as_ref()).indent(true)
        );

        let mut mixed_fragment_scanner = dataset.scan();
        mixed_fragment_scanner
            .with_fragments(vec![fragments[1].clone(), fragments[4].clone()])
            .filter("ordered < 100")
            .unwrap();
        let (plan, count) = run_count(&mut mixed_fragment_scanner).await;
        assert_eq!(count, 20);
        assert!(
            plan_contains_pushdown(&plan),
            "expected pushdown for the indexed requested fragment: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_contains_union(&plan),
            "expected a scan branch for the unindexed requested fragment: {}",
            displayable(plan.as_ref()).indent(true)
        );

        let mut fast_search_scanner = dataset.scan();
        fast_search_scanner
            .fast_search()
            .filter("ordered < 15")
            .unwrap();
        let (plan, count) = run_count(&mut fast_search_scanner).await;
        assert_eq!(count, 15);
        assert!(
            plan_contains_pushdown(&plan),
            "expected pushdown for a fast search: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_contains_union(&plan),
            "a fast search must not add a scan branch for unindexed fragments: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[rstest]
    #[case::address_row_ids(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn rule_skips_a_row_id_selection(#[case] stable_row_ids: bool) {
        // A row-id prefilter and a `_rowid IN` filter both become a
        // OneShotExec index input, so count pushdown must leave the read in place.
        use crate::dataset::WriteParams;
        let dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(3),
                Some(WriteParams {
                    max_rows_per_file: 3,
                    enable_stable_row_ids: stable_row_ids,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // Both selections are keyed in `_rowid` space: the row's position under
        // stable row ids, its address otherwise.
        let row_ids = [(0, 0), (0, 1), (1, 2)].map(|(fragment_id, row_offset)| {
            if stable_row_ids {
                u64::from(fragment_id * 3 + row_offset)
            } else {
                u64::from(RowAddress::new_from_parts(fragment_id, row_offset))
            }
        });
        let mut scanner = dataset.scan();
        scanner.with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
            row_ids,
        )));
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 3);
        assert!(
            !plan_contains_pushdown(&plan),
            "rule must not fire on a row-id prefilter, got plan: {}",
            displayable(plan.as_ref()).indent(true)
        );

        let row_id_list = row_ids.map(|row_id| row_id.to_string()).join(", ");
        let mut row_id_scanner = dataset.scan();
        row_id_scanner
            .filter(&format!("_rowid IN ({row_id_list})"))
            .unwrap();
        let (plan, count) = run_count(&mut row_id_scanner).await;
        assert_eq!(count, 3);
        assert!(
            !plan_contains_pushdown(&plan),
            "rule must not fire on a row-id selection, got plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_fires_with_stable_row_ids() {
        // Unfiltered count, stable row ids, with a deletion.
        use crate::dataset::WriteParams;
        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset_with_params(
                tmp.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset.delete("ordered = 0").await.unwrap();
        let dataset = Arc::new(dataset);

        let mut scanner = dataset.scan();
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 19);
        assert!(
            plan_contains_pushdown(&plan),
            "rule should fire under stable row IDs, got plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_fires_with_stable_row_ids_and_filter() {
        // Indexed filter, stable row ids, deletions spread across fragments --
        // the case the pre-fix code got wrong (dropped rows in fragments > 0).
        use crate::dataset::WriteParams;
        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .into_dataset_with_params(
                tmp.as_str(),
                FragmentCount::from(3),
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
        // Delete one row from fragment 1 and one from fragment 2.
        dataset
            .delete("ordered = 15 OR ordered = 25")
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        let mut scanner = dataset.scan();
        // Matches every row across all three fragments; with the two deletions
        // the live count is 28.
        scanner.filter("ordered >= 0").unwrap();
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 28);
        assert!(
            plan_contains_pushdown(&plan),
            "rule should fire under stable row IDs with a filter, got plan: {}",
            displayable(plan.as_ref()).indent(true)
        );

        let mut fragment_scanner = dataset.scan();
        fragment_scanner
            .with_fragments(vec![dataset.fragments()[1].clone()])
            .filter("ordered >= 0")
            .unwrap();
        let (plan, count) = run_count(&mut fragment_scanner).await;
        assert_eq!(count, 9);
        assert!(
            plan_contains_pushdown(&plan),
            "rule should push down a fragment-scoped count under stable row IDs: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_skips_when_filter_needs_refine() {
        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("ordered", lance_datagen::array::step::<UInt64Type>())
            .col("unindexed", lance_datagen::array::step::<UInt64Type>())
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
        let dataset = Arc::new(dataset);

        let mut scanner = dataset.scan();
        scanner.filter("unindexed > 5").unwrap();
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 34);
        assert!(
            !plan_contains_pushdown(&plan),
            "rule should not fire with non-indexed filter, got plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_skips_when_index_is_inexact() {
        // A zone map can overestimate matches. Keep the scan's recheck
        // instead of passing a candidate mask to CountFromMaskExec.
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
                IndexType::ZoneMap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                true,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        let mut scanner = dataset.scan();
        scanner.filter("ordered < 25").unwrap();
        let (plan, count) = run_count(&mut scanner).await;
        assert_eq!(count, 25);
        assert!(
            !plan_contains_pushdown(&plan),
            "rule must not fire when the index produces inexact (needs_recheck) results, \
             got plan: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }

    #[tokio::test]
    async fn rule_skips_count_with_group_by() {
        let fixture = make_fixture().await;
        let mut scanner = fixture.dataset.scan();
        scanner
            .aggregate(
                AggregateExpr::builder()
                    .group_by("ordered")
                    .count_star()
                    .build(),
            )
            .unwrap();
        let plan = scanner.create_plan().await.unwrap();
        assert!(
            !plan_contains_pushdown(&plan),
            "rule should not fire for GROUP BY: {}",
            displayable(plan.as_ref()).indent(true)
        );
    }
}
