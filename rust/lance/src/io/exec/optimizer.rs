// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance Physical Optimizer Rules

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use super::TakeExec;
use super::filtered_read::FilteredReadExec;
use arrow_schema::Schema as ArrowSchema;
#[allow(deprecated)]
use datafusion::physical_plan::coalesce_batches::CoalesceBatchesExec;
use datafusion::physical_plan::replace_children_if_necessary;
use datafusion::{
    common::{
        JoinSide,
        tree_node::{Transformed, TransformedResult, TreeNode},
    },
    config::ConfigOptions,
    error::Result as DFResult,
    physical_optimizer::{
        PhysicalOptimizerRule,
        enforce_distribution::{
            DistributionContext, PlanWithKeyRequirements, adjust_input_keys_ordering,
            ensure_distribution, reorder_join_keys_to_inputs,
        },
        optimizer::PhysicalOptimizer,
    },
    physical_plan::{
        ExecutionPlan,
        joins::HashJoinExec,
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
    },
};
use datafusion_physical_expr::{PhysicalExpr, expressions::Column, utils::collect_columns};
use lance_core::utils::tokio::{
    get_global_num_compute_intensive_cpus, get_num_compute_intensive_cpus,
};
use lance_datafusion::dictionary_keys::{narrow_dictionary_keys, widen_dictionary_keys};

/// Rule that eliminates take nodes that are immediately followed by another
/// take node, fetching the union of the columns in a single node instead.
///
/// A "take" is either a [TakeExec] (legacy storage) or a [FilteredReadExec]
/// with a row-stream source (see `FilteredReadExec::row_stream_input`); the
/// scanner emits stacked takes in some plan shapes (e.g. filter columns then
/// projection columns).
#[derive(Debug)]
pub struct CoalesceTake;

impl CoalesceTake {
    /// Whether `plan` is a take node this rule knows how to collapse
    fn as_take(plan: &Arc<dyn ExecutionPlan>) -> Option<&dyn ExecutionPlan> {
        if plan.downcast_ref::<TakeExec>().is_some() {
            Some(plan.as_ref())
        } else if let Some(filtered_read) = plan.downcast_ref::<FilteredReadExec>() {
            filtered_read
                .row_stream_input()
                .is_some()
                .then_some(plan.as_ref())
        } else {
            None
        }
    }

    fn field_order_differs(old_schema: &ArrowSchema, new_schema: &ArrowSchema) -> bool {
        old_schema.fields.len() != new_schema.fields.len()
            || old_schema
                .fields
                .iter()
                .zip(&new_schema.fields)
                .any(|(old, new)| old.name() != new.name())
    }

    fn remap_collapsed_output(
        old_schema: &ArrowSchema,
        new_schema: &ArrowSchema,
        plan: Arc<dyn ExecutionPlan>,
    ) -> Arc<dyn ExecutionPlan> {
        let mut project_exprs = Vec::with_capacity(old_schema.fields.len());
        for field in &old_schema.fields {
            project_exprs.push((
                Arc::new(Column::new_with_schema(field.name(), new_schema).unwrap())
                    as Arc<dyn PhysicalExpr>,
                field.name().clone(),
            ));
        }
        Arc::new(ProjectionExec::try_new(project_exprs, plan).unwrap())
    }

    /// Collapse two stacked takes into one, or return None when the rebuilt
    /// node would not produce every column of the original output (the
    /// rebuild re-derives what to fetch from the outer take's projection, so
    /// a column only the inner take fetched can go missing if the outer
    /// projection doesn't cover it)
    fn collapse_takes(
        inner_take: &dyn ExecutionPlan,
        outer_take: &dyn ExecutionPlan,
        outer_exec: Arc<dyn ExecutionPlan>,
    ) -> Option<Arc<dyn ExecutionPlan>> {
        let inner_take_input = inner_take.children()[0].clone();
        let old_output_schema = outer_take.schema();
        let collapsed = replace_children_if_necessary(outer_exec, vec![inner_take_input]).ok()?;
        let new_output_schema = collapsed.schema();

        if old_output_schema
            .fields()
            .iter()
            .any(|field| new_output_schema.field_with_name(field.name()).is_err())
        {
            return None;
        }

        // It's possible that collapsing the take can change the field order.  This disturbs DF's planner and
        // so we must restore it.
        if Self::field_order_differs(&old_output_schema, &new_output_schema) {
            Some(Self::remap_collapsed_output(
                &old_output_schema,
                &new_output_schema,
                collapsed,
            ))
        } else {
            Some(collapsed)
        }
    }
}

impl PhysicalOptimizerRule for CoalesceTake {
    #[allow(deprecated)]
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_down(|plan| {
                if let Some(outer_take) = Self::as_take(&plan) {
                    let child = outer_take.children()[0];
                    // Case 1: take -> take
                    if let Some(inner_take) = Self::as_take(child) {
                        if let Some(collapsed) =
                            Self::collapse_takes(inner_take, outer_take, plan.clone())
                        {
                            return Ok(Transformed::yes(collapsed));
                        }
                    // Case 2: take -> CoalesceBatchesExec -> take
                    } else if let Some(exec_child) = child.downcast_ref::<CoalesceBatchesExec>() {
                        let inner_child = exec_child.children()[0].clone();
                        if let Some(inner_take) = Self::as_take(&inner_child)
                            && let Some(collapsed) =
                                Self::collapse_takes(inner_take, outer_take, plan.clone())
                        {
                            return Ok(Transformed::yes(collapsed));
                        }
                    }
                }
                Ok(Transformed::no(plan))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "coalesce_take"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Rule that eliminates [ProjectionExec] nodes that projects all columns
/// from its input with no additional expressions.
#[derive(Debug)]
pub struct SimplifyProjection;

impl PhysicalOptimizerRule for SimplifyProjection {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_down(|plan| {
                if let Some(proj) = plan.downcast_ref::<ProjectionExec>() {
                    let children = proj.children();
                    if children.len() != 1 {
                        return Ok(Transformed::no(plan));
                    }

                    let input = children[0];

                    // TODO: we could try to coalesce consecutive projections, something for later
                    // For now, we just keep things simple and only remove NoOp projections

                    // output has different schema, projection needed
                    if input.schema() != proj.schema() {
                        return Ok(Transformed::no(plan));
                    }

                    if proj.expr().iter().enumerate().all(|(index, proj_expr)| {
                        if let Some(expr) = proj_expr.expr.downcast_ref::<Column>() {
                            // no renaming, no reordering
                            expr.index() == index && expr.name() == proj_expr.alias
                        } else {
                            false
                        }
                    }) {
                        return Ok(Transformed::yes(input.clone()));
                    }
                }
                Ok(Transformed::no(plan))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "simplify_projection"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Rule that inserts exchange nodes (`RepartitionExec`, `CoalescePartitionsExec`)
/// where needed to satisfy each node's input distribution requirements.
///
/// This is DataFusion's former `EnforceDistribution` rule. DataFusion 55 folded it
/// into `EnsureRequirements`, which also enforces sort requirements and removes
/// any sort a node above it does not declare it needs. Many Lance nodes do not
/// declare whether they maintain their input order (e.g. `TakeExec`), so that
/// rule drops sorts Lance relies on, such as the score ordering of full-text
/// search results. Until those nodes declare their ordering, only enforce
/// distribution. See <https://github.com/lance-format/lance/issues/9647>.
#[derive(Debug, Default)]
pub struct EnforceDistribution;

impl PhysicalOptimizerRule for EnforceDistribution {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let plan = if config.optimizer.top_down_join_key_reordering {
            PlanWithKeyRequirements::new_default(plan)
                .transform_down(adjust_input_keys_ordering)
                .data()?
                .plan
        } else {
            plan.transform_up(|plan| Ok(Transformed::yes(reorder_join_keys_to_inputs(plan)?)))
                .data()?
        };

        // Distribution enforcement needs to be applied bottom-up.
        Ok(DistributionContext::new_default(plan)
            .transform_up(|context| ensure_distribution(context, config))
            .data()?
            .plan)
    }

    fn name(&self) -> &str {
        "EnforceDistribution"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Rule that sorts, joins and repartitions rows with 32-bit dictionary keys.
///
/// These operators put rows of many batches into one, which needs one dictionary
/// with the values of all its rows. Every fragment has dictionaries of its own, so
/// the values may not fit the key type of the column. Arrow also reports that for
/// values that do fit, because it merges dictionaries without finding every
/// duplicate. The output gets the column types back, in smaller batches where needed.
#[derive(Debug)]
pub struct WidenDictionaryKeys;

impl WidenDictionaryKeys {
    fn gathers_rows(plan: &Arc<dyn ExecutionPlan>) -> bool {
        plan.downcast_ref::<SortExec>().is_some()
            || plan.downcast_ref::<SortPreservingMergeExec>().is_some()
            || plan.downcast_ref::<RepartitionExec>().is_some()
            || plan.downcast_ref::<HashJoinExec>().is_some()
    }

    /// Whether the keys or the filter of `join` read a column that has another type
    /// in `inputs`. They are bound to the types of the join's own inputs.
    fn changes_join_condition(join: &HashJoinExec, inputs: &[Arc<dyn ExecutionPlan>]) -> bool {
        let (left, right) = (join.left().schema(), join.right().schema());
        let (new_left, new_right) = (inputs[0].schema(), inputs[1].schema());
        let left_changes =
            |index: usize| left.field(index).data_type() != new_left.field(index).data_type();
        let right_changes =
            |index: usize| right.field(index).data_type() != new_right.field(index).data_type();
        let changes_keys = join.on().iter().any(|(left_key, right_key)| {
            collect_columns(left_key)
                .iter()
                .any(|column| left_changes(column.index()))
                || collect_columns(right_key)
                    .iter()
                    .any(|column| right_changes(column.index()))
        });
        changes_keys
            || join.filter().is_some_and(|filter| {
                filter
                    .column_indices()
                    .iter()
                    .any(|column| match column.side {
                        JoinSide::Left => left_changes(column.index),
                        JoinSide::Right => right_changes(column.index),
                        JoinSide::None => false,
                    })
            })
    }
}

impl PhysicalOptimizerRule for WidenDictionaryKeys {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            if !Self::gathers_rows(&plan) {
                return Ok(Transformed::no(plan));
            }
            let inputs = plan
                .children()
                .into_iter()
                .map(|input| widen_dictionary_keys(input.clone()))
                .collect::<Vec<_>>();
            let is_unchanged = plan
                .children()
                .into_iter()
                .zip(&inputs)
                .all(|(input, widened)| Arc::ptr_eq(input, widened));
            if is_unchanged
                || plan
                    .downcast_ref::<HashJoinExec>()
                    .is_some_and(|join| Self::changes_join_condition(join, &inputs))
            {
                return Ok(Transformed::no(plan));
            }
            let schema = plan.schema();
            let widened = replace_children_if_necessary(plan.clone(), inputs)?;
            let restored = narrow_dictionary_keys(widened, &schema)?;
            // Columns are restored by name, and a join can have two of one name.
            if restored.schema() != schema {
                return Ok(Transformed::no(plan));
            }
            Ok(Transformed::yes(restored))
        })
        .data()
    }

    fn name(&self) -> &str {
        "widen_dictionary_keys"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

static PHYSICAL_OPTIMIZER: LazyLock<PhysicalOptimizer> = LazyLock::new(|| {
    PhysicalOptimizer::with_rules(vec![
        // Rewrite `COUNT(*)`-style aggregates into CountFromMaskExec so they
        // can be answered without scanning column data. Runs before the
        // generic rules so they don't see the rewritten subtree.
        Arc::new(crate::io::exec::count_pushdown::CountPushdown),
        Arc::new(crate::io::exec::optimizer::CoalesceTake),
        Arc::new(crate::io::exec::optimizer::SimplifyProjection),
        // Push down limit into FilteredReadExec and other Execs via with_fetch()
        Arc::new(datafusion::physical_optimizer::limit_pushdown::LimitPushdown::new()),
        // Insert exchange nodes (RepartitionExec, CoalescePartitionsExec) where needed
        // to satisfy distribution requirements as exec nodes migrate to multi-partition output.
        Arc::new(EnforceDistribution),
        // Strip the `OutputRequirementExec` a plan may state its ordering with;
        // it cannot execute
        Arc::new(
            datafusion::physical_optimizer::output_requirements::OutputRequirements::new_remove_mode(),
        ),
    ])
});

static DEFAULT_OPTIMIZER_CONFIGS: LazyLock<[[ConfigOptions; 2]; 2]> = LazyLock::new(|| {
    let default_partitions = get_global_num_compute_intensive_cpus();
    let make = |enable_round_robin_repartition: bool, prefer_existing_sort: bool| {
        let mut options = ConfigOptions::default();
        options.execution.target_partitions = default_partitions;
        options.optimizer.enable_round_robin_repartition = enable_round_robin_repartition;
        options.optimizer.prefer_existing_sort = prefer_existing_sort;
        options
    };
    [
        [make(false, false), make(false, true)],
        [make(true, false), make(true, true)],
    ]
});

/// Shared static [`PhysicalOptimizer`] instance for internal scanner callers,
/// avoiding per-query rule `Vec` and `Arc` allocations.
pub fn physical_optimizer() -> &'static PhysicalOptimizer {
    &PHYSICAL_OPTIMIZER
}

/// Borrow a cached [`ConfigOptions`] when the effective partition count matches
/// the process-wide default, or clone a template when an explicit
/// `target_parallelism` or task-local `with_compute_concurrency` scope differs.
pub fn optimizer_config(
    target_parallelism: Option<usize>,
    enable_round_robin_repartition: bool,
    prefer_existing_sort: bool,
) -> Cow<'static, ConfigOptions> {
    let cached = &DEFAULT_OPTIMIZER_CONFIGS[usize::from(enable_round_robin_repartition)]
        [usize::from(prefer_existing_sort)];
    let effective_partitions = target_parallelism.unwrap_or_else(get_num_compute_intensive_cpus);
    if effective_partitions == cached.execution.target_partitions {
        Cow::Borrowed(cached)
    } else {
        let mut options = cached.clone();
        options.execution.target_partitions = effective_partitions;
        Cow::Owned(options)
    }
}

pub fn get_physical_optimizer() -> PhysicalOptimizer {
    PHYSICAL_OPTIMIZER.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use arrow_select::concat::concat_batches;
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::TryStreamExt;
    use lance_core::ROW_ID;
    use lance_core::datatypes::OnMissing;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::exec::OneShotExec;
    use lance_file::version::LanceFileVersion;

    use crate::dataset::{Dataset, WriteParams};
    use crate::io::exec::filtered_read::{FilteredReadExec, FilteredReadOptions};

    /// 20 rows, one fragment, columns i (Int32) and s (Utf8)
    async fn fixture(storage_version: LanceFileVersion) -> (Arc<Dataset>, TempStrDir) {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("s", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..20)),
                Arc::new(StringArray::from_iter_values(
                    (0..20).map(|v| format!("s-{v}")),
                )),
            ],
        )
        .unwrap();
        let tmp_dir = TempStrDir::default();
        let uri = tmp_dir.as_str();
        let params = WriteParams {
            data_storage_version: Some(storage_version),
            ..Default::default()
        };
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(reader, uri, Some(params)).await.unwrap();
        (Arc::new(Dataset::open(uri).await.unwrap()), tmp_dir)
    }

    /// An input plan producing one batch of `_rowid` keys
    fn keys_input(keys: Vec<u64>) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            ROW_ID,
            DataType::UInt64,
            true,
        )]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt64Array::from(keys))]).unwrap();
        let stream = futures::stream::iter(vec![Ok(batch)]);
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        Arc::new(OneShotExec::new(stream))
    }

    fn row_stream_take(
        dataset: &Arc<Dataset>,
        input: Arc<dyn ExecutionPlan>,
        columns: &[&str],
    ) -> Arc<dyn ExecutionPlan> {
        // Mirror Scanner::take: full target projection, carried identity kept
        let mut projection = dataset
            .empty_projection()
            .union_columns(columns, OnMissing::Error)
            .unwrap();
        projection.with_row_id = true;
        Arc::new(
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(input),
            )
            .unwrap(),
        )
    }

    async fn run(plan: &Arc<dyn ExecutionPlan>) -> RecordBatch {
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        concat_batches(&schema, batches.iter()).unwrap()
    }

    fn count_takes(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let self_count = CoalesceTake::as_take(plan).map(|_| 1).unwrap_or(0);
        self_count
            + plan
                .children()
                .iter()
                .map(|child| count_takes(child))
                .sum::<usize>()
    }

    /// Stacked row-stream takes collapse into one node fetching both takes'
    /// columns, preserving the output schema and values
    #[tokio::test]
    async fn collapse_row_stream_takes() {
        let (dataset, _tmp) = fixture(LanceFileVersion::Stable).await;

        // OneShotExec inputs are single-use: build the plan fresh per run
        let build = |dataset: &Arc<Dataset>| {
            let inner = row_stream_take(dataset, keys_input(vec![3, 1, 4]), &["s"]);
            row_stream_take(dataset, inner, &["i", "s"])
        };
        let outer = build(&dataset);
        let expected_schema = outer.schema();
        assert_eq!(count_takes(&outer), 2);
        let expected = run(&outer).await;

        let optimized = CoalesceTake
            .optimize(build(&dataset), &ConfigOptions::default())
            .unwrap();
        assert_eq!(count_takes(&optimized), 1);
        assert_eq!(optimized.schema(), expected_schema);

        let result = run(&optimized).await;
        assert_eq!(result, expected);
        let i_col = result
            .column_by_name("i")
            .unwrap()
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(i_col.values(), &[3, 1, 4]);
    }

    /// When the outer take's projection does not cover a column the inner
    /// take fetched, the collapse is skipped instead of dropping the column
    #[tokio::test]
    async fn collapse_skipped_when_column_would_drop() {
        let (dataset, _tmp) = fixture(LanceFileVersion::Stable).await;

        // Outer target deliberately omits the inner take's "s"
        let build = |dataset: &Arc<Dataset>| {
            let inner = row_stream_take(dataset, keys_input(vec![3, 1, 4]), &["s"]);
            row_stream_take(dataset, inner, &["i"])
        };
        let outer = build(&dataset);
        assert_eq!(count_takes(&outer), 2);
        let expected = run(&outer).await;

        let optimized = CoalesceTake
            .optimize(build(&dataset), &ConfigOptions::default())
            .unwrap();
        assert_eq!(count_takes(&optimized), 2);
        assert_eq!(run(&optimized).await, expected);
        assert!(expected.column_by_name("s").is_some());
    }

    /// Legacy TakeExec pairs still collapse (through the CoalesceBatchesExec
    /// the scanner inserts on that path)
    #[tokio::test]
    async fn collapse_legacy_takes() {
        let (dataset, _tmp) = fixture(LanceFileVersion::Legacy).await;

        let build = |dataset: &Arc<Dataset>| -> Arc<dyn ExecutionPlan> {
            let inner_proj = dataset
                .empty_projection()
                .union_columns(["s"], OnMissing::Error)
                .unwrap();
            let inner: Arc<dyn ExecutionPlan> = Arc::new(
                TakeExec::try_new(dataset.clone(), keys_input(vec![3, 1, 4]), inner_proj)
                    .unwrap()
                    .unwrap(),
            );
            let outer_proj = dataset
                .empty_projection()
                .union_columns(["i", "s"], OnMissing::Error)
                .unwrap();
            Arc::new(
                TakeExec::try_new(dataset.clone(), inner, outer_proj)
                    .unwrap()
                    .unwrap(),
            )
        };
        let outer = build(&dataset);
        let expected_schema = outer.schema();
        assert_eq!(count_takes(&outer), 2);
        let expected = run(&outer).await;

        let optimized = CoalesceTake
            .optimize(build(&dataset), &ConfigOptions::default())
            .unwrap();
        assert_eq!(count_takes(&optimized), 1);
        assert_eq!(optimized.schema(), expected_schema);
        assert_eq!(run(&optimized).await, expected);
    }

    #[test]
    fn cached_optimizer_and_configs_match_defaults() {
        let shared = physical_optimizer();
        let cloned = get_physical_optimizer();
        assert_eq!(shared.rules.len(), cloned.rules.len());
        for (a, b) in shared.rules.iter().zip(cloned.rules.iter()) {
            assert_eq!(a.name(), b.name());
        }
        for enable_rr in [false, true] {
            for prefer_sort in [false, true] {
                let cfg = optimizer_config(None, enable_rr, prefer_sort);
                assert!(matches!(cfg, Cow::Borrowed(_)));
                assert_eq!(cfg.optimizer.enable_round_robin_repartition, enable_rr);
                assert_eq!(cfg.optimizer.prefer_existing_sort, prefer_sort);
                assert_eq!(
                    cfg.execution.target_partitions,
                    get_num_compute_intensive_cpus()
                );
            }
        }
        let custom_partitions = get_num_compute_intensive_cpus() + 1;
        let owned = optimizer_config(Some(custom_partitions), false, true);
        assert!(matches!(owned, Cow::Owned(_)));
        assert_eq!(owned.execution.target_partitions, custom_partitions);
        assert!(!owned.optimizer.enable_round_robin_repartition);
        assert!(owned.optimizer.prefer_existing_sort);
    }

    #[tokio::test]
    async fn cached_optimizer_config_respects_compute_concurrency_scope() {
        use lance_core::utils::tokio::with_compute_concurrency;
        use std::num::NonZeroUsize;

        let global_default = get_global_num_compute_intensive_cpus();
        with_compute_concurrency(NonZeroUsize::new(1).unwrap(), async {
            let scoped = optimizer_config(None, true, false);
            assert_eq!(scoped.execution.target_partitions, 1);
            if global_default > 1 {
                assert!(matches!(scoped, Cow::Owned(_)));
            }
        })
        .await;

        let unscoped = optimizer_config(None, true, false);
        assert!(matches!(unscoped, Cow::Borrowed(_)));
        assert_eq!(unscoped.execution.target_partitions, global_default);
    }
}
