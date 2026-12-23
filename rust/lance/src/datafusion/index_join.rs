// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Replaces a hash join against a Lance table with index lookups when the join
//! reads nothing from the table but its keys and row locators.

use std::any::Any;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::catalog::default_table_source::source_as_provider;
use datafusion::common::DFSchemaRef;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{JoinSide, JoinType, NullEquality};
use datafusion::error::Result as DFResult;
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{
    Expr, Extension, Join, LogicalPlan, TableScan, UserDefinedLogicalNode,
    UserDefinedLogicalNodeCore,
};
use lance_core::{ROW_ADDR, ROW_ID};
use roaring::RoaringBitmap;

use super::lookup_index::LookupIndex;
use crate::Dataset;
use crate::datafusion::LanceTableProvider;
use crate::io::exec::index_join::{
    IndexJoinExec, IndexJoinSpec, TargetColumn, encoded_key_bytes, uncovered_map_bytes,
};
use arrow_schema::DataType;
use lance_table::format::Fragment;

/// The largest estimated map of rows the index does not cover that an index
/// join is planned with. Above it a merge probes the index on the legacy path
/// instead, and `optimize_indices` brings the rows under the index. Execution
/// charges the map to the memory pool rather than to this estimate.
pub const MAX_UNCOVERED_MAP_BYTES: u64 = 50 * 1024 * 1024;

/// Bytes per value assumed for a variable-width key whose width no earlier
/// scan has measured. Deliberately wide: the map cannot spill, so a table of
/// long keys stays on the legacy path until a scan has measured them.
const UNMEASURED_KEY_BYTES: u64 = 256;

/// The rows an index join on `key` matches through its in-memory map.
struct Uncovered {
    /// The live fragments the index does not cover.
    fragments: Vec<Fragment>,
    /// Their rows plus the index's overlay-stale rows.
    rows: u64,
}

/// Whether an index join can serve a join on `key`, whose type is
/// `key_type`, against `dataset` within `max_uncovered_map_bytes`. Merge
/// routing asks this before choosing a plan, so a merge the rule would
/// decline keeps the legacy indexed path rather than scanning the whole
/// table.
pub fn serves_key(
    dataset: &Dataset,
    key: &LookupIndex,
    key_type: &DataType,
    max_uncovered_map_bytes: u64,
) -> bool {
    uncovered_within(dataset, key, key_type, max_uncovered_map_bytes).is_some()
}

/// The rows an index join on `key` must hold in memory, or `None` when it
/// cannot serve the key on this table. Stable row IDs, floating-point and
/// dictionary keys, and maps over `max_uncovered_map_bytes` are ineligible.
fn uncovered_within(
    dataset: &Dataset,
    key: &LookupIndex,
    key_type: &DataType,
    max_uncovered_map_bytes: u64,
) -> Option<Uncovered> {
    // The index treats -0.0 and 0.0 as one key, but the map of uncovered rows
    // compares encoded bits, so the two would match differently.
    // A valid dictionary index may point to a null. Row encoding also
    // expands each reference, so the dictionary width cannot bound the map.
    if dataset.manifest.uses_stable_row_ids()
        || key_type.is_floating()
        || matches!(key_type, DataType::Dictionary(..))
    {
        return None;
    }
    let fragments = uncovered_fragments(dataset, key);
    let uncovered_rows = uncovered_row_count(&fragments, key);
    let value_bytes = key
        .measured_key_bytes
        .map_or(UNMEASURED_KEY_BYTES, |bytes| bytes.ceil() as u64);
    let uncovered_bytes =
        uncovered_map_bytes(uncovered_rows, encoded_key_bytes(key_type, value_bytes));
    if uncovered_bytes > max_uncovered_map_bytes {
        log::warn!(
            "Not joining on the scalar index of '{}': about {uncovered_rows} rows are not \
             covered by it (~{uncovered_bytes} bytes to hold in memory, above the \
             {max_uncovered_map_bytes}-byte limit). Run optimize_indices to bring them \
             under the index.",
            key.column,
        );
        return None;
    }
    Some(Uncovered {
        fragments,
        rows: uncovered_rows,
    })
}

/// How many rows the index join holds in memory for `key`: the rows of the
/// fragments its index does not cover and its overlay-stale rows.
fn uncovered_row_count(uncovered_fragments: &[Fragment], key: &LookupIndex) -> u64 {
    uncovered_fragments
        .iter()
        .map(|fragment| {
            fragment
                .num_rows()
                .or(fragment.physical_rows)
                .map(|rows| rows as u64)
                // A fragment without a row count is too old to estimate.
                .unwrap_or(u64::MAX)
        })
        .chain(key.stale_rows.values().map(RoaringBitmap::len))
        .fold(0u64, u64::saturating_add)
}

/// The live fragments `key`'s index does not cover.
fn uncovered_fragments(dataset: &Dataset, key: &LookupIndex) -> Vec<Fragment> {
    dataset
        .fragments()
        .iter()
        .filter(|fragment| !key.coverage.contains(fragment.id as u32))
        .cloned()
        .collect()
}

/// The table scan `plan` reads, looking through aliases.
fn table_scan(plan: &LogicalPlan) -> Option<&TableScan> {
    match plan {
        LogicalPlan::SubqueryAlias(alias) => table_scan(&alias.input),
        LogicalPlan::TableScan(scan) => Some(scan),
        _ => None,
    }
}

/// A recreated table can reuse both the URI and numeric version.
fn same_dataset(a: &Dataset, b: &Dataset) -> bool {
    a.uri() == b.uri() && crate::io::exec::column_width::same_snapshot(a, b)
}

/// Rewrites a join with a Lance table on either side into an [`IndexJoinNode`].
///
/// An outer join must preserve only the probe input.
/// It must join one plain column per side with
/// [`NullEquality::NullEqualsNothing`] and no extra filter, against this
/// rule's table and key column, and the table scan must read only the key,
/// `_rowid` and `_rowaddr`. Run it after projection pushdown has pruned the scan.
#[derive(Debug)]
pub struct IndexJoinRule {
    dataset: Arc<Dataset>,
    key: Arc<LookupIndex>,
    max_uncovered_map_bytes: u64,
}

impl IndexJoinRule {
    /// A rule joining `dataset` through `key`, while the map of the rows
    /// `key` does not cover is estimated within `max_uncovered_map_bytes`.
    pub fn new(dataset: Arc<Dataset>, key: Arc<LookupIndex>, max_uncovered_map_bytes: u64) -> Self {
        Self {
            dataset,
            key,
            max_uncovered_map_bytes,
        }
    }

    fn plan(&self, join: &Join) -> Option<IndexJoinNode> {
        if join.filter.is_some()
            || join.null_equality != NullEquality::NullEqualsNothing
            || join.null_aware
        {
            return None;
        }
        // Merge may put either input on the left to choose the hash build side.
        // An index probe can preserve unmatched input rows, never unmatched targets.
        match join.join_type {
            JoinType::Right => self.plan_target(join, JoinSide::Left),
            JoinType::Left => self.plan_target(join, JoinSide::Right),
            JoinType::Inner => self
                .plan_target(join, JoinSide::Left)
                .or_else(|| self.plan_target(join, JoinSide::Right)),
            _ => None,
        }
    }

    fn plan_target(&self, join: &Join, target_side: JoinSide) -> Option<IndexJoinNode> {
        let [(Expr::Column(left_key), Expr::Column(right_key))] = join.on.as_slice() else {
            return None;
        };
        let (target, target_key, input, input_key) = match target_side {
            JoinSide::Left => (&join.left, left_key, &join.right, right_key),
            JoinSide::Right => (&join.right, right_key, &join.left, left_key),
            JoinSide::None => return None,
        };
        let scan = table_scan(target)?;
        if !scan.filters.is_empty() || scan.fetch.is_some() {
            return None;
        }
        let provider: Arc<dyn Any + Send + Sync> = source_as_provider(&scan.source).ok()?;
        let provider = provider.downcast::<LanceTableProvider>().ok()?;
        if target_key.name != self.key.column {
            return None;
        }
        let dataset = provider.dataset();
        if !same_dataset(&dataset, &self.dataset) {
            return None;
        }

        let (_, target_field) = target
            .schema()
            .qualified_field_from_column(target_key)
            .ok()?;
        let (_, input_field) = input.schema().qualified_field_from_column(input_key).ok()?;
        if target_field.data_type() != input_field.data_type() {
            return None;
        }
        let key = self.key.clone();

        let output_columns = target
            .schema()
            .fields()
            .iter()
            .map(|field| match field.name().as_str() {
                ROW_ID => Some(TargetColumn::RowId),
                ROW_ADDR => Some(TargetColumn::RowAddr),
                name if name == target_key.name => Some(TargetColumn::Key),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;

        let uncovered = uncovered_within(
            &dataset,
            &key,
            target_field.data_type(),
            self.max_uncovered_map_bytes,
        )?;

        let spec = IndexJoinSpec {
            provider,
            join_type: join.join_type,
            target_side,
            key,
            output_columns,
            uncovered_fragments: uncovered.fragments,
            uncovered_rows: uncovered.rows,
        };
        Some(IndexJoinNode {
            input: input.as_ref().clone(),
            spec: Arc::new(spec),
            input_key: input_key.clone(),
            schema: join.schema.clone(),
        })
    }
}

impl OptimizerRule for IndexJoinRule {
    fn name(&self) -> &str {
        "index_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DFResult<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(join) = &plan else {
            return Ok(Transformed::no(plan));
        };
        Ok(match self.plan(join) {
            Some(node) => Transformed::yes(LogicalPlan::Extension(Extension {
                node: Arc::new(node),
            })),
            None => Transformed::no(plan),
        })
    }
}

/// A join planned by [`IndexJoinRule`]: its only input is the non-table side
/// of the replaced join, and its schema is the replaced join's.
#[derive(Debug)]
pub struct IndexJoinNode {
    input: LogicalPlan,
    spec: Arc<IndexJoinSpec>,
    input_key: datafusion::common::Column,
    schema: DFSchemaRef,
}

impl PartialEq for IndexJoinNode {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.spec, &other.spec)
            && self.input == other.input
            && self.input_key == other.input_key
            && self.schema == other.schema
    }
}

impl Eq for IndexJoinNode {}

impl Hash for IndexJoinNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.spec).hash(state);
        self.input.hash(state);
        self.input_key.hash(state);
    }
}

impl PartialOrd for IndexJoinNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if Arc::ptr_eq(&self.spec, &other.spec)
            && self.input_key == other.input_key
            && self.schema == other.schema
        {
            self.input.partial_cmp(&other.input)
        } else {
            None
        }
    }
}

impl UserDefinedLogicalNodeCore for IndexJoinNode {
    fn name(&self) -> &str {
        "IndexJoin"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "IndexJoin: type={}, on=[{} = {}]",
            self.spec.join_type, self.spec.key.column, self.input_key
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> DFResult<Self> {
        if !exprs.is_empty() || inputs.len() != 1 {
            return Err(datafusion::error::DataFusionError::Internal(
                "IndexJoinNode takes one input and no expressions".to_string(),
            ));
        }
        Ok(Self {
            input: inputs.remove(0),
            spec: self.spec.clone(),
            input_key: self.input_key.clone(),
            schema: self.schema.clone(),
        })
    }

    fn necessary_children_exprs(&self, _output_columns: &[usize]) -> Option<Vec<Vec<usize>>> {
        // Every input column passes through to the output, whose schema is
        // fixed, so none can be pruned.
        Some(vec![(0..self.input.schema().fields().len()).collect()])
    }
}

pub struct IndexJoinPlanner;

#[async_trait]
impl ExtensionPlanner for IndexJoinPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session: &dyn Session,
        _planning_ctx: &PhysicalPlanningContext,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(node) = node.as_any().downcast_ref::<IndexJoinNode>() else {
            return Ok(None);
        };
        let input_key = node.input.schema().index_of_column(&node.input_key)?;
        Ok(Some(Arc::new(IndexJoinExec::try_new(
            physical_inputs[0].clone(),
            node.spec.clone(),
            input_key,
            Arc::new(node.schema.as_arrow().clone()),
        )?)))
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use arrow_select::concat::concat_batches;
    use datafusion::common::JoinType;
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::physical_planner::DefaultPhysicalPlanner;
    use datafusion::prelude::{SessionConfig, SessionContext, col};
    use lance_datagen::array;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    use super::*;
    use crate::datafusion::lookup_index::load_lookup_index;
    use crate::dataset::WriteParams;
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    /// An index join rule for `dataset`'s index on `column`.
    async fn index_join_rule(dataset: &Arc<Dataset>, column: &str, limit: u64) -> IndexJoinRule {
        let key = load_lookup_index(dataset, column).await.unwrap().unwrap();
        IndexJoinRule::new(dataset.clone(), Arc::new(key), limit)
    }

    #[tokio::test]
    async fn test_same_version_different_snapshot() {
        let dataset = lance_datagen::gen_batch()
            .col("id", array::step::<arrow_array::types::Int64Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(1))
            .await
            .unwrap();
        let mut recreated = dataset.clone();
        assert!(same_dataset(&dataset, &recreated));
        Arc::make_mut(&mut recreated.manifest).transaction_file =
            Some(format!("0-{}.txn", uuid::Uuid::new_v4()));
        assert!(!same_dataset(&dataset, &recreated));
    }

    /// The rule joins through the index only while the estimated map of the
    /// rows the index does not cover fits under the limit, and a join it
    /// plans runs.
    #[rstest::rstest]
    #[case::at_limit(5876, true)]
    #[case::over_limit(5875, false)]
    #[tokio::test]
    async fn test_uncovered_rows_limit(#[case] limit: u64, #[case] index_join: bool) {
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<arrow_array::types::Int64Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(100))
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let appended = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(200..300))],
        )
        .unwrap();
        dataset
            .append(
                arrow_array::RecordBatchIterator::new([Ok(appended)], schema.clone()),
                Some(WriteParams::default()),
            )
            .await
            .unwrap();

        // 100 unindexed rows: 20 bytes each of ids and chain links, 17 of
        // encoded key and offset, and a 128-slot hash table of 17-byte slots.
        // The join reads only the key, so projection pushdown prunes the scan
        // to it and the row locators.
        let dataset = Arc::new(dataset);
        let ctx = SessionContext::new();
        let provider = Arc::new(
            LanceTableProvider::new(dataset.clone(), true, true)
                .with_batch_size(8)
                .with_io_buffer_size(1024 * 1024),
        );
        let target = ctx
            .read_table(provider.clone())
            .unwrap()
            .alias("target")
            .unwrap();
        let source_batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1]))])
                .unwrap();
        let source = ctx
            .read_table(Arc::new(
                MemTable::try_new(
                    schema,
                    vec![vec![], vec![source_batch.clone()], vec![source_batch]],
                )
                .unwrap(),
            ))
            .unwrap()
            .alias("source")
            .unwrap();
        let (state, plan) = target
            .join(source, JoinType::Right, &["id"], &["id"], None)
            .unwrap()
            .into_parts();

        let rule = index_join_rule(&dataset, "id", limit).await;
        assert_eq!(
            serves_key(&dataset, &rule.key, &DataType::Int64, limit),
            index_join
        );
        let state = SessionStateBuilder::new_from_existing(state)
            .with_optimizer_rule(Arc::new(rule))
            .build();
        let optimized = state.optimize(&plan).unwrap();
        let display = optimized.display_indent().to_string();
        assert_eq!(display.contains("IndexJoin"), index_join, "{display}");
        if index_join {
            let LogicalPlan::Extension(extension) = &optimized else {
                panic!("expected an index join, got {display}");
            };
            let node = extension
                .node
                .as_any()
                .downcast_ref::<IndexJoinNode>()
                .unwrap();
            assert!(Arc::ptr_eq(&node.spec.provider, &provider));
        }

        let plan =
            DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(IndexJoinPlanner)])
                .create_physical_plan(&optimized, &state)
                .await
                .unwrap();
        if index_join {
            assert_eq!(plan.properties().output_partitioning().partition_count(), 1);
        }
        let batches = collect(plan, state.task_ctx()).await.unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    }

    /// A key matching many table rows is joined in several output batches
    /// rather than one holding every match.
    #[rstest::rstest]
    #[case::btree(IndexType::BTree)]
    #[case::bitmap(IndexType::Bitmap)]
    #[tokio::test]
    async fn test_many_matches_stream_in_batches(#[case] index_type: IndexType) {
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "bucket",
                array::cycle::<arrow_array::types::Int64Type>(vec![0, 1]),
            )
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(1000))
            .await
            .unwrap();
        dataset
            .create_index(
                &["bucket"],
                index_type,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        let batch_size = 100;
        let dataset = Arc::new(dataset);
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(batch_size));
        let target = ctx
            .read_table(Arc::new(LanceTableProvider::new(
                dataset.clone(),
                true,
                true,
            )))
            .unwrap()
            .alias("target")
            .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "bucket",
            DataType::Int64,
            true,
        )]));
        let source_batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![0, 5]))])
                .unwrap();
        let source = ctx
            .read_table(Arc::new(
                MemTable::try_new(schema, vec![vec![source_batch]]).unwrap(),
            ))
            .unwrap()
            .alias("source")
            .unwrap();
        let (state, plan) = target
            .join(source, JoinType::Right, &["bucket"], &["bucket"], None)
            .unwrap()
            .into_parts();

        let state = SessionStateBuilder::new_from_existing(state)
            .with_optimizer_rule(Arc::new(
                index_join_rule(&dataset, "bucket", MAX_UNCOVERED_MAP_BYTES).await,
            ))
            .build();
        let plan = state.optimize(&plan).unwrap();
        let plan =
            DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(IndexJoinPlanner)])
                .create_physical_plan(&plan, &state)
                .await
                .unwrap();
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(display.contains("IndexJoin"), "{display}");

        let batches = collect(plan, state.task_ctx()).await.unwrap();
        assert!(
            batches.len() > 2,
            "expected several batches, got {}",
            batches.len()
        );
        assert!(
            batches.iter().all(|batch| batch.num_rows() <= batch_size),
            "{:?}",
            batches
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>()
        );
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        // 1500 rows match key 0, and key 5 is kept unmatched.
        assert_eq!(rows, 1501);
    }

    /// 100 unindexed 1 KiB string keys, which the planner estimates at 256
    /// bytes each until a scan has measured the key, against a 40,000-byte
    /// limit. The map reserves what it holds from the memory pool as it is
    /// built, so a bounded pool fails cleanly; the unbounded default runs the
    /// join and frees the map once it finishes; and once the width is
    /// measured, the rule declines.
    #[rstest::rstest]
    #[case::pool_exhausted(Some(64 * 1024), false, true, Some("IndexJoinExec uncovered rows"))]
    #[case::underestimate_runs(None, false, true, None)]
    #[case::measured_width_declines(None, true, false, None)]
    #[tokio::test]
    async fn test_uncovered_rows_reserve_memory(
        #[case] pool_bytes: Option<usize>,
        #[case] width_measured: bool,
        #[case] index_join: bool,
        #[case] expected_error: Option<&str>,
    ) {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, true)]));
        let keys = |prefix: &str, width: usize| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::StringArray::from_iter_values(
                    (0..100).map(|i| format!("{prefix}{i:0width$}")),
                ))],
            )
            .unwrap()
        };
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = Dataset::write(
            arrow_array::RecordBatchIterator::new([Ok(keys("a", 1))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
            .append(
                arrow_array::RecordBatchIterator::new([Ok(keys("b", 1024))], schema.clone()),
                Some(WriteParams::default()),
            )
            .await
            .unwrap();
        if width_measured {
            let mut width = crate::io::exec::column_width::ColumnBytes::default();
            width.observe(100 * 1024, 100);
            crate::io::exec::column_width::record(
                &dataset.table_state.metadata_cache,
                dataset.version().version,
                dataset.manifest_location().e_tag.as_deref().unwrap(),
                &schema,
                &[width],
            )
            .await;
        }

        let dataset = Arc::new(dataset);
        let mut runtime = RuntimeEnvBuilder::new();
        if let Some(bytes) = pool_bytes {
            runtime = runtime.with_memory_pool(Arc::new(GreedyMemoryPool::new(bytes)));
        }
        let ctx =
            SessionContext::new_with_config_rt(SessionConfig::new(), runtime.build_arc().unwrap());
        let target = ctx
            .read_table(Arc::new(LanceTableProvider::new(
                dataset.clone(),
                true,
                true,
            )))
            .unwrap()
            .alias("target")
            .unwrap();
        let source = ctx
            .read_table(Arc::new(
                MemTable::try_new(schema.clone(), vec![vec![keys("a", 1)]]).unwrap(),
            ))
            .unwrap()
            .alias("source")
            .unwrap();
        let (state, plan) = target
            .join(source, JoinType::Right, &["id"], &["id"], None)
            .unwrap()
            .into_parts();
        let state = SessionStateBuilder::new_from_existing(state)
            .with_optimizer_rule(Arc::new(index_join_rule(&dataset, "id", 40_000).await))
            .build();
        let plan = state.optimize(&plan).unwrap();
        let plan =
            DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(IndexJoinPlanner)])
                .create_physical_plan(&plan, &state)
                .await
                .unwrap();
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert_eq!(display.contains("IndexJoin"), index_join, "{display}");

        let result = collect(plan.clone(), state.task_ctx()).await;
        if index_join {
            // Freed with the join's last partition, though the plan still
            // lives.
            assert_eq!(state.runtime_env().memory_pool.reserved(), 0);
        }
        match expected_error {
            Some(expected) => {
                let err = result.unwrap_err();
                assert!(err.to_string().contains(expected), "{err}");
            }
            None => assert_eq!(
                result
                    .unwrap()
                    .iter()
                    .map(RecordBatch::num_rows)
                    .sum::<usize>(),
                100
            ),
        }
    }

    /// Both orientations preserve the schema. Only outer joins keep unmatched
    /// source rows, and preserving unmatched targets requires a table scan.
    #[rstest::rstest]
    #[case::target_left(JoinSide::Left, JoinType::Right, true)]
    #[case::target_right(JoinSide::Right, JoinType::Left, true)]
    #[case::inner_left(JoinSide::Left, JoinType::Inner, true)]
    #[case::inner_right(JoinSide::Right, JoinType::Inner, true)]
    #[case::preserve_left_target(JoinSide::Left, JoinType::Left, false)]
    #[case::preserve_right_target(JoinSide::Right, JoinType::Right, false)]
    #[case::full(JoinSide::Left, JoinType::Full, false)]
    #[tokio::test]
    async fn test_index_join_shapes(
        #[case] target_side: JoinSide,
        #[case] join_type: JoinType,
        #[case] index_join: bool,
    ) {
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<arrow_array::types::Int64Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(10))
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        // Key 1 must match through both the index and the uncovered map.
        let appended = arrow_array::record_batch!(("id", Int64, [1, 11])).unwrap();
        let schema = appended.schema();
        dataset
            .append(
                arrow_array::RecordBatchIterator::new([Ok(appended)], schema),
                Some(WriteParams::default()),
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let ctx = SessionContext::new();
        let target = ctx
            .read_table(Arc::new(LanceTableProvider::new(
                dataset.clone(),
                true,
                true,
            )))
            .unwrap()
            .alias("target")
            .unwrap();
        let source_batch = arrow_array::record_batch!(
            ("payload", Int64, [10, 20, 30, 40]),
            ("customer_id", Int64, [Some(1), Some(99), None, Some(11)])
        )
        .unwrap();
        let source = ctx
            .read_table(Arc::new(
                MemTable::try_new(source_batch.schema(), vec![vec![source_batch]]).unwrap(),
            ))
            .unwrap()
            .alias("source")
            .unwrap();
        let (state, plan) = if target_side == JoinSide::Left {
            target.join(source, join_type, &["id"], &["customer_id"], None)
        } else {
            source.join(target, join_type, &["customer_id"], &["id"], None)
        }
        .unwrap()
        .sort(vec![
            col("payload").sort(true, true),
            col(ROW_ADDR).sort(true, true),
        ])
        .unwrap()
        .into_parts();

        let state = SessionStateBuilder::new_from_existing(state)
            .with_optimizer_rule(Arc::new(
                index_join_rule(&dataset, "id", MAX_UNCOVERED_MAP_BYTES).await,
            ))
            .build();
        let optimized = state.optimize(&plan).unwrap();
        let display = optimized.display_indent().to_string();
        assert_eq!(display.contains("IndexJoin"), index_join, "{display}");
        if !index_join {
            return;
        }
        assert_eq!(optimized.schema(), plan.schema());
        let physical =
            DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(IndexJoinPlanner)])
                .create_physical_plan(&optimized, &state)
                .await
                .unwrap();
        let batches = collect(physical, state.task_ctx()).await.unwrap();
        // Compare every column, including locators, independent of batch boundaries.
        let ordinary = ctx.state().create_physical_plan(&plan).await.unwrap();
        let expected = collect(ordinary, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            concat_batches(&batches[0].schema(), &batches).unwrap(),
            concat_batches(&expected[0].schema(), &expected).unwrap()
        );
    }
}
