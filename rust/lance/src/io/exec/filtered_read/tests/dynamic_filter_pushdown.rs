// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::{Arc, Mutex as StdMutex};

use arrow::compute::concat_batches;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{
    Array, BooleanArray, Date64Array, FixedSizeListArray, Float16Array, Float32Array, Int32Array,
    RecordBatch, RecordBatchIterator, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SortOptions, TimeUnit};
use datafusion::common::ScalarValue;
use datafusion::common::config::ConfigOptions;
use datafusion::common::stats::Precision;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::context::SessionContext;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, IsNotNullExpr, lit,
};
use datafusion::physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion::physical_plan::collect;
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::filter_pushdown::{
    ChildFilterPushdownResult, ChildPushdownResult, FilterPushdownPhase, PushedDown,
};
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{ExecutionPlan, Partitioning};
use datafusion::prelude::{SessionConfig, col as logical_col, lit as logical_lit};
use datafusion_expr::{
    ColumnarValue, JoinType, Operator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use half::f16;
use lance_core::ROW_ADDR;
use lance_core::datatypes::OnMissing;
use lance_core::utils::tempfile::TempStrDir;
use lance_datafusion::planner::Planner;
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::scalar::expression::create_filter_plan;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_io::read_budget::ReadMemoryBudget;
use lance_io::storage::StorageParams;
use lance_io::utils::CachedFileSize;
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};
use lance_select::RowAddrTreeMap;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{DataFile, Fragment};
use lance_table::transaction::DataOverlayGroup;
use roaring::RoaringBitmap;

use crate::Dataset;
use crate::datafusion::LanceTableProvider;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::transaction::Operation;
use crate::dataset::{WriteDestination, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::io::exec::FragmentIdColumn;
use crate::io::exec::filtered_read::dynamic_filter::{SnapshotPruning, extract_prunable_expr};
use crate::io::exec::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadPlan, FilteredReadThreadingMode,
};
use crate::io::exec::topk_late_materialization::TopKLateMaterialization;
use crate::session::Session;

use super::super::*;

#[derive(Default)]
struct RecordedIo {
    gets: Vec<String>,
}

impl RecordedIo {
    fn data_file_gets_for_fragment(&self, fragment: &Fragment) -> usize {
        self.gets
            .iter()
            .filter(|path| fragment.files.iter().any(|f| path.ends_with(&f.path)))
            .count()
    }

    fn dv_gets_for_fragment(&self, fragment: &Fragment) -> usize {
        let Some(dv) = &fragment.deletion_file else {
            return 0;
        };
        let frag_prefix = format!("/_deletions/{}-", fragment.id);
        let id_suffix = format!("-{}.", dv.id);
        self.gets
            .iter()
            .filter(|path| path.contains(&frag_prefix) && path.contains(&id_suffix))
            .count()
    }

    fn total_data_gets(&self) -> usize {
        self.gets
            .iter()
            .filter(|path| path.contains("/data/") && path.ends_with(".lance"))
            .count()
    }

    fn total_dv_gets(&self) -> usize {
        self.gets
            .iter()
            .filter(|path| path.contains("/_deletions/"))
            .count()
    }

    fn total_index_gets(&self) -> usize {
        self.gets
            .iter()
            .filter(|path| path.contains("/_indices/"))
            .count()
    }

    fn zonemap_file_gets(&self) -> usize {
        self.gets
            .iter()
            .filter(|path| path.contains("/_indices/") && path.ends_with("zonemap.lance"))
            .count()
    }

    fn clear(&mut self) {
        self.gets.clear();
    }
}

async fn open_with_io_probe(
    uri: &str,
    session: Option<Arc<Session>>,
) -> (Arc<Dataset>, Arc<StdMutex<RecordedIo>>) {
    let recorded = Arc::new(StdMutex::new(RecordedIo::default()));
    let mut policy = ProxyBackendPolicy::new();
    let observed = recorded.clone();
    policy.set_before_policy(
        "record_gets",
        Arc::new(move |method, path| {
            if matches!(method, "get_opts" | "get_ranges") {
                observed.lock().unwrap().gets.push(path.to_string());
            }
            Ok(())
        }),
    );
    let policy = Arc::new(StdMutex::new(policy));
    let session = session.unwrap_or_else(|| Arc::new(Session::new(0, 0, Default::default())));
    let dataset = DatasetBuilder::from_uri(uri)
        .with_session(session)
        .with_store_params(StorageParams {
            backend_wrappers: vec![Arc::new(TestBackendWrapper::new(move |store| {
                Arc::new(ProxyBackend::new(store, policy.clone()))
            }))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    recorded.lock().unwrap().clear();
    (Arc::new(dataset), recorded)
}

async fn write_multi_fragment_fact(
    uri: &str,
    num_fragments: usize,
    rows_per_frag: usize,
    with_zonemap: bool,
) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", DataType::Int32, false),
        ArrowField::new("category", DataType::Int32, false),
        ArrowField::new("payload", DataType::Utf8, false),
    ]));
    let mut batches = Vec::with_capacity(num_fragments);
    for frag in 0..num_fragments {
        let start = (frag * rows_per_frag) as i32;
        let end = ((frag + 1) * rows_per_frag) as i32;
        let ks: Vec<i32> = (start..end).collect();
        let cats: Vec<i32> = ks.iter().map(|v| v % 5).collect();
        let payloads: Vec<String> = ks.iter().map(|v| format!("row-{v:06}")).collect();
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ks)),
                Arc::new(Int32Array::from(cats)),
                Arc::new(StringArray::from(payloads)),
            ],
        )
        .unwrap()));
    }
    let reader = RecordBatchIterator::new(batches.into_iter(), schema);
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_frag,
            max_rows_per_group: rows_per_frag,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), num_fragments);
    if with_zonemap {
        dataset
            .create_index(
                &["k"],
                IndexType::ZoneMap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
    }
    dataset
}

fn find_filtered_read(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<FilteredReadExec>> {
    if let Ok(exec) =
        (Arc::clone(plan) as Arc<dyn std::any::Any + Send + Sync>).downcast::<FilteredReadExec>()
    {
        return Some(exec);
    }
    for child in plan.children() {
        if let Some(found) = find_filtered_read(child) {
            return Some(found);
        }
    }
    None
}

fn collect_dynamic_filter_exprs(
    plan: &Arc<dyn ExecutionPlan>,
) -> Vec<Arc<DynamicFilterPhysicalExpr>> {
    let mut out = Vec::new();
    let _ = plan.apply_expressions(&mut |expr| {
        let _ = expr.apply(|node| {
            if let Ok(arc_df) = (Arc::clone(node) as Arc<dyn std::any::Any + Send + Sync>)
                .downcast::<DynamicFilterPhysicalExpr>()
            {
                out.push(arc_df);
            }
            Ok(TreeNodeRecursion::Continue)
        });
        Ok(TreeNodeRecursion::Continue)
    });
    for child in plan.children() {
        out.extend(collect_dynamic_filter_exprs(child));
    }
    out
}

fn sorted_i32_col(batches: &[RecordBatch], col_idx: usize) -> Vec<i32> {
    let mut vals = Vec::new();
    for batch in batches {
        let arr = batch.column(col_idx).as_primitive::<Int32Type>();
        for i in 0..arr.len() {
            if !arr.is_null(i) {
                vals.push(arr.value(i));
            }
        }
    }
    vals.sort_unstable();
    vals
}

fn make_session(target_partitions: usize) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(target_partitions);
    SessionContext::new_with_config(config)
}

/// Test 1: HashJoinExec dynamic filter skips 9/10 fragments with 0 data GETs, 0 DV GETs,
/// and EXPLAIN ANALYZE confirms `dynamic_filter=[...]` and `fragments_scanned=1`.
#[tokio::test]
async fn test_hash_join_dynamic_filter_skips_fragments_zero_bytes_explain_analyze() {
    let fact_dir = TempStrDir::default();
    let dim_dir = TempStrDir::default();
    let _fact = write_multi_fragment_fact(fact_dir.as_str(), 10, 100, true).await;

    let dim_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", DataType::Int32, false),
        ArrowField::new("tier", DataType::Utf8, false),
    ]));
    // Non-join attribute filter `tier = 'rare'` matches only k in 300..320 (fragment 3).
    let dim_ks: Vec<i32> = (0..1000).collect();
    let dim_tiers: Vec<&str> = dim_ks
        .iter()
        .map(|&v| {
            if (300..320).contains(&v) {
                "rare"
            } else {
                "common"
            }
        })
        .collect();
    let dim_batch = RecordBatch::try_new(
        dim_schema.clone(),
        vec![
            Arc::new(Int32Array::from(dim_ks)),
            Arc::new(StringArray::from(dim_tiers)),
        ],
    )
    .unwrap();
    let dim_ds = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(dim_batch)].into_iter(), dim_schema),
            dim_dir.as_str(),
            None,
        )
        .await
        .unwrap(),
    );

    let (fact_ds, io_probe) = open_with_io_probe(fact_dir.as_str(), None).await;
    let ctx = make_session(1);
    ctx.register_table(
        "fact",
        Arc::new(LanceTableProvider::new(fact_ds.clone(), false, false)),
    )
    .unwrap();
    ctx.register_table(
        "dim",
        Arc::new(LanceTableProvider::new(dim_ds, false, false)),
    )
    .unwrap();

    // Run EXPLAIN ANALYZE first and verify dynamic_filter + fragments_scanned=1.
    let explain_batches = ctx
        .sql("EXPLAIN ANALYZE SELECT fact.k, fact.payload FROM fact JOIN dim ON fact.k = dim.k WHERE dim.tier = 'rare'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut explain_text = String::new();
    for batch in &explain_batches {
        let plan_col = batch.column(1).as_string::<i32>();
        for i in 0..plan_col.len() {
            explain_text.push_str(plan_col.value(i));
            explain_text.push('\n');
        }
    }
    assert!(
        explain_text.contains("dynamic_filter=["),
        "EXPLAIN ANALYZE should show dynamic_filter on LanceRead:\n{explain_text}"
    );
    assert!(
        explain_text.contains("fragments_scanned=1"),
        "EXPLAIN ANALYZE should scan only 1 fragment:\n{explain_text}"
    );

    // Clear IO log and run the actual query to verify zero data/DV GETs for all 9 pruned fragments.
    io_probe.lock().unwrap().clear();
    let result_batches = ctx
        .sql("SELECT fact.k, fact.payload FROM fact JOIN dim ON fact.k = dim.k WHERE dim.tier = 'rare'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let got = sorted_i32_col(&result_batches, 0);
    let expected: Vec<i32> = (300..320).collect();
    assert_eq!(got, expected);

    let io = io_probe.lock().unwrap();
    for frag in fact_ds.fragments().iter() {
        if frag.id == 3 {
            assert!(
                io.data_file_gets_for_fragment(frag) > 0,
                "matching fragment 3 must be read"
            );
        } else {
            assert_eq!(
                io.data_file_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 data GETs",
                frag.id
            );
            assert_eq!(
                io.dv_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 DV GETs",
                frag.id
            );
        }
    }
}

/// Test 1b: Indexed scan (`ScalarIndexExec`) with REAL deletion vectors on all fragments
/// + dynamic join filter incurs 0 DV GETs and 0 data GETs for pruned fragments AND never
/// pollutes shared `exec.plan()`.
#[tokio::test]
async fn test_indexed_scan_with_dvs_zero_dv_and_data_gets_and_plan_cache_isolation() {
    let dir = TempStrDir::default();
    let mut ds = write_multi_fragment_fact(dir.as_str(), 6, 100, true).await;
    ds.create_index(
        &["category"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    // Delete 5 rows in EVERY fragment so every fragment has a real deletion vector file.
    ds.delete("k % 100 < 5").await.unwrap();
    for frag in ds.fragments().iter() {
        assert!(
            frag.deletion_file.is_some(),
            "fragment {} should have a real deletion vector",
            frag.id
        );
    }

    let (dataset, io_probe) = open_with_io_probe(dir.as_str(), None).await;
    let index_info = dataset.scalar_index_info().await.unwrap();
    let planner = Planner::new(Arc::new(dataset.schema().into()));
    let cat_filter = planner.parse_filter("category >= 0").unwrap();
    let filter_plan = create_filter_plan(
        planner.optimize_expr(cat_filter).unwrap(),
        &index_info,
        true,
    )
    .unwrap();
    let scalar_index_exec: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        dataset.clone(),
        filter_plan.index_query.clone().unwrap(),
        IndexExprResultWireFormat::default(),
    ));

    let options = FilteredReadOptions::new(dataset.full_projection()).with_filter_plan(filter_plan);
    let read_exec = Arc::new(
        FilteredReadExec::try_new(dataset.clone(), options, Some(scalar_index_exec)).unwrap(),
    );

    // Build side matching ONLY fragment 2 (k in 200..220; rows 200..205 are deleted).
    let build_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "bk",
        DataType::Int32,
        false,
    )]));
    let build_batch = RecordBatch::try_new(
        build_schema.clone(),
        vec![Arc::new(Int32Array::from((200..220).collect::<Vec<_>>()))],
    )
    .unwrap();
    let build_exec: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![build_batch]], build_schema.clone(), None).unwrap();

    let join: Arc<dyn ExecutionPlan> = Arc::new(
        HashJoinExec::try_new(
            build_exec,
            read_exec,
            vec![(
                Arc::new(Column::new("bk", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            datafusion::common::NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    );

    let pushed = FilterPushdown::new_post_optimization()
        .optimize(join, &ConfigOptions::default())
        .unwrap();
    let pushed_read = find_filtered_read(&pushed).expect("FilteredReadExec must remain in plan");
    assert!(pushed_read.plan().is_none());

    io_probe.lock().unwrap().clear();
    let ctx = make_session(1);
    let batches = collect(pushed, ctx.task_ctx()).await.unwrap();
    let got = sorted_i32_col(&batches, 1);
    // Rows 200..205 were deleted, so 205..220 survive.
    assert_eq!(got, (205..220).collect::<Vec<_>>());

    // Plan cache isolation: shared `self.plan` must NEVER be polluted by dynamic bounds.
    assert!(
        pushed_read.plan().is_none(),
        "shared self.plan must remain unpolluted after dynamic execution"
    );

    let io = io_probe.lock().unwrap();
    for frag in dataset.fragments().iter() {
        if frag.id == 2 {
            assert!(io.data_file_gets_for_fragment(frag) > 0);
        } else {
            assert_eq!(
                io.data_file_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 data GETs",
                frag.id
            );
            assert_eq!(
                io.dv_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 DV GETs even with ScalarIndexExec",
                frag.id
            );
        }
    }
}

/// Test 1c: `physical_row_addr_prefilter` (`index_input.is_none()`) with REAL DVs
/// + completed dynamic filter matching only 1 of 2 prefiltered fragments incurs 0 DV/data
/// GETs on the pruned fragment and keeps `exec.plan()` unpolluted.
#[tokio::test]
async fn test_physical_row_addr_prefilter_with_dvs_zero_dv_and_data_gets() {
    let dir = TempStrDir::default();
    let mut ds = write_multi_fragment_fact(dir.as_str(), 4, 100, true).await;
    ds.delete("k % 100 < 5").await.unwrap();

    let (dataset, io_probe) = open_with_io_probe(dir.as_str(), None).await;
    let mut prefilter = RowAddrTreeMap::new();
    prefilter.insert_fragment(0);
    prefilter.insert_fragment(2);

    let options = FilteredReadOptions::new(dataset.full_projection())
        .with_physical_row_addr_prefilter(Arc::new(prefilter));
    let read_exec = Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap());

    // Completed dynamic filter selecting k in [210, 220] (only fragment 2).
    let k_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let dyn_expr = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![k_col.clone()],
        lit(true),
    ));
    let bounds: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            k_col.clone(),
            Operator::GtEq,
            lit(ScalarValue::Int32(Some(210))),
        )),
        Operator::And,
        Arc::new(BinaryExpr::new(
            k_col,
            Operator::LtEq,
            lit(ScalarValue::Int32(Some(220))),
        )),
    ));
    dyn_expr.update(bounds).unwrap();
    dyn_expr.mark_complete();

    let prop = read_exec
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_expr,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap();
    assert!(matches!(prop.filters.as_slice(), [PushedDown::Yes]));
    let pushed_plan = prop.updated_node.unwrap();
    let pushed_read = find_filtered_read(&pushed_plan).unwrap();

    io_probe.lock().unwrap().clear();
    let ctx = make_session(1);
    let batches = collect(pushed_plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&batches, 0), (210..=220).collect::<Vec<_>>());
    assert!(pushed_read.plan().is_none());

    let io = io_probe.lock().unwrap();
    for frag in dataset.fragments().iter() {
        if frag.id == 2 {
            assert!(io.data_file_gets_for_fragment(frag) > 0);
        } else {
            assert_eq!(
                io.data_file_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 data GETs",
                frag.id
            );
            assert_eq!(
                io.dv_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 DV GETs",
                frag.id
            );
        }
    }
}

/// Test 2: Direct `AlwaysFalse` dynamic filter on an unindexed table with DVs incurs
/// 0 data GETs, 0 DV GETs, 0 index GETs; plus SQL empty-build inner join parity control.
#[tokio::test]
async fn test_direct_always_false_dynamic_filter_zero_io_without_index() {
    let dir = TempStrDir::default();
    let mut ds = write_multi_fragment_fact(dir.as_str(), 4, 50, false).await;
    ds.delete("k % 50 = 0").await.unwrap();

    let (dataset, io_probe) = open_with_io_probe(dir.as_str(), None).await;
    let read_exec = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()),
            None,
        )
        .unwrap(),
    );

    let dyn_false = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        lit(false),
    ));
    dyn_false.mark_complete();

    let prop = read_exec
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_false,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap();
    assert!(matches!(prop.filters.as_slice(), [PushedDown::Yes]));
    let pushed = prop.updated_node.unwrap();

    io_probe.lock().unwrap().clear();
    let ctx = make_session(1);
    let batches = collect(pushed, ctx.task_ctx()).await.unwrap();
    assert!(batches.iter().all(|b| b.num_rows() == 0));
    {
        let io = io_probe.lock().unwrap();
        assert_eq!(io.total_data_gets(), 0);
        assert_eq!(io.total_dv_gets(), 0);
        assert_eq!(io.total_index_gets(), 0);
    }

    // Empty-build SQL inner join parity check.
    let dim_dir = TempStrDir::default();
    let dim_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", DataType::Int32, false),
        ArrowField::new("tier", DataType::Utf8, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        dim_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "a", "a"])),
        ],
    )
    .unwrap();
    let dim_ds = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(dim_batch)].into_iter(), dim_schema),
            dim_dir.as_str(),
            None,
        )
        .await
        .unwrap(),
    );
    ctx.register_table(
        "fact",
        Arc::new(LanceTableProvider::new(dataset, false, false)),
    )
    .unwrap();
    ctx.register_table(
        "dim",
        Arc::new(LanceTableProvider::new(dim_ds, false, false)),
    )
    .unwrap();
    io_probe.lock().unwrap().clear();
    let join_batches = ctx
        .sql("SELECT fact.k FROM fact JOIN dim ON fact.k = dim.k WHERE dim.tier = 'none'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(join_batches.iter().all(|b| b.num_rows() == 0));
    assert_eq!(io_probe.lock().unwrap().total_data_gets(), 0);
}

/// Test 3: Partitioned `HashJoinExec` (`CaseExpr`) with `target_partitions = 4` and >= 2
/// nonempty build partitions prunes out-of-range fragments with 0 data/DV GETs, plus
/// `has_canceled_unknown` (`ELSE true`) fallback verification.
#[tokio::test]
async fn test_partitioned_hash_join_case_expr_prunes_fragments_zero_bytes() {
    let fact_dir = TempStrDir::default();
    let _fact = write_multi_fragment_fact(fact_dir.as_str(), 10, 100, true).await;
    let (fact_ds, io_probe) = open_with_io_probe(fact_dir.as_str(), None).await;

    // Build side has keys ONLY in fragment 1 (100..115) and fragment 7 (700..715),
    // partitioned across 4 hash partitions so >= 2 build partitions are non-empty.
    let build_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "bk",
        DataType::Int32,
        false,
    )]));
    let build_keys: Vec<i32> = (100..115).chain(700..715).collect();
    let build_batch = RecordBatch::try_new(
        build_schema.clone(),
        vec![Arc::new(Int32Array::from(build_keys.clone()))],
    )
    .unwrap();
    let build_mem: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![build_batch]], build_schema.clone(), None).unwrap();
    let build_repart: Arc<dyn ExecutionPlan> = Arc::new(
        RepartitionExec::try_new(
            build_mem,
            Partitioning::Hash(vec![Arc::new(Column::new("bk", 0))], 4),
        )
        .unwrap(),
    );

    let probe_read = Arc::new(
        FilteredReadExec::try_new(
            fact_ds.clone(),
            FilteredReadOptions::new(fact_ds.full_projection())
                .with_threading_mode(FilteredReadThreadingMode::MultiplePartitions(4)),
            None,
        )
        .unwrap(),
    );
    let probe_repart: Arc<dyn ExecutionPlan> = Arc::new(
        RepartitionExec::try_new(
            probe_read,
            Partitioning::Hash(vec![Arc::new(Column::new("k", 0))], 4),
        )
        .unwrap(),
    );

    let join: Arc<dyn ExecutionPlan> = Arc::new(
        HashJoinExec::try_new(
            build_repart,
            probe_repart,
            vec![(
                Arc::new(Column::new("bk", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            datafusion::common::NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    );

    let pushed = FilterPushdown::new_post_optimization()
        .optimize(join, &ConfigOptions::default())
        .unwrap();
    let pushed_read = find_filtered_read(&pushed).expect("FilteredReadExec must be present");
    let dyn_exprs = collect_dynamic_filter_exprs(&(pushed_read.clone() as Arc<dyn ExecutionPlan>));
    assert!(
        !dyn_exprs.is_empty(),
        "Partitioned HashJoin must push dynamic filter"
    );

    io_probe.lock().unwrap().clear();
    let ctx = make_session(4);
    let batches = collect(pushed, ctx.task_ctx()).await.unwrap();
    let got = sorted_i32_col(&batches, 1);
    assert_eq!(got, build_keys);

    // Confirm finalized snapshot actually used a CaseExpr across build partitions.
    let final_snapshot = dyn_exprs[0].current().unwrap();
    let mut saw_case = false;
    let _ = final_snapshot.apply(|node| {
        if node.downcast_ref::<CaseExpr>().is_some() {
            saw_case = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    assert!(
        saw_case,
        "Partitioned HashJoin with >=2 build partitions should publish CaseExpr, got: {final_snapshot}"
    );

    let io = io_probe.lock().unwrap();
    for frag in fact_ds.fragments().iter() {
        if frag.id == 1 || frag.id == 7 {
            assert!(io.data_file_gets_for_fragment(frag) > 0);
        } else {
            assert_eq!(
                io.data_file_gets_for_fragment(frag),
                0,
                "pruned fragment {} must incur 0 data GETs under Partitioned CaseExpr",
                frag.id
            );
            assert_eq!(io.dv_gets_for_fragment(frag), 0);
        }
    }

    // Also unit-test CaseExpr with ELSE true (has_canceled_unknown) -> AlwaysTrue.
    let dataset_schema = ArrowSchema::from(fact_ds.schema());
    let output_schema = pushed_read.schema();
    let canceled_case: Arc<dyn PhysicalExpr> = Arc::new(
        CaseExpr::try_new(
            Some(Arc::new(Column::new("k", 0))),
            vec![(
                lit(ScalarValue::Int32(Some(0))),
                Arc::new(BinaryExpr::new(
                    Arc::new(Column::new("k", 0)),
                    Operator::Eq,
                    lit(ScalarValue::Int32(Some(100))),
                )),
            )],
            Some(lit(true)),
        )
        .unwrap(),
    );
    assert!(matches!(
        extract_prunable_expr(&canceled_case, &output_schema, &dataset_schema),
        SnapshotPruning::AlwaysTrue
    ));
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct CustomIsEvenUdf {
    signature: Signature,
}

impl CustomIsEvenUdf {
    fn new() -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Int32], Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for CustomIsEvenUdf {
    fn name(&self) -> &str {
        "custom_is_even"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> datafusion::error::Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(
        &self,
        args: ScalarFunctionArgs,
    ) -> datafusion::error::Result<ColumnarValue> {
        let arr = args.args[0].clone().into_array(args.number_rows)?;
        let ints = arr.as_primitive::<Int32Type>();
        let out: BooleanArray = ints.iter().map(|v| v.map(|x| x % 2 == 0)).collect();
        Ok(ColumnarValue::Array(Arc::new(out)))
    }
}

/// Test 4: Static filter pushdown wire-safe allowlist (3 separate column/literal/cast allowlists),
/// unrelated FixedSizeList pass-through, merge into full_filter + refine_filter, session-UDF
/// preservation, and V1/V2 Substrait round-trip under `--features substrait`.
#[tokio::test]
async fn test_static_filter_pushdown_wire_safe_gate_and_merge() {
    let dir = TempStrDir::default();
    let vec_field = Arc::new(ArrowField::new("item", DataType::Float32, true));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("cat", DataType::Int32, false),
        ArrowField::new("d64", DataType::Date64, true),
        ArrowField::new("f16", DataType::Float16, true),
        ArrowField::new("s", DataType::Utf8, true),
        ArrowField::new(
            "ts_utc",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
        ArrowField::new("vec", DataType::FixedSizeList(vec_field.clone(), 4), true),
    ]));

    let mut batches = Vec::new();
    for frag in 0..4 {
        let start = frag * 50;
        let ids: Vec<i32> = (start..start + 50).collect();
        let cats: Vec<i32> = ids.iter().map(|v| v % 3).collect();
        let d64s: Vec<Option<i64>> = ids.iter().map(|v| Some(*v as i64 * 86_400_000)).collect();
        let f16s: Vec<Option<f16>> = ids.iter().map(|v| Some(f16::from_f32(*v as f32))).collect();
        let ss: Vec<Option<String>> = ids
            .iter()
            .map(|v| Some(format!("2026-01-01T00:00:{:02}", v % 60)))
            .collect();
        let ts: Vec<Option<i64>> = ids.iter().map(|v| Some(*v as i64 * 1_000_000)).collect();
        let vec_values = Float32Array::from(vec![1.0_f32; 50 * 4]);
        let vec_arr =
            FixedSizeListArray::try_new(vec_field.clone(), 4, Arc::new(vec_values), None).unwrap();
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(cats)),
                Arc::new(Date64Array::from(d64s)),
                Arc::new(Float16Array::from(f16s)),
                Arc::new(StringArray::from(ss)),
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")),
                Arc::new(vec_arr),
            ],
        )
        .unwrap()));
    }
    let mut ds = Dataset::write(
        RecordBatchIterator::new(batches.into_iter(), schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 50,
            max_rows_per_group: 50,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::ZoneMap,
        None,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        false,
    )
    .await
    .unwrap();
    ds.create_index(
        &["cat"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let (dataset, io_probe) = open_with_io_probe(dir.as_str(), None).await;
    let ctx = make_session(1);
    let udf = ScalarUDF::new_from_impl(CustomIsEvenUdf::new());
    ctx.register_udf(udf.clone());

    // (a1) Pre-existing session-bound UDF in full_filter + wire-safe static pushdown on a
    // table with an unrelated FixedSizeList + Float16 column.
    let existing_udf_filter = udf.call(vec![logical_col("id")]);
    let options = FilteredReadOptions::new(dataset.full_projection())
        .with_filter(None, Some(existing_udf_filter))
        .unwrap()
        .with_physical_filters(&ctx.state())
        .unwrap();
    let read_exec = Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap());
    let static_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::GtEq,
            lit(ScalarValue::Int32(Some(100))),
        )),
        Operator::And,
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Lt,
            lit(ScalarValue::Int32(Some(150))),
        )),
    ));
    let prop = read_exec
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: static_pred.clone(),
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap();
    assert!(matches!(prop.filters.as_slice(), [PushedDown::Yes]));
    let merged_plan = prop.updated_node.unwrap();

    io_probe.lock().unwrap().clear();
    let batches = collect(merged_plan, ctx.task_ctx()).await.unwrap();
    let got = sorted_i32_col(&batches, 0);
    let expected: Vec<i32> = (100..150).filter(|v| v % 2 == 0).collect();
    assert_eq!(got, expected);
    // Static pushdown pruned out-of-range fragments 0, 1, 3 (only fragment 2 has 100..150).
    {
        let io = io_probe.lock().unwrap();
        assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[0]), 0);
        assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[1]), 0);
        assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[3]), 0);
    }

    // (a2) ScalarIndexExec where refine_filter was None: pushing static filter MUST set
    // refine_filter so exact index hits still evaluate the pushed predicate, AND must
    // round-trip through V1/V2 Substrait proto under `--features substrait`.
    let index_info = dataset.scalar_index_info().await.unwrap();
    let planner = Planner::new(Arc::new(dataset.schema().into()));
    let cat_expr = planner.parse_filter("cat = 0").unwrap();
    let cat_plan =
        create_filter_plan(planner.optimize_expr(cat_expr).unwrap(), &index_info, true).unwrap();
    assert!(cat_plan.refine_expr.is_none());
    let scalar_idx: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        dataset.clone(),
        cat_plan.index_query.clone().unwrap(),
        IndexExprResultWireFormat::default(),
    ));
    let indexed_read = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()).with_filter_plan(cat_plan),
            Some(scalar_idx),
        )
        .unwrap(),
    );
    let prop_idx = indexed_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: static_pred.clone(),
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap();
    assert!(matches!(prop_idx.filters.as_slice(), [PushedDown::Yes]));
    let merged_idx_plan = prop_idx.updated_node.unwrap();
    let merged_idx_read = find_filtered_read(&merged_idx_plan).unwrap();
    assert!(
        merged_idx_read.options().refine_filter.is_some(),
        "pushed static filter must populate refine_filter when ScalarIndexExec is present"
    );
    let idx_batches = collect(merged_idx_plan, ctx.task_ctx()).await.unwrap();
    let idx_got = sorted_i32_col(&idx_batches, 0);
    let idx_expected: Vec<i32> = (100..150).filter(|v| v % 3 == 0).collect();
    assert_eq!(idx_got, idx_expected);

    #[cfg(feature = "substrait")]
    {
        use crate::io::exec::filtered_read_proto::{
            filtered_read_exec_from_proto, filtered_read_exec_from_proto_v2,
            filtered_read_exec_to_proto, filtered_read_exec_to_proto_v2,
        };
        let state = ctx.state();
        let v1_proto = filtered_read_exec_to_proto(&merged_idx_read, &state)
            .await
            .unwrap();
        let v1_decoded = filtered_read_exec_from_proto(
            v1_proto,
            Some(dataset.clone()),
            merged_idx_read.index_input().cloned(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(
            v1_decoded.options().full_filter.is_some(),
            merged_idx_read.options().full_filter.is_some()
        );
        assert_eq!(
            v1_decoded.options().refine_filter.is_some(),
            merged_idx_read.options().refine_filter.is_some()
        );
        let v1_batches = collect(Arc::new(v1_decoded), ctx.task_ctx()).await.unwrap();
        assert_eq!(
            sorted_i32_col(&v1_batches, 0),
            idx_expected,
            "V1 Substrait round-tripped FilteredReadExec must produce identical rows"
        );

        let v2_proto = filtered_read_exec_to_proto_v2(&merged_idx_read, &state)
            .await
            .unwrap();
        let v2_decoded = filtered_read_exec_from_proto_v2(
            v2_proto,
            Some(dataset.clone()),
            merged_idx_read.index_input().cloned(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(
            v2_decoded.options().full_filter.is_some(),
            merged_idx_read.options().full_filter.is_some()
        );
        let v2_batches = collect(Arc::new(v2_decoded), ctx.task_ctx()).await.unwrap();
        assert_eq!(
            sorted_i32_col(&v2_batches, 0),
            idx_expected,
            "V2 Substrait round-tripped FilteredReadExec must produce identical rows"
        );
    }

    // (a3) Real DataFusion `FilterPushdown::new()` (Pre phase) pushing static FilterExec
    // into FilteredReadExec cleanly removes the parent FilterExec and prunes fragments.
    let pre_read: Arc<dyn ExecutionPlan> = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()),
            None,
        )
        .unwrap(),
    );
    let pre_filter: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::filter::FilterExec::try_new(static_pred.clone(), pre_read)
            .unwrap(),
    );
    let pre_opt = FilterPushdown::new()
        .optimize(pre_filter, &ConfigOptions::default())
        .unwrap();
    assert!(
        find_filtered_read(&pre_opt).is_some() && pre_opt.name() == "FilteredReadExec",
        "Pre-phase FilterPushdown must push wire-safe static filter directly into FilteredReadExec: {}",
        datafusion::physical_plan::displayable(pre_opt.as_ref()).indent(true)
    );
    let pre_batches = collect(pre_opt, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&pre_batches, 0),
        (100..150).collect::<Vec<_>>()
    );

    // (b) Negative cases: every non-wire-safe static predicate MUST return PushedDown::No
    // and stay on the parent FilterExec.
    let mut all_cols_opts =
        FilteredReadOptions::new(dataset.full_projection().with_row_id().with_row_addr());
    all_cols_opts.fragment_id_column = Some(FragmentIdColumn::new("_fragid"));
    let neg_read =
        Arc::new(FilteredReadExec::try_new(dataset.clone(), all_cols_opts, None).unwrap());
    let neg_schema = neg_read.schema();

    let f16_idx = neg_schema.index_of("f16").unwrap();
    let d64_idx = neg_schema.index_of("d64").unwrap();
    let s_idx = neg_schema.index_of("s").unwrap();
    let vec_idx = neg_schema.index_of("vec").unwrap();
    let rowid_idx = neg_schema.index_of("_rowid").unwrap();
    let rowaddr_idx = neg_schema.index_of(ROW_ADDR).unwrap();
    let fragid_idx = neg_schema.index_of("_fragid").unwrap();
    let id_idx = neg_schema.index_of("id").unwrap();

    let df_schema: datafusion::common::DFSchema = neg_schema.as_ref().clone().try_into().unwrap();
    let opaque_udf_phys = ctx
        .create_physical_expr(udf.call(vec![logical_col("id")]), &df_schema)
        .unwrap();

    let rejected_preds: Vec<Arc<dyn PhysicalExpr>> = vec![
        // Float16 column
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("f16", f16_idx)))),
        // Date64 literal
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("d64", d64_idx)),
            Operator::Eq,
            lit(ScalarValue::Date64(Some(0))),
        )),
        // Cast to non-UTC named timezone
        Arc::new(IsNotNullExpr::new(Arc::new(CastExpr::new(
            Arc::new(Column::new("s", s_idx)),
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
            None,
        )))),
        // Null literal
        Arc::new(IsNotNullExpr::new(lit(ScalarValue::Null))),
        // System / virtual columns
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("_rowid", rowid_idx)),
            Operator::Gt,
            lit(ScalarValue::UInt64(Some(0))),
        )),
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new(ROW_ADDR, rowaddr_idx)),
            Operator::Gt,
            lit(ScalarValue::UInt64(Some(0))),
        )),
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("_fragid", fragid_idx)),
            Operator::Eq,
            lit(ScalarValue::UInt64(Some(0))),
        )),
        // FixedSizeList column
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("vec", vec_idx)))),
        // Opaque UDF
        opaque_udf_phys,
    ];
    let _ = id_idx;

    let neg_prop = neg_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: rejected_preds
                    .iter()
                    .map(|f| ChildFilterPushdownResult {
                        filter: f.clone(),
                        child_results: vec![],
                    })
                    .collect(),
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap();
    assert!(
        neg_prop.filters.iter().all(|r| matches!(r, PushedDown::No)),
        "all non-wire-safe predicates must be rejected: {:?}",
        neg_prop.filters
    );
    assert!(neg_prop.updated_node.is_none());

    // Parent FilterExec over FilteredReadExec still evaluates rejected predicates accurately.
    let parent_filter: Arc<dyn ExecutionPlan> =
        Arc::new(FilterExec::try_new(rejected_preds[0].clone(), neg_read).unwrap());
    let optimized = FilterPushdown::new_post_optimization()
        .optimize(parent_filter, &ConfigOptions::default())
        .unwrap();
    let out = collect(optimized, ctx.task_ctx()).await.unwrap();
    assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 200);
}

/// Test 5: Soundness barriers (`scan_range_before_filter`, `scan_range_after_filter`,
/// `with_deleted_rows`, `with_plan`, `RowStream`) and `with_fetch` / `fetch` /
/// `with_native_scalar_index_range` guards when dynamic filters are present.
#[tokio::test]
async fn test_soundness_barriers_and_with_fetch() {
    let dir = TempStrDir::default();
    let mut ds = write_multi_fragment_fact(dir.as_str(), 4, 50, true).await;
    ds.create_index(
        &["category"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let dataset = Arc::new(ds);

    let k_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("k", 0)),
        Operator::GtEq,
        lit(ScalarValue::Int32(Some(10))),
    ));
    let dyn_pred: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        lit(true),
    ));
    let test_push = |exec: &FilteredReadExec| {
        let prop = exec
            .handle_child_pushdown_result(
                FilterPushdownPhase::Post,
                ChildPushdownResult {
                    parent_filters: vec![
                        ChildFilterPushdownResult {
                            filter: k_pred.clone(),
                            child_results: vec![],
                        },
                        ChildFilterPushdownResult {
                            filter: dyn_pred.clone(),
                            child_results: vec![],
                        },
                    ],
                    self_filters: vec![],
                },
                &ConfigOptions::default(),
            )
            .unwrap();
        assert!(matches!(
            prop.filters.as_slice(),
            [PushedDown::No, PushedDown::No]
        ));
        assert!(prop.updated_node.is_none());
    };

    // 1. scan_range_before_filter
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(dataset.full_projection())
            .with_scan_range_before_filter(0..10)
            .unwrap(),
        None,
    )
    .unwrap();
    test_push(&exec);

    // 2. scan_range_after_filter
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(dataset.full_projection())
            .with_filter(None, Some(logical_col("k").gt_eq(logical_lit(0))))
            .unwrap()
            .with_scan_range_after_filter(0..10)
            .unwrap(),
        None,
    )
    .unwrap();
    test_push(&exec);

    // 3. with_deleted_rows
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(dataset.full_projection())
            .with_deleted_rows()
            .unwrap(),
        None,
    )
    .unwrap();
    test_push(&exec);

    // 4. with_plan
    let mut plan_rows = RowAddrTreeMap::new();
    plan_rows.insert_fragment(0);
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(dataset.full_projection()),
        None,
    )
    .unwrap()
    .with_plan(FilteredReadPlan {
        rows: plan_rows,
        filters: HashMap::new(),
        scan_range_after_filter: None,
    })
    .await
    .unwrap();
    test_push(&exec);

    // 5. RowStream
    let row_stream_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ADDR,
        DataType::UInt64,
        false,
    )]));
    let row_stream_input: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![]], row_stream_schema, None).unwrap();
    let exec = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(dataset.full_projection()),
        Some(row_stream_input),
    )
    .unwrap();
    test_push(&exec);

    // 6. with_fetch & fetch return None once dynamic filter is pushed (plain & indexed).
    let plain = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()),
            None,
        )
        .unwrap(),
    );
    let plain_pushed = plain
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_pred.clone(),
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    assert!(plain_pushed.fetch().is_none());
    assert!(plain_pushed.with_fetch(Some(5)).is_none());

    let index_info = dataset.scalar_index_info().await.unwrap();
    let planner = Planner::new(Arc::new(dataset.schema().into()));
    let cat_expr = planner.parse_filter("category = 0").unwrap();
    let cat_plan =
        create_filter_plan(planner.optimize_expr(cat_expr).unwrap(), &index_info, true).unwrap();
    let scalar_idx: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        dataset.clone(),
        cat_plan.index_query.clone().unwrap(),
        IndexExprResultWireFormat::default(),
    ));
    let indexed = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()).with_filter_plan(cat_plan),
            Some(scalar_idx),
        )
        .unwrap(),
    );
    let idx_pushed = indexed
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_pred,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let idx_pushed_read = find_filtered_read(&idx_pushed).unwrap();
    assert!(idx_pushed_read.fetch().is_none());
    assert!(idx_pushed_read.with_fetch(Some(5)).is_none());
    assert!(
        idx_pushed_read
            .with_native_scalar_index_range(0..5)
            .unwrap()
            .is_none()
    );
}

/// Test 6: Overlay staleness on the join key column prevents false fragment pruning.
#[tokio::test]
async fn test_overlay_staleness_prevents_false_prune() {
    let dir = TempStrDir::default();
    let dataset = write_multi_fragment_fact(dir.as_str(), 4, 100, true).await;

    // Fragment 0 originally has k in 0..100 (ZoneMap min=0, max=99).
    // Commit a data overlay updating row 0 of fragment 0 to k = 350 (inside fragment 3's range).
    let read_version = dataset.version().version;
    let k_field_id = dataset.schema().field("k").unwrap().id;
    let overlay_schema = dataset.schema().project_by_ids(&[k_field_id], true);
    let filename = "k_overlay.lance".to_string();
    let path = dataset
        .table_state
        .base
        .clone()
        .join("data")
        .join(filename.as_str());
    let obj_writer = dataset.table_state.storage.create(&path).await.unwrap();
    let file_version = dataset.manifest.data_storage_format.lance_file_format();
    let mut writer = lance_file::versions::create_writer(
        file_version,
        obj_writer,
        overlay_schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    writer
        .write_column(0, Arc::new(Int32Array::from(vec![350])))
        .await
        .unwrap();
    let summary = writer.finish().await.unwrap();
    let mut data_file = DataFile::new_unstarted(filename, file_version);
    data_file.fields = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(fid, _)| *fid as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.column_indices = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(_, cidx)| *cidx as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
    let overlay = DataOverlayFile {
        data_file,
        coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
        committed_version: 0,
    };
    let overlaid_ds = Arc::new(
        Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset)),
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![overlay],
                }],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap(),
    );

    // Join with k = 350: MUST return BOTH the overlaid row from fragment 0 AND row 350 from fragment 3!
    let build_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "bk",
        DataType::Int32,
        false,
    )]));
    let build_batch = RecordBatch::try_new(
        build_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![350]))],
    )
    .unwrap();
    let build_exec: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![build_batch]], build_schema, None).unwrap();
    let probe_exec = Arc::new(
        FilteredReadExec::try_new(
            overlaid_ds.clone(),
            FilteredReadOptions::new(overlaid_ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let join: Arc<dyn ExecutionPlan> = Arc::new(
        HashJoinExec::try_new(
            build_exec,
            probe_exec,
            vec![(
                Arc::new(Column::new("bk", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            datafusion::common::NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    );
    let pushed = FilterPushdown::new_post_optimization()
        .optimize(join, &ConfigOptions::default())
        .unwrap();
    let ctx = make_session(1);
    let batches = collect(pushed, ctx.task_ctx()).await.unwrap();
    let payloads: Vec<String> = batches
        .iter()
        .flat_map(|b| {
            let arr = b.column(3).as_string::<i32>();
            (0..arr.len()).map(move |i| arr.value(i).to_string())
        })
        .collect();
    assert_eq!(
        payloads.len(),
        2,
        "overlaid fragment 0 row must not be falsely pruned; got payloads: {payloads:?}"
    );
    assert!(payloads.contains(&"row-000000".to_string()));
    assert!(payloads.contains(&"row-000350".to_string()));
}

/// Test 7: Distinguishable streaming TopK (`NULLS FIRST` & multi-column + `TopKLateMaterialization`
/// producer/consumer ID rebinding) AND all 4 upstream DF 55.3.0 `AggregateExec` soundness
/// regressions (each asserting real producer `snapshot_generation > 0` AND exact results).
#[tokio::test]
async fn test_topk_and_aggregate_soundness_regressions() {
    // Part A: Distinguishable TopK on 16-fragment ZoneMap table with fragment_readahead = 1.
    let topk_dir = TempStrDir::default();
    let topk_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k1", DataType::Int32, true),
        ArrowField::new("k2", DataType::Int32, false),
        ArrowField::new("wide", DataType::Utf8, false),
    ]));
    let mut batches = Vec::new();
    for frag in 0..16 {
        let base = frag * 20;
        let k1s: Vec<Option<i32>> = (0..20)
            .map(|i| {
                if frag == 0 && i == 0 {
                    None
                } else {
                    Some(base + i)
                }
            })
            .collect();
        let k2s: Vec<i32> = (0..20).map(|i| (frag * 20 + i) * 3).collect();
        let wides: Vec<String> = (0..20).map(|i| format!("w-{frag:02}-{i:02}")).collect();
        batches.push(Ok(RecordBatch::try_new(
            topk_schema.clone(),
            vec![
                Arc::new(Int32Array::from(k1s)),
                Arc::new(Int32Array::from(k2s)),
                Arc::new(StringArray::from(wides)),
            ],
        )
        .unwrap()));
    }
    let mut topk_ds = Dataset::write(
        RecordBatchIterator::new(batches.into_iter(), topk_schema),
        topk_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 20,
            max_rows_per_group: 20,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    topk_ds
        .create_index(
            &["k1"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();

    let (topk_ds, io_probe) = open_with_io_probe(topk_dir.as_str(), None).await;
    // (A1) Single-column NULLS FIRST LIMIT 5
    let read_nf = Arc::new(
        FilteredReadExec::try_new(
            topk_ds.clone(),
            FilteredReadOptions::new(topk_ds.full_projection())
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1)),
            None,
        )
        .unwrap(),
    );
    let sort_nf: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(
            LexOrdering::new([PhysicalSortExpr::new(
                Arc::new(Column::new("k1", 0)),
                SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            )])
            .unwrap(),
            read_nf,
        )
        .with_fetch(Some(5)),
    );
    let pushed_nf = FilterPushdown::new_post_optimization()
        .optimize(sort_nf, &ConfigOptions::default())
        .unwrap();
    let dyn_nf = collect_dynamic_filter_exprs(&pushed_nf);
    assert!(!dyn_nf.is_empty());
    io_probe.lock().unwrap().clear();
    let ctx = make_session(4);
    let out_nf = collect(pushed_nf, ctx.task_ctx()).await.unwrap();
    let out_nf = concat_batches(&out_nf[0].schema(), &out_nf).unwrap();
    assert_eq!(out_nf.num_rows(), 5);
    let k1_arr = out_nf.column(0).as_primitive::<Int32Type>();
    assert!(k1_arr.is_null(0));
    assert_eq!(
        (1..5).map(|i| k1_arr.value(i)).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert!(
        dyn_nf.iter().any(|d| d.snapshot_generation() > 0),
        "NULLS FIRST SortExec must update dynamic filter generation"
    );
    let tail_gets: usize = topk_ds.fragments()[6..]
        .iter()
        .map(|f| io_probe.lock().unwrap().data_file_gets_for_fragment(f))
        .sum();
    assert_eq!(
        tail_gets, 0,
        "NULLS FIRST TopK should skip tail fragments with 0 data GETs"
    );

    // (A2) Multi-column TopK + TopKLateMaterialization producer/consumer rebinding
    let read_mc = Arc::new(
        FilteredReadExec::try_new(
            topk_ds.clone(),
            FilteredReadOptions::new(topk_ds.full_projection())
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1)),
            None,
        )
        .unwrap(),
    );
    let sort_mc: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(
            LexOrdering::new([
                PhysicalSortExpr::new(
                    Arc::new(Column::new("k1", 0)),
                    SortOptions {
                        descending: false,
                        nulls_first: false,
                    },
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("k2", 1)),
                    SortOptions {
                        descending: false,
                        nulls_first: false,
                    },
                ),
            ])
            .unwrap(),
            read_mc,
        )
        .with_fetch(Some(5)),
    );
    let pushed_mc = FilterPushdown::new_post_optimization()
        .optimize(sort_mc, &ConfigOptions::default())
        .unwrap();
    let rewritten_mc = TopKLateMaterialization::new()
        .optimize(pushed_mc, &ConfigOptions::default())
        .unwrap();
    // Verify the rewritten SortExec producer ID matches the narrowed FilteredReadExec consumer ID.
    let mut sort_producer_id = None;
    let mut visit_stack = vec![rewritten_mc.clone()];
    while let Some(node) = visit_stack.pop() {
        if let Some(s) = (node.as_ref() as &dyn std::any::Any).downcast_ref::<SortExec>() {
            sort_producer_id = s
                .dynamic_expressions_produced()
                .into_iter()
                .next()
                .and_then(|d| d.expression_id());
        }
        for c in node.children() {
            visit_stack.push(c.clone());
        }
    }
    let narrow_read = find_filtered_read(&rewritten_mc).unwrap();
    let narrow_dyn = collect_dynamic_filter_exprs(&(narrow_read as Arc<dyn ExecutionPlan>));
    assert_eq!(narrow_dyn.len(), 1);
    assert_eq!(
        narrow_dyn[0].expression_id(),
        sort_producer_id,
        "TopKLateMaterialization must rebind SortExec producer ID onto narrowed FilteredReadExec"
    );

    io_probe.lock().unwrap().clear();
    let out_mc = collect(rewritten_mc, ctx.task_ctx()).await.unwrap();
    let out_mc = concat_batches(&out_mc[0].schema(), &out_mc).unwrap();
    assert_eq!(out_mc.num_rows(), 5);
    let k1_mc = out_mc.column(0).as_primitive::<Int32Type>();
    assert_eq!(
        (0..5).map(|i| k1_mc.value(i)).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    assert!(
        narrow_dyn[0].snapshot_generation() > 0,
        "Rebound SortExec producer must advance generation on narrowed FilteredReadExec"
    );
    let mc_tail_gets: usize = topk_ds.fragments()[6..]
        .iter()
        .map(|f| io_probe.lock().unwrap().data_file_gets_for_fragment(f))
        .sum();
    assert_eq!(mc_tail_gets, 0);

    // Part B: All 4 DataFusion 55.3.0 AggregateExec soundness regressions!
    let agg_dir = TempStrDir::default();
    let agg_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("flag", DataType::Boolean, false),
    ]));
    // Fragment 0: (a=1, b=NULL, x=1, flag=true)
    // Fragment 1: (a=2, b=100,  x=100, flag=false)
    let f0 = RecordBatch::try_new(
        agg_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(1)])),
            Arc::new(Int32Array::from(vec![None])),
            Arc::new(Int32Array::from(vec![Some(1)])),
            Arc::new(BooleanArray::from(vec![true])),
        ],
    )
    .unwrap();
    let f1 = RecordBatch::try_new(
        agg_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(2)])),
            Arc::new(Int32Array::from(vec![Some(100)])),
            Arc::new(Int32Array::from(vec![Some(100)])),
            Arc::new(BooleanArray::from(vec![false])),
        ],
    )
    .unwrap();
    let f0_b = f0.clone();
    let f1_b = f1.clone();
    let mut agg_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(f0), Ok(f1), Ok(f0_b), Ok(f1_b)].into_iter(),
            agg_schema,
        ),
        agg_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 1,
            max_rows_per_group: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(agg_ds.fragments().len(), 4);
    for col_name in ["a", "b", "x"] {
        agg_ds
            .create_index(
                &[col_name],
                IndexType::ZoneMap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
    }
    let agg_ds = Arc::new(agg_ds);

    // TableProvider returning FilteredReadExec with MultiplePartitions(2) and
    // fragment_readahead(1) so DataFusion keeps AggregateExec(Partial) (which initializes
    // AggregateExec's dynamic filter) and each partition reads f0 before f1.
    #[derive(Debug)]
    struct MultiPartitionAggProvider {
        dataset: Arc<Dataset>,
        schema: arrow_schema::SchemaRef,
    }
    #[async_trait::async_trait]
    impl datafusion::datasource::TableProvider for MultiPartitionAggProvider {
        fn schema(&self) -> arrow_schema::SchemaRef {
            self.schema.clone()
        }
        fn table_type(&self) -> datafusion::datasource::TableType {
            datafusion::datasource::TableType::Base
        }
        async fn scan(
            &self,
            _state: &dyn datafusion::catalog::Session,
            projection: Option<&Vec<usize>>,
            _filters: &[datafusion::prelude::Expr],
            _limit: Option<usize>,
        ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
            let proj = match projection {
                Some(indices) => {
                    let cols: Vec<&str> = indices
                        .iter()
                        .map(|i| self.schema.field(*i).name().as_str())
                        .collect();
                    self.dataset
                        .empty_projection()
                        .union_columns(cols, OnMissing::Error)
                        .map_err(|e| datafusion::error::DataFusionError::External(e.into()))?
                }
                None => self.dataset.full_projection(),
            };
            let opts = FilteredReadOptions::new(proj)
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::MultiplePartitions(2));
            let exec = FilteredReadExec::try_new(self.dataset.clone(), opts, None)
                .map_err(|e| datafusion::error::DataFusionError::External(e.into()))?;
            Ok(Arc::new(exec))
        }
    }

    let agg_ctx = make_session(2);
    agg_ctx
        .register_table(
            "t",
            Arc::new(MultiPartitionAggProvider {
                schema: Arc::new(arrow_schema::Schema::from(agg_ds.schema())),
                dataset: agg_ds.clone(),
            }),
        )
        .unwrap();

    // Helper: plan SQL, verify consumer dynamic filter generation advances during execution, return (col0, col1).
    async fn run_agg_sql_and_assert_gen(ctx: &SessionContext, sql: &str) -> (i64, i64) {
        let df = ctx.sql(sql).await.unwrap();
        let plan = df.create_physical_plan().await.unwrap();
        let read = find_filtered_read(&plan).expect("FilteredReadExec must be in agg plan");
        let consumer_dfs = collect_dynamic_filter_exprs(&(read as Arc<dyn ExecutionPlan>));
        assert!(
            !consumer_dfs.is_empty(),
            "AggregateExec must push a dynamic filter onto FilteredReadExec for SQL: {sql}"
        );
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert!(
            consumer_dfs.iter().any(|d| d.snapshot_generation() > 0),
            "AggregateExec must actually publish a dynamic filter update for SQL: {sql}"
        );
        let get_i64 = |idx: usize| -> i64 {
            let col = batch.column(idx);
            match col.data_type() {
                DataType::Int32 => col.as_primitive::<Int32Type>().value(0) as i64,
                DataType::Int64 => col.as_primitive::<Int64Type>().value(0),
                other => panic!("unexpected agg output type {other:?}"),
            }
        };
        (get_i64(0), get_i64(1))
    }

    // Bug 1: SELECT MIN(a), MAX(b) with NULL in fragment 0
    assert_eq!(
        run_agg_sql_and_assert_gen(&agg_ctx, "SELECT MIN(a), MAX(b) FROM t").await,
        (1, 100)
    );
    // Bug 2: SELECT MIN(x) FILTER (WHERE flag), MAX(x) FILTER (WHERE NOT flag)
    assert_eq!(
        run_agg_sql_and_assert_gen(
            &agg_ctx,
            "SELECT MIN(x) FILTER (WHERE flag), MAX(x) FILTER (WHERE NOT flag) FROM t"
        )
        .await,
        (1, 100)
    );
    // Bug 3: SELECT MIN(a), MAX(b + 1)
    assert_eq!(
        run_agg_sql_and_assert_gen(&agg_ctx, "SELECT MIN(a), MAX(b + 1) FROM t").await,
        (1, 101)
    );

    // Bug 4: Computed projection remapping:
    // AggregateExec(Partial, MIN(y), MAX(b)) -> ProjectionExec(CAST(a AS BIGINT) AS y, b) -> FilteredReadExec
    let base_read = Arc::new(
        FilteredReadExec::try_new(
            agg_ds.clone(),
            FilteredReadOptions::new(agg_ds.full_projection())
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1)),
            None,
        )
        .unwrap(),
    );
    let proj_exec: Arc<dyn ExecutionPlan> = Arc::new(
        ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(
                    Arc::new(CastExpr::new(
                        Arc::new(Column::new("a", 0)),
                        DataType::Int64,
                        None,
                    )),
                    "y",
                ),
                ProjectionExpr::new(Arc::new(Column::new("b", 1)), "b"),
            ],
            base_read,
        )
        .unwrap(),
    );
    let proj_schema = proj_exec.schema();
    let min_y = AggregateExprBuilder::new(
        datafusion::functions_aggregate::min_max::min_udaf(),
        vec![Arc::new(Column::new("y", 0))],
    )
    .schema(proj_schema.clone())
    .alias("min_y")
    .build()
    .unwrap();
    let max_b = AggregateExprBuilder::new(
        datafusion::functions_aggregate::min_max::max_udaf(),
        vec![Arc::new(Column::new("b", 1))],
    )
    .schema(proj_schema.clone())
    .alias("max_b")
    .build()
    .unwrap();
    let agg_exec: Arc<dyn ExecutionPlan> = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![]),
            vec![Arc::new(min_y), Arc::new(max_b)],
            vec![None, None],
            proj_exec,
            proj_schema,
        )
        .unwrap(),
    );
    let agg_pushed = FilterPushdown::new_post_optimization()
        .optimize(agg_exec, &ConfigOptions::default())
        .unwrap();
    let agg_read = find_filtered_read(&agg_pushed).unwrap();
    let agg_dfs = collect_dynamic_filter_exprs(&(agg_read as Arc<dyn ExecutionPlan>));
    assert_eq!(agg_dfs.len(), 1);
    let agg_batches = collect(agg_pushed, agg_ctx.task_ctx()).await.unwrap();
    let agg_out = concat_batches(&agg_batches[0].schema(), &agg_batches).unwrap();
    assert!(
        agg_dfs[0].snapshot_generation() > 0,
        "Projected AggregateExec must publish dynamic filter update onto consumer"
    );
    assert_eq!(agg_out.column(0).as_primitive::<Int64Type>().value(0), 1);
    assert_eq!(agg_out.column(1).as_primitive::<Int32Type>().value(0), 100);

    // Bug 5 (Step 2A #3): Literal projection remapping (`1 AS y` -> `1 < 1` literal vs literal):
    // AggregateExec(Partial, MIN(y), MAX(b)) -> ProjectionExec(1 AS y, b) -> FilteredReadExec
    let lit_base_read = Arc::new(
        FilteredReadExec::try_new(
            agg_ds.clone(),
            FilteredReadOptions::new(agg_ds.full_projection())
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1)),
            None,
        )
        .unwrap(),
    );
    let lit_proj_exec: Arc<dyn ExecutionPlan> = Arc::new(
        ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(lit(ScalarValue::Int64(Some(1))), "y"),
                ProjectionExpr::new(Arc::new(Column::new("b", 1)), "b"),
            ],
            lit_base_read,
        )
        .unwrap(),
    );
    let lit_proj_schema = lit_proj_exec.schema();
    let lit_min_y = AggregateExprBuilder::new(
        datafusion::functions_aggregate::min_max::min_udaf(),
        vec![Arc::new(Column::new("y", 0))],
    )
    .schema(lit_proj_schema.clone())
    .alias("min_y")
    .build()
    .unwrap();
    let lit_max_b = AggregateExprBuilder::new(
        datafusion::functions_aggregate::min_max::max_udaf(),
        vec![Arc::new(Column::new("b", 1))],
    )
    .schema(lit_proj_schema.clone())
    .alias("max_b")
    .build()
    .unwrap();
    let lit_agg_exec: Arc<dyn ExecutionPlan> = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![]),
            vec![Arc::new(lit_min_y), Arc::new(lit_max_b)],
            vec![None, None],
            lit_proj_exec,
            lit_proj_schema,
        )
        .unwrap(),
    );
    let lit_agg_pushed = FilterPushdown::new_post_optimization()
        .optimize(lit_agg_exec, &ConfigOptions::default())
        .unwrap();
    let lit_agg_read = find_filtered_read(&lit_agg_pushed).unwrap();
    let lit_agg_dfs = collect_dynamic_filter_exprs(&(lit_agg_read as Arc<dyn ExecutionPlan>));
    assert_eq!(lit_agg_dfs.len(), 1);
    let lit_agg_batches = collect(lit_agg_pushed, agg_ctx.task_ctx()).await.unwrap();
    let lit_agg_out = concat_batches(&lit_agg_batches[0].schema(), &lit_agg_batches).unwrap();
    assert!(
        lit_agg_dfs[0].snapshot_generation() > 0,
        "Literal-projected AggregateExec must publish `1 < 1` dynamic filter update onto consumer"
    );
    assert_eq!(
        lit_agg_out.column(0).as_primitive::<Int64Type>().value(0),
        1
    );
    assert_eq!(
        lit_agg_out.column(1).as_primitive::<Int32Type>().value(0),
        100,
        "Soundness guard must block literal-vs-literal `1 < 1` AggregateExec snapshot"
    );
}

/// Test 8: Column-reordering ProjectionExec, unprojected full_filter, fragment_id_column,
/// public `with_projection` clearing pushed dynamic filters, crate `with_projection_keeping_filters`
/// remapping, `TopKLateMaterialization` swapped-alias regression with generation check,
/// `statistics_from_inputs` Inexact, `with_plan -> with_projection -> reset_plan_states`,
/// and executing a dynamic join twice across `reset_plan_states`.
#[tokio::test]
async fn test_projection_reordering_precomputed_plan_and_reset_state() {
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("key", DataType::Int32, false),
        ArrowField::new("other", DataType::Int32, false),
        ArrowField::new("wide", DataType::Utf8, false),
    ]));
    // Fragment 0: (key=10, other=0, wide="w0")
    // Fragment 1: (key=1,  other=100, wide="w1")
    let f0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![10])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(StringArray::from(vec!["w0"])),
        ],
    )
    .unwrap();
    let f1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![100])),
            Arc::new(StringArray::from(vec!["w1"])),
        ],
    )
    .unwrap();
    let ds = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(f0), Ok(f1)].into_iter(), schema),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 1,
                max_rows_per_group: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    // (a) TopKLateMaterialization swapped-alias regression:
    // SELECT key AS other, other AS key, wide ORDER BY other ASC NULLS FIRST, key ASC NULLS FIRST LIMIT 1
    // Winning row MUST be (other=1, key=100, wide="w1"), NOT fragment 0!
    let read_exec = Arc::new(
        FilteredReadExec::try_new(
            ds.clone(),
            FilteredReadOptions::new(ds.full_projection())
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1)),
            None,
        )
        .unwrap(),
    );
    let swapped_proj: Arc<dyn ExecutionPlan> = Arc::new(
        ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(Arc::new(Column::new("key", 0)), "other"),
                ProjectionExpr::new(Arc::new(Column::new("other", 1)), "key"),
                ProjectionExpr::new(Arc::new(Column::new("wide", 2)), "wide"),
            ],
            read_exec,
        )
        .unwrap(),
    );
    let swapped_sort: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(
            LexOrdering::new([
                PhysicalSortExpr::new(
                    Arc::new(Column::new("other", 0)),
                    SortOptions {
                        descending: false,
                        nulls_first: true,
                    },
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("key", 1)),
                    SortOptions {
                        descending: false,
                        nulls_first: true,
                    },
                ),
            ])
            .unwrap(),
            swapped_proj,
        )
        .with_fetch(Some(1)),
    );
    let pushed_swapped = FilterPushdown::new_post_optimization()
        .optimize(swapped_sort, &ConfigOptions::default())
        .unwrap();
    let rewritten_swapped = TopKLateMaterialization::new()
        .optimize(pushed_swapped, &ConfigOptions::default())
        .unwrap();
    let narrow_swapped = find_filtered_read(&rewritten_swapped).unwrap();
    let swapped_dfs = collect_dynamic_filter_exprs(&(narrow_swapped as Arc<dyn ExecutionPlan>));
    assert_eq!(swapped_dfs.len(), 1);
    let ctx = make_session(1);
    let swapped_batches = collect(rewritten_swapped, ctx.task_ctx()).await.unwrap();
    let swapped_out = concat_batches(&swapped_batches[0].schema(), &swapped_batches).unwrap();
    assert_eq!(swapped_out.num_rows(), 1);
    assert_eq!(
        swapped_out.column(0).as_primitive::<Int32Type>().value(0),
        1
    );
    assert_eq!(
        swapped_out.column(1).as_primitive::<Int32Type>().value(0),
        100
    );
    assert_eq!(swapped_out.column(2).as_string::<i32>().value(0), "w1");
    assert!(
        swapped_dfs[0].snapshot_generation() > 0,
        "Swapped-alias TopK must observe real producer generation updates"
    );

    // (b) Public with_projection clears pushed_dynamic_filters; crate with_projection_keeping_filters
    // remaps indices and errors when a referenced column is dropped; statistics_from_inputs is Inexact.
    let mut opts = FilteredReadOptions::new(ds.full_projection());
    opts.fragment_id_column = Some(FragmentIdColumn::new("_fragid"));
    let exec_with_fragid = Arc::new(FilteredReadExec::try_new(ds.clone(), opts, None).unwrap());
    let dyn_key = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("key", 0)) as Arc<dyn PhysicalExpr>],
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("key", 0)),
            Operator::Eq,
            lit(ScalarValue::Int32(Some(1))),
        )),
    ));
    dyn_key.mark_complete();
    let pushed_fragid = exec_with_fragid
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_key,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let pushed_fragid_read = find_filtered_read(&pushed_fragid).unwrap();
    // Statistics must be Inexact when dynamic filters are present.
    let stats = StatisticsContext::new()
        .compute(pushed_fragid_read.as_ref(), &StatisticsArgs::default())
        .unwrap();
    assert!(matches!(stats.num_rows, Precision::Inexact(_)));
    // Execute with fragment_id_column and verify post-projection dynamic filter works.
    let fragid_batches = collect(pushed_fragid.clone(), ctx.task_ctx())
        .await
        .unwrap();
    let fragid_out = concat_batches(&fragid_batches[0].schema(), &fragid_batches).unwrap();
    assert_eq!(fragid_out.num_rows(), 1);
    assert_eq!(fragid_out.column(0).as_primitive::<Int32Type>().value(0), 1);

    // Public with_projection clears pushed_dynamic_filters (UseJoinLateMaterialization safety).
    let narrow_proj = ds
        .empty_projection()
        .union_columns(["other", "key"], OnMissing::Error)
        .unwrap();
    let cleared_opts = pushed_fragid_read
        .options()
        .clone()
        .with_projection(narrow_proj.clone());
    assert!(cleared_opts.pushed_dynamic_filters.is_empty());

    // Crate-internal with_projection_keeping_filters preserves filters and remaps column indices.
    let remapped_read = pushed_fragid_read.with_projection(narrow_proj).unwrap();
    let remapped_batches = collect(Arc::new(remapped_read), ctx.task_ctx())
        .await
        .unwrap();
    let remapped_out = concat_batches(&remapped_batches[0].schema(), &remapped_batches).unwrap();
    assert_eq!(remapped_out.num_rows(), 1);
    assert_eq!(remapped_out.schema().field(0).name(), "key");
    assert_eq!(
        remapped_out.column(0).as_primitive::<Int32Type>().value(0),
        1
    );
    assert_eq!(remapped_out.schema().field(1).name(), "other");
    assert_eq!(
        remapped_out.column(1).as_primitive::<Int32Type>().value(0),
        100
    );

    // Explicitly verify column-index remapping (`other` moves from index 1 -> index 0).
    let full_read_for_remap = Arc::new(
        FilteredReadExec::try_new(
            ds.clone(),
            FilteredReadOptions::new(ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let dyn_other = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("other", 1)) as Arc<dyn PhysicalExpr>],
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("other", 1)),
            Operator::Eq,
            lit(ScalarValue::Int32(Some(100))),
        )),
    ));
    dyn_other.mark_complete();
    let pushed_other = full_read_for_remap
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_other,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let pushed_other_read = find_filtered_read(&pushed_other).unwrap();
    let only_other_proj = ds
        .empty_projection()
        .union_columns(["other"], OnMissing::Error)
        .unwrap();
    let remapped_other = pushed_other_read.with_projection(only_other_proj).unwrap();
    let remapped_other_batches = collect(Arc::new(remapped_other), ctx.task_ctx())
        .await
        .unwrap();
    let remapped_other_out =
        concat_batches(&remapped_other_batches[0].schema(), &remapped_other_batches).unwrap();
    assert_eq!(remapped_other_out.num_rows(), 1);
    assert_eq!(remapped_other_out.schema().field(0).name(), "other");
    assert_eq!(
        remapped_other_out
            .column(0)
            .as_primitive::<Int32Type>()
            .value(0),
        100
    );

    // Dropping referenced column `key` returns Err.
    let drop_key_proj = ds
        .empty_projection()
        .union_columns(["other"], OnMissing::Error)
        .unwrap();
    assert!(pushed_fragid_read.with_projection(drop_key_proj).is_err());

    // (c) with_plan(subset) -> with_projection -> reset_plan_states -> execute preserves exact subset!
    let mut subset_rows = RowAddrTreeMap::new();
    subset_rows.insert_fragment(1);
    let preplanned = FilteredReadExec::try_new(
        ds.clone(),
        FilteredReadOptions::new(ds.full_projection()),
        None,
    )
    .unwrap()
    .with_plan(FilteredReadPlan {
        rows: subset_rows,
        filters: HashMap::new(),
        scan_range_after_filter: None,
    })
    .await
    .unwrap();
    let projected_preplanned: Arc<dyn ExecutionPlan> = Arc::new(
        preplanned
            .with_projection(
                ds.empty_projection()
                    .union_columns(["key", "wide"], OnMissing::Error)
                    .unwrap(),
            )
            .unwrap(),
    );
    let before_reset = collect(projected_preplanned.clone(), ctx.task_ctx())
        .await
        .unwrap();
    assert_eq!(sorted_i32_col(&before_reset, 0), vec![1]);
    let after_reset_plan = reset_plan_states(projected_preplanned).unwrap();
    let after_reset = collect(after_reset_plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&after_reset, 0),
        vec![1],
        "with_plan -> with_projection -> reset_plan_states must preserve explicit precomputed subset"
    );

    // (d) Executing a dynamic join plan with disjoint build keys across `reset_plan_states`
    // and re-pushdown clears prior dynamic filter state cleanly without cross-run leakage.
    let build_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "bk",
        DataType::Int32,
        false,
    )]));
    let b1 = RecordBatch::try_new(
        build_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![10]))],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        build_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1]))],
    )
    .unwrap();
    let join1: Arc<dyn ExecutionPlan> = Arc::new(
        HashJoinExec::try_new(
            MemorySourceConfig::try_new_exec(&[vec![b1]], build_schema.clone(), None).unwrap(),
            Arc::new(
                FilteredReadExec::try_new(
                    ds.clone(),
                    FilteredReadOptions::new(ds.full_projection()),
                    None,
                )
                .unwrap(),
            ),
            vec![(
                Arc::new(Column::new("bk", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("key", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            datafusion::common::NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    );
    let join1_pushed = FilterPushdown::new_post_optimization()
        .optimize(join1, &ConfigOptions::default())
        .unwrap();
    let r1 = collect(join1_pushed.clone(), ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&r1, 1), vec![10]);

    // Reset state (clears pushed dynamic filter on probe FilteredReadExec), swap build side to
    // disjoint key `1` (fragment 1), re-run pushdown, and verify exact disjoint result `[1]`.
    let reset_join = reset_plan_states(join1_pushed).unwrap();
    let reset_probe = find_filtered_read(&reset_join).unwrap();
    assert!(
        collect_dynamic_filter_exprs(&(reset_probe.clone() as Arc<dyn ExecutionPlan>)).is_empty(),
        "reset_state must clear pushed dynamic filters on FilteredReadExec"
    );
    let join2: Arc<dyn ExecutionPlan> = Arc::new(
        HashJoinExec::try_new(
            MemorySourceConfig::try_new_exec(&[vec![b2]], build_schema, None).unwrap(),
            reset_probe,
            vec![(
                Arc::new(Column::new("bk", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("key", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            datafusion::common::NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    );
    let join2_pushed = FilterPushdown::new_post_optimization()
        .optimize(join2, &ConfigOptions::default())
        .unwrap();
    let r2 = collect(join2_pushed, ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&r2, 1), vec![1]);
}

/// Test 9: Budgeted scan (`ScanBudget` read memory limit) with dynamic pruning on both
/// initial-poll (`AllComplete`) and per-fragment (`Watching`) paths.
#[tokio::test]
async fn test_budgeted_scan_with_dynamic_pruning() {
    let dir = TempStrDir::default();
    let _ds = write_multi_fragment_fact(dir.as_str(), 6, 50, true).await;

    let session = Arc::new(
        Session::new(0, 0, Default::default()).with_read_memory_budget(
            ReadMemoryBudget::new(8 * 1024 * 1024)
                .with_min_unit_bytes(64)
                .unwrap(),
        ),
    );
    let (dataset, io_probe) = open_with_io_probe(dir.as_str(), Some(session)).await;
    let ctx = make_session(1);

    // Path A: Completed dynamic filter matching fragment 4 (k in 200..250).
    let read_exec = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()),
            None,
        )
        .unwrap(),
    );
    let k_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let dyn_complete = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![k_col.clone()],
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                k_col.clone(),
                Operator::GtEq,
                lit(ScalarValue::Int32(Some(210))),
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(
                k_col.clone(),
                Operator::LtEq,
                lit(ScalarValue::Int32(Some(220))),
            )),
        )),
    ));
    dyn_complete.mark_complete();
    let pushed = read_exec
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_complete,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();

    io_probe.lock().unwrap().clear();
    let out = collect(pushed, ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&out, 0), (210..=220).collect::<Vec<_>>());
    {
        let io = io_probe.lock().unwrap();
        for frag in dataset.fragments().iter() {
            if frag.id != 4 {
                assert_eq!(io.data_file_gets_for_fragment(frag), 0);
            }
        }
    }

    // Path B: Watching dynamic filter (SortExec NULLS FIRST TopK under ScanBudget).
    let read_watch = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection())
                .with_fragment_readahead(1)
                .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1)),
            None,
        )
        .unwrap(),
    );
    let sort_watch: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(
            LexOrdering::new([PhysicalSortExpr::new(
                k_col,
                SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            )])
            .unwrap(),
            read_watch,
        )
        .with_fetch(Some(5)),
    );
    let pushed_watch = FilterPushdown::new_post_optimization()
        .optimize(sort_watch, &ConfigOptions::default())
        .unwrap();
    io_probe.lock().unwrap().clear();
    let out_watch = collect(pushed_watch, ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&out_watch, 0), vec![0, 1, 2, 3, 4]);
    assert_eq!(
        io_probe
            .lock()
            .unwrap()
            .data_file_gets_for_fragment(&dataset.fragments()[5]),
        0,
        "budgeted Watching TopK must skip tail fragment 5"
    );
}

/// Test 10: Scanner `use_scalar_index(false)` and `ignored_scalar_index_names` are threaded
/// into `FilteredReadOptions` and respected by `DynamicFragmentPruner`.
#[tokio::test]
async fn test_scanner_index_policy_and_ignored_scalar_index_names() {
    let dir = TempStrDir::default();
    let _ds = write_multi_fragment_fact(dir.as_str(), 4, 50, true).await;
    let (dataset, io_probe) = open_with_io_probe(dir.as_str(), None).await;
    let idx_name = dataset.load_indices().await.unwrap()[0].name.clone();

    let ctx = make_session(1);
    let k_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let make_dyn_bounds = || {
        let dyn_expr = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![k_col.clone()],
            Arc::new(BinaryExpr::new(
                Arc::new(BinaryExpr::new(
                    k_col.clone(),
                    Operator::GtEq,
                    lit(ScalarValue::Int32(Some(100))),
                )),
                Operator::And,
                Arc::new(BinaryExpr::new(
                    k_col.clone(),
                    Operator::LtEq,
                    lit(ScalarValue::Int32(Some(110))),
                )),
            )),
        ));
        dyn_expr.mark_complete();
        dyn_expr
    };

    // Case 1: Scanner::use_scalar_index(false) -> FilteredReadExec must NOT read index files.
    let mut scan_no_idx = dataset.scan();
    scan_no_idx.use_scalar_index(false);
    let plan_no_idx = scan_no_idx.create_plan().await.unwrap();
    let read_no_idx = find_filtered_read(&plan_no_idx).unwrap();
    assert!(!read_no_idx.options().use_scalar_index);
    let pushed_no_idx = read_no_idx
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: make_dyn_bounds(),
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    io_probe.lock().unwrap().clear();
    let out1 = collect(pushed_no_idx, ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&out1, 0), (100..=110).collect::<Vec<_>>());
    assert_eq!(
        io_probe.lock().unwrap().total_index_gets(),
        0,
        "use_scalar_index(false) must never open scalar index files during dynamic pruning"
    );

    // Case 2: Scanner::ignore_scalar_indices([idx_name]) -> must NOT open ignored index!
    let mut scan_ignored = dataset.scan();
    scan_ignored.with_ignored_scalar_indices([idx_name.as_str()]);
    let plan_ignored = scan_ignored.create_plan().await.unwrap();
    let read_ignored = find_filtered_read(&plan_ignored).unwrap();
    assert!(
        read_ignored
            .options()
            .ignored_scalar_index_names
            .contains(&idx_name)
    );
    let pushed_ignored = read_ignored
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: make_dyn_bounds(),
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    io_probe.lock().unwrap().clear();
    let out2 = collect(pushed_ignored, ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&out2, 0), (100..=110).collect::<Vec<_>>());
    assert_eq!(
        io_probe.lock().unwrap().total_index_gets(),
        0,
        "ignored_scalar_index_names must prevent opening the ignored index during dynamic pruning"
    );
}

/// Test 11 (Step 2A #1 & #2):
/// (a) Explicit `with_plan(subset)` remains authoritative even when built from `options` that
///     already carry a pushed dynamic filter (`lit(true)` must NOT widen past `subset`).
/// (b) `with_fetch` declines explicit precomputed plans (`None`).
/// (c) Replacing an index child via `with_new_children` after lazy plan materialization does
///     NOT reuse the old index child's cached row mask.
#[tokio::test]
async fn test_precomputed_plan_and_with_new_children_isolation() {
    use lance_core::utils::address::RowAddress;

    let dir = TempStrDir::default();
    let mut ds = write_multi_fragment_fact(dir.as_str(), 4, 20, false).await;
    ds.create_index(
        &["k"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let ctx = make_session(1);

    // (a) Push a dynamic filter (`lit(true)`), rebuild from the resulting options, and attach
    // an explicit precomputed plan selecting only row 3 of fragment 0 (`k == 3`).
    let base_read = Arc::new(
        FilteredReadExec::try_new(
            ds.clone(),
            FilteredReadOptions::new(ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let dyn_true = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        lit(true),
    ));
    dyn_true.mark_complete();
    let pushed_plan = base_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_true,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let pushed_read = find_filtered_read(&pushed_plan).unwrap();

    let mut subset_rows = RowAddrTreeMap::new();
    subset_rows.insert(RowAddress::new_from_parts(0, 3).into());
    let planned_with_dyn =
        FilteredReadExec::try_new(ds.clone(), pushed_read.options().clone(), None)
            .unwrap()
            .with_plan(FilteredReadPlan {
                rows: subset_rows.clone(),
                filters: HashMap::new(),
                scan_range_after_filter: None,
            })
            .await
            .unwrap();
    let out = collect(Arc::new(planned_with_dyn), ctx.task_ctx())
        .await
        .unwrap();
    assert_eq!(
        sorted_i32_col(&out, 0),
        vec![3],
        "with_plan(subset) must stay strictly authoritative even with pushed_dynamic_filters"
    );

    // (b) with_fetch must return None on an explicit precomputed plan (never silently drop it).
    let planned_no_dyn = FilteredReadExec::try_new(
        ds.clone(),
        FilteredReadOptions::new(ds.full_projection()),
        None,
    )
    .unwrap()
    .with_plan(FilteredReadPlan {
        rows: subset_rows,
        filters: HashMap::new(),
        scan_range_after_filter: None,
    })
    .await
    .unwrap();
    assert!(
        planned_no_dyn.with_fetch(Some(5)).is_none(),
        "with_fetch must decline explicit precomputed plans"
    );

    // (c) Materialize lazy plan with real ScalarIndexExec child A (`k < 5`, fragment 0), then
    // replace child via `with_new_children` with disjoint ScalarIndexExec child B (`k >= 40 AND k < 45`, fragment 2).
    let index_info = ds.scalar_index_info().await.unwrap();
    let planner = Planner::new(Arc::new(ds.schema().into()));
    let expr_a = planner.parse_filter("k < 5").unwrap();
    let plan_a =
        create_filter_plan(planner.optimize_expr(expr_a).unwrap(), &index_info, true).unwrap();
    let expr_b = planner.parse_filter("k >= 40 AND k < 45").unwrap();
    let plan_b =
        create_filter_plan(planner.optimize_expr(expr_b).unwrap(), &index_info, true).unwrap();
    let child_a: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        ds.clone(),
        plan_a.index_query.clone().unwrap(),
        IndexExprResultWireFormat::default(),
    ));
    let child_b: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        ds.clone(),
        plan_b.index_query.clone().unwrap(),
        IndexExprResultWireFormat::default(),
    ));
    let read_a = Arc::new(
        FilteredReadExec::try_new(
            ds.clone(),
            FilteredReadOptions::new(ds.full_projection()),
            Some(child_a),
        )
        .unwrap(),
    );
    let out_a = collect(read_a.clone(), ctx.task_ctx()).await.unwrap();
    assert_eq!(sorted_i32_col(&out_a, 0), vec![0, 1, 2, 3, 4]);

    #[allow(deprecated)]
    let read_b = read_a.with_new_children(vec![child_b]).unwrap();
    let out_b = collect(read_b, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&out_b, 0),
        vec![40, 41, 42, 43, 44],
        "with_new_children must not retain lazily cached row mask from previous index child"
    );
}

/// Test 12 (Step 2A #4, #6, #7):
/// (a) `NOT(opaque_udf(k) OR k = 1)` dynamic snapshot must NOT collapse to `AlwaysFalse`.
/// (b) `CastExpr` with `CastOptions { safe: true, .. }` is declined for static pushdown so
///     malformed strings stay NULL rather than throwing an execution error.
/// (c) Float32 `-NaN` comparison (`f < 1.0`) is preserved under both dynamic and static pushdown
///     with a ZoneMap index (never pruned by `signed_zero` `f >= -inf` rewrite).
#[tokio::test]
async fn test_not_approx_safe_cast_and_float_nan_soundness() {
    let dir = TempStrDir::default();
    let ds = Arc::new(write_multi_fragment_fact(dir.as_str(), 3, 10, true).await);
    let ctx = make_session(1);

    // (a) NOT(opaque_udf(k) OR k = 1) dynamic snapshot
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct IsEvenUdf {
        signature: Signature,
    }
    impl ScalarUDFImpl for IsEvenUdf {
        fn name(&self) -> &str {
            "is_even_step2a"
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, _: &[DataType]) -> datafusion::error::Result<DataType> {
            Ok(DataType::Boolean)
        }
        fn invoke_with_args(
            &self,
            args: ScalarFunctionArgs,
        ) -> datafusion::error::Result<ColumnarValue> {
            let arr = args.args[0].clone().into_array(args.number_rows)?;
            let ints = arr.as_primitive::<Int32Type>();
            let out: BooleanArray = ints.iter().map(|v| v.map(|x| x % 2 == 0)).collect();
            Ok(ColumnarValue::Array(Arc::new(out)))
        }
    }
    let udf = ScalarUDF::from(IsEvenUdf {
        signature: Signature::exact(vec![DataType::Int32], Volatility::Immutable),
    });
    let read_exec = Arc::new(
        FilteredReadExec::try_new(
            ds.clone(),
            FilteredReadOptions::new(ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let schema = read_exec.schema();
    let df_schema: datafusion::common::DFSchema = schema.as_ref().clone().try_into().unwrap();
    let opaque_even = ctx
        .create_physical_expr(udf.call(vec![logical_col("k")]), &df_schema)
        .unwrap();
    let k_eq_1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("k", 0)),
        Operator::Eq,
        lit(ScalarValue::Int32(Some(1))),
    ));
    let not_or: Arc<dyn PhysicalExpr> =
        Arc::new(datafusion_physical_expr::expressions::NotExpr::new(
            Arc::new(BinaryExpr::new(opaque_even, Operator::Or, k_eq_1)),
        ));
    let dyn_not = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        not_or,
    ));
    dyn_not.mark_complete();
    let pushed_not = read_exec
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_not,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let not_batches = collect(pushed_not, ctx.task_ctx()).await.unwrap();
    let expected_odd_gt_1: Vec<i32> = (0..30).filter(|x| x % 2 != 0 && *x != 1).collect();
    assert_eq!(
        sorted_i32_col(&not_batches, 0),
        expected_odd_gt_1,
        "NOT(opaque OR k = 1) must not short-circuit to AlwaysFalse"
    );

    // (b) CastExpr with `CastOptions { safe: true, .. }` over malformed string must be declined
    let dir_cast = TempStrDir::default();
    let cast_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("s", DataType::Utf8, false),
    ]));
    let cast_batch = RecordBatch::try_new(
        cast_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["not_a_number", "42"])),
        ],
    )
    .unwrap();
    let cast_ds = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(cast_batch)].into_iter(), cast_schema),
            dir_cast.as_str(),
            None,
        )
        .await
        .unwrap(),
    );
    let cast_read = Arc::new(
        FilteredReadExec::try_new(
            cast_ds.clone(),
            FilteredReadOptions::new(cast_ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let safe_cast_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CastExpr::new(
            Arc::new(Column::new("s", 1)),
            DataType::Int32,
            Some(arrow_cast::CastOptions {
                safe: true,
                ..Default::default()
            }),
        )),
        Operator::Eq,
        lit(ScalarValue::Int32(Some(42))),
    ));
    let safe_cast_prop = cast_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: safe_cast_expr.clone(),
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap();
    assert!(
        matches!(safe_cast_prop.filters.as_slice(), [PushedDown::No]),
        "CastExpr with safe: true must return PushedDown::No"
    );
    let filter_over_cast: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::filter::FilterExec::try_new(safe_cast_expr, cast_read).unwrap(),
    );
    let opt_cast = FilterPushdown::new()
        .optimize(filter_over_cast, &ConfigOptions::default())
        .unwrap();
    let cast_batches = collect(opt_cast, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&cast_batches, 0),
        vec![2],
        "Safe cast over malformed string must stay on parent FilterExec and succeed"
    );

    // (c) Float32 `-NaN` with ZoneMap index: both dynamic and static `f < 1.0` preserve `-NaN`
    let dir_nan = TempStrDir::default();
    let nan_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("f", DataType::Float32, false),
    ]));
    let neg_nan = f32::from_bits(0xFFC0_0000);
    assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());
    let f0 = RecordBatch::try_new(
        nan_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Float32Array::from(vec![neg_nan])),
        ],
    )
    .unwrap();
    let f1 = RecordBatch::try_new(
        nan_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(Float32Array::from(vec![10.0_f32])),
        ],
    )
    .unwrap();
    let mut nan_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(f0)].into_iter(), nan_schema.clone()),
        dir_nan.as_str(),
        None,
    )
    .await
    .unwrap();
    nan_ds
        .append(
            RecordBatchIterator::new(vec![Ok(f1)].into_iter(), nan_schema),
            None,
        )
        .await
        .unwrap();
    nan_ds
        .create_index(
            &["f"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
    let nan_ds = Arc::new(nan_ds);
    // Use `f <= 1.0` (non-strict bound, as emitted by HashJoinExec, so it bypasses the
    // AggregateExec pure-strict `<`/`>` soundness guard and directly exercises float pruning).
    // Lance's `signed_zero` rewrite transforms `f <= 1.0` into `f <= 1.0 AND f >= -inf`.
    let f_le_1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("f", 1)),
        Operator::LtEq,
        lit(ScalarValue::Float32(Some(1.0))),
    ));

    // Dynamic `f <= 1.0`
    let nan_read_dyn = Arc::new(
        FilteredReadExec::try_new(
            nan_ds.clone(),
            FilteredReadOptions::new(nan_ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let dyn_nan = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("f", 1)) as Arc<dyn PhysicalExpr>],
        f_le_1.clone(),
    ));
    dyn_nan.mark_complete();
    let pushed_nan = nan_read_dyn
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_nan,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let dyn_nan_out = collect(pushed_nan, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&dyn_nan_out, 0),
        vec![1],
        "Dynamic float comparison must not drop -NaN fragment via signed_zero ZoneMap rewrite"
    );

    // Static `f <= 1.0` via FilterExec + FilterPushdown
    let nan_read_static: Arc<dyn ExecutionPlan> = Arc::new(
        FilteredReadExec::try_new(
            nan_ds.clone(),
            FilteredReadOptions::new(nan_ds.full_projection()),
            None,
        )
        .unwrap(),
    );
    let nan_filter: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::filter::FilterExec::try_new(f_le_1, nan_read_static).unwrap(),
    );
    let opt_nan_static = FilterPushdown::new()
        .optimize(nan_filter, &ConfigOptions::default())
        .unwrap();
    let static_nan_out = collect(opt_nan_static, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&static_nan_out, 0),
        vec![1],
        "Static float comparison must preserve DataFusion -NaN physical comparison semantics"
    );

    // (d) Step 2A R2 #2: Existing session-planned float predicate `f <= 1.0` composed with a
    // newly pushed static integer predicate `id >= 1` must NOT send the existing float predicate
    // through Lance's `signed_zero` ZoneMap pruning rewrite (`f >= -inf`), preserving `-NaN`.
    let existing_float_opts = FilteredReadOptions::new(nan_ds.full_projection())
        .with_filter(None, Some(logical_col("f").lt_eq(logical_lit(1.0_f32))))
        .unwrap()
        .with_physical_filters(&ctx.state())
        .unwrap();
    let composed_read: Arc<dyn ExecutionPlan> =
        Arc::new(FilteredReadExec::try_new(nan_ds.clone(), existing_float_opts, None).unwrap());
    let id_ge_1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("id", 0)),
        Operator::GtEq,
        lit(ScalarValue::Int32(Some(1))),
    ));
    let composed_filter: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::filter::FilterExec::try_new(id_ge_1, composed_read).unwrap(),
    );
    let composed_opt = FilterPushdown::new()
        .optimize(composed_filter, &ConfigOptions::default())
        .unwrap();
    let composed_out = collect(composed_opt, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&composed_out, 0),
        vec![1],
        "Pushing integer predicate onto read with existing float filter must preserve -NaN fragment"
    );
}

/// Test 13 (Step 2A #5 & Excellence):
/// (a) Explicit `with_fragments` containing a non-manifest fragment descriptor is conservatively
///     retained under both dynamic and static pruning (no silent row loss).
/// (b) Broad index child + newly pushed selective static ZoneMap filter prunes out-of-range
///     fragments before opening their data/DV files.
#[tokio::test]
async fn test_non_manifest_explicit_fragments_and_static_pruning_with_index_child() {
    let dir = TempStrDir::default();
    let _ds = write_multi_fragment_fact(dir.as_str(), 4, 50, true).await;
    let ctx = make_session(1);

    // (a) Retain fragment 0 from v1, then delete all rows of fragment 0 so fragment 0 is removed
    // from the manifest while its data file remains on disk; pass that non-manifest descriptor
    // via `with_fragments`.
    let old_ds = Dataset::open(dir.as_str()).await.unwrap();
    let old_frag0 = old_ds.fragments()[0].clone();
    let mut latest_ds = Dataset::open(dir.as_str()).await.unwrap();
    latest_ds.delete("k < 50").await.unwrap();
    let latest_ds = Arc::new(latest_ds);
    assert!(
        !latest_ds
            .table_view()
            .current_fragment_bitmap()
            .contains(old_frag0.id as u32),
        "fragment 0 must be removed from current manifest after deleting all its rows"
    );

    // Dynamic pruning with scalar index disabled on explicit non-manifest fragment 0 + manifest fragment 1
    let explicit_frags = vec![old_frag0.clone(), latest_ds.fragments()[0].clone()];
    let mut opts_dyn = FilteredReadOptions::new(latest_ds.full_projection())
        .with_fragments(Arc::new(explicit_frags.clone()));
    opts_dyn.use_scalar_index = false;
    let read_dyn = Arc::new(FilteredReadExec::try_new(latest_ds.clone(), opts_dyn, None).unwrap());
    let pred_k_5: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("k", 0)),
        Operator::Eq,
        lit(ScalarValue::Int32(Some(5))),
    ));
    let dyn_k_5 = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        pred_k_5.clone(),
    ));
    dyn_k_5.mark_complete();
    let pushed_dyn = read_dyn
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_k_5,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let out_dyn = collect(pushed_dyn, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&out_dyn, 0),
        vec![5],
        "non-manifest explicit fragment must be conservatively retained under dynamic pruning"
    );

    // Static pruning on the same non-manifest explicit fragment
    let mut opts_static = FilteredReadOptions::new(latest_ds.full_projection())
        .with_fragments(Arc::new(explicit_frags));
    opts_static.use_scalar_index = false;
    let read_static =
        Arc::new(FilteredReadExec::try_new(latest_ds.clone(), opts_static, None).unwrap());
    let pushed_static = read_static
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: pred_k_5,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let out_static = collect(pushed_static, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&out_static, 0),
        vec![5],
        "non-manifest explicit fragment must be conservatively retained under static pruning"
    );

    // (a2) Step 2A R2 #1: Matching fragment ID (`id == 0`) whose explicit descriptor differs from
    // the current manifest (retained pre-deletion fragment 0 containing `k=0..49`, while current
    // manifest deleted `k < 10` and rebuilt ZoneMap excluding `k=5`) MUST be conservatively
    // retained under BOTH dynamic and static pruning with scalar indexing ENABLED.
    let dir_partial = TempStrDir::default();
    let _ds_partial = write_multi_fragment_fact(dir_partial.as_str(), 3, 50, false).await;
    let old_partial_ds = Dataset::open(dir_partial.as_str()).await.unwrap();
    let old_partial_frag0 = old_partial_ds.fragments()[0].clone();
    let mut updated_partial_ds = Dataset::open(dir_partial.as_str()).await.unwrap();
    updated_partial_ds.delete("k < 10").await.unwrap();
    updated_partial_ds
        .create_index(
            &["k"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
    let updated_partial_ds = Arc::new(updated_partial_ds);
    assert_eq!(
        updated_partial_ds.fragments()[0].id,
        old_partial_frag0.id,
        "manifest still contains fragment ID 0 after partial deletion"
    );
    assert_ne!(
        updated_partial_ds.fragments()[0],
        old_partial_frag0,
        "current manifest fragment 0 descriptor differs from retained pre-deletion descriptor"
    );
    let mismatched_frags = vec![old_partial_frag0, updated_partial_ds.fragments()[1].clone()];
    let pred_k_5_idx: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("k", 0)),
        Operator::Eq,
        lit(ScalarValue::Int32(Some(5))),
    ));
    let dyn_k_5_idx = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>],
        pred_k_5_idx.clone(),
    ));
    dyn_k_5_idx.mark_complete();
    let read_mismatched_dyn = Arc::new(
        FilteredReadExec::try_new(
            updated_partial_ds.clone(),
            FilteredReadOptions::new(updated_partial_ds.full_projection())
                .with_fragments(Arc::new(mismatched_frags.clone())),
            None,
        )
        .unwrap(),
    );
    let pushed_mismatched_dyn = read_mismatched_dyn
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: dyn_k_5_idx,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let out_mismatched_dyn = collect(pushed_mismatched_dyn, ctx.task_ctx())
        .await
        .unwrap();
    assert_eq!(
        sorted_i32_col(&out_mismatched_dyn, 0),
        vec![5],
        "same-ID stale explicit fragment must not be pruned by current ZoneMap under dynamic pruning"
    );

    let read_mismatched_static = Arc::new(
        FilteredReadExec::try_new(
            updated_partial_ds.clone(),
            FilteredReadOptions::new(updated_partial_ds.full_projection())
                .with_fragments(Arc::new(mismatched_frags)),
            None,
        )
        .unwrap(),
    );
    let pushed_mismatched_static = read_mismatched_static
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: pred_k_5_idx,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let out_mismatched_static = collect(pushed_mismatched_static, ctx.task_ctx())
        .await
        .unwrap();
    assert_eq!(
        sorted_i32_col(&out_mismatched_static, 0),
        vec![5],
        "same-ID stale explicit fragment must not be pruned by current ZoneMap under static pruning"
    );

    // (b) Broad index child covering fragments 0..4 (`category >= 0` on BTree index) + real partial
    // deletion vectors on EVERY fragment + selective pushed static ZoneMap filter targeting
    // fragment 3 (`k >= 150 AND k < 200`) must prune fragments 0, 1, 2 with 0 data GETs and 0 DV GETs.
    let dir_idx = TempStrDir::default();
    let mut ds_idx = write_multi_fragment_fact(dir_idx.as_str(), 4, 50, true).await;
    ds_idx.delete("k % 10 = 0").await.unwrap();
    ds_idx
        .create_index(
            &["category"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let (idx_ds, io_probe) = open_with_io_probe(dir_idx.as_str(), None).await;
    for frag in idx_ds.fragments().iter() {
        assert!(
            frag.deletion_file.is_some(),
            "fragment {} must have a real deletion vector file for non-vacuous DV zero-GET check",
            frag.id
        );
    }
    let idx_info = idx_ds.scalar_index_info().await.unwrap();
    let idx_planner = Planner::new(Arc::new(idx_ds.schema().into()));
    let broad_expr = idx_planner.parse_filter("category >= 0").unwrap();
    let broad_plan = create_filter_plan(
        idx_planner.optimize_expr(broad_expr).unwrap(),
        &idx_info,
        true,
    )
    .unwrap();
    let broad_idx_child: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        idx_ds.clone(),
        broad_plan.index_query.clone().unwrap(),
        IndexExprResultWireFormat::default(),
    ));
    let broad_read = Arc::new(
        FilteredReadExec::try_new(
            idx_ds.clone(),
            FilteredReadOptions::new(idx_ds.full_projection()).with_filter_plan(broad_plan),
            Some(broad_idx_child),
        )
        .unwrap(),
    );
    let selective_static: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("k", 0)),
            Operator::GtEq,
            lit(ScalarValue::Int32(Some(150))),
        )),
        Operator::And,
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("k", 0)),
            Operator::Lt,
            lit(ScalarValue::Int32(Some(200))),
        )),
    ));
    let pushed_idx_static = broad_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: selective_static,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    io_probe.lock().unwrap().clear();
    let out_idx_static = collect(pushed_idx_static, ctx.task_ctx()).await.unwrap();
    let expected_live: Vec<i32> = (150..200).filter(|k| k % 10 != 0).collect();
    assert_eq!(sorted_i32_col(&out_idx_static, 0), expected_live);
    let probe = io_probe.lock().unwrap();
    for frag_id in 0..3usize {
        assert_eq!(
            probe.data_file_gets_for_fragment(&idx_ds.fragments()[frag_id]),
            0,
            "fragment {frag_id} must have 0 data GETs when pruned by selective static filter alongside broad index child"
        );
        assert_eq!(
            probe.dv_gets_for_fragment(&idx_ds.fragments()[frag_id]),
            0,
            "fragment {frag_id} must have 0 DV GETs when pruned by selective static filter alongside broad index child"
        );
    }
    assert!(
        probe.dv_gets_for_fragment(&idx_ds.fragments()[3]) > 0,
        "matching fragment 3 must actually read its DV file (proving DV probe is active)"
    );
}

/// Test 14: Directly replacing or clearing public `FilteredReadOptions::{full_filter,
/// refine_filter}` fields after static filter pushdown must invalidate stale static
/// fragment-pruning metadata so rows are never silently discarded.
#[tokio::test]
async fn test_direct_filter_field_mutation_invalidates_pushed_static_prune() {
    let dir = TempStrDir::default();
    let ds = write_multi_fragment_fact(dir.as_str(), 2, 50, true).await;
    let dataset = Arc::new(ds);
    let ctx = SessionContext::new();

    // Fragment 0 has k=0..49, fragment 1 has k=50..99 with ZoneMap on k.
    let base_read = Arc::new(
        FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection()),
            None,
        )
        .unwrap(),
    );

    // 1. Push static `k >= 50`.
    let k_ge_50: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("k", 0)),
        Operator::GtEq,
        lit(ScalarValue::Int32(Some(50))),
    ));
    let pushed_plan = base_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: k_ge_50,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let pushed_read = pushed_plan.downcast_ref::<FilteredReadExec>().unwrap();
    assert!(
        pushed_read
            .options()
            .active_pushed_static_filter_expr()
            .is_some()
    );

    // 2. Direct replacement of `full_filter` with `k < 50`: stale `k >= 50` MUST NOT prune frag 0.
    let mut replaced_opts = pushed_read.options().clone();
    replaced_opts.full_filter = Some(logical_col("k").lt(logical_lit(50i32)));
    assert!(
        replaced_opts.active_pushed_static_filter_expr().is_none(),
        "direct full_filter replacement must invalidate bound pushed static pruning state"
    );
    let replaced_read =
        Arc::new(FilteredReadExec::try_new(dataset.clone(), replaced_opts, None).unwrap());
    let replaced_batches = collect(replaced_read.clone(), ctx.task_ctx())
        .await
        .unwrap();
    assert_eq!(
        sorted_i32_col(&replaced_batches, 0),
        (0..50).collect::<Vec<_>>(),
        "direct replacement of full_filter to k < 50 must return all 50 rows from fragment 0"
    );

    // 3. Direct clearing of `full_filter` to `None`: stale `k >= 50` MUST NOT prune frag 0.
    let mut cleared_opts = pushed_read.options().clone();
    cleared_opts.full_filter = None;
    assert!(
        cleared_opts.active_pushed_static_filter_expr().is_none(),
        "direct full_filter clearing must invalidate bound pushed static pruning state"
    );
    let cleared_read =
        Arc::new(FilteredReadExec::try_new(dataset.clone(), cleared_opts, None).unwrap());
    let cleared_batches = collect(cleared_read, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&cleared_batches, 0),
        (0..100).collect::<Vec<_>>(),
        "direct clearing of full_filter must return all 100 rows across both fragments"
    );

    // 4. Subsequent static pushdown after direct replacement must drop stale `k >= 50`
    // and bind only the newly pushed `k >= 10`.
    let k_ge_10: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("k", 0)),
        Operator::GtEq,
        lit(ScalarValue::Int32(Some(10))),
    ));
    let repushed_plan = replaced_read
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter: k_ge_10,
                    child_results: vec![],
                }],
                self_filters: vec![],
            },
            &ConfigOptions::default(),
        )
        .unwrap()
        .updated_node
        .unwrap();
    let repushed_batches = collect(repushed_plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        sorted_i32_col(&repushed_batches, 0),
        (10..50).collect::<Vec<_>>(),
        "re-pushing static filter after direct replacement must drop stale k >= 50 and return 10..49"
    );

    // 5. Direct mutation of `refine_filter` also invalidates bound static pruning state.
    let mut refine_mutated_opts = pushed_read.options().clone();
    refine_mutated_opts.refine_filter = Some(logical_col("k").lt(logical_lit(50i32)));
    assert!(
        refine_mutated_opts
            .active_pushed_static_filter_expr()
            .is_none(),
        "direct refine_filter mutation must invalidate bound pushed static pruning state"
    );
}

/// Regression test for Step 2B W2 cold index-read amplification:
/// Under a 0-byte index/metadata cache (`Session::new(0, 0, ...)`), a compound dynamic
/// filter (`k >= 100 AND k <= 149 AND k IN (100, 105, 110)`) and a child `ScalarIndexExec`
/// on the same ZoneMap segment MUST open `zonemap.lance` at most once per scan execution
/// (matching the baseline 1 ZoneMap GET instead of 2 or 3), while still populating the
/// original `ScalarIndexExec`'s execution metrics.
#[tokio::test]
async fn test_cold_pushdown_reuses_opened_zonemap_across_pruning_and_scalar_index_exec() {
    use datafusion::physical_expr::expressions::in_list;
    use datafusion::physical_plan::coop::CooperativeExec;
    use lance_datafusion::utils::SCALAR_INDEX_SEARCH_TIME_METRIC;

    let tmp_dir = TempStrDir::default();
    let uri = tmp_dir.as_str();
    let _ds = write_multi_fragment_fact(uri, 4, 50, true).await;
    let fact_schema = ArrowSchema::new(vec![
        ArrowField::new("k", DataType::Int32, false),
        ArrowField::new("category", DataType::Int32, false),
        ArrowField::new("payload", DataType::Utf8, false),
    ]);

    let ctx = SessionContext::new();
    let make_compound_dynamic = || -> Arc<dyn PhysicalExpr> {
        let col_k: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
        let bounds: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                col_k.clone(),
                Operator::GtEq,
                lit(ScalarValue::Int32(Some(100))),
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(
                col_k.clone(),
                Operator::LtEq,
                lit(ScalarValue::Int32(Some(149))),
            )),
        ));
        let in_list_expr: Arc<dyn PhysicalExpr> = in_list(
            col_k.clone(),
            vec![
                lit(ScalarValue::Int32(Some(100))),
                lit(ScalarValue::Int32(Some(105))),
                lit(ScalarValue::Int32(Some(110))),
            ],
            &false,
            &fact_schema,
        )
        .unwrap();
        let compound: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(bounds, Operator::And, in_list_expr));
        let dyn_filter = Arc::new(DynamicFilterPhysicalExpr::new(vec![col_k], lit(true)));
        dyn_filter.update(compound).unwrap();
        dyn_filter.mark_complete();
        dyn_filter
    };

    // (a) Compound dynamic filter without ScalarIndexExec (W1a cold shape):
    // Between + IsIn on `k` must read `zonemap.lance` ONCE, not twice.
    {
        let (dataset, io_probe) = open_with_io_probe(uri, None).await;
        let read_exec = Arc::new(
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::new(dataset.full_projection()),
                None,
            )
            .unwrap(),
        );
        let pushed_plan = read_exec
            .handle_child_pushdown_result(
                FilterPushdownPhase::Post,
                ChildPushdownResult {
                    parent_filters: vec![ChildFilterPushdownResult {
                        filter: make_compound_dynamic(),
                        child_results: vec![],
                    }],
                    self_filters: vec![],
                },
                &ConfigOptions::default(),
            )
            .unwrap()
            .updated_node
            .unwrap();
        io_probe.lock().unwrap().clear();
        let batches = collect(pushed_plan, ctx.task_ctx()).await.unwrap();
        assert_eq!(sorted_i32_col(&batches, 0), vec![100, 105, 110]);
        let io = io_probe.lock().unwrap();
        assert_eq!(
            io.zonemap_file_gets(),
            1,
            "compound dynamic Between+IsIn pruning must read zonemap.lance once in cold mode"
        );
        assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[0]), 0);
        assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[1]), 0);
        assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[3]), 0);
    }

    // (b) Compound dynamic filter WITH child ScalarIndexExec on the same `k` ZoneMap
    // (W2-SQL / W2-ArmD cold shape): DynamicFragmentPruner + ScalarIndexExec must share
    // the opened ZoneMap handle -> 1 total `zonemap.lance` GET (matching baseline), and
    // preserve metrics on the original ScalarIndexExec.
    for wrap_in_coop in [false, true] {
        let (dataset, io_probe) = open_with_io_probe(uri, None).await;
        let index_info = dataset.scalar_index_info().await.unwrap();
        let planner = Planner::new(Arc::new(dataset.schema().into()));
        let static_expr = planner.parse_filter("k >= 100 AND k <= 149").unwrap();
        let static_plan = create_filter_plan(
            planner.optimize_expr(static_expr).unwrap(),
            &index_info,
            true,
        )
        .unwrap();
        let raw_scalar_idx = Arc::new(ScalarIndexExec::new(
            dataset.clone(),
            static_plan.index_query.clone().unwrap(),
            IndexExprResultWireFormat::default(),
        ));
        let index_input: Arc<dyn ExecutionPlan> = if wrap_in_coop {
            Arc::new(CooperativeExec::new(raw_scalar_idx.clone()))
        } else {
            raw_scalar_idx.clone()
        };
        let read_exec = Arc::new(
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::new(dataset.full_projection()).with_filter_plan(static_plan),
                Some(index_input),
            )
            .unwrap(),
        );
        let pushed_plan = read_exec
            .handle_child_pushdown_result(
                FilterPushdownPhase::Post,
                ChildPushdownResult {
                    parent_filters: vec![ChildFilterPushdownResult {
                        filter: make_compound_dynamic(),
                        child_results: vec![],
                    }],
                    self_filters: vec![],
                },
                &ConfigOptions::default(),
            )
            .unwrap()
            .updated_node
            .unwrap();
        io_probe.lock().unwrap().clear();
        let batches = collect(pushed_plan, ctx.task_ctx()).await.unwrap();
        assert_eq!(sorted_i32_col(&batches, 0), vec![100, 105, 110]);
        {
            let io = io_probe.lock().unwrap();
            assert_eq!(
                io.zonemap_file_gets(),
                1,
                "wrap_in_coop={wrap_in_coop}: combined DynamicFragmentPruner + ScalarIndexExec \
                 must open zonemap.lance only once in cold mode"
            );
            assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[0]), 0);
            assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[1]), 0);
            assert_eq!(io.data_file_gets_for_fragment(&dataset.fragments()[3]), 0);
        }
        let metrics = raw_scalar_idx.metrics().expect("ScalarIndexExec metrics");
        assert!(
            metrics
                .iter()
                .any(|m| m.value().name() == SCALAR_INDEX_SEARCH_TIME_METRIC),
            "wrap_in_coop={wrap_in_coop}: original ScalarIndexExec metrics must remain populated"
        );
    }
}

/// Regression test for Step 2A R5 memory safety:
/// 1. Ordinary `Dataset::candidate_fragment_ids` preserves streaming release (does not
///    retain opened segments across compound leaves in cold mode).
/// 2. Cold multi-segment pruning with `OpenedScalarIndexCache` strictly enforces its
///    decoded-byte cap (`peak_retained_bytes <= max_bytes`), skipping oversized entries
///    and evicting older segments while returning exact candidate fragments.
/// 3. Child `ScalarIndexExec` lookup is strictly read-only on `OpenedScalarIndexCache`
///    and never retains unrelated scalar indices (e.g. BTree on another column) during
///    watched scans.
#[tokio::test]
async fn test_cold_multisegment_pruning_bounds_retained_memory_and_excludes_unrelated_indices() {
    use crate::dataset::scanner::ExprFilter;
    use crate::index::scalar_logical::OpenedScalarIndexCache;
    use crate::io::exec::scalar_index::attach_shared_opened_indices;
    use std::collections::HashSet;

    let tmp_dir = TempStrDir::default();
    let uri = tmp_dir.as_str();
    let mut ds = write_multi_fragment_fact(uri, 4, 50, false).await;

    // Build 4 separate per-fragment ZoneMap segments on `k` (1 row per zone so each
    // segment has non-trivial decoded SoA buffer footprint) and an unrelated BTree
    // index on `category`.
    let zm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 1}));
    let mut segments = Vec::new();
    for frag_id in 0u32..4u32 {
        segments.push(
            ds.create_index_builder(&["k"], IndexType::Scalar, &zm_params)
                .name("k_zonemap".to_string())
                .fragments(vec![frag_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("k_zonemap", "k", segments)
        .await
        .unwrap();
    ds.create_index(
        &["category"],
        IndexType::BTree,
        Some("category_btree".to_string()),
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();

    let (dataset, io_probe) = open_with_io_probe(uri, None).await;
    let expected: RoaringBitmap = [2u32].into_iter().collect();

    // (1) Ordinary `candidate_fragment_ids` preserves streaming release: compound
    // Between + IsIn re-opens segments per leaf rather than pinning them in memory.
    let ordinary_gets = {
        io_probe.lock().unwrap().clear();
        let candidates = dataset
            .candidate_fragment_ids(ExprFilter::Sql(
                "k >= 100 AND k <= 149 AND k IN (100, 105, 110)".to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(candidates, expected);
        io_probe.lock().unwrap().zonemap_file_gets()
    };

    let planner = Planner::new(Arc::new(dataset.schema().into()));
    let compound_expr = planner
        .parse_filter("k >= 100 AND k <= 149 AND k IN (100, 105, 110)")
        .unwrap();

    // Measure single-segment decoded footprint and cached GET count using a generous cache.
    let full_cache = OpenedScalarIndexCache::default();
    let mut full_pruning_cache = None;
    io_probe.lock().unwrap().clear();
    let full_candidates = dataset
        .candidate_fragment_ids_for_expr_cached(
            &compound_expr,
            true,
            &HashSet::new(),
            &mut full_pruning_cache,
            Some(&full_cache),
        )
        .await
        .unwrap();
    let cached_gets = io_probe.lock().unwrap().zonemap_file_gets();
    assert_eq!(full_candidates, expected);
    assert_eq!(full_cache.len(), 4);
    assert!(
        ordinary_gets >= cached_gets * 2 && cached_gets > 0,
        "ordinary candidate_fragment_ids ({ordinary_gets} GETs) must preserve streaming release \
         relative to execution-cached pruning ({cached_gets} GETs)"
    );
    let total_4_seg_bytes = full_cache.retained_bytes();
    assert!(total_4_seg_bytes > 0);
    let one_seg_bytes = total_4_seg_bytes / 4;
    assert!(one_seg_bytes > 1);

    // (2a) Oversized entry skip: budget smaller than a single segment retains 0 bytes.
    let tiny_cache = OpenedScalarIndexCache::with_max_bytes(one_seg_bytes - 1);
    let mut tiny_pruning_cache = None;
    let tiny_candidates = dataset
        .candidate_fragment_ids_for_expr_cached(
            &compound_expr,
            true,
            &HashSet::new(),
            &mut tiny_pruning_cache,
            Some(&tiny_cache),
        )
        .await
        .unwrap();
    assert_eq!(tiny_candidates, expected);
    assert_eq!(tiny_cache.peak_retained_bytes(), 0);
    assert_eq!(tiny_cache.retained_bytes(), 0);
    assert!(tiny_cache.is_empty());
    assert_eq!(tiny_cache.len(), 0);

    // (2b) Tight multi-segment byte cap (room for at most 2 of the 4 segments):
    // peak retained memory never exceeds max_bytes and older segments are evicted.
    let two_seg_cap = one_seg_bytes * 2 + (one_seg_bytes / 2);
    let bounded_cache = OpenedScalarIndexCache::with_max_bytes(two_seg_cap);
    let mut bounded_pruning_cache = None;
    let bounded_candidates = dataset
        .candidate_fragment_ids_for_expr_cached(
            &compound_expr,
            true,
            &HashSet::new(),
            &mut bounded_pruning_cache,
            Some(&bounded_cache),
        )
        .await
        .unwrap();
    assert_eq!(bounded_candidates, expected);
    assert!(
        bounded_cache.peak_retained_bytes() > 0
            && bounded_cache.peak_retained_bytes() <= bounded_cache.max_bytes(),
        "peak retained bytes ({}) must stay strictly within max_bytes ({})",
        bounded_cache.peak_retained_bytes(),
        bounded_cache.max_bytes()
    );
    assert!(
        bounded_cache.len() <= 2,
        "at most 2 segments should fit in two-segment cap, got {}",
        bounded_cache.len()
    );

    // (3) Child ScalarIndexExec on unrelated BTree index (`category = 0`) performs
    // read-only lookup and never retains the BTree index in the shared cache.
    let index_info = dataset.scalar_index_info().await.unwrap();
    let cat_expr = planner.parse_filter("category = 0").unwrap();
    let cat_plan =
        create_filter_plan(planner.optimize_expr(cat_expr).unwrap(), &index_info, true).unwrap();
    let cat_scalar_exec: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        dataset.clone(),
        cat_plan.index_query.unwrap(),
        IndexExprResultWireFormat::default(),
    ));
    let watched_cache = OpenedScalarIndexCache::default();
    let attached =
        attach_shared_opened_indices(&cat_scalar_exec, &dataset, &watched_cache).unwrap();
    let ctx = SessionContext::new();
    let _batches = collect(attached, ctx.task_ctx()).await.unwrap();
    assert!(
        watched_cache.is_empty(),
        "ScalarIndexExec must never retain unrelated child scalar indices in OpenedScalarIndexCache"
    );
    assert_eq!(watched_cache.peak_retained_bytes(), 0);

    // (4) Zero-cache multi-segment deferred compaction (v0 FRI):
    // Build a 4-fragment dataset with 2 multi-fragment ZoneMap segments (`[0, 1]` and
    // `[2, 3]`), compact each segment's fragments with `defer_index_remap: true`, and
    // verify remapped segments conservatively retain all compacted fragments while
    // NEVER being admitted into `OpenedScalarIndexCache` (avoiding pinning multiple
    // decoded FRI histories outside `DeepSizeOf` accounting).
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    let tmp_compacted = TempStrDir::default();
    let compacted_uri = tmp_compacted.as_str();
    let mut ds_compacted = write_multi_fragment_fact(compacted_uri, 4, 50, false).await;
    let mut compacted_segments = Vec::new();
    for group in [&[0u32, 1u32][..], &[2u32, 3u32][..]] {
        compacted_segments.push(
            ds_compacted
                .create_index_builder(&["k"], IndexType::Scalar, &zm_params)
                .name("k_zonemap".to_string())
                .fragments(group.to_vec())
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds_compacted
        .commit_existing_index_segments("k_zonemap", "k", compacted_segments)
        .await
        .unwrap();
    compact_files(
        &mut ds_compacted,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let expected_compacted: RoaringBitmap = ds_compacted
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    assert_eq!(expected_compacted.len(), 2);
    assert!(!expected_compacted.contains(0));

    let (cold_compacted, _) = open_with_io_probe(compacted_uri, None).await;
    assert!(
        cold_compacted
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(|idx| idx.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME),
        "deferred compaction must create a fragment reuse index"
    );
    let remapped_cache = OpenedScalarIndexCache::default();
    let mut remapped_pruning_cache = None;
    let compacted_candidates = cold_compacted
        .candidate_fragment_ids_for_expr_cached(
            &compound_expr,
            true,
            &HashSet::new(),
            &mut remapped_pruning_cache,
            Some(&remapped_cache),
        )
        .await
        .unwrap();
    assert_eq!(
        compacted_candidates, expected_compacted,
        "deferred-compaction remapped ZoneMap segments must return conservative candidates"
    );
    assert!(
        remapped_cache.is_empty(),
        "remapped segments under FRI must never be retained in OpenedScalarIndexCache"
    );
    assert_eq!(remapped_cache.peak_retained_bytes(), 0);
}
