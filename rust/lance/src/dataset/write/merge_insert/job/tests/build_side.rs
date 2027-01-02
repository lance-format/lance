// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The merge's memory budget and how it picks the hash join's build side.

use super::*;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
use arrow_array::{UInt64Array, record_batch, types::UInt64Type};
use datafusion::execution::memory_pool::MemoryConsumer;
use lance_datagen::ByteCount;

const MIB: u64 = 1024 * 1024;

fn find_hash_join(plan: &dyn ExecutionPlan) -> Option<&HashJoinExec> {
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return Some(join);
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_hash_join(child.as_ref()))
}

/// Whether the target scan feeds the join's collected (left) input.
fn builds_on_target(plan: &dyn ExecutionPlan) -> bool {
    let join = find_hash_join(plan).expect("the merge must plan a hash join");
    let build = format!(
        "{}",
        datafusion::physical_plan::displayable(join.left().as_ref()).indent(true)
    );
    build.contains("LanceRead")
}

fn update_job(dataset: Arc<Dataset>) -> MergeInsertJob {
    MergeInsertBuilder::try_new(dataset, vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .try_build()
        .unwrap()
}

fn stream_provider(batch: RecordBatch) -> Arc<dyn TableProvider> {
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    one_shot_provider(reader_to_stream(Box::new(reader))).unwrap()
}

#[test]
fn test_choose_build_side() {
    const SOURCE: BuildPlan = BuildPlan::Source {
        fallback_to_target: false,
    };
    const SOURCE_WITH_FALLBACK: BuildPlan = BuildPlan::Source {
        fallback_to_target: true,
    };
    const PINNED_TARGET: BuildPlan = BuildPlan::Target { pinned: true };
    const REORDERABLE_TARGET: BuildPlan = BuildPlan::Target { pinned: false };
    let budget = 100;
    // Both sizes known: the smaller side, final; the source on a tie. A target
    // chosen by comparing sizes is pinned.
    assert_eq!(choose_build_side(Some(50), Some(50), budget, true), SOURCE);
    assert_eq!(choose_build_side(Some(500), Some(10), budget, true), SOURCE);
    assert_eq!(
        choose_build_side(Some(10), Some(500), budget, true),
        PINNED_TARGET
    );
    // Only the target known: it builds, pinned, when it fits. Otherwise a
    // stable source builds and may fall back to the target; any other source
    // cannot be read again with the same rows, so the target builds, and
    // DataFusion may still swap the inputs.
    assert_eq!(
        choose_build_side(Some(100), None, budget, true),
        PINNED_TARGET
    );
    assert_eq!(
        choose_build_side(Some(101), None, budget, true),
        SOURCE_WITH_FALLBACK
    );
    assert_eq!(
        choose_build_side(Some(101), None, budget, false),
        REORDERABLE_TARGET
    );
    // An unknown target: a known source that fits builds, final, even one-shot.
    assert_eq!(choose_build_side(None, Some(10), budget, true), SOURCE);
    assert_eq!(choose_build_side(None, Some(100), budget, false), SOURCE);
    // ... a stable source that does not fit, or is unknown, builds and may fall back.
    assert_eq!(
        choose_build_side(None, Some(101), budget, true),
        SOURCE_WITH_FALLBACK
    );
    assert_eq!(
        choose_build_side(None, None, budget, true),
        SOURCE_WITH_FALLBACK
    );
    // ... and any other source cannot be replayed for that fallback.
    assert_eq!(
        choose_build_side(None, None, budget, false),
        REORDERABLE_TARGET
    );
    assert_eq!(
        choose_build_side(None, Some(101), budget, false),
        REORDERABLE_TARGET
    );
}

#[test]
fn test_fixed_width_bytes() {
    let list = |item: DataType, len| {
        DataType::FixedSizeList(Arc::new(Field::new("item", item, true)), len)
    };
    assert_eq!(fixed_width_bytes(&DataType::UInt32), Some(4));
    assert_eq!(fixed_width_bytes(&DataType::Boolean), Some(1));
    assert_eq!(fixed_width_bytes(&DataType::FixedSizeBinary(16)), Some(16));
    assert_eq!(
        fixed_width_bytes(&list(DataType::Float32, 1024)),
        Some(4096)
    );
    assert_eq!(
        fixed_width_bytes(&DataType::Struct(
            vec![
                Field::new("a", DataType::Int64, true),
                Field::new("b", DataType::Int16, true),
            ]
            .into()
        )),
        Some(10)
    );
    assert_eq!(fixed_width_bytes(&DataType::Utf8), None);
    assert_eq!(fixed_width_bytes(&list(DataType::Binary, 2)), None);
    assert_eq!(
        fixed_width_bytes(&DataType::Struct(
            vec![
                Field::new("a", DataType::Int64, true),
                Field::new("b", DataType::LargeUtf8, true),
            ]
            .into()
        )),
        None
    );
}

#[test]
fn test_hash_join_resource_exhaustion_detection() {
    let shared = Arc::new(DataFusionError::ResourcesExhausted(
        "Additional allocation failed for HashJoinInput".to_string(),
    ));
    let shared_error: Error = DataFusionError::Shared(shared.clone()).into();
    assert!(is_hash_join_resource_exhausted(&shared_error));
    drop(shared);
    let unique_error: Error =
        DataFusionError::Shared(Arc::new(DataFusionError::ResourcesExhausted(
            "Additional allocation failed for HashJoinInput".to_string(),
        )))
        .into();
    assert!(is_hash_join_resource_exhausted(&unique_error));

    let unrelated: Error = DataFusionError::ResourcesExhausted(
        "Additional allocation failed for ExternalSorterMerge with top memory consumers \
         (across reservations) as: HashJoinInput#33 consumed 64.0 MB"
            .to_string(),
    )
    .into();
    assert!(!is_hash_join_resource_exhausted(&unrelated));
}

#[rstest::rstest]
#[case::quarter_of_pool(1 << 30, 2 << 30, 256 << 20)]
#[case::floor(32 << 20, 2 << 30, 16 << 20)]
#[case::configured_ceiling(4 << 30, 64 << 20, 64 << 20)]
#[case::configured_below_floor(32 << 20, 8 << 20, 8 << 20)]
fn test_scan_io_bytes(#[case] pool: u64, #[case] configured: u64, #[case] expected: u64) {
    assert_eq!(scan_io_bytes(pool, configured), expected);
}

/// One merge's budget: the job's own pool and disk quota, no join reordering
/// on a source build, and the target scan sized from the on-disk row width.
#[tokio::test]
async fn test_merge_budget_shares_the_job_pool() {
    let wide = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col(
            "payload",
            array::rand_varbin(ByteCount::from(MIB), ByteCount::from(MIB)),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    // 1 MiB rows (plus a key): four fill a batch just over 4 MiB, never fewer than one.
    assert_eq!(
        target_scan_batch_rows(&wide, 4 * MIB + 128 * 1024)
            .await
            .unwrap(),
        Some(4)
    );
    assert_eq!(target_scan_batch_rows(&wide, 1024).await.unwrap(), Some(1));

    let job = update_job(Arc::new(wide));
    let pool_bytes = job.spill_execution_options.mem_pool_size();
    let budget = MergeBudget::new(
        &job,
        BuildPlan::Source {
            fallback_to_target: false,
        },
    )
    .await
    .unwrap();
    assert_eq!(budget.build_side, BuildSide::Source);
    assert_eq!(
        budget.scan.io_bytes,
        Some(scan_io_bytes(pool_bytes, *DEFAULT_IO_BUFFER_SIZE))
    );
    assert_eq!(budget.build_bytes, pool_bytes / 2);
    assert!(budget.scan.batch_rows.is_some());
    let config = budget.session_ctx.state().config().clone();
    assert!(!config.options().optimizer.join_reordering);
    assert!(!config.options().optimizer.repartition_joins);
    assert!(!config.options().optimizer.enable_round_robin_repartition);
    assert_eq!(config.batch_size(), SessionConfig::default().batch_size());

    // One pool and one disk manager for the whole merge.
    let job_runtime = job.spill_session_context.runtime_env();
    let runtime = budget.session_ctx.runtime_env();
    assert!(Arc::ptr_eq(&runtime.memory_pool, &job_runtime.memory_pool));
    assert!(Arc::ptr_eq(
        &runtime.disk_manager,
        &job_runtime.disk_manager
    ));
    let reservation =
        MemoryConsumer::new("test").register(budget.session_ctx.task_ctx().memory_pool());
    assert!(reservation.try_grow(pool_bytes as usize + 1).is_err());

    assert_eq!(
        merge_session_context(&job, Some(1), false)
            .state()
            .config()
            .target_partitions(),
        1
    );
    // Only a target build that is not pinned lets DataFusion swap the inputs.
    let target_build = MergeBudget::new(&job, BuildPlan::Target { pinned: false })
        .await
        .unwrap();
    assert_eq!(target_build.build_side, BuildSide::Target);
    let target_config = target_build.session_ctx.state().config().clone();
    let optimizer = &target_config.options().optimizer;
    assert!(optimizer.join_reordering);
    assert!(!optimizer.repartition_joins);
    assert!(!optimizer.enable_round_robin_repartition);
    let pinned = MergeBudget::new(&job, BuildPlan::Target { pinned: true })
        .await
        .unwrap();
    assert_eq!(pinned.build_side, BuildSide::Target);
    let pinned_config = pinned.session_ctx.state().config().clone();
    assert!(!pinned_config.options().optimizer.join_reordering);

    let narrow = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(64))
        .await
        .unwrap();
    assert_eq!(
        TargetScanBudget::new(&update_job(Arc::new(narrow)))
            .await
            .unwrap()
            .batch_rows,
        None
    );
}

/// How the fixed-width target test supplies its source.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SourceKind {
    /// A one-shot stream, replayable but of unknown size.
    Stream,
    /// Batches held in memory, of known size.
    InMemory,
    /// A native Lance dataset, rescannable but not held in memory.
    Dataset,
}

/// A target whose projected columns are all fixed-width has a known build
/// size. Against a source of unknown size, streamed or a Lance dataset, it
/// builds when it fits half the pool; against a smaller source held in memory
/// the source builds. Either choice is final, with no fallback.
#[rstest::rstest]
#[tokio::test]
async fn test_fixed_width_target_against_unknown_and_smaller_sources(
    #[values(SourceKind::Stream, SourceKind::InMemory, SourceKind::Dataset)] kind: SourceKind,
) {
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();
    let job = update_job(Arc::new(ds));
    let source = record_batch!(("key", UInt32, [1, 2]), ("value", UInt32, [7, 8])).unwrap();
    let (provider, source_mode) = match kind {
        SourceKind::Stream => (stream_provider(source), SourceProviderMode::RetryReplay),
        SourceKind::InMemory => (
            Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap())
                as Arc<dyn TableProvider>,
            SourceProviderMode::StableSnapshot,
        ),
        SourceKind::Dataset => {
            let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
            let dataset = Dataset::write(reader, "memory://", None).await.unwrap();
            (
                MergeInsertJob::dataset_source_provider(Arc::new(dataset)),
                SourceProviderMode::Rescannable,
            )
        }
    };
    let planned = job
        .plan_with_source(provider, source_mode, None, BuildSideChoice::Auto)
        .await
        .unwrap();
    let rendered = render(planned.plan.as_ref());
    let in_memory = kind == SourceKind::InMemory;
    assert_eq!(
        builds_on_target(planned.plan.as_ref()),
        !in_memory,
        "{rendered}"
    );
    assert_eq!(planned.budget.build_side == BuildSide::Source, in_memory);
    assert!(!planned.build_plan.falls_back_to_target());
    // The target build reads only the key.
    if kind == SourceKind::Dataset {
        assert!(
            rendered.contains("LanceRead: uri=data, projection=[key],"),
            "{rendered}"
        );
    }
}

/// A partial-schema row rewrite reads a variable-width target column, so the
/// target's build size is unknown: a replayable source builds and may fall
/// back to the target, and a one-shot source leaves the target building.
#[tokio::test]
async fn test_variable_width_target_builds_on_replayable_source() {
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::rand_utf8(ByteCount::from(32), false))
        .col("other", array::rand_utf8(ByteCount::from(32), false))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let source = record_batch!(("key", UInt32, [1, 2]), ("value", Utf8, ["a", "b"])).unwrap();

    let planned = update_job(ds.clone())
        .plan_with_source(
            stream_provider(source.clone()),
            SourceProviderMode::RetryReplay,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert!(!builds_on_target(planned.plan.as_ref()));
    assert!(planned.build_plan.falls_back_to_target());
    assert_plan_node_equals(
        planned.plan,
        "MergeInsert: on=[key], when_matched=UpdateAll, when_not_matched=DoNothing, when_not_matched_by_source=Keep
  ProjectionExec: expr=[key@0 as key, value@1 as value, __merge_source_sentinel@2 as __merge_source_sentinel, other@3 as other, _rowid@4 as _rowid, _rowaddr@5 as _rowaddr, CASE WHEN _rowaddr@5 IS NOT NULL THEN 1 ELSE 0 END as __action]
    HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(key@0, key@0)], projection=[key@0, value@1, __merge_source_sentinel@2, other@4, _rowid@5, _rowaddr@6]
      ProjectionExec: expr=[key@0 as key, value@1 as value, true as __merge_source_sentinel]
        StreamingTableExec: partition_sizes=1, projection=[key, value]
      CooperativeExec
        LanceRead: uri=data, projection=[key, other], num_fragments=2, range_before=None, range_after=None, row_id=true, row_addr=true, full_filter=--, refine_filter=--, dynamic_filter=[DynamicFilter [ empty ]]",
    )
    .await
    .unwrap();

    let planned = update_job(ds)
        .plan_with_source(
            stream_provider(source),
            SourceProviderMode::OneShot,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert!(builds_on_target(planned.plan.as_ref()));
    assert!(!planned.build_plan.falls_back_to_target());
}

/// A string key leaves the target size unknown and this small target skips
/// the source probe. Only a replayable stream can build first in this case.
#[rstest::rstest]
#[case::replay(true, JoinType::Left)]
#[case::one_shot(false, JoinType::Right)]
#[tokio::test]
async fn test_stream_analysis_uses_execution_replay(
    #[case] replay: bool,
    #[case] expected: JoinType,
) {
    let ds = lance_datagen::gen_batch()
        .col("key", array::cycle_utf8_literals(&["a", "b"]))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
        .await
        .unwrap();
    // A caller runtime forces replay to disk, making it visible in the report.
    let runtime = new_session_context(&merge_insert_execution_options()).runtime_env();
    let job = MergeInsertBuilder::try_new(Arc::new(ds), vec!["key".into()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .spill_for_retry(replay)
        .with_runtime_env(runtime)
        .try_build()
        .unwrap();
    let batch = record_batch!(("key", Utf8, ["a", "c"])).unwrap();
    let source = || {
        reader_to_stream(Box::new(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        )))
    };
    let text = job.analyze_plan(source()).await.unwrap();
    assert!(text.contains(&format!("join_type={expected:?},")), "{text}");
    let report = job.analyze_plan_report(source()).await.unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
    assert_eq!(report.joins[0].join_type, expected);
    assert_eq!(report.replay_spills.bytes_written > 0, replay);
    assert_eq!(report.stats.unwrap().num_inserted_rows, 1);
}

/// A one-shot source that the probe reads to its end has an exact size, so it
/// builds even though the target reads a variable-width column of unknown size.
#[tokio::test]
async fn test_measured_one_shot_source_builds_on_unknown_size_target() {
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::rand_utf8(ByteCount::from(32), false))
        .col("other", array::rand_utf8(ByteCount::from(32), false))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    // Plan against a target large enough for the source probe without writing
    // a million-row fixture. The target scan is planned but never executed.
    let mut manifest = ds.manifest().clone();
    for fragment in Arc::make_mut(&mut manifest.fragments) {
        fragment.physical_rows = Some(MIN_TARGET_ROWS_FOR_SOURCE_STATS / 2);
    }
    let ds = Arc::new(ds.with_manifest_view(Arc::new(manifest)));
    let source = record_batch!(("key", UInt32, [1, 2]), ("value", Utf8, ["a", "b"])).unwrap();

    let planned = update_job(ds)
        .plan_with_source(
            stream_provider(source),
            SourceProviderMode::OneShot,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert!(!builds_on_target(planned.plan.as_ref()));
    assert!(!planned.build_plan.falls_back_to_target());
    let rendered = datafusion::physical_plan::displayable(planned.plan.as_ref())
        .indent(true)
        .to_string();
    // The probe replaced the stream with an in-memory table of exact size.
    assert!(!rendered.contains("StreamingTableExec"), "{rendered}");
}

/// Neither orientation plans a `RepartitionExec`: the build side is collected
/// once and the probe runs on the target scan's own partitions. Under the
/// bounded pool a `RepartitionExec` would spill, which can deadlock DataFusion
/// 55 (apache/datafusion#24883). A source build still completes under a pool
/// no larger than the target; a target build needs room for the target.
#[rstest::rstest]
#[tokio::test]
async fn test_merge_plans_have_no_repartition(#[values(false, true)] build_target: bool) {
    const PARTITIONS: usize = 4;
    // Round-robin repartitioning would split the probe input here: the target
    // may hold more rows than a batch (8192). 16384 rows of 1 KiB, 16 MiB in all.
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("payload", array::rand_utf8(ByteCount::from(1024), false))
        .into_ram_dataset(FragmentCount::from(8), FragmentRowCount::from(2048))
        .await
        .unwrap();
    let source = record_batch!(
        (
            "key",
            UInt32,
            [0, 2049, 4098, 6147, 8196, 10245, 12294, 16383]
        ),
        ("value", UInt32, [9, 9, 9, 9, 9, 9, 9, 9])
    )
    .unwrap();
    let provider: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap());

    let mut job = update_job(Arc::new(ds));
    job.spill_execution_options.mem_pool_size = Some(if build_target { 64 } else { 16 } * MIB);
    job.spill_execution_options.target_partition = Some(PARTITIONS);
    job.spill_session_context = new_session_context(&job.spill_execution_options);

    let build_side = if build_target {
        BuildSideChoice::Target
    } else {
        BuildSideChoice::Auto
    };
    let planned = job
        .clone_for_retry()
        .plan_with_source(
            provider.clone(),
            SourceProviderMode::StableSnapshot,
            None,
            build_side,
        )
        .await
        .unwrap();
    assert_eq!(
        planned.budget.build_side == BuildSide::Source,
        !build_target
    );
    assert_eq!(builds_on_target(planned.plan.as_ref()), build_target);
    let rendered = datafusion::physical_plan::displayable(planned.plan.as_ref())
        .indent(true)
        .to_string();
    assert!(!rendered.contains("RepartitionExec"), "{rendered}");
    assert!(rendered.contains("mode=CollectLeft"), "{rendered}");

    let stats = MergeInsertJob::execute_planned(planned)
        .await
        .unwrap()
        .stats;
    assert_eq!(stats.num_updated_rows, 8);
    assert_eq!(stats.num_inserted_rows, 0);
}

/// A source build that exhausts the pool on a target of unknown size is
/// discarded, and the merge succeeds by building the small target instead.
/// A condition on a target column still gates the retried update.
#[tokio::test]
async fn test_source_build_exhaustion_retries_with_target() {
    let ds = lance_datagen::gen_batch()
        .col("key", array::rand_pseudo_uuid_hex())
        .col("value", array::step::<UInt32Type>())
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
        .await
        .unwrap();
    let keys = ds
        .scan()
        .project(&["key"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()["key"]
        .clone();
    // 64 rows of 1 MiB each against a 16 MiB pool; the first four match.
    let rows = 64;
    let mut key_values = keys
        .as_string::<i32>()
        .iter()
        .map(|key| key.unwrap().to_string())
        .collect::<Vec<_>>();
    key_values.extend((key_values.len()..rows).map(|i| format!("new-{i}")));
    let payload = vec![7u8; MIB as usize];
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("value", DataType::UInt32, false),
        Field::new("payload", DataType::Binary, true),
    ]));
    // The target lacks `payload`, so give it the column first.
    let mut ds = ds;
    ds.add_columns(
        crate::dataset::NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![Field::new(
            "payload",
            DataType::Binary,
            true,
        )]))),
        None,
        None,
    )
    .await
    .unwrap();
    // The target's values are 0..4. The first two matched rows have a larger
    // source value and update; the next two do not.
    let value = |row: usize| match row {
        0 | 1 => 5,
        2 | 3 => 0,
        _ => row as u32,
    };
    // One row per batch lets the failed source build fill the pool before it
    // gives up, so the retry's report shows whether that peak leaks into it.
    let batches = key_values
        .iter()
        .enumerate()
        .map(|(row, key)| {
            RecordBatch::try_new(
                source_schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec![key.as_str()])),
                    Arc::new(UInt32Array::from(vec![value(row)])),
                    Arc::new(arrow_array::BinaryArray::from(vec![payload.as_slice()])),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let provider: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(source_schema, vec![batches.clone()]).unwrap());

    let ds = Arc::new(ds);
    let mut job = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, "target.value < source.value").unwrap())
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(16 * MIB);
    job.spill_session_context = new_session_context(&job.spill_execution_options);

    let planned = job
        .clone_for_retry()
        .plan_with_source(
            provider.clone(),
            SourceProviderMode::StableSnapshot,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert_eq!(
        planned.build_plan,
        BuildPlan::Source {
            fallback_to_target: true
        }
    );
    assert_eq!(planned.budget.build_side, BuildSide::Source);
    let error = MergeInsertJob::execute_planned(planned).await.unwrap_err();
    assert!(is_hash_join_resource_exhausted(&error), "{error}");

    // Both kinds of analysis follow the same fallback and report the target
    // build.
    let analysis = job.analyze_plan_batches(batches.clone()).await.unwrap();
    assert!(analysis.contains("build_input_rows=4,"), "{analysis}");
    assert!(analysis.contains("num_updated_rows=2,"), "{analysis}");
    let report = job.analyze_plan_report_batches(batches).await.unwrap();
    assert_eq!(
        report.execution.outcome,
        ExecutionOutcome::Complete,
        "{:?}",
        report.execution.error
    );
    assert!(
        report.execution.plan.contains("build_input_rows=4,"),
        "{}",
        report.execution.plan
    );
    assert_eq!(report.stats.unwrap().num_updated_rows, 2);
    // The report describes the retry alone: the failed source build's
    // near-full pool peak stays out, and the target is read once.
    let peak = report.execution.pool_peak_reserved_bytes.unwrap();
    assert!(peak < MIB as usize, "{peak}");
    assert_eq!(report.target_rows_read, Some(4));

    let route = job
        .plan_route(provider.schema().as_ref())
        .await
        .unwrap()
        .unwrap();
    let stats = job
        .execute_uncommitted_v2(route, provider, SourceProviderMode::StableSnapshot, None)
        .await
        .unwrap()
        .stats;
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(stats.num_inserted_rows, 0);
}

/// Passes its input through but reports a single row and byte, inexact: a
/// source whose estimate is far below its real size.
#[derive(Debug)]
struct UnderestimatedExec {
    input: Arc<dyn ExecutionPlan>,
}

impl datafusion::physical_plan::DisplayAs for UnderestimatedExec {
    fn fmt_as(
        &self,
        _t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        write!(f, "UnderestimatedExec")
    }
}

impl ExecutionPlan for UnderestimatedExec {
    fn name(&self) -> &str {
        "UnderestimatedExec"
    }

    fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> datafusion::common::Result<TreeNodeRecursion>,
    ) -> datafusion::common::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children[0].clone(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::common::Result<SendableRecordBatchStream> {
        self.input.execute(partition, context)
    }

    fn partition_statistics(
        &self,
        _partition: Option<usize>,
    ) -> datafusion::common::Result<Arc<datafusion::common::Statistics>> {
        let mut statistics = datafusion::common::Statistics::new_unknown(&self.schema());
        statistics.num_rows = datafusion::common::stats::Precision::Inexact(1);
        statistics.total_byte_size = datafusion::common::stats::Precision::Inexact(1);
        Ok(Arc::new(statistics))
    }
}

/// A source provider whose scans report [`UnderestimatedExec`] statistics.
#[derive(Debug)]
struct UnderestimatedProvider {
    inner: Arc<dyn TableProvider>,
}

#[lance_derive::async_trait]
impl TableProvider for UnderestimatedProvider {
    fn schema(&self) -> Arc<Schema> {
        self.inner.schema()
    }

    fn table_type(&self) -> datafusion::logical_expr::TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        session: &dyn datafusion::catalog::Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let input = self.inner.scan(session, projection, filters, limit).await?;
        Ok(Arc::new(UnderestimatedExec { input }))
    }
}

/// An inexact source estimate must not displace a target within budget.
/// Above the threshold the optimizer can still choose the smaller source.
#[rstest::rstest]
#[case::within_budget(true)]
#[case::over_budget(false)]
#[tokio::test]
async fn test_target_build_with_underestimated_source(#[case] within_budget: bool) {
    let rows = 20_000;
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(rows / 2))
        .await
        .unwrap();
    let mut job = update_job(Arc::new(ds));
    let threshold = key_only_target_estimate(rows as u64);
    job.spill_execution_options.mem_pool_size = Some(if within_budget {
        2 * threshold
    } else {
        2 * threshold - 2
    });
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    let source = record_batch!(("key", UInt32, [1, 2]), ("value", UInt32, [7, 8])).unwrap();
    let provider = Arc::new(UnderestimatedProvider {
        inner: Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap()),
    });
    let planned = job
        .plan_with_source(
            provider,
            SourceProviderMode::Rescannable,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert_eq!(
        builds_on_target(planned.plan.as_ref()),
        within_budget,
        "{}",
        render(planned.plan.as_ref())
    );
    assert!(!planned.build_plan.falls_back_to_target());
}

/// The fallback after a source build exhausted the pool builds the target,
/// even when the source's statistics claim it is far smaller than the target.
/// DataFusion must not swap the join back onto the source, which would exhaust
/// the pool again with no fallback left.
#[tokio::test]
async fn test_target_build_fallback_ignores_underestimated_source() {
    let ds = lance_datagen::gen_batch()
        .col("key", array::rand_pseudo_uuid_hex())
        .col(
            "payload",
            array::rand_varbin(ByteCount::from(8), ByteCount::from(8)),
        )
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
        .await
        .unwrap();
    let schema = Arc::new(Schema::from(ds.schema()));
    let keys = ds
        .scan()
        .project(&["key"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()["key"]
        .clone();
    // The target's four keys, then 60 new ones, at 1 MiB per row against a
    // 16 MiB pool. One row per batch lets the source build fill the pool.
    let rows = 64;
    let mut key_values = keys
        .as_string::<i32>()
        .iter()
        .map(|key| key.unwrap().to_string())
        .collect::<Vec<_>>();
    key_values.extend((key_values.len()..rows).map(|row| format!("new-{row}")));
    let payload = vec![7u8; MIB as usize];
    let batches = key_values
        .iter()
        .map(|key| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec![key.as_str()])),
                    Arc::new(arrow_array::BinaryArray::from(vec![payload.as_slice()])),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let provider: Arc<dyn TableProvider> = Arc::new(UnderestimatedProvider {
        inner: Arc::new(MemTable::try_new(schema, vec![batches]).unwrap()),
    });

    let ds = Arc::new(ds);
    let mut job = MergeInsertBuilder::try_new(ds, vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(16 * MIB);
    job.spill_session_context = new_session_context(&job.spill_execution_options);

    // The source's size is unknown to the build-side choice, so it builds
    // first and runs out of memory.
    let planned = job
        .clone_for_retry()
        .plan_with_source(
            provider.clone(),
            SourceProviderMode::StableSnapshot,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert_eq!(
        planned.build_plan,
        BuildPlan::Source {
            fallback_to_target: true
        }
    );
    assert_eq!(planned.budget.build_side, BuildSide::Source);
    let error = MergeInsertJob::execute_planned(planned).await.unwrap_err();
    assert!(is_hash_join_resource_exhausted(&error), "{error}");

    // The fallback keeps the target on the build side.
    let fallback = job
        .clone_for_retry()
        .plan_with_source(
            provider.clone(),
            SourceProviderMode::StableSnapshot,
            None,
            BuildSideChoice::Target,
        )
        .await
        .unwrap();
    assert!(
        builds_on_target(fallback.plan.as_ref()),
        "{}",
        datafusion::physical_plan::displayable(fallback.plan.as_ref()).indent(true)
    );

    let route = job
        .plan_route(provider.schema().as_ref())
        .await
        .unwrap()
        .unwrap();
    let stats = job
        .execute_uncommitted_v2(route, provider, SourceProviderMode::StableSnapshot, None)
        .await
        .unwrap()
        .stats;
    assert_eq!(stats.num_updated_rows, 4);
    assert_eq!(stats.num_inserted_rows, (rows - 4) as u64);
}

/// A delete of unmatched target rows deletes the same rows whichever side of
/// the join builds. An unconditional delete plans an anti join; a conditional
/// one an outer join that keeps every target row for the condition.
#[rstest::rstest]
#[tokio::test]
async fn test_delete_unmatched_targets_in_both_orientations(
    #[values(false, true)] build_target: bool,
    #[values(false, true)] conditional: bool,
) {
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    let ds = Arc::new(ds);
    // Keys 0..3 match. Of the 13 unmatched rows, those valued 8..16 meet the
    // condition.
    let source = record_batch!(("key", UInt32, [0, 1, 2]), ("value", UInt32, [0, 1, 2])).unwrap();
    // The in-memory source is known to be the smaller side, so it builds. A
    // streamed source has no statistics, so DataFusion keeps a target build
    // instead of swapping the join.
    let (provider, source_mode, build_side) = if build_target {
        (
            stream_provider(source),
            SourceProviderMode::RetryReplay,
            BuildSideChoice::Target,
        )
    } else {
        (
            Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap())
                as Arc<dyn TableProvider>,
            SourceProviderMode::StableSnapshot,
            BuildSideChoice::Auto,
        )
    };
    let delete = if conditional {
        WhenNotMatchedBySource::delete_if(&ds, "value >= 8").unwrap()
    } else {
        WhenNotMatchedBySource::Delete
    };
    let job = MergeInsertBuilder::try_new(ds, vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(delete)
        .try_build()
        .unwrap();
    let planned = job
        .plan_with_source(provider, source_mode, None, build_side)
        .await
        .unwrap();
    assert_eq!(builds_on_target(planned.plan.as_ref()), build_target);
    let rendered = render(planned.plan.as_ref());
    let join_type = match (conditional, build_target) {
        (false, true) => "join_type=LeftAnti,",
        (false, false) => "join_type=RightAnti,",
        (true, true) => "join_type=Left,",
        (true, false) => "join_type=Right,",
    };
    assert!(rendered.contains(join_type), "{rendered}");
    let stats = MergeInsertJob::execute_planned(planned)
        .await
        .unwrap()
        .stats;
    assert_eq!(stats.num_deleted_rows, if conditional { 8 } else { 13 });
}

/// The indexed path, with a condition on a target column and the scan of the
/// fragments its index does not cover budgeted from a 16 MiB pool, updates
/// only the rows the condition passes.
#[tokio::test]
async fn test_indexed_conditional_update_under_a_small_pool() {
    let rows = |first: u32, fragments: u32| {
        lance_datagen::gen_batch()
            .col("key", array::step_custom::<UInt32Type>(first, 1))
            .col("value", array::step_custom::<UInt32Type>(first, 1))
            .col("payload", array::rand_utf8(ByteCount::from(1024), false))
            .into_reader_rows(
                lance_datagen::RowCount::from(2048),
                lance_datagen::BatchCount::from(fragments),
            )
    };
    let params = WriteParams {
        max_rows_per_file: 2048,
        ..Default::default()
    };
    let mut ds = Dataset::write(rows(0, 4), "memory://", Some(params.clone()))
        .await
        .unwrap();
    ds.create_index(
        &["key"],
        lance_index::IndexType::BTree,
        None,
        &lance_index::scalar::ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    ds.append(rows(8192, 1), Some(params)).await.unwrap();
    let ds = Arc::new(ds);
    // Each target value equals its key: 10 and 9000 pass the condition.
    let source = record_batch!(
        ("key", UInt32, [10, 20, 9000, 9001]),
        ("value", UInt32, [100, 0, 99_999, 0])
    )
    .unwrap();
    let mut job = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, "target.value < source.value").unwrap())
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index(true)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(16 * MIB);
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    assert!(
        job.plan_route(source.schema().as_ref())
            .await
            .unwrap()
            .is_none()
    );
    let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
    let (merged, stats) = job.execute_reader(reader).await.unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(merged.count_rows(None).await.unwrap(), 10_240);
}

/// Validating `_rowid` keys must not hide the provider's materialized size or
/// scan statistics: a one-row update still builds on the small source when the
/// target is far larger than the pool.
#[tokio::test]
async fn test_row_id_provider_preserves_build_side_under_small_pool() {
    let reader = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("payload", array::rand_utf8(ByteCount::from(4096), false))
        .into_reader_rows(RowCount::from(1024), BatchCount::from(1));
    let ds = Arc::new(
        Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 512,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let keyed = record_batch!(("key", UInt32, [1]), ("value", UInt32, [7])).unwrap();
    let by_id = record_batch!((ROW_ID, UInt64, [1]), ("value", UInt32, [7])).unwrap();
    for (key, source) in [("key", keyed), (ROW_ID, by_id)] {
        let mut job = MergeInsertBuilder::try_new(ds.clone(), vec![key.to_owned()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteRows)
            .try_build()
            .unwrap();
        job.spill_execution_options.mem_pool_size = Some(2 * MIB);
        job.spill_session_context = new_session_context(&job.spill_execution_options);
        let provider: Arc<dyn TableProvider> =
            Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap());
        let output = job
            .execute_uncommitted_provider(provider)
            .await
            .unwrap_or_else(|err| {
                panic!("one-row update on {key} should fit a 2 MiB pool: {err:?}")
            });
        assert_eq!(output.stats.num_updated_rows, 1);
    }
}

/// The same wrapped provider still rejects null `_rowid` values instead of
/// letting the optimizer drop them from the join.
#[tokio::test]
async fn test_row_id_provider_rejects_null_values() {
    let reader = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(4), BatchCount::from(1));
    let ds = Arc::new(
        Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let source = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, true),
            Field::new("value", DataType::UInt32, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![None, Some(1)])),
            Arc::new(UInt32Array::from(vec![7, 8])),
        ],
    )
    .unwrap();
    let mut job = MergeInsertBuilder::try_new(ds, vec![ROW_ID.to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(2 * MIB);
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    let provider: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap());
    let Err(error) = job.execute_uncommitted_provider(provider).await else {
        panic!("a null _rowid must not be silently skipped")
    };
    assert!(
        format!("{error:?}").contains("row IDs cannot be null"),
        "{error:?}"
    );
}

/// The estimated build size of an in-memory source with a variable-width
/// column covers the memory the hash join reports for that build.
#[tokio::test]
async fn test_source_estimate_covers_the_build() {
    let column = || array::rand_utf8(ByteCount::from(32), false);
    // A string column the source omits leaves the target's size unknown, so
    // the known source builds.
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("column", column())
        .col("other", array::rand_utf8(ByteCount::from(32), false))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();
    let source = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("column", column())
        .into_batch_rows(lance_datagen::RowCount::from(10_000))
        .unwrap();
    let provider: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(source.schema(), vec![vec![source]]).unwrap());
    let estimate = in_memory_build_bytes(&provider).await.unwrap();

    let planned = update_job(Arc::new(ds))
        .plan_with_source(
            provider,
            SourceProviderMode::StableSnapshot,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    assert!(!builds_on_target(planned.plan.as_ref()));
    let plan = planned.plan.clone();
    MergeInsertJob::execute_planned(planned).await.unwrap();
    let used = build_mem_used(plan.as_ref());
    assert!(
        used <= estimate,
        "build used {used} bytes, estimated {estimate}"
    );
}

/// The bytes the hash join reports for its build, over every partition.
fn build_mem_used(plan: &dyn ExecutionPlan) -> u64 {
    find_hash_join(plan)
        .unwrap()
        .metrics()
        .unwrap()
        .sum_by_name("build_mem_used")
        .unwrap()
        .as_usize() as u64
}

/// The bytes a fixed-width target that reads only its `u32` key and row
/// locators is estimated to take as the build side.
fn key_only_target_estimate(rows: u64) -> u64 {
    let row_bytes = fixed_width_bytes(&DataType::UInt32).unwrap()
        + 2 * fixed_width_bytes(&DataType::UInt64).unwrap();
    hash_join_build_bytes(rows, rows * row_bytes)
}

/// A fixed-width target whose estimate exceeds the build-side threshold, but
/// fits the pool, against a source of unknown size. A replayable source builds
/// first and keeps the target as its fallback. A one-shot source cannot fall
/// back, so the target builds, and the merge completes in the pool, its build
/// within the target's estimate.
#[rstest::rstest]
#[tokio::test]
async fn test_known_target_over_threshold_with_unknown_source(
    #[values(false, true)] replayable: bool,
) {
    let rows = 20_000;
    let ds = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(rows / 4))
        .await
        .unwrap();
    let mut job = update_job(Arc::new(ds));
    // Half the pool is just under the target's estimate.
    job.spill_execution_options.mem_pool_size = Some(2 * key_only_target_estimate(rows as u64) - 2);
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    // More rows than the source probe reads, so the source's size stays
    // unknown; its hash table would not fit the pool.
    let source = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_reader_rows(
            lance_datagen::RowCount::from(40_000),
            lance_datagen::BatchCount::from(2),
        );
    let source = one_shot_provider(reader_to_stream(Box::new(source))).unwrap();
    let source_mode = if replayable {
        SourceProviderMode::RetryReplay
    } else {
        SourceProviderMode::OneShot
    };
    let planned = job
        .plan_with_source(source, source_mode, None, BuildSideChoice::Auto)
        .await
        .unwrap();
    assert_eq!(builds_on_target(planned.plan.as_ref()), !replayable);
    assert_eq!(planned.build_plan.falls_back_to_target(), replayable);
    if !replayable {
        let plan = planned.plan.clone();
        let stats = MergeInsertJob::execute_planned(planned)
            .await
            .unwrap()
            .stats;
        assert_eq!(stats.num_updated_rows, rows as u64);
        let used = build_mem_used(plan.as_ref());
        let estimate = key_only_target_estimate(rows as u64);
        assert!(
            used <= estimate,
            "build used {used} bytes, estimated {estimate}"
        );
    }
}

/// Renders `plan` for assertions on its text.
fn render(plan: &dyn ExecutionPlan) -> String {
    datafusion::physical_plan::displayable(plan)
        .indent(true)
        .to_string()
}

/// A condition on target columns reads them after the join, only for the rows
/// it gates, so they never count toward the target's build size. This target
/// fits half the pool only because the condition's four `u64` columns stay out
/// of the join.
#[tokio::test]
async fn test_update_condition_keeps_target_columns_out_of_the_build() {
    // With only the key read, this target's build is about 7.2 MB, under half
    // of a 16 MiB pool; the condition's columns would take it to 13.6 MB.
    const TARGET_ROWS: usize = 100_000;
    let columns = || {
        lance_datagen::gen_batch()
            .col("key", array::step::<UInt32Type>())
            .col("value", array::step::<UInt32Type>())
            .col("a", array::step::<UInt64Type>())
            .col("b", array::step::<UInt64Type>())
            .col("c", array::step::<UInt64Type>())
            .col("d", array::step::<UInt64Type>())
    };
    let dataset = columns()
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();
    // The fragments report more rows than they hold, so the plan sees the
    // size without the test writing it.
    let mut manifest = dataset.manifest().clone();
    for fragment in Arc::make_mut(&mut manifest.fragments) {
        fragment.physical_rows = Some(TARGET_ROWS / 2);
    }
    let dataset = Arc::new(dataset.with_manifest_view(Arc::new(manifest)));
    let mut job = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_string()])
        .unwrap()
        .when_matched(
            WhenMatched::update_if(
                &dataset,
                "target.a + target.b + target.c + target.d < source.a",
            )
            .unwrap(),
        )
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteRows)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(16 * MIB);
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    let source = columns()
        .into_batch_rows(lance_datagen::RowCount::from(2))
        .unwrap();
    let planned = job
        .plan_with_source(
            stream_provider(source),
            SourceProviderMode::RetryReplay,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap();
    let rendered = render(planned.plan.as_ref());
    assert!(builds_on_target(planned.plan.as_ref()), "{rendered}");
    assert!(!planned.build_plan.falls_back_to_target());
    assert!(
        rendered.contains("LanceRead: uri=data, projection=[key],"),
        "{rendered}"
    );
}

/// The target scan fetches only the columns the merge reads: a partial-schema
/// row rewrite reads the omitted `payload`; a full-schema merge, a column
/// patch and a partial insert do not.
#[rstest::rstest]
#[case::full_schema_row_rewrite(MergeInsertWriteMode::RewriteRows, true, false, false)]
#[case::partial_row_rewrite(MergeInsertWriteMode::RewriteRows, false, false, true)]
#[case::partial_column_patch(MergeInsertWriteMode::RewriteColumns, false, false, false)]
#[case::partial_insert(MergeInsertWriteMode::RewriteRows, false, true, false)]
#[tokio::test]
async fn test_target_scan_reads_only_needed_columns(
    #[case] write_mode: MergeInsertWriteMode,
    #[case] full_schema: bool,
    #[case] insert_only: bool,
    #[case] reads_payload: bool,
) {
    const ROWS: u64 = 64;
    const PAYLOAD_BYTES: u64 = 16 * 1024;
    let target = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col(
            "payload",
            array::rand_utf8(ByteCount::from(PAYLOAD_BYTES), false),
        )
        .into_batch_rows(lance_datagen::RowCount::from(ROWS))
        .unwrap();
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(target.clone())], target.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    ds.table_state.storage.io_stats_incremental();

    let mut source = target.slice(0, 4);
    if !full_schema {
        source = source.project(&[0, 1]).unwrap();
    }
    let mut builder = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()]).unwrap();
    if insert_only {
        // Every source key matches, so nothing is inserted; the join still
        // reads the target to find that out.
        builder
            .when_matched(WhenMatched::DoNothing)
            .when_not_matched(WhenNotMatched::InsertAll);
    } else {
        builder
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing);
    }
    let job = builder.write_mode(write_mode).try_build().unwrap();
    let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
    let (_, stats) = job.execute_reader(reader).await.unwrap();
    assert_eq!(stats.num_updated_rows, if insert_only { 0 } else { 4 });
    let read_bytes = ds.table_state.storage.io_stats_incremental().read_bytes;
    // Stored pages come out a little smaller than the generated payloads.
    let all_payloads = ROWS * PAYLOAD_BYTES;
    assert_eq!(
        read_bytes >= all_payloads / 2,
        reads_payload,
        "read {read_bytes} bytes; the payloads hold {all_payloads}"
    );
}

/// Under a session read memory limit the merge leaves the target scan's I/O
/// buffer to that limit; it still sizes the scan's batches the same way.
#[tokio::test]
async fn test_read_memory_limit_replaces_the_io_cap() {
    let batch =
        record_batch!(("key", UInt32, [1, 2, 3]), ("value", Utf8, ["a", "b", "c"])).unwrap();
    let mut batch_rows = Vec::new();
    for limit in [None, Some(64 * MIB)] {
        let mut session = crate::session::Session::default();
        if let Some(limit) = limit {
            session = session.with_read_memory_limit(limit);
        }
        let params = WriteParams {
            session: Some(Arc::new(session)),
            ..Default::default()
        };
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        let job = update_job(Arc::new(ds));
        let scan = TargetScanBudget::new(&job).await.unwrap();
        assert_eq!(scan.io_bytes.is_some(), limit.is_none());
        batch_rows.push(scan.batch_rows);

        let source = record_batch!(("key", UInt32, [2]), ("value", Utf8, ["z"])).unwrap();
        let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
        let (_, stats) = job.execute_reader(reader).await.unwrap();
        assert_eq!(stats.num_updated_rows, 1);
    }
    assert_eq!(batch_rows[0], batch_rows[1]);
}
