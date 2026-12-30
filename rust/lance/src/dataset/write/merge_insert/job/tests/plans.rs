// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::MergeInsertJoinStrategy;
use arrow_array::{record_batch, types::Int32Type};
use prost::Message;
use std::sync::atomic::{AtomicU32, Ordering};

#[tokio::test]
async fn test_plan_upsert() {
    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let data = data.into_reader_rows(RowCount::from(1024), BatchCount::from(32));
    let _schema = data.schema();

    // Create dataset with initial data
    let ds = Dataset::write(data, "memory://", None).await.unwrap();

    // Create upsert job
    let merge_insert_job =
        crate::dataset::MergeInsertBuilder::try_new(Arc::new(ds), vec!["key".to_string()])
            .unwrap()
            .when_matched(crate::dataset::WhenMatched::UpdateAll)
            .try_build()
            .unwrap();

    // Create new data for upsert
    let new_data = lance_datagen::gen_batch()
        .with_seed(Seed::from(2))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let new_data = new_data.into_reader_rows(RowCount::from(512), BatchCount::from(16));
    let new_data_stream = reader_to_stream(Box::new(new_data));

    let plan = merge_insert_job
        .create_plan(one_shot_provider(new_data_stream).unwrap())
        .await
        .unwrap();

    // Assert the plan structure using portable plan matching
    // The optimized plan should have:
    // 1. FullSchemaMergeInsertExec at the top
    // 2. ProjectionExec that creates action based on _rowaddr nullness (sentinel is constant
    //    true so DataFusion folds `sentinel IS NOT NULL` away from the CASE expression)
    // 3. HashJoin with projection that includes the sentinel column
    // 4. LanceScan that only reads the key column (projection pushdown working!)
    // 5. ProjectionExec on the source side that materializes the sentinel literal
    assert_plan_node_equals(
        plan,
        "MergeInsert: on=[key], when_matched=UpdateAll, when_not_matched=InsertAll, when_not_matched_by_source=Keep
  ProjectionExec: expr=[value@0 as value, key@1 as key, __merge_source_sentinel@2 as __merge_source_sentinel, _rowid@3 as _rowid, _rowaddr@4 as _rowaddr, CASE WHEN _rowaddr@4 IS NULL THEN 2 WHEN _rowaddr@4 IS NOT NULL THEN 1 ELSE 0 END as __action]
    HashJoinExec: mode=CollectLeft, join_type=Left, on=[(key@1, key@0)], projection=[value@0, key@1, __merge_source_sentinel@2, _rowid@4, _rowaddr@5]
      ProjectionExec: expr=[value@0 as value, key@1 as key, true as __merge_source_sentinel]
        StreamingTableExec: partition_sizes=1, projection=[value, key]
      CooperativeExec
        LanceRead: uri=..., projection=[key], num_fragments=1, range_before=None, range_after=None, \
        row_id=true, row_addr=true, full_filter=--, refine_filter=--, dynamic_filter=[DynamicFilter [ empty ]]"
    ).await.unwrap();
}

/// #4583 use case 3: which side of the merge_insert hash join gets buffered
/// is decided by the source's statistics, not by the order `create_plan`
/// writes the join in. `create_plan` always puts the target on the left, so
/// without a swap the target is always the build side.
///
/// The target here is past DataFusion's
/// `hash_join_single_partition_threshold_rows`, and its estimated width puts it
/// past the 1 MiB byte threshold too, so the target cannot be collected on
/// either count. That leaves the source: a materialized one reports exact
/// statistics and fits under the threshold, so `JoinSelection` swaps it onto
/// the build side and rewrites `Right` into `Left`. A small one-shot stream is
/// planned as `execute` runs it: against a target this large the planner probes
/// it into an in-memory table, whose exact statistics make it the build side
/// too.
///
/// This is about which side is buffered, not about how much the target reads.
/// The target scan projects `other` either way, because the row-rewrite fill
/// reads it from the target side of the join.
///
/// Both expectations characterise DataFusion's choice rather than any Lance
/// logic, and Lance sets no `hash_join_single_partition_threshold*` of its own,
/// so this rides on DataFusion's defaults (1 MiB / 128 Ki rows). A DataFusion
/// upgrade that changes them fails this test without anything in Lance
/// regressing, which is the point: the plan shape is what merge_insert's memory
/// use depends on, so a silent change to it should not go unnoticed.
#[tokio::test]
async fn test_plan_join_build_side_follows_source_statistics() {
    fn find_hash_join(plan: &dyn ExecutionPlan) -> Option<&HashJoinExec> {
        if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            return Some(join);
        }
        for child in plan.children() {
            if let Some(join) = find_hash_join(child.as_ref()) {
                return Some(join);
            }
        }
        None
    }

    fn sides(join: &HashJoinExec) -> (String, String) {
        let render = |plan: &Arc<dyn ExecutionPlan>| {
            format!(
                "{}",
                datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
            )
        };
        (render(join.left()), render(join.right()))
    }

    const TARGET_ROWS: u64 = MIN_TARGET_ROWS_FOR_SOURCE_STATS as u64;

    let target = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("other", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(TARGET_ROWS), BatchCount::from(1));
    let ds = Arc::new(Dataset::write(target, "memory://", None).await.unwrap());

    // Partial schema: the source omits `other`, so the row-rewrite fill makes
    // the target scan read it. This test asserts which side is the build side,
    // not the projection.
    let source = record_batch!(
        ("key", UInt32, [0, 1, 2, 3]),
        ("value", UInt32, [10, 11, 12, 13])
    )
    .unwrap();

    let new_job = |when_not_matched| {
        crate::dataset::MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
            .unwrap()
            .when_matched(crate::dataset::WhenMatched::UpdateAll)
            .when_not_matched(when_not_matched)
            .try_build()
            .unwrap()
    };

    let materialized: Arc<dyn TableProvider> = Arc::new(
        datafusion::datasource::MemTable::try_new(source.schema(), vec![vec![source.clone()]])
            .unwrap(),
    );
    let plan = new_job(WhenNotMatched::InsertAll)
        .create_plan(materialized)
        .await
        .unwrap();
    let join = find_hash_join(plan.as_ref()).expect("materialized source must plan a hash join");
    let (build, probe) = sides(join);
    assert_eq!(
        (*join.partition_mode(), *join.join_type()),
        (PartitionMode::CollectLeft, JoinType::Left),
        "the target is past the collect threshold and the source is not, so the inputs \
             are swapped and Right is rewritten to Left. build side was:\n{build}"
    );
    assert!(
        build.contains("DataSourceExec") && !build.contains("LanceRead"),
        "the source must be the collected side:\n{build}"
    );
    assert!(
        probe.contains("LanceRead"),
        "the target must be the probe side, which is the side a hash join offers its \
             dynamic filter to:\n{probe}"
    );

    let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
    let stream_plan = new_job(WhenNotMatched::InsertAll)
        .create_plan(one_shot_provider(reader_to_stream(Box::new(reader))).unwrap())
        .await
        .unwrap();
    let join = find_hash_join(stream_plan.as_ref()).expect("stream source must plan a hash join");
    let (build, probe) = sides(join);
    assert_eq!(
        (*join.partition_mode(), *join.join_type()),
        (PartitionMode::CollectLeft, JoinType::Left),
        "the probed stream has exact statistics, so it builds. build side was:\n{build}"
    );
    assert!(
        build.contains("DataSourceExec") && !build.contains("LanceRead"),
        "the probed source must be the collected side:\n{build}"
    );
    assert!(
        probe.contains("LanceRead"),
        "the target must be the probe side:\n{probe}"
    );

    let stream = RecordBatchStreamAdapter::new(source.schema(), stream::iter([Ok(source)]));
    let report = new_job(WhenNotMatched::DoNothing)
        .analyze_plan_report(Box::pin(stream))
        .await
        .unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
    assert_eq!(report.joins[0].join_type, JoinType::Inner);
    assert_eq!(
        report.joins[0].strategy,
        MergeInsertJoinStrategy::Hash(PartitionMode::CollectLeft)
    );

    let mut builder = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()]).unwrap();
    let job = builder
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .spill_for_retry(false)
        .try_build()
        .unwrap();
    let missing_key = record_batch!(("value", UInt32, [10])).unwrap();
    let polls = Arc::new(AtomicU32::new(0));
    let poll_count = polls.clone();
    let batch = missing_key.clone();
    let stream = RecordBatchStreamAdapter::new(
        missing_key.schema(),
        stream::once(async move {
            poll_count.fetch_add(1, Ordering::Relaxed);
            Ok(batch)
        }),
    );
    let error = job.execute(Box::pin(stream)).await.unwrap_err();
    assert!(error.to_string().contains("key"), "{error}");
    assert_eq!(polls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn test_source_stats_invalid_update_condition_leaves_reader_unpolled() {
    let rows = MIN_TARGET_ROWS_FOR_SOURCE_STATS;
    let target = record_batch!(
        ("key", UInt32, UInt32Array::from_iter_values(0..rows as u32)),
        ("value", UInt32, UInt32Array::from_value(9, rows))
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(target.clone())], target.schema());
    let dataset = Arc::new(Dataset::write(reader, "memory://", None).await.unwrap());
    let job = MergeInsertBuilder::try_new(dataset, vec!["key".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateIf("source.value >".into()))
        .when_not_matched(WhenNotMatched::DoNothing)
        .spill_for_retry(false)
        .try_build()
        .unwrap();

    let source = record_batch!(("key", UInt32, [0]), ("value", UInt32, [7])).unwrap();
    let schema = source.schema();
    let polls = Arc::new(AtomicU32::new(0));
    let source_polls = polls.clone();
    let reader = RecordBatchIterator::new(
        std::iter::once_with(move || {
            source_polls.fetch_add(1, Ordering::Relaxed);
            Ok(source)
        }),
        schema,
    );
    let error = job.execute_reader(reader).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Failed to parse UpdateIf condition"),
        "{error}"
    );
    assert_eq!(polls.load(Ordering::Relaxed), 0);
}

#[rstest::rstest]
#[case::wide_row_rewrite(100_000, false, MergeInsertWriteMode::RewriteRows, true)]
#[case::below_byte_limit(50_000, false, MergeInsertWriteMode::Auto, false)]
#[case::full_replacement(100_000, true, MergeInsertWriteMode::Auto, false)]
#[case::column_patch(100_000, false, MergeInsertWriteMode::RewriteColumns, false)]
#[tokio::test(start_paused = true)]
async fn test_source_stats_uses_optimized_target_projection(
    #[case] target_rows: usize,
    #[case] full_source: bool,
    #[case] write_mode: MergeInsertWriteMode,
    #[case] should_probe: bool,
) {
    let vector_type =
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2048);
    let target = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("vector", array::rand_type(&vector_type))
        .into_batch_rows(RowCount::from(2))
        .unwrap();
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(target.clone())], target.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            max_rows_per_group: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Plan against realistic manifest row counts without writing a half-GiB test
    // fixture. The target scan is planned but never executed.
    let mut manifest = ds.manifest().clone();
    let fragments = Arc::make_mut(&mut manifest.fragments);
    assert_eq!(fragments.len(), 2);
    for fragment in fragments {
        fragment.physical_rows = Some(target_rows / 2);
    }
    let ds = Arc::new(ds.with_manifest_view(Arc::new(manifest)));
    let source = if full_source {
        target.slice(0, 1)
    } else {
        target.slice(0, 1).project(&[0, 1]).unwrap()
    };
    let polls = Arc::new(AtomicU32::new(0));
    let source_polls = polls.clone();
    let stream = RecordBatchStreamAdapter::new(
        source.schema(),
        stream::once(async move {
            source_polls.fetch_add(1, Ordering::Relaxed);
            Ok(source)
        }),
    );
    let job = MergeInsertBuilder::try_new(ds, vec!["key".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(write_mode)
        .try_build()
        .unwrap();
    let plan = job
        .plan_with_source(
            one_shot_provider(Box::pin(stream)).unwrap(),
            SourceProviderMode::OneShot,
            None,
            BuildSideChoice::Auto,
        )
        .await
        .unwrap()
        .plan;
    assert_eq!(polls.load(Ordering::Relaxed), u32::from(should_probe));
    let rendered = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        rendered.contains("StreamingTableExec"),
        !should_probe,
        "{rendered}"
    );
}

#[tokio::test]
async fn test_source_stats_retry_crosses_target_byte_threshold() {
    let dir = TempStrDir::default();
    let key = Field::new("id", DataType::UInt32, false).with_metadata(HashMap::from([(
        "lance-schema:unenforced-primary-key".to_owned(),
        "true".to_owned(),
    )]));
    let schema = Arc::new(Schema::new(vec![
        key,
        Field::new("value", DataType::UInt32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let target_batch = |ids: Vec<u32>, payload: Vec<&str>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(ids.clone())),
                Arc::new(UInt32Array::from(ids)),
                Arc::new(StringArray::from(payload)),
            ],
        )
        .unwrap()
    };
    let original = Arc::new(
        InsertBuilder::new(dir.as_str())
            .execute(vec![target_batch(vec![0, 1], vec!["keep", "delete"])])
            .await
            .unwrap(),
    );
    let job = MergeInsertBuilder::try_new(original.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .conflict_retries(1)
        .try_build()
        .unwrap();
    InsertBuilder::new(original.clone())
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![target_batch(vec![2], vec!["concurrent append"])])
        .await
        .unwrap();

    // The refreshed version has a cached payload width that crosses the limit.
    // Seed the measurement instead of allocating the payload in a unit test.
    let mut refreshed = original.as_ref().clone();
    refreshed.checkout_latest().await.unwrap();
    assert_eq!(refreshed.version().version, 2);
    let payload_schema = Schema::new(vec![schema.field(2).clone()]);
    let generation = refreshed.manifest_location().e_tag.as_deref().unwrap();
    let mut payload_width = column_width::ColumnBytes::default();
    payload_width.observe(192 * 1024 * 1024, 1);
    column_width::record(
        &refreshed.table_state.metadata_cache,
        refreshed.version().version,
        generation,
        &payload_schema,
        &[payload_width],
    )
    .await;

    let source = record_batch!(("id", UInt32, [0]), ("value", UInt32, [7])).unwrap();
    let reads = Arc::new(AtomicU32::new(0));
    let source_reads = reads.clone();
    let stream = RecordBatchStreamAdapter::new(
        source.schema(),
        stream::once(async move {
            source_reads.fetch_add(1, Ordering::Relaxed);
            Ok(source)
        }),
    );
    let (provider, source_mode) = job
        .stream_source_to_provider(Box::pin(stream))
        .await
        .unwrap();
    assert!(matches!(source_mode, SourceProviderMode::RetryReplay));
    let prepared = Arc::new(PreparedSource::new());
    let executor = MergeInsertJobWithProvider {
        job,
        provider,
        source_mode,
        prepared_source: Some(prepared.clone()),
        attempt_count: Arc::new(AtomicU32::new(0)),
    };
    let (merged, stats) = execute_with_retry(
        executor,
        original,
        RetryConfig {
            max_retries: 1,
            retry_timeout: Duration::from_secs(10),
        },
        &OperationScope::unobserved().stages(),
    )
    .await
    .unwrap();
    assert_eq!(stats.num_attempts, 2);
    assert_eq!(reads.load(Ordering::Relaxed), 1);
    assert!(
        matches!(prepared.get(), Some(Some(_))),
        "the refreshed target must admit and complete the replay probe: {:?}",
        prepared.get().map(Option::is_some)
    );
    let result = merged.scan().try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 1);
    assert_eq!(result["id"].as_primitive::<UInt32Type>().value(0), 0);
    assert_eq!(result["value"].as_primitive::<UInt32Type>().value(0), 7);
    assert_eq!(result["payload"].as_string::<i32>().value(0), "keep");
}

#[tokio::test]
async fn test_source_stats_preserve_unmatched_actions() {
    let rows = MIN_TARGET_ROWS_FOR_SOURCE_STATS;
    let keys = UInt32Array::from_iter((0..rows as u32 - 1).map(Some).chain([None]));
    let target = record_batch!(
        ("key", UInt32, keys),
        ("value", UInt32, UInt32Array::from_value(9, rows))
    )
    .unwrap();
    let target = RecordBatchIterator::new([Ok(target.clone())], target.schema());
    let dataset = Arc::new(Dataset::write(target, "memory://", None).await.unwrap());

    let source = record_batch!(
        ("key", UInt32, [Some(0), Some(rows as u32), None]),
        ("value", UInt32, [7, 8, 10])
    )
    .unwrap();
    let full = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .try_build()
        .unwrap();
    let stream = RecordBatchStreamAdapter::new(source.schema(), stream::iter([Ok(source)]));
    let report = full.analyze_plan_report(Box::pin(stream)).await.unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
    assert_eq!(report.joins[0].join_type, JoinType::Full);
    let stats = report.stats.unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    // The NULL-key source and target rows are independently unmatched.
    assert_eq!(stats.num_inserted_rows, 2);
    assert_eq!(stats.num_deleted_rows, rows as u64 - 1);

    let source = record_batch!(("key", UInt32, [Some(0), Some(0), None])).unwrap();
    let anti = MergeInsertBuilder::try_new(dataset, vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .try_build()
        .unwrap();
    let stream = RecordBatchStreamAdapter::new(source.schema(), stream::iter([Ok(source)]));
    let report = anti.analyze_plan_report(Box::pin(stream)).await.unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
    assert_eq!(report.joins[0].join_type, JoinType::RightAnti);
    let stats = report.stats.unwrap();
    assert_eq!(stats.num_deleted_rows, rows as u64 - 1);
    assert_eq!(stats.num_inserted_rows, 0);
    assert_eq!(stats.num_updated_rows, 0);
}

#[rstest::rstest]
#[case::replay(true, None, 1)]
#[case::one_shot(false, None, 1)]
#[case::retry_deadline(true, Some(Duration::from_millis(20)), 1)]
#[case::fallback_replay(true, None, 34)]
#[tokio::test]
async fn test_source_stats_conflict_retry(
    #[case] spill_for_retry: bool,
    #[case] retry_timeout: Option<Duration>,
    #[case] source_batches: u32,
) {
    let rows = MIN_TARGET_ROWS_FOR_SOURCE_STATS as u32;
    let key = Field::new("id", DataType::UInt32, false).with_metadata(HashMap::from([(
        "lance-schema:unenforced-primary-key".to_owned(),
        "true".to_owned(),
    )]));
    let schema = Arc::new(Schema::new(vec![key]));
    let batch =
        |keys: UInt32Array| RecordBatch::try_new(schema.clone(), vec![Arc::new(keys)]).unwrap();
    let original = Arc::new(
        InsertBuilder::new("memory://")
            .execute(vec![batch(UInt32Array::from_iter_values(0..rows))])
            .await
            .unwrap(),
    );
    let mut builder = MergeInsertBuilder::try_new(original.clone(), vec!["id".into()]).unwrap();
    builder
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .conflict_retries(1)
        .spill_for_retry(spill_for_retry);
    if let Some(timeout) = retry_timeout {
        builder.retry_timeout(timeout);
    }
    let job = builder.try_build().unwrap();

    let appended = InsertBuilder::new(original)
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch(UInt32Array::from(vec![rows]))])
        .await
        .unwrap();
    let reads = Arc::new(AtomicU32::new(0));
    let source_reads = reads.clone();
    let sources: Vec<_> = (0..source_batches)
        .map(|key| batch(UInt32Array::from(vec![key])))
        .collect();
    let reader = RecordBatchIterator::new(
        sources.into_iter().enumerate().map(move |(index, source)| {
            assert_eq!(source_reads.fetch_add(1, Ordering::Relaxed) as usize, index);
            if retry_timeout.is_some() {
                std::thread::sleep(Duration::from_millis(80));
            }
            Ok(source)
        }),
        schema,
    );
    let result = job.execute_reader(reader).await;
    assert_eq!(reads.load(Ordering::Relaxed), source_batches);
    if spill_for_retry && retry_timeout.is_none() {
        let (latest, stats) = result.unwrap();
        assert_eq!(stats.num_attempts, 2);
        let result = latest.scan().try_into_batch().await.unwrap();
        let keys = result
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let mut keys = keys.values().to_vec();
        keys.sort_unstable();
        assert_eq!(keys, (0..source_batches).collect::<Vec<_>>());
    } else {
        let error = result.unwrap_err();
        let expected = if retry_timeout.is_some() {
            "failed on retry_timeout"
        } else {
            "Attempted 0 retries"
        };
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(appended.count_rows(None).await.unwrap(), rows as usize + 1);
    }
}

/// The same build-side choice, now driven by a width measured from the target's
/// string column instead of the decoder's cold seed. The target is small enough
/// to be collected under the seed, while its decoded values are larger than the
/// materialized source and the collection threshold.
#[tokio::test]
async fn test_plan_join_build_side_uses_measured_widths() {
    use crate::dataset::builder::DatasetBuilder;

    fn find_hash_join(plan: &dyn ExecutionPlan) -> Option<&HashJoinExec> {
        if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            return Some(join);
        }
        for child in plan.children() {
            if let Some(join) = find_hash_join(child.as_ref()) {
                return Some(join);
            }
        }
        None
    }

    fn sides(join: &HashJoinExec) -> (String, String) {
        let render = |plan: &Arc<dyn ExecutionPlan>| {
            format!(
                "{}",
                datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
            )
        };
        (render(join.left()), render(join.right()))
    }

    let wide: &'static str = Box::leak("x".repeat(4_096).into_boxed_str());
    let tmp = TempStrDir::default();
    let target = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("payload", array::cycle_utf8_literals(&[wide]))
        .into_reader_rows(RowCount::from(1_024), BatchCount::from(1));
    let written = Dataset::write(target, tmp.as_str(), None).await.unwrap();
    let ds = Arc::new(
        DatasetBuilder::from_uri(written.uri())
            .with_session(written.session())
            .load()
            .await
            .unwrap(),
    );

    // Larger than the target's cold seed estimate (1,024 rows x ~72 B) but
    // smaller than its measured payload (1,024 x 4 KB).
    let source = lance_datagen::gen_batch()
        .with_seed(Seed::from(2))
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_batch_rows(RowCount::from(20_000))
        .unwrap();
    let new_job = || {
        crate::dataset::MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
            .unwrap()
            .when_matched(crate::dataset::WhenMatched::UpdateAll)
            .when_not_matched(crate::dataset::WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
    };
    let materialized = || {
        Arc::new(MemTable::try_new(source.schema(), vec![vec![source.clone()]]).unwrap())
            as Arc<dyn TableProvider>
    };

    let cold_plan = new_job().create_plan(materialized()).await.unwrap();
    let cold_join = find_hash_join(cold_plan.as_ref()).expect("cold plan must have a hash join");
    let (cold_build, _) = sides(cold_join);
    // The fill projects the variable-width `payload` from the target, whose
    // build size is unknown before reading, so the source is the build side
    // even while the cold seed makes the target look smaller.
    assert_eq!(
        (*cold_join.partition_mode(), *cold_join.join_type()),
        (PartitionMode::CollectLeft, JoinType::Left),
        "an unknown-size target must not be the build side:\n{cold_build}"
    );
    assert!(
        cold_build.contains("DataSourceExec") && !cold_build.contains("LanceRead"),
        "{cold_build}"
    );

    ds.scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let warm_plan = new_job().create_plan(materialized()).await.unwrap();
    let warm_join = find_hash_join(warm_plan.as_ref()).expect("warm plan must have a hash join");
    let (warm_build, warm_probe) = sides(warm_join);
    assert_eq!(
        (*warm_join.partition_mode(), *warm_join.join_type()),
        (PartitionMode::CollectLeft, JoinType::Left),
        "the measured width must make the source the smaller, collected side:\n{warm_build}"
    );
    assert!(
        warm_build.contains("DataSourceExec") && !warm_build.contains("LanceRead"),
        "the materialized source must be the build side:\n{warm_build}"
    );
    assert!(
        warm_probe.contains("LanceRead"),
        "the wide target must be the probe side:\n{warm_probe}"
    );
}

#[tokio::test]
async fn test_first_seen_native_source_matches_ordered_scanner() {
    let source_batch = record_batch!(
        ("key", UInt32, [2, 2, 3, 3, 5]),
        ("value", UInt32, [100, 200, 400, 500, 600])
    )
    .unwrap();
    let source = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(source_batch.clone())], source_batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let initial =
        record_batch!(("key", UInt32, [1, 2, 3]), ("value", UInt32, [10, 20, 30])).unwrap();
    let mut results = Vec::new();
    for native in [true, false] {
        let target = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(initial.clone())], initial.schema()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let job = crate::dataset::MergeInsertBuilder::try_new(target, vec!["key".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .source_dedupe_behavior(SourceDedupeBehavior::FirstSeen)
            .try_build()
            .unwrap();
        let (result, stats) = if native {
            job.execute_dataset(source.clone()).await.unwrap()
        } else {
            job.execute(source.scan().try_into_stream().await.unwrap().into())
                .await
                .unwrap()
        };
        assert_eq!(stats.num_skipped_duplicates, 2);
        let batch = result.scan().try_into_batch().await.unwrap();
        let keys = batch.column(0).as_primitive::<UInt32Type>();
        let values = batch.column(1).as_primitive::<UInt32Type>();
        let mut rows = keys
            .values()
            .iter()
            .zip(values.values())
            .map(|(&k, &v)| (k, v))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        results.push(rows);
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(results[0], vec![(1, 10), (2, 100), (3, 400), (5, 600)]);
}

/// `analyze_plan` is a diagnostic, so it has to report the plan the source it
/// was handed would actually run. The batches entry point must therefore not
/// fall back to the streaming plan: with the row counts used below the join
/// collects the materialized source and rewrites the join type, and a stream
/// gets neither. Which side wins is a size comparison, not a property of the
/// entry point; see the fixture comment.
#[tokio::test]
async fn test_analyze_plan_reports_the_given_source_shape() {
    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(64), BatchCount::from(1));
    let ds = Arc::new(Dataset::write(data, "memory://", None).await.unwrap());

    // The source covers the dataset's schema, so nothing is filled from the
    // target side. Two rows against the target's 64 keep the source smaller
    // in estimated bytes as well as row count, so the join collects it.
    let source = record_batch!(("key", UInt32, [1, 100]), ("value", UInt32, [999, 999])).unwrap();

    let new_job = || {
        crate::dataset::MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
            .unwrap()
            .when_matched(crate::dataset::WhenMatched::UpdateAll)
            .when_not_matched(crate::dataset::WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
    };

    let report = new_job()
        .analyze_plan_report_batches(vec![source.clone()])
        .await
        .unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
    assert_eq!(report.execution.error, None);
    assert!(
        report
            .execution
            .summary
            .all_times
            .contains_key("merge_write_time")
    );
    assert!(report.execution.pool_peak_reserved_bytes.is_some());
    assert_eq!(report.write_mode, MergeInsertWriteStrategy::RewriteRows);
    let stats = report.stats.unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);
    assert!(stats.bytes_written > 0);
    assert_eq!(report.fragments_touched, Some(1));
    assert!(report.execution.plan.contains("DataSourceExec"));
    assert_eq!(report.joins.len(), 1);
    assert!(matches!(
        report.joins[0].strategy,
        MergeInsertJoinStrategy::Hash(PartitionMode::CollectLeft)
    ));
    assert_eq!(report.joins[0].join_type, JoinType::Left);
    assert_eq!(ds.version().version, 1);
    assert_eq!(ds.count_rows(None).await.unwrap(), 64);

    let materialized = new_job()
        .analyze_plan_batches(vec![source.clone()])
        .await
        .unwrap();
    assert!(
        materialized.contains("DataSourceExec") && !materialized.contains("StreamingTableExec"),
        "materialized batches must be reported as an in-memory source:\n{materialized}"
    );
    assert!(
        materialized.contains("join_type=Left"),
        "collecting the source, which is the smaller side here, rewrites the join type:\n{materialized}"
    );

    // The provider entry is public too, and the batches entry is a thin wrapper
    // over it, so pin it directly rather than only through that wrapper.
    let provider: Arc<dyn TableProvider> = Arc::new(
        datafusion::datasource::MemTable::try_new(source.schema(), vec![vec![source.clone()]])
            .unwrap(),
    );
    let from_provider = new_job().analyze_plan_provider(provider).await.unwrap();
    assert!(
        from_provider.contains("DataSourceExec") && from_provider.contains("join_type=Left"),
        "a provider with exact statistics reports the same shape as its batches:\n{from_provider}"
    );

    let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
    let streaming = new_job()
        .analyze_plan(reader_to_stream(Box::new(reader)))
        .await
        .unwrap();
    assert!(
        streaming.contains("StreamingTableExec") && !streaming.contains("DataSourceExec"),
        "a stream must still be reported as a stream:\n{streaming}"
    );
    assert!(
        streaming.contains("join_type=Right"),
        "nothing is swapped without source statistics:\n{streaming}"
    );
}

#[tokio::test]
async fn test_fast_path_update_only() {
    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let data = data.into_reader_rows(RowCount::from(1024), BatchCount::from(32));

    // Create dataset with initial data
    let ds = Dataset::write(data, "memory://", None).await.unwrap();

    // Create update-only job (insert_not_matched = false)
    let merge_insert_job =
        crate::dataset::MergeInsertBuilder::try_new(Arc::new(ds), vec!["key".to_string()])
            .unwrap()
            .when_matched(crate::dataset::WhenMatched::UpdateAll)
            .when_not_matched(crate::dataset::WhenNotMatched::DoNothing)
            .try_build()
            .unwrap();

    // Create new data for update
    let new_data = lance_datagen::gen_batch()
        .with_seed(Seed::from(2))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let new_data = new_data.into_reader_rows(RowCount::from(512), BatchCount::from(16));
    let new_data_stream = reader_to_stream(Box::new(new_data));

    // This should use the fast path (execute_uncommitted_v2)
    let plan = merge_insert_job
        .create_plan(one_shot_provider(new_data_stream).unwrap())
        .await
        .unwrap();

    // The optimized plan should use Inner join instead of Right join since we're not
    // inserting unmatched rows.  The sentinel IS NOT NULL condition is folded away by
    // DataFusion because the sentinel is lit(true), so the CASE only checks _rowaddr.
    assert_plan_node_equals(
        plan,
        "MergeInsert: on=[key], when_matched=UpdateAll, when_not_matched=DoNothing, when_not_matched_by_source=Keep
  ProjectionExec: expr=[value@0 as value, key@1 as key, __merge_source_sentinel@2 as __merge_source_sentinel, _rowid@3 as _rowid, _rowaddr@4 as _rowaddr, CASE WHEN _rowaddr@4 IS NOT NULL THEN 1 ELSE 0 END as __action]
    HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(key@1, key@0)], projection=[value@0, key@1, __merge_source_sentinel@2, _rowid@4, _rowaddr@5]
      ProjectionExec: expr=[value@0 as value, key@1 as key, true as __merge_source_sentinel]
        StreamingTableExec: partition_sizes=1, projection=[value, key]
      CooperativeExec
        LanceRead: uri=..., projection=[key], num_fragments=1, range_before=None, range_after=None, row_id=true, row_addr=true, full_filter=--, refine_filter=--, dynamic_filter=[DynamicFilter [ empty ]]"
    ).await.unwrap();
}

#[tokio::test]
async fn test_fast_path_conditional_update() {
    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let data = data.into_reader_rows(RowCount::from(1024), BatchCount::from(32));

    // Create dataset with initial data
    let ds = Dataset::write(data, "memory://", None).await.unwrap();

    // Create conditional update job (WhenMatched::UpdateIf)
    let merge_insert_job =
        crate::dataset::MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["key".to_string()])
            .unwrap()
            .when_matched(crate::dataset::WhenMatched::update_if(&ds, "source.value > 20").unwrap())
            .when_not_matched(crate::dataset::WhenNotMatched::DoNothing)
            .try_build()
            .unwrap();

    // Create new data for conditional update
    let new_data = lance_datagen::gen_batch()
        .with_seed(Seed::from(2))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let new_data_reader = new_data.into_reader_rows(RowCount::from(512), BatchCount::from(16));
    let new_data_stream = reader_to_stream(Box::new(new_data_reader));

    let plan = merge_insert_job
        .create_plan(one_shot_provider(new_data_stream).unwrap())
        .await
        .unwrap();

    // The optimized plan should use Inner join and include the UpdateIf condition.
    // The sentinel IS NOT NULL condition is folded away (sentinel is lit(true)).
    assert_plan_node_equals(
        plan,
        "MergeInsert: on=[key], when_matched=UpdateIf(source.value > 20), when_not_matched=DoNothing, when_not_matched_by_source=Keep
  ProjectionExec: expr=[value@1 as value, key@2 as key, __merge_source_sentinel@3 as __merge_source_sentinel, _rowid@4 as _rowid, _rowaddr@5 as _rowaddr, CASE WHEN __common_expr_1@0 AND value@1 > 20 THEN 1 WHEN __common_expr_1@0 THEN 5 ELSE 0 END as __action]
    ProjectionExec: expr=[_rowaddr@0 IS NOT NULL as __common_expr_1, value@1 as value, key@2 as key, __merge_source_sentinel@3 as __merge_source_sentinel, _rowid@4 as _rowid, _rowaddr@0 as _rowaddr]
      HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(key@1, key@0)], projection=[_rowaddr@5, value@0, key@1, __merge_source_sentinel@2, _rowid@4]
        ProjectionExec: expr=[value@0 as value, key@1 as key, true as __merge_source_sentinel]
          StreamingTableExec: partition_sizes=1, projection=[value, key]
        CooperativeExec
          LanceRead: uri=..., projection=[key], num_fragments=1, range_before=None, range_after=None, row_id=true, row_addr=true, full_filter=--, refine_filter=--, dynamic_filter=[DynamicFilter [ empty ]]"
    ).await.unwrap();
}

/// Verifies that a default find-or-create merge insert
/// (`WhenMatched::DoNothing` + `WhenNotMatched::InsertAll`) is routed
/// through the v2 `FullSchemaMergeInsertExec` path rather than the legacy
/// `Merger`. See lance-format/lance#6441.
#[tokio::test]
async fn test_fast_path_find_or_create() {
    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let data = data.into_reader_rows(RowCount::from(1024), BatchCount::from(32));

    // Create dataset with initial data
    let ds = Dataset::write(data, "memory://", None).await.unwrap();

    // Default MergeInsertBuilder config is find-or-create:
    //   when_matched = DoNothing, when_not_matched = InsertAll.
    let merge_insert_job =
        crate::dataset::MergeInsertBuilder::try_new(Arc::new(ds), vec!["key".to_string()])
            .unwrap()
            .try_build()
            .unwrap();

    // Source data with a mix of already-present and new keys.
    let new_data = lance_datagen::gen_batch()
        .with_seed(Seed::from(2))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let new_data = new_data.into_reader_rows(RowCount::from(512), BatchCount::from(16));
    let new_data_stream = reader_to_stream(Box::new(new_data));

    // Should reach the v2 fast path (`create_plan` + FullSchemaMergeInsertExec).
    // Dropping to v1 here would return an error from create_plan instead.
    let plan = merge_insert_job
        .create_plan(one_shot_provider(new_data_stream).unwrap())
        .await
        .unwrap();

    // The join is Right because we keep unmatched source rows (InsertAll)
    // but discard unmatched target rows (DoNothing on when_matched,
    // Keep on when_not_matched_by_source). The CASE expression simplifies
    // to `_rowaddr IS NULL → Insert, else Nothing`.
    assert_plan_node_equals(
        plan,
        "MergeInsert: on=[key], when_matched=DoNothing, when_not_matched=InsertAll, when_not_matched_by_source=Keep
  ProjectionExec: expr=[value@0 as value, key@1 as key, __merge_source_sentinel@2 as __merge_source_sentinel, _rowid@3 as _rowid, _rowaddr@4 as _rowaddr, CASE WHEN _rowaddr@4 IS NULL THEN 2 ELSE 0 END as __action]
    HashJoinExec: mode=CollectLeft, join_type=Left, on=[(key@1, key@0)], projection=[value@0, key@1, __merge_source_sentinel@2, _rowid@4, _rowaddr@5]
      ProjectionExec: expr=[value@0 as value, key@1 as key, true as __merge_source_sentinel]
        StreamingTableExec: partition_sizes=1, projection=[value, key]
      CooperativeExec
        LanceRead: uri=..., projection=[key], num_fragments=1, range_before=None, range_after=None, row_id=true, row_addr=true, full_filter=--, refine_filter=--, dynamic_filter=[DynamicFilter [ empty ]]"
    )
    .await
    .unwrap();
}

/// Test case for Issue #5323: merge_insert should use the full schema path
/// when columns are provided in a different order than the dataset schema.
#[tokio::test]
async fn test_merge_insert_reordered_columns() {
    use arrow_array::record_batch;

    let initial_data = record_batch!(
        ("id", Int32, [1, 2, 3]),
        ("value", Float64, [1.1, 2.2, 3.3]),
        ("extra", Utf8, ["a", "b", "c"])
    )
    .unwrap();

    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial_data.clone())], initial_data.schema()),
        "memory://test_issue_5323",
        None,
    )
    .await
    .unwrap();

    // Source data with reordered columns: [extra, id, value] instead of [id, value, extra]
    let new_data = record_batch!(
        ("extra", Utf8, ["x", "y"]),
        ("id", Int32, [2, 4]), // id 2 exists, 4 is new
        ("value", Float64, [22.2, 44.4])
    )
    .unwrap();

    // Verify reordered columns can use the fast path
    let job = MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();
    assert!(
        job.plan_route(&new_data.schema()).await.unwrap().is_some(),
        "Reordered schema should be able to use fast path"
    );

    // Execute and verify data correctness
    let (merged_dataset, _) =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(new_data.clone())],
                new_data.schema(),
            )))
            .await
            .unwrap();

    let result = merged_dataset
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "id".to_string(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let expected = record_batch!(
        ("id", Int32, [1, 2, 3, 4]),
        ("value", Float64, [1.1, 22.2, 3.3, 44.4]),
        ("extra", Utf8, ["a", "x", "c", "y"])
    )
    .unwrap();

    assert_eq!(result, expected);
}

/// Test WhenMatched::Delete with full schema source data.
/// Source contains all columns (key, value, filterme) but we only use it to identify
/// rows to delete - no data is written back.
#[rstest::rstest]
#[tokio::test]
async fn test_when_matched_delete_full_schema(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
    #[values(true, false)] enable_stable_row_ids: bool,
) {
    let schema = create_test_schema();
    let test_uri = "memory://test_delete_full.lance";

    // Create dataset with keys 1-6 (value=1)
    let ds = create_test_dataset(test_uri, version, enable_stable_row_ids).await;

    // Source data has keys 4, 5, 6, 7, 8, 9 with full schema
    // Keys 4, 5, 6 match existing rows and should be deleted
    // Keys 7, 8, 9 don't match (and we're not inserting)
    let new_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![4, 5, 6, 7, 8, 9])),
            Arc::new(UInt32Array::from(vec![2, 2, 2, 2, 2, 2])),
            Arc::new(StringArray::from(vec!["A", "B", "C", "A", "B", "C"])),
        ],
    )
    .unwrap();

    let keys = vec!["key".to_string()];

    // First, verify the execution plan structure
    // Delete-only should use Inner join and only include key columns (optimization)
    // Action 3 = Delete
    let plan_job = MergeInsertBuilder::try_new(ds.clone(), keys.clone())
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();
    let plan_stream = reader_to_stream(Box::new(RecordBatchIterator::new(
        [Ok(new_batch.clone())],
        schema.clone(),
    )));
    let plan = plan_job
        .create_plan(one_shot_provider(plan_stream).unwrap())
        .await
        .unwrap();
    assert_plan_node_equals(
        plan,
        "DeleteOnlyMergeInsert: on=[key], when_matched=Delete, when_not_matched=DoNothing
  ...
    HashJoinExec: ...join_type=Inner...
      ...
      ...
        StreamingTableExec: partition_sizes=1, projection=[key]",
    )
    .await
    .unwrap();
    let job = MergeInsertBuilder::try_new(ds.clone(), keys)
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();

    let new_reader = Box::new(RecordBatchIterator::new([Ok(new_batch)], schema.clone()));
    let new_stream = reader_to_stream(new_reader);

    let (merged_dataset, merge_stats) = job.execute(new_stream).await.unwrap();

    // Should have deleted 3 rows (keys 4, 5, 6)
    assert_eq!(merge_stats.num_deleted_rows, 3);
    assert_eq!(merge_stats.num_inserted_rows, 0);
    assert_eq!(merge_stats.num_updated_rows, 0);

    // Verify remaining data - only keys 1, 2, 3 should remain
    let batches = merged_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let merged = concat_batches(&schema, &batches).unwrap();
    let mut remaining_keys: Vec<u32> = merged
        .column(0)
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    remaining_keys.sort();
    assert_eq!(remaining_keys, vec![1, 2, 3]);
}

#[tokio::test]
async fn test_delete_unmatched_targets_by_composite_key() {
    let integers = |values: &[Option<i32>]| {
        Arc::new(arrow_array::Int32Array::from(values.to_vec())) as ArrayRef
    };
    let target = RecordBatch::try_from_iter([
        (
            "a",
            integers(&[Some(1), Some(1), None, Some(2), Some(2), Some(1)]),
        ),
        (
            "b",
            integers(&[Some(1), Some(2), Some(1), None, Some(1), Some(1)]),
        ),
        (
            "payload",
            integers(&[Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)]),
        ),
    ])
    .unwrap();
    let source = RecordBatch::try_from_iter([
        ("a", integers(&[Some(1), Some(1), None, Some(2), Some(9)])),
        ("b", integers(&[Some(1), Some(1), Some(1), None, Some(9)])),
    ])
    .unwrap();
    for stable in [false, true] {
        let dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(target.clone())], target.schema()),
            &dir,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: stable,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut builder =
            MergeInsertBuilder::try_new(Arc::new(dataset), vec!["a".into(), "b".into()]).unwrap();
        let job = builder
            .when_matched(WhenMatched::DoNothing)
            .when_not_matched(WhenNotMatched::DoNothing)
            .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
            .try_build()
            .unwrap();
        let plan = job
            .explain_plan(Some(&source.schema()), false)
            .await
            .unwrap();
        assert!(
            plan.contains("Anti") && plan.contains("_rowaddr") && !plan.contains("payload"),
            "{plan}"
        );
        let (dataset, stats) = job.execute_batches(vec![source.clone()]).await.unwrap();
        assert_eq!(stats.num_deleted_rows, 4);
        let remaining = dataset.scan().try_into_batch().await.unwrap();
        let mut payload = remaining["payload"]
            .as_primitive::<Int32Type>()
            .values()
            .to_vec();
        payload.sort_unstable();
        assert_eq!(payload, [0, 5]);
    }
}

/// Test WhenMatched::Delete with ID-only source data (just key column).
/// This is the optimized bulk delete case where we only need key columns for matching.
#[rstest::rstest]
#[tokio::test]
async fn test_when_matched_delete_id_only(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
    #[values(true, false)] enable_stable_row_ids: bool,
) {
    let test_uri = "memory://test_delete_id_only.lance";

    // Create dataset with keys 1-6 (full schema: key, value, filterme)
    let ds = create_test_dataset(test_uri, version, enable_stable_row_ids).await;
    let id_only_schema = Arc::new(Schema::new(vec![Field::new("key", DataType::UInt32, true)]));
    let new_batch = RecordBatch::try_new(
        id_only_schema.clone(),
        vec![Arc::new(UInt32Array::from(vec![2, 4, 6]))], // Delete keys 2, 4, 6
    )
    .unwrap();

    let keys = vec!["key".to_string()];

    // ID-only delete should use Inner join with key-only projection
    // on=[(key@0, key@0)] because key is at position 0 in both target and source
    let plan_job = MergeInsertBuilder::try_new(ds.clone(), keys.clone())
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();
    let plan_stream = reader_to_stream(Box::new(RecordBatchIterator::new(
        [Ok(new_batch.clone())],
        id_only_schema.clone(),
    )));
    let plan = plan_job
        .create_plan(one_shot_provider(plan_stream).unwrap())
        .await
        .unwrap();
    assert_plan_node_equals(
        plan,
        "DeleteOnlyMergeInsert: on=[key], when_matched=Delete, when_not_matched=DoNothing
  ...
    HashJoinExec: ...join_type=Inner...
      ...
      ...
        StreamingTableExec: partition_sizes=1, projection=[key]",
    )
    .await
    .unwrap();
    let job = MergeInsertBuilder::try_new(ds.clone(), keys)
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();

    let new_reader = Box::new(RecordBatchIterator::new(
        [Ok(new_batch)],
        id_only_schema.clone(),
    ));
    let new_stream = reader_to_stream(new_reader);

    let (merged_dataset, merge_stats) = job.execute(new_stream).await.unwrap();

    // Should have deleted 3 rows (keys 2, 4, 6)
    assert_eq!(merge_stats.num_deleted_rows, 3);
    assert_eq!(merge_stats.num_inserted_rows, 0);
    assert_eq!(merge_stats.num_updated_rows, 0);

    // Verify remaining data - only keys 1, 3, 5 should remain
    let full_schema = create_test_schema();
    let batches = merged_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let merged = concat_batches(&full_schema, &batches).unwrap();
    let mut remaining_keys: Vec<u32> = merged
        .column(0)
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    remaining_keys.sort();
    assert_eq!(remaining_keys, vec![1, 3, 5]);
}

/// Test WhenMatched::Delete combined with WhenNotMatched::InsertAll.
/// This replaces existing matching rows with nothing (delete) while inserting new rows.
#[rstest::rstest]
#[tokio::test]
async fn test_when_matched_delete_with_insert(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
) {
    let schema = create_test_schema();
    let test_uri = "memory://test_delete_with_insert.lance";

    // Create dataset with keys 1-6
    let ds = create_test_dataset(test_uri, version, false).await;

    // Source has keys 4, 5, 6 (match - will be deleted) and 7, 8, 9 (new - will be inserted)
    let new_batch = create_new_batch(schema.clone());

    let keys = vec!["key".to_string()];

    // Delete + Insert should use Right join to see unmatched rows for insertion
    let plan_job = MergeInsertBuilder::try_new(ds.clone(), keys.clone())
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();
    let plan_stream = reader_to_stream(Box::new(RecordBatchIterator::new(
        [Ok(new_batch.clone())],
        schema.clone(),
    )));
    let plan = plan_job
        .create_plan(one_shot_provider(plan_stream).unwrap())
        .await
        .unwrap();
    assert_plan_node_equals(
        plan,
        "MergeInsert: on=[key], when_matched=Delete, when_not_matched=InsertAll, when_not_matched_by_source=Keep...THEN 2 WHEN...THEN 3 ELSE 0 END as __action]...projection=[key, value, filterme]"
    ).await.unwrap();

    // Delete matched rows, insert unmatched rows
    let job = MergeInsertBuilder::try_new(ds.clone(), keys)
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();

    let new_reader = Box::new(RecordBatchIterator::new([Ok(new_batch)], schema.clone()));
    let new_stream = reader_to_stream(new_reader);

    let (merged_dataset, merge_stats) = job.execute(new_stream).await.unwrap();

    // Deleted 3 (keys 4, 5, 6), inserted 3 (keys 7, 8, 9)
    assert_eq!(merge_stats.num_deleted_rows, 3);
    assert_eq!(merge_stats.num_inserted_rows, 3);
    assert_eq!(merge_stats.num_updated_rows, 0);

    // Verify: keys 1, 2, 3 (original, not matched), 7, 8, 9 (new inserts)
    let batches = merged_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let merged = concat_batches(&schema, &batches).unwrap();
    let mut remaining_keys: Vec<u32> = merged
        .column(0)
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    remaining_keys.sort();
    assert_eq!(remaining_keys, vec![1, 2, 3, 7, 8, 9]);

    // Verify values: keys 1, 2, 3 have value=1 (original), keys 7, 8, 9 have value=2 (new)
    let keyvals: Vec<(u32, u32)> = merged
        .column(0)
        .as_primitive::<UInt32Type>()
        .values()
        .iter()
        .zip(
            merged
                .column(1)
                .as_primitive::<UInt32Type>()
                .values()
                .iter(),
        )
        .map(|(&k, &v)| (k, v))
        .collect();

    for (key, value) in keyvals {
        if key <= 3 {
            assert_eq!(value, 1, "Original keys should have value=1");
        } else {
            assert_eq!(value, 2, "New keys should have value=2");
        }
    }
}

/// Test WhenMatched::Delete when source data has no matching keys.
/// This should result in zero deletes and the dataset remains unchanged.
#[rstest::rstest]
#[tokio::test]
async fn test_when_matched_delete_no_matches(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
) {
    let schema = create_test_schema();
    let test_uri = "memory://test_delete_no_matches.lance";

    // Create dataset with keys 1-6
    let ds = create_test_dataset(test_uri, version, false).await;

    // Source data has keys 100, 200, 300 - none match existing keys 1-6
    let non_matching_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![100, 200, 300])),
            Arc::new(UInt32Array::from(vec![10, 20, 30])),
            Arc::new(StringArray::from(vec!["X", "Y", "Z"])),
        ],
    )
    .unwrap();

    let keys = vec!["key".to_string()];

    // Even with no matches, the plan structure should be the same
    let plan_job = MergeInsertBuilder::try_new(ds.clone(), keys.clone())
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();
    let plan_stream = reader_to_stream(Box::new(RecordBatchIterator::new(
        [Ok(non_matching_batch.clone())],
        schema.clone(),
    )));
    let plan = plan_job
        .create_plan(one_shot_provider(plan_stream).unwrap())
        .await
        .unwrap();
    assert_plan_node_equals(
        plan,
        "DeleteOnlyMergeInsert: on=[key], when_matched=Delete, when_not_matched=DoNothing
  ...
    HashJoinExec: ...join_type=Inner...
      ...
      ...
        StreamingTableExec: partition_sizes=1, projection=[key]",
    )
    .await
    .unwrap();
    let job = MergeInsertBuilder::try_new(ds.clone(), keys)
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();

    let new_reader = Box::new(RecordBatchIterator::new(
        [Ok(non_matching_batch)],
        schema.clone(),
    ));
    let new_stream = reader_to_stream(new_reader);

    let (merged_dataset, merge_stats) = job.execute(new_stream).await.unwrap();

    // Should have deleted 0 rows since no keys matched
    assert_eq!(merge_stats.num_deleted_rows, 0);
    assert_eq!(merge_stats.num_inserted_rows, 0);
    assert_eq!(merge_stats.num_updated_rows, 0);

    // Verify all original data remains unchanged - keys 1-6 should all still be present
    let batches = merged_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let merged = concat_batches(&schema, &batches).unwrap();
    let mut remaining_keys: Vec<u32> = merged
        .column(0)
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();
    remaining_keys.sort();
    assert_eq!(remaining_keys, vec![1, 2, 3, 4, 5, 6]);
}

/// Test that the planner builds the delete-only exec exactly for the merges whose
/// route resolves to `MergeInsertWriteStrategy::DeleteOnly`:
/// - when_matched = Delete, no inserts, delete_not_matched_by_source = Keep
/// - when_matched = DoNothing, no inserts, delete_not_matched_by_source = Delete
///
/// This test iterates through all valid combinations of WhenMatched, WhenNotMatched,
/// and WhenNotMatchedBySource; `route::tests` covers the decision itself.
#[tokio::test]
async fn test_is_delete_only() {
    use itertools::iproduct;

    // All variants to test (excluding UpdateIf and DeleteIf because they require expressions)
    let when_matched_variants = [
        WhenMatched::UpdateAll,
        WhenMatched::DoNothing,
        WhenMatched::Fail,
        WhenMatched::Delete,
    ];
    let when_not_matched_variants = [WhenNotMatched::InsertAll, WhenNotMatched::DoNothing];
    let when_not_matched_by_source_variants =
        [WhenNotMatchedBySource::Keep, WhenNotMatchedBySource::Delete];

    let schema = create_test_schema();

    for (idx, (when_matched, when_not_matched, when_not_matched_by_source)) in iproduct!(
        when_matched_variants.iter().cloned(),
        when_not_matched_variants.iter().cloned(),
        when_not_matched_by_source_variants.iter().cloned()
    )
    .enumerate()
    {
        // Check if this is a valid (non-no-op) combination, since this would fail try_build()
        let is_no_op = matches!(when_matched, WhenMatched::DoNothing | WhenMatched::Fail)
            && matches!(when_not_matched, WhenNotMatched::DoNothing)
            && matches!(when_not_matched_by_source, WhenNotMatchedBySource::Keep);
        if is_no_op {
            continue;
        }

        let test_uri = format!("memory://test_is_delete_only_{}.lance", idx);
        let ds = create_test_dataset(&test_uri, LanceFileVersion::V2_0, false).await;

        let new_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![4, 5, 6])),
                Arc::new(UInt32Array::from(vec![2, 2, 2])),
                Arc::new(StringArray::from(vec!["A", "B", "C"])),
            ],
        )
        .unwrap();

        let keys = vec!["key".to_string()];

        let mut builder = MergeInsertBuilder::try_new(ds.clone(), keys).unwrap();
        builder
            .when_matched(when_matched.clone())
            .when_not_matched(when_not_matched.clone())
            .when_not_matched_by_source(when_not_matched_by_source.clone());

        let job = builder.try_build().unwrap();

        let plan_stream = reader_to_stream(Box::new(RecordBatchIterator::new(
            [Ok(new_batch)],
            schema.clone(),
        )));
        let plan = job
            .create_plan(one_shot_provider(plan_stream).unwrap())
            .await
            .unwrap();

        let plan_str = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();

        let expected_delete_only = matches!(when_not_matched, WhenNotMatched::DoNothing)
            && matches!(
                (&when_matched, &when_not_matched_by_source),
                (WhenMatched::Delete, WhenNotMatchedBySource::Keep)
                    | (WhenMatched::DoNothing, WhenNotMatchedBySource::Delete)
            );

        if expected_delete_only {
            assert!(
                plan_str.contains("DeleteOnlyMergeInsert"),
                "Expected DeleteOnlyMergeInsert for ({:?}, {:?}, {:?}), but got:\n{}",
                when_matched,
                when_not_matched,
                when_not_matched_by_source,
                plan_str
            );
        } else {
            assert!(
                plan_str.contains("MergeInsert:") && !plan_str.contains("DeleteOnlyMergeInsert"),
                "Expected MergeInsert (not DeleteOnlyMergeInsert) for ({:?}, {:?}, {:?}), but got:\n{}",
                when_matched,
                when_not_matched,
                when_not_matched_by_source,
                plan_str
            );
        }
    }
}

/// Tests that apply_deletions correctly handles an error when applying the row deletions.
#[tokio::test]
async fn test_apply_deletions_invalid_row_address() {
    use roaring::RoaringTreemap;

    let test_uri = "memory://test_apply_deletions_error.lance";

    // Create a dataset with 2 fragments, each with 3 rows
    let ds = create_test_dataset(test_uri, LanceFileVersion::V2_0, false).await;
    let fragment_id = ds.get_fragments()[0].id() as u32;

    // Create row addresses with invalid row offsets for this fragment
    // Row address format: high 32 bits = fragment_id, low 32 bits = row_offset
    // Each fragment has only 3 rows (offsets 0, 1, 2).
    //
    // extend_deletions rejects any row offset >= physical_rows.
    let mut invalid_row_addrs = RoaringTreemap::new();
    let base = (fragment_id as u64) << 32;
    // Add 4 deletions: rows 10, 11, 12, 13 (all invalid since only rows 0-2 exist)
    for row_offset in 10..14u64 {
        invalid_row_addrs.insert(base | row_offset);
    }

    let result =
        lance_table_runtime::write::apply_deletions(ds.table_view(), &invalid_row_addrs).await;

    assert!(result.is_err(), "Expected error for invalid row addresses");
    let err = result.unwrap_err();
    assert!(
        err.to_string()
            .contains("Deletion vector includes rows that aren't in the fragment"),
        "Expected 'rows that aren't in the fragment' error, got: {}",
        err
    );
}

fn id_value_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("value", DataType::UInt32, false),
    ]))
}

fn collect_exact_row_counts(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<usize>) {
    if let Ok(stats) = StatisticsContext::new().compute(plan.as_ref(), &StatisticsArgs::new())
        && let datafusion::common::stats::Precision::Exact(n) = stats.num_rows
    {
        out.push(n);
    }
    for child in plan.children() {
        collect_exact_row_counts(child, out);
    }
}

/// Use case 3: planning against the provider exposes its exact source
/// statistics to the optimizer.
#[tokio::test]
async fn test_merge_insert_source_statistics_in_plan() {
    let schema = id_value_schema();
    let target_rows = 1000u32;
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from_iter_values(0..target_rows)),
            Arc::new(UInt32Array::from_iter_values(std::iter::repeat_n(
                0,
                target_rows as usize,
            ))),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        InsertBuilder::new("memory://")
            .execute(vec![initial])
            .await
            .unwrap(),
    );

    // A small source whose exact row count is distinct from the target's.
    let source_rows = 10usize;
    let new_data = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from_iter_values(0..source_rows as u32)),
            Arc::new(UInt32Array::from_iter_values(std::iter::repeat_n(
                1,
                source_rows,
            ))),
        ],
    )
    .unwrap();
    let provider: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(schema.clone(), vec![vec![new_data]]).unwrap());

    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap();

    // The provider's exact row count reaches the plan's statistics.
    let plan = job.create_plan(provider).await.unwrap();
    let mut row_counts = Vec::new();
    collect_exact_row_counts(&plan, &mut row_counts);
    assert!(
        row_counts.contains(&source_rows),
        "source provider's exact row count ({source_rows}) should reach the plan; got {row_counts:?}"
    );
}

fn list_dataset_files(base_dir: &str) -> Vec<std::path::PathBuf> {
    fn walk(dir: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, files);
            } else {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(std::path::Path::new(base_dir), &mut files);
    files.sort();
    files
}

/// `analyze_plan` executes the merge without committing it, so every file
/// the execution wrote is unreferenced and must be removed afterwards.
/// Each case drives a different write node: the full-schema upsert writes a
/// new fragment plus deletion files, the in-place update writes a patch
/// file onto existing fragments, and the delete-only path writes only
/// deletion files.
#[derive(Debug, Clone, Copy)]
enum AnalyzedWriteNode {
    FullSchema,
    InPlace,
    DeleteOnly,
}

#[rstest::rstest]
#[case::full_schema_upsert(AnalyzedWriteNode::FullSchema)]
#[case::in_place_update(AnalyzedWriteNode::InPlace)]
#[case::delete_only(AnalyzedWriteNode::DeleteOnly)]
#[tokio::test]
async fn test_analyze_plan_removes_written_files(
    #[case] write_node: AnalyzedWriteNode,
    #[values(false, true)] structured: bool,
) {
    let tempdir = TempStrDir::default();
    let data = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("other", array::cycle_utf8_literals(&["a", "b"]))
        .into_reader_rows(RowCount::from(4), BatchCount::from(2));
    let write_params = WriteParams {
        max_rows_per_file: 4,
        ..Default::default()
    };
    let dataset = Arc::new(
        Dataset::write(data, &tempdir, Some(write_params))
            .await
            .unwrap(),
    );
    assert_eq!(dataset.get_fragments().len(), 2);
    let files_before = list_dataset_files(&tempdir);

    // Keys 1 and 5 hit both fragments; key 100 is new.
    let builder = || MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_string()]).unwrap();
    let (job, source, expected_node) = match write_node {
        AnalyzedWriteNode::FullSchema => (
            builder()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::InsertAll)
                .try_build()
                .unwrap(),
            record_batch!(
                ("key", UInt32, [1, 5, 100]),
                ("value", UInt32, [10, 50, 1000]),
                ("other", Utf8, ["x", "y", "z"])
            )
            .unwrap(),
            "MergeInsert:",
        ),
        AnalyzedWriteNode::InPlace => (
            builder()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .write_mode(MergeInsertWriteMode::RewriteColumns)
                .try_build()
                .unwrap(),
            record_batch!(("key", UInt32, [1, 5]), ("value", UInt32, [10, 50])).unwrap(),
            "InPlaceMergeInsert:",
        ),
        AnalyzedWriteNode::DeleteOnly => (
            builder()
                .when_matched(WhenMatched::Delete)
                .when_not_matched(WhenNotMatched::DoNothing)
                .try_build()
                .unwrap(),
            record_batch!(("key", UInt32, [1, 5])).unwrap(),
            "DeleteOnlyMergeInsert:",
        ),
    };

    let analysis = if structured {
        let report = job.analyze_plan_report_batches(vec![source]).await.unwrap();
        assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
        assert_eq!(report.fragments_touched, Some(2));
        assert!(report.stats.is_some());
        assert_eq!(
            report.write_mode,
            match write_node {
                AnalyzedWriteNode::FullSchema => MergeInsertWriteStrategy::RewriteRows,
                AnalyzedWriteNode::InPlace => MergeInsertWriteStrategy::RewriteColumns,
                AnalyzedWriteNode::DeleteOnly => MergeInsertWriteStrategy::DeleteOnly,
            }
        );
        report.execution.plan
    } else {
        job.analyze_plan_batches(vec![source]).await.unwrap()
    };
    assert!(
        analysis.trim_start().starts_with(expected_node),
        "expected the {expected_node} write node:\n{analysis}"
    );

    assert_eq!(list_dataset_files(&tempdir), files_before);
    let mut dataset = (*dataset).clone();
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version().version, 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 8);
}

/// The merge shape exercised by the blob-payload cleanup cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlobAnalysisMerge {
    FullSchemaUpsert,
    PartialIndexedInsert,
}

/// With managed blobs enabled, Blob v2 payloads above the inline threshold
/// live in their own `_blobs/<uuid>.blob` objects rather than beside the
/// data file, so removing the analyzed data files alone leaves them behind. Repeated
/// analyses must not accumulate those objects, and the committed blobs the
/// target rows still reference must stay readable.
#[rstest::rstest]
#[case::packed_text(65 * 1024, false, false, BlobAnalysisMerge::FullSchemaUpsert)]
#[case::packed_report(65 * 1024, true, false, BlobAnalysisMerge::FullSchemaUpsert)]
#[case::packed_indexed(65 * 1024, true, true, BlobAnalysisMerge::FullSchemaUpsert)]
#[case::packed_partial_indexed_report(65 * 1024, true, true, BlobAnalysisMerge::PartialIndexedInsert)]
#[case::dedicated_text(4 * 1024 * 1024 + 1, false, false, BlobAnalysisMerge::FullSchemaUpsert)]
#[case::dedicated_report(4 * 1024 * 1024 + 1, true, false, BlobAnalysisMerge::FullSchemaUpsert)]
#[case::dedicated_indexed(4 * 1024 * 1024 + 1, true, true, BlobAnalysisMerge::FullSchemaUpsert)]
#[case::dedicated_partial_indexed_report(
    4 * 1024 * 1024 + 1,
    true,
    true,
    BlobAnalysisMerge::PartialIndexedInsert
)]
#[tokio::test]
async fn test_analyze_plan_removes_written_blob_payloads(
    #[case] payload_size: usize,
    #[case] structured: bool,
    #[case] indexed: bool,
    #[case] merge: BlobAnalysisMerge,
) {
    let tempdir = TempStrDir::default();
    let target_schema = Arc::new(crate::dataset::blob::test_util::managed_blob_schema(
        match merge {
            BlobAnalysisMerge::FullSchemaUpsert => vec![
                Field::new("id", DataType::Int64, true),
                crate::blob_field("payload", true),
            ],
            BlobAnalysisMerge::PartialIndexedInsert => vec![
                Field::new("id", DataType::Int64, true),
                crate::blob_field("payload", true),
                Field::new("note", DataType::Utf8, true),
            ],
        },
    ));
    let source_schema = Arc::new(crate::dataset::blob::test_util::managed_blob_schema(vec![
        Field::new("id", DataType::Int64, true),
        crate::blob_field("payload", true),
    ]));
    let make_batch = |schema: &Arc<Schema>, ids: Vec<i64>, value: u8| {
        let row_count = ids.len();
        let payload = vec![value; payload_size];
        let mut blobs = crate::BlobArrayBuilder::new(row_count);
        for _ in 0..row_count {
            blobs.push_bytes(&payload).unwrap();
        }
        let mut columns: Vec<ArrayRef> =
            vec![Arc::new(Int64Array::from(ids)), blobs.finish().unwrap()];
        if schema.column_with_name("note").is_some() {
            columns.push(Arc::new(StringArray::from(vec!["target"; row_count])) as ArrayRef);
        }
        RecordBatch::try_new(schema.clone(), columns).unwrap()
    };
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(make_batch(&target_schema, vec![0, 1], 1))],
                target_schema.clone(),
            ),
            &tempdir,
            Some(WriteParams {
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    assert_eq!(dataset.get_fragments().len(), 2);
    let mut dataset = Arc::unwrap_or_clone(dataset);
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let dataset = Arc::new(dataset);
    let version = dataset.version().version;
    let files_before = list_dataset_files(&tempdir);
    let blobs_dir = std::path::Path::new(tempdir.as_ref() as &str).join("_blobs");
    assert!(
        files_before.iter().any(|path| path.starts_with(&blobs_dir)),
        "the fixture must store its payloads as managed objects: {files_before:?}"
    );

    let mut builder = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()]).unwrap();
    let job = match merge {
        BlobAnalysisMerge::FullSchemaUpsert => builder
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll),
        BlobAnalysisMerge::PartialIndexedInsert => builder
            .when_matched(WhenMatched::DoNothing)
            .when_not_matched(WhenNotMatched::InsertAll),
    }
    .try_build()
    .unwrap();
    for _ in 0..2 {
        let batch = match merge {
            BlobAnalysisMerge::FullSchemaUpsert => make_batch(&target_schema, vec![0, 2], 2),
            BlobAnalysisMerge::PartialIndexedInsert => make_batch(&source_schema, vec![2], 2),
        };
        let analysis = if structured {
            let report = job.analyze_plan_report_batches(vec![batch]).await.unwrap();
            assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
            assert_eq!(report.index_used, Some(indexed));
            if merge == BlobAnalysisMerge::PartialIndexedInsert {
                assert_eq!(report.join_index_segments, Some(1));
                assert_eq!(report.fragments_touched, Some(0));
                let stats = report.stats.as_ref().unwrap();
                assert_eq!(stats.num_updated_rows, 0);
                assert_eq!(stats.num_inserted_rows, 1);
                assert_eq!(report.write_mode, MergeInsertWriteStrategy::RewriteRows);
            }
            report.execution.plan
        } else {
            job.analyze_plan_batches(vec![batch]).await.unwrap()
        };
        // A full-schema indexed upsert joins through the index on the v2
        // plan; only the partial-source insert runs indexed subplans.
        let legacy_indexed = indexed && merge == BlobAnalysisMerge::PartialIndexedInsert;
        assert!(
            analysis.trim_start().starts_with(if legacy_indexed {
                "Subplan "
            } else {
                "MergeInsert:"
            }),
            "expected the full-schema write node:\n{analysis}"
        );
        if indexed && !legacy_indexed {
            assert!(analysis.contains("IndexJoin"), "{analysis}");
        }
    }

    assert_eq!(list_dataset_files(&tempdir), files_before);
    assert_eq!(dataset.version().version, version);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    for blob in dataset
        .take_blobs_by_indices(&[0, 1], "payload")
        .await
        .unwrap()
    {
        assert_eq!(
            blob.unwrap().read().await.unwrap().as_ref(),
            vec![1; payload_size]
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum PartialIndexedAnalysisCase {
    InsertOnly,
    Mixed,
    NoOp,
}

/// The indexed partial-schema path always persists `RewriteColumns` for the
/// transaction, but an insert-only execution updates no fragment. The report
/// must name the sink that actually ran without changing the transaction.
#[rstest::rstest]
#[case::insert_only(
    PartialIndexedAnalysisCase::InsertOnly,
    MergeInsertWriteStrategy::RewriteRows,
    0,
    1,
    0
)]
#[case::mixed(
    PartialIndexedAnalysisCase::Mixed,
    MergeInsertWriteStrategy::RewriteColumns,
    1,
    1,
    1
)]
#[case::noop(
    PartialIndexedAnalysisCase::NoOp,
    MergeInsertWriteStrategy::RewriteColumns,
    0,
    0,
    0
)]
#[tokio::test]
async fn test_analyze_plan_reports_partial_indexed_write_strategy(
    #[case] case: PartialIndexedAnalysisCase,
    #[case] expected_mode: MergeInsertWriteStrategy,
    #[case] expected_updated: u64,
    #[case] expected_inserted: u64,
    #[case] expected_touched: usize,
) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("value", DataType::Int64, true),
        Field::new("note", DataType::Utf8, true),
    ]));
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![0, 1])),
            Arc::new(Int64Array::from(vec![10, 20])),
            Arc::new(StringArray::from(vec!["a", "b"])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(target)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let version = dataset.version().version;
    let source = match case {
        PartialIndexedAnalysisCase::InsertOnly => {
            record_batch!(("id", Int64, [2]), ("value", Int64, [30])).unwrap()
        }
        PartialIndexedAnalysisCase::Mixed | PartialIndexedAnalysisCase::NoOp => {
            record_batch!(("id", Int64, [0, 2]), ("value", Int64, [100, 30])).unwrap()
        }
    };
    let source = match case {
        PartialIndexedAnalysisCase::NoOp => source.slice(0, 1),
        _ => source,
    };
    let mut builder = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()]).unwrap();
    let job = match case {
        PartialIndexedAnalysisCase::Mixed => builder
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll),
        PartialIndexedAnalysisCase::InsertOnly | PartialIndexedAnalysisCase::NoOp => builder
            .when_matched(WhenMatched::DoNothing)
            .when_not_matched(WhenNotMatched::InsertAll),
    }
    .try_build()
    .unwrap();

    let report = job
        .analyze_plan_report_batches(vec![source.clone()])
        .await
        .unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
    assert_eq!(report.index_used, Some(true));
    assert_eq!(report.join_index_segments, Some(1));
    assert_eq!(report.write_mode, expected_mode);
    assert_eq!(report.fragments_touched, Some(expected_touched));
    let stats = report.stats.unwrap();
    assert_eq!(stats.num_updated_rows, expected_updated);
    assert_eq!(stats.num_inserted_rows, expected_inserted);
    assert_eq!(dataset.version().version, version);

    let (executed, stats) = job.execute_batches(vec![source]).await.unwrap();
    assert_eq!(stats.num_updated_rows, expected_updated);
    assert_eq!(stats.num_inserted_rows, expected_inserted);
    assert_eq!(
        executed.count_rows(None).await.unwrap(),
        2 + expected_inserted as usize
    );
}

#[rstest::rstest]
#[tokio::test]
async fn test_structured_merge_subplans(
    #[values(false, true)] indexed: bool,
    #[values(false, true)] streaming: bool,
) {
    if run_trace_test_in_child() {
        return;
    }
    let directory = TempStrDir::default();
    let data = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("other", array::cycle_utf8_literals(&["a", "b"]))
        .into_reader_rows(RowCount::from(3), BatchCount::from(2));
    let mut dataset = Dataset::write(
        data,
        &directory,
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["key"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let dataset = Arc::new(dataset);
    let before = dataset.scan().try_into_batch().await.unwrap();
    let version = dataset.version().version;
    let files = list_dataset_files(&directory);
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .source_dedupe_behavior(SourceDedupeBehavior::FirstSeen)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap();
    let source =
        record_batch!(("key", UInt32, [1, 1, 4]), ("value", UInt32, [99, 88, 44])).unwrap();
    let trace_dir = TempStrDir::default();
    let trace_path = std::path::Path::new(trace_dir.as_ref()).join("analysis.log");
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::NEW)
        .with_writer(std::fs::File::create(&trace_path).unwrap())
        .finish();
    let report = tracing::instrument::WithSubscriber::with_subscriber(
        async {
            if streaming {
                job.analyze_plan_report(reader_to_stream(Box::new(RecordBatchIterator::new(
                    [Ok(source.clone())],
                    source.schema(),
                ))))
                .await
                .unwrap()
            } else {
                job.analyze_plan_report_batches(vec![source.clone()])
                    .await
                    .unwrap()
            }
        },
        subscriber,
    )
    .await;
    let trace = std::fs::read_to_string(trace_path).unwrap();
    assert!(trace.contains(&format!("operation_id={}", report.operation_id)));
    assert!(trace.lines().any(|line| {
        line.contains("merge_analysis_subplan")
            && line.contains(&format!("operation_id={}", report.operation_id))
    }));
    assert_eq!(
        report.execution.outcome,
        ExecutionOutcome::Complete,
        "{:?}",
        report.execution.error
    );
    assert_eq!(report.index_used, Some(indexed));
    assert_eq!(report.join_index_segments, Some(usize::from(indexed)));
    assert_eq!(report.stats.as_ref().unwrap().num_updated_rows, 2);
    assert_eq!(report.stats.as_ref().unwrap().num_skipped_duplicates, 1);
    assert!(report.stats.as_ref().unwrap().bytes_written > 0);
    assert_eq!(report.fragments_touched, Some(2));
    assert!(report.replay_spills.bytes_written > 0);
    assert!(report.replay_spills.bytes_read > 0);
    assert!(report.scratch_spills.is_none());
    assert!(report.join_duration.is_some());
    assert_eq!(
        report.mapped_target_rows,
        if indexed { Some(2) } else { None }
    );
    assert!(
        report
            .subplans
            .iter()
            .any(|plan| plan.purpose == "fragment_update_sort")
    );
    let mut ids = report
        .subplans
        .iter()
        .map(|plan| plan.id)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), report.subplans.len());
    let counted: usize = report
        .subplans
        .iter()
        .map(|plan| plan.execution.summary.spilled_bytes().unwrap_or(0))
        .sum();
    assert_eq!(
        report.operator_spills.bytes_written,
        report.execution.summary.spilled_bytes().unwrap_or(0) + counted
    );
    let wire = crate::pb::MergeAnalysisReport::decode(report.to_bytes().as_slice()).unwrap();
    assert_eq!(wire.join_index_segments, Some(u64::from(indexed)));
    assert_eq!(wire.scratch_spills, None);
    assert_eq!(wire.subplans.len(), report.subplans.len());
    assert_eq!(dataset.version().version, version);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
    assert_eq!(list_dataset_files(&directory), files);
    let (updated, stats) = job.execute_batches(vec![source]).await.unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    let result = updated
        .scan()
        .filter("key = 1")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result["value"].as_primitive::<UInt32Type>().value(0), 99);
}

#[tokio::test]
async fn test_structured_merge_replay_quota_failure() {
    if run_trace_test_in_child() {
        return;
    }
    let data = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("other", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(2), BatchCount::from(2));
    let dataset = Arc::new(
        Dataset::write(
            data,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let before = dataset.scan().try_into_batch().await.unwrap();
    let mut job = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap();
    // The source must omit a non-key column to use column rewriting.
    let data = record_batch!(("key", UInt32, [1]), ("value", UInt32, [10])).unwrap();
    job.spill_execution_options.max_temp_directory_size = Some(1);
    let trace_dir = TempStrDir::default();
    let trace_path = std::path::Path::new(trace_dir.as_ref()).join("failed-analysis.log");
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::NEW)
        .with_writer(std::fs::File::create(&trace_path).unwrap())
        .finish();
    let report = tracing::instrument::WithSubscriber::with_subscriber(
        job.analyze_plan_report_batches(vec![data]),
        subscriber,
    )
    .await
    .unwrap();
    assert_eq!(report.execution.outcome, ExecutionOutcome::Failed);
    assert!(
        std::fs::read_to_string(trace_path)
            .unwrap()
            .contains(&format!("operation_id={}", report.operation_id))
    );
    assert!(report.execution.error.as_ref().unwrap().contains("limit"));
    assert!(report.stats.is_none());
    assert!(report.fragments_touched.is_none());
    assert!(report.replay_spills.spill_count > 0);
    assert_eq!(dataset.version().version, 1);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
}

// Other tests install global subscribers and change tracing callsite interest.
// Run each capture assertion in a fresh process without weakening its checks.
fn run_trace_test_in_child() -> bool {
    if std::env::var_os("LANCE_MERGE_TRACE_TEST_CHILD").is_some() {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            std::thread::current().name().unwrap(),
            "--nocapture",
        ])
        .env("LANCE_MERGE_TRACE_TEST_CHILD", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "isolated trace test failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[tokio::test]
async fn test_concurrent_merge_analysis_scopes() {
    let data = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .col("other", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(2), BatchCount::from(2));
    let dataset = Arc::new(
        Dataset::write(
            data,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap();
    let source = record_batch!(("key", UInt32, [1, 3]), ("value", UInt32, [99, 44])).unwrap();
    let baseline = job
        .analyze_plan_report_batches(vec![source.clone()])
        .await
        .unwrap();
    let (first, second) = tokio::join!(
        job.analyze_plan_report_batches(vec![source.clone()]),
        job.analyze_plan_report_batches(vec![source])
    );
    let (first, second) = (first.unwrap(), second.unwrap());
    assert_ne!(first.operation_id, second.operation_id);
    for report in [first, second] {
        assert_eq!(report.execution.outcome, ExecutionOutcome::Complete);
        assert_eq!(
            report.replay_spills.bytes_written,
            baseline.replay_spills.bytes_written
        );
        assert_eq!(
            report.replay_spills.spill_count,
            baseline.replay_spills.spill_count
        );
        assert_eq!(report.stats.unwrap().num_updated_rows, 2);
        assert!(report.execution.pool_peak_reserved_bytes.is_some());
    }
    assert_eq!(dataset.version().version, 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 4);
}

/// Row counts are live: a merge that fails partway reports the rows it applied.
#[rstest::rstest]
#[case::rewrite_rows(
    WhenMatched::UpdateAll,
    false,
    "FullSchemaMergeInsertExec",
    "num_updated_rows"
)]
#[case::patch_columns(
    WhenMatched::UpdateAll,
    true,
    "InPlaceMergeInsertExec",
    "num_updated_rows"
)]
#[case::delete_only(
    WhenMatched::Delete,
    false,
    "DeleteOnlyMergeInsertExec",
    "num_deleted_rows"
)]
#[tokio::test]
async fn test_failed_analysis_reports_partial_row_counts(
    #[case] when_matched: WhenMatched,
    #[case] rewrite_columns: bool,
    #[case] node: &str,
    #[case] metric_name: &str,
) {
    let target = record_batch!(
        ("key", UInt32, [1, 2]),
        ("value", UInt32, [10, 20]),
        ("other", UInt32, [5, 6])
    )
    .unwrap();
    let dataset = Arc::new(
        InsertBuilder::new("memory://")
            .execute(vec![target])
            .await
            .unwrap(),
    );
    // The second match of key 1 fails the merge after the first was applied.
    let mut source = record_batch!(
        ("key", UInt32, [1, 1]),
        ("value", UInt32, [100, 200]),
        ("other", UInt32, [7, 8])
    )
    .unwrap();
    let mut builder = MergeInsertBuilder::try_new(dataset, vec!["key".to_owned()]).unwrap();
    builder
        .when_matched(when_matched)
        .when_not_matched(WhenNotMatched::DoNothing);
    if rewrite_columns {
        source = source.project(&[0, 1]).unwrap();
        builder.write_mode(MergeInsertWriteMode::RewriteColumns);
    }
    let job = builder.try_build().unwrap();

    let report = job.analyze_plan_report_batches(vec![source]).await.unwrap();

    assert_eq!(report.execution.outcome, ExecutionOutcome::Failed);
    let error = report.execution.error.as_ref().unwrap();
    assert!(error.contains("Ambiguous merge insert"), "{error}");
    let operator = report
        .execution
        .operators
        .iter()
        .find(|operator| operator.name == node)
        .unwrap_or_else(|| panic!("no {node} in {:?}", report.execution.operators));
    let counts = operator
        .metrics
        .iter()
        .filter(|metric| metric.name == metric_name)
        .map(|metric| &metric.value)
        .collect::<Vec<_>>();
    assert_eq!(
        counts,
        vec![&lance_datafusion::exec::ExecutionMetricValue::Count(1)]
    );
}

#[tokio::test]
async fn test_structured_analysis_failure_after_writing() {
    #[derive(Debug, Default)]
    struct FailAfterFile {
        completed: AtomicU32,
    }
    #[lance_derive::async_trait]
    impl crate::dataset::progress::WriteFragmentProgress for FailAfterFile {
        async fn begin(&self, _: &Fragment) -> Result<()> {
            if self.completed.load(Ordering::Relaxed) > 0 {
                Err(Error::io("analysis second-file failure"))
            } else {
                Ok(())
            }
        }
        async fn complete(&self, _: &Fragment) -> Result<()> {
            self.completed.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }
    let directory = TempStrDir::default();
    let data = lance_datagen::gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col("value", array::step::<UInt32Type>())
        .into_reader_rows(RowCount::from(2), BatchCount::from(2));
    let dataset = Arc::new(
        Dataset::write(
            data,
            &directory,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let files = list_dataset_files(&directory);
    let before = dataset.scan().try_into_batch().await.unwrap();
    let progress = Arc::new(FailAfterFile::default());
    let params = WriteParams {
        max_rows_per_file: 1,
        max_rows_per_group: 1,
        progress: progress.clone(),
        ..Default::default()
    };
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_owned()])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .with_params(&params)
        .try_build()
        .unwrap();
    let source = record_batch!(
        ("key", UInt32, [100, 101, 102]),
        ("value", UInt32, [1, 2, 3])
    )
    .unwrap();
    let report = job.analyze_plan_report_batches(vec![source]).await.unwrap();
    assert_eq!(progress.completed.load(Ordering::Relaxed), 1);
    assert_eq!(report.execution.outcome, ExecutionOutcome::Failed);
    assert!(
        report
            .execution
            .error
            .as_ref()
            .unwrap()
            .contains("analysis second-file failure")
    );
    assert!(report.stats.is_none());
    assert_eq!(list_dataset_files(&directory), files);
    assert_eq!(dataset.version().version, 1);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), before);
}

#[tokio::test]
async fn test_execute_cleans_up_managed_blob_payloads_on_mid_write_failure() {
    #[derive(Debug, Default)]
    struct FailAfterFile {
        completed: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl crate::dataset::progress::WriteFragmentProgress for FailAfterFile {
        async fn begin(&self, _: &Fragment) -> Result<()> {
            if self.completed.load(Ordering::Relaxed) > 0 {
                Err(Error::io("second-file failure"))
            } else {
                Ok(())
            }
        }
        async fn complete(&self, _: &Fragment) -> Result<()> {
            self.completed.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    let directory = TempStrDir::default();
    let payload_size = 65 * 1024;
    let schema = Arc::new(crate::dataset::blob::test_util::managed_blob_schema(vec![
        Field::new("id", DataType::Int64, false),
        crate::blob_field("payload", true),
    ]));
    let make_batch = |ids: Vec<i64>, fill: u8| {
        let mut blobs = crate::BlobArrayBuilder::new(ids.len());
        let payload = vec![fill; payload_size];
        for _ in &ids {
            blobs.push_bytes(&payload).unwrap();
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(ids)), blobs.finish().unwrap()],
        )
        .unwrap()
    };

    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(vec![0], 1))], schema.clone()),
            &directory,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let files_before = list_dataset_files(&directory);
    let blobs_dir = std::path::Path::new(directory.as_ref() as &str).join("_blobs");
    assert!(
        files_before.iter().any(|path| path.starts_with(&blobs_dir)),
        "expected managed blob object in baseline: {files_before:?}"
    );

    let progress = Arc::new(FailAfterFile::default());
    let params = WriteParams {
        max_rows_per_file: 1,
        max_rows_per_group: 1,
        progress: progress.clone(),
        ..Default::default()
    };
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .with_params(&params)
        .try_build()
        .unwrap();
    let err = job
        .execute_batches(vec![make_batch(vec![10, 11], 2)])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("second-file failure"),
        "unexpected error: {err}"
    );
    assert_eq!(progress.completed.load(Ordering::Relaxed), 1);
    assert_eq!(list_dataset_files(&directory), files_before);
}

/// A merge neither engine can express must fail before writing anything, rather
/// than commit with part of the requested work left out.
#[rstest::rstest]
#[case::delete_with_insert(
    WhenMatched::Delete,
    WhenNotMatched::InsertAll,
    WhenNotMatchedBySource::Keep,
    "Combining when_matched(Delete) with inserts"
)]
#[case::delete_by_source(
    WhenMatched::UpdateAll,
    WhenNotMatched::DoNothing,
    WhenNotMatchedBySource::Delete,
    "Deleting rows from the target table when there is no match"
)]
#[tokio::test]
async fn test_unsupported_partial_struct_merge_is_rejected(
    #[case] when_matched: WhenMatched,
    #[case] when_not_matched: WhenNotMatched,
    #[case] when_not_matched_by_source: WhenNotMatchedBySource,
    #[case] message: &str,
) {
    // The source supplies only some of the struct's children, which the plan
    // engine does not accept.
    let batch = |children: &[&str], keys: Vec<i64>| {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![0; keys.len()]));
        let struct_array: ArrayRef = Arc::new(arrow_array::StructArray::from(
            children
                .iter()
                .map(|name| {
                    let field = Arc::new(Field::new(*name, DataType::Int64, true));
                    (field, values.clone())
                })
                .collect::<Vec<_>>(),
        ));
        let keys: ArrayRef = Arc::new(Int64Array::from(keys));
        RecordBatch::try_from_iter_with_nullable([("key", keys, true), ("s", struct_array, true)])
            .unwrap()
    };
    let target = batch(&["x", "y"], vec![1, 2]);
    let dataset = InsertBuilder::new("memory://")
        .execute(vec![target])
        .await
        .unwrap();
    let dataset = Arc::new(dataset);

    let error = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_string()])
        .unwrap()
        .when_matched(when_matched)
        .when_not_matched(when_not_matched)
        .when_not_matched_by_source(when_not_matched_by_source)
        .try_build()
        .unwrap()
        .execute_batches(vec![batch(&["x"], vec![1])])
        .await
        .unwrap_err();

    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(error.to_string().contains(message), "{error}");
    assert_eq!(
        dataset.latest_version_id().await.unwrap(),
        dataset.version().version
    );
}
