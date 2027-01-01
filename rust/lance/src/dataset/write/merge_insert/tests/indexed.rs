// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::rowids::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
};
use arrow_array::types::Int64Type;
use datafusion::execution::{
    disk_manager::{DiskManagerBuilder, DiskManagerMode},
    memory_pool::{FairSpillPool, MemoryConsumer, PeakRecordingPool},
    runtime_env::RuntimeEnvBuilder,
};
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION};
use lance_datafusion::exec::{ExecutionMetricValue, new_session_context};
use lance_derive::async_trait;
use lance_index::optimize::OptimizeOptions;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

#[tokio::test]
async fn test_indexed_merge_insert_spills_wide_source() {
    const POOL_BYTES: u64 = 512 * 1024;
    const ROWS_PER_BATCH: u64 = 64;
    const BATCHES: u32 = 16;
    const ROWS: u64 = ROWS_PER_BATCH * BATCHES as u64;
    const UPDATES: u64 = 768;
    const INSERTS: u64 = ROWS - UPDATES;

    // The vector payload alone is twice the pool. Reverse source keys exercise
    // merging sorted spill files, with inserts before updates in join order.
    let data = |keys, value, updated| {
        lance_datagen::gen_batch()
            .col("id", keys)
            .col(
                "payload",
                array::cycle_vec(array::fill::<UInt32Type>(value), Dimension::from(256)),
            )
            .col("updated", updated)
    };
    let target = data(
        array::step_custom::<UInt64Type>(INSERTS, 1),
        0,
        array::fill::<UInt32Type>(0),
    )
    .col("untouched", array::fill::<UInt32Type>(7))
    .into_reader_rows(RowCount::from(UPDATES), BatchCount::from(1));
    let mut dataset = Dataset::write(
        target,
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: (UPDATES / 8) as usize,
            ..Default::default()
        }),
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
    let spill_dir = tempfile::tempdir().unwrap();
    let pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
        POOL_BYTES as usize,
    ))));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .with_disk_manager_builder(
            DiskManagerBuilder::default()
                .with_mode(DiskManagerMode::Directories(vec![
                    spill_dir.path().to_path_buf(),
                ]))
                .with_max_temp_directory_size(32 * 1024 * 1024),
        )
        .build_arc()
        .unwrap();
    let mut job = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        // A one-shot source takes the indexed replay path before the probe.
        .conflict_retries(0)
        .with_runtime_env(runtime)
        .try_build()
        .unwrap();
    let scope = analysis::AnalysisScope::observing_subplan_starts(job.dataset.uri());
    let session = &job.spill_session_context;
    job.spill_session_context = SessionContext::new_with_config_rt(
        session
            .copied_config()
            // Keep fragment-sort output batches proportional to this small fixture.
            .with_batch_size(ROWS_PER_BATCH as usize)
            .with_extension(scope.clone()),
        session.runtime_env(),
    );
    let source: Box<dyn RecordBatchReader + Send> = Box::new(
        data(
            array::cycle::<UInt64Type>((0..ROWS).rev().collect()),
            1,
            array::step_custom::<UInt32Type>(1, 1),
        )
        .into_reader_rows(RowCount::from(ROWS_PER_BATCH), BatchCount::from(BATCHES)),
    );
    let (dataset, stats) = job.execute_reader(source).await.unwrap();
    assert_eq!(
        (stats.num_updated_rows, stats.num_inserted_rows),
        (UPDATES, INSERTS)
    );

    // Only the wide source and the small address-only probe have been replayed here.
    {
        let starts = scope.subplan_starts.as_ref().unwrap().lock().unwrap();
        let source_sort = starts
            .iter()
            .find(|start| start.purpose == "indexed_source_sort")
            .unwrap();
        assert!(source_sort.replay_bytes_written > POOL_BYTES);
    }
    // The join and replay have their own spill counters. Check each SortExec directly.
    // Because unconditional `UpdateAll` projects only target join keys (not the wide
    // `payload` column), `indexed_join`'s target sort stays well within the pool and
    // no longer needs to spill, while `indexed_source_sort` and `fragment_update_sort`
    // still spill the wide source rows.
    let plans = scope.plans();
    for (stage, minimum) in [
        ("indexed_source_sort", 2),
        ("indexed_join", 0),
        ("fragment_update_sort", 1),
    ] {
        let plan = plans.iter().find(|plan| plan.purpose == stage).unwrap();
        let sort = plan
            .execution
            .operators
            .iter()
            .find(|op| op.name == "SortExec")
            .unwrap();
        let spills: usize = sort
            .metrics
            .iter()
            .filter_map(|metric| match (&*metric.name, &metric.value) {
                ("spill_count", ExecutionMetricValue::Count(count)) => Some(*count),
                _ => None,
            })
            .sum();
        assert!(
            spills >= minimum,
            "{stage} spilled {spills} files, expected at least {minimum}"
        );
        assert!(
            plan.execution
                .operators
                .iter()
                .any(|op| op.name == "CoalesceSortInputExec"),
            "{stage} sorts its input batches without joining small ones"
        );
    }
    let peak = pool.max_reserved();
    assert!(
        (1..=POOL_BYTES as usize).contains(&peak),
        "reserved {peak} bytes in a {POOL_BYTES}-byte pool; operator memory peaks: {:?}",
        plans
            .iter()
            .flat_map(|plan| plan.execution.operators.iter().flat_map(|op| {
                op.metrics
                    .iter()
                    .filter_map(move |metric| match metric.value {
                        ExecutionMetricValue::PeakMemoryBytes(bytes) => Some((&op.name, bytes)),
                        _ => None,
                    })
            }))
            .collect::<Vec<_>>()
    );

    let batch = dataset
        .scan()
        .with_row_id()
        .project(&["id", "updated", "untouched"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch["id"].as_primitive::<UInt64Type>();
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
    let updated = batch["updated"].as_primitive::<UInt32Type>();
    let untouched = batch["untouched"].as_primitive::<UInt32Type>();
    assert_eq!(
        (ids.null_count(), row_ids.null_count(), updated.null_count()),
        (0, 0, 0)
    );
    let mut distinct_ids = row_ids.values().to_vec();
    distinct_ids.sort_unstable();
    distinct_ids.dedup();
    assert_eq!(distinct_ids.len(), ROWS as usize);
    let mut keys = ids.values().to_vec();
    keys.sort_unstable();
    assert_eq!(keys, (0..ROWS).collect::<Vec<_>>());
    for (i, &id) in ids.values().iter().enumerate() {
        assert_eq!(u64::from(updated.value(i)), ROWS - id);
        if id >= INSERTS {
            assert_eq!(row_ids.value(i), id - INSERTS);
            assert!(!untouched.is_null(i));
            assert_eq!(untouched.value(i), 7);
        } else {
            assert!(row_ids.value(i) >= UPDATES);
            assert!(untouched.is_null(i));
        }
    }
}

#[tokio::test]
async fn test_indexed_merge_insert_updates_row_above_rechunk_target() {
    // Omit "untouched" from the update so the payload goes through the fragment sort.
    let target = record_batch!(
        ("id", UInt32, [1]),
        ("payload", Utf8, ["old"]),
        ("untouched", UInt32, [7])
    )
    .unwrap();
    let schema = target.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(target)], schema),
        "memory://",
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
    let mut job = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(512 * 1024);
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    let budget = MergeInsertBudget::new(&job.spill_execution_options);
    let payload = "x".repeat(budget.batch_bytes + 1);
    let source = record_batch!(("id", UInt32, [1]), ("payload", Utf8, [payload.as_str()])).unwrap();

    let (dataset, stats) = job.execute_batches(vec![source]).await.unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch["payload"].as_string::<i32>().value(0), payload);
    assert_eq!(batch["untouched"].as_primitive::<UInt32Type>().value(0), 7);
}

#[tokio::test]
async fn test_indexed_merge_insert() {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;

    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(1))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let data = data.into_reader_rows(RowCount::from(1024), BatchCount::from(32));
    let schema = data.schema();

    // Create an input dataset with a scalar index on key
    let mut ds = Dataset::write(data, test_uri, None).await.unwrap();
    let index_params = ScalarIndexParams::default();
    ds.create_index(&["key"], IndexType::Scalar, None, &index_params, false)
        .await
        .unwrap();

    // Create some new (unindexed) data
    let data = lance_datagen::gen_batch()
        .with_seed(Seed::from(2))
        .col("value", array::step::<UInt32Type>())
        .col("key", array::rand_pseudo_uuid_hex());
    let data = data.into_reader_rows(RowCount::from(1024), BatchCount::from(8));
    let ds = Dataset::write(
        data,
        test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let ds = Arc::new(ds);

    let just_index_col = Schema::new(vec![Field::new("key", DataType::Utf8, false)]);

    // Sample 2048 random indices and then paste on a column of 9999999's
    let some_indices = ds
        .sample(2048, &(&just_index_col).try_into().unwrap(), None)
        .await
        .unwrap();
    let some_indices = some_indices.column(0).clone();
    let some_vals = lance_datagen::gen_batch()
        .anon_col(array::fill::<UInt32Type>(9999999))
        .into_batch_rows(RowCount::from(2048))
        .unwrap();
    let some_vals = some_vals.column(0).clone();
    let source_batch = RecordBatch::try_new(schema.clone(), vec![some_vals, some_indices]).unwrap();
    // To make things more interesting, lets make the input a stream of four batches
    let source_batches = vec![
        source_batch.slice(0, 512),
        source_batch.slice(512, 512),
        source_batch.slice(1024, 512),
        source_batch.slice(1536, 512),
    ];
    let source = Box::new(RecordBatchIterator::new(
        source_batches.clone().into_iter().map(Ok),
        schema.clone(),
    ));

    // Run merge_insert
    let (ds, _) = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
        .unwrap()
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_reader(source)
        .await
        .unwrap();

    // Check that the data is as expected
    let updated = ds
        .count_rows(Some("value = 9999999".to_string()))
        .await
        .unwrap();
    assert_eq!(updated, 2048);

    // Make sure we don't use an indexed scan if there is a delete criteria
    let source = Box::new(RecordBatchIterator::new(
        source_batches.clone().into_iter().map(Ok),
        schema.clone(),
    ));
    // Run merge_insert
    let (ds, _) = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
        .unwrap()
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .try_build()
        .unwrap()
        .execute_reader(source)
        .await
        .unwrap();

    // Check that the data is as expected
    assert_eq!(ds.count_rows(None).await.unwrap(), 2048);

    let source = Box::new(RecordBatchIterator::new(
        source_batches.clone().into_iter().map(Ok),
        schema.clone(),
    ));
    // Run merge_insert one last time.  The index is now completely out of date.  Every
    // row it points to is a deleted row.  Make sure that doesn't break.
    let (ds, _) = MergeInsertBuilder::try_new(ds.clone(), vec!["key".to_string()])
        .unwrap()
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_reader(source)
        .await
        .unwrap();

    assert_eq!(ds.count_rows(None).await.unwrap(), 2048);
}

/// Every fragment and every source batch has a dictionary of its own, which together
/// hold more tags than an `Int8` key addresses. The sorts and the join of an indexed
/// merge gather rows of all of them. There are more batches than the partitions that
/// sort them (at most 8), so that a partition gets several.
#[rstest::rstest]
#[case::whole_rows(&[0, 1, 2], 1, None)]
#[case::tag_only(&[0, 1], 1, None)]
#[case::few_tags_per_fragment(&[0, 1], 5, None)]
#[case::condition_on_tag(&[0, 2], 1, Some("target.tag != 'x'"))]
#[tokio::test]
async fn test_indexed_merge_insert_gathers_different_dictionaries(
    #[case] source_columns: &[usize],
    #[case] step: usize,
    #[case] condition: Option<&str>,
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    const FRAGMENTS: i64 = 20;
    let tag_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", tag_type.clone(), true),
        Field::new("value", DataType::Int64, true),
    ]));
    let tag = |id: i64, prefix: &str| (id % 7 != 0).then(|| format!("{prefix}-{id}"));
    let rows = |fragment: i64, step: usize, prefix: &str, value: i64| {
        let ids = (fragment * 100..(fragment + 1) * 100)
            .step_by(step)
            .collect::<Vec<_>>();
        let tags = ids
            .iter()
            .map(|id| tag(*id, prefix))
            .collect::<StringArray>();
        let values = Int64Array::from(vec![value; ids.len()]);
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids)),
                arrow_cast::cast(&tags, &tag_type).unwrap(),
                Arc::new(values),
            ],
        )
        .unwrap()
    };

    let target = (0..FRAGMENTS)
        .map(|fragment| Ok(rows(fragment, 1, "old", 0)))
        .collect::<Vec<_>>();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(target, schema.clone()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            enable_stable_row_ids,
            max_rows_per_file: 100,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), FRAGMENTS as usize);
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

    let source = (0..FRAGMENTS)
        .map(|fragment| {
            rows(fragment, step, "new", 1)
                .project(source_columns)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let when_matched = match condition {
        Some(condition) => WhenMatched::update_if(&dataset, condition).unwrap(),
        None => WhenMatched::UpdateAll,
    };
    let (merged, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
        .unwrap()
        .when_matched(when_matched)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_batches(source)
        .await
        .unwrap();

    let batches = merged
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut actual = Vec::new();
    for batch in batches {
        assert_eq!(batch["tag"].data_type(), &tag_type);
        let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
        let tags = arrow_cast::cast(&batch["tag"], &DataType::Utf8).unwrap();
        let values = batch["value"].as_primitive::<arrow_array::types::Int64Type>();
        for (row, tag) in tags.as_string::<i32>().iter().enumerate() {
            actual.push((ids.value(row), tag.map(str::to_string), values.value(row)));
        }
    }
    actual.sort();

    let expected = (0..FRAGMENTS * 100)
        .map(|id| {
            // The condition is null, and so not met, where the tag is.
            let is_updated =
                id % step as i64 == 0 && (condition.is_none() || tag(id, "old").is_some());
            let supplies = |column: usize| is_updated && source_columns.contains(&column);
            let prefix = if supplies(1) { "new" } else { "old" };
            (id, tag(id, prefix), i64::from(supplies(2)))
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

/// Multi-column (composite key) merge_insert when one or more join
/// columns have a scalar index.  Before this change the indexed path
/// was hard-gated to single-column joins; composite-key merges fell
/// through to a full target scan even when every key column was
/// indexed.  Now each indexed column contributes an AND-ed `IsIn`
/// probe inside one `MapIndexExec`, and the downstream hash join trims
/// the candidates to the exact composite-key matches — rows that
/// happen to match one key column but not the other must NOT be
/// touched.
#[rstest::rstest]
#[case::index_on_first(true, false)]
#[case::index_on_second(false, true)]
#[case::index_on_both(true, true)]
#[tokio::test]
async fn test_indexed_merge_insert_composite_key(
    #[case] index_on_a: bool,
    #[case] index_on_b: bool,
) {
    // Target rows: every (a, b) combination from {1,2} x {10,20}.
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2, 2]),
        ("b", Int32, [10, 20, 10, 20]),
        ("value", Int32, [100, 200, 300, 400])
    )
    .unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    if index_on_a {
        ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();
    }
    if index_on_b {
        ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();
    }

    // Update (1, 10) and insert (3, 30).  A naive single-column probe
    // on `a` would also pull (1, 20) into the candidate set; the
    // composite hash join must keep (1, 20) untouched.
    let source = record_batch!(
        ("a", Int32, [1, 3]),
        ("b", Int32, [10, 30]),
        ("value", Int32, [999, 333])
    )
    .unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 5);

    let untouched = updated_ds
        .count_rows(Some("a = 1 AND b = 20 AND value = 200".to_string()))
        .await
        .unwrap();
    assert_eq!(
        untouched, 1,
        "(1, 20) must not be clobbered by an `a`-only probe"
    );

    let updated = updated_ds
        .count_rows(Some("a = 1 AND b = 10 AND value = 999".to_string()))
        .await
        .unwrap();
    assert_eq!(updated, 1);

    let inserted = updated_ds
        .count_rows(Some("a = 3 AND b = 30 AND value = 333".to_string()))
        .await
        .unwrap();
    assert_eq!(inserted, 1);
}

/// A composite index probe can over-match the exact join key, but a target
/// row reached by more than one source batch must still enter the join once.
#[tokio::test]
async fn test_indexed_merge_insert_deduplicates_cross_batch_candidates() {
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2, 2]),
        ("b", Int32, [10, 20, 10, 20]),
        ("value", Int32, [100, 200, 300, 400])
    )
    .unwrap();
    let schema = initial.schema();

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    dataset
        .create_index(&["a"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    dataset
        .create_index(&["b"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();

    let first = record_batch!(
        ("a", Int32, [1]),
        ("b", Int32, [10]),
        ("value", Int32, [901])
    )
    .unwrap();
    // This batch probes `a IN (1, 2) AND b IN (20, 10)`, which reaches
    // (1, 10) again even though that tuple is not present in this batch.
    let second = record_batch!(
        ("a", Int32, [1, 2]),
        ("b", Int32, [20, 10]),
        ("value", Int32, [902, 903])
    )
    .unwrap();

    let (dataset, stats) =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(first), Ok(second)],
                schema,
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_updated_rows, 3);
    assert_eq!(stats.num_inserted_rows, 0);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 4);
    for (a, b, value) in [(1, 10, 901), (1, 20, 902), (2, 10, 903), (2, 20, 400)] {
        assert_eq!(
            dataset
                .count_rows(Some(format!("a = {a} AND b = {b} AND value = {value}")))
                .await
                .unwrap(),
            1,
        );
    }
}

/// Composite key merge_insert with no scalar index on any join column
/// must keep working via the full-scan fallback.  Guards against the
/// indexed path becoming a hard requirement after this optimization.
#[tokio::test]
async fn test_indexed_merge_insert_composite_key_no_index() {
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2]),
        ("b", Int32, [10, 20, 10]),
        ("value", Int32, [100, 200, 300])
    )
    .unwrap();
    let schema = initial.schema();

    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let source = record_batch!(
        ("a", Int32, [1]),
        ("b", Int32, [20]),
        ("value", Int32, [999])
    )
    .unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 0);
    let count = updated_ds
        .count_rows(Some("a = 1 AND b = 20 AND value = 999".to_string()))
        .await
        .unwrap();
    assert_eq!(count, 1);
}

/// Composite-key merge_insert must use standard SQL NULL semantics
/// (NULL != NULL) on the post-filter hash join so its behavior is
/// identical to the full-scan path; otherwise enabling the indexed
/// path for multi-column joins would silently change semantics.
#[rstest::rstest]
#[case::btree(IndexType::BTree)]
#[case::bitmap(IndexType::Bitmap)]
#[tokio::test]
async fn test_indexed_merge_insert_composite_key_null_semantics(#[case] index_type: IndexType) {
    let initial = record_batch!(
        ("a", Int32, [Some(1), None]),
        ("b", Utf8, [Option::<&str>::None, None]),
        ("value", Int32, [10, 11])
    )
    .unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    for key in ["a", "b"] {
        ds.create_index(
            &[key],
            index_type,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    }

    let source = record_batch!(
        ("a", Int32, [Some(1), None]),
        ("b", Utf8, [Option::<&str>::None, None]),
        ("value", Int32, [99, 100])
    )
    .unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_inserted_rows, 2);
    assert_eq!(stats.num_updated_rows, 0);
    let actual = updated_ds
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first("value".into())]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected = record_batch!(
        ("a", Int32, [Some(1), None, Some(1), None]),
        ("b", Utf8, [Option::<&str>::None, None, None, None]),
        ("value", Int32, [10, 11, 99, 100])
    )
    .unwrap();
    assert_eq!(actual, expected);
}

/// Composite-key merge_insert where new (unindexed) fragments are
/// appended after the indices were built.  The indexed take only sees
/// fragments covered by every chosen index, so the unindexed remainder
/// must be unioned in via a full scan — otherwise updates to rows
/// that live in those fragments are silently dropped.
#[tokio::test]
async fn test_indexed_merge_insert_composite_key_unindexed_fragments() {
    let first = record_batch!(
        ("a", Int32, [1, 2]),
        ("b", Int32, [10, 20]),
        ("value", Int32, [100, 200])
    )
    .unwrap();
    let schema = first.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(first.clone())], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 64,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();

    // Append a fragment AFTER both indices are built.  The new (3, 30)
    // row lives in a fragment neither index covers, so the indexed
    // take alone would miss it.
    let appended = record_batch!(
        ("a", Int32, [3]),
        ("b", Int32, [30]),
        ("value", Int32, [300])
    )
    .unwrap();
    ds.append(
        RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
        None,
    )
    .await
    .unwrap();

    // Source updates one row in the indexed fragment AND one row in
    // the appended (unindexed) fragment.
    let source = record_batch!(
        ("a", Int32, [1, 3]),
        ("b", Int32, [10, 30]),
        ("value", Int32, [999, 333])
    )
    .unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(
        stats.num_updated_rows, 2,
        "row in the unindexed fragment must also be updated"
    );
    assert_eq!(stats.num_inserted_rows, 0);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 3);
}

/// Composite-key delete-only merge_insert (`when_matched(Delete)`,
/// `when_not_matched_by_source(Keep)`) removes the matched rows for every
/// combination of which join columns carry a scalar index, including when
/// every column is indexed.
#[rstest::rstest]
#[case::index_on_both(true, true)]
#[case::index_on_first(true, false)]
#[case::index_on_second(false, true)]
#[case::no_index(false, false)]
#[tokio::test]
async fn test_indexed_merge_insert_composite_key_delete(
    #[case] index_on_a: bool,
    #[case] index_on_b: bool,
) {
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2, 2]),
        ("b", Int32, [10, 20, 10, 20]),
        ("value", Int32, [100, 200, 300, 400])
    )
    .unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    if index_on_a {
        ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();
    }
    if index_on_b {
        ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
            .await
            .unwrap();
    }

    // Delete (1, 10) by composite key.  Only key columns in the source.
    let source = record_batch!(("a", Int32, [1]), ("b", Int32, [10])).unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::Delete)
            .when_not_matched(WhenNotMatched::DoNothing)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_deleted_rows, 1, "matched row must be deleted");
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 3);
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 1 AND b = 10".to_string()))
            .await
            .unwrap(),
        0,
        "(1, 10) must be gone after the delete"
    );
    // The sibling key (1, 20) must remain untouched.
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 1 AND b = 20 AND value = 200".to_string()))
            .await
            .unwrap(),
        1,
    );
}

/// Delete-only merge_insert on a single indexed key removes the matched
/// rows (the indexed path is not exclusive to composite keys).
#[tokio::test]
async fn test_indexed_merge_insert_single_key_delete() {
    let initial = record_batch!(
        ("id", Int32, [1, 2, 3, 4]),
        ("value", Int32, [10, 20, 30, 40])
    )
    .unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    ds.create_index(
        &["id"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let source = record_batch!(("id", Int32, [2, 4])).unwrap();

    let (updated_ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        )))
        .await
        .unwrap();

    assert_eq!(stats.num_deleted_rows, 2);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 2);
    assert_eq!(
        updated_ds
            .count_rows(Some("id = 2 OR id = 4".to_string()))
            .await
            .unwrap(),
        0,
    );
}

/// `when_matched(Fail)` on an indexed key aborts the operation when a
/// source row matches an existing key, and inserts cleanly when none do.
#[tokio::test]
async fn test_indexed_merge_insert_when_matched_fail() {
    let initial = record_batch!(("id", Int32, [1, 2, 3]), ("value", Int32, [10, 20, 30])).unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    ds.create_index(
        &["id"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);

    // A source row matching an existing key must fail the operation.
    let matching = record_batch!(("id", Int32, [2]), ("value", Int32, [999])).unwrap();
    let err = MergeInsertBuilder::try_new(ds.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::Fail)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(matching.clone())],
            matching.schema(),
        )))
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("Merge insert failed"), "got: {msg}");
    assert!(msg.contains("found matching row"), "got: {msg}");

    // A source with no matching key inserts without failing.
    let new_rows = record_batch!(("id", Int32, [4]), ("value", Int32, [40])).unwrap();
    let (updated_ds, stats) = MergeInsertBuilder::try_new(ds.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::Fail)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(new_rows.clone())],
            new_rows.schema(),
        )))
        .await
        .unwrap();
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(stats.num_updated_rows, 0);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 4);
}

/// Fully-indexed composite-key `when_matched(Delete)` combined with
/// `when_not_matched(InsertAll)` must both delete matched rows and write
/// the inserted rows.
#[tokio::test]
async fn test_indexed_merge_insert_composite_key_delete_with_insert() {
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2, 2]),
        ("b", Int32, [10, 20, 10, 20]),
        ("value", Int32, [100, 200, 300, 400])
    )
    .unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();

    // Source matches (1, 10) -> delete, and (3, 30) is new -> insert.
    let source = record_batch!(
        ("a", Int32, [1, 3]),
        ("b", Int32, [10, 30]),
        ("value", Int32, [999, 333])
    )
    .unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::Delete)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_deleted_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);
    // 4 - 1 deleted + 1 inserted = 4.
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 4);
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 1 AND b = 10".to_string()))
            .await
            .unwrap(),
        0,
        "matched row must be deleted, not updated"
    );
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 3 AND b = 30 AND value = 333".to_string()))
            .await
            .unwrap(),
        1,
        "unmatched source row must be inserted"
    );
}

/// A delete whose source contains duplicate keys matching the same target
/// row applies `source_dedupe_behavior` on the indexed-scan path, exactly
/// like an update: the default `Fail` aborts (naming the ambiguous key),
/// while `FirstSeen` removes and counts the row once and reports the extra
/// match as a skipped duplicate.
#[rstest::rstest]
#[case::fail(SourceDedupeBehavior::Fail)]
#[case::first_seen(SourceDedupeBehavior::FirstSeen)]
#[tokio::test]
async fn test_indexed_merge_insert_delete_source_duplicates(
    #[case] behavior: SourceDedupeBehavior,
) {
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2, 2]),
        ("b", Int32, [10, 20, 10, 20]),
        ("value", Int32, [100, 200, 300, 400])
    )
    .unwrap();
    let schema = initial.schema();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    // Index every join column so the merge takes the indexed-scan delete path.
    let params = ScalarIndexParams::default();
    ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();

    // Two source rows collide on the same target key (1, 10).
    let source = record_batch!(("a", Int32, [1, 1]), ("b", Int32, [10, 10])).unwrap();

    let result = MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(WhenNotMatched::DoNothing)
        .source_dedupe_behavior(behavior)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        )))
        .await;

    if behavior == SourceDedupeBehavior::Fail {
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("Ambiguous merge inserts") && err.contains("a = 1"),
            "Fail must abort naming the ambiguous key, got: {err}"
        );
        return;
    }

    let (updated_ds, stats) = result.unwrap();
    assert_eq!(stats.num_deleted_rows, 1);
    assert_eq!(stats.num_skipped_duplicates, 1);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 3);
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 1 AND b = 10".to_string()))
            .await
            .unwrap(),
        0,
        "the matched row must be removed exactly once"
    );
}

/// The v2 plans apply the same `source_dedupe_behavior` to deletes when the
/// source has duplicate keys matching one target row — covering both
/// `FullSchemaMergeInsertExec` (`Delete + InsertAll`) and
/// `DeleteOnlyMergeInsertExec` (pure delete). No scalar index, so routing
/// stays on the v2 path.
#[rstest::rstest]
#[case::full_schema_fail(true, SourceDedupeBehavior::Fail)]
#[case::full_schema_first_seen(true, SourceDedupeBehavior::FirstSeen)]
#[case::delete_only_fail(false, SourceDedupeBehavior::Fail)]
#[case::delete_only_first_seen(false, SourceDedupeBehavior::FirstSeen)]
#[tokio::test]
async fn test_v2_merge_insert_delete_source_duplicates(
    #[case] with_insert: bool,
    #[case] behavior: SourceDedupeBehavior,
) {
    let initial = record_batch!(("a", Int32, [1, 2, 3]), ("value", Int32, [10, 20, 30])).unwrap();
    let schema = initial.schema();

    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    // Two source rows collide on target key a=1. With insert, a=4 is new.
    let (source, when_not_matched, expected_inserted, expected_total) = if with_insert {
        (
            record_batch!(("a", Int32, [1, 1, 4]), ("value", Int32, [99, 99, 40])).unwrap(),
            WhenNotMatched::InsertAll,
            1,
            3, // 3 - 1 deleted + 1 inserted
        )
    } else {
        (
            record_batch!(("a", Int32, [1, 1])).unwrap(),
            WhenNotMatched::DoNothing,
            0,
            2, // 3 - 1 deleted
        )
    };

    let result = MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string()])
        .unwrap()
        .when_matched(WhenMatched::Delete)
        .when_not_matched(when_not_matched)
        .source_dedupe_behavior(behavior)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        )))
        .await;

    if behavior == SourceDedupeBehavior::Fail {
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("Ambiguous merge inserts") && err.contains("a = 1"),
            "Fail must abort naming the ambiguous key, got: {err}"
        );
        return;
    }

    let (updated_ds, stats) = result.unwrap();
    assert_eq!(stats.num_deleted_rows, 1, "the matched row is removed once");
    assert_eq!(stats.num_skipped_duplicates, 1);
    assert_eq!(stats.num_inserted_rows, expected_inserted);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), expected_total);
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 1".to_string()))
            .await
            .unwrap(),
        0,
        "the matched row must be removed exactly once"
    );
}

/// A partial-schema source that combines `when_matched(Delete)` with
/// `when_not_matched(InsertAll)` must succeed even when every join key is
/// indexed. The indexed-scan delete path cannot fold a delete into a
/// partial write, so this case routes to the v2 plan (which fills omitted
/// nullable target columns) instead of being rejected.
#[tokio::test]
async fn test_indexed_merge_insert_partial_schema_delete_with_insert() {
    // Target carries two nullable non-key columns; the source omits `note`.
    let full_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("value", DataType::Int32, true),
        Field::new("note", DataType::Utf8, true),
    ]));
    let full_batch = RecordBatch::try_new(
        full_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
            Arc::new(Int32Array::from(vec![10, 20, 10, 20])),
            Arc::new(Int32Array::from(vec![100, 200, 300, 400])),
            Arc::new(StringArray::from(vec!["w", "x", "y", "z"])),
        ],
    )
    .unwrap();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(full_batch)], full_schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();

    // Source deletes matched (1, 10) and inserts new (3, 30), omitting `note`.
    let partial_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("value", DataType::Int32, true),
    ]));
    let source = RecordBatch::try_new(
        partial_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 3])),
            Arc::new(Int32Array::from(vec![10, 30])),
            Arc::new(Int32Array::from(vec![999, 333])),
        ],
    )
    .unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::Delete)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_deleted_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);
    // 4 - 1 deleted + 1 inserted = 4.
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 4);
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 1 AND b = 10".to_string()))
            .await
            .unwrap(),
        0,
        "matched row must be deleted, not updated"
    );
    // Inserted row carries the omitted `note` column as NULL.
    assert_eq!(
        updated_ds
            .count_rows(Some(
                "a = 3 AND b = 30 AND value = 333 AND note IS NULL".to_string()
            ))
            .await
            .unwrap(),
        1,
        "unmatched source row must be inserted with omitted column NULL-filled"
    );
}

/// Fully-indexed composite-key delete across multiple fragments, with
/// stable row ids on/off.  Exercises the indexed-scan delete commit
/// path: matched row ids are resolved to addresses (via the row-id
/// index when stable) and removed without rewriting any fragments.
/// Also covers an appended fragment that neither index covers, so the
/// delete must reach rows via the unindexed-remainder union too.
#[rstest::rstest]
#[case(true)]
#[case(false)]
#[tokio::test]
async fn test_indexed_merge_insert_composite_key_delete_multi_fragment(
    #[case] enable_stable_row_ids: bool,
) {
    let initial = record_batch!(
        ("a", Int32, [1, 1, 2, 2]),
        ("b", Int32, [10, 20, 10, 20]),
        ("value", Int32, [100, 200, 300, 400])
    )
    .unwrap();
    let schema = initial.schema();

    // One row per fragment so the delete spans multiple fragments.
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    ds.create_index(&["a"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    ds.create_index(&["b"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();

    // Append a row AFTER the indices are built so it lives in a fragment
    // neither index covers.  The delete must still reach it.
    let appended = record_batch!(
        ("a", Int32, [3]),
        ("b", Int32, [30]),
        ("value", Int32, [500])
    )
    .unwrap();
    ds.append(
        RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
        None,
    )
    .await
    .unwrap();

    // Delete an indexed row (1, 10) and the unindexed appended row (3, 30).
    let source = record_batch!(("a", Int32, [1, 3]), ("b", Int32, [10, 30])).unwrap();

    let (updated_ds, stats) =
        MergeInsertBuilder::try_new(Arc::new(ds), vec!["a".to_string(), "b".to_string()])
            .unwrap()
            .when_matched(WhenMatched::Delete)
            .when_not_matched(WhenNotMatched::DoNothing)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

    assert_eq!(stats.num_deleted_rows, 2);
    assert_eq!(updated_ds.count_rows(None).await.unwrap(), 3);
    assert_eq!(
        updated_ds
            .count_rows(Some("(a = 1 AND b = 10) OR (a = 3 AND b = 30)".to_string()))
            .await
            .unwrap(),
        0,
        "both matched rows must be gone"
    );
    // Untouched rows survive with their original values.
    assert_eq!(
        updated_ds
            .count_rows(Some("a = 2 AND b = 20 AND value = 400".to_string()))
            .await
            .unwrap(),
        1,
    );
}

/// Composite-key `MapIndexExec` formats its Display so plans expose
/// every probed column, and `with_new_children` round-trips the full
/// lookup list rather than collapsing back to a single-column form.
/// Lives here (not in scalar_index.rs's tests) so the new lines don't
/// pile up in a file with pending upstream conflicts.
#[test]
fn map_index_exec_multi_lookup_plan_shape() {
    use crate::io::exec::scalar_index::{IndexLookup, MapIndexExec, ScalarIndexExec};
    use crate::utils::test::NoContextTestFixture;
    use datafusion::physical_plan::{ExecutionPlan, displayable};
    use datafusion::scalar::ScalarValue;
    use lance_index::scalar::{
        SargableQuery,
        expression::{ScalarIndexExpr, ScalarIndexSearch},
    };
    use lance_select::result::IndexExprResultWireFormat;

    let fixture = NoContextTestFixture::new();
    let dataset = Arc::new(fixture.dataset);

    let dummy_input: Arc<dyn ExecutionPlan> = Arc::new(ScalarIndexExec::new(
        dataset.clone(),
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "ordered".to_string(),
            index_name: "ordered_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::UInt64(Some(1)))),
            needs_recheck: false,
            fragment_bitmap: None,
        }),
        IndexExprResultWireFormat::default(),
    ));

    let lookups = vec![
        IndexLookup::new("a", "a_idx"),
        IndexLookup::new("b", "b_idx"),
    ];
    let plan: Arc<dyn ExecutionPlan> = Arc::new(MapIndexExec::new_multi(
        dataset.clone(),
        lookups,
        dummy_input.clone(),
    ));

    let rendered = format!("{}", displayable(plan.as_ref()).indent(false));
    assert!(
        rendered.contains("IndexedLookup [a, b]"),
        "multi-lookup Display must list every probed column, got: {rendered}",
    );

    let rebuilt = plan
        .replace_children(
            vec![dummy_input.clone()],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .expect("replace_children must accept exactly one child");
    let rebuilt_rendered = format!("{}", displayable(rebuilt.as_ref()).indent(false));
    assert!(
        rebuilt_rendered.contains("IndexedLookup [a, b]"),
        "with_new_children must preserve every lookup, got: {rebuilt_rendered}",
    );

    // The single-lookup convenience constructor still renders without
    // the column list, so existing EXPLAIN output is unchanged for
    // single-column joins.
    let single: Arc<dyn ExecutionPlan> = Arc::new(MapIndexExec::new(
        dataset,
        "ordered".to_string(),
        "ordered_idx".to_string(),
        dummy_input,
    ));
    let single_rendered = format!("{}", displayable(single.as_ref()).indent(false));
    assert!(
        single_rendered.contains("IndexedLookup") && !single_rendered.contains("IndexedLookup ["),
        "single-lookup Display must not include the column list, got: {single_rendered}",
    );
}

/// The probe loop orders join keys by how many distinct values the source
/// batch holds for them, so writing a composite key coarse-to-fine
/// (`["bucket", "id"]`) does not make the coarse probe run first and
/// materialize a candidate set the size of the table.
///
/// Asserted on the emitted candidate count, which is the only observable
/// that says which probe ran: `IndexMetrics` has no per-probe counter and
/// is shared across lookups. Probing the selective key first leaves 4
/// candidates and stops, because 4 is already down to the source batch
/// size; following the caller's order instead would probe `bucket` first
/// (8 candidates, no stop), then intersect down to the 2 exact matches. So
/// the larger count is the cheaper plan — one probe instead of two — and
/// the surplus is trimmed by the full-key join downstream. A regression in
/// the ordering shows up here as 2.
///
/// Sits with the other composite-key merge_insert tests, next to
/// `map_index_exec_multi_lookup_plan_shape`: probe ordering only matters on
/// the composite-key indexed path, and this is where that path is covered.
#[tokio::test]
async fn map_index_exec_probes_most_selective_key_first() {
    use crate::io::exec::scalar_index::{IndexLookup, MapIndexExec};
    use arrow_array::types::UInt64Type;
    use datafusion::physical_plan::ExecutionPlan;
    use lance_datafusion::exec::OneShotExec;

    // `id` is unique; `bucket` takes two values, so a `bucket` probe alone
    // reaches half the table while pruning almost nothing.
    let initial = record_batch!(
        (
            "id",
            Int32,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        ),
        (
            "bucket",
            Int32,
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        )
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    for column in ["id", "bucket"] {
        dataset
            .create_index(
                &[column],
                IndexType::Scalar,
                Some(format!("{column}_idx")),
                &params,
                false,
            )
            .await
            .unwrap();
    }

    // Columns are in lookup order, which is the deliberately bad one: the
    // coarse key first. Only ids 0 and 2 also sit in bucket 0, so the exact
    // composite match is 2 rows.
    let probe =
        record_batch!(("bucket", Int32, [0, 0, 0, 0]), ("id", Int32, [0, 1, 2, 3])).unwrap();
    let source_rows = probe.num_rows();
    let plan = MapIndexExec::new_multi(
        Arc::new(dataset),
        vec![
            IndexLookup::new("bucket", "bucket_idx"),
            IndexLookup::new("id", "id_idx"),
        ],
        Arc::new(OneShotExec::from_batch(probe)),
    );

    let mut stream = plan
        .execute(0, Arc::new(datafusion::execution::TaskContext::default()))
        .unwrap();
    let mut candidates = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch.unwrap();
        candidates.extend(
            batch
                .column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        );
    }

    assert_eq!(
        candidates.len(),
        source_rows,
        "the selective key must be probed first and stop the loop, leaving \
             one candidate per source row; {} means the probes ran in `on` order",
        candidates.len()
    );
    // Whatever the order, the candidate set has to cover the exact matches.
    for row_addr in [0_u64, 2] {
        assert!(
            candidates.contains(&row_addr),
            "candidate set must contain exact match at row {row_addr}: {candidates:?}"
        );
    }
}

#[tokio::test]
async fn test_merge_insert_use_index() {
    let data = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col("value", array::step::<UInt32Type>());
    let data = data.into_reader_rows(RowCount::from(100), BatchCount::from(1));
    let schema = data.schema();
    let mut ds = Dataset::write(data, "memory://", None).await.unwrap();

    // Create a scalar index on id column
    let index_params = ScalarIndexParams::default();
    ds.create_index(&["id"], IndexType::Scalar, None, &index_params, false)
        .await
        .unwrap();

    let source_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 101])), // Two matches, one new
            Arc::new(UInt32Array::from(vec![999, 999, 999])),
        ],
    )
    .unwrap();

    // Test 1: use_index=false should allow explain_plan to succeed
    let merge_job_no_index =
        MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .use_index(false) // Force not using index
            .try_build()
            .unwrap();

    // With use_index=false, explain_plan should succeed even with an index present
    let plan = merge_job_no_index.explain_plan(None, false).await;
    assert!(
        plan.is_ok(),
        "explain_plan should succeed with use_index=false"
    );
    let plan_str = plan.unwrap();
    assert!(plan_str.contains("MergeInsert"));
    assert!(plan_str.contains("HashJoinExec")); // Should use hash join, not index scan

    let merge_job_with_index =
        MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .use_index(true) // Explicitly set to use index (though it's the default)
            .try_build()
            .unwrap();
    let plan_str = merge_job_with_index
        .explain_plan(None, false)
        .await
        .unwrap();
    assert!(plan_str.contains("IndexJoin"), "{plan_str}");
    assert!(!plan_str.contains("HashJoinExec"), "{plan_str}");

    let legacy = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .use_index_join(false)
        .try_build()
        .unwrap();
    let report = legacy
        .analyze_plan_report_batches(vec![source_batch.clone()])
        .await
        .unwrap();
    assert_eq!(report.index_used, Some(true));
    assert!(
        report
            .subplans
            .iter()
            .any(|plan| plan.purpose == "index_probe")
    );

    // Test 3: Verify actual execution works without index
    let source = Box::new(RecordBatchIterator::new(
        vec![Ok(source_batch.clone())],
        schema.clone(),
    ));
    let (result_ds, stats) = merge_job_no_index.execute_reader(source).await.unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(stats.num_inserted_rows, 1);

    // Verify the data was updated correctly
    let updated_count = result_ds
        .count_rows(Some("value = 999".to_string()))
        .await
        .unwrap();
    assert_eq!(updated_count, 3);
}

/// A LABEL_LIST index answers list membership, not equality on the whole list,
/// so a merge keyed on the list column must join without probing it.
#[tokio::test]
async fn test_merge_insert_on_label_list_indexed_key() {
    let tags = |rows: &[&[&str]]| {
        let mut builder = ListBuilder::new(StringBuilder::new());
        for row in rows {
            for tag in *row {
                builder.values().append_value(tag);
            }
            builder.append(true);
        }
        Arc::new(builder.finish()) as ArrayRef
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
        Field::new("value", DataType::Int32, false),
    ]));
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            tags(&[&["a"], &["a", "b"], &["c"]]),
            Arc::new(Int32Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(target)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["tags"],
        IndexType::LabelList,
        None,
        &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList),
        false,
    )
    .await
    .unwrap();

    let source = RecordBatch::try_new(
        schema.clone(),
        vec![
            tags(&[&["a", "b"], &["d"]]),
            Arc::new(Int32Array::from(vec![20, 40])),
        ],
    )
    .unwrap();
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["tags".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            schema.clone(),
        )))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);

    let batch = ds
        .scan()
        .project(&["value"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut values = batch["value"].as_primitive::<Int32Type>().values().to_vec();
    values.sort();
    assert_eq!(values, vec![1, 3, 20, 40]);
}

/// A JSON index answers equality on the value at a path, not on the whole
/// document, so a merge keyed on the JSON column must join without probing it.
#[tokio::test]
async fn test_merge_insert_on_json_indexed_key() {
    let metadata: HashMap<String, String> = [(
        lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
        lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
    )]
    .into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("json", DataType::Utf8, false).with_metadata(metadata),
        Field::new("value", DataType::Int32, false),
    ]));
    let docs = |rows: &[(&str, i32)]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    rows.iter().map(|(doc, _)| *doc).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };
    let mut ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(docs(&[
                (r#"{"p":"a"}"#, 1),
                (r#"{"p":"b"}"#, 2),
                (r#"{"p":"c"}"#, 3),
            ]))],
            schema.clone(),
        ),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["json"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
            "target_index_type": "btree",
            "path": "p",
        })),
        false,
    )
    .await
    .unwrap();

    // One source document matches a target document; the other is new. The
    // source is given in the stored JSONB form, which is what the join
    // compares against the target column.
    let source = lance_arrow::json::convert_json_columns(&docs(&[
        (r#"{"p":"b"}"#, 20),
        (r#"{"p":"d"}"#, 40),
    ]))
    .unwrap();
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["json".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        )))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);

    let batch = ds
        .scan()
        .project(&["value"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut values = batch["value"].as_primitive::<Int32Type>().values().to_vec();
    values.sort();
    assert_eq!(values, vec![1, 3, 20, 40]);
}

/// Lance v0.19.2 wrote LABEL_LIST indices without index details. A merge keyed
/// on the list column must still join on whole lists instead of probing such
/// an index for membership.
#[tokio::test]
async fn test_merge_insert_on_label_list_key_index_without_details() {
    use crate::dataset::transaction::Transaction;

    let tags = |rows: &[&[&str]]| {
        let mut builder = ListBuilder::new(StringBuilder::new());
        for row in rows {
            for tag in *row {
                builder.values().append_value(tag);
            }
            builder.append(true);
        }
        Arc::new(builder.finish()) as ArrayRef
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
        Field::new("value", DataType::Int32, false),
    ]));
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            tags(&[&["a"], &["a", "b"], &["c"]]),
            Arc::new(Int32Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(target)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["tags"],
        IndexType::LabelList,
        None,
        &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList),
        false,
    )
    .await
    .unwrap();

    // A v0.19.2 manifest has no index details and records index version 0.
    let old_indices = ds.load_indices().await.unwrap().as_ref().clone();
    assert_eq!(old_indices.len(), 1);
    let index_name = old_indices[0].name.clone();
    let mut new_indices = old_indices.clone();
    for index in &mut new_indices {
        index.index_details = None;
        index.index_version = 0;
    }
    let transaction = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices,
            removed_indices: old_indices,
        },
        None,
    );
    ds.apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();
    let indices = ds.load_indices_by_name(&index_name).await.unwrap();
    assert_eq!(indices.len(), 1);
    assert!(indices[0].index_details.is_none());

    // An equal list updates its row, and a distinct list that shares the label
    // `a` is inserted.
    let source = RecordBatch::try_new(
        schema.clone(),
        vec![
            tags(&[&["a", "b"], &["a", "c"]]),
            Arc::new(Int32Array::from(vec![20, 40])),
        ],
    )
    .unwrap();
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["tags".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            schema.clone(),
        )))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);

    let batch = ds.scan().try_into_batch().await.unwrap();
    let mut rows = (0..batch.num_rows())
        .map(|i| {
            let tags = batch["tags"].as_list::<i32>().value(i);
            let tags = tags
                .as_string::<i32>()
                .iter()
                .map(|tag| tag.unwrap().to_string())
                .collect::<Vec<_>>()
                .join(",");
            let value = batch["value"].as_primitive::<Int32Type>().value(i);
            (tags, value)
        })
        .collect::<Vec<_>>();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            ("a".to_string(), 1),
            ("a,b".to_string(), 20),
            ("a,c".to_string(), 40),
            ("c".to_string(), 3),
        ]
    );
}

#[tokio::test]
async fn test_full_schema_upsert_fragment_bitmap() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::UInt32, true),
        Field::new("value", DataType::UInt32, true),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            true,
        ),
    ]));

    let mut dataset = lance_datagen::gen_batch()
        .col("key", array::step_custom::<UInt32Type>(1, 1))
        .col("value", array::step_custom::<UInt32Type>(10, 10))
        .col(
            "vec",
            array::cycle_vec(
                array::cycle::<Float32Type>(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                    15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
                ]),
                Dimension::from(4),
            ),
        )
        .into_ram_dataset_with_params(
            FragmentCount::from(2),
            FragmentRowCount::from(3),
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let scalar_params = ScalarIndexParams::default();
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some("value_idx".to_string()),
            &scalar_params,
            true,
        )
        .await
        .unwrap();

    let vector_params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &vector_params,
            true,
        )
        .await
        .unwrap();

    let indices = dataset.load_indices().await.unwrap();
    let value_index = indices.iter().find(|idx| idx.name == "value_idx").unwrap();
    let vec_index = indices.iter().find(|idx| idx.name == "vec_idx").unwrap();

    assert_eq!(
        value_index
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        vec_index
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );

    // update keys: 2,5
    let upsert_keys = UInt32Array::from(vec![2, 5]);
    let upsert_values = UInt32Array::from(vec![200, 500]);
    let upsert_vecs = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0]),
        4,
    )
    .unwrap();

    let upsert_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(upsert_keys),
            Arc::new(upsert_values),
            Arc::new(upsert_vecs),
        ],
    )
    .unwrap();

    let upsert_stream = RecordBatchStreamAdapter::new(
        schema.clone(),
        futures::stream::once(async { Ok(upsert_batch) }).boxed(),
    );

    let (updated_dataset, _stats) =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["key".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .when_not_matched_by_source(WhenNotMatchedBySource::Keep)
            .try_build()
            .unwrap()
            .execute(Box::pin(upsert_stream))
            .await
            .unwrap();

    let fragments = updated_dataset.get_fragments();
    assert_eq!(fragments.len(), 3);
}

#[tokio::test]
async fn test_sub_schema_upsert_fragment_bitmap() {
    let mut dataset = lance_datagen::gen_batch()
        .col("key", array::step_custom::<UInt32Type>(1, 1))
        .col("value", array::step_custom::<UInt32Type>(10, 10))
        .col(
            "vec",
            array::cycle_vec(
                array::cycle::<Float32Type>(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                    15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
                ]),
                Dimension::from(4),
            ),
        )
        .into_ram_dataset_with_params(
            FragmentCount::from(2),
            FragmentRowCount::from(3),
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let scalar_params = ScalarIndexParams::default();
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some("value_idx".to_string()),
            &scalar_params,
            true,
        )
        .await
        .unwrap();

    let vector_params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &vector_params,
            true,
        )
        .await
        .unwrap();

    let indices = dataset.load_indices().await.unwrap();
    let value_index = indices.iter().find(|idx| idx.name == "value_idx").unwrap();
    let vec_index = indices.iter().find(|idx| idx.name == "vec_idx").unwrap();

    assert_eq!(
        value_index
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        vec_index
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );

    let sub_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::UInt32, true),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            true,
        ),
    ]));

    let upsert_keys = UInt32Array::from(vec![2, 5]);
    let upsert_vecs = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0]),
        4,
    )
    .unwrap();

    let upsert_batch = RecordBatch::try_new(
        sub_schema.clone(),
        vec![Arc::new(upsert_keys), Arc::new(upsert_vecs)],
    )
    .unwrap();

    let upsert_stream = RecordBatchStreamAdapter::new(
        sub_schema.clone(),
        futures::stream::once(async { Ok(upsert_batch) }).boxed(),
    );

    let (updated_dataset, _stats) =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["key".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .when_not_matched_by_source(WhenNotMatchedBySource::Keep)
            .try_build()
            .unwrap()
            .execute(Box::pin(upsert_stream))
            .await
            .unwrap();

    let fragments = updated_dataset.get_fragments();
    // v2 path: partial-schema upsert goes through FullSchemaMergeInsertExec
    // which writes a new fragment containing the updated rows. Fragments
    // 0 and 1 keep 2 rows each (with deletion vectors covering the
    // matched keys), fragment 2 is the new one holding the 2 updated
    // rows. The in-place RewriteColumns alternative is opt-in; see
    // `test_sub_schema_upsert_in_place_fragment_bitmap`.
    assert_eq!(fragments.len(), 3);

    let updated_indices = updated_dataset.load_indices().await.unwrap();
    // Both indices remain after the v2 upsert. The vector index still
    // covers the old fragments' non-deleted rows (the deleted rows are
    // filtered by deletion vectors), and queries that need the new
    // row values fall back to scanning the unindexed new fragment.
    // This is a behavior difference from v1, which eagerly invalidated
    // the vec index when any row in a fragment was updated.
    assert_eq!(updated_indices.len(), 2);
    let updated_value_index = updated_indices
        .iter()
        .find(|idx| idx.name == "value_idx")
        .unwrap();

    // The scalar index on `value` must still cover fragments 0 and 1 —
    // even though those fragments now carry deletion vectors, the
    // `value` column itself was not modified, so the existing index
    // entries remain valid for the rows that were not deleted.
    let value_bitmap = updated_value_index.fragment_bitmap.as_ref().unwrap();
    assert!(value_bitmap.contains(0));
    assert!(value_bitmap.contains(1));
}

/// The opt-in counterpart of `test_sub_schema_upsert_fragment_bitmap`.
/// Patching `vec` in place keeps the fragments and their ids, but it does
/// rewrite that column's data, so every index over `vec` must lose the
/// patched fragments while an index over an untouched column keeps them.
/// `fields_modified` is what drives that pruning.
#[tokio::test]
async fn test_sub_schema_upsert_in_place_fragment_bitmap() {
    let mut dataset = lance_datagen::gen_batch()
        .col("key", array::step_custom::<UInt32Type>(1, 1))
        .col("value", array::step_custom::<UInt32Type>(10, 10))
        .col(
            "vec",
            array::cycle_vec(
                array::cycle::<Float32Type>(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                    15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
                ]),
                Dimension::from(4),
            ),
        )
        .into_ram_dataset_with_params(
            FragmentCount::from(2),
            FragmentRowCount::from(3),
            Some(WriteParams {
                max_rows_per_file: 3,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let scalar_params = ScalarIndexParams::default();
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some("value_idx".to_string()),
            &scalar_params,
            true,
        )
        .await
        .unwrap();
    let vector_params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &vector_params,
            true,
        )
        .await
        .unwrap();

    let sub_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::UInt32, true),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            true,
        ),
    ]));
    let upsert_batch = RecordBatch::try_new(
        sub_schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![2, 5])),
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from(vec![21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0]),
                    4,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    let upsert_stream = RecordBatchStreamAdapter::new(
        sub_schema.clone(),
        futures::stream::once(async { Ok(upsert_batch) }).boxed(),
    );

    let (updated_dataset, _stats) =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["key".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .when_not_matched_by_source(WhenNotMatchedBySource::Keep)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute(Box::pin(upsert_stream))
            .await
            .unwrap();

    let fragments = updated_dataset.get_fragments();
    assert_eq!(
        fragments.len(),
        2,
        "in-place patches must not add or remove fragments"
    );
    for fragment in &fragments {
        assert!(
            fragment.metadata().deletion_file.is_none(),
            "in-place patches must not produce deletion vectors"
        );
    }

    let updated_indices = updated_dataset.load_indices().await.unwrap();
    assert_eq!(updated_indices.len(), 2);
    let value_bitmap = updated_indices
        .iter()
        .find(|idx| idx.name == "value_idx")
        .unwrap()
        .fragment_bitmap
        .as_ref()
        .unwrap()
        .clone();
    let vec_bitmap = updated_indices
        .iter()
        .find(|idx| idx.name == "vec_idx")
        .unwrap()
        .fragment_bitmap
        .as_ref()
        .unwrap()
        .clone();

    // `value` was not patched, so its index still describes what is stored.
    assert!(value_bitmap.contains(0));
    assert!(value_bitmap.contains(1));
    // `vec` was rewritten in both fragments, so its index no longer does.
    assert!(
        vec_bitmap.is_empty(),
        "index over a patched column must be invalidated for the patched fragments, got {:?}",
        vec_bitmap.iter().collect::<Vec<_>>()
    );
}

/// Creates a 3-fragment dataset (100 rows each) with columns (id: Utf8, category: Utf8,
/// value_a: Float64, value_b: Float64) and a BTree index on `id`.
///
/// Fragment 0: id-0000..id-0099
/// Fragment 1: id-0100..id-0199
/// Fragment 2: id-0200..id-0299
async fn create_indexed_3frag_dataset() -> Arc<Dataset> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("value_a", DataType::Float64, false),
        Field::new("value_b", DataType::Float64, false),
    ]));

    let make_batch = |frag_idx: usize| {
        let start = frag_idx * 100;
        let ids: Vec<String> = (start..start + 100).map(|j| format!("id-{j:04}")).collect();
        let categories: Vec<&str> = vec!["A"; 100];
        let value_a: Vec<f64> = (0..100)
            .map(|i| i as f64 + frag_idx as f64 * 100.0)
            .collect();
        let value_b: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(categories)),
                Arc::new(Float64Array::from(value_a)),
                Arc::new(Float64Array::from(value_b)),
            ],
        )
        .unwrap()
    };

    // Write first fragment
    let batch0 = make_batch(0);
    let reader = Box::new(RecordBatchIterator::new([Ok(batch0)], schema.clone()));
    let mut ds = Dataset::write(reader, "memory://indexed_3frag", None)
        .await
        .unwrap();

    // Append fragments 1 and 2
    for frag_idx in 1..3 {
        let batch = make_batch(frag_idx);
        let reader = Box::new(RecordBatchIterator::new([Ok(batch)], schema.clone()));
        ds.append(reader, None).await.unwrap();
    }

    // Create BTree index on id
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    Arc::new(ds)
}

// Regression test: partial-schema merge_insert followed by another partial merge_insert
// on the same rows should not produce "Ambiguous merge inserts" errors.
//
// The bug: the first partial merge_insert drops the touched fragment from the index bitmap
// but leaves stale btree entries. The second merge_insert finds the same rows via both
// the stale btree lookup AND the unindexed fragment scan, causing duplicates.
#[tokio::test]
async fn test_partial_merge_insert_stale_index_ambiguous() {
    let dataset = create_indexed_3frag_dataset().await;

    // Step 2: Partial merge_insert on fragment 1 rows -> fragment 1 drops from bitmap
    let dataset = partial_merge_insert(dataset, 100..200, 999.0).await;

    // Step 3: Another partial merge_insert on the same rows.
    // This should succeed, not fail with "Ambiguous merge inserts".
    let dataset = partial_merge_insert(dataset, 100..200, 888.0).await;

    // Verify correctness: all 300 rows present, updated values correct
    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let all_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("value_a", DataType::Float64, false),
        Field::new("value_b", DataType::Float64, false),
    ]));
    let combined = concat_batches(&all_schema, &batches).unwrap();
    assert_eq!(combined.num_rows(), 300);

    // Check the updated rows have value_a = 888.0
    let result = dataset
        .scan()
        .filter("id >= 'id-0100' AND id < 'id-0200'")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let result = concat_batches(&all_schema, &result).unwrap();
    assert_eq!(result.num_rows(), 100);
    let values = result
        .column_by_name("value_a")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..100 {
        assert_eq!(values.value(i), 888.0, "row {i} should have value_a=888.0");
    }
}

// Regression test for GitHub issue #6877.
//
// Two sequential full-schema merge_insert UpdateAll calls against the same
// target row, on a dataset with stable_row_ids enabled and a BTREE scalar
// index on the join column, used to fail on the second call with
// "Ambiguous merge inserts are prohibited" — even though each call's
// source had exactly one row per key.
//
// Mechanism: with stable row ids the BTREE stores stable_row_ids (not
// physical addresses). After the first merge_insert, A's stable_row_id is
// preserved but its physical home moves to an unindexed fragment. The
// BTREE-side TakeExec resolves the stable_row_id to A's new location and
// emits a row; the unindexed-fragments scan also covers the new fragment
// and emits the same logical row. Both surface the same `_rowid`, so the
// merge_insert source-dedup HashSet sees a duplicate and aborts.
//
// Fix: thread `restrict_to_fragments` into `do_create_deletion_mask_row_id`
// so the allow-list only contains stable_row_ids whose current physical
// home is inside the index's fragment_bitmap.
#[rstest::rstest]
#[tokio::test]
async fn test_issue_6877_repeated_merge_insert_stable_row_ids(
    #[values(true, false)] use_index_join: bool,
) {
    use arrow_array::Int32Array;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("value", DataType::Int32, false),
    ]));

    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["A", "B", "C"])),
            Arc::new(Int32Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();

    let mut ds = Dataset::write(
        Box::new(RecordBatchIterator::new([Ok(initial)], schema.clone())),
        "memory://test_6877",
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    ds.create_index(
        &["id"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    // First merge_insert: A 1 -> 11.
    let update_a = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["A"])),
            Arc::new(Int32Array::from(vec![11])),
        ],
    )
    .unwrap();
    let (ds, _) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index_join(use_index_join)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(update_a)],
            schema.clone(),
        )))
        .await
        .unwrap();

    // Second merge_insert: A 11 -> 22. Used to fail before the fix.
    let update_a_again = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["A"])),
            Arc::new(Int32Array::from(vec![22])),
        ],
    )
    .unwrap();
    let (ds, _) = MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index_join(use_index_join)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(update_a_again)],
            schema.clone(),
        )))
        .await
        .unwrap();

    // Sanity check: A's value is now 22.
    let batches = ds
        .scan()
        .filter("id = 'A'")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let combined = concat_batches(&schema, &batches).unwrap();
    assert_eq!(combined.num_rows(), 1);
    let values = combined
        .column_by_name("value")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(values.value(0), 22);
}

// Regression test: partial-schema merge_insert followed by update (deleting all rows
// in a fragment) followed by partial merge_insert should not produce
// "fragment id N does not exist" errors.
//
// The bug: stale btree entries reference the deleted fragment. The deletion mask doesn't
// block those addresses because the fragment isn't in the index bitmap. TakeExec tries
// to read from a non-existent fragment.
#[tokio::test]
async fn test_partial_merge_insert_stale_index_fragment_not_exist() {
    let dataset = create_indexed_3frag_dataset().await;

    // Step 2: Partial merge_insert on fragment 1 rows -> fragment 1 drops from bitmap
    let dataset = partial_merge_insert(dataset, 100..200, 999.0).await;

    // Step 3: Update all rows that were in fragment 1, causing fragment 1 to be
    // fully deleted and replaced by a new fragment.
    let update_result = crate::dataset::UpdateBuilder::new(Arc::new((*dataset).clone()))
        .update_where("id >= 'id-0100' AND id < 'id-0200'")
        .unwrap()
        .set("category", "'B'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = update_result.new_dataset;

    // Step 4: Partial merge_insert on the same rows.
    // This should succeed, not fail with "fragment does not exist".
    let dataset = partial_merge_insert(dataset, 100..200, 888.0).await;

    // Verify correctness
    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let all_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("value_a", DataType::Float64, false),
        Field::new("value_b", DataType::Float64, false),
    ]));
    let combined = concat_batches(&all_schema, &batches).unwrap();
    assert_eq!(combined.num_rows(), 300);
}

// Regression test: partial-schema merge_insert followed by update (deleting SOME rows
// in a fragment) followed by partial merge_insert should not produce
// "RecordBatch size mismatch" errors.
//
// The bug: stale btree entries reference deleted rows in a fragment that still exists.
// The deletion mask doesn't block those addresses (fragment not in bitmap). TakeExec
// reads the fragment but the rows have deletion markers, returning 0 rows where N
// were expected.
#[tokio::test]
async fn test_partial_merge_insert_stale_index_batch_size_mismatch() {
    let dataset = create_indexed_3frag_dataset().await;

    // Step 2: Partial merge_insert on fragment 1 rows -> fragment 1 drops from bitmap
    let dataset = partial_merge_insert(dataset, 100..200, 999.0).await;

    // Step 3: Update HALF of the rows that were in fragment 1. Fragment 1 survives
    // but the updated rows are deleted from it (moved to a new fragment).
    let update_result = crate::dataset::UpdateBuilder::new(Arc::new((*dataset).clone()))
        .update_where("id >= 'id-0100' AND id < 'id-0150'")
        .unwrap()
        .set("category", "'B'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = update_result.new_dataset;

    // Step 4: Partial merge_insert targeting the rows that were updated (and thus
    // deleted from fragment 1). Should succeed, not fail with batch size mismatch.
    let dataset = partial_merge_insert(dataset, 100..150, 888.0).await;

    // Verify correctness
    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let all_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("value_a", DataType::Float64, false),
        Field::new("value_b", DataType::Float64, false),
    ]));
    let combined = concat_batches(&all_schema, &batches).unwrap();
    assert_eq!(combined.num_rows(), 300);
}

// Regression test: after a partial-schema merge_insert drops a fragment from the vector
// index bitmap, a vector search should not return duplicate rows. The stale vector index
// data still references the dropped fragment, and the scanner also flat-scans unindexed
// fragments, causing the same rows to appear from both paths.
#[tokio::test]
async fn test_partial_merge_insert_stale_vector_index_duplicates() {
    let dim = 4i32;
    let rows_per_frag = 10usize;
    let num_frags = 3usize;
    let total_rows = rows_per_frag * num_frags;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]));

    let make_batch = |frag_idx: usize, offset: f32| {
        let start = frag_idx * rows_per_frag;
        let ids: Vec<String> = (start..start + rows_per_frag)
            .map(|j| format!("id-{j:04}"))
            .collect();
        let cats: Vec<&str> = vec!["A"; rows_per_frag];
        let values: Vec<f32> = (0..rows_per_frag * dim as usize)
            .map(|i| (start * dim as usize + i) as f32 + offset)
            .collect();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim).unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(cats)),
                Arc::new(vectors),
            ],
        )
        .unwrap()
    };

    // Write 3 fragments
    let batch0 = make_batch(0, 0.0);
    let reader = Box::new(RecordBatchIterator::new([Ok(batch0)], schema.clone()));
    let mut ds = Dataset::write(reader, "memory://vector_stale_test", None)
        .await
        .unwrap();
    for frag_idx in 1..num_frags {
        let batch = make_batch(frag_idx, 0.0);
        let reader = Box::new(RecordBatchIterator::new([Ok(batch)], schema.clone()));
        ds.append(reader, None).await.unwrap();
    }

    // Create IVF_FLAT vector index on vec
    let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    ds.create_index(&["vec"], IndexType::Vector, None, &params, false)
        .await
        .unwrap();

    let ds = Arc::new(ds);

    // Partial merge_insert with (id, vec) on fragment 1 rows - slightly different vectors.
    // This drops fragment 1 from the vector index bitmap.
    let frag1_start = rows_per_frag;
    let ids: Vec<String> = (frag1_start..frag1_start + rows_per_frag)
        .map(|j| format!("id-{j:04}"))
        .collect();
    let sub_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]));
    let values: Vec<f32> = (0..rows_per_frag * dim as usize)
        .map(|i| (frag1_start * dim as usize + i) as f32 + 0.5)
        .collect();
    let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim).unwrap();
    let update_batch = RecordBatch::try_new(
        sub_schema.clone(),
        vec![Arc::new(StringArray::from(ids)), Arc::new(vectors)],
    )
    .unwrap();
    let reader = Box::new(RecordBatchIterator::new([Ok(update_batch)], sub_schema));
    let (ds, _) = MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_reader(reader)
        .await
        .unwrap();

    // KNN search with k = total_rows to retrieve all rows
    let query: Float32Array = (0..dim)
        .map(|i| (frag1_start * dim as usize + i as usize) as f32 + 0.5)
        .collect();
    let results = ds
        .scan()
        .nearest("vec", &query, total_rows)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    // Check no duplicate ids
    let ids = results
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let unique_ids: std::collections::HashSet<&str> =
        (0..ids.len()).map(|i| ids.value(i)).collect();
    assert_eq!(
        unique_ids.len(),
        ids.len(),
        "Found duplicate ids in KNN results: {} unique out of {} total",
        unique_ids.len(),
        ids.len()
    );
}

// Regression test: after a partial-schema merge_insert drops a fragment from the FTS
// index bitmap, a full text search should not return duplicate rows. The stale inverted
// index data still references the dropped fragment, and the scanner also flat-scans
// unindexed fragments, causing the same rows to appear from both paths.
#[tokio::test]
async fn test_partial_merge_insert_stale_fts_index_duplicates() {
    let rows_per_frag = 10usize;
    let num_frags = 3usize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
    ]));

    let make_batch = |frag_idx: usize| {
        let start = frag_idx * rows_per_frag;
        let ids: Vec<String> = (start..start + rows_per_frag)
            .map(|j| format!("id-{j:04}"))
            .collect();
        let cats: Vec<&str> = vec!["A"; rows_per_frag];
        // Every row contains "common" so we can search for it and expect all rows
        let texts: Vec<String> = (start..start + rows_per_frag)
            .map(|j| format!("common unique{j:04}"))
            .collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(cats)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap()
    };

    // Write 3 fragments
    let batch0 = make_batch(0);
    let reader = Box::new(RecordBatchIterator::new([Ok(batch0)], schema.clone()));
    let mut ds = Dataset::write(reader, "memory://fts_stale_test", None)
        .await
        .unwrap();
    for frag_idx in 1..num_frags {
        let batch = make_batch(frag_idx);
        let reader = Box::new(RecordBatchIterator::new([Ok(batch)], schema.clone()));
        ds.append(reader, None).await.unwrap();
    }

    // Create inverted index on text
    let params = InvertedIndexParams::default();
    ds.create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let ds = Arc::new(ds);

    // Partial merge_insert with (id, text) on fragment 1 rows.
    // Text still contains "common" so FTS will find them via both paths.
    // This drops fragment 1 from the inverted index bitmap.
    let frag1_start = rows_per_frag;
    let ids: Vec<String> = (frag1_start..frag1_start + rows_per_frag)
        .map(|j| format!("id-{j:04}"))
        .collect();
    let texts: Vec<String> = (frag1_start..frag1_start + rows_per_frag)
        .map(|j| format!("common updated{j:04}"))
        .collect();
    let sub_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let update_batch = RecordBatch::try_new(
        sub_schema.clone(),
        vec![
            Arc::new(StringArray::from(ids)),
            Arc::new(StringArray::from(texts)),
        ],
    )
    .unwrap();
    let reader = Box::new(RecordBatchIterator::new([Ok(update_batch)], sub_schema));
    let (ds, _) = MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_reader(reader)
        .await
        .unwrap();

    // FTS search for "common" — every row should match exactly once
    let query = FullTextSearchQuery::new("common".to_string());
    let results = ds
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    // Check no duplicate ids
    let ids = results
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let unique_ids: std::collections::HashSet<&str> =
        (0..ids.len()).map(|i| ids.value(i)).collect();
    assert_eq!(
        unique_ids.len(),
        ids.len(),
        "Found duplicate ids in FTS results: {} unique out of {} total",
        unique_ids.len(),
        ids.len()
    );
    // Also verify we got all rows
    assert_eq!(
        unique_ids.len(),
        rows_per_frag * num_frags,
        "Expected {} rows but got {}",
        rows_per_frag * num_frags,
        unique_ids.len()
    );
}

// Companion regression test for issue #6877 on the FTS path.
//
// The FTS prefilter shares `do_create_deletion_mask_row_id` with the
// scalar-index path, so the same stable-row-id bypass that produced
// duplicate rows in merge_insert can produce duplicate hits in FTS search
// after a merge_insert moves rows to unindexed fragments. This test pins
// the contract for the FTS consumer.
#[tokio::test]
async fn test_issue_6877_fts_no_duplicates_stable_row_ids() {
    let rows_per_frag = 10usize;
    let num_frags = 3usize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
    ]));

    let make_batch = |frag_idx: usize| {
        let start = frag_idx * rows_per_frag;
        let ids: Vec<String> = (start..start + rows_per_frag)
            .map(|j| format!("id-{j:04}"))
            .collect();
        let texts: Vec<String> = (start..start + rows_per_frag)
            .map(|j| format!("common unique{j:04}"))
            .collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap()
    };

    let batch0 = make_batch(0);
    let reader = Box::new(RecordBatchIterator::new([Ok(batch0)], schema.clone()));
    let mut ds = Dataset::write(
        reader,
        "memory://fts_stable_row_id_test",
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for frag_idx in 1..num_frags {
        let batch = make_batch(frag_idx);
        let reader = Box::new(RecordBatchIterator::new([Ok(batch)], schema.clone()));
        ds.append(reader, None).await.unwrap();
    }

    let params = InvertedIndexParams::default();
    ds.create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    // Full-schema merge_insert rewriting fragment 1's rows. After this,
    // the original locations are tombstoned and the new locations live in
    // a new (unindexed) fragment; the stable_row_ids are preserved.
    let frag1_start = rows_per_frag;
    let ids: Vec<String> = (frag1_start..frag1_start + rows_per_frag)
        .map(|j| format!("id-{j:04}"))
        .collect();
    let texts: Vec<String> = (frag1_start..frag1_start + rows_per_frag)
        .map(|j| format!("common updated{j:04}"))
        .collect();
    let update_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(ids)),
            Arc::new(StringArray::from(texts)),
        ],
    )
    .unwrap();
    let reader = Box::new(RecordBatchIterator::new([Ok(update_batch)], schema.clone()));
    let (ds, _) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_reader(reader)
        .await
        .unwrap();

    // FTS search for "common" — every row should match exactly once.
    let query = FullTextSearchQuery::new("common".to_string());
    let results = ds
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let ids = results
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let unique_ids: std::collections::HashSet<&str> =
        (0..ids.len()).map(|i| ids.value(i)).collect();
    assert_eq!(
        unique_ids.len(),
        ids.len(),
        "Found duplicate ids in FTS results: {} unique out of {} total",
        unique_ids.len(),
        ids.len()
    );
    assert_eq!(
        unique_ids.len(),
        rows_per_frag * num_frags,
        "Expected {} rows but got {}",
        rows_per_frag * num_frags,
        unique_ids.len()
    );
}

/// Returns rows only from its first scan, simulating a provider whose
/// snapshot changes between scans.
#[derive(Debug)]
struct ChangingScanProvider {
    first_batch: RecordBatch,
    scan_count: Arc<AtomicUsize>,
}

#[async_trait]
impl TableProvider for ChangingScanProvider {
    fn schema(&self) -> Arc<Schema> {
        self.first_batch.schema()
    }

    fn table_type(&self) -> datafusion::logical_expr::TableType {
        datafusion::logical_expr::TableType::Base
    }

    async fn scan(
        &self,
        session: &dyn datafusion::catalog::Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let schema = self.first_batch.schema();
        let scan_number = self.scan_count.fetch_add(1, Ordering::SeqCst);
        let batch = if scan_number == 0 {
            self.first_batch.clone()
        } else {
            RecordBatch::new_empty(schema.clone())
        };
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            futures::stream::iter([Ok(batch)]),
        ));
        let partition = Arc::new(OneShotPartitionStream::new(stream));
        let provider = StreamingTable::try_new(schema, vec![partition])?;
        provider.scan(session, projection, filters, limit).await
    }
}

#[tokio::test]
async fn test_indexed_merge_provider_scans_must_share_a_snapshot() {
    let test_dir = TempStrDir::default();
    let initial = record_batch!(("id", UInt32, [2]), ("value", UInt32, [20])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial.clone())], initial.schema()),
        test_dir.as_str(),
        None,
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
    let source = record_batch!(("id", UInt32, [2]), ("value", UInt32, [200])).unwrap();
    let scan_count = Arc::new(AtomicUsize::new(0));
    let provider: Arc<dyn TableProvider> = Arc::new(ChangingScanProvider {
        first_batch: source,
        scan_count: scan_count.clone(),
    });

    let (dataset, stats) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_provider(provider)
        .await
        .unwrap();

    assert_eq!(scan_count.load(Ordering::SeqCst), 1);
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 0);
    drop(dataset);

    let reopened = Dataset::open(test_dir.as_str()).await.unwrap();
    let batch = reopened.scan().try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<UInt32Type>();
    let values = batch["value"].as_primitive::<UInt32Type>();
    let mut rows = ids
        .values()
        .iter()
        .zip(values.values())
        .map(|(id, value)| (*id, *value))
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(rows, vec![(2, 200)]);
}

/// The plan path scans a provider once per attempt, so neither sizing the
/// source nor planning a second orientation (which FirstSeen deduplicates
/// through its own scan) can consume rows the merge then misses. A second scan
/// of this provider is empty, which would delete every target row.
#[rstest::rstest]
#[tokio::test]
async fn test_plan_merge_provider_scans_must_share_a_snapshot(
    #[values(SourceDedupeBehavior::Fail, SourceDedupeBehavior::FirstSeen)]
    dedupe: SourceDedupeBehavior,
) {
    let test_dir = TempStrDir::default();
    let initial = record_batch!(("id", UInt32, [2, 3]), ("value", UInt32, [20, 30])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial.clone())], initial.schema()),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let source = record_batch!(("id", UInt32, [2]), ("value", UInt32, [200])).unwrap();
    let scan_count = Arc::new(AtomicUsize::new(0));
    let provider: Arc<dyn TableProvider> = Arc::new(ChangingScanProvider {
        first_batch: source,
        scan_count: scan_count.clone(),
    });

    let (dataset, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .source_dedupe_behavior(dedupe)
        .try_build()
        .unwrap()
        .execute_provider(provider)
        .await
        .unwrap();

    assert_eq!(scan_count.load(Ordering::SeqCst), 1);
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_deleted_rows, 1);
    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch["id"].as_primitive::<UInt32Type>().value(0), 2);
    assert_eq!(batch["value"].as_primitive::<UInt32Type>().value(0), 200);
}

/// Running out of memory must not change which source rows a merge sees. A
/// rescannable provider may return different rows to a second scan, so it never
/// builds the hash join with the in-attempt fallback to a target build, which
/// would scan it again. Here the target's size is unknown (a string key) and the
/// source is far larger than the pool, so a source build would exhaust it; a
/// second scan of this provider is empty, which would delete every target row.
#[tokio::test]
async fn test_rescannable_source_is_scanned_once_under_a_small_pool() {
    const MIB: usize = 1024 * 1024;
    const POOL_BYTES: u64 = 16 * MIB as u64;
    const SOURCE_ROWS: usize = 64;
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("payload", DataType::Binary, false),
    ]));
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["k0", "k1", "k2", "k3"])),
            Arc::new(arrow_array::BinaryArray::from(vec![b"t".as_slice(); 4])),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(target)], schema.clone()),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    // k0 and k1 match; the other 62 keys are new. 1 MiB per row puts the
    // source at four times the pool.
    let keys = (0..SOURCE_ROWS)
        .map(|row| {
            if row < 2 {
                format!("k{row}")
            } else {
                format!("new-{row}")
            }
        })
        .collect::<Vec<_>>();
    let payload = vec![7u8; MIB];
    let source = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(keys)),
            Arc::new(arrow_array::BinaryArray::from(vec![
                payload.as_slice();
                SOURCE_ROWS
            ])),
        ],
    )
    .unwrap();
    let scan_count = Arc::new(AtomicUsize::new(0));
    let provider: Arc<dyn TableProvider> = Arc::new(ChangingScanProvider {
        first_batch: source,
        scan_count: scan_count.clone(),
    });

    let mut job = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .conflict_retries(0)
        .try_build()
        .unwrap();
    job.spill_execution_options.mem_pool_size = Some(POOL_BYTES);
    job.spill_session_context = new_session_context(&job.spill_execution_options);
    let (dataset, stats) = job.execute_provider(provider).await.unwrap();

    assert_eq!(scan_count.load(Ordering::SeqCst), 1);
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(stats.num_inserted_rows, (SOURCE_ROWS - 2) as u64);
    assert_eq!(stats.num_deleted_rows, 2);
    let batch = dataset
        .scan()
        .project(&["key"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut keys = batch["key"]
        .as_string::<i32>()
        .iter()
        .map(|key| key.unwrap().to_string())
        .collect::<Vec<_>>();
    keys.sort_unstable();
    assert_eq!(keys.len(), SOURCE_ROWS);
    assert!(keys.contains(&"k0".to_string()) && keys.contains(&"k1".to_string()));
    assert!(!keys.contains(&"k2".to_string()) && !keys.contains(&"k3".to_string()));
}

#[rstest::rstest]
#[case::single_key(vec!["key".to_string()], Some(1))]
#[case::null_key(vec!["key".to_string()], None)]
#[case::composite_key(vec!["key".to_string(), "other_key".to_string()], Some(1))]
#[tokio::test]
async fn test_indexed_merge_insert_overlaid_keys(
    #[case] on: Vec<String>,
    #[case] base_key: Option<i32>,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] use_index: bool,
) {
    let initial = record_batch!(
        ("key", Int32, [Some(0), base_key, Some(2), Some(3)]),
        ("other_key", Int32, [10, 20, 30, 40]),
        ("tag", Utf8, ["base0", "base1", "base2", "base3"])
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(LanceFileVersion::V2_1),
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for column in &on {
        dataset
            .create_index(
                &[column],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }

    let appended = record_batch!(
        ("key", Int32, [4, 5]),
        ("other_key", Int32, [50, 60]),
        ("tag", Utf8, ["base4", "base5"])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(appended)], schema.clone()),
        WriteDestination::Dataset(Arc::new(dataset)),
        Some(WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Deleted offsets must not shift the overlay's physical row selection.
    dataset.delete("key = 0").await.unwrap();
    let dataset = Arc::new(dataset);
    let key_schema = dataset
        .schema()
        .project_by_ids(&[dataset.schema().field("key").unwrap().id], true);
    let mut groups = Vec::new();
    for (fragment_id, offsets, keys) in [
        (0, vec![1], vec![100]),
        // The unchanged key must not be returned by both the index and stale-row scan.
        (1, vec![0, 1], vec![101, 3]),
        // An overlay on an unindexed fragment must still be scanned only once.
        (2, vec![0], vec![200]),
    ] {
        let row_addrs = offsets
            .into_iter()
            .map(|offset| u64::from(RowAddress::new_from_parts(fragment_id, offset)))
            .collect::<Vec<_>>();
        let batch = record_batch!(("_rowaddr", UInt64, row_addrs), ("key", Int32, keys)).unwrap();
        let mut writer = dataset
            .get_fragment(fragment_id as usize)
            .unwrap()
            .write_overlay(&key_schema)
            .await
            .unwrap();
        writer.write_batch(&batch).await.unwrap();
        groups.push(writer.finish().await.unwrap().unwrap());
    }
    let read_version = dataset.version().version;
    let dataset = Dataset::commit(
        WriteDestination::Dataset(dataset),
        Operation::DataOverlay { groups },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();

    // Key 2 was overlaid with 101. Probing its stale index entry must insert.
    let source = record_batch!(
        ("key", Int32, [100, 101, 3, 200, 2]),
        ("other_key", Int32, [20, 30, 40, 50, 30]),
        (
            "tag",
            Utf8,
            ["merged", "merged", "merged", "merged", "inserted"]
        )
    )
    .unwrap();
    let index_join = use_index && on.len() == 1;
    let job = MergeInsertBuilder::try_new(Arc::new(dataset), on)
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .use_index(use_index)
        .try_build()
        .unwrap();
    if index_join {
        let plan = job.explain_plan(None, false).await.unwrap();
        assert!(plan.contains("overlay_stale_rows=3"), "{plan}");
    }
    let (dataset, stats) = job
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(source.slice(0, 2)), Ok(source.slice(2, 3))],
            schema,
        )))
        .await
        .unwrap();

    assert_eq!(stats.num_updated_rows, 4);
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
    for (key, other_key, tag) in [
        (100, 20, "merged"),
        (101, 30, "merged"),
        (3, 40, "merged"),
        (200, 50, "merged"),
        (5, 60, "base5"),
        (2, 30, "inserted"),
    ] {
        assert_eq!(
            dataset
                .count_rows(Some(format!(
                    "key = {key} AND other_key = {other_key} AND tag = '{tag}'"
                )))
                .await
                .unwrap(),
            1,
        );
    }
}

/// Outer-join nullability in the condition schema must not trigger primary-key
/// validation, including when the primary key is nested.
/// <https://github.com/lance-format/lance/issues/11211>
/// <https://github.com/lance-format/lance/issues/11279>
#[rstest::rstest]
#[case::flat(false)]
#[case::nested(true)]
#[tokio::test]
async fn test_indexed_merge_insert_update_if_primary_key(#[case] is_nested: bool) {
    let id_field =
        Field::new("id", DataType::Utf8, false).with_metadata(std::collections::HashMap::from([(
            lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
            "true".to_string(),
        )]));
    let info_fields = arrow_schema::Fields::from(vec![id_field.clone()]);
    // The nested case joins on a separate top-level column; nested join keys
    // are not supported by merge_insert.
    let join_key = if is_nested { "key" } else { "id" };
    let mut fields = if is_nested {
        vec![
            Field::new(join_key, DataType::Utf8, false),
            Field::new("info", DataType::Struct(info_fields.clone()), false),
        ]
    } else {
        vec![id_field]
    };
    fields.push(Field::new("ts", DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let batch = |ids: &[&str], timestamps: &[i64]| {
        let ids = Arc::new(StringArray::from(ids.to_vec()));
        let mut columns: Vec<ArrayRef> = vec![ids.clone()];
        if is_nested {
            columns.push(Arc::new(StructArray::new(
                info_fields.clone(),
                vec![ids],
                None,
            )));
        }
        columns.push(Arc::new(Int64Array::from(timestamps.to_vec())));
        RecordBatch::try_new(schema.clone(), columns).unwrap()
    };

    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch(&["a", "b", "d"], &[1, 1, 1]))], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 3);
    ds.create_index(
        &[join_key],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);

    let (ds, stats) = MergeInsertBuilder::try_new(ds.clone(), vec![join_key.to_string()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, "target.ts <= source.ts").unwrap())
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(batch(&["b", "c", "d"], &[2, 2, 0]))],
            schema.clone(),
        )))
        .await
        .unwrap();
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(stats.num_updated_rows, 1);
    let actual = ds
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            join_key.to_string(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected = batch(&["a", "b", "c", "d"], &[1, 2, 2, 1]);
    assert_eq!(actual.columns(), expected.columns());
    ds.schema().verify_primary_key().unwrap();
    assert_eq!(ds.schema().unenforced_primary_key().len(), 1);
}

#[rstest::rstest]
#[tokio::test]
async fn srid_v2_indexed_merge_insert_skips_unmatched_spilled_lineage(
    #[values(true, false)] use_index_join: bool,
) {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::rowids::{
        INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
    };
    use crate::dataset::{ReadParams, builder::DatasetBuilder};
    use arrow_array::types::Int64Type;
    use lance_io::{storage::StorageParams, utils::tracking_store::IOTracker};
    use lance_table::format::RowIdMeta;

    let tmp = TempStrDir::default();
    let path = tmp.as_str();
    let prefix = if path.starts_with('/') { "" } else { "/" };
    let uri = format!("file-object-store://{prefix}{path}");

    let full_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
        Field::new("extra", DataType::Int64, false),
    ]));
    let make_full = |ids: &[i64], vals: &[i64], extras: &[i64]| {
        RecordBatch::try_new(
            full_schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(Int64Array::from(vals.to_vec())),
                Arc::new(Int64Array::from(extras.to_vec())),
            ],
        )
        .unwrap()
    };

    // 4 initial fragments (10 rows each), compacted into 4 spilled-lineage fragments
    // with scattered deletions + 1 unindexed trailing fragment.
    let init_batches: Vec<_> = (0..4)
        .map(|f| {
            let base = f * 10;
            let ids: Vec<i64> = (base..base + 10).collect();
            let vals: Vec<i64> = ids.iter().map(|&id| id * 10).collect();
            let extras: Vec<i64> = ids.iter().map(|&id| id * 100).collect();
            Ok(make_full(&ids, &vals, &extras))
        })
        .collect();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(init_batches, full_schema.clone()),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.update_config([
        (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
        (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
    ])
    .await
    .unwrap();
    ds.delete("id IN (1, 11, 21, 31)").await.unwrap();
    compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 9,
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(ds.fragments().len(), 4);
    assert!(
        ds.fragments()
            .iter()
            .all(|f| matches!(f.row_id_meta, Some(RowIdMeta::Column)))
    );
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // Delete a row inside an indexed fragment + append an unindexed fragment.
    ds.delete("id = 2").await.unwrap();
    let tail = make_full(&[100, 101], &[1000, 1010], &[10000, 10100]);
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(tail)], full_schema.clone()),
        WriteDestination::Dataset(Arc::new(ds)),
        Some(WriteParams {
            mode: WriteMode::Append,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Identify the exact fragment holding `id = 0` (compaction order across
    // parallel tasks is not guaranteed to keep fragment 0 first), plus the
    // unindexed tail fragment; the remaining 3 indexed fragments must never be read.
    let matched_frag_id = {
        let mut scan = ds.scan();
        scan.project(&["id"])
            .unwrap()
            .with_row_address()
            .filter("id = 0")
            .unwrap();
        let b = scan.try_into_batch().await.unwrap();
        let addr = b
            .column_by_name(lance_core::ROW_ADDR)
            .unwrap()
            .as_primitive::<UInt64Type>()
            .value(0);
        u64::from(RowAddress::from(addr).fragment_id())
    };
    let tail_frag_id = ds.fragments().last().unwrap().id;
    let untouched_data_files: std::collections::HashSet<String> = ds
        .fragments()
        .iter()
        .filter(|f| f.id != matched_frag_id && f.id != tail_frag_id)
        .flat_map(|f| f.files.iter().map(|df| df.path.clone()))
        .collect();
    assert_eq!(untouched_data_files.len(), 3);

    // 1. Full-schema upsert (`add_row_addr` carried internally for SRID deletions).
    // Measure I/O over `execute_uncommitted_batches` (IndexJoinExec, or the legacy
    // MapIndexExec -> FilteredReadExec -> SortMergeJoin -> Merger, then write ->
    // apply_deletions), isolating the query/execution pipeline from CommitBuilder's
    // manifest-level spilled-lineage resolution.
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
    io.incremental_stats();
    let src = make_full(&[0, 2, 100, 200], &[999, 222, 888, 777], &[9, 2, 8, 7]);
    let uncommitted = MergeInsertBuilder::try_new(cold.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .use_index_join(use_index_join)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![src])
        .await
        .unwrap();
    // id=0 and id=100 updated; id=2 (deleted) and id=200 inserted.
    assert_eq!(uncommitted.stats.num_updated_rows, 2);
    assert_eq!(uncommitted.stats.num_inserted_rows, 2);
    let touched_untouched: Vec<_> = io
        .incremental_stats()
        .requests
        .into_iter()
        .filter(|r| {
            untouched_data_files
                .iter()
                .any(|p| r.path.as_ref().ends_with(p))
        })
        .collect();
    assert!(
        touched_untouched.is_empty(),
        "V2 SRID merge_insert execution must not read unmatched fragments' spilled lineage/data files: {touched_untouched:?}"
    );
    let ds_after_full = Arc::new(
        crate::dataset::write::CommitBuilder::new(cold)
            .execute(uncommitted.transaction)
            .await
            .unwrap(),
    );

    // 2. Partial-schema update (`add_row_addr = true`, preserves `extra` column).
    let partial_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let partial = RecordBatch::try_new(
        partial_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![3, 101])),
            Arc::new(Int64Array::from(vec![3333, 10101])),
        ],
    )
    .unwrap();
    let (ds_after_partial, stats2) =
        MergeInsertBuilder::try_new(ds_after_full, vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(partial)],
                partial_schema,
            )))
            .await
            .unwrap();
    assert_eq!(stats2.num_updated_rows, 2);
    assert_eq!(stats2.num_inserted_rows, 0);

    let check = ds_after_partial
        .scan()
        .filter("id IN (0, 2, 3, 100, 101, 200)")
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "id".to_string(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        check
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values(),
        &[0, 2, 3, 100, 101, 200]
    );
    assert_eq!(
        check
            .column_by_name("val")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values(),
        &[999, 222, 3333, 888, 10101, 777]
    );
    assert_eq!(
        check
            .column_by_name("extra")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values(),
        &[9, 2, 300, 8, 10100, 7]
    );
}

#[rstest::rstest]
#[tokio::test]
async fn srid_v2_indexed_merge_insert_fails_closed_on_oob_index_hit(
    #[values(true, false)] use_index_join: bool,
) {
    let tmp = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let make_batch = |ids: &[i64], vals: &[i64]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(Int64Array::from(vals.to_vec())),
            ],
        )
        .unwrap()
    };
    let mut ds = Dataset::write(
        RecordBatchIterator::new(
            [Ok(make_batch(&[0, 1, 2, 3], &[10, 20, 30, 40]))],
            schema.clone(),
        ),
        tmp.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let version_before = ds.version().version;

    // Simulate a corrupt/stale covered fragment whose manifest physical_rows is
    // smaller than the BTree index hit offset (id=3 sits at offset 3).
    let mut corrupted = ds.clone();
    let manifest = Arc::make_mut(&mut corrupted.manifest);
    Arc::make_mut(&mut manifest.fragments)[0].physical_rows = Some(2);

    let err = MergeInsertBuilder::try_new(Arc::new(corrupted), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .use_index_join(use_index_join)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(make_batch(&[3], &[999]))],
            schema,
        )))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("physical_offset=3"),
        "expected fail-closed OOB error, got: {err}"
    );
    // Table on disk must remain at the exact pre-failure version (zero duplicates committed).
    let reopened = Dataset::open(tmp.as_str()).await.unwrap();
    assert_eq!(reopened.version().version, version_before);
    assert_eq!(reopened.count_rows(None).await.unwrap(), 4);
}

#[tokio::test]
async fn srid_v2_indexed_merge_insert_compaction_fri_overlays_and_composite() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::Operation;
    use arrow_array::record_batch;
    use lance_core::ROW_ADDR;

    let tmp = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("bucket", DataType::Int32, false),
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
    ]));
    let make_batch = |buckets: &[i32], ids: &[i32], vals: &[i32]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(buckets.to_vec())),
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(Int32Array::from(vals.to_vec())),
            ],
        )
        .unwrap()
    };

    // 3 fragments × 4 rows with SRID enabled.
    let init_batches = vec![
        Ok(make_batch(&[0, 1, 0, 1], &[0, 1, 2, 3], &[10, 11, 12, 13])),
        Ok(make_batch(&[0, 1, 0, 1], &[4, 5, 6, 7], &[14, 15, 16, 17])),
        Ok(make_batch(
            &[0, 1, 0, 1],
            &[8, 9, 10, 11],
            &[18, 19, 20, 21],
        )),
    ];
    let mut ds = Dataset::write(
        RecordBatchIterator::new(init_batches, schema.clone()),
        tmp.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for col in ["bucket", "id"] {
        ds.create_index(
            &[col],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    }
    // Delete rows and compact with FRI (defer_index_remap = true) so BTree
    // addresses must be remapped through FRI.
    ds.delete("id IN (1, 5, 9)").await.unwrap();
    compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 16,
            materialize_deletions_threshold: 0.0,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(ds.fragments().len(), 1);
    let compacted_frag_id = ds.fragments()[0].id as u32;

    // Commit a data overlay changing `id` on physical offset 0 (row id=0 -> id=100).
    let ds = Arc::new(ds);
    let id_field_id = ds.schema().field("id").unwrap().id;
    let overlay_schema = ds.schema().project_by_ids(&[id_field_id], true);
    let overlay_addr = u64::from(RowAddress::new_from_parts(compacted_frag_id, 0));
    let overlay_batch =
        record_batch!((ROW_ADDR, UInt64, [overlay_addr]), ("id", Int32, [100])).unwrap();
    let mut writer = ds
        .get_fragment(compacted_frag_id as usize)
        .unwrap()
        .write_overlay(&overlay_schema)
        .await
        .unwrap();
    writer.write_batch(&overlay_batch).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let read_version = ds.version().version;
    let ds = Arc::new(
        Dataset::commit(
            WriteDestination::Dataset(ds),
            Operation::DataOverlay {
                groups: vec![group],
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

    // Multi-batch source with coarse-to-fine composite key `["bucket", "id"]`:
    // - batch 1 hits (0, 2) [FRI-remapped], (0, 100) [overlay-updated key],
    //   and (0, 0) [stale old key that must NOT match the overlaid row!]
    // - batch 2 hits (0, 2) again (cross-batch candidate dedup under FirstSeen)
    //   and (1, 7) [FRI-remapped].
    let src_batches = vec![
        Ok(make_batch(&[0, 0, 0], &[2, 100, 0], &[200, 1000, 500])),
        Ok(make_batch(&[0, 1], &[2, 7], &[201, 700])),
    ];
    let (merged, stats) =
        MergeInsertBuilder::try_new(ds, vec!["bucket".to_string(), "id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .source_dedupe_behavior(SourceDedupeBehavior::FirstSeen)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(src_batches, schema)))
            .await
            .unwrap();

    // Updated: (0, 2), (0, 100), (1, 7); Inserted: (0, 0).
    assert_eq!(stats.num_updated_rows, 3);
    assert_eq!(stats.num_inserted_rows, 1);

    let out = merged
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "id".to_string(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = out
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values();
    let vals = out
        .column_by_name("val")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values();
    assert_eq!(ids, &[0, 2, 3, 4, 6, 7, 8, 10, 11, 100]);
    assert_eq!(vals, &[500, 200, 13, 14, 16, 700, 18, 20, 21, 1000]);
}

#[tokio::test]
async fn test_indexed_merge_reduces_remote_io_and_probe_overhead() {
    use std::fmt::{Display, Formatter};
    use std::ops::Range;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use arrow_array::{Int64Array, StringArray};
    use bytes::Bytes;
    use futures::stream::BoxStream;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
        ObjectMeta, PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult, StorageBackend,
        StorageParams,
    };

    #[derive(Default, Debug)]
    struct IoStats {
        enabled: AtomicBool,
        data_get_calls: AtomicU64,
        data_get_bytes: AtomicU64,
        index_get_calls: AtomicU64,
        index_get_bytes: AtomicU64,
    }

    impl IoStats {
        fn reset_and_enable(&self) {
            self.data_get_calls.store(0, Ordering::SeqCst);
            self.data_get_bytes.store(0, Ordering::SeqCst);
            self.index_get_calls.store(0, Ordering::SeqCst);
            self.index_get_bytes.store(0, Ordering::SeqCst);
            self.enabled.store(true, Ordering::SeqCst);
        }

        fn record_read(&self, path: &str, bytes: u64) {
            if !self.enabled.load(Ordering::Acquire) {
                return;
            }
            if path.contains("/data/") {
                self.data_get_calls.fetch_add(1, Ordering::Relaxed);
                self.data_get_bytes.fetch_add(bytes, Ordering::Relaxed);
            } else if path.contains("/_indices/") {
                self.index_get_calls.fetch_add(1, Ordering::Relaxed);
                self.index_get_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    #[derive(Debug)]
    struct CountingDelayStore {
        inner: Arc<dyn StorageBackend>,
        stats: Arc<IoStats>,
        io_delay: Duration,
    }

    impl Display for CountingDelayStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingDelayStore({})", self.inner)
        }
    }

    #[async_trait]
    impl StorageBackend for CountingDelayStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            if self.stats.enabled.load(Ordering::Acquire) && !self.io_delay.is_zero() {
                tokio::time::sleep(self.io_delay).await;
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            if self.stats.enabled.load(Ordering::Acquire) && !self.io_delay.is_zero() {
                tokio::time::sleep(self.io_delay).await;
            }
            let result = self.inner.get_opts(location, options).await?;
            let bytes = result.range.end.saturating_sub(result.range.start);
            self.stats.record_read(location.as_ref(), bytes);
            Ok(result)
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            if self.stats.enabled.load(Ordering::Acquire) && !self.io_delay.is_zero() {
                tokio::time::sleep(self.io_delay).await;
            }
            let out = self.inner.get_ranges(location, ranges).await?;
            let bytes: u64 = out.iter().map(|b| b.len() as u64).sum();
            self.stats.record_read(location.as_ref(), bytes);
            Ok(out)
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> StorageResult<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct CountingDelayWrapper {
        stats: Arc<IoStats>,
        io_delay: Duration,
    }

    impl BackendWrapper for CountingDelayWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(CountingDelayStore {
                inner: original,
                stats: self.stats.clone(),
                io_delay: self.io_delay,
            })
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // Semi-compressible ~200 KiB wide-row payload (~40–50 KiB compressed/row).
    let make_batch = |ids: &[i64]| -> RecordBatch {
        let mut payloads = Vec::with_capacity(ids.len());
        for &id in ids {
            let mut s = String::with_capacity(200 * 1024);
            for k in 0..2000 {
                let h = ((id as u64).wrapping_mul(6364136223846793005)
                    ^ (k as u64).wrapping_mul(1442695040888963407))
                .rotate_left(17);
                s.push_str(&format!(
                    "tok={:016x},field=wide_payload_{:04},seq={:04};",
                    h,
                    id % 997,
                    k
                ));
            }
            payloads.push(s);
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(StringArray::from(payloads)),
            ],
        )
        .unwrap()
    };

    // 400 indexed rows (4 fragments) + 100 unindexed rows (2 fragments).
    let indexed_ids: Vec<i64> = (0..400).collect();
    let unindexed_ids: Vec<i64> = (400..500).collect();
    let indexed_batch = make_batch(&indexed_ids);
    let unindexed_batch = make_batch(&unindexed_ids);

    for (label, when_matched, expected_updated) in [
        ("insert_only", WhenMatched::DoNothing, 0_u64),
        ("upsert_all", WhenMatched::UpdateAll, 32_u64),
    ] {
        let stats = Arc::new(IoStats::default());
        let wrapper = Arc::new(CountingDelayWrapper {
            stats: stats.clone(),
            io_delay: Duration::from_millis(15),
        });
        let store_params = StorageParams {
            backend_wrappers: vec![wrapper],
            ..Default::default()
        };
        let uri = format!("memory://remote_io_merge_bench_{label}");
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(indexed_batch.clone())], schema.clone()),
            &uri,
            Some(WriteParams {
                max_rows_per_file: 100,
                store_params: Some(store_params.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(vec![Ok(unindexed_batch.clone())], schema.clone()),
            Some(WriteParams {
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let mut ds_arc = Arc::new(ds);
        for round in 0..2_usize {
            let round_label = if round == 0 { "cold" } else { "warm" };
            let mut round_ids = Vec::with_capacity(128);
            round_ids.extend(0..24);
            round_ids.extend(400..408);
            let new_base = 1000 + (round as i64) * 1000;
            round_ids.extend(new_base..(new_base + 96));
            let round_batch = make_batch(&round_ids);
            let single_row_batches: Vec<_> = (0..round_batch.num_rows())
                .map(|r| Ok(round_batch.slice(r, 1)))
                .collect();

            let mut job = MergeInsertBuilder::try_new(ds_arc.clone(), vec!["id".into()])
                .unwrap()
                .when_matched(when_matched.clone())
                .when_not_matched(WhenNotMatched::InsertAll)
                .try_build()
                .unwrap();
            let scope = analysis::AnalysisScope::observing_subplan_starts(job.dataset.uri());
            let session = &job.spill_session_context;
            job.spill_session_context = SessionContext::new_with_config_rt(
                session.copied_config().with_extension(scope.clone()),
                session.runtime_env(),
            );

            stats.reset_and_enable();
            let t0 = Instant::now();
            let (updated, merge_stats) = job
                .execute_reader(Box::new(RecordBatchIterator::new(
                    single_row_batches,
                    schema.clone(),
                )))
                .await
                .unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            ds_arc = updated;

            let plans = scope.plans();
            let probe_compute_ms: f64 = plans
                .iter()
                .find(|p| p.purpose == "index_probe")
                .and_then(|p| {
                    p.execution
                        .operators
                        .iter()
                        .find(|op| op.name == "MapIndexExec")
                })
                .map(|op| {
                    op.metrics
                        .iter()
                        .filter_map(|m| match (&*m.name, &m.value) {
                            ("elapsed_compute", ExecutionMetricValue::Time(t)) => {
                                Some(t.as_secs_f64() * 1000.0)
                            }
                            _ => None,
                        })
                        .sum()
                })
                .unwrap_or(0.0);

            let data_get_calls = stats.data_get_calls.load(Ordering::SeqCst);
            let data_get_bytes = stats.data_get_bytes.load(Ordering::SeqCst);
            let index_get_calls = stats.index_get_calls.load(Ordering::SeqCst);
            let index_get_bytes = stats.index_get_bytes.load(Ordering::SeqCst);
            tracing::info!(
                mode = label,
                round = round_label,
                wall_ms,
                probe_compute_ms,
                data_get_calls,
                data_get_kib = data_get_bytes as f64 / 1024.0,
                index_get_calls,
                index_get_kib = index_get_bytes as f64 / 1024.0,
                inserted = merge_stats.num_inserted_rows,
                updated = merge_stats.num_updated_rows,
                "simulated remote I/O merge_insert metrics"
            );
            assert_eq!(merge_stats.num_inserted_rows, 96);
            assert_eq!(merge_stats.num_updated_rows, expected_updated);
            // Key-only target projection must avoid reading the 200 KiB target payloads
            // (~2.7+ MiB compressed on baseline; key-only reads stay well under 256 KiB).
            assert!(
                data_get_bytes < 256 * 1024,
                "expected key-only target reads < 256 KiB for {label}/{round_label}, got {data_get_bytes} bytes"
            );
        }
    }
}

/// A target for index-join tests: an indexed, nullable `id` and an
/// unindexed `bucket = id % 4`, over three fragments with a deletion in the
/// middle one, plus a fourth fragment appended after the index was built.
async fn index_join_target(index_type: IndexType, stable_row_ids: bool) -> Dataset {
    let write_params = WriteParams {
        enable_stable_row_ids: stable_row_ids,
        max_rows_per_file: 10,
        ..Default::default()
    };
    let batch = |ids: std::ops::Range<i64>| {
        RecordBatch::try_new(
            index_join_schema(),
            vec![
                Arc::new(Int64Array::from_iter_values(ids.clone())),
                Arc::new(Int32Array::from_iter_values(
                    ids.clone().map(|id| (id % 4) as i32),
                )),
                Arc::new(StringArray::from_iter_values(
                    ids.map(|id| format!("old{id}")),
                )),
            ],
        )
        .unwrap()
    };
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch(0..30))], index_join_schema()),
        "memory://",
        Some(write_params.clone()),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        index_type,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds.delete("id = 13").await.unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(batch(30..40))], index_join_schema()),
        Some(write_params),
    )
    .await
    .unwrap();
    ds
}

fn index_join_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("bucket", DataType::Int32, true),
        Field::new("value", DataType::Utf8, true),
    ]))
}

async fn sorted_rows(ds: &Dataset, columns: &[&str]) -> RecordBatch {
    let mut scanner = ds.scan();
    scanner
        .order_by(Some(
            columns
                .iter()
                .map(|column| ColumnOrdering::asc_nulls_first(column.to_string()))
                .collect(),
        ))
        .unwrap();
    scanner.try_into_batch().await.unwrap()
}

/// A full-schema merge on an indexed key joins through the index and leaves
/// the same table as the hash join: deleted rows and null keys never
/// match, and rows in the unindexed fragment are still found.
#[rstest::rstest]
#[case::upsert(WhenMatched::UpdateAll, true)]
#[case::update(WhenMatched::UpdateAll, false)]
#[case::insert(WhenMatched::DoNothing, true)]
#[case::delete(WhenMatched::Delete, false)]
#[case::delete_and_insert(WhenMatched::Delete, true)]
#[tokio::test]
async fn test_index_join_matches_hash_join(
    #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
    #[values(false, true)] stable_row_ids: bool,
    #[case] when_matched: WhenMatched,
    #[case] insert: bool,
) {
    // 13 is deleted, 35 is unindexed, and 50 and null are new.
    let source = RecordBatch::try_new(
        index_join_schema(),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(13),
                Some(25),
                Some(35),
                Some(50),
                None,
                Some(7),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(3),
                Some(2),
                Some(0),
                Some(0),
            ])),
            Arc::new(StringArray::from_iter_values(
                (0..7).map(|row| format!("new{row}")),
            )),
        ],
    )
    .unwrap();

    let mut results = Vec::new();
    // The index join, the legacy index probe its kill switch keeps, and the hash join.
    for (use_index, use_index_join) in [(true, true), (true, false), (false, true)] {
        let ds = Arc::new(index_join_target(index_type, stable_row_ids).await);
        let target_fragments = ds.fragments().len();
        let job = MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
            .unwrap()
            .when_matched(when_matched.clone())
            .when_not_matched(if insert {
                WhenNotMatched::InsertAll
            } else {
                WhenNotMatched::DoNothing
            })
            .use_index(use_index)
            .use_index_join(use_index_join)
            .try_build()
            .unwrap();
        let index_join = use_index && use_index_join;
        match job.explain_plan(None, false).await {
            Ok(plan) => assert_eq!(plan.contains("IndexJoin"), index_join, "{plan}"),
            // Only the legacy index probe cannot be explained.
            Err(error) => assert!(use_index && !use_index_join, "{error}"),
        }
        let (ds, stats) = job
            .execute_reader(Box::new(RecordBatchIterator::new(
                // Interleave inserts and updates across probe batches.
                [
                    Ok(source.slice(0, 2)),
                    Ok(source.slice(2, 4)),
                    Ok(source.slice(6, 1)),
                ],
                source.schema(),
            )))
            .await
            .unwrap();
        if stable_row_ids && matches!(when_matched, WhenMatched::UpdateAll) {
            // Even without spilling, the index join's bounded splitter writes one
            // fragment per group. The other paths put all the rows in one. The
            // legacy path does not report `num_files_written`.
            let written = if index_join && insert { 2 } else { 1 };
            assert_eq!(ds.fragments().len(), target_fragments + written);
            let rows = ds
                .scan()
                .project(&["id"])
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            let keys = rows["id"].as_primitive::<arrow_array::types::Int64Type>();
            let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(ids.null_count(), 0);
            for (key, &id) in keys.iter().zip(ids.values()) {
                match key {
                    Some(13 | 50) | None => assert!(id >= 40, "insert reused ID {id}"),
                    Some(key) => assert_eq!(id, key as u64, "update changed a stable ID"),
                }
            }
        }
        results.push((
            sorted_rows(&ds, &["id", "value"]).await,
            stats.num_updated_rows,
            stats.num_inserted_rows,
            stats.num_deleted_rows,
        ));
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(results[1], results[2]);
}

/// One source row expands past a normal 8192-row batch. Every copy must carry
/// the matched target's identity, including across output file boundaries.
#[tokio::test]
async fn test_index_join_stable_id_fanout() {
    const ROWS: usize = 8193;
    let batch = record_batch!(
        ("key", Int32, vec![1; ROWS]),
        ("payload", Utf8, vec!["old"; ROWS])
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 4096))], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 4096,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let created = ds.version().version;
    ds.append(
        RecordBatchIterator::new([Ok(batch.slice(4096, ROWS - 4096))], batch.schema()),
        None,
    )
    .await
    .unwrap();
    let appended = ds.version().version;
    ds.update_config([
        (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
        (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
    ])
    .await
    .unwrap();
    compact_files(&mut ds, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(matches!(
        ds.fragments()[0].row_id_meta,
        Some(lance_table::format::RowIdMeta::Column)
    ));
    ds.create_index(
        &["key"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let payload = "x".repeat(4096);
    let source = record_batch!(("key", Int32, [1]), ("payload", Utf8, [payload.as_str()])).unwrap();
    let job = MergeInsertBuilder::try_new(Arc::new(ds), vec!["key".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .with_params(&WriteParams {
            max_rows_per_file: 4096,
            ..Default::default()
        })
        .try_build()
        .unwrap();
    let plan = job.explain_plan(None, false).await.unwrap();
    assert!(plan.contains("IndexJoin"), "{plan}");
    let (merged, stats) = job.execute_batches(vec![source]).await.unwrap();
    assert_eq!(stats.num_updated_rows, ROWS as u64);
    assert!(merged.fragments().len() > 1);
    let mut scan = merged.scan();
    scan.project(&["payload", ROW_CREATED_AT_VERSION])
        .unwrap()
        .with_row_id();
    let mut stream = scan.try_into_stream().await.unwrap();
    let mut seen = RoaringBitmap::new();
    while let Some(batch) = stream.try_next().await.unwrap() {
        let ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        let versions = batch[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
        let values = batch["payload"].as_string::<i32>();
        for row in 0..batch.num_rows() {
            let id = u32::try_from(ids.value(row)).unwrap();
            assert!(seen.insert(id));
            assert_eq!(
                versions.value(row),
                if id < 4096 { created } else { appended }
            );
            assert_eq!(values.value(row), payload);
        }
    }
    assert_eq!(seen, RoaringBitmap::from_iter(0..ROWS as u32));
}

/// Commit `overlay`, a row address followed by its replacement key, over the
/// one fragment that holds the row.
async fn commit_key_overlay(ds: Arc<Dataset>, overlay: RecordBatch) -> Arc<Dataset> {
    let addr = RowAddress::from(overlay[ROW_ADDR].as_primitive::<UInt64Type>().value(0));
    let key = overlay.schema().field(1).name().clone();
    let schema = ds
        .schema()
        .project_by_ids(&[ds.schema().field(&key).unwrap().id], true);
    let mut writer = ds
        .get_fragment(addr.fragment_id() as usize)
        .unwrap()
        .write_overlay(&schema)
        .await
        .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let version = ds.version().version;
    Arc::new(
        Dataset::commit(
            WriteDestination::Dataset(ds),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap(),
    )
}

/// Randomize both the history and the probe order. The two plans may assign
/// fresh IDs in different orders, so compare old identities against each
/// plan's own pre-merge snapshot.
#[rstest::rstest]
#[tokio::test]
async fn test_index_join_randomized_history(#[values(3, 17, 42)] seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut keys: Vec<i64> = (0..30).filter(|&k| k != 13).collect();
    keys.shuffle(&mut rng);
    let (deleted, changed, overlaid) = (keys[0], keys[1], keys[2]);
    let mut source_keys = keys[..8].to_vec();
    source_keys.extend([13, 35, 40, 100, 101, 102]);
    source_keys.shuffle(&mut rng);
    let batch = |keys: Vec<i64>| {
        let n = keys.len();
        record_batch!(
            ("id", Int64, keys),
            ("bucket", Int32, vec![5; n]),
            ("value", Utf8, vec!["new"; n])
        )
        .unwrap()
    };
    let source = batch(source_keys);
    enum Step {
        Append,
        Delete,
        Update,
        Compact,
    }
    let mut history = [Step::Append, Step::Delete, Step::Update, Step::Compact];
    history.shuffle(&mut rng);
    let mut results = Vec::new();
    for use_index in [true, false] {
        let mut ds = index_join_target(IndexType::BTree, true).await;
        for step in &history {
            match step {
                Step::Append => {
                    let append = batch(vec![40, 41]);
                    let schema = append.schema();
                    ds.append(RecordBatchIterator::new([Ok(append)], schema), None)
                        .await
                        .unwrap();
                }
                Step::Delete => {
                    ds.delete(&format!("id = {deleted}")).await.unwrap();
                }
                Step::Update => {
                    let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
                        .update_where(&format!("id = {changed}"))
                        .unwrap()
                        .set("id", "100")
                        .unwrap()
                        .build()
                        .unwrap()
                        .execute()
                        .await
                        .unwrap();
                    ds = Arc::unwrap_or_clone(updated.new_dataset);
                }
                Step::Compact => {
                    compact_files(&mut ds, CompactionOptions::default(), None)
                        .await
                        .unwrap();
                }
            }
        }
        let ds = Arc::new(ds);
        let row = ds
            .scan()
            .filter(&format!("id = {overlaid}"))
            .unwrap()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let addr = row[ROW_ADDR].as_primitive::<UInt64Type>().value(0);
        let ds = commit_key_overlay(
            ds,
            record_batch!((ROW_ADDR, UInt64, [addr]), ("id", Int64, [101])).unwrap(),
        )
        .await;

        let before = ds
            .scan()
            .project(&["id", ROW_CREATED_AT_VERSION])
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let before_ids = before[ROW_ID].as_primitive::<UInt64Type>();
        let before_versions = before[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
        let original: HashMap<_, _> = before["id"]
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .enumerate()
            .map(|(i, &key)| (key, (before_ids.value(i), before_versions.value(i))))
            .collect();
        let next_id = ds.manifest.next_row_id;
        let job = MergeInsertBuilder::try_new(ds, vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .use_index(use_index)
            .try_build()
            .unwrap();
        let plan = job.explain_plan(None, false).await.unwrap();
        assert_eq!(plan.contains("IndexJoin"), use_index, "{plan}");
        let (merged, stats) = job
            .execute_batches(vec![
                source.slice(0, 6),
                source.slice(6, source.num_rows() - 6),
            ])
            .await
            .unwrap();
        let mut scan = merged.scan();
        scan.project(&["id", "bucket", "value", ROW_CREATED_AT_VERSION])
            .unwrap()
            .with_row_id()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_first("id".into())]))
            .unwrap();
        let rows = scan.try_into_batch().await.unwrap();
        let ids = rows[ROW_ID].as_primitive::<UInt64Type>();
        let created = rows[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
        let mut fresh = HashSet::new();
        for (i, &key) in rows["id"]
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .enumerate()
        {
            let id = ids.value(i);
            if let Some(&old) = original.get(&key) {
                assert_eq!(old, (id, created.value(i)), "seed {seed}, key {key}");
            } else {
                assert_eq!(created.value(i), merged.version().version);
                assert!(id >= next_id && fresh.insert(id));
            }
        }
        assert_eq!(fresh.len(), 5); // deleted, changed, overlaid, 13 and 102
        results.push((
            rows.project(
                &["id", "bucket", "value", ROW_CREATED_AT_VERSION]
                    .map(|name| rows.schema().index_of(name).unwrap()),
            )
            .unwrap(),
            stats.num_updated_rows,
            stats.num_inserted_rows,
        ));
    }
    assert_eq!(results[0], results[1], "seed {seed}");
}

/// Legacy btree segments report row ids, which under stable row ids the
/// join must translate to addresses. An update first moves the row with
/// value 9 out of its indexed fragment, and an overlay changes the key of the
/// row with value 11 in place, so neither old posting may match.
/// The join resolves matched IDs without building a table-wide row ID index.
#[rstest::rstest]
#[tokio::test]
async fn test_index_join_legacy_row_id_segments(
    #[values(WhenMatched::UpdateAll, WhenMatched::Delete)] when_matched: WhenMatched,
) {
    let source = record_batch!(("value", Int32, [10, 9, 100, 20, 11, 200])).unwrap();
    let mut results = Vec::new();
    for use_index in [true, false] {
        let dir =
            crate::utils::test::copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance")
                .unwrap();
        let mut ds = Dataset::open(&dir.path_str()).await.unwrap();
        // With two live segments the logical index filters moved postings
        // before the join sees them. Keep the segment whose IDs differ from addresses.
        ds.delete("_rowid < 8").await.unwrap();
        let ds = crate::dataset::UpdateBuilder::new(Arc::new(ds))
            .update_where("value = 9")
            .unwrap()
            .set("value", "100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let row = ds
            .scan()
            .filter("value = 11")
            .unwrap()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let addr = row[ROW_ADDR].as_primitive::<UInt64Type>().value(0);
        let ds = commit_key_overlay(
            ds,
            record_batch!((ROW_ADDR, UInt64, [addr]), ("value", Int32, [200])).unwrap(),
        )
        .await;
        let job = MergeInsertBuilder::try_new(ds.clone(), vec!["value".to_string()])
            .unwrap()
            .when_matched(when_matched.clone())
            .when_not_matched(WhenNotMatched::InsertAll)
            .use_index(use_index)
            .try_build()
            .unwrap();
        let plan = job.explain_plan(None, false).await.unwrap();
        assert_eq!(plan.contains("IndexJoin"), use_index, "{plan}");
        if use_index {
            let report = job
                .analyze_plan_report_batches(vec![source.clone()])
                .await
                .unwrap();
            assert!(report.execution.error.is_none());
            assert_eq!(report.join_index_segments, Some(1));
            let metrics = report.execution.operators.iter().flat_map(|op| &op.metrics);
            assert!(metrics.clone().any(|m| m.name == "row_id_resolution_time"
                && matches!(m.value, ExecutionMetricValue::Time(_))));
            // Only key 10 survives. The old postings for 9 and 11 reached the join.
            assert!(metrics.clone().any(|m| m.name == "index_candidates"
                && matches!(m.value, ExecutionMetricValue::Count(3))));
            assert_eq!(report.mapped_target_rows, Some(1));
        }
        let (merged, stats) = job
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();
        if use_index {
            let (cache, e_tag) = ds
                .table_state
                .row_visibility_cache(&ds.manifest, &ds.index_cache);
            for with_deletions in [true, false] {
                let key = crate::session::index_caches::RowIdIndexKey {
                    version: ds.manifest.version,
                    with_deletions,
                    e_tag,
                };
                assert!(
                    cache.get_with_key(&key).await.is_none(),
                    "the merge built a row id index of the whole table \
                     (with_deletions={with_deletions})"
                );
            }
        }
        if matches!(when_matched, WhenMatched::UpdateAll) {
            let preserved = merged
                .take_rows(&[10, 9, 11], merged.schema().clone())
                .await
                .unwrap();
            assert_eq!(
                preserved["value"].as_primitive::<Int32Type>().values(),
                &[10, 100, 200]
            );
        }
        results.push((
            sorted_rows(&merged, &["value"]).await,
            stats.num_updated_rows,
            stats.num_inserted_rows,
            stats.num_deleted_rows,
        ));
    }
    assert_eq!(results[0], results[1]);
    // 10, 100 and 200 match; 9, 11 and 20 are inserted.
    assert_eq!(results[0].2, 3);
}

/// On a table that spills row lineage, a merge that rewrites rows carries each
/// matched row's created-at version. The index join supplies it for indexed
/// and unindexed matches, including from a compacted fragment whose rows were
/// created at different versions, and the table ends the same as through the
/// hash join.
#[tokio::test]
async fn test_index_join_carries_created_at_versions() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]));
    let batch = |ids: std::ops::Range<i64>, value: i64| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(ids.clone())),
                Arc::new(Int64Array::from_iter_values(ids.map(|_| value))),
            ],
        )
        .unwrap()
    };
    let params = WriteParams {
        max_rows_per_file: 10,
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let mut results = Vec::new();
    for use_index in [true, false] {
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch(0..20, 0))], schema.clone()),
            "memory://",
            Some(params.clone()),
        )
        .await
        .unwrap();
        ds.update_config([
            (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
            (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
        ])
        .await
        .unwrap();
        // Rows created at a later version, inside the index.
        ds.append(
            RecordBatchIterator::new([Ok(batch(20..30, 1))], schema.clone()),
            Some(params.clone()),
        )
        .await
        .unwrap();
        // One fragment holding rows created at both versions.
        crate::dataset::optimize::compact_files(
            &mut ds,
            crate::dataset::optimize::CompactionOptions::default(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(ds.get_fragments().len(), 1);
        ds.create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        ds.delete("id = 3").await.unwrap();
        // Rows outside the index, created later still.
        ds.append(
            RecordBatchIterator::new([Ok(batch(30..35, 2))], schema.clone()),
            Some(params.clone()),
        )
        .await
        .unwrap();

        let source = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 3, 25, 32, 50])),
                Arc::new(Int64Array::from(vec![9, 9, 9, 9, 9])),
            ],
        )
        .unwrap();
        let job = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .use_index(use_index)
            .try_build()
            .unwrap();
        let plan = job.explain_plan(None, false).await.unwrap();
        assert_eq!(plan.contains("IndexJoin"), use_index, "{plan}");
        if use_index {
            let report = job
                .analyze_plan_report_batches(vec![source.clone()])
                .await
                .unwrap();
            assert!(report.execution.error.is_none());
            let metrics = report.execution.operators.iter().flat_map(|op| &op.metrics);
            assert!(metrics.clone().any(|m| m.name == "lineage_take_time"
                && matches!(m.value, ExecutionMetricValue::Time(_))));
            assert!(
                metrics
                    .into_iter()
                    .any(|m| m.name == "captured_row_id_segments"
                        && matches!(m.value, ExecutionMetricValue::Gauge(1..)))
            );
        }
        let (ds, stats) = job
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();

        let mut scanner = ds.scan();
        scanner
            .project(&["id", "value", lance_core::ROW_CREATED_AT_VERSION])
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                "id".to_string(),
            )]))
            .unwrap();
        results.push((
            scanner.try_into_batch().await.unwrap(),
            stats.num_updated_rows,
            stats.num_inserted_rows,
        ));
    }
    assert_eq!(results[0], results[1]);
    // 1, 25 and 32 are updated; 3 (deleted) and 50 are inserted.
    assert_eq!((results[0].1, results[0].2), (3, 2));
    // Updated rows keep the version they were created at.
    let rows = &results[0].0;
    let ids = rows["id"].as_primitive::<arrow_array::types::Int64Type>();
    let created = rows[lance_core::ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
    let created_at =
        |id| created.value(ids.values().iter().position(|&value| value == id).unwrap());
    assert!(created_at(1) < created_at(25));
    assert!(created_at(25) < created_at(32));
}

/// A string key joins through the index, including rows outside it, and
/// leaves the same table as the hash join; `WhenMatched::Fail` fails the same
/// way when a key matches.
#[rstest::rstest]
#[tokio::test]
async fn test_index_join_string_key(
    #[values(WhenMatched::UpdateAll, WhenMatched::Fail)] when_matched: WhenMatched,
) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, true),
        Field::new("value", DataType::Int32, true),
    ]));
    let batch = |keys: std::ops::Range<i32>, value: i32| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(
                    keys.clone().map(|key| format!("key-{key}")),
                )),
                Arc::new(Int32Array::from_iter_values(keys.map(|_| value))),
            ],
        )
        .unwrap()
    };
    // "key-15" is unindexed, and "key-99" is new.
    let source = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["key-3", "key-15", "key-99"])),
            Arc::new(Int32Array::from(vec![-1, -1, -1])),
        ],
    )
    .unwrap();
    let mut results = Vec::new();
    for use_index in [true, false] {
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch(0..10, 0))], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["key"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new([Ok(batch(10..20, 0))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        let job = MergeInsertBuilder::try_new(Arc::new(ds), vec!["key".to_string()])
            .unwrap()
            .when_matched(when_matched.clone())
            .when_not_matched(WhenNotMatched::InsertAll)
            .use_index(use_index)
            .try_build()
            .unwrap();
        let plan = job.explain_plan(None, false).await.unwrap();
        assert_eq!(plan.contains("IndexJoin"), use_index, "{plan}");
        let result = job
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(source.clone())],
                source.schema(),
            )))
            .await;
        results.push(match result {
            Ok((ds, stats)) => Ok((
                sorted_rows(&ds, &["key"]).await,
                stats.num_updated_rows,
                stats.num_inserted_rows,
            )),
            Err(err) => Err(err.to_string()),
        });
    }
    if matches!(when_matched, WhenMatched::Fail) {
        // The two plans can encounter either matching key first.
        for result in results {
            let err = result.unwrap_err();
            assert!(
                ["key-3", "key-15"].iter().any(|key| err.contains(&format!(
                    "found matching row with key values: key = \"{key}\""
                ))),
                "{err}"
            );
        }
    } else {
        assert_eq!(results[0], results[1]);
        let (_, updated, inserted) = results.pop().unwrap().unwrap();
        assert_eq!((updated, inserted), (2, 1));
    }
}

fn merge_keys(start: u32, rows: u64) -> impl RecordBatchReader + Send {
    lance_datagen::gen_batch()
        .col("id", array::step_custom::<UInt32Type>(start, 1))
        .into_reader_rows(RowCount::from(rows), BatchCount::from(1))
}

async fn indexed_key_table(uri: &str) -> Result<Dataset> {
    let mut ds = Dataset::write(merge_keys(1, 2), uri, None).await?;
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await?;
    Ok(ds)
}

#[tokio::test]
async fn test_index_join_reports_uncovered_scan_io() -> Result<()> {
    let mut ds = indexed_key_table("memory://").await?;
    ds.append(merge_keys(3, 100_000), None).await?;

    // Warm file metadata so the reference scan and the merge pay the same I/O.
    let mut scan = ds.scan();
    scan.with_fragments(vec![ds.fragments()[1].clone()])
        .with_row_id()
        .with_row_address();
    scan.try_into_batch().await?;
    let expected = Arc::new(std::sync::OnceLock::new());
    let captured = expected.clone();
    scan.scan_stats_callback(Arc::new(move |summary| {
        captured
            .set((summary.bytes_read, summary.iops, summary.requests))
            .unwrap();
    }))
    .try_into_batch()
    .await?;

    // An empty source avoids index probes, leaving only the uncovered scan.
    let source = RecordBatch::new_empty(Arc::new(ds.schema().into()));
    let report = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()])?
        .when_matched(WhenMatched::UpdateAll)
        .try_build()?
        .analyze_plan_report_batches(vec![source])
        .await?;
    assert_eq!(report.joins[0].strategy, MergeInsertJoinStrategy::Index);
    assert_eq!(report.target_rows_read, Some(100_000));
    assert_eq!(report.fragments_read, Some(1));
    let summary = report.execution.summary;
    assert!(summary.bytes_read > 0 && summary.iops > 0 && summary.requests > 0);
    assert_eq!(
        (summary.bytes_read, summary.iops, summary.requests),
        *expected.get().unwrap()
    );
    Ok(())
}

#[tokio::test]
async fn test_index_join_mixed_local_and_remote_segments() -> Result<()> {
    let source_dir = TempStrDir::default();
    let clone_dir = TempStrDir::default();
    let mut original = indexed_key_table(source_dir.as_str()).await?;

    // The clone inherits the local segment. Its own segment uses the remote
    // storage path without requiring a cloud service.
    let url = url::Url::from_directory_path(clone_dir.as_str()).unwrap();
    let uri = format!("file-object-store://{}", url.path());
    let mut ds = original
        .shallow_clone(&uri, original.version_id(), None)
        .await?;
    assert!(!ds.table_state.storage.is_local());
    ds.append(merge_keys(3, 2), None).await?;
    ds.optimize_indices(&OptimizeOptions::append()).await?;
    ds.append(merge_keys(5, 2), None).await?;
    ds.delete("id IN (2, 4, 6)").await?;

    // Each segment and the uncovered fragment supply one live key and one deletion.
    let source = record_batch!(("id", UInt32, [1, 2, 3, 4, 5, 6]))?;
    let report = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()])?
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()?
        .analyze_plan_report_batches(vec![source])
        .await?;
    assert_eq!(report.joins[0].strategy, MergeInsertJoinStrategy::Index);
    assert_eq!(report.join_index_segments, Some(2));
    assert_eq!(report.mapped_target_rows, Some(2));
    let stats = report.stats.unwrap();
    assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (3, 3));
    Ok(())
}

/// The index join answers matches from the index alone, so a merge into a
/// fully indexed table reads none of the table's data files, and the
/// structured analysis reports it as index use.
#[tokio::test]
async fn test_index_join_reads_no_target_data() {
    let mut ds = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int64Type>())
        .col("value", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(100))
        .await
        .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds.session = Arc::new(Session::default().with_read_memory_limit(1));
    let budget = ds.session.read_budget().unwrap();
    let data_files = ds
        .fragments()
        .iter()
        .flat_map(|fragment| &fragment.files)
        .map(|file| file.path.clone())
        .collect::<Vec<_>>();
    let source = record_batch!(
        ("id", Int64, [5, 150, 1000]),
        ("value", Int32, [-1, -1, -1])
    )
    .unwrap();

    let merge = || {
        MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
    };

    let _ = ds.table_state.storage.io_stats_incremental();
    let (merged, stats) = merge()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(source.clone())],
            source.schema(),
        )))
        .await
        .unwrap();
    assert!(
        budget.stats().peak_reserved_bytes > 0,
        "cold index reads must use the session budget"
    );
    let io = ds.table_state.storage.io_stats_incremental();

    assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (2, 1));
    assert_eq!(
        merged.count_rows(Some("value = -1".into())).await.unwrap(),
        3
    );
    let data_reads = io
        .requests
        .iter()
        .filter(|request| {
            data_files
                .iter()
                .any(|file| request.path.as_ref().ends_with(file.as_str()))
        })
        .collect::<Vec<_>>();
    assert!(data_reads.is_empty(), "{data_reads:?}");

    // Analyzed after the measured merge, so no read it caches can hide one.
    let report = merge()
        .analyze_plan_report_batches(vec![source.clone()])
        .await
        .unwrap();
    assert!(
        report.execution.plan.contains("IndexJoin"),
        "{}",
        report.execution.plan
    );
    assert_eq!(report.index_used, Some(true));
    assert_eq!(report.join_index_segments, Some(1));
    assert_eq!(report.joins.len(), 1);
    assert_eq!(report.joins[0].strategy, MergeInsertJoinStrategy::Index);
    assert_eq!(report.joins[0].join_type, JoinType::Left);
    let wire = report.to_proto();
    assert_eq!(wire.joins[0].strategy, "index");
    assert_eq!(wire.joins[0].partition_mode, None);
    // 5 and 150 match; 1000 is kept unmatched by the left join.
    assert_eq!(report.mapped_target_rows, Some(2));
    assert_eq!(report.joined_rows, Some(3));
    assert!(report.join_duration.is_some());
}

#[rstest::rstest]
#[case::stream(false)]
#[case::provider(true)]
#[tokio::test]
async fn test_index_join_with_paused_source_sharing_read_budget(#[case] as_provider: bool) {
    let mut ds = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int64Type>())
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4096))
        .await
        .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let tail = record_batch!(("id", Int64, [4096])).unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
        None,
    )
    .await
    .unwrap();
    ds.session = Arc::new(Session::default().with_read_memory_limit(1));
    let ds = Arc::new(ds);
    let mut scanner = ds.scan();
    scanner.batch_size(16);
    let mut source = scanner.try_into_stream().await.unwrap();
    let consumed = source.try_next().await.unwrap().unwrap().num_rows();
    assert!(ds.session.read_budget().unwrap().reserved_bytes() > 0);
    let job = MergeInsertBuilder::try_new(ds.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap();
    assert!(
        job.explain_plan(None, false)
            .await
            .unwrap()
            .contains("IndexJoin")
    );
    let stream: SendableRecordBatchStream = source.into();
    let result = tokio::time::timeout(std::time::Duration::from_secs(15), async {
        if as_provider {
            // Model a provider backed by an independently opened scanner.
            job.execute_uncommitted_provider(one_shot_provider(stream).unwrap())
                .await
        } else {
            job.execute_uncommitted(stream).await
        }
    })
    .await
    .expect("join blocked behind its own source")
    .unwrap();
    assert_eq!(result.stats.num_updated_rows as usize, 4097 - consumed);
}

#[rstest::rstest]
#[case::sentinel(MERGE_SOURCE_SENTINEL)]
#[case::action(MERGE_ACTION_COLUMN)]
#[tokio::test]
async fn test_index_join_control_column_collision(
    #[case] name: &str,
    #[values(true, false)] as_key: bool,
) -> Result<()> {
    let target = record_batch!(("id", Int32, [1, 2]), (name, Boolean, [false, true]))?;
    let mut ds = InsertBuilder::new("memory://")
        .execute(vec![target])
        .await?;
    let (key, action) = if as_key {
        (name, WhenMatched::Delete)
    } else {
        ("id", WhenMatched::UpdateAll)
    };
    ds.create_index(
        &[key],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await?;

    // As a key, false must delete row 1. As payload, it must update row 2.
    let source = record_batch!(("id", Int32, [2]), (name, Boolean, [false]))?;
    let (merged, _) = MergeInsertBuilder::try_new(Arc::new(ds), vec![key.into()])?
        .when_matched(action)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()?
        .execute_batches(vec![source])
        .await?;
    let expected = if as_key {
        record_batch!(("id", Int32, [2]), (name, Boolean, [true]))?
    } else {
        record_batch!(("id", Int32, [1, 2]), (name, Boolean, [false, false]))?
    };
    assert_eq!(sorted_rows(&merged, &["id"]).await, expected);
    Ok(())
}

/// Why the index join cannot serve a merge.
#[derive(Debug, Clone, Copy, PartialEq)]
enum IndexJoinDecline {
    /// The index treats -0.0 and 0.0 as one key, but the map of uncovered
    /// rows would not.
    FloatKey,
    DictionaryKey,
    /// The map of rows the index does not cover would exceed its limit.
    TooManyUncoveredRows,
    /// The map would fit the limit, but not the caller's memory pool.
    SmallCallerPool,
}

/// Merges the index join cannot serve keep the legacy indexed path, which
/// probes the index, rather than scanning the table on the v2 plan.
#[rstest::rstest]
#[case::float_key(IndexJoinDecline::FloatKey)]
#[case::dictionary_key(IndexJoinDecline::DictionaryKey)]
#[case::too_many_uncovered_rows(IndexJoinDecline::TooManyUncoveredRows)]
#[case::small_caller_pool(IndexJoinDecline::SmallCallerPool)]
#[tokio::test]
async fn test_index_join_declines_to_legacy_path(#[case] decline: IndexJoinDecline) {
    let (mut ds, on, to_index) = match decline {
        IndexJoinDecline::DictionaryKey => {
            let keys = arrow_array::DictionaryArray::<Int32Type>::from_iter(["a", "b"]);
            let batch = RecordBatch::try_from_iter([("key", Arc::new(keys) as ArrayRef)]).unwrap();
            let ds = Dataset::write(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                "memory://",
                None,
            )
            .await
            .unwrap();
            (ds, vec!["key".to_string()], "key")
        }
        IndexJoinDecline::FloatKey => {
            let ds = lance_datagen::gen_batch()
                .col("key", array::step::<arrow_array::types::Float64Type>())
                .col("value", array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(50))
                .await
                .unwrap();
            (ds, vec!["key".to_string()], "key")
        }
        IndexJoinDecline::TooManyUncoveredRows | IndexJoinDecline::SmallCallerPool => {
            let ds = lance_datagen::gen_batch()
                .col("id", array::step::<arrow_array::types::Int64Type>())
                .col("value", array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(10))
                .await
                .unwrap();
            (ds, vec!["id".to_string()], "id")
        }
    };
    ds.create_index(
        &[to_index],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let unindexed: Option<i64> = match decline {
        // About 72 MB of map for the 50 MiB limit.
        IndexJoinDecline::TooManyUncoveredRows => Some(1_000_000),
        // Fits until a concurrent operation reserves the pool.
        IndexJoinDecline::SmallCallerPool => Some(10),
        _ => None,
    };
    if let Some(unindexed) = unindexed {
        let schema = Arc::new(arrow_schema::Schema::from(ds.schema()));
        let appended = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(10..10 + unindexed)),
                Arc::new(Int32Array::from(vec![0; unindexed as usize])),
            ],
        )
        .unwrap();
        ds.append(RecordBatchIterator::new([Ok(appended)], schema), None)
            .await
            .unwrap();
    }
    let runtime = (decline == IndexJoinDecline::SmallCallerPool).then(|| {
        datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_limit(8 * 1024 * 1024, 1.0)
            .build_arc()
            .unwrap()
    });
    let merge = || {
        let mut builder = MergeInsertBuilder::try_new(Arc::new(ds.clone()), on.clone()).unwrap();
        builder
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll);
        if let Some(runtime) = &runtime {
            builder.with_runtime_env(runtime.clone());
        }
        builder.try_build().unwrap()
    };
    let job = merge();
    let mut reservation = runtime
        .as_ref()
        .map(|runtime| MemoryConsumer::new("other operation").register(&runtime.memory_pool));
    if let Some(reservation) = &mut reservation {
        assert!(
            job.explain_plan(None, false)
                .await
                .unwrap()
                .contains("IndexJoin")
        );
        reservation.try_grow(8 * 1024 * 1024).unwrap();
    }
    let error = job.explain_plan(None, false).await.unwrap_err();
    assert!(
        matches!(&error, Error::NotSupported { source, .. } if source.to_string().contains("scalar-index execution path")),
        "{error:?}"
    );

    if matches!(
        decline,
        IndexJoinDecline::FloatKey | IndexJoinDecline::DictionaryKey
    ) {
        assert!(job.key_lookup_index.get().is_none());
    }
    drop(reservation);
    if unindexed.is_some() {
        // 5 is indexed, 15 is not, and 2,000,000 is new.
        let source = record_batch!(
            ("id", Int64, [5, 15, 2_000_000]),
            ("value", Int32, [-1, -1, -1])
        )
        .unwrap();
        let (merged, stats) = job
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(source.clone())],
                source.schema(),
            )))
            .await
            .unwrap();
        assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (2, 1));
        assert_eq!(
            merged.count_rows(Some("value = -1".into())).await.unwrap(),
            3
        );
    }
}
