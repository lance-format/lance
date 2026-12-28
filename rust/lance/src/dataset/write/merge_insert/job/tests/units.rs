// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::{DictionaryArray, Int8Array, ListArray, UInt32Array, record_batch};
use arrow_buffer::OffsetBuffer;
use datafusion::execution::{
    disk_manager::{DiskManagerBuilder, DiskManagerMode},
    memory_pool::{FairSpillPool, GreedyMemoryPool, MemoryConsumer, MemoryPool},
    runtime_env::RuntimeEnvBuilder,
};
use datafusion::{catalog::Session, logical_expr::TableType};
use lance_derive::async_trait;
use std::path::Path;
use tokio::sync::oneshot;

#[rstest::rstest]
#[case::small(1024 * 1024, 1)]
#[case::uneven(8 * 1024 * 1024 + 7, 1)]
#[case::reservation_ceiling(120 * 1024 * 1024, 1)]
#[case::one_fragment_partition(150 * 1024 * 1024, 1)]
#[case::batch_ceiling(200 * 1024 * 1024, 2)]
#[case::large_row(512 * 1024 * 1024, 5)]
fn test_merge_insert_budget(#[case] bytes: usize, #[case] partitions: usize) {
    let options = LanceExecutionOptions {
        mem_pool_size: Some(bytes as u64),
        ..Default::default()
    };
    let budget = MergeInsertBudget::new(&options);
    assert_eq!(budget.fragment_partitions, partitions);
    assert_eq!(budget.batch_bytes, (bytes / 8).min(25 * 1024 * 1024));
    assert_eq!(budget.sorted_source_bytes, bytes / 8);
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(bytes));
    let headroom = MemoryConsumer::new("sort merge").register(&pool);
    headroom
        .try_grow(options.sort_spill_reservation_bytes())
        .unwrap();
    let sort = MemoryConsumer::new("sort")
        .with_can_spill(true)
        .register(&pool);
    let other = MemoryConsumer::new("join")
        .with_can_spill(true)
        .register(&pool);
    // Two spilling consumers share the space left after a merge reservation.
    sort.try_grow(2 * budget.batch_bytes).unwrap();
    drop(other);
    // A lone sort must fit an indivisible quarter-pool row and its copy.
    let row = bytes / 4;
    sort.try_resize(2 * row).unwrap();
    drop(headroom);
    drop(sort);
    // The final merge needs two input runs, each reserving twice the row.
    let first_run = MemoryConsumer::new("first run").register(&pool);
    let second_run = MemoryConsumer::new("second run").register(&pool);
    first_run.try_grow(2 * row).unwrap();
    second_run.try_grow(2 * row).unwrap();
}

#[rstest::rstest]
fn test_merge_insert_budget_below_one_batch(#[values(0, 1, 7)] bytes: u64) {
    let options = LanceExecutionOptions {
        mem_pool_size: Some(bytes),
        ..Default::default()
    };
    let budget = MergeInsertBudget::new(&options);
    assert_eq!(budget.batch_bytes, 1);
    assert_eq!(budget.sorted_source_bytes, 0);
    assert_eq!(budget.fragment_partitions, 1);
}

#[tokio::test]
async fn test_cloned_merge_jobs_do_not_reuse_failed_spill_accounting() {
    let batch = record_batch!(("id", Int32, [1])).unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap(),
    );
    let mut first_job = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap();
    first_job.spill_execution_options.max_temp_directory_size = Some(1);
    first_job.spill_session_context = new_session_context(&first_job.spill_execution_options);

    let second_job = first_job.clone();
    let first_manager = first_job
        .spill_session_context
        .runtime_env()
        .disk_manager
        .clone();
    let second_manager = second_job
        .spill_session_context
        .runtime_env()
        .disk_manager
        .clone();

    assert!(
        !Arc::ptr_eq(&first_manager, &second_manager),
        "cloned executable jobs must own independent disk managers"
    );
    let retry_job = second_job.clone_for_retry();
    assert!(
        Arc::ptr_eq(
            &second_manager,
            &retry_job.spill_session_context.runtime_env().disk_manager
        ),
        "retry attempts within one execution must share a disk manager"
    );

    let rejected = first_manager
        .create_tmp_file("testing rejected merge job spill")
        .unwrap();
    let mut writer = rejected.open_writer().unwrap();
    let error = writer.write_all(&[0, 0]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("used disk space during the spilling process has exceeded")
    );
    drop(writer);
    drop(rejected);

    let next_spill = second_manager
        .create_tmp_file("testing independent merge job spill")
        .unwrap();
    let mut writer = next_spill.open_writer().unwrap();
    writer.write_all(&[0]).unwrap();
    writer.flush().unwrap();
    drop(writer);
    assert_eq!(second_manager.used_disk_space(), 1);
}

fn bounded_runtime(spill_dir: &Path, memory_limit: usize, disk_limit: u64) -> Arc<RuntimeEnv> {
    let pool = Arc::new(PeakRecordingPool::new(Arc::new(GreedyMemoryPool::new(
        memory_limit,
    ))));
    RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .with_disk_manager_builder(
            DiskManagerBuilder::default()
                .with_mode(DiskManagerMode::Directories(vec![spill_dir.to_path_buf()]))
                .with_max_temp_directory_size(disk_limit),
        )
        .build_arc()
        .unwrap()
}

#[rstest::rstest]
#[case::retry(false)]
#[case::cancel(true)]
#[tokio::test]
async fn caller_runtime_owns_replay_until_merge_finishes(#[case] cancel: bool) {
    let key = Field::new("id", DataType::UInt32, false).with_metadata(HashMap::from([(
        "lance-schema:unenforced-primary-key".to_owned(),
        "true".to_owned(),
    )]));
    let schema = Arc::new(Schema::new(vec![key]));
    let batch =
        |ids| RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt32Array::from(ids))]).unwrap();
    let dataset = Arc::new(
        InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![batch(vec![1u32, 2])])
            .await
            .unwrap(),
    );
    let spill_dir = tempfile::tempdir().unwrap();
    let runtime = bounded_runtime(spill_dir.path(), 2 * 1024 * 1024, 1024 * 1024);
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()])
        .unwrap()
        .when_not_matched(WhenNotMatched::DoNothing)
        .when_not_matched_by_source(WhenNotMatchedBySource::Delete)
        .conflict_retries(1)
        .with_runtime_env(runtime.clone())
        .try_build()
        .unwrap();
    let latest = InsertBuilder::new(dataset.clone())
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch(vec![3u32])])
        .await
        .unwrap();

    let (spooled, observed) = oneshot::channel();
    let (resume, paused) = oneshot::channel();
    let source = stream::iter([Ok(batch(vec![1u32]))]).chain(
        stream::once(async move {
            // Polling the next batch means the first replay write has finished.
            spooled.send(()).unwrap();
            paused.await.unwrap();
        })
        .filter_map(|()| std::future::ready(None)),
    );
    let source = Box::pin(RecordBatchStreamAdapter::new(schema, source));
    let mut merge = Box::pin(job.execute(source));
    tokio::select! {
        result = &mut merge => panic!("merge ended before replay could be observed: {result:?}"),
        ready = tokio::time::timeout(Duration::from_secs(5), observed) => ready.unwrap().unwrap(),
    }
    let disk_manager = &runtime.disk_manager;
    let dirs = disk_manager.temp_dir_paths();
    assert_eq!(dirs.len(), 1);
    assert!(dirs[0].starts_with(spill_dir.path()));
    let files = std::fs::read_dir(&dirs[0])
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    assert_eq!(files.len(), 1);
    let bytes = files[0].metadata().unwrap().len();
    assert!(bytes > 0);
    assert_eq!(disk_manager.used_disk_space(), bytes);

    if cancel {
        drop(merge);
        assert_eq!(
            dataset.latest_version_id().await.unwrap(),
            latest.manifest().version
        );
    } else {
        resume.send(()).unwrap();
        let (merged, stats) = merge.await.unwrap();
        assert_eq!(stats.num_attempts, 2);
        assert_eq!(stats.num_deleted_rows, 2);
        let result = merged.scan().try_into_batch().await.unwrap();
        assert_eq!(
            result["id"].as_primitive::<UInt32Type>().values().as_ref(),
            &[1]
        );
        let peak = PeakRecordingPool::from_pool(runtime.memory_pool.as_ref()).unwrap();
        assert!(
            peak.max_reserved() > 0,
            "the join must use the caller's pool"
        );
    }

    tokio::time::timeout(Duration::from_secs(5), async {
        while files[0].exists() || runtime.memory_pool.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the merge must release its file and memory reservations");
    assert_eq!(disk_manager.used_disk_space(), 0);
}

#[rstest::rstest]
#[case::source_replay(false)]
#[case::fragment_staging(true)]
#[tokio::test]
async fn caller_disk_limit_refuses_merge_spills(#[case] fragment_staging: bool) {
    let target = record_batch!(
        ("id", Int32, [1, 2]),
        ("value", Int32, [10, 20]),
        ("extra", Int32, [0, 0])
    )
    .unwrap();
    let dataset = Arc::new(
        InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![target.clone()])
            .await
            .unwrap(),
    );
    let spill_dir = tempfile::tempdir().unwrap();
    let runtime = bounded_runtime(spill_dir.path(), 2 * 1024 * 1024, 1);
    let source = record_batch!(
        ("id", Int32, [1]),
        ("value", Int32, [99]),
        ("extra", Int32, [0])
    )
    .unwrap();
    let mut builder = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()]).unwrap();
    builder
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing);
    let source = if fragment_staging {
        builder.write_mode(MergeInsertWriteMode::RewriteColumns);
        source.project(&[0, 1]).unwrap()
    } else {
        source
    };
    let execute = |job: MergeInsertJob, source: RecordBatch| async move {
        if fragment_staging {
            // A rescan of in-memory batches needs no source replay.
            job.execute_batches(vec![source]).await
        } else {
            let schema = source.schema();
            job.execute_reader(RecordBatchIterator::new([Ok(source)], schema))
                .await
        }
    };
    let default_job = builder.try_build().unwrap();
    let job = builder
        .with_runtime_env(runtime.clone())
        .try_build()
        .unwrap();
    let error = execute(job, source.clone()).await.unwrap_err();
    assert!(
        matches!(error, Error::Arrow { .. } | Error::External { .. }),
        "{error:?}"
    );
    assert!(
        error.to_string().contains("exceeded the allowable limit"),
        "{error}"
    );
    assert_eq!(
        dataset.latest_version_id().await.unwrap(),
        dataset.manifest().version
    );
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);

    let (_, stats) = execute(default_job, source).await.unwrap();
    assert_eq!(stats.num_updated_rows, 1);
}

#[derive(Debug)]
struct RuntimeCheckingSource {
    table: MemTable,
    runtime: Arc<RuntimeEnv>,
}

#[async_trait]
impl TableProvider for RuntimeCheckingSource {
    fn schema(&self) -> Arc<Schema> {
        self.table.schema()
    }

    fn table_type(&self) -> TableType {
        self.table.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        assert!(Arc::ptr_eq(state.runtime_env(), &self.runtime));
        // A provider planning in the merge's session can resolve Lance's
        // built-in functions, which Lance registers on top of DataFusion's.
        assert!(state.scalar_functions().contains_key("json_exists"));
        self.table.scan(state, projection, filters, limit).await
    }
}

#[tokio::test]
async fn caller_runtime_is_used_to_plan_and_execute_the_full_table_join() {
    let target = record_batch!(("id", Int32, [1, 2])).unwrap();
    let dataset = Arc::new(
        InsertBuilder::new("memory://")
            .execute(vec![target])
            .await
            .unwrap(),
    );
    let spill_dir = tempfile::tempdir().unwrap();
    let runtime = bounded_runtime(spill_dir.path(), 1, 1024 * 1024);
    let batch = record_batch!(("id", Int32, [2, 3])).unwrap();
    let source = RuntimeCheckingSource {
        table: MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap(),
        runtime: runtime.clone(),
    };
    let error = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()])
        .unwrap()
        .with_runtime_env(runtime.clone())
        .try_build()
        .unwrap()
        .execute_provider(Arc::new(source))
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::IO { .. } | Error::External { .. }),
        "{error:?}"
    );
    assert!(
        error.to_string().contains("Failed to allocate additional"),
        "{error}"
    );
    assert_eq!(
        dataset.latest_version_id().await.unwrap(),
        dataset.manifest().version
    );
    assert_eq!(runtime.memory_pool.reserved(), 0);
}

#[tokio::test]
async fn failed_merge_insert_commit_reclaims_data_and_deletion_files() {
    use arrow_array::record_batch;

    let dir = TempStrDir::default();
    let initial = record_batch!(
        ("id", UInt32, [1, 2, 3, 4]),
        ("val", UInt32, [10, 20, 30, 40])
    )
    .unwrap();
    let dataset = Arc::new(
        InsertBuilder::new(dir.as_str())
            .execute(vec![initial.clone()])
            .await
            .unwrap(),
    );

    let update = record_batch!(("id", UInt32, [1]), ("val", UInt32, [100])).unwrap();
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(crate::dataset::WhenMatched::UpdateAll)
        .try_build()
        .unwrap();
    let provider = job.batches_to_provider(vec![update]).unwrap();
    let attempt = job
        .clone_for_retry()
        .execute_uncommitted_impl(provider.clone(), SourceProviderMode::StableSnapshot, None)
        .await
        .unwrap();

    assert_eq!(attempt.artifacts.data_fragments.len(), 1);
    assert_eq!(attempt.artifacts.deletion_files.len(), 1);
    let dir_path = std::path::Path::new(dir.as_str());
    let data_file = dir_path
        .join("data")
        .join(&attempt.artifacts.data_fragments[0].files[0].path);
    let deletion_file = dir_path.join(&attempt.artifacts.deletion_files[0]);
    assert!(data_file.exists());
    assert!(deletion_file.exists());

    // Overwrite concurrently so committing the attempt fails with a definitive conflict.
    InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Overwrite,
            ..Default::default()
        })
        .execute(vec![initial])
        .await
        .unwrap();

    let wrapper = MergeInsertJobWithProvider {
        job,
        provider,
        source_mode: SourceProviderMode::StableSnapshot,
        prepared_source: None,
        attempt_count: Arc::new(AtomicU32::new(1)),
    };
    let err = wrapper
        .commit(dataset, attempt)
        .await
        .expect_err("merge_insert commit against overwritten dataset must conflict");
    assert!(
        matches!(err, Error::IncompatibleTransaction { .. }),
        "unexpected error: {err:?}"
    );
    assert!(
        !data_file.exists(),
        "reclaimed data file should not exist on disk"
    );
    assert!(
        !deletion_file.exists(),
        "reclaimed deletion file should not exist on disk"
    );
}

#[tokio::test]
async fn failed_in_place_merge_insert_commit_reclaims_column_patch_data_files() {
    use arrow_array::record_batch;

    let dir = TempStrDir::default();
    let initial = record_batch!(
        ("id", UInt32, [1, 2, 3, 4]),
        ("val", UInt32, [10, 20, 30, 40]),
        ("extra", UInt32, [100, 200, 300, 400])
    )
    .unwrap();
    let dataset = Arc::new(
        InsertBuilder::new(dir.as_str())
            .execute(vec![initial.clone()])
            .await
            .unwrap(),
    );

    let update = record_batch!(("id", UInt32, [1]), ("val", UInt32, [999])).unwrap();
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(crate::dataset::WhenMatched::UpdateAll)
        .when_not_matched(crate::dataset::WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap();
    let provider = job.batches_to_provider(vec![update]).unwrap();
    let attempt = job
        .clone_for_retry()
        .execute_uncommitted_impl(provider.clone(), SourceProviderMode::StableSnapshot, None)
        .await
        .unwrap();

    assert!(attempt.artifacts.data_fragments.is_empty());
    assert_eq!(attempt.artifacts.data_files.len(), 1);
    let dir_path = std::path::Path::new(dir.as_str());
    let patch_file = dir_path
        .join("data")
        .join(&attempt.artifacts.data_files[0].path);
    assert!(patch_file.exists());

    InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Overwrite,
            ..Default::default()
        })
        .execute(vec![initial])
        .await
        .unwrap();

    let wrapper = MergeInsertJobWithProvider {
        job,
        provider,
        source_mode: SourceProviderMode::StableSnapshot,
        prepared_source: None,
        attempt_count: Arc::new(AtomicU32::new(1)),
    };
    let err = wrapper
        .commit(dataset, attempt)
        .await
        .expect_err("in-place merge_insert against overwritten dataset must conflict");
    assert!(
        matches!(err, Error::IncompatibleTransaction { .. }),
        "unexpected error: {err:?}"
    );
    assert!(
        !patch_file.exists(),
        "reclaimed column-patch data file should not exist on disk"
    );
}

#[tokio::test]
async fn failed_adaptive_move_merge_insert_reclaims_moved_fragments_and_deletion_files() {
    use arrow_array::record_batch;
    use lance_index::{IndexType, scalar::ScalarIndexParams};

    let dir = TempStrDir::default();
    let num_rows = 200u32;
    let initial = record_batch!(
        ("id", UInt32, (0..num_rows).collect::<Vec<_>>()),
        (
            "val",
            UInt32,
            (0..num_rows).map(|v| v * 10).collect::<Vec<_>>()
        ),
        (
            "payload",
            Utf8,
            (0..num_rows)
                .map(|v| format!("row-{v}"))
                .collect::<Vec<_>>()
        )
    )
    .unwrap();
    let mut dataset = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        })
        .execute(vec![initial.clone()])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let dataset = Arc::new(dataset);

    let update = record_batch!(("id", UInt32, [1]), ("val", UInt32, [9999])).unwrap();
    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".into()])
        .unwrap()
        .when_matched(crate::dataset::WhenMatched::UpdateAll)
        .when_not_matched(crate::dataset::WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::Auto)
        .try_build()
        .unwrap();
    let provider = job.batches_to_provider(vec![update]).unwrap();
    let attempt = job
        .clone_for_retry()
        .execute_uncommitted_impl(provider.clone(), SourceProviderMode::StableSnapshot, None)
        .await
        .unwrap();

    assert_eq!(attempt.artifacts.data_fragments.len(), 1);
    assert_eq!(attempt.artifacts.deletion_files.len(), 1);
    let dir_path = std::path::Path::new(dir.as_str());
    let moved_file = dir_path
        .join("data")
        .join(&attempt.artifacts.data_fragments[0].files[0].path);
    let deletion_file = dir_path.join(&attempt.artifacts.deletion_files[0]);
    assert!(moved_file.exists());
    assert!(deletion_file.exists());

    InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Overwrite,
            ..Default::default()
        })
        .execute(vec![initial])
        .await
        .unwrap();

    let wrapper = MergeInsertJobWithProvider {
        job,
        provider,
        source_mode: SourceProviderMode::StableSnapshot,
        prepared_source: None,
        attempt_count: Arc::new(AtomicU32::new(1)),
    };
    let err = wrapper
        .commit(dataset, attempt)
        .await
        .expect_err("adaptive move against overwritten dataset must conflict");
    assert!(
        matches!(err, Error::IncompatibleTransaction { .. }),
        "unexpected error: {err:?}"
    );
    assert!(
        !moved_file.exists(),
        "reclaimed moved fragment file should not exist on disk"
    );
    assert!(
        !deletion_file.exists(),
        "reclaimed adaptive move deletion file should not exist on disk"
    );
}

/// Only a dictionary with more entries than its keys address is trimmed. Any other
/// source keeps its columns, not copies of them, and the provider type that planning
/// takes its statistics from.
#[tokio::test]
async fn test_merge_sources_keep_dictionaries_their_keys_address() {
    let dictionary = |entries: usize| -> ArrayRef {
        Arc::new(DictionaryArray::new(
            Int8Array::from(vec![Some(0), None, Some(127)]),
            Arc::new(StringArray::from_iter_values(
                (0..entries).map(|entry| format!("tag-{entry}")),
            )) as ArrayRef,
        ))
    };
    let full = dictionary(128);
    let list: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", full.data_type().clone(), true)),
        OffsetBuffer::from_lengths([1, 0, 2]),
        full.clone(),
        None,
    ));
    let ids: ArrayRef = Arc::new(UInt32Array::from(vec![1, 2, 3]));
    let batch = |tag: ArrayRef| {
        RecordBatch::try_from_iter([("id", ids.clone()), ("tag", tag), ("tags", list.clone())])
            .unwrap()
    };
    let addressable = batch(full);
    let dataset = Arc::new(
        InsertBuilder::new("memory://")
            .execute(vec![addressable.clone()])
            .await
            .unwrap(),
    );
    let job = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .conflict_retries(0)
        .try_build()
        .unwrap();

    for (source, entries) in [(addressable, None), (batch(dictionary(129)), Some(128))] {
        let provider = job.batches_to_provider(vec![source.clone()]).unwrap();
        assert!(provider.is::<MemTable>());
        let from_batches = job.scan_source(provider).await.unwrap();

        let stream = Box::pin(RecordBatchStreamAdapter::new(
            source.schema(),
            futures::stream::iter([Ok(source.clone())]),
        ));
        let (provider, _) = job.stream_source_to_provider(stream).await.unwrap();
        assert!(provider.is::<StreamingTable>());
        let from_stream = job.scan_source(provider).await.unwrap();

        for read in [from_batches, from_stream] {
            let read = read.try_collect::<Vec<_>>().await.unwrap();
            assert_eq!(read.len(), 1);
            for (column, (read, given)) in
                read[0].columns().iter().zip(source.columns()).enumerate()
            {
                match entries {
                    Some(entries) if column == 1 => {
                        assert_eq!(read.as_any_dictionary().values().len(), entries);
                    }
                    _ => assert!(Arc::ptr_eq(read, given), "column {column} was copied"),
                }
            }
        }
    }
}
