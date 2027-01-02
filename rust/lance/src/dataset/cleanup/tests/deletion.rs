// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for deletion.

use super::*;
#[cfg(feature = "aws")]
use lance_io::utils::testing::{TestBackendWrapper, memory_backend};
#[cfg(feature = "aws")]
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_string_contains, method, path_regex},
};

#[tokio::test]
async fn explain_cleanup_does_not_delete_files() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    let before_count = fixture.count_files().await.unwrap();
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now())
        .build();

    let dataset = fixture.open().await.unwrap();
    let operation = dataset.cleanup(policy);
    let preview = CleanupTask::new(
        &operation,
        CleanupAction::Explain {
            max_candidate_files: 1000,
        },
    )
    .unwrap();
    assert!(preview.delete_execution.is_none());

    // Explain must remain read-only even if a caller forwards an execution context.
    let execution = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    let preview = CleanupTask::new_with_ignored_manifests(
        &operation,
        preview.action,
        Default::default(),
        false,
        true,
        execution.delete_execution,
        Some(execution.managed_scan_permits),
        Some(execution.manifest_budget),
    )
    .unwrap()
    .run()
    .await
    .unwrap();
    let explanation = operation.explain().await.unwrap();
    assert_eq!(preview.stats, explanation.stats);
    let after_preview_count = fixture.count_files().await.unwrap();

    // Files are not actually removed when explaining cleanup.
    assert_eq!(before_count, after_preview_count);
    assert_eq!(explanation.read_version, 2);
    assert_eq!(explanation.stats.old_versions, 1);
    assert_eq!(explanation.stats.data_files_removed, 1);
    assert_eq!(explanation.stats.transaction_files_removed, 1);
    assert_gt!(explanation.stats.bytes_removed, 0);
    assert!(!explanation.candidate_files.is_empty());
    assert!(!explanation.candidate_files_truncated);

    // Running cleanup with the same policy should remove the same files the
    // explanation reported for this unchanged dataset.
    let removed = operation.execute().await.unwrap();
    let after_cleanup_count = fixture.count_files().await.unwrap();

    assert_eq!(
        removed.bytes_removed,
        before_count.num_bytes - after_cleanup_count.num_bytes
    );
    assert_eq!(removed.old_versions, explanation.stats.old_versions);
    assert_eq!(
        removed.data_files_removed,
        explanation.stats.data_files_removed
    );
    assert_eq!(removed.bytes_removed, explanation.stats.bytes_removed);
}

/// The keep/delete rule is unit tested in `file_verdict`; this checks the listing
/// feeds it, and that manifests record each kind under the key its path maps to.
#[tokio::test]
async fn cleanup_keeps_and_removes_every_file_kind() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    // The only data column is a vector, so deletes filter on the row id.
    let delete_some_rows = async || {
        let dataset = fixture.open().await.unwrap();
        let fragment_id = dataset.manifest.fragments[0].id;
        fixture
            .delete_data(&format!("_rowid < {}", (fragment_id << 32) + 20))
            .await
            .unwrap();
    };
    fixture.create_some_data().await.unwrap();
    fixture.create_some_index().await.unwrap();
    delete_some_rows().await;
    // Overwrite drops the index and the old fragments, leaving all of it unreferenced.
    fixture.overwrite_some_data().await.unwrap();
    fixture.create_some_index().await.unwrap();
    delete_some_rows().await;
    let rows_before = fixture.count_rows().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

    let before = fixture.count_files().await.unwrap();
    let removed = fixture.run_cleanup(utc_now()).await.unwrap();
    let after = fixture.count_files().await.unwrap();

    assert_eq!(removed.old_versions, 5);
    assert_eq!(removed.data_files_removed, 1);
    // An IVF_PQ index stores two files: the index and its quantized storage.
    assert_eq!(removed.index_files_removed, 2);
    assert_eq!(removed.deletion_files_removed, 1);
    assert_eq!(removed.transaction_files_removed, 5);
    // Reported bytes match the storage delta exactly with every kind in the mix, so
    // no kind is silently contributing zero.
    assert_eq!(removed.bytes_removed, before.num_bytes - after.num_bytes);
    assert_eq!(
        after,
        FileCounts {
            num_data_files: 1,
            num_manifest_files: 1,
            num_index_files: 2,
            num_delete_files: 1,
            num_tx_files: 1,
            num_bytes: after.num_bytes,
        }
    );
    assert_eq!(fixture.count_rows().await.unwrap(), rows_before);
}

#[tokio::test]
async fn cleanup_collects_removed_file_metrics() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let row_count = 512;
    let mut data_gen = BatchGenerator::new()
        .col(Box::new(
            IncrementingInt32::new().named("filter_me".to_owned()),
        ))
        .col(Box::new(RandomVector::new().named("indexable".to_owned())));

    fixture
        .create_with_data(data_gen.batch(row_count))
        .await
        .unwrap();
    fixture
        .append_data(data_gen.batch(row_count))
        .await
        .unwrap();
    fixture.create_some_index().await.unwrap();
    fixture.delete_data("filter_me < 20").await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    fixture
        .overwrite_data(data_gen.batch(row_count))
        .await
        .unwrap();
    fixture.delete_data("filter_me >= 40").await.unwrap();

    let before_count = fixture.count_files().await.unwrap();
    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
        .await
        .unwrap();
    let after_count = fixture.count_files().await.unwrap();

    let data_files_removed = (before_count.num_data_files - after_count.num_data_files) as u64;
    let transaction_files_removed = (before_count.num_tx_files - after_count.num_tx_files) as u64;
    let index_files_removed = (before_count.num_index_files - after_count.num_index_files) as u64;
    let deletion_files_removed =
        (before_count.num_delete_files - after_count.num_delete_files) as u64;

    assert_eq!(removed.data_files_removed, data_files_removed);
    assert_eq!(removed.transaction_files_removed, transaction_files_removed);
    assert_eq!(removed.index_files_removed, index_files_removed);
    assert_eq!(removed.deletion_files_removed, deletion_files_removed);
    assert_gt!(removed.data_files_removed, 0);
    assert_gt!(removed.transaction_files_removed, 0);
    assert_gt!(removed.index_files_removed, 0);
    assert_gt!(removed.deletion_files_removed, 0);
}

#[rstest]
#[case::aged(false, 10)]
#[case::delete_unverified(true, 1)]
#[tokio::test]
async fn cleanup_failed_commit_data_file(
    #[case] delete_unverified: bool,
    #[case] cleanup_day: i64,
) {
    // We should clean up data files that are written but the commit failed
    // for whatever reason

    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let mut fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let expected = fixture
        .open()
        .await
        .unwrap()
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    // The failed write is newer than every manifest, so a retained-manifest
    // listing cutoff must not hide it from the age and policy checks.
    MockClock::set_system_time(TimeDelta::try_days(1).unwrap().to_std().unwrap());
    fixture.block_commits();
    assert!(fixture.append_some_data().await.is_err());
    MockClock::set_system_time(TimeDelta::try_days(cleanup_day).unwrap().to_std().unwrap());

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 2);
    assert_eq!(before_count.num_manifest_files, 1);
    // An absent manifest at write verification leaves its transaction for GC.
    assert_eq!(before_count.num_tx_files, 2);

    let removed = fixture
        .run_cleanup_with_override(
            utc_now() - TimeDelta::try_days(7).unwrap(),
            Some(delete_unverified),
            None,
        )
        .await
        .unwrap();

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(removed.old_versions, 0);
    assert_eq!(removed.data_files_removed, 1);
    assert_eq!(removed.transaction_files_removed, 1);
    assert_eq!(
        removed.bytes_removed,
        before_count.num_bytes - after_count.num_bytes
    );

    assert_eq!(after_count.num_data_files, 1);
    assert_eq!(after_count.num_manifest_files, 1);
    assert_eq!(after_count.num_tx_files, 1);
    let surviving = fixture.open().await.unwrap();
    assert_eq!(surviving.scan().try_into_batch().await.unwrap(), expected);
    let live_transaction = surviving
        .table_state
        .base
        .clone()
        .join(TRANSACTIONS_DIR)
        .join(surviving.manifest.transaction_file.as_deref().unwrap());
    assert!(
        surviving
            .table_state
            .storage
            .exists(&live_transaction)
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn can_recover_delete_failure() {
    // We want to make sure that an I/O error during the cleanup process doesn't
    // prevent us from running cleanup again later.
    let mut fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    // The delete operation should delete the first version and its
    // data file.  However, we will block the manifest file from getting
    // cleaned up by simulating an I/O error.
    fixture.block_delete_manifest();

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 2);
    assert_eq!(before_count.num_manifest_files, 2);

    // A file that cannot be deleted is counted and skipped, not fatal: one
    // transient failure must not discard a sweep over millions of objects.
    let interrupted = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
        .await
        .unwrap();
    assert_eq!(interrupted.failed_deletes, 1);
    assert_eq!(
        interrupted.old_versions, 0,
        "a manifest that failed to delete is not a removed version"
    );

    // Every candidate is attempted, so the data file goes even though the
    // manifest delete fails. This no longer depends on buffering order.
    let mid_count = fixture.count_files().await.unwrap();
    assert_eq!(mid_count.num_data_files, 1);
    assert_eq!(mid_count.num_manifest_files, 2);

    fixture.unblock_delete_manifest();

    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
        .await
        .unwrap();

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(removed.old_versions, 1);
    assert_eq!(
        removed.bytes_removed,
        mid_count.num_bytes - after_count.num_bytes
    );

    assert_eq!(after_count.num_data_files, 1);
    assert_eq!(after_count.num_manifest_files, 1);
}

#[rstest]
#[case::missing(true, 0)]
#[case::permission_denied(false, 2)]
#[tokio::test]
async fn cleanup_handles_wrapped_delete_errors(
    #[case] is_missing: bool,
    #[case] expected_failed_deletes: u64,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 1.into())
    };
    fixture.create_with_data(data()).await.unwrap();
    fixture.append_data(data()).await.unwrap();
    fixture.overwrite_data(data()).await.unwrap();

    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "concurrent_data_delete",
        Arc::new(move |method, path| {
            if method == "delete" && path.extension() == Some("lance") {
                if is_missing {
                    // Simulate another cleanup removing the file after listing.
                    std::fs::remove_file(lance_io::local::to_local_path(path))?;
                    return Err(Error::not_found(path.to_string()));
                }
                return Err(Error::from(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "cleanup delete denied",
                )));
            }
            Ok(())
        }),
    );

    let dataset = fixture.load().await.unwrap();
    let logs = tempfile::NamedTempFile::new().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_max_level(tracing::Level::WARN)
        .with_writer(logs.reopen().unwrap())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let stats = dataset
        .cleanup(
            CleanupPolicyBuilder::default()
                .versions(vec![1, 2])
                .unwrap()
                .build(),
        )
        .with_delete_concurrency(2)
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(stats.old_versions, 2);
    assert_eq!(stats.failed_deletes, expected_failed_deletes);
    assert_eq!(stats.data_files_removed, if is_missing { 2 } else { 0 });
    assert_eq!(
        fixture.count_files().await.unwrap().num_data_files,
        if is_missing { 1 } else { 3 }
    );
    assert_eq!(fixture.count_rows().await.unwrap(), 2);
    let output = std::fs::read_to_string(logs.path()).unwrap();
    assert_eq!(
        output
            .matches("failed to delete file; continuing and counting it")
            .count(),
        usize::from(!is_missing),
        "missing files must be silent; other failures warn once per sweep: {output}"
    );
}

/// A coalesced bulk delete must report what it did: removed keys count as
/// removed, a key another writer removed still counts, and a rejected or
/// unreported key is a failure that a later sweep retries.
#[tokio::test]
async fn bulk_cleanup_counts_mixed_outcomes() {
    let observations = Arc::new(BulkDeleteObservations::new());
    let uri = format!("memory://{}", Uuid::new_v4());
    let dataset = Dataset::write(
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 2.into()),
        uri.as_str(),
        Some(WriteParams {
            store_params: Some(StorageParams {
                backend_wrappers: vec![Arc::new(BulkDeleteStoreWrapper {
                    observations: Arc::clone(&observations),
                    latency: Duration::ZERO,
                })],
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Every class is an unreferenced data file, and together they cross the bulk
    // threshold, so one request carries the whole batch.
    let data_dir = dataset.data_dir();
    let mut removed_paths = Vec::new();
    let mut unreported = Vec::new();
    let mut rejected = Vec::new();
    for (class, count) in [("ok", 110), ("gone", 5), ("rejected", 5), ("omitted", 5)] {
        for index in 0..count {
            let path = data_dir
                .clone()
                .join(format!("orphan-{class}-{index:03}.lance"));
            dataset
                .table_state
                .storage
                .put(&path, &[0u8; 64])
                .await
                .unwrap();
            match class {
                "rejected" => rejected.push(path),
                "omitted" => unreported.push(path),
                _ => removed_paths.push(path),
            }
        }
    }
    let policy = || {
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now() + TimeDelta::try_days(1).unwrap())
            .delete_unverified(true)
            .build()
    };

    let removed = dataset
        .cleanup(policy())
        .with_delete_concurrency(2)
        .unwrap()
        .execute()
        .await
        .unwrap();

    assert_eq!(removed.data_files_removed, removed_paths.len() as u64);
    assert_eq!(removed.bytes_removed, 64 * removed_paths.len() as u64);
    // A rejected key and a key the response never mentioned are both failures:
    // an unknown outcome is not evidence of removal.
    assert_eq!(
        removed.failed_deletes,
        (rejected.len() + unreported.len()) as u64
    );
    assert_eq!(observations.batch_sizes(), vec![125]);
    for path in removed_paths.iter().chain(&unreported) {
        assert!(
            !dataset.table_state.storage.exists(path).await.unwrap(),
            "{path} survived"
        );
    }
    for path in &rejected {
        assert!(
            dataset.table_state.storage.exists(path).await.unwrap(),
            "{path} was rejected but is gone"
        );
    }

    // A retry with the rejections cleared finishes the sweep, so counting them as
    // failures left the files discoverable.
    observations.inject_outcomes.store(false, Ordering::SeqCst);
    let retried = dataset
        .cleanup(policy())
        .with_delete_concurrency(2)
        .unwrap()
        .execute()
        .await
        .unwrap();
    // Only the rejected keys remain to delete; the unreported ones are already
    // gone, so the retry converges instead of double counting them.
    assert_eq!(retried.data_files_removed, rejected.len() as u64);
    assert_eq!(retried.failed_deletes, 0);
    assert_eq!(retried.bytes_removed, 64 * rejected.len() as u64);

    // A request that fails as a whole reports no per-path outcome. Every path it
    // carried is unresolved, so all of them are failures, not just the one error.
    observations
        .fail_whole_request
        .store(true, Ordering::SeqCst);
    let unreachable_paths = (0..120)
        .map(|index| {
            data_dir
                .clone()
                .join(format!("orphan-unreachable-{index:03}.lance"))
        })
        .collect::<Vec<_>>();
    for path in &unreachable_paths {
        dataset
            .table_state
            .storage
            .put(path, &[0u8; 64])
            .await
            .unwrap();
    }
    let unreachable = dataset
        .cleanup(policy())
        .with_delete_concurrency(2)
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(unreachable.data_files_removed, 0);
    assert_eq!(unreachable.bytes_removed, 0);
    assert_eq!(unreachable.failed_deletes, 120);
    for path in &unreachable_paths {
        assert!(
            dataset.table_state.storage.exists(path).await.unwrap(),
            "{path} was counted as failed but is gone"
        );
    }

    observations
        .fail_whole_request
        .store(false, Ordering::SeqCst);
    let recovered = dataset
        .cleanup(policy())
        .with_delete_concurrency(2)
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(recovered.data_files_removed, 120);
    assert_eq!(recovered.failed_deletes, 0);

    // Even a tolerance larger than the batch cannot admit a request-level
    // failure. The descriptor must remain available to the next sweep.
    let descriptor = data_dir.clone().join("old.lance");
    let store = &dataset.table_state.storage;
    store.put(&descriptor, b"descriptor").await.unwrap();
    for i in 0..BULK_DELETE_MIN_FILES {
        store
            .put(
                &data_dir.clone().join("old").join(format!("{i}.blob")),
                b"payload",
            )
            .await
            .unwrap();
    }
    observations
        .fail_whole_request
        .store(true, Ordering::SeqCst);
    let error = dataset
        .cleanup(policy())
        .with_max_isolated_payload_delete_failures(200)
        .execute()
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "bulk delete request rejected");
    assert!(store.exists(&descriptor).await.unwrap());
}

#[tokio::test]
async fn cleanup_preserves_unmanaged_dirs_and_files() {
    // Ensure cleanup does not delete unmanaged directories/files under the dataset root
    // Uses MockDatasetFixture and run_cleanup_with_override to match other tests' style
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let registry = Arc::new(StorageRegistry::default());
    let (os, base) =
        Storage::from_uri_and_params(registry, &fixture.dataset_path, &fixture.os_params())
            .await
            .unwrap();

    // Create unmanaged directories/files under dataset root
    let img = base.clone().join("images").join("clip.mp4");
    let misc = base.clone().join("misc").join("notes.txt");
    let branch_file = base.clone().join("tree").join("branchA").join("data.bin");
    os.put(&img, b"video").await.unwrap();
    os.put(&misc, b"notes").await.unwrap();
    os.put(&branch_file, b"branch").await.unwrap();

    // Create a temporary manifest file that should be cleaned
    let tmp_manifest = base.clone().join("_versions").join(".tmp").join("orphan");
    os.put(&tmp_manifest, b"tmp").await.unwrap();
    // Delete the _transactions directory so that we can test that if not_found err will be swallowed
    os.remove_dir_all(base.clone().join(TRANSACTIONS_DIR))
        .await
        .unwrap();

    fixture
        .run_cleanup_with_override(utc_now(), Some(true), Some(false))
        .await
        .unwrap();

    // Temp manifest file is managed by Lance and should be removed
    assert!(!os.exists(&tmp_manifest).await.unwrap());
    // Unrelated files must remain
    assert!(os.exists(&img).await.unwrap());
    assert!(os.exists(&misc).await.unwrap());
    assert!(os.exists(&branch_file).await.unwrap());
}

#[rstest]
#[case::single_failure(1, 0, false)]
#[case::bulk_failure(100, 0, false)]
#[case::single_isolated(1, 1, false)]
#[case::bulk_isolated(100, 1, false)]
#[case::single_request(1, 16, true)]
#[tokio::test]
async fn payload_failure_quota(
    #[case] count: usize,
    #[case] limit: u64,
    #[case] request: bool,
) -> Result<()> {
    let observations = Arc::new(BulkDeleteObservations::new());
    observations
        .fail_whole_request
        .store(request, Ordering::SeqCst);
    let dataset = deletion_fixture(observations.clone(), None).await?;
    let store = &dataset.table_state.storage;
    let descriptor = dataset.data_dir().join("dead.lance");
    store.put(&descriptor, b"d").await?;
    for i in 0..count {
        let name = if i == 0 {
            "key-denied-0.blob".into()
        } else {
            format!("{i}.blob")
        };
        store
            .put(&dataset.data_dir().join("dead").join(name), b"x")
            .await?;
    }
    let result = dataset
        .cleanup(expire_below(1, true))
        .with_max_isolated_payload_delete_failures(limit)
        .execute()
        .await;
    assert_eq!(observations.batch_sizes()[0], count);
    if request || limit == 0 {
        assert_contains!(
            result.unwrap_err().to_string(),
            if request {
                "bulk delete request rejected"
            } else {
                "payload batch delete failed"
            }
        );
        assert!(store.exists(&descriptor).await?);
    } else {
        assert_eq!(result?.failed_deletes, 1);
        assert!(!store.exists(&descriptor).await?);
    }
    Ok(())
}

#[tokio::test]
async fn late_cascade_failure_cancels_barrier_waiters() {
    let barrier = tokio::sync::Barrier::new(32);
    let later_steps = std::sync::atomic::AtomicUsize::new(0);
    let barrier = &barrier;
    let later_steps = &later_steps;
    let tasks = (0..32).map(|index| async move {
        if index == 31 {
            return Err(Error::internal("payload failure"));
        }
        for _ in 2..=3 {
            barrier.wait().await;
            later_steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(super::super::CleanupRunResult::default())
    });
    let result = tokio::time::timeout(
        Duration::from_secs(1),
        super::super::run_cascade_children(tasks),
    )
    .await
    .unwrap();
    assert_contains!(result.unwrap_err().to_string(), "payload failure");
    assert_eq!(later_steps.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[tokio::test]
async fn dropping_cleanup_retains_branch_protection() -> Result<()> {
    let observations = Arc::new(BulkDeleteObservations::new());
    let mut main = deletion_fixture(observations.clone(), None).await?;
    let branch = main.create_branch("fork", 1, None).await?;
    for index in 0..BULK_DELETE_MIN_FILES {
        let path = branch
            .data_dir()
            .join("orphan")
            .join(format!("{index}.blob"));
        branch.table_state.storage.put(&path, b"x").await?;
    }
    let (gate, mut requests) = tokio::sync::mpsc::unbounded_channel();
    *observations.gate.lock().unwrap() = Some(gate);
    let operation = branch.cleanup(expire_below(1, true));
    let mut cleanup = Box::pin(operation.execute());
    let (paths, release) = tokio::select! {
        result = &mut cleanup => panic!("cleanup finished before the delete gate: {result:?}"),
        request = requests.recv() => request.unwrap(),
    };
    assert_eq!(paths.len(), BULK_DELETE_MIN_FILES);
    drop(release);
    drop(cleanup);
    *observations.gate.lock().unwrap() = None;

    let delete_result = main.delete_branch("fork").await;
    assert!(
        matches!(delete_result, Err(Error::RefConflict { .. })),
        "branch deletion after cancelled cleanup returned {delete_result:?}"
    );
    Ok(())
}

#[tokio::test]
async fn deletion_waits_for_completion_before_advancing() -> Result<()> {
    use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
    let records = Arc::new(IdentifiedStore::default());
    let (gate, mut requests) = tokio::sync::mpsc::unbounded_channel();
    let observations = Arc::new(BulkDeleteObservations::new());
    let mut dataset = deletion_fixture(
        observations.clone(),
        Some(Arc::new(ExternalManifestCommitHandler {
            external_manifest_store: records.clone(),
        })),
    )
    .await?;
    dataset.update_config([("key", "value")]).await?;
    let store = &dataset.table_state.storage;
    let descriptor = dataset.data_dir().join("dead.lance");
    let payload = dataset.data_dir().join("dead").join("x.blob");
    store.put(&descriptor, b"d").await?;
    store.put(&payload, b"x").await?;
    let manifest = Path::parse(records.get("", 1).await?)?;
    *observations.gate.lock().unwrap() = Some(gate);
    let operation = dataset.cleanup(expire_below(2, true));
    let mut cleanup = Box::pin(operation.execute());
    let mut saw_descriptor = false;
    let mut saw_manifest = false;
    loop {
        tokio::select! {
            result = &mut cleanup => { result?; break; }
            request = requests.recv() => {
                let (paths, release) = request.unwrap();
                assert!(futures::poll!(&mut cleanup).is_pending());
                assert!(records.get("",1).await.is_ok());
                if paths.contains(&payload) {
                    assert!(requests.is_empty());
                    assert!(store.exists(&descriptor).await?);
                } else {
                    assert!(!store.exists(&payload).await?);
                    if paths.contains(&descriptor) {
                        saw_descriptor = true;
                        assert!(store.exists(&manifest).await?);
                    }
                    if paths.contains(&manifest) {
                        assert!(saw_descriptor);
                        assert!(!store.exists(&descriptor).await?);
                        saw_manifest = true;
                    }
                }
                release.send(()).unwrap();
            }
        }
    }
    assert!(saw_manifest);
    assert!(records.get("", 1).await.unwrap_err().is_not_found());
    Ok(())
}

pub(super) async fn deletion_fixture(
    observations: Arc<BulkDeleteObservations>,
    commit_handler: Option<Arc<dyn lance_table::io::commit::CommitHandler>>,
) -> Result<Dataset> {
    let uri = format!("memory://{}", Uuid::new_v4());
    InsertBuilder::new(uri.as_str())
        .with_params(&WriteParams {
            commit_handler,
            store_params: Some(StorageParams {
                backend_wrappers: vec![Arc::new(BulkDeleteStoreWrapper {
                    observations,
                    latency: Duration::ZERO,
                })],
                ..Default::default()
            }),
            ..Default::default()
        })
        .execute(vec![arrow_array::record_batch!(("i", Int32, [1])).unwrap()])
        .await
}

#[cfg(unix)]
#[tokio::test]
async fn local_payload_permission_denied_counts_as_one_failure() -> Result<()> {
    let root = TempStrDir::default();
    let uri = format!("file-object-store://{}", root.as_str());
    let dataset = InsertBuilder::new(uri.as_str())
        .execute(vec![arrow_array::record_batch!(("i", Int32, [1]))?])
        .await?;
    let data = std::path::Path::new(root.as_str()).join("data");
    let locked = data.join("locked");
    std::fs::create_dir(&locked)?;
    let denied = locked.join("old.blob");
    let descriptor = data.join("dead.lance");
    std::fs::write(&denied, b"x")?;
    std::fs::write(&descriptor, b"d")?;
    let original = locked.metadata()?.permissions();
    let mut readonly = original.clone();
    readonly.set_readonly(true);
    std::fs::set_permissions(&locked, readonly)?;
    // Privileged processes can bypass directory permissions.
    let writable = std::fs::write(locked.join("probe"), b"").is_ok();
    let result = dataset.cleanup(expire_below(1, true)).execute().await;
    std::fs::set_permissions(&locked, original)?;
    assert_eq!(result?.failed_deletes, u64::from(!writable));
    assert_eq!(denied.exists(), !writable);
    assert!(!descriptor.exists());
    Ok(())
}

#[cfg(feature = "aws")]
#[rstest]
#[case::isolated(403, "AccessDenied", 1)]
#[case::over_limit(403, "AccessDenied", 0)]
#[case::unavailable(503, "ServiceUnavailable", 1)]
#[tokio::test]
async fn opendal_payload_delete(
    #[case] status: u16,
    #[case] code: &str,
    #[case] limit: u64,
) -> Result<()> {
    let server = MockServer::start().await;
    Mock::given(method("DELETE"))
        .and(path_regex(r"/denied\.blob$"))
        .respond_with(ResponseTemplate::new(status).set_body_string(format!(
            "<Error><Code>{code}</Code><Message>{code}</Message></Error>"
        )))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    let should_continue = status == 403 && limit == 1;
    Mock::given(method("POST"))
        .and(body_string_contains("dead.lance"))
        .respond_with(ResponseTemplate::new(200).set_body_string("<DeleteResult/>"))
        .expect(u64::from(should_continue))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(body_string_contains(".blob"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            "<DeleteResult><Error><Key>table/data/dead/denied.blob</Key><Code>{code}</Code><Message>{code}</Message></Error></DeleteResult>"
        )))
        .mount(&server)
        .await;

    // Keep dataset IO in memory and route deletes through the OpenDAL S3 adapter.
    let memory = memory_backend();
    let wrapper = TestBackendWrapper::new(move |backend| {
        Arc::new(BulkDeleteStore {
            inner: memory.clone(),
            observations: Arc::new(BulkDeleteObservations {
                request_store: Some(backend),
                ..BulkDeleteObservations::new()
            }),
            latency: Duration::ZERO,
        })
    });
    let options = HashMap::from([
        ("use_opendal".into(), "true".into()),
        ("endpoint".into(), server.uri()),
        ("region".into(), "us-east-1".into()),
        ("skip_signature".into(), "true".into()),
        ("disable_config_load".into(), "true".into()),
        ("client_max_retries".into(), "0".into()),
        // The throttle layer would otherwise split delete streams into single requests.
        ("lance_aimd_max_retries".into(), "0".into()),
    ]);
    let dataset = InsertBuilder::new("s3://cleanup-test/table")
        .with_params(&WriteParams {
            store_params: Some(StorageParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(options),
                )),
                backend_wrappers: vec![Arc::new(wrapper)],
                ..Default::default()
            }),
            ..Default::default()
        })
        .execute(vec![arrow_array::record_batch!(("i", Int32, [1]))?])
        .await?;
    let store = &dataset.table_state.storage;
    let descriptor = dataset.data_dir().join("dead.lance");
    let dir = dataset.data_dir().join("dead");
    store.put(&descriptor, b"d").await?;
    // Reach the bulk threshold for the subsequent descriptor step.
    for i in 1..BULK_DELETE_MIN_FILES {
        store
            .put(&dataset.data_dir().join(format!("{i}.lance")), b"d")
            .await?;
    }
    for name in ["a.blob", "denied.blob", "b.blob"] {
        store.put(&dir.child(name), b"x").await?;
    }
    let result = dataset
        .cleanup(expire_below(1, true))
        .with_max_isolated_payload_delete_failures(limit)
        .execute()
        .await;
    if should_continue {
        assert_eq!(result?.failed_deletes, 1);
        assert!(!store.exists(&dir.child("a.blob")).await?);
        assert!(!store.exists(&dir.child("b.blob")).await?);
        assert!(!store.exists(&descriptor).await?);
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::Cleanup { .. }));
        assert_contains!(error.to_string(), "payload batch delete failed");
        assert!(store.exists(&descriptor).await?);
    }
    assert!(store.exists(&dir.child("denied.blob")).await?);
    Ok(())
}

#[cfg(feature = "aws")]
#[rstest]
#[tokio::test]
async fn payload_http_error_aborts(#[values(404, 408, 504)] status: u16) -> Result<()> {
    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .respond_with(wiremock::ResponseTemplate::new(status))
        .expect(1)
        .mount(&server)
        .await;
    use lance_io::storage::StorageProvider;
    let s3_params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("aws_region".to_string(), "us-east-1".to_string()),
                ("aws_endpoint".to_string(), server.uri()),
                ("aws_allow_http".to_string(), "true".to_string()),
                ("aws_skip_signature".to_string(), "true".to_string()),
                ("client_max_retries".to_string(), "0".to_string()),
            ]),
        ))),
        ..Default::default()
    };
    let s3 = lance_io::storage::providers::aws::AwsStoreProvider
        .new_backend(
            url::Url::parse("s3://bucket-mlkwwpij/table").unwrap(),
            &s3_params,
        )
        .await?
        .backend;
    let observations = Arc::new(BulkDeleteObservations {
        request_store: Some(s3),
        ..BulkDeleteObservations::new()
    });
    let mut dataset = deletion_fixture(observations.clone(), None).await?;
    let manifest = dataset.manifest_location().path.clone();
    dataset.update_config([("key", "value")]).await?;
    let store = &dataset.table_state.storage;
    let descriptor = dataset.data_dir().join("dead.lance");
    store.put(&descriptor, b"d").await?;
    store
        .put(&dataset.data_dir().join("dead").join("x.blob"), b"x")
        .await?;
    let error = dataset
        .cleanup(expire_below(2, true))
        .execute()
        .await
        .unwrap_err();
    assert_eq!(observations.batch_sizes(), vec![1]);
    assert_contains!(error.to_string(), status.to_string());
    assert!(store.exists(&descriptor).await?);
    assert!(store.exists(&manifest).await?);
    Ok(())
}

#[rstest]
#[case::success("ok", 0)]
#[case::missing("missing", 0)]
#[case::wrapped_not_found("wrapped", 1)]
#[case::unattributed("denied", 1)]
#[case::timeout("timeout", 1)]
#[case::spill_cap("spill", 1)]
#[tokio::test]
async fn ordered_payload_cleanup(#[case] outcome: &'static str, #[case] limit: u64) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.load().await.unwrap();
    let store = &dataset.table_state.storage;
    let blob = dataset
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("old.blob");
    let payload = dataset
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("task")
        .join("attempt")
        .join("old.payload");
    store.put(&blob, b"first").await.unwrap();
    if outcome != "wrapped" {
        store.put(&payload, b"second").await.unwrap();
    }
    age_past_blob_upload_deadline(&fixture);
    let before = fixture.count_files().await.unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = calls.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "observe_cleanup",
        Arc::new(move |method, path| {
            if method != "delete" {
                return Ok(());
            }
            recorded.lock().unwrap().push(path.clone());
            if path.extension() == Some("blob") {
                match outcome {
                    "missing" => {
                        std::fs::remove_file(lance_io::local::to_local_path(path))?;
                    }
                    "wrapped" => return Err(Error::not_found(path.to_string())),
                    "timeout" => {
                        return Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into());
                    }
                    "denied" => {
                        return Err(
                            std::io::Error::from(std::io::ErrorKind::PermissionDenied).into()
                        );
                    }
                    _ => {}
                }
            }
            Ok(())
        }),
    );
    let result = dataset
        .cleanup(expire_below(2, true))
        .with_payload_merge_config(PayloadMergeConfig {
            memory_budget_bytes: 1,
            max_spill_bytes: if outcome == "spill" { 0 } else { 4096 },
            ..Default::default()
        })
        .unwrap()
        .with_max_isolated_payload_delete_failures(limit)
        .execute()
        .await;
    let after = fixture.count_files().await.unwrap();
    let calls = calls.lock().unwrap().clone();
    if outcome == "spill" {
        assert_contains!(result.unwrap_err().to_string(), "max_spill_bytes");
        assert!(calls.is_empty());
        assert_eq!(before.num_bytes, after.num_bytes);
        return;
    }
    assert!(calls.contains(&blob));
    if matches!(outcome, "timeout" | "denied" | "wrapped") {
        let error = result.unwrap_err();
        if outcome == "wrapped" {
            assert_eq!(calls, vec![blob.clone()]);
            assert!(matches!(error, Error::Cleanup { .. }));
            assert_contains!(error.to_string(), "payload batch delete failed");
        }
        assert!(
            calls
                .iter()
                .all(|p| matches!(p.extension(), Some("blob" | "payload")))
        );
        assert_eq!(after.num_data_files, 2);
        assert_eq!(after.num_manifest_files, 2);
        return;
    }
    let stats = result.unwrap();
    assert!(calls.contains(&payload));
    assert!(calls.iter().any(|p| p.extension() == Some("lance")));
    assert!(calls.iter().any(|p| p.extension() == Some("manifest")));
    assert!(
        calls
            .iter()
            .map(|path| match path.extension() {
                Some("blob" | "payload") => 1,
                Some("manifest") => 3,
                _ => 2,
            })
            .is_sorted(),
        "{calls:?}"
    );
    assert_eq!(stats.old_versions, 1);
    assert_eq!(stats.failed_deletes, 0);
    assert_eq!(stats.bytes_removed, before.num_bytes - after.num_bytes);
    assert!(!store.exists(&blob).await.unwrap());
}
