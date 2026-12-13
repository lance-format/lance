// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for deletion.

use super::*;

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
        HashSet::new(),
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
            .object_store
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
            store_params: Some(ObjectStoreParams {
                object_store_wrapper: Some(Arc::new(BulkDeleteStoreWrapper {
                    observations: Arc::clone(&observations),
                    latency: Duration::ZERO,
                })),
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
                .object_store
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
            !dataset.table_state.object_store.exists(path).await.unwrap(),
            "{path} survived"
        );
    }
    for path in &rejected {
        assert!(
            dataset.table_state.object_store.exists(path).await.unwrap(),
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
            .object_store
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
            dataset.table_state.object_store.exists(path).await.unwrap(),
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
}

#[tokio::test]
async fn cleanup_preserves_unmanaged_dirs_and_files() {
    // Ensure cleanup does not delete unmanaged directories/files under the dataset root
    // Uses MockDatasetFixture and run_cleanup_with_override to match other tests' style
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let registry = Arc::new(ObjectStoreRegistry::default());
    let (os, base) =
        ObjectStore::from_uri_and_params(registry, &fixture.dataset_path, &fixture.os_params())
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
