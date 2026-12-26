// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

// Helper function to check that the number of files is correct.
async fn check_num_files(fixture: &MockDatasetFixture, num_expected_files: usize) {
    let file_count = fixture.count_files().await.unwrap();

    assert_eq!(file_count.num_data_files, num_expected_files);
    assert_eq!(file_count.num_manifest_files, num_expected_files);
    assert_eq!(file_count.num_tx_files, num_expected_files);
}

/// Writes a data, a transaction and a deletion file that no manifest references.
async fn write_orphans(dataset: &Dataset, read_version: u64) -> Vec<Path> {
    let orphans = vec![
        dataset.data_dir().join(format!("{}.lance", Uuid::new_v4())),
        dataset
            .transactions_dir()
            .join(format!("{read_version}-{}.txn", Uuid::new_v4())),
        dataset
            .deletions_dir()
            .join(format!("0-{read_version}-99.arrow")),
    ];
    for orphan in &orphans {
        dataset
            .table_state
            .storage
            .put(orphan, &[0u8; 1024])
            .await
            .unwrap();
    }
    orphans
}

#[rstest]
// Aged past the unverified threshold, collected by the default policy.
#[case::aged(false, 20, true)]
// Fresh, but `delete_unverified` waives the age protection entirely.
#[case::delete_unverified(true, 4, true)]
// Fresh, so the default policy keeps them, even the ones older than the
// retained floor that it lists.
#[case::fresh(false, 4, false)]
#[tokio::test]
async fn cleanup_deletes_aged_orphan_newer_than_retained_manifests(
    #[case] delete_unverified: bool,
    #[case] cleanup_day: i64,
    #[case] removes_orphans: bool,
) {
    // A file referenced by no manifest (e.g. abandoned `write_fragments`
    // output, or the transaction and deletion files of a commit that never
    // landed) is deleted once it ages past the unverified threshold, or at once
    // under `delete_unverified`, and its mtime is unrelated to the retained
    // floor. Younger ones stay unless `delete_unverified` is set. Files a
    // retained version references stay, even when they are newer than that
    // floor.
    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(1).unwrap().to_std().unwrap());
    fixture.append_some_data().await.unwrap();
    // Older than the retained floor, so every case lists them.
    MockClock::set_system_time(TimeDelta::try_hours(42).unwrap().to_std().unwrap());
    let dataset = fixture.open().await.unwrap();
    let mut orphans = write_orphans(&dataset, 2).await;
    MockClock::set_system_time(TimeDelta::try_days(2).unwrap().to_std().unwrap());
    fixture.append_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_hours(60).unwrap().to_std().unwrap());
    fixture.delete_data("_rowid < 20").await.unwrap();
    // Every deletion file but the orphan written above.
    let retained_deletions = fixture.count_files().await.unwrap().num_delete_files - 1;
    assert!(
        retained_deletions > 0,
        "the delete must write a deletion file"
    );
    let num_rows = fixture.count_rows().await.unwrap();

    // Newer than every manifest.
    MockClock::set_system_time(TimeDelta::try_days(3).unwrap().to_std().unwrap());
    orphans.extend(write_orphans(&dataset, 4).await);

    MockClock::set_system_time(TimeDelta::try_days(cleanup_day).unwrap().to_std().unwrap());

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 5);
    assert_eq!(before_count.num_manifest_files, 4);
    assert_eq!(before_count.num_tx_files, 6);
    assert_eq!(before_count.num_delete_files, retained_deletions + 2);

    // The two oldest versions go. The append at day 2 and the delete after it
    // stay, so the delete's deletion files are newer than the retained floor.
    let removed = fixture
        .run_cleanup_with_override(
            DateTime::UNIX_EPOCH + TimeDelta::try_hours(36).unwrap(),
            Some(delete_unverified),
            None,
        )
        .await
        .unwrap();

    let (orphans_removed, orphans_kept) = if removes_orphans { (2, 0) } else { (0, 2) };
    assert_eq!(removed.old_versions, 2);
    assert_eq!(removed.data_files_removed, orphans_removed);
    // The two expired versions' transaction files, and the orphans if they go.
    assert_eq!(removed.transaction_files_removed, 2 + orphans_removed);
    assert_eq!(removed.deletion_files_removed, orphans_removed);
    for orphan in &orphans {
        assert_eq!(
            dataset.table_state.storage.exists(orphan).await.unwrap(),
            !removes_orphans,
            "{orphan}"
        );
    }

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(after_count.num_manifest_files, 2);
    // The delete is partial, so the retained versions still reference every fragment.
    assert_eq!(after_count.num_data_files, 3 + orphans_kept);
    assert_eq!(after_count.num_tx_files, 2 + orphans_kept);
    assert_eq!(
        after_count.num_delete_files,
        retained_deletions + orphans_kept
    );
    assert_eq!(fixture.count_rows().await.unwrap(), num_rows);
}

#[tokio::test]
async fn cleanup_explanation_uses_run_start_for_unverified_age() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();

    let run_start = TimeDelta::days(10);
    let cutoff = run_start - TimeDelta::days(7);
    let second = TimeDelta::seconds(1);
    for (name, modified_at) in [
        ("before-cutoff.lance", cutoff - second),
        ("at-cutoff.lance", cutoff),
        ("after-cutoff.lance", cutoff + second),
    ] {
        MockClock::set_system_time(modified_at.to_std().unwrap());
        dataset
            .table_state
            .storage
            .put(&dataset.data_dir().join(name), b"orphan")
            .await
            .unwrap();
    }

    // Advance only the mock clock while the read-only explanation reads manifests.
    let manifest_scan_time = run_start + TimeDelta::seconds(2);
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "advance_clock_on_manifest_read",
        Arc::new(move |operation, path| {
            if operation == "get_opts" && path.extension() == Some("manifest") {
                MockClock::set_system_time(manifest_scan_time.to_std().unwrap());
            }
            Ok(())
        }),
    );
    MockClock::set_system_time(run_start.to_std().unwrap());
    let explanation = dataset
        .cleanup(CleanupPolicy::default())
        .explain()
        .await
        .unwrap();

    assert_eq!(utc_now(), DateTime::UNIX_EPOCH + manifest_scan_time);
    let candidates: Vec<_> = explanation
        .candidate_files
        .iter()
        .map(|file| (file.path.as_str(), file.unverified))
        .collect();
    let older_file = dataset.data_dir().join("before-cutoff.lance");
    assert_eq!(candidates, [(older_file.as_ref(), true)]);
}

#[tokio::test]
async fn auto_cleanup_old_versions() {
    // Every n commits, all versions older than T should be deleted.
    //
    // We first make many commits and check that all of the versions are
    // present. We then wait until the "older_than" period has elapsed and
    // make many more commits. We check that, without explicitly calling
    // `fixture.run_cleanup`, the old versions are automatically cleaned
    // up and only the new ones remain. File counts are made after every
    // commit.
    let fixture = MockDatasetFixture::try_new().unwrap();

    fixture.create_some_data_with_auto_cleanup().await.unwrap();

    let dataset_config = &fixture.open().await.unwrap().manifest.config;
    let cleanup_interval: usize = dataset_config
        .get("lance.auto_cleanup.interval")
        .unwrap()
        .parse()
        .unwrap();

    let cleanup_older_than = TimeDelta::from_std(
        parse_duration(dataset_config.get("lance.auto_cleanup.older_than").unwrap()).unwrap(),
    )
    .unwrap();

    // First, write many files within the "older_than" window. Check that
    // no files are automatically cleaned up.
    for num_expected_files in 2..2 * cleanup_interval {
        fixture.overwrite_some_data().await.unwrap();
        check_num_files(&fixture, num_expected_files).await;
    }

    // Fast forward so we are outside of the "older_than" window.
    MockClock::set_system_time(
        (cleanup_older_than + TimeDelta::minutes(1))
            .to_std()
            .unwrap(),
    );

    // Write more files and check that those outside of the "older_than" window
    // are cleaned up.
    for num_expected_files in 2..cleanup_interval {
        fixture.overwrite_some_data().await.unwrap();
        check_num_files(&fixture, num_expected_files).await;
    }

    // Overwrite auto cleanup params with custom values
    let mut dataset = *(fixture.open().await.unwrap());
    let mut new_autoclean_params = HashMap::new();

    let new_cleanup_older_than_str = "1month 2days 2h 42min 6sec";
    let new_cleanup_older_than =
        TimeDelta::from_std(parse_duration(new_cleanup_older_than_str).unwrap()).unwrap();
    new_autoclean_params.insert(
        "lance.auto_cleanup.older_than".to_string(),
        new_cleanup_older_than_str.to_string(),
    );

    let new_cleanup_interval = 5;
    new_autoclean_params.insert(
        "lance.auto_cleanup.interval".to_string(),
        new_cleanup_interval.to_string(),
    );

    // Convert to new API format
    let config_updates = new_autoclean_params
        .into_iter()
        .map(|(k, v)| (k, Some(v)))
        .collect::<HashMap<String, Option<String>>>();
    dataset.update_config(config_updates).await.unwrap();

    // Fast forward so we are outside of the new "older_than" window.
    MockClock::set_system_time(
        (cleanup_older_than + new_cleanup_older_than + TimeDelta::minutes(2))
            .to_std()
            .unwrap(),
    );

    fixture.overwrite_some_data().await.unwrap();

    for num_expected_files in 2..new_cleanup_interval {
        fixture.overwrite_some_data().await.unwrap();
        check_num_files(&fixture, num_expected_files).await;
    }
}

#[tokio::test]
async fn auto_cleanup_age_before_earliest_timestamp_keeps_commit() {
    // The hook runs after the new manifest is published, so an age it cannot
    // apply has to fail the cleanup and leave the commit reported as done.
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut dataset = fixture.open().await.unwrap();
    dataset
        .update_config([
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.older_than", "300000years"),
        ])
        .await
        .unwrap();
    fixture.overwrite_some_data().await.unwrap();
    assert_eq!(fixture.open().await.unwrap().version().version, 3);
    assert_eq!(fixture.count_files().await.unwrap().num_manifest_files, 3);
}

#[tokio::test]
async fn test_auto_cleanup_interval_zero() {
    let fixture = MockDatasetFixture::try_new().unwrap();

    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    check_num_files(&fixture, 3).await;

    let mut dataset = fixture.open().await.unwrap();
    let mut config_updates = HashMap::new();
    config_updates.insert(
        "lance.auto_cleanup.interval".to_string(),
        Some("0".to_string()),
    );
    config_updates.insert(
        "lance.auto_cleanup.retain_versions".to_string(),
        Some("1".to_string()),
    );
    dataset
        .update_config(config_updates)
        .replace()
        .await
        .unwrap();

    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    // The last version before the new commit is retained, means we have 2 versions to assert
    check_num_files(&fixture, 2).await;

    fixture.overwrite_some_data().await.unwrap();
    check_num_files(&fixture, 2).await;
}

#[tokio::test]
async fn cleanup_recent_verified_files() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 2);
    assert_eq!(before_count.num_manifest_files, 2);

    // Not much time has passed but we can still delete the old manifest
    // and the related data files
    let before = utc_now();
    let removed = fixture.run_cleanup(before).await.unwrap();

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(removed.old_versions, 1);
    assert_eq!(
        removed.bytes_removed,
        before_count.num_bytes - after_count.num_bytes
    );

    assert_eq!(after_count.num_data_files, 1);
    assert_eq!(after_count.num_manifest_files, 1);
}

#[tokio::test]
async fn dont_cleanup_recent_unverified_files() {
    for (override_opt, old_files) in [
        (Some(false), false), // User provides false, files are new - do not delete
        (Some(true), false),  // User provides true, files are new - delete
        (None, true),         // Default, files are old - delete
        (None, false),        // Default, files are new - do not delete
    ] {
        MockClock::set_system_time(std::time::Duration::from_secs(0));
        let mut fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let failed_commit_time = TimeDelta::try_seconds(1).unwrap().to_std().unwrap();
        MockClock::set_system_time(failed_commit_time);
        fixture.block_commits();
        assert!(fixture.append_some_data().await.is_err());
        let dataset = fixture.open().await.unwrap();
        let blob_path = dataset
            .table_state
            .base
            .clone()
            .join("_blobs")
            .join("orphan.blob");
        dataset
            .table_state
            .storage
            .put(&blob_path, b"orphan")
            .await
            .unwrap();

        // RenameCommitHandler removes its staging manifest on rename failure,
        // so seed an orphan staging manifest at the failed-commit time to
        // cover cleanup of interrupted writes.
        let orphan_staging = Path::parse(format!(
            "{}-{}",
            ManifestNamingScheme::V2.manifest_path(&dataset.table_state.base, 2),
            Uuid::new_v4()
        ))
        .unwrap();
        dataset
            .table_state
            .storage
            .put(&orphan_staging, b"orphan-staging")
            .await
            .unwrap();

        let staging_manifests = dataset
            .table_state
            .storage
            .list(Some(&dataset.versions_dir()))
            .try_filter_map(|meta| {
                let relative_path = remove_prefix(&meta.location, &dataset.table_state.base);
                future::ready(Ok(staging_manifest_version(&relative_path)
                    .is_some()
                    .then_some(meta.location)))
            })
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(staging_manifests.len(), 1);
        let staging_manifest = &staging_manifests[0];

        let age = if old_files {
            TimeDelta::try_days(UNVERIFIED_THRESHOLD_DAYS + 1).unwrap()
        } else {
            TimeDelta::try_days(UNVERIFIED_THRESHOLD_DAYS - 1).unwrap()
        };
        MockClock::set_system_time(failed_commit_time + age.to_std().unwrap());

        // The above created some unreferenced data files but, since they
        // are not referenced in any manifest, and 7 days has not passed, we
        // cannot safely delete them unless the user overrides the safety check

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_data_files, 2);
        assert_eq!(before_count.num_manifest_files, 1);

        let before = utc_now();
        let removed = fixture
            .run_cleanup_with_override(before, override_opt, None)
            .await
            .unwrap();

        let should_delete = override_opt.unwrap_or(false) || old_files;

        let after_count = fixture.count_files().await.unwrap();
        assert_eq!(
            dataset
                .table_state
                .storage
                .exists(&blob_path)
                .await
                .unwrap(),
            !should_delete,
            "override={override_opt:?}, old_files={old_files}"
        );
        assert_eq!(removed.old_versions, 0);
        assert_eq!(
            removed.bytes_removed,
            before_count.num_bytes - after_count.num_bytes
        );

        if should_delete {
            assert_gt!(removed.bytes_removed, 0);
        } else {
            assert_eq!(removed.bytes_removed, 0);
        }
        assert_eq!(
            dataset
                .table_state
                .storage
                .exists(staging_manifest)
                .await
                .unwrap(),
            !should_delete
        );
    }
}

#[tokio::test]
async fn slow_auto_cleanup_does_not_block_the_triggering_write() {
    // The commit path gives automatic cleanup's read-only `explain` pass (see
    // `AUTO_CLEANUP_INLINE_BUDGET` in `io::commit::hooks`) a short budget and
    // cancels it instead of blocking the write that triggered it once that
    // budget is exceeded. Without that budget, a write against a slow or
    // throttled object store could hang for as long as cleanup takes to
    // finish listing old versions, even when nothing ends up removed --
    // exactly what a long manifest history on a slow or throttled
    // S3-compatible store costs, and exactly what `older_than` set far in
    // the future recreates here: nothing is ever eligible, but confirming
    // that still means listing everything.
    //
    // A plain write's own commit also lists the store a few times (resolving
    // the next version, etc.), so the fix is verified by comparing against an
    // identical write with `skip_auto_cleanup: true` rather than against the
    // injected latency directly: that isolates cleanup's own contribution
    // from the write's unrelated, pre-existing listing cost.
    //
    // `wait_list_per_call` is used instead of delete latency because a
    // `delete_stream` call is also on the ordinary (non-cleanup) write path:
    // every fragment promotes a staged file by deleting it, so throttling
    // deletes would also slow down the write that has nothing to do with
    // cleanup and defeat the comparison.
    let list_latency = Duration::from_millis(300);
    let store_params_for = || StorageParams {
        backend_wrappers: vec![Arc::new(ThrottledStoreWrapper {
            config: DelayConfig {
                wait_list_per_call: list_latency,
                ..Default::default()
            },
        })],
        ..Default::default()
    };
    let auto_cleanup = AutoCleanupParams {
        interval: 1,
        older_than: TimeDelta::try_days(365).unwrap(),
    };

    async fn create_then_overwrite(
        store_params: StorageParams,
        auto_cleanup: AutoCleanupParams,
        skip_auto_cleanup: bool,
    ) -> Duration {
        let uri = format!("shared-memory://{}/my_db", Uuid::new_v4());
        Dataset::write(
            some_batch(),
            &uri,
            Some(WriteParams {
                store_params: Some(store_params.clone()),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Create,
                auto_cleanup: Some(auto_cleanup),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let start = std::time::Instant::now();
        Dataset::write(
            some_batch(),
            &uri,
            Some(WriteParams {
                store_params: Some(store_params),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Overwrite,
                skip_auto_cleanup,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        start.elapsed()
    }

    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let baseline_elapsed =
        create_then_overwrite(store_params_for(), auto_cleanup.clone(), true).await;
    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let elapsed = create_then_overwrite(store_params_for(), auto_cleanup, false).await;

    let budget_margin = AUTO_CLEANUP_INLINE_BUDGET + Duration::from_millis(100);
    assert!(
        elapsed < baseline_elapsed + budget_margin,
        "write with cleanup enabled took {elapsed:?}, versus a {baseline_elapsed:?} baseline \
         with cleanup skipped -- more than the {budget_margin:?} budget-plus-slack cleanup is \
         allowed to add; it appears to have blocked the triggering write on a slow listing \
         pass instead of cancelling it once that pass ran long"
    );
}

#[tokio::test]
async fn slow_retain_versions_lookup_does_not_block_the_triggering_write() {
    // `lance.auto_cleanup.retain_versions` is resolved in `auto_cleanup_prepare`
    // itself (via `retain_n_versions`, which lists manifests through
    // `Dataset::version_refs`), not in `explain`. Bounding only `explain`
    // would leave this path free to list for as long as it likes before the
    // timeout is ever applied -- exactly the hang this budget exists to
    // avoid, just moved one step earlier. `AUTO_CLEANUP_INLINE_BUDGET` is
    // applied around preparing and explaining together so this listing is
    // covered too.
    //
    // As in the test above, an ordinary write's own commit also lists the
    // store a few times, so this compares against an identical write with
    // `skip_auto_cleanup: true` rather than against the injected latency
    // directly.
    let list_latency = Duration::from_millis(300);
    let store_params_for = || StorageParams {
        backend_wrappers: vec![Arc::new(ThrottledStoreWrapper {
            config: DelayConfig {
                wait_list_per_call: list_latency,
                ..Default::default()
            },
        })],
        ..Default::default()
    };

    // retain_versions set far larger than any history built here, so
    // nothing is ever eligible -- the budget is what's under test, not the
    // retention decision itself.
    async fn create_with_retain_versions(
        store_params: StorageParams,
        skip_auto_cleanup: bool,
    ) -> Duration {
        let uri = format!("shared-memory://{}/my_db", Uuid::new_v4());
        let mut dataset = Dataset::write(
            some_batch(),
            &uri,
            Some(WriteParams {
                store_params: Some(store_params.clone()),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Create,
                auto_cleanup: Some(AutoCleanupParams {
                    interval: 1,
                    older_than: TimeDelta::zero(),
                }),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .update_config([("lance.auto_cleanup.retain_versions", "1000000")])
            .await
            .unwrap();

        let start = std::time::Instant::now();
        Dataset::write(
            some_batch(),
            &uri,
            Some(WriteParams {
                store_params: Some(store_params),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Overwrite,
                skip_auto_cleanup,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        start.elapsed()
    }

    let baseline_elapsed = create_with_retain_versions(store_params_for(), true).await;
    let elapsed = create_with_retain_versions(store_params_for(), false).await;

    let budget_margin = AUTO_CLEANUP_INLINE_BUDGET + Duration::from_millis(100);
    assert!(
        elapsed < baseline_elapsed + budget_margin,
        "write with retain_versions configured took {elapsed:?}, versus a {baseline_elapsed:?} \
         baseline with cleanup skipped -- more than the {budget_margin:?} budget-plus-slack -- \
         retain_versions's own manifest listing in auto_cleanup_prepare appears to be running \
         outside the inline budget"
    );
}

#[tokio::test]
async fn auto_cleanup_is_skipped_while_already_in_flight_for_the_table() {
    // Backgrounding a slow cleanup (see the test above) means a later commit
    // on the same table can land while the previous commit's cleanup is still
    // running. Without coordination, that commit would start its own,
    // uncoordinated cleanup over the same manifest history -- unbounded
    // concurrent sweeps on one table. `CLEANUP_IN_FLIGHT` bounds this to at
    // most one in-flight cleanup per table; a commit that finds the table
    // already claimed skips cleanup entirely rather than racing the task
    // that is already running.
    //
    // This drives that logic directly, by claiming the table in
    // `CLEANUP_IN_FLIGHT` as a stand-in for a cleanup already running in the
    // background, instead of trying to land two real commits inside the same
    // narrow timing window.
    let uri = format!("shared-memory://{}/my_db", Uuid::new_v4());
    let store_params = StorageParams::default();
    let registry = Arc::new(StorageRegistry::default());
    let count_manifests = async || {
        let (os, path) = Storage::from_uri_and_params(registry.clone(), &uri, &store_params)
            .await
            .unwrap();
        os.list(Some(&path))
            .try_filter(|meta| future::ready(meta.location.extension() == Some("manifest")))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len()
    };

    // interval=1, older_than=0: every commit after the second one triggers
    // cleanup, and the version immediately preceding the triggering commit's
    // pre-commit snapshot is immediately eligible for removal.
    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let dataset = Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Create,
            auto_cleanup: Some(AutoCleanupParams {
                interval: 1,
                older_than: TimeDelta::zero(),
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let table_uri = dataset.uri().to_string();
    MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(count_manifests().await, 2);

    // Claim the table, as if a previous commit's cleanup were still running
    // in the background.
    assert!(CLEANUP_IN_FLIGHT.lock().unwrap().insert(table_uri.clone()));

    MockClock::set_system_time(TimeDelta::try_seconds(2).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Cleanup was skipped: nothing eligible was removed, only the new
    // version's manifest was added.
    assert_eq!(
        count_manifests().await,
        3,
        "cleanup ran even though the table was already claimed in CLEANUP_IN_FLIGHT"
    );

    // Release the claim, as the real background task would on completion.
    CLEANUP_IN_FLIGHT.lock().unwrap().remove(&table_uri);

    MockClock::set_system_time(TimeDelta::try_seconds(3).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // No longer claimed: cleanup runs normally again and removes at least
    // one now-eligible old version.
    assert!(
        count_manifests().await < 4,
        "cleanup did not resume once the table's claim was released"
    );
}

#[tokio::test]
async fn auto_cleanup_sits_out_a_cooldown_after_missing_its_budget() {
    // Without a cooldown, a table whose store is persistently slower than
    // `AUTO_CLEANUP_INLINE_BUDGET` would pay that full budget again on every
    // single eligible commit -- the hang the budget exists to avoid, turned
    // into a permanent tax instead of an occasional one. `CLEANUP_TIMED_OUT_AT`
    // records the last timeout per table so later commits skip even trying
    // until the cooldown passes.
    //
    // This drives that logic directly, as the in-flight test above does for
    // `CLEANUP_IN_FLIGHT`: seed `CLEANUP_TIMED_OUT_AT` as a stand-in for a
    // real timeout, instead of needing a real slow store and a real timeout
    // to land first.
    let uri = format!("shared-memory://{}/my_db", Uuid::new_v4());
    let store_params = StorageParams::default();
    let registry = Arc::new(StorageRegistry::default());
    let count_manifests = async || {
        let (os, path) = Storage::from_uri_and_params(registry.clone(), &uri, &store_params)
            .await
            .unwrap();
        os.list(Some(&path))
            .try_filter(|meta| future::ready(meta.location.extension() == Some("manifest")))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len()
    };

    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let dataset = Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Create,
            auto_cleanup: Some(AutoCleanupParams {
                interval: 1,
                older_than: TimeDelta::zero(),
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let table_uri = dataset.uri().to_string();
    MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(count_manifests().await, 2);

    // Simulate a timeout that just happened: well within the cooldown.
    CLEANUP_TIMED_OUT_AT
        .lock()
        .unwrap()
        .insert(table_uri.clone(), std::time::Instant::now());

    MockClock::set_system_time(TimeDelta::try_seconds(2).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        count_manifests().await,
        3,
        "cleanup ran even though the table is within its post-timeout cooldown"
    );

    // Simulate the cooldown having already elapsed.
    CLEANUP_TIMED_OUT_AT.lock().unwrap().insert(
        table_uri.clone(),
        std::time::Instant::now() - AUTO_CLEANUP_TIMEOUT_COOLDOWN - Duration::from_millis(1),
    );

    MockClock::set_system_time(TimeDelta::try_seconds(3).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(
        count_manifests().await < 4,
        "cleanup did not resume once the cooldown had elapsed"
    );
    assert!(
        !CLEANUP_TIMED_OUT_AT
            .lock()
            .unwrap()
            .contains_key(&table_uri),
        "a listing pass that finished within budget should clear the cooldown entry"
    );
}

#[tokio::test]
async fn cancelled_auto_cleanup_does_not_delete_a_file_a_later_restore_republishes() {
    // A commit's cleanup can decide a file is an orphan and then, before it
    // gets around to deleting it, a later commit -- e.g. a `restore` -- can
    // republish a reference to that same file. If cleanup kept running in
    // the background past the commit that triggered it (as an earlier
    // version of this fix did), that stale decision could still delete the
    // file out from under the restore, even though the restore itself had
    // already returned successfully and no client call overlapped another.
    // Cancelling cleanup instead of backgrounding it closes this: cleanup
    // never deletes anything once the commit that triggered it has returned.
    let list_latency = Duration::from_millis(300);
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(ThrottledStoreWrapper {
            config: DelayConfig {
                wait_list_per_call: list_latency,
                ..Default::default()
            },
        })],
        ..Default::default()
    };
    let uri = format!("shared-memory://{}/my_db", Uuid::new_v4());

    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let v1 = Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            store_params: Some(store_params.clone()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Create,
            auto_cleanup: Some(AutoCleanupParams {
                interval: 1,
                older_than: TimeDelta::zero(),
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let original_data = v1
        .data_dir()
        .join(v1.manifest.fragments[0].files[0].path.as_str());

    MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());
    Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            store_params: Some(store_params.clone()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Version 3's own cleanup trigger is slow enough, via the injected list
    // latency, to exceed the inline budget and get cancelled.
    MockClock::set_system_time(TimeDelta::try_seconds(30).unwrap().to_std().unwrap());
    let dataset = Dataset::write(
        some_batch(),
        &uri,
        Some(WriteParams {
            store_params: Some(store_params.clone()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.version().version, 3);

    // No client operations overlap: the append above has already returned.
    // Version 3's own cleanup either finished (including any deletion)
    // before that append returned, or was cancelled and deleted nothing --
    // either way, version 1 and its file are still there for `restore` to
    // republish a reference to.
    let mut restored = dataset.checkout_version(1).await.expect(
        "version 1 should still be checkoutable: cleanup only ever runs to completion \
                 or is cancelled before deleting anything, never partway through a delete",
    );
    restored.restore().await.unwrap();
    assert_eq!(restored.version().version, 4);

    // Give a backgrounded sweep, if cleanup still ran one, plenty of time to
    // finish before checking that the restored version is intact.
    tokio::time::sleep(list_latency * 4).await;

    assert!(
        restored
            .table_state
            .storage
            .exists(&original_data)
            .await
            .unwrap(),
        "a successful restore lost its data to a cleanup sweep that outlived the commit \
         that triggered it"
    );
    let result = restored.scan().try_into_batch().await;
    assert!(
        result.is_ok(),
        "a successful restore lost its data to a cleanup sweep that outlived the commit \
         that triggered it: {result:?}"
    );
}
