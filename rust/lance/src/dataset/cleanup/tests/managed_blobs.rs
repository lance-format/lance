// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for managed blobs.

use super::*;

fn blob_v2_batch(blob_len: usize) -> Box<dyn RecordBatchReader + Send> {
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(vec![0u8; blob_len]).unwrap();

    let schema = Arc::new(crate::dataset::blob::test_util::unmanaged_blob_schema(
        vec![
            Field::new("id", DataType::Int32, false),
            blob_field("blob", true),
        ],
    ));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1])), blobs.finish().unwrap()],
    )
    .unwrap();

    Box::new(RecordBatchIterator::new(
        vec![Ok(batch)].into_iter(),
        schema,
    ))
}

#[rstest]
#[case::unprotected(None)]
#[case::tag(Some("tag"))]
#[case::branch(Some("branch"))]
#[case::detached(Some("detached"))]
#[tokio::test]
async fn managed_cleanup_preserves_protected_rows(
    #[case] protection: Option<&str>,
    #[values(1, 2)] max_rows_per_file: usize,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            max_rows_per_file,
            store_params: Some(fixture.os_params()),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.update_config([("before", "delete")]).await.unwrap();
    let protected_version = dataset.version_id();
    let protected = match protection {
        Some("tag") => {
            dataset
                .tags()
                .create("keep", protected_version)
                .await
                .unwrap();
            Some(dataset.clone())
        }
        Some("branch") => Some(
            fixture
                .create_branch_and_load(&mut dataset, "keep", protected_version)
                .await
                .unwrap(),
        ),
        Some("detached") => {
            let version = commit_detached_delete(&Arc::new(dataset.clone()), "id = 1").await;
            Some(dataset.checkout_version(version).await.unwrap())
        }
        _ => None,
    };
    dataset.delete("id = 0").await.unwrap();
    dataset.update_config([("after", "delete")]).await.unwrap();
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            error_if_tagged_old_versions: false,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert_eq!(
        fixture.count_blob_files().await.unwrap(),
        if protected.is_some() { 2 } else { 1 }
    );
    let values = Arc::new(dataset)
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();
    assert_eq!(
        values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"second"
    );
    if let Some(protected) = protected {
        let values = Arc::new(protected)
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"first"
        );
    }
}

#[rstest]
#[tokio::test]
async fn managed_cleanup_distinguishes_column_projections(#[values(false, true)] keep_old: bool) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            batch.schema().field(0).clone(),
            batch.schema().field(1).clone(),
            batch.schema().field(1).clone().with_name("other"),
        ],
        batch.schema().metadata().clone(),
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            batch.column(0).clone(),
            batch.column(1).clone(),
            batch.column(1).clone(),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.update_config([("before", "drop")]).await.unwrap();
    let old = dataset.clone();
    if keep_old {
        dataset
            .tags()
            .create("keep", dataset.version_id())
            .await
            .unwrap();
    }
    dataset.drop_columns(&["other"]).await.unwrap();
    dataset.update_config([("after", "drop")]).await.unwrap();
    assert_eq!(fixture.count_blob_files().await.unwrap(), 4);
    if keep_old {
        // Both views are retained and share the physical file. Scanning the
        // narrower view first must not hide the old view's second column.
        let task = CleanupTask::new(
            &dataset.cleanup(CleanupPolicy::default()),
            CleanupAction::Execute,
        )
        .unwrap();
        let inspection = Mutex::new(CleanupInspection::default());
        task.inspect_managed_blobs(&dataset, true, &inspection)
            .await
            .unwrap();
        task.inspect_managed_blobs(&old, true, &inspection)
            .await
            .unwrap();
        assert_eq!(
            inspection
                .lock()
                .unwrap()
                .referenced_files
                .managed_blob_paths
                .len(),
            4
        );
    }
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            error_if_tagged_old_versions: false,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert_eq!(
        fixture.count_blob_files().await.unwrap(),
        if keep_old { 4 } else { 2 }
    );
    let values = Arc::new(dataset)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    for (value, expected) in values
        .iter()
        .zip([b"first".as_slice(), b"second".as_slice()])
    {
        assert_eq!(
            value.as_ref().unwrap().read().await.unwrap().as_ref(),
            expected
        );
    }
}

#[tokio::test(start_paused = true)]
async fn managed_cleanup_scan_budget_and_cancellation() {
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let mut old = dataset.clone();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    // Pause real descriptor reads so polling exposes exactly which scans own
    // permits, without timing assumptions or a production-only test hook.
    dataset.table_state.object_store = Arc::new(ObjectStore::new(
        Arc::new(ThrottledStore::new(
            dataset.table_state.object_store.inner.clone(),
            ThrottleConfig {
                wait_get_per_call: Duration::from_secs(3600),
                ..Default::default()
            },
        )),
        url::Url::parse("memory://").unwrap(),
        None,
        None,
        false,
        true,
        2,
        0,
        None,
    ));
    old.table_state.object_store = dataset.table_state.object_store.clone();
    let operation = dataset.cleanup(CleanupPolicy::default());
    let task = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    let independent = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert!(!Arc::ptr_eq(
        &task.managed_scan_permits,
        &independent.managed_scan_permits
    ));
    let inspection = Mutex::new(CleanupInspection::default());
    let mut first = Box::pin(task.inspect_managed_blobs(&old, true, &inspection));
    assert!(futures::poll!(&mut first).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    let mut duplicate = Box::pin(task.inspect_managed_blobs(&old, true, &inspection));
    assert!(futures::poll!(&mut duplicate).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    let separate_inspection = Mutex::new(CleanupInspection::default());
    let mut separate =
        Box::pin(independent.inspect_managed_blobs(&old, true, &separate_inspection));
    assert!(futures::poll!(&mut separate).is_pending());
    assert_eq!(independent.managed_scan_permits.available_permits(), 1);
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    drop(separate);
    assert_eq!(independent.managed_scan_permits.available_permits(), 2);

    // Cancelling the initializer releases its permit and lets a duplicate retry.
    drop(first);
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert!(futures::poll!(&mut duplicate).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    let mut latest = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
    assert!(futures::poll!(&mut latest).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 0);
    assert_eq!(inspection.lock().unwrap().managed_scans.len(), 3);
    drop(latest);
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    drop(duplicate);
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert!(
        inspection
            .lock()
            .unwrap()
            .managed_scans
            .values()
            .all(|cell| cell.get().is_none())
    );

    // One manifest can use the full budget; its third fragment waits.
    let mut latest = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
    assert!(futures::poll!(&mut latest).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 0);
    assert!(latest.await.unwrap());
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert_eq!(
        inspection
            .lock()
            .unwrap()
            .referenced_files
            .managed_blob_paths
            .len(),
        4
    );
}

#[rstest]
#[case::execute(CleanupAction::Execute)]
#[case::explain(CleanupAction::Explain { max_candidate_files: 100 })]
#[tokio::test]
async fn managed_cleanup_cascade_shares_scan_budget(#[case] action: CleanupAction) {
    let batch = managed_blob_batch();
    // Use the existing filesystem fixture so branch base-path resolution
    // can reopen the parent's objects through a separate object store.
    let fixture = MockDatasetFixture::try_new().unwrap();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            max_rows_per_file: 1,
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for name in ["first", "second"] {
        let mut child = fixture
            .create_branch_and_load(&mut parent, name, (None, None))
            .await
            .unwrap();
        child
            .update_config([
                ("lance.auto_cleanup.interval", "1"),
                ("lance.auto_cleanup.retain_versions", "1"),
            ])
            .await
            .unwrap();
        child
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 1,
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // Different source versions put the children in concurrent lineages.
        parent
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 1,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }
    let reads = Arc::new(AtomicUsize::new(0));
    let count = reads.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_descriptors",
        Arc::new(move |op, path| {
            if op.starts_with("get") && path.extension() == Some("lance") {
                count.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }),
    );
    let operation = parent.cleanup(CleanupPolicy {
        before_version: Some(parent.version_id()),
        clean_referenced_branches: true,
        ..Default::default()
    });
    let task = CleanupTask::new(&operation, action).unwrap();
    let branches = task.find_referenced_branches().await.unwrap();
    assert_eq!(branches.len(), 2);
    assert_ne!(branches[0].1, branches[1].1);
    assert_eq!(
        task.expiring_branch_sources(&branches, &legacy_expiry(&task))
            .await
            .unwrap()
            .len(),
        2
    );
    // A closed parent budget must stop the actual cascade before any child
    // can read descriptors. This avoids timing or scheduler assumptions.
    task.managed_scan_permits.close();
    let error = task.run().await.unwrap_err();
    assert!(matches!(error, Error::Internal { .. }));
    assert_contains!(error.to_string(), "cleanup managed scan semaphore closed");
    assert_eq!(reads.load(Ordering::SeqCst), 0);

    let task = CleanupTask::new(&operation, action).unwrap();
    let permits = task.managed_scan_permits.clone();
    task.run().await.unwrap();
    assert!(reads.load(Ordering::SeqCst) > 0);
    assert_eq!(
        permits.available_permits(),
        parent.table_state.object_store.io_parallelism()
    );
    assert_eq!(parent.count_rows(None).await.unwrap(), 6);
    for name in ["first", "second"] {
        let child = parent.checkout_version((name, None)).await.unwrap();
        let values = Arc::new(child)
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"first"
        );
    }
}

#[tokio::test]
async fn managed_cleanup_deduplicates_reads_and_retries_failures() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.update_config([("version", "2")]).await.unwrap();
    let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let read_count = reads.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_descriptors",
        Arc::new(move |op, path| {
            if op.starts_with("get") && path.extension() == Some("lance") {
                read_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(())
        }),
    );
    let mut task = CleanupTask::new(
        &dataset.cleanup(CleanupPolicy::default()),
        CleanupAction::Execute,
    )
    .unwrap();
    task.managed_scan_permits = Arc::new(Semaphore::new(1));
    // Warm the session's file metadata cache, then measure one descriptor scan.
    for _ in 0..2 {
        reads.store(0, std::sync::atomic::Ordering::SeqCst);
        task.inspect_managed_blobs(&dataset, false, &Mutex::new(CleanupInspection::default()))
            .await
            .unwrap();
    }
    let single_scan_reads = reads.load(std::sync::atomic::Ordering::SeqCst);
    assert!(single_scan_reads > 0);
    for order in [[false, true], [true, false]] {
        let inspection = Mutex::new(CleanupInspection::default());
        for retained in order {
            let before = reads.load(std::sync::atomic::Ordering::SeqCst);
            let scans = (0..8).map(|_| task.inspect_managed_blobs(&dataset, retained, &inspection));
            for result in futures::future::join_all(scans).await {
                assert!(result.unwrap());
            }
            let after = reads.load(std::sync::atomic::Ordering::SeqCst);
            assert_eq!(after - before, single_scan_reads);
            task.inspect_managed_blobs(&dataset, retained, &inspection)
                .await
                .unwrap();
            assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), after);
        }
        assert_eq!(inspection.lock().unwrap().managed_scans.len(), 2);
        assert_eq!(
            inspection
                .lock()
                .unwrap()
                .referenced_files
                .managed_blob_paths
                .len(),
            2
        );

        assert!(
            inspection
                .lock()
                .unwrap()
                .verified_files
                .managed_blob_paths
                .is_empty()
        );
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
    }

    let file = dataset
        .data_dir()
        .join(dataset.manifest.fragments[0].files[0].path.as_str());
    let saved = dataset
        .table_state
        .object_store
        .read_object(&file)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    dataset
        .table_state
        .object_store
        .inner
        .delete(&file)
        .await
        .unwrap();
    let before = fixture.count_files().await.unwrap();
    let result = dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            ..Default::default()
        })
        .execute()
        .await;
    assert!(result.unwrap_err().is_not_found());
    assert_eq!(fixture.count_files().await.unwrap(), before);
    assert_eq!(fixture.count_blob_files().await.unwrap(), 2);

    let inspection = Mutex::new(CleanupInspection::default());
    let error = task
        .inspect_managed_blobs(&dataset, true, &inspection)
        .await
        .unwrap_err();
    assert!(error.is_not_found());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    // A missing expired descriptor must not publish successful completion.
    assert!(
        !task
            .inspect_managed_blobs(&dataset, false, &inspection)
            .await
            .unwrap()
    );
    assert!(
        inspection
            .lock()
            .unwrap()
            .managed_scans
            .values()
            .all(|cell| cell.get().is_none())
    );
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    dataset
        .table_state
        .object_store
        .put_payload(&file, saved.into())
        .await
        .unwrap();
    assert!(
        task.inspect_managed_blobs(&dataset, false, &inspection)
            .await
            .unwrap()
    );
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert_eq!(fixture.count_blob_files().await.unwrap(), 2);
}

#[rstest]
#[case::packed(100 * 1024)]
#[case::dedicated(5 * 1024 * 1024)]
#[tokio::test]
async fn cleanup_blob_v2_sidecar_files(#[case] blob_len: usize) {
    let tmpdir = TempStrDir::default();
    let params = WriteParams {
        data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(
        blob_v2_batch(blob_len),
        tmpdir.as_str(),
        Some(params.clone()),
    )
    .await
    .unwrap();
    let mut dataset = Dataset::write(
        blob_v2_batch(blob_len),
        tmpdir.as_str(),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..params
        }),
    )
    .await
    .unwrap();

    let data_dir = std::path::Path::new(tmpdir.as_str()).join("data");
    let stale_dirs = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    assert_eq!(stale_dirs.len(), 2);

    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.manifest.fragments.len(), 1);

    let removed = cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(removed.data_files_removed, 4);
    for stale_dir in stale_dirs {
        assert!(!stale_dir.exists(), "{} remains", stale_dir.display());
    }
    let retained_dirs = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    assert_eq!(retained_dirs.len(), 1);
    assert!(
        std::fs::read_dir(&retained_dirs[0])
            .unwrap()
            .next()
            .is_some()
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn cleanup_recent_blob_v2_sidecar_files_when_verified() {
    let fixture = MockDatasetFixture::try_new().unwrap();

    Dataset::write(
        blob_v2_batch(100 * 1024),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Create,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let data_dir = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
    let sidecar_dir = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_dir())
        .unwrap();

    Dataset::write(
        blob_v2_batch(1024),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Old version is verified (referenced by an old manifest) even though the files are
    // recent; cleanup should remove them without waiting 7 days.
    fixture
        .run_cleanup(utc_now() + TimeDelta::seconds(1))
        .await
        .unwrap();

    assert_eq!(fixture.count_blob_files().await.unwrap(), 0);
    assert!(!sidecar_dir.exists());
}

#[rstest]
#[case::default_policy(false, 0, true)]
#[case::delete_unverified(true, 0, false)]
#[case::old_empty_directory(false, 10, false)]
#[tokio::test]
async fn cleanup_applies_sidecar_directory_retention_policy(
    #[case] delete_unverified: bool,
    #[case] days_elapsed: i64,
    #[case] should_preserve: bool,
) {
    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    let data_dir = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
    let retained_dir = data_dir.join(
        dataset.manifest.fragments[0].files[0]
            .path
            .strip_suffix(".lance")
            .unwrap(),
    );
    let in_progress_dir = data_dir.join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&retained_dir).unwrap();
    std::fs::create_dir_all(&in_progress_dir).unwrap();
    MockClock::set_system_time(
        real_now + TimeDelta::try_days(days_elapsed).unwrap().to_std().unwrap(),
    );

    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now())
        .delete_unverified(delete_unverified)
        .build();
    dataset.cleanup(policy.clone()).explain().await.unwrap();
    assert!(retained_dir.exists());
    assert!(in_progress_dir.exists());

    let removed = cleanup_old_versions(&dataset, policy).await.unwrap();
    assert_eq!(removed.data_files_removed, 0);
    assert!(data_dir.exists());
    assert!(retained_dir.exists());
    assert_eq!(in_progress_dir.exists(), should_preserve);
}
