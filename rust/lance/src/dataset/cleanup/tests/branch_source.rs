// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::refs::branch_contents_path;

#[rstest]
#[case::deletion_files(false)]
#[case::column_files(true)]
#[tokio::test]
async fn cleanup_keeps_branch_source_readable(
    #[case] drop_column: bool,
    #[values(false, true)] delete_unverified: bool,
    #[values(false, true)] by_version: bool,
) {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let data = lance_datagen::gen_batch()
        .col(
            "id",
            lance_datagen::array::step::<arrow_array::types::Int32Type>(),
        )
        .into_reader_rows(3.into(), 2.into());
    let mut dataset = Dataset::write(
        data,
        &fixture.dataset_path,
        Some(WriteParams {
            max_rows_per_file: 3,
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    if drop_column {
        dataset
            .add_columns(
                crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                    "added".into(),
                    "id * 2".into(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
    } else {
        dataset.delete("id = 0").await.unwrap();
    }
    let source_version = dataset.version_id();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let mut branch = fixture
        .create_branch_and_load(&mut dataset, "child", (None, None))
        .await
        .unwrap();
    if drop_column {
        branch.drop_columns(&["added"]).await.unwrap();
        dataset.drop_columns(&["added"]).await.unwrap();
    } else {
        branch.delete("id = 1").await.unwrap();
        dataset.delete("id = 2").await.unwrap();
    }
    MockClock::advance_system_time(Duration::from_secs(1));
    let policy = |version| CleanupPolicy {
        before_timestamp: (!by_version).then(utc_now),
        before_version: by_version.then_some(version),
        delete_unverified,
        ..Default::default()
    };
    branch
        .cleanup(policy(branch.version_id()))
        .execute()
        .await
        .unwrap();
    assert_eq!(branch.versions().await.unwrap().len(), 1);

    let operation = dataset.cleanup(policy(dataset.version_id()));
    let explanation = operation.explain().await.unwrap();
    let removed = operation.execute().await.unwrap();
    assert_eq!(explanation.stats, removed);
    assert_eq!(
        dataset
            .versions()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![source_version, dataset.version_id()]
    );
    let mut source = fixture
        .load()
        .await
        .unwrap()
        .checkout_version(source_version)
        .await
        .unwrap();
    assert_eq!(source.scan().try_into_batch().await.unwrap(), expected);
    source.restore().await.unwrap();
    let restored = fixture.load().await.unwrap();
    assert_eq!(restored.scan().try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn cleanup_keeps_files_read_by_legacy_branches() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let write_params = |mode| {
        Some(WriteParams {
            mode,
            store_params: Some(fixture.os_params()),
            ..Default::default()
        })
    };
    // main:v1 -> legacy:v2 -> legacy/child. Overwriting main and legacy leaves the
    // first data file of each read only by legacy/child.
    fixture.create_some_data().await.unwrap();
    let mut main = fixture.load().await.unwrap();
    let mut legacy = fixture
        .create_branch_and_load(&mut main, "legacy", 1)
        .await
        .unwrap();
    legacy
        .append(some_batch(), write_params(WriteMode::Append))
        .await
        .unwrap();
    let child = fixture
        .create_branch_and_load(&mut legacy, "legacy/child", ("legacy", 2))
        .await
        .unwrap();
    let expected = child.scan().try_into_batch().await.unwrap();
    Dataset::write(
        some_batch(),
        Arc::new(legacy),
        write_params(WriteMode::Overwrite),
    )
    .await
    .unwrap();
    fixture.overwrite_some_data().await.unwrap();
    // Lance 2.x and earlier write branch files with neither `identifier` nor `metadata`.
    for name in ["legacy", "legacy/child"] {
        let path = branch_contents_path(&main.table_state.base, name);
        let mut contents: serde_json::Value = serde_json::from_slice(
            &main
                .table_state
                .object_store
                .read_one_all(&path)
                .await
                .unwrap(),
        )
        .unwrap();
        let contents_map = contents.as_object_mut().unwrap();
        contents_map.remove("identifier");
        contents_map.remove("metadata");
        main.table_state
            .object_store
            .put(&path, &serde_json::to_vec(&contents).unwrap())
            .await
            .unwrap();
    }
    // Open after rewriting the refs so the handle captures the legacy identifier.
    let legacy = main.checkout_version(("legacy", None)).await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    let before = utc_now() - TimeDelta::try_days(8).unwrap();
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(before)
        .build();
    // legacy:v2 is kept for legacy/child and v3 is current, so only v1 goes.
    let removed = cleanup_old_versions(&legacy, policy).await.unwrap();
    assert_eq!(removed.old_versions, 1);
    assert_eq!(removed.data_files_removed, 0);
    // main:v1 is kept for legacy and legacy/child.
    let removed = fixture.run_cleanup(before).await.unwrap();
    assert_eq!(removed.old_versions, 0);
    assert_eq!(removed.data_files_removed, 0);

    let mut main = fixture.load().await.unwrap();
    let child = main.checkout_version(("legacy/child", None)).await.unwrap();
    assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
    let error = main.delete_branch("legacy").await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert_contains!(error.to_string(), "legacy/child");
}

#[rstest]
#[case::read_error(Some(0))]
#[case::missing_source(None)]
#[tokio::test]
async fn cleanup_preserves_child_after_source_manifest_failure(
    #[case] fail_request: Option<usize>,
) {
    MockClock::set_system_time(std::time::Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut parent = fixture.open().await.unwrap();
    let source_manifest = parent.table_state.manifest_location.path.clone();
    let child = fixture
        .create_branch_and_load(&mut parent, "child", (None, None))
        .await
        .unwrap();
    let expected = child.scan().try_into_batch().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    let source_reads = Arc::new(AtomicUsize::new(0));
    if let Some(fail_request) = fail_request {
        let source_reads = source_reads.clone();
        fixture.mock_store.policy.lock().unwrap().set_before_policy(
            "fail_branch_source",
            Arc::new(move |operation, path| {
                // The parent sweep reads the expired source manifest once, with
                // the size taken from the listing.
                if operation == "get_opts"
                    && path == &source_manifest
                    && source_reads.fetch_add(1, Ordering::SeqCst) == fail_request
                {
                    return Err(Error::internal("transient branch source read"));
                }
                Ok(())
            }),
        );
    } else {
        parent
            .table_state
            .object_store
            .inner
            .delete(&source_manifest)
            .await
            .unwrap();
    }
    let before = fixture.count_files().await.unwrap();
    let policy = CleanupPolicy {
        before_version: Some(2),
        error_if_tagged_old_versions: false,
        ..Default::default()
    };
    let result = fixture.run_cleanup_with_policy(policy.clone()).await;
    if let Some(fail_request) = fail_request {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert_contains!(error.to_string(), "transient branch source read");
        assert_eq!(source_reads.load(Ordering::SeqCst), fail_request + 1);
        let after = fixture.count_files().await.unwrap();
        assert_eq!(after.num_data_files, before.num_data_files);
        assert_eq!(after.num_manifest_files, before.num_manifest_files);
        fixture
            .mock_store
            .policy
            .lock()
            .unwrap()
            .clear_before_policy("fail_branch_source");
        let retried = fixture.run_cleanup_with_policy(policy).await.unwrap();
        assert_eq!(retried.data_files_removed, 0);
    } else {
        assert_eq!(result.unwrap().data_files_removed, 0);
    }
    assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn version_only_cleanup_does_not_read_branch_source_manifests() {
    MockClock::set_system_time(std::time::Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut parent = fixture.open().await.unwrap();
    let source_manifest = parent.table_state.manifest_location.path.clone();
    fixture
        .create_branch_and_load(&mut parent, "child", (None, None))
        .await
        .unwrap();
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    let dataset = fixture.open().await.unwrap();
    let by_version = CleanupPolicy {
        before_version: Some(2),
        error_if_tagged_old_versions: false,
        ..Default::default()
    };
    let by_version_task =
        CleanupTask::new(&dataset.cleanup(by_version), CleanupAction::Execute).unwrap();
    let timed = CleanupPolicy {
        before_timestamp: Some(utc_now()),
        ..Default::default()
    };
    let timed_task = CleanupTask::new(&dataset.cleanup(timed), CleanupAction::Execute).unwrap();
    let referenced_branches = by_version_task.find_referenced_branches().await.unwrap();

    // Any read of the branch's source manifest now fails.
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_branch_source",
        Arc::new(move |operation, path| {
            if operation == "get_opts" && path == &source_manifest {
                return Err(Error::internal("branch source manifest read"));
            }
            Ok(())
        }),
    );

    // A version-only policy decides expiry from the version number alone, so
    // the source manifest is not read here.
    let expiring_sources = by_version_task
        .expiring_branch_sources(&referenced_branches, &legacy_expiry(&by_version_task), None)
        .await
        .unwrap();
    assert_eq!(expiring_sources, HashSet::from([1]));

    // A commit-time policy needs the manifest's timestamp, so it still reads.
    let error = timed_task
        .expiring_branch_sources(&referenced_branches, &legacy_expiry(&timed_task), None)
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "branch source manifest read");
}

#[tokio::test]
async fn cascading_version_only_cleanup_still_reads_branch_source() {
    MockClock::set_system_time(std::time::Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut parent = fixture.open().await.unwrap();
    let source_manifest = parent.table_state.manifest_location.path.clone();
    fixture
        .create_branch_and_load(&mut parent, "child", (None, None))
        .await
        .unwrap();
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    let dataset = fixture.open().await.unwrap();
    let cascade = CleanupPolicy {
        before_version: Some(2),
        clean_referenced_branches: true,
        error_if_tagged_old_versions: false,
        ..Default::default()
    };
    let task = CleanupTask::new(&dataset.cleanup(cascade), CleanupAction::Execute).unwrap();
    let referenced_branches = task.find_referenced_branches().await.unwrap();

    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_branch_source",
        Arc::new(move |operation, path| {
            if operation == "get_opts" && path == &source_manifest {
                return Err(Error::internal("branch source manifest read"));
            }
            Ok(())
        }),
    );

    // A cascade deletes descendant history before the main sweep reads this
    // manifest, so a version-only policy keeps the read and the error aborts
    // cleanup before anything is removed.
    let error = task
        .expiring_branch_sources(&referenced_branches, &legacy_expiry(&task), None)
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "branch source manifest read");
}
