// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::expire::{
    ExpireVersionsPolicyBuilder, expire_versions, explain_expire_versions,
};

#[rstest]
#[case::uuid(true, false, true)]
#[case::transaction_file(false, false, true)]
#[case::inline_only(false, true, true)]
#[case::inline_only_v1(false, true, false)]
#[tokio::test]
async fn retention_rejects_replaced_table(
    #[case] enable_table_uuid: bool,
    #[case] disable_transaction_file: bool,
    #[case] enable_v2_manifest_paths: bool,
    #[values(false, true)] same_version: bool,
) -> Result<()> {
    MockClock::set_system_time(Duration::from_secs(3600));
    let uri = TempStrDir::default();
    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 1.into())
    };
    let params = || WriteParams {
        enable_table_uuid,
        disable_transaction_file,
        enable_v2_manifest_paths,
        max_rows_per_file: 1,
        ..Default::default()
    };
    let write = || Dataset::write(data(), uri.as_str(), Some(params()));
    let mut stale = write().await?;
    stale.append(data(), Some(params())).await?;
    if !same_version {
        stale.append(data(), Some(params())).await?;
    }
    let stale = if enable_v2_manifest_paths {
        Dataset::open(uri.as_str()).await?
    } else {
        stale.checkout_version(stale.version_id()).await?
    };
    let op = stale.cleanup(expire_below(stale.version_id(), false));
    let ready = super::distributed::prepare(&op, None).await?;
    stale
        .table_state
        .storage
        .remove_dir_all(stale.table_state.base.clone())
        .await?;
    let mut current = write().await?;
    current.append(data(), Some(params())).await?;
    let rows = current.scan().try_into_batch().await?;

    assert!(matches!(op.explain().await, Err(Error::Cleanup { .. })));
    let err = op.execute().await.unwrap_err();
    assert!(matches!(err, Error::Cleanup { .. }), "{err}");
    assert_contains!(err.to_string(), "cleanup snapshot");
    assert!(matches!(
        op.plan_distributed(std::num::NonZeroU32::MIN, None).await,
        Err(Error::Cleanup { .. })
    ));

    assert!(matches!(
        ready
            .execute(&stale, Arc::new(super::distributed::Fence))
            .await,
        Err(Error::Cleanup { .. })
    ));

    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(3)
        .build();
    assert!(matches!(
        explain_expire_versions(&stale, &policy).await,
        Err(Error::Cleanup { .. })
    ));
    let err = expire_versions(&stale, policy).await.unwrap_err();
    assert!(matches!(err, Error::Cleanup { .. }), "{err}");
    assert_contains!(err.to_string(), "cleanup snapshot");
    let reopened = Dataset::open(uri.as_str()).await?;
    assert_eq!(reopened.count_versions().await?, 2);
    assert_eq!(reopened.scan().try_into_batch().await?, rows);
    Ok(())
}

#[tokio::test]
async fn a_backup_cannot_authorize_retention_on_a_replacement_table() -> Result<()> {
    let f = MockDatasetFixture::try_new()?;
    f.create_some_data().await?;
    f.append_some_data().await?;
    f.append_some_data().await?;
    let stale = f.load().await?;
    let store = &stale.table_state.storage;
    let backup = store.read_one_all(&stale.manifest_location().path).await?;
    store.remove_dir_all(stale.table_state.base.clone()).await?;
    f.create_some_data().await?;
    f.append_some_data().await?;
    let current = f.load().await?;
    let rows = current.scan().try_into_batch().await?;
    store
        .put(
            &stale.versions_dir().join("nested").join("3.manifest"),
            &backup,
        )
        .await?;
    assert_eq!(current.count_versions().await?, 3);
    let deletes = super::base_paths::count_deletes(&f);
    let op = stale.cleanup(expire_below(3, true));
    assert!(matches!(op.execute().await, Err(Error::Cleanup { .. })));
    assert!(matches!(
        op.plan_distributed(std::num::NonZeroU32::MIN, None).await,
        Err(Error::Cleanup { .. })
    ));
    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(3)
        .build();
    assert!(matches!(
        expire_versions(&stale, policy).await,
        Err(Error::Cleanup { .. })
    ));
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert_eq!(f.load().await?.scan().try_into_batch().await?, rows);
    Ok(())
}

#[tokio::test]
async fn retention_accepts_a_lagging_handle_until_its_commit_is_removed() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    fixture.create_some_data().await?;
    fixture.append_some_data().await?;
    let held = fixture.load().await?;
    fixture.append_some_data().await?;
    let op = held.cleanup(expire_below(2, false));
    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(2)
        .build();
    assert_eq!(
        explain_expire_versions(&held, &policy).await?.versions,
        vec![1]
    );
    assert_eq!(op.execute().await?.old_versions, 1);

    let latest = fixture.load().await?;
    latest.cleanup(expire_below(3, false)).execute().await?;
    let deletes = super::base_paths::count_deletes(&fixture);
    assert!(matches!(op.execute().await, Err(Error::Cleanup { .. })));
    assert!(matches!(
        expire_versions(&held, policy).await,
        Err(Error::Cleanup { .. })
    ));
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert_eq!(latest.count_versions().await?, 1);
    Ok(())
}

#[tokio::test]
async fn retention_rejects_recreated_branch() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let mut main = f.load().await?;
    let stale = f.create_branch_and_load(&mut main, "fork", 1u64).await?;
    main.delete_branch("fork").await?;
    let current = f.create_branch_and_load(&mut main, "fork", 1u64).await?;
    assert_eq!(stale.version_id(), current.version_id());
    let deletes = super::base_paths::count_deletes(&f);
    let op = stale.cleanup(expire_below(2, true));
    assert!(matches!(op.execute().await, Err(Error::RefNotFound { .. })));
    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(2)
        .build();
    assert!(matches!(
        expire_versions(&stale, policy).await,
        Err(Error::RefNotFound { .. })
    ));
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    main.delete_branch("fork").await?;
    Ok(())
}

#[tokio::test]
async fn cleanup_retains_branch_protection_after_failed_delete() -> Result<()> {
    let mut f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let mut main = f.load().await?;
    let mut branch = f.create_branch_and_load(&mut main, "fork", 1u64).await?;
    branch.append(some_batch(), None).await?;
    f.block_delete_manifest();

    let stats = branch
        .cleanup(expire_below(branch.version_id(), true))
        .execute()
        .await?;
    assert_eq!(stats.failed_deletes, 1);
    assert_eq!(stats.old_versions, 0);
    let delete_result = main.delete_branch("fork").await;
    assert!(
        matches!(delete_result, Err(Error::RefConflict { .. })),
        "branch deletion after an uncertain cleanup returned {delete_result:?}"
    );
    Ok(())
}

#[rstest]
#[case::explicit_versions(true)]
#[case::before_timestamp(false)]
#[tokio::test]
async fn cleanup_protects_branch_from_recreation_during_delete(
    #[case] explicit_versions: bool,
) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let mut main = f.load().await?;
    let rows_per_batch = main.count_rows(None).await?;
    let mut branch = f.create_branch_and_load(&mut main, "fork", 1u64).await?;
    for _ in 0..3 {
        branch.append(some_batch(), None).await?;
    }

    let policy = if explicit_versions {
        CleanupPolicy {
            versions: Some(HashSet::from([2, 3])),
            ..Default::default()
        }
    } else {
        CleanupPolicy {
            before_timestamp: Some(utc_now() + TimeDelta::days(1)),
            ..Default::default()
        }
    };
    let branch_base = branch.table_state.base.clone();
    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
    let (resume_tx, resume_rx) = std::sync::mpsc::sync_channel(1);
    let resume_rx = Mutex::new(resume_rx);
    let paused = Arc::new(AtomicBool::new(false));
    let pause_once = paused.clone();
    let pause_store = MockStorage::new();
    pause_store.policy.lock().unwrap().set_before_policy(
        "pause_branch_manifest_delete",
        Arc::new(move |operation, path| {
            if operation == "delete"
                && path.prefix_matches(&branch_base)
                && path.extension() == Some("manifest")
                && !pause_once.swap(true, Ordering::SeqCst)
            {
                started_tx.send(()).unwrap();
                resume_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap();
            }
            Ok(())
        }),
    );
    // Keep the paused cleanup policy independent from the deleting client:
    // ProxyBackend holds its policy mutex for the duration of this callback.
    let mut store = branch.table_state.storage.as_ref().clone();
    store.apply_wrapper(&pause_store);
    let store = Arc::new(store);
    branch.table_state.storage = store.clone();
    branch.refs.rebind(store, branch.commit_handler());

    let cleanup_thread = std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move { branch.cleanup(policy).execute().await })
    });
    started_rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let delete_result = main.delete_branch("fork").await;
    resume_tx.send(()).unwrap();
    let cleanup_result = cleanup_thread.join().unwrap();
    assert!(
        matches!(delete_result, Err(Error::RefConflict { .. })),
        "branch deletion during cleanup returned {delete_result:?}"
    );
    let stats = cleanup_result?;
    assert_eq!(stats.old_versions, if explicit_versions { 2 } else { 3 });

    main.delete_branch("fork").await?;
    let mut recreated = f.create_branch_and_load(&mut main, "fork", 1u64).await?;
    recreated.append(some_batch(), None).await?;
    recreated.append(some_batch(), None).await?;
    assert_eq!(recreated.version_id(), 3);
    assert_eq!(recreated.count_versions().await?, 3);
    assert_eq!(recreated.count_rows(None).await?, 3 * rows_per_batch);
    Ok(())
}

#[tokio::test]
async fn transferred_manifest_cannot_inherit_a_recreated_branch() -> Result<()> {
    use prost::Message;

    MockClock::set_system_time(Duration::from_secs(3600));
    let uri = TempStrDir::default();
    let mut main = Dataset::write(
        some_batch(),
        uri.as_str(),
        Some(WriteParams {
            enable_table_uuid: true,
            ..Default::default()
        }),
    )
    .await?;
    let inline = || {
        Some(WriteParams {
            disable_transaction_file: true,
            ..Default::default()
        })
    };
    let mut old = main.create_branch("dev", 1, None).await?;
    old.append(some_batch(), inline()).await?;
    let saved = lance_table::format::pb::Manifest::from(old.manifest.as_ref()).encode_to_vec();
    main.delete_branch("dev").await?;
    let mut current = main.create_branch("dev", 1, None).await?;
    current.append(some_batch(), inline()).await?;
    assert!(current.manifest.transaction_file.is_none());
    assert_eq!(old.manifest.table_uuid, current.manifest.table_uuid);
    assert_eq!(
        old.manifest.timestamp_nanos,
        current.manifest.timestamp_nanos
    );
    let stale = DatasetBuilder::from_uri(current.uri())
        .with_serialized_manifest(&saved)?
        .load()
        .await?;
    assert_eq!(
        stale.table_state.branch_identifier,
        current.table_state.branch_identifier
    );

    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(2)
        .build();
    assert!(matches!(
        explain_expire_versions(&stale, &policy).await,
        Err(Error::Cleanup { .. })
    ));
    assert!(matches!(
        stale.cleanup(expire_below(2, false)).execute().await,
        Err(Error::Cleanup { .. })
    ));
    assert_eq!(current.count_versions().await?, 2);
    let reopened = Dataset::open(current.uri()).await?;
    assert_eq!(
        reopened
            .cleanup(expire_below(2, false))
            .execute()
            .await?
            .old_versions,
        1
    );
    Ok(())
}

#[rstest]
#[tokio::test]
async fn inline_only_cleanup_requires_a_stored_generation(
    #[values(false, true)] enable_v2_manifest_paths: bool,
) -> Result<()> {
    use prost::Message;

    let uri = TempStrDir::default();
    let params = || WriteParams {
        enable_v2_manifest_paths,
        disable_transaction_file: true,
        enable_table_uuid: false,
        ..Default::default()
    };
    let mut ds = Dataset::write(some_batch(), uri.as_str(), Some(params())).await?;
    ds.append(some_batch(), Some(params())).await?;
    ds.append(some_batch(), Some(params())).await?;
    let mut reopened = ds.checkout_version(2).await?;
    assert!(reopened.manifest_location().e_tag.is_some());
    assert!(reopened.manifest.transaction_file.is_none());
    assert!(reopened.manifest.table_uuid.is_none());
    assert!(reopened.manifest_location().identity.is_none());

    // A small tail forces the builder to recover the rest of the manifest.
    let built = DatasetBuilder::from_uri(uri.as_str())
        .with_version(2)
        .with_block_size(64)
        .load()
        .await?;
    assert_eq!(
        built.manifest_location().e_tag,
        reopened.manifest_location().e_tag
    );
    super::distributed::prepare(&built.cleanup(expire_below(2, false)), None).await?;

    let saved = lance_table::format::pb::Manifest::from(reopened.manifest.as_ref()).encode_to_vec();
    let supplied = DatasetBuilder::from_uri(uri.as_str())
        .with_serialized_manifest(&saved)?
        .load()
        .await?;
    if enable_v2_manifest_paths {
        assert!(supplied.manifest_location().e_tag.is_some());
    }
    assert!(matches!(
        supplied.cleanup(expire_below(2, false)).execute().await,
        Err(Error::Cleanup { .. })
    ));

    let token = reopened.manifest_location().e_tag.clone();
    for etag in [None, Some("W/\"weak\"".to_owned())] {
        reopened.table_state.manifest_location.e_tag = etag;
        let err = reopened
            .cleanup(expire_below(2, false))
            .execute()
            .await
            .unwrap_err();
        assert_contains!(err.to_string(), "stored manifest generation");
    }
    reopened.table_state.manifest_location.e_tag = token;
    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(2)
        .build();
    assert_eq!(
        explain_expire_versions(&reopened, &policy).await?.versions,
        vec![1]
    );
    let removed = reopened.cleanup(expire_below(2, false)).execute().await?;
    assert_eq!(removed.old_versions, 1);
    assert_eq!(reopened.count_versions().await?, 2);
    Ok(())
}

#[tokio::test]
#[allow(deprecated)]
async fn cleanup_policy_alias_feeds_retention_policy_setter() {
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    let alias: crate::dataset::cleanup::retention::CleanupPolicy =
        parse_cleanup_policy(r#"{"rules":[{"type":"remove_all","older_than":"14days"}]}"#).unwrap();
    let operation = dataset
        .cleanup(CleanupPolicy::default())
        .with_retention_policy(alias)
        .unwrap();
    assert_eq!(
        operation.retention_policy.as_deref(),
        Some(RetentionPolicy::default().rules())
    );
}

#[rstest]
#[tokio::test]
async fn cleanup_default_policy_is_remove_all_after_two_weeks(
    #[values(false, true)] delete_unverified: bool,
) {
    let policy = RetentionPolicy::default();
    assert_eq!(
        policy.rules(),
        &[CleanupRule::RemoveAll {
            older_than: Duration::from_secs(14 * 86_400)
        }]
    );
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    for (index, hour) in [0, 24, 360].into_iter().enumerate() {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        if index == 0 {
            fixture.create_some_data().await.unwrap();
        } else {
            fixture.overwrite_some_data().await.unwrap();
        }
    }
    let dataset = fixture.open().await.unwrap();
    let operation = dataset
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(delete_unverified)
                .build(),
        )
        .with_retention_policy(policy)
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 1);
    assert_eq!(operation.execute().await.unwrap().old_versions, 1);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![2, 3]
    );
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
}

#[test]
fn cleanup_policy_preserves_large_duration_precision() {
    let policy = parse_cleanup_policy(
        r#"{"rules":[
        {"type":"keep_one","per_interval":"315360000000s 1us","older_than":"2days"}
    ]}"#,
    )
    .unwrap();
    assert_eq!(
        policy.rules(),
        &[CleanupRule::KeepOne {
            per_interval: Duration::new(315_360_000_000, 1_000),
            older_than: MIN_THINNING_AGE,
        }]
    );
}

// Rule semantics are covered by `expiry::tests`; these cases cover config
// parsing, tag and filter wiring, and the delete_unverified sweep.
#[rstest]
// (auto_config, protected, delete_unverified)
#[case::configured_and_protected(true, true, true)]
#[case::builder(false, false, false)]
#[tokio::test]
async fn cleanup_retention_policy_ladder(
    #[case] auto_config: bool,
    #[case] protected: bool,
    #[case] delete_unverified: bool,
) {
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    for (index, hour) in [
        0, 1, 240, 264, 576, 577, 769, 770, 792, 792, 793, 864, 864, 865, 911, 912, 912, 913, 959,
        960,
    ]
    .into_iter()
    .enumerate()
    {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        let data = lance_datagen::gen_batch()
            .col("value", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(2.into(), 2.into());
        Dataset::write(
            data,
            &fixture.dataset_path,
            Some(WriteParams {
                mode: if index == 0 {
                    WriteMode::Create
                } else {
                    WriteMode::Overwrite
                },
                max_rows_per_file: 2,
                store_params: Some(fixture.os_params()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    let dataset = fixture.open().await.unwrap();
    let expected_data = dataset.scan().try_into_batch().await.unwrap();
    let orphan = dataset.data_dir().join("uncommitted.lance");
    dataset
        .table_state
        .storage
        .put(&orphan, b"uncommitted")
        .await
        .unwrap();
    let mut operation = if auto_config {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.config.extend([
            ("lance.auto_cleanup.policy_interval".into(), "1".into()),
            (
                "lance.auto_cleanup.policy".into(),
                r#"{"rules":[
                {"type":"keep_one","per_interval":"1h","older_than":"2days"},
                {"type":"keep_one","per_interval":"1day","older_than":"7days"},
                {"type":"remove_all","older_than":"30days"}
            ]}"#
                .into(),
            ),
        ]);
        build_cleanup_operation(&dataset, &manifest, false)
            .await
            .unwrap()
            .unwrap()
    } else {
        dataset
            .cleanup(CleanupPolicy::default())
            .with_retention_policy(RetentionPolicy::new(vec![
                CleanupRule::KeepOne {
                    per_interval: Duration::from_secs(3600),
                    older_than: MIN_THINNING_AGE,
                },
                CleanupRule::KeepOne {
                    per_interval: Duration::from_secs(86_400),
                    older_than: Duration::from_secs(7 * 86_400),
                },
                CleanupRule::RemoveAll {
                    older_than: Duration::from_secs(30 * 86_400),
                },
            ]))
            .unwrap()
    };
    operation.policy.delete_unverified = delete_unverified;
    let mut expected = vec![3, 4, 6, 8, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20];
    if protected {
        dataset.tags().create("keep-oldest", 1).await.unwrap();
        operation.policy.error_if_tagged_old_versions = false;
        operation.policy.versions = Some(
            (1..=20)
                .filter(|version| ![2, 5].contains(version))
                .collect(),
        );
        expected.extend([1, 2, 5]);
        expected.sort_unstable();
    }
    let before = fixture.count_files().await.unwrap();
    let explanation = operation.explain().await.unwrap();
    assert_eq!(before, fixture.count_files().await.unwrap());
    let orphan_candidate = explanation
        .candidate_files
        .iter()
        .find(|file| file.path == orphan.as_ref());
    assert_eq!(orphan_candidate.is_some(), delete_unverified);
    if let Some(file) = orphan_candidate {
        assert!(file.unverified);
        assert_eq!(file.kind, CleanupFileKind::Data);
    }
    let stats = operation.execute().await.unwrap();
    assert_eq!(stats, explanation.stats);
    assert_eq!(stats.old_versions, 20 - expected.len() as u64);
    assert_eq!(
        stats.data_files_removed,
        stats.old_versions * 2 + u64::from(delete_unverified)
    );
    assert_eq!(
        dataset.table_state.storage.exists(&orphan).await.unwrap(),
        !delete_unverified
    );
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        expected
    );
    for version in expected {
        let snapshot = dataset.checkout_version(version).await.unwrap();
        assert_eq!(snapshot.get_fragments().len(), 2);
        assert_eq!(
            snapshot.scan().try_into_batch().await.unwrap(),
            expected_data
        );
    }
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
}

#[rstest]
#[case::empty("[]", "must not be empty")]
#[case::duplicate(r#"[{"type":"keep_one","per_interval":"1h","older_than":"2days"},{"type":"keep_one","per_interval":"1day","older_than":"2days"}]"#, "strictly increasing")]
#[case::unsorted(r#"[{"type":"keep_one","per_interval":"1h","older_than":"7days"},{"type":"keep_one","per_interval":"1day","older_than":"2days"}]"#, "strictly increasing")]
#[case::early_remove(r#"[{"type":"remove_all","older_than":"30days"},{"type":"keep_one","per_interval":"1h","older_than":"2days"}]"#, "final retention rule")]
#[case::early_expiration(r#"[{"type":"keep_one","per_interval":"1h","older_than":"2days"},{"type":"remove_all","older_than":"1day"}]"#, "strictly increasing")]
#[case::unknown(r#"[{"type":"keep_all","older_than":"2days"}]"#, "unknown variant")]
#[case::extra_field(
    r#"[{"type":"remove_all","older_than":"30days","per_interval":"1h"}]"#,
    "unknown field"
)]
#[case::missing_field(r#"[{"type":"keep_one","older_than":"2days"}]"#, "missing field")]
#[case::invalid_duration(
    r#"[{"type":"remove_all","older_than":"invalid"}]"#,
    "Invalid cleanup retention policy"
)]
#[case::zero_interval(
    r#"[{"type":"keep_one","per_interval":"0s","older_than":"2days"}]"#,
    "keep_one.per_interval"
)]
#[case::young(
    r#"[{"type":"keep_one","per_interval":"1h","older_than":"1day"}]"#,
    "at least 2 days"
)]
fn cleanup_retention_policy_validation(#[case] value: &str, #[case] message: &str) {
    let error = parse_cleanup_policy(&format!(r#"{{"rules":{value}}}"#)).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), message);
}

#[rstest]
// (period_hours, expected_versions, delete_unverified, auto_config)
#[case::daily(24, vec![4, 7, 8, 9, 10], false, false)]
#[case::twice_daily_configured(12, vec![2, 4, 7, 8, 9, 10], true, true)]
#[tokio::test]
async fn cleanup_keeps_one_per_period(
    #[case] period_hours: u64,
    #[case] expected_versions: Vec<u64>,
    #[case] delete_unverified: bool,
    #[case] auto_config: bool,
) {
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    for (index, hour) in [0, 2, 1, 12, 24, 26, 26, 48, 49, 96]
        .into_iter()
        .enumerate()
    {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        let data = lance_datagen::gen_batch()
            .col("value", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(2.into(), 2.into());
        Dataset::write(
            data,
            &fixture.dataset_path,
            Some(WriteParams {
                mode: if index == 0 {
                    WriteMode::Create
                } else {
                    WriteMode::Overwrite
                },
                max_rows_per_file: 2,
                store_params: Some(fixture.os_params()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    MockClock::set_system_time(Duration::from_secs(96 * 3600));
    let dataset = fixture.open().await.unwrap();
    let expected_data = dataset.scan().try_into_batch().await.unwrap();
    let policy = CleanupPolicyBuilder::default()
        .delete_unverified(delete_unverified)
        .build();
    let operation = if auto_config {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.config.extend([
            ("lance.auto_cleanup.policy_interval".into(), "1".into()),
            (
                "lance.auto_cleanup.keep_one.per_interval".into(),
                format!("{period_hours}h"),
            ),
        ]);
        let mut operation = build_cleanup_operation(&dataset, &manifest, false)
            .await
            .unwrap()
            .unwrap();
        operation.policy.delete_unverified = delete_unverified;
        operation
    } else {
        dataset
            .cleanup(policy)
            .with_keep_one(Duration::from_secs(period_hours * 3600), MIN_THINNING_AGE)
            .unwrap()
    };
    let before = fixture.count_files().await.unwrap();
    let explanation = operation.explain().await.unwrap();
    assert_eq!(before, fixture.count_files().await.unwrap());
    let stats = operation.execute().await.unwrap();
    assert_eq!(stats, explanation.stats);
    assert_eq!(stats.old_versions, 10 - expected_versions.len() as u64);
    assert_eq!(stats.data_files_removed, stats.old_versions * 2);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|v| v.version)
            .collect::<Vec<_>>(),
        expected_versions
    );
    for version in expected_versions {
        let snapshot = dataset.checkout_version(version).await.unwrap();
        assert_eq!(snapshot.get_fragments().len(), 2);
        assert_eq!(
            snapshot.scan().try_into_batch().await.unwrap(),
            expected_data
        );
    }
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
}

#[rstest]
// (hinted_version, expected_versions, auto_config, filtered)
#[case::current_hint_filtered(None, vec![5, 7, 9, 10, 11, 12, 13, 14], false, true)]
#[case::stale_hint_configured(Some(9), vec![5, 7, 8, 9, 10, 11, 12, 13, 14], true, false)]
#[tokio::test]
async fn cleanup_separates_expiration_and_thinning(
    #[case] hinted_version: Option<u64>,
    #[case] mut expected_versions: Vec<u64>,
    #[case] auto_config: bool,
    #[case] filtered: bool,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    for (index, hour) in [0, 1, 24, 25, 72, 96, 97, 168, 169, 192, 193, 216, 217, 240]
        .into_iter()
        .enumerate()
    {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        if index == 0 {
            fixture.create_some_data().await.unwrap();
        } else {
            fixture.overwrite_some_data().await.unwrap();
        }
    }
    let dataset = fixture.open().await.unwrap();
    if let Some(version) = hinted_version {
        write_version_hint(
            &dataset.table_state.storage,
            &dataset.table_state.base,
            version,
        )
        .await;
    }
    let mut operation = if auto_config {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.config.extend([
            ("lance.auto_cleanup.policy_interval".into(), "1".into()),
            ("lance.auto_cleanup.older_than".into(), "7days".into()),
            (
                "lance.auto_cleanup.keep_one.per_interval".into(),
                "1day".into(),
            ),
            (
                "lance.auto_cleanup.keep_one.older_than".into(),
                "2days".into(),
            ),
        ]);
        build_cleanup_operation(&dataset, &manifest, false)
            .await
            .unwrap()
            .unwrap()
    } else {
        dataset
            .cleanup(
                CleanupPolicyBuilder::default()
                    .before_timestamp(utc_now() - TimeDelta::days(7))
                    .build(),
            )
            .with_keep_one(Duration::from_secs(86_400), MIN_THINNING_AGE)
            .unwrap()
    };
    if filtered {
        operation.policy.versions = Some((2..14).filter(|version| *version != 6).collect());
        expected_versions.extend([1, 6]);
        expected_versions.sort_unstable();
    }
    let mut expected_data = HashMap::new();
    for version in &expected_versions {
        expected_data.insert(
            *version,
            dataset
                .checkout_version(*version)
                .await
                .unwrap()
                .scan()
                .try_into_batch()
                .await
                .unwrap(),
        );
    }
    let before = fixture.count_files().await.unwrap();
    let explanation = operation.explain().await.unwrap();
    assert_eq!(before, fixture.count_files().await.unwrap());
    let stats = operation.execute().await.unwrap();
    assert_eq!(stats, explanation.stats);
    assert_eq!(stats.old_versions, 14 - expected_versions.len() as u64);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        expected_versions
    );
    for version in expected_versions {
        assert_eq!(
            dataset
                .checkout_version(version)
                .await
                .unwrap()
                .scan()
                .try_into_batch()
                .await
                .unwrap(),
            expected_data[&version]
        );
    }
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
}

#[tokio::test]
async fn cleanup_thinning_respects_filters_and_tags() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    MockClock::set_system_time(Duration::from_secs(3 * 86_400));
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    dataset.tags().create("keep-first", 1).await.unwrap();
    let policy = CleanupPolicyBuilder::default()
        .versions(vec![1, 2, 3])
        .unwrap()
        .build();
    let operation = dataset
        .cleanup(policy.clone())
        .with_keep_one(Duration::from_secs(1), MIN_THINNING_AGE)
        .unwrap();
    let error = operation.execute().await.unwrap_err();
    assert!(matches!(error, Error::Cleanup { .. }));
    assert_contains!(error.to_string(), "keep-first");
    assert_eq!(dataset.version_refs().await.unwrap().len(), 4);
    let operation = dataset
        .cleanup(CleanupPolicy {
            error_if_tagged_old_versions: false,
            ..policy
        })
        .with_keep_one(Duration::from_secs(1), MIN_THINNING_AGE)
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 1);
    assert_eq!(operation.execute().await.unwrap().old_versions, 1);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|v| v.version)
            .collect::<Vec<_>>(),
        vec![1, 3, 4]
    );
}

#[tokio::test]
async fn cleanup_thinning_rejects_invalid_period() {
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    let error = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::ZERO, MIN_THINNING_AGE)
        .err()
        .unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), "keep_one");
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest
        .config
        .insert("lance.auto_cleanup.policy_interval".into(), "1".into());
    manifest.config.insert(
        "lance.auto_cleanup.keep_one.per_interval".into(),
        "1day".into(),
    );
    let error = build_cleanup_policy(&dataset, &manifest).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }));
    assert_contains!(error.to_string(), "keep_one");
    for value in ["0s", "invalid"] {
        manifest.config.insert(
            "lance.auto_cleanup.keep_one.per_interval".into(),
            value.into(),
        );
        let error = build_cleanup_operation(&dataset, &manifest, false)
            .await
            .err()
            .unwrap();
        assert_contains!(error.to_string(), "keep_one");
    }
}

#[tokio::test]
async fn cleanup_rejects_older_than_before_earliest_timestamp() {
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();

    let error = dataset
        .cleanup_old_versions(TimeDelta::MAX, None, None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert_contains!(error.to_string(), "older_than");

    let mut manifest = dataset.manifest.as_ref().clone();
    manifest
        .config
        .insert("lance.auto_cleanup.interval".into(), "1".into());
    manifest
        .config
        .insert("lance.auto_cleanup.older_than".into(), "300000years".into());
    let error = build_cleanup_policy(&dataset, &manifest).await.unwrap_err();
    assert!(matches!(error, Error::Cleanup { .. }), "{error}");
    assert_contains!(error.to_string(), "lance.auto_cleanup.older_than");
}

#[rstest]
#[tokio::test]
async fn cleanup_thinning_preserves_branch_dependencies(
    #[values(false, true)] delete_unverified: bool,
) {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new_in_memory().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut parent = fixture.open().await.unwrap();
    let branch = fixture
        .create_branch_and_load(&mut parent, "keep-root", (None, None))
        .await
        .unwrap();
    let expected = branch.scan().try_into_batch().await.unwrap();
    MockClock::set_system_time(Duration::from_secs(3600));
    fixture.overwrite_some_data().await.unwrap();
    MockClock::set_system_time(Duration::from_secs(3 * 86_400));
    fixture.overwrite_some_data().await.unwrap();
    let parent = fixture.open().await.unwrap();
    let operation = parent
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(delete_unverified)
                .build(),
        )
        .with_keep_one(Duration::from_secs(86_400), MIN_THINNING_AGE)
        .unwrap();
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
    let branch = parent.checkout_version(("keep-root", None)).await.unwrap();
    assert_eq!(branch.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(parent.version_refs().await.unwrap().len(), 3);
}

#[rstest]
// (age, expected_removed, auto_config, pinned_snapshot)
#[case::default_pinned(None, 1, false, true)]
#[case::three_days_configured(Some(Duration::from_secs(3 * 86_400)), 0, true, false)]
#[tokio::test]
async fn cleanup_thinning_anchors_to_hint(
    #[case] age: Option<Duration>,
    #[case] expected_removed: u64,
    #[case] auto_config: bool,
    #[case] pinned_snapshot: bool,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    for (index, hour) in [0, 1, 24, 25, 48, 1000, 72, 1, 120].into_iter().enumerate() {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        if index == 0 {
            fixture.create_some_data().await.unwrap();
        } else {
            fixture.overwrite_some_data().await.unwrap();
        }
    }
    let dataset = fixture.open().await.unwrap();
    assert!(!dataset.table_state.storage.list_is_lexically_ordered);
    write_version_hint(&dataset.table_state.storage, &dataset.table_state.base, 7).await;
    let dataset = if pinned_snapshot {
        Box::new(dataset.checkout_version(6).await.unwrap())
    } else {
        dataset
    };
    MockClock::set_system_time(Duration::from_secs(30 * 86_400));
    let operation = if auto_config {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.config.extend([
            ("lance.auto_cleanup.policy_interval".into(), "1".into()),
            (
                "lance.auto_cleanup.keep_one.per_interval".into(),
                "1day".into(),
            ),
        ]);
        if let Some(age) = age {
            manifest.config.insert(
                "lance.auto_cleanup.keep_one.older_than".into(),
                format!("{}s", age.as_secs()),
            );
        }
        build_cleanup_operation(&dataset, &manifest, false)
            .await
            .unwrap()
            .unwrap()
    } else {
        dataset
            .cleanup(CleanupPolicy::default())
            .with_keep_one(Duration::from_secs(86_400), age.unwrap_or(MIN_THINNING_AGE))
            .unwrap()
    };
    let before = fixture.count_files().await.unwrap();
    assert_eq!(
        operation.explain().await.unwrap().stats.old_versions,
        expected_removed
    );
    assert_eq!(before, fixture.count_files().await.unwrap());
    assert_eq!(
        operation.execute().await.unwrap().old_versions,
        expected_removed
    );
    let expected: Vec<_> = ((1 + expected_removed)..=9).collect();
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|v| v.version)
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(dataset.latest_version_id().await.unwrap(), 9);
    for version in expected {
        dataset
            .checkout_version(version)
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
    }
}

#[rstest]
#[case::zero(Duration::ZERO)]
#[case::one_day(Duration::from_secs(86_400))]
#[case::just_below(Duration::from_nanos(2 * 86_400 * 1_000_000_000 - 1))]
#[tokio::test]
async fn cleanup_thinning_requires_two_days(#[case] age: Duration) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    let before = fixture.count_files().await.unwrap();
    let error = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(1), age)
        .err()
        .unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(
        error.to_string(),
        "keep_one.older_than must be at least 2 days"
    );
    let mut operation = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(1), MIN_THINNING_AGE)
        .unwrap();
    operation.retention_policy = Some(vec![CleanupRule::KeepOne {
        per_interval: Duration::from_secs(1),
        older_than: age,
    }]);
    assert!(operation.explain().await.is_err());
    assert!(operation.execute().await.is_err());
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.config.extend([
        ("lance.auto_cleanup.policy_interval".into(), "1".into()),
        (
            "lance.auto_cleanup.keep_one.per_interval".into(),
            "1s".into(),
        ),
        (
            "lance.auto_cleanup.keep_one.older_than".into(),
            "1day".into(),
        ),
    ]);
    let error = build_cleanup_operation(&dataset, &manifest, false)
        .await
        .err()
        .unwrap();
    assert_contains!(error.to_string(), "older_than must be at least 2 days");
    assert_eq!(before, fixture.count_files().await.unwrap());
}

#[rstest]
#[case::malformed(true, 1)]
#[case::missing_current_manifest(false, 2)]
#[tokio::test]
async fn cleanup_thinning_fails_on_invalid_hint(
    #[case] is_malformed: bool,
    #[case] hinted_version: u64,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    if is_malformed {
        dataset
            .table_state
            .storage
            .put(
                &dataset
                    .table_state
                    .base
                    .clone()
                    .join("_versions")
                    .join("latest_version_hint.json"),
                b"invalid",
            )
            .await
            .unwrap();
    } else {
        write_version_hint(
            &dataset.table_state.storage,
            &dataset.table_state.base,
            hinted_version,
        )
        .await;
        let location = dataset
            .table_state
            .commit_handler
            .resolve_version_location(
                &dataset.table_state.base,
                hinted_version,
                dataset.table_state.storage.as_ref(),
            )
            .await
            .unwrap();
        dataset
            .table_state
            .storage
            .delete(&location.path)
            .await
            .unwrap();
    }
    let before = fixture.count_files().await.unwrap();
    let operation = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(1), MIN_THINNING_AGE)
        .unwrap();
    let error = operation.explain().await.unwrap_err();
    if is_malformed {
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert_contains!(error.to_string(), "Invalid version hint");
    } else {
        assert!(error.is_not_found(), "{error}");
    }
    assert!(operation.execute().await.is_err());
    assert_eq!(before, fixture.count_files().await.unwrap());
}

#[tokio::test]
async fn cleanup_thinning_falls_back_when_historical_hint_target_was_expired() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    write_version_hint(&dataset.table_state.storage, &dataset.table_state.base, 1).await;
    let location = dataset
        .table_state
        .commit_handler
        .resolve_version_location(
            &dataset.table_state.base,
            1,
            dataset.table_state.storage.as_ref(),
        )
        .await
        .unwrap();
    dataset
        .table_state
        .storage
        .delete(&location.path)
        .await
        .unwrap();
    let before = fixture.count_files().await.unwrap();
    let operation = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(86_400), MIN_THINNING_AGE)
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 0);
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
    assert_eq!(before, fixture.count_files().await.unwrap());
}

#[tokio::test]
async fn cleanup_thinning_without_hint_uses_snapshot() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    MockClock::set_system_time(Duration::ZERO);
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(Duration::from_secs(3600));
    fixture.overwrite_some_data().await.unwrap();
    MockClock::set_system_time(Duration::from_secs(3 * 86_400));
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    dataset
        .table_state
        .storage
        .delete(
            &dataset
                .table_state
                .base
                .clone()
                .join("_versions")
                .join("latest_version_hint.json"),
        )
        .await
        .unwrap();
    assert_eq!(
        read_version_hint(&dataset.table_state.storage, &dataset.table_state.base)
            .await
            .unwrap(),
        None
    );
    MockClock::set_system_time(Duration::from_secs(30 * 86_400));
    let operation = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(86_400), MIN_THINNING_AGE)
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 1);
    assert_eq!(operation.execute().await.unwrap().old_versions, 1);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|v| v.version)
            .collect::<Vec<_>>(),
        vec![2, 3]
    );
    assert_eq!(dataset.latest_version_id().await.unwrap(), 3);
}

#[rstest]
#[tokio::test]
async fn cleanup_expiration_uses_wall_clock(#[values(false, true)] thinning: bool) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    MockClock::set_system_time(Duration::ZERO);
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(Duration::from_secs(3600));
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    write_version_hint(&dataset.table_state.storage, &dataset.table_state.base, 1).await;
    MockClock::set_system_time(Duration::from_secs(86_400));
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.config.extend([
        ("lance.auto_cleanup.interval".into(), "1".into()),
        ("lance.auto_cleanup.older_than".into(), "2days".into()),
    ]);
    if thinning {
        manifest.config.remove("lance.auto_cleanup.interval");
        manifest
            .config
            .insert("lance.auto_cleanup.policy_interval".into(), "1".into());
        manifest.config.insert(
            "lance.auto_cleanup.keep_one.per_interval".into(),
            "1day".into(),
        );
    }
    let operation = build_cleanup_operation(&dataset, &manifest, false)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 0);
    MockClock::set_system_time(Duration::from_secs(3 * 86_400));
    let operation = build_cleanup_operation(&dataset, &manifest, false)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 1);
    assert_eq!(operation.execute().await.unwrap().old_versions, 1);
    assert_eq!(dataset.latest_version_id().await.unwrap(), 2);
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 0);
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
}

#[tokio::test]
async fn cleanup_thinning_honors_hints_with_updates_disabled() {
    let role = env::var("LANCE_THINNING_TEST_ROLE").ok();
    if role.as_deref() == Some("reader") {
        let dataset = Dataset::open(&env::var("LANCE_THINNING_TEST_URI").unwrap())
            .await
            .unwrap();
        assert_eq!(dataset.latest_version_id().await.unwrap(), 9);
        return;
    }
    let test_name =
        "dataset::cleanup::tests::retention::cleanup_thinning_honors_hints_with_updates_disabled";
    if role.as_deref() != Some("cleaner") {
        let output = Command::new(env::current_exe().unwrap())
            .args([test_name, "--exact", "--nocapture"])
            .env("LANCE_USE_VERSION_HINT", "0")
            .env("LANCE_THINNING_TEST_ROLE", "cleaner")
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let fixture = MockDatasetFixture::try_new().unwrap();
    for (index, hour) in [0, 1, 24, 25, 48, 49, 72, 96, 120].into_iter().enumerate() {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        if index == 0 {
            fixture.create_some_data().await.unwrap();
        } else {
            fixture.overwrite_some_data().await.unwrap();
        }
    }
    let dataset = fixture.open().await.unwrap();
    assert!(!uses_version_hint(&dataset.table_state.storage));
    dataset
        .table_state
        .storage
        .put(
            &dataset
                .table_state
                .base
                .clone()
                .join("_versions")
                .join("latest_version_hint.json"),
            br#"{"version":2}"#,
        )
        .await
        .unwrap();
    let operation = dataset
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(86_400), MIN_THINNING_AGE)
        .unwrap();
    assert_eq!(operation.explain().await.unwrap().stats.old_versions, 0);
    assert_eq!(operation.execute().await.unwrap().old_versions, 0);
    assert_eq!(
        dataset
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|v| v.version)
            .collect::<Vec<_>>(),
        (1..=9).collect::<Vec<_>>()
    );
    let output = Command::new(env::current_exe().unwrap())
        .args([test_name, "--exact", "--nocapture"])
        .env("LANCE_USE_VERSION_HINT", "1")
        .env("LANCE_THINNING_TEST_ROLE", "reader")
        .env("LANCE_THINNING_TEST_URI", &fixture.dataset_path)
        .output()
        .unwrap();
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[rstest]
#[case::recent(false, 1, false)]
#[case::at_threshold(false, 8, false)]
#[case::aged(false, 9, true)]
// A day after the debris, past the `_blobs/` upload deadline.
#[case::delete_unverified(true, 2, true)]
#[tokio::test]
async fn cleanup_local_storage_staging_files(
    #[values("file", "file-object-store")] scheme: &str,
    #[case] delete_unverified: bool,
    #[case] cleanup_day: i64,
    #[case] should_remove: bool,
) {
    MockClock::set_system_time(Duration::ZERO);
    let tmpdir = TempStrDir::default();
    let uri = local_file_uri(scheme, tmpdir.as_str());
    let data = || {
        lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(4.into(), 1.into())
    };
    Dataset::write(data(), &uri, None).await.unwrap();
    let mut dataset = Dataset::write(
        data(),
        &uri,
        Some(WriteParams {
            mode: WriteMode::Append,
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
    assert_eq!(dataset.manifest.fragments.len(), 2);
    let index_uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let data_file = &dataset.manifest.fragments[0].files[0].path;
    let legacy_mem_wal = crate::dataset::mem_wal::util::mem_wal_dir_name("");
    let dynamic_mem_wal = crate::dataset::mem_wal::util::mem_wal_dir_name("0a1b2c3d");
    let shard_id = "7a20a9d1-3e0d-4b70-8b41-927e5bd8f2ab";
    let temporary_paths = [
        "_versions/18446744073709548312.manifest#1".to_string(),
        "_transactions/abandoned.txn#2".to_string(),
        format!("data/{data_file}#3"),
        format!(
            "data/{}/value.blob#4",
            data_file.strip_suffix(".lance").unwrap()
        ),
        format!("_indices/{index_uuid}/index.idx#5"),
        "_deletions/abandoned.arrow#6".to_string(),
        "_blobs/abandoned.blob#7".to_string(),
        "_fri/abandoned/row_map.bin#8".to_string(),
        "_refs/tags/abandoned.json#9".to_string(),
        format!("{legacy_mem_wal}/{shard_id}/manifest/abandoned.binpb#10"),
        // The dynamic directory contains only this hidden candidate.
        format!("{dynamic_mem_wal}/{shard_id}/deadbeef_gen_1/_pk_index/index.idx#11"),
    ];
    let preserved_paths = [
        "data/unrelated#suffix".to_string(),
        "data/unrelated#".to_string(),
        "_versions/unrelated.manifest#1x".to_string(),
        "_refs/tags/unrelated.json#suffix".to_string(),
        // Active branch intents are ordinary objects, not local staging files.
        "_refs/intents/branch-hash/publish-active".to_string(),
        "_mem_wal_backup/abandoned.bin#12".to_string(),
        format!("{legacy_mem_wal}/unrelated#"),
        "user/notes#1".to_string(),
    ];
    for path in temporary_paths
        .iter()
        .map(String::as_str)
        .chain(preserved_paths.iter().map(String::as_str))
    {
        let path = std::path::Path::new(tmpdir.as_str()).join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"debris").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_times(
                std::fs::FileTimes::new()
                    .set_modified(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(86_400)),
            )
            .unwrap();
    }
    // object_store hides these files even when delete_unverified is requested.
    let listed = dataset
        .table_state
        .storage
        .list(Some(&dataset.table_state.base))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(temporary_paths.iter().all(|path| {
        !listed.iter().any(|meta| {
            meta.location == Path::parse(format!("{}/{path}", dataset.table_state.base)).unwrap()
        })
    }));

    MockClock::set_system_time(TimeDelta::days(cleanup_day).to_std().unwrap());
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(DateTime::<Utc>::UNIX_EPOCH)
        .delete_unverified(delete_unverified)
        .build();
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    let expected_files = if should_remove {
        temporary_paths.len()
    } else {
        0
    };
    assert_eq!(explanation.candidate_files.len(), expected_files);
    assert_eq!(explanation.stats.bytes_removed, expected_files as u64 * 6);
    assert!(
        explanation
            .candidate_files
            .iter()
            .all(|file| file.unverified)
    );
    for path in &temporary_paths {
        assert!(std::path::Path::new(tmpdir.as_str()).join(path).exists());
    }

    let removed = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(removed, explanation.stats);
    assert_eq!(removed.old_versions, 0);
    assert_eq!(removed.data_files_removed, u64::from(should_remove) * 4);
    assert_eq!(removed.index_files_removed, u64::from(should_remove) * 4);
    assert_eq!(removed.transaction_files_removed, u64::from(should_remove));
    assert_eq!(removed.deletion_files_removed, u64::from(should_remove));
    for path in &temporary_paths {
        assert_eq!(
            std::path::Path::new(tmpdir.as_str()).join(path).exists(),
            !should_remove,
            "{path}"
        );
    }
    for path in &preserved_paths {
        assert!(
            std::path::Path::new(tmpdir.as_str()).join(path).exists(),
            "{path}"
        );
    }
    assert_eq!(dataset.count_rows(None).await.unwrap(), 8);
    assert_eq!(
        dataset
            .scan()
            .filter("id = 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows(),
        2
    );
    assert_eq!(
        dataset
            .cleanup(
                CleanupPolicyBuilder::default()
                    .before_timestamp(DateTime::<Utc>::UNIX_EPOCH)
                    .build()
            )
            .execute()
            .await
            .unwrap(),
        RemovalStats::default()
    );
}

#[rstest]
#[case::recent(false, 1, false)]
#[case::at_threshold(false, 8, false)]
#[case::aged(false, 9, true)]
#[case::delete_unverified(true, 1, true)]
#[tokio::test]
async fn cleanup_temporary_data_files(
    #[case] delete_unverified: bool,
    #[case] cleanup_day: i64,
    #[case] should_remove: bool,
) {
    MockClock::set_system_time(std::time::Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.append_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    assert_eq!(dataset.manifest.fragments.len(), 2);
    let expected_rows = dataset.count_rows(None).await.unwrap();

    let data_file = &dataset.manifest.fragments[0].files[0].path;
    let data_file_key = data_file.strip_suffix(".lance").unwrap();
    let temporary_paths = [
        dataset.data_dir().join(".tmpAb3Xz9"),
        dataset.data_dir().join("uncommitted").join(".tmpAb3Xz9"),
        dataset.data_dir().join(data_file_key).join(".tmpAb3Xz9"),
    ];
    let preserved_paths = [
        dataset.data_dir().join("unrelated"),
        dataset.data_dir().join(".tmpDirectory").join("unrelated"),
        dataset
            .data_dir()
            .join(data_file_key)
            .join("10000000000000000000000000000000.blob"),
        dataset
            .table_state
            .base
            .clone()
            .join("database")
            .join(".tmpAb3Xz9"),
    ];

    // The debris is newer than every retained manifest, as with an interrupted
    // append. Its eligibility must depend on its own age, not the manifest age.
    MockClock::set_system_time(TimeDelta::days(1).to_std().unwrap());
    for path in temporary_paths.iter().chain(&preserved_paths) {
        dataset
            .table_state
            .storage
            .put(path, b"debris")
            .await
            .unwrap();
    }
    MockClock::set_system_time(TimeDelta::days(cleanup_day).to_std().unwrap());

    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(DateTime::<Utc>::UNIX_EPOCH)
        .delete_unverified(delete_unverified)
        .build();
    let before_count = fixture.count_files().await.unwrap();
    let explanation = dataset.cleanup(policy.clone()).explain().await.unwrap();
    let expected_files = if should_remove {
        temporary_paths.len() as u64
    } else {
        0
    };
    assert_eq!(explanation.stats.data_files_removed, expected_files);
    assert_eq!(explanation.stats.bytes_removed, expected_files * 6);
    assert_eq!(explanation.candidate_files.len() as u64, expected_files);
    for file in &explanation.candidate_files {
        assert_eq!(file.kind, CleanupFileKind::Data);
        assert!(file.unverified);
        assert!(
            temporary_paths
                .iter()
                .any(|path| path.as_ref() == file.path)
        );
    }
    assert_eq!(fixture.count_files().await.unwrap(), before_count);

    let removed = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(removed.data_files_removed, expected_files);
    assert_eq!(removed.bytes_removed, expected_files * 6);
    assert_eq!(removed.old_versions, 0);
    for path in &temporary_paths {
        assert_eq!(
            dataset.table_state.storage.exists(path).await.unwrap(),
            !should_remove,
            "{path}"
        );
    }
    for path in &preserved_paths {
        assert!(
            dataset.table_state.storage.exists(path).await.unwrap(),
            "{path}"
        );
    }
    assert_eq!(fixture.count_rows().await.unwrap(), expected_rows);
}

#[rstest]
#[case::version_number(false)]
#[case::raw_main_alias(true)]
#[tokio::test]
async fn cleanup_error_when_tagged_old_versions(#[case] use_main_alias: bool) {
    // We should not clean up old versions that are tagged.
    // This tests when `error_if_tagged_old_version=true`.
    // When `true`, no files should be cleaned and a `Error::CleanupError`
    // should be returned.
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();

    let dataset = *(fixture.open().await.unwrap());

    let reference = |version| {
        if use_main_alias {
            crate::dataset::refs::Ref::Version(Some("main".to_string()), Some(version))
        } else {
            crate::dataset::refs::Ref::VersionNumber(version)
        }
    };
    dataset
        .tags()
        .create("old-tag", reference(1))
        .await
        .unwrap();
    dataset
        .tags()
        .create("another-old-tag", reference(3))
        .await
        .unwrap();
    dataset
        .tags()
        .update("another-old-tag", reference(2))
        .await
        .unwrap();
    for tag in dataset.tags().list().await.unwrap().values() {
        assert_eq!(tag.branch, None);
    }

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(20).unwrap())
        .await
        .unwrap();
    assert_eq!(removed.old_versions, 0);

    let mut cleanup_error = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
        .await
        .err()
        .unwrap();
    assert_contains!(
        cleanup_error.to_string(),
        "Cleanup error: 2 tagged version(s) have been marked for cleanup. Either set `error_if_tagged_old_versions=false` or delete the following tag(s) to enable cleanup:"
    );

    dataset.tags().delete("old-tag").await.unwrap();

    cleanup_error = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
        .await
        .err()
        .unwrap();
    assert_contains!(
        cleanup_error.to_string(),
        "Cleanup error: 1 tagged version(s) have been marked for cleanup. Either set `error_if_tagged_old_versions=false` or delete the following tag(s) to enable cleanup:"
    );

    dataset.tags().delete("another-old-tag").await.unwrap();

    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
        .await
        .unwrap();
    assert_eq!(removed.old_versions, 2);
}

#[tokio::test]
async fn cleanup_around_tagged_old_versions() {
    // We should not clean up old versions that are tagged.
    // This tests when `error_if_tagged_old_version=false`.
    // When `false`, old versions should be cleaned up except
    // latest and those that are tagged.
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();

    let dataset = *(fixture.open().await.unwrap());

    dataset.tags().create("old-tag", 1).await.unwrap();
    dataset.tags().create("another-old-tag", 2).await.unwrap();
    dataset.tags().create("tag-latest", 3).await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

    let mut removed = fixture
        .run_cleanup_with_override(
            utc_now() - TimeDelta::try_days(8).unwrap(),
            None,
            Some(false),
        )
        .await
        .unwrap();

    assert_eq!(removed.old_versions, 0);

    dataset.tags().delete("old-tag").await.unwrap();

    removed = fixture
        .run_cleanup_with_override(
            utc_now() - TimeDelta::try_days(8).unwrap(),
            None,
            Some(false),
        )
        .await
        .unwrap();
    assert_eq!(removed.old_versions, 1);

    dataset.tags().delete("another-old-tag").await.unwrap();

    removed = fixture
        .run_cleanup_with_override(
            utc_now() - TimeDelta::try_days(8).unwrap(),
            None,
            Some(false),
        )
        .await
        .unwrap();

    assert_eq!(removed.old_versions, 1);
}

#[tokio::test]
async fn cleanup_deletes_data_files_newer_than_tagged_version() {
    // A tag on an old version must not prevent cleanup from deleting data
    // files that belong only to newer, untagged versions. The listing
    // cutoff used to be the earliest retained manifest time; with a tag
    // that pulled the cutoff backwards and skipped those newer files.
    // After their manifests were removed they became permanent orphans
    // (https://github.com/lance-format/lance/issues/8705).
    MockClock::set_system_time(std::time::Duration::from_secs(0));
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(1).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(2).unwrap().to_std().unwrap());
    fixture.overwrite_some_data().await.unwrap();

    let dataset = *(fixture.open().await.unwrap());
    dataset.tags().create("keep-v1", 1).await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 3);
    assert_eq!(before_count.num_manifest_files, 3);

    let removed = fixture
        .run_cleanup_with_override(
            utc_now() - TimeDelta::try_days(8).unwrap(),
            None,
            Some(false),
        )
        .await
        .unwrap();

    assert_eq!(removed.old_versions, 1);
    assert_eq!(removed.data_files_removed, 1);

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(after_count.num_manifest_files, 2);
    assert_eq!(after_count.num_data_files, 2);
    assert_eq!(after_count.num_tx_files, 2);
}

#[rstest]
#[case::untagged_source(false)]
#[case::tagged_source(true)]
#[tokio::test]
async fn cleanup_shallow_clone_source_retention(#[case] has_source_tag: bool) {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let data = || {
        lance_datagen::gen_batch()
            .col("value", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(2.into(), 1.into())
    };
    fixture.create_with_data(data()).await.unwrap();
    fixture.append_data(data()).await.unwrap();
    let mut source = fixture.open().await.unwrap();
    assert_eq!(source.fragments().len(), 2);
    let source_version = source.version().version;
    let expected = source.scan().try_into_batch().await.unwrap();
    if has_source_tag {
        source
            .tags()
            .create("clone-snapshot", source_version)
            .await
            .unwrap();
    }

    let clone_uri = TempStrDir::default();
    let clone = source
        .shallow_clone(clone_uri.as_str(), source_version, None)
        .await
        .unwrap();
    assert_eq!(clone.scan().try_into_batch().await.unwrap(), expected);
    fixture.overwrite_data(data()).await.unwrap();
    MockClock::set_system_time(Duration::from_secs(10 * 86_400));

    let removed = fixture
        .run_cleanup_with_override(utc_now() - TimeDelta::days(1), None, Some(false))
        .await
        .unwrap();
    // External clones do not register a retention reference on their source.
    assert_eq!(
        removed.data_files_removed,
        if has_source_tag { 0 } else { 2 }
    );
    assert_eq!(removed.old_versions, if has_source_tag { 1 } else { 2 });
    let reopened = DatasetBuilder::from_uri(clone_uri.as_str())
        .with_base_store_params(&fixture.dataset_path, Default::default())
        .load()
        .await
        .unwrap();
    if has_source_tag {
        assert_eq!(reopened.scan().try_into_batch().await.unwrap(), expected);
        drop(reopened);
        drop(clone);
        source.tags().delete("clone-snapshot").await.unwrap();
        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::days(1))
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 1);
        assert_eq!(removed.data_files_removed, 2);
    } else {
        let error = reopened.scan().try_into_batch().await.unwrap_err();
        assert!(error.is_not_found(), "{error}");
        assert_contains!(error.to_string(), ".lance");
    }
}

#[tokio::test]
async fn cleanup_rejects_retain_zero_versions() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let error = CleanupPolicyBuilder::default()
        .retain_n_versions(&fixture.open().await.unwrap(), 0)
        .await
        .err()
        .expect("retaining zero versions should return an error");

    assert!(matches!(&error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("retain_versions must be greater than 0, got 0"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn retain_n_versions_does_not_read_manifests() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();

    let _ = dataset.table_state.storage.as_ref().io_stats_incremental();
    let policy = CleanupPolicyBuilder::default()
        .retain_n_versions(&dataset, 2)
        .await
        .unwrap()
        .build();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();

    assert_eq!(policy.before_version, Some(2));
    assert_eq!(io_stats.read_bytes, 0);
}

#[rstest]
#[case::deleted_branch(Some("b"))]
#[case::deleted_dataset(None)]
#[tokio::test]
async fn retain_n_versions_rejects_deleted_dataset(#[case] branch: Option<&str>) {
    let tmpdir = TempStrDir::default();
    let mut dataset = Dataset::write(
        lance_datagen::gen_batch()
            .col(
                "x",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 1.into()),
        tmpdir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let deleted = if let Some(branch) = branch {
        let deleted = dataset
            .create_branch(branch, (None, None), None)
            .await
            .unwrap();
        dataset.delete_branch(branch).await.unwrap();
        deleted
    } else {
        dataset
            .table_state
            .storage
            .remove_dir_all(dataset.table_state.base.clone())
            .await
            .unwrap();
        dataset
    };
    assert!(deleted.version_refs().await.unwrap().is_empty());

    let error = CleanupPolicyBuilder::default()
        .retain_n_versions(&deleted, 1)
        .await
        .err()
        .expect("retaining versions of a deleted dataset should return an error");
    if let Some(branch) = branch {
        assert!(matches!(&error, Error::RefNotFound { .. }), "{error}");
        assert_contains!(error.to_string(), format!("branch {branch} does not exist"));
    } else {
        assert!(matches!(&error, Error::NotFound { .. }), "{error}");
        assert_contains!(error.to_string(), deleted.uri());
    }
}

#[tokio::test]
async fn cleanup_and_retain_3_recent_versions() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut time = 10i64;
    for _ in 0..4 {
        MockClock::set_system_time(TimeDelta::try_seconds(time).unwrap().to_std().unwrap());
        time += 10i64;
        fixture.overwrite_some_data().await.unwrap();
    }

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 5);
    assert_eq!(before_count.num_manifest_files, 5);

    // Retain 3 recent versions
    let policy = CleanupPolicyBuilder::default()
        .retain_n_versions(&fixture.open().await.unwrap(), 3)
        .await
        .unwrap()
        .build();
    let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(removed.old_versions, 2);
    assert_eq!(
        removed.bytes_removed,
        before_count.num_bytes - after_count.num_bytes
    );

    assert_eq!(after_count.num_data_files, 3);
    assert_eq!(after_count.num_manifest_files, 3);
    assert_eq!(
        fixture
            .open()
            .await
            .unwrap()
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![3, 4, 5]
    );
}

#[tokio::test]
async fn cleanup_specific_versions_only() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_manifest_files, 3);

    let policy = CleanupPolicyBuilder::default()
        .versions(vec![2])
        .unwrap()
        .build();
    let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();

    assert_eq!(removed.old_versions, 1);

    let versions = fixture
        .open()
        .await
        .unwrap()
        .version_refs()
        .await
        .unwrap()
        .iter()
        .map(|version| version.version)
        .collect::<Vec<_>>();
    assert_eq!(versions, vec![1, 3]);
}

#[tokio::test]
async fn cleanup_before_ts_and_retain_n_recent_versions() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    for time in (1i64..).take(4) {
        MockClock::set_system_time(TimeDelta::try_days(time).unwrap().to_std().unwrap());
        fixture.overwrite_some_data().await.unwrap();
    }

    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_data_files, 5);
    assert_eq!(before_count.num_manifest_files, 5);

    // Retain 3 recent versions before timestamp now - 6days
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now() - TimeDelta::try_days(6).unwrap())
        .retain_n_versions(&fixture.open().await.unwrap(), 3)
        .await
        .unwrap()
        .build();
    let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();
    assert_eq!(removed.old_versions, 0);

    // Retain 10 recent versions before timestamp now
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now())
        .retain_n_versions(&fixture.open().await.unwrap(), 10)
        .await
        .unwrap()
        .build();
    let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();
    assert_eq!(removed.old_versions, 0);

    // Retain 3 recent versions before timestamp now - 1days
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now() - TimeDelta::try_days(2).unwrap())
        .retain_n_versions(&fixture.open().await.unwrap(), 3)
        .await
        .unwrap()
        .build();
    let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();

    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(removed.old_versions, 2);
    assert_eq!(
        removed.bytes_removed,
        before_count.num_bytes - after_count.num_bytes
    );
    assert_eq!(after_count.num_data_files, 3);
    assert_eq!(after_count.num_manifest_files, 3);
}

#[rstest]
#[case::verifying_precision(false, 100)]
#[case::skipping_precision(true, 100)]
#[case::verifying_clock_skew(false, 90)]
#[case::skipping_clock_skew(true, 90)]
#[tokio::test]
async fn timestamp_cleanup_preserves_retained_versions_with_older_store_time(
    #[case] delete_unverified: bool,
    #[case] store_seconds: i64,
    #[values(None, Some(2))] before_version: Option<u64>,
) {
    MockClock::set_system_time(Duration::from_millis(100_900));
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let first = fixture.open().await.unwrap();
    let cutoff = DateTime::from_timestamp(100, 500_000_000).unwrap();
    assert!(first.manifest.timestamp() > cutoff);
    MockClock::set_system_time(Duration::from_millis(101_900));
    fixture.overwrite_some_data().await.unwrap();
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .set_obj_meta_policy(
            "add_recorded_file_time",
            Arc::new(move |_, mut meta| {
                if meta.location.extension() == Some("manifest") {
                    meta.last_modified = DateTime::from_timestamp(store_seconds, 0).unwrap();
                }
                Ok(meta)
            }),
        );
    let removed = fixture
        .run_cleanup_with_policy(CleanupPolicy {
            before_timestamp: Some(cutoff),
            before_version,
            delete_unverified,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(removed.old_versions, 0);
    assert_eq!(removed.data_files_removed, 0);
    assert_eq!(removed.transaction_files_removed, 0);
    let retained = fixture
        .open()
        .await
        .unwrap()
        .checkout_version(1)
        .await
        .unwrap();
    assert!(retained.count_rows(None).await.unwrap() > 0);
}

#[tokio::test]
async fn clean_old_explicit_path_delete_files() {
    use lance_table::format::{DeletionFile, DeletionFileType};
    use roaring::RoaringBitmap;

    let fixture = MockDatasetFixture::try_new().unwrap();
    let mut data_gen = BatchGenerator::new().col(Box::new(
        IncrementingInt32::new().named("filter_me".to_owned()),
    ));
    fixture.create_with_data(data_gen.batch(16)).await.unwrap();
    let dataset = *fixture.open().await.unwrap();

    let write = |dataset: &Dataset, rel_path: &str, offsets: &[u32]| {
        let base = dataset.table_state.base.clone();
        let version = dataset.manifest.version;
        let store = dataset.table_state.storage.clone();
        let deletion_file = DeletionFile {
            read_version: version,
            id: 1,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(offsets.len()),
            base_id: None,
            path: Some(rel_path.to_string()),
            inline: None,
        };
        let stored = deletion_file_path(&base, 0, &deletion_file);
        let mut bytes = Vec::new();
        RoaringBitmap::from_iter(offsets.iter().copied())
            .serialize_into(&mut bytes)
            .unwrap();
        async move {
            store.put(&stored, &bytes).await.unwrap();
            deletion_file
        }
    };
    let commit = |dataset: Dataset, deletion_file: DeletionFile| async move {
        let mut fragment = dataset.get_fragment(0).unwrap().metadata().clone();
        fragment.deletion_file = Some(deletion_file);
        let read_version = dataset.manifest.version;
        CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Delete {
                    updated_fragments: vec![fragment],
                    deleted_fragment_ids: vec![],
                    predicate: "filter_me in (1, 2, 3)".to_string(),
                },
                None,
            ))
            .await
            .unwrap()
    };

    let superseded = write(
        &dataset,
        "_deletions/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6a.bin",
        &[1, 2],
    )
    .await;
    let dataset = commit(dataset, superseded.clone()).await;
    let latest = write(
        &dataset,
        "_deletions/ab/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.bin",
        &[1, 2, 3],
    )
    .await;
    let orphan = write(
        &dataset,
        "_deletions/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6c.bin",
        &[7],
    )
    .await;

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    let dataset = commit(dataset, latest.clone()).await;
    let path_of = |deletion_file: &DeletionFile| {
        deletion_file_path(&dataset.table_state.base, 0, deletion_file)
    };
    let before_count = fixture.count_files().await.unwrap();
    assert_eq!(before_count.num_delete_files, 3);

    let before = utc_now() - TimeDelta::try_days(8).unwrap();
    let removed = fixture
        .run_cleanup_with_override(before, Some(true), None)
        .await
        .unwrap();

    assert_eq!(removed.old_versions, 2);
    assert_eq!(removed.deletion_files_removed, 2);
    let after_count = fixture.count_files().await.unwrap();
    assert_eq!(after_count.num_delete_files, 1);
    for (deletion_file, exists) in [(&latest, true), (&superseded, false), (&orphan, false)] {
        assert_eq!(
            dataset
                .table_state
                .storage
                .exists(&path_of(deletion_file))
                .await
                .unwrap(),
            exists,
            "{deletion_file:?}"
        );
    }
    let scanned = fixture
        .open()
        .await
        .unwrap()
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    let values = scanned["filter_me"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    assert_eq!(values, [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
}
