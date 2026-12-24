// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for manifests.

use super::*;
use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;

#[tokio::test]
async fn duplicate_live_column_needs_room_for_temporary_bindings() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let dataset = fixture.load().await?;
    let deletes = super::base_paths::count_deletes(&fixture);
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.base_paths.insert(
        1,
        BasePath {
            id: 1,
            name: None,
            path: "x".repeat(8192),
            is_dataset_root: false,
        },
    );
    let mut state = CleanupInspection::default();
    state.column_plan.budget = Some(12 * 1024);
    let mut register = || {
        state.column_plan.add(
            &dataset.table_state.base,
            &manifest,
            dataset.manifest_location(),
            true,
            None,
        )
    };
    register()?;
    assert_contains!(
        register().unwrap_err().to_string(),
        "Blob column plan exceeds 12288 bytes"
    );
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn vanished_blob_representative(#[values(true, false)] retained: bool) -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let dataset = fixture.load().await?;
    let task = CleanupTask::new(
        &dataset.cleanup(Default::default()).fast_path(true),
        CleanupAction::Execute,
    )?;
    let mut state = CleanupInspection::default();
    let location = dataset.manifest_location();
    state.column_plan.add(
        &dataset.table_state.base,
        &dataset.manifest,
        location,
        retained,
        None,
    )?;
    dataset.table_state.storage.delete(&location.path).await?;
    let result = task.scan_column_plan(&Mutex::new(state)).await;
    if retained {
        assert!(result.unwrap_err().is_not_found());
    } else {
        result?;
    }
    Ok(())
}

#[tokio::test]
async fn failed_parent_preflight_preserves_child_records_and_empty_directories() -> Result<()> {
    let uri = TempStrDir::default();
    let mut parent = Dataset::write(some_batch(), uri.as_str(), None).await?;
    let mut child = parent.create_branch("child", 1, None).await?;
    child
        .update_config([
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.retain_versions", "1"),
        ])
        .await?;
    child
        .append(
            some_batch(),
            Some(WriteParams {
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await?;
    parent.append(some_batch(), None).await?;
    parent.tags().create("pin", 1).await?;

    // The external store tracks only the child branch.
    let state = &child.table_state;
    let store = Arc::new(IdentifiedStore {
        branch_base: Some(state.base.clone()),
        ..Default::default()
    });
    let mut locations =
        state
            .commit_handler
            .list_manifest_locations(&state.base, &state.storage, false);
    while let Some(loc) = locations.try_next().await? {
        store
            .put_if_not_exists(
                state.base.as_ref(),
                loc.version,
                loc.path.as_ref(),
                state.storage.size(&loc.path).await?,
                None,
            )
            .await?;
    }
    let before = store.rows.lock().unwrap().clone();
    assert!(before.len() > 1);
    parent.table_state.commit_handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: store.clone(),
    });
    let empty = PathBuf::from(lance_io::local::to_local_path(&child.data_dir())).join("empty");
    std::fs::create_dir_all(&empty)?;
    MockClock::set_system_time(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            + Duration::from_secs(60),
    );
    let operation = parent
        .cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..Default::default()
        })
        .with_unverified_min_age(Duration::ZERO);
    let error = operation.execute().await.unwrap_err();
    assert!(matches!(error, Error::Cleanup { .. }));
    assert_contains!(error.to_string(), "tagged version");
    assert_eq!(*store.rows.lock().unwrap(), before);
    assert!(empty.is_dir());
    Ok(())
}

#[tokio::test]
async fn cleanup_ignores_old_manifest_removed_after_listing() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();

    let old_manifest = dataset
        .table_state
        .commit_handler
        .list_manifest_locations(
            &dataset.table_state.base,
            &dataset.table_state.storage,
            false,
        )
        .try_filter(|location| future::ready(location.version == 1))
        .try_next()
        .await
        .unwrap()
        .unwrap();
    dataset
        .table_state
        .storage
        .delete(&old_manifest.path)
        .await
        .unwrap();

    let cleanup = CleanupTask::new(
        &dataset.cleanup(CleanupPolicyBuilder::default().build()),
        CleanupAction::Execute,
    )
    .unwrap();
    cleanup
        .process_manifest_file(
            old_manifest,
            &Mutex::new(CleanupInspection::default()),
            &legacy_expiry(&cleanup),
            None,
            false,
        )
        .await
        .unwrap();
}

/// A tagged manifest that cannot be found stops cleanup: its files are still
/// referenced, but nothing can say which ones they are.
#[tokio::test]
async fn cleanup_fails_when_a_tagged_manifest_vanishes() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.overwrite_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    let old_manifest = dataset
        .table_state
        .commit_handler
        .resolve_version_location(&dataset.table_state.base, 1, &dataset.table_state.storage)
        .await
        .unwrap();
    dataset
        .table_state
        .storage
        .delete(&old_manifest.path)
        .await
        .unwrap();

    let cleanup = CleanupTask::new(
        &dataset.cleanup(expire_below(2, false)),
        CleanupAction::Execute,
    )
    .unwrap();
    let error = cleanup
        .process_manifest_file(
            old_manifest,
            &Mutex::new(CleanupInspection::default()),
            &legacy_expiry(&cleanup).with_tagged(HashSet::from([1])),
            None,
            false,
        )
        .await
        .unwrap_err();
    assert!(error.is_not_found(), "{error}");
}

/// Large manifests decode and collect their references on the CPU pool. Every
/// file they reference must still reach the inspection.
#[tokio::test]
async fn large_manifests_record_every_reference() {
    use super::super::inspection::{MIN_FRAGMENTS_ON_CPU, MIN_MANIFEST_BYTES_ON_CPU};
    use lance_table::io::manifest::read_encoded_manifest;

    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let mut dataset = fixture.open().await.unwrap();
    let template = dataset.get_fragments()[0].metadata().clone();
    let data_paths = |fragments: &[Fragment]| -> Vec<Path> {
        fragments
            .iter()
            .flat_map(|fragment| &fragment.files)
            .map(|file| Path::from(format!("data/{}", file.path)))
            .collect()
    };
    // Two versions referencing disjoint files: the older one expires, so its
    // files are recorded as verified and the latest one's as referenced.
    let mut expected: Vec<HashSet<Path>> = Vec::new();
    for version in 0..2 {
        let fragments: Vec<Fragment> = (0..1000_u64)
            .map(|id| {
                let mut fragment = template.clone();
                fragment.id = id;
                for (i, file) in fragment.files.iter_mut().enumerate() {
                    file.path = format!("synthetic-{version}-{id:04}-{i}-{}.lance", "x".repeat(40));
                }
                fragment
            })
            .collect();
        expected.push(data_paths(&fragments).into_iter().collect());
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::Overwrite {
                fragments,
                schema: dataset.schema().clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();
    }
    let location = &dataset.table_state.manifest_location;
    let encoded =
        read_encoded_manifest(&dataset.table_state.storage, &location.path, location.size)
            .await
            .unwrap();
    assert!(encoded.message_len() >= MIN_MANIFEST_BYTES_ON_CPU);
    assert!(dataset.manifest.fragments.len() >= MIN_FRAGMENTS_ON_CPU);

    let task = CleanupTask::new(
        &dataset.cleanup(CleanupPolicyBuilder::default().build()),
        CleanupAction::Execute,
    )
    .unwrap();
    let inspection = task
        .process_manifests(&legacy_expiry(&task), None, CleanupInspection::default())
        .await
        .unwrap();
    let referenced: HashSet<Path> = inspection
        .referenced_files
        .data_paths
        .keys()
        .cloned()
        .collect();
    let verified: HashSet<Path> = inspection
        .verified_files
        .data_paths
        .keys()
        .cloned()
        .collect();
    assert_eq!(referenced, expected[1]);
    assert!(
        expected[0].is_subset(&verified),
        "unrecorded references of the expired version"
    );
}

#[rstest]
#[case::plain(false)]
#[case::wrapped(true)]
#[tokio::test]
async fn expired_manifest_size_tolerates_a_vanished_manifest(#[case] is_wrapped: bool) {
    let wrapper = Arc::new(MockStorage::new());
    let (store, _) = Storage::from_uri_and_params(
        Arc::new(StorageRegistry::default()),
        "memory://",
        &StorageParams {
            backend_wrappers: vec![wrapper.clone()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let path = Path::from("_versions/1.manifest");
    if is_wrapped {
        wrapper.policy.lock().unwrap().set_before_policy(
            "missing_manifest",
            Arc::new(|_, path| Err(Error::not_found(path.to_string()))),
        );
    }

    // A size the listing already reported costs no request at all.
    assert_eq!(
        expired_manifest_size(&store, &path, Some(42))
            .await
            .unwrap(),
        42
    );

    // Unknown size and the object is gone: zero, not an error. A concurrent cleanup
    // can remove a manifest between listing and here, and propagating NotFound would
    // abandon the whole sweep over one file already in the state we wanted.
    assert_eq!(expired_manifest_size(&store, &path, None).await.unwrap(), 0);

    // A present object still reports its real size through the fallback.
    wrapper
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("missing_manifest");
    store.put(&path, b"1234".as_slice()).await.unwrap();
    assert_eq!(expired_manifest_size(&store, &path, None).await.unwrap(), 4);
}

/// Record the version of every manifest read, so a test can assert *which* manifests
/// were opened rather than how many times.
fn record_manifest_reads(fixture: &MockDatasetFixture) -> Arc<Mutex<HashSet<u64>>> {
    let seen = Arc::new(Mutex::new(HashSet::new()));
    let recorder = seen.clone();
    let mut policy = fixture.mock_store.policy.lock().unwrap();
    policy.set_before_policy(
        "record_manifest_reads",
        Arc::new(move |op, path| {
            if op == "get_opts"
                && let Some(name) = path.filename()
                && let Some(version) = ManifestNamingScheme::detect_scheme(name)
                    .and_then(|scheme| scheme.parse_version(name))
            {
                recorder.lock().unwrap().insert(version);
            }
            Ok(())
        }),
    );
    seen
}

/// Build a dataset of `versions` versions and return the fixture.
async fn fixture_with_versions(versions: usize) -> MockDatasetFixture {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    for _ in 1..versions {
        fixture.overwrite_some_data().await.unwrap();
    }
    fixture
}

#[tokio::test]
async fn delete_unverified_never_opens_an_expired_manifest() {
    // Reading an expired manifest only ever built `verified_files`, the evidence that
    // a file came from a version being deleted. `delete_unverified` says that evidence
    // is not required, so the read has nothing left to contribute: path, version, size
    // and store identity all come from the listing.
    //
    // On a table that accumulated versions faster than it cleaned them, those reads
    // are the whole cost, and skipping them is the difference between a cleanup that
    // finishes and one that does not.
    let fixture = fixture_with_versions(6).await;
    let latest = fixture.open().await.unwrap().manifest.version;
    let cutoff = latest - 2;

    let read = record_manifest_reads(&fixture);
    let removed = fixture
        .run_cleanup_with_policy(expire_below(cutoff, true))
        .await
        .unwrap();

    assert_gt!(removed.old_versions, 0, "the run must expire something");
    let read = read.lock().unwrap();
    let opened_expired: Vec<u64> = read.iter().copied().filter(|v| *v < cutoff).collect();
    assert!(
        opened_expired.is_empty(),
        "expired manifests must be classified from the listing, but these were \
             opened: {:?}",
        opened_expired
    );
}

#[tokio::test]
async fn the_verifying_path_does_open_every_expired_manifest() {
    // The counterpart to the test above: without the flag, every expired manifest
    // younger than the verification threshold is opened, which is the cost being
    // avoided. Asserting this keeps the test above
    // honest - otherwise it could pass because nothing was expired at all.
    let fixture = fixture_with_versions(6).await;
    let latest = fixture.open().await.unwrap().manifest.version;
    let cutoff = latest - 2;

    let read = record_manifest_reads(&fixture);
    fixture
        .run_cleanup_with_policy(expire_below(cutoff, false))
        .await
        .unwrap();

    let read = read.lock().unwrap();
    let opened_expired: Vec<u64> = read.iter().copied().filter(|v| *v < cutoff).collect();
    assert!(
        !opened_expired.is_empty(),
        "the verifying path must open expired manifests; if it does not, the \
             comparison with the skipping path proves nothing"
    );
}

#[tokio::test]
async fn delete_unverified_removes_the_same_versions_as_the_verifying_path() {
    // The fast path is an optimisation, not a behaviour change: both must expire the
    // same versions. Separate fixtures, because the mock clock is thread-local and
    // shared within a test.
    let verifying = fixture_with_versions(6).await;
    let reading = verifying
        .run_cleanup_with_policy(expire_below(6, false))
        .await
        .unwrap();

    let skipping_fixture = fixture_with_versions(6).await;
    let skipping = skipping_fixture
        .run_cleanup_with_policy(expire_below(6, true))
        .await
        .unwrap();

    assert_eq!(skipping.old_versions, reading.old_versions);
    assert_eq!(skipping.data_files_removed, reading.data_files_removed);
    assert_eq!(
        skipping.transaction_files_removed,
        reading.transaction_files_removed
    );
    assert_gt!(
        reading.old_versions,
        0,
        "the comparison must not be vacuous"
    );
}

#[rstest]
#[case::delete_unverified(true)]
#[case::written_before_threshold(false)]
#[tokio::test]
async fn a_tagged_manifest_is_always_read(#[case] delete_unverified: bool) {
    // A skip must never cover a manifest it cannot prove expired. A tagged version
    // is retained regardless of age and its files are live, so it has to be read
    // whichever rule would otherwise let cleanup skip it.
    let fixture = fixture_with_versions(4).await;
    let dataset = *(fixture.open().await.unwrap());
    dataset.tags().create("keepme", 2).await.unwrap();
    if !delete_unverified {
        age_past_verification_threshold(&fixture);
    }

    let read = record_manifest_reads(&fixture);
    fixture
        .run_cleanup_with_policy(expire_below(4, delete_unverified))
        .await
        .unwrap();

    assert!(
        read.lock().unwrap().contains(&2),
        "a tagged version must still be read, since its files are live"
    );
}

/// Freezes the write times the fixture recorded and moves the clock past the
/// default verification threshold, so everything written so far lists as old.
fn age_past_verification_threshold(fixture: &MockDatasetFixture) {
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("record_file_time");
    MockClock::advance_system_time(Duration::from_secs(
        (UNVERIFIED_THRESHOLD_DAYS as u64 + 1) * 86_400,
    ));
}

fn opened_below(read: &Mutex<HashSet<u64>>, cutoff: u64) -> Vec<u64> {
    let mut opened: Vec<u64> = read
        .lock()
        .unwrap()
        .iter()
        .copied()
        .filter(|v| *v < cutoff)
        .collect();
    opened.sort_unstable();
    opened
}

#[tokio::test]
async fn old_expired_manifests_are_not_read_and_remove_the_same_files() {
    // A manifest written before the verification threshold references only files
    // written before it, which the delete phase removes by age once nothing retained
    // references them. Reading it adds proof that changes no verdict. The control run
    // raises the threshold past every write, so each expired manifest is read and
    // every deletion rests on that proof instead.
    let skipping = fixture_with_versions(6).await;
    let cutoff = skipping.open().await.unwrap().manifest.version - 2;
    age_past_verification_threshold(&skipping);
    let read = record_manifest_reads(&skipping);
    let skipped = skipping
        .run_cleanup_with_policy(expire_below(cutoff, false))
        .await
        .unwrap();
    assert_eq!(opened_below(&read, cutoff), Vec::<u64>::new());

    let reading = fixture_with_versions(6).await;
    age_past_verification_threshold(&reading);
    let read = record_manifest_reads(&reading);
    let read_all = reading
        .open()
        .await
        .unwrap()
        .cleanup(expire_below(cutoff, false))
        .with_unverified_min_age(Duration::from_secs(30 * 86_400))
        .execute()
        .await
        .unwrap();
    assert_eq!(opened_below(&read, cutoff), (1..cutoff).collect::<Vec<_>>());

    assert_gt!(
        read_all.old_versions,
        0,
        "the comparison must not be vacuous"
    );
    assert_gt!(read_all.data_files_removed, 0);
    assert_eq!(skipped.old_versions, read_all.old_versions);
    assert_eq!(skipped.data_files_removed, read_all.data_files_removed);
    assert_eq!(
        skipped.transaction_files_removed,
        read_all.transaction_files_removed
    );
}

#[tokio::test]
async fn old_manifests_are_read_when_write_time_cannot_prove_expiry() {
    // Write time stands in for evidence only once a version policy has already
    // decided the version expires. A timestamp policy compares the commit time
    // inside the manifest, which a copied object's write time does not bound.
    let fixture = fixture_with_versions(4).await;
    age_past_verification_threshold(&fixture);
    let read = record_manifest_reads(&fixture);
    let removed = fixture
        .run_cleanup_with_policy(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now())
                .build(),
        )
        .await
        .unwrap();
    assert_eq!(removed.old_versions, 3);
    assert_eq!(opened_below(&read, 4), vec![1, 2, 3]);
}

#[tokio::test]
async fn the_fast_path_reads_old_expired_manifests() {
    // The fast path deletes data files only on proof from expired manifests, so a
    // skip there would leave every one of them behind.
    let fixture = fixture_with_versions(4).await;
    age_past_verification_threshold(&fixture);
    let read = record_manifest_reads(&fixture);
    let removed = fixture
        .open()
        .await
        .unwrap()
        .cleanup(expire_below(4, false))
        .fast_path(true)
        .execute()
        .await
        .unwrap();
    assert_eq!(opened_below(&read, 4), vec![1, 2, 3]);
    assert_gt!(removed.data_files_removed, 0);
}

#[tokio::test]
async fn a_young_file_of_a_skipped_manifest_waits_for_the_age_rule() {
    // A copy or migration can leave a manifest object older than a file it names.
    // Skipping that manifest drops the proof the file needed to go now, so the file
    // is kept until it is old enough to delete unverified. The skip can delay a
    // deletion but never make one early.
    let fixture = fixture_with_versions(2).await;
    let dataset = fixture.open().await.unwrap();
    let first = dataset.checkout_version(1).await.unwrap();
    let first_manifest = first.manifest_location().path.clone();
    let first_data_file = first.get_fragments()[0].metadata().files[0].path.clone();
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("record_file_time");
    fixture
        .mock_store
        .last_modified_times
        .lock()
        .unwrap()
        .insert(
            first_manifest,
            utc_now() - TimeDelta::days(UNVERIFIED_THRESHOLD_DAYS + 1),
        );

    let read = record_manifest_reads(&fixture);
    let removed = fixture
        .run_cleanup_with_policy(expire_below(2, false))
        .await
        .unwrap();
    assert_eq!(opened_below(&read, 2), Vec::<u64>::new());
    assert_eq!(removed.old_versions, 1);
    assert_eq!(removed.data_files_removed, 0);
    assert!(
        dataset
            .table_state
            .storage
            .exists(&dataset.data_dir().join(first_data_file.as_str()))
            .await
            .unwrap()
    );

    age_past_verification_threshold(&fixture);
    let removed = fixture
        .run_cleanup_with_policy(expire_below(2, false))
        .await
        .unwrap();
    assert_eq!(removed.data_files_removed, 1);
}

#[rstest]
#[case::unknown_write_time(None, true)]
#[case::written_at_threshold(Some(0), true)]
#[case::written_before_threshold(Some(-1), false)]
#[tokio::test]
async fn only_a_write_time_before_the_threshold_replaces_the_read(
    #[case] written_days_from_threshold: Option<i64>,
    #[case] read_expected: bool,
) {
    // A location resolved without a listing carries no write time, so nothing
    // shows its files are old and the manifest must be read for proof.
    let fixture = fixture_with_versions(2).await;
    let dataset = fixture.open().await.unwrap();
    let threshold = utc_now();
    let mut location = dataset
        .checkout_version(1)
        .await
        .unwrap()
        .manifest_location()
        .clone();
    location.last_modified =
        written_days_from_threshold.map(|days| threshold + TimeDelta::days(days));
    let task = CleanupTask::new(
        &dataset.cleanup(expire_below(2, false)),
        CleanupAction::Execute,
    )
    .unwrap();
    let inspection = Mutex::new(CleanupInspection::default());

    let read = record_manifest_reads(&fixture);
    task.process_manifest_file(
        location,
        &inspection,
        &legacy_expiry(&task),
        Some(threshold),
        false,
    )
    .await
    .unwrap();

    assert_eq!(read.lock().unwrap().contains(&1), read_expected);
    let inspection = inspection.into_inner().unwrap();
    assert_eq!(inspection.old_manifests.len(), 1);
    assert_eq!(
        inspection.verified_files.data_paths.is_empty(),
        !read_expected
    );
}

#[tokio::test]
async fn thinning_reads_old_manifests_alongside_a_version_rule() {
    // A thinning bucket picks its survivor by the commit time inside each
    // manifest, so a version rule alongside it no longer proves expiry alone.
    // Thinning only reaches commits two days older than the latest one.
    let fixture = fixture_with_versions(3).await;
    MockClock::advance_system_time(MIN_THINNING_AGE + Duration::from_secs(86_400));
    fixture.overwrite_some_data().await.unwrap();
    age_past_verification_threshold(&fixture);
    let read = record_manifest_reads(&fixture);
    let removed = fixture
        .open()
        .await
        .unwrap()
        .cleanup(expire_below(4, false))
        .with_keep_one(Duration::from_secs(86_400), MIN_THINNING_AGE)
        .unwrap()
        .execute()
        .await
        .unwrap();
    // The day's bucket keeps its newest eligible version, 3.
    assert_eq!(removed.old_versions, 2);
    assert_eq!(opened_below(&read, 4), vec![1, 2, 3]);
}

#[tokio::test]
async fn managed_blob_tables_read_old_expired_manifests() -> Result<()> {
    // Managed payloads are protected through what each manifest names, which the
    // listing cannot supply, so a table with managed blobs reads every manifest.
    let fixture = MockDatasetFixture::try_new()?;
    let batch = managed_blob_batch();
    let reader = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    fixture.create_with_data(reader()).await?;
    fixture.overwrite_data(reader()).await?;
    fixture.overwrite_data(reader()).await?;
    assert!(fixture.open().await?.manifest.has_managed_blobs());
    age_past_verification_threshold(&fixture);

    let read = record_manifest_reads(&fixture);
    let removed = fixture
        .run_cleanup_with_policy(expire_below(3, false))
        .await?;
    assert_eq!(removed.old_versions, 2);
    assert_eq!(opened_below(&read, 3), vec![1, 2]);
    Ok(())
}

/// Cleanup retires the store record of every manifest it removes, one
/// whose object was already gone included, so store-backed history
/// matches what is on disk.
#[tokio::test]
async fn test_cleanup_forgets_removed_versions_in_the_external_store() {
    use crate::dataset::{InsertBuilder, WriteDestination};
    use lance_table::io::commit::CommitHandler;
    use lance_table::io::commit::external_manifest::{
        ExternalManifestCommitHandler, ExternalManifestStore,
    };

    let store = Arc::new(IdentifiedStore::default());
    let handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: store.clone(),
    });
    let uri = TempStrDir::default();
    let batch = || arrow_array::record_batch!(("i", Int32, [1, 2, 3])).unwrap();
    let mut dataset = InsertBuilder::new(uri.as_str())
        .with_params(&WriteParams {
            commit_handler: Some(handler.clone()),
            ..Default::default()
        })
        .execute(vec![batch()])
        .await
        .unwrap();
    for _ in 0..2 {
        dataset = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset)))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                commit_handler: Some(handler.clone()),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
    }
    assert_eq!(dataset.count_versions().await.unwrap(), 3);

    // Model an identity-aware store whose final record points at a
    // staging-shaped path. An unrecorded path with the same shape is an
    // orphan.
    let canonical_current_manifest = Path::parse(store.get("", 3).await.unwrap()).unwrap();
    let current_manifest =
        Path::parse(format!("{}-{}", canonical_current_manifest, Uuid::new_v4())).unwrap();
    dataset
        .table_state
        .storage
        .copy(&canonical_current_manifest, &current_manifest)
        .await
        .unwrap();
    dataset
        .table_state
        .storage
        .delete(&canonical_current_manifest)
        .await
        .unwrap();
    let current_manifest_size = dataset
        .table_state
        .storage
        .size(&current_manifest)
        .await
        .unwrap();
    store
        .put_if_exists(
            "",
            3,
            current_manifest.as_ref(),
            current_manifest_size,
            None,
        )
        .await
        .unwrap();
    assert!(
        staging_manifest_version(&remove_prefix(&current_manifest, &dataset.table_state.base))
            .is_some()
    );
    let orphan_manifest = dataset
        .versions_dir()
        .join(format!("999.manifest-{}", Uuid::new_v4()));
    dataset
        .table_state
        .storage
        .put(&orphan_manifest, b"orphan")
        .await
        .unwrap();

    // Version 1's object is already gone, as after a cleanup that stopped
    // before retiring records.
    let v1 = Path::parse(store.get("", 1).await.unwrap()).unwrap();
    dataset.table_state.storage.delete(&v1).await.unwrap();

    cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .before_timestamp(chrono::Utc::now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();

    assert!(
        dataset
            .table_state
            .storage
            .exists(&current_manifest)
            .await
            .unwrap()
    );
    assert!(
        !dataset
            .table_state
            .storage
            .exists(&orphan_manifest)
            .await
            .unwrap()
    );

    let mut remaining: Vec<u64> = store.rows.lock().unwrap().keys().copied().collect();
    remaining.sort();
    assert_eq!(remaining, vec![3]);
    assert_eq!(dataset.count_versions().await.unwrap(), 1);
    assert_eq!(dataset.versions().await.unwrap().len(), 1);
}

/// A manifest whose delete fails keeps its store record. A record outliving its
/// manifest is retired by the next cleanup; a manifest outliving its record is a
/// version nothing can find again.
#[rstest]
#[tokio::test]
async fn test_a_manifest_that_fails_to_delete_keeps_its_record(
    #[values(false, true)] expire_only: bool,
) {
    use crate::dataset::expire::{ExpireVersionsPolicyBuilder, expire_versions};
    use crate::dataset::{InsertBuilder, WriteDestination};
    use lance_table::io::commit::CommitHandler;
    use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;

    let store = Arc::new(IdentifiedStore::default());
    let handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: store.clone(),
    });
    let mock_store = Arc::new(MockStorage::new());
    let os_params = StorageParams {
        backend_wrappers: vec![mock_store.clone()],
        ..Default::default()
    };
    let uri = TempStrDir::default();
    let batch = || arrow_array::record_batch!(("i", Int32, [1, 2, 3])).unwrap();
    let params = |mode| WriteParams {
        mode,
        commit_handler: Some(handler.clone()),
        store_params: Some(os_params.clone()),
        ..Default::default()
    };
    let mut dataset = InsertBuilder::new(uri.as_str())
        .with_params(&params(WriteMode::Create))
        .execute(vec![batch()])
        .await
        .unwrap();
    for _ in 0..2 {
        dataset = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset)))
            .with_params(&params(WriteMode::Append))
            .execute(vec![batch()])
            .await
            .unwrap();
    }
    assert_eq!(dataset.count_versions().await.unwrap(), 3);

    mock_store.policy.lock().unwrap().set_before_policy(
        "block_delete_manifest",
        Arc::new(|op: &str, path: &Path| -> Result<()> {
            if op.contains("delete") && path.extension() == Some("manifest") {
                Err(Error::internal("Delete manifest blocked".to_string()))
            } else {
                Ok(())
            }
        }),
    );

    if expire_only {
        let policy = ExpireVersionsPolicyBuilder::default()
            .before_version(u64::MAX)
            .build();
        let stats = expire_versions(&dataset, policy).await.unwrap();
        assert_eq!(stats.failed_deletes, 2);
        assert_eq!(stats.versions_removed, 0);
    } else {
        let stats = cleanup_old_versions(
            &dataset,
            CleanupPolicyBuilder::default()
                .before_timestamp(chrono::Utc::now())
                .build(),
        )
        .await
        .expect("a blocked manifest delete must not fail the sweep");

        assert!(
            stats.failed_deletes > 0,
            "the blocked manifests are counted"
        );
        assert_eq!(
            stats.old_versions, 0,
            "a manifest still on disk is not a removed version"
        );
    }
    // Every record survives, because every manifest survives.
    let mut remaining: Vec<u64> = store.rows.lock().unwrap().keys().copied().collect();
    remaining.sort();
    assert_eq!(remaining, vec![1, 2, 3]);
}
