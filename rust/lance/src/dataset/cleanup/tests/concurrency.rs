// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[derive(Debug, Default)]
struct SweepListingActivity {
    data_pending: AtomicUsize,
    transactions_pending: AtomicUsize,
    overlapped: AtomicBool,
}

struct PendingListing<'a>(&'a AtomicUsize);

impl Drop for PendingListing<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone)]
struct SweepListingProbe {
    data_dir: Path,
    transactions_dir: Path,
    activity: Arc<SweepListingActivity>,
}

impl BackendWrapper for SweepListingProbe {
    fn wrap(
        &self,
        _storage_prefix: &str,
        inner: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(SweepListingStore {
            inner,
            probe: self.clone(),
        })
    }
}

#[derive(Debug)]
struct SweepListingStore {
    inner: Arc<dyn StorageBackend>,
    probe: SweepListingProbe,
}

impl std::fmt::Display for SweepListingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SweepListingStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for SweepListingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> StorageResult<PutResult> {
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> StorageResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        let listing = self.inner.list(prefix);
        // These prefixes identify the sweep and exclude manifest discovery under `_versions`.
        let is_data = prefix == Some(&self.probe.data_dir);
        if !is_data && prefix != Some(&self.probe.transactions_dir) {
            return listing;
        }

        let activity = Arc::clone(&self.probe.activity);
        stream::once(async move {
            let (pending, other_pending) = if is_data {
                (&activity.data_pending, &activity.transactions_pending)
            } else {
                (&activity.transactions_pending, &activity.data_pending)
            };
            pending.fetch_add(1, Ordering::SeqCst);
            let _pending = PendingListing(pending);
            if other_pending.load(Ordering::SeqCst) > 0 {
                activity.overlapped.store(true, Ordering::SeqCst);
            }
            // Start on first poll and model a pending first response using Tokio's paused clock.
            tokio::time::sleep(Duration::from_millis(1)).await;
            listing
        })
        .flatten()
        .boxed()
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

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StorageResult<()> {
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

#[tokio::test(start_paused = true)]
async fn managed_subtree_listings_overlap() {
    let batch = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let dataset = InsertBuilder::new("memory://")
        .execute(vec![batch])
        .await
        .unwrap();

    let activity = Arc::new(SweepListingActivity::default());
    let probe: Arc<dyn BackendWrapper> = Arc::new(SweepListingProbe {
        data_dir: dataset.data_dir(),
        transactions_dir: dataset.transactions_dir(),
        activity: Arc::clone(&activity),
    });
    let dataset = dataset.with_backend_wrappers([probe]);
    dataset
        .cleanup(CleanupPolicyBuilder::default().build())
        .explain()
        .await
        .unwrap();

    assert!(
        activity.overlapped.load(Ordering::SeqCst),
        "the cleanup sweep should have data and transaction listings pending at the same time"
    );
}

#[rstest]
#[case::default(None, false)]
#[case::serial(Some(1), false)]
#[case::override_default(Some(4), false)]
#[case::auto_config(Some(4), true)]
#[tokio::test]
async fn test_delete_concurrency(#[case] concurrency: Option<usize>, #[case] auto_config: bool) {
    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 2.into())
    };
    let delete_latency = Duration::from_secs(1);
    let mut dataset = Dataset::write(
        data(),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            store_params: Some(StorageParams {
                // Exercise explicit windows both below and above the store default.
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(MockStorage {
                    delete_latency,
                    ..MockStorage::new()
                })],
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(data(), None).await.unwrap();
    dataset = Dataset::write(
        data(),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(dataset.table_state.storage.io_parallelism(), 2);
    tokio::time::pause();
    let policy = CleanupPolicy {
        // Keep the pre-existing exhaustive literal source-compatible.
        before_timestamp: None,
        before_version: Some(dataset.version().version),
        versions: None,
        delete_unverified: true,
        error_if_tagged_old_versions: true,
        clean_referenced_branches: false,
        delete_rate_limit: None,
    };
    let operation = if auto_config {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.config.extend([
            ("lance.auto_cleanup.interval".into(), "0".into()),
            ("lance.auto_cleanup.retain_versions".into(), "1".into()),
            ("lance.auto_cleanup.delete_concurrency".into(), "4".into()),
        ]);
        let operation = build_cleanup_operation(&dataset, &manifest, false)
            .await
            .unwrap()
            .unwrap();
        for value in ["0", "abc"] {
            manifest
                .config
                .insert("lance.auto_cleanup.delete_concurrency".into(), value.into());
            let error = build_cleanup_operation(&dataset, &manifest, false)
                .await
                .err()
                .unwrap();
            if value == "0" {
                assert!(matches!(error, Error::InvalidInput { .. }));
            } else {
                assert!(matches!(error, Error::Cleanup { .. }));
            }
            assert_contains!(error.to_string(), "delete_concurrency");
            assert_contains!(error.to_string(), value);
        }
        operation
    } else {
        let operation = dataset.cleanup(policy);
        match concurrency {
            Some(value) => operation.with_delete_concurrency(value).unwrap(),
            None => operation,
        }
    };
    let explanation = operation.explain().await.unwrap();
    let window = concurrency.unwrap_or_else(|| dataset.table_state.storage.io_parallelism());
    let candidate_count = explanation.candidate_files.len();
    if concurrency.is_some() {
        assert!(candidate_count >= window);
    }
    // This fixture has no payloads. Manifest deletes start in a fresh window
    // even if the last descriptor batch did not fill every slot.
    let manifests = explanation
        .candidate_files
        .iter()
        .filter(|file| file.kind == CleanupFileKind::Manifest)
        .count();
    let windows = (candidate_count - manifests).div_ceil(window) + manifests.div_ceil(window);
    let expected_duration = delete_latency * windows as u32;
    let start = tokio::time::Instant::now();
    let stats = operation.execute().await.unwrap();
    let elapsed = start.elapsed();
    assert_eq!(stats.old_versions, 2);
    assert_eq!(stats, explanation.stats);
    assert!(stats.data_files_removed > 0);
    // Bound both sides so serial execution and an ignored override cannot pass.
    assert!(elapsed >= expected_duration);
    assert!(elapsed < expected_duration + Duration::from_millis(50));
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn cleanup_deletes_a_large_orphan_sweep() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let dataset = fixture.open().await.unwrap();
    let data_dir = dataset.data_dir();
    for index in 0..200 {
        let orphan = data_dir.clone().join(format!("orphan-{index:03}.lance"));
        dataset
            .table_state
            .storage
            .put(&orphan, &[0u8; 64])
            .await
            .unwrap();
    }
    drop(dataset);

    let removed = fixture
        .run_cleanup_with_override(
            utc_now() + TimeDelta::try_days(1).unwrap(),
            Some(true),
            None,
        )
        .await
        .unwrap();

    // Enough unverified files to take the bulk-delete path.
    assert_eq!(removed.data_files_removed, 200);
    assert_eq!(removed.failed_deletes, 0);
}

#[tokio::test]
async fn bulk_cleanup_removes_local_staging_files() {
    // A local staging name is hidden from listing and rejected by the local backend,
    // so once a sweep has enough candidates to take the bulk path the store must still
    // unlink each staging file, and cleanup must count it as removed.
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let data_dir = std::path::Path::new(fixture.tmpdir.as_str())
        .join("my_db")
        .join("data");
    let staging_count = BULK_DELETE_MIN_FILES + 20;
    let staging_bytes = 7u64;
    for index in 0..staging_count {
        std::fs::write(
            data_dir.join(format!("part-{index:03}#{index}")),
            vec![0u8; staging_bytes as usize],
        )
        .unwrap();
    }

    let removed = fixture
        .run_cleanup_with_override(
            utc_now() + TimeDelta::try_days(1).unwrap(),
            Some(true),
            None,
        )
        .await
        .unwrap();

    assert_eq!(removed.data_files_removed as usize, staging_count);
    assert_eq!(removed.failed_deletes, 0);
    assert_eq!(
        removed.bytes_removed,
        staging_bytes * staging_count as u64,
        "every staging file's bytes must count as removed"
    );
    for index in 0..staging_count {
        let name = format!("part-{index:03}#{index}");
        assert!(!data_dir.join(&name).exists(), "{name} survived cleanup");
    }
}

#[tokio::test]
async fn bulk_delete_counts_one_semaphore_unit_per_request() {
    // The delete semaphore admits one operation: a single manifest delete or one bulk
    // request. Charging one unit per path would make this sweep take a thousand
    // windows; charging one unit per request keeps it to the chunk shape.
    let observations = Arc::new(BulkDeleteObservations::new());
    let delete_latency = Duration::from_secs(1);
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
                    latency: delete_latency,
                })],
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let data_dir = dataset.data_dir();
    // Three bulk requests: the chunk is `concurrency * BULK_DELETE_BATCH_FILES` paths,
    // so two requests run in one window and the trailing one in a second window.
    let orphan_count = 2 * BULK_DELETE_BATCH_FILES + BULK_DELETE_MIN_FILES;
    for index in 0..orphan_count {
        let orphan = data_dir.clone().join(format!("orphan-{index:04}.lance"));
        dataset
            .table_state
            .storage
            .put(&orphan, &[0u8; 64])
            .await
            .unwrap();
    }

    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now() + TimeDelta::try_days(1).unwrap())
        .delete_unverified(true)
        .build();
    let window = 2;
    tokio::time::pause();
    let start = tokio::time::Instant::now();
    let stats = dataset
        .cleanup(policy)
        .with_delete_concurrency(window)
        .unwrap()
        .execute()
        .await
        .unwrap();
    let elapsed = start.elapsed();

    assert_eq!(stats.data_files_removed as usize, orphan_count);
    assert_eq!(stats.failed_deletes, 0);
    let mut sizes = observations.batch_sizes();
    sizes.sort_unstable();
    assert_eq!(
        sizes,
        vec![
            BULK_DELETE_MIN_FILES,
            BULK_DELETE_BATCH_FILES,
            BULK_DELETE_BATCH_FILES
        ],
        "the sweep must be split into full bulk requests plus a remainder"
    );
    let expected = 2 * delete_latency;
    assert!(
        elapsed >= expected,
        "elapsed {elapsed:?} below {expected:?}"
    );
    assert!(
        elapsed < expected + Duration::from_millis(50),
        "elapsed {elapsed:?} exceeded two windows of {expected:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn bulk_delete_rate_limit_admits_each_path() {
    // The rate budget is per path even when a request carries the whole batch, so a
    // bulk sweep cannot exceed the configured path rate.
    let observations = Arc::new(BulkDeleteObservations::new());
    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 2.into())
    };
    let uri = format!("memory://{}", Uuid::new_v4());
    let dataset = Dataset::write(
        data(),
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
    let data_dir = dataset.data_dir();
    let orphan_count = BULK_DELETE_MIN_FILES + 50;
    for index in 0..orphan_count {
        let orphan = data_dir.clone().join(format!("orphan-{index:03}.lance"));
        dataset
            .table_state
            .storage
            .put(&orphan, &[0u8; 64])
            .await
            .unwrap();
    }

    let rate = 200;
    let interval = calculate_duration(rate);
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now() + TimeDelta::try_days(1).unwrap())
        .delete_unverified(true)
        .build();
    let start = tokio::time::Instant::now();
    let stats = dataset
        .cleanup(policy)
        .with_delete_concurrency(2)
        .unwrap()
        .with_delete_rate_limit(rate)
        .unwrap()
        .execute()
        .await
        .unwrap();
    let elapsed = start.elapsed();

    assert_eq!(stats.data_files_removed as usize, orphan_count);
    assert_eq!(observations.batch_sizes(), vec![orphan_count]);
    // The first permit is immediate, so the sweep costs one interval per remaining
    // path. A request-level budget would instead take a single interval.
    let expected = interval * (orphan_count - 1) as u32;
    assert!(
        elapsed >= expected,
        "elapsed {elapsed:?} below {expected:?}"
    );
    assert!(
        elapsed < expected + Duration::from_millis(50),
        "elapsed {elapsed:?} admitted paths faster than one per interval"
    );
}

#[rstest]
#[case::zero(0)]
#[case::above_limit(tokio::sync::Semaphore::MAX_PERMITS + 1)]
fn test_invalid_delete_concurrency(#[case] value: usize) {
    let error = validate_delete_concurrency(value).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), "delete_concurrency");
    assert_contains!(error.to_string(), value.to_string());
}

#[rstest]
#[case::large(1_000_000)]
#[case::max(tokio::sync::Semaphore::MAX_PERMITS)]
#[tokio::test]
async fn test_cleanup_with_large_delete_concurrency(#[case] concurrency: usize) {
    let test_dir = TempStrDir::default();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let dataset = InsertBuilder::new(test_dir.as_str())
        .execute(vec![rows.clone()])
        .await
        .unwrap();
    let dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        })
        .execute(vec![rows])
        .await
        .unwrap();

    let stats = dataset
        .cleanup(
            CleanupPolicyBuilder::default()
                .versions(vec![1])
                .unwrap()
                .build(),
        )
        .with_delete_concurrency(concurrency)
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(stats.old_versions, 1);
    assert_eq!(stats.failed_deletes, 0);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
}

#[test]
fn test_calculate_duration() {
    // One permit is one delete request, so the interval is the reciprocal of the
    // configured rate. Scaling by a bulk-delete batch size here would let the
    // limiter issue batch_size times the rate the caller asked for: at 100
    // requests/s an S3 multiplier of 1,000 would give 10us instead of 10ms.
    assert_eq!(calculate_duration(100), Duration::from_millis(10));
    assert_eq!(calculate_duration(1_000), Duration::from_millis(1));
    assert_eq!(calculate_duration(1), Duration::from_secs(1));

    // Edge case: rate too small is clamped to 1.
    assert_eq!(calculate_duration(0), calculate_duration(1));

    // Edge case: a rate finer than 1ns is clamped to 1ns.
    assert_eq!(calculate_duration(2_000_000_000), Duration::from_nanos(1));
}

#[tokio::test]
async fn cascaded_cleanup_protects_child_during_delete() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let mut parent = f.load().await?;
    let mut deleting_client = parent.clone();
    let mut child = f.create_branch_and_load(&mut parent, "fork", 1u64).await?;
    child
        .update_config([
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.retain_versions", "1"),
        ])
        .await?;
    child.append(some_batch(), None).await?;
    parent.append(some_batch(), None).await?;

    let child_base = child.table_state.base.clone();
    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
    let (resume_tx, resume_rx) = std::sync::mpsc::sync_channel(1);
    let resume_rx = Mutex::new(resume_rx);
    let paused = Arc::new(AtomicBool::new(false));
    let pause_once = paused.clone();
    let pause_store = MockStorage::new();
    pause_store.policy.lock().unwrap().set_before_policy(
        "pause_cascaded_manifest_delete",
        Arc::new(move |operation, path| {
            if operation == "delete"
                && path.prefix_matches(&child_base)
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
    let mut store = parent.table_state.storage.as_ref().clone();
    store.apply_wrapper(&pause_store);
    let store = Arc::new(store);
    parent.table_state.storage = store.clone();
    parent.refs.rebind(store, parent.commit_handler());
    let policy = CleanupPolicy {
        clean_referenced_branches: true,
        ..expire_below(parent.version_id(), false)
    };
    let cleanup_thread = std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move { parent.cleanup(policy).execute().await })
    });

    started_rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let delete_result = deleting_client.delete_branch("fork").await;
    resume_tx.send(()).unwrap();
    let cleanup_result = cleanup_thread.join().unwrap();
    assert!(
        matches!(delete_result, Err(Error::RefConflict { .. })),
        "cascaded branch deletion during cleanup returned {delete_result:?}"
    );
    assert!(cleanup_result?.old_versions > 0);
    deleting_client.delete_branch("fork").await?;
    Ok(())
}

#[rstest]
#[case::single(None, Some(1), false, None, false)]
#[case::single_unlimited(None, None, false, None, false)]
#[case::cascade_missing(Some(1), None, true, None, false)]
#[case::cascade_different(Some(100), Some(1), true, Some("100"), false)]
#[case::cascade_unlimited(None, None, true, Some("1"), false)]
#[case::cascade_invalid(Some(1), None, true, Some("invalid"), false)]
#[case::cascade_zero(Some(1), None, true, Some("0"), false)]
#[case::cascade_unlimited_invalid(None, None, true, Some("invalid"), false)]
#[case::standalone(Some(1), None, false, None, true)]
#[case::standalone_unlimited(None, None, false, None, true)]
#[tokio::test(start_paused = true)]
async fn test_cleanup_with_rate_limit(
    #[case] rate: Option<u64>,
    #[case] operation_rate: Option<u64>,
    #[case] clean_referenced_branches: bool,
    #[case] child_rate: Option<&str>,
    #[case] standalone: bool,
) {
    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 1.into())
    };
    let concurrency = 2;
    let delete_latency = if clean_referenced_branches && rate.is_none() {
        Duration::from_secs(1)
    } else {
        Duration::ZERO
    };
    let mock_store = Arc::new(MockStorage {
        delete_latency,
        ..MockStorage::new()
    });
    let mut parent = Dataset::write(
        data(),
        "memory://cleanup",
        Some(WriteParams {
            store_params: Some(StorageParams {
                backend_wrappers: vec![mock_store.clone()],
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut children = Vec::new();
    // Cover sequential siblings and independently scheduled branch chains.
    let branches: &[&str] = if clean_referenced_branches {
        &["first", "sibling", "second", "disabled"]
    } else {
        &[]
    };
    for &name in branches {
        let mut child = parent
            .create_branch(name, (None, None), None)
            .await
            .unwrap();
        let mut updates = vec![("lance.auto_cleanup.retain_versions", "1")];
        if name != "disabled" {
            updates.push(("lance.auto_cleanup.interval", "1"));
        }
        updates.push(("lance.auto_cleanup.delete_concurrency", "invalid"));
        if let Some(value) = child_rate {
            updates.push(("lance.auto_cleanup.delete_rate_limit", value));
        }
        child.update_config(updates).await.unwrap();
        for _ in 0..2 {
            child = Dataset::write(
                data(),
                Arc::new(child),
                Some(WriteParams {
                    mode: WriteMode::Overwrite,
                    max_rows_per_file: 1,
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        }
        assert!(child.get_fragments().len() > 1);
        let versions = child.versions().await.unwrap().len();
        let expected = child.scan().try_into_batch().await.unwrap();
        children.push((child, versions, expected));
        if name != "first" {
            parent.append(data(), None).await.unwrap();
        }
    }
    // These versions are not branch sources, so the parent also has deletions.
    for _ in 0..2 {
        parent.append(data(), None).await.unwrap();
    }
    let mut policy = CleanupPolicyBuilder::default()
        .clean_referenced_branches(clean_referenced_branches)
        .retain_n_versions(&parent, 1)
        .await
        .unwrap()
        .build();
    policy.delete_rate_limit = rate;
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = requests.clone();
    mock_store.policy.lock().unwrap().set_before_policy(
        "record_deletes",
        Arc::new(move |operation, path| {
            let components = path.as_ref().split('/').collect::<Vec<_>>();
            let is_intent = components
                .windows(2)
                .any(|parts| parts == ["_refs", "intents"]);
            if operation == "delete" && !is_intent {
                recorded
                    .lock()
                    .unwrap()
                    .push((path.clone(), tokio::time::Instant::now()));
            }
            Ok(())
        }),
    );
    let mut operation = parent
        .cleanup(policy)
        .with_delete_concurrency(concurrency)
        .unwrap();
    if let Some(rate) = operation_rate {
        operation = operation.with_delete_rate_limit(rate).unwrap();
    }
    let start = tokio::time::Instant::now();
    if matches!(child_rate, Some("invalid" | "0")) {
        let child = parent.checkout_version(("first", None)).await.unwrap();
        let error = build_cleanup_policy(&child, child.manifest.as_ref())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Cleanup { .. }));
        assert_contains!(error.to_string(), "delete_rate_limit");
    }
    let explanation = operation.explain().await.unwrap();
    assert_eq!(start.elapsed(), Duration::ZERO);
    assert!(requests.lock().unwrap().is_empty());
    let stats = if standalone {
        let mut manifest = parent.manifest.as_ref().clone();
        manifest
            .config
            .insert("lance.auto_cleanup.interval".into(), "1".into());
        manifest
            .config
            .insert("lance.auto_cleanup.retain_versions".into(), "1".into());
        if let Some(rate) = rate {
            manifest.config.insert(
                "lance.auto_cleanup.delete_rate_limit".into(),
                rate.to_string(),
            );
        }
        cleanup_cascade_branch(&parent, &manifest)
            .await
            .unwrap()
            .unwrap()
    } else {
        operation.execute().await.unwrap()
    };
    assert_eq!(stats, explanation.stats);
    for (child, previous_versions, expected) in children {
        let deleted = requests
            .lock()
            .unwrap()
            .iter()
            .any(|(path, _)| path.prefix_matches(&child.table_state.base));
        let enabled = child
            .manifest
            .config
            .contains_key("lance.auto_cleanup.interval");
        assert_eq!(deleted, enabled);
        assert_eq!(
            child.versions().await.unwrap().len(),
            if enabled { 1 } else { previous_versions }
        );
        assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
    }
    let requests = requests.lock().unwrap();
    assert!(requests.len() > 2);
    assert!(
        requests
            .iter()
            .any(|(path, _)| path.prefix_matches(&parent.versions_dir()))
    );
    if let Some(rate) = operation_rate.or(rate) {
        let interval = calculate_duration(rate);
        for pair in requests.windows(2) {
            let elapsed = pair[1].1.duration_since(pair[0].1);
            assert!(elapsed >= interval);
            assert!(elapsed < interval + Duration::from_millis(50));
        }
    } else if !delete_latency.is_zero() {
        // The two active lineages must share the window, but still run in parallel.
        assert!(start.elapsed() >= delete_latency * requests.len().div_ceil(concurrency) as u32);
        assert!(start.elapsed() < delete_latency * requests.len() as u32);
    } else {
        assert_eq!(start.elapsed(), Duration::ZERO);
    }
}
