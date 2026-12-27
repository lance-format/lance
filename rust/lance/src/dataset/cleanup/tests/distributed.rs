// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exercise public frames, independent scans, a reordered shuffle and one finalizer.
use super::super::distributed::*;
use super::*;
use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
use std::num::NonZeroU32;

pub(super) struct Fence;
#[async_trait::async_trait]
impl CleanupDeleteFence for Fence {
    async fn check(&self) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct Deletes {
    receipts: Vec<CleanupMergeSummary>,
    payloads: Vec<CleanupDeleteRecord>,
    aux: Vec<CleanupDeleteRecord>,
    manifests: Vec<CleanupDeleteRecord>,
}
pub(super) struct Ready {
    header: CleanupPlanHeader,
    summary: CleanupScanSummary,
    deletes: Deletes,
}
fn input<T: Send + 'static>(items: Vec<T>) -> BoxStream<'static, Result<T>> {
    stream::iter(items.into_iter().rev().map(Ok)).boxed()
}
impl Ready {
    pub(super) async fn execute(
        self,
        ds: &Dataset,
        fence: Arc<dyn CleanupDeleteFence>,
    ) -> Result<CleanupReport> {
        execute_delete_plan(
            ds,
            &self.header,
            &self.summary,
            CleanupDeleteStreams {
                receipts: input(self.deletes.receipts),
                payloads: input(self.deletes.payloads),
                descriptors_and_aux: input(self.deletes.aux),
                manifests: input(self.deletes.manifests),
            },
            fence,
        )
        .await
    }
}
const PARTITIONS: u32 = 7;
fn partitions() -> NonZeroU32 {
    NonZeroU32::new(PARTITIONS).unwrap()
}

#[derive(Clone)]
pub(super) struct Inventory {
    pub(super) watermark: DateTime<Utc>,
    pub(super) entries: Vec<InventoryEntry>,
    pub(super) fail: bool,
}
impl InventoryStream for Inventory {
    fn completion_watermark(&self) -> DateTime<Utc> {
        self.watermark
    }
    fn into_stream(self: Box<Self>) -> BoxStream<'static, Result<InventoryEntry>> {
        stream::iter(
            self.entries
                .into_iter()
                .map(Ok)
                .chain(self.fail.then(|| Err(Error::io("late inventory failure")))),
        )
        .boxed()
    }
}
pub(super) async fn prepare(
    op: &CleanupOperation<'_>,
    inventory: Option<Inventory>,
) -> Result<Ready> {
    let layout = inventory.as_ref().map(|i| InventoryLayout {
        shards: NonZeroU32::new(3).unwrap(),
        completion_watermark: i.watermark,
    });
    let plan = op.plan_distributed(partitions(), layout).await?;
    prepare_scans(op, inventory, &plan).await
}

async fn prepare_scans(
    op: &CleanupOperation<'_>,
    inventory: Option<Inventory>,
    plan: &DistributedCleanupPlan,
) -> Result<Ready> {
    let header = CleanupPlanHeader::decode(&plan.header().encode()?)?;
    assert_eq!(header.read_version(), op.dataset.version_id());
    let mut controls = Vec::new();
    let mut groups: Vec<Vec<CleanupRecord>> = vec![vec![]; PARTITIONS as usize];
    let workers = [op.dataset.clone(), op.dataset.clone(), op.dataset.clone()];
    let mut tasks = plan
        .work()
        .enumerate()
        .map(|(i, work)| {
            let worker = &workers[i % 3];
            let header = &header;
            let inventory = &inventory;
            async move {
                let work = CleanupWork::decode(header, &work?.encode()?)?;
                let shard = work.inventory_shard().map(|n| {
                    let source = inventory.as_ref().unwrap();
                    Box::new(Inventory {
                        watermark: source.watermark,
                        entries: source
                            .entries
                            .iter()
                            .skip(n as usize)
                            .step_by(3)
                            .cloned()
                            .collect(),
                        fail: source.fail && n == 2,
                    }) as Box<dyn InventoryStream>
                });
                scan_partition(worker, header, work, shard)
                    .try_collect::<Vec<_>>()
                    .await
            }
        })
        .buffer_unordered(3);
    while let Some(records) = tasks.try_next().await? {
        for record in records {
            let part = record.partition(&header)?;
            assert_eq!(part.is_some(), record.partition_key().is_some());
            let decoded = CleanupRecord::decode(&header, part, &record.encode()?)?;
            match part {
                None => controls.push(decoded),
                Some(p) => groups[p as usize].push(decoded),
            }
        }
    }
    drop(tasks);
    let summary = plan.finish_scan(input(controls)).await?;
    let summary = CleanupScanSummary::decode(&header, &summary.encode()?)?;
    let mut deletes = Deletes::default();
    for (partition, group) in groups.into_iter().enumerate() {
        let mut merged = merge_partition(
            &header,
            &summary,
            partition as u32,
            op.payload_merge,
            input(group),
        );
        while let Some(output) = merged.try_next().await? {
            let record = match output {
                CleanupMergeOutput::Complete(receipt) => {
                    let receipt = CleanupMergeSummary::decode(&header, &receipt.encode()?)?;
                    assert_eq!(receipt.partition(), partition as u32);
                    deletes.receipts.push(receipt);
                    continue;
                }
                CleanupMergeOutput::Delete(record) => record,
            };
            let record = CleanupDeleteRecord::decode(&header, &record.encode()?)?;
            match record.stage() {
                DeleteStage::Payloads => deletes.payloads.push(record),
                DeleteStage::DescriptorsAndAux => deletes.aux.push(record),
                DeleteStage::Manifests => deletes.manifests.push(record),
            }
        }
    }
    Ok(Ready {
        header,
        summary,
        deletes,
    })
}

// Replay exactly the same history, including random filenames and manifest sizes.
async fn parity(
    op: CleanupOperation<'_>,
    inventory: Option<Inventory>,
    no_lists: Option<&MockDatasetFixture>,
) -> Result<CleanupReport> {
    let dataset = op.dataset;
    let store = &dataset.table_state.storage;
    let files = || {
        store
            .list(Some(&dataset.table_state.base))
            .map_ok(|m| m.location)
            .try_collect::<BTreeSet<_>>()
    };
    let before = files().await?;
    let mut saved = Vec::new();
    for path in &before {
        saved.push((path.clone(), store.read_one_all(path).await?));
    }
    store.io_stats_incremental();
    let actual = prepare(&op, inventory.clone())
        .await?
        .execute(dataset, Arc::new(Fence))
        .await?;
    if let Some(fixture) = no_lists {
        fixture.assert_no_data_lists(dataset);
    }
    let after = files().await?;
    for (path, bytes) in saved {
        if !after.contains(&path) {
            store.put(&path, &bytes).await?;
        }
    }
    let op = match inventory {
        Some(i) => op.with_inventory(Box::new(i)),
        None => op,
    };
    let expected = op.execute_with_report().await?;
    assert_eq!(actual, expected);
    assert_eq!(after, files().await?);
    Ok(actual)
}

#[tokio::test]
async fn multi_fragment_and_auxiliary_files() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.append_some_data().await?;
    f.delete_data("_rowid < 20").await?;
    f.overwrite_some_data().await?;
    let ds = f.load().await?;
    let store = &ds.table_state.storage;
    for path in [
        ds.data_dir().join("orphan.lance"),
        ds.indices_dir().join("expired").join("index.idx"),
        ds.deletions_dir().join("old.bin"),
        ds.table_state
            .base
            .clone()
            .join("_fri")
            .join("map")
            .join("part.lance"),
    ] {
        store.put(&path, b"orphan").await?;
    }
    let report = parity(
        ds.cleanup(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now() + TimeDelta::seconds(1))
                .delete_unverified(true)
                .build(),
        ),
        None,
        None,
    )
    .await?;
    assert_eq!(report.stats.old_versions, 3);
    assert!(
        report.stats.data_files_removed >= 3
            && report.stats.index_files_removed >= 2
            && report.stats.deletion_files_removed >= 1
            && report.stats.transaction_files_removed > 0
    );
    Ok(())
}

#[tokio::test]
async fn cascade_retention_uses_captured_versions_branches_and_time() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.append_some_data().await?;
    let mut ds = f.load().await?;
    let now = utc_now();
    let branches = ds.branches().list().await?;
    let mut captured = ds
        .table_state
        .commit_handler
        .list_manifest_locations(&ds.table_state.base, &ds.table_state.storage, false)
        .try_collect::<Vec<_>>()
        .await?;
    captured.sort_by_key(|loc| std::cmp::Reverse(loc.version));
    captured.push(captured[0].clone());
    MockClock::advance_system_time(Duration::from_secs(86400));
    f.create_branch_and_load(&mut ds, "later", 1).await?;
    f.append_some_data().await?;
    let mut config = ds.manifest.as_ref().clone();
    config
        .config
        .insert("lance.auto_cleanup.interval".into(), "1".into());
    config
        .config
        .insert("lance.auto_cleanup.older_than".into(), "1h".into());
    config
        .config
        .insert("lance.auto_cleanup.retain_versions".into(), "2".into());
    let operation = policy::build_cleanup_operation_at(&ds, &config, true, now, Some(&captured))
        .await?
        .unwrap();
    assert_eq!(
        operation.policy.before_timestamp,
        Some(now - TimeDelta::hours(1))
    );
    assert_eq!(operation.policy.before_version, Some(1));
    let task = CleanupTask::new(&operation, CleanupAction::DistributedScan)?;
    let discovery = task
        .discover_at(
            now,
            Some(DiscoverySnapshot {
                branches: &branches,
                locations: &captured,
            }),
        )
        .await?;
    assert!(discovery.referenced_branches.is_empty());
    assert_eq!(
        task.find_referenced_branches().await?,
        [("later".to_string(), 1)]
    );
    Ok(())
}

#[tokio::test]
async fn retention_and_lineage() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    for hour in [0, 1, 2, 3, 4, 96] {
        MockClock::set_system_time(Duration::from_secs(hour * 3600));
        if hour == 0 {
            f.create_some_data().await?;
        } else {
            f.overwrite_some_data().await?;
        }
    }
    let mut ds = f.load().await?;
    ds.tags().create("pin", 1).await?;
    let child = f.create_branch_and_load(&mut ds, "fork", 2).await?;
    let report = parity(
        ds.cleanup(expire_below(6, false))
            .with_keep_one(Duration::from_secs(86400), Duration::from_secs(2 * 86400))?,
        None,
        None,
    )
    .await?;
    assert_eq!(report.stats.old_versions, 2);
    assert!(child.count_rows(None).await? > 0);
    Ok(())
}

#[tokio::test]
async fn distributed_finalizer_protects_named_owner_during_delete() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let mut main = f.load().await?;
    let mut branch = f.create_branch_and_load(&mut main, "fork", 1u64).await?;
    branch.append(some_batch(), None).await?;
    branch.append(some_batch(), None).await?;
    let operation = branch.cleanup(expire_below(branch.version_id(), true));
    let ready = prepare(&operation, None).await?;
    drop(operation);

    let intents = main.refs.root()?.path.join("_refs").join("intents");
    assert!(
        main.table_state
            .storage
            .list(Some(&intents))
            .try_collect::<Vec<_>>()
            .await?
            .is_empty(),
        "planning and scanning must not register branch intents"
    );
    let branch_base = branch.table_state.base.clone();
    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
    let (resume_tx, resume_rx) = std::sync::mpsc::sync_channel(1);
    let resume_rx = Mutex::new(resume_rx);
    let paused = Arc::new(AtomicBool::new(false));
    let pause_once = paused.clone();
    let pause_store = MockStorage::new();
    pause_store.policy.lock().unwrap().set_before_policy(
        "pause_distributed_manifest_delete",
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
            .block_on(async move { ready.execute(&branch, Arc::new(Fence)).await })
    });

    started_rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let delete_result = main.delete_branch("fork").await;
    resume_tx.send(()).unwrap();
    let cleanup_result = cleanup_thread.join().unwrap();
    assert!(
        matches!(delete_result, Err(Error::RefConflict { .. })),
        "distributed branch deletion during cleanup returned {delete_result:?}"
    );
    assert!(cleanup_result?.stats.old_versions > 0);
    assert!(
        main.table_state
            .storage
            .list(Some(&intents))
            .try_collect::<Vec<_>>()
            .await?
            .is_empty(),
        "successful finalization must release branch intents"
    );
    main.delete_branch("fork").await?;
    Ok(())
}

fn tight() -> PayloadMergeConfig {
    PayloadMergeConfig {
        memory_budget_bytes: 1,
        max_open_fds: 3,
        partition_count: 1,
        ..Default::default()
    }
}

#[rstest]
#[tokio::test]
async fn managed_summary_and_fallback(#[values(false, true)] corrupt: bool) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    let data = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    f.create_with_data(data()).await?;
    let ds = f.load().await?;
    let path = ds
        .data_dir()
        .join(ds.manifest.fragments[0].files[0].path.as_str());
    let store = &ds.table_state.storage;
    if corrupt {
        let mut bytes = store.read_one_all(&path).await?.to_vec();
        invalidate_summary(&mut bytes);
        store.put(&path, &bytes).await?;
    }
    f.overwrite_data(data()).await?;
    let ds = f.load().await?;
    let op = ds
        .cleanup(expire_below(ds.version_id(), false))
        .fast_path(true);
    let pages = page_ranges(&ds.table_state.storage, &path).await;
    ds.table_state.storage.io_stats_incremental();
    prepare(&op, None).await?;
    let reads = ds.table_state.storage.io_stats_incremental();
    let ranges = reads
        .requests
        .iter()
        .filter(|r| r.path == path && r.method.starts_with("get"))
        .collect::<Vec<_>>();
    assert!(!ranges.is_empty());
    assert_eq!(
        ranges
            .iter()
            .any(|r| r.range.as_ref().is_none_or(|range| pages
                .iter()
                .any(|page| range.start < page.end && page.start < range.end))),
        corrupt
    );
    let report = parity(op, None, Some(&f)).await?;
    assert_eq!(report.stats.data_files_removed, 3);
    assert_eq!(f.count_blob_files().await?, 2);
    Ok(())
}

fn managed(id: i32, uris: &[&str]) -> Result<impl RecordBatchReader + Send + 'static> {
    let mut data = BlobDescriptorArrayBuilder::new("blob");
    for uri in uris {
        data.push(BlobDescriptor::Managed {
            base_id: None,
            uri: uri.to_string(),
            offset: id as u64,
            size: 2,
        })?;
    }
    let (field, array) = data.finish()?.into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![id; uris.len()])), array],
    )?;
    Ok(RecordBatchIterator::new([Ok(batch)], schema))
}

#[rstest]
#[tokio::test]
async fn producer_and_managed_references_cross_workers(
    #[values(false, true)] fast: bool,
) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    let shared = "_blobs/pack.blob";
    let exclusive = "_blobs/functions/attempt/object.payload";
    f.create_with_data(managed(0, &[shared])?).await?;
    let mut ds = f.load().await?;
    let producer = &ds.manifest.fragments[0].files[0].path;
    let sidecar = format!(
        "data/{}/{:032b}.blob",
        producer.strip_suffix(".lance").unwrap(),
        1
    );
    let base = ds.table_state.base.clone();
    let path = |uri: &str| Path::parse(format!("{base}/{uri}")).unwrap();
    for uri in [shared, exclusive, &sidecar] {
        ds.table_state.storage.put(&path(uri), b"abc").await?;
    }
    ds.append(managed(1, &[shared, exclusive, &sidecar])?, None)
        .await?;
    ds.delete("id = 1").await?;
    let op = ds
        .cleanup(expire_below(ds.version_id(), false))
        .fast_path(fast)
        .with_payload_merge_config(tight())?;
    let report = parity(op, None, fast.then_some(&f)).await?;
    assert_eq!(report.stats.data_files_removed, 2);
    let store = &ds.table_state.storage;
    assert!(store.exists(&path(shared)).await? && store.exists(&path(&sidecar)).await?);
    assert!(!store.exists(&path(exclusive)).await?);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn sharded_inventory(#[values(false, true)] fail: bool) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.overwrite_some_data().await?;
    let ds = f.load().await?;
    let watermark = utc_now() - TimeDelta::days(10);
    let mut entries = Vec::new();
    for (name, age) in [
        ("old", Some(25)),
        ("boundary", Some(24)),
        ("unknown", None),
        ("future", Some(-1)),
    ] {
        let path = ds.data_dir().join(format!("{name}.lance"));
        ds.table_state.storage.put(&path, b"old").await?;
        entries.push(InventoryEntry {
            path,
            size: 3,
            last_modified: age.map(|hours| watermark - TimeDelta::hours(hours)),
        });
    }
    let inventory = Inventory {
        watermark,
        entries,
        fail,
    };
    let op = ds
        .cleanup(expire_below(2, false))
        .fast_path(true)
        .with_unverified_min_age(Duration::from_secs(86400));
    if fail {
        let deletes = base_paths::count_deletes(&f);
        let error = prepare(&op, Some(inventory)).await.err().unwrap();
        assert_contains!(error.to_string(), "late inventory failure");
        assert_eq!(deletes.load(Ordering::Relaxed), 0);
    } else {
        let report = parity(op, Some(inventory), Some(&f)).await?;
        assert_eq!(report.stats.data_files_removed, 1);
        assert!(
            !ds.table_state
                .storage
                .exists(&ds.data_dir().join("old.lance"))
                .await?
        );
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn unresolved_local_target_vetoes_every_partition() -> Result<()> {
    let f = MockDatasetFixture::try_new()?;
    f.create_with_data(managed(0, &["_blobs/expired.blob"])?)
        .await?;
    f.overwrite_data(managed(1, &["_blobs/missing/empty.blob"])?)
        .await?;
    f.overwrite_data(managed(2, &["_blobs/missing/another.blob"])?)
        .await?;
    let ds = f.load().await?;
    let blobs = std::path::Path::new(f.tmpdir.as_str())
        .join("my_db")
        .join("_blobs");
    std::fs::create_dir_all(&blobs)?;
    std::os::unix::fs::symlink("absent", blobs.join("missing"))?;
    for n in 0..32 {
        std::fs::write(blobs.join(format!("{n}.blob")), b"abc")?;
    }
    std::fs::write(blobs.join("expired.blob"), b"abc")?;
    #[cfg(feature = "metrics")]
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let ready = prepare(&ds.cleanup(expire_below(2, true)), None).await?;
    assert!(ready.deletes.payloads.is_empty());
    let report = ready.execute(&ds, Arc::new(Fence)).await?;
    assert_eq!(report.warnings.len(), 1);
    assert!(report.warnings[0].contains("unresolved local reference"));
    assert_eq!(std::fs::read_dir(&blobs)?.count(), 34);
    #[cfg(feature = "metrics")]
    assert_eq!(
        cleanup_counters(&recorder)(telemetry::METRIC_BLOB_SKIPS, ""),
        1
    );
    Ok(())
}

#[rstest]
#[case::tag(0)]
#[case::branch(1)]
#[case::head(2)]
#[case::staging(3)]
#[case::detached(4)]
#[tokio::test]
async fn changed_protection_aborts_before_dispatch(#[case] change: u8) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.overwrite_some_data().await?;
    let mut ds = f.load().await?;
    let ready = prepare(&ds.cleanup(expire_below(2, true)), None).await?;
    assert!(!ready.deletes.manifests.is_empty());
    match change {
        0 => ds.tags().create("pin", 1).await?,
        1 => {
            f.create_branch_and_load(&mut ds, "fork", 1).await?;
        }
        2 => f.append_some_data().await?,
        4 => {
            commit_detached_delete(&Arc::new(ds.clone()), "true").await;
        }
        _ => {
            ds.table_state
                .storage
                .put(
                    &ds.versions_dir()
                        .join(format!("1.manifest-{}", Uuid::new_v4())),
                    b"pending",
                )
                .await?;
        }
    }
    let deletes = base_paths::count_deletes(&f);
    let error = ready.execute(&ds, Arc::new(Fence)).await.unwrap_err();
    assert!(matches!(error, Error::Cleanup { .. }));
    assert_contains!(error.to_string(), "protection snapshot changed");
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    Ok(())
}

struct Revoke {
    checks: AtomicUsize,
    fail_at: usize,
}
#[async_trait::async_trait]
impl CleanupDeleteFence for Revoke {
    async fn check(&self) -> Result<()> {
        if self.checks.fetch_add(1, Ordering::Relaxed) + 1 >= self.fail_at {
            return Err(Error::invalid_input("authority revoked"));
        }
        Ok(())
    }
}
fn revoke(fail_at: usize) -> Arc<dyn CleanupDeleteFence> {
    Arc::new(Revoke {
        checks: AtomicUsize::new(0),
        fail_at,
    })
}

#[rstest]
#[case::immediate(1, 0)]
#[case::payload_dispatch(4, 0)]
#[case::stage_transition(5, 1)]
#[tokio::test]
async fn fence_error_is_never_a_payload_outcome(
    #[case] check: usize,
    #[case] removed: usize,
) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.overwrite_some_data().await?;
    let ds = f.load().await?;
    let payload = ds
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("unused.blob");
    ds.table_state.storage.put(&payload, b"abc").await?;
    age_past_blob_upload_deadline(&f);
    let ready = prepare(&ds.cleanup(expire_below(2, true)), None).await?;
    assert_eq!(ready.deletes.payloads.len(), 1);
    let deletes = base_paths::count_deletes(&f);
    let error = ready.execute(&ds, revoke(check)).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), "authority revoked");
    assert_eq!(deletes.load(Ordering::Relaxed), removed);
    assert_eq!(ds.table_state.storage.exists(&payload).await?, removed == 0);
    assert_eq!(ds.count_versions().await?, 2);
    Ok(())
}

#[tokio::test]
async fn fatal_payload_error_preserves_every_owner() -> Result<()> {
    let (f, ds) = managed_blobs::cascade_fixture().await;
    let mut protected = Vec::new();
    let mut payloads = Vec::new();
    for owner in [
        &ds,
        &ds.checkout_branch("first").await?,
        &ds.checkout_branch("second").await?,
    ] {
        let store = &owner.table_state.storage;
        let descriptor = owner.data_dir().join("dead.lance");
        let payload = owner.data_dir().join("dead").join("x.blob");
        store.put(&descriptor, b"data").await?;
        store.put(&payload, b"payload").await?;
        protected.push(descriptor);
        payloads.push(payload);
    }
    // This fixture normally advances object timestamps even on GET. Freeze the
    // recorded write times so reading a manifest cannot simulate a rewrite.
    f.mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("record_file_time");
    MockClock::advance_system_time(Duration::from_secs(10 * 86400));
    let ready = prepare(
        &ds.cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..expire_below(ds.version_id(), false)
        }),
        None,
    )
    .await?;
    assert_eq!(ready.deletes.payloads.len(), 3);
    assert!(!ready.deletes.manifests.is_empty());
    let target = payloads[2].clone();
    f.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_payload",
        Arc::new(move |op, path| {
            if op == "delete" {
                assert!(payloads.contains(path));
                if path == &target {
                    return Err(Error::io("payload request failed"));
                }
            }
            Ok(())
        }),
    );
    let error = ready.execute(&ds, Arc::new(Fence)).await.unwrap_err();
    assert!(matches!(error, Error::Cleanup { .. }));
    assert_contains!(error.to_string(), "payload request failed");
    for path in protected {
        assert!(ds.table_state.storage.exists(&path).await?);
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn retirement_is_fenced_after_manifest_removal(
    #[values(false, true)] revoke_before_forget: bool,
) -> Result<()> {
    let store = Arc::new(IdentifiedStore::default());
    let uri = TempStrDir::default();
    let mut ds = Dataset::write(
        some_batch(),
        uri.as_str(),
        Some(WriteParams {
            commit_handler: Some(Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: store.clone(),
            })),
            ..Default::default()
        }),
    )
    .await?;
    ds.update_config([("key", "value")]).await?;
    let ready = prepare(&ds.cleanup(expire_below(2, false)), None).await?;
    assert_eq!(ready.deletes.manifests.len(), 1);
    let path = Path::parse(ready.deletes.manifests[0].path())?;
    let dispatches = ready.deletes.aux.len();
    let fence = if revoke_before_forget {
        revoke(8 + dispatches + usize::from(dispatches != 0))
    } else {
        Arc::new(Fence)
    };
    let result = ready.execute(&ds, fence).await;
    if revoke_before_forget {
        assert_contains!(result.unwrap_err().to_string(), "authority revoked");
    } else {
        assert_eq!(result?.stats.old_versions, 1);
    }
    assert!(!ds.table_state.storage.exists(&path).await?);
    assert_eq!(
        store.rows.lock().unwrap().contains_key(&1),
        revoke_before_forget
    );
    Ok(())
}

enum StagingCase {
    MissingAuthority,
    DistributedCopies,
    LocalHint,
    LocalCopies,
    FinalizeDuringListing,
}

#[rstest]
#[case::missing_authority_during_listing(StagingCase::MissingAuthority)]
#[case::keep_one_with_canonical_copy(StagingCase::DistributedCopies)]
#[case::local_unlisted_hint(StagingCase::LocalHint)]
#[case::local_keep_one_with_both_copies(StagingCase::LocalCopies)]
#[case::local_finalized_during_listing(StagingCase::FinalizeDuringListing)]
#[tokio::test]
async fn unlisted_attached_staging_manifest_keeps_older_data(
    #[case] case: StagingCase,
) -> Result<()> {
    let local_hint = matches!(case, StagingCase::LocalHint);
    let both = matches!(
        case,
        StagingCase::LocalCopies | StagingCase::DistributedCopies
    );
    MockClock::set_system_time(Duration::ZERO);
    let store = Arc::new(IdentifiedStore {
        is_unlisted: true,
        without_identity: local_hint,
        ..Default::default()
    });
    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: store.clone(),
    });
    let uri = TempStrDir::default();
    let params = |mode| WriteParams {
        mode,
        commit_handler: Some(handler.clone()),
        ..Default::default()
    };
    let mut ds =
        Dataset::write(some_batch(), uri.as_str(), Some(params(WriteMode::Create))).await?;
    let older_data = ds
        .data_dir()
        .join(ds.manifest.fragments[0].files[0].path.as_str());
    ds.append(some_batch(), Some(params(WriteMode::Append)))
        .await?;
    let rows = ds.count_rows(None).await?;
    MockClock::advance_system_time(Duration::from_secs(4 * 86400));
    let mut ds = Dataset::write(
        some_batch(),
        Arc::new(ds),
        Some(params(WriteMode::Overwrite)),
    )
    .await?;
    if local_hint {
        Arc::make_mut(&mut ds.table_state.storage).list_is_lexically_ordered = false;
        ds.table_state
            .storage
            .put(
                &ds.table_state
                    .base
                    .clone()
                    .join("_versions")
                    .join("latest_version_hint.json"),
                br#"{"version":2}"#,
            )
            .await?;
    }
    let objects = &ds.table_state.storage;
    let canonical = Path::parse(store.get("", 2).await?)?;
    let staging = Path::parse(format!("{canonical}-{}", Uuid::new_v4()))?;
    objects.copy(&canonical, &staging).await?;
    if !both {
        objects.delete(&canonical).await?;
    }
    store
        .put_if_exists("", 2, staging.as_ref(), objects.size(&staging).await?, None)
        .await?;
    let writes = store.updates.load(Ordering::Relaxed);
    let stats = match case {
        StagingCase::LocalHint => {
            let stats = ds
                .cleanup(expire_below(2, true))
                .with_keep_one(Duration::from_secs(86400), MIN_THINNING_AGE)?
                .execute()
                .await?;
            assert_eq!(store.updates.load(Ordering::Relaxed), writes);
            stats
        }
        StagingCase::FinalizeDuringListing => {
            *store.finalize_on_lookup.lock().unwrap() =
                Some((2, objects.clone(), canonical.clone()));
            ds.cleanup(expire_below(2, true)).execute().await?
        }
        StagingCase::DistributedCopies | StagingCase::LocalCopies => {
            let op = ds
                .cleanup(expire_below(3, true))
                .with_keep_one(Duration::from_secs(86400), MIN_THINNING_AGE)?;
            if matches!(case, StagingCase::LocalCopies) {
                op.execute().await?
            } else {
                prepare(&op, None)
                    .await?
                    .execute(&ds, Arc::new(Fence))
                    .await?
                    .stats
            }
        }
        StagingCase::MissingAuthority => {
            let op = ds.cleanup(expire_below(2, true));
            let plan = op.plan_distributed(partitions(), None).await?;
            // Only the listing worker sees NotFound. Both protection snapshots agree.
            let row = store.rows.lock().unwrap().remove(&2).unwrap();
            let ready = prepare_scans(&op, None, &plan).await?;
            store.rows.lock().unwrap().insert(2, row);
            ready.execute(&ds, Arc::new(Fence)).await?.stats
        }
    };
    let finalized = matches!(case, StagingCase::FinalizeDuringListing);
    assert_eq!(objects.exists(&staging).await?, !finalized);
    assert_eq!(objects.exists(&canonical).await?, both || finalized);
    let selected = if finalized { &canonical } else { &staging };
    assert_eq!(store.get("", 2).await?, selected.as_ref());
    if !local_hint {
        assert_eq!(stats.old_versions, 1);
    }
    assert!(objects.exists(&older_data).await?);
    let retained = ds.checkout_version(2).await?;
    assert_eq!(retained.scan().try_into_batch().await?.num_rows(), rows);
    Ok(())
}

#[tokio::test]
async fn missing_captured_branch_source_aborts_cascade_planning() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let mut parent = f.load().await?;
    let source = parent.manifest_location().path.clone();
    f.create_branch_and_load(&mut parent, "child", 1).await?;
    f.overwrite_some_data().await?;
    let ds = f.load().await?;
    let deletes = base_paths::count_deletes(&f);
    let hidden = source.clone();
    let missing = AtomicBool::new(true);
    f.mock_store.policy.lock().unwrap().set_before_policy(
        "hide_branch_source_once",
        Arc::new(move |op, path| {
            if op.starts_with("get") && path == &hidden && missing.swap(false, Ordering::Relaxed) {
                return Err(Error::not_found(hidden.to_string()));
            }
            Ok(())
        }),
    );
    let op = ds.cleanup(CleanupPolicy {
        clean_referenced_branches: true,
        ..expire_below(1, false)
    });
    let Err(error) = op.plan_distributed(partitions(), None).await else {
        panic!("Expected a read failure for the captured branch source");
    };
    assert!(error.is_not_found(), "{error}");
    assert_contains!(error.to_string(), source.as_ref());
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    Ok(())
}

#[rstest]
#[case::retained(2, 1)]
#[case::expired_managed_column_scan(1, 2)]
#[tokio::test]
async fn missing_planned_manifest_cannot_complete_a_scan(
    #[case] version: u64,
    #[case] fail_read: usize,
) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    let data = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    f.create_with_data(data()).await?;
    f.overwrite_data(data()).await?;
    f.overwrite_data(data()).await?;
    let ds = f.load().await?;
    let manifest = ds
        .checkout_version(version)
        .await?
        .manifest_location()
        .path
        .clone();
    let plan = ds
        .cleanup(expire_below(2, false))
        .fast_path(true)
        .plan_distributed(partitions(), None)
        .await?;
    let deletes = base_paths::count_deletes(&f);
    let hidden = manifest.clone();
    let reads = AtomicUsize::new(0);
    f.mock_store.policy.lock().unwrap().set_before_policy(
        "hide_manifest",
        Arc::new(move |op, path| {
            if op.starts_with("get")
                && path == &hidden
                && reads.fetch_add(1, Ordering::Relaxed) + 1 == fail_read
            {
                return Err(Error::not_found(hidden.to_string()));
            }
            Ok(())
        }),
    );
    let mut work = plan.work();
    let mut controls = Vec::new();
    let mut failed = 0;
    while let Some(item) = work.try_next().await? {
        let mut scan = scan_partition(&ds, plan.header(), item, None);
        while let Some(result) = scan.next().await {
            match result {
                Ok(record) if record.partition_key().is_none() => controls.push(record),
                Ok(_) => (),
                Err(error) => {
                    assert!(error.is_not_found(), "{error}");
                    assert_contains!(error.to_string(), manifest.as_ref());
                    failed += 1;
                }
            }
        }
    }
    assert_eq!(failed, 1);
    let error = plan.finish_scan(input(controls)).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), "Incomplete cleanup scan");
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    Ok(())
}

#[rstest]
#[case::missing_reducer(|d: &mut Deletes| { d.receipts.pop(); }, "Missing cleanup reducer")]
#[case::duplicate_reducer(|d: &mut Deletes| d.receipts.push(d.receipts[0].clone()), "Duplicate cleanup reducer")]
#[case::truncated_payloads(|d: &mut Deletes| d.payloads.clear(), "Payloads")]
#[case::truncated_aux(|d: &mut Deletes| d.aux.clear(), "DescriptorsAndAux")]
#[case::truncated_manifests(|d: &mut Deletes| d.manifests.clear(), "Manifests")]
#[case::replayed(|d: &mut Deletes| d.manifests.push(d.manifests[0].clone()), "replayed")]
#[case::wrong_stage(|d: &mut Deletes| d.aux.append(&mut d.manifests), "wrong delete stage")]
#[case::same_count_replay(|d: &mut Deletes| {
    let mut seen = HashMap::new();
    for i in 0..d.payloads.len() {
        if let Some(earlier) = seen.insert(d.payloads[i].partition(), i) {
            d.payloads[i] = d.payloads[earlier].clone();
            return;
        }
    }
    panic!("more payloads than partitions must yield a shared partition");
}, "replayed")]
#[tokio::test]
async fn invalid_reducer_output_precedes_every_delete(
    #[case] corrupt: fn(&mut Deletes),
    #[case] expected: &str,
) -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.overwrite_some_data().await?;
    let ds = f.load().await?;
    let payload = ds.table_state.base.clone().join("_blobs").join("dead.blob");
    ds.table_state.storage.put(&payload, b"dead").await?;
    for n in 0..PARTITIONS {
        let extra = ds
            .table_state
            .base
            .clone()
            .join("_blobs")
            .join(format!("{n}.blob"));
        ds.table_state.storage.put(&extra, b"dead").await?;
    }
    age_past_blob_upload_deadline(&f);
    let mut ready = prepare(&ds.cleanup(expire_below(2, true)), None).await?;
    assert!(
        !ready.deletes.payloads.is_empty()
            && !ready.deletes.aux.is_empty()
            && !ready.deletes.manifests.is_empty()
    );
    corrupt(&mut ready.deletes);
    let deletes = base_paths::count_deletes(&f);
    let error = ready.execute(&ds, Arc::new(Fence)).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), expected);
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert!(ds.table_state.storage.exists(&payload).await?);
    Ok(())
}

#[cfg(feature = "metrics")]
#[tokio::test]
async fn delete_timing_counts_stages_including_empty_and_multi_batch() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let ds = f.load().await?;
    for i in 0..=BULK_DELETE_BATCH_FILES {
        ds.table_state
            .storage
            .put(&ds.data_dir().join(format!("{i}.lance")), b"dead")
            .await?;
    }
    let ready = prepare(&ds.cleanup(expire_below(1, true)), None).await?;
    assert!(ready.deletes.aux.len() > BULK_DELETE_BATCH_FILES);
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    let _guard = metrics::set_default_local_recorder(&recorder);
    ready.execute(&ds, Arc::new(Fence)).await?;
    let mut phases = HashMap::new();
    for (key, _, _, value) in recorder.snapshotter().snapshot().into_vec() {
        if key.key().name() == telemetry::METRIC_PHASE_DURATION
            && let metrics_util::debugging::DebugValue::Histogram(samples) = value
            && let Some(label) = key.key().labels().find(|l| l.key() == "phase")
        {
            phases.insert(label.value().to_string(), samples.len());
        }
    }
    for stage in [
        "step1_payloads",
        "step2_descriptors_and_aux",
        "step3_manifests",
    ] {
        assert_eq!(phases.get(stage), Some(&1), "{phases:?}");
    }
    Ok(())
}

#[tokio::test]
async fn frame_and_completion_validation() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let ds = f.load().await?;
    let op = ds.cleanup(
        CleanupPolicyBuilder::default()
            .versions((1..=100_000).collect())?
            .build(),
    );
    let plan = op.plan_distributed(partitions(), None).await?;
    let header = plan.header();
    let mut bytes = header.encode()?;
    assert!(bytes.len() < 4096);
    bytes[0] = 255;
    assert_contains!(
        CleanupPlanHeader::decode(&bytes).unwrap_err().to_string(),
        "wire version"
    );
    let work = plan.work().try_next().await?.unwrap();
    let mut bytes = work.encode()?;
    let other = op.plan_distributed(partitions(), None).await?;
    assert_contains!(
        CleanupWork::decode(other.header(), &bytes)
            .unwrap_err()
            .to_string(),
        "plan ID"
    );
    bytes.pop();
    assert_contains!(
        CleanupWork::decode(header, &bytes).unwrap_err().to_string(),
        "frame"
    );
    let records = scan_partition(&ds, header, work, None)
        .try_collect::<Vec<_>>()
        .await?;
    let fact = &records[0];
    let wrong = (fact.partition(header)?.unwrap() + 1) % PARTITIONS;
    assert_contains!(
        CleanupRecord::decode(header, Some(wrong), &fact.encode()?)
            .unwrap_err()
            .to_string(),
        "partition"
    );
    let control = records.last().unwrap().clone();
    assert_contains!(
        plan.finish_scan(input(vec![control.clone()]))
            .await
            .unwrap_err()
            .to_string(),
        "Incomplete"
    );
    assert_contains!(
        plan.finish_scan(input(vec![control.clone(), control]))
            .await
            .unwrap_err()
            .to_string(),
        "Duplicate"
    );
    Ok(())
}

struct Deadline(tokio::time::Instant);
#[async_trait::async_trait]
impl CleanupDeleteFence for Deadline {
    async fn check(&self) -> Result<()> {
        if tokio::time::Instant::now() >= self.0 {
            return Err(Error::invalid_input("lease expired during rate limit"));
        }
        Ok(())
    }
}

#[tokio::test]
async fn recheck_after_waiting_for_rate_limit() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    let ds = f.load().await?;
    for name in ["one.blob", "two.blob"] {
        ds.table_state
            .storage
            .put(
                &ds.table_state.base.clone().join("_blobs").join(name),
                b"abc",
            )
            .await?;
    }
    age_past_blob_upload_deadline(&f);
    let op = ds
        .cleanup(expire_below(1, true))
        .with_delete_concurrency(1)?
        .with_delete_rate_limit(1)?;
    let ready = prepare(&op, None).await?;
    assert_eq!(ready.deletes.payloads.len(), 2);
    let deletes = base_paths::count_deletes(&f);
    tokio::time::pause();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
    let error = ready
        .execute(&ds, Arc::new(Deadline(deadline)))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), "lease expired during rate limit");
    assert_eq!(deletes.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn projection_preserves_the_remaining_physical_column() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            batch.schema().field(1).clone(),
            batch.schema().field(1).clone().with_name("keep"),
        ],
        batch.schema().metadata().clone(),
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![batch.column(1).clone(), batch.column(1).clone()],
    )?;
    fixture
        .create_with_data(RecordBatchIterator::new([Ok(batch)], schema))
        .await?;
    let mut ds = fixture.load().await?;
    ds.drop_columns(&["blob"]).await?;
    assert_eq!(fixture.count_blob_files().await?, 4);
    let report = parity(
        ds.cleanup(expire_below(2, false)).fast_path(true),
        None,
        Some(&fixture),
    )
    .await?;
    assert_eq!(report.stats.data_files_removed, 2);
    let blobs = Arc::new(ds).take_blobs_by_indices(&[0, 1], "keep").await?;
    assert_eq!(blobs[1].as_ref().unwrap().read().await?.as_ref(), b"second");
    Ok(())
}

#[tokio::test]
async fn shuffle_loss_and_spill_limit_fail_before_output() -> Result<()> {
    let f = MockDatasetFixture::try_new_in_memory()?;
    f.create_some_data().await?;
    f.overwrite_some_data().await?;
    let ds = f.load().await?;
    let plan = ds
        .cleanup(expire_below(2, false))
        .plan_distributed(NonZeroU32::MIN, None)
        .await?;
    let mut controls = vec![];
    let mut facts = vec![];
    let mut tasks = plan.work();
    while let Some(work) = tasks.try_next().await? {
        let mut stream = scan_partition(&ds, plan.header(), work, None);
        while let Some(record) = stream.try_next().await? {
            if record.partition_key().is_some() {
                facts.push(record);
            } else {
                controls.push(record);
            }
        }
    }
    let summary = plan.finish_scan(input(controls)).await?;
    let mut capped = tight();
    capped.max_spill_bytes = 0;
    let error = merge_partition(plan.header(), &summary, 0, capped, input(facts.clone()))
        .try_next()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Cleanup { .. }));
    assert_contains!(error.to_string(), "max_spill_bytes");
    let mut replay = facts.clone();
    replay.push(facts.pop().unwrap());
    for invalid in [vec![], facts, replay] {
        let error = merge_partition(
            plan.header(),
            &summary,
            0,
            Default::default(),
            input(invalid),
        )
        .try_next()
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert_contains!(error.to_string(), "Incomplete or replayed");
    }
    Ok(())
}

#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn row_map_and_scalar_index_survive_cross_worker_join() -> Result<()> {
    let fixture = MockDatasetFixture::try_new()?;
    let (ds, map) = frag_reuse_map_gc::make_tagged(&fixture).await;
    let root = ds.table_state.base.clone().join("_fri");
    let orphan = root.clone().join("unused").join("part.lance");
    let store = &ds.table_state.storage;
    store.put(&orphan, b"old").await?;
    let report = parity(ds.cleanup(expire_below(ds.version_id(), true)), None, None).await?;
    assert!(report.stats.index_files_removed > 0);
    assert!(!store.exists(&orphan).await?);
    assert!(
        store
            .list(Some(&root.join(map)))
            .try_next()
            .await?
            .is_some()
    );
    Ok(())
}

#[tokio::test]
async fn retention_follows_migrated_external_manifests() -> Result<()> {
    let uri = TempStrDir::default();
    let catalog = Arc::new(IdentifiedStore {
        is_unlisted: true,
        without_identity: true,
        ..Default::default()
    });
    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: catalog.clone(),
    });
    let mut ds = Dataset::write(
        some_batch(),
        uri.as_str(),
        Some(WriteParams {
            enable_v2_manifest_paths: false,
            commit_handler: Some(handler.clone()),
            ..Default::default()
        }),
    )
    .await?;
    ds.migrate_manifest_paths_v2().await?;
    let ds = DatasetBuilder::from_uri(uri.as_str())
        .with_commit_handler(handler)
        .load()
        .await?;
    let state = &ds.table_state;
    let original = ManifestNamingScheme::V1.manifest_path(&state.base, 1);
    let migrated = ManifestNamingScheme::V2.manifest_path(&state.base, 1);
    assert_eq!(ds.manifest_location().path, migrated);
    assert_eq!(catalog.get("", 1).await?, original.as_ref());
    let report = parity(ds.cleanup(expire_below(1, false)), None, None).await?;
    assert_eq!(report.stats, RemovalStats::default());
    assert_eq!(catalog.get("", 1).await?, original.as_ref());

    let backup = ds.versions_dir().join("backup").join("1.manifest");
    state.storage.copy(&migrated, &backup).await?;
    let mut alias = ds.manifest_location().clone();
    alias.path = backup;
    assert!(
        state
            .commit_handler
            .cleanup_manifest(&state.base, &alias, &state.storage)
            .await?
            .is_none()
    );
    Ok(())
}

#[rstest]
#[tokio::test]
async fn retention_uses_the_current_record_when_listing_storage(
    #[values(false, true)] disable_transaction_file: bool,
) -> Result<()> {
    let uri = TempStrDir::default();
    let catalog = Arc::new(IdentifiedStore {
        is_unlisted: true,
        ..Default::default()
    });
    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: catalog.clone(),
    });
    Dataset::write(
        some_batch(),
        uri.as_str(),
        Some(WriteParams {
            enable_table_uuid: false,
            disable_transaction_file,
            commit_handler: Some(handler.clone()),
            ..Default::default()
        }),
    )
    .await?;
    let ds = DatasetBuilder::from_uri(uri.as_str())
        .with_commit_handler(handler)
        .load()
        .await?;
    let loc = ds.manifest_location();
    let identity = loc.identity.as_deref().unwrap();
    let op = ds.cleanup(expire_below(1, false));
    assert_eq!(op.execute().await?, RemovalStats::default());

    // Same path and bytes, but a different reservation for this version.
    catalog.forget_version("", 1, identity).await?;
    catalog
        .put_if_not_exists("", 1, loc.path.as_ref(), loc.size.unwrap(), None)
        .await?;
    assert_ne!(
        catalog.get_identity("", 1).await?.as_deref(),
        Some(identity)
    );
    assert!(matches!(op.execute().await, Err(Error::Cleanup { .. })));
    if disable_transaction_file {
        use prost::Message;

        let saved = lance_table::format::pb::Manifest::from(ds.manifest.as_ref()).encode_to_vec();
        let reader =
            DatasetBuilder::from_uri(uri.as_str()).with_commit_handler(ds.commit_handler());
        let supplied = reader
            .clone()
            .with_serialized_manifest(&saved)?
            .load()
            .await?;
        let current = reader.load().await?;
        assert_eq!(
            supplied.manifest_location().identity,
            current.manifest_location().identity
        );
        let stale = supplied.cleanup(expire_below(1, false));
        assert!(matches!(
            prepare(&stale, None).await,
            Err(Error::Cleanup { .. })
        ));
        assert_eq!(
            current.cleanup(expire_below(1, false)).execute().await?,
            RemovalStats::default()
        );
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn retention_must_not_finalize_a_staged_commit(
    #[values(false, true)] is_unlisted: bool,
) -> Result<()> {
    use crate::dataset::expire::{ExpireVersionsPolicyBuilder, explain_expire_versions};

    let f = MockDatasetFixture::try_new_in_memory()?;
    let catalog = Arc::new(IdentifiedStore {
        catalog_root: (!is_unlisted).then(|| Path::from("my_db")),
        is_unlisted,
        without_identity: true,
        ..Default::default()
    });
    let params = || WriteParams {
        commit_handler: Some(Arc::new(ExternalManifestCommitHandler {
            external_manifest_store: catalog.clone(),
        })),
        store_params: Some(f.os_params()),
        ..Default::default()
    };
    let mut stale = Dataset::write(some_batch(), &f.dataset_path, Some(params())).await?;
    stale
        .table_state
        .storage
        .remove_dir_all(stale.table_state.base.clone())
        .await?;
    catalog.rows.lock().unwrap().clear();
    let mut ds = Dataset::write(some_batch(), &f.dataset_path, Some(params())).await?;

    // Model an unordered store with a durable hint, even with hint writes disabled.
    Arc::make_mut(&mut stale.table_state.storage).list_is_lexically_ordered = false;
    Arc::make_mut(&mut ds.table_state.storage).list_is_lexically_ordered = false;
    ds.table_state
        .storage
        .put(
            &ds.table_state
                .base
                .clone()
                .join("_versions")
                .join("latest_version_hint.json"),
            br#"{"version":1}"#,
        )
        .await?;
    // COPY succeeded but the external index still points to staging.
    let objects = &ds.table_state.storage;
    let canonical = &ds.manifest_location().path;
    let staged = Path::parse(format!("{canonical}-{}", Uuid::new_v4()))?;
    objects.copy(canonical, &staged).await?;
    catalog
        .put_if_exists("", 1, staged.as_ref(), objects.size(&staged).await?, None)
        .await?;
    f.mock_store.policy.lock().unwrap().set_before_policy(
        "no_repair",
        Arc::new(|op, _| {
            assert_ne!(op, "copy");
            Ok(())
        }),
    );
    let deletes = base_paths::count_deletes(&f);
    let writes = catalog.updates.load(Ordering::Relaxed);
    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(1)
        .build();
    assert!(
        explain_expire_versions(&ds, &policy)
            .await?
            .versions
            .is_empty()
    );
    let stale_op = stale
        .cleanup(expire_below(1, false))
        .with_keep_one(Duration::from_secs(86400), MIN_THINNING_AGE)?;
    assert!(matches!(
        stale_op.explain().await,
        Err(Error::Cleanup { .. })
    ));
    let op = ds
        .cleanup(expire_below(1, false))
        .with_keep_one(Duration::from_secs(86400), MIN_THINNING_AGE)?;
    assert_eq!(op.explain().await?.stats, RemovalStats::default());
    let tip = super::super::branches::checkout(&ds, "main").await?;
    assert_eq!(tip.manifest_location().path, staged);
    if is_unlisted {
        assert_eq!(op.execute().await?, RemovalStats::default());
    }
    let ready = prepare(&op, None).await?;
    let report = ready.execute(&ds, Arc::new(Fence)).await?;
    assert_eq!(report.stats, RemovalStats::default());
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert_eq!(catalog.updates.load(Ordering::Relaxed), writes);
    assert_eq!(catalog.get("", 1).await?, staged.as_ref());
    assert!(objects.exists(&staged).await?);
    Ok(())
}

async fn write_inline_table(
    uri: &str,
    id: i32,
    handler: Option<Arc<dyn lance_table::io::commit::CommitHandler>>,
) -> Result<Dataset> {
    let params = || WriteParams {
        enable_table_uuid: false,
        disable_transaction_file: true,
        commit_handler: handler.clone(),
        ..Default::default()
    };
    let rows = arrow_array::record_batch!(("id", Int32, [id]))?;
    let batch = || RecordBatchIterator::new([Ok(rows.clone())], rows.schema());
    let mut ds = Dataset::write(batch(), uri, Some(params())).await?;
    ds.append(batch(), Some(params())).await?;
    Ok(ds)
}

#[rstest]
#[tokio::test]
async fn retention_generation_is_local_to_the_backend(
    #[values(false, true)] reconfigure: bool,
    #[values(false, true)] redirect: bool,
) -> Result<()> {
    use lance_io::storage::{BackendWrapper, StorageBackend};

    #[derive(Debug, Default)]
    struct Redirect(std::sync::OnceLock<Arc<dyn StorageBackend>>);

    impl BackendWrapper for Redirect {
        fn wrap(&self, _: &str, backend: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            self.0.get_or_init(|| backend).clone()
        }
    }
    MockClock::set_system_time(Duration::from_secs(3600));
    let first = format!("shared-memory://{}/table", Uuid::new_v4());
    let second = format!("shared-memory://{}/table", Uuid::new_v4());
    let _first = write_inline_table(&first, 1, None).await?;
    let _second = write_inline_table(&second, 2, None).await?;
    let a = Dataset::open(&first).await?;
    let b = Dataset::open(&second).await?;
    assert_ne!(
        a.scan().try_into_batch().await?,
        b.scan().try_into_batch().await?
    );
    assert_eq!(a.manifest_location().path, b.manifest_location().path);
    assert!(a.manifest_location().e_tag.is_some());
    assert_eq!(a.manifest_location().e_tag, b.manifest_location().e_tag);

    let mut rebound = if redirect {
        let wrapper: Arc<dyn BackendWrapper> = Arc::new(Redirect::default());
        let _ = b.with_backend_wrappers([wrapper.clone()]);
        a.with_backend_wrappers([wrapper])
    } else {
        a.with_storage(b.table_state.storage.clone(), None)
    };
    if reconfigure {
        rebound = rebound
            .reconfigure(crate::dataset::DatasetRuntimeConfig {
                session: Some(a.session()),
                ..Default::default()
            })
            .await?;
    }
    assert!(matches!(
        rebound.cleanup(expire_below(2, false)).execute().await,
        Err(Error::Cleanup { .. })
    ));
    assert_eq!(b.count_versions().await?, 2);
    let numbered = rebound.checkout_version(2).await?;
    let mut latest = rebound.clone();
    latest.checkout_latest().await?;
    for reopened in [numbered, latest] {
        assert_eq!(reopened.manifest.fragments, b.manifest.fragments);
        assert_eq!(
            reopened.scan().try_into_batch().await?,
            b.scan().try_into_batch().await?
        );
    }
    let same = b.with_storage(Arc::new(b.table_state.storage.as_ref().clone()), None);
    assert_eq!(
        same.cleanup(expire_below(2, false))
            .execute()
            .await?
            .old_versions,
        1
    );
    Ok(())
}

#[tokio::test]
async fn retention_generation_cannot_borrow_a_new_registration() -> Result<()> {
    MockClock::set_system_time(Duration::from_secs(3600));
    let dir = TempStrDir::default();
    let catalog = Arc::new(IdentifiedStore {
        is_unlisted: true,
        ..Default::default()
    });
    let handler = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: catalog.clone(),
    });
    let reader = DatasetBuilder::from_uri(dir.as_str())
        .with_commit_handler(handler.clone())
        .with_session(Arc::new(crate::session::Session::default()));
    write_inline_table(dir.as_str(), 1, Some(handler.clone())).await?;
    let old = reader.clone().load().await?;
    assert!(old.manifest_location().e_tag.is_none());
    old.table_state
        .storage
        .remove_dir_all(old.table_state.base.clone())
        .await?;
    catalog.rows.lock().unwrap().clear();
    let replacement = write_inline_table(dir.as_str(), 2, Some(handler)).await?;
    let fresh = reader.load().await?;
    assert_ne!(
        old.manifest_location().identity,
        fresh.manifest_location().identity
    );
    assert!(matches!(
        old.cleanup(expire_below(2, false)).execute().await,
        Err(Error::Cleanup { .. })
    ));
    assert_eq!(replacement.count_versions().await?, 2);
    assert_eq!(fresh.manifest.fragments, replacement.manifest.fragments);
    assert_eq!(
        fresh.scan().try_into_batch().await?,
        replacement.scan().try_into_batch().await?
    );
    assert_eq!(
        fresh
            .cleanup(expire_below(2, false))
            .execute()
            .await?
            .old_versions,
        1
    );
    Ok(())
}

#[tokio::test]
async fn managed_namespace_allows_only_an_empty_sweep() -> Result<()> {
    let uri = TempStrDir::default();
    let catalog = Arc::new(IdentifiedStore {
        catalog_root: Some(Path::from(uri.as_str())),
        ..Default::default()
    });
    let ds = Dataset::write(
        some_batch(),
        uri.as_str(),
        Some(WriteParams {
            commit_handler: Some(Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: catalog,
            })),
            ..Default::default()
        }),
    )
    .await?;
    let op = ds.cleanup(expire_below(1, true));
    let report = prepare(&op, None)
        .await?
        .execute(&ds, Arc::new(Fence))
        .await?;
    assert_eq!(report.stats, RemovalStats::default());
    let orphan = ds.data_dir().join("unused.lance");
    ds.table_state.storage.put(&orphan, b"old").await?;
    let error = prepare(&op, None)
        .await?
        .execute(&ds, Arc::new(Fence))
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "namespace-managed maintenance");
    assert!(ds.table_state.storage.exists(&orphan).await?);
    Ok(())
}
