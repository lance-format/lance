// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

struct Inventory {
    watermark: DateTime<Utc>,
    entries: Vec<Result<InventoryEntry>>,
}

impl InventoryStream for Inventory {
    fn completion_watermark(&self) -> DateTime<Utc> {
        self.watermark
    }

    fn into_stream(self: Box<Self>) -> BoxStream<'static, Result<InventoryEntry>> {
        stream::iter(self.entries).boxed()
    }
}

#[rstest]
#[tokio::test]
async fn inventory_sweep(#[values(false, true)] fail: bool) -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let mut dataset = fixture.load().await?;
    dataset.update_config([("key", "value")]).await?;
    let store = &dataset.table_state.object_store;
    let base = &dataset.table_state.base;
    let watermark = utc_now() - TimeDelta::days(10);
    let old = watermark - TimeDelta::days(2);
    let mut entries = store
        .read_dir_all(base, None)
        .map_ok(|meta| InventoryEntry {
            path: meta.location,
            size: meta.size,
            last_modified: Some(old),
        })
        .try_collect::<Vec<_>>()
        .await?;
    let live = entries
        .iter()
        .filter(|e| matches!(e.path.extension(), Some("lance" | "blob")))
        .map(|e| e.path.clone())
        .collect::<Vec<_>>();
    assert_eq!(live.len(), 3);
    let objects = [
        (
            Path::parse(format!("{base}_v2/data/orphan.lance"))?,
            old,
            false,
        ),
        (Path::from("another/_blobs/orphan.blob"), old, false),
        (
            dataset.data_dir().join("boundary.lance"),
            watermark - TimeDelta::days(1),
            false,
        ),
        (dataset.data_dir().join("orphan.lance"), old, true),
        (base.clone().join("_blobs").join("orphan.blob"), old, true),
        (
            dataset.data_dir().join("young.lance"),
            watermark - TimeDelta::hours(23),
            false,
        ),
        (
            base.clone().join("_blobs").join("future.blob"),
            watermark + TimeDelta::hours(1),
            false,
        ),
    ];
    for (path, last_modified, _) in &objects {
        store.put(path, b"data").await?;
        entries.push(InventoryEntry {
            path: path.clone(),
            size: 4,
            last_modified: Some(*last_modified),
        });
    }
    let mut entries = entries.into_iter().map(Ok).collect::<Vec<_>>();
    #[cfg(feature = "metrics")]
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    #[cfg(feature = "metrics")]
    let admitted = if fail { 1 } else { entries.len() as u64 - 3 };
    if fail {
        entries.insert(1, Err(Error::invalid_input("incomplete inventory")));
    }
    let deletes = base_paths::count_deletes(&fixture);
    store.io_stats_incremental();
    let operation = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true)
        .with_inventory(Box::new(Inventory { watermark, entries }))
        .with_unverified_min_age(Duration::from_secs(86400))
        .with_payload_merge_config(PayloadMergeConfig {
            memory_budget_bytes: 1,
            max_open_fds: 3,
            partition_count: 1,
            ..Default::default()
        })?;
    if fail {
        let error = operation.execute().await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert_contains!(error.to_string(), "incomplete inventory");
        assert_eq!(deletes.load(Ordering::Relaxed), 0);
    } else {
        let preview = operation.explain().await?;
        assert_eq!(preview.stats.data_files_removed, 2);
        let stats = operation.execute().await?;
        assert_eq!(stats, preview.stats);
        assert_eq!(stats.old_versions, 1);
    }
    #[cfg(feature = "metrics")]
    {
        let count = cleanup_counters(&recorder);
        assert_eq!(count(telemetry::METRIC_INVENTORY, "admitted"), admitted);
        assert_eq!(
            count(telemetry::METRIC_INVENTORY, "excluded"),
            if fail { 0 } else { 3 }
        );
        assert_eq!(
            count(telemetry::METRIC_INVENTORY, "failed"),
            u64::from(fail)
        );
        assert_eq!(
            count(telemetry::METRIC_SPILL_PARTITIONS, ""),
            if fail { 0 } else { 2 }
        );
        assert_eq!(count(telemetry::METRIC_SPILL_BYTES, "") > 0, !fail);
        assert_eq!(count(telemetry::METRIC_FAST_PATH_CANDIDATES, ""), 0);
    }
    fixture.assert_no_data_lists(&dataset);
    for (path, _, remove) in objects {
        assert_eq!(store.exists(&path).await?, fail || !remove, "{path}");
    }
    for path in live {
        assert!(store.exists(&path).await?, "{path}");
    }
    Ok(())
}

#[tokio::test]
async fn inventory_spill_counts_against_descriptor_budget() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    fixture.create_some_data().await?;
    let dataset = fixture.load().await?;
    let path = dataset.data_dir().join("orphan.lance");
    let store = &dataset.table_state.object_store;
    store.put(&path, b"data").await?;
    let watermark = utc_now();
    let entry = InventoryEntry {
        path: path.clone(),
        size: 4,
        last_modified: Some(watermark - TimeDelta::days(30)),
    };
    // Enough for either queue individually, but not both together.
    let operation = dataset
        .cleanup(Default::default())
        .with_inventory(Box::new(Inventory {
            watermark,
            entries: vec![Ok(entry)],
        }))
        .with_payload_merge_config(PayloadMergeConfig {
            memory_budget_bytes: 1,
            max_spill_bytes: 13 + path.as_ref().len() as u64,
            max_open_fds: 3,
            partition_count: 1,
        })?;
    let deletes = base_paths::count_deletes(&fixture);
    for error in [
        operation.explain().await.unwrap_err(),
        operation.execute().await.unwrap_err(),
    ] {
        assert!(matches!(error, Error::Cleanup { .. }));
        assert_contains!(error.to_string(), "max_spill_bytes");
    }
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert!(store.exists(&path).await?);
    Ok(())
}

#[tokio::test]
async fn inventory_protects_verified_young_objects() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let old = fixture.load().await?;
    let mut entries = old
        .table_state
        .object_store
        .read_dir_all(&old.table_state.base, None)
        .try_filter(|m| future::ready(matches!(m.location.extension(), Some("blob" | "lance"))))
        .map_ok(|m| InventoryEntry {
            path: m.location,
            size: m.size,
            last_modified: Some(utc_now()),
        })
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(entries.len(), 3);
    entries[0].last_modified = None;
    fixture
        .overwrite_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let dataset = fixture.load().await?;
    let store = &dataset.table_state.object_store;
    let protected = entries.iter().map(|e| e.path.clone()).collect::<Vec<_>>();
    let watermark = utc_now() + TimeDelta::days(30);
    let operation = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .with_inventory(Box::new(Inventory {
            watermark,
            entries: entries.into_iter().map(Ok).collect(),
        }));
    assert_eq!(operation.execute().await?.old_versions, 1);
    for path in protected {
        assert!(store.exists(&path).await?, "{path}");
    }
    Ok(())
}

#[tokio::test]
async fn inventory_cannot_admit_a_commit_after_discovery() -> Result<()> {
    struct ConcurrentCommit(Dataset);
    impl InventoryStream for ConcurrentCommit {
        fn completion_watermark(&self) -> DateTime<Utc> {
            utc_now() + TimeDelta::days(1)
        }
        fn into_stream(self: Box<Self>) -> BoxStream<'static, Result<InventoryEntry>> {
            stream::once(async move {
                let mut writer = self.0;
                let batch = managed_blob_batch();
                writer
                    .append(
                        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                        None,
                    )
                    .await?;
                let file = &writer.fragments().last().unwrap().files[0];
                Ok(InventoryEntry {
                    path: writer.data_dir().join(file.path.as_str()),
                    size: 1,
                    last_modified: Some(utc_now()),
                })
            })
            .boxed()
        }
    }
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let dataset = fixture.load().await?;
    dataset
        .cleanup(Default::default())
        .with_inventory(Box::new(ConcurrentCommit(dataset.clone())))
        .with_unverified_min_age(Duration::ZERO)
        .execute()
        .await?;
    let latest = fixture.load().await?;
    assert_eq!(latest.version_id(), 2);
    let path = latest
        .data_dir()
        .join(latest.fragments().last().unwrap().files[0].path.as_str());
    assert!(latest.table_state.object_store.exists(&path).await?);
    Ok(())
}

#[cfg(unix)]
#[rstest]
#[tokio::test]
async fn inventory_rejects_external_directory_links(
    #[values(true, false)] data_root: bool,
) -> Result<()> {
    let fixture = MockDatasetFixture::try_new()?;
    fixture.create_some_data().await?;
    let dataset = fixture.load().await?;
    let root = std::path::Path::new(fixture.tmpdir.as_str());
    let data = root.join("my_db/data");
    let outside = root.join("outside");
    let (link, name, relative) = if data_root {
        std::fs::rename(&data, &outside)?;
        (data, "orphan.lance", "orphan.lance")
    } else {
        std::fs::create_dir(&outside)?;
        (data.join("archive"), ".tmpABC", "archive/.tmpABC")
    };
    std::os::unix::fs::symlink(&outside, link)?;
    let target = outside.join(name);
    std::fs::write(&target, b"safe")?;
    let watermark = utc_now();
    let entry = InventoryEntry {
        path: Path::parse(format!("{}/{relative}", dataset.data_dir()))?,
        size: 4,
        last_modified: Some(watermark - TimeDelta::days(30)),
    };
    dataset
        .cleanup(Default::default())
        .with_inventory(Box::new(Inventory {
            watermark,
            entries: vec![Ok(entry)],
        }))
        .execute()
        .await?;
    assert_eq!(std::fs::read(target)?, b"safe");
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn fast_path_preserves_expired_descriptor_outside_table() -> Result<()> {
    let fixture = MockDatasetFixture::try_new()?;
    fixture.create_some_data().await?;
    let old = fixture.load().await?;
    fixture.overwrite_some_data().await?;
    let dataset = fixture.load().await?;
    let root = std::path::Path::new(fixture.tmpdir.as_str());
    let data = root.join("my_db/data");
    let archive = root.join("archive");
    std::fs::rename(&data, &archive)?;
    std::os::unix::fs::symlink(&archive, data)?;
    let target = archive.join(&old.fragments()[0].files[0].path);
    let bytes = std::fs::read(&target)?;
    let stats = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true)
        .execute()
        .await?;
    assert_eq!(stats.old_versions, 1);
    assert_eq!(std::fs::read(target)?, bytes);
    Ok(())
}

#[tokio::test]
async fn cascade_inventory_failure_precedes_deletion() -> Result<()> {
    let (fixture, parent) = managed_blobs::cascade_fixture().await;
    let deletes = base_paths::count_deletes(&fixture);
    let watermark = utc_now();
    let entry = InventoryEntry {
        path: parent.data_dir().join("orphan.lance"),
        size: 4,
        last_modified: Some(watermark - TimeDelta::days(30)),
    };
    let error = parent
        .cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..expire_below(parent.version_id(), false)
        })
        .with_inventory(Box::new(Inventory {
            watermark,
            entries: vec![
                Ok(entry.clone()),
                Err(Error::invalid_input("incomplete cascade")),
                Ok(entry),
            ],
        }))
        .execute()
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "incomplete cascade");
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    Ok(())
}

#[tokio::test]
async fn bytes_removed_estimate_tracks_fast_path() -> Result<()> {
    let fixture = MockDatasetFixture::try_new()?;
    fixture.create_some_data().await?;
    fixture.overwrite_some_data().await?;
    let dataset = fixture.load().await?;
    let policy = expire_below(dataset.version_id(), false);

    let listed = dataset.cleanup(policy.clone()).explain().await?;
    assert!(!listed.stats.bytes_removed_is_estimate);
    assert_gt!(listed.stats.bytes_removed, 0);

    let fast = dataset.cleanup(policy).fast_path(true).explain().await?;
    assert!(fast.stats.bytes_removed_is_estimate);
    assert_gt!(fast.stats.bytes_removed, 0);
    Ok(())
}
