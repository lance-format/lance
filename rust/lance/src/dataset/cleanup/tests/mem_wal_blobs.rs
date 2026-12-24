// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Age-watermark protection for uncompacted MemWAL blobs under `_blobs/`.

use super::*;
use crate::dataset::mem_wal::DEFAULT_BLOB_UPLOAD_DEADLINE;
use crate::dataset::mem_wal::util::{
    manifest_filename, shard_manifest_path, shard_wal_path, wal_entry_filename,
};
use crate::dataset::mem_wal::{FENCE_SENTINEL_KEY, OLDEST_WRITE_MILLIS_KEY};
use lance_table::format::pb;
use lance_table::system_index::mem_wal::{
    CompactedSsTable, MEM_WAL_INDEX_NAME, MemWalIndexDetails, ShardManifest, ShardStatus, SsTable,
    new_mem_wal_index_meta,
};
use prost::Message;

const DAY: Duration = Duration::from_secs(86_400);
const HOUR: Duration = Duration::from_secs(3_600);
const BASE_TIME: Duration = Duration::from_secs(1_700_000_000);

fn set_time(offset: Duration) -> DateTime<Utc> {
    MockClock::set_system_time(BASE_TIME + offset);
    utc_now()
}

async fn new_mem_wal_dataset(
    dir_id: &str,
    compacted: Vec<CompactedSsTable>,
) -> Result<(MockDatasetFixture, Dataset)> {
    let (fixture, ds) = new_managed_blob_dataset().await?;
    let ds = commit_mem_wal_index(ds, dir_id, compacted).await?;
    Ok((fixture, ds))
}

async fn new_managed_blob_dataset() -> Result<(MockDatasetFixture, Dataset)> {
    set_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let ds = fixture.load().await?;
    Ok((fixture, ds))
}

async fn commit_mem_wal_index(
    dataset: Dataset,
    dir_id: &str,
    compacted_sstables: Vec<CompactedSsTable>,
) -> Result<Dataset> {
    commit_mem_wal_index_with(dataset, dir_id, compacted_sstables, HashMap::new()).await
}

async fn commit_mem_wal_index_with(
    dataset: Dataset,
    dir_id: &str,
    compacted_sstables: Vec<CompactedSsTable>,
    writer_config_defaults: HashMap<String, String>,
) -> Result<Dataset> {
    let read_version = dataset.version().version;
    let removed_indices = crate::index::loading::load_all_indices(&dataset)
        .await?
        .iter()
        .filter(|idx| idx.name == MEM_WAL_INDEX_NAME)
        .cloned()
        .collect();
    let details = MemWalIndexDetails {
        dir_id: dir_id.to_string(),
        compacted_sstables,
        writer_config_defaults,
        ..Default::default()
    };
    CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::CreateIndex {
                new_indices: vec![new_mem_wal_index_meta(read_version, details)?],
                removed_indices,
            },
            None,
        ))
        .await
}

async fn write_shard_manifest(
    ds: &Dataset,
    dir_id: &str,
    shard_id: Uuid,
    replay_after: u64,
    sstables: Vec<SsTable>,
) -> Result<()> {
    let manifest = ShardManifest {
        shard_id,
        version: 1,
        shard_spec_id: 0,
        shard_field_values: HashMap::new(),
        writer_epoch: 1,
        replay_after_wal_entry_position: replay_after,
        wal_entry_position_last_seen: replay_after,
        current_generation: sstables.iter().map(|s| s.generation).max().unwrap_or(0) + 1,
        sstables,
        status: ShardStatus::Active,
        sealed_by: None,
    };
    let path =
        shard_manifest_path(&ds.table_state.base, dir_id, &shard_id).join(manifest_filename(1));
    let bytes = pb::ShardManifest::from(&manifest).encode_to_vec();
    ds.table_state.storage.put(&path, &bytes).await?;
    Ok(())
}

#[derive(Clone, Copy)]
enum WalEntryKind {
    /// Stamped with the current time.
    Stamped,
    Unstamped,
    Sentinel,
}

/// Write a batch-less WAL entry header of the given kind.
async fn write_wal_entry_with(
    ds: &Dataset,
    dir_id: &str,
    shard_id: Uuid,
    pos: u64,
    kind: WalEntryKind,
) -> Result<()> {
    let metadata = match kind {
        WalEntryKind::Stamped => HashMap::from([(
            OLDEST_WRITE_MILLIS_KEY.to_string(),
            utc_now().timestamp_millis().to_string(),
        )]),
        WalEntryKind::Unstamped => HashMap::new(),
        WalEntryKind::Sentinel => HashMap::from([(FENCE_SENTINEL_KEY.to_string(), "true".into())]),
    };
    let schema =
        arrow_schema::Schema::new_with_metadata(Vec::<arrow_schema::Field>::new(), metadata);
    let mut bytes = Vec::new();
    arrow_ipc::writer::StreamWriter::try_new(&mut bytes, &schema)
        .and_then(|mut writer| writer.finish())
        .unwrap();
    let path =
        shard_wal_path(&ds.table_state.base, dir_id, &shard_id).join(wal_entry_filename(pos));
    ds.table_state.storage.put(&path, &bytes).await?;
    Ok(())
}

async fn write_wal_entry(ds: &Dataset, dir_id: &str, shard_id: Uuid, pos: u64) -> Result<()> {
    write_wal_entry_with(ds, dir_id, shard_id, pos, WalEntryKind::Stamped).await
}

async fn put_object(ds: &Dataset, rel: &str) -> Result<Path> {
    let path = Path::parse(format!("{}/{rel}", ds.table_state.base))?;
    ds.table_state.storage.put(&path, b"payload").await?;
    Ok(path)
}

fn freeze_recorded_times(fixture: &MockDatasetFixture) {
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("record_file_time");
}

async fn exists(ds: &Dataset, path: &Path) -> Result<bool> {
    ds.table_state
        .storage
        .exists(path)
        .await
        .map_err(Into::into)
}

async fn inventory_of(ds: &Dataset, watermark: DateTime<Utc>) -> Result<distributed::Inventory> {
    let entries = ds
        .table_state
        .storage
        .list(Some(&ds.table_state.base))
        .map_ok(|meta| InventoryEntry {
            path: meta.location,
            size: meta.size,
            last_modified: Some(meta.last_modified),
        })
        .try_collect()
        .await?;
    Ok(distributed::Inventory {
        watermark,
        entries,
        fail: false,
    })
}

fn sstable(generation: u64, oldest_write_millis: Option<i64>) -> SsTable {
    SsTable {
        generation,
        path: format!("aaaaaaaa_gen_{generation}"),
        in_memory_bytes: Some(64),
        physical_rows: Some(1),
        primary_key_bytes: None,
        oldest_write_millis,
        blob_bytes: None,
    }
}

/// Uncompacted MemWAL blobs (both unflushed WAL and flushed SSTable) survive
/// `delete_unverified = true` and >7d age, while older orphans and `data/`
/// orphans are still collected.
#[rstest]
#[tokio::test]
async fn uncompacted_wal_and_sstable_blobs_survive_cleanup(
    #[values(false, true)] delete_unverified: bool,
) -> Result<()> {
    let dir_id = "d1";
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;

    // Ancient orphan older than the watermark (and older than 7d).
    let ancient_blob = put_object(&ds, "_blobs/ancient.blob").await?;
    let ancient_data = put_object(&ds, "data/ancient.lance").await?;

    // Day 2: Shard A writes a flushed uncompacted SSTable + its managed blob.
    let shard_a = Uuid::new_v4();
    let t_sstable = set_time(2 * DAY);
    let sstable_blob = put_object(&ds, "_blobs/sstable.blob").await?;
    write_shard_manifest(
        &ds,
        dir_id,
        shard_a,
        1,
        vec![sstable(1, Some(t_sstable.timestamp_millis()))],
    )
    .await?;

    // Day 3: Shard B writes a flushed WAL entry (pos 1, older) and an unflushed
    // WAL entry (pos 2) + its managed blob.
    let shard_b = Uuid::new_v4();
    set_time(DAY);
    write_wal_entry(&ds, dir_id, shard_b, 1).await?;
    set_time(3 * DAY);
    let wal_blob = put_object(&ds, "_blobs/wal.blob").await?;
    write_shard_manifest(&ds, dir_id, shard_b, 1, vec![]).await?;
    write_wal_entry(&ds, dir_id, shard_b, 2).await?;
    set_time(4 * DAY);
    write_wal_entry(&ds, dir_id, shard_b, 3).await?;

    // Day 12: Both blobs are >7d old, yet still uncompacted. Also assert that
    // the flushed WAL entry at pos 1 (Day 1) does not drag the watermark back
    // behind Shard A (Day 2) by placing an orphan between Day 1 and Day 2.
    set_time(DAY + 12 * HOUR);
    let between_flushed_and_live = put_object(&ds, "_blobs/between.blob").await?;
    set_time(12 * DAY);
    let report = ds
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(delete_unverified)
                .build(),
        )
        .execute_with_report()
        .await?;

    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert!(exists(&ds, &sstable_blob).await?);
    assert!(exists(&ds, &wal_blob).await?);
    assert!(!exists(&ds, &ancient_blob).await?);
    assert!(!exists(&ds, &between_flushed_and_live).await?);
    assert!(!exists(&ds, &ancient_data).await?);
    Ok(())
}

/// A caller that cannot read MemWAL shards must keep every managed blob of a
/// table with a MemWAL index, whatever their age. Without the index, nothing
/// but the run-start floor protects them.
#[rstest]
#[tokio::test]
async fn cleanup_without_mem_wal_protection_keeps_every_blob(
    #[values(false, true)] has_mem_wal: bool,
    #[values(false, true)] delete_unverified: bool,
) -> Result<()> {
    let (_fixture, mut ds) = new_managed_blob_dataset().await?;
    if has_mem_wal {
        ds = commit_mem_wal_index(ds, "d_unprotected", vec![]).await?;
    }
    let ancient_blob = put_object(&ds, "_blobs/ancient.blob").await?;
    let ancient_data = put_object(&ds, "data/ancient.lance").await?;

    set_time(12 * DAY);
    let fresh_blob = put_object(&ds, "_blobs/fresh.blob").await?;
    CleanupOperation::new(
        ds.table_view(),
        CleanupPolicyBuilder::default()
            .delete_unverified(delete_unverified)
            .build(),
        None,
    )
    .with_clock(utc_now)
    .execute()
    .await?;

    assert_eq!(exists(&ds, &ancient_blob).await?, has_mem_wal);
    assert!(exists(&ds, &fresh_blob).await?);
    assert!(!exists(&ds, &ancient_data).await?);
    Ok(())
}

/// Once the SSTable is compacted in the base table's MemWAL index and trimmed
/// from the shard manifest, its old blobs become collectable while fresh
/// in-flight uploads stay protected by the 5-minute upload deadline.
#[tokio::test]
async fn blobs_become_collectable_after_compaction() -> Result<()> {
    let dir_id = "d2";
    let shard_id = Uuid::new_v4();
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;

    let t_write = set_time(DAY);
    let gen1_blob = put_object(&ds, "_blobs/gen1.blob").await?;
    write_shard_manifest(
        &ds,
        dir_id,
        shard_id,
        1,
        vec![sstable(1, Some(t_write.timestamp_millis()))],
    )
    .await?;

    // Still uncompacted on day 10 -> protected even with delete_unverified.
    set_time(10 * DAY);
    ds.cleanup(
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .execute()
    .await?;
    assert!(exists(&ds, &gen1_blob).await?);

    // Compacted but still in the shard manifest, so readers still serve it.
    let ds = commit_mem_wal_index(ds, dir_id, vec![CompactedSsTable::new(shard_id, 1)]).await?;
    set_time(10 * DAY + HOUR / 2);
    ds.cleanup(
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .execute()
    .await?;
    assert!(exists(&ds, &gen1_blob).await?);

    // Trim gen 1, then simulate an older orphan (10m ago, past the 5m
    // deadline) and an in-flight upload (2m ago, within it).
    write_shard_manifest(&ds, dir_id, shard_id, 1, vec![]).await?;
    set_time(10 * DAY + HOUR);
    let past_margin_blob = put_object(&ds, "_blobs/past_margin.blob").await?;
    set_time(10 * DAY + HOUR + Duration::from_secs(480));
    let inflight_blob = put_object(&ds, "_blobs/inflight.blob").await?;
    set_time(10 * DAY + HOUR + Duration::from_secs(600));

    ds.cleanup(
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .execute()
    .await?;

    assert!(!exists(&ds, &gen1_blob).await?);
    assert!(!exists(&ds, &past_margin_blob).await?);
    assert!(exists(&ds, &inflight_blob).await?);
    Ok(())
}

#[derive(Clone, Copy)]
enum UnsafeShard {
    UnstampedSstable,
    UnstampedWalEntry,
    CorruptManifest,
}

/// Unstamped live SSTables or WAL entries and unreadable shard manifests fail
/// closed: every `_blobs/` object is kept with a warning, even one only an
/// expired manifest references, while unverified `data/` files are still
/// collected.
#[rstest]
#[case::unstamped_sstable(UnsafeShard::UnstampedSstable)]
#[case::unstamped_wal_entry(UnsafeShard::UnstampedWalEntry)]
#[case::corrupt_shard_manifest(UnsafeShard::CorruptManifest)]
#[tokio::test]
async fn fail_closed_keeps_blobs_but_collects_data(#[case] shard: UnsafeShard) -> Result<()> {
    let dir_id = "d3";
    let shard_id = Uuid::new_v4();
    let (_fixture, mut ds) = new_mem_wal_dataset(dir_id, vec![]).await?;

    // Create a verified managed blob in v2, then delete its rows in v3 so v2 expires.
    let expired_blob = put_object(&ds, "_blobs/orphan_unverified.blob").await?;
    let orphan_data = put_object(&ds, "data/orphan.lance").await?;
    ds.delete("id >= 0").await?;
    let v1_blobs: Vec<Path> = ds
        .table_state
        .storage
        .list(Some(&ds.table_state.base.clone().join("_blobs")))
        .try_filter_map(|m| future::ready(Ok((m.location != expired_blob).then_some(m.location))))
        .try_collect()
        .await?;
    assert!(!v1_blobs.is_empty());

    match shard {
        UnsafeShard::CorruptManifest => {
            let path = shard_manifest_path(&ds.table_state.base, dir_id, &shard_id)
                .join(manifest_filename(1));
            ds.table_state
                .storage
                .put(&path, b"not-valid-protobuf")
                .await?;
        }
        UnsafeShard::UnstampedSstable => {
            write_shard_manifest(&ds, dir_id, shard_id, 1, vec![sstable(1, None)]).await?;
        }
        UnsafeShard::UnstampedWalEntry => {
            write_shard_manifest(&ds, dir_id, shard_id, 1, vec![]).await?;
            write_wal_entry_with(&ds, dir_id, shard_id, 2, WalEntryKind::Unstamped).await?;
        }
    }

    set_time(12 * DAY);
    let report = ds
        .cleanup(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now() - TimeDelta::days(1))
                .delete_unverified(true)
                .build(),
        )
        .execute_with_report()
        .await?;

    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("MemWAL live blob protection")),
        "{:?}",
        report.warnings
    );
    assert!(exists(&ds, &expired_blob).await?);
    assert!(!exists(&ds, &orphan_data).await?);
    for verified in &v1_blobs {
        assert!(exists(&ds, verified).await?);
    }
    Ok(())
}

/// A stale dataset handle uses its own snapshot's compaction state and fails
/// closed if a newer retained manifest introduces an uninspected MemWAL `dir_id`.
#[tokio::test]
async fn stale_handle_protects_compacted_and_late_mem_wal_blobs() -> Result<()> {
    // Part A: stale compaction progress keeps gen 1 protected.
    let dir_id = "d4";
    let shard_id = Uuid::new_v4();
    let (_fixture, stale_ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    let t_write = set_time(DAY);
    let gen1_blob = put_object(&stale_ds, "_blobs/gen1.blob").await?;
    write_shard_manifest(
        &stale_ds,
        dir_id,
        shard_id,
        1,
        vec![sstable(1, Some(t_write.timestamp_millis()))],
    )
    .await?;
    // Advance base table compaction on a newer handle without refreshing `stale_ds`.
    let _newer = commit_mem_wal_index(
        stale_ds.clone(),
        dir_id,
        vec![CompactedSsTable::new(shard_id, 1)],
    )
    .await?;

    set_time(12 * DAY);
    stale_ds
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        )
        .execute()
        .await?;
    assert!(exists(&stale_ds, &gen1_blob).await?);

    // Part B: stale handle opened before MemWAL existed fails closed when
    // a newer retained manifest carries a MemWAL index.
    set_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let stale_no_memwal = fixture.load().await?;
    let late_blob = put_object(&stale_no_memwal, "_blobs/late.blob").await?;
    let _enabled = commit_mem_wal_index(stale_no_memwal.clone(), "d_late", vec![]).await?;

    set_time(12 * DAY);
    let report = stale_no_memwal
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        )
        .execute_with_report()
        .await?;
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("MemWAL live blob protection"))
    );
    assert!(exists(&stale_no_memwal, &late_blob).await?);
    Ok(())
}

/// A tagged version from a replaced MemWAL does not disable unverified
/// `_blobs/` orphan collection: only manifests newer than the inspected
/// snapshot can name a MemWAL that still takes writes.
#[tokio::test]
async fn tagged_version_of_replaced_mem_wal_does_not_block_blob_gc() -> Result<()> {
    let (_fixture, ds) = new_mem_wal_dataset("d_old", vec![]).await?;
    ds.tags().create("old", ds.version().version).await?;
    let orphan = put_object(&ds, "_blobs/orphan.blob").await?;

    // Re-initialize the way a disable then enable does: remove, then create.
    let read_version = ds.version().version;
    let removed_indices = crate::index::loading::load_all_indices(&ds)
        .await?
        .iter()
        .filter(|idx| idx.name == MEM_WAL_INDEX_NAME)
        .cloned()
        .collect();
    let ds = CommitBuilder::new(Arc::new(ds))
        .execute(Transaction::new(
            read_version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices,
            },
            None,
        ))
        .await?;
    let ds = commit_mem_wal_index(ds, "d_new", vec![]).await?;

    set_time(12 * DAY);
    let report = ds
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .error_if_tagged_old_versions(false)
                .build(),
        )
        .execute_with_report()
        .await?;

    assert!(
        !report
            .warnings
            .iter()
            .any(|w| w.contains("MemWAL live blob protection")),
        "{:?}",
        report.warnings
    );
    assert!(!exists(&ds, &orphan).await?);
    Ok(())
}

/// Inventory and distributed cleanup (listing, inventory, and late-dir fail-closed)
/// enforce the same MemWAL `_blobs/` watermark as single-node cleanup.
#[rstest]
#[case::single_inventory(false, true)]
#[case::distributed_listing(true, false)]
#[case::distributed_inventory(true, true)]
#[tokio::test]
async fn inventory_and_distributed_enforce_mem_wal_watermark(
    #[case] is_distributed: bool,
    #[case] use_inventory: bool,
) -> Result<()> {
    let dir_id = "d5";
    let shard_id = Uuid::new_v4();
    let (fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;

    let ancient_blob = put_object(&ds, "_blobs/ancient.blob").await?;
    let t_write = set_time(2 * DAY);
    let live_blob = put_object(&ds, "_blobs/live.blob").await?;
    write_shard_manifest(
        &ds,
        dir_id,
        shard_id,
        1,
        vec![sstable(1, Some(t_write.timestamp_millis()))],
    )
    .await?;

    freeze_recorded_times(&fixture);
    let now = set_time(12 * DAY);
    let inv = inventory_of(&ds, now).await?;
    let policy = CleanupPolicyBuilder::default()
        .delete_unverified(!use_inventory)
        .build();

    if is_distributed {
        let op = ds
            .cleanup(policy)
            .with_unverified_min_age(Duration::from_secs(7 * 86_400));
        let ready = distributed::prepare(&op, use_inventory.then_some(inv)).await?;
        let report = ready.execute(&ds, Arc::new(distributed::Fence)).await?;
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    } else {
        let report = ds
            .cleanup(policy)
            .with_inventory(Box::new(inv))
            .with_unverified_min_age(Duration::from_secs(7 * 86_400))
            .execute_with_report()
            .await?;
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    }

    assert!(exists(&ds, &live_blob).await?);
    assert!(!exists(&ds, &ancient_blob).await?);

    // Also verify distributed fail-closed when a retained manifest introduces a late dir_id.
    if is_distributed && !use_inventory {
        set_time(Duration::ZERO);
        let fixture = MockDatasetFixture::try_new_in_memory()?;
        let batch = managed_blob_batch();
        fixture
            .create_with_data(RecordBatchIterator::new(
                [Ok(batch.clone())],
                batch.schema(),
            ))
            .await?;
        let stale = fixture.load().await?;
        let late_blob = put_object(&stale, "_blobs/late_dist.blob").await?;
        let _enabled = commit_mem_wal_index(stale.clone(), "d_late_dist", vec![]).await?;

        freeze_recorded_times(&fixture);
        set_time(12 * DAY);
        let op = stale.cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        );
        let ready = distributed::prepare(&op, None).await?;
        let report = ready.execute(&stale, Arc::new(distributed::Fence)).await?;
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("MemWAL live blob protection"))
        );
        assert!(exists(&stale, &late_blob).await?);
    }
    Ok(())
}

/// Fence sentinels at the first unflushed position are read past: an idle
/// shard after a restart doesn't fail closed, and a data entry after the
/// sentinel still bounds the watermark.
#[rstest]
#[tokio::test]
async fn guard_reads_past_fence_sentinels(#[values(false, true)] data_after: bool) -> Result<()> {
    let dir_id = "d6";
    let shard_id = Uuid::new_v4();
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    let ancient_blob = put_object(&ds, "_blobs/ancient.blob").await?;

    set_time(2 * DAY);
    write_shard_manifest(&ds, dir_id, shard_id, 1, vec![]).await?;
    write_wal_entry_with(&ds, dir_id, shard_id, 2, WalEntryKind::Sentinel).await?;
    write_wal_entry_with(&ds, dir_id, shard_id, 3, WalEntryKind::Sentinel).await?;
    let live_blob = put_object(&ds, "_blobs/live.blob").await?;
    if data_after {
        write_wal_entry(&ds, dir_id, shard_id, 4).await?;
    }

    set_time(12 * DAY);
    let report = ds
        .cleanup(
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        )
        .execute_with_report()
        .await?;
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert!(!exists(&ds, &ancient_blob).await?);
    assert_eq!(exists(&ds, &live_blob).await?, data_after);
    Ok(())
}

/// A pipelined writer can land a later WAL entry before the first unflushed
/// one. The guard reads as many positions past a gap as the table lets
/// writers keep in flight.
#[rstest]
#[case::serial(1, false)]
#[case::pipelined(2, true)]
#[tokio::test]
async fn guard_reads_past_gaps_up_to_the_pipeline_depth(
    #[case] max_in_flight: usize,
    #[case] kept: bool,
) -> Result<()> {
    let dir_id = "d7";
    let shard_id = Uuid::new_v4();
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    let ds = commit_mem_wal_index_with(
        ds,
        dir_id,
        vec![],
        HashMap::from([(
            "max_in_flight_wal_puts".to_string(),
            max_in_flight.to_string(),
        )]),
    )
    .await?;

    set_time(2 * DAY);
    write_shard_manifest(&ds, dir_id, shard_id, 1, vec![]).await?;
    let blob = put_object(&ds, "_blobs/after_gap.blob").await?;
    write_wal_entry(&ds, dir_id, shard_id, 3).await?;

    set_time(12 * DAY);
    ds.cleanup(
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .execute()
    .await?;
    assert_eq!(exists(&ds, &blob).await?, kept);
    Ok(())
}

/// A payload only an expired manifest references is kept while a MemWAL
/// SSTable older than it is in the shard manifest, on the fast path and when
/// listing. Once the SSTable is trimmed a listing run collects it: the first
/// run deleted the manifest that verified it, so the fast path no longer sees it.
#[rstest]
#[tokio::test]
async fn verified_blob_waits_for_the_memwal(#[values(false, true)] fast: bool) -> Result<()> {
    let dir_id = "d8";
    let shard_id = Uuid::new_v4();
    let (fixture, mut ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    let blobs_dir = ds.table_state.base.clone().join("_blobs");
    let verified: Vec<Path> = ds
        .table_state
        .storage
        .list(Some(&blobs_dir))
        .map_ok(|meta| meta.location)
        .try_collect()
        .await?;
    assert!(!verified.is_empty());
    write_shard_manifest(&ds, dir_id, shard_id, 1, vec![sstable(1, Some(0))]).await?;
    ds.delete("id >= 0").await?;

    freeze_recorded_times(&fixture);
    set_time(12 * DAY);
    let policy = || {
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now() - TimeDelta::days(1))
            .build()
    };
    ds.cleanup(policy()).fast_path(fast).execute().await?;
    for path in &verified {
        assert!(exists(&ds, path).await?);
    }

    write_shard_manifest(&ds, dir_id, shard_id, 1, vec![]).await?;
    ds.cleanup(policy()).execute().await?;
    for path in &verified {
        assert!(!exists(&ds, path).await?);
    }
    Ok(())
}

/// With no MemWAL index, a run still keeps `_blobs/` uploads newer than its
/// start less the default deadline: a MemWAL enabled after the run's manifest
/// sweep could be writing them.
#[tokio::test]
async fn no_memwal_index_keeps_recent_uploads() -> Result<()> {
    set_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let ds = fixture.load().await?;
    set_time(DAY);
    let old = put_object(&ds, "_blobs/old.blob").await?;
    set_time(DAY + Duration::from_secs(480));
    let recent = put_object(&ds, "_blobs/recent.blob").await?;
    set_time(DAY + Duration::from_secs(600));
    ds.cleanup(
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .execute()
    .await?;
    assert!(!exists(&ds, &old).await?);
    assert!(exists(&ds, &recent).await?);
    Ok(())
}

/// The guard reads only a WAL entry's schema header, never its batches, and
/// fails closed when the header does not fit the probe.
#[rstest]
#[tokio::test]
async fn guard_reads_only_the_wal_entry_header(
    #[values(false, true)] oversized_header: bool,
) -> Result<()> {
    let dir_id = "d_header";
    let shard_id = Uuid::new_v4();
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    write_shard_manifest(&ds, dir_id, shard_id, 1, vec![]).await?;

    let mut metadata = HashMap::from([(
        OLDEST_WRITE_MILLIS_KEY.to_string(),
        utc_now().timestamp_millis().to_string(),
    )]);
    if oversized_header {
        metadata.insert("padding".into(), "x".repeat(2 * 1024 * 1024));
    }
    let schema = Arc::new(arrow_schema::Schema::new_with_metadata(
        vec![arrow_schema::Field::new(
            "text",
            arrow_schema::DataType::Utf8,
            false,
        )],
        metadata,
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(arrow_array::StringArray::from(vec![
            "x".repeat(8 * 1024 * 1024),
        ]))],
    )?;
    let mut bytes = Vec::new();
    let mut writer = arrow_ipc::writer::StreamWriter::try_new(&mut bytes, &schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    let path = shard_wal_path(&ds.table_state.base, dir_id, &shard_id).join(wal_entry_filename(2));
    ds.table_state.storage.put(&path, &bytes).await?;

    let before = ds.table_state.storage.io_stats_snapshot().requests.len();
    let guard = MemWalBlobsGuard::inspect(
        ds.table_view(),
        mem_wal_blob_protection().as_deref(),
        utc_now(),
        TimeDelta::days(7),
    )
    .await;
    assert_eq!(guard.skip_orphan_gc, oversized_header);
    let stats = ds.table_state.storage.io_stats_snapshot();
    let read: u64 = stats.requests[before..]
        .iter()
        .filter(|request| request.path == path)
        .filter_map(|request| request.range.as_ref())
        .map(|range| range.end - range.start)
        .sum();
    assert!(
        read < bytes.len() as u64,
        "read {read} of a {}-byte entry",
        bytes.len()
    );
    Ok(())
}

/// MemWAL index details that do not decode fail closed, even for a payload an
/// expired manifest verifies: without a `dir_id` nothing shows whether a MemWAL
/// still names it.
#[tokio::test]
async fn undecodable_mem_wal_index_keeps_every_blob() -> Result<()> {
    let (fixture, mut ds) = new_mem_wal_dataset("d_corrupt", vec![]).await?;
    let orphan_data = put_object(&ds, "data/orphan.lance").await?;
    let orphan_blob = put_object(&ds, "_blobs/orphan.blob").await?;
    ds.delete("id >= 0").await?;

    // Commits decode the details, so corrupt the latest manifest in place.
    let mut indices = crate::index::loading::load_all_indices(&ds).await?.to_vec();
    let index = indices
        .iter_mut()
        .find(|index| index.name == MEM_WAL_INDEX_NAME)
        .unwrap();
    let mut details = index.index_details.as_deref().unwrap().clone();
    details.value = b"not-valid-protobuf".to_vec();
    index.index_details = Some(Arc::new(details));
    lance_table::io::commit::write_manifest_file_to_path(
        &ds.table_state.storage,
        &mut ds.manifest.as_ref().clone(),
        Some(indices),
        &ds.manifest_location().path,
        None,
    )
    .await?;
    let ds = fixture.load().await?;
    let blobs: Vec<Path> = ds
        .table_state
        .storage
        .list(Some(&ds.table_state.base.clone().join("_blobs")))
        .map_ok(|meta| meta.location)
        .try_collect()
        .await?;
    assert!(blobs.len() > 1, "expected verified payloads: {blobs:?}");

    set_time(12 * DAY);
    ds.cleanup(expire_below(ds.version().version, true))
        .execute()
        .await?;

    for blob in &blobs {
        assert!(exists(&ds, blob).await?, "{blob}");
    }
    assert!(exists(&ds, &orphan_blob).await?);
    assert!(!exists(&ds, &orphan_data).await?);
    Ok(())
}

/// The watermark is inclusive: an upload from the exact instant a deadline
/// before the oldest live write may belong to that write.
#[tokio::test]
async fn blob_at_the_watermark_is_kept() -> Result<()> {
    let dir_id = "d_boundary";
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    set_time(DAY - Duration::from_secs(1));
    let before = put_object(&ds, "_blobs/before.blob").await?;
    set_time(DAY);
    let at = put_object(&ds, "_blobs/at.blob").await?;
    let written = set_time(DAY + DEFAULT_BLOB_UPLOAD_DEADLINE);
    write_shard_manifest(
        &ds,
        dir_id,
        Uuid::new_v4(),
        1,
        vec![sstable(1, Some(written.timestamp_millis()))],
    )
    .await?;

    set_time(12 * DAY);
    ds.cleanup(expire_below(1, true)).execute().await?;

    assert!(!exists(&ds, &before).await?);
    assert!(exists(&ds, &at).await?);
    Ok(())
}

/// A write stamped by a clock ahead of this one cannot raise the watermark past
/// the run start, where uploads may still be in flight.
#[tokio::test]
async fn future_write_stamp_keeps_recent_uploads() -> Result<()> {
    let dir_id = "d_skew";
    let (_fixture, ds) = new_mem_wal_dataset(dir_id, vec![]).await?;
    let ahead = set_time(20 * DAY);
    write_shard_manifest(
        &ds,
        dir_id,
        Uuid::new_v4(),
        1,
        vec![sstable(1, Some(ahead.timestamp_millis()))],
    )
    .await?;
    set_time(12 * DAY);
    let recent = put_object(&ds, "_blobs/recent.blob").await?;
    set_time(12 * DAY + DEFAULT_BLOB_UPLOAD_DEADLINE / 2);

    ds.cleanup(expire_below(1, true)).execute().await?;

    assert!(exists(&ds, &recent).await?);
    Ok(())
}

/// Protection is measured from the run start. A run that is slow to reach the
/// blob checks must not let uploads that were recent when it began age out.
#[tokio::test]
async fn slow_discovery_keeps_uploads_recent_at_run_start() -> Result<()> {
    set_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    fixture
        .create_with_data(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        ))
        .await?;
    let ds = fixture.load().await?;
    // Reading the tag is what makes discovery slow below.
    ds.tags().create("slow", 1).await?;
    set_time(DAY);
    let old = put_object(&ds, "_blobs/old.blob").await?;
    set_time(2 * DAY);
    let recent = put_object(&ds, "_blobs/recent.blob").await?;

    freeze_recorded_times(&fixture);
    let slowed = Arc::new(AtomicBool::new(false));
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "slow_tag_read",
        Arc::new({
            let slowed = slowed.clone();
            move |operation, path| {
                if operation == "get_opts" && path.as_ref().contains("_refs/tags") {
                    set_time(3 * DAY);
                    slowed.store(true, Ordering::SeqCst);
                }
                Ok(())
            }
        }),
    );
    set_time(2 * DAY + DEFAULT_BLOB_UPLOAD_DEADLINE / 2);
    ds.cleanup(expire_below(1, true)).execute().await?;

    assert!(slowed.load(Ordering::SeqCst));
    assert!(!exists(&ds, &old).await?);
    assert!(exists(&ds, &recent).await?);
    Ok(())
}
