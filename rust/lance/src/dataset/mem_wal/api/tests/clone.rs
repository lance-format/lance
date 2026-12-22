// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemWAL state on a branch or clone of a table that has a MemWAL.

use lance_index::mem_wal::CompactedSsTable;

use super::*;

#[derive(Debug, Clone, Copy)]
enum CloneKind {
    Branch,
    Shallow,
    Deep,
}

/// A branch or clone starts with an empty MemWAL directory, so a writer that
/// reuses a shard id starts again at generation 1. The source's compaction
/// progress describes the source's generations, never these.
#[rstest]
#[case::branch(CloneKind::Branch)]
#[case::shallow_clone(CloneKind::Shallow)]
#[case::deep_clone(CloneKind::Deep)]
#[tokio::test]
async fn test_a_clone_reads_and_compacts_its_own_generations(#[case] kind: CloneKind) {
    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("{}/base", tmp.path().display());
    let clone_uri = format!("{}/clone", tmp.path().display());
    let mut source = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
    source
        .initialize_mem_wal()
        .unsharded()
        .add_writer_config_default("max_memtable_rows", "1024")
        .execute()
        .await
        .unwrap();
    let initial_details = source.mem_wal_index_details().await.unwrap().unwrap();
    let shard_id = Uuid::new_v4();
    let source_rows = [(4, 40)];
    flush_shard(&source, shard_id, &source_rows).await;
    compact_shard_through(&source, &initial_details.dir_id, shard_id, 1, &source_rows).await;

    let mut source = Dataset::open(&uri).await.unwrap();
    let source_details = source.mem_wal_index_details().await.unwrap().unwrap();
    assert_eq!(
        source_details.compacted_sstables,
        vec![CompactedSsTable::new(shard_id, 1)]
    );
    let version = source.version().version;
    let mut clone = match kind {
        CloneKind::Branch => source.create_branch("branch", version, None).await,
        CloneKind::Shallow => source.shallow_clone(&clone_uri, version, None).await,
        CloneKind::Deep => source.deep_clone(&clone_uri, version, None).await,
    }
    .unwrap();

    let clone_rows = [(5, 50)];
    flush_shard(&clone, shard_id, &clone_rows).await;
    let rows_with_clone_write = vec![(1, 10), (2, 20), (3, 30), (4, 40), (5, 50)];
    assert_eq!(
        read_lsm(Arc::new(clone.clone())).await,
        rows_with_clone_write,
        "the row flushed on the clone must be read"
    );

    let snapshots = clone.mem_wal_shard_snapshots().await.unwrap();
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].shard_id, shard_id);
    assert_eq!(generations(&snapshots[0]), vec![1]);

    let source_meta = source
        .load_index_by_name(MEM_WAL_INDEX_NAME)
        .await
        .unwrap()
        .unwrap();
    let clone_meta = clone
        .load_index_by_name(MEM_WAL_INDEX_NAME)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(clone_meta.uuid, source_meta.uuid);
    assert!(clone_meta.base_id.is_none());

    let clone_details = clone.mem_wal_index_details().await.unwrap().unwrap();
    assert!(!clone_details.dir_id.is_empty());
    assert_ne!(clone_details.dir_id, source_details.dir_id);
    assert!(clone_details.compacted_sstables.is_empty());
    assert!(clone_details.index_catchup.is_empty());
    assert_eq!(clone_details.snapshot_ts_millis, 0);
    assert!(clone_details.inline_snapshots.is_none());
    assert_eq!(clone_details.num_shards, source_details.num_shards);
    assert_eq!(clone_details.sharding_specs, source_details.sharding_specs);
    assert_eq!(
        clone_details.maintained_indexes,
        source_details.maintained_indexes
    );
    assert_eq!(
        clone_details.maintain_all_indexes,
        source_details.maintain_all_indexes
    );
    assert_eq!(
        clone_details.writer_config_defaults,
        source_details.writer_config_defaults
    );

    // A compactor still carrying the source's dir_id is rejected on the clone.
    let stale_err = CommitBuilder::new(Arc::new(clone.clone()))
        .execute(Transaction::new(
            clone.version().version,
            Operation::UpdateMemWalState {
                compacted_sstables: vec![CompactedSsTable::new(shard_id, 2)],
                dir_id: source_details.dir_id,
            },
            None,
        ))
        .await
        .expect_err("source dir_id must be rejected on the clone");
    assert!(stale_err.is_stale_mem_wal(), "unexpected: {stale_err}");

    // The clone's compactor can record its own generation 1.
    compact_shard_through(&clone, &clone_details.dir_id, shard_id, 1, &clone_rows).await;
    clone.checkout_latest().await.unwrap();
    assert_eq!(read_lsm(Arc::new(clone)).await, rows_with_clone_write);

    assert_eq!(
        read_latest(&uri).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40)]
    );
}
