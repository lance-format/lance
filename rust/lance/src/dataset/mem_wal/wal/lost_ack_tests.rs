// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::mem_wal::test_util::{FailControls, failing_memory_store};
use crate::dataset::mem_wal::util::{manifest_filename, shard_manifest_path};
use arrow_array::record_batch;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);

fn id_batch(id: i32) -> RecordBatch {
    record_batch!(("id", Int32, [id])).unwrap()
}

async fn open_appender() -> (Arc<Storage>, Path, Arc<FailControls>, WalAppender) {
    let (store, base, controls) = failing_memory_store().await;
    let appender = WalAppender::open(store.clone(), base.clone(), "", Uuid::new_v4(), 0)
        .await
        .unwrap();
    (store, base, controls, appender)
}

#[rstest::rstest]
#[case::lost_ack(false)]
#[case::contention_before_lost_ack(true)]
#[tokio::test]
async fn test_append_recovers_lost_ack_without_duplicate(#[case] contention: bool) {
    let (store, base, controls, appender) = open_appender().await;
    controls
        .contend_once
        .store(contention, std::sync::atomic::Ordering::SeqCst);
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);

    let batch = id_batch(7);
    let recovered = appender.append(vec![batch.clone()]).await.unwrap();
    assert_eq!(recovered.entry_position, FIRST_WAL_ENTRY_POSITION);
    assert_eq!(recovered.num_rows, 1);
    assert_eq!(recovered.num_batches, 1);
    assert_eq!(controls.attempts(), 1 + usize::from(contention));

    let tailer = WalTailer::new(store, base, "", appender.shard_id());
    let entry = tailer
        .read_entry(recovered.entry_position)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(entry.writer_epoch, appender.writer_epoch());
    assert_eq!(entry.batches, vec![batch.clone()]);
    assert_eq!(
        tailer.next_position().await.unwrap(),
        recovered.entry_position + 1
    );

    let next = appender.append(vec![batch]).await.unwrap();
    assert_eq!(next.entry_position, recovered.entry_position + 1);
}

#[rstest::rstest]
#[case::first_touch_identical(false)]
#[case::retry_different_payload(true)]
#[tokio::test]
async fn test_append_conflict_at_existing_position(#[case] is_retry: bool) {
    let (store, base, controls, appender) = open_appender().await;
    let existing = id_batch(7);
    let attempted = if is_retry {
        id_batch(8)
    } else {
        existing.clone()
    };
    let first = appender.append(vec![existing.clone()]).await.unwrap();
    appender.seed_next_position(first.entry_position).await;
    if is_retry {
        // Same epoch, position and serialized length, but different row data.
        controls.fail_wal_puts(1);
    }

    let result = appender.append(vec![attempted]).await;
    let tailer = WalTailer::new(store, base, "", appender.shard_id());
    if is_retry {
        let error = result.unwrap_err();
        assert_eq!(error.fence_reason(), Some(FenceReason::PersistenceFailure));
        assert!(
            error
                .to_string()
                .contains("differs from the attempted append")
        );
        assert_eq!(appender.next_entry_position_hint(), first.entry_position);
        assert_eq!(
            tailer.next_position().await.unwrap(),
            first.entry_position + 1
        );
    } else {
        assert_eq!(result.unwrap().entry_position, first.entry_position + 1);
    }
    let entry = tailer
        .read_entry(first.entry_position)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(entry.batches, vec![existing]);
}

#[tokio::test]
async fn test_append_first_conflict_can_retry_after_failed_fence_read() {
    let (store, base, controls, predecessor) = open_appender().await;
    let shard_id = predecessor.shard_id();
    // Model a predecessor that had already resolved position 1 before the
    // successor claimed epoch 2, so its delayed PUT races the successor's
    // PUT at position 1 instead of aborting during lazy position discovery.
    predecessor
        .seed_next_position(FIRST_WAL_ENTRY_POSITION)
        .await;
    let appender = WalAppender::open(store.clone(), base.clone(), "", shard_id, 0)
        .await
        .unwrap();
    let manifest_path = shard_manifest_path(&base, "", &shard_id).join(manifest_filename(2));
    let (put_started, resume_put) =
        controls.hold_next_put(appender.wal_entry_path(FIRST_WAL_ENTRY_POSITION));
    let first_batch = id_batch(7);
    let next_batch = id_batch(8);

    let (result, ()) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(appender.append(vec![next_batch.clone()]), async {
            put_started.await.unwrap();
            // The predecessor wins the slot before the new writer's PUT lands.
            let first = predecessor.append(vec![first_batch.clone()]).await.unwrap();
            assert_eq!(first.entry_position, FIRST_WAL_ENTRY_POSITION);
            let (read_started, resume_read) = controls.hold_next_full_get(manifest_path);
            resume_put.send(()).unwrap();
            read_started.await.unwrap();
            resume_read.send(true).unwrap();
        })
    })
    .await
    .unwrap();
    let error = result.unwrap_err();
    assert!(matches!(error, Error::IO { .. }));
    assert!(
        error
            .to_string()
            .contains("Failed to read manifest version 2")
    );

    let appended = appender.append(vec![next_batch.clone()]).await.unwrap();
    assert_eq!(appended.entry_position, FIRST_WAL_ENTRY_POSITION + 1);
    let tailer = WalTailer::new(store, base, "", shard_id);
    let first = tailer
        .read_entry(FIRST_WAL_ENTRY_POSITION)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.batches, vec![first_batch]);
    let next = tailer
        .read_entry(appended.entry_position)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(next.batches, vec![next_batch]);
}

#[rstest::rstest]
#[case::missing_manifest(false)]
#[case::lower_manifest_epoch(true)]
#[tokio::test]
async fn test_append_lost_ack_requires_observed_epoch(#[case] has_manifest: bool) {
    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let manifest = Arc::new(ShardManifestStore::new(
        store.clone(),
        &base,
        "",
        shard_id,
        2,
    ));
    if has_manifest {
        assert_eq!(manifest.claim_epoch(0).await.unwrap().0, 1);
    }
    let appender = WalAppender::with_claimed_epoch(
        store,
        base,
        "",
        shard_id,
        manifest,
        2,
        FIRST_WAL_ENTRY_POSITION,
        WalRetryConfig::default(),
    );
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);

    let batch = id_batch(7);
    let error = appender.append(vec![batch]).await.unwrap_err();
    assert_eq!(error.fence_reason(), Some(FenceReason::PersistenceFailure));
    assert!(
        error
            .to_string()
            .contains("could not verify writer epoch 2")
    );
    assert_eq!(
        appender.next_entry_position_hint(),
        FIRST_WAL_ENTRY_POSITION
    );
}

#[tokio::test]
async fn test_append_lost_ack_is_fenced_if_peer_claims_during_verification() {
    let (store, base, controls, appender) = open_appender().await;
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);
    let batch = id_batch(7);
    let (started, resume) =
        controls.hold_next_full_get(appender.wal_entry_path(FIRST_WAL_ENTRY_POSITION));

    let (result, peer) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(appender.append(vec![batch]), async {
            started.await.unwrap();
            let peer = WalAppender::open(store, base, "", appender.shard_id(), 0)
                .await
                .unwrap();
            assert_eq!(
                peer.write_fence_sentinel().await.unwrap(),
                FIRST_WAL_ENTRY_POSITION + 1
            );
            resume.send(false).unwrap();
            peer
        })
    })
    .await
    .unwrap();

    let error = result.unwrap_err();
    assert_eq!(error.fence_reason(), Some(FenceReason::PeerClaimedEpoch));
    assert!(
        error
            .to_string()
            .contains(&format!("stored epoch {}", peer.writer_epoch()))
    );
    assert_eq!(
        appender.next_entry_position_hint(),
        FIRST_WAL_ENTRY_POSITION
    );
}

#[tokio::test]
async fn test_append_lost_ack_cannot_recover_cancelled_appends_bytes() {
    let (_, _, controls, appender) = open_appender().await;
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);
    let batch = id_batch(7);
    let (started, _resume) =
        controls.hold_next_full_get(appender.wal_entry_path(FIRST_WAL_ENTRY_POSITION));

    tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::select! {
            entered = started => entered.unwrap(),
            result = appender.append(vec![batch.clone()]) => {
                panic!("append completed before cancellation: {result:?}")
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(controls.attempts(), 1);

    let error = appender.append(vec![batch]).await.unwrap_err();
    assert_eq!(error.fence_reason(), Some(FenceReason::PersistenceFailure));
    assert!(error.to_string().contains("previous WAL PUT"));
    assert_eq!(controls.attempts(), 1);
    assert_eq!(
        appender.next_entry_position_hint(),
        FIRST_WAL_ENTRY_POSITION
    );
}

#[rstest::rstest]
#[case::memtable_recovered(false, false)]
#[case::wal_only_recovered(true, false)]
#[case::memtable_read_error(false, true)]
#[case::wal_only_read_error(true, true)]
#[tokio::test]
async fn test_flush_lost_ack(#[case] wal_only: bool, #[case] fail_read: bool) {
    let (store, base, controls, appender) = open_appender().await;
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);
    let batch = id_batch(7);
    let generation = (!wal_only).then_some(5);
    let source = if let Some(generation) = generation {
        let batch_store = Arc::new(BatchStore::with_capacity_at_generation(10, 0, generation));
        batch_store.append(batch.clone()).unwrap();
        WalFlushSource::BatchStore { batch_store }
    } else {
        let state = Arc::new(WalOnlyState::default());
        assert_eq!(state.push(vec![batch.clone()]), 0..1);
        WalFlushSource::WalOnly { state }
    };
    let tailer = WalTailer::new(store, base, "", appender.shard_id());
    let path = appender.wal_entry_path(FIRST_WAL_ENTRY_POSITION);
    let flusher = WalFlusher::new(Arc::new(appender));
    let mut waiter = flusher.track_batch(None, 0, 1);
    let (started, resume) = controls.hold_next_full_get(path);

    let (result, ()) = tokio::time::timeout(TEST_TIMEOUT, async {
        tokio::join!(flusher.flush(&source, 1), async {
            started.await.unwrap();
            assert_eq!(flusher.durable(), 0);
            assert!(!waiter.is_durable());
            resume.send(fail_read).unwrap();
        })
    })
    .await
    .unwrap();
    let waited = tokio::time::timeout(TEST_TIMEOUT, waiter.wait())
        .await
        .unwrap();
    if fail_read {
        let error = result.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("could not read the stored WAL entry")
        );
        let reason = Some(FenceReason::PersistenceFailure);
        assert_eq!(error.fence_reason(), reason);
        assert_eq!(waited.unwrap_err().fence_reason(), reason);
        assert_eq!(flusher.check_poisoned().unwrap_err().fence_reason(), reason);
        assert_eq!(flusher.durable(), 0);
    } else {
        assert_eq!(
            result.unwrap().entry.unwrap().position,
            FIRST_WAL_ENTRY_POSITION
        );
        waited.unwrap();
        assert_eq!(flusher.durable(), 1);
        assert!(flusher.flush(&source, 1).await.unwrap().entry.is_none());
    }
    if let WalFlushSource::WalOnly { state } = &source {
        assert_eq!(state.batch_count(), usize::from(fail_read));
    }
    let entry = tailer
        .read_entry(FIRST_WAL_ENTRY_POSITION)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(entry.generation, generation);
    assert_eq!(entry.batches, vec![batch]);
    assert_eq!(
        tailer.next_position().await.unwrap(),
        FIRST_WAL_ENTRY_POSITION + 1
    );
    assert_eq!(controls.attempts(), 1);
}
