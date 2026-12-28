// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Appends that encode the next WAL entry while the PUT before it is in flight.

use super::*;
use crate::dataset::mem_wal::test_util::{FailControls, failing_memory_store};
use arrow_array::record_batch;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Long enough for an append to finish encoding and reach its wait.
const ENCODE_GRACE: Duration = Duration::from_millis(100);

fn id_batch(id: i32) -> RecordBatch {
    record_batch!(("id", Int32, [id])).unwrap()
}

struct Pipeline {
    store: Arc<ObjectStore>,
    base: Path,
    controls: Arc<FailControls>,
    target: MemTableDataTarget,
    batch_store: Arc<BatchStore>,
    flusher: Arc<WalFlusher>,
}

impl Pipeline {
    async fn new() -> Self {
        let (store, base, controls) = failing_memory_store().await;
        let appender = WalAppender::open(store.clone(), base.clone(), "", Uuid::new_v4(), 0)
            .await
            .unwrap();
        let target = MemTableDataTarget::new(5, appender.writer_epoch(), 10);
        let batch_store = Arc::new(BatchStore::with_capacity_at_target(
            10,
            0,
            Some(target.clone()),
            target.generation,
        ));
        let flusher = Arc::new(WalFlusher::new(Arc::new(appender)));
        Self {
            store,
            base,
            controls,
            target,
            batch_store,
            flusher,
        }
    }

    async fn flush_ahead(&self, end_batch_position: usize) -> Result<bool> {
        self.flusher
            .flush_ahead(&self.batch_store, end_batch_position, |_| async {})
            .await
    }

    /// Start the PUT of batch 0's entry and hold it, then add batch 1 behind it.
    async fn first_put_held(&self) -> tokio::sync::oneshot::Sender<()> {
        self.batch_store.append(id_batch(0)).unwrap();
        let (entered, release) = self
            .controls
            .hold_next_put(self.flusher.wal_entry_path(FIRST_WAL_ENTRY_POSITION));
        assert!(self.flush_ahead(1).await.unwrap());
        tokio::time::timeout(TEST_TIMEOUT, entered)
            .await
            .unwrap()
            .unwrap();
        self.batch_store.append(id_batch(1)).unwrap();
        release
    }

    fn wrote_position(&self, position: u64) -> bool {
        self.controls.wrote_under(&wal_entry_filename(position))
    }
}

/// The next entry encodes while the PUT before it is in flight, its own PUT
/// waits for that one, and a batch is acknowledged only when its entry lands.
/// The entries are byte for byte what a serial append writes for the batches.
#[tokio::test]
async fn test_append_encodes_behind_the_put_in_flight() {
    let pipeline = Pipeline::new().await;
    let release_first = pipeline.first_put_held().await;
    pipeline.batch_store.append(id_batch(2)).unwrap();
    let (second_entered, release_second) = pipeline.controls.hold_next_put(
        pipeline
            .flusher
            .wal_entry_path(FIRST_WAL_ENTRY_POSITION + 1),
    );
    assert_eq!(pipeline.flusher.appended().await, 1);
    let mut first = pipeline.flusher.track_batch(None, 0, 1);
    let mut second = pipeline.flusher.track_batch(None, 0, 3);

    let mut next = Box::pin(pipeline.flush_ahead(3));
    assert!(tokio::time::timeout(ENCODE_GRACE, &mut next).await.is_err());
    assert_eq!(pipeline.flusher.durable(), 0);
    assert!(!pipeline.wrote_position(FIRST_WAL_ENTRY_POSITION + 1));

    release_first.send(()).unwrap();
    assert!(
        tokio::time::timeout(TEST_TIMEOUT, next)
            .await
            .unwrap()
            .unwrap()
    );
    tokio::time::timeout(TEST_TIMEOUT, first.wait())
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(TEST_TIMEOUT, second_entered)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(pipeline.flusher.durable(), 1);
    assert!(!second.is_durable());

    release_second.send(()).unwrap();
    tokio::time::timeout(TEST_TIMEOUT, second.wait())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(pipeline.flusher.durable(), 3);
    assert!(!pipeline.flush_ahead(3).await.unwrap());

    let epoch = pipeline.flusher.writer_epoch();
    let batches: Vec<RecordBatch> = (0..3).map(id_batch).collect();
    for (position, entry_batches) in [(1, &batches[..1]), (2, &batches[1..])] {
        let stored = pipeline
            .store
            .read_one_all(&pipeline.flusher.wal_entry_path(position))
            .await
            .unwrap();
        let serial = serialize_appender_batches(
            entry_batches,
            epoch,
            Some(&pipeline.target),
            Some(pipeline.target.generation),
            None,
        )
        .unwrap();
        assert_eq!(
            stored.as_ref(),
            serial.as_slice(),
            "WAL position {position}"
        );
    }
    let tailer = WalTailer::new(
        pipeline.store.clone(),
        pipeline.base.clone(),
        "",
        pipeline.flusher.shard_id(),
    );
    assert_eq!(tailer.next_position().await.unwrap(), 3);
}

/// A successor that claims the shard while a PUT is in flight fences it, and
/// the entry encoded behind it is never written or acknowledged.
#[tokio::test]
async fn test_fenced_put_drops_the_entry_encoded_behind_it() {
    let pipeline = Pipeline::new().await;
    let release = pipeline.first_put_held().await;
    let mut waiter = pipeline.flusher.track_batch(None, 0, 2);
    let mut next = Box::pin(pipeline.flush_ahead(2));
    assert!(tokio::time::timeout(ENCODE_GRACE, &mut next).await.is_err());

    // The successor's sentinel takes the position the PUT in flight targets.
    let shard_id = pipeline.flusher.shard_id();
    let successor = WalAppender::open(
        pipeline.store.clone(),
        pipeline.base.clone(),
        "",
        shard_id,
        0,
    )
    .await
    .unwrap();
    assert_eq!(
        successor.write_fence_sentinel().await.unwrap(),
        FIRST_WAL_ENTRY_POSITION
    );
    release.send(()).unwrap();

    let fenced = Some(FenceReason::PeerClaimedEpoch);
    let error = tokio::time::timeout(TEST_TIMEOUT, next)
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(error.fence_reason(), fenced);
    let error = tokio::time::timeout(TEST_TIMEOUT, waiter.wait())
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(error.fence_reason(), fenced);
    assert_eq!(pipeline.flusher.durable(), 0);
    assert!(!pipeline.wrote_position(FIRST_WAL_ENTRY_POSITION + 1));
    let error = pipeline.flush_ahead(2).await.unwrap_err();
    assert_eq!(error.fence_reason(), fenced);
    let tailer = WalTailer::new(pipeline.store.clone(), pipeline.base.clone(), "", shard_id);
    assert_eq!(
        tailer.next_position().await.unwrap(),
        FIRST_WAL_ENTRY_POSITION + 1
    );
}

/// A PUT that fails acknowledges neither its batches nor the ones encoded
/// behind it, and the entry behind it is never written.
#[tokio::test]
async fn test_failed_put_acknowledges_nothing_behind_it() {
    let pipeline = Pipeline::new().await;
    pipeline.controls.fail_wal_puts(usize::MAX);
    let release = pipeline.first_put_held().await;
    let mut first = pipeline.flusher.track_batch(None, 0, 1);
    let mut second = pipeline.flusher.track_batch(None, 0, 2);
    let mut next = Box::pin(pipeline.flush_ahead(2));
    assert!(tokio::time::timeout(ENCODE_GRACE, &mut next).await.is_err());
    release.send(()).unwrap();

    let failed = Some(FenceReason::PersistenceFailure);
    let error = tokio::time::timeout(TEST_TIMEOUT, next)
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(error.fence_reason(), failed);
    for waiter in [&mut first, &mut second] {
        let error = tokio::time::timeout(TEST_TIMEOUT, waiter.wait())
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(error.fence_reason(), failed);
    }
    assert_eq!(pipeline.flusher.durable(), 0);
    assert_eq!(
        pipeline.controls.attempts(),
        WalRetryConfig::default().max_retries + 1
    );
    assert!(!pipeline.wrote_position(FIRST_WAL_ENTRY_POSITION + 1));
}
